//! Compression support for redb.
//!
//! Value-level compression compresses individual values BEFORE they enter
//! the B-tree. Shorter values -> fewer pages -> smaller files.
//!
//! # Compressed value envelope
//!
//! ```text
//! [0]     flags: bit 0 = compressed, bits 1-2 = algo (01=lz4, 10=zstd)
//! [1..5]  original_size (u32 LE)
//! [5..]   compressed data
//! ```
//!
//! If flags == 0x00: the value is stored raw (no envelope overhead).
//! The flags byte is self-describing: decompression never needs config.

use crate::tree_store::page_store::base::MAX_VALUE_LENGTH;
use crate::{Result, StorageError};
use alloc::borrow::Cow;
use alloc::format;
use alloc::vec::Vec;

/// User-facing compression configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionConfig {
    /// No compression (default).
    None,
    /// LZ4 block compression. Very fast, moderate ratio.
    /// Best for latency-sensitive workloads.
    #[cfg(feature = "compression_lz4")]
    Lz4,
    /// Zstd compression with a specified level (1-22).
    /// Level 1 is fast, level 3 is a good default, higher levels trade speed for ratio.
    #[cfg(feature = "compression_zstd")]
    Zstd {
        /// Compression level (1-22). Default: 3.
        level: i32,
    },
}

impl Default for CompressionConfig {
    fn default() -> Self {
        Self::None
    }
}

impl CompressionConfig {
    pub(crate) fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Persistent identifier stored in the database header (1 byte).
    pub(crate) fn header_byte(self) -> u8 {
        match self {
            Self::None => 0,
            #[cfg(feature = "compression_lz4")]
            Self::Lz4 => 1,
            #[cfg(feature = "compression_zstd")]
            Self::Zstd { .. } => 2,
        }
    }

    /// Reconstruct from header byte. Level is not stored in the header --
    /// the reader doesn't need it (decompression is level-independent for both
    /// lz4 and zstd).
    pub(crate) fn from_header_byte(b: u8) -> Result<Self> {
        match b {
            0 => Ok(Self::None),
            #[cfg(feature = "compression_lz4")]
            1 => Ok(Self::Lz4),
            #[cfg(feature = "compression_zstd")]
            2 => Ok(Self::Zstd { level: 0 }),
            #[cfg(not(feature = "compression_lz4"))]
            1 => Err(StorageError::invalid_config(
                "database uses LZ4 compression but compression_lz4 feature is not enabled",
            )),
            #[cfg(not(feature = "compression_zstd"))]
            2 => Err(StorageError::invalid_config(
                "database uses zstd compression but compression_zstd feature is not enabled",
            )),
            other => Err(StorageError::format_error(format!(
                "unknown compression algorithm in header: {other}"
            ))),
        }
    }
}

// ----------------------------------------------------------------------
// Value-level compression
// ----------------------------------------------------------------------

/// Minimum value size worth compressing. Below this the 5-byte envelope
/// overhead exceeds any realistic savings.
const MIN_VALUE_COMPRESS_SIZE: usize = 64;

/// Size of the compressed value envelope header (flags + `original_size`).
const VALUE_ENVELOPE_SIZE: usize = 5;

/// Bytes that [`store_uncompressed`] puts in front of a value.
pub(crate) const UNCOMPRESSED_ENVELOPE_SIZE: usize = 1;

/// Flags byte encoding for compressed values.
const VALUE_FLAG_COMPRESSED: u8 = 0x01;
#[cfg(feature = "compression_lz4")]
const VALUE_FLAG_LZ4: u8 = 0x01 | 0x02; // bits: compressed=1, algo=01
#[cfg(feature = "compression_zstd")]
const VALUE_FLAG_ZSTD: u8 = 0x01 | 0x04; // bits: compressed=1, algo=10

/// Compress a value for storage in the B-tree.
///
/// When `config` is `None`, returns an exact copy (no envelope).
///
/// When compression is enabled, **always** prepends a flags byte:
/// - `0x00` = value stored uncompressed (remaining bytes are original data)
/// - `0x03` = LZ4 compressed, `0x05` = zstd compressed
///   followed by `[orig_size_u32_le, compressed_data...]`
///
/// This eliminates ambiguity: `decompress_value()` can safely rely on the
/// flags byte being present for any value written to a compressed database.
#[allow(unused_variables, clippy::cast_possible_truncation)]
pub(crate) fn compress_value(data: &[u8], config: CompressionConfig) -> Vec<u8> {
    if !config.is_enabled() || data.is_empty() {
        return data.to_vec();
    }

    // Try actual compression if above minimum size
    if data.len() >= MIN_VALUE_COMPRESS_SIZE {
        let result: Option<(Vec<u8>, u8)> = match config {
            CompressionConfig::None => None,
            #[cfg(feature = "compression_lz4")]
            CompressionConfig::Lz4 => Some((lz4_flex::compress_prepend_size(data), VALUE_FLAG_LZ4)),
            #[cfg(feature = "compression_zstd")]
            CompressionConfig::Zstd { level } => zstd::bulk::compress(data, level)
                .ok()
                .map(|c| (c, VALUE_FLAG_ZSTD)),
        };

        if let Some((compressed, flags)) = result {
            // Only use compression if it actually saves space (envelope overhead = 5 bytes)
            if VALUE_ENVELOPE_SIZE + compressed.len() < data.len() {
                let mut out = Vec::with_capacity(VALUE_ENVELOPE_SIZE + compressed.len());
                out.push(flags);
                out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                out.extend_from_slice(&compressed);
                return out;
            }
        }
    }

    // Compression not attempted or not beneficial
    store_uncompressed(data)
}

/// Wrap `data` the way a compressed database stores values it did not compress:
/// a 0x00 flags byte followed by the bytes themselves.
pub(crate) fn store_uncompressed(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(UNCOMPRESSED_ENVELOPE_SIZE + data.len());
    out.push(0x00);
    out.extend_from_slice(data);
    out
}

/// Decompress a value read from a compressed database's B-tree.
///
/// Every value in a compressed database has a flags byte prepended:
/// - `0x00` = not compressed -> returns `Cow::Borrowed(&data[1..])` (zero-copy)
/// - `0x03` / `0x05` = compressed -> returns `Cow::Owned(decompressed)`
///
/// **Only call this for values from compressed databases.** Values from
/// uncompressed databases have no flags byte and must not be passed here.
#[allow(unused_variables)]
pub(crate) fn decompress_value(data: &[u8]) -> Result<Cow<'_, [u8]>> {
    if data.is_empty() {
        return Ok(Cow::Borrowed(data));
    }
    if data[0] & VALUE_FLAG_COMPRESSED == 0 {
        // Not compressed -- strip the flags byte, return remaining data
        return Ok(Cow::Borrowed(&data[1..]));
    }

    if data.len() < VALUE_ENVELOPE_SIZE {
        return Err(StorageError::format_error(
            "compressed value too short for envelope header",
        ));
    }

    let flags = data[0];
    let original_size = u32::from_le_bytes(data[1..5].try_into().unwrap()) as usize;
    let compressed_data = &data[VALUE_ENVELOPE_SIZE..];

    // `original_size` is five bytes off disk and it is a *capacity*: zstd
    // hands it straight to `Vec::with_capacity`, which allocates before any
    // byte of the compressed stream is examined and so before the stream can
    // be found to be too short. A crafted envelope of 0xFFFFFFFF asks for 4GiB
    // and aborts the process.
    //
    // `zstd::bulk::decompress` looks like it defends against this -- it takes
    // `min(upper_bound(data), capacity)` -- but `upper_bound` returns `None`
    // unless zstd's `experimental` feature is on, which it is not here, so the
    // capacity is used verbatim.
    //
    // The bound is not a guess about compression ratios. `original_size` is
    // the pre-compression length of a value, and the write path already
    // refuses any value longer than `MAX_VALUE_LENGTH` (`table.rs` and
    // `multimap_table.rs`). Enforcing the same limit on the way back in
    // rejects nothing this database could have written.
    if original_size > MAX_VALUE_LENGTH {
        return Err(StorageError::Corrupted(format!(
            "compressed value claims {original_size} bytes, above the {MAX_VALUE_LENGTH}-byte maximum value length"
        )));
    }

    let algo_bits = flags & 0x06; // bits 1-2
    // Below that, a few bytes could still claim gigabytes, which a small device
    // does not have. So the claim is compared with the most that so many bytes
    // can expand to.
    let max_size = match algo_bits {
        // Each byte adds at most 255 to the length of a match
        0x02 => compressed_data.len().saturating_mul(255),
        // A block has at least 4 bytes, and expands to at most 128 KiB
        _ => (compressed_data.len() / 4 + 1).saturating_mul(128 * 1024),
    };
    if original_size > max_size {
        return Err(StorageError::Corrupted(format!(
            "compressed value claims {original_size} bytes, but {} bytes expand to at most {max_size}",
            compressed_data.len()
        )));
    }
    match algo_bits {
        #[cfg(feature = "compression_lz4")]
        0x02 => {
            // LZ4 carries its own length prefix and allocates from that, not
            // from `original_size`, so bounding `original_size` alone leaves
            // this path open. The two have to agree, and checking it here
            // rather than after decompressing is what keeps the allocation
            // bounded.
            let (prefixed_size, _) =
                lz4_flex::block::uncompressed_size(compressed_data).map_err(|e| {
                    StorageError::Corrupted(format!("LZ4 value has no valid length prefix: {e}"))
                })?;
            if prefixed_size != original_size {
                return Err(StorageError::Corrupted(format!(
                    "LZ4 value length prefix says {prefixed_size} bytes but the envelope says {original_size}"
                )));
            }
            let decompressed =
                lz4_flex::decompress_size_prepended(compressed_data).map_err(|e| {
                    StorageError::Corrupted(format!("LZ4 value decompression failed: {e}"))
                })?;
            if decompressed.len() != original_size {
                return Err(StorageError::Corrupted(format!(
                    "decompressed value size mismatch: expected {original_size}, got {}",
                    decompressed.len()
                )));
            }
            Ok(Cow::Owned(decompressed))
        }
        #[cfg(feature = "compression_zstd")]
        0x04 => {
            let decompressed =
                zstd::bulk::decompress(compressed_data, original_size).map_err(|e| {
                    StorageError::Corrupted(format!("zstd value decompression failed: {e}"))
                })?;
            if decompressed.len() != original_size {
                return Err(StorageError::Corrupted(format!(
                    "decompressed value size mismatch: expected {original_size}, got {}",
                    decompressed.len()
                )));
            }
            Ok(Cow::Owned(decompressed))
        }
        #[cfg(not(feature = "compression_lz4"))]
        0x02 => Err(StorageError::invalid_config(
            "value uses LZ4 compression but compression_lz4 feature is not enabled",
        )),
        #[cfg(not(feature = "compression_zstd"))]
        0x04 => Err(StorageError::invalid_config(
            "value uses zstd compression but compression_zstd feature is not enabled",
        )),
        _ => Err(StorageError::format_error(format!(
            "unknown value compression algorithm bits: {algo_bits:#04x}"
        ))),
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    fn make_compressible_value(size: usize) -> Vec<u8> {
        (0..size).map(|i| (i % 64) as u8).collect()
    }

    #[test]
    fn value_no_compression_passthrough() {
        let data = make_compressible_value(1024);
        let result = compress_value(&data, CompressionConfig::None);
        assert_eq!(result, data);
    }

    #[cfg(feature = "compression_lz4")]
    #[test]
    fn value_small_skipped() {
        let data = make_compressible_value(32); // below MIN_VALUE_COMPRESS_SIZE
        let result = compress_value(&data, CompressionConfig::Lz4);
        // Flags byte (0x00) prepended, original data follows
        assert_eq!(result.len(), data.len() + 1);
        assert_eq!(result[0], 0x00);
        assert_eq!(&result[1..], &data[..]);
        // Round-trip through decompress
        let decompressed = decompress_value(&result).unwrap();
        assert_eq!(decompressed.as_ref(), &data[..]);
    }

    #[cfg(feature = "compression_lz4")]
    #[test]
    fn value_lz4_round_trip() {
        let data = make_compressible_value(1536); // embedding-sized
        let compressed = compress_value(&data, CompressionConfig::Lz4);
        assert!(compressed.len() < data.len(), "should be smaller");
        assert_eq!(compressed[0] & VALUE_FLAG_COMPRESSED, VALUE_FLAG_COMPRESSED);

        let decompressed = decompress_value(&compressed).unwrap();
        assert_eq!(decompressed.as_ref(), &data[..]);
    }

    #[cfg(feature = "compression_zstd")]
    #[test]
    fn value_zstd_round_trip() {
        let data = make_compressible_value(1536);
        let compressed = compress_value(&data, CompressionConfig::Zstd { level: 3 });
        assert!(compressed.len() < data.len(), "should be smaller");

        let decompressed = decompress_value(&compressed).unwrap();
        assert_eq!(decompressed.as_ref(), &data[..]);
    }

    #[test]
    fn value_uncompressed_decompress_noop() {
        let data = vec![0x00, 0x41, 0x42, 0x43]; // flags=0x00 -> not compressed
        let result = decompress_value(&data).unwrap();
        assert!(matches!(result, Cow::Borrowed(_)));
        // Flags byte stripped: returns &data[1..]
        assert_eq!(result.as_ref(), &[0x41, 0x42, 0x43]);
    }

    #[test]
    fn value_empty_decompress_noop() {
        let result = decompress_value(&[]).unwrap();
        assert!(matches!(result, Cow::Borrowed(_)));
        assert!(result.is_empty());
    }
    /// A crafted envelope must not be able to name its own allocation size.
    ///
    /// `original_size` is five bytes off disk and zstd passes it straight to
    /// `Vec::with_capacity`, so 0xFFFFFFFF asks for 4GiB before a single byte
    /// of the (here, three-byte) payload is looked at. That is an abort, not
    /// an error return. The bound is `MAX_VALUE_LENGTH`, which the write path
    /// already enforces, so nothing this database could have written is
    /// refused.
    #[test]
    fn an_envelope_claiming_more_than_the_maximum_value_length_is_rejected() {
        for algo in [0x02u8, 0x04u8] {
            let mut envelope = alloc::vec![VALUE_FLAG_COMPRESSED | algo];
            envelope.extend_from_slice(&u32::MAX.to_le_bytes());
            envelope.extend_from_slice(&[0u8, 0, 0]);

            let error = decompress_value(&envelope).unwrap_err();
            assert!(
                format!("{error:?}").contains("maximum value length"),
                "algo {algo:#04x}: unexpected error {error:?}"
            );
        }
    }

    /// LZ4 allocates from its own length prefix rather than from
    /// `original_size`, so the envelope bound alone does not cover it. The two
    /// have to agree, and the check has to happen before decompression.
    #[cfg(feature = "compression_lz4")]
    #[test]
    fn an_lz4_length_prefix_disagreeing_with_the_envelope_is_rejected() {
        let data = make_compressible_value(4096);
        let mut envelope = compress_value(&data, CompressionConfig::Lz4);
        assert_eq!(envelope[0] & 0x06, 0x02, "expected an LZ4 value");

        // Round trips before tampering, so the fixture is sound.
        assert_eq!(decompress_value(&envelope).unwrap().as_ref(), &data[..]);

        // Overwrite LZ4's own 4-byte prefix, which sits after the envelope.
        let prefix = VALUE_ENVELOPE_SIZE;
        envelope[prefix..prefix + 4].copy_from_slice(&u32::MAX.to_le_bytes());

        let error = decompress_value(&envelope).unwrap_err();
        assert!(
            format!("{error:?}").contains("length prefix"),
            "unexpected error {error:?}"
        );
    }

    /// The bound must not reject a value the database would actually store.
    #[test]
    fn a_few_bytes_cannot_claim_gigabytes() {
        for (algorithm, limit) in [(0x02, 32 * 255u32), (0x04, 9 * 128 * 1024)] {
            let mut envelope = alloc::vec![VALUE_FLAG_COMPRESSED | algorithm];
            envelope.extend_from_slice(&(limit + 1).to_le_bytes());
            envelope.extend_from_slice(&[0; 32]);
            let error = decompress_value(&envelope).unwrap_err();
            assert!(error.to_string().contains("expand to at most"), "{error}");
        }
    }

    /// The most that can be compressed is still accepted.
    #[test]
    fn zeros_round_trip() {
        #[allow(unused_mut)]
        let mut algorithms = alloc::vec![CompressionConfig::None];
        #[cfg(feature = "compression_lz4")]
        algorithms.push(CompressionConfig::Lz4);
        #[cfg(feature = "compression_zstd")]
        algorithms.extend([1, 3, 19].map(|level| CompressionConfig::Zstd { level }));
        for algorithm in algorithms {
            for size in [1, 64, 1000, 128 * 1024, 128 * 1024 + 1, 20_000_000] {
                let data = alloc::vec![0; size];
                let stored = compress_value(&data, algorithm);
                if algorithm.is_enabled() {
                    assert!(decompress_value(&stored).unwrap() == data);
                }
            }
        }
    }

    #[test]
    fn an_ordinary_compressed_value_still_round_trips() {
        let data = make_compressible_value(64 * 1024);
        let configs = [
            #[cfg(feature = "compression_lz4")]
            CompressionConfig::Lz4,
            #[cfg(feature = "compression_zstd")]
            CompressionConfig::Zstd { level: 3 },
        ];
        for config in configs {
            let envelope = compress_value(&data, config);
            assert_eq!(decompress_value(&envelope).unwrap().as_ref(), &data[..]);
        }
    }
}
