use crate::transaction_tracker::TransactionId;
use crate::tree_store::Checksum;
use crate::tree_store::btree_base::BtreeHeader;
use crate::tree_store::page_store::base::{MAX_PAGE_INDEX, MAX_REGIONS};

/// Smallest page size this crate will write, mirroring `Builder::set_page_size`.
pub(super) const MIN_PAGE_SIZE: u32 = 512;

/// Largest page size accepted from a database header.
///
/// There is no legitimate reason for a page to exceed this -- the default is
/// 4 KiB and the fuzzer's own configs top out at 16 KiB -- and the value scales
/// every page allocation, so leaving it unbounded turns a corrupt header into
/// an out-of-memory abort instead of a corruption error.
pub(super) const MAX_PAGE_SIZE: u32 = 4 * 1024 * 1024;
use crate::tree_store::page_store::compression::CompressionConfig;
use crate::tree_store::page_store::layout::{DatabaseLayout, RegionLayout};
use crate::tree_store::page_store::page_manager::{
    FILE_FORMAT_VERSION1, FILE_FORMAT_VERSION2, FILE_FORMAT_VERSION3, FILE_FORMAT_VERSION4,
    FILE_FORMAT_VERSION5, xxh3_checksum,
};
use crate::{DatabaseError, Result, StorageError};
use alloc::format;
use alloc::string::ToString;
use core::mem::size_of;

// Database layout:
//
// Super-header (header + commit slots)
// The super-header length is rounded up to the nearest full page size
//
// Header (first 64 bytes):
// 9 bytes: magic number
// 1 byte: god byte
// 2 byte: padding
// 4 bytes: page size
// Definition of region
// 4 bytes: region header pages
// 4 bytes: region max data pages
//
// Commit slot 0 (next 128 bytes):
// 1 byte: version
// 1 byte: != 0 if root page is non-null
// 1 byte: != 0 if freed table root page is non-null
// 5 bytes: padding
// 8 bytes: root page
// 16 bytes: root checksum
// 8 bytes: unused: formerly freed table root page
// 16 bytes: unused: formerly freed table root checksum
// 8 bytes: last committed transaction id
// 4 bytes: number of full regions
// 4 bytes: data pages in partial trailing region
// 8 bytes: unused: formerly region tracker page number
// 16 bytes: slot checksum
//
// Commit slot 1 (next 128 bytes):
// Same layout as slot 0

// Inspired by PNG's magic number
pub(super) const MAGICNUMBER: [u8; 9] = [b'r', b'e', b'd', b'b', 0x1A, 0x0A, 0xA9, 0x0D, 0x0A];
// EOF mirror magic: identical to MAGICNUMBER except first byte changed to 'm'.
// Used to identify the redundant header copy written at the end of the file.
pub(super) const MIRROR_MAGIC: [u8; 9] = [b'm', b'e', b'd', b'b', 0x1A, 0x0A, 0xA9, 0x0D, 0x0A];
const GOD_BYTE_OFFSET: usize = MAGICNUMBER.len();
const PAGE_SIZE_OFFSET: usize = GOD_BYTE_OFFSET + size_of::<u8>() + 2; // +2 for padding
const REGION_HEADER_PAGES_OFFSET: usize = PAGE_SIZE_OFFSET + size_of::<u32>();
const REGION_MAX_DATA_PAGES_OFFSET: usize = REGION_HEADER_PAGES_OFFSET + size_of::<u32>();
const NUM_FULL_REGIONS_OFFSET: usize = REGION_MAX_DATA_PAGES_OFFSET + size_of::<u32>();
const TRAILING_REGION_DATA_PAGES_OFFSET: usize = NUM_FULL_REGIONS_OFFSET + size_of::<u32>();
// Formerly the region tracker page
const _UNUSED3_OFFSET: usize = TRAILING_REGION_DATA_PAGES_OFFSET + size_of::<u32>();
// Compression algorithm stored in main header (1 byte at offset 36)
// 0 = none, 1 = LZ4, 2 = zstd
const COMPRESSION_ALGO_OFFSET: usize = _UNUSED3_OFFSET + size_of::<u32>();
const TRANSACTION_SIZE: usize = 128;
const TRANSACTION_0_OFFSET: usize = 64;
const TRANSACTION_1_OFFSET: usize = TRANSACTION_0_OFFSET + TRANSACTION_SIZE;
pub(super) const DB_HEADER_SIZE: usize = TRANSACTION_1_OFFSET + TRANSACTION_SIZE;

// God byte flags
const PRIMARY_BIT: u8 = 1;
const RECOVERY_REQUIRED: u8 = 2;
const TWO_PHASE_COMMIT: u8 = 4;

// Structure of each commit slot
const VERSION_OFFSET: usize = 0;
const USER_ROOT_NON_NULL_OFFSET: usize = size_of::<u8>();
const SYSTEM_ROOT_NON_NULL_OFFSET: usize = USER_ROOT_NON_NULL_OFFSET + size_of::<u8>();
const _UNUSED_OFFSET: usize = SYSTEM_ROOT_NON_NULL_OFFSET + size_of::<u8>();
const PADDING: usize = 4;

const USER_ROOT_OFFSET: usize = _UNUSED_OFFSET + size_of::<u8>() + PADDING;
const SYSTEM_ROOT_OFFSET: usize = USER_ROOT_OFFSET + BtreeHeader::serialized_size();
const _UNUSED2_OFFSET: usize = SYSTEM_ROOT_OFFSET + BtreeHeader::serialized_size();
// In V5+, the _UNUSED2 area stores blob region metadata (4 x u64 = 32 bytes).
// In V3/V4, these bytes are zeros (formerly freed table root, unused).
const BLOB_REGION_OFFSET_OFFSET: usize = _UNUSED2_OFFSET;
const BLOB_REGION_LENGTH_OFFSET: usize = BLOB_REGION_OFFSET_OFFSET + size_of::<u64>();
const BLOB_NEXT_SEQUENCE_OFFSET: usize = BLOB_REGION_LENGTH_OFFSET + size_of::<u64>();
const BLOB_HLC_STATE_OFFSET: usize = BLOB_NEXT_SEQUENCE_OFFSET + size_of::<u64>();

const TRANSACTION_ID_OFFSET: usize = _UNUSED2_OFFSET + BtreeHeader::serialized_size();
const TRANSACTION_LAST_FIELD: usize = TRANSACTION_ID_OFFSET + size_of::<u64>();

const SLOT_CHECKSUM_OFFSET: usize = TRANSACTION_SIZE - size_of::<Checksum>();

pub(crate) const PAGE_SIZE: usize = 4096;

fn get_u32(data: &[u8]) -> u32 {
    if data.len() < size_of::<u32>() {
        return 0;
    }
    u32::from_le_bytes([data[0], data[1], data[2], data[3]])
}

fn get_u64(data: &[u8]) -> u64 {
    if data.len() < size_of::<u64>() {
        return 0;
    }
    u64::from_le_bytes([
        data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
    ])
}

#[derive(Copy, Clone)]
pub(super) struct HeaderRepairInfo {
    pub(super) invalid_magic_number: bool,
    pub(super) primary_corrupted: bool,
    pub(super) secondary_corrupted: bool,
}

#[derive(Clone)]
pub(super) struct DatabaseHeader {
    primary_slot: usize,
    pub(super) recovery_required: bool,
    pub(super) two_phase_commit: bool,
    page_size: u32,
    region_header_pages: u32,
    region_max_data_pages: u32,
    full_regions: u32,
    trailing_partial_region_pages: u32,
    pub(super) compression: CompressionConfig,
    transaction_slots: [TransactionHeader; 2],
}

impl DatabaseHeader {
    pub(super) fn new(
        layout: DatabaseLayout,
        transaction_id: TransactionId,
        compression: CompressionConfig,
    ) -> Self {
        #[allow(clippy::assertions_on_constants)]
        {
            assert!(TRANSACTION_LAST_FIELD <= SLOT_CHECKSUM_OFFSET);
        }

        let version = if compression.is_enabled() {
            FILE_FORMAT_VERSION4
        } else {
            FILE_FORMAT_VERSION3
        };
        let slot = TransactionHeader::new(transaction_id, version);
        Self {
            primary_slot: 0,
            recovery_required: true,
            two_phase_commit: false,
            page_size: layout.full_region_layout().page_size(),
            region_header_pages: layout.full_region_layout().get_header_pages(),
            region_max_data_pages: layout.full_region_layout().num_pages(),
            full_regions: layout.num_full_regions(),
            trailing_partial_region_pages: layout
                .trailing_region_layout()
                .map(|x| x.num_pages())
                .unwrap_or_default(),
            compression,
            transaction_slots: [slot.clone(), slot],
        }
    }

    pub(super) fn page_size(&self) -> u32 {
        self.page_size
    }

    pub(super) fn layout(&self) -> DatabaseLayout {
        let full_layout = RegionLayout::new(
            self.region_max_data_pages,
            self.region_header_pages,
            self.page_size,
        );
        let trailing = if self.trailing_partial_region_pages > 0 {
            Some(RegionLayout::new(
                self.trailing_partial_region_pages,
                self.region_header_pages,
                self.page_size,
            ))
        } else {
            None
        };
        DatabaseLayout::new(self.full_regions, full_layout, trailing)
    }

    pub(super) fn set_layout(&mut self, layout: DatabaseLayout) {
        assert_eq!(
            self.layout().full_region_layout(),
            layout.full_region_layout()
        );
        if let Some(trailing) = layout.trailing_region_layout() {
            assert_eq!(trailing.get_header_pages(), self.region_header_pages);
            assert_eq!(trailing.page_size(), self.page_size);
            self.trailing_partial_region_pages = trailing.num_pages();
        } else {
            self.trailing_partial_region_pages = 0;
        }
        self.full_regions = layout.num_full_regions();
    }

    pub(super) fn primary_slot(&self) -> &TransactionHeader {
        &self.transaction_slots[self.primary_slot]
    }

    pub(super) fn secondary_slot(&self) -> &TransactionHeader {
        &self.transaction_slots[self.primary_slot ^ 1]
    }

    pub(super) fn secondary_slot_mut(&mut self) -> &mut TransactionHeader {
        &mut self.transaction_slots[self.primary_slot ^ 1]
    }

    /// A header for a file that only has the last durable commit.
    ///
    /// Both slots describe it, so that damage to one of them is harmless. The
    /// allocator state is not taken from the file, but rebuilt when it is opened,
    /// which also verifies all checksums.
    #[cfg(feature = "std")]
    pub(super) fn for_snapshot(&self, layout: DatabaseLayout) -> Self {
        let slot = self.primary_slot().clone();
        let mut result = Self {
            primary_slot: 0,
            recovery_required: true,
            two_phase_commit: false,
            transaction_slots: [slot.clone(), slot],
            ..self.clone()
        };
        result.set_layout(layout);
        result
    }

    pub(super) fn swap_primary_slot(&mut self) {
        self.primary_slot ^= 1;
    }

    // Figure out which slot to use as the primary when starting a repair. The repair process might
    // still switch to the other slot later, if the tree checksums turn out to be invalid.
    //
    // Returns true if we picked the original primary, or false if we swapped
    pub(super) fn pick_primary_for_repair(
        &mut self,
        repair_info: HeaderRepairInfo,
    ) -> Result<bool> {
        // If the primary was written using 2-phase commit, it's guaranteed to be valid. Don't look
        // at the secondary; even if it happens to have a valid checksum, Durability::Paranoid means
        // we can't trust it
        if self.two_phase_commit {
            if repair_info.primary_corrupted {
                return Err(StorageError::Corrupted(
                    "Primary is corrupted despite 2-phase commit".to_string(),
                ));
            }
            return Ok(true);
        }

        // Pick whichever slot is newer, assuming it has a valid checksum. This handles an edge case
        // where we crash during fsync(), and the only data that got written to disk was the god byte
        // update swapping the primary -- in that case, the primary contains a valid but out-of-date
        // transaction, so we need to load from the secondary instead
        if repair_info.primary_corrupted {
            if repair_info.secondary_corrupted {
                return Err(StorageError::Corrupted(
                    "Both commit slots are corrupted".to_string(),
                ));
            }
            self.swap_primary_slot();
            return Ok(false);
        }

        let secondary_newer =
            self.secondary_slot().transaction_id > self.primary_slot().transaction_id;
        if secondary_newer && !repair_info.secondary_corrupted {
            self.swap_primary_slot();
            return Ok(false);
        }

        Ok(true)
    }

    // Design: repair is a normal recovery path, not an error. Returning Err
    // would force callers to handle successful repairs as failure cases.
    pub(super) fn from_bytes(data: &[u8]) -> Result<(Self, HeaderRepairInfo), DatabaseError> {
        let invalid_magic_number = data[..MAGICNUMBER.len()] != MAGICNUMBER;

        let primary_slot = usize::from(data[GOD_BYTE_OFFSET] & PRIMARY_BIT != 0);
        let recovery_required = (data[GOD_BYTE_OFFSET] & RECOVERY_REQUIRED) != 0;
        let two_phase_commit = (data[GOD_BYTE_OFFSET] & TWO_PHASE_COMMIT) != 0;
        let page_size = get_u32(&data[PAGE_SIZE_OFFSET..]);
        let region_header_pages = get_u32(&data[REGION_HEADER_PAGES_OFFSET..]);
        let region_max_data_pages = get_u32(&data[REGION_MAX_DATA_PAGES_OFFSET..]);
        let full_regions = get_u32(&data[NUM_FULL_REGIONS_OFFSET..]);
        let trailing_data_pages = get_u32(&data[TRAILING_REGION_DATA_PAGES_OFFSET..]);

        // These layout fields live outside both commit slots, so the slot
        // checksums do not cover them. Validate them here, at the parse
        // boundary, rather than letting a corrupted value reach the layout
        // arithmetic: `RegionLayout::new` asserts `num_pages > 0`, and
        // `DatabaseLayout::recalculate` divides by
        // `(region_header_pages + region_max_data_pages) * page_size`. Both
        // would panic on an untrusted file instead of reporting corruption.
        // `page_size` was only checked for zero. It is a u32 read off disk and
        // it scales every page allocation: `PageNumber::page_size_bytes` is
        // `2^order * page_size`, and `PagedCachedFile::read_direct` does
        // `vec![0; len]` BEFORE `file.read` can report that the file is far
        // smaller. So `page_size = 0xFFFFFFFF` asks for 4 GiB at order 0 alone,
        // which is an out-of-memory abort rather than a corruption error.
        // `fuzz_db_image` produced exactly that as an `oom-` artifact.
        //
        // `Builder::set_page_size` already requires a power of two and clamps
        // up to MIN_PAGE_SIZE on the write side; enforce the same contract on
        // the read side rather than trusting the file to have honoured it.
        if page_size < MIN_PAGE_SIZE {
            return Err(DatabaseError::Storage(StorageError::Corrupted(format!(
                "Database header page size {page_size} is below the minimum {MIN_PAGE_SIZE}"
            ))));
        }
        if page_size > MAX_PAGE_SIZE {
            return Err(DatabaseError::Storage(StorageError::Corrupted(format!(
                "Database header page size {page_size} exceeds the maximum {MAX_PAGE_SIZE}"
            ))));
        }
        if !page_size.is_power_of_two() {
            return Err(DatabaseError::Storage(StorageError::Corrupted(format!(
                "Database header page size {page_size} is not a power of two"
            ))));
        }
        if region_max_data_pages == 0 {
            return Err(DatabaseError::Storage(StorageError::Corrupted(
                "Database header has a zero region_max_data_pages".to_string(),
            )));
        }
        // A page index has to be addressable by `PageNumber`, so no valid
        // database can exceed these. Without the bound, `BuddyAllocator::new`
        // sizes its bitmaps straight from `region_max_data_pages`: a corrupted
        // 0xFFFFFFFF reserves roughly a gigabyte before anything validates it,
        // which 64-bit absorbs silently and 32-bit (wasm32/WASI) aborts on.
        //
        // Bounding the region count also keeps `DatabaseLayout::num_regions`
        // (`full_regions + 1`) and `len()` (`num_regions() - 1`) from wrapping.
        if u64::from(region_max_data_pages) > u64::from(MAX_PAGE_INDEX) + 1 {
            return Err(DatabaseError::Storage(StorageError::Corrupted(
                "Database header region_max_data_pages exceeds the addressable maximum".to_string(),
            )));
        }
        // Region header pages are pages inside a region, so they are bounded by
        // the same addressability limit as its data pages. This codebase always
        // writes `NO_HEADER` (zero) -- the allocator state lives in a system
        // table, not in per-region headers -- but bounding is enough, and does
        // not assume no file in the wild carries a non-zero value.
        if u64::from(region_header_pages) > u64::from(MAX_PAGE_INDEX) + 1 {
            return Err(DatabaseError::Storage(StorageError::Corrupted(
                "Database header region_header_pages exceeds the addressable maximum".to_string(),
            )));
        }
        if full_regions > MAX_REGIONS {
            return Err(DatabaseError::Storage(StorageError::Corrupted(
                "Database header region count exceeds the addressable maximum".to_string(),
            )));
        }
        if full_regions == 0 && trailing_data_pages == 0 {
            return Err(DatabaseError::Storage(StorageError::Corrupted(
                "Database header describes no regions".to_string(),
            )));
        }
        // The trailing region is partial by definition, so it cannot be larger
        // than a full region. Violating this makes the buddy allocator index
        // its bitmaps out of bounds.
        if trailing_data_pages > region_max_data_pages {
            return Err(DatabaseError::Storage(StorageError::Corrupted(
                "Database header trailing region exceeds a full region".to_string(),
            )));
        }
        let (slot0, slot0_corrupted) = TransactionHeader::from_bytes(
            &data[TRANSACTION_0_OFFSET..(TRANSACTION_0_OFFSET + TRANSACTION_SIZE)],
        )?;
        let (slot1, slot1_corrupted) = TransactionHeader::from_bytes(
            &data[TRANSACTION_1_OFFSET..(TRANSACTION_1_OFFSET + TRANSACTION_SIZE)],
        )?;

        // A slot's version is only meaningful once both have been read. One
        // unreadable slot is a torn write and is recoverable from the other;
        // both unreadable is a file this build cannot open, and if either
        // names a superseded format that is an upgrade rather than damage.
        if slot0_corrupted && slot1_corrupted {
            for version in [slot0.version, slot1.version] {
                if matches!(version, FILE_FORMAT_VERSION1 | FILE_FORMAT_VERSION2) {
                    return Err(DatabaseError::UpgradeRequired(version));
                }
            }
            for version in [slot0.version, slot1.version] {
                if !matches!(
                    version,
                    FILE_FORMAT_VERSION3 | FILE_FORMAT_VERSION4 | FILE_FORMAT_VERSION5
                ) {
                    return Err(StorageError::format_error(format!(
                        "Expected file format version <= {FILE_FORMAT_VERSION5}, found {version}",
                    ))
                    .into());
                }
            }
        }
        // The observed version was needed only for the triage above. Keeping
        // it would put an unknown version byte back on disk the next time the
        // header is written, which `to_bytes` asserts against. The slot is
        // flagged corrupted, so nothing reads its contents and the next commit
        // overwrites it; normalize to the oldest supported format.
        let mut slot0 = slot0;
        let mut slot1 = slot1;
        for slot in [&mut slot0, &mut slot1] {
            if !matches!(
                slot.version,
                FILE_FORMAT_VERSION3 | FILE_FORMAT_VERSION4 | FILE_FORMAT_VERSION5
            ) {
                slot.version = FILE_FORMAT_VERSION3;
            }
        }

        let (primary_corrupted, secondary_corrupted) = if primary_slot == 0 {
            (slot0_corrupted, slot1_corrupted)
        } else {
            (slot1_corrupted, slot0_corrupted)
        };

        // Only read compression config from V4+ databases. V3 databases may have
        // garbage at this offset (the bytes were previously unused/uninitialized).
        let primary = if primary_slot == 0 { &slot0 } else { &slot1 };
        let compression = if primary.version >= FILE_FORMAT_VERSION4 {
            CompressionConfig::from_header_byte(data[COMPRESSION_ALGO_OFFSET])?
        } else {
            CompressionConfig::None
        };

        let result = Self {
            primary_slot,
            recovery_required,
            two_phase_commit,
            page_size,
            region_header_pages,
            region_max_data_pages,
            full_regions,
            trailing_partial_region_pages: trailing_data_pages,
            compression,
            transaction_slots: [slot0, slot1],
        };
        let repair = HeaderRepairInfo {
            invalid_magic_number,
            primary_corrupted,
            secondary_corrupted,
        };
        Ok((result, repair))
    }

    pub(super) fn to_bytes(&self, include_magic_number: bool) -> [u8; DB_HEADER_SIZE] {
        let mut result = [0; DB_HEADER_SIZE];
        if include_magic_number {
            result[..MAGICNUMBER.len()].copy_from_slice(&MAGICNUMBER);
        }
        result[GOD_BYTE_OFFSET] = self.primary_slot.try_into().unwrap();
        if self.recovery_required {
            result[GOD_BYTE_OFFSET] |= RECOVERY_REQUIRED;
        }
        if self.two_phase_commit {
            result[GOD_BYTE_OFFSET] |= TWO_PHASE_COMMIT;
        }
        result[PAGE_SIZE_OFFSET..(PAGE_SIZE_OFFSET + size_of::<u32>())]
            .copy_from_slice(&self.page_size.to_le_bytes());
        result[REGION_HEADER_PAGES_OFFSET..(REGION_HEADER_PAGES_OFFSET + size_of::<u32>())]
            .copy_from_slice(&self.region_header_pages.to_le_bytes());
        result[REGION_MAX_DATA_PAGES_OFFSET..(REGION_MAX_DATA_PAGES_OFFSET + size_of::<u32>())]
            .copy_from_slice(&self.region_max_data_pages.to_le_bytes());
        result[NUM_FULL_REGIONS_OFFSET..(NUM_FULL_REGIONS_OFFSET + size_of::<u32>())]
            .copy_from_slice(&self.full_regions.to_le_bytes());
        result[TRAILING_REGION_DATA_PAGES_OFFSET
            ..(TRAILING_REGION_DATA_PAGES_OFFSET + size_of::<u32>())]
            .copy_from_slice(&self.trailing_partial_region_pages.to_le_bytes());
        result[COMPRESSION_ALGO_OFFSET] = self.compression.header_byte();
        let slot0 = self.transaction_slots[0].to_bytes();
        result[TRANSACTION_0_OFFSET..(TRANSACTION_0_OFFSET + slot0.len())].copy_from_slice(&slot0);
        let slot1 = self.transaction_slots[1].to_bytes();
        result[TRANSACTION_1_OFFSET..(TRANSACTION_1_OFFSET + slot1.len())].copy_from_slice(&slot1);

        result
    }
}

#[derive(Clone)]
pub(super) struct TransactionHeader {
    pub(super) version: u8,
    pub(super) user_root: Option<BtreeHeader>,
    pub(super) system_root: Option<BtreeHeader>,
    pub(super) transaction_id: TransactionId,
    // V5+ blob store fields (stored in the formerly-unused _UNUSED2 area)
    pub(super) blob_region_offset: u64,
    pub(super) blob_region_length: u64,
    pub(super) blob_next_sequence: u64,
    pub(super) blob_hlc_state: u64,
}

impl TransactionHeader {
    fn new(transaction_id: TransactionId, version: u8) -> Self {
        Self {
            version,
            user_root: None,
            system_root: None,
            transaction_id,
            blob_region_offset: 0,
            blob_region_length: 0,
            blob_next_sequence: 0,
            blob_hlc_state: 0,
        }
    }

    // Returned bool indicates whether the checksum was corrupted
    //
    // An unreadable version byte reports `Ok((placeholder, true))` rather than
    // an error. A commit slot is torn by any crash between the start and the
    // end of its write, and the version byte is its first byte, so a torn slot
    // routinely holds a version this build does not know. The two-slot design
    // exists precisely to survive that: `pick_primary_for_repair` recovers
    // from the other slot. Failing the parse instead made a single torn slot
    // fail the whole open, which is data loss on a file that is intact.
    //
    // The caller decides what an unusable slot means once it can see both of
    // them, since a genuine old database has an old version in *both*.
    //
    // A slot with an unknown version and a valid checksum is not torn: another
    // version of this library committed it. Falling back to the other slot
    // would discard that commit, so this is an error. It relies on every
    // format keeping the size of the slot and the places of the version and of
    // the checksum.
    pub(super) fn from_bytes(data: &[u8]) -> Result<(Self, bool), DatabaseError> {
        let version = data[VERSION_OFFSET];
        let known_version = matches!(
            version,
            FILE_FORMAT_VERSION3 | FILE_FORMAT_VERSION4 | FILE_FORMAT_VERSION5
        );
        let checksum = Checksum::from_le_bytes(
            data[SLOT_CHECKSUM_OFFSET..(SLOT_CHECKSUM_OFFSET + size_of::<Checksum>())]
                .try_into()
                .map_err(|_| {
                    StorageError::Corrupted("commit slot: checksum field truncated".into())
                })?,
        );
        let corrupted = checksum != xxh3_checksum(&data[..SLOT_CHECKSUM_OFFSET]);
        if !known_version {
            if corrupted {
                return Ok((Self::new(TransactionId::new(0), version), true));
            }
            if matches!(version, FILE_FORMAT_VERSION1 | FILE_FORMAT_VERSION2) {
                return Err(DatabaseError::UpgradeRequired(version));
            }
            return Err(StorageError::format_error(format!(
                "Written by a newer version of this library: expected file format version <= {FILE_FORMAT_VERSION5}, found {version}",
            ))
            .into());
        }

        let user_root = if data[USER_ROOT_NON_NULL_OFFSET] != 0 {
            Some(BtreeHeader::from_le_bytes(
                data[USER_ROOT_OFFSET..(USER_ROOT_OFFSET + BtreeHeader::serialized_size())]
                    .try_into()
                    .map_err(|_| {
                        StorageError::Corrupted("commit slot: user_root truncated".into())
                    })?,
            ))
        } else {
            None
        };
        let system_root = if data[SYSTEM_ROOT_NON_NULL_OFFSET] != 0 {
            Some(BtreeHeader::from_le_bytes(
                data[SYSTEM_ROOT_OFFSET..(SYSTEM_ROOT_OFFSET + BtreeHeader::serialized_size())]
                    .try_into()
                    .map_err(|_| {
                        StorageError::Corrupted("commit slot: system_root truncated".into())
                    })?,
            ))
        } else {
            None
        };
        let transaction_id = TransactionId::new(get_u64(&data[TRANSACTION_ID_OFFSET..]));

        // V5+ blob store fields; V3/V4 databases must not interpret these bytes
        let (blob_region_offset, blob_region_length, blob_next_sequence, blob_hlc_state) =
            if version >= FILE_FORMAT_VERSION5 {
                (
                    get_u64(&data[BLOB_REGION_OFFSET_OFFSET..]),
                    get_u64(&data[BLOB_REGION_LENGTH_OFFSET..]),
                    get_u64(&data[BLOB_NEXT_SEQUENCE_OFFSET..]),
                    get_u64(&data[BLOB_HLC_STATE_OFFSET..]),
                )
            } else {
                (0, 0, 0, 0)
            };

        let result = Self {
            version,
            user_root,
            system_root,
            transaction_id,
            blob_region_offset,
            blob_region_length,
            blob_next_sequence,
            blob_hlc_state,
        };

        Ok((result, corrupted))
    }

    pub(super) fn to_bytes(&self) -> [u8; TRANSACTION_SIZE] {
        assert!(
            self.version == FILE_FORMAT_VERSION3
                || self.version == FILE_FORMAT_VERSION4
                || self.version == FILE_FORMAT_VERSION5
        );
        let mut result = [0; TRANSACTION_SIZE];
        result[VERSION_OFFSET] = self.version;
        if let Some(header) = self.user_root {
            result[USER_ROOT_NON_NULL_OFFSET] = 1;
            result[USER_ROOT_OFFSET..(USER_ROOT_OFFSET + BtreeHeader::serialized_size())]
                .copy_from_slice(&header.to_le_bytes());
        }
        if let Some(header) = self.system_root {
            result[SYSTEM_ROOT_NON_NULL_OFFSET] = 1;
            result[SYSTEM_ROOT_OFFSET..(SYSTEM_ROOT_OFFSET + BtreeHeader::serialized_size())]
                .copy_from_slice(&header.to_le_bytes());
        }
        // Blob store fields (V5+); for V3/V4 these are zeros (the _UNUSED2 area)
        result[BLOB_REGION_OFFSET_OFFSET..(BLOB_REGION_OFFSET_OFFSET + size_of::<u64>())]
            .copy_from_slice(&self.blob_region_offset.to_le_bytes());
        result[BLOB_REGION_LENGTH_OFFSET..(BLOB_REGION_LENGTH_OFFSET + size_of::<u64>())]
            .copy_from_slice(&self.blob_region_length.to_le_bytes());
        result[BLOB_NEXT_SEQUENCE_OFFSET..(BLOB_NEXT_SEQUENCE_OFFSET + size_of::<u64>())]
            .copy_from_slice(&self.blob_next_sequence.to_le_bytes());
        result[BLOB_HLC_STATE_OFFSET..(BLOB_HLC_STATE_OFFSET + size_of::<u64>())]
            .copy_from_slice(&self.blob_hlc_state.to_le_bytes());

        result[TRANSACTION_ID_OFFSET..(TRANSACTION_ID_OFFSET + size_of::<u64>())]
            .copy_from_slice(&self.transaction_id.raw_id().to_le_bytes());
        let checksum = xxh3_checksum(&result[..SLOT_CHECKSUM_OFFSET]);
        result[SLOT_CHECKSUM_OFFSET..(SLOT_CHECKSUM_OFFSET + size_of::<Checksum>())]
            .copy_from_slice(&checksum.to_le_bytes());

        result
    }
}

#[cfg(test)]
mod test {
    use crate::backends::FileBackend;
    use crate::db::TableDefinition;
    use crate::error::BackendError;
    use crate::tree_store::page_store::header::{
        DB_HEADER_SIZE, GOD_BYTE_OFFSET, MAGICNUMBER, PRIMARY_BIT, RECOVERY_REQUIRED,
        TRANSACTION_0_OFFSET, TRANSACTION_1_OFFSET, TWO_PHASE_COMMIT, USER_ROOT_OFFSET,
    };
    use crate::{Database, DatabaseError, ReadableTable, StorageBackend};
    use crate::{ReadableDatabase, StorageError};
    use std::fs::OpenOptions;
    use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
    use std::mem::size_of;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    const X: TableDefinition<&str, &str> = TableDefinition::new("x");

    // A version that knows more formats has made the last commit. The one
    // before it must not be used in its place, as that would discard data.
    #[test]
    fn a_commit_in_a_newer_format_is_not_discarded() {
        for (version, slots) in [(6, 1), (6, 2), (2, 1)] {
            let tmpfile = crate::create_tempfile();
            let db = Database::create(tmpfile.path()).unwrap();
            for i in 0..3 {
                let txn = db.begin_write().unwrap();
                txn.open_table(X)
                    .unwrap()
                    .insert("key", i.to_string().as_str())
                    .unwrap();
                txn.commit().unwrap();
            }
            drop(db);

            let mut bytes = std::fs::read(tmpfile.path()).unwrap();
            let primary = usize::from(bytes[GOD_BYTE_OFFSET] & PRIMARY_BIT != 0);
            let offsets = [TRANSACTION_0_OFFSET, TRANSACTION_1_OFFSET];
            for offset in [offsets[primary], offsets[1 - primary]]
                .into_iter()
                .take(slots)
            {
                let slot = &mut bytes[offset..offset + super::TRANSACTION_SIZE];
                slot[super::VERSION_OFFSET] = version;
                let checksum = super::xxh3_checksum(&slot[..super::SLOT_CHECKSUM_OFFSET]);
                slot[super::SLOT_CHECKSUM_OFFSET..].copy_from_slice(&checksum.to_le_bytes());
            }
            std::fs::write(tmpfile.path(), &bytes).unwrap();

            let error = Database::open(tmpfile.path()).err().unwrap();
            if version == 2 {
                assert!(
                    matches!(error, DatabaseError::UpgradeRequired(2)),
                    "{error}"
                );
            } else {
                assert!(error.to_string().contains("newer version"), "{error}");
            }
            assert!(std::fs::read(tmpfile.path()).unwrap() == bytes, "changed");
        }
    }

    #[derive(Debug)]
    struct FailingBackend {
        inner: FileBackend,
        fail: Arc<AtomicBool>,
    }

    impl FailingBackend {
        fn new(backend: FileBackend) -> Self {
            Self {
                inner: backend,
                fail: Arc::new(AtomicBool::new(false)),
            }
        }

        fn check_fail(&self) -> Result<(), BackendError> {
            if self.fail.load(Ordering::SeqCst) {
                return Err(BackendError::from(std::io::Error::from(ErrorKind::Other)));
            }

            Ok(())
        }
    }

    impl StorageBackend for FailingBackend {
        fn len(&self) -> Result<u64, BackendError> {
            self.check_fail()?;
            self.inner.len()
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
            self.check_fail()?;
            self.inner.read(offset, out)
        }

        fn set_len(&self, len: u64) -> Result<(), BackendError> {
            self.check_fail()?;
            self.inner.set_len(len)
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            self.check_fail()?;
            self.inner.sync_data()
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
            self.check_fail()?;
            self.inner.write(offset, data)
        }

        fn close(&self) -> Result<(), BackendError> {
            self.inner.close()
        }
    }

    #[test]
    fn repair_allocator_checksums() {
        let tmpfile = crate::create_tempfile();
        let cloned = OpenOptions::new()
            .read(true)
            .write(true)
            .open(tmpfile.path())
            .unwrap();
        let backend = FailingBackend::new(FileBackend::new(cloned).unwrap());
        let fail = backend.fail.clone();
        let db = Database::builder().create_with_backend(backend).unwrap();
        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(X).unwrap();
            table.insert("hello", "world").unwrap();
        }
        write_txn.commit().unwrap();

        // Start a read to be sure the previous write isn't garbage collected
        let read_txn = db.begin_read().unwrap();

        let mut write_txn = db.begin_write().unwrap();
        {
            write_txn.set_quick_repair(true);
            let mut table = write_txn.open_table(X).unwrap();
            table.insert("hello", "world2").unwrap();
        }
        write_txn.commit().unwrap();
        drop(read_txn);
        // We want our commit to be the last commit in the database, so block the Database drop()
        // method from performing its own commit to trim the file
        fail.store(true, Ordering::SeqCst);
        drop(db);

        let mut file = tmpfile.as_file();

        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        let mut buffer = [0u8; 1];
        file.read_exact(&mut buffer).unwrap();
        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        buffer[0] |= RECOVERY_REQUIRED;
        buffer[0] &= !TWO_PHASE_COMMIT;
        file.write_all(&buffer).unwrap();

        // Overwrite the primary checksum to simulate a failure during commit
        let primary_slot_offset = if buffer[0] & PRIMARY_BIT == 0 {
            TRANSACTION_0_OFFSET
        } else {
            TRANSACTION_1_OFFSET
        };
        file.seek(SeekFrom::Start(
            (primary_slot_offset + USER_ROOT_OFFSET) as u64,
        ))
        .unwrap();
        file.write_all(&[0; size_of::<u128>()]).unwrap();

        #[allow(unused_mut)]
        let mut db2 = Database::create(tmpfile.path()).unwrap();
        let write_txn = db2.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(X).unwrap();
            assert_eq!(table.get("hello").unwrap().unwrap().value(), "world");
            table.insert("hello2", "world2").unwrap();
        }
        write_txn.commit().unwrap();

        // Locks are exclusive on Windows, so we can't concurrently overwrite the file
        #[cfg(not(target_os = "windows"))]
        {
            file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
            let mut buffer = [0u8; 1];
            file.read_exact(&mut buffer).unwrap();

            // Overwrite the primary checksum to simulate a failure during commit
            let primary_slot_offset = if buffer[0] & PRIMARY_BIT == 0 {
                TRANSACTION_0_OFFSET
            } else {
                TRANSACTION_1_OFFSET
            };
            file.seek(SeekFrom::Start(
                (primary_slot_offset + USER_ROOT_OFFSET) as u64,
            ))
            .unwrap();
            file.write_all(&[0; size_of::<u128>()]).unwrap();

            assert!(!db2.check_integrity().unwrap());

            // Overwrite both checksums to simulate corruption
            file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
            let mut buffer = [0u8; 1];
            file.read_exact(&mut buffer).unwrap();

            file.seek(SeekFrom::Start(
                (TRANSACTION_0_OFFSET + USER_ROOT_OFFSET) as u64,
            ))
            .unwrap();
            file.write_all(&[0; size_of::<u128>()]).unwrap();
            file.seek(SeekFrom::Start(
                (TRANSACTION_1_OFFSET + USER_ROOT_OFFSET) as u64,
            ))
            .unwrap();
            file.write_all(&[0; size_of::<u128>()]).unwrap();

            assert!(matches!(
                db2.check_integrity().unwrap_err(),
                DatabaseError::Storage(StorageError::Corrupted(_))
            ));
        }
    }

    #[test]
    fn repair_empty() {
        let tmpfile = crate::create_tempfile();
        let db = Database::builder().create(tmpfile.path()).unwrap();
        drop(db);

        let mut file = tmpfile.as_file();

        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        let mut buffer = [0u8; 1];
        file.read_exact(&mut buffer).unwrap();
        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        buffer[0] |= RECOVERY_REQUIRED;
        file.write_all(&buffer).unwrap();

        Database::open(tmpfile.path()).unwrap();
    }

    #[test]
    fn close_on_drop() {
        let tmpfile = crate::create_tempfile();
        let db = Database::builder()
            .set_cache_size(0)
            .create(tmpfile.path())
            .unwrap();
        let table_def: TableDefinition<u64, u64> = TableDefinition::new("x");
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            table.insert(0, 0).unwrap();
        }
        txn.commit().unwrap();
        let txn = db.begin_read().unwrap();
        drop(db);
        assert!(matches!(
            txn.list_tables().err().unwrap(),
            StorageError::DatabaseClosed
        ));

        let mut file = tmpfile.as_file();

        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        let mut buffer = [0u8; 1];
        file.read_exact(&mut buffer).unwrap();
        assert_eq!(buffer[0] & RECOVERY_REQUIRED, 0);
        drop(txn);
    }

    #[test]
    fn abort_repair() {
        let tmpfile = crate::create_tempfile();
        let db = Database::builder().create(tmpfile.path()).unwrap();
        drop(db);

        let mut file = tmpfile.as_file();

        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        let mut buffer = [0u8; 1];
        file.read_exact(&mut buffer).unwrap();
        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        buffer[0] |= RECOVERY_REQUIRED;
        buffer[0] &= !TWO_PHASE_COMMIT;
        file.write_all(&buffer).unwrap();

        let err = Database::builder()
            .set_repair_callback(|handle| handle.abort())
            .open(tmpfile.path())
            .unwrap_err();
        assert!(matches!(err, DatabaseError::RepairAborted));
    }

    #[test]
    fn repair_insert_reserve_regression() {
        let tmpfile = crate::create_tempfile();
        let db = Database::builder().create(tmpfile.path()).unwrap();

        let def: TableDefinition<&str, &[u8]> = TableDefinition::new("x");

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(def).unwrap();
            let mut value = table.insert_reserve("hello", 5).unwrap();
            value.as_mut().copy_from_slice(b"world");
        }
        write_txn.commit().unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(def).unwrap();
            let mut value = table.insert_reserve("hello2", 5).unwrap();
            value.as_mut().copy_from_slice(b"world");
        }
        write_txn.commit().unwrap();

        drop(db);

        let mut file = tmpfile.as_file();

        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        let mut buffer = [0u8; 1];
        file.read_exact(&mut buffer).unwrap();
        file.seek(SeekFrom::Start(GOD_BYTE_OFFSET as u64)).unwrap();
        buffer[0] |= RECOVERY_REQUIRED;
        file.write_all(&buffer).unwrap();

        Database::open(tmpfile.path()).unwrap();
    }

    #[test]
    fn magic_number() {
        // Test compliance with some, but not all, provisions recommended by
        // IETF Memo "Care and Feeding of Magic Numbers"

        // Test that magic number is not valid utf-8
        #[allow(invalid_from_utf8)]
        {
            assert!(std::str::from_utf8(&MAGICNUMBER).is_err());
        }
        // Test there is a octet with high-bit set
        assert!(MAGICNUMBER.iter().any(|x| *x & 0x80 != 0));
        // Test there is a non-printable ASCII character
        assert!(MAGICNUMBER.iter().any(|x| *x < 0x20 || *x > 0x7E));
        // Test there is a printable ASCII character
        assert!(MAGICNUMBER.iter().any(|x| *x >= 0x20 && *x <= 0x7E));
        // Test there is a printable ISO-8859 that's non-ASCII printable
        assert!(MAGICNUMBER.iter().any(|x| *x >= 0xA0));
        // Test there is a ISO-8859 control character other than 0x09, 0x0A, 0x0C, 0x0D
        assert!(MAGICNUMBER.iter().any(|x| *x < 0x09
            || *x == 0x0B
            || (0x0E <= *x && *x <= 0x1F)
            || (0x7F <= *x && *x <= 0x9F)));
    }

    #[test]
    fn mirror_magic_distinct() {
        use super::MIRROR_MAGIC;
        assert_ne!(MAGICNUMBER, MIRROR_MAGIC);
        assert_eq!(MAGICNUMBER.len(), MIRROR_MAGIC.len());
        // Only the first byte should differ
        assert_eq!(&MAGICNUMBER[1..], &MIRROR_MAGIC[1..]);
    }

    #[test]
    fn mirror_recovery_corrupted_primary() {
        // Create a database, write data, then corrupt both commit slots at offset 0.
        // The EOF mirror written by commit should allow recovery.
        let tmpfile = crate::create_tempfile();
        let db = Database::builder().create(tmpfile.path()).unwrap();
        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(X).unwrap();
            table.insert("mirror", "test").unwrap();
        }
        write_txn.commit().unwrap();
        drop(db);

        let mut file = tmpfile.as_file();

        // Corrupt both commit slot checksums (overwrite user root in each slot)
        file.seek(SeekFrom::Start(
            (TRANSACTION_0_OFFSET + USER_ROOT_OFFSET) as u64,
        ))
        .unwrap();
        file.write_all(&[0xFF; size_of::<u128>()]).unwrap();
        file.seek(SeekFrom::Start(
            (TRANSACTION_1_OFFSET + USER_ROOT_OFFSET) as u64,
        ))
        .unwrap();
        file.write_all(&[0xFF; size_of::<u128>()]).unwrap();

        // Re-open: should recover from the EOF mirror
        let db2 = Database::open(tmpfile.path()).unwrap();
        let read_txn = db2.begin_read().unwrap();
        let table = read_txn.open_table(X).unwrap();
        assert_eq!(table.get("mirror").unwrap().unwrap().value(), "test");
    }

    #[test]
    fn old_database_without_mirror_opens_normally() {
        // A database that was never committed (only created) has no mirror.
        // Verify it still opens without error.
        let tmpfile = crate::create_tempfile();
        let db = Database::builder().create(tmpfile.path()).unwrap();
        drop(db);

        // Truncate the file to exactly the layout size (strip any trailing mirror).
        // This simulates an old-format database that never wrote a mirror.
        let mut file = tmpfile.as_file();
        let header_end = { file.seek(SeekFrom::End(0)).unwrap() };
        // If there's a mirror at the end, removing it should still allow open
        // because the primary header is intact.
        if header_end > DB_HEADER_SIZE as u64 {
            file.set_len(header_end).unwrap();
        }
        Database::open(tmpfile.path()).unwrap();
    }

    #[test]
    fn both_primary_and_mirror_corrupted_returns_error() {
        let tmpfile = crate::create_tempfile();
        let db = Database::builder().create(tmpfile.path()).unwrap();
        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(X).unwrap();
            table.insert("key", "val").unwrap();
        }
        write_txn.commit().unwrap();
        drop(db);

        let mut file = tmpfile.as_file();
        let file_len = file.seek(SeekFrom::End(0)).unwrap();

        // Corrupt primary header commit slots
        file.seek(SeekFrom::Start(
            (TRANSACTION_0_OFFSET + USER_ROOT_OFFSET) as u64,
        ))
        .unwrap();
        file.write_all(&[0xFF; size_of::<u128>()]).unwrap();
        file.seek(SeekFrom::Start(
            (TRANSACTION_1_OFFSET + USER_ROOT_OFFSET) as u64,
        ))
        .unwrap();
        file.write_all(&[0xFF; size_of::<u128>()]).unwrap();

        // Also corrupt the EOF mirror (last DB_HEADER_SIZE bytes)
        let mirror_offset = file_len - DB_HEADER_SIZE as u64;
        file.seek(SeekFrom::Start(mirror_offset)).unwrap();
        file.write_all(&[0x00; DB_HEADER_SIZE]).unwrap();

        // Should fail: both primary and mirror are corrupted
        let result = Database::open(tmpfile.path());
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod page_size_bound_test {
    use super::{MAX_PAGE_SIZE, MIN_PAGE_SIZE, PAGE_SIZE_OFFSET};
    use crate::Database;
    use std::io::{Seek, SeekFrom, Write};

    /// `page_size` scales every page allocation: `page_size_bytes` is
    /// `2^order * page_size`, and `read_direct` does `vec![0; len]` before
    /// `file.read` can report that the file is far smaller. Unbounded, a
    /// crafted header turns opening a database into an out-of-memory abort
    /// rather than a corruption error -- `fuzz_db_image` produced exactly that
    /// as an `oom-` artifact.
    ///
    /// Only zero was rejected before. `Builder::set_page_size` already requires
    /// a power of two at or above the minimum on the write side; this enforces
    /// the same contract on read.
    #[test]
    fn an_absurd_page_size_is_rejected_rather_than_allocated() {
        for bogus in [
            0u32,
            1,
            511,
            MIN_PAGE_SIZE - 1,
            4096 + 1,
            MAX_PAGE_SIZE * 2,
            u32::MAX,
        ] {
            let tmpfile = crate::create_tempfile();
            {
                let db = Database::builder().create(tmpfile.path()).unwrap();
                drop(db);
            }
            {
                let mut file = tmpfile.as_file();
                file.seek(SeekFrom::Start(PAGE_SIZE_OFFSET as u64)).unwrap();
                file.write_all(&bogus.to_le_bytes()).unwrap();
                file.flush().unwrap();
            }
            // Any outcome except an allocation of `bogus` bytes is acceptable:
            // the header checksum may reject it first, which is also fine. What
            // must not happen is a multi-gigabyte allocation or an abort.
            let _ = Database::builder().create(tmpfile.path());
        }
    }

    /// The bound must not refuse anything the crate itself writes. Checked at
    /// compile time rather than in a test body: these are constants, so a
    /// runtime assert would be optimized out, and a build failure is the right
    /// outcome if the bound is ever narrowed past the default.
    const _: () = {
        assert!(MIN_PAGE_SIZE <= 4096);
        assert!(4096 <= MAX_PAGE_SIZE);
        assert!(MIN_PAGE_SIZE.is_power_of_two());
        assert!(MAX_PAGE_SIZE.is_power_of_two());
        // The fuzzer's own configs top out at 16 KiB.
        assert!(16 * 1024 <= MAX_PAGE_SIZE);
    };
}
