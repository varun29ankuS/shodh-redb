use crate::compat::RwLock;
use crate::error::BackendError;
use alloc::vec;
use alloc::vec::Vec;

use super::bad_block::BadBlockTable;
use super::hardware::{FlashGeometry, FlashHardware};
use super::journal::FtlJournal;
use super::wear_leveling::EraseCountTable;
use super::{invalid_data, invalid_input, other_error};

/// Sentinel value indicating an unmapped logical block.
const UNMAPPED: u32 = 0xFFFF_FFFF;

/// Set in the block map length field when the map is stored as
/// physical-to-logical. Versions that only know the logical-to-physical layout
/// see an impossible length and refuse the device rather than format it.
const REVERSE_MAP_FLAG: u32 = 1 << 31;

/// How many blocks to try before reporting an erase or program failure. Two
/// failures in a row point at the device or its bus, not at a worn block.
const PROGRAM_ATTEMPTS: u32 = 2;

/// Trigger static wear leveling check every 256 erase operations.
///
/// Balances wear-leveling responsiveness against the overhead of scanning
/// the full erase-count table. 256 is a common industry default for
/// small-to-medium flash geometries (<=4 GiB).
const STATIC_WL_INTERVAL: u32 = 256;

/// Move cold data when its block is 100 erase cycles behind the free blocks.
///
/// Prevents erase concentration on heavily-used blocks while avoiding
/// unnecessary block moves for small variations. Typical NAND endurance is
/// 3,000-100,000 P/E cycles; a 100-cycle threshold triggers early enough to
/// spread wear without excessive churn.
const STATIC_WL_THRESHOLD: u32 = 100;

/// Logical-to-physical block mapping table.
///
/// Every usable physical block is in exactly one of three places: mapped (in
/// `forward` and `reverse`), free, or quarantined.
struct BlockMap {
    /// `forward[logical] = physical`. `UNMAPPED`, or past the end, if not allocated.
    forward: Vec<u32>,
    /// `reverse[physical] = logical`. `UNMAPPED` if not mapped.
    reverse: Vec<u32>,
    /// Physical blocks that can be erased and reused.
    free_list: Vec<u32>,
    /// Blocks no longer mapped in memory, but which the journal on flash still
    /// refers to. Erasing one before the next journal commit would destroy the
    /// state that a power loss falls back to.
    quarantine: Vec<u32>,
}

impl BlockMap {
    /// Build the table from `reverse`. Fails if two physical blocks claim the
    /// same logical block, or one lies outside the first `logical_blocks`.
    fn from_reverse(
        reverse: Vec<u32>,
        logical_blocks: u32,
        is_bad: impl Fn(u32) -> bool,
    ) -> core::result::Result<Self, BackendError> {
        let mut map = Self {
            forward: Vec::new(),
            reverse,
            free_list: Vec::new(),
            quarantine: Vec::new(),
        };
        for (physical, index) in (0u32..).zip(0..map.reverse.len()) {
            let logical = map.reverse[index];
            if logical == UNMAPPED {
                if !is_bad(physical) {
                    map.free_list.push(physical);
                }
                continue;
            }
            if logical >= logical_blocks || map.get(logical).is_some() {
                return Err(corrupted_metadata());
            }
            map.reserve_logical(logical)?;
            map.forward[logical as usize] = physical;
        }
        Ok(map)
    }

    #[inline]
    fn get(&self, logical_block: u32) -> Option<u32> {
        self.forward
            .get(logical_block as usize)
            .and_then(|&p| if p == UNMAPPED { None } else { Some(p) })
    }

    /// Make room for `logical_block` in the forward table.
    fn reserve_logical(&mut self, logical_block: u32) -> core::result::Result<(), BackendError> {
        let needed = logical_block as usize + 1;
        if needed > self.forward.len() {
            self.forward
                .try_reserve(needed - self.forward.len())
                .map_err(|_| other_error("out of memory growing the flash block map"))?;
            self.forward.resize(needed, UNMAPPED);
        }
        Ok(())
    }

    /// Point `logical_block` at `physical_block` and quarantine the block it
    /// used before. The caller has reserved `logical_block` and taken
    /// `physical_block` off the free list.
    fn assign(&mut self, logical_block: u32, physical_block: u32) {
        self.release(logical_block);
        self.forward[logical_block as usize] = physical_block;
        self.reverse[physical_block as usize] = logical_block;
    }

    fn release(&mut self, logical_block: u32) {
        if let Some(physical) = self.get(logical_block) {
            self.forward[logical_block as usize] = UNMAPPED;
            self.reverse[physical as usize] = UNMAPPED;
            self.quarantine.push(physical);
        }
    }

    /// Blocks that hold no current data, including those awaiting a journal commit.
    fn unmapped_blocks(&self) -> usize {
        self.free_list.len() + self.quarantine.len()
    }
}

fn corrupted_metadata() -> BackendError {
    invalid_data("corrupted FTL metadata")
}

/// Internal mutable state of the FTL, protected by a `RwLock`.
struct FtlState<H: FlashHardware> {
    hw: H,
    geometry: FlashGeometry,
    block_map: BlockMap,
    erase_counts: EraseCountTable,
    bad_blocks: BadBlockTable,
    journal: FtlJournal,
    /// Current logical storage length in bytes.
    logical_len: u64,
    /// First physical block index used for data (after reserved region).
    data_region_start: u32,
    /// Whether anything changed since the journal was last committed.
    dirty: bool,
    /// Erase operations since last static wear-level check.
    ops_since_static_wl: u32,
    /// Configurable wear-leveling threshold (default: `STATIC_WL_THRESHOLD`).
    wl_threshold: u32,
    /// Configurable wear-leveling check interval (default: `STATIC_WL_INTERVAL`).
    wl_interval: u32,
}

/// Flash Translation Layer providing logical-to-physical block mapping, wear
/// leveling, bad block management, and power-loss-safe metadata journaling.
///
/// Writes and length changes take effect on flash together, at the next
/// [`sync`](Self::sync). Until then a power loss returns to the state of the
/// last sync, because the blocks that state uses are never erased before a new
/// journal entry has replaced it.
pub(super) struct FlashTranslationLayer<H: FlashHardware> {
    state: RwLock<FtlState<H>>,
}

impl<H: FlashHardware> FlashTranslationLayer<H> {
    /// Validate that flash geometry has no zero-valued fields that would cause
    /// division-by-zero or infinite loops.
    fn validate_geometry(geo: &FlashGeometry) -> core::result::Result<(), BackendError> {
        if geo.write_page_size == 0 || geo.erase_block_size == 0 || geo.total_blocks == 0 {
            return Err(invalid_input("invalid flash geometry: zero-valued field"));
        }
        if !geo.erase_block_size.is_power_of_two() {
            return Err(invalid_input(
                "invalid flash geometry: erase_block_size must be a power of two",
            ));
        }
        if geo.erase_block_size % geo.write_page_size != 0 {
            return Err(invalid_input(
                "invalid flash geometry: erase_block_size must be a multiple of write_page_size",
            ));
        }
        if geo.logical_block_count() == 0 {
            return Err(invalid_input(
                "invalid flash geometry: total_blocks too small for reserved + COW headroom + data",
            ));
        }
        Ok(())
    }

    /// Mount an existing FTL from flash, recovering state from the journal.
    ///
    /// A device without a valid journal is formatted only if it is blank, or
    /// holds nothing but a first format that was cut short.
    pub fn mount(hw: H) -> core::result::Result<Self, BackendError> {
        let geo = hw.geometry();
        Self::validate_geometry(&geo)?;
        let (journal, payload) = FtlJournal::mount(&hw, 0, geo.journal_blocks_per_slot())?;

        let mut state = if let Some(data) = payload {
            Self::deserialize_state(hw, geo, journal, &data)?
        } else {
            let mut state = Self::empty_state(hw, geo, journal)?;
            let metadata = Self::serialize_metadata(&state)?;
            let first_entry = FtlJournal::first_entry(&metadata);
            let erase = !Self::check_unformatted(&state, &first_entry)?;
            state.journal.commit(&state.hw, &metadata, erase)?;
            state
        };
        state.dirty = false;
        Ok(Self {
            state: RwLock::new(state),
        })
    }

    /// Format the flash device, erasing FTL metadata and creating a fresh mapping.
    pub fn format(hw: H) -> core::result::Result<Self, BackendError> {
        let geo = hw.geometry();
        Self::validate_geometry(&geo)?;
        let blocks_per_slot = geo.journal_blocks_per_slot();
        for block in 0..blocks_per_slot * 2 {
            hw.erase_block(block)?;
        }
        let (journal, _) = FtlJournal::mount(&hw, 0, blocks_per_slot)?;
        let mut state = Self::empty_state(hw, geo, journal)?;
        for block in 0..blocks_per_slot * 2 {
            state.erase_counts.increment(block);
        }
        let metadata = Self::serialize_metadata(&state)?;
        state.journal.commit(&state.hw, &metadata, false)?;
        Ok(Self {
            state: RwLock::new(state),
        })
    }

    /// The state of a device that holds no data yet.
    fn empty_state(
        hw: H,
        geo: FlashGeometry,
        journal: FtlJournal,
    ) -> core::result::Result<FtlState<H>, BackendError> {
        let data_region_start = geo.reserved_blocks();
        let data_blocks = (geo.total_blocks - data_region_start) as usize;
        let bad_blocks = BadBlockTable::scan(&hw)?;
        let block_map = BlockMap::from_reverse(vec![UNMAPPED; data_blocks], 0, |block| {
            bad_blocks.is_bad(data_region_start + block)
        })?;
        Ok(FtlState {
            hw,
            geometry: geo,
            block_map,
            erase_counts: EraseCountTable::new(geo.total_blocks),
            bad_blocks,
            journal,
            logical_len: 0,
            data_region_start,
            dirty: false,
            ops_since_static_wl: 0,
            wl_threshold: STATIC_WL_THRESHOLD,
            wl_interval: STATIC_WL_INTERVAL,
        })
    }

    /// Check that a device without a valid journal holds nothing worth keeping.
    ///
    /// Formatting is the first thing ever written to a blank device, and its
    /// journal entry is known in advance. Programming only clears bits, so an
    /// interrupted attempt still has every bit set that the finished entry has.
    /// Anything else on the device was put there by somebody.
    ///
    /// Returns whether the slot the format writes to is still erased.
    fn check_unformatted(
        state: &FtlState<H>,
        first_entry: &[u8],
    ) -> core::result::Result<bool, BackendError> {
        let ebs = state.geometry.erase_block_size as usize;
        let slot = state.journal.next_slot();
        let mut buf = vec![0u8; ebs];
        let mut slot_erased = true;
        for block in 0..state.geometry.total_blocks {
            let in_slot = slot.contains(&block);
            if !in_slot && state.bad_blocks.is_bad(block) {
                // Factory-marked blocks are not required to read as erased.
                continue;
            }
            state.hw.read(
                u64::from(block) * u64::from(state.geometry.erase_block_size),
                &mut buf,
            )?;
            let erased = buf.iter().all(|&b| b == 0xFF);
            if erased {
                continue;
            }
            let interrupted_format = in_slot && {
                let written = (block - slot.start) as usize * ebs;
                let expected = first_entry.iter().skip(written);
                buf.iter()
                    .zip(expected.copied().chain(core::iter::repeat(0xFF)))
                    .all(|(&actual, expected)| actual & expected == expected)
            };
            if !interrupted_format {
                return Err(invalid_data(
                    "flash device is not blank and has no readable FTL journal; \
                     erase it with FlashBackend::format to use it",
                ));
            }
            slot_erased = false;
        }
        Ok(slot_erased)
    }

    /// Read `buf.len()` bytes starting at logical offset.
    ///
    /// Uses a read lock so multiple concurrent reads do not block each other.
    /// Only writes acquire the exclusive write lock.
    pub fn read(&self, offset: u64, buf: &mut [u8]) -> core::result::Result<(), BackendError> {
        let state = self.state.read();
        let ebs = state.geometry.erase_block_size as usize;

        let mut current_offset = offset;
        let mut remaining = buf;
        while !remaining.is_empty() {
            let (logical_block, offset_in_block) = state.locate(current_offset);
            let chunk_len = remaining.len().min(ebs - offset_in_block);
            let (chunk, rest) = remaining.split_at_mut(chunk_len);
            match logical_block.and_then(|block| state.block_map.get(block)) {
                Some(physical) => state
                    .hw
                    .read(state.data_offset(physical) + offset_in_block as u64, chunk)?,
                // Unmapped logical block reads as zeros
                None => chunk.fill(0),
            }
            current_offset += chunk_len as u64;
            remaining = rest;
        }

        Ok(())
    }

    /// Write `data` starting at logical offset.
    ///
    /// Uses copy-on-write: each affected logical block is combined with the new
    /// data and written to a fresh physical block. The result is durable after
    /// the next [`sync`](Self::sync).
    pub fn write(&self, offset: u64, data: &[u8]) -> core::result::Result<(), BackendError> {
        let mut state = self.state.write();
        if offset
            .checked_add(data.len() as u64)
            .is_none_or(|end| end > state.logical_len)
        {
            return Err(invalid_input("write past the end of the storage"));
        }

        let ebs = state.geometry.erase_block_size as usize;
        let mut block_buf = vec![0u8; ebs];
        let mut current_offset = offset;
        let mut remaining = data;
        while !remaining.is_empty() {
            let (logical_block, offset_in_block) = state.locate(current_offset);
            let logical_block =
                logical_block.ok_or_else(|| invalid_input("flash offset out of range"))?;
            let chunk_len = remaining.len().min(ebs - offset_in_block);
            let (chunk, rest) = remaining.split_at(chunk_len);

            match state.block_map.get(logical_block) {
                Some(_) if chunk_len == ebs => {}
                Some(physical) => {
                    let physical_offset = state.data_offset(physical);
                    state.hw.read(physical_offset, &mut block_buf)?;
                }
                None => block_buf.fill(0),
            }
            block_buf[offset_in_block..offset_in_block + chunk_len].copy_from_slice(chunk);
            state.replace_block(logical_block, &block_buf)?;

            current_offset += chunk_len as u64;
            remaining = rest;
        }
        Ok(())
    }

    /// Set the logical length of the storage. Durable after the next [`sync`](Self::sync).
    pub fn set_len(&self, len: u64) -> core::result::Result<(), BackendError> {
        let mut state = self.state.write();
        let ebs = u64::from(state.geometry.erase_block_size);
        let blocks = u32::try_from(len.div_ceil(ebs))
            .ok()
            .filter(|&blocks| blocks != UNMAPPED)
            .ok_or_else(|| invalid_input("storage length exceeds the flash block index range"))?;
        if len == state.logical_len {
            return Ok(());
        }

        if len < state.logical_len {
            // The rest of a partly truncated block must read as zeros if the
            // storage grows over it again.
            let (last_block, kept) = state.locate(len);
            if kept != 0
                && let Some(last_block) = last_block
                && let Some(physical) = state.block_map.get(last_block)
            {
                let mut block_buf = vec![0u8; state.geometry.erase_block_size as usize];
                let physical_offset = state.data_offset(physical);
                state.hw.read(physical_offset, &mut block_buf)?;
                if block_buf[kept..].iter().any(|&b| b != 0) {
                    block_buf[kept..].fill(0);
                    state.replace_block(last_block, &block_buf)?;
                }
            }
            for logical in (blocks..).take(
                state
                    .block_map
                    .forward
                    .len()
                    .saturating_sub(blocks as usize),
            ) {
                state.block_map.release(logical);
            }
            state.block_map.forward.truncate(blocks as usize);
        }

        state.logical_len = len;
        state.dirty = true;
        Ok(())
    }

    /// Return current logical length.
    pub fn len(&self) -> core::result::Result<u64, BackendError> {
        Ok(self.state.read().logical_len)
    }

    /// The longest storage of which every block can be written.
    ///
    /// Besides the blocks that copy-on-write needs, one in 50 is set aside, so
    /// that a few of them can go bad before a full storage is affected.
    pub fn capacity(&self) -> u64 {
        let state = self.state.read();
        let bad = state.erase_counts.len() - state.bad_blocks.usable_block_count();
        let blocks = state
            .geometry
            .logical_block_count()
            .saturating_sub(bad)
            .saturating_sub(state.geometry.total_blocks / 50);
        u64::from(blocks) * u64::from(state.geometry.erase_block_size)
    }

    /// Make every write and length change so far durable.
    pub fn sync(&self) -> core::result::Result<(), BackendError> {
        self.state.write().commit_journal()
    }

    pub fn set_wl_threshold(&self, threshold: u32) {
        self.state.write().wl_threshold = threshold;
    }

    pub fn set_wl_interval(&self, interval: u32) {
        self.state.write().wl_interval = interval.max(1);
    }

    /// Aggregate wear statistics for the flash device.
    pub fn wear_stats(&self) -> super::FlashWearStats {
        let state = self.state.read();
        let (min_erase, max_erase, total_erase) = state.erase_counts.stats();
        let total_blocks = state.erase_counts.len();
        let bad_block_count = total_blocks.saturating_sub(state.bad_blocks.usable_block_count());
        super::FlashWearStats {
            min_erase_count: min_erase,
            max_erase_count: max_erase,
            total_erase_count: total_erase,
            total_blocks,
            bad_block_count,
        }
    }

    /// Shutdown: final metadata persist.
    pub fn close(&self) -> core::result::Result<(), BackendError> {
        self.sync()
    }

    /// Serialize all FTL metadata into a single byte buffer for journal persistence.
    ///
    /// The map is stored by physical block, so its size depends on the device
    /// and not on the length of the storage. A map by logical block outgrows
    /// the journal slot once the storage is longer than the device, which is
    /// legitimate because blocks that were never written take no space.
    fn serialize_metadata(state: &FtlState<H>) -> core::result::Result<Vec<u8>, BackendError> {
        let map_len = state.block_map.reverse.len() * 4;
        let map_len_field = u32::try_from(map_len)
            .ok()
            .filter(|len| len & REVERSE_MAP_FLAG == 0)
            .ok_or_else(|| invalid_input("flash device has too many blocks"))?;
        let erase_bytes = state.erase_counts.to_bytes();
        let bbt_bytes = state.bad_blocks.to_bytes();
        let section_len = |bytes: &[u8]| {
            u32::try_from(bytes.len())
                .map(u32::to_le_bytes)
                .map_err(|_| invalid_input("flash device has too many blocks"))
        };

        let total = 8 + 4 + map_len + 4 + erase_bytes.len() + 4 + bbt_bytes.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&state.logical_len.to_le_bytes());
        out.extend_from_slice(&(map_len_field | REVERSE_MAP_FLAG).to_le_bytes());
        for logical in &state.block_map.reverse {
            out.extend_from_slice(&logical.to_le_bytes());
        }
        out.extend_from_slice(&section_len(&erase_bytes)?);
        out.extend_from_slice(&erase_bytes);
        out.extend_from_slice(&section_len(&bbt_bytes)?);
        out.extend_from_slice(&bbt_bytes);
        Ok(out)
    }

    /// Rebuild the FTL state from a journal payload.
    fn deserialize_state(
        hw: H,
        geo: FlashGeometry,
        journal: FtlJournal,
        data: &[u8],
    ) -> core::result::Result<FtlState<H>, BackendError> {
        let data_region_start = geo.reserved_blocks();
        let data_blocks = (geo.total_blocks - data_region_start) as usize;

        let (logical_len, rest) = data
            .split_first_chunk::<8>()
            .ok_or_else(corrupted_metadata)?;
        let logical_len = u64::from_le_bytes(*logical_len);
        let logical_blocks = u32::try_from(logical_len.div_ceil(u64::from(geo.erase_block_size)))
            .map_err(|_| corrupted_metadata())?;

        let (map_len, rest) = read_u32(rest)?;
        let (map, rest) = split_section(rest, map_len & !REVERSE_MAP_FLAG)?;
        if map.len() % 4 != 0 {
            return Err(corrupted_metadata());
        }
        let entries = map
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let reverse = if map_len & REVERSE_MAP_FLAG != 0 {
            entries.collect()
        } else {
            Self::invert_forward_map(entries, logical_blocks, data_blocks)?
        };
        if reverse.len() != data_blocks {
            return Err(corrupted_metadata());
        }

        let (erase_len, rest) = read_u32(rest)?;
        let (erase_bytes, rest) = split_section(rest, erase_len)?;
        if erase_bytes.len() % 4 != 0 || erase_bytes.len() / 4 != geo.total_blocks as usize {
            return Err(corrupted_metadata());
        }
        let (bbt_len, rest) = read_u32(rest)?;
        let (bbt_bytes, _) = split_section(rest, bbt_len)?;
        let bad_blocks = BadBlockTable::from_bytes(bbt_bytes, geo.total_blocks)?;

        let block_map = BlockMap::from_reverse(reverse, logical_blocks, |block| {
            bad_blocks.is_bad(data_region_start + block)
        })?;
        Ok(FtlState {
            hw,
            geometry: geo,
            block_map,
            erase_counts: EraseCountTable::from_bytes(erase_bytes),
            bad_blocks,
            journal,
            logical_len,
            data_region_start,
            dirty: false,
            ops_since_static_wl: 0,
            wl_threshold: STATIC_WL_THRESHOLD,
            wl_interval: STATIC_WL_INTERVAL,
        })
    }

    /// Convert the map written by versions up to 0.6.0, which is indexed by
    /// logical block. Those versions could map blocks past the end of the
    /// storage. Nothing can read them, so they become free.
    fn invert_forward_map(
        forward: impl Iterator<Item = u32>,
        logical_blocks: u32,
        data_blocks: usize,
    ) -> core::result::Result<Vec<u32>, BackendError> {
        let mut reverse = vec![UNMAPPED; data_blocks];
        for (logical, physical) in (0..logical_blocks).zip(forward) {
            if physical == UNMAPPED {
                continue;
            }
            match reverse.get_mut(physical as usize) {
                Some(slot) if *slot == UNMAPPED => *slot = logical,
                _ => return Err(corrupted_metadata()),
            }
        }
        Ok(reverse)
    }
}

fn read_u32(data: &[u8]) -> core::result::Result<(u32, &[u8]), BackendError> {
    let (value, rest) = data
        .split_first_chunk::<4>()
        .ok_or_else(corrupted_metadata)?;
    Ok((u32::from_le_bytes(*value), rest))
}

fn split_section(data: &[u8], len: u32) -> core::result::Result<(&[u8], &[u8]), BackendError> {
    data.split_at_checked(len as usize)
        .ok_or_else(corrupted_metadata)
}

impl<H: FlashHardware> FtlState<H> {
    /// Split a logical offset into a block, if it is within the range of block
    /// indices, and the offset inside that block.
    fn locate(&self, offset: u64) -> (Option<u32>, usize) {
        let ebs = self.geometry.erase_block_size;
        let block = u32::try_from(offset / u64::from(ebs)).ok();
        // The mask keeps the value below `erase_block_size`, a power of two.
        let in_block = usize::try_from(offset & u64::from(ebs - 1)).unwrap_or(0);
        (block, in_block)
    }

    /// Byte offset on the device of a block in the data region.
    fn data_offset(&self, physical: u32) -> u64 {
        (u64::from(self.data_region_start) + u64::from(physical))
            * u64::from(self.geometry.erase_block_size)
    }

    fn erase_count(&self, physical: u32) -> u32 {
        self.erase_counts.get(self.data_region_start + physical)
    }

    fn is_worn_out(&self, physical: u32) -> bool {
        let max_cycles = self.geometry.max_erase_cycles;
        max_cycles > 0 && self.erase_count(physical) >= max_cycles
    }

    /// Write the current metadata to the journal, if it changed.
    ///
    /// Afterwards nothing on flash refers to the quarantined blocks any more,
    /// so they become free.
    fn commit_journal(&mut self) -> core::result::Result<(), BackendError> {
        if !self.dirty {
            return Ok(());
        }
        for block in self.journal.next_slot() {
            self.erase_counts.increment(block);
        }
        let metadata = FlashTranslationLayer::serialize_metadata(self)?;
        self.journal.commit(&self.hw, &metadata, true)?;
        self.dirty = false;
        self.block_map
            .free_list
            .append(&mut self.block_map.quarantine);
        Ok(())
    }

    /// Store new contents for a logical block in a fresh physical block.
    fn replace_block(
        &mut self,
        logical: u32,
        contents: &[u8],
    ) -> core::result::Result<(), BackendError> {
        // Overwriting needs a spare block for a moment. If new data could use
        // up the last ones, a full device could never be written again, not
        // even to delete something.
        if self.block_map.get(logical).is_none()
            && self.block_map.unmapped_blocks() <= FlashGeometry::COW_HEADROOM_BLOCKS as usize
        {
            return Err(other_error("flash device full: no free blocks"));
        }
        self.block_map.reserve_logical(logical)?;

        let physical = self.program_fresh_block(contents)?;
        self.block_map.assign(logical, physical);
        self.dirty = true;

        if self.ops_since_static_wl >= self.wl_interval {
            self.ops_since_static_wl = 0;
            self.move_cold_data()?;
        }
        Ok(())
    }

    /// Write `contents` to a newly allocated block, replacing blocks that turn
    /// out to be bad.
    fn program_fresh_block(&mut self, contents: &[u8]) -> core::result::Result<u32, BackendError> {
        let mut attempt = 1;
        loop {
            let physical = self.allocate_block()?;
            match self.program_block(physical, contents) {
                Ok(()) => return Ok(physical),
                Err(err) if attempt == PROGRAM_ATTEMPTS => return Err(err),
                Err(_) => attempt += 1,
            }
        }
    }

    /// Erase and program a block that is on no list. If the hardware reports a
    /// failure the block is marked bad, which retires it for good.
    fn program_block(
        &mut self,
        physical: u32,
        contents: &[u8],
    ) -> core::result::Result<(), BackendError> {
        let block = self.data_region_start + physical;
        self.dirty = true;
        self.erase_counts.increment(block);
        self.ops_since_static_wl = self.ops_since_static_wl.saturating_add(1);

        let mut offset = self.data_offset(physical);
        let mut result = self.hw.erase_block(block);
        for page in contents.chunks(self.geometry.write_page_size as usize) {
            if result.is_err() {
                break;
            }
            result = self.hw.write_page(offset, page);
            offset += page.len() as u64;
        }
        if result.is_err() {
            self.bad_blocks.mark_bad(block);
            // The table above is what retires the block. The hardware marker is
            // an extra that not every chip supports.
            let _ = self.hw.mark_bad_block(block);
        }
        result
    }

    /// Take the least worn free block, committing the journal early if the only
    /// candidates are still quarantined.
    fn allocate_block(&mut self) -> core::result::Result<u32, BackendError> {
        if let Some(physical) = self.take_least_worn() {
            return Ok(physical);
        }
        if !self.block_map.quarantine.is_empty() {
            self.commit_journal()?;
            if let Some(physical) = self.take_least_worn() {
                return Ok(physical);
            }
        }
        Err(other_error(if self.block_map.free_list.is_empty() {
            "flash device full: no free blocks"
        } else {
            "flash device worn out: all free blocks exceed max erase cycles"
        }))
    }

    fn take_least_worn(&mut self) -> Option<u32> {
        let (index, _) = self
            .block_map
            .free_list
            .iter()
            .enumerate()
            .filter(|&(_, &block)| !self.is_worn_out(block))
            .min_by_key(|&(_, &block)| self.erase_count(block))?;
        Some(self.block_map.free_list.swap_remove(index))
    }

    /// Static wear leveling: if the least worn block in use lags far behind the
    /// free blocks, move its data to the most worn free block.
    ///
    /// Data that is never rewritten otherwise pins a fresh block forever, while
    /// everything else wears out in the blocks that remain.
    fn move_cold_data(&mut self) -> core::result::Result<(), BackendError> {
        let cold = self
            .block_map
            .forward
            .iter()
            .copied()
            .filter(|&physical| physical != UNMAPPED)
            .min_by_key(|&physical| self.erase_count(physical));
        let worn = self
            .block_map
            .free_list
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, physical)| !self.is_worn_out(physical))
            .max_by_key(|&(_, physical)| self.erase_count(physical));
        let (Some(cold), Some((worn_index, worn))) = (cold, worn) else {
            return Ok(());
        };
        let lag = self
            .erase_count(worn)
            .saturating_sub(self.erase_count(cold));
        if lag < self.wl_threshold {
            return Ok(());
        }

        let mut contents = vec![0u8; self.geometry.erase_block_size as usize];
        self.hw.read(self.data_offset(cold), &mut contents)?;
        self.block_map.free_list.swap_remove(worn_index);
        // Leveling is best effort. A failure retires the target block and
        // leaves the data where it was.
        if self.program_block(worn, &contents).is_ok() {
            let logical = self.block_map.reverse[cold as usize];
            self.block_map.assign(logical, worn);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::{Arc, Mutex};

    const EBS: u32 = 4096;
    const BLOCKS: u32 = 32;

    #[derive(Debug, Clone)]
    struct Ram(Arc<Mutex<Vec<u8>>>);

    impl Ram {
        fn blank() -> Self {
            Self(Arc::new(Mutex::new(vec![0xFF; (EBS * BLOCKS) as usize])))
        }
    }

    impl FlashHardware for Ram {
        fn read(&self, offset: u64, buf: &mut [u8]) -> core::result::Result<(), BackendError> {
            let start = usize::try_from(offset).unwrap();
            buf.copy_from_slice(&self.0.lock()[start..start + buf.len()]);
            Ok(())
        }

        fn write_page(&self, offset: u64, data: &[u8]) -> core::result::Result<(), BackendError> {
            let start = usize::try_from(offset).unwrap();
            for (cell, byte) in self.0.lock()[start..].iter_mut().zip(data) {
                *cell &= byte;
            }
            Ok(())
        }

        fn erase_block(&self, block: u32) -> core::result::Result<(), BackendError> {
            let start = (block * EBS) as usize;
            self.0.lock()[start..start + EBS as usize].fill(0xFF);
            Ok(())
        }

        fn is_bad_block(&self, _block: u32) -> core::result::Result<bool, BackendError> {
            Ok(false)
        }

        fn mark_bad_block(&self, _block: u32) -> core::result::Result<(), BackendError> {
            Ok(())
        }

        fn geometry(&self) -> FlashGeometry {
            FlashGeometry {
                erase_block_size: EBS,
                write_page_size: 256,
                total_blocks: BLOCKS,
                max_erase_cycles: 100_000,
            }
        }

        fn sync(&self) -> core::result::Result<(), BackendError> {
            Ok(())
        }
    }

    /// Write a device the way 0.6.0 does, with the map indexed by logical block.
    fn device_with_forward_map(logical_len: u64, forward: &[u32]) -> Ram {
        let hw = Ram::blank();
        let geo = hw.geometry();
        for &physical in forward.iter().filter(|&&p| p < BLOCKS) {
            let base = u64::from(geo.reserved_blocks() + physical) * u64::from(EBS);
            let fill = u8::try_from(physical).unwrap();
            hw.write_page(base, &vec![fill; EBS as usize]).unwrap();
        }
        let mut payload = logical_len.to_le_bytes().to_vec();
        payload.extend_from_slice(&u32::try_from(forward.len() * 4).unwrap().to_le_bytes());
        for physical in forward {
            payload.extend_from_slice(&physical.to_le_bytes());
        }
        payload.extend_from_slice(&(BLOCKS * 4).to_le_bytes());
        for block in 0..BLOCKS {
            payload.extend_from_slice(&block.to_le_bytes());
        }
        payload.extend_from_slice(&BLOCKS.div_ceil(8).to_le_bytes());
        // Physical block 9 of the data region is bad.
        let bad = geo.reserved_blocks() + 9;
        let mut bad_blocks = vec![0u8; BLOCKS.div_ceil(8) as usize];
        bad_blocks[(bad / 8) as usize] |= 1 << (bad % 8);
        payload.extend_from_slice(&bad_blocks);
        let (mut journal, _) = FtlJournal::mount(&hw, 0, geo.journal_blocks_per_slot()).unwrap();
        journal.commit(&hw, &payload, false).unwrap();
        hw
    }

    #[test]
    fn mounts_a_device_written_by_0_6_0() {
        // Logical block 3 is past the end; 0.6.0 could map such blocks.
        let hw = device_with_forward_map(3 * u64::from(EBS), &[5, UNMAPPED, 2, 7, UNMAPPED]);
        for round in 0..2 {
            let ftl = FlashTranslationLayer::mount(hw.clone()).unwrap();
            assert_eq!(ftl.len().unwrap(), 3 * u64::from(EBS));
            for (block, fill) in [(0u64, 5u8), (1, 0), (2, 2)] {
                let mut buf = vec![0xAA; EBS as usize];
                ftl.read(block * u64::from(EBS), &mut buf).unwrap();
                assert!(buf.iter().all(|&b| b == fill), "block {block}");
            }
            {
                let state = ftl.state.read();
                assert!(!state.block_map.free_list.contains(&9), "bad block is free");
                assert!(state.block_map.get(3).is_none());
                assert!(state.erase_count(2) >= state.data_region_start + 2);
            }
            // The second round reads the converted, current layout.
            ftl.write(0, &[5; 16]).unwrap();
            ftl.sync().unwrap();
            assert_eq!(round == 0, ftl.state.read().journal.next_slot().start == 1);
        }
    }

    #[test]
    fn rejects_an_inconsistent_map() {
        for forward in [[4, 4, UNMAPPED], [BLOCKS, 1, 2]] {
            let hw = device_with_forward_map(3 * u64::from(EBS), &forward);
            assert!(FlashTranslationLayer::mount(hw).is_err());
        }
    }

    #[test]
    fn an_entry_that_does_not_fit_its_slot_is_refused_before_erasing() {
        let hw = device_with_forward_map(u64::from(EBS), &[1]);
        let before = hw.0.lock().clone();
        let slot_blocks = hw.geometry().journal_blocks_per_slot();
        let (mut journal, _) = FtlJournal::mount(&hw, 0, slot_blocks).unwrap();
        let too_large = vec![0; (slot_blocks * EBS) as usize];
        assert!(journal.commit(&hw, &too_large, true).is_err());
        assert!(*hw.0.lock() == before);
    }
}
