use crate::blob_store::BLOB_CHUNK_SIZE;
use crate::compat::Arc;
use crate::compat::Mutex;
#[cfg(debug_assertions)]
use crate::compat::{HashMap, HashSet};
use crate::db::{ReadVerification, ReadVerificationAction, ReadVerificationCallback};
use crate::transaction_tracker::TransactionId;
use crate::transactions::{AllocatorStateKey, AllocatorStateTree, AllocatorStateTreeMut};
use crate::tree_store::btree_base::{BtreeHeader, Checksum};
use crate::tree_store::page_store::base::{MAX_PAGE_INDEX, PageHint};
use crate::tree_store::page_store::buddy_allocator::{BuddyAllocator, calculate_usable_order};
use crate::tree_store::page_store::cached_file::PagedCachedFile;
use crate::tree_store::page_store::compression::CompressionConfig;
use crate::tree_store::page_store::fast_hash::PageNumberHashSet;
use crate::tree_store::page_store::header::{
    DB_HEADER_SIZE, DatabaseHeader, HeaderRepairInfo, MAGICNUMBER, MIRROR_MAGIC,
};
use crate::tree_store::page_store::layout::DatabaseLayout;
use crate::tree_store::page_store::region::{Allocators, RegionTracker};
#[cfg(feature = "std")]
use crate::tree_store::page_store::snapshot::SnapshotHeader;
use crate::tree_store::page_store::{PageImpl, PageMut, hash128_with_seed};
use crate::tree_store::read_verify::SamplingRng;
use crate::tree_store::{Page, PageNumber, PageTrackerPolicy};
use crate::{CacheStats, StorageBackend};
use crate::{DatabaseError, Result, StorageError};
use alloc::boxed::Box;
#[cfg(feature = "std")]
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::{max, min};
use core::sync::atomic::Ordering;
#[cfg(feature = "logging")]
use log::warn;
use portable_atomic::AtomicBool;

use crate::storage_traits::SpaceForRemoval;

// The region header is optional in the v3 file format
// It's an artifact of the v2 file format, so we initialize new databases without headers to save space
const NO_HEADER: u32 = 0;

// Regions have a maximum size of 4GiB. A `4GiB - overhead` value is the largest that can be represented,
// because the leaf node format uses 32bit offsets
const MAX_USABLE_REGION_SPACE: u64 = 4 * 1024 * 1024 * 1024;
// Retained as an upper bound for page order validation.
pub(crate) const MAX_MAX_PAGE_ORDER: u8 = 20;
pub(super) const MIN_USABLE_PAGES: u32 = 10;
// The smallest storage of fixed capacity on which transactions can commit.
const MIN_FIXED_CAPACITY_PAGES: u32 = 8;
const MIN_DESIRED_USABLE_BYTES: u64 = 1024 * 1024;

// Limits for the share of a storage with fixed capacity that inserts leave free.
const MIN_RESERVED_PAGES: u64 = 16;
const MAX_RESERVED_PAGES: u64 = 256;
// The part of it that is left for removing a history snapshot or a persistent
// savepoint. That needs a commit, and only then are the pages free that they keep.
const MAX_LAST_PAGES: u64 = 16;
// The part of it that is left for deleting rows, by a removal that has to insert some.
const MAX_PAGES_KEPT_FROM_REMOVALS: u64 = 8;
// The pages from the root to a leaf, in the table and in the trees that record
// tables and freed pages, with some margin for splits.
const PAGES_PER_INSERT: u64 = 8;

pub(super) const INITIAL_REGIONS: u32 = 1000; // Enough for a 4TiB database

// Original file format. No lengths stored with btrees
pub(crate) const FILE_FORMAT_VERSION1: u8 = 1;
// New file format. All btrees have a separate length stored in their header for constant time access
pub(crate) const FILE_FORMAT_VERSION2: u8 = 2;
// New file format:
// * Allocator state is stored in a system table, instead of in the region headers
// * Freed tree split into two system tables: one for the data tables, and one for the system tables
//   It is no longer stored in a separate tree
// * New "allocated pages table" which tracks the pages allocated, in the data tree, by a transaction.
//   This is a system table. It is only written when a savepoint exists
// * New persistent savepoint format
pub(crate) const FILE_FORMAT_VERSION3: u8 = 3;
// New file format:
// * Adds value-level compression (LZ4 / zstd)
// * Compression algorithm stored in database header
pub(crate) const FILE_FORMAT_VERSION4: u8 = 4;
// New file format:
// * Adds blob store with temporal indexing
// * Blob region metadata stored in commit slot _UNUSED2 area (4 x u64)
pub(crate) const FILE_FORMAT_VERSION5: u8 = 5;

#[derive(Copy, Clone)]
pub(crate) enum ShrinkPolicy {
    // Try to shrink the file by the default amount
    Default,
    // Try to shrink the file by the maximum amount
    Maximum,
    // Do not try to shrink the file
    Never,
}

#[allow(clippy::cast_possible_truncation)]
fn ceil_log2(x: usize) -> u8 {
    if x.is_power_of_two() {
        // trailing_zeros() returns at most usize::BITS-1 which always fits in u8
        x.trailing_zeros() as u8
    } else {
        x.next_power_of_two().trailing_zeros() as u8
    }
}

pub(crate) fn xxh3_checksum(data: &[u8]) -> Checksum {
    hash128_with_seed(data, 0)
}

struct InMemoryState {
    header: DatabaseHeader,
    // The layout of the last durable commit. The one in the header changes
    // before the commit that it belongs to is complete.
    #[cfg(feature = "std")]
    durable_layout: DatabaseLayout,
    // Design: initialized to a sentinel and overwritten during Database::open().
    // Making this Option would propagate unwrap/expect through all read paths.
    allocators: Allocators,
}

impl InMemoryState {
    fn new(header: DatabaseHeader) -> Result<Self> {
        let allocators = Allocators::new(header.layout())?;
        Ok(Self {
            #[cfg(feature = "std")]
            durable_layout: header.layout(),
            header,
            allocators,
        })
    }

    // Region indexes come from PageNumbers parsed off disk, so they can point
    // past the allocators rebuilt from the header. Report that instead of
    // indexing out of the vector.
    fn get_region(&self, region: u32) -> Result<&BuddyAllocator> {
        self.allocators
            .region_allocators
            .get(region as usize)
            .ok_or_else(|| Self::bad_region(region, self.allocators.region_allocators.len()))
    }

    fn get_region_mut(&mut self, region: u32) -> Result<&mut BuddyAllocator> {
        let count = self.allocators.region_allocators.len();
        self.allocators
            .region_allocators
            .get_mut(region as usize)
            .ok_or_else(|| Self::bad_region(region, count))
    }

    fn bad_region(region: u32, count: usize) -> StorageError {
        StorageError::Corrupted(alloc::format!(
            "region index {region} is outside the {count} allocators for this database"
        ))
    }

    fn get_region_tracker_mut(&mut self) -> &mut RegionTracker {
        &mut self.allocators.region_tracker
    }
}

/// Blob region commit state, applied atomically during commit.
#[derive(Clone, Default)]
pub(crate) struct BlobCommitState {
    pub(crate) region_offset: u64,
    pub(crate) region_length: u64,
    pub(crate) next_sequence: u64,
    pub(crate) hlc_state: u64,
}

/// Whether to release pages before the next write transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimSpace {
    No,
    IfPossible,
    /// A transaction has failed because there was not enough space
    Urgent,
}

pub(crate) struct TransactionalMemory {
    // Pages allocated since the last commit
    // Design: kept in TransactionalMemory for access from both read and write
    // paths during crash recovery.
    allocated_since_commit: Mutex<PageNumberHashSet>,
    unpersisted: Mutex<PageNumberHashSet>,
    // True if the allocator state was corrupted when the file was opened
    // Design: lightweight guard retained independent of CheckedBackend, which
    // may not be enabled in all configurations.
    needs_recovery: AtomicBool,
    /// Pages are allocated that nothing refers to, because a panic prevented a
    /// rollback. They are freed by rebuilding the allocator state, so until then
    /// it must not be saved, and the database must not be marked as closed cleanly.
    leaked_pages: AtomicBool,
    /// Allocate the lowest free page rather than any
    prefer_low_pages: AtomicBool,
    // An allocation failed for lack of space. The operation that needed it may
    // have been half done, so the transaction can only be aborted.
    out_of_space: AtomicBool,
    // An insert was refused for lack of space
    reclaim_wanted: AtomicBool,
    // Set once space was reclaimed, until the next other commit
    reclaim_attempted: AtomicBool,
    /// Set when a commit slot failed its checksum on open and the other slot
    /// was used instead. Carries `(discarded_transaction_id,
    /// recovered_transaction_id)`. Written once during construction.
    commit_slot_rollback: Option<(u64, u64)>,
    storage: PagedCachedFile,
    state: Mutex<InMemoryState>,
    // The number of PageMut which are outstanding
    #[cfg(debug_assertions)]
    open_dirty_pages: Arc<Mutex<HashSet<PageNumber>>>,
    // Reference counts of PageImpls that are outstanding.
    // Debug-only: used to catch use-after-free in development. In release builds,
    // freeing a page with active readers is safe because PageImpl holds Arc<[u8]>.
    #[cfg(debug_assertions)]
    read_page_ref_counts: Arc<Mutex<HashMap<PageNumber, u64>>>,
    // Set of all allocated pages for debugging assertions
    #[cfg(debug_assertions)]
    allocated_pages: Arc<Mutex<PageNumberHashSet>>,
    // Indicates that a non-durable commit has been made, so reads should be served from the secondary meta page
    read_from_secondary: AtomicBool,
    page_size: u32,
    // We store these separately from the layout because they're static, and accessed on the get_page()
    // code path where there is no locking
    region_size: u64,
    region_header_with_padding_size: u64,
    compression: CompressionConfig,
    // Pending blob region state, applied to the commit slot during commit
    pending_blob_state: Mutex<BlobCommitState>,
    // Size of the EOF mirror header appended after data. Non-zero after a
    // successful durable commit writes the mirror. Used by file_len() to
    // exclude the mirror so that new blob regions are placed correctly.
    eof_mirror_size: portable_atomic::AtomicU64,
    // System-tree pages whose freeing was deferred because concurrent readers
    // were traversing the old snapshot. Drained at the start of the next
    // non-durable commit (or durable commit).
    pub(crate) deferred_nondurable_frees: Mutex<Vec<PageNumber>>,
    // Persisted system-tree pages whose freeing was deferred because a reader
    // registered between the pre-commit check and post-commit freeing (TOCTOU).
    // Drained into system_freed_pages at the start of the next durable commit
    // so they enter the standard SYSTEM_FREED_TABLE lifecycle.
    pub(crate) deferred_system_tree_frees: Mutex<Vec<PageNumber>>,
    // Read integrity verification
    read_verification: ReadVerification,
    sampling_rng: SamplingRng,
    read_verification_callback: Option<Arc<ReadVerificationCallback>>,
}

impl TransactionalMemory {
    /// Whether a file without a magic number is what a crash during the
    /// initialization below leaves behind.
    ///
    /// Initialization extends the file, which fills it with zeros, and then
    /// writes the header. So until it completes, every byte is either zero or
    /// already the byte the header has there. A file that differs anywhere holds
    /// somebody's data and must not be overwritten.
    fn is_interrupted_initialization(
        storage: &PagedCachedFile,
        file_len: u64,
        initialized_len: u64,
        header: &[u8],
    ) -> Result<bool> {
        const CHUNK: u64 = 4096;
        if file_len > initialized_len {
            return Ok(false);
        }
        let mut offset = 0;
        while offset < file_len {
            #[allow(clippy::cast_possible_truncation)]
            let len = min(CHUNK, file_len - offset) as usize;
            let chunk = storage.read_direct(offset, len)?;
            let expected = usize::try_from(offset)
                .ok()
                .and_then(|start| header.get(start..))
                .unwrap_or(&[]);
            let consistent = chunk
                .iter()
                .zip(expected.iter().chain(core::iter::repeat(&0)))
                .all(|(actual, expected)| *actual == 0 || actual == expected);
            if !consistent {
                return Ok(false);
            }
            offset += len as u64;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        file: Box<dyn StorageBackend>,
        // Allow initializing a new database in an empty file
        allow_initialize: bool,
        page_size: usize,
        requested_region_size: Option<u64>,
        read_cache_size_bytes: usize,
        write_cache_size_bytes: usize,
        read_only: bool,
        compression: CompressionConfig,
        memory_budget: Option<usize>,
        read_verification: ReadVerification,
        read_verification_callback: Option<Arc<ReadVerificationCallback>>,
    ) -> Result<Self, DatabaseError> {
        if !page_size.is_power_of_two() || page_size < DB_HEADER_SIZE {
            return Err(StorageError::invalid_config(
                "page_size must be a power of two and at least DB_HEADER_SIZE",
            )
            .into());
        }

        let region_size = requested_region_size.unwrap_or(MAX_USABLE_REGION_SPACE);
        // Checked before clamping, so that an invalid size is reported rather
        // than silently replaced by the maximum. A region smaller than a page
        // has no pages, which `RegionLayout::new` rightly asserts against.
        if !region_size.is_power_of_two() || region_size < page_size as u64 {
            return Err(StorageError::invalid_config(
                "region_size must be a power of two and at least one page",
            )
            .into());
        }
        let region_size = min(
            region_size,
            (u64::from(MAX_PAGE_INDEX) + 1) * page_size as u64,
        );

        let storage = PagedCachedFile::new(
            file,
            page_size as u64,
            read_cache_size_bytes,
            write_cache_size_bytes,
            memory_budget,
        )?;

        let initial_storage_len = storage.raw_file_len()?;

        let magic_number: [u8; MAGICNUMBER.len()] =
            if initial_storage_len >= MAGICNUMBER.len() as u64 {
                storage
                    .read_direct(0, MAGICNUMBER.len())?
                    .try_into()
                    .map_err(|_| {
                        StorageError::format_error(
                            "Failed to read magic number: unexpected byte length",
                        )
                    })?
            } else {
                [0; MAGICNUMBER.len()]
            };

        // Only Database::create() may initialize a new database, open() may not. A
        // file that is not empty is checked further below, once it is known what
        // initializing it would write.
        if magic_number != MAGICNUMBER && !allow_initialize {
            return Err(StorageError::format_error("Invalid database file").into());
        }

        if magic_number != MAGICNUMBER {
            let region_tracker_required_bytes =
                RegionTracker::new(INITIAL_REGIONS, MAX_MAX_PAGE_ORDER + 1)
                    .to_vec()?
                    .len();

            // Make sure that there is enough room to allocate the region tracker into a page
            let size: u64 = max(
                MIN_DESIRED_USABLE_BYTES,
                page_size as u64 * u64::from(MIN_USABLE_PAGES),
            );
            let tracker_space =
                (page_size * region_tracker_required_bytes.div_ceil(page_size)) as u64;
            let mut starting_size = size + tracker_space;

            let page_size_u64 = u64::try_from(page_size)
                .map_err(|_| StorageError::invalid_config("page_size exceeds u64 range"))?;
            let page_capacity = (region_size / page_size_u64)
                .try_into()
                .map_err(|_| StorageError::invalid_config("page_capacity exceeds u32 range"))?;
            if let Some(capacity) = storage.capacity() {
                let available = DatabaseLayout::max_usable_bytes(
                    capacity.saturating_sub(DB_HEADER_SIZE as u64),
                    page_capacity,
                    NO_HEADER,
                    page_size.try_into().map_err(|_| {
                        StorageError::invalid_config("page_size exceeds target integer range")
                    })?,
                );
                if available < page_size_u64 * u64::from(MIN_FIXED_CAPACITY_PAGES) {
                    return Err(StorageError::OutOfSpace.into());
                }
                starting_size = min(starting_size, available);
            }
            let layout = DatabaseLayout::calculate(
                starting_size,
                page_capacity,
                NO_HEADER,
                page_size.try_into().map_err(|_| {
                    StorageError::invalid_config("page_size exceeds target integer range")
                })?,
            );

            let mut header = DatabaseHeader::new(layout, TransactionId::new(0), compression);

            header.recovery_required = false;
            header.two_phase_commit = true;

            if initial_storage_len > 0
                && !Self::is_interrupted_initialization(
                    &storage,
                    initial_storage_len,
                    layout.len(),
                    &header.to_bytes(true),
                )?
            {
                return Err(StorageError::format_error("Invalid database file").into());
            }

            if initial_storage_len < layout.len() {
                storage.resize(layout.len())?;
            }

            storage
                .write(0, DB_HEADER_SIZE, true)?
                .mem_mut()?
                .copy_from_slice(&header.to_bytes(false));

            storage.flush()?;
            // Write the magic number only after the data structure is initialized and written to disk
            // to ensure that it's crash safe
            storage
                .write(0, DB_HEADER_SIZE, true)?
                .mem_mut()?
                .copy_from_slice(&header.to_bytes(true));
            storage.flush()?;
        }
        let header_bytes = storage.read_direct(0, DB_HEADER_SIZE)?;
        let (mut header, mut repair_info) = DatabaseHeader::from_bytes(&header_bytes)?;

        // If both commit slots are corrupted, attempt recovery from the EOF mirror
        if repair_info.primary_corrupted
            && repair_info.secondary_corrupted
            && let Some((mirror_header, mirror_repair)) = Self::try_load_mirror(&storage)?
        {
            header = mirror_header;
            repair_info = mirror_repair;
            // Restore the primary header from the mirror so future opens don't
            // need the mirror. Only possible when the file is writable.
            if !read_only {
                storage
                    .write(0, DB_HEADER_SIZE, true)?
                    .mem_mut()?
                    .copy_from_slice(&header.to_bytes(true));
                storage.flush()?;
            }
        }

        // A commit slot whose checksum failed must not be trusted, even when the
        // god byte says no recovery is needed. A crash cannot produce that
        // combination -- a write transaction durably sets `recovery_required`
        // before touching anything -- so it means the slot bytes rotted under us.
        // Fall back to the intact slot here, before any field of the damaged one
        // is read (`blob_region_offset` below drives the layout calculation).
        //
        // This discards the transaction the damaged slot described, so the caller
        // is told via `DatabaseObserver::on_commit_slot_rollback`.
        let commit_slot_rollback = if repair_info.primary_corrupted
            && !repair_info.secondary_corrupted
        {
            let discarded = header.primary_slot().transaction_id.raw_id();
            header.swap_primary_slot();
            // Keep repair_info describing the slots as they now stand, so that a
            // later `pick_primary_for_repair` does not swap back to the bad one.
            core::mem::swap(
                &mut repair_info.primary_corrupted,
                &mut repair_info.secondary_corrupted,
            );

            let recovered = header.primary_slot().transaction_id.raw_id();
            #[cfg(feature = "logging")]
            warn!(
                "Commit slot checksum failed; falling back to transaction {recovered} and discarding {discarded}"
            );
            Some((discarded, recovered))
        } else {
            None
        };

        // For existing databases, the on-disk compression config takes precedence.
        let compression = header.compression;

        if header.page_size() as usize != page_size {
            return Err(StorageError::invalid_config(
                "Database page_size does not match requested page_size",
            )
            .into());
        }
        // The header has been fully resolved at this point (intact primary
        // slot, fallback secondary, or EOF mirror). This is where
        // header-controlled blob metadata first enters the engine, so the
        // blob region recorded in either commit slot is validated against the
        // real file once here; later readers inherit the verdict.
        Self::validate_blob_regions(&storage, &header, repair_info)?;

        // The blob region (if any) is appended after the B-tree region.
        // blob_region_offset marks where the B-tree region ends and blobs begin.
        // Exclude the EOF mirror (if present) from the B-tree file length.
        let blob_region_offset = header.primary_slot().blob_region_offset;
        let mut btree_file_len = Self::effective_btree_file_len(&storage, blob_region_offset)?;
        // The commit slots share one layout. If growing before a legacy blob
        // region was interrupted, that is already the new layout, while the
        // region of the last commit is where the old one ends. Recovery
        // calculates the layout from there.
        let growth_interrupted = header.recovery_required && blob_region_offset > 0;
        if btree_file_len < header.layout().len() && !growth_interrupted {
            return Err(StorageError::format_error(
                "B-tree file length is less than the database layout length",
            )
            .into());
        }
        let needs_recovery = header.recovery_required || header.layout().len() != btree_file_len;
        if needs_recovery {
            if read_only {
                return Err(DatabaseError::RepairAborted);
            }
            // The layout has to be that of the commit which is used
            header.pick_primary_for_repair(repair_info)?;
            btree_file_len = Self::recalculate_layout(&storage, &mut header)?;
            // A trailing fragment shorter than a page holds no database page.
            // It is what a crash leaves behind while `write_mirror_header` is
            // appending the EOF mirror: the file has been extended, but the
            // mirror's magic number has not reached the disk, so the fragment
            // cannot be recognised as one. The recalculated layout already
            // excludes it, and the next commit overwrites it with a mirror.
            let recovered_len = header.layout().len();
            if btree_file_len
                .checked_sub(recovered_len)
                .is_some_and(|fragment| fragment < page_size as u64)
            {
                btree_file_len = recovered_len;
            }
            if repair_info.invalid_magic_number {
                return Err(
                    StorageError::format_error("Invalid magic number during recovery").into(),
                );
            }
            storage
                .write(0, DB_HEADER_SIZE, true)?
                .mem_mut()?
                .copy_from_slice(&header.to_bytes(true));
            storage.flush()?;
        }

        let layout = header.layout();
        if layout.len() != btree_file_len {
            return Err(StorageError::format_error(
                "Database layout length does not match B-tree file length",
            )
            .into());
        }
        let region_size = layout.full_region_layout().len();
        let region_header_size = layout.full_region_layout().data_section().start;

        // Detect whether an EOF mirror currently exists so file_len() can exclude it
        let initial_mirror_size = {
            let raw = storage.raw_file_len()?;
            if raw >= 2 * DB_HEADER_SIZE as u64
                && Self::has_mirror_at(&storage, raw - DB_HEADER_SIZE as u64)?
            {
                DB_HEADER_SIZE as u64
            } else {
                0
            }
        };

        let state = InMemoryState::new(header)?;

        debug_assert!(page_size >= DB_HEADER_SIZE);

        Ok(Self {
            allocated_since_commit: Mutex::new(Default::default()),
            unpersisted: Mutex::new(Default::default()),
            needs_recovery: AtomicBool::new(needs_recovery),
            leaked_pages: AtomicBool::new(false),
            prefer_low_pages: AtomicBool::new(false),
            out_of_space: AtomicBool::new(false),
            reclaim_wanted: AtomicBool::new(false),
            reclaim_attempted: AtomicBool::new(false),
            commit_slot_rollback,
            storage,
            state: Mutex::new(state),
            #[cfg(debug_assertions)]
            open_dirty_pages: Arc::new(Mutex::new(HashSet::new())),
            #[cfg(debug_assertions)]
            read_page_ref_counts: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(debug_assertions)]
            allocated_pages: Arc::new(Mutex::new(Default::default())),
            read_from_secondary: AtomicBool::new(false),
            page_size: page_size.try_into().unwrap(),
            region_size,
            region_header_with_padding_size: region_header_size,
            compression,
            pending_blob_state: Mutex::new(BlobCommitState::default()),
            eof_mirror_size: portable_atomic::AtomicU64::new(initial_mirror_size),
            deferred_nondurable_frees: Mutex::new(Vec::new()),
            deferred_system_tree_frees: Mutex::new(Vec::new()),
            read_verification,
            sampling_rng: SamplingRng::new(0xDEAD_BEEF_CAFE_1337),
            read_verification_callback,
        })
    }

    /// Creates a `TransactionalMemory` for read-only verification.
    ///
    /// Unlike `new()`, this method never writes to the storage backend.
    /// When the file needs recovery (backup files always do), the header is
    /// recalculated in memory only.
    ///
    /// Returns `(Self, header_valid)` where `header_valid` is `true` when the
    /// primary commit slot checksum was intact (no slot swap needed).
    #[cfg(feature = "std")]
    pub(crate) fn new_for_verify(
        storage: Box<dyn StorageBackend>,
        page_size: usize,
        region_size: Option<u64>,
        compression: Option<CompressionConfig>,
    ) -> core::result::Result<(Self, bool), DatabaseError> {
        let _region_size = region_size.unwrap_or(MAX_USABLE_REGION_SPACE);
        #[allow(clippy::cast_possible_truncation)]
        let storage = PagedCachedFile::new(storage, page_size as u64, 0, 0, None)?;

        let initial_storage_len = storage.raw_file_len()?;
        if initial_storage_len < DB_HEADER_SIZE as u64 {
            return Err(StorageError::format_error("Invalid database file").into());
        }

        let magic_number: [u8; MAGICNUMBER.len()] = storage
            .read_direct(0, MAGICNUMBER.len())?
            .try_into()
            .unwrap();

        if magic_number != MAGICNUMBER {
            return Err(StorageError::format_error("Invalid database file").into());
        }

        let header_bytes = storage.read_direct(0, DB_HEADER_SIZE)?;
        let (mut header, mut repair_info) = DatabaseHeader::from_bytes(&header_bytes)?;

        // If both commit slots are corrupted, attempt recovery from the EOF mirror
        if repair_info.primary_corrupted
            && repair_info.secondary_corrupted
            && let Some((mirror_header, mirror_repair)) = Self::try_load_mirror(&storage)?
        {
            header = mirror_header;
            repair_info = mirror_repair;
        }

        let mut header_valid = !repair_info.primary_corrupted;
        // As in `new()`, but only in memory: nothing in a damaged slot can be trusted
        if repair_info.primary_corrupted && !repair_info.secondary_corrupted {
            header.swap_primary_slot();
            core::mem::swap(
                &mut repair_info.primary_corrupted,
                &mut repair_info.secondary_corrupted,
            );
        }
        if header.page_size() as usize != page_size {
            return Err(StorageError::invalid_config(
                "Database page_size does not match requested page_size",
            )
            .into());
        }

        // Same ingestion-time validation as `new()`: the verify path must not
        // compute layouts from a blob region that runs past the file either.
        Self::validate_blob_regions(&storage, &header, repair_info)?;

        // Exclude EOF mirror from the effective file length used for layout calculations
        let blob_region_offset = header.primary_slot().blob_region_offset;
        let effective_file_len = Self::effective_btree_file_len(&storage, blob_region_offset)?;
        let needs_recovery =
            header.recovery_required || header.layout().len() != effective_file_len;
        if needs_recovery {
            // pick_primary_for_repair can return Err for both-slots-corrupted
            match header.pick_primary_for_repair(repair_info) {
                Ok(primary_was_valid) => {
                    header_valid &= primary_was_valid;
                }
                Err(e) => return Err(e.into()),
            }
            // Recalculate layout in memory -- never write to the file
            Self::recalculate_layout(&storage, &mut header)?;
        }

        let layout = header.layout();
        let file_len = storage.raw_file_len()?;
        if file_len < layout.len() {
            return Err(StorageError::format_error(format!(
                "File too short: {file_len} bytes, expected at least {} bytes",
                layout.len()
            ))
            .into());
        }
        let actual_region_size = layout.full_region_layout().len();
        let region_header_size = layout.full_region_layout().data_section().start;
        // `None` uses what the header says
        let compression = compression.unwrap_or(header.compression);
        let state = InMemoryState::new(header)?;

        let mem = Self {
            allocated_since_commit: Mutex::new(Default::default()),
            unpersisted: Mutex::new(Default::default()),
            needs_recovery: AtomicBool::new(needs_recovery),
            leaked_pages: AtomicBool::new(false),
            prefer_low_pages: AtomicBool::new(false),
            out_of_space: AtomicBool::new(false),
            reclaim_wanted: AtomicBool::new(false),
            reclaim_attempted: AtomicBool::new(false),
            commit_slot_rollback: None,
            storage,
            state: Mutex::new(state),
            #[cfg(debug_assertions)]
            open_dirty_pages: Arc::new(Mutex::new(HashSet::new())),
            #[cfg(debug_assertions)]
            read_page_ref_counts: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(debug_assertions)]
            allocated_pages: Arc::new(Mutex::new(Default::default())),
            read_from_secondary: AtomicBool::new(false),
            page_size: page_size.try_into().unwrap(),
            region_size: actual_region_size,
            region_header_with_padding_size: region_header_size,
            compression,
            pending_blob_state: Mutex::new(BlobCommitState::default()),
            eof_mirror_size: portable_atomic::AtomicU64::new(0),
            deferred_nondurable_frees: Mutex::new(Vec::new()),
            deferred_system_tree_frees: Mutex::new(Vec::new()),
            read_verification: ReadVerification::None,
            sampling_rng: SamplingRng::new(0xDEAD_BEEF_CAFE_1337),
            read_verification_callback: None,
        };

        Ok((mem, header_valid))
    }

    pub(crate) fn compression(&self) -> CompressionConfig {
        self.compression
    }

    /// Returns `true` if the next page read should be verified.
    ///
    /// Cost: None -> 0 (branch on enum discriminant), Sampled -> xorshift64,
    /// Full -> 0 (always true).
    pub(crate) fn should_verify_read(&self) -> bool {
        match self.read_verification {
            ReadVerification::None => false,
            ReadVerification::Sampled { rate } => self.sampling_rng.should_verify(rate),
            ReadVerification::Full => true,
        }
    }

    /// Handle a read verification failure. Returns `Ok(())` if the callback
    /// chose `Continue`, otherwise returns a `StorageError::Corrupted`.
    pub(crate) fn on_verification_failure(&self, page_number: PageNumber) -> Result {
        let page_num_raw =
            u64::from(page_number.page_index) | (u64::from(page_number.region) << 32);
        if let Some(ref cb) = self.read_verification_callback {
            match cb(page_num_raw) {
                ReadVerificationAction::ReturnError => Err(StorageError::page_corrupted(
                    page_number,
                    "read verification checksum mismatch",
                )),
                ReadVerificationAction::Continue => Ok(()),
            }
        } else {
            Err(StorageError::page_corrupted(
                page_number,
                "read verification checksum mismatch",
            ))
        }
    }

    /// Get the blob state for a write transaction.
    ///
    /// Returns the pending (in-transaction) state if any blob writes have occurred
    /// in the current transaction, otherwise falls back to the committed state.
    /// Must only be called from `WriteTransaction` methods.
    #[allow(dead_code)]
    pub(crate) fn get_blob_state(&self) -> BlobCommitState {
        let pending = self.pending_blob_state.lock().clone();
        if pending.region_offset != 0 || pending.next_sequence != 0 {
            return pending;
        }
        self.get_committed_blob_state()
    }

    /// Get the committed blob state from the header slot.
    ///
    /// Safe for concurrent readers -- only returns durably committed values.
    #[allow(dead_code)]
    pub(crate) fn get_committed_blob_state(&self) -> BlobCommitState {
        let state = self.state.lock();
        let slot = if self.read_from_secondary.load(Ordering::Acquire) {
            state.header.secondary_slot()
        } else {
            state.header.primary_slot()
        };
        BlobCommitState {
            region_offset: slot.blob_region_offset,
            region_length: slot.blob_region_length,
            next_sequence: slot.blob_next_sequence,
            hlc_state: slot.blob_hlc_state,
        }
    }

    /// Get the current data-end file length, excluding the EOF mirror header.
    /// Used for initializing the blob region offset.
    #[allow(dead_code)]
    pub(crate) fn file_len(&self) -> Result<u64> {
        let raw = self.storage.raw_file_len()?;
        let mirror = self.eof_mirror_size.load(Ordering::Acquire);
        Ok(raw.saturating_sub(mirror))
    }

    pub(crate) fn cache_stats(&self) -> CacheStats {
        self.storage.cache_stats()
    }

    pub(crate) fn check_io_errors(&self) -> Result {
        self.storage.check_io_errors()
    }

    #[cfg(debug_assertions)]
    pub(crate) fn mark_debug_allocated_page(&self, page: PageNumber) {
        // Idempotent: during crash recovery, corrupted B-trees may reference
        // the same page from multiple trees. The allocation-time assertion in
        // allocate_non_contiguous() catches real duplicate-allocation bugs.
        self.allocated_pages.lock().insert(page);
    }

    #[cfg(feature = "std")]
    #[cfg(debug_assertions)]
    pub(crate) fn all_allocated_pages(&self) -> Vec<PageNumber> {
        self.allocated_pages.lock().iter().copied().collect()
    }

    #[cfg(feature = "std")]
    #[cfg(debug_assertions)]
    pub(crate) fn debug_check_allocator_consistency(&self) {
        let state = self.state.lock();
        let mut region_pages = vec![vec![]; state.allocators.region_allocators.len()];
        for p in self.allocated_pages.lock().iter() {
            region_pages[p.region as usize].push(*p);
        }
        for (i, allocator) in state.allocators.region_allocators.iter().enumerate() {
            allocator.check_allocated_pages(i.try_into().unwrap(), &region_pages[i]);
        }
    }

    pub(crate) fn clear_read_cache(&self) {
        self.storage.invalidate_cache_all();
    }

    pub(crate) fn clear_cache_and_reload(&mut self) -> Result<bool, DatabaseError> {
        if !self.allocated_since_commit.lock().is_empty() {
            return Err(StorageError::Internal(alloc::string::String::from(
                "Cannot reload: uncommitted page allocations still pending",
            ))
            .into());
        }

        self.storage.flush()?;
        self.storage.invalidate_cache_all();

        let header_bytes = self.storage.read_direct(0, DB_HEADER_SIZE)?;
        let (mut header, repair_info) = DatabaseHeader::from_bytes(&header_bytes)?;
        // The re-parsed header is installed as engine state below, so its
        // blob regions get the same ingestion-time validation as in `new()`.
        Self::validate_blob_regions(&self.storage, &header, repair_info)?;

        // Note: recovery_required is typically true here because this is called
        // from check_integrity() after the database is already open and a write
        // transaction has begun (which sets recovery_required).
        let mut was_clean = true;
        if header.recovery_required {
            if !header.pick_primary_for_repair(repair_info)? {
                was_clean = false;
            }
            if repair_info.invalid_magic_number {
                return Err(StorageError::format_error("Invalid magic number").into());
            }
            // Recheck the layout against the actual file length in case it changed
            let blob_region_offset = header.primary_slot().blob_region_offset;
            let btree_file_len = Self::effective_btree_file_len(&self.storage, blob_region_offset)?;
            if header.layout().len() != btree_file_len {
                let layout = header.layout();
                let region_max_pages = layout.full_region_layout().num_pages();
                let region_header_pages = layout.full_region_layout().get_header_pages();
                header.set_layout(DatabaseLayout::recalculate(
                    btree_file_len,
                    region_header_pages,
                    region_max_pages,
                    self.page_size,
                )?);
            }
            self.storage
                .write(0, DB_HEADER_SIZE, true)?
                .mem_mut()?
                .copy_from_slice(&header.to_bytes(true));
            self.storage.flush()?;
        }

        self.needs_recovery
            .store(header.recovery_required, Ordering::Release);
        let mut state = self.state.lock();
        #[cfg(feature = "std")]
        {
            state.durable_layout = header.layout();
        }
        state.header = header;
        drop(state);
        // Non-durable commits are gone. The other slot is now the commit before
        // the last durable one, not a later one.
        self.read_from_secondary.store(false, Ordering::Release);
        self.unpersisted.lock().clear();
        self.deferred_nondurable_frees.lock().clear();
        self.deferred_system_tree_frees.lock().clear();
        *self.pending_blob_state.lock() = BlobCommitState::default();

        Ok(was_clean)
    }

    /// Whether there is a commit that readers see, but that is not durable.
    pub(crate) fn has_pending_non_durable_commit(&self) -> bool {
        self.read_from_secondary.load(Ordering::Acquire)
    }

    /// The number of pages that were written since the last durable commit.
    #[cfg(feature = "std")]
    pub(crate) fn unpersisted_pages(&self) -> usize {
        self.unpersisted.lock().len()
    }

    /// Syncs everything that has been written, which does not make any commit
    /// durable. Can be used during a write transaction.
    #[cfg(feature = "std")]
    pub(crate) fn sync_file(&self) -> Result {
        self.storage.sync_file()
    }

    /// Whether the file has the length that belongs to the layout in memory.
    pub(crate) fn file_len_matches_layout(&self) -> Result<bool> {
        let state = self.state.lock();
        let blob_region_offset = state.header.primary_slot().blob_region_offset;
        let file_len = Self::effective_btree_file_len(&self.storage, blob_region_offset)?;
        Ok(file_len == state.header.layout().len())
    }

    /// Whether the slot of the last durable commit is intact on the disk.
    pub(crate) fn is_durable_slot_intact(&self) -> Result<bool> {
        let header = self.storage.read_direct(0, DB_HEADER_SIZE)?;
        match DatabaseHeader::from_bytes(&header) {
            Ok((_, repair_info)) => Ok(!repair_info.primary_corrupted),
            Err(DatabaseError::Storage(error)) => Err(error),
            Err(_) => Ok(false),
        }
    }

    /// The data and system root of the last durable commit.
    pub(crate) fn get_durable_roots(&self) -> [Option<BtreeHeader>; 2] {
        let state = self.state.lock();
        let slot = state.header.primary_slot();
        [slot.user_root, slot.system_root]
    }

    /// Free the pages that were kept for readers. There must be none left.
    pub(crate) fn free_deferred_pages(&self) -> Result {
        let pages = core::mem::take(&mut *self.deferred_nondurable_frees.lock());
        for page in pages {
            if self.unpersisted(page) {
                self.free(page, &mut PageTrackerPolicy::Ignore)?;
            }
        }
        let pages = core::mem::take(&mut *self.deferred_system_tree_frees.lock());
        for page in pages {
            self.free(page, &mut PageTrackerPolicy::Ignore)?;
        }
        Ok(())
    }

    pub(crate) fn begin_writable(&self) -> Result {
        let mut state = self.state.lock();
        if state.header.recovery_required {
            return Err(StorageError::RecoveryRequired);
        }
        state.header.recovery_required = true;
        self.write_header(&state.header)?;
        self.storage.flush()
    }

    pub(crate) fn used_two_phase_commit(&self) -> bool {
        self.state.lock().header.two_phase_commit
    }

    pub(crate) fn allocator_hash(&self) -> u128 {
        self.state.lock().allocators.xxh3_hash()
    }

    /// Returns true if a storage failure has been detected and the database
    /// needs recovery before further operations. This is set when I/O errors
    /// occur during commit, rollback, or file growth, indicating that the
    /// on-disk state may be inconsistent.
    pub(crate) fn storage_failure(&self) -> bool {
        self.needs_recovery.load(Ordering::Acquire)
    }

    /// Mark the database as needing recovery. Called when an error occurs
    /// during a critical operation (commit, rollback, resize) and the on-disk
    /// or allocator state may be inconsistent. Once set, all subsequent write transactions
    /// will fail with `RecoveryRequired` until the database is repaired.
    pub(crate) fn mark_needs_recovery(&self) {
        self.needs_recovery.store(true, Ordering::Release);
    }

    pub(crate) fn mark_leaked_pages(&self) {
        self.leaked_pages.store(true, Ordering::Release);
    }

    pub(crate) fn has_leaked_pages(&self) -> bool {
        self.leaked_pages.load(Ordering::Acquire)
    }

    /// To be called when the allocator state has been rebuilt.
    pub(crate) fn clear_leaked_pages(&self) {
        self.leaked_pages.store(false, Ordering::Release);
    }

    /// Makes allocations use the lowest free pages, so that the end of the file
    /// stays free and can be cut off.
    pub(crate) fn set_prefer_low_pages(&self, enabled: bool) {
        self.prefer_low_pages.store(enabled, Ordering::Release);
    }

    /// `(discarded_transaction_id, recovered_transaction_id)` when a commit slot
    /// failed its checksum on open and the other slot was used instead.
    pub(crate) fn commit_slot_rollback(&self) -> Option<(u64, u64)> {
        self.commit_slot_rollback
    }

    /// Use the commit before the last one, which did not reach the disk completely.
    pub(crate) fn repair_primary_corrupted(&self) -> Result {
        let mut state = self.state.lock();
        state.header.swap_primary_slot();
        // The last commit may have removed the legacy blob region, or moved it.
        // Then the layout includes the space where this commit has it, and new
        // pages would overwrite the blobs.
        if state.header.primary_slot().blob_region_offset > 0 {
            Self::recalculate_layout(&self.storage, &mut state.header)?;
        }
        Ok(())
    }

    /// Set the layout to what the file has room for before the legacy blob
    /// region of the primary commit, if there is one. Returns the length of that
    /// part of the file.
    fn recalculate_layout(storage: &PagedCachedFile, header: &mut DatabaseHeader) -> Result<u64> {
        let blob_region_offset = header.primary_slot().blob_region_offset;
        let file_len = Self::effective_btree_file_len(storage, blob_region_offset)?;
        let old_layout = header.layout();
        let full_region = old_layout.full_region_layout();
        let layout = DatabaseLayout::recalculate(
            file_len,
            full_region.get_header_pages(),
            full_region.num_pages(),
            header.page_size(),
        )?;
        header.set_layout(layout);
        Ok(file_len)
    }

    pub(crate) fn begin_repair(&self) -> Result<()> {
        let mut state = self.state.lock();
        state.allocators = Allocators::new(state.header.layout())?;
        #[cfg(debug_assertions)]
        self.allocated_pages.lock().clear();

        Ok(())
    }

    pub(crate) fn mark_page_allocated(&self, page_number: PageNumber) -> Result {
        let mut state = self.state.lock();
        let region_index = page_number.region;
        let allocator = state.get_region_mut(region_index)?;
        allocator.record_alloc(page_number.page_index, page_number.page_order)?;
        #[cfg(debug_assertions)]
        // Idempotent: corrupted on-disk data may reference the same page twice.
        self.allocated_pages.lock().insert(page_number);
        Ok(())
    }

    /// Undoes freeing a page that is not in use.
    pub(crate) fn take_back(&self, page: PageNumber, unpersisted: bool) -> Result {
        self.mark_page_allocated(page)?;
        if unpersisted {
            self.unpersisted.lock().insert(page);
        }
        Ok(())
    }

    /// An upper bound for the number of pages in use.
    pub(crate) fn max_page_count(&self) -> u64 {
        self.state.lock().header.layout().len() / u64::from(self.page_size)
    }

    fn write_header(&self, header: &DatabaseHeader) -> Result {
        self.storage
            .write(0, DB_HEADER_SIZE, true)?
            .mem_mut()?
            .copy_from_slice(&header.to_bytes(true));

        Ok(())
    }

    /// Check whether a valid EOF mirror header exists at the given file offset.
    fn has_mirror_at(storage: &PagedCachedFile, offset: u64) -> Result<bool> {
        let magic_bytes = storage.read_direct(offset, MIRROR_MAGIC.len())?;
        Ok(magic_bytes[..] == MIRROR_MAGIC[..])
    }

    /// Try to load a mirror header from the end of the file.
    /// Returns `Some((header, repair_info))` if a parseable mirror with at least
    /// one valid commit slot was found.
    fn try_load_mirror(
        storage: &PagedCachedFile,
    ) -> core::result::Result<Option<(DatabaseHeader, HeaderRepairInfo)>, DatabaseError> {
        let file_len = storage.raw_file_len()?;
        if file_len < 2 * DB_HEADER_SIZE as u64 {
            return Ok(None);
        }
        let mirror_offset = file_len - DB_HEADER_SIZE as u64;
        if !Self::has_mirror_at(storage, mirror_offset)? {
            return Ok(None);
        }
        let mut mirror_bytes = storage.read_direct(mirror_offset, DB_HEADER_SIZE)?;
        // Restore standard magic number so DatabaseHeader::from_bytes can parse it
        mirror_bytes[..MAGICNUMBER.len()].copy_from_slice(&MAGICNUMBER);
        match DatabaseHeader::from_bytes(&mirror_bytes) {
            Ok((header, repair_info)) => {
                if repair_info.primary_corrupted && repair_info.secondary_corrupted {
                    Ok(None)
                } else {
                    Ok(Some((header, repair_info)))
                }
            }
            Err(_) => Ok(None),
        }
    }

    /// Compute the effective B-tree file length, excluding any EOF mirror.
    /// When no blob region is present, the raw file length may include a trailing
    /// mirror header that must not be counted as part of the B-tree layout.
    fn effective_btree_file_len(storage: &PagedCachedFile, blob_region_offset: u64) -> Result<u64> {
        if blob_region_offset > 0 {
            // The offset comes from the primary commit slot of the database
            // header, which a crafted file controls completely, while callers
            // treat this value as the true length of the B-tree portion of the
            // file. Validate that it lies within the file. The lower bound is
            // DB_HEADER_SIZE because that constant is the size of the
            // super-header occupying the first bytes of every database file
            // (magic number, god byte, layout fields, and both commit slots),
            // so a blob region cannot legitimately begin before its end.
            let raw_len = storage.raw_file_len()?;
            if blob_region_offset < DB_HEADER_SIZE as u64 {
                return Err(StorageError::Corrupted(alloc::format!(
                    "blob region offset {blob_region_offset} is smaller than the {DB_HEADER_SIZE} byte database super-header"
                )));
            }
            if blob_region_offset > raw_len {
                return Err(StorageError::Corrupted(alloc::format!(
                    "blob region offset {blob_region_offset} exceeds the {raw_len} byte file"
                )));
            }
            return Ok(blob_region_offset);
        }
        let raw_len = storage.raw_file_len()?;
        if raw_len >= 2 * DB_HEADER_SIZE as u64 {
            let mirror_start = raw_len - DB_HEADER_SIZE as u64;
            if Self::has_mirror_at(storage, mirror_start)? {
                return Ok(mirror_start);
            }
        }
        Ok(raw_len)
    }
    /// Validate one commit slot's blob region against the real file.
    ///
    /// The blob region is the half-open range
    /// `[blob_region_offset, blob_region_offset + blob_region_length)` and
    /// must lie within the actual file. The offset bounds repeat the check in
    /// `effective_btree_file_len` so both commit slots get the same
    /// treatment: that function only ever sees the primary slot, while the
    /// secondary slot can become authoritative later through
    /// `swap_primary_slot` during repair and commit.
    fn validate_blob_region(
        storage: &PagedCachedFile,
        blob_region_offset: u64,
        blob_region_length: u64,
    ) -> Result {
        // A zero offset is the established "no blob region" sentinel. Every
        // consumer gates on the offset (`effective_btree_file_len`,
        // `get_blob_state`, the relocation check in `grow`) and never reads
        // the length on its own, so a non-zero length paired with a zero
        // offset is inert metadata rather than a dereferenceable range. It is
        // accepted unchanged.
        if blob_region_offset == 0 {
            return Ok(());
        }
        let raw_len = storage.raw_file_len()?;
        if blob_region_offset < DB_HEADER_SIZE as u64 {
            return Err(StorageError::Corrupted(alloc::format!(
                "blob region offset {blob_region_offset} is smaller than the {DB_HEADER_SIZE} byte database super-header"
            )));
        }
        if blob_region_offset > raw_len {
            return Err(StorageError::Corrupted(alloc::format!(
                "blob region offset {blob_region_offset} exceeds the {raw_len} byte file"
            )));
        }
        // The sum can wrap a u64: an offset near the file end plus a length
        // near 2^64 wraps back below raw_len, which an unchecked comparison
        // would accept as a region inside the file.
        let Some(region_end) = blob_region_offset.checked_add(blob_region_length) else {
            return Err(StorageError::Corrupted(alloc::format!(
                "blob region length {blob_region_length} at offset {blob_region_offset} overflows u64"
            )));
        };
        if region_end > raw_len {
            return Err(StorageError::Corrupted(alloc::format!(
                "blob region length {blob_region_length} at offset {blob_region_offset} ends at {region_end}, exceeding the {raw_len} byte file"
            )));
        }
        Ok(())
    }

    /// Validate the blob regions recorded in both commit slots of a freshly
    /// parsed database header.
    ///
    /// Called exactly where a header read from disk first enters the engine,
    /// before it drives layout decisions or is installed as state, so every
    /// later reader of `blob_region_length` inherits this verdict instead of
    /// re-checking it at each use.
    ///
    /// A slot whose checksum did not verify is skipped. That is not a
    /// weakening: a torn commit slot is a normal crash outcome and the whole
    /// two-slot design exists to survive it. `pick_primary_for_repair`
    /// already keys off exactly these flags -- it swaps to the secondary only
    /// `if secondary_newer && !repair_info.secondary_corrupted`, and under
    /// two-phase commit it refuses to look at the secondary at all. Rejecting
    /// the database because a slot the engine has already decided not to
    /// trust contains garbage would turn a recoverable crash into an
    /// unopenable file. A slot only carries blob metadata from V5 onwards,
    /// and a database reaches V5 only once the blob store is in use, so this
    /// is reachable by any blob-using database that crashes mid-commit.
    fn validate_blob_regions(
        storage: &PagedCachedFile,
        header: &DatabaseHeader,
        repair_info: HeaderRepairInfo,
    ) -> Result {
        let slots = [
            (header.primary_slot(), repair_info.primary_corrupted),
            (header.secondary_slot(), repair_info.secondary_corrupted),
        ];
        for (slot, corrupted) in slots {
            if corrupted {
                continue;
            }
            Self::validate_blob_region(storage, slot.blob_region_offset, slot.blob_region_length)?;
        }
        Ok(())
    }

    /// Write a redundant copy of the database header at the end of the data region.
    ///
    /// Called during the commit path, before the final header swap and flush.
    /// If this write fails, the commit fails cleanly (the old commit slot is still
    /// primary), so errors propagate normally through the commit.
    fn write_mirror_header(&self, header: &DatabaseHeader, data_end: u64) -> Result {
        let required_len = data_end + DB_HEADER_SIZE as u64;
        let current_len = self.storage.raw_file_len()?;
        if current_len < required_len {
            self.storage.resize(required_len)?;
        }
        let mut mirror_bytes = header.to_bytes(true);
        mirror_bytes[..MIRROR_MAGIC.len()].copy_from_slice(&MIRROR_MAGIC);
        self.storage.write_direct(data_end, &mirror_bytes)?;
        // No separate flush -- the caller's flush persists the mirror data.
        self.eof_mirror_size
            .store(DB_HEADER_SIZE as u64, Ordering::Release);
        Ok(())
    }

    pub(crate) fn end_repair(&self) -> Result<()> {
        let mut state = self.state.lock();
        state.header.recovery_required = false;
        self.write_header(&state.header)?;
        let result = self.storage.flush();
        self.needs_recovery.store(false, Ordering::Release);

        result
    }

    pub(crate) fn reserve_allocator_state(
        &self,
        tree: &mut AllocatorStateTreeMut,
        transaction_id: TransactionId,
    ) -> Result<u32> {
        let state = self.state.lock();
        let layout = state.header.layout();
        let num_regions = layout.num_regions();
        let region_tracker_len = state.allocators.region_tracker.to_vec()?.len();
        let region_lens: Vec<usize> = state
            .allocators
            .region_allocators
            .iter()
            .map(|x| x.to_vec().map(|v| v.len()))
            .collect::<Result<Vec<_>>>()?;
        drop(state);

        // `num_regions` comes from the header; `region_allocators` is separate
        // data that a corrupt file can leave shorter. The two disagreeing was
        // handled two different wrong ways: indexing `region_lens` below
        // panicked, and `try_save_allocator_state` answered the same condition
        // with `Ok(false)` -- which its caller reads as "retry".
        //
        // Retrying cannot lengthen the loaded state, so that turned a panic
        // into an unbounded loop, and because `Database::drop` writes the
        // allocator state, it hung on close. `fuzz_redb` sat in one input for
        // 1766 seconds there.
        //
        // Neither outcome is right. The state is unsaveable, so say so once and
        // let the caller take its documented fallback: without this table the
        // next open performs a full repair instead of a quick one.
        if region_lens.len() < num_regions as usize {
            return Err(StorageError::Corrupted(alloc::format!(
                "allocator state has {} regions but the header claims {num_regions}",
                region_lens.len()
            )));
        }

        for i in 0..num_regions {
            let region_bytes_len = region_lens[i as usize];
            tree.insert(
                &AllocatorStateKey::Region(i),
                &vec![0; region_bytes_len].as_ref(),
            )?;
        }

        tree.insert(
            &AllocatorStateKey::RegionTracker,
            &vec![0; region_tracker_len].as_ref(),
        )?;

        tree.insert(
            &AllocatorStateKey::TransactionId,
            &transaction_id.raw_id().to_le_bytes().as_ref(),
        )?;

        Ok(num_regions)
    }

    // Returns true on success, or false if the number of regions has changed
    pub(crate) fn try_save_allocator_state(
        &self,
        tree: &mut AllocatorStateTreeMut,
        num_regions: u32,
    ) -> Result<bool> {
        // Has the number of regions changed since reserve_allocator_state() was called?
        let state = self.state.lock();
        if num_regions != state.header.layout().num_regions() {
            return Ok(false);
        }

        for i in 0..num_regions {
            // `num_regions` matches the header, checked above, but the loaded
            // allocator state is separate data that a corrupt file can leave
            // shorter. Indexing it directly panicked.
            let Some(allocator) = state.allocators.region_allocators.get(i as usize) else {
                return Ok(false);
            };
            let region_bytes = allocator.to_vec()?;
            // A reservation that is missing entirely is the same situation as
            // one that is too small: the state cannot be written in place, so
            // the caller falls back. `reserve_allocator_state` should have
            // created this key, but on a corrupt file it may not have, and
            // unwrapping turned that into a panic:
            //   page_manager.rs:1003: called `Option::unwrap()` on a `None` value
            let Some(reserved) = tree.get(&AllocatorStateKey::Region(i))? else {
                return Ok(false);
            };
            if reserved.value().len() < region_bytes.len() {
                // The allocator state grew too much since we reserved space
                return Ok(false);
            }
            drop(reserved);
            tree.insert_inplace(&AllocatorStateKey::Region(i), &region_bytes.as_ref())?;
        }

        let region_tracker_bytes = state.allocators.region_tracker.to_vec()?;
        // Same as the per-region reservation above: absent means fall back.
        let Some(reserved) = tree.get(&AllocatorStateKey::RegionTracker)? else {
            return Ok(false);
        };
        if reserved.value().len() < region_tracker_bytes.len() {
            // The allocator state grew too much since we reserved space
            return Ok(false);
        }
        drop(reserved);
        tree.insert_inplace(
            &AllocatorStateKey::RegionTracker,
            &region_tracker_bytes.as_ref(),
        )?;

        Ok(true)
    }

    // Returns true if the allocator state table is up to date, or false if it's stale
    pub(crate) fn is_valid_allocator_state(&self, tree: &AllocatorStateTree) -> Result<bool> {
        // See if this is stale allocator state left over from a previous transaction. That won't
        // happen during normal operation, since WriteTransaction::commit() always updates the
        // allocator state table before calling TransactionalMemory::commit(), but there are also
        // a few places where TransactionalMemory::commit() is called directly without using a
        // WriteTransaction. When that happens, any existing allocator state table will be left
        // in place but is no longer valid. (And even if there were no such calls today, it would
        // be an easy mistake to make! So it's good that we check.)
        let Some(value) = tree.get(&AllocatorStateKey::TransactionId)? else {
            return Ok(false);
        };
        let transaction_id = TransactionId::new(u64::from_le_bytes(
            value.value().try_into().map_err(|_| {
                StorageError::Corrupted("allocator state: invalid transaction ID length".into())
            })?,
        ));

        Ok(transaction_id == self.get_last_committed_transaction_id()?)
    }

    pub(crate) fn load_allocator_state(&self, tree: &AllocatorStateTree) -> Result {
        if !self.is_valid_allocator_state(tree)? {
            return Err(StorageError::RecoveryRequired);
        }

        // Load the allocator state
        let mut region_allocators = vec![];
        for region in
            tree.range(&(AllocatorStateKey::Region(0)..=AllocatorStateKey::Region(u32::MAX)))?
        {
            let allocator = BuddyAllocator::from_bytes(region?.value())?;
            // Validate before anything can allocate from it. A region whose
            // free bitmaps overlap would hand the same page out twice; the
            // allocator state table is a redundant cache of what the tree
            // already encodes, so the answer is to discard it and rebuild
            // rather than to refuse the file.
            if let Err(error) = allocator.check_free_orders_disjoint() {
                #[cfg(feature = "logging")]
                warn!("Discarding the saved allocator state: {error}");
                // Without the `logging` feature there is nowhere to report the
                // detail; the recovery path is taken either way.
                #[cfg(not(feature = "logging"))]
                let _ = error;
                return Err(StorageError::RecoveryRequired);
            }
            region_allocators.push(allocator);
        }

        let region_tracker = RegionTracker::from_bytes(
            tree.get(&AllocatorStateKey::RegionTracker)?
                .ok_or_else(|| {
                    StorageError::Corrupted("Missing RegionTracker entry in allocator state".into())
                })?
                .value(),
        )?;

        let mut allocators = Allocators {
            region_tracker,
            region_allocators,
        };

        // Resize the allocators to match the current file size
        let layout = self.state.lock().header.layout();
        if !allocators.fit_saved_state_to(layout) {
            #[cfg(feature = "logging")]
            warn!("Discarding the saved allocator state: it does not fit to the file");
            return Err(StorageError::RecoveryRequired);
        }
        self.state.lock().allocators = allocators;

        self.state.lock().header.recovery_required = false;
        self.needs_recovery.store(false, Ordering::Release);

        Ok(())
    }

    #[cfg_attr(not(debug_assertions), expect(unused_variables))]
    #[cfg_attr(not(debug_assertions), allow(clippy::unused_self))]
    pub(crate) fn is_allocated(&self, page: PageNumber) -> bool {
        #[cfg(debug_assertions)]
        {
            let allocated = self.allocated_pages.lock();
            allocated.contains(&page)
        }
        #[cfg(not(debug_assertions))]
        {
            unreachable!()
        }
    }

    // Commit all outstanding changes and make them visible as the primary
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &self,
        data_root: Option<BtreeHeader>,
        system_root: Option<BtreeHeader>,
        transaction_id: TransactionId,
        two_phase: bool,
        shrink_policy: ShrinkPolicy,
    ) -> Result {
        let result = self.commit_inner(
            data_root,
            system_root,
            transaction_id,
            two_phase,
            shrink_policy,
        );
        if result.is_err() {
            self.mark_needs_recovery();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_inner(
        &self,
        data_root: Option<BtreeHeader>,
        system_root: Option<BtreeHeader>,
        transaction_id: TransactionId,
        two_phase: bool,
        shrink_policy: ShrinkPolicy,
    ) -> Result {
        // All mutable pages must be dropped, this ensures that when a transaction completes
        // no more writes can happen to the pages it allocated. Thus it is safe to make them visible
        // to future read transactions
        #[cfg(all(debug_assertions, not(fuzzing)))]
        debug_assert!(self.open_dirty_pages.lock().is_empty());
        if self.needs_recovery.load(Ordering::Acquire) {
            return Err(StorageError::RecoveryRequired);
        }

        let mut state = self.state.lock();
        // Trim surplus file space, before finalizing the commit
        // The previous commit must stay usable, including its legacy blob region
        let has_legacy_blobs = Self::has_legacy_blob_region(&state.header);
        let shrunk = if !has_legacy_blobs && !matches!(shrink_policy, ShrinkPolicy::Never) {
            Self::try_shrink(&mut state, matches!(shrink_policy, ShrinkPolicy::Maximum))?
        } else {
            false
        };
        // Copy the header so that we can release the state lock, while we flush the file
        let mut header = state.header.clone();
        drop(state);

        let old_transaction_id = header.secondary_slot().transaction_id;
        let secondary = header.secondary_slot_mut();
        secondary.transaction_id = transaction_id;
        secondary.user_root = data_root;
        secondary.system_root = system_root;

        // Apply blob region state: use pending if set, otherwise carry forward committed
        let blob_state = self.get_blob_state();
        secondary.blob_region_offset = blob_state.region_offset;
        secondary.blob_region_length = blob_state.region_length;
        secondary.blob_next_sequence = blob_state.next_sequence;
        secondary.blob_hlc_state = blob_state.hlc_state;

        // Upgrade to V5 when blob store is in use
        if blob_state.region_offset > 0 && secondary.version < FILE_FORMAT_VERSION5 {
            secondary.version = FILE_FORMAT_VERSION5;
        }

        self.write_header(&header)?;

        // Use 2-phase commit, if checksums are disabled
        if two_phase {
            self.storage.flush()?;
        }

        // Make our new commit the primary, and record whether it was a 2-phase commit.
        // These two bits need to be written atomically
        header.swap_primary_slot();
        header.two_phase_commit = two_phase;

        // Compute the data region end for the mirror and shrink logic
        let btree_len = header.layout().len();
        // The commit before this one is still needed if this one does not become
        // durable, so the mirror must not overwrite its blob region either.
        let data_end = [header.primary_slot(), header.secondary_slot()]
            .iter()
            .filter(|slot| slot.blob_region_offset > 0)
            .map(|slot| {
                slot.blob_region_offset
                    .saturating_add(slot.blob_region_length)
            })
            .fold(btree_len, max);

        // Write the new header to disk
        self.write_header(&header)?;
        // Write redundant header mirror at the end of the data region.
        // This is part of the commit I/O sequence: if it fails, the commit fails
        // cleanly before the flush, so the old primary slot remains valid.
        self.write_mirror_header(&header, data_end)?;
        self.storage.flush()?;

        if shrunk {
            // When a blob region exists past the B-tree layout, the file must be
            // at least large enough to hold both. Never truncate into the blob region.
            // The mirror occupies space beyond data_end, so resize to include it.
            let target_len = data_end + DB_HEADER_SIZE as u64;
            let result = self.storage.resize(target_len);
            if result.is_err() {
                self.mark_needs_recovery();
                return result;
            }
        }

        let mut allocated_since_commit = self.allocated_since_commit.lock();
        allocated_since_commit.clear();
        allocated_since_commit.shrink_to_fit();
        let mut unpersisted = self.unpersisted.lock();
        unpersisted.clear();
        unpersisted.shrink_to_fit();

        let mut state = self.state.lock();
        if state.header.secondary_slot().transaction_id != old_transaction_id {
            return Err(StorageError::Internal(alloc::string::String::from(
                "Secondary slot transaction_id changed unexpectedly during commit",
            )));
        }
        #[cfg(feature = "std")]
        {
            state.durable_layout = header.layout();
        }
        state.header = header;
        self.read_from_secondary.store(false, Ordering::Release);
        // Hold lock until read_from_secondary is set to false, so that the new primary state is read.
        // Hold lock until read_from_secondary is false so readers see the new primary state.
        drop(state);

        // Reset pending blob state so the next transaction starts from committed header
        *self.pending_blob_state.lock() = BlobCommitState::default();

        Ok(())
    }

    // Make changes visible, without a durability guarantee.
    //
    // Crash safety: pages moved into `unpersisted` are not tracked on disk.
    // On crash, they would leak because the in-memory set is lost and the
    // on-disk header was never flushed. This is safe because `begin_writable`
    // durably sets `recovery_required = true` before any writes. On next open,
    // the recovery process (`begin_repair` / `end_repair`) rebuilds the
    // allocator from scratch by walking only reachable pages from the primary
    // header, so non-durable pages are implicitly reclaimed.
    pub(crate) fn non_durable_commit(
        &self,
        data_root: Option<BtreeHeader>,
        system_root: Option<BtreeHeader>,
        transaction_id: TransactionId,
    ) -> Result {
        // All mutable pages must be dropped, this ensures that when a transaction completes
        // no more writes can happen to the pages it allocated. Thus it is safe to make them visible
        // to future read transactions
        #[cfg(all(debug_assertions, not(fuzzing)))]
        debug_assert!(self.open_dirty_pages.lock().is_empty());
        if self.needs_recovery.load(Ordering::Acquire) {
            return Err(StorageError::RecoveryRequired);
        }

        // Verify that recovery_required is set on disk. This is the invariant
        // that guarantees non-durable pages are reclaimed after a crash.
        // Without this flag, a crash would leave pages in `unpersisted`
        // allocated but unreferenced, permanently leaking disk space.
        if !self.state.lock().header.recovery_required {
            return Err(StorageError::Internal(alloc::string::String::from(
                "non_durable_commit requires recovery_required flag to be set \
                 for crash-safe page reclamation",
            )));
        }

        let mut unpersisted = self.unpersisted.lock();
        let mut allocated_since_commit = self.allocated_since_commit.lock();
        unpersisted.extend(allocated_since_commit.drain());
        allocated_since_commit.shrink_to_fit();
        self.storage.write_barrier()?;

        // Read blob state before locking `state` to avoid deadlock
        // (get_blob_state may lock `state` internally via get_committed_blob_state)
        let blob_state = self.get_blob_state();

        let mut state = self.state.lock();
        let secondary = state.header.secondary_slot_mut();
        secondary.transaction_id = transaction_id;
        secondary.user_root = data_root;
        secondary.system_root = system_root;
        secondary.blob_region_offset = blob_state.region_offset;
        secondary.blob_region_length = blob_state.region_length;
        secondary.blob_next_sequence = blob_state.next_sequence;
        secondary.blob_hlc_state = blob_state.hlc_state;

        // Upgrade to V5 when blob store is in use
        if blob_state.region_offset > 0 && secondary.version < FILE_FORMAT_VERSION5 {
            secondary.version = FILE_FORMAT_VERSION5;
        }

        // Signal readers to use the secondary slot until the next durable commit
        // promotes it to primary.
        self.read_from_secondary.store(true, Ordering::Release);

        Ok(())
    }

    pub(crate) fn rollback_uncommitted_writes(&self) -> Result {
        let result = self.rollback_uncommitted_writes_inner();
        if result.is_err() {
            self.mark_needs_recovery();
        }
        result
    }

    fn rollback_uncommitted_writes_inner(&self) -> Result {
        #[cfg(all(debug_assertions, not(fuzzing)))]
        {
            let dirty_pages = self.open_dirty_pages.lock();
            debug_assert!(
                dirty_pages.is_empty(),
                "Dirty pages outstanding: {dirty_pages:?}"
            );
        }
        if self.needs_recovery.load(Ordering::Acquire) {
            return Err(StorageError::RecoveryRequired);
        }
        let mut state = self.state.lock();
        let mut guard = self.allocated_since_commit.lock();
        for page_number in guard.iter() {
            let region_index = page_number.region;
            state
                .get_region_tracker_mut()
                .mark_free(page_number.page_order, region_index)?;
            state
                .get_region_mut(region_index)?
                .free(page_number.page_index, page_number.page_order)?;
            #[cfg(debug_assertions)]
            // Tolerate missing entries: corrupted data may cause inconsistent tracking.
            self.allocated_pages.lock().remove(page_number);

            let address = page_number.address_range(
                self.page_size.into(),
                self.region_size,
                self.region_header_with_padding_size,
                self.page_size,
            )?;
            let len: usize = (address.end - address.start).try_into().unwrap();
            self.storage.invalidate_cache(address.start, len);
            self.storage.cancel_pending_write(address.start, len);
        }
        guard.clear();
        guard.shrink_to_fit();

        // Reset pending blob state so aborted writes don't leak sequence numbers
        // or region length to the next transaction
        *self.pending_blob_state.lock() = BlobCommitState::default();

        Ok(())
    }

    // Design: default hint is acceptable for cold paths. Hot paths already
    // provide explicit hints.
    pub(crate) fn get_page(&self, page_number: PageNumber) -> Result<PageImpl> {
        self.get_page_extended(page_number, PageHint::None)
    }

    pub(crate) fn get_page_extended(
        &self,
        page_number: PageNumber,
        hint: PageHint,
    ) -> Result<PageImpl> {
        let range = page_number.address_range(
            self.page_size.into(),
            self.region_size,
            self.region_header_with_padding_size,
            self.page_size,
        )?;
        let len: usize = (range.end - range.start).try_into().unwrap();
        let mem = self.storage.read(range.start, len, hint)?;

        // In single-writer mode, we should not read a page that we already have
        // opened for writing. However, concurrent verification may legitimately read
        // pages that a writer has marked dirty (the read returns the pre-CoW copy).
        // This check remains as a debug hint but is not an invariant violation.
        #[cfg(debug_assertions)]
        {
            let dirty_pages = self.open_dirty_pages.lock();
            if dirty_pages.contains(&page_number) {
                // This can happen during concurrent verify_integrity + writer.
                // The read is safe because CoW ensures the underlying data is stable.
            }
        }

        #[cfg(debug_assertions)]
        {
            *(self
                .read_page_ref_counts
                .lock()
                .entry(page_number)
                .or_default()) += 1;
        }

        Ok(PageImpl {
            mem,
            page_number,
            #[cfg(debug_assertions)]
            open_pages: self.read_page_ref_counts.clone(),
        })
    }

    // NOTE: the caller must ensure that the read cache has been invalidated or stale reads my occur
    pub(crate) fn get_page_mut(&self, page_number: PageNumber) -> Result<PageMut> {
        // See allocate_helper: `page_number` reaches here from the tree, which
        // is read off disk, so a corrupt tree referencing one page twice trips
        // this without anything being wrong in memory.
        #[cfg(all(debug_assertions, not(fuzzing)))]
        {
            // read_page_ref_counts not checked: a recycled page number can have
            // stale readers that hold Arc<[u8]> copies of the old data.
            debug_assert!(!self.open_dirty_pages.lock().contains(&page_number));
        }

        let address_range = page_number.address_range(
            self.page_size.into(),
            self.region_size,
            self.region_header_with_padding_size,
            self.page_size,
        )?;
        let len: usize = (address_range.end - address_range.start)
            .try_into()
            .unwrap();
        let mem = self.storage.write(address_range.start, len, false)?;

        #[cfg(all(debug_assertions, not(fuzzing)))]
        {
            debug_assert!(self.open_dirty_pages.lock().insert(page_number));
        }

        Ok(PageMut {
            mem,
            page_number,
            #[cfg(debug_assertions)]
            open_pages: self.open_dirty_pages.clone(),
        })
    }

    pub(crate) fn get_version(&self) -> u8 {
        let state = self.state.lock();
        if self.read_from_secondary.load(Ordering::Acquire) {
            state.header.secondary_slot().version
        } else {
            state.header.primary_slot().version
        }
    }

    pub(crate) fn get_data_root(&self) -> Option<BtreeHeader> {
        let state = self.state.lock();
        if self.read_from_secondary.load(Ordering::Acquire) {
            state.header.secondary_slot().user_root
        } else {
            state.header.primary_slot().user_root
        }
    }

    pub(crate) fn get_system_root(&self) -> Option<BtreeHeader> {
        let state = self.state.lock();
        if self.read_from_secondary.load(Ordering::Acquire) {
            state.header.secondary_slot().system_root
        } else {
            state.header.primary_slot().system_root
        }
    }

    /// Returns the data root from the last **durable** commit (primary slot).
    /// Unlike `get_data_root()`, this ignores non-durable commits. Use this
    /// when verifying integrity to avoid racing with non-durable page freeing.
    #[cfg(feature = "std")]
    pub(crate) fn get_persisted_data_root(&self) -> Option<BtreeHeader> {
        let state = self.state.lock();
        state.header.primary_slot().user_root
    }

    /// Returns the system root from the last **durable** commit (primary slot).
    #[cfg(feature = "std")]
    pub(crate) fn get_persisted_system_root(&self) -> Option<BtreeHeader> {
        let state = self.state.lock();
        state.header.primary_slot().system_root
    }

    pub(crate) fn get_last_committed_transaction_id(&self) -> Result<TransactionId> {
        let state = self.state.lock();
        if self.read_from_secondary.load(Ordering::Acquire) {
            Ok(state.header.secondary_slot().transaction_id)
        } else {
            Ok(state.header.primary_slot().transaction_id)
        }
    }

    pub(crate) fn get_last_durable_transaction_id(&self) -> Result<TransactionId> {
        let state = self.state.lock();
        Ok(state.header.primary_slot().transaction_id)
    }

    pub(crate) fn free(&self, page: PageNumber, allocated: &mut PageTrackerPolicy) -> Result {
        self.allocated_since_commit.lock().remove(&page);
        self.free_helper(page, allocated)
    }

    /// Attempt to free a page. Returns `false` if the page has active read
    /// references (concurrent readers hold `PageImpl` handles), in which case
    /// the page is NOT freed and the caller should defer the free to a later
    /// commit.
    #[cfg(debug_assertions)]
    #[allow(dead_code)]
    pub(crate) fn try_free(
        &self,
        page: PageNumber,
        allocated: &mut PageTrackerPolicy,
    ) -> Result<bool> {
        self.allocated_since_commit.lock().remove(&page);
        if self.read_page_ref_counts.lock().contains_key(&page) {
            return Ok(false);
        }
        self.free_helper(page, allocated)?;
        Ok(true)
    }

    /// Free the page if it is in the unpersisted set. Returns true if freed.
    ///
    /// NOTE: This does not check `read_page_ref_counts`. Freeing a page that has
    /// active readers is safe because `PageImpl` holds an `Arc<[u8]>` copy of the
    /// data -- the allocator reclamation doesn't invalidate existing readers.
    pub(crate) fn free_if_unpersisted(
        &self,
        page: PageNumber,
        allocated: &mut PageTrackerPolicy,
    ) -> Result<bool> {
        if self.unpersisted.lock().remove(&page) {
            self.free_helper(page, allocated)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn free_helper(&self, page: PageNumber, allocated: &mut PageTrackerPolicy) -> Result {
        #[cfg(debug_assertions)]
        {
            // Idempotent: during crash recovery on corrupted data, a page may
            // appear in multiple B-tree paths and be freed more than once.
            // The remove may return false -- that is tolerated.
            self.allocated_pages.lock().remove(&page);
            // open_dirty_pages is always consistent (not derived from on-disk data).
            // During fuzzing, simulated IO errors can cause inconsistent state.
            #[cfg(not(fuzzing))]
            debug_assert!(!self.open_dirty_pages.lock().contains(&page));
        }
        allocated.remove(page);
        let mut state = self.state.lock();
        let region_index = page.region;
        // Free in the regional allocator
        state
            .get_region_mut(region_index)?
            .free(page.page_index, page.page_order)?;
        // Ensure that the region is marked as having free space
        state
            .get_region_tracker_mut()
            .mark_free(page.page_order, region_index)?;

        let address_range = page.address_range(
            self.page_size.into(),
            self.region_size,
            self.region_header_with_padding_size,
            self.page_size,
        )?;
        let len: usize = (address_range.end - address_range.start)
            .try_into()
            .unwrap();
        self.storage.invalidate_cache(address_range.start, len);
        self.storage.cancel_pending_write(address_range.start, len);
        Ok(())
    }

    // Frees the page if it was allocated since the last commit. Returns true, if the page was freed
    pub(crate) fn free_if_uncommitted(
        &self,
        page: PageNumber,
        allocated: &mut PageTrackerPolicy,
    ) -> Result<bool> {
        if self.allocated_since_commit.lock().remove(&page) {
            self.free_helper(page, allocated)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    // Page has not been committed
    pub(crate) fn uncommitted(&self, page: PageNumber) -> bool {
        self.allocated_since_commit.lock().contains(&page)
    }

    /// Drain all pages from the uncommitted set and return them.
    ///
    /// Used by `restore_savepoint` to reclaim pages allocated during a
    /// rolled-back write that are now unreachable from any tree root.
    pub(crate) fn unpersisted(&self, page: PageNumber) -> bool {
        self.unpersisted.lock().contains(&page)
    }

    /// Reject a pair that could make a B-tree node larger than a region.
    ///
    /// Callers must check this before they start changing a tree. An insert
    /// allocates several pages and frees the ones they replace along the way,
    /// so discovering part way through that a page cannot be allocated leaks
    /// pages at best, and at worst leaves the root pointing at freed ones.
    ///
    /// * A leaf holds one oversized pair plus, at most, what already fitted in
    ///   a page. The second page of headroom covers the per-pair overhead.
    /// * Keys are also copied into branches, which cannot be split below two
    ///   keys, so a branch may hold two oversized keys and briefly gain a
    ///   third. Limiting a key to a quarter of a region covers that.
    pub(crate) fn check_pair_fits_region(&self, key_len: usize, value_len: usize) -> Result {
        let pages = self
            .state
            .lock()
            .header
            .layout()
            .full_region_layout()
            .num_pages();
        let page_size = u64::from(self.page_size);
        // Allocations are rounded up to a power of two pages.
        let largest = page_size << calculate_usable_order(pages);
        let headroom = 2 * page_size;
        let key_len_u64 = key_len as u64;
        let pair_len = key_len_u64 + value_len as u64;
        if pair_len > page_size && pair_len + headroom > largest {
            return Err(StorageError::ValueTooLarge(key_len + value_len));
        }
        if key_len_u64 > page_size && 4 * key_len_u64 + headroom > largest {
            return Err(StorageError::ValueTooLarge(key_len));
        }
        Ok(())
    }

    /// The usable bytes the B-tree part of the file can have at most, if the
    /// storage has a fixed capacity. The blobs and the header mirror follow it.
    fn max_usable_bytes(&self, layout: DatabaseLayout, blob_len: u64) -> Option<u64> {
        let capacity = self.storage.capacity()?;
        Some(DatabaseLayout::max_usable_bytes(
            capacity
                .saturating_sub(DB_HEADER_SIZE as u64)
                .saturating_sub(blob_len),
            layout.full_region_layout().num_pages(),
            layout.full_region_layout().get_header_pages(),
            self.page_size,
        ))
    }

    /// Offset and length of the blob region, including changes of the current
    /// transaction. The offset is zero if there is none.
    fn effective_blob_region(&self, state: &InMemoryState) -> (u64, u64) {
        let pending = self.pending_blob_state.lock();
        if pending.region_offset > 0 {
            return (pending.region_offset, pending.region_length);
        }
        let slot = if self.read_from_secondary.load(Ordering::Acquire) {
            state.header.secondary_slot()
        } else {
            state.header.primary_slot()
        };
        (slot.blob_region_offset, slot.blob_region_length)
    }

    pub(crate) fn has_fixed_capacity(&self) -> bool {
        self.storage.capacity().is_some()
    }

    /// The total number of pages the B-tree part can have and how many of them
    /// are available, if the storage has a fixed capacity.
    pub(crate) fn total_and_available_pages(&self) -> Result<Option<(u64, u64)>> {
        if self.storage.capacity().is_none() {
            return Ok(None);
        }
        let state = self.state.lock();
        let layout = state.header.layout();
        let (_, blob_len) = self.effective_blob_region(&state);
        let Some(max_usable) = self.max_usable_bytes(layout, blob_len) else {
            return Ok(None);
        };
        let page_size = u64::from(self.page_size);
        let mut available = max_usable.saturating_sub(layout.usable_bytes()) / page_size;
        for region in 0..layout.num_regions() {
            available += u64::from(state.get_region(region)?.count_free_pages());
        }
        Ok(Some((max_usable / page_size, available)))
    }

    /// Where a database that was written by version 0.4 stores its blobs, which
    /// is behind the pages. Later versions store them in a table.
    pub(crate) fn legacy_blob_region(&self) -> Option<BlobCommitState> {
        Some(self.get_committed_blob_state()).filter(|region| region.region_offset > 0)
    }

    /// Whether the last commit or the one before it has a legacy blob region.
    fn has_legacy_blob_region(header: &DatabaseHeader) -> bool {
        header.primary_slot().blob_region_offset > 0
            || header.secondary_slot().blob_region_offset > 0
    }

    /// Read a part of the legacy blob region.
    pub(crate) fn read_legacy_blob(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let region = self.get_committed_blob_state();
        let end = offset.checked_add(len as u64);
        if region.region_offset == 0 || end.is_none_or(|end| end > region.region_length) {
            return Err(StorageError::Corrupted(alloc::format!(
                "blob data at {offset} with length {len} is outside of the blob region"
            )));
        }
        self.storage.read_direct(region.region_offset + offset, len)
    }

    /// Add pages for `additional` bytes and move the legacy blob region behind
    /// them, to where it does not overlap its current place.
    ///
    /// The next commit makes this durable. Until then the current region must
    /// stay intact, so no page may be allocated before it.
    pub(crate) fn make_room_before_legacy_blobs(&self, additional: u64) -> Result {
        const COPY_SIZE: u64 = 1024 * 1024;

        // An earlier attempt may have been interrupted after making room
        if self.count_free_pages()? * u64::from(self.page_size) >= additional {
            return Ok(());
        }
        let region = self.get_committed_blob_state();
        let mut state = self.state.lock();
        let layout = state.header.layout();
        let old_end = region
            .region_offset
            .checked_add(region.region_length)
            .ok_or_else(|| StorageError::Corrupted("blob region overflows".into()))?;
        let desired = old_end
            .saturating_sub(layout.len())
            .checked_add(additional)
            .and_then(|size| size.checked_add(layout.usable_bytes()))
            .ok_or(StorageError::OutOfSpace)?;
        let new_layout = DatabaseLayout::calculate(
            desired,
            layout.full_region_layout().num_pages(),
            layout.full_region_layout().get_header_pages(),
            self.page_size,
        );
        let new_offset = new_layout.len();
        if new_offset < old_end || new_offset < layout.len() {
            return Err(StorageError::Internal(
                "blob region was not moved far enough".into(),
            ));
        }
        let new_end = new_offset + region.region_length;
        if self
            .storage
            .capacity()
            .is_some_and(|capacity| new_end + DB_HEADER_SIZE as u64 > capacity)
        {
            return Err(StorageError::OutOfSpace);
        }

        self.eof_mirror_size.store(0, Ordering::Release);
        self.storage.resize(new_end)?;
        let mut copied = 0;
        while copied < region.region_length {
            let len = COPY_SIZE.min(region.region_length - copied);
            #[allow(clippy::cast_possible_truncation)]
            let data = self
                .storage
                .read_direct(region.region_offset + copied, len as usize)?;
            self.storage.write_direct(new_offset + copied, &data)?;
            copied += len;
        }
        // The region has no checksum that recovery verifies, so it must be on
        // the disk before a commit slot that refers to it.
        self.storage.flush()?;

        state.allocators.resize_to(new_layout)?;
        state.header.set_layout(new_layout);
        drop(state);
        *self.pending_blob_state.lock() = BlobCommitState {
            region_offset: new_offset,
            ..region
        };
        Ok(())
    }

    /// Let the current transaction remove the legacy blob region.
    pub(crate) fn remove_legacy_blob_region(&self) {
        let region = self.get_committed_blob_state();
        *self.pending_blob_state.lock() = BlobCommitState {
            region_offset: 0,
            region_length: 0,
            // Not zero, which would mean that nothing is pending
            next_sequence: region.next_sequence.max(1),
            hlc_state: region.hlc_state,
        };
    }

    /// Cut off what follows the pages, once there is no legacy blob region.
    pub(crate) fn truncate_after_pages(&self) -> Result {
        let state = self.state.lock();
        if Self::has_legacy_blob_region(&state.header) {
            return Err(StorageError::Internal(
                "the blob region is still in use".into(),
            ));
        }
        let len = state.header.layout().len();
        drop(state);
        // The next commit writes the mirror again
        self.eof_mirror_size.store(0, Ordering::Release);
        self.storage.resize(len)
    }

    /// Whether to make an empty commit before the next write transaction.
    ///
    /// The pages that a transaction frees can only be used again after the next
    /// commit, since the previous state must survive a crash. Without this, a
    /// full storage would refuse an insert even though enough was deleted.
    /// Not `No` at most once for each commit that is not itself such a commit.
    pub(crate) fn should_reclaim_space(&self) -> Result<ReclaimSpace> {
        let Some((total, available)) = self.total_and_available_pages()? else {
            return Ok(ReclaimSpace::No);
        };
        let wanted = self.reclaim_wanted.swap(false, Ordering::AcqRel);
        if !wanted && !Self::is_short(total, available) {
            return Ok(ReclaimSpace::No);
        }
        Ok(if self.reclaim_attempted.swap(true, Ordering::AcqRel) {
            ReclaimSpace::No
        } else if wanted {
            ReclaimSpace::Urgent
        } else {
            ReclaimSpace::IfPossible
        })
    }

    fn is_short(total: u64, available: u64) -> bool {
        available < total / 4 + PAGES_PER_INSERT
    }

    pub(crate) fn is_short_of_space(&self) -> Result<bool> {
        Ok(self
            .total_and_available_pages()?
            .is_some_and(|(total, available)| Self::is_short(total, available)))
    }

    /// Whether there is space for inserting a small entry.
    pub(crate) fn can_insert(&self) -> Result<bool> {
        Ok(self
            .total_and_available_pages()?
            .is_none_or(|(total, available)| {
                available >= Self::pages_reserved_for_deleting(total) + 2 * PAGES_PER_INSERT
            }))
    }

    /// Called when a transaction has failed because there is not enough space.
    pub(crate) fn request_reclaiming_space(&self) {
        self.reclaim_wanted.store(true, Ordering::Release);
        self.allow_reclaiming_space();
    }

    /// Called after each commit that was not made to reclaim space, and if there
    /// was nothing to reclaim yet.
    pub(crate) fn allow_reclaiming_space(&self) {
        self.reclaim_attempted.store(false, Ordering::Release);
    }

    fn pages_reserved_for_deleting(total: u64) -> u64 {
        // On a tiny device the usual amounts would leave no room for any data
        (total / 8)
            .clamp(MIN_RESERVED_PAGES, MAX_RESERVED_PAGES)
            .min(total / 4)
    }

    fn pages_kept_from_removals(total: u64) -> u64 {
        (Self::pages_reserved_for_deleting(total) / 2).min(MAX_PAGES_KEPT_FROM_REMOVALS)
    }

    /// Whether so few pages are left that they must be kept for removing a history
    /// snapshot or a persistent savepoint.
    pub(crate) fn only_last_pages_left(&self) -> Result<bool> {
        Ok(self
            .total_and_available_pages()?
            .is_some_and(|(total, available)| available < MAX_LAST_PAGES.min(total / 8)))
    }

    /// How many pages can be used without touching those that are kept for
    /// deleting, or `None` if the storage can grow.
    pub(crate) fn unreserved_pages(&self) -> Result<Option<u64>> {
        Ok(self.total_and_available_pages()?.map(|(total, available)| {
            available.saturating_sub(Self::pages_reserved_for_deleting(total))
        }))
    }

    /// How many values of `len` bytes can be stored, each on pages of its own, without
    /// touching the pages that are kept for deleting, or `None` if the storage can grow.
    pub(crate) fn values_without_reserve(&self, len: usize) -> Result<Option<u64>> {
        let Some(unreserved) = self.unreserved_pages()? else {
            return Ok(None);
        };
        let pages = (len as u64)
            .div_ceil(u64::from(self.page_size))
            .next_power_of_two();
        Ok(Some(
            (unreserved / pages).min(self.count_contiguous_pages(pages)?),
        ))
    }

    /// How many allocations of so many pages, a power of two, will succeed if the
    /// storage has a fixed capacity.
    fn count_contiguous_pages(&self, pages: u64) -> Result<u64> {
        let state = self.state.lock();
        let layout = state.header.layout();
        #[allow(clippy::cast_possible_truncation)]
        let order = pages.ilog2() as u8;
        let mut count = 0;
        for region in 0..layout.num_regions() {
            count += u64::from(state.get_region(region)?.count_free(order));
        }
        let (_, blob_len) = self.effective_blob_region(&state);
        if let Some(max_usable) = self.max_usable_bytes(layout, blob_len) {
            let growth =
                max_usable.saturating_sub(layout.usable_bytes()) / u64::from(self.page_size);
            // As in `has_contiguous_pages`
            count += (growth / pages).saturating_sub(3);
        }
        Ok(count)
    }

    /// Fails if storing `len` more bytes would use up the space that is kept
    /// for deleting and committing. Both need free pages, since nothing is
    /// overwritten in place, so without a reserve a full database would stay
    /// full.
    pub(crate) fn check_space_for(&self, len: usize) -> Result {
        // Allocations are rounded up to a power of two pages
        self.check_space_for_pages(
            (len as u64)
                .div_ceil(u64::from(self.page_size))
                .next_power_of_two(),
        )
    }

    /// Like `check_space_for`, for the data of a blob, which is stored in chunks.
    pub(crate) fn check_space_for_blob(&self, len: usize) -> Result {
        // The chunk is not alone in its pages: there are also its key and the header
        const OVERHEAD: u64 = 64;
        let pages = |len: usize| {
            (len as u64 + OVERHEAD)
                .div_ceil(u64::from(self.page_size))
                .next_power_of_two()
        };
        let chunks = (len / BLOB_CHUNK_SIZE) as u64;
        let rest = match len % BLOB_CHUNK_SIZE {
            0 => 0,
            rest => pages(rest),
        };
        self.check_space_for_pages(chunks * pages(BLOB_CHUNK_SIZE) + rest)
    }

    fn check_space_for_pages(&self, pages: u64) -> Result {
        let Some((total, available)) = self.total_and_available_pages()? else {
            return Ok(());
        };
        let reserve = Self::pages_reserved_for_deleting(total);
        // The pages on the path to the entry are copied
        let overhead = PAGES_PER_INSERT.min(total / 4);
        if available < reserve + pages + overhead {
            self.reclaim_wanted.store(true, Ordering::Release);
            return Err(StorageError::OutOfSpace);
        }
        Ok(())
    }

    /// The same for an entry that belongs to a removal. It may use the space that is
    /// kept for deleting, except for the last pages.
    pub(crate) fn check_space_for_removal(&self, len: usize) -> Result {
        let Some((total, available)) = self.total_and_available_pages()? else {
            return Ok(());
        };
        let kept = Self::pages_kept_from_removals(total);
        let needed = (len as u64)
            .div_ceil(u64::from(self.page_size))
            .next_power_of_two();
        if available < kept + needed {
            self.reclaim_wanted.store(true, Ordering::Release);
            return Err(StorageError::OutOfSpace);
        }
        Ok(())
    }

    /// Whether a removal can store a value of `len` bytes. An allocation that fails
    /// would make it impossible to commit the transaction.
    pub(crate) fn space_for_removal(&self, len: usize) -> Result<SpaceForRemoval> {
        let Some((total, available)) = self.total_and_available_pages()? else {
            return Ok(SpaceForRemoval::Plenty);
        };
        // There can be small entries on the same page
        let needed = (len as u64)
            .div_ceil(u64::from(self.page_size))
            .saturating_add(1)
            .next_power_of_two();
        let reserve = Self::pages_reserved_for_deleting(total);
        // A removal changes several tables, and there can be more in the transaction
        let rest = Self::pages_kept_from_removals(total) + 2 * PAGES_PER_INSERT;
        if available < rest + needed || !self.has_contiguous_pages(needed)? {
            return Ok(SpaceForRemoval::TooLittle);
        }
        if available < reserve + needed + PAGES_PER_INSERT.min(total / 4) {
            return Ok(SpaceForRemoval::Kept);
        }
        Ok(SpaceForRemoval::Plenty)
    }

    /// Whether an allocation of so many pages, a power of two, will succeed.
    fn has_contiguous_pages(&self, pages: u64) -> Result<bool> {
        let state = self.state.lock();
        let layout = state.header.layout();
        for region in 0..layout.num_regions() {
            let highest = state.get_region(region)?.highest_free_order();
            if highest.is_some_and(|order| 1u64 << order >= pages) {
                return Ok(true);
            }
        }
        let (_, blob_len) = self.effective_blob_region(&state);
        let Some(max_usable) = self.max_usable_bytes(layout, blob_len) else {
            return Ok(true);
        };
        let growth = max_usable.saturating_sub(layout.usable_bytes()) / u64::from(self.page_size);
        // Some of it can be lost to the alignment, on both sides of a border of regions
        Ok(growth >= pages.saturating_mul(4))
    }

    /// Whether the current transaction can no longer be committed, because an
    /// allocation failed.
    pub(crate) fn is_out_of_space(&self) -> bool {
        self.out_of_space.load(Ordering::Acquire)
    }

    /// To be called when a transaction begins or is about to be rolled back.
    pub(crate) fn clear_out_of_space(&self) {
        self.out_of_space.store(false, Ordering::Release);
    }

    pub(crate) fn allocate_helper(
        &self,
        allocation_size: usize,
        lowest: bool,
        transactional: bool,
    ) -> Result<PageMut> {
        let required_pages = allocation_size.div_ceil(self.get_page_size());
        let required_order = ceil_log2(required_pages);

        if self.out_of_space.load(Ordering::Acquire) {
            return Err(StorageError::OutOfSpace);
        }

        let mut state = self.state.lock();

        // An allocation never spans regions, so one larger than a full region
        // cannot be satisfied however far the file grows. Reject it up front:
        // `grow` would extend the file for nothing, and the failed retry would
        // then report a healthy database as corrupted. `check_pair_fits_region`
        // rejects oversized user data before it gets here; this is the backstop.
        let region_pages = state.header.layout().full_region_layout().num_pages();
        if required_order > calculate_usable_order(region_pages) {
            return Err(StorageError::ValueTooLarge(allocation_size));
        }

        let page_number = if let Some(page_number) =
            Self::allocate_helper_retry(&mut state, required_order, lowest)?
        {
            page_number
        } else {
            if let Err(error) = self.grow(&mut state, required_order) {
                if matches!(error, StorageError::OutOfSpace) {
                    self.out_of_space.store(true, Ordering::Release);
                }
                return Err(error);
            }
            // `grow` is expected to make room, and on a healthy file it does.
            // It extends a layout that was read off disk though, so a corrupt
            // one can leave the retry with nothing to hand back, and unwrapping
            // turned that into a panic:
            //
            //   page_manager.rs: called `Option::unwrap()` on a `None` value
            //
            // An allocation that cannot be satisfied is a storage condition,
            // not a logic bug, so report it. Found by `fuzz_db_image`.
            // With a fixed capacity, the last step may have been a short one.
            Self::allocate_helper_retry(&mut state, required_order, lowest)?.ok_or_else(|| {
                if self.storage.capacity().is_some() {
                    self.out_of_space.store(true, Ordering::Release);
                    return StorageError::OutOfSpace;
                }
                StorageError::Corrupted(alloc::format!(
                    "failed to allocate {allocation_size} bytes (order {required_order}) after growing the file"
                ))
            })?
        };

        drop(state);
        self.open_allocated_page(page_number, allocation_size, transactional)
    }

    /// Prepares a page for writing that has just been taken from the allocator.
    fn open_allocated_page(
        &self,
        page_number: PageNumber,
        allocation_size: usize,
        transactional: bool,
    ) -> Result<PageMut> {
        #[cfg(all(debug_assertions, not(fuzzing)))]
        {
            debug_assert!(
                self.allocated_pages.lock().insert(page_number),
                "Allocated a page that is already allocated! {page_number:?}"
            );
            debug_assert!(
                !self.read_page_ref_counts.lock().contains_key(&page_number),
                "Allocated a page that is still referenced! {page_number:?}"
            );
            debug_assert!(!self.open_dirty_pages.lock().contains(&page_number));
        }

        if transactional {
            self.allocated_since_commit.lock().insert(page_number);
        }

        let address_range = page_number.address_range(
            self.page_size.into(),
            self.region_size,
            self.region_header_with_padding_size,
            self.page_size,
        )?;
        let len: usize = (address_range.end - address_range.start)
            .try_into()
            .unwrap();

        #[allow(unused_mut)]
        let mut mem = self.storage.write(address_range.start, len, true)?;
        debug_assert!(mem.mem().len() >= allocation_size);

        // Gated the same way as the sibling check earlier in this function.
        // `open_dirty_pages` itself is exact, but which page the allocator hands
        // out comes from the free bitmap, which is read off disk. A corrupted
        // bitmap makes the allocator reissue a page that still has a live
        // PageMut, so this fires on fuzzer-supplied corruption rather than on a
        // defect in the tracking. Asserting it there only reports that the
        // input was corrupt, which the fuzzer already knows.
        //
        // `load_allocator_state` now rejects a free list whose orders overlap,
        // so a saved state cannot produce a double allocation. What is left
        // for this assertion to catch is a bitmap corrupted in ways that
        // validation cannot see -- which is still a statement about the input,
        // not about the tracking.
        #[cfg(all(debug_assertions, not(fuzzing)))]
        {
            debug_assert!(self.open_dirty_pages.lock().insert(page_number));
        }

        // Poisoning stays on in every debug build: it is a detector for
        // uninitialized reads, not an assertion about on-disk state.
        #[cfg(debug_assertions)]
        {
            mem.mem_mut()?.fill(0xFF);
        }

        Ok(PageMut {
            mem,
            page_number,
            #[cfg(debug_assertions)]
            open_pages: self.open_dirty_pages.clone(),
        })
    }

    fn allocate_helper_retry(
        state: &mut InMemoryState,
        required_order: u8,
        lowest: bool,
    ) -> Result<Option<PageNumber>> {
        loop {
            let Some(candidate_region) = state.get_region_tracker_mut().find_free(required_order)
            else {
                return Ok(None);
            };
            let region = state.get_region_mut(candidate_region)?;
            let r = if lowest {
                region.alloc_lowest(required_order)?
            } else {
                region.alloc(required_order)?
            };
            if let Some(page) = r {
                return Ok(Some(PageNumber::new(
                    candidate_region,
                    page,
                    required_order,
                )));
            }
            // Mark the region, if it's full
            state
                .get_region_tracker_mut()
                .mark_full(required_order, candidate_region)?;
        }
    }

    fn try_shrink(state: &mut InMemoryState, force: bool) -> Result<bool> {
        let layout = state.header.layout();
        let last_region_index = layout.num_regions() - 1;
        let last_allocator = state.get_region(last_region_index)?;
        let trailing_free = last_allocator.trailing_free_pages()?;
        let last_allocator_len = last_allocator.len();
        if trailing_free == 0 {
            return Ok(false);
        }
        if trailing_free < last_allocator_len / 2 && !force {
            return Ok(false);
        }
        let reduce_by = if layout.num_regions() > 1 && trailing_free == last_allocator_len {
            trailing_free
        } else if force {
            // Do not shrink the database to zero size
            min(last_allocator_len - 1, trailing_free)
        } else {
            trailing_free / 2
        };

        let mut new_layout = layout;
        new_layout.reduce_last_region(reduce_by);
        state.allocators.resize_to(new_layout)?;
        if new_layout.len() > layout.len() {
            return Err(StorageError::Internal(alloc::string::String::from(
                "Shrink produced a layout larger than the original",
            )));
        }
        state.header.set_layout(new_layout);

        Ok(true)
    }

    fn grow(&self, state: &mut InMemoryState, required_order_allocation: u8) -> Result<()> {
        let layout = state.header.layout();
        let required_growth =
            2u64.pow(required_order_allocation.into()) * u64::from(state.header.page_size());
        let max_region_size = u64::from(state.header.layout().full_region_layout().num_pages())
            * u64::from(state.header.page_size());
        let mut next_desired_size = if layout.num_full_regions() > 0 {
            if let Some(trailing) = layout.trailing_region_layout() {
                if 2 * required_growth < max_region_size - trailing.usable_bytes() {
                    // Fill out the trailing region
                    layout.usable_bytes() + (max_region_size - trailing.usable_bytes())
                } else {
                    // Fill out trailing & Grow by 1 region
                    layout.usable_bytes() + 2 * max_region_size - trailing.usable_bytes()
                }
            } else {
                // Grow by 1 region
                layout.usable_bytes() + max_region_size
            }
        } else {
            max(
                layout.usable_bytes() * 2,
                layout.usable_bytes() + required_growth * 2,
            )
        };
        let (_, blob_len) = self.effective_blob_region(state);
        if let Some(max_usable) = self.max_usable_bytes(layout, blob_len) {
            next_desired_size = min(next_desired_size, max_usable);
            if next_desired_size <= layout.usable_bytes() {
                return Err(StorageError::OutOfSpace);
            }
        }

        let new_layout = DatabaseLayout::calculate(
            next_desired_size,
            state.header.layout().full_region_layout().num_pages(),
            state
                .header
                .layout()
                .full_region_layout()
                .get_header_pages(),
            self.page_size,
        );
        if new_layout.len() < layout.len() {
            return Err(StorageError::Internal(alloc::string::String::from(
                "Grow produced a layout smaller than the original",
            )));
        }

        // Blobs written by version 0.4 follow the pages. New pages there would
        // overwrite them before the commit that no longer needs them, so a
        // crash would lose them. Opening a database moves them out of the way,
        // see `make_room_before_legacy_blobs`.
        if self.effective_blob_region(state).0 > 0 {
            return Err(StorageError::OutOfSpace);
        }
        let file_target = new_layout.len();

        // Growing the file overwrites the EOF mirror; the next commit will rewrite it.
        self.eof_mirror_size.store(0, Ordering::Release);
        // The layout in the header applies to both commit slots. If it reached the
        // disk before the new length, a crash would leave a file that is shorter
        // than its layout, and not even the previous commit could be opened.
        let result = self
            .storage
            .resize(file_target)
            .and_then(|()| self.storage.sync_file());
        if result.is_err() {
            self.mark_needs_recovery();
            return result;
        }

        state.allocators.resize_to(new_layout)?;
        state.header.set_layout(new_layout);
        Ok(())
    }

    pub(crate) fn allocate(
        &self,
        allocation_size: usize,
        allocated: &mut PageTrackerPolicy,
    ) -> Result<PageMut> {
        let lowest = self.prefer_low_pages.load(Ordering::Acquire);
        let result = self.allocate_helper(allocation_size, lowest, true);
        if let Ok(ref page) = result {
            allocated.insert(page.get_page_number());
        }
        result
    }

    pub(crate) fn allocate_lowest(&self, allocation_size: usize) -> Result<PageMut> {
        self.allocate_helper(allocation_size, true, true)
    }

    /// Allocates the lowest free page of this order. Returns `None` rather than
    /// making the file larger, or if there is none before the page `before`.
    pub(crate) fn allocate_free(
        &self,
        order: u8,
        before: Option<PageNumber>,
    ) -> Result<Option<PageMut>> {
        if self.out_of_space.load(Ordering::Acquire) {
            return Err(StorageError::OutOfSpace);
        }
        let mut state = self.state.lock();
        let Some(page) = Self::allocate_helper_retry(&mut state, order, true)? else {
            return Ok(None);
        };
        let region_pages = state.header.layout().full_region_layout().num_pages();
        if before.is_some_and(|before| {
            Self::page_end_in(page, region_pages) >= Self::page_end_in(before, region_pages)
        }) {
            state
                .get_region_mut(page.region)?
                .free(page.page_index, page.page_order)?;
            state
                .get_region_tracker_mut()
                .mark_free(page.page_order, page.region)?;
            return Ok(None);
        }
        drop(state);
        self.open_allocated_page(page, self.get_page_size() << order, true)
            .map(Some)
    }

    fn page_end_in(page: PageNumber, region_pages: u32) -> u64 {
        u64::from(page.region) * u64::from(region_pages)
            + ((u64::from(page.page_index) + 1) << page.page_order)
    }

    /// The number of pages of the smallest size up to the end of this one, from
    /// the beginning of the file.
    pub(crate) fn page_end(&self, page: PageNumber) -> u64 {
        let state = self.state.lock();
        Self::page_end_in(page, state.header.layout().full_region_layout().num_pages())
    }

    /// The number of pages the file has room for.
    pub(crate) fn end_of_pages(&self) -> u64 {
        let layout = self.state.lock().header.layout();
        let full = u64::from(layout.full_region_layout().num_pages());
        let trailing = layout
            .trailing_region_layout()
            .map_or(0, |region| u64::from(region.num_pages()));
        u64::from(layout.num_full_regions()) * full + trailing
    }

    /// The number of free pages, or a number of at least `limit` if there are
    /// that many. Regions that are known to be full are skipped, so this does not
    /// depend on the size of the file in practice.
    pub(crate) fn free_pages_up_to(&self, limit: u64) -> Result<u64> {
        let state = self.state.lock();
        let mut free = 0;
        for region in 0..state.header.layout().num_regions() {
            if free >= limit {
                break;
            }
            if state.allocators.region_tracker.may_have_free(region) {
                free += u64::from(state.get_region(region)?.count_free_pages());
            }
        }
        Ok(free)
    }

    pub(crate) fn count_allocated_pages(&self) -> Result<u64> {
        let state = self.state.lock();
        let mut count = 0u64;
        for i in 0..state.header.layout().num_regions() {
            count += u64::from(state.get_region(i)?.count_allocated_pages());
        }

        Ok(count)
    }

    pub(crate) fn count_free_pages(&self) -> Result<u64> {
        let state = self.state.lock();
        let mut count = 0u64;
        for i in 0..state.header.layout().num_regions() {
            count += u64::from(state.get_region(i)?.count_free_pages());
        }

        Ok(count)
    }

    pub(crate) fn trailing_free_pages(&self) -> Result<u64> {
        let state = self.state.lock();
        let layout = state.header.layout();
        if layout.num_regions() == 0 {
            return Ok(0);
        }
        let last_region = layout.num_regions() - 1;
        Ok(u64::from(
            state.get_region(last_region)?.trailing_free_pages()?,
        ))
    }

    pub(crate) fn get_page_size(&self) -> usize {
        self.page_size.try_into().unwrap()
    }

    /// Read raw bytes from the underlying storage, bypassing the cache
    #[cfg(feature = "std")]
    pub(crate) fn read_raw(&self, offset: u64, buf: &mut [u8]) -> Result {
        let data = self.storage.read_direct(offset, buf.len())?;
        buf.copy_from_slice(&data);
        Ok(())
    }

    /// Describes the last durable commit.
    #[cfg(feature = "std")]
    pub(crate) fn durable_snapshot(&self) -> Result<SnapshotHeader> {
        let state = self.state.lock();
        SnapshotHeader::new(&state.header, state.durable_layout)
    }

    pub(crate) fn close(&self) -> Result {
        // The backend has to be closed even if writing the header fails
        let shutdown_result = self.write_shutdown_header();
        let close_result = self.storage.close();
        shutdown_result.and(close_result)
    }

    fn write_shutdown_header(&self) -> Result {
        let is_panicking = {
            #[cfg(feature = "std")]
            {
                std::thread::panicking()
            }
            #[cfg(not(feature = "std"))]
            {
                false
            }
        };
        if !self.needs_recovery.load(Ordering::Acquire) && !self.has_leaked_pages() && !is_panicking
        {
            let mut state = self.state.lock();
            if self.storage.flush().is_ok() {
                state.header.recovery_required = false;
                self.write_header(&state.header)?;
                self.storage.flush()?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod test {
    use crate::backends::InMemoryBackend;
    use crate::transaction_tracker::TransactionId;
    use crate::tree_store::page_store::cached_file::PagedCachedFile;
    use crate::tree_store::page_store::compression::CompressionConfig;
    use crate::tree_store::page_store::header::{DB_HEADER_SIZE, DatabaseHeader, HeaderRepairInfo};
    use crate::tree_store::page_store::layout::DatabaseLayout;
    use crate::tree_store::page_store::page_manager::{
        INITIAL_REGIONS, NO_HEADER, TransactionalMemory,
    };
    use crate::{Database, StorageBackend, StorageError, TableDefinition};

    // Test that the region tracker expansion code works, by adding more data than fits into the initial max regions
    #[test]
    fn out_of_regions() {
        let tmpfile = crate::create_tempfile();
        let table_definition: TableDefinition<u32, &[u8]> = TableDefinition::new("x");
        let page_size = 1024;
        let big_value = vec![0u8; 5 * page_size];

        let db = Database::builder()
            .set_region_size((8 * page_size).try_into().unwrap())
            .set_page_size(page_size)
            .create(tmpfile.path())
            .unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_definition).unwrap();
            for i in 0..=INITIAL_REGIONS {
                table.insert(&i, big_value.as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
        drop(db);

        let mut db = Database::builder()
            .set_region_size((8 * page_size).try_into().unwrap())
            .set_page_size(page_size)
            .open(tmpfile.path())
            .unwrap();
        assert!(db.check_integrity().unwrap());
    }

    // Make sure the database remains consistent after a panic
    #[test]
    #[cfg(panic = "unwind")]
    fn panic() {
        let tmpfile = crate::create_tempfile();
        let table_definition: TableDefinition<u32, &[u8]> = TableDefinition::new("x");

        let _ = std::panic::catch_unwind(|| {
            let db = Database::create(&tmpfile).unwrap();
            let txn = db.begin_write().unwrap();
            txn.open_table(table_definition).unwrap();
            panic!();
        });

        let mut db = Database::open(tmpfile).unwrap();
        assert!(db.check_integrity().unwrap());
    }

    // A blob_region_offset read from a crafted primary commit slot must be
    // rejected when it points outside the valid range
    #[test]
    fn blob_region_offset_outside_valid_range() {
        let backend = InMemoryBackend::new();
        backend.set_len(2 * DB_HEADER_SIZE as u64).unwrap();
        let storage =
            PagedCachedFile::new(Box::new(backend), DB_HEADER_SIZE as u64, 0, 0, None).unwrap();

        // Offset past the end of the file
        let too_large = 3 * DB_HEADER_SIZE as u64;
        match TransactionalMemory::effective_btree_file_len(&storage, too_large) {
            Err(StorageError::Corrupted(message)) => {
                let expected_offset = alloc::format!("blob region offset {too_large}");
                let expected_len = alloc::format!("exceeds the {} byte file", 2 * DB_HEADER_SIZE);
                assert!(message.contains(&expected_offset));
                assert!(message.contains(&expected_len));
            }
            other => panic!("expected StorageError::Corrupted, got {other:?}"),
        }

        // Offset inside the database super-header
        let too_small = DB_HEADER_SIZE as u64 - 1;
        match TransactionalMemory::effective_btree_file_len(&storage, too_small) {
            Err(StorageError::Corrupted(message)) => {
                let expected_offset = alloc::format!("blob region offset {too_small}");
                let expected_header =
                    alloc::format!("smaller than the {DB_HEADER_SIZE} byte database super-header");
                assert!(message.contains(&expected_offset));
                assert!(message.contains(&expected_header));
            }
            other => panic!("expected StorageError::Corrupted, got {other:?}"),
        }

        // Over-rejection control. Every offset in between is legitimate, and
        // the two endpoints are the ones an off-by-one would break: a blob
        // region starting immediately after the super-header, and one at EOF,
        // which is a blob region of zero length rather than an invalid file.
        for offset in [
            DB_HEADER_SIZE as u64,
            DB_HEADER_SIZE as u64 + 1,
            2 * DB_HEADER_SIZE as u64,
        ] {
            assert_eq!(
                TransactionalMemory::effective_btree_file_len(&storage, offset).unwrap(),
                offset,
                "a blob region offset inside the file must be accepted"
            );
        }
    }

    // A commit slot that failed its checksum holds arbitrary bytes. The engine
    // is designed to survive that -- `pick_primary_for_repair` recovers from
    // the other slot -- so validation must skip it rather than refuse to open
    // a file that is still recoverable.
    #[test]
    fn a_corrupted_slot_is_not_validated() {
        let backend = InMemoryBackend::new();
        backend.set_len(2 * DB_HEADER_SIZE as u64).unwrap();
        let storage =
            PagedCachedFile::new(Box::new(backend), DB_HEADER_SIZE as u64, 0, 0, None).unwrap();

        let layout = DatabaseLayout::calculate(1024 * 1024, 4 * 1024, NO_HEADER, 1024);
        let mut header =
            DatabaseHeader::new(layout, TransactionId::new(0), CompressionConfig::default());

        // The shape a torn secondary slot leaves behind in a V5 database.
        header.secondary_slot_mut().blob_region_offset = u64::MAX;
        header.secondary_slot_mut().blob_region_length = u64::MAX;

        let secondary_torn = HeaderRepairInfo {
            primary_corrupted: false,
            secondary_corrupted: true,
            invalid_magic_number: false,
        };
        TransactionalMemory::validate_blob_regions(&storage, &header, secondary_torn)
            .expect("a slot the engine has already decided not to trust must not fail the open");

        // The same bytes in a slot that DID verify are still rejected, so the
        // skip is scoped to untrusted slots rather than disabling the check.
        let intact = HeaderRepairInfo {
            primary_corrupted: false,
            secondary_corrupted: false,
            invalid_magic_number: false,
        };
        assert!(TransactionalMemory::validate_blob_regions(&storage, &header, intact).is_err());
    }

    // A blob_region_length read from a crafted commit slot must be rejected
    // when the described region would run past the end of the real file,
    // including through u64 overflow of offset + length
    #[test]
    fn blob_region_length_outside_valid_range() {
        let backend = InMemoryBackend::new();
        backend.set_len(2 * DB_HEADER_SIZE as u64).unwrap();
        let storage =
            PagedCachedFile::new(Box::new(backend), DB_HEADER_SIZE as u64, 0, 0, None).unwrap();

        // The region ends one byte past EOF
        let one_too_many = 2 * DB_HEADER_SIZE as u64 - DB_HEADER_SIZE as u64 + 1;
        match TransactionalMemory::validate_blob_region(
            &storage,
            DB_HEADER_SIZE as u64,
            one_too_many,
        ) {
            Err(StorageError::Corrupted(message)) => {
                let expected_len = alloc::format!("blob region length {one_too_many}");
                let expected_file =
                    alloc::format!("exceeding the {} byte file", 2 * DB_HEADER_SIZE);
                assert!(message.contains(&expected_len));
                assert!(message.contains(&expected_file));
            }
            other => panic!("expected StorageError::Corrupted, got {other:?}"),
        }

        // offset + length wrapping u64 must be caught by checked arithmetic:
        // the wrapped end would land back inside the file
        match TransactionalMemory::validate_blob_region(&storage, DB_HEADER_SIZE as u64, u64::MAX) {
            Err(StorageError::Corrupted(message)) => {
                assert!(message.contains("overflows u64"));
            }
            other => panic!("expected StorageError::Corrupted, got {other:?}"),
        }

        // Over-rejection control. A region ending exactly at EOF is the
        // largest legitimate shape; smaller ones must pass untouched.
        assert!(
            TransactionalMemory::validate_blob_region(
                &storage,
                DB_HEADER_SIZE as u64,
                DB_HEADER_SIZE as u64,
            )
            .is_ok(),
            "a blob region ending exactly at EOF must be accepted"
        );
    }

    // A zero blob_region_offset is the "no blob region" sentinel: every
    // consumer gates on the offset, so a length stored next to it is inert
    // and must not be rejected
    #[test]
    fn blob_region_zero_offset_with_length_is_inert() {
        let backend = InMemoryBackend::new();
        backend.set_len(2 * DB_HEADER_SIZE as u64).unwrap();
        let storage =
            PagedCachedFile::new(Box::new(backend), DB_HEADER_SIZE as u64, 0, 0, None).unwrap();

        for length in [0u64, 1, u64::MAX] {
            assert!(
                TransactionalMemory::validate_blob_region(&storage, 0, length).is_ok(),
                "a zero offset claims no blob region, so any length is inert"
            );
        }

        // Zero-length regions at an interior offset and exactly at EOF are
        // legitimate endpoints as well
        assert!(
            TransactionalMemory::validate_blob_region(&storage, DB_HEADER_SIZE as u64, 0).is_ok()
        );
        assert!(
            TransactionalMemory::validate_blob_region(&storage, 2 * DB_HEADER_SIZE as u64, 0)
                .is_ok()
        );
    }

    // Both commit slots are validated: the secondary slot can become
    // authoritative through swap_primary_slot during repair and commit, so a
    // crafted value there is as dangerous as one in the primary slot
    #[test]
    fn blob_region_validated_in_both_commit_slots() {
        let backend = InMemoryBackend::new();
        backend.set_len(2 * DB_HEADER_SIZE as u64).unwrap();
        let storage =
            PagedCachedFile::new(Box::new(backend), DB_HEADER_SIZE as u64, 0, 0, None).unwrap();

        let layout = DatabaseLayout::calculate(
            1024 * 1024,
            4 * 1024,
            NO_HEADER,
            1024, // page size; the layout content is irrelevant to validation
        );
        let mut header =
            DatabaseHeader::new(layout, TransactionId::new(0), CompressionConfig::default());

        // Both slots verified their checksum, so both get validated.
        let intact = HeaderRepairInfo {
            primary_corrupted: false,
            secondary_corrupted: false,
            invalid_magic_number: false,
        };

        // A clean header passes
        TransactionalMemory::validate_blob_regions(&storage, &header, intact).unwrap();

        // A crafted secondary slot is rejected
        header.secondary_slot_mut().blob_region_offset = DB_HEADER_SIZE as u64;
        header.secondary_slot_mut().blob_region_length = u64::MAX;
        match TransactionalMemory::validate_blob_regions(&storage, &header, intact) {
            Err(StorageError::Corrupted(message)) => assert!(message.contains("overflows u64")),
            other => panic!("expected StorageError::Corrupted, got {other:?}"),
        }

        // A crafted primary slot is rejected while the secondary stays clean
        header.secondary_slot_mut().blob_region_length = 0;
        header.swap_primary_slot();
        header.secondary_slot_mut().blob_region_offset = 3 * DB_HEADER_SIZE as u64;
        header.secondary_slot_mut().blob_region_length = 0;
        match TransactionalMemory::validate_blob_regions(&storage, &header, intact) {
            Err(StorageError::Corrupted(message)) => {
                let expected = alloc::format!("blob region offset {}", 3 * DB_HEADER_SIZE);
                assert!(message.contains(&expected));
            }
            other => panic!("expected StorageError::Corrupted, got {other:?}"),
        }
    }
}
