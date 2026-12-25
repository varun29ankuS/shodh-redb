#[cfg(feature = "std")]
use crate::Durability;
use crate::blob_store::{BlobCompactionPolicy, BlobCompactionReport, BlobDedupConfig, BlobStats};
use crate::cdc::CdcConfig;
use crate::compaction::{CompactionHandle, CompactionState};
use crate::compat::{Arc, Mutex};
use crate::error::{BackendError, TransactionError};
#[cfg(feature = "std")]
use crate::group_commit::{GroupCommitError, GroupCommitter, WriteBatch};
#[cfg(feature = "std")]
use crate::loss_window::Background;
use crate::loss_window::{LossWindow, LossWindowClock, LossWindowStatus, Writer};
#[cfg(feature = "std")]
use crate::multimap_table::salvage_multimap_values;
#[cfg(feature = "metrics")]
use crate::observer::DbMetrics;
use crate::observer::{DatabaseObserver, ObserverRef, default_observer};
use crate::sealed::Sealed;
use crate::transaction_tracker::{TransactionId, TransactionTracker};
#[cfg(feature = "std")]
use crate::transactions::is_index_table;
use crate::transactions::{
    ALLOCATOR_STATE_TABLE_NAME, AllocatorStateKey, AllocatorStateTree, DATA_ALLOCATED_TABLE,
    DATA_FREED_TABLE, PageList, SYSTEM_FREED_TABLE, SystemTableDefinition,
    TransactionIdWithPagination,
};
#[cfg(feature = "std")]
use crate::tree_store::ReadOnlyBackend;
use crate::tree_store::{
    Btree, BtreeHeader, CompressionConfig, InternalTableDefinition, PAGE_SIZE, PageHint,
    PageNumber, ReclaimSpace, ShrinkPolicy, TableTree, TableTreeContents, TableType,
    TransactionalMemory,
};
#[cfg(feature = "std")]
use crate::tree_store::{decompress_value, salvage_tree_leaves};
use crate::types::{Key, Value};
use crate::{
    CommitError, CompactionError, DatabaseError, Error, ReadOnlyTable, SavepointError,
    StorageError, TableError,
};
use crate::{ReadTransaction, Result, WriteTransaction};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{Debug, Display, Formatter};
use core::marker::PhantomData;
use core::time::Duration;

#[cfg(feature = "std")]
use std::fs::{File, OpenOptions};
#[cfg(feature = "std")]
use std::path::Path;
#[cfg(feature = "std")]
use std::time::Instant;

#[cfg(feature = "std")]
use crate::tree_store::file_backend::FileBackend;
#[cfg(feature = "logging")]
use log::{debug, info, warn};

#[allow(clippy::len_without_is_empty)]
/// Implements persistent storage for a database.
pub trait StorageBackend: 'static + Debug + Send + Sync {
    /// Gets the current length of the storage.
    fn len(&self) -> core::result::Result<u64, BackendError>;

    /// Reads the specified array of bytes from the storage.
    ///
    /// If `out.len()` + `offset` exceeds the length of the storage an appropriate `Error` must be returned.
    fn read(&self, offset: u64, out: &mut [u8]) -> core::result::Result<(), BackendError>;

    /// Sets the length of the storage.
    ///
    /// New positions in the storage must be initialized to zero.
    fn set_len(&self, len: u64) -> core::result::Result<(), BackendError>;

    /// Syncs all buffered data with the persistent storage.
    fn sync_data(&self) -> core::result::Result<(), BackendError>;

    /// Writes the specified array to the storage.
    fn write(&self, offset: u64, data: &[u8]) -> core::result::Result<(), BackendError>;

    /// The largest length that the storage can have, if there is a limit that
    /// is known in advance, as on a flash chip or a partition.
    ///
    /// Every byte below it must be writable. The database never makes the
    /// storage longer, except for one that already is. Inserting fails with
    /// [`StorageError::OutOfSpace`] a little before the limit is reached, so
    /// that there is always room left to delete something.
    ///
    /// The limit may become lower over time, for example when blocks wear out.
    fn capacity(&self) -> Option<u64> {
        None
    }

    /// Release any resources held by the backend
    ///
    /// Note: redb will not access the backend after calling this method and will call it exactly
    /// once when the [`Database`] is dropped
    fn close(&self) -> core::result::Result<(), BackendError> {
        Ok(())
    }
}

pub trait TableHandle: Sealed {
    // Returns the name of the table
    fn name(&self) -> &str;
}

#[derive(Clone)]
pub struct UntypedTableHandle {
    name: String,
}

impl UntypedTableHandle {
    pub(crate) fn new(name: String) -> Self {
        Self { name }
    }
}

impl TableHandle for UntypedTableHandle {
    fn name(&self) -> &str {
        &self.name
    }
}

impl Sealed for UntypedTableHandle {}

pub trait MultimapTableHandle: Sealed {
    // Returns the name of the multimap table
    fn name(&self) -> &str;
}

#[derive(Clone)]
pub struct UntypedMultimapTableHandle {
    name: String,
}

impl UntypedMultimapTableHandle {
    pub(crate) fn new(name: String) -> Self {
        Self { name }
    }
}

impl MultimapTableHandle for UntypedMultimapTableHandle {
    fn name(&self) -> &str {
        &self.name
    }
}

impl Sealed for UntypedMultimapTableHandle {}

// What converting the blobs of version 0.4 may need besides their own size.
const LEGACY_BLOB_MARGIN: u64 = 1024 * 1024;

/// Lower clamp for the cache budget detected on `std` targets.
const STD_MIN_CACHE_SIZE: usize = 16 * 1024 * 1024; // 16 MiB

/// Upper clamp for the cache budget detected on `std` targets, and the
/// fallback when physical memory cannot be measured.
const STD_MAX_CACHE_SIZE: usize = 1024 * 1024 * 1024; // 1 GiB

/// Default cache budget on `no_std` targets, where physical memory cannot be
/// detected.
///
/// The budget is a ceiling enforced by eviction, not a reservation: the cache
/// grows lazily and only evicts once usage exceeds the budget. A budget larger
/// than physical RAM therefore does not merely waste memory, it means eviction
/// never runs at all and the read cache grows until allocation fails.
///
/// `no_std` here means embedded -- `Cargo.toml` pays for CAS-free atomics
/// specifically to support thumbv6m / Cortex-M0+, naming the RP2040 and its
/// 264 KiB of SRAM -- so this default has to be a number a small device can
/// actually reach. It previously sat at the 1 GiB `std` ceiling, which is about
/// four thousand times an RP2040's entire address space and so switched
/// eviction off on every microcontroller.
///
/// 1 MiB splits 90/10 into 900 KiB of read cache (225 pages at the 4 KiB
/// default page size) and 100 KiB of write cache. Targets that want more, or
/// less, should say so with [`Builder::set_cache_size`].
const NO_STD_DEFAULT_CACHE_SIZE: usize = 1024 * 1024; // 1 MiB

/// The `no_std` default must be conservative, not merely clamped into the same
/// range a `std` host would accept. Checked at compile time rather than in a
/// test: comparing two constants at runtime is a tautology the optimizer
/// removes, and this way the invariant is enforced on every target the crate
/// builds for, including the bare-metal ones that run no tests at all.
const _: () = assert!(NO_STD_DEFAULT_CACHE_SIZE < STD_MIN_CACHE_SIZE);

/// Default region size for newly created databases. `None` selects the format's
/// maximum of 4 GiB.
///
/// The allocator's bitmaps are sized by region capacity, so a 4 GiB region
/// costs about 260 KiB of heap, 128 KiB of it contiguous, before a single row
/// is stored. That is negligible on a host and more than most microcontrollers
/// can supply. 16 MiB brings it down to about 1 KiB per region, while still
/// covering the whole of a typical external flash chip with one region.
#[cfg(feature = "std")]
const DEFAULT_REGION_SIZE: Option<u64> = None;
#[cfg(not(feature = "std"))]
const DEFAULT_REGION_SIZE: Option<u64> = Some(16 * 1024 * 1024);

/// `detect_system_cache_size` passes these to `clamp`, which panics if the
/// bounds are inverted. Ordering them is not obviously worth a runtime check,
/// but it costs nothing here.
const _: () = assert!(STD_MIN_CACHE_SIZE <= STD_MAX_CACHE_SIZE);

/// Const-compatible byte-level prefix check for use in `const fn` table name validation.
const fn const_starts_with(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.len() > haystack.len() {
        return false;
    }
    let mut i = 0;
    while i < needle.len() {
        if haystack[i] != needle[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Defines the name and types of a table
///
/// A [`TableDefinition`] should be opened for use by calling [`ReadTransaction::open_table`] or [`WriteTransaction::open_table`]
///
/// Note that the lifetime of the `K` and `V` type parameters does not impact the lifetimes of the data
/// that is stored or retreived from the table
pub struct TableDefinition<'a, K: Key + 'static, V: Value + 'static> {
    name: &'a str,
    _key_type: PhantomData<K>,
    _value_type: PhantomData<V>,
}

impl<'a, K: Key + 'static, V: Value + 'static> TableDefinition<'a, K, V> {
    /// Construct a new table with given `name`
    ///
    /// ## Invariant
    ///
    /// `name` must not be empty and must not use the reserved prefixes `__ivfpq:` and `__graph:`.
    pub const fn new(name: &'a str) -> Self {
        assert!(!name.is_empty());
        assert!(
            !const_starts_with(name.as_bytes(), b"__ivfpq:"),
            "table names starting with \"__ivfpq:\" are reserved for internal use"
        );
        assert!(
            !const_starts_with(name.as_bytes(), b"__graph:"),
            "table names starting with \"__graph:\" are reserved for internal use"
        );
        Self {
            name,
            _key_type: PhantomData,
            _value_type: PhantomData,
        }
    }

    /// Internal constructor that permits reserved prefixes.
    /// Only for use by IVF-PQ and other internal subsystems.
    pub(crate) const fn new_internal(name: &'a str) -> Self {
        assert!(!name.is_empty());
        Self {
            name,
            _key_type: PhantomData,
            _value_type: PhantomData,
        }
    }
}

impl<K: Key + 'static, V: Value + 'static> TableHandle for TableDefinition<'_, K, V> {
    fn name(&self) -> &str {
        self.name
    }
}

impl<K: Key, V: Value> Sealed for TableDefinition<'_, K, V> {}

impl<K: Key + 'static, V: Value + 'static> Clone for TableDefinition<'_, K, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K: Key + 'static, V: Value + 'static> Copy for TableDefinition<'_, K, V> {}

impl<K: Key + 'static, V: Value + 'static> Display for TableDefinition<'_, K, V> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{}<{}, {}>",
            self.name,
            K::type_name().name(),
            V::type_name().name()
        )
    }
}

/// Defines the name and types of a multimap table
///
/// A [`MultimapTableDefinition`] should be opened for use by calling [`ReadTransaction::open_multimap_table`] or [`WriteTransaction::open_multimap_table`]
///
/// [Multimap tables](https://en.wikipedia.org/wiki/Multimap) may have multiple values associated with each key
///
/// Note that the lifetime of the `K` and `V` type parameters does not impact the lifetimes of the data
/// that is stored or retreived from the table
pub struct MultimapTableDefinition<'a, K: Key + 'static, V: Key + 'static> {
    name: &'a str,
    _key_type: PhantomData<K>,
    _value_type: PhantomData<V>,
}

impl<'a, K: Key + 'static, V: Key + 'static> MultimapTableDefinition<'a, K, V> {
    pub const fn new(name: &'a str) -> Self {
        assert!(!name.is_empty());
        assert!(
            !const_starts_with(name.as_bytes(), b"__ivfpq:"),
            "table names starting with \"__ivfpq:\" are reserved for internal use"
        );
        assert!(
            !const_starts_with(name.as_bytes(), b"__graph:"),
            "table names starting with \"__graph:\" are reserved for internal use"
        );
        Self {
            name,
            _key_type: PhantomData,
            _value_type: PhantomData,
        }
    }
}

impl<K: Key + 'static, V: Key + 'static> MultimapTableHandle for MultimapTableDefinition<'_, K, V> {
    fn name(&self) -> &str {
        self.name
    }
}

impl<K: Key, V: Key> Sealed for MultimapTableDefinition<'_, K, V> {}

impl<K: Key + 'static, V: Key + 'static> Clone for MultimapTableDefinition<'_, K, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K: Key + 'static, V: Key + 'static> Copy for MultimapTableDefinition<'_, K, V> {}

impl<K: Key + 'static, V: Key + 'static> Display for MultimapTableDefinition<'_, K, V> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{}<{}, {}>",
            self.name,
            K::type_name().name(),
            V::type_name().name()
        )
    }
}

/// Controls the depth of integrity verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyLevel {
    /// Header and commit slot checksums only (fast: reads header once)
    Header,
    /// Header + per-page XXH3-128 checksums (medium: walks all B-tree pages)
    Pages,
    /// Full: checksums + B-tree structural integrity -- key ordering, valid child
    /// pointers, consistent tree depth (slow: walks and decodes entire tree)
    Full,
}

/// Details about a single corrupt page found during verification.
#[derive(Debug, Clone)]
pub struct CorruptPageInfo {
    /// Page number within the database file
    pub page_number: u64,
    /// Which table the page belongs to, if determinable
    pub table_name: Option<String>,
    /// Human-readable description of the corruption
    pub description: String,
}

/// Results of a database integrity verification.
#[cfg(feature = "std")]
#[derive(Debug, Clone)]
pub struct VerifyReport {
    /// Overall pass/fail
    pub valid: bool,
    /// Whether header magic number and slot checksums are valid
    pub header_valid: bool,
    /// Number of B-tree pages checked (0 for Header level)
    pub pages_checked: u64,
    /// Number of pages with checksum mismatches
    pub pages_corrupt: u64,
    /// Whether B-tree structural invariants hold (only checked at Full level)
    pub structural_valid: Option<bool>,
    /// Detailed corruption info for each corrupt page
    pub corrupt_details: Vec<CorruptPageInfo>,
    /// Time taken
    pub duration: Duration,
}

/// Results of a best-effort database recovery (salvage) operation.
#[cfg(feature = "std")]
#[derive(Debug, Clone)]
pub struct SalvageReport {
    /// Number of tables discovered in the corrupted database
    pub tables_found: u64,
    /// Number of tables from which at least one row was recovered
    pub tables_recovered: u64,
    /// Total number of key/value rows successfully inserted into the output database
    pub rows_recovered: u64,
    /// Rows extracted from corrupted tree but failed to insert (e.g. `ValueTooLarge`)
    pub rows_insert_failed: u64,
    /// Estimated number of rows lost due to corruption
    pub rows_lost: u64,
    /// Detailed corruption info for each corrupt page encountered
    pub corrupt_details: Vec<CorruptPageInfo>,
    /// Time taken
    pub duration: Duration,
}

/// Information regarding the usage of the in-memory cache
///
/// Note: hit/miss/eviction metrics are only collected when the "`cache_metrics`" feature is enabled.
/// `used_bytes` and `budget_bytes` are always available.
#[derive(Debug, Clone, Copy)]
pub struct CacheStats {
    pub(crate) evictions: u64,
    pub(crate) read_hits: u64,
    pub(crate) read_misses: u64,
    pub(crate) write_hits: u64,
    pub(crate) write_misses: u64,
    pub(crate) used_bytes: usize,
    pub(crate) budget_bytes: Option<usize>,
}

impl CacheStats {
    /// Number of times that data has been evicted, due to the cache being full
    ///
    /// To increase the cache size use [`Builder::set_cache_size`]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Number of times that unmodified data has been read from the cache
    pub fn read_hits(&self) -> u64 {
        self.read_hits
    }

    /// Number of times that unmodified data was not in the cache and was read from storage
    pub fn read_misses(&self) -> u64 {
        self.read_misses
    }

    /// Number of times that data modified in a transaction has been read from the cache
    pub fn write_hits(&self) -> u64 {
        self.write_hits
    }

    /// Number of times that data modified in a transaction was not in the cache and was read from storage
    pub fn write_misses(&self) -> u64 {
        self.write_misses
    }

    /// Number of bytes in the cache
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// The configured memory budget, if any.
    ///
    /// Returns `None` when no budget is set (default), meaning the cache sizes
    /// are controlled only by [`Builder::set_cache_size`].
    pub fn budget_bytes(&self) -> Option<usize> {
        self.budget_bytes
    }
}

pub(crate) enum TransactionGuard {
    Active {
        transaction_tracker: Arc<TransactionTracker>,
        transaction_id: Option<TransactionId>,
        write_transaction: bool,
    },
    /// No-op guard for verification and repair page traversal.
    Verification,
}

impl TransactionGuard {
    pub(crate) fn new_read(
        transaction_id: TransactionId,
        tracker: Arc<TransactionTracker>,
    ) -> Self {
        Self::Active {
            transaction_tracker: tracker,
            transaction_id: Some(transaction_id),
            write_transaction: false,
        }
    }

    pub(crate) fn new_write(
        transaction_id: TransactionId,
        tracker: Arc<TransactionTracker>,
    ) -> Self {
        Self::Active {
            transaction_tracker: tracker,
            transaction_id: Some(transaction_id),
            write_transaction: true,
        }
    }

    pub(crate) fn id(&self) -> Result<TransactionId, StorageError> {
        match self {
            Self::Active { transaction_id, .. } => transaction_id.ok_or_else(|| {
                StorageError::Internal(String::from("TransactionGuard::id() called after leak()"))
            }),
            Self::Verification => Err(StorageError::Internal(String::from(
                "TransactionGuard::id() called on Verification guard",
            ))),
        }
    }

    pub(crate) fn leak(&mut self) -> Result<TransactionId, StorageError> {
        match self {
            Self::Active { transaction_id, .. } => transaction_id.take().ok_or_else(|| {
                StorageError::Internal(String::from(
                    "TransactionGuard::leak() called after prior leak()",
                ))
            }),
            Self::Verification => Err(StorageError::Internal(String::from(
                "TransactionGuard::leak() called on Verification guard",
            ))),
        }
    }
}

impl Drop for TransactionGuard {
    fn drop(&mut self) {
        if let Self::Active {
            transaction_tracker,
            transaction_id: Some(transaction_id),
            write_transaction,
        } = self
        {
            if *write_transaction {
                let _ = transaction_tracker.end_write_transaction(*transaction_id);
            } else {
                let _ = transaction_tracker.deallocate_read_transaction(*transaction_id);
            }
        }
    }
}

pub trait ReadableDatabase {
    /// Begins a read transaction
    ///
    /// Captures a snapshot of the database, so that only data committed before calling this method
    /// is visible in the transaction
    ///
    /// Returns a [`ReadTransaction`] which may be used to read from the database. Read transactions
    /// may exist concurrently with writes
    fn begin_read(&self) -> Result<ReadTransaction, TransactionError>;

    /// Information regarding the usage of the in-memory cache
    ///
    /// Note: these metrics are only collected when the "`cache_metrics`" feature is enabled
    fn cache_stats(&self) -> CacheStats;
}

/// A redb database opened in read-only mode
///
/// Use [`Self::begin_read`] to get a [`ReadTransaction`] object that can be used to read from the database
///
/// Multiple processes may open a [`ReadOnlyDatabase`], but it may not be opened concurrently
/// with a [`Database`].
///
/// # Examples
///
/// Basic usage:
///
/// ```rust
/// use shodh_redb::*;
/// # use tempfile::NamedTempFile;
/// const TABLE: TableDefinition<u64, u64> = TableDefinition::new("my_data");
///
/// # fn main() -> Result<(), Error> {
/// # #[cfg(not(target_os = "wasi"))]
/// # let tmpfile = NamedTempFile::new().unwrap();
/// # #[cfg(target_os = "wasi")]
/// # let tmpfile = NamedTempFile::new_in("/tmp").unwrap();
/// # let filename = tmpfile.path();
/// let db = Database::create(filename)?;
/// let txn = db.begin_write()?;
/// {
///     let mut table = txn.open_table(TABLE)?;
///     table.insert(&0, &0)?;
/// }
/// txn.commit()?;
/// drop(db);
///
/// let db = ReadOnlyDatabase::open(filename)?;
/// let txn = db.begin_read()?;
/// {
///     let mut table = txn.open_table(TABLE)?;
///     println!("{}", table.get(&0)?.unwrap().value());
/// }
/// # Ok(())
/// # }
/// ```
pub struct ReadOnlyDatabase {
    mem: Arc<TransactionalMemory>,
    transaction_tracker: Arc<TransactionTracker>,
}

impl ReadableDatabase for ReadOnlyDatabase {
    fn begin_read(&self) -> Result<ReadTransaction, TransactionError> {
        let id = self
            .transaction_tracker
            .register_read_transaction(&self.mem)?;
        #[cfg(feature = "logging")]
        debug!("Beginning read transaction id={id:?}");

        let guard = TransactionGuard::new_read(id, self.transaction_tracker.clone());

        ReadTransaction::new(
            self.mem.clone(),
            guard,
            default_observer(),
            #[cfg(feature = "metrics")]
            Arc::new(DbMetrics::new()),
        )
    }

    fn cache_stats(&self) -> CacheStats {
        self.mem.cache_stats()
    }
}

impl ReadOnlyDatabase {
    /// Opens an existing redb database.
    #[cfg(feature = "std")]
    pub fn open(path: impl AsRef<Path>) -> Result<ReadOnlyDatabase, DatabaseError> {
        Builder::new().open_read_only(path)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "std")]
    fn new(
        file: Box<dyn StorageBackend>,
        page_size: usize,
        region_size: Option<u64>,
        read_cache_size_bytes: usize,
        compression: CompressionConfig,
        memory_budget: Option<usize>,
        read_verification: ReadVerification,
        read_verification_callback: Option<Arc<ReadVerificationCallback>>,
    ) -> Result<Self, DatabaseError> {
        #[cfg(feature = "logging")]
        let file_path = format!("{:?}", &file);
        #[cfg(feature = "logging")]
        info!("Opening database in read-only {:?}", &file_path);
        let mem = TransactionalMemory::new(
            Box::new(ReadOnlyBackend::new(file)),
            false,
            page_size,
            region_size,
            read_cache_size_bytes,
            0,
            true,
            compression,
            memory_budget,
            read_verification,
            read_verification_callback,
        )?;
        let mem = Arc::new(mem);
        // If the last transaction used 2-phase commit and updated the allocator state table, then
        // we can just load the allocator state from there. Otherwise, we need a full repair
        // `load_allocator_state` reports `RecoveryRequired` when the saved
        // state is unusable -- stale, or with free lists that would hand the
        // same page out twice. That is a rebuild request, not a broken file,
        // but a read-only open has no way to rebuild.
        if !Database::try_load_allocator_state(&mem)? {
            #[cfg(feature = "logging")]
            warn!(
                "Database {:?} not shutdown cleanly. Repair required",
                &file_path
            );
            return Err(DatabaseError::RepairAborted);
        }

        // Verify B-tree checksums to catch corruption that the header check alone misses
        if !Database::verify_primary_checksums(mem.clone())? {
            return Err(DatabaseError::Storage(StorageError::Corrupted(
                "B-tree checksum verification failed".to_string(),
            )));
        }

        let next_transaction_id = mem.get_last_committed_transaction_id()?.next()?;
        let db = Self {
            mem,
            transaction_tracker: Arc::new(TransactionTracker::new(next_transaction_id)),
        };

        Ok(db)
    }
}

/// Opened redb database file
///
/// Use [`Self::begin_read`] to get a [`ReadTransaction`] object that can be used to read from the database
/// Use [`Self::begin_write`] to get a [`WriteTransaction`] object that can be used to read or write to the database
///
/// Multiple reads may be performed concurrently, with each other, and with writes. Only a single write
/// may be in progress at a time.
///
/// # Examples
///
/// Basic usage:
///
/// ```rust
/// use shodh_redb::*;
/// # use tempfile::NamedTempFile;
/// const TABLE: TableDefinition<u64, u64> = TableDefinition::new("my_data");
///
/// # fn main() -> Result<(), Error> {
/// # #[cfg(not(target_os = "wasi"))]
/// # let tmpfile = NamedTempFile::new().unwrap();
/// # #[cfg(target_os = "wasi")]
/// # let tmpfile = NamedTempFile::new_in("/tmp").unwrap();
/// # let filename = tmpfile.path();
/// let db = Database::create(filename)?;
/// let write_txn = db.begin_write()?;
/// {
///     let mut table = write_txn.open_table(TABLE)?;
///     table.insert(&0, &0)?;
/// }
/// write_txn.commit()?;
/// # Ok(())
/// # }
/// ```
/// Metadata about a retained transaction snapshot, returned by
/// [`Database::transaction_history()`].
#[derive(Debug, Clone)]
pub struct TransactionInfo {
    /// The unique transaction ID.
    pub transaction_id: u64,
    /// Wall-clock timestamp in milliseconds since UNIX epoch.
    /// Always `0` under `no_std`.
    pub timestamp_ms: u64,
}

pub struct Database {
    pub(crate) mem: Arc<TransactionalMemory>,
    pub(crate) transaction_tracker: Arc<TransactionTracker>,
    pub(crate) compaction: Mutex<CompactionState>,
    blob_dedup_config: BlobDedupConfig,
    cdc_config: CdcConfig,
    history_retention: u64,
    blob_compaction_policy: BlobCompactionPolicy,
    pub(crate) observer: ObserverRef,
    #[cfg(feature = "metrics")]
    pub(crate) db_metrics: Arc<DbMetrics>,
    #[cfg(feature = "std")]
    group_committer: GroupCommitter,
    loss_window: Option<Arc<LossWindow>>,
    #[cfg(feature = "std")]
    background: Option<Background>,
}

impl ReadableDatabase for Database {
    fn begin_read(&self) -> Result<ReadTransaction, TransactionError> {
        let guard = self.allocate_read_transaction()?;
        let txn_id = guard.id().ok();
        #[cfg(feature = "logging")]
        debug!("Beginning read transaction id={txn_id:?}");
        let txn = ReadTransaction::new(
            self.get_memory(),
            guard,
            Arc::clone(&self.observer),
            #[cfg(feature = "metrics")]
            Arc::clone(&self.db_metrics),
        )?;
        if let Some(id) = txn_id {
            self.observer.on_read_begin(id.raw_id());
            #[cfg(feature = "metrics")]
            self.db_metrics
                .read_txn_opened
                .fetch_add(1, portable_atomic::Ordering::Relaxed);
        }
        Ok(txn)
    }

    fn cache_stats(&self) -> CacheStats {
        self.mem.cache_stats()
    }
}

impl Database {
    /// Opens the specified file as a redb database.
    /// * if the file does not exist, or is an empty file, a new database will be initialized in it
    /// * if the file is a valid redb database, it will be opened
    /// * otherwise this function will return an error
    #[cfg(feature = "std")]
    pub fn create(path: impl AsRef<Path>) -> Result<Database, DatabaseError> {
        Self::builder().create(path)
    }

    /// Opens an existing redb database.
    #[cfg(feature = "std")]
    pub fn open(path: impl AsRef<Path>) -> Result<Database, DatabaseError> {
        Self::builder().open(path)
    }

    pub(crate) fn get_memory(&self) -> Arc<TransactionalMemory> {
        self.mem.clone()
    }

    #[cfg(feature = "std")]
    pub(crate) fn get_transaction_tracker(&self) -> &Arc<TransactionTracker> {
        &self.transaction_tracker
    }

    #[cfg(feature = "std")]
    pub(crate) fn verify_primary_checksums(mem: Arc<TransactionalMemory>) -> Result<bool> {
        Self::verify_primary_checksums_except(mem, None)
    }

    /// Like `verify_primary_checksums`, but the entries of the system table
    /// `rebuildable` may be damaged.
    fn verify_primary_checksums_except(
        mem: Arc<TransactionalMemory>,
        rebuildable: Option<&str>,
    ) -> Result<bool> {
        let data_root = mem.get_data_root();
        let system_root = mem.get_system_root();
        Self::verify_checksums(mem, data_root, system_root, rebuildable)
    }

    fn verify_checksums(
        mem: Arc<TransactionalMemory>,
        data_root: Option<BtreeHeader>,
        system_root: Option<BtreeHeader>,
        rebuildable: Option<&str>,
    ) -> Result<bool> {
        let table_tree = TableTree::new(
            data_root,
            PageHint::None,
            Arc::new(TransactionGuard::Verification),
            mem.clone(),
            TableTreeContents::User,
        )?;
        if !table_tree.verify_checksums(None)? {
            return Ok(false);
        }
        let system_table_tree = TableTree::new(
            system_root,
            PageHint::None,
            Arc::new(TransactionGuard::Verification),
            mem.clone(),
            TableTreeContents::System,
        )?;
        if !system_table_tree.verify_checksums(rebuildable)? {
            return Ok(false);
        }

        Ok(true)
    }

    /// Like `verify_primary_checksums` but collects per-page corruption details.
    ///
    /// Accepts a `guard` to ensure page ref-counting is active during traversal,
    /// preventing `try_free_if_unpersisted` from freeing pages under verification.
    #[cfg(feature = "std")]
    pub(crate) fn verify_primary_checksums_detailed(
        mem: Arc<TransactionalMemory>,
        data_root: Option<BtreeHeader>,
        system_root: Option<BtreeHeader>,
        guard: Arc<TransactionGuard>,
    ) -> Result<(u64, Vec<CorruptPageInfo>)> {
        let mut total_pages = 0u64;
        let mut all_corruptions = Vec::new();

        let table_tree = TableTree::new(
            data_root,
            PageHint::None,
            guard.clone(),
            mem.clone(),
            TableTreeContents::User,
        )?;
        let (pages, corruptions) = table_tree.verify_checksums_detailed()?;
        total_pages += pages;
        all_corruptions.extend(corruptions);

        let system_table_tree = TableTree::new(
            system_root,
            PageHint::None,
            guard,
            mem.clone(),
            TableTreeContents::System,
        )?;
        let (pages, corruptions) = system_table_tree.verify_checksums_detailed()?;
        total_pages += pages;
        all_corruptions.extend(corruptions);

        Ok((total_pages, all_corruptions))
    }

    /// Like `verify_primary_checksums` but verifies B-tree structural invariants.
    /// Uses `TransactionGuard::Verification` -- only safe when called from
    /// `check_integrity` which has exclusive `&mut self` access.
    #[cfg(feature = "std")]
    pub(crate) fn verify_primary_structure(
        mem: Arc<TransactionalMemory>,
    ) -> Result<Vec<CorruptPageInfo>> {
        Self::verify_structure_with_roots(
            mem.clone(),
            mem.get_data_root(),
            mem.get_system_root(),
            Arc::new(TransactionGuard::Verification),
        )
    }

    /// Verify B-tree structural integrity using pre-captured root pointers.
    ///
    /// This avoids a race where `get_data_root()` / `get_system_root()` could
    /// return a different root than the one protected by the caller's read guard,
    /// leading to false-positive corruption reports when a concurrent writer
    /// commits between root capture and tree traversal.
    ///
    /// Accepts a `guard` so page ref-counting prevents concurrent page reclamation.
    #[cfg(feature = "std")]
    fn verify_structure_with_roots(
        mem: Arc<TransactionalMemory>,
        data_root: Option<BtreeHeader>,
        system_root: Option<BtreeHeader>,
        guard: Arc<TransactionGuard>,
    ) -> Result<Vec<CorruptPageInfo>> {
        let mut all_corruptions = Vec::new();

        let table_tree = TableTree::new(
            data_root,
            PageHint::None,
            guard.clone(),
            mem.clone(),
            TableTreeContents::User,
        )?;
        all_corruptions.extend(table_tree.verify_structure_detailed()?);

        let system_table_tree = TableTree::new(
            system_root,
            PageHint::None,
            guard,
            mem.clone(),
            TableTreeContents::System,
        )?;
        all_corruptions.extend(system_table_tree.verify_structure_detailed()?);

        Ok(all_corruptions)
    }

    /// Verifies the integrity of a backup (or any redb database file) without modifying it.
    ///
    /// This is a standalone function that does not require an open [`Database`].
    /// The file is opened read-only and is never modified, making it safe to run on
    /// backup files, read-only media, or files in use by another process.
    ///
    /// # Verification levels
    /// - [`VerifyLevel::Header`]: Verifies magic number and commit slot checksums (~instant)
    /// - [`VerifyLevel::Pages`]: Header + walks all B-tree pages verifying XXH3-128 checksums
    /// - [`VerifyLevel::Full`]: Pages + verifies B-tree structural invariants (key ordering,
    ///   valid child pointers, consistent tree depth)
    #[cfg(feature = "std")]
    pub fn verify_backup(
        path: impl AsRef<Path>,
        level: VerifyLevel,
    ) -> core::result::Result<VerifyReport, DatabaseError> {
        let start = Instant::now();
        let file = OpenOptions::new().read(true).open(path.as_ref())?;
        let backend: Box<dyn StorageBackend> = Box::new(
            crate::tree_store::file_backend::FileBackend::new_internal(file, true)?,
        );

        let (mem, header_valid) =
            TransactionalMemory::new_for_verify(backend, PAGE_SIZE, None, None)?;

        if level == VerifyLevel::Header {
            return Ok(VerifyReport {
                valid: header_valid,
                header_valid,
                pages_checked: 0,
                pages_corrupt: 0,
                structural_valid: None,
                corrupt_details: Vec::new(),
                duration: start.elapsed(),
            });
        }

        let mem = Arc::new(mem);
        let (pages_checked, mut corrupt_details) = Self::verify_primary_checksums_detailed(
            mem.clone(),
            mem.get_data_root(),
            mem.get_system_root(),
            Arc::new(TransactionGuard::Verification),
        )?;
        let pages_corrupt = corrupt_details.len() as u64;

        let structural_valid = if level == VerifyLevel::Full {
            let structural_corruptions = Self::verify_primary_structure(mem)?;
            if !structural_corruptions.is_empty() {
                corrupt_details.extend(structural_corruptions);
                Some(false)
            } else {
                Some(true)
            }
        } else {
            None
        };

        let valid = header_valid && pages_corrupt == 0 && structural_valid.unwrap_or(true);

        Ok(VerifyReport {
            valid,
            header_valid,
            pages_checked,
            pages_corrupt,
            structural_valid,
            corrupt_details,
            duration: start.elapsed(),
        })
    }

    /// Best-effort recovery of data from a corrupted database file.
    ///
    /// Opens `corrupted_path` read-only, walks every discoverable table's B-tree
    /// (skipping corrupted subtrees), and writes all recoverable key/value pairs
    /// into a fresh database at `output_path`.
    ///
    /// Recovered tables use raw `&[u8]` key/value types. If the original table
    /// used typed keys (e.g. `&str`, `u64`), the caller must re-interpret the raw
    /// bytes after recovery.
    ///
    /// Returns a [`SalvageReport`] summarising what was recovered and what was lost.
    #[cfg(feature = "std")]
    pub fn salvage(
        corrupted_path: impl AsRef<Path>,
        output_path: impl AsRef<Path>,
    ) -> core::result::Result<SalvageReport, DatabaseError> {
        let start = Instant::now();
        let mut corrupt_details: Vec<CorruptPageInfo> = Vec::new();
        let mut tables_recovered = 0u64;
        let mut rows_recovered = 0u64;
        let mut rows_insert_failed = 0u64;
        let mut rows_lost = 0u64;

        // 1. Open corrupted file read-only
        let file = OpenOptions::new()
            .read(true)
            .open(corrupted_path.as_ref())?;
        let backend: Box<dyn crate::StorageBackend> = Box::new(
            crate::tree_store::file_backend::FileBackend::new_internal(file, true)?,
        );

        let (mem, _header_valid) =
            TransactionalMemory::new_for_verify(backend, PAGE_SIZE, None, None)?;
        let mem = Arc::new(mem);

        // 2. Discover tables from the data root (user table tree)
        let data_root = mem.get_data_root();
        let table_entries =
            Self::salvage_discover_tables(mem.clone(), data_root, &mut corrupt_details);
        let tables_found = table_entries.len() as u64;

        // 3. Create output database
        let output_db = Database::builder()
            .set_compression(mem.compression())
            .create(output_path.as_ref())?;

        // 4. For each table, extract k/v pairs and write to output
        for (table_name, definition) in &table_entries {
            // Vector indexes have no multimap tables
            let is_multimap = matches!(definition, InternalTableDefinition::Multimap { .. });
            if table_name.is_empty() || (is_multimap && is_index_table(table_name)) {
                corrupt_details.push(CorruptPageInfo {
                    page_number: 0,
                    table_name: Some(table_name.clone()),
                    description: "no table can have this name".to_string(),
                });
                continue;
            }
            let (table_root, fixed_key_size, fixed_value_size) = match definition {
                InternalTableDefinition::Normal {
                    table_root,
                    fixed_key_size,
                    fixed_value_size,
                    ..
                }
                | InternalTableDefinition::Multimap {
                    table_root,
                    fixed_key_size,
                    fixed_value_size,
                    ..
                } => (*table_root, *fixed_key_size, *fixed_value_size),
            };

            let Some(root) = table_root else {
                continue;
            };

            let compressed = mem.compression().is_enabled();
            // The size of a compressed value depends on its content, and a multimap has
            // collections of values
            let stored_value_size = if compressed || is_multimap {
                None
            } else {
                fixed_value_size
            };

            let mut stored: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            let mut table_corruptions: Vec<CorruptPageInfo> = Vec::new();
            salvage_tree_leaves(
                root,
                &mem,
                fixed_key_size,
                stored_value_size,
                &mut stored,
                &mut table_corruptions,
            );

            let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            for (key, value) in stored {
                let value = if compressed {
                    match decompress_value(&value) {
                        Ok(value) => value.into_owned(),
                        Err(error) => {
                            table_corruptions.push(CorruptPageInfo {
                                page_number: 0,
                                table_name: None,
                                description: format!("a value cannot be decompressed: {error}"),
                            });
                            continue;
                        }
                    }
                } else {
                    value
                };
                if is_multimap {
                    let values = salvage_multimap_values(
                        &mem,
                        &value,
                        fixed_value_size,
                        &mut table_corruptions,
                    );
                    pairs.extend(values.into_iter().map(|value| (key.clone(), value)));
                } else {
                    pairs.push((key, value));
                }
            }

            // Annotate corruption entries with the table name
            for c in &mut table_corruptions {
                c.table_name = Some(table_name.clone());
            }

            if !pairs.is_empty() {
                let write_txn = output_db
                    .begin_write()
                    .map_err(|e| DatabaseError::Storage(e.into_storage_error()))?;
                let open_error = |e: TableError| {
                    DatabaseError::Storage(e.into_storage_error_or_internal("salvage: open_table"))
                };
                // Best-effort: skip rows that fail (e.g. ValueTooLarge from corrupted source)
                let mut failed = 0u64;
                if is_multimap {
                    let definition: MultimapTableDefinition<&[u8], &[u8]> =
                        MultimapTableDefinition::new(table_name);
                    let mut table = write_txn
                        .open_multimap_table(definition)
                        .map_err(open_error)?;
                    for (key, value) in &pairs {
                        failed +=
                            u64::from(table.insert(key.as_slice(), value.as_slice()).is_err());
                    }
                } else {
                    let definition: TableDefinition<&[u8], &[u8]> =
                        TableDefinition::new_internal(table_name);
                    let mut table = write_txn.open_table(definition).map_err(open_error)?;
                    for (key, value) in &pairs {
                        failed +=
                            u64::from(table.insert(key.as_slice(), value.as_slice()).is_err());
                    }
                }
                write_txn
                    .commit()
                    .map_err(|e| DatabaseError::Storage(e.into_storage_error()))?;
                tables_recovered += 1;
                rows_insert_failed += failed;
                rows_recovered += (pairs.len() as u64).saturating_sub(failed);
            }
            // Estimate lost rows from corruption count (each corrupt page likely held some rows)
            rows_lost += table_corruptions.len() as u64;
            corrupt_details.extend(table_corruptions);
        }

        Ok(SalvageReport {
            tables_found,
            tables_recovered,
            rows_recovered,
            rows_insert_failed,
            rows_lost,
            corrupt_details,
            duration: start.elapsed(),
        })
    }

    /// Discover tables from the system root by tolerantly walking the master table tree.
    #[cfg(feature = "std")]
    fn salvage_discover_tables(
        mem: Arc<TransactionalMemory>,
        system_root: Option<BtreeHeader>,
        corruptions: &mut Vec<CorruptPageInfo>,
    ) -> Vec<(String, InternalTableDefinition)> {
        let Some(root) = system_root else {
            return Vec::new();
        };

        // The master table tree stores (&str -> InternalTableDefinition) pairs.
        // Key size: variable (None), Value size: variable (None).
        let mut raw_pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        salvage_tree_leaves(root, &mem, None, None, &mut raw_pairs, corruptions);

        let mut tables = Vec::new();
        for (key_bytes, value_bytes) in &raw_pairs {
            let name = match core::str::from_utf8(key_bytes) {
                Ok(s) => s.to_string(),
                Err(_) => continue,
            };
            // Skip internal system tables (names starting with NUL)
            if name.starts_with('\0') {
                continue;
            }
            // Parse table definition tolerantly -- corrupt bytes may cause panics
            let vb = value_bytes.clone();
            let parsed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                <InternalTableDefinition as crate::types::Value>::from_bytes(&vb)
            }));
            match parsed {
                Ok(definition) => tables.push((name, definition)),
                Err(_) => {
                    corruptions.push(CorruptPageInfo {
                        page_number: 0,
                        table_name: Some(name),
                        description: "corrupt table definition".to_string(),
                    });
                }
            }
        }

        tables
    }

    /// Verifies the integrity of an open database without modifying it.
    ///
    /// Unlike [`check_integrity`](Self::check_integrity) which repairs the database and
    /// commits changes, this method is purely read-only and returns a detailed report.
    /// It can be called while read or write transactions are active.
    ///
    /// # Verification levels
    /// - [`VerifyLevel::Header`]: Verifies commit slot checksums (~instant)
    /// - [`VerifyLevel::Pages`]: Header + walks all B-tree pages verifying XXH3-128 checksums
    /// - [`VerifyLevel::Full`]: Pages + verifies B-tree structural invariants
    #[cfg(feature = "std")]
    pub fn verify_integrity(&self, level: VerifyLevel) -> Result<VerifyReport> {
        let start = Instant::now();

        // Header is always valid for an open database (it was validated on open)
        let header_valid = true;

        if level == VerifyLevel::Header {
            return Ok(VerifyReport {
                valid: true,
                header_valid,
                pages_checked: 0,
                pages_corrupt: 0,
                structural_valid: None,
                corrupt_details: Vec::new(),
                duration: start.elapsed(),
            });
        }

        // Register a read hold pegged to the last **durable** transaction id
        // so that `oldest_live_read_transaction` matches the persisted (primary)
        // roots we read below. A plain `allocate_read_transaction` would peg
        // the hold to `get_last_committed_transaction_id`, which after a
        // non-durable commit returns the secondary slot's id `N` while the
        // primary root still corresponds to an older durable id `N-K`. A
        // concurrent durable commit's `process_freed_pages` would then free
        // entries in DATA_FREED_TABLE / SYSTEM_FREED_TABLE for txns
        // `N-K+1 ..= N` -- pages still reachable from the primary root --
        // and the verification walk would follow pointers into reclaimed
        // pages (panicking inside EntryGuard::value_checked with a reversed
        // value_range when the page is reused mid-write).
        //
        // Pegging the hold to the durable id keeps `oldest_live_read_transaction`
        // <= primary's id, so freeing only touches entries that are
        // unreachable from the primary root. Capture the root pointers
        // immediately after registration so that concurrent commits cannot
        // change the root between guard creation and the tree walk; this
        // prevents false-positive structural corruption reports (e.g.
        // "leaf at depth 1, expected 2") when a root split races with
        // verification.
        let guard = Arc::new(self.allocate_durable_read_transaction()?);
        // Use persisted roots (primary slot) to match the durable id pinned
        // by the guard above.
        let snapshot_data_root = self.mem.get_persisted_data_root();
        let snapshot_system_root = self.mem.get_persisted_system_root();

        let (pages_checked, mut corrupt_details) = Self::verify_primary_checksums_detailed(
            self.mem.clone(),
            snapshot_data_root,
            snapshot_system_root,
            guard.clone(),
        )?;
        let pages_corrupt = corrupt_details.len() as u64;

        let structural_valid = if level == VerifyLevel::Full {
            let structural_corruptions = Self::verify_structure_with_roots(
                self.mem.clone(),
                snapshot_data_root,
                snapshot_system_root,
                guard.clone(),
            )?;
            if !structural_corruptions.is_empty() {
                corrupt_details.extend(structural_corruptions);
                Some(false)
            } else {
                Some(true)
            }
        } else {
            None
        };

        let valid = pages_corrupt == 0 && structural_valid.unwrap_or(true);

        Ok(VerifyReport {
            valid,
            header_valid,
            pages_checked,
            pages_corrupt,
            structural_valid,
            corrupt_details,
            duration: start.elapsed(),
        })
    }

    /// Force a check of the integrity of the database file, and repair it if possible.
    ///
    /// Note: Calling this function is unnecessary during normal operation. redb will automatically
    /// detect and recover from crashes, power loss, and other unclean shutdowns. This function is
    /// quite slow and should only be used when you suspect the database file may have been modified
    /// externally to redb, or that a redb bug may have left the database in a corrupted state.
    ///
    /// Returns `Ok(true)` if the database passed integrity checks; `Ok(false)` if it failed but was repaired,
    /// and `Err(Corrupted)` if the check failed and the file could not be repaired
    ///
    /// Transactions that were committed with [`Durability::None`] and are not durable yet become
    /// durable if they pass the check. If they do not, they are rolled back, and this returns
    /// `Ok(false)`.
    pub fn check_integrity(&mut self) -> Result<bool, DatabaseError> {
        self.with_background_paused(Self::check_integrity_paused)
    }

    fn check_integrity_paused(&mut self) -> Result<bool, DatabaseError> {
        if Arc::get_mut(&mut self.mem).is_none() {
            return Err(DatabaseError::Storage(StorageError::invalid_config(
                "check_integrity() requires exclusive database access, but other references to the memory exist",
            )));
        }

        let mut rolling_back = false;
        if self.mem.has_pending_non_durable_commit() {
            // Verify what is on the disk, so that external changes are detected
            self.mem.clear_read_cache();
            // Nothing refers to the memory, so there are no readers to wait for
            self.mem.free_deferred_pages()?;
            if self.mem.file_len_matches_layout()?
                && let Some(allocator_clean) = self.repair_live_state()?
            {
                let durable_clean = self.is_durable_state_clean()?;
                // Calculating the allocator state has marked the file as closed cleanly
                self.mem.begin_writable()?;
                let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
                txn.set_two_phase_commit(true);
                txn.commit().map_err(CommitError::into_storage_error)?;
                return Ok(allocator_clean && durable_clean);
            }
            rolling_back = true;
            self.transaction_tracker
                .clear_pending_non_durable_commits()?;
        }

        // Without a pending commit, this belongs to the state that is on the disk
        let allocator_hash = self.mem.allocator_hash();
        let mut was_clean = Arc::get_mut(&mut self.mem)
            .ok_or_else(|| {
                StorageError::Internal("the memory is in use during an integrity check".to_string())
            })?
            .clear_cache_and_reload()?;

        let old_roots = [self.mem.get_data_root(), self.mem.get_system_root()];

        let new_roots = Self::do_repair(&mut self.mem, &|_| {}).map_err(|err| match err {
            DatabaseError::Storage(storage_err) => storage_err,
            _ => StorageError::Internal(
                "unexpected non-storage error during integrity check repair".to_string(),
            ),
        })?;

        self.mem.clear_leaked_pages();

        if old_roots != new_roots || allocator_hash != self.mem.allocator_hash() || rolling_back {
            was_clean = false;
        }

        if !was_clean {
            let next_transaction_id = self.mem.get_last_committed_transaction_id()?.next()?;
            let [data_root, system_root] = new_roots;
            self.mem.commit(
                data_root,
                system_root,
                next_transaction_id,
                true,
                ShrinkPolicy::Never,
            )?;
        }

        self.mem.begin_writable()?;

        Ok(was_clean)
    }

    /// Verify the last commit, which is not durable, and calculate the allocator state from it.
    ///
    /// Returns whether the previous allocator state was right, or `None` if the commit is damaged.
    fn repair_live_state(&mut self) -> Result<Option<bool>, DatabaseError> {
        match Self::verify_primary_checksums_except(self.mem.clone(), None) {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(error) if error.is_corruption() => return Ok(None),
            Err(error) => return Err(error.into()),
        }
        let allocator_hash = self.mem.allocator_hash();
        match Self::rebuild_allocator_state(&mut self.mem, &|_| {}) {
            Ok(_) => {
                self.mem.clear_leaked_pages();
                Ok(Some(allocator_hash == self.mem.allocator_hash()))
            }
            Err(DatabaseError::Storage(error)) if error.is_corruption() => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Whether the last durable commit is intact, although a later one exists.
    fn is_durable_state_clean(&self) -> Result<bool, DatabaseError> {
        let result = self.mem.is_durable_slot_intact().and_then(|intact| {
            let [data_root, system_root] = self.mem.get_durable_roots();
            Ok(intact && Self::verify_checksums(self.mem.clone(), data_root, system_root, None)?)
        });
        match result {
            Err(error) if error.is_corruption() => Ok(false),
            result => Ok(result?),
        }
    }

    /// Compacts the database file
    ///
    /// Returns `true` if compaction was performed, and `false` if no futher compaction was possible
    /// Commit until no pending freed pages remain, then return.
    ///
    /// The number of commits this takes is not fixed. A durable commit frees
    /// the entries older than itself but can add its own, because the freed
    /// page trees are system tables that allocate pages while committing. The
    /// two call sites in `compact` encoded a guess at the count -- two here,
    /// three after relocation, with a comment explaining why three -- and then
    /// declared anything still pending a logic bug:
    ///
    /// ```text
    /// internal error: compaction: pending free pages remain after exclusive
    ///                 durable commit
    /// ```
    ///
    /// `fuzz_redb` found a state that needed more than the guess. Nothing was
    /// wrong with the engine there; the drain simply had not finished, and a
    /// fixed count cannot know when it has. Loop until it converges instead.
    ///
    /// Bounded, because a corrupt state must not spin here: the failure is
    /// reported as `Corrupted`, not `Internal`, since not converging says
    /// something about the data rather than about the code.
    fn drain_pending_free_pages(&self, shrink: bool) -> Result<(), CompactionError> {
        const MAX_DRAIN_COMMITS: usize = 16;

        for _ in 0..MAX_DRAIN_COMMITS {
            let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let pending = txn.pending_free_pages().map_err(CompactionError::Storage)?;
            txn.abort().map_err(CompactionError::Storage)?;
            if !pending {
                return Ok(());
            }

            let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            txn.set_two_phase_commit(true);
            if shrink {
                txn.set_shrink_policy(ShrinkPolicy::Maximum);
            }
            txn.commit().map_err(|e| e.into_storage_error())?;
        }

        Err(CompactionError::Storage(StorageError::Corrupted(
            alloc::format!("compaction: freed pages did not drain in {MAX_DRAIN_COMMITS} commits"),
        )))
    }

    pub fn compact(&mut self) -> Result<bool, CompactionError> {
        self.with_background_paused(Self::compact_paused)
    }

    fn compact_paused(&mut self) -> Result<bool, CompactionError> {
        // Savepoints also hold a read reference, so check for them first. This
        // has to be done before beginning a transaction, which would block
        // forever if the caller still has the one that created the savepoint.
        if self
            .transaction_tracker
            .any_persistent_savepoint_exists()
            .map_err(CompactionError::Storage)?
        {
            return Err(CompactionError::PersistentSavepointExists);
        }
        if self
            .transaction_tracker
            .any_savepoint_exists()
            .map_err(CompactionError::Storage)?
        {
            return Err(CompactionError::EphemeralSavepointExists);
        }
        if self
            .transaction_tracker
            .oldest_live_read_transaction_excluding_nondurable()
            .map_err(CompactionError::Storage)?
            .is_some()
        {
            return Err(CompactionError::TransactionInProgress);
        }
        // Commit to free up any pending free pages
        // Use 2-phase commit to avoid any possible security issues. Plus this compaction is going to be so slow that it doesn't matter.
        // Once https://github.com/cberner/redb/issues/829 is fixed, we should upgrade this to use quick-repair -- that way the user
        // can cancel the compaction without requiring a full repair afterwards
        let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
        if txn.list_persistent_savepoints()?.next().is_some() {
            return Err(CompactionError::PersistentSavepointExists);
        }
        if self
            .transaction_tracker
            .any_savepoint_exists()
            .map_err(CompactionError::Storage)?
        {
            return Err(CompactionError::EphemeralSavepointExists);
        }
        txn.set_two_phase_commit(true);
        txn.commit().map_err(|e| e.into_storage_error())?;
        // Repeat, just in case executing list_persistent_savepoints() created a new table
        let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
        txn.set_two_phase_commit(true);
        txn.commit().map_err(|e| e.into_storage_error())?;
        // There can't be any outstanding transactions because we have a
        // `&mut self`, so the freed pages can be drained to completion here.
        // How many commits that takes is not fixed -- see
        // `drain_pending_free_pages`.
        self.drain_pending_free_pages(false)?;

        let mut compacted = false;
        // Iteratively compact until no progress is made.
        // Cap iterations to prevent unbounded loops on corrupted metadata.
        let max_compact_iterations = 20u32;
        let mut iteration = 0u32;
        loop {
            if iteration >= max_compact_iterations {
                return Err(CompactionError::Storage(StorageError::Corrupted(format!(
                    "Compaction did not converge after {max_compact_iterations} iterations"
                ))));
            }
            iteration += 1;
            let mut progress = false;

            let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            if txn.compact_pages()? {
                progress = true;
                txn.commit().map_err(|e| e.into_storage_error())?;
            } else {
                txn.abort()?;
            }

            // Double commit to free up the relocated pages for reuse
            let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            txn.set_two_phase_commit(true);
            // Also shrink the database file by the maximum amount
            txn.set_shrink_policy(ShrinkPolicy::Maximum);
            txn.commit().map_err(|e| e.into_storage_error())?;
            // The freed-page trees are system tables that allocate while
            // committing, so a commit can leave entries of its own behind.
            // This used to commit a third time and assume that was enough.
            // Drain until it converges instead.
            self.drain_pending_free_pages(true)?;

            if !progress {
                break;
            }

            compacted = true;
        }

        Ok(compacted)
    }

    /// Compacts the blob region, removing dead space left by deleted blobs.
    ///
    /// # This is currently always a no-op
    ///
    /// Blob data is stored as chunks in the ordinary B-tree, not in a separate
    /// blob region, so deleting a blob frees its chunks through normal B-tree
    /// page reclamation and no dead space accumulates. Accordingly
    /// [`blob_stats`](crate::WriteTransaction::blob_stats) reports
    /// `dead_bytes == 0` unconditionally, and this method returns a report with
    /// `was_noop: true` and `bytes_reclaimed: 0` without relocating anything.
    ///
    /// It is retained so that callers written against the earlier
    /// separate-region layout keep compiling. To reclaim file space, use
    /// [`compact()`](Self::compact), which compacts the page store itself.
    ///
    /// Same constraints as [`compact()`](Self::compact): no active read transactions
    /// or persistent/ephemeral savepoints.
    #[deprecated(
        since = "0.6.0",
        note = "blob data lives in the ordinary B-tree, so there is no dead space to reclaim; this always reports was_noop. Use Database::compact() to reclaim file space."
    )]
    pub fn compact_blobs(&mut self) -> core::result::Result<BlobCompactionReport, CompactionError> {
        if self
            .transaction_tracker
            .oldest_live_read_transaction_excluding_nondurable()
            .map_err(CompactionError::Storage)?
            .is_some()
        {
            return Err(CompactionError::TransactionInProgress);
        }

        // Check savepoint constraints (same as compact())
        {
            let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            if txn.list_persistent_savepoints()?.next().is_some() {
                txn.abort().map_err(CompactionError::Storage)?;
                return Err(CompactionError::PersistentSavepointExists);
            }
            if self
                .transaction_tracker
                .any_savepoint_exists()
                .map_err(CompactionError::Storage)?
            {
                txn.abort().map_err(CompactionError::Storage)?;
                return Err(CompactionError::EphemeralSavepointExists);
            }
            txn.abort().map_err(CompactionError::Storage)?;
        }

        // Gather stats to check if compaction is needed
        let stats = {
            let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let s = txn.blob_stats().map_err(CompactionError::Storage)?;
            txn.abort().map_err(CompactionError::Storage)?;
            s
        };

        if stats.dead_bytes == 0 {
            return Ok(BlobCompactionReport {
                blobs_relocated: 0,
                live_bytes: stats.live_bytes,
                bytes_reclaimed: 0,
                was_noop: true,
            });
        }

        let old_region_length = stats.region_bytes;

        // -- Pass 1: Append live blobs after current region end ----------------
        let (blobs_relocated, total_live_size) = {
            let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let result = txn.compact_blobs_pass(false);
            match result {
                Ok(r) => {
                    txn.set_two_phase_commit(true);
                    txn.commit().map_err(|e| e.into_storage_error())?;
                    r
                }
                Err(e) => {
                    txn.abort().map_err(CompactionError::Storage)?;
                    return Err(CompactionError::Storage(e));
                }
            }
        };

        // -- Pass 2: Shift data to region start -------------------------------
        {
            let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let result = txn.compact_blobs_pass(true);
            match result {
                Ok(_) => {
                    txn.set_two_phase_commit(true);
                    txn.commit().map_err(|e| e.into_storage_error())?;
                }
                Err(e) => {
                    txn.abort().map_err(CompactionError::Storage)?;
                    return Err(CompactionError::Storage(e));
                }
            }
        }

        // With chunked B-tree blob storage, blob data lives in the normal
        // page-managed B-tree -- there is no separate file region to truncate.

        Ok(BlobCompactionReport {
            blobs_relocated,
            live_bytes: total_live_size,
            bytes_reclaimed: old_region_length - total_live_size,
            was_noop: false,
        })
    }

    /// Checks blob region statistics against the configured
    /// [`BlobCompactionPolicy`] and returns `Some(stats)` if compaction is
    /// recommended, or `None` if the region is healthy.
    ///
    /// This is purely advisory -- the database never auto-compacts.
    ///
    /// # This currently always returns `None`
    ///
    /// The policy is compared against `dead_bytes` and `fragmentation_ratio`,
    /// both of which are structurally zero under chunked B-tree blob storage.
    /// See [`compact_blobs()`](Self::compact_blobs) for why, and use
    /// [`compact()`](Self::compact) to reclaim file space.
    #[deprecated(
        since = "0.6.0",
        note = "dead_bytes and fragmentation_ratio are structurally zero, so this always returns None. Use Database::compact() to reclaim file space."
    )]
    pub fn should_compact_blobs(&self) -> Result<Option<BlobStats>, TransactionError> {
        let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
        let stats = txn.blob_stats().map_err(TransactionError::Storage)?;
        txn.abort().map_err(TransactionError::Storage)?;

        let policy = &self.blob_compaction_policy;
        if stats.dead_bytes >= policy.min_dead_bytes
            && stats.fragmentation_ratio >= policy.fragmentation_threshold
        {
            Ok(Some(stats))
        } else {
            Ok(None)
        }
    }

    /// Like [`compact_blobs()`](Self::compact_blobs), but invokes `callback`
    /// after each pass with `(blobs_processed, total_blobs, bytes_processed,
    /// total_bytes)`. Return `false` from the callback to cancel compaction.
    ///
    /// Like `compact_blobs`, this is currently always a no-op and the callback
    /// is never invoked -- see [`compact_blobs()`](Self::compact_blobs).
    ///
    /// Same constraints as `compact_blobs`: no active read transactions or
    /// persistent/ephemeral savepoints.
    #[deprecated(
        since = "0.6.0",
        note = "always a no-op, so the callback is never invoked. Use Database::compact() to reclaim file space."
    )]
    pub fn compact_blobs_with_progress(
        &mut self,
        mut callback: impl FnMut(u64, u64, u64, u64) -> bool,
    ) -> core::result::Result<BlobCompactionReport, CompactionError> {
        if self
            .transaction_tracker
            .oldest_live_read_transaction_excluding_nondurable()
            .map_err(CompactionError::Storage)?
            .is_some()
        {
            return Err(CompactionError::TransactionInProgress);
        }

        // Check savepoint constraints
        {
            let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            if txn.list_persistent_savepoints()?.next().is_some() {
                txn.abort().map_err(CompactionError::Storage)?;
                return Err(CompactionError::PersistentSavepointExists);
            }
            if self
                .transaction_tracker
                .any_savepoint_exists()
                .map_err(CompactionError::Storage)?
            {
                txn.abort().map_err(CompactionError::Storage)?;
                return Err(CompactionError::EphemeralSavepointExists);
            }
            txn.abort().map_err(CompactionError::Storage)?;
        }

        // Gather stats
        let stats = {
            let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let s = txn.blob_stats().map_err(CompactionError::Storage)?;
            txn.abort().map_err(CompactionError::Storage)?;
            s
        };

        if stats.dead_bytes == 0 {
            return Ok(BlobCompactionReport {
                blobs_relocated: 0,
                live_bytes: stats.live_bytes,
                bytes_reclaimed: 0,
                was_noop: true,
            });
        }

        let old_region_length = stats.region_bytes;
        let total_blobs = stats.blob_count;
        let total_bytes = stats.live_bytes;

        // Progress: 0% before pass 1
        if !callback(0, total_blobs, 0, total_bytes) {
            return Err(CompactionError::Cancelled);
        }

        // -- Pass 1: Append live blobs after current region end ----------------
        let (blobs_relocated, total_live_size) = {
            let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let result = txn.compact_blobs_pass(false);
            match result {
                Ok(r) => {
                    txn.set_two_phase_commit(true);
                    txn.commit().map_err(|e| e.into_storage_error())?;
                    r
                }
                Err(e) => {
                    txn.abort().map_err(CompactionError::Storage)?;
                    return Err(CompactionError::Storage(e));
                }
            }
        };

        // Progress: ~50% after pass 1
        if !callback(blobs_relocated, total_blobs, total_live_size, total_bytes) {
            // Pass 1 data is committed but pass 2 hasn't shifted yet.
            // The database is consistent -- blobs point to appended area.
            return Err(CompactionError::Cancelled);
        }

        // -- Pass 2: Shift data to region start -------------------------------
        {
            let mut txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let result = txn.compact_blobs_pass(true);
            match result {
                Ok(_) => {
                    txn.set_two_phase_commit(true);
                    txn.commit().map_err(|e| e.into_storage_error())?;
                }
                Err(e) => {
                    txn.abort().map_err(CompactionError::Storage)?;
                    return Err(CompactionError::Storage(e));
                }
            }
        }

        // With chunked B-tree blob storage, no separate file region to truncate.

        // Final progress: 100%
        let _ = callback(blobs_relocated, total_blobs, total_live_size, total_bytes);

        Ok(BlobCompactionReport {
            blobs_relocated,
            live_bytes: total_live_size,
            bytes_reclaimed: old_region_length - total_live_size,
            was_noop: false,
        })
    }

    /// Starts compacting the database in small steps, while it is in use.
    ///
    /// Unlike [`compact()`](Self::compact), this takes `&self`. Reading goes on during
    /// a step, and writing between the steps. The caller limits how long each step
    /// takes. See [`CompactionHandle`] for what a step can take beyond that.
    ///
    /// If an earlier compaction was not completed, this continues it. Fails if there
    /// is a savepoint, because savepoints need the old pages.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use shodh_redb::Database;
    /// let db = Database::create("my.db").unwrap();
    /// let compaction = db.start_compaction().unwrap();
    /// let steps = compaction.run().unwrap();
    /// println!("Finished after {steps} steps");
    /// ```
    pub fn start_compaction(&self) -> core::result::Result<CompactionHandle<'_>, CompactionError> {
        if self.transaction_tracker.any_persistent_savepoint_exists()? {
            return Err(CompactionError::PersistentSavepointExists);
        }
        if self.transaction_tracker.any_savepoint_exists()? {
            return Err(CompactionError::EphemeralSavepointExists);
        }
        Ok(CompactionHandle::new(self))
    }

    /// Starts online blob compaction that allows concurrent readers between
    /// phases.
    ///
    /// Unlike [`compact_blobs()`](Self::compact_blobs), this takes `&self`
    /// and splits the work into two phases. Between phases, read transactions
    /// can proceed normally.
    ///
    /// No active read transactions may exist when the handle is created.
    /// Persistent and ephemeral savepoints are not allowed.
    pub fn start_blob_compaction(
        &self,
    ) -> core::result::Result<BlobCompactionHandle<'_>, CompactionError> {
        if self
            .transaction_tracker
            .oldest_live_read_transaction_excluding_nondurable()
            .map_err(CompactionError::Storage)?
            .is_some()
        {
            return Err(CompactionError::TransactionInProgress);
        }

        // Check savepoint constraints
        {
            let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            if txn.list_persistent_savepoints()?.next().is_some() {
                txn.abort().map_err(CompactionError::Storage)?;
                return Err(CompactionError::PersistentSavepointExists);
            }
            if self
                .transaction_tracker
                .any_savepoint_exists()
                .map_err(CompactionError::Storage)?
            {
                txn.abort().map_err(CompactionError::Storage)?;
                return Err(CompactionError::EphemeralSavepointExists);
            }
            txn.abort().map_err(CompactionError::Storage)?;
        }

        // Gather stats
        let stats = {
            let txn = self.begin_write().map_err(|e| e.into_storage_error())?;
            let s = txn.blob_stats().map_err(CompactionError::Storage)?;
            txn.abort().map_err(CompactionError::Storage)?;
            s
        };

        if stats.dead_bytes == 0 {
            // No dead space -- return a handle that reports complete immediately
            return Ok(BlobCompactionHandle {
                db: self,
                stats,
                phase: 2,
                blobs_relocated: 0,
                live_bytes: stats.live_bytes,
            });
        }

        Ok(BlobCompactionHandle {
            db: self,
            stats,
            phase: 0,
            blobs_relocated: 0,
            live_bytes: 0,
        })
    }

    /// Starts a background integrity scanner that periodically walks all
    /// B-tree pages and checks xxh3-128 checksums.
    ///
    /// The scanner runs on a dedicated thread and never blocks normal
    /// read/write traffic. Results are available via the returned handle.
    ///
    /// The thread is automatically stopped when the handle is dropped.
    #[cfg(feature = "std")]
    pub fn start_integrity_scanner(
        &self,
        config: crate::integrity_scanner::IntegrityScannerConfig,
    ) -> Result<crate::integrity_scanner::IntegrityScannerHandle, DatabaseError> {
        crate::integrity_scanner::IntegrityScannerHandle::start(
            self.mem.clone(),
            self.transaction_tracker.clone(),
            config,
        )
        .map_err(DatabaseError::from)
    }

    #[cfg_attr(not(debug_assertions), expect(dead_code))]
    fn check_repaired_allocated_pages_table(
        system_root: Option<BtreeHeader>,
        mem: Arc<TransactionalMemory>,
    ) -> Result {
        let table_tree = TableTree::new(
            system_root,
            PageHint::None,
            Arc::new(TransactionGuard::Verification),
            mem.clone(),
            TableTreeContents::System,
        )?;
        if let Some(table_def) = table_tree
            .get_table::<TransactionIdWithPagination, PageList>(
                DATA_ALLOCATED_TABLE.name(),
                TableType::Normal,
            )
            .map_err(|e| e.into_storage_error_or_internal("Allocated pages table corrupted"))?
        {
            let InternalTableDefinition::Normal { table_root, .. } = table_def else {
                return Err(StorageError::Internal(
                    "unexpected non-normal table type for allocated pages table".to_string(),
                ));
            };
            let table: ReadOnlyTable<TransactionIdWithPagination, PageList> =
                ReadOnlyTable::new_uncompressed(
                    DATA_ALLOCATED_TABLE.name().to_string(),
                    table_root,
                    PageHint::None,
                    Arc::new(TransactionGuard::Verification),
                    mem.clone(),
                )?;
            for result in table.range::<TransactionIdWithPagination>(..)? {
                let (_, pages) = result?;
                for i in 0..pages.value().len() {
                    assert!(mem.is_allocated(pages.value().get(i)));
                }
            }
        }

        Ok(())
    }

    fn visit_freed_tree<K: Key, V: Value, F>(
        system_root: Option<BtreeHeader>,
        table_def: SystemTableDefinition<K, V>,
        mem: Arc<TransactionalMemory>,
        mut visitor: F,
    ) -> Result
    where
        F: FnMut(PageNumber) -> Result,
    {
        let fake_guard = Arc::new(TransactionGuard::Verification);
        let system_tree = TableTree::new(
            system_root,
            PageHint::None,
            fake_guard,
            mem.clone(),
            TableTreeContents::System,
        )?;
        let table_name = table_def.name();
        let result = match system_tree.get_table::<K, V>(table_name, TableType::Normal) {
            Ok(result) => result,
            Err(TableError::Storage(err)) => {
                return Err(err);
            }
            Err(TableError::TableDoesNotExist(_)) => {
                return Ok(());
            }
            Err(_) => {
                return Err(StorageError::Corrupted(format!(
                    "Unable to open {table_name}"
                )));
            }
        };

        if let Some(definition) = result {
            let table_root = match definition {
                InternalTableDefinition::Normal { table_root, .. } => table_root,
                InternalTableDefinition::Multimap { .. } => {
                    return Err(StorageError::Corrupted(
                        "unexpected multimap table type in freed tree lookup".to_string(),
                    ));
                }
            };
            let table: ReadOnlyTable<TransactionIdWithPagination, PageList<'static>> =
                ReadOnlyTable::new_uncompressed(
                    table_name.to_string(),
                    table_root,
                    PageHint::None,
                    Arc::new(TransactionGuard::Verification),
                    mem.clone(),
                )?;
            for result in table.range::<TransactionIdWithPagination>(..)? {
                let (_, page_list) = result?;
                for i in 0..page_list.value().len() {
                    visitor(page_list.value().get(i))?;
                }
            }
        }

        Ok(())
    }

    #[cfg(debug_assertions)]
    fn mark_allocated_page_for_debug(
        mem: &mut Arc<TransactionalMemory>, // Only &mut to ensure exclusivity
    ) -> Result {
        let data_root = mem.get_data_root();
        {
            let fake = Arc::new(TransactionGuard::Verification);
            let tables = TableTree::new(
                data_root,
                PageHint::None,
                fake,
                mem.clone(),
                TableTreeContents::User,
            )?;
            tables.visit_all_pages(|path| {
                mem.mark_debug_allocated_page(path.page_number());
                Ok(())
            })?;
        }

        let system_root = mem.get_system_root();
        {
            let fake = Arc::new(TransactionGuard::Verification);
            let system_tables = TableTree::new(
                system_root,
                PageHint::None,
                fake,
                mem.clone(),
                TableTreeContents::System,
            )?;
            system_tables.visit_all_pages(|path| {
                mem.mark_debug_allocated_page(path.page_number());
                Ok(())
            })?;
        }

        Self::visit_freed_tree(system_root, DATA_FREED_TABLE, mem.clone(), |page| {
            mem.mark_debug_allocated_page(page);
            Ok(())
        })?;
        Self::visit_freed_tree(system_root, SYSTEM_FREED_TABLE, mem.clone(), |page| {
            mem.mark_debug_allocated_page(page);
            Ok(())
        })?;

        Ok(())
    }

    fn do_repair(
        mem: &mut Arc<TransactionalMemory>, // Only &mut to ensure exclusivity
        repair_callback: &(dyn Fn(&mut RepairSession) + 'static),
    ) -> Result<[Option<BtreeHeader>; 2], DatabaseError> {
        // This recreates the allocator state, so damage to the saved one does not
        // matter if the commit was complete, which 2-phase commit guarantees.
        // Otherwise, it means that the commit did not reach the disk completely.
        // Then nothing else in it can be relied on, and the previous one is used.
        let rebuildable = mem
            .used_two_phase_commit()
            .then_some(ALLOCATOR_STATE_TABLE_NAME);
        if !Self::verify_primary_checksums_except(mem.clone(), rebuildable)? {
            if mem.used_two_phase_commit() {
                return Err(DatabaseError::Storage(StorageError::Corrupted(
                    "Primary is corrupted despite 2-phase commit".to_string(),
                )));
            }

            // 0.3 because the repair takes 3 full scans and the first is done now
            let mut handle = RepairSession::new(0.3);
            repair_callback(&mut handle);
            if handle.aborted() {
                return Err(DatabaseError::RepairAborted);
            }

            mem.repair_primary_corrupted()?;
            // We need to invalidate the userspace cache, because walking the tree in verify_primary_checksums() may
            // have poisoned it with pages that just got rolled back by repair_primary_corrupted(), since
            // that rolls back a partially committed transaction.
            mem.clear_read_cache();
            if !Self::verify_primary_checksums_except(mem.clone(), None)? {
                return Err(DatabaseError::Storage(StorageError::Corrupted(
                    "Failed to repair database. All roots are corrupted".to_string(),
                )));
            }
        }
        // 0.6 because the repair takes 3 full scans and the second is done now
        let mut handle = RepairSession::new(0.6);
        repair_callback(&mut handle);
        if handle.aborted() {
            return Err(DatabaseError::RepairAborted);
        }

        Self::rebuild_allocator_state(mem, repair_callback)
    }

    /// Calculate the allocator state from the last commit, which has to be intact.
    fn rebuild_allocator_state(
        mem: &mut Arc<TransactionalMemory>, // Only &mut to ensure exclusivity
        repair_callback: &(dyn Fn(&mut RepairSession) + 'static),
    ) -> Result<[Option<BtreeHeader>; 2], DatabaseError> {
        mem.begin_repair()?;

        let data_root = mem.get_data_root();
        {
            let fake = Arc::new(TransactionGuard::Verification);
            let tables = TableTree::new(
                data_root,
                PageHint::None,
                fake,
                mem.clone(),
                TableTreeContents::User,
            )?;
            tables.visit_all_pages(|path| {
                mem.mark_page_allocated(path.page_number())?;
                Ok(())
            })?;
        }

        // 0.9 because the repair takes 3 full scans and the third is done now. There is just some system tables left
        let mut handle = RepairSession::new(0.9);
        repair_callback(&mut handle);
        if handle.aborted() {
            return Err(DatabaseError::RepairAborted);
        }

        let system_root = mem.get_system_root();
        {
            let fake = Arc::new(TransactionGuard::Verification);
            let system_tables = TableTree::new(
                system_root,
                PageHint::None,
                fake,
                mem.clone(),
                TableTreeContents::System,
            )?;
            system_tables.visit_all_pages(|path| {
                mem.mark_page_allocated(path.page_number())?;
                Ok(())
            })?;
        }

        Self::visit_freed_tree(system_root, DATA_FREED_TABLE, mem.clone(), |page| {
            mem.mark_page_allocated(page)?;
            Ok(())
        })?;
        Self::visit_freed_tree(system_root, SYSTEM_FREED_TABLE, mem.clone(), |page| {
            mem.mark_page_allocated(page)?;
            Ok(())
        })?;
        #[cfg(debug_assertions)]
        {
            Self::check_repaired_allocated_pages_table(system_root, mem.clone())?;
        }

        mem.end_repair()?;

        // We need to invalidate the userspace cache, because we're about to implicitly free the freed table
        // by storing an empty root during the below commit()
        mem.clear_read_cache();

        Ok([data_root, system_root])
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        file: Box<dyn StorageBackend>,
        allow_initialize: bool,
        page_size: usize,
        region_size: Option<u64>,
        read_cache_size_bytes: usize,
        write_cache_size_bytes: usize,
        repair_callback: &(dyn Fn(&mut RepairSession) + 'static),
        compression: CompressionConfig,
        blob_dedup_config: BlobDedupConfig,
        memory_budget: Option<usize>,
        cdc_config: CdcConfig,
        history_retention: u64,
        read_verification: ReadVerification,
        read_verification_callback: Option<Arc<ReadVerificationCallback>>,
        blob_compaction_policy: BlobCompactionPolicy,
        observer: ObserverRef,
        #[cfg(feature = "metrics")] db_metrics: Arc<DbMetrics>,
    ) -> Result<Self, DatabaseError> {
        #[cfg(feature = "logging")]
        let file_path = format!("{:?}", &file);
        #[cfg(feature = "logging")]
        info!("Opening database {:?}", &file_path);
        let mem = TransactionalMemory::new(
            file,
            allow_initialize,
            page_size,
            region_size,
            read_cache_size_bytes,
            write_cache_size_bytes,
            false,
            compression,
            memory_budget,
            read_verification,
            read_verification_callback,
        )?;
        let mut mem = Arc::new(mem);
        // If the last transaction used 2-phase commit and updated the allocator state table, then
        // we can just load the allocator state from there. Otherwise, we need a full repair
        if Self::try_load_allocator_state(&mem)? {
            #[cfg(feature = "logging")]
            info!("Found valid allocator state, full repair not needed");
            #[cfg(debug_assertions)]
            Self::mark_allocated_page_for_debug(&mut mem)?;
        } else {
            #[cfg(feature = "logging")]
            warn!("Database {:?} not shutdown cleanly. Repairing", &file_path);
            let mut handle = RepairSession::new(0.0);
            repair_callback(&mut handle);
            if handle.aborted() {
                return Err(DatabaseError::RepairAborted);
            }
            let [data_root, system_root] = Self::do_repair(&mut mem, repair_callback)?;
            let next_transaction_id = mem.get_last_committed_transaction_id()?.next()?;
            mem.commit(
                data_root,
                system_root,
                next_transaction_id,
                true,
                ShrinkPolicy::Never,
            )?;
        }

        // A damaged commit slot was skipped, which silently rolls the database
        // back past a committed transaction. Tell the caller before handing them
        // a database that is quietly missing writes.
        if let Some((discarded, recovered)) = mem.commit_slot_rollback() {
            observer.on_commit_slot_rollback(discarded, recovered);
        }

        mem.begin_writable()?;

        // Version 0.4 stored blobs behind the pages. Make room for storing them
        // in a table before anything else is written.
        if let Some(region) = mem.legacy_blob_region() {
            // A chunk takes up at most twice its size, since pages are a power
            // of two. The rest is for small entries and the trees.
            let room = region
                .region_length
                .saturating_mul(3)
                .saturating_add(LEGACY_BLOB_MARGIN);
            mem.make_room_before_legacy_blobs(room)?;
            let transaction_id = mem.get_last_committed_transaction_id()?.next()?;
            mem.commit(
                mem.get_data_root(),
                mem.get_system_root(),
                transaction_id,
                true,
                ShrinkPolicy::Never,
            )?;
        }
        let next_transaction_id = mem.get_last_committed_transaction_id()?.next()?;

        let mut db = Database {
            mem,
            transaction_tracker: Arc::new(TransactionTracker::new(next_transaction_id)),
            compaction: Mutex::default(),
            blob_dedup_config: blob_dedup_config.clone(),
            cdc_config,
            history_retention,
            blob_compaction_policy,
            observer,
            #[cfg(feature = "metrics")]
            db_metrics,
            #[cfg(feature = "std")]
            group_committer: GroupCommitter::new(),
            loss_window: None,
            #[cfg(feature = "std")]
            background: None,
        };

        // Restore the tracker state for any persistent savepoints
        let txn = db.begin_write().map_err(|e| e.into_storage_error())?;
        if let Some(next_id) = txn.next_persistent_savepoint_id()? {
            db.transaction_tracker
                .restore_savepoint_counter_state(next_id)?;
        }
        for id in txn.list_persistent_savepoints()? {
            let savepoint = match txn.get_persistent_savepoint(id) {
                Ok(savepoint) => savepoint,
                Err(err) => match err {
                    SavepointError::InvalidSavepoint => {
                        return Err(StorageError::Corrupted(
                            "invalid savepoint encountered during database initialization"
                                .to_string(),
                        )
                        .into());
                    }
                    SavepointError::Storage(storage) => {
                        return Err(storage.into());
                    }
                },
            };
            db.transaction_tracker
                .register_persistent_savepoint(&savepoint)?;
        }
        // Restore history holds for retained snapshots
        let history_ids = txn.list_history_snapshot_ids()?;
        if history_retention > 0 {
            for id in &history_ids {
                db.transaction_tracker
                    .register_history_hold(TransactionId::new(*id))?;
            }
        }
        txn.abort()?;

        if db.mem.legacy_blob_region().is_some() {
            let txn = db.begin_write().map_err(|e| e.into_storage_error())?;
            txn.migrate_legacy_blobs()?;
            txn.commit().map_err(CommitError::into_storage_error)?;
            // The file still holds the commit before, which needs the region.
            // This one replaces it.
            db.start_write()
                .map_err(|e| e.into_storage_error())?
                .commit_to_reclaim_space()
                .map_err(CommitError::into_storage_error)?;
            db.mem.truncate_after_pages()?;
            // Give back the room that was not needed
            match db.compact() {
                Ok(_)
                | Err(
                    CompactionError::PersistentSavepointExists
                    | CompactionError::EphemeralSavepointExists
                    | CompactionError::TransactionInProgress
                    | CompactionError::Cancelled,
                ) => {}
                Err(CompactionError::Storage(error)) => return Err(error.into()),
            }
        }

        // If retention is disabled but leftover history entries exist, purge them
        // in a committed transaction so the pages can be freed.
        if history_retention == 0 && !history_ids.is_empty() {
            let txn = db.begin_write().map_err(|e| e.into_storage_error())?;
            txn.purge_all_history_snapshots()?;
            txn.commit().map_err(CommitError::into_storage_error)?;
        }

        Ok(db)
    }

    // Loads the saved allocator state if there is a usable one, reporting
    // whether it was used. A `RecoveryRequired` result means the state is
    // present but cannot be trusted: it is a redundant cache of what the tree
    // already encodes, so the caller rebuilds from the tree instead of
    // failing the open. Any other error is a real storage failure and
    // propagates.
    fn try_load_allocator_state(mem: &Arc<TransactionalMemory>) -> Result<bool> {
        let Some(tree) = Self::get_allocator_state_table(mem)? else {
            return Ok(false);
        };
        match mem.load_allocator_state(&tree) {
            Ok(()) => Ok(true),
            Err(StorageError::RecoveryRequired) => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn get_allocator_state_table(
        mem: &Arc<TransactionalMemory>,
    ) -> Result<Option<AllocatorStateTree>> {
        // The allocator state table is only valid if the primary was written using 2-phase commit
        if !mem.used_two_phase_commit() {
            return Ok(None);
        }

        // See if it's present in the system table tree
        let system_table_tree = TableTree::new(
            mem.get_system_root(),
            PageHint::None,
            Arc::new(TransactionGuard::Verification),
            mem.clone(),
            TableTreeContents::System,
        )?;
        // Everything that is allocated from now on depends on this state. With a
        // damaged one, pages in use would be overwritten, so verify it even
        // though other tables are not verified when opening a database.
        if !system_table_tree.verify_table_list_checksum()? {
            return Ok(None);
        }
        let Some(allocator_state_table) = system_table_tree
            .get_table::<AllocatorStateKey, &[u8]>(ALLOCATOR_STATE_TABLE_NAME, TableType::Normal)
            .map_err(|e| e.into_storage_error_or_internal("Unexpected TableError"))?
        else {
            return Ok(None);
        };

        // Load the allocator state table
        let InternalTableDefinition::Normal { table_root, .. } = allocator_state_table else {
            return Err(StorageError::Corrupted(
                "unexpected non-normal table type for allocator state table".to_string(),
            ));
        };
        let tree = Btree::new_uncompressed(
            table_root,
            PageHint::None,
            Arc::new(TransactionGuard::Verification),
            mem.clone(),
        )?;

        if !tree.verify_checksum()? {
            #[cfg(feature = "logging")]
            warn!("The saved allocator state is damaged");
            return Ok(None);
        }

        // Make sure this isn't stale allocator state left over from a previous transaction
        if !mem.is_valid_allocator_state(&tree)? {
            return Ok(None);
        }

        Ok(Some(tree))
    }

    fn allocate_read_transaction(&self) -> Result<TransactionGuard> {
        let id = self
            .transaction_tracker
            .register_read_transaction(&self.mem)?;

        Ok(TransactionGuard::new_read(
            id,
            self.transaction_tracker.clone(),
        ))
    }

    /// Allocate a read guard pegged to the last durable (primary slot) txn id.
    ///
    /// Use this when the caller intends to read the persisted roots
    /// (`get_persisted_data_root` / `get_persisted_system_root`). Pegging the
    /// guard to the durable id keeps `oldest_live_read_transaction` low enough
    /// that a concurrent durable commit's `process_freed_pages` will not
    /// reclaim any page reachable from the persisted roots.
    #[cfg(feature = "std")]
    fn allocate_durable_read_transaction(&self) -> Result<TransactionGuard> {
        let id = self
            .transaction_tracker
            .register_durable_read_transaction(&self.mem)?;

        Ok(TransactionGuard::new_read(
            id,
            self.transaction_tracker.clone(),
        ))
    }

    /// Allocate a read guard pinned to a specific historical transaction id
    /// (e.g. one looked up from the retention history table). Returns
    /// `Ok(None)` if the snapshot has already been evicted from the retention
    /// window -- in that case the historical pages may have already been
    /// reclaimed by `process_freed_pages` and reading is unsafe.
    ///
    /// The pin and existence check are performed atomically under the
    /// tracker lock, so this serialises correctly with retention pruning.
    fn allocate_historical_read_transaction(
        &self,
        transaction_id: u64,
    ) -> Result<Option<TransactionGuard>> {
        let id = TransactionId::new(transaction_id);
        let pinned = self
            .transaction_tracker
            .try_register_historical_read_transaction(id)?;
        if !pinned {
            return Ok(None);
        }
        Ok(Some(TransactionGuard::new_read(
            id,
            self.transaction_tracker.clone(),
        )))
    }

    /// Convenience method for [`Builder::new`]
    pub fn builder() -> Builder {
        Builder::new()
    }

    /// Begins a write transaction
    ///
    /// Returns a [`WriteTransaction`] which may be used to read/write to the database. Only a single
    /// write may be in progress at a time. If a write is in progress, this function will block
    /// until it completes.
    ///
    /// If making earlier commits durable in the background has failed, see
    /// [`Builder::set_max_loss_window`], this returns the error once, unless they have
    /// become durable since.
    pub fn begin_write(&self) -> Result<WriteTransaction, TransactionError> {
        if let Some(loss_window) = &self.loss_window {
            loss_window.report_error()?;
        }
        match self.mem.should_reclaim_space()? {
            ReclaimSpace::No => {}
            ReclaimSpace::IfPossible => self.reclaim_space(false)?,
            ReclaimSpace::Urgent => self.reclaim_space(true)?,
        }
        self.start_write()
    }

    /// Releases what earlier transactions have freed, if that is possible now. If it
    /// is `urgent`, this removes history snapshots that prevent it.
    fn reclaim_space(&self, urgent: bool) -> Result<(), TransactionError> {
        self.release_freed_pages(urgent)?;
        if !urgent || !self.mem.is_short_of_space()? {
            return Ok(());
        }
        // Every round removes at least one snapshot
        loop {
            let txn = self.start_write()?;
            if !txn.is_held_by_history()? {
                txn.abort()?;
                return Ok(());
            }
            match txn
                .commit_to_drop_history()
                .map_err(CommitError::into_storage_error)
            {
                Ok(()) => {}
                Err(StorageError::OutOfSpace) => return Ok(()),
                Err(error) => return Err(error.into()),
            }
            self.release_freed_pages(true)?;
            if self.mem.can_insert()? {
                return Ok(());
            }
        }
    }

    fn release_freed_pages(&self, urgent: bool) -> Result<(), TransactionError> {
        let mut txn = self.start_write()?;
        let mut releasable = txn.pending_frees(1)?.releasable_lists > 0;
        if (urgent || !releasable) && self.mem.has_pending_non_durable_commit() {
            // The last durable commit still needs the pages
            txn.make_earlier_commits_durable()?;
            txn = self.start_write()?;
            releasable = txn.pending_frees(1)?.releasable_lists > 0;
        }
        if !releasable {
            // A reader needs them. An empty commit would only use more pages.
            txn.abort()?;
            self.mem.allow_reclaiming_space();
            return Ok(());
        }
        match txn
            .commit_to_reclaim_space()
            .map_err(CommitError::into_storage_error)
        {
            // The transaction that follows may still fit
            Ok(()) | Err(StorageError::OutOfSpace) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    fn start_write(&self) -> Result<WriteTransaction, TransactionError> {
        Ok(self.writer().begin()?)
    }

    /// Begins the transaction of a compaction step, after other waiting writers.
    pub(crate) fn start_compaction_step(&self) -> Result<WriteTransaction, TransactionError> {
        Ok(self
            .writer()
            .begin_with(TransactionTracker::start_compaction_step)?)
    }

    pub(crate) fn writer(&self) -> Writer {
        Writer {
            mem: self.mem.clone(),
            transaction_tracker: self.transaction_tracker.clone(),
            blob_dedup_config: self.blob_dedup_config.clone(),
            cdc_config: self.cdc_config.clone(),
            history_retention: self.history_retention,
            observer: Arc::clone(&self.observer),
            #[cfg(feature = "metrics")]
            db_metrics: Arc::clone(&self.db_metrics),
            loss_window: self.loss_window.clone(),
        }
    }

    /// Makes all commits durable that are not durable yet, such as those with
    /// [`Durability::None`](crate::Durability::None) or within a loss window.
    /// Returns whether there were any. If not, this does not access the storage.
    ///
    /// Like [`Self::begin_write`], this waits for an open write transaction to end.
    /// On `no_std` it fails with [`StorageError::LockTimeout`] if that takes too long.
    ///
    /// If this failed in the background before, and no write has returned that error
    /// yet, this returns it without trying again.
    ///
    /// Dropping the database does this too, but cannot return an error.
    pub fn make_durable(&self) -> Result<bool> {
        if let Some(loss_window) = &self.loss_window {
            loss_window.report_error()?;
        }
        self.writer().make_durable()
    }

    /// Whether [`Self::make_durable`] has to be called now in order to keep the
    /// loss window, see [`Builder::set_max_loss_window_with_clock`]. This is the
    /// case once the oldest commit that is not durable is half as old as the window.
    ///
    /// Always `false` without a loss window.
    pub fn is_durability_due(&self) -> bool {
        self.loss_window
            .as_ref()
            .is_some_and(|loss_window| loss_window.is_due())
    }

    /// Which commits a power cut would undo now, and whether the loss window was
    /// kept so far. `None` without a loss window.
    pub fn loss_window_status(&self) -> Option<LossWindowStatus> {
        self.loss_window
            .as_ref()
            .map(|loss_window| loss_window.status())
    }

    fn start_loss_window(mut self, window: Duration, clock: LossWindowClock) -> Result<Self> {
        let loss_window = Arc::new(LossWindow::new(window, clock)?);
        self.loss_window = Some(loss_window.clone());
        #[cfg(feature = "std")]
        if matches!(clock, LossWindowClock::Background) {
            self.background = Some(Background::start(loss_window, self.writer())?);
        }
        Ok(self)
    }

    /// Calls `f` while nothing else uses the database.
    fn with_background_paused<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        #[cfg(feature = "std")]
        if let Some(background) = &self.background {
            background.pause(&self.transaction_tracker);
        }
        // After a panic the thread has to go on, too
        #[cfg(feature = "std")]
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(self)));
        #[cfg(not(feature = "std"))]
        let result = f(self);
        // An integrity check may have undone them
        if let Some(loss_window) = &self.loss_window
            && !self.mem.has_pending_non_durable_commit()
        {
            loss_window.forget_pending();
        }
        #[cfg(feature = "std")]
        if let Some(background) = &self.background {
            background.resume(self.writer());
        }
        #[cfg(feature = "std")]
        let result = result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        result
    }

    /// Returns the observer registered with this database.
    pub fn observer(&self) -> &ObserverRef {
        &self.observer
    }

    /// Returns the database metrics counters.
    #[cfg(feature = "metrics")]
    pub fn metrics(&self) -> &DbMetrics {
        &self.db_metrics
    }

    /// Begin a read transaction at a specific historical transaction ID.
    ///
    /// The database must have been opened with `set_history_retention()` > 0 and the
    /// requested transaction must still be within the retention window.
    ///
    /// Returns a [`ReadTransaction`] that sees the user-table state as of the
    /// requested commit.
    pub fn begin_read_at(&self, transaction_id: u64) -> Result<ReadTransaction, TransactionError> {
        // Pin the snapshot's history hold BEFORE walking its `user_root`.
        // Without this, retention pruning could `deallocate_history_hold`
        // for `transaction_id` during the read, allowing
        // `oldest_live_read_transaction` to advance past `transaction_id`
        // and `process_freed_pages` to reclaim pages reachable from the
        // historical user tree -- the same id/root mismatch class fixed
        // for `verify_integrity` and the integrity scanner. The pin must
        // be allocated against the snapshot's id (T_history), not against
        // `last_committed_id` which may be much newer and would not satisfy
        // the invariant `registered_id <= walked_tree_id`.
        let guard = self
            .allocate_historical_read_transaction(transaction_id)
            .map_err(TransactionError::Storage)?
            .ok_or(TransactionError::Storage(
                StorageError::HistorySnapshotNotFound(transaction_id),
            ))?;
        let lookup_txn = self.begin_read()?;
        let snapshot = lookup_txn
            .get_history_snapshot_ro(transaction_id)
            .map_err(TransactionError::Storage)?
            .ok_or(TransactionError::Storage(
                StorageError::HistorySnapshotNotFound(transaction_id),
            ))?;
        let user_root = snapshot.user_root();
        drop(lookup_txn);
        ReadTransaction::new_historical(
            self.mem.clone(),
            guard,
            user_root,
            Arc::clone(&self.observer),
            #[cfg(feature = "metrics")]
            Arc::clone(&self.db_metrics),
        )
    }

    /// Begin a read transaction at the latest snapshot whose timestamp is <= the given
    /// epoch-millisecond value.
    ///
    /// Requires the `std` feature (timestamps are only recorded with `std`).
    #[cfg(feature = "std")]
    pub fn begin_read_at_time(
        &self,
        timestamp_ms: u64,
    ) -> Result<ReadTransaction, TransactionError> {
        // Bounded retry: the candidate snapshot picked by the in-flight
        // lookup may be evicted by retention pruning between the scan and
        // the pin. After a few collisions, return HistorySnapshotNotFound.
        for _ in 0..3 {
            let lookup_txn = self.begin_read()?;
            let ids = lookup_txn
                .list_history_snapshot_ids_ro()
                .map_err(TransactionError::Storage)?;
            let mut best: Option<(u64, Option<BtreeHeader>)> = None;
            for id in ids {
                if let Some(snap) = lookup_txn
                    .get_history_snapshot_ro(id)
                    .map_err(TransactionError::Storage)?
                    && snap.timestamp_ms() <= timestamp_ms
                {
                    best = Some((id, snap.user_root()));
                }
            }
            drop(lookup_txn);
            let Some((best_id, best_root)) = best else {
                return Err(TransactionError::Storage(
                    StorageError::HistorySnapshotNotFound(timestamp_ms),
                ));
            };
            // Pin the chosen snapshot's history hold under the tracker
            // lock. If the snapshot was already evicted in the gap,
            // try_register returns None and we re-scan.
            if let Some(guard) = self
                .allocate_historical_read_transaction(best_id)
                .map_err(TransactionError::Storage)?
            {
                return ReadTransaction::new_historical(
                    self.mem.clone(),
                    guard,
                    best_root,
                    Arc::clone(&self.observer),
                    #[cfg(feature = "metrics")]
                    Arc::clone(&self.db_metrics),
                );
            }
        }
        Err(TransactionError::Storage(
            StorageError::HistorySnapshotNotFound(timestamp_ms),
        ))
    }

    /// List all retained transaction snapshots.
    ///
    /// Returns entries ordered by transaction ID (ascending).
    pub fn transaction_history(&self) -> Result<Vec<TransactionInfo>, TransactionError> {
        let lookup_txn = self.begin_read()?;
        let ids = lookup_txn
            .list_history_snapshot_ids_ro()
            .map_err(TransactionError::Storage)?;
        let mut result = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(snap) = lookup_txn
                .get_history_snapshot_ro(id)
                .map_err(TransactionError::Storage)?
            {
                result.push(TransactionInfo {
                    transaction_id: id,
                    timestamp_ms: snap.timestamp_ms(),
                });
            }
        }
        Ok(result)
    }

    /// Submit a write batch to the group commit pipeline.
    ///
    /// Multiple concurrent callers will have their batches combined into a single
    /// write transaction with a single fsync, amortizing the durability cost across
    /// all participants.
    ///
    /// The batch closure receives a `&WriteTransaction` and performs all desired
    /// mutations (open tables, insert, remove, etc.). Do not call `commit()` or
    /// `abort()` within the closure -- the group committer manages the transaction
    /// lifecycle.
    ///
    /// If any batch in a group fails or panics, the entire group is rolled back. That
    /// batch receives its specific error; all others receive `GroupCommitError::PeerFailed`
    /// and may retry.
    #[cfg(feature = "std")]
    pub fn submit_write_batch(&self, batch: WriteBatch) -> Result<(), GroupCommitError> {
        let (should_lead, result_rx) = self.group_committer.enqueue(batch)?;

        if should_lead {
            // An observer or a storage backend could panic
            let run = std::panic::AssertUnwindSafe(|| self.run_group_commit());
            if let Err(panic) = std::panic::catch_unwind(run) {
                self.group_committer.abandon_leadership();
                std::panic::resume_unwind(panic);
            }
        }

        // There is no result if the leader panicked while it had this batch
        result_rx
            .recv()
            .unwrap_or(Err(GroupCommitError::PeerFailed))
    }

    #[cfg(feature = "std")]
    fn run_group_commit(&self) {
        // Initial drain -- the leader's own batch (and any that arrived concurrently)
        // are already in the pending queue.
        let Ok(mut batches) = self.group_committer.drain_pending() else {
            // Mutex poisoned -- relinquish leadership (best-effort).
            let _ = self.group_committer.finish_leader();
            return;
        };

        loop {
            if batches.is_empty() {
                // Nothing to process -- atomically relinquish leadership.
                // finish_leader returns any batches that arrived between our
                // last drain and now, preventing orphaned batches.
                match self.group_committer.finish_leader() {
                    Ok(remaining) if remaining.is_empty() => return,
                    Ok(remaining) => {
                        batches = remaining;
                        continue;
                    }
                    Err(_) => return,
                }
            }

            // The caller of `submit_write_batch` relies on this being durable, and
            // a batch could not ask for it
            let txn = self.begin_write().and_then(|mut txn| {
                txn.set_durability(Durability::Immediate)
                    .map_err(|error| StorageError::Internal(error.to_string()))?;
                Ok(txn)
            });
            let txn = match txn {
                Ok(txn) => txn,
                Err(e) => {
                    let msg = e.into_storage_error().to_string();
                    for b in batches {
                        let _ = b.result_tx.send(Err(GroupCommitError::TransactionFailed(
                            StorageError::Corrupted(msg.clone()),
                        )));
                    }
                    // Must NOT return unconditionally here. `finish_leader`
                    // deliberately retains leadership whenever it hands work
                    // back, so returning while it still holds batches strands
                    // `active_leader = true` forever: every later
                    // `submit_write_batch` enqueues as a follower and blocks on
                    // `recv()` waiting for a leader that can never exist.
                    // Keep looping so the newly arrived batches are failed too,
                    // and leadership is only released once the queue drains.
                    match self.group_committer.finish_leader() {
                        Ok(remaining) if remaining.is_empty() => return,
                        Ok(remaining) => {
                            batches = remaining;
                            continue;
                        }
                        // Mutex poisoned -- finish_leader cannot succeed either,
                        // so there is nothing further we can do.
                        Err(_) => return,
                    }
                }
            };

            let mut senders = Vec::with_capacity(batches.len());
            let mut failed = false;

            for pending in batches {
                if failed {
                    let _ = pending.result_tx.send(Err(GroupCommitError::PeerFailed));
                    continue;
                }

                match pending.batch.apply(&txn) {
                    Ok(()) => {
                        senders.push(pending.result_tx);
                    }
                    Err(e) => {
                        failed = true;
                        let _ = pending.result_tx.send(Err(e));
                        for tx in senders.drain(..) {
                            let _ = tx.send(Err(GroupCommitError::PeerFailed));
                        }
                    }
                }
            }

            if failed {
                let _ = txn.abort();
                // Re-drain: new batches may have arrived while we were processing.
                let Ok(b) = self.group_committer.drain_pending() else {
                    let _ = self.group_committer.finish_leader();
                    return;
                };
                batches = b;
                continue;
            }

            match txn.commit() {
                Ok(()) => {
                    for tx in senders {
                        let _ = tx.send(Ok(()));
                    }
                }
                Err(e) => {
                    let msg = e.into_storage_error().to_string();
                    for tx in senders {
                        let _ = tx.send(Err(GroupCommitError::CommitFailed(
                            StorageError::Corrupted(msg.clone()),
                        )));
                    }
                }
            }

            // Check for batches that arrived while we were committing.
            let Ok(b) = self.group_committer.drain_pending() else {
                let _ = self.group_committer.finish_leader();
                return;
            };
            batches = b;
        }
    }

    fn ensure_allocator_state_table_and_trim(&self) -> Result<(), Error> {
        // Make a new quick-repair commit to update the allocator state table
        #[cfg(feature = "logging")]
        debug!("Writing allocator state table");
        self.begin_write()?.save_allocator_state()?;
        Ok(())
    }
}

impl Drop for Database {
    fn drop(&mut self) {
        #[cfg(feature = "std")]
        self.group_committer.shutdown();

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

        // This does not wait for a write transaction. When panicking, it is the
        // last opportunity to make commits durable.
        #[cfg(feature = "std")]
        if let Some(background) = &mut self.background {
            background.stop(&self.transaction_tracker, is_panicking);
        }

        if !is_panicking && (self.transaction_tracker).close_after_own_write(|| self.writer()) {
            return;
        }

        if !is_panicking && self.ensure_allocator_state_table_and_trim().is_err() {
            #[cfg(feature = "logging")]
            warn!("Failed to write allocator state table. Repair may be required at restart.");
        }

        if self.mem.close().is_err() {
            #[cfg(feature = "logging")]
            warn!("Failed to flush database file. Repair may be required at restart.");
        }
    }
}

/// Progress report from a blob compaction step.
#[derive(Debug, Clone, Copy)]
pub struct BlobCompactionProgress {
    /// Number of blobs relocated so far.
    pub blobs_relocated: u64,
    /// Total live bytes relocated so far.
    pub live_bytes: u64,
    /// Which phase just completed (1 = append, 2 = shift+truncate).
    pub phase: u8,
    /// Whether blob compaction is complete.
    pub complete: bool,
}

/// Handle for online blob compaction that allows concurrent readers between
/// phases.
///
/// Created by [`Database::start_blob_compaction()`]. The compaction runs in
/// two phases:
/// 1. **Append**: Live blobs are appended after the current region end (crash-safe).
/// 2. **Shift + truncate**: Data is shifted to region start and the file is truncated.
///
/// Between phases, read transactions can proceed normally.
/// Use [`run()`](Self::run) for a simple all-at-once call.
pub struct BlobCompactionHandle<'db> {
    db: &'db Database,
    stats: BlobStats,
    phase: u8,
    blobs_relocated: u64,
    live_bytes: u64,
}

impl BlobCompactionHandle<'_> {
    /// Performs one phase of blob compaction.
    ///
    /// Call repeatedly until `complete` is `true`. Each call acquires and
    /// releases a write transaction, allowing readers in between.
    pub fn step(&mut self) -> core::result::Result<BlobCompactionProgress, CompactionError> {
        if self.phase == 0 {
            // Phase 1: Append live blobs after current region end
            let mut txn = self.db.begin_write().map_err(|e| e.into_storage_error())?;
            let result = txn.compact_blobs_pass(false);
            match result {
                Ok((relocated, live_size)) => {
                    txn.set_two_phase_commit(true);
                    txn.commit().map_err(|e| e.into_storage_error())?;
                    self.blobs_relocated = relocated;
                    self.live_bytes = live_size;
                    self.phase = 1;
                    Ok(BlobCompactionProgress {
                        blobs_relocated: relocated,
                        live_bytes: live_size,
                        phase: 1,
                        complete: false,
                    })
                }
                Err(e) => {
                    txn.abort().map_err(CompactionError::Storage)?;
                    Err(CompactionError::Storage(e))
                }
            }
        } else if self.phase == 1 {
            // Phase 2: Shift data to region start
            let mut txn = self.db.begin_write().map_err(|e| e.into_storage_error())?;
            let result = txn.compact_blobs_pass(true);
            match result {
                Ok(_) => {
                    txn.set_two_phase_commit(true);
                    txn.commit().map_err(|e| e.into_storage_error())?;
                }
                Err(e) => {
                    txn.abort().map_err(CompactionError::Storage)?;
                    return Err(CompactionError::Storage(e));
                }
            }

            // With chunked B-tree blob storage, no separate file region to truncate.

            self.phase = 2;
            Ok(BlobCompactionProgress {
                blobs_relocated: self.blobs_relocated,
                live_bytes: self.live_bytes,
                phase: 2,
                complete: true,
            })
        } else {
            // Already complete
            Ok(BlobCompactionProgress {
                blobs_relocated: self.blobs_relocated,
                live_bytes: self.live_bytes,
                phase: 2,
                complete: true,
            })
        }
    }

    /// Runs both phases to completion, returning a compaction report.
    pub fn run(&mut self) -> core::result::Result<BlobCompactionReport, CompactionError> {
        loop {
            let progress = self.step()?;
            if progress.complete {
                let bytes_reclaimed = self.stats.region_bytes.saturating_sub(self.live_bytes);
                return Ok(BlobCompactionReport {
                    blobs_relocated: self.blobs_relocated,
                    live_bytes: self.live_bytes,
                    bytes_reclaimed,
                    was_noop: false,
                });
            }
        }
    }
}

pub struct RepairSession {
    progress: f64,
    aborted: bool,
}

impl RepairSession {
    pub(crate) fn new(progress: f64) -> Self {
        Self {
            progress,
            aborted: false,
        }
    }

    pub(crate) fn aborted(&self) -> bool {
        self.aborted
    }

    /// Abort the repair process. The coorresponding call to [`Builder::open`] or [`Builder::create`] will return an error
    pub fn abort(&mut self) {
        self.aborted = true;
    }

    /// Returns an estimate of the repair progress in the range [0.0, 1.0). At 1.0 the repair is complete.
    pub fn progress(&self) -> f64 {
        self.progress
    }
}

/// Controls inline checksum verification during B-tree reads.
///
/// shodh-redb stores XXH3-128 checksums in a merkle-tree structure -- each
/// parent branch contains the expected checksum for every child page, and
/// the root page checksum lives in `BtreeHeader`. This enum controls
/// whether (and how often) those checksums are verified on the read path.
///
/// # Modes
///
/// | Mode | Overhead | Use case |
/// |------|----------|----------|
/// | `None` | 0 | Trusted storage, maximum throughput |
/// | `Sampled { rate }` | ~rate x 5 % | Edge devices, cheap flash |
/// | `Full` | ~5 % | Safety-critical, after detected corruption |
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReadVerification {
    /// No verification on reads (current default behavior).
    None,
    /// Verify a random fraction of page reads. `rate` is clamped to `[0.0, 1.0]`.
    Sampled { rate: f32 },
    /// Verify every page read.
    Full,
}

impl Default for ReadVerification {
    fn default() -> Self {
        Self::None
    }
}

/// Action to take when a read verification failure is detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadVerificationAction {
    /// Return a `StorageError::Corrupted` to the caller.
    ReturnError,
    /// Log/record the corruption but allow the read to proceed.
    Continue,
}

/// Callback signature for read verification failures.
///
/// Receives the internal page number (as `u64`) that failed checksum verification.
/// Returns the action the database should take.
/// Callback invoked when a page is selected for read verification.
///
/// On targets without atomic CAS (`thumbv6m` / Cortex-M0+) `Arc` comes from
/// `portable-atomic-util`, which cannot coerce `Arc<Concrete>` to
/// `Arc<dyn Trait>` on stable Rust, so this degrades to a plain function
/// pointer. Closures capturing state cannot be registered on those targets.
#[cfg(target_has_atomic = "ptr")]
pub type ReadVerificationCallback = dyn Fn(u64) -> ReadVerificationAction + Send + Sync + 'static;
#[cfg(not(target_has_atomic = "ptr"))]
pub type ReadVerificationCallback = fn(u64) -> ReadVerificationAction;

/// Configuration builder of a redb [Database].
pub struct Builder {
    page_size: usize,
    region_size: Option<u64>,
    read_cache_size_bytes: usize,
    write_cache_size_bytes: usize,
    compression: CompressionConfig,
    repair_callback: Box<dyn Fn(&mut RepairSession)>,
    blob_dedup_config: BlobDedupConfig,
    memory_budget: Option<usize>,
    cdc_config: CdcConfig,
    history_retention: u64,
    read_verification: ReadVerification,
    read_verification_callback: Option<Arc<ReadVerificationCallback>>,
    observer: Option<ObserverRef>,
    blob_compaction_policy: BlobCompactionPolicy,
    loss_window: Option<(Duration, LossWindowClock)>,
}

impl Builder {
    /// Construct a new [Builder] with sensible defaults.
    ///
    /// ## Defaults
    ///
    /// - `cache_size_bytes`: 25% of physical RAM, clamped to \[16 MiB, 1 GiB\].
    ///   Falls back to 1 GiB if memory detection fails, or 0 on `no_std`.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let mut result = Self {
            // Default to 4k pages. Benchmarking showed that this was a good default on all platforms,
            // including MacOS with 16k pages. Therefore, users are not allowed to configure it at the moment.
            // It is part of the file format, so can be enabled in the future.
            page_size: PAGE_SIZE,
            region_size: DEFAULT_REGION_SIZE,
            read_cache_size_bytes: 0,
            write_cache_size_bytes: 0,
            compression: CompressionConfig::None,
            repair_callback: Box::new(|_| {}),
            blob_dedup_config: BlobDedupConfig::default(),
            memory_budget: None,
            cdc_config: CdcConfig::default(),
            history_retention: 0,
            read_verification: ReadVerification::None,
            read_verification_callback: None,
            observer: None,
            blob_compaction_policy: BlobCompactionPolicy::default(),
            loss_window: None,
        };

        result.set_cache_size(Self::default_cache_size());
        result
    }

    /// Compute system-aware default cache size.
    ///
    /// On `std` targets, uses 25% of physical RAM, clamped to
    /// \[16 MiB, 1 GiB\]. On `no_std` targets, returns a 1 MiB budget.
    ///
    /// The two defaults point in opposite directions on purpose. Failing to
    /// measure a `std` host means assuming it has memory to spare, so the
    /// fallback there is the maximum. A `no_std` target cannot be measured at
    /// all and is assumed to be small, so its default must be the minimum --
    /// see `NO_STD_DEFAULT_CACHE_SIZE` for why a large budget is not merely
    /// wasteful there but disables eviction outright.
    fn default_cache_size() -> usize {
        #[cfg(feature = "std")]
        {
            Self::detect_system_cache_size()
        }
        #[cfg(not(feature = "std"))]
        {
            NO_STD_DEFAULT_CACHE_SIZE
        }
    }

    #[cfg(feature = "std")]
    fn detect_system_cache_size() -> usize {
        match Self::total_physical_memory() {
            Some(bytes) => (bytes / 4).clamp(STD_MIN_CACHE_SIZE, STD_MAX_CACHE_SIZE),
            None => STD_MAX_CACHE_SIZE,
        }
    }

    #[cfg(feature = "std")]
    fn total_physical_memory() -> Option<usize> {
        #[cfg(target_os = "linux")]
        {
            // sysconf constants from POSIX / glibc
            const _SC_PHYS_PAGES: core::ffi::c_int = 85;
            const _SC_PAGESIZE: core::ffi::c_int = 30;
            unsafe extern "C" {
                fn sysconf(name: core::ffi::c_int) -> core::ffi::c_long;
            }
            // SAFETY: sysconf is a POSIX-defined function; _SC_PHYS_PAGES and _SC_PAGESIZE
            // are standard constants. Both calls return -1 on error (handled below).
            let pages = unsafe { sysconf(_SC_PHYS_PAGES) };
            let page_size = unsafe { sysconf(_SC_PAGESIZE) };
            if pages > 0 && page_size > 0 {
                // Values are positive (checked above) and physical page counts fit in usize.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                Some((pages as usize).saturating_mul(page_size as usize))
            } else {
                None
            }
        }
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const core::ffi::c_char,
                    oldp: *mut core::ffi::c_void,
                    oldlenp: *mut usize,
                    newp: *mut core::ffi::c_void,
                    newlen: usize,
                ) -> core::ffi::c_int;
            }
            let mut size: u64 = 0;
            let mut len = core::mem::size_of::<u64>();
            let name = b"hw.memsize\0";
            // SAFETY: sysctlbyname with a valid null-terminated name and a properly sized
            // output buffer. The kernel writes exactly 8 bytes on success.
            let ret = unsafe {
                sysctlbyname(
                    name.as_ptr() as *const _,
                    &mut size as *mut u64 as *mut _,
                    &mut len,
                    core::ptr::null_mut(),
                    0,
                )
            };
            if ret == 0 {
                // On 32-bit targets, clamp to usize::MAX; the cache clamp handles the rest.
                #[allow(clippy::cast_possible_truncation)]
                Some(size.min(usize::MAX as u64) as usize)
            } else {
                None
            }
        }
        #[cfg(target_os = "windows")]
        {
            #[repr(C)]
            struct MemoryStatusEx {
                dw_length: u32,
                dw_memory_load: u32,
                ull_total_phys: u64,
                ull_avail_phys: u64,
                ull_total_page_file: u64,
                ull_avail_page_file: u64,
                ull_total_virtual: u64,
                ull_avail_virtual: u64,
                ull_avail_extended_virtual: u64,
            }
            unsafe extern "system" {
                fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
            }
            let mut status = MemoryStatusEx {
                // MemoryStatusEx is repr(C): 2xu32 + 7xu64 = 64 bytes, fits in u32.
                #[allow(clippy::cast_possible_truncation)]
                dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
                dw_memory_load: 0,
                ull_total_phys: 0,
                ull_avail_phys: 0,
                ull_total_page_file: 0,
                ull_avail_page_file: 0,
                ull_total_virtual: 0,
                ull_avail_virtual: 0,
                ull_avail_extended_virtual: 0,
            };
            // SAFETY: GlobalMemoryStatusEx is a stable Win32 API. The struct is properly
            // initialized with dw_length set to the correct size.
            let ret = unsafe { GlobalMemoryStatusEx(core::ptr::addr_of_mut!(status)) };
            if ret != 0 {
                // On 32-bit targets, clamp to usize::MAX (4 GiB) -- the cache clamp
                // will bring it down to 1 GiB anyway.
                let total = status.ull_total_phys;
                #[allow(clippy::cast_possible_truncation)]
                Some(total.min(usize::MAX as u64) as usize)
            } else {
                None
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            None
        }
    }

    /// Set a callback which will be invoked periodically in the event that the database file needs
    /// to be repaired.
    ///
    /// The [`RepairSession`] argument can be used to control the repair process.
    ///
    /// If the database file needs repair, the callback will be invoked at least once.
    /// There is no upper limit on the number of times it may be called.
    pub fn set_repair_callback(
        &mut self,
        callback: impl Fn(&mut RepairSession) + 'static,
    ) -> &mut Self {
        self.repair_callback = Box::new(callback);
        self
    }

    /// Register an observer for database lifecycle events.
    ///
    /// The observer receives synchronous callbacks on the committing/reading
    /// thread. Implementations must not block, panic, or perform fallible I/O.
    ///
    /// See [`DatabaseObserver`] for the full list of events.
    ///
    /// # Availability
    ///
    /// Not available on targets without atomic compare-and-swap (`thumbv6m` /
    /// Cortex-M0+, including the RP2040). Registering an arbitrary observer
    /// requires `Arc<dyn DatabaseObserver>`, and `portable-atomic-util`'s
    /// `Arc` cannot perform that unsized coercion on stable Rust. On those
    /// targets observation is compiled out entirely.
    #[cfg(target_has_atomic = "ptr")]
    pub fn set_observer(&mut self, observer: impl DatabaseObserver) -> &mut Self {
        self.observer = Some(Arc::new(observer));
        self
    }

    /// Limit how much a power cut can undo to the commits of the last `window`,
    /// without syncing every commit.
    ///
    /// Commits then return before they are durable. A background thread makes them
    /// durable together, also if no more commits follow. A power cut can only undo
    /// the newest commits: what is left is always the state after one of them, with
    /// everything that was committed before it.
    ///
    /// The age of a commit counts from when [`WriteTransaction::commit`] is called.
    /// The thread begins to make commits durable when the oldest is half as old as
    /// the window, which leaves the other half for the sync. **This can fail to keep
    /// the window** if one write transaction stays open for longer than that, since
    /// syncing has to wait for it, or if the storage takes longer. The first commit
    /// after that is durable itself, and [`Database::loss_window_status`] reports it.
    ///
    /// These commits are still durable when they return:
    /// * with [`WriteTransaction::set_durability`] and `Durability::Immediate`
    /// * with two-phase commit, quick-repair, or if they create or delete a persistent
    ///   savepoint
    /// * [`Database::submit_write_batch`], as well as compaction
    ///
    /// All other commits are covered by the window, including `Durability::None`.
    ///
    /// Other writers can continue during most of the sync, unless it lasts until 3/4 of
    /// the window. Then the next commit syncs too, and they have to wait.
    ///
    /// If making commits durable fails in the background, the next
    /// [`Database::begin_write`] returns the error, and
    /// [`Database::loss_window_status`] keeps it. As always, the database has to be
    /// reopened after an I/O error, and is then back at the last durable commit.
    ///
    /// With [`Self::set_history_retention`], there is only one snapshot for all
    /// commits that become durable together. Databases that are opened read-only
    /// ignore the window.
    ///
    /// Opening fails if `window` is zero, or if threads are not supported, as on
    /// WebAssembly. Use [`Self::set_max_loss_window_with_clock`] there.
    #[cfg(feature = "std")]
    pub fn set_max_loss_window(&mut self, window: Duration) -> &mut Self {
        self.loss_window = Some((window, LossWindowClock::Background));
        self
    }

    /// Like `set_max_loss_window`, but without a background thread, and therefore
    /// also for `no_std`.
    ///
    /// `clock` returns the time since any fixed moment, such as the start of the
    /// device. It must never go backwards.
    ///
    /// **The application has to call [`Database::make_durable`] when
    /// [`Database::is_durability_due`] returns `true`.** To keep the window, ask at
    /// least every quarter of it, which leaves another quarter for the sync. A commit
    /// that is due does it by itself, but the last commits before a pause would
    /// otherwise stay volatile.
    ///
    /// ```
    /// # use shodh_redb::{Builder, StorageError};
    /// # use shodh_redb::backends::InMemoryBackend;
    /// # use std::time::Duration;
    /// # fn uptime() -> Duration { Duration::from_secs(1) }
    /// # fn main() -> Result<(), shodh_redb::Error> {
    /// let db = Builder::new()
    ///     .set_max_loss_window_with_clock(Duration::from_secs(1), uptime)
    ///     .create_with_backend(InMemoryBackend::new())?;
    /// // In the main loop:
    /// if db.is_durability_due() {
    ///     db.make_durable()?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_max_loss_window_with_clock(
        &mut self,
        window: Duration,
        clock: fn() -> Duration,
    ) -> &mut Self {
        self.loss_window = Some((window, LossWindowClock::Custom(clock)));
        self
    }

    fn start_loss_window(&self, db: Database) -> Result<Database, DatabaseError> {
        match self.loss_window {
            Some((window, clock)) => Ok(db.start_loss_window(window, clock)?),
            None => Ok(db),
        }
    }

    /// Set the advisory policy used by
    /// [`Database::should_compact_blobs()`](crate::Database::should_compact_blobs).
    ///
    /// This only affects the advisory recommendation; the database never
    /// auto-compacts blobs.
    #[deprecated(
        since = "0.6.0",
        note = "the policy is compared against dead_bytes and fragmentation_ratio, both structurally zero, so it can never trigger."
    )]
    pub fn set_blob_compaction_policy(&mut self, policy: BlobCompactionPolicy) -> &mut Self {
        self.blob_compaction_policy = policy;
        self
    }

    /// Set the internal page size of the database
    ///
    /// Valid values are powers of two, greater than or equal to 512
    ///
    /// ## Defaults
    ///
    /// Default to 4 Kib pages.
    #[cfg(any(fuzzing, test))]
    pub fn set_page_size(&mut self, size: usize) -> &mut Self {
        assert!(size.is_power_of_two());
        self.page_size = std::cmp::max(size, 512);
        self
    }

    /// Set the amount of memory (in bytes) used for caching data
    ///
    /// The budget is enforced dynamically: when total cache usage exceeds `bytes`,
    /// cross-stripe eviction reclaims read-cache entries. The initial partition is
    /// 90% read / 10% write, but the write buffer can temporarily borrow from the
    /// read partition under pressure.
    pub fn set_cache_size(&mut self, bytes: usize) -> &mut Self {
        self.read_cache_size_bytes = bytes / 10 * 9;
        self.write_cache_size_bytes = bytes / 10;
        self.memory_budget = Some(bytes);
        self
    }

    /// Set a hard memory budget (in bytes) for the database.
    ///
    /// The budget is partitioned as follows:
    /// - 70% for the read cache
    /// - 20% for the write buffer
    /// - 10% reserved for internal overhead
    ///
    /// When the budget is set, the database will:
    /// - Perform cross-stripe cache eviction when memory pressure is high
    /// - Auto-flush the write buffer before it exceeds its partition
    /// - Skip caching read results when total usage exceeds the budget
    ///
    /// This overrides any prior call to [`set_cache_size`](Self::set_cache_size).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let db = Database::builder()
    ///     .set_memory_budget(50 * 1024 * 1024)  // 50 MiB hard cap
    ///     .create("constrained.redb")?;
    /// ```
    pub fn set_memory_budget(&mut self, bytes: usize) -> &mut Self {
        assert!(
            bytes >= 16384,
            "Memory budget must be at least 16 KiB (got {bytes} bytes). \
             Budgets below 4 page sizes cannot cache any data."
        );
        self.memory_budget = Some(bytes);
        self.read_cache_size_bytes = bytes / 100 * 70;
        self.write_cache_size_bytes = bytes / 100 * 20;
        self
    }

    /// Set the region size (in bytes) for a newly created database.
    ///
    /// The file is divided into regions, and the allocator keeps free-space
    /// bitmaps in memory for each one, sized by the region's capacity rather
    /// than by how much of it is in use. The region size therefore sets the
    /// minimum heap an open database needs: roughly 260 KiB per region at
    /// 4 GiB, including one contiguous 128 KiB allocation, but only about 1 KiB
    /// per region at 16 MiB.
    ///
    /// The trade-off is value size. A key-value pair has to fit inside one
    /// region with two pages to spare, and a key, or a multimap value, inside a
    /// quarter of one. Inserting anything larger fails with
    /// [`StorageError::ValueTooLarge`] and leaves the transaction usable.
    ///
    /// The size is recorded in the file at creation. Opening an existing
    /// database always uses the recorded size, and this setting is ignored.
    ///
    /// ## Valid values
    ///
    /// A power of two, at least one page. Sizes above 4 GiB are treated as
    /// 4 GiB. Any other value makes creating or opening the database fail with
    /// [`StorageError::InvalidConfiguration`].
    ///
    /// ## Defaults
    ///
    /// 4 GiB, or 16 MiB on `no_std`.
    pub fn set_region_size(&mut self, size: u64) -> &mut Self {
        self.region_size = Some(size);
        self
    }

    /// Set the page compression algorithm.
    ///
    /// When creating a new database, pages will be compressed using this algorithm
    /// before writing to disk. When opening an existing database, the compression
    /// setting stored in the database header takes precedence.
    ///
    /// Requires the corresponding feature flag (`compression_lz4` or `compression_zstd`).
    pub fn set_compression(&mut self, compression: CompressionConfig) -> &mut Self {
        self.compression = compression;
        self
    }

    /// Enable or disable content-addressable blob deduplication using SHA-256.
    ///
    /// When enabled, identical blobs are stored once with reference counting.
    /// Disabled by default.
    pub fn set_blob_dedup(&mut self, enabled: bool) -> &mut Self {
        self.blob_dedup_config.enabled = enabled;
        self
    }

    /// Set the minimum blob size (bytes) for dedup consideration.
    ///
    /// Blobs smaller than this threshold skip SHA-256 computation and are
    /// always stored as separate copies. Default: 4096 bytes.
    pub fn set_blob_dedup_min_size(&mut self, min_size: usize) -> &mut Self {
        self.blob_dedup_config.min_size = min_size;
        self
    }

    /// Enable Change Data Capture (CDC) with the given configuration.
    ///
    /// When enabled, all table mutations (insert, update, delete) are recorded
    /// in an internal log that can be polled via
    /// [`ReadTransaction::read_cdc_since()`](crate::ReadTransaction::read_cdc_since).
    /// Applying them in this order to a copy keeps its rows the same. Deleting or renaming a
    /// table and restoring a savepoint are recorded as changes of all rows that this affects:
    /// a renamed table as rows deleted from the old name and inserted with the new one. Tables
    /// without rows are not recorded, and neither are blobs and vector indexes.
    /// When disabled (the default), CDC has zero overhead.
    pub fn set_cdc(&mut self, config: CdcConfig) -> &mut Self {
        self.cdc_config = config;
        self
    }

    /// Set the number of committed transactions to retain for time-travel reads.
    ///
    /// When greater than zero, each durable commit saves a snapshot of the user-table
    /// root so that past states can be read via
    /// [`Database::begin_read_at()`] or [`Database::begin_read_at_time()`].
    /// Old snapshots beyond this limit are pruned automatically.
    ///
    /// On storage of [fixed capacity](crate::StorageBackend::capacity), there can be
    /// fewer. If a transaction has failed with [`StorageError::OutOfSpace`] because the
    /// snapshots keep old pages in use, and less than about a quarter of the storage is
    /// free, the next one first removes the older half of them, or more if that is not
    /// enough for a small insert.
    ///
    /// The default is `0` (disabled, zero overhead).
    pub fn set_history_retention(&mut self, max_snapshots: u64) -> &mut Self {
        self.history_retention = max_snapshots;
        self
    }

    /// Set the read verification mode.
    ///
    /// Controls whether B-tree page checksums are verified during reads.
    /// See [`ReadVerification`] for details on each mode.
    ///
    /// Default: [`ReadVerification::None`].
    pub fn set_read_verification(&mut self, mode: ReadVerification) -> &mut Self {
        self.read_verification = mode;
        self
    }

    /// Set a callback invoked when read verification detects a corrupted page.
    ///
    /// The callback receives the internal page number (as `u64`) that failed
    /// and returns a [`ReadVerificationAction`] controlling whether the read
    /// returns an error or continues.
    ///
    /// Without a callback, corrupted pages always return
    /// [`StorageError::Corrupted`].
    /// # Availability
    ///
    /// Not available on targets without atomic compare-and-swap (`thumbv6m` /
    /// Cortex-M0+). Registering a capturing closure requires `Arc<dyn Fn(..)>`,
    /// which `portable-atomic-util`'s `Arc` cannot express on stable Rust.
    #[cfg(target_has_atomic = "ptr")]
    pub fn set_read_verification_callback(
        &mut self,
        callback: impl Fn(u64) -> ReadVerificationAction + Send + Sync + 'static,
    ) -> &mut Self {
        self.read_verification_callback = Some(Arc::new(callback));
        self
    }

    /// Opens the specified file as a redb database.
    /// * if the file does not exist, or is an empty file, a new database will be initialized in it
    /// * if the file is a valid redb database, it will be opened
    /// * otherwise this function will return an error
    #[cfg(feature = "std")]
    pub fn create(&self, path: impl AsRef<Path>) -> Result<Database, DatabaseError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        Database::new(
            Box::new(FileBackend::new(file)?),
            true,
            self.page_size,
            self.region_size,
            self.read_cache_size_bytes,
            self.write_cache_size_bytes,
            &self.repair_callback,
            self.compression,
            self.blob_dedup_config.clone(),
            self.memory_budget,
            self.cdc_config.clone(),
            self.history_retention,
            self.read_verification,
            self.read_verification_callback.clone(),
            self.blob_compaction_policy,
            self.resolve_observer(),
            #[cfg(feature = "metrics")]
            Self::resolve_metrics(),
        )
        .and_then(|db| self.start_loss_window(db))
    }

    /// Opens an existing redb database.
    #[cfg(feature = "std")]
    pub fn open(&self, path: impl AsRef<Path>) -> Result<Database, DatabaseError> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;

        Database::new(
            Box::new(FileBackend::new(file)?),
            false,
            self.page_size,
            None,
            self.read_cache_size_bytes,
            self.write_cache_size_bytes,
            &self.repair_callback,
            self.compression,
            self.blob_dedup_config.clone(),
            self.memory_budget,
            self.cdc_config.clone(),
            self.history_retention,
            self.read_verification,
            self.read_verification_callback.clone(),
            self.blob_compaction_policy,
            self.resolve_observer(),
            #[cfg(feature = "metrics")]
            Self::resolve_metrics(),
        )
        .and_then(|db| self.start_loss_window(db))
    }

    /// Opens an existing redb database.
    ///
    /// If the file has been opened for writing (i.e. as a [`Database`]) [`DatabaseError::DatabaseAlreadyOpen`]
    /// will be returned on platforms which support file locks (macOS, Windows, Linux). On other platforms,
    /// the caller MUST avoid calling this method when the database is open for writing.
    #[cfg(feature = "std")]
    pub fn open_read_only(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<ReadOnlyDatabase, DatabaseError> {
        let file = OpenOptions::new().read(true).open(path)?;

        ReadOnlyDatabase::new(
            Box::new(FileBackend::new_internal(file, true)?),
            self.page_size,
            None,
            self.read_cache_size_bytes,
            self.compression,
            self.memory_budget,
            self.read_verification,
            self.read_verification_callback.clone(),
        )
    }

    /// Open an existing or create a new database in the given `file`.
    ///
    /// The file must be empty or contain a valid database.
    #[cfg(feature = "std")]
    pub fn create_file(&self, file: File) -> Result<Database, DatabaseError> {
        Database::new(
            Box::new(FileBackend::new(file)?),
            true,
            self.page_size,
            self.region_size,
            self.read_cache_size_bytes,
            self.write_cache_size_bytes,
            &self.repair_callback,
            self.compression,
            self.blob_dedup_config.clone(),
            self.memory_budget,
            self.cdc_config.clone(),
            self.history_retention,
            self.read_verification,
            self.read_verification_callback.clone(),
            self.blob_compaction_policy,
            self.resolve_observer(),
            #[cfg(feature = "metrics")]
            Self::resolve_metrics(),
        )
        .and_then(|db| self.start_loss_window(db))
    }

    /// Open an existing or create a new database with the given backend.
    pub fn create_with_backend(
        &self,
        backend: impl StorageBackend,
    ) -> Result<Database, DatabaseError> {
        Database::new(
            Box::new(backend),
            true,
            self.page_size,
            self.region_size,
            self.read_cache_size_bytes,
            self.write_cache_size_bytes,
            &self.repair_callback,
            self.compression,
            self.blob_dedup_config.clone(),
            self.memory_budget,
            self.cdc_config.clone(),
            self.history_retention,
            self.read_verification,
            self.read_verification_callback.clone(),
            self.blob_compaction_policy,
            self.resolve_observer(),
            #[cfg(feature = "metrics")]
            Self::resolve_metrics(),
        )
        .and_then(|db| self.start_loss_window(db))
    }

    fn resolve_observer(&self) -> ObserverRef {
        self.observer
            .as_ref()
            .map_or_else(default_observer, Arc::clone)
    }

    #[cfg(feature = "metrics")]
    fn resolve_metrics() -> Arc<DbMetrics> {
        Arc::new(DbMetrics::new())
    }
}

impl Debug for Database {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Database").finish()
    }
}

#[cfg(test)]
mod test {
    use crate::backends::FileBackend;
    use crate::error::BackendError;
    use crate::{
        CommitError, Database, DatabaseError, Durability, ReadableDatabase, ReadableTable,
        ReadableTableMetadata, StorageBackend, StorageError, TableDefinition, TransactionError,
        VerifyLevel,
    };
    use core::sync::atomic::Ordering;
    use portable_atomic::AtomicU64;
    use std::fs::File;
    use std::io::{ErrorKind, Read, Seek, SeekFrom};
    use std::sync::Arc;

    /// `set_cache_size` splits the budget 90/10 by integer division, so a
    /// default small enough to be safe must still leave both partitions able to
    /// hold at least one 4 KiB page. A budget that rounds the write partition
    /// to zero would be a different bug in the other direction.
    #[test]
    fn no_std_cache_default_partitions_into_usable_halves() {
        const PAGE: usize = 4096;
        let mut builder = Database::builder();
        builder.set_cache_size(super::NO_STD_DEFAULT_CACHE_SIZE);
        assert!(
            builder.read_cache_size_bytes >= PAGE,
            "read partition {} cannot hold a page",
            builder.read_cache_size_bytes
        );
        assert!(
            builder.write_cache_size_bytes >= PAGE,
            "write partition {} cannot hold a page",
            builder.write_cache_size_bytes
        );
    }

    #[derive(Debug)]
    struct FailingBackend {
        inner: FileBackend,
        countdown: Arc<AtomicU64>,
    }

    impl FailingBackend {
        fn new(backend: FileBackend, countdown: u64) -> Self {
            Self {
                inner: backend,
                countdown: Arc::new(AtomicU64::new(countdown)),
            }
        }

        fn check_countdown(&self) -> Result<(), BackendError> {
            if self.countdown.load(Ordering::SeqCst) == 0 {
                return Err(BackendError::from(std::io::Error::from(ErrorKind::Other)));
            }

            Ok(())
        }

        fn decrement_countdown(&self) -> Result<(), BackendError> {
            if self
                .countdown
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |x| {
                    if x > 0 { Some(x - 1) } else { None }
                })
                .is_err()
            {
                return Err(BackendError::from(std::io::Error::from(ErrorKind::Other)));
            }

            Ok(())
        }
    }

    impl StorageBackend for FailingBackend {
        fn len(&self) -> Result<u64, BackendError> {
            self.inner.len()
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
            self.check_countdown()?;
            self.inner.read(offset, out)
        }

        fn set_len(&self, len: u64) -> Result<(), BackendError> {
            self.inner.set_len(len)
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            self.check_countdown()?;
            self.inner.sync_data()
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
            self.decrement_countdown()?;
            self.inner.write(offset, data)
        }
    }

    #[test]
    fn crash_regression4() {
        let tmpfile = crate::create_tempfile();
        let (file, path) = tmpfile.into_parts();

        let backend = FailingBackend::new(FileBackend::new(file).unwrap(), 20);
        let db = Database::builder()
            .set_cache_size(12686)
            .set_page_size(8 * 1024)
            .set_region_size(32 * 4096)
            .create_with_backend(backend)
            .unwrap();

        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");

        let tx = db.begin_write().unwrap();
        let _savepoint = tx.ephemeral_savepoint().unwrap();
        let _persistent_savepoint = tx.persistent_savepoint().unwrap();
        tx.commit().unwrap();
        let tx = db.begin_write().unwrap();
        {
            let mut table = tx.open_table(table_def).unwrap();
            let _ = table.insert_reserve(118821, 360).unwrap();
        }
        let result = tx.commit();
        assert!(result.is_err());

        drop(db);
        Database::builder()
            .set_cache_size(1024 * 1024)
            .set_page_size(8 * 1024)
            .set_region_size(32 * 4096)
            .create(&path)
            .unwrap();
    }

    #[test]
    fn transient_io_error() {
        let tmpfile = crate::create_tempfile();
        let (file, path) = tmpfile.into_parts();

        let backend = FailingBackend::new(FileBackend::new(file).unwrap(), u64::MAX);
        let countdown = backend.countdown.clone();
        let db = Database::builder()
            .set_cache_size(0)
            .create_with_backend(backend)
            .unwrap();

        let table_def: TableDefinition<u64, u64> = TableDefinition::new("x");

        // Create some garbage
        let tx = db.begin_write().unwrap();
        {
            let mut table = tx.open_table(table_def).unwrap();
            table.insert(0, 0).unwrap();
        }
        tx.commit().unwrap();
        let tx = db.begin_write().unwrap();
        {
            let mut table = tx.open_table(table_def).unwrap();
            table.insert(0, 1).unwrap();
        }
        tx.commit().unwrap();

        let tx = db.begin_write().unwrap();
        // Cause an error in the commit
        countdown.store(0, Ordering::SeqCst);
        let result = tx.commit().err().unwrap();
        assert!(matches!(result, CommitError::Storage(StorageError::Io(_))));
        let result = db.begin_write().err().unwrap();
        assert!(matches!(
            result,
            TransactionError::Storage(StorageError::PreviousIo)
        ));
        // Simulate a transient error
        countdown.store(u64::MAX, Ordering::SeqCst);
        drop(db);

        // Check that recovery flag is set, even though the error has "cleared"
        let mut file = File::open(&path).unwrap();
        file.seek(SeekFrom::Start(9)).unwrap();
        let mut god_byte = vec![0u8];
        assert_eq!(file.read(&mut god_byte).unwrap(), 1);
        assert_ne!(god_byte[0] & 2, 0);
    }

    #[test]
    fn small_pages() {
        let tmpfile = crate::create_tempfile();

        let db = Database::builder()
            .set_page_size(512)
            .create(tmpfile.path())
            .unwrap();

        let table_definition: TableDefinition<u64, &[u8]> = TableDefinition::new("x");
        let txn = db.begin_write().unwrap();
        {
            txn.open_table(table_definition).unwrap();
        }
        txn.commit().unwrap();
    }

    #[test]
    fn small_pages2() {
        let tmpfile = crate::create_tempfile();

        let db = Database::builder()
            .set_page_size(512)
            .create(tmpfile.path())
            .unwrap();

        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        let savepoint0 = tx.ephemeral_savepoint().unwrap();
        {
            tx.open_table(table_def).unwrap();
        }
        tx.commit().unwrap();

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        let savepoint1 = tx.ephemeral_savepoint().unwrap();
        tx.restore_savepoint(&savepoint0).unwrap();
        tx.set_durability(Durability::None).unwrap();
        {
            let mut t = tx.open_table(table_def).unwrap();
            t.insert_reserve(&660503, 489).unwrap().as_mut().fill(0xFF);
            assert!(t.remove(&291295).unwrap().is_none());
        }
        tx.commit().unwrap();

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        tx.restore_savepoint(&savepoint0).unwrap();
        {
            tx.open_table(table_def).unwrap();
        }
        tx.commit().unwrap();

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        let savepoint2 = tx.ephemeral_savepoint().unwrap();
        drop(savepoint0);
        tx.restore_savepoint(&savepoint2).unwrap();
        {
            let mut t = tx.open_table(table_def).unwrap();
            assert!(t.get(&2059).unwrap().is_none());
            assert!(t.remove(&145227).unwrap().is_none());
            assert!(t.remove(&145227).unwrap().is_none());
        }
        tx.commit().unwrap();

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        let savepoint3 = tx.ephemeral_savepoint().unwrap();
        drop(savepoint1);
        tx.restore_savepoint(&savepoint3).unwrap();
        {
            tx.open_table(table_def).unwrap();
        }
        tx.commit().unwrap();

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        let savepoint4 = tx.ephemeral_savepoint().unwrap();
        drop(savepoint2);
        tx.restore_savepoint(&savepoint3).unwrap();
        tx.set_durability(Durability::None).unwrap();
        {
            let mut t = tx.open_table(table_def).unwrap();
            assert!(t.remove(&207936).unwrap().is_none());
        }
        tx.abort().unwrap();

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        let _savepoint5 = tx.ephemeral_savepoint().unwrap();
        drop(savepoint3);
        // Restoring savepoint3 invalidated this one, but was aborted
        tx.restore_savepoint(&savepoint4).unwrap();
        {
            tx.open_table(table_def).unwrap();
        }
        tx.commit().unwrap();

        let mut tx = db.begin_write().unwrap();
        tx.set_two_phase_commit(true);
        tx.restore_savepoint(&savepoint4).unwrap();
        tx.set_durability(Durability::None).unwrap();
        {
            tx.open_table(table_def).unwrap();
        }
        tx.commit().unwrap();
    }

    #[test]
    fn small_pages3() {
        let tmpfile = crate::create_tempfile();

        let db = Database::builder()
            .set_page_size(1024)
            .create(tmpfile.path())
            .unwrap();

        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");

        let mut tx = db.begin_write().unwrap();
        let _savepoint0 = tx.ephemeral_savepoint().unwrap();
        tx.set_durability(Durability::None).unwrap();
        {
            let mut t = tx.open_table(table_def).unwrap();
            let value = vec![0; 306];
            t.insert(&539717, value.as_slice()).unwrap();
        }
        tx.abort().unwrap();

        let mut tx = db.begin_write().unwrap();
        let savepoint1 = tx.ephemeral_savepoint().unwrap();
        tx.restore_savepoint(&savepoint1).unwrap();
        tx.set_durability(Durability::None).unwrap();
        {
            let mut t = tx.open_table(table_def).unwrap();
            let value = vec![0; 2008];
            t.insert(&784384, value.as_slice()).unwrap();
        }
        tx.abort().unwrap();
    }

    #[test]
    fn small_pages4() {
        let tmpfile = crate::create_tempfile();

        let db = Database::builder()
            .set_cache_size(1024 * 1024)
            .set_page_size(1024)
            .create(tmpfile.path())
            .unwrap();

        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");

        let tx = db.begin_write().unwrap();
        {
            tx.open_table(table_def).unwrap();
        }
        tx.commit().unwrap();

        let tx = db.begin_write().unwrap();
        {
            let mut t = tx.open_table(table_def).unwrap();
            assert!(t.get(&131072).unwrap().is_none());
            let value = vec![0xFF; 1130];
            t.insert(&42394, value.as_slice()).unwrap();
            t.insert_reserve(&744037, 3645).unwrap().as_mut().fill(0xFF);
            assert!(t.get(&0).unwrap().is_none());
        }
        tx.abort().unwrap();

        let tx = db.begin_write().unwrap();
        {
            let mut t = tx.open_table(table_def).unwrap();
            t.insert_reserve(&118749, 734).unwrap().as_mut().fill(0xFF);
        }
        tx.abort().unwrap();
    }

    #[test]
    fn dynamic_shrink() {
        let tmpfile = crate::create_tempfile();
        let table_definition: TableDefinition<u64, &[u8]> = TableDefinition::new("x");
        let big_value = vec![0u8; 1024];

        let db = Database::builder()
            .set_region_size(1024 * 1024)
            .create(tmpfile.path())
            .unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_definition).unwrap();
            for i in 0..2048 {
                table.insert(&i, big_value.as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();

        let file_size = tmpfile.as_file().metadata().unwrap().len();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_definition).unwrap();
            for i in 0..2048 {
                table.remove(&i).unwrap();
            }
        }
        txn.commit().unwrap();

        // Perform a couple more commits to be sure the database has a chance to compact
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_definition).unwrap();
            table.insert(0, [].as_slice()).unwrap();
        }
        txn.commit().unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_definition).unwrap();
            table.remove(0).unwrap();
        }
        txn.commit().unwrap();
        let txn = db.begin_write().unwrap();
        txn.commit().unwrap();

        let final_file_size = tmpfile.as_file().metadata().unwrap().len();
        assert!(final_file_size < file_size);
    }

    #[test]
    fn create_new_db_in_empty_file() {
        let tmpfile = crate::create_tempfile();

        let _db = Database::builder()
            .create_file(tmpfile.into_file())
            .unwrap();
    }

    #[test]
    fn open_missing_file() {
        let tmpfile = crate::create_tempfile();

        let err = Database::builder()
            .open(tmpfile.path().with_extension("missing"))
            .unwrap_err();

        match err {
            DatabaseError::Storage(StorageError::Io(err)) if err.kind() == ErrorKind::NotFound => {}
            err => panic!("Unexpected error for empty file: {err}"),
        }
    }

    #[test]
    fn open_empty_file() {
        let tmpfile = crate::create_tempfile();

        let err = Database::builder().open(tmpfile.path()).unwrap_err();

        match err {
            DatabaseError::Storage(StorageError::FormatError { .. }) => {}
            err => panic!("Unexpected error for empty file: {err}"),
        }
    }

    /// Values of a compressed database and of multimaps are recovered as what they are.
    #[test]
    fn salvage_compressed_and_multimap() {
        const TABLE: TableDefinition<u64, u64> = TableDefinition::new("table");
        const VALUES: crate::MultimapTableDefinition<u64, &[u8]> =
            crate::MultimapTableDefinition::new("multimap");
        use crate::ReadableMultimapTable;
        #[allow(unused_mut)]
        let mut algorithms = vec![super::CompressionConfig::None];
        #[cfg(feature = "compression_lz4")]
        algorithms.push(super::CompressionConfig::Lz4);
        for compression in algorithms {
            let src = crate::create_tempfile();
            let dst = crate::create_tempfile();
            let mut rows = vec![];
            {
                let mut builder = Database::builder();
                builder.set_compression(compression);
                let db = builder.create(src.path()).unwrap();
                let txn = db.begin_write().unwrap();
                {
                    let mut table = txn.open_table(TABLE).unwrap();
                    let mut values = txn.open_multimap_table(VALUES).unwrap();
                    for i in 0..1000u64 {
                        table.insert(i, i * 3).unwrap();
                        // One key has few values, the other a tree of its own
                        let key = u64::from(i > 3);
                        let value = i.to_string().repeat(20).into_bytes();
                        values.insert(key, value.as_slice()).unwrap();
                        rows.push((key.to_le_bytes().to_vec(), value));
                    }
                }
                txn.commit().unwrap();
            }
            let report = Database::salvage(src.path(), dst.path()).unwrap();
            assert!(report.corrupt_details.is_empty());
            assert_eq!(report.tables_recovered, 2);
            assert_eq!(report.rows_recovered, 2000);
            assert_eq!(report.rows_insert_failed + report.rows_lost, 0);

            let db = Database::open(dst.path()).unwrap();
            let txn = db.begin_read().unwrap();
            let raw: TableDefinition<&[u8], &[u8]> = TableDefinition::new("table");
            let table = txn.open_table(raw).unwrap();
            for i in 0..1000u64 {
                let value = table.get(i.to_le_bytes().as_slice()).unwrap().unwrap();
                assert_eq!(value.value(), (i * 3).to_le_bytes());
            }
            let raw: crate::MultimapTableDefinition<&[u8], &[u8]> =
                crate::MultimapTableDefinition::new("multimap");
            let mut found = vec![];
            for entry in txn.open_multimap_table(raw).unwrap().iter().unwrap() {
                let (key, values) = entry.unwrap();
                for value in values {
                    found.push((key.value().to_vec(), value.unwrap().value().to_vec()));
                }
            }
            rows.sort();
            found.sort();
            assert!(rows == found);
        }
    }

    /// The commit slot that is damaged is not used, also when only reading the file.
    #[test]
    fn verify_and_salvage_with_damaged_commit_slot() {
        use std::io::{Read, Seek, SeekFrom, Write};
        let src = crate::create_tempfile();
        let db = Database::create(src.path()).unwrap();
        for i in 0..3u64 {
            let txn = db.begin_write().unwrap();
            let table: TableDefinition<u64, u64> = TableDefinition::new("table");
            txn.open_table(table).unwrap().insert(i, i).unwrap();
            txn.commit().unwrap();
        }
        drop(db);

        // `reopen` does not work with WASI
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(src.path())
            .unwrap();
        let mut header = [0u8; 320];
        file.read_exact(&mut header).unwrap();
        let slot = if header[9] & 1 == 0 { 64 } else { 192 };
        // Everything but the version
        file.seek(SeekFrom::Start(slot + 1)).unwrap();
        file.write_all(&[0xA5; 127]).unwrap();
        file.sync_all().unwrap();

        let report = Database::verify_backup(src.path(), VerifyLevel::Full).unwrap();
        assert!(!report.valid && !report.header_valid);
        assert_eq!(report.pages_corrupt, 0);
        assert!(report.pages_checked > 0);
        let dst = crate::create_tempfile();
        let report = Database::salvage(src.path(), dst.path()).unwrap();
        assert_eq!(report.tables_recovered, 1);
        assert!(report.rows_recovered >= 2);

        // Another page size
        file.seek(SeekFrom::Start(12)).unwrap();
        file.write_all(&8192u32.to_le_bytes()).unwrap();
        assert!(Database::verify_backup(src.path(), VerifyLevel::Full).is_err());
        assert!(Database::salvage(src.path(), dst.path()).is_err());
    }

    #[test]
    fn salvage_valid_database() {
        const T1: TableDefinition<&str, u64> = TableDefinition::new("users");
        const T2: TableDefinition<u64, &[u8]> = TableDefinition::new("blobs");

        let src = crate::create_tempfile();
        let dst = crate::create_tempfile();

        // Populate source database with two tables
        {
            let db = Database::create(src.path()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(T1).unwrap();
                t.insert("alice", &1u64).unwrap();
                t.insert("bob", &2u64).unwrap();
                t.insert("charlie", &3u64).unwrap();
            }
            {
                let mut t = txn.open_table(T2).unwrap();
                t.insert(100u64, b"hello".as_slice()).unwrap();
                t.insert(200u64, b"world".as_slice()).unwrap();
            }
            txn.commit().unwrap();
        }

        let report = Database::salvage(src.path(), dst.path()).unwrap();

        assert_eq!(report.tables_found, 2);
        assert_eq!(report.tables_recovered, 2);
        assert!(
            report.rows_recovered >= 5,
            "expected >= 5 rows, got {rows}",
            rows = report.rows_recovered
        );
        assert_eq!(report.rows_lost, 0);
        assert!(report.corrupt_details.is_empty());

        // Verify recovered data in the output database
        let db = Database::open(dst.path()).unwrap();
        let txn = db.begin_read().unwrap();
        {
            let raw: TableDefinition<&[u8], &[u8]> = TableDefinition::new("users");
            let t = txn.open_table(raw).unwrap();
            assert_eq!(t.len().unwrap(), 3);
        }
        {
            let raw: TableDefinition<&[u8], &[u8]> = TableDefinition::new("blobs");
            let t = txn.open_table(raw).unwrap();
            assert_eq!(t.len().unwrap(), 2);
        }
    }

    // The names of its tables are reserved, which `TableDefinition::new` rejects
    #[test]
    fn salvage_vector_index() {
        const INDEX: crate::IvfPqIndexDefinition =
            crate::IvfPqIndexDefinition::new("x", 4, 2, 2, crate::DistanceMetric::EuclideanSq);
        let vector = |id: u16| vec![f32::from(id), 1.0, f32::from(id % 7), 0.0];

        let src = crate::create_tempfile();
        let dst = crate::create_tempfile();
        {
            let db = Database::create(src.path()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut index = txn.open_ivfpq_index(&INDEX).unwrap();
                index
                    .train((0..1000).map(|id| (u64::from(id), vector(id))), 10)
                    .unwrap();
                index
                    .insert_batch((0..1000).map(|id| (u64::from(id), vector(id))))
                    .unwrap();
                index.insert(1000, &vector(1000)).unwrap();
            }
            txn.commit().unwrap();
        }

        let report = Database::salvage(src.path(), dst.path()).unwrap();
        assert_eq!(report.rows_insert_failed, 0);
        assert_eq!(report.rows_lost, 0);

        // Every row is there, whatever is in the table
        let source = Database::open(src.path()).unwrap();
        let salvaged = Database::open(dst.path()).unwrap();
        let (source, salvaged) = (source.begin_read().unwrap(), salvaged.begin_read().unwrap());
        let mut recent = 0;
        for table in source.list_tables().unwrap() {
            let name = table.name.to_string();
            let rows = source.open_untyped_table(table).unwrap().len().unwrap();
            if name == "__ivfpq:x:recent" {
                recent = rows;
            }
            if rows > 0 {
                let raw: TableDefinition<&[u8], &[u8]> = TableDefinition::new_internal(&name);
                let table = salvaged.open_table(raw).unwrap();
                assert_eq!(table.len().unwrap(), rows, "{name}");
            }
        }
        assert_eq!(recent, 1);
    }

    #[test]
    fn salvage_empty_file_returns_error() {
        let src = crate::create_tempfile();
        let dst = crate::create_tempfile();

        // salvage on an empty/corrupted file should return an error
        let result = Database::salvage(src.path(), dst.path());
        assert!(result.is_err());
    }

    #[test]
    fn salvage_with_data_corruption() {
        const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("data");

        let src = crate::create_tempfile();
        let dst = crate::create_tempfile();

        // Write enough data to create multiple B-tree pages
        {
            let db = Database::create(src.path()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(TABLE).unwrap();
                // Write many rows with large values to force B-tree splits
                let payload = [0xABu8; 200];
                for i in 0..500u64 {
                    t.insert(i, payload.as_slice()).unwrap();
                }
            }
            txn.commit().unwrap();
        }

        // Corrupt some data pages in the middle of the file
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .open(src.path())
                .unwrap();
            let file_len = f.metadata().unwrap().len();
            // Corrupt a region in the middle-third of the file (likely B-tree data pages)
            let corrupt_offset = file_len / 3;
            f.seek(SeekFrom::Start(corrupt_offset)).unwrap();
            f.write_all(&[0xFF; 4096]).unwrap();
            f.sync_all().unwrap();
        }

        // Salvage should succeed (possibly with some lost rows)
        let report = Database::salvage(src.path(), dst.path()).unwrap();
        // We should recover at least some data
        assert!(
            report.rows_recovered > 0 || report.tables_found > 0,
            "expected some recovery, got: {report:?}"
        );
    }

    #[test]
    fn online_compaction_reduces_file_size() {
        const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("data");

        let tmpfile = crate::create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        // Write a bunch of data
        let payload = [0xCDu8; 512];
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(TABLE).unwrap();
            for i in 0..500u64 {
                t.insert(i, payload.as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();

        // Delete most of it to create free space
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(TABLE).unwrap();
            for i in 0..450u64 {
                t.remove(i).unwrap();
            }
        }
        txn.commit().unwrap();

        let size_before = std::fs::metadata(tmpfile.path()).unwrap().len();

        // Run online compaction (takes &self, not &mut self)
        let handle = db.start_compaction().unwrap();
        let steps = handle.run().unwrap();
        assert!(steps > 0, "expected at least one compaction step");

        let size_after = std::fs::metadata(tmpfile.path()).unwrap().len();
        assert!(
            size_after < size_before,
            "file should shrink: before={size_before}, after={size_after}"
        );

        // Verify remaining data is intact
        let txn = db.begin_read().unwrap();
        let t = txn.open_table(TABLE).unwrap();
        assert_eq!(t.len().unwrap(), 50);
        for i in 450..500u64 {
            let val = t.get(i).unwrap().unwrap();
            assert_eq!(val.value(), payload.as_slice());
        }
    }

    #[test]
    fn online_compaction_allows_concurrent_reads() {
        const TABLE: TableDefinition<u64, u64> = TableDefinition::new("nums");

        let tmpfile = crate::create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        // Populate
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(TABLE).unwrap();
            for i in 0..100u64 {
                t.insert(i, &(i * 10)).unwrap();
            }
        }
        txn.commit().unwrap();

        // Delete half to create reclaimable space
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(TABLE).unwrap();
            for i in 0..50u64 {
                t.remove(i).unwrap();
            }
        }
        txn.commit().unwrap();

        // Open a read transaction BEFORE compaction
        let read_txn = db.begin_read().unwrap();
        let read_table = read_txn.open_table(TABLE).unwrap();

        // Run one compaction step while read transaction is open
        let handle = db.start_compaction().unwrap();
        let progress = handle.step().unwrap();
        // May or may not have relocated pages, but should not error
        let _ = progress;

        // Read transaction should still work correctly
        // (it sees a snapshot from before compaction started)
        assert_eq!(read_table.len().unwrap(), 50);
        for i in 50..100u64 {
            let val = read_table.get(i).unwrap().unwrap();
            assert_eq!(val.value(), i * 10);
        }
    }

    #[test]
    fn online_compaction_rejects_persistent_savepoint() {
        const TABLE: TableDefinition<u64, u64> = TableDefinition::new("sp_test");

        let tmpfile = crate::create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        // Write some data first
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(TABLE).unwrap();
            t.insert(1u64, &1u64).unwrap();
        }
        txn.commit().unwrap();

        // Create a persistent savepoint (must be done before opening any tables)
        let txn = db.begin_write().unwrap();
        let _sp = txn.persistent_savepoint().unwrap();
        txn.commit().unwrap();

        // start_compaction should fail because of persistent savepoint
        let result = db.start_compaction();
        assert!(result.is_err());
    }

    #[test]
    fn default_cache_size_within_bounds() {
        let size = crate::db::Builder::default_cache_size();
        let min = 16 * 1024 * 1024; // 16 MiB
        let max = 1024 * 1024 * 1024; // 1 GiB
        assert!(
            size >= min && size <= max,
            "default_cache_size {size} outside [{min}, {max}]"
        );
    }
}
