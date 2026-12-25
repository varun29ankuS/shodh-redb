#![cfg_attr(not(feature = "std"), no_std)]
#![deny(clippy::all, clippy::pedantic, clippy::disallowed_methods)]
#![allow(
    clippy::default_trait_access,
    clippy::if_not_else,
    clippy::iter_not_returning_iterator,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::redundant_closure_for_method_calls,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::unreadable_literal
)]
//! # shodh-redb
//!
//! Multi-modal embedded database for Rust - vectors, blobs, TTL, merge operators,
//! and causal tracking built on ACID B-trees.
//!
//! shodh-redb extends [redb](https://github.com/cberner/redb) with capabilities for
//! AI/ML workloads, edge computing, and multi-modal data. Data is stored in a collection
//! of copy-on-write B-trees with full ACID guarantees.
//!
//! # Core Features
//!
//! - Zero-copy, thread-safe, `BTreeMap` based API
//! - Fully ACID-compliant transactions with MVCC
//! - Crash-safe by default with savepoints and rollbacks
//! - `no_std` compatible (with `std` feature flag, enabled by default)
//!
//! # Extended Features
//!
//! - **Vector types** -- [`FixedVec`], [`DynVec`], [`BinaryQuantized`], [`ScalarQuantized`]
//!   with distance metrics ([`cosine_distance`], [`euclidean_distance_sq`], [`hamming_distance`])
//!   and top-k search ([`nearest_k`])
//! - **Blob store** -- Streaming writes, content-addressable dedup, seekable reads,
//!   causal lineage tracking, and crash-safe compaction
//! - **TTL tables** -- Per-key expiration with lazy filtering and bulk purge
//!   (requires `std` feature)
//! - **Merge operators** -- Atomic read-modify-write via [`MergeOperator`] trait
//!   with built-in [`NumericAdd`], [`NumericMax`], [`BitwiseOr`], and more
//! - **Group commit** -- Batch concurrent writes into a single fsync
//!   (requires `std` feature)
//! - **Hybrid Logical Clock** -- [`HybridLogicalClock`] for causal ordering
//!   in distributed systems
//! - **Memory budget** -- Hard RAM cap with adaptive cache sizing
//!
//! # Example
//!
//! ```
//! use shodh_redb::{Database, Error, ReadableDatabase, ReadableTable, TableDefinition};
//!
//! const TABLE: TableDefinition<&str, u64> = TableDefinition::new("my_data");
//!
//! fn main() -> Result<(), Error> {
//!   # #[cfg(not(target_os = "wasi"))]
//!     let file = tempfile::NamedTempFile::new().unwrap();
//!   # #[cfg(target_os = "wasi")]
//!   # let file = tempfile::NamedTempFile::new_in("/tmp").unwrap();
//!     let db = Database::create(file.path())?;
//!     let write_txn = db.begin_write()?;
//!     {
//!         let mut table = write_txn.open_table(TABLE)?;
//!         table.insert("my_key", &123)?;
//!     }
//!     write_txn.commit()?;
//!
//!     let read_txn = db.begin_read()?;
//!     let table = read_txn.open_table(TABLE)?;
//!     assert_eq!(table.get("my_key")?.unwrap().value(), 123);
//!
//!     Ok(())
//! }
//! ```

extern crate alloc;

pub use compaction::{CompactionBlocker, CompactionHandle, CompactionProgress};
pub use db::{
    BlobCompactionHandle, BlobCompactionProgress, Builder, CacheStats, CorruptPageInfo, Database,
    MultimapTableDefinition, MultimapTableHandle, ReadOnlyDatabase, ReadVerification,
    ReadVerificationAction, ReadableDatabase, RepairSession, StorageBackend, TableDefinition,
    TableHandle, TransactionInfo, UntypedMultimapTableHandle, UntypedTableHandle, VerifyLevel,
};
#[cfg(feature = "std")]
pub use db::{SalvageReport, VerifyReport};
pub use error::{
    BackendError, CommitError, CompactionError, DatabaseError, Error, SavepointError,
    SetDurabilityError, StorageError, TableError, TransactionError,
};
#[cfg(feature = "std")]
pub use group_commit::{GroupCommitError, WriteBatch};
#[cfg(feature = "std")]
pub use incremental::IncrementalBackupReport;
#[cfg(feature = "std")]
pub use integrity_scanner::{IntegrityScannerConfig, IntegrityScannerHandle, ScanCycleResult};
pub use key_prefix::KeyPrefix;
pub use legacy_tuple_types::Legacy;
pub use loss_window::LossWindowStatus;
pub use multimap_table::{
    MultimapRange, MultimapTable, MultimapValue, ReadOnlyMultimapTable,
    ReadOnlyUntypedMultimapTable, ReadableMultimapTable,
};
pub use table::{
    ExtractIf, Range, ReadOnlyTable, ReadOnlyUntypedTable, ReadableTable, ReadableTableMetadata,
    Table, TableStats,
};
pub use transactions::{DatabaseStats, Durability, ReadTransaction, WriteTransaction};
#[cfg(feature = "embedded-storage")]
pub use tree_store::NorFlashRange;
pub use tree_store::{
    AccessGuard, AccessGuardMut, AccessGuardMutInPlace, CompressionConfig, FlashBackend,
    FlashGeometry, FlashHardware, FlashWearStats, RawEntryGuard, RawEntryIter, Savepoint,
};
pub use types::{Key, MutInPlaceValue, TypeName, Value};

pub use blob_store::{
    BlobCompactionPolicy, BlobCompactionReport, BlobId, BlobInput, BlobMeta, BlobReader, BlobRef,
    BlobStats, BlobWriter, CausalEdge, CausalLink, CausalPath, ContentType, DedupStats,
    MAX_NAMESPACE_LENGTH, MAX_TAG_LENGTH, MAX_TAGS_PER_BLOB, RelationType, StoreOptions,
};
pub use cdc::{CdcConfig, CdcKey, CdcRecord, ChangeOp, ChangeStream};
pub use composite::{BlobQueryProvider, CompositeQuery, ScoredBlob, SignalScores, SignalWeights};
pub use graph_index::{
    GraphIndex, GraphIndexConfig, GraphIndexDefinition, GraphSearchParams, ReadOnlyGraphIndex,
};
pub use ivfpq::{
    Codebooks, IndexConfig, IvfPqIndex, IvfPqIndexDefinition, IvfPqTrainingOptions,
    IvfPqTrainingOutcome, IvfPqTrainingProgress, MetadataFilter, MetadataMap, MetadataValue,
    ReadOnlyIvfPqIndex, SearchParams,
};
pub use merge::{
    BitwiseOr, BytesAppend, FloatAdd, FnMergeOperator, MergeOperator, NumericAdd, NumericMax,
    NumericMin, SaturatingAdd, merge_fn,
};
#[cfg(feature = "metrics")]
pub use observer::DbMetrics;
pub use observer::{CommitInfo, DatabaseObserver};
pub use probe_select::DiversityConfig;
pub use temporal::HybridLogicalClock;
#[cfg(feature = "std")]
pub use ttl_table::{ReadOnlyTtlTable, TtlAccessGuard, TtlRange, TtlTable, TtlTableDefinition};
pub use vector::{BinaryQuantized, DynVec, FixedVec, SQVec, ScalarQuantized};
pub use vector_ops::{
    DistanceMetric, Neighbor, cosine_distance, cosine_similarity, dequantize_scalar, dot_product,
    euclidean_distance_sq, hamming_distance, l2_norm, l2_normalize, l2_normalized,
    manhattan_distance, nearest_k, nearest_k_fixed, quantize_binary, quantize_scalar, read_f32_le,
    sq_dot_product, sq_euclidean_distance_sq, write_f32_le,
};

pub type Result<T = (), E = StorageError> = core::result::Result<T, E>;

/// Internals exposed for fuzz targets.
///
/// A fuzzer that only flips random bytes proves the integrity checks reject
/// garbage; it never reaches the code behind them. Recomputing checksums lets
/// it build images that are internally consistent but semantically wrong,
/// which is where the interesting failures live.
///
/// Not part of the public API. No stability guarantee, exempt from semver.
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub mod fuzzing {
    /// Checksum over a commit slot's bytes, as `DatabaseHeader` computes it.
    ///
    /// A fuzzer that edits a commit slot must rewrite this, or the header is
    /// rejected before anything reads the fields it changed.
    #[must_use]
    pub fn slot_checksum(data: &[u8]) -> u128 {
        crate::tree_store::hash128_with_seed(data, 0)
    }
}

#[cfg(feature = "std")]
mod atomic_file;
pub mod backends;
#[cfg(feature = "std")]
mod backup;
pub mod blob_store;
pub mod cdc;
mod compaction;
mod compat;
mod complex_types;
pub mod composite;
mod db;
pub mod error;
pub mod graph_index;
#[cfg(feature = "std")]
pub mod group_commit;
#[cfg(feature = "std")]
mod incremental;
#[cfg(feature = "std")]
pub mod integrity_scanner;
pub mod ivfpq;
mod key_prefix;
mod legacy_tuple_types;
mod loss_window;
pub mod merge;
mod multimap_table;
pub mod observer;
pub mod probe_select;
mod sealed;
pub mod storage_traits;
mod table;
pub mod temporal;
mod transaction_tracker;
mod transactions;
mod tree_store;
#[cfg(feature = "std")]
pub mod ttl_table;
mod tuple_types;
mod types;
pub mod vector;
pub mod vector_ops;

#[cfg(test)]
fn create_tempfile() -> tempfile::NamedTempFile {
    if cfg!(target_os = "wasi") {
        tempfile::NamedTempFile::new_in("/tmp").unwrap()
    } else {
        tempfile::NamedTempFile::new().unwrap()
    }
}
