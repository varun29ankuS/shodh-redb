use alloc::borrow::Cow;
use alloc::collections::BinaryHeap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering as CmpOrdering;

use crate::TableDefinition;
#[cfg(feature = "metrics")]
use crate::compat::Arc;
use crate::compat::HashMap;
use crate::error::StorageError;
#[cfg_attr(target_has_atomic = "ptr", allow(unused_imports))]
use crate::observer::DatabaseObserver;
#[cfg(feature = "metrics")]
use crate::observer::DbMetrics;
use crate::storage_traits::{ReadTable, SpaceForRemoval, StorageRead, StorageWrite, WriteTable};
use crate::table::PanicGuard;
use crate::tree_store::hash64_with_seed;
use crate::types::{Key, Value};
use crate::vector_ops::{DistanceMetric, Neighbor, l2_normalize};

use super::cluster_blob::ClusterBlobRef;
use super::config::{
    FORMAT_V0_LEGACY, FORMAT_V1_BLOBS, IndexConfig, IvfPqIndexDefinition, STATE_CONVERTING,
    STATE_RELEASING, STATE_TRAINED, SearchParams,
};
use super::exact;
use super::kmeans;
use super::metadata::{MetadataMap, passes_filter};

use super::pq::{self, Codebooks};
use super::recent::{
    ClusterChange, MAX_CLUSTERS, RecentRow, Removed, least_blob_len, merge, merge_due,
    recent_table, removal_rows,
};
use super::scan::ClusterScanner;
use super::types::{PostingKey, decode_index_config, encode_index_config};

/// One vector of an `insert_batch` call, encoded but not yet written.
struct EncodedVector {
    vector_id: u64,
    cluster_id: u32,
    pq_codes: Vec<u8>,
    /// Little-endian f32 bytes, present only when the index stores raw vectors.
    raw: Option<Vec<u8>>,
}

/// Maximum number of rerank candidates to prevent pathological allocations.
/// 1M entries * 12 bytes each = ~12 MB, well within reasonable bounds.
const MAX_RERANK_CANDIDATES: usize = 1_000_000;

/// Progress report emitted during IVF-PQ index training.
#[derive(Debug, Clone)]
pub enum TrainProgress {
    /// Collecting and validating training vectors.
    CollectingVectors { count: usize },
    /// Training IVF centroids via k-means.
    TrainingCentroids {
        num_clusters: usize,
        num_vectors: usize,
    },
    /// Computing residual vectors for PQ training.
    ComputingResiduals { num_vectors: usize },
    /// Training PQ codebooks.
    TrainingCodebooks { num_subvectors: usize },
    /// Persisting trained data to storage.
    Persisting,
    /// Training complete.
    Done,
}

// ---------------------------------------------------------------------------
// Table name helpers
// ---------------------------------------------------------------------------

pub(super) fn meta_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:meta")
}
fn centroids_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:centroids")
}
fn codebooks_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:codebooks")
}
fn clusters_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:clusters")
}
pub(super) fn vectors_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:vectors")
}
pub(super) fn assignments_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:assignments")
}
fn recent_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:recent")
}
fn vector_meta_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:vector_meta")
}

/// The row of the meta table that identifies the centroids and codebooks while
/// vectors are moved into the clusters. The settings are in the row "config".
pub(super) const MODEL_KEY: &str = "model";

pub(super) fn decode_model_id(name: &str, bytes: &[u8]) -> crate::Result<u64> {
    bytes.try_into().map(u64::from_le_bytes).map_err(|_| {
        StorageError::Corrupted(alloc::format!(
            "IVF-PQ '{name}': model id has {} bytes",
            bytes.len(),
        ))
    })
}

/// What training finds out.
#[derive(Clone)]
pub(super) struct Model {
    /// `dim` numbers for each cluster
    pub(super) centroids: Vec<f32>,
    pub(super) codebooks: Codebooks,
}

impl Model {
    /// Train on the vectors in `flat`, which are normalized if the metric
    /// needs it. Returns `None` as soon as `keep_going` says so.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit(
        name: &str,
        config: &IndexConfig,
        num_clusters: u32,
        mut flat: Vec<f32>,
        max_iter: usize,
        may_start_threads: bool,
        event: &mut dyn FnMut(&TrainProgress),
        keep_going: &mut dyn FnMut() -> bool,
    ) -> crate::Result<Option<Self>> {
        let dim = config.dim as usize;
        let num_clusters = num_clusters as usize;
        let num_subvectors = config.num_subvectors as usize;
        let metric = config.metric;
        let n = flat.len() / dim;
        if n == 0 {
            return Err(StorageError::invalid_index_config(alloc::format!(
                "IVF-PQ '{name}': no training vectors provided",
            )));
        }

        event(&TrainProgress::TrainingCentroids {
            num_clusters,
            num_vectors: n,
        });
        warn_if_undertrained(name, num_clusters, n);
        let Some(centroids) =
            kmeans::kmeans_while(&flat, dim, num_clusters, max_iter, metric, keep_going)
        else {
            return Ok(None);
        };
        // Relabel so spatially adjacent centroids get adjacent cluster IDs.
        // Cluster blobs are keyed by ID in a B-tree, so this turns the
        // `nprobe` reads of a search into a near-sequential run instead of
        // scattered lookups. Done before any assignment, so it cannot affect
        // which clusters a query probes -- recall is unchanged.
        let centroids = kmeans::reorder_centroids_for_locality(&centroids, dim, metric);

        // Replace the vectors by their residuals (vector - assigned centroid).
        // Residual encoding is the standard Faiss IVFADC approach: PQ codebooks
        // learn to quantize the *offset from the centroid* rather than the raw
        // vector. This concentrates PQ precision on the intra-cluster
        // structure, dramatically improving recall.
        event(&TrainProgress::ComputingResiduals { num_vectors: n });
        for vector in flat.chunks_exact_mut(dim) {
            subtract_centroid(vector, &centroids, metric);
        }
        if !keep_going() {
            return Ok(None);
        }

        event(&TrainProgress::TrainingCodebooks { num_subvectors });
        let codebooks = if may_start_threads {
            pq::train_codebooks(&flat, dim, num_subvectors, max_iter, metric)?
        } else {
            let trained =
                pq::train_codebooks_here(&flat, dim, num_subvectors, max_iter, keep_going)?;
            let Some(codebooks) = trained else {
                return Ok(None);
            };
            codebooks
        };
        Ok(Some(Self {
            centroids,
            codebooks,
        }))
    }

    /// Different for different centroids or codebooks.
    pub(super) fn id(&self) -> u64 {
        let seed = hash64_with_seed(&f32_slice_to_le_bytes(&self.centroids), 0);
        hash64_with_seed(&f32_slice_to_le_bytes(&self.codebooks.data), seed)
    }
}

/// Subtract the nearest centroid from the vector, and return its number.
pub(super) fn subtract_centroid(
    vector: &mut [f32],
    centroids: &[f32],
    metric: DistanceMetric,
) -> u32 {
    let dim = vector.len();
    let (cluster, _) =
        kmeans::assign_nearest(vector, centroids, dim, centroids.len() / dim, metric);
    let start = cluster as usize * dim;
    for (v, c) in vector.iter_mut().zip(&centroids[start..start + dim]) {
        *v -= c;
    }
    cluster
}

/// Minimum training points per IVF centroid before the partition stops being
/// meaningful.
///
/// `kmeans` clamps `k` to the number of points available, which permits one
/// point per centroid. Every centroid then sits exactly on a training vector,
/// every residual collapses towards zero, and the PQ codebooks are trained on
/// that degenerate residual set. The index reports success and returns poor
/// results.
///
/// `train`'s documentation already asks for "a representative sample (10x-50x
/// `num_clusters`)". This is the lower bound of that guidance. FAISS draws the
/// line in the same place, warning below 39 points per centroid.
///
/// Note this only *reports*. Clamping the cluster count here would change
/// public behaviour that callers depend on -- `train` deliberately supports
/// training with fewer vectors than clusters and records the reduced count in
/// the config -- so the decision to reject such configurations outright belongs
/// to a separate, deliberate change.
const MIN_POINTS_PER_CENTROID: usize = 10;

/// Warn when a training set is too small for the requested cluster count.
///
/// Silence was the actual defect: before this, asking for 1024 clusters and
/// supplying 100 vectors produced 100 single-point clusters with no error, no
/// warning, and a config that looked deliberate.
fn warn_if_undertrained(name: &str, num_clusters: usize, num_points: usize) {
    if num_clusters == 0 || num_points >= num_clusters.saturating_mul(MIN_POINTS_PER_CENTROID) {
        return;
    }
    #[cfg(feature = "logging")]
    log::warn!(
        "IVF-PQ '{}': {} training vectors for {} clusters is {} points per centroid, below the {} needed for a meaningful partition; centroids will sit on individual training vectors and recall will suffer. Pass 10x-50x num_clusters training vectors, or lower num_clusters.",
        name,
        num_points,
        num_clusters,
        num_points / num_clusters,
        MIN_POINTS_PER_CENTROID,
    );
    // Without the `logging` feature there is nowhere to report this; the
    // condition is still worth naming in one place rather than being implicit.
    #[cfg(not(feature = "logging"))]
    let _ = (name, num_clusters, num_points);
}

/// Whether a training set meets [`MIN_POINTS_PER_CENTROID`] for the requested
/// cluster count. Exposed for tests so the threshold has a single definition.
#[cfg(test)]
fn is_adequately_trained(num_clusters: usize, num_points: usize) -> bool {
    num_clusters == 0 || num_points >= num_clusters.saturating_mul(MIN_POINTS_PER_CENTROID)
}

/// Largest component magnitude for which `dim * (2 * limit)^2 <= f32::MAX`,
/// i.e. the point beyond which a squared Euclidean distance between two
/// vectors of this dimension can overflow to infinity.
fn magnitude_limit(dim: usize) -> f32 {
    // A zero-dimension vector is rejected elsewhere; guard the divide anyway.
    let dim = dim.max(1);
    #[allow(clippy::cast_precision_loss)]
    let dim_f = dim as f32;
    // `f32::sqrt` is std-only; this is the crate's portable implementation.
    crate::vector_ops::sqrt_f32(f32::MAX / dim_f) / 2.0
}

/// Validate that a vector is finite and small enough for distances between
/// vectors to stay representable.
///
/// Checking `is_finite()` alone is not enough. Squared Euclidean distance
/// sums `(a - b)^2` over `dim` dimensions, so two perfectly finite vectors
/// whose components differ by 3e38 produce `inf`, and at high dimension the
/// true value is not representable in f32 at any precision -- 1536
/// dimensions of 1e38 is about 1e79. An `inf` distance then flows into the
/// top-K heap, where every comparison against it is meaningless, and into
/// `IntAdcTable`'s min/max affine quantization, where it poisons the scale
/// for every other candidate.
///
/// The bound is derived from the worst case: `dim * (2 * limit)^2` must stay
/// below `f32::MAX`, so `limit = sqrt(f32::MAX / dim) / 2`. That is around
/// 2.3e17 at 1536 dimensions -- astronomically larger than any real
/// embedding, so this rejects nothing legitimate while making "distances are
/// finite" an invariant the index can actually rely on.
///
/// This applies to queries as well as to stored vectors. Bounding only what
/// is inserted is not enough: a distance is computed between a stored vector
/// and a query, so an unbounded query overflows against perfectly valid data.
/// `ReadOnlyIvfPqIndex` and `IvfPqIndex` are separate types, which is why
/// this is a free function rather than an associated one.
///
/// Found by `fuzz_ivfpq_index`, which asserted that a search never returns
/// a non-finite distance, and independently by `fuzz_ivfpq_kmeans`.
fn validate_finite(vector: &[f32], name: &str) -> crate::Result<()> {
    let limit = magnitude_limit(vector.len());
    for (i, &v) in vector.iter().enumerate() {
        if !v.is_finite() {
            return Err(StorageError::invalid_index_config(alloc::format!(
                "IVF-PQ '{name}': vector contains non-finite value ({v}) at index {i}",
            )));
        }
        if v.abs() > limit {
            return Err(StorageError::invalid_index_config(alloc::format!(
                "IVF-PQ '{name}': component {v} at index {i} exceeds the magnitude limit                  {limit:e} for {} dimensions; squared distances would overflow f32 and                  make search results meaningless",
                vector.len(),
            )));
        }
    }
    Ok(())
}

/// Check a query, and normalize it if the metric needs that.
fn prepare_query<'q>(
    name: &str,
    config: &IndexConfig,
    query: &'q [f32],
) -> crate::Result<Cow<'q, [f32]>> {
    let dim = config.dim as usize;
    if query.len() != dim {
        return Err(StorageError::dimension_mismatch(name, dim, query.len()));
    }
    validate_finite(query, name)?;
    if config.metric != DistanceMetric::Cosine {
        return Ok(Cow::Borrowed(query));
    }
    if crate::vector_ops::l2_norm(query) == 0.0 {
        return Err(StorageError::invalid_index_config(alloc::format!(
            "IVF-PQ '{name}': a zero vector has no direction for the cosine distance",
        )));
    }
    Ok(Cow::Owned(crate::vector_ops::l2_normalized(query)))
}

/// How many clusters a search looks at.
fn probes_of(params: &SearchParams, definition_nprobe: u32, config: &IndexConfig) -> usize {
    let nprobe = if params.nprobe == 0 {
        definition_nprobe
    } else {
        params.nprobe
    };
    nprobe.max(1).min(config.num_clusters) as usize
}

/// The `k` nearest according to their codes, which give the negative cosine. Results
/// have one minus the cosine, like exact distances.
fn nearest_by_codes(heap: CandidateHeap, metric: DistanceMetric, k: usize) -> Vec<Neighbor<u64>> {
    let mut found = heap.into_sorted();
    found.truncate(k);
    if metric == DistanceMetric::Cosine {
        for neighbor in &mut found {
            neighbor.distance += 1.0;
        }
    }
    found
}

/// Compare the definition with the index in the file. The other settings only
/// matter when the index is created or trained, or are not stored.
pub(super) fn check_definition(
    definition: &IvfPqIndexDefinition,
    config: &IndexConfig,
) -> crate::Result<()> {
    let requested = definition.to_config();
    if requested.dim != config.dim {
        return Err(StorageError::dimension_mismatch(
            definition.name(),
            config.dim as usize,
            requested.dim as usize,
        ));
    }
    if requested.metric != config.metric {
        return Err(StorageError::invalid_index_config(alloc::format!(
            "IVF-PQ '{}' was created with the metric {}, not {}",
            definition.name(),
            config.metric,
            requested.metric,
        )));
    }
    Ok(())
}

/// Check a configuration, whether it comes from the caller or from the file.
///
/// The search loop reads PQ codes without bounds checks and relies on
/// `num_subvectors` meaning the same thing everywhere, so a stored
/// configuration has to pass this as well.
fn validate_config(config: &IndexConfig) -> crate::Result<()> {
    if config.num_subvectors == 0 {
        return Err(StorageError::invalid_index_config(
            "IVF-PQ: num_subvectors must be > 0",
        ));
    }
    if config.dim == 0 {
        return Err(StorageError::invalid_index_config(
            "IVF-PQ: dim must be > 0",
        ));
    }
    if config.dim as usize % config.num_subvectors as usize != 0 {
        return Err(StorageError::invalid_index_config(alloc::format!(
            "IVF-PQ: dim ({}) must be divisible by num_subvectors ({})",
            config.dim,
            config.num_subvectors,
        )));
    }
    if config.num_clusters == 0 {
        return Err(StorageError::invalid_index_config(
            "IVF-PQ: num_clusters must be > 0",
        ));
    }
    if config.num_clusters > MAX_CLUSTERS {
        return Err(StorageError::invalid_index_config(alloc::format!(
            "IVF-PQ: num_clusters ({}) must be at most {MAX_CLUSTERS}",
            config.num_clusters,
        )));
    }
    // Cluster blobs record the number of codes per vector in 16 bits.
    if u16::try_from(config.num_subvectors).is_err() {
        return Err(StorageError::invalid_index_config(alloc::format!(
            "IVF-PQ: num_subvectors ({}) must be at most {}",
            config.num_subvectors,
            u16::MAX,
        )));
    }
    if config.state > STATE_RELEASING {
        return Err(StorageError::Corrupted(alloc::format!(
            "IVF-PQ: unknown state {}",
            config.state,
        )));
    }
    Ok(())
}

/// Decode a stored codebook, which must have all 256 codewords.
fn read_codebook(
    name: &str,
    subvector: usize,
    raw: &[u8],
    sub_dim: usize,
) -> crate::Result<Vec<f32>> {
    // Checked before decoding, which allocates for the expected length and pads
    // a shorter row.
    let expected = 256 * 4 * sub_dim as u64;
    if raw.len() as u64 != expected {
        return Err(StorageError::Corrupted(alloc::format!(
            "IVF-PQ '{name}': codebook {subvector} has {} bytes, expected {expected}",
            raw.len(),
        )));
    }
    Ok(Codebooks::deserialize_codebook(raw, sub_dim))
}

/// What something is stored for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Purpose {
    Insert,
    /// This may use the space that a full storage keeps for deleting.
    Remove,
}

impl Purpose {
    fn store<K: Key + 'static, V: Value + 'static>(
        self,
        table: &mut impl WriteTable<K, V>,
        key: &K::SelfType<'_>,
        value: &V::SelfType<'_>,
    ) -> crate::Result<()> {
        match self {
            Self::Insert => table.st_insert(key, value).map(|_| ()),
            Self::Remove => table.st_insert_for_removal(key, value),
        }
    }
}

// ---------------------------------------------------------------------------
// IvfPqIndex -- writable index handle
// ---------------------------------------------------------------------------

/// A writable IVF-PQ index bound to a storage write transaction.
///
/// Obtained via [`crate::WriteTransaction::open_ivfpq_index`].
///
/// Every operation stores all that it changes, including the number of vectors. A
/// transaction can have several handles for the same index, and each of them sees the
/// changes of the others, even if one of them trains the index again.
pub struct IvfPqIndex<'txn, T: StorageWrite> {
    pub(super) txn: &'txn T,
    pub(crate) config: IndexConfig,
    pub(super) name: String,
    /// The cluster count from the original definition, before any clamping.
    /// Used by re-training to restore the user's requested cluster count.
    requested_num_clusters: u32,
    exact_limit: u64,
    /// For searches that do not say how many clusters to probe
    nprobe: u32,
    centroids: Option<Vec<f32>>,
    codebooks: Option<Codebooks>,
    observer: crate::observer::ObserverRef,
    #[cfg(feature = "metrics")]
    db_metrics: Arc<DbMetrics>,
}

impl<'txn, T: StorageWrite> IvfPqIndex<'txn, T> {
    /// Open or create. Called by `WriteTransaction::open_ivfpq_index`.
    pub(crate) fn open(
        txn: &'txn T,
        definition: &IvfPqIndexDefinition,
        observer: crate::observer::ObserverRef,
        #[cfg(feature = "metrics")] db_metrics: Arc<DbMetrics>,
    ) -> crate::Result<Self> {
        let name = String::from(definition.name());

        let mn = meta_name(&name);
        let meta_def = TableDefinition::<&str, &[u8]>::new_internal(&mn);
        let mut meta_table = txn.open_storage_table(meta_def)?;

        // Check if config exists; if not, persist the initial config.
        let existing = meta_table.st_get(&"config")?;
        let config = if let Some(guard) = existing {
            let config = decode_index_config(guard.value());
            validate_config(&config)?;
            check_definition(definition, &config)?;
            config
        } else {
            let config = definition.to_config();
            // Validate before persisting a new config.
            validate_config(&config)?;
            let bytes = encode_index_config(&config);
            drop(existing); // release binding
            meta_table.st_insert(&"config", &bytes.as_slice())?;
            config
        };

        // Reject legacy format -- re-training is required.
        if config.format_version == FORMAT_V0_LEGACY && config.state != 0 {
            return Err(StorageError::format_error(alloc::format!(
                "IVF-PQ '{name}': legacy format v0 -- re-train required for blob format v1",
            )));
        }

        // Eagerly create the other tables.
        {
            let cn = centroids_name(&name);
            let _ = txn.open_storage_table(TableDefinition::<u32, &[u8]>::new_internal(&cn))?;
            let cb = codebooks_name(&name);
            let _ = txn.open_storage_table(TableDefinition::<u32, &[u8]>::new_internal(&cb))?;
            let cl = clusters_name(&name);
            let _ = txn.open_storage_table(TableDefinition::<u32, &[u8]>::new_internal(&cl))?;
            let vn = vectors_name(&name);
            let _ = txn.open_storage_table(TableDefinition::<u64, &[u8]>::new_internal(&vn))?;
            let an = assignments_name(&name);
            let _ = txn.open_storage_table(TableDefinition::<u64, u32>::new_internal(&an))?;
            // For searches with a filter before there is any metadata
            if config.state != STATE_TRAINED {
                let vm = vector_meta_name(&name);
                let _ = txn.open_storage_table(TableDefinition::<u64, &[u8]>::new_internal(&vm))?;
            }
        }

        let requested_num_clusters = definition.num_clusters();

        Ok(Self {
            txn,
            config,
            name,
            requested_num_clusters,
            exact_limit: definition.exact_limit(),
            nprobe: definition.nprobe(),
            centroids: None,
            codebooks: None,
            observer,
            #[cfg(feature = "metrics")]
            db_metrics,
        })
    }

    /// Returns the index configuration as it was after the last use of this handle.
    /// If the transaction has several for the same index, call [`flush`](Self::flush)
    /// first to include what the others have changed.
    pub fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Make [`config`](Self::config) current. Everything that changes the index has
    /// stored the configuration already.
    pub fn flush(&mut self) -> crate::Result<()> {
        self.refresh()
    }

    /// Read the settings, which another handle of the same transaction can have
    /// changed. The centroids and codebooks are read again only if they are others.
    ///
    /// Every operation begins with this, and stores the settings if it changes them.
    fn refresh(&mut self) -> crate::Result<()> {
        let tn = meta_name(&self.name);
        let def = TableDefinition::<&str, &[u8]>::new_internal(&tn);
        let table = self.txn.open_storage_table(def)?;
        let config = table.st_with(&"config", |bytes| match bytes {
            Some(bytes) => Ok(decode_index_config(bytes)),
            None => Err(StorageError::Corrupted(alloc::format!(
                "IVF-PQ '{}': missing config",
                self.name
            ))),
        })?;
        validate_config(&config)?;
        if !self.config.has_same_model(&config) {
            self.centroids = None;
            self.codebooks = None;
        }
        self.config = config;
        Ok(())
    }

    /// Like [`refresh`](Self::refresh), after calling an iterator of the application.
    /// What was prepared before is worth nothing if that has trained the index.
    fn refresh_after_iterator(&mut self) -> crate::Result<()> {
        let before = self.config.clone();
        self.refresh()?;
        if self.config.has_same_model(&before) {
            return Ok(());
        }
        Err(StorageError::invalid_index_config(alloc::format!(
            "IVF-PQ '{}': the index was trained while the vectors to insert were read",
            self.name
        )))
    }

    /// Store how many vectors there are.
    fn set_num_vectors(&mut self, num_vectors: u64, purpose: Purpose) -> crate::Result<()> {
        self.config.num_vectors = num_vectors;
        self.write_config(purpose)
    }

    // -----------------------------------------------------------------------
    // Training
    // -----------------------------------------------------------------------

    /// Train the IVF-PQ index from training vectors.
    ///
    /// `training_vectors` is an iterator of `(vector_id, vector)` pairs.
    /// For large datasets, pass a representative sample (10x-50x `num_clusters`).
    ///
    /// That ratio is not cosmetic. Below roughly 10 training vectors per
    /// cluster the centroids end up sitting on individual training vectors,
    /// the residuals they produce collapse towards zero, and the PQ codebooks
    /// are trained on that degenerate set -- recall suffers while training
    /// still reports success. Training with fewer vectors than `num_clusters`
    /// is supported and reduces the cluster count accordingly (see
    /// [`IndexConfig::num_clusters`]), but a warning is logged whenever the
    /// ratio is below that threshold and the `logging` feature is enabled.
    ///
    /// Training is optional: without it, searches are exact, and take longer the
    /// more vectors there are. This function does all its work in the write
    /// transaction, which other writers wait for. To train an index in use, call
    /// [`Database::train_ivfpq_index`](crate::Database::train_ivfpq_index)
    /// instead.
    ///
    /// The vectors of an index that was never trained stay in it. They are
    /// searched exactly until `Database::train_ivfpq_index` has moved them.
    ///
    /// Re-training is supported: calling `train()` again replaces the centroids
    /// and codebooks, and **clears all existing postings, assignments, and raw
    /// vectors**. You must re-insert all vectors after re-training.
    pub fn train<I>(&mut self, training_vectors: I, max_iter: usize) -> crate::Result<()>
    where
        I: Iterator<Item = (u64, Vec<f32>)>,
    {
        self.train_inner(training_vectors, max_iter, &mut |_| {})
    }

    /// Train the IVF-PQ index with a progress callback.
    ///
    /// Behaves identically to [`train`](Self::train) but invokes `progress`
    /// at each major phase of training so callers can display progress bars
    /// or log status.
    pub fn train_with_progress<I, F>(
        &mut self,
        training_vectors: I,
        max_iter: usize,
        progress: F,
    ) -> crate::Result<()>
    where
        I: Iterator<Item = (u64, Vec<f32>)>,
        F: Fn(&TrainProgress),
    {
        let observer = self.observer.clone();
        let name = self.name.clone();
        self.train_inner(training_vectors, max_iter, &mut |event| {
            progress(event);
            observer.on_train_progress(&name, event);
        })
    }

    fn train_inner<I>(
        &mut self,
        training_vectors: I,
        max_iter: usize,
        event: &mut dyn FnMut(&TrainProgress),
    ) -> crate::Result<()>
    where
        I: Iterator<Item = (u64, Vec<f32>)>,
    {
        let dim = self.config.dim as usize;
        let mut flat: Vec<f32> = Vec::new();
        for (_id, mut vec) in training_vectors {
            if vec.len() != dim {
                return Err(StorageError::dimension_mismatch(&self.name, dim, vec.len()));
            }
            // Before normalizing, not after: `l2_normalize` computes a norm by
            // summing squares, which overflows on the same inputs.
            validate_finite(&vec, &self.name)?;
            if self.config.metric == DistanceMetric::Cosine {
                l2_normalize(&mut vec);
            }
            flat.extend_from_slice(&vec);
        }
        event(&TrainProgress::CollectingVectors {
            count: flat.len() / dim,
        });
        self.refresh()?;

        // Always use the definition's requested cluster count so re-training
        // doesn't get stuck at a previously clamped value.
        let Some(model) = Model::fit(
            &self.name,
            &self.config,
            self.requested_num_clusters,
            flat,
            max_iter,
            true,
            event,
            &mut || true,
        )?
        else {
            return Ok(());
        };

        event(&TrainProgress::Persisting);
        self.install(model)?;
        event(&TrainProgress::Done);
        Ok(())
    }

    /// Use new centroids and codebooks.
    ///
    /// Vectors of an index that was never trained stay, and are found by
    /// comparing the query with them until they have been moved into the
    /// clusters. In a trained index the clusters mean nothing without the old
    /// centroids, so all vectors are removed.
    pub(super) fn install(&mut self, model: Model) -> crate::Result<()> {
        // `event` can have used another handle
        self.refresh()?;
        let dim = self.config.dim as usize;
        let keep = !self.config.has_model() && self.config.num_vectors > 0;
        let old_k = self.config.num_clusters;
        // k-means makes at most as many clusters as there were vectors. Update
        // the config to the actual number of centroids so that subsequent opens
        // don't try to read centroids that were never persisted.
        #[allow(clippy::cast_possible_truncation)]
        let new_k = (model.centroids.len() / dim) as u32;

        let model_id = model.id();

        let guard = PanicGuard::new(self.txn);
        self.clear_stale_training_data(old_k as usize, new_k as usize, keep)?;

        {
            let tn = centroids_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            for (c, centroid) in (0..new_k).zip(model.centroids.chunks_exact(dim)) {
                table.st_insert(&c, &f32_slice_to_le_bytes(centroid).as_slice())?;
            }
        }
        {
            let tn = codebooks_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            for m in 0..self.config.num_subvectors {
                let bytes = model.codebooks.serialize_codebook(m as usize);
                table.st_insert(&m, &bytes.as_slice())?;
            }
        }
        {
            let tn = meta_name(&self.name);
            let def = TableDefinition::<&str, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            if keep {
                table.st_insert(&MODEL_KEY, &model_id.to_le_bytes().as_slice())?;
            } else {
                table.st_remove(&MODEL_KEY)?;
            }
        }

        self.config.num_clusters = new_k;
        self.config.format_version = FORMAT_V1_BLOBS;
        if keep {
            self.config.state = STATE_CONVERTING;
        } else {
            self.config.state = STATE_TRAINED;
            self.config.num_vectors = 0;
        }
        self.config.model_hash = model_id;
        self.config.has_recent = false;
        self.config.has_removed = false;
        self.write_config(Purpose::Insert)?;
        guard.disarm();

        self.centroids = Some(model.centroids);
        self.codebooks = Some(model.codebooks);
        Ok(())
    }

    /// Whether [`Database::train_ivfpq_index`](crate::Database::train_ivfpq_index)
    /// has something to do. See [`IvfPqIndexDefinition::with_exact_limit`].
    pub fn training_due(&self) -> bool {
        self.config.training_due(self.exact_limit)
    }

    // -----------------------------------------------------------------------
    // Insert / Remove
    // -----------------------------------------------------------------------

    /// Insert a vector into the index.
    ///
    /// If `vector_id` already exists, the old entry is replaced (upsert semantics).
    /// Returns an error if the vector contains NaN or Inf values.
    pub fn insert(&mut self, vector_id: u64, vector: &[f32]) -> crate::Result<()> {
        let dim = self.config.dim as usize;
        if vector.len() != dim {
            return Err(StorageError::dimension_mismatch(
                &self.name,
                dim,
                vector.len(),
            ));
        }
        validate_finite(vector, &self.name)?;
        self.refresh()?;

        let vec_owned;
        let vec_ref = if self.config.metric == DistanceMetric::Cosine {
            vec_owned = crate::vector_ops::l2_normalized(vector);
            &vec_owned
        } else {
            vector
        };

        if !self.config.has_model() {
            if !self.put_vector(vector_id, vec_ref)? {
                let guard = PanicGuard::new(self.txn);
                self.set_num_vectors(self.config.num_vectors.saturating_add(1), Purpose::Insert)?;
                guard.disarm();
            }
            return Ok(());
        }

        let centroids = self.load_centroids()?;

        let (cluster_id, _) = kmeans::assign_nearest(
            vec_ref,
            &centroids,
            dim,
            self.config.num_clusters as usize,
            self.config.metric,
        );
        let c_offset = cluster_id as usize * dim;
        let residual: Vec<f32> = vec_ref
            .iter()
            .enumerate()
            .map(|(d, &v)| v - centroids[c_offset + d])
            .collect();

        let codebooks = self.load_codebooks()?;
        let pq_codes = codebooks.encode(&residual);

        // Check if this vector_id already exists.
        let old_cluster = {
            let tn = assignments_name(&self.name);
            let def = TableDefinition::<u64, u32>::new_internal(&tn);
            let table = self.txn.open_storage_table(def)?;
            table.st_get(&vector_id)?.map(|g| g.value())
        };

        let mut changes = vec![ClusterChange {
            cluster: cluster_id,
            id: vector_id,
            codes: Some(pq_codes),
        }];
        if let Some(old) = old_cluster
            && old != cluster_id
        {
            changes.push(ClusterChange {
                cluster: old,
                id: vector_id,
                codes: None,
            });
        }

        let guard = PanicGuard::new(self.txn);
        self.change_clusters(changes, Purpose::Insert)?;

        // Store raw vector separately for reranking.
        let mut existed = old_cluster.is_some();
        if self.config.keeps_vectors() {
            existed |= self.put_vector(vector_id, vec_ref)?;
        }

        // Update assignment.
        if old_cluster != Some(cluster_id) {
            let tn = assignments_name(&self.name);
            let def = TableDefinition::<u64, u32>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            table.st_insert(&vector_id, &cluster_id)?;
        }

        if !existed {
            self.set_num_vectors(self.config.num_vectors.saturating_add(1), Purpose::Insert)?;
        }
        guard.disarm();
        Ok(())
    }

    /// Bulk insert vectors.
    ///
    /// Groups vectors by cluster and writes each cluster at most once, regardless of
    /// how many vectors go into it.
    ///
    /// If a `vector_id` already exists, the old entry is replaced (upsert
    /// semantics). The same applies within the batch: when an id appears more
    /// than once, the last occurrence wins.
    ///
    /// Every vector is validated before anything is written, so a batch that
    /// fails validation leaves the index unchanged.
    pub fn insert_batch<I>(&mut self, vectors: I) -> crate::Result<u64>
    where
        I: Iterator<Item = (u64, Vec<f32>)>,
    {
        self.refresh()?;
        if !self.config.has_model() {
            return self.put_vectors(vectors);
        }
        let dim = self.config.dim as usize;
        let centroids = self.load_centroids()?;
        let num_clusters = self.config.num_clusters as usize;
        let metric = self.config.metric;
        let store_raw = self.config.keeps_vectors();
        let codebooks = self.load_codebooks()?;

        // Phase 1: Validate and encode every vector without touching a table.
        //
        // Assignments and cluster blobs must change together. Writing an
        // assignment here, as each vector is read, would strand it if a later
        // vector failed validation. It would also make a repeated id look like
        // an existing vector whose blob entry needs removing, when that entry
        // has not been written yet.
        let mut encoded: Vec<EncodedVector> = Vec::new();
        let mut position: HashMap<u64, usize> = HashMap::new();
        for (vector_id, mut vec) in vectors {
            if vec.len() != dim {
                return Err(StorageError::dimension_mismatch(&self.name, dim, vec.len()));
            }
            validate_finite(&vec, &self.name)?;
            if metric == DistanceMetric::Cosine {
                l2_normalize(&mut vec);
            }

            let (cluster_id, _) =
                kmeans::assign_nearest(&vec, &centroids, dim, num_clusters, metric);

            let c_offset = cluster_id as usize * dim;
            let residual: Vec<f32> = vec
                .iter()
                .enumerate()
                .map(|(d, &v)| v - centroids[c_offset + d])
                .collect();

            let entry = EncodedVector {
                vector_id,
                cluster_id,
                pq_codes: codebooks.encode(&residual),
                raw: store_raw.then(|| f32_slice_to_le_bytes(&vec)),
            };
            if let Some(&existing) = position.get(&vector_id) {
                encoded[existing] = entry;
            } else {
                position.insert(vector_id, encoded.len());
                encoded.push(entry);
            }
        }
        drop(position);
        self.refresh_after_iterator()?;

        // Phase 2: Record the new assignments and collect the changes of clusters.
        let mut changes: Vec<ClusterChange> = Vec::with_capacity(encoded.len());

        // Raw vectors stored separately (vector_id, raw_bytes).
        let mut raw_vectors: Vec<(u64, Vec<u8>)> = Vec::new();

        let an = assignments_name(&self.name);
        let ad = TableDefinition::<u64, u32>::new_internal(&an);
        let guard = PanicGuard::new(self.txn);
        let mut at = self.txn.open_storage_table(ad)?;

        let mut new_ids: Vec<u64> = Vec::new();

        for EncodedVector {
            vector_id,
            cluster_id,
            pq_codes,
            raw,
        } in encoded
        {
            if let Some(raw) = raw {
                raw_vectors.push((vector_id, raw));
            }

            let old_cluster = at.st_get(&vector_id)?.map(|g| g.value());
            if old_cluster.is_none() {
                new_ids.push(vector_id);
            }
            if old_cluster != Some(cluster_id) {
                at.st_insert(&vector_id, &cluster_id)?;
                if let Some(old) = old_cluster {
                    changes.push(ClusterChange {
                        cluster: old,
                        id: vector_id,
                        codes: None,
                    });
                }
            }
            changes.push(ClusterChange {
                cluster: cluster_id,
                id: vector_id,
                codes: Some(pq_codes),
            });
        }
        drop(at);

        // Phase 3: Change the clusters.
        self.change_clusters(changes, Purpose::Insert)?;

        // Phase 4: Write raw vectors to separate table. While converting, a
        // vector without an assignment may have been there already.
        let mut new_count = new_ids.len() as u64;
        if !raw_vectors.is_empty() {
            let vn = vectors_name(&self.name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let mut vt = self.txn.open_storage_table(vdef)?;
            if self.config.has_unassigned() {
                for vid in &new_ids {
                    if vt.st_get(vid)?.is_some() {
                        new_count -= 1;
                    }
                }
            }
            for (vid, raw) in &raw_vectors {
                vt.st_insert(vid, &raw.as_slice())?;
            }
        }

        if new_count > 0 {
            self.set_num_vectors(
                self.config.num_vectors.saturating_add(new_count),
                Purpose::Insert,
            )?;
        }
        guard.disarm();
        Ok(new_count)
    }

    /// Remove a vector from the index. Returns `true` if found and removed.
    ///
    /// This is also possible if a storage of fixed capacity is full. It then uses some
    /// of the space that is kept for deleting.
    pub fn remove(&mut self, vector_id: u64) -> crate::Result<bool> {
        self.refresh()?;
        let guard = PanicGuard::new(self.txn);
        let removed = self.remove_everywhere(vector_id)?;
        guard.disarm();
        Ok(removed)
    }

    fn remove_everywhere(&mut self, vector_id: u64) -> crate::Result<bool> {
        let cluster_id = {
            let tn = assignments_name(&self.name);
            let def = TableDefinition::<u64, u32>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            table.st_remove(&vector_id)?.map(|guard| guard.value())
        };

        if let Some(cluster_id) = cluster_id {
            let change = ClusterChange {
                cluster: cluster_id,
                id: vector_id,
                codes: None,
            };
            self.change_clusters(vec![change], Purpose::Remove)?;
        } else if !self.config.has_unassigned() {
            return Ok(false);
        }

        // Remove raw vector if stored.
        if self.config.store_raw_vectors || self.config.state != STATE_TRAINED {
            let vn = vectors_name(&self.name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let mut vt = self.txn.open_storage_table(vdef)?;
            let existed = vt.st_remove(&vector_id)?.is_some();
            if !existed && cluster_id.is_none() {
                return Ok(false);
            }
        }

        self.set_num_vectors(self.config.num_vectors.saturating_sub(1), Purpose::Remove)?;

        // Also remove associated metadata if present.
        {
            let mn = vector_meta_name(&self.name);
            let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
            let mut mt = self.txn.open_storage_table(mdef)?;
            mt.st_remove(&vector_id)?;
        }

        Ok(true)
    }

    /// Insert or replace metadata for a vector.
    ///
    /// The metadata is stored in a separate B-tree table keyed by `vector_id`.
    /// This must be called after inserting the vector itself.
    ///
    /// Fails if a key, or a string or bytes value, is longer than 65535 bytes.
    pub fn insert_metadata(&mut self, vector_id: u64, metadata: &MetadataMap) -> crate::Result<()> {
        metadata
            .check_encodable()
            .map_err(StorageError::invalid_index_config)?;
        let encoded = metadata.encode();
        let mn = vector_meta_name(&self.name);
        let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
        let mut mt = self.txn.open_storage_table(mdef)?;
        mt.st_insert(&vector_id, &encoded.as_slice())?;
        Ok(())
    }

    /// Remove metadata for a vector.
    pub fn remove_metadata(&mut self, vector_id: u64) -> crate::Result<()> {
        let mn = vector_meta_name(&self.name);
        let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
        let mut mt = self.txn.open_storage_table(mdef)?;
        mt.st_remove(&vector_id)?;
        Ok(())
    }

    /// Search within a write transaction.
    #[allow(clippy::cast_possible_truncation)]
    pub fn search(
        &mut self,
        query: &[f32],
        params: &SearchParams,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        self.refresh()?;
        let query = prepare_query(&self.name, &self.config, query)?;
        let q = &*query;
        let dim = q.len();

        let exact = if self.config.has_unassigned() {
            exact_search_write(self.txn, q, &self.name, &self.config, params)?
        } else {
            Vec::new()
        };
        if !self.config.has_model() {
            #[cfg(feature = "metrics")]
            self.db_metrics
                .vector_searches
                .fetch_add(1, portable_atomic::Ordering::Relaxed);
            return Ok(exact);
        }

        let centroids = self.load_centroids()?;
        let codebooks = self.load_codebooks()?;

        let nprobe = probes_of(params, self.nprobe, &self.config);
        let probes = kmeans::nearest_clusters(
            q,
            &centroids,
            dim,
            self.config.num_clusters as usize,
            nprobe,
            self.config.metric,
            params.diversity,
        );

        let cap = if params.rerank && self.config.store_raw_vectors {
            params.candidates.max(params.k).min(MAX_RERANK_CANDIDATES)
        } else {
            params.k
        };
        let pq_len = self.config.num_subvectors as u16;
        let metric = self.config.metric;
        let want_rerank = params.rerank && self.config.store_raw_vectors;
        let mut scanner = ClusterScanner::new(&self.name, q, &centroids, &codebooks, metric, cap);

        {
            let tn = clusters_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let table = self.txn.open_storage_table(def)?;

            let rn = recent_name(&self.name);
            let recent = if self.config.has_recent {
                Some(self.txn.open_storage_table(recent_table(&rn))?)
            } else {
                None
            };

            let filter = match params.filter {
                Some(ref filter) => {
                    let mn = vector_meta_name(&self.name);
                    let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
                    Some((filter, self.txn.open_storage_table(mdef)?))
                }
                None => None,
            };

            for &(cid, _) in &probes {
                let rows = match recent {
                    Some(ref recent) => Some(recent.st_range(
                        Some(&PostingKey::cluster_start(cid)),
                        Some(&PostingKey::cluster_end(cid)),
                        true,
                        true,
                    )?),
                    None => None,
                };
                let removed = match recent {
                    Some(ref recent) if self.config.has_removed => {
                        let (first, last) = Removed::keys(cid);
                        let rows = recent.st_range(Some(&first), Some(&last), true, true)?;
                        Removed::read(&self.name, rows)?
                    }
                    _ => Removed::default(),
                };
                table.st_with(&cid, |blob| {
                    let blob = match blob {
                        Some(bytes) => Some(ClusterBlobRef::new(bytes, pq_len, dim)?),
                        None => None,
                    };
                    scanner.scan(
                        cid,
                        blob.as_ref(),
                        rows.into_iter().flatten(),
                        &removed,
                        // Vectors without metadata do not match any filter
                        |id| match filter {
                            Some((filter, ref metadata)) => Ok(metadata
                                .st_get(&id)?
                                .is_some_and(|bytes| passes_filter(bytes.value(), filter))),
                            None => Ok(true),
                        },
                    )
                })?;
            }
        }
        let heap = scanner.heap;

        #[cfg(feature = "metrics")]
        self.db_metrics
            .vector_searches
            .fetch_add(1, portable_atomic::Ordering::Relaxed);

        let found = if want_rerank {
            let sorted = heap.into_sorted();
            rerank_from_vectors_table_write(
                self.txn, q, &sorted, &self.name, dim, metric, params.k,
            )?
        } else {
            nearest_by_codes(heap, metric, params.k)
        };
        Ok(exact::merge(found, exact, params.k))
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// Store a prepared vector in the `vectors` table. Returns whether the id
    /// was there already.
    fn put_vector(&self, vector_id: u64, vector: &[f32]) -> crate::Result<bool> {
        let vn = vectors_name(&self.name);
        let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
        let mut vt = self.txn.open_storage_table(vdef)?;
        let bytes = f32_slice_to_le_bytes(vector);
        Ok(vt.st_insert(&vector_id, &bytes.as_slice())?.is_some())
    }

    /// [`insert_batch`](Self::insert_batch) of an index that was never trained.
    fn put_vectors<I>(&mut self, vectors: I) -> crate::Result<u64>
    where
        I: Iterator<Item = (u64, Vec<f32>)>,
    {
        let dim = self.config.dim as usize;
        let mut prepared: Vec<(u64, Vec<f32>)> = Vec::new();
        for (vector_id, mut vec) in vectors {
            if vec.len() != dim {
                return Err(StorageError::dimension_mismatch(&self.name, dim, vec.len()));
            }
            validate_finite(&vec, &self.name)?;
            if self.config.metric == DistanceMetric::Cosine {
                l2_normalize(&mut vec);
            }
            prepared.push((vector_id, vec));
        }
        self.refresh_after_iterator()?;

        let vn = vectors_name(&self.name);
        let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
        let guard = PanicGuard::new(self.txn);
        let mut vt = self.txn.open_storage_table(vdef)?;
        let mut new_count = 0u64;
        for (vector_id, vec) in prepared {
            let bytes = f32_slice_to_le_bytes(&vec);
            if vt.st_insert(&vector_id, &bytes.as_slice())?.is_none() {
                new_count += 1;
            }
        }
        drop(vt);
        if new_count > 0 {
            self.set_num_vectors(
                self.config.num_vectors.saturating_add(new_count),
                Purpose::Insert,
            )?;
        }
        guard.disarm();
        Ok(new_count)
    }

    /// Remove stale data from a previous training cycle.
    ///
    /// Deletes orphaned centroid rows (indices `new_k..old_k`) and clears all
    /// cluster blobs and assignments -- they reference cluster IDs from
    /// the previous centroid set and are invalid after re-training.
    fn clear_stale_training_data(
        &self,
        old_k: usize,
        new_k: usize,
        keep_vectors: bool,
    ) -> crate::Result<()> {
        if old_k > new_k {
            let tn = centroids_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            for c in new_k..old_k {
                #[allow(clippy::cast_possible_truncation)]
                table.st_remove(&(c as u32))?;
            }
        }

        // Clear all cluster blobs.
        {
            let tn = clusters_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            table.st_drain_all()?;
        }

        if self.config.has_recent {
            let tn = recent_name(&self.name);
            self.txn
                .open_storage_table(recent_table(&tn))?
                .st_drain_all()?;
        }

        // Clear all raw vectors.
        if !keep_vectors {
            let vn = vectors_name(&self.name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let mut vt = self.txn.open_storage_table(vdef)?;
            vt.st_drain_all()?;
        }

        // Clear all assignments.
        {
            let tn = assignments_name(&self.name);
            let def = TableDefinition::<u64, u32>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            table.st_drain_all()?;
        }

        Ok(())
    }

    pub(super) fn set_state(&mut self, state: u8) -> crate::Result<()> {
        self.config.state = state;
        self.write_config(Purpose::Insert)
    }

    fn write_config(&self, purpose: Purpose) -> crate::Result<()> {
        let tn = meta_name(&self.name);
        let def = TableDefinition::<&str, &[u8]>::new_internal(&tn);
        let mut table = self.txn.open_storage_table(def)?;
        let bytes = encode_index_config(&self.config);
        purpose.store(&mut table, &"config", &bytes.as_slice())
    }

    /// Begin to use the table `recent`.
    fn use_recent(&mut self, purpose: Purpose) -> crate::Result<()> {
        if !self.config.has_recent {
            // Rows of an earlier index of this name, if not all of its tables were deleted
            let tn = recent_name(&self.name);
            self.txn
                .open_storage_table(recent_table(&tn))?
                .st_drain_all()?;
            self.config.has_recent = true;
            self.config.has_removed = false;
            self.write_config(purpose)?;
        }
        Ok(())
    }

    /// Change what is in the clusters. No vector may occur twice for the same cluster.
    ///
    /// Few changes of a large cluster go into the table `recent`. Otherwise the blob is
    /// written, with all changes that are in the table.
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn change_clusters(
        &mut self,
        mut changes: Vec<ClusterChange>,
        purpose: Purpose,
    ) -> crate::Result<()> {
        changes.sort_unstable_by_key(|change| (change.cluster, change.id));
        let dim = self.config.dim as usize;
        let pq_len = self.config.num_subvectors as u16;
        let cn = clusters_name(&self.name);
        let rn = recent_name(&self.name);

        let cdef = TableDefinition::<u32, &[u8]>::new_internal(&cn);
        let mut clusters = self.txn.open_storage_table(cdef)?;

        for changes in changes.chunk_by(|a, b| a.cluster == b.cluster) {
            let cluster = changes[0].cluster;
            let rows: Vec<RecentRow> = if self.config.has_recent {
                self.txn
                    .open_storage_table(recent_table(&rn))?
                    .st_range(
                        Some(&PostingKey::cluster_start(cluster)),
                        Some(&PostingKey::cluster_end(cluster)),
                        true,
                        true,
                    )?
                    .collect::<crate::Result<_>>()?
            } else {
                Vec::new()
            };

            let removed = if self.config.has_removed {
                let (first, last) = Removed::keys(cluster);
                let recent = self.txn.open_storage_table(recent_table(&rn))?;
                let rows = recent.st_range(Some(&first), Some(&last), true, true)?;
                Removed::read(&self.name, rows)?
            } else {
                Removed::default()
            };

            let blob_len = clusters.st_with(&cluster, |blob| Ok(blob.map(<[u8]>::len)))?;
            let mut writes_blob = merge_due(blob_len, rows.len() + changes.len(), pq_len);
            // On a full storage, a removal writes the blob at once. This takes more pages
            // than a row, but the commit frees those of the old blob, while rows would
            // use up the space that is kept for deleting. If the blob does not fit into
            // that space, the removal is stored in as little as possible.
            let mut is_short = false;
            if purpose == Purpose::Remove {
                match self.space_for_smaller_blob(blob_len, &rows, &removed, changes)? {
                    SpaceForRemoval::Plenty => writes_blob |= !removed.is_empty(),
                    SpaceForRemoval::Kept => writes_blob = true,
                    SpaceForRemoval::TooLittle => (writes_blob, is_short) = (false, true),
                }
            }
            let mut merged = None;
            if writes_blob {
                merged = clusters.st_with(&cluster, |bytes| {
                    let blob = match bytes {
                        Some(bytes) => Some(ClusterBlobRef::new(bytes, pq_len, dim)?),
                        None => None,
                    };
                    merge(&self.name, blob.as_ref(), &rows, &removed, changes, pq_len)
                })?;
                // There can be more left than it seemed
                if purpose == Purpose::Remove
                    && let Some(ref merged) = merged
                {
                    let space = self.txn.space_for_removal(merged.len())?;
                    is_short = space == SpaceForRemoval::TooLittle;
                    writes_blob = !is_short;
                }
            }

            if !writes_blob {
                self.use_recent(purpose)?;
                if is_short {
                    let new = clusters.st_with(&cluster, |bytes| {
                        let blob = match bytes {
                            Some(bytes) => Some(ClusterBlobRef::new(bytes, pq_len, dim)?),
                            None => None,
                        };
                        Ok(removal_rows(blob.as_ref(), &rows, &removed, changes))
                    })?;
                    if new.uses_removed && !self.config.has_removed {
                        self.config.has_removed = true;
                        self.write_config(purpose)?;
                    }
                    let mut recent = self.txn.open_storage_table(recent_table(&rn))?;
                    for key in new.delete {
                        recent.st_remove(&key)?;
                    }
                    for (key, value) in new.insert {
                        recent.st_insert_for_removal(&key, &value.as_slice())?;
                    }
                    continue;
                }
                let mut recent = self.txn.open_storage_table(recent_table(&rn))?;
                for change in changes {
                    let codes = change.codes.as_deref().unwrap_or_default();
                    let key = PostingKey::new(cluster, change.id);
                    purpose.store(&mut recent, &key, &codes)?;
                }
                continue;
            }
            match merged {
                Some(merged) => purpose.store(&mut clusters, &cluster, &merged.as_slice())?,
                None => {
                    clusters.st_remove(&cluster)?;
                }
            }
            if !rows.is_empty() || !removed.is_empty() {
                let mut recent = self.txn.open_storage_table(recent_table(&rn))?;
                for key in rows
                    .iter()
                    .map(|row| row.0.value())
                    .chain(removed.rows(cluster))
                {
                    recent.st_remove(&key)?;
                }
            }
        }
        Ok(())
    }

    /// Whether there is space for writing the blob of a cluster that vectors are removed
    /// from.
    #[allow(clippy::cast_possible_truncation)]
    fn space_for_smaller_blob(
        &self,
        blob_len: Option<usize>,
        rows: &[RecentRow],
        removed: &Removed,
        changes: &[ClusterChange],
    ) -> crate::Result<SpaceForRemoval> {
        let without_codes = rows.iter().filter(|(_, codes)| codes.value().is_empty());
        let count = without_codes.count() + removed.count() + changes.len();
        let pq_len = self.config.num_subvectors as u16;
        match least_blob_len(blob_len, count, pq_len) {
            Some(len) => self.txn.space_for_removal(len),
            // Nothing may be left, and deleting the blob needs no space
            None => Ok(SpaceForRemoval::Kept),
        }
    }

    fn load_centroids(&mut self) -> crate::Result<Vec<f32>> {
        if let Some(ref c) = self.centroids {
            return Ok(c.clone());
        }
        let data = self.read_centroids()?;
        self.centroids = Some(data.clone());
        Ok(data)
    }

    fn read_centroids(&self) -> crate::Result<Vec<f32>> {
        let dim = self.config.dim as usize;
        let k = self.config.num_clusters as usize;
        let tn = centroids_name(&self.name);
        let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
        let table = self.txn.open_storage_table(def)?;

        // Not pre-allocated: `k` and `dim` come from the file, while each row
        // read below is known to exist.
        let mut flat = Vec::new();
        for c in 0..k {
            #[allow(clippy::cast_possible_truncation)]
            let guard = table.st_get(&(c as u32))?.ok_or_else(|| {
                StorageError::Corrupted(alloc::format!(
                    "IVF-PQ '{}': missing centroid {c}",
                    self.name,
                ))
            })?;
            let raw = guard.value();
            let expected_bytes = dim * 4;
            if raw.len() != expected_bytes {
                return Err(StorageError::Corrupted(alloc::format!(
                    "IVF-PQ '{}': centroid {c} byte length {} != expected {expected_bytes} (dim={dim})",
                    self.name,
                    raw.len(),
                )));
            }
            for chunk in raw.chunks_exact(4) {
                if let Ok(bytes) = chunk.try_into() {
                    flat.push(f32::from_le_bytes(bytes));
                }
            }
        }
        Ok(flat)
    }

    fn load_codebooks(&mut self) -> crate::Result<Codebooks> {
        if let Some(ref cb) = self.codebooks {
            return Ok(cb.clone());
        }
        let cb = self.read_codebooks()?;
        self.codebooks = Some(cb.clone());
        Ok(cb)
    }

    fn read_codebooks(&self) -> crate::Result<Codebooks> {
        let m = self.config.num_subvectors as usize;
        let sd = self.config.sub_dim();
        let tn = codebooks_name(&self.name);
        let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
        let table = self.txn.open_storage_table(def)?;

        let mut data = Vec::new();
        for i in 0..m {
            #[allow(clippy::cast_possible_truncation)]
            let guard = table.st_get(&(i as u32))?.ok_or_else(|| {
                StorageError::Corrupted(alloc::format!(
                    "IVF-PQ '{}': missing codebook {i}",
                    self.name,
                ))
            })?;
            data.extend_from_slice(&read_codebook(&self.name, i, guard.value(), sd)?);
        }

        Ok(Codebooks {
            data,
            num_subvectors: m,
            sub_dim: sd,
        })
    }
}

// ---------------------------------------------------------------------------
// Shared reranking from cluster blobs (on-demand reads)
// ---------------------------------------------------------------------------

/// Rerank candidates by reading raw vectors from the separate vectors table.
///
/// Optimizations over naive per-candidate lookup:
/// 1. Sort candidates by `vector_id` for B-tree page cache locality.
/// 2. Reuse a single f32 buffer via `bytes_to_f32_buf` (one allocation total).
macro_rules! impl_rerank_from_vectors {
    ($fn_name:ident, $trait_bound:path) => {
        #[allow(clippy::too_many_arguments)]
        fn $fn_name<S: $trait_bound>(
            txn: &S,
            query: &[f32],
            candidates: &[Neighbor<u64>],
            index_name: &str,
            dim: usize,
            metric: DistanceMetric,
            k: usize,
        ) -> crate::Result<Vec<Neighbor<u64>>> {
            let vn = vectors_name(index_name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let vt = txn.open_storage_table(vdef)?;

            // Sort by vector_id for sequential B-tree access.
            let mut sorted_cands: Vec<&Neighbor<u64>> = candidates.iter().collect();
            sorted_cands.sort_unstable_by_key(|c| c.key);

            let expected_bytes = dim * 4;
            let mut raw_buf = vec![0.0f32; dim];
            let mut results: Vec<Neighbor<u64>> = Vec::with_capacity(sorted_cands.len());
            for cand in &sorted_cands {
                if let Some(guard) = vt.st_get(&cand.key)? {
                    let raw = guard.value();
                    if raw.len() == expected_bytes {
                        bytes_to_f32_buf(raw, &mut raw_buf);
                        results.push(Neighbor {
                            key: cand.key,
                            distance: metric.compute(query, &raw_buf),
                        });
                    }
                }
            }

            results.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));
            results.truncate(k);
            Ok(results)
        }
    };
}

impl_rerank_from_vectors!(rerank_from_vectors_table, StorageRead);
impl_rerank_from_vectors!(rerank_from_vectors_table_write, StorageWrite);

/// Search the vectors that are in no cluster. `query` is normalized if the
/// metric needs it.
macro_rules! impl_exact_search {
    ($fn_name:ident, $trait_bound:path) => {
        fn $fn_name<S: $trait_bound>(
            txn: &S,
            query: &[f32],
            index_name: &str,
            config: &IndexConfig,
            params: &SearchParams,
        ) -> crate::Result<Vec<Neighbor<u64>>> {
            // The tables of an index that was never written to may be missing
            if config.num_vectors == 0 || params.k == 0 {
                return Ok(Vec::new());
            }
            let vn = vectors_name(index_name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let vectors = txn.open_storage_table(vdef)?;
            let an = assignments_name(index_name);
            let adef = TableDefinition::<u64, u32>::new_internal(&an);
            let assignments = txn.open_storage_table(adef)?;
            let filter = match params.filter {
                Some(ref filter) => {
                    let mn = vector_meta_name(index_name);
                    let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
                    Some((filter, txn.open_storage_table(mdef)?))
                }
                None => None,
            };

            exact::search(
                index_name,
                vectors.st_range(None, None, true, true)?,
                assignments.st_range(None, None, true, true)?,
                query,
                config.metric,
                params.k,
                // Vectors without metadata do not match, as in the clusters
                |id| match filter {
                    Some((filter, ref metadata)) => Ok(metadata
                        .st_get(&id)?
                        .is_some_and(|bytes| passes_filter(bytes.value(), filter))),
                    None => Ok(true),
                },
            )
        }
    };
}

impl_exact_search!(exact_search, StorageRead);
impl_exact_search!(exact_search_write, StorageWrite);

// ---------------------------------------------------------------------------
// ReadOnlyIvfPqIndex -- read-only index handle
// ---------------------------------------------------------------------------

/// A read-only IVF-PQ index.
///
/// Centroids and codebooks are loaded into memory at open time.
pub struct ReadOnlyIvfPqIndex {
    config: IndexConfig,
    name: String,
    exact_limit: u64,
    /// For searches that do not say how many clusters to probe
    nprobe: u32,
    /// Identifies the model while vectors are moved into the clusters
    model_id: Option<u64>,
    /// Empty if the index was never trained
    centroids: Vec<f32>,
    codebooks: Codebooks,
    #[cfg(feature = "metrics")]
    db_metrics: Arc<DbMetrics>,
}

impl ReadOnlyIvfPqIndex {
    /// Open. Called by `ReadTransaction::open_ivfpq_index`.
    pub(crate) fn open<R: StorageRead>(
        txn: &R,
        definition: &IvfPqIndexDefinition,
        #[cfg(feature = "metrics")] db_metrics: Arc<DbMetrics>,
    ) -> crate::Result<Self> {
        let index = Self::load(
            txn,
            String::from(definition.name()),
            definition.exact_limit(),
            definition.nprobe(),
            #[cfg(feature = "metrics")]
            db_metrics,
        )?;
        check_definition(definition, &index.config)?;
        Ok(index)
    }

    fn load<R: StorageRead>(
        txn: &R,
        name: String,
        exact_limit: u64,
        nprobe: u32,
        #[cfg(feature = "metrics")] db_metrics: Arc<DbMetrics>,
    ) -> crate::Result<Self> {
        let (config, model_id) = Self::read_config(txn, &name)?;
        let model = if config.has_model() {
            Self::read_model(txn, &name, &config)?
        } else {
            Model {
                centroids: Vec::new(),
                codebooks: Codebooks {
                    data: Vec::new(),
                    num_subvectors: config.num_subvectors as usize,
                    sub_dim: config.sub_dim(),
                },
            }
        };
        Ok(Self {
            config,
            name,
            exact_limit,
            nprobe,
            model_id,
            centroids: model.centroids,
            codebooks: model.codebooks,
            #[cfg(feature = "metrics")]
            db_metrics,
        })
    }

    pub(super) fn read_config<R: StorageRead>(
        txn: &R,
        name: &str,
    ) -> crate::Result<(IndexConfig, Option<u64>)> {
        let mn = meta_name(name);
        let md = TableDefinition::<&str, &[u8]>::new_internal(&mn);
        let mt = txn.open_storage_table(md)?;

        let config = match mt.st_get(&"config")? {
            Some(guard) => {
                let config = decode_index_config(guard.value());
                validate_config(&config)?;
                config
            }
            None => {
                return Err(StorageError::index_not_trained(alloc::format!(
                    "{name} (missing config)",
                )));
            }
        };
        let model_id = if config.state == STATE_CONVERTING {
            let id = mt.st_get(&MODEL_KEY)?.ok_or_else(|| {
                StorageError::Corrupted(alloc::format!("IVF-PQ '{name}': missing model id"))
            })?;
            Some(decode_model_id(name, id.value())?)
        } else {
            None
        };
        Ok((config, model_id))
    }

    pub(super) fn read_model<R: StorageRead>(
        txn: &R,
        name: &str,
        config: &IndexConfig,
    ) -> crate::Result<Model> {
        let dim = config.dim as usize;
        let num_clusters = config.num_clusters as usize;
        let centroids = {
            let tn = centroids_name(name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let table = txn.open_storage_table(def)?;
            // Not pre-allocated: both factors come from the file, while each
            // row read below is known to exist.
            let mut flat = Vec::new();
            for c in 0..num_clusters {
                #[allow(clippy::cast_possible_truncation)]
                let guard = table.st_get(&(c as u32))?.ok_or_else(|| {
                    StorageError::Corrupted(
                        alloc::format!("IVF-PQ '{name}': missing centroid {c}",),
                    )
                })?;
                let raw = guard.value();
                if raw.len() % 4 != 0 || raw.len() / 4 != dim {
                    return Err(StorageError::Corrupted(alloc::format!(
                        "IVF-PQ '{name}': centroid {c} byte length {} does not match dim {dim}",
                        raw.len(),
                    )));
                }
                for chunk in raw.chunks_exact(4) {
                    if let Ok(bytes) = chunk.try_into() {
                        flat.push(f32::from_le_bytes(bytes));
                    }
                }
            }
            flat
        };

        // Load PQ codebooks.
        let codebooks = {
            let num_subvectors = config.num_subvectors as usize;
            let sub_dim = config.sub_dim();
            let tn = codebooks_name(name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let table = txn.open_storage_table(def)?;
            let mut data = Vec::new();
            for m in 0..num_subvectors {
                #[allow(clippy::cast_possible_truncation)]
                let guard = table.st_get(&(m as u32))?.ok_or_else(|| {
                    StorageError::Corrupted(
                        alloc::format!("IVF-PQ '{name}': missing codebook {m}",),
                    )
                })?;
                data.extend_from_slice(&read_codebook(name, m, guard.value(), sub_dim)?);
            }
            Codebooks {
                data,
                num_subvectors,
                sub_dim,
            }
        };

        Ok(Model {
            centroids,
            codebooks,
        })
    }

    /// Returns the index configuration.
    pub fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Whether [`Database::train_ivfpq_index`](crate::Database::train_ivfpq_index)
    /// has something to do. See [`IvfPqIndexDefinition::with_exact_limit`].
    pub fn training_due(&self) -> bool {
        self.config.training_due(self.exact_limit)
    }

    /// Search for nearest neighbors: the exact ones as long as the index is not
    /// trained, approximate ones afterwards.
    ///
    /// Distances for [`DistanceMetric::Cosine`] are one minus the cosine. Fails if
    /// `query` is a zero vector then.
    pub fn search<R: StorageRead>(
        &self,
        txn: &R,
        query: &[f32],
        params: &SearchParams,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        // The handle may be older or newer than this transaction, and vectors
        // may have been moved in between.
        let (config, model_id) = Self::read_config(txn, &self.name)?;
        if config.state == self.config.state
            && model_id == self.model_id
            && config.has_same_model(&self.config)
        {
            return self.search_current(txn, &config, query, params);
        }
        let current = Self::load(
            txn,
            self.name.clone(),
            self.exact_limit,
            self.nprobe,
            #[cfg(feature = "metrics")]
            Arc::clone(&self.db_metrics),
        )?;
        current.search_current(txn, &config, query, params)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn search_current<R: StorageRead>(
        &self,
        txn: &R,
        config: &IndexConfig,
        query: &[f32],
        params: &SearchParams,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        let query = prepare_query(&self.name, &self.config, query)?;
        let q = &*query;
        let dim = q.len();

        let exact = if self.config.has_unassigned() {
            exact_search(txn, q, &self.name, config, params)?
        } else {
            Vec::new()
        };
        if !self.config.has_model() {
            #[cfg(feature = "metrics")]
            self.db_metrics
                .vector_searches
                .fetch_add(1, portable_atomic::Ordering::Relaxed);
            return Ok(exact);
        }

        let nprobe = probes_of(params, self.nprobe, &self.config);
        let probes = kmeans::nearest_clusters(
            q,
            &self.centroids,
            dim,
            self.config.num_clusters as usize,
            nprobe,
            self.config.metric,
            params.diversity,
        );

        let cap = if params.rerank && self.config.store_raw_vectors {
            params.candidates.max(params.k).min(MAX_RERANK_CANDIDATES)
        } else {
            params.k
        };
        let pq_len = self.config.num_subvectors as u16;
        let metric = self.config.metric;
        let want_rerank = params.rerank && self.config.store_raw_vectors;
        let mut scanner =
            ClusterScanner::new(&self.name, q, &self.centroids, &self.codebooks, metric, cap);

        {
            let tn = clusters_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let table = txn.open_storage_table(def)?;

            let rn = recent_name(&self.name);
            let recent = if config.has_recent {
                Some(txn.open_storage_table(recent_table(&rn))?)
            } else {
                None
            };

            let filter = match params.filter {
                Some(ref filter) => {
                    let mn = vector_meta_name(&self.name);
                    let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
                    Some((filter, txn.open_storage_table(mdef)?))
                }
                None => None,
            };

            for &(cid, _) in &probes {
                let rows = match recent {
                    Some(ref recent) => Some(recent.st_range(
                        Some(&PostingKey::cluster_start(cid)),
                        Some(&PostingKey::cluster_end(cid)),
                        true,
                        true,
                    )?),
                    None => None,
                };
                let removed = match recent {
                    Some(ref recent) if config.has_removed => {
                        let (first, last) = Removed::keys(cid);
                        let rows = recent.st_range(Some(&first), Some(&last), true, true)?;
                        Removed::read(&self.name, rows)?
                    }
                    _ => Removed::default(),
                };
                table.st_with(&cid, |blob| {
                    let blob = match blob {
                        Some(bytes) => Some(ClusterBlobRef::new(bytes, pq_len, dim)?),
                        None => None,
                    };
                    scanner.scan(
                        cid,
                        blob.as_ref(),
                        rows.into_iter().flatten(),
                        &removed,
                        // Vectors without metadata do not match any filter
                        |id| match filter {
                            Some((filter, ref metadata)) => Ok(metadata
                                .st_get(&id)?
                                .is_some_and(|bytes| passes_filter(bytes.value(), filter))),
                            None => Ok(true),
                        },
                    )
                })?;
            }
        }
        let heap = scanner.heap;

        #[cfg(feature = "metrics")]
        self.db_metrics
            .vector_searches
            .fetch_add(1, portable_atomic::Ordering::Relaxed);

        let found = if want_rerank {
            let sorted = heap.into_sorted();
            rerank_from_vectors_table(txn, q, &sorted, &self.name, dim, metric, params.k)?
        } else {
            nearest_by_codes(heap, metric, params.k)
        };
        Ok(exact::merge(found, exact, params.k))
    }
}

// ---------------------------------------------------------------------------
// CandidateHeap -- fixed-size max-heap for top-k tracking
// ---------------------------------------------------------------------------

pub(super) struct CandidateHeap {
    capacity: usize,
    heap: BinaryHeap<CandidateEntry>,
}

#[derive(PartialEq)]
struct CandidateEntry {
    vector_id: u64,
    distance: f32,
}

impl Eq for CandidateEntry {}

impl PartialOrd for CandidateEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for CandidateEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.vector_id.cmp(&other.vector_id))
    }
}

impl CandidateHeap {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            // Not more, as the caller may ask for more vectors than there are
            heap: BinaryHeap::with_capacity(capacity.min(4096)),
        }
    }

    /// Distance of the current k-th best candidate, or `None` while the heap
    /// still has spare capacity.
    ///
    /// While not full every candidate is admitted, so there is no threshold to
    /// prune against. Once full, `push` admits only distances strictly less
    /// than this value, which makes it an exact pruning bound.
    #[inline]
    pub(super) fn worst_distance(&self) -> Option<f32> {
        if self.heap.len() < self.capacity {
            return None;
        }
        self.heap.peek().map(|e| e.distance)
    }

    pub(super) fn push(&mut self, vector_id: u64, distance: f32) {
        if self.heap.len() < self.capacity {
            self.heap.push(CandidateEntry {
                vector_id,
                distance,
            });
        } else if let Some(worst) = self.heap.peek()
            && distance < worst.distance
        {
            self.heap.pop();
            self.heap.push(CandidateEntry {
                vector_id,
                distance,
            });
        }
    }

    pub(super) fn into_sorted(self) -> Vec<Neighbor<u64>> {
        let mut items: Vec<Neighbor<u64>> = self
            .heap
            .into_iter()
            .map(|e| Neighbor {
                key: e.vector_id,
                distance: e.distance,
            })
            .collect();
        items.sort_unstable_by(exact::nearest_first);
        items
    }
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

/// Encode a slice of f32s into LE bytes.
///
/// On little-endian targets this is a direct memcpy; on big-endian it
/// converts each float individually.
#[inline]
fn f32_slice_to_le_bytes(floats: &[f32]) -> Vec<u8> {
    let byte_len = floats.len() * 4;
    let mut out = vec![0u8; byte_len];
    #[cfg(target_endian = "little")]
    {
        // SAFETY: On LE targets f32 memory layout matches LE byte order.
        // `floats` has `floats.len() * 4` bytes, `out` has the same size.
        // Both pointers are valid and non-overlapping (Vec owns its buffer).
        unsafe {
            core::ptr::copy_nonoverlapping(
                floats.as_ptr().cast::<u8>(),
                out.as_mut_ptr(),
                byte_len,
            );
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (i, &f) in floats.iter().enumerate() {
            let b = f.to_le_bytes();
            out[i * 4..i * 4 + 4].copy_from_slice(&b);
        }
    }
    out
}

/// Decode LE f32s from `bytes` into the pre-allocated `buf`.
/// Caller must ensure `bytes.len() == buf.len() * 4`.
#[inline]
pub(super) fn bytes_to_f32_buf(bytes: &[u8], buf: &mut [f32]) {
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        // chunks_exact guarantees exactly 4 bytes per chunk.
        buf[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
}

#[cfg(test)]
mod points_per_centroid_tests {
    use super::{MIN_POINTS_PER_CENTROID, is_adequately_trained, warn_if_undertrained};

    /// The condition the warning fires on: a request far larger than the
    /// training set, which yields one point per centroid. Every centroid then
    /// sits on a training vector, residuals collapse towards zero, and the PQ
    /// stage trains on that degenerate set -- while reporting success.
    #[test]
    fn an_oversized_request_is_flagged() {
        assert!(!is_adequately_trained(1024, 100));
        assert!(!is_adequately_trained(4, 2));
        // Just below the boundary.
        assert!(!is_adequately_trained(20, 200 - 1));
    }

    /// A request the data supports must not be flagged. This is the case every
    /// existing caller is in, so the check has to be quiet for them.
    #[test]
    fn a_supported_request_is_not_flagged() {
        assert!(is_adequately_trained(4, 200));
        assert!(is_adequately_trained(256, 20_000));
        assert!(is_adequately_trained(512, 25_000));
        // Exactly at the boundary is adequate.
        assert!(is_adequately_trained(20, 20 * MIN_POINTS_PER_CENTROID));
    }

    /// Degenerate inputs must not divide by zero. `train` rejects an empty
    /// training set before reaching this, and `validate_config` rejects
    /// `num_clusters == 0`, but the check should not lean on either.
    #[test]
    fn degenerate_inputs_do_not_panic() {
        assert!(is_adequately_trained(0, 0));
        assert!(is_adequately_trained(0, 100));
        assert!(!is_adequately_trained(1, 0));
        warn_if_undertrained("t", 0, 0);
        warn_if_undertrained("t", 1024, 0);
        warn_if_undertrained("t", 0, 100);
    }

    /// The clamp is deliberately NOT applied: `train` supports training with
    /// fewer vectors than clusters and records the reduced count, and three
    /// integration tests depend on that. Changing it is a public-behaviour
    /// decision, not a drive-by.
    #[test]
    fn the_check_only_reports() {
        // Calling it is a no-op from the caller's point of view.
        warn_if_undertrained("t", 1024, 100);
    }
}

#[cfg(test)]
mod magnitude_limit_tests {
    use super::magnitude_limit;

    /// The bound must admit anything a real embedding could contain. Model
    /// outputs are normalised or at most single digits; this allows 17 orders
    /// of magnitude more than that.
    #[test]
    fn real_embedding_magnitudes_are_accepted() {
        for dim in [8usize, 128, 384, 768, 1536, 4096] {
            let limit = magnitude_limit(dim);
            assert!(
                limit > 1e15,
                "dim {dim}: limit {limit:e} is too strict for legitimate data"
            );
        }
    }

    /// And it must actually prevent the overflow it exists for: the worst-case
    /// squared distance at the limit has to stay representable.
    #[test]
    fn the_limit_keeps_squared_distances_representable() {
        for dim in [1usize, 8, 128, 384, 768, 1536, 4096, 65536] {
            let limit = magnitude_limit(dim);
            // Worst case: every component differs by 2 * limit.
            let diff = 2.0f32 * limit;
            #[allow(clippy::cast_precision_loss)]
            let worst = (dim as f32) * diff * diff;
            assert!(
                worst.is_finite(),
                "dim {dim}: worst-case squared distance overflowed at limit {limit:e}"
            );
        }
    }

    /// A value just past the limit is what the validator rejects; confirm the
    /// overflow it is guarding against is real rather than theoretical.
    #[test]
    fn just_past_the_limit_does_overflow() {
        let dim = 1536usize;
        let limit = magnitude_limit(dim);
        // 3e38 is finite but far beyond the limit -- the case the fuzzer found.
        let huge = 3.0e38f32;
        assert!(huge.is_finite());
        assert!(huge > limit);
        assert!(
            !(huge * huge).is_finite(),
            "squaring a value past the limit must overflow, otherwise the bound is pointless"
        );
    }
}

#[cfg(test)]
mod stored_config_tests {
    use super::*;
    use crate::ivfpq::metadata::MetadataValue;
    use crate::{Database, ReadableDatabase, ReadableTable};

    const INDEX: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("stored", 8, 2, 2, DistanceMetric::EuclideanSq);

    fn trained_db() -> Database {
        let db = Database::builder()
            .create_with_backend(crate::backends::InMemoryBackend::new())
            .unwrap();
        let vectors: Vec<(u64, Vec<f32>)> = (0..40u16)
            .map(|i| (u64::from(i), vec![f32::from(i); 8]))
            .collect();
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&INDEX).unwrap();
            index.train(vectors.clone().into_iter(), 5).unwrap();
            index.insert_batch(vectors.into_iter()).unwrap();
        }
        txn.commit().unwrap();
        db
    }

    fn tamper(db: &Database, change: impl FnOnce(&mut IndexConfig)) {
        let txn = db.begin_write().unwrap();
        {
            let name = meta_name("stored");
            let mut table = txn
                .open_table(TableDefinition::<&str, &[u8]>::new_internal(&name))
                .unwrap();
            let mut config = {
                let stored = table.get(&"config").unwrap().unwrap();
                decode_index_config(stored.value())
            };
            change(&mut config);
            table
                .insert(&"config", encode_index_config(&config).as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
    }

    fn assert_refused(db: &Database) {
        let txn = db.begin_read().unwrap();
        assert!(txn.open_ivfpq_index(&INDEX).is_err());
        let txn = db.begin_write().unwrap();
        let refused = match txn.open_ivfpq_index(&INDEX) {
            Ok(mut index) => index.search(&[0.0; 8], &SearchParams::top_k(3)).is_err(),
            Err(_) => true,
        };
        assert!(refused);
    }

    /// 65538 truncates to 2 in 16 bits, the real number of codes. The search
    /// loop then read 64 KiB past the end of every vector's codes.
    #[test]
    fn a_subvector_count_that_wraps_is_refused() {
        let db = trained_db();
        tamper(&db, |config| config.num_subvectors = 65_538);
        assert_refused(&db);
        tamper(&db, |config| config.dim = 65_538 * 4);
        assert_refused(&db);
    }

    /// These sizes used to be allocated before anything was read.
    #[test]
    fn huge_dimensions_are_refused_without_allocating() {
        let db = trained_db();
        tamper(&db, |config| config.num_clusters = u32::MAX);
        assert_refused(&db);
        tamper(&db, |config| {
            config.num_clusters = 2;
            config.dim = u32::MAX - 1;
        });
        assert_refused(&db);
    }

    #[test]
    fn a_new_index_with_too_many_subvectors_is_refused() {
        let db = trained_db();
        let txn = db.begin_write().unwrap();
        let wide =
            IvfPqIndexDefinition::new("wide", 65_536, 1, 65_536, DistanceMetric::EuclideanSq);
        assert!(txn.open_ivfpq_index(&wide).is_err());
    }

    /// The attacker controls `note`; the application adds `tenant`.
    #[test]
    fn a_long_value_cannot_forge_a_metadata_field() {
        use crate::ivfpq::metadata::MetadataFilter;
        use alloc::boxed::Box;

        let mut forged = MetadataMap::new();
        forged.insert("tenant", MetadataValue::String(String::from("victim")));
        let field = forged.encode().split_off(3);
        // The stored length wraps to zero, so decoding resumes at the payload.
        let mut note = field;
        note.resize(65_536, 0);
        let mut metadata = MetadataMap::new();
        metadata.insert("note", MetadataValue::Bytes(note));
        metadata.insert("tenant", MetadataValue::String(String::from("attacker")));

        let filter = MetadataFilter::Eq(
            String::from("tenant"),
            MetadataValue::String(String::from("victim")),
        );
        assert!(!crate::ivfpq::metadata::passes_filter(
            &metadata.encode(),
            &MetadataFilter::Or(Box::new(filter.clone()), Box::new(filter)),
        ));

        let db = trained_db();
        let txn = db.begin_write().unwrap();
        let mut index = txn.open_ivfpq_index(&INDEX).unwrap();
        assert!(index.insert_metadata(1, &metadata).is_err());
        metadata.insert("note", MetadataValue::Bytes(vec![1; 65_535]));
        index.insert_metadata(1, &metadata).unwrap();
    }
}
