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
use crate::storage_traits::{ReadTable, StorageRead, StorageWrite, WriteTable};
use crate::vector_ops::{DistanceMetric, Neighbor, dot_product, l2_normalize};

use super::adc::{IntAdcTable, uses_query_residual};
use super::cluster_blob::{BlobRemoval, ClusterBlobRef, merge_into_blob, remove_from_blob};
use super::config::{
    FORMAT_V0_LEGACY, IndexConfig, IvfPqIndexDefinition, STATE_TRAINED, SearchParams,
};
use super::kmeans;
use super::metadata::{MetadataMap, passes_filter};

use super::pq::{self, Codebooks};
use super::types::{decode_index_config, encode_index_config};

/// Owned entry for cluster blob operations: `(vector_id, pq_codes, optional_raw_bytes)`.
type OwnedBlobEntry = (u64, Vec<u8>, Option<Vec<u8>>);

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

fn meta_name(name: &str) -> String {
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
fn vectors_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:vectors")
}
fn assignments_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:assignments")
}
fn vector_meta_name(name: &str) -> String {
    alloc::format!("__ivfpq:{name}:vector_meta")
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
    // Cluster blobs record the number of codes per vector in 16 bits.
    if u16::try_from(config.num_subvectors).is_err() {
        return Err(StorageError::invalid_index_config(alloc::format!(
            "IVF-PQ: num_subvectors ({}) must be at most {}",
            config.num_subvectors,
            u16::MAX,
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

// ---------------------------------------------------------------------------
// IvfPqIndex -- writable index handle
// ---------------------------------------------------------------------------

/// A writable IVF-PQ index bound to a storage write transaction.
///
/// Obtained via [`crate::WriteTransaction::open_ivfpq_index`].
///
/// The index configuration (including `num_vectors` count) is persisted
/// automatically when the index handle is dropped. You can also call
/// [`flush`](Self::flush) to persist explicitly at any point.
pub struct IvfPqIndex<'txn, T: StorageWrite> {
    txn: &'txn T,
    pub(crate) config: IndexConfig,
    name: String,
    /// The cluster count from the original definition, before any clamping.
    /// Used by re-training to restore the user's requested cluster count.
    requested_num_clusters: u32,
    centroids: Option<Vec<f32>>,
    codebooks: Option<Codebooks>,
    /// Tracks whether config has been modified since last persist.
    config_dirty: bool,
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
        }

        let requested_num_clusters = definition.num_clusters();

        Ok(Self {
            txn,
            config,
            name,
            requested_num_clusters,
            centroids: None,
            codebooks: None,
            config_dirty: false,
            observer,
            #[cfg(feature = "metrics")]
            db_metrics,
        })
    }

    /// Returns the current index configuration.
    pub fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Persist any pending configuration changes to the meta table.
    ///
    /// This is called automatically on drop, but you can call it explicitly
    /// if you need to guarantee the config is written at a specific point.
    pub fn flush(&mut self) -> crate::Result<()> {
        if self.config_dirty {
            self.persist_config_inner()?;
            self.config_dirty = false;
        }
        Ok(())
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
    /// Re-training is supported: calling `train()` again replaces the centroids
    /// and codebooks, and **clears all existing postings, assignments, and raw
    /// vectors**. You must re-insert all vectors after re-training.
    pub fn train<I>(&mut self, training_vectors: I, max_iter: usize) -> crate::Result<()>
    where
        I: Iterator<Item = (u64, Vec<f32>)>,
    {
        validate_config(&self.config)?;
        let dim = self.config.dim as usize;
        // Always use the definition's requested cluster count so re-training
        // doesn't get stuck at a previously clamped value.
        let num_clusters = self.requested_num_clusters as usize;
        let num_subvectors = self.config.num_subvectors as usize;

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

        let n = flat.len() / dim;
        if n == 0 {
            return Err(StorageError::invalid_index_config(alloc::format!(
                "IVF-PQ '{}': no training vectors provided",
                self.name,
            )));
        }

        // 1. Train IVF centroids.
        warn_if_undertrained(&self.name, num_clusters, n);
        let centroid_data = kmeans::kmeans(&flat, dim, num_clusters, max_iter, self.config.metric);
        // Relabel so spatially adjacent centroids get adjacent cluster IDs.
        // Cluster blobs are keyed by ID in a B-tree, so this turns the
        // `nprobe` reads of a search into a near-sequential run instead of
        // scattered lookups. Done before any assignment, so it cannot affect
        // which clusters a query probes -- recall is unchanged.
        let centroid_data =
            kmeans::reorder_centroids_for_locality(&centroid_data, dim, self.config.metric);

        // kmeans clamps k to min(requested, n). Update config to reflect the
        // actual number of centroids so that subsequent opens don't try to
        // read centroids that were never persisted.
        let actual_k = centroid_data.len() / dim;
        let old_k = self.config.num_clusters as usize;
        #[allow(clippy::cast_possible_truncation)]
        {
            self.config.num_clusters = actual_k as u32;
        }

        // 2. Compute residuals (vector - assigned centroid) for PQ training.
        //    Residual encoding is the standard Faiss IVFADC approach: PQ
        //    codebooks learn to quantize the *offset from the centroid* rather
        //    than the raw vector. This concentrates PQ precision on the
        //    intra-cluster structure, dramatically improving recall.
        let mut residuals = Vec::with_capacity(flat.len());
        for i in 0..n {
            let vec_slice = &flat[i * dim..(i + 1) * dim];
            let (cid, _) = kmeans::assign_nearest(
                vec_slice,
                &centroid_data,
                dim,
                actual_k,
                self.config.metric,
            );
            let c_offset = cid as usize * dim;
            for d in 0..dim {
                residuals.push(vec_slice[d] - centroid_data[c_offset + d]);
            }
        }

        // 3. Train PQ codebooks on residuals.
        let codebooks_trained = pq::train_codebooks(
            &residuals,
            dim,
            num_subvectors,
            max_iter,
            self.config.metric,
        )?;

        // 4. Clear stale data from a previous training cycle.
        self.clear_stale_training_data(old_k, actual_k)?;

        // 5. Persist new centroids.
        {
            let tn = centroids_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            for c in 0..actual_k {
                let bytes = f32_slice_to_le_bytes(&centroid_data[c * dim..(c + 1) * dim]);
                #[allow(clippy::cast_possible_truncation)]
                table.st_insert(&(c as u32), &bytes.as_slice())?;
            }
        }

        // 6. Persist PQ codebooks.
        {
            let tn = codebooks_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            for m in 0..num_subvectors {
                let bytes = codebooks_trained.serialize_codebook(m);
                #[allow(clippy::cast_possible_truncation)]
                table.st_insert(&(m as u32), &bytes.as_slice())?;
            }
        }

        // 7. Update config -- persist immediately since training is a major event.
        self.config.state = STATE_TRAINED;
        self.config.num_vectors = 0;
        self.persist_config_inner()?;
        self.config_dirty = false;

        self.centroids = Some(centroid_data);
        self.codebooks = Some(codebooks_trained);

        Ok(())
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
        validate_config(&self.config)?;
        let dim = self.config.dim as usize;
        let num_clusters = self.requested_num_clusters as usize;
        let num_subvectors = self.config.num_subvectors as usize;

        let mut flat: Vec<f32> = Vec::new();
        let mut count = 0usize;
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
            count += 1;
        }
        let p = TrainProgress::CollectingVectors { count };
        progress(&p);
        self.observer.on_train_progress(&self.name, &p);

        let n = flat.len() / dim;
        if n == 0 {
            return Err(StorageError::invalid_index_config(alloc::format!(
                "IVF-PQ '{}': no training vectors provided",
                self.name,
            )));
        }

        let p = TrainProgress::TrainingCentroids {
            num_clusters,
            num_vectors: n,
        };
        progress(&p);
        self.observer.on_train_progress(&self.name, &p);
        warn_if_undertrained(&self.name, num_clusters, n);
        let centroid_data = kmeans::kmeans(&flat, dim, num_clusters, max_iter, self.config.metric);
        // See train(): locality relabelling, recall-neutral.
        let centroid_data =
            kmeans::reorder_centroids_for_locality(&centroid_data, dim, self.config.metric);

        let actual_k = centroid_data.len() / dim;
        let old_k = self.config.num_clusters as usize;
        #[allow(clippy::cast_possible_truncation)]
        {
            self.config.num_clusters = actual_k as u32;
        }

        let p = TrainProgress::ComputingResiduals { num_vectors: n };
        progress(&p);
        self.observer.on_train_progress(&self.name, &p);
        let mut residuals = Vec::with_capacity(flat.len());
        for i in 0..n {
            let vec_slice = &flat[i * dim..(i + 1) * dim];
            let (cid, _) = kmeans::assign_nearest(
                vec_slice,
                &centroid_data,
                dim,
                actual_k,
                self.config.metric,
            );
            let c_offset = cid as usize * dim;
            for d in 0..dim {
                residuals.push(vec_slice[d] - centroid_data[c_offset + d]);
            }
        }

        let p = TrainProgress::TrainingCodebooks { num_subvectors };
        progress(&p);
        self.observer.on_train_progress(&self.name, &p);
        let codebooks_trained = pq::train_codebooks(
            &residuals,
            dim,
            num_subvectors,
            max_iter,
            self.config.metric,
        )?;

        self.clear_stale_training_data(old_k, actual_k)?;

        let p = TrainProgress::Persisting;
        progress(&p);
        self.observer.on_train_progress(&self.name, &p);
        {
            let tn = centroids_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            for c in 0..actual_k {
                let bytes = f32_slice_to_le_bytes(&centroid_data[c * dim..(c + 1) * dim]);
                #[allow(clippy::cast_possible_truncation)]
                table.st_insert(&(c as u32), &bytes.as_slice())?;
            }
        }

        {
            let tn = codebooks_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            for m in 0..num_subvectors {
                let bytes = codebooks_trained.serialize_codebook(m);
                #[allow(clippy::cast_possible_truncation)]
                table.st_insert(&(m as u32), &bytes.as_slice())?;
            }
        }

        self.config.state = STATE_TRAINED;
        self.config.num_vectors = 0;
        self.persist_config_inner()?;
        self.config_dirty = false;

        self.centroids = Some(centroid_data);
        self.codebooks = Some(codebooks_trained);

        let p = TrainProgress::Done;
        progress(&p);
        self.observer.on_train_progress(&self.name, &p);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Insert / Remove
    // -----------------------------------------------------------------------

    /// Insert a vector into the index. Index must be trained first.
    ///
    /// If `vector_id` already exists, the old entry is replaced (upsert semantics).
    /// Returns an error if the vector contains NaN or Inf values.
    #[allow(clippy::cast_possible_truncation)]
    pub fn insert(&mut self, vector_id: u64, vector: &[f32]) -> crate::Result<()> {
        self.ensure_trained()?;
        let dim = self.config.dim as usize;
        if vector.len() != dim {
            return Err(StorageError::dimension_mismatch(
                &self.name,
                dim,
                vector.len(),
            ));
        }
        validate_finite(vector, &self.name)?;

        let vec_owned;
        let vec_ref = if self.config.metric == DistanceMetric::Cosine {
            vec_owned = crate::vector_ops::l2_normalized(vector);
            &vec_owned
        } else {
            vector
        };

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

        let pq_len = self.config.num_subvectors as u16;

        // Remove from old cluster blob if moving clusters.
        if let Some(old_cid) = old_cluster
            && old_cid != cluster_id
        {
            self.remove_from_cluster_blob(old_cid, vector_id, pq_len)?;
        }

        // Merge into target cluster blob (PQ-only, no raw vectors).
        {
            let tn = clusters_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;

            let existing_blob = table.st_get(&cluster_id)?;
            let existing_ref = match existing_blob {
                Some(ref guard) => Some(ClusterBlobRef::new(guard.value(), pq_len, dim)?),
                None => None,
            };

            let mut new_entries: Vec<OwnedBlobEntry> = vec![(vector_id, pq_codes, None)];
            let merged = merge_into_blob(existing_ref.as_ref(), &mut new_entries, pq_len);
            drop(existing_blob);
            table.st_insert(&cluster_id, &merged.as_slice())?;
        }

        // Store raw vector separately for reranking.
        if self.config.store_raw_vectors {
            let raw_bytes = f32_slice_to_le_bytes(vec_ref);
            let vn = vectors_name(&self.name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let mut vt = self.txn.open_storage_table(vdef)?;
            vt.st_insert(&vector_id, &raw_bytes.as_slice())?;
        }

        // Update assignment.
        {
            let tn = assignments_name(&self.name);
            let def = TableDefinition::<u64, u32>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            table.st_insert(&vector_id, &cluster_id)?;
        }

        if old_cluster.is_none() {
            self.config.num_vectors = self.config.num_vectors.saturating_add(1);
            self.config_dirty = true;
        }
        Ok(())
    }

    /// Bulk insert vectors.
    ///
    /// Groups vectors by cluster and performs one blob read-modify-write per
    /// cluster touched, regardless of how many vectors go into it.
    ///
    /// If a `vector_id` already exists, the old entry is replaced (upsert
    /// semantics). The same applies within the batch: when an id appears more
    /// than once, the last occurrence wins.
    ///
    /// Every vector is validated before anything is written, so a batch that
    /// fails validation leaves the index unchanged.
    #[allow(clippy::cast_possible_truncation)]
    pub fn insert_batch<I>(&mut self, vectors: I) -> crate::Result<u64>
    where
        I: Iterator<Item = (u64, Vec<f32>)>,
    {
        self.ensure_trained()?;
        let dim = self.config.dim as usize;
        let centroids = self.load_centroids()?;
        let num_clusters = self.config.num_clusters as usize;
        let metric = self.config.metric;
        let store_raw = self.config.store_raw_vectors;
        let pq_len = self.config.num_subvectors as u16;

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

        // Phase 2: Record the new assignments and group entries by cluster.
        // grouped[cluster_id] = Vec<(vector_id, pq_codes, None)>  -- PQ only
        let mut grouped: Vec<Vec<OwnedBlobEntry>> = Vec::new();
        grouped.resize_with(num_clusters, Vec::new);

        // Raw vectors stored separately (vector_id, raw_bytes).
        let mut raw_vectors: Vec<(u64, Vec<u8>)> = Vec::new();

        let an = assignments_name(&self.name);
        let ad = TableDefinition::<u64, u32>::new_internal(&an);
        let mut at = self.txn.open_storage_table(ad)?;

        // Track old cluster assignments for upsert cleanup.
        let mut old_assignments: Vec<(u64, u32)> = Vec::new();
        let mut new_count = 0u64;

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

            // Check for existing assignment.
            let old_cluster = at.st_get(&vector_id)?.map(|g| g.value());
            if let Some(old_cid) = old_cluster {
                if old_cid != cluster_id {
                    old_assignments.push((vector_id, old_cid));
                }
            } else {
                new_count += 1;
            }

            at.st_insert(&vector_id, &cluster_id)?;
            grouped[cluster_id as usize].push((vector_id, pq_codes, None));
        }
        drop(at);

        // Phase 3: Remove vectors that moved to different clusters.
        if !old_assignments.is_empty() {
            for &(vid, old_cid) in &old_assignments {
                self.remove_from_cluster_blob(old_cid, vid, pq_len)?;
            }
        }

        // Phase 4: For each cluster touched, read-modify-write the PQ blob.
        {
            let tn = clusters_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;

            for (cid, mut entries) in grouped.into_iter().enumerate() {
                if entries.is_empty() {
                    continue;
                }
                let cid_u32 = cid as u32;

                let existing_blob = table.st_get(&cid_u32)?;
                let existing_ref = match existing_blob {
                    Some(ref guard) => Some(ClusterBlobRef::new(guard.value(), pq_len, dim)?),
                    None => None,
                };

                let merged = merge_into_blob(existing_ref.as_ref(), &mut entries, pq_len);
                drop(existing_blob);
                table.st_insert(&cid_u32, &merged.as_slice())?;
            }
        }

        // Phase 5: Write raw vectors to separate table.
        if !raw_vectors.is_empty() {
            let vn = vectors_name(&self.name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let mut vt = self.txn.open_storage_table(vdef)?;
            for (vid, raw) in &raw_vectors {
                vt.st_insert(vid, &raw.as_slice())?;
            }
        }

        if new_count > 0 {
            self.config.num_vectors = self.config.num_vectors.saturating_add(new_count);
            self.config_dirty = true;
        }
        Ok(new_count)
    }

    /// Remove a vector from the index. Returns `true` if found and removed.
    #[allow(clippy::cast_possible_truncation)]
    pub fn remove(&mut self, vector_id: u64) -> crate::Result<bool> {
        let cluster_id = {
            let tn = assignments_name(&self.name);
            let def = TableDefinition::<u64, u32>::new_internal(&tn);
            let mut table = self.txn.open_storage_table(def)?;
            match table.st_remove(&vector_id)? {
                Some(guard) => guard.value(),
                None => return Ok(false),
            }
        };

        let pq_len = self.config.num_subvectors as u16;
        self.remove_from_cluster_blob(cluster_id, vector_id, pq_len)?;

        // Remove raw vector if stored.
        if self.config.store_raw_vectors {
            let vn = vectors_name(&self.name);
            let vdef = TableDefinition::<u64, &[u8]>::new_internal(&vn);
            let mut vt = self.txn.open_storage_table(vdef)?;
            vt.st_remove(&vector_id)?;
        }

        self.config.num_vectors = self.config.num_vectors.saturating_sub(1);
        self.config_dirty = true;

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
        self.ensure_trained()?;
        self.flush()?;
        let dim = self.config.dim as usize;
        if query.len() != dim {
            return Err(StorageError::dimension_mismatch(
                &self.name,
                dim,
                query.len(),
            ));
        }
        validate_finite(query, &self.name)?;

        let centroids = self.load_centroids()?;
        let codebooks = self.load_codebooks()?;

        let query_owned;
        let q = if self.config.metric == DistanceMetric::Cosine {
            if crate::vector_ops::l2_norm(query) == 0.0 {
                return Ok(Vec::new());
            }
            query_owned = crate::vector_ops::l2_normalized(query);
            &query_owned
        } else {
            query
        };

        let nprobe = (params.nprobe).max(1).min(self.config.num_clusters) as usize;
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
        let mut heap = CandidateHeap::new(cap);

        let pq_len = self.config.num_subvectors as u16;
        let metric = self.config.metric;
        let want_rerank = params.rerank && self.config.store_raw_vectors;

        {
            let tn = clusters_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let table = self.txn.open_storage_table(def)?;

            let meta_table = if params.filter.is_some() {
                let mn = vector_meta_name(&self.name);
                let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
                Some(self.txn.open_storage_table(mdef)?)
            } else {
                None
            };

            // Inner-product metrics must not use the query residual: see
            // `uses_query_residual`. Their table is built from `q`, so it does
            // not depend on the probed cluster and is built once here instead of
            // per probe.
            let residual_mode = uses_query_residual(metric);
            let shared_adc = if residual_mode {
                None
            } else {
                Some(IntAdcTable::build(q, &codebooks, metric))
            };
            let mut query_residual = vec![0.0f32; dim];
            for &(cid, _) in &probes {
                let c_offset = cid as usize * dim;
                // For inner product the table accumulates `-(q . r)`, so the
                // full negated score is that sum minus `q . c`. The constant
                // differs per cluster and cannot be dropped: the top-K heap
                // compares candidates across clusters.
                let mut cluster_bias = 0.0f32;
                if residual_mode {
                    for d in 0..dim {
                        query_residual[d] = q[d] - centroids[c_offset + d];
                    }
                } else {
                    cluster_bias = dot_product(q, &centroids[c_offset..c_offset + dim]);
                }

                let Some(blob_data) = table.st_get(&cid)? else {
                    continue;
                };
                let blob = ClusterBlobRef::new(blob_data.value(), pq_len, dim)?;
                let mut probe_adc: Option<IntAdcTable> = None;
                let adc: &IntAdcTable = match shared_adc.as_ref() {
                    Some(shared) => shared,
                    None => probe_adc.get_or_insert_with(|| {
                        IntAdcTable::build(&query_residual, &codebooks, metric)
                    }),
                };

                let pq_block = blob.pq_codes_block();
                let m = pq_len as usize;
                // Bound pruning cutoff, hoisted out of the candidate loop.
                //
                // Recomputing this per candidate costs a heap peek, a float
                // subtract, a float DIVIDE and a ceil -- comparable to the
                // entire `m`-lookup inner loop it is meant to skip, so it made
                // the scan slower rather than faster. The heap's worst distance
                // can only change on a successful push, so it is recomputed
                // there instead. A stale cutoff is always larger than the
                // current one, which prunes less but never wrongly -- so this
                // stays exact.
                //
                // `scale`/`offset` are rebuilt with the ADC table per cluster,
                // so the cutoff is seeded per cluster too.
                let mut cutoff = heap
                    .worst_distance()
                    .map_or(u32::MAX, |w| adc.cutoff_from_f32(w + cluster_bias));
                for i in 0..blob.count() {
                    let codes = &pq_block[i as usize * m..(i as usize + 1) * m];
                    let Some(raw) = adc.approximate_distance_bounded(codes, cutoff) else {
                        continue;
                    };
                    let dist = adc.to_f32(raw) - cluster_bias;
                    let vid = blob.vector_id(i);

                    // Vectors without metadata pass the filter -- absence
                    // of metadata is not a filter match failure.
                    if let Some(ref filter) = params.filter
                        && let Some(ref mt) = meta_table
                        && let Some(guard) = mt.st_get(&vid)?
                        && !passes_filter(guard.value(), filter)
                    {
                        continue;
                    }
                    heap.push(vid, dist);
                    // Only a successful push can lower the k-th best distance.
                    cutoff = heap
                        .worst_distance()
                        .map_or(u32::MAX, |w| adc.cutoff_from_f32(w + cluster_bias));
                }
            }
        }

        #[cfg(feature = "metrics")]
        self.db_metrics
            .vector_searches
            .fetch_add(1, portable_atomic::Ordering::Relaxed);

        if want_rerank {
            let sorted = heap.into_sorted();
            rerank_from_vectors_table_write(self.txn, q, &sorted, &self.name, dim, metric, params.k)
        } else {
            Ok(heap.into_sorted().into_iter().take(params.k).collect())
        }
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// Remove stale data from a previous training cycle.
    ///
    /// Deletes orphaned centroid rows (indices `new_k..old_k`) and clears all
    /// cluster blobs and assignments -- they reference cluster IDs from
    /// the previous centroid set and are invalid after re-training.
    fn clear_stale_training_data(&self, old_k: usize, new_k: usize) -> crate::Result<()> {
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

        // Clear all raw vectors.
        {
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

    fn ensure_trained(&self) -> crate::Result<()> {
        if self.config.state != STATE_TRAINED {
            return Err(StorageError::index_not_trained(&self.name));
        }
        Ok(())
    }

    fn persist_config_inner(&self) -> crate::Result<()> {
        let tn = meta_name(&self.name);
        let def = TableDefinition::<&str, &[u8]>::new_internal(&tn);
        let mut table = self.txn.open_storage_table(def)?;
        let bytes = encode_index_config(&self.config);
        table.st_insert(&"config", &bytes.as_slice())?;
        Ok(())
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

    /// Remove a vector from a cluster blob. Helper for insert upsert + remove.
    #[allow(clippy::cast_possible_truncation)]
    fn remove_from_cluster_blob(
        &self,
        cluster_id: u32,
        vector_id: u64,
        pq_len: u16,
    ) -> crate::Result<()> {
        let dim = self.config.dim as usize;
        let tn = clusters_name(&self.name);
        let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
        let mut table = self.txn.open_storage_table(def)?;

        let removal = match table.st_get(&cluster_id)? {
            Some(guard) => {
                let blob = ClusterBlobRef::new(guard.value(), pq_len, dim)?;
                remove_from_blob(&blob, vector_id, pq_len)
            }
            None => BlobRemoval::NotFound,
        };
        match removal {
            BlobRemoval::NotFound => {}
            BlobRemoval::Emptied => {
                table.st_remove(&cluster_id)?;
            }
            BlobRemoval::Rewritten(new_blob) => {
                table.st_insert(&cluster_id, &new_blob.as_slice())?;
            }
        }
        Ok(())
    }
}

impl<T: StorageWrite> Drop for IvfPqIndex<'_, T> {
    fn drop(&mut self) {
        if self.config_dirty {
            // Best-effort persist on drop. Errors are silently ignored since
            // the transaction will either commit (persisting everything) or
            // abort (discarding everything) regardless.
            let _ = self.persist_config_inner();
        }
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

// ---------------------------------------------------------------------------
// ReadOnlyIvfPqIndex -- read-only index handle
// ---------------------------------------------------------------------------

/// A read-only IVF-PQ index.
///
/// Centroids and codebooks are loaded into memory at open time.
pub struct ReadOnlyIvfPqIndex {
    config: IndexConfig,
    name: String,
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
        let name = String::from(definition.name());

        let mn = meta_name(&name);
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

        let dim = config.dim as usize;
        let num_clusters = config.num_clusters as usize;
        let centroids = {
            let tn = centroids_name(&name);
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
            let tn = codebooks_name(&name);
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
                data.extend_from_slice(&read_codebook(&name, m, guard.value(), sub_dim)?);
            }
            Codebooks {
                data,
                num_subvectors,
                sub_dim,
            }
        };

        Ok(Self {
            config,
            name,
            centroids,
            codebooks,
            #[cfg(feature = "metrics")]
            db_metrics,
        })
    }

    /// Returns the index configuration.
    pub fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Search for approximate nearest neighbors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn search<R: StorageRead>(
        &self,
        txn: &R,
        query: &[f32],
        params: &SearchParams,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        if self.config.state != STATE_TRAINED {
            return Err(StorageError::index_not_trained(&self.name));
        }

        let dim = self.config.dim as usize;
        if query.len() != dim {
            return Err(StorageError::dimension_mismatch(
                &self.name,
                dim,
                query.len(),
            ));
        }
        validate_finite(query, &self.name)?;

        let query_owned;
        let q = if self.config.metric == DistanceMetric::Cosine {
            if crate::vector_ops::l2_norm(query) == 0.0 {
                return Ok(Vec::new());
            }
            query_owned = crate::vector_ops::l2_normalized(query);
            &query_owned
        } else {
            query
        };

        let nprobe = (params.nprobe).max(1).min(self.config.num_clusters) as usize;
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
        let mut heap = CandidateHeap::new(cap);

        let pq_len = self.config.num_subvectors as u16;
        let metric = self.config.metric;
        let want_rerank = params.rerank && self.config.store_raw_vectors;

        {
            let tn = clusters_name(&self.name);
            let def = TableDefinition::<u32, &[u8]>::new_internal(&tn);
            let table = txn.open_storage_table(def)?;

            let meta_table = if params.filter.is_some() {
                let mn = vector_meta_name(&self.name);
                let mdef = TableDefinition::<u64, &[u8]>::new_internal(&mn);
                Some(txn.open_storage_table(mdef)?)
            } else {
                None
            };

            // Inner-product metrics must not use the query residual: see
            // `uses_query_residual`. Their table is built from `q`, so it does
            // not depend on the probed cluster and is built once here instead of
            // per probe.
            let residual_mode = uses_query_residual(metric);
            let shared_adc = if residual_mode {
                None
            } else {
                Some(IntAdcTable::build(q, &self.codebooks, metric))
            };
            let mut query_residual = vec![0.0f32; dim];
            for &(cid, _) in &probes {
                let c_offset = cid as usize * dim;
                // For inner product the table accumulates `-(q . r)`, so the
                // full negated score is that sum minus `q . c`. The constant
                // differs per cluster and cannot be dropped: the top-K heap
                // compares candidates across clusters.
                let mut cluster_bias = 0.0f32;
                if residual_mode {
                    for d in 0..dim {
                        query_residual[d] = q[d] - self.centroids[c_offset + d];
                    }
                } else {
                    cluster_bias = dot_product(q, &self.centroids[c_offset..c_offset + dim]);
                }

                let Some(blob_data) = table.st_get(&cid)? else {
                    continue;
                };
                let blob = ClusterBlobRef::new(blob_data.value(), pq_len, dim)?;
                let mut probe_adc: Option<IntAdcTable> = None;
                let adc: &IntAdcTable = match shared_adc.as_ref() {
                    Some(shared) => shared,
                    None => probe_adc.get_or_insert_with(|| {
                        IntAdcTable::build(&query_residual, &self.codebooks, metric)
                    }),
                };

                let pq_block = blob.pq_codes_block();
                let m = pq_len as usize;
                // Bound pruning cutoff, hoisted out of the candidate loop.
                //
                // Recomputing this per candidate costs a heap peek, a float
                // subtract, a float DIVIDE and a ceil -- comparable to the
                // entire `m`-lookup inner loop it is meant to skip, so it made
                // the scan slower rather than faster. The heap's worst distance
                // can only change on a successful push, so it is recomputed
                // there instead. A stale cutoff is always larger than the
                // current one, which prunes less but never wrongly -- so this
                // stays exact.
                //
                // `scale`/`offset` are rebuilt with the ADC table per cluster,
                // so the cutoff is seeded per cluster too.
                let mut cutoff = heap
                    .worst_distance()
                    .map_or(u32::MAX, |w| adc.cutoff_from_f32(w + cluster_bias));
                for i in 0..blob.count() {
                    let codes = &pq_block[i as usize * m..(i as usize + 1) * m];
                    let Some(raw) = adc.approximate_distance_bounded(codes, cutoff) else {
                        continue;
                    };
                    let dist = adc.to_f32(raw) - cluster_bias;
                    let vid = blob.vector_id(i);

                    // Vectors without metadata pass the filter -- absence
                    // of metadata is not a filter match failure.
                    if let Some(ref filter) = params.filter
                        && let Some(ref mt) = meta_table
                        && let Some(guard) = mt.st_get(&vid)?
                        && !passes_filter(guard.value(), filter)
                    {
                        continue;
                    }
                    heap.push(vid, dist);
                    // Only a successful push can lower the k-th best distance.
                    cutoff = heap
                        .worst_distance()
                        .map_or(u32::MAX, |w| adc.cutoff_from_f32(w + cluster_bias));
                }
            }
        }

        #[cfg(feature = "metrics")]
        self.db_metrics
            .vector_searches
            .fetch_add(1, portable_atomic::Ordering::Relaxed);

        if want_rerank {
            let sorted = heap.into_sorted();
            rerank_from_vectors_table(txn, q, &sorted, &self.name, dim, metric, params.k)
        } else {
            Ok(heap.into_sorted().into_iter().take(params.k).collect())
        }
    }
}

// ---------------------------------------------------------------------------
// CandidateHeap -- fixed-size max-heap for top-k tracking
// ---------------------------------------------------------------------------

struct CandidateHeap {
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
        self.distance.total_cmp(&other.distance)
    }
}

impl CandidateHeap {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            heap: BinaryHeap::with_capacity(capacity + 1),
        }
    }

    /// Distance of the current k-th best candidate, or `None` while the heap
    /// still has spare capacity.
    ///
    /// While not full every candidate is admitted, so there is no threshold to
    /// prune against. Once full, `push` admits only distances strictly less
    /// than this value, which makes it an exact pruning bound.
    #[inline]
    fn worst_distance(&self) -> Option<f32> {
        if self.heap.len() < self.capacity {
            return None;
        }
        self.heap.peek().map(|e| e.distance)
    }

    fn push(&mut self, vector_id: u64, distance: f32) {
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

    fn into_sorted(self) -> Vec<Neighbor<u64>> {
        let mut items: Vec<Neighbor<u64>> = self
            .heap
            .into_iter()
            .map(|e| Neighbor {
                key: e.vector_id,
                distance: e.distance,
            })
            .collect();
        items.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));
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
fn bytes_to_f32_buf(bytes: &[u8], buf: &mut [f32]) {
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
