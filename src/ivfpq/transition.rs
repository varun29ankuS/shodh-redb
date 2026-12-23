//! Training an index that is in use, without holding up its readers and writers.
//!
//! 1. A sample is read from a snapshot.
//! 2. Centroids and codebooks are computed from it. No transaction is open.
//! 3. One write transaction stores them. From then on, new vectors go into the
//!    clusters, and searches look at the clusters and at the vectors that are not
//!    in one yet (`STATE_CONVERTING`).
//! 4. Those are assigned and encoded with no write transaction open, and are put
//!    into the clusters by many small ones. Sorting them by cluster first saves
//!    writes, because a cluster is always written as a whole. They stay in the
//!    `vectors` table, so adding a row to `assignments` is what moves a vector
//!    from one search to the other, in the same transaction as the cluster.
//! 5. If the index does not store raw vectors, small write transactions empty the
//!    `vectors` table (`STATE_RELEASING`).
//!
//! Each write transaction checks that the index still is as expected. That, and
//! the state in the settings of the index, is all that is needed to continue after
//! a crash, and for several callers at the same time.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::ControlFlow;

use crate::storage_traits::{ReadTable, StorageRead, StorageWrite, WriteTable};
use crate::tree_store::hash64_with_seed;
use crate::{
    Database, Error, ReadTransaction, ReadableDatabase, ReadableTable, ReadableTableMetadata,
    StorageError, TableDefinition, TableError, WriteTransaction,
};

use super::cluster_blob::{ClusterBlobRef, merge_into_blob};
use super::config::{
    IndexConfig, IvfPqIndexDefinition, STATE_CONVERTING, STATE_RELEASING, STATE_TRAINED,
    STATE_UNTRAINED, TRAINING_POINTS,
};
use super::exact::{Unassigned, read_vector};
use super::index::{
    IvfPqIndex, MODEL_KEY, Model, ReadOnlyIvfPqIndex, TrainProgress, assignments_name,
    clusters_name, decode_model_id, meta_name, subtract_centroid, vectors_name,
};
use super::kmeans::Xorshift64;

/// Rows read in one read transaction while looking for vectors to move. Bounds
/// how long the snapshot keeps other transactions from reusing freed space.
const ROWS_PER_SNAPSHOT: usize = 1024;

/// Vectors encoded before they are moved
const MAX_PLANNED: usize = 65_536;

/// Settings of [`Database::train_ivfpq_index`].
#[derive(Clone, Debug)]
pub struct IvfPqTrainingOptions {
    max_iterations: usize,
    memory: usize,
    vectors_per_step: usize,
}

impl Default for IvfPqTrainingOptions {
    fn default() -> Self {
        Self {
            max_iterations: 25,
            memory: 64 * 1024 * 1024,
            vectors_per_step: 256,
        }
    }
}

impl IvfPqTrainingOptions {
    /// The same as `default()`.
    pub fn new() -> Self {
        Self::default()
    }

    /// The most iterations of each k-means run. The default is 25.
    #[must_use]
    pub fn with_max_iterations(mut self, iterations: usize) -> Self {
        self.max_iterations = iterations;
        self
    }

    /// The memory for the vectors to train on, in bytes. The default is 64 MiB.
    /// The centroids, the codebooks and the work space of k-means come on top.
    ///
    /// Training uses 40 vectors for each cluster, and at least 10240, if there
    /// are so many and they fit: 16 MB for 256 clusters and 384 dimensions.
    /// Less memory costs recall.
    #[must_use]
    pub fn with_memory(mut self, bytes: usize) -> Self {
        self.memory = bytes;
        self
    }

    /// The most vectors that one write transaction moves. The default is 256.
    ///
    /// Such a transaction also writes the clusters of these vectors, usually one
    /// or two.
    #[must_use]
    pub fn with_vectors_per_step(mut self, vectors: usize) -> Self {
        self.vectors_per_step = vectors.max(1);
        self
    }
}

/// What [`Database::train_ivfpq_index`] is doing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IvfPqTrainingProgress {
    /// Reading the vectors to train on.
    Sampling,
    /// Computing centroids and codebooks. Reported at least once per iteration.
    Training,
    /// Assigning vectors to clusters.
    Assigning,
    /// A write transaction for moving vectors into the clusters has ended.
    Moved {
        /// Vectors that are not in a cluster yet
        remaining: u64,
    },
    /// A write transaction has removed copies of vectors that are not needed
    /// any more.
    Released {
        /// Copies that are left
        remaining: u64,
    },
}

/// The result of [`Database::train_ivfpq_index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IvfPqTrainingOutcome {
    /// The index is trained, and all vectors are in the clusters.
    Trained,
    /// There was nothing to do: the index does not exist, has too few vectors,
    /// or is trained already. Also if vectors were removed, or a savepoint
    /// restored, in the meantime, so that there are too few now.
    NotDue,
    /// The callback asked to stop. The next call continues; if the index was
    /// not trained yet, from the beginning.
    Stopped,
}

/// The callback, which can end everything
struct Reporter<'a> {
    report: &'a mut dyn FnMut(&IvfPqTrainingProgress) -> ControlFlow<()>,
    stopped: bool,
}

impl Reporter<'_> {
    /// Returns whether to go on.
    fn report(&mut self, progress: &IvfPqTrainingProgress) -> bool {
        if !self.stopped {
            self.stopped = (self.report)(progress).is_break();
        }
        !self.stopped
    }
}

/// A vector that is ready to be moved
struct Planned {
    cluster: u32,
    id: u64,
    /// Of its row in the `vectors` table. The codes are only valid for this.
    hash: u64,
    /// Position of its codes
    codes: usize,
}

struct Plan {
    model_id: u64,
    /// Sorted by cluster
    entries: Vec<Planned>,
    codes: Vec<u8>,
    /// The last id that was looked at, or `None` if all were
    last: Option<u64>,
}

fn vectors_table(name: &str) -> TableDefinition<'_, u64, &'static [u8]> {
    TableDefinition::new_internal(name)
}

fn assignments_table(name: &str) -> TableDefinition<'_, u64, u32> {
    TableDefinition::new_internal(name)
}

fn row_hash(bytes: &[u8]) -> u64 {
    hash64_with_seed(bytes, 0)
}

/// Whether the index exists.
fn exists(txn: &ReadTransaction, name: &str) -> Result<bool, Error> {
    let meta = meta_name(name);
    match txn.open_table(TableDefinition::<&str, &[u8]>::new_internal(&meta)) {
        Ok(table) => Ok(table.get("config")?.is_some()),
        Err(TableError::TableDoesNotExist(_)) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// Read the vectors to train on, evenly distributed over all of them. Returns
/// `None` if the callback asked to stop.
fn sample(
    txn: &ReadTransaction,
    name: &str,
    config: &IndexConfig,
    wanted: u64,
    reporter: &mut Reporter<'_>,
) -> Result<Option<Vec<f32>>, Error> {
    let dim = config.dim as usize;
    let vn = vectors_name(name);
    let table = txn.open_storage_table(vectors_table(&vn))?;
    let mut left = table.len()?;
    let mut wanted = wanted.min(left);
    let mut random = Xorshift64::new(left);
    let mut vector = vec![0.0f32; dim];
    let mut flat = Vec::new();
    for (i, row) in table.st_range(None, None, true, true)?.enumerate() {
        if wanted == 0 {
            break;
        }
        if i % ROWS_PER_SNAPSHOT == 0 && !reporter.report(&IvfPqTrainingProgress::Sampling) {
            return Ok(None);
        }
        let (id, bytes) = row?;
        // Selects exactly as many as wanted, all with the same probability, and
        // everything if that is wanted
        #[allow(clippy::cast_precision_loss)]
        let selected = wanted >= left || random.next_f64() * (left as f64) < wanted as f64;
        left = left.saturating_sub(1);
        if selected {
            read_vector(name, id.value(), bytes.value(), &mut vector)?;
            if flat.is_empty() {
                // The row has shown that the dimension is right
                #[allow(clippy::cast_possible_truncation)]
                flat.reserve_exact((wanted as usize).saturating_mul(dim));
            }
            flat.extend_from_slice(&vector);
            wanted -= 1;
        }
    }
    Ok(Some(flat))
}

/// Vectors that are not in a cluster
fn count_unassigned(txn: &WriteTransaction, name: &str) -> Result<u64, Error> {
    let vectors = txn.open_table(vectors_table(&vectors_name(name)))?.len()?;
    let assigned = txn
        .open_table(assignments_table(&assignments_name(name)))?
        .len()?;
    vectors.checked_sub(assigned).ok_or_else(|| {
        StorageError::Corrupted(alloc::format!(
            "IVF-PQ '{name}': {assigned} vectors are assigned, but there are only {vectors}",
        ))
        .into()
    })
}

impl<T: StorageWrite> IvfPqIndex<'_, T> {
    fn stored_model_id(&self) -> crate::Result<Option<u64>> {
        let tn = meta_name(&self.name);
        let def = TableDefinition::<&str, &[u8]>::new_internal(&tn);
        let table = self.txn.open_storage_table(def)?;
        match table.st_get(&MODEL_KEY)? {
            Some(id) => Ok(Some(decode_model_id(&self.name, id.value())?)),
            None => Ok(None),
        }
    }

    /// Put vectors that are not in a cluster into one. Leaves out those that
    /// were moved, replaced or removed since they were planned. Returns how many
    /// were moved.
    ///
    /// `entries` are sorted by cluster.
    #[allow(clippy::cast_possible_truncation)]
    fn assign_planned(&mut self, entries: &[Planned], codes: &[u8]) -> crate::Result<usize> {
        let dim = self.config.dim as usize;
        let pq_len = self.config.num_subvectors as u16;
        let vn = vectors_name(&self.name);
        let vectors = self.txn.open_storage_table(vectors_table(&vn))?;
        let an = assignments_name(&self.name);
        let mut assignments = self.txn.open_storage_table(assignments_table(&an))?;
        let cn = clusters_name(&self.name);
        let cdef = TableDefinition::<u32, &[u8]>::new_internal(&cn);
        let mut clusters = self.txn.open_storage_table(cdef)?;

        let mut moved = 0;
        for entries in entries.chunk_by(|a, b| a.cluster == b.cluster) {
            let cluster = entries[0].cluster;
            let mut new = Vec::new();
            for entry in entries {
                let current = assignments.st_get(&entry.id)?.is_none()
                    && vectors
                        .st_get(&entry.id)?
                        .is_some_and(|bytes| row_hash(bytes.value()) == entry.hash);
                if current {
                    assignments.st_insert(&entry.id, &cluster)?;
                    let codes = &codes[entry.codes..entry.codes + pq_len as usize];
                    new.push((entry.id, codes.to_vec(), None));
                }
            }
            if new.is_empty() {
                continue;
            }
            moved += new.len();
            let existing = clusters.st_get(&cluster)?;
            let existing_ref = match existing {
                Some(ref bytes) => Some(ClusterBlobRef::new(bytes.value(), pq_len, dim)?),
                None => None,
            };
            let merged = merge_into_blob(existing_ref.as_ref(), &mut new, pq_len);
            clusters.st_insert(&cluster, &merged.as_slice())?;
        }
        Ok(moved)
    }

    /// Go to a state in which no vector is outside the clusters.
    fn leave_conversion(&mut self, state: u8) -> crate::Result<()> {
        if state == STATE_TRAINED {
            let tn = meta_name(&self.name);
            let def = TableDefinition::<&str, &[u8]>::new_internal(&tn);
            self.txn.open_storage_table(def)?.st_remove(&MODEL_KEY)?;
        }
        self.set_state(state)
    }
}

/// Let other writers have their turn.
///
/// The lock is not fair: without a pause, the next transaction usually begins
/// before a waiting writer has woken up. Without `std` there is no way to wait
/// here, but the callback can.
#[cfg(feature = "std")]
fn pause(start: std::time::Instant) {
    let step = start.elapsed();
    std::thread::sleep(step.clamp(
        core::time::Duration::from_millis(1),
        core::time::Duration::from_secs(1),
    ));
}

/// Training of one index
struct Training<'a> {
    db: &'a Database,
    definition: &'a IvfPqIndexDefinition,
    options: &'a IvfPqTrainingOptions,
}

impl Training<'_> {
    fn run(&self, reporter: &mut Reporter<'_>) -> Result<IvfPqTrainingOutcome, Error> {
        let name = self.definition.name();
        let mut worked = false;
        // Passes over all vectors that have found nothing to move
        let mut idle_passes = 0;
        loop {
            let txn = self.db.begin_read()?;
            if !exists(&txn, name)? {
                return Ok(IvfPqTrainingOutcome::NotDue);
            }
            let (config, _) = ReadOnlyIvfPqIndex::read_config(&txn, name)?;
            match config.state {
                STATE_UNTRAINED if config.training_due(self.definition.exact_limit()) => {
                    if !self.train(txn, &config, reporter)? {
                        return Ok(IvfPqTrainingOutcome::Stopped);
                    }
                }
                STATE_CONVERTING => {
                    drop(txn);
                    let Some(moved) = self.convert(reporter)? else {
                        return Ok(IvfPqTrainingOutcome::Stopped);
                    };
                    idle_passes = if moved { 0 } else { idle_passes + 1 };
                    // Another caller, or a savepoint being restored, can cause
                    // this, but not again and again.
                    if idle_passes > 100 {
                        return Err(StorageError::Corrupted(alloc::format!(
                            "IVF-PQ '{name}': the numbers of vectors and assignments do not match",
                        ))
                        .into());
                    }
                }
                STATE_RELEASING => {
                    drop(txn);
                    if !self.release(reporter)? {
                        return Ok(IvfPqTrainingOutcome::Stopped);
                    }
                }
                STATE_TRAINED if worked => return Ok(IvfPqTrainingOutcome::Trained),
                _ => return Ok(IvfPqTrainingOutcome::NotDue),
            }
            worked = true;
        }
    }

    /// Compute and store centroids and codebooks. Returns whether to go on.
    fn train(
        &self,
        snapshot: ReadTransaction,
        config: &IndexConfig,
        reporter: &mut Reporter<'_>,
    ) -> Result<bool, Error> {
        let name = self.definition.name();
        let clusters = self.definition.num_clusters();
        let fits = self.options.memory / 4 / config.dim as usize;
        let wanted = (u64::from(clusters.max(256)) * TRAINING_POINTS).min(fits.max(1) as u64);
        let Some(flat) = sample(&snapshot, name, config, wanted, reporter)? else {
            return Ok(false);
        };
        // While it exists, the space of deleted data cannot be reused
        drop(snapshot);
        if flat.is_empty() {
            return Err(StorageError::Corrupted(alloc::format!(
                "IVF-PQ '{name}': has {} vectors according to its settings, but none is stored",
                config.num_vectors,
            ))
            .into());
        }

        let observer = self.db.observer();
        let mut event = |event: &TrainProgress| observer.on_train_progress(name, event);
        event(&TrainProgress::CollectingVectors {
            count: flat.len() / config.dim as usize,
        });
        let model = Model::fit(
            name,
            config,
            clusters,
            flat,
            self.options.max_iterations,
            false,
            &mut event,
            &mut || reporter.report(&IvfPqTrainingProgress::Training),
        )?;
        let Some(model) = model else {
            return Ok(false);
        };

        event(&TrainProgress::Persisting);
        let txn = self.db.begin_write()?;
        let mut index = txn.open_ivfpq_index(self.definition)?;
        // Otherwise someone else was faster, or a savepoint has been restored
        let install = index.config.state == STATE_UNTRAINED
            && index.config.num_vectors > 0
            && index.config.dim == config.dim
            && index.config.num_subvectors == config.num_subvectors
            && index.config.metric == config.metric;
        if install {
            index.install(model)?;
        }
        drop(index);
        if install {
            txn.commit()?;
        } else {
            txn.abort()?;
        }
        event(&TrainProgress::Done);
        Ok(true)
    }

    /// Move all vectors into the clusters. Returns whether any was moved, or
    /// `None` if the callback asked to stop.
    fn convert(&self, reporter: &mut Reporter<'_>) -> Result<Option<bool>, Error> {
        let mut moved_any = false;
        let mut model = None;
        let mut after = None;
        loop {
            let Some(plan) = self.plan(&mut model, after, reporter)? else {
                return Ok((!reporter.stopped).then_some(moved_any));
            };
            let mut steps = plan.entries.chunks(self.options.vectors_per_step);
            loop {
                // Also without vectors, to leave the state
                let entries = steps.next().unwrap_or_default();
                #[cfg(feature = "std")]
                let start = std::time::Instant::now();
                let Some((moved, remaining)) = self.move_step(&plan, entries)? else {
                    return Ok(Some(moved_any));
                };
                moved_any |= moved;
                if !reporter.report(&IvfPqTrainingProgress::Moved { remaining }) {
                    return Ok(None);
                }
                if remaining == 0 {
                    return Ok(Some(true));
                }
                if steps.len() == 0 {
                    break;
                }
                #[cfg(feature = "std")]
                pause(start);
            }
            if plan.last.is_none() {
                return Ok(Some(moved_any));
            }
            after = plan.last;
        }
    }

    /// Assign and encode vectors, beginning after an id. Returns `None` if the
    /// callback asked to stop, or if the index has changed.
    fn plan(
        &self,
        model: &mut Option<(u64, Model)>,
        after: Option<u64>,
        reporter: &mut Reporter<'_>,
    ) -> Result<Option<Plan>, Error> {
        let name = self.definition.name();
        let mut entries: Vec<Planned> = Vec::new();
        let mut codes: Vec<u8> = Vec::new();
        let mut last = after;
        loop {
            if !reporter.report(&IvfPqTrainingProgress::Assigning) {
                return Ok(None);
            }
            let txn = self.db.begin_read()?;
            if !exists(&txn, name)? {
                return Ok(None);
            }
            let (config, model_id) = ReadOnlyIvfPqIndex::read_config(&txn, name)?;
            let Some(model_id) = model_id else {
                return Ok(None);
            };
            if model.as_ref().is_none_or(|(id, _)| *id != model_id) {
                if !entries.is_empty() {
                    return Ok(None);
                }
                let new = ReadOnlyIvfPqIndex::read_model(&txn, name, &config)?;
                *model = Some((model_id, new));
            }
            let Some((_, model)) = model.as_ref() else {
                return Ok(None);
            };

            let vn = vectors_name(name);
            let vectors = txn.open_storage_table(vectors_table(&vn))?;
            let an = assignments_name(name);
            let assignments = txn.open_storage_table(assignments_table(&an))?;
            let start = last;
            let mut rows = Unassigned::new(
                vectors.st_range(start.as_ref(), None, false, true)?,
                assignments.st_range(start.as_ref(), None, false, true)?,
            )?;
            let mut vector = vec![0.0f32; config.dim as usize];
            // At most a quarter of the memory
            let size = size_of::<Planned>() + config.num_subvectors as usize;
            let most = (self.options.memory / 4 / size)
                .clamp(self.options.vectors_per_step.min(MAX_PLANNED), MAX_PLANNED);
            let mut finished = false;
            for _ in 0..ROWS_PER_SNAPSHOT {
                if entries.len() >= most {
                    break;
                }
                let Some((id, bytes, unassigned)) = rows.next_row()? else {
                    finished = true;
                    break;
                };
                last = Some(id);
                if !unassigned {
                    continue;
                }
                read_vector(name, id, bytes.value(), &mut vector)?;
                let cluster = subtract_centroid(&mut vector, &model.centroids, config.metric);
                entries.push(Planned {
                    cluster,
                    id,
                    hash: row_hash(bytes.value()),
                    codes: codes.len(),
                });
                codes.extend_from_slice(&model.codebooks.encode(&vector));
            }
            if finished || entries.len() >= most {
                entries.sort_unstable_by_key(|entry| (entry.cluster, entry.id));
                return Ok(Some(Plan {
                    model_id,
                    entries,
                    codes,
                    last: if finished { None } else { last },
                }));
            }
        }
    }

    /// One write transaction. Returns whether it has moved vectors, and how many
    /// are left, or `None` if the index has changed.
    fn move_step(&self, plan: &Plan, entries: &[Planned]) -> Result<Option<(bool, u64)>, Error> {
        let txn = self.db.begin_write()?;
        let mut index = txn.open_ivfpq_index(self.definition)?;
        if index.config.state != STATE_CONVERTING || index.stored_model_id()? != Some(plan.model_id)
        {
            drop(index);
            txn.abort()?;
            return Ok(None);
        }
        let moved = index.assign_planned(entries, &plan.codes)? > 0;
        let remaining = count_unassigned(&txn, self.definition.name())?;
        if remaining == 0 {
            let next = if index.config.store_raw_vectors {
                STATE_TRAINED
            } else {
                STATE_RELEASING
            };
            index.leave_conversion(next)?;
        }
        drop(index);
        if moved || remaining == 0 {
            txn.commit()?;
        } else {
            txn.abort()?;
        }
        Ok(Some((moved, remaining)))
    }

    /// Empty the `vectors` table. Returns whether to go on.
    fn release(&self, reporter: &mut Reporter<'_>) -> Result<bool, Error> {
        loop {
            #[cfg(feature = "std")]
            let start = std::time::Instant::now();
            let txn = self.db.begin_write()?;
            let mut index = txn.open_ivfpq_index(self.definition)?;
            if index.config.state != STATE_RELEASING {
                drop(index);
                txn.abort()?;
                return Ok(true);
            }
            let remaining = {
                let vn = vectors_name(self.definition.name());
                let mut vectors = txn.open_table(vectors_table(&vn))?;
                let mut ids: Vec<u64> = Vec::new();
                for row in vectors.iter()?.take(self.options.vectors_per_step) {
                    ids.push(row?.0.value());
                }
                for id in &ids {
                    vectors.remove(id)?;
                }
                vectors.len()?
            };
            if remaining == 0 {
                index.leave_conversion(STATE_TRAINED)?;
            }
            drop(index);
            txn.commit()?;
            if !reporter.report(&IvfPqTrainingProgress::Released { remaining }) {
                return Ok(false);
            }
            if remaining == 0 {
                return Ok(true);
            }
            #[cfg(feature = "std")]
            pause(start);
        }
    }
}

impl Database {
    /// Whether [`train_ivfpq_index`](Self::train_ivfpq_index) has something to
    /// do: the index has so many vectors that training is better than comparing a
    /// query with all of them (see [`IvfPqIndexDefinition::with_exact_limit`]), or
    /// an earlier call has not finished.
    ///
    /// Returns `false` if the index does not exist. The effort is small and does
    /// not depend on the number of vectors. While an index is open, its
    /// `training_due` does the same.
    pub fn ivfpq_training_due(&self, definition: &IvfPqIndexDefinition) -> Result<bool, Error> {
        let txn = self.begin_read()?;
        let name = definition.name();
        if !exists(&txn, name)? {
            return Ok(false);
        }
        let (config, _) = ReadOnlyIvfPqIndex::read_config(&txn, name)?;
        Ok(config.training_due(definition.exact_limit()))
    }

    /// Change a vector index from exact search to IVF-PQ, if that is
    /// [due](Self::ivfpq_training_due), while others read and write it.
    ///
    /// This takes from seconds to many minutes, depending on the index and the
    /// device, so an application usually calls it in a thread of its own. It does
    /// not start threads. **The thread that calls it must not have an open
    /// [`WriteTransaction`]**, or it waits for that forever.
    ///
    /// - Readers never wait for it. Every search looks at each vector of its
    ///   snapshot once, wherever it is. Searches become approximate gradually.
    /// - Writers wait for at most one of its write transactions. The first stores
    ///   the centroids and codebooks, `4 * dim * (clusters + 256)` bytes. Each of
    ///   the others moves at most
    ///   [`vectors_per_step`](IvfPqTrainingOptions::with_vectors_per_step)
    ///   vectors. With `std` it pauses after each for as long as that took, so that
    ///   others can write. Without `std`, the callback has to do so.
    /// - After an error, a crash or a power failure the index can be used as
    ///   before, and the next call continues.
    /// - Several callers at the same time do no harm, but they all compute.
    ///
    /// `progress` is called often, at least for every k-means iteration and after
    /// every write transaction that moves vectors, and never while a write
    /// transaction is open. When it returns [`ControlFlow::Break`], this function
    /// returns [`IvfPqTrainingOutcome::Stopped`].
    ///
    /// While vectors are being moved, a search looks at the clusters and compares
    /// the query with the vectors that are left, so it takes longer than before or
    /// after.
    ///
    /// # Example
    ///
    /// ```rust
    /// use shodh_redb::{Database, DistanceMetric, IvfPqIndexDefinition, IvfPqTrainingOptions};
    /// use std::ops::ControlFlow;
    ///
    /// const MEMORIES: IvfPqIndexDefinition =
    ///     IvfPqIndexDefinition::new("memories", 384, 256, 48, DistanceMetric::Cosine)
    ///         .with_raw_vectors();
    ///
    /// // To be called now and then by a thread for such work
    /// fn maintain(db: &Database) -> Result<(), shodh_redb::Error> {
    ///     if db.ivfpq_training_due(&MEMORIES)? {
    ///         let options = IvfPqTrainingOptions::default();
    ///         db.train_ivfpq_index(&MEMORIES, &options, |_| ControlFlow::Continue(()))?;
    ///     }
    ///     Ok(())
    /// }
    /// # let backend = shodh_redb::backends::InMemoryBackend::new();
    /// # maintain(&Database::builder().create_with_backend(backend).unwrap()).unwrap();
    /// ```
    pub fn train_ivfpq_index(
        &self,
        definition: &IvfPqIndexDefinition,
        options: &IvfPqTrainingOptions,
        mut progress: impl FnMut(&IvfPqTrainingProgress) -> ControlFlow<()>,
    ) -> Result<IvfPqTrainingOutcome, Error> {
        Training {
            db: self,
            definition,
            options,
        }
        .run(&mut Reporter {
            report: &mut progress,
            stopped: false,
        })
    }
}
