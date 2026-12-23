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
use core::time::Duration;

#[cfg_attr(target_has_atomic = "ptr", allow(unused_imports))]
use crate::observer::DatabaseObserver;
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
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    max_step_time: Duration,
}

impl Default for IvfPqTrainingOptions {
    fn default() -> Self {
        Self {
            max_iterations: 25,
            memory: 64 * 1024 * 1024,
            vectors_per_step: 256,
            max_step_time: Duration::from_millis(20),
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
    /// or two. With `std`, [`with_max_step_time`](Self::with_max_step_time)
    /// usually leads to fewer vectors.
    #[must_use]
    pub fn with_vectors_per_step(mut self, vectors: usize) -> Self {
        self.vectors_per_step = vectors.max(1);
        self
    }

    /// How long one write transaction should keep other writers waiting. The
    /// default is 20 ms.
    ///
    /// This is a target. The number of vectors in a transaction follows from how
    /// long the ones before took, from the time they got the write lock until
    /// they were committed. It begins small, and is at least 1 and at most
    /// [`with_vectors_per_step`](Self::with_vectors_per_step). So a transaction
    /// can take longer:
    ///
    /// - A commit waits for the storage, however little it writes, and a cluster
    ///   is written as a whole. If that alone takes longer than this, fewer
    ///   vectors do not help. The number is then not reduced any further, because
    ///   it would only cause more transactions and more wear.
    /// - The storage can be slow for a moment.
    /// - The transaction that stores the centroids and codebooks is not divided.
    ///
    /// Without `std` there is no clock, and this has no effect. Only the number of
    /// vectors is limited then.
    #[must_use]
    pub fn with_max_step_time(mut self, time: Duration) -> Self {
        self.max_step_time = time;
        self
    }
}

/// What [`Database::train_ivfpq_index`] is doing.
///
/// `held` is how long a write transaction kept the write lock, including its
/// commit. It is zero without `std`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IvfPqTrainingProgress {
    /// Reading the vectors to train on.
    Sampling,
    /// Computing centroids and codebooks. Reported at least once per iteration.
    Training,
    /// The write transaction for the centroids and codebooks has ended.
    Stored {
        /// How long others could not write
        held: Duration,
    },
    /// Assigning vectors to clusters.
    Assigning,
    /// A write transaction for moving vectors into the clusters has ended.
    Moved {
        /// Vectors that are not in a cluster yet
        remaining: u64,
        /// How long others could not write
        held: Duration,
    },
    /// A write transaction has removed copies of vectors that are not needed
    /// any more.
    Released {
        /// Copies that are left
        remaining: u64,
        /// How long others could not write
        held: Duration,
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

/// Measures how long the write lock is held. Started when a write transaction
/// has begun, so waiting for the lock does not count.
struct Held {
    #[cfg(feature = "std")]
    since: std::time::Instant,
}

impl Held {
    fn start() -> Self {
        Self {
            #[cfg(feature = "std")]
            since: std::time::Instant::now(),
        }
    }

    #[cfg(feature = "std")]
    fn time(&self) -> Duration {
        self.since.elapsed()
    }

    #[cfg(not(feature = "std"))]
    #[allow(clippy::unused_self)]
    fn time(&self) -> Duration {
        Duration::ZERO
    }
}

/// Vectors in the first write transaction, when nothing is known about the speed
#[cfg(feature = "std")]
const FIRST_STEP: usize = 16;

/// The number of vectors in the next write transaction
struct StepSize {
    next: usize,
    #[cfg(feature = "std")]
    most: usize,
    #[cfg(feature = "std")]
    limit: Duration,
    /// The time of the step after which `next` was reduced
    #[cfg(feature = "std")]
    before_reduction: Option<Duration>,
}

impl StepSize {
    #[cfg(feature = "std")]
    fn new(options: &IvfPqTrainingOptions) -> Self {
        Self {
            next: options.vectors_per_step.min(FIRST_STEP),
            most: options.vectors_per_step,
            limit: options.max_step_time,
            before_reduction: None,
        }
    }

    #[cfg(not(feature = "std"))]
    fn new(options: &IvfPqTrainingOptions) -> Self {
        Self {
            next: options.vectors_per_step,
        }
    }

    /// Adapt to a step with so many vectors, and let other writers have their
    /// turn, for as long as they had to wait.
    ///
    /// The lock is not fair: without a pause, the next transaction usually begins
    /// before a waiting writer has woken up.
    #[cfg(feature = "std")]
    fn after_step(&mut self, vectors: usize, held: Duration) {
        self.adapt(vectors, held);
        std::thread::sleep(held.clamp(Duration::from_millis(1), Duration::from_secs(1)));
    }

    /// There is no way to measure or to wait here, but the callback can.
    #[cfg(not(feature = "std"))]
    #[allow(clippy::unused_self, clippy::needless_pass_by_ref_mut)]
    fn after_step(&mut self, _vectors: usize, _held: Duration) {}

    #[cfg(feature = "std")]
    fn adapt(&mut self, vectors: usize, held: Duration) {
        let before = self.before_reduction.take();
        if held > self.limit {
            // If half the vectors took more than 4/5 of the time, most of it does
            // not depend on them.
            if before.is_some_and(|before| held / 4 > before / 5) {
                self.next = self.next.saturating_mul(2).min(self.most);
            } else if vectors >= self.next && self.next > 1 {
                self.next /= 2;
                self.before_reduction = Some(held);
            }
        } else if held < self.limit / 2 && vectors >= self.next {
            self.next = self.next.saturating_mul(2).min(self.most);
        }
    }
}

/// What a write transaction that moves vectors has done
struct Step {
    /// Whether any was moved
    moved: bool,
    /// Vectors that are not in a cluster yet
    remaining: u64,
    held: Duration,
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
        let held = Held::start();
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
        let held = held.time();
        event(&TrainProgress::Done);
        Ok(!install || reporter.report(&IvfPqTrainingProgress::Stored { held }))
    }

    /// Move all vectors into the clusters. Returns whether any was moved, or
    /// `None` if the callback asked to stop.
    fn convert(&self, reporter: &mut Reporter<'_>) -> Result<Option<bool>, Error> {
        let mut moved_any = false;
        let mut model = None;
        let mut after = None;
        let mut size = StepSize::new(self.options);
        loop {
            let Some(plan) = self.plan(&mut model, after, reporter)? else {
                return Ok((!reporter.stopped).then_some(moved_any));
            };
            let mut rest = plan.entries.as_slice();
            loop {
                // Also without vectors, to leave the state
                let (entries, later) = rest.split_at(size.next.min(rest.len()));
                rest = later;
                let Some(step) = self.move_step(&plan, entries)? else {
                    return Ok(Some(moved_any));
                };
                let (remaining, held) = (step.remaining, step.held);
                moved_any |= step.moved;
                if !reporter.report(&IvfPqTrainingProgress::Moved { remaining, held }) {
                    return Ok(None);
                }
                if remaining == 0 {
                    return Ok(Some(true));
                }
                size.after_step(entries.len(), held);
                if rest.is_empty() {
                    break;
                }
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

    /// One write transaction. Returns `None` if the index has changed.
    fn move_step(&self, plan: &Plan, entries: &[Planned]) -> Result<Option<Step>, Error> {
        let txn = self.db.begin_write()?;
        let held = Held::start();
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
        Ok(Some(Step {
            moved,
            remaining,
            held: held.time(),
        }))
    }

    /// Empty the `vectors` table. Returns whether to go on.
    fn release(&self, reporter: &mut Reporter<'_>) -> Result<bool, Error> {
        let mut size = StepSize::new(self.options);
        loop {
            let txn = self.db.begin_write()?;
            let held = Held::start();
            let mut index = txn.open_ivfpq_index(self.definition)?;
            if index.config.state != STATE_RELEASING {
                drop(index);
                txn.abort()?;
                return Ok(true);
            }
            let (released, remaining) = {
                let vn = vectors_name(self.definition.name());
                let mut vectors = txn.open_table(vectors_table(&vn))?;
                let mut ids: Vec<u64> = Vec::new();
                for row in vectors.iter()?.take(size.next) {
                    ids.push(row?.0.value());
                }
                for id in &ids {
                    vectors.remove(id)?;
                }
                (ids.len(), vectors.len()?)
            };
            if remaining == 0 {
                index.leave_conversion(STATE_TRAINED)?;
            }
            drop(index);
            txn.commit()?;
            let held = held.time();
            if !reporter.report(&IvfPqTrainingProgress::Released { remaining, held }) {
                return Ok(false);
            }
            if remaining == 0 {
                return Ok(true);
            }
            size.after_step(released, held);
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
    ///   the centroids and codebooks, `4 * dim * (clusters + 256)` bytes, and is
    ///   not divided. Each of the others moves at most
    ///   [`vectors_per_step`](IvfPqTrainingOptions::with_vectors_per_step)
    ///   vectors, and with `std` fewer if it would take longer than
    ///   [`max_step_time`](IvfPqTrainingOptions::with_max_step_time). It cannot
    ///   take less than what a commit, one vector and rewriting its cluster take.
    ///   With `std` this function pauses after each for as long as that took, so
    ///   that others can write. Without `std`, the callback has to do so.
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

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    /// The number of vectors in each step, if `fixed + vectors * each` is the
    /// time of one
    fn sizes(limit: u64, most: usize, fixed: u64, each: u64) -> Vec<usize> {
        let options = IvfPqTrainingOptions::new()
            .with_vectors_per_step(most)
            .with_max_step_time(Duration::from_micros(limit));
        let mut size = StepSize::new(&options);
        (0..100)
            .map(|_| {
                let vectors = size.next;
                let time = fixed + each * vectors as u64;
                size.adapt(vectors, Duration::from_micros(time));
                vectors
            })
            .collect()
    }

    #[test]
    fn steps_grow_up_to_the_limits() {
        assert_eq!(
            sizes(20_000, 256, 1000, 10)[..6],
            [16, 32, 64, 128, 256, 256]
        );
        assert_eq!(sizes(20_000, 100, 1000, 10)[4..6], [100, 100]);
        assert_eq!(sizes(20_000, 5, 1000, 10)[..2], [5, 5]);
        // 1 + 64 * 0.2 = 13.8 ms, and twice as many would take 26.6 ms
        assert_eq!(sizes(20_000, 256, 1000, 200)[10..], [64; 90]);
        assert_eq!(sizes(u64::MAX, 256, 1000, 10)[4..], [256; 96]);
    }

    #[test]
    fn steps_shrink_if_vectors_take_long() {
        assert_eq!(sizes(20_000, 256, 1000, 3000)[..4], [16, 8, 4, 4]);
        assert_eq!(sizes(20_000, 256, 1000, 50_000)[4..], [1; 96]);
        assert_eq!(sizes(0, 256, 0, 1000)[4..], [1; 96]);
    }

    #[test]
    fn steps_do_not_shrink_if_that_does_not_help() {
        let sizes = sizes(20_000, 256, 50_000, 10);
        assert!(sizes.iter().all(|&vectors| vectors >= 8), "{sizes:?}");
    }

    #[test]
    fn steps_recover_from_a_slow_moment() {
        let mut size = StepSize::new(&IvfPqTrainingOptions::new());
        for _ in 0..10 {
            size.adapt(size.next, Duration::from_millis(5));
        }
        assert_eq!(size.next, 256);
        size.adapt(256, Duration::from_millis(300));
        assert_eq!(size.next, 128);
        size.adapt(128, Duration::from_millis(5));
        assert_eq!(size.next, 256);
        // A step with few vectors says nothing about more of them
        size.adapt(256, Duration::from_millis(100));
        size.adapt(3, Duration::from_millis(1));
        assert_eq!(size.next, 128);
    }
}
