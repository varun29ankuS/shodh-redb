//! Changing a vector index from exact search to IVF-PQ while it is in use.
#![cfg(not(target_os = "wasi"))]

mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BackendError, Builder, Database, DistanceMetric, Error, IvfPqIndexDefinition,
    IvfPqTrainingOptions, IvfPqTrainingOutcome, IvfPqTrainingProgress, MetadataFilter, MetadataMap,
    MetadataValue, Neighbor, ReadTransaction, ReadableDatabase, ReadableTable, SearchParams,
    StorageBackend, TableDefinition, WriteTransaction, backends::InMemoryBackend,
};
use std::collections::BTreeMap;
use std::ops::ControlFlow::{Break, Continue};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

const DIM: usize = 8;

type Model = BTreeMap<u64, Vec<f32>>;

/// Which version of a vector is in the index, changed in the same transaction
const VERSIONS: TableDefinition<u64, u64> = TableDefinition::new("versions");

fn definition(metric: DistanceMetric, raw: bool) -> IvfPqIndexDefinition {
    let definition =
        IvfPqIndexDefinition::new("vectors", DIM as u32, 8, 4, metric).with_exact_limit(100);
    if raw {
        definition.with_raw_vectors()
    } else {
        definition
    }
}

fn database() -> Database {
    Database::builder()
        .create_with_backend(InMemoryBackend::new())
        .unwrap()
}

/// Without a time limit, so that the steps do not depend on the machine
fn options() -> IvfPqTrainingOptions {
    IvfPqTrainingOptions::new()
        .with_max_iterations(4)
        .with_max_step_time(Duration::MAX)
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn vector(&mut self, dim: usize) -> Vec<f32> {
        (0..dim)
            .map(|_| (self.below(20_001) as f32 - 10_000.0) / 5_000.0)
            .collect()
    }
}

fn vector(id: u64, version: u64) -> Vec<f32> {
    Random(id * 1_000_003 + version).vector(DIM)
}

/// Finds everything there is, in clusters or not
fn everything() -> SearchParams {
    let mut params = SearchParams::top_k(100_000);
    params.nprobe = u32::MAX;
    params
}

fn by_id(found: &[Neighbor<u64>]) -> BTreeMap<u64, f32> {
    let map: BTreeMap<u64, f32> = found.iter().map(|n| (n.key, n.distance)).collect();
    assert_eq!(map.len(), found.len(), "a vector was found twice");
    map
}

/// Compares what a search finds with the vectors that must be there.
fn assert_finds(found: &[Neighbor<u64>], model: &Model, query: &[f32], raw: bool, context: &str) {
    let found = by_id(found);
    assert!(
        found.keys().eq(model.keys()),
        "{context}: found {} of {}",
        found.len(),
        model.len()
    );
    if raw {
        // Also not an old version
        for (id, distance) in &found {
            let expected = DistanceMetric::EuclideanSq.compute(query, &model[id]);
            assert_eq!(*distance, expected, "{context}: {id}");
        }
    }
}

fn versions(txn: &ReadTransaction) -> Model {
    let table = txn.open_table(VERSIONS).unwrap();
    let rows = table.iter().unwrap().map(|row| {
        let (id, version) = row.unwrap();
        (id.value(), vector(id.value(), version.value()))
    });
    rows.collect()
}

fn check_snapshot(db: &Database, definition: &IvfPqIndexDefinition, raw: bool, seed: u64) {
    let txn = db.begin_read().unwrap();
    let model = versions(&txn);
    let index = txn.open_ivfpq_index(definition).unwrap();
    let state = index.config().state();
    assert_eq!(index.config().num_vectors, model.len() as u64);
    let query = Random(seed).vector(DIM);
    let found = index.search(&txn, &query, &everything()).unwrap();
    assert_finds(&found, &model, &query, raw, &format!("state {state}"));
}

/// Inserts, updates and removes some vectors, one by one and as a batch.
fn change(
    txn: &WriteTransaction,
    definition: &IvfPqIndexDefinition,
    random: &mut Random,
    ids: u64,
) {
    let mut index = txn.open_ivfpq_index(definition).unwrap();
    let mut versions = txn.open_table(VERSIONS).unwrap();
    for _ in 0..4 {
        let (id, version) = (random.below(ids), random.below(1000));
        index.insert(id, &vector(id, version)).unwrap();
        versions.insert(id, version).unwrap();
    }
    let batch: Vec<(u64, u64)> = (0..6)
        .map(|_| (random.below(ids), random.below(1000)))
        .collect();
    let vectors = batch
        .iter()
        .map(|(id, version)| (*id, vector(*id, *version)));
    let mut new = 0;
    for (id, version) in &batch {
        new += u64::from(versions.insert(id, version).unwrap().is_none());
    }
    assert_eq!(index.insert_batch(vectors).unwrap(), new);
    for _ in 0..5 {
        let id = random.below(ids);
        let removed = versions.remove(id).unwrap().is_some();
        assert_eq!(index.remove(id).unwrap(), removed);
    }
}

fn fill(db: &Database, definition: &IvfPqIndexDefinition, ids: u64) {
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_ivfpq_index(definition).unwrap();
        index
            .insert_batch((0..ids).map(|id| (id, vector(id, 0))))
            .unwrap();
        let mut versions = txn.open_table(VERSIONS).unwrap();
        for id in 0..ids {
            versions.insert(id, 0).unwrap();
        }
    }
    txn.commit().unwrap();
}

fn state(db: &Database, definition: &IvfPqIndexDefinition) -> u8 {
    let txn = db.begin_read().unwrap();
    txn.open_ivfpq_index(definition).unwrap().config().state()
}

/// Two threads train, one writes, two search. Every search has to find exactly
/// the vectors of its snapshot.
fn transition_in_use(raw: bool) {
    const IDS: u64 = 1200;
    let definition = definition(DistanceMetric::EuclideanSq, raw);
    let db = database();
    fill(&db, &definition, IDS);
    let done = AtomicBool::new(false);
    // Commits and searches per state of the index
    let written: [AtomicU64; 4] = Default::default();
    let searched: [AtomicU64; 4] = Default::default();
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let mut random = Random(1);
            while !done.load(Ordering::Relaxed) {
                let txn = db.begin_write().unwrap();
                let state = {
                    let index = txn.open_ivfpq_index(&definition).unwrap();
                    index.config().state()
                };
                change(&txn, &definition, &mut random, IDS + 500);
                txn.commit().unwrap();
                written[state as usize].fetch_add(1, Ordering::Relaxed);
            }
        });
        let searchers: Vec<_> = (0..2)
            .map(|i| {
                let (db, done, definition, searched) = (&db, &done, &definition, &searched);
                scope.spawn(move || {
                    let mut seed = i;
                    while !done.load(Ordering::Relaxed) {
                        check_snapshot(db, definition, raw, seed);
                        searched[state(db, definition) as usize].fetch_add(1, Ordering::Relaxed);
                        seed += 2;
                    }
                })
            })
            .collect();
        let trainers: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    let options = options()
                        .with_vectors_per_step(10)
                        .with_max_step_time(Duration::from_millis(20));
                    db.train_ivfpq_index(&definition, &options, |_| Continue(()))
                })
            })
            .collect();
        let outcomes: Vec<_> = trainers.into_iter().map(|t| t.join()).collect();
        done.store(true, Ordering::Relaxed);
        for thread in searchers {
            thread.join().unwrap();
        }
        writer.join().unwrap();
        for outcome in outcomes {
            assert_eq!(outcome.unwrap().unwrap(), IvfPqTrainingOutcome::Trained);
        }
    });
    println!("raw={raw} written {written:?} searched {searched:?}");
    // Neither readers nor writers were shut out while vectors were moved
    assert!(written[2].load(Ordering::Relaxed) > 20, "{written:?}");
    assert!(searched[2].load(Ordering::Relaxed) > 5, "{searched:?}");

    assert_eq!(state(&db, &definition), 1);
    assert!(!db.ivfpq_training_due(&definition).unwrap());
    check_snapshot(&db, &definition, raw, 99);
}

#[test]
fn transition_in_use_with_raw_vectors() {
    transition_in_use(true);
}

#[test]
fn transition_in_use_without_raw_vectors() {
    transition_in_use(false);
}

/// Whenever the callback runs, also between k-means iterations, anyone can write. If a write transaction were open, this would never return.
#[test]
fn no_write_transaction_is_open_during_the_work() {
    for raw in [true, false] {
        let definition = definition(DistanceMetric::EuclideanSq, raw);
        let db = database();
        fill(&db, &definition, 700);
        let mut random = Random(3);
        let mut seen = Vec::new();
        let options = options().with_vectors_per_step(30);
        let outcome = db
            .train_ivfpq_index(&definition, &options, |progress| {
                seen.push(progress.clone());
                if *progress == IvfPqTrainingProgress::Training && seen.len() % 25 != 0 {
                    return Continue(());
                }
                let txn = db.begin_write().unwrap();
                change(&txn, &definition, &mut random, 800);
                txn.commit().unwrap();
                check_snapshot(&db, &definition, raw, seen.len() as u64);
                Continue(())
            })
            .unwrap();
        assert_eq!(outcome, IvfPqTrainingOutcome::Trained);
        let count = |p: &IvfPqTrainingProgress| seen.iter().filter(|s| *s == p).count();
        assert!(count(&IvfPqTrainingProgress::Sampling) >= 1);
        assert!(count(&IvfPqTrainingProgress::Training) >= 8 + 4);
        let mut moved = seen.iter().filter_map(|s| match s {
            IvfPqTrainingProgress::Moved { remaining, .. } => Some(*remaining),
            _ => None,
        });
        assert!(moved.clone().count() > 10);
        assert_eq!(moved.next_back(), Some(0));
        let released_all = seen
            .iter()
            .filter(|s| matches!(s, IvfPqTrainingProgress::Released { remaining: 0, .. }))
            .count();
        assert_eq!(released_all, usize::from(!raw));
        assert_eq!(state(&db, &definition), 1);
        check_snapshot(&db, &definition, raw, 0);
    }
}

/// The vectors that were the reason to train are removed meanwhile.
#[test]
fn not_trained_if_the_vectors_are_removed_meanwhile() {
    let definition = definition(DistanceMetric::EuclideanSq, true);
    let db = database();
    fill(&db, &definition, 700);
    let mut removed = false;
    let outcome = db
        .train_ivfpq_index(&definition, &options(), |progress| {
            if *progress == IvfPqTrainingProgress::Training && !removed {
                removed = true;
                let txn = db.begin_write().unwrap();
                {
                    let mut index = txn.open_ivfpq_index(&definition).unwrap();
                    let mut versions = txn.open_table(VERSIONS).unwrap();
                    for id in 0..700 {
                        assert!(index.remove(id).unwrap());
                        versions.remove(id).unwrap();
                    }
                }
                txn.commit().unwrap();
            }
            Continue(())
        })
        .unwrap();
    assert!(removed);
    assert_eq!(state(&db, &definition), 0);
    assert_eq!(outcome, IvfPqTrainingOutcome::NotDue);
    fill(&db, &definition, 20);
    check_snapshot(&db, &definition, true, 0);
}

/// Counts the bytes that are written, and takes some milliseconds for each 4096.
#[derive(Clone, Debug, Default)]
struct Counting(Arc<InMemoryBackend>, Arc<AtomicU64>, Arc<AtomicU64>);

impl StorageBackend for Counting {
    fn len(&self) -> Result<u64, BackendError> {
        self.0.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.0.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.0.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.0.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.1.fetch_add(data.len() as u64, Ordering::Relaxed);
        let delay = self.2.load(Ordering::Relaxed);
        if delay > 0 {
            let pages = (data.len() as u64).div_ceil(4096);
            std::thread::sleep(Duration::from_millis(delay * pages));
        }
        self.0.write(offset, data)
    }
}

/// The numbers of vectors that the first steps move
fn first_steps(delay: u64, limit: Duration) -> Vec<u64> {
    const VECTORS: u64 = 3200;
    let definition =
        IvfPqIndexDefinition::new("vectors", DIM as u32, 32, 4, DistanceMetric::EuclideanSq)
            .with_exact_limit(1);
    let backend = Counting::default();
    let db = Builder::new().create_with_backend(backend.clone()).unwrap();
    fill(&db, &definition, VECTORS);
    let options = IvfPqTrainingOptions::new()
        .with_max_iterations(2)
        .with_max_step_time(limit);
    let mut before = VECTORS;
    let mut steps = vec![];
    let outcome = db.train_ivfpq_index(&definition, &options, |progress| {
        match progress {
            IvfPqTrainingProgress::Stored { .. } => backend.2.store(delay, Ordering::Relaxed),
            IvfPqTrainingProgress::Moved { remaining, .. } => {
                steps.push(before - remaining);
                before = *remaining;
            }
            _ => {}
        }
        if steps.len() < 10 {
            Continue(())
        } else {
            Break(())
        }
    });
    assert_eq!(outcome.unwrap(), IvfPqTrainingOutcome::Stopped);
    steps
}

/// How long a step takes is only compared with limits that no machine can meet,
/// or none can miss: a step writes several pages, for 5 ms each.
#[test]
fn steps_adapt_to_the_speed_of_the_storage() {
    let slow = first_steps(5, Duration::from_millis(5));
    let fast = first_steps(0, Duration::MAX);
    println!("steps with slow storage {slow:?}, without a limit {fast:?}");
    assert_eq!(slow[..2], [16, 8]);
    assert!(slow.iter().all(|&vectors| (1..=16).contains(&vectors)));
    assert_eq!(fast[..6], [16, 32, 64, 128, 256, 256]);
}

/// The write transactions do not become larger with the number of vectors, as
/// long as the clusters do not.
#[test]
fn write_transactions_are_bounded() {
    let mut largest = Vec::new();
    for (clusters, vectors) in [(4, 400), (32, 3200)] {
        for raw in [true, false] {
            let definition = IvfPqIndexDefinition::new(
                "vectors",
                DIM as u32,
                clusters,
                4,
                DistanceMetric::EuclideanSq,
            )
            .with_exact_limit(1);
            let definition = if raw {
                definition.with_raw_vectors()
            } else {
                definition
            };
            let backend = Counting::default();
            let db = Builder::new().create_with_backend(backend.clone()).unwrap();
            fill(&db, &definition, vectors);
            let options = options().with_vectors_per_step(16);
            let mut before = vectors;
            let mut written = backend.1.load(Ordering::Relaxed);
            // Bytes written by each transaction. The first stores the centroids.
            let mut sizes = vec![];
            db.train_ivfpq_index(&definition, &options, |progress| {
                let now = backend.1.load(Ordering::Relaxed);
                if now != written {
                    sizes.push(now - written);
                    written = now;
                }
                match progress {
                    IvfPqTrainingProgress::Moved { remaining, .. } => {
                        assert!(before - remaining <= 16);
                        before = if *remaining == 0 { vectors } else { *remaining };
                    }
                    IvfPqTrainingProgress::Released { remaining, .. } => {
                        assert!(before - remaining <= 16);
                        before = *remaining;
                    }
                    _ => {}
                }
                Continue(())
            })
            .unwrap();
            assert!(sizes.len() as u64 > vectors / 16);
            let max = sizes[1..].iter().max().unwrap();
            println!(
                "{vectors} vectors, raw={raw}: {} commits, at most {max} bytes, first {}",
                sizes.len(),
                sizes[0]
            );
            largest.push(*max);
        }
    }
    // For 8 times the vectors, the 16 rows are in up to 16 pages, and the trees
    // are higher.
    assert!(largest[2] <= largest[0] + 40 * 4096, "{largest:?}");
    assert!(largest[3] <= largest[1] + 40 * 4096, "{largest:?}");
}

/// A handle that was opened before the transition and is used with a later
/// transaction, and the other way round.
#[test]
fn handles_work_with_other_transactions() {
    let definition = definition(DistanceMetric::EuclideanSq, true);
    let db = database();
    fill(&db, &definition, 500);
    let query = [0.5; DIM];
    let model: Model = (0..500).map(|id| (id, vector(id, 0))).collect();
    let mut transactions = vec![db.begin_read().unwrap()];
    let mut indexes = vec![transactions[0].open_ivfpq_index(&definition).unwrap()];
    let options = options().with_vectors_per_step(100);
    db.train_ivfpq_index(&definition, &options, |progress| {
        if matches!(progress, IvfPqTrainingProgress::Training) {
            return Continue(());
        }
        let txn = db.begin_read().unwrap();
        indexes.push(txn.open_ivfpq_index(&definition).unwrap());
        transactions.push(txn);
        Continue(())
    })
    .unwrap();
    let txn = db.begin_read().unwrap();
    indexes.push(txn.open_ivfpq_index(&definition).unwrap());
    transactions.push(txn);
    for (i, index) in indexes.iter().enumerate() {
        for (j, txn) in transactions.iter().enumerate() {
            let found = index.search(txn, &query, &everything()).unwrap();
            assert_finds(&found, &model, &query, true, &format!("{i} {j}"));
        }
    }
}

#[test]
fn only_trains_when_due_and_can_be_stopped() {
    for raw in [true, false] {
        let definition = definition(DistanceMetric::EuclideanSq, raw);
        let db = database();
        // Stops after so many reports of k-means, or of everything else
        let run = |training: usize, other: usize| {
            let mut calls = [0, 0];
            let options = options().with_vectors_per_step(8);
            db.train_ivfpq_index(&definition, &options, |progress| {
                let kind = usize::from(*progress != IvfPqTrainingProgress::Training);
                calls[kind] += 1;
                if calls[0] > training || calls[1] > other {
                    Break(())
                } else {
                    Continue(())
                }
            })
            .unwrap()
        };
        assert!(!db.ivfpq_training_due(&definition).unwrap());
        assert_eq!(run(9999, 9999), IvfPqTrainingOutcome::NotDue);
        fill(&db, &definition, 99);
        assert!(!db.ivfpq_training_due(&definition).unwrap());
        assert_eq!(run(9999, 9999), IvfPqTrainingOutcome::NotDue);
        assert_eq!(state(&db, &definition), 0);
        fill(&db, &definition, 300);
        assert!(db.ivfpq_training_due(&definition).unwrap());

        let mut stopped = 0;
        for (training, other) in [(0, 9999), (5, 9999), (30, 9999), (9999, 0)] {
            assert_eq!(run(training, other), IvfPqTrainingOutcome::Stopped);
            assert_eq!(state(&db, &definition), 0);
        }
        // Each call moves a few vectors
        while run(9999, 3) == IvfPqTrainingOutcome::Stopped {
            stopped += 1;
            check_snapshot(&db, &definition, raw, stopped);
            assert!(db.ivfpq_training_due(&definition).unwrap() || state(&db, &definition) == 1);
        }
        assert!(stopped > 10, "{stopped}");
        assert_eq!(state(&db, &definition), 1);
        assert_eq!(run(0, 0), IvfPqTrainingOutcome::NotDue);
        check_snapshot(&db, &definition, raw, 0);
    }
}

/// Restores a savepoint from before the training while vectors are moved, and
/// changes vectors, so that nothing computed before may be used.
#[test]
fn a_savepoint_can_be_restored_during_the_transition() {
    let definition = definition(DistanceMetric::EuclideanSq, true);
    let db = database();
    fill(&db, &definition, 400);
    let txn = db.begin_write().unwrap();
    let savepoint = txn.ephemeral_savepoint().unwrap();
    txn.abort().unwrap();
    let mut random = Random(8);
    let mut moves = 0;
    let options = options().with_vectors_per_step(20);
    let outcome = db
        .train_ivfpq_index(&definition, &options, |progress| {
            if matches!(progress, IvfPqTrainingProgress::Moved { .. }) {
                moves += 1;
                if moves == 5 || moves == 12 {
                    let mut txn = db.begin_write().unwrap();
                    txn.restore_savepoint(&savepoint).unwrap();
                    txn.commit().unwrap();
                    assert_eq!(state(&db, &definition), 0);
                    let txn = db.begin_write().unwrap();
                    change(&txn, &definition, &mut random, 400);
                    txn.commit().unwrap();
                }
            }
            if *progress != IvfPqTrainingProgress::Training {
                check_snapshot(&db, &definition, true, moves);
            }
            Continue(())
        })
        .unwrap();
    assert_eq!(outcome, IvfPqTrainingOutcome::Trained);
    assert!(moves > 25);
    check_snapshot(&db, &definition, true, 0);
}

/// `train` on an index that searches exactly keeps what is in it.
#[test]
fn train_keeps_the_vectors_of_an_untrained_index() {
    for raw in [true, false] {
        let definition = definition(DistanceMetric::EuclideanSq, raw);
        let db = database();
        fill(&db, &definition, 300);
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&definition).unwrap();
            index
                .train((0..200).map(|id| (id, vector(id, 0))), 4)
                .unwrap();
            assert_eq!(index.config().num_vectors, 300);
            assert!(index.training_due());
        }
        change(&txn, &definition, &mut Random(4), 350);
        txn.commit().unwrap();
        check_snapshot(&db, &definition, raw, 1);
        let outcome = db.train_ivfpq_index(&definition, &options(), |_| Continue(()));
        assert_eq!(outcome.unwrap(), IvfPqTrainingOutcome::Trained);
        check_snapshot(&db, &definition, raw, 2);

        // Training again removes everything, as documented
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&definition).unwrap();
            index
                .train((0..200).map(|id| (id, vector(id, 0))), 4)
                .unwrap();
            assert_eq!(index.config().num_vectors, 0);
            assert!(index.search(&[0.0; DIM], &everything()).unwrap().is_empty());
        }
        txn.commit().unwrap();
    }
}

fn clustered(n: u64, dim: usize) -> Vec<(u64, Vec<f32>)> {
    let mut random = Random(77);
    let centers: Vec<Vec<f32>> = (0..40).map(|_| random.vector(dim)).collect();
    (0..n)
        .map(|id| {
            let center = &centers[random.below(40) as usize];
            let noise = random.vector(dim);
            let v = center.iter().zip(noise).map(|(c, n)| c + n * 0.35);
            (id, v.collect())
        })
        .collect()
}

/// The distances have the same scale before, during and after the transition,
/// filters work, and the results are the ones of an index that was trained with
/// the same vectors by `train`.
fn same_as_trained_directly(metric: DistanceMetric) {
    let vectors = clustered(800, 8);
    let queries = clustered(40, 8);
    let filter = MetadataFilter::Eq("odd".into(), MetadataValue::Bool(true));
    for raw in [true, false] {
        let definition =
            IvfPqIndexDefinition::new("vectors", 8, 16, 2, metric).with_exact_limit(500);
        let definition = if raw {
            definition.with_raw_vectors()
        } else {
            definition
        };
        let (grown, direct) = (database(), database());
        for (db, train) in [(&grown, false), (&direct, true)] {
            let txn = db.begin_write().unwrap();
            {
                let mut index = txn.open_ivfpq_index(&definition).unwrap();
                if train {
                    index.train(vectors.iter().cloned(), 3).unwrap();
                }
                index.insert_batch(vectors.iter().cloned()).unwrap();
                for id in (0..800).step_by(3) {
                    let mut metadata = MetadataMap::new();
                    metadata.insert("odd", MetadataValue::Bool(id % 2 == 1));
                    index.insert_metadata(id, &metadata).unwrap();
                }
            }
            txn.commit().unwrap();
        }
        let search = |db: &Database, filtered: bool| -> Vec<Vec<(u64, f32)>> {
            let txn = db.begin_read().unwrap();
            let index = txn.open_ivfpq_index(&definition).unwrap();
            let mut params = SearchParams::top_k(10);
            params.nprobe = 4;
            if filtered {
                params = params.with_filter(filter.clone());
            }
            queries
                .iter()
                .map(|(_, query)| {
                    let found = index.search(&txn, query, &params).unwrap();
                    assert_eq!(found.len(), 10);
                    assert!(!filtered || found.iter().all(|n| n.key % 3 != 0 || n.key % 2 == 1));
                    found.iter().map(|n| (n.key, n.distance)).collect()
                })
                .collect()
        };
        let exact = search(&grown, false);
        let recall = |results: &[Vec<(u64, f32)>]| -> usize {
            let pairs = results.iter().zip(&exact);
            pairs
                .map(|(a, b)| {
                    a.iter()
                        .filter(|(id, _)| b.iter().any(|(e, _)| e == id))
                        .count()
                })
                .sum()
        };
        let options = IvfPqTrainingOptions::new()
            .with_max_iterations(3)
            .with_vectors_per_step(80)
            .with_max_step_time(Duration::MAX);
        let mut during = Vec::new();
        grown
            .train_ivfpq_index(&definition, &options, |progress| {
                if matches!(progress, IvfPqTrainingProgress::Moved { .. }) {
                    during.push(recall(&search(&grown, false)));
                    search(&grown, true);
                }
                Continue(())
            })
            .unwrap();
        for filtered in [false, true] {
            assert_eq!(search(&grown, filtered), search(&direct, filtered));
        }
        let after = search(&grown, false);
        println!(
            "{metric} raw={raw}: recall during {during:?}, after {} of 400",
            recall(&after)
        );
        // Were the scales different, one of the two kinds of vectors would
        // push out the other while they are mixed.
        for recall_during in during {
            assert!(recall_during + 40 >= recall(&after));
        }
        for (before, after) in exact.iter().zip(&after) {
            assert!(
                (before[0].1 - after[0].1).abs() < 1.5,
                "{before:?} {after:?}"
            );
        }
    }
}

#[test]
fn same_as_trained_directly_euclidean() {
    same_as_trained_directly(DistanceMetric::EuclideanSq);
}

#[test]
fn same_as_trained_directly_cosine() {
    same_as_trained_directly(DistanceMetric::Cosine);
}

#[test]
fn same_as_trained_directly_dot_product() {
    same_as_trained_directly(DistanceMetric::DotProduct);
}

#[test]
fn same_as_trained_directly_manhattan() {
    same_as_trained_directly(DistanceMetric::Manhattan);
}

/// Training on a part of the vectors, as with a large index, is as good as
/// `train` with as many of them.
#[test]
fn a_sample_is_as_good_as_the_same_number_of_vectors() {
    const SAMPLE: usize = 500;
    let vectors = clustered(2000, 8);
    let queries = clustered(60, 8);
    let definition = IvfPqIndexDefinition::new("vectors", 8, 16, 2, DistanceMetric::EuclideanSq)
        .with_exact_limit(500);
    let (grown, direct) = (database(), database());
    for (db, train) in [(&grown, false), (&direct, true)] {
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&definition).unwrap();
            if train {
                let sample = vectors.iter().step_by(vectors.len() / SAMPLE);
                index.train(sample.cloned(), 5).unwrap();
            }
            index.insert_batch(vectors.iter().cloned()).unwrap();
        }
        txn.commit().unwrap();
    }
    let search = |db: &Database| -> Vec<Vec<u64>> {
        let txn = db.begin_read().unwrap();
        let index = txn.open_ivfpq_index(&definition).unwrap();
        let mut params = SearchParams::top_k(10);
        params.nprobe = 4;
        let found = queries
            .iter()
            .map(|(_, query)| index.search(&txn, query, &params).unwrap());
        found
            .map(|found| found.iter().map(|n| n.key).collect())
            .collect()
    };
    let exact = search(&grown);
    let options = IvfPqTrainingOptions::new()
        .with_max_iterations(5)
        .with_memory(SAMPLE * 8 * 4);
    let outcome = grown.train_ivfpq_index(&definition, &options, |_| Continue(()));
    assert_eq!(outcome.unwrap(), IvfPqTrainingOutcome::Trained);
    let recall = |results: Vec<Vec<u64>>| -> usize {
        let pairs = results.iter().zip(&exact);
        pairs
            .map(|(a, b)| a.iter().filter(|id| b.contains(id)).count())
            .sum()
    };
    let (sampled, direct) = (recall(search(&grown)), recall(search(&direct)));
    println!("recall during: sampled {sampled}, direct {direct} of 600");
    assert!(sampled + 30 >= direct, "{sampled} {direct}");
}

struct Commit {
    content: Model,
    begin: usize,
    durable: Option<usize>,
}

fn open(disk: &Disk) -> Result<Database, Error> {
    let mut builder = Builder::new();
    builder.set_cache_size(64 * 1024);
    builder.set_region_size(1024 * 1024);
    Ok(builder.create_with_backend(disk.clone())?)
}

/// Loses power at many points of a transition during which vectors are changed.
/// What is left must have the vectors of a commit, not older than the last
/// durable one, and the transition must be able to continue.
fn power_cuts(raw: bool) {
    let definition =
        IvfPqIndexDefinition::new("vectors", DIM as u32, 4, 2, DistanceMetric::EuclideanSq)
            .with_exact_limit(100);
    let definition = if raw {
        definition.with_raw_vectors()
    } else {
        definition
    };
    let options = IvfPqTrainingOptions::new()
        .with_max_iterations(1)
        .with_vectors_per_step(18)
        .with_max_step_time(Duration::MAX);
    let disk = Disk::new(vec![]);
    let db = open(&disk).unwrap();
    fill(&db, &definition, 130);
    let content = |db: &Database| versions(&db.begin_read().unwrap());
    let mut commits = vec![Commit {
        content: content(&db),
        begin: 0,
        durable: Some(disk.operations()),
    }];
    let first = disk.operations();
    let mut random = Random(6);
    let mut calls = 0;
    db.train_ivfpq_index(&definition, &options, |progress| {
        calls += 1;
        let moving = !matches!(progress, IvfPqTrainingProgress::Training);
        if moving && calls % 2 == 0 {
            let begin = disk.operations();
            let txn = db.begin_write().unwrap();
            change(&txn, &definition, &mut random, 150);
            txn.commit().unwrap();
            commits.push(Commit {
                content: content(&db),
                begin,
                durable: Some(disk.operations()),
            });
        }
        Continue(())
    })
    .unwrap();
    drop(db);

    let operations = disk.operations();
    let mut cuts = disk.power_cuts();
    let mut states = [0; 4];
    let step = (operations - first) / 40 + 1;
    for cut in (first..=operations).step_by(step) {
        cuts.advance_to(cut);
        for loss in [Loss::Everything, Loss::Random(cut as u64), Loss::Nothing] {
            let context = format!("cut after {cut} of {operations}, {loss:?}");
            let left = Disk::new(cuts.image(loss));
            let db = open(&left).unwrap_or_else(|e| panic!("{context}: {e}"));
            let survived = content(&db);
            let oldest = commits
                .iter()
                .rposition(|commit| commit.durable.is_some_and(|durable| durable <= cut))
                .unwrap();
            assert!(
                commits[oldest..]
                    .iter()
                    .any(|commit| commit.begin <= cut && commit.content == survived),
                "{context}: not the content of a commit"
            );
            states[state(&db, &definition) as usize] += 1;
            check_snapshot(&db, &definition, raw, cut as u64);

            // The power fails again while it continues
            left.cut_power_after(cut % 60);
            let _ = db.train_ivfpq_index(&definition, &options, |_| Continue(()));
            drop(db);
            let left = Disk::new(left.after_power_cut(Loss::Random(cut as u64 + 1)));
            let mut db = open(&left).unwrap_or_else(|e| panic!("{context}, twice: {e}"));
            assert_eq!(content(&db), survived, "{context}, twice");
            check_snapshot(&db, &definition, raw, cut as u64 + 1);
            db.train_ivfpq_index(&definition, &options, |_| Continue(()))
                .unwrap();
            assert_eq!(state(&db, &definition), 1, "{context}");
            assert_eq!(content(&db), survived);
            check_snapshot(&db, &definition, raw, cut as u64 + 2);
            assert!(db.check_integrity().unwrap(), "{context}");
        }
    }
    println!("raw={raw}: {operations} operations, states after the cuts {states:?}");
    assert!(
        states[0] > 0 && states[1] > 0 && states[2] > 5,
        "{states:?}"
    );
    assert!(raw || states[3] > 5, "{states:?}");
}

#[test]
fn power_cuts_with_raw_vectors() {
    power_cuts(true);
}

#[test]
fn power_cuts_without_raw_vectors() {
    power_cuts(false);
}
