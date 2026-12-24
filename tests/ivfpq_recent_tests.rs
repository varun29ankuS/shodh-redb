//! Small changes of a trained vector index are not written into the clusters at
//! once. Searches must find the same as if they were.

// Not all of it is needed here
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    Builder, Database, DistanceMetric, IvfPqIndexDefinition, IvfPqTrainingOptions,
    IvfPqTrainingOutcome, MetadataFilter, MetadataMap, MetadataValue, Neighbor, ReadableDatabase,
    ReadableTableMetadata, SearchParams, TableHandle, WriteTransaction,
};
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::time::Duration;

const DIM: usize = 16;
const CLUSTERS: u32 = 3;

fn definition(metric: DistanceMetric, raw: bool) -> IvfPqIndexDefinition {
    let definition = IvfPqIndexDefinition::new("vectors", DIM as u32, CLUSTERS, 8, metric);
    if raw {
        definition.with_raw_vectors()
    } else {
        definition
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) % n
    }
}

/// The seeds are few, so there are many equal vectors
const SEEDS: u64 = 150;

fn vector(seed: u64) -> Vec<f32> {
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    (0..DIM)
        .map(|_| random.below(1 << 24) as f32 / (1u64 << 24) as f32 - 0.5)
        .collect()
}

fn open(disk: &Disk) -> Database {
    let mut builder = Builder::new();
    builder.set_cache_size(1024 * 1024);
    builder.set_region_size(4 * 1024 * 1024);
    builder.create_with_backend(disk.clone()).unwrap()
}

/// The changes that are not in the clusters
fn unmerged(db: &Database) -> u64 {
    let txn = db.begin_read().unwrap();
    let tables: Vec<_> = txn.list_tables().unwrap().collect();
    tables
        .into_iter()
        .find(|table| table.name() == "__ivfpq:vectors:recent")
        .map_or(0, |table| {
            txn.open_untyped_table(table).unwrap().len().unwrap()
        })
}

/// What an index should contain: the seeds of the vectors and the metadata
#[derive(Clone, Default, PartialEq, Debug)]
struct Model {
    vectors: BTreeMap<u64, u64>,
    metadata: BTreeMap<u64, u64>,
}

impl Model {
    fn change(
        &mut self,
        txn: &WriteTransaction,
        definition: &IvfPqIndexDefinition,
        random: &mut Random,
        ids: u64,
    ) {
        let mut index = txn.open_ivfpq_index(definition).unwrap();
        match random.below(20) {
            0..=7 => {
                for _ in 0..=random.below(4) {
                    let (id, seed) = (random.below(ids), random.below(SEEDS));
                    index.insert(id, &vector(seed)).unwrap();
                    self.vectors.insert(id, seed);
                }
            }
            8..=13 => {
                for _ in 0..=random.below(4) {
                    let id = random.below(ids);
                    let removed = index.remove(id).unwrap();
                    assert_eq!(removed, self.vectors.remove(&id).is_some());
                    if removed {
                        self.metadata.remove(&id);
                    }
                }
            }
            14..=16 => {
                let id = random.below(ids);
                if self.vectors.contains_key(&id) {
                    let group = random.below(3);
                    let mut metadata = MetadataMap::new();
                    metadata.insert("group".to_string(), MetadataValue::U64(group));
                    index.insert_metadata(id, &metadata).unwrap();
                    self.metadata.insert(id, group);
                }
            }
            kind => {
                // Few or many for each cluster, and some more than once
                let count = if kind == 19 { 150 } else { random.below(30) };
                let batch: Vec<_> = (0..count)
                    .map(|_| (random.below(ids), random.below(SEEDS)))
                    .collect();
                let new = index
                    .insert_batch(batch.iter().map(|(id, seed)| (*id, vector(*seed))))
                    .unwrap();
                let before = self.vectors.len();
                self.vectors.extend(batch);
                assert_eq!(new as usize, self.vectors.len() - before);
            }
        }
        assert_eq!(index.config().num_vectors, self.vectors.len() as u64);
    }

    /// An index with the same content, in which everything is in the clusters
    fn merged(&self, image: &[u8], definition: &IvfPqIndexDefinition) -> Database {
        let db = open(&Disk::new(image.to_vec()));
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(definition).unwrap();
            index
                .insert_batch(self.vectors.iter().map(|(id, seed)| (*id, vector(*seed))))
                .unwrap();
            for (id, group) in &self.metadata {
                let mut metadata = MetadataMap::new();
                metadata.insert("group".to_string(), MetadataValue::U64(*group));
                index.insert_metadata(*id, &metadata).unwrap();
            }
        }
        txn.commit().unwrap();
        assert_eq!(unmerged(&db), 0);
        db
    }
}

/// Runs many searches, which look at one or all clusters, with and without a filter.
fn search_all(
    mut search: impl FnMut(&[f32], &SearchParams) -> Vec<Neighbor<u64>>,
) -> Vec<Vec<(u64, u32)>> {
    let mut all = vec![];
    for query in [3, SEEDS + 1] {
        for nprobe in [1, CLUSTERS] {
            // With so many equal vectors, the last result is one of several that are
            // equally near
            for (k, candidates) in [(1, 1), (7, 20), (5000, 5000)] {
                for filter in [None, Some(1)] {
                    for rerank in [false, true] {
                        let mut params = SearchParams::top_k(k);
                        params.nprobe = nprobe;
                        params.candidates = candidates;
                        params.rerank = rerank;
                        params.filter = filter.map(|group| {
                            MetadataFilter::Eq("group".to_string(), MetadataValue::U64(group))
                        });
                        let found = search(&vector(query), &params);
                        all.push(
                            found
                                .iter()
                                .map(|x| (x.key, x.distance.to_bits()))
                                .collect(),
                        );
                    }
                }
            }
        }
    }
    all
}

fn read(db: &Database, definition: &IvfPqIndexDefinition) -> Vec<Vec<(u64, u32)>> {
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(definition).unwrap();
    search_all(|query, params| index.search(&txn, query, params).unwrap())
}

/// Everything that is in the index: a distance from the codes for every vector, and one
/// from the raw vector. This is much faster than all searches.
fn content(db: &Database, definition: &IvfPqIndexDefinition) -> [Vec<(u64, u32)>; 2] {
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(definition).unwrap();
    [false, true].map(|rerank| {
        let mut params = SearchParams::top_k(5000);
        params.nprobe = CLUSTERS;
        params.candidates = 5000;
        params.rerank = rerank;
        let found = index.search(&txn, &vector(SEEDS + 1), &params).unwrap();
        found
            .iter()
            .map(|x| (x.key, x.distance.to_bits()))
            .collect()
    })
}

fn check(db: &Database, model: &Model, image: &[u8], definition: &IvfPqIndexDefinition) {
    let expected = read(&model.merged(image, definition), definition);
    assert_eq!(
        expected.iter().map(Vec::len).max().unwrap(),
        model.vectors.len()
    );
    assert!(read(db, definition) == expected);
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(definition).unwrap();
    assert_eq!(index.config().num_vectors, model.vectors.len() as u64);
}

fn trained(definition: &IvfPqIndexDefinition) -> Vec<u8> {
    let disk = Disk::new(vec![]);
    let db = open(&disk);
    let txn = db.begin_write().unwrap();
    txn.open_ivfpq_index(definition)
        .unwrap()
        .train((0..SEEDS).map(|seed| (seed, vector(seed))), 5)
        .unwrap();
    txn.commit().unwrap();
    drop(db);
    disk.after_power_cut(Loss::Nothing)
}

fn same_as_merged(metric: DistanceMetric) {
    for raw in [false, true] {
        let definition = definition(metric, raw);
        let image = trained(&definition);
        let disk = Disk::new(image.clone());
        let mut db = open(&disk);
        let mut random = Random(0xdead_beef + u64::from(raw));
        let mut model = Model::default();
        let ids = 900;
        // Opened early, and used with later transactions
        let old_handle = db
            .begin_read()
            .unwrap()
            .open_ivfpq_index(&definition)
            .unwrap();

        let txn = db.begin_write().unwrap();
        txn.open_ivfpq_index(&definition)
            .unwrap()
            .insert_batch((0..600).map(|id| (id, vector(id % SEEDS))))
            .unwrap();
        txn.commit().unwrap();
        model.vectors.extend((0..600).map(|id| (id, id % SEEDS)));

        let (mut with_rows, mut merges, mut before) = (0, 0, 0);
        for round in 0..200 {
            let txn = db.begin_write().unwrap();
            let mut changed = model.clone();
            for _ in 0..=random.below(3) {
                changed.change(&txn, &definition, &mut random, ids);
            }
            if round % 20 == 7 {
                // Before the commit
                let mut index = txn.open_ivfpq_index(&definition).unwrap();
                let found = search_all(|query, params| index.search(query, params).unwrap());
                let expected = read(&changed.merged(&image, &definition), &definition);
                assert!(found == expected);
            }
            if random.below(6) == 0 {
                txn.abort().unwrap();
            } else {
                txn.commit().unwrap();
                model = changed;
            }
            let rows = unmerged(&db);
            merges += u32::from(rows < before);
            before = rows;
            if round % 25 == 24 {
                drop(db);
                db = open(&disk);
            }
            if round % 10 == 0 {
                with_rows += u32::from(rows > 0);
                check(&db, &model, &image, &definition);
                let txn = db.begin_read().unwrap();
                let found =
                    search_all(|query, params| old_handle.search(&txn, query, params).unwrap());
                assert!(found == read(&db, &definition));
            }
        }
        // Otherwise this test proves nothing
        assert!(with_rows >= 10 && merges >= 10, "{with_rows} {merges}");

        // Removing everything one by one leaves nothing that could be found
        for ids in (0..ids).collect::<Vec<_>>().chunks(100) {
            let txn = db.begin_write().unwrap();
            {
                let mut index = txn.open_ivfpq_index(&definition).unwrap();
                for id in ids {
                    let removed = index.remove(*id).unwrap();
                    assert_eq!(removed, model.vectors.remove(id).is_some());
                }
            }
            txn.commit().unwrap();
        }
        assert!(read(&db, &definition).iter().all(Vec::is_empty));
        assert!(db.check_integrity().unwrap());
    }
}

#[test]
fn same_as_merged_euclidean() {
    same_as_merged(DistanceMetric::EuclideanSq);
}

#[test]
fn same_as_merged_cosine() {
    same_as_merged(DistanceMetric::Cosine);
}

#[test]
fn same_as_merged_dot_product() {
    same_as_merged(DistanceMetric::DotProduct);
}

#[test]
fn same_as_merged_manhattan() {
    same_as_merged(DistanceMetric::Manhattan);
}

/// Changes between the steps of a conversion, which also go into the table.
#[test]
fn same_as_merged_while_converting() {
    for raw in [false, true] {
        let definition = definition(DistanceMetric::EuclideanSq, raw).with_exact_limit(100);
        let disk = Disk::new(vec![]);
        let db = open(&disk);
        let mut model = Model::default();
        let mut random = Random(77);
        let txn = db.begin_write().unwrap();
        txn.open_ivfpq_index(&definition)
            .unwrap()
            .insert_batch((0..900).map(|id| (id, vector(id % SEEDS))))
            .unwrap();
        txn.commit().unwrap();
        model.vectors.extend((0..900).map(|id| (id, id % SEEDS)));

        // The number of steps, and with it all that is random here, must not depend on
        // how fast the machine is
        let options = IvfPqTrainingOptions::new()
            .with_vectors_per_step(10)
            .with_max_step_time(Duration::from_secs(3600));
        let mut with_rows = 0;
        let outcome = db
            .train_ivfpq_index(&definition, &options, |_| {
                let txn = db.begin_write().unwrap();
                model.change(&txn, &definition, &mut random, 1000);
                txn.commit().unwrap();
                with_rows += u32::from(unmerged(&db) > 0);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(outcome, IvfPqTrainingOutcome::Trained);
        assert!(with_rows > 20, "{with_rows}");
        assert!(!db.ivfpq_training_due(&definition).unwrap());
        assert_eq!(
            db.train_ivfpq_index(&definition, &options, |_| ControlFlow::Continue(()))
                .unwrap(),
            IvfPqTrainingOutcome::NotDue
        );

        // The same centroids without vectors
        let empty = Disk::new(disk.after_power_cut(Loss::Nothing));
        let copy = open(&empty);
        let txn = copy.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&definition).unwrap();
            for id in 0..1000 {
                index.remove(id).unwrap();
            }
            assert_eq!(index.config().num_vectors, 0);
        }
        txn.commit().unwrap();
        drop(copy);
        let image = empty.after_power_cut(Loss::Nothing);

        for _ in 0..30 {
            let txn = db.begin_write().unwrap();
            model.change(&txn, &definition, &mut random, 1000);
            txn.commit().unwrap();
        }
        assert!(unmerged(&db) > 0);
        check(&db, &model, &image, &definition);
    }
}

/// A transaction can have several handles for one index.
#[test]
fn several_handles() {
    let definition = definition(DistanceMetric::EuclideanSq, true);
    let image = trained(&definition);
    let db = open(&Disk::new(image.clone()));
    let mut model = Model::default();
    let txn = db.begin_write().unwrap();
    txn.open_ivfpq_index(&definition)
        .unwrap()
        .insert_batch((0..600).map(|id| (id, vector(id % SEEDS))))
        .unwrap();
    txn.commit().unwrap();
    model.vectors.extend((0..600).map(|id| (id, id % SEEDS)));
    assert_eq!(unmerged(&db), 0);

    let txn = db.begin_write().unwrap();
    {
        let mut first = txn.open_ivfpq_index(&definition).unwrap();
        let mut second = txn.open_ivfpq_index(&definition).unwrap();
        // Replaced, so that the number of vectors stays the same
        first.insert(1, &vector(2)).unwrap();
        second.insert(2, &vector(3)).unwrap();
        second.insert(1, &vector(4)).unwrap();
        first.insert(3, &vector(5)).unwrap();
        model.vectors.extend([(1, 4), (2, 3), (3, 5)]);
        let expected = read(&model.merged(&image, &definition), &definition);
        for index in [&mut first, &mut second] {
            assert!(search_all(|q, params| index.search(q, params).unwrap()) == expected);
        }
        drop(second);
        drop(first);
    }
    txn.commit().unwrap();
    assert!(unmerged(&db) >= 3);
    check(&db, &model, &image, &definition);
}

/// Training again removes everything, also what was not in the clusters.
#[test]
fn train_again() {
    let definition = definition(DistanceMetric::Cosine, false);
    let db = open(&Disk::new(trained(&definition)));
    for _ in 0..2 {
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&definition).unwrap();
            let vectors = (0..600).map(|id| (id, vector(id % SEEDS)));
            index.insert_batch(vectors).unwrap();
        }
        txn.commit().unwrap();
        let txn = db.begin_write().unwrap();
        txn.open_ivfpq_index(&definition)
            .unwrap()
            .insert(700, &vector(1))
            .unwrap();
        txn.commit().unwrap();
        assert!(unmerged(&db) > 0);

        let txn = db.begin_write().unwrap();
        let mut index = txn.open_ivfpq_index(&definition).unwrap();
        let sample = (0..SEEDS).map(|seed| (seed, vector(seed)));
        index.train(sample, 5).unwrap();
        assert!(!index.remove(700).unwrap());
        drop(index);
        txn.commit().unwrap();
        assert_eq!(unmerged(&db), 0);
        assert!(read(&db, &definition).iter().all(Vec::is_empty));
    }
}

/// After a power cut at any time, the index has the content of a commit.
#[test]
fn power_cut() {
    let definition = definition(DistanceMetric::EuclideanSq, true);
    let trained = trained(&definition);
    let mut model = Model::default();
    let image = {
        let disk = Disk::new(trained.clone());
        let db = open(&disk);
        let txn = db.begin_write().unwrap();
        txn.open_ivfpq_index(&definition)
            .unwrap()
            .insert_batch((0..600).map(|id| (id, vector(id % SEEDS))))
            .unwrap();
        txn.commit().unwrap();
        drop(db);
        disk.after_power_cut(Loss::Nothing)
    };
    model.vectors.extend((0..600).map(|id| (id, id % SEEDS)));

    let disk = Disk::new(image);
    let db = open(&disk);
    // What searches find after each commit, and the operations before and after it
    let mut commits = vec![(content(&db, &definition), 0, disk.operations())];
    let (mut rows, mut merges) = (0, 0);
    for i in 0..60 {
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&definition).unwrap();
            if i % 3 == 2 {
                assert!(index.remove(i).unwrap());
                model.vectors.remove(&i);
            } else {
                index.insert(595 + i, &vector(i)).unwrap();
                model.vectors.insert(595 + i, i);
            }
        }
        let begin = disk.operations();
        txn.commit().unwrap();
        commits.push((content(&db, &definition), begin, disk.operations()));
        merges += u32::from(unmerged(&db) < rows);
        rows = unmerged(&db);
    }
    assert!(merges > 0 && rows > 0);
    check(&db, &model, &trained, &definition);
    drop(db);

    let mut cuts = disk.power_cuts();
    let first = commits[0].2;
    for cut in first..=disk.operations() {
        cuts.advance_to(cut);
        for loss in [Loss::Everything, Loss::Random(cut as u64)] {
            let context = format!("cut after {cut}, {loss:?}");
            let db = open(&Disk::new(cuts.image(loss)));
            let found = content(&db, &definition);
            let oldest = commits.iter().rposition(|x| x.2 <= cut).unwrap();
            assert!(
                commits[oldest..].iter().any(|x| x.1 <= cut && x.0 == found),
                "{context}"
            );
        }
    }
}
