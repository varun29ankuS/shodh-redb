//! Removing vectors when the storage is full.

// Not all of it is needed here
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BackendError, Builder, Database, DistanceMetric, Error, IvfPqIndex, IvfPqIndexDefinition,
    MetadataMap, MetadataValue, ReadTransaction, ReadableDatabase, ReadableTable,
    ReadableTableMetadata, SearchParams, StorageBackend, StorageError, TableDefinition,
    WriteTransaction, backends::InMemoryBackend,
};
use std::collections::BTreeSet;

const FILLER: TableDefinition<u64, &[u8]> = TableDefinition::new("filler");
const PAGE: u64 = 4096;
const DIM: usize = 16;

#[derive(Debug)]
struct Limited {
    disk: Disk,
    capacity: u64,
}

impl StorageBackend for Limited {
    fn len(&self) -> Result<u64, BackendError> {
        self.disk.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.disk.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        assert!(len <= self.capacity);
        self.disk.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.disk.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        assert!(offset + data.len() as u64 <= self.capacity);
        self.disk.write(offset, data)
    }

    fn capacity(&self) -> Option<u64> {
        Some(self.capacity)
    }
}

fn vector(id: u64) -> Vec<f32> {
    let mut state = id.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..DIM)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Case {
    pages: u64,
    clusters: u32,
    codes: u32,
    raw: bool,
    trained: bool,
    /// Vectors in the index, if so many fit, before the rest is filled with other data.
    /// `None` if the index takes all it can.
    vectors: Option<u64>,
}

struct Full {
    case: Case,
    disk: Disk,
    db: Database,
    ids: BTreeSet<u64>,
}

impl Case {
    fn definition(&self) -> IvfPqIndexDefinition {
        let definition = IvfPqIndexDefinition::new(
            "vectors",
            DIM as u32,
            self.clusters,
            self.codes,
            DistanceMetric::EuclideanSq,
        );
        if self.raw {
            definition.with_raw_vectors()
        } else {
            definition
        }
    }

    fn open(&self, disk: &Disk) -> Database {
        let mut builder = Builder::new();
        builder.set_cache_size(1024 * 1024);
        builder.set_region_size(512 * 1024);
        builder
            .create_with_backend(Limited {
                disk: disk.clone(),
                capacity: self.pages * PAGE,
            })
            .unwrap()
    }

    /// Fills the storage until not even one small entry fits.
    fn fill(self, savepoint: bool) -> Full {
        let disk = Disk::new(vec![]);
        let db = self.open(&disk);
        let mut full = Full {
            case: self,
            disk,
            db,
            ids: BTreeSet::new(),
        };
        let definition = self.definition();
        let txn = full.db.begin_write().unwrap();
        if self.trained {
            txn.open_ivfpq_index(&definition)
                .unwrap()
                .train((0..300).map(|id| (id, vector(id))), 3)
                .unwrap();
        }
        // Not all of the storage is filled by the index
        for key in 0..10 {
            let mut table = txn.open_table(FILLER).unwrap();
            table.insert(key, [1u8; 500].as_slice()).unwrap();
        }
        txn.commit().unwrap();

        // Pages that the last commits have freed can only be used after one that failed
        const ATTEMPTS: u32 = 3;
        let limit = self.vectors.unwrap_or(u64::MAX);
        for batch in [100, 1] {
            let mut failed = 0;
            while failed < ATTEMPTS {
                let first = full.ids.last().map_or(0, |last| last + 1);
                let ids = first..(first + batch).min(limit);
                if ids.is_empty() {
                    break;
                }
                failed = match full.insert(ids) {
                    Ok(()) => 0,
                    Err(()) => failed + 1,
                };
            }
        }
        let mut key = 10;
        for len in [30_000, 3000, 10] {
            let mut failed = 0;
            while failed < ATTEMPTS {
                let txn = full.db.begin_write().unwrap();
                let result = (txn.open_table(FILLER).unwrap())
                    .insert(key, vec![1u8; len].as_slice())
                    .map(|_| ());
                match result {
                    Ok(()) => {
                        txn.commit().unwrap();
                        key += 1;
                        failed = 0;
                    }
                    Err(StorageError::OutOfSpace) => failed += 1,
                    Err(error) => panic!("{error}"),
                }
            }
            if savepoint && len == 30_000 {
                // Leaves some space, so that there are changes that it holds
                let txn = full.db.begin_write().unwrap();
                txn.persistent_savepoint().unwrap();
                txn.commit().unwrap();
            }
        }
        full.check();
        full
    }
}

fn is_out_of_space(error: &Error) -> bool {
    matches!(error, Error::OutOfSpace)
}

impl Full {
    fn insert(&mut self, ids: std::ops::Range<u64>) -> Result<(), ()> {
        let definition = self.case.definition();
        let txn = self.db.begin_write().unwrap();
        let result = (|| {
            let mut index = txn.open_ivfpq_index(&definition)?;
            index.insert_batch(ids.clone().map(|id| (id, vector(id))))?;
            for id in ids.clone().filter(|id| id % 3 == 0) {
                let mut metadata = MetadataMap::new();
                metadata.insert("group".to_string(), MetadataValue::U64(id));
                index.insert_metadata(id, &metadata)?;
            }
            Ok::<(), Error>(())
        })();
        let result = match result {
            Ok(()) => txn.commit().map_err(Error::from),
            Err(error) => Err(error),
        };
        match result {
            Ok(()) => {
                self.ids.extend(ids);
                Ok(())
            }
            Err(error) => {
                assert!(is_out_of_space(&error), "{error}");
                Err(())
            }
        }
    }

    /// Removes vectors in one transaction, with a new handle for each of them or not.
    fn remove(&mut self, ids: &[u64]) -> Result<(), Error> {
        let definition = self.case.definition();
        let txn = self.db.begin_write()?;
        {
            let mut index = txn.open_ivfpq_index(&definition)?;
            for id in ids {
                assert!(index.remove(*id)?);
            }
        }
        txn.commit()?;
        for id in ids {
            self.ids.remove(id);
        }
        Ok(())
    }

    fn check(&self) {
        check(&self.db.begin_read().unwrap(), &self.case, &self.ids);
    }

    /// A copy on which something else can be tried
    fn copy(&self) -> Database {
        let image = self.disk.after_power_cut(Loss::Nothing);
        self.case.open(&Disk::new(image))
    }

    /// The ids in a random order
    fn shuffled(&self) -> Vec<u64> {
        let mut ids: Vec<_> = self.ids.iter().copied().collect();
        ids.sort_by_key(|id| id.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32));
        ids
    }

    /// When it is empty, everything fits again.
    fn check_empty(mut self) {
        assert!(self.ids.is_empty());
        self.check();
        self.insert(5000..5040).unwrap();
        for id in 6000..6010 {
            self.insert(id..id + 1).unwrap();
        }
        self.check();
        assert!(self.db.check_integrity().unwrap());
        let image = self.disk.after_power_cut(Loss::Nothing);
        drop(self.db);
        self.db = self.case.open(&Disk::new(image));
        self.check();
    }
}

fn check(txn: &ReadTransaction, case: &Case, ids: &BTreeSet<u64>) {
    let index = txn.open_ivfpq_index(&case.definition()).unwrap();
    assert_eq!(index.config().num_vectors, ids.len() as u64, "{case:?}");
    for rerank in [false, true] {
        let mut params = SearchParams::top_k(1 << 20);
        params.nprobe = u32::MAX;
        params.candidates = 1 << 20;
        params.rerank = rerank;
        let found = index.search(txn, &vector(3), &params).unwrap();
        let mut found: Vec<_> = found.iter().map(|x| x.key).collect();
        found.sort_unstable();
        // Not more than so many can be re-ranked
        if !rerank || !case.raw || ids.len() <= 1000 {
            assert!(found.iter().eq(ids), "{case:?}");
        }
    }
}

fn delete_filler(db: &Database) {
    let before = db
        .begin_read()
        .unwrap()
        .open_table(FILLER)
        .unwrap()
        .len()
        .unwrap();
    let txn = db.begin_write().unwrap();
    assert!(
        txn.open_table(FILLER)
            .unwrap()
            .pop_first()
            .unwrap()
            .is_some()
    );
    txn.commit().unwrap();
    let after = db
        .begin_read()
        .unwrap()
        .open_table(FILLER)
        .unwrap()
        .len()
        .unwrap();
    assert_eq!(after, before - 1);
}

/// Deletes a row that is so small that this frees almost nothing.
fn delete_small_filler(db: &Database) {
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(FILLER).unwrap();
        let key = {
            let (key, value) = table.last().unwrap().unwrap();
            (value.value().len() == 10).then(|| key.value())
        };
        if let Some(key) = key {
            assert!(table.remove(key).unwrap().is_some());
        }
    }
    txn.commit().unwrap();
}

fn cases() -> Vec<Case> {
    let mut cases = vec![];
    for raw in [false, true] {
        for (pages, clusters, codes, trained, vectors) in [
            // Clusters that fit into the reserve
            (256, 4, 8, true, Some(600)),
            // Clusters that do not
            (128, 1, 16, true, Some(if raw { 500 } else { 1200 })),
            // The index takes almost everything
            (128, 4, 16, true, None),
            (128, 4, 8, false, Some(400)),
        ] {
            cases.push(Case {
                pages,
                clusters,
                codes,
                raw,
                trained,
                vectors,
            });
        }
    }
    cases
}

/// Clusters that are much larger than what is kept for deleting
const LARGE_CLUSTERS: Case = Case {
    pages: 256,
    clusters: 2,
    codes: 8,
    raw: false,
    trained: true,
    vectors: Some(13_000),
};

fn remove_all(case: Case, batch: usize) {
    let mut full = case.fill(false);
    let ids = full.shuffled();
    let checks = ids.len().div_ceil(batch * 8);
    for (i, ids) in ids.chunks(batch).enumerate() {
        if let Err(error) = full.remove(ids) {
            panic!("{case:?}: {error}, {} left", full.ids.len());
        }
        if i % checks == 0 {
            full.check();
            // Other data can still be deleted
            delete_filler(&full.copy());
            delete_small_filler(&full.db);
        }
    }
    full.check_empty();
}

/// There is little space for each cluster, even if only a few vectors leave it.
fn many_clusters() -> Vec<Case> {
    let case = |clusters, raw| Case {
        pages: 128,
        clusters,
        codes: 8,
        raw,
        trained: true,
        vectors: None,
    };
    vec![case(40, false), case(64, false), case(40, true)]
}

/// How many vectors a transaction can remove. Each can be on another page of a table,
/// and there must be space for a copy of all these pages.
fn batch(case: &Case) -> usize {
    case.pages as usize / 64
}

#[test]
fn remove_one_by_one() {
    for case in cases() {
        remove_all(case, 1);
    }
}

#[test]
fn remove_in_batches() {
    for case in cases() {
        remove_all(case, batch(&case));
    }
}

#[test]
fn remove_from_large_clusters() {
    remove_all(LARGE_CLUSTERS, batch(&LARGE_CLUSTERS));
}

#[test]
fn remove_one_by_one_from_many_clusters() {
    remove_all(many_clusters()[0], 1);
}

#[test]
fn remove_in_batches_from_many_clusters() {
    for case in many_clusters() {
        remove_all(case, batch(&case));
    }
}

/// A transaction that needs more pages than are kept fails, but not the next ones.
#[test]
fn too_many_in_one_transaction() {
    let case = LARGE_CLUSTERS;
    let mut full = case.fill(false);
    let ids = full.shuffled();
    let error = full.remove(&ids[..300]).unwrap_err();
    assert!(
        matches!(error, Error::OutOfSpace | Error::TransactionPoisoned),
        "{error}"
    );
    full.check();
    for ids in ids[..300].chunks(batch(&case)) {
        full.remove(ids).unwrap();
    }
    full.check();
    assert!(full.db.check_integrity().unwrap());
}

/// What is left of a large cluster is the same as after removing with enough space.
#[test]
fn insert_after_removing_from_large_clusters() {
    let case = Case {
        vectors: Some(5000),
        ..LARGE_CLUSTERS
    };
    let mut full = case.fill(false);
    let definition = case.definition();
    let other = Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    let on_other = |f: &dyn Fn(&mut IvfPqIndex<'_, WriteTransaction>)| {
        let txn = other.begin_write().unwrap();
        f(&mut txn.open_ivfpq_index(&definition).unwrap());
        txn.commit().unwrap();
    };
    let sample = || (0..300).map(|id| (id, vector(id)));
    on_other(&|index| index.train(sample(), 3).unwrap());
    let all = full.ids.clone();
    on_other(&|index| {
        let vectors = all.iter().map(|id| (*id, vector(*id)));
        index.insert_batch(vectors).unwrap();
    });
    let same = |db: &Database| {
        let [a, b] = [db, &other].map(|db| {
            let txn = db.begin_read().unwrap();
            let index = txn.open_ivfpq_index(&definition).unwrap();
            let mut params = SearchParams::top_k(100_000);
            params.nprobe = u32::MAX;
            let found = index.search(&txn, &vector(77_777), &params).unwrap();
            let found = found.iter().map(|x| (x.key, x.distance.to_bits()));
            (index.config().num_vectors, found.collect::<Vec<_>>())
        });
        assert!(a == b, "{} instead of {}", a.0, b.0);
    };

    let ids = full.shuffled();
    let (removed, left) = ids.split_at(1200);
    for ids in removed.chunks(batch(&case)) {
        full.remove(ids).unwrap();
    }
    let remove = |ids: &[u64]| {
        on_other(&|index| {
            for id in ids {
                assert!(index.remove(*id).unwrap());
            }
        });
    };
    remove(removed);
    same(&full.db);

    let txn = full.db.begin_write().unwrap();
    assert!(txn.delete_table(FILLER).unwrap());
    txn.commit().unwrap();
    // Some come back with other vectors, first a few and then many, so that they are
    // merged. Some of these leave again.
    for (i, ids) in removed[..700].chunks(50).enumerate() {
        let change = |index: &mut IvfPqIndex<'_, WriteTransaction>| {
            let vectors = ids.iter().map(|id| (*id, vector(id + 1_000_000)));
            index.insert_batch(vectors).unwrap();
            assert!(index.remove(ids[1]).unwrap());
        };
        let txn = full.db.begin_write().unwrap();
        change(&mut txn.open_ivfpq_index(&definition).unwrap());
        txn.commit().unwrap();
        on_other(&change);
        if i % 3 == 0 {
            same(&full.db);
        }
        full.ids.extend(ids);
        full.ids.remove(&ids[1]);
    }
    for ids in left[..100].chunks(batch(&case)) {
        full.remove(ids).unwrap();
    }
    remove(&left[..100]);
    same(&full.db);
    full.check();
    assert!(full.db.check_integrity().unwrap());
}

/// Only removing may use the pages that are kept for it.
#[test]
fn inserting_still_fails() {
    for case in cases() {
        let mut full = case.fill(false);
        let definition = case.definition();
        let ids = full.shuffled();
        for (i, id) in ids[..10].iter().enumerate() {
            let txn = full.db.begin_write().unwrap();
            let other = ids[30];
            {
                let mut index = txn.open_ivfpq_index(&definition).unwrap();
                assert!(index.remove(*id).unwrap());
                if i == 0 {
                    // Neither with the same handle, nor in another table
                    let result = match case.trained {
                        true => index.insert_batch([(other, vector(9999))].into_iter()),
                        false => index.insert(9999, &vector(9999)).map(|()| 1),
                    };
                    assert!(
                        matches!(result, Err(StorageError::OutOfSpace)),
                        "{result:?}"
                    );
                    let result = index.insert_metadata(other, &MetadataMap::new());
                    assert!(
                        matches!(result, Err(StorageError::OutOfSpace)),
                        "{result:?}"
                    );
                    let mut table = txn.open_table(FILLER).unwrap();
                    let result = table.insert(0, [2u8; 10].as_slice());
                    assert!(matches!(result, Err(StorageError::OutOfSpace)));
                }
            }
            drop(txn);
            if i == 0 {
                // Nor after an operation has failed
                let txn = full.db.begin_write().unwrap();
                let mut index = txn.open_ivfpq_index(&definition).unwrap();
                let result = index.insert_batch((9000..9400).map(|id| (id, vector(id))));
                assert!(
                    matches!(result, Err(StorageError::OutOfSpace)),
                    "{result:?}"
                );
            }
            full.remove(&[*id]).unwrap();
        }
    }
}

/// A reader needs the pages that are freed, so removing can fail, but not for ever.
#[test]
fn remove_with_reader() {
    let mut failed = 0;
    for case in cases() {
        let mut full = case.fill(false);
        let before = full.ids.clone();
        let reader = full.db.begin_read().unwrap();
        let mut ids = full.shuffled();
        while let Some(id) = ids.pop() {
            if let Err(error) = full.remove(&[id]) {
                assert!(
                    matches!(error, Error::OutOfSpace | Error::TransactionPoisoned),
                    "{error}"
                );
                ids.push(id);
                failed += 1;
                break;
            }
        }
        full.check();
        check(&reader, &case, &before);
        drop(reader);
        for ids in ids.chunks(batch(&case)) {
            if let Err(error) = full.remove(ids) {
                panic!("{case:?}: {error}, {} left", full.ids.len());
            }
        }
        full.check_empty();
    }
    assert!(failed > 0);
}

/// The same with a savepoint, which can always be deleted.
#[test]
fn remove_with_savepoint() {
    let mut failed = 0;
    for case in cases() {
        let mut full = case.fill(true);
        let mut ids = full.shuffled();
        let mut removed = 0;
        while let Some(id) = ids.pop() {
            if let Err(error) = full.remove(&[id]) {
                assert!(
                    matches!(error, Error::OutOfSpace | Error::TransactionPoisoned),
                    "{error}"
                );
                ids.push(id);
                failed += 1;
                break;
            }
            removed += 1;
            if removed % 20 == 1 {
                delete_savepoint(&full.copy());
            }
        }
        full.check();
        delete_savepoint(&full.db);
        for ids in ids.chunks(batch(&case)) {
            if let Err(error) = full.remove(ids) {
                panic!("{case:?}: {error}, {} left", full.ids.len());
            }
        }
        full.check_empty();
    }
    assert!(failed > 0);
}

fn delete_savepoint(db: &Database) {
    let txn = db.begin_write().unwrap();
    let id = txn.list_persistent_savepoints().unwrap().next().unwrap();
    assert!(txn.delete_persistent_savepoint(id).unwrap());
    txn.commit().unwrap();
}

/// The content after a power cut is that of a commit.
#[test]
fn power_cut_while_removing() {
    let case = Case {
        pages: 256,
        clusters: 4,
        codes: 8,
        raw: true,
        trained: true,
        vectors: Some(400),
    };
    let mut full = case.fill(false);
    let image = full.disk.after_power_cut(Loss::Nothing);
    full.disk = Disk::new(image);
    full.db = case.open(&full.disk);
    let mut commits = vec![(full.ids.clone(), 0, full.disk.operations())];
    for id in full.shuffled().into_iter().take(25) {
        let begin = full.disk.operations();
        full.remove(&[id]).unwrap();
        commits.push((full.ids.clone(), begin, full.disk.operations()));
    }
    let mut cuts = full.disk.power_cuts();
    for cut in commits[0].2..=full.disk.operations() {
        cuts.advance_to(cut);
        for loss in [Loss::Everything, Loss::Random(cut as u64)] {
            let db = case.open(&Disk::new(cuts.image(loss)));
            let txn = db.begin_read().unwrap();
            let index = txn.open_ivfpq_index(&case.definition()).unwrap();
            let count = index.config().num_vectors;
            let oldest = commits.iter().rposition(|x| x.2 <= cut).unwrap();
            let commit = commits[oldest..]
                .iter()
                .find(|x| x.1 <= cut && x.0.len() as u64 == count)
                .unwrap_or_else(|| panic!("cut after {cut}: {count} vectors"));
            check(&txn, &case, &commit.0);
        }
    }
}
