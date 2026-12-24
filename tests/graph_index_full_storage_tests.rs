//! Removing vectors from a graph index when the storage is full.

// Not all of it is needed here
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BackendError, Builder, Database, DistanceMetric, Error, GraphIndexDefinition,
    GraphSearchParams, MetadataFilter, MetadataMap, MetadataValue, ReadTransaction,
    ReadableDatabase, ReadableTable, ReadableTableMetadata, StorageBackend, StorageError,
    TableDefinition,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, OnceLock};

const FILLER: TableDefinition<u64, &[u8]> = TableDefinition::new("filler");
const PAGE: u64 = 4096;
/// Pages that the last commits have freed can only be used after one that failed.
const ATTEMPTS: u32 = 3;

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

fn vector(id: u64, dim: usize) -> Vec<f32> {
    let mut state = id.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    // Different lengths, for the dot product
    let length = 1.0 + (id % 7) as f32;
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * length
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Case {
    pages: u64,
    dim: usize,
    metric: DistanceMetric,
    /// Few links for each vector, so that all of them are often needed
    narrow: bool,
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
    fn definition(&self) -> GraphIndexDefinition {
        let definition = GraphIndexDefinition::new("vectors", self.dim as u32, self.metric);
        if self.narrow {
            definition.with_links(2).with_max_degree(4)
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

    /// Returns a storage on which not even one small entry fits.
    fn fill(self, savepoint: bool) -> Full {
        /// The bytes, and the ids of the vectors
        type Filled = Arc<OnceLock<(Vec<u8>, BTreeSet<u64>)>>;
        // Filling takes longer than most tests, so they share the result.
        static FILLED: Mutex<BTreeMap<String, Filled>> = Mutex::new(BTreeMap::new());
        let filled = (FILLED.lock().unwrap())
            .entry(format!("{self:?} {savepoint}"))
            .or_default()
            .clone();
        let (image, ids) = filled.get_or_init(|| {
            let full = self.fill_new(savepoint);
            (full.disk.after_power_cut(Loss::Nothing), full.ids)
        });
        let disk = Disk::new(image.clone());
        let mut full = Full {
            case: self,
            db: self.open(&disk),
            disk,
            ids: ids.clone(),
        };
        // Opening it can free some pages
        full.insert_filler(1 << 32, 10);
        full
    }

    fn fill_new(self, savepoint: bool) -> Full {
        let disk = Disk::new(vec![]);
        let db = self.open(&disk);
        let mut full = Full {
            case: self,
            disk,
            db,
            ids: BTreeSet::new(),
        };
        let txn = full.db.begin_write().unwrap();
        txn.open_graph_index(&self.definition()).unwrap();
        // Not all of the storage is filled by the index
        for key in 0..10 {
            let mut table = txn.open_table(FILLER).unwrap();
            table.insert(key, [1u8; 500].as_slice()).unwrap();
        }
        txn.commit().unwrap();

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
            key = full.insert_filler(key, len);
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
    /// Inserts entries of this length until none fits. Returns the next key.
    fn insert_filler(&mut self, mut key: u64, len: usize) -> u64 {
        let mut failed = 0;
        while failed < ATTEMPTS {
            let txn = self.db.begin_write().unwrap();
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
        key
    }

    fn insert(&mut self, ids: std::ops::Range<u64>) -> Result<(), ()> {
        let definition = self.case.definition();
        let txn = self.db.begin_write().unwrap();
        let result = (|| {
            let mut index = txn.open_graph_index(&definition)?;
            index.insert_batch(ids.clone().map(|id| (id, vector(id, self.case.dim))))?;
            for id in ids.clone().filter(|id| id % 3 == 0) {
                let mut metadata = MetadataMap::new();
                metadata.insert("group", MetadataValue::U64(id % 2));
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
            let mut index = txn.open_graph_index(&definition)?;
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
        self.insert(5000..5010).unwrap();
        for id in 6000..6005 {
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
    let index = txn.open_graph_index(&case.definition()).unwrap();
    index
        .verify(txn)
        .unwrap_or_else(|error| panic!("{case:?}: {error}, {} left", ids.len()));
    check_content(txn, case, ids);
}

fn check_content(txn: &ReadTransaction, case: &Case, ids: &BTreeSet<u64>) {
    let index = txn.open_graph_index(&case.definition()).unwrap();
    assert_eq!(index.config().num_vectors, ids.len() as u64, "{case:?}");
    for id in ids {
        assert!(index.get(txn, *id).unwrap() == Some(vector(*id, case.dim)));
    }
    let group = MetadataFilter::Eq("group".into(), MetadataValue::U64(0));
    // Another one each time
    let query = vector(1_000_000 + ids.len() as u64, case.dim);
    for (k, ef) in [(1, 1), (5, 8), (1000, 1)] {
        let params = GraphSearchParams::top_k(k).with_ef(ef);
        let even = |id: u64| id % 2 == 0;
        let filtered = params.clone().with_filter(group.clone());
        for (found, matching) in [
            (index.search(txn, &query, &params), ids.len()),
            (
                index.search_where(txn, &query, &params, even),
                ids.iter().filter(|id| even(**id)).count(),
            ),
            (
                index.search(txn, &query, &filtered),
                ids.iter().filter(|id| *id % 6 == 0).count(),
            ),
        ] {
            let found: BTreeSet<_> = found.unwrap().iter().map(|x| x.key).collect();
            assert_eq!(found.len(), matching.min(k), "{case:?}");
            assert!(found.is_subset(ids));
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
    let case = |pages, dim, metric, narrow, vectors| Case {
        pages,
        dim,
        metric,
        narrow,
        vectors,
    };
    let (euclidean, dot) = (DistanceMetric::EuclideanSq, DistanceMetric::DotProduct);
    vec![
        // Several vectors on a page
        case(128, 16, euclidean, false, None),
        case(256, 16, dot, false, Some(120)),
        case(256, 16, euclidean, true, Some(300)),
        case(128, 16, dot, true, Some(150)),
        // One on each, and two pages for each
        case(128, 384, euclidean, false, None),
        case(256, 384, dot, false, None),
        case(256, 768, euclidean, false, None),
    ]
}

fn remove_all(case: Case, batch: usize) {
    let mut full = case.fill(false);
    let ids = full.shuffled();
    println!("{case:?}: {} vectors", ids.len());
    let checks = ids.len().div_ceil(batch * 10);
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

/// How many vectors a transaction can remove. Each changes several pages, and there must
/// be space for a copy of all of them.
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

/// Checks a small index after each removal. The nodes on its upper levels are few, so
/// that levels become empty while some of their nodes stay on lower ones.
#[test]
fn every_step() {
    for i in 0..12 {
        let case = Case {
            narrow: i % 2 == 1,
            vectors: Some(12 + 4 * i),
            ..cases()[i as usize / 2 % 2]
        };
        let mut full = case.fill(false);
        for id in full.shuffled() {
            full.remove(&[id]).unwrap();
            full.check();
        }
        // The index had little of the space
        let txn = full.db.begin_write().unwrap();
        assert!(txn.delete_table(FILLER).unwrap());
        txn.commit().unwrap();
        // Its pages can be used after further commits
        for _ in 0..ATTEMPTS {
            full.db.begin_write().unwrap().commit().unwrap();
        }
        full.check_empty();
    }
}

/// The space of removed vectors can be used again before all of them are removed.
#[test]
fn removing_frees_space() {
    for case in cases() {
        let mut full = case.fill(false);
        let count = full.ids.len();
        for id in full.shuffled().into_iter().take(count / 2) {
            full.remove(&[id]).unwrap();
        }
        let insert = |key| (0..ATTEMPTS).any(|_| insert_row(&full.db, key));
        let rows = (1_000_000..).take_while(|key| insert(*key)).count();
        println!("{case:?}: {count} vectors, {rows} rows after removing a half");
        // What a vector takes at least, without any links
        let freed = count / 2 * (case.dim * 4 + 100);
        assert!(rows * 4096 * 3 > freed, "{case:?}: {rows} rows");
        full.check();
    }
}

fn insert_row(db: &Database, key: u64) -> bool {
    let txn = db.begin_write().unwrap();
    let result = (txn.open_table(FILLER).unwrap())
        .insert(key, [1u8; 3000].as_slice())
        .map(|_| ());
    match result {
        Ok(()) => txn.commit().is_ok(),
        Err(_) => false,
    }
}

/// Free pages that are not next to each other cannot take a record of several pages.
#[test]
fn free_pages_apart() {
    for (pages, dim, metric) in [
        (512, 768, DistanceMetric::EuclideanSq),
        (512, 1024, DistanceMetric::DotProduct),
        (1024, 3072, DistanceMetric::EuclideanSq),
        (2048, 6144, DistanceMetric::EuclideanSq),
    ] {
        let case = Case {
            pages,
            dim,
            metric,
            narrow: false,
            vectors: Some(25),
        };
        let mut full = case.fill(false);
        // Entries on a page each
        let first = 1 << 40;
        let txn = full.db.begin_write().unwrap();
        (txn.open_table(FILLER).unwrap())
            .retain(|key, _| key < 10)
            .unwrap();
        txn.commit().unwrap();
        full.insert_filler(first, 3000);
        let keys: Vec<u64> = {
            let txn = full.db.begin_read().unwrap();
            let table = txn.open_table(FILLER).unwrap();
            let rows = table.range(first..).unwrap();
            rows.map(|row| row.unwrap().0.value()).collect()
        };
        assert!(keys.len() > 50, "{}", keys.len());
        for keys in keys.chunks(4) {
            let txn = full.db.begin_write().unwrap();
            {
                let mut table = txn.open_table(FILLER).unwrap();
                for key in keys.iter().step_by(2) {
                    table.remove(key).unwrap();
                }
            }
            txn.commit().unwrap();
        }
        for (i, id) in full.shuffled().into_iter().enumerate() {
            if let Err(error) = full.remove(&[id]) {
                panic!("{case:?}: {error}, {} left", full.ids.len());
            }
            if i % 6 == 0 {
                full.check();
            }
        }
    }
}

/// Once there is space again, what is left of removed vectors disappears.
#[test]
fn insert_after_removing() {
    for case in cases() {
        let mut full = case.fill(false);
        let ids = full.shuffled();
        for id in &ids[..ids.len() / 2] {
            full.remove(&[*id]).unwrap();
        }
        let txn = full.db.begin_write().unwrap();
        assert!(txn.delete_table(FILLER).unwrap());
        txn.commit().unwrap();
        for i in 0..20 {
            let inserted = (0..ATTEMPTS).any(|_| full.insert(10_000 + i..10_001 + i).is_ok());
            assert!(inserted, "{case:?}: {i} inserted, {} there", full.ids.len());
            if i % 6 == 0 {
                full.check();
            }
        }
        for (i, id) in full.shuffled().into_iter().take(20).enumerate() {
            full.remove(&[id]).unwrap();
            if i % 6 == 0 {
                full.check();
            }
        }
    }
}

/// A transaction that needs more pages than are kept fails, but not the next ones.
#[test]
fn too_many_in_one_transaction() {
    let mut failed = 0;
    for case in cases() {
        let mut full = case.fill(false);
        let ids = full.shuffled();
        let ids = &ids[..ids.len() / 2];
        if let Err(error) = full.remove(ids) {
            assert!(
                matches!(error, Error::OutOfSpace | Error::TransactionPoisoned),
                "{error}"
            );
            failed += 1;
            full.check();
            for ids in ids.chunks(batch(&case)) {
                full.remove(ids).unwrap();
            }
        }
        full.check();
        assert!(full.db.check_integrity().unwrap());
    }
    assert!(failed > 0);
}

/// Also with a savepoint that needs all the pages. Then it can fail until that is deleted.
#[test]
fn clear_and_delete() {
    let mut cases = cases();
    cases.truncate(6);
    for case in cases {
        for savepoint in [false, true] {
            let mut full = case.fill(savepoint);
            let definition = case.definition();
            let clear = |db: &Database| {
                let txn = db.begin_write().unwrap();
                txn.open_graph_index(&definition)?.clear()?;
                txn.commit()?;
                Ok::<(), Error>(())
            };
            let delete = |db: &Database| {
                let txn = db.begin_write().unwrap();
                assert!(txn.delete_graph_index("vectors")?);
                txn.commit()?;
                Ok::<(), Error>(())
            };
            let copy = full.copy();
            for (db, result) in [(&copy, delete(&copy)), (&full.db, clear(&full.db))] {
                if savepoint {
                    delete_savepoint(db);
                }
                if let Err(error) = result {
                    assert!(savepoint && is_out_of_space(&error), "{case:?}: {error}");
                    if std::ptr::eq(db, &copy) {
                        delete(db).unwrap();
                    } else {
                        clear(db).unwrap();
                    }
                }
            }
            let txn = copy.begin_read().unwrap();
            assert_eq!(txn.list_tables().unwrap().count(), 1);
            assert!(!txn.open_table(FILLER).unwrap().is_empty().unwrap());
            full.ids.clear();
            full.check_empty();
        }
    }
}

/// Only removing may use the pages that are kept for it.
#[test]
fn inserting_still_fails() {
    fn is_full<R: std::fmt::Debug>(result: Result<R, StorageError>) {
        assert!(
            matches!(result, Err(StorageError::OutOfSpace)),
            "{result:?}"
        );
    }
    for case in cases() {
        let full = case.fill(false);
        let definition = case.definition();
        let ids = full.shuffled();
        for what in 0..5 {
            // Neither with the same handle, nor in another table
            let txn = full.db.begin_write().unwrap();
            let mut index = txn.open_graph_index(&definition).unwrap();
            assert!(index.remove(ids[0]).unwrap());
            match what {
                0 => is_full(index.insert(9999, &vector(9999, case.dim))),
                1 => is_full(index.insert(ids[1], &vector(9999, case.dim))),
                2 => is_full(index.insert_batch([(9999, vector(9999, case.dim))])),
                3 => is_full(index.insert_metadata(ids[1], &MetadataMap::new())),
                _ => is_full(
                    (txn.open_table(FILLER).unwrap())
                        .insert(0, [2u8; 10].as_slice())
                        .map(|_| ()),
                ),
            }
        }
        full.check();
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
    // Few vectors, because the whole index is checked after each cut
    let case = Case {
        vectors: Some(40),
        ..cases()[1]
    };
    let mut full = case.fill(false);
    let image = full.disk.after_power_cut(Loss::Nothing);
    full.disk = Disk::new(image);
    full.db = case.open(&full.disk);
    let mut commits = vec![(full.ids.clone(), 0, full.disk.operations())];
    for id in full.shuffled().into_iter().take(12) {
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
            let index = txn.open_graph_index(&case.definition()).unwrap();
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
