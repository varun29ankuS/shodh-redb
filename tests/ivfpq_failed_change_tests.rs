//! Changes of a vector index that fail half way, because storage of fixed capacity
//! is full or because the caller's iterator panics. Whatever the application does
//! then, the tables of the index must not disagree after a commit.

// Not all of it is needed here
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BackendError, Builder, CommitError, Database, DistanceMetric, IvfPqIndexDefinition,
    ReadableDatabase, ReadableTableMetadata, SearchParams, StorageBackend, StorageError,
    TableDefinition, TableHandle, WriteTransaction,
};
#[cfg(not(target_os = "wasi"))]
use std::panic::{AssertUnwindSafe, catch_unwind};

const CAPACITY: u64 = 2 * 1024 * 1024;
const FILLER: TableDefinition<u64, &[u8]> = TableDefinition::new("filler");
const DIM: usize = 16;
const PLAIN: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("vectors", DIM as u32, 3, 8, DistanceMetric::EuclideanSq);
const RAW: IvfPqIndexDefinition = PLAIN.with_raw_vectors();

#[derive(Debug)]
struct Limited {
    disk: Disk,
}

impl StorageBackend for Limited {
    fn len(&self) -> Result<u64, BackendError> {
        self.disk.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.disk.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.disk.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.disk.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.disk.write(offset, data)
    }

    fn capacity(&self) -> Option<u64> {
        Some(CAPACITY)
    }
}

fn open(disk: &Disk) -> Database {
    let mut builder = Builder::new();
    builder.set_cache_size(1024 * 1024);
    builder.set_region_size(512 * 1024);
    let disk = disk.clone();
    builder.create_with_backend(Limited { disk }).unwrap()
}

fn vector(seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..DIM)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn vectors(ids: std::ops::Range<u64>) -> impl Iterator<Item = (u64, Vec<f32>)> {
    ids.map(|id| (id, vector(id)))
}

/// The number of vectors according to the settings, and all that a few searches
/// find, by their codes and by the vectors themselves
type Content = (u64, Vec<Vec<(u64, u32)>>);

fn content(db: &Database, definition: &IvfPqIndexDefinition) -> Content {
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(definition).unwrap();
    let mut found = vec![];
    for rerank in [false, true] {
        for query in 1000..1003 {
            let mut params = SearchParams::top_k(10_000);
            params.nprobe = u32::MAX;
            params.candidates = 10_000;
            params.rerank = rerank;
            let results = index.search(&txn, &vector(query), &params).unwrap();
            found.push(
                results
                    .iter()
                    .map(|x| (x.key, x.distance.to_bits()))
                    .collect(),
            );
        }
    }
    (index.config().num_vectors, found)
}

/// Removes everything that is known to the index, which needs the assignments.
fn remove_all(db: &Database, definition: &IvfPqIndexDefinition, context: &str) {
    let (count, _) = content(db, definition);
    // Removing a vector from the index needs some space
    let txn = db.begin_write().unwrap();
    txn.delete_table(FILLER).unwrap();
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_ivfpq_index(definition).unwrap();
    let removed = (0..1000).filter(|id| index.remove(*id).unwrap()).count();
    drop(index);
    txn.commit().unwrap();
    assert_eq!(removed as u64, count, "{context}");
    let (count, found) = content(db, definition);
    assert_eq!(count, 0, "{context}");
    assert!(found.iter().all(Vec::is_empty), "{context}");
}

/// Whether there are changes that are not in the clusters
fn has_unmerged(db: &Database) -> bool {
    let txn = db.begin_read().unwrap();
    let tables: Vec<_> = txn.list_tables().unwrap().collect();
    tables
        .into_iter()
        .find(|table| table.name() == "__ivfpq:vectors:recent")
        .is_some_and(|table| !txn.open_untyped_table(table).unwrap().is_empty().unwrap())
}

type Change = fn(&WriteTransaction, &IvfPqIndexDefinition) -> Result<(), StorageError>;

/// Occupies pages. Returns how many, which can be fewer if the storage is full.
fn fill(db: &Database, pages: u64) -> u64 {
    let mut filled = 0;
    // A commit releases pages, so there may be space again
    loop {
        let before = filled;
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(FILLER).unwrap();
            while filled < pages {
                match table.insert(filled, [0u8; 4000].as_slice()) {
                    Ok(_) => filled += 1,
                    Err(StorageError::OutOfSpace) => break,
                    Err(error) => panic!("{error}"),
                }
            }
        }
        txn.commit().unwrap();
        if filled == before {
            return filled;
        }
    }
}

/// Makes the change with every amount of free space from too little to enough, and
/// commits even if it has failed. Returns how often the commit was refused because
/// of that.
fn fails_anywhere(
    definition: &IvfPqIndexDefinition,
    trained: bool,
    single: bool,
    change: Change,
) -> usize {
    let disk = Disk::new(vec![]);
    let db = open(&disk);
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_ivfpq_index(definition).unwrap();
        if trained {
            index.train(vectors(0..100), 5).unwrap();
        }
        index.insert_batch(vectors(0..600)).unwrap();
    }
    txn.commit().unwrap();
    let before = content(&db, definition);
    drop(db);
    let image = disk.after_power_cut(Loss::Nothing);

    let db = open(&Disk::new(image.clone()));
    let txn = db.begin_write().unwrap();
    change(&txn, definition).unwrap();
    txn.commit().unwrap();
    let after = content(&db, definition);
    // One vector is not written into its cluster at once, but many are
    assert_eq!(has_unmerged(&db), trained && single);
    drop(db);
    let mut pages = fill(&open(&Disk::new(image.clone())), u64::MAX);

    let mut poisoned = 0;
    let mut succeeded = 0;
    while succeeded < 5 {
        let context = format!("{pages} pages occupied");
        let db = open(&Disk::new(image.clone()));
        assert_eq!(fill(&db, pages), pages);
        let txn = db.begin_write().unwrap();
        let result = change(&txn, definition);
        let expected = match (&result, txn.commit()) {
            (Ok(()), Ok(())) => {
                succeeded += 1;
                &after
            }
            // It fails without an error if only the settings could not be written
            (Err(StorageError::OutOfSpace) | Ok(()), Err(CommitError::TransactionPoisoned)) => {
                poisoned += 1;
                &before
            }
            (Err(StorageError::OutOfSpace), Ok(()))
            | (_, Err(CommitError::Storage(StorageError::OutOfSpace))) => &before,
            (result, commit) => panic!("{context}: {result:?}, {commit:?}"),
        };
        assert!(
            content(&db, definition) == *expected,
            "{context}: {result:?}"
        );
        pages = pages.checked_sub(1).expect("never fits");
        if succeeded == 5 {
            remove_all(&db, definition, &context);
        }
    }
    poisoned
}

#[test]
fn insert_fails() {
    for definition in [PLAIN, RAW] {
        for trained in [false, true] {
            // New, and replaced
            let poisoned = fails_anywhere(&definition, trained, true, |txn, definition| {
                txn.open_ivfpq_index(definition)
                    .unwrap()
                    .insert(700, &vector(700))
            });
            assert!(poisoned > 0);
            let poisoned = fails_anywhere(&definition, trained, true, |txn, definition| {
                txn.open_ivfpq_index(definition)
                    .unwrap()
                    .insert(3, &vector(500))
            });
            // Before training, this is a single change of one table
            assert_eq!(poisoned > 0, trained);
        }
    }
}

#[test]
fn insert_batch_fails() {
    for definition in [PLAIN, RAW] {
        for trained in [false, true] {
            let poisoned = fails_anywhere(&definition, trained, false, |txn, definition| {
                txn.open_ivfpq_index(definition)
                    .unwrap()
                    .insert_batch((550..650).map(|id| (id, vector(id + 500))))
                    .map(|_| ())
            });
            assert!(poisoned > 0);
        }
    }
}

#[test]
fn train_fails() {
    for definition in [PLAIN, RAW] {
        for trained in [false, true] {
            let poisoned = fails_anywhere(&definition, trained, false, |txn, definition| {
                txn.open_ivfpq_index(definition)
                    .unwrap()
                    .train(vectors(400..500), 5)
            });
            assert!(poisoned > 0);
        }
    }
}

#[test]
fn remove_fails() {
    for definition in [PLAIN, RAW] {
        for trained in [false, true] {
            fails_anywhere(&definition, trained, true, |txn, definition| {
                txn.open_ivfpq_index(definition)
                    .unwrap()
                    .remove(3)
                    .map(|_| ())
            });
        }
    }
}

/// The iterator is read before anything changes, so what was done before it can
/// still be committed.
// Panics cannot be caught on WASI
#[cfg(not(target_os = "wasi"))]
#[test]
fn iterator_panics() {
    for definition in [PLAIN, RAW] {
        for trained in [false, true] {
            for train in [false, true] {
                let disk = Disk::new(vec![]);
                let db = open(&disk);
                let txn = db.begin_write().unwrap();
                {
                    let mut index = txn.open_ivfpq_index(&definition).unwrap();
                    if trained {
                        index.train(vectors(0..100), 5).unwrap();
                    }
                    index.insert_batch(vectors(0..50)).unwrap();
                }
                txn.commit().unwrap();

                let txn = db.begin_write().unwrap();
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let mut index = txn.open_ivfpq_index(&definition).unwrap();
                    index.insert(60, &vector(60)).unwrap();
                    let panics = (20..70).map(|id| {
                        assert!(id < 65, "expected panic");
                        (id, vector(id + 500))
                    });
                    if train {
                        index.train(panics, 5).unwrap();
                    } else {
                        index.insert_batch(panics).unwrap();
                    }
                }));
                result.unwrap_err();
                txn.commit().unwrap();

                let expected = open(&Disk::new(vec![]));
                let txn = expected.begin_write().unwrap();
                {
                    let mut index = txn.open_ivfpq_index(&definition).unwrap();
                    if trained {
                        index.train(vectors(0..100), 5).unwrap();
                    }
                    index.insert_batch(vectors(0..50)).unwrap();
                    index.insert(60, &vector(60)).unwrap();
                }
                txn.commit().unwrap();
                assert!(content(&db, &definition) == content(&expected, &definition));
                remove_all(&db, &definition, "after a panic");
            }
        }
    }
}
