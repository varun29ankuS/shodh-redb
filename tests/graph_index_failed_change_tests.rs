//! Changes of a graph index that fail half way, because storage of fixed capacity
//! is full or because the caller's iterator panics. Whatever the application does
//! then, the tables of the index must not disagree after a commit.

// Not all of it is needed here
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BackendError, Builder, CommitError, Database, DistanceMetric, GraphIndexDefinition,
    GraphSearchParams, MetadataFilter, MetadataMap, MetadataValue, ReadableDatabase,
    StorageBackend, StorageError, TableDefinition, TableError, WriteTransaction,
};
#[cfg(not(target_os = "wasi"))]
use std::panic::{AssertUnwindSafe, catch_unwind};

const CAPACITY: u64 = 2 * 1024 * 1024;
const FILLER: TableDefinition<u64, &[u8]> = TableDefinition::new("filler");
const DIM: usize = 16;
const INDEX: GraphIndexDefinition =
    GraphIndexDefinition::new("vectors", DIM as u32, DistanceMetric::EuclideanSq)
        .with_links(4)
        .with_max_degree(8)
        .with_ef_construction(16);

/// Does not exist at first
const OTHER: GraphIndexDefinition =
    GraphIndexDefinition::new("other", DIM as u32, DistanceMetric::Cosine);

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

fn label(value: u64) -> MetadataMap {
    let mut metadata = MetadataMap::new();
    metadata.insert("label", MetadataValue::U64(value));
    metadata
}

/// The vectors, and the ids with each label. `None` without an index.
type Content = Option<(Vec<(u64, Vec<f32>)>, Vec<Vec<u64>>)>;

fn content(db: &Database, context: &str) -> [Content; 2] {
    [&INDEX, &OTHER].map(|definition| content_of(db, definition, context))
}

/// Also checks that the index is complete.
fn content_of(db: &Database, definition: &GraphIndexDefinition, context: &str) -> Content {
    let txn = db.begin_read().unwrap();
    let index = match txn.open_graph_index(definition) {
        Ok(index) => index,
        Err(TableError::TableDoesNotExist(_)) => return None,
        Err(error) => panic!("{context}: {error}"),
    };
    if let Err(error) = index.verify(&txn) {
        panic!("{context}: {error}");
    }
    let vectors: Vec<_> = (0..1000)
        .filter_map(|id| Some((id, index.get(&txn, id).unwrap()?)))
        .collect();
    assert_eq!(index.config().num_vectors, vectors.len() as u64);
    let labels = (0..4)
        .map(|value| {
            let filter = MetadataFilter::Eq("label".into(), MetadataValue::U64(value));
            let params = GraphSearchParams::top_k(1000).with_filter(filter);
            let found = index.search(&txn, &[0.1; DIM], &params).unwrap();
            let mut ids: Vec<u64> = found.iter().map(|x| x.key).collect();
            ids.sort_unstable();
            ids
        })
        .collect();
    Some((vectors, labels))
}

type Change = fn(&WriteTransaction) -> Result<(), StorageError>;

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

fn create() -> (Database, Disk) {
    let disk = Disk::new(vec![]);
    let db = open(&disk);
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_graph_index(&INDEX).unwrap();
        index
            .insert_batch((0..150).map(|id| (id, vector(id))))
            .unwrap();
        for id in 0..100 {
            index.insert_metadata(id, &label(id % 2)).unwrap();
        }
    }
    txn.commit().unwrap();
    (db, disk)
}

/// Makes the change with every amount of free space from too little to enough, and
/// commits even if it has failed. Returns how often the commit was refused because
/// of that.
fn fails_anywhere(change: Change) -> usize {
    let (db, disk) = create();
    let before = content(&db, "before");
    drop(db);
    let image = disk.after_power_cut(Loss::Nothing);

    let db = open(&Disk::new(image.clone()));
    let txn = db.begin_write().unwrap();
    change(&txn).unwrap();
    txn.commit().unwrap();
    let after = content(&db, "after");
    assert!(before != after);
    drop(db);
    let mut pages = fill(&open(&Disk::new(image.clone())), u64::MAX);

    let mut poisoned = 0;
    let mut succeeded = 0;
    while succeeded < 5 {
        let context = format!("{pages} pages occupied");
        let db = open(&Disk::new(image.clone()));
        assert_eq!(fill(&db, pages), pages);
        let txn = db.begin_write().unwrap();
        let result = change(&txn);
        let expected = match (&result, txn.commit()) {
            (Ok(()), Ok(())) => {
                succeeded += 1;
                &after
            }
            (Err(StorageError::OutOfSpace), Err(CommitError::TransactionPoisoned)) => {
                poisoned += 1;
                &before
            }
            (Err(StorageError::OutOfSpace), Ok(()))
            | (_, Err(CommitError::Storage(StorageError::OutOfSpace))) => &before,
            (result, commit) => panic!("{context}: {result:?}, {commit:?}"),
        };
        assert!(content(&db, &context) == *expected, "{context}: {result:?}");
        pages = pages.checked_sub(1).expect("never fits");
    }
    poisoned
}

#[test]
fn create_fails() {
    let poisoned = fails_anywhere(|txn| match txn.open_graph_index(&OTHER) {
        Ok(mut index) => index.insert(1, &vector(1)),
        Err(TableError::Storage(error)) => Err(error),
        Err(error) => panic!("{error}"),
    });
    assert!(poisoned > 0);
}

#[test]
fn insert_fails() {
    // New, and replaced
    for change in [
        (|txn| {
            txn.open_graph_index(&INDEX)
                .unwrap()
                .insert(700, &vector(700))
        }) as Change,
        |txn| {
            txn.open_graph_index(&INDEX)
                .unwrap()
                .insert(3, &vector(500))
        },
    ] {
        assert!(fails_anywhere(change) > 0);
    }
}

#[test]
fn insert_batch_fails() {
    // Written at the end, and in between
    for change in [
        (|txn| {
            txn.open_graph_index(&INDEX)
                .unwrap()
                .insert_batch((130..180).map(|id| (id, vector(id + 500))))
                .map(|_| ())
        }) as Change,
        |txn| {
            let mut index = txn.open_graph_index(&INDEX).unwrap();
            index.set_batch_memory(10_000);
            index
                .insert_batch((130..180).map(|id| (id, vector(id + 500))))
                .map(|_| ())
        },
    ] {
        assert!(fails_anywhere(change) > 0);
    }
}

#[test]
fn remove_fails() {
    fails_anywhere(|txn| txn.open_graph_index(&INDEX).unwrap().remove(3).map(|_| ()));
    fails_anywhere(|txn| {
        let mut index = txn.open_graph_index(&INDEX).unwrap();
        index.set_batch_memory(10_000);
        index.remove_batch(20..90).map(|_| ())
    });
}

#[test]
fn metadata_fails() {
    fails_anywhere(|txn| {
        let mut index = txn.open_graph_index(&INDEX).unwrap();
        index.insert_metadata(120, &label(2))
    });
    fails_anywhere(|txn| txn.open_graph_index(&INDEX).unwrap().remove_metadata(5));
}

#[test]
fn clear_and_delete_fail() {
    fails_anywhere(|txn| txn.open_graph_index(&INDEX).unwrap().clear());
    fails_anywhere(|txn| match txn.delete_graph_index("vectors") {
        Ok(existed) => {
            assert!(existed);
            Ok(())
        }
        Err(TableError::Storage(error)) => Err(error),
        Err(error) => panic!("{error}"),
    });
}

/// The vectors are written while the iterator is read, so the transaction can no
/// longer be committed.
// Panics cannot be caught on WASI
#[cfg(not(target_os = "wasi"))]
#[test]
fn iterator_panics() {
    let (db, _) = create();
    let before = content(&db, "before");
    for remove in [false, true] {
        let txn = db.begin_write().unwrap();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut index = txn.open_graph_index(&INDEX).unwrap();
            let ids = (100..200).inspect(|id| assert!(*id < 140, "expected panic"));
            if remove {
                index.remove_batch(ids).unwrap();
            } else {
                index
                    .insert_batch(ids.map(|id| (id, vector(id + 500))))
                    .unwrap();
            }
        }));
        result.unwrap_err();
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));
        assert!(content(&db, "after a panic") == before);
    }
}

/// Mistakes of the caller leave a complete index, which can be committed.
#[test]
fn invalid_vectors_do_not_poison() {
    let (db, _) = create();
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_graph_index(&INDEX).unwrap();
        let invalid = [(500, vector(500)), (501, vec![f32::NAN; DIM])];
        assert!(index.insert_batch(invalid).is_err());
        assert!(index.insert(502, &[1.0]).is_err());
        assert!(index.insert_metadata(503, &label(1)).is_err());
    }
    txn.commit().unwrap();
    let (vectors, _) = content_of(&db, &INDEX, "after").unwrap();
    assert_eq!(vectors.len(), 151);
    assert_eq!(vectors.last().unwrap().1, vector(500));
}
