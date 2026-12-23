//! A commit that returns an error must leave the database either as it was or
//! refusing further writes. It must not let a later commit damage it.
#![cfg(not(target_os = "wasi"))]

use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{
    BackendError, Builder, CdcConfig, Database, Durability, MultimapTableDefinition,
    ReadableDatabase, ReadableTable, StorageBackend, TableDefinition,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("failed_commit");
const MIB: usize = 1024 * 1024;

fn put(db: &Database, rows: &[(u64, &[u8])]) -> Result<(), String> {
    let txn = db.begin_write().map_err(|e| e.to_string())?;
    {
        let mut table = txn.open_table(TABLE).map_err(|e| e.to_string())?;
        for (key, value) in rows {
            table.insert(key, *value).map_err(|e| e.to_string())?;
        }
    }
    txn.commit().map_err(|e| e.to_string())
}

fn assert_value(db: &Database, key: u64, expected: &[u8]) {
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    let stored = table.get(&key).unwrap().unwrap();
    assert!(stored.value() == expected, "key {key} is damaged");
}

/// The change record of an update holds the old and the new value, so it can be
/// too large when the values are not. That is found out during the commit.
#[test]
fn a_change_record_that_does_not_fit_aborts_cleanly() {
    let mut db = Builder::new()
        .set_region_size(16 * MIB as u64)
        .set_cdc(CdcConfig {
            enabled: true,
            retention_max_txns: 0,
        })
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    let first = vec![1u8; 9 * MIB];
    let second = vec![2u8; 9 * MIB];
    put(&db, &[(1, &first)]).unwrap();
    // Leaves freed pages behind for the next commit to process.
    for round in 0..20u8 {
        put(&db, &[(2, &[round; 3000]), (3, &[round; 3000])]).unwrap();
    }

    assert!(put(&db, &[(1, &second)]).is_err());
    assert_value(&db, 1, &first);

    // The transaction was aborted, so writing goes on, and reuses pages.
    for round in 0..50u8 {
        let rows: Vec<Vec<u8>> = (0..8).map(|i| vec![round ^ i; 3000]).collect();
        let rows: Vec<(u64, &[u8])> = (10u64..).zip(rows.iter().map(Vec::as_slice)).collect();
        put(&db, &rows).unwrap();
        for (key, value) in rows {
            assert_value(&db, key, value);
        }
    }
    assert_value(&db, 1, &first);
    assert_value(&db, 2, &[19; 3000]);
    assert!(db.check_integrity().unwrap());
}

/// The number of non-durable commits in a row is limited. The commit over the
/// limit used to return an error and take effect anyway.
#[test]
fn a_non_durable_commit_over_the_limit_has_no_effect() {
    let db = Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    let commit = |n: u64, durability: Durability| {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(durability).unwrap();
        txn.open_table(TABLE)
            .unwrap()
            .insert(&1, n.to_le_bytes().as_slice())
            .unwrap();
        txn.commit()
    };
    commit(0, Durability::Immediate).unwrap();
    let mut last = 0;
    let rejected = loop {
        if commit(last + 1, Durability::None).is_err() {
            break last + 1;
        }
        last += 1;
        assert!(last < 20_000, "the limit was never reached");
    };
    assert_value(&db, 1, &last.to_le_bytes());
    commit(rejected, Durability::Immediate).unwrap();
    commit(rejected + 1, Durability::None).unwrap();
    assert_value(&db, 1, &(rejected + 1).to_le_bytes());
}

#[derive(Debug)]
struct PanickingBackend {
    inner: Arc<InMemoryBackend>,
    armed: Arc<AtomicBool>,
}

impl StorageBackend for PanickingBackend {
    fn len(&self) -> Result<u64, BackendError> {
        self.inner.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        assert!(!self.armed.load(Ordering::SeqCst), "storage panicked");
        self.inner.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(offset, data)
    }
}

/// Nothing is known about a commit that did not finish, so nothing may be
/// written until the database has been reopened and repaired.
#[test]
fn a_commit_that_panics_blocks_writes_until_reopened() {
    let inner = Arc::new(InMemoryBackend::new());
    let armed = Arc::new(AtomicBool::new(false));
    let open = || {
        Builder::new()
            .create_with_backend(PanickingBackend {
                inner: inner.clone(),
                armed: armed.clone(),
            })
            .unwrap()
    };
    {
        let db = open();
        put(&db, &[(1, &[1; 3000])]).unwrap();
        put(&db, &[(1, &[2; 3000])]).unwrap();
        armed.store(true, Ordering::SeqCst);
        assert!(catch_unwind(AssertUnwindSafe(|| put(&db, &[(1, &[3; 3000])]))).is_err());
        armed.store(false, Ordering::SeqCst);
        assert!(put(&db, &[(1, &[4; 3000])]).is_err());
    }
    let mut db = open();
    assert!(db.check_integrity().unwrap());
    let survivor = {
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(TABLE).unwrap();
        table.get(&1).unwrap().unwrap().value()[0]
    };
    assert!(survivor == 2 || survivor == 3, "found {survivor}");
    put(&db, &[(1, &[5; 3000])]).unwrap();
    assert_value(&db, 1, &[5; 3000]);
}

/// Two threads may each use a table of the same transaction.
#[test]
fn tables_of_one_transaction_do_not_deadlock() {
    const MULTIMAP: MultimapTableDefinition<u64, &[u8]> = MultimapTableDefinition::new("multimap");
    const KEYS: u64 = 400;
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let db = Builder::new()
            .create_with_backend(InMemoryBackend::new())
            .unwrap();
        // Two leaves per key. Removing the large value leaves a committed leaf
        // that is small enough to be stored inline.
        let large = [0u8; 3500];
        let small = [1u8; 1000];
        for _ in 0..10 {
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
                for key in 0..KEYS {
                    table.insert(&key, small.as_slice()).unwrap();
                    table.insert(&key, large.as_slice()).unwrap();
                }
            }
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            {
                let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
                let mut table = txn.open_table(TABLE).unwrap();
                let removing = AtomicBool::new(true);
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        for key in 0..KEYS {
                            assert!(multimap.remove(&key, large.as_slice()).unwrap());
                        }
                        removing.store(false, Ordering::SeqCst);
                    });
                    let mut i = 0u64;
                    while removing.load(Ordering::SeqCst) {
                        table.insert(&(i % 50), [7u8; 500].as_slice()).unwrap();
                        i += 1;
                    }
                });
            }
            txn.commit().unwrap();
        }
        done.send(()).unwrap();
    });
    finished
        .recv_timeout(Duration::from_secs(60))
        .expect("two threads using tables of one transaction are stuck");
}
