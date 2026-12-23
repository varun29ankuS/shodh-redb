//! Commits with `Durability::None` together with readers, `compact` and
//! `check_integrity`.
#![cfg(feature = "std")]

use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{Builder, Database, Durability, ReadableDatabase, TableDefinition};

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("table");

#[test]
fn commits_after_an_integrity_check() {
    let mut db = Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    for key in 0..3 {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(Durability::None).unwrap();
        txn.open_table(TABLE)
            .unwrap()
            .insert(key, [1].as_slice())
            .unwrap();
        txn.commit().unwrap();
        assert!(db.check_integrity().unwrap());
    }
}

#[test]
fn compact_with_commits_that_are_not_durable() {
    let mut db = Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    let mut txn = db.begin_write().unwrap();
    txn.set_durability(Durability::None).unwrap();
    txn.open_table(TABLE)
        .unwrap()
        .insert(0, [1].as_slice())
        .unwrap();
    txn.commit().unwrap();
    db.compact().unwrap();
    let txn = db.begin_read().unwrap();
    assert!(db.compact().is_err());
    drop(txn);
}

/// Pages that readers have prevented from being freed must be freed later.
#[test]
fn readers_do_not_leak_pages() {
    let mut db = Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    let write = |db: &Database, durability| {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(durability).unwrap();
        {
            let mut table = txn.open_table(TABLE).unwrap();
            for key in 0..50 {
                table.insert(key, [3; 500].as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
    };
    let allocated = |db: &Database| {
        for _ in 0..5 {
            write(db, Durability::Immediate);
        }
        let txn = db.begin_write().unwrap();
        let pages = txn.stats().unwrap().allocated_pages();
        txn.abort().unwrap();
        pages
    };
    write(&db, Durability::Immediate);
    let before = allocated(&db);
    for round in 0..20 {
        let txn = db.begin_read().unwrap();
        for _ in 0..5 {
            write(&db, Durability::None);
        }
        let later = db.begin_read().unwrap();
        write(&db, Durability::None);
        if round % 2 == 0 {
            drop(txn);
            write(&db, Durability::Immediate);
            drop(later);
        } else {
            let mut commit = db.begin_write().unwrap();
            commit.set_quick_repair(true);
            commit.commit().unwrap();
        }
    }
    assert_eq!(allocated(&db), before);
    // This compares the allocator with what is in use
    assert!(db.check_integrity().unwrap());
    assert_eq!(allocated(&db), before);
}
