//! Dropping the database while there still is a write transaction.

use shodh_redb::{Database, ReadableDatabase, ReadableTableMetadata, TableDefinition};

const TABLE: TableDefinition<u64, u64> = TableDefinition::new("table");

fn create_tempfile() -> tempfile::NamedTempFile {
    if cfg!(target_os = "wasi") {
        tempfile::NamedTempFile::new_in("/tmp").unwrap()
    } else {
        tempfile::NamedTempFile::new().unwrap()
    }
}

/// Opens the file, which must have been closed properly.
fn check(file: &tempfile::NamedTempFile, rows: u64) {
    let mut db = Database::builder()
        .set_repair_callback(|_| panic!("the file was not closed"))
        .open(file.path())
        .unwrap();
    let txn = db.begin_read().unwrap();
    assert_eq!(txn.open_table(TABLE).unwrap().len().unwrap(), rows);
    drop(txn);
    assert!(db.check_integrity().unwrap());
}

/// This used to wait forever.
#[test]
fn transaction_of_the_same_thread() {
    for commit in [true, false] {
        for insert_before in [true, false] {
            let file = create_tempfile();
            let db = Database::create(file.path()).unwrap();
            let txn = db.begin_write().unwrap();
            txn.open_table(TABLE).unwrap().insert(1, 1).unwrap();
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            if insert_before {
                txn.open_table(TABLE).unwrap().insert(2, 2).unwrap();
            }
            drop(db);
            txn.open_table(TABLE).unwrap().insert(3, 3).unwrap();
            if commit {
                txn.commit().unwrap();
            } else {
                drop(txn);
            }
            let rows = if commit {
                2 + u64::from(insert_before)
            } else {
                1
            };
            check(&file, rows);
        }
    }
}

/// The thread that makes commits durable also waits for the transaction.
#[cfg(not(target_os = "wasi"))]
#[test]
fn transaction_of_the_same_thread_within_a_loss_window() {
    use std::time::Duration;
    let file = create_tempfile();
    let db = Database::builder()
        .set_max_loss_window(Duration::from_millis(20))
        .create(file.path())
        .unwrap();
    let txn = db.begin_write().unwrap();
    txn.open_table(TABLE).unwrap().insert(1, 1).unwrap();
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    std::thread::sleep(Duration::from_millis(100));
    drop(db);
    txn.open_table(TABLE).unwrap().insert(2, 2).unwrap();
    txn.commit().unwrap();
    check(&file, 2);
}

/// A transaction can be moved to another thread.
#[cfg(not(target_os = "wasi"))]
#[test]
fn transaction_that_was_moved() {
    let file = create_tempfile();
    let db = Database::create(file.path()).unwrap();
    let txn = db.begin_write().unwrap();
    drop(db);
    std::thread::spawn(move || {
        txn.open_table(TABLE).unwrap().insert(1, 1).unwrap();
        txn.commit().unwrap();
    })
    .join()
    .unwrap();
    check(&file, 1);
}

/// Dropping still waits for a transaction of another thread.
#[cfg(not(target_os = "wasi"))]
#[test]
fn transaction_of_another_thread() {
    use std::sync::{Arc, Barrier};
    let file = create_tempfile();
    let db = Arc::new(Database::create(file.path()).unwrap());
    let started = Arc::new(Barrier::new(2));
    let thread = {
        let (db, started) = (db.clone(), started.clone());
        std::thread::spawn(move || {
            let txn = db.begin_write().unwrap();
            drop(db);
            started.wait();
            std::thread::sleep(std::time::Duration::from_millis(100));
            txn.open_table(TABLE).unwrap().insert(1, 1).unwrap();
            txn.commit().unwrap();
        })
    };
    started.wait();
    drop(Arc::into_inner(db).unwrap());
    check(&file, 1);
    thread.join().unwrap();
}
