//! Crash simulation by replaying prefixes of the I/O log.
//!
//! The database runs once against a backend that records every operation. A
//! crash after operation `n` is then the image built from the first `n`
//! operations, so every crash point of the workload is reached exactly once and
//! nothing the process does while unwinding can leak into the image, which it
//! can when a crash is simulated by making the backend return errors.

use shodh_redb::{
    BackendError, Builder, Database, ReadableDatabase, ReadableTableMetadata, StorageBackend,
    TableDefinition,
};
use std::sync::{Arc, Mutex};

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("prefix_test");
const VALUE_LEN: usize = 60 * 1024;
const COMMITS: u64 = 40;

#[derive(Debug, Clone)]
enum Op {
    SetLen(u64),
    Write(u64, Vec<u8>),
}

fn apply(image: &mut Vec<u8>, op: &Op) {
    match op {
        Op::SetLen(len) => image.resize(usize::try_from(*len).unwrap(), 0),
        Op::Write(offset, data) => {
            let start = usize::try_from(*offset).unwrap();
            image[start..start + data.len()].copy_from_slice(data);
        }
    }
}

#[derive(Debug, Clone, Default)]
struct RecordingBackend {
    image: Arc<Mutex<Vec<u8>>>,
    log: Arc<Mutex<Vec<Op>>>,
}

impl RecordingBackend {
    fn from_image(image: Vec<u8>) -> Self {
        Self {
            image: Arc::new(Mutex::new(image)),
            log: Arc::default(),
        }
    }

    fn record(&self, op: Op) {
        apply(&mut self.image.lock().unwrap(), &op);
        self.log.lock().unwrap().push(op);
    }
}

impl StorageBackend for RecordingBackend {
    fn len(&self) -> Result<u64, BackendError> {
        Ok(self.image.lock().unwrap().len() as u64)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        let start = usize::try_from(offset).unwrap();
        out.copy_from_slice(&self.image.lock().unwrap()[start..start + out.len()]);
        Ok(())
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.record(Op::SetLen(len));
        Ok(())
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.record(Op::Write(offset, data.to_vec()));
        Ok(())
    }
}

fn builder() -> Builder {
    let mut builder = Database::builder();
    builder.set_cache_size(1024 * 1024);
    builder
}

fn value_for(key: u64) -> Vec<u8> {
    vec![u8::try_from(key).unwrap() ^ 0x5A; VALUE_LEN]
}

fn commit_one(db: &Database, key: u64) {
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert(&key, value_for(key).as_slice()).unwrap();
    }
    txn.commit().unwrap();
}

/// Open a crash image; it must hold keys `0..n` for some `n >= durable`, be
/// intact, and accept another commit that itself survives a reopen.
fn check_image(image: Vec<u8>, durable: u64, context: &str) {
    let backend = RecordingBackend::from_image(image);
    let recovered = {
        let mut db = builder()
            .create_with_backend(backend.clone())
            .unwrap_or_else(|e| panic!("{context}: cannot open: {e}"));
        let recovered = {
            let txn = db.begin_read().unwrap();
            match txn.open_table(TABLE) {
                Ok(table) => {
                    let len = table.len().unwrap();
                    for key in 0..len {
                        let row = table.get(&key).unwrap();
                        let row = row.unwrap_or_else(|| panic!("{context}: key {key} missing"));
                        assert!(
                            row.value() == value_for(key),
                            "{context}: key {key} differs"
                        );
                    }
                    len
                }
                Err(_) => 0,
            }
        };
        assert!(
            recovered >= durable,
            "{context}: {durable} commits returned Ok but only {recovered} survived"
        );
        assert!(db.check_integrity().unwrap(), "{context}: not intact");
        commit_one(&db, recovered);
        recovered
    };
    let db = builder().create_with_backend(backend).unwrap();
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert_eq!(
        table.len().unwrap(),
        recovered + 1,
        "{context}: after reopen"
    );
}

/// Run the workload; return its log and, per commit, the log length at which
/// that commit had returned `Ok`.
fn record_workload() -> (Vec<Op>, Vec<usize>) {
    let backend = RecordingBackend::default();
    let db = builder().create_with_backend(backend.clone()).unwrap();
    let mut committed_at = Vec::new();
    for key in 0..COMMITS {
        commit_one(&db, key);
        committed_at.push(backend.log.lock().unwrap().len());
    }
    drop(db);
    let log = backend.log.lock().unwrap().clone();
    (log, committed_at)
}

/// The crash points, split across threads so that each finishes quickly.
fn check_shard(shard: usize, shards: usize) {
    let (log, committed_at) = record_workload();
    let growths = log.iter().filter(|op| matches!(op, Op::SetLen(_))).count();
    assert!(growths >= 5, "the workload must grow the file repeatedly");

    let mut image = Vec::new();
    for (index, op) in log.iter().enumerate() {
        apply(&mut image, op);
        let applied = index + 1;
        if applied % shards != shard {
            continue;
        }
        let durable = committed_at.iter().filter(|&&at| at <= applied).count();
        check_image(
            image.clone(),
            durable as u64,
            &format!("crash after operation {applied} of {}", log.len()),
        );
    }
}

#[test]
fn every_crash_point_recovers_shard_0() {
    check_shard(0, 4);
}

#[test]
fn every_crash_point_recovers_shard_1() {
    check_shard(1, 4);
}

#[test]
fn every_crash_point_recovers_shard_2() {
    check_shard(2, 4);
}

#[test]
fn every_crash_point_recovers_shard_3() {
    check_shard(3, 4);
}

/// A crash while the database is being created must not leave a file that can
/// neither be opened nor created again. The header write itself can be torn.
#[test]
fn creation_can_be_retried_after_a_torn_header_write() {
    let (log, _) = record_workload();
    let mut image = Vec::new();
    let mut torn_writes = 0;
    for op in &log {
        if let Op::Write(offset, data) = op {
            for len in [1, 5, 9, 64, 200, data.len() / 2] {
                let mut torn = image.clone();
                apply(&mut torn, &Op::Write(*offset, data[..len].to_vec()));
                check_image(torn, 0, &format!("header write torn after {len} bytes"));
            }
            torn_writes += 1;
            if torn_writes == 2 {
                return;
            }
        }
        apply(&mut image, op);
    }
    panic!("creation is expected to write the header twice");
}

/// Files that are not databases must be refused, and left as they are.
#[test]
fn a_foreign_file_is_not_overwritten() {
    let mut last_byte_set = vec![0; 1024 * 1024];
    *last_byte_set.last_mut().unwrap() = 1;
    let mut header_byte_set = vec![0; 8192];
    header_byte_set[50] = 0xEE;
    for image in [
        b"notes".to_vec(),
        last_byte_set,
        header_byte_set,
        vec![0; 64 * 1024 * 1024],
    ] {
        let backend = RecordingBackend::from_image(image);
        let before = backend.image.lock().unwrap().clone();
        assert!(builder().create_with_backend(backend.clone()).is_err());
        assert!(*backend.image.lock().unwrap() == before);
    }
}
