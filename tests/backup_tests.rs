//! A backup has exactly the content of one durable commit, whatever happens to
//! the database in the meantime, and never damages the backup it replaces.
#![cfg(not(target_os = "wasi"))]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]

use shodh_redb::{
    BackendError, BlobId, Builder, CdcConfig, ContentType, Database, DistanceMetric, Durability,
    IvfPqIndexDefinition, MultimapTableDefinition, ReadableDatabase, ReadableTable, SearchParams,
    StorageBackend, StoreOptions, TableDefinition, TableError, TtlTableDefinition, VerifyLevel,
    backends::InMemoryBackend,
};
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

const SEQUENCE: TableDefinition<(), u64> = TableDefinition::new("sequence");
const ITEMS: TableDefinition<u64, &[u8]> = TableDefinition::new("items");
const TUPLES: TableDefinition<(u32, &str), Option<i64>> = TableDefinition::new("tuples");
const MULTIMAP: MultimapTableDefinition<u64, u64> = MultimapTableDefinition::new("multimap");
const EXPIRING: TtlTableDefinition<u64, u64> = TtlTableDefinition::new("expiring");
const VECTORS: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("vectors", 8, 4, 4, DistanceMetric::EuclideanSq).with_raw_vectors();

const TIMEOUT: Duration = Duration::from_secs(60);

/// `InMemoryBackend` takes long to grow, and blocks everything meanwhile. A file
/// would share a disk with the backup.
#[derive(Debug, Default)]
struct FastMemory(RwLock<Vec<u8>>);

impl StorageBackend for FastMemory {
    fn len(&self) -> Result<u64, BackendError> {
        Ok(self.0.read().unwrap().len() as u64)
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        let offset = offset as usize;
        out.copy_from_slice(&self.0.read().unwrap()[offset..offset + out.len()]);
        Ok(())
    }
    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.0.write().unwrap().resize(len as usize, 0);
        Ok(())
    }
    fn sync_data(&self) -> Result<(), BackendError> {
        Ok(())
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        let offset = offset as usize;
        self.0.write().unwrap()[offset..offset + data.len()].copy_from_slice(data);
        Ok(())
    }
}

/// What the next reads of a backup do
#[derive(Default)]
struct Control {
    /// Reads until the thread that makes the backup stops
    remaining: AtomicU64,
    stop: Mutex<Option<(Sender<()>, Receiver<()>)>>,
    /// How long each of its reads takes, in microseconds
    delay: AtomicU64,
    fail: AtomicBool,
}

thread_local! {
    static MAKES_BACKUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Storage that can stop, delay or fail the reads of a backup
#[derive(Clone)]
struct Storage(Arc<dyn StorageBackend>, Arc<Control>);

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage").finish_non_exhaustive()
    }
}

impl StorageBackend for Storage {
    fn len(&self) -> Result<u64, BackendError> {
        self.0.len()
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        if MAKES_BACKUP.get() {
            thread::sleep(Duration::from_micros(self.1.delay.load(Ordering::Relaxed)));
            if self.1.remaining.load(Ordering::Relaxed) > 0
                && self.1.remaining.fetch_sub(1, Ordering::Relaxed) == 1
            {
                if self.1.fail.load(Ordering::Relaxed) {
                    return Err(io::Error::other("read error").into());
                }
                let (reached, go_on) = self.1.stop.lock().unwrap().take().unwrap();
                reached.send(()).unwrap();
                go_on.recv_timeout(TIMEOUT).unwrap();
            }
        }
        self.0.read(offset, out)
    }
    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.0.set_len(len)
    }
    fn sync_data(&self) -> Result<(), BackendError> {
        self.0.sync_data()
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.0.write(offset, data)
    }
    fn close(&self) -> Result<(), BackendError> {
        self.0.close()
    }
}

impl Storage {
    fn new() -> Self {
        Self(Arc::new(InMemoryBackend::new()), Arc::default())
    }

    fn len(&self) -> u64 {
        self.0.len().unwrap()
    }
}

fn builder(compress: bool) -> Builder {
    let mut builder = Builder::new();
    builder.set_cdc(CdcConfig {
        enabled: true,
        retention_max_txns: 5,
    });
    builder.set_region_size(4 * 1024 * 1024);
    if compress {
        #[cfg(feature = "compression_lz4")]
        builder.set_compression(shodh_redb::CompressionConfig::Lz4);
    }
    builder
}

/// Make a backup in another thread, which stops after `reads`. Then run
/// `meanwhile`, and only let the backup go on when that is done.
fn during_backup<T>(
    db: &Database,
    storage: &Storage,
    path: &Path,
    reads: u64,
    meanwhile: impl FnOnce() -> T,
) -> T {
    let (reached_sender, reached) = channel();
    let (go_on, go_on_receiver) = channel();
    *storage.1.stop.lock().unwrap() = Some((reached_sender, go_on_receiver));
    storage.1.remaining.store(reads, Ordering::Relaxed);
    thread::scope(|scope| {
        let backup = scope.spawn(|| {
            MAKES_BACKUP.set(true);
            db.backup(path).unwrap();
        });
        reached.recv_timeout(TIMEOUT).unwrap();
        let result = meanwhile();
        go_on.send(()).unwrap();
        backup.join().unwrap();
        result
    })
}

fn vector(id: u64) -> Vec<f32> {
    (0..8u64).map(|i| ((id * 31 + i * 7) % 53) as f32).collect()
}

fn blob_content(sequence: u64) -> Vec<u8> {
    let len = 20_000 + (sequence % 5) * 60_000;
    (0..len).map(|i| (i * 7 + sequence) as u8).collect()
}

/// Transaction, position in it, key and new value
type Change = (u64, u32, Vec<u8>, Option<Vec<u8>>);

/// Everything that a database contains
#[derive(Debug, Default, Hash, PartialEq)]
struct Content {
    sequence: u64,
    items: BTreeMap<u64, Vec<u8>>,
    tuples: Vec<(u32, String, Option<i64>)>,
    multimap: Vec<(u64, u64)>,
    expiring: Vec<(u64, u64, u64)>,
    blobs: Vec<Vec<u8>>,
    changes: Vec<Change>,
    cursor: Option<u64>,
    neighbors: Vec<(u64, String)>,
}

impl Content {
    fn digest(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }
}

fn read(db: &impl ReadableDatabase, blobs: &[(u64, BlobId)]) -> Content {
    let txn = db.begin_read().unwrap();
    let sequence = match txn.open_table(SEQUENCE) {
        Err(TableError::TableDoesNotExist(_)) => return Content::default(),
        table => table.unwrap().get(()).unwrap().unwrap().value(),
    };
    let mut content = Content {
        sequence,
        ..Content::default()
    };
    for entry in txn.open_table(ITEMS).unwrap().iter().unwrap() {
        let (key, value) = entry.unwrap();
        content.items.insert(key.value(), value.value().to_vec());
    }
    for entry in txn.open_table(TUPLES).unwrap().iter().unwrap() {
        let (key, value) = entry.unwrap();
        let (number, text) = key.value();
        content.tuples.push((number, text.into(), value.value()));
    }
    let multimap = txn.open_multimap_table(MULTIMAP).unwrap();
    for key in 0..8 {
        for value in multimap.get(key).unwrap() {
            content.multimap.push((key, value.unwrap().value()));
        }
    }
    for entry in txn.open_ttl_table(EXPIRING).unwrap().iter().unwrap() {
        let (key, value) = entry.unwrap();
        content
            .expiring
            .push((key.value(), value.value(), value.expires_at_ms()));
    }
    // A blob of a later commit is not in it
    for (_, id) in blobs.iter().filter(|(created, _)| *created <= sequence) {
        if let Some((data, _)) = txn.get_blob(id).unwrap() {
            content.blobs.push(data);
        }
    }
    for change in txn.read_cdc_since(0).unwrap() {
        content.changes.push((
            change.transaction_id,
            change.sequence,
            change.key,
            change.new_value,
        ));
    }
    content.cursor = txn.cdc_cursor("cursor").unwrap();
    let index = txn.open_ivfpq_index(&VECTORS).unwrap();
    for found in index
        .search(&txn, &vector(sequence), &SearchParams::top_k(5))
        .unwrap()
    {
        content
            .neighbors
            .push((found.key, format!("{:?}", found.distance)));
    }
    content
}

/// Commits that change something of every kind of data
struct Writer<'a> {
    db: &'a Database,
    sequence: u64,
    blobs: Vec<(u64, BlobId)>,
}

impl<'a> Writer<'a> {
    fn new(db: &'a Database) -> Self {
        Self {
            db,
            sequence: 0,
            blobs: vec![],
        }
    }

    fn commit(&mut self, durability: Durability) {
        self.sequence += 1;
        let n = self.sequence;
        // Changes are only removed once they have been consumed. Compaction also
        // uses transaction ids, so they are ahead of `sequence`.
        let consumed = self.db.begin_read().unwrap();
        let consumed = consumed.latest_cdc_transaction_id().unwrap().unwrap_or(0);
        let mut txn = self.db.begin_write().unwrap();
        txn.set_durability(durability).unwrap();
        txn.set_quick_repair(n % 5 == 0 && matches!(durability, Durability::Immediate));
        {
            txn.open_table(SEQUENCE).unwrap().insert((), n).unwrap();
            let mut items = txn.open_table(ITEMS).unwrap();
            for i in 0..40 {
                let key = (n * 37 + i * 11) % 600;
                if (n + i) % 4 == 0 {
                    items.remove(key).unwrap();
                } else {
                    let value = vec![(n + i) as u8; ((n * i) % 6000) as usize];
                    items.insert(key, value.as_slice()).unwrap();
                }
            }
            let mut tuples = txn.open_table(TUPLES).unwrap();
            tuples
                .insert((n as u32 % 20, "key"), Some(n as i64))
                .unwrap();
            tuples.remove((n as u32 % 13, "key")).unwrap();
            // Enough values for trees of their own
            let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
            for i in 0..100 {
                multimap.insert(n % 8, (n * 100 + i) % 3000).unwrap();
            }
            multimap.remove_all((n + 3) % 8).unwrap();
            let mut expiring = txn.open_ttl_table(EXPIRING).unwrap();
            expiring
                .insert_with_ttl(n % 50, n, Duration::from_secs(36_000))
                .unwrap();
            let mut vectors = txn.open_ivfpq_index(&VECTORS).unwrap();
            if n == 1 {
                vectors.train((0..40).map(|i| (i, vector(i))), 5).unwrap();
            }
            vectors.insert(n, &vector(n)).unwrap();
        }
        let blob = txn
            .store_blob(
                &blob_content(n),
                ContentType::OctetStream,
                "blob",
                StoreOptions::default(),
            )
            .unwrap();
        self.blobs.push((n, blob));
        if self.blobs.len() > 6 {
            let (_, oldest) = self.blobs[self.blobs.len() - 6];
            txn.delete_blob(&oldest).unwrap();
        }
        txn.advance_cdc_cursor("cursor", consumed).unwrap();
        txn.commit().unwrap();
    }

    fn durable(&mut self, count: usize) {
        for _ in 0..count {
            self.commit(Durability::Immediate);
        }
    }

    fn mixed(&mut self, count: usize) {
        for _ in 0..count {
            self.commit(Durability::None);
            self.commit(Durability::None);
            self.durable(2);
        }
    }
}

/// Open a copy, since opening a backup changes it.
fn open_copy(path: &Path, builder: &Builder) -> Database {
    let report = Database::verify_backup(path, VerifyLevel::Full).unwrap();
    assert!(report.valid, "{report:?}");
    let copy = path.with_extension("copy");
    Database::restore_backup(path, &copy).unwrap();
    let mut db = builder.open(copy).unwrap();
    assert!(db.check_integrity().unwrap());
    db
}

#[test]
fn has_the_content_of_one_commit() {
    for (compress, stops) in [(false, [1, 5]), (true, [2, 20])] {
        for reads in stops {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("backup");
            let storage = Storage::new();
            let builder = builder(compress);
            let db = builder.create_with_backend(storage.clone()).unwrap();
            let mut writer = Writer::new(&db);
            writer.mixed(5);
            let expected = read(&db, &writer.blobs);
            // This is not durable, so it must not be in the backup
            writer.commit(Durability::None);
            writer.commit(Durability::None);

            during_backup(&db, &storage, &path, reads, || {
                writer.mixed(5);
                let compaction = db.start_compaction().unwrap();
                compaction.step().unwrap();
                writer.durable(3);
                compaction.step().unwrap();
                writer.mixed(5);
            });
            let mut backup = open_copy(&path, &builder);
            assert_eq!(read(&backup, &writer.blobs), expected);
            // It can be used
            backup.compact().unwrap();
            assert_eq!(read(&backup, &writer.blobs), expected);
            Writer {
                db: &backup,
                sequence: 1000,
                blobs: vec![],
            }
            .mixed(3);
            assert!(backup.check_integrity().unwrap());

            // Nothing that the backup held is lost
            let blobs = writer.blobs;
            let expected = read(&db, &blobs);
            let mut db = db;
            assert!(db.check_integrity().unwrap());
            assert_eq!(read(&db, &blobs), expected);
        }
    }
}

/// The transaction that is open changes the header in memory.
#[test]
fn does_not_wait_for_an_open_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("backup");
    let builder = builder(false);
    let db = builder.create_with_backend(InMemoryBackend::new()).unwrap();
    let mut writer = Writer::new(&db);
    writer.durable(3);
    let expected = read(&db, &writer.blobs);

    let txn = db.begin_write().unwrap();
    txn.open_table(ITEMS)
        .unwrap()
        .insert(1, vec![7; 3_000_000].as_slice())
        .unwrap();
    db.backup(&path).unwrap();
    txn.commit().unwrap();
    assert_eq!(read(&open_copy(&path, &builder), &writer.blobs), expected);
}

#[test]
fn the_file_shrinks_and_grows_in_the_meantime() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("backup");
    let storage = Storage::new();
    // Without change data capture, which would keep the deleted values
    let mut builder = Builder::new();
    builder.set_region_size(4 * 1024 * 1024);
    let db = builder.create_with_backend(storage.clone()).unwrap();
    let mut writer = Writer::new(&db);
    writer.durable(2);
    let expected = read(&db, &writer.blobs);
    let big = |size: usize| {
        let txn = db.begin_write().unwrap();
        for key in 10_000..10_008 {
            let mut items = txn.open_table(ITEMS).unwrap();
            if size > 0 {
                items.insert(key, vec![1; size].as_slice()).unwrap();
            } else {
                items.remove(key).unwrap();
            }
        }
        txn.commit().unwrap();
    };
    big(1_000_000);
    big(0);
    let large = storage.len();

    let small = during_backup(&db, &storage, &path, 2, || {
        db.start_compaction().unwrap().run().unwrap();
        let small = storage.len();
        big(1_500_000);
        small
    });
    assert!(small < large, "{small} {large}");
    assert!(storage.len() > large);
    assert_eq!(read(&open_copy(&path, &builder), &writer.blobs), expected);
}

#[test]
fn savepoints_that_are_deleted_or_restored_in_the_meantime() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::new();
    let builder = builder(false);
    let db = builder.create_with_backend(storage.clone()).unwrap();
    let mut writer = Writer::new(&db);
    writer.durable(2);
    let items_of = |db: &Database| read(db, &[]).items;

    // Deleting
    let at_savepoint = items_of(&db);
    let txn = db.begin_write().unwrap();
    let savepoint = txn.persistent_savepoint().unwrap();
    txn.commit().unwrap();
    writer.durable(4);
    let expected = read(&db, &writer.blobs);
    let path = dir.path().join("deleted");
    during_backup(&db, &storage, &path, 1, || {
        let txn = db.begin_write().unwrap();
        assert!(txn.delete_persistent_savepoint(savepoint).unwrap());
        txn.commit().unwrap();
        writer.durable(6);
    });
    let mut backup = open_copy(&path, &builder);
    assert_eq!(read(&backup, &writer.blobs), expected);
    let mut txn = backup.begin_write().unwrap();
    let restored = txn.get_persistent_savepoint(savepoint).unwrap();
    txn.restore_savepoint(&restored).unwrap();
    drop(restored);
    txn.commit().unwrap();
    assert_eq!(items_of(&backup), at_savepoint);
    assert!(backup.check_integrity().unwrap());

    // Going back to one from before the backup, which frees pages that it needs
    let ephemeral = db.begin_write().unwrap().ephemeral_savepoint().unwrap();
    let at_savepoint = items_of(&db);
    writer.durable(4);
    let expected = read(&db, &writer.blobs);
    let path = dir.path().join("restored");
    during_backup(&db, &storage, &path, 1, || {
        let mut txn = db.begin_write().unwrap();
        txn.restore_savepoint(&ephemeral).unwrap();
        txn.commit().unwrap();
        assert_eq!(items_of(&db), at_savepoint);
        drop(ephemeral);
        writer.durable(6);
    });
    assert_eq!(read(&open_copy(&path, &builder), &writer.blobs), expected);
    let mut db = db;
    assert!(db.check_integrity().unwrap());
}

#[test]
fn history_that_is_dropped_in_the_meantime() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("backup");
    let storage = Storage::new();
    let mut builder = builder(false);
    builder.set_history_retention(3);
    let db = builder.create_with_backend(storage.clone()).unwrap();
    let mut writer = Writer::new(&db);
    writer.durable(6);
    let items_at = |db: &Database, id: u64| {
        let txn = db.begin_read_at(id).unwrap();
        let mut items = BTreeMap::new();
        for entry in txn.open_table(ITEMS).unwrap().iter().unwrap() {
            let (key, value) = entry.unwrap();
            items.insert(key.value(), value.value().to_vec());
        }
        items
    };
    let ids = |db: &Database| -> Vec<u64> {
        let history = db.transaction_history().unwrap();
        history.iter().map(|info| info.transaction_id).collect()
    };
    let history = ids(&db);
    assert_eq!(history.len(), 3);
    let expected: Vec<_> = history.iter().map(|id| items_at(&db, *id)).collect();

    during_backup(&db, &storage, &path, 1, || writer.durable(12));
    let backup = open_copy(&path, &builder);
    let in_backup = ids(&backup);
    // Repairing it when it was opened may add commits, and drop the oldest
    let mut compared = 0;
    for (id, expected) in history.iter().zip(&expected) {
        if in_backup.contains(id) {
            assert_eq!(&items_at(&backup, *id), expected);
            compared += 1;
        }
    }
    assert!(compared >= 2, "{history:?} {in_backup:?}");
}

#[test]
fn many_backups_while_writing() {
    const BACKUPS: usize = 12;

    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::new();
    let builder = builder(true);
    let db = builder.create_with_backend(storage.clone()).unwrap();
    let mut writer = Writer::new(&db);
    writer.mixed(5);
    storage.1.delay.store(300, Ordering::Relaxed);
    let done = AtomicBool::new(false);
    let last_durable = AtomicU64::new(writer.sequence);

    // What was in the database after each durable commit. There may be thousands,
    // so this only has hashes.
    let mut expected = BTreeMap::new();
    expected.insert(writer.sequence, read(&db, &writer.blobs).digest());
    let started: Vec<u64> = thread::scope(|scope| {
        let backups = scope.spawn(|| {
            MAKES_BACKUP.set(true);
            let mut started = vec![];
            let start = Instant::now();
            let mut overlapping = 0;
            while overlapping < BACKUPS {
                assert!(start.elapsed() < TIMEOUT, "{overlapping} {started:?}");
                let i = started.len();
                let sequence = last_durable.load(Ordering::SeqCst);
                started.push(sequence);
                let path = dir.path().join(format!("{i}"));
                if i % 3 == 2 {
                    let full = dir.path().join("0");
                    let delta = dir.path().join("delta");
                    db.backup_incremental(&delta, &full).unwrap();
                    Database::restore_incremental(&full, &delta, &path).unwrap();
                } else {
                    db.backup(&path).unwrap();
                }
                if last_durable.load(Ordering::SeqCst) > sequence {
                    overlapping += 1;
                }
            }
            done.store(true, Ordering::SeqCst);
            started
        });
        while !done.load(Ordering::SeqCst) && !backups.is_finished() {
            if writer.sequence % 3 == 0 {
                writer.commit(Durability::None);
            } else {
                writer.durable(1);
                expected.insert(writer.sequence, read(&db, &writer.blobs).digest());
                last_durable.store(writer.sequence, Ordering::SeqCst);
            }
            if writer.sequence % 10 == 0 {
                // Commits, and so makes what was not durable durable
                expected.insert(writer.sequence, read(&db, &writer.blobs).digest());
                db.start_compaction().unwrap().step().unwrap();
            }
        }
        backups.join().unwrap()
    });
    for (i, started) in started.into_iter().enumerate() {
        let backup = open_copy(&dir.path().join(format!("{i}")), &builder);
        let content = read(&backup, &writer.blobs);
        assert!(content.sequence >= started);
        assert_eq!(content.digest(), expected[&content.sequence], "backup {i}");
    }
}

#[test]
fn commits_do_not_wait_for_a_slow_backup() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage(Arc::new(FastMemory::default()), Arc::default());
    let db = Builder::new().create_with_backend(storage.clone()).unwrap();
    let put = |key: u64| {
        let txn = db.begin_write().unwrap();
        txn.open_table(ITEMS)
            .unwrap()
            .insert(key, [1; 3000].as_slice())
            .unwrap();
        txn.commit().unwrap();
    };
    for start in 0..20 {
        let txn = db.begin_write().unwrap();
        for key in 0..200 {
            let key = (key * 7919 + start) % 2003;
            txn.open_table(ITEMS)
                .unwrap()
                .insert(key, [0; 3000].as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
    }
    storage.1.delay.store(2000, Ordering::Relaxed);

    let (duration, latencies) = thread::scope(|scope| {
        let backup = scope.spawn(|| {
            MAKES_BACKUP.set(true);
            let start = Instant::now();
            db.backup(dir.path().join("backup")).unwrap();
            start.elapsed()
        });
        let mut latencies = vec![];
        while !backup.is_finished() {
            let len = storage.len();
            let start = Instant::now();
            put(latencies.len() as u64 % 2003);
            let latency = start.elapsed();
            latencies.push((latency, storage.len().saturating_sub(len)));
            thread::sleep(Duration::from_millis(1));
        }
        (backup.join().unwrap(), latencies)
    });
    let (slowest, growth) = *latencies.iter().max().unwrap();
    let same_size = latencies.iter().filter(|(_, growth)| *growth == 0);
    println!(
        "backup: {duration:?}, {} commits, slowest: {slowest:?} (file grew by {growth}), \
         without growth: {:?}",
        latencies.len(),
        same_size.max().unwrap().0
    );
    assert!(duration > Duration::from_millis(500), "{duration:?}");
    assert!(slowest < duration / 5, "{slowest:?} {duration:?}");
}

fn fill(db: &Database, value: u8) {
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(ITEMS).unwrap();
        for key in 0..500 {
            table.insert(key, [value; 4000].as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
}

fn first_value(path: &Path) -> u8 {
    let db = open_copy(path, &Builder::new());
    let table = db.begin_read().unwrap().open_table(ITEMS).unwrap();
    table.get(0).unwrap().unwrap().value()[0]
}

fn file_count(dir: &Path) -> usize {
    std::fs::read_dir(dir).unwrap().count()
}

#[test]
fn a_failed_backup_keeps_the_previous_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let storage = Storage::new();
    let db = Builder::new().create_with_backend(storage.clone()).unwrap();
    fill(&db, 1);
    db.backup(path("full")).unwrap();
    db.backup_incremental(path("delta"), path("full")).unwrap();
    let before = [path("full"), path("delta")].map(|path| std::fs::read(path).unwrap());
    fill(&db, 2);

    MAKES_BACKUP.set(true);
    storage.1.fail.store(true, Ordering::Relaxed);
    storage.1.remaining.store(3, Ordering::Relaxed);
    db.backup(path("full")).unwrap_err();
    // The database does not trust storage that has failed
    db.backup_incremental(path("delta"), path("full"))
        .unwrap_err();
    MAKES_BACKUP.set(false);
    drop(db);
    let db = Builder::new().create_with_backend(storage.clone()).unwrap();
    MAKES_BACKUP.set(true);
    storage.1.remaining.store(3, Ordering::Relaxed);
    db.backup_incremental(path("delta"), path("full"))
        .unwrap_err();
    MAKES_BACKUP.set(false);
    let after = [path("full"), path("delta")].map(|path| std::fs::read(path).unwrap());
    assert!(before == after);
    // Nothing else is left behind
    assert_eq!(file_count(dir.path()), 2);

    drop(db);
    let db = Builder::new().create_with_backend(storage).unwrap();
    db.backup(path("full")).unwrap();
    assert_eq!(file_count(dir.path()), 2);
    assert_eq!(first_value(&path("full")), 2);
}

#[test]
fn a_damaged_database_is_not_copied() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::new();
    let db = Builder::new().create_with_backend(storage.clone()).unwrap();
    fill(&db, 1);
    let mut bytes = vec![0; storage.len() as usize];
    storage.0.read(0, &mut bytes).unwrap();
    let value = bytes.windows(4000).position(|part| part == [1; 4000]);
    storage.0.write(value.unwrap() as u64 + 100, &[7]).unwrap();
    let error = db.backup(dir.path().join("backup")).unwrap_err();
    assert!(error.to_string().contains("checksum"), "{error}");
    assert_eq!(file_count(dir.path()), 0);
}

#[test]
fn destinations_that_cannot_be_used() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let db = Database::create(path("database")).unwrap();
    fill(&db, 1);
    db.backup(path("database")).unwrap_err();
    db.backup(path("missing").join("backup")).unwrap_err();
    std::fs::create_dir(path("directory")).unwrap();
    db.backup(path("directory")).unwrap_err();

    // These would destroy the backup that they need
    db.backup(path("full")).unwrap();
    db.backup_incremental(path("full"), path("full"))
        .unwrap_err();
    db.backup_incremental(path("delta"), path("full")).unwrap();
    for dest in ["full", "delta"] {
        Database::restore_incremental(path("full"), path("delta"), path(dest)).unwrap_err();
    }
    Database::restore_backup(path("full"), path("full")).unwrap_err();
    Database::restore_backup(path("full"), path("database")).unwrap_err();
    // Neither of them is a backup
    db.backup_incremental(path("other"), path("delta"))
        .unwrap_err();
    db.backup_incremental(path("other"), path("database"))
        .unwrap_err();
    assert_eq!(file_count(dir.path()), 4);

    fill(&db, 2);
    drop(db);
    assert_eq!(first_value(&path("full")), 1);
    // A database that was closed properly can be restored like a backup
    assert_eq!(first_value(&path("database")), 2);
}

#[test]
fn removes_what_an_interrupted_backup_has_left() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let db = Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    for name in [
        ".backup.0123456789abcdef.tmp",
        // Not ours
        ".backup.old.tmp",
        ".backup2.0123456789abcdef.tmp",
    ] {
        std::fs::write(path(name), "x").unwrap();
    }
    // Still in use
    let used = std::fs::File::create(path(".backup.1123456789abcdef.tmp")).unwrap();
    used.lock().unwrap();
    db.backup(path("backup")).unwrap();
    assert!(!path(".backup.0123456789abcdef.tmp").exists());
    assert_eq!(file_count(dir.path()), 4);
}

#[test]
fn incremental_backups_have_everything() {
    for compress in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name);
        let builder = builder(compress);
        let db = builder.create(path("database")).unwrap();
        let mut writer = Writer::new(&db);
        writer.durable(3);
        db.backup(path("full")).unwrap();
        let mut expected = vec![];
        for round in 0..3 {
            writer.durable(1 + round * 5);
            expected.push(read(&db, &writer.blobs));
            let delta = path(&format!("delta{round}"));
            let report = db.backup_incremental(&delta, path("full")).unwrap();
            let len = std::fs::metadata(&delta).unwrap().len();
            assert_eq!(report.bytes_written, len);
            assert!(report.changed_bytes > 0 && report.changed_bytes < len);
        }
        // Each one only needs the full backup
        for round in [1, 0, 2] {
            let delta = path(&format!("delta{round}"));
            Database::restore_incremental(path("full"), delta, path("restored")).unwrap();
            let restored = open_copy(&path("restored"), &builder);
            assert_eq!(read(&restored, &writer.blobs), expected[round]);
        }
    }
}

#[test]
fn incremental_backups_of_an_unchanged_or_smaller_database() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let mut db = Database::create(path("database")).unwrap();
    fill(&db, 1);
    db.backup(path("full")).unwrap();
    let report = db.backup_incremental(path("delta"), path("full")).unwrap();
    assert_eq!(report.changed_bytes, 0);
    Database::restore_incremental(path("full"), path("delta"), path("restored")).unwrap();
    assert!(std::fs::read(path("restored")).unwrap() == std::fs::read(path("full")).unwrap());

    let txn = db.begin_write().unwrap();
    txn.open_table(ITEMS)
        .unwrap()
        .retain(|key, _| key == 0)
        .unwrap();
    txn.commit().unwrap();
    db.compact().unwrap();
    let report = db.backup_incremental(path("delta"), path("full")).unwrap();
    assert!(report.database_bytes < std::fs::metadata(path("full")).unwrap().len());
    Database::restore_incremental(path("full"), path("delta"), path("restored")).unwrap();
    assert_eq!(first_value(&path("restored")), 1);
}

#[test]
fn damaged_or_wrong_files_are_not_restored() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let db = Database::create(path("database")).unwrap();
    fill(&db, 1);
    db.backup(path("full")).unwrap();
    let txn = db.begin_write().unwrap();
    txn.open_table(ITEMS)
        .unwrap()
        .insert(0, [3; 10].as_slice())
        .unwrap();
    txn.commit().unwrap();
    db.backup_incremental(path("delta"), path("full")).unwrap();
    db.backup(path("other full")).unwrap();
    std::fs::write(path("restored"), "previous").unwrap();
    let check = |result: Result<(), _>| {
        let error: shodh_redb::StorageError = result.unwrap_err();
        assert_eq!(std::fs::read(path("restored")).unwrap(), b"previous");
        error
    };
    let incremental = |full: &str, delta: &str| {
        Database::restore_incremental(path(full), path(delta), path("restored"))
    };
    let complete = |full: &str| Database::restore_backup(path(full), path("restored"));

    check(incremental("other full", "delta"));
    check(incremental("full", "full"));
    check(incremental("delta", "delta"));
    check(complete("delta"));
    // Opening a backup changes it
    std::fs::copy(path("full"), path("opened")).unwrap();
    drop(Database::open(path("opened")).unwrap());
    check(incremental("opened", "delta"));

    let delta = std::fs::read(path("delta")).unwrap();
    for i in (0..400).chain((400..delta.len()).step_by(delta.len() / 40)) {
        let mut damaged = delta.clone();
        damaged[i] ^= 0x10;
        std::fs::write(path("damaged"), &damaged).unwrap();
        check(incremental("full", "damaged"));
        std::fs::write(path("damaged"), &delta[..i]).unwrap();
        check(incremental("full", "damaged"));
    }

    // Every value of the table, and what describes the layout
    let full = std::fs::read(path("full")).unwrap();
    let values = (1..full.len() / 4096 - 1)
        .map(|page| page * 4096 + 3000)
        .filter(|i| full[i - 200..i + 200] == [1; 400]);
    let mut tested = 0;
    for i in (0..9).chain(12..37).chain(values.step_by(17)) {
        let mut damaged = full.clone();
        damaged[i] ^= 0x10;
        std::fs::write(path("damaged"), &damaged).unwrap();
        check(complete("damaged"));
        check(incremental("damaged", "delta"));
        tested += 1;
    }
    assert!(tested > 40);
    for len in [0, 100, 5000, full.len() / 2, full.len() - 1] {
        std::fs::write(path("damaged"), &full[..len]).unwrap();
        check(complete("damaged"));
        check(incremental("damaged", "delta"));
    }

    // Both commit slots are the same, so damage to one of them is harmless, and
    // it does not matter which is the primary one
    for i in [9, 10, 11, 100, 228] {
        let mut damaged = full.clone();
        damaged[i] ^= 1;
        std::fs::write(path("damaged"), &damaged).unwrap();
        complete("damaged").unwrap();
        assert_eq!(first_value(&path("restored")), 1);
        std::fs::write(path("restored"), "previous").unwrap();
    }
    // In a database they differ. The older one must not be used instead.
    drop(db);
    let database = std::fs::read(path("database")).unwrap();
    let primary_slot = 64 + 128 * usize::from(database[9] & 1);
    for i in [9, primary_slot + 40] {
        let mut damaged = database.clone();
        damaged[i] ^= 1;
        std::fs::write(path("damaged"), &damaged).unwrap();
        check(complete("damaged"));
    }
    incremental("full", "delta").unwrap();
    assert_eq!(first_value(&path("restored")), 3);
}

/// While a backup is made, replaced pages stay, as documented. Afterwards the
/// same amount of writing must not make the file any larger.
#[test]
fn space_is_reused_after_a_backup() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::new();
    let mut builder = Builder::new();
    builder.set_region_size(4 * 1024 * 1024);
    let db = builder.create_with_backend(storage.clone()).unwrap();
    let rewrite = |count: u8| (0..count).for_each(|value| fill(&db, value));
    rewrite(4);
    let before = storage.len();
    let path = dir.path().join("backup");
    during_backup(&db, &storage, &path, 1, || rewrite(4));
    let after = storage.len();
    rewrite(20);
    println!("before {before}, after {after}, later {}", storage.len());
    assert!(storage.len() <= after);
    // Four versions of 500 pages, and at most a region more
    assert!(after - before <= 4 * 500 * 4096 * 5 / 4 + 4 * 1024 * 1024);
}

/// All pages that were kept for the backup are free at once. If a single commit
/// released them, it would take longer the longer the backup took.
#[test]
fn commits_after_a_long_backup_release_a_limited_number_of_pages() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage(Arc::new(FastMemory::default()), Arc::default());
    let mut db = Builder::new().create_with_backend(storage.clone()).unwrap();
    fill(&db, 1);
    fill(&db, 2);
    // Also returns how many pages were allocated before
    let commit = || {
        let txn = db.begin_write().unwrap();
        let pages = txn.stats().unwrap().allocated_pages();
        txn.open_table(SEQUENCE).unwrap().insert((), 1).unwrap();
        txn.commit().unwrap();
        pages
    };
    commit();
    commit();
    let before = commit();
    let path = dir.path().join("backup");
    // Each replaces about 500 pages
    during_backup(&db, &storage, &path, 1, || {
        (0..40).for_each(|value| fill(&db, value));
    });
    let mut pages = commit();
    assert!(pages > before + 40 * 500, "{before} {pages}");
    let mut commits = 0;
    while pages > before + 100 {
        let left = commit();
        // Three of the 40 transactions already exceed the limit of 1024. Each
        // has less than 600 pages, including those of the system tables.
        assert!(pages - left < 3 * 600, "{pages} {left}");
        pages = left;
        commits += 1;
        assert!(commits < 30, "{before} {pages}");
    }
    assert!(commits > 10, "{commits}");
    assert!(db.check_integrity().unwrap());
}

/// With a loss window, a backup lacks at most what a power cut would undo.
#[test]
fn with_a_loss_window() {
    let dir = tempfile::tempdir().unwrap();
    let db = Builder::new()
        .set_max_loss_window(Duration::from_secs(3600))
        .create(dir.path().join("database"))
        .unwrap();
    fill(&db, 1);
    db.make_durable().unwrap();
    fill(&db, 2);
    assert_eq!(db.loss_window_status().unwrap().pending_commits, 1);

    // While a transaction is open, this could not make anything durable
    let txn = db.begin_write().unwrap();
    db.backup(dir.path().join("pending")).unwrap();
    txn.abort().unwrap();
    assert_eq!(first_value(&dir.path().join("pending")), 1);

    assert!(db.make_durable().unwrap());
    db.backup(dir.path().join("complete")).unwrap();
    assert_eq!(first_value(&dir.path().join("complete")), 2);
}
