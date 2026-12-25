//! Compaction in small steps, while the database is in use.

// Each test program uses only a part of it
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{
    BackendError, BlobId, Builder, CompactionBlocker, CompactionError, CompactionProgress,
    ContentType, Database, DatabaseObserver, Durability, MultimapTableDefinition, ReadTransaction,
    ReadableDatabase, ReadableMultimapTable, ReadableTable, ReadableTableMetadata, StorageBackend,
    StorageError, StoreOptions, TableDefinition,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const ITEMS: TableDefinition<u64, &[u8]> = TableDefinition::new("items");

/// Storage that counts what is done to it, independently of what the database reports.
#[derive(Debug, Clone, Default)]
struct Counted(Arc<Counters>);

#[derive(Debug, Default)]
struct Counters {
    storage: InMemoryBackend,
    read: AtomicU64,
    written: AtomicU64,
    syncs: AtomicU64,
    /// If this is not zero, the storage cannot become longer
    capacity: AtomicU64,
}

/// Bytes read and written, and the number of syncs
#[derive(Debug, Clone, Copy, Default)]
struct Usage {
    read: u64,
    written: u64,
    syncs: u64,
}

impl Usage {
    fn max(self, other: Self) -> Self {
        Self {
            read: self.read.max(other.read),
            written: self.written.max(other.written),
            syncs: self.syncs.max(other.syncs),
        }
    }
}

impl Counted {
    /// What has been done since the last call
    fn take(&self) -> Usage {
        Usage {
            read: self.0.read.swap(0, Ordering::Relaxed),
            written: self.0.written.swap(0, Ordering::Relaxed),
            syncs: self.0.syncs.swap(0, Ordering::Relaxed),
        }
    }

    fn size(&self) -> u64 {
        self.0.storage.len().unwrap()
    }
}

impl StorageBackend for Counted {
    fn len(&self) -> Result<u64, BackendError> {
        self.0.storage.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.0.read.fetch_add(out.len() as u64, Ordering::Relaxed);
        self.0.storage.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.0.storage.set_len(len)
    }

    fn capacity(&self) -> Option<u64> {
        Some(self.0.capacity.load(Ordering::Relaxed)).filter(|capacity| *capacity > 0)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.0.syncs.fetch_add(1, Ordering::Relaxed);
        self.0.storage.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.0
            .written
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        self.0.storage.write(offset, data)
    }
}

/// A database of which three quarters have been deleted, all over the file.
fn sparse(storage: impl StorageBackend, items: u64) -> Database {
    sparse_with_cache(storage, items, 256 * 1024)
}

fn sparse_with_cache(storage: impl StorageBackend, items: u64, cache: usize) -> Database {
    let db = Builder::new()
        .set_cache_size(cache)
        .set_region_size(16 * 1024 * 1024)
        .create_with_backend(storage)
        .unwrap();
    for deleting in [false, true] {
        let mut key = 0;
        while key < items {
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(ITEMS).unwrap();
                for key in key..items.min(key + 1000) {
                    if !deleting {
                        table.insert(key, [key as u8; 3000].as_slice()).unwrap();
                    } else if key % 4 != 0 {
                        table.remove(key).unwrap();
                    }
                }
            }
            txn.commit().unwrap();
            key += 1000;
        }
    }
    db
}

/// The most that any step does until the compaction is complete
fn most_in_one_step(items: u64) -> Usage {
    let storage = Counted::default();
    let db = sparse(storage.clone(), items);
    let before = storage.size();
    let handle = db.start_compaction().unwrap();
    storage.take();
    let mut most = Usage::default();
    for _ in 0..10_000 {
        let progress = handle.step_pages(256).unwrap();
        most = most.max(storage.take());
        if progress.complete {
            assert!(storage.size() < before / 2, "{} {before}", storage.size());
            return most;
        }
    }
    panic!("does not complete");
}

#[test]
fn a_step_does_not_take_longer_in_a_larger_database() {
    let small = most_in_one_step(4_000);
    let large = most_in_one_step(40_000);
    println!("small {small:?}, large {large:?}");
    assert!(large.read < small.read * 3 / 2, "{small:?} {large:?}");
    assert!(large.written < small.written * 3 / 2, "{small:?} {large:?}");
    assert!(large.syncs <= 2, "{large:?}");
}

/// The limit is what is really written, if the cache is large enough.
#[test]
fn a_step_writes_no_more_than_documented() {
    const PAGES: u64 = 256;
    let storage = Counted::default();
    let db = sparse_with_cache(storage.clone(), 8_000, 64 * 1024 * 1024);
    let handle = db.start_compaction().unwrap();
    storage.take();
    let mut most = 0;
    while !handle.step_pages(PAGES).unwrap().complete {
        most = most.max(storage.take().written / 4096);
    }
    println!("{most} pages");
    assert!(most > PAGES * 3 / 4, "{most}");
    assert!(most <= PAGES + 20 + PAGES / 100, "{most}");
}

#[test]
fn a_step_does_not_take_longer_with_more_tables() {
    let most = |tables: u64| {
        let storage = Counted::default();
        let db = sparse(storage.clone(), 2_000);
        let txn = db.begin_write().unwrap();
        for i in 0..tables {
            let name = format!("table {i}");
            let mut table = txn
                .open_table(TableDefinition::<u64, u64>::new(&name))
                .unwrap();
            table.insert(i, i).unwrap();
        }
        txn.commit().unwrap();
        let handle = db.start_compaction().unwrap();
        storage.take();
        let mut most = Usage::default();
        loop {
            let progress = handle.step_pages(64).unwrap();
            most = most.max(storage.take());
            if progress.complete {
                return most;
            }
        }
    };
    let few = most(10);
    let many = most(3_000);
    println!("few {few:?}, many {many:?}");
    assert!(many.read < few.read * 3 / 2, "{few:?} {many:?}");
    assert!(many.written < few.written * 3 / 2, "{few:?} {many:?}");
}

/// Everything that a transaction has freed is released by the next one, however
/// much that is. A step must not do this all at once.
#[test]
fn a_step_does_not_release_a_large_backlog_at_once() {
    let storage = Counted::default();
    let db = Builder::new()
        .set_cache_size(256 * 1024)
        .set_region_size(64 * 1024 * 1024)
        .create_with_backend(storage.clone())
        .unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(ITEMS).unwrap();
        for key in 0..40_000 {
            table.insert(key, [1; 3000].as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    txn.delete_table(ITEMS).unwrap();
    txn.commit().unwrap();

    let handle = db.start_compaction().unwrap();
    let mut most = 0;
    let mut steps = 0;
    let mut free = db.begin_write().unwrap().stats().unwrap().free_pages();
    loop {
        let progress = handle.step_pages(32).unwrap();
        let txn = db.begin_write().unwrap();
        let stats = txn.stats().unwrap();
        txn.abort().unwrap();
        most = most.max(stats.free_pages().saturating_sub(free));
        free = stats.free_pages();
        steps += 1;
        if progress.complete {
            break;
        }
    }
    // 8 lists of 400 pages in each of the two tables
    assert!(most <= 2 * 8 * 400 + 100, "{most}");
    assert!(steps > 10, "{steps}");
    assert!(storage.size() < 1024 * 1024, "{}", storage.size());
}

const MULTIMAP: MultimapTableDefinition<u64, u64> = MultimapTableDefinition::new("multimap");

/// What the database has to contain
#[derive(Clone, Default, PartialEq, Eq, Debug)]
struct Content {
    items: BTreeMap<u64, Vec<u8>>,
    multimap: BTreeSet<(u64, u64)>,
    blobs: BTreeMap<u64, Vec<u8>>,
}

/// A database and a model of it
struct Model {
    content: Content,
    ids: BTreeMap<u64, BlobId>,
    next: u64,
}

fn item(key: u64, version: u64) -> Vec<u8> {
    let len = match key % 11 {
        0 => 9_000,
        1 => 0,
        x => 100 * x,
    };
    (0..len)
        .map(|i| (i * 7 + key * 13 + version) as u8)
        .collect()
}

impl Model {
    /// Fills a database, and then deletes most of it, so that what is left is
    /// distributed over the entire file.
    fn new(db: &Database, size: u64) -> Self {
        let mut model = Self {
            content: Content::default(),
            ids: BTreeMap::new(),
            next: 0,
        };
        for part in 0..4 {
            let txn = db.begin_write().unwrap();
            {
                let mut items = txn.open_table(ITEMS).unwrap();
                for key in (0..size).filter(|key| key % 4 == part) {
                    items.insert(key, item(key, 0).as_slice()).unwrap();
                    model.content.items.insert(key, item(key, 0));
                }
                let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
                for i in 0..size * 2 {
                    // Keys below 3 have large subtrees, and the others few values
                    let entry = if i % 8 == 0 {
                        (3 + i, part)
                    } else {
                        (i % 3, i * 4 + part)
                    };
                    multimap.insert(entry.0, entry.1).unwrap();
                    model.content.multimap.insert(entry);
                }
            }
            for i in (0..size / 20).filter(|i| i % 4 == part) {
                let data = vec![(i * 3) as u8; 1_000 + 7_000 * (i as usize % 20)];
                let id = txn
                    .store_blob(
                        &data,
                        ContentType::OctetStream,
                        "blob",
                        StoreOptions::default(),
                    )
                    .unwrap();
                model.ids.insert(i, id);
                model.content.blobs.insert(i, data);
            }
            txn.commit().unwrap();
        }
        let txn = db.begin_write().unwrap();
        {
            let mut items = txn.open_table(ITEMS).unwrap();
            let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
            for key in (0..size).filter(|key| key % 9 != 5) {
                items.remove(key).unwrap();
                model.content.items.remove(&key);
            }
            for (key, value) in model.content.multimap.clone() {
                if (value / 700) % 9 != 5 {
                    multimap.remove(key, value).unwrap();
                    model.content.multimap.remove(&(key, value));
                }
            }
        }
        for i in (0..size / 20).filter(|i| i % 6 != 5) {
            assert!(txn.delete_blob(&model.ids[&i]).unwrap());
            model.content.blobs.remove(&i);
        }
        txn.commit().unwrap();
        model
    }

    /// One small transaction, as a program would do between the steps
    fn write(&mut self, db: &Database) {
        self.next += 1;
        let n = self.next;
        let txn = db.begin_write().unwrap();
        {
            let mut items = txn.open_table(ITEMS).unwrap();
            let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
            for key in [n * 37 % 2_000, n * 101 % 500, 10_000 + n % 50] {
                items.insert(key, item(key, n).as_slice()).unwrap();
                self.content.items.insert(key, item(key, n));
            }
            let removed = n * 53 % 3_000;
            items.remove(removed).unwrap();
            self.content.items.remove(&removed);
            let entry = (n % 3, 1_000_000 + n % 200);
            multimap.insert(entry.0, entry.1).unwrap();
            self.content.multimap.insert(entry);
            if let Some(entry) = self.content.multimap.iter().nth(n as usize % 300).copied() {
                multimap.remove(entry.0, entry.1).unwrap();
                self.content.multimap.remove(&entry);
            }
        }
        txn.commit().unwrap();
    }

    fn read(&self, txn: &ReadTransaction) -> Content {
        let mut content = Content::default();
        for entry in txn.open_table(ITEMS).unwrap().iter().unwrap() {
            let (key, value) = entry.unwrap();
            content.items.insert(key.value(), value.value().to_vec());
        }
        for entry in txn.open_multimap_table(MULTIMAP).unwrap().iter().unwrap() {
            let (key, values) = entry.unwrap();
            for value in values {
                content
                    .multimap
                    .insert((key.value(), value.unwrap().value()));
            }
        }
        for (i, id) in &self.ids {
            if let Some((data, _)) = txn.get_blob(id).unwrap() {
                content.blobs.insert(*i, data);
            }
        }
        content
    }

    fn check(&self, db: &Database) {
        assert!(self.read(&db.begin_read().unwrap()) == self.content);
    }
}

fn create(storage: impl StorageBackend, compress: bool) -> Database {
    create_with_region_size(storage, compress, 1024 * 1024)
}

fn create_with_region_size(storage: impl StorageBackend, compress: bool, size: u64) -> Database {
    let mut builder = Builder::new();
    builder.set_cache_size(1024 * 1024);
    builder.set_region_size(size);
    if compress {
        #[cfg(feature = "compression_lz4")]
        builder.set_compression(shodh_redb::CompressionConfig::Lz4);
    }
    builder.create_with_backend(storage).unwrap()
}

/// Shrinks a database in small steps while it is used, and compares the size with
/// what `compact` reaches.
fn shrink_while_in_use(compress: bool) {
    // Compressed, the same content has fewer pages
    let size = if compress { 4_500 } else { 3_000 };
    let storage = Counted::default();
    let mut db = create(storage.clone(), compress);
    let mut model = Model::new(&db, size);
    let before = storage.size();

    let compaction = db.start_compaction().unwrap();
    let mut readers: VecDeque<(ReadTransaction, Content)> = VecDeque::new();
    let mut steps = 0;
    let mut in_a_row = 0;
    let mut relocated = 0;
    loop {
        let progress = compaction.step_pages(24).unwrap();
        // Copying one page can take a few more, for the pages on the path to it
        assert!(progress.pages_examined <= 24 + 40, "{progress:?}");
        relocated += progress.pages_relocated;
        steps += 1;
        assert!(steps < 5_000, "does not end");
        if progress.complete {
            break;
        }
        // Readers overlap, and each sees its own snapshot
        if steps % 5 == 0 {
            if readers.len() == 3 || (steps >= 1_000 && !readers.is_empty()) {
                let (txn, content) = readers.pop_front().unwrap();
                assert!(model.read(&txn) == content);
            }
            if steps < 1_000 {
                readers.push_back((db.begin_read().unwrap(), model.content.clone()));
            }
        }
        if progress.blocked.is_some() {
            in_a_row += 1;
            assert!(in_a_row < 100, "{progress:?}");
        } else {
            in_a_row = 0;
        }
        if steps % 3 == 0 && steps < 1_000 {
            model.write(&db);
        }
    }
    drop(compaction);
    for (txn, content) in readers {
        assert!(model.read(&txn) == content);
    }
    model.check(&db);
    assert!(relocated > 100, "{relocated}");

    // The last transactions of the readers and writers are over
    db.start_compaction().unwrap().run().unwrap();
    model.check(&db);
    assert!(db.check_integrity().unwrap());
    let stepwise = storage.size();
    db.compact().unwrap();
    let exclusive = storage.size();
    println!("{before} -> {stepwise} in {steps} steps, {exclusive} with compact()");
    assert!(stepwise < before / 2, "{before} {stepwise}");
    assert!(
        stepwise <= exclusive + exclusive / 20 + 300_000,
        "{stepwise} {exclusive}"
    );
    model.check(&db);
}

#[test]
fn shrinks_while_in_use() {
    shrink_while_in_use(false);
}

#[test]
#[cfg(feature = "compression_lz4")]
fn shrinks_while_in_use_with_compression() {
    shrink_while_in_use(true);
}

/// Even a step that may do nothing gets ahead, also in a new handle every time.
#[test]
fn the_smallest_steps_reach_the_end() {
    let storage = Counted::default();
    let mut db = create(storage.clone(), false);
    let model = Model::new(&db, 400);
    let before = storage.size();
    let mut steps = 0;
    loop {
        let compaction = db.start_compaction().unwrap();
        let progress = if steps % 2 == 0 {
            compaction.step_pages(0).unwrap()
        } else {
            compaction.step_for(Duration::ZERO).unwrap()
        };
        assert!(progress.blocked.is_none());
        assert!(progress.pages_relocated <= 6, "{progress:?}");
        if progress.complete {
            break;
        }
        steps += 1;
        assert!(steps < 5_000, "does not end");
    }
    model.check(&db);
    assert!(
        storage.size() < before * 2 / 3,
        "{before} {}",
        storage.size()
    );
    assert!(db.check_integrity().unwrap());
}

#[test]
fn a_long_reader_blocks_only_the_release() {
    let storage = Counted::default();
    let mut db = create(storage.clone(), false);
    let mut model = Model::new(&db, 3_000);
    // Release what has been deleted, so that there is room to move pages
    for _ in 0..3 {
        db.begin_write().unwrap().commit().unwrap();
    }
    let reader = db.begin_read().unwrap();
    let snapshot = model.content.clone();
    model.write(&db);
    let before = storage.size();

    let compaction = db.start_compaction().unwrap();
    let mut relocated = 0;
    let blocker = loop {
        let progress = compaction.step_pages(100).unwrap();
        assert!(!progress.complete);
        relocated += progress.pages_relocated;
        if let Some(blocker) = progress.blocked {
            break blocker;
        }
    };
    assert!(
        matches!(blocker, CompactionBlocker::ReadTransaction { .. }),
        "{blocker:?}"
    );
    assert!(relocated > 100, "{relocated}");
    assert!(storage.size() <= before);
    // Trying again does not write anything
    storage.take();
    for _ in 0..50 {
        let progress = compaction.step_pages(100).unwrap();
        assert_eq!(progress.blocked, Some(blocker));
    }
    let usage = storage.take();
    assert_eq!((usage.written, usage.syncs), (0, 0));
    // Waits a moment, but not forever
    compaction.run().unwrap();
    assert!(model.read(&reader) == snapshot);

    drop(reader);
    while !compaction.step_pages(100).unwrap().complete {}
    drop(compaction);
    assert!(storage.size() < before / 2, "{before} {}", storage.size());
    model.check(&db);
    assert!(db.check_integrity().unwrap());
}

#[test]
fn history_snapshots_are_kept() {
    let storage = Counted::default();
    let mut db = Builder::new()
        .set_region_size(1024 * 1024)
        .set_history_retention(3)
        .create_with_backend(storage.clone())
        .unwrap();
    let mut model = Model::new(&db, 2_000);
    model.write(&db);
    let history: Vec<u64> = db
        .transaction_history()
        .unwrap()
        .iter()
        .map(|info| info.transaction_id)
        .collect();
    assert_eq!(history.len(), 3);
    let snapshots: Vec<_> = history
        .iter()
        .map(|id| db.begin_read_at(*id).unwrap())
        .map(|txn| txn.open_table(ITEMS).unwrap().len().unwrap())
        .collect();

    let compaction = db.start_compaction().unwrap();
    let blocker = loop {
        let progress = compaction.step().unwrap();
        assert!(!progress.complete);
        if progress.blocked.is_some() {
            break progress.blocked;
        }
    };
    let transaction_id = history.iter().copied().min().unwrap();
    assert_eq!(
        blocker,
        Some(CompactionBlocker::HistorySnapshot { transaction_id })
    );
    for (id, len) in history.iter().zip(snapshots) {
        let txn = db.begin_read_at(*id).unwrap();
        let table = txn.open_table(ITEMS).unwrap();
        assert_eq!(
            table.iter().unwrap().map(Result::unwrap).count() as u64,
            len
        );
    }

    // Later transactions replace the snapshots. First that releases what has been
    // deleted, which makes room to move pages, and then the old copies of these.
    let before = storage.size();
    for _ in 0..2 {
        for _ in 0..4 {
            model.write(&db);
        }
        while {
            let progress = compaction.step().unwrap();
            !progress.complete && progress.blocked.is_none()
        } {}
    }
    drop(compaction);
    assert!(storage.size() < before / 2, "{before} {}", storage.size());
    model.check(&db);
    assert!(db.check_integrity().unwrap());
}

#[test]
fn savepoints_block() {
    let storage = Counted::default();
    let mut db = create(storage.clone(), false);
    let mut model = Model::new(&db, 1_000);
    let compaction = db.start_compaction().unwrap();
    compaction.step_pages(20).unwrap();
    compaction.step_pages(20).unwrap();

    // Created between two steps
    let txn = db.begin_write().unwrap();
    let savepoint = txn.ephemeral_savepoint().unwrap();
    txn.commit().unwrap();
    let expected = model.content.clone();
    storage.take();
    assert_eq!(
        compaction.step_pages(20).unwrap().blocked,
        Some(CompactionBlocker::EphemeralSavepoint)
    );
    assert_eq!(storage.take().written, 0);
    assert!(matches!(
        compaction.run(),
        Err(CompactionError::EphemeralSavepointExists)
    ));
    model.write(&db);
    let mut txn = db.begin_write().unwrap();
    txn.restore_savepoint(&savepoint).unwrap();
    txn.commit().unwrap();
    drop(savepoint);
    model.content = expected;
    model.check(&db);

    let txn = db.begin_write().unwrap();
    let id = txn.persistent_savepoint().unwrap();
    txn.commit().unwrap();
    assert_eq!(
        compaction.step_pages(20).unwrap().blocked,
        Some(CompactionBlocker::PersistentSavepoint)
    );
    let txn = db.begin_write().unwrap();
    txn.delete_persistent_savepoint(id).unwrap();
    txn.commit().unwrap();

    while !compaction.step_pages(20).unwrap().complete {}
    drop(compaction);
    model.check(&db);
    assert!(db.check_integrity().unwrap());
}

const VERSIONED: TableDefinition<u64, &[u8]> = TableDefinition::new("versioned");
const ROWS: u64 = 200;

/// Reading, writing and compacting at the same time, in several threads.
#[test]
#[cfg(not(target_os = "wasi"))]
fn threads_read_and_write_during_the_steps() {
    const VERSIONS: u64 = 150;
    let storage = Counted::default();
    let mut db = sparse(storage.clone(), 4_000);
    let before = storage.size();
    let write_version = |db: &Database, version: u64| {
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(VERSIONED).unwrap();
            for row in 0..ROWS {
                table.insert(row, [version as u8; 1500].as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
    };
    write_version(&db, 0);

    let steps = AtomicU64::new(0);
    let snapshots = AtomicU64::new(0);
    let written = AtomicU64::new(0);
    let (relocated, mut waited) = std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                let mut last = 0;
                while written.load(Ordering::Acquire) < VERSIONS {
                    let txn = db.begin_read().unwrap();
                    let table = txn.open_table(VERSIONED).unwrap();
                    let version = table.get(0).unwrap().unwrap().value()[0];
                    assert!(version >= last, "{version} {last}");
                    last = version;
                    let mut rows = 0;
                    for entry in table.iter().unwrap() {
                        let (_, value) = entry.unwrap();
                        assert!(value.value() == [version; 1500], "mixed snapshot");
                        rows += 1;
                    }
                    assert_eq!(rows, ROWS);
                    snapshots.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        let writer = scope.spawn(|| {
            let mut waited = vec![];
            for version in 1..=VERSIONS {
                let begin = steps.load(Ordering::Acquire);
                let txn = db.begin_write().unwrap();
                // Before it ends, since that lets the next step begin
                waited.push(steps.load(Ordering::Acquire) - begin);
                drop(txn);
                write_version(&db, version);
                written.store(version, Ordering::Release);
            }
            waited
        });
        let compaction = db.start_compaction().unwrap();
        let mut relocated = 0;
        while !writer.is_finished() {
            relocated += compaction.step_pages(16).unwrap().pages_relocated;
            steps.fetch_add(1, Ordering::Release);
        }
        (relocated, writer.join().unwrap())
    });
    waited.sort_unstable();
    println!(
        "{relocated} pages in {steps:?} steps, {snapshots:?} snapshots, a writer waits for {} \
         steps, at most {}",
        waited[waited.len() / 2],
        waited[waited.len() - 1]
    );
    assert!(relocated > 100, "{relocated}");
    assert!(snapshots.into_inner() > 10);
    // The one that is running, and maybe another before the writer is in the queue
    assert!(waited[waited.len() * 3 / 4] <= 2, "{waited:?}");

    db.start_compaction().unwrap().run().unwrap();
    assert!(storage.size() < before / 2, "{before} {}", storage.size());
    let txn = db.begin_read().unwrap();
    let mut expected = (0..4_000u64).step_by(4);
    for entry in txn.open_table(ITEMS).unwrap().iter().unwrap() {
        let (key, value) = entry.unwrap();
        assert_eq!(Some(key.value()), expected.next());
        assert!(value.value() == [key.value() as u8; 3000]);
    }
    assert_eq!(expected.next(), None);
    drop(txn);
    assert!(db.check_integrity().unwrap());
}

/// Whether there was enough space for a transaction
fn fits(transaction: impl FnOnce() -> Result<(), shodh_redb::Error>) -> bool {
    match transaction() {
        Ok(()) => true,
        Err(shodh_redb::Error::OutOfSpace) => false,
        Err(error) => panic!("{error}"),
    }
}

/// On full storage a step must not fail, nor make the database unusable.
#[test]
fn full_storage_of_fixed_capacity() {
    let storage = Counted::default();
    storage.0.capacity.store(4 * 1024 * 1024, Ordering::Relaxed);
    let mut db = create(storage.clone(), false);
    let mut items = BTreeSet::new();
    for key in 0..10_000u64 {
        if !fits(|| {
            let txn = db.begin_write()?;
            txn.open_table(ITEMS)?
                .insert(key, [key as u8; 3000].as_slice())?;
            Ok(txn.commit()?)
        }) {
            break;
        }
        items.insert(key);
    }
    assert!(items.len() > 500, "{}", items.len());

    // Deleting does not release anything while there is a reader. Compaction does
    // not use the space that is kept for this.
    let free = || {
        let txn = db.begin_write().unwrap();
        let free = txn.stats().unwrap().free_pages();
        txn.abort().unwrap();
        free
    };
    let reader = db.begin_read().unwrap();
    let delete = |key: u64| {
        let txn = db.begin_write().unwrap();
        txn.open_table(ITEMS).unwrap().remove(key).unwrap();
        txn.commit().unwrap();
    };
    let compaction = db.start_compaction().unwrap();
    for key in 0..5 {
        delete(key);
        items.remove(&key);
        let before = free();
        for _ in 0..20 {
            compaction.step_pages(64).unwrap();
        }
        assert!(free() + 20 > before, "{} {before}", free());
    }
    let mut key = 5;
    while free() >= 12 {
        delete(key);
        items.remove(&key);
        key += 1;
        assert!(key < 500);
    }
    let blocked = compaction.step_pages(64).unwrap().blocked;
    assert!(
        matches!(blocked, Some(CompactionBlocker::ReadTransaction { .. })),
        "{blocked:?}"
    );
    drop(reader);
    let reader = db.begin_read().unwrap();
    // Now the pages can be released, even though the storage is as full as before
    let blocked = compaction.step_pages(64).unwrap().blocked;
    assert_eq!(blocked, None);
    assert!(free() > 30, "{}", free());
    drop(reader);

    // As soon as the reader is gone, everything works again
    for key in key..500 {
        delete(key);
        items.remove(&key);
    }
    let mut steps = 0;
    while !compaction.step_pages(64).unwrap().complete {
        steps += 1;
        assert!(steps < 1_000);
    }
    drop(compaction);
    let txn = db.begin_read().unwrap();
    let keys: BTreeSet<u64> = txn
        .open_table(ITEMS)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().0.value())
        .collect();
    assert_eq!(keys, items);
    drop(txn);
    assert!(
        storage.size() < (items.len() as u64 + 100) * 4096 + 200_000,
        "{} {}",
        storage.size(),
        items.len()
    );
    assert!(db.check_integrity().unwrap());
}

/// Commits that are not durable keep the pages of the last durable one in use.
#[test]
fn commits_without_durability() {
    let storage = Counted::default();
    let mut db = create(storage.clone(), false);
    let model = Model::new(&db, 2_000);
    let before = storage.size();
    let compaction = db.start_compaction().unwrap();
    let mut steps = 0;
    while !compaction.step_pages(50).unwrap().complete {
        steps += 1;
        assert!(steps < 5_000);
        if steps < 200 {
            let mut txn = db.begin_write().unwrap();
            txn.set_durability(Durability::None).unwrap();
            txn.open_table(TableDefinition::<u64, u64>::new("other"))
                .unwrap()
                .insert(steps, steps)
                .unwrap();
            txn.commit().unwrap();
        }
    }
    compaction.run().unwrap();
    drop(compaction);
    assert!(storage.size() < before / 2, "{before} {}", storage.size());
    model.check(&db);
    assert!(db.check_integrity().unwrap());
}

/// Copying a damaged page must not give it a valid checksum.
#[test]
fn damage_is_reported_and_not_copied() {
    let disk = Disk::new(vec![]);
    let db = create(disk.clone(), false);
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(ITEMS).unwrap();
        for key in 0..1_000u64 {
            table.insert(key, [key as u8; 3000].as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    txn.open_table(ITEMS)
        .unwrap()
        .retain(|key, _| key >= 900)
        .unwrap();
    txn.commit().unwrap();
    drop(db);

    let mut image = disk.after_power_cut(Loss::Nothing);
    let value = [950u64 as u8; 3000];
    let found: Vec<usize> = (0..image.len() / 512)
        .map(|i| i * 512)
        .filter(|i| image[*i..].starts_with(&value[..1000]))
        .collect();
    assert!(!found.is_empty());
    for offset in found {
        image[offset + 100] ^= 1;
    }
    let db = create(Disk::new(image), false);
    let compaction = db.start_compaction().unwrap();
    let error = loop {
        match compaction.step_pages(50) {
            Ok(progress) => assert!(!progress.complete, "not noticed"),
            Err(error) => break error,
        }
    };
    assert!(
        matches!(
            error,
            CompactionError::Storage(StorageError::PageCorrupted { .. })
        ),
        "{error:?}"
    );
    // The step was rolled back, so the rest can still be used
    let txn = db.begin_write().unwrap();
    txn.open_table(ITEMS)
        .unwrap()
        .insert(1, [1].as_slice())
        .unwrap();
    txn.commit().unwrap();
}

/// The same for `compact`. `needle` is what the damaged page contains, and `fill`
/// fills a database and deletes most of it, except for the end of the file.
fn compact_does_not_copy_damage(compress: bool, needle: &[u8], fill: impl FnOnce(&Database)) {
    // `compact` cuts off at most one region at a time
    let create = |disk| create_with_region_size(disk, compress, 64 * 1024 * 1024);
    let disk = Disk::new(vec![]);
    let db = create(disk.clone());
    fill(&db);
    drop(db);

    // Without damage this works, and moves the page
    let image = disk.after_power_cut(Loss::Nothing);
    let intact = Disk::new(image.clone());
    let mut db = create(intact.clone());
    assert!(db.compact().unwrap());
    drop(db);
    let compacted = intact.after_power_cut(Loss::Nothing).len();
    assert!(compacted < image.len() / 2, "{compacted} {}", image.len());

    let mut damaged = image;
    let found: Vec<usize> = (0..damaged.len() - needle.len())
        .filter(|i| damaged[*i..].starts_with(needle))
        .collect();
    assert!(!found.is_empty());
    for offset in &found {
        assert!(*offset > compacted, "{offset} {compacted}");
        damaged[offset + needle.len() / 2] ^= 1;
    }
    let mut needle = needle.to_vec();
    let middle = needle.len() / 2;
    needle[middle] ^= 1;
    let disk = Disk::new(damaged);
    let mut db = create(disk.clone());
    // Again and again, since the damage is still there
    for _ in 0..3 {
        let error = db.compact().unwrap_err();
        assert!(
            matches!(
                error,
                CompactionError::Storage(StorageError::PageCorrupted { .. })
            ),
            "{error:?}"
        );
    }
    let after = disk.after_power_cut(Loss::Nothing);
    for offset in found {
        assert!(after[offset..].starts_with(&needle), "moved or changed");
    }
    // The transaction was rolled back, so the rest can still be used
    let txn = db.begin_write().unwrap();
    txn.open_table(TableDefinition::<u64, u64>::new("other"))
        .unwrap()
        .insert(1, 1)
        .unwrap();
    txn.commit().unwrap();
}

/// A value that begins with bytes that cannot be compressed
fn recognizable(key: u64) -> Vec<u8> {
    let mut value: Vec<u8> = (1..=8u64)
        .flat_map(|i| {
            (key * 8 + i)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .to_le_bytes()
        })
        .collect();
    value.resize(3000, key as u8);
    value
}

fn fill_items(db: &Database) {
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(ITEMS).unwrap();
        for key in 0..2_000 {
            table.insert(key, recognizable(key).as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    txn.open_table(ITEMS)
        .unwrap()
        .retain(|key, _| key >= 1_800)
        .unwrap();
    txn.commit().unwrap();
}

fn fill_multimap(db: &Database) {
    let txn = db.begin_write().unwrap();
    {
        // What is deleted
        let mut table = txn.open_table(ITEMS).unwrap();
        for key in 0..400 {
            table.insert(key, recognizable(key).as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
        for value in 0..5_000 {
            table.insert(1, value).unwrap();
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    txn.delete_table(ITEMS).unwrap();
    txn.commit().unwrap();
}

#[test]
fn compact_reports_damage() {
    compact_does_not_copy_damage(false, &recognizable(1_900)[..64], fill_items);
}

#[test]
#[cfg(feature = "compression_lz4")]
fn compact_reports_damage_with_compression() {
    compact_does_not_copy_damage(true, &recognizable(1_900)[..64], fill_items);
}

#[test]
fn compact_reports_damage_in_a_multimap() {
    let values: Vec<u8> = (2_500..2_505u64).flat_map(u64::to_le_bytes).collect();
    compact_does_not_copy_damage(false, &values, fill_multimap);
}

#[test]
#[cfg(feature = "compression_lz4")]
fn compact_reports_damage_in_a_multimap_with_compression() {
    let values: Vec<u8> = (2_500..2_505u64).flat_map(u64::to_le_bytes).collect();
    compact_does_not_copy_damage(true, &values, fill_multimap);
}

/// Cuts the power at every operation of a compaction. It never changes the
/// content, so this must always be the same.
fn power_cuts(part: usize, parts: usize) {
    let disk = Disk::new(vec![]);
    let db = create(disk.clone(), false);
    let model = Model::new(&db, 600);
    let begin = disk.operations();
    let before = disk.after_power_cut(Loss::Nothing).len();
    let compaction = db.start_compaction().unwrap();
    let mut relocated = 0;
    let mut steps = 0;
    loop {
        let progress = compaction.step_pages(12).unwrap();
        relocated += progress.pages_relocated;
        steps += 1;
        if progress.complete {
            break;
        }
    }
    let end = disk.operations();
    let after = disk.after_power_cut(Loss::Nothing).len();
    println!("{relocated} pages, {steps} steps, {before} -> {after}, {begin}..{end}");
    assert!(relocated > 20 && steps > 5, "{relocated} {steps}");
    assert!(after < before, "{before} {after}");

    let mut cuts = disk.power_cuts();
    for cut in (begin..=end).filter(|cut| cut % parts == part) {
        cuts.advance_to(cut);
        for loss in [
            Loss::Nothing,
            Loss::Everything,
            Loss::Random(cut as u64 * 2),
            Loss::Random(cut as u64 * 2 + 1),
        ] {
            let context = format!("cut after {cut}, {loss:?}");
            let disk = Disk::new(cuts.image(loss));
            let mut db = create(disk.clone(), false);
            let content = model.read(&db.begin_read().unwrap());
            assert!(content == model.content, "{context}");
            assert!(db.check_integrity().unwrap(), "{context}: damaged");
            // It can be continued
            db.start_compaction().unwrap().run().unwrap();
            model.check(&db);
            assert!(db.check_integrity().unwrap(), "{context}: damaged later");
            let size = disk.after_power_cut(Loss::Nothing).len();
            assert!(size <= after + 200_000, "{context}: {after} {size}");
        }
    }
}

#[test]
fn power_cut_at_every_operation_1() {
    power_cuts(0, 2);
}

#[test]
fn power_cut_at_every_operation_2() {
    power_cuts(1, 2);
}

#[derive(Default)]
struct Observer {
    relocated: AtomicU64,
    total: AtomicU64,
}

struct Shared(Arc<Observer>);

impl DatabaseObserver for Shared {
    fn on_compaction_step(&self, progress: &CompactionProgress) {
        self.0
            .relocated
            .fetch_add(progress.pages_relocated, Ordering::Relaxed);
    }

    fn on_compaction_complete(&self, total: u64) {
        self.0.total.fetch_add(total, Ordering::Relaxed);
    }
}

#[test]
fn the_observer_gets_the_number_of_pages() {
    let observer = Arc::new(Observer::default());
    let db = Builder::new()
        .set_region_size(1024 * 1024)
        .set_observer(Shared(observer.clone()))
        .create_with_backend(Counted::default())
        .unwrap();
    let _model = Model::new(&db, 3_000);
    let compaction = db.start_compaction().unwrap();
    let mut relocated = 0;
    loop {
        let progress = compaction.step_pages(100).unwrap();
        relocated += progress.pages_relocated;
        if progress.complete {
            break;
        }
    }
    assert!(relocated > 100, "{relocated}");
    assert_eq!(observer.relocated.load(Ordering::Relaxed), relocated);
    assert_eq!(observer.total.load(Ordering::Relaxed), relocated);
    #[cfg(feature = "metrics")]
    assert_eq!(db.metrics().compaction_pages_relocated(), relocated);
}
