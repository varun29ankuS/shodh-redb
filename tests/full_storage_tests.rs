//! Storage of fixed capacity that is full, or becomes full during a commit.

// Each test program uses only a part of it
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BackendError, Builder, CdcConfig, CompactionBlocker, Database, Durability, Error,
    MultimapTableDefinition, ReadTransaction, ReadableDatabase, ReadableMultimapTable,
    ReadableTable, StorageBackend, TableDefinition,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

const ITEMS: TableDefinition<u64, &[u8]> = TableDefinition::new("items");
const MULTIMAP: MultimapTableDefinition<u64, u64> = MultimapTableDefinition::new("multimap");
const PAGE: u64 = 4096;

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

#[derive(Debug, Clone, Copy)]
struct Case {
    capacity: u64,
    reader: bool,
    durability: Durability,
    history: u64,
    cdc: bool,
    quick_repair: bool,
}

impl Case {
    fn open(&self, disk: &Disk) -> Database {
        let mut builder = Builder::new();
        builder.set_cache_size(1024 * 1024);
        builder.set_region_size(512 * 1024);
        builder.set_history_retention(self.history);
        if self.cdc {
            builder.set_cdc(CdcConfig {
                enabled: true,
                retention_max_txns: 3,
            });
        }
        builder
            .create_with_backend(Limited {
                disk: disk.clone(),
                capacity: self.capacity,
            })
            .unwrap()
    }

    /// Whether the transaction was committed. It may only fail because there is
    /// not enough space.
    fn write(
        &self,
        db: &Database,
        content: &mut Content,
        changes: &[Change],
        quick_repair: bool,
    ) -> bool {
        let mut changed = content.clone();
        let result = (|| {
            let mut txn = db.begin_write()?;
            txn.set_durability(self.durability)?;
            txn.set_quick_repair(quick_repair);
            for change in changes {
                changed.apply(&txn, change)?;
            }
            txn.commit()?;
            Ok::<(), Error>(())
        })();
        match result {
            Ok(()) => *content = changed,
            Err(Error::OutOfSpace) => return false,
            Err(error) => panic!("{self:?} {changes:?}: {error}"),
        }
        true
    }
}

#[derive(Debug, Clone, Copy)]
enum Change {
    Insert(u64, usize),
    Remove(u64),
    Relate(u64, u64),
    Unrelate(u64, u64),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Content {
    items: BTreeMap<u64, Vec<u8>>,
    multimap: BTreeSet<(u64, u64)>,
}

impl Content {
    fn apply(&mut self, txn: &shodh_redb::WriteTransaction, change: &Change) -> Result<(), Error> {
        match *change {
            Change::Insert(key, len) => {
                let value = vec![(key * 7) as u8; len];
                txn.open_table(ITEMS)?.insert(key, value.as_slice())?;
                self.items.insert(key, value);
            }
            Change::Remove(key) => {
                txn.open_table(ITEMS)?.remove(key)?;
                self.items.remove(&key);
            }
            Change::Relate(key, value) => {
                txn.open_multimap_table(MULTIMAP)?.insert(key, value)?;
                self.multimap.insert((key, value));
            }
            Change::Unrelate(key, value) => {
                txn.open_multimap_table(MULTIMAP)?.remove(key, value)?;
                self.multimap.remove(&(key, value));
            }
        }
        Ok(())
    }

    fn read(txn: &ReadTransaction) -> Self {
        let mut content = Self::default();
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
        content
    }

    fn check(&self, db: &Database, context: &dyn std::fmt::Debug) {
        assert!(
            Self::read(&db.begin_read().unwrap()) == *self,
            "wrong content: {context:?}"
        );
    }
}

/// Fills the storage. The multimap has a few large subtrees.
fn fill(case: &Case, db: &Database) -> Content {
    let mut content = Content::default();
    for part in 0..12 {
        let changes: Vec<_> = (0..100)
            .map(|i| Change::Relate(i % 3, i * 12 + part))
            .collect();
        assert!(case.write(db, &mut content, &changes, false));
    }
    // Most of it at once, to save time
    let mut key = 0;
    loop {
        let changes: Vec<_> = (key..key + 10)
            .map(|key| Change::Insert(key, 3000))
            .collect();
        if !case.write(db, &mut content, &changes, false) {
            break;
        }
        key += 10;
    }
    while case.write(db, &mut content, &[Change::Insert(key, 3000)], false) {
        key += 1;
    }
    assert!(key >= 10, "{case:?}: {key}");
    content
}

/// Changes the full storage until nothing fits anymore, and then empties it.
/// Returns how many transactions did not fit.
fn use_full_storage(case: Case, cut_power: bool) -> usize {
    let disk = Disk::new(vec![]);
    let mut db = case.open(&disk);
    let mut content = fill(&case, &db);
    let snapshot = content.clone();
    let reader = case.reader.then(|| db.begin_read().unwrap());
    let mut failed = 0;
    for i in 0..35u64 {
        let changes = match i % 5 {
            0 | 1 => vec![Change::Remove(i)],
            2 => (0..4).map(|j| Change::Remove(i * 3 + j)).collect(),
            3 => (0..5)
                .map(|j| Change::Unrelate((i + j) % 3, i * 11 + j))
                .collect(),
            _ => vec![Change::Relate(i % 3, 5_000 + i), Change::Insert(i, 100)],
        };
        let quick_repair = case.quick_repair && i % 2 == 0;
        if !case.write(&db, &mut content, &changes, quick_repair) {
            failed += 1;
            assert!(
                case.reader || case.history > 0 || i % 5 == 4,
                "{case:?}: cannot delete {changes:?}"
            );
            content.check(&db, &(case, i));
            if cut_power && failed <= 5 {
                for loss in [Loss::Nothing, Loss::Everything, Loss::Random(i)] {
                    let mut after = case.open(&Disk::new(disk.after_power_cut(loss)));
                    content.check(&after, &(case, i, loss));
                    assert!(after.check_integrity().unwrap(), "{case:?} {i} {loss:?}");
                }
            }
        }
    }
    if let Some(reader) = reader {
        assert!(Content::read(&reader) == snapshot, "{case:?}");
        drop(reader);
        if case.capacity / PAGE % 2 == 0 {
            // It is still full, so the allocator state may not fit
            drop(db);
            db = case.open(&disk);
            content.check(&db, &case);
            assert!(db.check_integrity().unwrap(), "{case:?}");
        }
    }

    // Without a reader, everything can be deleted
    let keys: Vec<_> = content.items.keys().copied().collect();
    let (one_by_one, together) = keys.split_at(keys.len().min(30));
    for keys in one_by_one.chunks(1).chain(together.chunks(10)) {
        let changes: Vec<_> = keys.iter().map(|key| Change::Remove(*key)).collect();
        assert!(
            case.write(&db, &mut content, &changes, false),
            "{case:?}: cannot delete {keys:?}"
        );
    }
    content.check(&db, &case);
    let empty = content.clone();
    let mut inserted = 0;
    for key in 0..30 {
        inserted += u64::from(case.write(&db, &mut content, &[Change::Insert(key, 3000)], false));
    }
    assert_eq!(inserted, 30, "{case:?}");
    content.check(&db, &case);
    for key in 0..30 {
        assert!(case.write(&db, &mut content, &[Change::Remove(key)], false));
    }
    assert!(content == empty);
    assert!(db.check_integrity().unwrap(), "{case:?}");
    let txn = db.begin_write().unwrap();
    txn.commit().unwrap();
    drop(db);
    let mut db = case.open(&Disk::new(disk.after_power_cut(Loss::Nothing)));
    content.check(&db, &case);
    assert!(db.check_integrity().unwrap(), "{case:?}");
    failed
}

fn over_many_capacities(durability: Durability, reader: bool) {
    let mut failed = 0;
    for extra in 0..16 {
        // Only durable commits can use quick repair
        let variant = match extra % 3 {
            0 => (2, false, false),
            1 => (0, true, false),
            _ => (0, false, matches!(durability, Durability::Immediate)),
        };
        for (history, cdc, quick_repair) in [(0, false, false), variant] {
            failed += use_full_storage(
                Case {
                    capacity: 1024 * 1024 + extra * PAGE,
                    reader,
                    durability,
                    history,
                    cdc,
                    quick_repair,
                },
                false,
            );
        }
    }
    println!("{durability:?}, reader {reader}: {failed} did not fit");
    assert!(!reader || failed > 0);
}

#[test]
fn durable_without_reader() {
    over_many_capacities(Durability::Immediate, false);
}

#[test]
fn durable_with_reader() {
    over_many_capacities(Durability::Immediate, true);
}

#[test]
fn not_durable_without_reader() {
    over_many_capacities(Durability::None, false);
}

#[test]
fn not_durable_with_reader() {
    over_many_capacities(Durability::None, true);
}

/// A commit that does not fit has already reused pages that were free.
#[test]
fn power_cut_after_a_commit_that_does_not_fit() {
    let mut failed = 0;
    for extra in 0..4 {
        failed += use_full_storage(
            Case {
                capacity: 1024 * 1024 + extra * PAGE,
                reader: true,
                durability: Durability::Immediate,
                history: 0,
                cdc: extra % 2 == 1,
                quick_repair: false,
            },
            true,
        );
    }
    assert!(failed > 0);
}

/// The change records are only written during the commit, after the inserts have
/// checked how much space is left. Deleting must work even with what they leave.
#[test]
fn change_records_leave_space_for_deleting() {
    let case = Case {
        capacity: 1024 * 1024,
        reader: false,
        durability: Durability::Immediate,
        history: 0,
        cdc: true,
        quick_repair: false,
    };
    // With so many inserts in each transaction, almost no page remains
    for count in [61, 60, 59, 58, 57, 29, 28] {
        let db = case.open(&Disk::new(vec![]));
        let free_pages = || {
            let txn = db.begin_write().unwrap();
            let free = txn.stats().unwrap().free_pages();
            txn.abort().unwrap();
            free
        };
        let mut content = Content::default();
        let mut key = 0;
        let mut attempts = 0;
        while free_pages() > 12 {
            let changes: Vec<_> = (key..key + count)
                .map(|key| Change::Insert(key, 3000))
                .collect();
            if case.write(&db, &mut content, &changes, false) {
                key += count;
            }
            attempts += 1;
            assert!(attempts < 12, "{count}: never full");
        }
        let keys: Vec<_> = content.items.keys().copied().collect();
        for key in keys {
            assert!(
                case.write(&db, &mut content, &[Change::Remove(key)], false),
                "{count}: cannot delete {key}"
            );
        }
        // `check` needs both tables
        assert!(case.write(&db, &mut content, &[Change::Relate(1, 1)], false));
        content.check(&db, &count);
    }
}

/// Blobs leave the space that is needed for deleting, like rows of tables.
#[test]
fn blobs_leave_space_for_deleting() {
    use shodh_redb::{ContentType, StorageError, StoreOptions};
    for (streamed, len) in [
        (false, 1_000),
        (true, 1_000),
        (false, 3_000),
        (true, 3_000),
        (false, 100_000),
        (true, 100_000),
    ] {
        let case = Case {
            capacity: 256 * PAGE,
            reader: false,
            durability: Durability::Immediate,
            history: 0,
            cdc: false,
            quick_repair: false,
        };
        let db = case.open(&Disk::new(vec![]));
        let kind = ContentType::OctetStream;
        let store = |i: usize| -> Result<_, Error> {
            let data = vec![i as u8; len];
            let txn = db.begin_write()?;
            let options = StoreOptions::default();
            let blob = if streamed {
                let mut writer = txn.blob_writer(kind, "", options)?;
                writer.write(&data)?;
                writer.finish()?
            } else {
                txn.store_blob(&data, kind, "", options)?
            };
            txn.commit()?;
            Ok(blob)
        };
        for _ in 0..2 {
            let mut blobs = vec![];
            loop {
                match store(blobs.len()) {
                    Ok(blob) => blobs.push(blob),
                    Err(Error::OutOfSpace) => break,
                    Err(error) => panic!("{error}"),
                }
            }
            assert!(blobs.len() > 2, "{}", blobs.len());
            // Until it ends, deleting frees nothing
            let mut reader = Some(db.begin_read().unwrap());
            for (i, blob) in blobs.into_iter().enumerate() {
                if i == 2 {
                    reader = None;
                }
                let txn = db.begin_write().unwrap();
                let deleted: Result<bool, StorageError> = txn.delete_blob(&blob);
                assert!(deleted.unwrap());
                txn.commit().unwrap();
            }
            drop(reader);
        }
    }
}

/// The change records of a whole table need space. If there is too little, rows can still be
/// deleted a few at a time.
#[test]
fn change_records_of_whole_tables() {
    const OTHER: TableDefinition<u64, &[u8]> = TableDefinition::new("other");
    let (mut fitted, mut failed) = (0, 0);
    for pages in [128, 200, 256, 400] {
        for rename in [false, true] {
            let case = Case {
                capacity: pages * PAGE,
                reader: false,
                durability: Durability::Immediate,
                history: 0,
                cdc: true,
                quick_repair: false,
            };
            let disk = Disk::new(vec![]);
            let db = case.open(&disk);
            let mut content = fill(&case, &db);
            loop {
                let txn = db.begin_write().unwrap();
                let changed = if rename {
                    txn.rename_table(ITEMS, OTHER)
                } else {
                    txn.delete_table(ITEMS).map(|_| ())
                };
                let result = changed
                    .map_err(Error::from)
                    .and_then(|()| txn.commit().map_err(Error::from));
                match result {
                    Ok(()) => break,
                    Err(Error::OutOfSpace) => failed += 1,
                    Err(error) => panic!("{case:?}: {error}"),
                }
                content.check(&db, &case);
                for _ in 0..2 {
                    let key = *content.items.keys().next().unwrap();
                    let changes = [Change::Remove(key)];
                    assert!(case.write(&db, &mut content, &changes, false), "{case:?}");
                }
            }
            fitted += content.items.len();
            let mut db = case.open(&Disk::new(disk.after_power_cut(Loss::Nothing)));
            assert!(db.check_integrity().unwrap());
            let txn = db.begin_read().unwrap();
            assert!(txn.open_table(ITEMS).is_err());
            if rename {
                let table = txn.open_table(OTHER).unwrap();
                let rows: BTreeMap<_, _> = (table.iter().unwrap())
                    .map(|row| row.unwrap())
                    .map(|(key, value)| (key.value(), value.value().to_vec()))
                    .collect();
                assert!(rows == content.items);
            }
        }
    }
    assert!(failed > 0 && fitted > 0, "{failed} {fitted}");
}

/// Pages that commits without durability have replaced while there was a reader
/// must be released after a durable commit, too.
#[test]
fn mixed_durability_loses_no_pages() {
    let mut case = Case {
        capacity: 1024 * 1024,
        reader: true,
        durability: Durability::None,
        history: 0,
        cdc: false,
        quick_repair: false,
    };
    let db = case.open(&Disk::new(vec![]));
    let mut content = Content::default();
    let mut allocated = vec![];
    for round in 0..40 {
        let reader = db.begin_read().unwrap();
        for i in 0..6 {
            case.durability = if i % 3 == 2 {
                Durability::Immediate
            } else {
                Durability::None
            };
            let changes = [Change::Insert(i, 3000), Change::Relate(1, i)];
            let quick_repair = round % 2 == 1 && i == 5;
            assert!(case.write(&db, &mut content, &changes, quick_repair));
        }
        drop(reader);
        case.durability = Durability::Immediate;
        for _ in 0..4 {
            assert!(case.write(&db, &mut content, &[Change::Insert(0, 3000)], false));
        }
        let txn = db.begin_write().unwrap();
        allocated.push(txn.stats().unwrap().allocated_pages());
        txn.abort().unwrap();
    }
    content.check(&db, &case);
    assert_eq!(allocated[5], allocated[39], "{allocated:?}");
}

/// Compaction can go on after one of its commits did not fit.
#[test]
fn compaction_on_full_storage() {
    let mut full = 0;
    for extra in 0..8 {
        let case = Case {
            capacity: 1024 * 1024 + extra * PAGE,
            reader: true,
            durability: Durability::None,
            history: 0,
            cdc: false,
            quick_repair: false,
        };
        let disk = Disk::new(vec![]);
        let mut db = case.open(&disk);
        let mut content = fill(&case, &db);
        let reader = db.begin_read().unwrap();
        let compaction = db.start_compaction().unwrap();
        for key in 0..60 {
            case.write(&db, &mut content, &[Change::Remove(key)], false);
            let blocked = compaction.step_pages(16).unwrap().blocked;
            full += usize::from(matches!(blocked, Some(CompactionBlocker::StorageFull)));
            content.check(&db, &(case, key));
        }
        drop(reader);
        let mut steps = 0;
        loop {
            let progress = compaction.step_pages(16).unwrap();
            if progress.complete {
                break;
            }
            assert!(progress.blocked.is_none(), "{case:?} {progress:?}");
            steps += 1;
            assert!(steps < 1_000, "{case:?}");
        }
        drop(compaction);
        content.check(&db, &case);
        for key in 0..150 {
            assert!(case.write(&db, &mut content, &[Change::Remove(key)], false));
        }
        let compaction = db.start_compaction().unwrap();
        compaction.run().unwrap();
        drop(compaction);
        assert!(disk.len().unwrap() < case.capacity / 2, "{case:?}");
        content.check(&db, &case);
        assert!(db.check_integrity().unwrap(), "{case:?}");
    }
    println!("{full} steps did not fit");
    assert!(full > 0);
}

/// Commits within a loss window can become durable even if there is no free page,
/// and the window knows about it, whatever has made them durable.
#[test]
fn a_loss_window_on_full_storage() {
    let mut without_space = 0;
    for extra in 0..12 {
        let case = Case {
            capacity: (260 + extra) * PAGE,
            reader: true,
            durability: Durability::Immediate,
            history: if extra % 3 == 2 { 2 } else { 0 },
            cdc: false,
            quick_repair: false,
        };
        let disk = Disk::new(vec![]);
        let mut builder = Builder::new();
        // The time stands still, so commits only become durable when asked for
        let db = builder
            .set_cache_size(1024 * 1024)
            .set_region_size(512 * 1024)
            .set_history_retention(case.history)
            .set_max_loss_window_with_clock(Duration::from_secs(1), || Duration::ZERO)
            .create_with_backend(Limited {
                disk: disk.clone(),
                capacity: case.capacity,
            })
            .unwrap();
        let pending = || db.loss_window_status().unwrap().pending_commits;
        let mut content = fill(&case, &db);
        // Asking for `Immediate` would sync each commit in spite of the window
        let case = Case {
            durability: Durability::None,
            ..case
        };
        let snapshot = content.clone();
        // It keeps all pages in use that are replaced from now on
        let reader = db.begin_read().unwrap();
        let mut failed = 0;
        for i in 0..40 {
            let before = pending();
            if case.write(&db, &mut content, &[Change::Remove(i)], false) {
                assert!(pending() > 0, "{case:?} {i}");
            } else {
                failed += 1;
                assert!(pending() <= before, "{case:?} {i}");
            }
            if i % 7 == 0 || failed == 1 {
                db.make_durable().unwrap();
                assert_eq!(pending(), 0);
                assert!(!db.make_durable().unwrap());
                let mut after = case.open(&Disk::new(disk.after_power_cut(Loss::Everything)));
                content.check(&after, &(case, i));
                assert!(after.check_integrity().unwrap(), "{case:?} {i}");
            }
        }
        without_space += failed;
        assert!(Content::read(&reader) == snapshot, "{case:?}");
        drop(reader);

        // Compaction steps are always durable
        for key in 0..content.items.len() as u64 {
            // History snapshots may have to go first
            let done = (0..2).any(|_| case.write(&db, &mut content, &[Change::Remove(key)], false));
            assert!(done, "{case:?} {key}");
        }
        assert!(pending() > 0);
        let compaction = db.start_compaction().unwrap();
        assert!(!compaction.step().unwrap().complete);
        assert_eq!(pending(), 0, "{case:?}");
        compaction.run().unwrap();
        drop(compaction);
        content.check(&db, &case);
        let mut after = case.open(&Disk::new(disk.after_power_cut(Loss::Everything)));
        content.check(&after, &case);
        assert!(after.check_integrity().unwrap(), "{case:?}");
    }
    assert!(without_space > 0);
}

/// Old pages that history snapshots or a persistent savepoint keep can be released
/// even after deleting has used all the space that it may.
#[test]
fn full_storage_is_never_stuck() {
    let mut failed = 0;
    for extra in 0..6 {
        for (history, savepoint) in [(1, false), (2, false), (9, false), (0, true), (3, true)] {
            for durability in [Durability::Immediate, Durability::None] {
                let case = Case {
                    capacity: (260 + extra) * PAGE,
                    reader: extra % 2 == 0,
                    durability,
                    history,
                    cdc: false,
                    quick_repair: false,
                };
                let disk = Disk::new(vec![]);
                let mut db = case.open(&disk);
                let mut content = Content::default();
                assert!(case.write(&db, &mut content, &[Change::Insert(0, 3000)], false));
                assert!(case.write(&db, &mut content, &[Change::Relate(0, 0)], false));
                let savepoint = savepoint.then(|| {
                    let txn = db.begin_write().unwrap();
                    let id = txn.persistent_savepoint().unwrap();
                    txn.commit().unwrap();
                    id
                });
                let mut key = 1;
                while case.write(&db, &mut content, &[Change::Insert(key, 3000)], false) {
                    key += 1;
                }
                let reader = case.reader.then(|| db.begin_read().unwrap());
                // Uses as much as it can. While there is a reader, that is all.
                for _ in 0..3 {
                    for key in 1..key {
                        let change = Change::Remove(key);
                        failed += usize::from(!case.write(&db, &mut content, &[change], false));
                    }
                }
                drop(reader);
                if extra % 3 == 0 {
                    drop(db);
                    db = case.open(&disk);
                    content = Content::read(&db.begin_read().unwrap());
                }
                if let Some(id) = savepoint {
                    let txn = db.begin_write().unwrap();
                    assert!(txn.delete_persistent_savepoint(id).unwrap());
                    txn.commit()
                        .unwrap_or_else(|error| panic!("{case:?}: {error}"));
                }
                for key in 0..key {
                    let change = Change::Remove(key);
                    let done = (0..2).any(|_| case.write(&db, &mut content, &[change], false));
                    assert!(done, "{case:?} {key}");
                }
                content.check(&db, &case);
                // There is space for new data, and for snapshots of it
                for key in 0..30 {
                    let change = Change::Insert(key, 3000);
                    let done = (0..2).any(|_| case.write(&db, &mut content, &[change], false));
                    assert!(done, "{case:?} {key}");
                }
                content.check(&db, &case);
                assert!(db.check_integrity().unwrap(), "{case:?}");
            }
        }
    }
    assert!(failed > 0);
}
