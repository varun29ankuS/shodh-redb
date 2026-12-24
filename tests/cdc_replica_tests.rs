//! Change data capture records everything: a copy that applies the change records always
//! has the same content as the database.

use shodh_redb::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const NAMES: [&str; 3] = ["a", "b", "c"];
type Definition<'a> = TableDefinition<'a, u64, &'static [u8]>;
type MultimapDefinition<'a> = MultimapTableDefinition<'a, u64, &'static [u8]>;
const TTL: TtlTableDefinition<u64, &[u8]> = TtlTableDefinition::new("ttl");
type Rows = BTreeMap<Vec<u8>, Vec<u8>>;
type MultimapRows = BTreeSet<(Vec<u8>, Vec<u8>)>;

fn builder(retention: u64) -> Builder {
    let mut builder = Database::builder();
    builder.set_cdc(CdcConfig {
        enabled: true,
        retention_max_txns: retention,
    });
    builder
}

fn create(builder: &Builder) -> Database {
    builder
        .create_with_backend(backends::InMemoryBackend::new())
        .unwrap()
}

struct Random(u64);

impl Random {
    fn below(&mut self, end: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) % end
    }

    /// Small ones, ones that can be compressed, and ones that need pages of their own
    fn value(&mut self) -> Vec<u8> {
        let len = [0, 3, 40, 300, 6000][self.below(5) as usize];
        let byte = self.below(256) as u8;
        let mut value = vec![byte; len];
        for _ in 0..len / 50 {
            let at = self.below(len as u64) as usize;
            value[at] = self.below(256) as u8;
        }
        value
    }
}

/// Applies change records, and checks that each fits to the content.
#[derive(Default, Clone, PartialEq, Debug)]
struct Replica {
    tables: BTreeMap<String, Rows>,
    multimaps: BTreeMap<String, MultimapRows>,
    position: u64,
}

impl Replica {
    fn update(&mut self, db: &Database) {
        let txn = db.begin_read().unwrap();
        for change in txn.read_cdc_since(self.position).unwrap() {
            self.position = change.transaction_id;
            let (key, old, new) = (change.key, change.old_value, change.new_value);
            if let Some(name) = change.table_name.strip_prefix("multimap ") {
                let rows = self.multimaps.entry(name.to_string()).or_default();
                match change.op {
                    ChangeOp::Insert => assert!(old.is_none() && rows.insert((key, new.unwrap()))),
                    ChangeOp::Delete => {
                        assert!(new.is_none() && rows.remove(&(key, old.unwrap())));
                    }
                    other => panic!("{other:?}"),
                }
                continue;
            }
            let rows = self.tables.entry(change.table_name).or_default();
            match change.op {
                ChangeOp::Insert => {
                    assert!(old.is_none() && rows.insert(key, new.unwrap()).is_none());
                }
                ChangeOp::Update => assert_eq!(rows.insert(key, new.unwrap()), Some(old.unwrap())),
                ChangeOp::Delete => assert_eq!(rows.remove(&key), Some(old.unwrap())),
                other => panic!("{other:?}"),
            }
        }
        self.tables.retain(|_, rows| !rows.is_empty());
        self.multimaps.retain(|_, rows| !rows.is_empty());
    }

    fn check(&mut self, db: &Database) {
        self.update(db);
        let txn = db.begin_read().unwrap();
        let (mut tables, mut multimaps) = (BTreeMap::new(), BTreeMap::new());
        for table in txn.list_tables().unwrap() {
            let name = table.name().to_string();
            // Also TTL tables, whose values have their time of expiry
            let table = txn.open_untyped_table(table).unwrap();
            let rows: Rows = (table.iter_raw().unwrap())
                .map(|row| {
                    let row = row.unwrap();
                    (row.key().to_vec(), row.value().to_vec())
                })
                .collect();
            if !rows.is_empty() {
                tables.insert(name, rows);
            }
        }
        for table in txn.list_multimap_tables().unwrap() {
            let name = table.name().to_string();
            let table = txn
                .open_multimap_table(MultimapDefinition::new(&name))
                .unwrap();
            let mut rows = MultimapRows::new();
            for row in table.iter().unwrap() {
                let (key, values) = row.unwrap();
                for value in values {
                    let value = value.unwrap().value().to_vec();
                    rows.insert((key.value().to_le_bytes().to_vec(), value));
                }
            }
            if !rows.is_empty() {
                multimaps.insert(name.strip_prefix("multimap ").unwrap().to_string(), rows);
            }
        }
        assert!(self.tables == tables, "a table is different");
        assert!(self.multimaps == multimaps, "a multimap is different");
    }
}

fn change_table(table: &mut Table<u64, &'static [u8]>, random: &mut Random) {
    let key = random.below(60);
    let value = random.value();
    match random.below(13) {
        0..=3 => drop(table.insert(key, value.as_slice()).unwrap()),
        4 => drop(table.remove(key).unwrap()),
        5 => drop(table.pop_first().unwrap()),
        6 => drop(table.pop_last().unwrap()),
        7 => {
            if let Some(mut guard) = table.get_mut(key).unwrap() {
                // Also more than once, and not at all
                for _ in 0..random.below(3) {
                    guard.insert(random.value().as_slice()).unwrap();
                }
            }
        }
        8 => {
            let mut guard = table.insert_reserve(key, value.len()).unwrap();
            guard.as_mut().copy_from_slice(&value);
        }
        9 => table.retain(|key, _| key % 7 != 3).unwrap(),
        10 => drop(table.drain(key..key + 5).unwrap()),
        11 => {
            // Not all of it, and from both ends
            let mut rows = table.extract_if(|key, _| key % 3 == 0).unwrap();
            for _ in 0..random.below(3) {
                rows.next().transpose().unwrap();
                rows.next_back().transpose().unwrap();
            }
        }
        _ => table.merge(key, &value, &BytesAppend).unwrap(),
    }
}

fn change_ttl_table(table: &mut TtlTable<u64, &'static [u8]>, random: &mut Random) {
    let key = random.below(30);
    let value = random.value();
    match random.below(6) {
        0 | 1 => drop(table.insert(key, value.as_slice()).unwrap()),
        2 | 3 => {
            // Some have expired at once
            let ttl = Duration::from_millis(random.below(2) * 1_000_000);
            table.insert_with_ttl(key, value.as_slice(), ttl).unwrap();
        }
        4 => drop(table.remove(key).unwrap()),
        _ => drop(table.purge_expired().unwrap()),
    }
}

fn change_multimap(table: &mut MultimapTable<u64, &'static [u8]>, random: &mut Random) {
    let key = random.below(8);
    match random.below(8) {
        // Enough for values in a tree of their own
        0..=3 => {
            for _ in 0..random.below(60) {
                let value = random.below(500).to_string().repeat(20);
                table.insert(key, value.as_bytes()).unwrap();
            }
        }
        4 | 5 => {
            for i in 0..100 {
                let value = i.to_string().repeat(20);
                table.remove(key, value.as_bytes()).unwrap();
            }
        }
        6 => drop(table.remove_all(key).unwrap()),
        _ => drop(table.drain(key..key + 2).unwrap()),
    }
}

/// Everything that a transaction can do with tables, in a random order.
fn random_changes(builder: &Builder, seed: u64, rounds: usize) {
    let db = create(builder);
    let mut random = Random(seed);
    let mut replica = Replica::default();
    let mut savepoints: Vec<Savepoint> = vec![];
    // How often each of the changes of whole tables happened
    let mut done = [0; 4];
    for _ in 0..rounds {
        let mut txn = db.begin_write().unwrap();
        match random.below(10) {
            0 => savepoints.push(txn.ephemeral_savepoint().unwrap()),
            1 => {
                txn.persistent_savepoint().unwrap();
            }
            _ => {}
        }
        for _ in 0..random.below(6) {
            let name = NAMES[random.below(3) as usize];
            let other = NAMES[random.below(3) as usize];
            let (multimap, other_multimap) =
                (format!("multimap {name}"), format!("multimap {other}"));
            match random.below(20) {
                0 => done[0] += i32::from(txn.delete_table(Definition::new(name)).unwrap()),
                1 => {
                    let table = MultimapDefinition::new(&multimap);
                    done[1] += i32::from(txn.delete_multimap_table(table).unwrap());
                }
                2 => {
                    // It fails if there is no such table, or already one with the new name
                    let (from, to) = (Definition::new(name), Definition::new(other));
                    done[2] += i32::from(txn.rename_table(from, to).is_ok());
                    let from = MultimapDefinition::new(&multimap);
                    let to = MultimapDefinition::new(&other_multimap);
                    done[2] += i32::from(txn.rename_multimap_table(from, to).is_ok());
                }
                3 => {
                    if let Some(id) = txn.list_persistent_savepoints().unwrap().last() {
                        let savepoint = txn.get_persistent_savepoint(id).unwrap();
                        done[3] += i32::from(txn.restore_savepoint(&savepoint).is_ok());
                    }
                }
                4 => {
                    if let Some(savepoint) = savepoints.pop() {
                        done[3] += i32::from(txn.restore_savepoint(&savepoint).is_ok());
                    }
                }
                5 => {
                    let mut table = txn.open_ttl_table(TTL).unwrap();
                    for _ in 0..random.below(20) {
                        change_ttl_table(&mut table, &mut random);
                    }
                }
                6..=9 => {
                    let mut table = txn
                        .open_multimap_table(MultimapDefinition::new(&multimap))
                        .unwrap();
                    change_multimap(&mut table, &mut random);
                }
                _ => {
                    let mut table = txn.open_table(Definition::new(name)).unwrap();
                    for _ in 0..random.below(20) {
                        change_table(&mut table, &mut random);
                    }
                }
            }
        }
        if random.below(8) == 0 {
            txn.abort().unwrap();
        } else {
            txn.commit().unwrap();
        }
        replica.check(&db);
    }
    assert!(done.iter().all(|x| *x > 0), "{done:?}");
}

#[test]
fn random_changes_plain() {
    for seed in 1..4 {
        random_changes(&builder(0), seed * 7919, 250);
    }
}

#[cfg(feature = "compression_lz4")]
#[test]
fn random_changes_compressed() {
    let mut builder = builder(0);
    builder.set_compression(CompressionConfig::Lz4);
    for seed in 1..4 {
        random_changes(&builder, seed * 104_729, 250);
    }
}

/// The types of a table with the same name can change, also between fixed and variable sizes.
#[test]
fn restore_other_types() {
    const NUMBERS: TableDefinition<u32, u32> = TableDefinition::new("x");
    const TEXTS: TableDefinition<&str, &str> = TableDefinition::new("x");
    const VALUES: MultimapTableDefinition<u32, u32> = MultimapTableDefinition::new("x");
    let db = create(&builder(0));
    let txn = db.begin_write().unwrap();
    txn.open_table(NUMBERS).unwrap().insert(1, 2).unwrap();
    txn.commit().unwrap();

    for multimap in [false, true] {
        let txn = db.begin_write().unwrap();
        let savepoint = txn.ephemeral_savepoint().unwrap();
        txn.delete_table(NUMBERS).unwrap();
        if multimap {
            let mut table = txn.open_multimap_table(VALUES).unwrap();
            table.insert(5, 6).unwrap();
        } else {
            txn.open_table(TEXTS).unwrap().insert("k", "v").unwrap();
        }
        txn.commit().unwrap();
        let position = (db.begin_read().unwrap())
            .latest_cdc_transaction_id()
            .unwrap()
            .unwrap();
        let mut txn = db.begin_write().unwrap();
        txn.restore_savepoint(&savepoint).unwrap();
        txn.commit().unwrap();

        let changes = db.begin_read().unwrap().read_cdc_since(position).unwrap();
        let changes: Vec<_> = (changes.into_iter())
            .map(|x| (x.op, x.key, x.old_value, x.new_value))
            .collect();
        let bytes = |x: u32| x.to_le_bytes().to_vec();
        let deleted = if multimap {
            (ChangeOp::Delete, bytes(5), Some(bytes(6)), None)
        } else {
            (ChangeOp::Delete, b"k".to_vec(), Some(b"v".to_vec()), None)
        };
        let inserted = (ChangeOp::Insert, bytes(1), None, Some(bytes(2)));
        assert_eq!(changes, [deleted, inserted]);
    }
}

#[derive(Debug)]
struct CountReads {
    inner: backends::InMemoryBackend,
    bytes: Arc<AtomicU64>,
}

impl StorageBackend for CountReads {
    fn len(&self) -> Result<u64, BackendError> {
        self.inner.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.bytes.fetch_add(out.len() as u64, Ordering::Relaxed);
        self.inner.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.inner.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(offset, data)
    }
}

/// Restoring a savepoint reads what is different, not everything.
#[test]
fn restore_reads_only_changes() {
    let bytes = Arc::new(AtomicU64::new(0));
    let db = builder(0)
        // Next to nothing stays in the cache
        .set_cache_size(64 * 1024)
        .create_with_backend(CountReads {
            inner: backends::InMemoryBackend::new(),
            bytes: bytes.clone(),
        })
        .unwrap();
    let (table, multimap) = (Definition::new("a"), MultimapDefinition::new("multimap a"));
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(table).unwrap();
        let mut multimap = txn.open_multimap_table(multimap).unwrap();
        for i in 0..20_000u64 {
            table.insert(i, [1; 100].as_slice()).unwrap();
            let value = [i.to_le_bytes(); 10].concat();
            multimap.insert(i % 2, value.as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    let mut replica = Replica::default();
    replica.check(&db);

    let txn = db.begin_write().unwrap();
    let savepoint = txn.ephemeral_savepoint().unwrap();
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(table).unwrap();
        table.insert(10_000, [2; 100].as_slice()).unwrap();
        let mut multimap = txn.open_multimap_table(multimap).unwrap();
        multimap.insert(1, b"new".as_slice()).unwrap();
    }
    txn.commit().unwrap();
    let mut txn = db.begin_write().unwrap();
    bytes.store(0, Ordering::Relaxed);
    txn.restore_savepoint(&savepoint).unwrap();
    let read = bytes.load(Ordering::Relaxed);
    txn.commit().unwrap();
    let before = replica.position;
    replica.check(&db);
    let changes = db.begin_read().unwrap().read_cdc_since(before).unwrap();
    assert_eq!(changes.len(), 4);
    // The tables have about 4 MB
    assert!(read < 400_000, "{read}");
}

/// Transactions without changes also have numbers. They are not mistaken for removed ones.
#[test]
fn position_between_changes() {
    let insert = |db: &Database, key: u64| {
        let txn = db.begin_write().unwrap();
        let mut table = txn.open_table(Definition::new("a")).unwrap();
        table.insert(key, [].as_slice()).unwrap();
        drop(table);
        txn.commit().unwrap();
    };
    let nothing = |db: &Database| db.begin_write().unwrap().commit().unwrap();
    let latest = |db: &Database| {
        let txn = db.begin_read().unwrap();
        txn.latest_cdc_transaction_id().unwrap().unwrap()
    };

    let db = create(&builder(0));
    for _ in 0..5 {
        nothing(&db);
    }
    insert(&db, 1);
    let txn = db.begin_read().unwrap();
    assert!(latest(&db) > 3);
    for position in 0..latest(&db) {
        assert_eq!(txn.read_cdc_since(position).unwrap().len(), 1);
        assert_eq!(txn.read_cdc_range(position, u64::MAX).unwrap().len(), 1);
    }

    let db = create(&builder(4));
    insert(&db, 1);
    let removed = latest(&db);
    for _ in 0..5 {
        nothing(&db);
    }
    insert(&db, 2);
    let kept = latest(&db);
    assert!(kept > removed + 2);
    let txn = db.begin_read().unwrap();
    // The first change was removed. Who has seen it has missed nothing.
    for position in removed..=kept {
        let changes = txn.read_cdc_since(position).unwrap();
        assert_eq!(changes.len(), usize::from(position < kept));
    }
    assert!(removed > 1);
    for position in 1..removed {
        assert!(matches!(
            txn.read_cdc_since(position),
            Err(StorageError::CdcCursorBehindRetention {
                oldest_retained_txn_id,
                ..
            }) if oldest_retained_txn_id == kept
        ));
    }
    assert!(txn.read_cdc_range(removed, kept).is_err());
    assert_eq!(txn.read_cdc_range(removed + 1, kept).unwrap().len(), 1);
}
