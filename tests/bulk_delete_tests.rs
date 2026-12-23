//! Deletes that go through a table while they change it, compared to a `BTreeMap`.

#![cfg(not(target_os = "wasi"))]

use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::{Index, select};
use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{
    Builder, Database, ReadVerification, ReadableDatabase, ReadableTable, ReadableTableMetadata,
    TableDefinition,
};
use std::collections::BTreeMap;
use std::time::Duration;

const BYTES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("bytes");
const STRINGS: TableDefinition<&str, u64> = TableDefinition::new("strings");

fn database(compress: bool) -> Database {
    let mut builder = Builder::new();
    builder.set_read_verification(ReadVerification::Full);
    if compress {
        #[cfg(feature = "compression_lz4")]
        builder.set_compression(shodh_redb::CompressionConfig::Lz4);
    }
    builder.create_with_backend(InMemoryBackend::new()).unwrap()
}

/// Few enough different bytes that keys are often deleted again. Some keys are long,
/// so that branches have few children and trees are high.
fn key() -> impl Strategy<Value = Vec<u8>> {
    let byte = || select(vec![0x00u8, 0x01, 0x61, 0xFE, 0xFF, 0xFF, 0x00]);
    (
        vec(byte(), 0..6),
        byte(),
        prop_oneof![Just(0usize), 0..400usize],
    )
        .prop_map(|(mut key, filler, len)| {
            key.resize(key.len() + len, filler);
            key
        })
}

fn value() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        vec(any::<u8>(), 0..20),
        (any::<u8>(), 0..1500usize).prop_map(|(byte, len)| vec![byte; len]),
    ]
}

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

#[derive(Clone, Debug)]
enum Op {
    Insert(Vec<u8>, Vec<u8>),
    Remove(Index),
}

fn ops(count: usize) -> impl Strategy<Value = Vec<Op>> {
    vec(
        prop_oneof![
            3 => (key(), value()).prop_map(|(key, value)| Op::Insert(key, value)),
            1 => any::<Index>().prop_map(Op::Remove),
        ],
        0..count,
    )
}

fn apply(txn: &shodh_redb::WriteTransaction, model: &mut Model, ops: &[Op]) {
    let mut table = txn.open_table(BYTES).unwrap();
    for op in ops {
        match op {
            Op::Insert(key, value) => {
                table.insert(key.as_slice(), value.as_slice()).unwrap();
                model.insert(key.clone(), value.clone());
            }
            Op::Remove(index) if !model.is_empty() => {
                let key = index
                    .get(&model.keys().cloned().collect::<Vec<_>>())
                    .clone();
                table.remove(key.as_slice()).unwrap();
                model.remove(&key);
            }
            Op::Remove(_) => {}
        }
    }
}

type BulkDelete = fn(&mut shodh_redb::Table<&str, u64>) -> u64;

/// Every entry that is removed replaces the pages on its path. These have to be
/// reused before all entries are removed, or the file grows by several pages for
/// each entry.
#[test]
fn bulk_deletes_do_not_grow_the_file() {
    let deletes: [(&str, BulkDelete); 4] = [
        ("drain", |t| t.drain("1:".."2").unwrap()),
        ("retain", |t| {
            let before = t.len().unwrap();
            t.retain(|key, _| !key.starts_with("1:")).unwrap();
            before - t.len().unwrap()
        }),
        ("extract_if", |t| {
            let removed = t.extract_if(|key, _| key.starts_with("1:")).unwrap();
            removed.collect::<Result<Vec<_>, _>>().unwrap().len() as u64
        }),
        ("extract_if from the back", |t| {
            let removed = t.extract_if(|key, _| key.starts_with("1:")).unwrap();
            removed.rev().collect::<Result<Vec<_>, _>>().unwrap().len() as u64
        }),
    ];
    for (name, delete) in deletes {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut builder = Builder::new();
        builder.set_region_size(1024 * 1024);
        let mut db = builder.create(file.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(STRINGS).unwrap();
            for i in 0..40_000 {
                table.insert(format!("{}:{i}", i % 2).as_str(), i).unwrap();
            }
        }
        txn.commit().unwrap();
        let before = file.as_file().metadata().unwrap().len();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(STRINGS).unwrap();
            assert_eq!(delete(&mut table), 20_000, "{name}");
            assert_eq!(table.range("1:".."2").unwrap().count(), 0, "{name}");
            assert_eq!(table.range("0:".."1").unwrap().count(), 20_000, "{name}");
        }
        txn.commit().unwrap();
        let after = file.as_file().metadata().unwrap().len();
        assert!(
            after <= before + 2 * 1024 * 1024,
            "{name}: {before} to {after}"
        );
        assert!(db.check_integrity().unwrap(), "{name}");
    }
}

/// `purge_expired()` is what a device runs again and again
#[test]
fn purging_expired_entries_does_not_grow_the_file() {
    const TTL: shodh_redb::TtlTableDefinition<u64, u64> =
        shodh_redb::TtlTableDefinition::new("expiring");
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut builder = Builder::new();
    builder.set_region_size(1024 * 1024);
    let mut db = builder.create(file.path()).unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_ttl_table(TTL).unwrap();
        for i in 0..40_000 {
            if i % 2 == 0 {
                table.insert(i, i).unwrap();
            } else {
                table
                    .insert_with_ttl(i, i, Duration::from_millis(1))
                    .unwrap();
            }
        }
    }
    txn.commit().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let before = file.as_file().metadata().unwrap().len();
    let txn = db.begin_write().unwrap();
    assert_eq!(
        txn.open_ttl_table(TTL).unwrap().purge_expired().unwrap(),
        20_000
    );
    txn.commit().unwrap();
    let after = file.as_file().metadata().unwrap().len();
    assert!(after <= before + 2 * 1024 * 1024, "{before} to {after}");
    assert!(db.check_integrity().unwrap());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(150))]

    /// Entries are removed while the tree they are read from still has to exist,
    /// next to pages that this transaction has already changed.
    #[test]
    fn bulk_deletes_match_btreemap(
        committed in ops(400),
        uncommitted in ops(100),
        steps in vec(any::<bool>(), 0..300),
        modulus in 1..5usize,
        savepoint in any::<bool>(),
        compress in any::<bool>(),
    ) {
        let mut db = database(compress);
        let mut model = Model::new();
        let txn = db.begin_write().unwrap();
        apply(&txn, &mut model, &committed);
        txn.commit().unwrap();

        let mut txn = db.begin_write().unwrap();
        let start = savepoint.then(|| (txn.ephemeral_savepoint().unwrap(), model.clone()));
        apply(&txn, &mut model, &uncommitted);
        let selected = |key: &[u8]| key.iter().map(|x| *x as usize).sum::<usize>() % modulus == 0;
        {
            let mut table = txn.open_table(BYTES).unwrap();
            let mut expected: std::collections::VecDeque<_> = model
                .iter()
                .filter(|(key, _)| selected(key))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            let mut removed = vec![];
            let mut iter = table.extract_if(|key, _| selected(key)).unwrap();
            for front in steps {
                let (found, expected) = if front {
                    (iter.next(), expected.pop_front())
                } else {
                    (iter.next_back(), expected.pop_back())
                };
                // The entries stay readable while more of them are removed
                let found = found.map(|x| x.unwrap());
                prop_assert_eq!(found.is_some(), expected.is_some());
                removed.extend(found.zip(expected));
            }
            drop(iter);
            for ((key, value), expected) in &removed {
                prop_assert_eq!(key.value(), expected.0.as_slice());
                prop_assert_eq!(value.value(), expected.1.as_slice());
                model.remove(&expected.0);
            }
            drop(removed);
            // Once more, on the changed tree
            table.retain(|key, _| key.len() % 3 != 0).unwrap();
            model.retain(|key, _| key.len() % 3 != 0);
            let all: Model = table
                .iter()
                .unwrap()
                .map(|x| x.unwrap())
                .map(|(key, value)| (key.value().to_vec(), value.value().to_vec()))
                .collect();
            prop_assert_eq!(&all, &model);
        }
        if let Some((savepoint, before)) = start {
            txn.restore_savepoint(&savepoint).unwrap();
            model = before;
        }
        txn.commit().unwrap();
        prop_assert!(db.check_integrity().unwrap());
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(BYTES);
        let all: Model = match &table {
            Ok(table) => table
                .iter()
                .unwrap()
                .map(|x| x.unwrap())
                .map(|(key, value)| (key.value().to_vec(), value.value().to_vec()))
                .collect(),
            Err(_) => Model::new(),
        };
        prop_assert_eq!(all, model);
    }
}
