//! Compression combined with the features that read stored bytes themselves.
#![cfg(feature = "compression_lz4")]

use shodh_redb::{
    Builder, CompressionConfig, Database, MultimapTableDefinition, ReadableDatabase,
    ReadableMultimapTable, ReadableTable, ReadableTableMetadata, TableDefinition,
};

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("compressed_values");
const MULTIMAP: MultimapTableDefinition<u64, &[u8]> =
    MultimapTableDefinition::new("compressed_multimap");

fn compressed_db(file: &tempfile::NamedTempFile) -> Database {
    Builder::new()
        .set_compression(CompressionConfig::Lz4)
        .create(file.path())
        .unwrap()
}

fn multimap_value(i: u64) -> Vec<u8> {
    let mut value = i.to_be_bytes().to_vec();
    value.resize(100, 7);
    value
}

/// One value is stored inline, 100 values of 100 bytes need a subtree.
fn multimap_round_trip(values: u64) {
    let file = tempfile::NamedTempFile::new().unwrap();
    {
        let db = compressed_db(&file);
        for i in 0..values {
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
                table.insert(&1, multimap_value(i).as_slice()).unwrap();
            }
            txn.commit().unwrap();
        }
    }
    let mut db = compressed_db(&file);
    assert!(db.check_integrity().unwrap());
    {
        let txn = db.begin_read().unwrap();
        let table = txn.open_multimap_table(MULTIMAP).unwrap();
        let stored: Vec<Vec<u8>> = table
            .get(&1)
            .unwrap()
            .map(|v| v.unwrap().value().to_vec())
            .collect();
        assert_eq!(stored, (0..values).map(multimap_value).collect::<Vec<_>>());
    }
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
        for i in 0..values {
            assert!(table.remove(&1, multimap_value(i).as_slice()).unwrap());
        }
    }
    txn.commit().unwrap();
    assert!(db.check_integrity().unwrap());
}

#[test]
fn inline_multimap_values() {
    multimap_round_trip(1);
}

#[test]
fn multimap_values_in_a_subtree() {
    multimap_round_trip(100);
}

fn insert_reserve_round_trip(len: usize) {
    let file = tempfile::NamedTempFile::new().unwrap();
    let db = compressed_db(&file);
    let value: Vec<u8> = (0..len).map(|i| u8::try_from(i % 251).unwrap()).collect();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        let mut reserved = table.insert_reserve(&1, len).unwrap();
        assert_eq!(reserved.as_mut().len(), len);
        reserved.as_mut().copy_from_slice(&value);
    }
    txn.commit().unwrap();
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert!(table.get(&1).unwrap().unwrap().value() == value);
}

#[test]
fn insert_reserve_of_a_small_value() {
    insert_reserve_round_trip(16);
}

#[test]
fn insert_reserve_of_a_large_value() {
    insert_reserve_round_trip(20_000);
}

/// Empty values are stored without the flags byte that every other value has.
#[test]
fn empty_values() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut db = compressed_db(&file);
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        for _ in 0..3 {
            table.insert(&1, [].as_slice()).unwrap();
        }
        assert_eq!(table.get(&1).unwrap().unwrap().value(), &[] as &[u8]);
        assert_eq!(table.remove(&1).unwrap().unwrap().value(), &[] as &[u8]);
        table.insert(&2, [].as_slice()).unwrap();
        table.insert(&3, [].as_slice()).unwrap();
        assert!(table.insert_reserve(&4, 0).unwrap().as_mut().is_empty());
        assert_eq!(table.pop_first().unwrap().unwrap().1.value(), &[] as &[u8]);
    }
    txn.commit().unwrap();
    assert!(db.check_integrity().unwrap());
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert_eq!(table.iter().unwrap().count(), 2);
}

/// Multimap entries that are deleted, compacted and measured take code paths
/// that read the stored collections without going through the typed table.
#[test]
fn multimap_maintenance() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut db = compressed_db(&file);
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
        for key in 0..20 {
            for i in 0..=(key * 20) {
                table.insert(&key, multimap_value(i).as_slice()).unwrap();
            }
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
        for key in 0..10 {
            assert_eq!(table.remove_all(&key).unwrap().count() as u64, key * 20 + 1);
        }
    }
    txn.commit().unwrap();
    assert!(db.compact().unwrap());
    assert!(db.check_integrity().unwrap());

    let txn = db.begin_write().unwrap();
    assert!(txn.stats().unwrap().leaf_pages() > 0);
    drop(txn);
    let txn = db.begin_read().unwrap();
    let table = txn.open_multimap_table(MULTIMAP).unwrap();
    assert!(table.stats().unwrap().stored_bytes() > 0);
    for key in 10..20u64 {
        let stored: Vec<Vec<u8>> = table
            .get(&key)
            .unwrap()
            .map(|v| v.unwrap().value().to_vec())
            .collect();
        let expected: Vec<Vec<u8>> = (0..=(key * 20)).map(multimap_value).collect();
        assert!(stored == expected, "key {key}");
    }
}

/// Raw iteration is what incremental backups are made from.
#[test]
fn raw_iteration_returns_the_values_that_were_inserted() {
    const FIXED: TableDefinition<u64, u64> = TableDefinition::new("fixed_width");
    let file = tempfile::NamedTempFile::new().unwrap();
    let db = compressed_db(&file);
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert(&1, [5u8; 1000].as_slice()).unwrap();
        table.insert(&2, [6u8; 10].as_slice()).unwrap();
        table.insert(&3, [].as_slice()).unwrap();
        let mut table = txn.open_table(FIXED).unwrap();
        for i in 0..1000 {
            table.insert(&i, &(i * 3)).unwrap();
        }
    }
    txn.commit().unwrap();

    let txn = db.begin_read().unwrap();
    let raw = |handle: shodh_redb::UntypedTableHandle| -> Vec<(Vec<u8>, Vec<u8>)> {
        txn.open_untyped_table(handle)
            .unwrap()
            .iter_raw()
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (entry.key().to_vec(), entry.value().to_vec())
            })
            .collect()
    };
    for handle in txn.list_tables().unwrap() {
        let is_fixed = shodh_redb::TableHandle::name(&handle) == "fixed_width";
        let rows = raw(handle);
        if is_fixed {
            assert_eq!(rows.len(), 1000);
            for (i, (key, value)) in (0u64..).zip(&rows) {
                assert_eq!(key.as_slice(), i.to_le_bytes());
                assert_eq!(value.as_slice(), (i * 3).to_le_bytes());
            }
        } else {
            let values: Vec<Vec<u8>> = rows.into_iter().map(|(_, value)| value).collect();
            assert_eq!(values, [vec![5; 1000], vec![6; 10], vec![]]);
        }
    }
}
