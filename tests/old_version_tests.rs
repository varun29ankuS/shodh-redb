//! Files written by every published release that the format promise in
//! `docs/design.md` covers. Each has all kinds of data in it.

use shodh_redb::{
    Builder, CdcConfig, ContentType, Database, DistanceMetric, IvfPqIndexDefinition,
    MultimapTableDefinition, ReadableDatabase, ReadableMultimapTable, ReadableTable,
    ReadableTableMetadata, SearchParams, StoreOptions, TableDefinition, TtlTableDefinition,
};
use std::path::Path;

const TABLE: TableDefinition<u64, &str> = TableDefinition::new("table");
const PAIRS: TableDefinition<(u32, &str), Option<u64>> = TableDefinition::new("pairs");
const MULTIMAP: MultimapTableDefinition<&str, u64> = MultimapTableDefinition::new("multimap");
const TTL: TtlTableDefinition<u64, &str> = TtlTableDefinition::new("ttl");
const VECTORS: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("vectors", 8, 4, 4, DistanceMetric::EuclideanSq);

/// The files hold the length and the pages that are not zero, each after its
/// index.
fn unpack(packed: &[u8]) -> Vec<u8> {
    let (len, pages) = packed.split_first_chunk::<8>().unwrap();
    let mut file = vec![0; usize::try_from(u64::from_le_bytes(*len)).unwrap()];
    for page in pages.chunks(4 + 4096) {
        let (index, page) = page.split_first_chunk::<4>().unwrap();
        let start = u32::from_le_bytes(*index) as usize * 4096;
        let len = page.len().min(file.len() - start);
        file[start..start + len].copy_from_slice(&page[..len]);
    }
    file
}

fn open(path: &Path) -> Database {
    Builder::new()
        .set_cdc(CdcConfig {
            enabled: true,
            retention_max_txns: 0,
        })
        .create(path)
        .unwrap()
}

fn blob(round: u8) -> Vec<u8> {
    (0..70_000u32)
        .map(|i| u8::try_from(i / 7 % 251).unwrap() ^ round)
        .collect()
}

fn vector(id: u64) -> Vec<f32> {
    (0..8)
        .map(|d| f32::from(u16::try_from((id * 31 + d * 17) % 97).unwrap()) / 10.0)
        .collect()
}

/// Writes what the old release wrote in its transaction number `round`.
fn write(db: &Database, round: u64) {
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        for k in 0..300 {
            table
                .insert(round * 300 + k, format!("value {k}").as_str())
                .unwrap();
        }
        let mut pairs = txn.open_table(PAIRS).unwrap();
        for k in 0..20 {
            pairs
                .insert((k, "key"), (k % 2 == 0).then_some(round))
                .unwrap();
        }
        let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
        for k in 0..500 {
            multimap.insert("many", round * 500 + k).unwrap();
        }
        multimap.insert("few", round).unwrap();
        let mut ttl = txn.open_ttl_table(TTL).unwrap();
        ttl.insert(&round, "stays").unwrap();
        let mut index = txn.open_ivfpq_index(&VECTORS).unwrap();
        for id in round * 64..(round + 1) * 64 {
            index.insert(id, &vector(id)).unwrap();
        }
    }
    txn.store_blob(
        &blob(u8::try_from(round).unwrap()),
        ContentType::OctetStream,
        "blob",
        StoreOptions::default(),
    )
    .unwrap();
    txn.commit().unwrap();
}

fn check(db: &Database, rounds: u64) {
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert_eq!(table.len().unwrap(), rounds * 300);
    for entry in table.iter().unwrap() {
        let (key, value) = entry.unwrap();
        assert_eq!(value.value(), format!("value {}", key.value() % 300));
    }

    let pairs = txn.open_table(PAIRS).unwrap();
    assert_eq!(pairs.len().unwrap(), 20);
    for k in 0..20 {
        let value = pairs.get((k, "key")).unwrap().unwrap().value();
        assert_eq!(value, (k % 2 == 0).then_some(rounds - 1));
    }

    let multimap = txn.open_multimap_table(MULTIMAP).unwrap();
    let values = |key| -> Vec<u64> {
        let values = multimap.get(key).unwrap();
        values.map(|value| value.unwrap().value()).collect()
    };
    assert!(values("many").into_iter().eq(0..rounds * 500));
    assert!(values("few").into_iter().eq(0..rounds));

    let ttl = txn.open_ttl_table(TTL).unwrap();
    for round in 0..rounds {
        assert_eq!(ttl.get(&round).unwrap().unwrap().value(), "stays");
    }
    for round in 0..2 {
        let value = ttl.get(&(round + 10)).unwrap().unwrap();
        assert_eq!(value.value(), "stays long");
        assert!(ttl.get(&(round + 20)).unwrap().is_none());
    }

    let mut blobs: Vec<_> = txn
        .blobs_in_time_range(0, u64::MAX)
        .unwrap()
        .into_iter()
        .map(|(key, _)| key.blob_id)
        .collect();
    blobs.sort_by_key(|id| id.sequence);
    assert_eq!(blobs.len() as u64, rounds);
    for (round, id) in blobs.iter().enumerate() {
        let (content, meta) = txn.get_blob(id).unwrap().unwrap();
        assert!(content == blob(u8::try_from(round).unwrap()));
        assert_eq!(meta.causal_parent, None);
    }

    let index = txn.open_ivfpq_index(&VECTORS).unwrap();
    let mut params = SearchParams::top_k(1000);
    params.nprobe = 4;
    let mut ids: Vec<_> = index
        .search(&txn, &vector(3), &params)
        .unwrap()
        .into_iter()
        .map(|neighbor| neighbor.key)
        .collect();
    ids.sort_unstable();
    assert!(ids.into_iter().eq(0..rounds * 64));

    assert!(txn.read_cdc_since(0).unwrap().len() as u64 >= rounds * 300);
}

fn create_tempfile() -> tempfile::NamedTempFile {
    if cfg!(target_os = "wasi") {
        tempfile::NamedTempFile::new_in("/tmp").unwrap()
    } else {
        tempfile::NamedTempFile::new().unwrap()
    }
}

fn opens(packed: &[u8]) {
    let file = create_tempfile();
    std::fs::write(file.path(), unpack(packed)).unwrap();

    let mut db = open(file.path());
    check(&db, 2);
    assert!(db.check_integrity().unwrap());
    check(&db, 2);
    write(&db, 2);
    check(&db, 3);
    drop(db);

    let mut db = open(file.path());
    check(&db, 3);
    assert!(db.check_integrity().unwrap());
    db.compact().unwrap_err(); // There is a savepoint
    let mut txn = db.begin_write().unwrap();
    let savepoints: Vec<_> = txn.list_persistent_savepoints().unwrap().collect();
    assert_eq!(savepoints.len(), 1);
    let savepoint = txn.get_persistent_savepoint(savepoints[0]).unwrap();
    txn.restore_savepoint(&savepoint).unwrap();
    txn.delete_persistent_savepoint(savepoints[0]).unwrap();
    txn.commit().unwrap();
    let txn = db.begin_read().unwrap();
    assert_eq!(txn.open_table(TABLE).unwrap().len().unwrap(), 300);
    drop(txn);
    db.compact().unwrap();
    assert!(db.check_integrity().unwrap());
}

#[test]
fn opens_a_file_of_0_4() {
    opens(include_bytes!("data/all-0.4.0.bin"));
}

#[test]
fn opens_a_file_of_0_5() {
    opens(include_bytes!("data/all-0.5.0.bin"));
}

#[test]
fn opens_a_file_of_0_6() {
    opens(include_bytes!("data/all-0.6.0.bin"));
}
