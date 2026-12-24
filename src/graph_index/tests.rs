use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

use super::config::{GraphIndexConfig, code_bits};
use super::index::{choose_level, ids_name, metadata_name, nodes_name, settings_name};
use super::node::{Record, Shape};
use super::quantize::{Code, ProductTable, Random, Rotation, encode, estimate_cosine, signed_sum};
use super::search::{
    Filter, FilteredWalk, Found, Frontier, Nearest, Nodes, Results, Seen, SeenNodes, Source,
    Target, Visitor, descend, walk_with,
};
use super::{GraphIndexDefinition, GraphSearchParams};
use crate::backends::InMemoryBackend;
use crate::ivfpq::{MetadataFilter, MetadataMap, MetadataValue};
use crate::vector_ops::{DistanceMetric, dot_product, euclidean_distance_sq};
use crate::{
    BackendError, Builder, Database, ReadableDatabase, ReadableTable, StorageBackend, StorageError,
    TableDefinition, TableError, WriteTransaction,
};

const SMALL: GraphIndexDefinition =
    GraphIndexDefinition::new("small", 12, DistanceMetric::EuclideanSq)
        .with_links(4)
        .with_max_degree(6)
        .with_ef_construction(16)
        .with_ef_search(8);

fn random_vector(random: &mut Random, dim: usize) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation)]
    (0..dim).map(|_| random.unit() as f32 - 0.5).collect()
}

/// A storage of 512 KiB
#[derive(Debug)]
struct Limited(InMemoryBackend);

impl StorageBackend for Limited {
    fn len(&self) -> Result<u64, BackendError> {
        self.0.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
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

    fn capacity(&self) -> Option<u64> {
        Some(512 * 1024)
    }
}

const FILLER: TableDefinition<u64, &[u8]> = TableDefinition::new("filler");

/// Inserts entries until none fits.
fn fill(db: &Database) {
    let mut failed = 0;
    for key in 0.. {
        let txn = db.begin_write().unwrap();
        let result = (txn.open_table(FILLER).unwrap())
            .insert(key, [0; 3000].as_slice())
            .map(|_| ());
        if result.is_ok() {
            txn.commit().unwrap();
            failed = 0;
        } else {
            failed += 1;
            // Pages that the last commits have freed can only be used after one that failed
            if failed == 3 {
                return;
            }
        }
    }
}

fn create(vectors: u64) -> Database {
    create_with_backend(vectors, InMemoryBackend::new())
}

fn create_with_backend(vectors: u64, backend: impl StorageBackend) -> Database {
    let db = Builder::new()
        .set_region_size(512 * 1024)
        .create_with_backend(backend)
        .unwrap();
    let mut random = Random(1);
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_graph_index(&SMALL).unwrap();
        let mut label = MetadataMap::new();
        label.insert("n", MetadataValue::U64(1));
        for id in 0..vectors {
            index.insert(id, &random_vector(&mut random, 12)).unwrap();
            index.insert_metadata(id, &label).unwrap();
        }
        index.verify().unwrap();
    }
    txn.commit().unwrap();
    db
}

fn with_nodes<R>(
    txn: &WriteTransaction,
    change: impl FnOnce(&mut crate::Table<'_, u64, &'static [u8]>) -> R,
) -> R {
    let name = nodes_name("small");
    change(
        &mut txn
            .open_table(TableDefinition::new_internal(&name))
            .unwrap(),
    )
}

fn records(txn: &WriteTransaction) -> Vec<(u64, Vec<u8>)> {
    with_nodes(txn, |table| {
        table
            .iter()
            .unwrap()
            .map(|x| {
                let (key, record) = x.unwrap();
                (key.value(), record.value().to_vec())
            })
            .collect()
    })
}

/// How often a node is linked with itself, or with another one more than once.
fn wrong_links(key: u64, record: &[u8]) -> usize {
    let record = Shape::new(&config()).read(record).unwrap();
    let mut others = BTreeSet::from([key & ((1 << 48) - 1)]);
    record.links().filter(|x| !others.insert(x.node)).count()
}

/// Every operation has to end, without a panic. Whether it succeeds depends on
/// the damage. What it stores can be read, and has no more wrong links.
fn use_damaged(txn: &WriteTransaction) {
    let before: BTreeMap<u64, Vec<u8>> = records(txn).into_iter().collect();
    let mut random = Random(9);
    let mut index = match txn.open_graph_index(&SMALL) {
        Ok(index) => index,
        Err(error) => {
            assert!(!error.to_string().is_empty());
            return;
        }
    };
    let filter = MetadataFilter::Eq("n".into(), MetadataValue::U64(1));
    for _ in 0..4 {
        let query = random_vector(&mut random, 12);
        let params = GraphSearchParams::top_k(5);
        for found in [
            index.search(&query, &params),
            index.search(&query, &params.clone().with_filter(filter.clone())),
            index.search(&query, &params.clone().with_ef(4096)),
            index.search_ids(&query, &params, &[1, 2, 3]),
        ]
        .into_iter()
        .flatten()
        {
            assert!(found.len() <= 5);
        }
    }
    for id in 0..12 {
        let _ = index.insert(id + 100, &random_vector(&mut random, 12));
        let _ = index.insert(id, &random_vector(&mut random, 12));
        let _ = index.remove(id + 20);
        let _ = index.get(id);
    }
    let _ = index.verify();
    for (key, record) in records(txn) {
        let old = before
            .get(&key)
            .filter(|x| Shape::new(&config()).read(x).is_ok());
        if before.get(&key) != Some(&record) {
            let allowed = old.map_or(0, |old| wrong_links(key, old));
            assert!(wrong_links(key, &record) <= allowed, "node {key}");
        }
    }
    index.clear().unwrap();
    index.insert(1, &random_vector(&mut random, 12)).unwrap();
    index.verify().unwrap();
}

#[test]
fn damaged_nodes() {
    let db = create(60);
    let txn = db.begin_write().unwrap();
    let originals = records(&txn);
    txn.abort().unwrap();
    let link = Shape::new(&config()).new_record(0, 0, &[0.0; 12]).len();
    let mut random = Random(3);
    for round in 0..225usize {
        let txn = db.begin_write().unwrap();
        with_nodes(&txn, |table| {
            // One record, or all of them
            for (i, (key, record)) in originals.iter().enumerate() {
                if round % 2 == 0 && i != round / 2 % originals.len() {
                    continue;
                }
                let mut record = record.clone();
                match round / 2 % 9 {
                    0 => record.truncate(below(&mut random, record.len())),
                    1 => record.clear(),
                    2 => record.extend(vec![0xFF; 5000]),
                    // The first link leads to a node that does not exist, to
                    // itself, or to any other
                    3 if record.len() > link => record[link..link + 6].fill(0xFF),
                    4 if record.len() > link => {
                        record[link..link + 6].copy_from_slice(&key.to_le_bytes()[..6]);
                    }
                    5 if record.len() > link => {
                        let other = random.next() % 60;
                        record[link..link + 6].copy_from_slice(&other.to_le_bytes()[..6]);
                    }
                    6 => {
                        table.remove(key).unwrap();
                        continue;
                    }
                    // Marked as removed, though the vector is still there
                    7 => record[9] = 1,
                    _ => {
                        for _ in 0..20 {
                            let at = below(&mut random, record.len());
                            record[at] = random.next().to_le_bytes()[0];
                        }
                    }
                }
                table.insert(key, record.as_slice()).unwrap();
            }
        });
        use_damaged(&txn);
        txn.abort().unwrap();
    }
}

/// Replace the links of a record. Their codes are those of its first link.
fn with_links(record: &[u8], links: &[(u64, bool)]) -> Vec<u8> {
    let start = Shape::new(&config()).new_record(0, 0, &[0.0; 12]).len();
    let size = 22 + 16;
    let code = record[start..start + size].to_vec();
    let mut record = record[..start].to_vec();
    for (node, kept) in links {
        let mut link = code.clone();
        link[..6].copy_from_slice(&node.to_le_bytes()[..6]);
        link[5] |= u8::from(*kept) << 7;
        link[6..14].copy_from_slice(&node.to_le_bytes());
        record.extend(link);
    }
    record
}

/// Links that no index has, but that look right one by one.
#[test]
fn damaged_links() {
    let db = create(60);
    let txn = db.begin_write().unwrap();
    let originals = records(&txn);
    let shape = Shape::new(&config());
    txn.abort().unwrap();
    let mut random = Random(5);
    for round in 0..160u64 {
        let txn = db.begin_write().unwrap();
        with_nodes(&txn, |table| {
            for (key, record) in &originals {
                // All nodes, or a few
                if round % 16 >= 8 && random.next() % 8 > 0 {
                    continue;
                }
                let node = key & ((1 << 48) - 1);
                let mut links: Vec<(u64, bool)> = (shape.read(record).unwrap().links())
                    .map(|x| (x.node, x.kept))
                    .collect();
                if links.is_empty() {
                    continue;
                }
                match round % 8 {
                    // One link, or all that fit, to the same node
                    0 => links.push(links[0]),
                    1 => links = vec![links[0]; 6],
                    // To the next new node
                    2 => links.insert(0, (60, round % 3 == 0)),
                    // To itself
                    3 => links.push((node, round % 3 == 0)),
                    // Full of kept links that form cycles
                    4 => links = (1..7).map(|x| ((node + x) % 60, true)).collect(),
                    5 => links = (0..6).map(|x| (node / 7 * 7 + x, true)).collect(),
                    6 => {
                        for link in &mut links {
                            link.1 = random.next() % 2 == 0;
                        }
                    }
                    _ => {
                        links = (0..random.next() % 7)
                            .map(|_| (random.next() % 62, random.next() % 2 == 0))
                            .collect();
                    }
                }
                links.truncate(6);
                table
                    .insert(key, with_links(record, &links).as_slice())
                    .unwrap();
            }
        });
        use_damaged(&txn);
        txn.abort().unwrap();
    }
}

/// A walk along the kept links ends if they lead in a circle, although the
/// settings say that there are many more nodes.
#[cfg(not(target_os = "wasi"))]
#[test]
fn a_circle_of_kept_links() {
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let db = create(60);
        let txn = db.begin_write().unwrap();
        let mut settings = txn.open_graph_index(&SMALL).unwrap().config().clone();
        settings.next_node = (1 << 47) - 100;
        put_settings(&txn, &settings.encode());
        let originals = records(&txn);
        with_nodes(&txn, |table| {
            for (node, record) in originals.iter().filter(|x| x.0 < 60) {
                // Three nodes that lead to each other, and more links
                let (first, place) = (node / 3 * 3, node % 3);
                let mut links = vec![
                    (first + (place + 1) % 3, true),
                    (first + (place + 2) % 3, true),
                ];
                links.extend((3..7).map(|x| ((node + x) % 60, true)));
                table
                    .insert(node, with_links(record, &links).as_slice())
                    .unwrap();
            }
        });
        let before = records(&txn);
        let mut index = txn.open_graph_index(&SMALL).unwrap();
        assert!(matches!(
            index.insert(100, &[0.1; 12]),
            Err(StorageError::Corrupted(_))
        ));
        assert!(matches!(index.remove(1), Err(StorageError::Corrupted(_))));
        assert!(records(&txn) == before);
        done.send(()).unwrap();
    });
    finished
        .recv_timeout(std::time::Duration::from_secs(30))
        .unwrap();
}

/// Before the prefix was reserved, an application could use it for its own
/// tables. It can still delete them, and read them after renaming them.
#[test]
fn tables_of_older_files_with_the_prefix() {
    let file = crate::create_tempfile();
    let own = [
        "__graph:notes",
        "__graph:own:nodes",
        "__graph:own:meta",
        "__graph:old:nodes",
        "__graph:small:other",
        "__graph:",
    ];
    {
        let db = Database::create(file.path()).unwrap();
        let txn = db.begin_write().unwrap();
        for name in own {
            let table = TableDefinition::<u64, &[u8]>::new_internal(name);
            let mut table = txn.open_table(table).unwrap();
            table.insert(1, name.as_bytes()).unwrap();
        }
        txn.open_graph_index(&SMALL).unwrap();
        txn.commit().unwrap();
    }
    let db = Database::open(file.path()).unwrap();
    let handle = |txn: &WriteTransaction, name: &str| {
        (txn.list_tables().unwrap())
            .find(|x| crate::TableHandle::name(x) == name)
            .unwrap()
    };
    let new = TableDefinition::<u64, &[u8]>::new("new");

    // This fails, and leaves the other tables of an index behind. It still has
    // no settings.
    let txn = db.begin_write().unwrap();
    let theirs = GraphIndexDefinition::new("old", 12, DistanceMetric::EuclideanSq);
    assert!(txn.open_graph_index(&theirs).is_err());
    for table in super::table_names("old") {
        handle(&txn, &table);
    }
    txn.rename_table(handle(&txn, "__graph:old:nodes"), new)
        .unwrap();
    let table = txn.open_table(new).unwrap();
    assert_eq!(table.get(1).unwrap().unwrap().value(), b"__graph:old:nodes");
    drop(table);
    txn.abort().unwrap();

    let txn = db.begin_write().unwrap();
    for name in own {
        txn.rename_table(handle(&txn, name), new).unwrap();
        let table = txn.open_table(new).unwrap();
        assert_eq!(table.get(1).unwrap().unwrap().value(), name.as_bytes());
        drop(table);
        // Not the other way around
        let old = handle(&txn, "__graph:small:nodes");
        assert!(txn.rename_table(new, old).is_err());
        assert!(txn.delete_table(new).unwrap());
    }
    txn.abort().unwrap();
    let txn = db.begin_write().unwrap();
    for name in own {
        assert!(txn.delete_table(handle(&txn, name)).unwrap());
    }
    // The index still has all of its tables.
    assert_eq!(txn.list_tables().unwrap().count(), 4);
    for table in super::table_names("small") {
        assert!(txn.delete_table(handle(&txn, &table)).is_err());
        assert!(txn.rename_table(handle(&txn, &table), new).is_err());
    }
    txn.commit().unwrap();
}

/// A handle of a deleted index must not create its tables again.
#[test]
fn a_handle_of_a_deleted_index() {
    type Use = fn(&mut crate::GraphIndex<'_, WriteTransaction>) -> bool;
    fn is_missing<R>(result: crate::Result<R>) -> bool {
        matches!(result, Err(StorageError::TableDoesNotExist(name)) if name == "small")
    }
    const VECTOR: [f32; 12] = [1.0; 12];
    let params = GraphSearchParams::top_k(1);
    let uses: [Use; 13] = [
        |x| is_missing(x.insert(1, &VECTOR)),
        |x| is_missing(x.insert_batch([(1, VECTOR)])),
        |x| is_missing(x.insert_batch(core::iter::empty::<(u64, Vec<f32>)>())),
        |x| is_missing(x.remove(1)),
        |x| is_missing(x.remove_batch([1, 2])),
        |x| is_missing(x.clear()),
        |x| is_missing(x.insert_metadata(1, &MetadataMap::new())),
        |x| is_missing(x.remove_metadata(1)),
        |x| is_missing(x.get(1)),
        |x| is_missing(x.search(&VECTOR, &GraphSearchParams::top_k(1))),
        |x| {
            let params = GraphSearchParams::top_k(1);
            is_missing(x.search_ids(&VECTOR, &params, &[1]))
        },
        |x| {
            let params = GraphSearchParams::top_k(1);
            is_missing(x.search_where(&VECTOR, &params, |_| true))
        },
        |x| is_missing(x.verify()),
    ];
    for (i, fails) in uses.into_iter().enumerate() {
        let db = create(5);
        let txn = db.begin_write().unwrap();
        let mut index = txn.open_graph_index(&SMALL).unwrap();
        assert!(txn.delete_graph_index("small").unwrap());
        assert!(fails(&mut index), "{i}");
        assert_eq!(txn.list_tables().unwrap().count(), 0, "{i}");
        txn.commit().unwrap();
    }

    // Another one with the same name is used as it is.
    let db = create(5);
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_graph_index(&SMALL).unwrap();
    assert!(txn.delete_graph_index("small").unwrap());
    let other = GraphIndexDefinition::new("small", 3, DistanceMetric::EuclideanSq);
    (txn.open_graph_index(&other).unwrap())
        .insert(7, &[1.0, 2.0, 3.0])
        .unwrap();
    assert_eq!(index.get(7).unwrap().unwrap(), [1.0, 2.0, 3.0]);
    assert!(index.insert(1, &VECTOR).is_err());
    assert_eq!(index.search(&[0.0; 3], &params).unwrap()[0].key, 7);
}

/// Change capture leaves out tables with these names.
#[test]
fn renaming_to_reserved_names() {
    let db = create(1);
    let txn = db.begin_write().unwrap();
    let table = TableDefinition::<u64, u64>::new("table");
    let ttl = crate::TtlTableDefinition::<u64, u64>::new("ttl");
    let multimap = crate::MultimapTableDefinition::<u64, u64>::new("multimap");
    txn.open_table(table).unwrap();
    txn.open_ttl_table(ttl).unwrap();
    txn.open_multimap_table(multimap).unwrap();
    for name in ["__ivfpq:x", "__graph:x"] {
        let new = crate::TtlTableDefinition::<u64, u64>::new(name);
        assert!(txn.rename_table(table, new).is_err());
        assert!(txn.rename_table(ttl, new).is_err());
        let new = crate::UntypedMultimapTableHandle::new(name.to_string());
        assert!(txn.rename_multimap_table(multimap, new).is_err());
    }
    let new = crate::TtlTableDefinition::<u64, u64>::new("__graph");
    txn.rename_table(ttl, new).unwrap();
}

/// `txn` can be another transaction than the one the index was opened with.
#[test]
fn a_transaction_without_the_index() {
    let db = Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    let before = db.begin_read().unwrap();
    let txn = db.begin_write().unwrap();
    txn.open_graph_index(&SMALL).unwrap();
    txn.commit().unwrap();
    let after = db.begin_read().unwrap();
    let index = after.open_graph_index(&SMALL).unwrap();
    let params = GraphSearchParams::top_k(1);
    let errors = [
        index.search(&before, &[1.0; 12], &params).unwrap_err(),
        index.get(&before, 1).unwrap_err(),
        index.verify(&before).unwrap_err(),
    ];
    for error in errors {
        assert!(
            matches!(&error, StorageError::TableDoesNotExist(name) if name == "small"),
            "{error}"
        );
    }
}

fn config() -> GraphIndexConfig {
    SMALL.to_config()
}

fn put_settings(txn: &WriteTransaction, settings: &[u8]) {
    let name = settings_name("small");
    let mut table = txn
        .open_table(TableDefinition::<&str, &[u8]>::new_internal(&name))
        .unwrap();
    table.insert("config", settings).unwrap();
}

#[test]
fn damaged_settings() {
    let db = create(60);
    let read = db.begin_read().unwrap();
    let good = read
        .open_graph_index(&SMALL)
        .unwrap()
        .config()
        .clone()
        .encode();
    drop(read);
    for at in 0..good.len() {
        for value in [0, 1, 7, 0x7F, 0xFF] {
            let txn = db.begin_write().unwrap();
            let mut settings = good;
            settings[at] = value;
            put_settings(&txn, &settings);
            use_damaged_settings(&txn);
            txn.abort().unwrap();
        }
    }
    for settings in [&good[..0], &good[..20], &[1; 100]] {
        let txn = db.begin_write().unwrap();
        put_settings(&txn, settings);
        assert!(txn.open_graph_index(&SMALL).is_err());
        txn.abort().unwrap();
    }
    // An index of a later version is not taken for a damaged one.
    let txn = db.begin_write().unwrap();
    let mut settings = good;
    settings[0] = 2;
    put_settings(&txn, &settings);
    assert!(matches!(
        txn.open_graph_index(&SMALL),
        Err(crate::TableError::Storage(StorageError::FormatError { .. }))
    ));
    txn.abort().unwrap();
}

/// Like [`use_damaged`], but settings that look valid may differ from the ones
/// the index was made with, which `clear` keeps.
fn use_damaged_settings(txn: &WriteTransaction) {
    let Ok(mut index) = txn.open_graph_index(&SMALL) else {
        return;
    };
    let mut random = Random(9);
    for id in 0..5 {
        let vector = random_vector(&mut random, 12);
        let _ = index.search(&vector, &GraphSearchParams::top_k(5));
        let _ = index.insert(id + 58, &vector);
        let _ = index.remove(id);
    }
    let _ = index.verify();
}

#[test]
fn damaged_ids_and_metadata() {
    let db = create(60);
    for node in [0, 59, 60, 1 << 48, u64::MAX] {
        let txn = db.begin_write().unwrap();
        {
            let name = ids_name("small");
            let mut ids = txn
                .open_table(TableDefinition::<u64, u64>::new_internal(&name))
                .unwrap();
            for id in 0..30 {
                ids.insert(id, node).unwrap();
            }
        }
        use_damaged(&txn);
        txn.abort().unwrap();
    }

    // Unreadable metadata is no match, whatever the filter.
    let txn = db.begin_write().unwrap();
    {
        let name = metadata_name("small");
        let mut metadata = txn
            .open_table(TableDefinition::<u64, &[u8]>::new_internal(&name))
            .unwrap();
        for id in 0..57 {
            let bad: &[u8] = [&[][..], &[1], &[9; 40], &[1, 0xFF, 0xFF, 1]][id % 4];
            metadata.insert(id as u64, bad).unwrap();
        }
    }
    let index = txn.open_graph_index(&SMALL).unwrap();
    for filter in [
        MetadataFilter::Eq("n".into(), MetadataValue::U64(1)),
        MetadataFilter::Ne("n".into(), MetadataValue::U64(2)),
    ] {
        for ef in [8, 4096] {
            let params = GraphSearchParams::top_k(10)
                .with_filter(filter.clone())
                .with_ef(ef);
            let found = index.search(&[0.1; 12], &params).unwrap();
            let mut ids: Vec<u64> = found.iter().map(|x| x.key).collect();
            ids.sort_unstable();
            assert_eq!(ids, [57, 58, 59]);
        }
    }
}

#[test]
fn the_seed_decides_everything() {
    let content = |db: &Database| {
        let txn = db.begin_write().unwrap();
        let content = records(&txn);
        txn.abort().unwrap();
        content
    };
    assert_eq!(content(&create(300)), content(&create(300)));
}

#[test]
fn rotation_keeps_products() {
    let mut random = Random(4);
    for dim in [1, 3, 64, 100, 128, 384, 1000, 1024] {
        #[allow(clippy::cast_possible_truncation)]
        let bits = code_bits(dim as u32);
        let rotation = Rotation::new(bits, 5);
        let a = random_vector(&mut random, dim);
        let b = random_vector(&mut random, dim);
        let (ra, rb) = (rotation.apply(&a), rotation.apply(&b));
        assert_eq!(ra.len(), bits);
        assert!((dot_product(&ra, &rb) - dot_product(&a, &b)).abs() < 1e-3);
        assert!((euclidean_distance_sq(&ra, &rb) - euclidean_distance_sq(&a, &b)).abs() < 1e-3);
    }
}

#[test]
fn estimates_are_close() {
    let dim = 256;
    let mut random = Random(6);
    let rotation = Rotation::new(dim, 5);
    let mut errors = 0.0;
    for _ in 0..200 {
        let node = random_vector(&mut random, dim);
        let neighbour = random_vector(&mut random, dim);
        let query = random_vector(&mut random, dim);
        let (rn, rb, rq) = (
            rotation.apply(&node),
            rotation.apply(&neighbour),
            rotation.apply(&query),
        );
        let code = encode(&rn, &rb);
        let product = ProductTable::new(&rq).product(&code.signs);
        assert!((product - signed_sum(&code.signs, &rq)).abs() < 1e-3);
        let truth = euclidean_distance_sq(&query, &neighbour);
        let estimate =
            euclidean_distance_sq(&query, &node) + code.offset - 2.0 * code.factor * product;
        errors += (estimate - truth).abs() / truth;

        let other = encode(&rn, &rq);
        let v: Vec<f32> = neighbour.iter().zip(&node).map(|(a, b)| a - b).collect();
        let w: Vec<f32> = query.iter().zip(&node).map(|(a, b)| a - b).collect();
        let cosine = 1.0 - crate::vector_ops::cosine_distance(&v, &w);
        assert!((estimate_cosine(&code.signs, &other.signs) - cosine).abs() < 0.4);
    }
    assert!(errors / 200.0 < 0.1);
}

fn below(random: &mut Random, limit: usize) -> usize {
    usize::try_from(random.next() % limit as u64).unwrap()
}

/// A walk that is stopped early must not claim to have found the nearest ones.
#[test]
fn the_longest_filtered_walk() {
    let db = create(400);
    let txn = db.begin_write().unwrap();
    let index = txn.open_graph_index(&SMALL).unwrap();
    let config = index.config();
    let source = index.source().unwrap();
    let predicate = |id| id % 3 == 0;
    let filter = Filter {
        metadata: None,
        predicate: Some(&predicate),
        allowed: None,
    };
    let shape = Shape::new(config);
    let query = vec![0.1; 12];
    let rotated = Rotation::new(shape.bits, config.seed).apply(&query);
    let target = Target::new(query, &rotated, false);
    let starts = descend(&source, shape, config, &target, 0).unwrap();
    let mut complete = 0;
    for max_reads in 0..100 {
        let mut results = Results::new(8, false);
        let mut walk = FilteredWalk::new(&source, config, &target, &filter, (5, 8), max_reads);
        let is_complete = walk.run(0, &starts, &mut results).unwrap();
        let found = results.nearest.into_sorted();
        assert!(found.len() <= max_reads);
        assert!(found.iter().all(|x| x.id % 3 == 0));
        if is_complete {
            complete += 1;
            assert!(found.len() >= 5);
        }
    }
    assert!(complete > 10, "{complete}");
}

/// Forgetting nodes only leaves out what would not be taken anyway.
#[test]
fn a_limited_frontier() {
    let mut random = Random(8);
    for limit in [1, 5, 100] {
        let mut limited = Frontier::new();
        let mut all = Frontier::new();
        let mut node = 0;
        for left in (0..limit).rev() {
            for _ in 0..=below(&mut random, 40) {
                node += 1;
                for frontier in [&mut limited, &mut all] {
                    frontier.add(Seen {
                        #[allow(clippy::cast_precision_loss)]
                        estimate: (node * 7919 % 101) as f32,
                        is_start: false,
                        node,
                        id: 0,
                    });
                }
            }
            limited.limit(left + 1);
            assert!(limited.open.len() <= 2 * (left + 1));
            assert_eq!(limited.take().map(|x| x.node), all.take().map(|x| x.node));
        }
        assert!(limited.seen.len() <= 3 * limit);
        // What was taken stays known, what was forgotten does not.
        assert!(
            limited
                .open
                .iter()
                .all(|x| limited.seen.contains(&x.0.node))
        );
        assert_eq!(limited.seen.len(), limited.open.len() + limit);
    }
}

/// An endless index, where each node has as many links as possible to new ones, or
/// to those below a limit. Counts how often it is read.
struct Endless(Shape, u64, Cell<u16>);

impl Nodes for Endless {
    fn node(&self, key: u64) -> crate::Result<Option<Cow<'_, [u8]>>> {
        self.2.set(self.2.get() + 1);
        let mut random = Random(key);
        let vector = random_vector(&mut random, self.0.dim);
        let mut record = self.0.new_record(key, 0, &vector);
        for _ in 0..self.0.max_degree {
            let node = (random.next() >> 20) % self.1;
            let code = Code {
                factor: 0.01,
                // Each node seems nearer than all before, so nothing ends early.
                offset: -1000.0 * f32::from(self.2.get()),
                signs: (0..self.0.bits / 8)
                    .map(|_| random.next().to_le_bytes()[0])
                    .collect(),
            };
            Shape::add_link(&mut record, node, node, false, &code);
        }
        Ok(Some(Cow::Owned(record)))
    }
}

impl Source for Endless {
    fn find(&self, id: u64) -> crate::Result<Option<u64>> {
        Ok(Some(id))
    }
    fn metadata(&self, _: u64) -> crate::Result<Option<Vec<u8>>> {
        Ok(None)
    }
    fn each_id(&self, _: &mut dyn FnMut(u64, u64) -> crate::Result<()>) -> crate::Result<()> {
        Ok(())
    }
    fn each_node(&self, _: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>) -> crate::Result<()> {
        Ok(())
    }
    fn each_metadata(
        &self,
        _: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>,
    ) -> crate::Result<()> {
        Ok(())
    }
}

/// The memory of a filtered walk follows from its settings, however large the
/// index is and however many links the nodes have.
#[test]
fn the_memory_of_a_filtered_walk() {
    for (max_degree, ef, max_reads, limit) in [
        (36, 192, 512, 256 * 1024),
        (36, 192, 2048, 1024 * 1024),
        (256, 4096, 8192, 4 * 1024 * 1024),
    ] {
        let mut config = SMALL.to_config();
        config.max_degree = max_degree;
        config.num_vectors = 1 << 40;
        config.next_node = 1 << 44;
        let source = Endless(Shape::new(&config), u64::MAX, Cell::new(0));
        let predicate = |id| id % 40 == 0;
        let filter = Filter {
            metadata: None,
            predicate: Some(&predicate),
            allowed: None,
        };
        let query = vec![0.1; 12];
        let rotated = Rotation::new(source.0.bits, config.seed).apply(&query);
        let target = Target::new(query, &rotated, false);
        let mut walk = FilteredWalk::new(&source, &config, &target, &filter, (10, ef), max_reads);
        let mut results = Results::new(10, false);
        walk.run(0, &[1], &mut results).unwrap();
        assert_eq!(walk.reads, max_reads);
        // While a collection grows, the old one still exists.
        let open = walk.frontier.open.capacity() * size_of::<Seen>();
        let seen = walk.frontier.seen.capacity() * 8 / 7 * 9;
        println!("{} reads, {open} and {seen} bytes", walk.reads);
        assert!((open + seen) * 3 / 2 < limit, "{open} and {seen}");
    }
}

struct Visited(Vec<u64>);

impl Visitor for Visited {
    fn visit(&mut self, node: u64, _: Record<'_>, _: f32) -> crate::Result<()> {
        self.0.push(node);
        Ok(())
    }
}

/// Walk through an [`Endless`] index with links to nodes below `nodes`. Returns
/// what was read, and the most memory for nodes that were seen.
fn walk_endless(max_degree: u16, width: usize, nodes: u64, remembered: usize) -> (Vec<u64>, usize) {
    let mut config = SMALL.to_config();
    config.max_degree = max_degree;
    let source = Endless(Shape::new(&config), nodes, Cell::new(0));
    let query = vec![0.1; 12];
    let rotated = Rotation::new(source.0.bits, config.seed).apply(&query);
    let target = Target::new(query, &rotated, false);
    let mut seen = SeenNodes::new(remembered);
    let mut visited = Visited(Vec::new());
    let start = (&[1u64][..], width);
    walk_with(
        &source,
        source.0,
        &target,
        0,
        start,
        &mut visited,
        &mut seen,
    )
    .unwrap();
    assert_eq!(seen.read, visited.0);
    // While a collection grows, the old one still exists.
    let bytes = seen.seen.capacity() * 8 / 7 * 9 + seen.read.capacity() * 8;
    (visited.0, bytes * 3 / 2)
}

/// Like [`the_memory_of_a_filtered_walk`], for a walk without a filter.
#[test]
fn the_memory_of_a_walk() {
    for (max_degree, width, remembered, limit) in [
        (36, 96, 4096, 128 * 1024),
        (36, 96, 16384, 512 * 1024),
        (256, 4096, 16384, 2 * 1024 * 1024),
    ] {
        let (read, bytes) = walk_endless(max_degree, width, u64::MAX, remembered);
        println!("{} reads, {bytes} bytes", read.len());
        // The most that a walk can read
        assert!(read.len() >= 4 * width);
        assert!(bytes < limit, "{bytes}");
    }
}

/// A walk that forgets nodes sees them again, but reads none twice.
#[test]
fn a_walk_that_forgets() {
    for nodes in [50, 1000, 20_000] {
        for width in [1, 10, 200] {
            let (read, _) = walk_endless(36, width, nodes, 0);
            let different: BTreeSet<&u64> = read.iter().collect();
            assert_eq!(different.len(), read.len());
        }
    }
}

/// How many nodes of a level cannot be reached from the others.
fn unreachable(definition: &GraphIndexDefinition, txn: &WriteTransaction) -> usize {
    let shape = Shape::new(&definition.to_config());
    let nodes: BTreeMap<u64, Vec<u8>> = records(txn).into_iter().collect();
    let mut seen = BTreeSet::new();
    let mut lost = 0;
    let mut level = u64::MAX;
    for &key in nodes.keys() {
        if key >> 48 != level {
            level = key >> 48;
            let mut open = vec![key];
            seen.insert(key);
            while let Some(key) = open.pop() {
                for link in shape.read(&nodes[&key]).unwrap().links() {
                    let next = level << 48 | link.node;
                    if seen.insert(next) {
                        open.push(next);
                    }
                }
            }
        }
        lost += usize::from(!seen.contains(&key));
    }
    lost
}

/// Without its kept links, or with one too many, an index is damaged.
#[test]
fn verify_checks_the_kept_links() {
    let db = create(60);
    let txn = db.begin_write().unwrap();
    let shape = Shape::new(&config());
    let originals: BTreeMap<u64, Vec<u8>> = records(&txn).into_iter().collect();
    let flag = |records: &mut BTreeMap<u64, Vec<u8>>, node: u64, other: u64| {
        let record = records.get_mut(&node).unwrap();
        let read = shape.read(record).unwrap();
        let position = read.links().position(|x| x.node == other).unwrap();
        let start = shape.new_record(0, 0, &[0.0; 12]).len();
        let size = (record.len() - start) / read.degree();
        record[start + position * size + 5] ^= 0x80;
    };
    for kept in [true, false] {
        let mut changed = originals.clone();
        let (node, other) = (0..60)
            .find_map(|node| {
                let record = shape.read(&originals[&node]).unwrap();
                let link = record.links().find(|x| x.kept == kept)?;
                Some((node, link.node))
            })
            .unwrap();
        flag(&mut changed, node, other);
        for both in [false, true] {
            if both {
                flag(&mut changed, other, node);
            }
            with_nodes(&txn, |table| {
                for (key, record) in &changed {
                    table.insert(key, record.as_slice()).unwrap();
                }
            });
            let error = txn.open_graph_index(&SMALL).unwrap().verify().unwrap_err();
            let expected = match (both, kept) {
                (false, _) => "both ways",
                (true, true) => "cannot be reached",
                (true, false) => "not a tree",
            };
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}

/// Vectors come and go, some of them equal, with few links for each. None may
/// ever be cut off from the others, because no search would find it.
#[test]
fn every_vector_stays_reachable() {
    let narrow = GraphIndexDefinition::new("small", 12, DistanceMetric::DotProduct)
        .with_links(2)
        .with_max_degree(4)
        .with_ef_construction(8);
    for (definition, equal) in [(&SMALL, 0), (&SMALL, 3), (&SMALL, 1), (&narrow, 2)] {
        let mut random = Random(equal);
        let db = Builder::new()
            .create_with_backend(InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        let vectors: Vec<_> = (0..equal).map(|_| random_vector(&mut random, 12)).collect();
        for round in 0..2000 {
            let mut index = txn.open_graph_index(definition).unwrap();
            let id = random.next() % 150;
            // Grows, shrinks to a few, and grows again
            if random.next() % 8 < if round / 500 % 2 == 0 { 5 } else { 3 } {
                let vector = if equal > 0 && random.next() % 4 > 0 {
                    vectors[below(&mut random, vectors.len())].clone()
                } else {
                    random_vector(&mut random, 12)
                };
                index.insert(id, &vector).unwrap();
            } else {
                index.remove(id).unwrap();
            }
            if round % 20 == 0 {
                index.verify().unwrap();
                let lost = unreachable(definition, &txn);
                assert_eq!(lost, 0, "{equal} equal vectors, round {round}");
            }
        }
    }
}

#[test]
fn missing_settings_are_not_replaced() {
    let db = create(60);
    let txn = db.begin_write().unwrap();
    {
        let name = settings_name("small");
        let mut table = txn
            .open_table(TableDefinition::<&str, &[u8]>::new_internal(&name))
            .unwrap();
        table.remove("config").unwrap();
    }
    assert!(matches!(
        txn.open_graph_index(&SMALL),
        Err(TableError::Storage(StorageError::Corrupted(_)))
    ));
}

#[test]
fn node_numbers_are_not_used_twice() {
    let db = create(60);
    let txn = db.begin_write().unwrap();
    let mut settings = txn.open_graph_index(&SMALL).unwrap().config().clone();
    settings.next_node = 59;
    settings.num_vectors = 59;
    settings.entry = settings.entry.min(58);
    put_settings(&txn, &settings.encode());
    let before = records(&txn);
    let mut index = txn.open_graph_index(&SMALL).unwrap();
    assert!(matches!(
        index.insert(500, &[0.5; 12]),
        Err(StorageError::Corrupted(_))
    ));
    assert!(records(&txn) == before);
}

#[test]
fn verify_finds_ids_of_other_nodes() {
    let db = create(60);
    let txn = db.begin_write().unwrap();
    {
        // The vector 7 is lost, the number of ids is still right.
        let name = ids_name("small");
        let mut ids = txn
            .open_table(TableDefinition::<u64, u64>::new_internal(&name))
            .unwrap();
        let node = ids.remove(7).unwrap().unwrap().value();
        ids.insert(1000, node).unwrap();
    }
    let index = txn.open_graph_index(&SMALL).unwrap();
    assert!(index.verify().is_err());
    drop(index);
    txn.abort().unwrap();
    // A node of no vector, which others are linked with
    let txn = db.begin_write().unwrap();
    let mut settings = txn.open_graph_index(&SMALL).unwrap().config().clone();
    settings.num_vectors -= 1;
    put_settings(&txn, &settings.encode());
    let name = ids_name("small");
    (txn.open_table(TableDefinition::<u64, u64>::new_internal(&name)))
        .unwrap()
        .remove(7)
        .unwrap();
    let index = txn.open_graph_index(&SMALL).unwrap();
    assert!(index.verify().is_err());
}

#[test]
fn a_missing_index_does_not_exist() {
    let db = create(1);
    let txn = db.begin_read().unwrap();
    let missing = GraphIndexDefinition::new("missing", 12, DistanceMetric::EuclideanSq);
    assert!(matches!(
        txn.open_graph_index(&missing),
        Err(TableError::TableDoesNotExist(name)) if name == "missing"
    ));
}

/// One very long vector must not keep all later ones from the upper levels.
#[test]
fn an_outlier_does_not_change_the_levels() {
    let definition = GraphIndexDefinition::new("small", 12, DistanceMetric::DotProduct);
    let mut settings = definition.to_config();
    let mut random = Random(2);
    let mut raised = |settings: &mut GraphIndexConfig, count: u64| {
        (0..count)
            .filter(|_| {
                let vector = random_vector(&mut random, 12);
                let node = settings.next_node;
                settings.next_node += 1;
                choose_level(settings, node, &vector) > 0
            })
            .count()
    };
    let before = raised(&mut settings, 4000);
    assert!(before > 100, "{before}");
    choose_level(&mut settings, 4000, &[1000.0; 12]);
    let after = raised(&mut settings, 4000);
    assert!(after > before / 2, "{before}, then {after}");
}

#[test]
fn change_data_capture_leaves_out_the_index() {
    let db = Builder::new()
        .set_cdc(crate::CdcConfig {
            enabled: true,
            retention_max_txns: 0,
        })
        .create_with_backend(InMemoryBackend::new())
        .unwrap();
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_graph_index(&SMALL).unwrap();
    index.insert(1, &[1.0; 12]).unwrap();
    index.insert(2, &[2.0; 12]).unwrap();
    index.insert_metadata(1, &MetadataMap::new()).unwrap();
    index.remove(1).unwrap();
    index.clear().unwrap();
    drop(index);
    let mut table = txn
        .open_table(TableDefinition::<u64, u64>::new("other"))
        .unwrap();
    table.insert(1, 1).unwrap();
    drop(table);
    txn.commit().unwrap();
    let changes = db.begin_read().unwrap().read_cdc_since(0).unwrap();
    let tables: Vec<_> = changes.iter().map(|x| x.table_name.as_str()).collect();
    assert_eq!(tables, ["other"]);
}

/// A search for all vectors within a distance has as many results as there are.
#[test]
fn collecting_many_results_is_fast() {
    let mut nearest = Nearest::new(usize::MAX);
    let start = std::time::Instant::now();
    for i in 0..60_000u64 {
        #[allow(clippy::cast_precision_loss)]
        nearest.insert(Found {
            distance: (60_000 - i) as f32,
            node: i,
            id: i,
        });
    }
    println!("{:?}", start.elapsed());
    assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
}

/// The ones on the highest levels are removed first, so that these levels become
/// empty while their nodes have to stay on lower ones.
#[test]
fn removed_nodes_that_stay() {
    let is_removed = |record: &[u8]| Shape::new(&config()).read(record).unwrap().is_removed();
    // How often a node stayed, and how often its highest level was gone
    let (mut stayed, mut lower) = (0, 0);
    for vectors in [20, 30, 40, 50, 60] {
        let db = create_with_backend(vectors, Limited(InMemoryBackend::new()));
        fill(&db);
        let txn = db.begin_read().unwrap();
        let index = txn.open_graph_index(&SMALL).unwrap();
        assert_eq!(index.config().num_vectors, vectors);
        drop((index, txn));
        let txn = db.begin_write().unwrap();
        let mut order: Vec<(u8, u64)> = (records(&txn).iter())
            .filter(|(key, _)| key >> 48 == 0)
            .map(|(_, record)| {
                let record = Shape::new(&config()).read(record).unwrap();
                (record.level(), record.id())
            })
            .collect();
        txn.abort().unwrap();
        order.sort_unstable_by_key(|(level, id)| (255 - level, *id));

        for (i, (_, id)) in order.iter().enumerate() {
            let txn = db.begin_write().unwrap();
            {
                let mut index = txn.open_graph_index(&SMALL).unwrap();
                assert!(index.remove(*id).unwrap());
                index.verify().unwrap();
            }
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            let records = records(&txn);
            let top = records.iter().map(|(key, _)| key >> 48).max().unwrap_or(0);
            for (_, record) in records.iter().filter(|(_, record)| is_removed(record)) {
                stayed += 1;
                lower += usize::from(u64::from(record[8]) > top);
            }
            let left: BTreeSet<u64> = order[i + 1..].iter().map(|(_, id)| *id).collect();
            assert_eq!(records.is_empty(), left.is_empty());
            let index = txn.open_graph_index(&SMALL).unwrap();
            for (k, ef) in [(1, 1), (4, 4)] {
                let params = GraphSearchParams::top_k(k).with_ef(ef);
                let found = index.search(&[0.1; 12], &params).unwrap();
                assert_eq!(found.len(), left.len().min(k));
                assert!(found.iter().all(|x| left.contains(&x.key)));
            }
            drop(index);
            txn.abort().unwrap();
        }
    }
    assert!(stayed > 0 && lower > 0, "{stayed} {lower}");
}

/// Vectors with the ids of removed ones whose nodes are still there
#[test]
fn ids_of_removed_nodes_that_stay() {
    let db = create_with_backend(60, Limited(InMemoryBackend::new()));
    fill(&db);
    let mut stayed = BTreeSet::new();
    for id in 0..30 {
        let txn = db.begin_write().unwrap();
        assert!(txn.open_graph_index(&SMALL).unwrap().remove(id).unwrap());
        txn.commit().unwrap();
        let txn = db.begin_write().unwrap();
        stayed = (records(&txn).iter())
            .map(|(_, record)| Shape::new(&config()).read(record).unwrap())
            .filter(|record| record.is_removed())
            .map(|record| record.id())
            .collect();
        txn.abort().unwrap();
    }
    assert!(!stayed.is_empty());

    let mut random = Random(77);
    let mut vectors = BTreeMap::new();
    let mut label = MetadataMap::new();
    label.insert("n", MetadataValue::U64(2));
    let filter = MetadataFilter::Eq("n".into(), MetadataValue::U64(2));
    let mut still_there = false;
    let txn = db.begin_write().unwrap();
    txn.delete_table(FILLER).unwrap();
    txn.commit().unwrap();
    // Its pages can be used after further commits
    for _ in 0..3 {
        db.begin_write().unwrap().commit().unwrap();
    }
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_graph_index(&SMALL).unwrap();
    for id in stayed {
        let vector = random_vector(&mut random, 12);
        index.insert(id, &vector).unwrap();
        index.insert_metadata(id, &label).unwrap();
        vectors.insert(id, vector);
        index.verify().unwrap();
        still_there |= (records(&txn).iter()).any(|(_, record)| {
            let record = Shape::new(&config()).read(record).unwrap();
            record.is_removed() && record.id() == id
        });
        assert_eq!(index.config().num_vectors, 30 + vectors.len() as u64);
        let ids: Vec<u64> = vectors.keys().copied().collect();
        for (id, vector) in &vectors {
            assert_eq!(index.get(*id).unwrap().as_ref(), Some(vector));
            for ef in [8, 100] {
                let params = GraphSearchParams::top_k(8).with_ef(ef);
                for found in [
                    index.search(vector, &params),
                    index.search_ids(vector, &params, &ids),
                    index.search(vector, &params.clone().with_filter(filter.clone())),
                ] {
                    let found = found.unwrap();
                    let different: BTreeSet<u64> = found.iter().map(|x| x.key).collect();
                    assert_eq!(different.len(), found.len());
                    for found in &found {
                        if let Some(other) = vectors.get(&found.key) {
                            let distance = euclidean_distance_sq(vector, other);
                            assert!((found.distance - distance).abs() < 1e-5);
                        }
                    }
                }
            }
        }
    }
    assert!(still_there);
}

#[test]
fn delete_index() {
    let db = create(60);
    let txn = db.begin_write().unwrap();
    let handles = || -> Vec<_> { txn.list_tables().unwrap().collect() };
    assert_eq!(handles().len(), 4);
    for handle in handles() {
        assert!(txn.delete_table(handle).is_err());
    }
    for handle in handles() {
        let name = TableDefinition::<u64, u64>::new("other");
        assert!(txn.rename_table(handle, name).is_err());
    }
    assert!(!txn.delete_graph_index("other").unwrap());
    // Whatever the state of the settings
    put_settings(&txn, &[]);
    assert!(txn.open_graph_index(&SMALL).is_err());
    assert!(txn.delete_graph_index("small").unwrap());
    assert!(!txn.delete_graph_index("small").unwrap());
    assert_eq!(handles().len(), 0);
    let other = GraphIndexDefinition::new("small", 3, DistanceMetric::Cosine);
    let mut index = txn.open_graph_index(&other).unwrap();
    index.insert(1, &[1.0, 2.0, 3.0]).unwrap();
    index.verify().unwrap();
    drop(index);
    txn.commit().unwrap();
}
