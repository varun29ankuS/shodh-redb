use alloc::borrow::Cow;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

use super::config::{GraphIndexConfig, code_bits};
use super::index::{ids_name, metadata_name, nodes_name, settings_name};
use super::node::Shape;
use super::quantize::{ProductTable, Random, Rotation, encode, estimate_cosine, signed_sum};
use super::search::{Filter, Filtered, Found, Nodes, Source, Visitor};
use super::{GraphIndexDefinition, GraphSearchParams};
use crate::backends::InMemoryBackend;
use crate::ivfpq::{MetadataFilter, MetadataMap, MetadataValue};
use crate::vector_ops::{DistanceMetric, dot_product, euclidean_distance_sq};
use crate::{
    Builder, Database, ReadableDatabase, ReadableTable, StorageError, TableDefinition,
    WriteTransaction,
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

fn create(vectors: u64) -> Database {
    let db = Builder::new()
        .create_with_backend(InMemoryBackend::new())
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

/// Every operation has to end, without a panic. Whether it succeeds depends on
/// the damage.
fn use_damaged(txn: &WriteTransaction) {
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
    for round in 0..200usize {
        let txn = db.begin_write().unwrap();
        with_nodes(&txn, |table| {
            // One record, or all of them
            for (i, (key, record)) in originals.iter().enumerate() {
                if round % 2 == 0 && i != round / 2 % originals.len() {
                    continue;
                }
                let mut record = record.clone();
                match round / 2 % 8 {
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

struct Nothing;

impl Nodes for Nothing {
    fn node(&self, _: u64) -> crate::Result<Option<Cow<'_, [u8]>>> {
        Ok(None)
    }
}

impl Source for Nothing {
    fn find(&self, _: u64) -> crate::Result<Option<u64>> {
        Ok(None)
    }
    fn metadata(&self, _: u64) -> crate::Result<Option<Vec<u8>>> {
        Ok(None)
    }
    fn each_id(&self, _: &mut dyn FnMut(u64, u64) -> crate::Result<()>) -> crate::Result<()> {
        Ok(())
    }
    fn each_metadata(
        &self,
        _: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>,
    ) -> crate::Result<()> {
        Ok(())
    }
}

/// At the limit of a walk with a filter, what it has found counts only if
/// nothing nearer is left.
#[test]
fn the_longest_filtered_walk() {
    let predicate = |_| true;
    let filter = Filter {
        metadata: None,
        predicate: Some(&predicate),
        allowed: None,
    };
    let walk = |found: u16, next: f32| {
        let mut visitor = Filtered::new(&Nothing, &filter, 1_000_000, 3, 10, 5);
        for i in 0..found {
            visitor.nearest.insert(Found {
                distance: f32::from(i),
                node: i.into(),
                id: i.into(),
            });
        }
        assert!(!visitor.is_done(next));
        visitor.visited = 5;
        assert!(visitor.is_done(next));
        visitor.gave_up
    };
    assert!(!walk(3, 2.0));
    assert!(!walk(5, 2.5));
    // One that is nearer than the third may be left
    assert!(walk(3, 1.5));
    assert!(walk(2, 9.0));
}
