//! A vector index works from the first vector, without training. It searches
//! exactly until it is trained.

use shodh_redb::{
    Database, DistanceMetric, IvfPqIndexDefinition, MetadataFilter, MetadataMap, MetadataValue,
    Neighbor, ReadableDatabase, SearchParams, StorageBackend, backends::InMemoryBackend, l2_norm,
    l2_normalized,
};
use std::collections::{BTreeMap, BTreeSet};

const DIM: usize = 16;

type Model = BTreeMap<u64, Vec<f32>>;

const METRICS: [DistanceMetric; 4] = [
    DistanceMetric::EuclideanSq,
    DistanceMetric::Cosine,
    DistanceMetric::DotProduct,
    DistanceMetric::Manhattan,
];

fn definition(metric: DistanceMetric, raw: bool) -> IvfPqIndexDefinition {
    let definition = IvfPqIndexDefinition::new("vectors", DIM as u32, 8, 4, metric);
    if raw {
        definition.with_raw_vectors()
    } else {
        definition
    }
}

fn database() -> Database {
    Database::builder()
        .create_with_backend(InMemoryBackend::new())
        .unwrap()
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn vector(&mut self) -> Vec<f32> {
        (0..DIM)
            .map(|_| (self.below(20_001) as f32 - 10_000.0) / 5_000.0)
            .collect()
    }
}

/// The nearest vectors by (distance, id). An index that returns approximate
/// distances reports the negative cosine for `Cosine`, others `1 - cosine`.
fn brute_force(
    model: &Model,
    metric: DistanceMetric,
    reranked: bool,
    query: &[f32],
    k: usize,
) -> Vec<(u64, f32)> {
    let cosine = metric == DistanceMetric::Cosine;
    if cosine && l2_norm(query) == 0.0 {
        return vec![];
    }
    let prepare = |v: &[f32]| if cosine { l2_normalized(v) } else { v.to_vec() };
    let metric = if cosine && !reranked {
        DistanceMetric::DotProduct
    } else {
        metric
    };
    let query = prepare(query);
    let mut all: Vec<(u64, f32)> = model
        .iter()
        .map(|(id, vector)| (*id, metric.compute(&query, &prepare(vector))))
        .collect();
    all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

fn pairs(found: &[Neighbor<u64>]) -> Vec<(u64, f32)> {
    found.iter().map(|n| (n.key, n.distance)).collect()
}

#[test]
fn exact_from_the_first_vector() {
    for metric in METRICS {
        for raw in [false, true] {
            let definition = definition(metric, raw);
            let db = database();
            let mut random = Random(1);
            let mut model = Model::new();
            for step in 0..30 {
                let txn = db.begin_write().unwrap();
                {
                    let mut index = txn.open_ivfpq_index(&definition).unwrap();
                    // One by one, as a batch, with ids that exist and with an id twice
                    for _ in 0..step % 4 {
                        let (id, vector) = (random.below(120), random.vector());
                        index.insert(id, &vector).unwrap();
                        model.insert(id, vector);
                    }
                    let mut batch: Vec<(u64, Vec<f32>)> = (0..random.below(9))
                        .map(|_| (random.below(120), random.vector()))
                        .collect();
                    if let Some((id, _)) = batch.first().cloned() {
                        // Duplicates of a vector under other ids
                        batch.push((id, random.vector()));
                        batch.push((id + 1000, batch[0].1.clone()));
                        batch.push((id + 2000, batch[0].1.clone()));
                    }
                    let new: std::collections::BTreeSet<u64> = batch
                        .iter()
                        .map(|(id, _)| *id)
                        .filter(|id| !model.contains_key(id))
                        .collect();
                    let inserted = index.insert_batch(batch.clone().into_iter()).unwrap();
                    assert_eq!(inserted, new.len() as u64);
                    model.extend(batch);
                    for _ in 0..step % 3 {
                        let id = random.below(120);
                        assert_eq!(index.remove(id).unwrap(), model.remove(&id).is_some());
                    }
                    assert_eq!(index.config().num_vectors, model.len() as u64);
                    let query = random.vector();
                    let found = index.search(&query, &SearchParams::top_k(7)).unwrap();
                    assert_eq!(pairs(&found), brute_force(&model, metric, raw, &query, 7));
                }
                txn.commit().unwrap();

                let txn = db.begin_read().unwrap();
                let index = txn.open_ivfpq_index(&definition).unwrap();
                assert_eq!(index.config().num_vectors, model.len() as u64);
                for k in [0, 1, 5, 40, 5000, usize::MAX] {
                    let mut query = random.vector();
                    if step % 5 == 0 {
                        // Exactly a stored vector, or nothing at all
                        query = model
                            .values()
                            .next()
                            .cloned()
                            .unwrap_or_else(|| vec![0.0; DIM]);
                    }
                    let found = index.search(&txn, &query, &SearchParams::top_k(k)).unwrap();
                    assert_eq!(
                        pairs(&found),
                        brute_force(&model, metric, raw, &query, k),
                        "{metric} raw={raw} step={step} k={k}"
                    );
                }
                let zero = index
                    .search(&txn, &[0.0; DIM], &SearchParams::top_k(3))
                    .unwrap();
                assert_eq!(
                    pairs(&zero),
                    brute_force(&model, metric, raw, &[0.0; DIM], 3)
                );
            }
        }
    }
}

#[test]
fn an_empty_index_finds_nothing() {
    let definition = definition(DistanceMetric::EuclideanSq, true);
    let db = database();
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_ivfpq_index(&definition).unwrap();
        let params = SearchParams::top_k(3);
        assert!(index.search(&[1.0; DIM], &params).unwrap().is_empty());
        assert!(!index.remove(1).unwrap());
    }
    txn.commit().unwrap();
    let filter = MetadataFilter::Eq("a".into(), MetadataValue::U64(1));
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(&definition).unwrap();
    for params in [
        SearchParams::top_k(3),
        SearchParams::top_k(3).with_filter(filter),
    ] {
        assert!(index.search(&txn, &[1.0; DIM], &params).unwrap().is_empty());
    }
}

/// Vectors without metadata do not match any filter, before training and after.
#[test]
fn filters_only_find_matching_metadata() {
    let definition = definition(DistanceMetric::EuclideanSq, false);
    let db = database();
    let mut random = Random(5);
    let mut model = Model::new();
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_ivfpq_index(&definition).unwrap();
        for id in 0..200 {
            let vector = random.vector();
            index.insert(id, &vector).unwrap();
            if id % 10 != 0 {
                let mut metadata = MetadataMap::new();
                metadata.insert("group", MetadataValue::U64(id % 3));
                index.insert_metadata(id, &metadata).unwrap();
            }
            model.insert(id, vector);
        }
        // Its metadata goes as well
        index.remove(1).unwrap();
        model.remove(&1);
        index.insert(1, &[0.0; DIM]).unwrap();
        model.insert(1, vec![0.0; DIM]);
    }
    txn.commit().unwrap();

    let vectors: Vec<_> = model.iter().map(|(id, v)| (*id, v.clone())).collect();
    model.retain(|id, _| id % 10 != 0 && id % 3 == 2);
    let filter = MetadataFilter::Eq("group".into(), MetadataValue::U64(2));
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(&definition).unwrap();
    for k in [1, 10, 500] {
        let query = random.vector();
        let params = SearchParams::top_k(k).with_filter(filter.clone());
        let found = index.search(&txn, &query, &params).unwrap();
        assert_eq!(
            pairs(&found),
            brute_force(&model, DistanceMetric::EuclideanSq, true, &query, k)
        );
    }
    drop(index);
    drop(txn);

    let mut params = SearchParams::top_k(500).with_filter(filter);
    params.nprobe = u32::MAX;
    params.candidates = 500;
    let ids = |found: &[Neighbor<u64>]| -> BTreeSet<u64> { found.iter().map(|n| n.key).collect() };
    let expected: BTreeSet<u64> = model.keys().copied().collect();
    let query = random.vector();
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_ivfpq_index(&definition).unwrap();
        index.train(vectors.into_iter(), 5).unwrap();
        assert_eq!(ids(&index.search(&query, &params).unwrap()), expected);
    }
    txn.commit().unwrap();
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(&definition).unwrap();
    assert_eq!(ids(&index.search(&txn, &query, &params).unwrap()), expected);
}

#[test]
fn invalid_vectors_change_nothing() {
    let definition = definition(DistanceMetric::Cosine, false);
    let db = database();
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_ivfpq_index(&definition).unwrap();
    assert!(index.insert(1, &[1.0; DIM - 1]).is_err());
    assert!(index.insert(1, &[f32::NAN; DIM]).is_err());
    let batch = vec![(1, vec![1.0; DIM]), (2, vec![f32::INFINITY; DIM])];
    assert!(index.insert_batch(batch.into_iter()).is_err());
    assert_eq!(index.config().num_vectors, 0);
    let params = SearchParams::top_k(3);
    assert!(index.search(&[1.0; DIM], &params).unwrap().is_empty());
    assert!(index.search(&[1.0; DIM + 1], &params).is_err());
}

/// Two trained indexes and one that was only opened. The results are the ones
/// of 0.6.0.
#[test]
fn indexes_of_0_6_work_unchanged() {
    const CODES: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("codes", 8, 4, 2, DistanceMetric::EuclideanSq);
    const RAW: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("raw", 8, 4, 2, DistanceMetric::Cosine).with_raw_vectors();
    const UNTRAINED: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("untrained", 8, 4, 2, DistanceMetric::EuclideanSq);

    fn vector(id: u64) -> Vec<f32> {
        let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..8)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 48) as f32 / 65536.0 - 0.5
            })
            .collect()
    }

    let bytes = include_bytes!("data/vectors-0.6.0.bin");
    let backend = InMemoryBackend::new();
    backend.set_len(bytes.len() as u64).unwrap();
    backend.write(0, bytes).unwrap();
    let db = Database::builder().create_with_backend(backend).unwrap();

    let expected = [
        (
            &CODES,
            1000,
            [
                (71, 0.540694),
                (53, 0.565120),
                (6, 0.593520),
                (69, 0.594890),
            ],
        ),
        (
            &CODES,
            1001,
            [
                (19, 0.218781),
                (71, 0.239505),
                (69, 0.397182),
                (29, 0.447903),
            ],
        ),
        (
            &RAW,
            1000,
            [
                (53, 0.359836),
                (71, 0.369432),
                (70, 0.380628),
                (6, 0.392183),
            ],
        ),
        (
            &RAW,
            1001,
            [
                (19, 0.179890),
                (71, 0.199874),
                (69, 0.366451),
                (70, 0.388126),
            ],
        ),
    ];
    let search = |definition: &IvfPqIndexDefinition, query: u64| {
        let txn = db.begin_read().unwrap();
        let index = txn.open_ivfpq_index(definition).unwrap();
        pairs(
            &index
                .search(&txn, &vector(query), &SearchParams::top_k(4))
                .unwrap(),
        )
    };
    let check = || {
        for (definition, query, expected) in &expected {
            let found = search(definition, *query);
            assert_eq!(found.len(), expected.len());
            for ((id, distance), (expected_id, expected)) in found.iter().zip(expected) {
                assert_eq!(id, expected_id);
                assert!(
                    (distance - expected).abs() < 1e-5_f32,
                    "{distance} {expected}"
                );
            }
        }
        assert!(!db.ivfpq_training_due(&CODES).unwrap());
        assert!(!db.ivfpq_training_due(&RAW).unwrap());
    };
    check();
    assert!(search(&UNTRAINED, 1).is_empty());
    assert!(!db.ivfpq_training_due(&UNTRAINED).unwrap());

    let txn = db.begin_write().unwrap();
    for definition in [&CODES, &RAW, &UNTRAINED] {
        let mut index = txn.open_ivfpq_index(definition).unwrap();
        index.insert(5000, &vector(5000)).unwrap();
        assert!(index.remove(5000).unwrap());
        assert!(!index.remove(5000).unwrap());
    }
    txn.open_ivfpq_index(&UNTRAINED)
        .unwrap()
        .insert(3, &vector(3))
        .unwrap();
    txn.commit().unwrap();
    check();
    assert_eq!(search(&UNTRAINED, 3), [(3, 0.0)]);
}
