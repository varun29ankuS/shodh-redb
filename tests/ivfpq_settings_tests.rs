//! What an IVF-PQ index does with the settings of its definition and of a search.

use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{
    Database, DistanceMetric, IvfPqIndexDefinition, IvfPqTrainingOptions, Neighbor,
    ReadableDatabase, SearchParams, StorageError, TableError,
};
use std::ops::ControlFlow::Continue;

const DIM: usize = 8;

fn database() -> Database {
    Database::builder()
        .create_with_backend(InMemoryBackend::new())
        .unwrap()
}

/// Vectors in groups that are far apart, `id % 16` being the group
fn vectors(count: u64) -> Vec<(u64, Vec<f32>)> {
    (0..count)
        .map(|id| {
            let group = id % 16;
            let vector = (0..DIM as u64)
                .map(|i| {
                    let sign = if group >> (i % 4) & 1 == 1 {
                        10.0
                    } else {
                        -10.0
                    };
                    let noise = (id * 7 + i * 13) % 31;
                    sign * if i < 4 { 1.0 } else { 0.5 } + noise as f32 / 31.0
                })
                .collect();
            (id, vector)
        })
        .collect()
}

fn fill(db: &Database, definition: &IvfPqIndexDefinition, train: bool) {
    let vectors = vectors(640);
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_ivfpq_index(definition).unwrap();
        if train {
            index.train(vectors.iter().cloned(), 5).unwrap();
        }
        index.insert_batch(vectors.into_iter()).unwrap();
    }
    txn.commit().unwrap();
}

/// Searches in a write transaction and in a read transaction, which must agree.
fn search(
    db: &Database,
    definition: &IvfPqIndexDefinition,
    query: &[f32],
    params: &SearchParams,
) -> Result<Vec<(u64, f32)>, StorageError> {
    let pairs = |found: Vec<Neighbor<u64>>| -> Vec<(u64, f32)> {
        found.iter().map(|n| (n.key, n.distance)).collect()
    };
    let txn = db.begin_write().unwrap();
    let written = txn
        .open_ivfpq_index(definition)
        .unwrap()
        .search(query, params)
        .map(pairs);
    txn.abort().unwrap();
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(definition).unwrap();
    let read = index.search(&txn, query, params).map(pairs);
    match (&written, &read) {
        (Ok(written), Ok(read)) => assert_eq!(written, read),
        (written, read) => assert!(written.is_err() && read.is_err()),
    }
    read
}

#[test]
fn opening_with_another_metric_or_dimension_fails() {
    const CREATED: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 8, 4, 4, DistanceMetric::Cosine);
    const METRIC: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 8, 4, 4, DistanceMetric::EuclideanSq);
    const DIMENSION: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 16, 4, 4, DistanceMetric::Cosine);
    // Neither changes what a search means
    const OTHER: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 8, 2, 4, DistanceMetric::Cosine)
            .with_nprobe(3)
            .with_exact_limit(7);

    let check = |db: &Database| {
        let wrong_metric = |error: TableError| match error {
            TableError::Storage(StorageError::InvalidIndexConfig { detail }) => {
                assert!(
                    detail.contains("cosine") && detail.contains("euclidean"),
                    "{detail}"
                );
            }
            other => panic!("{other}"),
        };
        let wrong_dimension = |error: TableError| {
            assert!(
                matches!(
                    error,
                    TableError::Storage(StorageError::DimensionMismatch {
                        expected: 8,
                        actual: 16,
                        ..
                    })
                ),
                "{error}"
            );
        };
        let txn = db.begin_write().unwrap();
        wrong_metric(txn.open_ivfpq_index(&METRIC).err().unwrap());
        wrong_dimension(txn.open_ivfpq_index(&DIMENSION).err().unwrap());
        txn.open_ivfpq_index(&OTHER).unwrap();
        txn.open_ivfpq_index(&CREATED).unwrap();
        txn.abort().unwrap();
        let txn = db.begin_read().unwrap();
        wrong_metric(txn.open_ivfpq_index(&METRIC).err().unwrap());
        wrong_dimension(txn.open_ivfpq_index(&DIMENSION).err().unwrap());
        txn.open_ivfpq_index(&OTHER).unwrap();
        txn.open_ivfpq_index(&CREATED).unwrap();
    };
    for train in [false, true] {
        let db = database();
        fill(&db, &CREATED, train);
        check(&db);
        let options = IvfPqTrainingOptions::new();
        assert!(
            db.train_ivfpq_index(&METRIC, &options, |_| Continue(()))
                .is_err()
        );
        assert!(db.ivfpq_training_due(&DIMENSION).is_err());
        check(&db);
    }
}

/// `SearchParams::top_k` probes as many clusters as the definition says, also if
/// the index was created with another number.
#[test]
fn nprobe_of_the_definition_is_used() {
    const DEFAULT: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 8, 16, 4, DistanceMetric::EuclideanSq);
    const ONE: IvfPqIndexDefinition = DEFAULT.with_nprobe(1);
    const ALL: IvfPqIndexDefinition = DEFAULT.with_nprobe(16);

    let db = database();
    fill(&db, &DEFAULT, true);
    let query = &vectors(1)[0].1;
    let found = |definition: &IvfPqIndexDefinition, nprobe: Option<u32>| {
        let mut params = SearchParams::top_k(640);
        if let Some(nprobe) = nprobe {
            params.nprobe = nprobe;
        }
        search(&db, definition, query, &params).unwrap().len()
    };
    assert_eq!(found(&ALL, None), 640);
    let one = found(&ONE, None);
    assert!(one < 640, "{one}");
    assert_eq!(one, found(&DEFAULT, Some(1)));
    // As many as before 0.7.0, which is more than the square root of 16
    assert_eq!(found(&DEFAULT, None), found(&DEFAULT, Some(10)));
    // What the search says comes first
    assert_eq!(found(&ONE, Some(16)), 640);
    assert_eq!(found(&ALL, Some(1)), one);
}

/// One minus the cosine, whether the distance is exact or not.
#[test]
fn cosine_distances_have_one_scale() {
    const CODES: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 8, 4, 8, DistanceMetric::Cosine);
    const RAW: IvfPqIndexDefinition = CODES.with_raw_vectors();

    let query = &vectors(1)[0].1;
    let opposite: Vec<f32> = query.iter().map(|x| -x).collect();
    for definition in [CODES, RAW] {
        for train in [false, true] {
            let db = database();
            fill(&db, &definition, train);
            for rerank in [false, true] {
                let mut params = SearchParams::top_k(640);
                params.nprobe = 4;
                params.candidates = 640;
                params.rerank = rerank;
                let found = search(&db, &definition, query, &params).unwrap();
                assert_eq!(found.len(), 640);
                assert!(found[0].1.abs() < 0.05, "{:?}", found[0]);
                assert!(found[639].1 > 1.5, "{:?}", found[639]);
                for (id, distance) in found {
                    let exact = DistanceMetric::Cosine.compute(query, &vectors(640)[id as usize].1);
                    assert!((distance - exact).abs() < 0.1, "{id}: {distance} {exact}");
                }
                let found = search(&db, &definition, &opposite, &params).unwrap();
                let (_, distance) = found.iter().find(|(id, _)| *id == 0).unwrap();
                assert!((distance - 2.0).abs() < 0.05, "{distance}");
            }
        }
    }
}

#[test]
fn zero_query_has_no_cosine() {
    const COSINE: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 8, 4, 4, DistanceMetric::Cosine);
    const EUCLIDEAN: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("vectors", 8, 4, 4, DistanceMetric::EuclideanSq);
    for train in [false, true] {
        let params = SearchParams::top_k(3);
        let db = database();
        fill(&db, &COSINE, train);
        assert!(matches!(
            search(&db, &COSINE, &[0.0; DIM], &params),
            Err(StorageError::InvalidIndexConfig { .. })
        ));
        let db = database();
        fill(&db, &EUCLIDEAN, train);
        let found = search(&db, &EUCLIDEAN, &[0.0; DIM], &params).unwrap();
        assert_eq!(found.len(), 3);
    }
}
