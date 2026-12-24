//! The graph vector index, compared with comparing all vectors.

#[allow(dead_code)]
mod common;
#[path = "common/vectors.rs"]
mod vectors;

use common::{Disk, Loss};
use shodh_redb::{
    Builder, Database, DistanceMetric, Error, GraphIndexDefinition, GraphSearchParams,
    MetadataFilter, MetadataMap, MetadataValue, Neighbor, ReadableDatabase, StorageError,
    backends::InMemoryBackend,
};
use std::collections::BTreeMap;
use vectors::{Clusters, Random};

type Model = BTreeMap<u64, Vec<f32>>;

const DIM: usize = 96;

const fn index(metric: DistanceMetric) -> GraphIndexDefinition {
    GraphIndexDefinition::new("test", DIM as u32, metric)
}

const EUCLIDEAN: GraphIndexDefinition = index(DistanceMetric::EuclideanSq);

fn memory_db() -> Database {
    Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap()
}

/// The true results
fn nearest(
    metric: DistanceMetric,
    vectors: &Model,
    query: &[f32],
    k: usize,
    matches: impl Fn(u64) -> bool,
) -> Vec<Neighbor<u64>> {
    let mut all: Vec<_> = vectors
        .iter()
        .filter(|(id, _)| matches(**id))
        .map(|(id, vector)| Neighbor {
            key: *id,
            distance: metric.compute(query, vector),
        })
        .collect();
    all.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.key.cmp(&b.key)));
    all.truncate(k);
    all
}

/// How many of the results are right. By distance, in case of equal ones.
fn hits(found: &[Neighbor<u64>], truth: &[Neighbor<u64>]) -> usize {
    let Some(last) = truth.last() else {
        return 0;
    };
    let limit = last.distance + last.distance.abs() * 1e-5 + 1e-6;
    found.iter().filter(|x| x.distance <= limit).count()
}

/// Everything but the recall: order, no duplicates, right distances.
fn check_results(metric: DistanceMetric, vectors: &Model, query: &[f32], found: &[Neighbor<u64>]) {
    for pair in found.windows(2) {
        assert!(pair[0].distance <= pair[1].distance);
    }
    let mut ids: Vec<u64> = found.iter().map(|x| x.key).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), found.len());
    for x in found {
        let expected = metric.compute(query, &vectors[&x.key]);
        let tolerance = 1e-4 * (1.0 + expected.abs());
        assert!((x.distance - expected).abs() < tolerance);
    }
}

fn fill(db: &Database, definition: &GraphIndexDefinition, vectors: &Model) {
    let txn = db.begin_write().unwrap();
    let new = txn
        .open_graph_index(definition)
        .unwrap()
        .insert_batch(vectors.iter().map(|(id, vector)| (*id, vector)))
        .unwrap();
    assert_eq!(new, vectors.len() as u64);
    txn.commit().unwrap();
}

fn recall(
    db: &Database,
    definition: &GraphIndexDefinition,
    metric: DistanceMetric,
    vectors: &Model,
    queries: &[Vec<f32>],
) -> f64 {
    let txn = db.begin_read().unwrap();
    let index = txn.open_graph_index(definition).unwrap();
    let mut right = 0;
    for query in queries {
        let found = index
            .search(&txn, query, &GraphSearchParams::top_k(10))
            .unwrap();
        assert_eq!(found.len(), 10);
        check_results(metric, vectors, query, &found);
        right += hits(&found, &nearest(metric, vectors, query, 10, |_| true));
    }
    right as f64 / (10 * queries.len()) as f64
}

#[test]
fn recall_at_default_settings() {
    for metric in [
        DistanceMetric::EuclideanSq,
        DistanceMetric::Cosine,
        DistanceMetric::DotProduct,
    ] {
        let mut data = Clusters::new(1, DIM, 30);
        data.varying_lengths = metric == DistanceMetric::DotProduct;
        let vectors: Model = (0..2000).map(|id| (id * 7, data.next())).collect();
        let queries: Vec<_> = (0..60).map(|_| data.next()).collect();
        let db = memory_db();
        fill(&db, &index(metric), &vectors);
        let recall = recall(&db, &index(metric), metric, &vectors, &queries);
        println!("{metric}: recall@10 {recall:.4}");
        assert!(recall >= 0.95, "{metric}: recall@10 is {recall}");
        let txn = db.begin_read().unwrap();
        txn.open_graph_index(&index(metric))
            .unwrap()
            .verify(&txn)
            .unwrap();
    }
}

/// One cluster after the other, so that new vectors are always far from most.
#[test]
fn recall_when_inserted_by_cluster() {
    let mut data = Clusters::new(2, DIM, 40);
    let vectors: Model = (0..2400)
        .map(|id| (id, data.next_in(id as usize / 60)))
        .collect();
    let queries: Vec<_> = (0..60).map(|_| data.next()).collect();
    let db = memory_db();
    fill(&db, &EUCLIDEAN, &vectors);
    let recall = recall(
        &db,
        &EUCLIDEAN,
        DistanceMetric::EuclideanSq,
        &vectors,
        &queries,
    );
    assert!(recall >= 0.95, "recall@10 is {recall}");
}

/// Vectors come and go until each has been replaced three times.
#[test]
fn recall_does_not_degrade_with_churn() {
    const SIZE: u64 = 800;
    let metric = DistanceMetric::EuclideanSq;
    let mut data = Clusters::new(3, DIM, 20);
    let mut random = Random(5);
    let mut vectors: Model = (0..SIZE).map(|id| (id, data.next())).collect();
    let queries: Vec<_> = (0..60).map(|_| data.next()).collect();
    let db = memory_db();
    fill(&db, &EUCLIDEAN, &vectors);
    let size = |db: &Database| {
        let txn = db.begin_write().unwrap();
        let stats = txn.stats().unwrap();
        txn.abort().unwrap();
        stats.stored_bytes()
    };
    let size_before = size(&db);
    let mut next = SIZE;
    for round in 0..12 {
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_graph_index(&EUCLIDEAN).unwrap();
            for _ in 0..SIZE / 4 {
                let position = random.below(vectors.len() as u64) as usize;
                let id = *vectors.keys().nth(position).unwrap();
                if random.below(4) == 0 {
                    // Another vector for the same id
                    let vector = data.next();
                    index.insert(id, &vector).unwrap();
                    vectors.insert(id, vector);
                } else {
                    assert!(index.remove(id).unwrap());
                    assert!(!index.remove(id).unwrap());
                    vectors.remove(&id);
                    let vector = data.next();
                    index.insert(next, &vector).unwrap();
                    vectors.insert(next, vector);
                    next += 1;
                }
            }
        }
        txn.commit().unwrap();
        let recall = recall(&db, &EUCLIDEAN, metric, &vectors, &queries);
        println!("round {round}: recall@10 {recall:.4}, {} bytes", size(&db));
        assert!(recall >= 0.95, "round {round}: recall@10 is {recall}");
    }
    let txn = db.begin_read().unwrap();
    let index = txn.open_graph_index(&EUCLIDEAN).unwrap();
    assert_eq!(index.config().num_vectors, SIZE);
    // Complete: every link leads to a vector that exists, and back.
    index.verify(&txn).unwrap();
    drop(txn);
    let size_after = size(&db);
    assert!(
        size_after < size_before * 5 / 4,
        "{size_before} bytes became {size_after}"
    );
}

fn number(value: u64) -> MetadataMap {
    let mut map = MetadataMap::new();
    map.insert("n", MetadataValue::U64(value));
    map
}

#[test]
fn filters_return_all_matches_there_are() {
    const SIZE: u64 = 2500;
    const K: usize = 10;
    let metric = DistanceMetric::EuclideanSq;
    let mut data = Clusters::new(4, DIM, 25);
    let vectors: Model = (0..SIZE)
        .map(|id| (id, data.next_in(id as usize % 25)))
        .collect();
    let db = memory_db();
    fill(&db, &EUCLIDEAN, &vectors);
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_graph_index(&EUCLIDEAN).unwrap();
        for id in 0..SIZE {
            // Without a relation to the position
            index
                .insert_metadata(id, &number(id * 1009 % SIZE))
                .unwrap();
        }
    }
    txn.commit().unwrap();

    let txn = db.begin_read().unwrap();
    let index = txn.open_graph_index(&EUCLIDEAN).unwrap();
    for matching in [SIZE, SIZE / 2, SIZE / 10, SIZE / 50, 12, 3, 0] {
        let matches = |id: u64| id * 1009 % SIZE < matching;
        let filter = MetadataFilter::Lt("n".into(), MetadataValue::U64(matching));
        let mut allowed: Vec<u64> = (0..SIZE).filter(|id| matches(*id)).collect();
        // In no order, with duplicates and ids that do not exist
        allowed.reverse();
        allowed.extend([SIZE + 5, SIZE + 9]);
        allowed.extend(allowed.clone());
        let params = GraphSearchParams::top_k(K);
        let mut right = [0; 3];
        let mut total = 0;
        for i in 0..30 {
            let query = data.next_in(i % 25);
            let truth = nearest(metric, &vectors, &query, K, matches);
            total += truth.len();
            let results = [
                index
                    .search(&txn, &query, &params.clone().with_filter(filter.clone()))
                    .unwrap(),
                index.search_ids(&txn, &query, &params, &allowed).unwrap(),
                index.search_where(&txn, &query, &params, matches).unwrap(),
            ];
            for (found, right) in results.iter().zip(&mut right) {
                assert_eq!(found.len(), truth.len());
                assert!(found.iter().all(|x| matches(x.key)));
                check_results(metric, &vectors, &query, found);
                *right += hits(found, &truth);
            }
        }
        for right in right {
            assert!(
                right as f64 >= 0.95 * total as f64,
                "{matching} matching: {right} of {total}"
            );
        }
    }

    // Only one cluster matches, and the query is in another one.
    for cluster in 0..25 {
        let matches = |id: u64| id % 25 == cluster;
        let query = data.next_in((cluster as usize + 1) % 25);
        let found = index
            .search_where(&txn, &query, &GraphSearchParams::top_k(K), matches)
            .unwrap();
        let truth = nearest(metric, &vectors, &query, K, matches);
        assert_eq!(found.len(), K);
        assert!(found.iter().all(|x| matches(x.key)));
        assert!(hits(&found, &truth) >= K - 1);
    }

    // All filters at once
    let filter = MetadataFilter::Lt("n".into(), MetadataValue::U64(SIZE / 2));
    let allowed: Vec<u64> = (0..SIZE / 2).collect();
    let params = GraphSearchParams::top_k(K).with_filter(filter);
    let found = index
        .search_ids(&txn, &data.next(), &params, &allowed)
        .unwrap();
    assert_eq!(found.len(), K);
    for x in found {
        assert!(x.key < SIZE / 2 && x.key * 1009 % SIZE < SIZE / 2);
    }
}

#[test]
fn vectors_without_metadata_do_not_match() {
    let mut data = Clusters::new(5, DIM, 5);
    let vectors: Model = (0..300).map(|id| (id, data.next())).collect();
    let db = memory_db();
    fill(&db, &EUCLIDEAN, &vectors);
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_graph_index(&EUCLIDEAN).unwrap();
    for id in 0..5 {
        index.insert_metadata(id, &number(1)).unwrap();
    }
    index.remove_metadata(4).unwrap();
    // Goes away with its vector, also if there is a new one
    index.remove(3).unwrap();
    index.insert(3, &vectors[&3]).unwrap();
    // Stays if the vector changes
    index.insert(2, &vectors[&200]).unwrap();
    assert!(index.insert_metadata(999, &number(1)).is_err());

    let query = data.next();
    let is_one = MetadataFilter::Eq("n".into(), MetadataValue::U64(1));
    let not_two = MetadataFilter::Ne("n".into(), MetadataValue::U64(2));
    for filter in [is_one, not_two] {
        for ef in [16, 4096] {
            let params = GraphSearchParams::top_k(10)
                .with_filter(filter.clone())
                .with_ef(ef);
            let mut ids: Vec<u64> = (index.search(&query, &params).unwrap().iter())
                .map(|x| x.key)
                .collect();
            ids.sort_unstable();
            assert_eq!(ids, [0, 1, 2]);
        }
    }
}

#[test]
fn maximum_distance() {
    for metric in [
        DistanceMetric::EuclideanSq,
        DistanceMetric::Cosine,
        DistanceMetric::DotProduct,
    ] {
        let mut data = Clusters::new(6, DIM, 5);
        let vectors: Model = (0..400).map(|id| (id, data.next())).collect();
        let db = memory_db();
        fill(&db, &index(metric), &vectors);
        let txn = db.begin_read().unwrap();
        let index = txn.open_graph_index(&index(metric)).unwrap();
        let query = data.next();
        let all = index
            .search(&txn, &query, &GraphSearchParams::top_k(10))
            .unwrap();
        let limit = all[4].distance;
        let params = GraphSearchParams::top_k(10);
        let found = index
            .search(&txn, &query, &params.clone().with_max_distance(limit))
            .unwrap();
        assert_eq!(found, all[..5]);
        let below_all = params.clone().with_max_distance(all[0].distance - 1.0);
        assert!(index.search(&txn, &query, &below_all).unwrap().is_empty());
        let not_a_number = params.clone().with_max_distance(f32::NAN);
        assert!(index.search(&txn, &query, &not_a_number).is_err());
        let params = match metric {
            DistanceMetric::Cosine => params.with_min_cosine_similarity(1.0 - limit - 1e-6),
            DistanceMetric::DotProduct => params.with_min_dot_product(-limit),
            _ => continue,
        };
        assert_eq!(index.search(&txn, &query, &params).unwrap(), all[..5]);
    }
}

#[test]
fn rejects_invalid_vectors_without_a_change() {
    for metric in [
        DistanceMetric::EuclideanSq,
        DistanceMetric::Cosine,
        DistanceMetric::DotProduct,
    ] {
        let definition = GraphIndexDefinition::new("small", 3, metric);
        let db = memory_db();
        let txn = db.begin_write().unwrap();
        let mut index = txn.open_graph_index(&definition).unwrap();
        index.insert(1, &[1.0, 2.0, 3.0]).unwrap();
        let mut invalid: Vec<Vec<f32>> = vec![
            vec![],
            vec![1.0, 2.0],
            vec![1.0; 4],
            vec![1.0, f32::NAN, 1.0],
            vec![f32::INFINITY, 1.0, 1.0],
            vec![1.0, 1.0, f32::NEG_INFINITY],
        ];
        if metric == DistanceMetric::Cosine {
            invalid.push(vec![0.0; 3]);
        } else {
            invalid.push(vec![f32::MAX; 3]);
        }
        for vector in &invalid {
            assert!(index.insert(1, vector).is_err());
            assert!(index.insert(2, vector).is_err());
            assert!(index.search(vector, &GraphSearchParams::top_k(1)).is_err());
        }
        assert!(matches!(
            index.insert(2, &[1.0]),
            Err(StorageError::DimensionMismatch {
                expected: 3,
                actual: 1,
                ..
            })
        ));
        assert_eq!(index.config().num_vectors, 1);
        // The ones before the invalid one remain
        let batch = vec![
            (5, vec![1.0; 3]),
            (6, invalid[3].clone()),
            (7, vec![1.0; 3]),
        ];
        assert!(index.insert_batch(batch).is_err());
        assert_eq!(index.config().num_vectors, 2);
        assert!(index.get(5).unwrap().is_some());
        assert!(index.get(6).unwrap().is_none());
        index.verify().unwrap();
    }
}

#[test]
fn extreme_lengths_with_cosine() {
    let definition = GraphIndexDefinition::new("small", 3, DistanceMetric::Cosine);
    let db = memory_db();
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_graph_index(&definition).unwrap();
    index.insert(1, &[1e-44, 0.0, 0.0]).unwrap();
    index.insert(2, &[0.0, f32::MAX, 0.0]).unwrap();
    index.insert(3, &[0.0, 0.0, -1e-30]).unwrap();
    for (id, query) in [
        (1, [5.0, 0.0, 0.0]),
        (2, [0.0, 1e-44, 0.0]),
        (3, [0.0, 0.0, f32::MIN]),
    ] {
        let found = index.search(&query, &GraphSearchParams::top_k(1)).unwrap();
        assert_eq!(found[0].key, id);
        assert!(found[0].distance < 1e-6);
    }
}

#[test]
fn rejects_invalid_definitions() {
    const NEW: GraphIndexDefinition = GraphIndexDefinition::new("a", 8, DistanceMetric::Cosine);
    let db = memory_db();
    let txn = db.begin_write().unwrap();
    for definition in [
        GraphIndexDefinition::new("a", 0, DistanceMetric::Cosine),
        GraphIndexDefinition::new("a", 1 << 20, DistanceMetric::Cosine),
        GraphIndexDefinition::new("a", 8, DistanceMetric::Manhattan),
        NEW.with_links(0),
        NEW.with_links(3).with_max_degree(3),
        NEW.with_max_degree(10_000),
        NEW.with_ef_construction(1),
        NEW.with_ef_search(0),
        NEW.with_ef_search(1 << 20),
    ] {
        assert!(txn.open_graph_index(&definition).is_err());
    }
    txn.open_graph_index(&NEW).unwrap();
    let other_metric = GraphIndexDefinition::new("a", 8, DistanceMetric::DotProduct);
    let other_dim = GraphIndexDefinition::new("a", 9, DistanceMetric::Cosine);
    assert!(txn.open_graph_index(&other_metric).is_err());
    assert!(txn.open_graph_index(&other_dim).is_err());
    // Other settings are those of the existing index
    let index = txn.open_graph_index(&NEW.with_links(5)).unwrap();
    assert_eq!(index.config().links, 12);
    drop(index);
    txn.commit().unwrap();
    let txn = db.begin_read().unwrap();
    assert!(txn.open_graph_index(&other_metric).is_err());
    let missing = GraphIndexDefinition::new("b", 8, DistanceMetric::Cosine);
    assert!(txn.open_graph_index(&missing).is_err());
}

#[test]
#[should_panic(expected = "reserved for internal use")]
fn table_names_are_reserved() {
    let _ = shodh_redb::TableDefinition::<u64, u64>::new("__graph:test:nodes");
}

/// More equal vectors than a node can have links
#[test]
fn equal_vectors() {
    let mut data = Clusters::new(7, DIM, 5);
    let same = data.next();
    let mut vectors: Model = (0..300).map(|id| (id, same.clone())).collect();
    vectors.extend((300..700).map(|id| (id, data.next())));
    let db = memory_db();
    fill(&db, &EUCLIDEAN, &vectors);
    let queries: Vec<_> = (0..40).map(|_| data.next()).collect();
    let recall = recall(
        &db,
        &EUCLIDEAN,
        DistanceMetric::EuclideanSq,
        &vectors,
        &queries,
    );
    assert!(recall >= 0.95, "recall@10 is {recall}");
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_graph_index(&EUCLIDEAN).unwrap();
        let found = index.search(&same, &GraphSearchParams::top_k(120)).unwrap();
        assert_eq!(found.len(), 120);
        let equal = found.iter().filter(|x| x.distance == 0.0).count();
        assert_eq!(equal, 120);
        index.verify().unwrap();
        assert_eq!(index.remove_batch(0..290).unwrap(), 290);
        index.verify().unwrap();
        let found = index.search(&same, &GraphSearchParams::top_k(10)).unwrap();
        assert!(found.iter().all(|x| x.distance == 0.0));
    }
    txn.commit().unwrap();
}

#[test]
fn remove_everything_and_start_again() {
    let mut data = Clusters::new(8, DIM, 5);
    let vectors: Model = (0..400).map(|id| (id, data.next())).collect();
    let db = memory_db();
    for _ in 0..2 {
        fill(&db, &EUCLIDEAN, &vectors);
        let txn = db.begin_write().unwrap();
        {
            // From the first on, which is where searches begin at some time
            let mut index = txn.open_graph_index(&EUCLIDEAN).unwrap();
            for id in 0..400 {
                assert!(index.remove(id).unwrap());
                if id % 20 == 0 {
                    index.verify().unwrap();
                }
                let found = index
                    .search(&vectors[&id], &GraphSearchParams::top_k(3).with_ef(8))
                    .unwrap();
                assert_eq!(found.len() as u64, (399 - id).min(3));
                assert!(found.iter().all(|x| x.key > id));
            }
            assert_eq!(index.config().num_vectors, 0);
        }
        txn.commit().unwrap();
    }
}

#[test]
fn snapshots_and_aborts() {
    let mut data = Clusters::new(9, DIM, 5);
    let mut vectors: Model = (0..500).map(|id| (id, data.next())).collect();
    let db = memory_db();
    fill(&db, &EUCLIDEAN, &vectors);
    let query = data.next();
    let params = GraphSearchParams::top_k(10);

    let old = db.begin_read().unwrap();
    let old_index = old.open_graph_index(&EUCLIDEAN).unwrap();
    let before = old_index.search(&old, &query, &params).unwrap();

    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_graph_index(&EUCLIDEAN).unwrap();
        index.remove_batch(0..250).unwrap();
        index.insert(1000, &query).unwrap();
        // Visible in the transaction
        let found = index.search(&query, &params).unwrap();
        assert_eq!((found[0].key, found[0].distance), (1000, 0.0));
    }
    txn.abort().unwrap();
    let txn = db.begin_read().unwrap();
    let index = txn.open_graph_index(&EUCLIDEAN).unwrap();
    assert_eq!(index.search(&txn, &query, &params).unwrap(), before);
    index.verify(&txn).unwrap();

    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_graph_index(&EUCLIDEAN).unwrap();
        index.remove_batch(0..250).unwrap();
        index.insert(1000, &query).unwrap();
        // Also through another handle that was opened before the change
        let mut first = txn.open_graph_index(&EUCLIDEAN).unwrap();
        index.insert(1001, &query).unwrap();
        first.insert(1002, &query).unwrap();
        index.verify().unwrap();
    }
    txn.commit().unwrap();
    vectors.retain(|id, _| *id >= 250);
    vectors.extend((1000..1003).map(|id| (id, query.clone())));

    assert_eq!(old_index.search(&old, &query, &params).unwrap(), before);
    old_index.verify(&old).unwrap();
    let new = db.begin_read().unwrap();
    // The transaction decides, not when the index was opened
    let found = old_index.search(&new, &query, &params).unwrap();
    check_results(DistanceMetric::EuclideanSq, &vectors, &query, &found);
    assert_eq!(found[0].distance, 0.0);
}

#[test]
fn an_equal_vector_changes_nothing() {
    let definition = GraphIndexDefinition::new("small", 3, DistanceMetric::Cosine);
    let db = memory_db();
    let txn = db.begin_write().unwrap();
    let mut index = txn.open_graph_index(&definition).unwrap();
    index.insert(1, &[1.0, 2.0, 3.0]).unwrap();
    index.insert(2, &[3.0, 2.0, 3.0]).unwrap();
    let before = index.config().clone();
    index.insert(1, &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(*index.config(), before);
    index.insert(1, &[1.0, 2.0, -3.0]).unwrap();
    assert_ne!(*index.config(), before);
    assert_eq!(index.config().num_vectors, 2);
}

fn open(disk: &Disk) -> Result<Database, Error> {
    let mut builder = Builder::new();
    builder.set_cache_size(256 * 1024);
    builder.set_region_size(1024 * 1024);
    Ok(builder.create_with_backend(disk.clone())?)
}

/// After a power cut there is the index of one commit, complete.
#[test]
fn power_cuts() {
    const SMALL: GraphIndexDefinition =
        GraphIndexDefinition::new("small", 16, DistanceMetric::EuclideanSq)
            .with_ef_construction(16);
    let mut data = Clusters::new(10, 16, 4);
    let mut random = Random(1);
    let disk = Disk::new(Vec::new());
    let db = open(&disk).unwrap();
    let mut model = Model::new();
    // (content, operations when it began, operations when it was durable)
    let mut commits = vec![(model.clone(), 0, disk.operations())];
    for step in 0..9u64 {
        let begin = disk.operations();
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_graph_index(&SMALL).unwrap();
            let new: Vec<_> = (0..12).map(|_| (random.below(80), data.next())).collect();
            index.insert_batch(new.iter().cloned()).unwrap();
            model.extend(new);
            let gone: Vec<u64> = (0..6).map(|_| random.below(80)).collect();
            index.remove_batch(gone.iter().copied()).unwrap();
            model.retain(|id, _| !gone.contains(id));
        }
        if step % 4 == 3 {
            let before = commits.last().unwrap().0.clone();
            txn.abort().unwrap();
            model = before;
            continue;
        }
        txn.commit().unwrap();
        commits.push((model.clone(), begin, disk.operations()));
    }

    let end = disk.operations();
    let mut cuts = disk.power_cuts();
    for operations in commits[0].2..=end {
        cuts.advance_to(operations);
        let losses = [
            Loss::Nothing,
            Loss::Everything,
            Loss::Random(operations as u64),
        ];
        for loss in losses {
            let db = open(&Disk::new(cuts.image(loss))).unwrap();
            let last = commits.iter().rposition(|x| x.2 <= operations).unwrap();
            let txn = db.begin_read().unwrap();
            let content = match txn.open_graph_index(&SMALL) {
                // Before the first commit
                Err(_) => {
                    assert_eq!(last, 0);
                    continue;
                }
                Ok(index) => {
                    index.verify(&txn).unwrap();
                    let mut content = Model::new();
                    for id in 0..80 {
                        if let Some(vector) = index.get(&txn, id).unwrap() {
                            content.insert(id, vector);
                        }
                    }
                    content
                }
            };
            let possible = commits[last..].iter().take_while(|x| x.1 <= operations);
            assert!(
                possible.into_iter().any(|x| x.0 == content),
                "{loss:?} after {operations} operations"
            );
        }
    }
}

// proptest does not compile for WASI
#[cfg(not(target_os = "wasi"))]
mod model {
    use super::*;
    use proptest::prelude::*;

    #[derive(Debug, Clone)]
    enum Operation {
        Insert(u64, [i8; 4]),
        InsertBatch(Vec<(u64, [i8; 4])>),
        Remove(u64),
        RemoveBatch(Vec<u64>),
        Label(u64, u64),
        Clear,
        Commit,
        Abort,
    }

    // Few ids and values, so that there are replaced and equal vectors
    fn id() -> impl Strategy<Value = u64> {
        0u64..40
    }

    fn vector() -> impl Strategy<Value = [i8; 4]> {
        prop::array::uniform4(-3i8..=3).prop_filter("zero", |x| *x != [0; 4])
    }

    fn operation() -> impl Strategy<Value = Operation> {
        prop_oneof![
            6 => (id(), vector()).prop_map(|(id, v)| Operation::Insert(id, v)),
            3 => prop::collection::vec((id(), vector()), 0..30).prop_map(Operation::InsertBatch),
            4 => id().prop_map(Operation::Remove),
            1 => prop::collection::vec(id(), 0..20).prop_map(Operation::RemoveBatch),
            2 => (id(), 0u64..3).prop_map(|(id, label)| Operation::Label(id, label)),
            1 => Just(Operation::Clear),
            2 => Just(Operation::Commit),
            1 => Just(Operation::Abort),
        ]
    }

    type Entries = BTreeMap<u64, (Vec<f32>, Option<u64>)>;

    fn floats(vector: [i8; 4]) -> Vec<f32> {
        vector.iter().map(|x| f32::from(*x)).collect()
    }

    fn put(entries: &mut Entries, id: u64, vector: [i8; 4]) {
        let label = entries.get(&id).and_then(|x| x.1);
        entries.insert(id, (floats(vector), label));
    }

    fn check(db: &Database, definition: &GraphIndexDefinition, entries: &Entries, query: &[f32]) {
        let metric = definition_metric(definition);
        let txn = db.begin_read().unwrap();
        let Ok(index) = txn.open_graph_index(definition) else {
            assert!(entries.is_empty());
            return;
        };
        index.verify(&txn).unwrap();
        assert_eq!(index.config().num_vectors, entries.len() as u64);
        let vectors: Model = entries.iter().map(|(id, x)| (*id, x.0.clone())).collect();
        for label in [None, Some(0), Some(2)] {
            let matches = |id: u64| label.is_none() || entries[&id].1 == label;
            let truth = nearest(metric, &vectors, query, 5, matches);
            // A narrow walk, and comparing all
            for ef in [1, 100] {
                let mut params = GraphSearchParams::top_k(5).with_ef(ef);
                if let Some(label) = label {
                    params = params
                        .with_filter(MetadataFilter::Eq("n".into(), MetadataValue::U64(label)));
                }
                let found = index.search(&txn, query, &params).unwrap();
                assert_eq!(found.len(), truth.len());
                assert!(found.iter().all(|x| matches(x.key)));
                check_results(metric, &vectors, query, &found);
                if ef == 100 {
                    assert_eq!(hits(&found, &truth), truth.len());
                }
            }
        }
    }

    fn definition_metric(definition: &GraphIndexDefinition) -> DistanceMetric {
        match definition.name() {
            "Cosine" => DistanceMetric::Cosine,
            "DotProduct" => DistanceMetric::DotProduct,
            _ => DistanceMetric::EuclideanSq,
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(60))]

        #[test]
        fn behaves_like_a_map(
            operations in prop::collection::vec(operation(), 1..60),
            query in vector(),
            metric in 0..3,
            seed in any::<u64>(),
            memory in prop_oneof![Just(0usize), Just(2000), Just(1 << 20)],
        ) {
            let (name, metric) = match metric {
                0 => ("Cosine", DistanceMetric::Cosine),
                1 => ("DotProduct", DistanceMetric::DotProduct),
                _ => ("EuclideanSq", DistanceMetric::EuclideanSq),
            };
            // Few links, so that nodes are full
            let definition = GraphIndexDefinition::new(name, 4, metric)
                .with_links(3)
                .with_max_degree(4)
                .with_ef_construction(8)
                .with_seed(seed);
            let query = floats(query);
            let db = memory_db();
            let mut committed = Entries::new();
            let mut entries = Entries::new();
            let mut txn = db.begin_write().unwrap();
            for operation in operations.into_iter().chain([Operation::Commit]) {
                if matches!(operation, Operation::Commit | Operation::Abort) {
                    if matches!(operation, Operation::Commit) {
                        txn.commit().unwrap();
                        committed.clone_from(&entries);
                    } else {
                        txn.abort().unwrap();
                        entries.clone_from(&committed);
                    }
                    check(&db, &definition, &committed, &query);
                    txn = db.begin_write().unwrap();
                    continue;
                }
                let mut index = txn.open_graph_index(&definition).unwrap();
                index.set_batch_memory(memory);
                match operation {
                    Operation::Insert(id, vector) => {
                        index.insert(id, &floats(vector)).unwrap();
                        put(&mut entries, id, vector);
                    }
                    Operation::InsertBatch(batch) => {
                        let before = entries.len();
                        for (id, vector) in &batch {
                            put(&mut entries, *id, *vector);
                        }
                        let new = index
                            .insert_batch(batch.into_iter().map(|(id, v)| (id, floats(v))))
                            .unwrap();
                        assert_eq!(new, (entries.len() - before) as u64);
                    }
                    Operation::Remove(id) => {
                        assert_eq!(index.remove(id).unwrap(), entries.remove(&id).is_some());
                    }
                    Operation::RemoveBatch(ids) => {
                        let before = entries.len();
                        entries.retain(|id, _| !ids.contains(id));
                        let removed = index.remove_batch(ids).unwrap();
                        assert_eq!(removed, (before - entries.len()) as u64);
                    }
                    Operation::Label(id, label) => {
                        let result = index.insert_metadata(id, &number(label));
                        if let Some(entry) = entries.get_mut(&id) {
                            result.unwrap();
                            entry.1 = Some(label);
                        } else {
                            assert!(result.is_err());
                        }
                    }
                    Operation::Clear => {
                        index.clear().unwrap();
                        entries.clear();
                    }
                    Operation::Commit | Operation::Abort => unreachable!(),
                }
            }
        }
    }
}
