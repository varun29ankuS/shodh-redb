//! The memory of a search in a graph index does not grow with the index.
//!
//! In a file of its own, because it counts all allocations of the process.

#[path = "common/memory.rs"]
mod memory;
#[path = "common/vectors.rs"]
mod vectors;

use memory::peak_memory;
use shodh_redb::{
    Builder, Database, DistanceMetric, GraphIndexDefinition, GraphSearchParams, ReadableDatabase,
};
use vectors::Clusters;

const INDEX: GraphIndexDefinition =
    GraphIndexDefinition::new("test", 32, DistanceMetric::EuclideanSq);

fn create_tempfile() -> tempfile::NamedTempFile {
    if cfg!(target_os = "wasi") {
        tempfile::NamedTempFile::new_in("/tmp").unwrap()
    } else {
        tempfile::NamedTempFile::new().unwrap()
    }
}

fn create(file: &tempfile::NamedTempFile, data: &mut Clusters, vectors: u64) -> Database {
    let db = Builder::new()
        .set_cache_size(256 * 1024)
        .create(file.path())
        .unwrap();
    let txn = db.begin_write().unwrap();
    txn.open_graph_index(&INDEX)
        .unwrap()
        .insert_batch((0..vectors).map(|id| (id, data.next())))
        .unwrap();
    txn.commit().unwrap();
    db
}

/// The most memory that any of some searches takes, once the page cache is full
fn search_memory(db: &Database, queries: &[Vec<f32>], every: u64) -> usize {
    let txn = db.begin_read().unwrap();
    let index = txn.open_graph_index(&INDEX).unwrap();
    let params = GraphSearchParams::top_k(10);
    let mut most = 0;
    for round in 0..2 {
        for query in queries {
            let (found, memory) = peak_memory(|| {
                index
                    .search_where(&txn, query, &params, |id| id % every == 0)
                    .unwrap()
            });
            assert_eq!(found.len(), 10);
            if round == 1 {
                most = most.max(memory);
            }
        }
    }
    most
}

#[test]
fn search_memory_does_not_depend_on_the_size() {
    let mut data = Clusters::new(1, 32, 10);
    let queries: Vec<_> = (0..30).map(|_| data.next()).collect();
    let files = [create_tempfile(), create_tempfile()];
    let small = create(&files[0], &mut data, 500);
    let large = create(&files[1], &mut data, 4000);
    for every in [1, 5, 50] {
        let (small, large) = (
            search_memory(&small, &queries, every),
            search_memory(&large, &queries, every),
        );
        println!("one in {every} matches: {small} and {large} bytes");
        // Eight times the vectors. The large index has more nodes with all the
        // links they may have, and sizes of collections are powers of two.
        assert!(large < small.max(256 * 1024) * 2, "{small}, then {large}");
        assert!(large < 1024 * 1024);
    }
}
