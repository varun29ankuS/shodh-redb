//! What it costs to change a trained vector index, and what that means for searches.
//! Run with `cargo test --release --test ivfpq_insert_cost_tests -- --ignored --nocapture`.

use shodh_redb::{
    BackendError, Builder, Database, DistanceMetric, IvfPqIndexDefinition, ReadableDatabase,
    ReadableTableMetadata, SearchParams, StorageBackend, TableHandle, backends::InMemoryBackend,
};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const DIM: usize = 384;
const CLUSTERS: u64 = 64;
const PER_CLUSTER: u64 = 1000;
static PLAIN: IvfPqIndexDefinition = IvfPqIndexDefinition::new(
    "vectors",
    DIM as u32,
    CLUSTERS as u32,
    48,
    DistanceMetric::EuclideanSq,
);
static RAW: IvfPqIndexDefinition = IvfPqIndexDefinition::new(
    "vectors",
    DIM as u32,
    CLUSTERS as u32,
    48,
    DistanceMetric::EuclideanSq,
)
.with_raw_vectors();

#[derive(Debug)]
struct Counting {
    inner: InMemoryBackend,
    written: Arc<AtomicU64>,
}

impl StorageBackend for Counting {
    fn len(&self) -> Result<u64, BackendError> {
        self.inner.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.inner.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.written.fetch_add(data.len() as u64, Ordering::Relaxed);
        self.inner.write(offset, data)
    }
}

/// A vector near one of the centers
fn vector(id: u64) -> Vec<f32> {
    let random = |seed: u64| {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        std::iter::repeat_with(move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
    };
    random(1 << 40 | (id % CLUSTERS))
        .zip(random(id + 1))
        .map(|(center, offset)| center * 2.0 + offset)
        .take(DIM)
        .collect()
}

struct Index {
    db: Database,
    definition: &'static IvfPqIndexDefinition,
    written: Arc<AtomicU64>,
}

impl Index {
    fn new(definition: &'static IvfPqIndexDefinition, ids: std::ops::Range<u64>) -> Self {
        let written = Arc::new(AtomicU64::new(0));
        let mut builder = Builder::new();
        builder.set_cache_size(1 << 30);
        let db = builder
            .create_with_backend(Counting {
                inner: InMemoryBackend::new(),
                written: written.clone(),
            })
            .unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(definition).unwrap();
            let sample = (0..CLUSTERS * 40).map(|id| (id, vector(id)));
            index.train(sample, 5).unwrap();
            index.insert_batch(ids.map(|id| (id, vector(id)))).unwrap();
        }
        txn.commit().unwrap();
        Self {
            db,
            definition,
            written,
        }
    }

    /// Commits after each change, and prints what they cost.
    fn change(&self, name: &str, vectors: u64, changes: impl Iterator<Item = Vec<Change>>) {
        let before = self.written.load(Ordering::Relaxed);
        let mut times = vec![];
        for changes in changes {
            let vectors: Vec<_> = changes
                .iter()
                .map(|change| match change {
                    Change::Insert(id, seed) => (*id, Some(vector(*seed))),
                    Change::Remove(id) => (*id, None),
                })
                .collect();
            let start = Instant::now();
            let txn = self.db.begin_write().unwrap();
            {
                let mut index = txn.open_ivfpq_index(self.definition).unwrap();
                if let [(id, vector)] = &vectors[..] {
                    match vector {
                        Some(vector) => index.insert(*id, vector).unwrap(),
                        None => assert!(index.remove(*id).unwrap()),
                    }
                } else {
                    let vectors = vectors.into_iter().map(|(id, x)| (id, x.unwrap()));
                    index.insert_batch(vectors).unwrap();
                }
            }
            txn.commit().unwrap();
            times.push(start.elapsed());
        }
        let bytes = self.written.load(Ordering::Relaxed) - before;
        times.sort();
        println!(
            "  {name:<30} {:>8} bytes per vector, median {:?}, longest {:?}",
            bytes / vectors,
            times[times.len() / 2],
            times[times.len() - 1],
        );
    }

    /// Rows that are not in the blob of their cluster, if the index has such
    fn unmerged(&self) -> u64 {
        let txn = self.db.begin_read().unwrap();
        let tables: Vec<_> = txn.list_tables().unwrap().collect();
        tables
            .into_iter()
            .find(|table| table.name().ends_with(":recent"))
            .map_or(0, |table| {
                txn.open_untyped_table(table).unwrap().len().unwrap()
            })
    }

    fn search(&self, params: &SearchParams) -> Duration {
        let txn = self.db.begin_read().unwrap();
        let index = txn.open_ivfpq_index(self.definition).unwrap();
        let queries: Vec<_> = (0..20).map(|i| vector((1 << 30) + i)).collect();
        // The fastest of several rounds, since anything else can only slow it down
        (0..5)
            .map(|_| {
                let start = Instant::now();
                for query in &queries {
                    black_box(index.search(&txn, query, params).unwrap());
                }
                start.elapsed() / queries.len() as u32
            })
            .min()
            .unwrap()
    }
}

enum Change {
    /// An id, and what to make its vector from
    Insert(u64, u64),
    Remove(u64),
}
use Change::{Insert, Remove};

#[test]
#[ignore = "a measurement"]
fn cost_of_changes() {
    let count = CLUSTERS * PER_CLUSTER;
    for definition in [&PLAIN, &RAW] {
        println!("raw vectors: {}", definition.to_config().store_raw_vectors);
        let small = Index::new(definition, 0..0);
        small.change(
            "into an empty index",
            100,
            (0..100).map(|i| vec![Insert(i, i)]),
        );
        drop(small);
        let index = Index::new(definition, 0..count);
        let singles = 8000;
        index.change(
            "single",
            singles,
            (0..singles).map(|i| vec![Insert(count + i, count + i)]),
        );
        index.change(
            "single, replaced",
            4000,
            (0..4000).map(|i| vec![Insert(i, count + i * 7)]),
        );
        index.change(
            "single, removed",
            4000,
            (4000..8000).map(|i| vec![Remove(i)]),
        );
        let from = 10 * count;
        index.change(
            "100 in a batch",
            20_000,
            (0..200).map(|batch| {
                (0..100)
                    .map(|i| from + batch * 100 + i)
                    .map(|id| Insert(id, id))
                    .collect()
            }),
        );
    }
}

#[test]
#[ignore = "a measurement"]
fn cost_for_searches() {
    // Small clusters can have the most rows in proportion
    for per_cluster in [40, PER_CLUSTER] {
        compare_searches(per_cluster);
    }
}

fn compare_searches(per_cluster: u64) {
    let count = CLUSTERS * per_cluster;
    let index = Index::new(&RAW, 0..count);
    // In each cluster, find out how many rows are merged at once, and insert one less
    let mut next = count;
    let mut insert = |cluster: u64| {
        let id = next / CLUSTERS * CLUSTERS + cluster;
        next += CLUSTERS;
        let txn = index.db.begin_write().unwrap();
        txn.open_ivfpq_index(&RAW)
            .unwrap()
            .insert(id, &vector(id))
            .unwrap();
        txn.commit().unwrap();
        id
    };
    let mut ids: Vec<u64> = (0..count).collect();
    for cluster in 0..CLUSTERS {
        // Training can have divided a center, so its vectors can be in two clusters
        let mut before = index.unmerged();
        let merged = loop {
            ids.push(insert(cluster));
            let now = index.unmerged();
            if now < before {
                break before - now;
            }
            before = now;
        };
        for _ in 0..merged {
            ids.push(insert(cluster));
        }
    }
    let unmerged = index.unmerged();

    println!("{} vectors, {unmerged} unmerged", ids.len());
    // Close to the most there can be, which is a 32nd
    assert!(unmerged > ids.len() as u64 / 40, "{unmerged}");

    // The same content in the same order, but everything is in the clusters
    let merged = Index::new(&RAW, 0..0);
    let insert_all = |index: &Index| {
        let txn = index.db.begin_write().unwrap();
        txn.open_ivfpq_index(&RAW)
            .unwrap()
            .insert_batch(ids.iter().map(|id| (*id, vector(*id))))
            .unwrap();
        txn.commit().unwrap();
        assert_eq!(index.unmerged(), 0);
    };
    insert_all(&merged);
    let compare = || {
        for (nprobe, rerank) in [(1, false), (8, false), (64, false), (8, true)] {
            let mut params = SearchParams::top_k(10);
            params.nprobe = nprobe;
            params.candidates = 100;
            params.rerank = rerank;
            // Alternating, so that a slow moment does not hit only one
            let (mut reference, mut time) = (Duration::MAX, Duration::MAX);
            for _ in 0..8 {
                reference = reference.min(merged.search(&params));
                time = time.min(index.search(&params));
            }
            println!(
                "  nprobe {nprobe:>2}, rerank {rerank:<5}: {time:?}, {:+.1} % compared with {reference:?}",
                (time.as_secs_f64() / reference.as_secs_f64() - 1.0) * 100.0,
            );
        }
    };
    println!("compared with an index that was written at once:");
    compare();
    insert_all(&index);
    println!("the same after merging, to see how much is caused by something else:");
    compare();
}
