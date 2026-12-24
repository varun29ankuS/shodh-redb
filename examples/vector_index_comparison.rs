//! Compares the graph index and the IVF-PQ index on the same data.
//!
//! `cargo run --release --example vector_index_comparison -- [vectors] [dimensions] [metric] [indexes]`
//!
//! `metric` is `euclidean`, `cosine` or `dot`. `indexes` is `both`, `ivfpq`,
//! `graph`, which also measures filters, or `churn`, which measures the graph
//! index again after replacing its vectors. Prints recall@10, the ratio of true to found distances, queries
//! per second, reads and writes, and the most memory a search took. The counts of reads and writes do not depend on
//! what else the computer does.

#[path = "../tests/common/memory.rs"]
mod memory;
#[path = "../tests/common/vectors.rs"]
mod vectors;

use memory::peak_memory;
use shodh_redb::backends::FileBackend;
use shodh_redb::{
    BackendError, Builder, Database, DistanceMetric, GraphIndexDefinition, GraphSearchParams,
    IvfPqIndexDefinition, MetadataFilter, MetadataMap, MetadataValue, Neighbor, ReadTransaction,
    ReadableDatabase, SearchParams, StorageBackend,
};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use vectors::Clusters;

const K: usize = 10;
const QUERIES: usize = 200;
/// Vectors in each transaction while building
const BATCH: usize = 1000;
const SMALL_CACHE: usize = 4 * 1024 * 1024;
const LARGE_CACHE: usize = 1024 * 1024 * 1024;

#[derive(Debug, Default)]
struct Counts {
    reads: AtomicU64,
    read_bytes: AtomicU64,
    written_bytes: AtomicU64,
}

#[derive(Debug)]
struct Counted {
    file: FileBackend,
    counts: Arc<Counts>,
}

impl StorageBackend for Counted {
    fn len(&self) -> Result<u64, BackendError> {
        self.file.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.counts.reads.fetch_add(1, Ordering::Relaxed);
        self.counts
            .read_bytes
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        self.file.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.file.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.file.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.counts
            .written_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        self.file.write(offset, data)
    }
}

fn open(path: &Path, cache: usize) -> (Database, Arc<Counts>) {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .unwrap();
    let counts = Arc::new(Counts::default());
    let backend = Counted {
        file: FileBackend::new(file).unwrap(),
        counts: counts.clone(),
    };
    let db = Builder::new()
        .set_cache_size(cache)
        .create_with_backend(backend)
        .unwrap();
    (db, counts)
}

struct Data {
    metric: DistanceMetric,
    vectors: Vec<Vec<f32>>,
    /// For the single inserts
    more: Vec<Vec<f32>>,
    queries: Vec<Vec<f32>>,
    truth: Vec<Vec<f32>>,
}

impl Data {
    /// The smallest distances from each query, among the vectors whose id matches
    fn truth(&self, matches: impl Fn(u64) -> bool) -> Vec<Vec<f32>> {
        self.queries
            .iter()
            .map(|query| {
                let mut distances: Vec<f32> = (0..)
                    .zip(self.vectors.iter().chain(&self.more))
                    .filter(|(id, _)| matches(*id))
                    .map(|(_, x)| self.metric.compute(query, x))
                    .collect();
                distances.sort_by(f32::total_cmp);
                distances.truncate(K);
                distances
            })
            .collect()
    }
}

type Search<'a> = Box<dyn Fn(&ReadTransaction, &[f32]) -> Vec<Neighbor<u64>> + 'a>;

/// One setting of a search
struct Setting<'a> {
    name: String,
    search: Search<'a>,
}

fn measure(path: &Path, data: &Data, truth: &[Vec<f32>], settings: &[Setting<'_>]) {
    println!(
        "  {:<34} {:>9} {:>8} {:>8} {:>13} {:>13} {:>13} {:>13}",
        "", "recall@10", "ratio", "q/s", "4 MiB: q/s", "reads/query", "KiB/query", "KiB memory"
    );
    for setting in settings {
        let mut recall = 0;
        let mut ratios = Vec::new();
        let mut speeds = Vec::new();
        let mut reads = (0, 0);
        let mut memory = 0;
        for cache in [LARGE_CACHE, SMALL_CACHE] {
            let (db, counts) = open(path, cache);
            let txn = db.begin_read().unwrap();
            // The first time fills the cache.
            for query in &data.queries {
                (setting.search)(&txn, query);
            }
            let before = (
                counts.reads.load(Ordering::Relaxed),
                counts.read_bytes.load(Ordering::Relaxed),
            );
            let mut results = Vec::new();
            let start = Instant::now();
            for query in &data.queries {
                let (found, used) = peak_memory(|| (setting.search)(&txn, query));
                results.push(found);
                // With the large cache, all pages are in memory already.
                if cache == LARGE_CACHE {
                    memory = memory.max(used);
                }
            }
            speeds.push(QUERIES as f64 / start.elapsed().as_secs_f64());
            reads = (
                counts.reads.load(Ordering::Relaxed) - before.0,
                counts.read_bytes.load(Ordering::Relaxed) - before.1,
            );
            if cache == SMALL_CACHE {
                for (found, truth) in results.iter().zip(truth) {
                    let limit = truth[K - 1] + truth[K - 1].abs() * 1e-5;
                    recall += found.iter().filter(|x| x.distance <= limit).count();
                    for (x, truth) in found.iter().zip(truth) {
                        // Not meaningful for distances that can be negative
                        ratios.push(f64::from(truth.max(1e-9) / x.distance.max(1e-9)));
                    }
                }
            }
        }
        let ratio = if data.metric == DistanceMetric::DotProduct {
            "-".to_string()
        } else {
            format!("{:.4}", ratios.iter().sum::<f64>() / ratios.len() as f64)
        };
        println!(
            "  {:<34} {:>9.4} {:>8} {:>8.0} {:>13.0} {:>13.1} {:>13.0} {:>13}",
            setting.name,
            recall as f64 / (K * QUERIES) as f64,
            ratio,
            speeds[0],
            speeds[1],
            reads.0 as f64 / QUERIES as f64,
            reads.1 as f64 / 1024.0 / QUERIES as f64,
            memory / 1024,
        );
    }
}

/// Build with `insert`, which gets the first id and the vectors of a transaction.
fn build(
    path: &Path,
    data: &Data,
    start: Instant,
    insert: impl Fn(&shodh_redb::WriteTransaction, u64, &[Vec<f32>]),
) {
    let (db, counts) = open(path, LARGE_CACHE);
    let written = || counts.written_bytes.load(Ordering::Relaxed);
    let mut half = (0, 0);
    let mut id = 0;
    for batch in data.vectors.chunks(BATCH) {
        if id * 2 <= data.vectors.len() as u64 {
            half = (id, written());
        }
        let txn = db.begin_write().unwrap();
        insert(&txn, id, batch);
        txn.commit().unwrap();
        id += batch.len() as u64;
    }
    let seconds = start.elapsed().as_secs_f64();
    let per_insert = (written() - half.1) / (id - half.0);
    println!("  built in {seconds:.1} s");
    println!("  written per insert, {BATCH} in a transaction (second half): {per_insert} bytes");
    let size = |db: &Database| {
        let txn = db.begin_write().unwrap();
        let stats = txn.stats().unwrap();
        txn.abort().unwrap();
        (
            stats.allocated_pages() * stats.page_size() as u64 / 1_000_000,
            stats.stored_bytes() / 1_000_000,
        )
    };
    // Frees the pages that the last changes have replaced
    for _ in 0..3 {
        db.begin_write().unwrap().commit().unwrap();
    }
    let (allocated, stored) = size(&db);
    let (first, second) = data.more.split_at(data.more.len() / 2);
    for (more, count, name) in [
        (first, 100, "100 in a transaction"),
        (second, 1, "each in its own"),
    ] {
        let before = written();
        let start = Instant::now();
        for batch in more.chunks(count) {
            let txn = db.begin_write().unwrap();
            insert(&txn, id, batch);
            txn.commit().unwrap();
            id += batch.len() as u64;
        }
        println!(
            "  written per insert, {name}: {} bytes, {:.2} ms",
            (written() - before) / more.len() as u64,
            start.elapsed().as_secs_f64() * 1e3 / more.len() as f64
        );
    }
    drop(db);
    let file = std::fs::metadata(path).unwrap().len() / 1_000_000;
    println!("  data {stored} MB, in pages {allocated} MB, file {file} MB");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: usize| args.get(i).map_or(default, |x| x.parse().unwrap());
    let count = number(0, 10_000);
    let dim = number(1, 384);
    let metric = match args.get(2).map(String::as_str) {
        None | Some("euclidean") => DistanceMetric::EuclideanSq,
        Some("cosine") => DistanceMetric::Cosine,
        Some("dot") => DistanceMetric::DotProduct,
        Some(other) => panic!("unknown metric {other}"),
    };
    let which = args.get(3).map_or("both", String::as_str);

    let mut clusters = Clusters::new(42, dim, 100);
    clusters.varying_lengths = metric == DistanceMetric::DotProduct;
    let vectors: Vec<_> = (0..count).map(|_| clusters.next()).collect();
    let queries: Vec<_> = (0..QUERIES).map(|_| clusters.next()).collect();
    let more: Vec<_> = (0..200).map(|_| clusters.next()).collect();
    let start = Instant::now();
    let mut data = Data {
        metric,
        vectors,
        more,
        queries,
        truth: Vec::new(),
    };
    data.truth = data.truth(|_| true);
    let exact = QUERIES as f64 / start.elapsed().as_secs_f64();
    println!(
        "{count} vectors, {dim} dimensions, {metric}, 100 clusters; \
         comparing all in memory: {exact:.0} q/s"
    );
    let dir = tempfile::tempdir().unwrap();
    let dim = u32::try_from(dim).unwrap();

    if which != "ivfpq" {
        println!("\ngraph index, default settings");
        let definition = GraphIndexDefinition::new("graph", dim, metric);
        let path = dir.path().join("graph");
        build(&path, &data, Instant::now(), |txn, first, batch| {
            let mut index = txn.open_graph_index(&definition).unwrap();
            index.insert_batch((first..).zip(batch)).unwrap();
        });
        let settings: Vec<_> = [
            None,
            Some(32),
            Some(48),
            Some(64),
            Some(128),
            Some(192),
            Some(256),
        ]
        .into_iter()
        .map(|ef| Setting {
            name: ef.map_or("default".into(), |ef| format!("ef {ef}")),
            search: Box::new({
                let definition = &definition;
                move |txn: &ReadTransaction, query: &[f32]| {
                    let mut params = GraphSearchParams::top_k(K);
                    params.ef = ef;
                    txn.open_graph_index(definition)
                        .unwrap()
                        .search(txn, query, &params)
                        .unwrap()
                }
            }),
        })
        .collect();
        measure(&path, &data, &data.truth, &settings);
    }

    if which == "churn" {
        let definition = GraphIndexDefinition::new("graph", dim, metric);
        let path = dir.path().join("graph");
        for round in 1..=4 {
            // Half of the vectors, spread over all of them
            let (db, counts) = open(&path, LARGE_CACHE);
            let start = Instant::now();
            let ids: Vec<usize> = (round % 2..count).step_by(2).collect();
            for ids in ids.chunks(BATCH) {
                let txn = db.begin_write().unwrap();
                {
                    let mut index = txn.open_graph_index(&definition).unwrap();
                    index.remove_batch(ids.iter().map(|id| *id as u64)).unwrap();
                    for id in ids {
                        data.vectors[*id] = clusters.next();
                    }
                    let new = ids.iter().map(|id| (*id as u64, &data.vectors[*id]));
                    index.insert_batch(new).unwrap();
                }
                txn.commit().unwrap();
            }
            println!(
                "\nreplaced half of the vectors, time {round}: {:.1} s, \
                 written per replacement, {BATCH} in a transaction: {} bytes",
                start.elapsed().as_secs_f64(),
                counts.written_bytes.load(Ordering::Relaxed) / ids.len() as u64
            );
            drop(db);
            data.truth = data.truth(|_| true);
            let settings = [None, Some(48)].map(|ef: Option<u32>| Setting {
                name: ef.map_or("default".into(), |ef| format!("ef {ef}")),
                search: Box::new({
                    let definition = &definition;
                    move |txn: &ReadTransaction, query: &[f32]| {
                        let mut params = GraphSearchParams::top_k(K);
                        params.ef = ef;
                        txn.open_graph_index(definition)
                            .unwrap()
                            .search(txn, query, &params)
                            .unwrap()
                    }
                }),
            });
            measure(&path, &data, &data.truth, &settings);
        }
    }

    if which == "graph" {
        println!("\nonly some vectors match, without a relation to their position");
        let definition = GraphIndexDefinition::new("graph", dim, metric);
        let path = dir.path().join("graph");
        {
            let (db, _) = open(&path, LARGE_CACHE);
            let txn = db.begin_write().unwrap();
            {
                let mut index = txn.open_graph_index(&definition).unwrap();
                for id in 0..(data.vectors.len() + data.more.len()) as u64 {
                    let mut metadata = MetadataMap::new();
                    metadata.insert("group", MetadataValue::U64(id % 30));
                    index.insert_metadata(id, &metadata).unwrap();
                }
            }
            txn.commit().unwrap();
        }
        for one_in in [2, 10, 30, 100, 300, 1000] {
            let matches = |id: u64| id.is_multiple_of(one_in);
            let total = (data.vectors.len() + data.more.len()) as u64;
            let allowed: Vec<u64> = (0..total).filter(|id| matches(*id)).collect();
            let truth = data.truth(matches);
            let params = GraphSearchParams::top_k(K);
            let open = |txn: &ReadTransaction| txn.open_graph_index(&definition).unwrap();
            // Finding so many is not possible by walking.
            let all = GraphSearchParams::top_k(5000);
            let group = MetadataFilter::Eq("group".into(), MetadataValue::U64(0));
            let by_metadata = GraphSearchParams::top_k(K).with_filter(group);
            let mut settings = vec![
                Setting {
                    name: format!("1 in {one_in}, predicate"),
                    search: Box::new(|txn, query| {
                        open(txn)
                            .search_where(txn, query, &params, matches)
                            .unwrap()
                    }),
                },
                Setting {
                    name: format!("1 in {one_in}, list of {} ids", allowed.len()),
                    search: Box::new(|txn, query| {
                        open(txn).search_ids(txn, query, &params, &allowed).unwrap()
                    }),
                },
            ];
            if one_in == 30 {
                settings.push(Setting {
                    name: format!("1 in {one_in}, metadata"),
                    search: Box::new(|txn, query| {
                        open(txn).search(txn, query, &by_metadata).unwrap()
                    }),
                });
            }
            if one_in >= 30 {
                settings.push(Setting {
                    name: format!("1 in {one_in}, comparing all of them"),
                    search: Box::new(|txn, query| {
                        let mut found = open(txn).search_ids(txn, query, &all, &allowed).unwrap();
                        found.truncate(K);
                        found
                    }),
                });
            }
            measure(&path, &data, &truth, &settings);
        }
    }

    if which == "both" || which == "ivfpq" {
        let num_clusters = u32::try_from(count.isqrt()).unwrap();
        for subvectors in [dim / 8, dim / 2] {
            println!(
                "\nIVF-PQ index, {num_clusters} clusters, {subvectors} subvectors, raw vectors"
            );
            let definition =
                IvfPqIndexDefinition::new("ivfpq", dim, num_clusters, subvectors, metric)
                    .with_raw_vectors();
            let path = dir.path().join(format!("ivfpq{subvectors}"));
            let start = Instant::now();
            {
                let (db, _) = open(&path, LARGE_CACHE);
                let txn = db.begin_write().unwrap();
                {
                    let mut index = txn.open_ivfpq_index(&definition).unwrap();
                    let sample = count.min(num_clusters as usize * 50);
                    let step = count / sample;
                    let sample = (0..sample).map(|i| (i as u64, data.vectors[i * step].clone()));
                    index.train(sample, 15).unwrap();
                }
                txn.commit().unwrap();
                println!("  trained in {:.1} s", start.elapsed().as_secs_f64());
            }
            build(&path, &data, start, |txn, first, batch| {
                let mut index = txn.open_ivfpq_index(&definition).unwrap();
                index
                    .insert_batch((first..).zip(batch.iter().cloned()))
                    .unwrap();
            });
            let settings: Vec<_> = [
                (1, 20),
                (2, 50),
                (5, 50),
                (10, 100),
                (20, 100),
                (20, 400),
                (80, 1000),
            ]
            .into_iter()
            .map(|(nprobe, candidates)| Setting {
                name: format!("nprobe {nprobe}, {candidates} reranked"),
                search: Box::new({
                    let definition = &definition;
                    move |txn: &ReadTransaction, query: &[f32]| {
                        let mut params = SearchParams::top_k(K);
                        params.nprobe = nprobe;
                        params.candidates = candidates;
                        txn.open_ivfpq_index(definition)
                            .unwrap()
                            .search(txn, query, &params)
                            .unwrap()
                    }
                }),
            })
            .collect();
            measure(&path, &data, &data.truth, &settings);
        }
    }
}
