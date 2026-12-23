//! Measures searches in a vector index that is not trained, trained and in
//! between, to choose `IvfPqIndexDefinition::with_exact_limit` for a device.
//!
//! `cargo run --release --example vector_index_growth [dimensions] [clusters] [vectors ...]`
//!
//! The environment variable `MAX_STEP_MS` sets
//! `IvfPqTrainingOptions::with_max_step_time`.

use shodh_redb::{
    Database, DistanceMetric, Error, IvfPqIndexDefinition, IvfPqTrainingOptions,
    IvfPqTrainingProgress, ReadableDatabase, SearchParams, TableDefinition,
};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const QUERIES: u64 = 50;
const COUNTER: TableDefinition<u64, u64> = TableDefinition::new("counter");

struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }

    /// A vector near one of 500 centers
    fn vector(id: u64, dim: usize) -> Vec<f32> {
        let mut noise = Random(id);
        let center = u64::from(noise.next().to_bits()) % 500;
        let mut center = Random(center << 40);
        (0..dim)
            .map(|_| center.next() + noise.next() * 0.8)
            .collect()
    }
}

/// The mean time of a search, and what was found
fn search(
    db: &Database,
    definition: &IvfPqIndexDefinition,
    dim: usize,
) -> Result<(Duration, Vec<Vec<u64>>), Error> {
    let txn = db.begin_read()?;
    let index = txn.open_ivfpq_index(definition)?;
    let mut params = SearchParams::top_k(10);
    params.nprobe = index.config().default_nprobe;
    let queries: Vec<Vec<f32>> = (0..QUERIES)
        .map(|i| Random::vector((1 << 32) + i, dim))
        .collect();
    let mut found = vec![];
    let start = Instant::now();
    for query in &queries {
        let nearest = index.search(&txn, query, &params)?;
        found.push(nearest.iter().map(|n| n.key).collect());
    }
    Ok((start.elapsed() / QUERIES as u32, found))
}

struct Write {
    began: Instant,
    /// For the write lock
    waited: Duration,
    /// With the write lock
    took: Duration,
}

/// Commits a small change every few milliseconds.
fn write(db: &Database, done: &AtomicBool) -> Result<Vec<Write>, Error> {
    let mut writes = vec![];
    while !done.load(Ordering::Relaxed) {
        let began = Instant::now();
        let txn = db.begin_write()?;
        let waited = began.elapsed();
        txn.open_table(COUNTER)?.insert(0, writes.len() as u64)?;
        txn.commit()?;
        let took = began.elapsed().saturating_sub(waited);
        writes.push(Write {
            began,
            waited,
            took,
        });
        std::thread::sleep(Duration::from_millis(5));
    }
    Ok(writes)
}

/// The median, the 95th percentile and the maximum
fn distribution(times: impl Iterator<Item = Duration>) -> String {
    let mut sorted: Vec<Duration> = times.collect();
    sorted.sort_unstable();
    let at = |percent: usize| {
        let last = sorted.len().saturating_sub(1);
        sorted
            .get(last * percent / 100)
            .copied()
            .unwrap_or_default()
    };
    format!("{:.1?} / {:.1?} / {:.1?}", at(50), at(95), at(100))
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args()
        .skip(1)
        .map(|arg| arg.parse::<u64>().expect("a number"));
    let dim = args.next().unwrap_or(384) as usize;
    let clusters = args.next().unwrap_or(256) as u32;
    let mut sizes: Vec<u64> = args.collect();
    if sizes.is_empty() {
        sizes = vec![1_000, 5_000, 10_000, 20_000, 50_000, 100_000];
    }
    let mut options = IvfPqTrainingOptions::default();
    if let Ok(limit) = std::env::var("MAX_STEP_MS") {
        options =
            options.with_max_step_time(Duration::from_millis(limit.parse().expect("a number")));
    }
    println!("{dim} dimensions, {clusters} clusters");
    for vectors in sizes {
        let definition = IvfPqIndexDefinition::new(
            "vectors",
            dim as u32,
            clusters,
            dim as u32 / 8,
            DistanceMetric::EuclideanSq,
        )
        .with_raw_vectors()
        .with_exact_limit(1);
        let file = tempfile::NamedTempFile::new()?;
        let db = Database::create(file.path())?;
        for start in (0..vectors).step_by(1000) {
            let txn = db.begin_write()?;
            let ids = start..vectors.min(start + 1000);
            txn.open_ivfpq_index(&definition)?
                .insert_batch(ids.map(|id| (id, Random::vector(id, dim))))?;
            txn.commit()?;
        }
        search(&db, &definition, dim)?;
        let (exact, truth) = search(&db, &definition, dim)?;

        let start = Instant::now();
        let mut trained = None;
        let mut stored = Duration::ZERO;
        let mut steps = vec![];
        let done = AtomicBool::new(false);
        let writes = std::thread::scope(|scope| {
            let writer = scope.spawn(|| write(&db, &done));
            let result = db.train_ivfpq_index(&definition, &options, |progress| {
                match progress {
                    IvfPqTrainingProgress::Stored { held } => {
                        trained = Some(start.elapsed());
                        stored = *held;
                    }
                    IvfPqTrainingProgress::Moved { held, .. } => steps.push(*held),
                    _ => {}
                }
                ControlFlow::Continue(())
            });
            done.store(true, Ordering::Relaxed);
            let writes = writer.join().expect("the writer does not panic");
            result.and(writes)
        })?;
        let total = start.elapsed();
        search(&db, &definition, dim)?;
        let (approximate, found) = search(&db, &definition, dim)?;
        let hits: usize = truth
            .iter()
            .zip(&found)
            .map(|(truth, found)| truth.iter().filter(|id| found.contains(id)).count())
            .sum();
        let wanted: usize = truth.iter().map(Vec::len).sum();
        println!(
            "{vectors:>7} vectors: exact {exact:>10.2?}, trained {approximate:>10.2?} \
             (recall {:.3}); training {:.1?}, then {} steps in {:.1?}",
            hits as f64 / wanted as f64,
            trained.unwrap_or_default(),
            steps.len(),
            total - trained.unwrap_or_default(),
        );
        println!("        median / 95% / longest:");
        println!(
            "        write lock held by the steps {}, and for {stored:.1?} to store the model",
            distribution(steps.iter().copied())
        );
        // Those that were waiting or began while the training was writing
        let writing = start + trained.unwrap_or_default() - stored;
        let (during, before): (Vec<Write>, Vec<Write>) = writes
            .into_iter()
            .partition(|write| write.began + write.waited >= writing);
        println!(
            "        another writer waited {}",
            distribution(during.iter().map(|write| write.waited))
        );
        println!(
            "        its own small transactions took {}, and {} before",
            distribution(during.iter().map(|write| write.took)),
            distribution(before.iter().map(|write| write.took))
        );
    }
    Ok(())
}
