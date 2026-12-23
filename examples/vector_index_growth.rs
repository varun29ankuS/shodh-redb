//! Measures searches in a vector index that is not trained, trained and in
//! between, to choose `IvfPqIndexDefinition::with_exact_limit` for a device.
//!
//! `cargo run --release --example vector_index_growth [dimensions] [clusters] [vectors ...]`

use shodh_redb::{
    Database, DistanceMetric, Error, IvfPqIndexDefinition, IvfPqTrainingOptions,
    IvfPqTrainingProgress, ReadableDatabase, SearchParams,
};
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

const QUERIES: u64 = 50;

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
        let mut step = Instant::now();
        let mut slowest = Duration::ZERO;
        let mut steps = 0;
        db.train_ivfpq_index(&definition, &IvfPqTrainingOptions::default(), |progress| {
            if matches!(progress, IvfPqTrainingProgress::Assigning) {
                trained.get_or_insert_with(|| start.elapsed());
            }
            if matches!(progress, IvfPqTrainingProgress::Moved { .. }) {
                // Includes the pause before it
                if steps > 0 {
                    slowest = slowest.max(step.elapsed());
                }
                steps += 1;
            }
            step = Instant::now();
            ControlFlow::Continue(())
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
             (recall {:.3}); training {:.1?}, then {steps} steps in {:.1?}, slowest {slowest:.1?}",
            hits as f64 / wanted as f64,
            trained.unwrap_or_default(),
            total - trained.unwrap_or_default(),
        );
    }
    Ok(())
}
