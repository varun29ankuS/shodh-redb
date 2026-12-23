//! Criterion benchmarks for B-tree KV operations: insert, get, range scan.
//!
//! Uses Durability::None to isolate B-tree performance from fsync noise.

use std::time::Duration;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use shodh_redb::{Database, Durability, ReadableDatabase, TableDefinition};
use tempfile::NamedTempFile;

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("bench_kv");
const VALUE_SIZE: usize = 150;

fn make_value(seed: u64) -> [u8; VALUE_SIZE] {
    let mut buf = [0u8; VALUE_SIZE];
    let mut state = seed;
    for b in buf.iter_mut() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (state >> 33) as u8;
    }
    buf
}

fn create_populated_db(n: u64) -> (NamedTempFile, Database) {
    let f = NamedTempFile::new().unwrap();
    let db = Database::builder()
        .set_cache_size(4 * 1024 * 1024)
        .create(f.path())
        .unwrap();
    let mut txn = db.begin_write().unwrap();
    txn.set_durability(Durability::None).unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        for i in 0..n {
            let val = make_value(i);
            table.insert(&i, val.as_ref()).unwrap();
        }
    }
    txn.commit().unwrap();
    (f, db)
}

// ---------------------------------------------------------------------------
// Insert
// ---------------------------------------------------------------------------

fn bench_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("kv/insert");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(3));
    for &n in &[100u64, 1_000, 10_000] {
        group.throughput(Throughput::Elements(n));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter_batched(
                || {
                    let f = NamedTempFile::new().unwrap();
                    let db = Database::builder()
                        .set_cache_size(4 * 1024 * 1024)
                        .create(f.path())
                        .unwrap();
                    (f, db)
                },
                |(_f, db)| {
                    let mut txn = db.begin_write().unwrap();
                    txn.set_durability(Durability::None).unwrap();
                    {
                        let mut table = txn.open_table(TABLE).unwrap();
                        for i in 0..n {
                            let val = make_value(i);
                            table.insert(&i, val.as_ref()).unwrap();
                        }
                    }
                    txn.commit().unwrap();
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Point get
// ---------------------------------------------------------------------------

fn bench_get(c: &mut Criterion) {
    let (_f, db) = create_populated_db(10_000);

    let mut group = c.benchmark_group("kv/get");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(100);
    group.warm_up_time(Duration::from_secs(3));
    group.throughput(Throughput::Elements(1));
    group.bench_function("random_get_10k", |b| {
        let mut key = 0u64;
        b.iter(|| {
            let rtxn = db.begin_read().unwrap();
            let table = rtxn.open_table(TABLE).unwrap();
            let _ = table.get(&key).unwrap();
            key = (key.wrapping_add(7919)) % 10_000;
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// Range scan
// ---------------------------------------------------------------------------

fn bench_range_scan(c: &mut Criterion) {
    let (_f, db) = create_populated_db(10_000);

    let mut group = c.benchmark_group("kv/range_scan");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(100);
    group.warm_up_time(Duration::from_secs(3));
    group.throughput(Throughput::Elements(100));
    group.bench_function("scan_100_from_10k", |b| {
        let mut start = 0u64;
        b.iter(|| {
            let rtxn = db.begin_read().unwrap();
            let table = rtxn.open_table(TABLE).unwrap();
            let mut count = 0u64;
            for entry in table.range(start..start + 100).unwrap() {
                let _ = entry.unwrap();
                count += 1;
            }
            start = (start.wrapping_add(137)) % 9_900;
            count
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// Many keys: get_many, compared to a get for each key
// ---------------------------------------------------------------------------

fn bench_get_many(c: &mut Criterion) {
    const ENTRIES: u64 = 200_000;
    let f = NamedTempFile::new().unwrap();
    // Large enough for all pages, to measure the tree and not the disk
    let db = Database::builder()
        .set_cache_size(256 * 1024 * 1024)
        .create(f.path())
        .unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        for i in 0..ENTRIES {
            table.insert(&i, make_value(i).as_ref()).unwrap();
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    // Also puts all pages into the cache
    assert_eq!(table.range::<u64>(..).unwrap().count() as u64, ENTRIES);

    let mut group = c.benchmark_group("kv/get_many");
    group.measurement_time(Duration::from_secs(1));
    group.sample_size(20);
    group.warm_up_time(Duration::from_millis(300));
    for &n in &[1u64, 2, 4, 10, 100, 1_000, 10_000] {
        let mut state = 1u64;
        let mut random = |below: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % below
        };
        // The keys are not sorted in either case
        let scattered: Vec<u64> = (0..n).map(|_| random(ENTRIES)).collect();
        let close: Vec<u64> = (0..n).map(|_| ENTRIES / 2 + random(n * 2)).collect();
        group.throughput(Throughput::Elements(n));
        for (name, keys) in [("scattered", scattered), ("close", close)] {
            group.bench_function(BenchmarkId::new(format!("{name}/get"), n), |b| {
                b.iter(|| {
                    keys.iter()
                        .map(|key| table.get(key).unwrap())
                        .collect::<Vec<_>>()
                });
            });
            group.bench_function(BenchmarkId::new(format!("{name}/get_many"), n), |b| {
                b.iter(|| table.get_many(&keys).unwrap());
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_insert,
    bench_get,
    bench_range_scan,
    bench_get_many
);
criterion_main!(benches);
