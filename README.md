# shodh-redb

[![Crates.io](https://img.shields.io/crates/v/shodh-redb.svg)](https://crates.io/crates/shodh-redb)
[![Documentation](https://docs.rs/shodh-redb/badge.svg)](https://docs.rs/shodh-redb)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/varun29ankuS/shodh-redb/actions/workflows/ci.yml/badge.svg)](https://github.com/varun29ankuS/shodh-redb/actions)
[![no_std](https://img.shields.io/badge/no__std-compatible-green)](https://doc.rust-lang.org/reference/names/preludes.html#the-no_std-attribute)

**Embedded multi-modal database engine for edge AI, from microcontrollers to servers.** Key-value, vector search (graph and IVF-PQ indexes), blob storage, TTL, merge operators, CDC, composite queries -- all in one ACID-transactional file, or directly on raw flash without an operating system.

95% recall@1 at 1,000+ QPS on SIFT1M. 1.6--3x faster writes than LMDB, 2.9x faster random reads than RocksDB. Single-threaded. 8 GB RAM. No GPU.

### vs. alternatives

| | shodh-redb | SQLite + sqlite-vec | LMDB | RocksDB | Qdrant |
|---|:---:|:---:|:---:|:---:|:---:|
| KV transactions | ACID | ACID | ACID | ACID (`TransactionDB`) | -- |
| Vector search | graph, IVF-PQ | flat scan; ANN in alpha | -- | -- | HNSW |
| Blob storage | built-in | BLOB columns | -- | BlobDB | -- |
| TTL / expiration | per-key | manual | -- | TTL CF | -- |
| CDC | built-in | triggers | -- | -- | -- |
| Merge operators | built-in | -- | -- | built-in | -- |
| Rust `no_std` | core lib | -- | -- | -- | -- |
| Raw flash, no OS | built-in | -- | -- | -- | -- |
| Deployment | embed | embed | embed | embed | server, or embedded (Qdrant Edge) |
| Storage | single file or flash | single file | single file | LSM dir | directory |

```toml
[dependencies]
shodh-redb = "0.6"
```

---

## When to choose shodh-redb

shodh-redb occupies a specific niche: **embedded Rust applications that need KV + vector search + blob storage in a single ACID-transactional process**. It is not a drop-in replacement for any single tool above; it replaces *combinations* of them.

**Choose shodh-redb when:**
- You need vector similarity search and KV in the same process, and you do not want to compose `RocksDB + FAISS` (or `LMDB + hnswlib`) yourself.
- You ship a single Rust binary and want to avoid a C++ dependency or a separate vector-database service.
- You target embedded / `no_std` / `wasm32` and need a real B-tree, not a sled-style log.
- Your workload is read-heavy or read/write balanced at single-host scale (gigabytes to low terabytes).
- You want a small, auditable codebase (~50K LOC core) instead of a 600K-LOC C++ project.

**Choose something else when:**
- **You need RocksDB's write-optimized LSM**: shodh-redb is a B-tree. For sustained 100K+ writes/sec at multi-terabyte scale, RocksDB's LSM architecture wins by design.
- **You need multiple writer processes** or shared-database concurrency. shodh-redb is single-process, single-writer (`try_lock` enforced). Use a server database (Postgres, Qdrant, MongoDB) instead.
- **You need the highest vector search throughput on a server**, or an index that several threads build. The indexes here are made for one device with little memory.
- **You need a query language** (SQL, Cypher). shodh-redb is a programmatic API.
- **You require Jepsen-grade crash-safety evidence**. The B-tree engine inherits redb's COW + checksum design, but no formal linearizability tests have been published.

The published benchmark numbers (1.6–3× writes vs LMDB, 2.9× random reads vs RocksDB) are at single-host, single-thread, 5M-key scale on the workloads in `crates/redb-bench`. They are real, reproducible micro-benchmarks -- not extrapolations to RocksDB's strong regime (large-scale, write-heavy, concurrent).

---

## Why shodh-redb?

Key-value data, vectors and blobs share one B-tree engine, so a single transaction covers all of them, and the same code runs on a server and on a microcontroller:

- **Vector search** -- a graph index that needs no training, and IVF-PQ with integer ADC, SIMD distance, and ACID-transactional index updates
- **Blob storage** -- optional content-addressed dedup, chunked writes, causal lineage graph
- **TTL tables** -- per-key expiration for sessions, caches, and ephemeral agent state
- **CDC** -- row-level change capture for replication and reactive pipelines
- **Composite queries** -- ranked fusion across semantic, temporal, and causal signals
- **Runs anywhere** -- `no_std` core compiles to wasm32, ARM Cortex, RISC-V. Needs a heap, but no operating system or filesystem. See [`embedded`](embedded/README.md) for running it on a board

One binary. One file. ACID crash-safe: tests cut the power at every write.

> **Single-process recommended.** shodh-redb uses `try_lock`/`try_lock_shared` to prevent the
> same process from opening a database twice (returns `DatabaseAlreadyOpen`). However, on
> platforms where file locks are unsupported (e.g., some network filesystems), the lock is
> silently skipped. Multi-process access to the same file is not supported and will corrupt data.

---

## Benchmarks (SIFT1M)

1M vectors, 128 dimensions, Euclidean distance. Single-threaded on Intel i7-1355U, 8 GB RAM. Measured in April 2026.

| Mode | nprobe | recall@1 | recall@10 | QPS | p50 latency |
|---|---|---|---|---|---|
| Top-10 reranked | 10 | 95.3% | 92.6% | 1,018 | 0.90 ms |
| Full rerank | 10 | 95.7% | 95.2% | 337 | 2.72 ms |
| Full rerank | 50 | 99.1% | 99.9% | 157 | 5.75 ms |
| PQ-only scan | 10 | 42.5% | 52.1% | 1,521 | 0.64 ms |

Index build: 30.8s (single-threaded, 256 clusters, M=16 subquantizers).

Full results and reproduction steps: [BENCHMARKS.md](BENCHMARKS.md)

---

## Quick start

```rust
use shodh_redb::{Database, TableDefinition, ReadableDatabase, ReadableTable};

const TABLE: TableDefinition<&str, u64> = TableDefinition::new("agent_state");

let db = Database::create("agent.redb")?;

let wtxn = db.begin_write()?;
{
    let mut table = wtxn.open_table(TABLE)?;
    table.insert("task_count", &42u64)?;
}
wtxn.commit()?;

let rtxn = db.begin_read()?;
let table = rtxn.open_table(TABLE)?;
assert_eq!(table.get("task_count")?.unwrap().value(), 42);
```

---

## Vector search

Two indexes, both with per-vector metadata filtering: a graph index, and IVF-PQ with integer ADC and residual encoding.

```rust
use shodh_redb::{FixedVec, DistanceMetric, nearest_k, TableDefinition};

// Brute-force top-k (small datasets)
const EMBEDDINGS: TableDefinition<u64, FixedVec<384>> = TableDefinition::new("memory");
let results = nearest_k(
    table.iter()?.map(|r| { let (k, v) = r.unwrap(); (k.value(), v.value().to_vec()) }),
    &query, 10, |a, b| DistanceMetric::Cosine.compute(a, b),
);
```

Three quantization levels:

| Type | Compression | Distance |
|---|---|---|
| `FixedVec<N>` / `DynVec` | None (f32) | Cosine, L2, dot, Manhattan |
| `ScalarQuantized<N>` | ~4x (u8) | Approximate L2 |
| `BinaryQuantized<N>` | 32x (1-bit) | Hamming |

For anything that grows, use the **IVF-PQ index**. It works from the first vector and searches exactly while it is small. When it has grown, `train_ivfpq_index` changes it to IVF-PQ -- inverted file with product quantization, integer asymmetric distance tables, and optional reranking from stored raw vectors -- while others keep reading and writing.

```rust
use shodh_redb::{DistanceMetric, IvfPqIndexDefinition, IvfPqTrainingOptions, SearchParams};
use std::ops::ControlFlow;

// 384 dimensions, 256 clusters, 48 bytes per vector
const INDEX: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("embeddings", 384, 256, 48, DistanceMetric::EuclideanSq)
        .with_raw_vectors(); // for reranking

let wtxn = db.begin_write()?;
{
    let mut index = wtxn.open_ivfpq_index(&INDEX)?;
    index.insert(1, &embedding)?;
}
wtxn.commit()?;

// Now and then, in a thread of the application
if db.ivfpq_training_due(&INDEX)? {
    db.train_ivfpq_index(&INDEX, &IvfPqTrainingOptions::default(), |_| ControlFlow::Continue(()))?;
}

let rtxn = db.begin_read()?;
let index = rtxn.open_ivfpq_index(&INDEX)?;
let nearest = index.search(&rtxn, &query, &SearchParams::top_k(10))?;
```

The **graph index** never needs training, and at the usual recall it reads less per search than IVF-PQ. But it writes 3 to 13 times as much per insert and takes twice the space. Choose it for collections that are searched much more often than they change, and IVF-PQ for devices that record all the time:

```rust
use shodh_redb::{DistanceMetric, GraphIndexDefinition, GraphSearchParams};

const INDEX: GraphIndexDefinition =
    GraphIndexDefinition::new("embeddings", 384, DistanceMetric::Cosine);

let wtxn = db.begin_write()?;
{
    let mut index = wtxn.open_graph_index(&INDEX)?;
    index.insert(1, &embedding)?;
    index.insert_batch(many)?; // (id, vector) pairs; writes much less than single inserts
    index.remove(1)?;
}
wtxn.commit()?;

let rtxn = db.begin_read()?;
let index = rtxn.open_graph_index(&INDEX)?;
let results = index.search(&rtxn, &query, &GraphSearchParams::top_k(10))?;
// Only some vectors: by metadata, by a list of ids, or by a predicate
let results = index.search_ids(&rtxn, &query, &GraphSearchParams::top_k(10), &allowed)?;
```

If fewer than `k` vectors match, or only few of many, it compares all that match, so `k` results come back whenever that many match. [BENCHMARKS.md](BENCHMARKS.md#graph-index) compares both indexes.

### Blob store

Chunked streaming writes, causal lineage tracking, and optional SHA-256 dedup (`Builder::set_blob_dedup`).

```rust
let blob_id = wtxn.store_blob(data, ContentType::ImagePng, "screenshot", StoreOptions::default())?;
// after the commit
let reader = rtxn.blob_reader(&blob_id)?;
```

Per-blob tags, namespaces, temporal indexing, and causal graph with BFS traversal.

### TTL tables

Per-key expiration. Lazy filtering on read, bulk purge on demand.

```rust
const CACHE: TtlTableDefinition<&str, &[u8]> = TtlTableDefinition::new("cache");

let mut table = wtxn.open_ttl_table(CACHE)?;
table.insert_with_ttl("result_abc", data, Duration::from_secs(1800))?;
table.purge_expired()?;
```

### Merge operators

Atomic read-modify-write without manual locking.

```rust
table.merge("tool_calls", &1u64.to_le_bytes(), &NumericAdd)?;
```

Built-in: `NumericAdd`, `SaturatingAdd`, `FloatAdd`, `NumericMax`, `NumericMin`, `BitwiseOr`, `BytesAppend`. Implement `MergeOperator` for custom logic.

### CDC (change data capture)

Row-level change streaming with cursors, retention pruning, and HLC timestamps.

### Composite queries

Multi-signal ranked retrieval fusing semantic similarity, temporal recency, causal proximity, and namespace/tag filtering into a single scored result set.

### Prefix scans and reading many keys

```rust
const EVENTS: TableDefinition<&str, u64> = TableDefinition::new("events");
const BY_USER: TableDefinition<(u64, &str), u64> = TableDefinition::new("by_user");

for entry in events.prefix("user:42:")?.rev() { /* newest first */ }
by_user.prefix((42,))?;              // all keys whose first element is 42
events.drain_prefix("user:42:")?;    // delete everything of one user

// Values in the order of the keys, `None` where there is no such key
let values = events.get_many(&["user:1:a", "user:7:b", "user:1:c"])?;
```

Keys that are byte strings, strings, byte arrays or tuples have prefixes. Integers do not, because
they are not ordered by their bytes; scanning them by prefix does not compile.

### Multimap tables

Multiple values per key for tag indices, inverted lookups, and many-to-many relationships.

### Backups

Full and incremental backups of an open database, without stopping writes. Each has exactly the content of one durable commit, and is verified when it is made and when it is restored.

```rust
db.backup("sunday.backup")?;
// later: only what has changed since
db.backup_incremental("monday.delta", "sunday.backup")?;

Database::restore_incremental("sunday.backup", "monday.delta", "restored.db")?;
```

### Compaction

`Database::start_compaction` makes the file smaller while the database is in use, in steps that take about as long as you allow. A slow sync of the storage can make a step take longer.

```rust
let compaction = db.start_compaction()?;
loop {
    let progress = compaction.step_for(Duration::from_millis(20))?;
    // `blocked` says what keeps old pages in use, such as a long read transaction
    if progress.complete || progress.blocked.is_some() {
        break;
    }
}
```

### Group commit

Batched fsync for write-heavy workloads. Multiple operations share a single transaction and disk sync.

### Loss window

`Builder::set_max_loss_window(Duration::from_secs(1))` stops syncing at every commit, which is slow and wears out SD cards. A power cut then loses at most the commits of the last second, and always the newest ones. A background thread keeps the window even when writes stop. If it cannot, because a write transaction stays open or the storage is too slow, `Database::loss_window_status` says so. Without threads or `std`, use `set_max_loss_window_with_clock`.

---

## Performance

### KV engine (vs LMDB, RocksDB)

5 million key-value pairs, 24-byte keys, 150-byte values. Windows 11, x86_64.

| Operation | shodh-redb | LMDB | RocksDB |
|---|---|---|---|
| Bulk load 5M | 57.9s | 95.3s | 39.4s |
| Individual writes 1K | 73ms | 228ms | 2,123ms |
| Batch writes 100K | 3.6s | 8.8s | 778ms |
| Random reads 1M | 1.97s | 2.18s | 5.70s |
| Range scans 500K | 2.12s | 1.76s | 14.1s |
| Multi-threaded reads (32t) | 1.23s | 0.67s | 4.59s |

### Blob store

| Operation | Ops/sec | Throughput |
|---|---|---|
| Small writes (1K x 4KB) | 18,686 | 73 MB/s |
| Large writes (100 x 1MB) | 127 | 127 MB/s |
| Sequential reads (1K blobs) | 137,170 | 536 MB/s |
| Range reads (1K x 1KB slice) | 185,957 | 182 MB/s |
| Dedup writes (1K identical) | 47,612 | 1000x ratio |

### SIMD vector ops

Distance functions use hand-written SIMD code: AVX2 on x86_64, detected at run time, and NEON on 64-bit ARM (Raspberry Pi 3 to 5, phones, Apple silicon), also without `std`. Measured on x86_64:

| Function | dim=128 | dim=384 | dim=1536 | Peak throughput |
|---|---|---|---|---|
| `dot_product` | 6.2 ns | 17.8 ns | 75.8 ns | 173 GB/s |
| `euclidean_distance_sq` | 9.6 ns | 23.8 ns | 92.5 ns | 133 GB/s |
| `cosine_similarity` | 13.7 ns | 34.6 ns | 124.8 ns | 99 GB/s |
| `manhattan_distance` | 7.3 ns | 21.2 ns | 102.1 ns | 145 GB/s |
| `hamming_distance` | 18.5 ns | 12.5 ns | -- | 62 GB/s |

| Function | Strategy on x86_64 |
|---|---|
| `dot_product` | `_mm256_mul_ps` + `_mm256_add_ps`, 8 f32/iter |
| `euclidean_distance_sq` | Fused sub+mul, 8 f32/iter |
| `cosine_similarity` | 3 accumulators, 8 f32/iter |
| `manhattan_distance` | `_mm256_andnot_ps` for abs |
| `hamming_distance` | Mula's vectorized popcount (`pshufb` + SAD), 32 bytes/iter |

On ARM, the scalar-quantized distances (`sq_euclidean_distance_sq`, `sq_dot_product`) use NEON too. To measure on your device, run `cargo bench --bench criterion_vector_ops`.

Other targets, 64-bit ARM targets without NEON, and x86_64 without `std` use scalar code. Results can differ in the last digits between them, because the order of summation differs.

### Zero-copy serialization

On little-endian targets (x86, ARM LE, RISC-V LE), `FixedVec` and `DynVec` use bulk `copy_nonoverlapping` -- the f32 memory layout matches the on-disk LE format directly.

---

## Microcontrollers and `no_std`

**Experimental:** tested on simulated flash with power cuts, but not on a real board yet.

The core library compiles with `#![no_std]` (disable the `std` feature). Vector types, distance functions, quantization, IVF-PQ indexing, and the B-tree engine all work without the standard library. Targets: wasm32, ARM Cortex-M, RISC-V bare metal.

The `std` feature adds file backends, TTL tables, group commit, and AVX2 distance functions on x86_64. NEON on 64-bit ARM does not need it.

**On raw flash**, `FlashBackend` takes the place of a filesystem: it spreads wear, replaces bad blocks and survives power cuts. With the `embedded-storage` feature, `NorFlashRange` uses a part of any NOR flash that has an [`embedded-storage`](https://crates.io/crates/embedded-storage) driver. For other flash, implement `FlashHardware`.

**What it needs:** a heap and at least 96 KB of flash. The [device check](embedded/README.md), which has a table and a small vector index, stays below 120 KB of heap. `Builder::set_cache_size` and `Builder::set_region_size` control memory use.

**Running it on a board:** [`embedded`](embedded/README.md) has firmware for the ESP32, S3, C3, C6 and H2, and explains how to add other boards. CI runs the same check on simulated flash with power cuts.

---

## Compression

Value-level compression is built in via two algorithms, off by default and selected per database:

| Algorithm | Cargo feature | Crate | When to use |
|---|---|---|---|
| LZ4 | `compression_lz4` | [`lz4_flex`](https://crates.io/crates/lz4_flex) | Latency-sensitive workloads -- LZ4 prioritizes decompression speed over ratio |
| zstd | `compression_zstd` | [`zstd`](https://crates.io/crates/zstd) | Storage-bound or cold data -- better compression ratio at higher CPU cost (level 1-22, default 3) |
| Both | `compression` | -- | Build with both available, choose at database open time |

```toml
[dependencies]
shodh-redb = { version = "0.6", features = ["compression_lz4"] }
# or: features = ["compression_zstd"]
# or: features = ["compression"]    # both
```

**Why off by default:**
- `no_std` / embedded targets (Cortex-M, wasm32) often cannot pull in `zstd`
- Adds CPU on every value insert and read; not always a win
- Smaller default dependency tree, faster compile, smaller attack surface

Compression operates at the value level: each value is compressed *before* entering the B-tree. A compressed value carries a self-describing 5-byte envelope (1-byte flags + 4-byte original size). A value that does not shrink -- or that falls below the 64-byte minimum compression size -- is stored raw behind a 1-byte flags byte of `0x00`. When compression is enabled, every non-empty value carries that flags byte; it is what lets a reader distinguish the two cases without ambiguity, so it is stripped on read rather than being absent. The chosen algorithm is recorded in the database header and validated on open -- a database written with `compression_zstd` will refuse to open without that feature.

---

## Feature flags

| Flag | Default | Description |
|---|---|---|
| `std` | Yes | File backends, group commit, TTL, AVX2 on x86_64 |
| `logging` | No | `log` crate integration |
| `cache_metrics` | No | Cache hit/miss counters |
| `metrics` | No | Database-wide metrics (transaction counts, write amplification); implies `cache_metrics` |
| `compression_lz4` | No | LZ4 value compression (see [Compression](#compression)) |
| `compression_zstd` | No | Zstandard value compression (see [Compression](#compression)) |
| `compression` | No | Enable both LZ4 and zstd |
| `embedded-storage` | No | Run on any NOR flash with an `embedded-storage` driver |

---

## Architecture

```
                    +--------------------+
                    |   Database API     |
                    |  (typed, ACID)     |
                    +--------+-----------+
                             |
              +--------------+--------------+
              |              |              |
        +-----+------+ +----+-----+ +------+------+
        | Key-Value  | | Blob     | | Vector      |
        | Tables     | | Store    | | Index       |
        | TTL, Merge | | CDC,     | | graph,      |
        | Multimap   | | dedup,   | | IVF-PQ,     |
        |            | | causal   | | SIMD        |
        +-----+------+ +----+-----+ +------+------+
              |              |              |
              +--------------+--------------+
                             |
                   +---------+---------+
                   | B-tree Engine     |
                   | (COW pages, MVCC, |
                   |  crash-safe,      |
                   |  no_std core)     |
                   +-------------------+
```

---

## Credits

Core B-tree page store and crash recovery derived from [redb](https://github.com/cberner/redb). All extensions -- vector indexing, blob store, TTL, merge operators, HLC, CDC, composite queries, group commit, SIMD distance, quantization -- are original work.

## License

[Apache License, Version 2.0](LICENSE)

Copyright 2025-2026 Varun Sharma

Derived from [redb](https://github.com/cberner/redb), Copyright 2018-2026
Christopher Berner, which is dual-licensed MIT OR Apache-2.0. shodh-redb is
distributed under Apache-2.0, as that dual licence permits.
