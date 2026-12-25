# shodh-redb

[![Crates.io](https://img.shields.io/crates/v/shodh-redb.svg)](https://crates.io/crates/shodh-redb)
[![Documentation](https://docs.rs/shodh-redb/badge.svg)](https://docs.rs/shodh-redb)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/varun29ankuS/shodh-redb/actions/workflows/ci.yml/badge.svg)](https://github.com/varun29ankuS/shodh-redb/actions)
[![no_std](https://img.shields.io/badge/no__std-compatible-green)](#microcontrollers-and-no_std)

**An embedded Rust database for devices that have to remember things: records, vectors and files in one crash-safe store.**

It is a library, not a server. A robot, a camera or an app on a phone can store an image, the embedding of that image and its own state in one transaction, and after a power cut has either all three or none.

- **Vector search** with two kinds of index, which work from the first vector
- **Key-value tables** with typed keys, prefix scans, multimaps, expiry, counters and a change log
- **Files (blobs)** with tags, namespaces and links to what they were made from
- **Made to run unattended**: backups and compaction while in use, a limit on what a power cut can undo, and sparing with SD cards
- **From a Raspberry Pi to a server**, and with `no_std` on microcontrollers with raw flash (experimental)

```toml
[dependencies]
shodh-redb = "0.7"
```

## A robot's memory

`image`, `embedding` and `query` come from your camera and your model.

```rust
use shodh_redb::{
    CompositeQuery, ContentType, Database, DistanceMetric, IvfPqIndexDefinition,
    ReadableDatabase, StoreOptions, TableDefinition,
};
use std::time::Duration;

const STATE: TableDefinition<&str, u64> = TableDefinition::new("state");
// 384 numbers per vector. The other two matter once there are thousands of vectors.
const SEEN: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("seen", 384, 256, 48, DistanceMetric::Cosine).with_raw_vectors();

// Syncs about once a second instead of at every commit, which spares the SD card
let db = Database::builder()
    .set_max_loss_window(Duration::from_secs(1))
    .create("robot.redb")?;

// Remember: the image, what it means, and that it is the latest. All of it or nothing.
let txn = db.begin_write()?;
let options = StoreOptions::with_namespace("kitchen");
let id = txn.store_blob(&image, ContentType::ImageJpeg, "front camera", options)?;
txn.open_ivfpq_index(&SEEN)?
    .insert(id.sequence, &embedding)?;
txn.open_table(STATE)?.insert("last_seen", id.sequence)?;
txn.commit()?;

// Recall: what looks like this, preferably recent, and was seen in the kitchen?
let txn = db.begin_read()?;
let seen = txn.open_ivfpq_index(&SEEN)?;
let memories = CompositeQuery::new(&txn)
    .semantic(&seen, &query, 0.8)
    .temporal(0.2)
    .namespace("kitchen")
    .top_k(5)
    .execute()?;
for memory in &memories {
    let (image, _) = txn.get_blob(&memory.blob_id)?.unwrap();
    println!("score {:.2}, {} bytes", memory.score, image.len());
}
```

If only a table is needed, that is shorter:

```rust
use shodh_redb::{Database, ReadableDatabase, TableDefinition};

const STATE: TableDefinition<&str, u64> = TableDefinition::new("state");

let db = Database::create("quick_start.redb")?;

let txn = db.begin_write()?;
txn.open_table(STATE)?.insert("task_count", 42)?;
txn.commit()?;

let txn = db.begin_read()?;
let state = txn.open_table(STATE)?;
assert_eq!(state.get("task_count")?.unwrap().value(), 42);
```

All examples here are run by the tests of this repository.

## What has been tested

- **Power cuts:** tests cut the power after every single write of their workloads, on simulated storage and simulated flash, and check that what was durable is still there.
- **Damaged files:** 12 fuzz targets run every night, one of them on damaged database files. The graph index has no fuzz target of its own yet.
- **Old files:** this version opens the files of 0.4.0 and later, and that is promised for all later versions too.
- **Platforms:** the tests run on Linux, macOS, Windows and WASI.

**Not tested yet:** a real microcontroller board, and the speed on a Raspberry Pi or an SD card. There has been no independent review of its crash safety either, such as by Jepsen.

## When to choose it

Choose shodh-redb if one process on one device needs vectors together with other data, and you do not want to keep a vector library and a database consistent yourself.

Choose something else if you need:

- **Several processes** that open the same database: SQLite or LMDB. Here, **only one process may use a file**. Where the file system has no file locks, as with some network drives, nothing stops a second one, and it damages the data.
- **SQL**: SQLite.
- **Very many writes** in databases of terabytes: RocksDB.
- **The fastest vector search on a server**: a vector database such as Qdrant.
- **Encryption at rest**: not built in. Use an encrypted file system.

| | shodh-redb | SQLite + sqlite-vec | LMDB | RocksDB | Qdrant |
|---|:---:|:---:|:---:|:---:|:---:|
| Transactions | ACID | ACID | ACID | ACID (`TransactionDB`) | -- |
| Vector search | graph, IVF-PQ | flat scan; ANN in alpha | -- | -- | HNSW |
| Large values | blob store | BLOB columns | -- | BlobDB | -- |
| Expiry | per key | manual | -- | per column family | -- |
| Change log | built-in | triggers | -- | -- | -- |
| Query language | -- | SQL | -- | -- | -- |
| Several processes | -- | yes | yes | -- | yes, as a server |
| Raw flash, no OS | experimental | -- | -- | -- | -- |
| Storage | one file or flash | one file | one file | directory | directory |

## Vector search

Both indexes are changed in the same transactions as everything else, search exactly while they are small, and can be limited by metadata.

| | IVF-PQ index | Graph index |
|---|---|---|
| Choose it for | devices that record all the time | collections that are searched much more often than changed |
| Training | once, when it has grown | never |
| Written per insert | little | 3 to 13 times as much |
| Space | about half | about twice |
| Reads per search at a recall@10 of 0.98 | about twice | about half |
| Limit by a list of ids, or by a distance | no | yes |

These are results with 100,000 synthetic vectors of 384 dimensions, see [BENCHMARKS.md](BENCHMARKS.md#graph-index).

### IVF-PQ index

It compares the query with every vector until it is trained. Training compresses the vectors and groups them into clusters.

```rust
use shodh_redb::{DistanceMetric, IvfPqIndexDefinition, IvfPqTrainingOptions, SearchParams};
use std::ops::ControlFlow;

// 384 dimensions, 256 clusters, 48 bytes per compressed vector
const NOTES: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("notes", 384, 256, 48, DistanceMetric::EuclideanSq)
        .with_raw_vectors(); // keeps the full vectors, for better results

let txn = db.begin_write()?;
txn.open_ivfpq_index(&NOTES)?.insert(1, &embedding)?;
txn.commit()?;

// Now and then, in a thread of the application. Others can read and write meanwhile.
if db.ivfpq_training_due(&NOTES)? {
    let options = IvfPqTrainingOptions::default();
    db.train_ivfpq_index(&NOTES, &options, |_| ControlFlow::Continue(()))?;
}

let txn = db.begin_read()?;
let notes = txn.open_ivfpq_index(&NOTES)?;
for found in notes.search(&txn, &query, &SearchParams::top_k(10))? {
    println!("{} at distance {}", found.key, found.distance);
}
```

### Graph index

```rust
use shodh_redb::{DistanceMetric, GraphIndexDefinition, GraphSearchParams};

const FACES: GraphIndexDefinition =
    GraphIndexDefinition::new("faces", 384, DistanceMetric::Cosine);

let txn = db.begin_write()?;
{
    let mut faces = txn.open_graph_index(&FACES)?;
    faces.insert_batch(many)?; // (id, vector) pairs; writes much less than single inserts
    faces.remove(2)?;
}
txn.commit()?;

let txn = db.begin_read()?;
let faces = txn.open_graph_index(&FACES)?;
let params = GraphSearchParams::top_k(10);
let nearest = faces.search(&txn, &query, &params)?;
// Only some of them: by a list of ids, by metadata, or by a function
let known = faces.search_ids(&txn, &query, &params, &[1, 5, 9])?;
let close = faces.search(&txn, &query, &params.with_min_cosine_similarity(0.8))?;
```

If fewer than `k` vectors match, or only few of many, it compares all that match.

### Without an index

`nearest_k` compares a query with all vectors of any iterator. Vectors can be stored in normal tables as `FixedVec<N>` or `DynVec`, or smaller as `ScalarQuantized<N>` (about 4 times) and `BinaryQuantized<N>` (32 times). Distances are Euclidean, cosine, dot product, Manhattan and Hamming.

### Combining signals

`CompositeQuery`, as in the first example, ranks blobs by similarity, age and distance in the graph of links together, and can be limited to a namespace and tags. It uses an IVF-PQ index in which the id of a vector is the `sequence` of its blob.

## Tables

### Prefixes and reading many keys

```rust
const EVENTS: TableDefinition<&str, u64> = TableDefinition::new("events");

let txn = db.begin_write()?;
{
    let mut events = txn.open_table(EVENTS)?;
    events.insert("arm:0001", 20)?;
    events.insert("arm:0002", 21)?;
    events.insert("camera:0001", 5)?;

    // Everything of the arm, newest first
    for event in events.prefix("arm:")?.rev() {
        let (key, value) = event?;
        println!("{} = {}", key.value(), value.value());
    }

    // Delete them
    events.drain_prefix("arm:")?;

    // Values in the order of the keys, `None` where there is no such key
    let values = events.get_many(&["camera:0001", "arm:0001"])?;
    assert!(values[0].is_some() && values[1].is_none());
}
txn.commit()?;
```

Strings, byte strings, byte arrays and tuples have prefixes. With integers, it does not compile, because they are not ordered by their bytes.

### Several values per key

```rust
use shodh_redb::{MultimapTableDefinition, ReadableMultimapTable};

const ROOMS: MultimapTableDefinition<&str, &str> = MultimapTableDefinition::new("rooms");

let txn = db.begin_write()?;
{
    let mut rooms = txn.open_multimap_table(ROOMS)?;
    rooms.insert("kitchen", "cup")?;
    rooms.insert("kitchen", "kettle")?;
    assert_eq!(rooms.get("kitchen")?.count(), 2);
}
txn.commit()?;
```

### Expiry (TTL)

Expired entries are no longer returned. Their space is used again after `purge_expired`. Needs `std`.

```rust
use shodh_redb::TtlTableDefinition;
use std::time::Duration;

const CACHE: TtlTableDefinition<&str, &str> = TtlTableDefinition::new("cache");

let txn = db.begin_write()?;
{
    let mut cache = txn.open_ttl_table(CACHE)?;
    cache.insert_with_ttl("weather", "rain", Duration::from_secs(1800))?;
    assert_eq!(cache.get("weather")?.unwrap().value(), "rain");
    cache.purge_expired()?; // frees the space of what has expired
}
txn.commit()?;
```

### Merge operators

```rust
use shodh_redb::NumericAdd;

const COUNTERS: TableDefinition<&str, u64> = TableDefinition::new("counters");

let txn = db.begin_write()?;
{
    let mut counters = txn.open_table(COUNTERS)?;
    counters.merge("grasps", &1u64.to_le_bytes(), &NumericAdd)?;
    counters.merge("grasps", &1u64.to_le_bytes(), &NumericAdd)?;
    assert_eq!(counters.get("grasps")?.unwrap().value(), 2);
}
txn.commit()?;
```

Also built in: `SaturatingAdd`, `FloatAdd`, `NumericMax`, `NumericMin`, `BitwiseOr` and `BytesAppend`. Implement `MergeOperator` for others.

### Change log (CDC)

Records every change of a row in the transaction that made it, to upload or to copy. Blobs and vector indexes are not included.

```rust
use shodh_redb::CdcConfig;

const POSES: TableDefinition<&str, u64> = TableDefinition::new("poses");

let db = Database::builder()
    .set_cdc(CdcConfig {
        enabled: true,
        retention_max_txns: 10_000,
    })
    .create("cdc.redb")?;

let txn = db.begin_write()?;
txn.open_table(POSES)?.insert("x", 7)?;
txn.commit()?;

// Continue where the last upload stopped
let txn = db.begin_read()?;
let position = txn.cdc_cursor("upload")?.unwrap_or(0);
let changes = txn.read_cdc_since(position)?;
for change in &changes {
    println!("{:?} in {}: {:?}", change.op, change.table_name, change.key);
}

if let Some(last) = changes.last() {
    let txn = db.begin_write()?;
    txn.advance_cdc_cursor("upload", last.transaction_id)?;
    txn.commit()?;
}
```

## Blobs

```rust
use shodh_redb::{CausalLink, ContentType, StoreOptions};

let txn = db.begin_write()?;
// In pieces, so that it does not have to fit into memory
let mut writer = txn.blob_writer(
    ContentType::OctetStream,
    "lidar scan",
    StoreOptions::with_tags(&["lidar", "outdoor"]),
)?;
writer.write(&first_half)?;
writer.write(&second_half)?;
let scan = writer.finish()?;

// What was made from it
let derived = StoreOptions::with_causal_link(CausalLink::derived(scan));
let map = txn.store_blob(b"a map", ContentType::OctetStream, "map", derived)?;
txn.commit()?;

let txn = db.begin_read()?;
let mut reader = txn.blob_reader(&scan)?.unwrap();
let part = reader.read_range(2_900, 200)?;
assert_eq!(part.len(), 200);
assert_eq!(txn.causal_children(&scan)?[0].child, map);
```

With `Builder::set_blob_dedup`, equal blobs are stored once.

## Running unattended

### Power cuts and SD cards

By default, a commit is on the storage when it returns. That is slow on SD cards and wears them out. `Builder::set_max_loss_window`, as in the first example, collects the syncs instead: a power cut then loses at most the commits of about the last second, always the newest ones, and never leaves half of one. If the storage is too slow for that, or a write transaction stays open for long, `Database::loss_window_status` says so.

Single commits can still be made durable at once, with `Durability::Immediate`, or all of them with `Database::make_durable`.

### Backups

While others read and write. A backup has the content of one durable commit, and is verified when it is made and when it is restored.

```rust
db.backup("sunday.backup")?;
// Later: only what has changed since
db.backup_incremental("monday.delta", "sunday.backup")?;

Database::restore_incremental("sunday.backup", "monday.delta", "restored.redb")?;
```

### Compaction

Makes the file smaller in steps of limited time, while the database is in use. A slow sync of the storage can make a step take longer.

```rust
use std::time::Duration;

let compaction = db.start_compaction()?;
loop {
    let progress = compaction.step_for(Duration::from_millis(20))?;
    // `blocked` says what keeps old pages in use, such as a long read transaction
    if progress.complete || progress.blocked.is_some() {
        break;
    }
}
```

### Many threads that write

There is one write transaction at a time, and any number of readers beside it.

```rust
use shodh_redb::WriteBatch;

const LOG: TableDefinition<u64, &str> = TableDefinition::new("log");

// Batches that several threads submit at the same time share one sync
db.submit_write_batch(WriteBatch::new(|txn| {
    txn.open_table(LOG)?.insert(1, "started")?;
    Ok::<(), Error>(())
}))?;
```

### Compression

Off by default. Choose it when creating the database, with `Builder::set_compression`: `CompressionConfig::Lz4` is the fast one, `CompressionConfig::Zstd` makes data smaller. A database can only be opened with the feature it was created with.

## Microcontrollers and `no_std`

**Experimental:** tested on simulated flash with power cuts, but not on a real board yet.

Without the `std` feature, it needs a heap but no operating system. Tables, blobs and both vector indexes work, but blobs have no time, because there is no clock. TTL, backups, group commit and the loss window with a thread need `std`; there is `set_max_loss_window_with_clock` instead of the last one.

`FlashBackend` replaces the file system: it spreads wear, replaces bad blocks and survives power cuts. With the `embedded-storage` feature, `NorFlashRange` uses any NOR flash that has an [`embedded-storage`](https://crates.io/crates/embedded-storage) driver. For other flash, implement `FlashHardware`.

It needs at least 96 KB of flash. The [device check](embedded/README.md), with a table and a small vector index, stays below 120 KB of heap. `Builder::set_cache_size` and `Builder::set_region_size` control memory use. [`embedded`](embedded/README.md) has firmware for the ESP32, S3, C3, C6 and H2, and explains how to add other boards.

In a browser (`wasm32-unknown-unknown`), turn `std` off. With it, commits panic.

## Performance

Measured on Windows 11 and x86_64 in April 2026, before 0.5.0. The code has changed since, that for vectors the most. There are no numbers for small devices yet.

- **SIFT1M** (1 million vectors, IVF-PQ, one thread): a recall@1 of 95% with 1,018 queries per second, or 99% with 157.
- **5 million keys against LMDB and RocksDB**: the fastest for individual writes and random reads. RocksDB was faster at loading (39 s to 58 s) and at writes in batches (0.8 s to 3.6 s), LMDB at range scans (1.8 s to 2.1 s) and with 32 reading threads (0.7 s to 1.2 s).

[BENCHMARKS.md](BENCHMARKS.md) has all numbers and how to reproduce them. Distances use AVX2 on x86_64 with `std`, and NEON on 64-bit ARM. Other targets use normal code.

## Upgrading from 0.6

Files of 0.4.0 and later open without work on your side. Make a copy first: once 0.7 has changed a file, older versions may refuse it. These changes can need work:

- **Incremental backups** have a new format and API. Make a new full backup.
- **Vector indexes** return an error if they are opened with another metric or dimension than they were created with. `with_nprobe` had no effect before, and now has.
- **Filters** no longer return vectors without metadata.
- **Blob namespaces** longer than 63 bytes, tags longer than 32 bytes, and more than eight tags are refused. Before, they were cut.
- **Compaction loops** have to stop when `CompactionProgress::blocked` is set.
- **Chips without atomic compare-and-swap**, such as the ESP32-C3, have to select a `portable-atomic` feature, usually through their HAL.

[CHANGELOG.md](CHANGELOG.md) has everything, and [LIMITATIONS.md](LIMITATIONS.md) what to know before relying on it. The most important: if an ordinary disk is full during a commit, the database has to be opened again.

## Feature flags

| Flag | Default | Description |
|---|---|---|
| `std` | yes | Files, threads, TTL, backups, group commit, AVX2 on x86_64 |
| `compression_lz4` | no | LZ4 compression of values |
| `compression_zstd` | no | Zstandard compression of values |
| `compression` | no | Both |
| `embedded-storage` | no | Any NOR flash with an `embedded-storage` driver |
| `logging` | no | Messages through the `log` crate |
| `cache_metrics` | no | Counters of the page cache |
| `metrics` | no | Metrics of the whole database, includes `cache_metrics` |

## Credits and license

The B-tree, its transactions and crash recovery come from [redb](https://github.com/cberner/redb) by Christopher Berner. Vector indexes, blobs, TTL, merge operators, CDC, the flash backend and the rest described here were added in this project. [docs/design.md](docs/design.md) describes the file format.

[Apache License, Version 2.0](LICENSE). Copyright 2025-2026 Varun Sharma. Derived from redb, Copyright 2018-2026 Christopher Berner, which is dual-licensed MIT OR Apache-2.0; shodh-redb is distributed under Apache-2.0, as that dual licence permits.
