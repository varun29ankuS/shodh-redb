# Benchmarks

## Vector Search: SIFT1M

IVF-PQ (inverted file with product quantization) on the standard [SIFT1M](http://corpus-texmex.irisa.fr/) dataset -- 1 million 128-dimensional vectors, 10,000 queries, Euclidean distance.

### Index Configuration

| Parameter | Value |
|---|---|
| Dimensions | 128 |
| Clusters (nlist) | 256 |
| Subquantizers (M) | 16 (8 floats each) |
| K-means iterations | 15 |
| Training vectors | 10,000 |
| Raw vectors stored | Yes (for reranking) |
| Storage engine | B-tree (copy-on-write, ACID) |

### Results

**Full recall benchmark (k=100)**

| Mode | nprobe | recall@1 | recall@10 | recall@100 | QPS | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|
| PQ-only | 10 | 0.4245 | 0.5214 | 0.5907 | 1,521 | 0.64 ms | 0.84 ms | 1.12 ms |
| rerank | 1 | 0.5280 | 0.4779 | 0.4108 | 495 | 1.82 ms | 3.43 ms | 5.24 ms |
| rerank | 10 | 0.9567 | 0.9515 | 0.9174 | 337 | 2.72 ms | 4.59 ms | 5.50 ms |
| rerank | 50 | 0.9913 | 0.9990 | 0.9900 | 157 | 5.75 ms | 9.61 ms | 11.17 ms |

**Top-10 queries (realistic use case)**

| Mode | nprobe | recall@1 | recall@10 | QPS | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| k10 | 10 | 0.9531 | 0.9258 | 1,018 | 0.90 ms | 1.55 ms | 1.92 ms |
| k10 (200 candidates) | 10 | 0.9561 | 0.9457 | 816 | 1.13 ms | 1.91 ms | 2.26 ms |
| k10 (500 candidates) | 10 | 0.9566 | 0.9512 | 484 | 1.88 ms | 3.17 ms | 3.71 ms |

**Build time:** 30.78s (single-threaded, includes k-means training)

### Key Takeaways

- **95.3% recall@1 at 1,018 QPS** for top-10 reranked queries -- the sweet spot for most applications
- **99.1% recall@1** achievable at nprobe=50 (157 QPS) when accuracy is critical
- **PQ-only scan at 1,521 QPS** -- useful for fast approximate filtering before reranking
- Sub-millisecond p50 latency for top-10 queries
- All queries run single-threaded with ACID transactions on an embedded B-tree

### How to Reproduce

```bash
# Download SIFT1M dataset
wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar xzf sift.tar.gz

# Run benchmark
SIFT1M_PATH=./sift cargo bench -p shodh-redb-bench --bench recall_benchmark
```

### Environment

| | |
|---|---|
| CPU | Intel Core i7-1355U (10 cores, up to 5.0 GHz) |
| RAM | 8 GB DDR4 |
| OS | Windows 11 |
| Rust | 1.89.0 |
| Profile | release (optimized + debuginfo) |
| Date | 2026-04-13 |

## Graph Index

The graph index and the IVF-PQ index, on the same data, measured by `examples/vector_index_comparison.rs`. The vectors are synthetic: 384 dimensions, 100 clusters, fixed seed, Euclidean distance, 200 queries from the same clusters. Real embeddings can give other numbers.

"Reads" are the pages or runs of pages read from the file per query with a page cache of 4 MiB. The machine (Windows 11, an SSD) was shared with other builds: the queries per second (q/s) of the same setting usually differed by up to a factor of two between runs, and in single cases by far more, so compare the reads. The recall, reads and bytes written were the same in every run. No SD card was measured.

**100,000 vectors**

| Index | Setting | recall@10 | q/s, all cached | q/s, 4 MiB cache | Reads | KiB read |
|---|---|---|---|---|---|---|
| graph | ef 64 | 0.9530 | 2,292 | 598 | 112 | 448 |
| graph | default (ef 96) | 0.9855 | 1,635 | 362 | 168 | 671 |
| graph | ef 192 | 1.0000 | 952 | 191 | 335 | 1,342 |
| IVF-PQ, 48 subvectors | nprobe 5, 50 reranked | 0.9175 | 345 | 199 | 180 | 1,192 |
| IVF-PQ, 48 subvectors | nprobe 10, 100 reranked | 0.9785 | 223 | 122 | 348 | 2,031 |
| IVF-PQ, 48 subvectors | nprobe 20, 400 reranked | 1.0000 | 119 | 44 | 1,043 | 5,156 |
| IVF-PQ, 192 subvectors | nprobe 2, 50 reranked | 0.8680 | 248 | 136 | 129 | 724 |
| IVF-PQ, 192 subvectors | nprobe 5, 50 reranked | 0.9995 | 116 | 82 | 206 | 1,301 |

| 100,000 vectors | Training | Build | Written per insert, 1000 / 100 / 1 in a transaction | Pages used | File |
|---|---|---|---|---|---|
| graph | none | 181 s | 49 / 82 / 167 KB | 446 MB | 543 MB |
| IVF-PQ, 48 subvectors | 12 s | 42 s | 4 / 8 / 58 KB | 219 MB | 379 MB |
| IVF-PQ, 192 subvectors | 27 s | 117 s | 8 / 16 / 65 KB | 240 MB | 269 MB |

**10,000 vectors**

| Index | Setting | recall@10 | q/s, all cached | q/s, 4 MiB cache | Reads | KiB read |
|---|---|---|---|---|---|---|
| graph | ef 48 | 0.9970 | 1,413 | 439 | 42 | 167 |
| graph | default (ef 96) | 1.0000 | 718 | 250 | 88 | 353 |
| IVF-PQ, 48 subvectors | nprobe 5, 50 reranked | 0.9985 | 600 | 363 | 79 | 492 |
| IVF-PQ, 192 subvectors | nprobe 5, 50 reranked | 1.0000 | 151 | 97 | 120 | 748 |

| 10,000 vectors | Training | Build | Written per insert, 1000 / 100 / 1 in a transaction | Pages used | File |
|---|---|---|---|---|---|
| graph | none | 32 s | 24 / 45 / 122 KB | 44 MB | 134 MB |
| IVF-PQ, 48 subvectors | 2 s | 4 s | 3 / 3 / 48 KB | 22 MB | 23 MB |
| IVF-PQ, 192 subvectors | 7 s | 15 s | 4 / 6 / 48 KB | 25 MB | 33 MB |

With 100,000 vectors, the graph index needs about half the reads for a recall of 0.98, and answers several times as many queries if all is cached. For a recall of 0.9995 or more, IVF-PQ with 192 subvectors needs fewer reads, and about as many KiB. IVF-PQ always takes about half the space, and writes much less: the graph index writes 3 to 13 times as much per insert, the most compared with 48 subvectors and many inserts in a transaction.

The graph index at default settings with 100,000 vectors and other metrics: cosine 0.9815 with 169 reads, dot product 0.9885 with 554 reads (vectors of different lengths, ef 192).

**Filters.** 100,000 vectors, default settings, 10 results. The matching vectors are spread evenly. Each cell has the recall@10 and the reads. "Compared" is a plain comparison of all vectors that match, given as a list of ids.

| Matching | Euclidean, predicate | Euclidean, list | Euclidean, compared | Dot product, predicate | Dot product, list | Dot product, compared |
|---|---|---|---|---|---|---|
| 1 in 2 | 0.9945, 248 | 0.9945, 248 | - | 0.9830, 822 | 0.9830, 822 | - |
| 1 in 10 | 0.9920, 290 | 0.9920, 290 | - | 0.9695, 1,008 | 0.9695, 1,008 | - |
| 1 in 30 | 0.9960, 571 | 0.9960, 571 | 1.0000, 5,716 | 0.9745, 2,714 | 0.9750, 3,017 | 1.0000, 5,719 |
| 1 in 100 | 0.9825, 2,058 | 0.9965, 2,600 | 1.0000, 2,824 | 0.9875, 3,581 | 1.0000, 2,824 | 1.0000, 2,824 |
| 1 in 300 | 0.9995, 1,722 | 1.0000, 751 | 1.0000, 751 | 1.0000, 1,609 | 1.0000, 639 | 1.0000, 639 |
| 1 in 1000 | 1.0000, 990 | 1.0000, 0 | 1.0000, 0 | 1.0000, 932 | 1.0000, 0 | 1.0000, 0 |

At 1 in 30 with the Euclidean distance, a search answered 108 queries per second with a 4 MiB cache, and comparing all of them 14. With the dot product it was 27 to 14, and with everything cached there was no difference. A filter by metadata instead of a predicate reads the metadata of each vector it checks: 1,331 reads and 52 queries per second. The memory of a search, without the page cache, was at most 0.5 MB. With `ef` 4096, up to 256 links per vector and 30,000 vectors of 32 dimensions, it was at most 1.6 MB with a filter. An endless artificial graph gives the limits, which hold for any number of vectors: about 1 MB with default settings and 4 MB with those.

**Layout.** Before it was built, a simulation with 100,000 vectors compared layouts at equal recall (0.979, ef 96): vector and codes of the neighbours in one record took 174 reads, and in two tables 344. Two tables write 12 to 14% less for batches of 1000 or 100 inserts, and as much for single ones. With more dimensions they save more. One code per vector instead of one per link never got above a recall of 0.92 when 80 vectors were reranked.

**Replacing vectors.** With 20,000 vectors and the cosine distance, half of them were replaced, four times. The recall@10 stayed at 0.9995 or above, and the reads between 98 and 103.

```sh
cargo run --release --example vector_index_comparison -- 100000 384 euclidean both
```

## Tables

5 million key-value pairs, 24-byte keys, 150-byte values. Measured in April 2026 with version 0.4.0, on Windows 11 and x86_64. Not measured again since.

| Operation | shodh-redb | LMDB | RocksDB |
|---|---|---|---|
| Bulk load 5M | 57.9s | 95.3s | 39.4s |
| Individual writes 1K | 73ms | 228ms | 2,123ms |
| Batch writes 100K | 3.6s | 8.8s | 778ms |
| Random reads 1M | 1.97s | 2.18s | 5.70s |
| Range scans 500K | 2.12s | 1.76s | 14.1s |
| Multi-threaded reads (32t) | 1.23s | 0.67s | 4.59s |

RocksDB is faster at loading and at writes in batches, and LMDB at range scans and with many reading threads.

```sh
cargo bench -p shodh-redb-bench --bench lmdb_benchmark
```

## Blob Store

Also from April 2026, with version 0.4.0.

| Operation | Ops/sec | Throughput |
|---|---|---|
| Small writes (1K x 4KB) | 18,686 | 73 MB/s |
| Large writes (100 x 1MB) | 127 | 127 MB/s |
| Sequential reads (1K blobs) | 137,170 | 536 MB/s |
| Range reads (1K x 1KB slice) | 185,957 | 182 MB/s |
| Dedup writes (1K identical) | 47,612 | 1000x ratio |

```sh
cargo bench -p shodh-redb-bench --bench blob_benchmark
```

## Vector Distances

Also from April 2026, on x86_64 with AVX2. NEON on 64-bit ARM has not been measured.

| Function | dim=128 | dim=384 | dim=1536 | Peak throughput |
|---|---|---|---|---|
| `dot_product` | 6.2 ns | 17.8 ns | 75.8 ns | 173 GB/s |
| `euclidean_distance_sq` | 9.6 ns | 23.8 ns | 92.5 ns | 133 GB/s |
| `cosine_similarity` | 13.7 ns | 34.6 ns | 124.8 ns | 99 GB/s |
| `manhattan_distance` | 7.3 ns | 21.2 ns | 102.1 ns | 145 GB/s |
| `hamming_distance` | 18.5 ns | 12.5 ns | -- | 62 GB/s |

```sh
cargo bench --bench criterion_vector_ops
```
