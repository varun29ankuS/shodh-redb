# redb - Changelog

## 0.7.1 - 2026-12-26

Fixes online compaction while other threads write. The API and the file format have
not changed.

* Fixed online compaction making almost no progress while a thread begins one write
  transaction after another. Now each step waits only for writers that came before
  it, and later ones wait for that step.
* Fixed many short compaction steps passing a writer that had just arrived. On a busy
  computer this could take tens of milliseconds, instead of at most one step.
* If compaction steps follow each other without a pause, every write can now wait for
  one. Use `step_for` with a short time where writes must not be delayed for long.
* Rewrote the README around use on devices. Its examples are now tested.

## 0.7.0 - 2026-12-25

This release is about running unattended on small devices: backups and compaction
that do not stop writes, a limit for what a power cut can undo, storage that can be
completely full, and vector indexes that work without training. Tests cut the power at
every write, but it has not run on a real microcontroller board yet.

Files of 0.4.0 and later still open. Some changes are breaking: see the entries that
say so.

* **Backups no longer stop writes.** `Database::backup` held the write lock
  while it copied the file. Now it copies the last durable commit while writes
  continue. It verifies every page, and an existing backup is only replaced by a
  complete one. Opening a backup reads all of it once.
* After a long read transaction or backup, commits release the pages that it kept
  in steps. Before, the next commit released all of them, and took longer the
  more had been written.
* **Breaking: new incremental backups.** The earlier ones silently left out
  blobs, multimap tables, TTL tables and other data. `backup_incremental` now
  takes a full backup instead of a transaction id, and has everything.
  `restore_incremental` and `restore_backup` create a database from backups and
  verify them. Files of the earlier format cannot be read. `export_incremental`,
  `import_incremental`, `apply_incremental_backup`, `IncrementalSnapshot` and
  `IncrementalImportReport` were removed.
* **Graph vector index** (`open_graph_index`), a second kind of vector index. It
  needs no training, and vectors can be inserted, replaced and removed at any
  time. Searches can be limited by metadata, a list of ids, a predicate, or a
  maximum distance, and return `k` results if so many vectors match. A vector
  without metadata does not match a filter. `delete_graph_index` deletes an
  index. Table names that begin with `__graph:` are now reserved, and the
  tables of an index cannot be deleted or renamed one by one. If an application
  has such a table of its own in an older file, it can still delete it, or rename
  it to open it again: `list_tables` returns the handle for that. If a change of
  the index cannot be written completely, for lack of space for example, the
  transaction can no longer be committed.
* Change data capture leaves out the internal tables of vector indexes, also of
  IVF-PQ. They could not be used anywhere else, and one insert changes many of
  their records, which were all held in memory until the commit.
* **Blobs written by 0.4 are readable again.** 0.5.0 changed where blobs are
  stored without converting existing ones: 0.5 and 0.6 report them as corrupted,
  and may replace them, because they number new blobs from zero. Opening a
  database for writing now converts them, and also repairs databases that 0.5 or
  0.6 have changed since. Blobs that were replaced cannot be restored. While
  converting, the file grows by up to four times the size of its blobs.
* **Breaking for chips without atomic compare-and-swap (Cortex-M0+, RV32IMC):**
  the firmware now selects the `portable-atomic` strategy, usually through its
  HAL. Before, builds for the ESP32-C2 and C3 with `esp-hal` failed. See the
  comment in `Cargo.toml`.
* **Prefix scans:** `prefix` of normal, multimap and TTL tables iterates, in both
  directions, over all keys that start with a byte string or string, or whose
  first elements are those of a shorter tuple. It does not compile for keys such
  as integers, whose order is not that of their bytes. `drain_prefix` and
  `extract_prefix_if` remove such entries.
* `get_many` returns the values of many keys at once, in the order of the keys.
* **Vector indexes work without training.** `insert` and `search` no longer fail
  with `IndexNotTrained`: the index compares the query with every vector until it
  is trained. `Database::train_ivfpq_index` changes it to IVF-PQ in small steps
  while others read and write, and continues after a crash. With `std`, it aims
  to keep other writers waiting for at most 20 ms at a time.
  `Database::ivfpq_training_due` says when that is worth it. Trained indexes and
  their files stay as they are. Versions before 0.7 report an index that is not
  or not completely trained as not trained. Calling `train` there on one that is
  not trained removes its vectors. They refuse to change one that is being trained.
* **Vector searches with a filter no longer return vectors without metadata.** Before,
  these matched every filter. To find them, give them metadata.
* **A vector index that could not be changed completely is no longer committed.**
  When `insert`, `insert_batch`, `remove` or `train` fails half way, for example
  because the storage is full, `commit` now returns `TransactionPoisoned`. Before,
  the application could commit an index whose tables did not match: vectors that
  were counted but not found, or found but impossible to remove. The trait
  `StorageWrite` has two new methods for this and the graph index, `poison` and
  `storage_table_exists`.
* **Breaking: IVF-PQ indexes no longer ignore what they are told.**
  * Opening an index with another metric or dimension than it was created with
    returns an error, as for the graph index. Before, the metric of the file was
    used without notice.
  * `IvfPqIndexDefinition::with_nprobe` had no effect. Now searches probe as many
    clusters as it says when `SearchParams::nprobe` is 0, which `top_k` sets. The
    default is the square root of the number of clusters, but at least 10 as
    before. So indexes with more than 120 clusters find more by default, and take
    longer for it. Composite queries do the same instead of always probing 16.
  * Distances for cosine are always one minus the cosine. Before, results that
    were not re-ranked had the negative cosine.
  * Searching for a zero vector with the cosine metric returns an error instead of
    nothing, as for the graph index.
* A vector index that does not exist is reported as
  `StorageError::TableDoesNotExist`, which is new, and no longer as an internal
  error.
* Tables can no longer be renamed to the reserved names that begin with
  `__ivfpq:`. Change data capture would silently leave them out.
* **Small changes of a trained vector index write much less.** `insert`,
  `insert_batch` and `remove` wrote every cluster they changed as a whole. Now
  small changes go into a table first, and into the cluster together. Searches
  find exactly the same. Versions before 0.7 refuse to use an index that has such
  changes. Indexes in files of 0.6 work without being converted.
* **Vectors can be removed from an index on a full storage** of fixed capacity.
  Before, `remove` failed with `OutOfSpace` until something else was deleted. It
  may now use some of the pages that are kept for deleting. `StorageWrite` and
  `WriteTable` have new methods for this, with default implementations:
  `space_for_removal` and `st_insert_for_removal`.
* This also works for a graph index. If there is too little space for connecting
  everything around a removed vector anew, only what is necessary is changed.
  `StorageWrite::values_without_reserve`, with a default implementation, tells
  the index when.
* **Several handles for one vector index** in a transaction see each other's
  changes. Before, a handle that was opened before another one trained the index
  used the old centroids: it stored wrong codes, and the index lost vectors. The
  number of vectors could also be wrong. A handle for reading that is used with a
  later transaction had the same problem. `insert_batch` fails if its iterator
  trains the index. The number of vectors is now stored by each operation, not
  when the handle is dropped, and `flush` updates `config`.
* `Database::salvage` no longer panics when the file has a vector index. The tables
  of the index are kept as raw bytes, like all tables that it recovers.
* `train` keeps the vectors of an index that was not trained before.
* `NorFlashRange` (feature `embedded-storage`) runs a database on any NOR flash
  that has an `embedded-storage` driver.
* **Compaction in steps of limited time.** `CompactionHandle::step_for` takes a
  time limit, and `step_pages` a number of pages, also without std. Before, one
  step could copy the entire database. The time no longer depends on the size of
  the database, waiting writers go before the next step, and a step tells what
  blocks it (`CompactionProgress::blocked`). Also:
  * `CompactionProgress` is `#[non_exhaustive]`. It and the metrics now contain
    the real number of pages, and `on_compaction_complete` gets their total.
  * A loop that calls `step` until `complete` must now also look at `blocked`.
    Otherwise it goes on for as long as a reader, a savepoint or a history
    snapshot is in the way.
  * `run` returns when readers are in the way, and has no limit of 10,000 steps.
  * Compaction in steps reports damaged pages instead of copying them.
* `compact()` also reports damaged pages. Before, it copied them and gave them a
  valid checksum, so that the damage could no longer be found.
* On storage of fixed capacity, space that was freed can be used at once.
* **Deleting many entries no longer makes the file grow.** `retain`, `drain`,
  `extract_if`, `purge_expired` and similar kept every page they replaced until
  they were done. Purging 20,000 small entries made a file of 2 MB grow to 249 MB.
* **Vector distances use NEON on 64-bit ARM** (Raspberry Pi 3 to 5, phones, Apple
  silicon), also without `std`. Before, only x86_64 had SIMD code. The last
  digits of results can differ from those of earlier versions.
* A commit that does not fit on storage of fixed capacity is now aborted with
  `OutOfSpace`. Before, it could end with `RecoveryRequired`, and the database
  had to be reopened. Deleting also works when there is no free page left, and
  removing old change records (CDC) no longer needs many free pages. A full
  storage cannot get stuck because of history snapshots or a persistent
  savepoint: there are always enough pages left to remove these, and if history
  snapshots prevent writing, the oldest of them are removed.
* `Builder::set_region_size` sets the region size. On `no_std` the default is
  now 16 MiB, for new databases only.
* **Fixed for commits with `Durability::None`:**
  * Pages that were replaced while a reader was open were never freed, so the
    file kept growing.
  * After `check_integrity`, the next such commit could fail.
  * `compact` and `compact_blobs` returned `TransactionInProgress` while such
    commits were pending.
* `Builder::set_max_loss_window` limits what a power cut can undo to the commits
  of, for example, the last second, without a sync at every commit. It also
  works when writes stop. `Durability::Immediate` still syncs at once. On
  `no_std`, use `set_max_loss_window_with_clock`.
* `Database::make_durable` makes all earlier commits durable.
* **Fixed data loss:**
  * A commit that failed could damage data that later commits relied on.
  * `insert_batch` of a vector index deleted a cluster when it did not find an
    id in it.
  * `FlashBackend` could lose data in a power cut, and wore out the blocks of
    its journal.
  * A crash while creating or growing a database could leave a file that cannot
    be opened.
  * A power cut while the file was growing could leave a file that cannot be
    opened.
  * `check_integrity` discarded commits with `Durability::None`, and could then
    damage later ones. It now makes them durable.
  * Renaming a table after changing it in the same transaction, or restoring a
    savepoint in a transaction that then failed, could damage the database.
  * Restoring a savepoint that 0.4 made before the first blob was stored
    panicked.
  * A damaged list of free pages was used without verifying it, so pages in use
    could be overwritten. It is now verified and, if necessary, rebuilt when
    opening a database.
* **Damaged files** no longer cause panics, stack overflows or endless loops in
  the known cases, and stored vector index settings are verified before use.
* **Change data capture records every change of a table.** `get_mut`, `pop_first`,
  `pop_last`, `insert_reserve`, deleting or renaming a table and restoring a
  savepoint left no change records, so a copy that applies them became wrong without
  an error. The last three are recorded as changes of all rows that they affect,
  which are held in memory until the commit, and need space for their records.
* `read_cdc_since` and `read_cdc_range` no longer fail with
  `CdcCursorBehindRetention` although nothing was removed. This happened when
  transactions without changes came after the position.
* **Breaking: blob namespaces and tags that are too long are refused.** Namespaces
  were cut after 63 bytes and tags after 32, so that different ones could become the
  same and their blobs were mixed. Tags after the eighth were ignored. Storing such a
  blob and searching for such a name now return an error. Blobs that earlier versions
  stored with a longer name are found by its first 63 or 32 bytes,
  unless the cut was inside of a character.
* Deleting a blob whose namespace was cut inside of a character left its entry in the
  index.
* **Streamed blobs are deduplicated.** With `Builder::set_blob_dedup`, a blob written
  with `blob_writer` counted as a duplicate, but its data was stored again and never
  freed. Now it is stored once, and deleting the blobs also frees what earlier versions
  have stored twice. Streamed blobs below the minimum size are no longer deduplicated,
  like others.
* `blob_stats` no longer leaves out data that blobs share once the first of them is
  deleted.
* A `BlobWriter` that is dropped without `finish` no longer leaves its data behind.
* Storing blobs on storage of fixed capacity leaves the pages that are needed for
  deleting, as inserting into tables does. Before, blobs could fill it completely.
* `causal_chain` and `causal_path` stop when links between blobs form a circle.
* **Dropping a `Database` while the same thread has a write transaction** no longer
  waits forever. The transaction can still be committed, and the file is closed when it
  ends.
* A panic in a batch of a group commit no longer blocks all later ones. The batch fails
  with the new `GroupCommitError::BatchPanicked`, and those committed with it with
  `PeerFailed`.
* **`Database::salvage`** recovers the values of compressed databases and multimap tables.
  Before, it wrote compressed bytes as values, and multimap tables as normal ones in an
  internal format. A multimap table is now recovered as one, and the new database has
  the compression of the damaged one.
* `salvage` and `verify_backup` use the other commit if the latest one is damaged, as
  opening the database does, and refuse a file with another page size.
* Damaged tuples and derived types no longer panic, and a small damaged value can no
  longer make decompression reserve gigabytes. The former needs `shodh-redb-derive` 0.1.1
  for derived types.
* A saved list of free pages that does not fit to the size of the file is rebuilt.
* The command line tool no longer panics on some long texts, and does not print control
  characters in table names.
* **Compatibility promise:** every release opens the files of all earlier ones,
  starting with 0.4.0. See `docs/design.md`.
* A file in a newer format is refused. Before, a commit in a newer format could
  be mistaken for a damaged one and be discarded.
* **Fixes ported from redb**, together with its tests:
  * A transaction in which an operation panicked can no longer be committed. It
    fails with the new `CommitError::TransactionPoisoned`.
  * Very many small entries in one page no longer overflow its entry count.
  * `compact` reports open transactions and savepoints instead of blocking, and
    no longer makes the file larger.
  * Aborted transactions with savepoints no longer leak pages.
  * `verify_backup` failed for valid compressed databases with multimap tables.
  * With a read transaction open during non-durable commits, pages could stay
    unused until the next repair.
  * The storage backend is closed exactly once, also after an I/O error.
* **Types:** a tuple, `Option`, `Vec` or array of a user-defined type no longer
  matches the one of a built-in type with the same name. Existing tables still
  open. **Versions before 0.7 cannot open tables with such types that 0.7
  created.**
* **Compression** works with blobs, change data capture, multimap tables, `insert_reserve`, persistent
  savepoints and raw iteration.
* `compression_zstd` requires `zstd` 0.13.4 because of security advisories for
  earlier versions. Its license changed from MIT to BSD-3-Clause.

## 0.6.0 - 2026-09-02

Hardening release. 69 commits since 0.5.0.

Eighteen defects.

Seventeen came from giving the fuzzer a memory. `fuzz/corpus/` had been sharing
a cache key derived from the fuzz source, which always hit exactly, so
`actions/cache` never re-saved it: every night restarted a cold 90-second search
over the same shallow states. Fixing that one cache key (#378) is what surfaced
them, and the reproducer for each is committed under `fuzz/regressions/` so none
can regress silently.

The eighteenth came from reading the issue tracker. Nothing in the fuzz work
would have found it: the corruption is silent rather than a panic, and no fuzz
target enables compression.

Twelve of the eighteen are reachable in a release build. Five are not crashes at
all -- they are silent wrong behaviour that no assertion would have caught. One
of those loses a committed transaction; another silently disables TTL.

Ten of the eighteen share one shape: a guard that existed at one site and not
at its twin.

Tag namespace: tagged `shodh-v0.6.0` (not `v0.6.0`), preserving upstream redb's
`v0.5.0` -- `v4.x.x` tag history.

### Breaking changes
* None. Public API surface unchanged from 0.5.0.

### Behaviour changes
* **`no_std` default cache budget is now 1 MiB, was 1 GiB (#375).** The budget
  is a ceiling enforced by eviction, not a reservation, so a budget above
  physical RAM meant eviction never ran and the read cache grew until the
  allocator failed. `no_std` targets that want a larger cache must now say so
  with `Builder::set_cache_size`.

### Bug fixes -- page cache
Four defects, three of which are silent in release builds:
* **A writable page could share its buffer with a live reader (#376).** `write`
  reused an `Arc` removed from the read cache, but removing an entry drops only
  the cache's reference; a `PageImpl` handed out earlier kept its clone.
* **`overwrite` returned stale page contents (#376).** The cached-entry branch
  won over the zeroing branch on a cache hit, so a freshly allocated page could
  surface the bytes of whatever occupied it before it was freed.
* **A cancelled write corrupted the byte budget (#377).** Freeing a page whose
  buffer was checked out skipped the accounting, so `write_buffer_bytes`
  drifted upward permanently and shrank the effective write cache for the life
  of the database.
* **Stale-length cache entries were treated as logic bugs (#377, #379).** Both
  caches are keyed by offset alone, so a page freed at one order and
  reallocated at another legitimately reuses the offset at a different length.
  The write-buffer case truncated writes in release builds.

### Bug fixes -- data correctness
* **Compression corrupted iterator reads and silently disabled TTL (#393,
  closes #323).** A value stored uncompressed sits behind a one-byte flags
  envelope. `get()` stripped it and the iterator path did not, so the same key
  read back as `hello` through `get()` and `\0hello` through `iter()`.

  For TTL tables the stored layout is `[flags][expiry u64 LE][value]`, so
  reading one byte early decoded the expiry as `expiry << 8` -- a timestamp far
  in the future. Every uncompressed entry looked permanently alive: iterators
  never skipped it and `purge_expired` removed nothing. Any table with short or
  incompressible values, such as embeddings or encrypted blobs, had TTL
  silently off whenever compression was enabled.

### Bug fixes -- durability
* **A committed transaction could be lost to a later crash (#392).**
  `restore_savepoint` freed every page allocated since the last commit,
  including the system-tree pages a `persistent_savepoint` earlier in the same
  transaction had just allocated -- which are live, because a restore rolls back
  the user tree and leaves system-tree changes in place. Freeing one discarded
  its pending write, so the commit persisted a system tree referencing bytes
  that were never written; the next open failed checksum verification and
  silently rolled back to the previous commit. No panic and no error: a
  transaction that returned `Ok` from a durable commit simply disappeared.
  Introduced in this fork by #305; upstream redb has no equivalent.

### Bug fixes -- liveness
* **`Database::drop` could hang forever on a corrupt file (#382).** The header's
  `num_regions` and the loaded allocator state can disagree; one site panicked
  on that and another answered it with a retryable `Ok(false)`, so the retry
  loop never terminated. Closing a database is not an exotic path -- every user
  reaches it, and the hang was silent.
* **Unbounded recursion on the B-tree mutation path (#383).** `MAX_TREE_DEPTH`
  had been enforced on every traversal since #306 and on no mutation. A corrupt
  tree with a cycle in its branch pointers recursed until the stack ran out,
  which cannot be caught and takes the process with it.
* **Compaction guessed how many commits a drain takes (#384).** A durable commit
  frees older entries while adding its own, so the count is not fixed. Both call
  sites hardcoded a guess and reported anything still pending as a logic bug.

### Bug fixes -- crafted-file robustness
* Bound `page_size` instead of allocating whatever the header claims (#365).
* Bound the blob region against the real file (#370).
* Stop a compressed value envelope naming its own allocation size (#369).
* Make layout recalculation total on untrusted input (#368).
* Reject a free list that would allocate a page twice (#366).
* A torn commit slot is recoverable, not fatal (#372).
* A leaf entry range read off disk is checked before slicing (#386), and every
  caller handles an entry that cannot be read (#388) -- making the accessor
  fallible only moved the panic until the callers were followed.
* An uncommitted-page check on a disk-derived page number returns `Corrupted`
  rather than tripping a bare `assert!` that ships in release builds (#387).
* A page copy compares both lengths before `copy_from_slice` (#389). Two of the
  four sites take their destination from `allocate(required)`, which rounds up
  to a power-of-two order, so a source length that is not a clean order size
  yields a larger destination and the same panic.
* An allocator order beyond the last bitmap is rejected instead of indexing past
  it (#390), on both the free and the record-allocation recursion.

### Bug fixes -- vector indexing
* Validate every vector that reaches a distance computation, including the
  training paths (#367).
* Correct the scalar quantization error bound (#373). The previous bound scaled
  only with the value range and omitted the f32 representation floor, which is
  proportional to magnitude, so it rejected correct output for data clustered
  far from zero.

### Testing and CI
* **The fuzz corpus now persists and accumulates (#378).** It had shared a
  cache key derived from the fuzz source, which hit exactly and so was never
  re-saved -- every night restarted a cold search. Corpus is now cached under a
  run-scoped key, minimised with `cargo fuzz cmin`, and budgets are raised.
* **`thumbv6m-none-eabi` is compiled in CI (#375).** The Cortex-M0+ support the
  manifest pays for on every build was previously never built.
* `fuzz_redb` no longer deadlocks against its own write transaction (#356), and
  its leaked-page check tolerates a database left corrupt by simulated IO
  errors (#361).
* `begin_read_at` eviction test waits for the race window instead of hoping it
  opened (#371).

### Known issues
* The `fuzz_db_image` OOM that motivated #365 has not recurred. Four consecutive
  nightlies run that target for 600s against a persistent, growing corpus --
  strictly harder than the 300s cold run that first hit it -- with no
  out-of-memory error. A local check driving 1000 opens of mutated images showed
  the working set flat at 9-10 MiB, so nothing accumulates per open either.
  Recorded as resolved by #365 bounding `page_size` rather than removed
  silently, since "has not recurred" is weaker than a proof.
(none outstanding)

## 0.5.0 - 2026-05-04

Hardening release. 78 commits since 0.4.0. Theme: production-readiness --
panic elimination, B-tree depth limits, MVCC correctness, fuzz/soak test
coverage, audit hardening, CI rigor.

Tag namespace: this release is tagged `shodh-v0.5.0` (not `v0.5.0`) to
preserve upstream redb's existing `v0.5.0` -- `v4.x.x` tag history. The
crate version on crates.io remains `0.5.0`.

### Breaking changes
* None. Public API surface unchanged from 0.4.0.

### New features
* **Chunked B-tree blob storage (#305).** Blobs stored as B-tree-keyed chunks
  rather than allocator extents. Better space efficiency, online compaction
  support, improved crash recovery semantics.
* **Criterion benchmark CI gate (#302).** Pure-compute benchmarks
  (`vector_ops`) gate PRs; I/O benchmarks (`kv`, `blob`, `ivfpq`) are
  advisory. Two-tier design with statistical noise rejection (paired
  regressed-magnitude analysis, 20% threshold, requires 3+ benchmarks
  regressed simultaneously).
* **Bench gate stability:** CPU pinning + tighter statistics for
  reproducibility on shared GitHub runners.
* **Dynamic cache budget.** `Builder` no longer requires explicit cache
  size to get sane defaults.
* **Salvage `rows_recovered` metric.** Accurate per-table recovered-row
  counts.
* **Release-mode CI compile coverage (#317).** Three new matrix entries
  (`Compile (release-default / release-all-features / release-no-features)`)
  prevent recurrence of `cfg(debug_assertions)`-gated regressions that
  pass debug-mode CI but break release builds.

### Bug fixes & hardening

#### Production-panic elimination
* Panic-free metadata deserialization (#309). Corrupted page metadata
  returns `StorageError::Corrupted` instead of panicking.
* Panic-free `LeafMutator` operations and varint encoding -- converted
  unwraps/asserts to typed `Result`.
* Panic-free page allocator and compaction paths.
* Eliminated panics in `verify_integrity` LE byte-ordering comparison
  (#299).
* Hardened 4 panic / silent-truncation vectors from audit round 2 (#315):
  `serialize_codebook` / `decode` in `ivfpq::pq`, blob `next_chunk_index`
  overflow, multimap `SubtreeV2` truncation.

#### B-tree correctness
* Depth limits on all recursive B-tree traversals plus a hard `compact()`
  recursion cap (#306). Previously, deeply unbalanced or maliciously
  crafted trees could exhaust stack.
* Typed `KeyComparator` in `verify_structure`. Was using raw byte
  comparison, broke LE-encoded keys.
* 18 new B-tree invariant tests covering rebalancing, splits, merges, and
  order preservation.

#### MVCC and transaction lifecycle
* System-page lifecycle fix (#303): defer `system_freed_pages` when live
  readers exist; clear after deferral to prevent double-free. Surfaces
  only under specific reader/writer interleaving -- found via P0
  hardening tests.

#### Release build (#317)
* `Clone for PageImpl` referenced the `cfg(debug_assertions)`-gated
  `open_pages` field unconditionally, breaking every `cargo build
  --release` against master. Fix: gate the bookkeeping line and field
  initializer to match the symmetric `Drop` impl. Cfg-gate dead release
  imports in `base.rs` and `page_manager.rs`.

#### Flash backend
* Flash-backend validation tightening with wear-out test coverage (#308).
* Flash soak test added; soak verification upgraded from `Quick` to `Full`
  integrity check.

#### Assertion hardening (#314)
* Tightened pre/postconditions, removed `assert!`-based control flow in
  user-reachable paths, converted `debug_assert!`-only invariants to
  release-checked `Result` returns where the cost is negligible.

#### `no_std`
* Gate `xxh3` AVX2 runtime detection behind `std`.
* `no_std` fallback for `value_checked()`.

#### CDC
* Documented CDC flush safety semantics.

#### Fuzz infrastructure
* Multiple `fuzz_redb` corpus and timeout fixes.
* Floor `crash_after_ops` at 2, min `page_size` 1024, cache 1 MB.
* Skip zero-ops/empty-transaction inputs (corpus pollution).

#### CI
* Replaced all non-ASCII characters across test/source files (CI gate).
* Two-tier benchmark design with statistical rigor.
* Resource-exhaustion test suite.
* Concurrent stress + crash recovery tests.
* 89 P0 hardening tests, 208 smoke tests, 18 B-tree invariant tests.
* WASI compilation: gate `proptest` behind `cfg(not(wasi))`.
* Release-mode compile coverage (see "New features" above).

### Documentation
* README positioning, vs-alternatives comparison table, compression flag
  matrix (#316).
* Production guidance: single-process recommendation, multi-process
  warning, TTL purge guidance, file-locking semantics.

## 0.4.0 - 2026-04-17

### Breaking changes
* Add `StorageError::Internal(String)` variant for invariant violations (previously `Corrupted`).
  Any exhaustive `match` on `StorageError`, `Error`, or `CompactionError` must be updated.
* Add `CompactionError::Cancelled` and `Error::CompactionCancelled` variants.

### New features
* **Observability**: `DatabaseObserver` trait with 10 lifecycle callbacks (commit, abort, read begin/end,
  compaction step/complete, train progress, blob write/dedup, checksum failure). Register via
  `Builder::set_observer()`. Zero-cost when unused (devirtualized `NoopObserver`).
* **Metrics**: `DbMetrics` struct with 12 atomic counters (behind `metrics` feature flag). Access via
  `Database::metrics()`. Covers write/read txn counts, pages alloc/freed, bytes written
  logical/physical, blob writes/dedup, vector searches, compaction pages relocated.
* **Blob compaction policy**: `BlobCompactionPolicy` struct with `fragmentation_threshold` and
  `min_dead_bytes`. Configure via `Builder::set_blob_compaction_policy()`. Advisory
  `Database::should_compact_blobs()` checks stats against policy.
* **Blob compaction with progress**: `Database::compact_blobs_with_progress()` accepts a callback
  invoked after each pass. Return `false` to cancel gracefully.
* **Online blob compaction**: `Database::start_blob_compaction()` returns `BlobCompactionHandle`
  that splits work into two phases, allowing concurrent readers between steps.
* IVF-PQ `search()` increments `vector_searches` metric. `train_with_progress()` fires
  `on_train_progress` observer callback at all 6 training phases.

### Bug fixes & hardening
* Reclassify ~38 `StorageError::Corrupted` sites to `StorageError::Internal` where the error
  indicates an internal invariant violation rather than on-disk corruption.
* 7 new fuzz targets (blob store, cluster blob, B-tree ops, IVF-PQ lifecycle).
* Parallel k-means training for IVF-PQ index.
* Accessor validation, CDC version byte hardening, savepoint hardening.
* `BlobWriterFinished` error variant, rerank candidates cap at 1M, CDC cursor-behind-retention detection.

## 3.1.1 - 2026-03-08
* Fix panic which could occur when inserting into a table with fixed size keys when `debug_assertions` are enabled
* Add additional information to the stats returned by `cache_stats()`

## 3.1.0 - 2025-09-25
* Implement `std::error::Error` for `SetDurabilityError`
* Fix compilation error on various non-tier-1 platforms, such as wasm32-unknown

## 3.0.2 - 2025-09-16
* Fix performance issue where a transaction with a large number of writes would cause
  `WriteTransaction::abort()` and committing non-durable transactions to become slow.

## 3.0.1 - 2025-08-23
* Fix correctness issue with `range()`, `extract_from_if()`, and `retain_in()`. If a RangeBounds
  with `start` > `end` was passed as an argument and `start` and `end` keys were stored in different
  internal pages in the database (i.e. a sufficient condition is that more than 4KiB of key-value
  pairs were between the two keys) then these methods would perform as if the argument had been
  `start..`
* Fix performance regression, from redb 2.x, where `Durability::None` commits could become linearly
  slower during a series of transactions.

## 2.6.3 - 2025-08-23
* Fix correctness issue with `range()`, `extract_from_if()`, and `retain_in()`. If a RangeBounds
  with `start` > `end` was passed as an argument and `start` and `end` keys were stored in different
  internal pages in the database (i.e. a sufficient condition is that more than 4KiB of key-value
  pairs were between the two keys) then these methods would perform as if the argument had been
  `start..`

## 1.5.2 - 2025-08-23
* Fix correctness issue with `range()`, `drain()`, and `drain_filter()`. If a RangeBounds
  with `start` > `end` was passed as an argument and `start` and `end` keys were stored in different
  internal pages in the database (i.e. a sufficient condition is that more than 4KiB of key-value
  pairs were between the two keys) then these methods would perform as if the argument had been
  `start..`

## 3.0.0 - 2025-08-09

### Removes support for file format v2.
Use `Database::upgrade()`, in redb 2.6, to migrate to the v3 file format.

### General storage optimizations
The v3 file format has been further optimized to reduce the size of the database. Databases with only
a few small keys will see the largest benefit, and the minimum size of a database file has decreased
from ~2.5MiB to ~50KiB. To achieve the smallest file size call `Database::compact()` before
dropping the `Database`.

Additionally, performance is ~15% better in bulk load benchmarks. This was achieved by implementing
a custom hash function for various in-memory `HashSet`s and `HashMap`s, and by optimizing the usage
of buffers held in `Arc`s to reduce the number of atomic instructions executed.

### Optimize storage of tuple types
Storage of variable width tuple types with arity greater than 1 is more efficient. The new format
elides the length of any fixed width fields and uses varint encoding for the lengths of all variable
width fields.

Note that this encoding is not compatible with the serialization of variable width tuples used in prior versions.
To load tuple data created prior to version 3.0, wrap them in the `Legacy` type.
For example, `TableDefinition<u64, (&str, u32)>` becomes `TableDefinition<u64, Legacy<(&str, u32)>>`.
Fixed width tuples, such as `(u32, u64)` are backwards compatible.

### Derive for Key and Value traits
`Key` and `Value` can be derived using the `redb-derive` crate. Note that it does not support
schema migration. The recommended pattern to migrate schema is to create a new table, and then
perform a migration from the old table to the new table.

### Read-only multi-process support
Multiple processes may open the same database file for reading by using the new `ReadOnlyDatabase`
type. On platforms which support file locks, this acquires a shared lock on the database file.

### Enable garbage collection in Durability::None transactions
Non-durable transactions will now free pages when possible (pages allocated in a preceding
non-durable transaction which are no longer referenced).
This resolves an issue where a long sequence of non-durable transactions led to significant growth
in the size of the database file.
This change increases the RAM required for a sequence of non-durable transactions, such that RAM
proportional to the net change in the database is now used. However, it will never use more than
about 0.2% of the database file size.

### Other changes

* Add `ReadOnlyDatabase`
* Add `Builder::open_read_only()`
* Add `StorageBackend::close()`
* Add `Table::get_mut()`
* Add `chrono_v0_4` feature flag which enables serialization of the `NaiveDate`, `NaiveTime`,
  `NaiveDatetime`, `DateTime<FixedOffset>`, and `FixedOffset` types in the `chrono` crate
* Add `uuid` feature flag which enables serialization of the `Uuid` type in the `uuid` crate
* Change `StorageBackend::read()` to accept a `&mut [u8]` output argument instead of returning
  a `Vec<u8>`
* Change `Table::insert_reserve()` to take `usize` instead of `u32` as the argument type
* Change `TypeName::name()` to be public
* Change `ReadTransactionStillInUse` to contain a `Box`
* Change `set_durability()` to return a `Result`
* Move `Database::cache_stats()` and `Database::begin_read()` to `ReadableDatabase` trait
* Rename `AccessGuardMut` to `AccessGuardMutInPlace`. Note that a new `AccessGuardMut` struct has
  been added; it serves a different purpose
* Remove `Durability::Paranoid`
* Fix a rare case where `check_integrity()` returned `Ok(false)` even though no repair was required,
  when called on a database that was not shutdown cleanly and was automatically repaired when opened
* Disallow access to the database from read transactions after the `Database` as been
  dropped. Access will now return `DatabaseClosed`

## 2.6.2 - 2025-08-02
* Forward compatibility improvement which makes the file format more flexible to support a potential
  future optimization

## 2.6.1 - 2025-07-24
* Fix a forward compatibility issue which caused a crash when opening databases created with redb
  3.x. Note that opening 3.x databases with redb 2.x is not generally supported and only works
  in certain situations.

## 2.6.0 - 2025-05-22

### Add support for the v3 file format.
This file format improves savepoints.
Savepoints in the v3 format have constant, and small, overhead. Creating
and restoring them is also much faster. The v3 file format also supports
savepoints on large databases (v2 has a limit around 32TB). This release
creates v2 databases by default. Use `Builder::create_with_file_format_v3()`
and `Database::upgrade()`, respectively, to enable and migrate to v3.

**The upcoming 3.0 release will only support the v3 file format.**

* Add `Builder::create_with_file_format_v3()`
* Add `Database::upgrade()`

## 2.5.0 - 2025-04-21
* Add `rename_table()` and `rename_multimap_table()`
* Add `Key` and `Value` implementations for the unary tuple type (i.e. `(T,)`)
* Fix an issue which could cause a panic when concurrently performing read and write transactions,
  when `debug_assertions` were enabled
* Optimize `retain()` and `retain_in()` to use less space in the database file
* Improve handling of some internal errors to return `LockPoisoned` instead of panicking

## 2.4.0 - 2024-12-30
* Add `Database::cache_stats()`
* Fix `open()` and `create()` to return `InvalidData` when they are called on a database file
  that is not a valid redb database
* Significantly speed up `restore_savepoint()`. The time is takes now scales with the change delta
  since the savepoint was captured, rather than the size of the database file
* `DatabaseStats::fragmented_bytes()` is now more accurate

## 2.3.0 - 2024-12-10
* Add `WriteTransaction::set_two_phase_commit()`
* Add `WriteTransaction::set_quick_repair()` which enables a faster repair mechanism at the cost of
  slower transaction commits
* `Durability::Paranoid` is now deprecated. Use `set_two_phase_commit(true)` instead
* Fix various bugs when repairing the database after an unclean shutdown. These could result in
  panics, leaked space in the database file, or database corruption

## 2.2.0 - 2024-10-27
* Implement `TableHandle` for `ReadOnlyTable`
* Fix bug in write cache, which caused pages to be evicted randomly. Pages are now evicted based on
  how recently they have been accessed

## 2.1.4 - 2024-10-10
* Optimize `first()` and `last()` to be almost 2x faster
* Improve in-memory cache algorithm to resolve edge cases where certain pages could become
  uncacheable under cache pressure
* Fix bug in read cache where the read cache could become disabled. This was likely to occur in
  multithreaded workloads when the read cache was smaller than the database file. This bug lead to
  5-10x performance degradations for some workloads

## 2.1.3 - 2024-09-14
* Significant performance optimizations to `compact()`
* Fix some additional cases where `compact()` did not fully compact the database
* Fix a panic that could occur in `commit()` or `abort()` after an IO error. `StorageError::PreviousIo` is now returned
* Fix a potential panic that could occur when repairing the database after a crash

## 2.1.2 - 2024-08-25
### Major fixes:
* Fix leak of database space that could occur when calling `restore_savepoint()`
* Fix leak of database space when calling `delete_multimap_table()`
* Fix database corruption which could occur when restoring a savepoint. This edge case is rare,
  and could only occur if the database was less than approximately 4TiB when the savepoint was
  created, and greater than 4TiB when the savepoint was restored
* Fix edge case where a transient I/O error that occurred during transaction commit, but then did
  not reoccur when the `Database` was dropped, could cause database corruption

**Important: If your application has called `restore_savepoint()`, `delete_multimap_table()`,
or you suspect it may have experienced a transient I/O error during transaction commit.
It is recommended that you run `check_integrity()` after upgrading to this version.
This will both detect corruption and clean up any leaked space.**

### Other changes and fixes:
* Optimize page freeing to reduce the size of the database file
* Fix several cases where `check_integrity()` would return `Ok(false)` instead of `Ok(true)`
* Fix some cases where `compact()` did not fully compact the database
* Make the metadata overhead returned by `WriteTransaction::stats()` more accurate
* Return `StorageError::ValueTooLarge` when a key-value pair exceeds a total of 3.75GiB.
  Previously, a panic would occur for key-value pairs that were approximately 4GiB.
* Downgrade several `info!` log messages to `debug!`
* Improve documentation

## 2.1.1 - 2024-06-09
* Fix panic that occurred when calling `compact()` when a read transaction was in progress
* Fix `ReadTransaction::close()` to return `Ok` when it succeeds
* Performance optimizations

## 2.1.0 - 2024-04-20
* Implement `Key` and `Value` for `String`
* Allow users to implement `ReadableTableMetadata`, `ReadableTable`, and `ReadableMultimapTable`

## 2.0.0 - 2024-03-22

### Major file format change
2.0.0 uses a new file format that optimizes `len()` to be constant time. This means that it is not
backwards compatible with 1.x. To upgrade, consider using a pattern like that shown in the
[upgrade_v1_to_v2](https://github.com/cberner/redb/blob/222a37f4600588261b0983eebcd074bb69d6e5a0/tests/backward_compatibility.rs#L282-L299) test.

### Other changes
* `check_integrity()` now returns a `DatabaseError` instead of a `StorageError`
* Table metadata methods have moved to a new `ReadableTableMetadata` trait
* Rename `RedbKey` to `Key`
* Rename `RedbValue` to `Value`
* Remove lifetimes from read-only tables
* Remove lifetime from `WriteTransaction` and `ReadTransaction`
* Remove `drain()` and `drain_filter()` from `Table`. Use `retain`, `retain_in`, `extract_if` or `extract_from_if` instead
* impl `Clone` for `Range`
* Add support for `[T;N]` as a `Value` or `Key` as appropriate for the type `T`
* Add `len()` and `is_empty()` to `MultimapValue`
* Add `retain()` and `retain_in()` to `Table`
* Add `extract_if()` and `extract_from_if()` to `Table`
* Add `range()` returning a `Range` with the `'static` lifetime to read-only tables
* Add `get()` returning a range with the `'static` lifetime to read-only tables
* Add `close()` method to `ReadTransaction`

## 1.5.1 - 2024-03-16
* Fix `check_integrity()` so that it returns `Ok(true)` when no repairs were preformed. Previously,
  it returned `Ok(false)`

## 1.5.0 - 2024-01-15
* Export `TableStats` type
* Export `MutInPlaceValue` which allows custom types to support `insert_reserve()`
* Add untyped table API which allows metadata, such as table stats, to be retrieved for at table
  without knowing its type at compile time
* Fix compilation on uncommon platforms (those other than Unix and Windows)

## 1.4.0 - 2023-11-21
* Add `Builder::set_repair_callback()` which can be used to set a callback function that will be invoked if the database needs repair while opening it.
* Add support for custom storage backends. This is done by implementing the `StorageBackend` trait and
  using the `Builder::create_with_backend` function. This allows the database to be stored in a location other
  than the filesystem
* Implement `RedbKey` and `RedbValue` for `char`
* Implement `RedbKey` and `RedbValue` for `bool`
* Implement `TableHandle` for `Table`
* Implement `MultimapTableHandle` for `MultimapTable`
* Fix panic that could occur when inserting a large number of fixed width values into a table within a single transaction
* Fix panic when calling `delete_table()` on a table that is already open
* Improve performance for fixed width types
* Support additional platforms

## 1.3.0 - 2023-10-22
* Implement `RedbKey` for `Option<T>`
* Implement `RedbValue` for `Vec<T>`
* Implement `Debug` for tables
* Add `ReadableTable::first()` and `last()` which retrieve the first and last key-value pairs, respectively`
* Reduce lock contention for mixed read-write workloads
* Documentation improvements

## 1.2.0 - 2023-09-24
* Add `Builder::create_file()` which does the same thing as `create()` but
  takes a `File` instead of a path
* Add `stats()` to tables which provides informational statistics on the table's storage
* Fix `WriteTransaction::stats()` to correctly count the storage used by multi-map tables
* Fix panics that could occur when operating on savepoints concurrently from multiple threads
  on the same `WriteTransaction`
* Implement `Send` for `WriteTransaction`
* Change MSRV to 1.66
* Performance optimizations

## 1.1.0 - 2023-08-20
* Fix panic when calling `compact()` on certain databases
* Fix panic when calling `compact()` when an ephemeral `Savepoint` existed
* Improve performance of `compact()`
* Relax lifetime requirements on arguments to `insert()`

## 1.0.5 - 2023-07-16
* Fix a rare panic when recovering a database file after a crash
* Minor performance improvement to write heavy workloads

## 1.0.4 - 2023-07-01
* Fix serious data corruption issue when calling `drain()` or `drain_filter()` on a `Table` that had
  uncommitted data

## 1.0.3 - 2023-06-30
* Fix panic when re-opening databases of certain, small, sizes

## 1.0.2 - 2023-06-29
* Fix panic when recovering some databases after a forceful shutdown
* Fix panic when recovering databases with multimaps that have fixed width values after a forceful shutdown

## 1.0.1 - 2023-06-26
* Fix panic that could occur after an IO error when reopening a database
* Fix panic that could occur after an IO error when opening a table
* Improve error message when opening a table twice to include a more meaningful line number
* Performance improvements

## 1.0.0 - 2023-06-16
### Announcement
redb has reached its first stable release! The file format is now gauranteed to be backward compatible,
and the API is stable. I've run pretty extensive fuzz testing, but please report any bugs you encounter.

The following features are complete:
* MVCC with a single `WriteTransaction` and multiple `ReadTransaction`s
* Zero-copy reads
* ACID semantics, including non-durable transactions which only sacrifice Durability
* Savepoints which allow the state of the database to be captured and restored later

#### Changes from 0.22.0:
* Stabilize file format
* Improve performance of `restore_savepoint()`

## 0.22.0 - 2023-06-12
* Fix panic while repairing a database file after crash
* Fix rare panic in `restore_savepoint()`

## 0.21.0 - 2023-06-09
* Improve cache heuristic. This asymptotically improves performance on large databases. Benchmarks show 30% to 5x+
* Fix rare crash that could occur under certain conditions when inserting values > 2GiB
* Fix crash when growing database beyond 4TiB
* Fix panic when repairing a database containing a multimap table with fixed width values
* Performance optimizations
* File format simplifications

## 0.20.0 - 2023-05-30
* Export `TransactionError` and `CommitError`. These were unintentionally private
* Implement `std::error::Error` for all error enums

## 0.19.0 - 2023-05-29
* Remove `Clone` bound from range argument type on `drain()` and `drain_filter()`
* File format changes to improve future extensibility

## 0.18.0 - 2023-05-28
* Improve errors to be more granular. `Error` has been split into multiple different `enum`s, which
  can all be implicitly converted back to `Error` for convenience
* Rename `savepoint()` to `ephemeral_savepoint()`
* Add support for persistent savepoints. These persist across database restarts and must be explicitly
  released
* Optimize `restore_savepoint()` to be ~30x faster
* Add experimental support for WASI. This requires nightly
* Implement `RedbKey` for `()`
* Fix some rare crash and data corruption bugs

## 0.17.0 - 2023-05-09
* Enforce a limit of 3GiB on keys & values
* Fix database corruption bug that could occur if a `Durability::None` commit was made,
  followed by a durable commit and the durable commit crashed or encountered an I/O error during `commit()`
* Fix panic when re-openning a database file, when the process that last had it open had crashed
* Fix several bugs where an I/O error during `commit()` could cause a panic instead of returning an `Err`
* Change `length` argument to `insert_reserve()` to `u32`
* Change `Table::len()` to return `u64`
* Change width of most fields in `DatabaseStats` to `u64`
* Remove `K` type parameter from `AccessGuardMut`
* Add `Database::compact()` which compacts the database file
* Performance optimizations

## 0.16.0 - 2023-04-28
* Combine `Builder::set_read_cache_size()` and `Builder::set_write_cache_size()` into a single,
  `Builder::set_cache_size()` setting
* Relax lifetime constraints on read methods on tables
* Optimizations to `Savepoint`

## 0.15.0 - 2023-04-09
* Add `Database::check_integrity()` to explicitly run repair process (it is still always run if needed on db open)
* Change `list_tables()` to return a `TableHandle`
* Change `delete_table()` to take a `TableHandle`
* Make `insert_reserve()` API signature type safe
* Change all iterators to return `Result` and propagate I/O errors
* Replace `WriteStrategy` with `Durability::Paranoid`
* Remove `Builder::set_initial_size()`
* Enable db file shrinking on Windows
* Performance optimizations

## 0.14.0 - 2023-03-26
* Remove `Builder::create_mmapped()` and `Builder::open_mmapped()`. The mmap backend has been removed
  because it was infeasible to prove that it was sound. This makes the redb API entirely safe,
  and the remaining `File` based backed is within a factor of ~2x on all workloads that I've benchmarked
* Make `Table` implement `Send`. It is now possible to insert into multiple `Table`s concurrently
* Expose `AccessGuardMut`, `Drain` and `DrainFilter` in the public API
* Rename `RangeIter` to `Range`
* Rename`MultimapRangeIter` to `MultimapRange`
* Rename `MultimapValueIter` to `MultimapValue`
* Performance optimizations

## 0.13.0 - 2023-02-05
* Fix a major data corruption issue that was introduced in version 0.12.0. It caused databases
  greater than ~4GB to become irrecoverably corrupted due to an integer overflow in `PageNumber::address_range`
  that was introduced by commit `b2c44a824d1ba69f526a1a75c56ae8484bae7248`
* Add `drain_filter()` to `Table`
* Make key and value type bounds more clear for tables

## 0.12.1 - 2023-01-22
* Fix `open()` on platforms with OS page size != 4KiB
* Relax lifetime requirements on argument to `range()` and `drain()`

## 0.12.0 - 2023-01-21
* Add `pop_first()` and `pop_last()` to `Table`
* Add `drain()` to `Table`
* Add support for `Option<T>` as a value type
* Add support for user defined key and value types. Users must implement `RedbKey` and/or `RedbValue`
* Change `get()`, `insert()`, `remove()`...etc to take arguments of type `impl Borrow<SelfType>`
* Return `Error::UpgradeRequired` when opening a file with an outdated file format
* Improve support for 32bit platforms
* Performance optimizations

## 0.11.0 - 2022-12-26
* Remove `[u8]` and `str` type support. Use `&[u8]` and `&str` instead.
* Change `get()`, `range()` and several other methods to return `AccessGuard`.
* Rename `AccessGuard::to_value()` to `value()`
* Add a non-mmap based backend which is now the default. This makes `Database::create()` and
  `Database::open()` safe, but has worse performance in some cases. The mmap backend is available
  via `create_mmapped()`/`open_mmapped()`. There is no difference in the file format, so applications
  can switch from one backend to the other.
* Better handling of fsync failures

## 0.10.0 - 2022-11-23
* Remove maximum database size argument from `create()`. Databases are now unbounded in size
* Reduce address space usage on Windows
* Remove `set_dynamic_growth()`
* Add `set_initial_size()` to `Builder`
* Optimize cleanup of deleted pages. This resolves a performance issue where openning a Database
  or performing a small transaction, could be slow if the last committed transaction deleted a large
  number of pages
* Remove `set_page_size()`. 4kB pages are always used now
* Add `iter()` method to `Table` and `MultimapTable`
* Fix various lifetime issues with type that had a lifetime, such as `&str` and `(&[u8], u64)`

## 0.9.0 - 2022-11-05
* Add support for dynamic file growth on Windows
* Add support for tuple types as keys and values
* Remove `Builder::set_region_size`
* Save lifetime from `Savepoint`
* Fix crash when using `create()` to open an existing database created with `WriteStrategy::TwoPhase`
* Fix rare crash when writing a mix of small and very large values into the same table
* Performance optimizations

## 0.8.0 - 2022-10-18
* Performance improvements for database files that are too large to fit in RAM
* Fix deadlock in concurrent calls to `savepoint()` and `restore_savepoint()`
* Fix crash if `restore_savepoint()` failed
* Move `savepoint()` and `restore_savepoint()` methods to `WriteTransaction`
* Implement `Iterator` for the types returned from `range()` and `remove_all()`

## 0.7.0 - 2022-09-25
* Add support for Windows
* Add `Database::set_write_strategy` which allows the `WriteStrategy` of the database to be changed after creation
* Make `Database::begin_write` block, instead of panic'ing, if there is another write already in progress
* Add `Database::savepoint` and `Database::restore_savepoint` which can be used to snapshot and rollback the database
* Rename `DatabaseBuilder` to `Builder`
* Performance optimizations for large databases

## 0.6.1 - 2022-09-11
* Fix crash when `Database::open()` was called on a database that had been created with `WriteStrategy::TwoPhase`
* Change default region size on 32bit platforms to 4GiB

## 0.6.0 - 2022-09-10
* Return `Err` instead of panic'ing when opening a database file with an incompatible file format version
* Many optimizations to the file format, and progress toward stabilizing it
* Fix race between read & write transactions, which could cause reads to return corrupted data
* Better document the different `WriteStrategy`s
* Fix panic when recovering a database that was uncleanly shutdown, which had been created with `WriteStrategy::Checksum` (which is the default)
* Fix panic when using `insert_reserve()` in certain cases

## 0.5.0 - 2022-08-06
* Optimize `MultimapTable` storage format to use `O(k * log(n_k) + v * log(n_v / n_k))` space instead of `O(k * log(n_k + n_v) + v * log(n_k + n_v))` space,
  where k is the size of the stored keys, v is the size of the stored values, n_k is the number of stored keys,
  n_v is the number of stored values
* Fix compilation errors for 32bit x86 targets
* Add support for the unit type, `()`, as a value
* Return an error when attempting to open the same database file for writing in multiple locations, concurrently
* More robust handling of fsync failures
* Change `MultimapTable::range` to return an iterator of key-value-collection pairs, instead of key-value pairs
* Automatically abort `WriteTransaction` on drop

## 0.4.0 - 2022-07-26
* Add single phase with checksum commit strategy. This is now the default and reduces commit latency by ~2x. For more details,
  see the [design doc](docs/design.md#1-phase--checksum-durable-commits) and
  [blog post](https://www.redb.org/post/2022/07/26/faster-commits-with-1pcc-instead-of-2pc/). The previous behavior is available
  via `WriteStrategy::Throughput`, and can have better performance when writing a large number of bytes per transaction.

## 0.3.1 - 2022-07-20
* Fix a bug where re-opening a `Table` during a `WriteTransaction` lead to stale results being read

## 0.3.0 - 2022-07-19
* Fix a serious data corruption issue that caused many write operations to corrupt the database
* Make redb region size configurable
* Implement garbage collection of empty regions
* Fixes and optimizations to make the file format more efficient

## 0.2.0 - 2022-06-10
* Add information log messages which can be enabled with the `logging` feature
* Add support for `[u8; N]` type
* Optimize storage of fixed width types. The value length is no longer stored, which reduces storage space by ~50% for `u64`,
  2x for `u32`, and also improves performance.

## 0.1.2 - 2022-05-08
* Change `insert()` to return an `Option<V>` with the previous value, instead of `()`

## 0.1.1 - 2022-04-24
* Improved documentation

## 0.1.0 - 2022-04-23
* Initial beta release
