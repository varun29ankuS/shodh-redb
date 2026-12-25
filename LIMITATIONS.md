# Known Limitations

## Concurrency

- **Single-writer, multiple-reader**: Only one write transaction can be active at a time. Multiple read transactions can run concurrently with a single writer. File locking (`try_lock`/`try_lock_shared`) prevents the same process from opening a database twice and returns `DatabaseAlreadyOpen` on conflict. On platforms where file locks are unsupported (e.g., some network filesystems), the lock is silently skipped -- do not rely on file locking alone for multi-process safety.

## Durability

- **`Durability::None` page reclamation**: Non-durable commits defer page freeing when concurrent readers exist. This prevents MVCC corruption but means page reclamation is delayed until readers close or a durable commit runs. Write-heavy non-durable workloads with long-lived readers may see higher memory/file usage.

- **Loss window**: Commits can only become durable while no write transaction is open. One that stays open for more than half of `Builder::set_max_loss_window` can therefore break the window for the commits before it. `Database::loss_window_status` reports this. The clock may stand still while the device sleeps, so call `Database::make_durable` before that.

- **Repair after a power cut**: Unless the last durable commit used quick-repair, opening the database reads all of it. Commits that become durable because of a loss window do not use quick-repair.

- **Backups within a loss window**: `Database::backup` copies the last durable commit. Call `Database::make_durable` before to include all commits.

- **Dropping a database**: This waits for an open write transaction to end. If the same thread has begun it, the file stays open until that transaction ends instead. A thread that has a transaction which another thread has begun must end it before dropping the database, or it waits forever.

## Storage

- **No at-rest encryption**: Data is stored unencrypted on disk. Use filesystem-level encryption (LUKS, FileVault, BitLocker) if encryption at rest is required.

- **Max value size**: Individual values are limited to 3 GiB.

- **Manual compaction**: There is no automatic compaction. `compact()` needs exclusive access: no other transactions and no savepoints. `start_compaction()` works in small steps while the database is in use, each limited by time or pages. Read transactions and history snapshots delay when the file becomes smaller, and savepoints block it. A step can exceed its limit if the storage takes long for one sync.

- **Full storage of fixed capacity**: A transaction that does not fit fails with `OutOfSpace` and changes nothing. Deleting may also fail while a read transaction or a savepoint still needs the deleted pages, and works again once they are released. A few pages are always left for deleting a persistent savepoint. If history snapshots need the pages, only one transaction fails, since the next one removes older snapshots. With change records (CDC) without a retention limit, deleting may free nothing, because the old content is kept. A transaction that deletes needs space for a copy of every page that it changes, and only a part of the storage is kept for that: an eighth, but at least 16 pages (or a quarter if there are fewer than 64) and at most 256. If it fails, delete less in one transaction.

- **Full disk**: If an ordinary disk is full when a commit needs more space, the commit fails, and so does everything after it, with `PreviousIo`. Free some space and open the database again: it is then at the last durable commit. Storage of fixed capacity does not have this problem, see above.

- **File size growth**: Space freed by deletes and updates is reused by later writes, but the file usually only becomes smaller through compaction.

- **Deleting many entries in one transaction**: Change data capture keeps every deleted entry, with its old value, in memory until the commit. This includes `drain_prefix()` and deleting a table. Renaming a table records each of its rows twice, and restoring a savepoint those that it changes. On a full storage of fixed capacity, there may be no space for these records. The transaction then fails with `OutOfSpace` and changes nothing: delete the rows in several transactions first.

- **Prefixes**: The keys of a table can be scanned by prefix if they are byte strings, strings, byte arrays or tuples, but not if they are of a user-defined type. The elements of a tuple prefix must be equal to those of the key: a prefix of a string inside a tuple is not supported.

## Backups

- **File growth during a backup**: A backup keeps the commit that it copies, like a read transaction. Until it is complete, space freed by later commits is not reused, so the database file grows by about as much as is written in the meantime. Avoid very slow destinations while many changes are made. Whenever the file grows, the commit that needs the space takes longer.

- **Non-durable commits**: A backup has the last durable commit. Commits with `Durability::None` after it are not included, and neither are commits within a loss window that are not durable yet. Call `make_durable()` before the backup to include them.

- **Incremental backups read everything**: They are small, but making one reads all of the database and most of the full backup.

- **Files only**: Backups are written to files, so they need the `std` feature.

## TTL

- **Lazy eviction**: Expired entries are not returned, but stay in the file until `purge_expired()` is called for their TTL table. It reads the whole table, so its cost depends on all entries, not only on the expired ones: call it more rarely for a large table. The space of purged entries is used again. `compact()` makes the file smaller.

- **`no_std`**: TTL is not available without the `std` feature (requires system clock).

## Graph Vector Index

- **Space**: Each vector is stored in full, with 1 bit per dimension for each of its up to 40 links. At 384 dimensions it takes one page of 4 KiB, at 768 and 1024 dimensions 8 KiB.

- **Writes**: An insert or removal also rewrites the records of other vectors. With 100,000 vectors of 384 dimensions, an insert in a transaction of its own wrote 167 KB, and in transactions of 1000 inserts 49 KB. This is 3 to 13 times as much as the IVF-PQ index with 48 subvectors, so for devices that record all the time, choose that one. Use `insert_batch` and `remove_batch`, and collect changes into larger transactions, to spare SD cards and flash.

- **Approximate**: Results can be missing. With the same settings, more are missing the more vectors there are: the recall@10 at default settings was 1.0 with 10,000 synthetic vectors, and 0.98 to 0.99 with 100,000. More were not measured. Use `with_ef_search` or `with_ef` to raise it. With a filter that few vectors match, it compares all of them, which reads each. Filters that about 1 in 100 of 100,000 vectors match are the slowest, for the dot product also those that 1 in 30 match, with 2,000 to 3,600 pages read. With the dot product and a filter, more results are missing: the recall@10 was 0.9695 with 1 in 10 matching.

- **Filters by metadata or predicate** that few vectors match check every vector. If the ids are known, `search_ids` is faster.

- **Metrics**: Euclidean, cosine and dot product, not Manhattan. The dot product needs more reads for the same recall if the lengths of the vectors differ much.

- **Memory**: A search remembers nodes it has seen. The limit for this depends only on the settings, not on the size of the index. With a filter, it is about 1 MB with the default ones, 0.25 MB without `std`, and 4 MB with the largest ones (`ef` 4096 and 256 links per vector). Without a filter, it is 0.5, 0.125 and 2 MB. In measurements with 100,000 vectors and default settings, a search needed at most 0.5 MB with a filter, and 0.1 MB without one. `search_ids` also copies the list, with 8 bytes per id. An insert holds `ef_construction` vectors, and `verify()` needs up to 32 bytes per vector.

- **Reproducible only on the same kind of processor**: The same seed and the same operations give the same graph, but the distances can differ in the last bits with other SIMD instructions.

- **Removing on a full storage of fixed capacity**: Vectors can still be removed, and `clear()` works, but with little space left, a removed vector that connects three or more others keeps its space until enough of them are removed too, or until a later insert or removal near it has space for deleting it. So removing a few vectors may free nothing. Searches do not return such vectors, but still read them. How many vectors one transaction can remove depends on the pages that are kept for deleting: in tests with storages of 128 and 256 pages, 2 and 4 of them. If it fails, nothing is changed, and the next one can remove fewer. On a storage of only 512 KiB, a vector of 3072 dimensions could not be removed, but one of 2048 could, and on 1 MiB also one of 3072.

- **Damage**: If a record is damaged, operations that need it fail. `verify()` checks an index, also that every vector can be reached, and `clear()` empties it to be filled again. If the settings are damaged, delete it with `delete_graph_index()`.

- **Failed changes**: If an insert or removal cannot be written completely, for example because the storage is full, or if the iterator given to `insert_batch` or `remove_batch` panics, the transaction can no longer be committed. Use a transaction of its own if other changes must not be lost.

- **Change data capture** does not include the index. To copy it to another database, record the vectors in a table of your own.

## IVF-PQ Vector Index

- **Training is up to the application**: No thread is started for it. Until the application calls `Database::train_ivfpq_index()`, searches compare the query with every vector, so they become slower as the index grows. `Database::ivfpq_training_due()` says when to call it. Without `std` there is no pause between its write transactions, unless the callback makes one.

- **An index is trained once**: Centroids and codebooks are not adapted when the data changes later. `train()` computes new ones, but removes all vectors, and does all its work in one write transaction.

- **Training can keep a writer waiting for longer than its time limit**: With `std`, `Database::train_ivfpq_index()` moves as many vectors per write transaction as fit into `IvfPqTrainingOptions::with_max_step_time()` (20 ms). This is a target: a commit waits for the storage, and a cluster is written as a whole when enough vectors have been added to it. If that alone takes longer, for example on a slow SD card or with most vectors in one cluster, so do some of the transactions. Centroids and codebooks (`4 * dim * (clusters + 256)` bytes) are stored in one transaction. Readers never wait. Without `std` there is no time limit, only `with_vectors_per_step()`.

- **Some inserts take longer**: Small changes of a trained index are collected, and written into their cluster when there are more than a 32nd of its vectors (at least 16, at most 1024). The `insert`, `insert_batch` or `remove` call that reaches this writes the whole cluster, `8 + num_subvectors` bytes for each vector in it. With enough clusters, these stay small.

- **Very large clusters on a full storage of fixed capacity**: Removing vectors writes their cluster again, in one piece, once enough removals are collected or to make room. At most 256 pages (1 MiB) are kept for deleting. A cluster of more than about 512 KiB, which is 9,000 vectors with 48 subvectors, may not fit into them. Removals are then only recorded, which takes a little space instead of freeing it, unless the index also stores the full vectors, whose space is freed. So removing vectors could stop working in the end. This was calculated, not tested. Choose enough clusters that each stays well below this size.

- **Savepoint reverts training**: Restoring a savepoint taken before training will revert the index to its pre-training state.

- **Recall vs. speed**: PQ is lossy compression. Recall depends on the number of subvectors, training data quality, and `nprobe` at search time.

## Cache

- **System-aware default**: Default cache size is 25% of physical RAM, clamped to [16 MiB, 1 GiB]. Override with `Builder::set_cache_size()`.

- **Dynamic 90/10 initial split**: The cache starts with a 90% read / 10% write partition. Total usage is enforced by a memory budget with cross-stripe eviction: when the write buffer grows under pressure, read-cache entries are evicted to stay within the configured size. Use `Builder::set_memory_budget()` for explicit 70/20/10 (read/write/overhead) partitioning.

## `no_std`

- **Spin-lock with timeout**: The `no_std` build uses a spin-lock with a configurable timeout instead of OS mutexes. Under high contention this can busy-wait.

- **No file I/O**: There is no file backend without `std`. Use `FlashBackend` for raw flash, or implement `StorageBackend`.

- **No TTL**: System clock is unavailable.

- **Blobs have no time**: For the same reason, the time of every blob is 0. Searching blobs by time finds nothing useful, and the recency signal of `CompositeQuery` has no effect.

## WebAssembly in a Browser

- **Turn `std` off**: With the `std` feature on `wasm32-unknown-unknown`, commits panic, because there is no system clock. WASI has one and works.

## Error Handling

- **`Value` trait**: The `Value::from_bytes` trait method returns `Self`, not `Result<Self>`. If on-disk table definition metadata is corrupted, `InternalTableDefinition::from_bytes` panics with a diagnostic message. On `std` builds, all internal call sites wrap this in `catch_unwind` and convert panics to `StorageError::Corrupted`. On `no_std` builds, corrupt metadata causes an unrecoverable panic. All other deserialization paths return `StorageError::Corrupted` directly.
