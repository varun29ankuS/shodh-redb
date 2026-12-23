# Known Limitations

## Concurrency

- **Single-writer, multiple-reader**: Only one write transaction can be active at a time. Multiple read transactions can run concurrently with a single writer. File locking (`try_lock`/`try_lock_shared`) prevents the same process from opening a database twice and returns `DatabaseAlreadyOpen` on conflict. On platforms where file locks are unsupported (e.g., some network filesystems), the lock is silently skipped -- do not rely on file locking alone for multi-process safety.

## Durability

- **`Durability::None` page reclamation**: Non-durable commits defer page freeing when concurrent readers exist. This prevents MVCC corruption but means page reclamation is delayed until readers close or a durable commit runs. Write-heavy non-durable workloads with long-lived readers may see higher memory/file usage.

- **Loss window**: Commits can only become durable while no write transaction is open. One that stays open for more than half of `Builder::set_max_loss_window` can therefore break the window for the commits before it. `Database::loss_window_status` reports this. The clock may stand still while the device sleeps, so call `Database::make_durable` before that.

- **Repair after a power cut**: Unless the last durable commit used quick-repair, opening the database reads all of it. Commits that become durable because of a loss window do not use quick-repair.

- **Backups within a loss window**: `Database::backup` copies the last durable commit. Call `Database::make_durable` before to include all commits.

- **Dropping a database**: This waits for an open write transaction to end. If the same thread has it, it waits forever.

## Storage

- **No at-rest encryption**: Data is stored unencrypted on disk. Use filesystem-level encryption (LUKS, FileVault, BitLocker) if encryption at rest is required.

- **Max value size**: Individual values are limited to 3 GiB.

- **Manual compaction**: There is no automatic compaction. `compact()` needs exclusive access: no other transactions and no savepoints. `start_compaction()` works in small steps while the database is in use, each limited by time or pages. Read transactions and history snapshots delay when the file becomes smaller, and savepoints block it. A step can exceed its limit if the storage takes long for one sync.

- **Full storage of fixed capacity**: A transaction that does not fit fails with `OutOfSpace` and changes nothing. Deleting may also fail while a read transaction or a savepoint still needs the deleted pages, and works again once they are released. A few pages are always left for deleting a persistent savepoint. If history snapshots need the pages, only one transaction fails, since the next one removes older snapshots. With change records (CDC) without a retention limit, deleting may free nothing, because the old content is kept.

- **File size growth**: Space freed by deletes and updates is reused by later writes, but the file usually only becomes smaller through compaction.

- **Deleting many entries in one transaction**: Change data capture keeps every deleted entry, with its old value, in memory until the commit. This includes `drain_prefix()`.

- **Prefixes**: The keys of a table can be scanned by prefix if they are byte strings, strings, byte arrays or tuples, but not if they are of a user-defined type. The elements of a tuple prefix must be equal to those of the key: a prefix of a string inside a tuple is not supported.

## Backups

- **File growth during a backup**: A backup keeps the commit that it copies, like a read transaction. Until it is complete, space freed by later commits is not reused, so the database file grows by about as much as is written in the meantime. Avoid very slow destinations while many changes are made. Whenever the file grows, the commit that needs the space takes longer.

- **Non-durable commits**: A backup has the last durable commit. Commits with `Durability::None` after it are not included, and neither are commits within a loss window that are not durable yet. Call `make_durable()` before the backup to include them.

- **Incremental backups read everything**: They are small, but making one reads all of the database and most of the full backup.

- **Files only**: Backups are written to files, so they need the `std` feature.

## TTL

- **Lazy eviction**: Expired entries are not removed automatically. Call `purge_expired()` on each TTL table to reclaim space from expired entries. Purge frequency should be proportional to write rate — high-throughput tables may need purging every few seconds, low-write tables every few minutes. The cost of `purge_expired()` is O(expired entries), not O(total entries). File size grows monotonically until expired entries are purged and `compact()` is called.

- **`no_std`**: TTL is not available without the `std` feature (requires system clock).

## IVF-PQ Vector Index

- **Training is up to the application**: No thread is started for it. Until the application calls `Database::train_ivfpq_index()`, searches compare the query with every vector, so they become slower as the index grows. `Database::ivfpq_training_due()` says when to call it. Without `std` there is no pause between its write transactions, unless the callback makes one.

- **An index is trained once**: Centroids and codebooks are not adapted when the data changes later. `train()` computes new ones, but removes all vectors, and does all its work in one write transaction.

- **Training can keep a writer waiting for longer than its time limit**: With `std`, `Database::train_ivfpq_index()` moves as many vectors per write transaction as fit into `IvfPqTrainingOptions::with_max_step_time()` (20 ms). This is a target: a commit waits for the storage, and the clusters that vectors go to are written as a whole. If that alone takes longer, for example on a slow SD card or with most vectors in one cluster, so does each transaction. Centroids and codebooks (`4 * dim * (clusters + 256)` bytes) are stored in one transaction. Readers never wait. Without `std` there is no time limit, only `with_vectors_per_step()`.

- **Distances for cosine**: Results that are not re-ranked have the negative cosine as their distance, others one minus the cosine. This depends on the index and on `SearchParams::rerank`, not on whether the index is trained.

- **Savepoint reverts training**: Restoring a savepoint taken before training will revert the index to its pre-training state.

- **Recall vs. speed**: PQ is lossy compression. Recall depends on the number of subvectors, training data quality, and `nprobe` at search time.

## Cache

- **System-aware default**: Default cache size is 25% of physical RAM, clamped to [16 MiB, 1 GiB]. Override with `Builder::set_cache_size()`.

- **Dynamic 90/10 initial split**: The cache starts with a 90% read / 10% write partition. Total usage is enforced by a memory budget with cross-stripe eviction: when the write buffer grows under pressure, read-cache entries are evicted to stay within the configured size. Use `Builder::set_memory_budget()` for explicit 70/20/10 (read/write/overhead) partitioning.

## `no_std`

- **Spin-lock with timeout**: The `no_std` build uses a spin-lock with a configurable timeout instead of OS mutexes. Under high contention this can busy-wait.

- **No file I/O**: There is no file backend without `std`. Use `FlashBackend` for raw flash, or implement `StorageBackend`.

- **No TTL**: System clock is unavailable.

## Error Handling

- **`Value` trait**: The `Value::from_bytes` trait method returns `Self`, not `Result<Self>`. If on-disk table definition metadata is corrupted, `InternalTableDefinition::from_bytes` panics with a diagnostic message. On `std` builds, all internal call sites wrap this in `catch_unwind` and convert panics to `StorageError::Corrupted`. On `no_std` builds, corrupt metadata causes an unrecoverable panic. All other deserialization paths return `StorageError::Corrupted` directly.
