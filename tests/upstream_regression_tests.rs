//! Regression tests for bugs that this fork shared with redb.
//!
//! All but those in `fork` are from redb (<https://github.com/cberner/redb>), with
//! changes where our API differs.
#![cfg(not(target_os = "wasi"))]
#![allow(clippy::all, clippy::pedantic, dead_code, unused_imports)]

mod integration_tests {
    use rand::RngExt;
    use rand::prelude::SliceRandom;
    use shodh_redb::backends::{FileBackend, InMemoryBackend};
    use shodh_redb::{
        AccessGuard, BackendError, Builder, CommitError, CompactionError, Database, Durability,
        Key, MultimapRange, MultimapTableDefinition, MultimapValue, Range, ReadableDatabase,
        ReadableTable, ReadableTableMetadata, SetDurabilityError, StorageBackend, TableDefinition,
        TableStats, TransactionError, Value, WriteTransaction,
    };
    use shodh_redb::{
        DatabaseError, ReadableMultimapTable, SavepointError, StorageError, TableError,
    };
    use std::borrow::Borrow;
    use std::fs;
    use std::io::{ErrorKind, Write};
    use std::marker::PhantomData;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
    use std::thread;
    use std::time::Duration;
    const ELEMENTS: usize = 100;
    const PAGE_REUSE_VALUE_LEN: usize = 512 * 1024;
    const MIN_REUSED_VALUE_PAGES: u64 = 64;
    const MAX_PAGE_REUSE_METADATA_GROWTH: u64 = 16;
    const SLICE_TABLE: TableDefinition<&[u8], &[u8]> = TableDefinition::new("slice");
    const SLICE_TABLE2: TableDefinition<&[u8], &[u8]> = TableDefinition::new("slice2");
    const STR_TABLE: TableDefinition<&str, &str> = TableDefinition::new("x");
    const U64_TABLE: TableDefinition<u64, u64> = TableDefinition::new("u64");
    fn create_tempfile() -> tempfile::NamedTempFile {
        if cfg!(target_os = "wasi") {
            tempfile::NamedTempFile::new_in("/tmp").unwrap()
        } else {
            tempfile::NamedTempFile::new().unwrap()
        }
    }
    fn savepoint_integrity_value(i: u64, len: usize) -> Vec<u8> {
        vec![(i % 250) as u8 + 1; len]
    }
    #[derive(Clone, Debug, Default)]
    struct SharedInMemoryBackend {
        inner: Arc<RwLock<Vec<u8>>>,
    }
    impl StorageBackend for SharedInMemoryBackend {
        fn len(&self) -> Result<u64, BackendError> {
            Ok(self.inner.read().unwrap().len() as u64)
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
            let offset = usize::try_from(offset).unwrap();
            let end = offset + out.len();
            let guard = self.inner.read().unwrap();
            if end > guard.len() {
                return Err(std::io::Error::from(ErrorKind::UnexpectedEof).into());
            }

            out.copy_from_slice(&guard[offset..end]);
            Ok(())
        }

        fn set_len(&self, len: u64) -> Result<(), BackendError> {
            self.inner
                .write()
                .unwrap()
                .resize(len.try_into().unwrap(), 0);
            Ok(())
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            Ok(())
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
            let offset = usize::try_from(offset).unwrap();
            let end = offset + data.len();
            let mut guard = self.inner.write().unwrap();
            if end > guard.len() {
                return Err(std::io::Error::from(ErrorKind::UnexpectedEof).into());
            }

            guard[offset..end].copy_from_slice(data);
            Ok(())
        }
    }
    #[cfg(panic = "unwind")]
    #[derive(Debug)]
    struct PanickingBackend {
        inner: SharedInMemoryBackend,
        panic_writes: Arc<AtomicBool>,
    }
    #[cfg(panic = "unwind")]
    impl StorageBackend for PanickingBackend {
        fn len(&self) -> Result<u64, BackendError> {
            self.inner.len()
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
            self.inner.read(offset, out)
        }

        fn set_len(&self, len: u64) -> Result<(), BackendError> {
            self.inner.set_len(len)
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            self.inner.sync_data()
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
            assert!(!self.panic_writes.load(Ordering::SeqCst), "backend panic");
            self.inner.write(offset, data)
        }
    }

    // Regression test for a bug where renaming a table with pending (dirty) modifications
    // caused database corruption due to unfinalized checksums.
    //
    // Previously, `rename_table` wrote the table definition (with a DEFERRED placeholder
    // checksum) into the master btree AND kept the identical root in `pending_table_updates`.
    // During commit, `flush_table_root_updates()` compared the btree entry's root with the
    // pending update's root, found them equal, and skipped checksum finalization. The fix
    // adds an explicit dirty flag to pending updates so that checksum finalization is never
    // skipped for tables with uncommitted pages.
    #[test]
    fn rename_table_with_modifications_data_loss() {
        let tmpfile = create_tempfile();

        const ORIGINAL_TABLE: TableDefinition<u64, &str> = TableDefinition::new("original");
        const RENAMED_TABLE: TableDefinition<u64, &str> = TableDefinition::new("renamed");

        // Step 1: Create initial data in the "original" table and commit.
        {
            let db = Database::create(tmpfile.path()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(ORIGINAL_TABLE).unwrap();
                table.insert(0, "initial_value_0").unwrap();
                table.insert(1, "initial_value_1").unwrap();
            }
            txn.commit().unwrap();
        }

        // Step 2: Modify the table and rename it in the same transaction.
        {
            let db = Database::create(tmpfile.path()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(ORIGINAL_TABLE).unwrap();
                table.insert(2, "new_value_2").unwrap();
                table.insert(3, "new_value_3").unwrap();
                txn.rename_table(table, RENAMED_TABLE).unwrap();
            }
            txn.commit().unwrap();

            // Verify data is accessible within the same session.
            let read_txn = db.begin_read().unwrap();
            let table = read_txn.open_table(RENAMED_TABLE).unwrap();
            assert_eq!(table.get(0).unwrap().unwrap().value(), "initial_value_0");
            assert_eq!(table.get(1).unwrap().unwrap().value(), "initial_value_1");
            assert_eq!(table.get(2).unwrap().unwrap().value(), "new_value_2");
            assert_eq!(table.get(3).unwrap().unwrap().value(), "new_value_3");
            assert_eq!(table.len().unwrap(), 4);
        }

        // Step 3: Reopen and verify data survives and integrity check passes.
        {
            let mut db = Database::builder().create(tmpfile.path()).unwrap();
            let read_txn = db.begin_read().unwrap();
            let table = read_txn.open_table(RENAMED_TABLE).unwrap();
            assert_eq!(table.get(0).unwrap().unwrap().value(), "initial_value_0");
            assert_eq!(table.get(1).unwrap().unwrap().value(), "initial_value_1");
            assert_eq!(table.get(2).unwrap().unwrap().value(), "new_value_2");
            assert_eq!(table.get(3).unwrap().unwrap().value(), "new_value_3");
            assert_eq!(table.len().unwrap(), 4);
            drop(table);
            drop(read_txn);
            assert!(db.check_integrity().unwrap());
        }
    }
    // Regression test: restore_savepoint() does not clear pending_table_updates in the
    // TableTreeMut. When a table is opened, modified, and closed (dropped) before
    // restore_savepoint(), the modification is staged in pending_table_updates. On commit,
    // flush_table_root_updates() re-applies these stale updates, effectively undoing the
    // savepoint restore and causing data loss.
    #[test]
    fn savepoint_restore_data_loss_pending_table_updates() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let definition: TableDefinition<u64, &str> = TableDefinition::new("data_loss_test");

        // Step 1: Insert initial data and commit durably
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(definition).unwrap();
            table.insert(&1, "original").unwrap();
        }
        txn.commit().unwrap();

        // Step 2: In a new write transaction, create a savepoint BEFORE any modifications
        let txn = db.begin_write().unwrap();
        let savepoint = txn.ephemeral_savepoint().unwrap();

        // Step 3: Open table, insert new data, then close (drop) the table handle.
        // Dropping the table handle calls close_table() which stages the modified root
        // into pending_table_updates via stage_update_table_root().
        {
            let mut table = txn.open_table(definition).unwrap();
            table.insert(&2, "should_be_rolled_back").unwrap();
            table.insert(&3, "also_should_be_rolled_back").unwrap();
        }

        // Step 4: Restore the savepoint. This restores the table tree root to the
        // pre-modification state, BUT does not clear pending_table_updates.
        let mut txn = txn;
        txn.restore_savepoint(&savepoint).unwrap();

        // Step 5: Commit. During commit, flush_table_root_updates() drains
        // pending_table_updates and re-applies the stale modification from Step 3,
        // effectively undoing the savepoint restore.
        txn.commit().unwrap();

        // Step 6: Verify. After restoring the savepoint, keys 2 and 3 should NOT exist.
        // Only key 1 ("original") should be present.
        let read_txn = db.begin_read().unwrap();
        let table = read_txn.open_table(definition).unwrap();

        // Key 1 should still exist (it was committed before the savepoint)
        assert_eq!(table.get(&1).unwrap().unwrap().value(), "original");

        // BUG: Keys 2 and 3 should NOT exist after savepoint restore, but they do
        // because pending_table_updates re-applied the stale modification during commit.
        // When the bug is fixed, these assertions will hold:
        assert!(
            table.get(&2).unwrap().is_none(),
            "DATA LOSS BUG: key 2 should not exist after savepoint restore, \
         but pending_table_updates re-applied stale modifications"
        );
        assert!(
            table.get(&3).unwrap().is_none(),
            "DATA LOSS BUG: key 3 should not exist after savepoint restore, \
         but pending_table_updates re-applied stale modifications"
        );

        // Also verify the table length: should be 1, not 3
        assert_eq!(
            table.len().unwrap(),
            1,
            "DATA LOSS BUG: table should have 1 entry after savepoint restore, \
         but has {} due to stale pending_table_updates",
            table.len().unwrap()
        );
    }
    // Regression test: restore_savepoint() does not clear the freed_pages list in the
    // TableNamespace. When a table is modified (triggering copy-on-write B-tree operations)
    // and then the savepoint is restored, the old pages that were replaced during the
    // modification remain in freed_pages even though the restored tree root still references
    // them. On commit, these stale entries are stored in DATA_FREED_TABLE. In a subsequent
    // transaction, process_freed_pages() frees these pages from the allocator, even though
    // the committed tree still points to them. When those freed pages are reallocated and
    // overwritten by new data, the original table's B-tree becomes corrupted, causing data
    // loss.
    #[test]
    fn savepoint_restore_data_loss_stale_freed_pages() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        let table_a: TableDefinition<u64, &[u8]> = TableDefinition::new("table_a");
        let table_b: TableDefinition<u64, &[u8]> = TableDefinition::new("table_b");

        // Step 1: Insert initial data into table_a and commit durably.
        // This creates committed B-tree pages (leaves + branches) for table_a.
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_a).unwrap();
            for i in 0..100u64 {
                let value = vec![0u8; 200];
                table.insert(&i, value.as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();

        // Verify initial data is correct
        {
            let read_txn = db.begin_read().unwrap();
            let table = read_txn.open_table(table_a).unwrap();
            for i in 0..100u64 {
                let val = table.get(&i).unwrap().unwrap();
                assert!(val.value().iter().all(|x| *x == 0));
            }
        }

        // Step 2: In a new write transaction, create a savepoint, then modify all of
        // table_a's data (triggering copy-on-write which adds old pages to freed_pages),
        // then restore the savepoint and commit.
        //
        // BUG: restore_savepoint() resets the tree root but does NOT clear freed_pages.
        // The old pages (which the restored root still references) remain in freed_pages.
        // commit() stores them in DATA_FREED_TABLE, marking live pages for future freeing.
        let txn = db.begin_write().unwrap();
        let savepoint = txn.ephemeral_savepoint().unwrap();

        {
            let mut table = txn.open_table(table_a).unwrap();
            // Modify every entry to force copy-on-write on all leaf pages.
            // The old leaf pages go into freed_pages; new pages are allocated.
            for i in 0..100u64 {
                let overwrite = vec![0xFFu8; 200];
                table.insert(&i, overwrite.as_slice()).unwrap();
            }
        }

        // Restore the savepoint: resets the tree root to its pre-modification state,
        // frees the newly allocated pages, but leaves freed_pages untouched.
        let mut txn = txn;
        txn.restore_savepoint(&savepoint).unwrap();
        drop(savepoint);

        // Commit: flush_and_close() drains freed_pages (which still contains the stale old
        // pages) and stores them in DATA_FREED_TABLE[current_txn]. The committed user root
        // still references those pages.
        txn.commit().unwrap();

        // Step 3: Commit an empty transaction. During durable_commit(),
        // process_freed_pages() processes DATA_FREED_TABLE entries from Step 2 and frees the
        // stale pages from the allocator. The committed tree root still points to them.
        let txn = db.begin_write().unwrap();
        txn.commit().unwrap();

        // Step 4: Insert data into a DIFFERENT table (table_b) so that the allocator reuses
        // the freed pages. This overwrites the old B-tree nodes of table_a with table_b data.
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_b).unwrap();
            for i in 0..300u64 {
                let filler = vec![0xBBu8; 200];
                table.insert(&i, filler.as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();

        // Step 5: Read table_a. If the bug is present, the original pages have been freed
        // and overwritten by table_b's data. Reading table_a's B-tree will encounter
        // corrupted nodes, leading to wrong values, missing keys, or read errors.
        let read_txn = db.begin_read().unwrap();
        let table = read_txn.open_table(table_a).unwrap();

        let mut data_loss_detected = false;
        for i in 0..100u64 {
            match table.get(&i) {
                Ok(Some(val)) => {
                    let v = val.value();
                    if v.len() != 200 || v.iter().any(|x| *x != 0) {
                        // Value is present but corrupted
                        data_loss_detected = true;
                        break;
                    }
                }
                Ok(None) => {
                    // Key is missing entirely
                    data_loss_detected = true;
                    break;
                }
                Err(_) => {
                    // Storage error due to corrupted B-tree pages
                    data_loss_detected = true;
                    break;
                }
            }
        }

        assert!(
            !data_loss_detected,
            "DATA LOSS: table_a data is corrupted after savepoint restore. \
         restore_savepoint() did not clear freed_pages, causing the old pages \
         (still referenced by the committed tree root) to be stored in DATA_FREED_TABLE \
         and later freed by process_freed_pages(). When those pages were reused by table_b, \
         table_a's B-tree became corrupted."
        );
    }
    #[test]
    fn delete_table_panic_after_modification() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let table_a: TableDefinition<u64, &[u8]> = TableDefinition::new("table_a");

        // Step 1: Insert several pages worth of committed data into table_a.
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_a).unwrap();
            for i in 0..100u64 {
                table.insert(&i, &vec![0u8; 200][..]).unwrap();
            }
        }
        txn.commit().unwrap();

        // Verify the data is present and durable before we attempt the destructive operation.
        {
            let read_txn = db.begin_read().unwrap();
            let table = read_txn.open_table(table_a).unwrap();
            assert_eq!(table.len().unwrap(), 100);
        }

        // Step 2: In a single transaction, create an ephemeral savepoint (which enables allocation
        // tracking via DATA_ALLOCATED_TABLE), modify entries in table_a to force copy-on-write
        // (allocating new uncommitted pages), and then delete the table.
        let txn = db.begin_write().unwrap();
        let _savepoint = txn.ephemeral_savepoint().unwrap();
        {
            let mut table = txn.open_table(table_a).unwrap();
            for i in 0..100u64 {
                table.insert(&i, &vec![0xFFu8; 200][..]).unwrap();
            }
        }
        let deleted = txn.delete_table(table_a).unwrap();
        assert!(deleted);

        let commit_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| txn.commit()));
        assert!(commit_result.is_ok() && commit_result.as_ref().unwrap().is_ok());
    }
    // Regression test for an unbounded page leak when a persistent savepoint is created in
    // a write transaction and then the transaction is aborted.
    #[test]
    fn persistent_savepoint_abort_unbounded_leak() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let table: TableDefinition<u64, u64> = TableDefinition::new("data");

        // Warm up the persistent-savepoint system tables so that later measurements
        // reflect only the effect of the aborted savepoint, not one-time initialization.
        {
            let txn = db.begin_write().unwrap();
            let id = txn.persistent_savepoint().unwrap();
            txn.commit().unwrap();
            let txn = db.begin_write().unwrap();
            txn.delete_persistent_savepoint(id).unwrap();
            txn.commit().unwrap();
        }

        // Populate some data so that subsequent updates have something to copy-on-write.
        {
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(table).unwrap();
                for i in 0..20u64 {
                    t.insert(i, i).unwrap();
                }
            }
            txn.commit().unwrap();
        }

        // Drain any pending freed pages so the baseline is stable.
        for _ in 0..3 {
            db.begin_write().unwrap().commit().unwrap();
        }
        let txn = db.begin_write().unwrap();
        let baseline = txn.stats().unwrap().allocated_pages();
        txn.abort().unwrap();

        // Repeat: create persistent savepoint, abort, do one modifying write, drain.
        // Each iteration permanently leaks pages because the aborted savepoint's
        // TransactionTracker state is never cleaned up.
        const ITERATIONS: u64 = 20;
        for round in 0..ITERATIONS {
            // Create a persistent savepoint and abort the transaction.
            {
                let txn = db.begin_write().unwrap();
                let _id = txn.persistent_savepoint().unwrap();
                txn.abort().unwrap();
            }

            // Perform a modification. Its freed pages cannot be reclaimed because the
            // ghost savepoint from the aborted transaction still pins an old
            // oldest_live_read_transaction value.
            {
                let txn = db.begin_write().unwrap();
                {
                    let mut t = txn.open_table(table).unwrap();
                    t.insert(0, round).unwrap();
                }
                txn.commit().unwrap();
            }

            for _ in 0..3 {
                db.begin_write().unwrap().commit().unwrap();
            }
        }

        let txn = db.begin_write().unwrap();
        let after = txn.stats().unwrap().allocated_pages();
        txn.abort().unwrap();

        assert_eq!(
            baseline,
            after,
            "After {} iterations of persistent_savepoint+abort+modify, page usage grew \
         from {} to {} ({} pages leaked). Because the leak per iteration is \
         independent of N, running N iterations leaks O(N) pages.",
            ITERATIONS,
            baseline,
            after,
            after.saturating_sub(baseline),
        );
    }
    #[test]
    fn check_integrity_with_live_read_transaction() {
        let tmpfile = create_tempfile();
        let mut db = Database::create(tmpfile.path()).unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            for i in 0..10u64 {
                table.insert(&i, &i).unwrap();
            }
        }
        txn.commit().unwrap();

        // Hold a ReadTransaction, which keeps an Arc<TransactionalMemory> alive.
        // Note: ReadTransaction does not borrow the Database, so we can still call
        // `&mut self` methods on `db` while `read_txn` is alive.
        let read_txn = db.begin_read().unwrap();

        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| db.check_integrity()));
        assert!(result.is_ok(), "check_integrity() should not panic");
        assert!(result.unwrap().is_err());

        // After the transaction is dropped, check_integrity() should succeed.
        drop(read_txn);
        assert!(db.check_integrity().unwrap());
    }
    // Regression test: restore_savepoint() must not partially revert in-memory state
    // when it cannot complete.
    #[test]
    fn restore_savepoint_partial_revert_commits_as_data_loss() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let tab: TableDefinition<u64, u64> = TableDefinition::new("t");

        // k1 at the state we will restore to later.
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(tab).unwrap();
            t.insert(1u64, 1u64).unwrap();
        }
        txn.commit().unwrap();

        // Persistent savepoint PS1 captures the {k1} state.
        let txn = db.begin_write().unwrap();
        let ps1 = txn.persistent_savepoint().unwrap();
        txn.commit().unwrap();

        // k2 (durably committed).
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(tab).unwrap();
            t.insert(2u64, 2u64).unwrap();
        }
        txn.commit().unwrap();

        // Persistent savepoint PS2 with id > PS1. Its existence is what makes the
        // failed-restore path trigger.
        let txn = db.begin_write().unwrap();
        let _ps2 = txn.persistent_savepoint().unwrap();
        txn.commit().unwrap();

        // k3 (durably committed).
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(tab).unwrap();
            t.insert(3u64, 3u64).unwrap();
        }
        txn.commit().unwrap();

        // Sanity: all three keys are durable before we start.
        {
            let rt = db.begin_read().unwrap();
            let t = rt.open_table(tab).unwrap();
            assert_eq!(t.get(1u64).unwrap().unwrap().value(), 1);
            assert_eq!(t.get(2u64).unwrap().unwrap().value(), 2);
            assert_eq!(t.get(3u64).unwrap().unwrap().value(), 3);
        }

        let mut txn = db.begin_write().unwrap();
        txn.set_durability(Durability::None).unwrap();
        let sp = txn.get_persistent_savepoint(ps1).unwrap();

        let restore_result = txn.restore_savepoint(&sp);
        assert!(
            restore_result.is_err(),
            "restore_savepoint() should fail because durability=None prevents deleting PS2"
        );

        // A caller that ignores the restore error and commits anyway durably
        // persists the partially-reverted state.
        txn.commit().unwrap();

        // If restore_savepoint() were transactional on failure, k2 and k3 would
        // still be present. With the bug, the in-memory tree root was reverted by
        // the failing restore_savepoint() call and then durably committed, so k2
        // and k3 are gone.
        let rt = db.begin_read().unwrap();
        let t = rt.open_table(tab).unwrap();
        let k1 = t.get(1u64).unwrap().map(|v| v.value());
        let k2 = t.get(2u64).unwrap().map(|v| v.value());
        let k3 = t.get(3u64).unwrap().map(|v| v.value());
        assert_eq!(k1, Some(1));
        assert_eq!(k2, Some(2));
        assert_eq!(k3, Some(3));
    }
    // Regression test for a page leak when a transaction that attempts to
    // restore_savepoint() an older savepoint is aborted instead of committed.
    #[test]
    fn restore_savepoint_abort_unbounded_leak() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let table: TableDefinition<u64, u64> = TableDefinition::new("data");

        // Warm up the persistent-savepoint system tables so the baseline is stable.
        {
            let txn = db.begin_write().unwrap();
            let id = txn.persistent_savepoint().unwrap();
            txn.commit().unwrap();
            let txn = db.begin_write().unwrap();
            txn.delete_persistent_savepoint(id).unwrap();
            txn.commit().unwrap();
        }

        // Populate some data so that later writes have something to copy-on-write.
        {
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(table).unwrap();
                for i in 0..50u64 {
                    t.insert(i, i).unwrap();
                }
            }
            txn.commit().unwrap();
        }

        // Drain pending freed pages so the baseline is stable.
        for _ in 0..3 {
            db.begin_write().unwrap().commit().unwrap();
        }
        let txn = db.begin_write().unwrap();
        let baseline = txn.stats().unwrap().allocated_pages();
        txn.abort().unwrap();

        // Create an older persistent savepoint that will be restored (then aborted).
        let older = {
            let txn = db.begin_write().unwrap();
            let id = txn.persistent_savepoint().unwrap();
            txn.commit().unwrap();
            id
        };

        // One modifying write between the two savepoints, so the newer savepoint
        // references a different tree root than the older one.
        {
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(table).unwrap();
                t.insert(0, u64::MAX).unwrap();
            }
            txn.commit().unwrap();
        }

        // The newer persistent savepoint: restore_savepoint(older) tries to
        // invalidate this one, and the abort leaves it as a ghost.
        let newer = {
            let txn = db.begin_write().unwrap();
            let id = txn.persistent_savepoint().unwrap();
            txn.commit().unwrap();
            id
        };

        {
            let mut txn = db.begin_write().unwrap();
            let sp = txn.get_persistent_savepoint(older).unwrap();
            txn.restore_savepoint(&sp).unwrap();
            drop(sp);
            txn.abort().unwrap();
        }

        {
            let txn = db.begin_write().unwrap();
            txn.delete_persistent_savepoint(older).unwrap();
            txn.commit().unwrap();
        }

        const ITERATIONS: u64 = 100;
        for round in 0..ITERATIONS {
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(table).unwrap();
                t.insert(0, round).unwrap();
            }
            txn.commit().unwrap();
        }

        drop(db);
        let db = Database::create(tmpfile.path()).unwrap();

        {
            let mut txn = db.begin_write().unwrap();
            let sp = txn.get_persistent_savepoint(newer).unwrap();
            txn.restore_savepoint(&sp).unwrap();
            drop(sp);
            txn.commit().unwrap();
        }
        {
            let txn = db.begin_write().unwrap();
            txn.delete_persistent_savepoint(newer).unwrap();
            txn.commit().unwrap();
        }

        // Drain pending freed pages so the final measurement is stable.
        for _ in 0..3 {
            db.begin_write().unwrap().commit().unwrap();
        }
        let txn = db.begin_write().unwrap();
        let after = txn.stats().unwrap().allocated_pages();
        txn.abort().unwrap();

        assert_eq!(
            baseline,
            after,
            "After {} iterations of insert+commit between an aborted \
         restore_savepoint and the next restore_savepoint, page usage grew \
         from {} to {} ({} pages leaked). The leak per iteration is independent \
         of N, so running N iterations leaks O(N) pages.",
            ITERATIONS,
            baseline,
            after,
            after.saturating_sub(baseline),
        );
    }
    #[test]
    fn restore_savepoint_abort_after_ephemeral_drop() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let table: TableDefinition<u64, u64> = TableDefinition::new("data");

        {
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(table).unwrap();
                for i in 0..20u64 {
                    t.insert(i, i).unwrap();
                }
            }
            txn.commit().unwrap();
        }

        let older = {
            let txn = db.begin_write().unwrap();
            let sp = txn.ephemeral_savepoint().unwrap();
            txn.commit().unwrap();
            sp
        };

        let newer = {
            let txn = db.begin_write().unwrap();
            let sp = txn.ephemeral_savepoint().unwrap();
            txn.commit().unwrap();
            sp
        };

        {
            let mut txn = db.begin_write().unwrap();
            txn.restore_savepoint(&older).unwrap();
            drop(newer);
            txn.abort().unwrap();
        }

        {
            let mut txn = db.begin_write().unwrap();
            txn.restore_savepoint(&older).unwrap();
            txn.commit().unwrap();
        }
        drop(older);
        for _ in 0..3 {
            db.begin_write().unwrap().commit().unwrap();
        }

        assert!(
            db.begin_read()
                .unwrap()
                .open_table(table)
                .unwrap()
                .get(&0u64)
                .unwrap()
                .is_some()
        );
    }
    #[test]
    fn extract_if_next_then_next_back_panic() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let table_def: TableDefinition<u64, u64> = TableDefinition::new("t");

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            table.insert(&1u64, &10u64).unwrap();
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            let mut iter = table.extract_if(|_, _| true).unwrap();

            let first = iter.next();
            assert!(first.is_some());
            let first = first.unwrap();
            assert!(first.is_ok());

            assert!(iter.next().is_none());

            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| iter.next_back()));
            assert!(result.is_ok());
        }
        txn.abort().unwrap();
    }
    #[test]
    fn multimap_value_next_back_does_not_update_len() {
        const TABLE: MultimapTableDefinition<u32, u32> = MultimapTableDefinition::new("m");

        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_multimap_table(TABLE).unwrap();
            for i in 0..5u32 {
                table.insert(&1u32, &i).unwrap();
            }
        }
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        let table = txn.open_multimap_table(TABLE).unwrap();
        let mut iter = table.get(&1u32).unwrap();
        assert_eq!(iter.len(), 5);
        assert!(!iter.is_empty());

        let _ = iter.next_back().unwrap().unwrap();
        assert_eq!(iter.len(), 4);

        for expected_remaining in (0..4).rev() {
            iter.next_back().unwrap().unwrap();
            assert_eq!(iter.len(), expected_remaining as u64);
        }
        assert!(iter.is_empty());
        assert!(iter.next_back().is_none());
    }
    // Regression test for https://github.com/cberner/redb/issues/1165: a packed
    // database used to grow rather than shrink after compact().
    #[test]
    fn compact_does_not_grow_file() {
        let tmpfile = create_tempfile();
        let def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");

        {
            let db = Database::create(tmpfile.path()).unwrap();
            let value = vec![0u8; 3500];
            for batch in 0..200 {
                let txn = db.begin_write().unwrap();
                {
                    let mut t = txn.open_table(def).unwrap();
                    for i in 0..25u64 {
                        let k = batch * 1000 + i;
                        t.insert(&k, value.as_slice()).unwrap();
                    }
                }
                txn.commit().unwrap();
            }
        }

        let before = tmpfile.as_file().metadata().unwrap().len();

        {
            let mut db = Database::open(tmpfile.path()).unwrap();
            db.compact().unwrap();
        }

        let after = tmpfile.as_file().metadata().unwrap().len();
        assert!(
            after <= before,
            "compact() grew the file from {before} -> {after} bytes"
        );
    }
    // check_integrity() on a live handle to a healthy database must return true, including after
    // commits that freed data pages. Durable commits process pending freed pages in a post-commit
    // epilogue that updates only the live (non-durable) state, so the live allocator must be
    // validated against the live roots rather than the reloaded durable state.
    #[test]
    fn check_integrity_clean_after_delete() {
        let tmpfile = create_tempfile();

        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");

        let mut db = Database::create(tmpfile.path()).unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(table_def).unwrap();
            for i in 0..1000u64 {
                table.insert(&i, [1u8; 20].as_slice()).unwrap();
            }
        }
        write_txn.commit().unwrap();

        // Remove a key from the committed multi-level tree, so that the commit frees data pages
        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(table_def).unwrap();
            assert!(table.remove(&0u64).unwrap().is_some());
        }
        write_txn.commit().unwrap();

        // The database is healthy, so check_integrity() must report it as clean. (Reopening the
        // file and checking returns true, which proves the persisted state is consistent; the live
        // handle must agree.)
        assert!(db.check_integrity().unwrap());
        // And it must remain clean when checked repeatedly
        assert!(db.check_integrity().unwrap());
    }
    // StorageBackend::close() is documented to be called exactly once when the Database is
    // dropped. Verify that this holds even when an I/O error occurs during shutdown.
    #[test]
    fn close_called_exactly_once_on_shutdown_io_error() {
        use shodh_redb::backends::InMemoryBackend;
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::atomic::{AtomicI64, AtomicU64};

        #[derive(Debug)]
        struct FaultBackend {
            inner: InMemoryBackend,
            // Counts every write/sync/set_len op
            ops: Arc<AtomicU64>,
            // The op that decrements this to zero fails. i64::MAX means never fail.
            countdown: Arc<AtomicI64>,
            close_calls: Arc<AtomicU64>,
        }

        impl FaultBackend {
            fn new() -> (Self, Arc<AtomicU64>, Arc<AtomicI64>, Arc<AtomicU64>) {
                let ops = Arc::new(AtomicU64::new(0));
                let countdown = Arc::new(AtomicI64::new(i64::MAX));
                let close_calls = Arc::new(AtomicU64::new(0));
                (
                    Self {
                        inner: InMemoryBackend::new(),
                        ops: ops.clone(),
                        countdown: countdown.clone(),
                        close_calls: close_calls.clone(),
                    },
                    ops,
                    countdown,
                    close_calls,
                )
            }

            fn should_fail(&self) -> bool {
                self.ops.fetch_add(1, Ordering::SeqCst);
                self.countdown.fetch_sub(1, Ordering::SeqCst) == 1
            }
        }

        impl StorageBackend for FaultBackend {
            fn len(&self) -> Result<u64, BackendError> {
                self.inner.len()
            }

            fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
                self.inner.read(offset, out)
            }

            fn set_len(&self, len: u64) -> Result<(), BackendError> {
                if self.should_fail() {
                    return Err(std::io::Error::other("injected fault").into());
                }
                self.inner.set_len(len)
            }

            fn sync_data(&self) -> Result<(), BackendError> {
                if self.should_fail() {
                    return Err(std::io::Error::other("injected fault").into());
                }
                self.inner.sync_data()
            }

            fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
                if self.should_fail() {
                    return Err(std::io::Error::other("injected fault").into());
                }
                self.inner.write(offset, data)
            }

            fn close(&self) -> Result<(), BackendError> {
                self.close_calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        fn workload(db: &Database) {
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(U64_TABLE).unwrap();
                table.insert(&0, &0).unwrap();
            }
            txn.commit().unwrap();
        }

        // Probe how many write/sync/set_len ops a clean shutdown performs, and verify that a clean
        // drop calls close() exactly once
        let (backend, ops, _countdown, close_calls) = FaultBackend::new();
        let db = Database::builder().create_with_backend(backend).unwrap();
        workload(&db);
        ops.store(0, Ordering::SeqCst);
        drop(db);
        let shutdown_ops = ops.load(Ordering::SeqCst);
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
        assert!(shutdown_ops > 0);

        // Fail each shutdown op in turn; close() must still be called exactly once
        for fail_at in 0..shutdown_ops {
            let (backend, ops, countdown, close_calls) = FaultBackend::new();
            let db = Database::builder().create_with_backend(backend).unwrap();
            workload(&db);
            ops.store(0, Ordering::SeqCst);
            countdown.store(i64::try_from(fail_at).unwrap() + 1, Ordering::SeqCst);
            catch_unwind(AssertUnwindSafe(|| drop(db))).unwrap_or_else(|_| {
                panic!("shutdown fail_at={fail_at}: panic during Database::drop")
            });
            assert_eq!(
                close_calls.load(Ordering::SeqCst),
                1,
                "shutdown fail_at={fail_at}: close() call count"
            );
        }
    }
    // A persistent savepoint must be reported as PersistentSavepointExists, even though it also
    // holds a read reference internally
    #[test]
    fn compact_returns_persistent_savepoint_error() {
        let tmpfile = create_tempfile();
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            table.insert(1, 1).unwrap();
        }
        txn.commit().unwrap();

        // No read transactions exist. Only a persistent savepoint.
        let txn = db.begin_write().unwrap();
        let _id = txn.persistent_savepoint().unwrap();
        txn.commit().unwrap();

        let err = db.compact().unwrap_err();
        assert!(
            matches!(err, CompactionError::PersistentSavepointExists),
            "expected PersistentSavepointExists, got {err:?}"
        );
    }
    // An ephemeral savepoint must be reported as EphemeralSavepointExists, even though it also
    // holds a read reference internally
    #[test]
    fn compact_returns_ephemeral_savepoint_error() {
        let tmpfile = create_tempfile();
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            table.insert(1, 1).unwrap();
        }
        txn.commit().unwrap();

        // No read transactions exist. Only an ephemeral savepoint.
        let txn = db.begin_write().unwrap();
        let savepoint = txn.ephemeral_savepoint().unwrap();
        txn.commit().unwrap();

        let err = db.compact().unwrap_err();
        assert!(
            matches!(err, CompactionError::EphemeralSavepointExists),
            "expected EphemeralSavepointExists, got {err:?}"
        );
        drop(savepoint);
    }
    // A persistent savepoint that exists only on disk (created by a previous Database instance)
    // must still be reported as PersistentSavepointExists after reopening
    #[test]
    fn compact_returns_persistent_savepoint_error_after_reopen() {
        let tmpfile = create_tempfile();
        {
            let db = Database::create(tmpfile.path()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(U64_TABLE).unwrap();
                table.insert(1, 1).unwrap();
            }
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            let _id = txn.persistent_savepoint().unwrap();
            txn.commit().unwrap();
        }

        let mut db = Database::open(tmpfile.path()).unwrap();
        let err = db.compact().unwrap_err();
        assert!(
            matches!(err, CompactionError::PersistentSavepointExists),
            "expected PersistentSavepointExists, got {err:?}"
        );
    }
    // A genuine read transaction (with no savepoints) must still be reported as
    // TransactionInProgress
    #[test]
    fn compact_returns_transaction_in_progress_error() {
        let tmpfile = create_tempfile();
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            table.insert(1, 1).unwrap();
        }
        txn.commit().unwrap();

        let read_txn = db.begin_read().unwrap();
        let err = db.compact().unwrap_err();
        assert!(
            matches!(err, CompactionError::TransactionInProgress),
            "expected TransactionInProgress, got {err:?}"
        );
        drop(read_txn);

        // Once the read transaction is dropped, compaction is allowed
        db.compact().unwrap();
    }
    // compact() must not block when the caller still holds the write transaction that created a
    // savepoint: it must report the savepoint immediately instead of waiting (forever) in
    // begin_write()
    #[test]
    fn compact_does_not_block_on_held_write_transaction_with_savepoint() {
        let tmpfile = create_tempfile();
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            table.insert(1, 1).unwrap();
        }
        txn.commit().unwrap();

        // Hold the write transaction (and its savepoint) while calling compact() from
        // another thread, with a timeout so a regression fails instead of hanging
        let txn = db.begin_write().unwrap();
        let savepoint = txn.ephemeral_savepoint().unwrap();

        let (sender, receiver) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let result = db.compact();
            sender.send(()).unwrap();
            (db, result)
        });
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("compact() deadlocked on the caller's own write transaction");
        let (mut db, result) = handle.join().unwrap();
        let err = result.unwrap_err();
        assert!(
            matches!(err, CompactionError::EphemeralSavepointExists),
            "expected EphemeralSavepointExists, got {err:?}"
        );

        drop(savepoint);
        txn.abort().unwrap();
        db.compact().unwrap();
    }
    // A persistent savepoint created by a still-uncommitted transaction must already block
    // compaction, and must stop doing so if that transaction is aborted
    #[test]
    fn compact_returns_persistent_savepoint_error_before_commit() {
        let tmpfile = create_tempfile();
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            table.insert(1, 1).unwrap();
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        let _id = txn.persistent_savepoint().unwrap();

        let (sender, receiver) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let result = db.compact();
            sender.send(()).unwrap();
            (db, result)
        });
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("compact() deadlocked on the caller's own write transaction");
        let (mut db, result) = handle.join().unwrap();
        let err = result.unwrap_err();
        assert!(
            matches!(err, CompactionError::PersistentSavepointExists),
            "expected PersistentSavepointExists, got {err:?}"
        );

        // Aborting rolls back the persistent savepoint, so compaction is allowed again
        txn.abort().unwrap();
        db.compact().unwrap();
    }
    // Invariant: DATA_ALLOCATED_TABLE entries must only reference allocated pages, and must be
    // purged once no savepoint needs them. Deleting a persistent savepoint must not leave entries
    // behind that name pages freed by the same commit's epilogue.
    #[test]
    fn check_integrity_after_persistent_savepoint_delete() {
        let tmpfile = create_tempfile();
        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            for k in 0..1000u64 {
                table
                    .insert(&k, savepoint_integrity_value(k, 60).as_slice())
                    .unwrap();
            }
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        let savepoint_id = txn.persistent_savepoint().unwrap();
        txn.commit().unwrap();

        // While the savepoint exists, new allocations are recorded in the allocated-pages table
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            for k in 2000..2500u64 {
                table
                    .insert(&k, savepoint_integrity_value(k, 60).as_slice())
                    .unwrap();
            }
        }
        txn.commit().unwrap();
        // ... and freeing them queues them in the freed table, but they stay allocated as long as
        // the savepoint pins them
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            for k in 2000..2500u64 {
                table.remove(&k).unwrap();
            }
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        txn.delete_persistent_savepoint(savepoint_id).unwrap();
        txn.commit().unwrap();

        assert!(
            db.check_integrity().unwrap(),
            "false corruption report after deleting a persistent savepoint"
        );
    }
    // Invariant: restoring and later deleting a persistent savepoint must leave the allocated-pages
    // bookkeeping referencing only allocated pages
    #[test]
    fn check_integrity_with_persistent_savepoint_then_restore() {
        let tmpfile = create_tempfile();
        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            for k in 0..1000u64 {
                table
                    .insert(&k, savepoint_integrity_value(k, 60).as_slice())
                    .unwrap();
            }
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        let savepoint_id = txn.persistent_savepoint().unwrap();
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            for k in 0..900u64 {
                table.remove(&k).unwrap();
            }
        }
        txn.commit().unwrap();

        assert!(
            db.check_integrity().unwrap(),
            "false corruption report while a persistent savepoint exists"
        );

        let mut txn = db.begin_write().unwrap();
        let savepoint = txn.get_persistent_savepoint(savepoint_id).unwrap();
        txn.restore_savepoint(&savepoint).unwrap();
        drop(savepoint);
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let table = read.open_table(table_def).unwrap();
        assert_eq!(table.len().unwrap(), 1000);
        drop(table);
        drop(read);

        let txn = db.begin_write().unwrap();
        txn.delete_persistent_savepoint(savepoint_id).unwrap();
        txn.commit().unwrap();
        assert!(db.check_integrity().unwrap());
    }
    // Invariant: restore_savepoint() queues pages from the allocated-pages table to be freed; once
    // the savepoint is deleted and those pages are actually freed, no entry may still name them
    #[test]
    fn check_integrity_after_persistent_savepoint_restore_and_delete() {
        let tmpfile = create_tempfile();
        let table_def: TableDefinition<u64, &[u8]> = TableDefinition::new("x");
        let mut db = Database::create(tmpfile.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            for i in 0..100u64 {
                table
                    .insert(&i, savepoint_integrity_value(i, 100).as_slice())
                    .unwrap();
            }
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        let id = txn.persistent_savepoint().unwrap();
        txn.commit().unwrap();

        // Allocate data pages after the savepoint; these get recorded in the allocated-pages table
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(table_def).unwrap();
            for i in 0..50u64 {
                table.remove(&i).unwrap();
            }
            for i in 100..200u64 {
                table
                    .insert(&i, savepoint_integrity_value(i, 100).as_slice())
                    .unwrap();
            }
        }
        txn.commit().unwrap();

        // Restore the savepoint and then delete it
        let mut txn = db.begin_write().unwrap();
        let savepoint = txn.get_persistent_savepoint(id).unwrap();
        txn.restore_savepoint(&savepoint).unwrap();
        drop(savepoint);
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        assert!(txn.delete_persistent_savepoint(id).unwrap());
        txn.commit().unwrap();

        // Must not panic
        assert!(db.check_integrity().unwrap());

        let txn = db.begin_read().unwrap();
        let table = txn.open_table(table_def).unwrap();
        assert_eq!(table.len().unwrap(), 100);
        for i in 0..100u64 {
            assert_eq!(
                table.get(&i).unwrap().unwrap().value(),
                savepoint_integrity_value(i, 100).as_slice()
            );
        }
    }
    // Reading past the end of the file must return an error rather than hang. On
    // Windows seek_read returns Ok(0) at EOF, which previously caused the read
    // loop to spin forever when opening a truncated or corrupt file.
    #[test]
    fn read_past_eof_errors() {
        let mut tmpfile = create_tempfile();
        tmpfile.write_all(&[1u8; 8]).unwrap();
        tmpfile.flush().unwrap();
        let backend = FileBackend::new(tmpfile.into_file()).unwrap();

        // Entirely past EOF.
        let mut buf = [0u8; 16];
        assert_eq!(
            backend.read(64, &mut buf).unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );

        // Starts within the file but extends past EOF (a truncated header).
        assert_eq!(
            backend.read(0, &mut buf).unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );
    }
    // stats() used to walk the root staged when an open table was last closed. Pages reachable
    // from that root may have been freed by modifications through the reopened handle and
    // reallocated to other tables, so the walk read unrelated pages: an assertion failure with
    // debug_assertions on, garbage statistics otherwise.
    #[test]
    fn stats_with_open_table() {
        const BIG_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("big");
        const BIG_ELEMENTS: u64 = 2000;
        const BIG_VALUE_LEN: usize = 16000;

        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            for i in 0..5000 {
                table.insert(i, i).unwrap();
            }
        }
        // Reopen the table and free the pages of the root staged by the close above, keeping
        // the handle open so that root stays staged
        let mut table = {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            for i in 0..5000 {
                table.remove(i).unwrap();
            }
            table
        };
        // Reallocate the freed pages with unrelated contents
        {
            let mut big = txn.open_table(BIG_TABLE).unwrap();
            let value = vec![0xEE; BIG_VALUE_LEN];
            for i in 0..BIG_ELEMENTS {
                big.insert(i, value.as_slice()).unwrap();
            }
        }

        let big_stored = BIG_ELEMENTS * (u64::fixed_width().unwrap() as u64 + BIG_VALUE_LEN as u64);
        // The open table is reported as of the start of the transaction, when it did not exist
        let stats = txn.stats().unwrap();
        assert_eq!(stats.stored_bytes(), big_stored);

        // Once the table is closed, its staged contents are reported
        table.insert(0, 0).unwrap();
        drop(table);
        let stats = txn.stats().unwrap();
        assert_eq!(
            stats.stored_bytes(),
            big_stored + 2 * u64::fixed_width().unwrap() as u64
        );

        txn.abort().unwrap();
    }
    // A panic while part of the write buffer is locked may lose buffered pages. It surfaces as that
    // panic, and fails the storage so that nothing is committed afterwards
    #[cfg(panic = "unwind")]
    #[test]
    fn panic_in_write_buffer_fails_storage() {
        let storage = SharedInMemoryBackend::default();
        let panic_writes = Arc::new(AtomicBool::new(false));
        let backend = PanickingBackend {
            inner: storage.clone(),
            panic_writes: panic_writes.clone(),
        };
        // Zero cache, so that dirty pages are written to the backend as they are buffered
        let db = Builder::new()
            .set_cache_size(0)
            .create_with_backend(backend)
            .unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            table.insert(&0, &0).unwrap();
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        panic_writes.store(true, Ordering::SeqCst);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            for i in 1..10_000u64 {
                table.insert(&i, &i).unwrap();
            }
        }))
        .err()
        .unwrap();
        assert_eq!(*panic.downcast_ref::<&str>().unwrap(), "backend panic");
        panic_writes.store(false, Ordering::SeqCst);
        drop(txn);

        assert!(matches!(
            db.begin_write().err().unwrap(),
            TransactionError::Storage(StorageError::PreviousIo)
        ));
        drop(db);

        let db = Database::builder().create_with_backend(storage).unwrap();
        let table = db.begin_read().unwrap().open_table(U64_TABLE).unwrap();
        assert_eq!(table.len().unwrap(), 1);
        assert_eq!(table.get(&0).unwrap().unwrap().value(), 0);
    }
    // As above, for a panic that also poisons the transaction's tables lock. Dropping the
    // transaction during the unwind must not panic on that lock, which would abort the process
    #[cfg(panic = "unwind")]
    #[test]
    fn panic_in_open_table_fails_storage() {
        let storage = SharedInMemoryBackend::default();
        let panic_writes = Arc::new(AtomicBool::new(false));
        let backend = PanickingBackend {
            inner: storage.clone(),
            panic_writes: panic_writes.clone(),
        };
        let db = Builder::new()
            .set_cache_size(0)
            .create_with_backend(backend)
            .unwrap();

        let txn = db.begin_write().unwrap();
        panic_writes.store(true, Ordering::SeqCst);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            for i in 0..10_000 {
                let name = format!("table{i}");
                let definition: TableDefinition<u64, u64> = TableDefinition::new(&name);
                txn.open_table(definition).unwrap();
            }
        }))
        .err()
        .unwrap();
        assert_eq!(*panic.downcast_ref::<&str>().unwrap(), "backend panic");
        panic_writes.store(false, Ordering::SeqCst);

        assert!(matches!(
            db.begin_write().err().unwrap(),
            TransactionError::Storage(StorageError::PreviousIo)
        ));
    }
}
mod basic_tests {
    use rand::random;
    use shodh_redb::CommitError;
    use shodh_redb::DatabaseError;
    use shodh_redb::backends::{FileBackend, InMemoryBackend};
    use shodh_redb::{
        BackendError, Database, Key, MultimapTableDefinition, MultimapTableHandle,
        ReadOnlyDatabase, ReadableDatabase, ReadableTable, ReadableTableMetadata, StorageBackend,
        StorageError, TableDefinition, TableError, TableHandle, TransactionError, TypeName, Value,
        WriteTransaction,
    };
    use std::cmp::Ordering;
    use std::num::{NonZeroI32, NonZeroU32, NonZeroU64};
    use std::ops::Bound;
    use std::sync;
    const SLICE_TABLE: TableDefinition<&[u8], &[u8]> = TableDefinition::new("slice");
    const STR_TABLE: TableDefinition<&str, &str> = TableDefinition::new("x");
    const U64_TABLE: TableDefinition<u64, u64> = TableDefinition::new("u64");
    const DEEP_TABLE: TableDefinition<u64, u64> = TableDefinition::new("deep");
    const DEEP_ENTRIES: u64 = 10_000;
    fn create_tempfile() -> tempfile::NamedTempFile {
        if cfg!(target_os = "wasi") {
            tempfile::NamedTempFile::new_in("/tmp").unwrap()
        } else {
            tempfile::NamedTempFile::new().unwrap()
        }
    }

    #[cfg(not(target_os = "wasi"))]
    #[test]
    fn retain_predicate_panic_poisons_transaction() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        let definition: TableDefinition<u64, u64> = TableDefinition::new("x");

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(definition).unwrap();
            for i in 0u64..4 {
                table.insert(i, i).unwrap();
            }
        }
        write_txn.commit().unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(definition).unwrap();
            table.insert(4, 4).unwrap();

            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                table
                    .retain(|key, _| {
                        assert_ne!(key, 2, "retain predicate panic");
                        key != 0
                    })
                    .unwrap();
            }));
            assert!(result.is_err());
        }

        assert!(matches!(
            write_txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));

        let read_txn = db.begin_read().unwrap();
        let table = read_txn.open_table(definition).unwrap();
        assert_eq!(table.len().unwrap(), 4);
        for i in 0u64..4 {
            assert_eq!(table.get(i).unwrap().unwrap().value(), i);
        }
        assert!(table.get(4).unwrap().is_none());
    }
    #[cfg(not(target_os = "wasi"))]
    #[test]
    fn extract_if_predicate_panic_poisons_transaction() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            for i in 0..10 {
                table.insert(&i, &i).unwrap();
            }

            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut extracted = table
                    .extract_if(|key, _| {
                        assert_ne!(key, 2);
                        key == 0
                    })
                    .unwrap();
                assert_eq!(extracted.next().unwrap().unwrap().0.value(), 0);
                let _ = extracted.next();
            }));
            assert!(result.is_err());
        }
        assert!(matches!(
            write_txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));
    }
    #[cfg(not(target_os = "wasi"))]
    #[test]
    fn extract_if_caller_panic_does_not_poison_transaction() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            for i in 0..10 {
                table.insert(&i, &i).unwrap();
            }

            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut extracted = table.extract_if(|key, _| key == 0).unwrap();
                assert_eq!(extracted.next().unwrap().unwrap().0.value(), 0);
                panic!("caller panic");
            }));
            assert!(result.is_err());
        }
        write_txn.commit().unwrap();
    }
    // Strictly alternating next()/next_back() over a multi-leaf tree with dense
    // removals repeatedly re-parks and resolves each end's pending removal batch.
    // Resolving a batch must not modify a leaf in place while the other end's
    // snapshot still references the same leaf buffer.
    #[test]
    fn extract_if_alternating_directions_dense_removals() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let n = 300u64;

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            for i in 0..n {
                table.insert(&i, &i).unwrap();
            }
        }
        write_txn.commit().unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            let mut got: Vec<u64> = vec![];
            {
                // Remove everything except key 0, alternating directions.
                let mut extracted = table.extract_if(|k, _| k != 0).unwrap();
                let mut front = true;
                loop {
                    let entry = if front {
                        extracted.next()
                    } else {
                        extracted.next_back()
                    };
                    front = !front;
                    match entry {
                        Some(item) => got.push(item.unwrap().0.value()),
                        None => break,
                    }
                }
            }
            got.sort_unstable();
            assert_eq!(got, (1..n).collect::<Vec<_>>());
            assert_eq!(table.len().unwrap(), 1);
            assert_eq!(table.get(&0).unwrap().unwrap().value(), 0);
        }
        write_txn.commit().unwrap();
    }
    // Dropping the iterator partway through a mixed-direction scan applies both
    // ends' pending removal batches from close().
    #[test]
    fn extract_if_alternating_directions_partial_consumption() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let n = 300u64;

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            for i in 0..n {
                table.insert(&i, &i).unwrap();
            }
        }
        write_txn.commit().unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            {
                let mut extracted = table.extract_if(|k, _| k != 0).unwrap();
                let mut front = true;
                // Consume most of the range, then drop the iterator.
                for _ in 0..280 {
                    let entry = if front {
                        extracted.next()
                    } else {
                        extracted.next_back()
                    };
                    front = !front;
                    if let Some(item) = entry {
                        item.unwrap();
                    } else {
                        break;
                    }
                }
            }
            assert_eq!(table.len().unwrap(), n - 280);
        }
        write_txn.commit().unwrap();
    }
    // Even an occasional direction switch during an otherwise forward scan must
    // hand the pending batch safely between the two ends.
    #[test]
    fn extract_if_mostly_forward_occasional_next_back() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let n = 1000u64;

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            for i in 0..n {
                table.insert(&i, &i).unwrap();
            }
        }
        write_txn.commit().unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            let mut got: Vec<u64> = vec![];
            {
                let mut extracted = table.extract_if(|k, _| k != 0).unwrap();
                let mut i = 0u64;
                loop {
                    let entry = if i % 50 == 0 {
                        extracted.next_back()
                    } else {
                        extracted.next()
                    };
                    i += 1;
                    match entry {
                        Some(item) => got.push(item.unwrap().0.value()),
                        None => break,
                    }
                }
            }
            got.sort_unstable();
            assert_eq!(got, (1..n).collect::<Vec<_>>());
        }
        write_txn.commit().unwrap();
    }
    // Guards yielded during a mixed-direction scan stay valid after the iterator
    // is dropped, even though they reference leaf buffers that batch resolution
    // later restructures.
    #[test]
    fn extract_if_alternating_directions_held_guards() {
        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();
        let n = 300u64;

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            for i in 0..n {
                table.insert(&i, &(i + 1000)).unwrap();
            }
        }
        write_txn.commit().unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_table(U64_TABLE).unwrap();
            let mut held = vec![];
            {
                let mut extracted = table.extract_if(|k, _| k != 0).unwrap();
                let mut front = true;
                loop {
                    let entry = if front {
                        extracted.next()
                    } else {
                        extracted.next_back()
                    };
                    front = !front;
                    match entry {
                        Some(item) => held.push(item.unwrap()),
                        None => break,
                    }
                }
            }
            held.sort_by_key(|(key, _)| key.value());
            assert_eq!(held.len() as u64, n - 1);
            for (i, (key, value)) in held.iter().enumerate() {
                let expected = i as u64 + 1;
                assert_eq!(key.value(), expected);
                assert_eq!(value.value(), expected + 1000);
            }
            drop(held);

            assert_eq!(table.len().unwrap(), 1);
            assert_eq!(table.get(&0).unwrap().unwrap().value(), 1000);
        }
        write_txn.commit().unwrap();
    }
    // A key or value that is not its type's fixed width is an error before anything is written, rather than
    // being written over its neighbors
    #[cfg(not(target_os = "wasi"))]
    #[test]
    fn wrong_fixed_width_is_rejected_before_writing() {
        use shodh_redb::{MutInPlaceValue, ReadableMultimapTable};

        // Claims a fixed width of 8, but encodes as the given bytes, whatever their length
        #[derive(Debug)]
        struct WrongWidth;

        impl Value for WrongWidth {
            type SelfType<'a> = &'a [u8];
            type AsBytes<'a> = &'a [u8];

            fn fixed_width() -> Option<usize> {
                Some(8)
            }

            fn from_bytes<'a>(data: &'a [u8]) -> &'a [u8]
            where
                Self: 'a,
            {
                data
            }

            fn as_bytes<'a, 'b: 'a>(value: &'a &'b [u8]) -> &'a [u8]
            where
                Self: 'b,
            {
                value
            }

            fn type_name() -> TypeName {
                TypeName::new("WrongWidth")
            }
        }

        impl Key for WrongWidth {
            fn compare(data1: &[u8], data2: &[u8]) -> Ordering {
                data1.cmp(data2)
            }
        }

        impl MutInPlaceValue for WrongWidth {
            type BaseRefType = [u8];

            fn initialize(_data: &mut [u8]) {}

            fn from_bytes_mut(data: &mut [u8]) -> &mut [u8] {
                data
            }
        }

        fn wrong_width_entries(
            values: &impl ReadableTable<u64, WrongWidth>,
            keys: &impl ReadableTable<WrongWidth, u64>,
            multimap: &impl ReadableMultimapTable<WrongWidth, WrongWidth>,
        ) -> Vec<(Vec<u8>, Vec<u8>)> {
            let mut entries = vec![];
            for entry in values.iter().unwrap() {
                let (key, value) = entry.unwrap();
                entries.push((key.value().to_le_bytes().to_vec(), value.value().to_vec()));
            }
            for entry in keys.iter().unwrap() {
                let (key, value) = entry.unwrap();
                entries.push((key.value().to_vec(), value.value().to_le_bytes().to_vec()));
            }
            for entry in multimap.iter().unwrap() {
                let (key, values) = entry.unwrap();
                for value in values {
                    entries.push((key.value().to_vec(), value.unwrap().value().to_vec()));
                }
            }
            entries
        }

        const VALUES: TableDefinition<u64, WrongWidth> = TableDefinition::new("values");
        const KEYS: TableDefinition<WrongWidth, u64> = TableDefinition::new("keys");
        const MULTIMAP: MultimapTableDefinition<WrongWidth, WrongWidth> =
            MultimapTableDefinition::new("multimap");
        type Write = fn(&WriteTransaction) -> bool;
        const LONG: &[u8] = &[9; 12];
        const SHORT: &[u8] = &[9; 4];
        let writes: [Write; 7] = [
            |txn| txn.open_table(VALUES).unwrap().insert(2, LONG).is_err(),
            |txn| txn.open_table(VALUES).unwrap().insert(4, SHORT).is_err(),
            |txn| {
                let mut table = txn.open_table(VALUES).unwrap();
                table.insert_reserve(2, 12).is_err()
            },
            |txn| {
                let mut table = txn.open_table(VALUES).unwrap();
                let mut value = table.get_mut(2).unwrap().unwrap();
                value.insert(LONG).is_err()
            },
            |txn| txn.open_table(KEYS).unwrap().insert(LONG, 2).is_err(),
            |txn| {
                let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
                table.insert(LONG, [2u8; 8].as_slice()).is_err()
            },
            |txn| {
                let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
                table.insert([2u8; 8].as_slice(), LONG).is_err()
            },
        ];

        for write in writes {
            // In a transaction of its own, and in the one that wrote the neighbors, whose leaf is
            // modified in place
            for own_transaction in [true, false] {
                let mut db = Database::builder()
                    .create_with_backend(InMemoryBackend::new())
                    .unwrap();
                let mut txn = db.begin_write().unwrap();
                {
                    let mut values = txn.open_table(VALUES).unwrap();
                    let mut keys = txn.open_table(KEYS).unwrap();
                    let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
                    for k in 1..=3u8 {
                        let bytes = [k; 8];
                        values.insert(u64::from(k), bytes.as_slice()).unwrap();
                        keys.insert(bytes.as_slice(), u64::from(k)).unwrap();
                        multimap.insert(bytes.as_slice(), bytes.as_slice()).unwrap();
                    }
                }
                if own_transaction {
                    txn.commit().unwrap();
                    txn = db.begin_write().unwrap();
                }
                let before = wrong_width_entries(
                    &txn.open_table(VALUES).unwrap(),
                    &txn.open_table(KEYS).unwrap(),
                    &txn.open_multimap_table(MULTIMAP).unwrap(),
                );
                assert_eq!(before.len(), 9);
                assert!(write(&txn));
                txn.commit().unwrap();

                let read_txn = db.begin_read().unwrap();
                let after = wrong_width_entries(
                    &read_txn.open_table(VALUES).unwrap(),
                    &read_txn.open_table(KEYS).unwrap(),
                    &read_txn.open_multimap_table(MULTIMAP).unwrap(),
                );
                assert_eq!(after, before);
                drop(read_txn);
                assert!(db.check_integrity().unwrap());
            }
        }
    }
}
mod multimap_tests {
    use shodh_redb::{
        Database, MultimapTableDefinition, ReadableDatabase, ReadableMultimapTable,
        ReadableTableMetadata, TableError, TransactionError,
    };
    const STR_TABLE: MultimapTableDefinition<&str, &str> =
        MultimapTableDefinition::new("str_to_str");
    const SLICE_U64_TABLE: MultimapTableDefinition<&[u8], u64> =
        MultimapTableDefinition::new("slice_to_u64");
    const U64_TABLE: MultimapTableDefinition<u64, u64> = MultimapTableDefinition::new("u64");
    const U64_SLICE_TABLE: MultimapTableDefinition<u64, &[u8]> =
        MultimapTableDefinition::new("u64_to_slice");
    fn create_tempfile() -> tempfile::NamedTempFile {
        if cfg!(target_os = "wasi") {
            tempfile::NamedTempFile::new_in("/tmp").unwrap()
        } else {
            tempfile::NamedTempFile::new().unwrap()
        }
    }

    fn get_vec(
        table: &impl ReadableMultimapTable<&'static str, &'static str>,
        key: &str,
    ) -> Vec<String> {
        let mut result = vec![];
        let mut iter = table.get(key).unwrap();
        loop {
            let item = iter.next();
            if let Some(item_value) = item {
                result.push(item_value.unwrap().value().to_string());
            } else {
                return result;
            }
        }
    }
    #[test]
    fn multimap_remove_collapses_committed_subtree_to_inline() {
        // A subtree whose branch root collapses to a *committed* leaf drives
        // MultimapTable::remove()'s subtree->inline conversion down the path that frees a
        // committed page. Two small values plus one large value build a subtree with a branch
        // (small values in one leaf, the large value in another); after committing, removing the
        // large value collapses the branch and leaves the untouched committed small-value leaf as
        // the new root, which is below half a page and so is rewritten back to inline storage.
        let small_a = [0x00u8; 300];
        let small_b = [0x01u8; 300];
        // Sorts last (0xFF), so the split keeps both small values together in the first leaf.
        let large = [0xFFu8; 3700];

        let tmpfile = create_tempfile();
        let db = Database::create(tmpfile.path()).unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_multimap_table(U64_SLICE_TABLE).unwrap();
            table.insert(&0u64, small_a.as_slice()).unwrap();
            table.insert(&0u64, small_b.as_slice()).unwrap();
            table.insert(&0u64, large.as_slice()).unwrap();
        }
        write_txn.commit().unwrap();

        let write_txn = db.begin_write().unwrap();
        {
            let mut table = write_txn.open_multimap_table(U64_SLICE_TABLE).unwrap();
            assert!(table.remove(&0u64, large.as_slice()).unwrap());
            let values: Vec<Vec<u8>> = table
                .get(&0u64)
                .unwrap()
                .map(|v| v.unwrap().value().to_vec())
                .collect();
            assert_eq!(values, vec![small_a.to_vec(), small_b.to_vec()]);
        }
        write_txn.commit().unwrap();

        // The two small values survive and the large value is gone after the collapse.
        let read_txn = db.begin_read().unwrap();
        let table = read_txn.open_multimap_table(U64_SLICE_TABLE).unwrap();
        let values: Vec<Vec<u8>> = table
            .get(&0u64)
            .unwrap()
            .map(|v| v.unwrap().value().to_vec())
            .collect();
        assert_eq!(values, vec![small_a.to_vec(), small_b.to_vec()]);
    }
    // insert() and remove() update a key's values before the entry that names them, so a panic in
    // between, from the key type, must not leave a transaction that can commit
    #[test]
    #[cfg(not(target_os = "wasi"))]
    fn a_panic_in_insert_or_remove_poisons_the_transaction() {
        use shodh_redb::{CommitError, Key, MultimapTable, TypeName, Value};
        use std::cmp::Ordering;
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::atomic::{AtomicI64, AtomicU64, Ordering as AtomicOrdering};

        static COMPARES: AtomicU64 = AtomicU64::new(0);
        static PANIC_AT: AtomicI64 = AtomicI64::new(-1);

        // A u64 whose comparison panics on the chosen call
        #[derive(Debug)]
        struct PanickingKey;

        impl Value for PanickingKey {
            type SelfType<'a> = u64;
            type AsBytes<'a> = [u8; 8];

            fn fixed_width() -> Option<usize> {
                Some(8)
            }

            fn from_bytes<'a>(data: &'a [u8]) -> u64
            where
                Self: 'a,
            {
                u64::from_le_bytes(data.try_into().unwrap())
            }

            fn as_bytes<'a, 'b: 'a>(value: &'a u64) -> [u8; 8]
            where
                Self: 'b,
            {
                value.to_le_bytes()
            }

            fn type_name() -> TypeName {
                TypeName::new("PanickingKey")
            }
        }

        impl Key for PanickingKey {
            fn compare(data1: &[u8], data2: &[u8]) -> Ordering {
                let call = COMPARES.fetch_add(1, AtomicOrdering::Relaxed);
                assert_ne!(
                    PANIC_AT.load(AtomicOrdering::Relaxed),
                    i64::try_from(call).unwrap(),
                    "compare panic"
                );
                Self::from_bytes(data1).cmp(&Self::from_bytes(data2))
            }
        }

        const TABLE: MultimapTableDefinition<PanickingKey, u64> = MultimapTableDefinition::new("x");
        // Enough values for the key to keep them in a subtree
        const VALUES: u64 = 2000;

        for remove in [false, true] {
            let operation = |table: &mut MultimapTable<PanickingKey, u64>| {
                if remove {
                    table.remove(7, 1000).unwrap();
                } else {
                    table.insert(7, 1001).unwrap();
                }
            };

            let tmpfile = create_tempfile();
            let mut db = Database::create(tmpfile.path()).unwrap();
            let write_txn = db.begin_write().unwrap();
            {
                let mut table = write_txn.open_multimap_table(TABLE).unwrap();
                for value in 0..VALUES {
                    table.insert(7, value * 2).unwrap();
                }
            }
            write_txn.commit().unwrap();

            // Count the operation's comparisons, so that its last one can panic
            let write_txn = db.begin_write().unwrap();
            let comparisons = {
                let mut table = write_txn.open_multimap_table(TABLE).unwrap();
                COMPARES.store(0, AtomicOrdering::Relaxed);
                operation(&mut table);
                COMPARES.load(AtomicOrdering::Relaxed)
            };
            write_txn.abort().unwrap();

            let write_txn = db.begin_write().unwrap();
            {
                let mut table = write_txn.open_multimap_table(TABLE).unwrap();
                COMPARES.store(0, AtomicOrdering::Relaxed);
                PANIC_AT.store(
                    i64::try_from(comparisons).unwrap() - 1,
                    AtomicOrdering::Relaxed,
                );
                let result = catch_unwind(AssertUnwindSafe(|| operation(&mut table)));
                PANIC_AT.store(-1, AtomicOrdering::Relaxed);
                assert!(result.is_err());
            }
            assert!(matches!(
                write_txn.commit(),
                Err(CommitError::TransactionPoisoned)
            ));

            {
                let read_txn = db.begin_read().unwrap();
                let table = read_txn.open_multimap_table(TABLE).unwrap();
                let values = table.get(7).unwrap();
                assert_eq!(values.len(), VALUES);
                assert_eq!(values.count(), usize::try_from(VALUES).unwrap());
            }
            assert!(db.check_integrity().unwrap());
        }
    }
}
mod crash_consistency {
    use shodh_redb::BackendError;

    // Regression test for a crash during a transaction that grows the database file.
    //
    // `grow()` extends the file with `set_len` and a subsequent commit writes the grown layout into
    // the header, whose layout fields are shared by both commit slots. If a crash persisted that
    // header but not the file extension, every later open failed with
    // `Corrupted("File truncated below stored layout")` -- permanent data loss -- even though the
    // previous durable state was intact. The fix makes the file extension durable as the file grows.

    use shodh_redb::backends::InMemoryBackend;
    use shodh_redb::{Database, ReadableDatabase, StorageBackend, TableDefinition};
    use std::io::ErrorKind;
    use std::sync::{Arc, Mutex};

    const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("x");

    #[derive(Debug, Default)]
    struct CrashState {
        // Current file contents (every write is applied here immediately).
        live: Vec<u8>,
        // Contents made durable by a completed sync.
        durable: Vec<u8>,
        // The most recent write to offset 0 (the header), which reaches the disk page cache even when
        // the following sync does not complete.
        last_header: Vec<u8>,
        syncs: u64,
        // Once `syncs` reaches this value, syncs stop advancing `durable` (the simulated crash point).
        freeze_from: Option<u64>,
    }

    // A backend that can reconstruct the file image left by a crash in which the header write reached
    // the disk but the file extension and the data written after the file grew did not.
    #[derive(Clone, Debug, Default)]
    struct CrashBackend {
        state: Arc<Mutex<CrashState>>,
    }

    impl CrashBackend {
        fn syncs(&self) -> u64 {
            self.state.lock().unwrap().syncs
        }

        fn freeze_at(&self, sync: u64) {
            self.state.lock().unwrap().freeze_from = Some(sync);
        }

        // The bytes that survive the crash: everything durable, with the header write overlaid (it
        // reached the page cache) but the file length and post-grow data left at their durable values.
        fn crash_image(&self) -> Vec<u8> {
            let state = self.state.lock().unwrap();
            let mut image = state.durable.clone();
            if !state.last_header.is_empty() && image.len() >= state.last_header.len() {
                image[..state.last_header.len()].copy_from_slice(&state.last_header);
            }
            image
        }
    }

    impl StorageBackend for CrashBackend {
        fn len(&self) -> Result<u64, BackendError> {
            Ok(self.state.lock().unwrap().live.len() as u64)
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
            let state = self.state.lock().unwrap();
            let offset = usize::try_from(offset).unwrap();
            if offset + out.len() > state.live.len() {
                return Err(std::io::Error::from(ErrorKind::UnexpectedEof).into());
            }
            out.copy_from_slice(&state.live[offset..offset + out.len()]);
            Ok(())
        }

        fn set_len(&self, len: u64) -> Result<(), BackendError> {
            self.state
                .lock()
                .unwrap()
                .live
                .resize(usize::try_from(len).unwrap(), 0);
            Ok(())
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            let mut state = self.state.lock().unwrap();
            state.syncs += 1;
            if state.freeze_from.is_none_or(|f| state.syncs < f) {
                state.durable = state.live.clone();
            }
            Ok(())
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
            let mut state = self.state.lock().unwrap();
            let offset = usize::try_from(offset).unwrap();
            if offset + data.len() > state.live.len() {
                state.live.resize(offset + data.len(), 0);
            }
            state.live[offset..offset + data.len()].copy_from_slice(data);
            if offset == 0 {
                state.last_header = data.to_vec();
            }
            Ok(())
        }
    }

    // Runs a small workload that commits a baseline durably and then commits a transaction large
    // enough to grow the file.
    fn workload(db: &Database) {
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(TABLE).unwrap();
            table.insert(&0, [0u8; 100].as_slice()).unwrap();
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(TABLE).unwrap();
            let value = vec![0xAB; 4096];
            for k in 1..2000u64 {
                table.insert(&k, value.as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
    }

    #[test]
    fn crash_during_growing_commit_is_recoverable() {
        // Pass 1: count the syncs performed through the growing commit (before the Database is dropped,
        // whose own shutdown performs additional syncs).
        let probe = CrashBackend::default();
        let total_syncs = {
            let db = Database::builder()
                .create_with_backend(probe.clone())
                .unwrap();
            workload(&db);
            probe.syncs()
        };

        // Pass 2: freeze durability at the growing commit's final flush, simulating a crash in which
        // the header reached the disk but the file extension did not.
        let backend = CrashBackend::default();
        backend.freeze_at(total_syncs);
        let image = {
            let db = Database::builder()
                .create_with_backend(backend.clone())
                .unwrap();
            workload(&db);
            backend.crash_image()
        };

        // The recovered database must open and expose a valid committed state. The baseline commit was
        // durable before the file grew, so its data must survive.
        let recovered = InMemoryBackend::new();
        recovered.set_len(image.len() as u64).unwrap();
        recovered.write(0, &image).unwrap();
        let mut db = Database::builder()
            .create_with_backend(recovered)
            .expect("database must be recoverable after a crash during a file-growing commit");
        {
            let txn = db.begin_read().unwrap();
            let table = txn.open_table(TABLE).unwrap();
            assert_eq!(table.get(&0).unwrap().unwrap().value(), [0u8; 100]);
        }
        assert!(db.check_integrity().unwrap());
    }
}

mod fork {
    use shodh_redb::{
        CommitError, Database, Durability, ReadableDatabase, ReadableTableMetadata, TableDefinition,
    };

    const U64_TABLE: TableDefinition<u64, u64> = TableDefinition::new("u64");

    fn insert(db: &Database, keys: std::ops::Range<u64>, durability: Durability) {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(durability).unwrap();
        {
            let mut table = txn.open_table(U64_TABLE).unwrap();
            for key in keys {
                table.insert(key, key).unwrap();
            }
        }
        txn.commit().unwrap();
    }

    #[test]
    fn a_panic_leaks_nothing_and_later_commits_survive() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut db = Database::create(file.path()).unwrap();
        insert(&db, 0..1, Durability::Immediate);
        let allocated = |db: &Database| {
            let txn = db.begin_write().unwrap();
            let pages = txn.stats().unwrap().allocated_pages();
            txn.abort().unwrap();
            pages
        };
        drop(db);
        db = Database::open(file.path()).unwrap();
        let before = allocated(&db);

        let panic = |db: &Database| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let txn = db.begin_write().unwrap();
                let mut table = txn.open_table(U64_TABLE).unwrap();
                for key in 1..50_000 {
                    table.insert(key, key).unwrap();
                }
                panic!("in a transaction");
            }))
            .unwrap_err();
        };
        panic(&db);
        assert!(allocated(&db) > before);
        insert(&db, 1..2, Durability::None);
        drop(db);
        db = Database::open(file.path()).unwrap();
        assert!(allocated(&db) <= before + 2, "{} {before}", allocated(&db));
        let table = db.begin_read().unwrap().open_table(U64_TABLE).unwrap();
        assert_eq!(table.len().unwrap(), 2);
        drop(table);

        panic(&db);
        db.check_integrity().unwrap();
        assert!(allocated(&db) <= before + 2);
    }

    #[test]
    fn a_leaked_table_cannot_be_committed() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let db = Database::create(file.path()).unwrap();
        insert(&db, 0..1000, Durability::Immediate);
        let txn = db.begin_write().unwrap();
        let mut table = txn.open_table(U64_TABLE).unwrap();
        table.insert(0, 5).unwrap();
        std::mem::forget(table);
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));
        let table = db.begin_read().unwrap().open_table(U64_TABLE).unwrap();
        assert_eq!(table.get(0).unwrap().unwrap().value(), 0);
    }

    // The pages of non-durable commits are neither lost nor used twice
    #[test]
    fn check_integrity_keeps_non_durable_commits() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut db = Database::create(file.path()).unwrap();
        insert(&db, 0..1000, Durability::Immediate);
        for round in 1..5 {
            let start = round * 1000;
            insert(&db, start..start + 500, Durability::None);
            insert(&db, start + 500..start + 1000, Durability::None);
            assert!(db.check_integrity().unwrap());
            assert!(db.check_integrity().unwrap());
        }
        // Durable now, so it survives without a clean shutdown
        let copy = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(copy.path(), std::fs::read(file.path()).unwrap()).unwrap();
        for db in [db, Database::open(copy.path()).unwrap()] {
            let table = db.begin_read().unwrap().open_table(U64_TABLE).unwrap();
            assert_eq!(table.len().unwrap(), 5000);
            for key in 0..5000 {
                assert_eq!(table.get(key).unwrap().unwrap().value(), key);
            }
        }
    }
}
