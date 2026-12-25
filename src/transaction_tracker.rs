#[cfg(not(feature = "std"))]
use crate::compat::Mutex;
use crate::error::StorageError;
use crate::loss_window::Writer;
#[cfg(feature = "std")]
use crate::tree_store::SnapshotHeader;
use crate::tree_store::TransactionalMemory;
use crate::{Key, Result, Savepoint, TypeName, Value};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::mem;
use core::mem::size_of;
#[cfg(feature = "std")]
use core::sync::atomic::{self, AtomicBool};
#[cfg(feature = "logging")]
use log::debug;
#[cfg(feature = "std")]
use portable_atomic::AtomicU64;
#[cfg(feature = "std")]
use std::sync::{Condvar, Mutex};
#[cfg(feature = "std")]
use std::thread::ThreadId;

#[derive(Copy, Clone, Hash, Ord, PartialOrd, Eq, PartialEq, Debug)]
pub(crate) struct TransactionId(u64);

impl TransactionId {
    pub(crate) fn new(value: u64) -> TransactionId {
        Self(value)
    }

    pub(crate) fn raw_id(self) -> u64 {
        self.0
    }

    pub(crate) fn next(self) -> Result<TransactionId> {
        let value = self.0.checked_add(1).ok_or(StorageError::OutOfSpace)?;
        Ok(TransactionId(value))
    }

    pub(crate) fn increment(&mut self) -> Result<TransactionId> {
        let next = self.next()?;
        *self = next;
        Ok(next)
    }
}

#[derive(Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash, Debug)]
pub(crate) struct SavepointId(pub u64);

impl SavepointId {
    pub(crate) fn next(self) -> Result<SavepointId> {
        let value = self.0.checked_add(1).ok_or(StorageError::OutOfSpace)?;
        Ok(SavepointId(value))
    }
}

impl Value for SavepointId {
    type SelfType<'a> = SavepointId;
    type AsBytes<'a> = [u8; size_of::<u64>()];

    fn fixed_width() -> Option<usize> {
        Some(size_of::<u64>())
    }

    #[allow(clippy::big_endian_bytes)]
    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        if data.len() < size_of::<u64>() {
            return SavepointId(0);
        }
        SavepointId(u64::from_be_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]))
    }

    #[allow(clippy::big_endian_bytes)]
    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'b,
    {
        value.0.to_be_bytes()
    }

    fn type_name() -> TypeName {
        TypeName::internal("redb::SavepointId")
    }
}

impl Key for SavepointId {
    fn compare(data1: &[u8], data2: &[u8]) -> Ordering {
        // Big-endian serialization means raw byte comparison is correct.
        data1[..size_of::<u64>()].cmp(&data2[..size_of::<u64>()])
    }
}

struct State {
    next_savepoint_id: SavepointId,
    // reference count of read transactions per transaction id
    live_read_transactions: BTreeMap<TransactionId, u64>,
    next_transaction_id: TransactionId,
    live_write_transaction: Option<TransactionId>,
    /// The thread that began it
    #[cfg(feature = "std")]
    live_writer_thread: Option<ThreadId>,
    /// Set if the database was dropped, and has to be closed after this transaction
    close_after_write: Option<Box<Writer>>,
    valid_savepoints: BTreeMap<SavepointId, TransactionId>,
    /// Those of `valid_savepoints` that are persistent
    persistent_savepoints: BTreeSet<SavepointId>,
    // Non-durable commits that are still in-memory, and waiting for a durable commit to get flushed
    // We need to make sure that the freed-table does not get processed for these, since they are not durable yet
    // Therefore, we hold a read transaction on their nearest durable ancestor
    //
    // The number of these commits for each durable ancestor. There can be thousands, and
    // every commit needs to know this, so they are not stored one by one
    pending_non_durable_commits: BTreeMap<TransactionId, u64>,
    num_pending_non_durable_commits: usize,
    // Non-durable commits which have NOT been processed in the freed table
    unprocessed_freed_non_durable_commits: BTreeSet<TransactionId>,
    /// All tickets below this one have been registered, see `take_ticket`
    #[cfg(feature = "std")]
    unregistered_ticket: u64,
    /// Registered tickets above that one
    #[cfg(feature = "std")]
    registered_early: BTreeSet<u64>,
    /// Tickets of the writers that are waiting, without compaction steps
    #[cfg(feature = "std")]
    waiting_writers: BTreeSet<u64>,
    /// Tickets of the compaction steps that are waiting
    #[cfg(feature = "std")]
    waiting_steps: BTreeSet<u64>,
}

#[cfg(feature = "std")]
impl State {
    fn register(&mut self, ticket: u64) {
        if ticket != self.unregistered_ticket {
            self.registered_early.insert(ticket);
            return;
        }
        self.unregistered_ticket += 1;
        while self.registered_early.remove(&self.unregistered_ticket) {
            self.unregistered_ticket += 1;
        }
    }

    /// Writers do not wait for each other in order, but for compaction steps that
    /// came before them.
    fn writer_has_to_wait(&self, ticket: u64) -> bool {
        self.live_write_transaction.is_some()
            || self.waiting_steps.first().is_some_and(|x| *x < ticket)
    }

    fn step_has_to_wait(&self, ticket: u64) -> bool {
        self.writer_has_to_wait(ticket)
            // A writer that came before might still be waiting for the mutex
            || self.unregistered_ticket < ticket
            || self.waiting_writers.first().is_some_and(|x| *x < ticket)
    }
}

pub(crate) struct TransactionTracker {
    state: Mutex<State>,
    #[cfg(feature = "std")]
    next_ticket: AtomicU64,
    #[cfg(feature = "std")]
    live_write_transaction_available: Condvar,
    /// The same for compaction steps, which wait separately so that they cannot
    /// receive a notification that a writer needs
    #[cfg(feature = "std")]
    compaction_step_available: Condvar,
}

impl TransactionTracker {
    pub(crate) fn new(next_transaction_id: TransactionId) -> Self {
        Self {
            state: Mutex::new(State {
                next_savepoint_id: SavepointId(0),
                live_read_transactions: Default::default(),
                next_transaction_id,
                live_write_transaction: None,
                #[cfg(feature = "std")]
                live_writer_thread: None,
                close_after_write: None,
                valid_savepoints: Default::default(),
                persistent_savepoints: Default::default(),
                pending_non_durable_commits: Default::default(),
                num_pending_non_durable_commits: 0,
                unprocessed_freed_non_durable_commits: Default::default(),
                #[cfg(feature = "std")]
                unregistered_ticket: 0,
                #[cfg(feature = "std")]
                registered_early: Default::default(),
                #[cfg(feature = "std")]
                waiting_writers: Default::default(),
                #[cfg(feature = "std")]
                waiting_steps: Default::default(),
            }),
            #[cfg(feature = "std")]
            next_ticket: AtomicU64::new(0),
            #[cfg(feature = "std")]
            live_write_transaction_available: Condvar::new(),
            #[cfg(feature = "std")]
            compaction_step_available: Condvar::new(),
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn start_write_transaction(&self) -> Result<TransactionId> {
        self.start_write_transaction_unless(&AtomicBool::new(false))?
            .ok_or_else(|| {
                StorageError::Internal("Waiting for a write transaction was interrupted".into())
            })
    }

    /// Numbers writers and compaction steps in the order in which they came.
    ///
    /// This does not need the mutex, which is not fair: while a writer waits for it,
    /// a thread that runs one short step after another can lock it hundreds of times.
    /// Whoever takes a ticket must register it next, since later steps wait for that.
    #[cfg(feature = "std")]
    fn take_ticket(&self) -> u64 {
        self.next_ticket.fetch_add(1, atomic::Ordering::Relaxed)
    }

    /// Like `start_write_transaction`, but returns `None` instead of waiting for
    /// another write transaction once `interrupt` is set. After setting it, call
    /// `wake_waiting_writers`.
    #[cfg(feature = "std")]
    pub(crate) fn start_write_transaction_unless(
        &self,
        interrupt: &AtomicBool,
    ) -> Result<Option<TransactionId>> {
        self.start_write_transaction_with(self.take_ticket(), interrupt)
    }

    #[cfg(feature = "std")]
    fn start_write_transaction_with(
        &self,
        ticket: u64,
        interrupt: &AtomicBool,
    ) -> Result<Option<TransactionId>> {
        let mut state = self.state.lock()?;
        state.register(ticket);
        if !state.waiting_steps.is_empty() {
            self.compaction_step_available.notify_all();
        }
        // If this was woken because a transaction has ended, but gives up, the
        // wakeup is not lost: either another one is live, and wakes the next, or it
        // is the turn of a compaction step, which was woken too.
        while state.writer_has_to_wait(ticket) {
            if interrupt.load(atomic::Ordering::Acquire) {
                state.waiting_writers.remove(&ticket);
                return Ok(None);
            }
            state.waiting_writers.insert(ticket);
            state = self.live_write_transaction_available.wait(state)?;
        }
        state.waiting_writers.remove(&ticket);
        let transaction_id = state.next_transaction_id.increment()?;
        #[cfg(feature = "logging")]
        debug!("Beginning write transaction id={transaction_id:?}");
        state.live_write_transaction = Some(transaction_id);
        state.live_writer_thread = Some(std::thread::current().id());

        Ok(Some(transaction_id))
    }

    /// Closes the database once the current write transaction ends, if this thread would
    /// otherwise wait for itself. Returns false if there is no such transaction.
    pub(crate) fn close_after_own_write(&self, writer: impl FnOnce() -> Writer) -> bool {
        #[cfg(feature = "std")]
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        if state.live_write_transaction.is_none() {
            return false;
        }
        #[cfg(feature = "std")]
        if state.live_writer_thread != Some(std::thread::current().id()) {
            return false;
        }
        state.close_after_write = Some(Box::new(writer()));
        true
    }

    #[cfg(feature = "std")]
    pub(crate) fn wake_waiting_writers(&self) {
        // With the lock, a writer cannot be between checking and waiting
        let _state = self.state.lock();
        self.live_write_transaction_available.notify_all();
    }

    /// Like [`start_write_transaction`](Self::start_write_transaction), but lets
    /// the writers go first that are already waiting. Otherwise compaction steps
    /// that follow each other closely could keep them waiting for much longer than
    /// one step. Writers that come later wait for this step. Otherwise a thread that
    /// begins one transaction after another could keep it waiting forever, because
    /// it is faster than a thread that has to wake up first.
    #[cfg(feature = "std")]
    pub(crate) fn start_compaction_step(&self) -> Result<TransactionId> {
        let ticket = self.take_ticket();
        let mut state = self.state.lock()?;
        state.register(ticket);
        if !state.waiting_steps.is_empty() {
            self.compaction_step_available.notify_all();
        }
        while state.step_has_to_wait(ticket) {
            state.waiting_steps.insert(ticket);
            if state.live_write_transaction.is_none() {
                // The last transaction may have woken a writer that has to wait for
                // this step, while this step waits for another writer
                self.live_write_transaction_available.notify_all();
            }
            state = self.compaction_step_available.wait(state)?;
        }
        state.waiting_steps.remove(&ticket);
        let transaction_id = state.next_transaction_id.increment()?;
        #[cfg(feature = "logging")]
        debug!("Beginning compaction step id={transaction_id:?}");
        state.live_write_transaction = Some(transaction_id);
        state.live_writer_thread = Some(std::thread::current().id());

        Ok(transaction_id)
    }

    #[cfg(not(feature = "std"))]
    pub(crate) fn start_compaction_step(&self) -> Result<TransactionId> {
        self.start_write_transaction()
    }

    /// NOTE (`no_std`): `spin::Mutex::lock()` does not detect poisoning, so if a
    /// thread panics while holding the lock the mutex silently continues with
    /// potentially inconsistent inner state. This is an accepted limitation of
    /// the `no_std` spin-lock implementation -- callers that require strict
    /// consistency guarantees should use the `std` feature.
    #[cfg(not(feature = "std"))]
    pub(crate) fn start_write_transaction(&self) -> Result<TransactionId> {
        const MAX_SPIN_RETRIES: u32 = 1000;
        let mut retries: u32 = 0;
        let mut backoff: u32 = 1;

        loop {
            let mut state = self.state.lock();
            if state.live_write_transaction.is_none() {
                let transaction_id = state.next_transaction_id.increment()?;
                #[cfg(feature = "logging")]
                debug!("Beginning write transaction id={transaction_id:?}");
                state.live_write_transaction = Some(transaction_id);
                return Ok(transaction_id);
            }
            drop(state);

            retries += 1;
            if retries >= MAX_SPIN_RETRIES {
                return Err(StorageError::LockTimeout(
                    "Timed out waiting for write transaction lock after 1000 spin iterations"
                        .into(),
                ));
            }

            for _ in 0..backoff {
                core::hint::spin_loop();
            }
            backoff = backoff.saturating_mul(2).min(64);
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn end_write_transaction(&self, id: TransactionId) -> Result {
        let mut state = self.state.lock()?;
        match state.live_write_transaction {
            Some(active_id) if active_id == id => {
                state.live_write_transaction = None;
                if state.waiting_steps.is_empty() {
                    self.live_write_transaction_available.notify_one();
                } else {
                    // Any one of the writers might have to wait for a step, while
                    // that step waits for another writer
                    self.live_write_transaction_available.notify_all();
                    self.compaction_step_available.notify_all();
                }
                let close = state.close_after_write.take();
                drop(state);
                if let Some(writer) = close {
                    writer.close_database();
                }
                Ok(())
            }
            Some(active_id) => Err(StorageError::Internal(format!(
                "end_write_transaction called with id {id:?}, but active transaction is {active_id:?}"
            ))),
            None => Err(StorageError::Internal(format!(
                "end_write_transaction called with id {id:?}, but no write transaction is active"
            ))),
        }
    }

    /// NOTE (`no_std`): see `start_write_transaction` for spin-lock poisoning caveat.
    #[cfg(not(feature = "std"))]
    pub(crate) fn end_write_transaction(&self, id: TransactionId) -> Result {
        let mut state = self.state.lock();
        match state.live_write_transaction {
            Some(active_id) if active_id == id => {
                state.live_write_transaction = None;
                let close = state.close_after_write.take();
                drop(state);
                if let Some(writer) = close {
                    writer.close_database();
                }
                Ok(())
            }
            Some(active_id) => Err(StorageError::Internal(format!(
                "end_write_transaction called with id {id:?}, but active transaction is {active_id:?}"
            ))),
            None => Err(StorageError::Internal(format!(
                "end_write_transaction called with id {id:?}, but no write transaction is active"
            ))),
        }
    }

    pub(crate) fn clear_pending_non_durable_commits(&self) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        state.num_pending_non_durable_commits = 0;
        let ancestors = mem::take(&mut state.pending_non_durable_commits);
        for (durable_ancestor, commits) in ancestors {
            if let Some(ref_count) = state.live_read_transactions.get_mut(&durable_ancestor) {
                *ref_count -= commits;
                if *ref_count == 0 {
                    state.live_read_transactions.remove(&durable_ancestor);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn is_unprocessed_non_durable_commit(&self, id: TransactionId) -> Result<bool> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(state.unprocessed_freed_non_durable_commits.contains(&id))
    }

    pub(crate) fn mark_non_durable_commit_processed(&self, id: TransactionId) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        state.unprocessed_freed_non_durable_commits.remove(&id);
        Ok(())
    }

    pub(crate) fn oldest_unprocessed_non_durable_commit(&self) -> Result<Option<TransactionId>> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(state
            .unprocessed_freed_non_durable_commits
            .iter()
            .next()
            .copied())
    }

    /// Maximum number of non-durable commits that can be pending before a
    /// durable commit is required. Prevents unbounded memory growth.
    const MAX_PENDING_NON_DURABLE: usize = 10_000;

    pub(crate) fn has_non_durable_capacity(&self) -> Result<bool> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(state.num_pending_non_durable_commits < Self::MAX_PENDING_NON_DURABLE)
    }

    /// Fails if [`register_non_durable_commit`](Self::register_non_durable_commit)
    /// would. There is only one writer, so the answer holds until it commits.
    pub(crate) fn check_non_durable_capacity(&self) -> Result {
        if !self.has_non_durable_capacity()? {
            return Err(Self::too_many_non_durable_commits());
        }
        Ok(())
    }

    fn too_many_non_durable_commits() -> StorageError {
        StorageError::Internal(alloc::format!(
            "too many pending non-durable commits (limit: {}); a durable commit is required",
            Self::MAX_PENDING_NON_DURABLE
        ))
    }

    pub(crate) fn register_non_durable_commit(
        &self,
        id: TransactionId,
        durable_ancestor: TransactionId,
    ) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        if state.num_pending_non_durable_commits >= Self::MAX_PENDING_NON_DURABLE {
            return Err(Self::too_many_non_durable_commits());
        }
        state
            .live_read_transactions
            .entry(durable_ancestor)
            .and_modify(|x| *x += 1)
            .or_insert(1);
        state
            .pending_non_durable_commits
            .entry(durable_ancestor)
            .and_modify(|x| *x += 1)
            .or_insert(1);
        state.num_pending_non_durable_commits += 1;
        state.unprocessed_freed_non_durable_commits.insert(id);
        Ok(())
    }

    pub(crate) fn restore_savepoint_counter_state(&self, next_savepoint: SavepointId) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        if !state.valid_savepoints.is_empty() {
            return Err(StorageError::Internal(
                "restore_savepoint_counter_state called with active savepoints".into(),
            ));
        }
        state.next_savepoint_id = next_savepoint;
        Ok(())
    }

    pub(crate) fn register_persistent_savepoint(&self, savepoint: &Savepoint) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        state
            .live_read_transactions
            .entry(savepoint.get_transaction_id())
            .and_modify(|x| *x += 1)
            .or_insert(1);
        state
            .valid_savepoints
            .insert(savepoint.get_id(), savepoint.get_transaction_id());
        state.persistent_savepoints.insert(savepoint.get_id());
        Ok(())
    }

    /// Records that a savepoint, which is already registered, is persistent.
    pub(crate) fn mark_savepoint_persistent(&self, id: SavepointId) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        state.persistent_savepoints.insert(id);
        Ok(())
    }

    pub(crate) fn any_persistent_savepoint_exists(&self) -> Result<bool> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(!state.persistent_savepoints.is_empty())
    }

    pub(crate) fn register_read_transaction(
        &self,
        mem: &TransactionalMemory,
    ) -> Result<TransactionId> {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        let id = mem.get_last_committed_transaction_id()?;
        state
            .live_read_transactions
            .entry(id)
            .and_modify(|x| *x += 1)
            .or_insert(1);

        Ok(id)
    }

    /// Register a read hold pegged to the last **durable** transaction id
    /// (the primary slot's id), regardless of whether `read_from_secondary`
    /// is currently set.
    ///
    /// This is the correct registration when the caller intends to read the
    /// **persisted** roots (`get_persisted_data_root` / `get_persisted_system_root`).
    /// Using `register_read_transaction` in that case creates an id/root
    /// mismatch: the registered id may be the secondary (non-durable) txn id
    /// `N`, but the persisted root being walked corresponds to the older
    /// primary id `N-K`. A concurrent durable commit's `process_freed_pages`
    /// then frees pages reachable from the primary root (entries in
    /// `DATA_FREED_TABLE` / `SYSTEM_FREED_TABLE` for txns in `N-K+1 ..= N`),
    /// causing the reader to follow pointers into reclaimed pages.
    ///
    /// Pegging the registration to the durable id ensures
    /// `oldest_live_read_transaction <= durable_id`, so `process_freed_pages`
    /// only frees entries with txn `<= durable_id` -- which by construction
    /// are not reachable from the durable root being walked.
    #[cfg(feature = "std")]
    pub(crate) fn register_durable_read_transaction(
        &self,
        mem: &TransactionalMemory,
    ) -> Result<TransactionId> {
        let mut state = self.state.lock()?;
        let id = mem.get_last_durable_transaction_id()?;
        state
            .live_read_transactions
            .entry(id)
            .and_modify(|x| *x += 1)
            .or_insert(1);

        Ok(id)
    }

    /// Prevents the reuse of all pages that the last durable commit needs, also
    /// for its persistent savepoints and its history.
    ///
    /// They may need pages that the commit itself no longer uses. The commit has
    /// only those that it has not removed, and what keeps their pages is released
    /// after the commit that removes them. So it is still registered here, and
    /// holding everything that is registered is enough.
    ///
    /// Each of the returned ids has to be passed to
    /// [`deallocate_read_transaction`](Self::deallocate_read_transaction).
    #[cfg(feature = "std")]
    pub(crate) fn hold_durable_snapshot(
        &self,
        mem: &TransactionalMemory,
    ) -> Result<(SnapshotHeader, Vec<TransactionId>)> {
        let mut state = self.state.lock()?;
        let snapshot = mem.durable_snapshot()?;
        let id = snapshot.transaction_id();
        state.live_read_transactions.entry(id).or_insert(0);
        let mut ids = Vec::new();
        for (id, count) in state.live_read_transactions.range_mut(..=id) {
            *count += 1;
            ids.push(*id);
        }

        Ok((snapshot, ids))
    }

    /// Atomically attempt to extend the read hold on an existing historical
    /// snapshot. Returns `true` if `transaction_id` was already present in
    /// `live_read_transactions` (i.e. the snapshot's `register_history_hold`
    /// is still alive) and the count was incremented; returns `false` if the
    /// snapshot has already been evicted from the retention window.
    ///
    /// This is the correct registration for time-travel reads
    /// (`Database::begin_read_at`, `Database::begin_read_at_time`): the
    /// caller looks up a historical snapshot in the system history table,
    /// then must extend the snapshot's hold before walking pages reachable
    /// from its `user_root`. Without this, retention pruning could
    /// `deallocate_history_hold(transaction_id)` between the lookup and the
    /// read, allowing `oldest_live_read_transaction` to advance past
    /// `transaction_id` and `process_freed_pages` to reclaim pages
    /// reachable from the historical user tree -- the same id/root mismatch
    /// class fixed for `verify_integrity` and the integrity scanner.
    ///
    /// The check-and-increment is atomic under the tracker lock, so it
    /// serialises correctly with retention pruning's
    /// `deallocate_history_hold` call.
    pub(crate) fn try_register_historical_read_transaction(
        &self,
        transaction_id: TransactionId,
    ) -> Result<bool> {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        if let Some(ref_count) = state.live_read_transactions.get_mut(&transaction_id) {
            *ref_count += 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub(crate) fn deallocate_read_transaction(&self, id: TransactionId) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        if let Some(ref_count) = state.live_read_transactions.get_mut(&id) {
            *ref_count -= 1;
            if *ref_count == 0 {
                state.live_read_transactions.remove(&id);
            }
        }
        Ok(())
    }

    pub(crate) fn any_savepoint_exists(&self) -> Result<bool> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(!state.valid_savepoints.is_empty())
    }

    pub(crate) fn allocate_savepoint(&self, transaction_id: TransactionId) -> Result<SavepointId> {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        let id = state.next_savepoint_id.next()?;
        state.next_savepoint_id = id;
        state.valid_savepoints.insert(id, transaction_id);
        Ok(id)
    }

    // Deallocates the given savepoint and its matching reference count on the transaction
    pub(crate) fn deallocate_savepoint(
        &self,
        savepoint: SavepointId,
        transaction: TransactionId,
    ) -> Result {
        {
            #[cfg(feature = "std")]
            let mut state = self.state.lock()?;
            #[cfg(not(feature = "std"))]
            let mut state = self.state.lock();
            state.valid_savepoints.remove(&savepoint);
            state.persistent_savepoints.remove(&savepoint);
        }
        self.deallocate_read_transaction(transaction)
    }

    pub(crate) fn is_valid_savepoint(&self, id: SavepointId) -> Result<bool> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(state.valid_savepoints.contains_key(&id))
    }

    pub(crate) fn savepoints_after(&self, id: SavepointId) -> Result<Vec<SavepointId>> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(state
            .valid_savepoints
            .keys()
            .copied()
            .filter(|x| *x > id)
            .collect())
    }

    /// Makes these savepoints unusable. Their read references are released when
    /// the savepoints are dropped or deleted.
    pub(crate) fn invalidate_savepoints(
        &self,
        savepoints: impl IntoIterator<Item = SavepointId>,
    ) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        for id in savepoints {
            state.valid_savepoints.remove(&id);
            state.persistent_savepoints.remove(&id);
        }
        Ok(())
    }

    pub(crate) fn oldest_savepoint(&self) -> Result<Option<(SavepointId, TransactionId)>> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(state
            .valid_savepoints
            .first_key_value()
            .map(|x| (*x.0, *x.1)))
    }

    pub(crate) fn oldest_live_read_transaction(&self) -> Result<Option<TransactionId>> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();
        Ok(state.live_read_transactions.keys().next().copied())
    }

    pub(crate) fn register_history_hold(&self, transaction_id: TransactionId) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        state
            .live_read_transactions
            .entry(transaction_id)
            .and_modify(|x| *x += 1)
            .or_insert(1);
        Ok(())
    }

    pub(crate) fn deallocate_history_hold(&self, transaction_id: TransactionId) -> Result {
        #[cfg(feature = "std")]
        let mut state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let mut state = self.state.lock();
        if let Some(ref_count) = state.live_read_transactions.get_mut(&transaction_id) {
            *ref_count -= 1;
            if *ref_count == 0 {
                state.live_read_transactions.remove(&transaction_id);
            }
        }
        Ok(())
    }

    // Returns the oldest external read transaction -- one not solely held by
    // durable-ancestor registrations from pending non-durable commits. Used to
    // guard non-durable page freeing: if real readers exist, their snapshots
    // must not be invalidated by freeing pages they might traverse.
    pub(crate) fn oldest_live_read_transaction_excluding_nondurable(
        &self,
    ) -> Result<Option<TransactionId>> {
        #[cfg(feature = "std")]
        let state = self.state.lock()?;
        #[cfg(not(feature = "std"))]
        let state = self.state.lock();

        for (id, refcount) in &state.live_read_transactions {
            let nondurable_holds = state
                .pending_non_durable_commits
                .get(id)
                .copied()
                .unwrap_or(0);
            if *refcount > nondurable_holds {
                return Ok(Some(*id));
            }
        }
        Ok(None)
    }
}

#[cfg(all(test, feature = "std", not(target_os = "wasi")))]
mod test {
    use super::{TransactionId, TransactionTracker};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Steps follow each other without a pause here, so without a rule for whose
    /// turn it is, the second one would begin before the writer has woken up.
    #[test]
    fn a_waiting_writer_goes_before_the_next_compaction_step() {
        let tracker = TransactionTracker::new(TransactionId::new(0));
        for _ in 0..100 {
            let step = tracker.start_compaction_step().unwrap();
            std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    let id = tracker.start_write_transaction().unwrap();
                    tracker.end_write_transaction(id).unwrap();
                    id
                });
                while tracker.state.lock().unwrap().waiting_writers.is_empty() {
                    std::thread::yield_now();
                }
                tracker.end_write_transaction(step).unwrap();
                let next = tracker.start_compaction_step().unwrap();
                tracker.end_write_transaction(next).unwrap();
                assert!(writer.join().unwrap() < next);
            });
        }
    }

    /// The other way around: this writer does not pause, so it would begin again
    /// before the step has woken up.
    #[test]
    fn a_waiting_compaction_step_goes_before_later_writers() {
        let tracker = TransactionTracker::new(TransactionId::new(0));
        for _ in 0..100 {
            let first = tracker.start_write_transaction().unwrap();
            std::thread::scope(|scope| {
                let step = scope.spawn(|| {
                    let id = tracker.start_compaction_step().unwrap();
                    tracker.end_write_transaction(id).unwrap();
                    id
                });
                while tracker.state.lock().unwrap().waiting_steps.is_empty() {
                    std::thread::yield_now();
                }
                tracker.end_write_transaction(first).unwrap();
                let later = tracker.start_write_transaction().unwrap();
                tracker.end_write_transaction(later).unwrap();
                assert!(step.join().unwrap() < later);
            });
        }
    }

    /// Many steps could pass a writer that is still waiting for the mutex.
    #[test]
    fn a_compaction_step_waits_for_a_writer_that_is_not_in_the_queue_yet() {
        let tracker = TransactionTracker::new(TransactionId::new(0));
        let ticket = tracker.take_ticket();
        std::thread::scope(|scope| {
            let step = scope.spawn(|| {
                let id = tracker.start_compaction_step().unwrap();
                tracker.end_write_transaction(id).unwrap();
                id
            });
            while tracker.state.lock().unwrap().waiting_steps.is_empty() {
                assert!(!step.is_finished(), "the step did not wait");
                std::thread::yield_now();
            }
            let writer = tracker
                .start_write_transaction_with(ticket, &AtomicBool::new(false))
                .unwrap()
                .unwrap();
            tracker.end_write_transaction(writer).unwrap();
            assert!(writer < step.join().unwrap());
        });
    }

    /// A step waits for a writer that came before it, but not if that gives up.
    #[test]
    fn a_compaction_step_does_not_wait_for_a_writer_that_gave_up() {
        let tracker = TransactionTracker::new(TransactionId::new(0));
        for _ in 0..100 {
            let interrupt = AtomicBool::new(false);
            let first = tracker.start_write_transaction().unwrap();
            std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    tracker
                        .start_write_transaction_unless(&interrupt)
                        .unwrap()
                        .is_none()
                });
                while tracker.state.lock().unwrap().waiting_writers.is_empty() {
                    std::thread::yield_now();
                }
                let step = scope.spawn(|| {
                    let id = tracker.start_compaction_step().unwrap();
                    tracker.end_write_transaction(id).unwrap();
                });
                while tracker.state.lock().unwrap().waiting_steps.is_empty() {
                    std::thread::yield_now();
                }
                interrupt.store(true, Ordering::Release);
                tracker.wake_waiting_writers();
                assert!(writer.join().unwrap());
                tracker.end_write_transaction(first).unwrap();
                step.join().unwrap();
            });
        }
    }

    /// Hangs if a wakeup reaches only threads whose turn it is not.
    #[test]
    fn writers_and_compaction_steps_all_get_a_turn() {
        const TRANSACTIONS: u64 = 2_000;
        let tracker = TransactionTracker::new(TransactionId::new(0));
        let live = AtomicBool::new(false);
        let begun = AtomicU64::new(0);
        let interrupt = AtomicBool::new(true);
        let run = |id| {
            assert!(!live.swap(true, Ordering::AcqRel), "two at once");
            begun.fetch_add(1, Ordering::Relaxed);
            live.store(false, Ordering::Release);
            tracker.end_write_transaction(id).unwrap();
        };
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    for _ in 0..TRANSACTIONS {
                        run(tracker.start_write_transaction().unwrap());
                    }
                });
            }
            for _ in 0..2 {
                scope.spawn(|| {
                    for _ in 0..TRANSACTIONS {
                        run(tracker.start_compaction_step().unwrap());
                    }
                });
            }
            // Gives up whenever it would have to wait
            scope.spawn(|| {
                for _ in 0..TRANSACTIONS {
                    if let Some(id) = tracker.start_write_transaction_unless(&interrupt).unwrap() {
                        run(id);
                    }
                }
            });
        });
        assert!(begun.into_inner() >= 5 * TRANSACTIONS);
        let state = tracker.state.lock().unwrap();
        assert!(state.waiting_writers.is_empty() && state.waiting_steps.is_empty());
        assert!(state.registered_early.is_empty());
    }
}
