//! Limits how old a commit can be that a power cut undoes.
//!
//! With a loss window, ordinary commits are not synced. They are made durable
//! together, by one durable commit, before the oldest of them is as old as the
//! window. That commit contains all earlier ones, so a power cut can only undo
//! the newest commits.
//!
//! Times:
//! * The age of a commit counts from when [`WriteTransaction::commit`] is called.
//! * At 1/2 of the window, the background thread begins to make the commits
//!   durable. The other half is for waiting for an open write transaction and
//!   for the sync.
//! * At 3/4 of the window, a commit does it itself. Write transactions do not
//!   get their turn in order, so a thread that writes all the time could
//!   otherwise keep the background thread waiting.
//!
//! The write lock is held while syncing. Without it, the pages of the commit
//! that is being synced could be reused: later commits that are not durable free
//! pages that earlier ones have written, since no durable commit refers to them.
//! To hold it only briefly, most of what has been written is synced before. If
//! that alone lasts until 3/4 of the window, the next commit syncs too, and other
//! writers have to wait for it.

use crate::blob_store::BlobDedupConfig;
use crate::cdc::CdcConfig;
use crate::compat::Arc;
#[cfg(not(feature = "std"))]
use crate::compat::Mutex;
use crate::db::TransactionGuard;
use crate::error::StorageError;
use crate::observer::ObserverRef;
use crate::transaction_tracker::{TransactionId, TransactionTracker};
use crate::tree_store::TransactionalMemory;
use crate::{CommitError, Durability, Result, WriteTransaction};
use alloc::string::{String, ToString};
use core::time::Duration;
#[cfg(not(feature = "std"))]
use spin::MutexGuard;

#[cfg(feature = "std")]
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "std")]
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "std")]
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
#[cfg(feature = "std")]
use std::thread::JoinHandle;
#[cfg(feature = "std")]
use std::time::Instant;

/// With fewer new pages than this, a sync before taking the write lock would
/// not make the one that follows noticeably faster.
#[cfg(feature = "std")]
const MIN_PAGES_TO_SYNC_AHEAD: usize = 64;

/// Which commits are not durable yet, and whether the loss window was kept.
///
/// Returned by [`Database::loss_window_status`](crate::Database::loss_window_status).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LossWindowStatus {
    /// The loss window that was set
    pub window: Duration,
    /// The number of commits that a power cut would undo now
    pub pending_commits: u64,
    /// The age of the oldest of them
    pub oldest_pending: Option<Duration>,
    /// How often commits were not durable in time, including now. This happens
    /// if a write transaction stays open for too long, or if syncing takes too
    /// long.
    pub times_exceeded: u64,
    /// The highest age that a commit has reached before it was durable
    pub longest: Duration,
    /// The last error that occurred while making commits durable in the
    /// background. It stays here after it has been returned by a write.
    pub last_background_error: Option<String>,
}

#[derive(Clone, Copy)]
pub(crate) enum LossWindowClock {
    /// Use a background thread and the monotonic clock of the system
    #[cfg(feature = "std")]
    Background,
    /// The application provides the clock, and has to call the database
    Custom(fn() -> Duration),
}

#[derive(Default)]
struct State {
    pending_commits: u64,
    /// When the oldest of them began
    oldest: Option<Duration>,
    times_exceeded: u64,
    longest: Duration,
    last_background_error: Option<String>,
    /// To be returned by the next write
    unreported: Option<StorageError>,
    #[cfg(feature = "std")]
    retry_at: Option<Duration>,
    #[cfg(feature = "std")]
    paused: bool,
    #[cfg(feature = "std")]
    stop: Option<Stop>,
}

#[cfg(feature = "std")]
#[derive(Clone, Copy)]
struct Stop {
    make_durable: bool,
}

pub(crate) struct LossWindow {
    window: Duration,
    clock: LossWindowClock,
    #[cfg(feature = "std")]
    opened: Option<Instant>,
    state: Mutex<State>,
    #[cfg(feature = "std")]
    changed: Condvar,
}

impl LossWindow {
    pub(crate) fn new(window: Duration, clock: LossWindowClock) -> Result<Self> {
        if window.is_zero() {
            return Err(StorageError::invalid_config(
                "the maximum loss window must not be zero",
            ));
        }
        // Reading the time would panic there, and there are no threads
        #[cfg(all(feature = "std", target_family = "wasm", target_os = "unknown"))]
        if matches!(clock, LossWindowClock::Background) {
            return Err(std::io::Error::from(std::io::ErrorKind::Unsupported).into());
        }
        Ok(Self {
            window,
            clock,
            #[cfg(feature = "std")]
            opened: matches!(clock, LossWindowClock::Background).then(Instant::now),
            state: Mutex::new(State::default()),
            #[cfg(feature = "std")]
            changed: Condvar::new(),
        })
    }

    pub(crate) fn now(&self) -> Duration {
        match self.clock {
            #[cfg(feature = "std")]
            LossWindowClock::Background => self
                .opened
                .map_or(Duration::ZERO, |opened| opened.elapsed()),
            LossWindowClock::Custom(clock) => clock(),
        }
    }

    // The state consists of independent values, so it is usable after a panic
    #[cfg(feature = "std")]
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(not(feature = "std"))]
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock()
    }

    /// The age at which to begin making commits durable.
    fn due_age(&self) -> Duration {
        self.window / 2
    }

    pub(crate) fn is_due(&self) -> bool {
        let now = self.now();
        self.state()
            .oldest
            .is_some_and(|oldest| now.saturating_sub(oldest) >= self.due_age())
    }

    /// Whether a commit that begins at `now` has to make itself and the pending
    /// ones durable.
    pub(crate) fn commit_has_to_sync(&self, now: Duration) -> bool {
        let age = match self.clock {
            #[cfg(feature = "std")]
            LossWindowClock::Background => self.window / 4 * 3,
            LossWindowClock::Custom(_) => self.due_age(),
        };
        self.state()
            .oldest
            .is_some_and(|oldest| now.saturating_sub(oldest) >= age)
    }

    /// Records a commit that began at `began`. The caller holds the write lock.
    pub(crate) fn committed(&self, durable: bool, began: Duration) {
        let now = self.now();
        let mut state = self.state();
        if durable {
            if let Some(oldest) = state.oldest.take() {
                let age = now.saturating_sub(oldest);
                state.longest = state.longest.max(age);
                if age > self.window {
                    state.times_exceeded += 1;
                }
            }
            state.pending_commits = 0;
            state.unreported = None;
        } else {
            state.pending_commits += 1;
            if state.oldest.is_none() {
                state.oldest = Some(began);
                #[cfg(feature = "std")]
                self.changed.notify_all();
            }
        }
    }

    /// Records that the pending commits do not exist any more.
    pub(crate) fn forget_pending(&self) {
        let mut state = self.state();
        state.oldest = None;
        state.pending_commits = 0;
    }

    /// Returns an error of the background thread that no write has returned yet.
    pub(crate) fn report_error(&self) -> Result {
        match self.state().unreported.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub(crate) fn status(&self) -> LossWindowStatus {
        let now = self.now();
        let state = self.state();
        let oldest_pending = state.oldest.map(|oldest| now.saturating_sub(oldest));
        let exceeded_now = oldest_pending.is_some_and(|age| age > self.window);
        LossWindowStatus {
            window: self.window,
            pending_commits: state.pending_commits,
            oldest_pending,
            times_exceeded: state.times_exceeded + u64::from(exceeded_now),
            longest: state.longest.max(oldest_pending.unwrap_or_default()),
            last_background_error: state.last_background_error.clone(),
        }
    }

    #[cfg(feature = "std")]
    fn background_failed(&self, error: StorageError) {
        #[cfg(feature = "logging")]
        log::warn!("Making commits durable in the background failed: {error}");
        let mut state = self.state();
        // These only say that there was an earlier error, and every write
        // returns them anyway
        let repeated = matches!(
            error,
            StorageError::PreviousIo | StorageError::RecoveryRequired
        );
        if !repeated || state.last_background_error.is_none() {
            state.last_background_error = Some(error.to_string());
        }
        if !repeated {
            state.unreported = Some(error);
        }
    }
}

/// Everything that is needed to begin a write transaction.
#[derive(Clone)]
pub(crate) struct Writer {
    pub(crate) mem: Arc<TransactionalMemory>,
    pub(crate) transaction_tracker: Arc<TransactionTracker>,
    pub(crate) blob_dedup_config: BlobDedupConfig,
    pub(crate) cdc_config: CdcConfig,
    pub(crate) history_retention: u64,
    pub(crate) observer: ObserverRef,
    #[cfg(feature = "metrics")]
    pub(crate) db_metrics: Arc<crate::observer::DbMetrics>,
    pub(crate) loss_window: Option<Arc<LossWindow>>,
}

impl Writer {
    pub(crate) fn check_failure(&self) -> Result {
        // Fail early if there has been an I/O error -- nothing can be committed in that case
        self.mem.check_io_errors()?;
        // Likewise if an earlier commit failed part way through
        if self.mem.storage_failure() {
            return Err(StorageError::RecoveryRequired);
        }
        Ok(())
    }

    /// Waits until there is no other write transaction.
    pub(crate) fn begin(self) -> Result<WriteTransaction> {
        self.begin_with(TransactionTracker::start_write_transaction)
    }

    /// `start` waits for other write transactions.
    pub(crate) fn begin_with(
        self,
        start: impl FnOnce(&TransactionTracker) -> Result<TransactionId>,
    ) -> Result<WriteTransaction> {
        self.check_failure()?;
        let id = start(&self.transaction_tracker)?;
        self.begin_with_id(id)
    }

    fn begin_with_id(self, id: TransactionId) -> Result<WriteTransaction> {
        let guard = TransactionGuard::new_write(id, self.transaction_tracker.clone());
        let mut txn = WriteTransaction::new(
            guard,
            self.transaction_tracker,
            self.mem,
            self.blob_dedup_config,
            self.cdc_config,
            self.history_retention,
            self.observer,
            #[cfg(feature = "metrics")]
            self.db_metrics,
        )?;
        if let Some(loss_window) = self.loss_window {
            txn.set_loss_window(loss_window);
        }
        Ok(txn)
    }

    /// Closes the database, after its last write transaction.
    pub(crate) fn close_database(self) {
        let mem = self.mem.clone();
        #[cfg(feature = "std")]
        let is_panicking = std::thread::panicking();
        #[cfg(not(feature = "std"))]
        let is_panicking = false;
        if !is_panicking {
            let result = (self.begin().map_err(CommitError::Storage))
                .and_then(WriteTransaction::save_allocator_state);
            if result.is_err() {
                #[cfg(feature = "logging")]
                log::warn!(
                    "Failed to write allocator state table. Repair may be required at restart."
                );
            }
        }
        if mem.close().is_err() {
            #[cfg(feature = "logging")]
            log::warn!("Failed to flush database file. Repair may be required at restart.");
        }
    }

    /// Makes all commits durable. Returns whether any were not.
    pub(crate) fn make_durable(self) -> Result<bool> {
        self.make_durable_with(|tracker| tracker.start_write_transaction().map(Some))
    }

    /// Like `make_durable`, but gives up waiting for another write transaction
    /// once `interrupt` is set.
    #[cfg(feature = "std")]
    fn make_durable_unless(self, interrupt: &AtomicBool) -> Result<bool> {
        self.make_durable_with(|tracker| tracker.start_write_transaction_unless(interrupt))
    }

    /// `start` waits for other write transactions, and may give up.
    fn make_durable_with(
        self,
        start: impl Fn(&TransactionTracker) -> Result<Option<TransactionId>>,
    ) -> Result<bool> {
        if !self.mem.has_pending_non_durable_commit() {
            return Ok(false);
        }
        self.sync_ahead()?;
        let Some(id) = start(&self.transaction_tracker)? else {
            return Ok(false);
        };
        match self.clone().make_durable_with_id(id) {
            // On storage of fixed capacity, this aborts the transaction. The commit
            // would also have released pages and kept a history snapshot. Without
            // that, it does not need any space.
            Err(StorageError::OutOfSpace) if !self.mem.storage_failure() => {
                let Some(id) = start(&self.transaction_tracker)? else {
                    return Ok(false);
                };
                let mem = self.mem.clone();
                let txn = self.begin_with_id(id)?;
                if !mem.has_pending_non_durable_commit() {
                    txn.abort()?;
                    return Ok(false);
                }
                txn.make_earlier_commits_durable()?;
                Ok(true)
            }
            result => result,
        }
    }

    /// Syncs what has been written so far without blocking other writers. This
    /// makes no commit durable, but it leaves less to do for the sync that does.
    fn sync_ahead(&self) -> Result {
        self.check_failure()?;
        #[cfg(feature = "std")]
        if self.mem.unpersisted_pages() >= MIN_PAGES_TO_SYNC_AHEAD {
            self.mem.sync_file()?;
        }
        Ok(())
    }

    fn make_durable_with_id(self, id: TransactionId) -> Result<bool> {
        let mem = self.mem.clone();
        let mut txn = self.begin_with_id(id)?;
        // Another writer may have done it in the meantime
        if !mem.has_pending_non_durable_commit() {
            txn.abort()?;
            return Ok(false);
        }
        txn.set_durability(Durability::Immediate)
            .map_err(|error| StorageError::Internal(error.to_string()))?;
        txn.commit().map_err(CommitError::into_storage_error)?;
        Ok(true)
    }
}

#[cfg(feature = "std")]
struct Shared {
    window: Arc<LossWindow>,
    /// `None` while paused, because `check_integrity` needs the only reference
    /// to the memory. Locked while making commits durable.
    writer: Mutex<Option<Writer>>,
    /// Do not wait for a write transaction to end
    interrupt: AtomicBool,
}

#[cfg(feature = "std")]
impl Shared {
    fn writer(&self) -> MutexGuard<'_, Option<Writer>> {
        self.writer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn run(&self) {
        loop {
            let stop = self.wait();
            if stop.is_none_or(|stop| stop.make_durable) {
                self.make_durable();
            }
            if stop.is_some() {
                break;
            }
        }
    }

    /// Waits until commits have to be made durable, or until the thread has to
    /// stop, in which case there is a `Stop`.
    fn wait(&self) -> Option<Stop> {
        let window = &self.window;
        let mut state = window.state();
        loop {
            if state.stop.is_some() {
                return state.stop;
            }
            let due = match state.oldest {
                Some(oldest) if !state.paused => oldest + window.due_age(),
                _ => {
                    state = window
                        .changed
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                    continue;
                }
            };
            let due = state.retry_at.map_or(due, |retry_at| due.max(retry_at));
            let now = window.now();
            if now >= due {
                return None;
            }
            state = window
                .changed
                .wait_timeout(state, due.saturating_sub(now))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn make_durable(&self) {
        let slot = self.writer();
        let Some(writer) = slot.as_ref() else {
            return;
        };
        // An observer may panic. The thread must go on nevertheless.
        let writer = writer.clone();
        let result = catch_unwind(AssertUnwindSafe(|| {
            writer.make_durable_unless(&self.interrupt)
        }))
        .unwrap_or_else(|_| {
            Err(StorageError::Internal(String::from(
                "making commits durable in the background panicked",
            )))
        });
        let window = &self.window;
        // If it did not work, do not try again at once
        let retry_at = (!matches!(result, Ok(true))).then(|| window.now() + window.due_age());
        if let Err(error) = result {
            window.background_failed(error);
        }
        window.state().retry_at = retry_at;
        // Only now, since `resume` resets the time
        drop(slot);
    }
}

/// The thread that makes commits durable.
#[cfg(feature = "std")]
pub(crate) struct Background {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

#[cfg(feature = "std")]
impl Background {
    pub(crate) fn start(window: Arc<LossWindow>, writer: Writer) -> Result<Self> {
        let shared = Arc::new(Shared {
            window,
            writer: Mutex::new(Some(writer)),
            interrupt: AtomicBool::new(false),
        });
        let thread = std::thread::Builder::new()
            .name("shodh-loss-window".into())
            .spawn({
                let shared = shared.clone();
                move || shared.run()
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// Stop using the database until `resume` is called. Does not wait for write
    /// transactions of the application.
    pub(crate) fn pause(&self, transaction_tracker: &TransactionTracker) {
        self.shared.window.state().paused = true;
        self.interrupt(transaction_tracker);
        *self.shared.writer() = None;
    }

    pub(crate) fn resume(&self, writer: Writer) {
        *self.shared.writer() = Some(writer);
        self.shared.interrupt.store(false, Ordering::Release);
        let mut state = self.shared.window.state();
        state.paused = false;
        state.retry_at = None;
        self.shared.window.changed.notify_all();
    }

    fn interrupt(&self, transaction_tracker: &TransactionTracker) {
        self.shared.interrupt.store(true, Ordering::Release);
        transaction_tracker.wake_waiting_writers();
    }

    /// Stops the thread. Does not wait for write transactions of the
    /// application: with `make_durable`, the thread makes the pending commits
    /// durable before it ends if there is none.
    pub(crate) fn stop(&mut self, transaction_tracker: &TransactionTracker, make_durable: bool) {
        self.shared.window.state().stop = Some(Stop { make_durable });
        self.shared.window.changed.notify_all();
        self.interrupt(transaction_tracker);
        if let Some(thread) = self.thread.take() {
            // Panics are caught in the thread
            let _ = thread.join();
        }
        *self.shared.writer() = None;
        // The database tries itself now, and must not fail because of this
        self.shared.window.state().unreported = None;
    }
}

#[cfg(all(test, feature = "std"))]
mod test {
    use crate::backends::InMemoryBackend;
    use crate::transaction_tracker::TransactionId;
    use crate::{Builder, Durability};
    use core::time::Duration;

    /// Fast writers must not get an error because too many commits are pending.
    #[test]
    fn more_commits_than_can_be_pending() {
        for durability in [None, Some(Durability::None)] {
            let db = Builder::new()
                .set_max_loss_window_with_clock(Duration::from_secs(1), || Duration::ZERO)
                .create_with_backend(InMemoryBackend::new())
                .unwrap();
            let commit = || {
                let mut txn = db.begin_write().unwrap();
                if let Some(durability) = durability {
                    txn.set_durability(durability).unwrap();
                }
                txn.commit().unwrap();
            };
            commit();
            assert_eq!(db.loss_window_status().unwrap().pending_commits, 1);
            // Really making that many commits takes minutes
            let writer = db.writer();
            let ancestor = writer.mem.get_last_durable_transaction_id().unwrap();
            let mut id = u64::MAX;
            while writer
                .transaction_tracker
                .has_non_durable_capacity()
                .unwrap()
            {
                writer
                    .transaction_tracker
                    .register_non_durable_commit(TransactionId::new(id), ancestor)
                    .unwrap();
                id -= 1;
            }
            commit();
            assert_eq!(db.loss_window_status().unwrap().pending_commits, 0);
            commit();
            assert_eq!(db.loss_window_status().unwrap().pending_commits, 1);
        }
    }
}
