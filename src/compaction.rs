//! Compaction in small steps, while the database is in use.
//!
//! Each step is one write transaction and at most one commit. A compaction
//! alternates between two phases:
//!
//! * A **sweep** goes through all tables, including those of the database itself,
//!   which contain the blobs. It moves the pages behind the goal, which is where
//!   the file could end, to free places before it. Pages are copied, never
//!   overwritten, so readers and the previous commit are not affected.
//! * **Settling** releases the pages that the sweep has replaced, and cuts off the
//!   end of the file. Then it decides whether another sweep is worth it.
//!
//! What a step does is limited by the number of pages it reads and copies. The
//! limit by time also stops at a number of pages, which it derives from how long
//! the last commit took.

use crate::db::Database;
use crate::error::CompactionError;
#[cfg_attr(target_has_atomic = "ptr", allow(unused_imports))]
use crate::observer::DatabaseObserver;
use crate::transaction_tracker::TransactionId;
use crate::transactions::WriteTransaction;
use crate::tree_store::{RelocationPosition, RelocationWork, ShrinkPolicy};
use crate::{CommitError, Result, StorageError};
#[cfg(feature = "std")]
use std::time::{Duration, Instant};

/// The limit of [`CompactionHandle::step`], in pages
const DEFAULT_STEP_PAGES: u64 = 1024;
/// More than a step limited by time can use. Bounds the search for free pages.
#[cfg(feature = "std")]
const MAX_STEP_PAGES: u64 = 64 * 1024;
/// Free pages that a sweep leaves for the parents of moved pages and the commit
const RESERVED_PAGES: u64 = 32;
/// It is not worth waiting for readers that keep fewer pages than this
const MIN_PINNED_PAGES: u64 = 64;
/// Commits to settle, in addition to those that release pages of earlier
/// transactions or cut off the end of the file. Each one also replaces a few
/// pages, so there is always something left to release.
const MAX_SETTLE_COMMITS: u32 = 3;
/// How many sweeps in a row may fail to make the file shorter
const MAX_FRUITLESS_SWEEPS: u32 = 3;
const MAX_SWEEPS: u32 = 100;
/// How many times in a row waiting for readers may fail to make the file shorter.
/// If there are always new readers and writers, some pages are always in use.
const MAX_FRUITLESS_WAITS: u32 = 3;
/// The fewest lists of freed pages that a commit processes. A list has up to 400
/// pages.
const MIN_FREED_LISTS: usize = 4;
#[cfg(feature = "std")]
const MAX_FREED_LISTS: usize = 4096;
/// How often [`CompactionHandle::run`] waits a millisecond for readers
#[cfg(feature = "std")]
const MAX_WAITS: u32 = 100;

#[cfg(feature = "std")]
fn now() -> Instant {
    #[cfg(test)]
    if let Some(now) = test::SIMULATED_TIME.get() {
        return now;
    }
    Instant::now()
}

#[cfg(feature = "std")]
fn elapsed_since(start: Instant) -> Duration {
    now().saturating_duration_since(start)
}

/// What prevents a compaction from getting further.
///
/// The work done so far is not lost. Call [`CompactionHandle::step`] again when
/// the cause is gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompactionBlocker {
    /// There is a persistent savepoint. It needs the old pages until it is deleted.
    PersistentSavepoint,
    /// There is a [`Savepoint`](crate::Savepoint). It needs the old pages until it
    /// is dropped.
    EphemeralSavepoint,
    /// A read transaction, or an iterator or value obtained from one, needs the
    /// old pages until it is dropped.
    ReadTransaction {
        /// The transaction whose data it reads
        transaction_id: u64,
    },
    /// A snapshot kept for `begin_read_at` needs the old pages, until enough
    /// later commits have replaced it. Compaction never removes snapshots.
    HistorySnapshot {
        /// The transaction whose data it contains
        transaction_id: u64,
    },
    /// The storage has a fixed capacity and is too full for a commit.
    StorageFull,
}

/// Progress report from a single compaction step.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct CompactionProgress {
    /// Number of pages moved towards the beginning of the file in this step.
    /// Pages that were copied only because they refer to a moved one do not count.
    pub pages_relocated: u64,
    /// Number of pages this step has read to find those that have to be moved
    pub pages_examined: u64,
    /// Whether compaction is complete, so that going on would not make the file
    /// noticeably smaller. While there are always new readers and writers, a few of
    /// the pages that they keep in use remain.
    pub complete: bool,
    /// Why compaction cannot continue for now, if so
    pub blocked: Option<CompactionBlocker>,
}

impl CompactionProgress {
    fn worked(pages_relocated: u64, pages_examined: u64) -> Self {
        Self {
            pages_relocated,
            pages_examined,
            complete: false,
            blocked: None,
        }
    }

    fn blocked(blocker: CompactionBlocker) -> Self {
        Self {
            blocked: Some(blocker),
            ..Self::worked(0, 0)
        }
    }

    fn complete() -> Self {
        Self {
            complete: true,
            ..Self::worked(0, 0)
        }
    }
}

#[derive(Clone, Copy)]
enum Limit {
    Pages(u64),
    #[cfg(feature = "std")]
    Time(Duration),
}

/// The limit of a step that is running
struct StepLimit {
    pages: u64,
    freed_lists: usize,
    #[cfg(feature = "std")]
    time: Option<(Instant, Duration, Option<CommitTime>)>,
}

impl StepLimit {
    /// Whether to stop and commit, given how many pages have been copied
    fn is_reached(&self, copied: u64) -> bool {
        #[cfg(feature = "std")]
        if let Some((start, limit, last_commit)) = &self.time {
            let Some(commit) = last_commit else {
                // Nothing is known about the storage yet
                return copied >= 16 || elapsed_since(*start) >= *limit;
            };
            return elapsed_since(*start).saturating_add(commit.estimate(copied + 1)) >= *limit;
        }
        copied >= self.pages
    }
}

/// How long the last commit took, and how many pages it had to write
#[cfg(feature = "std")]
#[derive(Clone, Copy)]
struct CommitTime {
    duration: Duration,
    pages: u64,
}

#[cfg(feature = "std")]
impl CommitTime {
    /// Never less than the last one, and proportional to the pages beyond that.
    /// The part that does not depend on the pages is not known, so this is too
    /// high for many pages. The steps then grow until it is right.
    fn estimate(&self, pages: u64) -> Duration {
        if pages <= self.pages {
            return self.duration;
        }
        let nanos = self.duration.as_nanos() * u128::from(pages) / u128::from(self.pages.max(1));
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
}

#[derive(Default, PartialEq, Eq)]
enum Phase {
    /// No compaction has begun
    #[default]
    Idle,
    Settle,
    Sweep,
}

/// What is remembered between the steps. It belongs to the database, so that a
/// compaction can go on with another handle.
#[derive(Default)]
pub(crate) struct CompactionState {
    handles: usize,
    phase: Phase,
    /// The last transaction of a step
    last_transaction: Option<TransactionId>,
    relocated: u64,

    // The current sweep
    position: RelocationPosition,
    goal: u64,
    visited: u64,
    max_visited: u64,
    moved: u64,
    /// Whether anything else has begun a write transaction since it started
    disturbed: bool,
    idle_commits: u32,

    // Settling
    settle_commits: u32,
    /// Whether the last commit has cut off a part of the file
    shrinking: bool,
    sweeps: u32,
    /// Whether there was a sweep since the size of the file was last compared
    swept: bool,
    fruitless_sweeps: u32,
    /// The shortest file so far, in pages
    shortest: Option<u64>,
    /// The oldest reader when the compaction was blocked by it
    blocked_by: Option<(TransactionId, CompactionBlocker)>,
    /// The last commit when the compaction was first blocked. All pages replaced
    /// until then can be released once there are only later readers.
    waiting_since: Option<TransactionId>,
    fruitless_waits: u32,

    #[cfg(feature = "std")]
    last_commit: Option<CommitTime>,
    #[cfg(feature = "std")]
    freed_lists: usize,
}

impl CompactionState {
    /// Forgets the compaction, but not how fast the storage is.
    fn reset(&mut self) {
        *self = Self {
            handles: self.handles,
            #[cfg(feature = "std")]
            last_commit: self.last_commit,
            #[cfg(feature = "std")]
            freed_lists: self.freed_lists,
            ..Self::default()
        };
    }

    #[cfg_attr(not(feature = "std"), allow(clippy::unused_self))]
    fn start(&self, limit: Limit) -> StepLimit {
        match limit {
            Limit::Pages(pages) => StepLimit {
                pages: pages.max(1),
                freed_lists: usize::try_from(pages / 8)
                    .unwrap_or(usize::MAX)
                    .saturating_add(MIN_FREED_LISTS),
                #[cfg(feature = "std")]
                time: None,
            },
            #[cfg(feature = "std")]
            Limit::Time(limit) => StepLimit {
                pages: MAX_STEP_PAGES,
                freed_lists: self.freed_lists.max(MIN_FREED_LISTS),
                time: Some((now(), limit, self.last_commit)),
            },
        }
    }

    fn begin_settling(&mut self) {
        self.phase = Phase::Settle;
        self.settle_commits = 0;
        self.shrinking = false;
    }

    fn commit(
        &mut self,
        mut txn: WriteTransaction,
        limit: &StepLimit,
        shrink: ShrinkPolicy,
        pages: u64,
    ) -> Result {
        txn.set_shrink_policy(shrink);
        txn.limit_freed_lists(limit.freed_lists);
        #[cfg(feature = "std")]
        let start = now();
        // Not an ordinary commit, which could push out a history snapshot
        txn.commit_to_reclaim_space()
            .map_err(CommitError::into_storage_error)?;
        #[cfg(feature = "std")]
        {
            self.last_commit = Some(CommitTime {
                duration: elapsed_since(start),
                pages: pages.max(1),
            });
            if let Some((start, limit, _)) = &limit.time {
                let elapsed = elapsed_since(*start);
                let lists = self.freed_lists.max(MIN_FREED_LISTS);
                if elapsed < *limit / 4 {
                    self.freed_lists = (lists * 2).min(MAX_FREED_LISTS);
                } else if elapsed > *limit {
                    self.freed_lists = (lists / 2).max(MIN_FREED_LISTS);
                }
            }
        }
        #[cfg(not(feature = "std"))]
        let _ = (self, pages);
        Ok(())
    }

    fn step(
        &mut self,
        db: &Database,
        txn: WriteTransaction,
        limit: Limit,
    ) -> Result<CompactionProgress> {
        // The time spent waiting for other writers is over
        let limit = self.start(limit);
        // Savepoints can only be created by a write transaction, so there will be
        // none during this step.
        let savepoint = if db.transaction_tracker.any_persistent_savepoint_exists()? {
            Some(CompactionBlocker::PersistentSavepoint)
        } else if db.transaction_tracker.any_savepoint_exists()? {
            Some(CompactionBlocker::EphemeralSavepoint)
        } else {
            None
        };
        if let Some(savepoint) = savepoint {
            txn.abort()?;
            return Ok(CompactionProgress::blocked(savepoint));
        }

        let previous = self.last_transaction.replace(txn.id());
        if previous.map(TransactionId::next).transpose()? != Some(txn.id()) {
            self.disturbed = true;
        }
        match self.phase {
            Phase::Idle => {
                self.begin_settling();
                self.settle(db, txn, &limit)
            }
            Phase::Settle => self.settle(db, txn, &limit),
            Phase::Sweep => self.sweep(db, txn, &limit),
        }
    }

    fn settle(
        &mut self,
        db: &Database,
        txn: WriteTransaction,
        limit: &StepLimit,
    ) -> Result<CompactionProgress> {
        // Commits that are not durable yet also prevent releasing pages, but the
        // next commit makes them durable.
        let non_durable = db.mem.has_pending_non_durable_commit();
        let oldest = db
            .transaction_tracker
            .oldest_live_read_transaction_excluding_nondurable()?;
        if let Some((id, blocker)) = self.blocked_by {
            if oldest == Some(id) && !non_durable {
                // Committing would only make it keep more pages
                txn.abort()?;
                return Ok(CompactionProgress::blocked(blocker));
            }
            self.blocked_by = None;
            self.begin_settling();
        }

        let pending = txn.pending_frees(limit.freed_lists.saturating_add(1))?;
        let backlog = pending.releasable_lists > limit.freed_lists;
        let trailing = db.mem.trailing_free_pages()? > 0;
        let useful = non_durable || pending.releasable_lists > 0 || trailing;
        if backlog
            || (useful && self.settle_commits < MAX_SETTLE_COMMITS)
            || (self.shrinking && trailing)
        {
            let before = db.mem.end_of_pages();
            // Changing the length empties the cache, so wait for the last release
            let shrink = if backlog {
                ShrinkPolicy::Never
            } else {
                self.settle_commits += 1;
                ShrinkPolicy::Maximum
            };
            self.commit(txn, limit, shrink, 1)?;
            self.shrinking = db.mem.end_of_pages() < before;
            return Ok(CompactionProgress::worked(0, 0));
        }

        let end = db.mem.end_of_pages();
        let shorter = self
            .shortest
            .is_none_or(|shortest| end + end / 256 < shortest);
        if shorter {
            self.fruitless_sweeps = 0;
            self.fruitless_waits = 0;
        } else if self.swept {
            self.fruitless_sweeps += 1;
        }
        self.swept = false;
        if let Some(since) = self.waiting_since
            && oldest.is_none_or(|oldest| oldest >= since)
        {
            // Everything that was waited for has been released, so begin again
            self.waiting_since = None;
            self.sweeps = 0;
            self.fruitless_sweeps = 0;
            if !shorter {
                self.fruitless_waits += 1;
            }
        }
        self.shortest = Some(self.shortest.map_or(end, |shortest| shortest.min(end)));

        let allocated = db.mem.count_allocated_pages()?;
        let goal = allocated + allocated / 128 + RESERVED_PAGES;
        let hopeless = self.fruitless_waits >= MAX_FRUITLESS_WAITS;
        let pinned = oldest.filter(|_| pending.pinned_pages >= MIN_PINNED_PAGES && !hopeless);
        let sweep_again = pinned.is_none()
            && (self.moved > 0 || self.disturbed)
            && self.fruitless_sweeps < MAX_FRUITLESS_SWEEPS
            && self.sweeps < MAX_SWEEPS;
        if end > goal && !hopeless && (self.sweeps == 0 || sweep_again) {
            self.phase = Phase::Sweep;
            self.position = RelocationPosition::default();
            self.goal = goal;
            self.visited = 0;
            self.max_visited = end.saturating_mul(4).saturating_add(1000);
            self.moved = 0;
            self.disturbed = false;
            self.idle_commits = 0;
            self.sweeps += 1;
            self.swept = true;
            return self.sweep(db, txn, limit);
        }

        if let Some(id) = pinned {
            let transaction_id = id.raw_id();
            let blocker = if txn.has_history_snapshot(id)? {
                CompactionBlocker::HistorySnapshot { transaction_id }
            } else {
                CompactionBlocker::ReadTransaction { transaction_id }
            };
            self.blocked_by = Some((id, blocker));
            if self.waiting_since.is_none() {
                self.waiting_since = Some(db.mem.get_last_committed_transaction_id()?);
            }
            txn.abort()?;
            return Ok(CompactionProgress::blocked(blocker));
        }
        txn.abort()?;
        Ok(CompactionProgress::complete())
    }

    fn sweep(
        &mut self,
        db: &Database,
        txn: WriteTransaction,
        limit: &StepLimit,
    ) -> Result<CompactionProgress> {
        let wanted = limit.pages.saturating_mul(2).min(1 << 20) + 2 * RESERVED_PAGES;
        let free = db.mem.free_pages_up_to(wanted)?;
        // The commit also has to write a list of the replaced pages
        let mut room = free.saturating_sub(RESERVED_PAGES + free / 32);
        if let Some(unreserved) = db.mem.unreserved_pages()? {
            // If a reader keeps the replaced pages in use, there must still be room
            // to delete something from a full storage
            room = room.min(unreserved);
        }
        if room < RESERVED_PAGES && self.idle_commits < MAX_SETTLE_COMMITS {
            // The pages that the last step has replaced may be enough
            if txn.pending_frees(1)?.releasable_lists > 0 {
                self.idle_commits += 1;
                self.commit(txn, limit, ShrinkPolicy::Never, 1)?;
                return Ok(CompactionProgress::worked(0, 0));
            }
        }
        if room == 0 {
            // Readers keep the replaced pages, or writers have used the free ones
            txn.abort()?;
            self.begin_settling();
            return Ok(CompactionProgress::worked(0, 0));
        }

        let stop = |copied| limit.is_reached(copied);
        let mut work = RelocationWork::new(self.goal, limit.pages, room, &stop);
        let finished = txn.relocate_some(&mut self.position, &mut work)?;
        let progress = CompactionProgress::worked(work.relocated(), work.examined());
        if work.copied() > 0 {
            self.idle_commits = 0;
            // The end of the file is cut off when settling
            self.commit(txn, limit, ShrinkPolicy::Never, work.copied())?;
        } else {
            // Nothing has changed, so there is nothing to sync
            txn.abort()?;
        }
        self.moved += work.relocated();
        self.relocated += work.relocated();
        self.visited += work.examined() + work.copied();
        if finished || self.visited > self.max_visited {
            self.begin_settling();
        }
        Ok(progress)
    }
}

/// Handle for compacting a database in small steps while it is in use.
///
/// Created by [`Database::start_compaction()`]. Each step is a write transaction:
/// reading goes on meanwhile, and other writers wait for at most one step, since
/// the next one lets those that are waiting go first. (On `no_std`, waiting
/// writers get [`StorageError::LockTimeout`] instead, so call the steps between
/// write transactions.)
///
/// ```no_run
/// # use shodh_redb::Database;
/// # use std::time::Duration;
/// # let db = Database::create("my.db").unwrap();
/// let compaction = db.start_compaction().unwrap();
/// loop {
///     let progress = compaction.step_for(Duration::from_millis(20)).unwrap();
///     if progress.complete {
///         break;
///     }
///     if let Some(blocker) = progress.blocked {
///         println!("try again later: {blocker:?}");
///         break;
///     }
///     // Other work
/// }
/// ```
///
/// # What a step can take
///
/// The limit covers searching, copying, committing and syncing. Neither the size
/// of the database nor the number of its tables matters. In addition to the limit
/// a step can take:
///
/// * The time for one page and the pages on the path to it. A page is as large as
///   the largest value in it, and blobs are stored in chunks. Every step does at
///   least this much, however low the limit is.
/// * One commit, if it is slower than the previous one. The limit by time reserves
///   as much as the last commit took. **How long the storage takes for a sync
///   cannot be limited**: an SD card can pause for a second at any time.
/// * Writing what earlier commits with [`Durability::None`](crate::Durability::None)
///   have left in the cache, which every durable commit has to do.
/// * In the first step after opening the database, or after a commit with quick
///   repair, deleting the saved allocator state, which has about 1 page for 100 MB.
///
/// Like any commit without quick repair, a step makes a full repair necessary
/// after a crash. A power cut loses nothing.
///
/// # What keeps old pages in use
///
/// A page can only be released when nothing reads it anymore. Compaction works
/// while there are read transactions, but the file only becomes smaller when those
/// that began before have ended. The snapshots of
/// [`Builder::set_history_retention`](crate::Builder::set_history_retention) count
/// as readers. With savepoints, nothing is moved at all. In each case, a step
/// reports it as [`CompactionProgress::blocked`], and does not write anything
/// until that has changed.
///
/// The position is stored in the [`Database`], so it does not matter if a handle is
/// dropped and another one continues. While there is a handle, writers use the
/// free pages at the beginning of the file first.
pub struct CompactionHandle<'db> {
    db: &'db Database,
}

impl<'db> CompactionHandle<'db> {
    pub(crate) fn new(db: &'db Database) -> Self {
        let mut state = db.compaction.lock();
        state.handles += 1;
        db.mem.set_prefer_low_pages(true);
        drop(state);
        Self { db }
    }

    /// Performs one compaction step of up to 1024 pages (4 MiB). See
    /// [`step_pages`](Self::step_pages).
    ///
    /// A loop that calls this until [`CompactionProgress::complete`] must also look
    /// at [`CompactionProgress::blocked`]. Otherwise it does not end as long as there
    /// is a savepoint or a reader in the way.
    pub fn step(&self) -> core::result::Result<CompactionProgress, CompactionError> {
        self.step_with(Limit::Pages(DEFAULT_STEP_PAGES))
    }

    /// Performs one compaction step that reads and copies up to `max_pages` pages
    /// of 4 KiB. A larger page counts as several.
    ///
    /// The commit writes some more pages: up to about 20 and 1 for every 100 that
    /// were copied. If the copied pages do not fit into the part of the cache that
    /// is for writing, most of them are written twice, as in any transaction. The
    /// commit also releases pages that earlier transactions have replaced, up to
    /// 100 for every one of `max_pages` and 3200 more, without reading or writing
    /// them.
    ///
    /// Unlike [`step_for`](Self::step_for), this does not need a clock. To limit
    /// the time without one, measure how long a step of a few pages takes on
    /// the device.
    ///
    /// Calling this when compaction is complete begins another one.
    pub fn step_pages(
        &self,
        max_pages: u64,
    ) -> core::result::Result<CompactionProgress, CompactionError> {
        self.step_with(Limit::Pages(max_pages))
    }

    /// Performs one compaction step that takes about `max_duration`, from when the
    /// other writers have finished until it is committed and synced.
    ///
    /// See [`CompactionHandle`] for what can make it take longer. The first steps
    /// are shorter, until it is known how fast the storage is.
    ///
    /// Calling this when compaction is complete begins another one.
    #[cfg(feature = "std")]
    pub fn step_for(
        &self,
        max_duration: Duration,
    ) -> core::result::Result<CompactionProgress, CompactionError> {
        self.step_with(Limit::Time(max_duration))
    }

    fn step_with(&self, limit: Limit) -> core::result::Result<CompactionProgress, CompactionError> {
        let db = self.db;
        let txn = db
            .start_compaction_step()
            .map_err(|e| e.into_storage_error())?;
        // Steps have the write lock, so this does not wait for another one
        let mut state = db.compaction.lock();
        let result = state.step(db, txn, limit);
        let relocated = state.relocated;
        if !matches!(
            result,
            Ok(CompactionProgress {
                complete: false,
                ..
            })
        ) {
            state.reset();
        }
        drop(state);
        let progress = match result {
            // The storage has a fixed capacity, and writers needed the space. The
            // transaction was rolled back.
            Err(StorageError::OutOfSpace) if !db.mem.storage_failure() => {
                CompactionProgress::blocked(CompactionBlocker::StorageFull)
            }
            result => result?,
        };

        #[cfg(feature = "metrics")]
        db.db_metrics
            .compaction_pages_relocated
            .fetch_add(progress.pages_relocated, portable_atomic::Ordering::Relaxed);
        db.observer.on_compaction_step(&progress);
        if progress.complete {
            db.observer.on_compaction_complete(relocated);
        }
        Ok(progress)
    }

    /// Runs steps until compaction is complete or cannot get further, and returns
    /// how many there were.
    ///
    /// If read transactions are in the way, this waits for them for up to 0.1
    /// seconds altogether (on `no_std`, not at all) and then returns. The file is
    /// then larger than it could be. Use [`step`](Self::step) to find out.
    ///
    /// Fails if there is a savepoint.
    pub fn run(&self) -> core::result::Result<u64, CompactionError> {
        let mut steps = 0u64;
        #[cfg(feature = "std")]
        let mut waits = 0;
        loop {
            let progress = self.step()?;
            if progress.complete {
                return Ok(steps);
            }
            match progress.blocked {
                None => steps += 1,
                Some(CompactionBlocker::PersistentSavepoint) => {
                    return Err(CompactionError::PersistentSavepointExists);
                }
                Some(CompactionBlocker::EphemeralSavepoint) => {
                    return Err(CompactionError::EphemeralSavepointExists);
                }
                #[cfg(feature = "std")]
                Some(CompactionBlocker::ReadTransaction { .. }) if waits < MAX_WAITS => {
                    waits += 1;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Some(_) => return Ok(steps),
            }
        }
    }
}

impl Drop for CompactionHandle<'_> {
    fn drop(&mut self) {
        let mut state = self.db.compaction.lock();
        state.handles = state.handles.saturating_sub(1);
        if state.handles == 0 {
            self.db.mem.set_prefer_low_pages(false);
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod test {
    use crate::backends::InMemoryBackend;
    use crate::{BackendError, Builder, ReadableTableMetadata, StorageBackend, TableDefinition};
    use crate::{ReadableDatabase, ReadableTable};
    use std::cell::Cell;
    use std::time::{Duration, Instant};
    use std::vec::Vec;

    std::thread_local! {
        /// If set, the time in this thread, which only the storage lets pass. So the
        /// result does not depend on what else the computer does.
        pub(super) static SIMULATED_TIME: Cell<Option<Instant>> = const { Cell::new(None) };
    }

    fn pass_time(micros: u64) {
        if let Some(now) = SIMULATED_TIME.get() {
            SIMULATED_TIME.set(Some(now + Duration::from_micros(micros)));
        }
    }

    const READ: u64 = 100;
    const WRITE: u64 = 300;
    const SYNC: u64 = 3_000;

    #[derive(Debug)]
    struct Slow(InMemoryBackend);

    impl StorageBackend for Slow {
        fn len(&self) -> Result<u64, BackendError> {
            self.0.len()
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
            pass_time(READ);
            self.0.read(offset, out)
        }

        fn set_len(&self, len: u64) -> Result<(), BackendError> {
            self.0.set_len(len)
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            pass_time(SYNC);
            self.0.sync_data()
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
            pass_time(WRITE);
            self.0.write(offset, data)
        }
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn a_step_ends_in_time() {
        const ITEMS: TableDefinition<u64, &[u8]> = TableDefinition::new("items");
        let db = Builder::new()
            .set_cache_size(256 * 1024)
            .create_with_backend(Slow(InMemoryBackend::new()))
            .unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(ITEMS).unwrap();
            for key in 0..2_000 {
                table.insert(key, [key as u8; 3000].as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
        let txn = db.begin_write().unwrap();
        // 500 items remain, and each has its own page
        let mut table = txn.open_table(ITEMS).unwrap();
        table.retain(|key, _| key % 4 == 0).unwrap();
        drop(table);
        txn.commit().unwrap();

        for limit in [20, 100].map(Duration::from_millis) {
            let compaction = db.start_compaction().unwrap();
            SIMULATED_TIME.set(Some(Instant::now()));
            let mut durations = Vec::new();
            let mut relocated = 0;
            loop {
                let start = SIMULATED_TIME.get().unwrap();
                let progress = compaction.step_for(limit).unwrap();
                durations.push(SIMULATED_TIME.get().unwrap() - start);
                relocated += progress.pages_relocated;
                if progress.complete {
                    break;
                }
            }
            SIMULATED_TIME.set(None);
            let longest = durations.iter().max().unwrap();
            let total: Duration = durations.iter().sum();
            std::println!(
                "{limit:?}: {relocated} pages in {} steps, longest {longest:?}, total {total:?}",
                durations.len()
            );
            // A commit can need a little more than the previous one
            assert!(*longest <= limit * 5 / 4, "{limit:?}: {durations:?}");
            if limit == Duration::from_millis(20) {
                assert!(relocated > 300, "{relocated}");
                // The time is used, and all at once would take several times as long
                assert!(total > limit * 10, "{total:?}");
                assert!(total > limit * durations.len() as u32 / 2, "{durations:?}");
            }

            // Make it sparse again for the next limit
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(ITEMS).unwrap();
                for key in 2_000..4_000 {
                    table.insert(key, [1; 3000].as_slice()).unwrap();
                }
                for key in (0..2_000).step_by(4) {
                    let value = table.remove(key).unwrap().unwrap().value().to_vec();
                    table.insert(key, value.as_slice()).unwrap();
                }
            }
            txn.commit().unwrap();
            let txn = db.begin_write().unwrap();
            txn.open_table(ITEMS)
                .unwrap()
                .retain(|key, _| key < 2_000)
                .unwrap();
            txn.commit().unwrap();
        }
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(ITEMS).unwrap();
        assert_eq!(table.len().unwrap(), 500);
        for entry in table.iter().unwrap() {
            let (key, value) = entry.unwrap();
            assert!(value.value() == [key.value() as u8; 3000]);
        }
    }
}
