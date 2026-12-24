//! Commits within a loss window become durable in time, also when no more follow,
//! and a power cut only undoes the newest ones.
#![cfg(all(feature = "std", not(target_os = "wasi")))]

#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BackendError, Builder, CommitInfo, Database, DatabaseObserver, Durability, LossWindowStatus,
    ReadableDatabase, ReadableTable, StorageBackend, TableDefinition, TableError, WriteBatch,
};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

/// Every commit adds the next number, together with a value that depends on it.
const LOG: TableDefinition<u64, &[u8]> = TableDefinition::new("log");

const fn ms(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

#[derive(Clone, Copy)]
struct Operation {
    begin: Instant,
    end: Instant,
    sync: bool,
}

#[derive(Default)]
struct Timing {
    /// Those of the disk, in the same order
    operations: Vec<Operation>,
    unsynced_bytes: u64,
    resizes: usize,
}

/// A disk that records when operations took place, and on which syncing takes
/// time or fails.
#[derive(Clone)]
struct TimedDisk {
    disk: Disk,
    timing: Arc<Mutex<Timing>>,
    sync_time: Duration,
    sync_time_per_megabyte: Duration,
    /// Some syncs take longer, so that one that began later can end first
    uneven_syncs: bool,
    fail_syncs: Arc<AtomicBool>,
}

impl std::fmt::Debug for TimedDisk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimedDisk").finish_non_exhaustive()
    }
}

impl TimedDisk {
    fn new(sync_time: Duration) -> Self {
        Self {
            disk: Disk::new(vec![]),
            timing: Arc::default(),
            sync_time,
            sync_time_per_megabyte: Duration::ZERO,
            uneven_syncs: false,
            fail_syncs: Arc::default(),
        }
    }

    fn operations(&self) -> Vec<Operation> {
        self.timing.lock().unwrap().operations.clone()
    }

    fn syncs(&self) -> usize {
        self.operations().iter().filter(|op| op.sync).count()
    }

    /// The number of commits that survive if all that is not synced is lost.
    fn durable_commits(&self) -> u64 {
        survivors(self.disk.after_power_cut(Loss::Everything))
    }

    fn record(
        &self,
        run: impl FnOnce(&Disk) -> Result<(), BackendError>,
        update: impl FnOnce(&mut Timing),
    ) -> Result<(), BackendError> {
        let mut timing = self.timing.lock().unwrap();
        let begin = Instant::now();
        run(&self.disk)?;
        update(&mut timing);
        timing.operations.push(Operation {
            begin,
            end: Instant::now(),
            sync: false,
        });
        assert_eq!(timing.operations.len(), self.disk.operations());
        Ok(())
    }
}

impl StorageBackend for TimedDisk {
    fn len(&self) -> Result<u64, BackendError> {
        self.disk.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.disk.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.record(|disk| disk.set_len(len), |timing| timing.resizes += 1)
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.record(
            |disk| disk.write(offset, data),
            |timing| timing.unsynced_bytes += data.len() as u64,
        )
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        if self.fail_syncs.load(Ordering::SeqCst) {
            return Err(io::Error::other("the sync has failed").into());
        }
        // It covers what was written before it began, but is not done until it ends
        let mut index = 0;
        let mut time = self.sync_time;
        self.record(
            |disk| disk.sync_data(),
            |timing| {
                index = timing.operations.len();
                let bytes = std::mem::take(&mut timing.unsynced_bytes);
                time += self
                    .sync_time_per_megabyte
                    .mul_f64(bytes as f64 / 1024.0 / 1024.0);
                if self.uneven_syncs && index % 3 == 0 {
                    time *= 4;
                }
            },
        )?;
        thread::sleep(time);
        let operation = &mut self.timing.lock().unwrap().operations[index];
        operation.sync = true;
        operation.end = Instant::now();
        Ok(())
    }
}

fn builder() -> Builder {
    let mut builder = Builder::new();
    builder.set_cache_size(1024 * 1024);
    builder.set_region_size(4 * 1024 * 1024);
    builder
}

fn open(disk: &TimedDisk, window: Duration) -> Database {
    builder()
        .set_max_loss_window(window)
        .create_with_backend(disk.clone())
        .unwrap()
}

fn value(number: u64) -> Vec<u8> {
    vec![(number * 37 % 251) as u8; 20 + (number % 90) as usize]
}

/// Adds the next number to the log, which is only right if this transaction sees
/// all commits before it.
fn append(txn: &shodh_redb::WriteTransaction) -> u64 {
    let mut log = txn.open_table(LOG).unwrap();
    let number = log.last().unwrap().map_or(0, |(key, _)| key.value() + 1);
    log.insert(number, value(number).as_slice()).unwrap();
    number
}

fn commit(db: &Database) -> u64 {
    let txn = db.begin_write().unwrap();
    let number = append(&txn);
    txn.commit().unwrap();
    number
}

/// Opens what a power cut has left, and returns how many commits it contains.
/// Panics if that is not the state after some commit.
fn survivors(image: Vec<u8>) -> u64 {
    let mut db = builder().create_with_backend(Disk::new(image)).unwrap();
    let mut count = 0;
    {
        let txn = db.begin_read().unwrap();
        match txn.open_table(LOG) {
            Err(TableError::TableDoesNotExist(_)) => {}
            log => {
                for entry in log.unwrap().iter().unwrap() {
                    let (key, data) = entry.unwrap();
                    assert_eq!(key.value(), count, "a commit is missing before a later one");
                    assert_eq!(data.value(), value(count));
                    count += 1;
                }
            }
        }
    }
    assert!(db.check_integrity().unwrap());
    count
}

/// Commits, and begins another transaction before that commit is durable. Returns
/// the number of the commit.
fn begin_while_pending(db: &Database) -> (shodh_redb::WriteTransaction, u64) {
    loop {
        let number = commit(db);
        let txn = db.begin_write().unwrap();
        // The background thread may have been faster
        if status(db).pending_commits == 1 {
            return (txn, number);
        }
        txn.abort().unwrap();
    }
}

fn status(db: &Database) -> LossWindowStatus {
    db.loss_window_status().unwrap()
}

/// Waits without doing anything with the database that could make it sync.
fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let begin = Instant::now();
    while !done() {
        assert!(begin.elapsed() < Duration::from_secs(60), "{what}");
        thread::sleep(ms(2));
    }
}

/// Fails if `f` hangs, instead of never finishing.
fn finishes<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> thread::Result<T> {
    let (sender, receiver) = mpsc::channel();
    let thread = thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let _ = sender.send(());
        result
    });
    receiver
        .recv_timeout(Duration::from_secs(60))
        .expect("hangs");
    thread.join().unwrap()
}

#[test]
fn commits_become_durable_when_writes_stop() {
    let window = ms(500);
    let disk = TimedDisk::new(ms(5));
    let db = open(&disk, window);
    for _ in 0..3 {
        let before = disk.durable_commits();
        for _ in 0..10 {
            commit(&db);
        }
        // On a slow machine, the first ones may have been durable before
        let last_returned = Instant::now();
        wait_until("not durable", || status(&db).pending_commits == 0);

        assert_eq!(disk.durable_commits(), before + 10);
        let status = status(&db);
        let durable = disk.operations().iter().rfind(|op| op.sync).unwrap().end;
        // A machine that is too slow may exceed the window, but not unnoticed
        assert!(durable.saturating_duration_since(last_returned) <= window.max(status.longest));
        assert_eq!(status.times_exceeded > 0, status.longest > window);
        assert!(status.oldest_pending.is_none());

        // Nothing happens while there is nothing to do
        let operations = disk.disk.operations();
        thread::sleep(window * 3);
        assert_eq!(disk.disk.operations(), operations);
    }
    // A transaction that changes nothing is nothing to do either
    let operations = disk.disk.operations();
    db.begin_write().unwrap().abort().unwrap();
    assert!(!db.make_durable().unwrap());
    thread::sleep(window);
    assert_eq!(disk.disk.operations(), operations);
}

#[test]
fn power_cuts_only_undo_the_newest_commits() {
    struct Commit {
        number: u64,
        durable: bool,
        returned: Instant,
    }

    let window = ms(300);
    let mut disk = TimedDisk::new(ms(15));
    disk.uneven_syncs = true;
    let db = open(&disk, window);
    let commits = Mutex::new(vec![]);
    let begin = Instant::now();
    thread::scope(|s| {
        for writer in 0..4u64 {
            let (db, commits) = (&db, &commits);
            s.spawn(move || {
                let mut i = writer * 13;
                while begin.elapsed() < ms(3000) {
                    i += 1;
                    let mut txn = db.begin_write().unwrap();
                    let durable = i % 23 == 0;
                    if durable {
                        txn.set_durability(Durability::Immediate).unwrap();
                    } else if i % 5 == 0 {
                        txn.set_durability(Durability::None).unwrap();
                    }
                    let number = append(&txn);
                    if i % 61 == 0 {
                        // Keeps others waiting, including the background thread
                        thread::sleep(window / 4);
                    }
                    if i % 7 == 0 {
                        txn.abort().unwrap();
                        continue;
                    }
                    txn.commit().unwrap();
                    commits.lock().unwrap().push(Commit {
                        number,
                        durable,
                        returned: Instant::now(),
                    });
                    // Sometimes there is a pause
                    let pause = if i % 50 == 0 { window } else { ms(i % 9) };
                    thread::sleep(pause);
                }
            });
        }
        s.spawn(|| {
            while begin.elapsed() < ms(3000) {
                let txn = db.begin_read().unwrap();
                thread::sleep(ms(20));
                drop(txn);
            }
        });
    });
    wait_until("not durable", || status(&db).pending_commits == 0);
    let end = Instant::now();
    let status = status(&db);
    let mut commits = commits.into_inner().unwrap();
    commits.sort_unstable_by_key(|commit| commit.number);
    assert!(commits.len() > 50);
    for (i, commit) in commits.iter().enumerate() {
        assert_eq!(commit.number, i as u64);
    }
    // The longest that a commit can have been volatile without breaking the
    // promise. If the machine was too slow, the database must have reported it.
    assert_eq!(status.times_exceeded > 0, status.longest > window);
    let allowed = window.max(status.longest);

    let operations = disk.operations();
    let mut positions: Vec<usize> = (0..=operations.len())
        .step_by((operations.len() / 100).max(1))
        .collect();
    for (i, operation) in operations.iter().enumerate() {
        if operation.sync {
            positions.extend([i, i + 1]);
        }
    }
    positions.sort_unstable();
    positions.dedup();
    let mut cuts = disk.disk.power_cuts();
    let mut undone = 0;
    for &position in &positions {
        cuts.advance_to(position);
        // What was not synced here can be lost until one of the next syncs is
        // done. That is not always the one that began first.
        let time = operations[position..]
            .iter()
            .filter(|op| op.sync)
            .map(|op| op.end)
            .min()
            .unwrap_or(end);
        let required = commits
            .iter()
            .filter(|commit| {
                let allowed = if commit.durable {
                    Duration::ZERO
                } else {
                    allowed
                };
                commit.returned + allowed < time
            })
            .map(|commit| commit.number + 1)
            .max()
            .unwrap_or(0);
        let returned = commits
            .iter()
            .filter(|commit| commit.returned < time)
            .count() as u64;
        for loss in [Loss::Everything, Loss::Random(position as u64)] {
            let survivors = survivors(cuts.image(loss));
            assert!(
                survivors >= required,
                "{survivors} of {required} survived a cut after {position} operations, {loss:?}"
            );
            undone += returned.saturating_sub(survivors);
        }
    }
    // Otherwise, this tests nothing
    assert!(undone > 0);
    println!(
        "{} commits, {} syncs, {} cuts, longest {:?}, exceeded {}",
        commits.len(),
        disk.syncs(),
        positions.len() * 2,
        status.longest,
        status.times_exceeded
    );
}

#[test]
fn saves_syncs() {
    let count = 400;
    let write = |db: &Database| {
        for _ in 0..count {
            commit(db);
            thread::sleep(ms(2));
        }
    };

    let every_commit = TimedDisk::new(Duration::ZERO);
    let db = builder().create_with_backend(every_commit.clone()).unwrap();
    let before = every_commit.syncs();
    write(&db);
    let every_commit = every_commit.syncs() - before;
    assert!(every_commit >= count);

    let window = ms(500);
    let disk = TimedDisk::new(Duration::ZERO);
    let db = open(&disk, window);
    let before = disk.syncs();
    let resizes = disk.timing.lock().unwrap().resizes;
    let begin = Instant::now();
    write(&db);
    wait_until("not durable", || status(&db).pending_commits == 0);
    let time = begin.elapsed();
    let with_window = disk.syncs() - before;
    let resizes = disk.timing.lock().unwrap().resizes - resizes;
    println!("{count} commits in {time:?}: {every_commit} syncs, {with_window} with a window");
    // At most two for every half of the window, and those for a longer file
    let most = 2 * (time.div_duration_f64(window / 2).ceil() as usize) + resizes;
    assert!(with_window <= most, "{with_window} > {most}");
    assert_eq!(disk.durable_commits(), count as u64);
}

#[test]
fn writers_continue_during_most_of_the_sync() {
    let mut disk = TimedDisk::new(Duration::ZERO);
    disk.sync_time_per_megabyte = ms(500);
    // Not due during this test, so that no commit has to sync
    let db = open(&disk, Duration::from_secs(3600));
    let mut first_operation = 0;
    for durability in [
        // So that the file does not have to grow, which needs a sync
        Durability::Immediate,
        Durability::Immediate,
        Durability::Immediate,
        Durability::None,
    ] {
        first_operation = disk.operations().len();
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(durability).unwrap();
        {
            let mut table = txn
                .open_table(TableDefinition::<u64, &[u8]>::new("large"))
                .unwrap();
            for i in 0..1000 {
                table.insert(i, [7; 3000].as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
    }
    let mut commits = vec![];
    thread::scope(|s| {
        let sync = s.spawn(|| assert!(db.make_durable().unwrap()));
        while !sync.is_finished() {
            let begin = Instant::now();
            commit(&db);
            commits.push((begin, Instant::now()));
            thread::sleep(ms(5));
        }
    });
    let long_syncs: Vec<_> = disk
        .operations()
        .into_iter()
        .skip(first_operation)
        .filter(|op| op.sync && op.end - op.begin > ms(300))
        .collect();
    assert!(!long_syncs.is_empty());
    let during = commits
        .iter()
        .filter(|(begin, end)| {
            long_syncs
                .iter()
                .any(|sync| sync.begin < *begin && *end < sync.end)
        })
        .count();
    assert!(during > 0, "all writers were blocked");
}

/// Everything about times, with a clock that only moves when told to.
#[test]
fn times_with_the_clock_of_the_application() {
    static NOW: AtomicU64 = AtomicU64::new(5000);
    fn clock() -> Duration {
        ms(NOW.load(Ordering::SeqCst))
    }
    let sleep = |ms| NOW.fetch_add(ms, Ordering::SeqCst);

    let disk = TimedDisk::new(Duration::ZERO);
    let db = builder()
        .set_max_loss_window_with_clock(ms(1000), clock)
        .create_with_backend(disk.clone())
        .unwrap();
    assert!(!db.is_durability_due());
    sleep(100_000);
    assert!(!db.is_durability_due());

    let syncs = disk.syncs();
    commit(&db);
    sleep(400);
    commit(&db);
    sleep(99);
    assert!(!db.is_durability_due());
    let now = status(&db);
    assert_eq!(now.window, ms(1000));
    assert_eq!(now.pending_commits, 2);
    assert_eq!(now.oldest_pending, Some(ms(499)));
    assert_eq!(disk.durable_commits(), 0);
    sleep(1);
    assert!(db.is_durability_due());
    assert_eq!(disk.syncs(), syncs);
    assert!(db.make_durable().unwrap());
    assert!(!db.is_durability_due());
    assert_eq!(disk.durable_commits(), 2);
    let syncs = disk.syncs();
    assert!(!db.make_durable().unwrap());
    assert_eq!(disk.syncs(), syncs);
    assert_eq!(status(&db).longest, ms(500));

    // Without being asked, a commit that is due is durable
    commit(&db);
    sleep(499);
    commit(&db);
    assert_eq!(disk.durable_commits(), 2);
    sleep(1);
    commit(&db);
    assert_eq!(disk.durable_commits(), 5);
    assert_eq!(status(&db).times_exceeded, 0);

    // A transaction that is open for too long
    commit(&db);
    let txn = db.begin_write().unwrap();
    append(&txn);
    sleep(1000);
    assert_eq!(status(&db).times_exceeded, 0);
    sleep(1);
    assert_eq!(status(&db).times_exceeded, 1);
    sleep(500);
    txn.commit().unwrap();
    assert_eq!(disk.durable_commits(), 7);
    let now = status(&db);
    assert_eq!(now.times_exceeded, 1);
    assert_eq!(now.longest, ms(1501));
    assert_eq!(now.pending_commits, 0);
}

#[test]
fn commits_that_are_still_durable_at_once() {
    fn clock() -> Duration {
        Duration::ZERO
    }
    let disk = TimedDisk::new(Duration::ZERO);
    let db = builder()
        .set_max_loss_window_with_clock(ms(1000), clock)
        .create_with_backend(disk.clone())
        .unwrap();
    let check = |durable: bool, change: &dyn Fn(&mut shodh_redb::WriteTransaction)| {
        commit(&db);
        let before = disk.durable_commits();
        let mut txn = db.begin_write().unwrap();
        change(&mut txn);
        let number = append(&txn);
        txn.commit().unwrap();
        let expected = if durable { number + 1 } else { before };
        assert_eq!(disk.durable_commits(), expected);
        assert_eq!(status(&db).pending_commits == 0, durable);
    };
    check(false, &|_| {});
    check(false, &|txn| txn.set_durability(Durability::None).unwrap());
    check(true, &|txn| {
        txn.set_durability(Durability::Immediate).unwrap();
    });
    check(true, &|txn| txn.set_two_phase_commit(true));
    check(true, &|txn| txn.set_quick_repair(true));
    check(true, &|txn| {
        txn.persistent_savepoint().unwrap();
    });
    check(true, &|txn| {
        let id = txn.list_persistent_savepoints().unwrap().next().unwrap();
        assert!(txn.delete_persistent_savepoint(id).unwrap());
    });
    // As before, this is refused after giving up durability
    let mut txn = db.begin_write().unwrap();
    txn.set_durability(Durability::None).unwrap();
    assert!(txn.persistent_savepoint().is_err());
    txn.abort().unwrap();

    commit(&db);
    db.submit_write_batch(WriteBatch::new(|txn| {
        append(txn);
        Ok(())
    }))
    .unwrap();
    assert_eq!(status(&db).pending_commits, 0);
    let count = commit(&db);
    assert_eq!(disk.durable_commits(), count);
}

/// Savepoints that are not persistent, and that newer commits are based on.
#[test]
fn restoring_a_savepoint_within_the_window() {
    let disk = TimedDisk::new(Duration::ZERO);
    let db = open(&disk, ms(100));
    commit(&db);
    let txn = db.begin_write().unwrap();
    let savepoint = txn.ephemeral_savepoint().unwrap();
    append(&txn);
    txn.commit().unwrap();
    commit(&db);
    wait_until("not durable", || status(&db).pending_commits == 0);
    assert_eq!(disk.durable_commits(), 3);
    let mut txn = db.begin_write().unwrap();
    txn.restore_savepoint(&savepoint).unwrap();
    txn.commit().unwrap();
    wait_until("not durable", || status(&db).pending_commits == 0);
    assert_eq!(disk.durable_commits(), 1);
}

#[test]
fn a_write_transaction_that_stays_open() {
    let window = ms(100);
    for commits in [false, true] {
        let disk = TimedDisk::new(Duration::ZERO);
        let db = open(&disk, window);
        let (txn, number) = begin_while_pending(&db);
        append(&txn);
        thread::sleep(window * 3);
        assert_eq!(disk.durable_commits(), number);
        let now = status(&db);
        assert!(now.times_exceeded > 0);
        assert!(now.oldest_pending.unwrap() > window);
        if commits {
            // Does not wait for the background thread
            txn.commit().unwrap();
            assert_eq!(disk.durable_commits(), number + 2);
        } else {
            txn.abort().unwrap();
            wait_until("not durable", || status(&db).pending_commits == 0);
            assert_eq!(disk.durable_commits(), number + 1);
        }
        assert_eq!(status(&db).times_exceeded, now.times_exceeded);
        assert!(status(&db).longest > window);
    }
}

#[test]
fn exclusive_operations() {
    finishes(|| {
        let window = ms(60);
        let disk = TimedDisk::new(ms(1));
        let mut db = open(&disk, window);
        for round in 0..20u64 {
            let count = commit(&db) + 1;
            // While the thread waits, is about to sync, or syncs
            thread::sleep(ms(round * 3));
            if round % 2 == 0 {
                assert!(db.check_integrity().unwrap());
            } else {
                db.compact().unwrap();
            }
            assert_eq!(disk.durable_commits(), count);
            assert_eq!(status(&db).pending_commits, 0);
        }

        // The thread waits for this transaction, which must not block the check
        let (txn, number) = begin_while_pending(&db);
        thread::sleep(window * 2);
        assert!(db.check_integrity().is_err());
        assert_eq!(status(&db).pending_commits, 1);
        txn.abort().unwrap();
        wait_until("not durable", || status(&db).pending_commits == 0);
        assert_eq!(disk.durable_commits(), number + 1);
    })
    .unwrap();
}

#[test]
fn failing_syncs_are_reported() {
    let disk = TimedDisk::new(Duration::ZERO);
    let db = open(&disk, ms(100));
    commit(&db);
    wait_until("not durable", || status(&db).pending_commits == 0);
    disk.fail_syncs.store(true, Ordering::SeqCst);
    commit(&db);
    wait_until("no error", || status(&db).last_background_error.is_some());
    let message = "the sync has failed";
    let now = status(&db);
    assert!(now.last_background_error.unwrap().contains(message));
    assert_eq!(now.pending_commits, 1);

    let error = db.begin_write().err().unwrap();
    assert!(error.to_string().contains(message), "{error}");
    // It cannot be used any more, even if the disk works again
    disk.fail_syncs.store(false, Ordering::SeqCst);
    thread::sleep(ms(200));
    assert!(db.begin_write().is_err());
    assert!(db.make_durable().is_err());
    let now = status(&db);
    assert!(now.last_background_error.unwrap().contains(message));
    assert_eq!(now.pending_commits, 1);
    finishes(move || drop(db)).unwrap();
    assert_eq!(disk.durable_commits(), 1);
}

/// The sync that comes before waiting for the write transaction.
#[test]
fn failing_sync_during_a_write_transaction() {
    let disk = TimedDisk::new(Duration::ZERO);
    // The thread does not do anything during this test
    let db = open(&disk, Duration::from_secs(3600));
    commit(&db);
    assert!(db.make_durable().unwrap());
    let txn = db.begin_write().unwrap();
    append(&txn);
    {
        let mut table = txn
            .open_table(TableDefinition::<u64, &[u8]>::new("large"))
            .unwrap();
        for i in 0..500 {
            table.insert(i, [7; 3000].as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_write().unwrap();
    append(&txn);
    disk.fail_syncs.store(true, Ordering::SeqCst);
    // Does not wait for the transaction, which would never end
    assert!(db.make_durable().is_err());
    assert!(txn.commit().is_err());
    assert!(db.begin_write().is_err());
    drop(db);
    assert_eq!(disk.durable_commits(), 1);
}

#[test]
fn a_panicking_observer_is_reported() {
    struct Observer(thread::ThreadId);

    impl DatabaseObserver for Observer {
        fn on_write_commit(&self, _info: &CommitInfo) {
            assert_eq!(thread::current().id(), self.0, "panic of the observer");
        }
    }

    let disk = TimedDisk::new(Duration::ZERO);
    let db = builder()
        .set_max_loss_window(ms(50))
        .set_observer(Observer(thread::current().id()))
        .create_with_backend(disk.clone())
        .unwrap();
    commit(&db);
    wait_until("no error", || status(&db).last_background_error.is_some());
    let error = db.begin_write().err().unwrap();
    assert!(error.to_string().contains("panicked"), "{error}");
    drop(db);
    assert_eq!(disk.durable_commits(), 1);
}

#[test]
fn dropping_during_activity() {
    finishes(|| {
        for round in 0..60u64 {
            let disk = TimedDisk::new(ms(round % 4));
            let db = open(&disk, ms(4 + round % 12));
            let mut count = 0;
            for _ in 0..round % 7 + 1 {
                count = commit(&db) + 1;
            }
            let txn = db.begin_write().unwrap();
            // As without a window, dropping waits for the transaction. The thread
            // may be waiting for it, too.
            let writer = thread::spawn(move || {
                append(&txn);
                thread::sleep(ms(round % 20));
                if round % 2 == 0 {
                    txn.commit().unwrap();
                } else {
                    txn.abort().unwrap();
                }
            });
            drop(db);
            writer.join().unwrap();
            count += u64::from(round % 2 == 0);
            assert_eq!(disk.durable_commits(), count);
        }
    })
    .unwrap();
}

#[test]
fn dropping_while_panicking() {
    for with_transaction in [false, true] {
        let disk = TimedDisk::new(ms(1));
        let db = open(&disk, Duration::from_secs(3600));
        let result = finishes(move || {
            let txn;
            let db = db;
            commit(&db);
            commit(&db);
            txn = with_transaction.then(|| db.begin_write().unwrap());
            // `db` is dropped before `txn`
            assert!(txn.is_none() && db.begin_read().is_err(), "expected");
        });
        assert!(result.is_err());
        // With an open transaction, nobody can commit
        let expected = if with_transaction { 0 } else { 2 };
        assert_eq!(disk.durable_commits(), expected);
    }
}

#[test]
fn a_window_of_zero_is_refused() {
    let result = builder()
        .set_max_loss_window(Duration::ZERO)
        .create_with_backend(TimedDisk::new(Duration::ZERO));
    assert!(result.is_err());
}
