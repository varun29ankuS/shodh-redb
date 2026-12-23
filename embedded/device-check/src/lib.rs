//! Checks that the database works on a device.
//!
//! [`run`] is one life of the device, from power on to reset: it opens the
//! database, verifies everything earlier lives have committed, and commits
//! more. Call it after each boot, and cut the power whenever you like.
//!
//! It knows nothing about the device except for a clock, a place to print to
//! and the flash, so that every board runs the same check, and so does a PC.
#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use core::fmt::Arguments;
use shodh_redb::{
    Builder, Database, DistanceMetric, Error, FlashBackend, FlashHardware, IvfPqIndexDefinition,
    ReadableDatabase, ReadableTable, ReadableTableMetadata, SearchParams, StorageError,
    TableDefinition,
};

const ROWS: TableDefinition<u64, &[u8]> = TableDefinition::new("rows");
const COUNTERS: TableDefinition<&str, u64> = TableDefinition::new("counters");
const VECTORS: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("vectors", DIM, 4, 4, DistanceMetric::EuclideanSq).with_raw_vectors();

const DIM: u32 = 16;
const VECTOR_COUNT: u64 = 128;
const ROWS_PER_COMMIT: u64 = 4;
/// Older rows are deleted, so that the check can run for as long as you like.
const ROWS_KEPT: u64 = 200;
const CACHE_BYTES: usize = 32 * 1024;

/// What the check needs to know about the board.
pub trait Board {
    /// Time since any fixed point in the past.
    fn micros(&self) -> u64;
    /// The most heap memory in use at once since power on, in bytes.
    fn peak_heap(&self) -> usize;
    fn print(&self, line: Arguments<'_>);
}

/// Why the check failed.
#[derive(Debug)]
pub enum Failure {
    /// The database returned an error.
    Database(Error),
    /// Data that was committed is missing or damaged.
    Data(&'static str),
}

impl<E: Into<Error>> From<E> for Failure {
    fn from(error: E) -> Self {
        Self::Database(error.into())
    }
}

/// Fails unless everything that was committed is there. Returns the number of
/// commits that the device has made in all its lives.
pub fn run<B: Board>(board: &B, flash: impl FlashHardware, commits: u64) -> Result<u64, Failure> {
    let start = board.micros();
    let backend = FlashBackend::mount(flash).map_err(StorageError::from)?;
    let mounted = board.micros();
    let wear = backend.wear_stats();
    board.print(format_args!(
        "wear: {} to {} erases per block, {} of {} blocks bad",
        wear.min_erase_count, wear.max_erase_count, wear.bad_block_count, wear.total_blocks
    ));
    let mut db = Builder::new()
        .set_cache_size(CACHE_BYTES)
        .create_with_backend(backend)?;
    let opened = board.micros();
    let first = verify_rows(&db)?;
    let verified = board.micros();
    board.print(format_args!(
        "recovered {first} commits: mount {} us, open {} us, verify {} us",
        mounted - start,
        opened - mounted,
        verified - opened
    ));

    check_vectors(board, &db)?;

    let (mut total, mut slowest) = (0, 0);
    for commit in first..first + commits {
        let before = board.micros();
        commit_rows(&db, commit)?;
        let took = board.micros() - before;
        total += took;
        slowest = slowest.max(took);
        // Compare the last of these with the next "recovered" after a power cut
        board.print(format_args!("committed {}", commit + 1));
    }
    if commits > 0 {
        board.print(format_args!(
            "commit: {} us on average, {slowest} us at most",
            total / commits
        ));
    }

    let done = verify_rows(&db)?;
    if done != first + commits {
        return Err(Failure::Data("a commit is missing"));
    }
    if !db.check_integrity()? {
        return Err(Failure::Data("the integrity check found damage"));
    }
    board.print(format_args!("peak heap: {} bytes", board.peak_heap()));
    Ok(done)
}

fn row(key: u64) -> Vec<u8> {
    let mut state = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    // 16 to 615 bytes, always the same for the same key
    let len = 16 + key * 37 % 600;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

fn commit_rows(db: &Database, commit: u64) -> Result<(), Failure> {
    let txn = db.begin_write()?;
    {
        let mut rows = txn.open_table(ROWS)?;
        for key in commit * ROWS_PER_COMMIT..(commit + 1) * ROWS_PER_COMMIT {
            rows.insert(&key, row(key).as_slice())?;
            if let Some(old) = key.checked_sub(ROWS_KEPT) {
                rows.remove(&old)?;
            }
        }
        txn.open_table(COUNTERS)?
            .insert(&"commits", &(commit + 1))?;
    }
    txn.commit()?;
    Ok(())
}

/// Two tables were changed by each commit. They must agree, and hold exactly
/// the rows that belong to that number of commits.
fn verify_rows(db: &Database) -> Result<u64, Failure> {
    // Creates the tables in the first life
    let txn = db.begin_write()?;
    txn.open_table(ROWS)?;
    txn.open_table(COUNTERS)?;
    txn.commit()?;

    let txn = db.begin_read()?;
    let commits = txn
        .open_table(COUNTERS)?
        .get(&"commits")?
        .map_or(0, |count| count.value());
    let end = commits * ROWS_PER_COMMIT;
    let expected = end.saturating_sub(ROWS_KEPT)..end;
    let rows = txn.open_table(ROWS)?;
    if rows.len()? != expected.end - expected.start {
        return Err(Failure::Data("wrong number of rows"));
    }
    for (entry, key) in rows.iter()?.zip(expected) {
        let (stored_key, value) = entry?;
        if stored_key.value() != key || value.value() != row(key) {
            return Err(Failure::Data("a row is wrong"));
        }
    }
    Ok(commits)
}

fn vector(id: u64) -> Vec<f32> {
    let bytes = row(id * 600);
    bytes[..DIM as usize]
        .iter()
        .map(|b| f32::from(*b))
        .collect()
}

fn check_vectors<B: Board>(board: &B, db: &Database) -> Result<(), Failure> {
    let txn = db.begin_write()?;
    let is_new = txn
        .open_table(COUNTERS)?
        .insert(&"vectors", &VECTOR_COUNT)?
        .is_none();
    if is_new {
        let start = board.micros();
        let vectors: Vec<(u64, Vec<f32>)> = (0..VECTOR_COUNT).map(|id| (id, vector(id))).collect();
        let mut index = txn.open_ivfpq_index(&VECTORS)?;
        index.train(vectors.iter().cloned(), 10)?;
        index.insert_batch(vectors.into_iter())?;
        drop(index);
        txn.commit()?;
        board.print(format_args!(
            "indexed {VECTOR_COUNT} vectors in {} us",
            board.micros() - start
        ));
    } else {
        txn.abort()?;
    }

    let txn = db.begin_read()?;
    let index = txn.open_ivfpq_index(&VECTORS)?;
    let params = SearchParams::top_k(3);
    let start = board.micros();
    for id in (0..VECTOR_COUNT).step_by(16) {
        let found = index.search(&txn, &vector(id), &params)?;
        if found.first().map(|neighbor| neighbor.key) != Some(id) {
            return Err(Failure::Data("a vector was not found"));
        }
    }
    board.print(format_args!(
        "vector search: {} us",
        (board.micros() - start) / VECTOR_COUNT.div_ceil(16)
    ));
    Ok(())
}
