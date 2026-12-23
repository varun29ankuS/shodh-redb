//! Power loss on raw NOR flash, at every hardware operation.
//!
//! A workload runs once against a simulated chip that logs each erase and each
//! page program. Cutting the power at operation `k` is then the image built
//! from the first `k` operations, plus a partially completed operation `k`.
//! Nothing the process does after the cut can reach the image, which it can
//! when power loss is simulated by returning errors to a live database.
//!
//! The chip enforces what real NOR enforces: programming only clears bits, so
//! writing to a block that was not erased corrupts it instead of succeeding.

use shodh_redb::{
    BackendError, Builder, CommitError, Database, Error, FlashBackend, FlashGeometry,
    FlashHardware, ReadableDatabase, ReadableTableMetadata, StorageBackend, StorageError,
    TableDefinition,
};
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Mutex};

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("power_cut");
const SECTOR: usize = 4096;

/// The ESP32's external NOR flash: 4 KiB sectors, 256-byte program pages.
const fn esp32(total_blocks: u32) -> FlashGeometry {
    FlashGeometry {
        erase_block_size: 4096,
        write_page_size: 256,
        total_blocks,
        max_erase_cycles: 100_000,
    }
}

// ---------------------------------------------------------------------------
// Simulated chip
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Op {
    Erase(usize),
    Program(usize, Vec<u8>),
}

fn apply(image: &mut [u8], op: &Op) {
    match op {
        Op::Erase(block) => image[block * SECTOR..(block + 1) * SECTOR].fill(0xFF),
        Op::Program(offset, data) => {
            for (cell, byte) in image[*offset..].iter_mut().zip(data) {
                *cell &= byte;
            }
        }
    }
}

/// Apply an operation the power loss interrupted. An erase leaves cells in an
/// undefined state, so the part it did not finish becomes noise. A program
/// stops after a prefix, with the byte in progress only partly cleared.
fn apply_torn(image: &mut [u8], op: &Op, seed: u64) {
    match op {
        Op::Erase(block) => {
            let mut noise = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for (i, cell) in image[block * SECTOR..(block + 1) * SECTOR]
                .iter_mut()
                .enumerate()
            {
                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                // Erasing only sets bits.
                *cell |= if i < SECTOR / 2 {
                    0xFF
                } else {
                    noise.to_le_bytes()[0]
                };
            }
        }
        Op::Program(offset, data) => {
            let done = data.len() / 2;
            for (cell, byte) in image[*offset..].iter_mut().zip(&data[..done]) {
                *cell &= byte;
            }
            image[offset + done] &= data[done] | 0x0F;
        }
    }
}

struct ChipState {
    image: Vec<u8>,
    log: Vec<Op>,
    erases: Vec<u32>,
    bad: Vec<u32>,
}

#[derive(Clone)]
struct Chip {
    geometry: FlashGeometry,
    state: Arc<Mutex<ChipState>>,
}

impl Debug for Chip {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chip").finish_non_exhaustive()
    }
}

impl Chip {
    fn blank(geometry: FlashGeometry) -> Self {
        let size = usize::try_from(geometry.total_capacity()).unwrap();
        Self::with_image(geometry, vec![0xFF; size])
    }

    fn with_image(geometry: FlashGeometry, image: Vec<u8>) -> Self {
        Self {
            geometry,
            state: Arc::new(Mutex::new(ChipState {
                image,
                log: Vec::new(),
                erases: vec![0; geometry.total_blocks as usize],
                bad: Vec::new(),
            })),
        }
    }

    fn operations(&self) -> usize {
        self.state.lock().unwrap().log.len()
    }

    fn image(&self) -> Vec<u8> {
        self.state.lock().unwrap().image.clone()
    }

    /// A power cycle: same cells, nothing else carried over.
    fn power_cycle(&self) -> Self {
        let next = Self::with_image(self.geometry, self.image());
        next.state.lock().unwrap().bad = self.state.lock().unwrap().bad.clone();
        next
    }
}

impl FlashHardware for Chip {
    fn read(&self, offset: u64, buf: &mut [u8]) -> Result<(), BackendError> {
        let start = usize::try_from(offset).unwrap();
        buf.copy_from_slice(&self.state.lock().unwrap().image[start..start + buf.len()]);
        Ok(())
    }

    fn write_page(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        let page = self.geometry.write_page_size as usize;
        let start = usize::try_from(offset).unwrap();
        assert!(
            start % page == 0 && data.len() <= page,
            "misaligned program"
        );
        let op = Op::Program(start, data.to_vec());
        let mut state = self.state.lock().unwrap();
        apply(&mut state.image, &op);
        state.log.push(op);
        Ok(())
    }

    fn erase_block(&self, block_index: u32) -> Result<(), BackendError> {
        let mut state = self.state.lock().unwrap();
        if state.bad.contains(&block_index) {
            return Err(BackendError::Io(std::io::Error::other("erase failed")));
        }
        let op = Op::Erase(block_index as usize);
        apply(&mut state.image, &op);
        state.log.push(op);
        state.erases[block_index as usize] += 1;
        Ok(())
    }

    fn is_bad_block(&self, block_index: u32) -> Result<bool, BackendError> {
        Ok(self.state.lock().unwrap().bad.contains(&block_index))
    }

    fn mark_bad_block(&self, _block_index: u32) -> Result<(), BackendError> {
        Ok(())
    }

    fn geometry(&self) -> FlashGeometry {
        self.geometry
    }

    fn sync(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Database helpers
// ---------------------------------------------------------------------------

fn open(chip: &Chip) -> Result<Database, String> {
    let backend = FlashBackend::mount(chip.clone()).map_err(|e| format!("mount: {e}"))?;
    let mut builder = Builder::new();
    builder.set_cache_size(256 * 1024);
    builder
        .create_with_backend(backend)
        .map_err(|e| format!("open: {e}"))
}

fn value_for(key: u64, len: usize) -> Vec<u8> {
    let mut state = key.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

fn commit_one(db: &Database, key: u64, len: usize) -> Result<(), String> {
    let txn = db.begin_write().map_err(|e| e.to_string())?;
    {
        let mut table = txn.open_table(TABLE).map_err(|e| e.to_string())?;
        table
            .insert(&key, value_for(key, len).as_slice())
            .map_err(|e| e.to_string())?;
    }
    txn.commit().map_err(|e| e.to_string())
}

/// Check that the table holds exactly keys `0..n`, and return `n`.
fn verify_prefix(db: &Database, len: usize, context: &str) -> u64 {
    let txn = db.begin_read().unwrap();
    let Ok(table) = txn.open_table(TABLE) else {
        return 0;
    };
    let rows = table.len().unwrap();
    for key in 0..rows {
        let row = table.get(&key).unwrap();
        let row = row.unwrap_or_else(|| panic!("{context}: key {key} missing"));
        assert!(
            row.value() == value_for(key, len),
            "{context}: key {key} differs"
        );
    }
    rows
}

/// A chip after a power cut must mount, hold every commit that returned `Ok`,
/// be intact, accept a new commit, and keep that across another power cycle.
fn check_after_cut(chip: &Chip, durable: u64, len: usize, context: &str) {
    let rows = {
        let mut db = open(chip).unwrap_or_else(|e| panic!("{context}: {e}"));
        let rows = verify_prefix(&db, len, context);
        assert!(
            rows >= durable,
            "{context}: {durable} commits returned Ok but only {rows} survived"
        );
        assert!(db.check_integrity().unwrap(), "{context}: not intact");
        commit_one(&db, rows, len).unwrap_or_else(|e| panic!("{context}: new commit: {e}"));
        rows
    };
    let db = open(&chip.power_cycle()).unwrap_or_else(|e| panic!("{context}: reopen: {e}"));
    assert_eq!(verify_prefix(&db, len, context), rows + 1, "{context}");
}

// ---------------------------------------------------------------------------
// Power cuts
// ---------------------------------------------------------------------------

struct Workload {
    geometry: FlashGeometry,
    log: Vec<Op>,
    /// Log length at which each commit had returned `Ok`.
    committed_at: Vec<usize>,
    value_len: usize,
}

impl Workload {
    fn record(geometry: FlashGeometry, commits: u64, value_len: usize) -> Self {
        let chip = Chip::blank(geometry);
        let db = open(&chip).unwrap();
        let committed_at = (0..commits)
            .map(|key| {
                commit_one(&db, key, value_len).unwrap();
                chip.operations()
            })
            .collect();
        drop(db);
        let log = chip.state.lock().unwrap().log.clone();
        Self {
            geometry,
            log,
            committed_at,
            value_len,
        }
    }

    /// Cut the power at every `stride`-th operation, offset by `shard`.
    fn cut_everywhere(&self, shard: usize, stride: usize) {
        let size = usize::try_from(self.geometry.total_capacity()).unwrap();
        let mut image = vec![0xFF; size];
        for (index, op) in self.log.iter().enumerate() {
            if index % stride == shard {
                let durable = self.committed_at.iter().filter(|&&at| at <= index).count() as u64;
                let context = format!("cut at operation {index} of {}", self.log.len());
                check_after_cut(
                    &Chip::with_image(self.geometry, image.clone()),
                    durable,
                    self.value_len,
                    &format!("{context}, not started"),
                );
                let mut torn = image.clone();
                apply_torn(&mut torn, op, index as u64);
                check_after_cut(
                    &Chip::with_image(self.geometry, torn),
                    durable,
                    self.value_len,
                    &format!("{context}, torn"),
                );
            }
            apply(&mut image, op);
        }
    }
}

/// Odd, so that successive samples land on every position within the 17
/// operations (one erase, 16 programs) that make up a sector write.
const SMALL_ROW_STRIDE: usize = 27;
const LARGE_ROW_STRIDE: usize = 331;

macro_rules! power_cut_shards {
    ($($name:ident: $shard:expr),+ $(,)?) => {$(
        #[test]
        fn $name() {
            // Small rows: many commits, all of them journal and header traffic.
            Workload::record(esp32(512), 12, 200).cut_everywhere($shard * 7, SMALL_ROW_STRIDE);
            // Large rows on a small chip: the file grows, blocks are recycled.
            Workload::record(esp32(448), 20, 60 * 1024).cut_everywhere($shard * 83, LARGE_ROW_STRIDE);
        }
    )+};
}

power_cut_shards! {
    power_cut_shard_0: 0,
    power_cut_shard_1: 1,
    power_cut_shard_2: 2,
    power_cut_shard_3: 3,
}

/// Losing power again while recovering from the first loss.
#[test]
fn power_cut_during_recovery() {
    let workload = Workload::record(esp32(512), 6, 200);
    let cut = workload.committed_at[3] + 40;
    let size = usize::try_from(workload.geometry.total_capacity()).unwrap();
    let mut image = vec![0xFF; size];
    for op in &workload.log[..cut] {
        apply(&mut image, op);
    }
    apply_torn(&mut image, &workload.log[cut], 1);

    let recovering = Chip::with_image(workload.geometry, image.clone());
    drop(open(&recovering).unwrap());
    let log = recovering.state.lock().unwrap().log.clone();
    assert!(!log.is_empty(), "recovery is expected to write");
    for (index, op) in log.iter().enumerate() {
        if index % 5 == 0 {
            let mut torn = image.clone();
            apply_torn(&mut torn, op, index as u64);
            check_after_cut(
                &Chip::with_image(workload.geometry, torn),
                4,
                workload.value_len,
                &format!("second cut at recovery operation {index}"),
            );
        }
        apply(&mut image, op);
    }
}

/// The very first mount formats the chip. Cutting that short must leave a chip
/// that the next mount can format again.
#[test]
fn power_cut_during_first_format() {
    let chip = Chip::blank(esp32(128));
    drop(FlashBackend::mount(chip.clone()).unwrap());
    let log = chip.state.lock().unwrap().log.clone();
    let mut image = Chip::blank(esp32(128)).image();
    for (index, op) in log.iter().enumerate() {
        let mut torn = image.clone();
        apply_torn(&mut torn, op, index as u64);
        let torn = Chip::with_image(esp32(128), torn);
        FlashBackend::mount(torn)
            .unwrap_or_else(|e| panic!("cut at format operation {index}: {e}"));
        apply(&mut image, op);
    }
}

// ---------------------------------------------------------------------------
// Capacity
// ---------------------------------------------------------------------------

/// 496 blocks is a 0x1F0000-byte partition. The metadata for a file that has
/// grown past the size of the chip used to overflow its journal slot into the
/// other slot, and the next mount formatted the chip.
#[test]
fn growing_past_the_chip_size_keeps_the_data() {
    for blocks in [64, 256, 496, 512, 1000] {
        let chip = Chip::blank(esp32(blocks));
        {
            let backend = FlashBackend::mount(chip.clone()).unwrap();
            backend.set_len(8 * SECTOR as u64).unwrap();
            backend.write(0, &[0xAB; SECTOR]).unwrap();
            backend.sync_data().unwrap();
            for megabytes in [1, 2, 4, 8, 16u64] {
                backend.set_len(megabytes * 1024 * 1024).unwrap();
                backend.sync_data().unwrap();
            }
        }
        let backend = FlashBackend::mount(chip.power_cycle())
            .unwrap_or_else(|e| panic!("{blocks} blocks: {e}"));
        assert_eq!(backend.len().unwrap(), 16 * 1024 * 1024, "{blocks} blocks");
        let mut read = vec![0; SECTOR];
        backend.read(0, &mut read).unwrap();
        assert!(read == [0xAB; SECTOR], "{blocks} blocks: data lost");
    }
}

/// Filling the chip must cost the write that did not fit, and nothing else.
#[test]
fn a_full_chip_keeps_its_data() {
    let chip = Chip::blank(esp32(448));
    let len = 20 * 1024;
    let mut committed = 0;
    {
        let db = open(&chip).unwrap();
        while commit_one(&db, committed, len).is_ok() {
            committed += 1;
            assert!(committed < 1000, "the chip never filled up");
        }
    }
    assert!(committed > 20, "only {committed} rows fitted");

    // Opening writes too, so do it repeatedly: a full chip must not get worse.
    let mut chip = chip;
    for _ in 0..3 {
        chip = chip.power_cycle();
        let mut db = open(&chip).unwrap_or_else(|e| panic!("full chip: {e}"));
        let rows = verify_prefix(&db, len, "full chip");
        assert!(rows >= committed, "{committed} committed, {rows} survived");
        assert!(db.check_integrity().unwrap());
    }
}

/// Blocks that already hold data can always be rewritten, however full the
/// chip is. Only data in a place never written before is refused.
#[test]
fn a_full_chip_can_still_be_overwritten() {
    let chip = Chip::blank(esp32(64));
    let backend = FlashBackend::mount(chip.clone()).unwrap();
    backend.set_len(100 * SECTOR as u64).unwrap();
    let mut mapped = 0u64;
    while backend
        .write(mapped * SECTOR as u64, &value_for(mapped, SECTOR))
        .is_ok()
    {
        mapped += 1;
    }
    assert!(mapped > 40, "only {mapped} blocks fitted");
    for round in 1..5u64 {
        for block in 0..mapped {
            backend
                .write(block * SECTOR as u64, &value_for(block + round, SECTOR))
                .unwrap();
        }
    }
    backend.sync_data().unwrap();
    let backend = FlashBackend::mount(chip.power_cycle()).unwrap();
    for block in 0..mapped {
        let mut read = vec![0; SECTOR];
        backend.read(block * SECTOR as u64, &mut read).unwrap();
        assert!(read == value_for(block + 4, SECTOR), "block {block}");
    }
}

// ---------------------------------------------------------------------------
// Mounting
// ---------------------------------------------------------------------------

/// A chip holding something other than a readable database is not blank.
/// Formatting it on mount would destroy the evidence and the data.
#[test]
fn mount_refuses_to_format_a_chip_that_is_not_blank() {
    // Somebody else's data.
    let geometry = esp32(128);
    let size = usize::try_from(geometry.total_capacity()).unwrap();
    let foreign = Chip::with_image(geometry, value_for(7, size));
    assert!(FlashBackend::mount(foreign.clone()).is_err());
    assert_eq!(foreign.operations(), 0, "mount must not have written");

    // Our own chip, with both journal slots damaged.
    let chip = Chip::blank(geometry);
    {
        let db = open(&chip).unwrap();
        for key in 0..4 {
            commit_one(&db, key, 100).unwrap();
        }
    }
    let mut image = chip.image();
    for block in 0..2 {
        image[block * SECTOR + 100] ^= 0xFF;
    }
    let damaged = Chip::with_image(geometry, image);
    assert!(FlashBackend::mount(damaged.clone()).is_err());
    assert_eq!(damaged.operations(), 0, "mount must not have written");

    // Asking for it explicitly still works.
    drop(FlashBackend::format(damaged.clone()).unwrap());
    let db = open(&damaged).unwrap();
    commit_one(&db, 0, 100).unwrap();
}

/// Blocks found bad must stay out of use after a power cycle.
#[test]
fn bad_blocks_stay_retired_after_a_power_cycle() {
    let chip = Chip::blank(esp32(128));
    chip.state.lock().unwrap().bad = (10..30).collect();
    {
        let db = open(&chip).unwrap();
        commit_one(&db, 0, 100).unwrap();
    }
    let chip = chip.power_cycle();
    let db = open(&chip).unwrap();
    for key in 1..40 {
        commit_one(&db, key, 100).unwrap();
    }
    assert_eq!(verify_prefix(&db, 100, "bad blocks"), 40);
}

// ---------------------------------------------------------------------------
// Wear
// ---------------------------------------------------------------------------

/// The journal sits at a fixed place on the chip, so it decides how long the
/// chip lasts. It must be written once per sync, not once per page.
#[test]
fn a_commit_writes_the_journal_once() {
    const COMMITS: u32 = 200;
    let chip = Chip::blank(esp32(512));
    let db = open(&chip).unwrap();
    // Let the file reach its steady state first.
    for key in 0..5 {
        commit_one(&db, key, 100).unwrap();
    }
    let before = chip.state.lock().unwrap().erases.clone();
    for i in 0..COMMITS {
        commit_one(&db, u64::from(i % 5), 100).unwrap();
    }
    let state = chip.state.lock().unwrap();
    let worn = |blocks: std::ops::Range<usize>| -> u32 {
        blocks.map(|b| state.erases[b] - before[b]).max().unwrap()
    };
    let reserved = esp32(512).reserved_blocks() as usize;
    let journal = worn(0..reserved);
    let data = worn(reserved..512);
    let total: u32 = (0..512).map(|b| state.erases[b] - before[b]).sum();
    println!(
        "per commit: {:.2} erases of the most worn journal block, {:.2} erases in all; most worn data block {data} in {COMMITS} commits",
        f64::from(journal) / f64::from(COMMITS),
        f64::from(total) / f64::from(COMMITS),
    );
    // Two slots take turns, so one journal write per commit is half an erase.
    assert!(
        journal <= COMMITS / 2 + 1,
        "{COMMITS} commits erased a journal block {journal} times"
    );
}

/// `wear_stats` must include the journal, which is the most worn part.
#[test]
fn wear_stats_include_the_journal() {
    let chip = Chip::blank(esp32(128));
    let backend = FlashBackend::mount(chip.clone()).unwrap();
    backend.set_len(SECTOR as u64).unwrap();
    for i in 0..50u8 {
        backend.write(0, &[i; 16]).unwrap();
        backend.sync_data().unwrap();
    }
    let stats = backend.wear_stats();
    let state = chip.state.lock().unwrap();
    assert_eq!(
        stats.max_erase_count,
        *state.erases.iter().max().unwrap(),
        "wear_stats disagrees with the chip"
    );
    assert_eq!(
        stats.total_erase_count,
        state.erases.iter().map(|&e| u64::from(e)).sum::<u64>()
    );
}

/// Data that is never rewritten must not pin fresh blocks while the rest of
/// the chip wears out around it.
#[test]
fn static_wear_levelling_moves_cold_data() {
    let chip = Chip::blank(esp32(128));
    let backend = FlashBackend::mount(chip.clone()).unwrap();
    backend.set_wear_leveling_threshold(10);
    backend.set_wear_leveling_interval(8);
    backend.set_len(110 * SECTOR as u64).unwrap();
    for block in 0..100u64 {
        backend
            .write(block * SECTOR as u64, &value_for(block, SECTOR))
            .unwrap();
    }
    for i in 0..6000u64 {
        backend
            .write(100 * SECTOR as u64, &value_for(i, SECTOR))
            .unwrap();
        if i % 4 == 0 {
            backend.sync_data().unwrap();
        }
    }
    let reserved = esp32(128).reserved_blocks() as usize;
    let data = chip.state.lock().unwrap().erases[reserved..].to_vec();
    let (least, most) = (*data.iter().min().unwrap(), *data.iter().max().unwrap());
    println!("data block erases: {least}..{most}");
    for block in 0..100u64 {
        let mut read = vec![0; SECTOR];
        backend.read(block * SECTOR as u64, &mut read).unwrap();
        assert!(read == value_for(block, SECTOR), "cold block {block}");
    }
    // 6000 writes over 122 blocks is about 50 each when spread evenly. Without
    // levelling the cold blocks stay at 1 and the others pass 250.
    assert!(most <= 150, "wear is concentrated: {least}..{most}");
}

/// Bytes past a truncation must read back as zeros once the file grows again.
#[test]
fn regrown_space_reads_as_zeros() {
    let backend = FlashBackend::mount(Chip::blank(esp32(128))).unwrap();
    backend.set_len(2 * SECTOR as u64).unwrap();
    backend.write(0, &[0xEE; 2 * SECTOR]).unwrap();
    backend.set_len(100).unwrap();
    backend.set_len(2 * SECTOR as u64).unwrap();
    let mut read = vec![0xAA; 2 * SECTOR];
    backend.read(0, &mut read).unwrap();
    assert!(read[..100] == [0xEE; 100]);
    assert!(read[100..].iter().all(|&b| b == 0));
}

// ---------------------------------------------------------------------------
// Running out of space
// ---------------------------------------------------------------------------

fn insert_rows(db: &Database, keys: &[u64], len: usize) -> Result<(), Error> {
    let txn = db.begin_write()?;
    {
        let mut table = txn.open_table(TABLE)?;
        for key in keys {
            table.insert(key, value_for(*key, len).as_slice())?;
        }
    }
    txn.commit()?;
    Ok(())
}

fn delete_rows(db: &Database, keys: &[u64]) -> Result<(), Error> {
    let txn = db.begin_write()?;
    {
        let mut table = txn.open_table(TABLE)?;
        for key in keys {
            assert!(table.remove(key)?.is_some());
        }
    }
    txn.commit()?;
    Ok(())
}

fn assert_rows(db: &Database, keys: &[u64], len: usize, context: &str) {
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert_eq!(table.len().unwrap(), keys.len() as u64, "{context}");
    for key in keys {
        let stored = table.get(key).unwrap().unwrap();
        assert!(stored.value() == value_for(*key, len), "{context}: {key}");
    }
}

/// A full chip refuses to insert, still deletes, and then inserts again. This
/// must go on forever, for any size of chip and of row.
#[test]
fn a_full_chip_can_be_emptied_and_filled_again() {
    for (blocks, len, batch) in [
        (24, 100, 2),
        (32, 100, 4),
        (48, 100, 4),
        (64, 100, 10),
        (100, 100, 20),
        (160, 3000, 3),
        (448, 20 * 1024, 1),
        (448, 600, 50),
    ] {
        let context = format!("{blocks} blocks, {len} byte rows");
        let mut chip = Chip::blank(esp32(blocks));
        let mut next_key = 0;
        let mut keys: Vec<u64> = Vec::new();
        let mut most = 0;
        for round in 0..6 {
            let mut db = open(&chip).unwrap_or_else(|e| panic!("{context}: {e}"));
            loop {
                let new: Vec<u64> = (next_key..next_key + batch).collect();
                next_key += batch;
                match insert_rows(&db, &new, len) {
                    Ok(()) => keys.extend(new),
                    Err(Error::OutOfSpace) => break,
                    Err(e) => panic!("{context}, round {round}: {e}"),
                }
                assert!(next_key < 100_000, "{context}: never full");
            }
            assert_rows(&db, &keys, len, &context);
            // The space that was freed before is used again
            most = most.max(keys.len());
            assert!(
                keys.len() * 4 >= most * 3,
                "{context}: {} of {most}",
                keys.len()
            );

            for some in keys
                .drain(..keys.len() / 2)
                .collect::<Vec<_>>()
                .chunks(batch as usize)
            {
                delete_rows(&db, some).unwrap_or_else(|e| panic!("{context}, delete: {e}"));
            }
            assert_rows(&db, &keys, len, &context);
            assert!(db.check_integrity().unwrap(), "{context}");
            drop(db);
            chip = chip.power_cycle();
        }
        let stored = most * len;
        let raw = blocks as usize * SECTOR;
        eprintln!("{context}: {}% of the chip holds rows", stored * 100 / raw);
        // Copies of changed pages take up most of a tiny chip
        let share = if blocks < 100 { 100 } else { 4 };
        assert!(
            stored * share > raw,
            "{context}: only {stored} bytes fitted"
        );
    }
}

/// An insert that runs out of space part way may have changed half of a tree.
/// Its transaction must not be committed, however the caller handles the error.
#[test]
fn a_transaction_that_ran_out_of_space_cannot_be_committed() {
    let chip = Chip::blank(esp32(160));
    let mut db = open(&chip).unwrap();
    insert_rows(&db, &[1, 2, 3], 3000).unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        // Overwriting in place through get_mut() is not limited to the space
        // that inserts may use, so this fails only when nothing is left.
        let mut len = 3000;
        let failed = loop {
            let mut value = table.get_mut(&2).unwrap().unwrap();
            if value.insert(vec![7u8; len].as_slice()).is_err() {
                break true;
            }
            len += 3000;
            if len > 1024 * 1024 {
                break false;
            }
        };
        assert!(failed);
        assert!(matches!(
            table.insert(&9, [1u8; 10].as_slice()),
            Err(StorageError::OutOfSpace)
        ));
    }
    assert!(matches!(
        txn.commit(),
        Err(CommitError::Storage(StorageError::OutOfSpace))
    ));
    assert_rows(&db, &[1, 2, 3], 3000, "after the failure");
    insert_rows(&db, &[4], 3000).unwrap();
    assert_rows(&db, &[1, 2, 3, 4], 3000, "afterwards");
    assert!(db.check_integrity().unwrap());
}
/// Pages that a transaction frees can only be used after another commit, which
/// must not be the problem of the application.
#[test]
fn deleting_makes_room_at_once() {
    for (blocks, len) in [
        (24, 100),
        (32, 100),
        (64, 3000),
        (160, 3000),
        (448, 20 * 1024),
    ] {
        let context = format!("{blocks} blocks, {len} byte rows");
        let chip = Chip::blank(esp32(blocks));
        let mut db = open(&chip).unwrap();
        let mut keys: Vec<u64> = Vec::new();
        while insert_rows(&db, &[keys.len() as u64], len).is_ok() {
            keys.push(keys.len() as u64);
        }
        assert!(keys.len() >= 2, "{context}");
        for round in 0..10 {
            let removed: Vec<u64> = keys.drain(..keys.len().div_ceil(2)).collect();
            delete_rows(&db, &removed).unwrap_or_else(|e| panic!("{context}, delete: {e}"));
            let new = 100_000 + round;
            insert_rows(&db, &[new], len)
                .unwrap_or_else(|e| panic!("{context}, round {round}: {e}"));
            keys.push(new);
            // Fill it again
            for more in 0.. {
                let key = 1_000_000 * (round + 1) + more;
                if insert_rows(&db, &[key], len).is_err() {
                    break;
                }
                keys.push(key);
            }
            assert_rows(&db, &keys, len, &context);
        }
        assert!(db.check_integrity().unwrap(), "{context}");
    }
}
