//! Runs the check against simulated NOR flash, with power cuts.

use device_check::{Board, run};
use embedded_storage::nor_flash::{
    ErrorType, NorFlash, NorFlashError, NorFlashErrorKind, ReadNorFlash,
};
use shodh_redb::NorFlashRange;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Arguments;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const SECTOR: usize = 4096;
/// The database gets the last MiB, as in the partition table for the ESP32
const START: usize = 64 * SECTOR;
const END: usize = START + 1024 * 1024;

thread_local! {
    static USED: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

struct CountingAllocator;

fn count(change: isize) {
    // `try_with` because the allocator can be called during thread teardown
    let _ = USED.try_with(|used| {
        used.set(used.get() + change);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(used.get())));
    });
}

// SAFETY: forwards to `System` unchanged. Counting touches only thread-local
// cells, which neither allocate nor unwind.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size().cast_signed());
        // SAFETY: the caller upholds the contract
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-layout.size().cast_signed());
        // SAFETY: `ptr` came from `System` with the same layout
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

struct Chip {
    bytes: Vec<u8>,
    /// Programs and erases until the power fails
    remaining: Option<usize>,
    operations: usize,
}

impl Chip {
    /// Returns how much of an operation on `len` bytes still happens.
    fn power(&mut self, len: usize) -> Result<usize, PowerCut> {
        self.operations += 1;
        match &mut self.remaining {
            None => Ok(len),
            Some(0) => Err(PowerCut),
            Some(remaining) => {
                *remaining -= 1;
                Ok(if *remaining == 0 { len / 2 } else { len })
            }
        }
    }
}

#[derive(Debug)]
struct PowerCut;

impl NorFlashError for PowerCut {
    fn kind(&self) -> NorFlashErrorKind {
        NorFlashErrorKind::Other
    }
}

/// A chip that, like the driver for the ESP32, only takes whole words.
#[derive(Clone)]
struct Driver(Arc<Mutex<Chip>>);

impl Driver {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(Chip {
            bytes: vec![0xFF; END + SECTOR],
            remaining: None,
            operations: 0,
        })))
    }
}

impl ErrorType for Driver {
    type Error = PowerCut;
}

impl ReadNorFlash for Driver {
    const READ_SIZE: usize = 4;

    fn read(&mut self, offset: u32, bytes: &mut [u8]) -> Result<(), PowerCut> {
        let offset = offset as usize;
        assert!(offset % 4 == 0 && bytes.len() % 4 == 0, "unaligned read");
        assert!(offset >= START && offset + bytes.len() <= END);
        bytes.copy_from_slice(&self.0.lock().unwrap().bytes[offset..offset + bytes.len()]);
        Ok(())
    }

    fn capacity(&self) -> usize {
        self.0.lock().unwrap().bytes.len()
    }
}

impl NorFlash for Driver {
    const WRITE_SIZE: usize = 4;
    const ERASE_SIZE: usize = SECTOR;

    fn erase(&mut self, from: u32, to: u32) -> Result<(), PowerCut> {
        let (from, to) = (from as usize, to as usize);
        assert!(from % SECTOR == 0 && to % SECTOR == 0, "unaligned erase");
        assert!(from >= START && to <= END, "erase outside of the partition");
        let mut chip = self.0.lock().unwrap();
        let done = chip.power(to - from)?;
        chip.bytes[from..from + done].fill(0xFF);
        if done < to - from {
            Err(PowerCut)
        } else {
            Ok(())
        }
    }

    fn write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), PowerCut> {
        let offset = offset as usize;
        assert!(offset % 4 == 0 && bytes.len() % 4 == 0, "unaligned write");
        assert!(offset >= START && offset + bytes.len() <= END);
        assert!(offset % 256 + bytes.len() <= 256, "write wraps in its page");
        let mut chip = self.0.lock().unwrap();
        let done = chip.power(bytes.len())?;
        for (cell, byte) in chip.bytes[offset..].iter_mut().zip(&bytes[..done]) {
            // Programming only clears bits
            *cell &= byte;
        }
        if done < bytes.len() {
            Err(PowerCut)
        } else {
            Ok(())
        }
    }
}

struct Pc {
    start: Instant,
    committed: Cell<u64>,
}

impl Pc {
    fn new() -> Self {
        USED.set(0);
        PEAK.set(0);
        Self {
            start: Instant::now(),
            committed: Cell::new(0),
        }
    }
}

impl Board for Pc {
    fn micros(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_micros()).unwrap()
    }

    fn peak_heap(&self) -> usize {
        PEAK.get().cast_unsigned()
    }

    fn print(&self, line: Arguments<'_>) {
        let line = line.to_string();
        if let Some(count) = line.strip_prefix("committed ") {
            self.committed.set(count.parse().unwrap());
        } else {
            println!("{line}");
        }
    }
}

fn partition(driver: &Driver) -> NorFlashRange<Driver> {
    let range = u32::try_from(START).unwrap()..u32::try_from(END).unwrap();
    NorFlashRange::new(driver.clone(), range, 100_000).unwrap()
}

#[test]
fn data_survives_many_resets_in_little_memory() {
    let driver = Driver::new();
    for life in 0..20 {
        let board = Pc::new();
        assert_eq!(
            run(&board, partition(&driver), 10).unwrap(),
            (life + 1) * 10
        );
        // What the firmware for the ESP32 sets aside
        assert!(
            board.peak_heap() < 160 * 1024,
            "{} bytes",
            board.peak_heap()
        );
    }
}

#[test]
fn no_commit_is_lost_when_the_power_fails() {
    let driver = Driver::new();
    run(&Pc::new(), partition(&driver), 5).unwrap();
    let before = driver.0.lock().unwrap().operations;
    let mut committed = run(&Pc::new(), partition(&driver), 5).unwrap();
    let per_life = driver.0.lock().unwrap().operations - before;

    let mut cuts = 0;
    for attempt in 0..150 {
        // Spread over everything that a life does, from mounting to closing
        let cut = 1 + attempt * 7919 % per_life;
        driver.0.lock().unwrap().remaining = Some(cut);
        let board = Pc::new();
        cuts += usize::from(run(&board, partition(&driver), 5).is_err());
        committed = committed.max(board.committed.get());

        driver.0.lock().unwrap().remaining = None;
        let recovered = run(&Pc::new(), partition(&driver), 0)
            .unwrap_or_else(|e| panic!("cut after {cut} operations: {e:?}"));
        // The commit that was interrupted may or may not have happened
        assert!(
            (committed..=committed + 1).contains(&recovered),
            "cut after {cut} operations: {committed} were committed, {recovered} recovered"
        );
        committed = recovered;
    }
    assert!(cuts > 100, "only {cuts} lives were cut short");
}

#[test]
fn a_range_that_does_not_fit_the_chip_is_rejected() {
    let end = u32::try_from(END + SECTOR).unwrap();
    for range in [0..100, 100..8192, 0..0, 0..end + 4096, end..end + 4096] {
        assert!(
            NorFlashRange::new(Driver::new(), range.clone(), 1).is_err(),
            "{range:?}"
        );
    }
}
