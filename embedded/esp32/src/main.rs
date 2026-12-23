//! Runs the device check on an ESP32, and restarts it over and over.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec;
use core::fmt::Arguments;
use device_check::Board;
use esp_backtrace as _;
use esp_bootloader_esp_idf::partitions::{PARTITION_TABLE_MAX_LEN, read_partition_table};
use esp_hal::clock::CpuClock;
use esp_hal::delay::Delay;
use esp_hal::system::{reset_reason, software_reset};
use esp_hal::time::Instant;
use esp_println::println;
use esp_storage::FlashStorage;
use shodh_redb::NorFlashRange;

esp_bootloader_esp_idf::esp_app_desc!();

/// All chips here have this much internal memory to spare.
const HEAP_BYTES: usize = 160 * 1024;
const PARTITION: &str = "shodh";
/// What the data sheets of common flash chips promise for each sector.
const MAX_ERASE_CYCLES: u32 = 100_000;

const COMMITS_PER_LIFE: u64 = 10;
/// Restart until there are this many, and then stop wearing out the flash.
const COMMITS: u64 = 1000;

struct Esp;

impl Board for Esp {
    fn micros(&self) -> u64 {
        Instant::now().duration_since_epoch().as_micros()
    }

    fn peak_heap(&self) -> usize {
        esp_alloc::HEAP.stats().max_usage
    }

    fn print(&self, line: Arguments<'_>) {
        println!("{line}");
    }
}

fn database_partition(mut flash: FlashStorage<'static>) -> NorFlashRange<FlashStorage<'static>> {
    let mut buffer = vec![0; PARTITION_TABLE_MAX_LEN];
    let table = read_partition_table(&mut flash, &mut buffer).expect("no partition table");
    let partition = table
        .iter()
        .find(|partition| partition.label_as_str() == PARTITION)
        .expect("no partition for the database; flash with partitions.csv");
    assert!(
        !partition.is_encrypted() && !partition.is_read_only(),
        "the partition must be writable and not encrypted"
    );
    let range = partition.offset()..partition.offset() + partition.len();
    println!("flash: {} bytes, database at {range:#x?}", flash.capacity());
    NorFlashRange::new(flash, range, MAX_ERASE_CYCLES).expect("unsuitable partition")
}

#[esp_hal::main]
fn main() -> ! {
    let peripherals = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    esp_alloc::heap_allocator!(size: HEAP_BYTES);
    println!("\nstarted, reset reason: {:?}", reset_reason());

    let flash = database_partition(FlashStorage::new(peripherals.FLASH));
    match device_check::run(&Esp, flash, COMMITS_PER_LIFE) {
        Ok(commits) if commits < COMMITS => {
            println!("PASS, restarting");
            software_reset()
        }
        Ok(commits) => println!("PASS after {commits} commits. Reset to go on."),
        Err(error) => println!("FAIL: {error:?}"),
    }
    let delay = Delay::new();
    loop {
        delay.delay_millis(1000);
    }
}
