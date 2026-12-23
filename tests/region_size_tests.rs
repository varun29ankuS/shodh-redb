//! `Builder::set_region_size`: heap cost, persistence, validation, and what
//! happens to a value that no region can hold.
//!
//! The allocator state for a region is sized by the region's capacity, not by
//! how much of it is in use, so the region size sets the floor on how much heap
//! an open database needs. That floor decides whether the database fits on a
//! microcontroller at all, so it is measured here rather than reasoned about.

use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{
    Builder, Database, DatabaseError, MultimapTableDefinition, ReadableDatabase, ReadableTable,
    ReadableTableMetadata, StorageBackend, StorageError, TableDefinition,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("region_test");
const MULTIMAP: MultimapTableDefinition<u64, &[u8]> =
    MultimapTableDefinition::new("region_multimap_test");

const KIB: usize = 1024;
const MIB: u64 = 1024 * 1024;

// ---------------------------------------------------------------------------
// Heap measurement
// ---------------------------------------------------------------------------

thread_local! {
    // Per-thread so that tests running in parallel cannot disturb a reading.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct LargestAllocation;

fn record(size: usize) {
    // `try_with` because the allocator can be called during thread teardown.
    let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(size)));
}

// SAFETY: every method forwards its arguments unchanged to `System`, which
// upholds the `GlobalAlloc` contract. Recording touches only a const-initialized
// thread-local `Cell`, which neither allocates nor unwinds.
unsafe impl GlobalAlloc for LargestAllocation {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller upholds `alloc`'s contract for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller upholds `alloc_zeroed`'s contract for `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: the caller guarantees `ptr` came from this allocator with
        // `layout`, and this allocator only ever hands out `System` pointers.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as for `realloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: LargestAllocation = LargestAllocation;

/// A backend that lives outside the Rust heap accounting: the storage vector is
/// reserved up front, so growing the "device" never shows up as an allocation.
#[derive(Clone)]
struct Device {
    bytes: Arc<std::sync::Mutex<Vec<u8>>>,
}

// Not derived: the `logging` feature formats the backend when a database is
// opened, and printing the whole device would swamp the measurement.
impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").finish_non_exhaustive()
    }
}

impl Device {
    fn new() -> Self {
        Self {
            bytes: Arc::new(std::sync::Mutex::new(Vec::with_capacity(8 * 1024 * KIB))),
        }
    }
}

impl StorageBackend for Device {
    fn len(&self) -> Result<u64, shodh_redb::BackendError> {
        Ok(self.bytes.lock().unwrap().len() as u64)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), shodh_redb::BackendError> {
        let start = usize::try_from(offset).unwrap();
        out.copy_from_slice(&self.bytes.lock().unwrap()[start..start + out.len()]);
        Ok(())
    }

    fn set_len(&self, len: u64) -> Result<(), shodh_redb::BackendError> {
        let len = usize::try_from(len).unwrap();
        let mut bytes = self.bytes.lock().unwrap();
        assert!(len <= bytes.capacity(), "test device is too small");
        bytes.resize(len, 0);
        Ok(())
    }

    fn sync_data(&self) -> Result<(), shodh_redb::BackendError> {
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), shodh_redb::BackendError> {
        let start = usize::try_from(offset).unwrap();
        self.bytes.lock().unwrap()[start..start + data.len()].copy_from_slice(data);
        Ok(())
    }
}

/// Create, commit, close and reopen a small database; return the largest single
/// heap allocation any of those steps made on this thread.
fn largest_allocation(region_size: u64) -> usize {
    let device = Device::new();
    let mut builder = Builder::new();
    builder
        .set_cache_size(64 * KIB)
        .set_region_size(region_size);

    LARGEST.with(|largest| largest.set(0));
    for round in 0..2u64 {
        let db = builder.create_with_backend(device.clone()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(TABLE).unwrap();
            table.insert(&round, [7u8; 100].as_slice()).unwrap();
        }
        txn.commit().unwrap();
        drop(db);
    }
    LARGEST.with(Cell::get)
}

#[test]
fn a_small_region_keeps_every_allocation_small() {
    let small = largest_allocation(16 * MIB);
    let full = largest_allocation(4096 * MIB);
    println!("largest single allocation: 16 MiB region {small} bytes, 4 GiB region {full} bytes");

    // Control: the order-0 bitmap of a 4 GiB region is 2^20 bits. If this stops
    // holding, the measurement is broken and the assertion below proves nothing.
    assert!(
        full >= 128 * KIB,
        "a 4 GiB region should need a 128 KiB bitmap, saw {full}"
    );
    // An ESP32 has roughly 100 KiB of contiguous internal RAM to offer once a
    // runtime is loaded; anything near that cannot be relied on.
    assert!(
        small <= 32 * KIB,
        "a 16 MiB region made a {small}-byte allocation"
    );
}

// ---------------------------------------------------------------------------
// Persistence and validation
// ---------------------------------------------------------------------------

fn create_tempfile() -> tempfile::NamedTempFile {
    if cfg!(target_os = "wasi") {
        tempfile::NamedTempFile::new_in("/tmp").unwrap()
    } else {
        tempfile::NamedTempFile::new().unwrap()
    }
}

#[test]
fn data_survives_growth_across_many_regions_and_a_differently_configured_reopen() {
    let file = create_tempfile();
    let value = vec![0xA5u8; 3000];
    {
        let db = Builder::new()
            .set_region_size(MIB)
            .create(file.path())
            .unwrap();
        for batch in 0..8u64 {
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(TABLE).unwrap();
                for i in 0..200u64 {
                    table.insert(&(batch * 200 + i), value.as_slice()).unwrap();
                }
            }
            txn.commit().unwrap();
        }
    }
    assert!(file.path().metadata().unwrap().len() > 4 * MIB);

    // The region size is a property of the file. A builder that asks for a
    // different one, or for none, must read the recorded size back.
    for requested in [None, Some(64 * MIB)] {
        let mut builder = Builder::new();
        if let Some(size) = requested {
            builder.set_region_size(size);
        }
        let mut db = builder.create(file.path()).unwrap();
        assert!(db.check_integrity().unwrap());
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(TABLE).unwrap();
        assert_eq!(table.len().unwrap(), 1600);
    }
}

#[test]
fn invalid_region_sizes_are_errors_not_panics() {
    for size in [0, 1, 512, 2048, 3 * MIB, u64::MAX] {
        let result = Builder::new()
            .set_region_size(size)
            .create_with_backend(InMemoryBackend::new());
        assert!(
            matches!(
                result,
                Err(DatabaseError::Storage(
                    StorageError::InvalidConfiguration { .. }
                ))
            ),
            "region size {size} should be rejected as invalid configuration"
        );
    }
}

// ---------------------------------------------------------------------------
// A value larger than any region can hold
// ---------------------------------------------------------------------------

fn small_region_db(device: &Device) -> Database {
    Builder::new()
        .set_region_size(MIB)
        .create_with_backend(device.clone())
        .unwrap()
}

/// The oversized write must fail cleanly: a precise error, no growth of the
/// device on behalf of an allocation that can never succeed, and a transaction
/// that can still commit everything else.
fn assert_rejected_without_growth(
    oversized: impl FnOnce(&shodh_redb::WriteTransaction) -> Result<(), StorageError>,
) {
    let device = Device::new();
    let db = small_region_db(&device);

    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert(&1, [1u8; 10].as_slice()).unwrap();
    }
    txn.commit().unwrap();

    let before = device.len().unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert(&2, [2u8; 10].as_slice()).unwrap();
    }
    let error = oversized(&txn).unwrap_err();
    assert!(
        matches!(error, StorageError::ValueTooLarge(_)),
        "expected ValueTooLarge, got {error:?}"
    );
    assert_eq!(device.len().unwrap(), before, "the device grew for nothing");
    {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert(&3, [3u8; 10].as_slice()).unwrap();
    }
    txn.commit().unwrap();
    drop(db);

    let mut db = small_region_db(&device);
    assert!(db.check_integrity().unwrap());
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    for key in 1..=3u64 {
        let expected = vec![u8::try_from(key).unwrap(); 10];
        assert_eq!(table.get(&key).unwrap().unwrap().value(), expected);
    }
    assert_eq!(table.len().unwrap(), 3);
}

#[test]
fn oversized_insert_is_rejected() {
    assert_rejected_without_growth(|txn| {
        let mut table = txn.open_table(TABLE).unwrap();
        table
            .insert(&9, vec![9u8; 2 * 1024 * KIB].as_slice())
            .map(|_| ())
    });
}

#[test]
fn oversized_insert_reserve_is_rejected() {
    assert_rejected_without_growth(|txn| {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert_reserve(&9, 2 * 1024 * KIB).map(|_| ())
    });
}

#[test]
fn oversized_multimap_insert_is_rejected() {
    assert_rejected_without_growth(|txn| {
        let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
        table
            .insert(&9, vec![9u8; 2 * 1024 * KIB].as_slice())
            .map(|_| ())
    });
}

/// Keys are copied into branch pages, after the leaf they came from has already
/// been replaced, so a key that only the leaf can hold must be refused too.
#[test]
fn oversized_key_is_rejected() {
    const BY_KEY: TableDefinition<&[u8], u64> = TableDefinition::new("region_key_test");
    assert_rejected_without_growth(|txn| {
        let mut table = txn.open_table(BY_KEY).unwrap();
        table.insert([9u8; 500 * KIB].as_slice(), &1).map(|_| ())
    });
}

/// Multimap values are keys of a subtree. The second value for a key converts
/// inline storage into a subtree, which allocates before it inserts.
#[test]
fn oversized_second_multimap_value_is_rejected() {
    assert_rejected_without_growth(|txn| {
        let mut table = txn.open_multimap_table(MULTIMAP).unwrap();
        table.insert(&9, [1u8; 8].as_slice()).unwrap();
        table
            .insert(&9, vec![9u8; 500 * KIB].as_slice())
            .map(|_| ())
    });
}

/// Every accepted size must work next to neighbours of any other size, through
/// inserts that split leaves and branches and removals that merge them.
#[test]
fn the_largest_accepted_keys_and_values_survive_splits_and_merges() {
    const BY_KEY: TableDefinition<&[u8], &[u8]> = TableDefinition::new("region_mixed_test");
    let largest_key = (1024 * KIB - 2 * 4096) / 4;
    let largest_pair = 1024 * KIB - 2 * 4096;
    let device = Device {
        bytes: Arc::new(std::sync::Mutex::new(Vec::with_capacity(64 * 1024 * KIB))),
    };
    let mut db = small_region_db(&device);

    let mut rows: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for i in 0..24u8 {
        let key_len = [4, largest_key, 2000, largest_key][usize::from(i % 4)];
        let value_len = match i % 6 {
            0 => largest_pair - key_len,
            1 | 2 => 10,
            _ => 3000,
        };
        // Scatter the leading byte so large and small rows interleave.
        rows.push((vec![i.wrapping_mul(97); key_len], vec![i; value_len]));
    }

    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(BY_KEY).unwrap();
        for (key, value) in &rows {
            table.insert(key.as_slice(), value.as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    assert!(db.check_integrity().unwrap());

    while !rows.is_empty() {
        let removed: Vec<_> = rows.drain(..rows.len().min(3)).collect();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(BY_KEY).unwrap();
            for (key, value) in &removed {
                let old = table.remove(key.as_slice()).unwrap().unwrap();
                assert!(old.value() == value);
            }
            for (key, value) in &rows {
                assert!(table.get(key.as_slice()).unwrap().unwrap().value() == value);
            }
        }
        txn.commit().unwrap();
        assert!(db.check_integrity().unwrap());
    }
}

/// The largest value a region can hold is still accepted: the check must reject
/// what cannot fit, and nothing else.
#[test]
fn a_value_that_fills_a_region_is_accepted() {
    let device = Device::new();
    let db = small_region_db(&device);
    let value = vec![0x5Au8; 1000 * KIB];
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert(&1, value.as_slice()).unwrap();
    }
    txn.commit().unwrap();
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert_eq!(table.get(&1).unwrap().unwrap().value(), value);
}
