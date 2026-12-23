//! The heap that a database needs does not depend on its size.
//!
//! CI also runs this on ARM64 Linux with a hard limit on the memory of the
//! process, and with more data (`LOW_MEMORY_ROWS`).

use shodh_redb::{
    Builder, ContentType, Database, ReadableDatabase, ReadableTable, ReadableTableMetadata,
    StoreOptions, TableDefinition,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("table");
const CACHE: usize = 4 * 1024 * 1024;

static USED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

fn add(size: usize) {
    let used = USED.fetch_add(size, Ordering::Relaxed) + size;
    PEAK.fetch_max(used, Ordering::Relaxed);
}

// SAFETY: every method forwards its arguments unchanged to `System`, which
// upholds the `GlobalAlloc` contract. Counting only touches atomics.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        add(layout.size());
        // SAFETY: the caller upholds `alloc`'s contract for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        add(layout.size());
        // SAFETY: the caller upholds `alloc_zeroed`'s contract for `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        add(new_size);
        USED.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller guarantees `ptr` came from this allocator with
        // `layout`, and this allocator only ever hands out `System` pointers.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: as for `realloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn create_tempfile() -> tempfile::NamedTempFile {
    if cfg!(target_os = "wasi") {
        tempfile::NamedTempFile::new_in("/tmp").unwrap()
    } else {
        tempfile::NamedTempFile::new().unwrap()
    }
}

fn open(path: &std::path::Path) -> Database {
    Builder::new().set_cache_size(CACHE).create(path).unwrap()
}

fn value(key: u64) -> [u8; 1000] {
    let mut value = [0; 1000];
    for (i, chunk) in value.chunks_mut(8).enumerate() {
        let word = (key + i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        chunk.copy_from_slice(&word.to_le_bytes()[..chunk.len()]);
    }
    value
}

/// Fills, changes, reads, verifies and reopens a database. Returns the size of
/// the file and the most heap used at once.
fn peak_heap(rows: u64) -> (u64, usize) {
    let file = create_tempfile();
    let before = USED.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);

    let mut db = open(file.path());
    let mut blobs = vec![];
    for start in (0..rows).step_by(2000) {
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(TABLE).unwrap();
            for key in start..start + 2000 {
                table.insert(key, value(key).as_slice()).unwrap();
            }
            if let Some(old) = start.checked_sub(2000) {
                table.retain_in(old..old + 500, |_, _| false).unwrap();
            }
        }
        let id = txn
            .store_blob(
                &value(start).repeat(200),
                ContentType::OctetStream,
                "blob",
                StoreOptions::default(),
            )
            .unwrap();
        blobs.push((id, start));
        txn.commit().unwrap();
    }
    drop(db);

    db = open(file.path());
    assert!(db.check_integrity().unwrap());
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert_eq!(table.len().unwrap(), rows - (rows / 2000 - 1) * 500);
    for entry in table.iter().unwrap() {
        let (key, found) = entry.unwrap();
        assert!(found.value() == value(key.value()));
    }
    for (id, start) in &blobs {
        let (content, _) = txn.get_blob(id).unwrap().unwrap();
        assert!(content == value(*start).repeat(200));
    }
    let len = file.as_file().metadata().unwrap().len();
    (len, PEAK.load(Ordering::Relaxed) - before)
}

#[test]
fn heap_does_not_grow_with_the_database() {
    let rows = std::env::var("LOW_MEMORY_ROWS").map_or(32_000, |rows| rows.parse().unwrap());
    let (small_file, small) = peak_heap(rows / 8);
    let (large_file, large) = peak_heap(rows);
    println!("{small} bytes of heap for a file of {small_file}, {large} for {large_file}");
    assert!(large_file > 4 * small_file);
    assert!(large_file > 6 * CACHE as u64);
    assert!(
        large < small + CACHE / 4,
        "{small} bytes of heap for a file of {small_file}, but {large} for {large_file}"
    );
}
