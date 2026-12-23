//! Opening and using a damaged or crafted file may fail, but must not panic,
//! overflow the stack or run forever.
#![cfg(not(target_os = "wasi"))]

use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{
    BackendError, Builder, Database, MultimapTableDefinition, ReadableDatabase, ReadableTable,
    StorageBackend, TableDefinition,
};
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PAGE: usize = 4096;
const BRANCH: u8 = 2;
const LEAF: u8 = 1;
/// A case normally takes a few hundredths of a second.
const TIME_LIMIT: Duration = Duration::from_secs(20);

const OTHER: TableDefinition<u64, &[u8]> = TableDefinition::new("other");
const FIXED: TableDefinition<u64, u64> = TableDefinition::new("fixed");
const VARIABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("variable");
const MULTIMAP: MultimapTableDefinition<u64, &[u8]> = MultimapTableDefinition::new("multimap");

#[derive(Debug, Clone)]
struct SharedBackend(Arc<InMemoryBackend>);

impl StorageBackend for SharedBackend {
    fn len(&self) -> Result<u64, BackendError> {
        self.0.len()
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.0.read(offset, out)
    }
    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.0.set_len(len)
    }
    fn sync_data(&self) -> Result<(), BackendError> {
        self.0.sync_data()
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.0.write(offset, data)
    }
}

fn builder() -> Builder {
    let mut builder = Builder::new();
    builder.set_cache_size(256 * 1024);
    builder
}

fn image(quick_repair: bool) -> Vec<u8> {
    let backend = SharedBackend(Arc::new(InMemoryBackend::new()));
    {
        let db = builder().create_with_backend(backend.clone()).unwrap();
        for round in 0..3u64 {
            let mut txn = db.begin_write().unwrap();
            txn.set_quick_repair(quick_repair);
            {
                let mut fixed = txn.open_table(FIXED).unwrap();
                let mut variable = txn.open_table(VARIABLE).unwrap();
                let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
                for i in 0..600u64 {
                    fixed.insert(&i, &(i + round)).unwrap();
                    let value = vec![u8::try_from(i % 251).unwrap(); (i % 90) as usize];
                    variable
                        .insert(format!("key{i:05}").as_str(), value.as_slice())
                        .unwrap();
                    multimap
                        .insert(&(i % 5), format!("value{i:040}").as_bytes())
                        .unwrap();
                }
            }
            txn.commit().unwrap();
        }
    }
    let mut image = vec![0; usize::try_from(backend.len().unwrap()).unwrap()];
    backend.read(0, &mut image).unwrap();
    image
}

fn open(image: &[u8]) -> Result<Database, shodh_redb::DatabaseError> {
    let backend = InMemoryBackend::new();
    backend.set_len(image.len() as u64).unwrap();
    backend.write(0, image).unwrap();
    builder().create_with_backend(backend)
}

/// Uses everything in the file. Errors are expected, and are ignored so that
/// later steps still run.
///
/// Returns whether the file could be opened.
fn exercise(image: &[u8]) -> bool {
    let Ok(mut db) = open(image) else {
        return false;
    };
    if let Ok(txn) = db.begin_read() {
        if let Ok(table) = txn.open_table(FIXED) {
            for key in (0..600).step_by(37) {
                let _ = table.get(&key).map(|v| v.map(|v| v.value()));
            }
            let _ = table
                .first()
                .map(|x| x.map(|(k, v)| (k.value(), v.value())));
            let _ = table.last().map(|x| x.map(|(k, v)| (k.value(), v.value())));
            // A damaged tree can repeat entries, so do not rely on the end.
            for entry in table.iter().into_iter().flatten().take(2000) {
                let Ok((k, v)) = entry else { break };
                let _ = (k.value(), v.value());
            }
            for entry in table.range(100..).into_iter().flatten().rev().take(2000) {
                let Ok((k, v)) = entry else { break };
                let _ = (k.value(), v.value());
            }
        }
        if let Ok(table) = txn.open_table(VARIABLE) {
            for entry in table.iter().into_iter().flatten().take(2000) {
                let Ok((_, v)) = entry else { break };
                let _ = v.value().len();
            }
        }
        if let Ok(table) = txn.open_multimap_table(MULTIMAP) {
            for key in 0..5 {
                for entry in table.get(&key).into_iter().flatten().take(2000) {
                    let Ok(v) = entry else { break };
                    let _ = v.value().len();
                }
            }
        }
    }
    if let Ok(txn) = db.begin_write() {
        if let Ok(mut table) = txn.open_table(FIXED) {
            for key in (0..700).step_by(29) {
                let _ = table.insert(&key, &1);
                let _ = table.remove(&(key + 1));
            }
            if let Ok(Some(mut v)) = table.get_mut(&58) {
                let _ = v.insert(&2);
            }
            let _ = table.pop_first();
            let _ = table.pop_last();
        }
        if let Ok(mut table) = txn.open_multimap_table(MULTIMAP) {
            let _ = table.insert(&1, [1; 50].as_slice());
            let _ = table.remove(&2, format!("value{:040}", 7).as_bytes());
            let _ = table.remove_all(&3).map(|x| x.take(2000).count());
        }
        if let Ok(mut table) = txn.open_table(VARIABLE) {
            let _ = table.insert("key00100", [3; 700].as_slice());
            let _ = table.remove("key00200");
        }
        let _ = txn.commit();
    }
    let _ = db.check_integrity();
    true
}

fn next(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    usize::try_from(*state >> 33).unwrap()
}

/// Changes a few bytes, mostly where pages keep their structure.
fn damage(pristine: &[u8], seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for _ in 0..4 {
        next(&mut state);
    }
    let used: Vec<usize> = (PAGE..=pristine.len() - PAGE)
        .step_by(PAGE)
        .filter(|&p| pristine[p..p + PAGE].iter().any(|b| *b != 0))
        .collect();
    let mut image = pristine.to_vec();
    for _ in 0..=next(&mut state) % 4 {
        let page = used[next(&mut state) % used.len()];
        let within = match next(&mut state) % 4 {
            0 => next(&mut state) % 8,
            1 => next(&mut state) % 64,
            2 => next(&mut state) % 600,
            _ => next(&mut state) % PAGE,
        };
        let value = match next(&mut state) % 4 {
            0 => 0,
            1 => 0xff,
            2 => image[page + within] ^ (1 << (next(&mut state) % 8)),
            _ => u8::try_from(next(&mut state) % 256).unwrap(),
        };
        image[page + within] = value;
    }
    image
}

#[test]
fn damaged_pages_do_not_panic() {
    let setting = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(default)
    };
    let first = setting("CRAFTED_FILE_FIRST_CASE", 0);
    let cases = setting("CRAFTED_FILE_CASES", 100);
    // These used to panic
    let known = [288, 426, 469, 604, 662, 811, 1424, 1467, 1755, 1769];
    let images = [image(false), image(true)];
    // Not in the loop below, where panics are recorded instead of shown
    let damaged: Vec<(u64, Vec<u8>)> = images
        .iter()
        .flat_map(|pristine| {
            (first..first + cases)
                .chain(known)
                .map(move |case| (case, damage(pristine, case)))
        })
        .collect();
    let locations: Arc<Mutex<BTreeMap<String, (usize, u64)>>> = Arc::default();
    let seed = Arc::new(Mutex::new(0));
    let (hook_locations, hook_seed) = (locations.clone(), seed.clone());
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let message = info.to_string();
        let seed = *hook_seed.lock().unwrap();
        let key = info.location().map(ToString::to_string).unwrap_or_default();
        hook_locations
            .lock()
            .unwrap()
            .entry(format!("{key}: {message}").chars().take(220).collect())
            .or_insert((0, seed))
            .0 += 1;
    }));
    let started = Arc::new(Mutex::new((0, Instant::now())));
    let watched = started.clone();
    let (stop, stopped) = std::sync::mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        while stopped.recv_timeout(Duration::from_millis(500)) == Err(RecvTimeoutError::Timeout) {
            let (case, since) = *watched.lock().unwrap();
            if since.elapsed() > TIME_LIMIT {
                eprintln!("case {case} is still running after {TIME_LIMIT:?}");
                std::process::exit(101);
            }
        }
    });
    let mut opened = 0;
    for (case, image) in &damaged {
        *seed.lock().unwrap() = *case;
        *started.lock().unwrap() = (*case, Instant::now());
        opened += usize::from(catch_unwind(AssertUnwindSafe(|| exercise(image))).unwrap_or(true));
    }
    std::panic::set_hook(previous);
    drop(stop);
    watchdog.join().unwrap();
    let locations = locations.lock().unwrap();
    eprintln!("{opened} of {} files could be opened", damaged.len());
    // Otherwise the code behind opening was not tested
    assert!(opened * 4 > damaged.len());
    assert!(locations.is_empty(), "{locations:#?}");
}

/// Every branch page of a table points to itself.
#[test]
fn a_branch_that_is_its_own_child_is_an_error() {
    let pristine = image(false);
    let mut image = pristine.clone();
    let pages = image.len() / PAGE;
    // Child pointers count pages from the start of the region's data. Find
    // that by looking for the only offset at which every child is a tree page.
    let children = |image: &[u8], page: usize| -> (usize, Vec<u64>) {
        let start = page * PAGE;
        let count = usize::from(u16::from_le_bytes([image[start + 2], image[start + 3]])) + 1;
        let first = start + 8 + 16 * count;
        let numbers = (0..count)
            .map(|i| u64::from_le_bytes(image[first + 8 * i..][..8].try_into().unwrap()))
            .collect();
        (first, numbers)
    };
    let branches: Vec<usize> = (1..pages)
        .filter(|p| {
            let start = p * PAGE;
            let count = usize::from(u16::from_le_bytes([image[start + 2], image[start + 3]]));
            image[start] == BRANCH && (1..150).contains(&count)
        })
        .collect();
    let base = (1..pages)
        .find(|base| {
            branches.iter().all(|&branch| {
                children(&image, branch).1.iter().all(|child| {
                    let page = base + usize::try_from(child & 0xf_ffff).unwrap();
                    page < pages && [LEAF, BRANCH].contains(&image[page * PAGE])
                })
            })
        })
        .unwrap();
    assert!(!branches.is_empty());
    for &branch in &branches {
        let (first, numbers) = children(&image, branch);
        let itself = u64::try_from(branch - base).unwrap();
        for i in 0..numbers.len() {
            image[first + 8 * i..][..8].copy_from_slice(&itself.to_le_bytes());
        }
    }
    // Damage the file after opening it, since a debug build walks all trees then
    let backend = SharedBackend(Arc::new(InMemoryBackend::new()));
    backend.set_len(pristine.len() as u64).unwrap();
    backend.write(0, &pristine).unwrap();
    let db = Builder::new()
        .set_cache_size(0)
        .create_with_backend(backend.clone())
        .unwrap();
    let txn = db.begin_read().unwrap();
    for branch in branches {
        let page = branch * PAGE;
        backend
            .write(page as u64, &image[page..page + PAGE])
            .unwrap();
    }
    let table = txn.open_table(FIXED).unwrap();
    assert!(table.get(&5).is_err());
    assert!(table.first().is_err());
    assert!(table.last().is_err());
    assert!(table.iter().is_err());
    assert!(table.range(5..).is_err());
    drop((table, txn, db));
    exercise(&image);
}

/// Opening a database normally does not verify it. If the saved list of free
/// pages is damaged, later writes must still not overwrite pages in use.
#[test]
fn damaged_free_page_list_does_not_overwrite_data() {
    fn content(db: &Database) -> Option<Vec<(u64, u64)>> {
        let table = db.begin_read().ok()?.open_table(FIXED).ok()?;
        table
            .iter()
            .ok()?
            .map(|entry| entry.ok().map(|(k, v)| (k.value(), v.value())))
            .collect()
    }

    /// The database if it could be opened after rebuilding the list.
    fn open_and_rebuild(damaged: &[u8]) -> Option<Database> {
        let backend = InMemoryBackend::new();
        backend.set_len(damaged.len() as u64).unwrap();
        backend.write(0, damaged).unwrap();
        let rebuilt = Arc::new(Mutex::new(false));
        let callback = rebuilt.clone();
        let db = builder()
            .set_repair_callback(move |_| *callback.lock().unwrap() = true)
            .create_with_backend(backend)
            .ok()?;
        let rebuilt = *rebuilt.lock().unwrap();
        rebuilt.then_some(db)
    }

    let pristine = image(true);
    let expected = content(&open(&pristine).unwrap()).unwrap();
    let mut rebuilt = 0;
    for page in 1..pristine.len() / 4096 {
        let page = page * 4096..(page + 1) * 4096;
        let used: Vec<usize> = page.filter(|i| pristine[*i] != 0).collect();
        if used.len() < 8 {
            continue;
        }
        let damage = |offset: usize| {
            let mut damaged = pristine.clone();
            damaged[offset] = !damaged[offset];
            open_and_rebuild(&damaged)
        };
        // Only pages with the list matter here
        if [4, 3, 2]
            .iter()
            .all(|n| damage(used[used.len() / n]).is_none())
        {
            continue;
        }
        for offset in used.iter().skip(1).step_by(used.len().div_ceil(20)) {
            let Some(db) = damage(*offset) else { continue };
            assert!(content(&db).as_ref() == Some(&expected), "offset {offset}");
            rebuilt += 1;
            for round in 0..3 {
                let txn = db.begin_write().unwrap();
                {
                    let mut table = txn.open_table(OTHER).unwrap();
                    for i in 0..100 {
                        table.insert(&i, [round; 300].as_slice()).unwrap();
                    }
                }
                txn.commit().unwrap();
            }
            assert!(content(&db).as_ref() == Some(&expected), "offset {offset}");
        }
    }
    // Damage to the list alone does not make the data inaccessible
    assert!(rebuilt > 0);
}
