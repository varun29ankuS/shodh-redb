//! Version 0.4 stored blobs behind the pages of the database, later versions
//! store them in a table. The files in `tests/data` were written by the
//! published releases 0.4.0 and 0.6.0.

use shodh_redb::{
    BackendError, BlobId, Builder, ContentType, Database, DatabaseError, ReadableDatabase,
    ReadableTable, ReadableTableMetadata, StorageBackend, StoreOptions, TableDefinition,
};
use std::io;
use std::sync::{Arc, Mutex};

const TABLE: TableDefinition<u64, &str> = TableDefinition::new("table");
const PAGE: usize = 4096;

const FROM_0_4: &[u8] = include_bytes!("data/blobs-0.4.0.bin");
/// The same file, after version 0.6.0 has added three blobs
const FROM_0_4_AND_0_6: &[u8] = include_bytes!("data/blobs-0.4.0-then-0.6.0.bin");

/// The files hold the length and the pages that are not zero, each after its
/// index.
fn unpack(packed: &[u8]) -> Vec<u8> {
    let (len, pages) = packed.split_first_chunk::<8>().unwrap();
    let mut file = vec![0; usize::try_from(u64::from_le_bytes(*len)).unwrap()];
    for page in pages.chunks(4 + PAGE) {
        let (index, page) = page.split_first_chunk::<4>().unwrap();
        let start = u32::from_le_bytes(*index) as usize * PAGE;
        let len = PAGE.min(file.len() - start);
        file[start..start + len].copy_from_slice(&page[..len]);
    }
    file
}

fn data(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from(i / 7 % 251).unwrap() ^ seed)
        .collect()
}

/// Sequence number, label and content of each blob, as they were written.
fn blobs_from_0_4() -> Vec<(u64, &'static str, Vec<u8>)> {
    vec![
        (0, "first", data(1, 5000)),
        (1, "two chunks", data(2, 70_000)),
        (2, "same as first", data(1, 5000)),
        (3, "small", data(3, 100)),
        (4, "empty", Vec::new()),
    ]
}

// ---------------------------------------------------------------------------
// Storage that can lose power
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Op {
    Write(u64, Vec<u8>),
    SetLen(u64),
}

#[derive(Default)]
struct DiskState {
    /// What reads return
    current: Vec<u8>,
    /// What is certain to survive
    durable: Vec<u8>,
    /// What may or may not survive
    pending: Vec<Op>,
    remaining: Option<usize>,
    operations: usize,
}

const ONLY_HEADER: u64 = u64::MAX;

#[derive(Clone)]
struct Disk(Arc<Mutex<DiskState>>);

impl std::fmt::Debug for Disk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Disk").finish_non_exhaustive()
    }
}

fn apply(bytes: &mut Vec<u8>, op: &Op) {
    match op {
        Op::Write(offset, data) => {
            let start = usize::try_from(*offset).unwrap();
            // A write whose length change was lost
            if bytes.len() < start + data.len() {
                bytes.resize(start + data.len(), 0);
            }
            bytes[start..start + data.len()].copy_from_slice(data);
        }
        Op::SetLen(len) => bytes.resize(usize::try_from(*len).unwrap(), 0),
    }
}

impl Disk {
    fn new(bytes: Vec<u8>) -> Self {
        Self(Arc::new(Mutex::new(DiskState {
            durable: bytes.clone(),
            current: bytes,
            ..DiskState::default()
        })))
    }

    fn change(&self, op: Op) -> Result<(), BackendError> {
        let mut disk = self.0.lock().unwrap();
        disk.power()?;
        apply(&mut disk.current, &op);
        disk.pending.push(op);
        Ok(())
    }

    /// What is on the disk after losing power. Of the operations since the last
    /// sync, any may be missing. With `ONLY_HEADER`, it is all but the header.
    fn after_power_cut(&self, mut seed: u64) -> Vec<u8> {
        let disk = self.0.lock().unwrap();
        let mut bytes = disk.durable.clone();
        if seed == ONLY_HEADER {
            for op in &disk.pending {
                if matches!(op, Op::SetLen(_) | Op::Write(0, _)) {
                    apply(&mut bytes, op);
                }
            }
            return bytes;
        }
        seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for op in &disk.pending {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // File systems keep the order of length changes
            if matches!(op, Op::SetLen(_)) || seed % 3 != 0 {
                apply(&mut bytes, op);
            }
        }
        bytes
    }
}

impl DiskState {
    fn power(&mut self) -> Result<(), BackendError> {
        self.operations += 1;
        match &mut self.remaining {
            Some(0) => Err(io::Error::other("no power").into()),
            Some(remaining) => {
                *remaining -= 1;
                Ok(())
            }
            None => Ok(()),
        }
    }
}

impl StorageBackend for Disk {
    fn len(&self) -> Result<u64, BackendError> {
        Ok(self.0.lock().unwrap().current.len() as u64)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        let start = usize::try_from(offset).unwrap();
        out.copy_from_slice(&self.0.lock().unwrap().current[start..start + out.len()]);
        Ok(())
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.change(Op::SetLen(len))
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        let mut disk = self.0.lock().unwrap();
        disk.power()?;
        let disk = &mut *disk;
        for op in disk.pending.drain(..) {
            apply(&mut disk.durable, &op);
        }
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.change(Op::Write(offset, data.to_vec()))
    }
}

fn open(disk: &Disk) -> Result<Database, DatabaseError> {
    Builder::new()
        .set_cache_size(1024 * 1024)
        .set_blob_dedup(true)
        .set_blob_dedup_min_size(1000)
        .create_with_backend(disk.clone())
}

fn store(db: &Database, content: &[u8], label: &str) -> BlobId {
    let txn = db.begin_write().unwrap();
    let id = txn
        .store_blob(
            content,
            ContentType::OctetStream,
            label,
            StoreOptions::default(),
        )
        .unwrap();
    txn.commit().unwrap();
    id
}

fn read(db: &Database, id: &BlobId) -> Option<(String, Vec<u8>)> {
    let txn = db.begin_read().unwrap();
    txn.get_blob(id)
        .unwrap()
        .map(|(content, meta)| (meta.label_str().to_string(), content))
}

/// The ids of all blobs, in the order of their sequence numbers.
fn all_ids(db: &Database) -> Vec<BlobId> {
    let txn = db.begin_read().unwrap();
    let mut ids: Vec<BlobId> = txn
        .blobs_in_time_range(0, u64::MAX)
        .unwrap()
        .into_iter()
        .map(|(key, _)| key.blob_id)
        .collect();
    ids.sort_by_key(|id| id.sequence);
    ids
}

fn assert_0_4_content(db: &Database, context: &str) {
    let ids = all_ids(db);
    let expected = blobs_from_0_4();
    assert_eq!(ids.len(), expected.len(), "{context}");
    for (id, (sequence, label, content)) in ids.iter().zip(expected) {
        assert_eq!(id.sequence, sequence, "{context}");
        let (stored_label, stored) = read(db, id).unwrap();
        assert_eq!(stored_label, label, "{context}");
        assert!(stored == content, "{context}: content of {label}");
    }
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(TABLE).unwrap();
    assert_eq!(table.len().unwrap(), 50, "{context}");
    for entry in table.iter().unwrap() {
        assert_eq!(entry.unwrap().1.value(), "from 0.4", "{context}");
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn blobs_from_0_4_can_be_read() {
    let disk = Disk::new(unpack(FROM_0_4));
    for open_number in 0..3 {
        let mut db = open(&disk).unwrap();
        assert_0_4_content(&db, &format!("open {open_number}"));
        assert!(db.check_integrity().unwrap());
    }
    // The space of the old copy is given back
    let len = disk.0.lock().unwrap().current.len();
    let before = unpack(FROM_0_4).len();
    assert!(len <= before * 2, "{len} bytes, {before} before");
}

#[test]
#[cfg(not(target_os = "wasi"))]
fn read_only_access_explains_what_to_do() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), unpack(FROM_0_4)).unwrap();
    let db = shodh_redb::ReadOnlyDatabase::open(file.path()).unwrap();
    let txn = db.begin_read().unwrap();
    assert_eq!(txn.open_table(TABLE).unwrap().len().unwrap(), 50);
    let (key, _) = txn.blobs_in_time_range(0, u64::MAX).unwrap()[0].clone();
    let error = txn.get_blob(&key.blob_id).unwrap_err().to_string();
    assert!(error.contains("open the database for writing"), "{error}");
}

#[test]
fn new_blobs_do_not_replace_old_ones() {
    let disk = Disk::new(unpack(FROM_0_4));
    let db = open(&disk).unwrap();
    let new: Vec<BlobId> = (0..10).map(|i| store(&db, &data(i, 6000), "new")).collect();
    for (i, id) in new.iter().enumerate() {
        assert!(id.sequence >= 5, "{id:?}");
        let expected = data(u8::try_from(i).unwrap(), 6000);
        assert!(read(&db, id).unwrap().1 == expected);
        let txn = db.begin_write().unwrap();
        assert!(txn.delete_blob(id).unwrap());
        txn.commit().unwrap();
    }
    assert_0_4_content(&db, "after adding and deleting blobs");
}

#[test]
fn old_blobs_share_content_until_the_last_is_deleted() {
    let disk = Disk::new(unpack(FROM_0_4));
    let mut db = open(&disk).unwrap();
    let content = data(1, 5000);
    let third = store(&db, &content, "third with this content");
    let mut same = vec![third];
    same.extend(
        all_ids(&db)
            .into_iter()
            .filter(|id| id.sequence == 0 || id.sequence == 2),
    );
    assert_eq!(same.len(), 3);
    while let Some(id) = same.pop() {
        let txn = db.begin_write().unwrap();
        assert!(txn.delete_blob(&id).unwrap());
        txn.commit().unwrap();
        assert!(read(&db, &id).is_none());
        for other in &same {
            assert!(read(&db, other).unwrap().1 == content);
        }
    }
    let again = store(&db, &content, "again");
    assert!(read(&db, &again).unwrap().1 == content);
    assert!(db.check_integrity().unwrap());
}

/// Version 0.6 could not read the old blobs and started numbering from zero.
#[test]
fn a_file_that_0_6_has_changed_is_repaired() {
    let disk = Disk::new(unpack(FROM_0_4_AND_0_6));
    for _ in 0..2 {
        let mut db = open(&disk).unwrap();
        let mut found: Vec<(String, Vec<u8>)> =
            all_ids(&db).iter().filter_map(|id| read(&db, id)).collect();
        found.sort();
        found.dedup();
        let mut expected: Vec<(String, Vec<u8>)> = blobs_from_0_4()
            .into_iter()
            // 0.6 has replaced this one with "first again", which has the same id
            .filter(|(_, label, _)| *label != "same as first")
            .map(|(_, label, content)| (label.to_string(), content))
            .collect();
        expected.push(("added by 0.6".into(), data(5, 3000)));
        expected.push(("same as added".into(), data(5, 3000)));
        expected.push(("first again".into(), data(1, 5000)));
        expected.sort();
        assert!(
            found == expected,
            "found {:?}",
            found.iter().map(|(label, _)| label).collect::<Vec<_>>()
        );
        assert!(db.check_integrity().unwrap());
    }
}

#[test]
fn a_damaged_old_blob_does_not_affect_others() {
    let mut file = unpack(FROM_0_4);
    let content = data(2, 70_000);
    let start = file
        .windows(200)
        .position(|window| *window == content[..200])
        .unwrap();
    file[start + 100] ^= 1;
    let db = open(&Disk::new(file)).unwrap();
    for id in all_ids(&db) {
        let result = db.begin_read().unwrap().get_blob(&id);
        assert_eq!(result.is_err(), id.sequence == 1, "{id:?}");
    }
    let new = store(&db, &content, "stored again");
    assert!(read(&db, &new).unwrap().1 == content);
}

#[test]
fn power_cuts_while_converting_lose_nothing() {
    for (name, packed) in [("0.4", FROM_0_4), ("0.4 then 0.6", FROM_0_4_AND_0_6)] {
        let original = unpack(packed);
        let disk = Disk::new(original.clone());
        let reference = open(&disk).unwrap();
        let operations = disk.0.lock().unwrap().operations;
        let expected: Vec<_> = all_ids(&reference)
            .iter()
            .map(|id| (*id, read(&reference, id)))
            .collect();
        drop(reference);

        for cut in 0..operations {
            for seed in [0, 1, 2, ONLY_HEADER] {
                let context = format!("{name}, cut after {cut} of {operations}, seed {seed}");
                let disk = Disk::new(original.clone());
                disk.0.lock().unwrap().remaining = Some(cut);
                // Only cutting off unused space at the very end is optional
                assert!(open(&disk).is_err() || cut + 5 > operations, "{context}");
                // Fails a second time soon after
                let image = disk.after_power_cut(seed);
                let second = Disk::new(image);
                second.0.lock().unwrap().remaining = Some(cut / 2 + 3);
                drop(open(&second));

                let last = Disk::new(second.after_power_cut(seed.wrapping_add(7)));
                let mut db = open(&last).unwrap_or_else(|e| panic!("{context}: {e}"));
                for (id, blob) in &expected {
                    assert!(read(&db, id) == *blob, "{context}: {id:?}");
                }
                assert!(db.check_integrity().unwrap(), "{context}");
            }
        }
    }
}
