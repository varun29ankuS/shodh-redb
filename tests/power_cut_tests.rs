//! Cuts the power at every write, sync and length change of a workload, on a disk
//! that loses any part of what has not been synced. Whatever is left has to open,
//! with everything that was committed durably, and nothing that is half done.

mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BlobId, Builder, ContentType, Database, Durability, Error, MultimapTableDefinition,
    ReadableDatabase, ReadableMultimapTable, ReadableTable, StoreOptions, TableDefinition,
    TableError,
};
use std::collections::BTreeMap;

const ITEMS: TableDefinition<u64, &[u8]> = TableDefinition::new("items");
const RENAMED: TableDefinition<u64, &[u8]> = TableDefinition::new("renamed");
const MULTIMAP: MultimapTableDefinition<u64, u64> = MultimapTableDefinition::new("multimap");

/// All content of the database
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Content {
    items: BTreeMap<u64, Vec<u8>>,
    renamed: BTreeMap<u64, Vec<u8>>,
    multimap: Vec<(u64, u64)>,
    blobs: Vec<Vec<u8>>,
}

fn open(disk: &Disk, compress: bool) -> Result<Database, Error> {
    let mut builder = Builder::new();
    // Small, so that pages are also written before a commit
    builder.set_cache_size(64 * 1024);
    builder.set_region_size(1024 * 1024);
    if compress {
        #[cfg(feature = "compression_lz4")]
        builder.set_compression(shodh_redb::CompressionConfig::Lz4);
    }
    Ok(builder.create_with_backend(disk.clone())?)
}

fn read(db: &Database, blobs: &[BlobId]) -> Result<Content, Error> {
    let txn = db.begin_read()?;
    let table = |definition: TableDefinition<u64, &[u8]>| -> Result<BTreeMap<u64, Vec<u8>>, Error> {
        let table = match txn.open_table(definition) {
            Err(TableError::TableDoesNotExist(_)) => return Ok(BTreeMap::new()),
            table => table?,
        };
        let mut content = BTreeMap::new();
        for entry in table.iter()? {
            let (key, value) = entry?;
            content.insert(key.value(), value.value().to_vec());
        }
        Ok(content)
    };
    let mut content = Content {
        items: table(ITEMS)?,
        renamed: table(RENAMED)?,
        ..Content::default()
    };
    match txn.open_multimap_table(MULTIMAP) {
        Err(TableError::TableDoesNotExist(_)) => {}
        table => {
            for entry in table?.iter()? {
                let (key, values) = entry?;
                for value in values {
                    content.multimap.push((key.value(), value?.value()));
                }
            }
        }
    }
    for id in blobs {
        if let Some((data, _)) = txn.get_blob(id)? {
            content.blobs.push(data);
        }
    }
    Ok(content)
}

fn value(step: u64, key: u64) -> Vec<u8> {
    let len = match (step + key) % 7 {
        0 => 9000,
        1 => 0,
        x => x * 90,
    };
    (0..len).map(|i| (i * 31 + step * 7 + key) as u8).collect()
}

struct Commit {
    /// The content of the database afterwards
    content: Content,
    /// The operations of the disk before it began. The commit can only survive
    /// if the power fails later.
    begin: usize,
    /// The operations when it was durable, if it is. The commit must survive if
    /// the power fails later.
    durable: Option<usize>,
}

/// What the workload has done, starting with the empty database
#[derive(Default)]
struct Progress {
    commits: Vec<Commit>,
    blobs: Vec<BlobId>,
}

impl Progress {
    fn content(&self) -> &Content {
        &self.commits.last().unwrap().content
    }

    fn begin(&mut self, disk: &Disk, content: Content) {
        self.commits.push(Commit {
            content,
            begin: disk.operations(),
            durable: None,
        });
    }

    fn durable(&mut self, disk: &Disk) {
        self.commits.last_mut().unwrap().durable = Some(disk.operations());
    }
}

/// Every step is one commit.
fn workload(
    db: &mut Database,
    disk: &Disk,
    progress: &mut Progress,
    steps: u64,
) -> Result<(), Error> {
    progress.begin(disk, read(db, &[])?);
    progress.durable(disk);
    let first = (progress.content().items.len() + progress.content().renamed.len()) as u64;
    let mut savepoint = None;
    for step in first..first + steps {
        let mut content = progress.content().clone();
        let mut txn = db.begin_write()?;
        let durable = step % 3 != 1 || step % 8 == 5;
        if !durable {
            txn.set_durability(Durability::None).unwrap();
        }
        txn.set_two_phase_commit(step % 5 == 0);
        txn.set_quick_repair(step % 7 == 0);
        if step % 8 == 2 {
            // Fails if the transaction is not durable
            if txn.persistent_savepoint().is_ok() {
                savepoint = Some(content.clone());
            }
        }
        {
            let mut items = txn.open_table(ITEMS)?;
            for key in 0..12 {
                let key = (step * 5 + key * 3) % 60;
                let value = value(step, key);
                items.insert(key, value.as_slice())?;
                content.items.insert(key, value);
            }
            for key in 0..5 {
                let key = (step * 11 + key) % 60;
                items.remove(key)?;
                content.items.remove(&key);
            }
        }
        {
            let mut multimap = txn.open_multimap_table(MULTIMAP)?;
            for i in 0..40 {
                let entry = (step % 3, step * 40 + i);
                multimap.insert(entry.0, entry.1)?;
                content.multimap.push(entry);
            }
            if step % 4 == 3 {
                multimap.remove_all(step % 3)?;
                content.multimap.retain(|(key, _)| *key != step % 3);
            }
            content.multimap.sort_unstable();
        }
        if step % 6 == 4 {
            // Renamed in the transaction that has changed it
            txn.delete_table(RENAMED)?;
            txn.rename_table(ITEMS, RENAMED)?;
            content.renamed = std::mem::take(&mut content.items);
        }
        if step % 5 == 1 {
            let data = vec![step as u8; 70_000];
            let id = txn.store_blob(
                &data,
                ContentType::OctetStream,
                "blob",
                StoreOptions::default(),
            )?;
            progress.blobs.push(id);
            content.blobs.push(data);
        }
        progress.begin(disk, content);
        txn.commit()?;
        if durable {
            progress.durable(disk);
        }

        if step % 8 == 5 {
            let mut txn = db.begin_write()?;
            let ids: Vec<u64> = txn.list_persistent_savepoints()?.collect();
            // A savepoint from before a power cut stays
            if let (Some(id), Some(mut content)) = (ids.first(), savepoint.take()) {
                let restored = txn.get_persistent_savepoint(*id)?;
                txn.restore_savepoint(&restored)?;
                txn.delete_persistent_savepoint(*id)?;
                // Blobs are not part of a savepoint
                content.blobs.clone_from(&progress.content().blobs);
                progress.begin(disk, content);
                txn.commit()?;
                progress.durable(disk);
            } else {
                txn.abort()?;
            }
            db.compact()?;
        }
    }
    Ok(())
}

/// Checks what is left after losing power after `cut` operations, and returns
/// the content.
fn check(
    image: Vec<u8>,
    progress: &Progress,
    cut: usize,
    compress: bool,
    context: &str,
) -> Content {
    let disk = Disk::new(image);
    let mut db = open(&disk, compress).unwrap_or_else(|e| panic!("{context}: does not open: {e}"));
    let content = read(&db, &progress.blobs).unwrap_or_else(|e| panic!("{context}: {e}"));
    let commits = &progress.commits;
    let oldest = commits
        .iter()
        .rposition(|commit| commit.durable.is_some_and(|durable| durable <= cut))
        .unwrap();
    let survived = commits
        .iter()
        .rposition(|commit| commit.begin <= cut && commit.content == content);
    match survived {
        Some(i) if i >= oldest => {}
        Some(i) => panic!("{context}: back at commit {i}, but {oldest} was durable"),
        None => panic!("{context}: not the content of any commit"),
    }
    assert!(db.check_integrity().unwrap(), "{context}: damaged");

    // It can still be used
    let mut later = Progress::default();
    workload(&mut db, &disk, &mut later, 2).unwrap_or_else(|e| panic!("{context}: then {e}"));
    assert!(
        read(&db, &later.blobs).unwrap() == *later.content(),
        "{context}: later"
    );
    assert!(db.check_integrity().unwrap(), "{context}: damaged later");
    content
}

/// Checks every cut for which `cut % parts == part`.
fn cut_everywhere(compress: bool, part: usize, parts: usize) {
    let disk = Disk::new(vec![]);
    let mut db = open(&disk, compress).unwrap();
    let mut progress = Progress::default();
    workload(&mut db, &disk, &mut progress, 14).unwrap();
    drop(db);
    let operations = disk.operations();
    assert!(operations > 300, "{operations}");

    let mut cuts = disk.power_cuts();
    for cut in (progress.commits[0].begin..=operations).filter(|cut| cut % parts == part) {
        cuts.advance_to(cut);
        let seed = cut as u64 * 10;
        for loss in [
            Loss::Nothing,
            Loss::Everything,
            Loss::Random(seed),
            Loss::Random(seed + 1),
        ] {
            let context = format!("cut after {cut} of {operations}, {loss:?}");
            let image = cuts.image(loss);
            // The power fails again while recovering
            let again = cut % 9;
            let second = Disk::new(image.clone());
            second.cut_power_after(again);
            drop(open(&second, compress));
            let twice = second.after_power_cut(Loss::Random(seed + 2));
            let content = check(image, &progress, cut, compress, &context);
            let context = format!("{context}, again after {again}");
            assert!(
                content == check(twice, &progress, cut, compress, &context),
                "{context}"
            );
        }
    }
}

#[test]
fn power_cut_at_every_operation_1() {
    cut_everywhere(false, 0, 3);
}

#[test]
fn power_cut_at_every_operation_2() {
    cut_everywhere(false, 1, 3);
}

#[test]
fn power_cut_at_every_operation_3() {
    cut_everywhere(false, 2, 3);
}

#[test]
#[cfg(feature = "compression_lz4")]
fn power_cut_with_compression() {
    cut_everywhere(true, 0, 4);
}

// Pages of non-durable commits are neither lost nor used twice, and
// `check_integrity` makes the commits durable.
#[test]
fn check_integrity_keeps_non_durable_commits() {
    let disk = Disk::new(vec![]);
    let mut db = open(&disk, false).unwrap();
    let insert = |db: &Database, keys: std::ops::Range<u64>| {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(Durability::None).unwrap();
        for key in keys {
            let mut table = txn.open_table(ITEMS).unwrap();
            table.insert(key, key.to_le_bytes().as_slice()).unwrap();
        }
        txn.commit().unwrap();
    };
    for start in [0, 1000, 2000, 3000] {
        insert(&db, start..start + 500);
        insert(&db, start + 500..start + 1000);
        assert!(db.check_integrity().unwrap());
        assert!(db.check_integrity().unwrap());

        let disk = Disk::new(disk.after_power_cut(Loss::Everything));
        for db in [&db, &open(&disk, false).unwrap()] {
            let content = read(db, &[]).unwrap();
            assert_eq!(content.items.len() as u64, start + 1000);
            for (key, value) in content.items {
                assert_eq!(value, key.to_le_bytes());
            }
        }
    }
}
