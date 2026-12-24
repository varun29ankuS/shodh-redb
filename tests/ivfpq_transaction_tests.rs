//! Vector indexes of different dimensions, a table and a blob that are created and
//! changed together: after an abort, or a power cut at any time, either all of the
//! changes of a transaction are there or none.

// Not all of it is needed here
#[allow(dead_code)]
mod common;

use common::{Disk, Loss};
use shodh_redb::{
    BlobId, Builder, ContentType, Database, DistanceMetric, Error, IvfPqIndexDefinition,
    ReadableDatabase, ReadableTable, SearchParams, StoreOptions, TableDefinition, TableError,
    TableHandle, WriteTransaction,
};
use std::collections::BTreeMap;

const TEXT: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("text", 384, 4, 8, DistanceMetric::Cosine).with_raw_vectors();
const IMAGES: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("images", 1024, 2, 8, DistanceMetric::EuclideanSq).with_raw_vectors();
const NOTES: TableDefinition<&str, u64> = TableDefinition::new("notes");

fn vector(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn dim(index: &IvfPqIndexDefinition) -> usize {
    index.to_config().dim as usize
}

/// All vectors of an index, by the seed of their content
type Vectors = BTreeMap<u64, u64>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Content {
    // `None` if the index does not exist
    text: Option<Vectors>,
    images: Option<Vectors>,
    notes: Option<BTreeMap<String, u64>>,
    blobs: Vec<Vec<u8>>,
}

fn open(disk: &Disk) -> Result<Database, Error> {
    let mut builder = Builder::new();
    // Small, so that pages are also written before a commit
    builder.set_cache_size(256 * 1024);
    builder.set_region_size(4 * 1024 * 1024);
    Ok(builder.create_with_backend(disk.clone())?)
}

/// Finds every vector that has ever been inserted, and checks that no other is found.
fn read_index(db: &Database, index: &IvfPqIndexDefinition) -> Result<Option<Vectors>, Error> {
    let txn = db.begin_read()?;
    // Not even one of its tables may be left
    let tables = format!("__ivfpq:{}:", index.name());
    if !txn.list_tables()?.any(|x| x.name().starts_with(&tables)) {
        return Ok(None);
    }
    let reader = txn.open_ivfpq_index(index)?;
    let mut params = SearchParams::top_k(100);
    params.nprobe = u32::MAX;
    params.candidates = 100;
    params.rerank = true;
    let mut vectors = Vectors::new();
    for seed in 0..SEEDS {
        let found = reader.search(&txn, &vector(seed, dim(index)), &params)?;
        assert_eq!(found.len() as u64, reader.config().num_vectors);
        // Reranked with the vectors themselves, so the distance is exact
        for neighbor in found.iter().filter(|x| x.distance.abs() < 1e-4) {
            assert_eq!(vectors.insert(neighbor.key, seed), None);
        }
    }
    assert_eq!(vectors.len() as u64, reader.config().num_vectors);
    Ok(Some(vectors))
}

fn read(db: &Database, blobs: &[BlobId]) -> Result<Content, Error> {
    let txn = db.begin_read()?;
    let notes = match txn.open_table(NOTES) {
        Err(TableError::TableDoesNotExist(_)) => None,
        table => {
            let mut notes = BTreeMap::new();
            for entry in table?.iter()? {
                let (key, value) = entry?;
                notes.insert(key.value().to_string(), value.value());
            }
            Some(notes)
        }
    };
    let mut content = Content {
        text: read_index(db, &TEXT)?,
        images: read_index(db, &IMAGES)?,
        notes,
        blobs: vec![],
    };
    for id in blobs {
        if let Some((data, _)) = txn.get_blob(id)? {
            content.blobs.push(data);
        }
    }
    Ok(content)
}

const SEEDS: u64 = 24;

/// Creates everything the first time, and changes everything the second time.
fn change(
    txn: &WriteTransaction,
    content: &mut Content,
    blobs: &mut Vec<BlobId>,
) -> Result<(), Error> {
    let create = content.text.is_none();
    {
        // All are open at the same time
        let mut text = txn.open_ivfpq_index(&TEXT)?;
        let mut images = txn.open_ivfpq_index(&IMAGES)?;
        let mut notes = txn.open_table(NOTES)?;
        let noted = content.notes.get_or_insert_default();
        for (index, vectors) in [
            (&mut text, content.text.get_or_insert_default()),
            (&mut images, content.images.get_or_insert_default()),
        ] {
            let dim = index.config().dim as usize;
            if create {
                index.train((0..12).map(|i| (i, vector(i, dim))), 3)?;
                index.insert_batch((0..10).map(|i| (i, vector(i, dim))))?;
                vectors.extend((0..10).map(|i| (i, i)));
                index.insert(10, &vector(10, dim))?;
                vectors.insert(10, 10);
            } else {
                assert!(index.remove(3)?);
                vectors.remove(&3);
                // Replaced, and new
                index.insert(4, &vector(20, dim))?;
                vectors.insert(4, 20);
                index.insert_batch([(5, vector(21, dim)), (11, vector(22, dim))].into_iter())?;
                vectors.extend([(5, 21), (11, 22)]);
            }
            let key = format!("{dim}");
            notes.insert(key.as_str(), vectors.len() as u64)?;
            noted.insert(key, vectors.len() as u64);
        }
    }
    let data = vec![blobs.len() as u8 + 1; 20_000];
    blobs.push(txn.store_blob(
        &data,
        ContentType::ImagePng,
        "picture",
        StoreOptions::default(),
    )?);
    content.blobs.push(data);
    Ok(())
}

#[test]
fn abort_leaves_nothing() {
    let disk = Disk::new(vec![]);
    let mut db = open(&disk).unwrap();
    let mut content = Content::default();
    let mut blobs = vec![];
    for _ in 0..2 {
        let mut aborted_blobs = blobs.clone();
        let txn = db.begin_write().unwrap();
        change(&txn, &mut content.clone(), &mut aborted_blobs).unwrap();
        txn.abort().unwrap();
        assert_eq!(read(&db, &aborted_blobs).unwrap(), content);

        // Dropped instead
        let mut aborted_blobs = blobs.clone();
        let txn = db.begin_write().unwrap();
        change(&txn, &mut content.clone(), &mut aborted_blobs).unwrap();
        drop(txn);
        assert_eq!(read(&db, &aborted_blobs).unwrap(), content);
        assert!(db.check_integrity().unwrap());

        let txn = db.begin_write().unwrap();
        change(&txn, &mut content, &mut blobs).unwrap();
        txn.commit().unwrap();
        assert_eq!(read(&db, &blobs).unwrap(), content);

        drop(db);
        db = open(&disk).unwrap();
        assert_eq!(read(&db, &blobs).unwrap(), content);
    }
    assert_eq!(content.text, content.images);
    assert_eq!(content.text.unwrap().len(), 11);
}

/// Opens what is left after a power cut, and returns the content.
fn check(image: Vec<u8>, blobs: &[BlobId], change_later: bool, context: &str) -> Content {
    let disk = Disk::new(image);
    let mut db = open(&disk).unwrap_or_else(|e| panic!("{context}: {e}"));
    let found = read(&db, blobs).unwrap_or_else(|e| panic!("{context}: {e}"));
    assert!(db.check_integrity().unwrap(), "{context}: damaged");

    // Everything can still be changed. Slow, because it may train the indexes.
    if change_later && found.blobs.len() < 2 {
        let (mut content, mut blobs) = (found.clone(), blobs[..found.blobs.len()].to_vec());
        let txn = db.begin_write().unwrap();
        change(&txn, &mut content, &mut blobs).unwrap();
        txn.commit().unwrap();
        assert!(read(&db, &blobs).unwrap() == content, "{context}: later");
    }
    found
}

/// Checks every cut for which `cut % parts == part`.
fn cut_everywhere(part: usize, parts: usize) {
    let disk = Disk::new(vec![]);
    let db = open(&disk).unwrap();
    let created = disk.operations();
    let mut content = Content::default();
    let mut blobs = vec![];
    // The content after each commit, and the operations before and after it
    let mut commits = vec![(content.clone(), 0, created)];
    for _ in 0..2 {
        let txn = db.begin_write().unwrap();
        change(&txn, &mut content, &mut blobs).unwrap();
        let begin = disk.operations();
        txn.commit().unwrap();
        commits.push((content.clone(), begin, disk.operations()));
    }
    drop(db);

    let operations = disk.operations();
    let mut cuts = disk.power_cuts();
    let mut survived = [0; 3];
    // The same image is not checked twice: until the next sync, a disk that loses
    // everything stays the same
    let mut checked: Vec<(Vec<u8>, Content)> = vec![];
    let mut images = 0;
    for cut in (created..=operations).filter(|cut| cut % parts == part) {
        cuts.advance_to(cut);
        for loss in [
            Loss::Nothing,
            Loss::Everything,
            Loss::Random(cut as u64 * 2),
            Loss::Random(cut as u64 * 2 + 1),
        ] {
            let context = format!("cut after {cut} of {operations}, {loss:?}");
            let image = cuts.image(loss);
            let known = checked.iter().find(|x| x.0 == image).map(|x| x.1.clone());
            let new = known.is_none();
            let found = known.unwrap_or_else(|| {
                images += 1;
                check(image.clone(), &blobs, images % 8 == 1, &context)
            });
            let oldest = commits.iter().rposition(|x| x.2 <= cut).unwrap();
            let commit = commits
                .iter()
                .rposition(|x| x.1 <= cut && x.0 == found)
                .unwrap_or_else(|| panic!("{context}: not the content of any commit"));
            assert!(commit >= oldest, "{context}: lost commit {oldest}");
            survived[commit] += 1;
            if new && matches!(loss, Loss::Nothing | Loss::Everything) {
                if checked.len() == 2 {
                    checked.remove(0);
                }
                checked.push((image, found));
            }
        }
    }
    assert!(survived.iter().all(|count| *count > 0), "{survived:?}");
}

#[test]
fn power_cut_leaves_all_or_nothing_1() {
    cut_everywhere(0, 3);
}

#[test]
fn power_cut_leaves_all_or_nothing_2() {
    cut_everywhere(1, 3);
}

#[test]
fn power_cut_leaves_all_or_nothing_3() {
    cut_everywhere(2, 3);
}
