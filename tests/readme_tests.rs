//! The examples of README.md.
//!
//! Each one stands here between `// README` and `// end`, and is run. The README has to
//! contain exactly the same text, so an example that does not work cannot stay in it.
#![cfg(all(feature = "std", not(target_os = "wasi")))]

use shodh_redb::{Database, Error, ReadableDatabase, ReadableTable, TableDefinition};
use std::path::PathBuf;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A vector as a model would return it, different for each `seed`.
fn embed(seed: u64) -> Vec<f32> {
    let mut state = seed + 1;
    (0..384)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            f32::from(u16::try_from(state >> 48).unwrap()) / 65536.0 - 0.5
        })
        .collect()
}

fn quick_start() -> TestResult {
    // README
    use shodh_redb::{Database, ReadableDatabase, TableDefinition};

    const STATE: TableDefinition<&str, u64> = TableDefinition::new("state");

    let db = Database::create("quick_start.redb")?;

    let txn = db.begin_write()?;
    txn.open_table(STATE)?.insert("task_count", 42)?;
    txn.commit()?;

    let txn = db.begin_read()?;
    let state = txn.open_table(STATE)?;
    assert_eq!(state.get("task_count")?.unwrap().value(), 42);
    // end
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn robot_memory() -> TestResult {
    let image = vec![7u8; 50_000];
    let embedding = embed(1);
    let query = embed(1);

    // README
    use shodh_redb::{
        CompositeQuery, ContentType, Database, DistanceMetric, IvfPqIndexDefinition,
        ReadableDatabase, StoreOptions, TableDefinition,
    };
    use std::time::Duration;

    const STATE: TableDefinition<&str, u64> = TableDefinition::new("state");
    // 384 numbers per vector. The other two matter once there are thousands of vectors.
    const SEEN: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("seen", 384, 256, 48, DistanceMetric::Cosine).with_raw_vectors();

    // Syncs about once a second instead of at every commit, which spares the SD card
    let db = Database::builder()
        .set_max_loss_window(Duration::from_secs(1))
        .create("robot.redb")?;

    // Remember: the image, what it means, and that it is the latest. All of it or nothing.
    let txn = db.begin_write()?;
    let options = StoreOptions::with_namespace("kitchen");
    let id = txn.store_blob(&image, ContentType::ImageJpeg, "front camera", options)?;
    txn.open_ivfpq_index(&SEEN)?
        .insert(id.sequence, &embedding)?;
    txn.open_table(STATE)?.insert("last_seen", id.sequence)?;
    txn.commit()?;

    // Recall: what looks like this, preferably recent, and was seen in the kitchen?
    let txn = db.begin_read()?;
    let seen = txn.open_ivfpq_index(&SEEN)?;
    let memories = CompositeQuery::new(&txn)
        .semantic(&seen, &query, 0.8)
        .temporal(0.2)
        .namespace("kitchen")
        .top_k(5)
        .execute()?;
    for memory in &memories {
        let (image, _) = txn.get_blob(&memory.blob_id)?.unwrap();
        println!("score {:.2}, {} bytes", memory.score, image.len());
    }
    // end

    assert_eq!(memories.len(), 1);
    assert_eq!(memories[0].blob_id, id);
    assert_eq!(txn.get_blob(&id)?.unwrap().0, image);
    let state = txn.open_table(STATE)?;
    assert_eq!(state.get("last_seen")?.unwrap().value(), id.sequence);
    Ok(())
}

fn prefixes(db: &Database) -> TestResult {
    // README
    const EVENTS: TableDefinition<&str, u64> = TableDefinition::new("events");

    let txn = db.begin_write()?;
    {
        let mut events = txn.open_table(EVENTS)?;
        events.insert("arm:0001", 20)?;
        events.insert("arm:0002", 21)?;
        events.insert("camera:0001", 5)?;

        // Everything of the arm, newest first
        for event in events.prefix("arm:")?.rev() {
            let (key, value) = event?;
            println!("{} = {}", key.value(), value.value());
        }

        // Delete them
        events.drain_prefix("arm:")?;

        // Values in the order of the keys, `None` where there is no such key
        let values = events.get_many(&["camera:0001", "arm:0001"])?;
        assert!(values[0].is_some() && values[1].is_none());
    }
    txn.commit()?;
    // end

    let txn = db.begin_read()?;
    assert_eq!(txn.open_table(EVENTS)?.iter()?.count(), 1);
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn multimap(db: &Database) -> TestResult {
    // README
    use shodh_redb::{MultimapTableDefinition, ReadableMultimapTable};

    const ROOMS: MultimapTableDefinition<&str, &str> = MultimapTableDefinition::new("rooms");

    let txn = db.begin_write()?;
    {
        let mut rooms = txn.open_multimap_table(ROOMS)?;
        rooms.insert("kitchen", "cup")?;
        rooms.insert("kitchen", "kettle")?;
        assert_eq!(rooms.get("kitchen")?.count(), 2);
    }
    txn.commit()?;
    // end
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn merge(db: &Database) -> TestResult {
    // README
    use shodh_redb::NumericAdd;

    const COUNTERS: TableDefinition<&str, u64> = TableDefinition::new("counters");

    let txn = db.begin_write()?;
    {
        let mut counters = txn.open_table(COUNTERS)?;
        counters.merge("grasps", &1u64.to_le_bytes(), &NumericAdd)?;
        counters.merge("grasps", &1u64.to_le_bytes(), &NumericAdd)?;
        assert_eq!(counters.get("grasps")?.unwrap().value(), 2);
    }
    txn.commit()?;
    // end
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn ivfpq(db: &Database) -> TestResult {
    let (embedding, query) = (embed(1), embed(1));
    // README
    use shodh_redb::{DistanceMetric, IvfPqIndexDefinition, IvfPqTrainingOptions, SearchParams};
    use std::ops::ControlFlow;

    // 384 dimensions, 256 clusters, 48 bytes per compressed vector
    const NOTES: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("notes", 384, 256, 48, DistanceMetric::EuclideanSq)
            .with_raw_vectors(); // keeps the full vectors, for better results

    let txn = db.begin_write()?;
    txn.open_ivfpq_index(&NOTES)?.insert(1, &embedding)?;
    txn.commit()?;

    // Now and then, in a thread of the application. Others can read and write meanwhile.
    if db.ivfpq_training_due(&NOTES)? {
        let options = IvfPqTrainingOptions::default();
        db.train_ivfpq_index(&NOTES, &options, |_| ControlFlow::Continue(()))?;
    }

    let txn = db.begin_read()?;
    let notes = txn.open_ivfpq_index(&NOTES)?;
    for found in notes.search(&txn, &query, &SearchParams::top_k(10))? {
        println!("{} at distance {}", found.key, found.distance);
    }
    // end
    assert_eq!(
        notes.search(&txn, &query, &SearchParams::top_k(10))?.len(),
        1
    );
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn graph(db: &Database) -> TestResult {
    let query = embed(1);
    let many: Vec<(u64, Vec<f32>)> = (1..=20).map(|id| (id, embed(id))).collect();
    // README
    use shodh_redb::{DistanceMetric, GraphIndexDefinition, GraphSearchParams};

    const FACES: GraphIndexDefinition =
        GraphIndexDefinition::new("faces", 384, DistanceMetric::Cosine);

    let txn = db.begin_write()?;
    {
        let mut faces = txn.open_graph_index(&FACES)?;
        faces.insert_batch(many)?; // (id, vector) pairs; writes much less than single inserts
        faces.remove(2)?;
    }
    txn.commit()?;

    let txn = db.begin_read()?;
    let faces = txn.open_graph_index(&FACES)?;
    let params = GraphSearchParams::top_k(10);
    let nearest = faces.search(&txn, &query, &params)?;
    // Only some of them: by a list of ids, by metadata, or by a function
    let known = faces.search_ids(&txn, &query, &params, &[1, 5, 9])?;
    let close = faces.search(&txn, &query, &params.with_min_cosine_similarity(0.8))?;
    // end
    assert_eq!((nearest.len(), known.len(), close.len()), (10, 3, 1));
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn blobs(db: &Database) -> TestResult {
    let (first_half, second_half) = (vec![1u8; 3000], vec![2u8; 3000]);
    // README
    use shodh_redb::{CausalLink, ContentType, StoreOptions};

    let txn = db.begin_write()?;
    // In pieces, so that it does not have to fit into memory
    let mut writer = txn.blob_writer(
        ContentType::OctetStream,
        "lidar scan",
        StoreOptions::with_tags(&["lidar", "outdoor"]),
    )?;
    writer.write(&first_half)?;
    writer.write(&second_half)?;
    let scan = writer.finish()?;

    // What was made from it
    let derived = StoreOptions::with_causal_link(CausalLink::derived(scan));
    let map = txn.store_blob(b"a map", ContentType::OctetStream, "map", derived)?;
    txn.commit()?;

    let txn = db.begin_read()?;
    let mut reader = txn.blob_reader(&scan)?.unwrap();
    let part = reader.read_range(2_900, 200)?;
    assert_eq!(part.len(), 200);
    assert_eq!(txn.causal_children(&scan)?[0].child, map);
    // end
    assert_eq!(txn.blobs_by_tag("lidar")?.len(), 1);
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn ttl(db: &Database) -> TestResult {
    // README
    use shodh_redb::TtlTableDefinition;
    use std::time::Duration;

    const CACHE: TtlTableDefinition<&str, &str> = TtlTableDefinition::new("cache");

    let txn = db.begin_write()?;
    {
        let mut cache = txn.open_ttl_table(CACHE)?;
        cache.insert_with_ttl("weather", "rain", Duration::from_secs(1800))?;
        assert_eq!(cache.get("weather")?.unwrap().value(), "rain");
        cache.purge_expired()?; // frees the space of what has expired
    }
    txn.commit()?;
    // end
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn cdc() -> TestResult {
    // README
    use shodh_redb::CdcConfig;

    const POSES: TableDefinition<&str, u64> = TableDefinition::new("poses");

    let db = Database::builder()
        .set_cdc(CdcConfig {
            enabled: true,
            retention_max_txns: 10_000,
        })
        .create("cdc.redb")?;

    let txn = db.begin_write()?;
    txn.open_table(POSES)?.insert("x", 7)?;
    txn.commit()?;

    // Continue where the last upload stopped
    let txn = db.begin_read()?;
    let position = txn.cdc_cursor("upload")?.unwrap_or(0);
    let changes = txn.read_cdc_since(position)?;
    for change in &changes {
        println!("{:?} in {}: {:?}", change.op, change.table_name, change.key);
    }

    if let Some(last) = changes.last() {
        let txn = db.begin_write()?;
        txn.advance_cdc_cursor("upload", last.transaction_id)?;
        txn.commit()?;
    }
    // end
    assert_eq!(changes.len(), 1);
    let txn = db.begin_read()?;
    let position = txn.cdc_cursor("upload")?.unwrap();
    assert!(txn.read_cdc_since(position)?.is_empty());
    Ok(())
}

fn backups(db: &Database) -> TestResult {
    // README
    db.backup("sunday.backup")?;
    // Later: only what has changed since
    db.backup_incremental("monday.delta", "sunday.backup")?;

    Database::restore_incremental("sunday.backup", "monday.delta", "restored.redb")?;
    // end
    let restored = Database::open("restored.redb")?;
    let events: TableDefinition<&str, u64> = TableDefinition::new("events");
    let txn = restored.begin_read()?;
    assert_eq!(txn.open_table(events)?.iter()?.count(), 1);
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn compaction(db: &Database) -> TestResult {
    // README
    use std::time::Duration;

    let compaction = db.start_compaction()?;
    loop {
        let progress = compaction.step_for(Duration::from_millis(20))?;
        // `blocked` says what keeps old pages in use, such as a long read transaction
        if progress.complete || progress.blocked.is_some() {
            break;
        }
    }
    // end
    Ok(())
}

#[allow(clippy::items_after_statements)]
fn group_commit(db: &Database) -> TestResult {
    // README
    use shodh_redb::WriteBatch;

    const LOG: TableDefinition<u64, &str> = TableDefinition::new("log");

    // Batches that several threads submit at the same time share one sync
    db.submit_write_batch(WriteBatch::new(|txn| {
        txn.open_table(LOG)?.insert(1, "started")?;
        Ok::<(), Error>(())
    }))?;
    // end
    let txn = db.begin_read()?;
    assert_eq!(txn.open_table(LOG)?.get(1)?.unwrap().value(), "started");
    Ok(())
}

/// One test for all, because the examples use file names without a directory, and the
/// current directory belongs to the whole process.
#[test]
fn examples_work() {
    let dir = tempfile::tempdir().unwrap();
    let before = std::env::current_dir().unwrap();
    std::env::set_current_dir(dir.path()).unwrap();

    let result = (|| {
        quick_start()?;
        robot_memory()?;
        cdc()?;
        let db = Database::create("examples.redb")?;
        prefixes(&db)?;
        multimap(&db)?;
        merge(&db)?;
        ivfpq(&db)?;
        graph(&db)?;
        blobs(&db)?;
        ttl(&db)?;
        backups(&db)?;
        compaction(&db)?;
        group_commit(&db)
    })();

    std::env::set_current_dir(before).unwrap();
    result.unwrap();
}

/// The lines between `start` and `end`, for each time that they occur.
fn sections(text: &str, start: &str, end: &str, indent: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut lines = text.lines();
    while lines
        .by_ref()
        .any(|line| line == format!("{indent}{start}"))
    {
        let section: Vec<&str> = lines
            .by_ref()
            .take_while(|line| *line != format!("{indent}{end}"))
            .map(|line| line.strip_prefix(indent).unwrap_or(line))
            .collect();
        found.push(section.join("\n"));
    }
    found
}

#[test]
fn readme_has_the_tested_examples() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let readme = std::fs::read_to_string(root.join("README.md")).unwrap();
    let source = std::fs::read_to_string(root.join("tests/readme_tests.rs")).unwrap();

    let mut shown = sections(&readme, "```rust", "```", "");
    let mut tested = sections(&source, "// README", "// end", "    ");
    assert_eq!(tested.len(), 13);
    // The order may differ
    shown.sort();
    tested.sort();
    assert_eq!(shown, tested);
}
