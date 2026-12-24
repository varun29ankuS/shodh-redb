//! Several handles for one vector index at the same time.

use shodh_redb::{
    Builder, Database, DistanceMetric, IvfPqIndex, IvfPqIndexDefinition, IvfPqTrainingOptions,
    IvfPqTrainingOutcome, ReadableDatabase, SearchParams, StorageError, WriteTransaction,
    backends::InMemoryBackend,
};
use std::ops::ControlFlow;

const PLAIN: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("vectors", 8, 3, 4, DistanceMetric::EuclideanSq);
const RAW: IvfPqIndexDefinition =
    IvfPqIndexDefinition::new("vectors", 8, 3, 4, DistanceMetric::EuclideanSq).with_raw_vectors();

fn vector(id: u64) -> Vec<f32> {
    let mut state = id.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..8)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

fn vectors(ids: std::ops::Range<u64>) -> impl Iterator<Item = (u64, Vec<f32>)> {
    ids.map(|id| (id, vector(id)))
}

fn database() -> Database {
    Builder::new()
        .create_with_backend(InMemoryBackend::new())
        .unwrap()
}

fn params(rerank: bool) -> SearchParams {
    let mut params = SearchParams::top_k(5000);
    params.nprobe = 3;
    params.candidates = 5000;
    params.rerank = rerank;
    params
}

/// The number of vectors and everything that searches find
type Content = (u64, Vec<Vec<(u64, u32)>>);

fn content(db: &Database, definition: &IvfPqIndexDefinition) -> Content {
    let txn = db.begin_read().unwrap();
    let index = txn.open_ivfpq_index(definition).unwrap();
    let found = [false, true].map(|rerank| {
        let found = index.search(&txn, &vector(5000), &params(rerank)).unwrap();
        found
            .iter()
            .map(|x| (x.key, x.distance.to_bits()))
            .collect()
    });
    (index.config().num_vectors, found.to_vec())
}

fn found(index: &mut IvfPqIndex<'_, WriteTransaction>) -> Vec<(u64, u32)> {
    let found = index.search(&vector(5000), &params(false)).unwrap();
    found
        .iter()
        .map(|x| (x.key, x.distance.to_bits()))
        .collect()
}

/// An index that was trained twice, or has vectors that were there before it was
/// trained. Before that, `prepare` can use another handle, and `change` after it.
fn trained_by_another_handle(
    definition: &IvfPqIndexDefinition,
    trained: bool,
    same_handle: bool,
    prepare: impl Fn(&mut IvfPqIndex<'_, WriteTransaction>),
    change: impl Fn(&mut IvfPqIndex<'_, WriteTransaction>),
) -> (Content, IvfPqTrainingOutcome) {
    let db = database();
    let txn = db.begin_write().unwrap();
    {
        let mut index = txn.open_ivfpq_index(definition).unwrap();
        if trained {
            index.train(vectors(0..200), 5).unwrap();
        }
        index.insert_batch(vectors(0..400)).unwrap();
    }
    txn.commit().unwrap();

    let txn = db.begin_write().unwrap();
    {
        let mut first = txn.open_ivfpq_index(definition).unwrap();
        prepare(&mut first);
        if same_handle {
            first.train(vectors(1000..1300), 5).unwrap();
        } else {
            let mut second = txn.open_ivfpq_index(definition).unwrap();
            second.train(vectors(1000..1300), 5).unwrap();
        }
        change(&mut first);
    }
    txn.commit().unwrap();
    // Conversion fails if the tables do not match
    let options = IvfPqTrainingOptions::new();
    let outcome = db
        .train_ivfpq_index(definition, &options, |_| ControlFlow::Continue(()))
        .unwrap();
    let txn = db.begin_write().unwrap();
    txn.open_ivfpq_index(definition)
        .unwrap()
        .insert(900, &vector(1))
        .unwrap();
    txn.commit().unwrap();
    (content(&db, definition), outcome)
}

/// Whatever the older handle does first after the training, the result is the same as
/// with a single handle.
#[test]
fn changes_after_another_handle_has_trained() {
    let changes: [fn(&mut IvfPqIndex<'_, WriteTransaction>); 6] = [
        |index| {
            for id in 0..50 {
                index.insert(id * 10, &vector(id + 70)).unwrap();
            }
        },
        |index| {
            index.insert_batch(vectors(300..700)).unwrap();
        },
        |index| {
            for id in 0..450 {
                index.remove(id).unwrap();
            }
        },
        |index| {
            found(index);
        },
        |index| {
            index.flush().unwrap();
        },
        |index| index.train(vectors(2000..2300), 5).unwrap(),
    ];
    for definition in [PLAIN, RAW] {
        for trained in [false, true] {
            for (i, change) in changes.iter().enumerate() {
                let prepare = |index: &mut IvfPqIndex<'_, WriteTransaction>| {
                    // Loads the centroids, and changes the number of vectors
                    index.insert(800, &vector(800)).unwrap();
                    index.insert(801, &vector(801)).unwrap();
                    assert!(index.remove(1).unwrap());
                    found(index);
                };
                let [expected, result] = [true, false].map(|same_handle| {
                    trained_by_another_handle(&definition, trained, same_handle, prepare, change)
                });
                // The vectors from before are converted, unless it was trained twice
                let converts = !trained && i != 5;
                assert_eq!(expected.1 == IvfPqTrainingOutcome::Trained, converts);
                assert_eq!(result.1, expected.1);
                assert!(
                    result.0 == expected.0,
                    "{trained} {i}: {} instead of {}",
                    result.0.0,
                    expected.0.0
                );
            }
        }
    }
}

#[test]
fn every_handle_counts() {
    for trained in [false, true] {
        let db = database();
        let txn = db.begin_write().unwrap();
        {
            let mut first = txn.open_ivfpq_index(&PLAIN).unwrap();
            if trained {
                first.train(vectors(0..200), 5).unwrap();
            }
            first.insert(1, &vector(1)).unwrap();
            let mut second = txn.open_ivfpq_index(&PLAIN).unwrap();
            second.insert(2, &vector(2)).unwrap();
            assert_eq!(second.config().num_vectors, 2);
            first.insert_batch(vectors(3..100)).unwrap();
            assert_eq!(first.config().num_vectors, 99);
            assert!(second.remove(50).unwrap());
            assert!(!first.remove(50).unwrap());
            assert!(first.remove(51).unwrap());
            assert_eq!(found(&mut second).len(), 97);
        }
        txn.commit().unwrap();
        let (count, found) = content(&db, &PLAIN);
        assert_eq!((count, found[0].len()), (97, 97));
    }
}

/// A handle for reading can also be used with later transactions.
#[test]
fn reading_after_training_again() {
    let db = database();
    let write = |sample: u64| {
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&RAW).unwrap();
            index.train(vectors(sample..sample + 300), 5).unwrap();
            index.insert_batch(vectors(0..400)).unwrap();
        }
        txn.commit().unwrap();
    };
    write(0);
    let old_txn = db.begin_read().unwrap();
    let old_index = old_txn.open_ivfpq_index(&RAW).unwrap();
    let search = |index: &shodh_redb::ReadOnlyIvfPqIndex, txn: &shodh_redb::ReadTransaction| {
        let found = index.search(txn, &vector(5000), &params(false)).unwrap();
        let found = found.iter().map(|x| (x.key, x.distance.to_bits()));
        found.collect::<Vec<_>>()
    };
    let before = search(&old_index, &old_txn);
    write(3000);
    let new_txn = db.begin_read().unwrap();
    let new_index = new_txn.open_ivfpq_index(&RAW).unwrap();
    let after = search(&new_index, &new_txn);
    assert!(before != after);
    assert!(search(&old_index, &new_txn) == after);
    assert!(search(&new_index, &old_txn) == before);
}

/// The iterator of a batch can use another handle.
#[test]
fn training_while_a_batch_is_read() {
    for definition in [PLAIN, RAW] {
        for trained in [false, true] {
            let db = database();
            let txn = db.begin_write().unwrap();
            {
                let mut index = txn.open_ivfpq_index(&definition).unwrap();
                if trained {
                    index.train(vectors(0..200), 5).unwrap();
                }
                index.insert_batch(vectors(0..400)).unwrap();
                let batch = vectors(400..500).inspect(|(id, _)| {
                    if *id == 450 {
                        let mut other = txn.open_ivfpq_index(&definition).unwrap();
                        other.train(vectors(1000..1300), 5).unwrap();
                        other.insert(7, &vector(7)).unwrap();
                    }
                });
                let error = index.insert_batch(batch).unwrap_err();
                assert!(
                    matches!(error, StorageError::InvalidIndexConfig { .. }),
                    "{error}"
                );
                // Nothing of it was inserted, and the index can be used
                let count = if trained { 1 } else { 400 };
                assert_eq!(found(&mut index).len(), count);
                index.insert(450, &vector(450)).unwrap();
            }
            txn.commit().unwrap();
            let count = if trained { 2 } else { 401 };
            let (num_vectors, found) = content(&db, &definition);
            assert_eq!((num_vectors, found[0].len()), (count, count as usize));
        }
    }
}
