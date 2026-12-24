//! Changes of clusters that are not in their blobs yet.
//!
//! All vectors of a cluster are in one blob, which can only be written as a whole.
//! To avoid that for every small change, the table `recent` takes them first. Its key
//! is the cluster and the id of the vector. The value is
//!
//! - the PQ codes of a vector that is in the cluster, or
//! - empty, if the vector is not in the cluster any more. The blob may contain it.
//!
//! What the blob says about a vector that has a row does not count. When there are
//! more than [`most_rows`] of them, they are merged into the blob and deleted.

use alloc::vec::Vec;

use crate::TableDefinition;
use crate::error::StorageError;
use crate::storage_traits::OwnedKv;

use super::cluster_blob::{ClusterBlobRef, HEADER_SIZE, rewrite_blob};
use super::types::PostingKey;

/// A blob of up to this size shares a page with others or fills one, so writing it
/// costs no more than writing a row.
const SMALL_BLOB: usize = 2048;

pub(super) type RecentRow = (OwnedKv<PostingKey>, OwnedKv<&'static [u8]>);

/// The new state of a vector in a cluster
pub(super) struct ClusterChange {
    pub(super) cluster: u32,
    pub(super) id: u64,
    /// `None` if it is not in the cluster any more
    pub(super) codes: Option<Vec<u8>>,
}

pub(super) fn recent_table(name: &str) -> TableDefinition<'_, PostingKey, &'static [u8]> {
    TableDefinition::new_internal(name)
}

/// Decode a row: the id of the vector, and its codes if it is in the cluster.
pub(super) fn read_row<'a>(
    name: &str,
    row: &'a RecentRow,
    pq_len: u16,
) -> crate::Result<(u64, Option<&'a [u8]>)> {
    let key = row.0.value();
    let codes = row.1.value();
    if codes.is_empty() {
        return Ok((key.vector_id, None));
    }
    if codes.len() != pq_len as usize {
        return Err(StorageError::Corrupted(alloc::format!(
            "IVF-PQ '{name}': vector {} of cluster {} has {} codes, expected {pq_len}",
            key.vector_id,
            key.cluster_id,
            codes.len(),
        )));
    }
    Ok((key.vector_id, Some(codes)))
}

/// The most rows that a cluster keeps.
///
/// The more there are, the less often the blob is written. But a search needs about
/// 500 ns for each, much longer than for a vector in the blob, so there must be few in
/// proportion. A 32nd means that merging writes 32 times the size of a vector for each
/// change, which is less than a page for up to 120 codes, and a commit writes several.
pub(super) fn most_rows(vectors_in_blob: usize) -> usize {
    (vectors_in_blob / 32).clamp(16, 1024)
}

/// Whether a blob has to be written, given its present size, if it exists, and the
/// number of rows after the change.
pub(super) fn merge_due(blob_len: Option<usize>, rows: usize, pq_len: u16) -> bool {
    let vector_len = 8 + pq_len as usize;
    let len = blob_len.unwrap_or(HEADER_SIZE);
    let vectors = len.saturating_sub(HEADER_SIZE) / vector_len;
    rows > most_rows(vectors) || len.saturating_add(rows.saturating_mul(vector_len)) <= SMALL_BLOB
}

/// The new blob of a cluster, or `None` if no vector is left. `changes` are newer than
/// `rows`, and both are sorted by id.
pub(super) fn merge(
    name: &str,
    blob: Option<&ClusterBlobRef<'_>>,
    rows: &[RecentRow],
    changes: &[ClusterChange],
    pq_len: u16,
) -> crate::Result<Option<Vec<u8>>> {
    let mut all: Vec<(u64, Option<&[u8]>)> = Vec::with_capacity(rows.len() + changes.len());
    let mut changes = changes.iter().peekable();
    for row in rows {
        let (id, codes) = read_row(name, row, pq_len)?;
        while let Some(change) = changes.next_if(|change| change.id < id) {
            all.push((change.id, change.codes.as_deref()));
        }
        if changes.peek().is_none_or(|change| change.id != id) {
            all.push((id, codes));
        }
    }
    all.extend(changes.map(|change| (change.id, change.codes.as_deref())));
    Ok(rewrite_blob(blob, &all, pq_len))
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::backends::InMemoryBackend;
    use crate::ivfpq::types::{decode_index_config, encode_index_config};
    use crate::{
        Database, DistanceMetric, IvfPqIndexDefinition, Neighbor, ReadableDatabase, ReadableTable,
        ReadableTableMetadata, SearchParams,
    };

    const INDEX: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("x", 8, 1, 8, DistanceMetric::EuclideanSq);
    const RECENT: TableDefinition<PostingKey, &[u8]> =
        TableDefinition::new_internal("__ivfpq:x:recent");
    const META: TableDefinition<&str, &[u8]> = TableDefinition::new_internal("__ivfpq:x:meta");

    fn vector(id: u64) -> Vec<f32> {
        #[allow(clippy::cast_precision_loss)]
        (0..8)
            .map(|d| ((id * 31 + d * 17) % 101) as f32 / 10.0)
            .collect()
    }

    /// One cluster of 300 vectors, and `rows` more vectors that are not in its blob
    fn index(rows: u64) -> Database {
        let db = Database::builder()
            .create_with_backend(InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut index = txn.open_ivfpq_index(&INDEX).unwrap();
            index.train((0..300).map(|id| (id, vector(id))), 5).unwrap();
            index
                .insert_batch((0..300).map(|id| (id, vector(id))))
                .unwrap();
            for id in 300..300 + rows {
                index.insert(id, &vector(id)).unwrap();
            }
        }
        txn.commit().unwrap();
        assert_eq!(recent_rows(&db), rows);
        db
    }

    fn recent_rows(db: &Database) -> u64 {
        let txn = db.begin_read().unwrap();
        txn.open_table(RECENT).map_or(0, |t| t.len().unwrap())
    }

    fn params() -> SearchParams {
        SearchParams::top_k(1000)
    }

    fn search(db: &Database) -> crate::Result<Vec<Neighbor<u64>>> {
        let txn = db.begin_read().unwrap();
        let index = txn.open_ivfpq_index(&INDEX).unwrap();
        index.search(&txn, &vector(1), &params())
    }

    /// The state and the format version as versions before 0.7 see them
    fn stored(db: &Database) -> (u8, u8) {
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(META).unwrap();
        let bytes = table.get("config").unwrap().unwrap();
        (bytes.value()[20], bytes.value()[32])
    }

    #[test]
    fn old_versions_refuse_an_index_with_rows() {
        // Nothing has changed for them until there are rows
        assert_eq!(stored(&index(0)), (1, 1));
        let db = index(1);
        // They do not search other states than 1, and do not write format 0
        assert_eq!(stored(&db), (4, 0));
        let txn = db.begin_read().unwrap();
        let config = txn.open_ivfpq_index(&INDEX).unwrap().config().clone();
        assert_eq!((config.state(), config.format_version), (1, 1));
        assert_eq!(config.num_vectors, 301);
        assert!(!config.training_due(1));
    }

    #[test]
    fn config_is_decoded_as_it_was_encoded() {
        let mut config = INDEX.to_config();
        config.format_version = 1;
        for (state, has_recent, stored) in [
            (0, false, 0),
            (1, false, 1),
            (2, false, 2),
            (3, false, 3),
            (1, true, 4),
            (2, true, 5),
            (3, true, 6),
        ] {
            config.state = state;
            config.has_recent = has_recent;
            let mut bytes = encode_index_config(&config);
            assert_eq!((bytes[20], bytes[32]), (stored, u8::from(stored < 2)));
            assert!(decode_index_config(&bytes) == config);
            // As written before there was the table
            bytes[32] = 1;
            assert!(decode_index_config(&bytes) == config);
        }
        for unknown in 7..=255 {
            config.state = unknown;
            config.has_recent = false;
            let decoded = decode_index_config(&encode_index_config(&config));
            assert_eq!((decoded.state, decoded.has_recent), (unknown, false));
        }
    }

    #[test]
    fn rows_of_wrong_length_are_reported() {
        for len in [1, 7, 9, 1000] {
            let db = index(3);
            let txn = db.begin_write().unwrap();
            txn.open_table(RECENT)
                .unwrap()
                .insert(PostingKey::new(0, 5), vec![1; len].as_slice())
                .unwrap();
            {
                let mut index = txn.open_ivfpq_index(&INDEX).unwrap();
                let result = index.search(&vector(1), &params());
                assert!(matches!(result, Err(StorageError::Corrupted(_))));
                // Enough to merge the rows
                let result = index.insert_batch((400..450).map(|id| (id, vector(id))));
                assert!(matches!(result, Err(StorageError::Corrupted(_))));
            }
            assert!(txn.commit().is_err());

            let txn = db.begin_write().unwrap();
            txn.open_table(RECENT)
                .unwrap()
                .insert(PostingKey::new(0, 5), vec![1; len].as_slice())
                .unwrap();
            txn.commit().unwrap();
            assert!(matches!(search(&db), Err(StorageError::Corrupted(_))));
        }
    }

    /// Rows that no version writes, but that a damaged file can have.
    #[test]
    fn unexpected_rows_do_no_harm() {
        let db = index(3);
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(RECENT).unwrap();
            for (cluster, id) in [(1, 0), (u32::MAX, u64::MAX), (0, u64::MAX)] {
                table
                    .insert(PostingKey::new(cluster, id), [0u8; 0].as_slice())
                    .unwrap();
            }
        }
        txn.commit().unwrap();
        assert_eq!(search(&db).unwrap().len(), 303);
        let txn = db.begin_write().unwrap();
        txn.open_ivfpq_index(&INDEX)
            .unwrap()
            .insert_batch((400..450).map(|id| (id, vector(id))))
            .unwrap();
        txn.commit().unwrap();
        assert_eq!(search(&db).unwrap().len(), 353);
        // Those of clusters that do not exist
        assert_eq!(recent_rows(&db), 2);
    }

    #[test]
    fn missing_table_is_reported() {
        let db = index(3);
        let txn = db.begin_write().unwrap();
        assert!(txn.delete_table(RECENT).unwrap());
        txn.commit().unwrap();
        search(&db).unwrap_err();
    }

    /// An application can delete the tables it knows, and create the index again with
    /// version 0.6, which does not know this one.
    #[test]
    fn rows_of_an_earlier_index_are_not_used() {
        let db = index(3);
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(META).unwrap();
            let mut config = table.get("config").unwrap().unwrap().value().to_vec();
            (config[20], config[32]) = (1, 1);
            table.insert("config", config.as_slice()).unwrap();
        }
        txn.commit().unwrap();
        assert_eq!(search(&db).unwrap().len(), 300);

        let txn = db.begin_write().unwrap();
        txn.open_ivfpq_index(&INDEX)
            .unwrap()
            .insert(500, &vector(500))
            .unwrap();
        txn.commit().unwrap();
        assert_eq!(recent_rows(&db), 1);
        assert_eq!(search(&db).unwrap().len(), 301);
    }

    #[test]
    fn small_clusters_are_written_at_once() {
        // 2048 bytes are 127 vectors with 8 codes, and the header
        assert!(merge_due(None, 1, 8));
        assert!(merge_due(Some(16 + 126 * 16), 1, 8));
        assert!(!merge_due(Some(16 + 127 * 16), 1, 8));
        assert!(!merge_due(Some(16 + 200 * 16), 16, 8));
        assert!(merge_due(Some(16 + 200 * 16), 17, 8));
        assert!(!merge_due(Some(16 + 3200 * 16), 100, 8));
        assert!(merge_due(Some(16 + 3200 * 16), 101, 8));
        assert!(merge_due(Some(16 + 1_000_000 * 16), 1025, 8));
        // Whatever a damaged file contains
        assert!(merge_due(Some(0), usize::MAX, u16::MAX));
        assert!(!merge_due(Some(usize::MAX), 1, 1));
    }
}
