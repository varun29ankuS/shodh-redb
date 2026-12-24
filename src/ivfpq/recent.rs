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
//!
//! On a full storage, there can be no space to write a large blob. Vectors can still
//! be removed from it: see [`Removed`].

use alloc::vec::Vec;

use crate::TableDefinition;
use crate::error::StorageError;
use crate::storage_traits::OwnedKv;

use super::cluster_blob::{ClusterBlobRef, HEADER_SIZE, rewrite_blob};
use super::types::PostingKey;

/// A blob of up to this size shares a page with others or fills one, so writing it
/// costs no more than writing a row.
const SMALL_BLOB: usize = 2048;

/// Added to a cluster in the keys of the rows for [`Removed`]
const REMOVED: u32 = 1 << 31;

/// The most clusters that an index can have
pub(super) const MAX_CLUSTERS: u32 = REMOVED;

/// The most bytes in a row for [`Removed`]
const SECTION_LEN: usize = 1024;

/// The most vectors that a row for [`Removed`] is about
const SECTION_VECTORS: u32 = 8 * 1024;

/// The space for a row in addition to its value
const ROW_OVERHEAD: usize = 16;

pub(super) type RecentRow = (OwnedKv<PostingKey>, OwnedKv<&'static [u8]>);

/// The new state of a vector in a cluster
pub(super) struct ClusterChange {
    pub(super) cluster: u32,
    pub(super) id: u64,
    /// `None` if it is not in the cluster any more
    pub(super) codes: Option<Vec<u8>>,
}

/// Vectors that a blob contains, but that are not in the cluster any more: one bit for
/// each, by its position in the blob.
///
/// Rows without codes would do the same, but removing all vectors of a large cluster
/// needs one for each if there is no space for a smaller blob. This takes one bit for
/// each vector in the blob, however many are removed. The rows are in the table `recent`
/// too, one for each [`SECTION_VECTORS`]. The key is the cluster + [`REMOVED`] and the
/// number of the section. They apply to the present blob, and are deleted with it.
#[derive(Default)]
pub(super) struct Removed {
    /// Sorted by the number
    sections: Vec<(u32, Vec<u8>)>,
}

impl Removed {
    /// The first and the last possible key
    pub(super) fn keys(cluster: u32) -> (PostingKey, PostingKey) {
        (
            PostingKey::cluster_start(cluster | REMOVED),
            PostingKey::cluster_end(cluster | REMOVED),
        )
    }

    pub(super) fn read(
        name: &str,
        rows: impl Iterator<Item = crate::Result<RecentRow>>,
    ) -> crate::Result<Self> {
        let mut sections = Vec::new();
        for row in rows {
            let (key, bits) = row?;
            let (key, bits) = (key.value(), bits.value());
            let number = u32::try_from(key.vector_id)
                .ok()
                .filter(|number| *number <= u32::MAX / SECTION_VECTORS);
            let (Some(number), 1..=SECTION_LEN) = (number, bits.len()) else {
                return Err(StorageError::Corrupted(alloc::format!(
                    "IVF-PQ '{name}': invalid list of removed vectors in cluster {}",
                    key.cluster_id & !REMOVED,
                )));
            };
            sections.push((number, bits.to_vec()));
        }
        Ok(Self { sections })
    }

    pub(super) fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }

    pub(super) fn contains(&self, position: u32) -> bool {
        let number = position / SECTION_VECTORS;
        let Ok(i) = self.sections.binary_search_by_key(&number, |x| x.0) else {
            return false;
        };
        let bit = (position % SECTION_VECTORS) as usize;
        let byte = self.sections[i].1.get(bit / 8);
        byte.is_some_and(|byte| byte & (1 << (bit % 8)) != 0)
    }

    pub(super) fn count(&self) -> usize {
        let bytes = self.sections.iter().flat_map(|(_, bits)| bits);
        bytes.map(|byte| byte.count_ones() as usize).sum()
    }

    /// The keys of all rows
    pub(super) fn rows(&self, cluster: u32) -> impl Iterator<Item = PostingKey> + '_ {
        let numbers = self.sections.iter().map(|x| u64::from(x.0));
        numbers.map(move |number| PostingKey::new(cluster | REMOVED, number))
    }
}

/// What to do with the rows of a cluster to remove vectors on a full storage, without
/// writing the blob
#[derive(Default)]
pub(super) struct RemovalRows {
    pub(super) delete: Vec<PostingKey>,
    pub(super) insert: Vec<(PostingKey, Vec<u8>)>,
    /// Whether some of the rows to insert are for [`Removed`]
    pub(super) uses_removed: bool,
}

pub(super) fn removal_rows(
    blob: Option<&ClusterBlobRef<'_>>,
    rows: &[RecentRow],
    removed: &Removed,
    changes: &[ClusterChange],
) -> RemovalRows {
    let mut result = RemovalRows::default();
    let Some(cluster) = changes.first().map(|change| change.cluster) else {
        return result;
    };
    let position = |id| blob.and_then(|blob| blob.find_vector(id));
    // Everything that is removed: position in the blob, id, whether there is a row
    // for it, and whether this is the one that is needed
    let mut all: Vec<(Option<u32>, u64, bool, bool)> = changes
        .iter()
        .map(|change| {
            let row = rows.binary_search_by_key(&change.id, |row| row.0.value().vector_id);
            (position(change.id), change.id, row.is_ok(), false)
        })
        .collect();
    for (key, codes) in rows {
        let id = key.value().vector_id;
        if codes.value().is_empty() && changes.iter().all(|change| change.id != id) {
            all.push((position(id), id, true, true));
        }
    }
    all.sort_unstable();

    let section = |position: Option<u32>| position.map(|position| position / SECTION_VECTORS);
    for vectors in all.chunk_by(|a, b| section(a.0) == section(b.0)) {
        let mut bits = None;
        if let Some(number) = section(vectors[0].0) {
            let old = removed.sections.iter().find(|x| x.0 == number);
            let count = blob.map_or(0, ClusterBlobRef::count) - number * SECTION_VECTORS;
            let len = count.min(SECTION_VECTORS).div_ceil(8) as usize;
            if old.is_none() && vectors.len() * ROW_OVERHEAD <= len + ROW_OVERHEAD {
                let new = vectors.iter().filter(|x| !x.3);
                let new = new.map(|x| (PostingKey::new(cluster, x.1), Vec::new()));
                result.insert.extend(new);
                continue;
            }
            let mut old = old.map_or(Vec::new(), |x| x.1.clone());
            old.resize(len, 0);
            bits = Some((number, old));
        }
        // The blob does not contain the others, so nothing is needed for them
        for &(position, id, has_row, _) in vectors {
            if let (Some(position), Some((_, bits))) = (position, &mut bits) {
                let bit = (position % SECTION_VECTORS) as usize;
                bits[bit / 8] |= 1 << (bit % 8);
            }
            if has_row {
                result.delete.push(PostingKey::new(cluster, id));
            }
        }
        if let Some((number, bits)) = bits {
            let key = PostingKey::new(cluster | REMOVED, u64::from(number));
            result.insert.push((key, bits));
            result.uses_removed = true;
        }
    }
    result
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

/// The least size that a blob of this size can have after a number of changes, or
/// `None` if there can be nothing left of it.
pub(super) fn least_blob_len(
    blob_len: Option<usize>,
    removed: usize,
    pq_len: u16,
) -> Option<usize> {
    let vector_len = 8 + pq_len as usize;
    let vectors = blob_len?.saturating_sub(HEADER_SIZE) / vector_len;
    let left = vectors.checked_sub(removed).filter(|left| *left > 0)?;
    Some(HEADER_SIZE + left * vector_len)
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
    removed: &Removed,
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
    if let Some(blob) = blob
        && !removed.is_empty()
    {
        let ids = (0..blob.count()).filter(|i| removed.contains(*i));
        let ids = ids.map(|i| blob.vector_id(i));
        let ids: Vec<_> = ids
            .filter(|id| all.binary_search_by_key(id, |x| x.0).is_err())
            .collect();
        all.extend(ids.into_iter().map(|id| (id, None)));
        all.sort_unstable_by_key(|x| x.0);
    }
    Ok(rewrite_blob(blob, &all, pq_len))
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::backends::InMemoryBackend;
    use crate::ivfpq::types::{decode_index_config, encode_index_config};
    use crate::{
        Database, DistanceMetric, IvfPqIndex, IvfPqIndexDefinition, Neighbor, ReadableDatabase,
        ReadableTable, ReadableTableMetadata, SearchParams, WriteTransaction,
    };

    const INDEX: IvfPqIndexDefinition =
        IvfPqIndexDefinition::new("x", 8, 1, 8, DistanceMetric::EuclideanSq);
    const RECENT: TableDefinition<PostingKey, &[u8]> =
        TableDefinition::new_internal("__ivfpq:x:recent");
    const ASSIGNMENTS: TableDefinition<u64, u32> =
        TableDefinition::new_internal("__ivfpq:x:assignments");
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

    fn change(db: &Database, f: impl FnOnce(&mut IvfPqIndex<'_, WriteTransaction>)) {
        let txn = db.begin_write().unwrap();
        f(&mut txn.open_ivfpq_index(&INDEX).unwrap());
        txn.commit().unwrap();
    }

    /// The number of vectors, and all that are found
    fn all(db: &Database) -> (u64, Vec<(u64, u32)>) {
        let txn = db.begin_read().unwrap();
        let index = txn.open_ivfpq_index(&INDEX).unwrap();
        let found = search(db).unwrap();
        let found = found.iter().map(|x| (x.key, x.distance.to_bits()));
        (index.config().num_vectors, found.collect())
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

    /// Rows for [`Removed`] in place of those without codes, as on a full storage
    #[test]
    fn removed_vectors_are_not_found() {
        let gone = |id: u64| id % 7 == 3 || (100..150).contains(&id);
        let set = |db: &Database, bits: &[u8], number: u64| {
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(META).unwrap();
                let mut config = table.get("config").unwrap().unwrap().value().to_vec();
                config[33] = 1;
                let left = 303 - (0..300).filter(|id| gone(*id)).count() as u64;
                config[24..32].copy_from_slice(&left.to_le_bytes());
                table.insert("config", config.as_slice()).unwrap();
                let mut table = txn.open_table(RECENT).unwrap();
                table
                    .insert(PostingKey::new(REMOVED, number), bits)
                    .unwrap();
            }
            txn.commit().unwrap();
        };
        // The vectors of the blob have the ids 0 to 299
        let mut bits = vec![0; 38];
        for (i, _) in (0..300).enumerate().filter(|(_, id)| gone(*id)) {
            bits[i / 8] |= 1 << (i % 8);
        }
        let changes: [fn(&Database); 4] = [
            |_| {},
            // One of them comes back
            |db| change(db, |index| index.insert(101, &vector(1)).unwrap()),
            // This merges the rows
            |db| {
                change(db, |index| {
                    let batch = (90..140).map(|id| (id, vector(id + 1)));
                    index.insert_batch(batch).unwrap();
                });
            },
            |db| change(db, |index| assert!(index.remove(5).unwrap())),
        ];
        for (i, apply) in changes.iter().enumerate() {
            let expected = index(3);
            change(&expected, |index| {
                for id in (0..300).filter(|id| gone(*id)) {
                    assert!(index.remove(id).unwrap());
                }
            });
            let db = index(3);
            set(&db, &bits, 0);
            // The table `assignments` must agree
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(ASSIGNMENTS).unwrap();
                table.retain(|id, _| id >= 300 || !gone(id)).unwrap();
            }
            txn.commit().unwrap();
            apply(&db);
            apply(&expected);
            assert_eq!(all(&db), all(&expected), "{i}");
            let has_removed = {
                let txn = db.begin_read().unwrap();
                let table = txn.open_table(RECENT).unwrap();
                table.get(PostingKey::new(REMOVED, 0)).unwrap().is_some()
            };
            assert_eq!(has_removed, i < 2, "{i}");
        }

        // Too short or too long for the blob, as in a damaged file
        for len in [1, 37, 39, SECTION_LEN] {
            let db = index(3);
            set(&db, &vec![0; len], 0);
            assert_eq!(search(&db).unwrap().len(), 303);
            change(&db, |index| assert!(index.remove(299).unwrap()));
            assert_eq!(search(&db).unwrap().len(), 302);
        }
        for (len, number) in [(SECTION_LEN + 1, 0), (0, 0), (SECTION_LEN, 1 << 19)] {
            let db = index(3);
            set(&db, &vec![0; len], number);
            assert!(matches!(search(&db), Err(StorageError::Corrupted(_))));
        }
    }

    #[test]
    fn removal_rows_need_little_space() {
        // Two sections, with the ids 0, 2, 4, ...
        let count = SECTION_VECTORS + 100;
        let entries: Vec<_> = (0..u64::from(count)).map(|i| (i * 2, None)).collect();
        let codes: Vec<(u64, Option<&[u8]>)> = entries
            .iter()
            .map(|x: &(u64, Option<()>)| (x.0, Some(&[1u8, 2][..])))
            .collect();
        let blob = rewrite_blob(None, &codes, 2).unwrap();
        let blob = ClusterBlobRef::new(&blob, 2, 0).unwrap();
        let change = |ids: &[u64]| -> Vec<_> {
            let changes = ids.iter().map(|id| ClusterChange {
                cluster: 4,
                id: *id,
                codes: None,
            });
            changes.collect()
        };

        let mut removed = Removed::default();
        // Not in the blob: nothing to store
        let new = removal_rows(Some(&blob), &[], &removed, &change(&[1, 5, 1 << 40]));
        assert!(new.insert.is_empty() && new.delete.is_empty() && !new.uses_removed);
        let new = removal_rows(None, &[], &removed, &change(&[2]));
        assert!(new.insert.is_empty() && !new.uses_removed);
        // Few vectors: a row for each
        let new = removal_rows(Some(&blob), &[], &removed, &change(&[1, 2, 4]));
        assert_eq!(new.insert.len(), 2);
        assert_eq!(new.insert[0], (PostingKey::new(4, 2), vec![]));
        assert!(!new.uses_removed);
        // Many of the first section, and one of the second
        let last = u64::from(count - 1) * 2;
        let mut ids: Vec<_> = (100..200).map(|i| i * 2).collect();
        ids.push(last);
        let new = removal_rows(Some(&blob), &[], &removed, &change(&ids));
        assert!(new.uses_removed);
        assert_eq!(new.insert.len(), 2);
        for (key, bits) in new.insert {
            if key.cluster_id == 4 {
                assert_eq!((key.vector_id, bits.len()), (last, 0));
            } else {
                assert_eq!(key, PostingKey::new(4 | REMOVED, 0));
                removed.sections.push((0, bits));
            }
        }
        assert_eq!(removed.count(), 100);
        assert!((0..count).all(|i| removed.contains(i) == (100..200).contains(&i)));
        // Fewer in a smaller section
        let new = removal_rows(
            Some(&blob),
            &[],
            &removed,
            &change(&[last - 4, last - 2, last]),
        );
        assert_eq!(new.insert.len(), 1);
        let key = PostingKey::new(4 | REMOVED, 1);
        assert_eq!((new.insert[0].0, new.insert[0].1.len()), (key, 13));
        assert_eq!(new.insert[0].1[12], 0b1110);
        // A section of a wrong length in a damaged file
        let damaged = Removed {
            sections: vec![(0, vec![1]), (1, vec![0xff; 20])],
        };
        let new = removal_rows(Some(&blob), &[], &damaged, &change(&[16, last]));
        let lens: Vec<_> = new.insert.iter().map(|x| x.1.len()).collect();
        assert_eq!(lens, [SECTION_LEN, 13]);
        assert_eq!(new.insert[0].1[..3], [1, 1, 0]);
        // The section is there, so it takes a single one too
        let new = removal_rows(Some(&blob), &[], &removed, &change(&[0]));
        assert_eq!((new.insert.len(), new.insert[0].1[0]), (1, 1));
        assert_eq!(new.insert[0].1[1..], removed.sections[0].1[1..]);
        // All of this is merged
        let merged = merge("x", Some(&blob), &[], &removed, &change(&[0, last]), 2);
        let merged = merged.unwrap().unwrap();
        let merged = ClusterBlobRef::new(&merged, 2, 0).unwrap();
        assert_eq!(merged.count(), count - 102);
        assert!(merged.find_vector(200).is_none() && merged.find_vector(400).is_some());
        assert_eq!(removed.rows(4).count(), 1);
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
