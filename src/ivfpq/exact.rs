//! Exact search, for vectors that are not in the clusters of the index.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::error::StorageError;
use crate::storage_traits::OwnedKv;
use crate::vector_ops::{DistanceMetric, Neighbor};

use super::index::{CandidateHeap, bytes_to_f32_buf};

/// The order of search results.
pub(super) fn nearest_first(a: &Neighbor<u64>, b: &Neighbor<u64>) -> Ordering {
    a.distance
        .total_cmp(&b.distance)
        .then_with(|| a.key.cmp(&b.key))
}

/// Combine the results of two searches of different vectors.
pub(super) fn merge(
    mut a: Vec<Neighbor<u64>>,
    b: Vec<Neighbor<u64>>,
    k: usize,
) -> Vec<Neighbor<u64>> {
    if !b.is_empty() {
        a.extend(b);
        a.sort_unstable_by(nearest_first);
        a.truncate(k);
    }
    a
}

/// Reads the rows of the `vectors` table that have no row in `assignments`.
///
/// Both are sorted by the id of the vector, and are read side by side, one row
/// at a time.
pub(super) struct Unassigned<V, A> {
    vectors: V,
    assignments: A,
    /// The next id that is in a cluster
    assigned: Option<u64>,
}

impl<V, A> Unassigned<V, A>
where
    V: Iterator<Item = crate::Result<(OwnedKv<u64>, OwnedKv<&'static [u8]>)>>,
    A: Iterator<Item = crate::Result<(OwnedKv<u64>, OwnedKv<u32>)>>,
{
    pub(super) fn new(vectors: V, mut assignments: A) -> crate::Result<Self> {
        let assigned = next_id(&mut assignments)?;
        Ok(Self {
            vectors,
            assignments,
            assigned,
        })
    }

    /// The next row, and whether it has no assignment.
    #[allow(clippy::type_complexity)]
    pub(super) fn next_row(
        &mut self,
    ) -> crate::Result<Option<(u64, OwnedKv<&'static [u8]>, bool)>> {
        let Some(row) = self.vectors.next() else {
            return Ok(None);
        };
        let (id, vector) = row?;
        let id = id.value();
        while self.assigned.is_some_and(|assigned| assigned < id) {
            self.assigned = next_id(&mut self.assignments)?;
        }
        Ok(Some((id, vector, self.assigned != Some(id))))
    }
}

fn next_id<A>(assignments: &mut A) -> crate::Result<Option<u64>>
where
    A: Iterator<Item = crate::Result<(OwnedKv<u64>, OwnedKv<u32>)>>,
{
    match assignments.next() {
        Some(row) => Ok(Some(row?.0.value())),
        None => Ok(None),
    }
}

/// Decode a row of the `vectors` table, which must have the length of `vector`.
pub(super) fn read_vector(
    name: &str,
    id: u64,
    bytes: &[u8],
    vector: &mut [f32],
) -> crate::Result<()> {
    if bytes.len() != vector.len() * 4 {
        return Err(StorageError::Corrupted(alloc::format!(
            "IVF-PQ '{name}': vector {id} has {} bytes, expected {}",
            bytes.len(),
            vector.len() * 4,
        )));
    }
    bytes_to_f32_buf(bytes, vector);
    Ok(())
}

/// Find the `k` nearest of the vectors that have no assignment, holding one
/// vector and `k` results in memory. Of equally near ones, those with the
/// smallest ids are found.
pub(super) fn search<V, A>(
    name: &str,
    vectors: V,
    assignments: A,
    query: &[f32],
    metric: DistanceMetric,
    k: usize,
    mut passes_filter: impl FnMut(u64) -> crate::Result<bool>,
) -> crate::Result<Vec<Neighbor<u64>>>
where
    V: Iterator<Item = crate::Result<(OwnedKv<u64>, OwnedKv<&'static [u8]>)>>,
    A: Iterator<Item = crate::Result<(OwnedKv<u64>, OwnedKv<u32>)>>,
{
    let mut heap = CandidateHeap::new(k);
    let mut vector = vec![0.0f32; query.len()];
    let mut rows = Unassigned::new(vectors, assignments)?;
    while let Some((id, bytes, unassigned)) = rows.next_row()? {
        if !unassigned {
            continue;
        }
        read_vector(name, id, bytes.value(), &mut vector)?;
        let distance = metric.compute(query, &vector);
        // The filter is slower than the distance
        if heap.worst_distance().is_some_and(|worst| distance >= worst) || !passes_filter(id)? {
            continue;
        }
        heap.push(id, distance);
    }
    Ok(heap.into_sorted())
}
