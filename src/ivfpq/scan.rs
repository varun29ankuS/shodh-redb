//! Search of the clusters.

use alloc::vec;
use alloc::vec::Vec;

use crate::vector_ops::{DistanceMetric, dot_product};

use super::adc::{IntAdcTable, uses_query_residual};
use super::cluster_blob::ClusterBlobRef;
use super::index::CandidateHeap;
use super::pq::Codebooks;
use super::recent::{RecentRow, Removed, read_row};

/// Compares a query with the codes in the clusters it is given.
pub(super) struct ClusterScanner<'a> {
    name: &'a str,
    query: &'a [f32],
    centroids: &'a [f32],
    codebooks: &'a Codebooks,
    metric: DistanceMetric,
    /// Inner-product metrics must not use the query residual: see
    /// `uses_query_residual`. Their table is built from the query, so it does not
    /// depend on the cluster and is built once instead of per cluster.
    shared_adc: Option<IntAdcTable>,
    residual: Vec<f32>,
    pub(super) heap: CandidateHeap,
}

impl<'a> ClusterScanner<'a> {
    pub(super) fn new(
        name: &'a str,
        query: &'a [f32],
        centroids: &'a [f32],
        codebooks: &'a Codebooks,
        metric: DistanceMetric,
        capacity: usize,
    ) -> Self {
        let shared_adc =
            (!uses_query_residual(metric)).then(|| IntAdcTable::build(query, codebooks, metric));
        Self {
            name,
            query,
            centroids,
            codebooks,
            metric,
            shared_adc,
            residual: vec![0.0f32; query.len()],
            heap: CandidateHeap::new(capacity),
        }
    }

    /// Look at all vectors of a cluster: those in the blob, except for the ones that
    /// have a row or are `removed`, and those in the rows. `rows` are sorted by id.
    ///
    /// They are visited in the order of their ids, as if the rows had been merged into
    /// the blob. Of several vectors with the same distance, the heap keeps the first,
    /// so the results would differ otherwise.
    pub(super) fn scan(
        &mut self,
        cluster: u32,
        blob: Option<&ClusterBlobRef<'_>>,
        rows: impl Iterator<Item = crate::Result<RecentRow>>,
        removed: &Removed,
        passes_filter: impl FnMut(u64) -> crate::Result<bool>,
    ) -> crate::Result<()> {
        let mut rows = rows.peekable();
        if blob.is_none() && rows.peek().is_none() {
            return Ok(());
        }
        let dim = self.query.len();
        let start = cluster as usize * dim;
        let centroid = &self.centroids[start..start + dim];
        // For inner product the table accumulates `-(q . r)`, so the full negated
        // score is that sum minus `q . c`. The constant differs per cluster and cannot
        // be dropped: the top-K heap compares candidates across clusters.
        let mut bias = 0.0f32;
        let own_adc;
        let adc = if let Some(ref shared) = self.shared_adc {
            bias = dot_product(self.query, centroid);
            shared
        } else {
            for ((r, q), c) in self.residual.iter_mut().zip(self.query).zip(centroid) {
                *r = q - c;
            }
            own_adc = IntAdcTable::build(&self.residual, self.codebooks, self.metric);
            &own_adc
        };
        let mut candidates = Candidates {
            adc,
            bias,
            // `scale`/`offset` are rebuilt with the ADC table per cluster, so the
            // cutoff is seeded per cluster too.
            cutoff: cutoff(&self.heap, adc, bias),
            heap: &mut self.heap,
            passes_filter,
        };

        #[allow(clippy::cast_possible_truncation)] // checked when the index is opened
        let pq_len = self.codebooks.num_subvectors as u16;
        let mut next = 0;
        for row in rows {
            let row = row?;
            let (id, codes) = read_row(self.name, &row, pq_len)?;
            if let Some(blob) = blob {
                let end = blob.first_from(next, id);
                candidates.offer_blob(blob, next, end, removed)?;
                next = end;
                if next < blob.count() && blob.vector_id(next) == id {
                    next += 1;
                }
            }
            if let Some(codes) = codes {
                candidates.offer(codes, || id)?;
            }
        }
        if let Some(blob) = blob {
            candidates.offer_blob(blob, next, blob.count(), removed)?;
        }
        Ok(())
    }
}

fn cutoff(heap: &CandidateHeap, adc: &IntAdcTable, bias: f32) -> u32 {
    heap.worst_distance()
        .map_or(u32::MAX, |worst| adc.cutoff_from_f32(worst + bias))
}

struct Candidates<'a, F> {
    adc: &'a IntAdcTable,
    bias: f32,
    /// Bound pruning cutoff, hoisted out of the candidate loop.
    ///
    /// Recomputing this per candidate costs a heap peek, a float subtract, a float
    /// DIVIDE and a ceil -- comparable to the entire inner loop over the codes it is
    /// meant to skip, so it made the scan slower rather than faster. The heap's worst
    /// distance can only change on a successful push, so it is recomputed there
    /// instead. A stale cutoff is always larger than the current one, which prunes
    /// less but never wrongly -- so this stays exact.
    cutoff: u32,
    heap: &'a mut CandidateHeap,
    passes_filter: F,
}

impl<F: FnMut(u64) -> crate::Result<bool>> Candidates<'_, F> {
    fn offer_blob(
        &mut self,
        blob: &ClusterBlobRef<'_>,
        start: u32,
        end: u32,
        removed: &Removed,
    ) -> crate::Result<()> {
        let codes = blob.pq_codes_block();
        let m = blob.pq_len() as usize;
        let any_removed = !removed.is_empty();
        for i in start..end {
            if any_removed && removed.contains(i) {
                continue;
            }
            let codes = &codes[i as usize * m..(i as usize + 1) * m];
            self.offer(codes, || blob.vector_id(i))?;
        }
        Ok(())
    }

    #[inline]
    fn offer(&mut self, codes: &[u8], id: impl FnOnce() -> u64) -> crate::Result<()> {
        let Some(raw) = self.adc.approximate_distance_bounded(codes, self.cutoff) else {
            return Ok(());
        };
        let distance = self.adc.to_f32(raw) - self.bias;
        let id = id();
        if (self.passes_filter)(id)? {
            self.heap.push(id, distance);
            self.cutoff = cutoff(self.heap, self.adc, self.bias);
        }
        Ok(())
    }
}
