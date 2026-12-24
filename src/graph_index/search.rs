//! Walking through the graph, and the search.

use alloc::borrow::Cow;
use alloc::collections::BinaryHeap;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::{Ordering, Reverse};

use super::config::{GraphIndexConfig, GraphSearchParams, MAX_EF, MAX_LEVEL};
use super::node::{Link, Record, Shape, node_key};
use super::quantize::{ProductTable, Rotation};
use crate::compat::HashSet;
use crate::error::StorageError;
use crate::ivfpq::MetadataFilter;
use crate::ivfpq::metadata::passes_filter;
use crate::vector_ops::{
    DistanceMetric, Neighbor, dot_product, euclidean_distance_sq, l2_normalize, sqrt_f32,
};

/// A level is entered at this many nodes, the best ones of the level above.
pub(super) const STARTS: usize = 4;

/// The most nodes a search with a filter reads during the walk through a level,
/// unless `ef` is larger. Bounds its memory, see [`Frontier`]. Beyond it, all
/// matching vectors are compared, which needs less.
#[cfg(feature = "std")]
const MAX_FILTERED_READS: usize = 2048;
#[cfg(not(feature = "std"))]
const MAX_FILTERED_READS: usize = 512;

/// A search with a filter reads all nodes that match, and of the others, which
/// it only needs to find more, the nearest ones and then one in this many.
const GUIDE_STRIDE: usize = 4;
/// The same for the dot product. Near results are less often linked with each
/// other, so with fewer guides more of them are missed.
const DOT_GUIDE_STRIDE: usize = 2;

/// A walk may always read this many nodes, however narrow it is.
const MIN_READ_LIMIT: usize = 1024;

/// Reading a vector costs about as much as checking this many vectors that do
/// not match in a scan, whose metadata fill a page.
const CHECKS_PER_READ: usize = 32;

pub(super) fn corrupted(what: &str) -> StorageError {
    StorageError::Corrupted(format!("graph index: {what}"))
}

/// Check a vector or query, and normalize it for the cosine distance.
pub(super) fn prepare_vector(
    name: &str,
    config: &GraphIndexConfig,
    vector: &[f32],
) -> crate::Result<Vec<f32>> {
    let dim = config.dim as usize;
    if vector.len() != dim {
        return Err(StorageError::dimension_mismatch(name, dim, vector.len()));
    }
    let mut largest = 0.0f32;
    for (i, x) in vector.iter().enumerate() {
        if !x.is_finite() {
            return Err(StorageError::invalid_index_config(format!(
                "graph index '{name}': the value at position {i} of the vector is {x}"
            )));
        }
        largest = largest.max(x.abs());
    }
    let mut vector = vector.to_vec();
    if config.metric == DistanceMetric::Cosine {
        if largest == 0.0 {
            return Err(StorageError::invalid_index_config(format!(
                "graph index '{name}': a zero vector has no direction for the cosine distance"
            )));
        }
        // So that squares neither overflow nor vanish. In two steps, because
        // the inverse of a subnormal number is infinite.
        if largest < f32::MIN_POSITIVE {
            for x in &mut vector {
                *x *= 1.0 / f32::EPSILON;
            }
            largest *= 1.0 / f32::EPSILON;
        }
        for x in &mut vector {
            *x /= largest;
        }
        l2_normalize(&mut vector);
    } else {
        #[allow(clippy::cast_precision_loss)]
        let limit = sqrt_f32(f32::MAX / dim as f32) / 64.0;
        if largest > limit {
            return Err(StorageError::invalid_index_config(format!(
                "graph index '{name}': the vector has the value {largest}. With {dim} dimensions, \
                 distances can overflow above {limit}"
            )));
        }
    }
    Ok(vector)
}

pub(super) trait Nodes {
    fn node(&self, key: u64) -> crate::Result<Option<Cow<'_, [u8]>>>;
}

/// All that a search reads.
pub(super) trait Source: Nodes {
    fn find(&self, id: u64) -> crate::Result<Option<u64>>;
    fn metadata(&self, id: u64) -> crate::Result<Option<Vec<u8>>>;
    /// Calls `visit` with the id and node of every vector.
    fn each_id(&self, visit: &mut dyn FnMut(u64, u64) -> crate::Result<()>) -> crate::Result<()>;
    /// Calls `visit` with the key and record of every node, by ascending key.
    fn each_node(
        &self,
        visit: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>,
    ) -> crate::Result<()>;
    fn each_metadata(
        &self,
        visit: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>,
    ) -> crate::Result<()>;
}

/// The target of a walk.
pub(super) struct Target {
    pub vector: Vec<f32>,
    products: ProductTable,
    /// See [`GUIDE_STRIDE`].
    guide_stride: usize,
    /// Walk by dot product instead of Euclidean distance. The latter also gives
    /// the order of the cosine distance, because vectors are normalized for it.
    by_dot_product: bool,
}

impl Target {
    pub(super) fn new(vector: Vec<f32>, rotated: &[f32], by_dot_product: bool) -> Self {
        Self {
            vector,
            products: ProductTable::new(rotated),
            guide_stride: if by_dot_product {
                DOT_GUIDE_STRIDE
            } else {
                GUIDE_STRIDE
            },
            by_dot_product,
        }
    }

    pub(super) fn distance(&self, vector: &[f32]) -> f32 {
        let distance = if self.by_dot_product {
            -dot_product(&self.vector, vector)
        } else {
            euclidean_distance_sq(&self.vector, vector)
        };
        // Only for damaged vectors, others are checked before they are stored
        if distance.is_finite() {
            distance
        } else {
            f32::MAX
        }
    }

    /// Estimate the distance of a node from a link to it. `distance` is that of
    /// the node with the link.
    fn estimate(&self, distance: f32, link: &Link<'_>) -> f32 {
        let product = link.factor * self.products.product(link.signs);
        let estimate = if self.by_dot_product {
            distance - product
        } else {
            distance + link.offset - 2.0 * product
        };
        if estimate.is_finite() {
            estimate
        } else {
            f32::MAX
        }
    }
}

pub(super) trait Visitor {
    /// Called for each node the walk reads, with its exact distance.
    fn visit(&mut self, node: u64, record: Record<'_>, distance: f32) -> crate::Result<()>;
}

/// How many nodes a walk remembers at least before it forgets some.
#[cfg(feature = "std")]
const MIN_REMEMBERED: usize = 16384;
#[cfg(not(feature = "std"))]
const MIN_REMEMBERED: usize = 4096;

/// The nodes that a walk has seen.
///
/// Those that it has read must stay, so that it reads none twice, and those that
/// it may still read. It can forget the others: if it sees one again, it decides
/// again whether it is near enough.
pub(super) struct SeenNodes {
    pub seen: HashSet<u64>,
    pub read: Vec<u64>,
    /// See [`MIN_REMEMBERED`]
    min_remembered: usize,
}

impl SeenNodes {
    pub(super) fn new(min_remembered: usize) -> Self {
        Self {
            seen: HashSet::new(),
            read: Vec::new(),
            min_remembered,
        }
    }

    /// Forget all but `candidates` and what was read, of which `candidates` can
    /// contain some. Waits until about half can be forgotten, so that the time per
    /// node stays the same.
    fn limit(&mut self, candidates: impl ExactSizeIterator<Item = u64>) {
        let needed = self.read.len() + candidates.len();
        if self.seen.len() <= self.min_remembered.max(needed.saturating_mul(2)) {
            return;
        }
        self.seen.clear();
        self.seen.extend(self.read.iter().copied());
        self.seen.extend(candidates);
    }
}

/// Walk through one level of the graph: always read the node with the smallest
/// estimated distance next, among the `width` best that were seen.
pub(super) fn walk(
    nodes: &impl Nodes,
    shape: Shape,
    target: &Target,
    level: u8,
    starts: &[u64],
    width: usize,
    visitor: &mut impl Visitor,
) -> crate::Result<()> {
    let mut seen = SeenNodes::new(MIN_REMEMBERED);
    walk_with(
        nodes,
        shape,
        target,
        level,
        (starts, width),
        visitor,
        &mut seen,
    )
}

/// [`walk`] with nothing in `seen` yet.
pub(super) fn walk_with(
    nodes: &impl Nodes,
    shape: Shape,
    target: &Target,
    level: u8,
    (starts, width): (&[u64], usize),
    visitor: &mut impl Visitor,
    seen: &mut SeenNodes,
) -> crate::Result<()> {
    struct Candidate {
        estimate: f32,
        node: u64,
        read: bool,
    }

    // Each node is read once, so the walk ends whatever the links are.
    let mut candidates: Vec<Candidate> = Vec::new();
    for &node in starts {
        if seen.seen.insert(node) {
            candidates.push(Candidate {
                estimate: f32::MIN,
                node,
                read: false,
            });
        }
    }
    let mut vector = vec![0.0; shape.dim];
    let mut position = 0;
    let mut found_any = false;
    // For damaged codes, with which each node could seem to be nearer than all
    // before. Otherwise a walk hardly reads more than `width`, or the few nodes
    // on the way to the target.
    let mut reads_left = width.saturating_mul(4).max(MIN_READ_LIMIT);
    while let Some(candidate) = candidates.get_mut(position) {
        if candidate.read {
            position += 1;
            continue;
        }
        if reads_left == 0 {
            break;
        }
        reads_left -= 1;
        candidate.read = true;
        let node = candidate.node;
        seen.read.push(node);
        position += 1;
        let Some(bytes) = nodes.node(node_key(level, node))? else {
            // It was deleted, see `super::node`.
            continue;
        };
        found_any = true;
        let record = shape.read(&bytes).map_err(corrupted)?;
        record.read_vector(&mut vector);
        let distance = target.distance(&vector);
        visitor.visit(node, record, distance)?;

        for link in record.links() {
            if !seen.seen.insert(link.node) {
                continue;
            }
            let estimate = target.estimate(distance, &link);
            if candidates.len() >= width
                && candidates.last().is_some_and(|x| estimate >= x.estimate)
            {
                continue;
            }
            // Before equal ones, to get through many equal vectors
            let at = candidates.partition_point(|x| x.estimate < estimate);
            candidates.insert(
                at,
                Candidate {
                    estimate,
                    node: link.node,
                    read: false,
                },
            );
            candidates.truncate(width.max(1));
            position = position.min(at);
        }
        seen.limit(candidates.iter().map(|x| x.node));
    }
    if found_any {
        Ok(())
    } else {
        Err(corrupted("the node where searches begin is missing"))
    }
}

/// Orders by distance, and equal distances by id.
#[derive(Clone, Copy)]
pub(super) struct Found {
    pub distance: f32,
    pub node: u64,
    pub id: u64,
}

impl Ord for Found {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.distance.total_cmp(&other.distance))
            .then(self.id.cmp(&other.id))
            .then(self.node.cmp(&other.node))
    }
}

impl PartialOrd for Found {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Found {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Found {}

/// The nearest vectors so far, up to a limit.
pub(super) struct Nearest {
    limit: usize,
    found: BinaryHeap<Found>,
}

impl Nearest {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            found: BinaryHeap::new(),
        }
    }

    fn is_full(&self) -> bool {
        self.found.len() >= self.limit
    }

    pub(super) fn insert(&mut self, new: Found) {
        if !self.is_full() {
            self.found.push(new);
        } else if let Some(mut worst) = self.found.peek_mut()
            && new < *worst
        {
            *worst = new;
        }
    }

    pub(super) fn into_sorted(self) -> Vec<Found> {
        self.found.into_sorted_vec()
    }

    /// The nearest first.
    pub(super) fn nodes(&self) -> Vec<u64> {
        let found = self.found.clone().into_sorted_vec();
        found.iter().map(|x| x.node).collect()
    }
}

impl Visitor for Nearest {
    fn visit(&mut self, node: u64, record: Record<'_>, distance: f32) -> crate::Result<()> {
        self.insert(Found {
            distance,
            node,
            id: record.id(),
        });
        Ok(())
    }
}

/// Walk down to `level`, which is not walked through itself. Returns where to
/// start there.
pub(super) fn descend(
    nodes: &impl Nodes,
    shape: Shape,
    config: &GraphIndexConfig,
    target: &Target,
    level: u8,
) -> crate::Result<Vec<u64>> {
    debug_assert!(config.top_level <= MAX_LEVEL);
    let mut starts = vec![config.entry];
    for level in (level + 1..=config.top_level).rev() {
        let mut nearest = Nearest::new(STARTS);
        walk(nodes, shape, target, level, &starts, STARTS, &mut nearest)?;
        starts = nearest.nodes();
    }
    Ok(starts)
}

/// Which vectors may be returned.
pub(super) struct Filter<'a> {
    pub metadata: Option<&'a MetadataFilter>,
    pub predicate: Option<&'a dyn Fn(u64) -> bool>,
    /// Sorted, without duplicates
    pub allowed: Option<Vec<u64>>,
}

impl Filter<'_> {
    fn is_none(&self) -> bool {
        self.metadata.is_none() && self.predicate.is_none() && self.allowed.is_none()
    }

    /// Everything except for the metadata.
    fn matches_id(&self, id: u64) -> bool {
        self.allowed
            .as_ref()
            .is_none_or(|allowed| allowed.binary_search(&id).is_ok())
            && self.predicate.is_none_or(|predicate| predicate(id))
    }

    fn matches(&self, source: &impl Source, id: u64) -> crate::Result<bool> {
        if !self.matches_id(id) {
            return Ok(false);
        }
        match self.metadata {
            None => Ok(true),
            Some(filter) => Ok(source
                .metadata(id)?
                .is_some_and(|metadata| passes_filter(&metadata, filter))),
        }
    }
}

/// What a search has found on the levels it has walked through.
pub(super) struct Results {
    pub nearest: Nearest,
    /// Regardless of the filter, to start on the next level
    starts: Nearest,
    /// If there are several levels, the nodes on the ones above
    seen: Option<HashSet<u64>>,
}

impl Results {
    pub(super) fn new(limit: usize, has_levels: bool) -> Self {
        Self {
            nearest: Nearest::new(limit),
            starts: Nearest::new(STARTS),
            seen: has_levels.then(HashSet::new),
        }
    }

    fn insert(&mut self, new: Found) {
        if let Some(seen) = &mut self.seen
            && !seen.insert(new.node)
        {
            return;
        }
        self.nearest.insert(new);
    }
}

impl Visitor for Results {
    fn visit(&mut self, node: u64, record: Record<'_>, distance: f32) -> crate::Result<()> {
        let found = Found {
            distance,
            node,
            id: record.id(),
        };
        self.starts.insert(found);
        if !record.is_removed() {
            self.insert(found);
        }
        Ok(())
    }
}

/// A node that a walk has seen as the target of a link. Orders by estimated
/// distance, and the newest first among equal ones, to get through many equal
/// vectors.
pub(super) struct Seen {
    pub estimate: f32,
    /// Then `id` is not known.
    pub is_start: bool,
    pub node: u64,
    pub id: u64,
}

impl Ord for Seen {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.estimate.total_cmp(&other.estimate)).then(other.node.cmp(&self.node))
    }
}

impl PartialOrd for Seen {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Seen {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Seen {}

/// The nodes that a filtered walk has seen.
pub(super) struct Frontier {
    /// Those it may still read
    pub open: BinaryHeap<Reverse<Seen>>,
    /// The nodes in `open`, and all that were taken from it
    pub seen: HashSet<u64>,
}

impl Frontier {
    pub(super) fn new() -> Self {
        Self {
            open: BinaryHeap::new(),
            seen: HashSet::new(),
        }
    }

    pub(super) fn add(&mut self, new: Seen) {
        if self.seen.insert(new.node) {
            self.open.push(Reverse(new));
        }
    }

    /// Returns the nearest one. It cannot be added again.
    pub(super) fn take(&mut self) -> Option<Seen> {
        self.open.pop().map(|Reverse(nearest)| nearest)
    }

    /// Forget all but the `count` nearest ones, which can be added again, with
    /// the estimate of another link. Waits until there are twice as many, so that
    /// the time per node stays the same.
    pub(super) fn limit(&mut self, count: usize) {
        if self.open.len() <= count.saturating_mul(2) {
            return;
        }
        let mut open = core::mem::take(&mut self.open).into_vec();
        open.select_nth_unstable_by(count, |Reverse(a), Reverse(b)| a.cmp(b));
        for Reverse(farther) in open.drain(count..) {
            self.seen.remove(&farther.node);
        }
        self.open = open.into();
    }
}

/// A walk that looks for vectors that match a filter.
///
/// A link has the id of the vector it leads to, so most of those that do not
/// match need not be read. Each node that is read shows its neighbours, so some
/// of them are enough to see all vectors near the query.
pub(super) struct FilteredWalk<'a, S> {
    source: &'a S,
    shape: Shape,
    target: &'a Target,
    filter: &'a Filter<'a>,
    k: usize,
    ef: usize,
    num_vectors: usize,
    max_reads: usize,
    checked: usize,
    matched: usize,
    pub(super) reads: usize,
    pub(super) frontier: Frontier,
}

impl<'a, S: Source> FilteredWalk<'a, S> {
    pub(super) fn new(
        source: &'a S,
        config: &GraphIndexConfig,
        target: &'a Target,
        filter: &'a Filter<'a>,
        (k, ef): (usize, usize),
        max_reads: usize,
    ) -> Self {
        Self {
            source,
            shape: Shape::new(config),
            target,
            filter,
            k,
            ef,
            num_vectors: usize::try_from(config.num_vectors).unwrap_or(usize::MAX),
            max_reads,
            checked: 0,
            matched: 0,
            reads: 0,
            frontier: Frontier::new(),
        }
    }

    /// Whether comparing all vectors that match is likely to read less than what
    /// is left of this walk.
    fn scan_is_cheaper(&self, results: &Results) -> bool {
        let missing = results.nearest.limit - results.nearest.found.len();
        let checks = missing.saturating_mul(self.checked) / self.matched.max(1);
        let walk = missing + checks / self.target.guide_stride;
        let scan = match &self.filter.allowed {
            Some(allowed) => allowed.len(),
            None => {
                self.num_vectors / CHECKS_PER_READ
                    + self.num_vectors.saturating_mul(self.matched) / self.checked.max(1)
            }
        };
        // Neither if it would end without a result
        walk > scan || self.reads.saturating_add(walk) > self.max_reads
    }

    /// Returns false if all matching vectors should be compared instead.
    pub(super) fn run(
        &mut self,
        level: u8,
        starts: &[u64],
        results: &mut Results,
    ) -> crate::Result<bool> {
        self.frontier = Frontier::new();
        for &node in starts {
            self.frontier.add(Seen {
                estimate: f32::MIN,
                is_start: true,
                node,
                id: 0,
            });
        }
        let mut vector = vec![0.0; self.shape.dim];
        let mut found_any = false;
        let mut reads = 0;
        let mut guides = 0;
        let mut skipped = 0;
        while let Some(next) = self.frontier.take() {
            if reads >= self.ef + self.ef / 2
                && results.nearest.is_full()
                && (results.nearest.found.peek()).is_some_and(|x| next.estimate >= x.distance)
            {
                return Ok(true);
            }
            let mut is_match = false;
            if !next.is_start {
                is_match = self.filter.matches(self.source, next.id)?;
                self.checked += 1;
                self.matched += usize::from(is_match);
                if !is_match {
                    if guides >= self.ef / 2 && skipped + 1 < self.target.guide_stride {
                        skipped += 1;
                        continue;
                    }
                    guides += 1;
                    skipped = 0;
                }
            }
            if self.reads >= self.max_reads {
                // Enough if the walk is past the `k` nearest matches. More were
                // only wanted to be sure of that.
                let found = results.nearest.found.clone().into_sorted_vec();
                return Ok((found.get(self.k - 1)).is_some_and(|x| next.estimate >= x.distance));
            }
            if self.reads >= 32 && self.reads.is_multiple_of(16) && self.scan_is_cheaper(results) {
                return Ok(false);
            }
            self.reads += 1;
            reads += 1;
            let Some(bytes) = self.source.node(node_key(level, next.node))? else {
                // It was deleted, see `super::node`.
                continue;
            };
            found_any = true;
            let record = self.shape.read(&bytes).map_err(corrupted)?;
            if next.is_start {
                is_match = self.filter.matches(self.source, record.id())?;
            } else if next.id != record.id() {
                return Err(corrupted("a link has the id of another vector"));
            }
            record.read_vector(&mut vector);
            let found = Found {
                distance: self.target.distance(&vector),
                node: next.node,
                id: record.id(),
            };
            results.starts.insert(found);
            if is_match && !record.is_removed() {
                results.insert(found);
            }
            for link in record.links() {
                self.frontier.add(Seen {
                    estimate: self.target.estimate(found.distance, &link),
                    is_start: false,
                    node: link.node,
                    id: link.id,
                });
            }
            // The walk ends before it takes more than these: at least one in
            // `guide_stride` is read.
            let reads_left = self.max_reads - self.reads;
            (self.frontier).limit((reads_left + 1) * self.target.guide_stride);
        }
        if !found_any {
            return Err(corrupted("the node where searches begin is missing"));
        }
        // Nothing is left to look at. There may be more on the next level.
        Ok(level > 0 || results.nearest.is_full())
    }
}

/// How many vectors a scan finds before it reads them in the order in which they
/// are stored.
const SCAN_BATCH: usize = 1024;

/// Compares the target with vectors, one at a time.
struct Scan<'a, S> {
    source: &'a S,
    shape: Shape,
    target: &'a Target,
    max_distance: f32,
    vector: Vec<f32>,
    /// (node, id)
    batch: Vec<(u64, u64)>,
    nearest: Nearest,
}

impl<S: Source> Scan<'_, S> {
    fn add(&mut self, id: u64, node: u64) -> crate::Result<()> {
        self.batch.push((node, id));
        if self.batch.len() >= SCAN_BATCH {
            self.compare()?;
        }
        Ok(())
    }

    fn compare(&mut self) -> crate::Result<()> {
        self.batch.sort_unstable();
        for (node, id) in self.batch.drain(..) {
            let bytes = self
                .source
                .node(node_key(0, node))?
                .ok_or_else(|| corrupted("the node of a vector is missing"))?;
            let record = self.shape.read(&bytes).map_err(corrupted)?;
            if record.id() != id {
                return Err(corrupted("a node belongs to another vector"));
            }
            record.read_vector(&mut self.vector);
            let distance = self.target.distance(&self.vector);
            if distance <= self.max_distance {
                self.nearest.insert(Found { distance, node, id });
            }
        }
        Ok(())
    }
}

/// Compare the target with all vectors that match and are not farther than
/// `max_distance`.
fn scan(
    source: &impl Source,
    shape: Shape,
    target: &Target,
    filter: &Filter<'_>,
    k: usize,
    max_distance: f32,
) -> crate::Result<Nearest> {
    let mut scan = Scan {
        source,
        shape,
        target,
        max_distance,
        vector: vec![0.0; shape.dim],
        batch: Vec::new(),
        nearest: Nearest::new(k),
    };
    if let Some(allowed) = &filter.allowed {
        for &id in allowed {
            if filter.matches(source, id)?
                && let Some(node) = source.find(id)?
            {
                scan.add(id, node)?;
            }
        }
    } else if let Some(metadata_filter) = filter.metadata {
        source.each_metadata(&mut |id, metadata| {
            if filter.matches_id(id)
                && passes_filter(metadata, metadata_filter)
                && let Some(node) = source.find(id)?
            {
                scan.add(id, node)?;
            }
            Ok(())
        })?;
    } else {
        source.each_id(&mut |id, node| {
            if filter.matches_id(id) {
                scan.add(id, node)?;
            }
            Ok(())
        })?;
    }
    scan.compare()?;
    Ok(scan.nearest)
}

pub(super) fn search(
    source: &impl Source,
    name: &str,
    config: &GraphIndexConfig,
    query: &[f32],
    params: &GraphSearchParams,
    filter: &Filter<'_>,
) -> crate::Result<Vec<Neighbor<u64>>> {
    let query = prepare_vector(name, config, query)?;
    if params.max_distance.is_some_and(f32::is_nan) {
        return Err(StorageError::invalid_index_config(format!(
            "graph index '{name}': max_distance is not a number"
        )));
    }
    let num_vectors = usize::try_from(config.num_vectors).unwrap_or(usize::MAX);
    let candidates = filter
        .allowed
        .as_ref()
        .map_or(num_vectors, |allowed| allowed.len().min(num_vectors));
    let k = params.k.min(candidates);
    if k == 0 {
        return Ok(Vec::new());
    }
    let shape = Shape::new(config);
    let rotated = Rotation::new(shape.bits, config.seed).apply(&query);
    let by_dot_product = config.metric == DistanceMetric::DotProduct;
    let target = Target::new(query, &rotated, by_dot_product);
    // The distance of normalized vectors is twice the cosine distance.
    let is_cosine = config.metric == DistanceMetric::Cosine;
    let max_distance = params.max_distance.map_or(f32::INFINITY, |max| {
        // Rounding may put the largest distance above it.
        if is_cosine && max >= 2.0 {
            f32::INFINITY
        } else if is_cosine {
            max * 2.0
        } else {
            max
        }
    });

    let ef = params.ef.unwrap_or(config.ef_search).clamp(1, MAX_EF) as usize;
    let ef = ef.max(k);
    // With a filter, the walk goes on until it has more than `k`, so that it also
    // looks behind vectors that do not match.
    let collect = if filter.is_none() { k } else { k + ef / 4 };
    // How far a walk has to go for vectors that are in the list, if they are
    // spread evenly. It costs less to compare all of a shorter list.
    let is_short = filter.allowed.as_ref().is_some_and(|allowed| {
        let checks = collect.saturating_mul(num_vectors / allowed.len().max(1));
        allowed.len() <= collect + checks / target.guide_stride
    });
    let nearest = if ef >= candidates || ef > MAX_EF as usize || is_short {
        None
    } else {
        // The upper level has the longest vectors, which are likely results.
        let first_level = u8::from(by_dot_product).min(config.top_level);
        let mut results = Results::new(collect, first_level > 0);
        let size = (k, ef);
        let max_reads = MAX_FILTERED_READS.max(ef * 2) * (usize::from(first_level) + 1);
        let mut filtered = FilteredWalk::new(source, config, &target, filter, size, max_reads);
        let mut starts = descend(source, shape, config, &target, first_level)?;
        let mut is_complete = true;
        for level in (0..=first_level).rev() {
            if filter.is_none() {
                walk(source, shape, &target, level, &starts, ef, &mut results)?;
            } else if !filtered.run(level, &starts, &mut results)? {
                is_complete = false;
                break;
            }
            starts = results.starts.nodes();
        }
        // There may be more matches than the walk has found.
        (is_complete && results.nearest.found.len() >= k).then_some(results.nearest)
    };
    let nearest = match nearest {
        Some(nearest) => nearest,
        None => scan(source, shape, &target, filter, k, max_distance)?,
    };

    Ok(nearest
        .into_sorted()
        .into_iter()
        .take(k)
        .filter(|x| x.distance <= max_distance)
        .map(|found| Neighbor {
            key: found.id,
            distance: if is_cosine {
                (found.distance * 0.5).min(2.0)
            } else {
                found.distance
            },
        })
        .collect())
}
