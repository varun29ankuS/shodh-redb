//! Walking through the graph, and the search.

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::config::{GraphIndexConfig, GraphSearchParams, MAX_EF, MAX_LEVEL};
use super::node::{Record, Shape, node_key};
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

/// The most nodes a search with a filter walks through, or `ef` if that is more.
/// Bounds its memory. Beyond it, all matching vectors are compared.
const MAX_FILTERED_WALK: usize = 2048;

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
    fn each_metadata(
        &self,
        visit: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>,
    ) -> crate::Result<()>;
}

/// The target of a walk.
pub(super) struct Target {
    pub vector: Vec<f32>,
    products: ProductTable,
    /// Walk by dot product instead of Euclidean distance. The latter also gives
    /// the order of the cosine distance, because vectors are normalized for it.
    by_dot_product: bool,
}

impl Target {
    pub(super) fn new(vector: Vec<f32>, rotated: &[f32], by_dot_product: bool) -> Self {
        Self {
            vector,
            products: ProductTable::new(rotated),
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
}

pub(super) trait Visitor {
    /// Whether to stop, although `next`, an estimated distance, is the smallest
    /// one that is left.
    fn is_done(&mut self, next: f32) -> bool;

    /// Called for each node the walk reads, with its exact distance.
    fn visit(&mut self, node: u64, record: Record<'_>, distance: f32) -> crate::Result<()>;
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
    struct Candidate {
        estimate: f32,
        node: u64,
        read: bool,
    }

    // Each node is seen once, so the walk ends whatever the links are.
    let mut seen = HashSet::new();
    let mut candidates: Vec<Candidate> = Vec::new();
    for &node in starts {
        if seen.insert(node) {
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
        if candidate.estimate > f32::MIN && visitor.is_done(candidate.estimate) {
            break;
        }
        if reads_left == 0 {
            break;
        }
        reads_left -= 1;
        candidate.read = true;
        let node = candidate.node;
        position += 1;
        let Some(bytes) = nodes.node(node_key(level, node))? else {
            // A damaged link
            continue;
        };
        found_any = true;
        let record = shape.read(&bytes).map_err(corrupted)?;
        record.read_vector(&mut vector);
        let distance = target.distance(&vector);
        visitor.visit(node, record, distance)?;

        for link in record.links() {
            if !seen.insert(link.node) {
                continue;
            }
            let product = link.factor * target.products.product(link.signs);
            let mut estimate = if target.by_dot_product {
                distance - product
            } else {
                distance + link.offset - 2.0 * product
            };
            if !estimate.is_finite() {
                estimate = f32::MAX;
            }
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
    }
    if found_any {
        Ok(())
    } else {
        Err(corrupted("the node where searches begin is missing"))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Found {
    pub distance: f32,
    pub node: u64,
    pub id: u64,
}

/// The nearest vectors so far.
pub(super) struct Nearest {
    limit: usize,
    pub found: Vec<Found>,
}

impl Nearest {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            found: Vec::new(),
        }
    }

    pub(super) fn accepts(&self, distance: f32) -> bool {
        self.found.len() < self.limit || self.found.last().is_some_and(|x| distance < x.distance)
    }

    pub(super) fn insert(&mut self, new: Found) {
        // A walk through another level may have found it before
        if !self.accepts(new.distance) || self.found.iter().any(|x| x.node == new.node) {
            return;
        }
        let at = self.found.partition_point(|x| {
            (x.distance.total_cmp(&new.distance))
                .then(x.id.cmp(&new.id))
                .is_lt()
        });
        self.found.insert(at, new);
        self.found.truncate(self.limit);
    }

    pub(super) fn nodes(&self) -> Vec<u64> {
        self.found.iter().map(|x| x.node).collect()
    }
}

impl Visitor for Nearest {
    fn is_done(&mut self, _next: f32) -> bool {
        false
    }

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

/// Collects the nearest vectors that match, and stops when comparing all that
/// match would be cheaper.
pub(super) struct Filtered<'a, S> {
    source: &'a S,
    filter: &'a Filter<'a>,
    num_vectors: usize,
    k: usize,
    max_visits: usize,
    pub visited: usize,
    checked: usize,
    matched: usize,
    pub nearest: Nearest,
    /// Regardless of the filter, to start on the next level
    starts: Nearest,
    pub gave_up: bool,
}

impl<'a, S: Source> Filtered<'a, S> {
    pub(super) fn new(
        source: &'a S,
        filter: &'a Filter<'a>,
        num_vectors: usize,
        k: usize,
        collect: usize,
        max_visits: usize,
    ) -> Self {
        Self {
            source,
            filter,
            num_vectors,
            k,
            max_visits,
            visited: 0,
            checked: 0,
            matched: 0,
            nearest: Nearest::new(collect),
            starts: Nearest::new(STARTS),
            gave_up: false,
        }
    }
}

impl<S: Source> Visitor for Filtered<'_, S> {
    fn is_done(&mut self, next: f32) -> bool {
        if self.filter.is_none() {
            return false;
        }
        if !self.nearest.accepts(next) {
            return true;
        }
        if self.visited >= self.max_visits {
            // Enough if the walk is past the `k` nearest matches. More were
            // only wanted to be sure of that.
            let last = self.nearest.found.get(self.k - 1);
            self.gave_up = last.is_none_or(|last| next < last.distance);
            return true;
        }
        if self.visited >= 64 && self.visited.is_multiple_of(16) {
            // What finding enough matches takes at this rate, and what it takes
            // to check all vectors and read those that match
            let missing = self.nearest.limit - self.nearest.found.len();
            let walk = missing.saturating_mul(self.checked) / self.matched.max(1);
            let scan = match &self.filter.allowed {
                Some(allowed) => allowed.len(),
                None => {
                    self.num_vectors / CHECKS_PER_READ
                        + self.num_vectors.saturating_mul(self.matched) / self.checked.max(1)
                }
            };
            self.gave_up = walk > scan;
        }
        self.gave_up
    }

    fn visit(&mut self, node: u64, record: Record<'_>, distance: f32) -> crate::Result<()> {
        self.visited += 1;
        let found = Found {
            distance,
            node,
            id: record.id(),
        };
        self.starts.insert(found);
        if self.nearest.accepts(distance) {
            self.checked += 1;
            if self.filter.is_none() || self.filter.matches(self.source, found.id)? {
                self.matched += 1;
                self.nearest.insert(found);
            }
        }
        Ok(())
    }
}

/// Compare the target with all vectors that match, one at a time.
fn scan(
    source: &impl Source,
    shape: Shape,
    target: &Target,
    filter: &Filter<'_>,
    k: usize,
) -> crate::Result<Nearest> {
    let mut nearest = Nearest::new(k);
    let mut vector = vec![0.0; shape.dim];
    let mut compare = |id: u64, node: u64| {
        let bytes = source
            .node(node_key(0, node))?
            .ok_or_else(|| corrupted("the node of a vector is missing"))?;
        let record = shape.read(&bytes).map_err(corrupted)?;
        if record.id() != id {
            return Err(corrupted("a node belongs to another vector"));
        }
        record.read_vector(&mut vector);
        nearest.insert(Found {
            distance: target.distance(&vector),
            node,
            id,
        });
        Ok(())
    };
    if let Some(allowed) = &filter.allowed {
        for &id in allowed {
            if filter.matches(source, id)?
                && let Some(node) = source.find(id)?
            {
                compare(id, node)?;
            }
        }
    } else if let Some(metadata_filter) = filter.metadata {
        source.each_metadata(&mut |id, metadata| {
            if filter.matches_id(id)
                && passes_filter(metadata, metadata_filter)
                && let Some(node) = source.find(id)?
            {
                compare(id, node)?;
            }
            Ok(())
        })?;
    } else {
        source.each_id(&mut |id, node| {
            if filter.matches_id(id) {
                compare(id, node)?;
            }
            Ok(())
        })?;
    }
    Ok(nearest)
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

    let ef = params.ef.unwrap_or(config.ef_search).clamp(1, MAX_EF) as usize;
    let ef = ef.max(k);
    let nearest = if ef >= candidates || ef > MAX_EF as usize {
        scan(source, shape, &target, filter, k)?
    } else {
        let filtered = !filter.is_none();
        let max_visits = MAX_FILTERED_WALK.max(ef);
        // With a filter, the walk ends when it has found this many. More than
        // `k`, so that it also looks behind vectors that do not match.
        let collect = if filtered { k.max(ef / 2) } else { k };
        let mut visitor = Filtered::new(source, filter, num_vectors, k, collect, max_visits);
        let width = if filtered { max_visits } else { ef };
        // The upper level has the longest vectors, which are likely results.
        let first_level = u8::from(by_dot_product).min(config.top_level);
        let mut starts = descend(source, shape, config, &target, first_level)?;
        for level in (0..=first_level).rev() {
            walk(source, shape, &target, level, &starts, width, &mut visitor)?;
            if visitor.gave_up {
                break;
            }
            starts = visitor.starts.nodes();
        }
        // There may be more matches than the walk has found.
        if visitor.gave_up || visitor.nearest.found.len() < k {
            scan(source, shape, &target, filter, k)?
        } else {
            visitor.nearest
        }
    };

    Ok(nearest
        .found
        .into_iter()
        .take(k)
        .map(|found| Neighbor {
            key: found.id,
            distance: match config.metric {
                // For normalized vectors
                DistanceMetric::Cosine => (found.distance * 0.5).min(2.0),
                _ => found.distance,
            },
        })
        .filter(|x| params.max_distance.is_none_or(|max| x.distance <= max))
        .collect())
}
