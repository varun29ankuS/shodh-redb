use alloc::format;

use crate::error::StorageError;
use crate::ivfpq::MetadataFilter;
use crate::vector_ops::DistanceMetric;

/// Version of the layout of an index. Stored in every index.
pub(super) const LAYOUT_VERSION: u8 = 1;
/// Size of the stored configuration.
pub(super) const CONFIG_SIZE: usize = 72;
/// Levels above this one do not exist.
pub(super) const MAX_LEVEL: u8 = 15;
/// Node numbers have 47 bits.
pub(super) const MAX_NODES: u64 = 1 << 47;

const MAX_DIM: u32 = 16_384;
const MAX_DEGREE: u16 = 256;
/// Bounds the memory of a search, together with the size of a record.
pub(super) const MAX_EF: u32 = 4096;

/// The space a leaf page of the B-tree needs for one record besides its bytes:
/// page header, end offset and key.
const LEAF_OVERHEAD: usize = 16;
const PAGE_SIZE: usize = 4096;

/// Definition of a graph vector index.
///
/// Passed to `open_graph_index()` to create or open the index. An existing
/// index keeps the settings it was created with; opening it with another
/// dimension or metric is an error.
#[derive(Debug, Clone)]
pub struct GraphIndexDefinition {
    name: &'static str,
    dim: u32,
    metric: DistanceMetric,
    links: u16,
    max_degree: u16,
    ef_construction: u32,
    ef_search: u32,
    seed: u64,
}

impl GraphIndexDefinition {
    /// Create a definition with default settings.
    ///
    /// `metric` is Euclidean, cosine or dot product. Manhattan is not supported.
    pub const fn new(name: &'static str, dim: u32, metric: DistanceMetric) -> Self {
        Self {
            name,
            dim,
            metric,
            links: 12,
            max_degree: default_max_degree(dim),
            ef_construction: 100,
            // The best results for the dot product are not close to each other,
            // so the search has to look further.
            ef_search: match metric {
                DistanceMetric::DotProduct => 192,
                _ => 96,
            },
            seed: 0,
        }
    }

    /// Set how many existing vectors a new one is linked to at most.
    ///
    /// Each of them is rewritten, so this is the main setting for the bytes
    /// written per insert. More links give a better recall.
    #[must_use]
    pub const fn with_links(mut self, links: u16) -> Self {
        self.links = links;
        self
    }

    /// Set how many links a vector may have, its own and those of later vectors.
    ///
    /// The default fits the record into as few pages as possible.
    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: u16) -> Self {
        self.max_degree = max_degree;
        self
    }

    /// Set how many vectors an insert reads to find the best links.
    ///
    /// They are held in memory during the insert, 4 bytes per dimension.
    #[must_use]
    pub const fn with_ef_construction(mut self, ef: u32) -> Self {
        self.ef_construction = ef;
        self
    }

    /// Set how many vectors a search reads by default. More are slower and give
    /// a better recall.
    #[must_use]
    pub const fn with_ef_search(mut self, ef: u32) -> Self {
        self.ef_search = ef;
        self
    }

    /// Set the seed of all random choices. The same seed and the same operations
    /// give the same index on the same kind of processor.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns the index name.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    pub(super) fn to_config(&self) -> GraphIndexConfig {
        GraphIndexConfig {
            dim: self.dim,
            metric: self.metric,
            links: self.links,
            max_degree: self.max_degree,
            ef_construction: self.ef_construction,
            ef_search: self.ef_search,
            seed: self.seed,
            num_vectors: 0,
            next_node: 0,
            entry: 0,
            top_level: 0,
            length_scale: 0.0,
        }
    }
}

/// Bits of the code of a vector. Vectors of few dimensions get more bits than
/// dimensions, because the estimates would be too rough otherwise.
pub(super) const fn code_bits(dim: u32) -> usize {
    let dim = dim as usize;
    let bits = if dim < 128 { 128 } else { dim };
    bits.div_ceil(64) * 64
}

/// The fewest links per vector with which its links can always be rearranged.
const MIN_MAX_DEGREE: u16 = 4;

/// The most links, up to 40, that fit into the smallest page with room for 20.
const fn default_max_degree(dim: u32) -> u16 {
    // More is an error later, and must not overflow here.
    let dim = if dim > MAX_DIM { MAX_DIM } else { dim };
    let fixed = LEAF_OVERHEAD + super::node::HEADER + dim as usize * 4;
    let link = super::node::LINK_HEADER + code_bits(dim) / 8;
    let mut page = PAGE_SIZE;
    while page < fixed + 20 * link {
        page *= 2;
    }
    let fit = (page - fixed) / link;
    if fit < 40 {
        // Less than 40
        #[allow(clippy::cast_possible_truncation)]
        let fit = fit as u16;
        fit
    } else {
        40
    }
}

/// The settings and state of a graph index, as stored in it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GraphIndexConfig {
    /// Vector dimensionality.
    pub dim: u32,
    /// Distance metric.
    pub metric: DistanceMetric,
    /// How many vectors a new one is linked to at most.
    pub links: u16,
    /// How many links a vector may have.
    pub max_degree: u16,
    /// How many vectors an insert reads to find the best links.
    pub ef_construction: u32,
    /// How many vectors a search reads by default.
    pub ef_search: u32,
    /// Seed of all random choices.
    pub seed: u64,
    /// Number of vectors in the index.
    pub num_vectors: u64,
    /// The number of the next node. Numbers are not used again.
    pub(super) next_node: u64,
    /// The node where searches begin, on the top level.
    pub(super) entry: u64,
    pub(super) top_level: u8,
    /// Times the sixth power of its length, this is the probability that a vector
    /// gets on level 1. Follows the lengths of the inserted vectors. Only for the
    /// dot product, and zero until there is a vector that is not zero.
    pub(super) length_scale: f64,
}

fn metric_byte(metric: DistanceMetric) -> u8 {
    match metric {
        DistanceMetric::Cosine => 0,
        DistanceMetric::EuclideanSq => 1,
        DistanceMetric::DotProduct => 2,
        DistanceMetric::Manhattan => 3,
    }
}

impl GraphIndexConfig {
    pub(super) fn validate(&self) -> crate::Result<()> {
        let error = if self.metric == DistanceMetric::Manhattan {
            "the Manhattan distance is not supported"
        } else if self.dim == 0 || self.dim > MAX_DIM {
            "dim must be between 1 and 16384"
        } else if self.links < 2 {
            "links must be at least 2"
        } else if self.max_degree < self.links
            || self.max_degree < MIN_MAX_DEGREE
            || self.max_degree > MAX_DEGREE
        {
            "max_degree must be at least links, at least 4, and at most 256"
        } else if self.ef_construction < u32::from(self.links) || self.ef_construction > MAX_EF {
            "ef_construction must be at least links, and at most 4096"
        } else if self.ef_search == 0 || self.ef_search > MAX_EF {
            "ef_search must be between 1 and 4096"
        } else {
            return Ok(());
        };
        Err(StorageError::invalid_index_config(format!(
            "graph index: {error}"
        )))
    }

    /// Layout, little-endian: version (1), metric (1), top level (1), zero (1),
    /// dim (4), links (2), max degree (2), ef construction (4), ef search (4),
    /// zero (4), seed (8), vectors (8), next node (8), entry (8), length scale (8),
    /// zero (8).
    pub(super) fn encode(&self) -> [u8; CONFIG_SIZE] {
        let mut buf = [0; CONFIG_SIZE];
        buf[0] = LAYOUT_VERSION;
        buf[1] = metric_byte(self.metric);
        buf[2] = self.top_level;
        buf[4..8].copy_from_slice(&self.dim.to_le_bytes());
        buf[8..10].copy_from_slice(&self.links.to_le_bytes());
        buf[10..12].copy_from_slice(&self.max_degree.to_le_bytes());
        buf[12..16].copy_from_slice(&self.ef_construction.to_le_bytes());
        buf[16..20].copy_from_slice(&self.ef_search.to_le_bytes());
        buf[24..32].copy_from_slice(&self.seed.to_le_bytes());
        buf[32..40].copy_from_slice(&self.num_vectors.to_le_bytes());
        buf[40..48].copy_from_slice(&self.next_node.to_le_bytes());
        buf[48..56].copy_from_slice(&self.entry.to_le_bytes());
        buf[56..64].copy_from_slice(&self.length_scale.to_le_bytes());
        buf
    }

    pub(super) fn decode(name: &str, data: &[u8]) -> crate::Result<Self> {
        let corrupted = |what: &str| {
            StorageError::Corrupted(format!("graph index '{name}': stored settings: {what}"))
        };
        match data.first() {
            None => return Err(corrupted("empty")),
            Some(&LAYOUT_VERSION) => {}
            Some(version) => {
                return Err(StorageError::format_error(format!(
                    "graph index '{name}' has layout version {version}, \
                     this version of the library reads {LAYOUT_VERSION}"
                )));
            }
        }
        let data: &[u8; CONFIG_SIZE] = data.try_into().map_err(|_| corrupted("wrong length"))?;
        let u16_at = |at: usize| u16::from_le_bytes([data[at], data[at + 1]]);
        let u32_at =
            |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        let u64_at = |at: usize| u64::from(u32_at(at)) | (u64::from(u32_at(at + 4)) << 32);
        let config = Self {
            dim: u32_at(4),
            metric: match data[1] {
                0 => DistanceMetric::Cosine,
                1 => DistanceMetric::EuclideanSq,
                2 => DistanceMetric::DotProduct,
                _ => return Err(corrupted("unknown metric")),
            },
            links: u16_at(8),
            max_degree: u16_at(10),
            ef_construction: u32_at(12),
            ef_search: u32_at(16),
            seed: u64_at(24),
            num_vectors: u64_at(32),
            next_node: u64_at(40),
            entry: u64_at(48),
            top_level: data[2],
            length_scale: f64::from_bits(u64_at(56)),
        };
        if config.validate().is_err() {
            return Err(corrupted("value out of range"));
        }
        if config.top_level > MAX_LEVEL
            || config.next_node > MAX_NODES
            || config.num_vectors > config.next_node
            || (config.num_vectors > 0 && config.entry >= config.next_node)
            || !config.length_scale.is_finite()
            || config.length_scale < 0.0
        {
            return Err(corrupted("inconsistent"));
        }
        Ok(config)
    }
}

/// Parameters of a search in a graph index.
#[derive(Debug, Clone)]
pub struct GraphSearchParams {
    /// Number of results.
    pub k: usize,
    /// How many vectors to read, at least `k`. `None` is the setting of the
    /// index. Values above 4096 count as 4096.
    pub ef: Option<u32>,
    /// Only return vectors whose metadata matches. A vector without metadata,
    /// or with unreadable metadata, does not match.
    pub filter: Option<MetadataFilter>,
    /// Only return vectors up to this distance.
    pub max_distance: Option<f32>,
}

impl GraphSearchParams {
    /// Search for the `k` nearest vectors with default settings.
    pub fn top_k(k: usize) -> Self {
        Self {
            k,
            ef: None,
            filter: None,
            max_distance: None,
        }
    }

    /// Set how many vectors to read. More are slower and give a better recall.
    #[must_use]
    pub fn with_ef(mut self, ef: u32) -> Self {
        self.ef = Some(ef);
        self
    }

    /// Only return vectors whose metadata matches.
    #[must_use]
    pub fn with_filter(mut self, filter: MetadataFilter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Only return vectors up to this distance, in the unit of the results:
    /// squared for Euclidean, `1 - cosine`, or the negated dot product.
    #[must_use]
    pub fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = Some(max_distance);
        self
    }

    /// Only return vectors with at least this cosine similarity.
    /// For an index with [`DistanceMetric::Cosine`].
    #[must_use]
    pub fn with_min_cosine_similarity(self, similarity: f32) -> Self {
        self.with_max_distance(1.0 - similarity)
    }

    /// Only return vectors with at least this dot product.
    /// For an index with [`DistanceMetric::DotProduct`].
    #[must_use]
    pub fn with_min_dot_product(self, dot_product: f32) -> Self {
        self.with_max_distance(-dot_product)
    }
}
