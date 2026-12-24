use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::config::{
    GraphIndexConfig, GraphIndexDefinition, GraphSearchParams, MAX_LEVEL, MAX_NODES,
};
use super::node::{Record, Shape, node_key, split_key};
use super::quantize::{Code, Random, Rotation, encode, estimate_cosine};
use super::search::{
    Filter, Nodes, STARTS, Source, Target, Visitor, corrupted, descend, prepare_vector, search,
    walk,
};
#[cfg(feature = "metrics")]
use crate::compat::Arc;
use crate::error::StorageError;
use crate::ivfpq::MetadataMap;
#[cfg(feature = "metrics")]
use crate::observer::DbMetrics;
use crate::storage_traits::{ReadTable, StorageRead, StorageWrite, WriteTable};
use crate::table::PanicGuard;
use crate::vector_ops::{DistanceMetric, Neighbor, euclidean_distance_sq, sqrt_f32};
use crate::{ReadableTable, TableDefinition, TableError, WriteTransaction};

const CONFIG_KEY: &str = "config";

/// Memory for changed records during a batch.
#[cfg(feature = "std")]
const DEFAULT_BATCH_MEMORY: usize = 4 * 1024 * 1024;
#[cfg(not(feature = "std"))]
const DEFAULT_BATCH_MEMORY: usize = 64 * 1024;

/// An eviction should leave the other vector with at least this many links.
const MIN_DEGREE: usize = 2;
/// How many vectors to look at for an eviction.
const EVICTION_ATTEMPTS: usize = 4;

/// Names of the tables of an index.
pub(crate) fn table_names(index: &str) -> [String; 4] {
    [
        settings_name(index),
        nodes_name(index),
        ids_name(index),
        metadata_name(index),
    ]
}

/// Whether a graph index has a table with this name.
///
/// Before the prefix was reserved, an application could use it for its own
/// tables. An index has all of its tables, and settings.
pub(crate) fn has_table(txn: &WriteTransaction, table: &str) -> Result<bool, TableError> {
    let Some((index, _)) = (table.strip_prefix("__graph:")).and_then(|x| x.rsplit_once(':')) else {
        return Ok(false);
    };
    let names = table_names(index);
    if !names.iter().any(|name| name == table) {
        return Ok(false);
    }
    for name in &names {
        if !txn.storage_table_exists(name)? {
            return Ok(false);
        }
    }
    match txn.open_table(bytes_table::<&str>(&names[0])) {
        Ok(settings) => Ok(settings.get(CONFIG_KEY)?.is_some()),
        Err(TableError::TableTypeMismatch { .. } | TableError::TypeDefinitionChanged { .. }) => {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

pub(super) fn settings_name(index: &str) -> String {
    format!("__graph:{index}:meta")
}
pub(super) fn nodes_name(index: &str) -> String {
    format!("__graph:{index}:nodes")
}
pub(super) fn ids_name(index: &str) -> String {
    format!("__graph:{index}:ids")
}
pub(super) fn metadata_name(index: &str) -> String {
    format!("__graph:{index}:vmeta")
}

fn bytes_table<K: crate::Key + 'static>(name: &str) -> TableDefinition<'_, K, &'static [u8]> {
    TableDefinition::new_internal(name)
}
fn ids_table(name: &str) -> TableDefinition<'_, u64, u64> {
    TableDefinition::new_internal(name)
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

struct Tables<N, I, M> {
    nodes: N,
    ids: I,
    metadata: M,
}

macro_rules! impl_source {
    ($wrapper:ident, $table:ident) => {
        struct $wrapper<N, I, M>(Tables<N, I, M>);

        impl<N, I, M> Nodes for $wrapper<N, I, M>
        where
            N: $table<u64, &'static [u8]>,
        {
            fn node(&self, key: u64) -> crate::Result<Option<Cow<'_, [u8]>>> {
                let record = self.0.nodes.st_get(&key)?;
                Ok(record.map(|x| Cow::Owned(x.into_bytes())))
            }
        }

        impl<N, I, M> Source for $wrapper<N, I, M>
        where
            N: $table<u64, &'static [u8]>,
            I: $table<u64, u64>,
            M: $table<u64, &'static [u8]>,
        {
            fn find(&self, id: u64) -> crate::Result<Option<u64>> {
                Ok(self.0.ids.st_get(&id)?.map(|x| x.value()))
            }

            fn metadata(&self, id: u64) -> crate::Result<Option<Vec<u8>>> {
                Ok(self.0.metadata.st_get(&id)?.map(|x| x.into_bytes()))
            }

            fn each_id(
                &self,
                visit: &mut dyn FnMut(u64, u64) -> crate::Result<()>,
            ) -> crate::Result<()> {
                for entry in self.0.ids.st_range(None, None, true, true)? {
                    let (id, node) = entry?;
                    visit(id.value(), node.value())?;
                }
                Ok(())
            }

            fn each_node(
                &self,
                visit: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>,
            ) -> crate::Result<()> {
                for entry in self.0.nodes.st_range(None, None, true, true)? {
                    let (key, record) = entry?;
                    visit(key.value(), record.value())?;
                }
                Ok(())
            }

            fn each_metadata(
                &self,
                visit: &mut dyn FnMut(u64, &[u8]) -> crate::Result<()>,
            ) -> crate::Result<()> {
                for entry in self.0.metadata.st_range(None, None, true, true)? {
                    let (id, metadata) = entry?;
                    visit(id.value(), metadata.value())?;
                }
                Ok(())
            }
        }
    };
}

impl_source!(ReadSource, ReadTable);
impl_source!(WriteSource, WriteTable);

fn decode_settings(
    name: &str,
    stored: Option<crate::storage_traits::OwnedKv<&'static [u8]>>,
) -> crate::Result<GraphIndexConfig> {
    let stored = stored.ok_or_else(|| {
        StorageError::Corrupted(format!("graph index '{name}': the settings are missing"))
    })?;
    GraphIndexConfig::decode(name, stored.value())
}

fn check_definition(
    definition: &GraphIndexDefinition,
    config: &GraphIndexConfig,
) -> crate::Result<()> {
    let requested = definition.to_config();
    if requested.dim != config.dim {
        return Err(StorageError::dimension_mismatch(
            definition.name(),
            config.dim as usize,
            requested.dim as usize,
        ));
    }
    if requested.metric != config.metric {
        return Err(StorageError::invalid_index_config(format!(
            "graph index '{}' was created with the metric {}, not {}",
            definition.name(),
            config.metric,
            requested.metric,
        )));
    }
    Ok(())
}

fn sorted_ids(allowed: &[u64]) -> Vec<u64> {
    let mut allowed = allowed.to_vec();
    allowed.sort_unstable();
    allowed.dedup();
    allowed
}

/// A graph vector index opened for reading.
///
/// Obtained via [`crate::ReadTransaction::open_graph_index`].
pub struct ReadOnlyGraphIndex {
    name: String,
    config: GraphIndexConfig,
    #[cfg(feature = "metrics")]
    db_metrics: Arc<DbMetrics>,
}

impl ReadOnlyGraphIndex {
    pub(crate) fn open<R: StorageRead>(
        txn: &R,
        definition: &GraphIndexDefinition,
        #[cfg(feature = "metrics")] db_metrics: Arc<DbMetrics>,
    ) -> crate::Result<Self> {
        let name = String::from(definition.name());
        let config = Self::read_config(txn, &name)?;
        check_definition(definition, &config)?;
        Ok(Self {
            name,
            config,
            #[cfg(feature = "metrics")]
            db_metrics,
        })
    }

    /// Fails with [`StorageError::TableDoesNotExist`] if there is no such index.
    fn read_config<R: StorageRead>(txn: &R, name: &str) -> crate::Result<GraphIndexConfig> {
        let table_name = settings_name(name);
        let table = txn
            .open_storage_table(bytes_table::<&str>(&table_name))
            .map_err(|error| match error {
                StorageError::TableDoesNotExist(_) => {
                    StorageError::TableDoesNotExist(String::from(name))
                }
                error => error,
            })?;
        decode_settings(name, table.st_get(&CONFIG_KEY)?)
    }

    fn source<'a, R: StorageRead>(&self, txn: &'a R) -> crate::Result<impl Source + use<'a, R>> {
        Ok(ReadSource(Tables {
            nodes: txn.open_storage_table(bytes_table(&nodes_name(&self.name)))?,
            ids: txn.open_storage_table(ids_table(&ids_name(&self.name)))?,
            metadata: txn.open_storage_table(bytes_table(&metadata_name(&self.name)))?,
        }))
    }

    /// Returns the settings, and the number of vectors when it was opened.
    pub fn config(&self) -> &GraphIndexConfig {
        &self.config
    }

    /// Find the vectors nearest to `query`, the nearest first.
    ///
    /// Returns `params.k` vectors if so many match the filter and are within the
    /// maximum distance. Fails if the query has a wrong dimension or a value that
    /// is not finite, or is zero for the cosine distance.
    ///
    /// `txn` decides which version of the index is searched. If there is none in
    /// it, this fails with [`StorageError::TableDoesNotExist`].
    pub fn search<R: StorageRead>(
        &self,
        txn: &R,
        query: &[f32],
        params: &GraphSearchParams,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        self.search_filtered(txn, query, params, None, None)
    }

    /// Like [`Self::search`], but only for vectors with one of the ids in
    /// `allowed`, which may be in any order.
    pub fn search_ids<R: StorageRead>(
        &self,
        txn: &R,
        query: &[f32],
        params: &GraphSearchParams,
        allowed: &[u64],
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        self.search_filtered(txn, query, params, Some(sorted_ids(allowed)), None)
    }

    /// Like [`Self::search`], but only for vectors for whose id `predicate`
    /// returns true. It may be called for any id, in any order.
    pub fn search_where<R: StorageRead>(
        &self,
        txn: &R,
        query: &[f32],
        params: &GraphSearchParams,
        predicate: impl Fn(u64) -> bool,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        self.search_filtered(txn, query, params, None, Some(&predicate))
    }

    fn search_filtered<R: StorageRead>(
        &self,
        txn: &R,
        query: &[f32],
        params: &GraphSearchParams,
        allowed: Option<Vec<u64>>,
        predicate: Option<&dyn Fn(u64) -> bool>,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        // Not `self.config`, in case `txn` is another transaction
        let config = Self::read_config(txn, &self.name)?;
        #[cfg(feature = "metrics")]
        self.db_metrics
            .vector_searches
            .fetch_add(1, portable_atomic::Ordering::Relaxed);
        let filter = Filter {
            metadata: params.filter.as_ref(),
            predicate,
            allowed,
        };
        search(
            &self.source(txn)?,
            &self.name,
            &config,
            query,
            params,
            &filter,
        )
    }

    /// Returns the vector with this id. For the cosine distance, it is normalized.
    pub fn get<R: StorageRead>(&self, txn: &R, id: u64) -> crate::Result<Option<Vec<f32>>> {
        let config = Self::read_config(txn, &self.name)?;
        get(&self.source(txn)?, Shape::new(&config), id)
    }

    /// Check that the whole index is consistent: every vector has its nodes and
    /// the other way around, every link is right and leads both ways, and every
    /// vector can be reached from every other one.
    ///
    /// Reads each vector and all it is linked with, and needs up to 32 bytes of
    /// memory per vector.
    pub fn verify<R: StorageRead>(&self, txn: &R) -> crate::Result<()> {
        let config = Self::read_config(txn, &self.name)?;
        verify(&self.source(txn)?, &config)
    }
}

fn get(source: &impl Source, shape: Shape, id: u64) -> crate::Result<Option<Vec<f32>>> {
    let Some(node) = source.find(id)? else {
        return Ok(None);
    };
    let bytes = source
        .node(node_key(0, node))?
        .ok_or_else(|| corrupted("the node of a vector is missing"))?;
    Ok(Some(shape.read(&bytes).map_err(corrupted)?.vector()))
}

/// The nodes of a level, and the links that are kept.
#[derive(Default)]
struct Level {
    /// By ascending number
    nodes: Vec<u64>,
    /// From the smaller number to the larger one
    kept: Vec<(u64, u64)>,
}

impl Level {
    /// Check that the kept links are a tree of all nodes.
    fn verify(&self) -> crate::Result<()> {
        fn root(parents: &mut [usize], mut i: usize) -> usize {
            while parents[i] != i {
                parents[i] = parents[parents[i]];
                i = parents[i];
            }
            i
        }
        // Each link has to connect two groups of nodes. If there is one link
        // less than nodes, a single group is left.
        let mut parents: Vec<usize> = (0..self.nodes.len()).collect();
        for (a, b) in &self.kept {
            let (Ok(a), Ok(b)) = (self.nodes.binary_search(a), self.nodes.binary_search(b)) else {
                return Err(corrupted("a link leads to a missing node"));
            };
            let (a, b) = (root(&mut parents, a), root(&mut parents, b));
            if a == b {
                return Err(corrupted("the kept links are not a tree"));
            }
            parents[a] = b;
        }
        if self.kept.len() + 1 < self.nodes.len() {
            return Err(corrupted("some vectors cannot be reached"));
        }
        Ok(())
    }
}

/// Check one node and its links.
fn verify_node(
    source: &impl Source,
    config: &GraphIndexConfig,
    rotation: &Rotation,
    (level, node): (u8, u64),
    record: Record<'_>,
    kept: &mut Vec<(u64, u64)>,
) -> crate::Result<()> {
    let shape = Shape::new(config);
    let id = record.id();
    let is_removed = record.is_removed();
    let highest = record.level();
    // The highest level of a removed node can be gone. The others are checked by the caller.
    if level > highest || (highest > config.top_level && !is_removed) || node >= config.next_node {
        return Err(corrupted("a node has a wrong number or level"));
    }
    let vector = record.vector();
    if level == 0 {
        if (source.find(id)? != Some(node)) != is_removed {
            return Err(corrupted("a node belongs to no vector"));
        }
        if vector.iter().any(|x| !x.is_finite()) {
            return Err(corrupted("a vector is not finite"));
        }
        for level in 1..=highest {
            // A removed node is deleted from the highest level downwards.
            if !is_removed && source.node(node_key(level, node))?.is_none() {
                return Err(corrupted("a node is missing on an upper level"));
            }
        }
    } else {
        let bytes = source
            .node(node_key(level - 1, node))?
            .ok_or_else(|| corrupted("a node is missing on a lower level"))?;
        let lower = shape.read(&bytes).map_err(corrupted)?;
        if lower.id() != id
            || lower.level() != highest
            || lower.is_removed() != is_removed
            || lower.vector() != vector
        {
            return Err(corrupted("a node is not the same on all levels"));
        }
    }
    if is_removed
        && record.kept_degree() <= MAX_SPLICED
        && (level == highest || source.node(node_key(level + 1, node))?.is_none())
    {
        return Err(corrupted("a removed node was not deleted"));
    }
    let rotated = rotation.apply(&vector);
    let mut linked = Vec::new();
    for link in record.links() {
        linked.push(link.node);
        let Some(bytes) = source.node(node_key(level, link.node))? else {
            // The one it leads to was deleted, see `super::node`.
            if link.kept || link.node >= config.next_node {
                return Err(corrupted("a link leads to a missing node"));
            }
            continue;
        };
        let other = shape.read(&bytes).map_err(corrupted)?;
        let is_mutual = other.links().any(|x| x.node == node && x.kept == link.kept);
        if link.node == node || !is_mutual {
            return Err(corrupted("a link does not lead both ways"));
        }
        let code = encode(&rotated, &rotation.apply(&other.vector()));
        if link.id != other.id()
            || code.signs != link.signs
            || code.factor.to_bits() != link.factor.to_bits()
            || code.offset.to_bits() != link.offset.to_bits()
        {
            return Err(corrupted("a link does not fit the vector it leads to"));
        }
        if link.kept && node < link.node {
            kept.push((node, link.node));
        }
    }
    linked.sort_unstable();
    linked.dedup();
    if linked.len() != record.degree() {
        return Err(corrupted("a node has a link twice"));
    }
    Ok(())
}

fn verify(source: &impl Source, config: &GraphIndexConfig) -> crate::Result<()> {
    let shape = Shape::new(config);
    let rotation = Rotation::new(shape.bits, config.seed);
    let mut nodes = 0u64;
    let mut current = (0, Level::default());
    source.each_node(&mut |key, bytes| {
        let (level, node) = split_key(key);
        let level = u8::try_from(level)
            .ok()
            .filter(|level| *level <= config.top_level)
            .ok_or_else(|| corrupted("a node has a wrong number or level"))?;
        if level != current.0 {
            current.1.verify()?;
            current = (level, Level::default());
        }
        current.1.nodes.push(node);
        let record = shape.read(bytes).map_err(corrupted)?;
        nodes += u64::from(level == 0 && !record.is_removed());
        let kept = &mut current.1.kept;
        verify_node(source, config, &rotation, (level, node), record, kept)
    })?;
    current.1.verify()?;

    // Every node of the lowest level has an id of its own, so with the same
    // number of ids there are no others.
    let mut ids = 0u64;
    source.each_id(&mut |_, _| {
        ids += 1;
        Ok(())
    })?;
    if ids != nodes || ids != config.num_vectors {
        return Err(corrupted("the number of vectors is wrong"));
    }
    let entry = node_key(config.top_level, config.entry);
    if ids > 0 && source.node(entry)?.is_none() {
        return Err(corrupted("the node where searches begin is missing"));
    }
    source.each_metadata(&mut |id, _| match source.find(id)? {
        Some(_) => Ok(()),
        None => Err(corrupted("there is metadata of a missing vector")),
    })
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// A removed node with more links that are kept than this stays if the storage is
/// too full for replacing them.
const MAX_SPLICED: usize = 2;

/// Pages for the changes that belong to an operation, besides the records of nodes:
/// vectors by id, metadata, settings, and the inner pages of the tables. Also the
/// ones that have to be free for storing anything at all, so that an insert does not
/// fail because it deletes a removed node.
const OTHER_PAGES: usize = 16;

/// What the changes are for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Purpose {
    Insert,
    /// This may use the space that a full storage keeps for deleting.
    Remove,
}

impl Purpose {
    fn store<K: crate::Key + 'static, V: crate::Value + 'static>(
        self,
        table: &mut impl WriteTable<K, V>,
        key: &K::SelfType<'_>,
        value: &V::SelfType<'_>,
    ) -> crate::Result<()> {
        match self {
            Self::Insert => table.st_insert(key, value).map(|_| ()),
            Self::Remove => table.st_insert_for_removal(key, value),
        }
    }
}

/// Changed records. `None` is a removed one.
type Changes = BTreeMap<u64, Option<Vec<u8>>>;

/// Changes the records of nodes.
///
/// An operation first makes all its changes in `operation`, so that nothing has
/// changed if it fails, for example because a record is damaged. `batch` has the
/// changes of earlier operations, so that a record they have in common is
/// written once.
struct Editor<'txn, T, N> {
    txn: &'txn T,
    purpose: Purpose,
    table: N,
    shape: Shape,
    rotation: Rotation,
    operation: Changes,
    batch: Changes,
    batch_bytes: usize,
}

impl<T, N: WriteTable<u64, &'static [u8]>> Nodes for Editor<'_, T, N> {
    fn node(&self, key: u64) -> crate::Result<Option<Cow<'_, [u8]>>> {
        if let Some(changed) = self.operation.get(&key).or_else(|| self.batch.get(&key)) {
            return Ok(changed.as_deref().map(Cow::Borrowed));
        }
        let record = self.table.st_get(&key)?;
        Ok(record.map(|x| Cow::Owned(x.into_bytes())))
    }
}

impl<T: StorageWrite, N: WriteTable<u64, &'static [u8]>> Editor<'_, T, N> {
    /// Returns the record for changing it, or `None` if there is none.
    fn edit(&mut self, key: u64) -> crate::Result<Option<&mut Vec<u8>>> {
        if !self.operation.contains_key(&key) {
            let Some(record) = self.node(key)? else {
                return Ok(None);
            };
            self.shape.read(&record).map_err(corrupted)?;
            let record = record.into_owned();
            self.operation.insert(key, Some(record));
        }
        Ok(self.operation.get_mut(&key).and_then(Option::as_mut))
    }

    fn finish_operation(&mut self, memory: usize) -> crate::Result<()> {
        let size = |record: &Option<Vec<u8>>| 64 + record.as_ref().map_or(0, Vec::len);
        for (key, record) in core::mem::take(&mut self.operation) {
            self.batch_bytes += size(&record);
            if let Some(old) = self.batch.insert(key, record) {
                self.batch_bytes -= size(&old);
            }
        }
        if self.batch_bytes > memory {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> crate::Result<()> {
        self.batch_bytes = 0;
        for (key, record) in core::mem::take(&mut self.batch) {
            match record {
                Some(record) => {
                    let record = record.as_slice();
                    self.purpose.store(&mut self.table, &key, &record)?;
                }
                None => {
                    self.table.st_remove(&key)?;
                }
            }
        }
        Ok(())
    }

    /// Whether so many more records can be changed without the space that is kept
    /// for deleting. Each of them can be on another page.
    fn has_space_for(&self, records: usize) -> crate::Result<bool> {
        let waiting = self.batch.len() + self.operation.len();
        let space = (self.txn).values_without_reserve(self.shape.max_record_len())?;
        Ok(space.is_none_or(|space| space >= waiting + records + OTHER_PAGES))
    }

    /// Returns any node on this level.
    fn any_node(&self, level: u8) -> crate::Result<Option<u64>> {
        let (first, last) = (node_key(level, 0), node_key(level, MAX_NODES - 1));
        for changes in [&self.operation, &self.batch] {
            for (key, record) in changes.range(first..=last) {
                if record.is_some() && self.node(*key)?.is_some() {
                    return Ok(Some(split_key(*key).1));
                }
            }
        }
        for entry in self.table.st_range(Some(&first), Some(&last), true, true)? {
            let key = entry?.0.value();
            if self.node(key)?.is_some() {
                return Ok(Some(split_key(key).1));
            }
        }
        Ok(None)
    }

    fn end(&self, level: u8, node: u64) -> crate::Result<End> {
        let bytes = self
            .node(node_key(level, node))?
            .ok_or_else(|| corrupted("a node is missing"))?;
        let record = self.shape.read(&bytes).map_err(corrupted)?;
        Ok(End {
            node,
            id: record.id(),
            rotated: self.rotation.apply(&record.vector()),
        })
    }

    /// Returns the number of links, and how many of them are kept.
    fn degree(&self, level: u8, node: u64) -> crate::Result<(usize, usize)> {
        self.degree_if_exists(level, node)?
            .ok_or_else(|| corrupted("a node is missing"))
    }

    fn degree_if_exists(&self, level: u8, node: u64) -> crate::Result<Option<(usize, usize)>> {
        let Some(bytes) = self.node(node_key(level, node))? else {
            return Ok(None);
        };
        let record = self.shape.read(&bytes).map_err(corrupted)?;
        Ok(Some((record.degree(), record.kept_degree())))
    }

    /// Whether the node can get another link that is kept.
    fn can_keep_more(&self, level: u8, node: u64) -> crate::Result<bool> {
        Ok(self.degree(level, node)?.1 < self.shape.max_degree)
    }

    /// Returns a node that can get another link that is kept, and is connected
    /// with `start` by such links.
    ///
    /// These links are a tree, so a way that never turns back ends at a node with
    /// one of them, if there is no node with room before.
    fn find_room(&self, level: u8, start: u64) -> crate::Result<u64> {
        let (mut last, mut node) = (None, start);
        // Such a way visits no node twice, unless the links are damaged and lead
        // in a circle. Then it returns to the node remembered here as soon as
        // that is on the circle, and the steps until the next one are enough.
        let mut remembered = start;
        let mut steps = 0u64;
        loop {
            let bytes = self
                .node(node_key(level, node))?
                .ok_or_else(|| corrupted("a node is missing"))?;
            let record = self.shape.read(&bytes).map_err(corrupted)?;
            if record.kept_degree() < self.shape.max_degree {
                return Ok(node);
            }
            let next = (record.links())
                .find(|link| link.kept && Some(link.node) != last)
                .ok_or_else(|| corrupted("a node has too many links"))?;
            (last, node) = (Some(node), next.node);
            if node == remembered {
                return Err(corrupted("the kept links are not a tree"));
            }
            steps += 1;
            if steps.is_power_of_two() {
                remembered = node;
            }
        }
    }

    /// Returns the record of a node for changing it.
    fn edit_node(&mut self, level: u8, node: u64) -> crate::Result<&mut Vec<u8>> {
        self.edit(node_key(level, node))?
            .ok_or_else(|| corrupted("a node is missing"))
    }

    /// Link two nodes. If one of them has no room, it gives up the link it needs
    /// least. That can be the new one, unless it is to be kept.
    fn link(&mut self, level: u8, a: &End, b: &End, kept: bool) -> crate::Result<()> {
        // Only links that are damaged lead here.
        if a.node == b.node {
            return Err(corrupted("a node is linked with itself"));
        }
        if self
            .links_between(level, &[a.node, b.node])?
            .contains(&true)
        {
            return Err(corrupted("a link does not lead both ways"));
        }
        for (node, new) in [(a, b), (b, a)] {
            if self.degree(level, node.node)?.0 < self.shape.max_degree {
                continue;
            }
            let Some(evicted) = self.find_eviction(level, node, new, !kept)? else {
                return Ok(());
            };
            let shape = self.shape;
            shape.remove_link(self.edit_node(level, node.node)?, evicted);
            if let Some(evicted) = self.edit(node_key(level, evicted))? {
                shape.remove_link(evicted, node.node);
            }
        }
        for (from, to) in [(a, b), (b, a)] {
            let code = encode(&from.rotated, &to.rotated);
            Shape::add_link(
                self.edit_node(level, from.node)?,
                to.node,
                to.id,
                kept,
                &code,
            );
        }
        Ok(())
    }

    /// Like [`Self::link`], for nodes that may have a link that is not kept.
    fn link_or_keep(&mut self, level: u8, a: u64, b: u64) -> crate::Result<()> {
        if a == b {
            return Err(corrupted("the kept links are not a tree"));
        }
        let shape = self.shape;
        if shape.keep_link(self.edit_node(level, a)?, b) {
            if !shape.keep_link(self.edit_node(level, b)?, a) {
                return Err(corrupted("a link does not lead both ways"));
            }
            return Ok(());
        }
        let (a, b) = (self.end(level, a)?, self.end(level, b)?);
        self.link(level, &a, &b, true)
    }

    /// Returns which link `node` should give up for the new one, or `None` to
    /// give up the new one.
    ///
    /// A link is needed least if another, shorter one leads almost to the same
    /// place. The lengths and angles are estimated from the record, so that no
    /// other vectors have to be read.
    fn find_eviction(
        &self,
        level: u8,
        node: &End,
        new: &End,
        may_reject: bool,
    ) -> crate::Result<Option<u64>> {
        let bytes = self
            .node(node_key(level, node.node))?
            .ok_or_else(|| corrupted("a node is missing"))?;
        let record = self.shape.read(&bytes).map_err(corrupted)?;
        let code: Code = encode(&node.rotated, &new.rotated);
        // (squared length, signs, node, whether it must stay)
        let mut links: Vec<(f32, &[u8], u64, bool)> = record
            .links()
            .map(|link| {
                let length = link.length_sq(&node.rotated);
                (length, link.signs, link.node, link.kept)
            })
            .collect();
        let new_length = euclidean_distance_sq(&node.rotated, &new.rotated);
        links.push((new_length, &code.signs, new.node, !may_reject));
        links.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));

        let mut order: Vec<(f32, u64)> = Vec::with_capacity(links.len());
        for (i, (length, signs, target, stays)) in links.iter().enumerate() {
            if *stays {
                continue;
            }
            let mut redundancy = 0.0f32;
            for (shorter, other_signs, ..) in &links[..i] {
                let product = sqrt_f32(length * shorter) * estimate_cosine(signs, other_signs);
                let between = length + shorter - 2.0 * product;
                redundancy = redundancy.max(if between > 0.0 {
                    length / between
                } else {
                    f32::INFINITY
                });
            }
            order.push((redundancy, *target));
        }
        // Stable: the longest first among equals
        order.reverse();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));

        for &(_, target) in order.iter().take(EVICTION_ATTEMPTS) {
            if target == new.node {
                return Ok(None);
            }
            // Nothing is lost with a link to a node that was deleted.
            if (self.degree_if_exists(level, target)?).is_none_or(|x| x.0 > MIN_DEGREE) {
                return Ok(Some(target));
            }
        }
        if may_reject {
            return Ok(None);
        }
        // Not its only one, because each node has one that is kept.
        match order.first() {
            Some((_, target)) => Ok(Some(*target)),
            None => Err(corrupted("a node has too many links")),
        }
    }

    fn insert(
        &mut self,
        config: &mut GraphIndexConfig,
        id: u64,
        vector: Vec<f32>,
    ) -> crate::Result<u64> {
        let node = config.next_node;
        if node >= MAX_NODES {
            return Err(StorageError::invalid_index_config(
                "graph index: all node numbers have been used",
            ));
        }
        config.next_node += 1;
        // A removed one near the new one
        let mut leftover = None;
        let level = choose_level(config, node, &vector);
        for level_ in 0..=level {
            let record = self.shape.new_record(id, level, &vector);
            self.operation.insert(node_key(level_, node), Some(record));
        }

        if config.num_vectors > 0 {
            let new = End {
                node,
                id,
                rotated: self.rotation.apply(&vector),
            };
            // Links lead to near vectors for every metric.
            let target = Target::new(vector, &new.rotated, false);
            let first = level.min(config.top_level);
            let mut starts = descend(self, self.shape, config, &target, first)?;
            for level in (0..=first).rev() {
                let ef = config.ef_construction as usize;
                let mut candidates = Candidates::new(ef);
                walk(
                    self,
                    self.shape,
                    &target,
                    level,
                    &starts,
                    ef,
                    &mut candidates,
                )?;
                let candidates = candidates.nearest.into_sorted_vec();
                let selected = select(&candidates, usize::from(config.links));
                let nearest = *selected
                    .first()
                    .ok_or_else(|| corrupted("the node where searches begin is missing"))?;
                // One link is kept, so that the new node can always be reached.
                let mut keeper = None;
                for other in &selected {
                    if self.can_keep_more(level, *other)? {
                        keeper = Some(*other);
                        break;
                    }
                }
                let keeper = match keeper {
                    Some(keeper) => keeper,
                    None => self.find_room(level, nearest)?,
                };
                self.link(level, &new, &self.end(level, keeper)?, true)?;
                for other in selected {
                    if other != keeper && self.degree(level, node)?.0 < self.shape.max_degree {
                        self.link(level, &new, &self.end(level, other)?, false)?;
                    }
                }
                starts = candidates.iter().take(STARTS).map(|x| x.node).collect();
                leftover = candidates.iter().find(|x| x.is_removed).map(|x| x.node);
            }
        }
        if config.num_vectors == 0 || level > config.top_level {
            config.entry = node;
            config.top_level = level;
        }
        config.num_vectors += 1;
        if let Some(leftover) = leftover {
            self.delete_removed(config, vec![leftover])?;
        }
        Ok(node)
    }

    /// Remove the node of a vector.
    fn remove(&mut self, config: &mut GraphIndexConfig, node: u64) -> crate::Result<()> {
        let mut highest = 0;
        let mut level = 0;
        while level <= highest {
            let record = self.edit_node(level, node)?;
            Shape::mark_removed(record);
            highest = record[8];
            level += 1;
        }
        config.num_vectors = config.num_vectors.saturating_sub(1);
        self.delete_removed(config, vec![node])
    }

    /// Delete nodes that are marked as removed, as far as there is space for the
    /// changes around them, and then the ones that this makes superfluous.
    fn delete_removed(
        &mut self,
        config: &mut GraphIndexConfig,
        mut nodes: Vec<u64>,
    ) -> crate::Result<()> {
        // Each of them leads to more. The others wait for a later operation.
        let mut deletions_left = 2;
        let mut new_entry = None;
        while let Some(node) = nodes.pop() {
            // The level, and the number of links
            let mut levels = Vec::new();
            for level in 0..=MAX_LEVEL {
                let Some((degree, _)) = self.degree_if_exists(level, node)? else {
                    break;
                };
                levels.push((level, degree));
            }
            let changes = levels.iter().map(|(_, degree)| 1 + degree).sum();
            let all = deletions_left > 0 && self.has_space_for(changes)?;
            deletions_left -= usize::from(all);
            // From above, because a search goes on at the same nodes one level below
            for (level, _) in levels.into_iter().rev() {
                let around = if all {
                    self.delete(level, node)?
                } else if let Some(around) = self.delete_or_keep(level, node)? {
                    around
                } else {
                    break;
                };
                if config.entry == node && config.top_level == level {
                    new_entry = around.first().copied();
                }
                for other in around {
                    let bytes = self
                        .node(node_key(level, other))?
                        .ok_or_else(|| corrupted("a node is missing"))?;
                    if self.shape.read(&bytes).map_err(corrupted)?.is_removed() {
                        nodes.push(other);
                    }
                }
            }
        }

        if config.num_vectors == 0 {
            config.entry = 0;
            config.top_level = 0;
        } else if self
            .node(node_key(config.top_level, config.entry))?
            .is_none()
        {
            if let Some(new) = new_entry
                && self.node(node_key(config.top_level, new))?.is_none()
            {
                new_entry = None;
            }
            while new_entry.is_none() {
                new_entry = self.any_node(config.top_level)?;
                if new_entry.is_none() {
                    config.top_level = config
                        .top_level
                        .checked_sub(1)
                        .ok_or_else(|| corrupted("nodes are missing"))?;
                }
            }
            config.entry = new_entry.unwrap_or(0);
        }
        Ok(())
    }

    /// Returns the nodes that this one has links to, first those of the links that
    /// are kept, and how many these are.
    fn around(&self, level: u8, node: u64) -> crate::Result<(Vec<u64>, usize)> {
        let bytes = self
            .node(node_key(level, node))?
            .ok_or_else(|| corrupted("a node is missing"))?;
        let record = self.shape.read(&bytes).map_err(corrupted)?;
        let mut around: Vec<(u64, bool)> = (record.links())
            .map(|link| (link.node, link.kept))
            .collect();
        around.sort_by_key(|(_, kept)| !kept);
        let mut others = BTreeSet::from([node]);
        if !around.iter().all(|(other, _)| others.insert(*other)) {
            return Err(corrupted("a node has a link twice, or to itself"));
        }
        let kept = around.iter().filter(|(_, kept)| *kept).count();
        Ok((around.into_iter().map(|(node, _)| node).collect(), kept))
    }

    /// Delete a node from a level, and link the ones around it with each other
    /// instead. Returns these.
    fn delete(&mut self, level: u8, node: u64) -> crate::Result<Vec<u64>> {
        let (mut around, kept) = self.around(level, node)?;
        self.operation.insert(node_key(level, node), None);
        let shape = self.shape;
        let mut missing = Vec::new();
        for (position, other) in around.iter().enumerate() {
            match self.edit(node_key(level, *other))? {
                Some(record) => shape.remove_link(record, node),
                None if position < kept => return Err(corrupted("a node is missing")),
                None => missing.push(*other),
            }
        }
        around.retain(|other| !missing.contains(other));
        self.reconnect(level, &around, kept)?;
        Ok(around)
    }

    /// The same with as few changes as possible, which make no record longer. Links
    /// to this node that are not kept stay in the other records.
    ///
    /// Returns `None` if the node has to stay, because it connects many others.
    /// On the highest level, there are fewer such nodes than vectors: each has three
    /// links of the tree or more, and only a vector can have a single one.
    fn delete_or_keep(&mut self, level: u8, node: u64) -> crate::Result<Option<Vec<u64>>> {
        let (mut around, kept) = self.around(level, node)?;
        if kept > MAX_SPLICED {
            return Ok(None);
        }
        around.truncate(kept);
        self.operation.insert(node_key(level, node), None);
        for other in &around {
            let bytes = self
                .node(node_key(level, *other))?
                .ok_or_else(|| corrupted("a node is missing"))?;
            // Their records are written anyway.
            let record = self.shape.read(&bytes).map_err(corrupted)?;
            let mut gone = vec![node];
            for link in record.links().filter(|link| !link.kept) {
                if self.node(node_key(level, link.node))?.is_none() {
                    gone.push(link.node);
                }
            }
            drop(bytes);
            let shape = self.shape;
            let record = self.edit_node(level, *other)?;
            for gone in gone {
                shape.remove_link(record, gone);
            }
        }
        if let [a, b] = around[..] {
            self.link_or_keep(level, a, b)?;
        }
        Ok(Some(around))
    }

    /// Link the former neighbours of a removed node.
    ///
    /// Without its links that were kept, which led to the first `kept` nodes, the
    /// tree of these links is in as many parts. They are connected again first,
    /// so every node can still be reached.
    ///
    /// Then all neighbours get the shortest links with which each can be reached
    /// from the others, as far as they have room. All their records change
    /// anyway. More links would make the records grow when vectors come and go.
    fn reconnect(&mut self, level: u8, nodes: &[u64], kept: usize) -> crate::Result<()> {
        let mut ends = Vec::with_capacity(nodes.len());
        for node in nodes {
            ends.push(self.end(level, *node)?);
        }
        // (distance, i, j)
        let mut pairs = Vec::with_capacity(ends.len() * ends.len().saturating_sub(1) / 2);
        for (j, b) in ends.iter().enumerate() {
            for (i, a) in ends[..j].iter().enumerate() {
                pairs.push((euclidean_distance_sq(&a.rotated, &b.rotated), i, j));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));

        let linked = self.links_between(level, nodes)?;
        let mut parts = Groups::new(kept);
        for &(_, i, j) in &pairs {
            if j < kept && linked[i * nodes.len() + j] && parts.join(i, j) {
                self.link_or_keep(level, nodes[i], nodes[j])?;
            }
        }
        for &(_, i, j) in &pairs {
            if j < kept
                && !parts.are_joined(i, j)
                && self.can_keep_more(level, nodes[i])?
                && self.can_keep_more(level, nodes[j])?
            {
                parts.join(i, j);
                self.link(level, &ends[i], &ends[j], true)?;
            }
        }
        for i in 1..kept {
            if !parts.are_joined(0, i) {
                let a = self.find_room(level, nodes[0])?;
                let b = self.find_room(level, nodes[i])?;
                self.link_or_keep(level, a, b)?;
                parts.join(0, i);
            }
        }

        let linked = self.links_between(level, nodes)?;
        let mut groups = Groups::new(nodes.len());
        for &(_, i, j) in &pairs {
            if linked[i * nodes.len() + j] {
                groups.join(i, j);
            }
        }
        for &(_, i, j) in &pairs {
            if !groups.are_joined(i, j)
                && self.degree(level, nodes[i])?.0 < self.shape.max_degree
                && self.degree(level, nodes[j])?.0 < self.shape.max_degree
            {
                groups.join(i, j);
                self.link(level, &ends[i], &ends[j], false)?;
            }
        }
        Ok(())
    }

    /// Returns for each pair of positions in `nodes` whether there is a link.
    fn links_between(&self, level: u8, nodes: &[u64]) -> crate::Result<Vec<bool>> {
        let mut linked = vec![false; nodes.len() * nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            let bytes = self
                .node(node_key(level, *node))?
                .ok_or_else(|| corrupted("a node is missing"))?;
            for link in self.shape.read(&bytes).map_err(corrupted)?.links() {
                if let Some(j) = nodes.iter().position(|x| *x == link.node) {
                    linked[i * nodes.len() + j] = true;
                }
            }
        }
        Ok(linked)
    }
}

/// One end of a link.
struct End {
    node: u64,
    id: u64,
    rotated: Vec<f32>,
}

/// Which of a few things are connected.
struct Groups(Vec<usize>);

impl Groups {
    fn new(count: usize) -> Self {
        Self((0..count).collect())
    }

    fn are_joined(&self, i: usize, j: usize) -> bool {
        self.0[i] == self.0[j]
    }

    /// Returns false if they were joined already.
    fn join(&mut self, i: usize, j: usize) -> bool {
        let (from, to) = (self.0[i], self.0[j]);
        for group in self.0.iter_mut().filter(|x| **x == from) {
            *group = to;
        }
        from != to
    }
}

/// How many vectors the mean weight is taken of, more or less. With fewer it
/// varies more, with more it takes longer to follow the data.
const MEAN_OF: u64 = 1024;
/// A single vector counts at most this many times the mean, so that it does not
/// keep the next ones from the upper levels.
const MAX_WEIGHT: f64 = 300.0;

/// Choose the highest level of a new node.
#[allow(clippy::cast_precision_loss)] // A small number
pub(super) fn choose_level(config: &mut GraphIndexConfig, node: u64, vector: &[f32]) -> u8 {
    let mut random = Random(config.seed ^ node.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let mut probability = 1.0 / 16.0;
    if config.metric == DistanceMetric::DotProduct {
        // The longer a vector, the more queries have it among their results.
        // The sixth power of the length was best in measurements.
        let length_sq: f64 = vector.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
        let weight = length_sq * length_sq * length_sq;
        probability = 0.0;
        if weight > 0.0 {
            let mean = &mut config.mean_weight;
            if *mean == 0.0 {
                *mean = weight;
            }
            let count = (node + 1).min(MEAN_OF) as f64;
            *mean += (weight.min(MAX_WEIGHT * *mean) - *mean) / count;
            probability = weight / *mean / 8.0;
        }
    }
    let mut level = 0;
    while level < MAX_LEVEL && random.unit() < probability {
        level += 1;
        probability = 1.0 / 16.0;
    }
    level
}

/// Orders by distance, and the newest first among equal ones, because older ones
/// have no room.
struct Candidate {
    distance: f32,
    node: u64,
    is_removed: bool,
    vector: Vec<f32>,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.distance.total_cmp(&other.distance)).then(other.node.cmp(&self.node))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Candidate {}

/// Keeps the nearest nodes of a walk, with their vectors.
struct Candidates {
    limit: usize,
    nearest: BinaryHeap<Candidate>,
}

impl Candidates {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            nearest: BinaryHeap::new(),
        }
    }
}

impl Visitor for Candidates {
    fn visit(&mut self, node: u64, record: Record<'_>, distance: f32) -> crate::Result<()> {
        if self.nearest.len() >= self.limit {
            let is_nearer = |x: &Candidate| {
                (distance.total_cmp(&x.distance))
                    .then(x.node.cmp(&node))
                    .is_lt()
            };
            if !self.nearest.peek().is_some_and(is_nearer) {
                return Ok(());
            }
            self.nearest.pop();
        }
        self.nearest.push(Candidate {
            distance,
            node,
            is_removed: record.is_removed(),
            vector: record.vector(),
        });
        Ok(())
    }
}

/// Choose which nodes to link a new one with: near ones, but not those that are
/// nearer to another chosen one, because the way leads over that one. Removed nodes
/// are only chosen if there are no others.
fn select(candidates: &[Candidate], links: usize) -> Vec<u64> {
    let mut chosen: Vec<&Candidate> = Vec::with_capacity(links);
    let mut others = Vec::new();
    for candidate in candidates.iter().filter(|x| !x.is_removed) {
        if chosen.len() == links {
            break;
        }
        let is_direct = chosen
            .iter()
            .all(|x| euclidean_distance_sq(&x.vector, &candidate.vector) > candidate.distance);
        if is_direct {
            chosen.push(candidate);
        } else {
            others.push(candidate);
        }
    }
    let missing = (links / 2).saturating_sub(chosen.len());
    chosen.extend(others.into_iter().take(missing));
    if chosen.is_empty() {
        chosen.extend(candidates.first());
    }
    chosen.iter().map(|x| x.node).collect()
}

/// A graph vector index opened for writing.
///
/// Obtained via [`crate::WriteTransaction::open_graph_index`]. Every operation
/// leaves a complete index in the transaction, also if it fails because of its
/// arguments or of damaged data. If it fails because it cannot write, such as for
/// lack of space, the transaction can no longer be committed: see
/// [`CommitError::TransactionPoisoned`](crate::CommitError::TransactionPoisoned).
///
/// Once the index has been deleted, everything fails with
/// [`StorageError::TableDoesNotExist`].
pub struct GraphIndex<'txn, T: StorageWrite> {
    txn: &'txn T,
    name: String,
    config: GraphIndexConfig,
    batch_memory: usize,
    #[cfg(feature = "metrics")]
    db_metrics: Arc<DbMetrics>,
}

impl<'txn, T: StorageWrite> GraphIndex<'txn, T> {
    pub(crate) fn open(
        txn: &'txn T,
        definition: &GraphIndexDefinition,
        #[cfg(feature = "metrics")] db_metrics: Arc<DbMetrics>,
    ) -> crate::Result<Self> {
        let name = String::from(definition.name());
        let requested = definition.to_config();
        requested.validate()?;
        let table_name = settings_name(&name);
        let mut settings = txn.open_storage_table(bytes_table::<&str>(&table_name))?;
        let stored = settings.st_get(&CONFIG_KEY)?;
        let config = if stored.is_some() {
            let config = decode_settings(&name, stored)?;
            check_definition(definition, &config)?;
            config
        } else {
            // Readers expect all tables to exist.
            let guard = PanicGuard::new(txn);
            let nodes = txn.open_storage_table(bytes_table::<u64>(&nodes_name(&name)))?;
            let ids = txn.open_storage_table(ids_table(&ids_name(&name)))?;
            txn.open_storage_table(bytes_table::<u64>(&metadata_name(&name)))?;
            if nodes.st_range(None, None, true, true)?.next().is_some()
                || ids.st_range(None, None, true, true)?.next().is_some()
            {
                guard.disarm();
                return Err(StorageError::Corrupted(format!(
                    "graph index '{name}': there are vectors, but the settings are missing"
                )));
            }
            settings.st_insert(&CONFIG_KEY, &requested.encode().as_slice())?;
            guard.disarm();
            requested
        };
        drop(settings);
        Ok(Self {
            txn,
            name,
            config,
            batch_memory: DEFAULT_BATCH_MEMORY,
            #[cfg(feature = "metrics")]
            db_metrics,
        })
    }

    /// Returns the settings, and the current number of vectors.
    pub fn config(&self) -> &GraphIndexConfig {
        &self.config
    }

    /// Set how many bytes of changed records batch operations hold in memory.
    ///
    /// With more, fewer records are written several times. The default is 4 MiB,
    /// and 64 KiB without the feature `std`.
    pub fn set_batch_memory(&mut self, bytes: usize) {
        self.batch_memory = bytes;
    }

    /// Fails with [`StorageError::TableDoesNotExist`] if the index was deleted.
    /// Everything has to call this first, because opening a table creates it.
    fn read_config(&self) -> crate::Result<GraphIndexConfig> {
        let table_name = settings_name(&self.name);
        if !self.txn.storage_table_exists(&table_name)? {
            return Err(StorageError::TableDoesNotExist(self.name.clone()));
        }
        let table = self
            .txn
            .open_storage_table(bytes_table::<&str>(&table_name))?;
        decode_settings(&self.name, table.st_get(&CONFIG_KEY)?)
    }

    pub(super) fn source(&self) -> crate::Result<impl Source + use<'txn, T>> {
        Ok(WriteSource(Tables {
            nodes: self
                .txn
                .open_storage_table(bytes_table(&nodes_name(&self.name)))?,
            ids: self
                .txn
                .open_storage_table(ids_table(&ids_name(&self.name)))?,
            metadata: self
                .txn
                .open_storage_table(bytes_table(&metadata_name(&self.name)))?,
        }))
    }

    /// Run operations that change several tables. The transaction can only be
    /// committed if all their changes are stored.
    ///
    /// The result of `run` is an error if an operation was not possible, which
    /// leaves the ones before it. Everything else that fails goes the way of `?`.
    #[allow(clippy::type_complexity)]
    fn change<R>(
        &mut self,
        purpose: Purpose,
        run: impl FnOnce(
            &mut Editor<'txn, T, T::Table<'txn, u64, &'static [u8]>>,
            &mut T::Table<'txn, u64, u64>,
            &mut GraphIndexConfig,
        ) -> crate::Result<crate::Result<R>>,
    ) -> crate::Result<R> {
        // Another handle may have changed the index.
        let before = self.read_config()?;
        let shape = Shape::new(&before);
        let mut editor = Editor {
            txn: self.txn,
            purpose,
            table: self
                .txn
                .open_storage_table(bytes_table(&nodes_name(&self.name)))?,
            shape,
            rotation: Rotation::new(shape.bits, before.seed),
            operation: BTreeMap::new(),
            batch: BTreeMap::new(),
            batch_bytes: 0,
        };
        // New nodes would replace these.
        let (first, last) = (node_key(0, before.next_node), node_key(0, MAX_NODES - 1));
        if first <= last {
            let mut later = editor
                .table
                .st_range(Some(&first), Some(&last), true, true)?;
            if later.next().is_some() {
                return Err(corrupted("a node has a number that was not used yet"));
            }
        }
        let mut ids = self
            .txn
            .open_storage_table(ids_table(&ids_name(&self.name)))?;
        let table_name = settings_name(&self.name);
        let mut settings = self
            .txn
            .open_storage_table(bytes_table::<&str>(&table_name))?;
        let mut config = before.clone();

        let guard = PanicGuard::new(self.txn);
        let result = run(&mut editor, &mut ids, &mut config)?;
        editor.flush()?;
        if config != before {
            purpose.store(&mut settings, &CONFIG_KEY, &config.encode().as_slice())?;
        }
        guard.disarm();
        self.config = config;
        result
    }

    /// Insert a vector, or replace the one with this id. Its metadata remains.
    ///
    /// Fails without a change if the vector has a wrong dimension or a value that
    /// is not finite, or is zero for the cosine distance.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> crate::Result<()> {
        self.insert_batch(core::iter::once((id, vector)))?;
        Ok(())
    }

    /// Insert or replace vectors. Returns how many ids are new.
    ///
    /// Writes less than single inserts, because each record that several of them
    /// change is written once. If a vector is not valid, this fails, and the ones
    /// before it are inserted.
    ///
    /// Vectors are written while the iterator is read, to limit the memory. So if
    /// the iterator panics, the transaction can no longer be committed.
    pub fn insert_batch<I, V>(&mut self, vectors: I) -> crate::Result<u64>
    where
        I: IntoIterator<Item = (u64, V)>,
        V: AsRef<[f32]>,
    {
        let name = self.name.clone();
        let memory = self.batch_memory;
        self.change(Purpose::Insert, |nodes, ids, config| {
            let mut new = 0;
            for (id, vector) in vectors {
                let vector = match prepare_vector(&name, config, vector.as_ref()) {
                    Ok(vector) => vector,
                    Err(error) => return Ok(Err(error)),
                };
                let old = ids.st_get(&id)?.map(|x| x.value());
                let mut next = config.clone();
                let node = match replace(nodes, &mut next, id, old, vector) {
                    Ok(Some(node)) => node,
                    Ok(None) => continue,
                    Err(error) => {
                        nodes.operation.clear();
                        return Ok(Err(error));
                    }
                };
                ids.st_insert(&id, &node)?;
                *config = next;
                nodes.finish_operation(memory)?;
                new += u64::from(old.is_none());
            }
            Ok(Ok(new))
        })
    }

    /// Remove a vector and its metadata. Returns whether it was there.
    pub fn remove(&mut self, id: u64) -> crate::Result<bool> {
        Ok(self.remove_batch(core::iter::once(id))? == 1)
    }

    /// Remove vectors and their metadata. Returns how many were there.
    ///
    /// Writes less than removing them one at a time. If the iterator panics, the
    /// transaction can no longer be committed.
    pub fn remove_batch(&mut self, ids: impl IntoIterator<Item = u64>) -> crate::Result<u64> {
        let memory = self.batch_memory;
        self.read_config()?;
        let mut metadata = self
            .txn
            .open_storage_table(bytes_table::<u64>(&metadata_name(&self.name)))?;
        self.change(Purpose::Remove, |nodes, nodes_by_id, config| {
            let mut removed = 0;
            for id in ids {
                let Some(node) = nodes_by_id.st_get(&id)?.map(|x| x.value()) else {
                    continue;
                };
                let mut next = config.clone();
                if let Err(error) = nodes.remove(&mut next, node) {
                    nodes.operation.clear();
                    return Ok(Err(error));
                }
                nodes_by_id.st_remove(&id)?;
                metadata.st_remove(&id)?;
                *config = next;
                nodes.finish_operation(memory)?;
                removed += 1;
            }
            Ok(Ok(removed))
        })
    }

    /// Remove all vectors and metadata, but keep the settings.
    ///
    /// Also works if vectors or links are damaged. If the settings are, use
    /// [`crate::WriteTransaction::delete_graph_index`].
    pub fn clear(&mut self) -> crate::Result<()> {
        let mut config = self.read_config()?;
        let guard = PanicGuard::new(self.txn);
        self.txn
            .open_storage_table(bytes_table::<u64>(&nodes_name(&self.name)))?
            .st_drain_all()?;
        self.txn
            .open_storage_table(ids_table(&ids_name(&self.name)))?
            .st_drain_all()?;
        self.txn
            .open_storage_table(bytes_table::<u64>(&metadata_name(&self.name)))?
            .st_drain_all()?;
        config.num_vectors = 0;
        config.next_node = 0;
        config.entry = 0;
        config.top_level = 0;
        config.mean_weight = 0.0;
        let table_name = settings_name(&self.name);
        self.txn
            .open_storage_table(bytes_table::<&str>(&table_name))?
            .st_insert_for_removal(&CONFIG_KEY, &config.encode().as_slice())?;
        guard.disarm();
        self.config = config;
        Ok(())
    }

    /// Insert or replace the metadata of a vector, which has to exist.
    ///
    /// Fails if a key, or a string or bytes value, is longer than 65535 bytes.
    pub fn insert_metadata(&mut self, id: u64, metadata: &MetadataMap) -> crate::Result<()> {
        metadata
            .check_encodable()
            .map_err(StorageError::invalid_index_config)?;
        self.read_config()?;
        let ids = self
            .txn
            .open_storage_table(ids_table(&ids_name(&self.name)))?;
        // Otherwise a vector inserted later would get it.
        if ids.st_get(&id)?.is_none() {
            return Err(StorageError::invalid_index_config(format!(
                "graph index '{}': metadata for the vector {id}, which does not exist",
                self.name
            )));
        }
        self.txn
            .open_storage_table(bytes_table::<u64>(&metadata_name(&self.name)))?
            .st_insert(&id, &metadata.encode().as_slice())?;
        Ok(())
    }

    /// Remove the metadata of a vector.
    pub fn remove_metadata(&mut self, id: u64) -> crate::Result<()> {
        self.read_config()?;
        self.txn
            .open_storage_table(bytes_table::<u64>(&metadata_name(&self.name)))?
            .st_remove(&id)?;
        Ok(())
    }

    /// Returns the vector with this id. For the cosine distance, it is normalized.
    pub fn get(&self, id: u64) -> crate::Result<Option<Vec<f32>>> {
        // Not `self.config`, because another index can have the name now.
        let config = self.read_config()?;
        get(&self.source()?, Shape::new(&config), id)
    }

    /// Search with the changes of this transaction. See [`ReadOnlyGraphIndex::search`].
    pub fn search(
        &self,
        query: &[f32],
        params: &GraphSearchParams,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        self.search_filtered(query, params, None, None)
    }

    /// See [`ReadOnlyGraphIndex::search_ids`].
    pub fn search_ids(
        &self,
        query: &[f32],
        params: &GraphSearchParams,
        allowed: &[u64],
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        self.search_filtered(query, params, Some(sorted_ids(allowed)), None)
    }

    /// See [`ReadOnlyGraphIndex::search_where`].
    pub fn search_where(
        &self,
        query: &[f32],
        params: &GraphSearchParams,
        predicate: impl Fn(u64) -> bool,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        self.search_filtered(query, params, None, Some(&predicate))
    }

    fn search_filtered(
        &self,
        query: &[f32],
        params: &GraphSearchParams,
        allowed: Option<Vec<u64>>,
        predicate: Option<&dyn Fn(u64) -> bool>,
    ) -> crate::Result<Vec<Neighbor<u64>>> {
        let config = self.read_config()?;
        #[cfg(feature = "metrics")]
        self.db_metrics
            .vector_searches
            .fetch_add(1, portable_atomic::Ordering::Relaxed);
        let filter = Filter {
            metadata: params.filter.as_ref(),
            predicate,
            allowed,
        };
        search(&self.source()?, &self.name, &config, query, params, &filter)
    }

    /// See [`ReadOnlyGraphIndex::verify`].
    pub fn verify(&self) -> crate::Result<()> {
        let config = self.read_config()?;
        verify(&self.source()?, &config)
    }
}

/// Returns the node of the new vector, or `None` if it is the same as before.
fn replace<T: StorageWrite, N: WriteTable<u64, &'static [u8]>>(
    nodes: &mut Editor<'_, T, N>,
    config: &mut GraphIndexConfig,
    id: u64,
    old: Option<u64>,
    vector: Vec<f32>,
) -> crate::Result<Option<u64>> {
    if let Some(old) = old {
        let bytes = nodes
            .node(node_key(0, old))?
            .ok_or_else(|| corrupted("the node of a vector is missing"))?;
        if nodes.shape.read(&bytes).map_err(corrupted)?.vector() == vector {
            return Ok(None);
        }
        drop(bytes);
        nodes.remove(config, old)?;
    }
    nodes.insert(config, id, vector).map(Some)
}
