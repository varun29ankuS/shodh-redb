use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::config::{
    GraphIndexConfig, GraphIndexDefinition, GraphSearchParams, MAX_LEVEL, MAX_NODES,
};
use super::node::{Record, Shape, node_key, node_of_key};
use super::quantize::{Code, Random, Rotation, encode, estimate_cosine};
use super::search::{
    Filter, Nodes, STARTS, Source, Target, Visitor, corrupted, descend, prepare_vector, search,
    walk,
};
use crate::TableDefinition;
#[cfg(feature = "metrics")]
use crate::compat::Arc;
use crate::error::StorageError;
use crate::ivfpq::MetadataMap;
#[cfg(feature = "metrics")]
use crate::observer::DbMetrics;
use crate::storage_traits::{ReadTable, StorageRead, StorageWrite, WriteTable};
use crate::vector_ops::{DistanceMetric, Neighbor, euclidean_distance_sq, sqrt_f32};

const CONFIG_KEY: &str = "config";

/// Memory for changed records during a batch.
#[cfg(feature = "std")]
const DEFAULT_BATCH_MEMORY: usize = 4 * 1024 * 1024;
#[cfg(not(feature = "std"))]
const DEFAULT_BATCH_MEMORY: usize = 64 * 1024;

/// An eviction leaves the other vector with at least this many links.
const MIN_DEGREE: usize = 2;
/// How many vectors to look at for an eviction.
const EVICTION_ATTEMPTS: usize = 4;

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

    fn read_config<R: StorageRead>(txn: &R, name: &str) -> crate::Result<GraphIndexConfig> {
        let table_name = settings_name(name);
        let table = txn.open_storage_table(bytes_table::<&str>(&table_name))?;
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
    /// `txn` decides which version of the index is searched.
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

    /// Check that the whole index is consistent: every vector has a node with
    /// valid links, every link leads both ways, and searches can begin.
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

fn verify(source: &impl Source, config: &GraphIndexConfig) -> crate::Result<()> {
    let shape = Shape::new(config);
    let rotation = Rotation::new(shape.bits, config.seed);
    let mut count = 0u64;
    source.each_id(&mut |id, node| {
        count += 1;
        let mut highest = 0;
        let mut level = 0;
        while level <= highest {
            let bytes = source
                .node(node_key(level, node))?
                .ok_or_else(|| corrupted("a node is missing"))?;
            let record = shape.read(&bytes).map_err(corrupted)?;
            highest = record.level();
            if record.id() != id || highest > config.top_level || node >= config.next_node {
                return Err(corrupted("a node does not fit its vector"));
            }
            let vector = record.vector();
            if vector.iter().any(|x| !x.is_finite()) {
                return Err(corrupted("a vector is not finite"));
            }
            let rotated = rotation.apply(&vector);
            let mut linked = Vec::new();
            for link in record.links() {
                let bytes = source
                    .node(node_key(level, link.node))?
                    .ok_or_else(|| corrupted("a link leads to a missing node"))?;
                let other = shape.read(&bytes).map_err(corrupted)?;
                if link.node == node || !other.has_link(node) {
                    return Err(corrupted("a link does not lead both ways"));
                }
                let code = encode(&rotated, &rotation.apply(&other.vector()));
                if code.signs != link.signs {
                    return Err(corrupted("the code of a link is wrong"));
                }
                linked.push(link.node);
            }
            linked.sort_unstable();
            linked.dedup();
            if linked.len() != record.degree() {
                return Err(corrupted("a node has a link twice"));
            }
            level += 1;
        }
        Ok(())
    })?;
    if count != config.num_vectors {
        return Err(corrupted("the number of vectors is wrong"));
    }
    if count > 0
        && source
            .node(node_key(config.top_level, config.entry))?
            .is_none()
    {
        return Err(corrupted("the node where searches begin is missing"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// Changed records. `None` is a removed one.
type Changes = BTreeMap<u64, Option<Vec<u8>>>;

/// Changes the records of nodes.
///
/// An operation first makes all its changes in `operation`, so that nothing has
/// changed if it fails, for example because a record is damaged. `batch` has the
/// changes of earlier operations, so that a record they have in common is
/// written once.
struct Editor<N> {
    table: N,
    shape: Shape,
    rotation: Rotation,
    operation: Changes,
    batch: Changes,
    batch_bytes: usize,
}

impl<N: WriteTable<u64, &'static [u8]>> Nodes for Editor<N> {
    fn node(&self, key: u64) -> crate::Result<Option<Cow<'_, [u8]>>> {
        if let Some(changed) = self.operation.get(&key).or_else(|| self.batch.get(&key)) {
            return Ok(changed.as_deref().map(Cow::Borrowed));
        }
        let record = self.table.st_get(&key)?;
        Ok(record.map(|x| Cow::Owned(x.into_bytes())))
    }
}

impl<N: WriteTable<u64, &'static [u8]>> Editor<N> {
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
                Some(record) => self.table.st_insert(&key, &record.as_slice())?,
                None => self.table.st_remove(&key)?,
            };
        }
        Ok(())
    }

    /// Returns any node on this level.
    fn any_node(&self, level: u8) -> crate::Result<Option<u64>> {
        let (first, last) = (node_key(level, 0), node_key(level, MAX_NODES - 1));
        for changes in [&self.operation, &self.batch] {
            for (key, record) in changes.range(first..=last) {
                if record.is_some() && self.node(*key)?.is_some() {
                    return Ok(Some(node_of_key(*key)));
                }
            }
        }
        for entry in self.table.st_range(Some(&first), Some(&last), true, true)? {
            let key = entry?.0.value();
            if self.node(key)?.is_some() {
                return Ok(Some(node_of_key(key)));
            }
        }
        Ok(None)
    }

    fn rotated(&self, key: u64) -> crate::Result<Option<Vec<f32>>> {
        let Some(record) = self.node(key)? else {
            return Ok(None);
        };
        let vector = self.shape.read(&record).map_err(corrupted)?.vector();
        Ok(Some(self.rotation.apply(&vector)))
    }

    fn degree(&self, key: u64) -> crate::Result<Option<usize>> {
        let Some(record) = self.node(key)? else {
            return Ok(None);
        };
        Ok(Some(self.shape.read(&record).map_err(corrupted)?.degree()))
    }

    /// Link two nodes, given with their rotated vectors, that have room for it.
    fn link(&mut self, level: u8, a: (u64, &[f32]), b: (u64, &[f32])) -> crate::Result<()> {
        for (from, to) in [(a, b), (b, a)] {
            let code = encode(from.1, to.1);
            let record = self
                .edit(node_key(level, from.0))?
                .ok_or_else(|| corrupted("a node is missing"))?;
            Shape::add_link(record, to.0, &code);
        }
        Ok(())
    }

    /// Link the new node with `other`. If that has no room, it gives up the link
    /// it needs least, which can be the new one.
    fn link_new(&mut self, level: u8, new: (u64, &[f32]), other: u64) -> crate::Result<()> {
        let key = node_key(level, other);
        let Some(rotated) = self.rotated(key)? else {
            return Ok(());
        };
        if self.degree(key)?.unwrap_or(0) >= self.shape.max_degree {
            let is_linked = self.degree(node_key(level, new.0))?.unwrap_or(0) > 0;
            let Some(evicted) = self.find_eviction(level, other, &rotated, new, is_linked)? else {
                return Ok(());
            };
            let shape = self.shape;
            for (from, to) in [(other, evicted), (evicted, other)] {
                if let Some(record) = self.edit(node_key(level, from))? {
                    shape.remove_link(record, to);
                }
            }
        }
        self.link(level, new, (other, &rotated))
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
        node: u64,
        rotated: &[f32],
        new: (u64, &[f32]),
        may_reject: bool,
    ) -> crate::Result<Option<u64>> {
        let bytes = self
            .node(node_key(level, node))?
            .ok_or_else(|| corrupted("a node is missing"))?;
        let record = self.shape.read(&bytes).map_err(corrupted)?;
        let code: Code = encode(rotated, new.1);
        // (squared length, signs, node)
        let mut links: Vec<(f32, &[u8], u64)> = record
            .links()
            .map(|link| (link.length_sq(rotated), link.signs, link.node))
            .collect();
        let new_length = euclidean_distance_sq(rotated, new.1);
        links.push((new_length, &code.signs, new.0));
        links.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));

        let mut order: Vec<(f32, u64)> = Vec::with_capacity(links.len());
        for (i, (length, signs, target)) in links.iter().enumerate() {
            let mut redundancy = 0.0f32;
            for (shorter, other_signs, _) in &links[..i] {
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

        let mut attempts = 0;
        for &(_, target) in &order {
            if target == new.0 {
                if may_reject {
                    return Ok(None);
                }
                continue;
            }
            match self.degree(node_key(level, target))? {
                Some(degree) if degree <= MIN_DEGREE => {}
                _ => return Ok(Some(target)),
            }
            attempts += 1;
            if attempts == EVICTION_ATTEMPTS {
                break;
            }
        }
        if may_reject {
            return Ok(None);
        }
        Ok(order.iter().map(|x| x.1).find(|x| *x != new.0))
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
        let level = choose_level(config, node, &vector);
        for level_ in 0..=level {
            let record = self.shape.new_record(id, level, &vector);
            self.operation.insert(node_key(level_, node), Some(record));
        }

        if config.num_vectors > 0 {
            let rotated = self.rotation.apply(&vector);
            // Links lead to near vectors for every metric.
            let target = Target::new(vector, &rotated, false);
            let first = level.min(config.top_level);
            let mut starts = descend(self, self.shape, config, &target, first)?;
            for level in (0..=first).rev() {
                let mut candidates = Candidates(Vec::new());
                walk(
                    self,
                    self.shape,
                    &target,
                    level,
                    &starts,
                    config.ef_construction as usize,
                    &mut candidates,
                )?;
                let mut candidates = candidates.0;
                // The newest first among equal ones, because older ones have no room
                candidates
                    .sort_by(|a, b| a.distance.total_cmp(&b.distance).then(b.node.cmp(&a.node)));
                for other in select(&candidates, usize::from(config.links)) {
                    self.link_new(level, (node, &rotated), other)?;
                }
                starts = candidates.iter().take(STARTS).map(|x| x.node).collect();
            }
        }
        if config.num_vectors == 0 || level > config.top_level {
            config.entry = node;
            config.top_level = level;
        }
        config.num_vectors += 1;
        Ok(node)
    }

    /// Remove a node, and link the ones around it with each other instead.
    fn remove(&mut self, config: &mut GraphIndexConfig, node: u64) -> crate::Result<()> {
        let mut new_entry = None;
        let mut level = 0;
        let mut highest = 0;
        while level <= highest {
            let key = node_key(level, node);
            let bytes = self
                .node(key)?
                .ok_or_else(|| corrupted("a node is missing"))?;
            let record = self.shape.read(&bytes).map_err(corrupted)?;
            highest = record.level();
            let linked: Vec<u64> = record.links().map(|link| link.node).collect();
            self.operation.insert(key, None);

            let shape = self.shape;
            let mut around = Vec::with_capacity(linked.len());
            for other in linked {
                if other == node {
                    continue;
                }
                if let Some(record) = self.edit(node_key(level, other))? {
                    shape.remove_link(record, node);
                    around.push(other);
                }
            }
            new_entry = around.first().copied();
            self.reconnect(level, &around)?;
            level += 1;
        }
        config.num_vectors = config.num_vectors.saturating_sub(1);
        if config.num_vectors == 0 {
            config.entry = 0;
            config.top_level = 0;
        } else if config.entry == node {
            // The entry is on the top level, so `new_entry` is, too.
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

    /// Link the former neighbours of a removed node.
    ///
    /// They get the shortest links with which each can be reached from the
    /// others, so that the graph does not fall apart. All their records change
    /// anyway. More links would make the records grow when vectors come and go.
    fn reconnect(&mut self, level: u8, nodes: &[u64]) -> crate::Result<()> {
        let count = nodes.len();
        let mut vectors = Vec::with_capacity(count);
        let mut room = Vec::with_capacity(count);
        let mut linked = vec![false; count * count];
        for (i, node) in nodes.iter().enumerate() {
            let bytes = self
                .node(node_key(level, *node))?
                .ok_or_else(|| corrupted("a node is missing"))?;
            let record = self.shape.read(&bytes).map_err(corrupted)?;
            for link in record.links() {
                if let Some(j) = nodes.iter().position(|x| *x == link.node) {
                    linked[i * count + j] = true;
                    linked[j * count + i] = true;
                }
            }
            room.push(self.shape.max_degree - record.degree());
            vectors.push(record.vector());
        }
        // (distance, i, j)
        let mut pairs = Vec::with_capacity(count * count.saturating_sub(1) / 2);
        for i in 0..count {
            for j in i + 1..count {
                let distance = euclidean_distance_sq(&vectors[i], &vectors[j]);
                pairs.push((distance, i, j));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));

        let mut group: Vec<usize> = (0..count).collect();
        let merge = |group: &mut Vec<usize>, i: usize, j: usize| {
            let (from, to) = (group[i], group[j]);
            for x in group.iter_mut().filter(|x| **x == from) {
                *x = to;
            }
        };
        for &(_, i, j) in &pairs {
            if linked[i * count + j] {
                merge(&mut group, i, j);
            }
        }
        let mut new_links = Vec::new();
        for &(_, i, j) in &pairs {
            if group[i] != group[j] && room[i] > 0 && room[j] > 0 {
                room[i] -= 1;
                room[j] -= 1;
                merge(&mut group, i, j);
                new_links.push((i, j));
            }
        }
        if new_links.is_empty() {
            return Ok(());
        }
        let rotated: Vec<Vec<f32>> = vectors.iter().map(|x| self.rotation.apply(x)).collect();
        for (i, j) in new_links {
            self.link(level, (nodes[i], &rotated[i]), (nodes[j], &rotated[j]))?;
        }
        Ok(())
    }
}

/// Choose the highest level of a new node.
#[allow(clippy::cast_precision_loss)] // A probability
fn choose_level(config: &mut GraphIndexConfig, node: u64, vector: &[f32]) -> u8 {
    let mut random = Random(config.seed ^ node.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let mut probability = 1.0 / 16.0;
    if config.metric == DistanceMetric::DotProduct {
        // The longer a vector, the more queries have it among their results.
        // The sixth power of the length was best in measurements.
        let length_sq: f64 = vector.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
        let weight = length_sq * length_sq * length_sq;
        config.norm_weight = (config.norm_weight + weight).min(f64::MAX);
        let mean = config.norm_weight / (node + 1) as f64;
        probability = if mean > 0.0 { weight / mean / 8.0 } else { 0.0 };
    }
    let mut level = 0;
    while level < MAX_LEVEL && random.unit() < probability {
        level += 1;
        probability = 1.0 / 16.0;
    }
    level
}

struct Candidate {
    distance: f32,
    node: u64,
    vector: Vec<f32>,
}

/// Keeps all nodes of a walk, whose number the width of the walk limits.
struct Candidates(Vec<Candidate>);

impl Visitor for Candidates {
    fn is_done(&mut self, _next: f32) -> bool {
        false
    }

    fn visit(&mut self, node: u64, record: Record<'_>, distance: f32) -> crate::Result<()> {
        self.0.push(Candidate {
            distance,
            node,
            vector: record.vector(),
        });
        Ok(())
    }
}

/// Choose which nodes to link a new one with: near ones, but not those that are
/// nearer to another chosen one, because the way leads over that one.
fn select(candidates: &[Candidate], links: usize) -> Vec<u64> {
    let mut chosen: Vec<&Candidate> = Vec::with_capacity(links);
    let mut others = Vec::new();
    for candidate in candidates {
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
    chosen.iter().map(|x| x.node).collect()
}

/// A graph vector index opened for writing.
///
/// Obtained via [`crate::WriteTransaction::open_graph_index`]. Every operation
/// leaves a complete index in the transaction, and none if it fails because of
/// its arguments or of damaged data.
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
            settings.st_insert(&CONFIG_KEY, &requested.encode().as_slice())?;
            // Readers expect all tables to exist.
            txn.open_storage_table(bytes_table::<u64>(&nodes_name(&name)))?;
            txn.open_storage_table(ids_table(&ids_name(&name)))?;
            txn.open_storage_table(bytes_table::<u64>(&metadata_name(&name)))?;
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

    fn read_config(&self) -> crate::Result<GraphIndexConfig> {
        let table_name = settings_name(&self.name);
        let table = self
            .txn
            .open_storage_table(bytes_table::<&str>(&table_name))?;
        decode_settings(&self.name, table.st_get(&CONFIG_KEY)?)
    }

    fn source(&self) -> crate::Result<impl Source + use<'txn, T>> {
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

    /// Run operations that change nodes, and store what they changed, also if a
    /// later one of them fails.
    #[allow(clippy::type_complexity)]
    fn change<R>(
        &mut self,
        run: impl FnOnce(
            &mut Editor<T::Table<'txn, u64, &'static [u8]>>,
            &mut T::Table<'txn, u64, u64>,
            &mut GraphIndexConfig,
        ) -> crate::Result<R>,
    ) -> crate::Result<R> {
        // Another handle may have changed the index.
        let before = self.read_config()?;
        let shape = Shape::new(&before);
        let mut editor = Editor {
            table: self
                .txn
                .open_storage_table(bytes_table(&nodes_name(&self.name)))?,
            shape,
            rotation: Rotation::new(shape.bits, before.seed),
            operation: BTreeMap::new(),
            batch: BTreeMap::new(),
            batch_bytes: 0,
        };
        let mut ids = self
            .txn
            .open_storage_table(ids_table(&ids_name(&self.name)))?;
        let mut config = before.clone();
        let result = run(&mut editor, &mut ids, &mut config);
        editor.flush()?;
        if config != before {
            let table_name = settings_name(&self.name);
            let mut table = self
                .txn
                .open_storage_table(bytes_table::<&str>(&table_name))?;
            table.st_insert(&CONFIG_KEY, &config.encode().as_slice())?;
        }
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
    pub fn insert_batch<I, V>(&mut self, vectors: I) -> crate::Result<u64>
    where
        I: IntoIterator<Item = (u64, V)>,
        V: AsRef<[f32]>,
    {
        let name = self.name.clone();
        let memory = self.batch_memory;
        self.change(|nodes, ids, config| {
            let mut new = 0;
            for (id, vector) in vectors {
                let vector = prepare_vector(&name, config, vector.as_ref())?;
                let old = ids.st_get(&id)?.map(|x| x.value());
                let mut next = config.clone();
                let result = replace(nodes, &mut next, id, old, vector);
                let Some(node) = result.inspect_err(|_| nodes.operation.clear())? else {
                    continue;
                };
                ids.st_insert(&id, &node)?;
                *config = next;
                nodes.finish_operation(memory)?;
                new += u64::from(old.is_none());
            }
            Ok(new)
        })
    }

    /// Remove a vector and its metadata. Returns whether it was there.
    pub fn remove(&mut self, id: u64) -> crate::Result<bool> {
        Ok(self.remove_batch(core::iter::once(id))? == 1)
    }

    /// Remove vectors and their metadata. Returns how many were there.
    ///
    /// Writes less than removing them one at a time.
    pub fn remove_batch(&mut self, ids: impl IntoIterator<Item = u64>) -> crate::Result<u64> {
        let memory = self.batch_memory;
        let mut metadata = self
            .txn
            .open_storage_table(bytes_table::<u64>(&metadata_name(&self.name)))?;
        self.change(|nodes, nodes_by_id, config| {
            let mut removed = 0;
            for id in ids {
                let Some(node) = nodes_by_id.st_get(&id)?.map(|x| x.value()) else {
                    continue;
                };
                let mut next = config.clone();
                nodes
                    .remove(&mut next, node)
                    .inspect_err(|_| nodes.operation.clear())?;
                nodes_by_id.st_remove(&id)?;
                metadata.st_remove(&id)?;
                *config = next;
                nodes.finish_operation(memory)?;
                removed += 1;
            }
            Ok(removed)
        })
    }

    /// Remove all vectors and metadata. Also works if the index is damaged.
    pub fn clear(&mut self) -> crate::Result<()> {
        let mut config = self.read_config()?;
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
        config.norm_weight = 0.0;
        let table_name = settings_name(&self.name);
        self.txn
            .open_storage_table(bytes_table::<&str>(&table_name))?
            .st_insert(&CONFIG_KEY, &config.encode().as_slice())?;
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
        self.txn
            .open_storage_table(bytes_table::<u64>(&metadata_name(&self.name)))?
            .st_remove(&id)?;
        Ok(())
    }

    /// Returns the vector with this id. For the cosine distance, it is normalized.
    pub fn get(&self, id: u64) -> crate::Result<Option<Vec<f32>>> {
        get(&self.source()?, Shape::new(&self.config), id)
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
        verify(&self.source()?, &self.read_config()?)
    }
}

/// Returns the node of the new vector, or `None` if it is the same as before.
fn replace<N: WriteTable<u64, &'static [u8]>>(
    nodes: &mut Editor<N>,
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
