//! Graph vector index -- approximate nearest neighbor search without training.
//!
//! Every vector is a node of a proximity graph. A search walks from node to
//! node towards the query, and an insert links the new vector to the ones it
//! finds near it. In contrast to [`crate::ivfpq`] there is nothing to train:
//! an index is usable from its first vector on, and follows the data as it
//! changes.
//!
//! # Design
//!
//! - **One record per node.** It holds the full vector and, for each
//!   neighbour, a 1-bit-per-dimension code. A step of a search reads this one
//!   record, which gives the exact distance of the node and estimates for all
//!   its neighbours, so that only promising ones are read.
//! - **Codes describe the way from a node to its neighbour**, after a seeded
//!   random rotation. This needs no training, and the error shrinks as the
//!   search gets closer.
//! - **Links go both ways.** Removing a vector therefore finds every link to
//!   it, and reconnects the neighbours with each other. There are no
//!   tombstones and nothing to clean up. A new vector always gets a new node
//!   number, until [`GraphIndex::clear`] removes them all.
//! - **Sampled upper levels** lead a search to the right region. For the dot
//!   product they prefer long vectors, which are the likely results.
//!
//! All data is in ordinary B-tree tables, so transactions, snapshots and crash
//! safety apply to it. `docs/design.md` describes the format.
//!
//! # Example
//!
//! ```rust,ignore
//! use shodh_redb::{Database, DistanceMetric, GraphIndexDefinition, GraphSearchParams};
//!
//! const INDEX: GraphIndexDefinition =
//!     GraphIndexDefinition::new("embeddings", 384, DistanceMetric::Cosine);
//!
//! let txn = db.begin_write()?;
//! {
//!     let mut index = txn.open_graph_index(&INDEX)?;
//!     index.insert_batch(vectors.into_iter())?;
//! }
//! txn.commit()?;
//!
//! let txn = db.begin_read()?;
//! let index = txn.open_graph_index(&INDEX)?;
//! let results = index.search(&txn, &query, &GraphSearchParams::top_k(10))?;
//! ```

pub mod config;
pub mod index;
mod node;
mod quantize;
mod search;
#[cfg(test)]
mod tests;

pub use config::{GraphIndexConfig, GraphIndexDefinition, GraphSearchParams};
pub use index::{GraphIndex, ReadOnlyGraphIndex};
pub(crate) use index::{has_table, table_names};
