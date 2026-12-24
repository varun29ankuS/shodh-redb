//! The record of a node on one level.
//!
//! Layout, little-endian:
//! - id of the vector (8), highest level of the node (1), 1 if the vector was
//!   removed (1), zero (6)
//! - the vector (4 per dimension)
//! - for each link: node number (6, the highest bit says whether the link is
//!   kept), id of the vector it leads to (8), factor (4), offset (4), signs
//!   (1 bit per dimension, see [`super::quantize`])
//!
//! The kept links of a level are a tree of all its nodes: with them alone, there
//! is exactly one way from each node to each other. So whatever happens to the
//! other links, no node is cut off.
//!
//! A vector can be removed although the storage is too full for changing all the
//! records around it. A node that connects at least three others then stays, marked
//! as removed. If a node is deleted, others can still have links to it that are not
//! kept. They lead nowhere, because node numbers are not used again.

use alloc::vec::Vec;

use super::config::{GraphIndexConfig, MAX_LEVEL, code_bits};
use super::quantize::{Code, signed_sum};
use crate::vector_ops::write_f32_le;

pub(super) const HEADER: usize = 16;
pub(super) const LINK_HEADER: usize = 22;
/// In the last byte of a node number: the link must not be given up.
const KEPT: u8 = 0x80;
const NODE_BITS: u32 = 48;

/// Key of a record in the table of nodes.
pub(super) fn node_key(level: u8, node: u64) -> u64 {
    (u64::from(level) << NODE_BITS) | node
}

/// Returns the level and the node number. The level can be any number if the
/// key is damaged.
pub(super) fn split_key(key: u64) -> (u64, u64) {
    (key >> NODE_BITS, key & ((1 << NODE_BITS) - 1))
}

/// Sizes that all records of an index share.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub dim: usize,
    pub bits: usize,
    pub max_degree: usize,
}

impl Shape {
    pub(super) fn new(config: &GraphIndexConfig) -> Self {
        Self {
            dim: config.dim as usize,
            bits: code_bits(config.dim),
            max_degree: usize::from(config.max_degree),
        }
    }

    fn links_start(self) -> usize {
        HEADER + self.dim * 4
    }

    fn link_size(self) -> usize {
        LINK_HEADER + self.bits / 8
    }

    pub(super) fn new_record(self, id: u64, level: u8, vector: &[f32]) -> Vec<u8> {
        let mut record = Vec::with_capacity(self.links_start() + 24 * self.link_size());
        record.resize(self.links_start(), 0);
        record[..8].copy_from_slice(&id.to_le_bytes());
        record[8] = level;
        write_f32_le(&mut record[HEADER..], vector);
        record
    }

    /// Check the record, which may be damaged.
    pub(super) fn read(self, record: &[u8]) -> Result<Record<'_>, &'static str> {
        if record.len() < self.links_start() {
            return Err("the record of a node is too short");
        }
        let links = record.len() - self.links_start();
        if !links.is_multiple_of(self.link_size())
            || links / self.link_size() > self.max_degree
            || record[8] > MAX_LEVEL
        {
            return Err("the record of a node has a wrong length");
        }
        Ok(Record {
            shape: self,
            bytes: record,
        })
    }

    /// The length of a record with as many links as possible.
    pub(super) fn max_record_len(self) -> usize {
        self.links_start() + self.max_degree * self.link_size()
    }

    pub(super) fn mark_removed(record: &mut [u8]) {
        record[9] = 1;
    }

    pub(super) fn add_link(record: &mut Vec<u8>, node: u64, id: u64, kept: bool, code: &Code) {
        record.extend_from_slice(&node.to_le_bytes()[..6]);
        if kept && let Some(last) = record.last_mut() {
            *last |= KEPT;
        }
        record.extend_from_slice(&id.to_le_bytes());
        record.extend_from_slice(&code.factor.to_le_bytes());
        record.extend_from_slice(&code.offset.to_le_bytes());
        record.extend_from_slice(&code.signs);
    }

    fn find_link(self, record: &[u8], node: u64) -> Option<usize> {
        let position = (self.read(record).ok()?.links()).position(|link| link.node == node)?;
        Some(self.links_start() + position * self.link_size())
    }

    /// Does nothing if there is no such link.
    pub(super) fn remove_link(self, record: &mut Vec<u8>, node: u64) {
        if let Some(start) = self.find_link(record, node) {
            record.drain(start..start + self.link_size());
        }
    }

    /// Mark a link as kept. Returns whether there is such a link.
    pub(super) fn keep_link(self, record: &mut [u8], node: u64) -> bool {
        let Some(start) = self.find_link(record, node) else {
            return false;
        };
        record[start + 5] |= KEPT;
        true
    }
}

/// A record of the right length.
#[derive(Clone, Copy)]
pub(super) struct Record<'a> {
    shape: Shape,
    bytes: &'a [u8],
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut value = [0; 8];
    value.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(value)
}

impl<'a> Record<'a> {
    pub(super) fn id(self) -> u64 {
        u64_at(self.bytes, 0)
    }

    pub(super) fn level(self) -> u8 {
        self.bytes[8]
    }

    /// Whether the vector was removed, and the node is only there for its links.
    pub(super) fn is_removed(self) -> bool {
        self.bytes[9] != 0
    }

    /// `out` has as many elements as the vector.
    pub(super) fn read_vector(self, out: &mut [f32]) {
        let bytes = &self.bytes[HEADER..self.shape.links_start()];
        for (x, bytes) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *x = f32_at(bytes, 0);
        }
    }

    pub(super) fn vector(self) -> Vec<f32> {
        crate::vector_ops::read_f32_le(&self.bytes[HEADER..self.shape.links_start()])
    }

    pub(super) fn degree(self) -> usize {
        (self.bytes.len() - self.shape.links_start()) / self.shape.link_size()
    }

    pub(super) fn links(self) -> impl Iterator<Item = Link<'a>> {
        self.bytes[self.shape.links_start()..]
            .chunks_exact(self.shape.link_size())
            .map(|bytes| Link {
                node: u64::from_le_bytes([
                    bytes[0],
                    bytes[1],
                    bytes[2],
                    bytes[3],
                    bytes[4],
                    bytes[5] & !KEPT,
                    0,
                    0,
                ]),
                kept: bytes[5] & KEPT != 0,
                id: u64_at(bytes, 6),
                factor: f32_at(bytes, 14),
                offset: f32_at(bytes, 18),
                signs: &bytes[LINK_HEADER..],
            })
    }

    pub(super) fn kept_degree(self) -> usize {
        self.links().filter(|link| link.kept).count()
    }
}

pub(super) struct Link<'a> {
    pub node: u64,
    /// Id of the vector of this node, so that a filter can be checked without
    /// reading it
    pub id: u64,
    pub kept: bool,
    pub factor: f32,
    pub offset: f32,
    pub signs: &'a [u8],
}

impl Link<'_> {
    /// The squared length of the link. `from` is the rotated vector of the node
    /// that has the link.
    pub(super) fn length_sq(&self, from: &[f32]) -> f32 {
        (self.offset - 2.0 * self.factor * signed_sum(self.signs, from)).max(0.0)
    }
}
