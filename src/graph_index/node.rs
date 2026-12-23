//! The record of a node on one level.
//!
//! Layout, little-endian:
//! - id of the vector (8), highest level of the node (1), zero (7)
//! - the vector (4 per dimension)
//! - for each link: node number (6), factor (4), offset (4), signs (1 bit per
//!   dimension, see [`super::quantize`])

use alloc::vec::Vec;

use super::config::{GraphIndexConfig, MAX_LEVEL, code_bits};
use super::quantize::{Code, signed_sum};
use crate::vector_ops::write_f32_le;

pub(super) const HEADER: usize = 16;
pub(super) const LINK_HEADER: usize = 14;
const NODE_BITS: u32 = 48;

/// Key of a record in the table of nodes.
pub(super) fn node_key(level: u8, node: u64) -> u64 {
    (u64::from(level) << NODE_BITS) | node
}

pub(super) fn node_of_key(key: u64) -> u64 {
    key & ((1 << NODE_BITS) - 1)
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

    pub(super) fn add_link(record: &mut Vec<u8>, node: u64, code: &Code) {
        record.extend_from_slice(&node.to_le_bytes()[..6]);
        record.extend_from_slice(&code.factor.to_le_bytes());
        record.extend_from_slice(&code.offset.to_le_bytes());
        record.extend_from_slice(&code.signs);
    }

    /// Returns whether there was such a link.
    pub(super) fn remove_link(self, record: &mut Vec<u8>, node: u64) -> bool {
        let position = match self.read(record) {
            Ok(view) => view.links().position(|link| link.node == node),
            Err(_) => None,
        };
        let Some(position) = position else {
            return false;
        };
        let start = self.links_start() + position * self.link_size();
        record.drain(start..start + self.link_size());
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

impl<'a> Record<'a> {
    pub(super) fn id(self) -> u64 {
        let mut id = [0; 8];
        id.copy_from_slice(&self.bytes[..8]);
        u64::from_le_bytes(id)
    }

    pub(super) fn level(self) -> u8 {
        self.bytes[8]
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
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], 0, 0,
                ]),
                factor: f32_at(bytes, 6),
                offset: f32_at(bytes, 10),
                signs: &bytes[LINK_HEADER..],
            })
    }

    pub(super) fn has_link(self, node: u64) -> bool {
        self.links().any(|link| link.node == node)
    }
}

pub(super) struct Link<'a> {
    pub node: u64,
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
