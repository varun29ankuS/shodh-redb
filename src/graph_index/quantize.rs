//! 1-bit codes for the way from one vector to another.
//!
//! For a node `a` with neighbour `b`, let `v = P(b - a)`, where `P` is a random
//! rotation, and let `s` be the signs of `v`. The scalar product of `v` with
//! the rotated query `P(q)` is estimated as `<s, Pq> * |v|^2 / <s, v>`. The
//! estimate is exact if `Pq` is parallel to `v`, and the random rotation makes
//! the errors for the remaining part cancel out. This is the idea of `RaBitQ`,
//! with the node as the centre.

use alloc::vec;
use alloc::vec::Vec;

use crate::vector_ops::hamming_distance;

/// The `splitmix64` generator
pub(super) struct Random(pub u64);

impl Random {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1)
    #[allow(clippy::cast_precision_loss)] // 53 bits
    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

const ROUNDS: usize = 4;

/// A pseudo-random rotation: rounds of sign changes and Walsh-Hadamard
/// transforms, alternately of the first and of the last coordinates, because
/// the transform needs a power of two.
pub(super) struct Rotation {
    signs: Vec<u64>,
    bits: usize,
    window: usize,
    scale: f32,
}

impl Rotation {
    /// `bits` is a multiple of 64.
    pub(super) fn new(bits: usize, seed: u64) -> Self {
        let window = 1usize << bits.ilog2();
        let mut random = Random(seed);
        // The inverse of the root of the window. Without computing a root, which is
        // rounded differently without `std`: codes have to be the same on every
        // device, because `verify` compares them.
        let mut scale = if window.ilog2() % 2 == 1 {
            core::f32::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        for _ in 0..window.ilog2() / 2 {
            scale *= 0.5;
        }
        Self {
            signs: (0..bits / 64 * ROUNDS).map(|_| random.next()).collect(),
            bits,
            window,
            scale,
        }
    }

    pub(super) fn apply(&self, vector: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.bits];
        out[..vector.len()].copy_from_slice(vector);
        for (round, signs) in self.signs.chunks_exact(self.bits / 64).enumerate() {
            for (part, word) in out.chunks_exact_mut(64).zip(signs) {
                for (i, x) in part.iter_mut().enumerate() {
                    if word >> i & 1 == 1 {
                        *x = -*x;
                    }
                }
            }
            let start = if round % 2 == 0 {
                0
            } else {
                self.bits - self.window
            };
            let part = &mut out[start..start + self.window];
            walsh_hadamard(part);
            for x in part {
                *x *= self.scale;
            }
        }
        out
    }
}

/// `values.len()` is a power of two.
fn walsh_hadamard(values: &mut [f32]) {
    let mut half = 1;
    while half < values.len() {
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
}

/// What a link says about its target.
pub(super) struct Code {
    /// Factor for the scalar product with the signs
    pub factor: f32,
    /// The part of the squared distance that does not depend on the query
    pub offset: f32,
    pub signs: Vec<u8>,
}

/// Both arguments are rotated.
///
/// Uses only basic operations in a fixed order, not the functions for vectors, whose
/// results depend on the processor: `verify` compares codes that another device may
/// have made.
pub(super) fn encode(from: &[f32], to: &[f32]) -> Code {
    let mut signs = vec![0u8; from.len() / 8];
    let mut length_sq = 0.0f32;
    let mut sum = 0.0f32;
    let mut from_signs = 0.0f32;
    for (i, (a, b)) in from.iter().zip(to).enumerate() {
        let v = b - a;
        length_sq += v * v;
        if v > 0.0 {
            signs[i / 8] |= 1 << (i % 8);
            sum += v;
            from_signs += a;
        } else {
            sum -= v;
            from_signs -= a;
        }
    }
    // Equal vectors, or closer than f32 can express
    let factor = if sum > 0.0 { length_sq / sum } else { 0.0 };
    Code {
        factor,
        offset: length_sq + 2.0 * factor * from_signs,
        signs,
    }
}

/// `<signs, rotated>`
pub(super) fn signed_sum(signs: &[u8], rotated: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (byte, part) in signs.iter().zip(rotated.chunks_exact(8)) {
        for (i, x) in part.iter().enumerate() {
            sum += if byte >> i & 1 == 1 { *x } else { -*x };
        }
    }
    sum
}

/// Estimate the cosine of the angle between two vectors from their signs.
///
/// Each bit differs with a probability of `angle / pi`.
#[allow(clippy::cast_precision_loss)] // Far below 2^24
pub(super) fn estimate_cosine(a: &[u8], b: &[u8]) -> f32 {
    let differing = hamming_distance(a, b) as f32;
    let x = core::f32::consts::FRAC_PI_2 * (1.0 - 2.0 * differing / (a.len() * 8) as f32);
    // Taylor series of the sine, to within 0.0002 up to pi / 2
    let y = x * x;
    x * (1.0 - y / 6.0 * (1.0 - y / 20.0 * (1.0 - y / 42.0)))
}

/// A table for the products of a rotated query with the signs in a code, for
/// all values of each byte.
pub(super) struct ProductTable(Vec<f32>);

impl ProductTable {
    pub(super) fn new(rotated: &[f32]) -> Self {
        let mut table = vec![0.0f32; rotated.len() / 8 * 256];
        for (row, part) in table.chunks_exact_mut(256).zip(rotated.chunks_exact(8)) {
            row[0] = -part.iter().sum::<f32>();
            for value in 1..256usize {
                let lowest = value.trailing_zeros() as usize;
                row[value] = row[value & (value - 1)] + 2.0 * part[lowest];
            }
        }
        Self(table)
    }

    #[inline]
    pub(super) fn product(&self, signs: &[u8]) -> f32 {
        // Four sums, so that the additions do not wait for each other
        let mut sums = [0.0f32; 4];
        for (rows, bytes) in self.0.chunks_exact(1024).zip(signs.chunks_exact(4)) {
            for (i, byte) in bytes.iter().enumerate() {
                sums[i] += rows[i * 256 + usize::from(*byte)];
            }
        }
        sums[0] + sums[1] + (sums[2] + sums[3])
    }
}
