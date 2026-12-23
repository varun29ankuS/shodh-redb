//! NEON implementations of distance functions for `aarch64`.
//!
//! NEON is part of the baseline of the usual `aarch64` targets, so this module
//! is selected at compile time and also works without `std`. Targets that
//! switch it off, such as `aarch64-unknown-none-softfloat`, do not have
//! `target_feature = "neon"` and use the scalar functions.
//!
//! The functions are `unsafe` only because of `#[target_feature]`: the CPU must
//! support NEON. They never read past the end of a slice, and if the slices
//! differ in length they ignore the excess of the longer one.
//!
//! Sums of products use fused multiply-add, which rounds once instead of twice.
//! Together with the different order of summation, the last bits can therefore
//! differ from the scalar functions.

use core::arch::aarch64::{
    float32x4_t, uint8x8_t, uint8x16_t, vabsq_f32, vaddl_u8, vaddq_f32, vaddq_u8, vaddvq_u8,
    vaddvq_u16, vcntq_u8, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u8, veorq_u8, vfmaq_f32,
    vget_high_u8, vget_high_u16, vget_low_u8, vget_low_u16, vgetq_lane_f32, vld1_u8, vld1q_f32,
    vld1q_u8, vmovl_u8, vmovl_u16, vmulq_f32, vpaddq_f32, vsubq_f32,
};

/// Loads four consecutive values. The array type makes the bounds explicit.
#[inline]
#[target_feature(enable = "neon")]
fn load_f32(v: &[f32; 4]) -> float32x4_t {
    // SAFETY: `v` is valid for reading four f32, and `vld1q_f32` needs no more
    // than the alignment of f32.
    unsafe { vld1q_f32(v.as_ptr()) }
}

/// Loads 16 consecutive bytes.
#[inline]
#[target_feature(enable = "neon")]
fn load_u8x16(v: &[u8; 16]) -> uint8x16_t {
    // SAFETY: `v` is valid for reading 16 bytes; bytes have no alignment.
    unsafe { vld1q_u8(v.as_ptr()) }
}

/// Loads eight consecutive bytes.
#[inline]
#[target_feature(enable = "neon")]
fn load_u8x8(v: &[u8; 8]) -> uint8x8_t {
    // SAFETY: `v` is valid for reading eight bytes; bytes have no alignment.
    unsafe { vld1_u8(v.as_ptr()) }
}

/// Adds the four lanes: `(v[0] + v[1]) + (v[2] + v[3])`.
///
/// This and `sum_bytes` do the same as `vaddvq_f32` and `vaddlvq_u8` in about
/// as many instructions, but Miri can execute them.
#[inline]
#[target_feature(enable = "neon")]
fn sum_lanes(v: float32x4_t) -> f32 {
    let pairs = vpaddq_f32(v, v);
    vgetq_lane_f32::<0>(vpaddq_f32(pairs, pairs))
}

/// Adds the 16 bytes. The result is at most 16 * 255, which fits into 16 bits.
#[inline]
#[target_feature(enable = "neon")]
fn sum_bytes(v: uint8x16_t) -> u32 {
    u32::from(vaddvq_u16(vaddl_u8(vget_low_u8(v), vget_high_u8(v))))
}

/// Sums `step(acc, a, b)` over all complete groups of four values, and returns
/// the sum and the number of values it covers.
///
/// The main loop uses four independent accumulators, because an addition takes
/// several cycles but the next one can start before it ends.
macro_rules! sum_f32 {
    ($a:expr, $b:expr, $step:expr) => {{
        let (a4, _) = $a.as_chunks::<4>();
        let (b4, _) = $b.as_chunks::<4>();
        let (a16, a_rest) = a4.as_chunks::<4>();
        let (b16, b_rest) = b4.as_chunks::<4>();

        let mut acc = [vdupq_n_f32(0.0); 4];
        for (x, y) in a16.iter().zip(b16) {
            acc[0] = $step(acc[0], load_f32(&x[0]), load_f32(&y[0]));
            acc[1] = $step(acc[1], load_f32(&x[1]), load_f32(&y[1]));
            acc[2] = $step(acc[2], load_f32(&x[2]), load_f32(&y[2]));
            acc[3] = $step(acc[3], load_f32(&x[3]), load_f32(&y[3]));
        }
        let mut sum = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
        for (x, y) in a_rest.iter().zip(b_rest) {
            sum = $step(sum, load_f32(x), load_f32(y));
        }
        (sum_lanes(sum), a4.len() * 4)
    }};
}

/// Dot product.
///
/// # Safety
///
/// The CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot_product_neon(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    let (sum, done) = sum_f32!(a, b, |acc, x, y| vfmaq_f32(acc, x, y));
    sum + super::dot_product_scalar(&a[done..], &b[done..])
}

/// Squared Euclidean distance.
///
/// # Safety
///
/// The CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn euclidean_distance_sq_neon(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    let (sum, done) = sum_f32!(a, b, |acc, x, y| {
        let diff = vsubq_f32(x, y);
        vfmaq_f32(acc, diff, diff)
    });
    sum + super::euclidean_distance_sq_scalar(&a[done..], &b[done..])
}

/// Manhattan (L1) distance.
///
/// # Safety
///
/// The CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn manhattan_distance_neon(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    // The compiler turns subtraction and absolute value into one FABD.
    let (sum, done) = sum_f32!(a, b, |acc, x, y| vaddq_f32(acc, vabsq_f32(vsubq_f32(x, y))));
    sum + super::manhattan_distance_scalar(&a[done..], &b[done..])
}

/// Returns the sums that cosine similarity needs: `(a . b, a . a, b . b)`.
///
/// # Safety
///
/// The CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn cosine_sums_neon(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let len = a.len().min(b.len());
    let (a4, a_tail) = a[..len].as_chunks::<4>();
    let (b4, b_tail) = b[..len].as_chunks::<4>();
    let (a8, a_rest) = a4.as_chunks::<2>();
    let (b8, b_rest) = b4.as_chunks::<2>();

    // Two accumulators for each of the three sums.
    let mut dot = [vdupq_n_f32(0.0); 2];
    let mut norm_a = [vdupq_n_f32(0.0); 2];
    let mut norm_b = [vdupq_n_f32(0.0); 2];
    for (x, y) in a8.iter().zip(b8) {
        let (x0, x1) = (load_f32(&x[0]), load_f32(&x[1]));
        let (y0, y1) = (load_f32(&y[0]), load_f32(&y[1]));
        dot[0] = vfmaq_f32(dot[0], x0, y0);
        dot[1] = vfmaq_f32(dot[1], x1, y1);
        norm_a[0] = vfmaq_f32(norm_a[0], x0, x0);
        norm_a[1] = vfmaq_f32(norm_a[1], x1, x1);
        norm_b[0] = vfmaq_f32(norm_b[0], y0, y0);
        norm_b[1] = vfmaq_f32(norm_b[1], y1, y1);
    }
    let mut dot = vaddq_f32(dot[0], dot[1]);
    let mut norm_a = vaddq_f32(norm_a[0], norm_a[1]);
    let mut norm_b = vaddq_f32(norm_b[0], norm_b[1]);
    for (x, y) in a_rest.iter().zip(b_rest) {
        let (x, y) = (load_f32(x), load_f32(y));
        dot = vfmaq_f32(dot, x, y);
        norm_a = vfmaq_f32(norm_a, x, x);
        norm_b = vfmaq_f32(norm_b, y, y);
    }

    let tail = super::cosine_sums_scalar(a_tail, b_tail);
    (
        sum_lanes(dot) + tail.0,
        sum_lanes(norm_a) + tail.1,
        sum_lanes(norm_b) + tail.2,
    )
}

/// Hamming distance between byte slices.
///
/// # Safety
///
/// The CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn hamming_distance_neon(a: &[u8], b: &[u8]) -> u32 {
    // Each iteration adds at most 8 to a byte-wide counter, so 31 iterations
    // (248) fit before the counters must be added to the total.
    const MAX_ITERATIONS: usize = 31;

    let len = a.len().min(b.len());
    let (a16, a_tail) = a[..len].as_chunks::<16>();
    let (b16, b_tail) = b[..len].as_chunks::<16>();
    let (a32, a_rest) = a16.as_chunks::<2>();
    let (b32, b_rest) = b16.as_chunks::<2>();

    let mut total = 0u32;
    for (a_block, b_block) in a32.chunks(MAX_ITERATIONS).zip(b32.chunks(MAX_ITERATIONS)) {
        let mut counts = [vdupq_n_u8(0); 2];
        for (x, y) in a_block.iter().zip(b_block) {
            let diff0 = veorq_u8(load_u8x16(&x[0]), load_u8x16(&y[0]));
            let diff1 = veorq_u8(load_u8x16(&x[1]), load_u8x16(&y[1]));
            counts[0] = vaddq_u8(counts[0], vcntq_u8(diff0));
            counts[1] = vaddq_u8(counts[1], vcntq_u8(diff1));
        }
        total += sum_bytes(counts[0]) + sum_bytes(counts[1]);
    }
    for (x, y) in a_rest.iter().zip(b_rest) {
        let diff = veorq_u8(load_u8x16(x), load_u8x16(y));
        // At most 16 * 8, which fits into a byte.
        total += u32::from(vaddvq_u8(vcntq_u8(diff)));
    }
    total + super::hamming_distance_scalar(a_tail, b_tail)
}

/// Sums `step(acc, query, dequantized)` over all complete groups of eight
/// values, and returns the sum and the number of values it covers.
///
/// Dequantizing deliberately does not use fused multiply-add: it must give
/// exactly the values of `SQVec::dequantize`, so that the distance between a
/// vector and itself is zero.
macro_rules! sum_sq {
    ($query:expr, $codes:expr, $min_val:expr, $scale:expr, $step:expr) => {{
        let (q4, _) = $query.as_chunks::<4>();
        let (q8, _) = q4.as_chunks::<2>();
        let (c8, _) = $codes.as_chunks::<8>();
        let min_val = vdupq_n_f32($min_val);
        let scale = vdupq_n_f32($scale);

        let mut acc = [vdupq_n_f32(0.0); 2];
        for (q, c) in q8.iter().zip(c8) {
            let wide = vmovl_u8(load_u8x8(c));
            let low = vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide)));
            let high = vcvtq_f32_u32(vmovl_u16(vget_high_u16(wide)));
            let low = vaddq_f32(min_val, vmulq_f32(low, scale));
            let high = vaddq_f32(min_val, vmulq_f32(high, scale));
            acc[0] = $step(acc[0], load_f32(&q[0]), low);
            acc[1] = $step(acc[1], load_f32(&q[1]), high);
        }
        (sum_lanes(vaddq_f32(acc[0], acc[1])), q8.len() * 8)
    }};
}

/// Squared Euclidean distance to a vector with scalar-quantized `codes`.
///
/// # Safety
///
/// The CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn sq_euclidean_sum_neon(
    query: &[f32],
    codes: &[u8],
    min_val: f32,
    scale: f32,
) -> f32 {
    let len = query.len().min(codes.len());
    let (query, codes) = (&query[..len], &codes[..len]);
    let (sum, done) = sum_sq!(query, codes, min_val, scale, |acc, q, v| {
        let diff = vsubq_f32(q, v);
        vfmaq_f32(acc, diff, diff)
    });
    sum + super::sq_euclidean_sum_scalar(&query[done..], &codes[done..], min_val, scale)
}

/// Dot product with a vector with scalar-quantized `codes`.
///
/// # Safety
///
/// The CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn sq_dot_sum_neon(query: &[f32], codes: &[u8], min_val: f32, scale: f32) -> f32 {
    let len = query.len().min(codes.len());
    let (query, codes) = (&query[..len], &codes[..len]);
    let (sum, done) = sum_sq!(query, codes, min_val, scale, |acc, q, v| vfmaq_f32(
        acc, q, v
    ));
    sum + super::sq_dot_sum_scalar(&query[done..], &codes[done..], min_val, scale)
}
