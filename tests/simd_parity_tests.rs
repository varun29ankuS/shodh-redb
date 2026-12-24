// SIMD/scalar parity validation tests.
//
// The scalar functions of the crate are private, so the first part validates
// parity indirectly: mathematical properties and known values that would fail
// if the SIMD path diverged. The last part compares with scalar references
// written here, for every length up to 70, unaligned slices and special values.
// The tests run on every architecture and check whichever path it selects.

use shodh_redb::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random vector generator (LCG, same sequence on all
/// platforms regardless of SIMD availability).
fn make_vector(dim: usize, seed: u64) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut state = seed;
    for _ in 0..dim {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        v.push(((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0);
    }
    v
}

fn assert_close(a: f32, b: f32, tol: f32) {
    let diff = (a - b).abs();
    let scale = a.abs().max(b.abs()).max(1.0);
    assert!(
        diff < tol * scale,
        "expected ~{b}, got {a}, diff={diff}, rel_tol={tol}"
    );
}

/// Naive dot product computed entirely in f64 to serve as a ground-truth
/// reference for tolerance checks.
fn naive_dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

/// Naive squared Euclidean distance in f64.
fn naive_euclidean_sq_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum()
}

/// Naive Manhattan distance in f64.
fn naive_manhattan_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - (y as f64)).abs())
        .sum()
}

/// Naive cosine similarity in f64.
fn naive_cosine_sim_f64(a: &[f32], b: &[f32]) -> f64 {
    let dot = naive_dot_f64(a, b);
    let norm_a = naive_dot_f64(a, a).sqrt();
    let norm_b = naive_dot_f64(b, b).sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Key dimensions that exercise SIMD boundaries.
/// Pure tail: 1, 7. Exact chunks: 8, 16, 32, 64, 128, 256.
/// Chunk+tail: 15, 31, 33, 63, 255. Real embedding sizes: 384, 768.
const KEY_DIMS: &[usize] = &[1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 128, 255, 256, 384, 768];

// ---------------------------------------------------------------------------
// Dot product
// ---------------------------------------------------------------------------

#[test]
fn dot_product_known_values() {
    // [1, 2, 3] . [4, 5, 6] = 4 + 10 + 18 = 32
    let a = vec![1.0f32, 2.0, 3.0];
    let b = vec![4.0f32, 5.0, 6.0];
    assert_close(dot_product(&a, &b), 32.0, 1e-6);

    // [1, 0, 0] . [0, 1, 0] = 0
    let a = vec![1.0f32, 0.0, 0.0];
    let b = vec![0.0f32, 1.0, 0.0];
    assert_close(dot_product(&a, &b), 0.0, 1e-6);

    // Single element: [3.5] . [2.0] = 7.0
    let a = vec![3.5f32];
    let b = vec![2.0f32];
    assert_close(dot_product(&a, &b), 7.0, 1e-6);
}

#[test]
fn dot_product_orthogonal_zero() {
    // Construct orthogonal vectors at various dimensions by interleaving zeros.
    for &dim in &[2, 8, 16, 32, 64] {
        let mut a = vec![0.0f32; dim];
        let mut b = vec![0.0f32; dim];
        for i in 0..dim {
            if i % 2 == 0 {
                a[i] = (i as f32) + 1.0;
            } else {
                b[i] = (i as f32) + 1.0;
            }
        }
        assert_close(dot_product(&a, &b), 0.0, 1e-6);
    }
}

#[test]
fn dot_product_self_equals_l2_norm_sq() {
    for &dim in KEY_DIMS {
        let v = make_vector(dim, 42);
        let dp = dot_product(&v, &v);
        let norm = l2_norm(&v);
        assert_close(dp, norm * norm, 1e-5);
    }
}

// ---------------------------------------------------------------------------
// Euclidean distance (squared)
// ---------------------------------------------------------------------------

#[test]
fn euclidean_self_distance_zero() {
    for &dim in KEY_DIMS {
        let v = make_vector(dim, 99);
        let d = euclidean_distance_sq(&v, &v);
        assert!(
            d.abs() < 1e-6,
            "dim={dim}: euclidean_distance_sq(v, v) = {d}, expected 0.0"
        );
    }
}

#[test]
fn euclidean_known_values() {
    // [1,0] vs [0,1]: squared distance = (1-0)^2 + (0-1)^2 = 2.0
    let a = vec![1.0f32, 0.0];
    let b = vec![0.0f32, 1.0];
    assert_close(euclidean_distance_sq(&a, &b), 2.0, 1e-6);

    // [0,0,0] vs [3,4,0]: squared distance = 9 + 16 = 25.0
    let a = vec![0.0f32, 0.0, 0.0];
    let b = vec![3.0f32, 4.0, 0.0];
    assert_close(euclidean_distance_sq(&a, &b), 25.0, 1e-6);
}

#[test]
fn euclidean_triangle_inequality() {
    // Triangle inequality: sqrt(d(a,c)) <= sqrt(d(a,b)) + sqrt(d(b,c))
    for &dim in &[8, 33, 128, 384] {
        let a = make_vector(dim, 1);
        let b = make_vector(dim, 2);
        let c = make_vector(dim, 3);

        let ab = euclidean_distance_sq(&a, &b).sqrt();
        let bc = euclidean_distance_sq(&b, &c).sqrt();
        let ac = euclidean_distance_sq(&a, &c).sqrt();

        assert!(
            ac <= ab + bc + 1e-4,
            "dim={dim}: triangle inequality violated: {ac} > {ab} + {bc}"
        );
    }
}

// ---------------------------------------------------------------------------
// Cosine similarity / distance
// ---------------------------------------------------------------------------

#[test]
fn cosine_identical_vectors_one() {
    for &dim in KEY_DIMS {
        let v = make_vector(dim, 77);
        let sim = cosine_similarity(&v, &v);
        assert_close(sim, 1.0, 1e-5);
    }
}

#[test]
fn cosine_opposite_vectors() {
    for &dim in KEY_DIMS {
        let v = make_vector(dim, 55);
        let neg_v: Vec<f32> = v.iter().map(|&x| -x).collect();
        let sim = cosine_similarity(&v, &neg_v);
        assert_close(sim, -1.0, 1e-5);
    }
}

#[test]
fn cosine_orthogonal_zero() {
    // Construct orthogonal vectors by placing non-zero values in
    // non-overlapping positions.
    for &dim in &[2, 8, 16, 32, 64, 128] {
        let mut a = vec![0.0f32; dim];
        let mut b = vec![0.0f32; dim];
        for i in 0..dim {
            if i % 2 == 0 {
                a[i] = 1.0;
            } else {
                b[i] = 1.0;
            }
        }
        let sim = cosine_similarity(&a, &b);
        assert!(
            sim.abs() < 1e-5,
            "dim={dim}: cosine_similarity of orthogonal vectors = {sim}, expected ~0"
        );
    }
}

#[test]
fn cosine_distance_complement() {
    for &dim in KEY_DIMS {
        let a = make_vector(dim, 10);
        let b = make_vector(dim, 20);
        let sim = cosine_similarity(&a, &b);
        let dist = cosine_distance(&a, &b);
        assert_close(dist, 1.0 - sim, 1e-5);
    }
}

// ---------------------------------------------------------------------------
// Manhattan distance
// ---------------------------------------------------------------------------

#[test]
fn manhattan_known_values() {
    // [1, 2, 3] vs [4, 6, 3] -> |1-4| + |2-6| + |3-3| = 3 + 4 + 0 = 7
    let a = vec![1.0f32, 2.0, 3.0];
    let b = vec![4.0f32, 6.0, 3.0];
    assert_close(manhattan_distance(&a, &b), 7.0, 1e-6);

    // Single element: [5.0] vs [-3.0] -> 8.0
    let a = vec![5.0f32];
    let b = vec![-3.0f32];
    assert_close(manhattan_distance(&a, &b), 8.0, 1e-6);
}

#[test]
fn manhattan_self_zero() {
    for &dim in KEY_DIMS {
        let v = make_vector(dim, 88);
        let d = manhattan_distance(&v, &v);
        assert!(
            d.abs() < 1e-6,
            "dim={dim}: manhattan_distance(v, v) = {d}, expected 0.0"
        );
    }
}

// ---------------------------------------------------------------------------
// Hamming distance
// ---------------------------------------------------------------------------

#[test]
fn hamming_identical_zero() {
    for len in [1, 7, 8, 15, 16, 31, 32, 33, 64, 128, 256] {
        let v: Vec<u8> = (0..len).map(|i| (i & 0xFF) as u8).collect();
        let d = hamming_distance(&v, &v);
        assert_eq!(d, 0, "len={len}: hamming_distance(v, v) = {d}, expected 0");
    }
}

#[test]
fn hamming_all_different() {
    // Complementary bytes: every bit differs -> 8 bits per byte.
    for len in [1, 8, 16, 32, 64] {
        let a: Vec<u8> = vec![0x55; len]; // 01010101
        let b: Vec<u8> = vec![0xAA; len]; // 10101010
        let expected = 8 * len as u32;
        let d = hamming_distance(&a, &b);
        assert_eq!(
            d, expected,
            "len={len}: hamming_distance = {d}, expected {expected}"
        );
    }
}

#[test]
fn hamming_known_values() {
    // Single byte: 0b0000_0000 vs 0b0000_0001 -> 1 bit
    assert_eq!(hamming_distance(&[0x00], &[0x01]), 1);

    // Single byte: 0xFF vs 0x00 -> 8 bits
    assert_eq!(hamming_distance(&[0xFF], &[0x00]), 8);

    // Two bytes: [0xFF, 0x00] vs [0x00, 0xFF] -> 16 bits
    assert_eq!(hamming_distance(&[0xFF, 0x00], &[0x00, 0xFF]), 16);

    // Three bytes with specific bit patterns:
    // 0b1010_1010 vs 0b1111_0000 -> bits differ at positions 0,1,2,3,5,7 = 6
    assert_eq!(hamming_distance(&[0xAA], &[0xF0]), 4);
}

// ---------------------------------------------------------------------------
// Cross-dimension consistency against naive f64 reference
// ---------------------------------------------------------------------------

#[test]
fn all_metrics_consistent_across_dimensions() {
    let tol = 1e-4;
    for &dim in KEY_DIMS {
        let a = make_vector(dim, 100);
        let b = make_vector(dim, 200);

        // Dot product
        let dp = dot_product(&a, &b);
        let dp_ref = naive_dot_f64(&a, &b) as f32;
        assert_close(dp, dp_ref, tol);

        // Euclidean squared
        let esq = euclidean_distance_sq(&a, &b);
        let esq_ref = naive_euclidean_sq_f64(&a, &b) as f32;
        assert_close(esq, esq_ref, tol);

        // Manhattan
        let man = manhattan_distance(&a, &b);
        let man_ref = naive_manhattan_f64(&a, &b) as f32;
        assert_close(man, man_ref, tol);

        // Cosine similarity
        let cs = cosine_similarity(&a, &b);
        let cs_ref = naive_cosine_sim_f64(&a, &b) as f32;
        assert_close(cs, cs_ref, tol);

        // Cosine distance
        let cd = cosine_distance(&a, &b);
        let cd_ref = 1.0 - cs_ref;
        assert_close(cd, cd_ref, tol);
    }
}

// ---------------------------------------------------------------------------
// l2_normalize
// ---------------------------------------------------------------------------

#[test]
fn l2_normalize_unit_length() {
    for &dim in KEY_DIMS {
        let v = make_vector(dim, 333);

        // In-place variant
        let mut v_mut = v.clone();
        l2_normalize(&mut v_mut);
        assert_close(l2_norm(&v_mut), 1.0, 1e-5);

        // Allocating variant
        let v_normed = l2_normalized(&v);
        assert_close(l2_norm(&v_normed), 1.0, 1e-5);

        // Direction preserved: cosine similarity with original should be 1.0
        let sim = cosine_similarity(&v, &v_normed);
        assert_close(sim, 1.0, 1e-5);
    }
}

// ---------------------------------------------------------------------------
// DistanceMetric enum dispatch
// ---------------------------------------------------------------------------

#[test]
fn distance_metric_enum_dispatch() {
    for &dim in &[1, 8, 33, 128, 384] {
        let a = make_vector(dim, 500);
        let b = make_vector(dim, 600);

        // Cosine: DistanceMetric::compute == cosine_distance
        let enum_val = DistanceMetric::Cosine.compute(&a, &b);
        let direct_val = cosine_distance(&a, &b);
        assert_close(enum_val, direct_val, 1e-6);

        // EuclideanSq: DistanceMetric::compute == euclidean_distance_sq
        let enum_val = DistanceMetric::EuclideanSq.compute(&a, &b);
        let direct_val = euclidean_distance_sq(&a, &b);
        assert_close(enum_val, direct_val, 1e-6);

        // DotProduct: DistanceMetric::compute == -dot_product (negated)
        let enum_val = DistanceMetric::DotProduct.compute(&a, &b);
        let direct_val = -dot_product(&a, &b);
        assert_close(enum_val, direct_val, 1e-6);

        // Manhattan: DistanceMetric::compute == manhattan_distance
        let enum_val = DistanceMetric::Manhattan.compute(&a, &b);
        let direct_val = manhattan_distance(&a, &b);
        assert_close(enum_val, direct_val, 1e-6);
    }
}

// ---------------------------------------------------------------------------
// Comparison with scalar references: all lengths, alignments, special values
// ---------------------------------------------------------------------------

type Distance = fn(&[f32], &[f32]) -> f32;

fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn scalar_euclidean_sq(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    }
    sum
}

fn scalar_manhattan(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum += (a[i] - b[i]).abs();
    }
    sum
}

fn scalar_cosine(a: &[f32], b: &[f32]) -> f32 {
    let denom = scalar_dot(a, a).sqrt() * scalar_dot(b, b).sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (scalar_dot(a, b) / denom).clamp(-1.0, 1.0)
    }
}

fn scalar_hamming(a: &[u8], b: &[u8]) -> u32 {
    let mut sum = 0;
    for i in 0..a.len() {
        sum += (a[i] ^ b[i]).count_ones();
    }
    sum
}

/// `(name, function under test, scalar reference)`
const DISTANCES: [(&str, Distance, Distance); 4] = [
    ("dot_product", dot_product, scalar_dot),
    (
        "euclidean_distance_sq",
        euclidean_distance_sq,
        scalar_euclidean_sq,
    ),
    ("manhattan_distance", manhattan_distance, scalar_manhattan),
    ("cosine_similarity", cosine_similarity, scalar_cosine),
];

/// NaN must match NaN and an infinity the same infinity. Finite values must be
/// as close as the other parity tests demand.
#[track_caller]
fn assert_same(actual: f32, expected: f32, context: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{context}: expected NaN, got {actual}");
    } else if expected.is_infinite() {
        assert_eq!(actual, expected, "{context}");
    } else {
        assert!(
            actual.is_finite(),
            "{context}: expected {expected}, got {actual}"
        );
        assert_close(actual, expected, 1e-5);
    }
}

#[test]
fn all_lengths_and_alignments_match_scalar() {
    // NaN around the slices: reading outside of them would change the result.
    for len in 0..=70 {
        for (offset_a, offset_b) in [(0, 0), (1, 0), (0, 3), (2, 1), (3, 3)] {
            let mut a = vec![f32::NAN; len + 8];
            let mut b = vec![f32::NAN; len + 8];
            a[offset_a..offset_a + len].copy_from_slice(&make_vector(len, 7));
            b[offset_b..offset_b + len].copy_from_slice(&make_vector(len, 8));
            let a = &a[offset_a..offset_a + len];
            let b = &b[offset_b..offset_b + len];
            for (name, function, reference) in DISTANCES {
                let context = format!("{name} len={len} offsets={offset_a},{offset_b}");
                assert_same(function(a, b), reference(a, b), &context);
            }
        }
    }
}

#[test]
fn every_element_counts_exactly_once() {
    for len in 1..=70 {
        for i in 0..len {
            let mut a = vec![0.0f32; len];
            let mut b = vec![0.0f32; len];
            a[i] = 3.0;
            b[i] = -5.0;
            let context = format!("len={len} i={i}");
            assert_eq!(dot_product(&a, &b), -15.0, "{context}");
            assert_eq!(euclidean_distance_sq(&a, &b), 64.0, "{context}");
            assert_eq!(manhattan_distance(&a, &b), 8.0, "{context}");
            assert_eq!(cosine_similarity(&a, &b), -1.0, "{context}");
        }
    }
}

#[test]
fn nan_and_infinity_match_scalar_at_every_position() {
    const INF: f32 = f32::INFINITY;
    // Only cases whose result does not depend on the order of summation.
    let cases = [
        (f32::NAN, 0.5),
        (0.5, f32::NAN),
        (INF, 0.5),
        (-INF, 0.5),
        (0.5, -INF),
        (INF, INF),
        (INF, -INF),
        (INF, 0.0),
        (f32::MAX, f32::MAX),
        (f32::MAX, -f32::MAX),
    ];
    for len in 1..=70 {
        for i in 0..len {
            let mut a = make_vector(len, 9);
            let mut b = make_vector(len, 10);
            for (x, y) in cases {
                a[i] = x;
                b[i] = y;
                for (name, function, reference) in DISTANCES {
                    let context = format!("{name} len={len} i={i} values={x},{y}");
                    assert_same(function(&a, &b), reference(&a, &b), &context);
                }
                for metric in [
                    DistanceMetric::Cosine,
                    DistanceMetric::EuclideanSq,
                    DistanceMetric::DotProduct,
                    DistanceMetric::Manhattan,
                ] {
                    assert!(metric.compute(&a, &b).is_finite(), "{metric} len={len}");
                }
            }
        }
    }
}

#[test]
fn opposite_infinities_give_nan() {
    for len in 2..=70 {
        for i in 1..len {
            let mut a = make_vector(len, 11);
            a[0] = f32::INFINITY;
            a[i] = f32::NEG_INFINITY;
            assert!(dot_product(&a, &vec![1.0; len]).is_nan(), "len={len} i={i}");
        }
    }
}

#[test]
fn denormals_are_not_flushed_to_zero() {
    for len in 0..=70usize {
        // Sums of denormals are exact, so the results must be identical.
        let tiny: Vec<f32> = (0..len).map(|i| f32::from_bits(i as u32 + 1)).collect();
        let expected = f32::from_bits((len * (len + 1) / 2) as u32);
        assert_eq!(dot_product(&tiny, &vec![1.0; len]), expected, "len={len}");
        assert_eq!(
            manhattan_distance(&tiny, &vec![0.0; len]),
            expected,
            "len={len}"
        );

        // 2^-70 is a normal number, but its square 2^-140 is not.
        let small = vec![f32::from_bits((127 - 70) << 23); len];
        let expected = f32::from_bits((len as u32) << (149 - 140));
        assert_eq!(dot_product(&small, &small), expected, "len={len}");
        assert_eq!(
            euclidean_distance_sq(&small, &vec![0.0; len]),
            expected,
            "len={len}"
        );

        assert_same(
            cosine_similarity(&small, &small),
            scalar_cosine(&small, &small),
            &format!("cosine_similarity len={len}"),
        );
    }
}

#[test]
fn hamming_all_lengths_and_alignments_match_scalar() {
    let bytes = |len: usize, seed: usize| -> Vec<u8> {
        (0..len)
            .map(|i| (i * (2 * seed + 31) + seed) as u8)
            .collect()
    };
    for len in (0..=140).chain([991, 992, 993, 1024, 4099]) {
        for (offset_a, offset_b) in [(0, 0), (1, 0), (0, 7), (15, 9)] {
            let a = bytes(len + 16, 3);
            let b = bytes(len + 16, 11);
            let a = &a[offset_a..offset_a + len];
            let b = &b[offset_b..offset_b + len];
            assert_eq!(
                hamming_distance(a, b),
                scalar_hamming(a, b),
                "len={len} offsets={offset_a},{offset_b}"
            );
        }
    }
    // Different lengths: only the common part counts.
    assert_eq!(hamming_distance(&[0xFF; 40], &[0; 33]), 33 * 8);
}

#[test]
fn hamming_counters_do_not_overflow() {
    // All bits differ, so counters fill as fast as possible: a byte overflows
    // after 32 additions, 16 bits after 8192.
    for len in [
        256, 496, 511, 512, 528, 992, 1008, 1023, 1024, 1025, 2047, 4096, 70_000, 300_001,
    ] {
        let d = hamming_distance(&vec![0xFF; len], &vec![0; len]);
        assert_eq!(d, 8 * len as u32, "len={len}");
    }
}

fn scalar_sq_euclidean<const N: usize>(query: &[f32; N], sq: &SQVec<N>) -> f32 {
    let d = scalar_euclidean_sq(query, &sq.dequantize());
    if d.is_nan() { f32::MAX } else { d }
}

fn scalar_sq_dot<const N: usize>(query: &[f32; N], sq: &SQVec<N>) -> f32 {
    let d = scalar_dot(query, &sq.dequantize());
    if d.is_nan() { 0.0 } else { d }
}

fn check_scalar_quantized<const N: usize>() {
    let vector: [f32; N] = make_vector(N, 12).try_into().unwrap();
    let mut query: [f32; N] = make_vector(N, 13).try_into().unwrap();
    let sq = quantize_scalar(&vector);

    let check = |query: &[f32; N], context: &str| {
        assert_same(
            sq_euclidean_distance_sq(query, &sq),
            scalar_sq_euclidean(query, &sq),
            &format!("sq_euclidean_distance_sq len={N} {context}"),
        );
        assert_same(
            sq_dot_product(query, &sq),
            scalar_sq_dot(query, &sq),
            &format!("sq_dot_product len={N} {context}"),
        );
    };
    check(&query, "finite");
    for i in 0..N {
        let original = query[i];
        for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            query[i] = special;
            check(&query, &format!("i={i} value={special}"));
        }
        query[i] = original;
    }

    // Dequantizing on the fly must give exactly what `dequantize` gives.
    assert_eq!(
        sq_euclidean_distance_sq(&sq.dequantize(), &sq),
        0.0,
        "len={N}"
    );
}

#[test]
fn scalar_quantized_matches_scalar() {
    macro_rules! check_lengths {
        ($($n:literal)*) => { $(check_scalar_quantized::<$n>();)* };
    }
    check_lengths!(
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32
        33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62
        63 64 65 66 67 68 69 70 384
    );
}

#[test]
fn scalar_quantized_uses_every_code() {
    // All 256 codes, with a scale of one: dequantized values are the codes.
    let sq = SQVec::<256> {
        min_val: 0.0,
        max_val: 255.0,
        codes: std::array::from_fn(|i| i as u8),
    };
    for i in 0..256 {
        let mut query = [0.0f32; 256];
        query[i] = 1.0;
        assert_eq!(sq_dot_product(&query, &sq), i as f32);
    }
}
