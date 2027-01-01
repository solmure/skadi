//! Test-only FP32 GELU. Keep the export's cubic and final product in the
//! original order. Only replace tanh inside the bounded region.
use super::gelu;
use std::f32::consts::{LN_2, LOG2_E};

const LIMIT: f32 = 10.;
const COEFFS: [f32; 8] = [
    1. / 5040.,
    1. / 720.,
    1. / 120.,
    1. / 24.,
    1. / 6.,
    0.5,
    1.,
    1.,
];

pub(super) fn argument(x: f32) -> f32 {
    0.7978846 * x * (1. + 0.044715 * x * x)
}

pub(super) fn fallback(x: f32) -> bool {
    argument(x).abs() > LIMIT
}

pub(super) fn portable(x: f32) -> f32 {
    let z = argument(x);
    if z.abs() > LIMIT {
        return gelu(x);
    }
    // exp(-2|z|) = 2^-n * exp(r), with n in 0..=29.
    let a = 2. * z.abs();
    let n = (a * LOG2_E).round_ties_even();
    let r = n.mul_add(LN_2, -a);
    let mut p = COEFFS[0];
    for c in &COEFFS[1..] {
        p = p.mul_add(r, *c);
    }
    let e = p * f32::from_bits((127 - n as u32) << 23);
    let t = (1. - (2. * e) / (1. + e)).copysign(z);
    0.5 * x * (1. + t)
}

pub(in crate::cpu) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub(super) fn apply(x: &mut [f32], factor: &[f32]) {
    assert_eq!(x.len(), factor.len());
    #[cfg(target_arch = "x86_64")]
    if available() {
        let (rows, rest) = x.as_chunks_mut::<8>();
        let (factors, tail) = factor.as_chunks::<8>();
        // SAFETY: runtime detection covers both features, with full arrays for all loads.
        unsafe { run(rows, factors) };
        multiply(rest, tail);
        return;
    }
    multiply(x, factor);
}

fn multiply(x: &mut [f32], factor: &[f32]) {
    for (v, f) in x.iter_mut().zip(factor) {
        *v = portable(*v) * f;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn run(rows: &mut [[f32; 8]], factors: &[[f32; 8]]) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.);
    let sign = _mm256_set1_ps(-0.);
    let limit = _mm256_set1_ps(LIMIT);
    for (row, factor) in rows.iter_mut().zip(factors) {
        // SAFETY: each row and factor has exactly eight values. Unaligned access is allowed.
        let x = unsafe { _mm256_loadu_ps(row.as_ptr()) };
        let k = _mm256_mul_ps(_mm256_set1_ps(0.044715), x);
        let z = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_set1_ps(0.7978846), x),
            _mm256_add_ps(one, _mm256_mul_ps(k, x)),
        );
        let abs = _mm256_andnot_ps(sign, z);
        let mut outside = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(abs, limit));
        let bounded = _mm256_min_ps(abs, limit);
        let a = _mm256_add_ps(bounded, bounded);
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(a, _mm256_set1_ps(LOG2_E)),
        );
        let r = _mm256_fmsub_ps(n, _mm256_set1_ps(LN_2), a);
        let mut p = _mm256_set1_ps(COEFFS[0]);
        for &c in &COEFFS[1..] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        }
        let exponent = _mm256_sub_epi32(_mm256_set1_epi32(127), _mm256_cvttps_epi32(n));
        let e = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(exponent)));
        let magnitude = _mm256_sub_ps(
            one,
            _mm256_div_ps(_mm256_add_ps(e, e), _mm256_add_ps(one, e)),
        );
        let t = _mm256_or_ps(_mm256_andnot_ps(sign, magnitude), _mm256_and_ps(sign, z));
        let y = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5), x), _mm256_add_ps(one, t));
        // SAFETY: the slices above contain complete eight-element arrays.
        let f = unsafe { _mm256_loadu_ps(factor.as_ptr()) };
        let mut result = [0.; 8];
        unsafe { _mm256_storeu_ps(result.as_mut_ptr(), _mm256_mul_ps(y, f)) };
        while outside != 0 {
            let i = outside.trailing_zeros() as usize;
            result[i] = gelu(row[i]) * factor[i];
            outside &= outside - 1;
        }
        *row = result;
    }
}

#[test]
fn boundaries_and_grid() {
    let mut inputs: Vec<f32> = (-524288..=524288).map(|i| i as f32 / 65536.).collect();
    inputs.extend([
        -0.,
        0.,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
    ]);
    // Find the first positive input beyond each actual rounding transition.
    for boundary in 0..=29 {
        let beyond = |x| {
            if boundary == 29 {
                fallback(x)
            } else {
                (2. * argument(x) * LOG2_E).round_ties_even() > boundary as f32
            }
        };
        let (mut lo, mut hi) = (0_u32, 8f32.to_bits());
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if beyond(f32::from_bits(mid)) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        assert!(!beyond(f32::from_bits(lo)) && beyond(f32::from_bits(hi)));
        for bits in lo - 1..=hi + 1 {
            let x = f32::from_bits(bits);
            inputs.extend([x, -x]);
        }
    }
    // Keep the fallback boundary in a complete vector and exercise all tail lengths.
    inputs.push(0.);
    assert!(inputs.len().is_multiple_of(8));
    for tail in 0..8 {
        let mut x = inputs[inputs.len() - 8 - tail..].to_vec();
        let expected: Vec<_> = x.iter().map(|&v| (portable(v) * -0.75).to_bits()).collect();
        apply(&mut x, &vec![-0.75; 8 + tail]);
        assert_eq!(
            x.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            expected
        );
    }
    let mut output = inputs.clone();
    apply(&mut output, &vec![1.; inputs.len()]);
    let mut max = 0f32;
    for (&x, y) in inputs.iter().zip(output) {
        assert_eq!(portable(x).to_bits(), y.to_bits(), "input {x}");
        assert!(y.is_finite());
        if x == 0. || fallback(x) {
            assert_eq!(gelu(x).to_bits(), y.to_bits());
        }
        max = max.max((y - gelu(x)).abs());
    }
    println!(
        "{}",
        serde_json::json!({"avx2_fma":available(),"cases":inputs.len(),"max_abs":max})
    );
    assert!(max <= 1e-6);
}
