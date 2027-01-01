//! AVX2 comparisons for the signed intervals. Recompute selected lanes in FP32.
use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
pub(super) fn select(input: &Block, factor: &Block, out: &mut Block) -> Masks {
    run::<false>(input, factor, out).masks
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn run<const PACK: bool>(
    input: &Block,
    factor: &Block,
    out: &mut Block,
) -> fused::Packed {
    let sign = _mm256_set1_ps(-0.);
    let zero = _mm256_setzero_ps();
    let mut lo = [zero; 4];
    let mut hi = [zero; 4];
    let mut floor = zero;
    let mut ceiling = zero;
    for i in 0..4 {
        // SAFETY: each array holds four complete groups of eight floats.
        let f = unsafe { _mm256_loadu_ps(factor.as_ptr().add(i * 8)) };
        let p = unsafe { _mm256_loadu_ps(out.as_ptr().add(i * 8)) };
        let error = _mm256_add_ps(
            _mm256_mul_ps(_mm256_andnot_ps(sign, f), _mm256_set1_ps(MARGIN)),
            _mm256_mul_ps(_mm256_andnot_ps(sign, p), _mm256_set1_ps(ROUNDING)),
        );
        let radius = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_NEQ_OQ>(f, zero),
            _mm256_max_ps(error, _mm256_set1_ps(f32::MIN_POSITIVE)),
        );
        lo[i] = _mm256_max_ps(_mm256_sub_ps(p, radius), _mm256_set1_ps(f32::MIN));
        hi[i] = _mm256_min_ps(_mm256_add_ps(p, radius), _mm256_set1_ps(f32::MAX));
        floor = _mm256_max_ps(floor, lo[i]);
        ceiling = _mm256_min_ps(ceiling, hi[i]);
    }
    // A zero bound cannot extend the range beyond the implicit zero.
    // Use the smallest positive subnormal so we keep every nonzero tie.
    floor = _mm256_max_ps(floor, _mm256_permute2f128_ps::<1>(floor, floor));
    floor = _mm256_max_ps(floor, _mm256_permute_ps::<0x4e>(floor));
    floor = _mm256_max_ps(floor, _mm256_permute_ps::<0xb1>(floor));
    floor = _mm256_max_ps(floor, _mm256_set1_ps(f32::from_bits(1)));
    ceiling = _mm256_min_ps(ceiling, _mm256_permute2f128_ps::<1>(ceiling, ceiling));
    ceiling = _mm256_min_ps(ceiling, _mm256_permute_ps::<0x4e>(ceiling));
    ceiling = _mm256_min_ps(ceiling, _mm256_permute_ps::<0xb1>(ceiling));
    ceiling = _mm256_min_ps(ceiling, _mm256_set1_ps(-f32::from_bits(1)));
    let mut peaks = 0_u32;
    for i in 0..4 {
        let left = _mm256_cmp_ps::<_CMP_LE_OQ>(lo[i], ceiling);
        let right = _mm256_cmp_ps::<_CMP_GE_OQ>(hi[i], floor);
        peaks |= (_mm256_movemask_ps(_mm256_or_ps(left, right)) as u32) << (8 * i);
    }
    let mut todo = peaks;
    let (mut min, mut max) = (0_f32, 0_f32);
    while todo != 0 {
        let i = todo.trailing_zeros() as usize;
        out[i] = gelu(input[i]) * factor[i];
        min = min.min(out[i]);
        max = max.max(out[i]);
        todo &= todo - 1;
    }
    let (z, step) = minmax_parameters(min, max);
    let mut differing = 0_u32;
    let mut codes = [_mm256_setzero_si256(); 4];
    if step > 0. {
        // Compare the codes before adding their common integer zero point.
        let lower = _mm256_set1_ps(-f32::from(z));
        let upper = _mm256_set1_ps(255. - f32::from(z));
        let scale = _mm256_set1_ps(step);
        let rounded = |v| {
            let q = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_div_ps(v, scale),
            );
            _mm256_min_ps(upper, _mm256_max_ps(lower, q))
        };
        for i in 0..4 {
            let low = rounded(lo[i]);
            let changed = _mm256_cmp_ps::<_CMP_NEQ_OQ>(low, rounded(hi[i]));
            differing |= (_mm256_movemask_ps(changed) as u32) << (8 * i);
            if PACK {
                codes[i] = _mm256_cvttps_epi32(low);
            }
        }
    }
    let rounding = differing & !peaks;
    repair(input, factor, out, rounding);
    let mut bytes = [0; 32];
    let mut sum = 0;
    if PACK {
        let shift = _mm256_set1_epi16(i16::from(z) - 128);
        let pair = |a, b| _mm256_add_epi16(_mm256_packs_epi32(a, b), shift);
        let [a, b, c, d] = codes;
        let packed = _mm256_packs_epi16(pair(a, b), pair(c, d));
        sum = crate::cpu::weights::store_packed(&mut bytes, packed);
        // Equal codes already cover the whole interval, including repaired
        // extrema. Only ambiguous codes need a scalar replacement and sum delta.
        while differing != 0 {
            let i = differing.trailing_zeros() as usize;
            let code = (minmax_code(out[i], z, step) ^ 128).cast_signed();
            sum += i32::from(code) - i32::from(bytes[i]);
            bytes[i] = code;
            differing &= differing - 1;
        }
    }
    fused::Packed {
        masks: Masks { peaks, rounding },
        bytes,
        correction: fused::correction(sum, z),
        step,
    }
}
