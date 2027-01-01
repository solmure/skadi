use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
fn maximum(v: __m256) -> __m256 {
    let m = _mm256_max_ps(v, _mm256_permute2f128_ps::<0x01>(v, v));
    let m = _mm256_max_ps(m, _mm256_permute_ps::<0x4e>(m));
    _mm256_max_ps(m, _mm256_permute_ps::<0xb1>(m))
}

#[target_feature(enable = "avx2,fma")]
fn rounded(v: __m256, peak: __m256) -> __m256 {
    let scaled = _mm256_mul_ps(_mm256_div_ps(v, peak), _mm256_set1_ps(127.));
    _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(scaled)
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn correct(input: &Block, factor: &Block, out: &mut Block) -> Masks {
    let zero = _mm256_setzero_ps();
    let sign = _mm256_set1_ps(-0.);
    let mut lo = [zero; 4];
    let mut hi = [zero; 4];
    let mut lower = zero;
    for i in 0..4 {
        // SAFETY: these four unaligned loads per array cover exactly 32 values.
        let f = unsafe { _mm256_loadu_ps(factor.as_ptr().add(i * 8)) };
        let p = unsafe { _mm256_loadu_ps(out.as_ptr().add(i * 8)) };
        let a = _mm256_andnot_ps(sign, p);
        let b = _mm256_andnot_ps(sign, f);
        let error = _mm256_add_ps(
            _mm256_mul_ps(b, _mm256_set1_ps(MARGIN)),
            _mm256_mul_ps(a, _mm256_set1_ps(ROUNDING)),
        );
        let radius = _mm256_max_ps(error, _mm256_set1_ps(f32::MIN_POSITIVE));
        lo[i] = _mm256_max_ps(zero, _mm256_sub_ps(a, radius));
        hi[i] = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_NEQ_OQ>(b, zero),
            _mm256_min_ps(_mm256_add_ps(a, radius), _mm256_set1_ps(f32::MAX)),
        );
        lower = _mm256_max_ps(lower, lo[i]);
    }
    // A zero multiplier cannot set a nonzero peak. Exclude these lanes
    // even when all intervals contain zero.
    let cutoff = _mm256_max_ps(maximum(lower), _mm256_set1_ps(f32::MIN_POSITIVE));
    let mut peaks = 0u32;
    for (i, &upper) in hi.iter().enumerate() {
        let keep = _mm256_cmp_ps::<_CMP_GE_OQ>(upper, cutoff);
        peaks |= (_mm256_movemask_ps(keep) as u32) << (8 * i);
    }
    let peak = repair(input, factor, out, peaks);
    let mut rounding = 0u32;
    if peak > 0. {
        let peak = _mm256_set1_ps(peak);
        for i in 0..4 {
            let different =
                _mm256_cmp_ps::<_CMP_NEQ_OQ>(rounded(lo[i], peak), rounded(hi[i], peak));
            rounding |= (_mm256_movemask_ps(different) as u32) << (8 * i);
        }
        rounding &= !peaks;
        repair(input, factor, out, rounding);
    }
    Masks { peaks, rounding }
}
