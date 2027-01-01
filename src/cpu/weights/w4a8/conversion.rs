//! Alternate input conversion for the grouped W4A8 experiment.
use super::*;

#[cfg(feature = "retrieval")]
pub(super) mod fused;
#[cfg(feature = "retrieval")]
pub(super) mod minmax;

pub(super) fn vector(x: &[f32], width: usize) -> Vec<Tile> {
    vector_for::<false>(x, width)
}

pub(super) fn vector_for<const PAIRED: bool>(x: &[f32], width: usize) -> Vec<Tile> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        assert!(width > 0 && width.is_multiple_of(32) && x.len().is_multiple_of(width));
        let k = width / 32;
        let mut tiles = vec![Tile::default(); (x.len() / width).div_ceil(ROWS) * k];
        tiles
            .par_chunks_exact_mut(k)
            .zip(x.par_chunks(ROWS * width))
            .for_each(|(dst, src)| {
                // SAFETY: AVX2 was detected before launching these workers.
                unsafe { fill::<PAIRED>(dst, src, width) }
            });
        return tiles;
    }
    let mut tiles = convert(x, width, Scaling::Block);
    if PAIRED {
        for t in &mut tiles {
            t.sums = t.sums.map(|s| s & 0xffff);
        }
    }
    tiles
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill<const PAIRED: bool>(dst: &mut [Tile], src: &[f32], width: usize) {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_ps(-0.);
    let range = _mm256_set1_ps(127.);
    for (r, row) in src.chunks_exact(width).enumerate() {
        for (t, block) in dst.iter_mut().zip(row.as_chunks::<32>().0) {
            let values: [_; 4] = std::array::from_fn(|i| {
                // SAFETY: four loads of eight floats cover this block exactly.
                unsafe { _mm256_loadu_ps(block.as_ptr().add(8 * i)) }
            });
            let mut m = _mm256_setzero_ps();
            for v in values {
                m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v));
            }
            m = _mm256_max_ps(m, _mm256_permute2f128_ps::<1>(m, m));
            m = _mm256_max_ps(m, _mm256_permute_ps::<0x4e>(m));
            m = _mm256_max_ps(m, _mm256_permute_ps::<0xb1>(m));
            let peak = _mm_cvtss_f32(_mm256_castps256_ps128(m));
            if peak == 0. {
                continue;
            }
            t.steps[r] = peak / 127.;
            let [a, b, c, d] = values.map(|v| {
                let scaled = _mm256_mul_ps(_mm256_div_ps(v, m), range);
                _mm256_cvttps_epi32(_mm256_round_ps::<
                    { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                >(scaled))
            });
            // Both pack instructions work on 128-bit halves independently.
            // Interleave the low and high four-byte groups to restore input order.
            let packed = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
            let sum = store(&mut t.values[r], packed);
            // Keep a signed low word and a zero high word even for negative sums.
            t.sums[r] = if PAIRED { sum & 0xffff } else { sum };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(in crate::cpu) fn store(dst: &mut [i8; 32], packed: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let bytes = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    // SAFETY: the destination holds exactly 32 consecutive bytes.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), bytes) };
    // Signed pair sums range from -256 to 254, so no saturation is possible.
    let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), packed);
    let sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    let four = _mm_add_epi32(
        _mm256_castsi256_si128(sums),
        _mm256_extracti128_si256::<1>(sums),
    );
    let two = _mm_hadd_epi32(four, four);
    _mm_cvtsi128_si32(_mm_hadd_epi32(two, two))
}

pub(super) fn verify(x: &[f32], width: usize, actual: &[Tile]) {
    let expected = convert(x, width, Scaling::Block);
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.values, b.values);
        assert_eq!(a.steps.map(f32::to_bits), b.steps.map(f32::to_bits));
        assert_eq!(a.sums, b.sums);
    }
}

#[test]
fn block_order_ties_extremes_and_partial_tiles() {
    let mut input = Vec::new();
    for row in 0..7 {
        for peak in [0., f32::from_bits(1), f32::MIN_POSITIVE, 127., f32::MAX] {
            let mut block: [f32; 32] = std::array::from_fn(|i| {
                let v = (i as f32 - 16.5) / 127. * peak;
                match row % 3 {
                    0 => v,
                    1 => v.next_up(),
                    _ => v.next_down(),
                }
            });
            if peak == 0. {
                block.fill(-0.);
            }
            block[(row * 7) % 32] = if row % 2 == 0 { peak } else { -peak };
            input.extend(block);
        }
        verify(&input, 160, &vector(&input, 160));
    }
    for peak in [127., -127.] {
        verify(&[peak; 32], 32, &vector(&[peak; 32], 32));
    }
}
