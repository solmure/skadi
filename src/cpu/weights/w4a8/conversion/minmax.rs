//! Asymmetric activations in the existing four-row correction tiles.
use super::*;
use crate::cpu::weights::lookup::rounding::asymmetric::encode;

fn scalar(block: &[f32; 32], tile: &mut Tile, row: usize) {
    let (codes, zero, step) = encode(block);
    let values = codes.map(|q| (q ^ 128).cast_signed());
    let sum = values.into_iter().map(i32::from).sum::<i32>();
    tile.values[row] = values;
    tile.steps[row] = step;
    tile.sums[row] = (sum & 0xffff) | ((i32::from(zero) - 128) << 16);
}

pub(in crate::cpu::weights::w4a8) fn tiles(x: &[f32], width: usize, audit: bool) -> Vec<Tile> {
    assert!(width > 0 && width.is_multiple_of(32) && x.len().is_multiple_of(width));
    let k = width / 32;
    let mut result = vec![Tile::default(); (x.len() / width).div_ceil(ROWS) * k];
    result
        .par_chunks_exact_mut(k)
        .zip(x.par_chunks(ROWS * width))
        .for_each(|(dst, src)| {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected, each input row contains k complete blocks.
                unsafe { fill(dst, src, width) };
                return;
            }
            for (r, row) in src.chunks_exact(width).enumerate() {
                for (t, block) in dst.iter_mut().zip(row.as_chunks::<32>().0) {
                    scalar(block, t, r);
                }
            }
        });
    if audit {
        for (i, row) in x.chunks_exact(width).enumerate() {
            for (j, block) in row.as_chunks::<32>().0.iter().enumerate() {
                let actual = &result[i / ROWS * k + j];
                let r = i % ROWS;
                let mut expected = Tile::default();
                scalar(block, &mut expected, 0);
                assert_eq!(actual.values[r], expected.values[0]);
                assert_eq!(actual.steps[r].to_bits(), expected.steps[0].to_bits());
                assert_eq!(actual.sums[r], expected.sums[0]);
            }
        }
    }
    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fill(dst: &mut [Tile], src: &[f32], width: usize) {
    use std::arch::x86_64::*;
    for (r, row) in src.chunks_exact(width).enumerate() {
        for (t, block) in dst.iter_mut().zip(row.as_chunks::<32>().0) {
            let values: [_; 4] = std::array::from_fn(|i| {
                // SAFETY: four unaligned loads of eight floats cover this block.
                unsafe { _mm256_loadu_ps(block.as_ptr().add(8 * i)) }
            });
            let mut lo = _mm256_setzero_ps();
            let mut hi = _mm256_setzero_ps();
            for v in values {
                lo = _mm256_min_ps(lo, v);
                hi = _mm256_max_ps(hi, v);
            }
            lo = _mm256_min_ps(lo, _mm256_permute2f128_ps::<1>(lo, lo));
            hi = _mm256_max_ps(hi, _mm256_permute2f128_ps::<1>(hi, hi));
            lo = _mm256_min_ps(lo, _mm256_permute_ps::<0x4e>(lo));
            hi = _mm256_max_ps(hi, _mm256_permute_ps::<0x4e>(hi));
            lo = _mm256_min_ps(lo, _mm256_permute_ps::<0xb1>(lo));
            hi = _mm256_max_ps(hi, _mm256_permute_ps::<0xb1>(hi));
            let min = _mm_cvtss_f32(_mm256_castps256_ps128(lo));
            let max = _mm_cvtss_f32(_mm256_castps256_ps128(hi));
            let step = (max - min) / 255.;
            if !step.is_normal() {
                // Preserve the reference behavior for zero, subnormal and overflowing spans.
                scalar(block, t, r);
                continue;
            }
            let [a, b, c, d] = values.map(|v| {
                let scaled = _mm256_div_ps(v, _mm256_set1_ps(step));
                _mm256_cvttps_epi32(_mm256_round_ps::<
                    { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                >(scaled))
            });
            // Round before shifting. Saturating signed byte packing clamps the
            // shifted codes to [-128, 127], equivalent to [0, 255] before recentering.
            let offset = (-min / step).round_ties_even().clamp(0., 255.) as i32 - 128;
            let shift = _mm256_set1_epi16(offset as i16);
            let packed = _mm256_packs_epi16(
                _mm256_add_epi16(_mm256_packs_epi32(a, b), shift),
                _mm256_add_epi16(_mm256_packs_epi32(c, d), shift),
            );
            let sum = store(&mut t.values[r], packed);
            t.steps[r] = step;
            t.sums[r] = (sum & 0xffff) | (offset << 16);
        }
    }
}

#[test]
fn exact_ranges_ties_and_partial_tiles() {
    let mut x = Vec::new();
    for i in 0..7 {
        for (lo, hi) in [
            (0., 0.),
            (-255., 0.),
            (0., 255.),
            (-1.5, 253.5),
            (-254.5, 0.5),
            (-f32::MAX, f32::MAX),
            (0., f32::from_bits(1)),
            (-f32::MIN_POSITIVE, 0.),
        ] {
            let mut block: [f32; 32] =
                std::array::from_fn(|j| ((j as f32 - 15.5) * (i + 1) as f32).clamp(lo, hi));
            block[i] = lo;
            block[31 - i] = hi;
            x.extend(block);
        }
        let out = tiles(&x, 8 * 32, true);
        assert_eq!(out.len(), (i + 1).div_ceil(ROWS) * 8);
        assert_eq!(out[0].values[0], [-128; 32]);
        assert_eq!(out[0].sums[0] >> 16, -128);
    }
}
