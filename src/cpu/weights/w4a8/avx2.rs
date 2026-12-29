use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
fn dot(q: &[u8; 16], zero: u8, t: &Tile) -> __m128i {
    // Expand adjacent low/high nibbles in their original K order.
    // SAFETY: q holds exactly 16 contiguous bytes.
    let raw = _mm256_cvtepu8_epi16(unsafe { _mm_loadu_si128(q.as_ptr().cast()) });
    let weights = _mm256_and_si256(
        _mm256_or_si256(raw, _mm256_slli_epi16::<4>(raw)),
        _mm256_set1_epi16(0x0f0f),
    );
    let mut dots = [_mm256_setzero_si256(); ROWS];
    for (dst, row) in dots.iter_mut().zip(&t.values) {
        // SAFETY: each row has 32 signed bytes. The largest pair sum
        // magnitude is 2*15*128=3840, below the i16 saturation limit.
        let a = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
        let pairs = _mm256_maddubs_epi16(weights, a);
        *dst = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }
    // Horizontal adds operate on each 128-bit half independently.
    // After two folds each half holds one partial sum per input row.
    let a = _mm256_hadd_epi32(dots[0], dots[1]);
    let b = _mm256_hadd_epi32(dots[2], dots[3]);
    let halves = _mm256_hadd_epi32(a, b);
    let sum = _mm_add_epi32(
        _mm256_castsi256_si128(halves),
        _mm256_extracti128_si256::<1>(halves),
    );
    // SAFETY: four complete i32 sums.
    let sums = unsafe { _mm_loadu_si128(t.sums.as_ptr().cast()) };
    _mm_sub_epi32(sum, _mm_mullo_epi32(sums, _mm_set1_epi32(i32::from(zero))))
}

#[target_feature(enable = "avx2")]
pub(super) fn sums(q: &[u8; 16], zero: u8, t: &Tile) -> [i32; ROWS] {
    let mut dst = [0; ROWS];
    // SAFETY: four i32 lanes fit the destination.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), dot(q, zero, t)) };
    dst
}

#[target_feature(enable = "avx2")]
pub(super) fn run(view: &View<'_>, tiles: &[Tile], out: &mut [f32]) {
    let k = tiles.len();
    for (col, (blocks, scales)) in view
        .blocks
        .chunks_exact(k)
        .zip(view.scales.chunks_exact(k))
        .enumerate()
    {
        let mut acc = _mm_setzero_ps();
        for (j, ((q, &scale), t)) in blocks.iter().zip(scales).zip(tiles).enumerate() {
            let sums = dot(q, view.zero(col * k + j), t);
            // SAFETY: steps contains one f32 per input row.
            let steps = unsafe { _mm_loadu_ps(t.steps.as_ptr()) };
            let scaled = _mm_mul_ps(_mm_cvtepi32_ps(sums), steps);
            acc = _mm_add_ps(acc, _mm_mul_ps(scaled, _mm_set1_ps(scale)));
        }
        let mut lanes = [0.; ROWS];
        // SAFETY: the temporary has four lanes even on a short final tile.
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), acc) };
        for (row, value) in out.chunks_exact_mut(view.cols).zip(lanes) {
            row[col] = value;
        }
    }
}
