use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
fn dot(g: &Group, t: &Tile) -> [__m256i; ROWS] {
    let mut sums = [_mm256_setzero_si256(); ROWS];
    let mask = _mm256_set1_epi8(15);
    for (i, group) in g.weights.iter().enumerate() {
        // SAFETY: eight contiguous four-byte groups.
        let packed = unsafe { _mm256_loadu_si256(group.as_ptr().cast()) };
        let lo = _mm256_and_si256(packed, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
        for (dst, values) in sums.iter_mut().zip(&t.values) {
            let parts = values.as_chunks::<4>().0;
            let (a, b) = (parts[2 * i], parts[2 * i + 1]);
            let left = _mm256_maddubs_epi16(
                lo,
                _mm256_set1_epi32(i32::from_le_bytes(a.map(i8::cast_unsigned))),
            );
            let right = _mm256_maddubs_epi16(
                hi,
                _mm256_set1_epi32(i32::from_le_bytes(b.map(i8::cast_unsigned))),
            );
            // Eight pair sums per lane, bounded by 8*2*15*128 = 30720.
            *dst = _mm256_add_epi16(*dst, _mm256_add_epi16(left, right));
        }
    }
    // SAFETY: one i32 zero point per column.
    let zeros = unsafe { _mm256_loadu_si256(g.zeros.as_ptr().cast()) };
    for (sum, &s) in sums.iter_mut().zip(&t.sums) {
        let wide = _mm256_madd_epi16(*sum, _mm256_set1_epi16(1));
        *sum = _mm256_sub_epi32(wide, _mm256_mullo_epi32(zeros, _mm256_set1_epi32(s)));
    }
    sums
}

#[target_feature(enable = "avx2")]
pub(super) fn sums(g: &Group, t: &Tile) -> [[i32; COLS]; ROWS] {
    let mut out = [[0; COLS]; ROWS];
    for (dst, v) in out.iter_mut().zip(dot(g, t)) {
        // SAFETY: eight i32 values fit the destination.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), v) };
    }
    out
}

#[target_feature(enable = "avx2")]
pub(super) fn run(m: &Columns, tiles: &[Tile], out: &mut [f32]) {
    for (j, chunk) in m.groups.chunks_exact(tiles.len()).enumerate() {
        let mut acc = [_mm256_setzero_ps(); ROWS];
        for (g, t) in chunk.iter().zip(tiles) {
            let dots = dot(g, t);
            // SAFETY: one f32 scale per column.
            let scales = unsafe { _mm256_loadu_ps(g.scales.as_ptr()) };
            for ((dst, sum), &step) in acc.iter_mut().zip(dots).zip(&t.steps) {
                let x = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(step));
                *dst = _mm256_add_ps(*dst, _mm256_mul_ps(x, scales));
            }
        }
        for (row, v) in out.chunks_exact_mut(m.cols).zip(acc) {
            let dst = &mut row[j * COLS..];
            if dst.len() >= COLS {
                // SAFETY: the row has room for eight f32 values.
                unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) };
            } else {
                let mut tail = [0.; COLS];
                // SAFETY: use a full temporary before copying the valid prefix.
                unsafe { _mm256_storeu_ps(tail.as_mut_ptr(), v) };
                dst.copy_from_slice(&tail[..dst.len()]);
            }
        }
    }
}
