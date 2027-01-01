//! Two rows by two adjacent groups of eight columns. Keep the same K order.
use super::*;

#[target_feature(enable = "avx2")]
pub(in crate::cpu::weights::w4a8::columns) fn run(m: &Columns, tiles: &[Tile], out: &mut [f32]) {
    let k = tiles.len();
    let mut groups = m.groups.chunks_exact(2 * k);
    for (j, chunk) in groups.by_ref().enumerate() {
        let (left, right) = chunk.split_at(k);
        for (pair, rows) in out.chunks_mut(2 * m.cols).enumerate() {
            let acc = pair_product(left, right, tiles, pair);
            for (row, values) in rows.chunks_exact_mut(m.cols).zip(acc) {
                let dst = &mut row[j * 2 * COLS..];
                // A pair has at least nine real columns. Only the second
                // store can be short, even on a partial final group.
                let (first, rest) = dst.split_at_mut(COLS);
                // SAFETY: first has exactly eight elements.
                unsafe { _mm256_storeu_ps(first.as_mut_ptr(), values[0]) };
                if rest.len() >= COLS {
                    // SAFETY: the second group also has eight outputs.
                    unsafe { _mm256_storeu_ps(rest.as_mut_ptr(), values[1]) };
                } else {
                    let mut tail = [0.; COLS];
                    // SAFETY: the temporary holds a complete vector.
                    unsafe { _mm256_storeu_ps(tail.as_mut_ptr(), values[1]) };
                    rest.copy_from_slice(&tail[..rest.len()]);
                }
            }
        }
    }
    let last = groups.remainder();
    if !last.is_empty() {
        group::<false>(m.cols, m.groups.len() / k - 1, last, tiles, out);
    }
}

#[target_feature(enable = "avx2")]
fn pair_product(left: &[Group], right: &[Group], tiles: &[Tile], pair: usize) -> [[__m256; 2]; 2] {
    let mut acc = [[_mm256_setzero_ps(); 2]; 2];
    for ((a, b), tile) in left.iter().zip(right).zip(tiles) {
        let sums = dot_pair([a, b], tile, pair);
        for (j, g) in [a, b].into_iter().enumerate() {
            // SAFETY: each group holds eight scales.
            let scales = unsafe { _mm256_loadu_ps(g.scales.as_ptr()) };
            for (r, row) in acc.iter_mut().enumerate() {
                let step = _mm256_set1_ps(tile.steps[2 * pair + r]);
                let x = _mm256_mul_ps(_mm256_cvtepi32_ps(sums[r][j]), step);
                row[j] = _mm256_add_ps(row[j], _mm256_mul_ps(x, scales));
            }
        }
    }
    acc
}

#[inline]
#[target_feature(enable = "avx2")]
fn dot_pair(groups: [&Group; 2], t: &Tile, pair: usize) -> [[__m256i; 2]; 2] {
    let mut sums = [[_mm256_setzero_si256(); 2]; 2];
    let mask = _mm256_set1_epi8(15);
    let rows = &t.values.as_chunks::<2>().0[pair];
    for i in 0..4 {
        // Broadcast each four-byte input once, then use it for both groups.
        let mut inputs = [[_mm256_setzero_si256(); 2]; 2];
        for (dst, row) in inputs.iter_mut().zip(rows) {
            let parts = row.as_chunks::<4>().0;
            for (j, word) in dst.iter_mut().enumerate() {
                let bytes = parts[2 * i + j].map(i8::cast_unsigned);
                *word = _mm256_set1_epi32(i32::from_le_bytes(bytes));
            }
        }
        for (j, g) in groups.iter().enumerate() {
            // SAFETY: each four-byte group is present for all eight lanes.
            let packed = unsafe { _mm256_loadu_si256(g.weights[i].as_ptr().cast()) };
            let lo = _mm256_and_si256(packed, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
            for (row, [x, y]) in sums.iter_mut().zip(inputs) {
                let low = _mm256_maddubs_epi16(lo, x);
                let high = _mm256_maddubs_epi16(hi, y);
                // At most 8 signed pair sums per lane, bounded by 30,720.
                row[j] = _mm256_add_epi16(row[j], _mm256_add_epi16(low, high));
            }
        }
    }
    for (j, g) in groups.iter().enumerate() {
        // SAFETY: each group holds eight zero points.
        let zeros = unsafe { _mm256_loadu_si256(g.zeros.as_ptr().cast()) };
        for (r, row) in sums.iter_mut().enumerate() {
            let wide = _mm256_madd_epi16(row[j], _mm256_set1_epi16(1));
            let sum = _mm256_set1_epi32(t.sums[2 * pair + r]);
            row[j] = _mm256_sub_epi32(wide, _mm256_mullo_epi32(zeros, sum));
        }
    }
    sums
}

#[test]
fn two_groups_keep_distinct_zeros_and_extremes() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut t = Tile::default();
    t.values[0].fill(-128);
    t.values[1].fill(127);
    t.values[2] = std::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 });
    t.values[3] = std::array::from_fn(|i| (i * 37) as i8);
    t.sums = t.values.map(|v| v.into_iter().map(i32::from).sum());
    let mut a = Group::default();
    let mut b = Group::default();
    a.weights.fill([[255; 4]; COLS]);
    a.zeros = [0, 15, 11, 1, 8, 12, 6, 5];
    b.zeros = [15, 0, 3, 12, 4, 5, 9, 10];
    for byte in 0..=255u8 {
        b.weights = std::array::from_fn(|i| {
            std::array::from_fn(|lane| [byte.wrapping_add((i * 19 + lane * 37) as u8); 4])
        });
        for pair in 0..2 {
            // SAFETY: AVX2 checked above.
            let sums = unsafe { dot_pair([&a, &b], &t, pair) };
            for (r, row) in sums.iter().enumerate() {
                for (v, g) in row.iter().zip([&a, &b]) {
                    let mut got = [0i32; COLS];
                    // SAFETY: the destination holds exactly eight i32 lanes.
                    unsafe { _mm256_storeu_si256(got.as_mut_ptr().cast(), *v) };
                    assert_eq!(
                        got,
                        std::array::from_fn(|lane| g.scalar(&t.values[2 * pair + r], lane))
                    );
                }
            }
        }
    }
}
