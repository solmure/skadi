use super::*;
use std::arch::x86_64::*;

type Selected = [(__m256i, __m256i); 4];

// Each 128-bit half has its own table of 16 signed values. The lower
// eight bytes index planes 0 and 1, the upper eight index planes 2 and 3.
#[target_feature(enable = "avx2")]
fn select(b: &Block, t: &ByteTable) -> Selected {
    let mask = _mm256_set1_epi8(15);
    let mut selected = [(_mm256_setzero_si256(), _mm256_setzero_si256()); 4];
    for ((dst, groups), tables) in selected
        .iter_mut()
        .zip(b.codes.as_chunks::<2>().0)
        .zip(t.values.as_chunks::<2>().0)
    {
        // SAFETY: both fixed-size pairs are 32 contiguous bytes. No alignment needed.
        let idx = unsafe { _mm256_loadu_si256(groups.as_ptr().cast()) };
        let values = unsafe { _mm256_loadu_si256(tables.as_ptr().cast()) };
        let lo = _mm256_and_si256(idx, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(idx), mask);
        *dst = (
            _mm256_shuffle_epi8(values, lo),
            _mm256_shuffle_epi8(values, hi),
        );
    }
    selected
}

#[target_feature(enable = "avx2")]
fn reduce(selected: Selected) -> __m256i {
    // Pair magnitudes <= 3*127 and 12*127. The full sum fits i16
    // because 8 * 15 * 127 = 15240, even when all signs agree.
    let mut sum = _mm256_setzero_si256();
    for (lo, hi) in selected {
        let a = _mm256_maddubs_epi16(_mm256_set1_epi16(0x0201), _mm256_unpacklo_epi8(lo, hi));
        let b = _mm256_maddubs_epi16(_mm256_set1_epi16(0x0804), _mm256_unpackhi_epi8(lo, hi));
        sum = _mm256_add_epi16(sum, _mm256_add_epi16(a, b));
    }
    let joined = _mm_add_epi16(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256::<1>(sum),
    );
    _mm256_cvtepi16_epi32(joined)
}

#[target_feature(enable = "avx2")]
pub(super) fn sums(b: &Block, t: &ByteTable) -> [i32; LANES] {
    let mut out = [0; LANES];
    // SAFETY: the array holds exactly eight i32 values.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), reduce(select(b, t))) };
    out
}

#[target_feature(enable = "avx2")]
fn scale(dot: __m256i, b: &Block, t: &ByteTable) -> __m256 {
    // SAFETY: the metadata arrays both hold eight contiguous f32 values.
    let correction = unsafe { _mm256_loadu_ps(b.correction.as_ptr()) };
    let scale = unsafe { _mm256_loadu_ps(b.scale.as_ptr()) };
    let offset = _mm256_mul_ps(correction, _mm256_set1_ps(t.sum));
    let corrected = _mm256_add_ps(_mm256_cvtepi32_ps(dot), offset);
    _mm256_mul_ps(_mm256_mul_ps(corrected, _mm256_set1_ps(t.step)), scale)
}

#[target_feature(enable = "avx2")]
fn write(dst: &mut [f32], v: __m256) {
    let mut values = [0.; LANES];
    // SAFETY: use an eight-element temporary even on the last partial tile.
    unsafe { _mm256_storeu_ps(values.as_mut_ptr(), v) };
    dst.copy_from_slice(&values[..dst.len()]);
}

#[target_feature(enable = "avx2")]
pub(super) fn row(row: &mut [f32], blocks: &[Block], tables: &[ByteTable]) {
    for (dst, chunk) in row.chunks_mut(LANES).zip(blocks.chunks_exact(tables.len())) {
        let mut acc = _mm256_setzero_ps();
        for (b, t) in chunk.iter().zip(tables) {
            let dot = reduce(select(b, t));
            acc = _mm256_add_ps(acc, scale(dot, b, t));
        }
        write(dst, acc);
    }
}

#[test]
#[ignore = "requires AVX2, release build and pinned Q4 backbone"]
fn q4_byte_stages() -> Result<()> {
    ensure!(!cfg!(debug_assertions) && vector_available());
    let root = std::env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let w = Weights::open(Path::new(&root), "q4", "model")?;
    let m = Matrix::pack(&w, &w.matrices[3]);
    ensure!((m.width, m.cols) == (512, 4096));
    let x: [f32; 512] = std::array::from_fn(|i| ((i * 37 + i / 41) % 257) as f32 / 117. - 1.);
    let tables: Vec<_> = x.as_chunks::<32>().0.iter().map(ByteTable::new).collect();
    let mut expected = vec![0.; m.cols];
    scalar_row(&mut expected, &m.blocks, &tables);
    // SAFETY: the runtime check above requires AVX2.
    unsafe { replay(&m, &tables, &expected) };
    Ok(())
}

// Materializing intermediates changes memory traffic. Never add these
// times together to estimate the fused kernel's cost.
#[target_feature(enable = "avx2")]
fn replay(m: &Matrix, tables: &[ByteTable], expected: &[f32]) {
    use std::hint::black_box;
    let k = tables.len();
    let zero = _mm256_setzero_si256();
    let mut selected = vec![[(zero, zero); 4]; m.blocks.len()];
    let mut dots = vec![zero; m.blocks.len()];
    let mut tiles = vec![_mm256_setzero_ps(); m.cols / LANES];
    let mut out = vec![0.; m.cols];
    let mut samples = vec![];
    for pass in 0..5 {
        let start = Instant::now();
        for (chunk, blocks) in selected.chunks_exact_mut(k).zip(m.blocks.chunks_exact(k)) {
            for ((v, b), t) in chunk.iter_mut().zip(blocks).zip(tables) {
                *v = select(b, t);
            }
        }
        let input = black_box(&selected);
        let a = Instant::now();
        for (v, &s) in dots.iter_mut().zip(input) {
            *v = reduce(s);
        }
        let input = black_box(&dots);
        let b = Instant::now();
        for ((tile, chunk), blocks) in tiles
            .iter_mut()
            .zip(input.chunks_exact(k))
            .zip(m.blocks.chunks_exact(k))
        {
            let mut sum = _mm256_setzero_ps();
            for ((&dot, block), t) in chunk.iter().zip(blocks).zip(tables) {
                sum = _mm256_add_ps(sum, scale(dot, block, t));
            }
            *tile = sum;
        }
        let input = black_box(&tiles);
        let c = Instant::now();
        for (dst, &tile) in out.as_chunks_mut::<LANES>().0.iter_mut().zip(input) {
            write(dst, tile);
        }
        black_box(&out);
        let end = Instant::now();
        assert!(out == expected);
        if pass > 0 {
            samples.push(
                serde_json::json!({"select_ns":(a-start).as_nanos(),"reduce_ns":(b-a).as_nanos(),
                "scale_ns":(c-b).as_nanos(),"write_ns":(end-c).as_nanos()}),
            );
        }
    }
    println!(
        "{}",
        serde_json::json!({"index":3,"rows":1,"blocks":m.blocks.len(),"samples":samples})
    );
}
