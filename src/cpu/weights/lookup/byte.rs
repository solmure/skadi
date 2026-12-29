//! Signed-byte lookup experiment. Reuse the FP32 bit-plane packing.
use super::*;

#[cfg(target_arch = "x86_64")]
mod avx2;

pub(super) fn vector_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

struct ByteTable {
    values: [[i8; 16]; 8],
    step: f32,
    sum: f32,
}

impl ByteTable {
    fn new(x: &[f32; 32]) -> Self {
        let fp = Table::new(x);
        let peak = fp
            .values
            .iter()
            .flatten()
            .fold(0_f32, |p, v| p.max(v.abs()));
        let mut values = [[0; 16]; 8];
        if peak > 0. {
            for (dst, src) in values.iter_mut().zip(fp.values) {
                for (i, v) in src.into_iter().enumerate() {
                    let q = (v / peak * 127.).round_ties_even() as i8;
                    dst[i] = q;
                    dst[i + 8] = -q;
                }
            }
        }
        // Entry zero represents minus half the group sum. Using the same
        // rounded code here cancels constant weights equal to the zero point.
        let sum = -2 * values.iter().map(|v| i32::from(v[0])).sum::<i32>();
        Self {
            values,
            step: peak / 127.,
            sum: sum as f32,
        }
    }
}

fn scalar_sums(b: &Block, t: &ByteTable) -> [i32; LANES] {
    std::array::from_fn(|lane| {
        let mut dot = 0;
        for (group, lut) in b.codes.iter().zip(&t.values) {
            for plane in 0..4 {
                let packed = group[plane / 2][lane];
                let code = (packed >> (4 * (plane % 2))) & 15;
                dot += i32::from(lut[code as usize]) << plane;
            }
        }
        dot
    })
}

fn scalar_row(row: &mut [f32], blocks: &[Block], tables: &[ByteTable]) {
    for (dst, chunk) in row.chunks_mut(LANES).zip(blocks.chunks_exact(tables.len())) {
        dst.fill(0.);
        for (b, t) in chunk.iter().zip(tables) {
            for (lane, (y, dot)) in dst.iter_mut().zip(scalar_sums(b, t)).enumerate() {
                *y += (dot as f32 + b.correction[lane] * t.sum) * t.step * b.scale[lane];
            }
        }
    }
}

fn check_sums(block: &Block, table: &ByteTable) {
    let reference = scalar_sums(block, table);
    assert!(reference.iter().all(|x| x.abs() <= 15240));
    #[cfg(target_arch = "x86_64")]
    if vector_available() {
        // SAFETY: AVX2 is available and the tile is a fixed-size array.
        assert_eq!(unsafe { avx2::sums(block, table) }, reference);
    }
}

pub(super) const TABLE_BYTES: usize = size_of::<ByteTable>();

pub(super) fn verify_first_row(m: &Matrix, x: &[f32], y: &[f32]) {
    let tables: Vec<_> = x[..m.width]
        .as_chunks::<32>()
        .0
        .iter()
        .map(ByteTable::new)
        .collect();
    for chunk in m.blocks.chunks_exact(tables.len()) {
        for (b, t) in chunk.iter().zip(&tables) {
            check_sums(b, t);
        }
    }
    let mut expected = vec![0.; m.cols];
    scalar_row(&mut expected, &m.blocks, &tables);
    assert!(
        expected == y[..m.cols],
        "Byte scalar and SIMD outputs differ"
    );
}

pub(super) fn project(m: &Matrix, x: &[f32]) -> (Vec<f32>, Duration) {
    assert!(x.len().is_multiple_of(m.width));
    let start = Instant::now();
    let tables: Vec<_> = x
        .as_chunks::<32>()
        .0
        .par_iter()
        .map(ByteTable::new)
        .collect();
    let setup = start.elapsed();
    let mut y = vec![0.; x.len() / m.width * m.cols];
    #[cfg(target_arch = "x86_64")]
    let vector = vector_available();
    y.par_chunks_exact_mut(m.cols)
        .zip(tables.par_chunks_exact(m.width / 32))
        .for_each(|(row, t)| {
            #[cfg(target_arch = "x86_64")]
            if vector {
                // SAFETY: AVX2 is available. The kernel handles a short final tile.
                unsafe { avx2::row(row, &m.blocks, t) };
                return;
            }
            scalar_row(row, &m.blocks, t);
        });
    (y, setup)
}

#[test]
fn rounded_tables_and_extreme_sums() {
    assert_eq!(ByteTable::new(&[0.; 32]).values, [[0; 16]; 8]);
    let x = std::array::from_fn(|i| (i as f32 - 16.) / 7.);
    let f = Table::new(&x);
    let t = ByteTable::new(&x);
    let mut changed = false;
    for (values, fp) in t.values.iter().zip(f.values) {
        for i in 0..8 {
            assert_eq!(values[i], -values[i + 8]);
            let err = (values[i] as f32 * t.step - fp[i]).abs();
            assert!(err <= 0.5001 * t.step);
            changed |= err > 0.;
        }
    }
    assert!(changed);
    let mut b = Block::default();
    b.scale.fill(1.);
    // All weights are 0 or 15. Alternate lanes to exercise both signs.
    for group in &mut b.codes {
        group.fill([0, 0x88, 0, 0x88, 0, 0x88, 0, 0x88]);
    }
    b.correction = [7.5, -7.5, 7.5, -7.5, 7.5, -7.5, 7.5, -7.5];
    let t = ByteTable::new(&[1.; 32]);
    check_sums(&b, &t);
    assert_eq!(
        scalar_sums(&b, &t),
        [-15240, 15240, -15240, 15240, -15240, 15240, -15240, 15240]
    );
    let mut out = [1.; 5];
    scalar_row(&mut out, std::slice::from_ref(&b), &[t]);
    assert_eq!(out, [0.; 5]);
    let m = Matrix {
        blocks: vec![b],
        width: 32,
        cols: 5,
    };
    assert_eq!(project(&m, &[1.; 32]).0, out);
}

#[test]
fn all_group_codes_match_integer_reference() {
    let t = ByteTable::new(&std::array::from_fn(|i| ((i * 13) % 31) as f32 - 16.));
    let mut b = Block::default();
    // All 65,536 groups, varied independently across lanes and both shuffle halves.
    for base in (0..=u16::MAX).step_by(LANES) {
        for (g, group) in b.codes.iter_mut().enumerate() {
            for lane in 0..LANES {
                let word = (base + lane as u16).rotate_left((2 * g) as u32);
                let [lo, hi] = codes(word);
                group[0][lane] = lo;
                group[1][lane] = hi;
            }
        }
        check_sums(&b, &t);
    }
}
