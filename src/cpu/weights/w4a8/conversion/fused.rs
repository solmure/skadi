//! Each worker fills complete four-row tiles directly from gate and up pairs.
use super::*;
use crate::cpu::backbone::gates::{Mode, pack_row};

pub(in crate::cpu::weights::w4a8) fn tiles(x: &[f32], simd: bool, audit: bool) -> Vec<Tile> {
    assert!(x.len().is_multiple_of(4096));
    let mut result = vec![Tile::default(); (x.len() / 4096).div_ceil(ROWS) * 64];
    result
        .par_chunks_exact_mut(64)
        .zip(x.par_chunks(ROWS * 4096))
        .for_each(|(dst, group)| {
            for (r, row) in group.as_chunks::<4096>().0.iter().enumerate() {
                pack_row(row, simd, audit, |j, bytes, correction, step| {
                    dst[j].values[r] = bytes;
                    dst[j].sums[r] = correction;
                    dst[j].steps[r] = step;
                });
            }
        });
    if audit {
        let mut ff = x.to_vec();
        Mode::Endpoints {
            simd: true,
            audit: None,
        }
        .feed_forward(&mut ff);
        let expected = minmax::tiles(&ff, 2048, true);
        assert_eq!(result.len(), expected.len());
        for (a, b) in result.iter().zip(expected) {
            assert_eq!(a.values, b.values);
            assert_eq!(a.sums, b.sums);
            assert_eq!(a.steps.map(f32::to_bits), b.steps.map(f32::to_bits));
        }
    }
    result
}

#[test]
fn short_tiles_include_zeros_ties_and_signed_extremes() {
    let mut x = vec![10.; 4096 * 5];
    for (r, row) in x.as_chunks_mut::<4096>().0.iter_mut().enumerate() {
        for (j, block) in row[2048..].as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let value = [0., 1., -1., f32::from_bits(1), f32::MAX / 16.][(r + j) % 5];
            block.fill(value);
            if j % 2 == 1 {
                block[1] = -value;
            }
            block[0] = 0.;
        }
    }
    for rows in [1, 3, 4, 5] {
        for simd in [false, true] {
            tiles(&x[..4096 * rows], simd, true);
        }
    }
}
