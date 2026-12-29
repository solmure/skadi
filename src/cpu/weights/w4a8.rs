//! Test-only direct multiplication on the original EG2 Q4 blocks.
use super::*;
use std::time::{Duration, Instant};

#[cfg(target_arch = "x86_64")]
mod avx2;
mod columns;
pub(super) use columns::Columns;

const ROWS: usize = 4;

#[derive(Clone, Copy, Debug)]
pub(super) enum Scaling {
    Block,
    Token,
}

#[derive(Clone, Default)]
struct Tile {
    values: [[i8; 32]; ROWS],
    sums: [i32; ROWS],
    steps: [f32; ROWS],
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0_f32, |m, v| m.max(v.abs()))
}

fn convert(x: &[f32], width: usize, scaling: Scaling) -> Vec<Tile> {
    assert!(width > 0 && width.is_multiple_of(32) && x.len().is_multiple_of(width));
    let k = width / 32;
    let mut tiles = vec![Tile::default(); (x.len() / width).div_ceil(ROWS) * k];
    tiles
        .par_chunks_exact_mut(k)
        .zip(x.par_chunks(ROWS * width))
        .for_each(|(tiles, group)| {
            for (r, row) in group.chunks_exact(width).enumerate() {
                let shared = match scaling {
                    Scaling::Block => None,
                    Scaling::Token => Some(peak(row)),
                };
                for (t, block) in tiles.iter_mut().zip(row.as_chunks::<32>().0) {
                    let max = shared.unwrap_or_else(|| peak(block));
                    if max == 0. {
                        continue;
                    }
                    t.steps[r] = max / 127.;
                    let mut sum = 0;
                    for (q, v) in t.values[r].iter_mut().zip(block) {
                        *q = (v / max * 127.).round_ties_even() as i8;
                        sum += i32::from(*q);
                    }
                    t.sums[r] = sum;
                }
            }
        });
    tiles
}

// Subtract the zero point per weight here. The vector path instead
// corrects the entire dot product using a precomputed activation sum.
fn scalar_dot(q: &[u8; 16], zero: u8, t: &Tile) -> [i32; ROWS] {
    std::array::from_fn(|r| {
        let mut sum = 0;
        for (&byte, &[a, b]) in q.iter().zip(t.values[r].as_chunks::<2>().0) {
            sum += (i32::from(byte & 15) - i32::from(zero)) * i32::from(a);
            sum += (i32::from(byte >> 4) - i32::from(zero)) * i32::from(b);
        }
        sum
    })
}

struct View<'a> {
    blocks: &'a [[u8; 16]],
    scales: &'a [f32],
    zeros: &'a [u8],
    cols: usize,
}

impl<'a> View<'a> {
    fn new(w: &'a Weights, p: &Packed) -> Self {
        assert_eq!(w.bits, 4);
        let (blocks, tail) = w.data[p.data.clone()].as_chunks::<16>();
        assert!(tail.is_empty() && blocks.len() == p.rows * (p.width / 32));
        Self {
            blocks,
            scales: w.floats(&p.scale),
            zeros: &w.data[p.zeros.clone()],
            cols: p.rows,
        }
    }

    fn zero(&self, i: usize) -> u8 {
        (self.zeros[i / 2] >> (4 * (i % 2))) & 15
    }

    fn scalar(&self, tiles: &[Tile], out: &mut [f32]) {
        let k = tiles.len();
        for col in 0..self.cols {
            let mut acc = [0.; ROWS];
            for (j, t) in tiles.iter().enumerate() {
                let i = col * k + j;
                let dots = scalar_dot(&self.blocks[i], self.zero(i), t);
                for r in 0..ROWS {
                    acc[r] += dots[r] as f32 * t.steps[r] * self.scales[i];
                }
            }
            for (row, value) in out.chunks_exact_mut(self.cols).zip(acc) {
                row[col] = value;
            }
        }
    }

    fn run(&self, tiles: &[Tile], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection above. All loads use fixed-size arrays.
            unsafe { avx2::run(self, tiles, out) };
            return;
        }
        self.scalar(tiles, out)
    }
}

pub(super) fn project(
    w: &Weights,
    p: &Packed,
    x: &[f32],
    scaling: Scaling,
) -> (Vec<f32>, Duration) {
    let start = Instant::now();
    let tiles = convert(x, p.width, scaling);
    let setup = start.elapsed();
    let view = View::new(w, p);
    let mut out = vec![0.; (x.len() / p.width) * p.rows];
    out.par_chunks_mut(ROWS * p.rows)
        .zip(tiles.par_chunks_exact(p.width / 32))
        .for_each(|(rows, t)| view.run(t, rows));
    (out, setup)
}

fn check_dot(q: &[u8; 16], z: u8, t: &Tile) {
    let expected = scalar_dot(q, z, t);
    assert!(expected.iter().all(|v| v.abs() <= 61440));
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime detection above. Each argument is a full block.
        assert_eq!(unsafe { avx2::sums(q, z, t) }, expected);
    }
}

pub(super) fn verify(w: &Weights, p: &Packed, x: &[f32], scaling: Scaling, y: &[f32]) {
    let view = View::new(w, p);
    let x = &x[..x.len().min(ROWS * p.width)];
    let tiles = convert(x, p.width, scaling);
    for (i, q) in view.blocks.iter().enumerate() {
        check_dot(q, view.zero(i), &tiles[i % tiles.len()]);
    }
    let mut expected = vec![0.; x.len() / p.width * p.rows];
    view.scalar(&tiles, &mut expected);
    assert!(expected == y[..expected.len()], "W4A8 scalar mismatch");
}

#[test]
fn integer_extremes_and_zero_points() {
    let mut t = Tile::default();
    t.values[0].fill(-128);
    t.values[1].fill(127);
    t.values[2] = std::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 });
    t.values[3] = std::array::from_fn(|i| (i as i8) - 17);
    t.sums = t.values.map(|v| v.into_iter().map(i32::from).sum());
    assert_eq!(scalar_dot(&[255; 16], 0, &t)[0], -61440);
    assert_eq!(scalar_dot(&[0; 16], 15, &t)[0], 61440);
    for z in 0..=15 {
        let q = [z * 17; 16];
        assert_eq!(scalar_dot(&q, z, &t), [0; ROWS]);
        for byte in 0..=255u8 {
            check_dot(&[byte; 16], z, &t);
            check_dot(
                &std::array::from_fn(|i| byte.wrapping_add(29u8.wrapping_mul(i as u8))),
                z,
                &t,
            );
        }
    }
}

#[test]
fn scales_zero_rows_and_partial_tiles() {
    let mut x = vec![0.; 64 * 7];
    x[0] = 127.;
    x[1] = 2.5;
    x[2] = -3.5;
    x[32] = 1.;
    let block = convert(&x, 64, Scaling::Block);
    let token = convert(&x, 64, Scaling::Token);
    assert_eq!(&block[0].values[0][..3], &[127, 2, -4]);
    assert_eq!(block[1].values[0][0], 127);
    assert_eq!(token[1].values[0][0], 1);
    assert_eq!(block[0].values[1], [0; 32]);
    assert_eq!(block[0].steps[1], 0.);
    let blocks = [
        [0xff; 16], [0; 16], [0x45; 16], [0x12; 16], [0x77; 16], [0xaa; 16],
    ];
    let view = View {
        blocks: &blocks,
        scales: &[1., -0.5, 0., 2., 1., 1.],
        zeros: &[0xf0, 0x58, 0xa7],
        cols: 3,
    };
    for (i, v) in x[128..].iter_mut().enumerate() {
        *v = (i % 97) as f32 - 42.;
    }
    for scaling in [Scaling::Block, Scaling::Token] {
        for n in 1..=7 {
            let tiles = convert(&x[..64 * n], 64, scaling);
            let mut out = vec![f32::NAN; n * 3];
            let mut reference = out.clone();
            for ((dst, expected), t) in out
                .chunks_mut(ROWS * 3)
                .zip(reference.chunks_mut(ROWS * 3))
                .zip(tiles.as_chunks::<2>().0)
            {
                view.run(t, dst);
                view.scalar(t, expected);
            }
            assert_eq!(out, reference);
            assert!(out.as_chunks::<3>().0.iter().all(|r| r[2] == 0.));
        }
    }
}
