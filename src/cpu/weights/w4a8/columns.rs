//! W4A8 layout experiment. Each i32 lane owns one output column.
use super::*;

#[cfg(target_arch = "x86_64")]
mod avx2;

const COLS: usize = 8;

#[derive(Default)]
struct Group {
    // Four groups of eight inputs per column. Store inputs 0..4 in the
    // low nibbles and inputs 4..8 in the high nibbles of the same bytes.
    weights: [[[u8; 4]; COLS]; 4],
    zeros: [i32; COLS],
    scales: [f32; COLS],
}

impl Group {
    fn pack(view: &View<'_>, start: usize, stride: usize) -> Self {
        let mut group = Self::default();
        for lane in 0..COLS {
            let i = start + lane * stride;
            let Some(q) = view.blocks.get(i) else { break };
            group.zeros[lane] = i32::from(view.zero(i));
            group.scales[lane] = view.scales[i];
            for (dst, &[a, b, c, d]) in group.weights.iter_mut().zip(q.as_chunks::<4>().0) {
                dst[lane] = [
                    (a & 15) | (c << 4),
                    (a >> 4) | (c & 0xf0),
                    (b & 15) | (d << 4),
                    (b >> 4) | (d & 0xf0),
                ];
            }
        }
        group
    }

    fn scalar(&self, x: &[i8; 32], lane: usize) -> i32 {
        let mut sum = 0;
        for (group, values) in self.weights.iter().zip(x.as_chunks::<8>().0) {
            for (i, &byte) in group[lane].iter().enumerate() {
                sum += (i32::from(byte & 15) - self.zeros[lane]) * i32::from(values[i]);
                sum += (i32::from(byte >> 4) - self.zeros[lane]) * i32::from(values[i + 4]);
            }
        }
        sum
    }
}

pub(crate) struct Columns {
    groups: Vec<Group>,
    width: usize,
    cols: usize,
}

impl Columns {
    pub(crate) fn pack(w: &Weights, p: &Packed) -> Self {
        let view = View::new(w, p);
        let k = p.width / 32;
        let groups = (0..p.rows.div_ceil(COLS) * k)
            .into_par_iter()
            .map(|i| Group::pack(&view, i / k * COLS * k + i % k, k))
            .collect();
        Self {
            groups,
            width: p.width,
            cols: p.rows,
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        size_of_val(self.groups.as_slice())
    }

    fn scalar(&self, tiles: &[Tile], out: &mut [f32]) {
        for (r, row) in out.chunks_exact_mut(self.cols).enumerate() {
            for (dst, chunk) in row
                .chunks_mut(COLS)
                .zip(self.groups.chunks_exact(tiles.len()))
            {
                dst.fill(0.);
                for (g, t) in chunk.iter().zip(tiles) {
                    for (lane, y) in dst.iter_mut().enumerate() {
                        *y += g.scalar(&t.values[r], lane) as f32 * t.steps[r] * g.scales[lane];
                    }
                }
            }
        }
    }

    fn run(&self, tiles: &[Tile], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected and the kernel uses fixed-size loads.
            unsafe { avx2::run(self, tiles, out) };
            return;
        }
        self.scalar(tiles, out);
    }

    pub(crate) fn project(&self, x: &[f32]) -> (Vec<f32>, Duration) {
        let start = Instant::now();
        let tiles = convert(x, self.width, Scaling::Block);
        let setup = start.elapsed();
        let mut out = vec![0.; x.len() / self.width * self.cols];
        out.par_chunks_mut(ROWS * self.cols)
            .zip(tiles.par_chunks_exact(self.width / 32))
            .for_each(|(rows, t)| self.run(t, rows));
        (out, setup)
    }
}

#[test]
fn packed_sums_and_extremes() {
    let mut tile = Tile::default();
    tile.values[0].fill(-128);
    tile.values[1].fill(127);
    tile.values[2] = std::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 });
    tile.values[3] = std::array::from_fn(|i| (i * 37) as i8);
    tile.sums = tile.values.map(|v| v.into_iter().map(i32::from).sum());
    for byte in 0..=255u8 {
        let blocks: [[_; 16]; COLS] = std::array::from_fn(|lane| {
            std::array::from_fn(|i| match lane {
                0 => 255,
                1 => 0,
                2 => byte,
                _ => byte.wrapping_add((i * 29 + lane * 17) as u8),
            })
        });
        let zeros = [0xf0, byte, byte.rotate_left(4), 0xa3];
        let view = View {
            blocks: &blocks,
            zeros: &zeros,
            scales: &[1.; COLS],
            cols: COLS,
        };
        let g = Group::pack(&view, 0, 1);
        let expected: [[_; ROWS]; COLS] =
            std::array::from_fn(|lane| scalar_dot(&blocks[lane], view.zero(lane), &tile));
        assert_eq!((expected[0][0], expected[1][0]), (-61440, 61440));
        for (lane, dots) in expected.iter().enumerate() {
            for (r, &dot) in dots.iter().enumerate() {
                assert_eq!(g.scalar(&tile.values[r], lane), dot);
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected above.
            let dots = unsafe { avx2::sums(&g, &tile) };
            for (r, row) in dots.iter().enumerate() {
                assert_eq!(*row, std::array::from_fn(|lane| expected[lane][r]));
            }
        }
    }
}

#[test]
fn both_tile_tails_match_original_layout() {
    let blocks: [[u8; 16]; 30] =
        std::array::from_fn(|i| std::array::from_fn(|j| (i * 23 + j * 47) as u8));
    let scales: [f32; 30] = std::array::from_fn(|i| (i as f32 - 11.) / 17.);
    let zeros: [u8; 15] = std::array::from_fn(|i| (i * 29 + 3) as u8);
    let x: Vec<_> = (0..7 * 64).map(|i| (i % 113) as f32 - 56.).collect();
    for cols in 1..=15 {
        let view = View {
            blocks: &blocks[..2 * cols],
            scales: &scales[..2 * cols],
            zeros: &zeros[..cols],
            cols,
        };
        let matrix = Columns {
            groups: (0..cols.div_ceil(COLS) * 2)
                .map(|i| Group::pack(&view, i / 2 * COLS * 2 + i % 2, 2))
                .collect(),
            width: 64,
            cols,
        };
        for rows in 1..=7 {
            let input = &x[..64 * rows];
            let tiles = convert(input, 64, Scaling::Block);
            let mut expected = vec![0.; rows * cols];
            let mut scalar = vec![0.; rows * cols];
            for ((a, b), t) in expected
                .chunks_mut(ROWS * cols)
                .zip(scalar.chunks_mut(ROWS * cols))
                .zip(tiles.as_chunks::<2>().0)
            {
                view.scalar(t, a);
                matrix.scalar(t, b);
            }
            assert_eq!(expected, scalar);
            assert_eq!(expected, matrix.project(input).0);
        }
    }
}
