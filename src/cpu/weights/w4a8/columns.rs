//! W4A8 layout experiment. Each i32 lane owns one output column.
use super::*;

#[cfg(target_arch = "x86_64")]
mod avx2;
mod correction;
#[cfg(feature = "onnx")]
pub(in crate::cpu::weights) use correction::Paired;
#[cfg(feature = "retrieval")]
pub(in crate::cpu) mod trace;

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
        Self::pack_for::<false>(view, start, stride)
    }

    fn pack_for<const PAIRED: bool>(view: &View<'_>, start: usize, stride: usize) -> Self {
        let mut group = Self::default();
        for lane in 0..COLS {
            let i = start + lane * stride;
            let Some(q) = view.blocks.get(i) else { break };
            let zero = i32::from(view.zero(i));
            group.zeros[lane] = if PAIRED {
                let sum = q
                    .iter()
                    .map(|&v| i32::from(v & 15) + i32::from(v >> 4))
                    .sum::<i32>();
                // Each centered sum is in -480..=480.
                zero | ((sum - 32 * zero) << 16)
            } else {
                zero
            };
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
        self.centered(x, lane, 0)
    }

    fn centered(&self, x: &[i8; 32], lane: usize, offset: i32) -> i32 {
        let zero = self.zeros[lane] & 15;
        let mut sum = 0;
        for (group, values) in self.weights.iter().zip(x.as_chunks::<8>().0) {
            for (i, &byte) in group[lane].iter().enumerate() {
                sum += (i32::from(byte & 15) - zero) * (i32::from(values[i]) - offset);
                sum += (i32::from(byte >> 4) - zero) * (i32::from(values[i + 4]) - offset);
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
    pub(in crate::cpu::weights) fn pack(w: &Weights, p: &Packed) -> Self {
        Self::pack_for::<false>(w, p)
    }

    fn pack_for<const PAIRED: bool>(w: &Weights, p: &Packed) -> Self {
        let view = View::new(w, p);
        let k = p.width / 32;
        let groups = (0..p.rows.div_ceil(COLS) * k)
            .into_par_iter()
            .map(|i| Group::pack_for::<PAIRED>(&view, i / k * COLS * k + i % k, k))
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

    fn scalar_group(chunk: &[Group], tiles: &[Tile], r: usize, dst: &mut [f32]) {
        dst.fill(0.);
        for (g, t) in chunk.iter().zip(tiles) {
            for (lane, y) in dst.iter_mut().enumerate() {
                *y += g.scalar(&t.values[r], lane) as f32 * t.steps[r] * g.scales[lane];
            }
        }
    }

    fn scalar(&self, tiles: &[Tile], out: &mut [f32]) {
        for (r, row) in out.chunks_exact_mut(self.cols).enumerate() {
            for (dst, chunk) in row
                .chunks_mut(COLS)
                .zip(self.groups.chunks_exact(tiles.len()))
            {
                Self::scalar_group(chunk, tiles, r, dst);
            }
        }
    }

    fn scalar_reuse(&self, tiles: &[Tile], out: &mut [f32]) {
        let k = self.width / 32;
        for (j, chunk) in self.groups.chunks_exact(k).enumerate() {
            let end = ((j + 1) * COLS).min(self.cols);
            for (t, rows) in tiles.chunks_exact(k).zip(out.chunks_mut(ROWS * self.cols)) {
                for (r, row) in rows.chunks_exact_mut(self.cols).enumerate() {
                    Self::scalar_group(chunk, t, r, &mut row[j * COLS..end]);
                }
            }
        }
    }

    fn run(&self, tiles: &[Tile], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected and the kernel uses fixed-size loads.
            unsafe { avx2::run::<false>(self, tiles, out) };
            return;
        }
        self.scalar(tiles, out);
    }

    pub(crate) fn project(&self, x: &[f32]) -> (Vec<f32>, Duration) {
        let start = Instant::now();
        let tiles = convert(x, self.width, Scaling::Block);
        let setup = start.elapsed();
        (self.project_tiles(&tiles, x.len() / self.width), setup)
    }

    pub(crate) fn project_vector_input(&self, x: &[f32], audit: bool) -> (Vec<f32>, Duration) {
        let start = Instant::now();
        let tiles = conversion::vector(x, self.width);
        let setup = start.elapsed();
        if audit {
            conversion::verify(x, self.width, &tiles);
        }
        (self.project_tiles(&tiles, x.len() / self.width), setup)
    }

    pub(crate) fn project_wide(&self, x: &[f32]) -> (Vec<f32>, Duration) {
        let start = Instant::now();
        let tiles = conversion::vector(x, self.width);
        let setup = start.elapsed();
        let mut out = vec![0.; x.len() / self.width * self.cols];
        out.par_chunks_mut(ROWS * self.cols)
            .zip(tiles.par_chunks_exact(self.width / 32))
            .for_each(|(rows, t)| {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 detected, and each task owns up to four rows.
                    unsafe { avx2::run_wide(self, t, rows) };
                    return;
                }
                self.scalar(t, rows);
            });
        (out, setup)
    }

    pub(crate) fn partitioned<const REUSE: bool>(&self, x: &[f32]) -> (Vec<f32>, Duration) {
        let start = Instant::now();
        let tiles = conversion::vector(x, self.width);
        let setup = start.elapsed();
        let rows = x.len() / self.width;
        let mut out = vec![0.; rows * self.cols];
        let k = self.width / 32;
        // Split only between complete four-row tiles. The final task can
        // contain a short tile, whose unused rows have no output storage.
        let per_task = rows
            .div_ceil(ROWS)
            .div_ceil(rayon::current_num_threads())
            .max(1);
        out.par_chunks_mut(per_task * ROWS * self.cols)
            .zip(tiles.par_chunks(per_task * k))
            .for_each(|(dst, src)| {
                if REUSE {
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 was detected. The kernel uses fixed-size loads.
                        unsafe { avx2::reuse(self, src, dst) };
                        return;
                    }
                    self.scalar_reuse(src, dst);
                } else {
                    for (t, rows) in src.chunks_exact(k).zip(dst.chunks_mut(ROWS * self.cols)) {
                        self.run(t, rows);
                    }
                }
            });
        (out, setup)
    }

    fn project_tiles(&self, tiles: &[Tile], rows: usize) -> Vec<f32> {
        let mut out = vec![0.; rows * self.cols];
        out.par_chunks_mut(ROWS * self.cols)
            .zip(tiles.par_chunks_exact(self.width / 32))
            .for_each(|(rows, t)| self.run(t, rows));
        out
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
            let dots = unsafe { avx2::sums::<false>(&g, &tile) };
            for (r, row) in dots.iter().enumerate() {
                assert_eq!(*row, std::array::from_fn(|lane| expected[lane][r]));
            }
        }
    }
}

#[test]
fn both_tile_tails_match_original_layout() {
    let blocks: [[u8; 16]; 66] =
        std::array::from_fn(|i| std::array::from_fn(|j| (i * 23 + j * 47) as u8));
    let scales: [f32; 66] = std::array::from_fn(|i| (i as f32 - 11.) / 17.);
    let zeros: [u8; 33] = std::array::from_fn(|i| (i * 29 + 3) as u8);
    let x: Vec<_> = (0..21 * 64).map(|i| (i % 113) as f32 - 56.).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for cols in 1..=33 {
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
        for rows in (1..=7).chain([16, 17, 21]) {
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
            scalar.fill(f32::NAN);
            matrix.scalar_reuse(&tiles, &mut scalar);
            assert_eq!(expected, scalar);
            pool.install(|| {
                for result in [
                    matrix.project_wide(input).0,
                    matrix.partitioned::<false>(input).0,
                    matrix.partitioned::<true>(input).0,
                ] {
                    assert_eq!(expected.len(), result.len());
                    assert!(
                        expected
                            .iter()
                            .zip(result)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            });
        }
    }
}
