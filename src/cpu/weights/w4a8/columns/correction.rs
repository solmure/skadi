//! Two signed words per correction. Only the test harness creates this layout.
use super::*;

pub(in crate::cpu::weights) struct Paired(Columns);

impl Paired {
    #[cfg(feature = "retrieval")]
    pub(in crate::cpu::weights) fn fused_down(
        &self,
        x: &[f32],
        simd: bool,
        audit: bool,
    ) -> (Vec<f32>, Duration) {
        assert_eq!(self.0.width, 2048);
        let start = Instant::now();
        let tiles = conversion::fused::tiles(x, simd, audit);
        let setup = start.elapsed();
        (self.apply(&tiles, x.len() / 4096), setup)
    }

    #[cfg(feature = "onnx")]
    pub(in crate::cpu::weights) fn pack(w: &Weights, p: &Packed) -> Self {
        Self(Columns::pack_for::<true>(w, p))
    }

    #[cfg(feature = "onnx")]
    pub(in crate::cpu::weights) fn bytes(&self) -> usize {
        self.0.bytes()
    }

    #[cfg(feature = "onnx")]
    pub(in crate::cpu::weights) fn project(
        &self,
        x: &[f32],
        audit: Option<&Columns>,
    ) -> (Vec<f32>, Duration) {
        let start = Instant::now();
        let tiles = conversion::vector_for::<true>(x, self.0.width);
        let setup = start.elapsed();
        if let Some(control) = audit {
            self.check(control, x, &tiles);
        }
        (self.apply(&tiles, x.len() / self.0.width), setup)
    }

    #[cfg(feature = "retrieval")]
    pub(in crate::cpu::weights) fn minmax(&self, x: &[f32], audit: bool) -> (Vec<f32>, Duration) {
        let start = Instant::now();
        let tiles = conversion::minmax::tiles(x, self.0.width, audit);
        let setup = start.elapsed();
        if audit {
            // Untimed. Check every lane against direct centered multiplication.
            tiles.par_chunks_exact(self.0.width / 32).for_each(|row| {
                for (g, t) in self.0.groups.iter().zip(row.iter().cycle()) {
                    for (r, sums) in dots::<true>(g, t).iter().enumerate() {
                        for (lane, &sum) in sums.iter().enumerate() {
                            assert_eq!(sum, g.centered(&t.values[r], lane, t.sums[r] >> 16));
                        }
                    }
                }
            });
        }
        (self.apply(&tiles, x.len() / self.0.width), setup)
    }

    fn apply(&self, tiles: &[Tile], rows: usize) -> Vec<f32> {
        let m = &self.0;
        let mut out = vec![0.; rows * m.cols];
        out.par_chunks_mut(ROWS * m.cols)
            .zip(tiles.par_chunks_exact(m.width / 32))
            .for_each(|(dst, t)| {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 detected, same fixed loads and tails as the control.
                    unsafe { avx2::run::<true>(m, t, dst) };
                    return;
                }
                self.scalar(t, dst);
            });
        out
    }

    fn scalar(&self, tiles: &[Tile], dst: &mut [f32]) {
        for (r, row) in dst.chunks_exact_mut(self.0.cols).enumerate() {
            for (y, groups) in row
                .chunks_mut(COLS)
                .zip(self.0.groups.chunks_exact(tiles.len()))
            {
                y.fill(0.);
                for (g, t) in groups.iter().zip(tiles) {
                    for (lane, v) in y.iter_mut().enumerate() {
                        let dot = g.centered(&t.values[r], lane, t.sums[r] >> 16);
                        *v += dot as f32 * t.steps[r] * g.scales[lane];
                    }
                }
            }
        }
    }

    // Untimed. Compare every dot before rescaling or accumulation across blocks.
    #[cfg(feature = "onnx")]
    fn check(&self, control: &Columns, x: &[f32], tiles: &[Tile]) {
        let base = conversion::vector(x, control.width);
        assert_eq!(size_of_val(base.as_slice()), size_of_val(tiles));
        assert_eq!(control.bytes(), self.bytes());
        let k = control.width / 32;
        tiles
            .par_chunks_exact(k)
            .zip(base.par_chunks_exact(k))
            .for_each(|(new, old)| {
                for (a, b) in new.iter().zip(old) {
                    assert_eq!(a.values, b.values);
                    assert_eq!(a.steps.map(f32::to_bits), b.steps.map(f32::to_bits));
                    assert_eq!(a.sums, b.sums.map(|s| s & 0xffff));
                }
                for ((a, b), (t, u)) in self
                    .0
                    .groups
                    .iter()
                    .zip(&control.groups)
                    .zip(new.iter().zip(old).cycle())
                {
                    assert_eq!(dots::<true>(a, t), dots::<false>(b, u));
                }
            });
    }
}

fn dots<const PAIRED: bool>(g: &Group, t: &Tile) -> [[i32; COLS]; ROWS] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and all inputs are complete tiles.
        return unsafe { avx2::sums::<PAIRED>(g, t) };
    }
    std::array::from_fn(|r| {
        let offset = if PAIRED { t.sums[r] >> 16 } else { 0 };
        std::array::from_fn(|lane| g.centered(&t.values[r], lane, offset))
    })
}

#[test]
fn all_zero_points_match_original_nibbles() {
    let mut t = Tile::default();
    t.values[0].fill(-128);
    t.values[1].fill(127);
    t.values[2] = std::array::from_fn(|i| (i * 73) as i8);
    let blocks: [[u8; 16]; COLS] = std::array::from_fn(|lane| match lane {
        0 => [0; 16],
        1 => [255; 16],
        _ => std::array::from_fn(|i| (i * 23 + lane * 7) as u8),
    });
    for z in 0..16 {
        let view = View {
            blocks: &blocks,
            zeros: &[z * 17; 4],
            scales: &[1.; COLS],
            cols: COLS,
        };
        let group = Group::pack_for::<true>(&view, 0, 1);
        for d in -128..=127 {
            t.sums = t
                .values
                .map(|x| (x.into_iter().map(i32::from).sum::<i32>() & 0xffff) | (d << 16));
            for (r, row) in dots::<true>(&group, &t).iter().enumerate() {
                for (lane, &dot) in row.iter().enumerate() {
                    let expected = blocks[lane]
                        .iter()
                        .flat_map(|&v| [v & 15, v >> 4])
                        .zip(t.values[r])
                        .map(|(w, a)| (i32::from(w) - i32::from(z)) * (i32::from(a) - d))
                        .sum::<i32>();
                    assert_eq!(dot, expected);
                    assert_eq!(group.centered(&t.values[r], lane, d), expected);
                }
            }
        }
    }
}

#[test]
fn partial_rows_and_columns_with_offsets() {
    let blocks: [[u8; 16]; 18] = std::array::from_fn(|i| [i as u8 * 13; 16]);
    let view = View {
        blocks: &blocks,
        zeros: &[0x93; 9],
        scales: &[0.25; 18],
        cols: 9,
    };
    let m = Paired(Columns {
        groups: (0..4)
            .map(|i| Group::pack_for::<true>(&view, i / 2 * 16 + i % 2, 2))
            .collect(),
        width: 64,
        cols: 9,
    });
    let x: Vec<_> = (0..5 * 64).map(|i| (i % 67) as f32 - 35.).collect();
    let mut tiles = conversion::vector_for::<true>(&x, 64);
    for t in &mut tiles {
        for (s, d) in t.sums.iter_mut().zip([-128, 0, 3, 127]) {
            assert_eq!(*s >> 16, 0);
            *s |= d << 16;
        }
    }
    let mut expected = vec![0.; 45];
    for (dst, t) in expected.chunks_mut(36).zip(tiles.as_chunks::<2>().0) {
        m.scalar(t, dst);
    }
    assert_eq!(m.apply(&tiles, 5), expected);
}
