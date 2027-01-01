//! Experimental Q4 multiply. No change to the model format or inference dispatch.
//! See docs/q4-research.md for the FP32 and byte adaptations of T-MAC.
use super::*;
use std::time::{Duration, Instant};

mod byte;
#[cfg(feature = "onnx")]
mod requests;
#[cfg(feature = "retrieval")]
pub(super) mod rounding;
mod study;

const LANES: usize = 8;

// Eight groups of four inputs per EG2 block. Each mask selects a signed
// half-sum. Complementary masks have opposite signs, so store only 0..7.
struct Table {
    values: [[f32; 8]; 8],
    sum: f32,
}

impl Table {
    fn new(x: &[f32; 32]) -> Self {
        let values = std::array::from_fn(|i| {
            let [a, b, c, d] = x.as_chunks::<4>().0[i];
            let base = -0.5 * (a + b + c + d);
            let ab = base + a + b;
            [
                base,
                base + a,
                base + b,
                ab,
                base + c,
                base + a + c,
                base + b + c,
                ab + c,
            ]
        });
        Self {
            values,
            sum: x.iter().sum(),
        }
    }
}

// Transpose four consecutive Q4 weights into four 4-bit lookup codes.
// The high bit of each code negates the result of the low three bits.
fn codes(word: u16) -> [u8; 2] {
    let mut bytes = [0; 2];
    for bit in 0..4 {
        let mut mask = 0;
        for i in 0..4 {
            mask |= (((word >> (4 * i + bit)) & 1) as u8) << i;
        }
        let code = if mask < 8 { mask } else { mask ^ 7 };
        bytes[bit / 2] |= code << (4 * (bit % 2));
    }
    bytes
}

#[derive(Default)]
struct Block {
    codes: [[[u8; LANES]; 2]; 8],
    scale: [f32; LANES],
    correction: [f32; LANES],
}

pub(super) struct Matrix {
    blocks: Vec<Block>,
    width: usize,
    cols: usize,
}

#[cfg(feature = "onnx")]
pub(super) enum Experiment {
    #[cfg(feature = "retrieval")]
    RoundedPanel,
    #[cfg(feature = "retrieval")]
    Rounding(Box<rounding::Probe>),
    Byte(Vec<Matrix>),
    Direct(w4a8::Scaling),
    Columns(Vec<w4a8::Columns>),
    VectorInput(Vec<w4a8::Columns>, bool),
    Paired(Vec<w4a8::Paired>, Option<Vec<w4a8::Columns>>),
    #[cfg(feature = "retrieval")]
    MinMax(Vec<w4a8::Paired>, bool),
}

#[cfg(feature = "onnx")]
pub(super) fn pack_all<T: Send>(
    pool: &rayon::ThreadPool,
    w: &Weights,
    pack: fn(&Weights, &Packed) -> T,
) -> Vec<T> {
    pool.install(|| w.matrices.iter().map(|p| pack(w, p)).collect())
}

#[cfg(feature = "onnx")]
impl Experiment {
    pub(super) fn project(&self, w: &Weights, index: usize, x: &[f32]) -> Vec<f32> {
        match self {
            #[cfg(feature = "retrieval")]
            Self::Rounding(probe) => probe.project(w, index, x),
            #[cfg(feature = "retrieval")]
            Self::RoundedPanel => {
                let p = &w.matrices[index];
                assert!((1..=PANEL_ROWS).contains(&(x.len() / p.width)));
                w.short_linear(p, &w4a8::rounded_input(x, p.width))
            }
            Self::Byte(matrices) => byte::project(&matrices[index], x).0,
            Self::Direct(scaling) => w4a8::project(w, &w.matrices[index], x, *scaling).0,
            #[cfg(feature = "retrieval")]
            Self::MinMax(matrices, audit) => {
                let (output, setup) = match &w.gates {
                    Some(crate::cpu::backbone::gates::Mode::Fused { simd, audit })
                        if index % 6 == 4 =>
                    {
                        matrices[index].fused_down(x, *simd, *audit)
                    }
                    _ => matrices[index].minmax(x, *audit),
                };
                if let Some(log) = w.profile.as_ref().and_then(|p| p.conversion.as_ref()) {
                    log.lock().unwrap().push((index, setup));
                }
                output
            }
            Self::Paired(matrices, audit) => {
                let (output, setup) = matrices[index].project(x, audit.as_ref().map(|a| &a[index]));
                if let Some(log) = w.profile.as_ref().and_then(|p| p.conversion.as_ref()) {
                    log.lock().unwrap().push((index, setup));
                }
                output
            }
            Self::Columns(matrices) | Self::VectorInput(matrices, _) => {
                #[cfg(feature = "retrieval")]
                if let Some(crate::cpu::backbone::gates::Mode::Trace(trace)) = &w.gates
                    && index > 0
                    && matches!(index % 6, 0 | 4)
                {
                    return trace.project(&matrices[index], index, x);
                }
                let (output, setup) = if let Self::VectorInput(_, audit) = self {
                    matrices[index].project_vector_input(x, *audit)
                } else {
                    matrices[index].project(x)
                };
                if let Some(log) = w.profile.as_ref().and_then(|p| p.conversion.as_ref()) {
                    log.lock().unwrap().push((index, setup));
                }
                output
            }
        }
    }
}

impl Matrix {
    fn pack(w: &Weights, p: &Packed) -> Self {
        assert_eq!(w.bits, 4);
        let data = &w.data[p.data.clone()];
        let zeros = &w.data[p.zeros.clone()];
        let scales = w.floats(&p.scale);
        let k = p.width / 32;
        let blocks = (0..p.rows.div_ceil(LANES) * k)
            .into_par_iter()
            .map(|index| {
                let mut b = Block::default();
                let start = index / k * LANES;
                for lane in 0..LANES.min(p.rows - start) {
                    let i = (start + lane) * k + index % k;
                    b.scale[lane] = scales[i];
                    let zero = (zeros[i / 2] >> (4 * (i % 2))) & 15;
                    // The four bit planes represent q - (1+2+4+8)/2.
                    b.correction[lane] = 7.5 - f32::from(zero);
                    let pairs = data[16 * i..16 * (i + 1)].as_chunks::<2>().0;
                    for (group, &pair) in b.codes.iter_mut().zip(pairs) {
                        let [lo, hi] = codes(u16::from_le_bytes(pair));
                        group[0][lane] = lo;
                        group[1][lane] = hi;
                    }
                }
                b
            })
            .collect();
        Self {
            blocks,
            width: p.width,
            cols: p.rows,
        }
    }

    fn project(&self, x: &[f32], vector: bool) -> (Vec<f32>, Duration) {
        assert!(x.len().is_multiple_of(self.width));
        let start = Instant::now();
        let tables: Vec<_> = x.as_chunks::<32>().0.par_iter().map(Table::new).collect();
        let setup = start.elapsed();
        let mut y = vec![0.; x.len() / self.width * self.cols];
        let k = self.width / 32;
        #[cfg(target_arch = "x86_64")]
        let vector = vector && std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let _ = vector;
        y.par_chunks_exact_mut(self.cols)
            .zip(tables.par_chunks_exact(k))
            .for_each(|(row, t)| {
                #[cfg(target_arch = "x86_64")]
                if vector {
                    // SAFETY: AVX2 was detected above. All loads use fixed-size arrays.
                    unsafe { avx2_row(row, &self.blocks, t) };
                    return;
                }
                for (dst, blocks) in row.chunks_mut(LANES).zip(self.blocks.chunks_exact(k)) {
                    for (lane, value) in dst.iter_mut().enumerate() {
                        *value = scalar_dot(blocks, t, lane);
                    }
                }
            });
        (y, setup)
    }
}

fn scalar_dot(blocks: &[Block], tables: &[Table], lane: usize) -> f32 {
    let mut acc = 0.;
    for (b, t) in blocks.iter().zip(tables) {
        let mut plane = [0.; 4];
        for (group, table) in b.codes.iter().zip(&t.values) {
            for (i, sum) in plane.iter_mut().enumerate() {
                let code = group[i / 2][lane] >> (4 * (i % 2));
                let value = table[(code & 7) as usize];
                *sum += if code & 8 == 0 { value } else { -value };
            }
        }
        let dot = plane.into_iter().rev().fold(0., |a, v| a * 2. + v);
        acc += (dot + b.correction[lane] * t.sum) * b.scale[lane];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_row(row: &mut [f32], blocks: &[Block], tables: &[Table]) {
    use std::arch::x86_64::*;
    for (dst, chunk) in row.chunks_mut(LANES).zip(blocks.chunks_exact(tables.len())) {
        let mut acc = _mm256_setzero_ps();
        for (b, t) in chunk.iter().zip(tables) {
            let mut plane = [_mm256_setzero_ps(); 4];
            for (group, table) in b.codes.iter().zip(&t.values) {
                // SAFETY: each table has eight contiguous f32 values.
                let values = unsafe { _mm256_loadu_ps(table.as_ptr()) };
                for (pair, sums) in group.iter().zip(plane.as_chunks_mut::<2>().0) {
                    let packed = _mm_cvtsi64_si128(i64::from_le_bytes(*pair));
                    let lo = _mm256_cvtepu8_epi32(packed);
                    for (code, sum) in [lo, _mm256_srli_epi32::<4>(lo)].into_iter().zip(sums) {
                        // VPERMPS uses only the low three bits. Move bit 3 to
                        // the sign position without touching the exponent.
                        let value = _mm256_permutevar8x32_ps(values, code);
                        let flag = _mm256_and_si256(code, _mm256_set1_epi32(8));
                        let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(flag));
                        *sum = _mm256_add_ps(*sum, _mm256_xor_ps(value, sign));
                    }
                }
            }
            let mut dot = plane[3];
            for &v in plane[..3].iter().rev() {
                dot = _mm256_add_ps(_mm256_add_ps(dot, dot), v);
            }
            // SAFETY: each metadata array covers all eight lanes, including a partial tile.
            let correction = unsafe { _mm256_loadu_ps(b.correction.as_ptr()) };
            let scale = unsafe { _mm256_loadu_ps(b.scale.as_ptr()) };
            let offset = _mm256_mul_ps(correction, _mm256_set1_ps(t.sum));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_add_ps(dot, offset), scale));
        }
        let mut values = [0.; LANES];
        // SAFETY: the temporary has eight lanes even if dst is shorter.
        unsafe { _mm256_storeu_ps(values.as_mut_ptr(), acc) };
        dst.copy_from_slice(&values[..dst.len()]);
    }
}
