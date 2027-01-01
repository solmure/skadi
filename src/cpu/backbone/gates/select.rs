//! Correct only the lanes that can affect this block's quantization.
//! The GELU error budget is empirical. Audit it independently of timing.
use super::{gelu, vector};
use std::sync::Mutex;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(feature = "retrieval")]
pub(super) mod endpoints;

const SCREEN: f32 = 1e-6;
const MARGIN: f32 = 1.125e-6;
const ROUNDING: f32 = 4. * f32::EPSILON;
type Block = [f32; 32];

#[derive(Default, serde::Serialize)]
pub(in crate::cpu) struct Counts {
    lanes: usize,
    peaks: usize,
    rounding: usize,
    fallback: usize,
    overlap: usize,
    #[cfg(feature = "retrieval")]
    #[serde(skip_serializing_if = "Option::is_none")]
    minmax: Option<Changes>,
}

#[cfg(feature = "retrieval")]
#[derive(Default, serde::Serialize)]
struct Changes {
    blocks: usize,
    codes: usize,
    zeros: usize,
    scales: usize,
}

#[cfg(feature = "retrieval")]
impl Changes {
    fn compare(&mut self, exact: &Block, selected: &Block) {
        use crate::cpu::weights::encode_minmax;
        let (a, za, sa) = encode_minmax(exact);
        let (b, zb, sb) = encode_minmax(selected);
        let scale_changed = sa.to_bits() != sb.to_bits();
        self.blocks += usize::from(a != b || za != zb || scale_changed);
        self.codes += a.iter().zip(&b).filter(|(x, y)| x != y).count();
        self.zeros += usize::from(za != zb);
        self.scales += usize::from(scale_changed);
    }
}

#[derive(Debug, PartialEq)]
struct Masks {
    peaks: u32,
    rounding: u32,
}

fn bounds(product: f32, factor: f32) -> (f32, f32) {
    if factor == 0. {
        return (0., 0.);
    }
    let a = product.abs();
    let radius = (factor.abs() * MARGIN + a * ROUNDING).max(f32::MIN_POSITIVE);
    ((a - radius).max(0.), (a + radius).min(f32::MAX))
}

#[inline]
fn repair(input: &Block, factor: &Block, out: &mut Block, mut mask: u32) -> f32 {
    let mut peak = 0f32;
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        out[i] = gelu(input[i]) * factor[i];
        peak = peak.max(out[i].abs());
        mask &= mask - 1;
    }
    peak
}

fn portable(input: &Block, factor: &Block, out: &mut Block) -> Masks {
    let intervals: [_; 32] = std::array::from_fn(|i| bounds(out[i], factor[i]));
    let lower = intervals.iter().fold(0f32, |v, &(lo, _)| v.max(lo));
    let mut peaks = 0;
    for (i, &(_, hi)) in intervals.iter().enumerate() {
        if hi >= lower && hi > 0. {
            peaks |= 1 << i;
        }
    }
    let peak = repair(input, factor, out, peaks);
    let mut rounding = 0;
    if peak > 0. {
        let round = |x: f32| (x / peak * 127.).round_ties_even();
        for (i, &(lo, hi)) in intervals.iter().enumerate() {
            if peaks & (1 << i) == 0 && round(lo) != round(hi) {
                rounding |= 1 << i;
            }
        }
        repair(input, factor, out, rounding);
    }
    Masks { peaks, rounding }
}

fn correct(input: &Block, factor: &Block, out: &mut Block) -> Masks {
    #[cfg(target_arch = "x86_64")]
    if vector::available() {
        // SAFETY: both AVX2 and FMA were detected. Each array is one full block.
        return unsafe { avx2::correct(input, factor, out) };
    }
    portable(input, factor, out)
}

pub(super) fn row<const W: usize>(x: &mut [f32], factor: &[f32], audit: Option<&Mutex<Counts>>) {
    assert!(W.is_multiple_of(32) && x.len() == W && factor.len() == W);
    let mut output = [0.; W];
    output.copy_from_slice(x);
    vector::apply(&mut output, factor);
    let inputs = x.as_chunks::<32>().0;
    let factors = factor.as_chunks::<32>().0;
    let blocks = output.as_chunks_mut::<32>().0;
    if let Some(log) = audit {
        let mut exact = [0.; W];
        let mut counts = Counts::default();
        for i in 0..blocks.len() {
            let raw = blocks[i];
            let mut other = raw;
            let mask = correct(&inputs[i], &factors[i], &mut blocks[i]);
            assert_eq!(mask, portable(&inputs[i], &factors[i], &mut other));
            assert_eq!(blocks[i], other);
            counts.peaks += mask.peaks.count_ones() as usize;
            counts.rounding += mask.rounding.count_ones() as usize;
            for (j, &product) in raw.iter().enumerate() {
                let k = i * 32 + j;
                let original = gelu(x[k]);
                let approximate = vector::portable(x[k]);
                assert!((original - approximate).abs() <= SCREEN);
                assert_eq!(product.to_bits(), (approximate * factor[k]).to_bits());
                exact[k] = original * factor[k];
                let (lo, hi) = bounds(product, factor[k]);
                assert!(
                    product.is_finite() && (lo..=hi).contains(&exact[k].abs()),
                    "Product outside interval"
                );
                if vector::fallback(x[k]) {
                    counts.fallback += 1;
                    counts.overlap += usize::from((mask.peaks | mask.rounding) & (1 << j) != 0);
                }
            }
        }
        crate::cpu::weights::verify_gate_blocks(&exact, &output);
        let mut total = log.lock().unwrap();
        total.lanes += W;
        total.peaks += counts.peaks;
        total.rounding += counts.rounding;
        total.fallback += counts.fallback;
        total.overlap += counts.overlap;
        #[cfg(feature = "retrieval")]
        if let Some(changes) = &mut total.minmax {
            for (a, b) in exact
                .as_chunks::<32>()
                .0
                .iter()
                .zip(output.as_chunks::<32>().0)
            {
                changes.compare(a, b);
            }
        }
    } else {
        for i in 0..blocks.len() {
            correct(&inputs[i], &factors[i], &mut blocks[i]);
        }
    }
    x.copy_from_slice(&output);
}

impl Counts {
    #[cfg(feature = "retrieval")]
    pub(in crate::cpu) fn check_minmax(&mut self) {
        self.minmax = Some(Changes::default());
    }

    pub(in crate::cpu) fn lanes(&self) -> usize {
        self.lanes
    }
}

#[cfg(feature = "retrieval")]
#[test]
fn minmax_audit_counts_a_changed_scale_even_when_codes_match() {
    let mut changes = Changes::default();
    changes.compare(&[0.; 32], &[0.; 32]);
    changes.compare(&[1.; 32], &[2.; 32]);
    assert_eq!(
        (changes.blocks, changes.codes, changes.zeros, changes.scales),
        (1, 0, 0, 1)
    );
    changes.compare(&[1.; 32], &[-1.; 32]);
    assert_eq!(
        (changes.blocks, changes.codes, changes.zeros, changes.scales),
        (2, 32, 1, 1)
    );
}

#[test]
fn tied_peaks_zero_and_halfway_values() {
    let x = [10.; 32]; // Scalar GELU is exactly 10 here.
    let mut factor: Block = [0.; 32];
    factor[..8].copy_from_slice(&[12.7, -12.7, 0.05, -0.05, 0.15, -0.15, 0.25, -0.25]);
    let mut y = factor.map(|f| 10. * f);
    assert_eq!(y[0], 127.);
    for (i, v) in y[..8].iter_mut().enumerate() {
        *v = if i % 2 == 0 {
            v.next_down()
        } else {
            v.next_up()
        };
    }
    let mut other = y;
    let masks = correct(&x, &factor, &mut y);
    assert_eq!(
        masks,
        Masks {
            peaks: 3,
            rounding: 0xfc
        }
    );
    assert_eq!(portable(&x, &factor, &mut other), masks);
    assert_eq!(y, factor.map(|f| 10. * f));
    assert_eq!(y, other);
    let audit = Mutex::default();
    for (mut values, factors) in [
        ([0.; 32], [1.; 32]),
        (x, [0.; 32]),
        (x, factor),
        ([f32::MIN_POSITIVE; 32], [0.25; 32]),
        ([-0.; 32], [-1.; 32]),
    ] {
        row::<32>(&mut values, &factors, Some(&audit));
    }
}
