//! Min-max selector. The signed error allowance is empirical.
use super::*;
use crate::cpu::weights::{encode_minmax, minmax_code, minmax_parameters};

pub(in crate::cpu::backbone::gates) mod fused;

#[cfg(target_arch = "x86_64")]
mod simd;

fn dispatch(input: &Block, factor: &Block, out: &mut Block, use_simd: bool) -> Masks {
    if use_simd && vector::available() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: runtime detection checks both AVX2 and FMA.
        return unsafe { simd::select(input, factor, out) };
    }
    select(input, factor, out)
}

fn interval(product: f32, factor: f32) -> (f32, f32) {
    if factor == 0. {
        return (0., 0.);
    }
    let radius = (factor.abs() * MARGIN + product.abs() * ROUNDING).max(f32::MIN_POSITIVE);
    (
        (product - radius).max(f32::MIN),
        (product + radius).min(f32::MAX),
    )
}

fn fix_range(
    input: &Block,
    factor: &Block,
    out: &mut Block,
    spans: &[(f32, f32); 32],
) -> (u32, u8, f32) {
    // The true minimum cannot exceed the smallest upper bound. The true
    // maximum cannot fall below the largest lower bound. Include zero in both.
    let min_ceiling = spans.iter().fold(0_f32, |a, &(_, hi)| a.min(hi));
    let max_floor = spans.iter().fold(0_f32, |a, &(lo, _)| a.max(lo));
    let mut peaks = 0;
    let (mut min, mut max) = (0_f32, 0_f32);
    for (i, &(lo, hi)) in spans.iter().enumerate() {
        if (lo < 0. && lo <= min_ceiling) || (hi > 0. && hi >= max_floor) {
            peaks |= 1 << i;
            out[i] = gelu(input[i]) * factor[i];
            min = min.min(out[i]);
            max = max.max(out[i]);
        }
    }
    let (zero, step) = minmax_parameters(min, max);
    (peaks, zero, step)
}

fn select(input: &Block, factor: &Block, out: &mut Block) -> Masks {
    let spans: [_; 32] = std::array::from_fn(|i| interval(out[i], factor[i]));
    let (peaks, zero, step) = fix_range(input, factor, out, &spans);
    let mut rounding = 0;
    for (i, &(lo, hi)) in spans.iter().enumerate() {
        if peaks & (1 << i) == 0 && minmax_code(lo, zero, step) != minmax_code(hi, zero, step) {
            rounding |= 1 << i;
        }
    }
    repair(input, factor, out, rounding);
    Masks { peaks, rounding }
}

#[derive(Default, serde::Serialize)]
struct Work {
    endpoints: usize,
    rounding: usize,
    overlap: usize,
    unique: usize,
}

impl Work {
    fn add(&mut self, masks: &Masks, fallback: u32) {
        assert_eq!(masks.peaks & masks.rounding, 0);
        self.endpoints += masks.peaks.count_ones() as usize;
        self.rounding += masks.rounding.count_ones() as usize;
        let corrected = masks.peaks | masks.rounding;
        self.overlap += (corrected & fallback).count_ones() as usize;
        self.unique += (corrected | fallback).count_ones() as usize;
    }
}

#[derive(Default, serde::Serialize)]
pub(in crate::cpu) struct Audit {
    pub(in crate::cpu) lanes: usize,
    fallback: usize,
    current: Work,
    candidate: Work,
    current_changes: Changes,
    current_changed_sums: usize,
}

fn signed_sum(codes: &[u8; 32]) -> i32 {
    codes.iter().map(|&q| i32::from(q) - 128).sum()
}

impl Audit {
    pub(in crate::cpu) fn unique(&self) -> usize {
        self.candidate.unique
    }

    fn check(&mut self, input: &Block, factor: &Block, raw: Block, out: &Block, masks: &Masks) {
        let mut fallback = 0_u32;
        let exact = std::array::from_fn(|i| {
            let v = gelu(input[i]) * factor[i];
            let (lo, hi) = interval(raw[i], factor[i]);
            assert!(
                raw[i].is_finite() && (lo..=hi).contains(&v),
                "Scalar product {v} outside [{lo}, {hi}] at lane {i}"
            );
            if vector::fallback(input[i]) {
                fallback |= 1 << i;
            }
            v
        });
        let mut current = raw;
        let old = correct(input, factor, &mut current);
        self.current_changes.compare(&exact, &current);
        let (codes, zero, scale) = encode_minmax(&exact);
        let sum = signed_sum(&codes);
        self.current_changed_sums += usize::from(signed_sum(&encode_minmax(&current).0) != sum);
        let (new_codes, new_zero, new_scale) = encode_minmax(out);
        assert_eq!(
            scale.to_bits(),
            new_scale.to_bits(),
            "Changed min-max scale"
        );
        assert_eq!(zero, new_zero, "Changed zero point");
        assert_eq!(codes, new_codes, "Changed min-max codes");
        assert_eq!(sum, signed_sum(&new_codes), "Changed signed sum");
        self.lanes += 32;
        self.fallback += fallback.count_ones() as usize;
        self.current.add(&old, fallback);
        self.candidate.add(masks, fallback);
    }
}

pub(in crate::cpu::backbone::gates) fn row<const W: usize>(
    x: &mut [f32],
    factor: &[f32],
    use_simd: bool,
    audit: Option<&Mutex<Audit>>,
) {
    assert!(W.is_multiple_of(32) && x.len() == W && factor.len() == W);
    let mut output = [0.; W];
    output.copy_from_slice(x);
    vector::apply(&mut output, factor);
    let inputs = x.as_chunks::<32>().0;
    let factors = factor.as_chunks::<32>().0;
    let blocks = output.as_chunks_mut::<32>().0;
    if let Some(log) = audit {
        let mut log = log.lock().unwrap();
        for (i, out) in blocks.iter_mut().enumerate() {
            let raw = *out;
            let masks = dispatch(&inputs[i], &factors[i], out, use_simd);
            if use_simd {
                let mut portable = raw;
                assert_eq!(masks, select(&inputs[i], &factors[i], &mut portable));
                assert_eq!(out.map(f32::to_bits), portable.map(f32::to_bits));
            }
            log.check(&inputs[i], &factors[i], raw, out, &masks);
        }
    } else {
        for (i, out) in blocks.iter_mut().enumerate() {
            dispatch(&inputs[i], &factors[i], out, use_simd);
        }
    }
    x.copy_from_slice(&output);
}

#[test]
fn both_signs_tied_extremes_and_half_steps() {
    // GELU(10) is exactly 10 in FP32. The endpoint span sets the step to one.
    let x = [10.; 32];
    let mut factors = [0_f32; 32];
    factors[..8].copy_from_slice(&[-0.1, -0.1, 25.4, 25.4, -0.05, 0.15, 0.25, 1.]);
    let mut raw = factors.map(|f| 10. * f);
    raw[0] = raw[0].next_up();
    raw[2] = raw[2].next_down();
    raw[4] = raw[4].next_down();
    raw[5] = raw[5].next_down();
    raw[6] = raw[6].next_up();
    let mut out = raw;
    let masks = select(&x, &factors, &mut out);
    let mut other = raw;
    assert_eq!(masks, dispatch(&x, &factors, &mut other, true));
    assert_eq!(out.map(f32::to_bits), other.map(f32::to_bits));
    assert_eq!(masks.peaks, 0b1111);
    assert_eq!(masks.rounding, 0b1110000);
    Audit::default().check(&x, &factors, raw, &out, &masks);
}

#[test]
fn zeros_one_sided_tiny_and_extreme_finite_blocks() {
    let x = [10.; 32];
    for factor in [0., 1., -1., f32::from_bits(1), f32::MAX / 16.] {
        let mut factors = [factor; 32];
        factors[0] = 0.;
        for mixed in [false, true] {
            if mixed {
                factors[1] = -factor;
            }
            let mut out = x;
            row::<32>(&mut out, &factors, true, Some(&Mutex::default()));
            assert_eq!(out, factors.map(|f| 10. * f));
        }
    }
}
