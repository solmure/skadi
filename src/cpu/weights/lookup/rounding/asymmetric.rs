//! Scalar range diagnostic. Restore each block before the usual panel multiply.
use rayon::prelude::*;

pub(in crate::cpu) fn encode(block: &[f32; 32]) -> ([u8; 32], u8, f32) {
    let (mut lo, mut hi) = (0_f32, 0_f32);
    for &v in block {
        assert!(v.is_finite());
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let (zero, step) = parameters(lo, hi);
    (block.map(|v| code(v, zero, step)), zero, step)
}

pub(in crate::cpu) fn parameters(lo: f32, hi: f32) -> (u8, f32) {
    if lo == hi {
        return (0, 0.);
    }
    // A finite block can still overflow the span or underflow the step.
    let step = if (hi - lo).is_finite() {
        ((hi - lo) / 255.).max(f32::from_bits(1))
    } else {
        ((f64::from(hi) - f64::from(lo)) / 255.) as f32
    };
    let zero = (-lo / step).round_ties_even().clamp(0., 255.) as u8;
    (zero, step)
}

pub(in crate::cpu) fn code(v: f32, zero: u8, step: f32) -> u8 {
    if step == 0. {
        return 0;
    }
    ((v / step).round_ties_even() + f32::from(zero)).clamp(0., 255.) as u8
}

fn restore(block: &[f32; 32]) -> [f32; 32] {
    let (codes, zero, step) = encode(block);
    codes.map(|q| ((f32::from(q) - f32::from(zero)) * step).clamp(f32::MIN, f32::MAX))
}

pub(super) fn rounded_input(x: &[f32], width: usize) -> Vec<f32> {
    assert!(width > 0 && width.is_multiple_of(32) && x.len().is_multiple_of(width));
    let mut out = vec![0.; x.len()];
    out.par_chunks_mut(4 * width)
        .zip(x.par_chunks(4 * width))
        .for_each(|(dst, src)| {
            for (y, x) in dst
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<32>().0)
            {
                *y = restore(x);
            }
        });
    out
}

#[test]
fn zero_constant_and_one_sided_ranges_include_zero() {
    assert_eq!(encode(&[0.; 32]), ([0; 32], 0, 0.));
    for sign in [1., -1.] {
        let mut x = [255. * sign; 32];
        assert_eq!(restore(&x), x);
        x[..4].copy_from_slice(&[0., 0.5 * sign, 1.5 * sign, 2.5 * sign]);
        let (_, zero, step) = encode(&x);
        assert_eq!(zero, if sign > 0. { 0 } else { 255 });
        assert_eq!(step, 1.);
        assert_eq!(&restore(&x)[..4], &[0., 0., 2. * sign, 2. * sign]);
    }
}

#[test]
fn mixed_sign_ties_and_saturation() {
    let mut x = [0.; 32];
    x[..5].copy_from_slice(&[-1.5, 253.5, -0.5, 1.5, 0.]);
    let (codes, zero, step) = encode(&x);
    assert_eq!((zero, step), (2, 1.));
    assert_eq!(&codes[..5], &[0, 255, 2, 4, 2]);
    assert_eq!(&restore(&x)[..5], &[-2., 253., 0., 2., 0.]);
}

#[test]
fn extreme_finite_ranges() {
    for v in [f32::MAX, f32::from_bits(1)] {
        let mut x = [0.; 32];
        x[..2].copy_from_slice(&[-v, v]);
        let y = restore(&x);
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(y[0] < 0. && y[1] > 0. && y[2] == 0.);
    }
}

#[test]
fn partial_row_tile_keeps_blocks_separate() {
    let x: Vec<_> = (1..=10).flat_map(|i| [i as f32 * 255.; 32]).collect();
    assert_eq!(rounded_input(&x, 64), x);
}

#[test]
fn paired_correction_matches_centered_dot() {
    let mixed = std::array::from_fn(|i| ((i * 73 % 256) as u8, (i % 16) as u8));
    for block in [
        [(0, 0); 32],
        [(255, 15); 32],
        [(0, 15); 32],
        [(255, 0); 32],
        mixed,
    ] {
        let sum_a = block.iter().map(|&(q, _)| i32::from(q) - 128).sum::<i32>();
        let raw = block
            .iter()
            .map(|&(q, w)| (i32::from(q) - 128) * i32::from(w))
            .sum::<i32>();
        for wz in 0..=15 {
            let centered = block.iter().map(|&(_, w)| i32::from(w) - wz).sum::<i32>();
            // Two signed words per column and per row fit the existing i32 fields.
            let weights = [wz, centered].map(|v| i16::try_from(v).unwrap());
            for z in 0..=255 {
                let activations = [sum_a, z - 128].map(|v| i16::try_from(v).unwrap());
                let correction = weights
                    .into_iter()
                    .zip(activations)
                    .map(|(w, a)| i32::from(w) * i32::from(a))
                    .sum::<i32>();
                let direct = block
                    .iter()
                    .map(|&(q, w)| (i32::from(q) - z) * (i32::from(w) - wz))
                    .sum::<i32>();
                assert_eq!(raw - correction, direct);
            }
        }
    }
}
