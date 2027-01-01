//! Write the agreed code once, without materializing a compacted product matrix.
use super::*;

pub(super) struct Packed {
    pub(super) masks: Masks,
    pub(super) bytes: [i8; 32],
    pub(super) correction: i32,
    pub(super) step: f32,
}

pub(super) fn correction(sum: i32, zero: u8) -> i32 {
    (sum & 0xffff) | ((i32::from(zero) - 128) << 16)
}

fn portable(input: &Block, factor: &Block, raw: &Block) -> Packed {
    let mut out = *raw;
    let spans = std::array::from_fn(|i| interval(raw[i], factor[i]));
    let (peaks, zero, step) = fix_range(input, factor, &mut out, &spans);
    let mut rounding = 0;
    let codes = std::array::from_fn(|i| {
        if peaks & (1 << i) != 0 {
            return minmax_code(out[i], zero, step);
        }
        let (lo, hi) = spans[i];
        let q = minmax_code(lo, zero, step);
        if q == minmax_code(hi, zero, step) {
            q
        } else {
            rounding |= 1 << i;
            minmax_code(gelu(input[i]) * factor[i], zero, step)
        }
    });
    Packed {
        masks: Masks { peaks, rounding },
        bytes: codes.map(|q| (q ^ 128).cast_signed()),
        correction: correction(signed_sum(&codes), zero),
        step,
    }
}

fn check(input: &Block, factor: &Block, raw: &Block, actual: &Packed) {
    let mut separate = *raw;
    assert_eq!(actual.masks, dispatch(input, factor, &mut separate, true));
    let mut scalar = *raw;
    assert_eq!(actual.masks, select(input, factor, &mut scalar));
    let exact = std::array::from_fn(|i| {
        let value = gelu(input[i]) * factor[i];
        let (lo, hi) = interval(raw[i], factor[i]);
        assert!(raw[i].is_finite() && (lo..=hi).contains(&value));
        value
    });
    for products in [exact, separate] {
        let (codes, zero, step) = encode_minmax(&products);
        assert_eq!(actual.bytes, codes.map(|q| (q ^ 128).cast_signed()));
        assert_eq!(actual.correction >> 16, i32::from(zero) - 128);
        assert_eq!(i32::from(actual.correction as i16), signed_sum(&codes));
        assert_eq!(actual.step.to_bits(), step.to_bits());
    }
}

fn pack(x: &Block, f: &Block, raw: &Block, use_simd: bool) -> Packed {
    if use_simd && vector::available() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: runtime detection checks AVX2 and FMA.
        return unsafe { simd::run::<true>(x, f, &mut { *raw }) };
    }
    portable(x, f, raw)
}

pub(in crate::cpu) fn pack_row(
    row: &[f32],
    simd: bool,
    audit: bool,
    mut write: impl FnMut(usize, [i8; 32], i32, f32),
) {
    let (gate, up) = row.split_at(2048);
    let mut products = [0.; 2048];
    products.copy_from_slice(gate);
    vector::apply(&mut products, up);
    for (i, raw) in products.as_chunks::<32>().0.iter().enumerate() {
        let x = &gate.as_chunks::<32>().0[i];
        let f = &up.as_chunks::<32>().0[i];
        let packed = pack(x, f, raw, simd);
        if audit {
            check(x, f, raw, &packed);
        }
        write(i, packed.bytes, packed.correction, packed.step);
    }
}

#[test]
fn tied_extrema_and_half_steps_are_repaired_before_packing() {
    let x = [10.; 32];
    let mut f = [0_f32; 32];
    f[..8].copy_from_slice(&[-0.1, -0.1, 25.4, 25.4, -0.05, 0.15, 0.25, 1.]);
    let mut raw = f.map(|v| 10. * v);
    for i in [0, 2, 4, 5, 6] {
        raw[i] = raw[i].next_down();
    }
    check(&x, &f, &raw, &portable(&x, &f, &raw));
    check(&x, &f, &raw, &pack(&x, &f, &raw, true));
}
