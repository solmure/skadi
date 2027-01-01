//! Test whether reading QKV in place beats copying each head into dense rows.
use crate::attention::visible_keys;
use rayon::prelude::*;

struct Rows<'a> {
    data: &'a [f32],
    rows: usize,
    cols: usize,
    stride: usize,
}

impl<'a> Rows<'a> {
    fn new(data: &'a [f32], stride: usize, offset: usize, cols: usize) -> Self {
        assert!(cols > 0 && cols <= stride && offset <= stride - cols);
        assert!(!data.is_empty() && data.len().is_multiple_of(stride));
        Self {
            data: &data[offset..],
            rows: data.len() / stride,
            cols,
            stride,
        }
    }

    fn mul(self, b: Self, transpose: bool, out: &mut [f32]) {
        let (k, n, rs, cs) = if transpose {
            (b.cols, b.rows, 1, b.stride)
        } else {
            (b.rows, b.cols, b.stride, 1)
        };
        assert_eq!(self.cols, k);
        assert_eq!(self.rows.checked_mul(n), Some(out.len()));
        // SAFETY: new checks every input spans whole rows before the offset
        // and each head fits even in the final row. Transposing swaps only
        // the axes. The exclusive output covers distinct dense rows.
        unsafe {
            matrixmultiply::sgemm(
                self.rows,
                k,
                n,
                1.,
                self.data.as_ptr(),
                self.stride as isize,
                1,
                b.data.as_ptr(),
                rs as isize,
                cs as isize,
                0.,
                out.as_mut_ptr(),
                n as isize,
                1,
            );
        }
    }
}

pub(super) fn attention(qkv: &[f32], d: usize, sliding: bool) -> Vec<f32> {
    assert!(matches!(d, 256 | 512));
    let stride = 4 * d + 1024;
    assert!(!qkv.is_empty() && qkv.len().is_multiple_of(stride));
    let n = qkv.len() / stride;
    let mut out = vec![0.; n * 4 * d];
    let result: Vec<_> = (0..4usize)
        .into_par_iter()
        .map(|i| {
            let key = 4 * d + i * (512 / d) / 4 * d;
            let mut y = vec![0.; n * d];
            for start in (0..n).step_by(128) {
                let end = (start + 128).min(n);
                let lo = visible_keys(start, n, sliding).start;
                let hi = visible_keys(end - 1, n, sliding).end;
                let q = Rows::new(&qkv[start * stride..end * stride], stride, i * d, d);
                let kv = &qkv[lo * stride..hi * stride];
                let mut scores = vec![0.; (end - start) * (hi - lo)];
                q.mul(Rows::new(kv, stride, key, d), true, &mut scores);
                for (j, row) in scores.chunks_exact_mut(hi - lo).enumerate() {
                    let range = visible_keys(start + j, n, sliding);
                    row[..range.start - lo].fill(f32::NEG_INFINITY);
                    row[range.end - lo..].fill(f32::NEG_INFINITY);
                    super::softmax(row);
                }
                Rows::new(&scores, hi - lo, 0, hi - lo).mul(
                    Rows::new(kv, stride, key + 512, d),
                    false,
                    &mut y[start * d..end * d],
                );
            }
            y
        })
        .collect();
    for (i, h) in result.iter().enumerate() {
        for (row, value) in out.chunks_exact_mut(4 * d).zip(h.chunks_exact(d)) {
            row[i * d..(i + 1) * d].copy_from_slice(value);
        }
    }
    out
}

#[test]
#[should_panic]
fn rejects_head_crossing_row_boundary() {
    Rows::new(&[0.; 8], 4, 3, 2);
}

#[test]
#[should_panic]
fn rejects_partial_final_row() {
    Rows::new(&[0.; 7], 4, 2, 2);
}

fn check(n: usize, d: usize) {
    let sliding = d == 256;
    let stride = 4 * d + 1024;
    let mut state = 127u32;
    let qkv: Vec<_> = (0..n * stride)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state as i32) as f32 / 4294967296.
        })
        .collect();
    let mut q = Vec::new();
    let mut k = Vec::new();
    let mut v = Vec::new();
    for row in qkv.chunks_exact(stride) {
        q.extend_from_slice(&row[..4 * d]);
        k.extend_from_slice(&row[4 * d..4 * d + 512]);
        v.extend_from_slice(&row[4 * d + 512..]);
    }
    let expected = super::attention(&q, &k, &v, 4, d, sliding);
    let actual = attention(&qkv, d, sliding);
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && a.to_bits() == b.to_bits(),
            "n={n} d={d} index={i}"
        );
    }
    println!(
        "{}",
        serde_json::json!({"tokens":n,"head_width":d,"sliding":sliding,
        "bits_equal":true,"values":actual.len()})
    );
}

#[test]
fn grouped_and_shared_heads_match_dense_copies() {
    for d in [256, 512] {
        check(3, d);
    }
}

#[test]
#[ignore = "run the larger attention checks in release mode"]
fn q4_strided_arithmetic() {
    for d in [256, 512] {
        for n in [1, 16, 32, 129, 511, 512, 513, 514] {
            check(n, d);
        }
    }
}
