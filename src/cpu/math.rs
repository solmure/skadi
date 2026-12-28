use rayon::prelude::*;

// A and C are row major. B can be stored as [n,k] or [k,n].
pub(super) fn gemm(a: &[f32], b: &[f32], c: &mut [f32], k: usize, transpose: bool) {
    let (m, n) = (a.len() / k, b.len() / k);
    assert!(m > 0 && n > 0 && a.len() == m * k && b.len() == n * k);
    assert_eq!(m.checked_mul(n), Some(c.len()));
    let (rs, cs) = if transpose {
        (1, k as isize)
    } else {
        (n as isize, 1)
    };
    // SAFETY: all three slices cover the full dense shapes above. The
    // output is exclusively borrowed, with distinct contiguous rows.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            rs,
            cs,
            0.,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

pub fn linear(x: &[f32], weights: &[f32], width: usize) -> Vec<f32> {
    let rows = x.len() / width;
    let n = weights.len() / width;
    let mut y = vec![0.; rows * n];
    let tile = rows.div_ceil(rayon::current_num_threads()).max(32);
    y.par_chunks_mut(tile * n)
        .zip(x.par_chunks(tile * width))
        .for_each(|(out, input)| gemm(input, weights, out, width, true));
    y
}

pub fn rms(x: &mut [f32], scale: &[f32], epsilon: f32) {
    x.par_chunks_mut(scale.len()).for_each(|row| {
        let sum = row.iter().map(|v| v * v).sum::<f32>();
        let inv = (sum / row.len() as f32 + epsilon).sqrt().recip();
        for (v, s) in row.iter_mut().zip(scale) {
            *v = *v * inv * s;
        }
    });
}

pub fn residual(x: &mut [f32], delta: &[f32]) {
    assert_eq!(x.len(), delta.len());
    for (a, b) in x.iter_mut().zip(delta) {
        *a += b;
    }
}

pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh())
}

pub fn rotate(head: &mut [f32], pos: usize, freq: &[f32]) {
    let (a, b) = head.split_at_mut(freq.len());
    for ((x, y), f) in a.iter_mut().zip(b).zip(freq) {
        let (sin, cos) = (*f * pos as f32).sin_cos();
        (*x, *y) = (*x * cos - *y * sin, *x * sin + *y * cos);
    }
}

pub fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for x in row.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in row {
        *x /= sum;
    }
}

// One head per worker. Tile queries to bound temporary scores even when
// every key is visible. The input and returned layout is [time, heads, d].
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    d: usize,
    sliding: bool,
) -> Vec<f32> {
    let n = q.len() / (heads * d);
    let kv = k.len() / (n * d);
    let mut out = vec![0.; q.len()];
    let head = |x: &[f32], count: usize, i: usize| -> Vec<f32> {
        x.chunks_exact(count * d)
            .flat_map(|row| &row[i * d..(i + 1) * d])
            .copied()
            .collect()
    };
    let result: Vec<_> = (0..heads)
        .into_par_iter()
        .map(|i| {
            let q = head(q, heads, i);
            let k = head(k, kv, i * kv / heads);
            let v = head(v, kv, i * kv / heads);
            let mut y = vec![0.; n * d];
            for start in (0..n).step_by(128) {
                let end = (start + 128).min(n);
                let lo = crate::attention::visible_keys(start, n, sliding).start;
                let hi = crate::attention::visible_keys(end - 1, n, sliding).end;
                let mut scores = vec![0.; (end - start) * (hi - lo)];
                gemm(
                    &q[start * d..end * d],
                    &k[lo * d..hi * d],
                    &mut scores,
                    d,
                    true,
                );
                for (j, row) in scores.chunks_exact_mut(hi - lo).enumerate() {
                    let range = crate::attention::visible_keys(start + j, n, sliding);
                    row[..range.start - lo].fill(f32::NEG_INFINITY);
                    row[range.end - lo..].fill(f32::NEG_INFINITY);
                    softmax(row);
                }
                gemm(
                    &scores,
                    &v[lo * d..hi * d],
                    &mut y[start * d..end * d],
                    hi - lo,
                    false,
                );
            }
            y
        })
        .collect();
    for (i, h) in result.iter().enumerate() {
        for (row, value) in out.chunks_exact_mut(heads * d).zip(h.chunks_exact(d)) {
            row[i * d..(i + 1) * d].copy_from_slice(value);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dense_rows_and_grouped_attention() {
        assert_eq!(
            linear(&[1., 2., 3., 4.], &[2., 3., 4., 5.], 2),
            [8., 14., 18., 32.]
        );
        let y = attention(&[0.; 8], &[1.; 4], &[1., 2., 3., 4.], 4, 1, false);
        assert_eq!(y, [2., 2., 3., 3., 2., 2., 3., 3.]);
    }
    #[test]
    fn window_crosses_tiles() {
        let mut v = [0.; 514];
        v[0] = 513.;
        let y = attention(&[0.; 514], &[0.; 514], &v, 1, 1, true);
        // Query 0 sees 513 keys. Query 512 can still see both endpoints.
        assert!((y[0] - 1.).abs() < 1e-6);
        assert!((y[512] - 513. / 514.).abs() < 1e-6);
        assert_eq!(y[513], 0.);
    }
}
