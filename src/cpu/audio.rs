use super::{math::*, weights::Weights};
use rayon::prelude::*;

const WIDTH: usize = 1024;
const HEAD: usize = 128;
const EPS: f32 = 1e-6;

// Time, frequency, channels. The filter weights use [out,in,3,3].
fn subsample(w: &Weights, layer: usize, x: &[f32], mask: &[bool]) -> Vec<f32> {
    let (freq, channels) = if layer == 0 { (128, 1) } else { (64, 128) };
    let prefix = format!("audio_tower.subsample_conv_projection.layer{layer}");
    let kernel = w.floats(&format!("{prefix}.conv.weight"));
    let scale = w.floats(&format!("{prefix}.norm.weight"));
    let count = mask.len().div_ceil(2) * (freq / 2);
    let mut y = vec![0.; count * scale.len()];
    // Lower a few frames at a time, including zero padding at both edges.
    let tile = 128;
    y.par_chunks_mut(tile * scale.len())
        .enumerate()
        .for_each(|(i, dst)| {
            let mut patch = vec![0.; dst.len() / scale.len() * 9 * channels];
            for (j, col) in patch.chunks_exact_mut(channels * 9).enumerate() {
                let index = i * tile + j;
                let (t, f) = (2 * (index / (freq / 2)), 2 * (index % (freq / 2)));
                for dt in 0..3 {
                    let r = (t + dt).wrapping_sub(1);
                    if r >= mask.len() || !mask[r] {
                        continue;
                    }
                    for df in 0..3 {
                        let s = (f + df).wrapping_sub(1);
                        if s >= freq {
                            continue;
                        }
                        let start = (r * freq + s) * channels;
                        for c in 0..channels {
                            col[c * 9 + dt * 3 + df] = x[start + c];
                        }
                    }
                }
            }
            gemm(&patch, kernel, dst, channels * 9, true);
            for row in dst.chunks_exact_mut(scale.len()) {
                let mean = row.iter().sum::<f32>() / row.len() as f32;
                let variance =
                    row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / row.len() as f32;
                let inv = (variance + EPS).sqrt().recip();
                for (v, s) in row.iter_mut().zip(scale) {
                    *v = ((*v - mean) * inv * s).max(0.);
                }
            }
        });
    y
}

type Bounds = (f32, f32);
fn clip(x: &mut [f32], (lo, hi): Bounds) {
    for v in x {
        *v = v.clamp(lo, hi);
    }
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn swish(x: &mut [f32]) {
    for v in x {
        *v *= sigmoid(*v);
    }
}

fn feed_forward(w: &Weights, base: usize, x: &mut [f32], norms: &[&[f32]], limits: &[Bounds]) {
    let mut h = x.to_vec();
    rms(&mut h, norms[0], EPS);
    clip(&mut h, limits[0]);
    let mut a = w.linear(base, &h);
    clip(&mut a, limits[1]);
    swish(&mut a);
    clip(&mut a, limits[2]);
    let mut y = w.linear(base + 1, &a);
    clip(&mut y, limits[3]);
    rms(&mut y, norms[1], EPS);
    for (v, u) in x.iter_mut().zip(y) {
        *v += u * 0.5;
    }
}

fn local_attention(
    w: &Weights,
    l: usize,
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    mask: &[bool],
) -> Vec<f32> {
    let scale = w.floats(&if l == 0 {
        "softplus".to_owned()
    } else {
        format!("softplus_{l}")
    });
    let relative = w.floats(&format!("permute_{}", 7 + 5 * l));
    let allowed = w.bytes("clone_3");
    for row in q.as_chunks_mut::<HEAD>().0.iter_mut() {
        for (x, s) in row.iter_mut().zip(scale) {
            *x = *x * 0.12751743 * s;
        }
    }
    for x in k.iter_mut() {
        *x *= 1.8946362;
    }
    let mut y = vec![0.; q.len()];
    y.par_chunks_mut(HEAD).enumerate().for_each(|(i, dst)| {
        let (time, h) = (i / 8, i % 8);
        let row = time % 12;
        let query = &q[i * HEAD..(i + 1) * HEAD];
        let mut scores = [-1e9; 24];
        // Each chunk of 12 queries sees a padded block of 24 keys.
        // The relative projection is skewed one slot per query.
        let start = (time - row).wrapping_sub(12);
        for (j, score) in scores.iter_mut().enumerate() {
            let t = start.wrapping_add(j);
            if t >= mask.len() || !mask[t] || allowed[row * 24 + j] == 0 {
                continue;
            }
            let key = &k[t * WIDTH + h * HEAD..][..HEAD];
            let content = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>();
            let offset = j - row;
            let position = query
                .iter()
                .enumerate()
                .map(|(a, q)| q * relative[(h * HEAD + a) * 13 + offset])
                .sum::<f32>();
            *score = 50. * ((content + position) / 50.).tanh();
        }
        softmax(&mut scores);
        for (j, s) in scores.into_iter().enumerate() {
            let t = start.wrapping_add(j);
            if s == 0. || t >= mask.len() {
                continue;
            }
            for (o, value) in dst.iter_mut().zip(&v[t * WIDTH + h * HEAD..]) {
                *o += s * value;
            }
        }
    });
    y
}

fn convolution(
    w: &Weights,
    l: usize,
    base: usize,
    x: &mut [f32],
    norms: &[&[f32]],
    limits: &[Bounds],
) {
    let mut a = x.to_vec();
    rms(&mut a, norms[0], EPS);
    clip(&mut a, limits[0]);
    let mut glu = w.linear(base, &a);
    clip(&mut glu, limits[1]);
    for (dst, row) in a
        .as_chunks_mut::<WIDTH>()
        .0
        .iter_mut()
        .zip(glu.as_chunks::<{ WIDTH * 2 }>().0.iter())
    {
        for c in 0..WIDTH {
            dst[c] = row[c] * sigmoid(row[c + WIDTH]);
        }
    }
    let kernel = w.floats(&format!(
        "audio_tower.layers.{l}.lconv1d.depthwise_conv1d.weight"
    ));
    let mut conv = vec![0.; a.len()];
    for (t, row) in conv.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        for j in 0..=t.min(4) {
            for c in 0..WIDTH {
                row[c] += a[(t - j) * WIDTH + c] * kernel[5 * c + 4 - j];
            }
        }
    }
    rms(&mut conv, norms[1], EPS);
    swish(&mut conv);
    clip(&mut conv, limits[2]);
    let mut delta = w.linear(base + 1, &conv);
    clip(&mut delta, limits[3]);
    residual(x, &delta);
}

pub fn encode(w: &Weights, features: &[f32], mask: &[bool]) -> Vec<f32> {
    let a = subsample(w, 0, features, mask);
    let mask: Vec<_> = mask.iter().step_by(2).copied().collect();
    let a = subsample(w, 1, &a, &mask);
    let mask: Vec<_> = mask.into_iter().step_by(2).collect();
    let mut x = w.linear(0, &a);
    let scales = w.norms();
    let clips: Vec<_> = w
        .nodes
        .iter()
        .filter(|n| n.op_type == "Clip")
        .map(|n| (w.scalar(&n.input[1]), w.scalar(&n.input[2])))
        .collect();
    for l in 0..12 {
        let base = 1 + 10 * l;
        let norms = &scales[9 * l..];
        let limits = &clips[18 * l..];
        feed_forward(w, base, &mut x, norms, limits);
        let mut h = x.clone();
        rms(&mut h, norms[2], EPS);
        clip(&mut h, limits[4]);
        let projection = |i: usize| {
            let mut a = w.linear(base + 2 + i, &h);
            clip(&mut a, limits[5 + i]);
            a
        };
        let mut attended = local_attention(
            w,
            l,
            &mut projection(0),
            &mut projection(1),
            &projection(2),
            &mask,
        );
        clip(&mut attended, limits[8]);
        let mut delta = w.linear(base + 5, &attended);
        clip(&mut delta, limits[9]);
        rms(&mut delta, norms[3], EPS);
        residual(&mut x, &delta);
        convolution(w, l, base + 6, &mut x, &norms[4..], &limits[10..]);
        feed_forward(w, base + 8, &mut x, &norms[6..], &limits[14..]);
        rms(&mut x, norms[8], EPS);
    }
    let mut y = w.linear(121, &x);
    let bias = w.floats("audio_tower.output_proj.bias");
    for row in y.as_chunks_mut::<1536>().0.iter_mut() {
        residual(row, bias);
    }
    rms(&mut y, scales[108], EPS);
    w.linear(122, &y)
        .as_chunks::<512>()
        .0
        .iter()
        .zip(mask)
        .filter(|(_, valid)| *valid)
        .flat_map(|(row, _)| row.iter().copied())
        .collect()
}
