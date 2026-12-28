use super::{math::*, weights::Weights};
use crate::inputs::media::{Patches, WIDTH};
use anyhow::{Result, ensure};
use rayon::prelude::*;

const D: usize = 64;
const HEADS: usize = 12;

fn rotate_2d(x: &mut [f32], pos: &[i64], freq: &[f32]) {
    x.par_chunks_mut(WIDTH)
        .zip(pos.par_chunks(2))
        .for_each(|(row, xy)| {
            for head in row.as_chunks_mut::<D>().0.iter_mut() {
                let (a, b) = head.split_at_mut(D / 2);
                rotate(a, xy[0] as usize, freq);
                rotate(b, xy[1] as usize, freq);
            }
        });
}

pub fn encode(w: &Weights, p: Patches) -> Result<Vec<f32>> {
    // Pixel padding never contributes to a key or a pooled output.
    let n = p.tokens * 9;
    let pos = &p.positions[..n * 2];
    let width = pos
        .as_chunks::<2>()
        .0
        .iter()
        .map(|xy| xy[0])
        .max()
        .unwrap_or(-1)
        + 1;
    ensure!(
        width > 0 && width % 3 == 0,
        "Empty or misaligned patch grid"
    );
    let mut pixels = p.pixels;
    pixels.truncate(n * WIDTH);
    for v in &mut pixels {
        *v = (*v - 0.5) * 2.;
    }
    let mut x = w.linear(0, &pixels);
    let mut ax = [0.; WIDTH];
    let mut ay = [0.; WIDTH];
    for (row, xy) in x
        .as_chunks_mut::<WIDTH>()
        .0
        .iter_mut()
        .zip(pos.as_chunks::<2>().0.iter())
    {
        w.lookup(0, xy[0].try_into()?, &mut ax)?;
        w.lookup(1, xy[1].try_into()?, &mut ay)?;
        for j in 0..WIDTH {
            row[j] += ax[j] + ay[j];
        }
    }
    let freq = w.floats("unsqueeze_3");
    let norms = w.norms();
    for l in 0..16 {
        let base = 1 + 7 * l;
        let scale = &norms[7 * l..];
        let mut h = x.clone();
        rms(&mut h, scale[0], 1e-6);
        let mut q = w.linear(base, &h);
        let mut k = w.linear(base + 1, &h);
        let mut v = w.linear(base + 2, &h);
        rms(&mut q, scale[1], 1e-6);
        rms(&mut k, scale[2], 1e-6);
        rms(&mut v, scale[3], 1e-6);
        rotate_2d(&mut q, pos, freq);
        rotate_2d(&mut k, pos, freq);
        let mut a = w.linear(base + 3, &attention(&q, &k, &v, HEADS, D, false));
        rms(&mut a, scale[4], 1e-6);
        residual(&mut x, &a);
        h.copy_from_slice(&x);
        rms(&mut h, scale[5], 1e-6);
        let mut gate = w.linear(base + 4, &h);
        let up = w.linear(base + 5, &h);
        gate.par_iter_mut()
            .zip(up.par_iter())
            .for_each(|(g, u)| *g = gelu(*g) * u);
        let mut delta = w.linear(base + 6, &gate);
        rms(&mut delta, scale[6], 1e-6);
        residual(&mut x, &delta);
    }
    let mut pooled = vec![0.; p.tokens * WIDTH];
    for (xy, row) in pos
        .as_chunks::<2>()
        .0
        .iter()
        .zip(x.as_chunks::<WIDTH>().0.iter())
    {
        let group = (xy[1] / 3 * (width / 3) + xy[0] / 3) as usize;
        residual(&mut pooled[group * WIDTH..(group + 1) * WIDTH], row);
    }
    for v in &mut pooled {
        *v = *v / 9. * 27.712812;
    }
    rms(&mut pooled, norms[112], 1e-6);
    Ok(linear(
        &pooled,
        w.floats("embed_vision.embedding_projection.weight"),
        WIDTH,
    ))
}
