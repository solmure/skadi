use super::{math::*, weights::Weights};
use crate::inputs::{DIM, HIDDEN, Prepared, checked_embedding};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

const LAYERS: usize = 24;
const EPS: f32 = 1e-6;

#[cfg(all(test, feature = "onnx"))]
pub(super) mod gates;
#[cfg(test)]
mod rotary;
#[cfg(test)]
mod strided;

fn merge(w: &Weights, input: &Prepared) -> Result<Vec<f32>> {
    let mut x = vec![0.; input.ids.len() * HIDDEN];
    let mut media = [
        input.images.as_chunks::<HIDDEN>().0.iter(),
        input.videos.as_chunks::<HIDDEN>().0.iter(),
        input.sounds.as_chunks::<HIDDEN>().0.iter(),
    ];
    for (&id, row) in input
        .ids
        .iter()
        .zip(x.as_chunks_mut::<HIDDEN>().0.iter_mut())
    {
        if let Some(i) = [258880, 258884, 258881].iter().position(|&t| t == id) {
            row.copy_from_slice(media[i].next().context("Missing media row")?);
        } else {
            w.lookup(0, id.try_into()?, row)?;
        }
    }
    ensure!(media.iter().all(|m| m.len() == 0), "Excess media features");
    Ok(x)
}

fn attend(
    w: &Weights,
    layer: usize,
    x: &[f32],
    lengths: &[usize],
    #[cfg(test)] tables: Option<&[rotary::Table; 2]>,
) -> Vec<f32> {
    let sliding = !(layer + 1).is_multiple_of(6);
    let (d, kind) = if sliding {
        (256, "sliding")
    } else {
        (512, "full")
    };
    let freq = w.floats(&format!("model.rotary_emb.{kind}_attention_inv_freq"));
    #[cfg(test)]
    let table = tables.map(|pair| &pair[usize::from(!sliding)]);
    let mut qkv = w.linear(1 + 6 * layer, x);
    let width = d * 4 + 1024;
    // Two normalization marks, then five marks per sequence. Only the
    // calling thread reads the clock, including the join of each Rayon job.
    #[cfg(test)]
    let mut marks = w
        .profile
        .as_ref()
        .and_then(|p| p.attention.as_ref())
        .map(|log| (log, Vec::with_capacity(2 + 5 * lengths.len())));
    macro_rules! mark {
        () => {
            #[cfg(test)]
            if let Some((_, times)) = &mut marks {
                times.push(std::time::Instant::now());
            }
        };
    }
    mark!();
    rms(&mut qkv, w.floats(&format!("model.ones_{d}")), EPS);
    mark!();
    let scale = w.floats(&format!("model.layers.{layer}.attn.qkv_norm.weight"));
    // Share projections across the batch, but reset positions and attention
    // at sequence boundaries. Padding tokens never enter the backbone.
    let mut heads = Vec::with_capacity(x.len() / HIDDEN * 4 * d);
    let mut remaining = qkv.as_mut_slice();
    for &n in lengths {
        let (sequence, rest) = remaining.split_at_mut(n * width);
        remaining = rest;
        mark!();
        sequence
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(i, row)| {
                for (v, s) in row.iter_mut().zip(scale) {
                    *v *= s;
                }
                for h in row[..width - 512].chunks_exact_mut(d) {
                    #[cfg(test)]
                    if let Some(table) = table {
                        table.rotate(h, i);
                        continue;
                    }
                    rotate(h, i, freq);
                }
            });
        mark!();
        #[cfg(test)]
        if w.strided_attention {
            mark!(); // No split. Keep the profile intervals aligned.
            let output = strided::attention(sequence, d, sliding);
            mark!();
            heads.extend(output);
            mark!();
            continue;
        }
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        for row in sequence.chunks_exact(width) {
            q.extend_from_slice(&row[..4 * d]);
            k.extend_from_slice(&row[4 * d..4 * d + 512]);
            v.extend_from_slice(&row[4 * d + 512..]);
        }
        mark!();
        let output = attention(&q, &k, &v, 4, d, sliding);
        mark!();
        heads.extend(output);
        mark!();
    }
    #[cfg(test)]
    if let Some((log, times)) = marks {
        log.lock().unwrap().push((layer, times));
    }
    w.linear(2 + 6 * layer, &heads)
}

fn feed_forward_gate(ff: &mut [f32]) {
    ff.par_chunks_mut(4096).for_each(|row| {
        let (gate, up) = row.split_at_mut(2048);
        for (g, u) in gate.iter_mut().zip(up) {
            *g = gelu(*g) * *u;
        }
    });
}

fn compact(ff: &mut Vec<f32>) {
    let tokens = ff.len() / 4096;
    for i in 1..tokens {
        ff.copy_within(i * 4096..i * 4096 + 2048, i * 2048);
    }
    ff.truncate(tokens * 2048);
}

fn layer_gate(gate: &mut [f32], ple: &[f32], layer: usize) {
    gate.par_chunks_mut(HIDDEN)
        .zip(ple.par_chunks(LAYERS * HIDDEN))
        .for_each(|(row, proj)| {
            for (v, p) in row.iter_mut().zip(&proj[layer * HIDDEN..]) {
                *v = gelu(*v) * p;
            }
        });
}

fn run_feed_forward_gate(_w: &Weights, ff: &mut Vec<f32>) {
    #[cfg(all(test, feature = "onnx"))]
    if let Some(log) = &_w.gates {
        return log.feed_forward(ff);
    }
    feed_forward_gate(ff);
    compact(ff);
}

fn run_layer_gate(_w: &Weights, gate: &mut [f32], ple: &[f32], layer: usize) {
    #[cfg(all(test, feature = "onnx"))]
    if let Some(log) = &_w.gates {
        return log.per_layer(gate, ple, layer);
    }
    layer_gate(gate, ple, layer);
}

pub fn embed(w: &Weights, batch: &[Prepared], dim: usize) -> Result<Vec<Vec<f32>>> {
    let lengths: Vec<_> = batch.iter().map(|p| p.ids.len()).collect();
    #[cfg(test)]
    let tables = w.cache_rotations.then(|| rotary::tables(w, &lengths));
    let mut x = Vec::with_capacity(lengths.iter().sum::<usize>() * HIDDEN);
    for input in batch {
        x.extend(merge(w, input)?);
    }
    let mut ple = w.linear(0, &x);
    rms(
        &mut ple,
        w.floats("model.ple.per_layer_projection_norm.weight"),
        0.000512,
    );
    // Each fused skip node normalizes the unscaled residual. The next
    // block receives both this normalized input and a separately scaled skip.
    let mut skips = w.nodes.iter().enumerate().filter(|(_, node)| {
        node.op_type == "SkipSimplifiedLayerNormalization"
            && !node.input[2].contains("pre_feedforward")
    });
    let mut norm = x.clone();
    rms(
        &mut norm,
        w.floats("model.layers.0.input_layernorm.weight"),
        EPS,
    );
    for l in 0..LAYERS {
        let weight = |name: &str| w.floats(&format!("model.layers.{l}.{name}.weight"));
        let base = 1 + 6 * l;
        let mut a = attend(
            w,
            l,
            &norm,
            &lengths,
            #[cfg(test)]
            tables.as_ref(),
        );
        rms(&mut a, weight("post_attention_layernorm"), EPS);
        residual(&mut x, &a);
        norm.copy_from_slice(&x);
        rms(&mut norm, weight("pre_feedforward_layernorm"), EPS);
        let mut ff = w.linear(base + 2, &norm);
        run_feed_forward_gate(w, &mut ff);
        let mut delta = w.linear(base + 3, &ff);
        rms(&mut delta, weight("post_feedforward_layernorm"), EPS);
        residual(&mut x, &delta);
        let mut gate = w.linear(base + 4, &x);
        run_layer_gate(w, &mut gate, &ple, l);
        let mut proj = w.linear(base + 5, &gate);
        rms(&mut proj, weight("ple.post_per_layer_input_norm"), EPS);
        residual(&mut x, &proj);
        let (index, node) = skips.next().context("Missing layer norm")?;
        let eps = node
            .attribute
            .iter()
            .find(|a| a.name == "epsilon")
            .context("Missing epsilon")?
            .f;
        norm.copy_from_slice(&x);
        rms(&mut norm, w.floats(&node.input[2]), eps);
        if l + 1 < LAYERS {
            let scale = w.scalar(&w.nodes[index + 1].input[1]);
            for v in &mut x {
                *v *= scale;
            }
        }
    }
    let projected = w.linear(1 + 6 * LAYERS, &norm);
    let mut rows = projected.as_slice();
    lengths
        .into_iter()
        .map(|n| {
            let (sequence, rest) = rows.split_at(n * DIM);
            rows = rest;
            pool(sequence, dim)
        })
        .collect()
}

fn pool(projected: &[f32], dim: usize) -> Result<Vec<f32>> {
    let mut pooled = vec![0.; DIM];
    for row in projected.as_chunks::<DIM>().0.iter() {
        residual(&mut pooled, row);
    }
    for v in &mut pooled {
        *v /= (projected.len() / DIM) as f32;
    }
    pooled.truncate(dim);
    let length = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
    ensure!(
        length > 0. && length.is_finite(),
        "Invalid pooled embedding"
    );
    for v in &mut pooled {
        *v /= length;
    }
    if dim == DIM {
        checked_embedding(&pooled)?;
    }
    Ok(pooled)
}
