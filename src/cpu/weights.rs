//! Import just the pinned EG2 exports. Network topology is implemented in Rust.
use crate::inputs::suffix;
use anyhow::{Context, Result, ensure};
use onnx_protobuf::{ModelProto, NodeProto};
use protobuf::Message;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, ops::Range, path::Path};

#[cfg(test)]
mod lookup;
#[cfg(test)]
mod profile;
#[cfg(test)]
#[path = "../../benchmarks/short_text.rs"]
mod short_text;
#[cfg(test)]
mod timings;
#[cfg(test)]
mod w4a8;
#[cfg(all(test, feature = "retrieval"))]
pub(in crate::cpu) use lookup::rounding::asymmetric::{
    code as minmax_code, encode as encode_minmax, parameters as minmax_parameters,
};
#[cfg(all(test, feature = "retrieval", target_arch = "x86_64"))]
pub(in crate::cpu) use w4a8::store_packed;
#[cfg(all(test, feature = "retrieval"))]
pub(super) use w4a8::trace::Trace;
#[cfg(all(test, feature = "onnx"))]
pub(super) use w4a8::{quantization_changes, verify_gate_blocks};

// Count all input rows in the group. See docs/cpu-projections.md for the
// measured crossover between output panels and a fully decoded matrix.
const PANEL_ROWS: usize = 256;

pub fn verified(root: &Path, file: &str) -> Result<Vec<u8>> {
    let digest = include_str!("../../benchmarks/onnx.sha256")
        .lines()
        .filter_map(|s| s.split_once("  "))
        .find(|(_, name)| *name == file)
        .context("Unrecognized EG2 file")?
        .0;
    let bytes = fs::read(root.join(file)).with_context(|| format!("Reading {file}"))?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == digest,
        "Wrong EG2 revision or damaged {file}"
    );
    Ok(bytes)
}

struct Packed {
    data: Range<usize>,
    zeros: Range<usize>,
    scale: String,
    rows: usize,
    width: usize,
}

pub struct Weights {
    #[cfg(all(test, feature = "onnx"))]
    pub(super) gates: Option<super::backbone::gates::Mode>,
    #[cfg(all(test, feature = "onnx"))]
    experiment: Option<lookup::Experiment>,
    #[cfg(test)]
    pub(super) profile: Option<profile::Log>,
    #[cfg(test)]
    pub(super) cache_rotations: bool,
    #[cfg(test)]
    pub(super) strided_attention: bool,
    data: Vec<u8>,
    bits: usize,
    floats: HashMap<String, Vec<f32>>,
    bytes: HashMap<String, Range<usize>>,
    matrices: Vec<Packed>,
    tables: Vec<Packed>,
    pub nodes: Vec<NodeProto>,
}

pub fn attr(node: &NodeProto, key: &str) -> i64 {
    node.attribute
        .iter()
        .find(|a| a.name == key)
        .expect("pinned attribute")
        .i
}

impl Weights {
    pub fn open(root: &Path, grade: &str, part: &str) -> Result<Self> {
        let file = format!("onnx/{part}_{}.onnx", suffix(grade)?);
        let graph = ModelProto::parse_from_bytes(&verified(root, &file)?)?
            .graph
            .into_option()
            .context("Missing graph")?;
        let mut data = verified(root, &format!("{file}_data"))?;
        let external_len = data.len();
        let bits = if grade == "q4" { 4 } else { 8 };
        let mut floats = HashMap::new();
        let mut bytes = HashMap::new();
        for t in graph.initializer {
            let range = if t.external_data.is_empty() {
                let start = data.len();
                data.extend(&t.raw_data);
                start..data.len()
            } else {
                let field = |key: &str| {
                    t.external_data
                        .iter()
                        .find(|entry| entry.key == key)
                        .map(|e| e.value.as_str())
                        .context("Missing tensor metadata")
                };
                ensure!(
                    field("location")? == format!("{}_data", &file[5..]),
                    "Unexpected weight file"
                );
                let start = field("offset")?.parse::<usize>()?;
                let len = field("length")?.parse::<usize>()?;
                let end = start.checked_add(len).context("Tensor offset overflow")?;
                ensure!(end <= external_len, "Tensor outside weights");
                start..end
            };
            if t.data_type == 1 {
                ensure!(range.len() % 4 == 0, "Invalid float storage");
                floats.insert(
                    t.name,
                    data[range]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|v| f32::from_le_bytes(*v))
                        .collect(),
                );
            } else {
                bytes.insert(t.name, range);
            }
        }
        let mut matrices = Vec::new();
        let mut tables = Vec::new();
        for node in &graph.node {
            let table = match node.op_type.as_str() {
                "MatMulNBits" => false,
                "GatherBlockQuantized" => true,
                _ => continue,
            };
            ensure!(
                attr(node, "bits") == bits as i64 && attr(node, "block_size") == 32,
                "Unsupported quantization"
            );
            let scale = node.input[2].clone();
            let scales: &Vec<f32> = floats.get(&scale).context("Missing scales")?;
            let width = if table {
                ensure!(
                    attr(node, "gather_axis") == 0 && attr(node, "quantize_axis") == 1,
                    "Unsupported table"
                );
                if part == "model" { 512 } else { 768 }
            } else {
                attr(node, "K") as usize
            };
            let rows = if table {
                scales.len() / (width / 32)
            } else {
                attr(node, "N") as usize
            };
            let p = Packed {
                data: bytes[&node.input[usize::from(!table)]].clone(),
                zeros: bytes[&node.input[3]].clone(),
                scale,
                width,
                rows,
            };
            ensure!(
                width % 64 == 0
                    && scales.len() == rows * width / 32
                    && p.data.len() == rows * width * bits / 8
                    && p.zeros.len() == scales.len() * bits / 8,
                "Invalid matrix layout"
            );
            if table {
                tables.push(p);
            } else {
                matrices.push(p);
            }
        }
        Ok(Self {
            #[cfg(all(test, feature = "onnx"))]
            experiment: None,
            #[cfg(all(test, feature = "onnx"))]
            gates: None,
            #[cfg(test)]
            profile: None,
            #[cfg(test)]
            cache_rotations: false,
            #[cfg(test)]
            strided_attention: false,
            data,
            bits,
            floats,
            bytes,
            matrices,
            tables,
            nodes: graph.node,
        })
    }

    pub fn floats(&self, name: &str) -> &[f32] {
        &self.floats[name]
    }
    // Some layers share weights under a different layer's name.
    pub fn norms(&self) -> Vec<&[f32]> {
        self.nodes
            .iter()
            .filter(|n| n.op_type == "SimplifiedLayerNormalization")
            .map(|n| self.floats(&n.input[1]))
            .collect()
    }
    pub fn bytes(&self, name: &str) -> &[u8] {
        &self.data[self.bytes[name].clone()]
    }
    pub fn scalar(&self, name: &str) -> f32 {
        self.floats(name)[0]
    }
    fn unpack(&self, p: &Packed, index: usize, out: &mut [f32]) {
        let blocks = p.width / 32;
        let start = index * blocks;
        let b = 4 * self.bits;
        let data = &self.data[p.data.clone()][start * b..(start + blocks) * b];
        let zeros = &self.data[p.zeros.clone()];
        let scales = &self.floats(&p.scale)[start..start + blocks];
        for (j, ((dst, src), &scale)) in out
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(data.chunks_exact(b))
            .zip(scales)
            .enumerate()
        {
            let i = start + j;
            let zero = if self.bits == 8 {
                zeros[i]
            } else {
                (zeros[i / 2] >> (4 * (i % 2))) & 15
            };
            expand(dst, src, zero, scale);
        }
    }
    pub fn lookup(&self, table: usize, index: usize, out: &mut [f32]) -> Result<()> {
        let p = &self.tables[table];
        ensure!(
            index < p.rows && out.len() == p.width,
            "Invalid lookup row {index}"
        );
        self.unpack(p, index, out);
        Ok(())
    }

    pub fn linear(&self, index: usize, x: &[f32]) -> Vec<f32> {
        // Time the whole projection once, including the join of all workers.
        #[cfg(test)]
        let timer = self
            .profile
            .as_ref()
            .map(|log| (log, std::time::Instant::now()));
        let output = self.project_linear(index, x);
        #[cfg(test)]
        if let Some((log, start)) = timer {
            let end = std::time::Instant::now();
            log.events.lock().unwrap().push((index, start, end));
        }
        output
    }

    fn project_linear(&self, index: usize, x: &[f32]) -> Vec<f32> {
        #[cfg(all(test, feature = "onnx"))]
        if let Some(experiment) = &self.experiment {
            return experiment.project(self, index, x);
        }
        let p = &self.matrices[index];
        let tokens = x.len() / p.width;
        if (1..=PANEL_ROWS).contains(&tokens) {
            self.short_linear(p, x)
        } else {
            self.dense_linear(p, x)
        }
    }

    // A short sequence has too few input rows to distribute well. Split
    // output columns instead, keeping the full reduction in the same GEMM.
    fn short_linear(&self, p: &Packed, x: &[f32]) -> Vec<f32> {
        let tokens = x.len() / p.width;
        // Up to 256 KiB of decoded weights per worker for the pinned shapes.
        let cols = (65536 / p.width).clamp(1, 128).min(p.rows);
        let panels = p.rows.div_ceil(cols);
        let per_worker = panels.div_ceil(rayon::current_num_threads());
        let panel_len = tokens * cols;
        let mut partial = vec![0.; tokens * p.rows];
        partial
            .par_chunks_mut(per_worker * panel_len)
            .enumerate()
            .for_each(|(worker, output)| {
                let mut weights = vec![0.; cols * p.width];
                for (i, panel) in output.chunks_mut(panel_len).enumerate() {
                    let start = (worker * per_worker + i) * cols;
                    let active = panel.len() / tokens;
                    let tile = &mut weights[..active * p.width];
                    for (j, row) in tile.chunks_exact_mut(p.width).enumerate() {
                        self.unpack(p, start + j, row);
                    }
                    super::math::gemm(x, tile, panel, p.width, true);
                }
            });
        // Panels own disjoint storage during multiplication. Restore the
        // token-major layout without sharing mutable rows between workers.
        let mut y = vec![0.; partial.len()];
        for (i, panel) in partial.chunks(panel_len).enumerate() {
            let active = panel.len() / tokens;
            let start = i * cols;
            for (row, values) in y.chunks_exact_mut(p.rows).zip(panel.chunks_exact(active)) {
                row[start..start + active].copy_from_slice(values);
            }
        }
        y
    }

    fn dense_linear(&self, p: &Packed, x: &[f32]) -> Vec<f32> {
        let mut weights = vec![0.; p.rows * p.width];
        weights
            .par_chunks_mut(p.width)
            .enumerate()
            .for_each(|(i, row)| self.unpack(p, i, row));
        super::math::linear(x, &weights, p.width)
    }
}

fn expand(dst: &mut [f32], src: &[u8], zero: u8, scale: f32) {
    let z = zero as f32;
    if src.len() == 32 {
        for (x, &v) in dst.iter_mut().zip(src) {
            *x = (v as f32 - z) * scale;
        }
    } else {
        for (pair, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            pair[0] = ((v & 15) as f32 - z) * scale;
            pair[1] = ((v >> 4) as f32 - z) * scale;
        }
    }
}

#[test]
fn packed_blocks_use_low_nibble_first() {
    let mut row = [0.; 32];
    expand(&mut row, &[0x1f; 16], 8, 0.5);
    assert_eq!(&row[..4], &[3.5, -3.5, 3.5, -3.5]);
    expand(&mut row, &[0xff; 32], 128, 0.25);
    assert_eq!(row, [31.75; 32]);
}

#[test]
fn short_projection_matches_dense_across_panel_and_dispatch_boundaries() {
    // Two full panels and a partial one. Use nonuniform zero points and
    // scales so row and nibble indexing mistakes change the answer.
    let (rows, width) = (265, 64);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for bits in [4, 8] {
        let packed = rows * width * bits / 8;
        let total = packed + packed / 32;
        let name = String::from("scale");
        let scales = (0..rows * width / 32)
            .map(|i| (1 + i % 11) as f32 / 128.)
            .collect();
        let w = Weights {
            #[cfg(feature = "onnx")]
            experiment: None,
            #[cfg(feature = "onnx")]
            gates: None,
            profile: None,
            cache_rotations: false,
            strided_attention: false,
            bits,
            data: (0..total).map(|i| (i * 31 + i / 7) as u8).collect(),
            floats: HashMap::from([(name.clone(), scales)]),
            matrices: vec![Packed {
                data: 0..packed,
                zeros: packed..total,
                scale: name,
                rows,
                width,
            }],
            bytes: HashMap::new(),
            tables: vec![],
            nodes: vec![],
        };
        for count in [1, 16, 70, 96, 97, 128, PANEL_ROWS, PANEL_ROWS + 1] {
            let x: Vec<_> = (0..count * width).map(|i| (i % 29) as f32 - 14.).collect();
            pool.install(|| {
                assert_eq!(w.linear(0, &x), w.dense_linear(&w.matrices[0], &x));
            });
        }
    }
}
