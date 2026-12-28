use super::{
    Prepared, Processor, Workload, checked_embedding, embed, environment, finish_tokens, suffix,
};
use anyhow::{Context, Result, anyhow, ensure};
use onnx_protobuf::{ModelProto, ValueInfoProto, tensor_proto::DataType};
use ort::{session::Session, value::Tensor};
use protobuf::Message;
use serde_json::json;
use std::{collections::HashSet, fs, path::Path};

const FULL: &str = "/model/attention_bias/full/Where/output_0";
const SLIDING: &str = "/model/attention_bias/sliding/Where/output_0";

// Preserve the export's operators and constants. Trim all descendants and
// unrelated branches so this probe doesn't load a second copy of the weights.
fn mask_graph(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut model = ModelProto::parse_from_bytes(bytes)?;
    let graph = model.graph.as_mut().context("Missing backbone graph")?;
    let mut needed = HashSet::from([FULL.to_owned(), SLIDING.to_owned()]);
    graph.node.reverse();
    graph.node.retain(|node| {
        let keep = node.output.iter().any(|n| needed.contains(n));
        if keep {
            needed.extend(node.input.iter().cloned());
        }
        keep
    });
    graph.node.reverse();
    graph.input.retain(|v| needed.contains(&v.name));
    graph.initializer.retain(|v| needed.contains(&v.name));
    ensure!(
        graph.initializer.iter().all(|v| v.external_data.is_empty()),
        "Expected inline mask constants"
    );
    graph.value_info.clear();
    graph.output = [FULL, SLIDING]
        .into_iter()
        .map(|name| {
            let mut info = ValueInfoProto::new();
            info.name = name.to_owned();
            info.type_
                .mut_or_insert_default()
                .mut_tensor_type()
                .elem_type = DataType::FLOAT as i32;
            info
        })
        .collect();
    Ok(model.write_to_bytes()?)
}

fn check_masks(session: &mut Session, input: &Prepared, width: usize) -> Result<()> {
    let valid = input.ids.len();
    let mut ids = input.ids.clone();
    ids.resize(width, 0);
    let mut mask = vec![0i64; width];
    mask[..valid].fill(1);
    let out = session.run(ort::inputs![
        "input_ids"=>Tensor::from_array(([1,width],ids))?,
        "attention_mask"=>Tensor::from_array(([1,width],mask))?
    ])?;
    for (name, sliding) in [(FULL, false), (SLIDING, true)] {
        let (shape, bias) = out[name].try_extract_tensor::<f32>()?;
        let rows = if sliding { width } else { 1 };
        ensure!(
            **shape == [1, 1, rows as i64, width as i64],
            "Unexpected {name} shape {shape:?}"
        );
        for (q, row) in bias.chunks_exact(width).enumerate() {
            let keys = crate::attention::visible_keys(q, valid, sliding);
            for (k, &value) in row.iter().enumerate() {
                let expected = if keys.contains(&k) { 0. } else { f32::MIN };
                ensure!(
                    value == expected,
                    "{name} mismatch at query {q}, key {k}, length {valid}, width {width}"
                );
            }
        }
    }
    Ok(())
}

pub fn run(root: &Path, grade: &str, threads: usize) -> Result<()> {
    let env = environment()?;
    let (processor, mut backbone) =
        Processor::load(&env, root, grade, threads, Workload::Backbone)?;
    let graph = root
        .join("onnx")
        .join(format!("model_{}.onnx", suffix(grade)?));
    let bytes = mask_graph(&fs::read(graph)?)?;
    let mut masks = Session::builder(&env)?
        .with_intra_threads(1)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_memory(&bytes)?;
    let train = processor
        .tokenizer
        .encode("train", false)
        .map_err(|e| anyhow!("{e}"))?;
    let filler = i64::from(*train.get_ids().first().context("Missing train token")?);
    for n in 511..=514 {
        let mut input = Prepared {
            ids: vec![2, 1],
            ..Default::default()
        };
        finish_tokens(&mut input.ids, Some(n), filler)?;
        check_masks(&mut masks, &input, n)?;
        if n < 514 {
            check_masks(&mut masks, &input, 514)?;
        }
        let vector = embed(&mut backbone, &[&input])?.remove(0);
        println!(
            "{}",
            json!({"grade":grade,"tokens":n,"masks":"pass","norm":checked_embedding(&vector)?,"embedding":vector})
        );
    }
    Ok(())
}
