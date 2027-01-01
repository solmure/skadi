//! Test-only, request-local RoPE. Each sequence indexes the same prefix.
use super::*;

pub(super) struct Table {
    width: usize,
    rows: Vec<f32>,
}

impl Table {
    fn new(freq: &[f32], positions: usize) -> Self {
        let width = 2 * freq.len();
        let mut rows = vec![0.; positions * width];
        for (pos, row) in rows.chunks_exact_mut(width).enumerate() {
            let (sin, cos) = row.split_at_mut(freq.len());
            for (i, f) in freq.iter().enumerate() {
                (sin[i], cos[i]) = (*f * pos as f32).sin_cos();
            }
        }
        Self { width, rows }
    }

    pub(super) fn rotate(&self, head: &mut [f32], pos: usize) {
        let row = &self.rows[pos * self.width..(pos + 1) * self.width];
        let (sin, cos) = row.split_at(self.width / 2);
        let (a, b) = head.split_at_mut(sin.len());
        for ((x, y), (&s, &c)) in a.iter_mut().zip(b).zip(sin.iter().zip(cos)) {
            (*x, *y) = (*x * c - *y * s, *x * s + *y * c);
        }
    }
}

pub(super) fn tables(w: &Weights, lengths: &[usize]) -> [Table; 2] {
    let longest = lengths.iter().copied().max().unwrap_or_default();
    ["sliding", "full"].map(|kind| {
        Table::new(
            w.floats(&format!("model.rotary_emb.{kind}_attention_inv_freq")),
            longest,
        )
    })
}

fn check(table: &Table, freq: &[f32], width: usize) {
    let input = (0..width)
        .map(|i| (i as f32 - 91.) / 23.)
        .collect::<Vec<_>>();
    for pos in 0..table.rows.len() / table.width {
        let mut expected = input.clone();
        let mut actual = input.clone();
        rotate(&mut expected, pos, freq);
        table.rotate(&mut actual, pos);
        assert!(
            expected
                .iter()
                .zip(actual)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "Mismatch at position {pos}"
        );
    }
}

#[test]
fn partial_rotation_keeps_the_suffix() {
    let freq = [1., 0.75, 0.01, 0.];
    check(&Table::new(&freq, 33), &freq, 16);
}

#[test]
#[ignore = "requires pinned Q4 backbone and tokenizer"]
fn q4_rotary_arithmetic() -> Result<()> {
    let root = std::env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let engine = crate::Engine::open(std::path::Path::new(&root), "q4", 1)?;
    let w = &engine.model.backbone;
    let pair = tables(w, &[16, 820, 32]);
    for (table, (kind, d)) in pair.iter().zip([("sliding", 256), ("full", 512)]) {
        let freq = w.floats(&format!("model.rotary_emb.{kind}_attention_inv_freq"));
        ensure!(table.rows.len() == 820 * 2 * freq.len());
        check(table, freq, d);
        println!(
            "{}",
            serde_json::json!({"kind": kind,"head":d,"frequencies":freq.len(),
            "positions":820,"bytes":table.rows.len()*size_of::<f32>(),"bits_equal":true})
        );
    }
    Ok(())
}
