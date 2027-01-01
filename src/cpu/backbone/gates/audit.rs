//! Compare on identical inputs without feeding any approximation to the next layer.
use super::*;
use serde_json::{Value, json};

#[derive(Default)]
struct Error {
    max: f32,
    squared: f64,
    norm: f64,
}

impl Error {
    fn record(&mut self, reference: f32, actual: f32) {
        assert!(reference.is_finite() && actual.is_finite());
        let delta = actual - reference;
        self.max = self.max.max(delta.abs());
        self.squared += f64::from(delta).powi(2);
        self.norm += f64::from(reference).powi(2);
    }

    fn report(&self) -> Value {
        assert!(self.norm > 0.);
        json!({"max_abs":self.max,"relative_l2":(self.squared/self.norm).sqrt()})
    }
}

#[derive(Default)]
pub(in crate::cpu) struct Audit {
    layers: usize,
    lanes: usize,
    fallback: usize,
    activation: Error,
    product: Error,
    changed_values: usize,
    changed_scales: usize,
}

impl Audit {
    pub(super) fn check<'a>(
        &mut self,
        rows: impl Iterator<Item = (&'a [f32], &'a [f32])>,
        width: usize,
    ) {
        let mut control = Vec::new();
        let mut candidate = Vec::new();
        let ones = vec![1.; width];
        for (x, factor) in rows {
            assert_eq!(x.len(), width);
            let mut y = x.to_vec();
            vector::apply(&mut y, &ones);
            let mut product = x.to_vec();
            vector::apply(&mut product, factor);
            for i in 0..width {
                self.fallback += usize::from(vector::fallback(x[i]));
                let original = gelu(x[i]);
                assert_eq!(y[i].to_bits(), vector::portable(x[i]).to_bits());
                assert_eq!(product[i].to_bits(), (y[i] * factor[i]).to_bits());
                self.activation.record(original, y[i]);
                let expected = original * factor[i];
                self.product.record(expected, product[i]);
                control.push(expected);
            }
            candidate.extend(product);
        }
        assert!(self.activation.max <= 1e-6, "GELU error exceeds screen");
        let (values, scales) =
            crate::cpu::weights::quantization_changes(&control, &candidate, width);
        self.layers += 1;
        self.lanes += control.len();
        self.changed_values += values;
        self.changed_scales += scales;
    }

    pub(in crate::cpu) fn report(&self, width: usize, tokens: usize) -> Value {
        assert_eq!(self.layers, LAYERS);
        assert_eq!(self.lanes, tokens * width * LAYERS);
        json!({"layers":self.layers, "lanes":self.lanes, "fallback":self.fallback,
            "gelu":self.activation.report(), "product":self.product.report(),
            "changed_values":self.changed_values, "changed_scales":self.changed_scales,
            "blocks":self.lanes / 32})
    }
}
