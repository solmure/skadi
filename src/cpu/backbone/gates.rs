//! Test-only timings. Each span includes the Rayon join, never a sum of worker times.
use super::*;
use std::{sync::Mutex, time::Instant};

mod audit;
mod select;
#[cfg(feature = "retrieval")]
pub(in crate::cpu) use select::endpoints::fused::pack_row;
pub(in crate::cpu) mod vector;

pub(in crate::cpu) enum Mode {
    Profile(Log),
    Audit(Mutex<[audit::Audit; 2]>),
    Vector,
    Selective(Option<[Mutex<select::Counts>; 2]>),
    #[cfg(feature = "retrieval")]
    Endpoints {
        simd: bool,
        audit: Option<[Mutex<select::endpoints::Audit>; 2]>,
    },
    #[cfg(feature = "retrieval")]
    Fused {
        simd: bool,
        audit: bool,
    },
    #[cfg(feature = "retrieval")]
    Trace(crate::cpu::weights::Trace),
}

impl Mode {
    pub(in crate::cpu) fn feed_forward(&self, ff: &mut Vec<f32>) {
        match self {
            // The down projection consumes both halves directly in this test.
            #[cfg(feature = "retrieval")]
            Self::Fused { .. } => return,
            #[cfg(feature = "retrieval")]
            Self::Endpoints { simd, audit } => ff.par_chunks_mut(4096).for_each(|row| {
                let (gate, up) = row.split_at_mut(2048);
                select::endpoints::row::<2048>(
                    gate,
                    up,
                    *simd,
                    audit.as_ref().map(|logs| &logs[0]),
                );
            }),
            Self::Selective(audit) => ff.par_chunks_mut(4096).for_each(|row| {
                let (gate, up) = row.split_at_mut(2048);
                select::row::<2048>(gate, up, audit.as_ref().map(|logs| &logs[0]));
            }),
            Self::Profile(log) => return log.feed_forward(ff),
            #[cfg(feature = "retrieval")]
            Self::Trace(trace) => {
                let mut other = ff.clone();
                Self::Vector.feed_forward(&mut other);
                trace.save(other);
                feed_forward_gate(ff);
            }
            Self::Audit(data) => {
                data.lock().unwrap()[0].check(
                    ff.as_chunks::<4096>().0.iter().map(|r| r.split_at(2048)),
                    2048,
                );
                feed_forward_gate(ff);
            }
            Self::Vector => ff.par_chunks_mut(4096).for_each(|row| {
                let (gate, up) = row.split_at_mut(2048);
                vector::apply(gate, up);
            }),
        }
        compact(ff);
    }

    pub(super) fn per_layer(&self, gate: &mut [f32], ple: &[f32], layer: usize) {
        let range = layer * HIDDEN..(layer + 1) * HIDDEN;
        match self {
            #[cfg(feature = "retrieval")]
            Self::Fused { .. } => Self::Endpoints {
                simd: true,
                audit: None,
            }
            .per_layer(gate, ple, layer),
            #[cfg(feature = "retrieval")]
            Self::Endpoints { simd, audit } => gate
                .par_chunks_mut(HIDDEN)
                .zip(ple.par_chunks(LAYERS * HIDDEN))
                .for_each(|(row, proj)| {
                    select::endpoints::row::<HIDDEN>(
                        row,
                        &proj[range.clone()],
                        *simd,
                        audit.as_ref().map(|logs| &logs[1]),
                    )
                }),
            Self::Selective(audit) => gate
                .par_chunks_mut(HIDDEN)
                .zip(ple.par_chunks(LAYERS * HIDDEN))
                .for_each(|(row, proj)| {
                    select::row::<HIDDEN>(
                        row,
                        &proj[range.clone()],
                        audit.as_ref().map(|logs| &logs[1]),
                    )
                }),
            Self::Profile(log) => log.per_layer(gate, ple, layer),
            #[cfg(feature = "retrieval")]
            Self::Trace(trace) => {
                let mut other = gate.to_vec();
                Self::Vector.per_layer(&mut other, ple, layer);
                trace.save(other);
                layer_gate(gate, ple, layer);
            }
            Self::Audit(data) => {
                let rows = gate
                    .as_chunks::<HIDDEN>()
                    .0
                    .iter()
                    .map(|row| row.as_slice())
                    .zip(
                        ple.as_chunks::<{ LAYERS * HIDDEN }>()
                            .0
                            .iter()
                            .map(|row| &row[range.clone()]),
                    );
                data.lock().unwrap()[1].check(rows, HIDDEN);
                layer_gate(gate, ple, layer);
            }
            Self::Vector => gate
                .par_chunks_mut(HIDDEN)
                .zip(ple.par_chunks(LAYERS * HIDDEN))
                .for_each(|(row, proj)| vector::apply(row, &proj[range.clone()])),
        }
    }
}

pub(in crate::cpu) struct Log {
    split: bool,
    // Start, end of GELU (split only), end of product, end of compaction.
    spans: Mutex<Vec<[Instant; 4]>>,
}

impl Log {
    pub(in crate::cpu) fn new(split: bool) -> Self {
        Self {
            split,
            spans: Mutex::new(Vec::with_capacity(2 * LAYERS)),
        }
    }

    pub(super) fn feed_forward(&self, ff: &mut Vec<f32>) {
        let start = Instant::now();
        let activation = if self.split {
            ff.par_chunks_mut(4096).for_each(|row| {
                for g in &mut row[..2048] {
                    *g = gelu(*g);
                }
            });
            let activation = Instant::now();
            ff.par_chunks_mut(4096).for_each(|row| {
                let (gate, up) = row.split_at_mut(2048);
                for (g, u) in gate.iter_mut().zip(up) {
                    *g *= *u;
                }
            });
            activation
        } else {
            feed_forward_gate(ff);
            start
        };
        let product = Instant::now();
        compact(ff);
        let end = Instant::now();
        self.spans
            .lock()
            .unwrap()
            .push([start, activation, product, end]);
    }

    pub(super) fn per_layer(&self, gate: &mut [f32], ple: &[f32], layer: usize) {
        let start = Instant::now();
        let activation = if self.split {
            gate.par_chunks_mut(HIDDEN).for_each(|row| {
                for g in row {
                    *g = gelu(*g);
                }
            });
            let activation = Instant::now();
            gate.par_chunks_mut(HIDDEN)
                .zip(ple.par_chunks(LAYERS * HIDDEN))
                .for_each(|(row, proj)| {
                    for (v, p) in row.iter_mut().zip(&proj[layer * HIDDEN..]) {
                        *v *= p;
                    }
                });
            activation
        } else {
            layer_gate(gate, ple, layer);
            start
        };
        let product = Instant::now();
        self.spans
            .lock()
            .unwrap()
            .push([start, activation, product, product]);
    }

    pub(in crate::cpu) fn take(
        &mut self,
        projections: &[(usize, Instant, Instant)],
    ) -> Result<[[u128; 3]; 2]> {
        let spans = self.spans.get_mut().unwrap();
        ensure!(spans.len() == 2 * LAYERS && projections.len() == 6 * LAYERS + 2);
        let mut totals = [[0; 3]; 2];
        for (i, span) in spans.drain(..).enumerate() {
            // Each layer starts at 1 + 6 * layer. Its two gates follow
            // projections 2 and 4 within that layer (zero based).
            let before = 1 + 6 * (i / 2) + 2 + 2 * (i % 2);
            ensure!(
                projections[before].2 <= span[0]
                    && span.is_sorted()
                    && span[3] <= projections[before + 1].1,
                "Misplaced gate {i}"
            );
            for (sum, part) in totals[i % 2].iter_mut().zip(span.windows(2)) {
                *sum += (part[1] - part[0]).as_nanos();
            }
        }
        Ok(totals)
    }
}

#[test]
fn split_and_fused_preserve_each_gate_value() {
    let values = |n| {
        (0..n)
            .map(|i| (i % 251) as f32 / 13. - 9.)
            .collect::<Vec<_>>()
    };
    let rows = 3;
    let mut ff = values(rows * 4096);
    let mut gate = values(rows * HIDDEN);
    let ple = values(rows * LAYERS * HIDDEN);
    let (input, original) = (ff.clone(), gate.clone());
    feed_forward_gate(&mut ff);
    compact(&mut ff);
    layer_gate(&mut gate, &ple, LAYERS - 1);
    for split in [false, true] {
        let log = Log::new(split);
        let mut x = input.clone();
        let mut y = original.clone();
        log.feed_forward(&mut x);
        log.per_layer(&mut y, &ple, LAYERS - 1);
        assert_eq!(x, ff);
        assert_eq!(y, gate);
    }
}
