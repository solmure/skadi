//! Select independently which gate supplies each block's integers and scale.
//! Both gates see the same incoming values within a run, including any drift
//! caused by earlier selections.
use super::*;
use std::sync::Mutex;

#[derive(Clone, Copy)]
pub(in crate::cpu) enum Source {
    Original,
    Vector,
}

pub(in crate::cpu) struct Trace {
    integers: Source,
    scales: Source,
    pending: Mutex<Option<Vec<f32>>>,
    // One pair of counts per request per gate, in execution order.
    changes: Mutex<Vec<Vec<[usize; 2]>>>,
    lengths: Vec<usize>,
}

impl Trace {
    pub(in crate::cpu) fn new(integers: Source, scales: Source, lengths: Vec<usize>) -> Self {
        Self {
            integers,
            scales,
            lengths,
            pending: Mutex::default(),
            changes: Mutex::default(),
        }
    }

    pub(in crate::cpu) fn save(&self, vector: Vec<f32>) {
        assert!(self.pending.lock().unwrap().replace(vector).is_none());
    }

    pub(in crate::cpu::weights) fn project(
        &self,
        matrix: &Columns,
        index: usize,
        original: &[f32],
    ) -> Vec<f32> {
        let vector = self
            .pending
            .lock()
            .unwrap()
            .take()
            .expect("Missing vector gate");
        let rows = self.lengths.iter().sum::<usize>();
        assert_eq!(original.len(), rows * matrix.width);
        assert_eq!(original.len(), vector.len());
        assert!(original.iter().chain(&vector).all(|x| x.is_finite()));
        let mut tiles = convert(original, matrix.width, Scaling::Block);
        let other = convert(&vector, matrix.width, Scaling::Block);
        let mut changes = vec![[0; 2]; self.lengths.len()];
        let mut row = 0;
        let blocks = matrix.width / 32;
        for (&length, counts) in self.lengths.iter().zip(&mut changes) {
            for _ in 0..length {
                let start = row / ROWS * blocks;
                for i in start..start + blocks {
                    select(
                        &mut tiles[i],
                        &other[i],
                        row % ROWS,
                        self.integers,
                        self.scales,
                        counts,
                    );
                }
                row += 1;
            }
        }
        let mut log = self.changes.lock().unwrap();
        let gate = log.len();
        assert_eq!(index, 4 + 6 * (gate / 2) + 2 * (gate % 2));
        assert_eq!(
            matrix.width,
            if gate.is_multiple_of(2) { 2048 } else { 512 }
        );
        log.push(changes);
        drop(log);
        matrix.project_tiles(&tiles, rows)
    }

    pub(in crate::cpu) fn finish(self) -> Vec<Vec<[usize; 2]>> {
        assert!(self.pending.into_inner().unwrap().is_none());
        let changes = self.changes.into_inner().unwrap();
        assert_eq!(changes.len(), 48);
        changes
    }
}

fn select(
    a: &mut Tile,
    b: &Tile,
    row: usize,
    integers: Source,
    scales: Source,
    counts: &mut [usize; 2],
) {
    counts[0] += a.values[row]
        .iter()
        .zip(&b.values[row])
        .filter(|(x, y)| x != y)
        .count();
    counts[1] += usize::from(a.steps[row] != b.steps[row]);
    if matches!(integers, Source::Vector) {
        a.values[row] = b.values[row];
        // The AVX2 zero-point correction uses the sum of the chosen integers.
        a.sums[row] = b.sums[row];
    }
    if matches!(scales, Source::Vector) {
        a.steps[row] = b.steps[row];
    }
}

#[test]
fn scale_selection_keeps_the_integer_sum() {
    use Source::*;
    for i in [Original, Vector] {
        for s in [Original, Vector] {
            let mut a = Tile::default();
            let mut b = Tile::default();
            a.values[2][5] = 3;
            a.sums[2] = 3;
            a.steps[2] = 0.25;
            b.values[2][5] = -7;
            b.sums[2] = -7;
            b.steps[2] = 0.5;
            let mut changes = [0; 2];
            select(&mut a, &b, 2, i, s, &mut changes);
            assert_eq!(changes, [1, 1]);
            let expected = if matches!(i, Vector) { -7 } else { 3 };
            assert_eq!(a.values[2][5], expected);
            assert_eq!(a.sums[2], i32::from(expected));
            assert_eq!(a.steps[2], if matches!(s, Vector) { 0.5 } else { 0.25 });
        }
    }
}
