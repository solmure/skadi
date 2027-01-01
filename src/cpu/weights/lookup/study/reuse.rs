//! Hold arithmetic and packing fixed while varying traversal or tile shape.
use super::*;

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_reuse_trial() -> Result<()> {
    run(&[16, 128], false, Trial::Reuse)
}

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_reuse_order_check() -> Result<()> {
    run(&[16, 128], true, Trial::Reuse)
}

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_wide_trial() -> Result<()> {
    run(&[16, 128], false, Trial::Wide)
}

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_wide_order_check() -> Result<()> {
    run(&[16, 128], true, Trial::Wide)
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [2, 1, 0],
    [1, 2, 0],
    [0, 2, 1],
    [2, 0, 1],
    [1, 0, 2],
];

#[derive(Default, serde::Serialize)]
struct Sample {
    total_ns: [u128; 6],
    conversion_ns: [u128; 6],
}

fn project(m: &w4a8::Columns, input: &[f32], method: &str) -> (Vec<f32>, Duration) {
    match method {
        "simd" => m.project_vector_input(input, false),
        "partition" => m.partitioned::<false>(input),
        "reuse" => m.partitioned::<true>(input),
        "wide" => m.project_wide(input),
        _ => unreachable!(),
    }
}

pub(super) fn compare(
    w: &Weights,
    ids: &[usize],
    matrices: &[w4a8::Columns],
    x: &[f32],
    row_counts: &[usize],
    trial: Trial,
) -> Result<()> {
    match trial {
        Trial::Reuse => sweeps(
            w,
            ids,
            matrices,
            x,
            row_counts,
            ["simd", "partition", "reuse"],
            ORDERS,
        ),
        Trial::Wide => sweeps(
            w,
            ids,
            matrices,
            x,
            row_counts,
            ["simd", "wide"],
            [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        ),
        _ => unreachable!(),
    }
}

fn sweeps<const N: usize>(
    w: &Weights,
    ids: &[usize],
    matrices: &[w4a8::Columns],
    x: &[f32],
    row_counts: &[usize],
    methods: [&str; N],
    schedule: [[usize; N]; 6],
) -> Result<()> {
    ensure!(ids.len() == 38 && ids.len() == matrices.len());
    // Check both input lengths before timing either one.
    for &rows in row_counts {
        for (&i, m) in ids.iter().zip(matrices) {
            let p = &w.matrices[i];
            let input = &x[..rows * p.width];
            let expected = project(m, input, methods[0]).0;
            ensure!(expected.len() == rows * p.rows && expected.iter().all(|v| v.is_finite()));
            for name in &methods[1..] {
                let actual = project(m, input, name).0;
                ensure!(
                    expected.len() == actual.len()
                        && expected
                            .iter()
                            .zip(actual)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name} changed matrix {i} at {rows} rows"
                );
            }
        }
    }
    for &rows in row_counts {
        let mut samples: Vec<[Sample; N]> = ids
            .iter()
            .map(|_| std::array::from_fn(|_| Sample::default()))
            .collect();
        let mut totals = [[0u128; 6]; N];
        for (pass, order) in schedule.iter().enumerate() {
            for &method in order {
                let sweep = Instant::now();
                for ((&i, m), group) in ids.iter().zip(matrices).zip(&mut samples) {
                    let input = &x[..rows * w.matrices[i].width];
                    let start = Instant::now();
                    let (out, conversion) = project(m, input, methods[method]);
                    drop(black_box(out));
                    group[method].total_ns[pass] = start.elapsed().as_nanos();
                    group[method].conversion_ns[pass] = conversion.as_nanos();
                }
                totals[method][pass] = sweep.elapsed().as_nanos();
            }
        }
        let orders = schedule.map(|order| order.map(|i| methods[i]).to_vec());
        let mut summary = json!({"rows":rows, "orders":orders, "bits_equal":true});
        for (name, times) in methods.into_iter().zip(totals) {
            summary[name] = json!(times);
        }
        println!("{summary}");
        for (&i, sample) in ids.iter().zip(samples) {
            let p = &w.matrices[i];
            let mut record = json!({"rows":rows, "index":i, "k":p.width, "n":p.rows});
            for (name, times) in methods.into_iter().zip(sample) {
                record[name] = json!(times);
            }
            println!("{record}");
        }
    }
    Ok(())
}
