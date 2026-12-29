use super::*;
use serde_json::json;
use std::{env, hint::black_box};

#[derive(Default, serde::Serialize)]
struct Drift {
    relative_l2: f64,
    relative_peak: f64,
    max_abs: f64,
}

#[derive(Default, serde::Serialize)]
struct ByteSample {
    vs_panel: Drift,
    vs_fp: Drift,
    setup_ns: [u128; 4],
    total_ns: [u128; 4],
}

#[derive(Default, serde::Serialize)]
struct Sample {
    #[serde(flatten)]
    drift: Drift,
    #[serde(skip_serializing_if = "Option::is_none")]
    byte: Option<ByteSample>,
    panel_ns: [u128; 4],
    setup_ns: [u128; 4],
    lookup_ns: [u128; 4],
}

fn drift(reference: &[f32], lookup: &[f32]) -> Result<Drift> {
    ensure!(reference.len() == lookup.len());
    let (mut diff, mut norm, mut peak, mut max_abs) = (0., 0., 0_f64, 0_f64);
    for (&a, &b) in reference.iter().zip(lookup) {
        ensure!(a.is_finite() && b.is_finite(), "Nonfinite output");
        let delta = f64::from(a) - f64::from(b);
        diff += delta * delta;
        norm += f64::from(a).powi(2);
        peak = peak.max(f64::from(a.abs()));
        max_abs = max_abs.max(delta.abs());
    }
    ensure!(norm > 0.);
    Ok(Drift {
        relative_l2: (diff / norm).sqrt(),
        relative_peak: max_abs / peak,
        max_abs,
    })
}

fn check(w: &Weights, p: &Packed, m: &Matrix, x: &[f32], with_byte: bool) -> Result<Sample> {
    let reference = w.short_linear(p, x);
    let (lookup, _) = m.project(x, true);
    let errors = drift(&reference, &lookup)?;
    ensure!(
        errors.relative_l2 <= 1e-5 && errors.relative_peak <= 1e-5,
        "L2 {}, peak {}",
        errors.relative_l2,
        errors.relative_peak
    );
    ensure!(
        m.project(&x[..p.width], false).0 == lookup[..p.rows],
        "Scalar lookup mismatch"
    );
    let byte = if with_byte {
        let (y, _) = byte::project(m, x);
        byte::verify_first_row(m, x, &y);
        Some(ByteSample {
            vs_panel: drift(&reference, &y)?,
            vs_fp: drift(&lookup, &y)?,
            ..ByteSample::default()
        })
    } else {
        None
    };
    Ok(Sample {
        drift: errors,
        byte,
        ..Sample::default()
    })
}

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_lookup_trial() -> Result<()> {
    run(&[16, 128], false, Trial::Fp)
}

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_lookup_order_check() -> Result<()> {
    run(&[16], true, Trial::Fp)
}

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_byte_trial() -> Result<()> {
    run(&[16, 128], false, Trial::Byte)
}

#[test]
#[ignore = "requires a release build and the pinned Q4 backbone"]
fn q4_byte_order_check() -> Result<()> {
    run(&[16, 128], true, Trial::Byte)
}

enum Trial {
    Fp,
    Byte,
}

#[derive(Clone, Copy)]
enum Method {
    Panel,
    Fp,
    Byte,
}

fn run(row_counts: &[usize], reverse: bool, trial: Trial) -> Result<()> {
    use Method::*;
    let with_byte = !matches!(trial, Trial::Fp);
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let root = env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let threads: usize = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!(threads > 0 && threads <= std::thread::available_parallelism()?.get());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let start = Instant::now();
    let w = Weights::open(Path::new(&root), "q4", "model")?;
    let open_ms = start.elapsed().as_secs_f64() * 1000.;
    ensure!(w.matrices.len() == 146);
    let mut ids: Vec<_> = (0..37).chain([145]).collect();
    // Stable sorting keeps the same shape schedule in both trials.
    if reverse {
        ids.reverse();
    }
    ids.sort_by_key(|&i| (w.matrices[i].width, w.matrices[i].rows));
    let width = ids.iter().map(|&i| w.matrices[i].width).max().unwrap();
    let x: Vec<_> = (0..128 * width)
        .map(|i| ((i * 37 + i / 41) % 257) as f32 / 117. - 1.)
        .collect();
    let avx2 = byte::vector_available();
    pool.install(|| -> Result<()> {
        let start = Instant::now();
        let matrices: Vec<_> = ids
            .iter()
            .map(|&i| Matrix::pack(&w, &w.matrices[i]))
            .collect();
        let pack_ms = start.elapsed().as_secs_f64() * 1000.;
        let packed_bytes: usize = matrices
            .iter()
            .map(|m| size_of_val(m.blocks.as_slice()))
            .sum();
        let mut header = json!({"grade":"q4","threads":threads,"avx2":avx2,
            "open_ms":open_ms,"pack_ms":pack_ms,"packed_bytes":packed_bytes,
            "table_bytes_per_block":size_of::<Table>()});
        if with_byte {
            header["byte_table_bytes"] = json!(byte::TABLE_BYTES);
            header["reverse"] = json!(reverse);
        }
        println!("{header}");
        for &rows in row_counts {
            let mut samples = vec![];
            for (&i, m) in ids.iter().zip(&matrices) {
                let p = &w.matrices[i];
                samples.push(
                    check(&w, p, m, &x[..rows * p.width], with_byte)
                        .with_context(|| format!("Checking projection {i} at {rows} rows"))?,
                );
            }
            eprintln!("Checked all {} matrices at {rows} rows", ids.len());
            let mut panel_pass_ns = [0; 4];
            let mut lookup_pass_ns = [0; 4];
            let mut byte_pass_ns = [0; 4];
            let orders = [
                [Panel, Fp, Byte],
                [Byte, Fp, Panel],
                [Panel, Byte, Fp],
                [Fp, Byte, Panel],
            ];
            for (pass, order) in orders.into_iter().enumerate() {
                for method in order {
                    if !with_byte && matches!(method, Byte) {
                        continue;
                    }
                    let sweep = Instant::now();
                    for ((&i, m), s) in ids.iter().zip(&matrices).zip(&mut samples) {
                        let p = &w.matrices[i];
                        let input = &x[..rows * p.width];
                        let start = Instant::now();
                        match method {
                            Fp => {
                                let (out, setup) = m.project(input, true);
                                drop(black_box(out));
                                s.lookup_ns[pass] = start.elapsed().as_nanos();
                                s.setup_ns[pass] = setup.as_nanos();
                            }
                            Byte => {
                                let sample = s.byte.as_mut().unwrap();
                                let (out, setup) = byte::project(m, input);
                                drop(black_box(out));
                                sample.total_ns[pass] = start.elapsed().as_nanos();
                                sample.setup_ns[pass] = setup.as_nanos();
                            }
                            Panel => {
                                drop(black_box(w.short_linear(p, input)));
                                s.panel_ns[pass] = start.elapsed().as_nanos();
                            }
                        }
                    }
                    let elapsed = sweep.elapsed().as_nanos();
                    match method {
                        Panel => panel_pass_ns[pass] = elapsed,
                        Fp => lookup_pass_ns[pass] = elapsed,
                        Byte => byte_pass_ns[pass] = elapsed,
                    }
                }
            }
            let mut times = json!({"rows":rows,"panel_pass_ns":panel_pass_ns,
                "lookup_pass_ns":lookup_pass_ns});
            if with_byte {
                times["byte_pass_ns"] = json!(byte_pass_ns);
            }
            println!("{times}");
            for (&i, s) in ids.iter().zip(samples) {
                let p = &w.matrices[i];
                println!(
                    "{}",
                    json!({"rows":rows,"index":i,"k":p.width,"n":p.rows,"sample":s})
                );
            }
        }
        Ok(())
    })
}

#[test]
fn every_q4_group_round_trips() {
    for word in 0..=u16::MAX {
        let bytes = codes(word);
        let mut decoded = 0;
        for i in 0..4 {
            let mut q = 0u16;
            for bit in 0..4 {
                let code = bytes[bit / 2] >> (4 * (bit % 2));
                let sign = code >> 3 & 1;
                let value = if i == 3 { sign } else { (code >> i & 1) ^ sign };
                q |= u16::from(value) << bit;
            }
            decoded |= q << (4 * i);
        }
        assert_eq!(word, decoded);
    }
}

#[test]
fn exact_signed_inputs_asymmetric_zeros_and_tail() {
    let (rows, width) = (11, 64);
    let bytes = rows * width / 2;
    let mut data: Vec<u8> = (0..bytes).map(|i| (i * 137 + i / 5) as u8).collect();
    data[..32].fill(0xff);
    data[32..64].fill(0);
    data.extend((0..rows).map(|i| [0xf0, 0x0f, 0x38, 0x87][i % 4]));
    let p = Packed {
        data: 0..bytes,
        zeros: bytes..data.len(),
        scale: "s".into(),
        rows,
        width,
    };
    let scales = (0..rows * 2)
        .map(|i| [0.25, -0.5, 0., 2., 1.][i % 5])
        .collect();
    let w = Weights {
        #[cfg(feature = "onnx")]
        experiment: None,
        profile: None,
        data,
        bits: 4,
        floats: HashMap::from([("s".into(), scales)]),
        bytes: HashMap::new(),
        matrices: vec![],
        tables: vec![],
        nodes: vec![],
    };
    let m = Matrix::pack(&w, &p);
    let mut x: Vec<f32> = (0..width * 3)
        .map(|i| ((i * 13) % 255) as f32 - 128.)
        .collect();
    x.extend(vec![0.; width]);
    x.extend(vec![127.; width]);
    let expected = w.short_linear(&p, &x);
    assert_eq!(m.project(&x, false).0, expected);
    assert_eq!(m.project(&x, true).0, expected);
}
