use anyhow::{Result, bail};
use std::{env, path::Path};

#[cfg(feature = "cpu")]
use solmure_skadi::cpu;
use solmure_skadi::fixtures;
#[cfg(feature = "gpu")]
use solmure_skadi::gpu;
#[cfg(feature = "onnx")]
use solmure_skadi::onnx;

const USAGE: &str = "Usage:
  skadi fixtures [--check-media | --output PATH]
  skadi probe-gpu    (build with --features gpu)
  skadi cpu MODEL_DIR q4|q8 INPUT_DIR CASE[,CASE...] [THREADS] [DIM]    (build with --features cpu)
  skadi boundaries MODEL_DIR q4|q8 [THREADS]    (build with --features boundaries)
  skadi pilot MODEL_DIR q4|q8 DATASET_ROOT code|text-en|text-bn [THREADS]    (build with --features retrieval)
  skadi onnx MODEL_DIR q4|q8 FIXTURE_DIR CASE|smoke [THREADS]    (build with --features onnx)";

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [arg] if arg == "--help" || arg == "-h" => println!("{USAGE}"),
        #[cfg(feature = "cpu")]
        [cmd, model, grade, dir, case, options @ ..] if cmd == "cpu" && options.len() <= 2 => {
            let dim = options
                .get(1)
                .map(|v| v.to_string_lossy().parse())
                .transpose()?
                .unwrap_or(768);
            cpu::run(
                Path::new(model),
                &grade.to_string_lossy(),
                Path::new(dir),
                &case.to_string_lossy(),
                thread_count(options)?,
                dim,
            )?;
        }
        #[cfg(feature = "boundaries")]
        [cmd, model, grade, threads @ ..] if cmd == "boundaries" && threads.len() <= 1 => {
            onnx::boundaries::run(
                Path::new(model),
                &grade.to_string_lossy(),
                thread_count(threads)?,
            )?;
        }
        #[cfg(feature = "onnx")]
        [cmd, model, grade, dir, case, threads @ ..]
            if (cmd == "onnx" || cmd == "pilot") && threads.len() <= 1 =>
        {
            let threads = thread_count(threads)?;
            let run = match cmd.to_str() {
                #[cfg(feature = "retrieval")]
                Some("pilot") => onnx::pilot,
                #[cfg(not(feature = "retrieval"))]
                Some("pilot") => bail!("Build with --features retrieval"),
                _ => onnx::run,
            };
            run(
                Path::new(model),
                &grade.to_string_lossy(),
                Path::new(dir),
                &case.to_string_lossy(),
                threads,
            )?;
        }
        [cmd] if cmd == "fixtures" => fixtures::run(fixtures::Mode::Check)?,
        [cmd, flag] if cmd == "fixtures" && flag == "--check-media" => {
            fixtures::run(fixtures::Mode::Media)?;
        }
        [cmd, flag, path] if cmd == "fixtures" && flag == "--output" => {
            fixtures::run(fixtures::Mode::Export(Path::new(path)))?;
        }
        [cmd] if cmd == "probe-gpu" => {
            #[cfg(feature = "gpu")]
            gpu::probe()?;
            #[cfg(not(feature = "gpu"))]
            bail!("Run cargo run --features gpu -- probe-gpu");
        }
        _ => bail!("{USAGE}"),
    }
    Ok(())
}

#[cfg(any(feature = "cpu", feature = "onnx"))]
fn thread_count(args: &[std::ffi::OsString]) -> Result<usize> {
    Ok(args
        .first()
        .map(|s| s.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(1))
}
