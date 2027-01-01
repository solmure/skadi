//! Alternate the two warm engines within a case. Keep checks outside the timer.
use super::*;

fn check(reference: &[Embedding], output: &[Embedding]) -> Result<()> {
    ensure!(
        reference.len() == output.len()
            && reference.iter().zip(output).all(|(a, b)| {
                a.tokens == b.tokens
                    && (b.image_rows, b.video_rows, b.audio_rows) == (0, 0, 0)
                    && bits(a) == bits(b)
            }),
        "Paired timing changed the input counts or embedding"
    );
    Ok(())
}

fn calls<const N: usize>(
    reference: &[Embedding],
    mut embed: impl FnMut() -> Result<Vec<Embedding>>,
) -> Result<[u128; N]> {
    let mut times = [0; N];
    for ns in &mut times {
        let start = Instant::now();
        let output = embed()?;
        *ns = start.elapsed().as_nanos();
        check(reference, &output)?;
    }
    Ok(times)
}

#[test]
#[ignore = "requires the pinned Q4 export, ONNX Runtime and room for both engines"]
fn q4_paired_requests() -> Result<()> {
    let (root, threads) = settings()?;
    let dir = tempfile::tempdir()?;
    let dir = dir.path();
    let texts = short_text::inputs(&root)?;
    let start = Instant::now();
    let mut ort = TextEngine::open(&root, "q4", threads)?;
    let onnx_open_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut native = Engine::open(&root, "q4", threads)?;
    let strided_open_ns = start.elapsed().as_nanos();
    configure(&mut native, "strided")?;
    ensure!(native.model.backbone.strided_attention);
    println!(
        "{}",
        json!({"run":"q4-paired-v1","threads":threads,"dimensions":768,
        "onnx_open_ns":onnx_open_ns,"strided_open_ns":strided_open_ns})
    );

    for (group, size) in [(0, 1), (1, 4)] {
        let tokens = short_text::LENGTHS[group];
        let requests: Vec<_> = texts[group][..size]
            .iter()
            .map(|s| Request {
                parts: vec![Part::Text(s.clone())],
                total_tokens: None,
            })
            .collect();
        let batch: Vec<_> = requests.iter().collect();
        let start = Instant::now();
        let onnx = ort.embed_batch(dir, &batch)?;
        let onnx_first_ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let strided = native.embed_batch(dir, &batch, 768)?;
        let strided_first_ns = start.elapsed().as_nanos();
        ensure!(onnx.len() == size && onnx.iter().all(|v| v.tokens == tokens));
        let scores = compare(&onnx, &strided)?;
        // The control uses the same packed matrices and differs only in head reads.
        native.model.backbone.strided_attention = false;
        let control = native.embed_batch(dir, &batch, 768)?;
        check(&control, &strided)?;
        native.model.backbone.strided_attention = true;
        let mut run_onnx = || ort.embed_batch(dir, &batch);
        let mut run_strided = || native.embed_batch(dir, &batch, 768);
        let warm_onnx = calls::<3>(&onnx, &mut run_onnx)?;
        let warm_strided = calls::<3>(&strided, &mut run_strided)?;
        println!(
            "{}",
            json!({"batch":size,"tokens":tokens,"vs_onnx":scores,
            "simd_bits_equal":true,"onnx_first_ns":onnx_first_ns,"strided_first_ns":strided_first_ns,
            "onnx_warmup_ns":warm_onnx,"strided_warmup_ns":warm_strided})
        );
        for block in 1..=20 {
            let onnx_first = block % 2 == 1;
            let (a, b);
            if onnx_first {
                a = calls::<5>(&onnx, &mut run_onnx)?;
                b = calls::<5>(&strided, &mut run_strided)?;
            } else {
                b = calls::<5>(&strided, &mut run_strided)?;
                a = calls::<5>(&onnx, &mut run_onnx)?;
            }
            println!(
                "{}",
                json!({"batch":size,"tokens":tokens,"block":block,
                "onnx_first":onnx_first,"onnx_ns":a,"strided_ns":b})
            );
        }
    }
    Ok(())
}
