use anyhow::{Result, ensure};
use rustfft::{FftPlanner, num_complex::Complex32};

const RATE: usize = 16000;
const HOP: usize = 160;
const FRAME: usize = 320;
const FFT: usize = 512;
pub const BINS: usize = 128;

// HTK mel centers are equally spaced in log frequency. The triangular
// filters use linear Hz between centers, without area normalization.
fn filters() -> Vec<Vec<(usize, f32)>> {
    let hz =
        |i: usize| 700.0 * ((1.0 + 8000.0 / 700.0_f64).powf(i as f64 / (BINS + 1) as f64) - 1.0);
    (0..BINS)
        .map(|m| {
            let (a, b, c) = (hz(m), hz(m + 1), hz(m + 2));
            (0..=FFT / 2)
                .filter_map(|k| {
                    let f = (k * RATE) as f64 / FFT as f64;
                    let weight = ((f - a) / (b - a)).min((c - f) / (c - b));
                    (weight > 0.0).then_some((k, weight as f32))
                })
                .collect()
        })
        .collect()
}

pub fn log_mel(bytes: &[u8]) -> Result<(Vec<f32>, Vec<bool>)> {
    ensure!(bytes.len().is_multiple_of(4), "Incomplete audio sample");
    let samples = bytes.len() / 4;
    ensure!(
        samples > HOP && samples <= 30 * RATE,
        "Expected a clip of more than 10 ms and at most 30 seconds"
    );
    let mut audio = vec![0.0; HOP];
    audio.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes),
    );
    audio.resize(HOP + samples.next_multiple_of(128), 0.0);
    let fft = FftPlanner::new().plan_fft_forward(FFT);
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let window: Vec<_> = (0..FRAME)
        .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / FRAME as f64).cos()) as f32)
        .collect();
    let bank = filters();
    let mut features = Vec::new();
    let mut mask = Vec::new();
    // The extra sample determines validity. Only the first 320 enter the FFT.
    for (i, frame) in audio.windows(FRAME + 1).step_by(HOP).enumerate() {
        let valid = (i + 1) * HOP < samples;
        mask.push(valid);
        if !valid {
            features.extend([0.0; BINS]);
            continue;
        }
        let mut spectrum = [Complex32::default(); FFT];
        for k in 0..FRAME {
            spectrum[k].re = frame[k] * window[k];
        }
        fft.process_with_scratch(&mut spectrum, &mut scratch);
        for filter in &bank {
            let magnitude: f32 = filter.iter().map(|&(k, w)| spectrum[k].norm() * w).sum();
            features.push((magnitude + 0.001).ln());
        }
    }
    Ok((features, mask))
}

#[test]
fn silence_and_end_padding() {
    let (mel, mask) = log_mel(&vec![0; 320 * 4]).unwrap();
    assert_eq!(mask, [true, false]);
    assert!(mel[..BINS].iter().all(|&x| x == 0.001_f32.ln()));
    assert!(mel[BINS..].iter().all(|&x| x == 0.0));
    assert_eq!(log_mel(&vec![0; 16000 * 4]).unwrap().1.len(), 99);
}
