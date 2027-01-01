//! Attribute the interval between the QKV and output projections once per layer.
use super::*;
use serde_json::Value;

pub(in crate::cpu) type Log = Mutex<Vec<(usize, Vec<Instant>)>>;

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_attention_profile() -> Result<()> {
    profile_cases(&["attention"])
}

pub(super) fn summarize(
    marks: &mut Log,
    events: &[(usize, Instant, Instant)],
    batch: usize,
    interval: u128,
) -> Result<Value> {
    let layers = marks.get_mut().unwrap();
    ensure!(layers.len() == 24 && events.len() == 146);
    let mut sums = [[0u128; 6]; 2];
    for (i, (layer, times)) in layers.drain(..).enumerate() {
        ensure!(i == layer && times.len() == 2 + 5 * batch);
        let start = events[1 + 6 * i].2;
        let end = events[2 + 6 * i].1;
        ensure!(
            start <= times[0] && times.is_sorted() && times.last().unwrap() <= &end,
            "Attention marks outside layer {i}"
        );
        let mut ns = [0u128; 6];
        ns[0] = (times[1] - times[0]).as_nanos();
        for seq in times[2..].as_chunks::<5>().0 {
            for (sum, pair) in ns[1..5].iter_mut().zip(seq.windows(2)) {
                *sum += (pair[1] - pair[0]).as_nanos();
            }
        }
        ns[5] = (end - start).as_nanos() - ns.iter().sum::<u128>();
        let group = usize::from((layer + 1).is_multiple_of(6));
        for (total, sample) in sums[group].iter_mut().zip(ns) {
            *total += sample;
        }
    }
    ensure!(sums.iter().flatten().sum::<u128>() == interval);
    Ok(json!({"sliding": sums[0], "full": sums[1]}))
}

#[test]
fn separate_attention_work_from_gaps() -> Result<()> {
    let start = Instant::now();
    let at = |ns| start + std::time::Duration::from_nanos(ns);
    let events = (0..146)
        .map(|i| (i, at(11 * i as u64), at(11 * i as u64 + 1)))
        .collect::<Vec<_>>();
    let marks = (0..24)
        .map(|i| {
            let from = events[1 + 6 * i].2;
            (
                i,
                (1..=7)
                    .map(|n| from + std::time::Duration::from_nanos(n))
                    .collect(),
            )
        })
        .collect();
    let mut log = Mutex::new(marks);
    let parts = summarize(&mut log, &events, 1, 240)?;
    assert_eq!(parts["sliding"], json!([20, 20, 20, 20, 20, 100]));
    assert_eq!(parts["full"], json!([4, 4, 4, 4, 4, 20]));
    assert!(log.get_mut().unwrap().is_empty());
    let bad = (0..24).map(|i| (i, vec![start; 7])).collect();
    assert!(summarize(&mut Mutex::new(bad), &events, 1, 240).is_err());
    Ok(())
}
