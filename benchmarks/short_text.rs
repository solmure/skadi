//! Identical input strings for the CPU comparison and projection profile.
use anyhow::{Context, Result, anyhow};
use std::path::Path;
use tokenizers::Tokenizer;

pub const LENGTHS: [usize; 4] = [16, 32, 64, 128];
const TEXTS: [&str; 4] = [
    "The morning train leaves the station beside the river and arrives at the coast before noon. Which platform should I use for the first service on Sunday?",
    "A small garden on a shaded balcony needs plants that grow well in pots. How much water should the plants get in a week of warm weather?",
    "The library has a collection of old maps and photographs of the city. Where can I find the original street names and historical records for this neighborhood?",
    "I want to sort a list of records by date and keep entries with identical dates in their original order. Which sorting methods provide that guarantee?",
];

// Cut at tokenizer offsets once outside the workers. Both engines receive
// the same strings and must independently reach the requested lengths.
pub fn inputs(root: &Path) -> Result<Vec<Vec<String>>> {
    let tokenizer =
        Tokenizer::from_file(root.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    let mut inputs = vec![Vec::new(); LENGTHS.len()];
    for text in TEXTS {
        let full = format!("task: search result | query: {}", [text; 8].join(" "));
        let encoded = tokenizer
            .encode(full.as_str(), true)
            .map_err(|e| anyhow!("{e}"))?;
        for (group, length) in inputs.iter_mut().zip(LENGTHS) {
            // The first token is BOS. Leave the last position for EOS.
            let end = encoded
                .get_offsets()
                .get(length - 2)
                .context("Short benchmark text")?
                .1;
            group.push(full[..end].to_owned());
        }
    }
    Ok(inputs)
}
