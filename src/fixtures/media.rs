use super::Requests;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path, process::Command};

struct Fixture {
    name: &'static str,
    kind: &'static str,
    source: &'static str,
    frames: u32,
}

const MEDIA: &[Fixture] = &[
    Fixture {
        name: "chart.png",
        kind: "image",
        source: "testsrc2=size=320x180:rate=1",
        frames: 1,
    },
    Fixture {
        name: "page.png",
        kind: "image",
        source: concat!(
            "color=white:size=240x320:rate=1,",
            "drawtext=text='Morning train':fontsize=22:x=20:y=30:fontcolor=black,",
            "drawtext=text='Platform 4':fontsize=18:x=20:y=90:fontcolor=black"
        ),
        frames: 1,
    },
    Fixture {
        name: "speech.wav",
        kind: "audio",
        source: "flite=text='The morning train leaves at dawn':voice=slt",
        frames: 0,
    },
    Fixture {
        name: "noise.wav",
        kind: "audio",
        source: "anoisesrc=color=pink:amplitude=0.1:duration=12:sample_rate=16000:seed=42",
        frames: 0,
    },
    Fixture {
        name: "short.mkv",
        kind: "video",
        source: "testsrc2=size=160x90:rate=2:duration=2",
        frames: 4,
    },
    Fixture {
        name: "long.mkv",
        kind: "video",
        source: "testsrc2=size=160x90:rate=2:duration=16",
        frames: 32,
    },
];

pub(super) fn part(kind: &str, name: &str) -> Result<Value> {
    ensure!(
        MEDIA.iter().any(|f| f.name == name && f.kind == kind),
        "Unknown {kind} fixture {name}"
    );
    Ok(json!({(kind):name}))
}

impl Fixture {
    fn generate(&self, dir: &Path) -> Result<()> {
        let target = dir.join(self.name);
        let options: &[&str] = match self.kind {
            "audio" => &["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"],
            "image" => &["-frames:v", "1"],
            _ => &["-c:v", "ffv1"],
        };
        let status = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-filter_threads",
                "1",
                "-f",
                "lavfi",
                "-i",
                self.source,
            ])
            .args(options)
            .args(["-threads", "1"])
            .arg(&target)
            .status()
            .context("Could not start ffmpeg")?;
        ensure!(status.success(), "ffmpeg failed with {status}");
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-threads",
                "1",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
            ])
            .arg(target)
            .output()
            .context("Could not start ffprobe")?;
        ensure!(
            probe.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let info: Value = serde_json::from_slice(&probe.stdout)?;
        let streams = info["streams"].as_array().context("Missing streams")?;
        ensure!(streams.len() == 1, "Expected one stream");
        let stream = &streams[0];
        if self.kind == "audio" {
            let duration = stream["duration"]
                .as_str()
                .context("Missing audio duration")?
                .parse::<f64>()?;
            ensure!(
                stream["sample_rate"] == "16000" && stream["channels"] == 1 && duration > 0.0,
                "Expected nonempty mono audio at 16 kHz"
            );
        } else {
            ensure!(
                stream["nb_read_frames"]
                    .as_str()
                    .context("Missing decoded frame count")?
                    .parse::<u32>()?
                    == self.frames,
                "Expected {} frames",
                self.frames
            );
        }
        Ok(())
    }
}

pub(super) fn build(dir: &Path, cases: &Requests) -> Result<()> {
    for fixture in MEDIA {
        fixture
            .generate(dir)
            .with_context(|| format!("Failed to generate or verify {}", fixture.name))?;
    }
    let mut file = fs::File::create_new(dir.join("requests.json"))?;
    serde_json::to_writer_pretty(&mut file, cases)?;
    writeln!(file)?;
    println!("Generated and decoded {} media fixtures", MEDIA.len());
    Ok(())
}

pub(super) fn export(path: &Path, cases: &Requests) -> Result<()> {
    fs::create_dir(path)
        .with_context(|| format!("Choose a new output directory: {}", path.display()))?;
    if let Err(err) = build(path, cases) {
        // Only remove outputs from the directory created by this run.
        for fixture in MEDIA {
            let _ = fs::remove_file(path.join(fixture.name));
        }
        let _ = fs::remove_file(path.join("requests.json"));
        let _ = fs::remove_dir(path);
        return Err(err);
    }
    Ok(())
}
