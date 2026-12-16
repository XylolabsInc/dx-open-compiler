// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#[path = "../tests/support/mod.rs"]
mod support;

use std::{fs, path::PathBuf};

use anyhow::Result;
use clap::Parser;
use serde::Serialize;
use sha2::{Digest, Sha256};

use support::{FRAMES, probes};

#[derive(Parser)]
struct Args {
    directory: PathBuf,
    /// Write the semantic graph parameters for an independent oracle to this JSON file.
    #[arg(long)]
    reference_spec: Option<PathBuf>,
}

#[derive(Serialize)]
struct Case {
    name: &'static str,
    coverage: &'static str,
    record_on_silicon: bool,
    graph: String,
    input_files: Vec<String>,
    frames: usize,
    expected_outputs: Vec<String>,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    sha256: Vec<String>,
}

fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write;

    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dir = args.directory;
    fs::create_dir_all(&dir)?;
    let mut manifest = Vec::new();
    let mut refs = serde_json::Map::new();
    let mut commands = String::new();
    for mut p in probes()? {
        let name = p.name;
        let input_dir = format!("{name}.inputs");
        let graph = format!("{name}.dxnn");
        fs::create_dir_all(dir.join(&input_dir))?;
        let dxnn = p.model.to_bytes();
        let mut sha256 = vec![format!("{}  {graph}", hex_digest(&dxnn))];
        fs::write(dir.join(&graph), dxnn)?;
        let (mut input_files, mut expected_outputs) = (Vec::new(), Vec::new());
        for (i, frame) in p.inputs.iter().enumerate() {
            let src = format!("{input_dir}/x_{i}.bin");
            let raw: Vec<_> = frame.iter().flat_map(|v| v.to_le_bytes()).collect();
            sha256.push(format!("{}  {src}", hex_digest(&raw)));
            fs::write(dir.join(&src), raw)?;
            input_files.push(src);
            if p.record_on_silicon {
                expected_outputs.push(format!("{name}.out/y_{i}.bin"));
            }
        }
        if args.reference_spec.is_some() {
            refs.insert(name.into(), serde_json::to_value(p.reference)?);
        }
        if p.record_on_silicon {
            commands
                .push_str(&format!("bash \"$DXCC_ROOT/tools/silicon/run_on_device.sh\" \"$DX_RUNTIME\" \"$PROBE_DIR\" {FRAMES} {name}\n"));
        }
        manifest.push(Case {
            name,
            coverage: p.foci,
            record_on_silicon: p.record_on_silicon,
            graph,
            input_files,
            frames: FRAMES,
            expected_outputs,
            input_shape: p.input_shape,
            output_shape: p.output_shape,
            sha256,
        });
    }
    let manifest = serde_json::json!({"version": 1, "format": "little-endian FP32 in logical shape order", "graphs": manifest});
    let sha = manifest["graphs"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|g| g["sha256"].as_array().unwrap())
        .map(|s| s.as_str().unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(dir.join("SHA256SUMS"), sha + "\n")?;
    fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&manifest)? + "\n")?;
    fs::write(dir.join("recording-commands.txt"), commands)?;
    if let Some(path) = args.reference_spec {
        fs::write(path, serde_json::to_vec(&refs)?)?;
    }
    Ok(())
}
