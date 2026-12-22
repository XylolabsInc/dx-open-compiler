// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Byte comparison of logical FP32 frames captured by a device runner.

use std::{fs, path::Path};

use anyhow::{Context, Result, bail, ensure};

use crate::{Graph, InputOrder};

/// Compare the files named `<output>_<frame>.bin` in `golden` with the same frames from `inputs`.
/// Frame numbers start at zero and must be contiguous. INT8 inputs are in logical order.
pub fn check(graph: &Graph, inputs: &Path, golden: &Path) -> Result<usize> {
    check_in(graph, inputs, golden, InputOrder::Logical)
}

/// As [`check`], with INT8 inputs in the given byte order.
pub fn check_in(graph: &Graph, inputs: &Path, golden: &Path, order: InputOrder) -> Result<usize> {
    for name in [graph.input_name(), graph.output_name()] {
        ensure!(Path::new(name).file_name().and_then(|p| p.to_str()) == Some(name), "tensor name {name:?} is not a single file name");
    }
    let prefix = format!("{}_", graph.output_name());
    let frames = frame_indices(golden, &prefix)?;
    let input_frames = frame_indices(inputs, &format!("{}_", graph.input_name()))?;
    ensure!(frames == input_frames, "input and golden frame sets differ");
    for &frame in &frames {
        let input = inputs.join(format!("{}_{frame}.bin", graph.input_name()));
        let expected = golden.join(format!("{prefix}{frame}.bin"));
        let x = fs::read(&input).with_context(|| format!("read {}", input.display()))?;
        let want = fs::read(&expected).with_context(|| format!("read {}", expected.display()))?;
        let got = graph.run_bytes_in(&x, 1, order).with_context(|| format!("run frame {frame} from {}", input.display()))?;
        compare(&got, &want).with_context(|| format!("frame {frame} against {}", expected.display()))?;
    }
    Ok(frames.len())
}

fn frame_indices(dir: &Path, prefix: &str) -> Result<Vec<usize>> {
    let mut frames = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let file = entry.file_name();
        let Some(idx) = file.to_str().and_then(|s| s.strip_prefix(prefix)).and_then(|s| s.strip_suffix(".bin")) else {
            continue;
        };
        let frame = idx.parse::<usize>().with_context(|| format!("invalid golden frame name {}", entry.path().display()))?;
        ensure!(idx == frame.to_string(), "invalid golden frame name {}", entry.path().display());
        frames.push(frame);
    }
    frames.sort_unstable();
    ensure!(
        !frames.is_empty() && frames.iter().copied().eq(0..frames.len()),
        "expected contiguous {prefix} frames starting at 0 in {}",
        dir.display()
    );
    Ok(frames)
}

fn compare(got: &[u8], want: &[u8]) -> Result<()> {
    ensure!(got.len() == want.len(), "expected {} output bytes, got {}", want.len(), got.len());
    let bits = |bytes: &[u8], i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let i = i / 4;
        bail!("element {i} differs, expected {:#010x}, got {:#010x}", bits(want, i), bits(got, i));
    }
    Ok(())
}
