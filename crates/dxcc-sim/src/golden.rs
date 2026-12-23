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
    for (name, _) in graph.inputs().chain(graph.outputs()) {
        ensure!(Path::new(name).file_name().and_then(|p| p.to_str()) == Some(name), "tensor name {name:?} is not a single file name");
    }
    let frames = frame_indices(golden, graph.output_name())?;
    for (name, _) in graph.outputs().skip(1) {
        ensure!(frame_indices(golden, name)? == frames, "output {name:?} and golden frame sets differ");
    }
    for (name, _) in graph.inputs() {
        let input_frames = frame_indices(inputs, name)?;
        ensure!(frames == input_frames, "input {name:?} and golden frame sets differ");
    }
    for &frame in &frames {
        let raw = graph
            .inputs()
            .map(|(name, _)| {
                let path = inputs.join(format!("{name}_{frame}.bin"));
                let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                Ok((name, bytes))
            })
            .collect::<Result<Vec<_>>>()?;
        let named: Vec<_> = raw.iter().map(|(name, bytes)| (*name, bytes.as_slice())).collect();
        let got =
            graph.run_named_outputs_bytes_in(&named, 1, order).with_context(|| format!("run frame {frame} from {}", inputs.display()))?;
        for (name, bytes) in got {
            let expected = golden.join(format!("{name}_{frame}.bin"));
            let want = fs::read(&expected).with_context(|| format!("read {}", expected.display()))?;
            compare(&bytes, &want).with_context(|| format!("frame {frame} against {}", expected.display()))?;
        }
    }
    Ok(frames.len())
}

fn frame_indices(dir: &Path, name: &str) -> Result<Vec<usize>> {
    let mut frames = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let file = entry.file_name();
        let Some((_, idx)) =
            file.to_str().and_then(|s| s.strip_suffix(".bin")).and_then(|s| s.rsplit_once('_')).filter(|&(tensor, _)| tensor == name)
        else {
            continue;
        };
        let frame = idx.parse::<usize>().with_context(|| format!("invalid golden frame name {}", entry.path().display()))?;
        ensure!(idx == frame.to_string(), "invalid golden frame name {}", entry.path().display());
        frames.push(frame);
    }
    frames.sort_unstable();
    ensure!(
        !frames.is_empty() && frames.iter().copied().eq(0..frames.len()),
        "expected contiguous {name}_ frames starting at 0 in {}",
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
