// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Check a `dxcc expert-slots` graph in dxcc-sim against the table's own expert graph.
//!
//!     expert_slots_check SLOTS.dxnn INDEX.json TABLE FRAMES CALLS.json
//!
//! FRAMES holds little-endian FP32 inputs of the expert graph back to back. CALLS.json is a list
//! of `{"frame": i, "experts": [e0, e1, ...]}`, one table entry per slot. For every call the
//! slots are patched to those entries (`patch_slot`) and the slot graph runs once; each slot's
//! part of the output must equal the expert graph run with its WEIGHT region rebound to that
//! entry's table section, bit for bit. Prints a JSON summary and fails on any mismatch.

use anyhow::{Context, Result, ensure};
use dxcc_command::slots::patch_slot;
use dxcc_container::{Dxnn, Kind};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::path::PathBuf;

fn rmap_path(d: &Dxnn) -> Result<[String; 4]> {
    let graph = d.header["data"]["compiled_data"]["M1A_4K"].as_object().and_then(|g| g.keys().next()).context("no M1A_4K graph")?;
    Ok(["compiled_data", "M1A_4K", graph, "rmap"].map(String::from))
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [slots_path, index_path, table_path, frames_path, calls_path] = &args[..] else {
        anyhow::bail!("usage: expert_slots_check SLOTS.dxnn INDEX.json TABLE FRAMES CALLS.json");
    };
    let index: Value = serde_json::from_slice(&std::fs::read(index_path)?)?;
    let field = |k: &str| index[k].as_u64().map(|v| v as usize).with_context(|| format!("index without {k}"));
    let (stride, bytes) = (field("stride")?, field("weight_bytes")?);
    let table = std::fs::read(table_path)?;
    ensure!(table.len() == field("table_bytes")?, "{} does not match the index", table_path.display());
    let mut expert = dxcc_sim::Graph::read(index_path.with_file_name(index["graph"].as_str().context("index without a graph")?))?;
    let (width, dim) = (expert.input_shape().iter().product::<usize>(), expert.output_shape().iter().product::<usize>());
    let raw = std::fs::read(frames_path)?;
    ensure!(raw.len().is_multiple_of(4 * width), "frames are not whole [{width}] FP32 inputs");
    let frames: Vec<Vec<f32>> = raw.as_chunks::<4>().0.chunks(width).map(|f| f.iter().map(|&b| f32::from_le_bytes(b)).collect()).collect();
    let calls: Vec<Value> = serde_json::from_slice(&std::fs::read(calls_path)?)?;

    let mut d = Dxnn::read(slots_path)?;
    let rmap = rmap_path(&d)?;
    let rmap: [&str; 4] = rmap.each_ref().map(String::as_str);
    let mut stream = dxcc_command::decode(d.section(&rmap).context("slot graph without rmap")?)?;
    let per_slot = field("commands")?;
    ensure!(per_slot > 0 && stream.len().is_multiple_of(per_slot), "the slot graph is not whole copies of the expert graph");
    let slots = stream.len() / per_slot;

    let mut reference: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();
    let (mut exact, mut mismatched, mut patch) = (0, Vec::new(), None);
    for call in &calls {
        let frame = call["frame"].as_u64().context("call without a frame")? as usize;
        let ids: Vec<usize> =
            call["experts"].as_array().context("call without experts")?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
        ensure!(ids.len() == slots && frame < frames.len(), "call {call} does not fit {slots} slots and {} frames", frames.len());
        for (slot, &e) in ids.iter().enumerate() {
            let p = patch_slot(&mut stream, per_slot, slot, e, (stride / 64) as u64)?;
            patch.get_or_insert((p.records.len(), p.words));
        }
        d.set_section(&rmap, Kind::Bytes, dxcc_command::encode(&mut stream, false));
        let y = dxcc_sim::Graph::from_dxnn(&d)?.run(&frames[frame])?;
        for (slot, &e) in ids.iter().enumerate() {
            if let Entry::Vacant(vacant) = reference.entry((e, frame)) {
                expert.bind_weights(&table[e * stride..e * stride + bytes])?;
                vacant.insert(expert.run(&frames[frame])?);
            }
            let want = &reference[&(e, frame)];
            if want.iter().zip(&y[slot * dim..(slot + 1) * dim]).all(|(a, b)| a.to_bits() == b.to_bits()) {
                exact += 1;
            } else {
                mismatched.push(json!({"frame": frame, "slot": slot, "expert": e}));
            }
        }
    }
    let (records, words) = patch.unwrap_or_default();
    let summary = json!({
        "slots": slots, "calls": calls.len(), "slot_outputs": calls.len() * slots, "bit_exact": exact,
        "mismatched": mismatched, "commands": stream.len(), "patch_records_per_slot": records, "patch_words_per_slot": words,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    ensure!(summary["mismatched"].as_array().is_some_and(Vec::is_empty), "slot outputs differ from the expert graph");
    Ok(())
}
