// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The documented DX-COM row linear and its host-encoded VLA replacements.

use anyhow::{Context, Result, bail, ensure};
use dxcc_command::{Command, decode, encode};
use dxcc_container::Dxnn;
use dxcc_target::m1a_graph::{Binary, ELEMENTWISE_CHUNK, FORMATTED_SCALE_BIAS, GraphBuilder};
use dxcc_target::{MemRegion, NpuGraph, TensorLayout};
use serde_json::{Value, json};
use std::path::Path;

const SCOPE: [&str; 3] = ["compiled_data", "M1A_4K", "npu_0"];
const LOW_GAIN: f32 = 33.0 / 8192.0; // exactly representable by the device, about 1/248

fn shape(t: &Value, expected: &str) -> Result<(usize, usize, usize)> {
    let dims: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
    let pad = |c: usize| c.next_multiple_of(64);
    let [1, c @ 1..=16384, 1, rows @ 2..=512] = dims[..] else { bail!("expected [1,C,1,rows] on {expected}") };
    ensure!(
        t["dtype"] == "FLOAT32"
            && t["dtype_encoded"] == "FLOAT32"
            && t["layout"] == "ALIGNED"
            && t["scale"].is_null()
            && t["bias"].is_null()
            && t["align_unit"] == 64
            && t["transpose"] == if expected == "INPUT" { "CHANNEL_FIRST_TO_LAST" } else { "CHANNEL_LAST_TO_FIRST" }
            && t["shape_encoded"] == json!([1, 1, rows, c])
            && t["memory"]["name"] == expected
            && t["memory"]["offset"] == 0
            && t["memory"]["size"] == 4 * rows * pad(c),
        "unexpected FP32 row tensor in {expected}"
    );
    Ok((c, pad(c), rows))
}

fn tensor(ch: usize, planes: usize, rows: usize, input: bool) -> TensorLayout {
    TensorLayout {
        shape_encoded: vec![1, planes, rows, ch],
        align_unit: 64,
        transpose: Some(if input { "CHANNEL_FIRST_TO_LAST" } else { "CHANNEL_LAST_TO_FIRST" }),
        size: planes * rows * if input { ch } else { 4 * ch.next_multiple_of(64) },
        name_encoded: if input { "%arg0" } else { "%out" },
        region: if input { "INPUT" } else { "OUTPUT" },
        formatted: input.then_some(FORMATTED_SCALE_BIAS),
    }
}

/// Identify the conversion prefix, including stores overlapped with the next conversion.
/// Verify that the stores describe a complete channel-blocked tensor.
fn conversion(cmds: &[Command], k: u32, rows: u32) -> Result<(usize, u32, f32, f32)> {
    let first = cmds.first().context("empty rmap")?;
    let (inv, off) = grid(first)?;
    let base = cmds
        .iter()
        .take_while(|c| matches!(c.get(0), 0x820 | 0x800))
        .find(|c| c.get(139) != 0)
        .context("missing conversion store")?
        .get(141);
    let block = k / 64;
    let (mut converted, mut stored) = (0, 0);
    for (i, c) in cmds.iter().enumerate() {
        match c.get(0) {
            0x820 => {
                let px = c.low(97);
                let units = 4 * block * px;
                ensure!(
                    c.high(2) == first.high(2)
                        && c.get(1) == 0x4040_2000
                        && c.get(13) == 0x60_0088
                        && c.get(14) == 127
                        && c.get(15) == (-128i32 as u32)
                        && c.get(17) == inv.to_bits()
                        && c.get(18) == off.to_bits()
                        && c.high(97) == k
                        && px > 0
                        && c.get(96) == px
                        && c.high(134) == 0x4001
                        && c.low(134) == units
                        && c.get(135) == units
                        && c.get(136) == 4 * block * converted
                        && c.get(137) == units,
                    "unsupported row conversion at command {i}"
                );
                converted += px;
            }
            0x800 => ensure!(c.get(139) != 0 && c.high(2) == first.high(2), "unexpected conversion store at command {i}"),
            _ => {
                ensure!(converted == rows && stored == rows && i > 0, "conversion does not cover {rows} input rows");
                return Ok((i, base, inv, off));
            }
        }
        if c.get(139) != 0 {
            let (high, len) = (c.high(139), c.low(139));
            let px = if high == 0x4001 {
                ensure!(len.is_multiple_of(block), "misaligned contiguous conversion store");
                let px = len / block;
                ensure!(block == 1 || (stored == 0 && px == rows), "a contiguous store cannot describe a partial multi-block tensor");
                px
            } else {
                ensure!(high == 0x4000 | block && c.get(140) == rows, "unsupported blocked conversion store");
                len
            };
            ensure!(
                c.get(141) == base.checked_add(stored).context("conversion address overflow")?
                    && px > 0
                    && c.get(142) == len
                    && stored + px <= converted
                    && converted <= rows
                    && c.get(224) == 0,
                "invalid row conversion store at command {i}"
            );
            stored += px;
        }
    }
    bail!("no linear follows the row conversion")
}

/// Retain the linear and its FP32 store words. The input descriptor can be contiguous when the
/// linear reads every row in one group, or segmented for groups of a blocked tensor.
fn retarget(cmds: &mut [Command], scratch: u32, k: u32, rows: u32) -> Result<()> {
    let first_layer = cmds[0].high(2);
    for (i, c) in cmds.iter_mut().enumerate() {
        match c.get(0) {
            0x2008 => {
                let px = c.get(96);
                ensure!(
                    c.get(219) == 0 && c.get(13) == 0x1_0280 && c.high(2) == first_layer && c.high(99).next_multiple_of(64) == k,
                    "unsupported linear at command {i}"
                );
                // Whole-tensor plans can keep the first load in SRAM across later tiles.
                if c.get(134) == 0 {
                    ensure!(i > 0 && px == rows && (135..=138).all(|w| c.get(w) == 0), "missing linear input");
                    c.set_halves(2, 0, i as u32);
                    continue;
                }
                let relative = c.get(136).checked_sub(scratch).context("linear load precedes the converted input")?;
                let blocks = k / 64;
                let contiguous = c.high(134) == 0xc001
                    && c.low(134) == blocks * px
                    && c.get(135) == blocks * px
                    && c.get(137) == blocks * px
                    && (blocks == 1 || (px == rows && relative == 0));
                let segmented = c.high(134) == 0xc000 | blocks && c.low(134) == px && c.get(135) == rows && c.get(137) == px;
                ensure!(
                    (contiguous || segmented) && (1..=rows).contains(&px) && relative <= rows - px,
                    "unsupported linear input load at command {i}"
                );
                c.set(134, c.get(134) & !(0x8000 << 16));
                c.set(136, relative);
            }
            0 | 0x2000 => ensure!(c.get(134) == 0 && c.get(219) == 0, "unexpected prefetch or store input"),
            // The small-output copy in FORMAT.md section 4 simply copies FP32 from scratch.
            0x2020 => ensure!(
                c.get(13) == 0x80
                    && c.f32(17) == 1.0
                    && c.high(134) == 0xc001
                    && c.get(126) == 0
                    && c.get(219) == 0
                    && c.high(2) > first_layer,
                "unexpected row output copy"
            ),
            class => bail!("unexpected row linear command class {class:#x}"),
        }
        c.set_halves(2, c.high(2).checked_sub(first_layer).context("unexpected layer order")?, i as u32);
    }
    Ok(())
}

fn grid(c: &Command) -> Result<(f32, f32)> {
    let (inv, off) = (c.f32(17), c.f32(18));
    ensure!(
        c.get(0) == 0x820
            && c.get(13) == 0x60_0088
            && c.get(14) == 127
            && c.get(15) == (-128i32 as u32)
            && inv.is_finite()
            && inv > 0.0
            && off.is_finite()
            && off > -128.0
            && off < 127.0
            && ((-128.0 - off) / inv).is_finite()
            && ((127.0 - off) / inv).is_finite(),
        "invalid row input conversion or grid"
    );
    Ok((inv, off))
}

fn projection(weight: &[u8], stored_k: usize, k: usize, n: usize, rows: usize, two_plane: bool) -> Result<NpuGraph> {
    ensure!(n >= 128 && n.is_multiple_of(64) && weight.len() == n * (8 + stored_k), "row rebuild requires full INT8 output tiles");
    let (sb, tiles) = weight.split_at(8 * n);
    let sb: Vec<_> = sb.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
    ensure!(sb.iter().all(|v| v.is_finite()), "non-finite projection scale or bias");
    let mut codes = vec![0i8; n * k];
    for (tile, columns) in tiles.chunks_exact(stored_k * 64).enumerate() {
        for (i, lanes) in columns.as_chunks::<64>().0.iter().enumerate() {
            for (lane, &code) in lanes.iter().enumerate() {
                codes[(tile * 64 + lane) * k + i] = code as i8;
            }
        }
    }
    let mut g = GraphBuilder::new(rows * n);
    g.output_layout(tensor(n, 1, rows, false));
    let planes = if two_plane { 2 } else { 1 };
    let x = g.input_blocks(k, planes * rows, tensor(k, planes, rows, true))?;
    let hi = g.output();
    let coeffs = (&codes[..], &sb[..n], &sb[n..]);
    if !two_plane {
        g.linear_rows(x, (0, rows), coeffs, hi)?;
        return Ok(g.finish()?);
    }
    let lo = g.alloc_f32(rows * n)?;
    g.linear_rows_split(x, (0, 2 * rows), coeffs, (hi, Some((rows, lo))))?;
    let tmp = g.alloc_f32((rows * n).min(ELEMENTWISE_CHUNK))?;
    for offset in (0..rows * n).step_by(ELEMENTWISE_CHUNK) {
        let n = (rows * n - offset).min(ELEMENTWISE_CHUNK);
        let (hi, lo, tmp) = (hi.slice(offset, n), lo.slice(offset, n), tmp.slice(0, n));
        g.scale(lo, LOW_GAIN, tmp)?;
        g.binary(Binary::Add, hi, tmp, hi)?;
    }
    Ok(g.finish()?)
}

pub fn reemit(source: &Path, output: &Path, profile: &str, two_plane: bool) -> Result<()> {
    ensure!(source != output && !output.exists(), "choose a new output file for the re-emitted graph");
    let d = Dxnn::read(source)?;
    let section = |name: &str| d.section(&[SCOPE[0], SCOPE[1], SCOPE[2], name]).with_context(|| format!("missing {name}"));
    let info: Value = serde_json::from_slice(section("rmap_info")?)?;
    let ([input], [out]) =
        (info["inputs"].as_array().context("inputs")?.as_slice(), info["outputs"].as_array().context("outputs")?.as_slice())
    else {
        bail!("expected one row input and output")
    };
    let (logical_k, k, rows) = shape(input, "INPUT")?;
    let (n, _, output_rows) = shape(out, "OUTPUT")?;
    let mut cmds = decode(section("rmap")?)?;
    ensure!(
        info["counts"]["cmd"] == cmds.len()
            && output_rows == rows
            && cmds.iter().enumerate().all(|(i, c)| c.checksum_ok() && c.get(238) == 0 && c.get(239) == 0 && c.low(2) == i as u32),
        "unexpected command stream or row geometry"
    );
    let weight = section("weight")?;
    let (inv, off) = grid(cmds.first().context("empty rmap")?)?;
    let start = cmds.iter().position(|c| !matches!(c.get(0), 0x820 | 0x800)).context("missing row linear")?;
    let prefix = &cmds[..start];
    ensure!(prefix.iter().filter(|c| c.get(0) == 0x820).all(|c| grid(c).is_ok_and(|g| g == (inv, off))), "row input conversions disagree");
    // The narrow-input form can store just K INT8 weight rows. Rebuild that linear
    // with zero columns up to 64 to expose a valid host-blocked tensor.
    let rebuild = logical_k < 64 && weight.len() == n * (8 + logical_k);
    let scratch = if rebuild { 0 } else { conversion(&cmds, k as u32, rows as u32)?.1 };
    let mut linear = cmds.split_off(start);
    let packed = linear
        .iter()
        .any(|c| [(130, 125), (215, 210)].into_iter().any(|(fetch, ctrl)| c.get(fetch) != 0 && ((c.get(ctrl) >> 4) & 15) != 4));
    ensure!(!packed && linear.iter().any(|c| c.get(0) == 0x2008), "expected INT8 linear weights");
    if rebuild {
        ensure!(
            linear.iter().all(
                |c| matches!(c.get(0), 0 | 0x2000) || (c.get(0) == 0x2008 && c.get(13) == 0x1_0280 && c.high(99) as usize == logical_k)
            ),
            "unsupported narrow row projection"
        );
    } else {
        retarget(&mut linear, scratch, k as u32, rows as u32)?;
    }
    let (graph, planes, extra) = if two_plane {
        // With a full normalized range, 1 / LOW_GAIN covers the FP24-rounded coarse
        // quantizer's residual without clipping on the release grid.
        let radius = (128.0 + off).min(127.0 - off) / inv;
        ensure!(radius >= 1.0 && inv * radius >= 126.0, "one-call planes require a near-symmetric grid covering [-1,1]");
        let stored_k = if rebuild { logical_k } else { k };
        (projection(weight, stored_k, k, n, rows, true)?, 2, json!({"kind":"projection2", "low_gain_bits": LOW_GAIN.to_bits()}))
    } else if rebuild {
        (projection(weight, logical_k, k, n, rows, false)?, 1, json!({"kind":"single"}))
    } else {
        let rmap = encode(&mut linear, true);
        let output_arena = info["memory"]
            .as_array()
            .context("memory")?
            .iter()
            .find(|m| m["name"] == "OUTPUT")
            .and_then(|m| m["size"].as_u64())
            .context("OUTPUT size")? as usize;
        let output_layout = tensor(n, 1, rows, false);
        let memory = vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: k * rows },
            MemRegion { name: "OUTPUT", size: output_arena.max(output_layout.size) },
            MemRegion { name: "TEMP", size: 0 },
        ];
        (
            NpuGraph {
                layers: linear.iter().map(|c| c.high(2) as usize + 1).max().unwrap(),
                commands: linear.len(),
                rmap,
                weight: weight.to_vec(),
                memory,
                input: tensor(k, 1, rows, true),
                output: output_layout,
                own_lowering: Some("host-encoded VLA row linear"),
            },
            1,
            json!({"kind":"single"}),
        )
    };
    let mut meta = extra;
    meta["version"] = json!(1);
    meta["logical_input"] = json!(logical_k);
    meta["inv_bits"] = json!(inv.to_bits());
    meta["off_bits"] = json!(off.to_bits());
    super::write_graph_with_input(&graph, "vla_row", profile, output, (vec![1, k, planes, rows], vec![1, n, 1, rows]), Some(meta))
}
