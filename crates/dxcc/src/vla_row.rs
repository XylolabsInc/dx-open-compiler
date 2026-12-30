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
    let max_c = if expected == "OUTPUT" { 65472 } else { 16384 };
    let [1, c, 1, rows @ 2..=512] = dims[..] else { bail!("expected [1,C,1,rows] on {expected}") };
    ensure!((1..=max_c).contains(&c), "expected [1,C,1,rows] on {expected}");
    let align = if expected == "OUTPUT" && c <= 64 && t["align_unit"] == 16 { 16 } else { 64 };
    ensure!(
        t["dtype"] == "FLOAT32"
            && t["dtype_encoded"] == "FLOAT32"
            && t["layout"] == "ALIGNED"
            && t["scale"].is_null()
            && t["bias"].is_null()
            && t["align_unit"] == align
            && t["transpose"] == if expected == "INPUT" { "CHANNEL_FIRST_TO_LAST" } else { "CHANNEL_LAST_TO_FIRST" }
            && t["shape_encoded"] == json!([1, 1, rows, c])
            && t["memory"]["name"] == expected
            && t["memory"]["offset"] == 0
            && t["memory"]["size"] == 4 * rows * c.next_multiple_of(align),
        "unexpected FP32 row tensor in {expected}"
    );
    Ok((c, rows, align))
}

fn tensor(ch: usize, planes: usize, rows: usize, align_unit: usize, input: bool) -> TensorLayout {
    TensorLayout {
        shape_encoded: vec![1, planes, rows, ch],
        align_unit,
        transpose: Some(if input { "CHANNEL_FIRST_TO_LAST" } else { "CHANNEL_LAST_TO_FIRST" }),
        size: planes * rows * if input { ch } else { 4 * ch.next_multiple_of(align_unit) },
        name_encoded: if input { "%arg0" } else { "%out" },
        region: if input { "INPUT" } else { "OUTPUT" },
        formatted: input.then_some(FORMATTED_SCALE_BIAS),
    }
}

/// Identify the conversion prefix, including stores overlapped with the next conversion.
/// Verify that the stores describe a complete channel-blocked tensor.
fn conversion(cmds: &[Command], logical_k: u32, rows: u32) -> Result<(usize, u32, f32, f32)> {
    let first = cmds.first().context("empty rmap")?;
    let (inv, off) = grid(first)?;
    let base = cmds
        .iter()
        .take_while(|c| matches!(c.get(0), 0x820 | 0x800))
        .find(|c| c.get(139) != 0)
        .context("missing conversion store")?
        .get(141);
    let blocks = logical_k.div_ceil(64);
    let (mut converted, mut stored) = (0, 0);
    for (i, c) in cmds.iter().enumerate() {
        match c.get(0) {
            0x820 => {
                let px = c.low(97);
                let units = 4 * blocks * px;
                // A narrow conversion can name only the valid channels in word 97.
                // The FP32 load and the INT8 store still use 64 lanes per row.
                let narrow = logical_k < 64 && c.high(97) == logical_k && c.get(94) == 0x40_0040;
                let padded = c.high(97) == 64 * blocks && c.get(1) == 0x4040_2000;
                ensure!(
                    c.high(2) == first.high(2)
                        && (padded || narrow && matches!(c.get(1), 0x4000_0000 | 0x4040_2000))
                        && c.get(13) == 0x60_0088
                        && c.get(14) == 127
                        && c.get(15) == (-128i32 as u32)
                        && c.get(17) == inv.to_bits()
                        && c.get(18) == off.to_bits()
                        && px > 0
                        && c.get(96) == px
                        && c.high(134) == 0x4001
                        && c.low(134) == units
                        && c.get(135) == units
                        && c.get(136) == 4 * blocks * converted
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
                ensure!(len.is_multiple_of(blocks), "misaligned contiguous conversion store");
                let px = len / blocks;
                ensure!(blocks == 1 || (stored == 0 && px == rows), "a contiguous store cannot describe a partial multi-block tensor");
                px
            } else {
                ensure!(high == 0x4000 | blocks && c.get(140) == rows, "unsupported blocked conversion store");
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

fn projection(weight: &[u8], stored_k: usize, k: usize, n: usize, rows: usize) -> Result<NpuGraph> {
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
    g.output_layout(tensor(n, 1, rows, 64, false));
    let x = g.input_blocks(k, 2 * rows, tensor(k, 2, rows, 64, true))?;
    let hi = g.output();
    let coeffs = (&codes[..], &sb[..n], &sb[n..]);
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
    let (logical_k, rows, _) = shape(input, "INPUT")?;
    let (n, output_rows, output_align) = shape(out, "OUTPUT")?;
    // The input buffer uses physical lanes even when the linear has fewer weight rows.
    let k = logical_k.next_multiple_of(64);
    let mut cmds = decode(section("rmap")?)?;
    ensure!(
        info["counts"]["cmd"] == cmds.len()
            && output_rows == rows
            && cmds.iter().enumerate().all(|(i, c)| c.checksum_ok() && c.get(238) == 0 && c.get(239) == 0 && c.low(2) == i as u32),
        "unexpected command stream or row geometry"
    );
    let weight = section("weight")?;
    let (start, scratch, inv, off) = conversion(&cmds, logical_k as u32, rows as u32)?;
    let mut linear = cmds.split_off(start);
    let packed = linear
        .iter()
        .any(|c| [(130, 125), (215, 210)].into_iter().any(|(fetch, ctrl)| c.get(fetch) != 0 && ((c.get(ctrl) >> 4) & 15) != 4));
    ensure!(!packed && linear.iter().any(|c| c.get(0) == 0x2008), "expected INT8 linear weights");
    retarget(&mut linear, scratch, k as u32, rows as u32)?;
    let (graph, planes, extra) = if two_plane {
        // With a full normalized range, 1 / LOW_GAIN covers the FP24-rounded coarse
        // quantizer's residual without clipping on the release grid.
        let radius = (128.0 + off).min(127.0 - off) / inv;
        ensure!(radius >= 1.0 && inv * radius >= 126.0, "one-call planes require a near-symmetric grid covering [-1,1]");
        let stored_k = if logical_k < 64 && weight.len() == n * (8 + logical_k) { logical_k } else { k };
        (projection(weight, stored_k, k, n, rows)?, 2, json!({"kind":"projection2", "low_gain_bits": LOW_GAIN.to_bits()}))
    } else {
        let rmap = encode(&mut linear, true);
        let output_arena = info["memory"]
            .as_array()
            .context("memory")?
            .iter()
            .find(|m| m["name"] == "OUTPUT")
            .and_then(|m| m["size"].as_u64())
            .context("OUTPUT size")? as usize;
        let input_layout = tensor(k, 1, rows, 64, true);
        let output_layout = tensor(n, 1, rows, output_align, false);
        let memory = vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: input_layout.size },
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
                input: input_layout,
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
    let io = super::GraphIo { vla_input: Some(meta), ..Default::default() };
    super::write_graph_with_input(&graph, "vla_row", profile, output, (vec![1, k, planes, rows], vec![1, n, 1, rows]), io)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dxcc_target::m1a_check::{Regions, check};
    use dxcc_target::m1a_rows::{RowPlace, commands as row_commands, conversion_groups, convert, plan_rows, store_blocks};

    #[test]
    fn narrow_input_loads_one_padded_block() {
        let (mut conv, bank) = convert(64, 64, (0, false), 127.0, 0.0);
        conv.set(1, 0x4000_0000);
        conv.set_halves(97, 32, 64);
        let store = store_blocks(64, 64, bank, (0xc00, 64, 0));
        let mut linear = Command::default();
        linear.set(0, 0x2008);
        linear.set_halves(2, 3, 2);
        linear.set(13, 0x1_0280);
        linear.set(96, 64);
        linear.set_halves(99, 32, 0x840);
        linear.set_halves(134, 0xc001, 64);
        linear.set(135, 64);
        linear.set(136, 0xc00);
        linear.set(137, 64);
        let mut cmds = [conv, store, linear];
        let (start, scratch, inv, off) = conversion(&cmds, 32, 64).unwrap();
        assert_eq!((start, scratch, inv, off), (2, 0xc00, 127.0, 0.0));
        retarget(&mut cmds[start..], scratch, 64, 64).unwrap();
        let load = &cmds[start];
        assert_eq!(load.high(99), 32);
        assert_eq!([load.get(134), load.get(135), load.get(136), load.get(137)], [0x4001_0040, 64, 0, 64]);
        assert_eq!(tensor(64, 1, 64, 64, true).size, 4096);
    }

    #[test]
    fn narrow_output_keeps_its_alignment() {
        for (channels, size) in [(32, 8192), (64, 16384)] {
            let out = json!({
                "shape": [1, channels, 1, 64], "shape_encoded": [1, 1, 64, channels],
                "dtype": "FLOAT32", "dtype_encoded": "FLOAT32", "layout": "ALIGNED", "align_unit": 16,
                "transpose": "CHANNEL_LAST_TO_FIRST", "memory": {"name": "OUTPUT", "offset": 0, "size": size}
            });
            let (n, rows, align) = shape(&out, "OUTPUT").unwrap();
            let layout = tensor(n, 1, rows, align, false);
            assert_eq!(layout.shape_encoded, [1, 1, 64, channels]);
            assert_eq!(layout.align_unit, 16);
            assert_eq!(layout.size, size);
        }
    }

    fn assert_store_coverage(cmds: &[Command], total_units: usize, row_units: usize) {
        let mut hits = vec![0u32; total_units];
        for c in cmds {
            for base in [139, 224] {
                if c.get(base) == 0 {
                    continue;
                }
                let segs = (c.high(base) & 0x3fff) as usize;
                let len = c.low(base) as usize;
                let stride = c.get(base + 1) as usize;
                let dst = c.get(base + 2) as usize;
                assert_eq!(stride, row_units);
                for p in 0..segs {
                    let start = dst + p * stride;
                    assert!(start + len <= total_units, "store range {start}+{len} outside 0..{total_units}");
                    for h in &mut hits[start..start + len] {
                        *h += 1;
                    }
                }
            }
        }
        assert!(hits.iter().all(|&h| h == 1), "expected every output unit written once");
    }

    #[test]
    fn wide_output_one_and_two_planes_cover_all_outputs_once() {
        let (k, n, rows) = (2560usize, 19456usize, 128usize);
        let row_units = n / 16;
        let total_units = rows * row_units;
        let tensor_json = |ch: usize, name: &str| {
            json!({
                "shape": [1, ch, 1, rows], "shape_encoded": [1, 1, rows, ch],
                "dtype": "FLOAT32", "dtype_encoded": "FLOAT32", "layout": "ALIGNED", "align_unit": 64,
                "transpose": if name == "INPUT" { "CHANNEL_FIRST_TO_LAST" } else { "CHANNEL_LAST_TO_FIRST" },
                "memory": {"name": name, "offset": 0, "size": 4 * rows * ch.next_multiple_of(64)}
            })
        };
        assert_eq!(shape(&tensor_json(n, "OUTPUT"), "OUTPUT").unwrap(), (n, rows, 64));
        assert_eq!(shape(&tensor_json(65472, "OUTPUT"), "OUTPUT").unwrap(), (65472, rows, 64));
        assert!(shape(&tensor_json(65473, "OUTPUT"), "OUTPUT").is_err());
        assert!(shape(&tensor_json(n, "INPUT"), "INPUT").is_err());
        assert!(shape(&tensor_json(16385, "INPUT"), "INPUT").is_err());

        // One-plane: exact 2560x19456, 128-row tiling retargeted from scratch to INPUT.
        let scratch = total_units as u32;
        let mut cmds = Vec::new();
        let mut done = 0usize;
        for gs in conversion_groups(k, rows).unwrap() {
            let (mut conv, bank) = convert(k, gs, ((4 * (k / 64) * done) as u32, false), 127.0, 0.0);
            conv.set_halves(2, 1, cmds.len() as u32);
            cmds.push(conv);
            let mut st = store_blocks(k, gs, bank, (scratch, rows, done));
            st.set_halves(2, 1, cmds.len() as u32);
            cmds.push(st);
            done += gs;
        }
        let conv_len = cmds.len();
        let mut plan = plan_rows(k, n, rows).unwrap();
        assert_eq!((plan.tiles(), plan.groups.as_slice(), plan.double_buffered), (31, &[64, 64][..], false));
        plan.place = RowPlace {
            layer: 3,
            input: (scratch, rows, 0, false),
            output: (0, row_units as u32),
            split: None,
            weights: (0, row_units as u32, (8 * n / 64) as u32),
        };
        cmds.extend(row_commands(&plan, conv_len));
        assert_eq!(cmds.len() - conv_len, 124);
        let (start, got_scratch, inv, off) = conversion(&cmds, k as u32, rows as u32).unwrap();
        assert_eq!((start, got_scratch, inv, off), (conv_len, scratch, 127.0, 0.0));
        let mut linear = cmds.split_off(start);
        retarget(&mut linear, got_scratch, k as u32, rows as u32).unwrap();
        for c in &mut linear {
            c.seal();
        }
        let regions = Regions { weight: (n * (8 + k)) as u64, input: (rows * k) as u64, output: (4 * rows * n) as u64 };
        assert_eq!(check(&linear, &regions), Vec::<String>::new());
        assert_store_coverage(&linear, total_units, row_units);

        // Two-plane rebuild at wide N = 19456 (256 pixels across hi/lo planes plus elementwise combine).
        let k2 = 128usize;
        let weight = vec![0u8; n * (8 + k2)];
        let graph = projection(&weight, k2, k2, n, rows).unwrap();
        assert_eq!(graph.input.shape_encoded, [1, 2, rows, k2]);
        assert_eq!(graph.input.size, 2 * rows * k2);
        assert_eq!(graph.output.shape_encoded, [1, 1, rows, n]);
        assert_eq!(graph.output.size, 4 * rows * n);
        let cmds2 = decode(&graph.rmap).unwrap();
        let linear_end = cmds2.iter().take_while(|c| c.high(2) == 0).count();
        assert!(linear_end > 0 && linear_end < cmds2.len());
        assert_store_coverage(&cmds2[..linear_end], 2 * total_units, row_units);
        let (mut lo_scaled, mut hi_added) = (vec![0u32; total_units], vec![0u32; total_units]);
        let (pairs, rem) = cmds2[linear_end..].as_chunks::<2>();
        assert!(rem.is_empty());
        for [c, st] in pairs {
            assert_eq!(st.get(0), 0x2000);
            if c.get(0) == 0x2020 && c.get(13) == 0x80 {
                let (len, src) = (c.low(134) as usize, c.get(136) as usize);
                assert!(src >= total_units && src + len <= 2 * total_units);
                for h in &mut lo_scaled[src - total_units..src - total_units + len] {
                    *h += 1;
                }
            } else if c.get(0) == 0x2020 && c.get(13) == 0x6080 {
                let (len, src, dst) = (c.low(134) as usize, c.get(136) as usize, st.get(141) as usize);
                assert_eq!((st.low(139) as usize, dst), (len, src));
                for h in &mut hi_added[dst..dst + len] {
                    *h += 1;
                }
            } else {
                panic!("unexpected combine command: {c:?}");
            }
        }
        assert!(lo_scaled.iter().all(|&h| h == 1) && hi_added.iter().all(|&h| h == 1));

        // Exact 2560x19456 two-plane linear tiling (256 pixels, 4 groups of 64, 31 tiles, 18/18 SRAM banks).
        let mut plan2 = plan_rows(k, n, 2 * rows).unwrap();
        assert_eq!((plan2.tiles(), plan2.groups.as_slice(), plan2.double_buffered), (31, &[64, 64, 64, 64][..], false));
        plan2.place = RowPlace {
            layer: 0,
            input: (0, 2 * rows, 0, true),
            output: (0, row_units as u32),
            split: Some((rows, total_units as u32)),
            weights: (0, row_units as u32, (8 * n / 64) as u32),
        };
        let mut linear2 = row_commands(&plan2, 0);
        assert_eq!(linear2.len(), 248);
        for c in &mut linear2 {
            c.seal();
        }
        let regions2 = Regions { weight: (n * (8 + k)) as u64, input: (2 * rows * k) as u64, output: (2 * 4 * rows * n) as u64 };
        assert_eq!(check(&linear2, &regions2), Vec::<String>::new());
        assert_store_coverage(&linear2, 2 * total_units, row_units);
    }
}
