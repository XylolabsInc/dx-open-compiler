// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Small standalone M1A graphs that move the `openpilot-DEEPX` host preprocessing and
//! postprocessing ops onto the DX-M1 while keeping the vendor-compiled model pack unchanged:
//!
//! - [`openpilot_driving_prep_graph`]: driving input normalization `(u8 - 127.5) / 63.75` for
//!   `imgs` (`786,432` uint8 bytes -> `[1, 24, 128, 256]` FP32).
//! - [`openpilot_monitoring_prep_graph`]: driver-monitoring `/ 255.0` scaling and space-to-depth
//!   rearrangement (`1,382,400` uint8 bytes -> `[1, 16, 240, 360]` FP32 `img_s2d`, stored in
//!   native channel-last DRAM order `[1, 240, 360, 16]` with `CHANNEL_LAST_TO_FIRST`).
//! - [`openpilot_monitoring_sigmoid_graph`]: driver-monitoring output sigmoid decode (`[1, 553]`
//!   FP32 -> `[1, 41]` FP32, applying 8-table FP24 sigmoid to indices `12..20`, `32..40`, and
//!   `40` while passing `0..12` and `20..32` through unchanged).
//!
//! Every emitted command uses single-PE forms (`w205 == 0x3F3F_3F3F`), distinct weight ranges
//! per fetch, and closes every layer with a store (`w125 == 2`), reusing only forms already
//! validated by `m1a_check` and `dxcc-sim`.

use super::{Binary, GraphBuilder, Pwl};
use crate::m1a::{CLS_STORE, CLS_STORE_INPUT, DMA, DMA_INT8_IN, LANES, NO_EVENT, NONE4, sram, store};
use crate::m1a_cnn::r24;
use crate::m1a_conv::CLS_CONV_INT8;
use crate::m1a_route::sigmoid_tables;
use crate::{NpuGraph, PACKED_RGB, TargetError, TensorLayout};
use dxcc_command::Command;

/// Pack the 24 contiguous image planes into 64-channel camera pixels.
/// The formatter centers each byte. The native INT8 block layout then
/// treats a group of 64 pixels as one row, with one block per plane.
/// A sparse projection permutes and scales the live channels in one pass.
pub fn driving_native() -> Result<NpuGraph, TargetError> {
    const PIXELS: usize = 128 * 256;
    const TOTAL: usize = PIXELS * 24;
    const K: usize = 24 * 64;
    const N: usize = 64 * 64;
    let mut g = GraphBuilder::new(PIXELS * 64);
    g.input = Some((TOTAL, TOTAL));
    g.input_layout = Some(TensorLayout {
        shape_encoded: DRIVING_PREP_INPUT_SHAPE.to_vec(),
        align_unit: LANES,
        transpose: None,
        size: TOTAL,
        name_encoded: "%arg0",
        region: "INPUT",
        formatted: PACKED_RGB,
    });
    let codes = g.alloc_i8(TOTAL)?;
    for i in 0..16 {
        let unit = i * (64 * 256 * 3 / 64);
        emit_byte_convert_1pe(&mut g, 64, 256, unit, codes.at + unit);
    }
    let mut q = vec![0i8; N * K];
    let mut bias = vec![0.; N];
    for p in 0..64 {
        for c in 0..24 {
            let j = p * 64 + c;
            q[j * K + c * 64 + p] = 1;
            bias[j] = r24(2. / 255.);
        }
    }
    let out = g.output();
    // Gather 64 blocks from each plane. The eight tiles share the
    // permutation weights and their order in DRAM.
    const BATCH: usize = 64;
    let tile = g.alloc_i8(BATCH * K)?;
    let mut packed = None;
    for b in 0..PIXELS / (64 * BATCH) {
        let layer = g.next_layer();
        for c in 0..24u32 {
            let mut cmd = Command::default();
            cmd.set(120, NONE4);
            cmd.set(205, NONE4);
            cmd.set_halves(134, DMA_INT8_IN, 64);
            cmd.set(135, 64);
            cmd.set(136, codes.at + c * 512 + b as u32 * 64);
            cmd.set(137, 64);
            cmd.set(138, sram(1) + c * 64);
            g.push(cmd, layer);
        }
        emit_store_1pe(&mut g, layer, CLS_STORE_INPUT, LANES, 24 * 64, tile.at, 1);
        let (plan, commands) = g.linear_commands(tile, BATCH, out.row(b, 8))?;
        if packed.is_none() {
            packed = Some(crate::m1a::pack_weights(&plan, &q, &[r24(4. / 255.); N], &bias)?);
        }
        g.linear_layer();
        g.cmds.extend(commands);
    }
    g.weight = packed.unwrap();
    g.finish()
}

/// Logical/encoded `PRE_FORMATTER` uint8 input shape for `driving_prep.dxnn` (`1024 * 256 * 3 = 786,432`).
pub const DRIVING_PREP_INPUT_SHAPE: [usize; 4] = [1, 1024, 256, 3];
/// Logical/encoded FP32 output shape for `driving_prep.dxnn` (`24 * 128 * 256 = 786,432`).
pub const DRIVING_PREP_OUTPUT_SHAPE: [usize; 4] = [1, 24, 128, 256];

/// Logical/encoded `PRE_FORMATTER` uint8 input shape for `monitoring_prep.dxnn` (`720 * 640 * 3 = 1,382,400`).
pub const MONITORING_PREP_INPUT_SHAPE: [usize; 4] = [1, 720, 640, 3];
/// Logical FP32 output shape for `monitoring_prep.dxnn` (`16 * 240 * 360 = 1,382,400`).
pub const MONITORING_PREP_OUTPUT_SHAPE: [usize; 4] = [1, 16, 240, 360];

/// Logical FP32 input length for `monitoring_sigmoid.dxnn` (matches `dmonitoring_*.dxnn` output).
pub const MONITORING_SIGMOID_INPUT_LEN: usize = 553;
/// Logical FP32 output length for `monitoring_sigmoid.dxnn` (indices `0..41` decoded).
pub const MONITORING_SIGMOID_OUTPUT_LEN: usize = 41;

/// Build `driving_prep.dxnn`: converts `786,432` raw `uint8` bytes (`[1, 1024, 256, 3]`,
/// `PRE_FORMATTER`) to FP32 `[1, 24, 128, 256]` via `y = (u - 127.5) / 63.75`.
///
/// Each of 16 chunks of `49,152` bytes (`64 x 256 x 3`, `768` units):
/// 1. Single-PE `convert-uint8-to-int8` (`0x808`, `w13 = 0x88`): exact `q = u - 128` into scratch.
/// 2. Three `dequant` layers of `16,384` elements with `s = r24(4/255)` and `off = r24(2/255)`,
///    evaluating `q * (4/255) + 2/255 = (u - 127.5) / 63.75` directly into `OUTPUT`.
pub fn openpilot_driving_prep_graph() -> Result<NpuGraph, TargetError> {
    const TOTAL: usize = 24 * 128 * 256;
    const CHUNK_ROWS: usize = 64;
    const CHUNK_WIDTH: usize = 256;
    const CHUNK_BYTES: usize = CHUNK_ROWS * CHUNK_WIDTH * 3;
    const CHUNKS: usize = TOTAL / CHUNK_BYTES;
    const DEQUANT_STEP: usize = CHUNK_BYTES / 3;

    let mut g = GraphBuilder::new(TOTAL);
    g.input = Some((TOTAL, TOTAL));
    g.input_layout = Some(TensorLayout {
        shape_encoded: DRIVING_PREP_INPUT_SHAPE.to_vec(),
        align_unit: LANES,
        transpose: None,
        size: TOTAL,
        name_encoded: "%arg0",
        region: "INPUT",
        formatted: PACKED_RGB,
    });
    g.output_layout = Some(TensorLayout {
        shape_encoded: DRIVING_PREP_OUTPUT_SHAPE.to_vec(),
        align_unit: LANES,
        transpose: None,
        size: 4 * TOTAL,
        name_encoded: "%out",
        region: "OUTPUT",
        formatted: None,
    });
    // Non-empty WEIGHT region so the kernel driver accepts the graph (as `stage_copy_graph` does).
    g.constant(&[0.0; 16]);

    let out = g.output();
    let scr_i8 = g.alloc_i8(CHUNK_BYTES)?;
    let scale = r24(4.0 / 255.0);
    let offset = r24(2.0 / 255.0);

    for chunk in 0..CHUNKS {
        let src_unit = (chunk * (CHUNK_BYTES / LANES)) as u32;
        emit_byte_convert_1pe(&mut g, CHUNK_ROWS as u32, CHUNK_WIDTH as u32, src_unit, scr_i8.at);
        for j in 0..3 {
            let src = scr_i8.slice(j * DEQUANT_STEP, DEQUANT_STEP);
            let dst = out.slice(chunk * CHUNK_BYTES + j * DEQUANT_STEP, DEQUANT_STEP);
            g.dequant(src, scale, offset, dst)?;
        }
    }

    g.free(scr_i8)?;
    g.finish()
}

/// Build `monitoring_prep.dxnn`: converts `1,382,400` raw `uint8` bytes (`[1, 720, 640, 3]`,
/// `PRE_FORMATTER`) into `img_s2d` (`[1, 16, 240, 360]` FP32, encoded in native channel-last
/// DRAM layout `[1, 240, 360, 16]` with `align_unit = 16` and `CHANNEL_LAST_TO_FIRST`):
///
/// `img_s2d[4 * a_lo + c, a_hi, b] = input_img[((4 * a_hi + a_lo) * 360 + b) * 4 + c] / 255.0`.
///
/// Processes `240` spatial rows in `48` chunks of `5` `a_hi` slices (`28,800` bytes = `450` INT8
/// units = `1,800` FP32 units <= 1 SRAM bank):
/// 1. Single-PE `convert-uint8-to-int8` (`15 x 640 x 3 = 28,800` B): exact `q = u - 128`.
/// 2. Exact integer `dequant(1.0, 0.0)` into FP32 scratch (`1,800` units, split `16,384 + 12,416`).
/// 3. Single-PE SRAM unit transpose `[5, 4, 90] -> [5, 90, 4]` via `prefetch-output`, 20 strided
///    `copy-sram` (`0xD05A_0001`) commands, and `store-float32`, grouping each 4 consecutive
///    output pixels (`4 x 16 = 64` values) together.
/// 4. Exact integer `quant_act(Pwl::linear(1.0))` back to INT8 scratch (`-128..=127`).
/// 5. Eight single-PE `K = 64, N = 64` linear layers (`[64, 64, 64, 64, 64, 64, 34, 32]` = `450`
///    64-element groups, batched by 4 with strided FP32 output) applying the exact `64 x 64`
///    within-group permutation matrix `q_perm` with `s = r24(1/255)` and `b = r24(128/255)` into
///    `OUTPUT`.
pub fn openpilot_monitoring_prep_graph() -> Result<NpuGraph, TargetError> {
    const HEIGHT: usize = 240;
    const WIDTH: usize = 360;
    const CHANNELS: usize = 16;
    const TOTAL: usize = HEIGHT * WIDTH * CHANNELS;
    const SLICE_ROWS: usize = 5;
    const CHUNKS: usize = HEIGHT / SLICE_ROWS;
    const CHUNK_ELEMS: usize = SLICE_ROWS * WIDTH * CHANNELS;
    const CONV_ROWS: u32 = 15;
    const CONV_WIDTH: u32 = 640;
    const CHUNK_U8_UNITS: u32 = (CHUNK_ELEMS / LANES) as u32;
    const CHUNK_F32_UNITS: u32 = (CHUNK_ELEMS / 16) as u32;
    const SLICE_F32_UNITS: u32 = (WIDTH * CHANNELS / 16) as u32;
    const ROW_F32_UNITS: u32 = (WIDTH * 4 / 16) as u32;
    const DEQUANT_SLICES: [(usize, usize); 2] = [(0, 16_384), (16_384, CHUNK_ELEMS - 16_384)];
    const LINEAR_PX: [usize; 8] = [64, 64, 64, 64, 64, 64, 34, 32];

    let mut g = GraphBuilder::new(TOTAL);
    g.input = Some((TOTAL, TOTAL));
    g.input_layout = Some(TensorLayout {
        shape_encoded: MONITORING_PREP_INPUT_SHAPE.to_vec(),
        align_unit: LANES,
        transpose: None,
        size: TOTAL,
        name_encoded: "%arg0",
        region: "INPUT",
        formatted: PACKED_RGB,
    });
    g.output_layout = Some(TensorLayout {
        shape_encoded: vec![1, HEIGHT, WIDTH, CHANNELS],
        align_unit: 16,
        transpose: Some("CHANNEL_LAST_TO_FIRST"),
        size: 4 * TOTAL,
        name_encoded: "%out",
        region: "OUTPUT",
        formatted: None,
    });

    // Within each 64-element group, input lane `a_lo * 16 + b_sub * 4 + c` maps to
    // NHWC output lane `b_sub * 16 + a_lo * 4 + c` (four consecutive 16-channel pixels).
    let mut q_perm = [0i8; LANES * LANES];
    for b_sub in 0..4 {
        for a_lo in 0..4 {
            for c in 0..4 {
                let inp = a_lo * 16 + b_sub * 4 + c;
                let out_idx = b_sub * 16 + a_lo * 4 + c;
                q_perm[out_idx * LANES + inp] = 1;
            }
        }
    }
    let s_perm = [r24(1.0 / 255.0); LANES];
    let b_perm = [r24(128.0 / 255.0); LANES];
    let id_pwl = Pwl::linear(1.0);

    let out = g.output();
    let scr_i8 = g.alloc_i8(CHUNK_ELEMS)?;
    let scr_f32 = g.alloc_f32(CHUNK_ELEMS)?;

    for chunk in 0..CHUNKS {
        emit_byte_convert_1pe(&mut g, CONV_ROWS, CONV_WIDTH, chunk as u32 * CHUNK_U8_UNITS, scr_i8.at);
        for (off, len) in DEQUANT_SLICES {
            g.dequant(scr_i8.slice(off, len), 1.0, 0.0, scr_f32.slice(off, len))?;
        }
        let layer = g.next_layer();
        emit_prefetch_output_1pe(&mut g, layer, scr_f32.at, CHUNK_F32_UNITS, 1);
        for m in 0..SLICE_ROWS as u32 {
            for a_lo in 0..4u32 {
                emit_copy_1pe(
                    &mut g,
                    layer,
                    ROW_F32_UNITS,
                    1,
                    1,
                    sram(1) + m * SLICE_F32_UNITS + a_lo * ROW_F32_UNITS,
                    4,
                    sram(2) + m * SLICE_F32_UNITS + a_lo,
                );
            }
        }
        emit_store_1pe(&mut g, layer, CLS_STORE, CHUNK_ELEMS, CHUNK_F32_UNITS, scr_f32.at, 2);

        for (off, len) in DEQUANT_SLICES {
            g.quant_act(scr_f32.slice(off, len), &id_pwl, scr_i8.slice(off, len), None)?;
        }
        let mut px_done = 0usize;
        for px in LINEAR_PX {
            let count = px * LANES;
            g.linear(
                scr_i8.slice(px_done * LANES, count),
                px,
                &q_perm,
                &s_perm,
                &b_perm,
                out.slice(chunk * CHUNK_ELEMS + px_done * LANES, count),
            )?;
            px_done += px;
        }
    }

    g.free(scr_f32)?;
    g.free(scr_i8)?;
    g.finish()
}

/// Build `monitoring_sigmoid.dxnn`: takes the `[1, 553]` FP32 output of `dmonitoring_*.dxnn`
/// (64-aligned to `576` floats in `INPUT`) and outputs `[1, 41]` FP32 (`64`-aligned in `OUTPUT`)
/// with 8-table FP24 sigmoid applied to indices `12..20`, `32..40`, and `40`, and raw values
/// preserved on `0..12` and `20..32`.
pub fn openpilot_monitoring_sigmoid_graph() -> Result<NpuGraph, TargetError> {
    const ALIGNED_IN: usize = MONITORING_SIGMOID_INPUT_LEN.next_multiple_of(LANES);

    let mut g = GraphBuilder::new(LANES);
    g.set_total_input(ALIGNED_IN)?;
    g.input_layout = Some(TensorLayout {
        shape_encoded: vec![1, MONITORING_SIGMOID_INPUT_LEN],
        align_unit: LANES,
        transpose: None,
        size: 4 * ALIGNED_IN,
        name_encoded: "%arg0",
        region: "INPUT",
        formatted: None,
    });
    g.output_layout = Some(TensorLayout {
        shape_encoded: vec![1, MONITORING_SIGMOID_OUTPUT_LEN],
        align_unit: LANES,
        transpose: None,
        size: 4 * LANES,
        name_encoded: "%out",
        region: "OUTPUT",
        formatted: None,
    });

    let out = g.output();
    let x = g.alloc_f32(LANES)?;
    let sig = g.alloc_f32(LANES)?;
    let tmp = g.alloc_f32(LANES)?;

    g.input_copy_slice(0, LANES, 1.0, x)?;
    let tables = sigmoid_tables();
    g.act(x, &tables[0], sig)?;
    for t in &tables[1..] {
        g.act(x, t, tmp)?;
        g.binary(Binary::Add, sig, tmp, sig)?;
    }

    let mut sig_mask = [0.0f32; LANES];
    let mut pass_mask = [0.0f32; LANES];
    for i in 0..MONITORING_SIGMOID_OUTPUT_LEN {
        if (12..20).contains(&i) || (32..=40).contains(&i) {
            sig_mask[i] = 1.0;
        } else {
            pass_mask[i] = 1.0;
        }
    }

    g.mul_const(sig, &sig_mask, tmp)?;
    g.mul_const(x, &pass_mask, x)?;
    g.binary(Binary::Add, x, tmp, out)?;

    g.free(tmp)?;
    g.free(sig)?;
    g.free(x)?;
    g.finish()
}

// --- single-PE helpers matching `m1a_cnn` and `step_a` recorded command forms ------------------

/// Single-PE `convert-uint8-to-int8` (`0x808`, `w13 = 0x88`) plus closing `store-int8` (`w125 = 2`):
/// reads `rows * width * 3` contiguous `uint8` bytes (must be a multiple of 64 bytes and fit in
/// one SRAM bank) from `INPUT` at `src_unit`, converts each byte `u` to `q = u - 128`, and stores
/// the INT8 bytes into `OUTPUT` at `dst_at`.
pub(super) fn emit_byte_convert_1pe(g: &mut GraphBuilder, rows: u32, width: u32, src_unit: u32, dst_at: u32) {
    let px = rows * width;
    let bytes = px * 3;
    debug_assert_eq!(bytes % LANES as u32, 0);
    let u = bytes / LANES as u32;
    let layer = g.next_layer();

    let mut c = Command::default();
    c.set(0, CLS_CONV_INT8);
    c.set(1, 0x0040_2000);
    c.set(13, 0x88);
    c.set(14, 0x7F);
    c.set(15, 0xFFFF_FF80);
    c.set_f32(17, 1.0);
    c.set_f32(18, -128.0);
    c.set(83, px * 64);
    c.set_halves(85, u, 0);
    c.set(92, 0x8001_0004);
    c.set(94, 0x40_0040);
    c.set_halves(95, rows, width);
    c.set(96, px);
    c.set_halves(97, 3, rows);
    c.set_halves(98, width, 0);
    c.set(101, 0x21);
    c.set(102, 0x41_0000);
    c.set(113, 0x2000_0000);
    c.set(116, u);
    c.set(118, 0x1E00);
    c.set(119, (1u32 << 30) / width + 1);
    c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
    c.set(125, 1);
    c.set_halves(134, DMA, u);
    c.set(135, u);
    c.set(136, src_unit);
    c.set(137, u);
    c.set(138, sram(0));
    c.set(177, 0x8001_0000);
    c.set_halves(179, LANES as u32, 0);
    c.set(187, 0x41_0000);
    c.set(205, NONE4);
    g.push(c, layer);

    emit_store_1pe(g, layer, CLS_STORE_INPUT, LANES, u, dst_at, 1);
}

fn emit_prefetch_output_1pe(g: &mut GraphBuilder, layer: u32, at: u32, u: u32, bank: u8) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(205, NONE4);
    c.set_halves(134, DMA_INT8_IN, u);
    c.set(135, u);
    c.set(136, at);
    c.set(137, u);
    c.set(138, sram(u32::from(bank)));
    g.push(c, layer);
}

#[allow(clippy::too_many_arguments)]
fn emit_copy_1pe(g: &mut GraphBuilder, layer: u32, blocks: u32, seg_u: u32, src_stride: u32, src: u32, dst_stride: u32, dst: u32) {
    let mut c = Command::default();
    c.set(120, NONE4);
    c.set(205, NONE4);
    c.set_halves(134, 0xD000 | blocks, seg_u);
    c.set(135, src_stride);
    c.set(136, src);
    c.set(137, dst_stride);
    c.set(138, dst);
    g.push(c, layer);
}

fn emit_store_1pe(g: &mut GraphBuilder, layer: u32, cls: u32, ch: usize, n_units: u32, dst_at: u32, bank: u8) {
    let mut c = Command::default();
    c.set(0, cls);
    c.set_halves(94, ch.max(LANES) as u32, 0);
    c.set(120, NONE4);
    c.set(125, 2);
    store(&mut c, 139, n_units, dst_at, sram(u32::from(bank)));
    c.set(205, NONE4);
    g.push(c, layer);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn assert_graph_invariants(g: &NpuGraph) {
        let cmds = dxcc_command::decode(&g.rmap).unwrap();
        assert_eq!(cmds.len(), g.commands);
        let mut fetched_ranges: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut prev_layer: Option<u32> = None;
        let mut closed = true;

        for (idx, c) in cmds.iter().enumerate() {
            assert_eq!(c.get(205), NONE4, "command {idx} uses PE1");
            if c.get(130) != 0 {
                let len = c.high(131);
                let off = c.get(132);
                assert!(fetched_ranges.insert((off, len)), "command {idx} re-fetches weight range ({off}, {len})");
            }
            let layer = c.high(2);
            if prev_layer.is_some_and(|p| p != layer) {
                assert!(closed, "layer before command {idx} was not closed by a store");
            }
            prev_layer = Some(layer);
            closed = matches!(c.get(0), CLS_STORE | CLS_STORE_INPUT) && c.get(125) == 2;
        }
        assert!(closed, "final layer was not closed by a store");
    }

    #[test]
    fn driving_prep_graph_validates() {
        let g = openpilot_driving_prep_graph().unwrap();
        assert_eq!(g.input.shape_encoded, DRIVING_PREP_INPUT_SHAPE);
        assert_eq!(g.input.size, 786_432);
        assert_eq!(g.input.formatted, PACKED_RGB);
        assert_eq!(g.output.shape_encoded, DRIVING_PREP_OUTPUT_SHAPE);
        assert_eq!(g.output.size, 4 * 786_432);
        assert_eq!(g.commands, 128);
        assert_eq!(g.layers, 64);
        assert_eq!(g.weight.len(), 64);
        assert_graph_invariants(&g);
    }

    #[test]
    fn monitoring_prep_graph_validates() {
        let g = openpilot_monitoring_prep_graph().unwrap();
        assert_eq!(g.input.shape_encoded, MONITORING_PREP_INPUT_SHAPE);
        assert_eq!(g.input.size, 1_382_400);
        assert_eq!(g.input.formatted, PACKED_RGB);
        assert_eq!(g.output.shape_encoded, [1, 240, 360, 16]);
        assert_eq!(g.output.align_unit, 16);
        assert_eq!(g.output.transpose, Some("CHANNEL_LAST_TO_FIRST"));
        assert_eq!(g.output.size, 4 * 1_382_400);
        assert_eq!(g.commands, 2_304);
        assert_eq!(g.layers, 672);
        assert_eq!(g.weight.len(), 48 * 8 * 4_608);
        assert_graph_invariants(&g);

        let cmds = dxcc_command::decode(&g.rmap).unwrap();
        assert!(crate::m1a_check::unverified(&cmds).is_empty());
        let linears: Vec<_> = cmds.iter().filter(|c| c.get(0) == crate::m1a::CLS_LINEAR && c.high(99) != 0).collect();
        assert_eq!(linears.len(), 48 * 8);
        for c in linears {
            assert_eq!(c.get(1), 0x2040_2800);
            assert_eq!(c.get(113), 0x4000_0004);
            assert!(c.get(96) <= 64);
        }
    }

    #[test]
    fn monitoring_sigmoid_graph_validates() {
        let g = openpilot_monitoring_sigmoid_graph().unwrap();
        assert_eq!(g.input.shape_encoded, [1, MONITORING_SIGMOID_INPUT_LEN]);
        assert_eq!(g.input.size, 576 * 4);
        assert_eq!(g.output.shape_encoded, [1, MONITORING_SIGMOID_OUTPUT_LEN]);
        assert_eq!(g.output.size, 64 * 4);
        assert_eq!(g.commands, 38);
        assert_eq!(g.layers, 19);
        assert_eq!(g.weight.len(), 512);
        assert_graph_invariants(&g);
    }
}
