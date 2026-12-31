// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Prompt programs against the one-row program in the simulator.

use n40c_container::N40File;
use n40c_quant::{
    NPU40_A16_MAX, NPU40_A16_MIN, NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, encode_a16_s8s8_vec,
};
use n40c_sim::{Npu40Vm, LoadedProgram, VmConfig};
use n40c_target::{
    BatchedActLayout, batched_super_chunk_lim, pack_batched_activations_parity_chunk_row,
    pack_batched_activations_planar_tile_major, unpack_batched_output_planar_per_oc_tile,
};

use super::{PromptEdit, Shape, ensure, err};
use crate::Result;

/// A deterministic one-row input: `row` 0 covers the whole code range, 1 is zero, others are random.
pub fn input_row(shape: &Shape, row: usize) -> Vec<u8> {
    let a16 = shape.knobs.in_is_16();
    let (lo, hi) = if shape.bits == 6 {
        (-NPU40_W6_A16_CODE_MAX, NPU40_W6_A16_CODE_MAX)
    } else if a16 {
        (NPU40_A16_MIN, NPU40_A16_MAX)
    } else {
        (i32::from(i8::MIN), i32::from(i8::MAX))
    };
    let mut seed = 0x76cf_f38b_d4a1_2065_u64 ^ row as u64;
    let mut random = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 32) as usize
    };
    let mut codes = match row {
        0 => {
            // Sample across the entire representable range, including both endpoints when K >= 2.
            let mut codes: Vec<_> = (0..shape.k)
                .map(|k| {
                    lo + ((hi - lo) as u64 * k as u64 / shape.k.saturating_sub(1).max(1) as u64)
                        as i32
                })
                .collect();
            for i in (1..codes.len()).rev() {
                codes.swap(i, random() % (i + 1));
            }
            codes
        }
        1 => vec![0; shape.k],
        _ => (0..shape.k)
            .map(|_| lo + (random() % (hi - lo + 1) as usize) as i32)
            .collect(),
    };
    if shape.bits == 6 {
        let mut expanded = Vec::with_capacity(2 * codes.len());
        expanded.extend(codes.iter().map(|&v| NPU40_W6_PLANE_FACTOR * v));
        expanded.extend(codes);
        codes = expanded;
    }
    if a16 {
        encode_a16_s8s8_vec(&codes)
    } else {
        codes.resize(codes.len().next_multiple_of(64), 0);
        codes.into_iter().map(|v| v as u8).collect()
    }
}

/// Run a loaded program once and return its padded output.
pub fn launch(vm: &mut Npu40Vm, prog: &mut LoadedProgram, input: &[u8]) -> Result<Vec<u8>> {
    let input: Vec<i8> = input.iter().map(|&b| b as i8).collect();
    let mut result = vm
        .execute_loaded(prog, &[&input])
        .map_err(|e| err(e.to_string()))?;
    ensure!(result.outputs.len() == 1, "VM returned multiple outputs");
    Ok(result
        .outputs
        .remove(0)
        .data_i8
        .into_iter()
        .map(|b| b as u8)
        .collect())
}

/// Run a prompt program on `rows` one-row inputs and return the outputs row by row.
pub fn launch_prompt(
    vm: &mut Npu40Vm,
    prog: &mut LoadedProgram,
    shape: &Shape,
    rows: usize,
    input: &[u8],
) -> Result<Vec<u8>> {
    let super_lim = batched_super_chunk_lim(
        rows as u32,
        shape.knobs.in_tile_bytes(),
        shape.knobs.max_k_tiles_per_super_chunk,
    ) as usize;
    let tile = shape.knobs.in_tile_bytes() as usize;
    let k_tiles = shape.k.div_ceil(64) * if shape.bits == 6 { 2 } else { 1 };
    let packed = match shape.layout {
        BatchedActLayout::PlanarTileMajor => pack_batched_activations_planar_tile_major(
            input,
            rows,
            k_tiles,
            shape.knobs.in_is_16(),
            super_lim,
        ),
        BatchedActLayout::ParityChunkRow => {
            pack_batched_activations_parity_chunk_row(input, rows, k_tiles, tile, super_lim)
        }
        // The TileMajor DMA path gathers tile-major SRAM from row-major DDR.
        BatchedActLayout::RowMajor | BatchedActLayout::TileMajor => input.to_vec(),
    };
    let raw = launch(vm, prog, &packed)?;
    let n_tiles = shape.n.div_ceil(64);
    ensure!(
        raw.len() == rows * n_tiles * shape.knobs.out_tile_bytes() as usize,
        "wrong prompt output length"
    );
    Ok(unpack_batched_output_planar_per_oc_tile(
        &raw,
        rows,
        n_tiles,
        shape.knobs.out_is_16(),
    ))
}

/// Run the program for `rows` rows from a cold and a warm start and demand the same output bytes
/// as from the one-row program. Returns the number of compared bytes.
pub fn compare_rows(n40: &N40File, shape: &Shape, rows: usize) -> Result<usize> {
    ensure!(rows > 0, "cannot compare zero rows");
    let sim = |e: n40c_sim::SimError| err(e.to_string());
    let inputs: Vec<Vec<u8>> = (0..rows).map(|row| input_row(shape, row)).collect();
    let mut vm = Npu40Vm::new(VmConfig::default()).map_err(sim)?;
    let mut decode = vm.load_n40_variant(n40, 1).map_err(sim)?;
    // The padded output, as the prompt program writes it.
    decode.batched_planar_out = true;
    let expected = inputs
        .iter()
        .map(|input| launch(&mut vm, &mut decode, input))
        .collect::<Result<Vec<_>>>()?;
    let mut vm = Npu40Vm::new(VmConfig::default()).map_err(sim)?;
    let mut prompt = vm.load_n40_variant(n40, rows).map_err(sim)?;
    let mut compared = 0;
    // The warm start gets the rows in reverse, so that data left from the cold one shows.
    for (start, order) in [
        ("cold", (0..rows).collect::<Vec<_>>()),
        ("warm", (0..rows).rev().collect()),
    ] {
        let input: Vec<u8> = order.iter().flat_map(|&r| inputs[r].clone()).collect();
        let output = launch_prompt(&mut vm, &mut prompt, shape, rows, &input)?;
        ensure!(
            !output.is_empty() && output.len().is_multiple_of(rows),
            "invalid prompt output length at {rows} rows"
        );
        for (at, (got, &row)) in output
            .chunks_exact(output.len() / rows)
            .zip(&order)
            .enumerate()
        {
            ensure!(
                got == expected[row],
                "the program for {rows} rows differs from the one-row program in row {at} of the \
                 {start} start"
            );
            compared += got.len();
        }
    }
    Ok(compared)
}

/// Compare two prompt schedules directly. The one-row program can have different MAC
/// pass boundaries, so it cannot stand in for the old prompt in this check.
pub(super) fn compare_prompt_edit(
    n40: &mut N40File,
    edit: &mut PromptEdit,
    shape: &Shape,
    rows: usize,
    installed: bool,
) -> Result<usize> {
    let mut inputs: Vec<_> = (0..rows).map(|row| input_row(shape, row)).collect();
    let sim = |e: n40c_sim::SimError| err(e.to_string());
    let cold_input = inputs.concat();
    inputs.reverse();
    let warm_input = inputs.concat();
    let run = |n40: &N40File| -> Result<_> {
        let mut vm = Npu40Vm::new(VmConfig::default()).map_err(sim)?;
        let mut prog = vm.load_n40_variant(n40, rows).map_err(sim)?;
        let cold = launch_prompt(&mut vm, &mut prog, shape, rows, &cold_input)?;
        let warm = launch_prompt(&mut vm, &mut prog, shape, rows, &warm_input)?;
        Ok([cold, warm])
    };
    if installed {
        edit.swap(n40);
    }
    let old = run(n40);
    edit.swap(n40);
    let outputs = old.and_then(|old| Ok((old, run(n40)?)));
    if !installed {
        edit.swap(n40);
    }
    let (old, new) = outputs?;
    let mut compared = 0;
    for ((a, b), start) in old.into_iter().zip(new).zip(["cold", "warm"]) {
        ensure!(
            a.len() == b.len(),
            "different prompt output lengths at {rows} rows, {start} start"
        );
        if let Some(offset) = a.iter().zip(&b).position(|(x, y)| x != y) {
            return Err(err(format!(
                "old and rebuilt prompts differ at {rows} rows, {start} start, byte {offset}"
            )));
        }
        compared += a.len();
    }
    Ok(compared)
}
