// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Channel-last DMA boundaries and liveness-based activation storage.

use super::*;

pub(super) fn shared(cores: &[CoreConfig], addr: u64) -> Vec<TargetLoc> {
    // The runtime filters @BIN by mode, then uploads once per matching location.
    // DDR is shared, so avoid uploading the same weights for every local core.
    let mut seen = [false; 16];
    cores
        .iter()
        .copied()
        .filter(|c| !std::mem::replace(&mut seen[(c.mode_mask & 15) as usize], true))
        .map(|c| loc_for(c, addr))
        .collect()
}

pub(super) fn boundary(
    v: &n40c_ir::ValueInfo,
    input: bool,
    scale: f32,
    cores: &[CoreConfig],
    arena: &mut DdrArena,
) -> Result<TensorDesc> {
    let (hwc, mut padded) = shape_to_hwc(&v.ty.shape);
    let [h, w, c] = hwc;
    let error = || TargetError::Lowering {
        node: v.name.clone(),
        message: "invalid DMA tensor geometry".into(),
    };
    if h as usize * w as usize * c as usize != v.ty.numel() {
        return Err(error());
    }
    // For spatial outputs, @OPT gathers the logical channels from padded pixels.
    // @IPT instead scatters real rows into width-padded device storage.
    if !input && v.ty.shape.len() == 4 {
        padded = [h, w, align_up(c as usize, 64) as u32];
    }
    let bytes = padded[0]
        .checked_mul(padded[1])
        .and_then(|n| n.checked_mul(padded[2]))
        .filter(|&size| size > 0)
        .ok_or_else(error)?;
    let addr = arena.alloc(
        align_up(bytes as usize, 4096),
        4096,
        if input { 1 } else { 2 },
    )?;
    let mut map = if padded == hwc {
        ScatterGatherMap::build_nhwc_row_map(1, h * w, h * w, c)
    } else if padded[2] != c {
        ScatterGatherMap::build_nhwc_row_map(h * w, c, padded[2], 1)
    } else {
        ScatterGatherMap::build_nhwc_row_map(h, w, padded[1], c)
    };
    if !input {
        std::mem::swap(&mut map.src_offsets, &mut map.dst_offsets);
        map.recompute_checksum();
    }
    let mut desc = TensorDesc {
        name: if input {
            format!("{}_channel_last", v.name)
        } else {
            v.name.clone()
        },
        locs: shared(cores, addr),
        u0: 0,
        u1: 0,
        tensor_flags: 2,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: hwc,
        logical_shape: hwc,
        padded_shape: padded,
        dynamic_axes: [-1; 3],
        quant_mode: 0,
        scales: vec![scale],
        scales_checksum: 0,
        zero_points: Vec::new(),
        zp_checksum: 0,
        copy_map: Some(map),
    };
    desc.recompute_checksums();
    Ok(desc)
}

/// Reserve a distinct destination until every reader of a value has run.
/// Reuse the smallest free slot large enough for the next intermediate.
pub(super) fn allocate(
    graph: &Graph,
    inputs: &[TensorDesc],
    outputs: &[TensorDesc],
    arena: &mut DdrArena,
) -> Result<Vec<u64>> {
    let mut address = vec![0; graph.values.len()];
    let mut last = vec![0; address.len()];
    for (id, t) in graph.inputs.iter().zip(inputs) {
        address[id.0] = t.locs[0].npu_addr;
    }
    for (id, t) in graph.outputs.iter().zip(outputs) {
        if address[id.0] == 0 {
            address[id.0] = t.locs[0].npu_addr;
        }
    }
    for (idx, node) in graph.nodes.iter().enumerate() {
        for id in &node.inputs {
            last[id.0] = idx;
        }
    }
    let mut slots: Vec<(usize, usize, u64)> = Vec::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        let id = node.output.0;
        if address[id] != 0 {
            continue;
        }
        let bytes = align_up(graph.values[id].ty.numel(), 4096);
        let slot = slots
            .iter_mut()
            .filter(|(until, cap, _)| *until < idx && *cap >= bytes)
            .min_by_key(|(_, cap, _)| *cap);
        if let Some((until, _, base)) = slot {
            *until = last[id];
            address[id] = *base;
        } else {
            let base = arena.alloc(bytes, 4096, 0)?;
            slots.push((last[id], bytes, base));
            address[id] = base;
        }
    }
    Ok(address)
}
