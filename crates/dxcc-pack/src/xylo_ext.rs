// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Read, attach, strip, and validate the optional `xylo_ext` section inside `.dxnn` v9 files.

use crate::schema::{DagOp, ExecChainSpec, HybridDag, IoHints, QuantExt, XYLO_EXT_VERSION, XyloExt};
use crate::{Error, Result};
use dxcc_container::{Dxnn, Kind};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Section path inside `header.data` for the optional `xylo_ext` JSON section.
pub const XYLO_EXT_SECTION: &[&str] = &["xylo_ext"];

fn is_section_descriptor(v: &serde_json::Value) -> bool {
    v.as_object().is_some_and(|m| m.len() == 3 && m.contains_key("type") && m.contains_key("offset") && m.contains_key("size"))
}

/// Read the optional `xylo_ext` extension from a parsed [`Dxnn`] container.
///
/// Reads the canonical `"str"` payload section at `header.data.xylo_ext` when present,
/// or falls back to an inline JSON object directly under `header.data.xylo_ext`.
pub fn read_xylo_ext(dxnn: &Dxnn) -> Result<Option<XyloExt>> {
    if let Some(bytes) = dxnn.section(XYLO_EXT_SECTION) {
        if bytes.is_empty() {
            return Ok(None);
        }
        let ext: XyloExt = serde_json::from_slice(bytes)?;
        validate_xylo_ext(&ext)?;
        return Ok(Some(ext));
    }
    if let Some(v) = dxnn.header.get("data").and_then(|d| d.get("xylo_ext"))
        && !is_section_descriptor(v)
        && !v.is_null()
    {
        let ext: XyloExt = serde_json::from_value(v.clone())?;
        validate_xylo_ext(&ext)?;
        return Ok(Some(ext));
    }
    Ok(None)
}

/// Read `xylo_ext` directly from raw `.dxnn` v9 bytes.
pub fn read_xylo_ext_from_bytes(raw: &[u8]) -> Result<Option<XyloExt>> {
    let dxnn = Dxnn::from_bytes(raw)?;
    read_xylo_ext(&dxnn)
}

/// Attach or replace `xylo_ext` inside a [`Dxnn`] container as a standard `"str"` section.
///
/// Preserves every existing section unchanged. Calling `dxnn.to_bytes()` recomputes
/// `payload_offset`, `payload_size`, the header length, and the prelude IEEE CRC-32.
pub fn attach_xylo_ext(dxnn: &mut Dxnn, ext: &XyloExt) -> Result<()> {
    validate_xylo_ext(ext)?;
    // If an inline non-section value was previously stored under header.data.xylo_ext, clear it first.
    if let Some(data) = dxnn.header.as_object_mut().and_then(|h| h.get_mut("data")).and_then(|d| d.as_object_mut())
        && data.get("xylo_ext").is_some_and(|v| !is_section_descriptor(v))
    {
        data.remove("xylo_ext");
    }
    let bytes = serde_json::to_vec(ext)?;
    dxnn.set_section(XYLO_EXT_SECTION, Kind::Str, bytes);
    Ok(())
}

/// Attach `xylo_ext` to raw `.dxnn` v9 bytes and return the updated container bytes.
pub fn attach_xylo_ext_bytes(raw: &[u8], ext: &XyloExt) -> Result<Vec<u8>> {
    let mut dxnn = Dxnn::from_bytes(raw)?;
    attach_xylo_ext(&mut dxnn, ext)?;
    Ok(dxnn.to_bytes())
}

/// Remove `xylo_ext` from a [`Dxnn`] container. Returns `true` if one was removed.
///
/// Stripping an attached `xylo_ext` restores the original `.dxnn` container bytes byte-for-byte.
pub fn strip_xylo_ext(dxnn: &mut Dxnn) -> bool {
    let removed_sec = dxnn.remove_section(XYLO_EXT_SECTION);
    let removed_inline = dxnn
        .header
        .as_object_mut()
        .and_then(|h| h.get_mut("data"))
        .and_then(|d| d.as_object_mut())
        .and_then(|m| m.remove("xylo_ext"))
        .is_some();
    removed_sec || removed_inline
}

/// Validate semantic invariants of a [`XyloExt`] payload.
pub fn validate_xylo_ext(ext: &XyloExt) -> Result<()> {
    if ext.version == 0 || ext.version > XYLO_EXT_VERSION {
        return Err(Error::Invalid(format!("unsupported xylo_ext version {}", ext.version)));
    }
    if let Some(q) = &ext.quant {
        validate_quant(q)?;
    }
    if let Some(io) = &ext.io_hints {
        validate_io_hints(io)?;
    }
    if let Some(dag) = &ext.hybrid_dag {
        validate_hybrid_dag(dag)?;
    }
    if let Some(chain) = &ext.exec_chain {
        validate_exec_chain(chain)?;
    }
    Ok(())
}

fn validate_quant(q: &QuantExt) -> Result<()> {
    for b in &q.blocks {
        if b.name.is_empty() {
            return Err(Error::Invalid("quant block name must not be empty".into()));
        }
        if let Some([start, end]) = b.cmd_range
            && start > end
        {
            return Err(Error::Invalid(format!("quant block '{}' cmd_range start {start} > end {end}", b.name)));
        }
        if let Some(ab) = b.act_bits
            && (ab == 0 || ab > 32)
        {
            return Err(Error::Invalid(format!("quant block '{}' invalid act_bits {ab}", b.name)));
        }
        if let Some(gs) = b.group_size
            && gs == 0
        {
            return Err(Error::Invalid(format!("quant block '{}' group_size must be > 0", b.name)));
        }
        if !b.zero_points.is_empty() && !b.scales.is_empty() && b.zero_points.len() != b.scales.len() {
            return Err(Error::Invalid(format!("quant block '{}' scales/zero_points length mismatch", b.name)));
        }
    }
    for o in &q.outliers {
        if o.tensor.is_empty() {
            return Err(Error::Invalid("outlier tensor name must not be empty".into()));
        }
        if o.channel_indices.len() != o.scales.len() {
            return Err(Error::Invalid(format!(
                "outlier '{}': channel_indices ({}) != scales ({})",
                o.tensor,
                o.channel_indices.len(),
                o.scales.len()
            )));
        }
        if !o.zero_points.is_empty() && o.zero_points.len() != o.channel_indices.len() {
            return Err(Error::Invalid(format!("outlier '{}': zero_points length mismatch", o.tensor)));
        }
    }
    if let Some(im) = &q.imatrix {
        if im.sha256.len() != 64 || !im.sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err(Error::Invalid(format!("imatrix sha256 '{}' is not 64 lowercase hex digits", im.sha256)));
        }
        if im.format != "gguf" && im.format != "dat" {
            return Err(Error::Invalid(format!("imatrix format '{}' (gguf or dat)", im.format)));
        }
    }
    if let Some(pg) = &q.per_group {
        if pg.group_size == 0 {
            return Err(Error::Invalid("per_group.group_size must be > 0".into()));
        }
        if !pg.zero_points.is_empty() && !pg.scales.is_empty() && pg.zero_points.len() != pg.scales.len() {
            return Err(Error::Invalid("per_group scales/zero_points length mismatch".into()));
        }
    }
    Ok(())
}

fn validate_io_hints(io: &IoHints) -> Result<()> {
    if let Some(rgb) = &io.rgb_normalize {
        if !rgb.scale.is_finite() || rgb.scale <= 0.0 {
            return Err(Error::Invalid("rgb_normalize.scale must be finite and > 0".into()));
        }
        for i in 0..3 {
            if !rgb.mean[i].is_finite() || !rgb.std[i].is_finite() || rgb.std[i] <= 0.0 {
                return Err(Error::Invalid("rgb_normalize mean/std must be finite with std > 0".into()));
            }
        }
        if let Some(lb) = &rgb.letterbox
            && (lb.target_width == 0 || lb.target_height == 0 || lb.stride_align == 0)
        {
            return Err(Error::Invalid("letterbox dimensions and stride_align must be > 0".into()));
        }
    }
    if let Some(yolo) = &io.yolo {
        if yolo.num_classes == 0 || yolo.input_width == 0 || yolo.input_height == 0 {
            return Err(Error::Invalid("yolo num_classes and input dimensions must be > 0".into()));
        }
        if yolo.strides.is_empty() || yolo.strides.contains(&0) {
            return Err(Error::Invalid("yolo strides must be non-empty positive integers".into()));
        }
        if !(0.0..=1.0).contains(&yolo.conf_threshold) || !(0.0..=1.0).contains(&yolo.iou_threshold) {
            return Err(Error::Invalid("yolo thresholds must lie in [0, 1]".into()));
        }
    }
    if let Some(cls) = &io.classification
        && (cls.top_k == 0 || !cls.temperature.is_finite() || cls.temperature <= 0.0)
    {
        return Err(Error::Invalid("classification top_k and temperature must be > 0".into()));
    }
    if let Some(mel) = &io.audio_mel {
        if mel.sample_rate == 0 || mel.n_fft == 0 || mel.hop_length == 0 || mel.win_length == 0 || mel.n_mels == 0 {
            return Err(Error::Invalid("audio_mel dimensions must be > 0".into()));
        }
        if mel.f_min < 0.0 || mel.f_max <= mel.f_min {
            return Err(Error::Invalid("audio_mel requires 0 <= f_min < f_max".into()));
        }
    }
    Ok(())
}

/// Validate that a [`HybridDag`] has unique node IDs, satisfied tensor producers, and no cycles.
pub fn validate_hybrid_dag(dag: &HybridDag) -> Result<()> {
    let mut node_ids = BTreeSet::new();
    let mut producers: BTreeMap<&str, Option<usize>> = BTreeMap::new();
    for inp in &dag.inputs {
        if inp.name.is_empty() {
            return Err(Error::Invalid("hybrid_dag input name must not be empty".into()));
        }
        if producers.insert(inp.name.as_str(), None).is_some() {
            return Err(Error::Invalid(format!("duplicate hybrid_dag input '{}'", inp.name)));
        }
    }
    for (idx, node) in dag.nodes.iter().enumerate() {
        if node.id.is_empty() {
            return Err(Error::Invalid("hybrid_dag node id must not be empty".into()));
        }
        if !node_ids.insert(node.id.as_str()) {
            return Err(Error::Invalid(format!("duplicate hybrid_dag node id '{}'", node.id)));
        }
        if let DagOp::NpuGraph { graph_name } = &node.op
            && graph_name.is_empty()
        {
            return Err(Error::Invalid(format!("node '{}' has empty graph_name", node.id)));
        }
        for out in &node.outputs {
            if out.is_empty() {
                return Err(Error::Invalid(format!("node '{}' has empty output name", node.id)));
            }
            if producers.insert(out.as_str(), Some(idx)).is_some() {
                return Err(Error::Invalid(format!("tensor '{}' produced more than once", out)));
            }
        }
    }

    // Build dependency graph and verify acyclicity via Kahn's topological sort.
    let n = dag.nodes.len();
    let mut indegree = vec![0usize; n];
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, node) in dag.nodes.iter().enumerate() {
        for inp in &node.inputs {
            match producers.get(inp.as_str()) {
                Some(Some(src_idx)) => {
                    if *src_idx == idx {
                        return Err(Error::Invalid(format!("hybrid_dag self-cycle on node '{}'", node.id)));
                    }
                    edges[*src_idx].push(idx);
                    indegree[idx] += 1;
                }
                Some(None) => {}
                None => {
                    return Err(Error::Invalid(format!("node '{}' references unknown input tensor '{}'", node.id, inp)));
                }
            }
        }
    }
    for out in &dag.outputs {
        if !producers.contains_key(out.name.as_str()) {
            return Err(Error::Invalid(format!("hybrid_dag output '{}' has no producer", out.name)));
        }
    }
    let mut queue: VecDeque<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
        visited += 1;
        for &v in &edges[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if visited != n {
        return Err(Error::Invalid("hybrid_dag contains a cycle".into()));
    }
    Ok(())
}

/// Validate [`ExecChainSpec`] step IDs, ABI limits, and LPDDR5 buffer alias bindings.
pub fn validate_exec_chain(chain: &ExecChainSpec) -> Result<()> {
    if chain.abi_version < 3 {
        return Err(Error::Invalid(format!("exec_chain abi_version {} must be >= 3", chain.abi_version)));
    }
    if chain.max_chain == 0 {
        return Err(Error::Invalid("exec_chain max_chain must be > 0".into()));
    }
    if chain.steps.is_empty() {
        return Err(Error::Invalid("exec_chain steps must not be empty".into()));
    }
    let mut step_ids = BTreeSet::new();
    for s in &chain.steps {
        if s.graph_name.is_empty() {
            return Err(Error::Invalid(format!("exec_chain step {} has empty graph_name", s.step_id)));
        }
        if !step_ids.insert(s.step_id) {
            return Err(Error::Invalid(format!("duplicate exec_chain step_id {}", s.step_id)));
        }
    }
    for a in &chain.aliases {
        if !step_ids.contains(&a.src_step) || !step_ids.contains(&a.dst_step) {
            return Err(Error::Invalid(format!("exec_chain alias {} -> {} references unknown step", a.src_step, a.dst_step)));
        }
        if a.src_step == a.dst_step {
            return Err(Error::Invalid(format!("exec_chain alias step {} cannot alias itself", a.src_step)));
        }
        if a.byte_len == 0 {
            return Err(Error::Invalid("exec_chain alias byte_len must be > 0".into()));
        }
    }
    if let Some(p) = &chain.async_pipeline
        && (p.stages == 0 || p.num_cores == 0)
    {
        return Err(Error::Invalid("exec_chain async_pipeline stages and num_cores must be > 0".into()));
    }
    Ok(())
}
