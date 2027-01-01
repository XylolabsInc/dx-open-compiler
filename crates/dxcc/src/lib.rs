// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Library side of the `dxcc` command line: reading back compiled linear layers and simulating
//! them on the host with the device's INT8 arithmetic, and storing a file's weights packed.

pub mod cnn;
pub mod npy;
pub mod refcheck;
pub mod sequence;

use anyhow::{Context, Result, bail, ensure};
use dxcc_container::{Dxnn, Kind, pyjson};
use dxcc_quant::numerics::{InputQuant, linear_int8};
use dxcc_target::m1a_pack::{self, Report, Width, Widths};
use dxcc_target::{LinearSpec, Target};
use serde_json::Value;

/// One linear NPU graph read back from a DXNN file.
/// Lower-case hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|x| format!("{x:02x}")).collect()
}

pub struct DecodedLinear {
    pub spec: LinearSpec,
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub inv: f32,
    pub off: f32,
    pub input_name: String,
    pub output_name: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
}

/// The dimensions of a tensor entry of rmap_info; every one must be a size.
fn shape(v: &serde_json::Value) -> Result<Vec<usize>> {
    v["shape"]
        .as_array()
        .context("expected a tensor shape")?
        .iter()
        .map(|dim| dim.as_u64().and_then(|n| usize::try_from(n).ok()).context("invalid tensor dimension"))
        .collect()
}

pub fn decode_linear(target: &dyn Target, d: &Dxnn) -> Result<DecodedLinear> {
    decode_linear_impl(target, d, false, false).map(|(linear, _)| linear)
}

/// Extract one shared matrix from a serial or row-batched linear graph.
/// The row count describes the input and output tensors, not the matrix.
pub fn decode_linear_rows(target: &dyn Target, d: &Dxnn) -> Result<(DecodedLinear, usize)> {
    decode_linear_impl(target, d, true, false)
}

/// Import a row-batched M1A linear whose weights use the standard INT8 layout
/// and whose commands may use the published two-PE output tiling.
pub fn decode_published_linear_rows(d: &Dxnn) -> Result<(DecodedLinear, usize)> {
    decode_linear_impl(&dxcc_target::m1a::M1a, d, true, true)
}

fn published_row_schedule(commands: &[dxcc_command::Command], weight_len: usize, spec: LinearSpec, rows: usize) -> bool {
    use dxcc_target::m1a::{CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT};
    let [convert, spill, linear @ .., store] = commands else { return false };
    let (k, n) = (spec.k, spec.n);
    if linear.is_empty()
        || !n.is_multiple_of(64)
        || !k.is_multiple_of(64)
        || convert.get(0) != CLS_INPUT_CONVERT
        || convert.get(13) != 0x600088
        || convert.get(96) as usize != rows
        || convert.high(97) as usize != k
        || spill.get(0) != CLS_STORE_INPUT
        || store.get(0) != CLS_STORE
    {
        return false;
    }
    let layer = linear[0].high(2);
    // An odd number of 64-channel stripes leaves PE1 idle on the last
    // compute. It can still store its output from the previous command.
    let last_compute = &linear[linear.len() - 1];
    let single_pe_tail = n / 64 + 1 == 2 * linear.len()
        && last_compute.low(179) == 0
        && [181, 182, 184, 210, 215, 216, 217, 218].into_iter().all(|word| last_compute.get(word) == 0);
    let whole_rows = linear.iter().enumerate().all(|(index, c)| {
        let active_pes = if single_pe_tail && index + 1 == linear.len() { 1 } else { 2 };
        c.get(0) == CLS_LINEAR
            && c.high(2) == layer
            && c.get(13) == 0x10280
            && [0, 85]
                .into_iter()
                .take(active_pes)
                .all(|pe| c.get(96 + pe) as usize == rows && c.high(97 + pe) as usize == k && c.high(99 + pe) as usize == k)
    });
    // The two PEs may fetch interleaved output tiles. Require the fetches to
    // partition the standard matrix payload after the scale and bias vectors.
    let mut tiles = m1a_pack::tiles(commands);
    if tiles.iter().any(|t| !t.ok || t.bits != Some(8))
        || if whole_rows {
            tiles.len() != 2 * linear.len() - usize::from(single_pe_tail)
        } else {
            !matches!(tiles.as_slice(), [pe0, pe1]
                if pe0.cmd == 2 && pe1.cmd == 2
                    && pe0.n == n / 2 && pe1.n == n / 2
                    && pe0.k == k && pe1.k == k
                    && pe0.src == 8 * n && pe1.src == 8 * n + pe0.len)
                || !published_chunked_rows(spill, &commands[2..], spec, rows)
        }
    {
        return false;
    }
    tiles.sort_unstable_by_key(|t| t.src);
    tiles.iter().try_fold(8 * n, |end, t| (t.src == end).then(|| end + t.len)) == Some(weight_len)
}

fn published_chunked_rows(spill: &dxcc_command::Command, commands: &[dxcc_command::Command], spec: LinearSpec, rows: usize) -> bool {
    use dxcc_target::m1a::{CLS_LINEAR, CLS_STORE};
    let (k, n) = (spec.k, spec.n);
    let input_groups = k / 64;
    let input_base = rows * (n / 16);
    let input_size = rows * input_groups;
    if [spill.get(139) as usize, spill.get(140) as usize, spill.get(141) as usize, spill.get(142) as usize]
        != [0x4001_0000 | input_size, input_size, input_base, input_size]
    {
        return false;
    }

    let layer = commands[0].high(2);
    let output_pitch = n / 16;
    let pe_output = output_pitch / 2;
    let mut covered = 0;
    let mut stream = commands.iter().peekable();
    let mut stores_previous = false;
    while let Some(compute) = stream.next() {
        let chunk = compute.get(96) as usize;
        if chunk == 0 || chunk >= rows || chunk > rows - covered {
            return false;
        }
        let last = covered + chunk == rows;
        let first = covered == 0;
        let control = (u32::from(first) * 0x40) | (u32::from(last) * 4) | 1;
        if compute.get(0) != CLS_LINEAR
            || compute.high(2) != layer
            || compute.get(1) != 0x2000_0800
            || compute.get(13) != 0x10280
            || [compute.get(134) as usize, compute.get(135) as usize, compute.get(136) as usize, compute.get(137) as usize]
                != [(0xc000 | input_groups) << 16 | chunk, rows, input_base + covered, chunk]
            || compute.get(219) != 0
            || (!stores_previous && (compute.get(139) != 0 || compute.get(224) != 0))
            || ![0, 85].into_iter().all(|pe| {
                compute.get(94 + pe) as usize == (n << 16) | (n / 2)
                    && compute.get(96 + pe) as usize == chunk
                    && compute.get(97 + pe) as usize == k << 16 | 1
                    && compute.high(99 + pe) as usize == k
                    && compute.get(125 + pe) == control
                    && (first || (130 + pe..134 + pe).all(|word| compute.get(word) == 0))
            })
            || (!first && (144..156).any(|word| compute.get(word) != 0))
        {
            return false;
        }

        // A separate store follows the compute on single-buffered streams.
        // The double-buffered form attaches that store to the next compute.
        let Some(next) = stream.peek() else { return false };
        let store = if next.get(0) == CLS_STORE {
            stores_previous = false;
            stream.next().unwrap()
        } else if !last && next.get(0) == CLS_LINEAR {
            stores_previous = true;
            next
        } else {
            return false;
        };
        if store.high(2) != layer
            || (store.get(0) == CLS_STORE && (store.get(125) != u32::from(last) * 2 || store.get(210) != u32::from(last) * 2))
            || ![0, 85].into_iter().enumerate().all(|(index, pe)| {
                [store.get(139 + pe) as usize, store.get(140 + pe) as usize, store.get(141 + pe) as usize, store.get(142 + pe) as usize]
                    == [(0x4000 | chunk) << 16 | pe_output, output_pitch, covered * output_pitch + index * pe_output, pe_output]
            })
        {
            return false;
        }
        covered += chunk;
    }
    covered == rows
}

fn decode_linear_impl(target: &dyn Target, d: &Dxnn, allow_rows: bool, allow_published_schedule: bool) -> Result<(DecodedLinear, usize)> {
    let npu = target.npu_name();
    let graphs = d.header["data"]["compiled_data"][npu].as_object().context("no compiled data for this target")?;
    if graphs.len() != 1 {
        bail!("expected one NPU graph, found {}", graphs.len());
    }
    let g = graphs.keys().next().unwrap().clone();
    let info = d.section_json(&["compiled_data", npu, &g, "rmap_info"]).context("rmap_info")?;
    let (inp, out) = (&info["inputs"][0], &info["outputs"][0]);
    let (ishape, oshape) = (shape(inp)?, shape(out)?);
    let (k, n, rows) = if allow_rows {
        for kind in ["inputs", "outputs"] {
            ensure!(info[kind].as_array().is_some_and(|tensors| tensors.len() == 1), "expected one tensor in {kind}");
        }
        match (ishape.as_slice(), oshape.as_slice()) {
            ([1, k], [1, n]) => (*k, *n, 1),
            ([1, k, 1, rows], [1, n, 1, out_rows]) if rows == out_rows => (*k, *n, *rows),
            _ => bail!("expected matching serial or row-batched linear shapes, got {ishape:?} -> {oshape:?}"),
        }
    } else {
        let size = |shape: &[usize]| shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).context("tensor shape overflows");
        (size(&ishape)?, size(&oshape)?, 1)
    };
    ensure!(rows > 0 && k > 0 && n > 0, "empty linear shape");
    let spec = LinearSpec { k, n, flat_input: ishape.len() == 2 };
    let rmap = d.section(&["compiled_data", npu, &g, "rmap"]).context("rmap")?;
    let (inv, off) = target.input_constants(spec, rmap)?;
    let weight = d.section(&["compiled_data", npu, &g, "weight"]).context("weight")?;
    let mut stored_spec = spec;
    let weight = if rows > 1 {
        for (tensor, channels, region, transpose, align) in
            [(inp, k, "INPUT", "CHANNEL_FIRST_TO_LAST", 64), (out, n, "OUTPUT", "CHANNEL_LAST_TO_FIRST", if n == 64 { 16 } else { 64 })]
        {
            let size = channels
                .checked_next_multiple_of(align)
                .and_then(|pitch| pitch.checked_mul(rows))
                .and_then(|n| n.checked_mul(4))
                .context("tensor size overflow")?;
            ensure!(
                tensor["shape_encoded"] == serde_json::json!([1, 1, rows, channels])
                    && tensor["transpose"] == transpose
                    && tensor["layout"] == "ALIGNED"
                    && tensor["dtype"] == "FLOAT32"
                    && tensor["dtype_encoded"] == "FLOAT32"
                    && tensor["align_unit"] == align
                    && tensor["memory"]["name"] == region
                    && tensor["memory"]["offset"] == 0
                    && tensor["memory"]["size"] == size
                    && tensor["memory"]["type"] == "DRAM",
                "unsupported row-batched {region} layout"
            );
        }
        let mut commands = dxcc_command::decode(rmap)?;
        ensure!(commands.iter().all(dxcc_command::Command::checksum_ok), "invalid row-batched command checksum");
        let (weight, _) = m1a_pack::unpack(&mut commands, weight)?;
        stored_spec.k = k.checked_next_multiple_of(64).context("input alignment overflow")?;
        ensure!(
            [true, false].into_iter().any(|decode_tiles| {
                dxcc_target::m1a_graph::prefill_linear_geometry(stored_spec, rows, inv, off, decode_tiles)
                    .is_ok_and(|expected| commands == expected)
            }) || (allow_published_schedule && stored_spec.k == k && published_row_schedule(&commands, weight.len(), spec, rows)),
            "commands do not match one row-batched linear with K={k}, N={n}, rows={rows}"
        );
        weight
    } else {
        int8_weight(rmap, weight)?
    };
    let (mut q, scale, bias) = target.unpack_linear(stored_spec, &weight)?;
    if stored_spec.k != k {
        ensure!(q.chunks_exact(stored_spec.k).all(|row| row[k..].iter().all(|&x| x == 0)), "nonzero weights on input padding");
        for channel in 1..n {
            let start = channel * stored_spec.k;
            q.copy_within(start..start + k, channel * k);
        }
        q.truncate(n * k);
    }
    Ok((
        DecodedLinear {
            spec,
            q,
            scale,
            bias,
            inv,
            off,
            input_name: inp["name"].as_str().unwrap_or("").into(),
            output_name: out["name"].as_str().unwrap_or("").into(),
            input_shape: ishape,
            output_shape: oshape,
        },
        rows,
    ))
}

impl DecodedLinear {
    /// Host model of the device for one input vector.
    ///
    /// # Panics
    /// If `x` does not have the K values of the layer.
    pub fn simulate(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.spec.k, "simulate takes one input vector of K values");
        let iq = InputQuant::from_constants(self.inv, self.off);
        let qx: Vec<i8> = x.iter().map(|&v| iq.quantize(v)).collect();
        linear_int8(&qx, &self.q, self.spec.n, &self.scale, &self.bias)
    }
}

/// Rebuild a single-linear DXNN file from its own tensors and metadata. Byte equality with the
/// input shows that the container, metadata, command stream and weight packing are reproduced.
pub fn reemit(target: &dyn Target, src: &Dxnn) -> Result<Dxnn> {
    reemit_with(target, src, None)
}

/// As [`reemit`], with the identity strings of `profile` instead of the source file's.
pub fn reemit_with(target: &dyn Target, src: &Dxnn, profile: Option<dxcc_emit::Profile>) -> Result<Dxnn> {
    use dxcc_emit::{LinearLayer, Profile, emit_linear};
    let lin = decode_linear(target, src)?;
    let cfg = src.section_json(&["compile_config"]).context("compile_config")?;
    let vis = src.section(&["vis_npu_models", dxcc_emit::GRAPH]).context("visualization model")?;
    let model = dxcc_onnx::decode_model(vis)?;
    let node = model.graph.as_ref().and_then(|g| g.node.first()).context("visualization model has no node")?;
    let attrs = node_attrs(node);
    let profile = match profile {
        Some(p) => p,
        None => {
            let mut p = Profile::default();
            if let Some(v) = cfg["compile_version"].as_str() {
                p.compile_version = v.into();
            }
            p
        }
    };
    let layer = LinearLayer {
        spec: lin.spec,
        input_name: lin.input_name.clone(),
        output_name: lin.output_name.clone(),
        input_shape: lin.input_shape.clone(),
        output_shape: lin.output_shape.clone(),
        op_type: node.op_type.clone().unwrap_or_default(),
        node_name: node.name.clone().unwrap_or_default(),
        node_inputs: node.input.clone(),
        attrs,
        calib_num: cfg["calibration"]["num"].as_u64().unwrap_or(0) as usize,
        calib_method: cfg["calibration"]["method"].as_str().unwrap_or("minmax").into(),
    };
    let data = dxcc_target::LinearData { q: &lin.q, scale: &lin.scale, bias: &lin.bias, inv: lin.inv, off: lin.off };
    Ok(emit_linear(target, &layer, &data, &profile)?)
}

fn node_attrs(n: &dxcc_onnx::proto::NodeProto) -> std::collections::BTreeMap<String, dxcc_ir::Attr> {
    use dxcc_onnx::proto::attr_type;
    n.attribute
        .iter()
        .filter_map(|a| {
            let v = match a.r#type {
                Some(attr_type::INT) => dxcc_ir::Attr::Int(a.i.unwrap_or(0)),
                Some(attr_type::INTS) => dxcc_ir::Attr::Ints(a.ints.clone()),
                _ => return None,
            };
            Some((a.name.clone().unwrap_or_default(), v))
        })
        .collect()
}

/// The INT8 form of a weight section whose command stream may hold packed weights.
pub fn int8_weight(rmap: &[u8], weight: &[u8]) -> Result<Vec<u8>> {
    let mut cmds = dxcc_command::decode(rmap)?;
    Ok(m1a_pack::unpack(&mut cmds, weight)?.0)
}

fn width_of(v: &Value) -> Result<Width> {
    match v {
        Value::String(s) if s == "auto" => Ok(Width::Auto),
        Value::Number(n) => match n.as_u64() {
            Some(b @ (2 | 4 | 5 | 6 | 7 | 8)) => Ok(Width::Bits(b as u8)),
            _ => bail!("weight width {n} (2, 4, 5, 6, 7, 8 or \"auto\")"),
        },
        _ => bail!("weight width {v} (2, 4, 5, 6, 7, 8 or \"auto\")"),
    }
}

/// Widths from JSON: `{"default": W, "layers": {"<layer>": W}, "commands": {"<index>": W}}`, each
/// key optional, W a width (2, 4, 5, 6, 7, 8) or "auto". Without "default" other commands stay INT8.
pub fn widths_from_json(v: &Value) -> Result<Widths> {
    let obj = v.as_object().context("weight widths: expected a JSON object")?;
    let mut w = Widths::default();
    for (key, val) in obj {
        match key.as_str() {
            "default" => w.default = Some(width_of(val)?),
            "layers" | "commands" => {
                let map = val.as_object().with_context(|| format!("weight widths: {key} must be an object"))?;
                for (k, b) in map {
                    let i: usize = k.parse().with_context(|| format!("weight widths: {key} key {k}"))?;
                    if key == "layers" {
                        w.layers.insert(u32::try_from(i)?, width_of(b)?);
                    } else {
                        w.commands.insert(i, width_of(b)?);
                    }
                }
            }
            _ => bail!("weight widths: unknown key {key} (default, layers, commands)"),
        }
    }
    Ok(w)
}

/// `--bits`: "auto", one width for every command, or the path of a JSON file for
/// [`widths_from_json`].
pub fn parse_widths(spec: &str) -> Result<Widths> {
    if spec == "auto" {
        return Ok(Widths::all(Width::Auto));
    }
    if let Ok(b) = spec.parse::<u64>() {
        return Ok(Widths::all(width_of(&Value::from(b))?));
    }
    let text = std::fs::read(spec).with_context(|| format!("reading weight widths {spec}"))?;
    widths_from_json(&serde_json::from_slice(&text).with_context(|| format!("parsing {spec}"))?)
}

/// Paths of the `rmap` sections of a file's NPU graphs.
fn graphs(d: &Dxnn) -> Vec<Vec<String>> {
    d.paths().filter(|p| p.last().map(String::as_str) == Some("rmap")).cloned().collect()
}

fn sibling<'a>(rmap: &'a [String], name: &'a str) -> Vec<&'a str> {
    let mut p: Vec<&str> = rmap.iter().map(String::as_str).collect();
    *p.last_mut().unwrap() = name;
    p
}

/// Replaces a graph's weight section and command stream, and the WEIGHT size and total size in
/// its rmap_info (written back in the text layout it was read in).
fn replace_weight(d: &mut Dxnn, rmap_path: &[String], rmap: Vec<u8>, weight: Vec<u8>) -> Result<()> {
    let (wp, ip) = (sibling(rmap_path, "weight"), sibling(rmap_path, "rmap_info"));
    let old = d.section(&wp).context("weight section")?.len();
    let raw = d.section(&ip).context("rmap_info")?.to_vec();
    let mut info: Value = serde_json::from_slice(&raw)?;
    let style = [pyjson::Style::Indent2, pyjson::Style::Line, pyjson::Style::Compact]
        .into_iter()
        .find(|&s| pyjson::to_string(&info, s).as_bytes() == raw)
        .context("rmap_info is not in a text layout we write back")?;
    let mem = info["memory"].as_array_mut().context("rmap_info: memory")?;
    let entry = mem.iter_mut().find(|m| m["name"] == "WEIGHT").context("rmap_info: no WEIGHT region")?;
    if entry["size"].as_u64() != Some(old as u64) {
        bail!("rmap_info: WEIGHT size {} does not match the weight section ({old} B)", entry["size"]);
    }
    entry["size"] = Value::from(weight.len());
    let total = info["size"].as_u64().context("rmap_info: size")?;
    let total = total
        .checked_sub(old as u64)
        .and_then(|rest| rest.checked_add(weight.len() as u64))
        .context("rmap_info: size does not fit its weight section")?;
    info["size"] = Value::from(total);
    d.set_section(&ip, Kind::Str, pyjson::to_string(&info, style).into_bytes());
    d.set_section(&wp, Kind::Bytes, weight);
    d.set_section(&sibling(rmap_path, "rmap"), Kind::Bytes, rmap);
    Ok(())
}

/// Stores the weights of every NPU graph of `d` packed (see [`m1a_pack::pack`]): command
/// streams, weight sections and rmap_info sizes; the container header follows when it is written.
pub fn pack_file(d: &mut Dxnn, widths: &Widths, compact: bool) -> Result<Vec<(String, Report)>> {
    pack_file_with_prefetch(d, widths, compact, false)
}

/// Like [`pack_file`], with `compact_prefetch` enabling verbatim relocation of non-tile raw
/// prefetches (e.g., RMSNorm gamma loads in `mega` / `sconv` graphs) when compacting weights.
pub fn pack_file_with_prefetch(d: &mut Dxnn, widths: &Widths, compact: bool, compact_prefetch: bool) -> Result<Vec<(String, Report)>> {
    let mut out = Vec::new();
    for p in graphs(d) {
        let path: Vec<&str> = p.iter().map(String::as_str).collect();
        let mut cmds = dxcc_command::decode(d.section(&path).context("rmap")?)?;
        let weight = d.section(&sibling(&p, "weight")).context("weight section")?.to_vec();
        let (w, rep) = m1a_pack::pack_with_prefetch(&mut cmds, &weight, widths, compact, compact_prefetch).with_context(|| p.join("/"))?;
        replace_weight(d, &p, dxcc_command::encode(&mut cmds, true), w)?;
        out.push((p[..p.len() - 1].join("/"), rep));
    }
    if out.is_empty() {
        bail!("no command stream");
    }
    Ok(out)
}

/// The INT8 form of a packed file (the inverse of [`pack_file`]); the number of commands that
/// held packed weights.
pub fn unpack_file(d: &mut Dxnn) -> Result<usize> {
    let mut n = 0;
    for p in graphs(d) {
        let path: Vec<&str> = p.iter().map(String::as_str).collect();
        let mut cmds = dxcc_command::decode(d.section(&path).context("rmap")?)?;
        let weight = d.section(&sibling(&p, "weight")).context("weight section")?.to_vec();
        let (w, count) = m1a_pack::unpack(&mut cmds, &weight).with_context(|| p.join("/"))?;
        if count > 0 {
            replace_weight(d, &p, dxcc_command::encode(&mut cmds, true), w)?;
        }
        n += count;
    }
    Ok(n)
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb).max(f64::MIN_POSITIVE)
}

pub fn rel_rms(a: &[f32], reference: &[f32]) -> f64 {
    let e: f64 = a.iter().zip(reference).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    let r: f64 = reference.iter().map(|y| (*y as f64).powi(2)).sum();
    (e / r.max(f64::MIN_POSITIVE)).sqrt()
}

/// max |a - b| / max |b|
pub fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    let m = b.iter().fold(0.0f64, |m, y| m.max((*y as f64).abs()));
    a.iter().zip(b).fold(0.0f64, |acc, (x, y)| acc.max((*x as f64 - *y as f64).abs())) / m.max(f64::MIN_POSITIVE)
}

/// Small deterministic generator for test data (64-bit LCG, Box-Muller normals).
pub struct Lcg(u64);

impl Lcg {
    pub fn new(seed: u64) -> Lcg {
        Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dxcc_emit::{LayerMeta, Profile, assemble};
    use dxcc_target::m1a::{CLS_LINEAR, M1a};
    use dxcc_target::m1a_graph::{GraphBuilder, Projection, prefill_projection};
    use dxcc_target::{LinearData, NpuGraph};
    use serde_json::json;

    const INFO: &[&str] = &["compiled_data", "M1A_4K", "npu_0", "rmap_info"];
    const RMAP: &[&str] = &["compiled_data", "M1A_4K", "npu_0", "rmap"];

    fn container(graph: &NpuGraph, k: usize, n: usize, rows: usize, flat: bool) -> Dxnn {
        let shape = |c| if flat { vec![1, c] } else { vec![1, c, 1, rows] };
        let meta = LayerMeta {
            input_name: "x".into(),
            output_name: "y".into(),
            input_shape: shape(k),
            output_shape: shape(n),
            op_type: "Conv".into(),
            node_name: "linear".into(),
            node_inputs: vec!["x".into(), "weight".into(), "bias".into()],
            attrs: Default::default(),
            calib_num: 0,
            calib_method: "".into(),
        };
        assemble(&M1a, &meta, graph, &Profile::default())
    }

    fn prefill(k: usize, n: usize, rows: usize) -> NpuGraph {
        let p = Projection { q: &vec![1; k * n], s: &vec![0.5; n], b: Some(&vec![2.0; n]), inv: 16.0, off: 2.0 };
        prefill_projection(k, n, rows, p, None).unwrap()
    }

    #[test]
    fn extraction_keeps_the_shared_matrix_for_serial_and_batched_inputs() {
        for flat_input in [true, false] {
            let spec = LinearSpec { k: 64, n: 128, flat_input };
            let data = LinearData { q: &[1; 64 * 128], scale: &[0.5; 128], bias: &[2.0; 128], inv: 16.0, off: 2.0 };
            let serial = M1a.compile_linear(spec, &data).unwrap();
            let d = container(&serial, 64, 128, 1, flat_input);
            let old = decode_linear(&M1a, &d).unwrap();
            let (linear, rows) = decode_linear_rows(&M1a, &d).unwrap();
            assert_eq!(rows, 1);
            assert_eq!((linear.q, linear.scale, linear.bias), (old.q, old.scale, old.bias));
        }

        let graph = prefill(64, 128, 16);
        let assert_batch = |graph: &NpuGraph| {
            let (linear, rows) = decode_linear_rows(&M1a, &container(graph, 64, 128, 16, false)).unwrap();
            assert_eq!((linear.spec.k, linear.spec.n, rows), (64, 128, 16));
            assert_eq!((linear.q, linear.scale, linear.bias), (vec![1; 64 * 128], vec![0.5; 128], vec![2.0; 128]));
        };
        assert_batch(&graph);
        let reference_tiling = dxcc_target::m1a_graph::compile_projection(
            LinearSpec { k: 64, n: 128, flat_input: false },
            Some(16),
            &LinearData { q: &[1; 64 * 128], scale: &[0.5; 128], bias: &[2.0; 128], inv: 16.0, off: 2.0 },
            1,
        )
        .unwrap();
        assert_batch(&reference_tiling);
        let mut packed = graph;
        let mut commands = dxcc_command::decode(&packed.rmap).unwrap();
        let widths = Widths::all(Width::Bits(2));
        (packed.weight, _) = m1a_pack::pack(&mut commands, &packed.weight, &widths, true).unwrap();
        packed.rmap = dxcc_command::encode(&mut commands, true);
        assert_batch(&packed);
    }

    #[test]
    fn prefill_preserves_unaligned_logical_inputs() {
        for (k, n) in [(32, 768), (720, 64)] {
            let rows = 64;
            let q: Vec<i8> = (0..k * n).map(|i| (i % 13) as i8 - 6).collect();
            let scale = vec![0.5; n];
            let bias = vec![2.0; n];
            let proj = Projection { q: &q, s: &scale, b: Some(&bias), inv: 16.0, off: 2.0 };
            let graph = prefill_projection(k, n, rows, proj, None).unwrap();
            assert_eq!(graph.input.shape_encoded, [1, 1, rows, k]);
            assert_eq!(graph.input.size, 4 * rows * k.next_multiple_of(64));
            let file = container(&graph, k, n, rows, false);
            let (linear, count) = decode_linear_rows(&M1a, &file).unwrap();
            assert_eq!(count, rows);
            assert_eq!(
                (linear.q.as_slice(), linear.scale.as_slice(), linear.bias.as_slice()),
                (q.as_slice(), scale.as_slice(), bias.as_slice())
            );
            let sim = dxcc_sim::Graph::from_dxnn(&file).unwrap();
            let out = sim.run(&vec![0.25; rows * k]).unwrap();
            for (codes, channel) in q.chunks_exact(k).zip(out.chunks_exact(rows)) {
                let sum: i32 = codes.iter().map(|&code| i32::from(code)).sum();
                assert!(channel.iter().all(|&value| value == (sum * 3 + 2) as f32));
            }
        }
    }

    #[test]
    fn published_row_schedule_checks_full_weight_tiles() {
        use dxcc_command::Command;
        use dxcc_target::m1a::{CLS_INPUT_CONVERT, CLS_STORE, CLS_STORE_INPUT};

        let (k, n, rows) = (1024, 256, 16);
        let spec = LinearSpec { k, n, flat_input: false };
        let mut commands: [Command; 5] = std::array::from_fn(|_| Command::default());
        commands[0].set(0, CLS_INPUT_CONVERT);
        commands[0].set(13, 0x600088);
        commands[0].set(96, rows as u32);
        commands[0].set_halves(97, k as u32, rows as u32);
        commands[1].set(0, CLS_STORE_INPUT);
        commands[4].set(0, CLS_STORE);
        let tile_units = k as u32;
        for (i, command) in commands[2..4].iter_mut().enumerate() {
            command.set(0, CLS_LINEAR);
            command.set(13, 0x10280);
            for pe in [0, 85] {
                command.set(96 + pe, rows as u32);
                command.set_halves(97 + pe, k as u32, 1);
                command.set_halves(99 + pe, k as u32, 0x840);
                command.set(94 + pe, 64);
                command.set(125 + pe, 0x41);
                command.set(130 + pe, 0x4001);
                command.set_halves(131 + pe, tile_units, tile_units);
                let tile = i as u32 + if pe == 0 { 0 } else { 2 };
                command.set(132 + pe, 8 * n as u32 / 64 + tile * tile_units);
            }
        }
        let weight_len = n * (k + 8);
        assert!(published_row_schedule(&commands, weight_len, spec, rows));
        assert!(!published_row_schedule(&commands, weight_len, spec, rows + 1));
        let mut bad = commands.clone();
        bad[2].set(217, commands[3].get(217));
        assert!(!published_row_schedule(&bad, weight_len, spec, rows));
        let mut bad = commands.clone();
        bad[3].set_halves(99, (k / 2) as u32, 0x840);
        assert!(!published_row_schedule(&bad, weight_len, spec, rows));

        let spec = LinearSpec { n: 192, ..spec };
        let weight_len = spec.n * (k + 8);
        let weight_base = (8 * spec.n / 64) as u32;
        commands[2].set(132, weight_base);
        commands[3].set(132, weight_base + tile_units);
        commands[2].set(217, weight_base + 2 * tile_units);
        for word in [179, 181, 182, 184, 210, 215, 216, 217, 218] {
            commands[3].set(word, 0);
        }
        commands[3].set(224, 0x4010_0004);
        assert!(published_row_schedule(&commands, weight_len, spec, rows));
        commands[3].set(181, rows as u32);
        assert!(!published_row_schedule(&commands, weight_len, spec, rows));
    }

    #[test]
    fn published_row_chunks_share_weights_and_cover_each_output_row_once() {
        use dxcc_command::Command;
        use dxcc_target::m1a::{CLS_INPUT_CONVERT, CLS_STORE, CLS_STORE_INPUT};

        let (k, n, rows) = (768, 2304, 112);
        let spec = LinearSpec { k, n, flat_input: false };
        let weight_len = n * (k + 8);
        let (pitch, groups) = ((n / 16) as u32, (k / 64) as u32);
        let mut convert = Command::default();
        convert.set(0, CLS_INPUT_CONVERT);
        convert.set(13, 0x600088);
        convert.set(96, rows as u32);
        convert.set_halves(97, k as u32, rows as u32);
        let mut spill = Command::default();
        spill.set(0, CLS_STORE_INPUT);
        let blocks = rows as u32 * groups;
        spill.set(139, 0x4001_0000 | blocks);
        spill.set(140, blocks);
        spill.set(141, rows as u32 * pitch);
        spill.set(142, blocks);

        for double_buffered in [false, true] {
            let mut commands = vec![convert.clone(), spill.clone()];
            for (i, (row, chunk)) in [(0, 38), (38, 38), (76, 36)].into_iter().enumerate() {
                let first = i == 0;
                let last = i == 2;
                let mut compute = Command::default();
                compute.set(0, CLS_LINEAR);
                compute.set(1, 0x2000_0800);
                compute.set(13, 0x10280);
                compute.set(134, (0xc000 | groups) << 16 | chunk);
                compute.set(135, rows as u32);
                compute.set(136, rows as u32 * pitch + row);
                compute.set(137, chunk);
                for (index, pe) in [0, 85].into_iter().enumerate() {
                    compute.set_halves(94 + pe, n as u32, (n / 2) as u32);
                    compute.set(96 + pe, chunk);
                    compute.set_halves(97 + pe, k as u32, 1);
                    compute.set_halves(99 + pe, k as u32, 0x840);
                    compute.set(125 + pe, (u32::from(first) * 0x40) | (u32::from(last) * 4) | 1);
                    if first {
                        let tile_units = ((n / 2) * k / 64) as u32;
                        compute.set(130 + pe, 0x4001);
                        compute.set_halves(131 + pe, tile_units, tile_units);
                        compute.set(132 + pe, (8 * n / 64) as u32 + index as u32 * tile_units);
                    }
                }
                if double_buffered && !first {
                    let previous_store = commands.pop().unwrap();
                    for pe in [0, 85] {
                        for word in 139 + pe..144 + pe {
                            compute.set(word, previous_store.get(word));
                        }
                    }
                }
                commands.push(compute);
                let mut store = Command::default();
                store.set(0, CLS_STORE);
                for (index, pe) in [0, 85].into_iter().enumerate() {
                    store.set(125 + pe, u32::from(last) * 2);
                    store.set(139 + pe, ((0x4000 | chunk) << 16) | (pitch / 2));
                    store.set(140 + pe, pitch);
                    store.set(141 + pe, row * pitch + index as u32 * pitch / 2);
                    store.set(142 + pe, pitch / 2);
                }
                commands.push(store);
            }
            assert!(published_row_schedule(&commands, weight_len, spec, rows));
            let mut wrong_input = commands.clone();
            let second_compute = if double_buffered { 3 } else { 4 };
            wrong_input[second_compute].set(136, rows as u32 * pitch);
            assert!(!published_row_schedule(&wrong_input, weight_len, spec, rows));
            let mut wrong_output = commands.clone();
            wrong_output.last_mut().unwrap().set(226, 0);
            assert!(!published_row_schedule(&wrong_output, weight_len, spec, rows));
            commands[second_compute].set(130, 0x4001);
            assert!(!published_row_schedule(&commands, weight_len, spec, rows));
        }
    }

    #[test]
    fn row_extraction_checks_geometry_even_when_the_weight_byte_count_matches() {
        let mut wrong = prefill(64, 576, 16);
        let intended = prefill(640, 64, 16);
        assert_eq!(wrong.weight.len(), intended.weight.len());
        wrong.input = intended.input;
        wrong.output = intended.output;
        let error = decode_linear_rows(&M1a, &container(&wrong, 640, 64, 16, false)).err().unwrap();
        assert!(error.to_string().contains("commands do not match"), "{error}");

        let mut g = GraphBuilder::new(16 * 128);
        let x = g.alloc_i8(16 * 128).unwrap();
        g.input_pixels(128, 16, 16.0, 2.0, x).unwrap();
        for start in [0, 16 * 64] {
            g.linear(x, 16, &[1; 64 * 128], &[0.5; 64], &[2.0; 64], g.output().slice(start, 16 * 64)).unwrap();
        }
        let mut parallel = g.finish().unwrap();
        let single = prefill(128, 128, 16);
        assert_eq!(single.weight.len(), parallel.weight.len());
        parallel.input = single.input;
        parallel.output = single.output;
        assert!(decode_linear_rows(&M1a, &container(&parallel, 128, 128, 16, false)).is_err());

        let d = container(&prefill(64, 128, 16), 64, 128, 16, false);
        for (field, value) in [
            ("transpose", json!(null)),
            ("layout", json!("FORMATTED")),
            ("shape_encoded", json!([1, 1, 64, 16])),
            ("shape", json!([1, 128, "invalid", 1, 16])),
        ] {
            let mut bad = d.clone();
            let mut info = d.section_json(INFO).unwrap();
            info["outputs"][0][field] = value;
            bad.set_section(INFO, Kind::Str, serde_json::to_vec(&info).unwrap());
            assert!(decode_linear_rows(&M1a, &bad).is_err(), "{field}");
        }
        for (word, mask) in [(2, 1 << 16), (99, 1 << 16), (99, 1 << 6), (94, 32)] {
            let mut bad = d.clone();
            let mut commands = dxcc_command::decode(d.section(RMAP).unwrap()).unwrap();
            let c = commands.iter_mut().find(|c| c.get(0) == CLS_LINEAR).unwrap();
            c.set(word, c.get(word) ^ mask);
            bad.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut commands, true));
            assert!(decode_linear_rows(&M1a, &bad).is_err(), "word {word}, mask {mask:#x}");
        }
    }

    #[test]
    fn bad_rmap_totals_are_errors() {
        let spec = LinearSpec { k: 64, n: 64, flat_input: false };
        let data = LinearData { q: &[1; 64 * 64], scale: &[0.5; 64], bias: &[2.0; 64], inv: 16.0, off: 2.0 };
        let graph = M1a.compile_linear(spec, &data).unwrap();
        let base = container(&graph, 64, 64, 1, false);

        // Underflow: rmap_info["size"] = 0 < old weight size while compact 4-bit shrinks weights.
        let mut underflow = base.clone();
        let mut info = underflow.section_json(INFO).unwrap();
        info["size"] = json!(0u64);
        underflow.set_section(INFO, Kind::Str, pyjson::to_string(&info, pyjson::Style::Indent2).into_bytes());
        assert!(pack_file(&mut underflow, &Widths::all(Width::Bits(4)), true).is_err());

        // Overflow: compact 4-bit file with rmap_info["size"] = u64::MAX unpacked back to larger INT8 weights.
        let mut overflow = base;
        pack_file(&mut overflow, &Widths::all(Width::Bits(4)), true).unwrap();
        let mut info = overflow.section_json(INFO).unwrap();
        info["size"] = json!(u64::MAX);
        overflow.set_section(INFO, Kind::Str, pyjson::to_string(&info, pyjson::Style::Indent2).into_bytes());
        assert!(unpack_file(&mut overflow).is_err());
    }

    #[test]
    fn bad_tensor_shapes_are_errors() {
        let spec = LinearSpec { k: 64, n: 64, flat_input: true };
        let data = LinearData { q: &[1; 64 * 64], scale: &[0.5; 64], bias: &[2.0; 64], inv: 16.0, off: 2.0 };
        let graph = M1a.compile_linear(spec, &data).unwrap();
        let base = container(&graph, 64, 64, 1, true);

        for bad_shape in [json!([64u64, 288_230_376_151_711_745u64]), json!([1u64, u64::MAX]), json!([1, "bad", 64])] {
            let mut bad = base.clone();
            let mut info = bad.section_json(INFO).unwrap();
            info["inputs"][0]["shape"] = bad_shape.clone();
            bad.set_section(INFO, Kind::Str, serde_json::to_vec(&info).unwrap());
            assert!(decode_linear(&M1a, &bad).is_err(), "decode_linear accepted {bad_shape}");
            assert!(decode_linear_rows(&M1a, &bad).is_err(), "decode_linear_rows accepted {bad_shape}");
        }
    }

    #[test]
    fn simulate_refuses_a_short_input() {
        let spec = LinearSpec { k: 64, n: 64, flat_input: true };
        let data = LinearData { q: &[1; 64 * 64], scale: &[0.5; 64], bias: &[0.0; 64], inv: 16.0, off: 0.0 };
        let graph = M1a.compile_linear(spec, &data).unwrap();
        let lin = decode_linear(&M1a, &container(&graph, 64, 64, 1, true)).unwrap();

        let short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lin.simulate(&[1.0; 32])));
        assert!(short.is_err(), "simulate must reject input shorter than spec.k (32 != 64) instead of misaligning weight rows");
    }
}
