// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Read prequantized decoder tensors and wrap the resulting flat M1A graph.

mod vla;
pub(crate) use vla::vla_step_a;

use super::LayerArgs;
use anyhow::{Context, Result, bail, ensure};
use dxcc::npy;
use dxcc_container::Dxnn;
use dxcc_emit::{KSplit, LayerMeta, LinearLayer, Profile, emit_linear};
use dxcc_target::m1a::M1a;
use dxcc_target::m1a_graph::{
    self, Activation, ChainAttnPost, ChainConvBlock, ChainNextProj, ConvMegaLayer, FfnStage, Gemma4MegaLayer, LfmChain, MegaLayer,
    MegaStage, Projection, Pwl, Pwl32, ShortConv2, ShortConvStage, TwoPlaneFfn,
};
use dxcc_target::{LinearData, LinearSpec, NpuGraph};
use serde_json::Value;
use std::path::Path;

pub fn write(name: &str, g: NpuGraph, output: &Path, profile: &str) -> Result<()> {
    write_named(name, g, "x", "y", output, profile)
}

pub fn write_named(name: &str, g: NpuGraph, input_name: &str, output_name: &str, output: &Path, profile: &str) -> Result<()> {
    let prof = Profile::by_name(profile).with_context(|| format!("unknown profile {profile}"))?;
    let logical = |t: &dxcc_target::TensorLayout| match (&t.transpose, t.shape_encoded.as_slice()) {
        (Some(_), [n, h, w, c]) => vec![*n, *c, *h, *w],
        _ => t.shape_encoded.clone(),
    };
    let meta = LayerMeta {
        input_name: input_name.into(),
        output_name: output_name.into(),
        input_shape: logical(&g.input),
        output_shape: logical(&g.output),
        op_type: if g.input.transpose.is_some() { "Conv" } else { "Gemm" }.into(),
        node_name: name.into(),
        node_inputs: vec![input_name.into()],
        attrs: Default::default(),
        calib_num: 0,
        calib_method: "minmax".into(),
    };
    let mut dx = dxcc_emit::assemble_owned(super::target("M1A")?.as_ref(), &meta, g, &prof);
    let issues = super::validate(&dx)?;
    ensure!(issues.is_empty(), "the graph fails validation:\n{}", issues.join("\n"));
    dx.write(output)?;
    Ok(())
}

pub fn write_decoder(name: &str, g: NpuGraph, output: &Path, profile: &str) -> Result<()> {
    let arena = g.memory.iter().find(|r| r.name == "OUTPUT").context("missing OUTPUT")?.size;
    let (input, output_len) = (g.input.size / 4, g.output.size / 4);
    let (commands, layers, bytes) = (g.commands, g.layers, g.weight.len());
    write(name, g, output, profile)?;
    println!(
        "{}: input={input} output={output_len} commands={commands} layers={layers} weight_bytes={bytes} arena_bytes={arena}",
        output.display()
    );
    Ok(())
}

fn vector(path: &Path, len: usize) -> Result<Vec<f32>> {
    let a = npy::read(path)?;
    ensure!(a.shape == [len] && a.data.iter().all(|x| x.is_finite()), "expected {} to be a finite vector [{len}]", path.display());
    Ok(a.data)
}

pub fn rmsnorm(d: usize, eps: f32, gamma: Option<&Path>, fast_rsqrt: bool) -> Result<NpuGraph> {
    let max = m1a_graph::MAX_SUM_WIDTH;
    ensure!((64..=max).contains(&d) && d.is_multiple_of(64), "--d must be a multiple of 64 in 64..={max}");
    let gamma = match gamma {
        Some(path) => vector(path, d)?,
        None => vec![1.; d],
    };
    Ok(m1a_graph::rmsnorm_with_options(&gamma, eps, fast_rsqrt)?)
}

pub fn moe_router(gate: &Path, bias: &Path, scale: f32, compact: bool, ids_only: bool) -> Result<NpuGraph> {
    use dxcc_target::m1a_route::{EXPERTS, HIDDEN};
    let g = npy::read(gate)?;
    ensure!(
        g.shape == [EXPERTS, HIDDEN] && g.data.iter().all(|v| v.is_finite()),
        "expected {} to be a finite [{EXPERTS}, {HIDDEN}] matrix",
        gate.display()
    );
    let b = vector(bias, EXPERTS)?;
    let build = if ids_only {
        ensure!(compact, "ID dispatch requires compact slots");
        dxcc_target::m1a_route::dispatch_router
    } else if compact {
        dxcc_target::m1a_route::compact_router
    } else {
        dxcc_target::m1a_route::router
    };
    Ok(build(&g.data, &b, scale)?)
}

pub fn moe_combine(compact: bool) -> Result<NpuGraph> {
    if compact {
        return Ok(dxcc_target::m1a_route::compact_combine()?);
    }
    Ok(dxcc_target::m1a_route::combine()?)
}

pub fn ling3_two_plane(d: usize) -> Result<NpuGraph> {
    Ok(dxcc_target::m1a_ling3::two_plane_encode(d)?)
}

pub fn ling3_add(d: usize) -> Result<NpuGraph> {
    Ok(dxcc_target::m1a_ling3::residual_add(d)?)
}

pub fn ling3_plus_balance(k: usize) -> Result<NpuGraph> {
    Ok(dxcc_target::m1a_ling3::plus_balance(k)?)
}

pub fn ling3_plus_descale(n: usize) -> Result<NpuGraph> {
    Ok(dxcc_target::m1a_ling3::plus_descale(n)?)
}

pub fn ling3_embed(d: usize) -> Result<NpuGraph> {
    Ok(dxcc_target::m1a_ling3::embed_lookup(d)?)
}

pub fn ling3_rmsnorm(d: usize, eps: f32) -> Result<NpuGraph> {
    Ok(dxcc_target::m1a_ling3::rmsnorm_dynamic(d, eps)?)
}

pub fn ling3_argmax(vocab: usize) -> Result<NpuGraph> {
    Ok(dxcc_target::m1a_ling3::argmax(vocab)?)
}

pub fn moe_out_router(dir: &Path, bits_override: Option<u8>, one_plane_o: bool) -> Result<NpuGraph> {
    use dxcc_target::m1a_route::{EXPERTS, HIDDEN, OutRouter};
    let cfg = Config::read(dir, "out_router.json")?;
    let o = Matrix::read(dir, "_o")?;
    ensure!(o.rows == HIDDEN, "expected q_o [{HIDDEN}, K], got [{}, {}]", o.rows, o.cols);
    let inv_o = cfg.num("inv_o", Some(1.0))?;
    let off_o = cfg.num("off_o", Some(0.0))?;
    let eps = cfg.num("eps", Some(1e-6))?;
    let scale = cfg.num("scale", Some(2.5))?;
    let one_plane_o = one_plane_o || cfg.flag("one_plane_o")?;
    let o_wbits = match bits_override {
        Some(b) => b,
        None => cfg.0.get("bits").and_then(Value::as_u64).map(|v| v as u8).unwrap_or(8),
    };
    let gamma_path = dir.join("post_norm_gamma.npy");
    let gamma = if gamma_path.try_exists()? { vector(&gamma_path, HIDDEN)? } else { vec![1.0; HIDDEN] };
    let gate = npy::read(dir.join("gate.npy"))?;
    ensure!(
        gate.shape == [EXPERTS, HIDDEN] && gate.data.iter().all(|v| v.is_finite()),
        "expected gate.npy to be a finite [{EXPERTS}, {HIDDEN}] matrix"
    );
    let bias = vector(&dir.join("bias.npy"), EXPERTS)?;
    Ok(dxcc_target::m1a_route::out_router(&OutRouter {
        o_proj: o.projection(inv_o, off_o),
        o_k: o.cols,
        one_plane_o,
        o_wbits,
        post_norm_gamma: &gamma,
        eps,
        gate: &gate.data,
        bias: &bias,
        scale,
    })?)
}

pub fn moe_combine_next(dir: &Path, bits_override: Option<u8>, one_plane_next: bool, return_normed: bool) -> Result<NpuGraph> {
    use dxcc_target::m1a_route::{CombineNext, CombineNextProj, HIDDEN};
    let cfg = Config::read(dir, "combine_next.json")?;
    let eps = cfg.num("eps", Some(1e-6))?;
    let return_normed = return_normed || cfg.flag("return_normed")?;
    let gamma_path = dir.join("norm_gamma.npy");
    let gamma = if gamma_path.try_exists()? { vector(&gamma_path, HIDDEN)? } else { vec![1.0; HIDDEN] };
    let next_mat = if dir.join("q_next.npy").try_exists()? { Some(Matrix::read(dir, "_next")?) } else { None };
    let next = match &next_mat {
        None => None,
        Some(m) => {
            ensure!(m.cols == HIDDEN, "expected q_next [N, {HIDDEN}], got [{}, {}]", m.rows, m.cols);
            let inv = cfg.num("inv_next", Some(1.0))?;
            let off = cfg.num("off_next", Some(0.0))?;
            let one_plane = one_plane_next || cfg.flag("one_plane_next")?;
            let wbits = match bits_override {
                Some(b) => b,
                None => cfg.0.get("bits").and_then(Value::as_u64).map(|v| v as u8).unwrap_or(8),
            };
            Some(CombineNextProj { proj: m.projection(inv, off), n: m.rows, one_plane, wbits })
        }
    };
    Ok(dxcc_target::m1a_route::combine_next(&CombineNext { norm_gamma: &gamma, eps, next, return_normed })?)
}

struct Config(Value);

impl Config {
    fn read(dir: &Path, name: &str) -> Result<Self> {
        let path = dir.join(name);
        let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let value: Value = serde_json::from_slice(&raw).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(value.is_object(), "expected a JSON object in {name}");
        Ok(Self(value))
    }

    fn num(&self, key: &str, default: Option<f32>) -> Result<f32> {
        let v = match self.0.get(key) {
            Some(x) => x.as_f64().with_context(|| format!("expected a number for {key}"))? as f32,
            None => default.with_context(|| format!("missing {key}"))?,
        };
        ensure!(v.is_finite(), "non-finite {key}");
        Ok(v)
    }

    fn flag(&self, key: &str) -> Result<bool> {
        self.0.get(key).map_or(Ok(false), |v| v.as_bool().with_context(|| format!("expected a boolean for {key}")))
    }

    fn optional_projection(&self, dir: &Path, key: &str, suffix: &str) -> Result<Option<Matrix>> {
        let present = match self.0.get(key) {
            Some(Value::Null) => false,
            Some(_) => self.flag(key)?,
            None => dir.join(format!("q{suffix}.npy")).try_exists()?,
        };
        present.then(|| Matrix::read(dir, suffix)).transpose()
    }

    fn next(&self, dir: &Path, d: usize, key: &str, suffix: &str) -> Result<Option<NextProjection>> {
        let Some(matrix) = self.optional_projection(dir, key, suffix)? else { return Ok(None) };
        ensure!(matrix.cols == d, "expected q{suffix} [N, D]");
        let gamma = vector(&dir.join("next_in_norm_gamma.npy"), d)?;
        let inv = self.num(&format!("inv{suffix}"), Some(1.))?;
        Ok(Some(NextProjection { matrix, gamma, inv }))
    }

    fn final_gamma(&self, dir: &Path, d: usize) -> Result<Option<Vec<f32>>> {
        let path = dir.join("final_norm_gamma.npy");
        let enabled = if self.0.get("final_norm").is_some() { self.flag("final_norm")? } else { path.try_exists()? };
        enabled.then(|| vector(&path, d)).transpose()
    }
}

struct NextProjection {
    matrix: Matrix,
    gamma: Vec<f32>,
    inv: f32,
}

impl NextProjection {
    fn params(&self) -> (&[f32], Projection<'_>) {
        (&self.gamma, self.matrix.projection(self.inv, 0.))
    }
}

/// Matrix dimensions come from the NPY header. Check orientation before
/// passing flat slices to the emitter, even for rectangular projections.
struct Matrix {
    rows: usize,
    cols: usize,
    q: Vec<i8>,
    s: Vec<f32>,
    b: Option<Vec<f32>>,
}

impl Matrix {
    fn read(dir: &Path, suffix: &str) -> Result<Self> {
        let path = |prefix| dir.join(format!("{prefix}{suffix}.npy"));
        let (shape, q) = npy::read_i8(path("q"))?;
        let [rows, cols] = *shape.as_slice() else { bail!("expected a matrix for q{suffix}") };
        ensure!(rows > 0 && cols > 0, "empty q{suffix}");
        // Existing ffn2 packs may store the per-row parameters with
        // extra singleton dimensions.
        let params = |prefix| -> Result<Vec<f32>> {
            let a = npy::read(path(prefix))?;
            ensure!(a.data.len() == rows && a.data.iter().all(|x| x.is_finite()), "expected {rows} finite values for {prefix}{suffix}");
            Ok(a.data)
        };
        let s = params("s")?;
        let b = path("b").try_exists()?.then(|| params("b")).transpose()?;
        Ok(Self { rows, cols, q, s, b })
    }

    fn projection(&self, inv: f32, off: f32) -> Projection<'_> {
        Projection { q: &self.q, s: &self.s, b: self.b.as_deref(), inv, off }
    }
}

/// The decode graph of one quantized linear layer with one spatial position.
pub fn linear(dir: &Path, name: String, inv: f32, off: f32, nchw: bool, profile: &str) -> Result<Dxnn> {
    let matrix = Matrix::read(dir, "")?;
    emit_decode_linear(matrix, name, inv, off, nchw, profile)
}

fn emit_decode_linear(m: Matrix, name: String, inv: f32, off: f32, nchw: bool, profile: &str) -> Result<Dxnn> {
    ensure!(m.rows <= 65472 && m.cols <= 32768, "N={} (at most 65472) or K={} (at most 32768) is too large", m.rows, m.cols);
    ensure!(inv.is_finite() && inv > 0.0 && off.is_finite(), "invalid --inv {inv} or --off {off}");
    let profile = Profile::by_name(profile).with_context(|| format!("unknown profile {profile}"))?;
    let bias = m.b.unwrap_or_else(|| vec![0.0; m.rows]);
    let shape = |channels| if nchw { vec![1, channels, 1, 1] } else { vec![1, channels] };
    let layer = LinearLayer {
        spec: LinearSpec { k: m.cols, n: m.rows, flat_input: !nchw },
        input_name: "x".into(),
        output_name: "y".into(),
        input_shape: shape(m.cols),
        output_shape: shape(m.rows),
        op_type: if nchw { "Conv" } else { "Gemm" }.into(),
        node_name: name,
        node_inputs: vec!["x".into()],
        attrs: Default::default(),
        calib_num: 0,
        calib_method: "minmax".into(),
    };
    Ok(emit_linear(&M1a, &layer, &LinearData { q: &m.q, scale: &m.s, bias: &bias, inv, off }, &profile)?)
}

pub fn prefill_linear(dir: &Path, rows: usize, inv: f32, off: f32, plane_k: Option<f32>) -> Result<NpuGraph> {
    let matrix = Matrix::read(dir, "")?;
    ensure!(inv.is_finite() && inv > 0.0 && off.is_finite(), "invalid --inv {inv} or --off {off}");
    if let Some(ratio) = plane_k {
        ensure!(ratio.is_finite() && ratio >= 1.0, "--two-plane takes the ratio of the two planes, 1 or more, not {ratio}");
        ensure!(off == 0.0, "--two-plane does not take --off");
    }
    Ok(m1a_graph::prefill_projection(matrix.cols, matrix.rows, rows, matrix.projection(inv, off), plane_k)?)
}

pub fn formatted_prefill_linear(dir: &Path, rows: usize, low_scale: Option<f32>) -> Result<NpuGraph> {
    let matrix = Matrix::read(dir, "")?;
    Ok(m1a_graph::formatted_prefill_projection(matrix.cols, matrix.rows, rows, matrix.projection(1.0, 0.0), low_scale)?)
}

fn activation(path: &Path) -> Result<Box<dyn Activation>> {
    let t = npy::read(path)?.data;
    match t.len() {
        47 => Ok(Box::new(Pwl { breaks: t[..15].try_into()?, slope: t[15..31].try_into()?, icpt: t[31..].try_into()? })),
        95 => Ok(Box::new(Pwl32 { breaks: t[..31].try_into()?, slope: t[31..63].try_into()?, icpt: t[63..].try_into()? })),
        _ => bail!("expected 47 or 95 activation-table values in {}", path.display()),
    }
}

struct Ffn {
    gate_up: Matrix,
    down: Matrix,
    act: Box<dyn Activation>,
}

impl Ffn {
    fn read(dir: &Path, table: &str) -> Result<Self> {
        let gate_up = Matrix::read(dir, "13")?;
        let down = Matrix::read(dir, "2")?;
        ensure!(gate_up.rows == 2 * down.cols && gate_up.cols == down.rows, "expected q13 [2F, D] and q2 [D, F]");
        Ok(Self { gate_up, down, act: activation(&dir.join(table))? })
    }

    fn params(&self, k: f32, inv_x: f32, split: KSplit) -> TwoPlaneFfn<'_> {
        TwoPlaneFfn {
            d: self.down.rows,
            f: self.down.cols,
            k,
            inv_x,
            off_x: 0.,
            q13: &self.gate_up.q,
            s13: &self.gate_up.s,
            b13: self.gate_up.b.as_deref(),
            q2: &self.down.q,
            s2: &self.down.s,
            b2: self.down.b.as_deref(),
            silu: self.act.as_ref(),
            device_split: true,
            one_plane_in: false,
            one_plane_down: false,
            down_k_split: split.chunks(self.down.cols),
            wbits: [8, 8],
            compact_ops: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ffn2(
    dir: &Path,
    device: bool,
    one: bool,
    split: Option<KSplit>,
    stop: FfnStage,
    prefill_seq: Option<usize>,
    two_plane_down: bool,
    wbits: [u8; 2],
    compact_ops: bool,
) -> Result<(NpuGraph, usize, usize)> {
    let cfg = Config::read(dir, "ffn2.json")?;
    let weights = Ffn::read(dir, "silu.npy")?;
    let one_in = one || cfg.flag("one_plane_in")?;
    let one_down = cfg.flag("one_plane_down")?;
    let compact = compact_ops || cfg.flag("compact_ops")?;
    let default_split = if compact || one_in || one_down || prefill_seq.is_some() { KSplit::Auto } else { KSplit::Count(1) };
    let effective_split = split.unwrap_or(default_split);
    let mut m = weights.params(cfg.num("k", None)?, cfg.num("inv_x", None)?, effective_split);
    m.off_x = cfg.num("off_x", Some(0.))?;
    m.device_split = device || cfg.flag("device_split")?;
    m.one_plane_in = one_in;
    m.one_plane_down = one_down;
    m.wbits = wbits;
    m.compact_ops = compact;
    if split.is_none()
        && let Some(ds) = cfg.0.get("down_split").and_then(Value::as_u64)
        && ds > 1
    {
        m.down_k_split = ds as usize;
    }
    if let Some(seq) = prefill_seq {
        ensure!(stop == FfnStage::Out, "--until is not supported with --prefill-seq");
        if device {
            ensure!(compact && two_plane_down, "device-split prefill needs --compact-ops and --two-plane-down");
            return Ok((m1a_graph::prefill_ffn_device_split(&m, seq)?, m.d, m.f));
        }
        m.device_split = false;
        m.one_plane_in = true;
        return Ok((m1a_graph::prefill_ffn(&m, seq, two_plane_down)?, m.d, m.f));
    }
    Ok((m1a_graph::two_plane_ffn_until(&m, stop)?, m.d, m.f))
}

/// The `ffn2` graph of one expert prep directory, as [`expert_table`] builds it.
pub fn expert_graph(dir: &Path, wbits: [u8; 2]) -> Result<NpuGraph> {
    ffn2(dir, false, false, None, FfnStage::Out, None, false, wbits, false)
        .map(|(g, _, _)| g)
        .with_context(|| format!("expert {}", dir.display()))
}

/// One feed-forward graph for a set of same-shape experts, and the WEIGHT section of each.
///
/// Every directory is an `ffn2` prep directory (same `ffn2.json` k and inv_x, same SiLU table, same
/// widths). The command streams must come out byte for byte equal, so that one graph runs any
/// expert by pointing its WEIGHT base at that expert's section.
pub fn expert_table(dirs: &[std::path::PathBuf], wbits: [u8; 2]) -> Result<(NpuGraph, Vec<Vec<u8>>)> {
    ensure!(!dirs.is_empty(), "no expert directories");
    let build = |dir: &Path| expert_graph(dir, wbits);
    let first = build(&dirs[0])?;
    let mut sections = Vec::with_capacity(dirs.len());
    for dir in &dirs[1..] {
        let g = build(dir)?;
        ensure!(
            g.rmap == first.rmap && g.memory == first.memory && g.input == first.input && g.output == first.output,
            "{} compiles to a different command stream or layout than {}: experts must share k, inv_x, the SiLU \
             table, shape and widths",
            dir.display(),
            dirs[0].display()
        );
        ensure!(g.weight.len() == first.weight.len(), "{}: WEIGHT section size differs", dir.display());
        sections.push(g.weight);
    }
    sections.insert(0, first.weight.clone());
    Ok((first, sections))
}

/// `experts.len()` copies of an expert graph (a graph of [`expert_table`]) in one command stream,
/// over the whole expert table as WEIGHT. Every slot reads the graph's input; slot s reads table
/// section `experts[s]` and writes its output at `s * D` of the `[1, slots * D]` output, with its
/// own scratch behind all outputs. `dxcc_command::slots::patch_slot` chooses another section for a
/// slot.
pub fn expert_slots(block: &NpuGraph, table: Vec<u8>, stride: usize, experts: &[usize]) -> Result<NpuGraph> {
    use dxcc_command::slots::{SlotLayout, build_slots};
    let unit = dxcc_target::m1a::UNIT;
    let region = |name| block.memory.iter().find(|r| r.name == name).map(|r| r.size).with_context(|| format!("no {name} region"));
    let (output_bytes, input_bytes) = (region("OUTPUT")?, region("INPUT")?);
    let out = &block.output;
    ensure!(
        out.region == "OUTPUT" && out.transpose.is_none() && out.formatted.is_none() && out.shape_encoded.len() == 2,
        "expected a rank-2 FP32 expert output"
    );
    ensure!(out.size.is_multiple_of(unit) && output_bytes.is_multiple_of(unit) && out.size <= output_bytes, "unaligned OUTPUT layout");
    let count = table.len() / stride.max(1);
    ensure!(
        stride.is_multiple_of(unit) && stride >= block.weight.len() && count * stride == table.len(),
        "a table of {} bytes is not whole sections of stride {stride} for a {}-byte WEIGHT region",
        table.len(),
        block.weight.len()
    );
    ensure!(!experts.is_empty() && experts.iter().all(|&e| e < count), "expert ids {experts:?} outside a table of {count}");
    let layout = SlotLayout {
        slots: experts.len(),
        output_units: (out.size / unit) as u64,
        region_units: (output_bytes / unit) as u64,
        stride_units: (stride / unit) as u64,
    };
    let mut commands = build_slots(&dxcc_command::decode(&block.rmap)?, &layout, experts)?;
    let rmap = dxcc_command::encode(&mut commands, true);
    let slots_output = layout.total_units() as usize * unit;
    let regions = dxcc_target::m1a_check::Regions { weight: table.len() as u64, input: input_bytes as u64, output: slots_output as u64 };
    let issues = dxcc_target::m1a_check::check(&commands, &regions);
    ensure!(issues.is_empty(), "the slot graph fails the command checks:\n{}", issues.join("\n"));
    let memory = block
        .memory
        .iter()
        .map(|r| dxcc_target::MemRegion {
            name: r.name,
            size: match r.name {
                "RMAP" => rmap.len(),
                "WEIGHT" => table.len(),
                "OUTPUT" => slots_output,
                _ => r.size,
            },
        })
        .collect();
    let s = experts.len();
    let output = dxcc_target::TensorLayout { shape_encoded: vec![1, s * out.shape_encoded[1]], size: s * out.size, ..out.clone() };
    Ok(NpuGraph {
        rmap,
        weight: table,
        memory,
        layers: commands.iter().map(|c| c.high(2) as usize).max().unwrap_or(0) + 1,
        commands: commands.len(),
        input: block.input.clone(),
        output,
        own_lowering: block.own_lowering,
    })
}

pub fn mega(args: &LayerArgs, fuse_add_rms: bool, no_final_norm: bool, until: &str) -> Result<NpuGraph> {
    let stop = match until {
        "o" => MegaStage::O,
        "h1" => MegaStage::H1,
        "n1" => MegaStage::N1,
        "ffn" => MegaStage::Ffn,
        "h2" => MegaStage::H2,
        "n2" => MegaStage::N2,
        "out" => MegaStage::Out,
        "split-a" => MegaStage::SplitA,
        "split-b" => MegaStage::SplitB,
        _ => bail!("unknown stage {until}"),
    };
    let dir = &args.dir;
    let cfg = Config::read(dir, "mega.json")?;
    let weights = Ffn::read(dir, "silu.npy")?;
    let mut ffn = weights.params(cfg.num("k", Some(256.))?, cfg.num("inv_x", Some(1.))?, args.down_k_split);
    ffn.one_plane_down = cfg.flag("one_plane_down")?;
    let d = ffn.d;
    let o = cfg.optional_projection(dir, "o_proj", "_o")?;
    let next = cfg.next(dir, d, "qkv_next", "_qkv")?;
    ensure!(o.as_ref().is_none_or(|a| a.rows == d), "expected q_o [D, Q]");
    let post = vector(&dir.join("post_norm_gamma.npy"), d)?;
    let post_op_p = dir.join("post_op_norm_gamma.npy");
    let post_op = post_op_p.try_exists()?.then(|| vector(&post_op_p, d)).transpose()?;
    let post_ffn_p = dir.join("post_ffn_norm_gamma.npy");
    let post_ffn = post_ffn_p.try_exists()?.then(|| vector(&post_ffn_p, d)).transpose()?;
    let final_gamma = if next.is_some() || no_final_norm { None } else { cfg.final_gamma(dir, d)? };
    let inv_o = cfg.num("inv_o", Some(1.))?;
    let off_o = cfg.num("off_o", Some(0.))?;
    let m = MegaLayer {
        o_proj: o.as_ref().map(|a| a.projection(inv_o, off_o)),
        one_plane_in: args.one_plane_in || cfg.flag("one_plane_in")?,
        one_plane_norm: args.one_plane_norm || cfg.flag("one_plane_norm")?,
        post_op_norm_gamma: post_op.as_deref(),
        post_norm_gamma: &post,
        ffn,
        post_ffn_norm_gamma: post_ffn.as_deref(),
        eps: cfg.num("eps", Some(1e-6))?,
        qkv_next: next.as_ref().map(NextProjection::params),
        final_norm_gamma: final_gamma.as_deref(),
        fast_rsqrt: args.fast_rsqrt || cfg.flag("fast_rsqrt")?,
        fuse_add_rms: fuse_add_rms || cfg.flag("fuse_add_rms")?,
    };
    let att_scale_p = dir.join("att_scale.npy");
    let att_scale = match (&o, att_scale_p.try_exists()?) {
        (Some(a), true) => Some(vector(&att_scale_p, a.cols)?),
        (None, true) => bail!("att_scale.npy needs o_proj"),
        (_, false) => None,
    };
    if cfg.flag("fused_head")? {
        ensure!(att_scale.is_none(), "att_scale.npy is not supported with fused_head");
        ensure!(stop == MegaStage::Out, "--until is not supported with fused_head");
        let fg = final_gamma.as_deref().context("fused_head requires final_norm_gamma.npy")?;
        let hm = Matrix::read(dir, "_head")?;
        let inv_h = cfg.num("inv_head", Some(1.))?;
        return Ok(m1a_graph::mega_head(&m, fg, hm.projection(inv_h, 0.))?);
    }
    Ok(m1a_graph::mega_scaled(&m, att_scale.as_deref(), stop)?)
}

pub fn shortconv2(dir: &Path, one: bool, until: &str) -> Result<NpuGraph> {
    let stop = match until {
        "in" => ShortConvStage::In,
        "bx" => ShortConvStage::Bx,
        "conv" => ShortConvStage::Conv,
        "y" => ShortConvStage::Y,
        "out" => ShortConvStage::Out,
        _ => bail!("unknown stage {until}"),
    };
    let cfg = Config::read(dir, "shortconv2.json")?;
    let input = Matrix::read(dir, "_in")?;
    let output = Matrix::read(dir, "_out")?;
    let d = input.cols;
    ensure!(input.rows == 3 * d && output.rows == d && output.cols == d, "expected q_in [3D, D] and q_out [D, D]");
    let kernel = vector(&dir.join("k_last.npy"), d)?;
    let m = ShortConv2 {
        in_proj: input.projection(cfg.num("inv_in", Some(1.))?, cfg.num("off_in", Some(0.))?),
        out_proj: output.projection(cfg.num("inv_out", Some(1.))?, 0.),
        k_last: &kernel,
        k: cfg.num("k", Some(256.))?,
        one_plane_in: one || cfg.flag("one_plane_in")?,
    };
    Ok(m1a_graph::shortconv2_until(&m, stop)?)
}

pub fn conv_mega(args: &LayerArgs) -> Result<NpuGraph> {
    let dir = &args.dir;
    let cfg = Config::read(dir, "conv_mega.json")?;
    let weights = Ffn::read(dir, "silu.npy")?;
    let mut ffn = weights.params(cfg.num("k", Some(256.))?, cfg.num("inv_x", Some(1.))?, args.down_k_split);
    ffn.one_plane_down = cfg.flag("one_plane_down")?;
    let d = ffn.d;
    let input = Matrix::read(dir, "_in")?;
    let output = Matrix::read(dir, "_out")?;
    ensure!(input.rows == 3 * d && input.cols == d && output.rows == d && output.cols == d, "expected q_in [3D, D] and q_out [D, D]");
    let kernel = npy::read(dir.join("conv_w.npy"))?;
    ensure!(
        kernel.shape == [d] || kernel.shape == [d, 1] || kernel.shape == [d, 3] || kernel.shape == [d, 4],
        "expected conv_w [D], [D, 1], [D, 3] or [D, 4]"
    );
    let last = dir.join("k_last.npy");
    let k_last = last.try_exists()?.then(|| vector(&last, d)).transpose()?;
    let next = cfg.next(dir, d, "next_proj", "_next")?;
    let final_gamma = if next.is_some() { None } else { cfg.final_gamma(dir, d)? };
    let post_op_p = dir.join("post_op_norm_gamma.npy");
    let post_op = post_op_p.try_exists()?.then(|| vector(&post_op_p, d)).transpose()?;
    let post_ffn_p = dir.join("post_ffn_norm_gamma.npy");
    let post_ffn = post_ffn_p.try_exists()?.then(|| vector(&post_ffn_p, d)).transpose()?;
    let m = ConvMegaLayer {
        in_norm_gamma: &vector(&dir.join("in_norm_gamma.npy"), d)?,
        in_proj: input.projection(cfg.num("inv_in", Some(1.))?, 0.),
        conv_w: &kernel.data,
        k_last: k_last.as_deref(),
        out_proj: output.projection(cfg.num("inv_out", Some(1.))?, 0.),
        post_op_norm_gamma: post_op.as_deref(),
        post_norm_gamma: &vector(&dir.join("post_norm_gamma.npy"), d)?,
        ffn,
        post_ffn_norm_gamma: post_ffn.as_deref(),
        eps: cfg.num("eps", Some(1e-6))?,
        one_plane_in: args.one_plane_in || cfg.flag("one_plane_in")?,
        one_plane_norm: args.one_plane_norm || cfg.flag("one_plane_norm")?,
        next_proj: next.as_ref().map(NextProjection::params),
        final_norm_gamma: final_gamma.as_deref(),
        fast_rsqrt: args.fast_rsqrt || cfg.flag("fast_rsqrt")?,
    };
    Ok(m1a_graph::conv_mega(&m)?)
}

pub fn gemma4_mega(args: &LayerArgs, one_ple: bool) -> Result<NpuGraph> {
    let dir = &args.dir;
    let cfg = Config::read(dir, "gemma4_mega.json")?;
    let weights = Ffn::read(dir, "gelu.npy")?;
    let mut ffn = weights.params(cfg.num("k", Some(256.))?, cfg.num("inv_x", Some(1.))?, args.down_k_split);
    ffn.one_plane_down = cfg.flag("one_plane_down")?;
    let d = ffn.d;
    let o = Matrix::read(dir, "_o")?;
    let gate = Matrix::read(dir, "_pg")?;
    let up = Matrix::read(dir, "_pu")?;
    ensure!(o.rows == d, "expected q_o [D, Q]");
    ensure!(gate.cols == d && up.rows == d && gate.rows == up.cols, "expected q_pg [P, D] and q_pu [D, P]");
    let gelu_ple = activation(&dir.join("gelu_ple.npy"))?;
    let next = cfg.next(dir, d, "qkv_next", "_qkv")?;
    let final_gamma = if next.is_some() { None } else { Some(vector(&dir.join("final_norm_gamma.npy"), d)?) };
    let m = Gemma4MegaLayer {
        o_proj: o.projection(cfg.num("inv_o", Some(1.))?, 0.),
        post_attn_norm_gamma: &vector(&dir.join("post_attn_norm_gamma.npy"), d)?,
        pre_ffn_norm_gamma: &vector(&dir.join("pre_ffn_norm_gamma.npy"), d)?,
        ffn,
        post_ffn_norm_gamma: &vector(&dir.join("post_ffn_norm_gamma.npy"), d)?,
        ple_gate: gate.projection(cfg.num("inv_pg", Some(1.))?, 0.),
        gelu_ple: gelu_ple.as_ref(),
        ple_up: up.projection(cfg.num("inv_pu", Some(1.))?, 0.),
        post_ple_norm_gamma: &vector(&dir.join("post_ple_norm_gamma.npy"), d)?,
        layer_scalar: cfg.num("layer_scalar", Some(1.))?,
        eps: cfg.num("eps", Some(1e-6))?,
        one_plane_in: args.one_plane_in || cfg.flag("one_plane_in")?,
        one_plane_norm: args.one_plane_norm || cfg.flag("one_plane_norm")?,
        one_plane_ple: one_ple || cfg.flag("one_plane_ple")?,
        qkv_next: next.as_ref().map(NextProjection::params),
        final_norm_gamma: final_gamma.as_deref(),
        fast_rsqrt: args.fast_rsqrt || cfg.flag("fast_rsqrt")?,
    };
    Ok(m1a_graph::gemma4_mega(&m)?)
}

pub fn lfm_chain(dir: &Path, down_k_split: KSplit, fast_rsqrt: bool) -> Result<NpuGraph> {
    struct OwnedAttn {
        o: Matrix,
        inv_o: f32,
        off_o: f32,
        post_op: Option<Vec<f32>>,
        post: Vec<f32>,
        weights: Ffn,
        k: f32,
        inv_x: f32,
        one_plane_down: bool,
        post_ffn: Option<Vec<f32>>,
        one_plane_in: bool,
        one_plane_norm: bool,
        ksplit: KSplit,
    }
    struct OwnedConv {
        in_norm: Vec<f32>,
        input: Matrix,
        inv_in: f32,
        k_last: Vec<f32>,
        output: Matrix,
        inv_out: f32,
        post_op: Option<Vec<f32>>,
        post: Vec<f32>,
        weights: Ffn,
        k: f32,
        inv_x: f32,
        one_plane_down: bool,
        post_ffn: Option<Vec<f32>>,
        one_plane_in: bool,
        one_plane_norm: bool,
        ksplit: KSplit,
    }
    struct OwnedNext {
        gamma: Vec<f32>,
        matrix: Matrix,
        inv: f32,
        k: f32,
        one_plane_norm: bool,
    }
    let parse_ks = |c: &Config| -> Result<KSplit> {
        match c.0.get("down_k_split") {
            None | Some(Value::Null) => Ok(down_k_split),
            Some(v) => match v.as_u64() {
                Some(0) => Ok(KSplit::Auto),
                Some(n) => Ok(KSplit::Count(n as u8)),
                None => bail!("expected integer down_k_split"),
            },
        }
    };
    let opt_vec = |p: &Path, d: usize| -> Result<Option<Vec<f32>>> { p.try_exists()?.then(|| vector(p, d)).transpose() };

    let cfg = Config::read(dir, "chain.json")?;
    let d = cfg.0.get("d").and_then(Value::as_u64).context("missing integer d in chain.json")? as usize;
    let eps = cfg.num("eps", Some(1e-5))?;

    let leading_attn = if let Some(sub) = cfg.0.get("leading_attn").and_then(Value::as_str) {
        let sdir = dir.join(sub);
        let sc = Config::read(&sdir, "mega.json")?;
        let weights = Ffn::read(&sdir, "silu.npy")?;
        ensure!(weights.gate_up.cols == d, "leading_attn d mismatch");
        let o = Matrix::read(&sdir, "_o")?;
        ensure!(o.rows == d, "expected q_o [D, Q]");
        Some(OwnedAttn {
            o,
            inv_o: sc.num("inv_o", Some(1.))?,
            off_o: sc.num("off_o", Some(0.))?,
            post_op: opt_vec(&sdir.join("post_op_norm_gamma.npy"), d)?,
            post: vector(&sdir.join("post_norm_gamma.npy"), d)?,
            weights,
            k: sc.num("k", Some(256.))?,
            inv_x: sc.num("inv_x", Some(1.))?,
            one_plane_down: sc.flag("one_plane_down")?,
            post_ffn: opt_vec(&sdir.join("post_ffn_norm_gamma.npy"), d)?,
            one_plane_in: sc.flag("one_plane_in")?,
            one_plane_norm: sc.flag("one_plane_norm")?,
            ksplit: parse_ks(&sc)?,
        })
    } else {
        None
    };

    let mut owned_convs = Vec::new();
    if let Some(arr) = cfg.0.get("convs").and_then(Value::as_array) {
        for item in arr {
            let sub = item.as_str().context("expected string subdir in convs")?;
            let sdir = dir.join(sub);
            let sc = Config::read(&sdir, "conv_mega.json")?;
            let weights = Ffn::read(&sdir, "silu.npy")?;
            ensure!(weights.gate_up.cols == d, "conv block d mismatch");
            let input = Matrix::read(&sdir, "_in")?;
            let output = Matrix::read(&sdir, "_out")?;
            ensure!(input.rows == 3 * d && input.cols == d && output.rows == d && output.cols == d, "bad conv dims");
            let k_last_p = sdir.join("k_last.npy");
            let k_last = if k_last_p.try_exists()? {
                vector(&k_last_p, d)?
            } else {
                let cw = npy::read(sdir.join("conv_w.npy"))?;
                ensure!(cw.data.len() == d, "expected k_last.npy or 1-tap conv_w.npy [D]");
                cw.data
            };
            owned_convs.push(OwnedConv {
                in_norm: vector(&sdir.join("in_norm_gamma.npy"), d)?,
                input,
                inv_in: sc.num("inv_in", Some(1.))?,
                k_last,
                output,
                inv_out: sc.num("inv_out", Some(1.))?,
                post_op: opt_vec(&sdir.join("post_op_norm_gamma.npy"), d)?,
                post: vector(&sdir.join("post_norm_gamma.npy"), d)?,
                weights,
                k: sc.num("k", Some(256.))?,
                inv_x: sc.num("inv_x", Some(1.))?,
                one_plane_down: sc.flag("one_plane_down")?,
                post_ffn: opt_vec(&sdir.join("post_ffn_norm_gamma.npy"), d)?,
                one_plane_in: sc.flag("one_plane_in")?,
                one_plane_norm: sc.flag("one_plane_norm")?,
                ksplit: parse_ks(&sc)?,
            });
        }
    }

    let owned_next = if let Some(sub) = cfg.0.get("next_proj").and_then(Value::as_str) {
        let sdir = dir.join(sub);
        let sc = Config::read(&sdir, "next.json")?;
        let matrix = Matrix::read(&sdir, "_next")?;
        ensure!(matrix.cols == d, "expected q_next [N, D]");
        let gamma_p = if sdir.join("next_norm_gamma.npy").try_exists()? {
            sdir.join("next_norm_gamma.npy")
        } else {
            sdir.join("next_in_norm_gamma.npy")
        };
        Some(OwnedNext {
            gamma: vector(&gamma_p, d)?,
            matrix,
            inv: sc.num("inv_next", Some(1.))?,
            k: sc.num("k", Some(256.))?,
            one_plane_norm: sc.flag("one_plane_norm")?,
        })
    } else {
        None
    };

    let final_gamma = if owned_next.is_some() { None } else { cfg.final_gamma(dir, d)? };

    let attn_ref = leading_attn.as_ref().map(|a| {
        let mut ffn = a.weights.params(a.k, a.inv_x, a.ksplit);
        ffn.one_plane_down = a.one_plane_down;
        ChainAttnPost {
            o_proj: a.o.projection(a.inv_o, a.off_o),
            post_op_norm_gamma: a.post_op.as_deref(),
            post_norm_gamma: &a.post,
            ffn,
            post_ffn_norm_gamma: a.post_ffn.as_deref(),
            one_plane_in: a.one_plane_in,
            one_plane_norm: a.one_plane_norm,
        }
    });
    let conv_refs: Vec<ChainConvBlock<'_>> = owned_convs
        .iter()
        .map(|c| {
            let mut ffn = c.weights.params(c.k, c.inv_x, c.ksplit);
            ffn.one_plane_down = c.one_plane_down;
            ChainConvBlock {
                in_norm_gamma: &c.in_norm,
                in_proj: c.input.projection(c.inv_in, 0.),
                k_last: &c.k_last,
                out_proj: c.output.projection(c.inv_out, 0.),
                post_op_norm_gamma: c.post_op.as_deref(),
                post_norm_gamma: &c.post,
                ffn,
                post_ffn_norm_gamma: c.post_ffn.as_deref(),
                one_plane_in: c.one_plane_in,
                one_plane_norm: c.one_plane_norm,
            }
        })
        .collect();
    let next_ref = owned_next.as_ref().map(|np| ChainNextProj {
        norm_gamma: &np.gamma,
        proj: np.matrix.projection(np.inv, 0.),
        k: np.k,
        one_plane_norm: np.one_plane_norm,
    });
    let chain = LfmChain {
        d,
        eps,
        leading_attn: attn_ref,
        convs: &conv_refs,
        next_proj: next_ref,
        final_norm_gamma: final_gamma.as_deref(),
        fast_rsqrt: fast_rsqrt || cfg.flag("fast_rsqrt")?,
    };
    if cfg.flag("fused_head")? {
        let fg = final_gamma.as_deref().context("fused_head requires final_norm_gamma.npy")?;
        let hm = Matrix::read(dir, "_head")?;
        let inv_h = cfg.num("inv_head", Some(1.))?;
        return Ok(m1a_graph::lfm_chain_head(&chain, fg, hm.projection(inv_h, 0.))?);
    }
    Ok(m1a_graph::lfm_chain(&chain)?)
}
/// IEEE 754 binary16 to f32.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let e = 127 - 14 - shift;
            let m = (frac << shift) & 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// IEEE 754 bfloat16 to f32.
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Build an NPU embedding table (`embed.dxnn`, `embed_table.bin`, `embed_index.json` by default,
/// and optionally `embed_acc.dxnn`) from a raw row-major FP16 table, a raw row-major BF16 table,
/// or an FP32 `.npy` matrix `[V, D]`, optionally folding a uniform `scale` into every row.
#[allow(clippy::too_many_arguments)]
pub fn embed_table(
    f16_path: Option<&Path>,
    bf16_path: Option<&Path>,
    npy_path: Option<&Path>,
    vocab: Option<usize>,
    dim: Option<usize>,
    scale: f32,
    with_acc: bool,
    out_dir: &Path,
    profile: &str,
    bake_row: Option<usize>,
    graph_name: &str,
    table_name: &str,
    index_name: &str,
) -> Result<()> {
    ensure!(scale.is_finite() && scale != 0.0, "--scale must be finite and non-zero");
    let (v, d, mut rows_f32): (usize, usize, Vec<f32>) = match (f16_path, bf16_path, npy_path) {
        (Some(p), None, None) => {
            let v = vocab.context("--f16 requires --vocab")?;
            let d = dim.context("--f16 requires --dim")?;
            let raw = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
            let expected = v.checked_mul(d).and_then(|n| n.checked_mul(2)).context("vocab * dim overflow")?;
            ensure!(raw.len() == expected, "{} has {} B, expected {expected} B for [{v}, {d}] f16", p.display(), raw.len());
            let mut out = Vec::with_capacity(v * d);
            for chunk in raw.as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            (v, d, out)
        }
        (None, Some(p), None) => {
            let v = vocab.context("--bf16 requires --vocab")?;
            let d = dim.context("--bf16 requires --dim")?;
            let raw = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
            let expected = v.checked_mul(d).and_then(|n| n.checked_mul(2)).context("vocab * dim overflow")?;
            ensure!(raw.len() == expected, "{} has {} B, expected {expected} B for [{v}, {d}] bf16", p.display(), raw.len());
            let mut out = Vec::with_capacity(v * d);
            for chunk in raw.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            (v, d, out)
        }
        (None, None, Some(p)) => {
            let a = npy::read(p)?;
            ensure!(a.shape.len() == 2, "expected 2D [V, D] array in {}, got {:?}", p.display(), a.shape);
            (a.shape[0], a.shape[1], a.data)
        }
        _ => bail!("provide exactly one of --f16, --bf16, or --npy"),
    };
    ensure!(v > 0, "empty vocabulary");
    if scale != 1.0 {
        for x in &mut rows_f32 {
            *x *= scale;
        }
    }
    let mut g = m1a_graph::embed_row_graph(d)?;
    let stride = m1a_graph::embed_row_bytes(d);
    ensure!(g.weight.len() == stride, "embed graph WEIGHT size {} != stride {stride}", g.weight.len());

    let baked = match bake_row {
        Some(row) => {
            // Card smoke test: a graph that returns this row without a WEIGHT rebind.
            ensure!(row < v, "--bake-row {row} is outside the {v}-row table");
            Some(m1a_graph::encode_embed_row_2plane(&rows_f32[row * d..(row + 1) * d])?)
        }
        None => None,
    };
    if let Some(ref enc) = baked {
        g.weight = enc.clone();
    }
    std::fs::create_dir_all(out_dir).with_context(|| format!("create {}", out_dir.display()))?;
    let table_path = out_dir.join(table_name);
    let mut table = Vec::with_capacity(v * stride);
    for (tok, row) in rows_f32.chunks_exact(d).enumerate() {
        let enc = m1a_graph::encode_embed_row_2plane(row).with_context(|| format!("encoding token {tok}"))?;
        table.extend_from_slice(&enc);
    }
    let table_sha = dxcc::sha256_hex(&table);
    std::fs::write(&table_path, &table).with_context(|| format!("write {}", table_path.display()))?;

    let graph_path = out_dir.join(graph_name);
    let commands = g.commands;
    let node_name = Path::new(graph_name).file_stem().and_then(|s| s.to_str()).unwrap_or("embed");
    write(node_name, g, &graph_path, profile)?;

    let acc_commands = if with_acc {
        let mut ga = m1a_graph::embed_row_add_graph(d)?;
        ensure!(ga.weight.len() == stride, "embed_acc graph WEIGHT size {} != stride {stride}", ga.weight.len());
        if let Some(enc) = baked {
            ga.weight = enc;
        }
        let acc_cmds = ga.commands;
        write("embed_acc", ga, &out_dir.join("embed_acc.dxnn"), profile)?;
        Some(acc_cmds)
    } else {
        None
    };

    let index_path = out_dir.join(index_name);
    let mut meta = serde_json::json!({
        "version": 1,
        "kind": "embed-table",
        "encoding": "two-plane-i8-scale",
        "plane_k": m1a_graph::EMBED_PLANE_K,
        "embed_scale": scale,
        "scale": scale,
        "graph": graph_name,
        "table": table_name,
        "vocab": v,
        "dim": d,
        "stride": stride,
        "table_bytes": table.len(),
        "commands": commands,
        "sha256": table_sha,
    });
    if let Some(acc_cmds) = acc_commands {
        meta["acc_graph"] = serde_json::json!("embed_acc.dxnn");
        meta["acc_commands"] = serde_json::json!(acc_cmds);
    }
    std::fs::write(&index_path, serde_json::to_vec_pretty(&meta)?).with_context(|| format!("write {}", index_path.display()))?;
    println!("{}: vocab={v} dim={d} stride={stride} commands={commands} table_bytes={}", graph_path.display(), table.len());
    Ok(())
}

/// Build a fused `[1, D]` RMSNorm + quantized linear projection (`l00_norm_qkv.dxnn`).
pub fn norm_linear(dir: &Path, one_plane: bool, fast_rsqrt: bool, bits: u8) -> Result<NpuGraph> {
    let cfg = Config::read(dir, "norm_linear.json")?;
    let matrix = Matrix::read(dir, "")?;
    let d = matrix.cols;
    let gamma = vector(&dir.join("in_norm_gamma.npy"), d)?;
    let inv = cfg.num("inv", Some(1.))?;
    let off = cfg.num("off", Some(0.))?;
    let eps = cfg.num("eps", Some(1e-6))?;
    let k = cfg.num("k", Some(256.))?;
    let one = one_plane || cfg.flag("one_plane")?;
    let fast = fast_rsqrt || cfg.flag("fast_rsqrt")?;
    Ok(m1a_graph::norm_linear_graph(&gamma, eps, matrix.projection(inv, off), one, k, fast, bits)?)
}

fn load_gamma_or_ones(dim: Option<usize>, gamma_path: Option<&Path>) -> Result<Vec<f32>> {
    match (dim, gamma_path) {
        (_, Some(p)) => {
            let a = npy::read(p)?;
            ensure!(a.shape.len() == 1, "expected 1D gamma vector in {}, got {:?}", p.display(), a.shape);
            if let Some(d) = dim {
                ensure!(a.data.len() == d, "gamma length {} != --dim {d}", a.data.len());
            }
            Ok(a.data)
        }
        (Some(d), None) => Ok(vec![1.0f32; d]),
        (None, None) => bail!("provide --dim or --gamma"),
    }
}

/// Fused multi-head Q/K per-head RMSNorm + half-pair RoPE graph (`WEIGHT = [q_norm | k_norm]`).
pub fn resident_qk_norm_rotary(
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    q_norm_path: Option<&Path>,
    k_norm_path: Option<&Path>,
    fast_rsqrt: bool,
) -> Result<NpuGraph> {
    let q_norm = load_gamma_or_ones(Some(head_dim), q_norm_path)?;
    let k_norm = load_gamma_or_ones(Some(head_dim), k_norm_path)?;
    Ok(dxcc_target::m1a_graph::device_core::qk_norm_rotary_graph(heads, kv_heads, head_dim, &q_norm, &k_norm, eps, fast_rsqrt)?)
}

/// Standalone `[1, D]` RMSNorm graph (`WEIGHT == gamma`, rebindable via `Session::arena_call`).
pub fn rmsnorm_graph(dim: Option<usize>, gamma_path: Option<&Path>, eps: f32, fast_rsqrt: bool) -> Result<NpuGraph> {
    let gamma = load_gamma_or_ones(dim, gamma_path)?;
    Ok(m1a_graph::rmsnorm_with_options(&gamma, eps, fast_rsqrt)?)
}

/// Fused `[1, 2*D]` `[h | proj]` -> `[1, 2*D]` `[rmsnorm(h + proj, gamma) | h + proj]`.
pub fn residual_rmsnorm(dim: Option<usize>, gamma_path: Option<&Path>, eps: f32, fast_rsqrt: bool) -> Result<NpuGraph> {
    let gamma = load_gamma_or_ones(dim, gamma_path)?;
    Ok(m1a_graph::residual_rmsnorm_graph(&gamma, eps, fast_rsqrt)?)
}

/// Fused `[1, 2*D]` `[h | proj]` -> `[1, D]` `(h + rmsnorm(proj, gamma)) * scalar`.
pub fn rmsnorm_residual(
    dim: Option<usize>,
    gamma_path: Option<&Path>,
    eps: f32,
    scalar: Option<f32>,
    fast_rsqrt: bool,
) -> Result<NpuGraph> {
    let gamma = load_gamma_or_ones(dim, gamma_path)?;
    match scalar {
        Some(s) => Ok(m1a_graph::rmsnorm_residual_scaled_graph(&gamma, eps, s, fast_rsqrt)?),
        None => Ok(m1a_graph::rmsnorm_residual_graph(&gamma, eps, fast_rsqrt)?),
    }
}

/// Gemma 4 per-layer embedding combine `[1, 2*P]` `[ple_ctx | ple_emb]` -> `[1, P]`.
pub fn gemma4_ple_combine(dim: usize, ple_norm_path: &Path, eps: f32, fast_rsqrt: bool) -> Result<NpuGraph> {
    let a = npy::read(ple_norm_path)?;
    ensure!(a.shape.len() == 1, "expected 1D ple_norm in {}, got {:?}", ple_norm_path.display(), a.shape);
    Ok(m1a_graph::gemma4_ple_combine_graph(dim, &a.data, eps, fast_rsqrt)?)
}

/// Final RMSNorm + `head_in_s` + on-device absmax normalization (`final_norm_head.dxnn`),
/// or `in_scale` + absmax only when `absmax_only` is true (LFM3 mega/chain).
pub fn final_norm_head(
    gamma_path: Option<&Path>,
    in_scale_path: Option<&Path>,
    eps: f32,
    absmax_only: bool,
    fast_rsqrt: bool,
) -> Result<NpuGraph> {
    if absmax_only {
        let p = in_scale_path.context("--absmax-only requires --in-scale")?;
        let s = npy::read(p)?;
        ensure!(s.shape.len() == 1, "expected 1D in_scale in {}", p.display());
        return Ok(m1a_graph::absmax_norm_graph(&s.data)?);
    }
    let gp = gamma_path.context("final-norm-head requires --gamma (unless --absmax-only)")?;
    let mut gamma = npy::read(gp)?.data;
    if let Some(sp) = in_scale_path {
        let s = npy::read(sp)?;
        ensure!(s.data.len() == gamma.len(), "in_scale len {} != gamma len {}", s.data.len(), gamma.len());
        for (g, &sv) in gamma.iter_mut().zip(&s.data) {
            *g *= sv;
        }
    }
    Ok(m1a_graph::rmsnorm_absmax_graph(&gamma, eps, fast_rsqrt)?)
}

fn apply_out_scale(scale: &mut [f32], bias: &mut [f32], out_scale_path: Option<&Path>) -> Result<()> {
    let Some(p) = out_scale_path else { return Ok(()) };
    let os = npy::read(p)?;
    ensure!(os.shape.len() == 1, "expected 1D out_scale in {}", p.display());
    ensure!(os.data.len() <= scale.len(), "out_scale len {} exceeds shard outputs {}", os.data.len(), scale.len());
    for (r, &s) in os.data.iter().enumerate() {
        ensure!(s.is_finite() && s > 0.0, "non-positive out_scale[{r}]={s}");
        scale[r] *= s;
        bias[r] *= s;
    }
    // Suppress any trailing padded rows past live vocabulary rows so they can never win argmax.
    for r in os.data.len()..scale.len() {
        scale[r] = 0.0;
        bias[r] = -1.0e30;
    }
    Ok(())
}

/// Build an LM head shard with on-device greedy argmax (`headXX_argmax.dxnn`), or with
/// `talker_penalty` a Talker head with fused repetition penalty and control/EOS suppression
/// (`t_head_argmax.dxnn`), from either an existing compiled `.dxnn` file or quantized linear tensors.
/// When `valid_n` is smaller than the padded shard width, rows `valid_n..N` are masked with `-1e20`.
/// When `out_scale_path` is provided, folds per-output `scales.f32` `out_s` into `scale` and `bias`.
#[allow(clippy::too_many_arguments)]
pub fn head_argmax(
    from_dxnn: Option<&Path>,
    dir: Option<&Path>,
    inv: Option<f32>,
    off: f32,
    bits: Option<u8>,
    valid_n: Option<usize>,
    out_scale_path: Option<&Path>,
    talker_penalty: bool,
) -> Result<NpuGraph> {
    if talker_penalty {
        ensure!(valid_n.is_none(), "--valid-n is not supported with --talker-penalty");
    }
    let wbits = bits.unwrap_or(8);
    fn build(
        spec: LinearSpec,
        data: &LinearData<'_>,
        target_bits: u8,
        valid_n: Option<usize>,
        talker_penalty: bool,
    ) -> std::result::Result<NpuGraph, dxcc_target::TargetError> {
        if talker_penalty {
            m1a_graph::talker_head_argmax_graph(spec, data, target_bits)
        } else {
            m1a_graph::head_argmax_graph_masked(spec, data, target_bits, valid_n)
        }
    }
    match (from_dxnn, dir) {
        (Some(p), None) => {
            let mut d = Dxnn::read(p).with_context(|| format!("reading {}", p.display()))?;
            let gname = d.header["data"]["compiled_data"]["M1A_4K"]
                .as_object()
                .and_then(|g| g.keys().next().cloned())
                .context("missing M1A_4K graph entry")?;
            let orig_bits = dxcc_target::m1a_pack::tiles(&dxcc_command::decode(
                d.section(&["compiled_data", "M1A_4K", gname.as_str(), "rmap"]).context("missing rmap section")?,
            )?)
            .into_iter()
            .filter_map(|t| t.ok.then_some(t.bits).flatten())
            .min()
            .unwrap_or(8);
            if orig_bits < 8 {
                dxcc::unpack_file(&mut d)?;
            }
            let mut lin = dxcc::decode_linear(&M1a, &d)?;
            apply_out_scale(&mut lin.scale, &mut lin.bias, out_scale_path)?;
            let target_bits = bits.unwrap_or(orig_bits);
            let data = LinearData { q: &lin.q, scale: &lin.scale, bias: &lin.bias, inv: lin.inv, off: lin.off };
            Ok(build(LinearSpec { k: lin.spec.k, n: lin.spec.n, flat_input: true }, &data, target_bits, valid_n, talker_penalty)?)
        }
        (None, Some(dpath)) => {
            let inv = inv.context("--dir requires --inv")?;
            let mut matrix = Matrix::read(dpath, "")?;
            let mut bias = matrix.b.unwrap_or_else(|| vec![0.0; matrix.rows]);
            apply_out_scale(&mut matrix.s, &mut bias, out_scale_path)?;
            let data = LinearData { q: &matrix.q, scale: &matrix.s, bias: &bias, inv, off };
            Ok(build(LinearSpec { k: matrix.cols, n: matrix.rows, flat_input: true }, &data, wbits, valid_n, talker_penalty)?)
        }
        _ => bail!("provide exactly one of --from-dxnn or --dir"),
    }
}

/// Build an on-NPU `head_scale` normalization graph (`head_norm.dxnn`) from either a `.npy`
/// vector or raw `.f32` file (`pack/head_scale.f32`).
pub fn head_norm(scale_path: &Path, dim: Option<usize>) -> Result<NpuGraph> {
    let scale = read_f32_vector(scale_path, dim)?;
    Ok(m1a_graph::head_norm_graph(&scale)?)
}

/// Build a `[1, ch]` FP32 per-channel scale graph (`stage_att.dxnn`) with `scale` defaulting to all ones.
pub fn stage_scale(ch: Option<usize>, scale_path: Option<&Path>) -> Result<NpuGraph> {
    let scale = match scale_path {
        Some(p) => read_f32_vector(p, ch)?,
        None => vec![1.0f32; ch.context("provide --ch or --scale")?],
    };
    Ok(m1a_graph::stage_scale_graph(&scale)?)
}

/// Build a fused `[1, 2*D]` residual add + RMSNorm graph (`add_rmsnorm.dxnn`).
pub fn add_rmsnorm(d: usize, eps: f32, gamma_path: Option<&Path>, fast_rsqrt: bool) -> Result<NpuGraph> {
    let gamma = match gamma_path {
        Some(p) => read_f32_vector(p, Some(d))?,
        None => vec![1.0f32; d],
    };
    ensure!(gamma.len() == d, "gamma length {} != --d {d}", gamma.len());
    Ok(m1a_graph::add_rmsnorm_graph(&gamma, eps, fast_rsqrt)?)
}

pub fn tts_codes(dir: &Path, profile: &str) -> Result<()> {
    use m1a_graph::device_core::tts;
    std::fs::create_dir_all(dir)?;
    write_decoder("tts_mark_v1", tts::mark()?, &dir.join("mark.dxnn"), profile)?;
    write_decoder("tts_code_v1", tts::code()?, &dir.join("code.dxnn"), profile)
}

pub fn vla_flow(affine: &Path, dir: &Path, profile: &str) -> Result<()> {
    use m1a_graph::device_core::flow;
    let values = read_f32_vector(affine, Some(12))?;
    std::fs::create_dir_all(dir)?;
    for (name, graph) in [("join", flow::join()?), ("update", flow::update()?), ("actions", flow::actions(&values)?)] {
        write_decoder(&format!("smolvla_{name}_v1"), graph, &dir.join(format!("{name}.dxnn")), profile)?;
    }
    Ok(())
}

pub fn ling_mla(src: &Path, dir: &Path, profile: &str) -> Result<()> {
    use m1a_graph::device_core::mla;
    let read = |name: &str| read_f32_vector(&src.join(name), None);
    let prepare = mla::prepare(&read("q_a_norm.f32")?, &read("kv_a_norm.f32")?)?;
    let attend = mla::attend(&read("wuv.f32")?)?;
    std::fs::create_dir_all(dir)?;
    for (name, graph) in [("prepare", prepare), ("attend", attend)] {
        write_decoder(&format!("ling_mla_{name}_v1"), graph, &dir.join(format!("{name}.dxnn")), profile)?;
    }
    Ok(())
}

pub fn ling_kda(dir: &Path) -> Result<NpuGraph> {
    let read = |name: &str| read_f32_vector(&dir.join(name), None);
    Ok(m1a_graph::device_core::kda::mixer(&read("conv.f32")?, &read("A_log.f32")?, &read("dt_bias.f32")?, &read("o_norm.f32")?)?)
}

fn read_f32_vector(path: &Path, expected_len: Option<usize>) -> Result<Vec<f32>> {
    let v = if path.extension().and_then(|e| e.to_str()) == Some("npy") {
        let a = npy::read(path)?;
        ensure!(a.shape.len() == 1, "expected 1D array in {}, got {:?}", path.display(), a.shape);
        a.data
    } else {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(raw.len().is_multiple_of(4), "{} byte length {} is not a multiple of 4", path.display(), raw.len());
        raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    if let Some(n) = expected_len {
        ensure!(v.len() == n, "{} has {} floats, expected {n}", path.display(), v.len());
    }
    Ok(v)
}

/// Emit the three openpilot-DEEPX pre/post-processing graphs (`driving_prep.dxnn`,
/// `monitoring_prep.dxnn`, and `monitoring_sigmoid.dxnn`) into `out_dir`.
pub fn openpilot(out_dir: &Path, profile: &str) -> Result<()> {
    std::fs::create_dir_all(out_dir).with_context(|| format!("create {}", out_dir.display()))?;
    let specs: [(&str, &str, &str, &str, NpuGraph); 3] = [
        ("driving_prep", "driving_prep.dxnn", "imgs_u8", "imgs", m1a_graph::openpilot_driving_prep_graph()?),
        ("monitoring_prep", "monitoring_prep.dxnn", "input_img", "img_s2d", m1a_graph::openpilot_monitoring_prep_graph()?),
        ("monitoring_sigmoid", "monitoring_sigmoid.dxnn", "outputs", "decoded", m1a_graph::openpilot_monitoring_sigmoid_graph()?),
    ];
    for (name, file, in_name, out_name, g) in specs {
        let arena = g.memory.iter().find(|r| r.name == "OUTPUT").context("missing OUTPUT")?.size;
        let (commands, layers, weight_bytes) = (g.commands, g.layers, g.weight.len());
        let path = out_dir.join(file);
        write_named(name, g, in_name, out_name, &path, profile)?;
        println!("{}: commands={commands} layers={layers} weight_bytes={weight_bytes} arena_bytes={arena}", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dxcc_sim::Graph;

    #[test]
    fn decode_linear_preserves_nchw_io() {
        let emit = |nchw| {
            let matrix = Matrix {
                rows: 96,
                cols: 64,
                q: (0..96 * 64).map(|i| ((i / 3 + i / 64) % 11) as i8 - 5).collect(),
                s: vec![0.125; 96],
                b: Some(vec![0.25; 96]),
            };
            let file = emit_decode_linear(matrix, "projection".into(), 8., 0., nchw, "own").unwrap();
            Graph::from_dxnn(&file).unwrap()
        };
        let nchw = emit(true);
        let flat = emit(false);
        assert_eq!(nchw.input_shape(), [1, 64, 1, 1]);
        assert_eq!(nchw.output_shape(), [1, 96, 1, 1]);
        assert_eq!(flat.input_shape(), [1, 64]);
        assert_eq!(flat.output_shape(), [1, 96]);
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.) / 8.).collect();
        assert_eq!(nchw.run(&x).unwrap(), flat.run(&x).unwrap());
    }

    #[test]
    fn moe_router_and_combine_assemble_and_simulate() {
        use dxcc_target::m1a_route::{COMBINE_INPUT, EXPERTS, HIDDEN};
        let dir = std::env::temp_dir().join(format!("dxcc-moe-route-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gate_p = dir.join("gate.npy");
        let bias_p = dir.join("bias.npy");
        let router_p = dir.join("router.dxnn");
        let combine_p = dir.join("combine.dxnn");

        npy::write_f32(&gate_p, &[EXPERTS, HIDDEN], &vec![0.01f32; EXPERTS * HIDDEN]).unwrap();
        npy::write_f32(&bias_p, &[EXPERTS], &[0.0f32; EXPERTS]).unwrap();

        let gr = moe_router(&gate_p, &bias_p, 2.5, false, false).unwrap();
        write("moe_router", gr, &router_p, "own").unwrap();
        let sim_r = Graph::read(&router_p).unwrap();
        assert_eq!(sim_r.input_shape(), [1, HIDDEN]);
        assert_eq!(sim_r.output_shape(), [1, EXPERTS]);
        let w = sim_r.run(&[0.0f32; HIDDEN]).unwrap();
        assert_eq!(w.iter().filter(|&&v| v != 0.0).count(), dxcc_target::m1a_route::TOP_K);

        let gc = moe_combine(false).unwrap();
        write("moe_combine", gc, &combine_p, "own").unwrap();
        let sim_c = Graph::read(&combine_p).unwrap();
        assert_eq!(sim_c.input_shape(), [1, COMBINE_INPUT]);
        assert_eq!(sim_c.output_shape(), [1, HIDDEN]);
        let y = sim_c.run(&vec![0.0f32; COMBINE_INPUT]).unwrap();
        assert_eq!(y, vec![0.0f32; HIDDEN]);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resident_qk_norm_rotary_and_shard_winner_simulate() {
        let dir = std::env::temp_dir().join(format!("dxcc-qknorm-rot-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Fused Q/K norm + half-pair RoPE (16 Q heads, 8 K heads, D = 128).
        let (heads, kv_heads, head_dim, eps) = (16usize, 8usize, 128usize, 1e-6f32);
        let qn: Vec<f32> = (0..head_dim).map(|i| 0.75 + (i % 7) as f32 * 0.1).collect();
        let kn: Vec<f32> = (0..head_dim).map(|i| 0.85 + (i % 5) as f32 * 0.1).collect();
        let g = dxcc_target::m1a_graph::device_core::qk_norm_rotary_graph(heads, kv_heads, head_dim, &qn, &kn, eps, false).unwrap();
        let p_qk = dir.join("qk_norm_rotary.dxnn");
        write("resident_qk_norm_rotary_v1", g, &p_qk, "own").unwrap();
        let sim_qk = Graph::read(&p_qk).unwrap();
        let total = heads + kv_heads;
        let half = head_dim / 2;
        let mut inp = vec![0.0f32; (total + 1) * head_dim];
        for h in 0..total {
            for d in 0..head_dim {
                inp[h * head_dim + d] = (((h * 37 + d * 19) % 113) as f32 - 56.0) / 32.0;
            }
        }
        let pos = 17.0f64;
        let theta = 5_000_000.0f64;
        for i in 0..half {
            let angle = pos * theta.powf(-2.0 * (i as f64) / (head_dim as f64));
            inp[total * head_dim + i] = angle.cos() as f32;
            inp[total * head_dim + half + i] = angle.sin() as f32;
        }
        let actual = sim_qk.run(&inp).unwrap();
        assert_eq!(actual.len(), total * head_dim);
        for h in 0..total {
            let x = &inp[h * head_dim..(h + 1) * head_dim];
            let gamma = if h < heads { &qn } else { &kn };
            let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / head_dim as f64;
            let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            let normed: Vec<f64> = x.iter().zip(gamma).map(|(&v, &g)| f64::from(v) * inv * f64::from(g)).collect();
            for i in 0..half {
                let c = f64::from(inp[total * head_dim + i]);
                let s = f64::from(inp[total * head_dim + half + i]);
                let (a, b) = (normed[i], normed[i + half]);
                let exp0 = a * c - b * s;
                let exp1 = b * c + a * s;
                let act0 = f64::from(actual[h * head_dim + i]);
                let act1 = f64::from(actual[h * head_dim + i + half]);
                assert!((act0 - exp0).abs() < 2e-3, "head {h} lane {i}: actual={act0} expected={exp0}");
                assert!((act1 - exp1).abs() < 2e-3, "head {h} lane {}: actual={act1} expected={exp1}", i + half);
            }
        }

        // 2. Cross-shard winner over 19 head_argmax rows (including lower-shard tie breaking).
        let shards = 19usize;
        let sw = dxcc_target::m1a_graph::step_a::shard_winner_graph(shards).unwrap();
        let p_sw = dir.join("shard_winner.dxnn");
        write("resident_shard_winner_v1", sw, &p_sw, "own").unwrap();
        let sim_sw = Graph::read(&p_sw).unwrap();
        let mut rows = vec![0.0f32; shards * 64];
        for s in 0..shards {
            rows[s * 64] = (s as f32) * 0.25 - 2.0;
            rows[s * 64 + 16] = (1000 + s * 17) as f32;
        }
        // Tie at shards 7 and 14: lowest shard (7) must win.
        rows[7 * 64] = 9.5;
        rows[7 * 64 + 16] = 4321.0;
        rows[14 * 64] = 9.5;
        rows[14 * 64 + 16] = 1234.0;
        let out = sim_sw.run(&rows).unwrap();
        assert_eq!(out[0], 0.0);
        assert_eq!(out[16], 7.0);
        assert_eq!(out[32], 4321.0);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
