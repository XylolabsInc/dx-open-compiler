// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Read prequantized decoder tensors and wrap the resulting flat M1A graph.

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
    let prof = Profile::by_name(profile).with_context(|| format!("unknown profile {profile}"))?;
    let logical = |t: &dxcc_target::TensorLayout| match (&t.transpose, t.shape_encoded.as_slice()) {
        (Some(_), [n, h, w, c]) => vec![*n, *c, *h, *w],
        _ => t.shape_encoded.clone(),
    };
    let meta = LayerMeta {
        input_name: "x".into(),
        output_name: "y".into(),
        input_shape: logical(&g.input),
        output_shape: logical(&g.output),
        op_type: if g.input.transpose.is_some() { "Conv" } else { "Gemm" }.into(),
        node_name: name.into(),
        node_inputs: vec!["x".into()],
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
    if cfg.flag("fused_head")? {
        ensure!(stop == MegaStage::Out, "--until is not supported with fused_head");
        let fg = final_gamma.as_deref().context("fused_head requires final_norm_gamma.npy")?;
        let hm = Matrix::read(dir, "_head")?;
        let inv_h = cfg.num("inv_head", Some(1.))?;
        return Ok(m1a_graph::mega_head(&m, fg, hm.projection(inv_h, 0.))?);
    }
    Ok(m1a_graph::mega_until(&m, stop)?)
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
}
