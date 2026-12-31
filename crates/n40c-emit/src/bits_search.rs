// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Budgeted mixed-precision search (`n40c compile-llm --bits-search-budget`): one weight width
//! per projection that minimizes the summed sensitivity under a budget of NPU weight bytes,
//! written as a `--bits-map` document.
//!
//! Sensitivity comes from a proxy or from an external table. The proxy quantizes each
//! projection at each candidate width with the configured method (and `--imatrix`, if given)
//! and measures the relative output error `tr(dW H dW^T) / tr(W H W^T)`, where `H` is the
//! second moment of the calibration inputs (in the rotated, SmoothQuant-folded basis the
//! quantizer sees) plus the imatrix prior that GPTQ adds. The ratio does not depend on the scale
//! of `W` or of the inputs, so projections of different shapes and positions compare on one
//! axis: the share of the projection's output energy that quantization noise replaces. Without
//! calibration inputs `H` is the diagonal of the imatrix, and without either it is the identity.
//! An external table (`{layer, role, bits, kl}` rows) or the degrade-one `dKL` probe block of a
//! llama.cpp imatrix replaces the proxy. The choice solves the multiple-choice knapsack by
//! dynamic programming over a byte grid ([`solve_bits_budget`]).

use std::collections::BTreeMap;

use n40c_quant::QuantizedWeight;
use n40c_quant::imatrix::{Imatrix, ImatrixProbe, parse_llama_cpp_name};
use rayon::prelude::*;
use serde::Deserialize;

use crate::llm::{
    CompileLlmOptions, ImatrixColumns, LlamaCalibData, LlamaWeightSource, ProjImatrix,
    fwht_blocks_inplace, parse_proj_spec, proj_input_group, quantize_projection,
    resolve_imatrix_columns,
};
use crate::{EmitError, Result};

/// Calibration rows the proxy measures the output error over (an even stride through them).
const PROXY_ROWS: usize = 256;

/// One projection the search gives a width.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchProjection {
    /// Layer index (`None` for `lm_head`).
    pub layer: Option<usize>,
    /// Compile role (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, ..., `lm_head`).
    pub role: String,
    /// Weights in the projection (`oc * ic`).
    pub params: u64,
    /// Candidate widths with their sensitivity (lower is better), widths ascending.
    pub candidates: Vec<(u8, f64)>,
}

/// NPU weight bytes of `params` weights at `bits` (W8 1 B, W6 0.75 B, W4 0.5 B, W2 0.25 B).
pub fn weight_bytes(params: u64, bits: u8) -> f64 {
    params as f64 * f64::from(bits) / 8.0
}

/// Width per projection and the totals of a search.
#[derive(Debug, Clone, PartialEq)]
pub struct BitsChoice {
    /// Width of each projection, in the order of the input.
    pub widths: Vec<u8>,
    /// NPU weight bytes of the choice.
    pub bytes: f64,
    /// Summed sensitivity of the choice.
    pub objective: f64,
    /// Byte grid of the exact search (item sizes round up to it when it is coarser than their
    /// common divisor).
    pub grid_bytes: f64,
}

/// Most cells of the byte grid [`solve_bits_budget`] searches (the table of choices takes one
/// byte per projection and cell); a coarser grid rounds item sizes up, so the choice stays
/// within the budget.
pub const BITS_SEARCH_MAX_CELLS: u64 = 1 << 18;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Pick one candidate per projection minimizing the summed sensitivity with total weight bytes
/// at most `budget_bytes` (a multiple-choice knapsack). Dynamic programming over a byte grid
/// finds the exact optimum when the grid is the common divisor of all item sizes (every
/// `64 x 64`-tiled projection gives 1,024 B or more) and has at most
/// [`BITS_SEARCH_MAX_CELLS`] cells; a coarser grid rounds sizes up. A greedy fill then spends
/// what the rounding left with the upgrade that buys the most sensitivity per byte. Ties go to
/// the wider width. Deterministic for a given input.
pub fn solve_bits_budget(projs: &[SearchProjection], budget_bytes: f64) -> Result<BitsChoice> {
    solve_bits_budget_cells(projs, budget_bytes, BITS_SEARCH_MAX_CELLS)
}

fn solve_bits_budget_cells(
    projs: &[SearchProjection],
    budget_bytes: f64,
    max_cells: u64,
) -> Result<BitsChoice> {
    if let Some(p) = projs.iter().find(|p| p.candidates.is_empty()) {
        return Err(EmitError::Other(format!(
            "bits search: {} has no candidate width",
            describe(p)
        )));
    }
    if let Some(p) = projs
        .iter()
        .find(|p| p.candidates.iter().any(|c| !c.1.is_finite()))
    {
        return Err(EmitError::Other(format!(
            "bits search: {} has a sensitivity that is not finite: {:?}",
            describe(p),
            p.candidates
        )));
    }
    // Sizes in eighths of a byte (params * bits) keep the arithmetic exact.
    let units: Vec<Vec<u64>> = projs
        .iter()
        .map(|p| {
            p.candidates
                .iter()
                .map(|&(bits, _)| p.params * u64::from(bits))
                .collect()
        })
        .collect();
    let budget = (budget_bytes * 8.0 + 1e-6).floor().max(0.0) as u64;
    let min_units: u64 = units
        .iter()
        .map(|u| u.iter().copied().min().unwrap_or(0))
        .sum();
    if min_units > budget {
        return Err(EmitError::Other(format!(
            "bits search: the budget of {budget_bytes:.0} B is below {:.0} B, the narrowest candidate of every projection",
            min_units as f64 / 8.0
        )));
    }
    let max_units: u64 = units
        .iter()
        .map(|u| u.iter().copied().max().unwrap_or(0))
        .sum();
    let g = units.iter().flatten().fold(0u64, |a, &b| gcd(a, b)).max(1);
    let cells = budget.min(max_units) / g;
    let grid = g * cells.div_ceil(max_cells).max(1);
    let cap = (budget.min(max_units) / grid) as usize;
    let cost: Vec<Vec<usize>> = units
        .iter()
        .map(|u| u.iter().map(|&x| x.div_ceil(grid) as usize).collect())
        .collect();

    // dp[b]: least summed sensitivity of the projections so far within b cells.
    let n = projs.len();
    let mut dp = vec![0.0f64; cap + 1];
    let mut choice = vec![u8::MAX; n * (cap + 1)];
    let mut next = vec![f64::INFINITY; cap + 1];
    for (i, p) in projs.iter().enumerate() {
        next.fill(f64::INFINITY);
        let row = &mut choice[i * (cap + 1)..(i + 1) * (cap + 1)];
        // Widest first, so a tie keeps the wider width.
        for c in (0..p.candidates.len()).rev() {
            let (w, s) = (cost[i][c], p.candidates[c].1);
            for b in w..=cap {
                let v = dp[b - w] + s;
                if v < next[b] {
                    next[b] = v;
                    row[b] = c as u8;
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    let mut sel = vec![0usize; n];
    if dp[cap].is_finite() {
        let mut b = cap;
        for i in (0..n).rev() {
            let c = choice[i * (cap + 1) + b] as usize;
            sel[i] = c;
            b -= cost[i][c];
        }
    } else {
        // Rounded sizes do not fit the grid: start from the narrowest widths, which fit.
        for (s, u) in sel.iter_mut().zip(&units) {
            *s = (0..u.len()).min_by_key(|&c| u[c]).unwrap_or(0);
        }
    }

    // Greedy fill with exact sizes.
    loop {
        let used: u64 = sel.iter().zip(&units).map(|(&c, u)| u[c]).sum();
        let mut best: Option<(usize, usize, f64)> = None;
        for (i, p) in projs.iter().enumerate() {
            let (cur_u, cur_s) = (units[i][sel[i]], p.candidates[sel[i]].1);
            for (c, &(_, s)) in p.candidates.iter().enumerate() {
                let du = units[i][c];
                if du > cur_u && used - cur_u + du <= budget && s < cur_s {
                    let gain = (cur_s - s) / (du - cur_u) as f64;
                    if best.is_none_or(|(_, _, g)| gain > g) {
                        best = Some((i, c, gain));
                    }
                }
            }
        }
        match best {
            Some((i, c, _)) => sel[i] = c,
            None => break,
        }
    }

    Ok(BitsChoice {
        widths: sel
            .iter()
            .zip(projs)
            .map(|(&c, p)| p.candidates[c].0)
            .collect(),
        bytes: sel.iter().zip(&units).map(|(&c, u)| u[c]).sum::<u64>() as f64 / 8.0,
        objective: sel.iter().zip(projs).map(|(&c, p)| p.candidates[c].1).sum(),
        grid_bytes: grid as f64 / 8.0,
    })
}

fn describe(p: &SearchProjection) -> String {
    match p.layer {
        Some(l) => format!("layer {l} {}", p.role),
        None => p.role.clone(),
    }
}

/// `--bits-map` document of a choice: one rule per role and width with its layers ascending and
/// comma-separated, rules sorted by role then width, and the `lm_head` rule last.
pub fn bits_map_json(projs: &[SearchProjection], widths: &[u8]) -> String {
    let mut groups: BTreeMap<(&str, u8), Vec<usize>> = BTreeMap::new();
    let mut head: Option<u8> = None;
    for (p, &w) in projs.iter().zip(widths) {
        match p.layer {
            Some(l) => groups.entry((p.role.as_str(), w)).or_default().push(l),
            None => head = Some(w),
        }
    }
    let mut rules: Vec<String> = groups
        .into_iter()
        .map(|((role, bits), mut layers)| {
            layers.sort_unstable();
            let layers: Vec<String> = layers.iter().map(usize::to_string).collect();
            format!(
                r#"  {{"layers": "{}", "role": "{role}", "bits": {bits}}}"#,
                layers.join(",")
            )
        })
        .collect();
    if let Some(bits) = head {
        rules.push(format!(
            r#"  {{"layers": "*", "role": "lm_head", "bits": {bits}}}"#
        ));
    }
    format!("{{\"rules\": [\n{}\n]}}\n", rules.join(",\n"))
}

/// One row of an external sensitivity table.
#[derive(Debug, Clone, PartialEq)]
pub struct SensitivityRow {
    /// Layer index (`None` for `lm_head`).
    pub layer: Option<usize>,
    /// Canonical role name (aliases such as `qkv` or `gate_up` are accepted on input).
    pub role: String,
    /// Width.
    pub bits: u8,
    /// Sensitivity, typically the mean KL divergence the width adds.
    pub kl: f64,
}

/// External sensitivity that replaces the proxy (`--bits-search-sensitivity`).
#[derive(Debug, Clone, PartialEq)]
pub enum ExternalSensitivity {
    /// `{layer, role, bits, kl}` rows.
    Table(Vec<SensitivityRow>),
    /// Degrade-one `dKL` rows of a llama.cpp imatrix GGUF.
    Probe(Vec<ImatrixProbe>),
}

impl ExternalSensitivity {
    /// Parse a GGUF imatrix with a probe block, or a JSON array (or `{"rows": [...]}`) of
    /// `{"layer": 3, "role": "qkv_proj", "bits": 6, "kl": 0.0012}` rows; `layer` is `-1`, `null`
    /// or absent for `lm_head`.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.starts_with(b"GGUF") {
            let imx = Imatrix::parse(bytes)
                .map_err(|e| EmitError::Other(format!("--bits-search-sensitivity: {e}")))?;
            if imx.probes.is_empty() {
                return Err(EmitError::Other(
                    "--bits-search-sensitivity: the imatrix has no imatrix.probe block (llama-imatrix --dkl-probe)".into(),
                ));
            }
            if let Some(p) = imx.probes.iter().find(|p| !p.dkl.is_finite()) {
                return Err(EmitError::Other(format!(
                    "--bits-search-sensitivity: probe dKL {} of {} is not finite",
                    p.dkl, p.tensor
                )));
            }
            return Ok(Self::Probe(imx.probes));
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawRow {
            #[serde(default)]
            layer: Option<i64>,
            role: String,
            bits: u8,
            kl: f64,
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum RawTable {
            Rows(Vec<RawRow>),
            Wrapped { rows: Vec<RawRow> },
        }
        let raw: RawTable = serde_json::from_slice(bytes)
            .map_err(|e| EmitError::Other(format!("--bits-search-sensitivity JSON: {e}")))?;
        let rows = match raw {
            RawTable::Rows(r) | RawTable::Wrapped { rows: r } => r,
        };
        let mut out = Vec::with_capacity(rows.len());
        for (i, r) in rows.into_iter().enumerate() {
            let bad =
                |msg: String| EmitError::Other(format!("--bits-search-sensitivity row {i}: {msg}"));
            let roles = parse_proj_spec(&r.role).map_err(|e| bad(e.to_string()))?;
            let [role] = roles
                .into_iter()
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| bad(format!("role must name one projection, got {:?}", r.role)))?;
            if !matches!(r.bits, 2 | 4 | 6 | 8) {
                return Err(bad(format!("bits {} is not 2, 4, 6 or 8", r.bits)));
            }
            if !r.kl.is_finite() {
                return Err(bad(format!("kl {} is not finite", r.kl)));
            }
            let layer = match (role.as_str(), r.layer) {
                ("lm_head", _) => None,
                (_, Some(l)) if l >= 0 => Some(l as usize),
                _ => return Err(bad(format!("{role} needs a layer index"))),
            };
            out.push(SensitivityRow {
                layer,
                role,
                bits: r.bits,
                kl: r.kl,
            });
        }
        Ok(Self::Table(out))
    }
}

/// Nominal bits of a llama.cpp quantization type name (`q2_K` 2, `iq3_xxs` 3, `q8_0` 8,
/// `f16` 16).
fn llama_cpp_type_bits(kind: &str) -> Option<u8> {
    let k = kind.to_ascii_lowercase();
    let digits = k
        .strip_prefix("iq")
        .or_else(|| k.strip_prefix("tq"))
        .or_else(|| k.strip_prefix('q'))
        .or_else(|| k.strip_prefix("bf"))
        .or_else(|| k.strip_prefix('f'))?;
    let n: String = digits.chars().take_while(char::is_ascii_digit).collect();
    n.parse().ok()
}

/// Members of a fused role whose sensitivities add for the fused projection.
fn role_members(role: &str) -> &'static [&'static str] {
    match role {
        "qkv_proj" => &["q_proj", "k_proj", "v_proj"],
        "qk_proj" => &["q_proj", "k_proj"],
        "gate_up_proj" => &["gate_proj", "up_proj"],
        "gdn_in_proj" => &["gdn_qkv_proj", "gdn_z_proj"],
        _ => &[],
    }
}

/// Compile role of a llama.cpp tensor name (`blk.{l}.attn_q.weight` is `q_proj` of layer `l`).
fn probe_role(name: &str) -> Option<(Option<usize>, &'static str)> {
    use n40c_quant::imatrix::ImatrixInput as I;
    let (input, rank) = parse_llama_cpp_name(name)?;
    Some(match input {
        I::Qkv(l) => (Some(l), ["q_proj", "k_proj", "v_proj"][rank]),
        I::AttnOut(l) => (Some(l), "o_proj"),
        I::GateUp(l) => (Some(l), ["gate_proj", "up_proj"][rank]),
        I::Down(l) => (Some(l), "down_proj"),
        I::LmHead => (None, "lm_head"),
    })
}

/// Probe `(dKL, nominal bits)` rows per `(layer, role)`.
type ProbeRows = BTreeMap<(Option<usize>, String), Vec<(f64, u8)>>;

/// Candidates from external sensitivity: a table row or the sum over a fused role's members
/// (degrade-one effects taken as additive); probe `dKL` scaled by `4^(b_probe - b)` (quantization
/// noise power falls by 4 per bit), averaged over the rows of one tensor. The widest allowed width defaults to sensitivity `0`; other
/// widths without data are dropped, so a projection without data keeps the widest width.
/// Returns the number of projections that had no data.
pub fn apply_external_sensitivity(
    projs: &mut [SearchProjection],
    allowed: &[Vec<u8>],
    ext: &ExternalSensitivity,
) -> Result<usize> {
    let mut table: BTreeMap<(Option<usize>, String, u8), f64> = BTreeMap::new();
    let mut probes: ProbeRows = BTreeMap::new();
    match ext {
        ExternalSensitivity::Table(rows) => {
            for r in rows {
                table.insert((r.layer, r.role.clone(), r.bits), r.kl.max(0.0));
            }
        }
        ExternalSensitivity::Probe(rows) => {
            for r in rows {
                let Some((layer, role)) = probe_role(&r.tensor) else {
                    continue;
                };
                let bits = llama_cpp_type_bits(&r.kind).ok_or_else(|| {
                    EmitError::Other(format!(
                        "--bits-search-sensitivity: unknown probe type {:?} for {}",
                        r.kind, r.tensor
                    ))
                })?;
                probes
                    .entry((layer, role.to_string()))
                    .or_default()
                    .push((r.dkl.max(0.0), bits));
            }
        }
    }
    let lookup = |layer: Option<usize>, role: &str, bits: u8| -> Option<f64> {
        match ext {
            ExternalSensitivity::Table(_) => table.get(&(layer, role.to_string(), bits)).copied(),
            // Rows of one tensor at several types each estimate it: take their mean.
            ExternalSensitivity::Probe(_) => probes.get(&(layer, role.to_string())).map(|rows| {
                rows.iter()
                    .map(|&(dkl, b)| dkl * 4f64.powi(i32::from(b) - i32::from(bits)))
                    .sum::<f64>()
                    / rows.len() as f64
            }),
        }
    };
    let mut without_data = 0usize;
    for (p, widths) in projs.iter_mut().zip(allowed) {
        let Some(&top) = widths.iter().max() else {
            continue;
        };
        let mut cands = Vec::new();
        for &w in widths {
            let direct = lookup(p.layer, &p.role, w);
            let fused = || {
                let m = role_members(&p.role);
                if m.is_empty() {
                    return None;
                }
                m.iter().map(|r| lookup(p.layer, r, w)).sum::<Option<f64>>()
            };
            match direct.or_else(fused) {
                Some(s) => cands.push((w, s)),
                None if w == top => cands.push((w, 0.0)),
                None => {}
            }
        }
        if cands.len() == 1 && widths.len() > 1 {
            without_data += 1;
        }
        cands.sort_by_key(|c| c.0);
        p.candidates = cands;
    }
    Ok(without_data)
}

/// One projection of a Llama/Qwen compile: weight tensors stacked along the output axis.
pub(crate) struct ProjSpec {
    layer: Option<usize>,
    role: &'static str,
    proj_name: String,
    tensors: Vec<String>,
    oc: usize,
    ic: usize,
    /// Calibration input group (`calib_inputs`, `smooth_scales` key).
    group: String,
}

/// The projections `compile_llama_to_n40pack_calibrated` emits, in its order, with the tensor
/// keys it reads from `src`.
pub(crate) fn llama_projections(
    src: &dyn LlamaWeightSource,
    opts: &CompileLlmOptions,
    n_layers: usize,
) -> Vec<ProjSpec> {
    let cfg = src.config();
    let mut out = Vec::new();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let h = cfg.hidden_size;
    for l in 0..n_layers {
        let key = |suffix: &str| cfg.tkey(&format!("layers.{l}.{suffix}.weight"));
        let mut push =
            |role: &'static str, tensors: Vec<String>, oc: usize, ic: usize, group: &str| {
                out.push(ProjSpec {
                    layer: Some(l),
                    role,
                    proj_name: format!("layer_{l:02}_{role}"),
                    tensors,
                    oc,
                    ic,
                    group: format!("layer_{l:02}_{group}"),
                });
            };
        if cfg.is_short_conv_layer(l) {
            push("conv_in_proj", vec![key("conv.in_proj")], 3 * h, h, "qkv");
            push("conv_out_proj", vec![key("conv.out_proj")], h, h, "o");
        } else if cfg.is_linear_attn_layer(l) {
            let (conv, val) = (cfg.gdn_qkv_dim(), cfg.gdn_val_dim());
            let (qkv, z) = (key("linear_attn.in_proj_qkv"), key("linear_attn.in_proj_z"));
            if opts.fuse_qkv_mlp {
                push("gdn_in_proj", vec![qkv, z], conv + val, h, "qkv");
            } else {
                push("gdn_qkv_proj", vec![qkv], conv, h, "qkv");
                push("gdn_z_proj", vec![z], val, h, "qkv");
            }
            push(
                "gdn_out_proj",
                vec![key("linear_attn.out_proj")],
                h,
                val,
                "o",
            );
        } else {
            let (q, k, v) = (
                key("self_attn.q_proj"),
                key("self_attn.k_proj"),
                key("self_attn.v_proj"),
            );
            let q_out = cfg.q_proj_out_dim();
            if opts.fuse_qkv_mlp {
                push("qkv_proj", vec![q, k, v], q_out + 2 * kv_dim, h, "qkv");
            } else {
                push("q_proj", vec![q], q_out, h, "qkv");
                push("k_proj", vec![k], kv_dim, h, "qkv");
                push("v_proj", vec![v], kv_dim, h, "qkv");
            }
            push("o_proj", vec![cfg.o_proj_key(src, l)], h, q_dim, "o");
        }
        let (g, u) = (cfg.mlp_gate_key(src, l), cfg.mlp_up_key(src, l));
        let inter = cfg.intermediate_size;
        if opts.fuse_qkv_mlp {
            push("gate_up_proj", vec![g, u], 2 * inter, h, "gu");
        } else {
            push("gate_proj", vec![g], inter, h, "gu");
            push("up_proj", vec![u], inter, h, "gu");
        }
        push(
            "down_proj",
            vec![cfg.mlp_down_key(src, l)],
            h,
            inter,
            "down",
        );
    }
    out.push(ProjSpec {
        layer: None,
        role: "lm_head",
        proj_name: "lm_head".to_string(),
        tensors: vec![if cfg.tie_word_embeddings {
            cfg.tkey("embed_tokens.weight")
        } else {
            "lm_head.weight".to_string()
        }],
        oc: cfg.vocab_size,
        ic: h,
        group: "lm_head".to_string(),
    });
    out
}

/// What [`search_llama_bits`] needs besides the compile options.
#[derive(Debug, Clone)]
pub struct BitsSearchOptions {
    /// Budget in bits per NPU weight, averaged over every projection including `lm_head`.
    pub budget_bpw: f64,
    /// Candidate widths (2, 4, 6, 8). 6 applies only to projections with 16-bit inputs.
    pub widths: Vec<u8>,
    /// External sensitivity; `None` = the proxy.
    pub sensitivity: Option<ExternalSensitivity>,
}

/// Result of [`search_llama_bits`].
#[derive(Debug, Clone)]
pub struct BitsSearchReport {
    /// Projections with their candidates.
    pub projections: Vec<SearchProjection>,
    /// The chosen widths and totals.
    pub choice: BitsChoice,
    /// Budget in bytes.
    pub budget_bytes: f64,
    /// All NPU weights.
    pub total_params: u64,
    /// Projections that dropped W6 because their inputs are 8-bit.
    pub w6_skipped: usize,
    /// Projections an external table or probe had no data for (kept at the widest width).
    pub without_data: usize,
    /// The `--bits-map` document.
    pub bits_map_json: String,
}

/// Search one width per projection of a Llama/Qwen compile under `search.budget_bpw`. The proxy
/// needs `calib` with `calib_inputs` (`collect_inputs = true`) or `opts.imatrix`; an external
/// table needs neither.
pub fn search_llama_bits(
    src: &dyn LlamaWeightSource,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    search: &BitsSearchOptions,
) -> Result<BitsSearchReport> {
    opts.reject_prefill_rows("--bits-search-budget")?;
    let cfg = src.config();
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    if search.widths.is_empty() || search.widths.iter().any(|w| !matches!(w, 2 | 4 | 6 | 8)) {
        return Err(EmitError::Other(format!(
            "--bits-search-widths {:?}: expected widths from 2, 4, 6 and 8",
            search.widths
        )));
    }
    if !search.budget_bpw.is_finite() || search.budget_bpw <= 0.0 {
        return Err(EmitError::Other(format!(
            "--bits-search-budget {} must be a positive number of bits per weight",
            search.budget_bpw
        )));
    }
    let specs = llama_projections(src, opts, n_layers);
    let mut w6_skipped = 0usize;
    let allowed: Vec<Vec<u8>> = specs
        .iter()
        .map(|s| {
            let a16 = opts.effective_act_bits_for(s.role).0 == 16;
            let mut ws: Vec<u8> = search
                .widths
                .iter()
                .copied()
                .filter(|&w| w != 6 || a16)
                .collect();
            if ws.len() < search.widths.len() {
                w6_skipped += 1;
            }
            ws.sort_unstable();
            ws.dedup();
            ws
        })
        .collect();
    if let Some((s, _)) = specs.iter().zip(&allowed).find(|(_, a)| a.is_empty()) {
        return Err(EmitError::Other(format!(
            "bits search: no allowed width for {} (W6 needs 16-bit inputs)",
            s.proj_name
        )));
    }
    let mut projections: Vec<SearchProjection> = specs
        .iter()
        .map(|s| SearchProjection {
            layer: s.layer,
            role: s.role.to_string(),
            params: (s.oc * s.ic) as u64,
            candidates: Vec::new(),
        })
        .collect();

    let mut without_data = 0usize;
    match &search.sensitivity {
        Some(ext) => {
            without_data = apply_external_sensitivity(&mut projections, &allowed, ext)?;
        }
        None => {
            let has_rows = calib.is_some_and(|c| !c.calib_inputs.is_empty());
            if !has_rows && opts.imatrix.is_none() {
                return Err(EmitError::Other(
                    "bits search: the proxy needs calibration tokens (--calib-tokens-file) or --imatrix; or give --bits-search-sensitivity".into(),
                ));
            }
            let imx_cols = match &opts.imatrix {
                Some(o) => Some(
                    resolve_imatrix_columns(cfg, n_layers, opts.hadamard_max_block, &o.imatrix)?.0,
                ),
                None => None,
            };
            for ((spec, proj), widths) in specs.iter().zip(projections.iter_mut()).zip(&allowed) {
                proj.candidates =
                    proxy_candidates(src, opts, calib, imx_cols.as_ref(), spec, widths)?;
            }
        }
    }

    let total_params: u64 = projections.iter().map(|p| p.params).sum();
    let budget_bytes = search.budget_bpw * total_params as f64 / 8.0;
    let choice = solve_bits_budget(&projections, budget_bytes)?;
    let bits_map_json = bits_map_json(&projections, &choice.widths);
    Ok(BitsSearchReport {
        projections,
        choice,
        budget_bytes,
        total_params,
        w6_skipped,
        without_data,
        bits_map_json,
    })
}

/// Proxy sensitivity of one projection at each width in `widths`.
fn proxy_candidates(
    src: &dyn LlamaWeightSource,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    imx_cols: Option<&BTreeMap<String, ImatrixColumns>>,
    spec: &ProjSpec,
    widths: &[u8],
) -> Result<Vec<(u8, f64)>> {
    let (oc, ic) = (spec.oc, spec.ic);
    let mut w = Vec::with_capacity(oc * ic);
    let mut rows_seen = 0usize;
    for name in &spec.tensors {
        let (shape, t) = src.read_tensor_f32(name)?;
        if shape.len() != 2 || shape[1] != ic {
            return Err(EmitError::Other(format!(
                "tensor '{name}' shape {shape:?} does not have {ic} input columns"
            )));
        }
        rows_seen += shape[0];
        w.extend_from_slice(&t);
    }
    if rows_seen != oc {
        return Err(EmitError::Other(format!(
            "{}: {rows_seen} output rows, expected {oc}",
            spec.proj_name
        )));
    }
    // The weights the compile quantizes: rotated, then SmoothQuant-folded.
    if opts.hadamard_max_block > 1 {
        w.par_chunks_mut(ic)
            .for_each(|row| fwht_blocks_inplace(row, opts.hadamard_max_block));
    }
    let smooth = calib
        .and_then(|c| c.smooth_scales.get(&spec.group))
        .map(Vec::as_slice)
        .filter(|s| s.len() == ic);
    if let Some(sv) = smooth
        && sv.iter().any(|&v| (v - 1.0).abs() > 1e-6)
    {
        w.par_chunks_mut(ic).for_each(|row| {
            for (x, &s) in row.iter_mut().zip(sv) {
                *x *= s;
            }
        });
    }
    let calib_acts = calib
        .and_then(|c| c.calib_inputs.get(&spec.group))
        .map(Vec::as_slice)
        .filter(|r| r.first().is_some_and(|x| x.len() == ic));
    let imx = proj_input_group(&spec.proj_name, spec.role)
        .and_then(|group| ProjImatrix::for_group(opts, imx_cols, calib, &group, ic));

    // H = (1/N) X^T X over an even stride of the folded calibration rows, plus the GPTQ prior.
    let rows: Vec<Vec<f32>> = calib_acts
        .map(|xs| {
            let stride = (xs.len() / PROXY_ROWS).max(1);
            xs.iter()
                .step_by(stride)
                .take(PROXY_ROWS)
                .map(|x| match smooth {
                    Some(sv) => x.iter().zip(sv).map(|(&v, &s)| v / s).collect(),
                    None => x.clone(),
                })
                .collect()
        })
        .unwrap_or_default();
    let fold = |d: &[f64]| -> Vec<f64> {
        match smooth {
            Some(sv) => d
                .iter()
                .zip(sv)
                .map(|(&v, &s)| v / (f64::from(s) * f64::from(s)))
                .collect(),
            None => d.to_vec(),
        }
    };
    let imx_folded = imx
        .as_ref()
        .and_then(ProjImatrix::rotated)
        .filter(|c| c.len() == ic)
        .map(fold);
    // The diagonal of the GPTQ prior, scaled as GPTQ scales it.
    let diag: Option<Vec<f64>> = if rows.is_empty() {
        imx_folded
    } else {
        imx.as_ref().and_then(|m| {
            let d = m.hessian_prior(ic, smooth)?.diag();
            let n = rows.len() as f64;
            let mut hd = vec![0.0f64; ic];
            for x in &rows {
                for (acc, &v) in hd.iter_mut().zip(x) {
                    *acc += f64::from(v) * f64::from(v) / n;
                }
            }
            let h_mean = hd.iter().sum::<f64>() / ic as f64;
            let d_mean = d.iter().sum::<f64>() / ic as f64;
            (d_mean > 0.0 && d_mean.is_finite()).then(|| {
                let scale = m.lambda * h_mean / d_mean;
                d.iter().map(|&v| v * scale).collect()
            })
        })
    };

    let qws: Vec<QuantizedWeight> = widths
        .iter()
        .map(|&bits| {
            quantize_projection(
                opts.weight_method,
                opts.w4_gptq_options(
                    ic,
                    calib_acts
                        .filter(|xs| xs.first().is_some_and(|row| row.len() == ic))
                        .map_or(0, <[Vec<f32>]>::len),
                ),
                &w,
                oc,
                ic,
                bits,
                smooth,
                calib_acts,
                imx.as_ref(),
            )
        })
        .collect();
    let (reference, errors) = output_errors(&w, oc, ic, &rows, diag.as_deref(), &qws);
    Ok(widths
        .iter()
        .zip(errors)
        .map(|(&bits, e)| (bits, if reference > 0.0 { e / reference } else { 0.0 }))
        .collect())
}

/// `tr(W H W^T)` and `tr(dW H dW^T)` per quantization, with `H = (1/N) sum_t x_t x_t^T +
/// diag(prior)`; the identity when there are neither rows nor a prior.
fn output_errors(
    w: &[f32],
    oc: usize,
    ic: usize,
    rows: &[Vec<f32>],
    prior: Option<&[f64]>,
    qws: &[QuantizedWeight],
) -> (f64, Vec<f64>) {
    let identity = vec![1.0f64; ic];
    let prior = match (prior, rows.is_empty()) {
        (Some(p), _) => Some(p),
        (None, true) => Some(identity.as_slice()),
        (None, false) => None,
    };
    let inv_n = if rows.is_empty() {
        0.0
    } else {
        1.0 / rows.len() as f64
    };
    let per_row: Vec<(f64, Vec<f64>)> = (0..oc)
        .into_par_iter()
        .map(|c| {
            let wc = &w[c * ic..(c + 1) * ic];
            let mut reference = 0.0f64;
            let mut errs = vec![0.0f64; qws.len()];
            for x in rows {
                let yr: f64 = wc
                    .iter()
                    .zip(x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                reference += yr * yr * inv_n;
                for (e, q) in errs.iter_mut().zip(qws) {
                    let qc = &q.qdata[c * ic..(c + 1) * ic];
                    let yq: f64 = qc
                        .iter()
                        .zip(x)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let d = yr - f64::from(q.scales[c]) * yq;
                    *e += d * d * inv_n;
                }
            }
            if let Some(p) = prior {
                for (j, (&wv, &pj)) in wc.iter().zip(p).enumerate() {
                    let wv = f64::from(wv);
                    reference += pj * wv * wv;
                    for (e, q) in errs.iter_mut().zip(qws) {
                        let d = wv - f64::from(q.qdata[c * ic + j]) * f64::from(q.scales[c]);
                        *e += pj * d * d;
                    }
                }
            }
            (reference, errs)
        })
        .collect();
    let mut reference = 0.0f64;
    let mut errs = vec![0.0f64; qws.len()];
    for (r, e) in per_row {
        reference += r;
        for (dst, v) in errs.iter_mut().zip(e) {
            *dst += v;
        }
    }
    (reference, errs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{LlamaConfig, SyntheticLlamaModel, calibrate_llama_smooth_fp32_chunks_rot};
    use n40c_quant::WeightQuantMethod;
    use n40c_quant::imatrix::ImatrixInput;
    use n40c_target::{Npu40GemmIsaKnobs, CoreMode};

    fn proj(layer: Option<usize>, role: &str, params: u64, c: &[(u8, f64)]) -> SearchProjection {
        SearchProjection {
            layer,
            role: role.to_string(),
            params,
            candidates: c.to_vec(),
        }
    }

    /// Exhaustive optimum for small cases.
    fn brute(projs: &[SearchProjection], budget: f64) -> f64 {
        let mut best = f64::INFINITY;
        let n = projs.len();
        let mut idx = vec![0usize; n];
        loop {
            let bytes: f64 = (0..n)
                .map(|i| weight_bytes(projs[i].params, projs[i].candidates[idx[i]].0))
                .sum();
            if bytes <= budget + 1e-9 {
                let s: f64 = (0..n).map(|i| projs[i].candidates[idx[i]].1).sum();
                best = best.min(s);
            }
            let mut k = 0;
            loop {
                if k == n {
                    return best;
                }
                idx[k] += 1;
                if idx[k] < projs[k].candidates.len() {
                    break;
                }
                idx[k] = 0;
                k += 1;
            }
        }
    }

    #[test]
    fn knapsack_meets_the_budget_and_matches_the_exhaustive_optimum_on_a_toy_table() {
        let projs = vec![
            proj(Some(0), "qkv_proj", 4096, &[(4, 0.30), (6, 0.05), (8, 0.0)]),
            proj(Some(0), "o_proj", 2048, &[(4, 0.10), (6, 0.02), (8, 0.0)]),
            proj(
                Some(0),
                "gate_up_proj",
                8192,
                &[(4, 0.20), (6, 0.03), (8, 0.0)],
            ),
            proj(
                Some(0),
                "down_proj",
                4096,
                &[(4, 0.60), (6, 0.08), (8, 0.0)],
            ),
            proj(Some(1), "qkv_proj", 4096, &[(4, 0.05), (6, 0.01), (8, 0.0)]),
            proj(
                Some(1),
                "down_proj",
                4096,
                &[(4, 0.15), (6, 0.04), (8, 0.0)],
            ),
            proj(None, "lm_head", 16384, &[(4, 0.90), (6, 0.10), (8, 0.0)]),
        ];
        let total: u64 = projs.iter().map(|p| p.params).sum();
        for bpw in [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0] {
            let budget = bpw * total as f64 / 8.0;
            let choice = solve_bits_budget(&projs, budget).unwrap();
            assert!(choice.bytes <= budget + 1e-6, "bpw {bpw}");
            let opt = brute(&projs, budget);
            assert!(
                (choice.objective - opt).abs() < 1e-12,
                "bpw {bpw}: {} vs optimum {opt}",
                choice.objective
            );
        }
        // Everything at W8 fits an 8-bit budget; nothing fits below 4 bits.
        let all8 = solve_bits_budget(&projs, total as f64).unwrap();
        assert!(all8.widths.iter().all(|&w| w == 8));
        assert_eq!(all8.objective, 0.0);
        assert!(solve_bits_budget(&projs, 3.9 * total as f64 / 8.0).is_err());
        // Deterministic.
        let a = solve_bits_budget(&projs, 5.5 * total as f64 / 8.0).unwrap();
        let b = solve_bits_budget(&projs, 5.5 * total as f64 / 8.0).unwrap();
        assert_eq!(a, b);
        // A coarse grid rounds sizes up: still within the budget, never better than the optimum.
        for bpw in [4.0, 5.0, 6.0, 7.0] {
            let budget = bpw * total as f64 / 8.0;
            let coarse = solve_bits_budget_cells(&projs, budget, 8).unwrap();
            assert!(coarse.grid_bytes > a.grid_bytes);
            assert!(coarse.bytes <= budget + 1e-6, "bpw {bpw}");
            assert!(
                coarse.objective >= brute(&projs, budget) - 1e-12,
                "bpw {bpw}"
            );
        }
    }

    #[test]
    fn bits_map_groups_rules_by_role_and_width_with_the_head_last() {
        let projs = vec![
            proj(Some(0), "qkv_proj", 1, &[]),
            proj(Some(0), "down_proj", 1, &[]),
            proj(Some(1), "qkv_proj", 1, &[]),
            proj(Some(1), "down_proj", 1, &[]),
            proj(Some(2), "qkv_proj", 1, &[]),
            proj(Some(2), "down_proj", 1, &[]),
            proj(None, "lm_head", 1, &[]),
        ];
        let json = bits_map_json(&projs, &[6, 8, 8, 6, 6, 6, 8]);
        assert_eq!(
            json,
            concat!(
                "{\"rules\": [\n",
                "  {\"layers\": \"1,2\", \"role\": \"down_proj\", \"bits\": 6},\n",
                "  {\"layers\": \"0\", \"role\": \"down_proj\", \"bits\": 8},\n",
                "  {\"layers\": \"0,2\", \"role\": \"qkv_proj\", \"bits\": 6},\n",
                "  {\"layers\": \"1\", \"role\": \"qkv_proj\", \"bits\": 8},\n",
                "  {\"layers\": \"*\", \"role\": \"lm_head\", \"bits\": 8}\n",
                "]}\n"
            )
        );
        let rules = crate::llm::parse_bits_map(&json, 3).unwrap();
        assert_eq!(rules.len(), 5);
    }

    #[test]
    fn external_tables_and_probes_set_the_candidates() {
        let table = br#"[
            {"layer": 0, "role": "qkv", "bits": 6, "kl": 0.002},
            {"layer": 0, "role": "qkv", "bits": 4, "kl": 0.02},
            {"layer": 0, "role": "down_proj", "bits": 6, "kl": -0.001},
            {"layer": -1, "role": "lm_head", "bits": 6, "kl": 0.01}
        ]"#;
        let ExternalSensitivity::Table(rows) = ExternalSensitivity::parse(table).unwrap() else {
            panic!("table");
        };
        assert_eq!(rows[0].role, "qkv_proj");
        assert_eq!(rows[3].layer, None);
        let wrapped = br#"{"rows": [{"role": "lm_head", "bits": 4, "kl": 0.5}]}"#;
        assert!(matches!(
            ExternalSensitivity::parse(wrapped).unwrap(),
            ExternalSensitivity::Table(r) if r.len() == 1
        ));
        for bad in [
            &br#"[{"layer": 0, "role": "qkv", "bits": 5, "kl": 0.1}]"#[..],
            br#"[{"role": "down_proj", "bits": 4, "kl": 0.1}]"#,
            br#"[{"layer": 0, "role": "nope", "bits": 4, "kl": 0.1}]"#,
            br#"[{"layer": 0, "role": "qkv", "bits": 4, "kl": 0.1, "x": 1}]"#,
        ] {
            assert!(ExternalSensitivity::parse(bad).is_err());
        }

        let mut projs = vec![
            proj(Some(0), "qkv_proj", 1, &[]),
            proj(Some(0), "down_proj", 1, &[]),
            proj(Some(1), "o_proj", 1, &[]),
            proj(None, "lm_head", 1, &[]),
        ];
        let allowed = vec![vec![4, 6, 8]; 4];
        let missing =
            apply_external_sensitivity(&mut projs, &allowed, &ExternalSensitivity::Table(rows))
                .unwrap();
        assert_eq!(projs[0].candidates, vec![(4, 0.02), (6, 0.002), (8, 0.0)]);
        // Negative kl clamps to 0; W4 without a row is no candidate.
        assert_eq!(projs[1].candidates, vec![(6, 0.0), (8, 0.0)]);
        assert_eq!(projs[2].candidates, vec![(8, 0.0)]);
        assert_eq!(projs[3].candidates, vec![(6, 0.01), (8, 0.0)]);
        assert_eq!(missing, 1);

        // Probe rows: dKL at q2_K scaled by 4^(2 - b); the fused qkv sums q, k and v.
        let probe = |t: &str, dkl: f64| ImatrixProbe {
            tensor: t.into(),
            kind: "q2_K".into(),
            dkl,
            dkl_se: 0.0,
            tokens: 10,
        };
        let ext = ExternalSensitivity::Probe(vec![
            probe("blk.0.attn_q.weight", 1.0),
            probe("blk.0.attn_k.weight", 2.0),
            probe("blk.0.attn_v.weight", 4.0),
            probe("output.weight", 16.0),
        ]);
        let mut projs = vec![
            proj(Some(0), "qkv_proj", 1, &[]),
            proj(Some(0), "down_proj", 1, &[]),
            proj(None, "lm_head", 1, &[]),
        ];
        let missing = apply_external_sensitivity(&mut projs, &vec![vec![4, 6]; 3], &ext).unwrap();
        assert_eq!(projs[0].candidates, vec![(4, 7.0 / 16.0), (6, 7.0 / 256.0)]);
        assert_eq!(projs[1].candidates, vec![(6, 0.0)]);
        assert_eq!(projs[2].candidates, vec![(4, 1.0), (6, 1.0 / 16.0)]);
        assert_eq!(missing, 1);
        // Two rows for one tensor (q2_K and q4_K) average instead of adding up.
        let mut q4 = probe("blk.0.ffn_down.weight", 0.5);
        q4.kind = "q4_K".into();
        let ext = ExternalSensitivity::Probe(vec![probe("blk.0.ffn_down.weight", 8.0), q4]);
        let mut projs = vec![proj(Some(0), "down_proj", 1, &[])];
        apply_external_sensitivity(&mut projs, &[vec![4]], &ext).unwrap();
        assert_eq!(projs[0].candidates, vec![(4, (0.5 + 0.5) / 2.0)]);
        let nan = proj(Some(0), "o_proj", 1, &[(4, f64::NAN), (8, 0.0)]);
        assert!(solve_bits_budget(&[nan], 1.0).is_err());
        assert_eq!(llama_cpp_type_bits("q2_K"), Some(2));
        assert_eq!(llama_cpp_type_bits("IQ3_XXS"), Some(3));
        assert_eq!(llama_cpp_type_bits("q8_0"), Some(8));
        assert_eq!(llama_cpp_type_bits("bf16"), Some(16));
        assert_eq!(llama_cpp_type_bits("mxfp4"), None);
    }

    #[test]
    fn search_covers_short_conv_layers_and_resolved_tensor_keys() {
        // LFM3-style hybrid: a ShortConv layer, then full and sliding attention layers.
        let cfg_json = r#"{
            "architectures": ["Lfm3ForCausalLM"],
            "model_type": "lfm3",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 512,
            "max_position_embeddings": 4096,
            "norm_eps": 1e-5,
            "conv_L_cache": 7,
            "sliding_window": 3,
            "use_sandwich_norm": true,
            "tie_word_embeddings": true,
            "layer_types": ["conv", "full_attention", "sliding_attention"]
        }"#;
        let cfg = LlamaConfig::from_hf_config_str(cfg_json, "lfm3-synth").unwrap();
        let model = SyntheticLlamaModel::generate(cfg.clone(), 0x1F30);
        let toks: Vec<usize> = (0..24).map(|i| (i * 31 + 1) % cfg.vocab_size).collect();
        let (_, calib) = calibrate_llama_smooth_fp32_chunks_rot(
            &model,
            &[toks.as_slice()],
            None,
            0.0,
            8,
            true,
            0,
        )
        .unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            fuse_qkv_mlp: true,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let search = BitsSearchOptions {
            budget_bpw: 7.0,
            widths: vec![8, 6],
            sensitivity: None,
        };
        let rep = search_llama_bits(&model, &opts, Some(&calib), &search).unwrap();
        let roles: Vec<&str> = rep.projections.iter().map(|p| p.role.as_str()).collect();
        assert_eq!(
            &roles[..5],
            &[
                "conv_in_proj",
                "conv_out_proj",
                "gate_up_proj",
                "down_proj",
                "qkv_proj"
            ]
        );
        assert_eq!(rep.projections.len(), 3 * 2 + 3 * 2 + 1);
        let rules = crate::llm::parse_bits_map(&rep.bits_map_json, 3).unwrap();
        let with_map = CompileLlmOptions {
            bits_map: rules,
            ..opts
        };
        for (p, &w) in rep.projections.iter().zip(&rep.choice.widths) {
            assert_eq!(
                with_map.effective_bits_for(p.layer, &p.role),
                w,
                "{}",
                describe(p)
            );
        }
        // The ShortConv layer has no imatrix inputs for its mixer, only for its MLP.
        let inputs = crate::llm::imatrix_inputs(&cfg, 3);
        assert!(!inputs.iter().any(|(i, _)| *i == ImatrixInput::Qkv(0)));
        assert!(inputs.iter().any(|(i, _)| *i == ImatrixInput::Qkv(1)));
        assert!(inputs.iter().any(|(i, _)| *i == ImatrixInput::GateUp(0)));
    }

    #[test]
    fn proxy_search_on_a_synthetic_model_writes_a_valid_map_under_the_budget() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 21);
        let cfg = model.config.clone();
        let toks: Vec<usize> = (0..48).map(|i| (i * 29 + 3) % cfg.vocab_size).collect();
        let chunks: Vec<&[usize]> = toks.chunks(16).collect();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            fuse_qkv_mlp: true,
            hadamard_max_block: 64,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 128,
            },
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..CompileLlmOptions::default()
        };
        let (_, calib) =
            calibrate_llama_smooth_fp32_chunks_rot(&model, &chunks, None, 0.0, 8, true, 64)
                .unwrap();
        let search = BitsSearchOptions {
            budget_bpw: 6.0,
            widths: vec![8, 6, 4],
            sensitivity: None,
        };
        let rep = search_llama_bits(&model, &opts, Some(&calib), &search).unwrap();
        // Two layers of qkv, o, gate_up and down, plus the head.
        assert_eq!(rep.projections.len(), 9);
        assert!(rep.choice.bytes <= rep.budget_bytes + 1e-6);
        for p in &rep.projections {
            let ws: Vec<u8> = p.candidates.iter().map(|c| c.0).collect();
            assert_eq!(ws, vec![4, 6, 8], "{}", describe(p));
            // Relative error falls as the width grows.
            assert!(p.candidates[0].1 > p.candidates[1].1, "{}", describe(p));
            assert!(p.candidates[1].1 > p.candidates[2].1, "{}", describe(p));
            assert!(p.candidates[0].1 < 1.0, "{}", describe(p));
        }
        let rules = crate::llm::parse_bits_map(&rep.bits_map_json, cfg.num_hidden_layers).unwrap();
        let with_map = CompileLlmOptions {
            bits_map: rules,
            ..opts.clone()
        };
        with_map.validate_bits_map(cfg.num_hidden_layers).unwrap();
        for (p, &w) in rep.projections.iter().zip(&rep.choice.widths) {
            assert_eq!(
                with_map.effective_bits_for(p.layer, &p.role),
                w,
                "{}",
                describe(p)
            );
        }
        // Deterministic output.
        let again = search_llama_bits(&model, &opts, Some(&calib), &search).unwrap();
        assert_eq!(again.bits_map_json, rep.bits_map_json);

        // Without 16-bit inputs W6 is no candidate.
        let a8 = CompileLlmOptions {
            knobs: Npu40GemmIsaKnobs::default(),
            ..opts
        };
        let rep8 = search_llama_bits(&model, &a8, Some(&calib), &search).unwrap();
        assert_eq!(rep8.w6_skipped, 9);
        assert!(rep8.projections.iter().all(|p| p.candidates.len() == 2));
        assert!(rep8.choice.widths.iter().all(|&w| w == 4 || w == 8));
    }
}
