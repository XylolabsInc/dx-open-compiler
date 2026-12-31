// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! llama.cpp importance matrices (`imatrix`) for the weight quantizers.
//!
//! An importance matrix holds, for each weight tensor, the sum over calibration tokens of the
//! squared input of every input column and the number of tokens summed, so `sums[j] / counts[m]`
//! is the mean square of input column `j` (`m` is the matrix that owns column `j`: dense
//! projections have one, expert tensors one per expert). This module reads both llama.cpp file
//! formats (the legacy `.dat` file and the GGUF file with `general.type = "imatrix"`, including the
//! optional degrade-one `dKL` probe block), writes the GGUF format, maps the llama.cpp tensor names
//! of Llama and Qwen models to projection inputs, and moves importance into the basis of a block
//! Walsh-Hadamard rotation. The formats follow llama.cpp `tools/imatrix/imatrix.cpp` and
//! `common/imatrix-loader.cpp`.

use std::collections::BTreeMap;
use std::fmt;

/// Error from reading, mapping or writing an importance matrix.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("imatrix: {0}")]
pub struct ImatrixError(pub String);

type Result<T> = std::result::Result<T, ImatrixError>;

fn fail<T>(msg: impl Into<String>) -> Result<T> {
    Err(ImatrixError(msg.into()))
}

/// File format an [`Imatrix`] was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImatrixFormat {
    /// GGUF with `general.type = "imatrix"` (llama.cpp's default output).
    Gguf,
    /// The legacy `.dat` file (`llama-imatrix --output-format dat`).
    Dat,
}

impl ImatrixFormat {
    /// `"gguf"` or `"dat"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Dat => "dat",
        }
    }
}

/// Statistics of one weight tensor.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImatrixEntry {
    /// Sum over tokens of the squared input of every column: `counts.len()` matrices of
    /// `sums.len() / counts.len()` columns each. In a legacy file each value is already
    /// `(sum / count) * ncall` and `counts` is `[ncall]`, so `sums / counts` is the same mean.
    pub sums: Vec<f32>,
    /// Tokens summed per matrix.
    pub counts: Vec<i64>,
}

impl ImatrixEntry {
    /// Number of matrices (`1` for a dense projection).
    pub fn n_mat(&self) -> usize {
        self.counts.len()
    }

    /// Input columns per matrix.
    pub fn columns(&self) -> usize {
        self.sums.len().checked_div(self.counts.len()).unwrap_or(0)
    }

    /// Mean square input `sums[j] / counts[0]` of every column of a one-matrix entry.
    pub fn importance(&self) -> Result<Vec<f64>> {
        if self.counts.len() != 1 {
            return fail(format!(
                "{} matrices per tensor (expert tensors are not supported here)",
                self.counts.len()
            ));
        }
        let count = self.counts[0];
        if count <= 0 {
            return fail(format!("token count {count} (no data)"));
        }
        if let Some(bad) = self.sums.iter().find(|v| !v.is_finite() || **v < 0.0) {
            return fail(format!("sum of squares {bad} is negative or not finite"));
        }
        let inv = 1.0 / count as f64;
        Ok(self.sums.iter().map(|&s| f64::from(s) * inv).collect())
    }
}

/// One row of the degrade-one probe block (`imatrix.probe.*`): the mean KL divergence of the
/// model's next-token distribution when only `tensor` is quantized to `kind`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImatrixProbe {
    /// llama.cpp tensor name, e.g. `blk.3.ffn_down.weight`.
    pub tensor: String,
    /// llama.cpp quantization type the tensor was degraded to, e.g. `q2_K`.
    pub kind: String,
    /// Mean KL divergence from the unmodified model.
    pub dkl: f64,
    /// Standard error of `dkl`.
    pub dkl_se: f64,
    /// Tokens scored.
    pub tokens: u32,
}

/// A llama.cpp importance matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Imatrix {
    /// Format the matrix was read from ([`ImatrixFormat::Gguf`] for one built in memory).
    pub format: ImatrixFormat,
    /// Statistics per llama.cpp tensor name.
    pub entries: BTreeMap<String, ImatrixEntry>,
    /// Calibration data sets (`imatrix.datasets`, or the trailing name of a legacy file).
    pub datasets: Vec<String>,
    /// Chunks of calibration text processed (`imatrix.chunk_count`).
    pub chunk_count: u32,
    /// Tokens per chunk (`imatrix.chunk_size`, `0` in legacy files).
    pub chunk_size: u32,
    /// Degrade-one `dKL` probe rows (`imatrix.probe.*`, GGUF only).
    pub probes: Vec<ImatrixProbe>,
    /// Tokens per probe chunk (`imatrix.probe.chunk_size`).
    pub probe_chunk_size: u32,
    /// Probe chunks scored (`imatrix.probe.chunk_count`).
    pub probe_chunk_count: u32,
    /// Data set the probe scored (`imatrix.probe.dataset`).
    pub probe_dataset: String,
}

impl Imatrix {
    /// An empty GGUF-format matrix with the given metadata.
    pub fn new(datasets: Vec<String>, chunk_count: u32, chunk_size: u32) -> Self {
        Self {
            format: ImatrixFormat::Gguf,
            entries: BTreeMap::new(),
            datasets,
            chunk_count,
            chunk_size,
            probes: Vec::new(),
            probe_chunk_size: 0,
            probe_chunk_count: 0,
            probe_dataset: String::new(),
        }
    }

    /// Parse a GGUF file (it starts with `GGUF`) or else a legacy `.dat` file, as llama.cpp's
    /// `common_imatrix_load` does.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.starts_with(GGUF_MAGIC) {
            parse_gguf(bytes)
        } else {
            parse_legacy(bytes)
        }
    }

    /// Serialize as a GGUF v3 importance matrix that llama.cpp's loader reads: `general.type`,
    /// `imatrix.datasets`, `imatrix.chunk_count`, `imatrix.chunk_size`, the probe block when
    /// there are probe rows, and per entry (sorted by name) `<name>.in_sum2` (F32,
    /// `[columns, n_mat]`) and `<name>.counts` (F32, `[1, n_mat]`).
    pub fn to_gguf_bytes(&self) -> Result<Vec<u8>> {
        let mut kvs: Vec<(&str, Value)> = vec![
            ("general.type", Value::Str("imatrix".to_string())),
            (
                KEY_DATASETS,
                Value::Array(
                    gguf_type::STRING,
                    self.datasets.iter().cloned().map(Value::Str).collect(),
                ),
            ),
            (KEY_CHUNK_COUNT, Value::U32(self.chunk_count)),
            (KEY_CHUNK_SIZE, Value::U32(self.chunk_size)),
        ];
        if !self.probes.is_empty() {
            let col = |ty: u32, f: fn(&ImatrixProbe) -> Value| {
                Value::Array(ty, self.probes.iter().map(f).collect())
            };
            kvs.push((
                KEY_PROBE_TENSORS,
                col(gguf_type::STRING, |p| Value::Str(p.tensor.clone())),
            ));
            kvs.push((
                KEY_PROBE_TYPES,
                col(gguf_type::STRING, |p| Value::Str(p.kind.clone())),
            ));
            kvs.push((
                KEY_PROBE_DKL,
                col(gguf_type::FLOAT64, |p| Value::F64(p.dkl)),
            ));
            kvs.push((
                KEY_PROBE_DKL_SE,
                col(gguf_type::FLOAT64, |p| Value::F64(p.dkl_se)),
            ));
            kvs.push((
                KEY_PROBE_TOKENS,
                col(gguf_type::UINT32, |p| Value::U32(p.tokens)),
            ));
            kvs.push((KEY_PROBE_CHUNK_SIZE, Value::U32(self.probe_chunk_size)));
            kvs.push((KEY_PROBE_CHUNK_COUNT, Value::U32(self.probe_chunk_count)));
            kvs.push((KEY_PROBE_DATASET, Value::Str(self.probe_dataset.clone())));
        }

        let mut tensors: Vec<(String, [u64; 2], Vec<f32>)> = Vec::new();
        for (name, e) in &self.entries {
            let n_mat = e.counts.len();
            if n_mat == 0 || e.sums.is_empty() || !e.sums.len().is_multiple_of(n_mat) {
                return fail(format!(
                    "entry {name}: {} sums do not split into {n_mat} matrices",
                    e.sums.len()
                ));
            }
            let cols = (e.sums.len() / n_mat) as u64;
            tensors.push((
                format!("{name}.in_sum2"),
                [cols, n_mat as u64],
                e.sums.clone(),
            ));
            tensors.push((
                format!("{name}.counts"),
                [1, n_mat as u64],
                e.counts.iter().map(|&c| c as f32).collect(),
            ));
        }

        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, value) in &kvs {
            put_str(&mut out, key);
            out.extend_from_slice(&value.type_id().to_le_bytes());
            value.write(&mut out);
        }
        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            if name.len() >= GGML_MAX_NAME {
                return fail(format!(
                    "tensor name {name} is longer than {} bytes",
                    GGML_MAX_NAME - 1
                ));
            }
            put_str(&mut out, name);
            out.extend_from_slice(&2u32.to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset += align_up(4 * data.len() as u64, GGUF_DEFAULT_ALIGNMENT);
        }
        pad_to(&mut out, GGUF_DEFAULT_ALIGNMENT);
        for (_, _, data) in &tensors {
            for v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            pad_to(&mut out, GGUF_DEFAULT_ALIGNMENT);
        }
        Ok(out)
    }

    /// Importance of every input in `expected` (`(input, width)` pairs). Every entry that maps to
    /// an input must have one matrix of `width` columns and a positive token count, and entries
    /// that describe the same input (`attn_q`, `attn_k` and `attn_v`, say) must agree to within
    /// `1e-3` of the largest value; the first in llama.cpp order is used.
    pub fn resolve(&self, expected: &[(ImatrixInput, usize)]) -> Result<ResolvedImportance> {
        let widths: BTreeMap<ImatrixInput, usize> = expected.iter().copied().collect();
        let mut out = ResolvedImportance::default();
        let mut found: BTreeMap<ImatrixInput, Vec<(usize, &str)>> = BTreeMap::new();
        for name in self.entries.keys() {
            match parse_llama_cpp_name(name) {
                Some((input, rank)) if widths.contains_key(&input) => {
                    found.entry(input).or_default().push((rank, name.as_str()));
                }
                _ => out.unused.push(name.clone()),
            }
        }
        for (&input, &width) in &widths {
            let Some(names) = found.get_mut(&input) else {
                out.missing.push(input);
                continue;
            };
            names.sort_unstable();
            let mut chosen: Option<(&str, Vec<f64>)> = None;
            for &(_, name) in names.iter() {
                let e = &self.entries[name];
                let imp = e
                    .importance()
                    .map_err(|err| ImatrixError(format!("entry {name}: {}", err.0)))?;
                if imp.len() != width {
                    return fail(format!(
                        "entry {name} has {} columns, but the {input} has {width}",
                        imp.len()
                    ));
                }
                out.used.push(name.to_string());
                match &chosen {
                    None => chosen = Some((name, imp)),
                    Some((first, base)) => {
                        let peak = base.iter().fold(0.0f64, |m, &v| m.max(v));
                        let diff = base
                            .iter()
                            .zip(&imp)
                            .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
                        if diff > 1e-3 * peak {
                            return fail(format!(
                                "entries {first} and {name} describe the same {input} but differ by {:.3e} of the largest value",
                                diff / peak.max(f64::MIN_POSITIVE)
                            ));
                        }
                    }
                }
            }
            if let Some((_, imp)) = chosen {
                out.inputs.insert(input, imp);
            }
        }
        out.used.sort();
        Ok(out)
    }
}

/// The input of a Llama or Qwen projection that llama.cpp imatrix entries describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImatrixInput {
    /// Input of `q_proj`, `k_proj` and `v_proj` (`qkv_proj`) in layer `l`:
    /// `blk.{l}.attn_q|attn_k|attn_v.weight`.
    Qkv(usize),
    /// Input of `o_proj` in layer `l`: `blk.{l}.attn_output.weight`.
    AttnOut(usize),
    /// Input of `gate_proj` and `up_proj` (`gate_up_proj`) in layer `l`:
    /// `blk.{l}.ffn_gate|ffn_up.weight`.
    GateUp(usize),
    /// Input of `down_proj` in layer `l`: `blk.{l}.ffn_down.weight`.
    Down(usize),
    /// Input of `lm_head`: `output.weight`, or `token_embd.weight` when the head is tied to the
    /// embeddings.
    LmHead,
}

impl ImatrixInput {
    /// llama.cpp tensor names whose input this is, in llama.cpp order.
    pub fn llama_cpp_names(self, tied_embeddings: bool) -> Vec<String> {
        let blk = |l: usize, parts: &[&str]| -> Vec<String> {
            parts
                .iter()
                .map(|p| format!("blk.{l}.{p}.weight"))
                .collect()
        };
        match self {
            Self::Qkv(l) => blk(l, &["attn_q", "attn_k", "attn_v"]),
            Self::AttnOut(l) => blk(l, &["attn_output"]),
            Self::GateUp(l) => blk(l, &["ffn_gate", "ffn_up"]),
            Self::Down(l) => blk(l, &["ffn_down"]),
            Self::LmHead if tied_embeddings => vec!["token_embd.weight".to_string()],
            Self::LmHead => vec!["output.weight".to_string()],
        }
    }

    /// Layer index (`None` for `lm_head`).
    pub fn layer(self) -> Option<usize> {
        match self {
            Self::Qkv(l) | Self::AttnOut(l) | Self::GateUp(l) | Self::Down(l) => Some(l),
            Self::LmHead => None,
        }
    }
}

impl fmt::Display for ImatrixInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Qkv(l) => write!(f, "layer {l} qkv_proj input"),
            Self::AttnOut(l) => write!(f, "layer {l} o_proj input"),
            Self::GateUp(l) => write!(f, "layer {l} gate_up_proj input"),
            Self::Down(l) => write!(f, "layer {l} down_proj input"),
            Self::LmHead => write!(f, "lm_head input"),
        }
    }
}

/// Map a llama.cpp tensor name to the projection input it describes and its rank among the
/// names of that input (`attn_q` 0, `attn_k` 1, `attn_v` 2; `output` 0, `token_embd` 1).
pub fn parse_llama_cpp_name(name: &str) -> Option<(ImatrixInput, usize)> {
    match name {
        "output.weight" => return Some((ImatrixInput::LmHead, 0)),
        "token_embd.weight" => return Some((ImatrixInput::LmHead, 1)),
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, tensor) = rest.split_once('.')?;
    if layer.is_empty() || !layer.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let l: usize = layer.parse().ok()?;
    Some(match tensor {
        "attn_q.weight" => (ImatrixInput::Qkv(l), 0),
        "attn_k.weight" => (ImatrixInput::Qkv(l), 1),
        "attn_v.weight" => (ImatrixInput::Qkv(l), 2),
        "attn_output.weight" => (ImatrixInput::AttnOut(l), 0),
        "ffn_gate.weight" => (ImatrixInput::GateUp(l), 0),
        "ffn_up.weight" => (ImatrixInput::GateUp(l), 1),
        "ffn_down.weight" => (ImatrixInput::Down(l), 0),
        _ => return None,
    })
}

/// What an importance matrix supplies for the inputs of one compile.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResolvedImportance {
    /// Mean square input per column of each input found (unrotated, the llama.cpp basis).
    pub inputs: BTreeMap<ImatrixInput, Vec<f64>>,
    /// Entries that describe an input of the compile (sorted).
    pub used: Vec<String>,
    /// Entries that describe no input of the compile: other tensor kinds, or layers the compile
    /// does not include (sorted).
    pub unused: Vec<String>,
    /// Inputs of the compile that no entry describes.
    pub missing: Vec<ImatrixInput>,
}

/// Importance in the basis of a block Walsh-Hadamard rotation with `block`-column blocks: the
/// diagonal of `H diag(d) H^T`. Every entry of a normalized Walsh-Hadamard block is
/// `+-1/sqrt(block)`, so that diagonal is the mean of `d` over each block. Rotation therefore
/// flattens per-column importance within a block, and only the differences between blocks
/// survive. The imatrix stores no correlations between columns; the rotated second moment of a
/// real input also has their contribution, which this transform takes as zero. Columns past the
/// last whole block stay as they are, as the rotation leaves them.
pub fn rotate_importance(d: &[f64], block: usize) -> Vec<f64> {
    let mut out = d.to_vec();
    if block <= 1 {
        return out;
    }
    for seg in out.chunks_exact_mut(block) {
        let mean = seg.iter().sum::<f64>() / block as f64;
        seg.fill(mean);
    }
    out
}

/// The GPTQ Hessian prior `S^-1 R diag(d) R^T S^-1` in the basis the quantizer sees.
///
/// `d` is a per-column importance in the unrotated input basis (the basis of llama.cpp's
/// imatrix), `R` the orthonormal block Walsh-Hadamard rotation of the weights in Sylvester order
/// with `block`-column blocks, and `S` the SmoothQuant fold (`col_scale[j] = 1 / s_j`). Unlike
/// [`rotate_importance`], which keeps only the diagonal (the block mean of `d`), the prior keeps
/// the off-diagonal terms, so it still carries the shape of `d` when one block spans the whole
/// input. Within a Sylvester block `(R diag(d) R^T)[i][j] = g[i ^ j]` with `g = WHT(d) / block`
/// (`WHT` unnormalized), so the prior is stored as one kernel of `block` values per block and costs
/// one Walsh-Hadamard transform of `d`. Columns past the last whole block keep their diagonal.
#[derive(Debug, Clone, PartialEq)]
pub struct HessianPrior {
    block: usize,
    full: usize,
    kernel: Vec<f64>,
    col_scale: Option<Vec<f64>>,
}

impl HessianPrior {
    /// The prior of `d` under `block`-column rotation blocks (`block <= 1` or not a power of two:
    /// no rotation, the prior is `S^-1 diag(d) S^-1`). `col_scale`, when given, must have the length
    /// of `d`.
    pub fn new(d: &[f64], block: usize, col_scale: Option<Vec<f64>>) -> Self {
        assert!(
            col_scale.as_ref().is_none_or(|s| s.len() == d.len()),
            "col_scale length"
        );
        let block = if block > 1 && block.is_power_of_two() && block <= d.len() {
            block
        } else {
            1
        };
        let full = d.len() / block * block;
        let mut kernel = d.to_vec();
        if block > 1 {
            let inv = 1.0 / block as f64;
            for seg in kernel[..full].chunks_exact_mut(block) {
                let mut h = 1usize;
                while h < block {
                    for i in (0..block).step_by(h << 1) {
                        for j in i..i + h {
                            let (a, b) = (seg[j], seg[j + h]);
                            seg[j] = a + b;
                            seg[j + h] = a - b;
                        }
                    }
                    h <<= 1;
                }
                for v in seg.iter_mut() {
                    *v *= inv;
                }
            }
        }
        Self {
            block,
            full,
            kernel,
            col_scale,
        }
    }

    /// Number of columns.
    pub fn len(&self) -> usize {
        self.kernel.len()
    }

    /// `true` when the prior has no columns.
    pub fn is_empty(&self) -> bool {
        self.kernel.is_empty()
    }

    /// The columns that share a rotation block with column `c` (only `c` past the last block).
    pub fn block_of(&self, c: usize) -> std::ops::Range<usize> {
        if c < self.full {
            let b0 = c / self.block * self.block;
            b0..b0 + self.block
        } else {
            c..c + 1
        }
    }

    fn scale(&self, c: usize) -> f64 {
        self.col_scale.as_ref().map_or(1.0, |s| s[c])
    }

    /// Entry `(i, j)`; zero unless `i` and `j` share a rotation block.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        let raw = if i < self.full && j < self.full {
            if i / self.block != j / self.block {
                return 0.0;
            }
            let b0 = i / self.block * self.block;
            self.kernel[b0 + ((i - b0) ^ (j - b0))]
        } else if i == j {
            self.kernel[i]
        } else {
            return 0.0;
        };
        raw * self.scale(i) * self.scale(j)
    }

    /// The diagonal: the block mean of `d` (as [`rotate_importance`]) times `col_scale^2`.
    pub fn diag(&self) -> Vec<f64> {
        (0..self.len()).map(|c| self.get(c, c)).collect()
    }
}

/// Column weights for the clip search and GPTQ: `(1 - weight) * c / mean(c) + weight * d /
/// mean(d)`, where `d` is the imatrix importance and `c` the calibration diagonal (uniform
/// weights when `calib` is `None`, as the unweighted clip search uses). `None` when `imatrix`
/// has no positive finite mean or the lengths differ.
pub fn blend_importance(calib: Option<&[f64]>, imatrix: &[f64], weight: f64) -> Option<Vec<f64>> {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let m_imx = mean(imatrix);
    if imatrix.is_empty() || !m_imx.is_finite() || m_imx <= 0.0 {
        return None;
    }
    let calib = match calib {
        Some(c) if c.len() != imatrix.len() => return None,
        Some(c) => {
            let m = mean(c);
            (m.is_finite() && m > 0.0).then_some((c, m))
        }
        None => None,
    };
    Some(
        imatrix
            .iter()
            .enumerate()
            .map(|(j, &d)| {
                let c = calib.map_or(1.0, |(c, m)| c[j] / m);
                (1.0 - weight) * c + weight * (d / m_imx)
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// GGUF and legacy readers
// ---------------------------------------------------------------------------

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const GGML_TYPE_F32: u32 = 0;
const GGML_MAX_NAME: usize = 64;
const GGML_MAX_DIMS: usize = 4;

const KEY_DATASETS: &str = "imatrix.datasets";
const KEY_CHUNK_COUNT: &str = "imatrix.chunk_count";
const KEY_CHUNK_SIZE: &str = "imatrix.chunk_size";
const KEY_PROBE_TENSORS: &str = "imatrix.probe.tensors";
const KEY_PROBE_TYPES: &str = "imatrix.probe.types";
const KEY_PROBE_DKL: &str = "imatrix.probe.dkl";
const KEY_PROBE_DKL_SE: &str = "imatrix.probe.dkl_se";
const KEY_PROBE_TOKENS: &str = "imatrix.probe.tokens";
const KEY_PROBE_CHUNK_SIZE: &str = "imatrix.probe.chunk_size";
const KEY_PROBE_CHUNK_COUNT: &str = "imatrix.probe.chunk_count";
const KEY_PROBE_DATASET: &str = "imatrix.probe.dataset";

/// GGUF metadata value types.
mod gguf_type {
    pub const UINT8: u32 = 0;
    pub const INT8: u32 = 1;
    pub const UINT16: u32 = 2;
    pub const INT16: u32 = 3;
    pub const UINT32: u32 = 4;
    pub const INT32: u32 = 5;
    pub const FLOAT32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const UINT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const FLOAT64: u32 = 12;
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Element type and elements (llama.cpp has no arrays of arrays).
    Array(u32, Vec<Value>),
}

impl Value {
    fn type_id(&self) -> u32 {
        match self {
            Self::U8(_) => gguf_type::UINT8,
            Self::I8(_) => gguf_type::INT8,
            Self::U16(_) => gguf_type::UINT16,
            Self::I16(_) => gguf_type::INT16,
            Self::U32(_) => gguf_type::UINT32,
            Self::I32(_) => gguf_type::INT32,
            Self::F32(_) => gguf_type::FLOAT32,
            Self::Bool(_) => gguf_type::BOOL,
            Self::Str(_) => gguf_type::STRING,
            Self::U64(_) => gguf_type::UINT64,
            Self::I64(_) => gguf_type::INT64,
            Self::F64(_) => gguf_type::FLOAT64,
            Self::Array(..) => gguf_type::ARRAY,
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::U8(v) => out.push(*v),
            Self::I8(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Bool(v) => out.push(u8::from(*v)),
            Self::Str(s) => put_str(out, s),
            Self::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Array(ty, items) => {
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    item.write(out);
                }
            }
        }
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn align_up(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

fn pad_to(out: &mut Vec<u8>, align: u64) {
    let len = align_up(out.len() as u64, align) as usize;
    out.resize(len, 0);
}

/// Little-endian cursor over a byte slice that fails on truncation.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return fail(format!(
                "file is truncated: {n} bytes needed at offset {}, {} left",
                self.pos,
                self.remaining()
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.bytes()?))
    }

    /// Element count `n` of items at least `min_size` bytes each that must still fit.
    fn count(&self, n: u64, min_size: usize, what: &str) -> Result<usize> {
        match usize::try_from(n) {
            Ok(n) if n.saturating_mul(min_size) <= self.remaining() => Ok(n),
            _ => fail(format!(
                "{what} count {n} at offset {} exceeds the file",
                self.pos
            )),
        }
    }

    fn gguf_string(&mut self) -> Result<String> {
        let n = self.u64()?;
        let n = self.count(n, 1, "string byte")?;
        let raw = self.take(n)?;
        String::from_utf8(raw.to_vec())
            .map_err(|_| ImatrixError(format!("string at offset {} is not UTF-8", self.pos - n)))
    }

    fn value(&mut self, ty: u32, in_array: bool) -> Result<Value> {
        Ok(match ty {
            gguf_type::UINT8 => Value::U8(self.bytes::<1>()?[0]),
            gguf_type::INT8 => Value::I8(i8::from_le_bytes(self.bytes()?)),
            gguf_type::UINT16 => Value::U16(u16::from_le_bytes(self.bytes()?)),
            gguf_type::INT16 => Value::I16(i16::from_le_bytes(self.bytes()?)),
            gguf_type::UINT32 => Value::U32(self.u32()?),
            gguf_type::INT32 => Value::I32(self.i32()?),
            gguf_type::FLOAT32 => Value::F32(self.f32()?),
            gguf_type::BOOL => Value::Bool(self.bytes::<1>()?[0] != 0),
            gguf_type::STRING => Value::Str(self.gguf_string()?),
            gguf_type::UINT64 => Value::U64(self.u64()?),
            gguf_type::INT64 => Value::I64(i64::from_le_bytes(self.bytes()?)),
            gguf_type::FLOAT64 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            gguf_type::ARRAY if !in_array => {
                let elem = self.u32()?;
                let min_size = match elem {
                    gguf_type::UINT8 | gguf_type::INT8 | gguf_type::BOOL => 1,
                    gguf_type::UINT16 | gguf_type::INT16 => 2,
                    gguf_type::UINT32 | gguf_type::INT32 | gguf_type::FLOAT32 => 4,
                    gguf_type::STRING
                    | gguf_type::UINT64
                    | gguf_type::INT64
                    | gguf_type::FLOAT64 => 8,
                    other => return fail(format!("array of GGUF type {other} is not supported")),
                };
                let n = self.u64()?;
                let n = self.count(n, min_size, "array element")?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.value(elem, true)?);
                }
                Value::Array(elem, items)
            }
            other => return fail(format!("GGUF value type {other} is not supported")),
        })
    }
}

struct TensorInfo {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    offset: u64,
}

fn parse_gguf(buf: &[u8]) -> Result<Imatrix> {
    let mut r = Reader::new(buf);
    r.take(4)?;
    let version = r.u32()?;
    match version {
        2 | 3 => {}
        1 => return fail("GGUF v1 files are not supported"),
        v if (1..=3).contains(&v.swap_bytes()) => {
            return fail("big-endian GGUF files are not supported");
        }
        v => return fail(format!("GGUF version {v} is not supported")),
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    // A key-value pair takes at least 13 bytes and a tensor info at least 24.
    let n_kv = r.count(n_kv, 13, "key-value")?;
    let mut kv: BTreeMap<String, Value> = BTreeMap::new();
    for _ in 0..n_kv {
        let key = r.gguf_string()?;
        let ty = r.u32()?;
        let value = r
            .value(ty, false)
            .map_err(|e| ImatrixError(format!("key {key}: {}", e.0)))?;
        if kv.insert(key.clone(), value).is_some() {
            return fail(format!("duplicate key {key}"));
        }
    }
    let n_tensors = r.count(n_tensors, 24, "tensor")?;
    let mut tensors: Vec<TensorInfo> = Vec::with_capacity(n_tensors);
    let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for _ in 0..n_tensors {
        let name = r.gguf_string()?;
        if name.len() >= GGML_MAX_NAME {
            return fail(format!("tensor name {name} is too long"));
        }
        let n_dims = r.u32()? as usize;
        if n_dims > GGML_MAX_DIMS {
            return fail(format!("tensor {name} has {n_dims} dimensions"));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let ty = r.u32()?;
        let offset = r.u64()?;
        if !seen.insert(name.clone()) {
            return fail(format!("duplicate tensor {name}"));
        }
        tensors.push(TensorInfo {
            name,
            dims,
            ty,
            offset,
        });
    }

    match kv.get("general.type") {
        Some(Value::Str(t)) if t == "imatrix" => {}
        Some(Value::Str(t)) => {
            return fail(format!("general.type is {t:?}, not \"imatrix\""));
        }
        Some(_) => return fail("general.type is not a string"),
        None => return fail("general.type is missing (not an imatrix GGUF file)"),
    }
    let alignment = match kv.get("general.alignment") {
        None => GGUF_DEFAULT_ALIGNMENT,
        Some(Value::U32(a)) if a.is_power_of_two() => u64::from(*a),
        Some(_) => return fail("general.alignment must be a power-of-two u32"),
    };
    if tensors.is_empty() {
        return fail("no tensors (no data)");
    }
    let data_start = align_up(r.pos as u64, alignment);

    let n_elems = |t: &TensorInfo| -> Result<u64> {
        t.dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ImatrixError(format!("tensor {} size overflows", t.name)))
    };
    let read_f32 = |t: &TensorInfo| -> Result<Vec<f32>> {
        let n = n_elems(t)?;
        if !t.offset.is_multiple_of(alignment) {
            return fail(format!(
                "tensor {} offset {} is not aligned to {alignment}",
                t.name, t.offset
            ));
        }
        let start = data_start.checked_add(t.offset);
        let end = n
            .checked_mul(4)
            .and_then(|nb| start.and_then(|s| s.checked_add(nb)));
        match (start, end) {
            (Some(s), Some(e)) if e <= buf.len() as u64 => Ok(buf[s as usize..e as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()),
            _ => fail(format!("tensor {} data lies outside the file", t.name)),
        }
    };

    #[derive(Default)]
    struct Parts<'t> {
        in_sum: Option<&'t TensorInfo>,
        in_sum2: Option<&'t TensorInfo>,
        counts: Option<&'t TensorInfo>,
    }
    let mut parts: BTreeMap<&str, Parts<'_>> = BTreeMap::new();
    for t in &tensors {
        if let Some(base) = t.name.strip_suffix(".in_sum2") {
            parts.entry(base).or_default().in_sum2 = Some(t);
        } else if let Some(base) = t.name.strip_suffix(".in_sum") {
            parts.entry(base).or_default().in_sum = Some(t);
        } else if let Some(base) = t.name.strip_suffix(".counts") {
            parts.entry(base).or_default().counts = Some(t);
        } else if let Some(base) = t.name.strip_suffix(".stats") {
            parts.entry(base).or_default();
        }
    }
    let mut entries = BTreeMap::new();
    for (name, p) in parts {
        let (Some(s2), Some(c)) = (p.in_sum2, p.counts) else {
            return fail(format!("mismatched sums and counts for {name}"));
        };
        if let Some(s1) = p.in_sum
            && n_elems(s1)? != n_elems(s2)?
        {
            return fail(format!("mismatched sums and counts for {name}"));
        }
        if s2.ty != GGML_TYPE_F32 || c.ty != GGML_TYPE_F32 {
            return fail(format!("sums and counts for {name} must be F32"));
        }
        let sums = read_f32(s2)?;
        let counts: Vec<i64> = read_f32(c)?.iter().map(|&v| v.round() as i64).collect();
        if counts.is_empty() || !sums.len().is_multiple_of(counts.len()) {
            return fail(format!(
                "{name}: {} sums do not split into {} matrices",
                sums.len(),
                counts.len()
            ));
        }
        entries.insert(name.to_string(), ImatrixEntry { sums, counts });
    }

    let datasets = match kv.get(KEY_DATASETS) {
        Some(Value::Array(gguf_type::STRING, items)) => items
            .iter()
            .filter_map(|v| match v {
                Value::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut out = Imatrix::new(
        datasets,
        kv_u32(&kv, KEY_CHUNK_COUNT)?.unwrap_or(0),
        kv_u32(&kv, KEY_CHUNK_SIZE)?.unwrap_or(0),
    );
    out.entries = entries;
    parse_probes(&kv, &mut out)?;
    Ok(out)
}

fn kv_u32(kv: &BTreeMap<String, Value>, key: &str) -> Result<Option<u32>> {
    match kv.get(key) {
        None => Ok(None),
        Some(Value::U32(v)) => Ok(Some(*v)),
        Some(_) => fail(format!("{key} is not a u32")),
    }
}

/// The `imatrix.probe.*` block: all five arrays or none, of equal length.
fn parse_probes(kv: &BTreeMap<String, Value>, out: &mut Imatrix) -> Result<()> {
    let arrays = [
        (KEY_PROBE_TENSORS, gguf_type::STRING),
        (KEY_PROBE_TYPES, gguf_type::STRING),
        (KEY_PROBE_DKL, gguf_type::FLOAT64),
        (KEY_PROBE_DKL_SE, gguf_type::FLOAT64),
        (KEY_PROBE_TOKENS, gguf_type::UINT32),
    ];
    if arrays.iter().all(|(key, _)| !kv.contains_key(*key)) {
        return Ok(());
    }
    let mut cols: Vec<&[Value]> = Vec::with_capacity(arrays.len());
    for (key, ty) in arrays {
        match kv.get(key) {
            Some(Value::Array(t, items)) if t == &ty => cols.push(items),
            _ => return fail(format!("{key} is missing or is the wrong type")),
        }
    }
    let n = cols[0].len();
    if let Some((i, c)) = cols.iter().enumerate().find(|(_, c)| c.len() != n) {
        return fail(format!(
            "{} has {} rows, {} has {n}",
            arrays[i].0,
            c.len(),
            arrays[0].0
        ));
    }
    for i in 0..n {
        let (
            Value::Str(tensor),
            Value::Str(kind),
            Value::F64(dkl),
            Value::F64(dkl_se),
            Value::U32(tokens),
        ) = (
            &cols[0][i],
            &cols[1][i],
            &cols[2][i],
            &cols[3][i],
            &cols[4][i],
        )
        else {
            return fail("probe row has the wrong types");
        };
        out.probes.push(ImatrixProbe {
            tensor: tensor.clone(),
            kind: kind.clone(),
            dkl: *dkl,
            dkl_se: *dkl_se,
            tokens: *tokens,
        });
    }
    out.probe_chunk_size = kv_u32(kv, KEY_PROBE_CHUNK_SIZE)?.unwrap_or(0);
    out.probe_chunk_count = kv_u32(kv, KEY_PROBE_CHUNK_COUNT)?.unwrap_or(0);
    out.probe_dataset = match kv.get(KEY_PROBE_DATASET) {
        None => String::new(),
        Some(Value::Str(s)) => s.clone(),
        Some(_) => return fail(format!("{KEY_PROBE_DATASET} is not a string")),
    };
    Ok(())
}

/// Text up to the first NUL, as llama.cpp reads names into C strings.
fn c_string(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

fn parse_legacy(buf: &[u8]) -> Result<Imatrix> {
    let mut r = Reader::new(buf);
    let n_entries = r.i32().unwrap_or(0);
    if n_entries < 1 {
        return fail("no data (not a GGUF file, and no legacy entries)");
    }
    let mut entries = BTreeMap::new();
    for i in 0..n_entries {
        let len = r.i32()?;
        let len = usize::try_from(len)
            .map_err(|_| ImatrixError(format!("entry {}: negative name length", i + 1)))?;
        let name = c_string(r.take(len)?);
        let ncall = r.i32()?;
        let nval = r.i32()?;
        if nval < 1 {
            return fail(format!("entry {} ({name}): {nval} values", i + 1));
        }
        let nval = r.count(nval as u64, 4, "value")?;
        let mut sums = Vec::with_capacity(nval);
        for _ in 0..nval {
            sums.push(r.f32()?);
        }
        entries.insert(
            name,
            ImatrixEntry {
                sums,
                counts: vec![i64::from(ncall)],
            },
        );
    }
    // The trailing chunk count and data set name are optional.
    let mut chunk_count = 0u32;
    let mut datasets = Vec::new();
    if r.remaining() > 0
        && let Ok(n) = r.i32()
    {
        chunk_count = u32::try_from(n).unwrap_or(0);
        if let Ok(len) = r.i32()
            && let Ok(len) = usize::try_from(len)
            && len > 0
            && let Ok(raw) = r.take(len)
        {
            datasets.push(c_string(raw));
        }
    }
    let mut out = Imatrix::new(datasets, chunk_count, 0);
    out.format = ImatrixFormat::Dat;
    out.entries = entries;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-built GGUF writer for tests, independent of [`Imatrix::to_gguf_bytes`].
    struct GgufBuilder {
        kv: Vec<u8>,
        n_kv: u64,
        infos: Vec<u8>,
        data: Vec<u8>,
        n_tensors: u64,
        alignment: u64,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self {
                kv: Vec::new(),
                n_kv: 0,
                infos: Vec::new(),
                data: Vec::new(),
                n_tensors: 0,
                alignment: 32,
            }
        }

        fn key(&mut self, key: &str, ty: u32) {
            self.kv.extend_from_slice(&(key.len() as u64).to_le_bytes());
            self.kv.extend_from_slice(key.as_bytes());
            self.kv.extend_from_slice(&ty.to_le_bytes());
            self.n_kv += 1;
        }

        fn str(&mut self, key: &str, v: &str) -> &mut Self {
            self.key(key, 8);
            self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
            self.kv.extend_from_slice(v.as_bytes());
            self
        }

        fn u32(&mut self, key: &str, v: u32) -> &mut Self {
            self.key(key, 4);
            self.kv.extend_from_slice(&v.to_le_bytes());
            self
        }

        fn arr_str(&mut self, key: &str, v: &[&str]) -> &mut Self {
            self.key(key, 9);
            self.kv.extend_from_slice(&8u32.to_le_bytes());
            self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for s in v {
                self.kv.extend_from_slice(&(s.len() as u64).to_le_bytes());
                self.kv.extend_from_slice(s.as_bytes());
            }
            self
        }

        fn arr_f64(&mut self, key: &str, v: &[f64]) -> &mut Self {
            self.key(key, 9);
            self.kv.extend_from_slice(&12u32.to_le_bytes());
            self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                self.kv.extend_from_slice(&x.to_le_bytes());
            }
            self
        }

        fn arr_u32(&mut self, key: &str, v: &[u32]) -> &mut Self {
            self.key(key, 9);
            self.kv.extend_from_slice(&4u32.to_le_bytes());
            self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                self.kv.extend_from_slice(&x.to_le_bytes());
            }
            self
        }

        fn tensor_typed(&mut self, name: &str, dims: &[u64], ty: u32, raw: &[u8]) -> &mut Self {
            self.infos
                .extend_from_slice(&(name.len() as u64).to_le_bytes());
            self.infos.extend_from_slice(name.as_bytes());
            self.infos
                .extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                self.infos.extend_from_slice(&d.to_le_bytes());
            }
            self.infos.extend_from_slice(&ty.to_le_bytes());
            self.infos
                .extend_from_slice(&(self.data.len() as u64).to_le_bytes());
            self.data.extend_from_slice(raw);
            let padded = align_up(self.data.len() as u64, self.alignment) as usize;
            self.data.resize(padded, 0);
            self.n_tensors += 1;
            self
        }

        fn tensor(&mut self, name: &str, dims: &[u64], vals: &[f32]) -> &mut Self {
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.tensor_typed(name, dims, 0, &raw)
        }

        fn build(&self) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&self.n_tensors.to_le_bytes());
            out.extend_from_slice(&self.n_kv.to_le_bytes());
            out.extend_from_slice(&self.kv);
            out.extend_from_slice(&self.infos);
            let padded = align_up(out.len() as u64, self.alignment) as usize;
            out.resize(padded, 0);
            out.extend_from_slice(&self.data);
            out
        }
    }

    fn legacy_bytes(entries: &[(&str, i32, &[f32])], trailer: Option<(i32, &str)>) -> Vec<u8> {
        let mut out = (entries.len() as i32).to_le_bytes().to_vec();
        for (name, ncall, vals) in entries {
            out.extend_from_slice(&(name.len() as i32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&ncall.to_le_bytes());
            out.extend_from_slice(&(vals.len() as i32).to_le_bytes());
            for v in *vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        if let Some((chunks, dataset)) = trailer {
            out.extend_from_slice(&chunks.to_le_bytes());
            out.extend_from_slice(&(dataset.len() as i32).to_le_bytes());
            out.extend_from_slice(dataset.as_bytes());
        }
        out
    }

    #[test]
    fn legacy_dat_reads_values_ncall_and_trailer() {
        // llama.cpp writes (sum / count) * ncall; the loader's importance is value / ncall.
        let bytes = legacy_bytes(
            &[
                ("blk.0.attn_q.weight", 4, &[4.0, 8.0, 0.0, 2.0]),
                ("output.weight", 2, &[1.0, 3.0, 5.0, 7.0]),
            ],
            Some((10, "wiki.train.raw")),
        );
        let m = Imatrix::parse(&bytes).unwrap();
        assert_eq!(m.format, ImatrixFormat::Dat);
        assert_eq!(m.entries.len(), 2);
        assert_eq!(m.chunk_count, 10);
        assert_eq!(m.chunk_size, 0);
        assert_eq!(m.datasets, vec!["wiki.train.raw".to_string()]);
        let q = &m.entries["blk.0.attn_q.weight"];
        assert_eq!(q.counts, vec![4]);
        assert_eq!(q.importance().unwrap(), vec![1.0, 2.0, 0.0, 0.5]);
        assert_eq!(
            m.entries["output.weight"].importance().unwrap(),
            vec![0.5, 1.5, 2.5, 3.5]
        );

        // The trailer is optional.
        let bare = legacy_bytes(&[("blk.0.ffn_down.weight", 1, &[1.0, 2.0])], None);
        let m = Imatrix::parse(&bare).unwrap();
        assert_eq!((m.chunk_count, m.datasets.len()), (0, 0));

        // Truncated data and empty files fail clearly.
        let err = Imatrix::parse(&bytes[..bytes.len() - 40]).unwrap_err();
        assert!(err.0.contains("truncated"), "{err}");
        assert!(Imatrix::parse(&0i32.to_le_bytes()).is_err());
        assert!(Imatrix::parse(&[]).is_err());
    }

    fn sample_gguf(with_probe: bool) -> Vec<u8> {
        let mut b = GgufBuilder::new();
        b.str("general.type", "imatrix")
            .arr_str("imatrix.datasets", &["calib.txt", "chat.txt"])
            .u32("imatrix.chunk_count", 12)
            .u32("imatrix.chunk_size", 512)
            .arr_str("imatrix.stats_schema", &["sum_sq", "mean"]);
        if with_probe {
            b.arr_str(
                "imatrix.probe.tensors",
                &["blk.0.attn_q.weight", "blk.0.ffn_down.weight"],
            )
            .arr_str("imatrix.probe.types", &["q2_K", "q2_K"])
            .arr_f64("imatrix.probe.dkl", &[0.25, 0.5])
            .arr_f64("imatrix.probe.dkl_se", &[0.01, 0.02])
            .arr_u32("imatrix.probe.tokens", &[1000, 1000])
            .u32("imatrix.probe.chunk_size", 512)
            .u32("imatrix.probe.chunk_count", 2)
            .str("imatrix.probe.dataset", "dev.txt");
        }
        // Dense entry with an activation sum and a stats tensor to ignore.
        b.tensor(
            "blk.0.attn_q.weight.in_sum2",
            &[4, 1],
            &[8.0, 4.0, 0.0, 2.0],
        )
        .tensor("blk.0.attn_q.weight.counts", &[1, 1], &[4.0])
        .tensor("blk.0.attn_q.weight.in_sum", &[4, 1], &[1.0, 1.0, 1.0, 1.0])
        .tensor("blk.0.attn_q.weight.stats", &[12], &[0.0; 12])
        // Two-expert entry: in_sum2 is [nval / nmat, nmat].
        .tensor(
            "blk.0.ffn_down_exps.weight.in_sum2",
            &[2, 2],
            &[1.0, 2.0, 3.0, 4.0],
        )
        .tensor("blk.0.ffn_down_exps.weight.counts", &[1, 2], &[1.0, 2.0]);
        b.build()
    }

    #[test]
    fn gguf_reads_sums_counts_metadata_and_probe_block() {
        let m = Imatrix::parse(&sample_gguf(true)).unwrap();
        assert_eq!(m.format, ImatrixFormat::Gguf);
        assert_eq!(m.datasets, vec!["calib.txt", "chat.txt"]);
        assert_eq!((m.chunk_count, m.chunk_size), (12, 512));
        assert_eq!(m.entries.len(), 2);
        let q = &m.entries["blk.0.attn_q.weight"];
        assert_eq!(q.counts, vec![4]);
        assert_eq!(q.importance().unwrap(), vec![2.0, 1.0, 0.0, 0.5]);
        let e = &m.entries["blk.0.ffn_down_exps.weight"];
        assert_eq!((e.n_mat(), e.columns()), (2, 2));
        assert!(
            e.importance().is_err(),
            "expert tensors need per-matrix use"
        );
        assert_eq!(m.probes.len(), 2);
        assert_eq!(
            m.probes[1],
            ImatrixProbe {
                tensor: "blk.0.ffn_down.weight".into(),
                kind: "q2_K".into(),
                dkl: 0.5,
                dkl_se: 0.02,
                tokens: 1000,
            }
        );
        assert_eq!(
            (
                m.probe_chunk_size,
                m.probe_chunk_count,
                m.probe_dataset.as_str()
            ),
            (512, 2, "dev.txt")
        );
        assert!(
            Imatrix::parse(&sample_gguf(false))
                .unwrap()
                .probes
                .is_empty()
        );
    }

    #[test]
    fn gguf_rejects_malformed_files() {
        let check = |b: &GgufBuilder, want: &str| {
            let err = Imatrix::parse(&b.build()).unwrap_err();
            assert!(err.0.contains(want), "{err} lacks {want:?}");
        };
        let base = || {
            let mut b = GgufBuilder::new();
            b.str("general.type", "imatrix");
            b
        };
        let mut b = base();
        b.tensor_typed("x.in_sum2", &[2, 1], 1, &[0u8; 4])
            .tensor("x.counts", &[1, 1], &[1.0]);
        check(&b, "must be F32");
        let mut b = base();
        b.tensor("x.in_sum2", &[2, 1], &[1.0, 2.0]);
        check(&b, "mismatched sums and counts");
        let mut b = base();
        b.tensor("x.in_sum2", &[2, 1], &[1.0, 2.0])
            .tensor("x.counts", &[1, 1], &[1.0])
            .tensor("x.in_sum", &[3, 1], &[1.0, 2.0, 3.0]);
        check(&b, "mismatched sums and counts");
        let mut b = base();
        b.tensor("x.stats", &[12], &[0.0; 12]);
        check(&b, "mismatched sums and counts");
        let mut b = base();
        b.tensor("x.in_sum2", &[3, 1], &[1.0, 2.0, 3.0])
            .tensor("x.counts", &[1, 2], &[1.0, 1.0]);
        check(&b, "do not split");
        let mut b = GgufBuilder::new();
        b.str("general.type", "model")
            .tensor("x.in_sum2", &[1, 1], &[1.0])
            .tensor("x.counts", &[1, 1], &[1.0]);
        check(&b, "not \"imatrix\"");
        let mut b = GgufBuilder::new();
        b.tensor("x.in_sum2", &[1, 1], &[1.0])
            .tensor("x.counts", &[1, 1], &[1.0]);
        check(&b, "general.type is missing");
        check(&base(), "no tensors");
        let mut b = base();
        b.arr_str("imatrix.probe.tensors", &["a"])
            .tensor("x.in_sum2", &[1, 1], &[1.0])
            .tensor("x.counts", &[1, 1], &[1.0]);
        check(&b, "missing or is the wrong type");
        let mut b = base();
        b.arr_str("imatrix.probe.tensors", &["a", "b"])
            .arr_str("imatrix.probe.types", &["q2_K"])
            .arr_f64("imatrix.probe.dkl", &[0.1])
            .arr_f64("imatrix.probe.dkl_se", &[0.1])
            .arr_u32("imatrix.probe.tokens", &[1])
            .tensor("x.in_sum2", &[1, 1], &[1.0])
            .tensor("x.counts", &[1, 1], &[1.0]);
        check(&b, "rows");
        let mut b = base();
        b.u32("imatrix.chunk_count", 1);
        let cut = 24 + b.kv.len() - 2;
        let err = Imatrix::parse(&b.build()[..cut]).unwrap_err();
        assert!(err.0.contains("truncated"), "{err}");

        // Tensor data past the end of the file.
        let mut b = base();
        b.tensor("x.in_sum2", &[2, 1], &[1.0, 2.0])
            .tensor("x.counts", &[1, 1], &[1.0]);
        let mut bytes = b.build();
        bytes.truncate(bytes.len() - 32);
        let err = Imatrix::parse(&bytes).unwrap_err();
        assert!(err.0.contains("outside the file"), "{err}");

        // Version 1 and big-endian files.
        let mut v1 = base().build();
        v1[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(Imatrix::parse(&v1).unwrap_err().0.contains("v1"));
        let mut be = base().build();
        be[4..8].copy_from_slice(&3u32.to_be_bytes());
        assert!(Imatrix::parse(&be).unwrap_err().0.contains("big-endian"));
    }

    #[test]
    fn gguf_writer_round_trips_through_the_reader() {
        let mut m = Imatrix::new(vec!["calib_1024.txt".into()], 4, 256);
        m.entries.insert(
            "blk.0.attn_q.weight".into(),
            ImatrixEntry {
                sums: vec![1.5, 2.5, 0.0, 9.0],
                counts: vec![1024],
            },
        );
        m.entries.insert(
            "blk.0.ffn_gate_exps.weight".into(),
            ImatrixEntry {
                sums: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                counts: vec![3, 7],
            },
        );
        let bytes = m.to_gguf_bytes().unwrap();
        assert_eq!(&bytes[..4], b"GGUF");
        assert_eq!(Imatrix::parse(&bytes).unwrap(), m);

        m.probes = vec![ImatrixProbe {
            tensor: "blk.0.attn_q.weight".into(),
            kind: "q2_K".into(),
            dkl: 0.125,
            dkl_se: 0.5,
            tokens: 77,
        }];
        m.probe_chunk_size = 512;
        m.probe_chunk_count = 3;
        m.probe_dataset = "dev".into();
        let back = Imatrix::parse(&m.to_gguf_bytes().unwrap()).unwrap();
        assert_eq!(back, m);
        // Deterministic bytes.
        assert_eq!(m.to_gguf_bytes().unwrap(), m.to_gguf_bytes().unwrap());

        // The writer lays tensors out the way llama.cpp's gguf reader checks: each offset is the
        // padded size of the tensors before it.
        let rd = Imatrix::parse(&sample_gguf(false)).unwrap();
        assert_eq!(Imatrix::parse(&rd.to_gguf_bytes().unwrap()).unwrap(), rd);
    }

    #[test]
    fn llama_cpp_names_map_to_projection_inputs() {
        assert_eq!(
            parse_llama_cpp_name("blk.12.attn_v.weight"),
            Some((ImatrixInput::Qkv(12), 2))
        );
        assert_eq!(
            parse_llama_cpp_name("blk.0.attn_output.weight"),
            Some((ImatrixInput::AttnOut(0), 0))
        );
        assert_eq!(
            parse_llama_cpp_name("blk.3.ffn_up.weight"),
            Some((ImatrixInput::GateUp(3), 1))
        );
        assert_eq!(
            parse_llama_cpp_name("blk.3.ffn_down.weight"),
            Some((ImatrixInput::Down(3), 0))
        );
        assert_eq!(
            parse_llama_cpp_name("output.weight"),
            Some((ImatrixInput::LmHead, 0))
        );
        assert_eq!(
            parse_llama_cpp_name("token_embd.weight"),
            Some((ImatrixInput::LmHead, 1))
        );
        for other in [
            "blk.3.ffn_down_exps.weight",
            "blk.x.attn_q.weight",
            "blk..attn_q.weight",
            "blk.+1.attn_q.weight",
            "blk.1.attn_qkv.weight",
            "nextn.pre_projection.weight",
        ] {
            assert_eq!(parse_llama_cpp_name(other), None, "{other}");
        }
        for input in [
            ImatrixInput::Qkv(5),
            ImatrixInput::AttnOut(5),
            ImatrixInput::GateUp(5),
            ImatrixInput::Down(5),
            ImatrixInput::LmHead,
        ] {
            for tied in [false, true] {
                for (rank, name) in input.llama_cpp_names(tied).iter().enumerate() {
                    let (back, r) = parse_llama_cpp_name(name).unwrap();
                    assert_eq!(back, input);
                    if input != ImatrixInput::LmHead {
                        assert_eq!(r, rank);
                    }
                }
            }
        }
    }

    fn dense(sums: &[f32], count: i64) -> ImatrixEntry {
        ImatrixEntry {
            sums: sums.to_vec(),
            counts: vec![count],
        }
    }

    #[test]
    fn resolve_checks_widths_agreement_and_reports_coverage() {
        let mut m = Imatrix::new(Vec::new(), 1, 4);
        m.entries.insert(
            "blk.0.attn_q.weight".into(),
            dense(&[2.0, 4.0, 6.0, 8.0], 2),
        );
        m.entries.insert(
            "blk.0.attn_k.weight".into(),
            dense(&[2.0, 4.0, 6.0, 8.0], 2),
        );
        m.entries
            .insert("blk.0.ffn_down.weight".into(), dense(&[1.0; 8], 1));
        m.entries
            .insert("blk.1.ffn_down.weight".into(), dense(&[1.0; 8], 1));
        m.entries
            .insert("blk.0.ffn_gate_exps.weight".into(), dense(&[1.0; 4], 1));
        let expected = [
            (ImatrixInput::Qkv(0), 4),
            (ImatrixInput::Down(0), 8),
            (ImatrixInput::LmHead, 4),
        ];
        let r = m.resolve(&expected).unwrap();
        assert_eq!(r.inputs[&ImatrixInput::Qkv(0)], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(r.inputs[&ImatrixInput::Down(0)], vec![1.0; 8]);
        assert_eq!(
            r.used,
            vec![
                "blk.0.attn_k.weight",
                "blk.0.attn_q.weight",
                "blk.0.ffn_down.weight"
            ]
        );
        assert_eq!(
            r.unused,
            vec!["blk.0.ffn_gate_exps.weight", "blk.1.ffn_down.weight"]
        );
        assert_eq!(r.missing, vec![ImatrixInput::LmHead]);

        // A width mismatch is an error.
        let err = m
            .resolve(&[(ImatrixInput::Down(0), 16)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("has 8 columns"), "{err}");

        // q and k describe one input: they must agree.
        m.entries.insert(
            "blk.0.attn_k.weight".into(),
            dense(&[2.0, 4.0, 6.0, 9.0], 2),
        );
        let err = m.resolve(&expected).unwrap_err().to_string();
        assert!(err.contains("describe the same"), "{err}");

        // A zero token count is no data.
        m.entries.insert(
            "blk.0.attn_k.weight".into(),
            dense(&[2.0, 4.0, 6.0, 8.0], 0),
        );
        let err = m.resolve(&expected).unwrap_err().to_string();
        assert!(err.contains("no data"), "{err}");
    }

    #[test]
    fn block_mean_equals_the_diagonal_of_the_rotated_importance() {
        // Dense normalized Sylvester Walsh-Hadamard blocks, H = H^T, H H = I.
        fn hadamard(n: usize) -> Vec<f64> {
            let mut h = vec![1.0f64];
            let mut m = 1;
            while m < n {
                let mut next = vec![0.0; 4 * m * m];
                for i in 0..m {
                    for j in 0..m {
                        let v = h[i * m + j];
                        next[i * 2 * m + j] = v;
                        next[i * 2 * m + j + m] = v;
                        next[(i + m) * 2 * m + j] = v;
                        next[(i + m) * 2 * m + j + m] = -v;
                    }
                }
                h = next;
                m *= 2;
            }
            let s = 1.0 / (n as f64).sqrt();
            h.iter().map(|v| v * s).collect()
        }
        let block = 8usize;
        let k = 24usize;
        let d: Vec<f64> = (0..k).map(|j| 0.1 + (j * 7 % 11) as f64).collect();
        let h = hadamard(block);
        // Diagonal of R diag(d) R^T with R block-diagonal of H.
        let mut dense_diag = vec![0.0f64; k];
        for (j, out) in dense_diag.iter_mut().enumerate() {
            let b0 = j / block * block;
            for i in 0..block {
                let r = h[(j - b0) * block + i];
                *out += r * r * d[b0 + i];
            }
        }
        let rot = rotate_importance(&d, block);
        for (j, (r, want)) in rot.iter().zip(&dense_diag).enumerate() {
            assert!((r - want).abs() < 1e-12, "{j}");
        }
        // Total importance is preserved; block 1 is the identity.
        let sum = |v: &[f64]| v.iter().sum::<f64>();
        assert!((sum(&rot) - sum(&d)).abs() < 1e-9);
        assert_eq!(rotate_importance(&d, 1), d);
        // A trailing partial block stays as it is.
        let r = rotate_importance(&[1.0, 3.0, 5.0], 2);
        assert_eq!(r, vec![2.0, 2.0, 5.0]);
    }

    #[test]
    fn hessian_prior_is_the_folded_rotation_of_the_diagonal() {
        // Dense R diag(d) R^T with R block-diagonal of normalized Sylvester blocks, then folded.
        let (block, k) = (8usize, 24usize);
        let r = |i: usize, j: usize| -> f64 {
            if i / block != j / block {
                return 0.0;
            }
            let sign = if ((i % block) & (j % block)).count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign / (block as f64).sqrt()
        };
        let d: Vec<f64> = (0..k).map(|j| 0.1 + (j * 7 % 11) as f64).collect();
        let u: Vec<f64> = (0..k).map(|j| 0.5 + 0.1 * j as f64).collect();
        let p = HessianPrior::new(&d, block, Some(u.clone()));
        assert_eq!(p.len(), k);
        for i in 0..k {
            for j in 0..k {
                let want: f64 = (0..k).map(|t| r(i, t) * d[t] * r(j, t)).sum::<f64>() * u[i] * u[j];
                assert!((p.get(i, j) - want).abs() < 1e-12, "({i}, {j})");
            }
            assert_eq!(p.block_of(i), i / block * block..i / block * block + block);
        }
        // The diagonal is the block mean of rotate_importance, folded.
        let rot = rotate_importance(&d, block);
        for (j, v) in p.diag().iter().enumerate() {
            assert!((v - rot[j] * u[j] * u[j]).abs() < 1e-12, "{j}");
        }
        // Block 1, or a block that is not a power of two, is the diagonal itself.
        for b in [1usize, 6] {
            let p = HessianPrior::new(&d, b, None);
            assert_eq!(p.diag(), d);
            assert_eq!(p.get(0, 1), 0.0);
            assert_eq!(p.block_of(5), 5..6);
        }
        // Columns past the last whole block keep their diagonal and no off-diagonal terms.
        let p = HessianPrior::new(&[1.0, 3.0, 5.0], 2, None);
        assert_eq!(p.diag(), vec![2.0, 2.0, 5.0]);
        assert_eq!((p.get(0, 1), p.get(1, 2), p.get(2, 2)), (-1.0, 0.0, 5.0));
        assert_eq!(p.block_of(2), 2..3);
    }

    #[test]
    fn blend_normalizes_each_side_to_mean_one() {
        let imx = [1.0, 3.0];
        let calib = [10.0, 30.0, 0.0];
        assert_eq!(blend_importance(Some(&calib), &imx, 1.0), None);
        let calib = [30.0, 10.0];
        let b = blend_importance(Some(&calib), &imx, 0.25).unwrap();
        // calib / 20 = [1.5, 0.5], imx / 2 = [0.5, 1.5].
        assert_eq!(b, vec![0.75 * 1.5 + 0.25 * 0.5, 0.75 * 0.5 + 0.25 * 1.5]);
        assert_eq!(
            blend_importance(Some(&calib), &imx, 1.0).unwrap(),
            vec![0.5, 1.5]
        );
        assert_eq!(
            blend_importance(Some(&calib), &imx, 0.0).unwrap(),
            vec![1.5, 0.5]
        );
        // Without calibration the other side is uniform.
        assert_eq!(blend_importance(None, &imx, 0.5).unwrap(), vec![0.75, 1.25]);
        assert_eq!(blend_importance(None, &[0.0, 0.0], 1.0), None);
        assert_eq!(blend_importance(None, &[], 1.0), None);
    }
}
