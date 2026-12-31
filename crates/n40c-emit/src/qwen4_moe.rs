// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Calibrate, compile and evaluate `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) and
//! `Qwen3.5/3.6-35B-A3B` (`qwen3_5_moe` / `qwen3_5_moe_text`).
//!
//! Gated DeltaNet, full attention, shared expert and `lm_head` projections use standalone
//! PCIe NPU card `.n40` subgraphs. Routed expert projections use template `.n40` programs
//! with banked weight and parameter slabs (supporting heterogeneous width groups such as
//! W4 + W2 in the same layer). On `qwen4_moe`, 4-stream mHC (`Qwen4GatedResidual`) weights
//! are stored as compact per-row symmetric Q8 host tensors and the Layer-1 PLE n-gram table
//! is stored as symmetric block-32 INT2 (embedded or external `--ple-out` sidecar). On
//! `qwen3_5_moe`, the residual stream is single-stream with zero-centered RMSNorm host
//! tensors (`input_layernorm`, `post_attention_layernorm`, `final_norm`), `silu` GDN output
//! gating, no hyper-connections, and no PLE n-gram table.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use n40c_container::compile_timing::Stage;
use n40c_container::{NPU40_DRAM_BASE_ADDR, BinBlob, BlobKind, N40File};
use n40c_ext::{
    ArchComponentRef, ArchFamily, BundleEntryMeta, EntryKind, FEATURE_HADAMARD_BLOCK_V1,
    HostTensorDtype, LayerQuantMeta, N40PackBuilder, N40PackReader, N40PackValidator,
    QuantMethodTag, QuantScheme, TensorLayout, W6PlanesMeta, XyloArch, XyloDynParams, XyloExt,
    XyloIoHints, XyloQuant,
};
use n40c_quant::{
    NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, PortableMath, QuantizedWeight, WeightQuantMethod,
    quantize_gptq_from_activations_with_options, quantize_per_channel_minmax,
    quantize_per_channel_mse,
};
use n40c_sim::{load_sim_plan, plan::SimOpKind, validate_container};
use n40c_target::{Npu40GemmSpec, CoreMode, compile_npu40_gemm};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gemma4::{compute_shard_count_for_mode_resident_checked, shards_fit_resident_budget};
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, SafetensorEntry,
    apply_sigmoid_gate_inplace, argmax_f32, attention_step_f32, bf16_to_f32, check_a16_calib_entry,
    compute_per_channel_out_scales, cosine_f32, embed_token_rows, f16_to_f32,
    f32_slice_to_le_bytes, fwht_blocks_inplace, fwht_vecs, index_safetensors_dir,
    kl_divergence_logits, load_optional_pack_host_tensor, load_pack_hadamard_max_block,
    matmul_batch_f32 as llm_matmul_batch_f32, matrix_row_rms, matvec_f32, nll_for_target,
    o16_fallback_step, o16_out_step, partition_oc_shards, rms_norm_f32, rms_norm_heads_inplace,
    silu_f32, split_q_gate_f32,
};
use crate::ready_codes::{
    QWEN4_CODES_ENV, ReadyCodes, has_split_out_scales, has_static_out_scale, strict_from_env,
};
use crate::sim::{CachedNpu40Linear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

const BANK_STRIDE: u64 = 0x1_0000_0000;
const MAX_DDR_BANKS: usize = 4;

/// Magic bytes at the start of an external Qwen4 INT2-b32 symmetric PLE sidecar file.
pub const PLE_INT2_SIDECAR_MAGIC: [u8; 8] = *b"Q4PLE2B0";
/// Sidecar header length in bytes (64-byte aligned).
pub const PLE_INT2_SIDECAR_HEADER_BYTES: usize = 64;
/// Sidecar header format version.
pub const PLE_INT2_SIDECAR_VERSION: u32 = 1;
/// Maximum PLE INT2 byte size embedded directly inside `.n40pack` when `--ple-out` is omitted.
const MAX_EMBEDDED_PLE_BYTES: u64 = 128 * 1024 * 1024;

/// Per-layer `(gate_up_bits_per_expert, down_bits_per_expert)` overrides for heterogeneous MoE
/// expert width groups (e.g., hot experts at W4 + cold experts at W2 inside `MoeExpertBank`).
pub type Qwen4MoEExpertBitsMap = BTreeMap<usize, (Vec<u8>, Vec<u8>)>;

pub(crate) fn check_shape<T: PartialEq + std::fmt::Debug>(
    name: &str,
    got: &[T],
    expected: &[T],
) -> Result<()> {
    if got != expected {
        return Err(EmitError::Other(format!(
            "{name}: shape {got:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

/// Packed byte width per row of symmetric block-32 INT2 PLE (`40 B/row` for `row_dim = 128`).
#[inline]
pub const fn ple_int2_row_bytes(row_dim: usize) -> usize {
    (row_dim / 16) * 4 + (row_dim / 32) * 2
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.p_exp()
    } else {
        (1.0 + x.p_exp()).p_ln()
    }
}

fn swiglu_vec(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu_f32(g) * u)
        .collect()
}

fn matmul_batch_f32(w: &[f32], oc: usize, ic: usize, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    llm_matmul_batch_f32(xs, w, oc, ic)
}

pub(crate) fn quantize_rows_q8(mat: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; rows * cols];
    let mut scales = vec![1.0f32; rows];
    q8.par_chunks_mut(cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .for_each(|(r, (dst, scale_out))| {
            let row = &mat[r * cols..(r + 1) * cols];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let inv = 1.0 / sc;
            *scale_out = sc;
            for (d, &v) in dst.iter_mut().zip(row.iter()) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        });
    (q8, scales)
}

fn dequant_rows_q8_to_f32(q8: &[u8], scales: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let sc = scales[r];
        let src = &q8[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (d, &q) in dst.iter_mut().zip(src.iter()) {
            *d = f32::from(q as i8) * sc;
        }
    }
    out
}

// ============================================================================
// Pure 64-bit Integer N-Gram Hash & Symmetric Block-32 INT2 PLE Codec
// ============================================================================

/// Compute exact per-token n-gram table row indices using pure 64-bit integer multiply/XOR/modulo.
///
/// Matches `Qwen4MoeTextNGramEmbedding.forward` bit-for-bit across both multi-token prefill
/// (`len > 1`) and incremental single-token decode (`len == 1`), including `eos_token_id` segment
/// resets and Euclidean modulo (`i64::rem_euclid`) matching `torch.remainder`.
///
/// Returns `(row_ids [S][(ngram_size - 1) * heads_per_ngram], next_prev_context [ngram_size - 1])`.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_ngram_row_ids(
    token_ids: &[usize],
    layer_multipliers: &[i64],
    ngram_heads_vocab_sizes: &[i64],
    ngram_heads_offsets: &[i64],
    eos_token_id: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    prev_context: Option<&[i64]>,
) -> (Vec<Vec<usize>>, Vec<i64>) {
    let ctx_len = ngram_size.saturating_sub(1);
    let eos = eos_token_id as i64;
    let mut prev = vec![eos; ctx_len];
    if let Some(p) = prev_context {
        if p.len() >= ctx_len {
            prev.copy_from_slice(&p[p.len() - ctx_len..]);
        } else {
            let pad = ctx_len - p.len();
            prev[pad..].copy_from_slice(p);
        }
    }

    let mut history: Vec<i64> = Vec::with_capacity(ctx_len + token_ids.len());
    history.extend_from_slice(&prev);
    for &t in token_ids {
        history.push(t as i64);
    }

    let seq_len = history.len();
    let mut pos_in_seg = vec![0i64; seq_len];
    let mut prev_eos_inc = -1i64;
    for (p, &tok) in history.iter().enumerate() {
        let prev_eos = prev_eos_inc;
        let seg_start = prev_eos + 1;
        pos_in_seg[p] = (p as i64) - seg_start;
        if tok == eos {
            prev_eos_inc = p as i64;
        }
    }

    let total_heads = ctx_len * heads_per_ngram;
    let mut out = Vec::with_capacity(token_ids.len());
    let mut shifted = vec![0i64; ngram_size];

    for p in ctx_len..seq_len {
        shifted[0] = history[p];
        for (shift, sh_slot) in shifted.iter_mut().enumerate().skip(1) {
            let src_pos = (p as i64) - (shift as i64);
            let valid = pos_in_seg[p] >= (shift as i64) && src_pos >= 0;
            *sh_slot = if valid {
                history[src_pos as usize]
            } else {
                eos
            };
        }

        let mut row_ids = Vec::with_capacity(total_heads);
        for ngram in 2..=ngram_size {
            let s_idx = (ngram - 2) * heads_per_ngram;
            let mut mixed = shifted[0].wrapping_mul(layer_multipliers[0]);
            for k in 1..ngram {
                mixed ^= shifted[k].wrapping_mul(layer_multipliers[k]);
            }
            for h_i in 0..heads_per_ngram {
                let head = s_idx + h_i;
                let vsize = ngram_heads_vocab_sizes[head];
                let off = ngram_heads_offsets[head];
                let rid = mixed.rem_euclid(vsize) + off;
                row_ids.push(rid as usize);
            }
        }
        out.push(row_ids);
    }

    let next_prev = if ctx_len > 0 {
        history[seq_len - ctx_len..].to_vec()
    } else {
        Vec::new()
    };
    (out, next_prev)
}

/// Pack `[num_rows, row_dim]` FP32 PLE rows into 4-level symmetric L2-MSE optimal block-32 INT2.
pub fn pack_ple_int2_b32_sym(rows_f32: &[f32], num_rows: usize, row_dim: usize) -> Result<Vec<u8>> {
    if row_dim == 0 || !row_dim.is_multiple_of(32) {
        return Err(EmitError::Other(format!(
            "PLE row_dim must be a positive multiple of 32, got {row_dim}"
        )));
    }
    if rows_f32.len() != num_rows * row_dim {
        return Err(EmitError::Other(format!(
            "PLE input len {} != {num_rows} x {row_dim}",
            rows_f32.len()
        )));
    }
    let row_bytes = ple_int2_row_bytes(row_dim);
    let n_groups = row_dim / 32;
    let n_words = row_dim / 16;
    let mut out = vec![0u8; num_rows * row_bytes];

    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, dst)| {
            let row = &rows_f32[r * row_dim..(r + 1) * row_dim];
            let scales_off = n_words * 4;
            for g in 0..n_groups {
                let grp = &row[g * 32..(g + 1) * 32];
                let amax = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let mut sc = (amax / 1.85).max(1e-8);
                for _ in 0..3 {
                    let mut num = 0.0f32;
                    let mut den = 0.0f32;
                    for &v in grp {
                        let q = (v / sc + 2.0).floor().clamp(0.0, 3.0);
                        let lvl = q - 1.5;
                        num += v * lvl;
                        den += lvl * lvl;
                    }
                    sc = (num / den.max(1e-8)).max(1e-8);
                }
                let sc_bf16 = f32_to_bf16(sc);
                let scf = bf16_to_f32(sc_bf16).max(1e-8);
                for sub in 0..2 {
                    let mut word = 0u32;
                    for j in 0..16 {
                        let v = grp[sub * 16 + j];
                        let q = (v / scf + 2.0).floor().clamp(0.0, 3.0) as u32;
                        word |= (q & 3) << (2 * j);
                    }
                    let w_off = (g * 2 + sub) * 4;
                    dst[w_off..w_off + 4].copy_from_slice(&word.to_le_bytes());
                }
                let s_off = scales_off + g * 2;
                dst[s_off..s_off + 2].copy_from_slice(&sc_bf16.to_le_bytes());
            }
        });

    Ok(out)
}

/// Dequantize one packed symmetric block-32 INT2 PLE row into `dst[0..row_dim]`.
pub fn dequant_ple_int2_b32_sym_row(
    row_bytes: &[u8],
    row_dim: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row_dim == 0 || !row_dim.is_multiple_of(32) {
        return Err(EmitError::Other(format!(
            "PLE row_dim must be a positive multiple of 32, got {row_dim}"
        )));
    }
    let expected = ple_int2_row_bytes(row_dim);
    if row_bytes.len() < expected || dst.len() < row_dim {
        return Err(EmitError::Other(format!(
            "PLE dequant buffer too small (bytes={} < {expected}, dst={} < {row_dim})",
            row_bytes.len(),
            dst.len()
        )));
    }
    let n_groups = row_dim / 32;
    let scales_off = (row_dim / 16) * 4;
    for g in 0..n_groups {
        let s_off = scales_off + g * 2;
        let sc = bf16_to_f32(u16::from_le_bytes([row_bytes[s_off], row_bytes[s_off + 1]]));
        for sub in 0..2 {
            let w_off = (g * 2 + sub) * 4;
            let word = u32::from_le_bytes([
                row_bytes[w_off],
                row_bytes[w_off + 1],
                row_bytes[w_off + 2],
                row_bytes[w_off + 3],
            ]);
            let base = g * 32 + sub * 16;
            for j in 0..16 {
                let q = ((word >> (2 * j)) & 3) as f32;
                dst[base + j] = (q - 1.5) * sc;
            }
        }
    }
    Ok(())
}

/// Build the 64-byte header for a Qwen4 INT2-b32 symmetric PLE sidecar file.
pub fn encode_ple_int2_sidecar_header(
    num_rows: u64,
    row_dim: usize,
) -> [u8; PLE_INT2_SIDECAR_HEADER_BYTES] {
    let mut hdr = [0u8; PLE_INT2_SIDECAR_HEADER_BYTES];
    hdr[0..8].copy_from_slice(&PLE_INT2_SIDECAR_MAGIC);
    hdr[8..12].copy_from_slice(&PLE_INT2_SIDECAR_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&(row_dim as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&num_rows.to_le_bytes());
    hdr[24..28].copy_from_slice(&(ple_int2_row_bytes(row_dim) as u32).to_le_bytes());
    hdr
}

/// Serialize a complete in-memory PLE INT2-b32 sidecar (`64 B header + packed_rows`).
pub fn encode_ple_int2_sidecar_bytes(num_rows: u64, row_dim: usize, packed_rows: &[u8]) -> Vec<u8> {
    let hdr = encode_ple_int2_sidecar_header(num_rows, row_dim);
    let mut out = Vec::with_capacity(PLE_INT2_SIDECAR_HEADER_BYTES + packed_rows.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(packed_rows);
    out
}

/// Write a PLE INT2-b32 sidecar file (`64 B header + packed_rows`) to `path`.
pub fn write_ple_int2_sidecar(
    path: &Path,
    num_rows: u64,
    row_dim: usize,
    packed_rows: &[u8],
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| EmitError::Other(format!("creating {}: {e}", parent.display())))?;
    }
    let file = File::create(path)
        .map_err(|e| EmitError::Other(format!("creating {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    let hdr = encode_ple_int2_sidecar_header(num_rows, row_dim);
    w.write_all(&hdr)
        .map_err(|e| EmitError::Other(format!("writing PLE header: {e}")))?;
    w.write_all(packed_rows)
        .map_err(|e| EmitError::Other(format!("writing PLE payload: {e}")))?;
    w.flush()
        .map_err(|e| EmitError::Other(format!("flushing PLE sidecar: {e}")))?;
    Ok(())
}

// ============================================================================
// Exact FP32 Math: mHC (Qwen4GatedResidual), PLE, Sigmoid-GDN, Full Attn, MoE
// ============================================================================

struct HcWeights {
    /// Pre-baked `1.0 + hc_norm.weight`, layout `[hc_count * H]`.
    norm_gamma: Vec<f32>,
    /// `[hc_lowrank, hc_count * H]`.
    w_down: Vec<f32>,
    /// `[hc_count * H, hc_lowrank]`.
    w_up: Vec<f32>,
    /// Optional `[hc_count, hc_count * H]` (`None` on final `hyper_connection_mixer`).
    block_inject: Option<Vec<f32>>,
}

impl HcWeights {
    /// Exact port of `Qwen4GatedResidual::route_decode` on one token `hyper [hc_count * H]`.
    fn route_one(
        &self,
        hyper: &[f32],
        hc_count: usize,
        h: usize,
        lowrank: usize,
        eps: f32,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let total = hc_count * h;
        let inv_hc = 1.0 / (hc_count as f32);
        let mut normed = vec![0.0f32; total];
        for c in 0..hc_count {
            let n = rms_norm_f32(
                &hyper[c * h..(c + 1) * h],
                &self.norm_gamma[c * h..(c + 1) * h],
                eps,
            );
            normed[c * h..(c + 1) * h].copy_from_slice(&n);
        }
        let down_lr = matvec_f32(&normed, &self.w_down, lowrank, total);
        let act_lr: Vec<f32> = down_lr.iter().map(|&v| silu_f32(v * inv_hc)).collect();
        let up_logits = matvec_f32(&act_lr, &self.w_up, total, lowrank);

        let mut mixed = vec![0.0f32; h];
        for c in 0..hc_count {
            let u_c = &up_logits[c * h..(c + 1) * h];
            let n_c = &normed[c * h..(c + 1) * h];
            for d in 0..h {
                mixed[d] += sigmoid_f32(u_c[d]) * n_c[d];
            }
        }
        for v in &mut mixed {
            *v *= inv_hc;
        }

        let inject = self.block_inject.as_ref().map(|w_inj| {
            let raw = matvec_f32(&normed, w_inj, hc_count, total);
            raw.iter()
                .map(|&v| 2.0 * sigmoid_f32(v * inv_hc))
                .collect::<Vec<f32>>()
        });
        (mixed, inject)
    }

    fn inject_one(
        hyper: &mut [f32],
        branch_out: &[f32],
        inject: &[f32],
        hc_count: usize,
        h: usize,
    ) {
        for (c, &inj_c) in inject.iter().enumerate().take(hc_count) {
            let dst = &mut hyper[c * h..(c + 1) * h];
            for (d, &b) in dst.iter_mut().zip(branch_out.iter()) {
                *d += inj_c * b;
            }
        }
    }
}

struct PleLayerWeights {
    /// `[hc_count * H, ple_embed_dim]`
    key_proj: Vec<f32>,
    /// `[H, ple_embed_dim]`
    value_proj: Vec<f32>,
    /// Pre-baked `1.0 + norm_key.weight` `[hc_count * H]`
    gamma_key: Vec<f32>,
    /// Pre-baked `1.0 + norm_query.weight` `[hc_count * H]`
    gamma_query: Vec<f32>,
    /// Pre-baked `1.0 + norm_conv.weight` `[hc_count * H]`
    gamma_conv: Vec<f32>,
    /// `[hc_count * H, conv_kernel_size]` (tap 0 oldest `t-9`, tap `k-1` newest `t`)
    conv1d_w: Vec<f32>,
    layer_multipliers: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    ngram_heads_offsets: Vec<i64>,
}

/// Exact port of `Qwen4PLELayer::step_decode` for one token, mutating `conv_ring` (`state_len`
/// slots of `[hc_count * H]`) and adding the PLE delta into `hyper [hc_count * H]`.
#[allow(clippy::too_many_arguments)]
fn ple_step_inplace(
    hyper: &mut [f32],
    emb_row: &[f32],
    ple: &PleLayerWeights,
    conv_ring: &mut [Vec<f32>],
    hc_count: usize,
    h: usize,
    ple_embed_dim: usize,
    conv_k: usize,
    conv_dilation: usize,
    eps: f32,
) {
    let total = hc_count * h;
    let inv_sqrt_h = (h as f32).sqrt().recip();

    let key_flat = matvec_f32(emb_row, &ple.key_proj, total, ple_embed_dim);
    let val_row = matvec_f32(emb_row, &ple.value_proj, h, ple_embed_dim);

    let mut sig_g = vec![0.0f32; hc_count];
    for c in 0..hc_count {
        let kn = rms_norm_f32(
            &key_flat[c * h..(c + 1) * h],
            &ple.gamma_key[c * h..(c + 1) * h],
            eps,
        );
        let qn = rms_norm_f32(
            &hyper[c * h..(c + 1) * h],
            &ple.gamma_query[c * h..(c + 1) * h],
            eps,
        );
        let dot: f64 = kn
            .iter()
            .zip(qn.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let gate_raw = (dot as f32) * inv_sqrt_h;
        let abs_g = gate_raw.abs().max(1e-6);
        let sgn_g = if gate_raw > 0.0 {
            1.0f32
        } else if gate_raw < 0.0 {
            -1.0f32
        } else {
            0.0f32
        };
        sig_g[c] = sigmoid_f32(sgn_g * abs_g.sqrt());
    }

    let mut gated = vec![0.0f32; total];
    let mut gated_normed = vec![0.0f32; total];
    for c in 0..hc_count {
        let g_c = sig_g[c];
        let dst = &mut gated[c * h..(c + 1) * h];
        for (d, &v) in dst.iter_mut().zip(val_row.iter()) {
            *d = g_c * v;
        }
        let cn = rms_norm_f32(dst, &ple.gamma_conv[c * h..(c + 1) * h], eps);
        gated_normed[c * h..(c + 1) * h].copy_from_slice(&cn);
    }

    for ch in 0..total {
        let cw = &ple.conv1d_w[ch * conv_k..(ch + 1) * conv_k];
        let mut acc = gated_normed[ch] * cw[conv_k - 1];
        for (tap, &w_tap) in cw.iter().take(conv_k - 1).enumerate() {
            let slot_idx = tap * conv_dilation;
            acc += conv_ring[slot_idx][ch] * w_tap;
        }
        hyper[ch] += gated[ch] + silu_f32(acc);
    }

    let state_len = conv_ring.len();
    if state_len > 0 {
        conv_ring.rotate_left(1);
        conv_ring[state_len - 1].copy_from_slice(&gated_normed);
    }
}

/// Exact float32 causal Gated DeltaNet chunk evaluation supporting Qwen4's **sigmoid** `z` gate
/// (`use_sigmoid_gate = true`) as well as Qwen3.5's `silu` gate (`use_sigmoid_gate = false`).
#[allow(clippy::too_many_arguments)]
fn qwen4_gdn_chunk_f32(
    raw_qkv: &[Vec<f32>],
    zs: &[Vec<f32>],
    a_vals: &[Vec<f32>],
    b_vals: &[Vec<f32>],
    conv1d_w: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    conv_k: usize,
    eps: f32,
    use_sigmoid_gate: bool,
) -> Vec<Vec<f32>> {
    let seq_len = raw_qkv.len();
    let key_dim = hk * dk;
    let val_dim = hv * dv;
    let conv_dim = 2 * key_dim + val_dim;
    let rep = (hv / hk.max(1)).max(1);
    let q_scale = (dk as f32).sqrt().recip();

    let mixed: Vec<Vec<f32>> = (0..seq_len)
        .into_par_iter()
        .map(|t| {
            let mut dst = vec![0.0f32; conv_dim];
            for c in 0..conv_dim {
                let cw = &conv1d_w[c * conv_k..(c + 1) * conv_k];
                let mut acc = 0.0f32;
                for (j, &w_j) in cw.iter().enumerate() {
                    let src_t = (t as isize) - ((conv_k - 1 - j) as isize);
                    if src_t >= 0 {
                        acc += raw_qkv[src_t as usize][c] * w_j;
                    }
                }
                dst[c] = silu_f32(acc);
            }
            dst
        })
        .collect();

    let per_head: Vec<Vec<Vec<f32>>> = (0..hv)
        .into_par_iter()
        .map(|h_idx| {
            let kh = h_idx / rep;
            let mut state = vec![0.0f32; dk * dv];
            let mut q_normed = vec![0.0f32; dk];
            let mut k_normed = vec![0.0f32; dk];
            let mut kv_mem = vec![0.0f32; dv];
            let mut y_head = vec![0.0f32; dv];
            let mut head_outs = Vec::with_capacity(seq_len);

            for t in 0..seq_len {
                let m = &mixed[t];
                let z_h = &zs[t][h_idx * dv..(h_idx + 1) * dv];
                let q_raw = &m[kh * dk..(kh + 1) * dk];
                let k_raw = &m[key_dim + kh * dk..key_dim + (kh + 1) * dk];
                let v_raw = &m[2 * key_dim + h_idx * dv..2 * key_dim + (h_idx + 1) * dv];

                let q_ss: f64 = q_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
                for i in 0..dk {
                    q_normed[i] = q_raw[i] * q_inv;
                }
                let k_ss: f64 = k_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
                for i in 0..dk {
                    k_normed[i] = k_raw[i] * k_inv;
                }

                let beta = sigmoid_f32(b_vals[t][h_idx]);
                let g = -a_log[h_idx].p_exp() * softplus_f32(a_vals[t][h_idx] + dt_bias[h_idx]);
                let decay = g.p_exp();

                for s in &mut state {
                    *s *= decay;
                }
                kv_mem.fill(0.0);
                for i in 0..dk {
                    let ki = k_normed[i];
                    let row = &state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        kv_mem[j] += row[j] * ki;
                    }
                }
                for i in 0..dk {
                    let ki = k_normed[i];
                    let row = &mut state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        let delta_j = (v_raw[j] - kv_mem[j]) * beta;
                        row[j] += ki * delta_j;
                    }
                }
                y_head.fill(0.0);
                for i in 0..dk {
                    let qi = q_normed[i];
                    let row = &state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        y_head[j] += row[j] * qi;
                    }
                }

                // One-centered RMSNorm(y_head, norm_w, eps) * gate(z_head)
                let y_ms: f64 = y_head
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / (dv as f64);
                let y_inv = (y_ms + f64::from(eps)).sqrt().recip() as f32;
                let mut dst_h = vec![0.0f32; dv];
                for j in 0..dv {
                    let gate = if use_sigmoid_gate {
                        sigmoid_f32(z_h[j])
                    } else {
                        silu_f32(z_h[j])
                    };
                    dst_h[j] = (y_head[j] * y_inv * norm_w[j]) * gate;
                }
                head_outs.push(dst_h);
            }
            head_outs
        })
        .collect();

    let mut out = vec![vec![0.0f32; val_dim]; seq_len];
    for (h_idx, head_outs) in per_head.into_iter().enumerate() {
        for (t, dst_h) in head_outs.into_iter().enumerate() {
            out[t][h_idx * dv..(h_idx + 1) * dv].copy_from_slice(&dst_h);
        }
    }
    out
}

fn partial_rope_inplace(
    x: &mut [f32],
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    rope_theta: f64,
) {
    let rot_half = rotary_dim / 2;
    if rot_half == 0 {
        return;
    }
    let mut cos = Vec::with_capacity(rot_half);
    let mut sin = Vec::with_capacity(rot_half);
    for i in 0..rot_half {
        let inv_freq = rope_theta
            .p_powf(2.0 * (i as f64) / (rotary_dim as f64))
            .recip();
        let angle = (pos as f64) * inv_freq;
        cos.push(angle.p_cos() as f32);
        sin.push(angle.p_sin() as f32);
    }
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..rot_half {
            let x1 = head[i];
            let x2 = head[i + rot_half];
            head[i] = x1 * cos[i] - x2 * sin[i];
            head[i + rot_half] = x2 * cos[i] + x1 * sin[i];
        }
    }
}

fn full_attention_chunks(
    cfg: &Qwen4MoEConfig,
    chunk_lens: &[usize],
    [q_raws, k_raws, v_raws]: [&[Vec<f32>]; 3],
    [q_norm, k_norm]: [Option<&[f32]>; 2],
) -> Vec<Vec<f32>> {
    let rot_dim = cfg.rotary_dim();
    let eps = cfg.rms_norm_eps;
    let mut attns = Vec::with_capacity(q_raws.len());
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut kc = Vec::with_capacity(clen);
        let mut vc = Vec::with_capacity(clen);
        for pos in 0..clen {
            let idx = cursor + pos;
            let (mut q, q_gate) = if cfg.attn_output_gate {
                let (q_s, g_s) =
                    split_q_gate_f32(&q_raws[idx], cfg.num_attention_heads, cfg.head_dim);
                (q_s, Some(g_s))
            } else {
                (q_raws[idx].clone(), None)
            };
            let mut k = k_raws[idx].clone();
            if let Some(qn) = q_norm {
                rms_norm_heads_inplace(&mut q, qn, eps);
            }
            if let Some(kn) = k_norm {
                rms_norm_heads_inplace(&mut k, kn, eps);
            }
            partial_rope_inplace(&mut q, cfg.head_dim, rot_dim, pos, cfg.rope_theta);
            partial_rope_inplace(&mut k, cfg.head_dim, rot_dim, pos, cfg.rope_theta);
            kc.push(k);
            vc.push(v_raws[idx].clone());
            let mut attn = attention_step_f32(
                &q,
                &kc,
                &vc,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            );
            if let Some(ref g) = q_gate {
                apply_sigmoid_gate_inplace(&mut attn, g);
            }
            attns.push(attn);
        }
        cursor += clen;
    }
    attns
}

/// Deterministic `SoftmaxTopK` host router matching `npu40_ext::moe_dispatch::MoeRouter`.
fn route_softmax_topk_f32(
    x: &[f32],
    router_w: &[f32],
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> Vec<(usize, f32)> {
    let h = x.len();
    let mut logits = Vec::with_capacity(num_experts);
    let mut max_l = f32::NEG_INFINITY;
    for e in 0..num_experts {
        let row = &router_w[e * h..(e + 1) * h];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        max_l = max_l.max(dot);
        logits.push(dot);
    }
    let mut sum_e = 0.0f64;
    let mut probs = Vec::with_capacity(num_experts);
    for &l in &logits {
        let p = (l - max_l).p_exp();
        sum_e += f64::from(p);
        probs.push(p);
    }
    let inv_sum = (1.0 / sum_e.max(1e-30)) as f32;
    for p in &mut probs {
        *p *= inv_sum;
    }
    let mut order: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    order.truncate(top_k);
    let denom: f32 = if norm_topk_prob {
        order.iter().map(|(_, w)| *w).sum::<f32>().max(1e-20)
    } else {
        1.0
    };
    order.into_iter().map(|(e, w)| (e, w / denom)).collect()
}

// ============================================================================
// Wire-Compatible MoE & PLE Metadata (mirrors `npu40_ext`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MoeGroupMeta {
    pub(crate) bits: u8,
    pub(crate) template_n40: String,
    pub(crate) expert_ids: Vec<usize>,
    pub(crate) weg_entries: [Option<String>; MAX_DDR_BANKS],
    pub(crate) weg_per_expert_bytes: [usize; MAX_DDR_BANKS],
    pub(crate) prm_entry: String,
    pub(crate) prm_per_expert_bytes: usize,
    pub(crate) out_scales_entry: String,
    pub(crate) out_scales_per_expert: usize,
    pub(crate) max_w_l2_entry: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MoeBankMeta {
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) groups: Vec<MoeGroupMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MoeLayerMeta {
    pub(crate) version: u32,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) moe_intermediate_size: usize,
    pub(crate) shared_intermediate_size: usize,
    pub(crate) routed_scaling_factor: f32,
    pub(crate) norm_topk_prob: bool,
    pub(crate) scoring: String,
    pub(crate) activation: Value,
    pub(crate) up_bank: MoeBankMeta,
    pub(crate) down_bank: MoeBankMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Qwen4PleMeta {
    version: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
    ple_embed_dim: usize,
    row_dim: usize,
    conv_kernel_size: usize,
    conv_dilation: usize,
    total_rows: u64,
    embedded_table: bool,
    layer_multipliers: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    ngram_heads_offsets: Vec<i64>,
}

// ============================================================================
// Configuration & Detection
// ============================================================================

/// Returns `true` when `config_path` describes a `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`)
/// checkpoint.
pub fn is_qwen4_moe_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    let check_mt = |obj: &Value| {
        obj.get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| {
                let low = s.to_ascii_lowercase();
                low == "qwen4_moe" || low == "qwen4_moe_text"
            })
    };
    if check_mt(&v) || v.get("text_config").is_some_and(check_mt) {
        return true;
    }
    v.get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|s| s.to_ascii_lowercase().contains("qwen4moe"))
        })
}

/// Returns `true` when `config_path` describes a `Qwen3.5/3.6-MoE` (`qwen3_5_moe` /
/// `qwen3_5_moe_text`) checkpoint.
pub fn is_qwen35_moe_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    let check_mt = |obj: &Value| {
        obj.get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| {
                let low = s.to_ascii_lowercase();
                low == "qwen3_5_moe" || low == "qwen3_5_moe_text"
            })
    };
    if check_mt(&v) || v.get("text_config").is_some_and(check_mt) {
        return true;
    }
    v.get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|s| s.to_ascii_lowercase().contains("qwen3_5moe"))
        })
}

/// Parsed configuration for `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) and
/// `Qwen3.5/3.6-35B-A3B` (`qwen3_5_moe` / `qwen3_5_moe_text`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4MoEConfig {
    pub model_name: String,
    pub model_type: String,
    pub tensor_prefix: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    #[serde(rename = "eos_token_id")]
    pub eos_token_ids: Vec<u32>,
    pub layer_types: Vec<String>,
    // mHC hyper-connections (present on Qwen4-MoE, absent on Qwen3.5/3.6-MoE)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hc_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hc_lowrank: Option<usize>,
    // GDN linear attention
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gate_type: Option<String>,
    // Full attention
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    // MoE + gated shared expert
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    // Host PLE (present on Qwen4-MoE, absent on Qwen3.5/3.6-MoE)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_embed_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_conv_kernel_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_conv_dilation: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heads_per_ngram: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_ngram_parts: Option<usize>,
}

impl Qwen4MoEConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing Qwen4/3.5-MoE config: {e}")))?;
        let has_text_cfg = top.get("text_config").is_some_and(Value::is_object);
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let parse_model_type = |obj: &Value, label: &str| -> Result<Option<bool>> {
            match obj.get("model_type").filter(|val| !val.is_null()) {
                None => Ok(None),
                Some(val) => {
                    let mt = val.as_str().ok_or_else(|| {
                        EmitError::Other(format!("config field '{label}' must be a string"))
                    })?;
                    if mt.is_empty() {
                        return Ok(None);
                    }
                    match mt.to_ascii_lowercase().as_str() {
                        "qwen4_moe" | "qwen4_moe_text" => Ok(Some(false)),
                        "qwen3_5_moe" | "qwen3_5_moe_text" => Ok(Some(true)),
                        _ => Err(EmitError::Other(format!(
                            "unsupported {label} '{mt}' (expected 'qwen4_moe', 'qwen4_moe_text', 'qwen3_5_moe', or 'qwen3_5_moe_text')"
                        ))),
                    }
                }
            }
        };
        let text_mt = parse_model_type(v, "model_type")?;
        let top_mt = if has_text_cfg {
            parse_model_type(&top, "model_type")?
        } else {
            None
        };
        let is_qwen35_moe = match (text_mt, top_mt) {
            (Some(a), Some(b)) if a != b => {
                return Err(EmitError::Other(
                    "conflicting top-level model_type and text_config.model_type".into(),
                ));
            }
            (Some(a), _) | (None, Some(a)) => a,
            (None, None) => top
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|s| s.to_ascii_lowercase().contains("qwen3_5moe"))
                }),
        };

        let integer = |key: &str| -> Result<Option<usize>> {
            v.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            EmitError::Other(format!(
                                "config field '{key}' must be an unsigned integer"
                            ))
                        })
                })
                .transpose()
        };
        let required = |key: &str| {
            integer(key)?
                .ok_or_else(|| EmitError::Other(format!("missing required config field '{key}'")))
        };
        let number = |obj: &Value, key: &str| -> Result<Option<f64>> {
            obj.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_f64().ok_or_else(|| {
                        EmitError::Other(format!("config field '{key}' must be a number"))
                    })
                })
                .transpose()
        };
        let boolean = |obj: &Value, key: &str| -> Result<Option<bool>> {
            obj.get(key)
                .filter(|val| !val.is_null())
                .map(|val| {
                    val.as_bool().ok_or_else(|| {
                        EmitError::Other(format!("config field '{key}' must be a boolean"))
                    })
                })
                .transpose()
        };
        let set = |key: &str| v.get(key).filter(|x| !x.is_null());

        for (key, supported) in [
            ("hidden_act", serde_json::json!("silu")),
            ("attention_bias", serde_json::json!(false)),
            ("mlp_bias", serde_json::json!(false)),
        ] {
            if let Some(got) = set(key)
                && *got != supported
            {
                return Err(EmitError::Other(format!(
                    "Qwen4-MoE: {key} {got} is not supported, only {supported}"
                )));
            }
        }
        if let Some(step) = integer("decoder_sparse_step")?
            && step != 1
        {
            return Err(EmitError::Other(format!(
                "Qwen4/3.5-MoE: decoder_sparse_step {step} is not supported, only 1"
            )));
        }
        if let Some(val) = set("mlp_only_layers") {
            let arr = val.as_array().ok_or_else(|| {
                EmitError::Other("Qwen4/3.5-MoE: mlp_only_layers must be an array".into())
            })?;
            if !arr.is_empty() {
                return Err(EmitError::Other(
                    "Qwen4/3.5-MoE: non-empty mlp_only_layers is not supported".into(),
                ));
            }
        }
        if set("rope_scaling").is_some() {
            return Err(EmitError::Other(
                "Qwen4-MoE: rope_scaling is not supported".into(),
            ));
        }
        let rope_parameters = set("rope_parameters").unwrap_or(&Value::Null);
        if !rope_parameters.is_null() && !rope_parameters.is_object() {
            return Err(EmitError::Other(
                "Qwen4-MoE: rope_parameters must be a JSON object".into(),
            ));
        }
        if let Some(kind) = rope_parameters.get("rope_type").filter(|x| !x.is_null())
            && kind != "default"
        {
            return Err(EmitError::Other(format!(
                "Qwen4-MoE: rope_type {kind} is not supported"
            )));
        }

        let hidden_size = required("hidden_size")?;
        let num_hidden_layers = required("num_hidden_layers")?;
        let vocab_size = required("vocab_size")?;
        let default_pos = if is_qwen35_moe { 262_144 } else { 1_048_576 };
        let max_position_embeddings = integer("max_position_embeddings")?.unwrap_or(default_pos);
        let rms_norm_eps = number(v, "rms_norm_eps")?.unwrap_or(1e-6) as f32;
        let tie_word_embeddings = boolean(v, "tie_word_embeddings")?
            .or(boolean(&top, "tie_word_embeddings")?)
            .unwrap_or(false);
        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .and_then(Value::as_u64)
            .map(|x| x as u32);
        let mut eos_token_ids = Vec::new();
        let mut push_eos = |id: u64| {
            let id = id as u32;
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        };
        let eos_val = v
            .get("eos_token_id")
            .or_else(|| top.get("eos_token_id"))
            .or_else(|| v.get("eos_token_ids"));
        match eos_val {
            Some(Value::Number(n)) => n.as_u64().into_iter().for_each(&mut push_eos),
            Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_u64).for_each(push_eos),
            _ => {}
        }

        let layer_types: Vec<String> = match set("layer_types") {
            Some(raw_types) => {
                let arr = raw_types.as_array().ok_or_else(|| {
                    EmitError::Other("Qwen4-MoE: layer_types must be an array of strings".into())
                })?;
                let mut parsed = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        EmitError::Other("Qwen4-MoE: layer_types entries must be strings".into())
                    })?;
                    parsed.push(s.to_string());
                }
                parsed
            }
            None => {
                let interval = integer("full_attention_interval")?.unwrap_or(4).max(1);
                (0..num_hidden_layers)
                    .map(|l| {
                        if (l + 1).is_multiple_of(interval) {
                            "full_attention".to_string()
                        } else {
                            "linear_attention".to_string()
                        }
                    })
                    .collect()
            }
        };

        let hc_count = match integer("hc_count")? {
            Some(c) => Some(c),
            None => (!is_qwen35_moe).then_some(4),
        };
        let hc_lowrank = match integer("hc_lowrank")? {
            Some(r) => Some(r),
            None => (!is_qwen35_moe).then_some(256),
        };

        let linear_num_key_heads = integer("linear_num_key_heads")?.unwrap_or(16);
        let linear_num_value_heads = integer("linear_num_value_heads")?.unwrap_or(32);
        let linear_key_head_dim = integer("linear_key_head_dim")?.unwrap_or(128);
        let linear_value_head_dim = integer("linear_value_head_dim")?.unwrap_or(128);
        let linear_conv_kernel_dim = integer("linear_conv_kernel_dim")?.unwrap_or(4);
        let output_gate_type = match set("output_gate_type") {
            Some(val) => Some(
                val.as_str()
                    .ok_or_else(|| {
                        EmitError::Other("Qwen4-MoE: output_gate_type must be a string".into())
                    })?
                    .to_string(),
            ),
            None => (!is_qwen35_moe).then(|| "sigmoid".to_string()),
        };

        let num_attention_heads = integer("num_attention_heads")?.unwrap_or(16);
        let num_key_value_heads = integer("num_key_value_heads")?.unwrap_or(2);
        let head_dim = integer("head_dim")?.unwrap_or(256);
        let attn_output_gate = boolean(v, "attn_output_gate")?.unwrap_or(true);
        let partial_rotary_factor = number(rope_parameters, "partial_rotary_factor")?
            .or(number(v, "partial_rotary_factor")?)
            .unwrap_or(0.25);
        let rope_theta = number(rope_parameters, "rope_theta")?
            .or(number(v, "rope_theta")?)
            .unwrap_or(10_000_000.0);

        let num_experts = integer("num_experts")?.unwrap_or(256);
        let num_experts_per_tok = integer("num_experts_per_tok")?.unwrap_or(8);
        let moe_intermediate_size = integer("moe_intermediate_size")?.unwrap_or(512);
        let shared_expert_intermediate_size =
            integer("shared_expert_intermediate_size")?.unwrap_or(512);
        let norm_topk_prob = boolean(v, "norm_topk_prob")?.unwrap_or(true);

        let ple_layer_ids: Vec<usize> = match set("ple_layer_ids") {
            Some(val) => {
                let arr = val.as_array().ok_or_else(|| {
                    EmitError::Other("Qwen4-MoE: ple_layer_ids must be an array".into())
                })?;
                let mut ids = Vec::with_capacity(arr.len());
                for item in arr {
                    let id = item
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            EmitError::Other(
                                "Qwen4-MoE: ple_layer_ids entries must be unsigned integers".into(),
                            )
                        })?;
                    ids.push(id);
                }
                ids
            }
            None => Vec::new(),
        };
        let has_ple = !ple_layer_ids.is_empty();
        let ple_opt = |key: &str, default: usize| -> Result<Option<usize>> {
            match integer(key)? {
                Some(val) => Ok(Some(val)),
                None => Ok(has_ple.then_some(default)),
            }
        };
        let ple_embed_dim = ple_opt("ple_embed_dim", hidden_size)?;
        let ple_conv_kernel_size = ple_opt("ple_conv_kernel_size", 4)?;
        let ple_conv_dilation = ple_opt("ple_conv_dilation", 3)?;
        let ngram_size = ple_opt("ngram_size", 3)?;
        let heads_per_ngram = ple_opt("heads_per_ngram", 8)?;
        let split_ngram_parts = ple_opt("split_ngram_parts", 1)?;

        let tensor_prefix = v
            .get("tensor_prefix")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                if has_text_cfg {
                    "model.language_model".to_string()
                } else {
                    "model".to_string()
                }
            });
        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();
        let model_type = if is_qwen35_moe {
            "qwen3_5_moe_text".to_string()
        } else {
            "qwen4_moe_text".to_string()
        };

        let config = Self {
            model_name,
            model_type,
            tensor_prefix,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            layer_types,
            hc_count,
            hc_lowrank,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            output_gate_type,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_output_gate,
            partial_rotary_factor,
            rope_theta,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ple_conv_dilation,
            ngram_size,
            heads_per_ngram,
            split_ngram_parts,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&txt, fallback_name)
    }

    fn hc_dims(&self) -> Result<Option<(usize, usize)>> {
        match (self.hc_count, self.hc_lowrank) {
            (Some(hc), Some(lr)) if hc > 0 && lr > 0 => Ok(Some((hc, lr))),
            (None, None) => Ok(None),
            _ => Err(EmitError::Other(
                "invalid hyper-connection dimensions (hc_count and hc_lowrank must both be positive or both omitted)".into(),
            )),
        }
    }

    fn ple_dims(&self) -> Result<(usize, usize, usize, usize, usize)> {
        let missing = |field: &str| {
            EmitError::Other(format!(
                "PLE configuration missing required field '{field}'"
            ))
        };
        Ok((
            self.ple_embed_dim.ok_or_else(|| missing("ple_embed_dim"))?,
            self.ple_conv_kernel_size
                .ok_or_else(|| missing("ple_conv_kernel_size"))?,
            self.ple_conv_dilation
                .ok_or_else(|| missing("ple_conv_dilation"))?,
            self.ngram_size.ok_or_else(|| missing("ngram_size"))?,
            self.heads_per_ngram
                .ok_or_else(|| missing("heads_per_ngram"))?,
        ))
    }

    fn validate(&self) -> Result<()> {
        let checked_mul = |a: usize, b: usize, label: &str| -> Result<usize> {
            a.checked_mul(b)
                .ok_or_else(|| EmitError::Other(format!("Qwen4/3.5-MoE: {label} overflows")))
        };
        let checked_add = |a: usize, b: usize, label: &str| -> Result<usize> {
            a.checked_add(b)
                .ok_or_else(|| EmitError::Other(format!("Qwen4/3.5-MoE: {label} overflows")))
        };

        if [
            self.hidden_size,
            self.num_hidden_layers,
            self.vocab_size,
            self.num_experts,
            self.num_experts_per_tok,
            self.moe_intermediate_size,
            self.linear_num_key_heads,
            self.linear_num_value_heads,
            self.linear_key_head_dim,
            self.linear_value_head_dim,
            self.linear_conv_kernel_dim,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
        ]
        .contains(&0)
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !self
                .linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads)
            || !self.head_dim.is_multiple_of(2)
            || self.num_experts_per_tok > self.num_experts
        {
            return Err(EmitError::Other(
                "invalid Qwen4/3.5-MoE model dimensions".into(),
            ));
        }

        for (label, value) in [
            ("hidden_size", self.hidden_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("vocab_size", self.vocab_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("max_position_embeddings", self.max_position_embeddings),
            ("num_experts", self.num_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
        ] {
            if u32::try_from(value).is_err() {
                return Err(EmitError::Other(format!(
                    "Qwen4/3.5-MoE: {label} ({value}) exceeds u32 range"
                )));
            }
        }

        let _ = checked_mul(
            self.vocab_size,
            self.hidden_size,
            "vocab_size * hidden_size",
        )?;
        let q_dim = checked_mul(self.num_attention_heads, self.head_dim, "q_dim")?;
        let _ = checked_mul(2, q_dim, "2 * q_dim")?;
        let q_out = if self.attn_output_gate {
            checked_mul(2, q_dim, "q_proj_out_dim")?
        } else {
            q_dim
        };
        let kv_dim = checked_mul(self.num_key_value_heads, self.head_dim, "kv_dim")?;
        let qkv_out = checked_add(q_out, checked_mul(2, kv_dim, "2 * kv_dim")?, "qkv_proj out")?;
        let _ = checked_mul(qkv_out, self.hidden_size, "qkv_proj elements")?;
        let gdn_key = checked_mul(
            self.linear_num_key_heads,
            self.linear_key_head_dim,
            "gdn_key_dim",
        )?;
        let gdn_val = checked_mul(
            self.linear_num_value_heads,
            self.linear_value_head_dim,
            "gdn_val_dim",
        )?;
        let _ = checked_mul(
            self.linear_key_head_dim,
            self.linear_value_head_dim,
            "gdn state",
        )?;
        let _ = checked_mul(2, gdn_val, "2 * gdn_val_dim")?;
        let gdn_conv = checked_add(
            checked_mul(2, gdn_key, "2 * gdn_key_dim")?,
            gdn_val,
            "gdn_conv_dim",
        )?;
        let gdn_in = checked_add(gdn_conv, gdn_val, "gdn_in_proj_dim")?;
        let _ = checked_mul(gdn_in, self.hidden_size, "gdn_in_proj elements")?;
        let _ = checked_mul(gdn_conv, self.linear_conv_kernel_dim, "gdn conv1d elements")?;
        let moe_2mi = checked_mul(2, self.moe_intermediate_size, "2 * moe_intermediate_size")?;
        let moe_gu = checked_mul(moe_2mi, self.hidden_size, "moe_gate_up elements")?;
        let _ = checked_mul(self.num_experts, moe_gu, "stacked experts elements")?;
        let shared_2si = checked_mul(
            2,
            self.shared_expert_intermediate_size,
            "2 * shared_expert_intermediate_size",
        )?;
        let _ = checked_mul(shared_2si, self.hidden_size, "shared_gate_up elements")?;
        let _ = checked_mul(self.num_experts, self.hidden_size, "router elements")?;
        for (label, dim) in [
            ("qkv_out", qkv_out),
            ("gdn_in", gdn_in),
            ("moe_2mi", moe_2mi),
            ("shared_2si", shared_2si),
        ] {
            if u32::try_from(dim).is_err() {
                return Err(EmitError::Other(format!(
                    "Qwen4/3.5-MoE: {label} ({dim}) exceeds u32 range"
                )));
            }
        }

        if self.is_qwen35_moe() {
            if self.hc_count.is_some() || self.hc_lowrank.is_some() {
                return Err(EmitError::Other(
                    "Qwen3.5/3.6-MoE does not support hyper-connections (hc_count/hc_lowrank)"
                        .into(),
                ));
            }
            if self.has_ple()
                || self.ple_embed_dim.is_some()
                || self.ple_conv_kernel_size.is_some()
                || self.ple_conv_dilation.is_some()
                || self.ngram_size.is_some()
                || self.heads_per_ngram.is_some()
                || self.split_ngram_parts.is_some()
            {
                return Err(EmitError::Other(
                    "Qwen3.5/3.6-MoE does not support PLE n-gram tables".into(),
                ));
            }
            if let Some(ref gate) = self.output_gate_type
                && !gate.eq_ignore_ascii_case("silu")
            {
                return Err(EmitError::Other(format!(
                    "Qwen3.5/3.6-MoE: unsupported output_gate_type '{gate}' (expected 'silu' or omitted)"
                )));
            }
        } else {
            let Some((hc, lr)) = self.hc_dims()? else {
                return Err(EmitError::Other(
                    "Qwen4-MoE requires positive hc_count and hc_lowrank".into(),
                ));
            };
            let hc_h = checked_mul(hc, self.hidden_size, "hc_count * hidden_size")?;
            let _ = checked_mul(hc_h, lr, "hc_count * hidden_size * hc_lowrank")?;
            let _ = checked_mul(hc, hc_h, "hc_count * hc_count * hidden_size")?;

            if let Some(ref gate) = self.output_gate_type
                && !gate.eq_ignore_ascii_case("sigmoid")
                && !gate.eq_ignore_ascii_case("silu")
            {
                return Err(EmitError::Other(format!(
                    "Qwen4-MoE: unsupported output_gate_type '{gate}' (expected 'sigmoid' or 'silu')"
                )));
            }
            if self.has_ple() {
                let (ped, ck, cd, ngram_size, heads_per_ngram) = self.ple_dims()?;
                if ngram_size < 2 || heads_per_ngram == 0 {
                    return Err(EmitError::Other(
                        "invalid Qwen4-MoE PLE configuration".into(),
                    ));
                }
                let n_heads = checked_mul(ngram_size - 1, heads_per_ngram, "ple_num_heads")?;
                let _ = checked_mul(ck.saturating_sub(1), cd, "ple conv state length")?;
                let _ = checked_mul(hc_h, ped, "ple key_proj elements")?;
                let _ = checked_mul(hc_h, ck, "ple conv1d elements")?;
                let unique_layers: BTreeSet<usize> = self.ple_layer_ids.iter().copied().collect();
                if ped == 0
                    || !ped.is_multiple_of(n_heads)
                    || !(ped / n_heads).is_multiple_of(32)
                    || ck == 0
                    || cd == 0
                    || unique_layers.len() != self.ple_layer_ids.len()
                    || self
                        .ple_layer_ids
                        .iter()
                        .any(|&id| id == 0 || id > self.num_hidden_layers)
                {
                    return Err(EmitError::Other(
                        "invalid Qwen4-MoE PLE configuration".into(),
                    ));
                }
            }
        }

        if self.layer_types.len() != self.num_hidden_layers {
            return Err(EmitError::Other(format!(
                "Qwen4-MoE layer_types len {} != num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        }
        for (l, kind) in self.layer_types.iter().enumerate() {
            if kind != "linear_attention" && kind != "full_attention" {
                return Err(EmitError::Other(format!(
                    "Qwen4-MoE: unsupported layer_types[{l}] '{kind}' (expected 'linear_attention' or 'full_attention')"
                )));
            }
        }
        for (name, value) in [
            ("rope_theta", self.rope_theta),
            ("rms_norm_eps", f64::from(self.rms_norm_eps)),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(EmitError::Other(format!(
                    "Qwen4-MoE: {name} must be finite and positive"
                )));
            }
        }
        if !self.partial_rotary_factor.is_finite()
            || self.partial_rotary_factor <= 0.0
            || self.partial_rotary_factor > 1.0
        {
            return Err(EmitError::Other(
                "Qwen4-MoE: partial_rotary_factor must be in (0, 1]".into(),
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    /// Tiny 4-layer `LLLF` synthetic Qwen4-MoE (`L0..L2 = GDN(sigmoid)`, `L3 = FullAttn`,
    /// PLE at layer 1 via 1-based `ple_layer_ids = [2]`, 4-stream mHC, 8-expert SwiGLU MoE top-2 +
    /// gated shared expert).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-qwen4-moe-4L-256".to_string(),
            model_type: "qwen4_moe_text".to_string(),
            tensor_prefix: "model.language_model".to_string(),
            hidden_size: 256,
            num_hidden_layers: 4,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            layer_types: vec![
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "full_attention".to_string(),
            ],
            hc_count: Some(4),
            hc_lowrank: Some(32),
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_conv_kernel_dim: 4,
            output_gate_type: Some("sigmoid".to_string()),
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            attn_output_gate: true,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            shared_expert_intermediate_size: 256,
            norm_topk_prob: true,
            ple_layer_ids: vec![2],
            ple_embed_dim: Some(512),
            ple_conv_kernel_size: Some(4),
            ple_conv_dilation: Some(3),
            ngram_size: Some(3),
            heads_per_ngram: Some(8),
            split_ngram_parts: Some(1),
        }
    }

    #[cfg(test)]
    /// Tiny 4-layer `LLLF` synthetic Qwen3.5/3.6-MoE (`L0..L2 = GDN(silu)`, `L3 = FullAttn`,
    /// plain single-stream residual with zero-centered pre-norms, no hyper-connections, no PLE,
    /// 8-expert SwiGLU MoE top-2 + gated shared expert).
    pub fn synthetic_qwen35_tiny() -> Self {
        Self {
            model_name: "synthetic-qwen35-moe-4L-256".to_string(),
            model_type: "qwen3_5_moe_text".to_string(),
            tensor_prefix: "model.language_model".to_string(),
            hidden_size: 256,
            num_hidden_layers: 4,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            layer_types: vec![
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "full_attention".to_string(),
            ],
            hc_count: None,
            hc_lowrank: None,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_conv_kernel_dim: 4,
            output_gate_type: None,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            attn_output_gate: true,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            shared_expert_intermediate_size: 256,
            norm_topk_prob: true,
            ple_layer_ids: Vec::new(),
            ple_embed_dim: None,
            ple_conv_kernel_size: None,
            ple_conv_dilation: None,
            ngram_size: None,
            heads_per_ngram: None,
            split_ngram_parts: None,
        }
    }

    pub fn is_qwen35_moe(&self) -> bool {
        let low = self.model_type.to_ascii_lowercase();
        low == "qwen3_5_moe" || low == "qwen3_5_moe_text"
    }

    pub fn arch_family(&self) -> ArchFamily {
        if self.is_qwen35_moe() {
            ArchFamily::Qwen35MoE
        } else {
            ArchFamily::Qwen4MoE
        }
    }

    pub fn has_hyper_connections(&self) -> bool {
        self.hc_count.is_some_and(|c| c > 0)
    }

    pub fn has_ple(&self) -> bool {
        !self.ple_layer_ids.is_empty()
    }

    pub fn tkey(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.tensor_prefix)
    }

    pub fn is_linear_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|s| s == "linear_attention")
    }

    /// `ple_layer_ids` uses 1-based layer numbering (`[2]` -> layer index `1`).
    pub fn is_ple_layer(&self, l: usize) -> bool {
        self.ple_layer_ids.contains(&(l + 1))
    }

    pub fn uses_sigmoid_gdn_gate(&self) -> bool {
        self.output_gate_type
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("sigmoid"))
    }

    pub fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdn_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_val_dim()
    }

    pub fn gdn_in_proj_dim(&self) -> usize {
        self.gdn_conv_dim() + self.gdn_val_dim()
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn q_proj_out_dim(&self) -> usize {
        if self.attn_output_gate {
            2 * self.q_dim()
        } else {
            self.q_dim()
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn rotary_dim(&self) -> usize {
        let raw = (self.head_dim as f64 * self.partial_rotary_factor).round() as usize;
        (raw & !1).min(self.head_dim)
    }

    pub fn ple_num_heads(&self) -> usize {
        self.ngram_size.unwrap_or(0).saturating_sub(1) * self.heads_per_ngram.unwrap_or(0)
    }

    pub fn ple_row_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(0) / self.ple_num_heads().max(1)
    }

    pub fn eos_token_id(&self) -> usize {
        self.eos_token_ids.first().copied().unwrap_or(248_044) as usize
    }

    fn layers_to_emit(&self, opts: &CompileLlmOptions) -> usize {
        opts.max_layers
            .unwrap_or(self.num_hidden_layers)
            .min(self.num_hidden_layers)
    }

    // Projection shapes are in [output channels, input channels] order.
    fn layer_projections(&self, l: usize, fused: bool) -> Vec<(&'static str, [usize; 2])> {
        let h = self.hidden_size;
        let mi = self.moe_intermediate_size;
        let si = self.shared_expert_intermediate_size;
        let mut projections = Vec::new();
        if self.is_linear_attn_layer(l) {
            let gdn_conv = self.gdn_conv_dim();
            let gdn_val = self.gdn_val_dim();
            if fused {
                projections.push(("gdn_in_proj", [gdn_conv + gdn_val, h]));
            } else {
                projections.extend([
                    ("gdn_qkv_proj", [gdn_conv, h]),
                    ("gdn_z_proj", [gdn_val, h]),
                ]);
            }
            projections.push(("gdn_out_proj", [h, gdn_val]));
        } else {
            let q = self.q_dim();
            let q_out = self.q_proj_out_dim();
            let kv = self.kv_dim();
            if fused {
                projections.push(("qkv_proj", [q_out + 2 * kv, h]));
            } else {
                projections.extend([
                    ("q_proj", [q_out, h]),
                    ("k_proj", [kv, h]),
                    ("v_proj", [kv, h]),
                ]);
            }
            projections.push(("o_proj", [h, q]));
        }
        if si > 0 {
            if fused {
                projections.push(("shared_gate_up_proj", [2 * si, h]));
            } else {
                projections.extend([("shared_gate_proj", [si, h]), ("shared_up_proj", [si, h])]);
            }
            projections.push(("shared_down_proj", [h, si]));
        }
        projections.extend([
            ("moe_gate_up_proj", [2 * mi, h]),
            ("moe_down_proj", [h, mi]),
        ]);
        projections
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        let uses_a16 = |role| {
            let (input, output) = opts.effective_act_bits_for(role);
            input == 16 || output == 16
        };
        uses_a16("lm_head")
            || (0..self.layers_to_emit(opts)).any(|l| {
                self.layer_projections(l, opts.fuse_qkv_mlp)
                    .into_iter()
                    .any(|(role, _)| uses_a16(role))
            })
    }
}

// ============================================================================
// Weight Source Trait, Safetensors Loader, and Synthetic Model
// ============================================================================

fn check_hc_norm_shape(name: &str, shape: &[usize], hc_count: usize, h: usize) -> Result<()> {
    if shape == [hc_count, h] || shape == [hc_count * h] || shape == [h] {
        Ok(())
    } else {
        Err(EmitError::Other(format!(
            "{name}: shape {shape:?}, expected [{hc_count}, {h}], [{}], or [{h}]",
            hc_count * h
        )))
    }
}

fn check_conv1d_shape(name: &str, shape: &[usize], channels: usize, kernel: usize) -> Result<()> {
    if shape == [channels, 1, kernel] || shape == [channels, kernel] {
        Ok(())
    } else {
        Err(EmitError::Other(format!(
            "{name}: shape {shape:?}, expected [{channels}, 1, {kernel}] or [{channels}, {kernel}]"
        )))
    }
}

fn expand_hc_norm(raw: Vec<f32>, hc_count: usize, h: usize, name: &str) -> Result<Vec<f32>> {
    if raw.len() == hc_count * h {
        Ok(raw.into_iter().map(|w| 1.0 + w).collect())
    } else if raw.len() == h {
        let mut out = Vec::with_capacity(hc_count * h);
        for _ in 0..hc_count {
            out.extend(raw.iter().map(|&w| 1.0 + w));
        }
        Ok(out)
    } else {
        Err(EmitError::Other(format!(
            "norm '{name}' len {} != {} or {h}",
            raw.len(),
            hc_count * h
        )))
    }
}

#[allow(clippy::type_complexity)]
type SharedExpertWeights = (Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>);

pub trait Qwen4MoEWeightSource: Send + Sync {
    fn config(&self) -> &Qwen4MoEConfig;
    /// Return the tensor's shape without reading its values.
    fn tensor_shape(&self, name: &str) -> Option<&[usize]>;

    fn has_tensor(&self, name: &str) -> bool {
        self.tensor_shape(name).is_some()
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
    fn read_tensor_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>)>;

    fn read_tensor_shaped(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
        let (shape, data) = self.read_tensor_f32(name)?;
        check_shape(name, &shape, expected)?;
        check_shape(name, &[data.len()], &[expected.iter().product()])?;
        Ok(data)
    }

    fn read_optional_tensor_shaped(
        &self,
        name: &str,
        expected: &[usize],
    ) -> Result<Option<Vec<f32>>> {
        self.has_tensor(name)
            .then(|| self.read_tensor_shaped(name, expected))
            .transpose()
    }

    fn read_tensor_i64_shaped(&self, name: &str, expected: &[usize]) -> Result<Vec<i64>> {
        let (shape, data) = self.read_tensor_i64(name)?;
        check_shape(name, &shape, expected)?;
        check_shape(name, &[data.len()], &[expected.iter().product()])?;
        Ok(data)
    }

    fn read_optional_file(&self, _filename: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// Read `(gate_w[I_moe, H], up_w[I_moe, H], down_w[H, I_moe])` for routed expert `e` of layer `l`.
    /// Supports both per-expert keys (`experts.{e}.{gate,up,down}_proj.weight`) and stacked 3D
    /// tensors (`experts.gate_up_proj` + `experts.down_proj`, handling both `[E, N, K]` and `[E, K, N]`).
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        if let Some([g_key, u_key, d_key]) =
            mlp_weight_keys(self, &cfg.tkey(&format!("layers.{l}.mlp.experts.{e}")))
        {
            return Ok((
                self.read_tensor_shaped(&g_key, &[mi, h])?,
                self.read_tensor_shaped(&u_key, &[mi, h])?,
                self.read_tensor_shaped(&d_key, &[h, mi])?,
            ));
        }
        let gu_key = cfg.tkey(&format!("layers.{l}.mlp.experts.gate_up_proj"));
        let dn_key = cfg.tkey(&format!("layers.{l}.mlp.experts.down_proj"));
        let (gu_shape, gu_all) = self.read_tensor_f32(&gu_key)?;
        let (dn_shape, dn_all) = self.read_tensor_f32(&dn_key)?;
        let experts = cfg.num_experts;
        let gu_transposed = if gu_shape == [experts, 2 * mi, h] {
            false
        } else if gu_shape == [experts, h, 2 * mi] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{gu_key}: shape {gu_shape:?}, expected [{experts}, {}, {h}] or [{experts}, {h}, {}]",
                2 * mi,
                2 * mi
            )));
        };
        let dn_transposed = if dn_shape == [experts, h, mi] {
            false
        } else if dn_shape == [experts, mi, h] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{dn_key}: shape {dn_shape:?}, expected [{experts}, {h}, {mi}] or [{experts}, {mi}, {h}]"
            )));
        };
        let gu_stride = 2 * mi * h;
        let dn_stride = h * mi;
        check_shape(&gu_key, &[gu_all.len()], &[experts * gu_stride])?;
        check_shape(&dn_key, &[dn_all.len()], &[experts * dn_stride])?;
        let gu_e = gu_all.chunks_exact(gu_stride).nth(e).ok_or_else(|| {
            EmitError::Other(format!("layer {l}: routed expert {e} is out of range"))
        })?;
        let (gw, uw) = if gu_transposed {
            let mut g = vec![0.0f32; mi * h];
            let mut u = vec![0.0f32; mi * h];
            for col in 0..h {
                for r in 0..mi {
                    g[r * h + col] = gu_e[col * (2 * mi) + r];
                    u[r * h + col] = gu_e[col * (2 * mi) + mi + r];
                }
            }
            (g, u)
        } else {
            (gu_e[..mi * h].to_vec(), gu_e[mi * h..].to_vec())
        };
        let dn_e = &dn_all[e * dn_stride..(e + 1) * dn_stride];
        let dw = if dn_transposed {
            let mut d = vec![0.0f32; h * mi];
            for col in 0..mi {
                for r in 0..h {
                    d[r * mi + col] = dn_e[col * h + r];
                }
            }
            d
        } else {
            dn_e.to_vec()
        };
        Ok((gw, uw, dw))
    }

    fn read_shared_expert_weights(&self, l: usize) -> Result<SharedExpertWeights> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let si = cfg.shared_expert_intermediate_size;
        let gate_key = cfg.tkey(&format!("layers.{l}.mlp.shared_expert_gate.weight"));
        let gate_w = if self.has_tensor(&gate_key) {
            let (shape, data) = self.read_tensor_f32(&gate_key)?;
            if shape != [1, h] && shape != [h] {
                return Err(EmitError::Other(format!(
                    "{gate_key}: shape {shape:?}, expected [1, {h}] or [{h}]"
                )));
            }
            check_shape(&gate_key, &[data.len()], &[h])?;
            Some(data)
        } else {
            None
        };
        let [g_key, u_key, d_key] = shared_expert_weight_keys(self, l)?;
        Ok((
            self.read_tensor_shaped(&g_key, &[si, h])?,
            self.read_tensor_shaped(&u_key, &[si, h])?,
            self.read_tensor_shaped(&d_key, &[h, si])?,
            gate_w,
        ))
    }

    fn read_ple_ngram_rows_f32(&self, l: usize, row_ids: &[usize]) -> Result<Vec<f32>>;

    /// Total row count of the PLE n-gram embedding table for layer `l`.
    fn ple_table_total_rows(&self, l: usize) -> Result<u64>;

    /// Stream-pack the entire PLE n-gram table into symmetric block-32 INT2 bytes (`row_bytes/row`)
    /// writing either into `out_path` (with 64-byte header) or returning in-memory packed bytes.
    fn pack_ple_table_int2(
        &self,
        l: usize,
        out_path: Option<&Path>,
    ) -> Result<(u64, Option<Vec<u8>>)>;
}

fn mlp_weight_keys<S: Qwen4MoEWeightSource + ?Sized>(src: &S, stem: &str) -> Option<[String; 3]> {
    let keys = ["gate_proj", "up_proj", "down_proj"].map(|proj| format!("{stem}.{proj}.weight"));
    keys.iter().any(|key| src.has_tensor(key)).then_some(keys)
}

fn shared_expert_weight_keys<S: Qwen4MoEWeightSource + ?Sized>(
    src: &S,
    l: usize,
) -> Result<[String; 3]> {
    let cfg = src.config();
    ["shared_expert", "shared_experts"]
        .into_iter()
        .find_map(|stem| mlp_weight_keys(src, &cfg.tkey(&format!("layers.{l}.mlp.{stem}"))))
        .ok_or_else(|| {
            EmitError::Other(format!(
                "layer {l} missing shared_expert/shared_experts weights"
            ))
        })
}

fn read_zero_centered_norm<S: Qwen4MoEWeightSource>(
    src: &S,
    name: &str,
    h: usize,
) -> Result<Vec<f32>> {
    Ok(src
        .read_tensor_shaped(name, &[h])?
        .into_iter()
        .map(|w| 1.0 + w)
        .collect())
}

fn read_hc_weights<S: Qwen4MoEWeightSource>(
    src: &S,
    prefix: &str,
    with_inject: bool,
) -> Result<HcWeights> {
    let cfg = src.config();
    let (hc, lr) = cfg.hc_dims()?.ok_or_else(|| {
        EmitError::Other(format!(
            "hyper-connection '{prefix}' requested without hc_count"
        ))
    })?;
    let h = cfg.hidden_size;
    let hc_h = hc * h;
    let norm_name = format!("{prefix}.hc_norm.weight");
    let (norm_shape, raw_norm) = src.read_tensor_f32(&norm_name)?;
    check_hc_norm_shape(&norm_name, &norm_shape, hc, h)?;
    let norm_gamma = expand_hc_norm(raw_norm, hc, h, &norm_name)?;
    let w_down = src.read_tensor_shaped(
        &format!("{prefix}.input_mix_weight_down.weight"),
        &[lr, hc_h],
    )?;
    let w_up =
        src.read_tensor_shaped(&format!("{prefix}.input_mix_weight_up.weight"), &[hc_h, lr])?;
    let block_inject = if with_inject {
        Some(src.read_tensor_shaped(&format!("{prefix}.block_inject_weight.weight"), &[hc, hc_h])?)
    } else {
        None
    };
    Ok(HcWeights {
        norm_gamma,
        w_down,
        w_up,
        block_inject,
    })
}

fn read_ple_layer_weights<S: Qwen4MoEWeightSource>(src: &S, l: usize) -> Result<PleLayerWeights> {
    let cfg = src.config();
    let (hc, _) = cfg.hc_dims()?.ok_or_else(|| {
        EmitError::Other(format!("layer {l} PLE requested without hyper-connections"))
    })?;
    let h = cfg.hidden_size;
    let hc_h = hc * h;
    let (ped, ck, _, ngram_size, _) = cfg.ple_dims()?;
    let n_heads = cfg.ple_num_heads();
    let p = cfg.tkey(&format!("layers.{l}.ple"));

    let key_proj = src.read_tensor_shaped(&format!("{p}.key_proj.weight"), &[hc_h, ped])?;
    let value_proj = src.read_tensor_shaped(&format!("{p}.value_proj.weight"), &[h, ped])?;
    let read_norm = |tag: &str| -> Result<Vec<f32>> {
        let name = format!("{p}.{tag}.weight");
        let (shape, raw) = src.read_tensor_f32(&name)?;
        check_hc_norm_shape(&name, &shape, hc, h)?;
        expand_hc_norm(raw, hc, h, &name)
    };
    let gamma_key = read_norm("norm_key")?;
    let gamma_query = read_norm("norm_query")?;
    let gamma_conv = read_norm("norm_conv")?;
    let conv_name = format!("{p}.conv1d.weight");
    let (conv_shape, conv1d_w) = src.read_tensor_f32(&conv_name)?;
    check_conv1d_shape(&conv_name, &conv_shape, hc_h, ck)?;
    check_shape(&conv_name, &[conv1d_w.len()], &[hc_h * ck])?;
    let layer_multipliers = src.read_tensor_i64_shaped(
        &format!("{p}.ple_embedding.layer_multipliers"),
        &[ngram_size],
    )?;
    let ngram_heads_vocab_sizes = src.read_tensor_i64_shaped(
        &format!("{p}.ple_embedding.ngram_heads_vocab_sizes"),
        &[n_heads],
    )?;
    let ngram_heads_offsets = src.read_tensor_i64_shaped(
        &format!("{p}.ple_embedding.ngram_heads_offsets"),
        &[n_heads],
    )?;
    Ok(PleLayerWeights {
        key_proj,
        value_proj,
        gamma_key,
        gamma_query,
        gamma_conv,
        conv1d_w,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
    })
}

pub struct Qwen4MoESafetensorsDir {
    dir: PathBuf,
    config: Qwen4MoEConfig,
    config_json: String,
    index: HashMap<String, SafetensorEntry>,
}

impl Qwen4MoESafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen4-moe");
        let path = dir.join("config.json");
        let config_json = std::fs::read_to_string(&path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let mut config = Qwen4MoEConfig::from_hf_config_str(&config_json, fallback)?;
        let index = index_safetensors_dir(dir)?;

        if index.contains_key("model.language_model.embed_tokens.weight") {
            config.tensor_prefix = "model.language_model".to_string();
        } else if index.contains_key("language_model.model.embed_tokens.weight") {
            config.tensor_prefix = "language_model.model".to_string();
        } else if index.contains_key("model.embed_tokens.weight") {
            config.tensor_prefix = "model".to_string();
        }

        // Auto-detect attn_output_gate from the first full_attention layer's q_proj shape.
        if let Some(full_l) =
            (0..config.num_hidden_layers).find(|&l| !config.is_linear_attn_layer(l))
        {
            let qk = config.tkey(&format!("layers.{full_l}.self_attn.q_proj.weight"));
            let q_ent = index
                .get(&qk)
                .ok_or_else(|| EmitError::Other(format!("missing tensor '{qk}'")))?;
            let q_dim = config.q_dim();
            if q_ent.shape == [2 * q_dim, config.hidden_size] {
                config.attn_output_gate = true;
            } else if q_ent.shape == [q_dim, config.hidden_size] {
                config.attn_output_gate = false;
            } else {
                check_shape(
                    &qk,
                    &q_ent.shape,
                    &[config.q_proj_out_dim(), config.hidden_size],
                )?;
            }
        }
        config.validate()?;

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            config_json,
            index,
        })
    }

    fn resolve_ple_table_entries(&self, l: usize) -> Result<Vec<&SafetensorEntry>> {
        let p = self.config.tkey(&format!("layers.{l}.ple.ple_embedding"));
        let row_dim = self.config.ple_row_dim();
        for single in [
            format!("{p}.embedding.weight"),
            format!("{p}.ngram_embedding.weight"),
            format!("{p}.embeddings.weight"),
        ] {
            if let Some(ent) = self.index.get(&single) {
                if ent.shape.len() != 2 || ent.shape[1] != row_dim || ent.shape[0] == 0 {
                    return Err(EmitError::Other(format!(
                        "{single}: invalid PLE table shape {:?}, expected [rows > 0, {row_dim}]",
                        ent.shape
                    )));
                }
                return Ok(vec![ent]);
            }
        }
        for prefix in [
            "ngram_embedding.shard_",
            "embeddings.",
            "ngram_embeddings.",
            "embedding_parts.",
        ] {
            let first = format!("{p}.{prefix}0.weight");
            if self.index.contains_key(&first) {
                let mut parts = Vec::new();
                for idx in 0..self.config.split_ngram_parts.unwrap_or(1).max(1024) {
                    let key = format!("{p}.{prefix}{idx}.weight");
                    if let Some(ent) = self.index.get(&key) {
                        if ent.shape.len() != 2 || ent.shape[1] != row_dim || ent.shape[0] == 0 {
                            return Err(EmitError::Other(format!(
                                "{key}: invalid PLE shard shape {:?}, expected [rows > 0, {row_dim}]",
                                ent.shape
                            )));
                        }
                        parts.push(ent);
                    } else {
                        break;
                    }
                }
                if !parts.is_empty() {
                    return Ok(parts);
                }
            }
        }
        Err(EmitError::Other(format!(
            "layer {l} PLE n-gram embedding table not found under prefix '{p}'"
        )))
    }

    fn read_entry_slice_f32(
        ent: &SafetensorEntry,
        elem_offset: usize,
        elem_count: usize,
    ) -> Result<Vec<f32>> {
        let elem_bytes = match ent.dtype.as_str() {
            "BF16" | "F16" => 2usize,
            "F32" => 4usize,
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported float safetensors dtype '{other}'"
                )));
            }
        };
        let byte_off = (elem_offset as u64)
            .checked_mul(elem_bytes as u64)
            .ok_or_else(|| EmitError::Other("safetensors slice offset overflow".into()))?;
        let byte_len = elem_count
            .checked_mul(elem_bytes)
            .ok_or_else(|| EmitError::Other("safetensors slice length overflow".into()))?;
        let end_off = byte_off
            .checked_add(byte_len as u64)
            .ok_or_else(|| EmitError::Other("safetensors slice end overflow".into()))?;
        if end_off > ent.byte_len as u64 {
            return Err(EmitError::Other(format!(
                "safetensors slice {byte_off}..{end_off} exceeds tensor length {}",
                ent.byte_len
            )));
        }
        let timer = Stage::Checkpoint.start();
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start + byte_off))
            .map_err(|e| EmitError::Other(format!("seeking tensor slice: {e}")))?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading tensor slice: {e}")))?;
        let floats = match ent.dtype.as_str() {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            _ => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        };
        timer.finish(raw.len());
        Ok(floats)
    }

    fn read_entry_rows_f32(
        ent: &SafetensorEntry,
        start_row: usize,
        num_rows: usize,
        row_dim: usize,
    ) -> Result<Vec<f32>> {
        Self::read_entry_slice_f32(ent, start_row * row_dim, num_rows * row_dim)
    }
}

impl Qwen4MoEWeightSource for Qwen4MoESafetensorsDir {
    fn config(&self) -> &Qwen4MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index.get(name).map(|entry| entry.shape.as_slice())
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Qwen4-MoE safetensors in {}",
                self.dir.display()
            ))
        })?;
        ent.read_f32(name)
    }

    fn read_tensor_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "integer tensor '{name}' missing from Qwen4-MoE safetensors in {}",
                self.dir.display()
            ))
        })?;
        let timer = Stage::Checkpoint.start();
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{name}': {e}")))?;
        let mut raw = vec![0u8; ent.byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading '{name}': {e}")))?;
        let vals = match ent.dtype.as_str() {
            "I64" => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect(),
            "I32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i64::from(i32::from_le_bytes(*b)))
                .collect(),
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported integer safetensors dtype '{other}' for '{name}'"
                )));
            }
        };
        timer.finish(raw.len());
        Ok((ent.shape.clone(), vals))
    }

    fn read_optional_file(&self, filename: &str) -> Result<Option<Vec<u8>>> {
        if filename == "config.json" {
            return Ok(Some(self.config_json.as_bytes().to_vec()));
        }
        for path in [
            self.dir.join(filename),
            self.dir.join("tokenizer-compat").join(filename),
        ] {
            match std::fs::read(&path) {
                Ok(raw) => return Ok(Some(raw)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(EmitError::Other(format!("reading {}: {e}", path.display())));
                }
            }
        }
        Ok(None)
    }

    /// Direct-seek expert reader avoiding full 3D tensor reloads (256x less disk I/O for
    /// stacked `[E, 2*mi, H]` / `[E, H, mi]` checkpoints).
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        if let Some([g_key, u_key, d_key]) =
            mlp_weight_keys(self, &cfg.tkey(&format!("layers.{l}.mlp.experts.{e}")))
        {
            return Ok((
                self.read_tensor_shaped(&g_key, &[mi, h])?,
                self.read_tensor_shaped(&u_key, &[mi, h])?,
                self.read_tensor_shaped(&d_key, &[h, mi])?,
            ));
        }
        let gu_key = cfg.tkey(&format!("layers.{l}.mlp.experts.gate_up_proj"));
        let dn_key = cfg.tkey(&format!("layers.{l}.mlp.experts.down_proj"));
        let gu_ent = self.index.get(&gu_key).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{gu_key}' missing from Qwen4-MoE safetensors"
            ))
        })?;
        let dn_ent = self.index.get(&dn_key).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{dn_key}' missing from Qwen4-MoE safetensors"
            ))
        })?;
        let experts = cfg.num_experts;
        if e >= experts {
            return Err(EmitError::Other(format!(
                "layer {l}: routed expert {e} is out of range (num_experts={experts})"
            )));
        }
        let gu_transposed = if gu_ent.shape == [experts, 2 * mi, h] {
            false
        } else if gu_ent.shape == [experts, h, 2 * mi] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{gu_key}: shape {:?}, expected [{experts}, {}, {h}] or [{experts}, {h}, {}]",
                gu_ent.shape,
                2 * mi,
                2 * mi
            )));
        };
        let dn_transposed = if dn_ent.shape == [experts, h, mi] {
            false
        } else if dn_ent.shape == [experts, mi, h] {
            true
        } else {
            return Err(EmitError::Other(format!(
                "{dn_key}: shape {:?}, expected [{experts}, {h}, {mi}] or [{experts}, {mi}, {h}]",
                dn_ent.shape
            )));
        };
        let gu_stride = 2 * mi * h;
        let dn_stride = h * mi;
        let gu_e = Self::read_entry_slice_f32(gu_ent, e * gu_stride, gu_stride)?;
        let dn_e = Self::read_entry_slice_f32(dn_ent, e * dn_stride, dn_stride)?;
        let (gw, uw) = if gu_transposed {
            let mut g = vec![0.0f32; mi * h];
            let mut u = vec![0.0f32; mi * h];
            for col in 0..h {
                for r in 0..mi {
                    g[r * h + col] = gu_e[col * (2 * mi) + r];
                    u[r * h + col] = gu_e[col * (2 * mi) + mi + r];
                }
            }
            (g, u)
        } else {
            (gu_e[..mi * h].to_vec(), gu_e[mi * h..].to_vec())
        };
        let dw = if dn_transposed {
            let mut d = vec![0.0f32; h * mi];
            for col in 0..mi {
                for r in 0..h {
                    d[r * mi + col] = dn_e[col * h + r];
                }
            }
            d
        } else {
            dn_e
        };
        Ok((gw, uw, dw))
    }

    fn read_ple_ngram_rows_f32(&self, l: usize, row_ids: &[usize]) -> Result<Vec<f32>> {
        let row_dim = self.config.ple_row_dim();
        let parts = self.resolve_ple_table_entries(l)?;
        let mut offsets = Vec::with_capacity(parts.len() + 1);
        let mut acc = 0usize;
        offsets.push(0);
        for ent in &parts {
            let nrows = ent.shape.first().copied().unwrap_or(0);
            acc += nrows;
            offsets.push(acc);
        }
        let mut out = Vec::with_capacity(row_ids.len() * row_dim);
        for &rid in row_ids {
            let mut found = None;
            for (pi, ent) in parts.iter().enumerate() {
                if rid >= offsets[pi] && rid < offsets[pi + 1] {
                    found = Some((ent, rid - offsets[pi]));
                    break;
                }
            }
            let (ent, local_row) = found.ok_or_else(|| {
                EmitError::Other(format!("PLE row_id {rid} out of bounds (total={acc})"))
            })?;
            let row = Self::read_entry_rows_f32(ent, local_row, 1, row_dim)?;
            out.extend_from_slice(&row);
        }
        Ok(out)
    }

    fn ple_table_total_rows(&self, l: usize) -> Result<u64> {
        let parts = self.resolve_ple_table_entries(l)?;
        Ok(parts
            .iter()
            .map(|e| e.shape.first().copied().unwrap_or(0) as u64)
            .sum())
    }

    fn pack_ple_table_int2(
        &self,
        l: usize,
        out_path: Option<&Path>,
    ) -> Result<(u64, Option<Vec<u8>>)> {
        let row_dim = self.config.ple_row_dim();
        let parts = self.resolve_ple_table_entries(l)?;
        let total_rows: u64 = parts
            .iter()
            .map(|e| e.shape.first().copied().unwrap_or(0) as u64)
            .sum();
        let row_bytes = ple_int2_row_bytes(row_dim);
        let total_packed_bytes = total_rows * (row_bytes as u64);

        const CHUNK_ROWS: usize = 65_536;
        if let Some(path) = out_path {
            let expected_len = PLE_INT2_SIDECAR_HEADER_BYTES as u64 + total_packed_bytes;
            let expected_hdr = encode_ple_int2_sidecar_header(total_rows, row_dim);
            if std::env::var_os("N40C_REBUILD_PLE").is_none()
                && let Ok(meta) = std::fs::metadata(path)
                && meta.len() == expected_len
                && let Ok(mut f) = File::open(path)
            {
                let mut hdr = [0u8; PLE_INT2_SIDECAR_HEADER_BYTES];
                if f.read_exact(&mut hdr).is_ok() && hdr == expected_hdr {
                    eprintln!(
                        "  [qwen4-ple] reusing verified INT2-b32 sidecar {} ({total_rows} rows, {expected_len} B)",
                        path.display()
                    );
                    return Ok((total_rows, None));
                }
            }
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| EmitError::Other(format!("creating {}: {e}", parent.display())))?;
            }
            let file = File::create(path)
                .map_err(|e| EmitError::Other(format!("creating {}: {e}", path.display())))?;
            let mut w = BufWriter::new(file);
            w.write_all(&expected_hdr)
                .map_err(|e| EmitError::Other(format!("writing PLE header: {e}")))?;
            for ent in parts {
                let nrows = ent.shape.first().copied().unwrap_or(0);
                let mut r0 = 0usize;
                while r0 < nrows {
                    let take = CHUNK_ROWS.min(nrows - r0);
                    let chunk_f32 = Self::read_entry_rows_f32(ent, r0, take, row_dim)?;
                    let packed = pack_ple_int2_b32_sym(&chunk_f32, take, row_dim)?;
                    w.write_all(&packed)
                        .map_err(|e| EmitError::Other(format!("writing PLE chunk: {e}")))?;
                    r0 += take;
                }
            }
            w.flush()
                .map_err(|e| EmitError::Other(format!("flushing PLE sidecar: {e}")))?;
            return Ok((total_rows, None));
        }

        if total_packed_bytes > MAX_EMBEDDED_PLE_BYTES {
            return Err(EmitError::Other(format!(
                "PLE INT2 table ({total_rows} rows, {:.2} MiB) exceeds embedded limit ({} MiB); pass --ple-out <path> to emit an external host PLE sidecar",
                total_packed_bytes as f64 / (1024.0 * 1024.0),
                MAX_EMBEDDED_PLE_BYTES / (1024 * 1024),
            )));
        }
        let mut all_packed = Vec::with_capacity(total_packed_bytes as usize);
        for ent in parts {
            let nrows = ent.shape.first().copied().unwrap_or(0);
            let mut r0 = 0usize;
            while r0 < nrows {
                let take = CHUNK_ROWS.min(nrows - r0);
                let chunk_f32 = Self::read_entry_rows_f32(ent, r0, take, row_dim)?;
                let packed = pack_ple_int2_b32_sym(&chunk_f32, take, row_dim)?;
                all_packed.extend_from_slice(&packed);
                r0 += take;
            }
        }
        Ok((
            total_rows,
            Some(encode_ple_int2_sidecar_bytes(
                total_rows,
                row_dim,
                &all_packed,
            )),
        ))
    }
}

/// Deterministic synthetic `Qwen4MoE` model for fast end-to-end compilation & accuracy tests.
#[cfg(test)]
struct SyntheticQwen4MoEModel {
    pub config: Qwen4MoEConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub i64_tensors: BTreeMap<String, (Vec<usize>, Vec<i64>)>,
    pub ple_table: BTreeMap<usize, (usize, Vec<f32>)>,
}

#[cfg(test)]
impl SyntheticQwen4MoEModel {
    pub fn generate(config: Qwen4MoEConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        fn next_norm(st: &mut u64) -> f32 {
            let mut acc = 0.0f32;
            for _ in 0..4 {
                *st = st
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
                acc += u;
            }
            acc - 2.0
        }
        fn make_mat(st: &mut u64, rows: usize, cols: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..rows * cols).map(|_| next_norm(st) * scale).collect();
            (vec![rows, cols], v)
        }
        fn make_vec(st: &mut u64, len: usize, base: f32, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..len).map(|_| base + next_norm(st) * scale).collect();
            (vec![len], v)
        }

        let h = config.hidden_size;
        let has_hc = config.has_hyper_connections();
        let hc = config.hc_count.unwrap_or(0);
        let lr = config.hc_lowrank.unwrap_or(0);
        let hc_h = hc * h;
        let gdn_conv = config.gdn_conv_dim();
        let gdn_val = config.gdn_val_dim();
        let hv = config.linear_num_value_heads;
        let dv = config.linear_value_head_dim;
        let ck = config.linear_conv_kernel_dim;
        let q_dim = config.q_dim();
        let q_out = config.q_proj_out_dim();
        let kv_dim = config.kv_dim();
        let mi = config.moe_intermediate_size;
        let si = config.shared_expert_intermediate_size;

        let inv_h = (h as f32).sqrt().recip() * 0.45;
        let inv_hch = (hc_h.max(1) as f32).sqrt().recip() * 0.45;
        let inv_lr = (lr.max(1) as f32).sqrt().recip() * 0.45;
        let inv_v = (gdn_val.max(1) as f32).sqrt().recip() * 0.45;
        let inv_q = (q_dim.max(1) as f32).sqrt().recip() * 0.45;
        let inv_m = (mi.max(1) as f32).sqrt().recip() * 0.35;
        let inv_s = (si.max(1) as f32).sqrt().recip() * 0.35;

        let mut tensors = BTreeMap::new();
        let mut i64_tensors = BTreeMap::new();
        let mut ple_table = BTreeMap::new();

        tensors.insert(
            config.tkey("embed_tokens.weight"),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );

        let insert_hc = |tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
                         prefix: String,
                         with_inject: bool,
                         st: &mut u64| {
            tensors.insert(
                format!("{prefix}.hc_norm.weight"),
                (vec![hc, h], make_vec(st, hc_h, 0.0, 0.05).1),
            );
            tensors.insert(
                format!("{prefix}.input_mix_weight_down.weight"),
                make_mat(st, lr, hc_h, inv_hch),
            );
            tensors.insert(
                format!("{prefix}.input_mix_weight_up.weight"),
                make_mat(st, hc_h, lr, inv_lr),
            );
            if with_inject {
                tensors.insert(
                    format!("{prefix}.block_inject_weight.weight"),
                    make_mat(st, hc, hc_h, inv_hch),
                );
            }
        };

        for l in 0..config.num_hidden_layers {
            if has_hc {
                insert_hc(
                    &mut tensors,
                    config.tkey(&format!("layers.{l}.attn_hyper_connection")),
                    true,
                    &mut st,
                );
                insert_hc(
                    &mut tensors,
                    config.tkey(&format!("layers.{l}.mlp_hyper_connection")),
                    true,
                    &mut st,
                );
            } else {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.input_layernorm.weight")),
                    make_vec(&mut st, h, 0.0, 0.05),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.post_attention_layernorm.weight")),
                    make_vec(&mut st, h, 0.0, 0.05),
                );
            }

            if config.is_ple_layer(l) {
                let p = config.tkey(&format!("layers.{l}.ple"));
                let ped = config.ple_embed_dim.unwrap_or(h);
                let ple_ck = config.ple_conv_kernel_size.unwrap_or(4);
                let inv_pe = (ped as f32).sqrt().recip() * 0.45;
                tensors.insert(
                    format!("{p}.key_proj.weight"),
                    make_mat(&mut st, hc_h, ped, inv_pe),
                );
                tensors.insert(
                    format!("{p}.value_proj.weight"),
                    make_mat(&mut st, h, ped, inv_pe),
                );
                tensors.insert(
                    format!("{p}.norm_key.weight"),
                    (vec![hc, h], make_vec(&mut st, hc_h, 0.0, 0.05).1),
                );
                tensors.insert(
                    format!("{p}.norm_query.weight"),
                    (vec![hc, h], make_vec(&mut st, hc_h, 0.0, 0.05).1),
                );
                tensors.insert(
                    format!("{p}.norm_conv.weight"),
                    (vec![hc, h], make_vec(&mut st, hc_h, 0.0, 0.05).1),
                );
                tensors.insert(
                    format!("{p}.conv1d.weight"),
                    (
                        vec![hc_h, 1, ple_ck],
                        make_mat(&mut st, hc_h, ple_ck, 0.2).1,
                    ),
                );

                let n_heads = config.ple_num_heads();
                let primes: [i64; 16] = [
                    131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211,
                ];
                let vsizes: Vec<i64> = (0..n_heads).map(|i| primes[i % primes.len()]).collect();
                let mut offsets = Vec::with_capacity(n_heads);
                let mut total_rows = 0i64;
                for &vs in &vsizes {
                    offsets.push(total_rows);
                    total_rows += vs;
                }
                let mults: Vec<i64> = vec![1_000_003, 1_000_033, 1_000_037];
                i64_tensors.insert(
                    format!("{p}.ple_embedding.layer_multipliers"),
                    (vec![mults.len()], mults),
                );
                i64_tensors.insert(
                    format!("{p}.ple_embedding.ngram_heads_vocab_sizes"),
                    (vec![vsizes.len()], vsizes),
                );
                i64_tensors.insert(
                    format!("{p}.ple_embedding.ngram_heads_offsets"),
                    (vec![offsets.len()], offsets),
                );
                let row_dim = config.ple_row_dim();
                let tbl_vals: Vec<f32> = (0..(total_rows as usize) * row_dim)
                    .map(|_| next_norm(&mut st) * 0.2)
                    .collect();
                ple_table.insert(l, (total_rows as usize, tbl_vals));
            }

            if config.is_linear_attn_layer(l) {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                    make_mat(&mut st, gdn_conv, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                    make_mat(&mut st, gdn_val, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")),
                    make_mat(&mut st, hv, h, inv_h * 0.5),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")),
                    make_mat(&mut st, hv, h, inv_h * 0.5),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")),
                    (
                        vec![gdn_conv, 1, ck],
                        make_mat(&mut st, gdn_conv, ck, 0.25).1,
                    ),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.A_log")),
                    make_vec(&mut st, hv, -1.5, 0.2),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.dt_bias")),
                    make_vec(&mut st, hv, -0.5, 0.2),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.norm.weight")),
                    make_vec(&mut st, dv, 1.0, 0.05),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")),
                    make_mat(&mut st, h, gdn_val, inv_v * 0.7),
                );
            } else {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.q_proj.weight")),
                    make_mat(&mut st, q_out, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.k_proj.weight")),
                    make_mat(&mut st, kv_dim, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.v_proj.weight")),
                    make_mat(&mut st, kv_dim, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.q_norm.weight")),
                    make_vec(&mut st, config.head_dim, 0.0, 0.05),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.k_norm.weight")),
                    make_vec(&mut st, config.head_dim, 0.0, 0.05),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.o_proj.weight")),
                    make_mat(&mut st, h, q_dim, inv_q * 0.7),
                );
            }

            tensors.insert(
                config.tkey(&format!("layers.{l}.mlp.gate.weight")),
                make_mat(&mut st, config.num_experts, h, inv_h),
            );
            if si > 0 {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert.gate_proj.weight")),
                    make_mat(&mut st, si, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert.up_proj.weight")),
                    make_mat(&mut st, si, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert.down_proj.weight")),
                    make_mat(&mut st, h, si, inv_s),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert_gate.weight")),
                    make_mat(&mut st, 1, h, inv_h),
                );
            }
            for e in 0..config.num_experts {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.experts.{e}.gate_proj.weight")),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.experts.{e}.up_proj.weight")),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.experts.{e}.down_proj.weight")),
                    make_mat(&mut st, h, mi, inv_m),
                );
            }
        }

        if has_hc {
            insert_hc(
                &mut tensors,
                config.tkey("hyper_connection_mixer"),
                false,
                &mut st,
            );
        } else {
            tensors.insert(config.tkey("norm.weight"), make_vec(&mut st, h, 0.0, 0.05));
        }
        if !config.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".to_string(),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }

        Self {
            config,
            tensors,
            i64_tensors,
            ple_table,
        }
    }
}

#[cfg(test)]
impl Qwen4MoEWeightSource for SyntheticQwen4MoEModel {
    fn config(&self) -> &Qwen4MoEConfig {
        &self.config
    }

    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors
            .get(name)
            .map(|(shape, _)| shape.as_slice())
            .or_else(|| {
                self.i64_tensors
                    .get(name)
                    .map(|(shape, _)| shape.as_slice())
            })
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic Qwen4-MoE tensor '{name}' missing")))
    }

    fn read_tensor_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>)> {
        self.i64_tensors.get(name).cloned().ok_or_else(|| {
            EmitError::Other(format!("synthetic Qwen4-MoE i64 tensor '{name}' missing"))
        })
    }

    fn read_ple_ngram_rows_f32(&self, l: usize, row_ids: &[usize]) -> Result<Vec<f32>> {
        let row_dim = self.config.ple_row_dim();
        let (nrows, tbl) = self.ple_table.get(&l).ok_or_else(|| {
            EmitError::Other(format!("synthetic PLE table missing for layer {l}"))
        })?;
        let mut out = Vec::with_capacity(row_ids.len() * row_dim);
        for &rid in row_ids {
            if rid >= *nrows {
                return Err(EmitError::Other(format!(
                    "synthetic PLE row_id {rid} >= {nrows}"
                )));
            }
            out.extend_from_slice(&tbl[rid * row_dim..(rid + 1) * row_dim]);
        }
        Ok(out)
    }

    fn ple_table_total_rows(&self, l: usize) -> Result<u64> {
        let (nrows, _) = self.ple_table.get(&l).ok_or_else(|| {
            EmitError::Other(format!("synthetic PLE table missing for layer {l}"))
        })?;
        Ok(*nrows as u64)
    }

    fn pack_ple_table_int2(
        &self,
        l: usize,
        out_path: Option<&Path>,
    ) -> Result<(u64, Option<Vec<u8>>)> {
        let row_dim = self.config.ple_row_dim();
        let (nrows, tbl) = self.ple_table.get(&l).ok_or_else(|| {
            EmitError::Other(format!("synthetic PLE table missing for layer {l}"))
        })?;
        let packed = pack_ple_int2_b32_sym(tbl, *nrows, row_dim)?;
        if let Some(path) = out_path {
            write_ple_int2_sidecar(path, *nrows as u64, row_dim, &packed)?;
            Ok((*nrows as u64, None))
        } else {
            Ok((
                *nrows as u64,
                Some(encode_ple_int2_sidecar_bytes(
                    *nrows as u64,
                    row_dim,
                    &packed,
                )),
            ))
        }
    }
}

// ============================================================================
// Option & Plan Validation
// ============================================================================

pub(crate) fn validate_hadamard_block(block: usize) -> Result<()> {
    if block > 1 && (!block.is_power_of_two() || block > (1 << 30)) {
        return Err(EmitError::Other(format!(
            "--hadamard-block {block} must be 0 or a power of two up to 2^30"
        )));
    }
    Ok(())
}

/// Check that the requested options can be applied to Qwen4-MoE projections.
fn validate_qwen4_moe_options(opts: &CompileLlmOptions) -> Result<()> {
    opts.reject_prefill_rows("Qwen4-MoE")?;
    if !matches!(opts.n40_version, 7 | 8) {
        return Err(EmitError::Other(
            "Qwen4-MoE --n40-version must be 7 or 8".into(),
        ));
    }
    if !matches!(opts.knobs.in_act_bits, 8 | 16) || !matches!(opts.knobs.out_act_bits, 8 | 16) {
        return Err(EmitError::Other(
            "Qwen4-MoE activation widths must be 8 or 16".into(),
        ));
    }
    if opts.max_layers == Some(0) {
        return Err(EmitError::Other(
            "Qwen4-MoE --max-layers must be positive".into(),
        ));
    }
    if opts.prefill_batch != 0 {
        return Err(EmitError::Other(
            "Qwen4-MoE emits single-row programs. Use --prefill-batch 0".into(),
        ));
    }
    if matches!(opts.weight_method, WeightQuantMethod::SmoothQuant { .. })
        || opts.smooth_alpha.is_some()
    {
        return Err(EmitError::Other(
            "Qwen4-MoE does not support --weights smoothquant or --smooth-alpha".into(),
        ));
    }
    if opts.imatrix.is_some() || opts.calib_prior_lambda.is_some() {
        return Err(EmitError::Other(
            "Qwen4-MoE does not support --imatrix or --imatrix-lambda".into(),
        ));
    }
    if matches!(opts.core_mode, CoreMode::Multi | CoreMode::All) {
        return Err(EmitError::Other(
            "Qwen4-MoE --core-mode must be single, global4 or global8".into(),
        ));
    }
    if opts.decode_global4 && opts.core_mode != CoreMode::Global8 {
        return Err(EmitError::Other(
            "Qwen4-MoE --decode-global4 requires --core-mode global8".into(),
        ));
    }
    if let WeightQuantMethod::Gptq { damp_percent, .. } = opts.weight_method
        && (!damp_percent.is_finite() || damp_percent < 0.0)
    {
        return Err(EmitError::Other(
            "Qwen4-MoE GPTQ damping must be finite and nonnegative".into(),
        ));
    }
    validate_hadamard_block(opts.hadamard_max_block)
}

/// The checkpoint and options validated before calibration, with static projection shard counts.
pub struct Qwen4MoECompilePlan<'a, S> {
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Qwen4MoEExpertBitsMap>,
    n_layers: usize,
    core_mode: CoreMode,
    static_shards: HashMap<(Option<usize>, &'static str), usize>,
}

impl<S: Qwen4MoEWeightSource> Qwen4MoECompilePlan<'_, S> {
    /// Returns `true` when `ready_dir` provides both files for every static
    /// projection in this plan (including `lm_head`).
    pub fn ready_static_covers_all(&self, ready_dir: Option<&Path>) -> bool {
        let Some(rd) = ready_dir else {
            return false;
        };
        let static_dir = rd.join("static");
        if !static_dir.is_dir() {
            return false;
        }
        static_projection_specs(self.src.config(), self.n_layers, self.opts.fuse_qkv_mlp)
            .iter()
            .all(|spec| {
                ["json", "q"].iter().all(|ext| {
                    static_dir
                        .join(format!("{}.{ext}", spec.proj_name))
                        .is_file()
                })
            })
    }

    /// Check that the ready-code folder covers the selected projections and banks.
    pub fn check_ready_codes<'a>(
        &self,
        ready_dir: Option<&'a Path>,
        strict_codes: bool,
    ) -> Result<ReadyCodes<'a>> {
        ReadyCodes::check(
            ready_dir,
            static_projection_specs(self.src.config(), self.n_layers, self.opts.fuse_qkv_mlp)
                .into_iter()
                .map(|spec| spec.proj_name),
            0..self.n_layers,
            strict_codes,
        )
    }

    pub fn compile(
        self,
        calib: Option<&LlamaCalibData>,
        ple_out_path: Option<&Path>,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        let ready_dir: Option<PathBuf> = std::env::var_os(QWEN4_CODES_ENV).map(PathBuf::from);
        self.compile_with_ready_dir_strict(
            calib,
            ple_out_path,
            ready_dir.as_deref(),
            strict_from_env(),
        )
    }

    pub fn compile_with_ready_dir(
        self,
        calib: Option<&LlamaCalibData>,
        ple_out_path: Option<&Path>,
        ready_dir: Option<&Path>,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        self.compile_with_ready_dir_strict(calib, ple_out_path, ready_dir, true)
    }

    pub fn compile_with_ready_dir_strict(
        self,
        calib: Option<&LlamaCalibData>,
        ple_out_path: Option<&Path>,
        ready_dir: Option<&Path>,
        strict_codes: bool,
    ) -> Result<(Vec<u8>, CompileLlmSummary)> {
        compile_qwen4_moe_pack_with_ready_dir(self, calib, ple_out_path, ready_dir, strict_codes)
    }
}

/// Check the projections, bit plans, and required tensor headers without reading weight values.
///
/// For routed experts, this checks only the single-expert per-bank resident limit
/// (`MAX_BANK_WEIGHT_BYTES`), not multi-expert slab totals or whole-model 4-bank card DDR
/// allocation.
pub fn validate_qwen4_moe_plan<'a, S: Qwen4MoEWeightSource>(
    src: &'a S,
    opts: &'a CompileLlmOptions,
    expert_bits_map: Option<&'a Qwen4MoEExpertBitsMap>,
) -> Result<Qwen4MoECompilePlan<'a, S>> {
    let cfg = src.config();
    cfg.validate()?;
    validate_qwen4_moe_options(opts)?;
    let n_layers = cfg.layers_to_emit(opts);
    opts.validate_bits_map(n_layers)?;
    if let Some(map) = expert_bits_map {
        for &l in map.keys() {
            if l >= n_layers {
                return Err(EmitError::Other(format!(
                    "expert_bits_map layer {l} is out of range (expected 0..{n_layers}, model has {} layers)",
                    cfg.num_hidden_layers
                )));
            }
        }
    }
    let core_mode = if opts.decode_global4 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };

    let mut static_shards = HashMap::new();
    let mut check_projection = |layer: Option<usize>,
                                role: &'static str,
                                [oc, ic]: [usize; 2]|
     -> Result<()> {
        let name = || layer.map_or_else(|| role.to_string(), |l| format!("{role} in layer {l}"));
        let (input, output) = opts.effective_act_bits_for(role);
        let knobs = opts
            .knobs
            .with_act_bits(input, output)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());

        if matches!(role, "moe_gate_up_proj" | "moe_down_proj") {
            let l = layer.expect("routed expert belongs to a layer");
            let widths: Vec<u8> = match expert_bits_map.and_then(|m| m.get(&l)) {
                Some((gb, db)) => {
                    if gb.len() != cfg.num_experts || db.len() != cfg.num_experts {
                        return Err(EmitError::Other(format!(
                            "layer {l} expert_bits_map len ({}, {}) != num_experts {}",
                            gb.len(),
                            db.len(),
                            cfg.num_experts
                        )));
                    }
                    let src_vec = if role == "moe_gate_up_proj" { gb } else { db };
                    let mut distinct = Vec::new();
                    for &b in src_vec {
                        if !matches!(b, 2 | 4 | 6 | 8) {
                            return Err(EmitError::Other(format!(
                                "{}: unsupported weight bitwidth {b} (expected 2, 4, 6, or 8)",
                                name()
                            )));
                        }
                        if !distinct.contains(&b) {
                            distinct.push(b);
                        }
                    }
                    distinct
                }
                None => vec![opts.effective_bits_for(Some(l), role)],
            };
            for bits in widths {
                if !matches!(bits, 2 | 4 | 6 | 8) {
                    return Err(EmitError::Other(format!(
                        "{}: unsupported weight bitwidth {bits} (expected 2, 4, 6, or 8)",
                        name()
                    )));
                }
                if bits == 6 && input != 16 {
                    return Err(EmitError::Other(format!(
                        "{}: W6 requires 16-bit input activations",
                        name()
                    )));
                }
                if !shards_fit_resident_budget(oc, ic, bits, 1, core_mode, &[], knobs) {
                    return Err(EmitError::Other(format!(
                        "{}: routed expert (W{bits}) exceeds the {} MiB per-bank resident budget",
                        name(),
                        n40c_target::MAX_BANK_WEIGHT_BYTES / (1024 * 1024),
                    )));
                }
            }
        } else {
            let bits = opts.effective_bits_for(layer, role);
            if !matches!(bits, 2 | 4 | 6 | 8) {
                return Err(EmitError::Other(format!(
                    "{}: unsupported weight bitwidth {bits} (expected 2, 4, 6, or 8)",
                    name()
                )));
            }
            if bits == 6 && input != 16 {
                return Err(EmitError::Other(format!(
                    "{}: W6 requires 16-bit input activations",
                    name()
                )));
            }
            let n_shards = compute_shard_count_for_mode_resident_checked(
                oc,
                ic,
                bits,
                opts.oc_shards.max(1),
                role == "lm_head",
                core_mode,
                &[],
                knobs,
            )?;
            if n_shards > 64 {
                return Err(EmitError::Other(format!(
                    "{}: Qwen4-MoE supports at most 64 projection shards",
                    name()
                )));
            }
            static_shards.insert((layer, role), n_shards);
        }
        Ok(())
    };

    check_projection(None, "lm_head", [cfg.vocab_size, cfg.hidden_size])?;
    for l in 0..n_layers {
        for (role, shape) in cfg.layer_projections(l, opts.fuse_qkv_mlp) {
            check_projection(Some(l), role, shape)?;
        }
    }
    validate_checkpoint_tensors(src, n_layers)?;
    Ok(Qwen4MoECompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        core_mode,
        static_shards,
    })
}

fn validate_checkpoint_tensors<S: Qwen4MoEWeightSource>(src: &S, n_layers: usize) -> Result<()> {
    let cfg = src.config();
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        let shape = src
            .tensor_shape(name)
            .ok_or_else(|| EmitError::Other(format!("missing Qwen4/3.5-MoE tensor '{name}'")))?;
        check_shape(name, shape, expected)
    };
    let refuse_present = |name: &str| -> Result<()> {
        if src.has_tensor(name) {
            return Err(EmitError::Other(format!(
                "unexpected tensor '{name}' for {}",
                cfg.model_type
            )));
        }
        Ok(())
    };
    let h = cfg.hidden_size;
    let hc_dims = cfg.hc_dims()?;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;
    let experts = cfg.num_experts;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let hv = cfg.linear_num_value_heads;
    let dv = cfg.linear_value_head_dim;
    let ck = cfg.linear_conv_kernel_dim;
    let q_dim = cfg.q_dim();
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();

    let check_hc = |prefix: &str, hc: usize, lr: usize, with_inject: bool| -> Result<()> {
        let hc_h = hc * h;
        let norm_name = format!("{prefix}.hc_norm.weight");
        let norm_shape = src
            .tensor_shape(&norm_name)
            .ok_or_else(|| EmitError::Other(format!("missing Qwen4-MoE tensor '{norm_name}'")))?;
        check_hc_norm_shape(&norm_name, norm_shape, hc, h)?;
        check(
            &format!("{prefix}.input_mix_weight_down.weight"),
            &[lr, hc_h],
        )?;
        check(&format!("{prefix}.input_mix_weight_up.weight"), &[hc_h, lr])?;
        if with_inject {
            check(&format!("{prefix}.block_inject_weight.weight"), &[hc, hc_h])?;
        }
        Ok(())
    };
    let check_mlp = |keys: [String; 3], width: usize| -> Result<()> {
        for (name, shape) in keys.iter().zip([[width, h], [width, h], [h, width]]) {
            check(name, &shape)?;
        }
        Ok(())
    };

    check(&cfg.tkey("embed_tokens.weight"), &[cfg.vocab_size, h])?;
    if let Some((hc, lr)) = hc_dims {
        check_hc(&cfg.tkey("hyper_connection_mixer"), hc, lr, false)?;
        refuse_present(&cfg.tkey("norm.weight"))?;
    } else {
        check(&cfg.tkey("norm.weight"), &[h])?;
        refuse_present(&cfg.tkey("hyper_connection_mixer.hc_norm.weight"))?;
    }
    if !cfg.tie_word_embeddings {
        check("lm_head.weight", &[cfg.vocab_size, h])?;
    }

    for l in 0..n_layers {
        if cfg.is_ple_layer(l) {
            let (hc, _) = hc_dims.ok_or_else(|| {
                EmitError::Other(format!("layer {l} PLE requested without hyper-connections"))
            })?;
            let hc_h = hc * h;
            let (ped, ple_ck, _, ngram_size, _) = cfg.ple_dims()?;
            let p = cfg.tkey(&format!("layers.{l}.ple"));
            let n_heads = cfg.ple_num_heads();
            check(&format!("{p}.key_proj.weight"), &[hc_h, ped])?;
            check(&format!("{p}.value_proj.weight"), &[h, ped])?;
            for tag in ["norm_key", "norm_query", "norm_conv"] {
                let name = format!("{p}.{tag}.weight");
                let shape = src.tensor_shape(&name).ok_or_else(|| {
                    EmitError::Other(format!("missing Qwen4-MoE tensor '{name}'"))
                })?;
                check_hc_norm_shape(&name, shape, hc, h)?;
            }
            let conv_name = format!("{p}.conv1d.weight");
            let conv_shape = src.tensor_shape(&conv_name).ok_or_else(|| {
                EmitError::Other(format!("missing Qwen4-MoE tensor '{conv_name}'"))
            })?;
            check_conv1d_shape(&conv_name, conv_shape, hc_h, ple_ck)?;
            check(
                &format!("{p}.ple_embedding.layer_multipliers"),
                &[ngram_size],
            )?;
            check(
                &format!("{p}.ple_embedding.ngram_heads_vocab_sizes"),
                &[n_heads],
            )?;
            check(
                &format!("{p}.ple_embedding.ngram_heads_offsets"),
                &[n_heads],
            )?;
            if src.ple_table_total_rows(l)? == 0 {
                return Err(EmitError::Other(format!(
                    "layer {l}: PLE n-gram table is empty"
                )));
            }
        } else {
            refuse_present(&cfg.tkey(&format!("layers.{l}.ple.key_proj.weight")))?;
        }

        if let Some((hc, lr)) = hc_dims {
            check_hc(
                &cfg.tkey(&format!("layers.{l}.attn_hyper_connection")),
                hc,
                lr,
                true,
            )?;
            check_hc(
                &cfg.tkey(&format!("layers.{l}.mlp_hyper_connection")),
                hc,
                lr,
                true,
            )?;
            refuse_present(&cfg.tkey(&format!("layers.{l}.input_layernorm.weight")))?;
            refuse_present(&cfg.tkey(&format!("layers.{l}.post_attention_layernorm.weight")))?;
        } else {
            check(
                &cfg.tkey(&format!("layers.{l}.input_layernorm.weight")),
                &[h],
            )?;
            check(
                &cfg.tkey(&format!("layers.{l}.post_attention_layernorm.weight")),
                &[h],
            )?;
            refuse_present(&cfg.tkey(&format!("layers.{l}.attn_hyper_connection.hc_norm.weight")))?;
            refuse_present(&cfg.tkey(&format!("layers.{l}.mlp_hyper_connection.hc_norm.weight")))?;
        }

        if cfg.is_linear_attn_layer(l) {
            let la = cfg.tkey(&format!("layers.{l}.linear_attn"));
            check(&format!("{la}.in_proj_qkv.weight"), &[gdn_conv, h])?;
            check(&format!("{la}.in_proj_z.weight"), &[gdn_val, h])?;
            check(&format!("{la}.in_proj_a.weight"), &[hv, h])?;
            check(&format!("{la}.in_proj_b.weight"), &[hv, h])?;
            let conv_name = format!("{la}.conv1d.weight");
            let conv_shape = src.tensor_shape(&conv_name).ok_or_else(|| {
                EmitError::Other(format!("missing Qwen4-MoE tensor '{conv_name}'"))
            })?;
            check_conv1d_shape(&conv_name, conv_shape, gdn_conv, ck)?;
            check(&format!("{la}.A_log"), &[hv])?;
            check(&format!("{la}.dt_bias"), &[hv])?;
            check(&format!("{la}.norm.weight"), &[dv])?;
            check(&format!("{la}.out_proj.weight"), &[h, gdn_val])?;
        } else {
            let sa = cfg.tkey(&format!("layers.{l}.self_attn"));
            check(&format!("{sa}.q_proj.weight"), &[q_out, h])?;
            check(&format!("{sa}.k_proj.weight"), &[kv_dim, h])?;
            check(&format!("{sa}.v_proj.weight"), &[kv_dim, h])?;
            check(&format!("{sa}.o_proj.weight"), &[h, q_dim])?;
            for norm in ["q_norm", "k_norm"] {
                let name = format!("{sa}.{norm}.weight");
                if src.has_tensor(&name) {
                    check(&name, &[cfg.head_dim])?;
                }
            }
        }

        check(
            &cfg.tkey(&format!("layers.{l}.mlp.gate.weight")),
            &[experts, h],
        )?;
        if si > 0 {
            check_mlp(shared_expert_weight_keys(src, l)?, si)?;
            let gate_key = cfg.tkey(&format!("layers.{l}.mlp.shared_expert_gate.weight"));
            if let Some(shape) = src.tensor_shape(&gate_key)
                && shape != [1, h]
                && shape != [h]
            {
                return Err(EmitError::Other(format!(
                    "{gate_key}: shape {shape:?}, expected [1, {h}] or [{h}]"
                )));
            }
        }
        let mut stacked = false;
        for e in 0..experts {
            if let Some(keys) =
                mlp_weight_keys(src, &cfg.tkey(&format!("layers.{l}.mlp.experts.{e}")))
            {
                check_mlp(keys, mi)?;
            } else {
                stacked = true;
            }
        }
        if stacked {
            let gu_key = cfg.tkey(&format!("layers.{l}.mlp.experts.gate_up_proj"));
            let dn_key = cfg.tkey(&format!("layers.{l}.mlp.experts.down_proj"));
            let gu_shape = src
                .tensor_shape(&gu_key)
                .ok_or_else(|| EmitError::Other(format!("missing Qwen4-MoE tensor '{gu_key}'")))?;
            if gu_shape != [experts, 2 * mi, h] && gu_shape != [experts, h, 2 * mi] {
                return Err(EmitError::Other(format!(
                    "{gu_key}: shape {gu_shape:?}, expected [{experts}, {}, {h}] or [{experts}, {h}, {}]",
                    2 * mi,
                    2 * mi
                )));
            }
            let dn_shape = src
                .tensor_shape(&dn_key)
                .ok_or_else(|| EmitError::Other(format!("missing Qwen4-MoE tensor '{dn_key}'")))?;
            if dn_shape != [experts, h, mi] && dn_shape != [experts, mi, h] {
                return Err(EmitError::Other(format!(
                    "{dn_key}: shape {dn_shape:?}, expected [{experts}, {h}, {mi}] or [{experts}, {mi}, {h}]"
                )));
            }
        }
    }
    Ok(())
}

// ============================================================================
// FP32 Forward Pass + Per-Role & Per-Expert Calibration
// ============================================================================

pub(crate) fn record_calib_proj(
    calib: &mut LlamaCalibData,
    proj_name: &str,
    xs_raw: &[Vec<f32>],
    ys: &[Vec<f32>],
    oc: usize,
    collect_inputs: bool,
    hadamard_max_block: usize,
) {
    if xs_raw.is_empty() || ys.is_empty() {
        return;
    }
    let xs_cal = if hadamard_max_block > 1 {
        fwht_vecs(xs_raw, hadamard_max_block)
    } else {
        xs_raw.to_vec()
    };
    let smooth = vec![1.0f32; xs_cal[0].len()];
    let scales = compute_per_channel_out_scales(&xs_cal, ys, &smooth, oc);
    calib.out_scales.insert(proj_name.to_string(), scales);
    if collect_inputs {
        calib
            .calib_inputs
            .entry(proj_name.to_string())
            .or_default()
            .extend(xs_cal);
    }
}

/// Collect per-projection output scales and, for GPTQ, the projection inputs.
pub fn calibrate_qwen4_moe_fp32_chunks_rot<S: Qwen4MoEWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<LlamaCalibData> {
    let (_, calib) = forward_fp32(
        src,
        chunks,
        max_layers,
        collect_inputs,
        hadamard_max_block,
        false,
    )?;
    Ok(calib)
}

fn forward_fp32<S: Qwen4MoEWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
    retain_logits: bool,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    if chunks.iter().all(|c| c.is_empty()) {
        return Err(EmitError::Other("empty calibration chunks".into()));
    }
    let cfg = src.config();
    cfg.validate()?;
    validate_hadamard_block(hadamard_max_block)?;
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    if n_layers == 0 {
        return Err(EmitError::Other(
            "Qwen4-MoE --max-layers must be positive".into(),
        ));
    }
    let h = cfg.hidden_size;
    let hc_dims = cfg.hc_dims()?;
    let eps = cfg.rms_norm_eps;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let hv = cfg.linear_num_value_heads;
    let dv = cfg.linear_value_head_dim;
    let ck = cfg.linear_conv_kernel_dim;
    let q_dim = cfg.q_dim();
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;

    let embed = src.read_tensor_shaped(&cfg.tkey("embed_tokens.weight"), &[cfg.vocab_size, h])?;
    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let base_rows = embed_token_rows(
        &embed,
        cfg.vocab_size,
        h,
        chunks.iter().flat_map(|c| c.iter().copied()),
    )?;
    drop(embed);
    let total_tok = base_rows.len();
    let mut hypers: Vec<Vec<f32>> = if let Some((hc, _)) = hc_dims {
        base_rows
            .into_iter()
            .map(|row| {
                let mut hyp = Vec::with_capacity(hc * h);
                for _ in 0..hc {
                    hyp.extend_from_slice(&row);
                }
                hyp
            })
            .collect()
    } else {
        base_rows
    };

    let mut calib = LlamaCalibData::default();

    for l in 0..n_layers {
        // 1. Optional Host PLE (runs at start of layer before attn_hc).
        if cfg.is_ple_layer(l) {
            let (hc, _) = hc_dims.ok_or_else(|| {
                EmitError::Other(format!("layer {l} PLE requested without hyper-connections"))
            })?;
            let hc_h = hc * h;
            let (ple_embed_dim, ple_conv_k, ple_conv_d, ngram_size, heads_per_ngram) =
                cfg.ple_dims()?;
            let ple = read_ple_layer_weights(src, l)?;
            let state_len = (ple_conv_k - 1) * ple_conv_d;
            let mut cursor = 0usize;
            for ch in chunks {
                let (row_ids_seq, _) = qwen4_ngram_row_ids(
                    ch,
                    &ple.layer_multipliers,
                    &ple.ngram_heads_vocab_sizes,
                    &ple.ngram_heads_offsets,
                    cfg.eos_token_id(),
                    ngram_size,
                    heads_per_ngram,
                    None,
                );
                let mut conv_ring = vec![vec![0.0f32; hc_h]; state_len];
                for (pos, rids) in row_ids_seq.iter().enumerate() {
                    let emb_row = src.read_ple_ngram_rows_f32(l, rids)?;
                    ple_step_inplace(
                        &mut hypers[cursor + pos],
                        &emb_row,
                        &ple,
                        &mut conv_ring,
                        hc,
                        h,
                        ple_embed_dim,
                        ple_conv_k,
                        ple_conv_d,
                        eps,
                    );
                }
                cursor += ch.len();
            }
        }

        // 2. Attention/GDN hyper-connection route (Qwen4) or pre-norm (Qwen3.5/3.6) -> mixer.
        let (attn_xs, attn_injs) = if let Some((hc, lr)) = hc_dims {
            let attn_hc = read_hc_weights(
                src,
                &cfg.tkey(&format!("layers.{l}.attn_hyper_connection")),
                true,
            )?;
            let mut xs = Vec::with_capacity(total_tok);
            let mut injs = Vec::with_capacity(total_tok);
            for hyp in &hypers {
                let (m, inj) = attn_hc.route_one(hyp, hc, h, lr, eps);
                xs.push(m);
                injs.push(inj.expect("attn_hc has block_inject"));
            }
            (xs, Some(injs))
        } else {
            let in_ln = read_zero_centered_norm(
                src,
                &cfg.tkey(&format!("layers.{l}.input_layernorm.weight")),
                h,
            )?;
            let xs = hypers
                .iter()
                .map(|x| rms_norm_f32(x, &in_ln, eps))
                .collect();
            (xs, None)
        };

        let attn_outs = if cfg.is_linear_attn_layer(l) {
            let la = cfg.tkey(&format!("layers.{l}.linear_attn"));
            let w_qkv =
                src.read_tensor_shaped(&format!("{la}.in_proj_qkv.weight"), &[gdn_conv, h])?;
            let w_z = src.read_tensor_shaped(&format!("{la}.in_proj_z.weight"), &[gdn_val, h])?;
            let w_a = src.read_tensor_shaped(&format!("{la}.in_proj_a.weight"), &[hv, h])?;
            let w_b = src.read_tensor_shaped(&format!("{la}.in_proj_b.weight"), &[hv, h])?;
            let conv_name = format!("{la}.conv1d.weight");
            let (conv_shape, conv_w) = src.read_tensor_f32(&conv_name)?;
            check_conv1d_shape(&conv_name, &conv_shape, gdn_conv, ck)?;
            check_shape(&conv_name, &[conv_w.len()], &[gdn_conv * ck])?;
            let a_log = src.read_tensor_shaped(&format!("{la}.A_log"), &[hv])?;
            let dt_bias = src.read_tensor_shaped(&format!("{la}.dt_bias"), &[hv])?;
            let norm_w = src.read_tensor_shaped(&format!("{la}.norm.weight"), &[dv])?;
            let w_out = src.read_tensor_shaped(&format!("{la}.out_proj.weight"), &[h, gdn_val])?;

            let qkvs = matmul_batch_f32(&w_qkv, gdn_conv, h, &attn_xs);
            let zs = matmul_batch_f32(&w_z, gdn_val, h, &attn_xs);
            let a_vals = matmul_batch_f32(&w_a, hv, h, &attn_xs);
            let b_vals = matmul_batch_f32(&w_b, hv, h, &attn_xs);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gdn_qkv_proj"),
                &attn_xs,
                &qkvs,
                gdn_conv,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gdn_z_proj"),
                &attn_xs,
                &zs,
                gdn_val,
                false,
                hadamard_max_block,
            );

            let mut core_all = Vec::with_capacity(total_tok);
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let core = qwen4_gdn_chunk_f32(
                    &qkvs[cursor..cursor + clen],
                    &zs[cursor..cursor + clen],
                    &a_vals[cursor..cursor + clen],
                    &b_vals[cursor..cursor + clen],
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &norm_w,
                    cfg.linear_num_key_heads,
                    hv,
                    cfg.linear_key_head_dim,
                    dv,
                    ck,
                    eps,
                    cfg.uses_sigmoid_gdn_gate(),
                );
                core_all.extend(core);
                cursor += clen;
            }
            let outs = matmul_batch_f32(&w_out, h, gdn_val, &core_all);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gdn_out_proj"),
                &core_all,
                &outs,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            outs
        } else {
            let sa = cfg.tkey(&format!("layers.{l}.self_attn"));
            let qw = src.read_tensor_shaped(&format!("{sa}.q_proj.weight"), &[q_out, h])?;
            let kw = src.read_tensor_shaped(&format!("{sa}.k_proj.weight"), &[kv_dim, h])?;
            let vw = src.read_tensor_shaped(&format!("{sa}.v_proj.weight"), &[kv_dim, h])?;
            let ow = src.read_tensor_shaped(&format!("{sa}.o_proj.weight"), &[h, q_dim])?;
            let q_norm: Option<Vec<f32>> = src
                .read_optional_tensor_shaped(&format!("{sa}.q_norm.weight"), &[cfg.head_dim])?
                .map(|v| v.into_iter().map(|w| 1.0 + w).collect());
            let k_norm: Option<Vec<f32>> = src
                .read_optional_tensor_shaped(&format!("{sa}.k_norm.weight"), &[cfg.head_dim])?
                .map(|v| v.into_iter().map(|w| 1.0 + w).collect());

            let q_raws = matmul_batch_f32(&qw, q_out, h, &attn_xs);
            let k_raws = matmul_batch_f32(&kw, kv_dim, h, &attn_xs);
            let v_raws = matmul_batch_f32(&vw, kv_dim, h, &attn_xs);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_q_proj"),
                &attn_xs,
                &q_raws,
                q_out,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_k_proj"),
                &attn_xs,
                &k_raws,
                kv_dim,
                false,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_v_proj"),
                &attn_xs,
                &v_raws,
                kv_dim,
                false,
                hadamard_max_block,
            );

            let attns = full_attention_chunks(
                cfg,
                &chunk_lens,
                [&q_raws, &k_raws, &v_raws],
                [q_norm.as_deref(), k_norm.as_deref()],
            );
            let os = matmul_batch_f32(&ow, h, q_dim, &attns);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_o_proj"),
                &attns,
                &os,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            os
        };

        if let (Some((hc, _)), Some(injs)) = (hc_dims, attn_injs.as_ref()) {
            for ((hyp, out), inj) in hypers.iter_mut().zip(attn_outs.iter()).zip(injs.iter()) {
                HcWeights::inject_one(hyp, out, inj, hc, h);
            }
        } else {
            for (hyp, out) in hypers.iter_mut().zip(attn_outs.iter()) {
                for (a, &b) in hyp.iter_mut().zip(out.iter()) {
                    *a += b;
                }
            }
        }

        // 3. MLP hyper-connection route (Qwen4) or pre-norm (Qwen3.5/3.6) -> MoE (+ shared).
        let (mlp_xs, mlp_injs) = if let Some((hc, lr)) = hc_dims {
            let mlp_hc = read_hc_weights(
                src,
                &cfg.tkey(&format!("layers.{l}.mlp_hyper_connection")),
                true,
            )?;
            let mut xs = Vec::with_capacity(total_tok);
            let mut injs = Vec::with_capacity(total_tok);
            for hyp in &hypers {
                let (m, inj) = mlp_hc.route_one(hyp, hc, h, lr, eps);
                xs.push(m);
                injs.push(inj.expect("mlp_hc has block_inject"));
            }
            (xs, Some(injs))
        } else {
            let post_ln = read_zero_centered_norm(
                src,
                &cfg.tkey(&format!("layers.{l}.post_attention_layernorm.weight")),
                h,
            )?;
            let xs = hypers
                .iter()
                .map(|x| rms_norm_f32(x, &post_ln, eps))
                .collect();
            (xs, None)
        };

        let router_w = src.read_tensor_shaped(
            &cfg.tkey(&format!("layers.{l}.mlp.gate.weight")),
            &[cfg.num_experts, h],
        )?;
        let mut moe_outs = vec![vec![0.0f32; h]; total_tok];

        if si > 0 {
            let (sgw, suw, sdw, sg_gate) = src.read_shared_expert_weights(l)?;
            let sgs = matmul_batch_f32(&sgw, si, h, &mlp_xs);
            let sus = matmul_batch_f32(&suw, si, h, &mlp_xs);
            let sacts: Vec<Vec<f32>> = sgs
                .iter()
                .zip(sus.iter())
                .map(|(g, u)| swiglu_vec(g, u))
                .collect();
            let sds = matmul_batch_f32(&sdw, h, si, &sacts);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_gate_proj"),
                &mlp_xs,
                &sgs,
                si,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_up_proj"),
                &mlp_xs,
                &sus,
                si,
                false,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_down_proj"),
                &sacts,
                &sds,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            for ((mo, sd), x) in moe_outs.iter_mut().zip(sds.iter()).zip(mlp_xs.iter()) {
                let g_scale = match sg_gate.as_deref() {
                    Some(w) => {
                        let dot: f32 = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
                        sigmoid_f32(dot)
                    }
                    None => 1.0,
                };
                for (a, &b) in mo.iter_mut().zip(sd.iter()) {
                    *a += b * g_scale;
                }
            }
        }

        let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.num_experts];
        for (t, xn) in mlp_xs.iter().enumerate() {
            let routed = route_softmax_topk_f32(
                xn,
                &router_w,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            );
            for (eid, wt) in routed {
                expert_tokens[eid].push((t, wt));
            }
        }
        for (e, toks) in expert_tokens.iter().enumerate() {
            let gate_up_key = format!("layer_{l:02}_moe_e{e:03}_gate_up");
            let down_key = format!("layer_{l:02}_moe_e{e:03}_down");
            if toks.is_empty() {
                // An empty entry records a routed expert with zero calibration tokens.
                if collect_inputs {
                    calib.calib_inputs.insert(gate_up_key, Vec::new());
                    calib.calib_inputs.insert(down_key, Vec::new());
                }
                continue;
            }
            let (gw, uw, dw) = src.read_expert_weights(l, e)?;
            let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| mlp_xs[t].clone()).collect();
            let gs = matmul_batch_f32(&gw, mi, h, &ex_xs);
            let us = matmul_batch_f32(&uw, mi, h, &ex_xs);
            let mut gus = Vec::with_capacity(toks.len());
            let mut acts = Vec::with_capacity(toks.len());
            for (g, u) in gs.iter().zip(us.iter()) {
                let mut gu = Vec::with_capacity(2 * mi);
                gu.extend_from_slice(g);
                gu.extend_from_slice(u);
                gus.push(gu);
                acts.push(swiglu_vec(g, u));
            }
            let ds = matmul_batch_f32(&dw, h, mi, &acts);
            record_calib_proj(
                &mut calib,
                &gate_up_key,
                &ex_xs,
                &gus,
                2 * mi,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &down_key,
                &acts,
                &ds,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            for (&(t, wt), dv) in toks.iter().zip(ds.iter()) {
                for (a, &b) in moe_outs[t].iter_mut().zip(dv.iter()) {
                    *a += b * wt;
                }
            }
        }

        if let (Some((hc, _)), Some(injs)) = (hc_dims, mlp_injs.as_ref()) {
            for ((hyp, out), inj) in hypers.iter_mut().zip(moe_outs.iter()).zip(injs.iter()) {
                HcWeights::inject_one(hyp, out, inj, hc, h);
            }
        } else {
            for (hyp, out) in hypers.iter_mut().zip(moe_outs.iter()) {
                for (a, &b) in hyp.iter_mut().zip(out.iter()) {
                    *a += b;
                }
            }
        }
    }

    // 4. Final hyper_connection_mixer (Qwen4) or zero-centered norm (Qwen3.5/3.6) -> lm_head.
    let lm_xns: Vec<Vec<f32>> = if let Some((hc, lr)) = hc_dims {
        let final_hc = read_hc_weights(src, &cfg.tkey("hyper_connection_mixer"), false)?;
        hypers
            .iter()
            .map(|hyp| final_hc.route_one(hyp, hc, h, lr, eps).0)
            .collect()
    } else {
        let final_ln = read_zero_centered_norm(src, &cfg.tkey("norm.weight"), h)?;
        hypers
            .iter()
            .map(|x| rms_norm_f32(x, &final_ln, eps))
            .collect()
    };
    let lm_w = if cfg.tie_word_embeddings {
        src.read_tensor_shaped(&cfg.tkey("embed_tokens.weight"), &[cfg.vocab_size, h])?
    } else {
        src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h])?
    };

    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let lm_rot = (hadamard_max_block > 1).then(|| fwht_vecs(&lm_xns, hadamard_max_block));
    let lm_xns_cal = lm_rot.as_deref().unwrap_or(&lm_xns);
    let mut lm_gmax = 1e-6f32;
    for (batch, batch_cal) in lm_xns.chunks(64).zip(lm_xns_cal.chunks(64)) {
        let ys = matmul_batch_f32(&lm_w, cfg.vocab_size, h, batch);
        for (x, y) in batch_cal.iter().zip(ys) {
            let x_peak = x.iter().fold(1e-7f32, |m, &v| m.max(v.abs()));
            let y_peak = y.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            lm_gmax = lm_gmax.max(y_peak / x_peak);
            if retain_logits {
                all_logits.push(y);
            }
        }
    }
    calib
        .out_scales
        .insert("lm_head".into(), vec![(lm_gmax * 1.25 / 127.0).max(1e-7)]);
    if collect_inputs {
        calib
            .calib_inputs
            .insert("lm_head".into(), lm_rot.unwrap_or(lm_xns));
    }

    Ok((all_logits, calib))
}

// ============================================================================
// Ready-Made GPU-Solved Codes (`QWEN4_CODES=DIR`)
// ============================================================================

const QWEN4_OUT_SCALES_MAGIC: [u8; 4] = *b"Q4OS";

fn ready_code_blob_len(oc: usize, ic: usize, bits: u8, label: &str) -> Result<(usize, usize)> {
    let oc_ic = oc
        .checked_mul(ic)
        .ok_or_else(|| EmitError::Other(format!("{label}: ready-code dimensions overflow")))?;
    let code_bytes = match bits {
        2 => {
            if !ic.is_multiple_of(4) {
                return Err(EmitError::Other(format!(
                    "{label}: W2 ready codes require ic ({ic}) divisible by 4"
                )));
            }
            oc_ic / 4
        }
        4 => {
            if !ic.is_multiple_of(2) {
                return Err(EmitError::Other(format!(
                    "{label}: W4 ready codes require ic ({ic}) divisible by 2"
                )));
            }
            oc_ic / 2
        }
        6 | 8 => oc_ic,
        other => {
            return Err(EmitError::Other(format!(
                "{label}: unsupported ready-code bitwidth {other}"
            )));
        }
    };
    let scale_bytes = oc
        .checked_mul(4)
        .ok_or_else(|| EmitError::Other(format!("{label}: ready-code scale size overflow")))?;
    let expected_len = code_bytes
        .checked_add(scale_bytes)
        .ok_or_else(|| EmitError::Other(format!("{label}: ready-code total size overflow")))?;
    Ok((code_bytes, expected_len))
}

fn unpack_ready_codes(
    raw: &[u8],
    oc: usize,
    ic: usize,
    bits: u8,
    label: &str,
) -> Result<(QuantizedWeight, f32)> {
    let (code_bytes, expected_len) = ready_code_blob_len(oc, ic, bits, label)?;
    if raw.len() != expected_len {
        return Err(EmitError::Other(format!(
            "{label}: ready-code blob len {} != expected {expected_len}",
            raw.len()
        )));
    }
    let timer = Stage::DecodeCodes.start();
    let (packed, scale_bytes) = raw.split_at(code_bytes);
    let qdata: Vec<i8> = match bits {
        2 => packed
            .iter()
            .flat_map(|&b| {
                [
                    (b & 3) as i8 - 2,
                    ((b >> 2) & 3) as i8 - 2,
                    ((b >> 4) & 3) as i8 - 2,
                    ((b >> 6) & 3) as i8 - 2,
                ]
            })
            .collect(),
        4 => packed
            .iter()
            .flat_map(|&b| [((b << 4) as i8) >> 4, (b as i8) >> 4])
            .collect(),
        _ => packed.iter().map(|&b| b as i8).collect(),
    };
    let scales: Vec<f32> = scale_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let (low, high): (i16, i16) = match bits {
        2 => (-2, 1),
        4 => (-8, 7),
        6 => (-34, 29),
        8 => (-128, 127),
        _ => unreachable!(),
    };
    if !qdata.iter().all(|&q| (low..=high).contains(&i16::from(q))) {
        return Err(EmitError::Other(format!(
            "{label}: ready code out of [{low}..={high}] for W{bits}"
        )));
    }
    if !scales.iter().all(|s| s.is_finite() && *s > 0.0) {
        return Err(EmitError::Other(format!(
            "{label}: ready scales contain non-finite or non-positive values"
        )));
    }
    let mut sum_sq = 0.0f64;
    for r in 0..oc {
        let sc = f64::from(scales[r]);
        let row = &qdata[r * ic..(r + 1) * ic];
        let mut rsq = 0.0f64;
        for &q in row {
            let v = f64::from(q);
            rsq += v * v;
        }
        sum_sq += rsq * sc * sc;
    }
    let w_rms = (sum_sq / ((oc * ic).max(1) as f64)).sqrt() as f32;
    timer.finish(raw.len());
    Ok((
        QuantizedWeight {
            qdata,
            scales,
            bits,
        },
        w_rms,
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyBankEntry {
    offset: u64,
    bits: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyBankIndex {
    oc: usize,
    ic: usize,
    experts: Vec<ReadyBankEntry>,
}

struct ReadyExpertBank {
    oc: usize,
    ic: usize,
    experts: Vec<ReadyBankEntry>,
    blob: Vec<u8>,
}

impl ReadyExpertBank {
    fn validate_header(
        dir: &Path,
        l: usize,
        bank_tag: &str,
        oc: usize,
        ic: usize,
        expected_bits: &[u8],
    ) -> Result<()> {
        Self::validate_header_padded(dir, l, bank_tag, oc, ic, ic, expected_bits)
    }

    fn validate_header_padded(
        dir: &Path,
        l: usize,
        bank_tag: &str,
        oc: usize,
        k_logical: usize,
        k_padded: usize,
        expected_bits: &[u8],
    ) -> Result<()> {
        if k_padded < k_logical {
            return Err(EmitError::Other(format!(
                "layer {l} {bank_tag}: k_padded ({k_padded}) < k_logical ({k_logical})"
            )));
        }
        let stem = format!("layer_{l:02}_{bank_tag}");
        let idx_path = dir.join(format!("{stem}.json"));
        let q_path = dir.join(format!("{stem}.q"));
        let idx_raw = std::fs::read(&idx_path).map_err(|e| {
            EmitError::Other(format!(
                "reading ready expert index {}: {e}",
                idx_path.display()
            ))
        })?;
        let index: ReadyBankIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
            EmitError::Other(format!(
                "parsing ready expert index {}: {e}",
                idx_path.display()
            ))
        })?;
        if index.oc != oc || (index.ic != k_logical && index.ic != k_padded) {
            return Err(EmitError::Other(if k_logical == k_padded {
                format!(
                    "{stem}: ready bank shape ({}, {}) != expected ({oc}, {k_logical})",
                    index.oc, index.ic
                )
            } else {
                format!(
                    "{stem}: ready bank shape ({}, {}) != expected ({oc}, {k_logical}) or ({oc}, {k_padded})",
                    index.oc, index.ic
                )
            }));
        }
        let blob_len = std::fs::metadata(&q_path)
            .map_err(|e| {
                EmitError::Other(format!(
                    "reading ready expert blob {}: {e}",
                    q_path.display()
                ))
            })?
            .len();
        if index.experts.len() != expected_bits.len() {
            return Err(EmitError::Other(format!(
                "{stem}: ready bank has {} experts, expected {}",
                index.experts.len(),
                expected_bits.len()
            )));
        }
        let mut ranges = Vec::with_capacity(index.experts.len());
        for (eid, &bits) in expected_bits.iter().enumerate() {
            let label = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
            let ent = index.experts.get(eid).ok_or_else(|| {
                EmitError::Other(format!(
                    "{label}: expert {eid} out of range (len={})",
                    index.experts.len()
                ))
            })?;
            if ent.bits != bits {
                return Err(EmitError::Other(format!(
                    "{label}: ready expert bits {} != expected {bits}",
                    ent.bits
                )));
            }
            let (_, len) = ready_code_blob_len(oc, index.ic, bits, &label)?;
            let end = ent.offset.checked_add(len as u64).ok_or_else(|| {
                EmitError::Other(format!("{label}: ready expert offset overflow"))
            })?;
            if end > blob_len {
                return Err(EmitError::Other(format!(
                    "{label}: ready expert slice {}..{end} out of bounds (blob len {blob_len})",
                    ent.offset
                )));
            }
            ranges.push((ent.offset, end, eid));
        }
        ranges.sort_unstable();
        let mut expected_offset = 0;
        for (offset, end, eid) in ranges {
            if offset != expected_offset {
                return Err(EmitError::Other(format!(
                    "{stem} expert {eid}: ready expert offset {offset} != expected {expected_offset}"
                )));
            }
            expected_offset = end;
        }
        if expected_offset != blob_len {
            return Err(EmitError::Other(format!(
                "{stem}: ready expert blob len {blob_len} != expected {expected_offset}"
            )));
        }
        Ok(())
    }

    fn load_padded(
        dir: &Path,
        l: usize,
        bank_tag: &str,
        oc: usize,
        k_logical: usize,
        k_padded: usize,
    ) -> Result<Self> {
        let stem = format!("layer_{l:02}_{bank_tag}");
        let idx_path = dir.join(format!("{stem}.json"));
        let q_path = dir.join(format!("{stem}.q"));
        let idx_raw = std::fs::read(&idx_path).map_err(|e| {
            EmitError::Other(format!(
                "reading ready expert index {}: {e}",
                idx_path.display()
            ))
        })?;
        let index: ReadyBankIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
            EmitError::Other(format!(
                "parsing ready expert index {}: {e}",
                idx_path.display()
            ))
        })?;
        if index.oc != oc || (index.ic != k_logical && index.ic != k_padded) {
            return Err(EmitError::Other(if k_logical == k_padded {
                format!(
                    "{stem}: ready bank shape ({}, {}) != expected ({oc}, {k_logical})",
                    index.oc, index.ic
                )
            } else {
                format!(
                    "{stem}: ready bank shape ({}, {}) != expected ({oc}, {k_logical}) or ({oc}, {k_padded})",
                    index.oc, index.ic
                )
            }));
        }
        let timer = Stage::ReadCodes.start();
        let blob = std::fs::read(&q_path).map_err(|e| {
            EmitError::Other(format!(
                "reading ready expert blob {}: {e}",
                q_path.display()
            ))
        })?;
        timer.finish(blob.len());
        Ok(Self {
            oc,
            ic: index.ic,
            experts: index.experts,
            blob,
        })
    }

    fn decode_expert(
        &self,
        eid: usize,
        expected_bits: u8,
        label: &str,
    ) -> Result<(QuantizedWeight, f32)> {
        let ent = self.experts.get(eid).ok_or_else(|| {
            EmitError::Other(format!(
                "{label}: expert {eid} out of range (len={})",
                self.experts.len()
            ))
        })?;
        if ent.bits != expected_bits {
            return Err(EmitError::Other(format!(
                "{label}: ready expert bits {} != expected {expected_bits}",
                ent.bits
            )));
        }
        let (_, len) = ready_code_blob_len(self.oc, self.ic, expected_bits, label)?;
        let off = usize::try_from(ent.offset)
            .map_err(|_| EmitError::Other(format!("{label}: ready expert offset overflow")))?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| EmitError::Other(format!("{label}: ready expert offset overflow")))?;
        let slice = self.blob.get(off..end).ok_or_else(|| {
            EmitError::Other(format!(
                "{label}: ready expert slice {off}..{end} out of bounds (blob len {})",
                self.blob.len()
            ))
        })?;
        unpack_ready_codes(slice, self.oc, self.ic, expected_bits, label)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyStaticIndex {
    oc: usize,
    ic: usize,
    bits: u8,
}

pub(crate) fn validate_ready_expert_bank_header_padded(
    dir: &Path,
    l: usize,
    bank_tag: &str,
    oc: usize,
    k_logical: usize,
    k_padded: usize,
    expected_bits: &[u8],
) -> Result<()> {
    ReadyExpertBank::validate_header_padded(
        dir,
        l,
        bank_tag,
        oc,
        k_logical,
        k_padded,
        expected_bits,
    )
}

pub(crate) fn validate_ready_static_header(
    dir: &Path,
    proj_name: &str,
    oc: usize,
    ic: usize,
    bits: u8,
) -> Result<bool> {
    let static_dir = dir.join("static");
    if !static_dir.is_dir() {
        return Ok(false);
    }
    let idx_path = static_dir.join(format!("{proj_name}.json"));
    if !idx_path.exists() {
        return Ok(false);
    }
    let idx_raw = std::fs::read(&idx_path).map_err(|e| {
        EmitError::Other(format!(
            "reading ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    let idx: ReadyStaticIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
        EmitError::Other(format!(
            "parsing ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    if idx.oc != oc || idx.ic != ic || idx.bits != bits {
        return Err(EmitError::Other(format!(
            "ready static {proj_name}: ({}, {}, W{}) != expected ({oc}, {ic}, W{bits})",
            idx.oc, idx.ic, idx.bits
        )));
    }
    let (_, expected_len) = ready_code_blob_len(oc, ic, bits, proj_name)?;
    let q_path = static_dir.join(format!("{proj_name}.q"));
    let actual_len = std::fs::metadata(&q_path)
        .map_err(|e| {
            EmitError::Other(format!(
                "reading ready static blob {}: {e}",
                q_path.display()
            ))
        })?
        .len();
    if actual_len != expected_len as u64 {
        return Err(EmitError::Other(format!(
            "{proj_name}: ready-code blob len {actual_len} != expected {expected_len}"
        )));
    }
    Ok(true)
}

pub(crate) fn load_qwen4_ready_static(
    dir: &Path,
    proj_name: &str,
    oc: usize,
    ic: usize,
    bits: u8,
) -> Result<Option<(QuantizedWeight, f32)>> {
    let static_dir = dir.join("static");
    if !static_dir.is_dir() {
        return Ok(None);
    }
    let idx_path = static_dir.join(format!("{proj_name}.json"));
    let q_path = static_dir.join(format!("{proj_name}.q"));
    if !idx_path.exists() {
        return Ok(None);
    }
    let idx_raw = std::fs::read(&idx_path).map_err(|e| {
        EmitError::Other(format!(
            "reading ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    let idx: ReadyStaticIndex = serde_json::from_slice(&idx_raw).map_err(|e| {
        EmitError::Other(format!(
            "parsing ready static index {}: {e}",
            idx_path.display()
        ))
    })?;
    if idx.oc != oc || idx.ic != ic || idx.bits != bits {
        return Err(EmitError::Other(format!(
            "ready static {proj_name}: ({}, {}, W{}) != expected ({oc}, {ic}, W{bits})",
            idx.oc, idx.ic, idx.bits
        )));
    }
    let timer = Stage::ReadCodes.start();
    let blob = std::fs::read(&q_path).map_err(|e| {
        EmitError::Other(format!(
            "reading ready static blob {}: {e}",
            q_path.display()
        ))
    })?;
    timer.finish(blob.len());
    unpack_ready_codes(&blob, oc, ic, bits, proj_name).map(Some)
}

/// Load pre-computed calibrated per-channel output scales (`out_scales.bin`) from a `QWEN4_CODES`
/// directory (`Q4OS` v1 format).
pub fn load_qwen4_ready_out_scales(dir: &Path) -> Result<Option<LlamaCalibData>> {
    let path = dir.join("out_scales.bin");
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read(&path)
        .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
    if raw.len() < 12 || raw[0..4] != QWEN4_OUT_SCALES_MAGIC {
        return Err(EmitError::Other(format!(
            "invalid Q4OS magic in {}",
            path.display()
        )));
    }
    let ver = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if ver != 1 {
        return Err(EmitError::Other(format!(
            "unsupported Q4OS version {ver} in {}",
            path.display()
        )));
    }
    let count = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let mut pos = 12usize;
    let mut calib = LlamaCalibData::default();
    for _ in 0..count {
        if pos + 4 > raw.len() {
            return Err(EmitError::Other("truncated Q4OS key len".into()));
        }
        let klen =
            u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos += 4;
        if pos + klen + 4 > raw.len() {
            return Err(EmitError::Other("truncated Q4OS key body".into()));
        }
        let key = std::str::from_utf8(&raw[pos..pos + klen])
            .map_err(|e| EmitError::Other(format!("invalid UTF-8 key in Q4OS: {e}")))?
            .to_string();
        pos += klen;
        let n = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos += 4;
        let nbytes = n * 4;
        if pos + nbytes > raw.len() {
            return Err(EmitError::Other(format!(
                "truncated Q4OS scales for '{key}'"
            )));
        }
        let vals: Vec<f32> = raw[pos..pos + nbytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        pos += nbytes;
        if !vals.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(EmitError::Other(format!(
                "non-finite or non-positive Q4OS scale in '{key}'"
            )));
        }
        if calib.out_scales.contains_key(&key) {
            return Err(EmitError::Other(format!(
                "duplicate Q4OS scale key '{key}'"
            )));
        }
        calib.out_scales.insert(key, vals);
    }
    if pos != raw.len() {
        return Err(EmitError::Other(format!(
            "trailing bytes in {}: {pos} != {}",
            path.display(),
            raw.len()
        )));
    }
    eprintln!(
        "  [ready codes] loaded {} calibrated out_scale entries from {}",
        calib.out_scales.len(),
        path.display()
    );
    Ok(Some(calib))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadyLayerBitPlan {
    gate_up: Vec<u8>,
    down: Vec<u8>,
}

/// Load heterogeneous per-layer, per-expert bitwidth overrides (`bit_plan.json`) from a
/// `QWEN4_CODES` directory.
pub fn load_qwen4_ready_expert_bits(
    dir: &Path,
    n_layers: usize,
    n_experts: usize,
) -> Result<Option<Qwen4MoEExpertBitsMap>> {
    load_qwen4_ready_expert_bits_for_prefix(dir, n_layers, n_layers, n_experts)
}

/// Load bit widths for selected layers, allowing entries for the rest of the checkpoint.
pub fn load_qwen4_ready_expert_bits_for_prefix(
    dir: &Path,
    n_layers: usize,
    model_layers: usize,
    n_experts: usize,
) -> Result<Option<Qwen4MoEExpertBitsMap>> {
    let path = dir.join("bit_plan.json");
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read(&path)
        .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
    let parsed: BTreeMap<String, ReadyLayerBitPlan> = serde_json::from_slice(&raw)
        .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;
    for key in parsed.keys() {
        let idx = key.parse::<usize>().map_err(|_| {
            EmitError::Other(format!(
                "bit_plan.json contains invalid layer key '{key}' (expected 0..{model_layers})"
            ))
        })?;
        if idx >= model_layers {
            return Err(EmitError::Other(format!(
                "bit_plan.json layer {idx} is out of range (expected 0..{model_layers})"
            )));
        }
    }
    let mut map = Qwen4MoEExpertBitsMap::new();
    for l in 0..n_layers {
        let lp = parsed.get(&l.to_string()).ok_or_else(|| {
            EmitError::Other(format!(
                "bit_plan.json missing layer {l} (expected 0..{n_layers})"
            ))
        })?;
        if lp.gate_up.len() != n_experts || lp.down.len() != n_experts {
            return Err(EmitError::Other(format!(
                "bit_plan.json layer {l} len ({}, {}) != num_experts {n_experts}",
                lp.gate_up.len(),
                lp.down.len()
            )));
        }
        for &b in lp.gate_up.iter().chain(lp.down.iter()) {
            if !matches!(b, 2 | 4 | 6 | 8) {
                return Err(EmitError::Other(format!(
                    "bit_plan.json layer {l}: unsupported bitwidth {b}"
                )));
            }
        }
        map.insert(l, (lp.gate_up.clone(), lp.down.clone()));
    }
    Ok(Some(map))
}

// ============================================================================
// Compiler: Qwen4MoE -> .n40pack (Host INT8 mHC + Host INT2 PLE + 4-Bank MoE)
// ============================================================================

pub(crate) fn projection_input_scale(weight_bits: u8, act_bits: u8) -> f32 {
    if weight_bits == 6 {
        1.0 / NPU40_W6_A16_CODE_MAX as f32
    } else if act_bits == 16 {
        1.0 / 32_639.0
    } else {
        1.0 / 127.0
    }
}

fn expert_weight_bank(blob: &BinBlob) -> Result<usize> {
    blob.locs
        .first()
        .and_then(|loc| loc.npu_addr.checked_sub(NPU40_DRAM_BASE_ADDR))
        .map(|offset| (offset / BANK_STRIDE) as usize)
        .filter(|&bank| bank < MAX_DDR_BANKS)
        .ok_or_else(|| EmitError::Other("expert weight blob has an invalid DDR bank".into()))
}

pub(crate) enum ExpertPayload {
    Program(N40File),
    Replacement {
        weights: [Vec<u8>; MAX_DDR_BANKS],
        params: Vec<u8>,
        max_w_l2: f32,
    },
}

impl ExpertPayload {
    pub(crate) fn compile(spec: &Npu40GemmSpec<'_>, reuse: bool) -> Result<Self> {
        // The caller fixes shape, bitwidth, ISA knobs, version and blob locations for
        // the whole slab. Keep the full metadata check for inputs with non-finite scales.
        if reuse
            && spec
                .w_scales
                .iter()
                .chain(spec.out_scales.into_iter().flatten())
                .all(|s| s.is_finite())
            && spec.out_scale.is_finite()
        {
            let (weights, params) = n40c_target::gemm::pack_npu40_gemm_replacement(spec)?;
            let timer = Stage::ProgramCheck.start();
            let max_w_l2 = expert_guard(spec.w_q, spec.k, spec.bits, spec.knobs.in_act_bits);
            timer.finish(if spec.knobs.in_act_bits == 16 {
                spec.w_q.len()
            } else {
                0
            });
            Ok(Self::Replacement {
                weights,
                params,
                max_w_l2,
            })
        } else {
            Ok(Self::Program(compile_npu40_gemm(spec)?))
        }
    }
}

fn expert_guard(codes: &[i8], ic: usize, bits: u8, in_act_bits: u8) -> f32 {
    if in_act_bits != 16 {
        return 0.0;
    }
    // Use the values seen by the MAC, including the clamps in the W2 and W4 packers.
    let max_sq = codes
        .chunks_exact(ic)
        .map(|row| {
            row.iter()
                .map(|&code| {
                    let w = i64::from(match bits {
                        2 => code.clamp(-2, 1),
                        4 => code.clamp(-8, 7),
                        _ => code,
                    });
                    if bits == 6 {
                        let (hi, lo) = n40c_quant::split_w6_code(code);
                        let h4 = i64::from(hi) * i64::from(NPU40_W6_PLANE_FACTOR);
                        let c = h4 + i64::from(lo);
                        (c * c).max(h4 * h4) as u64
                    } else {
                        (w * w) as u64
                    }
                })
                .sum::<u64>()
        })
        .max()
        .unwrap_or(0);
    ((max_sq as f64).sqrt() as f32).max(1.0)
}

#[derive(Default)]
struct ExpertSlabs {
    template: Option<Vec<u8>>,
    weights: [Vec<u8>; MAX_DDR_BANKS],
    weight_strides: [usize; MAX_DDR_BANKS],
    params: Vec<u8>,
    param_stride: usize,
    out_scales: Vec<f32>,
    max_w_l2: Vec<f32>,
}

impl ExpertSlabs {
    fn append(&mut self, name: &str, n40: &N40File, scales: &[f32]) -> Result<()> {
        let slot = self.max_w_l2.len();
        let bundle = n40
            .bundles
            .first()
            .ok_or_else(|| EmitError::Other(format!("{name}: expert N40 has no bundle")))?;
        let mut weights = [None; MAX_DDR_BANKS];
        let mut params = None;
        for blob in &bundle.blobs {
            match blob.kind {
                BlobKind::Weights => {
                    let bank = expert_weight_bank(blob)?;
                    if weights[bank].replace(blob.data.as_slice()).is_some() {
                        return Err(EmitError::Other(format!(
                            "{name}: multiple weight blobs in bank {bank}"
                        )));
                    }
                }
                BlobKind::Params if params.is_none() => params = Some(blob.data.as_slice()),
                BlobKind::Params => {
                    return Err(EmitError::Other(format!(
                        "{name}: multiple parameter blobs"
                    )));
                }
                _ => {}
            }
        }
        let params =
            params.ok_or_else(|| EmitError::Other(format!("{name}: missing parameter blob")))?;
        let weight_strides = weights.map(|s| s.map_or(0, <[u8]>::len));
        if slot == 0 {
            let report = validate_container(n40);
            if !report.is_ok() {
                return Err(EmitError::Other(format!(
                    "MoE template '{name}' failed validation: {:?}",
                    report.errors().collect::<Vec<_>>()
                )));
            }
            self.template = Some(n40.to_bytes_with_checksums());
            self.weight_strides = weight_strides;
            self.param_stride = params.len();
        } else if self.weight_strides != weight_strides || self.param_stride != params.len() {
            return Err(EmitError::Other(format!(
                "{name}: expert slot {slot} differs from the template's slab strides"
            )));
        }

        let timer = Stage::ProgramCheck.start();
        let linear = CachedNpu40Linear::from_n40(n40)
            .map_err(|err| EmitError::Other(format!("{name}: expert slot {slot}: {err}")))?;
        timer.finish_with(|| params.len() + weight_strides.into_iter().sum::<usize>());
        // The runtime requires a positive A16 guard. A zero matrix needs no extra headroom.
        let max_w_l2 = if linear.in_act_bits == 16 {
            linear.max_w_l2.max(1.0)
        } else {
            linear.max_w_l2
        };
        self.append_data(
            name,
            weights.map(|w| w.unwrap_or_default()),
            params,
            scales,
            max_w_l2,
        )
    }

    fn append_data(
        &mut self,
        name: &str,
        weights: [&[u8]; MAX_DDR_BANKS],
        params: &[u8],
        scales: &[f32],
        max_w_l2: f32,
    ) -> Result<()> {
        if weights.map(<[u8]>::len) != self.weight_strides || params.len() != self.param_stride {
            let slot = self.max_w_l2.len();
            return Err(EmitError::Other(format!(
                "{name}: expert slot {slot} differs from the template's slab strides"
            )));
        }
        for (slab, weight) in self.weights.iter_mut().zip(weights) {
            slab.extend_from_slice(weight);
        }
        self.params.extend_from_slice(params);
        self.out_scales.extend_from_slice(scales);
        self.max_w_l2.push(max_w_l2);
        Ok(())
    }

    fn write_group(
        self,
        builder: &mut N40PackBuilder,
        stem: &str,
        n: usize,
        bits: u8,
        expert_ids: Vec<usize>,
    ) -> Result<(MoeGroupMeta, usize)> {
        let template_n40 = format!("{stem}_tmpl.n40");
        let template = self
            .template
            .ok_or_else(|| EmitError::Other(format!("{stem}: missing expert template")))?;
        builder
            .add_n40_subgraph(&template_n40, &template)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        let mut write_tensor =
            |name: String, dtype, elements: usize, data: &[u8]| -> Result<String> {
                builder
                    .add_host_tensor(&name, dtype, vec![elements as u64], data)
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                Ok(name)
            };
        let mut weg_entries = [const { None }; MAX_DDR_BANKS];
        let mut tensors = 3;
        for (bank, weights) in self.weights.iter().enumerate() {
            if !weights.is_empty() {
                weg_entries[bank] = Some(write_tensor(
                    format!("{stem}_weg_b{bank}"),
                    HostTensorDtype::RawBytes,
                    weights.len(),
                    weights,
                )?);
                tensors += 1;
            }
        }
        let prm_entry = write_tensor(
            format!("{stem}_prm"),
            HostTensorDtype::RawBytes,
            self.params.len(),
            &self.params,
        )?;
        let out_scales_entry = write_tensor(
            format!("{stem}_out_scales"),
            HostTensorDtype::Fp32,
            self.out_scales.len(),
            &f32_slice_to_le_bytes(&self.out_scales),
        )?;
        let max_w_l2_entry = write_tensor(
            format!("{stem}_max_w_l2"),
            HostTensorDtype::Fp32,
            self.max_w_l2.len(),
            &f32_slice_to_le_bytes(&self.max_w_l2),
        )?;

        Ok((
            MoeGroupMeta {
                bits,
                template_n40,
                expert_ids,
                weg_entries,
                weg_per_expert_bytes: self.weight_strides,
                prm_entry,
                prm_per_expert_bytes: self.param_stride,
                out_scales_entry,
                out_scales_per_expert: n,
                max_w_l2_entry,
            },
            tensors,
        ))
    }
}

#[derive(Default)]
pub(crate) struct CompileAcc {
    pub(crate) subgraphs_emitted: usize,
    pub(crate) host_tensors_emitted: usize,
    pub(crate) total_npu_weight_bytes: u64,
    pub(crate) components: Vec<ArchComponentRef>,
    pub(crate) quant_layers: Vec<LayerQuantMeta>,
    pub(crate) observed_bits: BTreeSet<u8>,
}

fn add_host_q8_matrix(
    builder: &mut N40PackBuilder,
    acc: &mut CompileAcc,
    name: &str,
    mat: &[f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (q8, scales) = quantize_rows_q8(mat, rows, cols);
    builder
        .add_host_tensor(
            name,
            HostTensorDtype::Q8,
            vec![rows as u64, cols as u64],
            &q8,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            format!("{name}_scales"),
            HostTensorDtype::Fp32,
            vec![rows as u64],
            &f32_slice_to_le_bytes(&scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 2;
    Ok(())
}

fn emit_hc_host_tensors(
    builder: &mut N40PackBuilder,
    acc: &mut CompileAcc,
    prefix: &str,
    hc_w: &HcWeights,
    hc_count: usize,
    h: usize,
    lowrank: usize,
) -> Result<()> {
    let hc_h = hc_count * h;
    builder
        .add_host_tensor(
            format!("{prefix}_norm"),
            HostTensorDtype::Fp32,
            vec![hc_h as u64],
            &f32_slice_to_le_bytes(&hc_w.norm_gamma),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 1;
    add_host_q8_matrix(
        builder,
        acc,
        &format!("{prefix}_w_down"),
        &hc_w.w_down,
        lowrank,
        hc_h,
    )?;
    add_host_q8_matrix(
        builder,
        acc,
        &format!("{prefix}_w_up"),
        &hc_w.w_up,
        hc_h,
        lowrank,
    )?;
    if let Some(ref inj) = hc_w.block_inject {
        builder
            .add_host_tensor(
                format!("{prefix}_block_inject"),
                HostTensorDtype::Fp32,
                vec![hc_count as u64, hc_h as u64],
                &f32_slice_to_le_bytes(inj),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
    }
    Ok(())
}

pub(crate) fn validate_gptq_calib_rows(xs: &[Vec<f32>], ic: usize, calib_key: &str) -> Result<()> {
    if xs.iter().any(|row| row.len() != ic) {
        return Err(EmitError::Other(format!(
            "MoE GPTQ for '{calib_key}': expected calibration rows with {ic} channels"
        )));
    }
    if xs.iter().flatten().any(|x| !x.is_finite()) {
        return Err(EmitError::Other(format!(
            "MoE GPTQ for '{calib_key}': expected finite calibration activations"
        )));
    }
    Ok(())
}

pub(crate) fn quantize_matrix_strict(
    w_f32: &[f32],
    oc: usize,
    ic: usize,
    bits: u8,
    calib_key: &str,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<QuantizedWeight> {
    let timer = Stage::Quantize.start();
    let weight = match opts.weight_method {
        WeightQuantMethod::MinMax => quantize_per_channel_minmax(w_f32, oc, ic, bits),
        WeightQuantMethod::MseClip => quantize_per_channel_mse(w_f32, oc, ic, bits),
        WeightQuantMethod::Gptq {
            damp_percent,
            actorder,
            block_size,
        } => {
            let xs = calib
                .and_then(|c| c.calib_inputs.get(calib_key))
                .filter(|xs| !xs.is_empty())
                .ok_or_else(|| {
                    EmitError::Other(format!(
                        "MoE GPTQ requires calibration activations for '{calib_key}'. Supply calibration tokens that exercise this projection"
                    ))
                })?;
            validate_gptq_calib_rows(xs, ic, calib_key)?;
            quantize_gptq_from_activations_with_options(
                w_f32,
                oc,
                ic,
                xs,
                bits,
                damp_percent,
                actorder,
                block_size,
                opts.w4_gptq_options(ic, xs.len()),
                None,
            )
        }
        WeightQuantMethod::SmoothQuant { .. } => {
            return Err(EmitError::Other(
                "Qwen4-MoE does not support --weights smoothquant or --smooth-alpha".into(),
            ));
        }
    };
    timer.finish(std::mem::size_of_val(w_f32));
    Ok(weight)
}

fn zero_pad_qdata_rows(qdata: &[i8], oc: usize, k_src: usize, k_dst: usize) -> Vec<i8> {
    if k_src == k_dst {
        return qdata.to_vec();
    }
    let mut padded = vec![0i8; oc * k_dst];
    for (dst_row, src_row) in padded
        .chunks_exact_mut(k_dst)
        .zip(qdata.chunks_exact(k_src))
    {
        dst_row[..k_src].copy_from_slice(src_row);
    }
    padded
}

/// Compile one MoE bank (`gate_up` or `down`) across `0..num_experts` into one or more homogeneous
/// bitwidth groups (`g0`, `g1`, ...) inside `MoeBankMeta` so heterogeneous W4+W2 expert widths
/// in the same layer work seamlessly with `npu40_ext::moe_dispatch::MoeExpertBank`.
/// Returns `(MoeBankMeta, unrouted_count_per_group)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_moe_expert_bank<F>(
    builder: &mut N40PackBuilder,
    acc: &mut CompileAcc,
    l: usize,
    bank_tag: &str,
    role: &str,
    k: usize,
    n: usize,
    expert_bits: &[u8],
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    ready_dir: Option<&Path>,
    core_mode: CoreMode,
    read_weight: F,
) -> Result<(MoeBankMeta, Vec<usize>)>
where
    F: Fn(usize) -> Result<Vec<f32>> + Sync,
{
    compile_moe_expert_bank_padded(
        builder,
        acc,
        l,
        bank_tag,
        role,
        k,
        k,
        n,
        expert_bits,
        opts,
        calib,
        ready_dir,
        core_mode,
        read_weight,
    )
}

/// Like [`compile_moe_expert_bank`], rotating and quantizing `k_logical` real input columns and
/// then zero-padding quantized rows to `k_padded` (`>= k_logical`, e.g. `704 -> 768` for W6
/// planes that require a multiple of 128).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_moe_expert_bank_padded<F>(
    builder: &mut N40PackBuilder,
    acc: &mut CompileAcc,
    l: usize,
    bank_tag: &str,
    role: &str,
    k_logical: usize,
    k_padded: usize,
    n: usize,
    expert_bits: &[u8],
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    ready_dir: Option<&Path>,
    core_mode: CoreMode,
    read_weight: F,
) -> Result<(MoeBankMeta, Vec<usize>)>
where
    F: Fn(usize) -> Result<Vec<f32>> + Sync,
{
    if k_padded < k_logical {
        return Err(EmitError::Other(format!(
            "layer {l} {role}: k_padded ({k_padded}) < k_logical ({k_logical})"
        )));
    }
    let expected_w_len = n.checked_mul(k_logical).ok_or_else(|| {
        EmitError::Other(format!(
            "layer {l} {role}: weight dimensions ({n}, {k_logical}) overflow"
        ))
    })?;
    let _ = n.checked_mul(k_padded).ok_or_else(|| {
        EmitError::Other(format!(
            "layer {l} {role}: padded weight dimensions ({n}, {k_padded}) overflow"
        ))
    })?;
    let (in_b, out_b) = opts.effective_act_bits_for(role);
    let knobs = opts
        .knobs
        .with_act_bits(in_b, out_b)
        .with_o16_headroom_log2(opts.o16_out_headroom.log2());
    if in_b == 16 || out_b == 16 {
        builder.require_a16_activations();
    }

    let ready_bank = match ready_dir {
        Some(dir) => Some(ReadyExpertBank::load_padded(
            dir, l, bank_tag, n, k_logical, k_padded,
        )?),
        None => None,
    };

    let mut distinct_bits: Vec<u8> = Vec::new();
    for &b in expert_bits {
        if !distinct_bits.contains(&b) {
            distinct_bits.push(b);
        }
    }

    let mut groups = Vec::with_capacity(distinct_bits.len());
    let mut unrouted_by_group = Vec::with_capacity(distinct_bits.len());

    for (g_idx, &bits) in distinct_bits.iter().enumerate() {
        acc.observed_bits.insert(bits);
        if bits == 6 && in_b != 16 {
            return Err(EmitError::Other(format!(
                "layer {l} {role} W6 requires 16-bit input activations"
            )));
        }
        if bits == 6 {
            builder.require_w6_planes();
        }
        let expert_ids: Vec<usize> = expert_bits
            .iter()
            .enumerate()
            .filter_map(|(eid, &b)| (b == bits).then_some(eid))
            .collect();

        let in_scale = projection_input_scale(bits, in_b);
        let group_stem = format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}");
        let tmpl_name = format!("{group_stem}_tmpl");

        let compile_slot = |eid: usize,
                            reuse: bool,
                            warn: &mut dyn FnMut(String)|
         -> Result<(ExpertPayload, Vec<f32>, bool)> {
            let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
            let (qw, w_rms, unrouted) = if let Some(ref rb) = ready_bank {
                let (mut q, rms) = rb.decode_expert(eid, bits, &ckey)?;
                if rb.ic < k_padded {
                    q.qdata = zero_pad_qdata_rows(&q.qdata, n, rb.ic, k_padded);
                }
                (q, rms, false)
            } else {
                let mut w_f32 = read_weight(eid)?;
                check_shape(&ckey, &[w_f32.len()], &[expected_w_len])?;
                if opts.hadamard_max_block > 1 {
                    let hblk = opts.hadamard_max_block;
                    w_f32
                        .chunks_mut(k_logical)
                        .for_each(|row| fwht_blocks_inplace(row, hblk));
                }
                let unrouted = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. })
                    && calib
                        .and_then(|c| c.calib_inputs.get(&ckey))
                        .is_some_and(Vec::is_empty);
                let mut qw = if unrouted {
                    warn(format!(
                        "warning: {ckey}: the router selected no calibration tokens. Using MSE weights for this projection"
                    ));
                    let timer = Stage::Quantize.start();
                    let weight = quantize_per_channel_mse(&w_f32, n, k_logical, bits);
                    timer.finish(std::mem::size_of_val(w_f32.as_slice()));
                    weight
                } else {
                    quantize_matrix_strict(&w_f32, n, k_logical, bits, &ckey, opts, calib)?
                };
                let w_rms = matrix_row_rms(&w_f32, n, k_logical);
                if k_padded > k_logical {
                    qw.qdata = zero_pad_qdata_rows(&qw.qdata, n, k_logical, k_padded);
                }
                (qw, w_rms, unrouted)
            };

            let raw_scales = calib
                .and_then(|c| c.out_scales.get(&ckey))
                .filter(|v| v.len() == n);
            if raw_scales.is_none() && calib.is_some() && !unrouted {
                warn(format!(
                    "warning: {ckey}: no calibrated output scales. Using an estimate from the weights"
                ));
            }
            let eff_scales: Vec<f32> = match raw_scales {
                Some(v) if out_b == 16 => v
                    .iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect(),
                Some(v) => v.clone(),
                None if out_b == 16 => vec![o16_fallback_step(w_rms, opts.o16_out_headroom); n],
                None => vec![(w_rms * 3.0 / 127.0).max(1e-6); n],
            };
            let spec = Npu40GemmSpec {
                name: &tmpl_name,
                m: 1,
                k: k_padded,
                n,
                bits,
                w_q: &qw.qdata,
                w_scales: &qw.scales,
                bias: None,
                in_scale,
                out_scale: eff_scales[0],
                out_scales: Some(&eff_scales),
                n40_version: opts.n40_version,
                core_mode,
                knobs,
            };
            let payload = ExpertPayload::compile(&spec, reuse)?;
            Ok((payload, eff_scales, unrouted))
        };

        let mut slabs = ExpertSlabs::default();
        let mut group_unrouted = 0;
        let mut append = |(payload, scales, unrouted): (ExpertPayload, Vec<f32>, bool)| {
            match payload {
                ExpertPayload::Program(n40) => slabs.append(&tmpl_name, &n40, &scales)?,
                ExpertPayload::Replacement {
                    weights,
                    params,
                    max_w_l2,
                } => {
                    slabs.append_data(
                        &tmpl_name,
                        weights.each_ref().map(Vec::as_slice),
                        &params,
                        &scales,
                        max_w_l2,
                    )?;
                }
            }
            group_unrouted += usize::from(unrouted);
            acc.total_npu_weight_bytes += ((n as u64) * (k_padded as u64) * u64::from(bits)) / 8;
            Ok::<_, EmitError>(())
        };
        if let Some(jobs) = opts.projection_jobs {
            let mut append_error = None;
            let mut template_warnings = None;
            for (chunk, ids) in expert_ids.chunks(jobs.get()).enumerate() {
                let slots: Vec<_> = ids
                    .par_iter()
                    .enumerate()
                    .map(|(slot, &eid)| {
                        let mut messages = Vec::new();
                        let result =
                            compile_slot(eid, chunk != 0 || slot != 0, &mut |m| messages.push(m));
                        (result, messages)
                    })
                    .collect();
                for (result, messages) in slots {
                    for message in messages {
                        eprintln!("{message}");
                    }
                    let result = result?;
                    // Compilation errors take precedence over slab checks in this group.
                    if append_error.is_none() {
                        append_error = if template_warnings.is_none() {
                            let (result, warnings) =
                                n40c_sim::vm::rule5::defer_warnings(|| append(result));
                            template_warnings = Some(warnings);
                            result.err()
                        } else {
                            append(result).err()
                        };
                    }
                }
            }
            if let Some(warnings) = template_warnings {
                warnings.print();
            }
            if let Some(err) = append_error {
                return Err(err);
            }
        } else {
            let slots = expert_ids
                .par_iter()
                .map(|&eid| compile_slot(eid, false, &mut |msg| eprintln!("{msg}")))
                .collect::<Result<Vec<_>>>()?;
            for slot in slots {
                append(slot)?;
            }
        }

        let (group, tensors) = slabs.write_group(builder, &group_stem, n, bits, expert_ids)?;
        acc.subgraphs_emitted += 1;
        acc.host_tensors_emitted += tensors;
        groups.push(group);
        unrouted_by_group.push(group_unrouted);
    }

    Ok((
        MoeBankMeta {
            k: k_padded,
            n,
            groups,
        },
        unrouted_by_group,
    ))
}

struct StaticProjSpec {
    layer: Option<usize>,
    role: &'static str,
    proj_name: String,
    calib_key: String,
    oc: usize,
    ic: usize,
}

fn static_projection_specs(
    cfg: &Qwen4MoEConfig,
    n_layers: usize,
    fuse_qkv_mlp: bool,
) -> Vec<StaticProjSpec> {
    let h = cfg.hidden_size;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let q_dim = cfg.q_dim();
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();
    let si = cfg.shared_expert_intermediate_size;
    let mut specs = Vec::new();
    for l in 0..n_layers {
        if cfg.is_linear_attn_layer(l) {
            if fuse_qkv_mlp {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "gdn_in_proj",
                    proj_name: format!("layer_{l:02}_gdn_in_proj"),
                    calib_key: format!("layer_{l:02}_gdn_qkv_proj"),
                    oc: gdn_conv + gdn_val,
                    ic: h,
                });
            } else {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "gdn_qkv_proj",
                    proj_name: format!("layer_{l:02}_gdn_qkv_proj"),
                    calib_key: format!("layer_{l:02}_gdn_qkv_proj"),
                    oc: gdn_conv,
                    ic: h,
                });
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "gdn_z_proj",
                    proj_name: format!("layer_{l:02}_gdn_z_proj"),
                    calib_key: format!("layer_{l:02}_gdn_qkv_proj"),
                    oc: gdn_val,
                    ic: h,
                });
            }
            specs.push(StaticProjSpec {
                layer: Some(l),
                role: "gdn_out_proj",
                proj_name: format!("layer_{l:02}_gdn_out_proj"),
                calib_key: format!("layer_{l:02}_gdn_out_proj"),
                oc: h,
                ic: gdn_val,
            });
        } else {
            if fuse_qkv_mlp {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "qkv_proj",
                    proj_name: format!("layer_{l:02}_qkv_proj"),
                    calib_key: format!("layer_{l:02}_q_proj"),
                    oc: q_out + 2 * kv_dim,
                    ic: h,
                });
            } else {
                for (role, oc) in [("q_proj", q_out), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                    specs.push(StaticProjSpec {
                        layer: Some(l),
                        role,
                        proj_name: format!("layer_{l:02}_{role}"),
                        calib_key: format!("layer_{l:02}_q_proj"),
                        oc,
                        ic: h,
                    });
                }
            }
            specs.push(StaticProjSpec {
                layer: Some(l),
                role: "o_proj",
                proj_name: format!("layer_{l:02}_o_proj"),
                calib_key: format!("layer_{l:02}_o_proj"),
                oc: h,
                ic: q_dim,
            });
        }
        if si > 0 {
            if fuse_qkv_mlp {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "shared_gate_up_proj",
                    proj_name: format!("layer_{l:02}_shared_gate_up_proj"),
                    calib_key: format!("layer_{l:02}_shared_gate_proj"),
                    oc: 2 * si,
                    ic: h,
                });
            } else {
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "shared_gate_proj",
                    proj_name: format!("layer_{l:02}_shared_gate_proj"),
                    calib_key: format!("layer_{l:02}_shared_gate_proj"),
                    oc: si,
                    ic: h,
                });
                specs.push(StaticProjSpec {
                    layer: Some(l),
                    role: "shared_up_proj",
                    proj_name: format!("layer_{l:02}_shared_up_proj"),
                    calib_key: format!("layer_{l:02}_shared_gate_proj"),
                    oc: si,
                    ic: h,
                });
            }
            specs.push(StaticProjSpec {
                layer: Some(l),
                role: "shared_down_proj",
                proj_name: format!("layer_{l:02}_shared_down_proj"),
                calib_key: format!("layer_{l:02}_shared_down_proj"),
                oc: h,
                ic: si,
            });
        }
    }
    specs.push(StaticProjSpec {
        layer: None,
        role: "lm_head",
        proj_name: "lm_head".to_string(),
        calib_key: "lm_head".to_string(),
        oc: cfg.vocab_size,
        ic: h,
    });
    specs
}

fn validate_qwen4_ready_and_gptq_inputs<S: Qwen4MoEWeightSource>(
    plan: &Qwen4MoECompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ready_codes: &ReadyCodes<'_>,
) -> Result<()> {
    let cfg = plan.src.config();
    let opts = plan.opts;
    let is_gptq = matches!(opts.weight_method, WeightQuantMethod::Gptq { .. });
    if ready_codes.dir().is_none() && is_gptq && calib.is_none() {
        return Err(EmitError::Other(
            "Qwen4-MoE --weights gptq requires calibration tokens".into(),
        ));
    }

    for spec in static_projection_specs(cfg, plan.n_layers, opts.fuse_qkv_mlp) {
        let bits = opts.effective_bits_for(spec.layer, spec.role);
        let has_ready = match ready_codes.static_dir(&spec.proj_name) {
            Some(rd) => validate_ready_static_header(rd, &spec.proj_name, spec.oc, spec.ic, bits)?,
            None => false,
        };
        if !has_ready {
            ready_codes.require_fallback_out_scale(opts, spec.role, &spec.proj_name, || {
                calib.is_some_and(|c| {
                    has_static_out_scale(c, &spec.proj_name, spec.oc)
                        || spec.layer.is_some_and(|l| match spec.role {
                            "gdn_in_proj" => has_split_out_scales(
                                c,
                                l,
                                &[
                                    ("gdn_qkv_proj", cfg.gdn_conv_dim()),
                                    ("gdn_z_proj", cfg.gdn_val_dim()),
                                ],
                            ),
                            "qkv_proj" => has_split_out_scales(
                                c,
                                l,
                                &[
                                    ("q_proj", cfg.q_proj_out_dim()),
                                    ("k_proj", cfg.kv_dim()),
                                    ("v_proj", cfg.kv_dim()),
                                ],
                            ),
                            "shared_gate_up_proj" => has_split_out_scales(
                                c,
                                l,
                                &[
                                    ("shared_gate_proj", spec.oc / 2),
                                    ("shared_up_proj", spec.oc / 2),
                                ],
                            ),
                            _ => false,
                        })
                })
            })?;
        }
        if !has_ready && is_gptq {
            let xs = calib
                .and_then(|c| c.calib_inputs.get(&spec.calib_key))
                .filter(|xs| !xs.is_empty())
                .ok_or_else(|| match ready_codes.dir() {
                    Some(rd) => EmitError::Other(format!(
                        "Qwen4-MoE GPTQ requires calibration activations for '{}' (ready static '{}' is missing from '{}')",
                        spec.calib_key,
                        spec.proj_name,
                        rd.display()
                    )),
                    None => EmitError::Other(format!(
                        "Qwen4-MoE GPTQ requires calibration activations for '{}'. Supply calibration tokens that exercise this projection",
                        spec.calib_key
                    )),
                })?;
            validate_gptq_calib_rows(xs, spec.ic, &spec.calib_key)?;
        }
    }

    let h = cfg.hidden_size;
    let mi = cfg.moe_intermediate_size;
    for l in 0..plan.n_layers {
        let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (gu_bits, dn_bits) = match plan.expert_bits_map.and_then(|m| m.get(&l)) {
            Some((gb, db)) => (gb.clone(), db.clone()),
            None => (
                vec![default_gu_bits; cfg.num_experts],
                vec![default_dn_bits; cfg.num_experts],
            ),
        };
        for (bank_tag, oc, ic, bits) in
            [("gate_up", 2 * mi, h, &gu_bits), ("down", h, mi, &dn_bits)]
        {
            if let Some(rd) = ready_codes.bank_dir(l, bank_tag) {
                ReadyExpertBank::validate_header(rd, l, bank_tag, oc, ic, bits)?;
                continue;
            }
            ready_codes.require_fallback_bank_out_scales(
                opts,
                calib,
                l,
                bank_tag,
                oc,
                cfg.num_experts,
            )?;
            if is_gptq {
                for eid in 0..cfg.num_experts {
                    let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
                    let xs = calib
                        .and_then(|c| c.calib_inputs.get(&ckey))
                        .ok_or_else(|| {
                            EmitError::Other(format!(
                                "Qwen4-MoE GPTQ requires calibration activations for '{ckey}'. Supply calibration tokens that exercise this projection"
                            ))
                        })?;
                    if !xs.is_empty() {
                        validate_gptq_calib_rows(xs, ic, &ckey)?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Compile a `Qwen4MoE` or `Qwen35MoE` model into a verified `.n40pack` (`N40P` v2) bundle.
pub fn compile_qwen4_moe_to_n40pack_calibrated<S: Qwen4MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    ple_out_path: Option<&Path>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_qwen4_moe_plan(src, opts, None)?.compile(calib, ple_out_path)
}

/// Compile a `Qwen4MoE` or `Qwen35MoE` model with optional per-layer, per-expert bitwidth
/// overrides (`expert_bits_map`, e.g., W4 hot experts + W2 cold experts in the same layer) and
/// optional external INT2-b32 PLE sidecar path (`ple_out_path`).
pub fn compile_qwen4_moe_to_n40pack_with_expert_bits<S: Qwen4MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Qwen4MoEExpertBitsMap>,
    ple_out_path: Option<&Path>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    validate_qwen4_moe_plan(src, opts, expert_bits_map)?.compile(calib, ple_out_path)
}

fn compile_qwen4_moe_pack_with_ready_dir<S: Qwen4MoEWeightSource>(
    plan: Qwen4MoECompilePlan<'_, S>,
    calib: Option<&LlamaCalibData>,
    ple_out_path: Option<&Path>,
    ready_dir: Option<&Path>,
    strict_codes: bool,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let ready_codes = plan.check_ready_codes(ready_dir, strict_codes)?;
    if ple_out_path.is_some() && !plan.src.config().has_ple() {
        return Err(EmitError::Other(
            "--ple-out is only supported for models with a PLE n-gram table".into(),
        ));
    }
    if let Some(rd) = ready_dir {
        eprintln!(
            "  [qwen4-codes] loading pre-solved codes from {}",
            rd.display()
        );
    }
    validate_qwen4_ready_and_gptq_inputs(&plan, calib, &ready_codes)?;

    let Qwen4MoECompilePlan {
        src,
        opts,
        expert_bits_map,
        n_layers,
        core_mode,
        static_shards,
    } = plan;
    let cfg = src.config();
    let h = cfg.hidden_size;
    let hc_dims = cfg.hc_dims()?;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let hv = cfg.linear_num_value_heads;
    let dv = cfg.linear_value_head_dim;
    let ck = cfg.linear_conv_kernel_dim;
    let q_dim = cfg.q_dim();
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;

    let pack_uses_a16 = cfg.emits_any_a16(opts);
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;

    let mut builder = N40PackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);
    let mut acc = CompileAcc {
        subgraphs_emitted: 0,
        host_tensors_emitted: 0,
        total_npu_weight_bytes: 0,
        components: Vec::new(),
        quant_layers: Vec::new(),
        observed_bits: BTreeSet::new(),
    };

    // 1. Q8 host embed_tokens.
    let embed_f32 =
        src.read_tensor_shaped(&cfg.tkey("embed_tokens.weight"), &[cfg.vocab_size, h])?;
    add_host_q8_matrix(
        &mut builder,
        &mut acc,
        "embed_tokens",
        &embed_f32,
        cfg.vocab_size,
        h,
    )?;
    drop(embed_f32);

    if opts.hadamard_max_block > 1 {
        builder.require_hadamard_rotation();
        builder
            .add_host_tensor(
                "hadamard_max_block",
                HostTensorDtype::Fp32,
                vec![1],
                &(opts.hadamard_max_block as f32).to_le_bytes(),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
    }

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
        WeightQuantMethod::SmoothQuant { .. } => {
            return Err(EmitError::Other(
                "Qwen4-MoE does not support --weights smoothquant or --smooth-alpha".into(),
            ));
        }
    };

    #[allow(clippy::too_many_arguments)]
    let compile_static_proj = |builder: &mut N40PackBuilder,
                               acc: &mut CompileAcc,
                               proj_name: &str,
                               role: &'static str,
                               (scales_key, shared_inputs_key): (&str, Option<&str>),
                               mut w_f32: Vec<f32>,
                               oc: usize,
                               ic: usize,
                               bits: u8,
                               explicit_out_scales: Option<&[f32]>,
                               layer: Option<usize>|
     -> Result<()> {
        acc.observed_bits.insert(bits);
        let ready_static = ready_codes.load_static(proj_name, oc, ic, bits)?;
        let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
        if in_act_bits == 16 || out_act_bits == 16 {
            builder.require_a16_activations();
        }
        if bits == 6 {
            builder.require_w6_planes();
        }
        let out_scale_key = if ready_static.is_none()
            && ready_codes.dir().is_some()
            && calib.is_some_and(|c| has_static_out_scale(c, proj_name, oc))
        {
            proj_name
        } else {
            scales_key
        };
        let per_ch_out = explicit_out_scales.or_else(|| {
            calib
                .and_then(|c| c.out_scales.get(out_scale_key))
                .filter(|v| v.len() == oc)
                .map(Vec::as_slice)
        });
        let fallback_override = calib
            .and_then(|c| c.out_scales.get(out_scale_key))
            .and_then(|v| v.first().copied());
        let (qw, w_row_rms) = if let Some((rqw, rms)) = ready_static {
            drop(w_f32);
            (rqw, rms)
        } else {
            if opts.hadamard_max_block > 1 {
                let hblk = opts.hadamard_max_block;
                w_f32.par_chunks_mut(ic).for_each(|row| {
                    fwht_blocks_inplace(row, hblk);
                });
            }
            let rms = matrix_row_rms(&w_f32, oc, ic);
            let q = quantize_matrix_strict(
                &w_f32,
                oc,
                ic,
                bits,
                shared_inputs_key.unwrap_or(scales_key),
                opts,
                calib,
            )?;
            drop(w_f32);
            (q, rms)
        };
        let in_scale = projection_input_scale(bits, in_act_bits);
        let scaled_per_ch: Option<Vec<f32>> = if out_act_bits == 16 {
            per_ch_out.map(|v| {
                v.iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect()
            })
        } else {
            None
        };
        let eff_per_ch = scaled_per_ch.as_deref().or(per_ch_out);
        let fallback_out_scale = if out_act_bits == 16 {
            fallback_override
                .map(|s| o16_out_step(s, opts.o16_out_headroom))
                .or_else(|| eff_per_ch.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| o16_fallback_step(w_row_rms, opts.o16_out_headroom))
        } else {
            fallback_override
                .or_else(|| per_ch_out.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| (w_row_rms * 3.0 / 127.0).max(1e-6))
        };

        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = static_shards.get(&(layer, role)).ok_or_else(|| {
            EmitError::Other(format!(
                "{proj_name}: missing projection from Qwen4-MoE compile plan"
            ))
        })?;
        let shard_ranges = partition_oc_shards(oc, *n_shards);
        let is_sharded = shard_ranges.len() > 1;
        for (si_idx, &(oc_start, oc_len)) in shard_ranges.iter().enumerate() {
            let shard_name = if is_sharded {
                format!("{proj_name}_s{si_idx}")
            } else {
                proj_name.to_string()
            };
            let w_q_slice = &qw.qdata[oc_start * ic..(oc_start + oc_len) * ic];
            let w_s_slice = &qw.scales[oc_start..oc_start + oc_len];
            let out_s_slice = eff_per_ch.map(|v| &v[oc_start..oc_start + oc_len]);
            let scalar_out = out_s_slice
                .and_then(|v| v.first().copied())
                .unwrap_or(fallback_out_scale);
            let spec = Npu40GemmSpec {
                name: &shard_name,
                m: 1,
                k: ic,
                n: oc_len,
                bits,
                w_q: w_q_slice,
                w_scales: w_s_slice,
                bias: None,
                in_scale,
                out_scale: scalar_out,
                out_scales: out_s_slice,
                n40_version: opts.n40_version,
                core_mode,
                knobs: proj_knobs,
            };
            let n40 = compile_npu40_gemm(&spec)?;
            let rep = validate_container(&n40);
            if !rep.is_ok() {
                return Err(EmitError::Other(format!(
                    "subgraph '{shard_name}' failed validation: {:?}",
                    rep.errors().collect::<Vec<_>>()
                )));
            }
            let entry_name = format!("{shard_name}.n40");
            acc.total_npu_weight_bytes += ((oc_len * ic) as u64 * u64::from(bits)) / 8;
            let bytes = if opts.projection_jobs.is_some() {
                n40.to_bytes_with_checksums()
            } else {
                n40.to_bytes()
            };
            builder
                .add_n40_subgraph(&entry_name, &bytes)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.subgraphs_emitted += 1;
            acc.components.push(ArchComponentRef {
                name: entry_name,
                role: role.to_string(),
                input_shape: vec![1, ic as i64],
                output_shape: vec![1, oc_len as i64],
            });
        }
        acc.quant_layers.push(LayerQuantMeta {
            name: proj_name.to_string(),
            weight_bits: bits,
            act_bits: in_act_bits,
            group_size: 0,
            method: method_tag,
            scales: vec![in_scale, fallback_out_scale],
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (bits == 6).then_some(W6PlanesMeta {
                k: ic as u32,
                factor: NPU40_W6_PLANE_FACTOR as u32,
                a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
            }),
        });
        Ok(())
    };

    let compile_static_group =
        |builder: &mut N40PackBuilder,
         acc: &mut CompileAcc,
         layer: usize,
         shared_inputs: &str,
         projections: &[(&'static str, String, usize)]| {
            let shared_inputs_key = format!("layer_{layer:02}_{shared_inputs}");
            crate::llm::compile_projection_group(
                opts,
                builder,
                acc,
                projections,
                |(role, tensor, oc)| (*role, *oc, src.read_tensor_shaped(tensor, &[*oc, h])),
                |(role, oc, weights), builder, acc| {
                    let name = format!("layer_{layer:02}_{role}");
                    compile_static_proj(
                        builder,
                        acc,
                        &name,
                        role,
                        (&name, Some(&shared_inputs_key)),
                        weights?,
                        oc,
                        h,
                        opts.effective_bits_for(Some(layer), role),
                        None,
                        Some(layer),
                    )
                },
            )
        };

    // 2. Compile layers 0..n_layers.
    for l in 0..n_layers {
        // Optional Host PLE.
        if cfg.is_ple_layer(l) {
            let (hc, _) = hc_dims.ok_or_else(|| {
                EmitError::Other(format!("layer {l} PLE requested without hyper-connections"))
            })?;
            let hc_h = hc * h;
            let (ple_embed_dim, ple_conv_k, ple_conv_d, ngram_size, heads_per_ngram) =
                cfg.ple_dims()?;
            let ple = read_ple_layer_weights(src, l)?;
            let ple_prefix = format!("layer_{l:02}_ple");
            let (total_rows, embedded_bytes) = src.pack_ple_table_int2(l, ple_out_path)?;
            let ple_meta = Qwen4PleMeta {
                version: 1,
                ngram_size,
                heads_per_ngram,
                ple_embed_dim,
                row_dim: cfg.ple_row_dim(),
                conv_kernel_size: ple_conv_k,
                conv_dilation: ple_conv_d,
                total_rows,
                embedded_table: embedded_bytes.is_some(),
                layer_multipliers: ple.layer_multipliers,
                ngram_heads_vocab_sizes: ple.ngram_heads_vocab_sizes,
                ngram_heads_offsets: ple.ngram_heads_offsets,
            };
            let meta_bytes = serde_json::to_vec_pretty(&ple_meta)
                .map_err(|e| EmitError::Other(format!("serializing PLE meta: {e}")))?;
            builder
                .add_config(format!("{ple_prefix}_meta.json"), &meta_bytes)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            if let Some(ref tbl_bytes) = embedded_bytes {
                builder
                    .add_host_tensor(
                        format!("{ple_prefix}_ngram_int2"),
                        HostTensorDtype::RawBytes,
                        vec![tbl_bytes.len() as u64],
                        tbl_bytes,
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
            add_host_q8_matrix(
                &mut builder,
                &mut acc,
                &format!("{ple_prefix}_key_proj"),
                &ple.key_proj,
                hc_h,
                ple_embed_dim,
            )?;
            add_host_q8_matrix(
                &mut builder,
                &mut acc,
                &format!("{ple_prefix}_value_proj"),
                &ple.value_proj,
                h,
                ple_embed_dim,
            )?;
            for (tag, vec_data) in [
                ("norm_key", &ple.gamma_key),
                ("norm_query", &ple.gamma_query),
                ("norm_conv", &ple.gamma_conv),
            ] {
                builder
                    .add_host_tensor(
                        format!("{ple_prefix}_{tag}"),
                        HostTensorDtype::Fp32,
                        vec![hc_h as u64],
                        &f32_slice_to_le_bytes(vec_data),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
            builder
                .add_host_tensor(
                    format!("{ple_prefix}_conv1d"),
                    HostTensorDtype::Fp32,
                    vec![hc_h as u64, ple_conv_k as u64],
                    &f32_slice_to_le_bytes(&ple.conv1d_w),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 1;
        }

        // Attention/GDN hyper-connection (Qwen4) or zero-centered input_layernorm (Qwen3.5/3.6).
        if let Some((hc, lr)) = hc_dims {
            let attn_hc = read_hc_weights(
                src,
                &cfg.tkey(&format!("layers.{l}.attn_hyper_connection")),
                true,
            )?;
            emit_hc_host_tensors(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_attn_hc"),
                &attn_hc,
                hc,
                h,
                lr,
            )?;
        } else {
            let in_ln = read_zero_centered_norm(
                src,
                &cfg.tkey(&format!("layers.{l}.input_layernorm.weight")),
                h,
            )?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_input_layernorm"),
                    HostTensorDtype::Fp32,
                    vec![h as u64],
                    &f32_slice_to_le_bytes(&in_ln),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 1;
        }

        // Mixer: GDN (`linear_attention`) or Full Attention (`full_attention`).
        if cfg.is_linear_attn_layer(l) {
            let la = cfg.tkey(&format!("layers.{l}.linear_attn"));
            if opts.fuse_qkv_mlp {
                let w_qkv =
                    src.read_tensor_shaped(&format!("{la}.in_proj_qkv.weight"), &[gdn_conv, h])?;
                let w_z =
                    src.read_tensor_shaped(&format!("{la}.in_proj_z.weight"), &[gdn_val, h])?;
                let mut w_in = Vec::with_capacity((gdn_conv + gdn_val) * h);
                w_in.extend_from_slice(&w_qkv);
                w_in.extend_from_slice(&w_z);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let qo = c.out_scales.get(&format!("layer_{l:02}_gdn_qkv_proj"))?;
                    let zo = c.out_scales.get(&format!("layer_{l:02}_gdn_z_proj"))?;
                    if qo.len() == gdn_conv && zo.len() == gdn_val {
                        let mut all = Vec::with_capacity(gdn_conv + gdn_val);
                        all.extend_from_slice(qo);
                        all.extend_from_slice(zo);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gdn_in_proj"),
                    "gdn_in_proj",
                    (&format!("layer_{l:02}_gdn_qkv_proj"), None),
                    w_in,
                    gdn_conv + gdn_val,
                    h,
                    opts.effective_bits_for(Some(l), "gdn_in_proj"),
                    fused_out.as_deref(),
                    Some(l),
                )?;
            } else {
                compile_static_group(
                    &mut builder,
                    &mut acc,
                    l,
                    "gdn_qkv_proj",
                    &[
                        ("gdn_qkv_proj", format!("{la}.in_proj_qkv.weight"), gdn_conv),
                        ("gdn_z_proj", format!("{la}.in_proj_z.weight"), gdn_val),
                    ],
                )?;
            }

            let w_a = src.read_tensor_shaped(&format!("{la}.in_proj_a.weight"), &[hv, h])?;
            let w_b = src.read_tensor_shaped(&format!("{la}.in_proj_b.weight"), &[hv, h])?;
            let conv_name = format!("{la}.conv1d.weight");
            let (conv_shape, conv_w) = src.read_tensor_f32(&conv_name)?;
            check_conv1d_shape(&conv_name, &conv_shape, gdn_conv, ck)?;
            check_shape(&conv_name, &[conv_w.len()], &[gdn_conv * ck])?;
            let a_log = src.read_tensor_shaped(&format!("{la}.A_log"), &[hv])?;
            let dt_bias = src.read_tensor_shaped(&format!("{la}.dt_bias"), &[hv])?;
            let gdn_norm = src.read_tensor_shaped(&format!("{la}.norm.weight"), &[dv])?;

            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_in_proj_a"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64, h as u64],
                    &f32_slice_to_le_bytes(&w_a),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_in_proj_b"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64, h as u64],
                    &f32_slice_to_le_bytes(&w_b),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_conv1d"),
                    HostTensorDtype::Fp32,
                    vec![gdn_conv as u64, ck as u64],
                    &f32_slice_to_le_bytes(&conv_w),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_a_log"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64],
                    &f32_slice_to_le_bytes(&a_log),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_dt_bias"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64],
                    &f32_slice_to_le_bytes(&dt_bias),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_norm"),
                    HostTensorDtype::Fp32,
                    vec![dv as u64],
                    &f32_slice_to_le_bytes(&gdn_norm),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 6;

            let w_out = src.read_tensor_shaped(&format!("{la}.out_proj.weight"), &[h, gdn_val])?;
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_gdn_out_proj"),
                "gdn_out_proj",
                (&format!("layer_{l:02}_gdn_out_proj"), None),
                w_out,
                h,
                gdn_val,
                opts.effective_bits_for(Some(l), "gdn_out_proj"),
                None,
                Some(l),
            )?;
        } else {
            let sa = cfg.tkey(&format!("layers.{l}.self_attn"));
            if opts.fuse_qkv_mlp {
                let qw = src.read_tensor_shaped(&format!("{sa}.q_proj.weight"), &[q_out, h])?;
                let kw = src.read_tensor_shaped(&format!("{sa}.k_proj.weight"), &[kv_dim, h])?;
                let vw = src.read_tensor_shaped(&format!("{sa}.v_proj.weight"), &[kv_dim, h])?;
                let mut w_qkv = Vec::with_capacity((q_out + 2 * kv_dim) * h);
                w_qkv.extend_from_slice(&qw);
                w_qkv.extend_from_slice(&kw);
                w_qkv.extend_from_slice(&vw);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                    let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                    let vo = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
                    if qo.len() == q_out && ko.len() == kv_dim && vo.len() == kv_dim {
                        let mut all = Vec::with_capacity(q_out + 2 * kv_dim);
                        all.extend_from_slice(qo);
                        all.extend_from_slice(ko);
                        all.extend_from_slice(vo);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_qkv_proj"),
                    "qkv_proj",
                    (&format!("layer_{l:02}_q_proj"), None),
                    w_qkv,
                    q_out + 2 * kv_dim,
                    h,
                    opts.effective_bits_for(Some(l), "qkv_proj"),
                    fused_out.as_deref(),
                    Some(l),
                )?;
            } else {
                compile_static_group(
                    &mut builder,
                    &mut acc,
                    l,
                    "q_proj",
                    &[
                        ("q_proj", format!("{sa}.q_proj.weight"), q_out),
                        ("k_proj", format!("{sa}.k_proj.weight"), kv_dim),
                        ("v_proj", format!("{sa}.v_proj.weight"), kv_dim),
                    ],
                )?;
            }
            // Zero-centered q_norm & k_norm -> pre-bake 1.0 + w.
            for (src_k, dst_k) in [
                (
                    format!("{sa}.q_norm.weight"),
                    format!("layer_{l:02}_q_norm"),
                ),
                (
                    format!("{sa}.k_norm.weight"),
                    format!("layer_{l:02}_k_norm"),
                ),
            ] {
                if let Some(norm_w) = src.read_optional_tensor_shaped(&src_k, &[cfg.head_dim])? {
                    let gamma: Vec<f32> = norm_w.into_iter().map(|w| 1.0 + w).collect();
                    builder
                        .add_host_tensor(
                            dst_k,
                            HostTensorDtype::Fp32,
                            vec![cfg.head_dim as u64],
                            &f32_slice_to_le_bytes(&gamma),
                        )
                        .map_err(|e| EmitError::Other(e.to_string()))?;
                    acc.host_tensors_emitted += 1;
                }
            }

            let ow = src.read_tensor_shaped(&format!("{sa}.o_proj.weight"), &[h, q_dim])?;
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_o_proj"),
                "o_proj",
                (&format!("layer_{l:02}_o_proj"), None),
                ow,
                h,
                q_dim,
                opts.effective_bits_for(Some(l), "o_proj"),
                None,
                Some(l),
            )?;
        }

        // MLP hyper-connection (Qwen4) or zero-centered post_attention_layernorm (Qwen3.5/3.6).
        if let Some((hc, lr)) = hc_dims {
            let mlp_hc = read_hc_weights(
                src,
                &cfg.tkey(&format!("layers.{l}.mlp_hyper_connection")),
                true,
            )?;
            emit_hc_host_tensors(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_mlp_hc"),
                &mlp_hc,
                hc,
                h,
                lr,
            )?;
        } else {
            let post_ln = read_zero_centered_norm(
                src,
                &cfg.tkey(&format!("layers.{l}.post_attention_layernorm.weight")),
                h,
            )?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_post_attention_layernorm"),
                    HostTensorDtype::Fp32,
                    vec![h as u64],
                    &f32_slice_to_le_bytes(&post_ln),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 1;
        }

        // MoE + gated shared expert.
        let router_w = src.read_tensor_shaped(
            &cfg.tkey(&format!("layers.{l}.mlp.gate.weight")),
            &[cfg.num_experts, h],
        )?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_moe_router_w"),
                HostTensorDtype::Fp32,
                vec![cfg.num_experts as u64, h as u64],
                &f32_slice_to_le_bytes(&router_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;

        if si > 0 {
            let (sgw, suw, sdw, sg_gate) = src.read_shared_expert_weights(l)?;
            if let Some(ref sg) = sg_gate {
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_shared_expert_gate"),
                        HostTensorDtype::Fp32,
                        vec![h as u64],
                        &f32_slice_to_le_bytes(sg),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
            if opts.fuse_qkv_mlp {
                let mut sgu = Vec::with_capacity(2 * si * h);
                sgu.extend_from_slice(&sgw);
                sgu.extend_from_slice(&suw);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let go = c
                        .out_scales
                        .get(&format!("layer_{l:02}_shared_gate_proj"))?;
                    let uo = c.out_scales.get(&format!("layer_{l:02}_shared_up_proj"))?;
                    if go.len() == si && uo.len() == si {
                        let mut all = Vec::with_capacity(2 * si);
                        all.extend_from_slice(go);
                        all.extend_from_slice(uo);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_shared_gate_up_proj"),
                    "shared_gate_up_proj",
                    (&format!("layer_{l:02}_shared_gate_proj"), None),
                    sgu,
                    2 * si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_gate_up_proj"),
                    fused_out.as_deref(),
                    Some(l),
                )?;
            } else {
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_shared_gate_proj"),
                    "shared_gate_proj",
                    (&format!("layer_{l:02}_shared_gate_proj"), None),
                    sgw,
                    si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_gate_proj"),
                    None,
                    Some(l),
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_shared_up_proj"),
                    "shared_up_proj",
                    (
                        &format!("layer_{l:02}_shared_up_proj"),
                        Some(&format!("layer_{l:02}_shared_gate_proj")),
                    ),
                    suw,
                    si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_up_proj"),
                    None,
                    Some(l),
                )?;
            }
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_shared_down_proj"),
                "shared_down_proj",
                (&format!("layer_{l:02}_shared_down_proj"), None),
                sdw,
                h,
                si,
                opts.effective_bits_for(Some(l), "shared_down_proj"),
                None,
                Some(l),
            )?;
        }

        let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (gu_bits_vec, dn_bits_vec) = match expert_bits_map.and_then(|m| m.get(&l)) {
            Some((gb, db)) => (gb.clone(), db.clone()),
            None => (
                vec![default_gu_bits; cfg.num_experts],
                vec![default_dn_bits; cfg.num_experts],
            ),
        };

        let (up_bank, up_unrouted) = compile_moe_expert_bank(
            &mut builder,
            &mut acc,
            l,
            "gate_up",
            "moe_gate_up_proj",
            h,
            2 * mi,
            &gu_bits_vec,
            opts,
            calib,
            ready_codes.bank_dir(l, "gate_up"),
            core_mode,
            |eid| {
                let (gw, uw, _) = src.read_expert_weights(l, eid)?;
                let mut gu = Vec::with_capacity(2 * mi * h);
                gu.extend_from_slice(&gw);
                gu.extend_from_slice(&uw);
                Ok(gu)
            },
        )?;
        let (down_bank, dn_unrouted) = compile_moe_expert_bank(
            &mut builder,
            &mut acc,
            l,
            "down",
            "moe_down_proj",
            mi,
            h,
            &dn_bits_vec,
            opts,
            calib,
            ready_codes.bank_dir(l, "down"),
            core_mode,
            |eid| src.read_expert_weights(l, eid).map(|(_, _, dw)| dw),
        )?;
        let tag = if cfg.is_qwen35_moe() {
            "qwen35-moe"
        } else {
            "qwen4"
        };
        eprintln!(
            "  [{tag}] layer {:02}/{n_layers} compiled (subgraphs={}, npu_w={:.2} GiB)",
            l + 1,
            acc.subgraphs_emitted,
            acc.total_npu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            moe_intermediate_size: mi,
            shared_intermediate_size: si,
            routed_scaling_factor: 1.0,
            norm_topk_prob: cfg.norm_topk_prob,
            scoring: "softmax_top_k".to_string(),
            activation: serde_json::json!({ "kind": "swi_glu" }),
            up_bank,
            down_bank,
        };
        let meta_bytes = serde_json::to_vec_pretty(&moe_meta)
            .map_err(|e| EmitError::Other(format!("serializing MoE meta: {e}")))?;
        builder
            .add_config(format!("layer_{l:02}_moe_meta.json"), &meta_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        let routed_method = |unrouted, count| match unrouted {
            0 => method_tag,
            n if n == count => QuantMethodTag::Mse,
            _ => QuantMethodTag::Mixed,
        };
        let (gu_in_b, _) = opts.effective_act_bits_for("moe_gate_up_proj");
        let (dn_in_b, _) = opts.effective_act_bits_for("moe_down_proj");
        let mut push_bank_quant =
            |bank_tag: &str, bank: &MoeBankMeta, unrouted_by_group: &[usize], act_bits: u8| {
                let multi = bank.groups.len() > 1;
                for (g_idx, (group, &g_unrouted)) in
                    bank.groups.iter().zip(unrouted_by_group).enumerate()
                {
                    let name = if multi {
                        format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}")
                    } else {
                        format!("layer_{l:02}_moe_{bank_tag}_proj")
                    };
                    acc.quant_layers.push(LayerQuantMeta {
                        name,
                        weight_bits: group.bits,
                        act_bits,
                        group_size: 0,
                        method: routed_method(g_unrouted, group.expert_ids.len()),
                        scales: Vec::new(),
                        zero_points: Vec::new(),
                        smooth_scales: Vec::new(),
                        outlier_channels: Vec::new(),
                        w6_planes: (group.bits == 6).then_some(W6PlanesMeta {
                            k: bank.k as u32,
                            factor: NPU40_W6_PLANE_FACTOR as u32,
                            a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
                        }),
                    });
                }
            };
        push_bank_quant("gate_up", &moe_meta.up_bank, &up_unrouted, gu_in_b);
        push_bank_quant("down", &moe_meta.down_bank, &dn_unrouted, dn_in_b);
    }

    // 3. Final hyper_connection_mixer (Qwen4) or zero-centered final_norm (Qwen3.5/3.6) + lm_head.
    if let Some((hc, lr)) = hc_dims {
        let final_hc = read_hc_weights(src, &cfg.tkey("hyper_connection_mixer"), false)?;
        emit_hc_host_tensors(
            &mut builder,
            &mut acc,
            "final_hc_mixer",
            &final_hc,
            hc,
            h,
            lr,
        )?;
    } else {
        let final_ln = read_zero_centered_norm(src, &cfg.tkey("norm.weight"), h)?;
        builder
            .add_host_tensor(
                "final_norm",
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&final_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
    }

    let lm_w = if cfg.tie_word_embeddings {
        src.read_tensor_shaped(&cfg.tkey("embed_tokens.weight"), &[cfg.vocab_size, h])?
    } else {
        src.read_tensor_shaped("lm_head.weight", &[cfg.vocab_size, h])?
    };
    compile_static_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        ("lm_head", None),
        lm_w,
        cfg.vocab_size,
        h,
        opts.effective_bits_for(None, "lm_head"),
        None,
        None,
    )?;

    if let Some(tok) = src.read_optional_file("tokenizer.json")? {
        builder
            .add_tokenizer("tokenizer.json", &tok)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(cfg_raw) = src.read_optional_file("config.json")? {
        builder
            .add_config("config.json", &cfg_raw)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    } else {
        let cfg_bytes = serde_json::to_vec_pretty(cfg)
            .map_err(|e| EmitError::Other(format!("serializing config: {e}")))?;
        builder
            .add_config("config.json", &cfg_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if cfg.is_qwen35_moe() {
        if let Some(generation) = src.read_optional_file("generation_config.json")? {
            builder
                .add_config("generation_config.json", &generation)
                .map_err(|e| EmitError::Other(e.to_string()))?;
        }
        if let Some(template) = src.read_optional_file("chat_template.jinja")? {
            let template = String::from_utf8(template)
                .map_err(|e| EmitError::Other(format!("chat_template.jinja: {e}")))?;
            builder
                .add_chat_template("chat_template.jinja", &template)
                .map_err(|e| EmitError::Other(e.to_string()))?;
        }
    }

    let mut arch = XyloArch::new(cfg.arch_family());
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(mi as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rope_theta = Some(cfg.rope_theta);
    arch.rms_norm_eps = Some(f64::from(cfg.rms_norm_eps));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    arch.num_experts = Some(cfg.num_experts as u32);
    arch.num_experts_per_tok = Some(cfg.num_experts_per_tok as u32);
    arch.components = acc.components;

    let scheme = if acc.observed_bits.len() == 1 {
        match acc.observed_bits.iter().next().copied() {
            Some(4) => QuantScheme::W4A8,
            Some(8) => QuantScheme::W8A8,
            _ => QuantScheme::MixedBit,
        }
    } else {
        QuantScheme::MixedBit
    };

    let xylo_ext = XyloExt {
        xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default()),
        xylo_arch: Some(arch),
        xylo_io_hints: Some(XyloIoHints {
            input_layout: TensorLayout::SeqHidden,
            output_layout: TensorLayout::SeqHidden,
            tile_alignment: Some([1, 1, 64]),
            ..XyloIoHints::default()
        }),
        xylo_quant: Some(XyloQuant {
            scheme,
            default_weight_bits: opts.bits,
            default_act_bits: 8,
            default_group_size: 0,
            layers: acc.quant_layers,
            gptq_prior: None,
            imatrix: None,
            bits_map: opts.bits_map_meta.clone(),
        }),
        ..XyloExt::default()
    };

    let pack_bytes = builder
        .with_xylo_ext(xylo_ext)
        .build_bytes()
        .map_err(|e| EmitError::Other(e.to_string()))?;

    let summary = CompileLlmSummary {
        model_name: cfg.model_name.clone(),
        layers_compiled: n_layers,
        subgraphs_emitted: acc.subgraphs_emitted,
        host_tensors_emitted: acc.host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        n40pack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: opts.lm_head_bits,
    };
    ready_codes.report_fallbacks();
    Ok((pack_bytes, summary))
}

// ============================================================================
// Evaluation: FP32 Reference vs Packed PCIe NPU card Hardware-Sim
// ============================================================================

fn pack_entry<'a>(
    reader: &'a N40PackReader<'_>,
    name: &str,
    kind: EntryKind,
) -> Result<&'a BundleEntryMeta> {
    let entry = reader
        .manifest
        .find_entry(name)
        .ok_or_else(|| EmitError::Other(format!("pack entry '{name}' missing")))?;
    if entry.kind != kind {
        return Err(EmitError::Other(format!(
            "{name}: expected a {kind:?} entry, got {:?}",
            entry.kind
        )));
    }
    Ok(entry)
}

fn read_pack_entry(reader: &N40PackReader<'_>, name: &str, kind: EntryKind) -> Result<Vec<u8>> {
    pack_entry(reader, name, kind)?;
    reader
        .read_entry(name)
        .map_err(|e| EmitError::Other(e.to_string()))
}

pub(crate) fn pack_host_tensor<'a>(
    reader: &'a N40PackReader<'_>,
    name: &str,
    shape: &[usize],
) -> Result<&'a BundleEntryMeta> {
    let entry = pack_entry(reader, name, EntryKind::HostTensor)?;
    let expected: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    check_shape(name, &entry.shape, &expected)?;
    Ok(entry)
}

pub(crate) fn pack_floats(
    reader: &N40PackReader<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>> {
    let entry = pack_host_tensor(reader, name, shape)?;
    let elements = shape.iter().product::<usize>();
    let elem_bytes = match entry.dtype.unwrap_or(HostTensorDtype::Fp32) {
        HostTensorDtype::Fp32 => 4,
        HostTensorDtype::Bf16 | HostTensorDtype::Fp16 => 2,
        _ => {
            return Err(EmitError::Other(format!(
                "{name}: expected a floating-point host tensor"
            )));
        }
    };
    check_shape(name, &[entry.raw_len as usize], &[elements * elem_bytes])?;
    load_optional_pack_host_tensor(reader, name)?
        .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' missing")))
}

fn pack_q8_or_f32_matrix(
    reader: &N40PackReader<'_>,
    base: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let entry = pack_host_tensor(reader, base, &[rows, cols])?;
    if entry.dtype == Some(HostTensorDtype::Q8) {
        let raw = read_pack_entry(reader, base, EntryKind::HostTensor)?;
        check_shape(base, &[raw.len()], &[rows * cols])?;
        let scales = pack_floats(reader, &format!("{base}_scales"), &[rows])?;
        Ok(dequant_rows_q8_to_f32(&raw, &scales, rows, cols))
    } else {
        pack_floats(reader, base, &[rows, cols])
    }
}

pub(crate) fn read_projection(
    reader: &N40PackReader<'_>,
    name: &str,
    k: usize,
) -> Result<(N40File, usize, u8)> {
    let raw = read_pack_entry(reader, name, EntryKind::N40Subgraph)?;
    let n40 = N40File::parse(&raw).map_err(|e| EmitError::Other(format!("parsing {name}: {e}")))?;
    let err = || EmitError::Other(format!("{name}: expected a single-row linear projection"));
    let plan = load_sim_plan(&n40).map_err(|e| EmitError::Other(format!("{name}: {e}")))?;
    let [op] = plan.ops.as_slice() else {
        return Err(err());
    };
    let SimOpKind::Linear { ic, oc, bits, .. } = op.kind else {
        return Err(err());
    };
    let [bundle] = n40.bundles.as_slice() else {
        return Err(err());
    };
    let ([input], [output]) = (bundle.inputs.as_slice(), bundle.outputs.as_slice()) else {
        return Err(err());
    };
    if ic != k || oc == 0 {
        return Err(EmitError::Other(format!(
            "{name}: invalid linear dimensions {ic}x{oc} for {k} inputs"
        )));
    }
    let input_channels = if bits == 6 { 2 * k } else { k };
    check_shape(name, &input.logical_shape, &[1, 1, input_channels as u32])?;
    check_shape(name, &output.logical_shape, &[1, 1, oc as u32])?;
    if !output.scales.is_empty() && output.scales.len() != 1 && output.scales.len() != oc {
        return Err(EmitError::Other(format!(
            "{name}: expected 1 or {oc} output scales"
        )));
    }
    Ok((n40, oc, bits))
}

pub(crate) fn build_expert_sim_linear(
    tmpl: &N40File,
    mut weg_by_bank: [Option<&[u8]>; MAX_DDR_BANKS],
    prm_slice: &[u8],
    out_scales: &[f32],
    max_w_l2: f32,
) -> Result<CachedNpu40Linear> {
    let mut patched = tmpl.clone();
    let bundle = &mut patched.bundles[0];
    let mut params = Some(prm_slice);
    for blob in &mut bundle.blobs {
        let slice = match blob.kind {
            BlobKind::Weights => {
                let bank = expert_weight_bank(blob)?;
                weg_by_bank[bank].take().ok_or_else(|| {
                    EmitError::Other(format!("missing expert weights for template bank {bank}"))
                })?
            }
            BlobKind::Params => params.take().ok_or_else(|| {
                EmitError::Other("multiple parameter blobs in expert template".into())
            })?,
            _ => continue,
        };
        check_shape("expert slab slot", &[slice.len()], &[blob.data.len()])?;
        blob.data.copy_from_slice(slice);
    }
    if params.is_some() || weg_by_bank.iter().any(Option::is_some) {
        return Err(EmitError::Other(
            "expert slabs do not match the template blobs".into(),
        ));
    }
    bundle.outputs[0].scales = out_scales.to_vec();
    let mut linear = CachedNpu40Linear::from_n40(&patched).map_err(EmitError::Other)?;
    if linear.in_act_bits == 16 && max_w_l2 == 0.0 {
        return Err(EmitError::Other(
            "A16 expert max_w_l2 must be positive".into(),
        ));
    }
    linear.max_w_l2 = max_w_l2;
    Ok(linear)
}

pub(crate) fn load_expert_bank(
    reader: &N40PackReader<'_>,
    bank: &MoeBankMeta,
    [k, n]: [usize; 2],
    count: usize,
) -> Result<Vec<CachedNpu40Linear>> {
    check_shape("expert bank", &[bank.k, bank.n], &[k, n])?;
    let mut experts: Vec<Option<CachedNpu40Linear>> = (0..count).map(|_| None).collect();
    let slab = |name: &str, len| {
        let entry = pack_host_tensor(reader, name, &[len])?;
        if entry.dtype != Some(HostTensorDtype::RawBytes) {
            return Err(EmitError::Other(format!(
                "{name}: expected a raw byte slab"
            )));
        }
        let raw = read_pack_entry(reader, name, EntryKind::HostTensor)?;
        check_shape(name, &[raw.len()], &[len])?;
        Ok(raw)
    };
    for g in &bank.groups {
        let slots = g.expert_ids.len();
        let (tmpl, oc, bits) = read_projection(reader, &g.template_n40, k)?;
        if slots == 0
            || oc != n
            || bits != g.bits
            || (g.out_scales_per_expert != 1 && g.out_scales_per_expert != n)
        {
            return Err(EmitError::Other(format!(
                "{}: invalid expert group",
                g.template_n40
            )));
        }
        let slab_size = |stride: usize| {
            stride.checked_mul(slots).ok_or_else(|| {
                EmitError::Other(format!("{}: expert slab size overflow", g.template_n40))
            })
        };
        let mut weights: [Option<Vec<u8>>; MAX_DDR_BANKS] = [const { None }; MAX_DDR_BANKS];
        for ((buf, name), stride) in weights
            .iter_mut()
            .zip(&g.weg_entries)
            .zip(g.weg_per_expert_bytes)
        {
            match (name, stride) {
                (Some(name), 1..) => *buf = Some(slab(name, slab_size(stride)?)?),
                (None, 0) => {}
                _ => {
                    return Err(EmitError::Other(format!(
                        "{}: invalid expert weight slab",
                        g.template_n40
                    )));
                }
            }
        }
        let params = slab(&g.prm_entry, slab_size(g.prm_per_expert_bytes)?)?;
        let scales = pack_floats(
            reader,
            &g.out_scales_entry,
            &[slab_size(g.out_scales_per_expert)?],
        )?;
        let norms = pack_floats(reader, &g.max_w_l2_entry, &[slots])?;
        if scales
            .iter()
            .chain(&norms)
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(EmitError::Other(format!(
                "{}: expert scales and norms must be finite and nonnegative",
                g.template_n40
            )));
        }
        for (slot, &eid) in g.expert_ids.iter().enumerate() {
            let entry = experts
                .get_mut(eid)
                .filter(|e| e.is_none())
                .ok_or_else(|| {
                    EmitError::Other(format!(
                        "{}: invalid or duplicate expert {eid}",
                        g.template_n40
                    ))
                })?;
            let slices = std::array::from_fn(|b| {
                let per = g.weg_per_expert_bytes[b];
                weights[b]
                    .as_ref()
                    .map(|buf| &buf[slot * per..(slot + 1) * per])
            });
            let prm = g.prm_per_expert_bytes;
            let out = g.out_scales_per_expert;
            *entry = Some(build_expert_sim_linear(
                &tmpl,
                slices,
                &params[slot * prm..(slot + 1) * prm],
                &scales[slot * out..(slot + 1) * out],
                norms[slot],
            )?);
        }
    }
    experts
        .into_iter()
        .enumerate()
        .map(|(eid, e)| e.ok_or_else(|| EmitError::Other(format!("missing expert {eid}"))))
        .collect()
}

fn load_hc_from_pack(
    reader: &N40PackReader<'_>,
    prefix: &str,
    hc_count: usize,
    h: usize,
    lowrank: usize,
    with_inject: bool,
) -> Result<HcWeights> {
    let hc_h = hc_count * h;
    let norm_gamma = pack_floats(reader, &format!("{prefix}_norm"), &[hc_h])?;
    let w_down = pack_q8_or_f32_matrix(reader, &format!("{prefix}_w_down"), lowrank, hc_h)?;
    let w_up = pack_q8_or_f32_matrix(reader, &format!("{prefix}_w_up"), hc_h, lowrank)?;
    let block_inject = if with_inject {
        Some(pack_floats(
            reader,
            &format!("{prefix}_block_inject"),
            &[hc_count, hc_h],
        )?)
    } else {
        None
    };
    Ok(HcWeights {
        norm_gamma,
        w_down,
        w_up,
        block_inject,
    })
}

fn validate_ple_int2_sidecar(sidecar: &[u8], expected_rows: u64, row_dim: usize) -> Result<&[u8]> {
    if row_dim == 0 || !row_dim.is_multiple_of(32) {
        return Err(EmitError::Other(format!(
            "PLE row_dim must be a positive multiple of 32, got {row_dim}"
        )));
    }
    if sidecar.len() < PLE_INT2_SIDECAR_HEADER_BYTES {
        return Err(EmitError::Other(format!(
            "PLE sidecar is missing the {PLE_INT2_SIDECAR_HEADER_BYTES}-byte Q4PLE2B0 header (file length {} bytes)",
            sidecar.len()
        )));
    }
    if sidecar[..8] != PLE_INT2_SIDECAR_MAGIC {
        return Err(EmitError::Other(format!(
            "PLE sidecar missing expected Q4PLE2B0 header (found magic {:?}; headerless or non-INT2-b32 PLE formats are not supported)",
            String::from_utf8_lossy(&sidecar[..8])
        )));
    }
    let ver = u32::from_le_bytes([sidecar[8], sidecar[9], sidecar[10], sidecar[11]]);
    let hdr_dim = u32::from_le_bytes([sidecar[12], sidecar[13], sidecar[14], sidecar[15]]) as usize;
    let hdr_rows = u64::from_le_bytes([
        sidecar[16],
        sidecar[17],
        sidecar[18],
        sidecar[19],
        sidecar[20],
        sidecar[21],
        sidecar[22],
        sidecar[23],
    ]);
    let hdr_row_bytes =
        u32::from_le_bytes([sidecar[24], sidecar[25], sidecar[26], sidecar[27]]) as usize;
    let row_bytes = ple_int2_row_bytes(row_dim);
    if ver != PLE_INT2_SIDECAR_VERSION || hdr_dim != row_dim || hdr_row_bytes != row_bytes {
        return Err(EmitError::Other(format!(
            "unsupported PLE sidecar format (ver={ver} expected {PLE_INT2_SIDECAR_VERSION}, row_dim={hdr_dim} expected {row_dim}, row_bytes={hdr_row_bytes} expected {row_bytes})"
        )));
    }
    if hdr_rows != expected_rows {
        return Err(EmitError::Other(format!(
            "PLE INT2 sidecar row count {hdr_rows} != expected {expected_rows}"
        )));
    }
    let body = &sidecar[PLE_INT2_SIDECAR_HEADER_BYTES..];
    let expected_body = hdr_rows
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| EmitError::Other("PLE INT2 sidecar byte length overflow".into()))?;
    if (body.len() as u64) != expected_body {
        return Err(EmitError::Other(format!(
            "PLE INT2 sidecar payload len {} != expected {expected_body}",
            body.len()
        )));
    }
    Ok(body)
}

fn gather_ple_int2_rows_from_bytes(
    sidecar: &[u8],
    row_ids: &[usize],
    expected_rows: u64,
    row_dim: usize,
) -> Result<Vec<f32>> {
    let data = validate_ple_int2_sidecar(sidecar, expected_rows, row_dim)?;
    let row_bytes = ple_int2_row_bytes(row_dim);
    let mut out = vec![0.0f32; row_ids.len() * row_dim];
    for (i, &rid) in row_ids.iter().enumerate() {
        let off = rid
            .checked_mul(row_bytes)
            .ok_or_else(|| EmitError::Other(format!("PLE INT2 row_id {rid} offset overflow")))?;
        let end = off
            .checked_add(row_bytes)
            .ok_or_else(|| EmitError::Other(format!("PLE INT2 row_id {rid} offset overflow")))?;
        if end > data.len() {
            return Err(EmitError::Other(format!(
                "PLE INT2 row_id {rid} exceeds sidecar length {}",
                data.len()
            )));
        }
        dequant_ple_int2_b32_sym_row(
            &data[off..end],
            row_dim,
            &mut out[i * row_dim..(i + 1) * row_dim],
        )?;
    }
    Ok(out)
}

/// Evaluate a compiled `Qwen4MoE` or `Qwen35MoE` `.n40pack` against its exact FP32 reference
/// across one or more causal token chunks. If the PLE table was externalized, pass
/// `ple_file = Some(path)`.
pub fn eval_qwen4_moe_n40pack_chunks<S: Qwen4MoEWeightSource>(
    src: &S,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
    ple_file: Option<&Path>,
) -> Result<LlmEvalReport> {
    let reader = N40PackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    N40PackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;
    let cfg = src.config();
    cfg.validate()?;
    if ple_file.is_some() && !cfg.has_ple() {
        return Err(EmitError::Other(
            "--ple-file is only supported for models with a PLE n-gram table".into(),
        ));
    }
    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("n40pack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    if arch.family != cfg.arch_family() || n_layers == 0 || n_layers > cfg.num_hidden_layers {
        return Err(EmitError::Other(
            "pack model or layer count does not match the checkpoint".into(),
        ));
    }
    let config_bytes = read_pack_entry(&reader, "config.json", EntryKind::Config)?;
    let config_json = std::str::from_utf8(&config_bytes)
        .map_err(|e| EmitError::Other(format!("pack config.json: {e}")))?;
    let packed_cfg = Qwen4MoEConfig::from_hf_config_str(config_json, &cfg.model_name)?;
    let dimensions = |c: &Qwen4MoEConfig| {
        [
            c.hidden_size,
            c.vocab_size,
            c.linear_num_key_heads,
            c.linear_num_value_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
            c.linear_conv_kernel_dim,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.num_experts,
            c.num_experts_per_tok,
            c.moe_intermediate_size,
            c.shared_expert_intermediate_size,
        ]
    };
    if packed_cfg.arch_family() != cfg.arch_family()
        || dimensions(&packed_cfg) != dimensions(cfg)
        || packed_cfg.hc_count != cfg.hc_count
        || packed_cfg.hc_lowrank != cfg.hc_lowrank
        || packed_cfg.num_hidden_layers < n_layers
        || packed_cfg.layer_types[..n_layers] != cfg.layer_types[..n_layers]
        || packed_cfg.rope_theta != cfg.rope_theta
        || packed_cfg.partial_rotary_factor != cfg.partial_rotary_factor
        || packed_cfg.rms_norm_eps != cfg.rms_norm_eps
        || packed_cfg.norm_topk_prob != cfg.norm_topk_prob
        || packed_cfg.uses_sigmoid_gdn_gate() != cfg.uses_sigmoid_gdn_gate()
        || packed_cfg.ple_layer_ids != cfg.ple_layer_ids
    {
        return Err(EmitError::Other(
            "pack config.json does not match the checkpoint".into(),
        ));
    }

    let h = cfg.hidden_size;
    let hc_dims = cfg.hc_dims()?;
    let eps = cfg.rms_norm_eps;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let hv = cfg.linear_num_value_heads;
    let dv = cfg.linear_value_head_dim;
    let ck = cfg.linear_conv_kernel_dim;
    let q_dim = cfg.q_dim();
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;

    let has_entry = |name: &str| reader.manifest.find_entry(name).is_some();
    if hc_dims.is_some() && has_entry("final_norm") {
        return Err(EmitError::Other(
            "unexpected host tensor 'final_norm' in Qwen4-MoE pack".into(),
        ));
    }
    if hc_dims.is_none() && has_entry("final_hc_mixer_norm") {
        return Err(EmitError::Other(
            "unexpected host tensor 'final_hc_mixer_norm' in Qwen3.5/3.6-MoE pack".into(),
        ));
    }
    let hadamard_blk = load_pack_hadamard_max_block(&reader)?;
    if has_entry("hadamard_max_block") {
        let value = pack_floats(&reader, "hadamard_max_block", &[1])?[0];
        if value.fract() != 0.0 {
            return Err(EmitError::Other(
                "hadamard_max_block must be an integer".into(),
            ));
        }
    }
    if hadamard_blk <= 1
        && reader
            .manifest
            .required_features
            .iter()
            .any(|f| f == FEATURE_HADAMARD_BLOCK_V1)
    {
        return Err(EmitError::Other(
            "hadamard_block_v1 requires hadamard_max_block > 1".into(),
        ));
    }
    validate_hadamard_block(hadamard_blk)?;

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();

    // Pass 1: exact FP32 reference logits (always retained for all tokens).
    let (fp32_logits_all, _) = forward_fp32(src, chunks, Some(n_layers), false, 0, true)?;

    // Pass 2: Packed .n40pack PCIe NPU card hardware-sim forward pass.
    let embed_shape = [cfg.vocab_size, h];
    let emb_meta = pack_host_tensor(&reader, "embed_tokens", &embed_shape)?;
    let token_ids = || chunks.iter().flat_map(|c| c.iter().copied());
    let base_rows: Vec<Vec<f32>> = if emb_meta.dtype == Some(HostTensorDtype::Q8) {
        let emb_raw = read_pack_entry(&reader, "embed_tokens", EntryKind::HostTensor)?;
        check_shape("embed_tokens", &[emb_raw.len()], &[cfg.vocab_size * h])?;
        let scales = pack_floats(&reader, "embed_tokens_scales", &[cfg.vocab_size])?;
        token_ids()
            .map(|tid| {
                emb_raw[tid * h..(tid + 1) * h]
                    .iter()
                    .map(|&b| f32::from(b as i8) * scales[tid])
                    .collect()
            })
            .collect()
    } else {
        let embed = pack_floats(&reader, "embed_tokens", &embed_shape)?;
        embed_token_rows(&embed, cfg.vocab_size, h, token_ids())?
    };
    let mut hypers: Vec<Vec<f32>> = if let Some((hc, _)) = hc_dims {
        base_rows
            .into_iter()
            .map(|row| {
                let mut hyp = Vec::with_capacity(hc * h);
                for _ in 0..hc {
                    hyp.extend_from_slice(&row);
                }
                hyp
            })
            .collect()
    } else {
        base_rows
    };

    let shard_indices = |base: &str| {
        let prefix = format!("{base}_s");
        let mut ids: Vec<usize> = reader
            .manifest
            .entries
            .iter()
            .filter_map(|e| {
                e.name
                    .strip_prefix(&prefix)?
                    .strip_suffix(".n40")?
                    .parse()
                    .ok()
            })
            .collect();
        ids.sort_unstable();
        ids
    };
    let has_proj =
        |base: &str| has_entry(&format!("{base}.n40")) || !shard_indices(base).is_empty();
    let run_proj = |base: &str, k, n, xs: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
        let mut names = Vec::new();
        let single = format!("{base}.n40");
        let ids = shard_indices(base);
        if has_entry(&single) && ids.is_empty() {
            names.push(single);
        } else if !has_entry(&single)
            && !ids.is_empty()
            && ids.len() <= 64
            && ids.iter().copied().eq(0..ids.len())
        {
            names.extend(ids.into_iter().map(|i| format!("{base}_s{i}.n40")));
        } else {
            return Err(EmitError::Other(format!(
                "{base}: missing or inconsistent projection entries"
            )));
        }
        let mut shards = Vec::new();
        let mut outputs = 0;
        for name in names {
            let (n40, oc, _) = read_projection(&reader, &name, k)?;
            outputs += oc;
            let cached = CachedNpu40Linear::from_n40(&n40)
                .map_err(|e| EmitError::Other(format!("{name}: {e}")))?;
            shards.push(SimShard::Fast(cached));
        }
        check_shape(base, &[outputs], &[n])?;
        run_shards_batch(&shards, xs)
    };

    for l in 0..n_layers {
        let run =
            |role: &str, k, n, xs: &[Vec<f32>]| run_proj(&format!("layer_{l:02}_{role}"), k, n, xs);
        let has = |role: &str| has_proj(&format!("layer_{l:02}_{role}"));

        // Optional Host PLE layer.
        let ple_meta_name = format!("layer_{l:02}_ple_meta.json");
        if cfg.is_ple_layer(l) {
            let (hc, _) = hc_dims.ok_or_else(|| {
                EmitError::Other(format!("layer {l} PLE requested without hyper-connections"))
            })?;
            let hc_h = hc * h;
            let (ple_embed_dim, ple_conv_k, ple_conv_d, ngram_size, heads_per_ngram) =
                cfg.ple_dims()?;
            let meta_raw = read_pack_entry(&reader, &ple_meta_name, EntryKind::Config)?;
            let pmeta: Qwen4PleMeta = serde_json::from_slice(&meta_raw)
                .map_err(|e| EmitError::Other(format!("parsing {ple_meta_name}: {e}")))?;
            if pmeta.version != 1
                || pmeta.ngram_size != ngram_size
                || pmeta.heads_per_ngram != heads_per_ngram
                || pmeta.ple_embed_dim != ple_embed_dim
                || pmeta.row_dim != cfg.ple_row_dim()
                || pmeta.conv_kernel_size != ple_conv_k
                || pmeta.conv_dilation != ple_conv_d
                || pmeta.total_rows != src.ple_table_total_rows(l)?
                || pmeta.layer_multipliers.len() != ngram_size
                || pmeta.ngram_heads_vocab_sizes.len() != cfg.ple_num_heads()
                || pmeta.ngram_heads_offsets.len() != cfg.ple_num_heads()
            {
                return Err(EmitError::Other(format!(
                    "{ple_meta_name}: PLE metadata does not match the checkpoint"
                )));
            }
            let ple_prefix = format!("layer_{l:02}_ple");
            let ple = PleLayerWeights {
                key_proj: pack_q8_or_f32_matrix(
                    &reader,
                    &format!("{ple_prefix}_key_proj"),
                    hc_h,
                    pmeta.ple_embed_dim,
                )?,
                value_proj: pack_q8_or_f32_matrix(
                    &reader,
                    &format!("{ple_prefix}_value_proj"),
                    h,
                    pmeta.ple_embed_dim,
                )?,
                gamma_key: pack_floats(&reader, &format!("{ple_prefix}_norm_key"), &[hc_h])?,
                gamma_query: pack_floats(&reader, &format!("{ple_prefix}_norm_query"), &[hc_h])?,
                gamma_conv: pack_floats(&reader, &format!("{ple_prefix}_norm_conv"), &[hc_h])?,
                conv1d_w: pack_floats(
                    &reader,
                    &format!("{ple_prefix}_conv1d"),
                    &[hc_h, pmeta.conv_kernel_size],
                )?,
                layer_multipliers: pmeta.layer_multipliers,
                ngram_heads_vocab_sizes: pmeta.ngram_heads_vocab_sizes,
                ngram_heads_offsets: pmeta.ngram_heads_offsets,
            };
            let table_bytes: Vec<u8> = if let Some(path) = ple_file {
                std::fs::read(path)
                    .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?
            } else if pmeta.embedded_table {
                let tbl_name = format!("{ple_prefix}_ngram_int2");
                let entry = pack_entry(&reader, &tbl_name, EntryKind::HostTensor)?;
                if entry.dtype != Some(HostTensorDtype::RawBytes) {
                    return Err(EmitError::Other(format!(
                        "{tbl_name}: expected a raw byte PLE table"
                    )));
                }
                read_pack_entry(&reader, &tbl_name, EntryKind::HostTensor)?
            } else {
                return Err(EmitError::Other(format!(
                    "{ple_meta_name}: PLE table is external; supply --ple-file <path>"
                )));
            };
            validate_ple_int2_sidecar(&table_bytes, pmeta.total_rows, pmeta.row_dim)?;
            let state_len = (pmeta.conv_kernel_size - 1) * pmeta.conv_dilation;
            let mut cursor = 0usize;
            for ch in chunks {
                let (row_ids_seq, _) = qwen4_ngram_row_ids(
                    ch,
                    &ple.layer_multipliers,
                    &ple.ngram_heads_vocab_sizes,
                    &ple.ngram_heads_offsets,
                    cfg.eos_token_id(),
                    pmeta.ngram_size,
                    pmeta.heads_per_ngram,
                    None,
                );
                let mut conv_ring = vec![vec![0.0f32; hc_h]; state_len];
                for (pos, rids) in row_ids_seq.iter().enumerate() {
                    let emb_row = gather_ple_int2_rows_from_bytes(
                        &table_bytes,
                        rids,
                        pmeta.total_rows,
                        pmeta.row_dim,
                    )?;
                    ple_step_inplace(
                        &mut hypers[cursor + pos],
                        &emb_row,
                        &ple,
                        &mut conv_ring,
                        hc,
                        h,
                        pmeta.ple_embed_dim,
                        pmeta.conv_kernel_size,
                        pmeta.conv_dilation,
                        eps,
                    );
                }
                cursor += ch.len();
            }
        } else if has_entry(&ple_meta_name) {
            return Err(EmitError::Other(format!(
                "layer {l}: unexpected PLE entry '{ple_meta_name}'"
            )));
        }

        // Attention/GDN HC route (Qwen4) or pre-norm (Qwen3.5/3.6).
        let (attn_raw, attn_injs) = if let Some((hc, lr)) = hc_dims {
            let unexpected_ln = format!("layer_{l:02}_input_layernorm");
            if has_entry(&unexpected_ln) {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected host tensor '{unexpected_ln}' in Qwen4-MoE pack"
                )));
            }
            let attn_hc =
                load_hc_from_pack(&reader, &format!("layer_{l:02}_attn_hc"), hc, h, lr, true)?;
            let mut raw = Vec::with_capacity(total_tok);
            let mut injs = Vec::with_capacity(total_tok);
            for hyp in &hypers {
                let (m, inj) = attn_hc.route_one(hyp, hc, h, lr, eps);
                raw.push(m);
                injs.push(inj.expect("attn_hc inject"));
            }
            (raw, Some(injs))
        } else {
            let unexpected_hc = format!("layer_{l:02}_attn_hc_norm");
            if has_entry(&unexpected_hc) {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected host tensor '{unexpected_hc}' in Qwen3.5/3.6-MoE pack"
                )));
            }
            let in_ln = pack_floats(&reader, &format!("layer_{l:02}_input_layernorm"), &[h])?;
            let raw = hypers
                .iter()
                .map(|x| rms_norm_f32(x, &in_ln, eps))
                .collect();
            (raw, None)
        };
        let mut attn_rot = attn_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut attn_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let attn_outs = if cfg.is_linear_attn_layer(l) {
            let (qkvs, zs) = if has("gdn_in_proj") {
                let ins = run("gdn_in_proj", h, gdn_conv + gdn_val, &attn_rot)?;
                let mut qkvs = Vec::with_capacity(total_tok);
                let mut zs = Vec::with_capacity(total_tok);
                for row in ins {
                    qkvs.push(row[..gdn_conv].to_vec());
                    zs.push(row[gdn_conv..gdn_conv + gdn_val].to_vec());
                }
                (qkvs, zs)
            } else {
                (
                    run("gdn_qkv_proj", h, gdn_conv, &attn_rot)?,
                    run("gdn_z_proj", h, gdn_val, &attn_rot)?,
                )
            };
            let w_a = pack_floats(&reader, &format!("layer_{l:02}_gdn_in_proj_a"), &[hv, h])?;
            let w_b = pack_floats(&reader, &format!("layer_{l:02}_gdn_in_proj_b"), &[hv, h])?;
            let conv_w = pack_floats(
                &reader,
                &format!("layer_{l:02}_gdn_conv1d"),
                &[gdn_conv, ck],
            )?;
            let a_log = pack_floats(&reader, &format!("layer_{l:02}_gdn_a_log"), &[hv])?;
            let dt_bias = pack_floats(&reader, &format!("layer_{l:02}_gdn_dt_bias"), &[hv])?;
            let gdn_norm = pack_floats(&reader, &format!("layer_{l:02}_gdn_norm"), &[dv])?;
            let a_vals = matmul_batch_f32(&w_a, hv, h, &attn_raw);
            let b_vals = matmul_batch_f32(&w_b, hv, h, &attn_raw);

            let mut core_all = Vec::with_capacity(total_tok);
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let mut core = qwen4_gdn_chunk_f32(
                    &qkvs[cursor..cursor + clen],
                    &zs[cursor..cursor + clen],
                    &a_vals[cursor..cursor + clen],
                    &b_vals[cursor..cursor + clen],
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &gdn_norm,
                    cfg.linear_num_key_heads,
                    hv,
                    cfg.linear_key_head_dim,
                    dv,
                    ck,
                    eps,
                    cfg.uses_sigmoid_gdn_gate(),
                );
                if hadamard_blk > 1 {
                    for v in &mut core {
                        fwht_blocks_inplace(v, hadamard_blk);
                    }
                }
                core_all.extend(core);
                cursor += clen;
            }
            run("gdn_out_proj", gdn_val, h, &core_all)?
        } else {
            let (q_raws, k_raws, v_raws) = if has("qkv_proj") {
                let qkvs = run("qkv_proj", h, q_out + 2 * kv_dim, &attn_rot)?;
                let mut qs = Vec::with_capacity(total_tok);
                let mut ks = Vec::with_capacity(total_tok);
                let mut vs = Vec::with_capacity(total_tok);
                for row in qkvs {
                    qs.push(row[..q_out].to_vec());
                    ks.push(row[q_out..q_out + kv_dim].to_vec());
                    vs.push(row[q_out + kv_dim..q_out + 2 * kv_dim].to_vec());
                }
                (qs, ks, vs)
            } else {
                (
                    run("q_proj", h, q_out, &attn_rot)?,
                    run("k_proj", h, kv_dim, &attn_rot)?,
                    run("v_proj", h, kv_dim, &attn_rot)?,
                )
            };
            let q_norm = {
                let name = format!("layer_{l:02}_q_norm");
                has_entry(&name)
                    .then(|| pack_floats(&reader, &name, &[cfg.head_dim]))
                    .transpose()?
            };
            let k_norm = {
                let name = format!("layer_{l:02}_k_norm");
                has_entry(&name)
                    .then(|| pack_floats(&reader, &name, &[cfg.head_dim]))
                    .transpose()?
            };
            let mut attns = full_attention_chunks(
                cfg,
                &chunk_lens,
                [&q_raws, &k_raws, &v_raws],
                [q_norm.as_deref(), k_norm.as_deref()],
            );
            if hadamard_blk > 1 {
                for row in &mut attns {
                    fwht_blocks_inplace(row, hadamard_blk);
                }
            }
            run("o_proj", q_dim, h, &attns)?
        };

        if let (Some((hc, _)), Some(injs)) = (hc_dims, attn_injs.as_ref()) {
            for ((hyp, out), inj) in hypers.iter_mut().zip(attn_outs.iter()).zip(injs.iter()) {
                HcWeights::inject_one(hyp, out, inj, hc, h);
            }
        } else {
            for (hyp, out) in hypers.iter_mut().zip(attn_outs.iter()) {
                for (a, &b) in hyp.iter_mut().zip(out.iter()) {
                    *a += b;
                }
            }
        }

        // MLP HC route (Qwen4) or pre-norm (Qwen3.5/3.6) + MoE + gated shared expert.
        let (mlp_raw, mlp_injs) = if let Some((hc, lr)) = hc_dims {
            let unexpected_ln = format!("layer_{l:02}_post_attention_layernorm");
            if has_entry(&unexpected_ln) {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected host tensor '{unexpected_ln}' in Qwen4-MoE pack"
                )));
            }
            let mlp_hc =
                load_hc_from_pack(&reader, &format!("layer_{l:02}_mlp_hc"), hc, h, lr, true)?;
            let mut raw = Vec::with_capacity(total_tok);
            let mut injs = Vec::with_capacity(total_tok);
            for hyp in &hypers {
                let (m, inj) = mlp_hc.route_one(hyp, hc, h, lr, eps);
                raw.push(m);
                injs.push(inj.expect("mlp_hc inject"));
            }
            (raw, Some(injs))
        } else {
            let unexpected_hc = format!("layer_{l:02}_mlp_hc_norm");
            if has_entry(&unexpected_hc) {
                return Err(EmitError::Other(format!(
                    "layer {l}: unexpected host tensor '{unexpected_hc}' in Qwen3.5/3.6-MoE pack"
                )));
            }
            let post_ln = pack_floats(
                &reader,
                &format!("layer_{l:02}_post_attention_layernorm"),
                &[h],
            )?;
            let raw = hypers
                .iter()
                .map(|x| rms_norm_f32(x, &post_ln, eps))
                .collect();
            (raw, None)
        };
        let mut mlp_rot = mlp_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut mlp_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let meta_name = format!("layer_{l:02}_moe_meta.json");
        let meta_raw = read_pack_entry(&reader, &meta_name, EntryKind::Config)?;
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
            .map_err(|e| EmitError::Other(format!("parsing {meta_name}: {e}")))?;
        check_shape(
            &meta_name,
            &[
                meta.num_experts,
                meta.top_k,
                meta.moe_intermediate_size,
                meta.shared_intermediate_size,
            ],
            &[cfg.num_experts, cfg.num_experts_per_tok, mi, si],
        )?;
        if meta.version != 1
            || meta.scoring != "softmax_top_k"
            || meta.activation != serde_json::json!({"kind": "swi_glu"})
            || meta.routed_scaling_factor != 1.0
            || meta.norm_topk_prob != cfg.norm_topk_prob
        {
            return Err(EmitError::Other(format!(
                "{meta_name}: unsupported version, scoring or activation, or routing does not match the checkpoint"
            )));
        }
        let router_w = pack_floats(
            &reader,
            &format!("layer_{l:02}_moe_router_w"),
            &[meta.num_experts, h],
        )?;
        let mut moe_outs = vec![vec![0.0f32; h]; total_tok];

        if meta.shared_intermediate_size > 0 {
            let si_eff = meta.shared_intermediate_size;
            let sacts: Vec<Vec<f32>> = if has("shared_gate_up_proj") {
                let sgus = run("shared_gate_up_proj", h, 2 * si_eff, &mlp_rot)?;
                sgus.iter()
                    .map(|r| {
                        let mut sw = swiglu_vec(&r[..si_eff], &r[si_eff..2 * si_eff]);
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut sw, hadamard_blk);
                        }
                        sw
                    })
                    .collect()
            } else {
                let sgs = run("shared_gate_proj", h, si_eff, &mlp_rot)?;
                let sus = run("shared_up_proj", h, si_eff, &mlp_rot)?;
                sgs.iter()
                    .zip(sus.iter())
                    .map(|(g, u)| {
                        let mut sw = swiglu_vec(g, u);
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut sw, hadamard_blk);
                        }
                        sw
                    })
                    .collect()
            };
            let sds = run("shared_down_proj", si_eff, h, &sacts)?;
            let sg_gate = {
                let name = format!("layer_{l:02}_shared_expert_gate");
                has_entry(&name)
                    .then(|| pack_floats(&reader, &name, &[h]))
                    .transpose()?
            };
            for ((mo, sd), x) in moe_outs.iter_mut().zip(sds.iter()).zip(mlp_raw.iter()) {
                let g_scale = match sg_gate.as_deref() {
                    Some(w) => {
                        let dot: f32 = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
                        sigmoid_f32(dot)
                    }
                    None => 1.0,
                };
                for (a, &b) in mo.iter_mut().zip(sd.iter()) {
                    *a += b * g_scale;
                }
            }
        }

        let up_experts = load_expert_bank(&reader, &meta.up_bank, [h, 2 * mi], meta.num_experts)?;
        let dn_experts = load_expert_bank(&reader, &meta.down_bank, [mi, h], meta.num_experts)?;
        for t in 0..total_tok {
            let routed = route_softmax_topk_f32(
                &mlp_raw[t],
                &router_w,
                meta.num_experts,
                meta.top_k,
                meta.norm_topk_prob,
            );
            for (eid, wt) in routed {
                let gu = up_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&mlp_rot[t]))
                    .remove(0);
                let mut act = swiglu_vec(&gu[..mi], &gu[mi..2 * mi]);
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut act, hadamard_blk);
                }
                let d = dn_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&act))
                    .remove(0);
                for (a, &b) in moe_outs[t].iter_mut().zip(d.iter()) {
                    *a += b * wt;
                }
            }
        }

        if let (Some((hc, _)), Some(injs)) = (hc_dims, mlp_injs.as_ref()) {
            for ((hyp, out), inj) in hypers.iter_mut().zip(moe_outs.iter()).zip(injs.iter()) {
                HcWeights::inject_one(hyp, out, inj, hc, h);
            }
        } else {
            for (hyp, out) in hypers.iter_mut().zip(moe_outs.iter()) {
                for (a, &b) in hyp.iter_mut().zip(out.iter()) {
                    *a += b;
                }
            }
        }
    }

    // Final hyper_connection_mixer (Qwen4) or final_norm (Qwen3.5/3.6) -> lm_head.
    let mut sim_xns: Vec<Vec<f32>> = if let Some((hc, lr)) = hc_dims {
        let final_hc = load_hc_from_pack(&reader, "final_hc_mixer", hc, h, lr, false)?;
        hypers
            .iter()
            .map(|hyp| final_hc.route_one(hyp, hc, h, lr, eps).0)
            .collect()
    } else {
        let final_ln = pack_floats(&reader, "final_norm", &[h])?;
        hypers
            .iter()
            .map(|x| rms_norm_f32(x, &final_ln, eps))
            .collect()
    };
    if hadamard_blk > 1 {
        for x in &mut sim_xns {
            fwht_blocks_inplace(x, hadamard_blk);
        }
    }
    let sim_logits_all = run_proj("lm_head", h, cfg.vocab_size, &sim_xns)?;

    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = f64::INFINITY;
    let mut top1_matches = 0usize;
    let mut sq_err = 0.0f64;
    let mut elem_cnt = 0usize;
    let mut fp32_nll_sum = 0.0f64;
    let mut sim_nll_sum = 0.0f64;
    let mut nll_positions = 0usize;

    let mut cursor = 0usize;
    for ch in chunks {
        for p_idx in 0..ch.len() {
            let ref_l = &fp32_logits_all[cursor + p_idx];
            let sim_l = &sim_logits_all[cursor + p_idx];
            let cos = cosine_f32(ref_l, sim_l);
            let kl = kl_divergence_logits(ref_l, sim_l);
            cos_sum += cos;
            cos_min = cos_min.min(cos);
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if argmax_f32(ref_l) == argmax_f32(sim_l) {
                top1_matches += 1;
            }
            for (&a, &b) in ref_l.iter().zip(sim_l.iter()) {
                let d = f64::from(a - b);
                sq_err += d * d;
                elem_cnt += 1;
            }
            if p_idx + 1 < ch.len() {
                let target = ch[p_idx + 1];
                fp32_nll_sum += nll_for_target(ref_l, target);
                sim_nll_sum += nll_for_target(sim_l, target);
                nll_positions += 1;
            }
        }
        cursor += ch.len();
    }

    let denom = total_tok.max(1) as f64;
    let fp32_ppl = if nll_positions > 0 {
        (fp32_nll_sum / nll_positions as f64).p_exp()
    } else {
        0.0
    };
    let quant_ppl = if nll_positions > 0 {
        (sim_nll_sum / nll_positions as f64).p_exp()
    } else {
        0.0
    };
    let ppl_delta_pct = if fp32_ppl > 0.0 {
        ((quant_ppl - fp32_ppl) / fp32_ppl) * 100.0
    } else {
        0.0
    };
    Ok(LlmEvalReport {
        chunks_checked: chunks.len(),
        tokens_checked: total_tok,
        nll_positions,
        mean_kl_div: kl_sum / denom,
        max_kl_div: kl_max,
        fp32_ppl,
        quant_ppl,
        ppl_delta_pct,
        top1_matches,
        top1_pct: 100.0 * (top1_matches as f64) / denom,
        mean_logit_cosine: cos_sum / denom,
        min_logit_cosine: if total_tok > 0 { cos_min } else { 0.0 },
        rmse: (sq_err / elem_cnt.max(1) as f64).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::parse_bits_map;
    use n40c_ext::CompressionKind;
    use n40c_target::Npu40GemmIsaKnobs;
    use serde_json::json;

    #[test]
    fn parses_real_qwen4_35b_a3b_config_fields() {
        let raw = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "attention_bias": false,
                "bos_token_id": 248044,
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_act": "silu",
                "hidden_size": 2048,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text",
                "moe_intermediate_size": 512,
                "ngram_size": 3,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128,
                "tie_word_embeddings": false,
                "vocab_size": 248320
            }
        }"#;
        let cfg = Qwen4MoEConfig::from_hf_config_str(raw, "Qwen/Qwen4-35B-A3B").unwrap();
        assert_eq!(cfg.tensor_prefix, "model.language_model");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.hc_count, Some(4));
        assert_eq!(cfg.hc_lowrank, Some(256));
        assert!(cfg.has_hyper_connections());
        assert!(cfg.has_ple());
        assert!(!cfg.is_qwen35_moe());
        assert_eq!(cfg.arch_family(), ArchFamily::Qwen4MoE);
        assert_eq!(cfg.linear_num_key_heads, 16);
        assert_eq!(cfg.linear_num_value_heads, 32);
        assert_eq!(cfg.linear_key_head_dim, 128);
        assert_eq!(cfg.linear_value_head_dim, 128);
        assert_eq!(cfg.gdn_key_dim(), 2048);
        assert_eq!(cfg.gdn_val_dim(), 4096);
        assert_eq!(cfg.gdn_conv_dim(), 8192);
        assert_eq!(cfg.gdn_in_proj_dim(), 12_288);
        assert!(cfg.uses_sigmoid_gdn_gate());
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.q_dim(), 4096);
        assert_eq!(cfg.q_proj_out_dim(), 8192);
        assert_eq!(cfg.kv_dim(), 512);
        assert_eq!(cfg.rotary_dim(), 64);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.shared_expert_intermediate_size, 512);
        assert_eq!(cfg.ple_layer_ids, vec![2]);
        assert!(!cfg.is_ple_layer(0));
        assert!(cfg.is_ple_layer(1));
        assert!(!cfg.is_ple_layer(2));
        assert_eq!(cfg.ple_num_heads(), 16);
        assert_eq!(cfg.ple_row_dim(), 128);
        assert_eq!(ple_int2_row_bytes(cfg.ple_row_dim()), 40);
        assert_eq!(cfg.eos_token_ids, vec![248_044]);
        let n_lin = (0..40).filter(|&l| cfg.is_linear_attn_layer(l)).count();
        let n_full = (0..40).filter(|&l| !cfg.is_linear_attn_layer(l)).count();
        assert_eq!((n_lin, n_full), (30, 10));
        assert!(!cfg.is_linear_attn_layer(3));
        assert!(!cfg.is_linear_attn_layer(39));
    }

    #[test]
    fn config_reads_nested_rope_and_refuses_unsupported_scaling() {
        let mut config = serde_json::to_value(Qwen4MoEConfig::synthetic_tiny()).unwrap();
        config.as_object_mut().unwrap().remove("rope_theta");
        config["rope_parameters"] = json!({
            "rope_type": "default",
            "rope_theta": 12345.0,
            "partial_rotary_factor": 0.5
        });
        let cfg = Qwen4MoEConfig::from_hf_config_str(&config.to_string(), "qwen4").unwrap();
        assert_eq!(cfg.rope_theta, 12345.0);
        assert_eq!(cfg.partial_rotary_factor, 0.5);

        let mut bad_scaling = config.clone();
        bad_scaling["rope_scaling"] = json!({"factor": 2.0});
        let err =
            Qwen4MoEConfig::from_hf_config_str(&bad_scaling.to_string(), "qwen4").unwrap_err();
        assert!(err.to_string().contains("rope_scaling"), "{err}");

        let mut bad_type = config.clone();
        bad_type["rope_parameters"]["rope_type"] = json!("yarn");
        let err = Qwen4MoEConfig::from_hf_config_str(&bad_type.to_string(), "qwen4").unwrap_err();
        assert!(err.to_string().contains("rope_type"), "{err}");

        let mut bad_act = config.clone();
        bad_act["hidden_act"] = json!("gelu");
        let err = Qwen4MoEConfig::from_hf_config_str(&bad_act.to_string(), "qwen4").unwrap_err();
        assert!(err.to_string().contains("hidden_act"), "{err}");

        let mut bad_gate = config.clone();
        bad_gate["output_gate_type"] = json!("relu");
        let err = Qwen4MoEConfig::from_hf_config_str(&bad_gate.to_string(), "qwen4").unwrap_err();
        assert!(err.to_string().contains("output_gate_type"), "{err}");

        let mut bad_layer = config.clone();
        bad_layer["layer_types"][0] = json!("sliding_attention");
        let err = Qwen4MoEConfig::from_hf_config_str(&bad_layer.to_string(), "qwen4").unwrap_err();
        assert!(err.to_string().contains("layer_types"), "{err}");
    }

    #[test]
    fn refuses_wrong_tensor_shape_and_unsupported_option() {
        let mut model = SyntheticQwen4MoEModel::generate(Qwen4MoEConfig::synthetic_tiny(), 23);
        let name = "model.language_model.layers.3.self_attn.q_norm.weight";
        model
            .tensors
            .insert(name.into(), (vec![1, 64], vec![0.0; 64]));
        let compile = |opts: &CompileLlmOptions| {
            compile_qwen4_moe_to_n40pack_calibrated(&model, opts, None, None)
        };
        let err = compile(&CompileLlmOptions::default()).unwrap_err();
        assert!(err.to_string().contains(name), "{err}");

        let err = compile(&CompileLlmOptions {
            prefill_batch: 32,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--prefill-batch 0"), "{err}");

        let err = compile(&CompileLlmOptions {
            weight_method: WeightQuantMethod::SmoothQuant { alpha: 0.5 },
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("smoothquant"), "{err}");

        let err = compile(&CompileLlmOptions {
            decode_global4: true,
            core_mode: CoreMode::Single,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("--decode-global4"), "{err}");

        let err = compile(&CompileLlmOptions {
            bits: 6,
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("W6 requires 16-bit input activations"),
            "{err}"
        );

        let split_shared = CompileLlmOptions {
            fuse_qkv_mlp: true,
            bits_map: parse_bits_map(
                r#"{"rules": [{"layers": "*", "role": "shared_gate_proj", "bits": 8}]}"#,
                4,
            )
            .unwrap(),
            ..Default::default()
        };
        let err = compile(&split_shared).unwrap_err();
        assert!(err.to_string().contains("shared_gate_up_proj"), "{err}");

        let mut oob_expert_bits = Qwen4MoEExpertBitsMap::new();
        oob_expert_bits.insert(4, (vec![4; 8], vec![4; 8]));
        let err = validate_qwen4_moe_plan(
            &model,
            &CompileLlmOptions::default(),
            Some(&oob_expert_bits),
        )
        .err()
        .expect("out-of-model layer in expert_bits_map must be refused");
        assert!(err.to_string().contains("expert_bits_map layer 4"), "{err}");

        let mut beyond_max_layers = Qwen4MoEExpertBitsMap::new();
        beyond_max_layers.insert(2, (vec![4; 8], vec![4; 8]));
        let err = validate_qwen4_moe_plan(
            &model,
            &CompileLlmOptions {
                max_layers: Some(2),
                ..Default::default()
            },
            Some(&beyond_max_layers),
        )
        .err()
        .expect("layer >= max_layers in expert_bits_map must be refused");
        assert!(err.to_string().contains("expert_bits_map layer 2"), "{err}");
    }

    #[test]
    fn a16_requires_a_projection_in_the_selected_layers() {
        let mut cfg = Qwen4MoEConfig::synthetic_tiny();
        // Layers 0..3 are linear_attention; layer 3 is full_attention, the only one with q_proj.
        // ("o_proj" would also select the output projection of linear attention.)
        let mut opts = CompileLlmOptions {
            max_layers: Some(3),
            a16_projs: BTreeSet::from(["q_proj".to_string()]),
            ..Default::default()
        };
        assert!(!cfg.emits_any_a16(&opts));
        opts.max_layers = None;
        assert!(cfg.emits_any_a16(&opts));

        opts.a16_projs.clear();
        opts.o16_projs.insert("gdn_in_proj".into());
        assert!(!cfg.emits_any_a16(&opts));
        opts.fuse_qkv_mlp = true;
        assert!(cfg.emits_any_a16(&opts));

        opts.o16_projs = BTreeSet::from(["shared_gate_up_proj".to_string()]);
        assert!(cfg.emits_any_a16(&opts));
        cfg.shared_expert_intermediate_size = 0;
        assert!(!cfg.emits_any_a16(&opts));
    }

    #[test]
    fn lm_head_output_scale_uses_rotated_peak() {
        let mut cfg = Qwen4MoEConfig::synthetic_tiny();
        cfg.num_hidden_layers = 1;
        cfg.layer_types = vec!["linear_attention".to_string()];
        cfg.ple_layer_ids.clear();
        let mut model = SyntheticQwen4MoEModel::generate(cfg, 23);
        model
            .tensors
            .get_mut("model.language_model.layers.0.linear_attn.out_proj.weight")
            .unwrap()
            .1
            .fill(0.0);
        model
            .tensors
            .get_mut("model.language_model.layers.0.mlp.shared_expert.down_proj.weight")
            .unwrap()
            .1
            .fill(0.0);
        for e in 0..8 {
            model
                .tensors
                .get_mut(&format!(
                    "model.language_model.layers.0.mlp.experts.{e}.down_proj.weight"
                ))
                .unwrap()
                .1
                .fill(0.0);
        }
        let embed = &mut model
            .tensors
            .get_mut("model.language_model.embed_tokens.weight")
            .unwrap()
            .1;
        embed[..256].fill(0.0);
        embed[0] = 2.0;
        for name in [
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        ] {
            model.tensors.get_mut(name).unwrap().1.fill(0.0);
        }
        let head = &mut model.tensors.get_mut("lm_head.weight").unwrap().1;
        head.fill(0.0);
        head[0] = 1.0;

        let calib = calibrate_qwen4_moe_fp32_chunks_rot(&model, &[&[0]], None, false, 4).unwrap();
        // The unrotated logit equals the single nonzero input. A four-wide orthogonal
        // Hadamard spreads that input into four entries at half of its original magnitude.
        let expected = 2.5 / 127.0;
        assert_eq!(calib.out_scales["lm_head"], [expected]);

        let opts = CompileLlmOptions {
            bits: 6,
            lm_head_bits: 6,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: false,
            hadamard_max_block: 4,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        let head = N40File::parse(&reader.read_entry("lm_head.n40").unwrap()).unwrap();
        assert_eq!(head.bundles[0].inputs[0].logical_shape, [1, 1, 512]);
        let actual = head.bundles[0].outputs[0].scales[0];
        assert!((actual - 2.5 / 32_639.0).abs() < 1e-11, "{actual}");
    }

    #[test]
    fn unfused_gptq_uses_shared_inputs_and_refuses_bad_calibration() {
        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 2,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            ple_layer_ids: Vec::new(),
            num_experts: 2,
            num_experts_per_tok: 2,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let model = SyntheticQwen4MoEModel::generate(cfg, 71);
        let tokens = [2, 7, 13, 29, 53, 97, 163, 251];
        let mut calib =
            calibrate_qwen4_moe_fp32_chunks_rot(&model, &[&tokens], None, true, 0).unwrap();

        let shared_keys = [
            "layer_00_gdn_z_proj",
            "layer_00_shared_up_proj",
            "layer_01_k_proj",
            "layer_01_v_proj",
        ];
        assert!(
            shared_keys
                .iter()
                .all(|&key| !calib.calib_inputs.contains_key(key))
        );

        let mut opts = CompileLlmOptions::default();
        let (mse, _) =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap();
        opts.weight_method = WeightQuantMethod::Gptq {
            damp_percent: 0.01,
            actorder: true,
            block_size: 256,
        };
        let (gptq, _) =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap();
        let weights = |pack: &[u8], key: &str| {
            let reader = N40PackReader::parse(pack).unwrap();
            let n40 = N40File::parse(&reader.read_entry(&format!("{key}.n40")).unwrap()).unwrap();
            n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Weights)
                .unwrap()
                .data
                .clone()
        };
        for key in shared_keys {
            assert_ne!(weights(&mse, key), weights(&gptq, key), "{key}");
        }

        let inputs = calib.calib_inputs.get_mut("layer_01_q_proj").unwrap();
        inputs[0].pop();
        let err =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected calibration rows with 256 channels"),
            "{err}"
        );
        calib.calib_inputs.get_mut("layer_01_q_proj").unwrap()[0].push(f32::NAN);
        let err =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected finite calibration activations"),
            "{err}"
        );

        // Large finite rows make the inverse Hessian pivot fall below the factorization threshold.
        for row in calib.calib_inputs.get_mut("layer_01_q_proj").unwrap() {
            row.fill(0.0);
            row[0] = 1e8;
        }
        compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap();

        calib.calib_inputs.remove("layer_01_q_proj");
        let err =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap_err();
        assert!(
            err.to_string()
                .contains("GPTQ requires calibration activations"),
            "{err}"
        );
    }

    #[test]
    fn gptq_distinguishes_unrouted_expert_from_missing_calibration() {
        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 1,
            layer_types: vec!["linear_attention".into()],
            ple_layer_ids: Vec::new(),
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let mut model = SyntheticQwen4MoEModel::generate(cfg, 23);
        model
            .tensors
            .get_mut("model.language_model.layers.0.linear_attn.out_proj.weight")
            .unwrap()
            .1
            .fill(0.0);
        for name in [
            "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        ] {
            model.tensors.get_mut(name).unwrap().1.fill(0.0);
        }
        let embed = &mut model
            .tensors
            .get_mut("model.language_model.embed_tokens.weight")
            .unwrap()
            .1;
        for row in embed.as_chunks_mut::<256>().0 {
            row.fill(0.0);
            row[0] = 1.0;
        }
        let router = &mut model
            .tensors
            .get_mut("model.language_model.layers.0.mlp.gate.weight")
            .unwrap()
            .1;
        router.fill(0.0);
        router[0] = 10.0;
        router[256] = -10.0;

        let mut calib =
            calibrate_qwen4_moe_fp32_chunks_rot(&model, &[&[2, 7, 13, 29]], None, true, 0).unwrap();
        let unrouted = "layer_00_moe_e001_gate_up";
        assert!(calib.calib_inputs[unrouted].is_empty());

        let opts = CompileLlmOptions {
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            ..Default::default()
        };
        let methods = |calib: &LlamaCalibData| {
            let (pack, _) =
                compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(calib), None).unwrap();
            let reader = N40PackReader::parse(&pack).unwrap();
            reader
                .manifest
                .xylo_ext
                .xylo_quant
                .unwrap()
                .layers
                .into_iter()
                .filter(|layer| layer.name.starts_with("layer_00_moe_"))
                .map(|layer| layer.method)
                .collect::<Vec<_>>()
        };
        assert_eq!(methods(&calib), [QuantMethodTag::Mixed; 2]);
        for proj in ["gate_up", "down"] {
            let key = format!("layer_00_moe_e000_{proj}");
            calib.calib_inputs.get_mut(&key).unwrap().clear();
            calib.out_scales.remove(&key);
        }
        assert_eq!(methods(&calib), [QuantMethodTag::Mse; 2]);
        calib.calib_inputs.remove(unrouted);
        let err =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, Some(&calib), None).unwrap_err();
        assert!(err.to_string().contains(unrouted), "{err}");
    }

    #[test]
    fn host_mhc_gdn_attention_and_router_match_fixed_reference() {
        let log3 = n40c_quant::PortableMath::p_ln(3.0_f32);

        // 1. SoftmaxTopK router (normalized and unnormalized).
        let routed = route_softmax_topk_f32(&[1.0], &[0.0, log3, -log3], 3, 2, true);
        assert_eq!([routed[0].0, routed[1].0], [1, 0]);
        assert!((routed[0].1 - 0.75).abs() < 1e-6);
        assert!((routed[1].1 - 0.25).abs() < 1e-6);
        let unnorm = route_softmax_topk_f32(&[1.0], &[0.0, log3, -log3], 3, 2, false);
        assert!((unnorm[0].1 - 9.0 / 13.0).abs() < 1e-6);
        assert!((unnorm[1].1 - 3.0 / 13.0).abs() < 1e-6);

        // 2. mHC route_one + inject_one.
        let hc = HcWeights {
            norm_gamma: vec![1.0, 2.0, 2.0, 1.0],
            w_down: vec![0.0; 4],
            w_up: vec![0.0; 4],
            block_inject: Some(vec![0.0, 0.0, 0.0, 0.0, 2.0 * log3, 0.0, 0.0, 0.0]),
        };
        let mut hyper = vec![3.0, 3.0, 4.0, -4.0];
        let (mixed, inject) = hc.route_one(&hyper, 2, 2, 1, 0.0);
        let inject = inject.unwrap();
        assert!((mixed[0] - 0.75).abs() < 1e-6);
        assert!((mixed[1] - 0.25).abs() < 1e-6);
        assert!((inject[0] - 1.0).abs() < 1e-6);
        assert!((inject[1] - 1.5).abs() < 1e-6);
        HcWeights::inject_one(&mut hyper, &[2.0, -4.0], &inject, 2, 2);
        for (a, b) in hyper.iter().zip([5.0, -1.0, 7.0, -10.0]) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }

        // 3. GDN sigmoid gate vs silu gate (1 head, dk=dv=1, conv_k=1).
        let qkv = [vec![1.0, 1.0, 1.0]];
        let z = [vec![log3]];
        let ab = [vec![0.0]];
        let gdn_sig = qwen4_gdn_chunk_f32(
            &qkv,
            &z,
            &ab,
            &ab,
            &[1.0, 1.0, 1.0],
            &[0.0],
            &[0.0],
            &[1.0],
            1,
            1,
            1,
            1,
            1,
            0.0,
            true,
        );
        let gdn_silu = qwen4_gdn_chunk_f32(
            &qkv,
            &z,
            &ab,
            &ab,
            &[1.0, 1.0, 1.0],
            &[0.0],
            &[0.0],
            &[1.0],
            1,
            1,
            1,
            1,
            1,
            0.0,
            false,
        );
        assert!((gdn_sig[0][0] - 0.75).abs() < 1e-6, "{gdn_sig:?}");
        assert!((gdn_silu[0][0] - log3 * 0.75).abs() < 1e-6, "{gdn_silu:?}");

        // 4. Partial RoPE + sigmoid-gated full attention.
        let mut rope_vec = [1.0f32, 0.0, 5.0, 7.0];
        partial_rope_inplace(&mut rope_vec, 4, 2, 1, 10_000.0);
        assert!((rope_vec[0] - n40c_quant::PortableMath::p_cos(1.0f32)).abs() < 1e-6);
        assert!((rope_vec[1] - n40c_quant::PortableMath::p_sin(1.0f32)).abs() < 1e-6);
        assert_eq!(&rope_vec[2..4], &[5.0, 7.0]);

        let cfg = Qwen4MoEConfig {
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            partial_rotary_factor: 0.5,
            attn_output_gate: true,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let qs = [vec![1.0, 0.0, 0.0, 0.0, 0.0, log3, -log3, 0.0]];
        let ks = [vec![1.0, 0.0, 0.0, 0.0]];
        let vs = [vec![2.0, 4.0, 8.0, -6.0]];
        let attn = full_attention_chunks(&cfg, &[1], [&qs, &ks, &vs], [None, None]);
        for (a, b) in attn[0].iter().zip([1.0, 3.0, 2.0, -3.0]) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
    }

    #[test]
    fn qwen4_ngram_hash_and_int2_ple_roundtrip() {
        let eos = 248_044usize;
        let mults: [i64; 3] = [
            -7_046_029_254_386_353_131,
            2_862_933_555_777_941_757,
            3_037_000_493,
        ];
        let vsizes: [i64; 16] = [
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_291, 10_000_303,
        ];
        let mut offs = [0i64; 16];
        let mut acc = 0i64;
        for i in 0..16 {
            offs[i] = acc;
            acc += vsizes[i];
        }

        let seq = [15usize, 42, 999, eos, 7, 12345, 7];
        let (batch_ids, batch_ctx) =
            qwen4_ngram_row_ids(&seq, &mults, &vsizes, &offs, eos, 3, 8, None);
        assert_eq!(batch_ids.len(), seq.len());
        assert_eq!(batch_ctx, vec![12345, 7]);

        let mut step_ctx: Option<Vec<i64>> = None;
        for (pos, &tok) in seq.iter().enumerate() {
            let (one, next) = qwen4_ngram_row_ids(
                &[tok],
                &mults,
                &vsizes,
                &offs,
                eos,
                3,
                8,
                step_ctx.as_deref(),
            );
            assert_eq!(one[0], batch_ids[pos], "mismatch at pos {pos}");
            for (h_idx, &rid) in one[0].iter().enumerate() {
                assert!(
                    (rid as i64) >= offs[h_idx] && (rid as i64) < offs[h_idx] + vsizes[h_idx],
                    "row_id out of head {h_idx} range"
                );
            }
            step_ctx = Some(next);
        }
        assert_eq!(step_ctx.unwrap(), batch_ctx);
        let (fresh_7, _) = qwen4_ngram_row_ids(&[7], &mults, &vsizes, &offs, eos, 3, 8, None);
        assert_eq!(batch_ids[4], fresh_7[0]);

        let row_dim = 128usize;
        let num_rows = 8usize;
        assert_eq!(ple_int2_row_bytes(row_dim), 40);
        let mut orig = vec![0.0f32; num_rows * row_dim];
        for (i, v) in orig.iter_mut().enumerate() {
            let r = i / row_dim;
            let c = i % row_dim;
            *v = if r == 0 {
                let lvl = match c % 4 {
                    0 => -1.5,
                    1 => -0.5,
                    2 => 0.5,
                    _ => 1.5,
                };
                lvl * 0.25
            } else {
                (((i * 37 + 11) % 97) as f32 - 48.0) * 0.015
            };
        }
        let packed = pack_ple_int2_b32_sym(&orig, num_rows, row_dim).unwrap();
        assert_eq!(packed.len(), num_rows * 40);
        let sidecar = encode_ple_int2_sidecar_bytes(num_rows as u64, row_dim, &packed);
        assert_eq!(sidecar.len(), PLE_INT2_SIDECAR_HEADER_BYTES + num_rows * 40);

        let gathered = gather_ple_int2_rows_from_bytes(
            &sidecar,
            &(0..num_rows).collect::<Vec<_>>(),
            num_rows as u64,
            row_dim,
        )
        .unwrap();
        let max_err_row0 = orig[..row_dim]
            .iter()
            .zip(gathered[..row_dim].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_row0 < 1e-4, "row 0 max_err={max_err_row0}");
        let cos = cosine_f32(&orig, &gathered);
        assert!(cos > 0.93, "INT2-b32 PLE cosine too low: {cos:.5}");
    }

    fn build_tiny_external_ple_pack(
        tag: &str,
    ) -> (SyntheticQwen4MoEModel, Vec<u8>, PathBuf, u64, usize) {
        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 1,
            layer_types: vec!["linear_attention".into()],
            ple_layer_ids: vec![1],
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let row_dim = cfg.ple_row_dim();
        let model = SyntheticQwen4MoEModel::generate(cfg, 0x041E);
        let total_rows = model.ple_table_total_rows(0).unwrap();
        let ple_path =
            std::env::temp_dir().join(format!("n40c-qwen4-ple-{tag}-{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&ple_path);
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Single,
            fuse_qkv_mlp: true,
            n40_version: 7,
            ..Default::default()
        };
        let (pack, _) =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, None, Some(&ple_path)).unwrap();
        // Sanity check: the emitted sidecar evaluates cleanly before tests corrupt it.
        eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&[2, 7]], Some(&ple_path)).unwrap();
        (model, pack, ple_path, total_rows, row_dim)
    }

    #[test]
    fn ple_sidecar_refuses_missing_header() {
        let (model, pack, ple_path, total_rows, row_dim) =
            build_tiny_external_ple_pack("missing-hdr");
        let row_bytes = ple_int2_row_bytes(row_dim);

        // Truncated file shorter than the 64-byte header.
        let short = vec![0u8; 16];
        let err = gather_ple_int2_rows_from_bytes(&short, &[0], total_rows, row_dim).unwrap_err();
        assert!(err.to_string().contains("Q4PLE2B0"), "{err}");

        // Headerless raw INT2 bytes of full payload length (must not fall back to raw decoding).
        let raw_headerless = vec![0u8; (total_rows as usize) * row_bytes];
        let err = gather_ple_int2_rows_from_bytes(&raw_headerless, &[0], total_rows, row_dim)
            .unwrap_err();
        assert!(err.to_string().contains("Q4PLE2B0"), "{err}");

        std::fs::write(&ple_path, &raw_headerless).unwrap();
        let err =
            eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&[2, 7]], Some(&ple_path)).unwrap_err();
        assert!(err.to_string().contains("Q4PLE2B0"), "{err}");
        let _ = std::fs::remove_file(&ple_path);
    }

    #[test]
    fn ple_sidecar_refuses_other_format() {
        let (model, pack, ple_path, total_rows, row_dim) =
            build_tiny_external_ple_pack("other-fmt");
        let row_bytes = ple_int2_row_bytes(row_dim);

        // Another sidecar magic (e.g. an INT4-b32 PLE file like qwen4_ple_int4_b32.bin).
        let int4_row_bytes = row_dim / 2 + (row_dim / 32) * 2;
        let mut int4_hdr = encode_ple_int2_sidecar_header(total_rows, row_dim);
        int4_hdr[0..8].copy_from_slice(b"Q4PLE4B0");
        int4_hdr[24..28].copy_from_slice(&(int4_row_bytes as u32).to_le_bytes());
        let mut int4_file = Vec::with_capacity(
            PLE_INT2_SIDECAR_HEADER_BYTES + (total_rows as usize) * int4_row_bytes,
        );
        int4_file.extend_from_slice(&int4_hdr);
        int4_file.resize(
            PLE_INT2_SIDECAR_HEADER_BYTES + (total_rows as usize) * int4_row_bytes,
            0,
        );
        let err =
            gather_ple_int2_rows_from_bytes(&int4_file, &[0], total_rows, row_dim).unwrap_err();
        assert!(err.to_string().contains("Q4PLE2B0"), "{err}");

        std::fs::write(&ple_path, &int4_file).unwrap();
        let err =
            eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&[2, 7]], Some(&ple_path)).unwrap_err();
        assert!(err.to_string().contains("Q4PLE2B0"), "{err}");

        // Valid Q4PLE2B0 magic but unsupported version, row_dim, or row_bytes.
        let zero_body = vec![0u8; (total_rows as usize) * row_bytes];
        let mut bad_ver = encode_ple_int2_sidecar_bytes(total_rows, row_dim, &zero_body);
        bad_ver[8..12].copy_from_slice(&(PLE_INT2_SIDECAR_VERSION + 1).to_le_bytes());
        let err = gather_ple_int2_rows_from_bytes(&bad_ver, &[0], total_rows, row_dim).unwrap_err();
        assert!(
            err.to_string().contains("unsupported PLE sidecar format"),
            "{err}"
        );

        let mut bad_dim = encode_ple_int2_sidecar_bytes(total_rows, row_dim, &zero_body);
        bad_dim[12..16].copy_from_slice(&((row_dim + 32) as u32).to_le_bytes());
        let err = gather_ple_int2_rows_from_bytes(&bad_dim, &[0], total_rows, row_dim).unwrap_err();
        assert!(
            err.to_string().contains("unsupported PLE sidecar format"),
            "{err}"
        );

        let mut bad_row_bytes = encode_ple_int2_sidecar_bytes(total_rows, row_dim, &zero_body);
        bad_row_bytes[24..28].copy_from_slice(&(int4_row_bytes as u32).to_le_bytes());
        let err =
            gather_ple_int2_rows_from_bytes(&bad_row_bytes, &[0], total_rows, row_dim).unwrap_err();
        assert!(
            err.to_string().contains("unsupported PLE sidecar format"),
            "{err}"
        );
        let _ = std::fs::remove_file(&ple_path);
    }

    #[test]
    fn ple_sidecar_refuses_wrong_row_count() {
        let (model, pack, ple_path, total_rows, row_dim) =
            build_tiny_external_ple_pack("wrong-rows");
        let row_bytes = ple_int2_row_bytes(row_dim);
        let wrong_rows = total_rows - 1;
        let wrong_body = vec![0u8; (wrong_rows as usize) * row_bytes];

        // Internally self-consistent Q4PLE2B0 file whose row count disagrees with pmeta.total_rows.
        let wrong_count_file = encode_ple_int2_sidecar_bytes(wrong_rows, row_dim, &wrong_body);
        let err = gather_ple_int2_rows_from_bytes(&wrong_count_file, &[0], total_rows, row_dim)
            .unwrap_err();
        assert!(err.to_string().contains("row count"), "{err}");

        std::fs::write(&ple_path, &wrong_count_file).unwrap();
        let err =
            eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&[2, 7]], Some(&ple_path)).unwrap_err();
        assert!(err.to_string().contains("row count"), "{err}");

        // Matching header row count but truncated payload.
        let truncated_body = encode_ple_int2_sidecar_bytes(total_rows, row_dim, &wrong_body);
        let err = gather_ple_int2_rows_from_bytes(&truncated_body, &[0], total_rows, row_dim)
            .unwrap_err();
        assert!(err.to_string().contains("payload len"), "{err}");
        let _ = std::fs::remove_file(&ple_path);
    }

    #[test]
    fn qwen4_moe_calibrate_compile_heterogeneous_w4_w2_and_eval_matches_fp32() {
        let cfg = Qwen4MoEConfig::synthetic_tiny();
        let model = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x0435_A3B0);
        let tokens = [3usize, 11, 29, 47, 71, 103];
        let calib =
            calibrate_qwen4_moe_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        let mut expert_bits = Qwen4MoEExpertBitsMap::new();
        for l in 0..cfg.num_hidden_layers {
            let gu_bits = vec![4, 4, 4, 4, 2, 2, 2, 2];
            let dn_bits = vec![4; cfg.num_experts];
            expert_bits.insert(l, (gu_bits, dn_bits));
        }

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            hadamard_max_block: 64,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, summary) = compile_qwen4_moe_to_n40pack_with_expert_bits(
            &model,
            &opts,
            Some(&calib),
            Some(&expert_bits),
            None,
        )
        .unwrap();
        assert_eq!(summary.layers_compiled, 4);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Qwen4MoE);
        assert_eq!(arch.num_experts, Some(8));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        for req in [
            "layer_00_attn_hc_norm",
            "layer_00_attn_hc_w_down",
            "layer_00_attn_hc_w_up",
            "layer_00_attn_hc_block_inject",
            "layer_00_gdn_in_proj.n40",
            "layer_00_gdn_out_proj.n40",
            "layer_00_gdn_norm",
            "layer_01_ple_meta.json",
            "layer_01_ple_ngram_int2",
            "layer_01_ple_key_proj",
            "layer_01_ple_value_proj",
            "layer_01_ple_conv1d",
            "layer_03_qkv_proj.n40",
            "layer_03_q_norm",
            "layer_03_k_norm",
            "layer_03_o_proj.n40",
            "layer_00_shared_expert_gate",
            "layer_00_shared_gate_up_proj.n40",
            "layer_00_shared_down_proj.n40",
            "layer_00_moe_meta.json",
            "layer_00_moe_router_w",
            "layer_00_moe_gate_up_g0_tmpl.n40",
            "layer_00_moe_gate_up_g1_tmpl.n40",
            "layer_00_moe_down_g0_tmpl.n40",
            "final_hc_mixer_norm",
            "final_hc_mixer_w_down",
            "final_hc_mixer_w_up",
            "lm_head.n40",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected Qwen4-MoE pack entry '{req}'"
            );
        }

        let meta_raw = reader.read_entry("layer_00_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "softmax_top_k");
        assert!(meta.norm_topk_prob);
        assert_eq!(meta.up_bank.groups.len(), 2);
        assert_eq!(meta.up_bank.groups[0].bits, 4);
        assert_eq!(meta.up_bank.groups[0].expert_ids, vec![0, 1, 2, 3]);
        assert_eq!(meta.up_bank.groups[1].bits, 2);
        assert_eq!(meta.up_bank.groups[1].expert_ids, vec![4, 5, 6, 7]);
        assert_eq!(meta.down_bank.groups.len(), 1);
        assert_eq!(meta.down_bank.groups[0].bits, 4);

        let eval = eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&tokens], None).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.95,
            "Qwen4-MoE heterogeneous W4/W2 eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.20,
            "Qwen4-MoE heterogeneous W4/W2 eval KL too high: {:.6}",
            eval.mean_kl_div
        );
        assert!(
            eval.top1_matches >= tokens.len() / 2,
            "Qwen4-MoE top1_matches {}/{} too low",
            eval.top1_matches,
            eval.tokens_checked
        );

        // Removing a required PLE entry must fail evaluation loudly.
        let mut missing_ple = N40PackBuilder::new(&reader.manifest.bundle_name)
            .with_xylo_ext(reader.manifest.xylo_ext.clone());
        for feature in &reader.manifest.required_features {
            missing_ple.require_feature(feature);
        }
        for entry in &reader.manifest.entries {
            if entry.name != "layer_01_ple_meta.json" {
                missing_ple
                    .add_entry(
                        &entry.name,
                        entry.kind,
                        &reader.read_entry(&entry.name).unwrap(),
                        entry.dtype,
                        entry.shape.clone(),
                        Some(entry.compression),
                        entry.npu_ddr_addr,
                    )
                    .unwrap();
            }
        }
        let broken = missing_ple.build_bytes().unwrap();
        let err = eval_qwen4_moe_n40pack_chunks(&model, &broken, &[&tokens], None).unwrap_err();
        assert!(err.to_string().contains("layer_01_ple_meta.json"), "{err}");
    }

    #[test]
    fn safetensors_dir_and_w6_heterogeneous_expert_slabs_match_runtime_layout() {
        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 2,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            ple_layer_ids: vec![2],
            num_experts: 4,
            num_experts_per_tok: 2,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let mut model = SyntheticQwen4MoEModel::generate(cfg, 0x0406);
        for e in 0..2 {
            let w = &mut model
                .tensors
                .get_mut(&format!(
                    "model.language_model.layers.0.mlp.experts.{e}.down_proj.weight"
                ))
                .unwrap()
                .1;
            w.fill(0.0);
            if e == 0 {
                w[..2].copy_from_slice(&[1.0, -1.0]);
            }
        }

        let dir = std::env::temp_dir().join(format!("n40c-qwen4-layout-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = serde_json::to_vec(&model.config).unwrap();
        std::fs::write(dir.join("config.json"), &config).unwrap();

        let mut header = BTreeMap::new();
        let mut payload = Vec::new();
        for (name, (shape, data)) in &model.tensors {
            let start = payload.len();
            let bytes = f32_slice_to_le_bytes(data);
            payload.extend_from_slice(&bytes);
            header.insert(
                name.clone(),
                json!({"shape": shape, "dtype": "F32", "data_offsets": [start, payload.len()]}),
            );
        }
        for (name, (shape, data)) in &model.i64_tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.clone(),
                json!({"shape": shape, "dtype": "I64", "data_offsets": [start, payload.len()]}),
            );
        }
        let (ple_rows, ple_vals) = &model.ple_table[&1];
        let start = payload.len();
        payload.extend_from_slice(&f32_slice_to_le_bytes(ple_vals));
        header.insert(
            "model.language_model.layers.1.ple.ple_embedding.embedding.weight".to_string(),
            json!({
                "shape": [*ple_rows, model.config.ple_row_dim()],
                "dtype": "F32",
                "data_offsets": [start, payload.len()]
            }),
        );

        let mut header_bytes = serde_json::to_vec(&header).unwrap();
        header_bytes.resize(header_bytes.len().next_multiple_of(8), b' ');
        let mut file = BufWriter::new(File::create(dir.join("model.safetensors")).unwrap());
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
        file.flush().unwrap();

        assert!(is_qwen4_moe_config_json(&dir.join("config.json")));
        let src = Qwen4MoESafetensorsDir::open(&dir).unwrap();
        assert!(src.config().attn_output_gate);

        let mut expert_bits = Qwen4MoEExpertBitsMap::new();
        expert_bits.insert(0, (vec![8, 8, 8, 8], vec![6, 6, 4, 4]));
        expert_bits.insert(1, (vec![8, 8, 8, 8], vec![4, 4, 4, 4]));
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 6,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let tokens = [2, 7, 13, 29, 53, 97];
        let calib = calibrate_qwen4_moe_fp32_chunks_rot(&src, &[&tokens], None, false, 0).unwrap();
        let (pack, _) = compile_qwen4_moe_to_n40pack_with_expert_bits(
            &src,
            &opts,
            Some(&calib),
            Some(&expert_bits),
            None,
        )
        .unwrap();
        for count in [1, 4] {
            let jobs = std::num::NonZeroUsize::new(count).unwrap();
            let parallel = CompileLlmOptions {
                projection_jobs: Some(jobs),
                ..opts.clone()
            };
            let (compiled, _) = crate::with_projection_pool(jobs, || {
                compile_qwen4_moe_to_n40pack_with_expert_bits(
                    &src,
                    &parallel,
                    Some(&calib),
                    Some(&expert_bits),
                    None,
                )
            })
            .unwrap()
            .unwrap();
            assert_eq!(pack, compiled, "{count} jobs");
        }
        let eval = eval_qwen4_moe_n40pack_chunks(&src, &pack, &[&tokens], None).unwrap();
        assert_eq!(eval.tokens_checked, tokens.len());
        assert!(eval.mean_logit_cosine > 0.98, "{eval:?}");
        assert!(eval.mean_kl_div < 0.10, "{eval:?}");
        let _ = std::fs::remove_dir_all(&dir);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let tensor = |name: &str, dtype, shape: &[u64]| {
            let entry = reader.manifest.find_entry(name).unwrap();
            assert_eq!(entry.kind, EntryKind::HostTensor, "{name}");
            assert_eq!(entry.dtype, Some(dtype), "{name}");
            assert_eq!(entry.shape, shape, "{name}");
            assert_eq!(entry.compression, CompressionKind::None, "{name}");
            reader.read_entry(name).unwrap()
        };
        assert_eq!(reader.read_entry("config.json").unwrap(), config);

        let head = N40File::parse(&reader.read_entry("lm_head.n40").unwrap()).unwrap();
        assert_eq!(head.bundles[0].inputs[0].logical_shape, [1, 1, 512]);
        assert_eq!(head.bundles[0].outputs[0].logical_shape, [1, 1, 256]);
        tensor("embed_tokens", HostTensorDtype::Q8, &[256, 256]);
        tensor("embed_tokens_scales", HostTensorDtype::Fp32, &[256]);
        tensor("layer_00_moe_router_w", HostTensorDtype::Fp32, &[4, 256]);

        // The runtime addresses each expert as a slot in the banks used by its template.
        let group =
            |bank_tag: &str, g_idx: usize, k: u32, n: u32, bits: u8, expert_ids: &[usize]| {
                let slots = expert_ids.len();
                let stem = format!("layer_00_moe_{bank_tag}_g{g_idx}");
                let template = format!("{stem}_tmpl.n40");
                let tmpl_name = format!("{stem}_tmpl");
                let n40 = N40File::parse(&reader.read_entry(&template).unwrap()).unwrap();
                let bundle = &n40.bundles[0];
                let expert_one = (slots >= 2).then(|| {
                    let eid = expert_ids[1];
                    let (gw, uw, dw) = model.read_expert_weights(0, eid).unwrap();
                    let w = if bank_tag == "gate_up" {
                        let mut gu = Vec::with_capacity(gw.len() + uw.len());
                        gu.extend_from_slice(&gw);
                        gu.extend_from_slice(&uw);
                        gu
                    } else {
                        dw
                    };
                    let qw = quantize_per_channel_minmax(&w, n as usize, k as usize, bits);
                    let w_rms = matrix_row_rms(&w, n as usize, k as usize);
                    let ckey = format!("layer_00_moe_e{eid:03}_{bank_tag}");
                    let out_scales = match calib
                        .out_scales
                        .get(&ckey)
                        .filter(|v| v.len() == n as usize)
                    {
                        Some(v) => v
                            .iter()
                            .map(|&scale| o16_out_step(scale, opts.o16_out_headroom))
                            .collect::<Vec<_>>(),
                        None => vec![o16_fallback_step(w_rms, opts.o16_out_headroom); n as usize],
                    };
                    compile_npu40_gemm(&Npu40GemmSpec {
                        name: &tmpl_name,
                        m: 1,
                        k: k as usize,
                        n: n as usize,
                        bits,
                        w_q: &qw.qdata,
                        w_scales: &qw.scales,
                        bias: None,
                        in_scale: projection_input_scale(bits, 16),
                        out_scale: out_scales[0],
                        out_scales: Some(&out_scales),
                        n40_version: opts.n40_version,
                        core_mode: opts.core_mode,
                        knobs: opts
                            .knobs
                            .with_act_bits(16, 16)
                            .with_o16_headroom_log2(opts.o16_out_headroom.log2()),
                    })
                    .unwrap()
                });
                assert_eq!(
                    bundle.inputs[0].logical_shape[2],
                    if bits == 6 { 2 * k } else { k }
                );
                assert_eq!(bundle.outputs[0].logical_shape[2], n);
                let mut weights = [const { None }; 4];
                let mut weight_strides = [0usize; 4];
                for blob in bundle.blobs.iter().filter(|b| b.kind == BlobKind::Weights) {
                    let addr = blob.locs[0].npu_addr;
                    let bank = ((addr - NPU40_DRAM_BASE_ADDR) >> 32) as usize;
                    assert!(weights[bank].is_none());
                    let name = format!("{stem}_weg_b{bank}");
                    let stride = blob.data.len();
                    let slab = tensor(&name, HostTensorDtype::RawBytes, &[(slots * stride) as u64]);
                    assert_eq!(slab.len(), slots * stride);
                    assert_eq!(slab[..stride], blob.data);
                    if let Some(expert) = &expert_one {
                        let slot = expert.bundles[0]
                            .blobs
                            .iter()
                            .find(|b| {
                                b.kind == BlobKind::Weights
                                    && expert_weight_bank(b).unwrap() == bank
                            })
                            .unwrap();
                        assert_eq!(slab[stride..2 * stride], slot.data);
                    }
                    weights[bank] = Some(name);
                    weight_strides[bank] = stride;
                }
                assert_eq!(
                    weight_strides.iter().sum::<usize>(),
                    (k * n * u32::from(bits) / 8) as usize
                );
                let param_blob = bundle
                    .blobs
                    .iter()
                    .find(|b| b.kind == BlobKind::Params)
                    .unwrap();
                let param_stride = param_blob.data.len();
                let params = format!("{stem}_prm");
                let slab = tensor(
                    &params,
                    HostTensorDtype::RawBytes,
                    &[(slots * param_stride) as u64],
                );
                assert_eq!(slab.len(), slots * param_stride);
                assert_eq!(slab[..param_stride], param_blob.data);
                let scales = format!("{stem}_out_scales");
                let scales_raw = tensor(
                    &scales,
                    HostTensorDtype::Fp32,
                    &[(slots as u64) * u64::from(n)],
                );
                assert_eq!(scales_raw.len(), slots * 4 * n as usize);
                assert_eq!(
                    scales_raw[..4 * n as usize],
                    f32_slice_to_le_bytes(&bundle.outputs[0].scales)
                );
                if let Some(expert) = &expert_one {
                    let slot = &expert.bundles[0];
                    let slot_params = slot
                        .blobs
                        .iter()
                        .find(|b| b.kind == BlobKind::Params)
                        .unwrap();
                    assert_eq!(slab[param_stride..2 * param_stride], slot_params.data);
                    let scale_stride = 4 * n as usize;
                    assert_eq!(
                        scales_raw[scale_stride..2 * scale_stride],
                        f32_slice_to_le_bytes(&slot.outputs[0].scales)
                    );
                }
                let max_w_l2 = format!("{stem}_max_w_l2");
                let norms_raw = tensor(&max_w_l2, HostTensorDtype::Fp32, &[slots as u64]);
                let norms: Vec<f32> = norms_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                assert!(norms.iter().all(|x| x.is_finite() && *x > 0.0));
                if bits == 6 {
                    // Expert 0 has [1.0, -1.0, 0..], giving W6 codes [+29, -29] -> sqrt(2 * 29^2).
                    assert_eq!(norms[0], 1682.0f32.sqrt());
                    // Expert 1 is all zero -> clamped to 1.0 positive A16 guard.
                    assert_eq!(norms[1], 1.0);
                }
                json!({
                    "bits": bits,
                    "template_n40": template,
                    "expert_ids": expert_ids,
                    "weg_entries": weights,
                    "weg_per_expert_bytes": weight_strides,
                    "prm_entry": params,
                    "prm_per_expert_bytes": param_stride,
                    "out_scales_entry": scales,
                    "out_scales_per_expert": n,
                    "max_w_l2_entry": max_w_l2,
                })
            };

        let meta: serde_json::Value =
            serde_json::from_slice(&reader.read_entry("layer_00_moe_meta.json").unwrap()).unwrap();
        assert_eq!(
            meta,
            json!({
                "version": 1,
                "num_experts": 4,
                "top_k": 2,
                "moe_intermediate_size": 256,
                "shared_intermediate_size": 256,
                "routed_scaling_factor": 1.0,
                "norm_topk_prob": true,
                "scoring": "softmax_top_k",
                "activation": {"kind": "swi_glu"},
                "up_bank": {
                    "k": 256,
                    "n": 512,
                    "groups": [
                        group("gate_up", 0, 256, 512, 8, &[0, 1, 2, 3]),
                    ],
                },
                "down_bank": {
                    "k": 256,
                    "n": 256,
                    "groups": [
                        group("down", 0, 256, 256, 6, &[0, 1]),
                        group("down", 1, 256, 256, 4, &[2, 3]),
                    ],
                },
            })
        );
    }

    #[test]
    fn heterogeneous_expert_quant_meta_records_all_widths_and_non_zero_w6_planes() {
        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 2,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            ple_layer_ids: Vec::new(),
            num_experts: 4,
            num_experts_per_tok: 2,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let model = SyntheticQwen4MoEModel::generate(cfg, 0x0456);
        let tokens = [2, 7, 13, 29];
        let calib =
            calibrate_qwen4_moe_fp32_chunks_rot(&model, &[&tokens], None, false, 0).unwrap();

        let mut expert_bits = Qwen4MoEExpertBitsMap::new();
        // Layer 0 places W6 on non-zero experts (expert 2 for gate_up, expert 3 for down).
        expert_bits.insert(0, (vec![4, 2, 6, 4], vec![4, 4, 4, 6]));
        // Layer 1 mixes W4+W2 on gate_up (no W6) and keeps down homogeneous W4.
        expert_bits.insert(1, (vec![4, 2, 4, 2], vec![4, 4, 4, 4]));

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: true,
            n40_version: 8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, _) = compile_qwen4_moe_to_n40pack_with_expert_bits(
            &model,
            &opts,
            Some(&calib),
            Some(&expert_bits),
            None,
        )
        .unwrap();
        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        assert!(
            reader
                .manifest
                .required_features
                .iter()
                .any(|f| f == n40c_ext::FEATURE_W6_PLANES_V1)
        );
        let xq = reader
            .manifest
            .xylo_ext
            .xylo_quant
            .as_ref()
            .expect("xylo_quant");
        assert_eq!(xq.scheme, QuantScheme::MixedBit);

        let expected_w6 = Some(W6PlanesMeta {
            k: 256,
            factor: NPU40_W6_PLANE_FACTOR as u32,
            a16_code_max: NPU40_W6_A16_CODE_MAX as u32,
        });
        let find_q = |name: &str| {
            xq.layers
                .iter()
                .find(|l| l.name == name)
                .unwrap_or_else(|| panic!("missing LayerQuantMeta '{name}'"))
        };
        assert_eq!(find_q("layer_00_moe_gate_up_g0").weight_bits, 4);
        assert_eq!(find_q("layer_00_moe_gate_up_g0").w6_planes, None);
        assert_eq!(find_q("layer_00_moe_gate_up_g1").weight_bits, 2);
        assert_eq!(find_q("layer_00_moe_gate_up_g1").w6_planes, None);
        assert_eq!(find_q("layer_00_moe_gate_up_g2").weight_bits, 6);
        assert_eq!(find_q("layer_00_moe_gate_up_g2").w6_planes, expected_w6);

        assert_eq!(find_q("layer_00_moe_down_g0").weight_bits, 4);
        assert_eq!(find_q("layer_00_moe_down_g0").w6_planes, None);
        assert_eq!(find_q("layer_00_moe_down_g1").weight_bits, 6);
        assert_eq!(find_q("layer_00_moe_down_g1").w6_planes, expected_w6);

        assert_eq!(find_q("layer_01_moe_gate_up_g0").weight_bits, 4);
        assert_eq!(find_q("layer_01_moe_gate_up_g0").w6_planes, None);
        assert_eq!(find_q("layer_01_moe_gate_up_g1").weight_bits, 2);
        assert_eq!(find_q("layer_01_moe_gate_up_g1").w6_planes, None);
        assert_eq!(find_q("layer_01_moe_down_proj").weight_bits, 4);
        assert_eq!(find_q("layer_01_moe_down_proj").w6_planes, None);

        let eval = eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&tokens], None).unwrap();
        assert_eq!(eval.tokens_checked, tokens.len());
    }

    #[test]
    fn gptq_with_ready_codes_refuses_missing_inputs_before_layer_zero() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingQwen4Source {
            inner: SyntheticQwen4MoEModel,
            reads: AtomicUsize,
        }
        impl Qwen4MoEWeightSource for CountingQwen4Source {
            fn config(&self) -> &Qwen4MoEConfig {
                self.inner.config()
            }
            fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
                self.inner.tensor_shape(name)
            }
            fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_tensor_f32(name)
            }
            fn read_tensor_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>)> {
                self.inner.read_tensor_i64(name)
            }
            fn read_ple_ngram_rows_f32(&self, l: usize, row_ids: &[usize]) -> Result<Vec<f32>> {
                self.inner.read_ple_ngram_rows_f32(l, row_ids)
            }
            fn ple_table_total_rows(&self, l: usize) -> Result<u64> {
                self.inner.ple_table_total_rows(l)
            }
            fn pack_ple_table_int2(
                &self,
                l: usize,
                out_path: Option<&Path>,
            ) -> Result<(u64, Option<Vec<u8>>)> {
                self.inner.pack_ple_table_int2(l, out_path)
            }
        }

        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 2,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            ple_layer_ids: Vec::new(),
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let model = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x0466);
        let ready_dir =
            std::env::temp_dir().join(format!("n40c-qwen4-ready-gptq-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ready_dir);
        let static_dir = ready_dir.join("static");
        std::fs::create_dir_all(&static_dir).unwrap();

        let make_w8_blob = |oc: usize, ic: usize| -> Vec<u8> {
            let mut blob = vec![0u8; oc * ic + oc * 4];
            for r in 0..oc {
                blob[r * ic] = 1;
                blob[oc * ic + r * 4..oc * ic + (r + 1) * 4]
                    .copy_from_slice(&0.05f32.to_le_bytes());
            }
            blob
        };

        // Write valid W8 expert banks for layers 0 and 1.
        for l in 0..cfg.num_hidden_layers {
            for (bank_tag, oc, ic) in [
                ("gate_up", 2 * cfg.moe_intermediate_size, cfg.hidden_size),
                ("down", cfg.hidden_size, cfg.moe_intermediate_size),
            ] {
                let single = make_w8_blob(oc, ic);
                let mut q_all = Vec::with_capacity(single.len() * cfg.num_experts);
                let mut experts = Vec::with_capacity(cfg.num_experts);
                for eid in 0..cfg.num_experts {
                    experts.push(json!({"offset": (eid * single.len()) as u64, "bits": 8}));
                    q_all.extend_from_slice(&single);
                }
                let stem = format!("layer_{l:02}_{bank_tag}");
                std::fs::write(
                    ready_dir.join(format!("{stem}.json")),
                    serde_json::to_vec(&json!({"oc": oc, "ic": ic, "experts": experts})).unwrap(),
                )
                .unwrap();
                std::fs::write(ready_dir.join(format!("{stem}.q")), &q_all).unwrap();
            }
        }

        // Write valid W8 static files for every static projection EXCEPT lm_head (the last one).
        let write_static = |name: &str, oc: usize, ic: usize| {
            std::fs::write(
                static_dir.join(format!("{name}.json")),
                serde_json::to_vec(&json!({"oc": oc, "ic": ic, "bits": 8})).unwrap(),
            )
            .unwrap();
            std::fs::write(static_dir.join(format!("{name}.q")), make_w8_blob(oc, ic)).unwrap();
        };
        for spec in static_projection_specs(&cfg, cfg.num_hidden_layers, true) {
            if spec.proj_name != "lm_head" {
                write_static(&spec.proj_name, spec.oc, spec.ic);
            }
        }

        // Empty out_scales.bin (valid Q4OS header with 0 entries, empty calib_inputs).
        let mut os_buf = Vec::new();
        os_buf.extend_from_slice(&QWEN4_OUT_SCALES_MAGIC);
        os_buf.extend_from_slice(&1u32.to_le_bytes());
        os_buf.extend_from_slice(&0u32.to_le_bytes());
        std::fs::write(ready_dir.join("out_scales.bin"), &os_buf).unwrap();
        let ready_os = load_qwen4_ready_out_scales(&ready_dir).unwrap().unwrap();

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Single,
            fuse_qkv_mlp: true,
            n40_version: 7,
            ..Default::default()
        };

        let counting = CountingQwen4Source {
            inner: model,
            reads: AtomicUsize::new(0),
        };
        let plan = validate_qwen4_moe_plan(&counting, &opts, None).unwrap();
        assert!(!plan.ready_static_covers_all(Some(&ready_dir)));
        let err = plan
            .compile_with_ready_dir(Some(&ready_os), None, Some(&ready_dir))
            .unwrap_err();
        assert!(err.to_string().contains("static/lm_head.json"), "{err}");
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        let plan = validate_qwen4_moe_plan(&counting, &opts, None).unwrap();
        let err = plan
            .compile_with_ready_dir_strict(Some(&ready_os), None, Some(&ready_dir), false)
            .unwrap_err();
        assert!(
            err.to_string().contains("lm_head") && err.to_string().contains("GPTQ"),
            "{err}"
        );
        assert_eq!(
            counting.reads.load(Ordering::Relaxed),
            0,
            "missing static lm_head input must be refused before reading layer 0"
        );

        // Supplying calibration activations (merged with ready out_scales) allows lm_head GPTQ.
        let mut merged_calib =
            calibrate_qwen4_moe_fp32_chunks_rot(&counting.inner, &[&[2, 7, 13, 29]], None, true, 0)
                .unwrap();
        merged_calib.out_scales.extend(ready_os.out_scales.clone());
        let (_, sum) = validate_qwen4_moe_plan(&counting.inner, &opts, None)
            .unwrap()
            .compile_with_ready_dir_strict(Some(&merged_calib), None, Some(&ready_dir), false)
            .unwrap();
        assert_eq!(sum.layers_compiled, 2);

        // Once lm_head is also present in static/, empty calib_inputs succeeds without calibration.
        write_static("lm_head", cfg.vocab_size, cfg.hidden_size);
        let plan = validate_qwen4_moe_plan(&counting.inner, &opts, None).unwrap();
        assert!(plan.ready_static_covers_all(Some(&ready_dir)));
        let (_, sum) = plan
            .compile_with_ready_dir(Some(&ready_os), None, Some(&ready_dir))
            .unwrap();
        assert_eq!(sum.layers_compiled, 2);

        // Missing layer 1 expert bank must also be refused before reading layer 0.
        let l1_down_idx = ready_dir.join("layer_01_down.json");
        std::fs::remove_file(&l1_down_idx).unwrap();
        counting.reads.store(0, Ordering::Relaxed);
        let err = validate_qwen4_moe_plan(&counting, &opts, None)
            .unwrap()
            .compile_with_ready_dir(Some(&ready_os), None, Some(&ready_dir))
            .unwrap_err();
        assert!(err.to_string().contains("layer_01_down.json"), "{err}");
        assert_eq!(
            counting.reads.load(Ordering::Relaxed),
            0,
            "missing expert bank must be refused before reading layer 0"
        );

        std::fs::remove_file(static_dir.join("layer_00_gdn_in_proj.json")).unwrap();
        let fallback_opts = CompileLlmOptions {
            weight_method: WeightQuantMethod::MseClip,
            core_mode: CoreMode::Global8,
            n40_version: 8,
            a16_projs: BTreeSet::from(["gdn_in_proj".into(), "moe_down_proj".into()]),
            ..opts.clone()
        };
        let compile = |calib: &LlamaCalibData| {
            validate_qwen4_moe_plan(&counting, &fallback_opts, None)
                .unwrap()
                .compile_with_ready_dir_strict(Some(calib), None, Some(&ready_dir), false)
        };
        let mut partial = ready_os.clone();
        partial.out_scales.insert(
            "layer_00_gdn_qkv_proj".into(),
            vec![0.05; cfg.gdn_conv_dim()],
        );
        let err = compile(&partial).unwrap_err().to_string();
        assert!(
            err.contains("layer_00_gdn_in_proj") && err.contains("has no calibrated output scale"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        partial
            .out_scales
            .insert("layer_00_gdn_z_proj".into(), vec![0.05; cfg.gdn_val_dim()]);
        let err = compile(&partial).unwrap_err().to_string();
        assert!(
            err.contains("layer_01_down") && err.contains("complete the ready-code folder"),
            "{err}"
        );
        assert_eq!(counting.reads.load(Ordering::Relaxed), 0);

        write_static(
            "layer_00_gdn_in_proj",
            cfg.gdn_conv_dim() + cfg.gdn_val_dim(),
            cfg.hidden_size,
        );
        let prefix_opts = CompileLlmOptions {
            max_layers: Some(1),
            ..opts
        };
        let (_, sum) = validate_qwen4_moe_plan(&counting, &prefix_opts, None)
            .unwrap()
            .compile_with_ready_dir(Some(&ready_os), None, Some(&ready_dir))
            .unwrap();
        assert_eq!(sum.layers_compiled, 1);

        let _ = std::fs::remove_dir_all(&ready_dir);
    }

    #[test]
    fn qwen4_ready_codes_unpack_and_io_roundtrip() {
        let w2_vals: [i8; 8] = [-2, -1, 0, 1, 1, 0, -1, -2];
        let mut w2_raw = Vec::new();
        for ch in w2_vals.as_chunks::<4>().0 {
            let b = ((ch[0] + 2) as u8)
                | (((ch[1] + 2) as u8) << 2)
                | (((ch[2] + 2) as u8) << 4)
                | (((ch[3] + 2) as u8) << 6);
            w2_raw.push(b);
        }
        for s in [0.25f32, 0.5f32] {
            w2_raw.extend_from_slice(&s.to_le_bytes());
        }
        let (qw2, rms2) = unpack_ready_codes(&w2_raw, 2, 4, 2, "test_w2").unwrap();
        assert_eq!(qw2.qdata, w2_vals);
        assert_eq!(qw2.scales, vec![0.25, 0.5]);
        assert!(rms2 > 0.0);

        let w4_vals: [i8; 4] = [-8, 7, -1, 0];
        let mut w4_raw = vec![
            ((w4_vals[0] as u8) & 0x0f) | (((w4_vals[1] as u8) & 0x0f) << 4),
            ((w4_vals[2] as u8) & 0x0f) | (((w4_vals[3] as u8) & 0x0f) << 4),
        ];
        w4_raw.extend_from_slice(&0.125f32.to_le_bytes());
        let (qw4, _) = unpack_ready_codes(&w4_raw, 1, 4, 4, "test_w4").unwrap();
        assert_eq!(qw4.qdata, w4_vals);

        let mut bad_w6 = vec![30u8, 0, 0, 0];
        bad_w6.extend_from_slice(&0.1f32.to_le_bytes());
        assert!(unpack_ready_codes(&bad_w6, 1, 4, 6, "bad_w6").is_err());

        let tmp = std::env::temp_dir().join(format!("qwen4_ready_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mut os_buf = Vec::new();
        os_buf.extend_from_slice(&QWEN4_OUT_SCALES_MAGIC);
        os_buf.extend_from_slice(&1u32.to_le_bytes());
        os_buf.extend_from_slice(&1u32.to_le_bytes());
        let k = b"layer_00_moe_e000_gate_up";
        os_buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
        os_buf.extend_from_slice(k);
        os_buf.extend_from_slice(&2u32.to_le_bytes());
        os_buf.extend_from_slice(&0.01f32.to_le_bytes());
        os_buf.extend_from_slice(&0.02f32.to_le_bytes());
        std::fs::write(tmp.join("out_scales.bin"), &os_buf).unwrap();
        let cd = load_qwen4_ready_out_scales(&tmp).unwrap().unwrap();
        assert_eq!(cd.out_scales["layer_00_moe_e000_gate_up"], vec![0.01, 0.02]);

        std::fs::write(
            tmp.join("bit_plan.json"),
            r#"{"0": {"gate_up": [4, 2], "down": [4, 4]}}"#,
        )
        .unwrap();
        let bm = load_qwen4_ready_expert_bits(&tmp, 1, 2).unwrap().unwrap();
        assert_eq!(bm[&0], (vec![4, 2], vec![4, 4]));

        std::fs::write(
            tmp.join("bit_plan.json"),
            r#"{"0": {"gate_up": [4, 2], "down": [4, 4]}, "1": {"gate_up": [4, 4], "down": [4, 4]}}"#,
        )
        .unwrap();
        let err = load_qwen4_ready_expert_bits(&tmp, 1, 2).unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");
        let prefix = load_qwen4_ready_expert_bits_for_prefix(&tmp, 1, 2, 2)
            .unwrap()
            .unwrap();
        assert_eq!(prefix, bm);

        std::fs::write(
            tmp.join("bit_plan.json"),
            r#"{"0": {"gate_up": [4, 2], "down": [4, 4]}, "bad": {"gate_up": [4, 4], "down": [4, 4]}}"#,
        )
        .unwrap();
        let err = load_qwen4_ready_expert_bits(&tmp, 1, 2).unwrap_err();
        assert!(err.to_string().contains("invalid layer key"), "{err}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parses_real_qwen36_35b_a3b_config_fields() {
        let raw = r#"{
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "attention_bias": false,
                "attn_output_gate": true,
                "bos_token_id": 248044,
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "head_dim": 256,
                "hidden_act": "silu",
                "hidden_size": 2048,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "max_position_embeddings": 262144,
                "model_type": "qwen3_5_moe_text",
                "moe_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "shared_expert_intermediate_size": 512,
                "tie_word_embeddings": false,
                "vocab_size": 248320
            }
        }"#;
        let cfg = Qwen4MoEConfig::from_hf_config_str(raw, "Qwen/Qwen3.6-35B-A3B").unwrap();
        assert_eq!(cfg.model_type, "qwen3_5_moe_text");
        assert!(cfg.is_qwen35_moe());
        assert_eq!(cfg.arch_family(), ArchFamily::Qwen35MoE);
        assert_eq!(cfg.tensor_prefix, "model.language_model");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.max_position_embeddings, 262_144);
        assert_eq!(cfg.hc_count, None);
        assert_eq!(cfg.hc_lowrank, None);
        assert!(!cfg.has_hyper_connections());
        assert!(!cfg.has_ple());
        assert!(cfg.ple_layer_ids.is_empty());
        assert_eq!(cfg.ple_embed_dim, None);
        assert_eq!(cfg.ngram_size, None);
        assert_eq!(cfg.output_gate_type, None);
        assert!(!cfg.uses_sigmoid_gdn_gate());
        assert!(cfg.attn_output_gate);
        assert_eq!(cfg.rotary_dim(), 64);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
        assert_eq!(cfg.eos_token_ids, vec![248_044]);
        assert!(!cfg.is_ple_layer(1));

        // Flat text-only qwen3_5_moe config (no text_config wrapper).
        let flat = r#"{
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "model_type": "qwen3_5_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": 248320,
            "decoder_sparse_step": 1,
            "mlp_only_layers": []
        }"#;
        let flat_cfg = Qwen4MoEConfig::from_hf_config_str(flat, "Ornith-1.5-35B-A3B").unwrap();
        assert!(flat_cfg.is_qwen35_moe());
        assert_eq!(flat_cfg.arch_family(), ArchFamily::Qwen35MoE);
        assert_eq!(flat_cfg.tensor_prefix, "model");
        assert_eq!(flat_cfg.max_position_embeddings, 262_144);

        let tmp = std::env::temp_dir().join(format!("n40c-q36-cfg-{}.json", std::process::id()));
        std::fs::write(&tmp, raw).unwrap();
        assert!(is_qwen35_moe_config_json(&tmp));
        assert!(!is_qwen4_moe_config_json(&tmp));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn qwen36_moe_synthetic_compiles_with_exact_entries_and_eval_matches_fp32() {
        let cfg = Qwen4MoEConfig::synthetic_qwen35_tiny();
        let model = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x0360_A3B0);
        assert!(model.ple_table.is_empty());
        assert!(model.i64_tensors.is_empty());

        let tokens = [3usize, 11, 29, 47, 71, 103];
        let calib =
            calibrate_qwen4_moe_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        let mut expert_bits = Qwen4MoEExpertBitsMap::new();
        for l in 0..cfg.num_hidden_layers {
            let gu_bits = vec![4, 4, 4, 4, 2, 2, 2, 2];
            let dn_bits = vec![4; cfg.num_experts];
            expert_bits.insert(l, (gu_bits, dn_bits));
        }

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            hadamard_max_block: 64,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, summary) = compile_qwen4_moe_to_n40pack_with_expert_bits(
            &model,
            &opts,
            Some(&calib),
            Some(&expert_bits),
            None,
        )
        .unwrap();
        assert_eq!(summary.layers_compiled, 4);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Qwen35MoE);
        assert_eq!(
            serde_json::to_string(&arch.family).unwrap(),
            "\"Qwen35MoE\""
        );
        assert_eq!(arch.num_experts, Some(8));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        let mut expected_entries = vec![
            "embed_tokens".to_string(),
            "embed_tokens_scales".to_string(),
            "hadamard_max_block".to_string(),
        ];
        for l in 0..4usize {
            expected_entries.push(format!("layer_{l:02}_input_layernorm"));
            if l < 3 {
                expected_entries.extend([
                    format!("layer_{l:02}_gdn_in_proj.n40"),
                    format!("layer_{l:02}_gdn_in_proj_a"),
                    format!("layer_{l:02}_gdn_in_proj_b"),
                    format!("layer_{l:02}_gdn_conv1d"),
                    format!("layer_{l:02}_gdn_a_log"),
                    format!("layer_{l:02}_gdn_dt_bias"),
                    format!("layer_{l:02}_gdn_norm"),
                    format!("layer_{l:02}_gdn_out_proj.n40"),
                ]);
            } else {
                expected_entries.extend([
                    format!("layer_{l:02}_qkv_proj.n40"),
                    format!("layer_{l:02}_q_norm"),
                    format!("layer_{l:02}_k_norm"),
                    format!("layer_{l:02}_o_proj.n40"),
                ]);
            }
            expected_entries.extend([
                format!("layer_{l:02}_post_attention_layernorm"),
                format!("layer_{l:02}_moe_router_w"),
                format!("layer_{l:02}_shared_expert_gate"),
                format!("layer_{l:02}_shared_gate_up_proj.n40"),
                format!("layer_{l:02}_shared_down_proj.n40"),
            ]);
            for (bank, n_groups) in [("gate_up", 2usize), ("down", 1usize)] {
                for g in 0..n_groups {
                    expected_entries.extend([
                        format!("layer_{l:02}_moe_{bank}_g{g}_tmpl.n40"),
                        format!("layer_{l:02}_moe_{bank}_g{g}_weg_b0"),
                        format!("layer_{l:02}_moe_{bank}_g{g}_weg_b1"),
                        format!("layer_{l:02}_moe_{bank}_g{g}_weg_b2"),
                        format!("layer_{l:02}_moe_{bank}_g{g}_weg_b3"),
                        format!("layer_{l:02}_moe_{bank}_g{g}_prm"),
                        format!("layer_{l:02}_moe_{bank}_g{g}_out_scales"),
                        format!("layer_{l:02}_moe_{bank}_g{g}_max_w_l2"),
                    ]);
                }
            }
            expected_entries.push(format!("layer_{l:02}_moe_meta.json"));
        }
        expected_entries.extend([
            "final_norm".to_string(),
            "lm_head.n40".to_string(),
            "config.json".to_string(),
        ]);

        let actual_entries: Vec<String> = reader
            .manifest
            .entries
            .iter()
            .map(|e| e.name.clone())
            .collect();
        assert_eq!(actual_entries, expected_entries);

        let cfg_raw = reader.read_entry("config.json").unwrap();
        let cfg_val: Value = serde_json::from_slice(&cfg_raw).unwrap();
        for absent in [
            "hc_count",
            "hc_lowrank",
            "output_gate_type",
            "ple_layer_ids",
            "ple_embed_dim",
            "ple_conv_kernel_size",
            "ple_conv_dilation",
            "ngram_size",
            "heads_per_ngram",
            "split_ngram_parts",
        ] {
            assert!(
                cfg_val.get(absent).is_none(),
                "unexpected Qwen4-only config key '{absent}' in Qwen3.6 pack"
            );
        }

        let eval = eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&tokens], None).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.95,
            "Qwen3.6-MoE eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.20,
            "Qwen3.6-MoE eval KL too high: {:.6}",
            eval.mean_kl_div
        );
        assert!(
            eval.top1_matches >= tokens.len() / 2,
            "Qwen3.6-MoE top1_matches {}/{} too low",
            eval.top1_matches,
            eval.tokens_checked
        );
    }

    #[test]
    fn qwen4_refuses_missing_ple_table_and_preserves_qwen4_pack() {
        let cfg = Qwen4MoEConfig::synthetic_tiny();
        let mut model_no_ple = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x0435_A3B1);
        model_no_ple.ple_table.clear();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            n40_version: 8,
            allow_uncalibrated_a16: true,
            ..Default::default()
        };
        assert!(
            compile_qwen4_moe_to_n40pack_calibrated(&model_no_ple, &opts, None, None).is_err(),
            "Qwen4 must refuse to compile without its PLE table"
        );

        let model = SyntheticQwen4MoEModel::generate(cfg, 0x0435_A3B1);
        let (pack_a, _) =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, None, None).unwrap();
        let (pack_b, _) =
            compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, None, None).unwrap();
        assert_eq!(pack_a, pack_b);

        let reader = N40PackReader::parse(&pack_a).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Qwen4MoE);
        for absent in [
            "layer_00_input_layernorm",
            "layer_00_post_attention_layernorm",
            "final_norm",
        ] {
            assert!(
                reader.manifest.find_entry(absent).is_none(),
                "Qwen4 pack must not emit Qwen3.6 entry '{absent}'"
            );
        }
        assert!(
            reader
                .manifest
                .find_entry("layer_01_ple_meta.json")
                .is_some()
        );
        assert!(reader.manifest.find_entry("final_hc_mixer_norm").is_some());
    }

    #[test]
    fn qwen35_moe_config_refuses_unsupported_fields_and_overflow() {
        let base = serde_json::to_value(Qwen4MoEConfig::synthetic_qwen35_tiny()).unwrap();

        let mut with_silu = base.clone();
        with_silu["output_gate_type"] = json!("silu");
        let parsed = Qwen4MoEConfig::from_hf_config_str(&with_silu.to_string(), "qwen36").unwrap();
        assert!(!parsed.uses_sigmoid_gdn_gate());

        for (field, val, expect) in [
            ("hc_count", json!(4), "hyper-connections"),
            ("hc_lowrank", json!(256), "hyper-connections"),
            ("ple_layer_ids", json!([2]), "PLE"),
            ("ple_embed_dim", json!(512), "PLE"),
            ("output_gate_type", json!("sigmoid"), "output_gate_type"),
            ("model_type", json!("llama"), "model_type"),
            ("decoder_sparse_step", json!(2), "decoder_sparse_step"),
            ("mlp_only_layers", json!([0]), "mlp_only_layers"),
            ("vocab_size", json!(u64::from(u32::MAX) + 1), "u32"),
        ] {
            let mut bad = base.clone();
            bad[field] = val;
            let err = Qwen4MoEConfig::from_hf_config_str(&bad.to_string(), "qwen36").unwrap_err();
            assert!(
                err.to_string().contains(expect),
                "{field}: expected '{expect}' in '{err}'"
            );
        }

        // Dimensions that individually fit in u32 but overflow stacked expert element counts.
        let mut overflow = base.clone();
        overflow["hidden_size"] = json!(u32::MAX);
        overflow["moe_intermediate_size"] = json!(1u32 << 30);
        overflow["num_experts"] = json!(u32::MAX);
        let err = Qwen4MoEConfig::from_hf_config_str(&overflow.to_string(), "qwen36").unwrap_err();
        assert!(err.to_string().contains("overflows"), "{err}");

        let conflicting = json!({
            "model_type": "qwen4_moe",
            "text_config": base
        });
        let err =
            Qwen4MoEConfig::from_hf_config_str(&conflicting.to_string(), "conflict").unwrap_err();
        assert!(err.to_string().contains("conflicting"), "{err}");

        // Explicit zero hc_count or hc_lowrank on Qwen4 must be refused, not defaulted.
        let qwen4_base = serde_json::to_value(Qwen4MoEConfig::synthetic_tiny()).unwrap();
        for field in ["hc_count", "hc_lowrank"] {
            let mut bad = qwen4_base.clone();
            bad[field] = json!(0);
            let err = Qwen4MoEConfig::from_hf_config_str(&bad.to_string(), "qwen4").unwrap_err();
            assert!(err.to_string().contains("hc_count"), "{field}: {err}");
        }
    }

    #[test]
    fn qwen35_moe_refuses_bad_tensors_ple_flags_and_family_mismatch() {
        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 2,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen4MoEConfig::synthetic_qwen35_tiny()
        };
        let model = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x3501);
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            core_mode: CoreMode::Single,
            fuse_qkv_mlp: true,
            n40_version: 7,
            ..Default::default()
        };

        // Missing input_layernorm must be refused during plan validation.
        let mut missing_ln = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x3501);
        let in_ln_key = cfg.tkey("layers.0.input_layernorm.weight");
        missing_ln.tensors.remove(&in_ln_key);
        let err = validate_qwen4_moe_plan(&missing_ln, &opts, None)
            .err()
            .expect("missing input_layernorm must fail");
        assert!(err.to_string().contains(&in_ln_key), "{err}");

        // Wrong shape on post_attention_layernorm must be refused.
        let mut bad_post = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x3501);
        let post_ln_key = cfg.tkey("layers.0.post_attention_layernorm.weight");
        bad_post.tensors.insert(
            post_ln_key.clone(),
            (vec![1, cfg.hidden_size], vec![0.0; cfg.hidden_size]),
        );
        let err = validate_qwen4_moe_plan(&bad_post, &opts, None)
            .err()
            .expect("wrong post_attention_layernorm shape must fail");
        assert!(err.to_string().contains(&post_ln_key), "{err}");

        // Superfluous hyper-connection tensor in a Qwen3.5/3.6 checkpoint must be refused.
        let mut extra_hc = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x3501);
        let hc_key = cfg.tkey("hyper_connection_mixer.hc_norm.weight");
        extra_hc.tensors.insert(
            hc_key.clone(),
            (vec![4, cfg.hidden_size], vec![0.0; 4 * cfg.hidden_size]),
        );
        let err = validate_qwen4_moe_plan(&extra_hc, &opts, None)
            .err()
            .expect("superfluous hyper_connection_mixer must fail");
        assert!(err.to_string().contains(&hc_key), "{err}");

        // --ple-out must be refused on Qwen3.5/3.6-MoE.
        let ple_tmp =
            std::env::temp_dir().join(format!("n40c-qwen36-ple-{}.bin", std::process::id()));
        let err = compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, None, Some(&ple_tmp))
            .unwrap_err();
        assert!(err.to_string().contains("--ple-out"), "{err}");

        // Compile a valid Qwen3.5/3.6 pack, then test eval checks.
        let (pack, _) = compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, None, None).unwrap();
        let tokens = [2usize, 7, 13, 29];

        // --ple-file must be refused on Qwen3.5/3.6-MoE.
        let err =
            eval_qwen4_moe_n40pack_chunks(&model, &pack, &[&tokens], Some(&ple_tmp)).unwrap_err();
        assert!(err.to_string().contains("--ple-file"), "{err}");

        // Evaluating a Qwen3.5/3.6 pack against a Qwen4 checkpoint must be refused.
        let qwen4_cfg = Qwen4MoEConfig {
            num_hidden_layers: 2,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            ple_layer_ids: Vec::new(),
            num_experts: 2,
            num_experts_per_tok: 1,
            ..Qwen4MoEConfig::synthetic_tiny()
        };
        let qwen4_model = SyntheticQwen4MoEModel::generate(qwen4_cfg, 0x3502);
        let err = eval_qwen4_moe_n40pack_chunks(&qwen4_model, &pack, &[&tokens], None).unwrap_err();
        assert!(err.to_string().contains("does not match"), "{err}");

        // Superfluous final_hc_mixer_norm in a Qwen3.5/3.6 pack must be refused during eval.
        let reader = N40PackReader::parse(&pack).unwrap();
        let mut polluted = N40PackBuilder::new(&reader.manifest.bundle_name)
            .with_xylo_ext(reader.manifest.xylo_ext.clone());
        for feature in &reader.manifest.required_features {
            polluted.require_feature(feature);
        }
        for entry in &reader.manifest.entries {
            polluted
                .add_entry(
                    &entry.name,
                    entry.kind,
                    &reader.read_entry(&entry.name).unwrap(),
                    entry.dtype,
                    entry.shape.clone(),
                    Some(entry.compression),
                    entry.npu_ddr_addr,
                )
                .unwrap();
        }
        polluted
            .add_host_tensor(
                "final_hc_mixer_norm",
                HostTensorDtype::Fp32,
                vec![cfg.hidden_size as u64],
                &f32_slice_to_le_bytes(&vec![1.0; cfg.hidden_size]),
            )
            .unwrap();
        let bad_pack = polluted.build_bytes().unwrap();
        let err = eval_qwen4_moe_n40pack_chunks(&model, &bad_pack, &[&tokens], None).unwrap_err();
        assert!(err.to_string().contains("final_hc_mixer_norm"), "{err}");
    }

    #[test]
    fn qwen35_moe_safetensors_dir_packages_metadata_and_supports_gptq() {
        let cfg = Qwen4MoEConfig {
            num_hidden_layers: 2,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            num_experts: 2,
            num_experts_per_tok: 2,
            ..Qwen4MoEConfig::synthetic_qwen35_tiny()
        };
        let model = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x3599);

        let dir = std::env::temp_dir().join(format!("n40c-qwen36-st-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let gen_cfg = br#"{"eos_token_id": 2, "temperature": 0.6}"#;
        let chat_tpl = "{{ messages }}";
        std::fs::write(dir.join("generation_config.json"), gen_cfg).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), chat_tpl).unwrap();

        let mut header = BTreeMap::new();
        let mut payload = Vec::new();
        for (name, (shape, data)) in &model.tensors {
            let start = payload.len();
            payload.extend_from_slice(&f32_slice_to_le_bytes(data));
            header.insert(
                name.clone(),
                json!({"shape": shape, "dtype": "F32", "data_offsets": [start, payload.len()]}),
            );
        }
        let mut header_bytes = serde_json::to_vec(&header).unwrap();
        header_bytes.resize(header_bytes.len().next_multiple_of(8), b' ');
        let mut file = BufWriter::new(File::create(dir.join("model.safetensors")).unwrap());
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
        file.flush().unwrap();

        assert!(is_qwen35_moe_config_json(&dir.join("config.json")));
        assert!(!is_qwen4_moe_config_json(&dir.join("config.json")));
        let src = Qwen4MoESafetensorsDir::open(&dir).unwrap();
        assert!(src.config().is_qwen35_moe());

        let tokens = [2usize, 7, 13, 29, 53, 97];
        let calib = calibrate_qwen4_moe_fp32_chunks_rot(&src, &[&tokens], None, true, 0).unwrap();
        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            core_mode: CoreMode::Global8,
            fuse_qkv_mlp: false,
            n40_version: 8,
            ..Default::default()
        };
        let (pack, summary) =
            compile_qwen4_moe_to_n40pack_calibrated(&src, &opts, Some(&calib), None).unwrap();
        assert_eq!(summary.layers_compiled, 2);

        let reader = N40PackReader::parse(&pack).unwrap();
        N40PackValidator::verify_all(&reader).unwrap();
        assert_eq!(
            reader.read_entry("generation_config.json").unwrap(),
            gen_cfg
        );
        assert_eq!(
            reader.read_entry("chat_template.jinja").unwrap(),
            chat_tpl.as_bytes()
        );
        let eval = eval_qwen4_moe_n40pack_chunks(&src, &pack, &[&tokens], None).unwrap();
        assert!(eval.mean_logit_cosine > 0.90, "{eval:?}");

        // Invalid UTF-8 in chat_template.jinja must fail loudly.
        std::fs::write(dir.join("chat_template.jinja"), [0xffu8, 0xfe]).unwrap();
        let err =
            compile_qwen4_moe_to_n40pack_calibrated(&src, &opts, Some(&calib), None).unwrap_err();
        assert!(err.to_string().contains("chat_template.jinja"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_programs_fit_both_generations() {
        for config in [
            Qwen4MoEConfig::synthetic_qwen35_tiny(),
            Qwen4MoEConfig::synthetic_tiny(),
        ] {
            let name = format!("n40c-{}-rows", config.model_type);
            let model = SyntheticQwen4MoEModel::generate(config, 0x3603);
            let opts = CompileLlmOptions {
                bits: 8,
                lm_head_bits: 8,
                core_mode: CoreMode::Global8,
                fuse_qkv_mlp: true,
                n40_version: 8,
                knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
                allow_uncalibrated_a16: true,
                ..Default::default()
            };
            let (pack, _) =
                compile_qwen4_moe_to_n40pack_calibrated(&model, &opts, None, None).unwrap();
            let roles = [
                "gdn_in_proj",
                "gdn_out_proj",
                "qkv_proj",
                "o_proj",
                "shared_gate_up_proj",
                "shared_down_proj",
                "moe_gate_up_proj",
                "moe_down_proj",
            ];
            crate::prompt_programs::tests::check_pack(&name, &pack, &roles);
        }
    }
}
