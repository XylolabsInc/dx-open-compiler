// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! PCIe NPU card native GEMM `.n40` compiler (`Y = X @ W^T + b`).
//!
//! Supports arbitrary `(M, K, N)` in **W2xA8** (`0x8000`), **W4xA8** (`OC_pair_B32`), and
//! **W8xA8** (INT8), plus **W6 planes** (a W4 and a W2 plane concatenated along `K`, one
//! accumulator, A16 input `[4q ; q]`), across `Single` (1 core), `Global4` (1-doorbell 4-core Cluster-0 gang-dispatch),
//! and `Global8` (2-doorbell 8-core dual-cluster gang-dispatch) while keeping IMEM compact
//! (`< 6 KiB` even for `102400 x 4096` `lm_head`) via hardware `BR_6b` ping-pong loops over
//! `<= 128`-OC-tile `0xFF44` Param SRAM chunks (`<= 64 KiB`) and `<= 32`-K-tile Weight SRAM
//! super-chunks (`<= 32 KiB` W2 / `<= 64 KiB` W4 / `<= 128 KiB` INT8).

use std::collections::HashMap;

use n40c_container::*;
use n40c_ir::FusedAct;
use n40c_isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG,
    DEP_MAC_OUT, DEP_MAC0, DEP_MAC1, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT,
    Instruction, MAC_WEIGHT_W2_FLAG, MAC_WEIGHT_W4_FLAG, SRAM_ACT_0A, SRAM_ACT_0B, SRAM_ACT_1A,
    SRAM_ACT_1B, SRAM_ACT_2A, SRAM_ACT_2B, SRAM_DUMMY_SCRATCH, SRAM_GLOBAL_IMEM_BASE,
    SRAM_GLOBAL_SCRATCH, SRAM_PARAM_BASE, SRAM_WEIGHT_B0, SRAM_WEIGHT_B1, encode_stream,
    finish_local, finish_single, program_loader, start_all_engines, start_engines,
};
use n40c_quant::{
    NPU40_O16_HEADROOM_LOG2_MAX, NPU40_O16_SHIFT_DELTA, NPU40_POST_MAC_SHIFT_OFFSET, align_up,
    check_o8_param_tile, check_o16_param_tile, encode_post_mac_params,
    encode_post_mac_params_per_channel, pack_weights_npu40_int2_with_interleave,
    pack_weights_npu40_int4_with_interleave, pack_weights_npu40_int8,
    pack_weights_npu40_w6_with_interleave, widen_o16_param_tile,
};

use crate::{CoreMode, SimOp, SimOpKind, SimPlan, TargetError};

/// Single-place hardware ISA configuration knobs for PCIe NPU card GEMM emission.
///
/// Updating `Npu40GemmIsaKnobs::default()` updates every compiled GEMM subgraph at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Npu40GemmIsaKnobs {
    /// Keep A16 passes in local SRAM across output groups of Global8 prompt variants.
    pub reuse_prompt_inputs: bool,
    /// Start the MAC and the sync units before the first load ([`start_engines`]).
    pub use_engine_init: bool,
    /// Start VEC and SFU as well ([`start_all_engines`]). Set it when VEC or SFU work is added to
    /// the program afterwards; plain GEMMs use neither.
    pub start_vec_sfu: bool,
    /// `DEP ch=0x3` bit-18 commit flag (`0x04_0000`) on the final K-pass writing INT8 output.
    pub ch3_commit_flag: u32,
    /// When `true`, also set `ch3_commit_flag` on non-committing K-accumulation passes.
    pub ch3_flag_all_passes: bool,
    /// `MAC_EXEC reg6` precision flag selecting W4xA8 (`0x4000`).
    pub w4_reg6_flag: u32,
    /// `MAC_EXEC reg6` precision flag selecting W2xA8 (`0x8000`).
    pub w2_reg6_flag: u32,
    /// `0xFF44` Stripe-7 `byte[496]` right-shift bias relative to Q0.16 (`23` -> `eff = m*2^-(b+nib-7)`).
    pub param_shift_offset: i32,
    /// Maximum OC-tiles (`x 512B`) loaded into `0x0090_0000` Param SRAM per chunk (`128` = `64 KiB`).
    pub max_param_oc_tiles_per_chunk: usize,
    /// Maximum K-tiles (`x 64` channels) per Weight SRAM super-chunk (`32` = `2048` ICs, matching `pack.rs`).
    pub max_k_tiles_per_super_chunk: usize,
    /// Input activation bitwidth (`8` for default INT8, `16` for `S8_PLANES_HI_LO` A16).
    pub in_act_bits: u8,
    /// Output activation bitwidth (`8` for default INT8, `16` for `S8_PLANES_HI_LO` O16).
    pub out_act_bits: u8,
    /// `log2` of the O16 output headroom (`0..=2`; `0` = none). The spec's output scales are the
    /// widened ones; the parameters are encoded at the calibrated scales and each tile then takes
    /// the headroom in its base as far as the limits allow and in its multipliers for the rest
    /// (see [`fit_post_mac_param_tiles`]). O8 outputs ignore it.
    pub o16_headroom_log2: u8,
}

impl Default for Npu40GemmIsaKnobs {
    fn default() -> Self {
        Self {
            reuse_prompt_inputs: false,
            use_engine_init: true,
            start_vec_sfu: false,
            ch3_commit_flag: DEP_CH3_COMMIT_FLAG,
            ch3_flag_all_passes: false,
            w4_reg6_flag: MAC_WEIGHT_W4_FLAG,
            w2_reg6_flag: MAC_WEIGHT_W2_FLAG,
            param_shift_offset: NPU40_POST_MAC_SHIFT_OFFSET,
            max_param_oc_tiles_per_chunk: 128,
            max_k_tiles_per_super_chunk: 32,
            in_act_bits: 8,
            out_act_bits: 8,
            o16_headroom_log2: 0,
        }
    }
}

impl Npu40GemmIsaKnobs {
    /// Return a copy configured for the requested `(in_act_bits, out_act_bits)` (`8` or `16`).
    pub const fn with_act_bits(mut self, in_act_bits: u8, out_act_bits: u8) -> Self {
        self.in_act_bits = in_act_bits;
        self.out_act_bits = out_act_bits;
        self
    }

    /// Return a copy with O16 output headroom `2^log2` (see [`Self::o16_headroom_log2`]).
    pub const fn with_o16_headroom_log2(mut self, log2: u8) -> Self {
        self.o16_headroom_log2 = log2;
        self
    }

    #[inline]
    pub const fn in_is_16(self) -> bool {
        self.in_act_bits == 16
    }

    #[inline]
    pub const fn out_is_16(self) -> bool {
        self.out_act_bits == 16
    }

    #[inline]
    pub const fn in_tile_bytes(self) -> u32 {
        if self.in_is_16() { 128 } else { 64 }
    }

    #[inline]
    pub const fn out_tile_bytes(self) -> u32 {
        if self.out_is_16() { 128 } else { 64 }
    }

    #[inline]
    pub const fn reg0_width_bits(self) -> u32 {
        (if self.out_is_16() { 0x1000 } else { 0 }) | (if self.in_is_16() { 0x2000 } else { 0 })
    }

    #[inline]
    pub const fn r63_m1(self) -> u32 {
        (if self.out_is_16() { 0x0001_0000 } else { 0 }) | (if self.in_is_16() { 1 } else { 0 })
    }

    /// `r63` `HI -> LO` plane stride in 64-byte tiles for batched `M >= 1` GEMM:
    /// `((out_is_16 ? m_rows : 0) << 16) | (in_is_16 ? m_rows : 0)`.
    /// Equal to [`Self::r63_m1`] when `m_rows == 1`.
    #[inline]
    pub const fn r63_batched(self, m_rows: u32) -> u32 {
        (if self.out_is_16() { m_rows << 16 } else { 0 })
            | (if self.in_is_16() { m_rows } else { 0 })
    }

    #[inline]
    pub const fn reg9_m1(self, k_tiles: u32) -> u32 {
        if !self.in_is_16() {
            0
        } else if k_tiles <= 1 {
            0x0000_0080
        } else {
            0x0001_0080
        }
    }
}

/// Resolve `(tile_bytes, reg6_shift, reg6_flag)` for a supported PCIe NPU card GEMM weight bitwidth.
#[inline]
fn gemm_weight_mode(bits: u8, knobs: Npu40GemmIsaKnobs) -> (u32, u32, u32) {
    match bits {
        2 => (1024, 12, knobs.w2_reg6_flag),
        4 => (2048, 11, knobs.w4_reg6_flag),
        _ => (4096, 10, 0),
    }
}

/// One K-chunk of a GEMM: `tiles` 64-input tiles whose weights are packed at `bits` (`2`, `4` or
/// `8`). Every `MAC_EXEC` of the chunk selects that width in its own `regs[6]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KChunk {
    tiles: u32,
    bits: u8,
}

/// Weight K-planes `(tiles, bits)` of a GEMM whose MAC sees `mac_k_tiles` input tiles. A W6
/// projection (`bits == 6`) is the K-concatenation of a W4 plane (the high part `h`) and a W2
/// plane (the low part `l`) of `mac_k_tiles / 2` tiles each; every other width is one plane.
fn weight_planes(bits: u8, mac_k_tiles: u32) -> Vec<(u32, u8)> {
    if bits == 6 {
        let half = mac_k_tiles / 2;
        vec![(half, 4), (half, 2)]
    } else {
        vec![(mac_k_tiles, bits)]
    }
}

/// Split every weight plane into `<= super_lim`-tile chunks. Chunks never straddle a plane
/// boundary, so each chunk is one packed super-tile of a single width.
fn m1_k_chunks(bits: u8, mac_k_tiles: u32, super_lim: u32) -> Vec<KChunk> {
    let mut out = Vec::new();
    for (tiles, plane_bits) in weight_planes(bits, mac_k_tiles) {
        let mut rem = tiles;
        while rem > 0 {
            let take = rem.min(super_lim);
            out.push(KChunk {
                tiles: take,
                bits: plane_bits,
            });
            rem -= take;
        }
    }
    out
}

/// Packed `@WEG` bytes per 64x64 logical weight tile (`3,072` for W6: a W4 and a W2 tile).
#[inline]
const fn packed_tile_bytes(bits: u8) -> usize {
    match bits {
        2 => 1024,
        4 => 2048,
        6 => 3072,
        _ => 4096,
    }
}

/// Padded `K` the MAC accumulates over: `2K` for W6 (`[H | L]` against `[4q ; q]`), else `K`.
#[inline]
const fn mac_k_pad(bits: u8, k_pad: usize) -> usize {
    if bits == 6 { 2 * k_pad } else { k_pad }
}

/// Pack `[N, K]` codes for `bits` (`2`, `4`, `6` or `8`) into the native `@WEG` layout.
fn pack_spec_weights(spec: &Npu40GemmSpec<'_>, bank_interleaved: bool) -> Vec<u8> {
    pack_weight_rows(spec.w_q, spec.n, spec.k, spec.bits, bank_interleaved)
}

fn pack_weight_rows(q: &[i8], n: usize, k: usize, bits: u8, bank_interleaved: bool) -> Vec<u8> {
    match bits {
        2 => pack_weights_npu40_int2_with_interleave(q, n, k, 1, 1, bank_interleaved),
        4 => pack_weights_npu40_int4_with_interleave(q, n, k, 1, 1, bank_interleaved),
        6 => pack_weights_npu40_w6_with_interleave(q, n, k, bank_interleaved),
        _ => pack_weights_npu40_int8(q, n, k, 1, 1, bank_interleaved),
    }
}

/// Check the W6-plane constraints of a spec (no-op for other widths): 16-bit input activations,
/// `K` a multiple of 128 (an even number of 64-input tiles per plane, so every K-chunk but the
/// last has an even tile count and the activation parity layout matches the chunk list), and
/// codes inside `[-34, 29]`.
fn validate_w6_spec(spec: &Npu40GemmSpec<'_>) -> crate::Result<()> {
    if spec.bits != 6 {
        return Ok(());
    }
    let err = |message: String| TargetError::Lowering {
        node: spec.name.to_string(),
        message,
    };
    if !spec.knobs.in_is_16() {
        return Err(err(
            "W6 planes need 16-bit input activations (the second plane reads 4q, |q| <= 8159)"
                .to_string(),
        ));
    }
    if !spec.k.is_multiple_of(128) {
        return Err(err(format!(
            "W6 planes need K to be a multiple of 128 (an even number of 64-input tiles), got K={} ({} tiles)",
            spec.k,
            spec.k.div_ceil(64)
        )));
    }
    if let Some(&c) = spec
        .w_q
        .iter()
        .find(|&&c| !(n40c_quant::NPU40_W6_QMIN..=n40c_quant::NPU40_W6_QMAX).contains(&c))
    {
        return Err(err(format!(
            "W6 weight code {c} outside [{}, {}]",
            n40c_quant::NPU40_W6_QMIN,
            n40c_quant::NPU40_W6_QMAX
        )));
    }
    Ok(())
}

/// `@MMA.n40c_sim.w6_planes_v1` record of a W6 projection: the logical `K` (the MAC sees `2K`),
/// the W4-plane factor and the A16 input code limit the host must apply.
fn w6_planes_meta(k: usize) -> serde_json::Value {
    serde_json::json!({
        "k": k,
        "factor": n40c_quant::NPU40_W6_PLANE_FACTOR,
        "a16_code_max": n40c_quant::NPU40_W6_A16_CODE_MAX,
    })
}

/// Specification for compiling one Linear/GEMM projection `Y[M, N] = X[M, K] @ W[N, K]^T + b[N]`
/// into a standalone PCIe NPU card `.n40` subgraph.
pub struct Npu40GemmSpec<'a> {
    pub name: &'a str,
    /// Batch / sequence token count (currently `M = 1` for decode; single-tile supports arbitrary `M`).
    pub m: usize,
    /// Input feature dimension `K`.
    pub k: usize,
    /// Output feature dimension `N`.
    pub n: usize,
    /// Weight bitwidth: `2` (W2xA8), `4` (W4xA8 `OC_pair_B32`), `6` (W6 planes: a W4 and a W2
    /// plane concatenated along `K`, A16 input only), or `8` (W8xA8 INT8).
    pub bits: u8,
    /// Quantized weights `[N, K]` row-major (`[-2, 1]` for W2, `[-8, 7]` for W4, `[-34, 29]` for
    /// W6, `[-127, 127]` for W8).
    pub w_q: &'a [i8],
    /// Per-output-channel weight scales `[N]`.
    pub w_scales: &'a [f32],
    /// Optional FP32 bias `[N]`.
    pub bias: Option<&'a [f32]>,
    /// Input activation quantization scale.
    pub in_scale: f32,
    /// Scalar output activation quantization scale (used when `out_scales` is `None`).
    pub out_scale: f32,
    /// Optional per-output-channel hardware `0xFF44` scales `[N]` (eliminates output channel outlier crushing).
    pub out_scales: Option<&'a [f32]>,
    /// N40 container format version (`7` or `8`).
    pub n40_version: u16,
    /// Execution core mode (`Single` for Stage 2).
    pub core_mode: CoreMode,
    /// Hardware ISA emission knobs.
    pub knobs: Npu40GemmIsaKnobs,
}

const NPU40_DDR_BANK_STRIDE: u64 = 1u64 << 32;

static O16_TILES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static O16_FOLDED_TILES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(O16 post-MAC tiles emitted, tiles whose headroom went into the multipliers)` since the
/// process started (or the last [`reset_o16_tile_stats`]), for build reports.
pub fn o16_tile_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (O16_TILES.load(Relaxed), O16_FOLDED_TILES.load(Relaxed))
}

/// Reset the counters behind [`o16_tile_stats`].
pub fn reset_o16_tile_stats() {
    use std::sync::atomic::Ordering::Relaxed;
    O16_TILES.store(0, Relaxed);
    O16_FOLDED_TILES.store(0, Relaxed);
}

/// Output scales the post-MAC parameters are encoded at: for an O16 output with headroom `2^h`
/// (`knobs.o16_headroom_log2`) the spec carries the widened scales (for `@OPT` and the host), and
/// the parameters are encoded at the calibrated ones, `scale / 2^h` (exact for powers of two).
/// The headroom is applied per tile afterwards by [`fit_post_mac_param_tiles`].
fn calibrated_param_scales<'a>(
    spec: &Npu40GemmSpec<'a>,
) -> crate::Result<(f32, Option<std::borrow::Cow<'a, [f32]>>)> {
    let h = if spec.knobs.out_is_16() {
        spec.knobs.o16_headroom_log2
    } else {
        0
    };
    if h > NPU40_O16_HEADROOM_LOG2_MAX {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!("O16 headroom 2^{h} is unsupported (1, 2 or 4 only)"),
        });
    }
    if h == 0 {
        return Ok((
            spec.out_scale,
            spec.out_scales.map(std::borrow::Cow::Borrowed),
        ));
    }
    let f = f32::from(1u8 << h);
    Ok((
        spec.out_scale / f,
        spec.out_scales
            .map(|os| std::borrow::Cow::Owned(os.iter().map(|&s| s / f).collect())),
    ))
}

/// Encode the `0xFF44` post-MAC parameters of `spec` at the calibrated scales
/// ([`calibrated_param_scales`]). The returned nominal minimum shift (the `SimPlan`
/// `base_shift`, which O16 requantization does not read) stays the one of the widened scales,
/// so it describes the same scales as `@OPT`.
fn encode_spec_params(spec: &Npu40GemmSpec<'_>, bias: &[f32]) -> crate::Result<(Vec<u8>, i32)> {
    let encode = |out_scale: f32, out_scales: Option<&[f32]>| match out_scales {
        Some(os) => encode_post_mac_params_per_channel(bias, spec.in_scale, spec.w_scales, os, 1.0),
        None => encode_post_mac_params(bias, spec.in_scale, spec.w_scales, out_scale, 1.0),
    };
    let (cal_scale, cal_scales) = calibrated_param_scales(spec)?;
    let (p_bytes, cal_shift) = encode(cal_scale, cal_scales.as_deref());
    let nominal_shift = if cal_scale == spec.out_scale && cal_scales.as_deref() == spec.out_scales {
        cal_shift
    } else {
        encode(spec.out_scale, spec.out_scales).1
    };
    Ok((p_bytes, nominal_shift))
}

/// Check the first `oc_tiles` post-MAC tiles of `p_bytes` against the hardware limits and, for
/// O16, apply the headroom. An O8 tile without the PWL LUT needs a base of at most 63 and every
/// lane shift at most 48 ([`check_o8_param_tile`]). An O16 tile (encoded at the calibrated
/// scales, `+8` O16 delta included) must be inside the O16 limits; it then takes the headroom
/// `2^h` (`knobs.o16_headroom_log2`) in its base as far as the limits allow and in its
/// multipliers for the rest ([`widen_o16_param_tile`]). A tile already outside the limits is an
/// error.
fn fit_post_mac_param_tiles(
    p_bytes: &mut [u8],
    oc_tiles: usize,
    knobs: Npu40GemmIsaKnobs,
    name: &str,
) -> crate::Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let err = |message: String| TargetError::Lowering {
        node: name.to_string(),
        message,
    };
    if !knobs.out_is_16() {
        for (t, tile) in p_bytes
            .as_chunks::<512>()
            .0
            .iter()
            .take(oc_tiles)
            .enumerate()
        {
            check_o8_param_tile(tile).map_err(|m| err(format!("O8 tile {t}: {m}")))?;
        }
        return Ok(());
    }
    let h = knobs.o16_headroom_log2;
    for (t, tile) in p_bytes
        .as_chunks_mut::<512>()
        .0
        .iter_mut()
        .take(oc_tiles)
        .enumerate()
    {
        O16_TILES.fetch_add(1, Relaxed);
        check_o16_param_tile(tile).map_err(|m| err(format!("O16 tile {t}: {m}")))?;
        if widen_o16_param_tile(tile, h).map_err(|m| err(format!("O16 tile {t}: {m}")))? {
            O16_FOLDED_TILES.fetch_add(1, Relaxed);
        }
        check_o16_param_tile(tile).map_err(|m| err(format!("O16 tile {t}: {m}")))?;
    }
    Ok(())
}
/// Hardware Param SRAM (`0x0090_0000`) ceiling in 512-byte OC tiles (`128 * 512 B = 64 KiB`).
pub const MAX_PARAM_OC_TILES_PER_CHUNK: usize = 128;
/// Per-bank packed weight budget for `.n40pack` chunk-safe GEMM subgraphs (`56 MiB` per DDR bank).
pub const MAX_BANK_WEIGHT_BYTES: u64 = 56 * 1024 * 1024;
/// Runtime `BankAllocator` DDR allocation alignment (`64 KiB`).
pub const NPU40_DDR_ALLOC_ALIGN: u64 = 65_536;
/// Fixed super-tile K-block count used by `pack_weights_npu40_*` when `bank_interleave_fc` is true.
const PACKED_WEIGHT_SUPER_TILE_K: u32 = 32;

fn validate_k_super_chunk_limit(
    node: &str,
    max_k_tiles_per_super_chunk: usize,
) -> crate::Result<()> {
    if max_k_tiles_per_super_chunk != PACKED_WEIGHT_SUPER_TILE_K as usize {
        return Err(TargetError::Lowering {
            node: node.to_string(),
            message: format!(
                "unsupported max_k_tiles_per_super_chunk={max_k_tiles_per_super_chunk} (weight packing requires {PACKED_WEIGHT_SUPER_TILE_K})"
            ),
        });
    }
    Ok(())
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    v.div_ceil(align).saturating_mul(align)
}

/// Compute the exact emitted `(total_packed_bytes, max_single_bank_bytes, effective_mode)` for
/// one `M = 1` GEMM subgraph `(oc, ic, bits)` under `requested_mode`, accounting for 64-channel
/// tile padding, Global8/Global4 -> Single fallbacks, and Global8 adjacent-core bank pairing.
pub fn packed_weight_bank_budget(
    oc: usize,
    ic: usize,
    bits: u8,
    requested_mode: CoreMode,
) -> (u64, u64, CoreMode) {
    let oc_tiles = align_up(oc.max(1), 64) / 64;
    let k_tiles = align_up(ic.max(1), 64) / 64;
    let tile_bytes = packed_tile_bytes(bits) as u64;
    let oc_tile_bytes = (k_tiles as u64).saturating_mul(tile_bytes);
    let total_packed = (oc_tiles as u64).saturating_mul(oc_tile_bytes);
    let effective_mode = match requested_mode {
        CoreMode::Global8 if oc_tiles >= 8 => CoreMode::Global8,
        CoreMode::Global8 | CoreMode::Global4 if oc_tiles >= 4 => CoreMode::Global4,
        _ => CoreMode::Single,
    };
    let max_bank_tiles = match effective_mode {
        CoreMode::Single | CoreMode::Multi => oc_tiles,
        CoreMode::Global4 => {
            let slices = partition_oc_tiles(oc_tiles, 4);
            slices.iter().map(|&(_, len)| len).max().unwrap_or(0)
        }
        CoreMode::Global8 | CoreMode::All => {
            let slices = partition_oc_tiles(oc_tiles, 8);
            (0..4)
                .map(|b| slices[2 * b].1 + slices[2 * b + 1].1)
                .max()
                .unwrap_or(0)
        }
    };
    let max_single_bank = (max_bank_tiles as u64).saturating_mul(oc_tile_bytes);
    (total_packed, max_single_bank, effective_mode)
}

/// Compute a conservative upper bound on the whole-resident `(total_resident_bytes,
/// max_single_bank_resident_bytes, effective_mode)` for one GEMM subgraph `(oc, ic, bits)` under
/// `requested_mode` with optional batched `prefill_rows`, including packed weights, aligned
/// `0xFF44` parameters, all decode+prefill instruction streams on Bank 0, and `64 KiB` runtime
/// `BankAllocator` rounding per active bank.
pub fn packed_resident_bank_budget(
    oc: usize,
    ic: usize,
    bits: u8,
    requested_mode: CoreMode,
    prefill_rows: &[usize],
    knobs: Npu40GemmIsaKnobs,
) -> (u64, u64, CoreMode) {
    let oc_tiles = align_up(oc.max(1), 64) / 64;
    let k_tiles = align_up(ic.max(1), 64) / 64;
    let tile_bytes = packed_tile_bytes(bits) as u64;
    let oc_tile_bytes = (k_tiles as u64).saturating_mul(tile_bytes);
    let effective_mode = match requested_mode {
        CoreMode::Global8 if oc_tiles >= 8 => CoreMode::Global8,
        CoreMode::Global8 | CoreMode::Global4 if oc_tiles >= 4 => CoreMode::Global4,
        _ => CoreMode::Single,
    };

    let p_chunk_max = knobs
        .max_param_oc_tiles_per_chunk
        .clamp(2, MAX_PARAM_OC_TILES_PER_CHUNK);
    let last_chunk_off = ((oc_tiles.saturating_sub(1)) / p_chunk_max) * p_chunk_max * 512;
    let min_p_bytes = (oc_tiles * 512).max(last_chunk_off + 4096);
    let param_bytes = align_up_u64(min_p_bytes as u64, 4096);

    let (bank_tiles, max_slice_tiles, n_local_cores, n_global_ctrls): (
        [usize; 4],
        usize,
        u64,
        u64,
    ) = match effective_mode {
        CoreMode::Single | CoreMode::Multi => ([oc_tiles, 0, 0, 0], oc_tiles, 1, 0),
        CoreMode::Global4 => {
            let slices = partition_oc_tiles(oc_tiles, 4);
            let bt = [slices[0].1, slices[1].1, slices[2].1, slices[3].1];
            let ms = bt.iter().copied().max().unwrap_or(0);
            (bt, ms, 4, 1)
        }
        CoreMode::Global8 | CoreMode::All => {
            let slices = partition_oc_tiles(oc_tiles, 8);
            let bt = [
                slices[0].1 + slices[1].1,
                slices[2].1 + slices[3].1,
                slices[4].1 + slices[5].1,
                slices[6].1 + slices[7].1,
            ];
            // A row-split worker visits both slices of its bank.
            let ms =
                if knobs.reuse_prompt_inputs && !prefill_rows.is_empty() && bt[0] <= p_chunk_max {
                    bt[0]
                } else {
                    slices[0].1
                };
            (bt, ms, 8, 2)
        }
    };

    // Estimate instruction bytes across decode (M=1) + every prefill variant (4 KiB-aligned per
    // local/global blob). Both `emit_general_gemm_body` and `emit_general_gemm_batched_body` reuse
    // an OC-pair loop inside each `p_chunk_max` parameter reload chunk, emitting at most 6 step
    // bodies per chunk (first + odd-align + 2 loop-body + up to 2 tail) rather than one per tile.
    let in_tile_bytes = knobs.in_tile_bytes();
    let mut total_inst_bytes = 0u64;
    let k_tiles_u32 = (k_tiles as u32).max(1);
    let mac_k_tiles_u32 = (mac_k_pad(bits, k_tiles) as u32).max(1);
    let mut variant_chunk_counts: Vec<(u64, u64)> = Vec::with_capacity(1 + prefill_rows.len());
    variant_chunk_counts.push((
        if bits == 6 {
            m1_k_chunks(bits, mac_k_tiles_u32, PACKED_WEIGHT_SUPER_TILE_K).len() as u64
        } else {
            k_tiles.div_ceil(PACKED_WEIGHT_SUPER_TILE_K as usize).max(1) as u64
        },
        0,
    ));
    for &m in prefill_rows {
        if m > 1 {
            let m_u32 = (m as u32).min(u32::from(u16::MAX));
            let chunks = build_batched_k_chunks(
                if bits == 6 {
                    mac_k_tiles_u32
                } else {
                    k_tiles_u32
                },
                m_u32,
                in_tile_bytes,
                bits,
                knobs,
            );
            let combined = chunks.iter().filter(|c| c.parity_pass.is_none()).count() as u64;
            let single_parity = chunks.iter().filter(|c| c.parity_pass.is_some()).count() as u64;
            variant_chunk_counts.push((combined, single_parity));
        }
    }
    let param_reloads = max_slice_tiles.div_ceil(p_chunk_max).max(1) as u64;
    let emitted_steps = (max_slice_tiles as u64).min(param_reloads.saturating_mul(6));
    for (combined_chunks, single_parity_chunks) in variant_chunk_counts {
        let combined_words = if knobs.reuse_prompt_inputs { 104 } else { 100 };
        let words_per_step = 24u64
            .saturating_add(combined_chunks.saturating_mul(combined_words))
            .saturating_add(single_parity_chunks.saturating_mul(60));
        let core_words = 240u64
            .saturating_add(emitted_steps.saturating_mul(words_per_step))
            .saturating_add(param_reloads.saturating_mul(40));
        let common_len = align_up_u64(core_words.saturating_mul(8).max(4096), 4096);
        let var_bytes = n_local_cores
            .saturating_mul(common_len)
            .saturating_add(n_global_ctrls.saturating_mul(4096));
        total_inst_bytes = total_inst_bytes.saturating_add(var_bytes);
    }

    let n_active_banks = match effective_mode {
        CoreMode::Single | CoreMode::Multi => 1,
        CoreMode::Global4 | CoreMode::Global8 | CoreMode::All => 4,
    };
    let mut total_resident = 0u64;
    let mut max_bank_resident = 0u64;
    for (b, &tiles) in bank_tiles.iter().enumerate().take(n_active_banks) {
        let w_aligned = align_up_u64((tiles as u64).saturating_mul(oc_tile_bytes), 4096);
        let raw_span = if b == 0 {
            w_aligned
                .saturating_add(param_bytes)
                .saturating_add(total_inst_bytes)
        } else {
            w_aligned
        };
        let alloc_span = align_up_u64(raw_span.max(NPU40_DDR_ALLOC_ALIGN), NPU40_DDR_ALLOC_ALIGN);
        total_resident = total_resident.saturating_add(alloc_span);
        max_bank_resident = max_bank_resident.max(alloc_span);
    }
    (total_resident, max_bank_resident, effective_mode)
}

struct GemmArena {
    cursors: [u64; 4],
    regions: Vec<RlcRegion>,
}

impl GemmArena {
    fn new() -> Self {
        Self {
            cursors: [0; 4],
            regions: Vec::new(),
        }
    }

    fn alloc(&mut self, size: usize, align: usize, kind: u32, node: &str) -> crate::Result<u64> {
        self.alloc_in_bank(0, size, align, kind, node)
    }

    fn reserve(&mut self, addr: u64, size: usize, kind: u32, node: &str) -> crate::Result<u64> {
        let error = || TargetError::Lowering {
            node: node.to_string(),
            message: format!("invalid or overlapping fixed DDR region at {addr:#x} ({size} bytes)"),
        };
        let off = addr.checked_sub(NPU40_DRAM_BASE_ADDR).ok_or_else(error)?;
        let bank = (off / NPU40_DDR_BANK_STRIDE) as usize;
        let size = (size.max(64) as u64)
            .checked_next_multiple_of(64)
            .ok_or_else(error)?;
        let end = addr.checked_add(size).ok_or_else(error)?;
        let bank_end = end - (addr - off % NPU40_DDR_BANK_STRIDE);
        if !addr.is_multiple_of(4096)
            || bank >= self.cursors.len()
            || bank_end > NPU40_DDR_BANK_STRIDE
            || self
                .regions
                .iter()
                .any(|r| addr < r.npu_addr + r.size && r.npu_addr < end)
        {
            return Err(error());
        }
        self.cursors[bank] = self.cursors[bank].max(bank_end);
        self.regions.push(RlcRegion {
            npu_addr: addr,
            size,
            kind,
        });
        Ok(addr)
    }

    fn alloc_in_bank(
        &mut self,
        bank: usize,
        size: usize,
        align: usize,
        kind: u32,
        node: &str,
    ) -> crate::Result<u64> {
        if bank >= 4 {
            return Err(TargetError::Lowering {
                node: node.to_string(),
                message: format!("DDR bank index {bank} out of range 0..4"),
            });
        }
        let a = align.max(64) as u64;
        let off = self.cursors[bank]
            .checked_add(a - 1)
            .map(|v| (v / a) * a)
            .ok_or_else(|| TargetError::Lowering {
                node: node.to_string(),
                message: format!("DDR bank {bank} alignment overflow"),
            })?;
        let sz = (size.max(64) as u64)
            .checked_add(63)
            .map(|v| (v / 64) * 64)
            .ok_or_else(|| TargetError::Lowering {
                node: node.to_string(),
                message: format!("DDR bank {bank} size overflow ({size})"),
            })?;
        let end = off.checked_add(sz).ok_or_else(|| TargetError::Lowering {
            node: node.to_string(),
            message: format!("DDR bank {bank} region end overflow (0x{off:x} + 0x{sz:x})"),
        })?;
        if end > NPU40_DDR_BANK_STRIDE {
            return Err(TargetError::Lowering {
                node: node.to_string(),
                message: format!(
                    "DDR bank {bank} allocation [0x{off:x}..0x{end:x}) exceeds 4 GiB bank stride"
                ),
            });
        }
        self.cursors[bank] = end;
        let addr = NPU40_DRAM_BASE_ADDR + (bank as u64) * NPU40_DDR_BANK_STRIDE + off;
        self.regions.push(RlcRegion {
            npu_addr: addr,
            size: sz,
            kind,
        });
        Ok(addr)
    }
}

type PatchLists = (Vec<u32>, Vec<u32>, Vec<u32>);

#[derive(Default)]
struct GemmPatches {
    map: HashMap<u64, PatchLists>,
}

impl GemmPatches {
    fn movi(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .0
            .push(word_idx as u32);
    }

    fn dma_load(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .1
            .push(word_idx as u32);
    }

    fn dma_store(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .2
            .push(word_idx as u32);
    }

    fn finish(self) -> Vec<RlcPatch> {
        let mut patches: Vec<RlcPatch> = self
            .map
            .into_iter()
            .map(|(base_addr, (l0, l1, l2))| RlcPatch {
                base_addr,
                movi_sites: l0,
                dma_load_sites: l1,
                dma_store_sites: l2,
            })
            .collect();
        patches.sort_by_key(|p| p.base_addr);
        patches
    }
}

fn single_core_cfg() -> CoreConfig {
    CoreConfig {
        core_id: 1,
        cluster_id: 1,
        mode_mask: 0x20,
    }
}

pub(crate) fn single_core_loc(npu_addr: u64) -> TargetLoc {
    let c = single_core_cfg();
    TargetLoc {
        core_id: c.core_id,
        cluster_id: c.cluster_id,
        mode_mask: c.mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr,
    }
}

pub(crate) fn global_cluster_core_cfgs(cluster_id: u16, mode_mask: u32) -> [CoreConfig; 5] {
    let nib = mode_mask & 0x0f;
    [
        CoreConfig {
            core_id: 1,
            cluster_id,
            mode_mask: 0x20 | nib,
        },
        CoreConfig {
            core_id: 2,
            cluster_id,
            mode_mask: 0x40 | nib,
        },
        CoreConfig {
            core_id: 3,
            cluster_id,
            mode_mask: 0x80 | nib,
        },
        CoreConfig {
            core_id: 4,
            cluster_id,
            mode_mask: 0x100 | nib,
        },
        CoreConfig {
            core_id: -2,
            cluster_id,
            mode_mask: nib,
        },
    ]
}

pub(crate) fn global_core_loc(cluster_id: u16, mode_mask: u32, npu_addr: u64) -> TargetLoc {
    TargetLoc {
        core_id: -2,
        cluster_id,
        mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr,
    }
}

/// Partition `oc_tiles` across `n_slices` evenly (all `>= 1` when `oc_tiles >= n_slices`).
fn partition_oc_tiles(oc_tiles: usize, n_slices: usize) -> Vec<(usize, usize)> {
    let base = oc_tiles / n_slices;
    let rem = oc_tiles % n_slices;
    let mut out = Vec::with_capacity(n_slices);
    let mut start = 0usize;
    for i in 0..n_slices {
        let len = base + usize::from(i < rem);
        out.push((start, len));
        start += len;
    }
    out
}

/// Local core prologue for `Global4` / `Global8` gang-dispatch.
#[doc(hidden)]
pub fn emit_global_local_prologue(insts: &mut Vec<Instruction>, start: StartUp) {
    // Both entries run the same words: a later call starts at word 0, a first call at word 8.
    insts.extend([Instruction::branch(0, 0x40); 7]);
    insts.push(Instruction::fence());
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    // Tell the global core that this core runs, then wait for its release.
    insts.push(Instruction::global_barrier(0, 0x1800, 0x0000));
    insts.extend(own_credit(1, DEP_DMA_SYS_LOAD));
    insts.extend(own_credit(5, DEP_DMA_STORE));
    if start == StartUp::None {
        insts.extend(own_credit(0, DEP_DMA_ACT_LOAD));
    }
    insts.push(Instruction::global_barrier(0, 0x0820, 0x1800));
    if let Some(words) = start.words(true) {
        // The first load waits for the engines and for the cluster barrier in one step.
        insts.extend(words);
    } else {
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_ACT_LOAD,
            0x0800 | DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dma_sync(0));
    }
}

/// Finish a local core of a `Global4` / `Global8` program. `after_mac` also collects the last MAC
/// output before the doorbell.
#[doc(hidden)]
pub fn emit_global_local_epilogue(insts: &mut Vec<Instruction>, after_mac: bool) {
    insts.extend(finish_local(after_mac));
    for _ in 0..7 {
        insts.push(Instruction::halt());
    }
}

/// Start the four local cores of a cluster, wait for them and ring the completion doorbell.
/// `cluster` is this cluster's index in a Global8 program, or `None` for Global4.
pub(crate) fn launch_cluster(cluster: Option<usize>) -> Vec<Instruction> {
    const R_BELL: u8 = 2;
    const R_START: u8 = 10;
    const R_CORE: u8 = 11;
    const LOCALS: u16 = 0x03c0;
    const START_REGISTERS: u32 = (0x10 << 24) | (0x30 << 16) | 0x08;
    let wait_for = |signal, wait| Instruction::global_barrier(0, signal, wait);
    let dep = |signal, wait| Instruction::dep_first(0, 0, signal, wait);
    // A `u=0` sync that names bank 1, where the local programs go.
    let bank1_sync = Instruction::dma_xfer(0, 0x0001_0001);

    // Start registers of the four cores, and the first of the three values written to each.
    let mut v: Vec<Instruction> = (0..4)
        .map(|c| Instruction::movi(R_CORE + c, START_REGISTERS + (u32::from(c) << 8)))
        .collect();
    v.push(Instruction::movi(R_START, 8));
    v.extend([dep(0x0009, 0x0001), bank1_sync]);
    // Write 8, 1 and 0 to each core's start register. The first write waits for the sync above,
    // so no core starts before its program is in place.
    for core in 0..4 {
        for (step, value) in [R_START, 1, 0].into_iter().enumerate() {
            match (core, step) {
                (0, 0) => v.push(dep(0x0008, 0x0001)),
                (0, 1) => v.push(dep(0x0008, 0x0008)),
                _ => {}
            }
            v.push(Instruction::dma_2d(
                3,
                0,
                0,
                value,
                0,
                R_CORE + core,
                0,
                0,
                0,
            ));
        }
    }
    // The transfer after the start barrier names r2 in two fields.
    v.push(Instruction::movi(2, SRAM_GLOBAL_SCRATCH));
    v.extend([
        dep(0x0018, 0x0008),
        Instruction::dma_sync(3),
        dep(0x0001, 0x0001),
        bank1_sync,
        Instruction::global_barrier(2, 0x0021, 0x0000),
        // All four cores have started.
        wait_for(0x0010, 0x0008 | LOCALS),
    ]);
    // Meet the other cluster: cluster 1 speaks first, cluster 0 answers.
    match cluster {
        Some(0) => v.extend([wait_for(0x0010, 0x0410), wait_for(0x0410, 0x0010)]),
        Some(_) => v.extend([wait_for(0x0410, 0x0010), wait_for(0x0010, 0x0410)]),
        None => {}
    }
    v.extend([
        wait_for(0x0011, 0x0010),
        dep(0x0011, 0x0031),
        Instruction::dma_xfer(0x00_0410, 0x2005_0001),
        // Nothing but the bell reads this register from here on.
        Instruction::movi(R_BELL, SRAM_GLOBAL_IMEM_BASE),
        // Release the local cores; the next barrier waits until they are done.
        wait_for(LOCALS | 0x0010, 0x0011),
    ]);
    if cluster.is_some() {
        v.push(wait_for(0x0410, LOCALS | 0x0010));
        v.push(wait_for(0x0011, 0x0410));
    } else {
        v.push(wait_for(0x0011, LOCALS | 0x0010));
    }
    v.extend([
        dep(0x0001, 0x0011),
        Instruction::dma_xfer(0, 0x0101_0801),
        Instruction::fence(),
    ]);
    v.extend([Instruction::halt(); 9]);
    v
}

/// Emit a Cluster Global Core controller stream (`0x0880_0000`) that cold-loads all 4 Local Core
/// IMEMs (`0x0080_0000..0x0380_0000`) in 4 KiB pages, kicks all 4 Local Cores via per-core MMIO
/// registers, runs start/end `0x70` intra-cluster (and `0x0410` inter-cluster for `Global8`)
/// barriers, and rings a single completion doorbell.
#[doc(hidden)]
pub fn emit_global_controller_stream(
    local_addrs: &[u64; 4],
    local_padded_len: usize,
    is_global8: bool,
    cluster_idx: usize,
) -> (Vec<Instruction>, Vec<RlcPatch>) {
    let mut ginsts = Vec::new();
    let mut gpatches = GemmPatches::default();

    // Word 0, a later call: the local cores hold their programs, so give `u=0` its credit and go to
    // the launch.
    ginsts.push(Instruction::dep_first(0x0, 0, 0x0001, 0x0000));
    ginsts.push(Instruction::dma_sync(0));
    let warm_branch_idx = ginsts.len();
    ginsts.extend([Instruction::branch(0, 0x40); 5]);
    ginsts.push(Instruction::fence());

    // Word 8, a first call: load the four local programs in 4 KiB pages. Each core loads its own
    // parameters.
    debug_assert!(local_padded_len.is_multiple_of(4096) && local_padded_len >= 4096);
    let n_pages = u16::try_from(local_padded_len / 4096).expect("local program fits IMEM");
    ginsts.push(Instruction::movi_pair(4, 5, 4096, n_pages));
    ginsts.push(Instruction::dep_first(0x0, 0, 0x0001, 0x0001));
    for (c, &laddr) in local_addrs.iter().enumerate() {
        let m_idx = ginsts.len();
        ginsts.push(Instruction::movi(2, (laddr - NPU40_DRAM_BASE_ADDR) as u32));
        ginsts.push(Instruction::movi(3, 0x0080_0000 + ((c as u32) << 24)));
        let d_idx = ginsts.len();
        ginsts.push(Instruction::dma_2d(0, 2, 4, 4, 5, 3, 4, 8, 1));
        gpatches.movi(laddr, m_idx);
        gpatches.dma_load(laddr, d_idx);
    }

    // Every call starts here once the local cores hold their programs.
    let warm_pc = (ginsts.len() * 8) as u32;
    ginsts[warm_branch_idx] = Instruction::branch(0, warm_pc);
    ginsts.extend(launch_cluster(is_global8.then_some(cluster_idx)));
    while !(ginsts.len() * 8).is_multiple_of(64) {
        ginsts.push(Instruction::zero_pad());
    }

    (ginsts, gpatches.finish())
}

/// Which engines a program starts before its body.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartUp {
    /// None: the body only moves data or runs scalar work.
    None,
    /// MAC and sync units.
    Mac,
    /// MAC, sync units, VEC and SFU.
    All,
}

impl StartUp {
    fn words(self, in_cluster: bool) -> Option<Vec<Instruction>> {
        match self {
            Self::None => None,
            Self::Mac => Some(start_engines(in_cluster)),
            Self::All => Some(start_all_engines(in_cluster)),
        }
    }
}

impl Npu40GemmIsaKnobs {
    pub(crate) fn start_up(&self) -> StartUp {
        match (self.use_engine_init, self.start_vec_sfu) {
            (false, _) => StartUp::None,
            (true, false) => StartUp::Mac,
            (true, true) => StartUp::All,
        }
    }
}

/// Give load or store unit `unit` the credit its first real transfer waits for.
pub(crate) fn own_credit(unit: u8, bit: u16) -> [Instruction; 2] {
    [
        Instruction::dep_first(0, 0, bit, 0),
        Instruction::dma_sync(unit),
    ]
}

/// Words 0 to 7 of a Single program, where a later call starts. The loader's sync is missing on
/// that path, so give the load unit its credit and join the first call at word 8.
pub(crate) fn single_entry() -> Vec<Instruction> {
    let mut v = own_credit(1, DEP_DMA_SYS_LOAD).to_vec();
    v.extend([Instruction::branch(0, 0x40); 5]);
    v.push(Instruction::fence());
    v
}

/// Opening of a Single program.
pub(crate) fn emit_prologue(insts: &mut Vec<Instruction>, start: StartUp) {
    insts.extend(single_entry());
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.extend(own_credit(5, DEP_DMA_STORE));
    if start == StartUp::None {
        insts.extend(own_credit(0, DEP_DMA_ACT_LOAD));
    }
    if let Some(words) = start.words(false) {
        insts.extend(words);
        insts.push(Instruction::ctrl_77(45, 0));
        insts.push(Instruction::ctrl_77(44, 1));
        insts.push(Instruction::movi(5, 0));
    }
}

fn emit_batched_prologue(insts: &mut Vec<Instruction>, start: StartUp, npu40u: bool) {
    if npu40u {
        insts.extend(n40c_isa::startup::open_npu40u_single());
        insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        insts.extend(n40c_isa::startup::start_npu40u());
        insts.push(Instruction::movi(5, 0));
    } else {
        emit_prologue(insts, start);
    }
}

pub(crate) fn emit_epilogue(insts: &mut Vec<Instruction>) {
    emit_single_epilogue(insts, false);
}

fn emit_single_epilogue(insts: &mut Vec<Instruction>, npu40u: bool) {
    if npu40u {
        insts.extend(n40c_isa::startup::finish_npu40u_single());
    } else {
        insts.extend(finish_single());
        insts.push(Instruction::fence());
        insts.extend([Instruction::halt(); 7]);
    }
    while !(insts.len() * 8).is_multiple_of(64) {
        insts.push(Instruction::zero_pad());
    }
}

/// Registers of a matrix body, one block of eight per job (calculation, input, weights, parameters,
/// output) with the same role at the same place in every block that serves a transfer.
/// `STEP` (`r5`) and `r48` to `r63` are read by the units themselves and are not part of the plan.
mod reg {
    pub const STEP: u8 = 5;
    pub const LOOP_END: u8 = 6;
    pub const PANEL_LOOP_END: u8 = 7;

    pub const ROWS: u8 = 8;
    pub const INPUTS_TOTAL: u8 = 9;
    pub const WIDE_INPUT: u8 = 10;
    pub const PARAM_POINTER: u8 = 11;
    pub const PASS_WIDTH: u8 = 12;
    pub const PASS_COUNT: u8 = 13;
    pub const WEIGHT_SELECT: u8 = 14;
    pub const PROGRESS: u8 = 15;

    pub const INPUT_PLACE: u8 = 16;
    pub const INPUT_SOURCE: u8 = 17;
    pub const INPUT_LINE: u8 = 18;
    pub const INPUT_LINES: u8 = 19;
    pub const INPUT_STEP: u8 = 20;
    pub const INPUT_SIZE: u8 = 21;
    pub const INPUT_USERS: u8 = 22;
    pub const INPUT_SLOT: u8 = 23;

    pub const WEIGHT_PLACE: u8 = 24;
    pub const WEIGHT_SOURCE: u8 = 25;
    pub const WEIGHT_LINE: u8 = 26;
    pub const WEIGHT_LINES: u8 = 27;
    pub const WEIGHT_PART: u8 = 28;

    pub const PARAM_PLACE: u8 = 32;
    pub const PARAM_SOURCE: u8 = 33;
    pub const PARAM_LINE: u8 = 34;
    pub const PARAM_LINES: u8 = 35;

    pub const OUTPUT_PLACE: u8 = 40;
    pub const OUTPUT_TARGET: u8 = 41;
    pub const OUTPUT_LINE: u8 = 42;
    pub const OUTPUT_LINES: u8 = 43;
    pub const OUTPUT_STEP: u8 = 44;
    pub const OUTPUT_SIZE: u8 = 45;
    pub const OUTPUT_USERS_CALC: u8 = 46;
    pub const OUTPUT_USERS_STORE: u8 = 47;

    /// `MAC_EXEC` names each register with five bits, and the encoder drops the rest.
    const _: () = assert!(
        STEP < 32
            && ROWS < 32
            && INPUTS_TOTAL < 32
            && WIDE_INPUT < 32
            && PARAM_POINTER < 32
            && PASS_WIDTH < 32
            && PASS_COUNT < 32
            && WEIGHT_SELECT < 32
            && PROGRESS < 32
    );
}

/// Emit one OC-tile step (across all `k_chunks`) using runtime pointers.
/// `WEIGHT_SOURCE`, `OUTPUT_TARGET`, `PARAM_POINTER` and `STEP` advance in place.
#[allow(clippy::too_many_arguments)]
fn emit_one_oc_tile_step(
    insts: &mut Vec<Instruction>,
    patches: &mut GemmPatches,
    w_addr: u64,
    out_addr: u64,
    k_tiles: u32,
    k_chunks: &[KChunk],
    knobs: Npu40GemmIsaKnobs,
    bank_parity: u8, // 0 -> Bank 0A; 1 -> Bank 0B
    is_first_global: bool,
    wait_param_reload: bool,
    is_last_global: bool,
    is_global: bool,
) {
    let in_is_16 = knobs.in_is_16();
    let in_tile_bytes = knobs.in_tile_bytes();
    let out_tile_bytes = knobs.out_tile_bytes();
    let r_reg9 = if in_is_16 { reg::WIDE_INPUT } else { 0u8 };
    let act_bank_a = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2A
    } else {
        SRAM_ACT_1A
    };
    let act_bank_b = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2B
    } else {
        SRAM_ACT_1B
    };
    let out_sram = if bank_parity == 0 {
        SRAM_ACT_0A
    } else {
        SRAM_ACT_0B
    };

    insts.push(Instruction::movi(reg::OUTPUT_PLACE, out_sram));
    // r5 holds the global OC-tile index and serves as the hardware SRAM_08 ch=0xd slot register
    insts.push(Instruction::sram_region(
        0xd,
        reg::STEP,
        reg::OUTPUT_USERS_CALC,
        0,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
    ));

    let mut k_acc_start = 0u32;
    let mut act_half_off = 0u32;

    for (ci, &chunk) in k_chunks.iter().enumerate() {
        let is_first_chunk = ci == 0;
        let is_last_chunk = ci + 1 == k_chunks.len();
        let chunk_tiles = chunk.tiles;
        // Each chunk carries its own weight width (a W6 GEMM runs W4 chunks, then W2 chunks).
        let (tile_bytes, reg6_shift, reg6_flag) = gemm_weight_mode(chunk.bits, knobs);
        let even_tiles = chunk_tiles.div_ceil(2);
        let odd_tiles = chunk_tiles - even_tiles;
        let chunk_w_bytes = chunk_tiles * tile_bytes;
        let even_w_bytes = even_tiles * tile_bytes;

        // Strictly alternate Weight SRAM banks (B0 <-> B1) across EVERY consecutive K-chunk
        // both within an OC tile and across OC-tile boundaries so pipelined u=1 prefetch for
        // chunk ci+1 never overwrites the bank still being drained by chunk ci Pass B.
        let w_bank_idx = if k_chunks.len().is_multiple_of(2) {
            ci % 2
        } else {
            (usize::from(bank_parity) + ci) % 2
        };
        let w_bank_off: u32 = if w_bank_idx == 0 { 0 } else { 0x0002_0000 };
        let w_sram_dst = if w_bank_idx == 0 {
            SRAM_WEIGHT_B0
        } else {
            SRAM_WEIGHT_B1
        };

        // 1. Load this K-chunk's weights via 2D u=1 DMA (line len = 2048B W4 / 4096B INT8 <= 4 KiB).
        // In Global4/Global8 local streams, every u=1 Weight SRAM load must fence through local
        // CTRL_70 (0x0840/0x0840) + DMA_SYNC(u=1) before releasing MAC_W (0x0042).
        let w_bank_src = ((w_addr >> 32) & 0xf) as u8;
        insts.push(Instruction::movi(reg::WEIGHT_PLACE, w_sram_dst));
        insts.push(Instruction::movi_pair(
            reg::WEIGHT_LINE,
            reg::WEIGHT_LINES,
            tile_bytes as u16,
            chunk_tiles as u16,
        ));
        if is_global {
            insts.push(Instruction::dep_first(
                0x0,
                0,
                0x0800 | DEP_DMA_SYS_LOAD,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
            ));
            let w_dma = insts.len();
            insts.push(Instruction::dma_load_1d_bank(
                reg::WEIGHT_SOURCE,
                reg::WEIGHT_PLACE,
                reg::WEIGHT_LINES,
                reg::WEIGHT_LINE,
                w_bank_src,
            ));
            patches.dma_load(w_addr, w_dma);
            insts.push(Instruction::global_barrier(0, 0x0840, 0x0840));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
                0x0800 | DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(1));
        } else {
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
            ));
            let w_dma = insts.len();
            insts.push(Instruction::dma_load_1d_bank(
                reg::WEIGHT_SOURCE,
                reg::WEIGHT_PLACE,
                reg::WEIGHT_LINES,
                reg::WEIGHT_LINE,
                w_bank_src,
            ));
            patches.dma_load(w_addr, w_dma);
        }
        insts.push(Instruction::alu_add_imm(
            reg::WEIGHT_SOURCE,
            reg::WEIGHT_SOURCE,
            chunk_w_bytes,
        ));

        // 2. Pass A (Bank A: even K-tiles of this chunk)
        let wait_u3_a = is_first_global && is_first_chunk;
        if wait_u3_a {
            insts.push(Instruction::movi(62, 0));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if is_last_global {
            // Release this K-chunk's even ActSRAM slice after its last use
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, act_bank_a + act_half_off));
            insts.push(Instruction::movi(52, even_tiles * in_tile_bytes));
        } else {
            insts.push(Instruction::movi(51, 0));
        }
        let a_commits = is_last_chunk && odd_tiles == 0;
        if a_commits {
            insts.push(Instruction::movi(50, 1));
            insts.push(Instruction::movi(49, out_sram));
            insts.push(Instruction::movi(53, out_tile_bytes));
        } else {
            insts.push(Instruction::movi(50, 0));
        }
        insts.push(Instruction::movi(58, act_bank_a + act_half_off));
        insts.push(Instruction::movi(59, out_sram));

        let ch9_wait_a = if wait_u3_a {
            DEP_SYNC_ACT_MAC | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        // Consume SRAM_08 ch=0xd (0xc000) on the final K-chunk Pass A
        // and wait on u=3 (DEP_SYNC_ACT_MAC) when entering oct=0 or right after a mid-stream Param SRAM reload.
        let mut ch3_wait_a = DEP_MAC_OUT;
        if wait_u3_a || (wait_param_reload && is_first_chunk) {
            ch3_wait_a |= DEP_SYNC_ACT_MAC;
        }
        if is_last_chunk {
            ch3_wait_a |= DEP_SRAM_REGION;
        }
        let ch3_fl_a = if a_commits || knobs.ch3_flag_all_passes {
            knobs.ch3_commit_flag
        } else {
            0
        };
        let ch3_sig_a = if a_commits {
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        let ch5_sig_a = if odd_tiles == 0 {
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_a));
        insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(
            0x5,
            0,
            DEP_MAC_ENG,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_last(0x5, 0, ch5_sig_a, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(
            0x3,
            ch3_fl_a,
            DEP_MAC_OUT,
            ch3_wait_a,
        ));
        insts.push(Instruction::dep_last(0x3, ch3_fl_a, ch3_sig_a, DEP_MAC_OUT));

        let w_reg6_a = (w_bank_off << reg6_shift) | reg6_flag;
        let mac_v2_a = if in_is_16 && k_tiles >= 2 {
            2 * even_tiles - 1
        } else {
            even_tiles
        };
        insts.push(Instruction::movi(reg::PASS_WIDTH, mac_v2_a));
        insts.push(Instruction::movi(reg::PASS_COUNT, (even_tiles - 1) << 16));
        insts.push(Instruction::movi(reg::WEIGHT_SELECT, w_reg6_a));
        insts.push(Instruction::movi(
            reg::PROGRESS,
            if a_commits { k_tiles - 1 } else { k_acc_start },
        ));
        insts.push(Instruction::mac_exec_10(
            [
                reg::PARAM_POINTER,
                1,
                reg::PASS_WIDTH,
                reg::PROGRESS,
                reg::STEP,
                reg::INPUTS_TOTAL,
                reg::WEIGHT_SELECT,
                0,
                reg::PASS_COUNT,
                r_reg9,
            ],
            0x00,
        ));

        if odd_tiles == 0 {
            k_acc_start += chunk_tiles;
            act_half_off += even_tiles * in_tile_bytes;
            continue;
        }

        // 3. Pass B (Bank B: odd K-tiles of this chunk; commits final output on last chunk!)
        let wait_u3_b = is_first_global && is_first_chunk;
        if wait_u3_b {
            insts.push(Instruction::movi(62, 1));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if is_last_global {
            // Release this K-chunk's odd ActSRAM slice after its last use
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, act_bank_b + act_half_off));
            insts.push(Instruction::movi(52, odd_tiles * in_tile_bytes));
        } else {
            insts.push(Instruction::movi(51, 0));
        }
        if is_last_chunk {
            insts.push(Instruction::movi(50, 1));
            insts.push(Instruction::movi(49, out_sram));
            insts.push(Instruction::movi(53, out_tile_bytes));
        } else {
            insts.push(Instruction::movi(50, 0));
        }
        insts.push(Instruction::movi(58, act_bank_b + act_half_off));

        let ch9_wait_b = if wait_u3_b {
            DEP_SYNC_ACT_MAC | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        let ch3_wait_b = if wait_u3_b {
            DEP_SYNC_ACT_MAC | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        let ch3_fl = if is_last_chunk || knobs.ch3_flag_all_passes {
            knobs.ch3_commit_flag
        } else {
            0
        };
        let ch3_sig = if is_last_chunk {
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_b));
        insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(0x5, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_last(
            0x5,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
            DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_first(0x3, ch3_fl, DEP_MAC_OUT, ch3_wait_b));
        insts.push(Instruction::dep_last(0x3, ch3_fl, ch3_sig, DEP_MAC_OUT));

        let w_reg6_b = ((w_bank_off + even_w_bytes) << reg6_shift) | reg6_flag;
        // Accumulation index of Pass B: chunk end index - 1 (= k_tiles - 1 on last chunk)
        let k_acc_b = k_acc_start + chunk_tiles - 1;
        if odd_tiles != even_tiles {
            let mac_v2_b = if in_is_16 && k_tiles >= 2 {
                2 * odd_tiles - 1
            } else {
                odd_tiles
            };
            insts.push(Instruction::movi(reg::PASS_WIDTH, mac_v2_b));
            insts.push(Instruction::movi(reg::PASS_COUNT, (odd_tiles - 1) << 16));
        }
        insts.push(Instruction::movi(reg::WEIGHT_SELECT, w_reg6_b));
        insts.push(Instruction::movi(reg::PROGRESS, k_acc_b));
        insts.push(Instruction::mac_exec_10(
            [
                reg::PARAM_POINTER,
                1,
                reg::PASS_WIDTH,
                reg::PROGRESS,
                reg::STEP,
                reg::INPUTS_TOTAL,
                reg::WEIGHT_SELECT,
                0,
                reg::PASS_COUNT,
                r_reg9,
            ],
            0x00,
        ));

        k_acc_start += chunk_tiles;
        act_half_off += even_tiles * in_tile_bytes;
    }

    // 4. Sync u=4 -> Store 64B (O8) or 128B (O16) OC tile from out_sram -> DDR[OUTPUT_TARGET] via u=5
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));
    insts.push(Instruction::sram_region(
        0xe,
        reg::STEP,
        reg::OUTPUT_USERS_STORE,
        0,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
    ));
    insts.push(Instruction::movi(54, out_sram));
    insts.push(Instruction::movi(56, out_tile_bytes));
    insts.push(Instruction::mov_reg(62, reg::STEP));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    insts.push(Instruction::dma_store_1d_contig(
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
        reg::OUTPUT_TARGET,
    ));
    patches.dma_store(out_addr, out_dma);

    // Advance DDR output pointer, param line pointer, and OC-tile index
    insts.push(Instruction::alu_add_imm(
        reg::PARAM_POINTER,
        reg::PARAM_POINTER,
        8,
    ));
    insts.push(Instruction::alu_add_imm(
        reg::OUTPUT_TARGET,
        reg::OUTPUT_TARGET,
        out_tile_bytes,
    ));
    insts.push(Instruction::alu_add_imm(reg::STEP, reg::STEP, 1));
}

/// Emit compact local-core GEMM body for `M = 1, K >= 64, slice_oc_tiles >= 1` using
/// `<= 64 KiB` Param SRAM chunk reloads and a `BR_6b` ping-pong loop over pairs of OC-tiles.
///
/// Supports arbitrary OC-slice offsets (`out_byte_off`, `w_byte_off`, `p_byte_off`) so both
/// `Single` and `Global4`/`Global8` local cores share the same micro-kernel.
#[allow(clippy::too_many_arguments)]
fn emit_general_gemm_m1_body(
    insts: &mut Vec<Instruction>,
    patches: &mut GemmPatches,
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    p_addr: u64,
    out_byte_off: u32,
    w_byte_off: u32,
    p_byte_off: u32,
    k_pad: usize,
    oc_tiles: usize,
    bits: u8,
    knobs: Npu40GemmIsaKnobs,
    is_global: bool,
) {
    let k_tiles = (k_pad / 64) as u32;
    let total_even_k = k_tiles.div_ceil(2);
    let total_odd_k = k_tiles - total_even_k;
    let in_is_16 = knobs.in_is_16();
    let in_tile_bytes = knobs.in_tile_bytes();
    let out_tile_bytes = knobs.out_tile_bytes();
    let reg0_width_bits = knobs.reg0_width_bits();
    let act_bank_a = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2A
    } else {
        SRAM_ACT_1A
    };
    let act_bank_b = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2B
    } else {
        SRAM_ACT_1B
    };

    // Partition K-tiles into <= 32-tile super-chunks (exact match to pack.rs 2048-IC super-tiles),
    // per weight plane: a W6 GEMM (`k_pad` = 2K) chunks its W4 plane, then its W2 plane.
    let super_lim = knobs.max_k_tiles_per_super_chunk.max(2) as u32;
    let k_chunks = m1_k_chunks(bits, k_tiles, super_lim);

    // 1. Load all even K-tiles into ActSRAM Bank A and all odd K-tiles into Bank B
    insts.push(Instruction::movi(reg::INPUT_STEP, 2 * in_tile_bytes)); // DDR stride between same-parity K-tiles
    insts.push(Instruction::movi(
        reg::INPUT_USERS,
        u32::from(DEP_DMA_ACT_LOAD),
    ));

    for parity in 0u32..2 {
        let n_lines = if parity == 0 {
            total_even_k
        } else {
            total_odd_k
        };
        if n_lines == 0 {
            continue;
        }
        let sram_dst = if parity == 0 { act_bank_a } else { act_bank_b };
        let parity_bytes = n_lines * in_tile_bytes;
        let slot_reg = parity as u8;
        insts.push(Instruction::movi(reg::INPUT_PLACE, sram_dst));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            reg::INPUT_SOURCE,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + parity * in_tile_bytes,
        ));
        if parity == 0 {
            // 64B (A8) or 128B (A16) per K-tile, the same for both halves
            insts.push(Instruction::movi(reg::INPUT_LINE, in_tile_bytes));
        }
        insts.push(Instruction::movi(reg::INPUT_LINES, n_lines));
        insts.push(Instruction::movi(reg::INPUT_SIZE, parity_bytes));
        insts.push(Instruction::sram_region(
            0x9,
            slot_reg,
            reg::INPUT_USERS,
            0,
            reg::INPUT_PLACE,
            reg::INPUT_SIZE,
        ));
        insts.push(Instruction::movi(54, sram_dst));
        insts.push(Instruction::movi(56, parity_bytes));
        insts.push(Instruction::movi(62, parity));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_2d(
            0,
            reg::INPUT_SOURCE,
            reg::INPUT_STEP,
            reg::INPUT_LINE,
            reg::INPUT_LINES,
            reg::INPUT_PLACE,
            reg::INPUT_LINE,
            8,
            0,
        ));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        insts.push(Instruction::sram_region(
            0xa,
            slot_reg,
            0,
            0,
            reg::INPUT_PLACE,
            reg::INPUT_SIZE,
        ));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dma_sync(3));
    }

    // Initialize runtime pointers shared across all Param Chunks & OC tiles
    insts.push(Instruction::movi(reg::INPUTS_TOTAL, k_pad as u32));
    if in_is_16 {
        insts.push(Instruction::movi(reg::WIDE_INPUT, knobs.reg9_m1(k_tiles)));
    }
    let w_base_movi = insts.len();
    insts.push(Instruction::movi(
        reg::WEIGHT_SOURCE,
        (w_addr & 0xffff_ffff) as u32,
    ));
    patches.movi(w_addr, w_base_movi);
    if w_byte_off > 0 {
        insts.push(Instruction::alu_add_imm(
            reg::WEIGHT_SOURCE,
            reg::WEIGHT_SOURCE,
            w_byte_off,
        ));
    }
    insts.push(Instruction::movi(reg::PARAM_PLACE, SRAM_PARAM_BASE));
    let p_base_movi = insts.len();
    insts.push(Instruction::movi(
        reg::PARAM_SOURCE,
        (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(p_addr, p_base_movi);
    if p_byte_off > 0 {
        insts.push(Instruction::alu_add_imm(
            reg::PARAM_SOURCE,
            reg::PARAM_SOURCE,
            p_byte_off,
        ));
    }
    let out_base_movi = insts.len();
    insts.push(Instruction::movi(
        reg::OUTPUT_TARGET,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(out_addr, out_base_movi);
    if out_byte_off > 0 {
        insts.push(Instruction::alu_add_imm(
            reg::OUTPUT_TARGET,
            reg::OUTPUT_TARGET,
            out_byte_off,
        ));
    }
    insts.push(Instruction::movi(reg::OUTPUT_SIZE, out_tile_bytes));
    insts.push(Instruction::movi_pair(
        reg::OUTPUT_USERS_CALC,
        reg::OUTPUT_USERS_STORE,
        DEP_MAC_OUT,
        DEP_DMA_STORE,
    ));

    insts.push(Instruction::movi(60, 0x40));
    insts.push(Instruction::movi(61, 0x40));
    insts.push(Instruction::movi(63, knobs.r63_m1()));
    insts.push(Instruction::movi(reg::STEP, 0)); // local OC-tile index

    // Partition OC-tiles into <= 128-tile (<= 64 KiB) Param SRAM chunks.
    let p_chunk_max = knobs
        .max_param_oc_tiles_per_chunk
        .clamp(2, MAX_PARAM_OC_TILES_PER_CHUNK);

    let mut global_done = 0usize;
    while global_done < oc_tiles {
        let chunk_oc = (oc_tiles - global_done).min(p_chunk_max);
        let chunk_p_bytes = (chunk_oc * 512) as u32;

        if is_global {
            // GLOCAL path: drain u=4 (MAC_OUT -> ActSRAM sync) into u=1 before every body
            // 0x0090_0000 Param SRAM load whenever engine_init or prior OC tiles left a live
            // 0x0200 token on u=4.
            let drain_u4 = global_done > 0 || knobs.use_engine_init;
            if drain_u4 {
                insts.push(Instruction::dep_first(
                    0x0,
                    0,
                    DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                    DEP_SYNC_MAC_OUT,
                ));
                insts.push(Instruction::dma_sync(4));
            }

            let p_wait = if drain_u4 {
                DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD
            } else {
                DEP_DMA_SYS_LOAD
            };
            insts.push(Instruction::movi_pair(
                reg::PARAM_LINE,
                reg::PARAM_LINES,
                512,
                chunk_oc as u16,
            ));
            insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_SYS_LOAD, p_wait));
            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            insts.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
            let p_dma = insts.len();
            insts.push(Instruction::dma_load_1d(
                reg::PARAM_SOURCE,
                reg::PARAM_PLACE,
                reg::PARAM_LINES,
                reg::PARAM_LINE,
            ));
            patches.dma_load(p_addr, p_dma);
            insts.push(Instruction::movi(reg::PARAM_POINTER, reg0_width_bits)); // first line, with the width bits
            insts.push(Instruction::alu_add_imm(
                reg::PARAM_SOURCE,
                reg::PARAM_SOURCE,
                chunk_p_bytes,
            ));

            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
                DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(1));

            insts.push(Instruction::movi(62, 0));
            let p_sync_sig = if global_done > 0 {
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT
            } else {
                DEP_SYNC_ACT_MAC
            };
            insts.push(Instruction::dep_first(
                0x0,
                0,
                p_sync_sig,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(3));
        } else {
            // SINGLE path: preserve the silicon-verified main@cf330e4 Param SRAM load sequence.
            if global_done > 0 {
                insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
                insts.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
                insts.push(Instruction::dep_first(
                    0x0,
                    0,
                    DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                    DEP_SYNC_MAC_OUT,
                ));
                insts.push(Instruction::dma_sync(4));
            } else {
                insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            }

            let p_wait = if global_done > 0 {
                DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD
            } else {
                DEP_DMA_SYS_LOAD
            };
            let (p_lines, p_line_bytes) = if chunk_oc == 1 {
                (1u16, 4096u16)
            } else {
                (chunk_oc as u16, 512u16)
            };
            insts.push(Instruction::movi_pair(
                reg::PARAM_LINE,
                reg::PARAM_LINES,
                p_line_bytes,
                p_lines,
            ));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
                p_wait,
            ));
            let p_dma = insts.len();
            insts.push(Instruction::dma_load_1d(
                reg::PARAM_SOURCE,
                reg::PARAM_PLACE,
                reg::PARAM_LINES,
                reg::PARAM_LINE,
            ));
            patches.dma_load(p_addr, p_dma);
            insts.push(Instruction::movi(reg::PARAM_POINTER, reg0_width_bits)); // first line, with the width bits
            insts.push(Instruction::alu_add_imm(
                reg::PARAM_SOURCE,
                reg::PARAM_SOURCE,
                chunk_p_bytes,
            ));

            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            insts.push(Instruction::movi(62, 0));
            let p_sync_sig = if global_done > 0 {
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT
            } else {
                DEP_SYNC_ACT_MAC
            };
            insts.push(Instruction::dep_first(
                0x0,
                0,
                p_sync_sig,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(3));
        }

        let chunk_start = global_done;
        let chunk_end = global_done + chunk_oc;
        let mut cur = chunk_start;

        if cur == 0 {
            let is_last = oc_tiles == 1;
            emit_one_oc_tile_step(
                insts, patches, w_addr, out_addr, k_tiles, &k_chunks, knobs, 0, true, false,
                is_last, is_global,
            );
            cur += 1;
        } else {
            let is_last = cur + 1 == oc_tiles;
            emit_one_oc_tile_step(
                insts,
                patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                knobs,
                (cur % 2) as u8,
                false,
                true,
                is_last,
                is_global,
            );
            cur += 1;
        }

        let reserve_last = usize::from(chunk_end == oc_tiles && cur < chunk_end);
        let loop_end_raw = chunk_end - reserve_last;
        if cur < loop_end_raw && (cur % 2 == 1) {
            emit_one_oc_tile_step(
                insts, patches, w_addr, out_addr, k_tiles, &k_chunks, knobs, 1, false, false,
                false, is_global,
            );
            cur += 1;
        }

        let pairs = (loop_end_raw.saturating_sub(cur)) / 2;
        if pairs > 0 {
            let pair_target = (cur + pairs * 2) as u32;
            insts.push(Instruction::movi(reg::LOOP_END, pair_target));
            let loop_pc = (insts.len() * 8) as u32;
            emit_one_oc_tile_step(
                insts, patches, w_addr, out_addr, k_tiles, &k_chunks, knobs, 0, false, false,
                false, is_global,
            );
            emit_one_oc_tile_step(
                insts, patches, w_addr, out_addr, k_tiles, &k_chunks, knobs, 1, false, false,
                false, is_global,
            );
            insts.push(Instruction::branch_lt(reg::STEP, reg::LOOP_END, loop_pc));
            cur += pairs * 2;
        }

        while cur < chunk_end {
            let is_last = cur + 1 == oc_tiles;
            emit_one_oc_tile_step(
                insts,
                patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                knobs,
                (cur % 2) as u8,
                false,
                false,
                is_last,
                is_global,
            );
            cur += 1;
        }

        global_done = chunk_end;
    }
}

/// Emit compact single-core PCIe NPU card instruction stream for `M = 1, K >= 64, N >= 64` GEMM.
#[allow(clippy::too_many_arguments)]
fn emit_general_gemm_m1_stream(
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    p_addr: u64,
    k_pad: usize,
    n_pad: usize,
    bits: u8,
    knobs: Npu40GemmIsaKnobs,
) -> (Vec<Instruction>, Vec<RlcPatch>) {
    let mut insts = Vec::new();
    let mut patches = GemmPatches::default();
    emit_prologue(&mut insts, knobs.start_up());
    emit_general_gemm_m1_body(
        &mut insts,
        &mut patches,
        in_addr,
        out_addr,
        w_addr,
        p_addr,
        0,
        0,
        0,
        k_pad,
        n_pad / 64,
        bits,
        knobs,
        false,
    );
    emit_epilogue(&mut insts);
    (insts, patches.finish())
}

/// Emit single-tile `M x 64 x 64` GEMM stream when `K <= 64 && N <= 64`.
#[allow(clippy::too_many_arguments)]
fn emit_single_tile_stream(
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    p_addr: u64,
    m_rows: u32,
    bits: u8,
    knobs: Npu40GemmIsaKnobs,
) -> (Vec<Instruction>, Vec<RlcPatch>) {
    let mut insts = Vec::new();
    let mut patches = GemmPatches::default();
    emit_prologue(&mut insts, knobs.start_up());

    let in_is_16 = knobs.in_is_16();
    let out_is_16 = knobs.out_is_16();
    let in_bytes = m_rows * knobs.in_tile_bytes();
    let out_bytes = m_rows * knobs.out_tile_bytes();
    let row_stride_val = if in_is_16 || out_is_16 { 64 } else { in_bytes };
    let (w_bytes, _reg6_shift, w_reg6) = gemm_weight_mode(bits, knobs);

    // Load 4096B page of 0xFF44 into Param SRAM 0x0090_0000 via u=1 (r54=0x0060_0040)
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(reg::PARAM_PLACE, SRAM_PARAM_BASE));
    let p_movi = insts.len();
    insts.push(Instruction::movi(
        reg::PARAM_SOURCE,
        (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(
        reg::PARAM_LINE,
        reg::PARAM_LINES,
        4096,
        1,
    ));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD,
        DEP_DMA_SYS_LOAD,
    ));
    let p_dma = insts.len();
    insts.push(Instruction::dma_load_1d(
        reg::PARAM_SOURCE,
        reg::PARAM_PLACE,
        reg::PARAM_LINES,
        reg::PARAM_LINE,
    ));
    patches.movi(p_addr, p_movi);
    patches.dma_load(p_addr, p_dma);

    // Load input activations first (SRAM_08 order: 9, a, d, e)
    insts.push(Instruction::movi(
        reg::INPUT_USERS,
        u32::from(DEP_DMA_ACT_LOAD),
    ));
    insts.push(Instruction::movi(reg::INPUT_PLACE, SRAM_ACT_1A));
    let in_movi = insts.len();
    insts.push(Instruction::movi(
        reg::INPUT_SOURCE,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi(reg::INPUT_SIZE, in_bytes));
    insts.push(Instruction::sram_region(
        0x9,
        0,
        reg::INPUT_USERS,
        0,
        reg::INPUT_PLACE,
        reg::INPUT_SIZE,
    ));
    insts.push(Instruction::movi(54, SRAM_ACT_1A));
    insts.push(Instruction::movi(56, in_bytes));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
    ));
    let in_dma = insts.len();
    insts.push(Instruction::dma_load_1d_contig(
        0,
        reg::INPUT_SOURCE,
        reg::INPUT_SIZE,
        reg::INPUT_PLACE,
    ));
    patches.movi(in_addr, in_movi);
    patches.dma_load(in_addr, in_dma);

    insts.push(Instruction::sram_region(
        0xa,
        0,
        0,
        0,
        reg::INPUT_PLACE,
        reg::INPUT_SIZE,
    ));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_sync(3));

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(reg::WEIGHT_PLACE, SRAM_WEIGHT_B0));
    let w_movi = insts.len();
    insts.push(Instruction::movi(
        reg::WEIGHT_SOURCE,
        (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi(reg::WEIGHT_LINE, w_bytes));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
    ));
    let w_dma = insts.len();
    insts.push(Instruction::dma_load_1d_contig(
        1,
        reg::WEIGHT_SOURCE,
        reg::WEIGHT_LINE,
        reg::WEIGHT_PLACE,
    ));
    patches.movi(w_addr, w_movi);
    patches.dma_load(w_addr, w_dma);

    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
        DEP_SYNC_ACT_MAC,
    ));
    insts.push(Instruction::dma_sync(3));

    insts.push(Instruction::movi(reg::OUTPUT_PLACE, SRAM_ACT_0A));
    insts.push(Instruction::movi(reg::OUTPUT_SIZE, out_bytes));
    insts.push(Instruction::movi_pair(
        reg::OUTPUT_USERS_CALC,
        reg::OUTPUT_USERS_STORE,
        DEP_MAC_OUT,
        DEP_DMA_STORE,
    ));
    insts.push(Instruction::sram_region(
        0xd,
        0,
        reg::OUTPUT_USERS_CALC,
        0,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
    ));

    insts.push(Instruction::movi(51, 1));
    insts.push(Instruction::movi(48, SRAM_ACT_1A));
    insts.push(Instruction::movi(52, in_bytes));
    insts.push(Instruction::movi(50, 1));
    insts.push(Instruction::movi(49, SRAM_ACT_0A));
    insts.push(Instruction::movi(53, out_bytes));
    insts.push(Instruction::movi(58, SRAM_ACT_1A));
    insts.push(Instruction::movi(59, SRAM_ACT_0A));
    insts.push(Instruction::movi(60, row_stride_val));
    insts.push(Instruction::movi(61, row_stride_val));
    insts.push(Instruction::movi(63, knobs.r63_m1()));
    // Hardware-reserved SRAM_08 ch=0xd slot register for MAC_OUT (must match ch=0xd slot=0!)
    insts.push(Instruction::movi(reg::STEP, 0));

    insts.push(Instruction::dep_first(
        0x9,
        0,
        DEP_MAC_ENG,
        DEP_SYNC_ACT_MAC | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
    insts.push(Instruction::dep_first(
        0x5,
        0,
        DEP_MAC_ENG,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(
        0x5,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_first(
        0x3,
        knobs.ch3_commit_flag,
        DEP_MAC_OUT,
        DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dep_last(
        0x3,
        knobs.ch3_commit_flag,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
        DEP_MAC_OUT,
    ));

    insts.push(Instruction::movi(reg::ROWS, m_rows));
    insts.push(Instruction::movi(reg::INPUTS_TOTAL, 64));
    let r_reg9 = if in_is_16 {
        insts.push(Instruction::movi(reg::WIDE_INPUT, knobs.reg9_m1(1)));
        reg::WIDE_INPUT
    } else {
        0u8
    };
    insts.push(Instruction::movi(
        reg::PARAM_POINTER,
        knobs.reg0_width_bits(),
    ));
    insts.push(Instruction::movi(reg::WEIGHT_SELECT, w_reg6));
    insts.push(Instruction::mac_exec_10(
        [
            reg::PARAM_POINTER,
            reg::ROWS,
            1,
            0,
            0,
            reg::INPUTS_TOTAL,
            reg::WEIGHT_SELECT,
            0,
            0,
            r_reg9,
        ],
        0x00,
    ));

    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));

    let out_movi = insts.len();
    insts.push(Instruction::movi(
        reg::OUTPUT_TARGET,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(
        0xe,
        0,
        reg::OUTPUT_USERS_STORE,
        0,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
    ));
    insts.push(Instruction::movi(54, SRAM_ACT_0A));
    insts.push(Instruction::movi(56, out_bytes));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    insts.push(Instruction::dma_store_1d_contig(
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
        reg::OUTPUT_TARGET,
    ));
    patches.movi(out_addr, out_movi);
    patches.dma_store(out_addr, out_dma);

    emit_epilogue(&mut insts);
    (insts, patches.finish())
}

struct GemmData {
    weights: [Vec<u8>; 4],
    params: Vec<u8>,
    base_shift: i32,
    mode: CoreMode,
    bank_interleaved: bool,
}

fn prepare_gemm_data(spec: &Npu40GemmSpec<'_>) -> crate::Result<GemmData> {
    if !matches!(spec.bits, 2 | 4 | 6 | 8) {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!("unsupported bits {} (expected 2, 4, 6, or 8)", spec.bits),
        });
    }
    if !matches!(spec.knobs.in_act_bits, 8 | 16) || !matches!(spec.knobs.out_act_bits, 8 | 16) {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "unsupported activation widths in={} out={} (expected 8 or 16)",
                spec.knobs.in_act_bits, spec.knobs.out_act_bits
            ),
        });
    }
    validate_k_super_chunk_limit(spec.name, spec.knobs.max_k_tiles_per_super_chunk)?;
    if (spec.knobs.in_is_16() || spec.knobs.out_is_16()) && spec.m != 1 {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "A16/O16 GEMM currently supports M=1 decode only (got M={})",
                spec.m
            ),
        });
    }
    if spec.knobs.max_param_oc_tiles_per_chunk == 0
        || spec.knobs.max_param_oc_tiles_per_chunk > MAX_PARAM_OC_TILES_PER_CHUNK
    {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "max_param_oc_tiles_per_chunk={} out of range 1..={MAX_PARAM_OC_TILES_PER_CHUNK} (64 KiB Param SRAM cap)",
                spec.knobs.max_param_oc_tiles_per_chunk
            ),
        });
    }
    if spec.m == 0 || spec.k == 0 || spec.n == 0 {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!("zero GEMM dimension ({}x{}x{})", spec.m, spec.k, spec.n),
        });
    }
    if spec.w_q.len() != spec.n * spec.k || spec.w_scales.len() != spec.n {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: "weight or scale buffer length mismatch".to_string(),
        });
    }
    validate_w6_spec(spec)?;

    let timer = n40c_container::compile_timing::Stage::TilePack.start();
    let k_pad = align_up(spec.k, 64);
    let oc_tiles = spec.n.div_ceil(64);
    let bank_interleaved = k_pad >= 128;
    let mode = match spec.core_mode {
        CoreMode::Global8 if spec.m == 1 && oc_tiles >= 8 => CoreMode::Global8,
        CoreMode::Global8 | CoreMode::Global4 if spec.m == 1 && oc_tiles >= 4 => CoreMode::Global4,
        _ => CoreMode::Single,
    };

    let weights = match mode {
        CoreMode::Global4 | CoreMode::Global8 => {
            // The stripes start on OC tile boundaries, so pack directly into each bank.
            let cores_per_bank = if mode == CoreMode::Global8 { 2 } else { 1 };
            let slices = partition_oc_tiles(oc_tiles, 4 * cores_per_bank);
            std::array::from_fn(|bank| {
                let first = bank * cores_per_bank;
                let last = first + cores_per_bank - 1;
                let start = slices[first].0 * 64;
                let end = ((slices[last].0 + slices[last].1) * 64).min(spec.n);
                pack_weight_rows(
                    &spec.w_q[start * spec.k..end * spec.k],
                    end - start,
                    spec.k,
                    spec.bits,
                    bank_interleaved,
                )
            })
        }
        _ => [
            pack_spec_weights(spec, bank_interleaved),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
    };
    timer.finish_with(|| weights.iter().map(Vec::len).sum());

    let timer = n40c_container::compile_timing::Stage::TilePack.start();
    let bias_vec: Vec<f32> = match spec.bias {
        Some(b) => b.to_vec(),
        None => vec![0.0f32; spec.n],
    };
    if let Some(os) = spec.out_scales
        && os.len() != spec.n
    {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!("out_scales length {} != N {}", os.len(), spec.n),
        });
    }
    let (mut p_bytes, base_shift) = encode_spec_params(spec, &bias_vec)?;
    // Allow knobs.param_shift_offset and O16 d_out=+8 to adjust every tile's byte[496]
    let o16_shift_delta = if spec.knobs.out_is_16() {
        NPU40_O16_SHIFT_DELTA
    } else {
        0
    };
    let shift_delta =
        (spec.knobs.param_shift_offset - NPU40_POST_MAC_SHIFT_OFFSET) + o16_shift_delta;
    if shift_delta != 0 {
        for blk in p_bytes.as_chunks_mut::<512>().0 {
            let shifted = i32::from(blk[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF]) + shift_delta;
            if !(0..=127).contains(&shifted) {
                return Err(TargetError::Lowering {
                    node: spec.name.to_string(),
                    message: format!(
                        "post-MAC byte[511] out of range after shift_delta={shift_delta}: {}",
                        shifted
                    ),
                });
            }
            blk[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF] = shifted as u8;
        }
    }
    fit_post_mac_param_tiles(&mut p_bytes, oc_tiles, spec.knobs, spec.name)?;

    // Pad 0xFF44 params to a 4 KiB page multiple with 4 KiB tail headroom for both Single
    // single-tile / 1-OC-tile loads and Global4/Global8 GCTRL 4 KiB cold broadcast.
    let p_chunk_max = spec
        .knobs
        .max_param_oc_tiles_per_chunk
        .clamp(2, MAX_PARAM_OC_TILES_PER_CHUNK);
    let last_chunk_offset = ((oc_tiles.saturating_sub(1)) / p_chunk_max) * p_chunk_max * 512;
    let min_p_bytes = p_bytes.len().max(last_chunk_offset + 4096);
    let padded_p = align_up(min_p_bytes, 4096);
    p_bytes.resize(padded_p, 0);

    timer.finish(p_bytes.len());
    Ok(GemmData {
        weights,
        params: p_bytes,
        base_shift,
        mode,
        bank_interleaved,
    })
}

/// Prepare the data for another member of a bank with the exact same GEMM layout.
/// The caller compares the resulting span sizes against the validated program's spans.
pub fn pack_npu40_gemm_replacement(
    spec: &Npu40GemmSpec<'_>,
) -> crate::Result<([Vec<u8>; 4], Vec<u8>)> {
    let data = prepare_gemm_data(spec)?;
    Ok((data.weights, data.params))
}

/// Compile one quantized Linear/GEMM projection into a validated, self-contained PCIe NPU card `.n40`.
///
/// Supports `bits = 2` (`W2xA8`), `4` (`W4xA8`), `6` (W6 planes, A16 input), and `8` (`W8xA8`),
/// and `CoreMode::Single`,
/// `CoreMode::Global4` (1-doorbell 4-core Cluster-0 gang-dispatch when `M == 1 && n_pad >= 256`),
/// and `CoreMode::Global8` (2-doorbell 8-core dual-cluster gang-dispatch when `M == 1 && n_pad >= 512`).
pub fn compile_npu40_gemm(spec: &Npu40GemmSpec<'_>) -> crate::Result<N40File> {
    let GemmData {
        weights,
        params: p_bytes,
        base_shift,
        mode: effective_mode,
        bank_interleaved,
    } = prepare_gemm_data(spec)?;
    let timer = n40c_container::compile_timing::Stage::Emit.start();
    let k_pad = align_up(spec.k, 64);
    let mac_k = mac_k_pad(spec.bits, k_pad);
    let n_pad = align_up(spec.n, 64);
    let oc_tiles = n_pad / 64;
    let k_tiles = k_pad / 64;
    let is_single_tile = effective_mode == CoreMode::Single && spec.k <= 64 && spec.n <= 64;
    let in_elem_bytes = usize::from(spec.knobs.in_act_bits / 8);
    let out_elem_bytes = usize::from(spec.knobs.out_act_bits / 8);
    let mut arena = GemmArena::new();
    let in_addr = arena.alloc(spec.m * mac_k * in_elem_bytes, 4096, 1, spec.name)?;
    let out_addr = arena.alloc(spec.m * n_pad * out_elem_bytes, 4096, 2, spec.name)?;
    let tile_bytes = packed_tile_bytes(spec.bits);

    let mut w_bank_addrs = [0; 4];
    let mut w_blobs_raw = Vec::new();
    if effective_mode == CoreMode::Single {
        let [packed, ..] = weights;
        let addr = arena.alloc(packed.len(), 4096, 5, spec.name)?;
        w_bank_addrs.fill(addr);
        w_blobs_raw.push((addr, packed));
    } else {
        for (bank, packed) in weights.into_iter().enumerate() {
            let addr = arena.alloc_in_bank(bank, packed.len(), 4096, 5, spec.name)?;
            w_bank_addrs[bank] = addr;
            w_blobs_raw.push((addr, packed));
        }
    }
    let p_addr = arena.alloc(p_bytes.len(), 4096, 6, spec.name)?;

    type LocFn = fn(u64) -> TargetLoc;
    struct ExecEntry {
        blob: BinBlob,
        patches: Vec<RlcPatch>,
        blob_addr: u64,
        blob_slot: u32,
    }
    let (cores, data_loc, exec_entries): (Vec<CoreConfig>, LocFn, Vec<ExecEntry>) =
        match effective_mode {
            CoreMode::Single => {
                let w_addr = w_bank_addrs[0];
                let (insts, patches) = if is_single_tile {
                    emit_single_tile_stream(
                        in_addr,
                        out_addr,
                        w_addr,
                        p_addr,
                        spec.m as u32,
                        spec.bits,
                        spec.knobs,
                    )
                } else {
                    emit_general_gemm_m1_stream(
                        in_addr, out_addr, w_addr, p_addr, mac_k, n_pad, spec.bits, spec.knobs,
                    )
                };
                let isa_bytes = encode_stream(&insts);
                let isa_len = isa_bytes.len();
                let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6, spec.name)?;
                let boot_bytes =
                    program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false)
                        .to_vec();
                let boot_patch = RlcPatch {
                    base_addr: isa_addr,
                    movi_sites: vec![1],
                    dma_load_sites: vec![6],
                    dma_store_sites: vec![],
                };
                let entries = vec![
                    ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Instructions,
                            vec![single_core_loc(isa_addr)],
                            isa_bytes,
                        ),
                        patches,
                        blob_addr: isa_addr,
                        blob_slot: 0,
                    },
                    ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Bootstrap,
                            vec![single_core_loc(NPU40_IMEM_C0_LOCAL0)],
                            boot_bytes,
                        ),
                        patches: vec![boot_patch],
                        blob_addr: NPU40_IMEM_C0_LOCAL0,
                        blob_slot: 0x14,
                    },
                ];
                (vec![single_core_cfg()], single_core_loc, entries)
            }
            CoreMode::Global4 | CoreMode::Global8 => {
                let is_global8 = effective_mode == CoreMode::Global8;
                let n_clusters = if is_global8 { 2usize } else { 1usize };
                let mode_mask: u32 = if is_global8 { 0x04 } else { 0x03 };
                let isa_slot: u32 = mode_mask;
                let boot_slot: u32 = 0x10 | mode_mask;
                let slices = partition_oc_tiles(oc_tiles, n_clusters * 4);
                let oc_tile_bytes = k_tiles * tile_bytes;
                let mut entries = Vec::with_capacity(n_clusters * 6);
                let mut core_cfgs = Vec::with_capacity(n_clusters * 5);

                for cl in 0..n_clusters {
                    let cluster_id = (cl + 1) as u16;
                    core_cfgs.extend_from_slice(&global_cluster_core_cfgs(cluster_id, mode_mask));
                    let boot_imem = if cl == 0 {
                        NPU40_IMEM_C0_GLOBAL
                    } else {
                        NPU40_IMEM_C1_GLOBAL
                    };

                    let mut raw_locals: Vec<(Vec<Instruction>, Vec<RlcPatch>)> =
                        Vec::with_capacity(4);
                    for c in 0..4 {
                        let slice_idx = cl * 4 + c;
                        let (tile_start, tile_count) = slices[slice_idx];
                        let w_bank = if is_global8 { slice_idx / 2 } else { slice_idx };
                        let bank_tile_lo = if is_global8 {
                            slices[2 * w_bank].0
                        } else {
                            slices[w_bank].0
                        };
                        let core_w_addr = w_bank_addrs[w_bank];
                        let out_byte_off =
                            (tile_start * spec.knobs.out_tile_bytes() as usize) as u32;
                        let w_byte_off = ((tile_start - bank_tile_lo) * oc_tile_bytes) as u32;
                        let p_byte_off = (tile_start * 512) as u32;
                        let mut linsts = Vec::new();
                        let mut lpatches = GemmPatches::default();
                        emit_global_local_prologue(&mut linsts, spec.knobs.start_up());
                        emit_general_gemm_m1_body(
                            &mut linsts,
                            &mut lpatches,
                            in_addr,
                            out_addr,
                            core_w_addr,
                            p_addr,
                            out_byte_off,
                            w_byte_off,
                            p_byte_off,
                            mac_k,
                            tile_count,
                            spec.bits,
                            spec.knobs,
                            true,
                        );
                        emit_global_local_epilogue(&mut linsts, true);
                        raw_locals.push((linsts, lpatches.finish()));
                    }

                    let raw_max_bytes = raw_locals
                        .iter()
                        .map(|(ins, _)| ins.len() * 8)
                        .max()
                        .unwrap_or(4096);
                    let common_len = align_up(raw_max_bytes.max(4096), 4096);
                    let mut local_addrs = [0u64; 4];
                    for (c, (mut linsts, lp)) in raw_locals.into_iter().enumerate() {
                        while linsts.len() * 8 < common_len {
                            linsts.push(Instruction::zero_pad());
                        }
                        let lbytes = encode_stream(&linsts);
                        debug_assert_eq!(lbytes.len(), common_len);
                        let laddr = arena.alloc(common_len, 4096, 6, spec.name)?;
                        local_addrs[c] = laddr;
                        entries.push(ExecEntry {
                            blob: BinBlob::new(
                                BlobKind::Instructions,
                                vec![global_core_loc(1, mode_mask, laddr)],
                                lbytes,
                            ),
                            patches: lp,
                            blob_addr: laddr,
                            blob_slot: isa_slot,
                        });
                    }

                    let (ginsts, gpatches) =
                        emit_global_controller_stream(&local_addrs, common_len, is_global8, cl);
                    let gbytes = encode_stream(&ginsts);
                    let glen = gbytes.len();
                    let gaddr = arena.alloc(align_up(glen, 4096), 4096, 6, spec.name)?;
                    entries.push(ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Instructions,
                            vec![global_core_loc(1, mode_mask, gaddr)],
                            gbytes,
                        ),
                        patches: gpatches,
                        blob_addr: gaddr,
                        blob_slot: isa_slot,
                    });

                    let boot_bytes =
                        program_loader((gaddr - NPU40_DRAM_BASE_ADDR) as u32, glen, true).to_vec();
                    let boot_patch = RlcPatch {
                        base_addr: gaddr,
                        movi_sites: vec![1],
                        dma_load_sites: vec![6],
                        dma_store_sites: vec![],
                    };
                    entries.push(ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Bootstrap,
                            vec![global_core_loc(1, mode_mask, boot_imem)],
                            boot_bytes,
                        ),
                        patches: vec![boot_patch],
                        blob_addr: boot_imem,
                        blob_slot: boot_slot,
                    });
                }

                let mk_data_loc: LocFn = if is_global8 {
                    |addr| global_core_loc(1, 0x04, addr)
                } else {
                    |addr| global_core_loc(1, 0x03, addr)
                };
                (core_cfgs, mk_data_loc, entries)
            }
            _ => unreachable!(),
        };

    timer.finish(0);
    let params_blob_idx = w_blobs_raw.len();
    let mut blobs: Vec<BinBlob> = w_blobs_raw
        .into_iter()
        .map(|(addr, bytes)| BinBlob::new(BlobKind::Weights, vec![data_loc(addr)], bytes))
        .collect();
    blobs.push(BinBlob::new(
        BlobKind::Params,
        vec![data_loc(p_addr)],
        p_bytes,
    ));
    let timer = n40c_container::compile_timing::Stage::Emit.start();

    let tail = if spec.n40_version >= 8 {
        let mut inb = Vec::with_capacity(exec_entries.len());
        for entry in exec_entries {
            inb.push(InbEntry {
                blob: entry.blob,
                regions: arena.regions.clone(),
                patches: entry.patches,
                variant_id: 0,
            });
        }
        let ivg_mode_id: u32 = match effective_mode {
            CoreMode::Global8 | CoreMode::All => 0x84,
            CoreMode::Global4 => 0x83,
            CoreMode::Multi => 0x81,
            CoreMode::Single => 0x80,
        };
        TailSection::V8InbIvg {
            inb,
            ivg: vec![IvgMode {
                mode_id: ivg_mode_id,
                variants: vec![IvgVariant {
                    name: "decode_m1".to_string(),
                    variant_idx: 0,
                    meta: [0, 0, 0, 0],
                    conds: vec![],
                }],
            }],
        }
    } else {
        let mut rlc_groups = Vec::with_capacity(exec_entries.len());
        for entry in exec_entries {
            blobs.push(entry.blob);
            rlc_groups.push(RlcGroup {
                regions: arena.regions.clone(),
                patches: entry.patches,
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: entry.blob_addr,
                    blob_slot: entry.blob_slot,
                }],
            });
        }
        TailSection::V7Rlc(rlc_groups)
    };

    let in_k = if spec.bits == 6 { 2 * spec.k } else { spec.k };
    let in_hwc = [spec.m as u32, 1, in_k as u32];
    let in_hwc_pad = [spec.m as u32, 1, (mac_k * in_elem_bytes) as u32];
    let out_hwc = [spec.m as u32, 1, spec.n as u32];
    let out_hwc_pad = [spec.m as u32, 1, (n_pad * out_elem_bytes) as u32];
    let in_map_len = if spec.knobs.in_is_16() {
        in_hwc_pad[2]
    } else {
        in_hwc[2]
    };
    let out_map_len = if spec.knobs.out_is_16() {
        out_hwc_pad[2]
    } else {
        out_hwc[2]
    };

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![data_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: in_hwc,
        logical_shape: in_hwc,
        padded_shape: in_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![spec.in_scale],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            in_hwc[0],
            in_hwc[1],
            in_hwc_pad[1],
            in_map_len,
        )),
    };
    ipt.recompute_checksums();

    let mut opt = TensorDesc {
        name: "output".to_string(),
        locs: vec![data_loc(out_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: if spec.out_scales.is_some() {
            0x0003
        } else {
            0x0002
        },
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: out_hwc,
        logical_shape: out_hwc,
        padded_shape: out_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: match spec.out_scales {
            Some(os) => os.to_vec(),
            None => vec![spec.out_scale],
        },
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            out_hwc[0],
            out_hwc[1],
            out_hwc_pad[1],
            out_map_len,
        )),
    };
    opt.recompute_checksums();

    let sim_plan = SimPlan {
        paired_shifts: true,
        in_act_bits: spec.knobs.in_act_bits,
        out_act_bits: spec.knobs.out_act_bits,
        input_vid: 0,
        input_vids: Vec::new(),
        output_vid: 1,
        output_vids: vec![1],
        addresses: vec![],
        input_shape: vec![spec.m, spec.k],
        input_shapes: Vec::new(),
        output_shape: vec![spec.m, spec.n],
        input_scale: spec.in_scale,
        input_scales: Vec::new(),
        output_scale: spec.out_scale,
        params_blob_idx: Some(params_blob_idx),
        lut_blob_idx: None,
        ops: vec![SimOp {
            name: spec.name.to_string(),
            inputs: vec![0],
            output: 1,
            out_shape: vec![spec.m, spec.n],
            in_scale: spec.in_scale,
            out_scale: spec.out_scale,
            kind: SimOpKind::Linear {
                weight_blob_idx: 0,
                param_byte_offset: 0,
                base_shift,
                lut_byte_offset: None,
                oc: spec.n,
                ic: spec.k,
                bits: spec.bits,
                bank_interleaved,
                act: FusedAct::None,
                w_scales: spec.w_scales.to_vec(),
                smooth_scales: None,
            },
        }],
    };

    let mut sim_val = serde_json::to_value(&sim_plan).unwrap_or(serde_json::Value::Null);
    if spec.bits == 6
        && let Some(obj) = sim_val.as_object_mut()
    {
        obj.insert("w6_planes_v1".to_string(), w6_planes_meta(spec.k));
    }

    let mma_json = serde_json::json!({
        // Populate non-null recurrentStates and srcShapeMap for N40v7 metadata readers while
        // preserving the native n40c-llm source tag (not claiming ONNX origin).
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-llm",
            "srcShapeMap": {
                "input": [1, in_hwc[0], in_hwc[1], in_hwc[2]],
                "output": [1, out_hwc[0], out_hwc[1], out_hwc[2]],
            },
            "projectionName": spec.name,
        },
        "provenance": {
            "compiler": "npu40-open-compiler/n40c",
            "version": "0.1.0",
            "targetDevice": "npu40-r2",
            "bits": spec.bits,
            "mode": format!("{effective_mode:?}"),
        },
        "sg1": {
            "bundleIndex": 0,
            "inputList": ["input"],
            "isUnsupported": false,
            "layerName": "sg1",
            "layerType": "DeepLearning",
            "outputList": ["output"],
            "removeActList": [],
        },
        "n40c_sim": sim_val,
    });

    let mut file = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: spec.n40_version,
            target_arch: TARGET_ARCH_NPU40_R2,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000003",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000003",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: if spec.n40_version >= 8 {
            Some([0u8; 20])
        } else {
            None
        },
        bundles: vec![Bundle {
            mta: [0, 0],
            cores,
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs,
            rmi: vec![
                RmiEntry {
                    id: 16,
                    index: 0,
                    scale: 1.0,
                    zero_point: 0,
                },
                RmiEntry {
                    id: 17,
                    index: 1,
                    scale: 1.0,
                    zero_point: 0,
                },
            ],
            cad: vec![],
            tail,
        }],
    };
    timer.finish_with(|| instruction_bytes(&file));
    // The tensor, MMA and blob constructors have already computed their checksums.
    file.update_file_checksum();
    Ok(file)
}

fn instruction_bytes(file: &N40File) -> usize {
    let bundle = &file.bundles[0];
    let blobs = bundle
        .blobs
        .iter()
        .filter(|blob| matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap))
        .map(|blob| blob.data.len())
        .sum::<usize>();
    blobs
        + match &bundle.tail {
            TailSection::V8InbIvg { inb, .. } => {
                inb.iter().map(|entry| entry.blob.data.len()).sum()
            }
            _ => 0,
        }
}

/// Physical capacity of each local ActSRAM slot (`0A..2B`, `128 KiB` each).
pub const MAX_ACTSRAM_SLOT_BYTES: u32 = 128 * 1024;

/// DDR activation memory layout for batched (`M >= 1`) GEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BatchedActLayout {
    /// Planar tile-major layout per parity bank and super-chunk:
    /// `[parity][super_chunk][k_in_chunk_parity][HI: M x 64 B][LO: M x 64 B]` for A16, or
    /// `[parity][super_chunk][k_in_chunk_parity][M x 64 B]` for A8. Matches `MAC_EXEC`
    /// `r60 = r61 = M * 64` and `r63 = ((out_is_16 ? M : 0) << 16) | (in_is_16 ? M : 0)` directly
    /// with contiguous `<= 4 KiB` DMA bursts and supports both resident (`<= 128 KiB/slot`) and
    /// per-super-chunk ActSRAM reload (`> 128 KiB/slot`) modes identically.
    #[default]
    PlanarTileMajor,
    /// Legacy contiguous row-major `[M, T, X]` in DDR (kept for compatibility / diagnostics).
    RowMajor,
    /// Legacy pre-split parity/super-chunk row layout `[parity][super_chunk][row][j][X]`.
    ParityChunkRow,
    /// Legacy tile-major `[q, M, X]` gathered from row-major DDR.
    TileMajor,
}

/// Configuration knobs for [`compile_npu40_gemm_batched`].
#[derive(Debug, Clone, Default)]
pub struct BatchedGemmKnobs {
    /// Input activation layout in DDR and ActSRAM.
    pub act_layout: BatchedActLayout,
    /// Optional explicit override for MAC `r60` input K-tile stride (defaults to `M * 64`).
    pub r60_override: Option<u32>,
    /// Optional explicit override for MAC `r61` output stride (defaults to `M * 64`).
    pub r61_override: Option<u32>,
    /// Optional pre-encoded `0xFF44` parameter tiles (`oc_tiles * 512` bytes) for deterministic
    /// micro-probes.
    pub raw_params_override: Option<Vec<u8>>,
    /// When `true` on a `Global8` multi-variant carrier, emit the `M = 1` (`decode_m1`) variant in
    /// 1-doorbell 4-core `Global4` mode reading all 4 shared `@WEG` DDR banks, while keeping
    /// batched `prefill_m{M}` variants in full 8-core `Global8` mode (`0 B` extra weights).
    pub decode_global4: bool,
}

/// Compute the maximum K-tiles per super-chunk that respects both `max_k_tiles_per_super_chunk`
/// (Weight SRAM `128 KiB` budget) and the physical `128 KiB` per-slot ActSRAM budget for `m_rows`.
pub const fn batched_super_chunk_lim(m_rows: u32, in_tile_bytes: u32, max_k_tiles: usize) -> u32 {
    let w_lim = if max_k_tiles < 2 {
        2u32
    } else {
        max_k_tiles as u32
    };
    let row_tile = m_rows.saturating_mul(in_tile_bytes);
    if row_tile == 0 {
        return w_lim;
    }
    let max_even_in_slot = MAX_ACTSRAM_SLOT_BYTES / row_tile;
    let act_lim = max_even_in_slot.saturating_mul(2);
    if act_lim < 2 {
        2
    } else if act_lim < w_lim {
        act_lim
    } else {
        w_lim
    }
}

/// Factor a 64-byte-aligned contiguous DMA transfer into `(lines, line_len)` with
/// `line_len <= 4096` and maximal burst length.
#[inline]
fn contiguous_dma_2d_shape(total_bytes: u32) -> (u32, u32) {
    debug_assert!(total_bytes > 0 && total_bytes.is_multiple_of(64));
    if total_bytes <= 4096 {
        (1, total_bytes)
    } else if total_bytes.is_multiple_of(4096) {
        (total_bytes / 4096, 4096)
    } else if total_bytes.is_multiple_of(2048) {
        (total_bytes / 2048, 2048)
    } else if total_bytes.is_multiple_of(1024) {
        (total_bytes / 1024, 1024)
    } else if total_bytes.is_multiple_of(512) {
        (total_bytes / 512, 512)
    } else if total_bytes.is_multiple_of(256) {
        (total_bytes / 256, 256)
    } else if total_bytes.is_multiple_of(128) {
        (total_bytes / 128, 128)
    } else {
        (total_bytes / 64, 64)
    }
}

/// Validate a batched row count `m_rows` against the physical 128 KiB per-slot ActSRAM limit,
/// 16-bit `r63` half-word packing, and `u32` DDR/DMA byte-offset arithmetic.
fn validate_batched_m_rows(
    name: &str,
    m_rows: usize,
    k_pad: usize,
    n_pad: usize,
    knobs: Npu40GemmIsaKnobs,
) -> crate::Result<(usize, usize)> {
    if m_rows == 0 || m_rows > usize::from(u16::MAX) {
        return Err(TargetError::Lowering {
            node: name.to_string(),
            message: format!("batched row count {m_rows} out of range 1..={}", u16::MAX),
        });
    }
    let in_tile_bytes = knobs.in_tile_bytes() as usize;
    let out_tile_bytes = knobs.out_tile_bytes() as usize;
    let in_slot_bytes = m_rows
        .checked_mul(in_tile_bytes)
        .ok_or_else(|| TargetError::Lowering {
            node: name.to_string(),
            message: format!("batched input tile byte size overflow for M={m_rows}"),
        })?;
    if in_slot_bytes > MAX_ACTSRAM_SLOT_BYTES as usize {
        return Err(TargetError::Lowering {
            node: name.to_string(),
            message: format!(
                "batched input tile ({m_rows} rows x {in_tile_bytes} B = {in_slot_bytes} B) exceeds 128 KiB ActSRAM slot limit"
            ),
        });
    }
    let out_slot_bytes =
        m_rows
            .checked_mul(out_tile_bytes)
            .ok_or_else(|| TargetError::Lowering {
                node: name.to_string(),
                message: format!("batched output tile byte size overflow for M={m_rows}"),
            })?;
    if out_slot_bytes > MAX_ACTSRAM_SLOT_BYTES as usize {
        return Err(TargetError::Lowering {
            node: name.to_string(),
            message: format!(
                "batched output tile ({m_rows} rows x {out_tile_bytes} B = {out_slot_bytes} B) exceeds 128 KiB ActSRAM slot limit"
            ),
        });
    }
    let in_elem_bytes = usize::from(knobs.in_act_bits / 8);
    let out_elem_bytes = usize::from(knobs.out_act_bits / 8);
    let total_in_bytes = m_rows
        .checked_mul(k_pad)
        .and_then(|v| v.checked_mul(in_elem_bytes))
        .filter(|&v| u32::try_from(v).is_ok())
        .ok_or_else(|| TargetError::Lowering {
            node: name.to_string(),
            message: format!("batched input buffer size overflow for M={m_rows}, k_pad={k_pad}"),
        })?;
    let total_out_bytes = m_rows
        .checked_mul(n_pad)
        .and_then(|v| v.checked_mul(out_elem_bytes))
        .filter(|&v| u32::try_from(v).is_ok())
        .ok_or_else(|| TargetError::Lowering {
            node: name.to_string(),
            message: format!("batched output buffer size overflow for M={m_rows}, n_pad={n_pad}"),
        })?;
    Ok((total_in_bytes, total_out_bytes))
}

/// Pack logical row-major activation bytes `[M, T, X]` into [`BatchedActLayout::PlanarTileMajor`]
/// order `[parity][super_chunk][j][HI: M x 64 B][LO: M x 64 B]` (for A16) or
/// `[parity][super_chunk][j][M x 64 B]` (for A8).
pub fn pack_batched_activations_planar_tile_major(
    row_major: &[u8],
    m_rows: usize,
    k_tiles: usize,
    in_is_16: bool,
    super_lim: usize,
) -> Vec<u8> {
    let tile_bytes = if in_is_16 { 128usize } else { 64usize };
    let expected = m_rows * k_tiles * tile_bytes;
    assert_eq!(row_major.len(), expected);
    let mut k_chunks = Vec::new();
    let mut rem = k_tiles;
    while rem > 0 {
        let take = rem.min(super_lim.max(2));
        k_chunks.push(take);
        rem -= take;
    }
    let mut out = Vec::with_capacity(expected);
    for parity in 0..2usize {
        let mut s = 0usize;
        for &c in &k_chunks {
            let even_c = c.div_ceil(2);
            let q = if parity == 0 { even_c } else { c - even_c };
            for j in 0..q {
                let kt = s + parity + 2 * j;
                if in_is_16 {
                    // HI plane: M x 64 B
                    for row in 0..m_rows {
                        let src_off = (row * k_tiles + kt) * 128;
                        out.extend_from_slice(&row_major[src_off..src_off + 64]);
                    }
                    // LO plane: M x 64 B
                    for row in 0..m_rows {
                        let src_off = (row * k_tiles + kt) * 128 + 64;
                        out.extend_from_slice(&row_major[src_off..src_off + 64]);
                    }
                } else {
                    for row in 0..m_rows {
                        let src_off = (row * k_tiles + kt) * 64;
                        out.extend_from_slice(&row_major[src_off..src_off + 64]);
                    }
                }
            }
            s += c;
        }
    }
    assert_eq!(out.len(), expected);
    out
}

/// Pack logical row-major output bytes `[M, U, Y]` into contiguous per-OC-tile planar DDR layout
/// `[U][HI: M x 64 B][LO: M x 64 B]` (O16) or `[U][M x 64 B]` (O8), matching `DMA(5)` output of
/// [`compile_npu40_gemm_batched`].
pub fn pack_batched_output_planar_per_oc_tile(
    row_major: &[u8],
    m_rows: usize,
    oc_tiles: usize,
    out_is_16: bool,
) -> Vec<u8> {
    let tile_bytes = if out_is_16 { 128usize } else { 64usize };
    let expected = m_rows * oc_tiles * tile_bytes;
    assert_eq!(row_major.len(), expected);
    let mut out = Vec::with_capacity(expected);
    for t in 0..oc_tiles {
        if out_is_16 {
            for row in 0..m_rows {
                let src_off = (row * oc_tiles + t) * 128;
                out.extend_from_slice(&row_major[src_off..src_off + 64]);
            }
            for row in 0..m_rows {
                let src_off = (row * oc_tiles + t) * 128 + 64;
                out.extend_from_slice(&row_major[src_off..src_off + 64]);
            }
        } else {
            for row in 0..m_rows {
                let src_off = (row * oc_tiles + t) * 64;
                out.extend_from_slice(&row_major[src_off..src_off + 64]);
            }
        }
    }
    assert_eq!(out.len(), expected);
    out
}

/// Inverse of [`pack_batched_output_planar_per_oc_tile`]: unpack `[U][HI: M x 64 B][LO: M x 64 B]`
/// (O16) or `[U][M x 64 B]` (O8) back to logical row-major `[M, U, Y]`.
pub fn unpack_batched_output_planar_per_oc_tile(
    planar: &[u8],
    m_rows: usize,
    oc_tiles: usize,
    out_is_16: bool,
) -> Vec<u8> {
    let tile_bytes = if out_is_16 { 128usize } else { 64usize };
    let expected = m_rows * oc_tiles * tile_bytes;
    assert_eq!(planar.len(), expected);
    let mut out = vec![0u8; expected];
    let oc_bytes = m_rows * tile_bytes;
    for t in 0..oc_tiles {
        let base = t * oc_bytes;
        if out_is_16 {
            let lo_base = base + m_rows * 64;
            for row in 0..m_rows {
                let dst_off = (row * oc_tiles + t) * 128;
                out[dst_off..dst_off + 64]
                    .copy_from_slice(&planar[base + row * 64..base + (row + 1) * 64]);
                out[dst_off + 64..dst_off + 128]
                    .copy_from_slice(&planar[lo_base + row * 64..lo_base + (row + 1) * 64]);
            }
        } else {
            for row in 0..m_rows {
                let dst_off = (row * oc_tiles + t) * 64;
                out[dst_off..dst_off + 64]
                    .copy_from_slice(&planar[base + row * 64..base + (row + 1) * 64]);
            }
        }
    }
    out
}

/// Pack logical row-major activation bytes `[M, T, X]` into [`BatchedActLayout::ParityChunkRow`]
/// order `[parity][super_chunk][row][j][X]` (kept for backward compatibility / diagnostics).
pub fn pack_batched_activations_parity_chunk_row(
    row_major: &[u8],
    m_rows: usize,
    k_tiles: usize,
    tile_bytes: usize,
    super_lim: usize,
) -> Vec<u8> {
    let expected = m_rows * k_tiles * tile_bytes;
    assert_eq!(row_major.len(), expected);
    let mut k_chunks = Vec::new();
    let eff_lim = super_lim.clamp(2, PACKED_WEIGHT_SUPER_TILE_K as usize);
    let mut pack_base = 0usize;
    while pack_base < k_tiles {
        let pack_len = (k_tiles - pack_base).min(PACKED_WEIGHT_SUPER_TILE_K as usize);
        let mut sub_start = 0usize;
        while sub_start < pack_len {
            let take = (pack_len - sub_start).min(eff_lim);
            k_chunks.push(take);
            sub_start += take;
        }
        pack_base += pack_len;
    }
    let mut out = Vec::with_capacity(expected);
    for parity in 0..2usize {
        let mut s = 0usize;
        for &c in &k_chunks {
            let even_c = c.div_ceil(2);
            let q = if parity == 0 { even_c } else { c - even_c };
            for row in 0..m_rows {
                for j in 0..q {
                    let kt = s + parity + 2 * j;
                    let src_off = (row * k_tiles + kt) * tile_bytes;
                    out.extend_from_slice(&row_major[src_off..src_off + tile_bytes]);
                }
            }
            s += c;
        }
    }
    assert_eq!(out.len(), expected);
    out
}

/// One execution K-chunk paired cleanly against `pack_weights_npu40_*`'s fixed 32-tile packed
/// super-tile layout (`[even_0..pack_even, odd_0..pack_odd]`).
///
/// When `parity_pass` is `None` (`M <= 64` or all A8), the full 32-tile packed block fits inside
/// one ActSRAM Bank A + Bank B pair and executes Pass A (all even tiles) then Pass B (all odd
/// tiles). When `M > 64` with A16 overflows a single 128 KiB parity slot, the block splits into
/// ordered single-parity sub-passes: all even sub-passes first (`Some(0)`), then all odd
/// sub-passes (`Some(1)`), preserving the exact decode `0,2,...,30, 1,3,...,31` reduction and
/// signed 30-bit accumulator saturation order while using one contiguous Weight DMA per sub-pass.
#[derive(Clone, Copy, Debug)]
struct BatchedKChunk {
    chunk_tiles: u32,
    /// Weight width of this chunk's plane (`2`, `4` or `8`; a W6 GEMM has W4 then W2 chunks).
    bits: u8,
    even_tiles: u32,
    odd_tiles: u32,
    /// `None` = combined even+odd 32-tile block; `Some(0)` = even-only sub-pass; `Some(1)` = odd-only sub-pass.
    parity_pass: Option<u8>,
    /// Relative byte offset from `WEIGHT_SOURCE` (current 32-tile packed block base) to this chunk's
    /// contiguous weight run.
    w_rel_bytes: u32,
    /// Bytes to advance `WEIGHT_SOURCE` after this chunk (`pack_len * tile_bytes` on the last sub-pass of
    /// each 32-tile packed block, `0` on earlier sub-passes of the same packed block).
    advance_w_bytes: u32,
}

/// Build the batched K-chunk list for a GEMM whose MAC sees `k_tiles` input tiles. Each weight
/// plane ([`weight_planes`]: one for W2/W4/W8, a W4 then a W2 plane for W6) is chunked on its own
/// fixed 32-tile packed super-tiles, so no chunk straddles a plane boundary.
fn build_batched_k_chunks(
    k_tiles: u32,
    m_rows: u32,
    in_tile_bytes: u32,
    bits: u8,
    knobs: Npu40GemmIsaKnobs,
) -> Vec<BatchedKChunk> {
    let mut chunks = Vec::new();
    for (plane_tiles, plane_bits) in weight_planes(bits, k_tiles) {
        let (tile_bytes, _, _) = gemm_weight_mode(plane_bits, knobs);
        push_batched_plane_chunks(
            &mut chunks,
            plane_tiles,
            plane_bits,
            m_rows,
            in_tile_bytes,
            tile_bytes,
        );
    }
    chunks
}

/// K tiles of a [`compile_npu40_gemm_batched`] schedule in the order in which the MAC adds them.
/// Weights of 6 bits are out: their two planes each go through all tiles.
pub(crate) fn batched_tile_order(
    k_tiles: u32,
    m_rows: u32,
    bits: u8,
    knobs: Npu40GemmIsaKnobs,
) -> Vec<usize> {
    assert_ne!(bits, 6, "a W6 schedule has two weight planes");
    let (tile_bytes, _, _) = gemm_weight_mode(bits, knobs);
    let chunks = build_batched_k_chunks(k_tiles, m_rows, knobs.in_tile_bytes(), bits, knobs);
    let mut passes: Vec<Vec<usize>> = Vec::new();
    let mut base = 0;
    for chunk in chunks {
        // Weights lie in blocks of the even, then the odd tiles.
        let block_even = (k_tiles - base).min(PACKED_WEIGHT_SUPER_TILE_K).div_ceil(2);
        let mut slot = chunk.w_rel_bytes / tile_bytes;
        for take in [chunk.even_tiles, chunk.odd_tiles] {
            let tile = |slot| {
                if slot < block_even {
                    2 * slot
                } else {
                    2 * (slot - block_even) + 1
                }
            };
            if take > 0 {
                passes.push(
                    (slot..slot + take)
                        .map(|s| (base + tile(s)) as usize)
                        .collect(),
                );
            }
            slot += take;
        }
        base += chunk.advance_w_bytes / tile_bytes;
    }
    let last = passes.len().saturating_sub(1);
    passes
        .iter()
        .enumerate()
        .flat_map(|(i, pass)| {
            n40c_sim::gemm_tile_order(pass.len(), knobs.in_is_16(), i == last).map(|at| pass[at])
        })
        .collect()
}

fn push_batched_plane_chunks(
    chunks: &mut Vec<BatchedKChunk>,
    k_tiles: u32,
    bits: u8,
    m_rows: u32,
    in_tile_bytes: u32,
    tile_bytes: u32,
) {
    let pack_lim = PACKED_WEIGHT_SUPER_TILE_K;
    let row_tile = m_rows.saturating_mul(in_tile_bytes).max(1);
    let max_per_parity = (MAX_ACTSRAM_SLOT_BYTES / row_tile).max(1);
    let mut pack_base = 0u32;
    while pack_base < k_tiles {
        let pack_len = (k_tiles - pack_base).min(pack_lim);
        let pack_even = pack_len.div_ceil(2);
        let pack_odd = pack_len - pack_even;
        if pack_even <= max_per_parity {
            chunks.push(BatchedKChunk {
                chunk_tiles: pack_len,
                bits,
                even_tiles: pack_even,
                odd_tiles: pack_odd,
                parity_pass: None,
                w_rel_bytes: 0,
                advance_w_bytes: pack_len * tile_bytes,
            });
        } else {
            // Preserve exact decode reduction order: all even tiles of the 32-tile block first,
            // then all odd tiles, split evenly across ActSRAM-bounded single-parity sub-passes.
            let n_even_sub = pack_even.div_ceil(max_per_parity);
            let even_step = pack_even.div_ceil(n_even_sub);
            let mut off = 0u32;
            while off < pack_even {
                let take = (pack_even - off).min(even_step);
                let is_last_block_sub = pack_odd == 0 && (off + take == pack_even);
                chunks.push(BatchedKChunk {
                    chunk_tiles: take,
                    bits,
                    even_tiles: take,
                    odd_tiles: 0,
                    parity_pass: Some(0),
                    w_rel_bytes: off * tile_bytes,
                    advance_w_bytes: if is_last_block_sub {
                        pack_len * tile_bytes
                    } else {
                        0
                    },
                });
                off += take;
            }
            if pack_odd > 0 {
                let n_odd_sub = pack_odd.div_ceil(max_per_parity);
                let odd_step = pack_odd.div_ceil(n_odd_sub);
                let mut odd_off = 0u32;
                while odd_off < pack_odd {
                    let take = (pack_odd - odd_off).min(odd_step);
                    let is_last_block_sub = odd_off + take == pack_odd;
                    chunks.push(BatchedKChunk {
                        chunk_tiles: take,
                        bits,
                        even_tiles: 0,
                        odd_tiles: take,
                        parity_pass: Some(1),
                        w_rel_bytes: (pack_even + odd_off) * tile_bytes,
                        advance_w_bytes: if is_last_block_sub {
                            pack_len * tile_bytes
                        } else {
                            0
                        },
                    });
                    odd_off += take;
                }
            }
        }
        pack_base += pack_len;
    }
}

/// The worker keeps whole pairs of passes. When the workers of a bank divide
/// the rows, each visits all the bank's output groups in the same order.
#[derive(Clone, Copy)]
struct PromptReuse {
    full_rows: u32,
    first_row: u32,
    split: bool,
    chunks_per_pair: usize,
}

impl PromptReuse {
    fn plan(
        spec: &Npu40GemmSpec<'_>,
        batched: &BatchedGemmKnobs,
        rows: usize,
        mac_k: usize,
        groups: usize,
        workers: usize,
    ) -> Option<Self> {
        let knobs = spec.knobs;
        if !knobs.reuse_prompt_inputs
            || !matches!(rows, 2..=64 | 128)
            || !matches!(spec.bits, 4 | 6 | 8)
            || !knobs.in_is_16()
            || !knobs.out_is_16()
            || batched.act_layout != BatchedActLayout::PlanarTileMajor
            || batched.r60_override.is_some()
            || batched.r61_override.is_some()
        {
            return None;
        }
        let tiles = mac_k / 64;
        let slot = MAX_ACTSRAM_SLOT_BYTES as usize;
        // At M=128 four slots hold one complete block, or two blocks if
        // two workers in each bank split the rows.
        if rows == 128 && !matches!(tiles, 32 | 64) {
            return None;
        }
        if tiles.div_ceil(2) * rows * 128 <= slot {
            return None; // The existing two-slot preload already reads each tile once.
        }
        let chunks = build_batched_k_chunks(tiles as u32, rows as u32, 128, spec.bits, knobs);
        let capacity = |m: usize| slot / (16 * m * 128);
        let panel = knobs
            .max_param_oc_tiles_per_chunk
            .min(MAX_PARAM_OC_TILES_PER_CHUNK);

        let plan = |split| {
            let local_rows = if split { rows.div_ceil(2) } else { rows };
            let chunks_per_pair = capacity(local_rows);
            // Reuse only inputs that stay resident as a whole. Passing the rest through a
            // shared region needs more than the four region numbers that have run cleanly.
            if rows <= 64 && chunks.len() > 2 * chunks_per_pair {
                return None;
            }
            let max_groups = groups.div_ceil(workers) * if split { 2 } else { 1 };
            if max_groups > panel {
                return None;
            }
            let pinned: usize = if rows == 128 {
                tiles
            } else {
                chunks
                    .iter()
                    .take(2 * chunks_per_pair)
                    .map(|chunk| chunk.chunk_tiles as usize)
                    .sum()
            };
            let copies = if split { workers / 2 } else { workers };
            let saved = groups.saturating_sub(copies) * pinned * rows * 128;
            let extra = if split {
                groups * spec.k.div_ceil(64) * packed_tile_bytes(spec.bits)
            } else {
                0
            };
            (saved > extra).then_some((
                saved.saturating_sub(extra),
                Self {
                    full_rows: rows as u32,
                    first_row: 0,
                    split,
                    chunks_per_pair,
                },
            ))
        };
        // Splitting rows halves the input copies but reads the weights twice.
        if rows == 128 {
            let split = if workers == 8 && tiles == 64 {
                plan(true)
            } else {
                None
            };
            let unsplit = if tiles == 32 && spec.bits != 6 {
                plan(false)
            } else {
                None
            };
            return [split, unsplit]
                .into_iter()
                .flatten()
                .max_by_key(|(saved, _)| *saved)
                .map(|(_, plan)| plan);
        }
        if workers == 8 && chunks.len() > 2 * capacity(rows) {
            return plan(true).or_else(|| plan(false)).map(|(_, plan)| plan);
        }
        plan(false).map(|(_, plan)| plan)
    }

    fn worker(mut self, index: usize) -> Self {
        if self.split && index % 2 == 1 {
            self.first_row = self.full_rows.div_ceil(2);
        }
        self
    }

    fn rows(self) -> u32 {
        if self.split {
            self.full_rows
                .div_ceil(2)
                .min(self.full_rows - self.first_row)
        } else {
            self.full_rows
        }
    }
}

/// Load one parity of a packed block. A row split gathers the same rows
/// from every high and low plane into consecutive local lines.
#[allow(clippy::too_many_arguments)]
fn load_batched_pass(
    insts: &mut Vec<Instruction>,
    patches: &mut GemmPatches,
    in_addr: u64,
    offset: u32,
    place: u32,
    bytes: u32,
    slot: u32,
    reuse: Option<PromptReuse>,
    wait_for_read: bool,
) {
    let (source, lines, line, stride) = if let Some(p) = reuse.filter(|p| p.split) {
        let line = p.rows() * 64;
        let source = (offset / line) * (p.full_rows * 64) + p.first_row * 64;
        (source, bytes / line, line, reg::INPUT_STEP)
    } else {
        let (lines, line) = contiguous_dma_2d_shape(bytes);
        (offset, lines, line, reg::INPUT_LINE)
    };
    insts.push(Instruction::movi(reg::INPUT_PLACE, place));
    let in_movi = insts.len();
    insts.push(Instruction::movi(
        reg::INPUT_SOURCE,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + source,
    ));
    insts.push(Instruction::movi(reg::INPUT_LINE, line));
    insts.push(Instruction::movi(reg::INPUT_LINES, lines));
    insts.push(Instruction::movi(reg::INPUT_SIZE, bytes));
    let slot_reg = if slot <= 1 {
        slot as u8
    } else {
        insts.push(Instruction::movi(reg::INPUT_SLOT, slot));
        reg::INPUT_SLOT
    };
    insts.push(Instruction::sram_region(
        0x9,
        slot_reg,
        reg::INPUT_USERS,
        0,
        reg::INPUT_PLACE,
        reg::INPUT_SIZE,
    ));
    insts.push(Instruction::movi(54, place));
    insts.push(Instruction::movi(56, bytes));
    insts.push(Instruction::movi(62, slot));
    let wait = if wait_for_read { DEP_MAC0 } else { 0 };
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | wait,
    ));
    let in_dma = insts.len();
    insts.push(Instruction::dma_2d(
        0,
        reg::INPUT_SOURCE,
        stride,
        reg::INPUT_LINE,
        reg::INPUT_LINES,
        reg::INPUT_PLACE,
        reg::INPUT_LINE,
        8,
        0,
    ));
    patches.movi(in_addr, in_movi);
    patches.dma_load(in_addr, in_dma);
    insts.push(Instruction::sram_region(
        0xa,
        slot_reg,
        0,
        0,
        reg::INPUT_PLACE,
        reg::INPUT_SIZE,
    ));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_sync(3));
}

#[allow(clippy::too_many_arguments)]
fn emit_one_oc_tile_step_batched(
    insts: &mut Vec<Instruction>,
    patches: &mut GemmPatches,
    in_addr: u64,
    w_addr: u64,
    out_addr: u64,
    m_rows: u32,
    k_tiles: u32,
    k_chunks: &[BatchedKChunk],
    even_total_bytes: u32,
    act_reload_per_chunk: bool,
    reuse: Option<PromptReuse>,
    knobs: Npu40GemmIsaKnobs,
    bank_parity: u8,
    is_first_global: bool,
    wait_param_reload: bool,
    is_last_global: bool,
    is_global: bool,
) {
    let in_is_16 = knobs.in_is_16();
    let in_tile_bytes = knobs.in_tile_bytes();
    let out_tile_bytes = knobs.out_tile_bytes();
    let out_sram_bytes = m_rows * out_tile_bytes;
    let r_reg9 = if in_is_16 { reg::WIDE_INPUT } else { 0u8 };
    let act_bank_a = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2A
    } else {
        SRAM_ACT_1A
    };
    let act_bank_b = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2B
    } else {
        SRAM_ACT_1B
    };
    let streaming =
        reuse.is_some_and(|p| p.full_rows <= 64 && k_chunks.len() > 2 * p.chunks_per_pair);
    let out_sram = if bank_parity == 0 || streaming {
        SRAM_ACT_0A
    } else {
        SRAM_ACT_0B
    };

    if !act_reload_per_chunk {
        insts.push(Instruction::movi(reg::OUTPUT_PLACE, out_sram));
        insts.push(Instruction::sram_region(
            0xd,
            reg::STEP,
            reg::OUTPUT_USERS_CALC,
            0,
            reg::OUTPUT_PLACE,
            reg::OUTPUT_SIZE,
        ));
    }

    let mut k_acc_start = 0u32;
    let mut act_off_a = 0u32;
    let mut act_off_b = 0u32;
    let mut single_parity_slot = 0usize;

    for (ci, &chunk) in k_chunks.iter().enumerate() {
        let is_first_chunk = ci == 0;
        let is_last_chunk = ci + 1 == k_chunks.len();
        let chunk_tiles = chunk.chunk_tiles;
        // Each chunk carries its own weight width (a W6 GEMM runs W4 chunks, then W2 chunks).
        let (tile_bytes, reg6_shift, reg6_flag) = gemm_weight_mode(chunk.bits, knobs);

        let w_bank_idx = if k_chunks.len().is_multiple_of(2) {
            ci % 2
        } else {
            (usize::from(bank_parity) + ci) % 2
        };
        let w_bank_off: u32 = if w_bank_idx == 0 { 0 } else { 0x0002_0000 };
        let w_sram_dst = if w_bank_idx == 0 {
            SRAM_WEIGHT_B0
        } else {
            SRAM_WEIGHT_B1
        };

        let w_bank_src = ((w_addr >> 32) & 0xf) as u8;
        insts.push(Instruction::movi(reg::WEIGHT_PLACE, w_sram_dst));
        insts.push(Instruction::movi_pair(
            reg::WEIGHT_LINE,
            reg::WEIGHT_LINES,
            tile_bytes as u16,
            chunk_tiles as u16,
        ));
        let src_reg = if chunk.w_rel_bytes == 0 {
            reg::WEIGHT_SOURCE
        } else {
            insts.push(Instruction::alu_add_imm(
                reg::WEIGHT_PART,
                reg::WEIGHT_SOURCE,
                chunk.w_rel_bytes,
            ));
            reg::WEIGHT_PART
        };
        if is_global {
            insts.push(Instruction::dep_first(
                0x0,
                0,
                0x0800 | DEP_DMA_SYS_LOAD,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
            ));
            let w_dma = insts.len();
            insts.push(Instruction::dma_load_1d_bank(
                src_reg,
                reg::WEIGHT_PLACE,
                reg::WEIGHT_LINES,
                reg::WEIGHT_LINE,
                w_bank_src,
            ));
            patches.dma_load(w_addr, w_dma);
            insts.push(Instruction::global_barrier(0, 0x0840, 0x0840));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
                0x0800 | DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(1));
        } else {
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
                DEP_DMA_SYS_LOAD | DEP_MAC1,
            ));
            let w_dma = insts.len();
            insts.push(Instruction::dma_load_1d_bank(
                src_reg,
                reg::WEIGHT_PLACE,
                reg::WEIGHT_LINES,
                reg::WEIGHT_LINE,
                w_bank_src,
            ));
            patches.dma_load(w_addr, w_dma);
        }
        if chunk.advance_w_bytes > 0 {
            insts.push(Instruction::alu_add_imm(
                reg::WEIGHT_SOURCE,
                reg::WEIGHT_SOURCE,
                chunk.advance_w_bytes,
            ));
        }

        // Single-parity sub-pass (M > 64 A16): executes all even sub-passes of each 32-tile block
        // first, then all odd sub-passes, ping-ponging ActSRAM 2A/2B to preserve exact decode i30
        // saturation order.
        if let Some(parity) = chunk.parity_pass {
            let slice_bytes = m_rows * chunk_tiles * in_tile_bytes;
            let (base, slot, offset, load_bytes) = if let Some(reuse) = reuse {
                let banks = [SRAM_ACT_2A, SRAM_ACT_2B, SRAM_ACT_1A, SRAM_ACT_1B];
                let passes = if reuse.split { 2 } else { 1 };
                let slot = ci / passes;
                (
                    banks[slot],
                    slot as u32,
                    (ci % passes) as u32 * slice_bytes,
                    passes as u32 * slice_bytes,
                )
            } else {
                let slot = single_parity_slot % 2;
                let base = if slot == 0 { act_bank_a } else { act_bank_b };
                (base, slot as u32, 0, slice_bytes)
            };
            let act_bank = base + offset;
            let load = reuse.is_none() || (is_first_global && offset == 0);
            if load {
                let ddr_off = if parity == 0 {
                    act_off_a
                } else {
                    even_total_bytes + act_off_b
                };
                load_batched_pass(
                    insts, patches, in_addr, ddr_off, base, load_bytes, slot, reuse, false,
                );
            }

            if is_last_chunk {
                insts.push(Instruction::movi(reg::OUTPUT_PLACE, out_sram));
                insts.push(Instruction::sram_region(
                    0xd,
                    reg::STEP,
                    reg::OUTPUT_USERS_CALC,
                    0,
                    reg::OUTPUT_PLACE,
                    reg::OUTPUT_SIZE,
                ));
            }

            if load {
                insts.push(Instruction::movi(62, slot));
                insts.push(Instruction::dep_first(
                    0x0,
                    0,
                    DEP_SYNC_ACT_MAC | DEP_MAC_OUT | DEP_MAC0,
                    DEP_SYNC_ACT_MAC,
                ));
                insts.push(Instruction::dma_sync(3));
            }
            if reuse.is_none() || is_last_global {
                insts.push(Instruction::movi(51, 1));
                insts.push(Instruction::movi(48, act_bank));
                insts.push(Instruction::movi(52, slice_bytes));
            } else {
                insts.push(Instruction::movi(51, 0));
                insts.push(Instruction::movi(52, 0));
                if load {
                    insts.push(Instruction::movi(56, out_sram_bytes));
                }
            }
            if is_last_chunk {
                insts.push(Instruction::movi(50, 1));
                insts.push(Instruction::movi(49, out_sram));
                insts.push(Instruction::movi(53, out_sram_bytes));
            } else {
                insts.push(Instruction::movi(50, 0));
            }
            insts.push(Instruction::movi(58, act_bank));
            insts.push(Instruction::movi(59, out_sram));

            let sync = if load { DEP_SYNC_ACT_MAC } else { 0 };
            let mut ch3_wait = DEP_MAC_OUT | sync;
            if is_last_chunk {
                ch3_wait |= DEP_SRAM_REGION;
            }
            let ch3_fl = if is_last_chunk || knobs.ch3_flag_all_passes {
                knobs.ch3_commit_flag
            } else {
                0
            };
            let ch3_sig = if is_last_chunk {
                DEP_SYNC_MAC_OUT | DEP_MAC_OUT
            } else {
                DEP_MAC_OUT
            };
            insts.push(Instruction::dep_first(
                0x9,
                0,
                DEP_MAC_ENG,
                sync | DEP_MAC_ENG,
            ));
            insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
            insts.push(Instruction::dep_first(
                0x5,
                0,
                DEP_MAC_ENG,
                DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
            ));
            insts.push(Instruction::dep_last(
                0x5,
                0,
                DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
                DEP_MAC_ENG,
            ));
            insts.push(Instruction::dep_first(0x3, ch3_fl, DEP_MAC_OUT, ch3_wait));
            insts.push(Instruction::dep_last(0x3, ch3_fl, ch3_sig, DEP_MAC_OUT));

            let w_reg6 = (w_bank_off << reg6_shift) | reg6_flag;
            let mac_v2 = if in_is_16 && k_tiles >= 2 {
                2 * chunk_tiles - 1
            } else {
                chunk_tiles
            };
            insts.push(Instruction::movi(reg::PASS_WIDTH, mac_v2));
            insts.push(Instruction::movi(reg::PASS_COUNT, (chunk_tiles - 1) << 16));
            insts.push(Instruction::movi(reg::WEIGHT_SELECT, w_reg6));
            insts.push(Instruction::movi(
                reg::PROGRESS,
                if is_last_chunk {
                    k_tiles - 1
                } else {
                    k_acc_start
                },
            ));
            insts.push(Instruction::mac_exec_10(
                [
                    reg::PARAM_POINTER,
                    reg::ROWS,
                    reg::PASS_WIDTH,
                    reg::PROGRESS,
                    reg::STEP,
                    reg::INPUTS_TOTAL,
                    reg::WEIGHT_SELECT,
                    0,
                    reg::PASS_COUNT,
                    r_reg9,
                ],
                0x00,
            ));

            k_acc_start += chunk_tiles;
            single_parity_slot += 1;
            if parity == 0 {
                act_off_a += slice_bytes;
            } else {
                act_off_b += slice_bytes;
            }
            continue;
        }

        let even_tiles = chunk.even_tiles;
        let odd_tiles = chunk.odd_tiles;
        let even_w_bytes = even_tiles * tile_bytes;
        let slice_bytes_a = m_rows * even_tiles * in_tile_bytes;
        let slice_bytes_b = m_rows * odd_tiles * in_tile_bytes;

        // Each DMA region starts at a slot base. Load adjacent passes of
        // the same parity together, then offset only the MAC's read pointer.
        let per_pair = reuse.map_or(1, |p| p.chunks_per_pair);
        let pair = ci / per_pair;
        let pinned = reuse.is_some() && pair < 2;
        let scratch = reuse.is_some() && !pinned;
        let (act_bank_a, act_bank_b, slot) = match (reuse, pair) {
            (None, _) | (Some(_), 0) => (act_bank_a, act_bank_b, 0),
            (Some(_), 1) => (SRAM_ACT_1A, SRAM_ACT_1B, 2),
            (Some(_), _) => (SRAM_ACT_0B, SRAM_ACT_0B, 4),
        };
        let start = if pinned { pair * per_pair } else { ci };
        let end = if pinned {
            (start + per_pair).min(k_chunks.len())
        } else {
            ci + 1
        };
        let pass_bytes = |range: std::ops::Range<usize>, odd: bool| {
            k_chunks[range]
                .iter()
                .map(|c| if odd { c.odd_tiles } else { c.even_tiles })
                .sum::<u32>()
                * m_rows
                * in_tile_bytes
        };
        let load = act_reload_per_chunk && (!pinned || (is_first_global && ci == start));
        let release = (act_reload_per_chunk && !pinned) || is_last_global;
        if pinned && is_first_chunk && !release {
            // A preceding output group may have released a streamed pass.
            insts.push(Instruction::movi(52, 0));
        }
        if load {
            load_batched_pass(
                insts,
                patches,
                in_addr,
                act_off_a,
                act_bank_a,
                pass_bytes(start..end, false),
                slot,
                reuse,
                scratch && (!is_first_global || ci != 2 * per_pair),
            );
        }
        if act_reload_per_chunk && is_last_chunk {
            // This group needs a fresh output even when its last input is resident.
            insts.push(Instruction::movi(reg::OUTPUT_PLACE, out_sram));
            insts.push(Instruction::sram_region(
                0xd,
                reg::STEP,
                reg::OUTPUT_USERS_CALC,
                0,
                reg::OUTPUT_PLACE,
                reg::OUTPUT_SIZE,
            ));
        }

        // Pass A reads the even tiles.
        let wait_u3_a = load || (is_first_global && is_first_chunk);
        let sram_in_a = if act_reload_per_chunk {
            act_bank_a + pass_bytes(start..ci, false)
        } else {
            act_bank_a + act_off_a
        };
        if wait_u3_a {
            insts.push(Instruction::movi(62, slot));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if release {
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, sram_in_a));
            insts.push(Instruction::movi(52, slice_bytes_a));
        } else {
            insts.push(Instruction::movi(51, 0));
            if pinned && load {
                // The input DMA is done. Set the length for the output DMA.
                insts.push(Instruction::movi(56, out_sram_bytes));
            }
        }
        let a_commits = is_last_chunk && odd_tiles == 0;
        if a_commits {
            insts.push(Instruction::movi(50, 1));
            insts.push(Instruction::movi(49, out_sram));
            insts.push(Instruction::movi(53, out_sram_bytes));
        } else {
            insts.push(Instruction::movi(50, 0));
        }
        insts.push(Instruction::movi(58, sram_in_a));
        insts.push(Instruction::movi(59, out_sram));

        let ch9_wait_a = if wait_u3_a {
            DEP_SYNC_ACT_MAC | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        let mut ch3_wait_a = DEP_MAC_OUT;
        if wait_u3_a || (wait_param_reload && is_first_chunk) {
            ch3_wait_a |= DEP_SYNC_ACT_MAC;
        }
        if is_last_chunk {
            ch3_wait_a |= DEP_SRAM_REGION;
            if streaming && !is_first_global {
                // The previous store must finish before we reuse the only output slot.
                ch3_wait_a |= DEP_DMA_STORE;
            }
        }
        let ch3_fl_a = if a_commits || knobs.ch3_flag_all_passes {
            knobs.ch3_commit_flag
        } else {
            0
        };
        let ch3_sig_a = if a_commits {
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        let ch5_sig_a = if odd_tiles == 0 {
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_a));
        // The next streamed load can overwrite 0B once MAC0 has read it.
        let signal_load = |last: bool| {
            if scratch && !(is_last_global && last) {
                DEP_MAC_ENG | DEP_DMA_ACT_LOAD
            } else {
                DEP_MAC_ENG
            }
        };
        insts.push(Instruction::dep_last(
            0x9,
            0,
            signal_load(a_commits),
            DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_first(
            0x5,
            0,
            DEP_MAC_ENG,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_last(0x5, 0, ch5_sig_a, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(
            0x3,
            ch3_fl_a,
            DEP_MAC_OUT,
            ch3_wait_a,
        ));
        insts.push(Instruction::dep_last(0x3, ch3_fl_a, ch3_sig_a, DEP_MAC_OUT));

        let w_reg6_a = (w_bank_off << reg6_shift) | reg6_flag;
        let mac_v2_a = if in_is_16 && k_tiles >= 2 {
            2 * even_tiles - 1
        } else {
            even_tiles
        };
        insts.push(Instruction::movi(reg::PASS_WIDTH, mac_v2_a));
        insts.push(Instruction::movi(reg::PASS_COUNT, (even_tiles - 1) << 16));
        insts.push(Instruction::movi(reg::WEIGHT_SELECT, w_reg6_a));
        insts.push(Instruction::movi(
            reg::PROGRESS,
            if a_commits { k_tiles - 1 } else { k_acc_start },
        ));
        insts.push(Instruction::mac_exec_10(
            [
                reg::PARAM_POINTER,
                reg::ROWS,
                reg::PASS_WIDTH,
                reg::PROGRESS,
                reg::STEP,
                reg::INPUTS_TOTAL,
                reg::WEIGHT_SELECT,
                0,
                reg::PASS_COUNT,
                r_reg9,
            ],
            0x00,
        ));

        if odd_tiles == 0 {
            k_acc_start += chunk_tiles;
            act_off_a += slice_bytes_a;
            continue;
        }

        if load {
            load_batched_pass(
                insts,
                patches,
                in_addr,
                even_total_bytes + act_off_b,
                act_bank_b,
                pass_bytes(start..end, true),
                slot + 1,
                reuse,
                scratch,
            );
        }

        // Pass B reads the odd tiles.
        let wait_u3_b = load || (is_first_global && is_first_chunk);
        let sram_in_b = if act_reload_per_chunk {
            act_bank_b + pass_bytes(start..ci, true)
        } else {
            act_bank_b + act_off_b
        };
        if wait_u3_b {
            insts.push(Instruction::movi(62, slot + 1));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if release {
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, sram_in_b));
            insts.push(Instruction::movi(52, slice_bytes_b));
        } else {
            insts.push(Instruction::movi(51, 0));
            if pinned && load {
                // The input DMA is done. Set the length for the output DMA.
                insts.push(Instruction::movi(56, out_sram_bytes));
            }
        }
        if is_last_chunk {
            insts.push(Instruction::movi(50, 1));
            insts.push(Instruction::movi(49, out_sram));
            insts.push(Instruction::movi(53, out_sram_bytes));
        } else {
            insts.push(Instruction::movi(50, 0));
        }
        insts.push(Instruction::movi(58, sram_in_b));

        let ch9_wait_b = if wait_u3_b {
            DEP_SYNC_ACT_MAC | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        let ch3_wait_b = if wait_u3_b {
            DEP_SYNC_ACT_MAC | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        let ch3_fl = if is_last_chunk || knobs.ch3_flag_all_passes {
            knobs.ch3_commit_flag
        } else {
            0
        };
        let ch3_sig = if is_last_chunk {
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_b));
        insts.push(Instruction::dep_last(
            0x9,
            0,
            signal_load(is_last_chunk),
            DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_first(0x5, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_last(
            0x5,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
            DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_first(0x3, ch3_fl, DEP_MAC_OUT, ch3_wait_b));
        insts.push(Instruction::dep_last(0x3, ch3_fl, ch3_sig, DEP_MAC_OUT));

        let w_reg6_b = ((w_bank_off + even_w_bytes) << reg6_shift) | reg6_flag;
        let k_acc_b = k_acc_start + chunk_tiles - 1;
        if odd_tiles != even_tiles {
            let mac_v2_b = if in_is_16 && k_tiles >= 2 {
                2 * odd_tiles - 1
            } else {
                odd_tiles
            };
            insts.push(Instruction::movi(reg::PASS_WIDTH, mac_v2_b));
            insts.push(Instruction::movi(reg::PASS_COUNT, (odd_tiles - 1) << 16));
        }
        insts.push(Instruction::movi(reg::WEIGHT_SELECT, w_reg6_b));
        insts.push(Instruction::movi(reg::PROGRESS, k_acc_b));
        insts.push(Instruction::mac_exec_10(
            [
                reg::PARAM_POINTER,
                reg::ROWS,
                reg::PASS_WIDTH,
                reg::PROGRESS,
                reg::STEP,
                reg::INPUTS_TOTAL,
                reg::WEIGHT_SELECT,
                0,
                reg::PASS_COUNT,
                r_reg9,
            ],
            0x00,
        ));

        k_acc_start += chunk_tiles;
        act_off_a += slice_bytes_a;
        act_off_b += slice_bytes_b;
    }

    // A row split stores two local planes at the full group's DDR stride.
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));
    insts.push(Instruction::sram_region(
        0xe,
        reg::STEP,
        reg::OUTPUT_USERS_STORE,
        0,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
    ));
    insts.push(Instruction::movi(54, out_sram));
    insts.push(Instruction::movi(56, out_sram_bytes));
    insts.push(Instruction::mov_reg(62, reg::STEP));
    let signal_store = if streaming && !is_last_global {
        DEP_DMA_STORE | DEP_MAC_OUT
    } else {
        DEP_DMA_STORE
    };
    insts.push(Instruction::dep_first(
        0x0,
        0,
        signal_store,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    insts.push(Instruction::dma_2d(
        5,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_LINE,
        reg::OUTPUT_LINE,
        reg::OUTPUT_LINES,
        reg::OUTPUT_TARGET,
        if reuse.is_some_and(|p| p.split) {
            reg::OUTPUT_STEP
        } else {
            reg::OUTPUT_LINE
        },
        0,
        8,
    ));
    patches.dma_store(out_addr, out_dma);

    insts.push(Instruction::alu_add_imm(
        reg::PARAM_POINTER,
        reg::PARAM_POINTER,
        8,
    ));
    insts.push(Instruction::alu_add_imm(
        reg::OUTPUT_TARGET,
        reg::OUTPUT_TARGET,
        reuse.map_or(out_sram_bytes, |p| p.full_rows * 128),
    ));
    insts.push(Instruction::alu_add_imm(reg::STEP, reg::STEP, 1));
}

#[allow(clippy::too_many_arguments)]
fn emit_general_gemm_batched_body(
    insts: &mut Vec<Instruction>,
    patches: &mut GemmPatches,
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    p_addr: u64,
    out_byte_off: u32,
    w_byte_off: u32,
    p_byte_off: u32,
    m_rows: u32,
    k_pad: usize,
    _total_n_pad: usize,
    oc_tiles: usize,
    bits: u8,
    knobs: Npu40GemmIsaKnobs,
    batched: &BatchedGemmKnobs,
    is_global: bool,
    decode: Option<Npu40uDecode>,
    reuse: Option<PromptReuse>,
) {
    let k_tiles = (k_pad / 64) as u32;
    let total_even_k = k_tiles.div_ceil(2);
    let total_odd_k = k_tiles - total_even_k;
    let in_is_16 = knobs.in_is_16();
    let in_tile_bytes = knobs.in_tile_bytes();
    let out_tile_bytes = knobs.out_tile_bytes();
    let out_sram_bytes = m_rows * out_tile_bytes;
    let reg0_width_bits = knobs.reg0_width_bits();
    let act_bank_a = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2A
    } else {
        SRAM_ACT_1A
    };
    let act_bank_b = if in_is_16 && k_tiles >= 2 {
        SRAM_ACT_2B
    } else {
        SRAM_ACT_1B
    };

    // Splitting rows must not change the order of the saturating additions.
    let pass_rows = reuse.map_or(m_rows, |p| p.full_rows);
    let base_chunks = build_batched_k_chunks(k_tiles, pass_rows, in_tile_bytes, bits, knobs);
    let wide_chunks = decode
        .filter(|d| d.w8_tail != 0)
        .map(|_| build_batched_k_chunks(k_tiles, m_rows, in_tile_bytes, 8, knobs));

    let even_total_bytes = m_rows * total_even_k * in_tile_bytes;
    let act_reload_per_chunk = reuse.is_some() || even_total_bytes > MAX_ACTSRAM_SLOT_BYTES;
    let split = reuse.filter(|p| p.split);
    if let Some(p) = split {
        insts.push(Instruction::movi(reg::INPUT_STEP, p.full_rows * 64));
    }
    insts.push(Instruction::movi(
        reg::INPUT_USERS,
        u32::from(DEP_DMA_ACT_LOAD),
    ));

    // 1. In resident mode (<= 128 KiB/slot), preload all even/odd activation K-tiles once before
    // the OC loop. When total activations exceed the physical 128 KiB per-slot ActSRAM limit,
    // `emit_one_oc_tile_step_batched` reloads each super-chunk cleanly into ActSRAM.
    if !act_reload_per_chunk {
        match batched.act_layout {
            BatchedActLayout::PlanarTileMajor => {
                for parity in 0u32..2 {
                    let n_parity_tiles = if parity == 0 {
                        total_even_k
                    } else {
                        total_odd_k
                    };
                    if n_parity_tiles == 0 {
                        continue;
                    }
                    let sram_dst = if parity == 0 { act_bank_a } else { act_bank_b };
                    let parity_bytes = m_rows * n_parity_tiles * in_tile_bytes;
                    let (n_lines, line_len) = contiguous_dma_2d_shape(parity_bytes);
                    let ddr_off = if parity == 0 { 0 } else { even_total_bytes };
                    let slot_reg = parity as u8;
                    insts.push(Instruction::movi(reg::INPUT_PLACE, sram_dst));
                    let in_movi = insts.len();
                    insts.push(Instruction::movi(
                        reg::INPUT_SOURCE,
                        (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + ddr_off,
                    ));
                    insts.push(Instruction::movi(reg::INPUT_LINE, line_len));
                    insts.push(Instruction::movi(reg::INPUT_LINES, n_lines));
                    insts.push(Instruction::movi(reg::INPUT_SIZE, parity_bytes));
                    insts.push(Instruction::sram_region(
                        0x9,
                        slot_reg,
                        reg::INPUT_USERS,
                        0,
                        reg::INPUT_PLACE,
                        reg::INPUT_SIZE,
                    ));
                    insts.push(Instruction::movi(54, sram_dst));
                    insts.push(Instruction::movi(56, parity_bytes));
                    insts.push(Instruction::movi(62, parity));
                    insts.push(Instruction::dep_first(
                        0x0,
                        0,
                        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
                        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
                    ));
                    let in_dma = insts.len();
                    insts.push(Instruction::dma_2d(
                        0,
                        reg::INPUT_SOURCE,
                        reg::INPUT_LINE,
                        reg::INPUT_LINE,
                        reg::INPUT_LINES,
                        reg::INPUT_PLACE,
                        reg::INPUT_LINE,
                        8,
                        0,
                    ));
                    patches.movi(in_addr, in_movi);
                    patches.dma_load(in_addr, in_dma);

                    insts.push(Instruction::sram_region(
                        0xa,
                        slot_reg,
                        0,
                        0,
                        reg::INPUT_PLACE,
                        reg::INPUT_SIZE,
                    ));
                    insts.push(Instruction::dep_first(
                        0x0,
                        0,
                        DEP_SYNC_ACT_MAC,
                        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
                    ));
                    insts.push(Instruction::dma_sync(3));
                }
            }
            BatchedActLayout::RowMajor | BatchedActLayout::ParityChunkRow => {
                insts.push(Instruction::movi(reg::INPUT_LINE, in_tile_bytes));
                let src_stride = match batched.act_layout {
                    BatchedActLayout::ParityChunkRow => in_tile_bytes,
                    BatchedActLayout::RowMajor => {
                        if k_tiles == 1 {
                            in_tile_bytes
                        } else {
                            2 * in_tile_bytes
                        }
                    }
                    BatchedActLayout::PlanarTileMajor | BatchedActLayout::TileMajor => {
                        unreachable!()
                    }
                };
                insts.push(Instruction::movi(reg::INPUT_STEP, src_stride));
                for parity in 0u32..2 {
                    let n_parity_tiles = if parity == 0 {
                        total_even_k
                    } else {
                        total_odd_k
                    };
                    if n_parity_tiles == 0 {
                        continue;
                    }
                    let sram_dst = if parity == 0 { act_bank_a } else { act_bank_b };
                    let n_lines = m_rows * n_parity_tiles;
                    let parity_bytes = n_lines * in_tile_bytes;
                    let ddr_off = match batched.act_layout {
                        BatchedActLayout::ParityChunkRow => {
                            if parity == 0 {
                                0
                            } else {
                                even_total_bytes
                            }
                        }
                        BatchedActLayout::RowMajor => parity * in_tile_bytes,
                        BatchedActLayout::PlanarTileMajor | BatchedActLayout::TileMajor => {
                            unreachable!()
                        }
                    };
                    let slot_reg = parity as u8;
                    insts.push(Instruction::movi(reg::INPUT_PLACE, sram_dst));
                    let in_movi = insts.len();
                    insts.push(Instruction::movi(
                        reg::INPUT_SOURCE,
                        (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + ddr_off,
                    ));
                    insts.push(Instruction::movi(reg::INPUT_LINES, n_lines));
                    insts.push(Instruction::movi(reg::INPUT_SIZE, parity_bytes));
                    insts.push(Instruction::sram_region(
                        0x9,
                        slot_reg,
                        reg::INPUT_USERS,
                        0,
                        reg::INPUT_PLACE,
                        reg::INPUT_SIZE,
                    ));
                    insts.push(Instruction::movi(54, sram_dst));
                    insts.push(Instruction::movi(56, parity_bytes));
                    insts.push(Instruction::movi(62, parity));
                    insts.push(Instruction::dep_first(
                        0x0,
                        0,
                        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
                        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
                    ));
                    let in_dma = insts.len();
                    insts.push(Instruction::dma_2d(
                        0,
                        reg::INPUT_SOURCE,
                        reg::INPUT_STEP,
                        reg::INPUT_LINE,
                        reg::INPUT_LINES,
                        reg::INPUT_PLACE,
                        reg::INPUT_LINE,
                        8,
                        0,
                    ));
                    patches.movi(in_addr, in_movi);
                    patches.dma_load(in_addr, in_dma);

                    insts.push(Instruction::sram_region(
                        0xa,
                        slot_reg,
                        0,
                        0,
                        reg::INPUT_PLACE,
                        reg::INPUT_SIZE,
                    ));
                    insts.push(Instruction::dep_first(
                        0x0,
                        0,
                        DEP_SYNC_ACT_MAC,
                        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
                    ));
                    insts.push(Instruction::dma_sync(3));
                }
            }
            BatchedActLayout::TileMajor => {
                insts.push(Instruction::movi(reg::INPUT_LINE, in_tile_bytes));
                insts.push(Instruction::movi(reg::INPUT_STEP, k_tiles * in_tile_bytes));
                insts.push(Instruction::movi(reg::INPUT_LINES, m_rows));
                for parity in 0u32..2 {
                    let n_parity_tiles = if parity == 0 {
                        total_even_k
                    } else {
                        total_odd_k
                    };
                    if n_parity_tiles == 0 {
                        continue;
                    }
                    let sram_dst = if parity == 0 { act_bank_a } else { act_bank_b };
                    let parity_bytes = m_rows * n_parity_tiles * in_tile_bytes;
                    let slot_reg = parity as u8;
                    insts.push(Instruction::movi(reg::INPUT_SIZE, parity_bytes));
                    insts.push(Instruction::movi(reg::INPUT_PLACE, sram_dst));
                    insts.push(Instruction::sram_region(
                        0x9,
                        slot_reg,
                        reg::INPUT_USERS,
                        0,
                        reg::INPUT_PLACE,
                        reg::INPUT_SIZE,
                    ));
                    insts.push(Instruction::movi(54, sram_dst));
                    insts.push(Instruction::movi(56, parity_bytes));
                    insts.push(Instruction::movi(62, parity));
                    for j in 0..n_parity_tiles {
                        let is_first = j == 0;
                        let is_last = j + 1 == n_parity_tiles;
                        let ddr_off = (parity + 2 * j) * in_tile_bytes;
                        let tile_sram = sram_dst + j * m_rows * in_tile_bytes;
                        insts.push(Instruction::movi(reg::INPUT_PLACE, tile_sram));
                        let in_movi = insts.len();
                        insts.push(Instruction::movi(
                            reg::INPUT_SOURCE,
                            (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + ddr_off,
                        ));
                        let wait = if is_first {
                            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD
                        } else {
                            DEP_DMA_ACT_LOAD
                        };
                        let sig = if is_last {
                            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD
                        } else {
                            DEP_DMA_ACT_LOAD
                        };
                        insts.push(Instruction::dep_first(0x0, 0, sig, wait));
                        let in_dma = insts.len();
                        insts.push(Instruction::dma_2d(
                            0,
                            reg::INPUT_SOURCE,
                            reg::INPUT_STEP,
                            reg::INPUT_LINE,
                            reg::INPUT_LINES,
                            reg::INPUT_PLACE,
                            reg::INPUT_LINE,
                            8,
                            0,
                        ));
                        patches.movi(in_addr, in_movi);
                        patches.dma_load(in_addr, in_dma);
                    }
                    insts.push(Instruction::movi(reg::INPUT_PLACE, sram_dst));
                    insts.push(Instruction::sram_region(
                        0xa,
                        slot_reg,
                        0,
                        0,
                        reg::INPUT_PLACE,
                        reg::INPUT_SIZE,
                    ));
                    insts.push(Instruction::dep_first(
                        0x0,
                        0,
                        DEP_SYNC_ACT_MAC,
                        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
                    ));
                    insts.push(Instruction::dma_sync(3));
                }
            }
        }
    }

    // 2. Runtime pointers & silicon-confirmed batched MAC constants (`r60 = r61 = M * 64`,
    // `r63 = ((out_is_16 ? M : 0) << 16) | (in_is_16 ? M : 0)`).
    let (out_lines, out_line_len) = if split.is_some() {
        (2, m_rows * 64)
    } else {
        contiguous_dma_2d_shape(out_sram_bytes)
    };
    let default_stride = m_rows * 64;
    insts.push(Instruction::movi(reg::ROWS, m_rows));
    insts.push(Instruction::movi(reg::INPUTS_TOTAL, k_pad as u32));
    if in_is_16 {
        insts.push(Instruction::movi(reg::WIDE_INPUT, knobs.reg9_m1(k_tiles)));
    }
    let w_base_movi = insts.len();
    insts.push(Instruction::movi(
        reg::WEIGHT_SOURCE,
        (w_addr & 0xffff_ffff) as u32,
    ));
    patches.movi(w_addr, w_base_movi);
    if w_byte_off > 0 {
        insts.push(Instruction::alu_add_imm(
            reg::WEIGHT_SOURCE,
            reg::WEIGHT_SOURCE,
            w_byte_off,
        ));
    }
    insts.push(Instruction::movi(reg::PARAM_PLACE, SRAM_PARAM_BASE));
    let p_base_movi = insts.len();
    insts.push(Instruction::movi(
        reg::PARAM_SOURCE,
        (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(p_addr, p_base_movi);
    if p_byte_off > 0 {
        insts.push(Instruction::alu_add_imm(
            reg::PARAM_SOURCE,
            reg::PARAM_SOURCE,
            p_byte_off,
        ));
    }
    let out_base_movi = insts.len();
    insts.push(Instruction::movi(
        reg::OUTPUT_TARGET,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(out_addr, out_base_movi);
    if out_byte_off > 0 {
        insts.push(Instruction::alu_add_imm(
            reg::OUTPUT_TARGET,
            reg::OUTPUT_TARGET,
            out_byte_off,
        ));
    }
    insts.push(Instruction::movi(reg::OUTPUT_LINE, out_line_len));
    insts.push(Instruction::movi(reg::OUTPUT_LINES, out_lines));
    if let Some(p) = split {
        insts.push(Instruction::movi(reg::OUTPUT_STEP, p.full_rows * 64));
    }
    insts.push(Instruction::movi(reg::OUTPUT_SIZE, out_sram_bytes));
    insts.push(Instruction::movi_pair(
        reg::OUTPUT_USERS_CALC,
        reg::OUTPUT_USERS_STORE,
        DEP_MAC_OUT,
        DEP_DMA_STORE,
    ));

    insts.push(Instruction::movi(
        60,
        batched.r60_override.unwrap_or(default_stride),
    ));
    insts.push(Instruction::movi(
        61,
        batched.r61_override.unwrap_or(default_stride),
    ));
    insts.push(Instruction::movi(63, knobs.r63_batched(m_rows)));
    insts.push(Instruction::movi(reg::STEP, 0));

    let p_chunk_max = knobs
        .max_param_oc_tiles_per_chunk
        .clamp(2, MAX_PARAM_OC_TILES_PER_CHUNK);

    // Keep the first and last panel separate, since they open and release the activation regions.
    // Middle panels have the same geometry and reuse a branch body with advancing DDR pointers.
    let middle_end = (oc_tiles - 1) / p_chunk_max * p_chunk_max;
    let repeat_middle = decode.is_some_and(|d| d.w8_tail == 0) && middle_end > 2 * p_chunk_max;
    let wide_start = decode.map_or(oc_tiles, |d| oc_tiles - d.w8_tail / 64);
    let mut global_done = 0usize;
    while global_done < oc_tiles {
        let k_chunks = match &wide_chunks {
            Some(wide) if global_done >= wide_start => wide,
            _ => &base_chunks,
        };
        let chunk_oc = (oc_tiles - global_done).min(p_chunk_max);
        let repeat = repeat_middle && global_done == p_chunk_max;
        if repeat {
            insts.push(Instruction::movi(reg::PANEL_LOOP_END, middle_end as u32));
        }
        let panel_pc = (insts.len() * 8) as u32;
        let chunk_p_bytes = (chunk_oc * 512) as u32;

        if is_global {
            let drain_u4 = global_done > 0 || knobs.use_engine_init;
            if drain_u4 {
                insts.push(Instruction::dep_first(
                    0x0,
                    0,
                    DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                    DEP_SYNC_MAC_OUT,
                ));
                insts.push(Instruction::dma_sync(4));
            }
            let p_wait = if drain_u4 {
                DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD
            } else {
                DEP_DMA_SYS_LOAD
            };
            insts.push(Instruction::movi_pair(
                reg::PARAM_LINE,
                reg::PARAM_LINES,
                512,
                chunk_oc as u16,
            ));
            insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_SYS_LOAD, p_wait));
            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            insts.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
            let p_dma = insts.len();
            insts.push(Instruction::dma_load_1d(
                reg::PARAM_SOURCE,
                reg::PARAM_PLACE,
                reg::PARAM_LINES,
                reg::PARAM_LINE,
            ));
            patches.dma_load(p_addr, p_dma);
            insts.push(Instruction::movi(reg::PARAM_POINTER, reg0_width_bits)); // first line, with the width bits
            insts.push(Instruction::alu_add_imm(
                reg::PARAM_SOURCE,
                reg::PARAM_SOURCE,
                chunk_p_bytes,
            ));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
                DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(1));
            insts.push(Instruction::movi(62, 0));
            let p_sync_sig = if global_done > 0 && !act_reload_per_chunk {
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT
            } else {
                DEP_SYNC_ACT_MAC
            };
            insts.push(Instruction::dep_first(
                0x0,
                0,
                p_sync_sig,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(3));
        } else {
            if global_done > 0 {
                insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
                insts.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
                insts.push(Instruction::dep_first(
                    0x0,
                    0,
                    DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                    DEP_SYNC_MAC_OUT,
                ));
                insts.push(Instruction::dma_sync(4));
            } else {
                insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            }
            let p_wait = if global_done > 0 {
                DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD
            } else {
                DEP_DMA_SYS_LOAD
            };
            let (p_lines, p_line_bytes) = if chunk_oc == 1 {
                (1u16, 4096u16)
            } else {
                (chunk_oc as u16, 512u16)
            };
            insts.push(Instruction::movi_pair(
                reg::PARAM_LINE,
                reg::PARAM_LINES,
                p_line_bytes,
                p_lines,
            ));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
                p_wait,
            ));
            let p_dma = insts.len();
            insts.push(Instruction::dma_load_1d(
                reg::PARAM_SOURCE,
                reg::PARAM_PLACE,
                reg::PARAM_LINES,
                reg::PARAM_LINE,
            ));
            patches.dma_load(p_addr, p_dma);
            insts.push(Instruction::movi(reg::PARAM_POINTER, reg0_width_bits)); // first line, with the width bits
            insts.push(Instruction::alu_add_imm(
                reg::PARAM_SOURCE,
                reg::PARAM_SOURCE,
                chunk_p_bytes,
            ));
            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            insts.push(Instruction::movi(62, 0));
            let p_sync_sig = if global_done > 0 && !act_reload_per_chunk {
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT
            } else {
                DEP_SYNC_ACT_MAC
            };
            insts.push(Instruction::dep_first(
                0x0,
                0,
                p_sync_sig,
                DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
            ));
            insts.push(Instruction::dma_sync(3));
        }

        let chunk_start = global_done;
        let chunk_end = global_done + chunk_oc;
        let mut cur = chunk_start;

        if cur == 0 {
            let is_last = oc_tiles == 1;
            emit_one_oc_tile_step_batched(
                insts,
                patches,
                in_addr,
                w_addr,
                out_addr,
                m_rows,
                k_tiles,
                k_chunks,
                even_total_bytes,
                act_reload_per_chunk,
                reuse,
                knobs,
                0,
                true,
                false,
                is_last,
                is_global,
            );
            cur += 1;
        } else {
            let is_last = cur + 1 == oc_tiles;
            emit_one_oc_tile_step_batched(
                insts,
                patches,
                in_addr,
                w_addr,
                out_addr,
                m_rows,
                k_tiles,
                k_chunks,
                even_total_bytes,
                act_reload_per_chunk,
                reuse,
                knobs,
                (cur % 2) as u8,
                false,
                !act_reload_per_chunk,
                is_last,
                is_global,
            );
            cur += 1;
        }

        let reserve_last = usize::from(chunk_end == oc_tiles && cur < chunk_end);
        let loop_end_raw = chunk_end - reserve_last;
        if cur < loop_end_raw && (cur % 2 == 1) {
            emit_one_oc_tile_step_batched(
                insts,
                patches,
                in_addr,
                w_addr,
                out_addr,
                m_rows,
                k_tiles,
                k_chunks,
                even_total_bytes,
                act_reload_per_chunk,
                reuse,
                knobs,
                1,
                false,
                false,
                false,
                is_global,
            );
            cur += 1;
        }

        let pairs = (loop_end_raw.saturating_sub(cur)) / 2;
        if pairs > 0 {
            let pair_target = (cur + pairs * 2) as u32;
            if repeat {
                insts.push(Instruction::alu_add_imm(
                    reg::LOOP_END,
                    reg::STEP,
                    (pairs * 2) as u32,
                ));
            } else {
                insts.push(Instruction::movi(reg::LOOP_END, pair_target));
            }
            let loop_pc = (insts.len() * 8) as u32;
            emit_one_oc_tile_step_batched(
                insts,
                patches,
                in_addr,
                w_addr,
                out_addr,
                m_rows,
                k_tiles,
                k_chunks,
                even_total_bytes,
                act_reload_per_chunk,
                reuse,
                knobs,
                0,
                false,
                false,
                false,
                is_global,
            );
            emit_one_oc_tile_step_batched(
                insts,
                patches,
                in_addr,
                w_addr,
                out_addr,
                m_rows,
                k_tiles,
                k_chunks,
                even_total_bytes,
                act_reload_per_chunk,
                reuse,
                knobs,
                1,
                false,
                false,
                false,
                is_global,
            );
            insts.push(Instruction::branch_lt(reg::STEP, reg::LOOP_END, loop_pc));
            cur += pairs * 2;
        }

        while cur < chunk_end {
            let is_last = cur + 1 == oc_tiles;
            emit_one_oc_tile_step_batched(
                insts,
                patches,
                in_addr,
                w_addr,
                out_addr,
                m_rows,
                k_tiles,
                k_chunks,
                even_total_bytes,
                act_reload_per_chunk,
                reuse,
                knobs,
                (cur % 2) as u8,
                false,
                false,
                is_last,
                is_global,
            );
            cur += 1;
        }

        if repeat {
            insts.push(Instruction::branch_lt(
                reg::STEP,
                reg::PANEL_LOOP_END,
                panel_pc,
            ));
            global_done = middle_end;
        } else {
            global_done = chunk_end;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_single_tile_stream_batched(
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    p_addr: u64,
    m_rows: u32,
    bits: u8,
    knobs: Npu40GemmIsaKnobs,
    batched: &BatchedGemmKnobs,
    npu40u: bool,
) -> (Vec<Instruction>, Vec<RlcPatch>) {
    let mut insts = Vec::new();
    let mut patches = GemmPatches::default();
    emit_batched_prologue(&mut insts, knobs.start_up(), npu40u);

    let in_is_16 = knobs.in_is_16();
    let in_tile_bytes = knobs.in_tile_bytes();
    let out_tile_bytes = knobs.out_tile_bytes();
    let in_bytes = m_rows * in_tile_bytes;
    let out_bytes = m_rows * out_tile_bytes;
    let default_stride = m_rows * 64;
    let r60_val = batched.r60_override.unwrap_or(default_stride);
    let r61_val = batched.r61_override.unwrap_or(default_stride);
    let (w_bytes, _reg6_shift, w_reg6) = gemm_weight_mode(bits, knobs);

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(reg::PARAM_PLACE, SRAM_PARAM_BASE));
    let p_movi = insts.len();
    insts.push(Instruction::movi(
        reg::PARAM_SOURCE,
        (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(
        reg::PARAM_LINE,
        reg::PARAM_LINES,
        4096,
        1,
    ));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD,
        DEP_DMA_SYS_LOAD,
    ));
    let p_dma = insts.len();
    insts.push(Instruction::dma_load_1d(
        reg::PARAM_SOURCE,
        reg::PARAM_PLACE,
        reg::PARAM_LINES,
        reg::PARAM_LINE,
    ));
    patches.movi(p_addr, p_movi);
    patches.dma_load(p_addr, p_dma);

    // Load input activations (multi-line 2D when in_bytes > 4096; 4 KiB is the largest line we have run)
    insts.push(Instruction::movi(
        reg::INPUT_USERS,
        u32::from(DEP_DMA_ACT_LOAD),
    ));
    insts.push(Instruction::movi(reg::INPUT_PLACE, SRAM_ACT_1A));
    let in_movi = insts.len();
    insts.push(Instruction::movi(
        reg::INPUT_SOURCE,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi(reg::INPUT_SIZE, in_bytes));
    insts.push(Instruction::sram_region(
        0x9,
        0,
        reg::INPUT_USERS,
        0,
        reg::INPUT_PLACE,
        reg::INPUT_SIZE,
    ));
    insts.push(Instruction::movi(54, SRAM_ACT_1A));
    insts.push(Instruction::movi(56, in_bytes));
    insts.push(Instruction::movi(62, 0));
    let (in_lines, in_line_len) = contiguous_dma_2d_shape(in_bytes);
    if in_lines > 1 {
        insts.push(Instruction::movi(reg::INPUT_LINE, in_line_len));
        insts.push(Instruction::movi(reg::INPUT_LINES, in_lines));
    }
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
    ));
    let in_dma = insts.len();
    if in_lines > 1 {
        insts.push(Instruction::dma_2d(
            0,
            reg::INPUT_SOURCE,
            reg::INPUT_LINE,
            reg::INPUT_LINE,
            reg::INPUT_LINES,
            reg::INPUT_PLACE,
            reg::INPUT_LINE,
            8,
            0,
        ));
    } else {
        insts.push(Instruction::dma_load_1d_contig(
            0,
            reg::INPUT_SOURCE,
            reg::INPUT_SIZE,
            reg::INPUT_PLACE,
        ));
    }
    patches.movi(in_addr, in_movi);
    patches.dma_load(in_addr, in_dma);

    insts.push(Instruction::sram_region(
        0xa,
        0,
        0,
        0,
        reg::INPUT_PLACE,
        reg::INPUT_SIZE,
    ));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_sync(3));

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(reg::WEIGHT_PLACE, SRAM_WEIGHT_B0));
    let w_movi = insts.len();
    insts.push(Instruction::movi(
        reg::WEIGHT_SOURCE,
        (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi(reg::WEIGHT_LINE, w_bytes));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
    ));
    let w_dma = insts.len();
    insts.push(Instruction::dma_load_1d_contig(
        1,
        reg::WEIGHT_SOURCE,
        reg::WEIGHT_LINE,
        reg::WEIGHT_PLACE,
    ));
    patches.movi(w_addr, w_movi);
    patches.dma_load(w_addr, w_dma);

    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
        DEP_SYNC_ACT_MAC,
    ));
    insts.push(Instruction::dma_sync(3));

    insts.push(Instruction::movi(reg::OUTPUT_PLACE, SRAM_ACT_0A));
    insts.push(Instruction::movi(reg::OUTPUT_SIZE, out_bytes));
    insts.push(Instruction::movi_pair(
        reg::OUTPUT_USERS_CALC,
        reg::OUTPUT_USERS_STORE,
        DEP_MAC_OUT,
        DEP_DMA_STORE,
    ));
    insts.push(Instruction::sram_region(
        0xd,
        0,
        reg::OUTPUT_USERS_CALC,
        0,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
    ));

    insts.push(Instruction::movi(51, 1));
    insts.push(Instruction::movi(48, SRAM_ACT_1A));
    insts.push(Instruction::movi(52, in_bytes));
    insts.push(Instruction::movi(50, 1));
    insts.push(Instruction::movi(49, SRAM_ACT_0A));
    insts.push(Instruction::movi(53, out_bytes));
    insts.push(Instruction::movi(58, SRAM_ACT_1A));
    insts.push(Instruction::movi(59, SRAM_ACT_0A));
    insts.push(Instruction::movi(60, r60_val));
    insts.push(Instruction::movi(61, r61_val));
    insts.push(Instruction::movi(63, knobs.r63_batched(m_rows)));
    insts.push(Instruction::movi(reg::STEP, 0));

    insts.push(Instruction::dep_first(
        0x9,
        0,
        DEP_MAC_ENG,
        DEP_SYNC_ACT_MAC | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
    insts.push(Instruction::dep_first(
        0x5,
        0,
        DEP_MAC_ENG,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(
        0x5,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_first(
        0x3,
        knobs.ch3_commit_flag,
        DEP_MAC_OUT,
        DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dep_last(
        0x3,
        knobs.ch3_commit_flag,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
        DEP_MAC_OUT,
    ));

    insts.push(Instruction::movi(reg::ROWS, m_rows));
    insts.push(Instruction::movi(reg::INPUTS_TOTAL, 64));
    let r_reg9 = if in_is_16 {
        insts.push(Instruction::movi(reg::WIDE_INPUT, knobs.reg9_m1(1)));
        reg::WIDE_INPUT
    } else {
        0u8
    };
    insts.push(Instruction::movi(
        reg::PARAM_POINTER,
        knobs.reg0_width_bits(),
    ));
    insts.push(Instruction::movi(reg::WEIGHT_SELECT, w_reg6));
    insts.push(Instruction::mac_exec_10(
        [
            reg::PARAM_POINTER,
            reg::ROWS,
            1,
            0,
            0,
            reg::INPUTS_TOTAL,
            reg::WEIGHT_SELECT,
            0,
            0,
            r_reg9,
        ],
        0x00,
    ));

    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));

    let out_movi = insts.len();
    insts.push(Instruction::movi(
        reg::OUTPUT_TARGET,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(
        0xe,
        0,
        reg::OUTPUT_USERS_STORE,
        0,
        reg::OUTPUT_PLACE,
        reg::OUTPUT_SIZE,
    ));
    insts.push(Instruction::movi(54, SRAM_ACT_0A));
    insts.push(Instruction::movi(56, out_bytes));
    insts.push(Instruction::movi(62, 0));
    let (out_lines, out_line_len) = contiguous_dma_2d_shape(out_bytes);
    if out_lines > 1 {
        insts.push(Instruction::movi(reg::OUTPUT_LINE, out_line_len));
        insts.push(Instruction::movi(reg::OUTPUT_LINES, out_lines));
    }
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    if out_lines > 1 {
        insts.push(Instruction::dma_2d(
            5,
            reg::OUTPUT_PLACE,
            reg::OUTPUT_LINE,
            reg::OUTPUT_LINE,
            reg::OUTPUT_LINES,
            reg::OUTPUT_TARGET,
            reg::OUTPUT_LINE,
            0,
            8,
        ));
    } else {
        insts.push(Instruction::dma_store_1d_contig(
            reg::OUTPUT_PLACE,
            reg::OUTPUT_SIZE,
            reg::OUTPUT_TARGET,
        ));
    }
    patches.movi(out_addr, out_movi);
    patches.dma_store(out_addr, out_dma);

    emit_single_epilogue(&mut insts, npu40u);
    (insts, patches.finish())
}

/// Compile a standalone batched (`M >= 1`) PCIe NPU card GEMM `.n40` supporting `Single`, `Global4`, and
/// `Global8` across both `A8/O8` and `A16/O16` with configurable activation layout and MAC stride
/// hypotheses (used by Phase G2.0 micro-probes and Phase G2 batched prefill).
pub fn compile_npu40_gemm_batched(
    spec: &Npu40GemmSpec<'_>,
    batched: &BatchedGemmKnobs,
) -> crate::Result<N40File> {
    compile_batched_for_target(spec, batched, n40c_container::TargetProfile::Npu40R2)
}

pub(crate) fn compile_batched_for_target(
    spec: &Npu40GemmSpec<'_>,
    batched: &BatchedGemmKnobs,
    target: n40c_container::TargetProfile,
) -> crate::Result<N40File> {
    compile_batched_with_decode(spec, batched, target, None)
}

/// Decode-only scheduling choices for the USB NPU stick functional simulator.
#[derive(Clone, Copy)]
pub(crate) struct Npu40uDecode {
    /// W8 output channels following the W4 prefix. Must begin on a parameter-panel boundary.
    pub w8_tail: usize,
}

pub(crate) fn compile_batched_with_decode(
    spec: &Npu40GemmSpec<'_>,
    batched: &BatchedGemmKnobs,
    target: n40c_container::TargetProfile,
    decode: Option<Npu40uDecode>,
) -> crate::Result<N40File> {
    let usb = target == n40c_container::TargetProfile::Npu40uRbUsb;
    if usb
        && (spec.core_mode != CoreMode::Single
            || spec.n40_version != 7
            || !matches!(spec.bits, 4 | 8))
    {
        return Err(TargetError::UnsupportedProfile(
            "USB NPU stick USB requires Single, N40v7 and uniform W8 or W4".into(),
        ));
    }
    if !matches!(spec.bits, 2 | 4 | 6 | 8) {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "unsupported weight bits {} (expected 2, 4, 6, or 8)",
                spec.bits
            ),
        });
    }
    if !matches!(spec.knobs.in_act_bits, 8 | 16) || !matches!(spec.knobs.out_act_bits, 8 | 16) {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "unsupported activation widths in={} out={} (expected 8 or 16)",
                spec.knobs.in_act_bits, spec.knobs.out_act_bits
            ),
        });
    }
    validate_k_super_chunk_limit(spec.name, spec.knobs.max_k_tiles_per_super_chunk)?;
    if spec.knobs.max_param_oc_tiles_per_chunk == 0
        || spec.knobs.max_param_oc_tiles_per_chunk > MAX_PARAM_OC_TILES_PER_CHUNK
    {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "max_param_oc_tiles_per_chunk={} out of range 1..={MAX_PARAM_OC_TILES_PER_CHUNK}",
                spec.knobs.max_param_oc_tiles_per_chunk
            ),
        });
    }
    if spec.m == 0 || spec.k == 0 || spec.n == 0 {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!("zero GEMM dimension ({}x{}x{})", spec.m, spec.k, spec.n),
        });
    }
    if spec.w_q.len() != spec.n * spec.k || spec.w_scales.len() != spec.n {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: "weight or scale buffer length mismatch".to_string(),
        });
    }
    validate_w6_spec(spec)?;
    if spec.bits == 6 && batched.act_layout != BatchedActLayout::PlanarTileMajor {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "W6 planes support only the PlanarTileMajor batched input layout (got {:?})",
                batched.act_layout
            ),
        });
    }

    let k_pad = align_up(spec.k, 64);
    // The MAC (and the `@IPT` input) sees `2K` for W6 planes: `[H | L]` against `[4q ; q]`.
    let mac_k = mac_k_pad(spec.bits, k_pad);
    let n_pad = align_up(spec.n, 64);
    let oc_tiles = n_pad / 64;
    let k_tiles = k_pad / 64;
    let bank_interleaved = k_pad >= 128;
    let (batched_in_bytes, batched_out_bytes) =
        validate_batched_m_rows(spec.name, spec.m, mac_k, n_pad, spec.knobs)?;

    let effective_mode = match spec.core_mode {
        CoreMode::Global8 if oc_tiles >= 8 => CoreMode::Global8,
        CoreMode::Global8 | CoreMode::Global4 if oc_tiles >= 4 => CoreMode::Global4,
        _ => CoreMode::Single,
    };
    let is_single_tile = effective_mode == CoreMode::Single && spec.k <= 64 && spec.n <= 64;

    if !is_single_tile && batched.act_layout == BatchedActLayout::RowMajor && spec.m > 1 {
        let super_lim = spec.knobs.max_k_tiles_per_super_chunk.max(2);
        if k_tiles > super_lim || (k_tiles >= 2 && !k_tiles.is_multiple_of(2)) {
            return Err(TargetError::Lowering {
                node: spec.name.to_string(),
                message: format!(
                    "RowMajor batched GEMM requires K=64 or even K_tiles <= {super_lim} (got K_tiles={k_tiles}); use PlanarTileMajor"
                ),
            });
        }
    }

    let timer = n40c_container::compile_timing::Stage::TilePack.start();
    let w_packed = if let Some(Npu40uDecode { w8_tail: tail }) = decode.filter(|d| d.w8_tail != 0)
    {
        let prefix = spec.n - tail;
        let (w4, w8) = spec.w_q.split_at(prefix * spec.k);
        let mut packed =
            pack_weights_npu40_int4_with_interleave(w4, prefix, spec.k, 1, 1, bank_interleaved);
        packed.extend(pack_weights_npu40_int8(
            w8,
            tail,
            spec.k,
            1,
            1,
            bank_interleaved,
        ));
        packed
    } else {
        pack_spec_weights(spec, bank_interleaved)
    };

    let (mut p_bytes, base_shift) = if let Some(ref raw_p) = batched.raw_params_override {
        if raw_p.len() < oc_tiles * 512 {
            return Err(TargetError::Lowering {
                node: spec.name.to_string(),
                message: format!(
                    "raw_params_override too small: {} < {}",
                    raw_p.len(),
                    oc_tiles * 512
                ),
            });
        }
        if spec.knobs.out_is_16() && spec.knobs.o16_headroom_log2 != 0 {
            return Err(TargetError::Lowering {
                node: spec.name.to_string(),
                message: "raw_params_override takes final parameters; O16 headroom must be 1"
                    .to_string(),
            });
        }
        // Final parameters still have to be inside the hardware limits.
        let mut pb = raw_p.clone();
        fit_post_mac_param_tiles(&mut pb, oc_tiles, spec.knobs, spec.name)?;
        (pb, i32::from(raw_p[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF]))
    } else {
        let bias_vec: Vec<f32> = match spec.bias {
            Some(b) => b.to_vec(),
            None => vec![0.0f32; spec.n],
        };
        let (mut pb, bs) = encode_spec_params(spec, &bias_vec)?;
        let o16_shift_delta = if spec.knobs.out_is_16() {
            NPU40_O16_SHIFT_DELTA
        } else {
            0
        };
        let shift_delta =
            (spec.knobs.param_shift_offset - NPU40_POST_MAC_SHIFT_OFFSET) + o16_shift_delta;
        if shift_delta != 0 {
            for blk in pb.as_chunks_mut::<512>().0 {
                let shifted = i32::from(blk[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF]) + shift_delta;
                if !(0..=127).contains(&shifted) {
                    return Err(TargetError::Lowering {
                        node: spec.name.to_string(),
                        message: format!("post-MAC byte[511] out of range: {shifted}"),
                    });
                }
                blk[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF] = shifted as u8;
            }
        }
        fit_post_mac_param_tiles(&mut pb, oc_tiles, spec.knobs, spec.name)?;
        (pb, bs)
    };

    let p_chunk_max = spec
        .knobs
        .max_param_oc_tiles_per_chunk
        .clamp(2, MAX_PARAM_OC_TILES_PER_CHUNK);
    let last_chunk_offset = ((oc_tiles.saturating_sub(1)) / p_chunk_max) * p_chunk_max * 512;
    let min_p_bytes = p_bytes.len().max(last_chunk_offset + 4096);
    p_bytes.resize(align_up(min_p_bytes, 4096), 0);

    timer.finish(w_packed.len() + p_bytes.len());
    let timer = n40c_container::compile_timing::Stage::Emit.start();
    let in_elem_bytes = usize::from(spec.knobs.in_act_bits / 8);
    let out_elem_bytes = usize::from(spec.knobs.out_act_bits / 8);
    let mut arena = GemmArena::new();
    let in_addr = arena.alloc(batched_in_bytes, 4096, 1, spec.name)?;
    let out_addr = arena.alloc(batched_out_bytes, 4096, 2, spec.name)?;
    let tile_bytes = packed_tile_bytes(spec.bits);

    let (w_blobs_raw, w_bank_addrs, p_addr) = match effective_mode {
        CoreMode::Single => {
            let w_addr = arena.alloc(w_packed.len(), 4096, 5, spec.name)?;
            let p_addr = arena.alloc(p_bytes.len(), 4096, 6, spec.name)?;
            (vec![(w_addr, w_packed)], [w_addr; 4], p_addr)
        }
        CoreMode::Global4 | CoreMode::Global8 => {
            let is_global8 = effective_mode == CoreMode::Global8;
            let n_clusters = if is_global8 { 2usize } else { 1usize };
            let slices = partition_oc_tiles(oc_tiles, n_clusters * 4);
            let oc_tile_bytes = k_tiles * tile_bytes;
            let mut w_addrs = [0u64; 4];
            let mut w_blobs = Vec::with_capacity(4);
            for (b, slot_addr) in w_addrs.iter_mut().enumerate() {
                let (tile_lo, tile_hi) = if is_global8 {
                    (slices[2 * b].0, slices[2 * b + 1].0 + slices[2 * b + 1].1)
                } else {
                    (slices[b].0, slices[b].0 + slices[b].1)
                };
                let slice_bytes =
                    w_packed[tile_lo * oc_tile_bytes..tile_hi * oc_tile_bytes].to_vec();
                let addr = arena.alloc_in_bank(b, slice_bytes.len(), 4096, 5, spec.name)?;
                *slot_addr = addr;
                w_blobs.push((addr, slice_bytes));
            }
            let p_addr = arena.alloc(p_bytes.len(), 4096, 6, spec.name)?;
            (w_blobs, w_addrs, p_addr)
        }
        _ => unreachable!(),
    };

    type LocFn = fn(u64) -> TargetLoc;
    struct ExecEntry {
        blob: BinBlob,
        patches: Vec<RlcPatch>,
        blob_addr: u64,
        blob_slot: u32,
    }
    let (cores, data_loc, exec_entries): (Vec<CoreConfig>, LocFn, Vec<ExecEntry>) =
        match effective_mode {
            CoreMode::Single => {
                let w_addr = w_bank_addrs[0];
                let (mut insts, mut patches) = if is_single_tile {
                    emit_single_tile_stream_batched(
                        in_addr,
                        out_addr,
                        w_addr,
                        p_addr,
                        spec.m as u32,
                        spec.bits,
                        spec.knobs,
                        batched,
                        usb,
                    )
                } else {
                    let mut sinsts = Vec::new();
                    let mut spatches = GemmPatches::default();
                    emit_batched_prologue(&mut sinsts, spec.knobs.start_up(), usb);
                    emit_general_gemm_batched_body(
                        &mut sinsts,
                        &mut spatches,
                        in_addr,
                        out_addr,
                        w_addr,
                        p_addr,
                        0,
                        0,
                        0,
                        spec.m as u32,
                        mac_k,
                        n_pad,
                        oc_tiles,
                        spec.bits,
                        spec.knobs,
                        batched,
                        false,
                        decode,
                        None,
                    );
                    emit_single_epilogue(&mut sinsts, usb);
                    (sinsts, spatches.finish())
                };
                if usb {
                    crate::probes_p2::npu40u::single_step_rules(&mut insts, &mut patches);
                }
                let isa_bytes = encode_stream(&insts);
                let isa_len = isa_bytes.len();
                let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6, spec.name)?;
                let boot_bytes =
                    program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false)
                        .to_vec();
                let boot_patch = RlcPatch {
                    base_addr: isa_addr,
                    movi_sites: vec![1],
                    dma_load_sites: vec![6],
                    dma_store_sites: vec![],
                };
                let entries = vec![
                    ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Instructions,
                            vec![single_core_loc(isa_addr)],
                            isa_bytes,
                        ),
                        patches,
                        blob_addr: isa_addr,
                        blob_slot: 0,
                    },
                    ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Bootstrap,
                            vec![single_core_loc(NPU40_IMEM_C0_LOCAL0)],
                            boot_bytes,
                        ),
                        patches: vec![boot_patch],
                        blob_addr: NPU40_IMEM_C0_LOCAL0,
                        blob_slot: if usb { 0x10 } else { 0x14 },
                    },
                ];
                (vec![single_core_cfg()], single_core_loc, entries)
            }
            CoreMode::Global4 | CoreMode::Global8 => {
                let is_global8 = effective_mode == CoreMode::Global8;
                let n_clusters = if is_global8 { 2usize } else { 1usize };
                let mode_mask: u32 = if is_global8 { 0x04 } else { 0x03 };
                let isa_slot: u32 = mode_mask;
                let boot_slot: u32 = 0x10 | mode_mask;
                let slices = partition_oc_tiles(oc_tiles, n_clusters * 4);
                let oc_tile_bytes = k_tiles * tile_bytes;
                let mut entries = Vec::with_capacity(n_clusters * 6);
                let mut core_cfgs = Vec::with_capacity(n_clusters * 5);

                for cl in 0..n_clusters {
                    let cluster_id = (cl + 1) as u16;
                    core_cfgs.extend_from_slice(&global_cluster_core_cfgs(cluster_id, mode_mask));
                    let boot_imem = if cl == 0 {
                        NPU40_IMEM_C0_GLOBAL
                    } else {
                        NPU40_IMEM_C1_GLOBAL
                    };

                    let mut raw_locals: Vec<(Vec<Instruction>, Vec<RlcPatch>)> =
                        Vec::with_capacity(4);
                    for c in 0..4 {
                        let slice_idx = cl * 4 + c;
                        let (tile_start, tile_count) = slices[slice_idx];
                        let w_bank = if is_global8 { slice_idx / 2 } else { slice_idx };
                        let bank_tile_lo = if is_global8 {
                            slices[2 * w_bank].0
                        } else {
                            slices[w_bank].0
                        };
                        let core_w_addr = w_bank_addrs[w_bank];
                        let out_byte_off =
                            (tile_start * spec.m * spec.knobs.out_tile_bytes() as usize) as u32;
                        let w_byte_off = ((tile_start - bank_tile_lo) * oc_tile_bytes) as u32;
                        let p_byte_off = (tile_start * 512) as u32;
                        let mut linsts = Vec::new();
                        let mut lpatches = GemmPatches::default();
                        emit_global_local_prologue(&mut linsts, spec.knobs.start_up());
                        emit_general_gemm_batched_body(
                            &mut linsts,
                            &mut lpatches,
                            in_addr,
                            out_addr,
                            core_w_addr,
                            p_addr,
                            out_byte_off,
                            w_byte_off,
                            p_byte_off,
                            spec.m as u32,
                            mac_k,
                            n_pad,
                            tile_count,
                            spec.bits,
                            spec.knobs,
                            batched,
                            true,
                            None,
                            None,
                        );
                        emit_global_local_epilogue(&mut linsts, true);
                        raw_locals.push((linsts, lpatches.finish()));
                    }

                    let raw_max_bytes = raw_locals
                        .iter()
                        .map(|(ins, _)| ins.len() * 8)
                        .max()
                        .unwrap_or(4096);
                    let common_len = align_up(raw_max_bytes.max(4096), 4096);
                    let mut local_addrs = [0u64; 4];
                    for (c, (mut linsts, lp)) in raw_locals.into_iter().enumerate() {
                        while linsts.len() * 8 < common_len {
                            linsts.push(Instruction::zero_pad());
                        }
                        let lbytes = encode_stream(&linsts);
                        let laddr = arena.alloc(common_len, 4096, 6, spec.name)?;
                        local_addrs[c] = laddr;
                        entries.push(ExecEntry {
                            blob: BinBlob::new(
                                BlobKind::Instructions,
                                vec![global_core_loc(1, mode_mask, laddr)],
                                lbytes,
                            ),
                            patches: lp,
                            blob_addr: laddr,
                            blob_slot: isa_slot,
                        });
                    }

                    let (ginsts, gpatches) =
                        emit_global_controller_stream(&local_addrs, common_len, is_global8, cl);
                    let gbytes = encode_stream(&ginsts);
                    let glen = gbytes.len();
                    let gaddr = arena.alloc(align_up(glen, 4096), 4096, 6, spec.name)?;
                    entries.push(ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Instructions,
                            vec![global_core_loc(1, mode_mask, gaddr)],
                            gbytes,
                        ),
                        patches: gpatches,
                        blob_addr: gaddr,
                        blob_slot: isa_slot,
                    });

                    let boot_bytes =
                        program_loader((gaddr - NPU40_DRAM_BASE_ADDR) as u32, glen, true).to_vec();
                    let boot_patch = RlcPatch {
                        base_addr: gaddr,
                        movi_sites: vec![1],
                        dma_load_sites: vec![6],
                        dma_store_sites: vec![],
                    };
                    entries.push(ExecEntry {
                        blob: BinBlob::new(
                            BlobKind::Bootstrap,
                            vec![global_core_loc(1, mode_mask, boot_imem)],
                            boot_bytes,
                        ),
                        patches: vec![boot_patch],
                        blob_addr: boot_imem,
                        blob_slot: boot_slot,
                    });
                }

                let mk_data_loc: LocFn = if is_global8 {
                    |addr| global_core_loc(1, 0x04, addr)
                } else {
                    |addr| global_core_loc(1, 0x03, addr)
                };
                (core_cfgs, mk_data_loc, entries)
            }
            _ => unreachable!(),
        };

    timer.finish(0);
    let params_blob_idx = w_blobs_raw.len();
    let mut blobs: Vec<BinBlob> = w_blobs_raw
        .into_iter()
        .map(|(addr, bytes)| BinBlob::new(BlobKind::Weights, vec![data_loc(addr)], bytes))
        .collect();
    blobs.push(BinBlob::new(
        BlobKind::Params,
        vec![data_loc(p_addr)],
        p_bytes,
    ));
    let timer = n40c_container::compile_timing::Stage::Emit.start();

    let tail = if spec.n40_version >= 8 {
        let mut inb = Vec::with_capacity(exec_entries.len());
        for entry in exec_entries {
            inb.push(InbEntry {
                blob: entry.blob,
                regions: arena.regions.clone(),
                patches: entry.patches,
                variant_id: 0,
            });
        }
        let ivg_mode_id: u32 = match effective_mode {
            CoreMode::Global8 | CoreMode::All => 0x84,
            CoreMode::Global4 => 0x83,
            CoreMode::Multi => 0x81,
            CoreMode::Single => 0x80,
        };
        TailSection::V8InbIvg {
            inb,
            ivg: vec![IvgMode {
                mode_id: ivg_mode_id,
                variants: vec![IvgVariant {
                    name: format!("prefill_m{}", spec.m),
                    variant_idx: 0,
                    meta: [0, 0, 0, 0],
                    conds: vec![],
                }],
            }],
        }
    } else {
        let mut rlc_groups = Vec::with_capacity(exec_entries.len());
        for entry in exec_entries {
            blobs.push(entry.blob);
            rlc_groups.push(RlcGroup {
                regions: arena.regions.clone(),
                patches: entry.patches,
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: entry.blob_addr,
                    blob_slot: entry.blob_slot,
                }],
            });
        }
        TailSection::V7Rlc(rlc_groups)
    };

    let in_k = if spec.bits == 6 { 2 * spec.k } else { spec.k };
    let in_hwc = [spec.m as u32, 1, in_k as u32];
    let in_hwc_pad = [spec.m as u32, 1, (mac_k * in_elem_bytes) as u32];
    let out_hwc = [spec.m as u32, 1, spec.n as u32];
    let out_hwc_pad = [spec.m as u32, 1, (n_pad * out_elem_bytes) as u32];
    let planar_in = spec.m > 1 && batched.act_layout != BatchedActLayout::RowMajor;
    let planar_out = spec.m > 1;
    let in_map_len = if spec.knobs.in_is_16() || planar_in {
        in_hwc_pad[2]
    } else {
        in_hwc[2]
    };
    let out_map_len = if spec.knobs.out_is_16() || planar_out {
        out_hwc_pad[2]
    } else {
        out_hwc[2]
    };

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![data_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: in_hwc,
        logical_shape: in_hwc,
        padded_shape: in_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![spec.in_scale],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            in_hwc[0],
            in_hwc[1],
            in_hwc_pad[1],
            in_map_len,
        )),
    };
    ipt.recompute_checksums();

    let mut opt = TensorDesc {
        name: "output".to_string(),
        locs: vec![data_loc(out_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: if spec.out_scales.is_some() {
            0x0003
        } else {
            0x0002
        },
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: out_hwc,
        logical_shape: out_hwc,
        padded_shape: out_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: match spec.out_scales {
            Some(os) => os.to_vec(),
            None => vec![spec.out_scale],
        },
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            out_hwc[0],
            out_hwc[1],
            out_hwc_pad[1],
            out_map_len,
        )),
    };
    opt.recompute_checksums();

    let sim_plan = SimPlan {
        paired_shifts: true,
        in_act_bits: spec.knobs.in_act_bits,
        out_act_bits: spec.knobs.out_act_bits,
        input_vid: 0,
        input_vids: Vec::new(),
        output_vid: 1,
        output_vids: vec![1],
        addresses: vec![],
        input_shape: vec![spec.m, spec.k],
        input_shapes: Vec::new(),
        output_shape: vec![spec.m, spec.n],
        input_scale: spec.in_scale,
        input_scales: Vec::new(),
        output_scale: spec.out_scale,
        params_blob_idx: Some(params_blob_idx),
        lut_blob_idx: None,
        ops: vec![SimOp {
            name: spec.name.to_string(),
            inputs: vec![0],
            output: 1,
            out_shape: vec![spec.m, spec.n],
            in_scale: spec.in_scale,
            out_scale: spec.out_scale,
            kind: SimOpKind::Linear {
                weight_blob_idx: 0,
                param_byte_offset: 0,
                base_shift,
                lut_byte_offset: None,
                oc: spec.n,
                ic: spec.k,
                bits: spec.bits,
                bank_interleaved,
                act: FusedAct::None,
                w_scales: spec.w_scales.to_vec(),
                smooth_scales: None,
            },
        }],
    };

    let mut sim_val = serde_json::to_value(&sim_plan).unwrap_or(serde_json::Value::Null);
    if spec.bits == 6
        && let Some(obj) = sim_val.as_object_mut()
    {
        obj.insert("w6_planes_v1".to_string(), w6_planes_meta(spec.k));
    }

    let mma_json = serde_json::json!({
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-llm",
            "srcShapeMap": {
                "input": [1, in_hwc[0], in_hwc[1], in_hwc[2]],
                "output": [1, out_hwc[0], out_hwc[1], out_hwc[2]],
            },
            "projectionName": spec.name,
        },
        "provenance": {
            "compiler": "npu40-open-compiler/n40c",
            "version": "0.1.0",
            "targetDevice": target.name(),
            "bits": spec.bits,
            "mode": format!("{effective_mode:?}"),
            "batched_m": spec.m,
            "act_layout": format!("{:?}", batched.act_layout),
            "out_layout": if spec.m > 1 { "PlanarPerOcTile" } else { "RowMajor" },
        },
        "sg1": {
            "bundleIndex": 0,
            "inputList": ["input"],
            "isUnsupported": false,
            "layerName": "sg1",
            "layerType": "DeepLearning",
            "outputList": ["output"],
            "removeActList": [],
        },
        "n40c_sim": sim_val,
    });

    let mut file = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: spec.n40_version,
            target_arch: target.wire_id(),
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000003",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000003",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: if spec.n40_version >= 8 {
            Some([0u8; 20])
        } else {
            None
        },
        bundles: vec![Bundle {
            mta: [0, 0],
            cores,
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs,
            rmi: vec![
                RmiEntry {
                    id: 16,
                    index: 0,
                    scale: 1.0,
                    zero_point: 0,
                },
                RmiEntry {
                    id: 17,
                    index: 1,
                    scale: 1.0,
                    zero_point: 0,
                },
            ],
            cad: vec![],
            tail,
        }],
    };
    timer.finish_with(|| instruction_bytes(&file));
    file.update_file_checksum();
    Ok(file)
}

/// Compile a multi-variant N40v8 PCIe NPU card GEMM container (`decode_m1` + one or more `prefill_m{M}`
/// batched variants) sharing a single resident 1-bank (`Single`) or 4-bank (`Global4`/`Global8`)
/// `@WEG` weight payload and shared `0xFF44` parameter blob with zero duplicate weight bytes.
///
/// The shared `@IPT`/`@OPT` tensor descriptors retain the `M = 1` decode row contract while the
/// input/output DDR regions are sized for `max_m = max(1, prefill_rows)` rows. Each `@IVG` variant
/// selects its exact row count via `(cond_type=3, axis=8193, op=5, value=rows)` and its layout is
/// recorded in `@MMA.n40c_sim.gemm_variants_v1`.
pub fn compile_npu40_gemm_variants(
    spec: &Npu40GemmSpec<'_>,
    prefill_rows: &[usize],
    batched: BatchedGemmKnobs,
) -> crate::Result<N40File> {
    compile_variants(spec, prefill_rows, batched, None)
}

/// DDR addresses of a compiled container that a new one has to keep.
struct Placement<'a> {
    /// The data in the order of the container: the weight banks, then the parameters.
    resident: &'a [u64],
    /// Input and output.
    io: [u64; 2],
    /// Emit only the prompt programs and place them from this address on.
    programs: Option<u64>,
}

/// [`compile_npu40_gemm_variants`] with given DDR addresses: `io` for input and output, and
/// `resident` for the data in the order of the container (one or four weight banks, then the
/// parameters). Addresses that overlap or leave their DDR bank are an error.
pub fn compile_npu40_gemm_variants_at(
    spec: &Npu40GemmSpec<'_>,
    prefill_rows: &[usize],
    batched: BatchedGemmKnobs,
    resident: &[u64],
    io: [u64; 2],
) -> crate::Result<N40File> {
    let placement = Placement {
        resident,
        io,
        programs: None,
    };
    compile_variants(spec, prefill_rows, batched, Some(placement))
}

/// Prompt programs for the data of a finished one-row container.
pub struct PromptPrograms {
    /// The programs, with variant ids from 1 on.
    pub inb: Vec<InbEntry>,
    pub variants: Vec<IvgVariant>,
    /// Records for `gemm_variants_v1`, with `io_addrs` only for separate prompt buffers.
    pub metadata: Vec<serde_json::Value>,
}

/// Emit only the prompt programs, keeping the input and output addresses of a multi-row pack.
/// The resident weights are already packed, so `spec.w_q` may be empty.
pub fn compile_npu40_gemm_prompt_programs_at(
    spec: &Npu40GemmSpec<'_>,
    prefill_rows: &[usize],
    batched: BatchedGemmKnobs,
    resident: &[u64],
    programs: u64,
    io: [u64; 2],
) -> crate::Result<PromptPrograms> {
    let placement = Placement {
        resident,
        io,
        programs: Some(programs),
    };
    let mut file = compile_variants(spec, prefill_rows, batched, Some(placement))?;
    let error = |message: &str| TargetError::Lowering {
        node: spec.name.to_string(),
        message: message.to_string(),
    };
    let metadata = file.mma[0]
        .decode_json()
        .ok()
        .and_then(
            |mut meta| match &mut meta["n40c_sim"]["gemm_variants_v1"]["variants"] {
                serde_json::Value::Array(variants) => Some(std::mem::take(variants)),
                _ => None,
            },
        )
        .ok_or_else(|| error("the compiler wrote no variant metadata"))?;
    let TailSection::V8InbIvg { inb, mut ivg } = file.bundles.remove(0).tail else {
        return Err(error("the compiler wrote no variant programs"));
    };
    Ok(PromptPrograms {
        inb,
        variants: ivg.remove(0).variants,
        metadata,
    })
}

/// Compile the prompt programs of [`compile_npu40_gemm_variants`] alone. `resident` holds the
/// addresses of the container's data (see [`compile_npu40_gemm_variants_at`]) and `programs` is the
/// first free address in bank 0. The prompt input and output follow the programs, so a loader that
/// keeps them elsewhere needs no space for them.
pub fn compile_npu40_gemm_prompt_programs(
    spec: &Npu40GemmSpec<'_>,
    prefill_rows: &[usize],
    batched: BatchedGemmKnobs,
    resident: &[u64],
    programs: u64,
) -> crate::Result<PromptPrograms> {
    let error = |message: &str| TargetError::Lowering {
        node: spec.name.to_string(),
        message: message.to_string(),
    };
    let compile = |io| {
        compile_npu40_gemm_prompt_programs_at(
            spec,
            prefill_rows,
            batched.clone(),
            resident,
            programs,
            io,
        )
    };
    // The place of the input and output depends on the size of the programs. Measure it with both
    // in the upper half of the bank.
    let half = NPU40_DDR_BANK_STRIDE / 2;
    let far = NPU40_DRAM_BASE_ADDR + half;
    let measured = compile([far, far + half / 2])?;
    let end = measured
        .inb
        .iter()
        .filter(|entry| entry.blob.kind == BlobKind::Instructions)
        .flat_map(|entry| {
            let len = entry.blob.data.len() as u64;
            entry.blob.locs.iter().map(move |loc| loc.npu_addr + len)
        })
        .max()
        .ok_or_else(|| error("the compiler wrote no prompt program"))?;
    let input = end.next_multiple_of(4096);
    let in_bytes = measured.inb[0]
        .regions
        .iter()
        .find(|region| region.kind == 1)
        .map(|region| region.size)
        .ok_or_else(|| error("the prompt programs have no input region"))?;
    let io = [input, (input + in_bytes).next_multiple_of(4096)];
    let mut result = compile(io)?;
    for variant in &mut result.metadata {
        variant["io_addrs"] = serde_json::json!(io);
    }
    Ok(result)
}

fn compile_variants(
    spec: &Npu40GemmSpec<'_>,
    prefill_rows: &[usize],
    batched: BatchedGemmKnobs,
    fixed: Option<Placement<'_>>,
) -> crate::Result<N40File> {
    let added_programs = fixed.as_ref().and_then(|fixed| fixed.programs);
    if spec.m != 1 {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "compile_npu40_gemm_variants requires decode base spec.m == 1, got {}",
                spec.m
            ),
        });
    }
    if spec.n40_version < 8 {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "compile_npu40_gemm_variants requires N40v8 (@INB/@IVG), got v{}",
                spec.n40_version
            ),
        });
    }
    if spec.bias.is_some() {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: "compile_npu40_gemm_variants requires zero MAC bias for independent per-row dynamic scaling".to_string(),
        });
    }
    if prefill_rows.is_empty() {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: "compile_npu40_gemm_variants requires at least one prefill_rows > 1"
                .to_string(),
        });
    }
    let mut prev_m = 1usize;
    for &m in prefill_rows {
        if m <= prev_m {
            return Err(TargetError::Lowering {
                node: spec.name.to_string(),
                message: format!(
                    "prefill_rows must be strictly increasing and > 1, got {prefill_rows:?}"
                ),
            });
        }
        prev_m = m;
    }
    let max_m = *prefill_rows.last().unwrap();

    if spec.k == 0 || spec.n == 0 || !matches!(spec.bits, 2 | 4 | 6 | 8) {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "invalid GEMM spec: m={} k={} n={} bits={}",
                spec.m, spec.k, spec.n, spec.bits
            ),
        });
    }
    let needs_weight_codes = added_programs.is_none() || !spec.w_q.is_empty();
    if (needs_weight_codes && spec.w_q.len() != spec.n * spec.k) || spec.w_scales.len() != spec.n {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "weight/scale shape mismatch: w_q={} (expected {}), w_scales={} (expected {})",
                spec.w_q.len(),
                spec.n * spec.k,
                spec.w_scales.len(),
                spec.n
            ),
        });
    }
    if let Some(os) = spec.out_scales
        && os.len() != spec.n
    {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "out_scales length mismatch: got {}, expected {}",
                os.len(),
                spec.n
            ),
        });
    }
    if !matches!(spec.knobs.in_act_bits, 8 | 16) || !matches!(spec.knobs.out_act_bits, 8 | 16) {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "unsupported activation widths: in={} out={} (expected 8 or 16)",
                spec.knobs.in_act_bits, spec.knobs.out_act_bits
            ),
        });
    }
    validate_k_super_chunk_limit(spec.name, spec.knobs.max_k_tiles_per_super_chunk)?;
    validate_w6_spec(spec)?;
    if spec.bits == 6 && batched.act_layout != BatchedActLayout::PlanarTileMajor {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "W6 planes support only the PlanarTileMajor batched input layout (got {:?})",
                batched.act_layout
            ),
        });
    }

    let k_pad = align_up(spec.k, 64);
    // The MAC (and the `@IPT` input) sees `2K` for W6 planes: `[H | L]` against `[4q ; q]`.
    let mac_k = mac_k_pad(spec.bits, k_pad);
    let n_pad = align_up(spec.n, 64);
    let k_tiles = k_pad / 64;
    let oc_tiles = n_pad / 64;
    let mut max_in_bytes = 0usize;
    let mut max_out_bytes = 0usize;
    for &m in prefill_rows {
        let (ib, ob) = validate_batched_m_rows(spec.name, m, mac_k, n_pad, spec.knobs)?;
        max_in_bytes = max_in_bytes.max(ib);
        max_out_bytes = max_out_bytes.max(ob);
    }
    let effective_mode = match spec.core_mode {
        CoreMode::Global8 if oc_tiles >= 8 => CoreMode::Global8,
        CoreMode::Global8 | CoreMode::Global4 if oc_tiles >= 4 => CoreMode::Global4,
        CoreMode::Global8 | CoreMode::Global4 | CoreMode::Single | CoreMode::Multi => {
            CoreMode::Single
        }
        CoreMode::All => {
            return Err(TargetError::Lowering {
                node: spec.name.to_string(),
                message: "compile_npu40_gemm_variants does not support CoreMode::All".to_string(),
            });
        }
    };
    let is_single_tile = effective_mode == CoreMode::Single && k_tiles == 1 && oc_tiles == 1;
    let bank_interleaved = !is_single_tile && k_tiles >= 2;

    let timer = n40c_container::compile_timing::Stage::TilePack.start();
    // Prompt-only emission reserves the same weight regions using their tile sizes.
    let w_packed = added_programs
        .is_none()
        .then(|| pack_spec_weights(spec, bank_interleaved));

    // 2. Encode 0xFF44 post-MAC parameters ONCE (shared across all variants).
    let bias_vec = vec![0.0f32; spec.n];
    let (mut p_bytes, base_shift) = encode_spec_params(spec, &bias_vec)?;
    let o16_shift_delta = if spec.knobs.out_is_16() {
        NPU40_O16_SHIFT_DELTA
    } else {
        0
    };
    let shift_delta =
        (spec.knobs.param_shift_offset - NPU40_POST_MAC_SHIFT_OFFSET) + o16_shift_delta;
    if shift_delta != 0 {
        for blk in p_bytes.as_chunks_mut::<512>().0 {
            let cur = i32::from(blk[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF]);
            let shifted = cur + shift_delta;
            if !(0..=127).contains(&shifted) {
                return Err(TargetError::Lowering {
                    node: spec.name.to_string(),
                    message: format!(
                        "A16/O16 shift adjustment out of range: byte[511]={cur} + delta={shift_delta} = {shifted}"
                    ),
                });
            }
            blk[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF] = shifted as u8;
        }
    }
    fit_post_mac_param_tiles(&mut p_bytes, oc_tiles, spec.knobs, spec.name)?;
    let p_chunk_max = spec
        .knobs
        .max_param_oc_tiles_per_chunk
        .clamp(2, MAX_PARAM_OC_TILES_PER_CHUNK);
    let last_chunk_offset = ((oc_tiles.saturating_sub(1)) / p_chunk_max) * p_chunk_max * 512;
    let min_p_bytes = p_bytes.len().max(last_chunk_offset + 4096);
    p_bytes.resize(align_up(min_p_bytes, 4096), 0);

    // 3. Allocate shared I/O (sized for max_m rows), 1-bank or 4-bank weights, and params ONCE.
    timer.finish(w_packed.as_ref().map_or(0, Vec::len) + p_bytes.len());
    let timer = n40c_container::compile_timing::Stage::Emit.start();
    let in_elem_bytes = usize::from(spec.knobs.in_act_bits / 8);
    let out_elem_bytes = usize::from(spec.knobs.out_act_bits / 8);
    let mut arena = GemmArena::new();
    let weight_count = if effective_mode == CoreMode::Single {
        1
    } else {
        4
    };
    if fixed
        .as_ref()
        .is_some_and(|fixed| fixed.resident.len() != weight_count + 1)
    {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!(
                "expected {weight_count} fixed weight addresses and one params address"
            ),
        });
    }
    let (in_addr, out_addr) = if let Some(Placement {
        io: [input, output],
        ..
    }) = fixed
    {
        (
            arena.reserve(input, max_in_bytes, 1, spec.name)?,
            arena.reserve(output, max_out_bytes, 2, spec.name)?,
        )
    } else {
        (
            arena.alloc(max_in_bytes, 4096, 1, spec.name)?,
            arena.alloc(max_out_bytes, 4096, 2, spec.name)?,
        )
    };
    let alloc_data = |arena: &mut GemmArena, index: usize, bank: usize, size, kind| {
        if let Some(fixed) = &fixed {
            let addr = fixed.resident[index];
            if addr
                .checked_sub(NPU40_DRAM_BASE_ADDR)
                .map(|off| off / NPU40_DDR_BANK_STRIDE)
                != Some(bank as u64)
            {
                return Err(TargetError::Lowering {
                    node: spec.name.to_string(),
                    message: format!("fixed DDR address {addr:#x} is outside bank {bank}"),
                });
            }
            arena.reserve(addr, size, kind, spec.name)
        } else {
            arena.alloc_in_bank(bank, size, 4096, kind, spec.name)
        }
    };
    let tile_bytes = packed_tile_bytes(spec.bits);

    let (w_blobs_raw, w_bank_addrs, p_addr) = match effective_mode {
        CoreMode::Single => {
            let w_size = w_packed
                .as_ref()
                .map_or(k_tiles * oc_tiles * tile_bytes, Vec::len);
            let w_addr = alloc_data(&mut arena, 0, 0, w_size, 5)?;
            let p_addr = alloc_data(&mut arena, 1, 0, p_bytes.len(), 6)?;
            (
                vec![(w_addr, w_packed.unwrap_or_default())],
                [w_addr; 4],
                p_addr,
            )
        }
        CoreMode::Global4 | CoreMode::Global8 => {
            let is_global8 = effective_mode == CoreMode::Global8;
            let n_clusters = if is_global8 { 2usize } else { 1usize };
            let slices = partition_oc_tiles(oc_tiles, n_clusters * 4);
            let oc_tile_bytes = k_tiles * tile_bytes;
            let mut w_addrs = [0u64; 4];
            let mut w_blobs = Vec::with_capacity(4);
            for (b, slot_addr) in w_addrs.iter_mut().enumerate() {
                let (tile_lo, tile_hi) = if is_global8 {
                    (slices[2 * b].0, slices[2 * b + 1].0 + slices[2 * b + 1].1)
                } else {
                    (slices[b].0, slices[b].0 + slices[b].1)
                };
                let bytes = tile_lo * oc_tile_bytes..tile_hi * oc_tile_bytes;
                let addr = alloc_data(&mut arena, b, b, bytes.len(), 5)?;
                let slice_bytes = w_packed
                    .as_ref()
                    .map_or_else(Vec::new, |weights| weights[bytes].to_vec());
                *slot_addr = addr;
                w_blobs.push((addr, slice_bytes));
            }
            let p_addr = alloc_data(&mut arena, 4, 0, p_bytes.len(), 6)?;
            (w_blobs, w_addrs, p_addr)
        }
        _ => unreachable!(),
    };
    let shared_region_count = arena.regions.len();
    if let Some(addr) = added_programs {
        arena.cursors[0] = addr
            .checked_sub(NPU40_DRAM_BASE_ADDR)
            .filter(|&off| off < NPU40_DDR_BANK_STRIDE)
            .ok_or_else(|| TargetError::Lowering {
                node: spec.name.to_string(),
                message: format!("program address {addr:#x} is outside bank 0"),
            })?;
    }

    type LocFn = fn(u64) -> TargetLoc;
    let (cores, data_loc): (Vec<CoreConfig>, LocFn) = match effective_mode {
        CoreMode::Single => (vec![single_core_cfg()], single_core_loc),
        CoreMode::Global4 => (global_cluster_core_cfgs(1, 0x03).to_vec(), |addr| {
            global_core_loc(1, 0x03, addr)
        }),
        CoreMode::Global8 => {
            let mut c = Vec::with_capacity(10);
            c.extend_from_slice(&global_cluster_core_cfgs(1, 0x04));
            c.extend_from_slice(&global_cluster_core_cfgs(2, 0x04));
            (c, |addr| global_core_loc(1, 0x04, addr))
        }
        _ => unreachable!(),
    };

    // 4. Emit variant 0 (decode M=1) + variants 1.. (batched prefill M>1) into @INB + @IVG.
    let mut variant_rows_list: Vec<usize> = Vec::with_capacity(1 + prefill_rows.len());
    variant_rows_list.push(1);
    variant_rows_list.extend_from_slice(prefill_rows);

    let mut inb: Vec<InbEntry> = Vec::new();
    let mut ivg_variants: Vec<IvgVariant> = Vec::with_capacity(variant_rows_list.len());
    let mut meta_variants: Vec<serde_json::Value> = Vec::with_capacity(variant_rows_list.len());

    let effective_batched_layout = batched.act_layout;
    let effective_batched = BatchedGemmKnobs {
        act_layout: effective_batched_layout,
        ..batched
    };
    let batched_layout_tag = match effective_batched_layout {
        BatchedActLayout::PlanarTileMajor => "planar_tile_major",
        BatchedActLayout::RowMajor => "row_major",
        BatchedActLayout::ParityChunkRow => "parity_chunk_row",
        BatchedActLayout::TileMajor => "tile_major",
    };

    let first_variant = usize::from(added_programs.is_some());
    for (vi, &m_rows) in variant_rows_list.iter().enumerate().skip(first_variant) {
        let reuse = match effective_mode {
            CoreMode::Global8 | CoreMode::Global4 => {
                let workers = if effective_mode == CoreMode::Global8 {
                    8
                } else {
                    4
                };
                PromptReuse::plan(spec, &effective_batched, m_rows, mac_k, oc_tiles, workers)
            }
            _ => None,
        };
        let split_rows = reuse.is_some_and(|p| p.split);
        let variant_id = vi as u32;
        let var_reg_start = arena.regions.len();
        let mut var_blobs: Vec<(BinBlob, Vec<RlcPatch>)> = Vec::new();

        match effective_mode {
            CoreMode::Single => {
                let w_addr = w_bank_addrs[0];
                let (insts, patches) = if m_rows == 1 {
                    if is_single_tile {
                        emit_single_tile_stream(
                            in_addr, out_addr, w_addr, p_addr, 1, spec.bits, spec.knobs,
                        )
                    } else {
                        emit_general_gemm_m1_stream(
                            in_addr, out_addr, w_addr, p_addr, mac_k, n_pad, spec.bits, spec.knobs,
                        )
                    }
                } else if is_single_tile {
                    emit_single_tile_stream_batched(
                        in_addr,
                        out_addr,
                        w_addr,
                        p_addr,
                        m_rows as u32,
                        spec.bits,
                        spec.knobs,
                        &effective_batched,
                        false,
                    )
                } else {
                    let mut sinsts = Vec::new();
                    let mut spatches = GemmPatches::default();
                    emit_prologue(&mut sinsts, spec.knobs.start_up());
                    emit_general_gemm_batched_body(
                        &mut sinsts,
                        &mut spatches,
                        in_addr,
                        out_addr,
                        w_addr,
                        p_addr,
                        0,
                        0,
                        0,
                        m_rows as u32,
                        mac_k,
                        n_pad,
                        oc_tiles,
                        spec.bits,
                        spec.knobs,
                        &effective_batched,
                        false,
                        None,
                        None,
                    );
                    emit_epilogue(&mut sinsts);
                    (sinsts, spatches.finish())
                };
                let isa_bytes = encode_stream(&insts);
                let isa_len = isa_bytes.len();
                let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6, spec.name)?;
                let boot_bytes =
                    program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false)
                        .to_vec();
                let boot_patch = RlcPatch {
                    base_addr: isa_addr,
                    movi_sites: vec![1],
                    dma_load_sites: vec![6],
                    dma_store_sites: vec![],
                };
                var_blobs.push((
                    BinBlob::new(
                        BlobKind::Instructions,
                        vec![single_core_loc(isa_addr)],
                        isa_bytes,
                    ),
                    patches,
                ));
                var_blobs.push((
                    BinBlob::new(
                        BlobKind::Bootstrap,
                        vec![single_core_loc(NPU40_IMEM_C0_LOCAL0)],
                        boot_bytes,
                    ),
                    vec![boot_patch],
                ));
            }
            CoreMode::Global4 | CoreMode::Global8 => {
                let is_global8 = effective_mode == CoreMode::Global8;
                let var_decode_g4 = is_global8 && m_rows == 1 && batched.decode_global4;
                let var_is_global8 = is_global8 && !var_decode_g4;
                let n_clusters = if var_is_global8 { 2usize } else { 1usize };
                let mode_mask: u32 = if is_global8 { 0x04 } else { 0x03 };
                let slices = partition_oc_tiles(oc_tiles, if is_global8 { 8 } else { 4 });
                let oc_tile_bytes = k_tiles * tile_bytes;

                for cl in 0..n_clusters {
                    let boot_imem = if cl == 0 {
                        NPU40_IMEM_C0_GLOBAL
                    } else {
                        NPU40_IMEM_C1_GLOBAL
                    };
                    let mut raw_locals: Vec<(Vec<Instruction>, Vec<RlcPatch>)> =
                        Vec::with_capacity(4);
                    for c in 0..4 {
                        let slice_idx = cl * 4 + c;
                        let worker = reuse.map(|p| p.worker(slice_idx));
                        let (tile_start, tile_count, w_bank, bank_tile_lo) = if var_decode_g4 {
                            // Cluster-0 local core `c` owns the exact 2-core tile span in DDR bank `c`.
                            let lo = slices[2 * c].0;
                            let cnt = slices[2 * c].1 + slices[2 * c + 1].1;
                            (lo, cnt, c, lo)
                        } else if split_rows {
                            let bank = slice_idx / 2;
                            let (lo, left) = slices[2 * bank];
                            (lo, left + slices[2 * bank + 1].1, bank, lo)
                        } else if is_global8 {
                            let (ts, tc) = slices[slice_idx];
                            let wb = slice_idx / 2;
                            (ts, tc, wb, slices[2 * wb].0)
                        } else {
                            let (ts, tc) = slices[slice_idx];
                            (ts, tc, slice_idx, ts)
                        };
                        let core_w_addr = w_bank_addrs[w_bank];
                        let out_byte_off =
                            (tile_start * m_rows * spec.knobs.out_tile_bytes() as usize) as u32
                                + worker.map_or(0, |p| p.first_row * 64);
                        let w_byte_off = ((tile_start - bank_tile_lo) * oc_tile_bytes) as u32;
                        let p_byte_off = (tile_start * 512) as u32;
                        let mut linsts = Vec::new();
                        let mut lpatches = GemmPatches::default();
                        emit_global_local_prologue(&mut linsts, spec.knobs.start_up());
                        if m_rows == 1 {
                            emit_general_gemm_m1_body(
                                &mut linsts,
                                &mut lpatches,
                                in_addr,
                                out_addr,
                                core_w_addr,
                                p_addr,
                                out_byte_off,
                                w_byte_off,
                                p_byte_off,
                                mac_k,
                                tile_count,
                                spec.bits,
                                spec.knobs,
                                true,
                            );
                        } else {
                            emit_general_gemm_batched_body(
                                &mut linsts,
                                &mut lpatches,
                                in_addr,
                                out_addr,
                                core_w_addr,
                                p_addr,
                                out_byte_off,
                                w_byte_off,
                                p_byte_off,
                                worker.map_or(m_rows as u32, PromptReuse::rows),
                                mac_k,
                                n_pad,
                                tile_count,
                                spec.bits,
                                spec.knobs,
                                &effective_batched,
                                true,
                                None,
                                worker,
                            );
                        }
                        emit_global_local_epilogue(&mut linsts, true);
                        raw_locals.push((linsts, lpatches.finish()));
                    }

                    let raw_max_bytes = raw_locals
                        .iter()
                        .map(|(ins, _)| ins.len() * 8)
                        .max()
                        .unwrap_or(4096);
                    let common_len = align_up(raw_max_bytes.max(4096), 4096);
                    let limit = n40c_isa::SRAM_DONE_DOORBELL - n40c_isa::SRAM_IMEM_BASE;
                    if reuse.is_some() && common_len >= limit as usize {
                        return Err(TargetError::Lowering {
                            node: spec.name.to_string(),
                            message: format!(
                                "M={m_rows} local code ({common_len} B) reaches the IMEM doorbell"
                            ),
                        });
                    }
                    let mut local_addrs = [0u64; 4];
                    for (c, (mut linsts, lp)) in raw_locals.into_iter().enumerate() {
                        while linsts.len() * 8 < common_len {
                            linsts.push(Instruction::zero_pad());
                        }
                        let lbytes = encode_stream(&linsts);
                        let laddr = arena.alloc(common_len, 4096, 6, spec.name)?;
                        local_addrs[c] = laddr;
                        var_blobs.push((
                            BinBlob::new(
                                BlobKind::Instructions,
                                vec![global_core_loc(1, mode_mask, laddr)],
                                lbytes,
                            ),
                            lp,
                        ));
                    }

                    let (ginsts, gpatches) =
                        emit_global_controller_stream(&local_addrs, common_len, var_is_global8, cl);
                    let gbytes = encode_stream(&ginsts);
                    let glen = gbytes.len();
                    let gaddr = arena.alloc(align_up(glen, 4096), 4096, 6, spec.name)?;
                    var_blobs.push((
                        BinBlob::new(
                            BlobKind::Instructions,
                            vec![global_core_loc(1, mode_mask, gaddr)],
                            gbytes,
                        ),
                        gpatches,
                    ));

                    let boot_bytes =
                        program_loader((gaddr - NPU40_DRAM_BASE_ADDR) as u32, glen, true).to_vec();
                    let boot_patch = RlcPatch {
                        base_addr: gaddr,
                        movi_sites: vec![1],
                        dma_load_sites: vec![6],
                        dma_store_sites: vec![],
                    };
                    var_blobs.push((
                        BinBlob::new(
                            BlobKind::Bootstrap,
                            vec![global_core_loc(1, mode_mask, boot_imem)],
                            boot_bytes,
                        ),
                        vec![boot_patch],
                    ));
                }
            }
            _ => unreachable!(),
        }

        let mut var_regions =
            Vec::with_capacity(shared_region_count + (arena.regions.len() - var_reg_start));
        var_regions.extend_from_slice(&arena.regions[..shared_region_count]);
        var_regions.extend_from_slice(&arena.regions[var_reg_start..]);
        for (blob, patches) in var_blobs {
            inb.push(InbEntry {
                blob,
                regions: var_regions.clone(),
                patches,
                variant_id,
            });
        }

        let vname = if m_rows == 1 {
            "decode_m1".to_string()
        } else {
            format!("prefill_m{m_rows}")
        };
        let layout_tag = if m_rows == 1 {
            "row_major"
        } else {
            batched_layout_tag
        };
        ivg_variants.push(IvgVariant {
            name: vname,
            variant_idx: variant_id,
            meta: [0, 0, 0, 0],
            conds: vec![IvgCond {
                cond_type: 3,
                axis: 8193,
                op: 5,
                value: m_rows as u64,
            }],
        });
        let out_layout_tag = if m_rows == 1 {
            "row_major"
        } else {
            "planar_per_oc_tile"
        };
        let var_k_super_lim = if m_rows == 1 {
            spec.knobs.max_k_tiles_per_super_chunk.max(2) as u32
        } else {
            batched_super_chunk_lim(
                m_rows as u32,
                spec.knobs.in_tile_bytes(),
                spec.knobs.max_k_tiles_per_super_chunk,
            )
        };
        let mut vm = serde_json::json!({
            "id": variant_id,
            "rows": m_rows,
            "input_layout": layout_tag,
            "output_layout": out_layout_tag,
            "k_super_lim": var_k_super_lim,
        });
        if effective_mode == CoreMode::Global8 && m_rows == 1 && batched.decode_global4 {
            vm["core_mode"] = serde_json::json!("global4");
        }
        if split_rows {
            vm["row_splits"] = serde_json::json!(2);
        }
        meta_variants.push(vm);
    }

    if added_programs.is_some() {
        let mut regions = arena.regions.clone();
        regions.sort_unstable_by_key(|region| region.npu_addr);
        if let Some(pair) = regions
            .windows(2)
            .find(|pair| pair[0].npu_addr + pair[0].size > pair[1].npu_addr)
        {
            return Err(TargetError::Lowering {
                node: spec.name.to_string(),
                message: format!(
                    "the prompt programs overlap other data at {:#x}",
                    pair[1].npu_addr
                ),
            });
        }
    }

    timer.finish(0);
    let params_blob_idx = w_blobs_raw.len();
    let mut blobs: Vec<BinBlob> = w_blobs_raw
        .into_iter()
        .map(|(addr, bytes)| BinBlob::new(BlobKind::Weights, vec![data_loc(addr)], bytes))
        .collect();
    blobs.push(BinBlob::new(
        BlobKind::Params,
        vec![data_loc(p_addr)],
        p_bytes,
    ));
    let timer = n40c_container::compile_timing::Stage::Emit.start();

    let ivg_mode_id: u32 = match effective_mode {
        CoreMode::Global8 | CoreMode::All => 0x84,
        CoreMode::Global4 => 0x83,
        CoreMode::Multi => 0x81,
        CoreMode::Single => 0x80,
    };
    let tail = TailSection::V8InbIvg {
        inb,
        ivg: vec![IvgMode {
            mode_id: ivg_mode_id,
            variants: ivg_variants,
        }],
    };

    // Decode-compatible [1, 1, K] / [1, 1, N] shared tensor descriptors.
    let in_k = if spec.bits == 6 { 2 * spec.k } else { spec.k };
    let in_hwc = [1u32, 1, in_k as u32];
    let in_hwc_pad = [1u32, 1, (mac_k * in_elem_bytes) as u32];
    let out_hwc = [1u32, 1, spec.n as u32];
    let out_hwc_pad = [1u32, 1, (n_pad * out_elem_bytes) as u32];
    let in_map_len = if spec.knobs.in_is_16() {
        in_hwc_pad[2]
    } else {
        in_hwc[2]
    };
    let out_map_len = if spec.knobs.out_is_16() {
        out_hwc_pad[2]
    } else {
        out_hwc[2]
    };

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![data_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: in_hwc,
        logical_shape: in_hwc,
        padded_shape: in_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![spec.in_scale],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            in_hwc[0],
            in_hwc[1],
            in_hwc_pad[1],
            in_map_len,
        )),
    };
    ipt.recompute_checksums();

    let mut opt = TensorDesc {
        name: "output".to_string(),
        locs: vec![data_loc(out_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: if spec.out_scales.is_some() {
            0x0003
        } else {
            0x0002
        },
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: out_hwc,
        logical_shape: out_hwc,
        padded_shape: out_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: spec
            .out_scales
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![spec.out_scale]),
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            out_hwc[0],
            out_hwc[1],
            out_hwc_pad[1],
            out_map_len,
        )),
    };
    opt.recompute_checksums();

    let sim_plan = SimPlan {
        paired_shifts: true,
        in_act_bits: spec.knobs.in_act_bits,
        out_act_bits: spec.knobs.out_act_bits,
        input_vid: 0,
        input_vids: Vec::new(),
        output_vid: 1,
        output_vids: vec![1],
        addresses: vec![],
        input_shape: vec![1, spec.k],
        input_shapes: Vec::new(),
        output_shape: vec![1, spec.n],
        input_scale: spec.in_scale,
        input_scales: Vec::new(),
        output_scale: spec.out_scale,
        params_blob_idx: Some(params_blob_idx),
        lut_blob_idx: None,
        ops: vec![SimOp {
            name: spec.name.to_string(),
            inputs: vec![0],
            output: 1,
            out_shape: vec![1, spec.n],
            in_scale: spec.in_scale,
            out_scale: spec.out_scale,
            kind: SimOpKind::Linear {
                weight_blob_idx: 0,
                param_byte_offset: 0,
                base_shift,
                lut_byte_offset: None,
                oc: spec.n,
                ic: spec.k,
                bits: spec.bits,
                bank_interleaved,
                act: FusedAct::None,
                w_scales: spec.w_scales.to_vec(),
                smooth_scales: None,
            },
        }],
    };
    let mut sim_val = serde_json::to_value(&sim_plan).unwrap_or(serde_json::Value::Null);
    if let Some(obj) = sim_val.as_object_mut() {
        obj.insert(
            "gemm_variants_v1".to_string(),
            serde_json::json!({
                "max_rows": max_m,
                "k_super_lim": spec.knobs.max_k_tiles_per_super_chunk.max(2),
                "variants": meta_variants,
            }),
        );
        if spec.bits == 6 {
            obj.insert("w6_planes_v1".to_string(), w6_planes_meta(spec.k));
        }
    }

    let mma_json = serde_json::json!({
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-llm",
            "srcShapeMap": {
                "input": [1, in_hwc[0], in_hwc[1], in_hwc[2]],
                "output": [1, out_hwc[0], out_hwc[1], out_hwc[2]],
            },
            "projectionName": spec.name,
        },
        "sg1": {
            "bundleIndex": 0,
            "inputList": ["input"],
            "isUnsupported": false,
            "layerName": "sg1",
            "layerType": "DeepLearning",
            "outputList": ["output"],
            "removeActList": [],
        },
        "n40c_sim": sim_val,
    });

    let mut file = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: spec.n40_version,
            target_arch: TARGET_ARCH_NPU40_R2,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000003",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000003",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: Some([0u8; 20]),
        bundles: vec![Bundle {
            mta: [0, 0],
            cores,
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs,
            rmi: vec![
                RmiEntry {
                    id: 16,
                    index: 0,
                    scale: 1.0,
                    zero_point: 0,
                },
                RmiEntry {
                    id: 17,
                    index: 1,
                    scale: 1.0,
                    zero_point: 0,
                },
            ],
            cad: vec![],
            tail,
        }],
    };
    timer.finish_with(|| instruction_bytes(&file));
    file.update_file_checksum();
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, VecDeque};

    struct SimStats {
        steps: usize,
        halted: bool,
        deadlocks: Vec<String>,
        u1_max_line: u32,
        param_bytes: u64,
        weight_bytes: u64,
        out_stores: Vec<(u32, u32)>,
        mac_oc_tiles: Vec<u32>,
        mac_commits: usize,
    }

    /// True asynchronous multi-unit FIFO hardware scoreboard + dataflow simulator for emitted
    /// PCIe NPU card GEMM streams (models MAC0/MAC1/MAC_OUT/VEC/SFU/u0/u1/u3/u4/u5 FIFOs, SRAM_08,
    /// scalar ALU/BR_6b loops, DMA line bounds, and MAC_EXEC register arguments).
    #[allow(clippy::too_many_arguments)]
    fn sim_async_scoreboard(
        insts: &[Instruction],
        start_wi: usize,
        is_reentry: bool,
        in_off: u32,
        out_off: u32,
        w_off: u32,
        p_off: u32,
        k_pad: u32,
        bits: u8,
    ) -> SimStats {
        let mut r = [0u32; 64];
        r[0] = 0;
        r[1] = 1;
        let mut pc = start_wi;

        let units: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10];
        let mut fifos: [VecDeque<(usize, u16, u16, bool)>; 16] =
            std::array::from_fn(|_| VecDeque::new());
        let mut tokens = [[0i32; 16]; 16];
        if !is_reentry {
            // 0xFF14 bootstrap executed u=1 (bit 6) with sig=0x0040
            tokens[6][6] = 1;
        }
        let mut sram08: BTreeMap<u32, i32> = BTreeMap::new();
        let mut pending: [Vec<(u16, u16)>; 16] = std::array::from_fn(|_| Vec::new());

        let drain_ready = |fifos: &mut [VecDeque<(usize, u16, u16, bool)>; 16],
                           tokens: &mut [[i32; 16]; 16],
                           sram08: &mut BTreeMap<u32, i32>| {
            let mut progressed = true;
            while progressed {
                progressed = false;
                for &ubit in &units {
                    while let Some(&(_, sig, wait, check_self_peer)) = fifos[ubit].front() {
                        let need_s8 = (wait & 0xc000) == 0xc000;
                        let um = 1u32 << ubit;
                        if need_s8 && *sram08.get(&um).unwrap_or(&0) <= 0 {
                            break;
                        }
                        let lo_bit = if check_self_peer { 0 } else { 2 };
                        let mut ok = true;
                        for (sb, &tok) in tokens[ubit].iter().enumerate().take(14).skip(lo_bit) {
                            if ((wait >> sb) & 1) != 0 && tok <= 0 {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                        fifos[ubit].pop_front();
                        if need_s8 {
                            *sram08.entry(um).or_default() -= 1;
                        }
                        for (sb, tok) in tokens[ubit].iter_mut().enumerate().take(14).skip(lo_bit) {
                            if ((wait >> sb) & 1) != 0 {
                                *tok -= 1;
                            }
                        }
                        for (db, row) in tokens.iter_mut().enumerate().take(14) {
                            if ((sig >> db) & 1) != 0 {
                                row[ubit] += 1;
                            }
                        }
                        progressed = true;
                    }
                }
            }
        };

        let mut steps = 0usize;
        let mut halted = false;
        let mut u1_max_line = 0u32;
        let mut param_bytes = 0u64;
        let mut weight_bytes = 0u64;
        let mut prev_w_bank: Option<u32> = None;
        let mut expect_param_reload_ch3_wait = false;
        let mut param_reload_count = 0usize;
        let mut out_stores = Vec::new();
        let mut mac_oc_tiles = Vec::new();
        let mut mac_commits = 0usize;
        let max_steps = 2_000_000usize;

        while pc < insts.len() && steps < max_steps {
            steps += 1;
            let ins = insts[pc];
            let lo = ins.lo;
            let hi = ins.hi;
            let op = hi >> 24;
            let mut next_pc = pc + 1;

            match op {
                0x20 => {
                    let rd = (hi & 63) as usize;
                    if rd >= 2 {
                        r[rd] = lo;
                    }
                }
                0x24 => {
                    let rhi = ((hi >> 6) & 63) as usize;
                    let rlo = (hi & 63) as usize;
                    if rhi >= 2 {
                        r[rhi] = (lo >> 16) & 0xffff;
                    }
                    if rlo >= 2 {
                        r[rlo] = lo & 0xffff;
                    }
                }
                0x2c | 0x2e => {
                    let rd0 = (hi & 63) as usize;
                    let rs0 = ((lo >> 26) & 63) as usize;
                    let rd1 = ((hi >> 6) & 63) as usize;
                    let rs1 = ((lo >> 20) & 63) as usize;
                    if rd0 >= 2 {
                        r[rd0] = r[rs0];
                    }
                    if op == 0x2c && rd1 >= 2 {
                        r[rd1] = r[rs1];
                    }
                }
                0x48 => {
                    let sub = (hi >> 16) & 0xf0;
                    let rs = ((hi >> 6) & 63) as usize;
                    let rd = (hi & 63) as usize;
                    if rd >= 2 {
                        r[rd] = match sub {
                            0x00 | 0x10 => r[rs].wrapping_add(lo),
                            0x20 | 0x30 => r[rs].wrapping_shl(lo & 31),
                            0x40 | 0x50 => r[rs].wrapping_shr(lo & 31),
                            _ => r[rd],
                        };
                    }
                }
                0x68 => {
                    if !(hi == 0x6800_0040 && lo == 0) {
                        let ra = ((hi >> 6) & 63) as usize;
                        let rb = (hi & 63) as usize;
                        if r[ra] == r[rb] {
                            next_pc = (lo / 8) as usize;
                        }
                    }
                }
                0x6b => {
                    let ra = ((hi >> 6) & 63) as usize;
                    let rb = (hi & 63) as usize;
                    if r[ra] < r[rb] {
                        next_pc = (lo / 8) as usize;
                    }
                }
                0x04..=0x06 => {
                    let ch = ((hi >> 20) & 0xf) as usize;
                    let sig = (lo >> 16) as u16;
                    let wait = (lo & 0xffff) as u16;
                    if op == 0x04 {
                        pending[ch].clear();
                    }
                    pending[ch].push((sig, wait));
                }
                0x08 => {
                    let r_um = ((hi >> 8) & 63) as usize;
                    let um = r[r_um];
                    if um != 0 {
                        *sram08.entry(um).or_default() += 1;
                    }
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x0c => {
                    let u = (hi >> 21) & 7;
                    // A transfer with bit 16 set moves no data: a sync or a doorbell.
                    let is_sync = lo & 0x0001_0000 != 0;
                    if !is_sync {
                        let ra = ((hi >> 15) & 63) as usize;
                        let rc = ((hi >> 3) & 63) as usize;
                        let rd = (((hi & 7) << 3) | ((lo >> 29) & 7)) as usize;
                        let re = ((lo >> 23) & 63) as usize;
                        let len = r[rc];
                        let nlin = r[rd];
                        let bytes = u64::from(len) * u64::from(nlin);
                        if u == 1 {
                            u1_max_line = u1_max_line.max(len);
                            if r[re] == SRAM_PARAM_BASE {
                                assert!(r[ra] >= p_off, "param DMA src below p_off: 0x{:x}", r[ra]);
                                assert!(
                                    bytes <= 65536,
                                    "param SRAM chunk overflow: {bytes}B > 64 KiB"
                                );
                                if param_bytes > 0 {
                                    param_reload_count += 1;
                                    expect_param_reload_ch3_wait = true;
                                }
                                param_bytes += bytes;
                            } else {
                                assert!(
                                    r[re] == SRAM_WEIGHT_B0 || r[re] == SRAM_WEIGHT_B1,
                                    "unexpected u=1 weight dst 0x{:x}",
                                    r[re]
                                );
                                assert_ne!(
                                    prev_w_bank,
                                    Some(r[re]),
                                    "consecutive weight DMAs targeted same SRAM bank 0x{:x} at pc=0x{:x}",
                                    r[re],
                                    pc
                                );
                                prev_w_bank = Some(r[re]);
                                assert!(
                                    r[ra] >= w_off,
                                    "weight DMA src below w_off: 0x{:x}",
                                    r[ra]
                                );
                                assert!(
                                    bytes <= 131_072,
                                    "weight SRAM bank overflow: {bytes}B > 128 KiB"
                                );
                                weight_bytes += bytes;
                            }
                        } else if u == 0 {
                            assert!(r[ra] >= in_off, "act load below in_off");
                        } else if u == 5 {
                            assert!(r[re] >= out_off, "act store below out_off");
                            out_stores.push((r[re] - out_off, bytes as u32));
                        }
                    }
                    let ubit = match u {
                        0 => Some(5usize),
                        1 => Some(6),
                        3 => Some(8),
                        4 => Some(9),
                        5 => Some(10),
                        _ => None,
                    };
                    if let Some(ub) = ubit {
                        for &(sig, wait) in &pending[0] {
                            fifos[ub].push_back((pc, sig, wait, true));
                        }
                        pending[0].clear();
                    }
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x10..=0x13 => {
                    let word = (u64::from(hi) << 32) | u64::from(lo);
                    let mut mregs = [0usize; 10];
                    for (i, slot) in mregs.iter_mut().enumerate() {
                        *slot = ((word >> (53 - i * 5)) & 0x1f) as usize;
                    }
                    // Skip the no-op MACs of the start-up (flags == 0x20)
                    if (lo & 0xff) == 0x00 {
                        if expect_param_reload_ch3_wait {
                            let ch3_first_wait = pending[0x3].first().map(|&(_, w)| w).unwrap_or(0);
                            assert_ne!(
                                ch3_first_wait & DEP_SYNC_ACT_MAC,
                                0,
                                "first MAC_OUT after mid-stream Param SRAM reload must wait on u=3 (DEP_SYNC_ACT_MAC)"
                            );
                            expect_param_reload_ch3_wait = false;
                        }
                        assert_eq!(r[mregs[5]], k_pad, "MAC reg5 != k_pad");
                        let w_r6 = r[mregs[6]];
                        match bits {
                            2 => assert_ne!(w_r6 & MAC_WEIGHT_W2_FLAG, 0, "W2 flag missing"),
                            4 => assert_ne!(w_r6 & MAC_WEIGHT_W4_FLAG, 0, "W4 flag missing"),
                            _ => assert_eq!(
                                w_r6 & (MAC_WEIGHT_W4_FLAG | MAC_WEIGHT_W2_FLAG),
                                0,
                                "W2/W4 flag set in INT8 reg6"
                            ),
                        }
                        let k_acc = r[mregs[3]];
                        let oc_t = r[mregs[4]];
                        if r[50] == 1 {
                            assert_eq!(
                                k_acc,
                                (k_pad / 64) - 1,
                                "committing MAC must have reg3 == k_tiles - 1"
                            );
                            mac_commits += 1;
                            mac_oc_tiles.push(oc_t);
                        }
                    }
                    for &(ch, ub) in &[(0x5usize, 1usize), (0x9, 0), (0x3, 2)] {
                        for &(sig, wait) in &pending[ch] {
                            fifos[ub].push_back((pc, sig, wait, false));
                        }
                        pending[ch].clear();
                    }
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x14 => {
                    for &(sig, wait) in &pending[0] {
                        fifos[3].push_back((pc, sig, wait, true));
                    }
                    pending[0].clear();
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x18 => {
                    for &(sig, wait) in &pending[0] {
                        fifos[4].push_back((pc, sig, wait, true));
                    }
                    pending[0].clear();
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x6c => {
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x7c => {
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                    halted = true;
                    break;
                }
                _ => {}
            }
            pc = next_pc;
        }

        assert!(
            !expect_param_reload_ch3_wait,
            "mid-stream param reload ({param_reload_count}) was not consumed by MAC_OUT"
        );
        drain_ready(&mut fifos, &mut tokens, &mut sram08);
        let mut deadlocks = Vec::new();
        for &ub in &units {
            for &(wi, sig, wait, _) in &fifos[ub] {
                deadlocks.push(format!(
                    "[0x{wi:04x}] ubit={ub} stalled wait=0x{wait:04x} sig=0x{sig:04x}"
                ));
            }
        }
        SimStats {
            steps,
            halted,
            deadlocks,
            u1_max_line,
            param_bytes,
            weight_bytes,
            out_stores,
            mac_oc_tiles,
            mac_commits,
        }
    }

    #[test]
    fn gemm_streams_pass_async_hardware_scoreboard_all_ax31_and_edge_shapes() {
        let cases: &[(&str, usize, usize, u8)] = &[
            // Edge shapes (W2, W4, W8)
            ("edge_64x64_w2", 64, 64, 2),
            ("edge_64x64_w4", 64, 64, 4),
            ("edge_64x64_i8", 64, 64, 8),
            ("edge_64x128_w2", 64, 128, 2),
            ("edge_64x128_w4", 64, 128, 4),
            ("edge_128x64_w4", 128, 64, 4),
            ("edge_192x192_w2", 192, 192, 2),
            ("edge_192x192_w4", 192, 192, 4),
            ("edge_128x2112_k33_w2", 128, 2112, 2),
            ("edge_128x2112_k33_w4", 128, 2112, 4),
            ("edge_8320x64_2pchunks_w4", 8320, 64, 4),
            ("edge_8320x2112_2pchunks_k33_w4", 8320, 2112, 4),
            // Exact skt/A.X-3.1-Light LlamaForCausalLM shapes (W2, W4, W8)
            ("ax31_qkv_4096x4096_w2", 4096, 4096, 2),
            ("ax31_qkv_4096x4096_w4", 4096, 4096, 4),
            ("ax31_qkv_4096x4096_i8", 4096, 4096, 8),
            ("ax31_gate_10880x4096_w2", 10880, 4096, 2),
            ("ax31_gate_10880x4096_w4", 10880, 4096, 4),
            ("ax31_down_4096x10880_w4", 4096, 10880, 4),
            ("ax31_lm_head_102400x4096_w4", 102400, 4096, 4),
            ("ax31_lm_head_102400x4096_i8", 102400, 4096, 8),
        ];

        let knobs = Npu40GemmIsaKnobs::default();
        for &(label, n, k, bits) in cases {
            let k_pad = align_up(k, 64);
            let n_pad = align_up(n, 64);
            let oc_tiles = n_pad / 64;
            let k_tiles = k_pad / 64;
            let (tile_bytes_u32, _, _) = gemm_weight_mode(bits, knobs);
            let tile_bytes = u64::from(tile_bytes_u32);
            let in_addr = NPU40_DRAM_BASE_ADDR;
            let out_addr = NPU40_DRAM_BASE_ADDR + 0x0010_0000;
            let w_addr = NPU40_DRAM_BASE_ADDR + 0x0100_0000;
            let p_addr = NPU40_DRAM_BASE_ADDR + 0x2000_0000;

            let (insts, _patches) = if k_pad == 64 && n_pad == 64 {
                emit_single_tile_stream(in_addr, out_addr, w_addr, p_addr, 1, bits, knobs)
            } else {
                emit_general_gemm_m1_stream(
                    in_addr, out_addr, w_addr, p_addr, k_pad, n_pad, bits, knobs,
                )
            };

            let imem_bytes = insts.len() * 8;
            assert!(
                imem_bytes < 0x1_ffc0,
                "{label}: IMEM {imem_bytes}B exceeds 128 KiB SRAM!"
            );

            for (mode, start_wi, is_re) in [("cold", 8usize, false), ("reentry", 0usize, true)] {
                let st = sim_async_scoreboard(
                    &insts,
                    start_wi,
                    is_re,
                    (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
                    (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
                    (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
                    (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
                    k_pad as u32,
                    bits,
                );
                assert!(
                    st.halted && st.deadlocks.is_empty(),
                    "{label} ({mode}): halted={} steps={} deadlocks={:?}",
                    st.halted,
                    st.steps,
                    st.deadlocks
                );
                assert!(
                    st.u1_max_line <= 4096,
                    "{label} ({mode}): u=1 line len {}B > 4096B line limit",
                    st.u1_max_line
                );
                let p_chunk_max = knobs.max_param_oc_tiles_per_chunk.max(2);
                let expected_param_bytes = if (k_pad == 64 && n_pad == 64) || oc_tiles == 1 {
                    4096
                } else {
                    let full_chunks = oc_tiles / p_chunk_max;
                    let rem = oc_tiles % p_chunk_max;
                    let rem_bytes = if rem == 1 {
                        4096u64
                    } else {
                        (rem as u64) * 512
                    };
                    (full_chunks as u64) * (p_chunk_max as u64) * 512 + rem_bytes
                };
                assert_eq!(
                    st.param_bytes, expected_param_bytes,
                    "{label} ({mode}): param DMA bytes mismatch"
                );
                assert_eq!(
                    st.weight_bytes,
                    (oc_tiles as u64) * (k_tiles as u64) * tile_bytes,
                    "{label} ({mode}): weight DMA bytes mismatch"
                );
                assert_eq!(
                    st.mac_commits, oc_tiles,
                    "{label} ({mode}): committing MAC count != oc_tiles"
                );
                let expected_octs: Vec<u32> = (0..oc_tiles as u32).collect();
                assert_eq!(
                    st.mac_oc_tiles, expected_octs,
                    "{label} ({mode}): MAC oc_tile sequence mismatch"
                );
                let expected_stores: Vec<(u32, u32)> =
                    (0..oc_tiles as u32).map(|i| (i * 64, 64)).collect();
                assert_eq!(
                    st.out_stores, expected_stores,
                    "{label} ({mode}): DDR output store coverage mismatch"
                );
            }
        }
    }

    #[test]
    fn compile_npu40_gemm_single_tile_and_multitile_pass_n40v7_validation() {
        use n40c_sim::validate_container;
        for &(name, k, n, bits) in &[
            ("single_tile_64x64_i8", 64usize, 64usize, 8u8),
            ("single_tile_64x64_w4", 64usize, 64usize, 4u8),
            ("single_oc_256x64_w4", 256usize, 64usize, 4u8),
            ("multitile_256x256_w4", 256usize, 256usize, 4u8),
        ] {
            let weights_q = vec![1i8; n * k];
            let w_scales = vec![0.05f32; n];
            let bias = vec![0.0f32; n];
            let spec = Npu40GemmSpec {
                name,
                m: 1,
                k,
                n,
                bits,
                w_q: &weights_q,
                w_scales: &w_scales,
                bias: Some(&bias),
                in_scale: 0.05,
                out_scale: 0.05,
                out_scales: None,
                core_mode: CoreMode::Single,
                n40_version: 7,
                knobs: Npu40GemmIsaKnobs::default(),
            };
            let n40 = compile_npu40_gemm(&spec).expect("compile_npu40_gemm");
            let rep = validate_container(&n40);
            assert!(
                rep.is_ok() && rep.warnings().next().is_none(),
                "{name} failed validation: {:?}",
                rep.findings
            );
            if let TailSection::V7Rlc(groups) = &n40.bundles[0].tail {
                assert_eq!(
                    groups[1].target_blobs[0].blob_slot, 0x14,
                    "{name} Single boot blob_slot must remain 0x14"
                );
            }
            let mma = n40.mma[0].decode_json().expect("decode @MMA");
            assert!(mma["info"]["recurrentStates"].is_object());
            assert!(mma["info"]["srcShapeMap"].is_object());
            let isa_blob = n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Instructions)
                .expect("ISA blob");
            let insts = n40c_isa::decode_stream(&isa_blob.data).expect("decode_stream");
            let ei_idx = insts
                .iter()
                .position(|w| n40c_isa::is_first_load_gate(*w, false))
                .expect("start-up gate");
            let ei_end = ei_idx + 1;
            assert_eq!(
                insts.get(ei_end + 1),
                Some(&Instruction::ctrl_77(45, 0)),
                "{name} missing adjacent CTRL_77 r45=0 at word {}",
                ei_end + 1
            );
            assert_eq!(
                insts.get(ei_end + 2),
                Some(&Instruction::ctrl_77(44, 1)),
                "{name} missing adjacent CTRL_77 r44=1 at word {}",
                ei_end + 2
            );
            assert_eq!(
                insts.get(ei_end + 3),
                Some(&Instruction::movi(5, 0)),
                "{name} missing adjacent movi(r5, 0) at word {}",
                ei_end + 3
            );
        }
    }

    #[test]
    fn a_cluster_launch_keeps_its_order() {
        for cluster in [None, Some(0), Some(1)] {
            let words = launch_cluster(cluster);
            let at = |want: Instruction| words.iter().position(|w| *w == want).unwrap();
            let sync = Instruction::dma_xfer(0, 0x0001_0001);
            let starts: Vec<usize> = (0..words.len())
                .filter(|&i| words[i].major_opcode() == 0x0c && words[i].hi >> 21 & 7 == 3)
                .filter(|&i| words[i].lo & 0x0001_0000 == 0)
                .collect();
            assert_eq!(starts.len(), 12, "three writes for each of four cores");
            // The bank 1 sync, then the first start write, which waits for it.
            assert!(at(sync) < starts[0]);
            assert_eq!(
                words[starts[0] - 1],
                Instruction::dep_first(0, 0, 0x0008, 0x0001)
            );
            // The cores are released only after all four checked in, and the bell comes last.
            let checked_in = at(Instruction::global_barrier(0, 0x0010, 0x03c8));
            let release = at(Instruction::global_barrier(0, 0x03d0, 0x0011));
            let bell = at(Instruction::dma_xfer(0, 0x0101_0801));
            assert!(starts[11] < checked_in && checked_in < release && release < bell);
            assert_eq!(
                words[bell - 1],
                Instruction::dep_first(0, 0, 0x0001, 0x0011)
            );
            assert_eq!(words[bell + 1], Instruction::fence());
            // The two clusters of a Global8 program must not both wait first.
            let first = |c| {
                launch_cluster(Some(c))
                    .into_iter()
                    .find(|w| w.major_opcode() == 0x70 && (w.lo | w.lo >> 16) & 0x0400 != 0)
            };
            assert_ne!(first(0), first(1));
        }
    }

    #[test]
    fn global4_and_global8_gemm_pass_validation_and_scoreboard_cold_and_warm() {
        use crate::probes_p2::{verify_global_cluster_contract, verify_probe_scoreboard};
        use n40c_isa::decode_stream;
        use n40c_sim::validate_container;

        let cases: &[(&str, usize, usize, u8, CoreMode, usize, usize)] = &[
            ("g4_128x256_w4", 128, 256, 4, CoreMode::Global4, 5, 5),
            ("g4_256x256_w2", 256, 256, 2, CoreMode::Global4, 5, 5),
            ("g4_256x512_w8", 256, 512, 8, CoreMode::Global4, 5, 5),
            ("g4_256x10880_w4", 256, 10880, 4, CoreMode::Global4, 5, 5),
            ("g8_64x512_w2", 64, 512, 2, CoreMode::Global8, 10, 10),
            ("g8_256x512_w4", 256, 512, 4, CoreMode::Global8, 10, 10),
            ("g8_4096x512_w4", 4096, 512, 4, CoreMode::Global8, 10, 10),
            ("g8_256x10880_w4", 256, 10880, 4, CoreMode::Global8, 10, 10),
        ];

        for &(label, k, n, bits, mode, exp_cores, exp_isa_blobs) in cases {
            let w_q = vec![1i8; n * k];
            let w_scales = vec![0.05f32; n];
            let spec = Npu40GemmSpec {
                name: label,
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0 / 127.0,
                out_scale: 0.1,
                out_scales: None,
                n40_version: 7,
                core_mode: mode,
                knobs: Npu40GemmIsaKnobs::default(),
            };
            let n40 = compile_npu40_gemm(&spec).expect("compile global gemm");
            let bytes = n40.to_bytes();
            let reparsed = N40File::parse(&bytes).expect("reparse global gemm");
            assert_eq!(reparsed.to_bytes(), bytes, "{label} roundtrip");
            assert_eq!(reparsed.bundles[0].cores.len(), exp_cores, "{label} cores");

            let vrep = validate_container(&reparsed);
            assert!(
                vrep.is_ok(),
                "{label} validate_container errors: {:?}",
                vrep.findings
            );
            verify_global_cluster_contract(&reparsed)
                .unwrap_or_else(|e| panic!("{label} verify_global_cluster_contract failed: {e}"));

            let isa_blobs: Vec<&BinBlob> = reparsed.bundles[0]
                .blobs
                .iter()
                .filter(|b| b.kind == BlobKind::Instructions)
                .collect();
            assert_eq!(isa_blobs.len(), exp_isa_blobs, "{label} isa blob count");
            for (bi, blob) in isa_blobs.iter().enumerate() {
                let insts = decode_stream(&blob.data).expect("decode_stream");
                let is_global = insts
                    .iter()
                    .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
                verify_probe_scoreboard(&insts, 8, false, is_global)
                    .unwrap_or_else(|e| panic!("{label} blob#{bi} cold scoreboard: {e}"));
                verify_probe_scoreboard(&insts, 0, true, is_global)
                    .unwrap_or_else(|e| panic!("{label} blob#{bi} warm scoreboard: {e}"));
            }
        }
    }

    #[test]
    fn global4_and_global8_stripe_weights_across_four_banks_preserving_packed_order() {
        use n40c_isa::decode_stream;
        use n40c_sim::validate_container;

        for (label, k, n, bits, mode, in_b, out_b) in [
            (
                "g4_128x256_w4_a8",
                128,
                256,
                4u8,
                CoreMode::Global4,
                8u8,
                8u8,
            ),
            ("g4_128x256_w8_a16", 128, 256, 8, CoreMode::Global4, 16, 16),
            ("g8_128x512_w8_a8", 128, 512, 8, CoreMode::Global8, 8, 8),
            ("g8_256x768_w8_a16", 256, 768, 8, CoreMode::Global8, 16, 16),
            ("g8_256x512_w4_a16", 256, 512, 4, CoreMode::Global8, 16, 16),
            ("g8_128x512_w2_a8", 128, 512, 2, CoreMode::Global8, 8, 8),
        ] {
            let max_w = match bits {
                2 => 1i32,
                4 => 7,
                _ => 40,
            };
            let span = 2 * max_w + 1;
            let w_q: Vec<i8> = (0..n * k)
                .map(|i| (((i as i32 * 31 + 7) % span) - max_w) as i8)
                .collect();
            let w_scales = vec![0.02f32; n];
            let knobs = Npu40GemmIsaKnobs::default().with_act_bits(in_b, out_b);
            let single_n40 = compile_npu40_gemm(&Npu40GemmSpec {
                name: label,
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0 / 127.0,
                out_scale: 0.1,
                out_scales: None,
                n40_version: 7,
                core_mode: CoreMode::Single,
                knobs,
            })
            .expect("compile single reference");
            let global_n40 = compile_npu40_gemm(&Npu40GemmSpec {
                name: label,
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0 / 127.0,
                out_scale: 0.1,
                out_scales: None,
                n40_version: 7,
                core_mode: mode,
                knobs,
            })
            .expect("compile global 4-bank");

            let rep = validate_container(&global_n40);
            assert!(
                rep.is_ok() && rep.warnings().next().is_none(),
                "{label} validation failed: {:?}",
                rep.findings
            );

            let w_blobs: Vec<&BinBlob> = global_n40.bundles[0]
                .blobs
                .iter()
                .filter(|b| b.kind == BlobKind::Weights)
                .collect();
            assert_eq!(w_blobs.len(), 4, "{label} must emit 4 bank weight blobs");
            let mut merged = Vec::new();
            for (b, blob) in w_blobs.iter().enumerate() {
                let addr = blob.locs[0].npu_addr;
                let bank = ((addr - NPU40_DRAM_BASE_ADDR) >> 32) as usize;
                assert_eq!(bank, b, "{label} weight blob {b} placed in bank {bank}");
                assert!(
                    addr.is_multiple_of(4096),
                    "{label} bank {b} not 4 KiB aligned"
                );
                merged.extend_from_slice(&blob.data);
            }
            let single_w = single_n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Weights)
                .expect("single weight blob");
            assert_eq!(
                merged, single_w.data,
                "{label} concatenated 4-bank weights must match Single w_packed byte-for-byte"
            );
            assert_eq!(
                global_n40.bundles[0].blobs[4].kind,
                BlobKind::Params,
                "{label} params blob should immediately follow 4 weight blobs"
            );

            // Verify local instruction streams issue u=1 DMA_LOADs targeting all 4 banks (8..=11).
            let mut seen_banks = [false; 4];
            for blob in &global_n40.bundles[0].blobs {
                if blob.kind != BlobKind::Instructions {
                    continue;
                }
                let insts = decode_stream(&blob.data).expect("decode");
                for inst in insts {
                    if inst.major_opcode() == 0x0c
                        && ((inst.hi >> 21) & 0x7) == 1
                        && (inst.lo & 0x0001_0000) == 0
                    {
                        let bs = ((inst.lo >> 8) & 0xf) as usize;
                        if (8..12).contains(&bs) {
                            seen_banks[bs - 8] = true;
                        }
                    }
                }
            }
            assert_eq!(
                seen_banks, [true; 4],
                "{label} local streams must DMA weights from all 4 DDR banks (8..=11)"
            );
        }
    }

    /// First O16 post-MAC tile of a 64x64 W8 GEMM whose calibrated (headroom 1) tile base is
    /// `b1` (`byte[496]`, `+8` O16 delta included), lane 1 at nibble `nib`, compiled with its
    /// output scales widened by `2^log2` through `compile`.
    fn o16_tile_with(
        b1: u8,
        nib: u8,
        log2: u8,
        compile: impl Fn(&Npu40GemmSpec<'_>) -> crate::Result<N40File>,
    ) -> crate::Result<Vec<u8>> {
        let (k, n) = (64usize, 64usize);
        let w_q = vec![1i8; n * k];
        let w_scales = vec![1.0f32; n];
        // eff = 0.75 * 2^-sh puts the multiplier at 49152 and the base at sh + 23 + 8.
        let sh = i32::from(b1) - 31;
        let out_scales: Vec<f32> = (0..n)
            .map(|c| {
                let lane_sh = sh + if c == 1 { i32::from(nib) } else { 0 };
                (1.0 / (0.75 * 2f64.powi(-lane_sh)) * f64::from(1u32 << log2)) as f32
            })
            .collect();
        let spec = Npu40GemmSpec {
            name: "o16_tile_case",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 1.0,
            out_scale: out_scales[0],
            out_scales: Some(&out_scales),
            n40_version: 8,
            core_mode: CoreMode::Single,
            knobs: Npu40GemmIsaKnobs::default()
                .with_act_bits(16, 16)
                .with_o16_headroom_log2(log2),
        };
        let n40 = compile(&spec)?;
        let params = n40.bundles[0]
            .blobs
            .iter()
            .find(|b| b.kind == BlobKind::Params)
            .expect("params blob");
        Ok(params.data[..512].to_vec())
    }

    fn mult(tile: &[u8], lane: usize, lo: usize, hi: usize) -> u32 {
        u32::from(tile[lo + lane]) | (u32::from(tile[hi + lane]) << 8)
    }

    /// Review regression: the parameters are encoded at the calibrated scales before the
    /// headroom, so a lane whose multiplier the nibble clamp already shrank keeps it. Weight
    /// scales `[2^24, 3/512, ...]` put lane 1 at base 8, nibble 15, multiplier 2; at H=4 the base
    /// becomes 10 (shift 10 fits) and an accumulator of 512 still gives 1, not 0.
    #[test]
    fn o16_headroom_keeps_clamped_multipliers() {
        let (k, n) = (64usize, 64usize);
        let w_q = vec![1i8; n * k];
        let mut w_scales = vec![3.0f32 / 512.0; n];
        w_scales[0] = 16_777_216.0;
        let widened = vec![4.0f32; n];
        let spec = Npu40GemmSpec {
            name: "o16_clamped_lane",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 1.0,
            out_scale: 4.0,
            out_scales: Some(&widened),
            n40_version: 8,
            core_mode: CoreMode::Single,
            knobs: Npu40GemmIsaKnobs::default()
                .with_act_bits(16, 16)
                .with_o16_headroom_log2(2),
        };
        let decode = |s: &Npu40GemmSpec<'_>| compile_npu40_gemm(s);
        let variants = |s: &Npu40GemmSpec<'_>| {
            compile_npu40_gemm_variants(s, &[32], BatchedGemmKnobs::default())
        };
        let batched = |s: &Npu40GemmSpec<'_>| {
            let spec = Npu40GemmSpec { m: 32, ..*s };
            compile_npu40_gemm_batched(&spec, &BatchedGemmKnobs::default())
        };
        for (label, f) in [
            (
                "decode",
                &decode as &dyn Fn(&Npu40GemmSpec<'_>) -> crate::Result<N40File>,
            ),
            ("variants", &variants),
            ("batched", &batched),
        ] {
            let n40 = f(&spec).expect("compile");
            let tile = &n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Params)
                .expect("params")
                .data[..512];
            assert_eq!(tile[511], 10, "{label}: base 8 + 2");
            assert_eq!(tile[448] & 0x0f, 15, "{label}: lane 1 nibble");
            assert_eq!(mult(tile, 1, 192, 256), 2, "{label}: lane 1 multiplier");
            let shift = i32::from(tile[511]) + 15 - 15;
            assert_eq!((512 * 2 + (1 << (shift - 1))) >> shift, 1, "{label}");
            // The output metadata keeps the widened scale.
            assert_eq!(n40.bundles[0].outputs[0].scales[1], 4.0, "{label}");
        }
        let raw = BatchedGemmKnobs {
            raw_params_override: Some(vec![0u8; 512]),
            ..BatchedGemmKnobs::default()
        };
        let e = compile_npu40_gemm_batched(&Npu40GemmSpec { m: 32, ..spec }, &raw)
            .unwrap_err()
            .to_string();
        assert!(e.contains("headroom must be 1"), "{e}");
        let bad = Npu40GemmSpec {
            knobs: spec.knobs.with_o16_headroom_log2(3),
            ..spec
        };
        assert!(
            compile_npu40_gemm(&bad)
                .unwrap_err()
                .to_string()
                .contains("unsupported")
        );
    }

    #[test]
    fn o16_headroom_raises_the_base_or_folds_into_multipliers() {
        let decode = |s: &Npu40GemmSpec<'_>| compile_npu40_gemm(s);
        let variants = |s: &Npu40GemmSpec<'_>| {
            compile_npu40_gemm_variants(s, &[32], BatchedGemmKnobs::default())
        };
        let batched = |s: &Npu40GemmSpec<'_>| {
            let spec = Npu40GemmSpec { m: 32, ..*s };
            compile_npu40_gemm_batched(&spec, &BatchedGemmKnobs::default())
        };
        for (label, f) in [
            (
                "decode",
                &decode as &dyn Fn(&Npu40GemmSpec<'_>) -> crate::Result<N40File>,
            ),
            ("variants", &variants),
            ("batched", &batched),
        ] {
            // (b) Room for the headroom: only byte 511 changes, by +2.
            let t1 = o16_tile_with(40, 3, 0, f).expect("H=1");
            let t4 = o16_tile_with(40, 3, 2, f).expect("H=4");
            assert_eq!(t1[511], 40, "{label}");
            assert_eq!(t4[511], 42, "{label}");
            assert_eq!(t1[..511], t4[..511], "{label}: only the base may change");

            // (a) A base of 62 + 2 exceeds 63: the base takes 1 (to 63), the multipliers / 2.
            let t1 = o16_tile_with(62, 0, 0, f).expect("H=1 at 62");
            let t4 = o16_tile_with(62, 0, 2, f).expect("H=4 splits");
            assert_eq!(t4[511], 63, "{label}");
            for lane in 0..64 {
                for (lo, hi) in [(192, 256), (320, 384)] {
                    let m1 = mult(&t1, lane, lo, hi);
                    assert_eq!(
                        mult(&t4, lane, lo, hi),
                        (m1 + 1) >> 1,
                        "{label} lane {lane}"
                    );
                }
            }

            // (c) Lane shift 47 + 15 - 15 + 2 > 48 at H=4: the base takes 1 (shift 48), the
            // multipliers / 2.
            let t4 = o16_tile_with(47, 15, 2, f).expect("H=4 splits the nibble-15 tile");
            assert_eq!(t4[511], 48, "{label}");
            assert_eq!(mult(&t4, 0, 192, 256), 49152 >> 1, "{label}");

            // Accepted maxima: base 61 + 2 = 63 with lane shift 48.
            let t4 = o16_tile_with(61, 0, 2, f).expect("H=4 at the base maximum");
            assert_eq!(t4[511], 63, "{label}");
            assert_eq!(mult(&t4, 0, 192, 256), 49152, "{label}");

            // H=2: base + 1 where it fits; at base 63 the multipliers halve instead.
            assert_eq!(o16_tile_with(40, 3, 1, f).expect("H=2")[511], 41, "{label}");
            let t1 = o16_tile_with(63, 0, 0, f).expect("H=1 at 63");
            let t2 = o16_tile_with(63, 0, 1, f).expect("H=2 folds");
            assert_eq!(t2[511], 63, "{label}");
            assert_eq!(
                mult(&t2, 0, 192, 256),
                (mult(&t1, 0, 192, 256) + 1) >> 1,
                "{label}"
            );

            // A multiplier that would round to zero refuses the tile: lane 1 sits 31 shifts
            // below lane 0, so its multiplier is 1 after the nibble clamp, and at base 48 its
            // shift already sits at 48, so all of H=4 goes into the multipliers.
            let e = o16_tile_with(48, 31, 2, f).unwrap_err().to_string();
            assert!(e.contains("rounds to zero"), "{label}: {e}");
            // A clamped multiplier that would lose more than 1/64 refuses the tile: lane 1's
            // multiplier is 3 after the clamp, and 3 / 2 rounds to 2 (+33 %).
            let e = o16_tile_with(47, 29, 2, f).unwrap_err().to_string();
            assert!(
                e.contains("lower headroom") && e.contains("off"),
                "{label}: {e}"
            );

            // (d) Already outside the limits at H=1: an error, not a silent wrap.
            let e = o16_tile_with(50, 15, 0, f).unwrap_err().to_string();
            assert!(e.contains("exceeds 48"), "{label}: {e}");
            let e = o16_tile_with(64, 0, 0, f).unwrap_err().to_string();
            assert!(e.contains("exceeds 63"), "{label}: {e}");

            // (e) No emitted O16 tile sets bit 6 or 7.
            for (b1, nib, h) in [
                (30u8, 0u8, 0u8),
                (40, 3, 2),
                (62, 0, 2),
                (47, 15, 2),
                (61, 2, 2),
            ] {
                let t = o16_tile_with(b1, nib, h, f).expect("in limits");
                assert_eq!(t[511] & 0xC0, 0, "{label} {b1} {nib} {h}");
                check_o16_param_tile(&t).expect("tile within limits");
            }
        }
    }

    /// O8 tiles without the PWL LUT need a 6-bit base and lane shifts of at most 48 in every
    /// lowerer, and final parameters given through `raw_params_override` are checked like encoded
    /// ones, O16 at H=1 included.
    #[test]
    fn post_mac_limits_hold_for_o8_bases_and_raw_overrides() {
        let (k, n) = (64usize, 64usize);
        let w_q = vec![1i8; n * k];
        let w_scales = vec![1.0f32; n];
        // eff = 0.75 * 2^-sh puts an O8 tile's base at sh + 23.
        let o8_spec = |out_scale: f32| Npu40GemmSpec {
            name: "o8_base_case",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 1.0,
            out_scale,
            out_scales: None,
            n40_version: 8,
            core_mode: CoreMode::Single,
            knobs: Npu40GemmIsaKnobs::default(),
        };
        let at = |sh: i32| (1.0 / (0.75 * 2f64.powi(-sh))) as f32;
        let decode = |s: &Npu40GemmSpec<'_>| compile_npu40_gemm(s);
        let variants = |s: &Npu40GemmSpec<'_>| {
            compile_npu40_gemm_variants(s, &[32], BatchedGemmKnobs::default())
        };
        let batched = |s: &Npu40GemmSpec<'_>| {
            let spec = Npu40GemmSpec { m: 32, ..*s };
            compile_npu40_gemm_batched(&spec, &BatchedGemmKnobs::default())
        };
        for (label, f) in [
            (
                "decode",
                &decode as &dyn Fn(&Npu40GemmSpec<'_>) -> crate::Result<N40File>,
            ),
            ("variants", &variants),
            ("batched", &batched),
        ] {
            // Base 55 with nibble 0 is lane shift 48; base 56 is 49.
            let ok = f(&o8_spec(at(32))).expect("base 55");
            let tile = &ok.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Params)
                .expect("params")
                .data[..512];
            assert_eq!(tile[511], 55, "{label}");
            let e = f(&o8_spec(at(33))).unwrap_err().to_string();
            assert!(
                e.contains("O8 tile 0") && e.contains("exceeds 48"),
                "{label}: {e}"
            );
            let e = f(&o8_spec(at(41))).unwrap_err().to_string();
            assert!(
                e.contains("O8 tile 0") && e.contains("6-bit base"),
                "{label}: {e}"
            );
        }

        // raw_params_override: O8 base 64 and an O16 tile outside the limits at H=1 are refused;
        // zero tiles pass.
        let o16 = || Npu40GemmSpec {
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            ..o8_spec(at(40))
        };
        for (spec, base, want) in [
            (o8_spec(at(40)), 64u8, Some("O8 tile 0")),
            (o8_spec(at(40)), 0, None),
            (o16(), 0x48, Some("O16 tile 0")),
            (o16(), 0, None),
        ] {
            let mut raw = vec![0u8; 512];
            raw[511] = base;
            let knobs = BatchedGemmKnobs {
                raw_params_override: Some(raw),
                ..BatchedGemmKnobs::default()
            };
            let res = compile_npu40_gemm_batched(&Npu40GemmSpec { m: 32, ..spec }, &knobs);
            match want {
                Some(w) => {
                    let e = res.unwrap_err().to_string();
                    assert!(e.contains(w), "base 0x{base:02x}: {e}");
                }
                None => {
                    res.expect("a zero override tile is inside the limits");
                }
            }
        }
    }

    #[test]
    fn gemm_arena_rejects_bank_stride_overflow() {
        let mut arena = GemmArena::new();
        let a0 = arena
            .alloc_in_bank(0, 4 * 1024 * 1024 * 1024, 4096, 5, "huge")
            .expect("exact 4 GiB fits bank 0");
        assert_eq!(a0, NPU40_DRAM_BASE_ADDR);
        let err = arena
            .alloc_in_bank(0, 4096, 4096, 6, "overflow")
            .expect_err("next 4 KiB on bank 0 must not alias bank 1 at 0x9_0000_0000");
        assert!(
            err.to_string().contains("exceeds 4 GiB bank stride"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn compile_npu40_gemm_rejects_param_chunk_over_64kib() {
        let k = 64usize;
        let n = 64usize;
        let w_q = vec![1i8; n * k];
        let w_scales = vec![0.01f32; n];
        for bad in [0usize, MAX_PARAM_OC_TILES_PER_CHUNK + 1] {
            let knobs = Npu40GemmIsaKnobs {
                max_param_oc_tiles_per_chunk: bad,
                ..Npu40GemmIsaKnobs::default()
            };
            let spec = Npu40GemmSpec {
                name: "bad_param_chunk",
                m: 1,
                k,
                n,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0 / 127.0,
                out_scale: 1.0 / 127.0,
                out_scales: None,
                n40_version: 7,
                core_mode: CoreMode::Single,
                knobs,
            };
            assert!(
                compile_npu40_gemm(&spec).is_err(),
                "max_param_oc_tiles_per_chunk={bad} must be rejected"
            );
        }
    }

    #[test]
    fn compile_npu40_gemm_v8_ivg_emits_effective_core_mode_id() {
        let k = 64usize;
        for (req_mode, n, expected_mode_id) in [
            (CoreMode::Single, 64usize, 0x80u32),
            (CoreMode::Global4, 256, 0x83),
            (CoreMode::Global8, 512, 0x84),
            (CoreMode::Global8, 256, 0x83), // fallback to Global4
            (CoreMode::Global8, 128, 0x80), // fallback to Single
        ] {
            let w_q = vec![1i8; n * k];
            let w_scales = vec![0.01f32; n];
            let spec = Npu40GemmSpec {
                name: "v8_mode_id",
                m: 1,
                k,
                n,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0 / 127.0,
                out_scale: 1.0 / 127.0,
                out_scales: None,
                n40_version: 8,
                core_mode: req_mode,
                knobs: Npu40GemmIsaKnobs::default(),
            };
            let n40 = compile_npu40_gemm(&spec).expect("compile v8");
            match &n40.bundles[0].tail {
                TailSection::V8InbIvg { ivg, .. } => {
                    assert_eq!(ivg.len(), 1);
                    assert_eq!(
                        ivg[0].mode_id, expected_mode_id,
                        "req={req_mode:?} n={n} expected @IVG mode_id 0x{expected_mode_id:02x}"
                    );
                }
                other => panic!("expected V8InbIvg tail, got {other:?}"),
            }
        }
    }

    #[test]
    fn batched_gemm_rejects_actsram_overflow_and_invalid_rows() {
        let k = 64usize;
        let n = 64usize;
        let w_q = vec![1i8; n * k];
        let w_scales = vec![0.01f32; n];
        let a16_knobs = Npu40GemmIsaKnobs::default().with_act_bits(16, 16);
        let mk_spec = |m: usize| Npu40GemmSpec {
            name: "bad_batched_rows",
            m,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 1.0 / 32639.0,
            out_scale: 1.0 / 32639.0,
            out_scales: None,
            n40_version: 8,
            core_mode: CoreMode::Single,
            knobs: a16_knobs,
        };
        // A16/O16: 1024 * 128 = 131,072 B fits 128 KiB slot; 1025 overflows.
        for bad_m in [0usize, 1025, 65_536, usize::MAX] {
            assert!(
                compile_npu40_gemm_batched(&mk_spec(bad_m), &BatchedGemmKnobs::default()).is_err(),
                "compile_npu40_gemm_batched must reject m={bad_m}"
            );
        }
        let dec_spec = mk_spec(1);
        for bad_rows in [
            &[][..],
            &[1usize][..],
            &[32, 16][..],
            &[32, 32][..],
            &[1025][..],
            &[usize::MAX][..],
        ] {
            assert!(
                compile_npu40_gemm_variants(&dec_spec, bad_rows, BatchedGemmKnobs::default())
                    .is_err(),
                "compile_npu40_gemm_variants must reject prefill_rows={bad_rows:?}"
            );
        }
    }

    #[test]
    fn batched_variants_global8_k6144_emits_per_variant_k_super_lim_and_shares_weights() {
        let k = 6144usize;
        let n = 512usize;
        let w_q = vec![2i8; n * k];
        let w_scales = vec![0.01f32; n];
        let out_scales = vec![0.05f32; n];
        let spec = Npu40GemmSpec {
            name: "g8_k6144_kreload",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 0.01,
            out_scale: 0.05,
            out_scales: Some(&out_scales),
            n40_version: 8,
            core_mode: CoreMode::Global8,
            knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let dual = compile_npu40_gemm_variants(&spec, &[32, 128], BatchedGemmKnobs::default())
            .expect("compile dual-variant K=6144");
        let w_blobs: Vec<_> = dual.bundles[0]
            .blobs
            .iter()
            .filter(|b| b.kind == BlobKind::Weights)
            .collect();
        assert_eq!(w_blobs.len(), 4, "4-bank Global8 weights shared once");
        let total_w_bytes: usize = w_blobs.iter().map(|b| b.data.len()).sum();
        assert_eq!(total_w_bytes, k * n, "zero duplicate weight bytes");

        let mma_val = dual.mma[0].decode_json().expect("decode @MMA");
        let gv = &mma_val["n40c_sim"]["gemm_variants_v1"];
        assert_eq!(gv["max_rows"], 128);
        let vars = gv["variants"].as_array().expect("variants array");
        assert_eq!(vars.len(), 3);
        assert_eq!(vars[0]["rows"], 1);
        assert_eq!(vars[0]["input_layout"], "row_major");
        assert_eq!(vars[0]["output_layout"], "row_major");
        assert_eq!(vars[0]["k_super_lim"], 32);
        assert_eq!(vars[1]["rows"], 32);
        assert_eq!(vars[1]["input_layout"], "planar_tile_major");
        assert_eq!(vars[1]["output_layout"], "planar_per_oc_tile");
        assert_eq!(vars[1]["k_super_lim"], 32);
        assert_eq!(vars[2]["rows"], 128);
        assert_eq!(vars[2]["input_layout"], "planar_tile_major");
        assert_eq!(vars[2]["output_layout"], "planar_per_oc_tile");
        assert_eq!(
            vars[2]["k_super_lim"], 16,
            "M=128 A16 must clamp k_super_lim from 32 down to 16 tiles for 128 KiB ActSRAM slot"
        );
    }

    #[test]
    fn a16_split_weight_dma_streams_pass_fifo_scoreboard_cold_and_warm() {
        use crate::probes_p2::verify_probe_scoreboard;
        use n40c_isa::decode_stream;
        use n40c_sim::validate_container;

        for &(mode, k, n, m) in &[
            (CoreMode::Single, 1088usize, 64usize, 128usize),
            (CoreMode::Single, 2048, 64, 65),
            (CoreMode::Global8, 2048, 512, 96),
            (CoreMode::Global8, 6144, 512, 128),
        ] {
            let w_q = vec![1i8; n * k];
            let w_scales = vec![0.02f32; n];
            let out_scales = vec![0.05f32; n];
            let spec = Npu40GemmSpec {
                name: "split_weight_sb",
                m: 1,
                k,
                n,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 0.01,
                out_scale: 0.05,
                out_scales: Some(&out_scales),
                n40_version: 8,
                core_mode: mode,
                knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            };
            let dual = compile_npu40_gemm_variants(&spec, &[m], BatchedGemmKnobs::default())
                .expect("compile split weight");
            let rep = validate_container(&dual);
            assert!(
                rep.is_ok(),
                "validate failed for {mode:?} K={k} N={n} M={m}: {:?}",
                rep.findings
            );
            if let TailSection::V8InbIvg { inb, .. } = &dual.bundles[0].tail {
                let mut checked_streams = 0usize;
                for entry in inb {
                    if entry.variant_id == 1 && entry.blob.kind == BlobKind::Instructions {
                        let insts = decode_stream(&entry.blob.data).expect("decode_stream");
                        let is_global = insts
                            .iter()
                            .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
                        verify_probe_scoreboard(&insts, 8, false, is_global).unwrap_or_else(|e| {
                            panic!("cold scoreboard failed {mode:?} K={k} N={n} M={m}: {e}")
                        });
                        verify_probe_scoreboard(&insts, 0, true, is_global).unwrap_or_else(|e| {
                            panic!("warm scoreboard failed {mode:?} K={k} N={n} M={m}: {e}")
                        });
                        checked_streams += 1;
                    }
                }
                assert!(checked_streams > 0);
            } else {
                panic!("expected N40v8 tail");
            }
        }
    }
}
