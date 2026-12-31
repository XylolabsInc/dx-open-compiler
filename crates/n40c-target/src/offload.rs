// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! NPU offload of the per-token LLM host ops: SFU `0xF3` tables and the
//! op inventory that `compile-llm --npu-offload` checks.
//!
//! `pack-llm` runs the projections, the LM head and the argmax on the NPU.
//! The host runs the embedding lookup, the norms, RoPE, attention, the
//! residual adds, SiLU and the A16 quantization around each dispatch. This
//! module records, for each of those ops, the NPU route and its compiler
//! implementation status. `compile-llm --npu-offload` refuses while any
//! attention offload op remains unimplemented.
//!
//! The `0xF3` part is complete: it fits the 128-segment piecewise-linear
//! table that `SFU_EXEC fl=0xF3` evaluates on 16-bit codes (see
//! `n40c-sim/src/vm/sfu.rs`) and builds the 17-line FF48 record.

use n40c_quant::PortableMath;
use n40c_quant::{NPU40_A16_MAX, NPU40_A16_MIN};

/// Bytes in the 128-entry PWL table (three bytes per segment).
pub const F3_TABLE_BYTES: usize = 128 * 3;
/// Lines in the FF48 unary record: header, X offsets, reserved Y, bias,
/// Mx, unused My, then six table lines.
pub const F3_RECORD_LINES: usize = 17;
/// First table line inside the record.
pub const F3_TABLE_LINE: usize = 11;

const SEGMENT_CODES: i32 = 512;
const INTERCEPT_MIN: i32 = -(1 << 13);
const INTERCEPT_MAX: i32 = (1 << 13) - 1;
const SLOPE_MIN: i32 = -(1 << 9);
const SLOPE_MAX: i32 = (1 << 9) - 1;

fn round_shift5(x: i64) -> i64 {
    (x + 16) >> 5
}

/// The value `SFU fl=0xF3` produces for an already biased, clamped code
/// `x`, before the final A16 clamp. Mirrors `n40c-sim` `vm::sfu::pwl`.
pub fn pwl_eval(table: &[u8], x: i32) -> i64 {
    let i = (x as u16 >> 9) as usize * 3;
    let w = i32::from_le_bytes([table[i], table[i + 1], table[i + 2], 0]);
    let intercept = (w << 8) >> 18;
    let slope = (w << 22) >> 22;
    4 * i64::from(intercept) + round_shift5(i64::from(slope * (x & 511)))
}

/// Full F3 output for an input code with the identity input transform the
/// record from [`f3_record`] sets (Mx = 1, shift 0, offsets and bias 0).
pub fn f3_output(table: &[u8], x: i32) -> i32 {
    let x = x.clamp(NPU40_A16_MIN, NPU40_A16_MAX);
    pwl_eval(table, x).clamp(i64::from(NPU40_A16_MIN), i64::from(NPU40_A16_MAX)) as i32
}

fn encode_entry(intercept: i32, slope: i32) -> [u8; 3] {
    let w = (((intercept & 0x3fff) as u32) << 10) | ((slope & 0x3ff) as u32);
    let b = w.to_le_bytes();
    [b[0], b[1], b[2]]
}

/// Segment `i` covers the codes `base(i)..base(i) + 512`, in unsigned
/// address order: segments 64..128 hold the negative codes.
fn segment_base(i: usize) -> i32 {
    let base = SEGMENT_CODES * i as i32;
    if i < 64 { base } else { base - 65536 }
}

/// Fit one segment to `target` (output codes, real valued) by searching the
/// slope near the chord and centring the intercept on the residual range.
fn fit_segment(target: &[f64]) -> ([u8; 3], f64) {
    let last = target.len() - 1;
    let chord = 32.0 * (target[last] - target[0]) / last.max(1) as f64;
    let center = (chord.round() as i32).clamp(SLOPE_MIN, SLOPE_MAX);
    let mut best = (encode_entry(0, 0), f64::INFINITY);
    for slope in (center - 6).max(SLOPE_MIN)..=(center + 6).min(SLOPE_MAX) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (t, &y) in target.iter().enumerate() {
            let r = y - round_shift5(i64::from(slope) * t as i64) as f64;
            lo = lo.min(r);
            hi = hi.max(r);
        }
        let intercept = (((lo + hi) / 8.0).round() as i32).clamp(INTERCEPT_MIN, INTERCEPT_MAX);
        let err = target
            .iter()
            .enumerate()
            .map(|(t, &y)| {
                let m = 4 * i64::from(intercept) + round_shift5(i64::from(slope) * t as i64);
                let m = m.clamp(i64::from(NPU40_A16_MIN), i64::from(NPU40_A16_MAX));
                (m as f64 - y).abs()
            })
            .fold(0.0, f64::max);
        if err < best.1 {
            best = (encode_entry(intercept, slope), err);
        }
    }
    best
}

/// Functions the offload chains need from `SFU fl=0xF3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum F3Function {
    /// SwiGLU gate.
    Silu,
    /// GeGLU gate (tanh approximation, Gemma).
    GeluTanh,
    /// Softmax numerator over `x <= 0`, after the row bound is subtracted.
    Exp,
    /// RMSNorm scale from the mean square.
    Rsqrt,
    /// Softmax denominator.
    Reciprocal,
    /// RMSNorm sum of squares, one lane at a time.
    Square,
}

impl F3Function {
    pub const ALL: [F3Function; 6] = [
        Self::Silu,
        Self::GeluTanh,
        Self::Exp,
        Self::Rsqrt,
        Self::Reciprocal,
        Self::Square,
    ];

    /// The function whose [`name`](Self::name) is `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Silu => "silu",
            Self::GeluTanh => "gelu_tanh",
            Self::Exp => "exp",
            Self::Rsqrt => "rsqrt",
            Self::Reciprocal => "reciprocal",
            Self::Square => "square",
        }
    }

    /// Real value per input code and per output code. The slope field
    /// limits a table to about 16 output codes per input code, which caps
    /// the input range of the steep functions: 32x for rsqrt, 16x for the
    /// reciprocal.
    pub fn scales(self) -> (f64, f64) {
        match self {
            Self::Silu | Self::GeluTanh => (2f64.powi(-11), 2f64.powi(-11)),
            Self::Exp => (2f64.powi(-11), 1.0 / f64::from(NPU40_A16_MAX)),
            Self::Rsqrt => (
                16.0 / f64::from(NPU40_A16_MAX),
                2.0f64.sqrt() / f64::from(NPU40_A16_MAX),
            ),
            Self::Reciprocal => (
                16.0 / f64::from(NPU40_A16_MAX),
                1.0 / f64::from(NPU40_A16_MAX),
            ),
            Self::Square => (2f64.powi(-13), 16.0 / f64::from(NPU40_A16_MAX)),
        }
    }

    /// Real input range the table is fitted and checked on. Inputs outside
    /// it are clamped to the nearest end before the function is applied.
    ///
    /// The ends sit on the A16 rails or on segment boundaries, so no clamp
    /// kink falls inside a segment.
    pub fn domain(self) -> (f64, f64) {
        let (in_scale, _) = self.scales();
        let rail = f64::from(NPU40_A16_MAX) * in_scale;
        match self {
            Self::Silu | Self::GeluTanh => (-16.0, rail),
            Self::Exp => (-16.0, 0.0),
            Self::Rsqrt => (1024.0 * in_scale, 16.0),
            Self::Reciprocal => (2048.0 * in_scale, 16.0),
            Self::Square => (-4.0, rail),
        }
    }

    /// FP64 reference used for fitting; tests compare against PyTorch FP32.
    pub fn reference(self, x: f64) -> f64 {
        let (lo, hi) = self.domain();
        let x = x.clamp(lo, hi);
        match self {
            Self::Silu => x / (1.0 + (-x).p_exp()),
            Self::GeluTanh => {
                let c = (2.0 / std::f64::consts::PI).sqrt();
                0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).p_tanh())
            }
            Self::Exp => x.p_exp(),
            Self::Rsqrt => 1.0 / x.sqrt(),
            Self::Reciprocal => 1.0 / x,
            Self::Square => x * x,
        }
    }
}

/// A fitted `0xF3` table with its scales.
#[derive(Clone, Debug)]
pub struct F3Table {
    pub function: F3Function,
    pub in_scale: f64,
    pub out_scale: f64,
    pub table: [u8; F3_TABLE_BYTES],
    /// Largest distance between the table and the FP64 reference over the
    /// reachable codes, in output codes.
    pub max_fit_error_codes: f64,
}

impl F3Table {
    pub fn fit(function: F3Function) -> Self {
        let (in_scale, out_scale) = function.scales();
        Self::fit_scales(function, in_scale, out_scale)
    }

    /// A data-only exp table for a remainder in [-ln(2), 0]. The caller applies the power of two.
    pub fn reduced_exp() -> Self {
        Self::fit_scales(
            F3Function::Exp,
            2f64.powi(-15),
            1.0 / f64::from(NPU40_A16_MAX),
        )
    }

    fn fit_scales(function: F3Function, in_scale: f64, out_scale: f64) -> Self {
        let mut table = [0u8; F3_TABLE_BYTES];
        let mut worst = 0.0f64;
        for i in 0..128 {
            let base = segment_base(i);
            // The SFU clamps the biased input to the A16 rails first.
            let end = (base + SEGMENT_CODES).min(NPU40_A16_MAX + 1);
            let target: Vec<f64> = (base..end)
                .map(|x| {
                    (function.reference(f64::from(x) * in_scale) / out_scale)
                        .clamp(f64::from(NPU40_A16_MIN), f64::from(NPU40_A16_MAX))
                })
                .collect();
            let (entry, err) = fit_segment(&target);
            table[3 * i..3 * i + 3].copy_from_slice(&entry);
            worst = worst.max(err);
        }
        Self {
            function,
            in_scale,
            out_scale,
            table,
            max_fit_error_codes: worst,
        }
    }

    /// Real output for a real input, as the SFU computes it.
    pub fn eval_real(&self, x: f64) -> f64 {
        let code = (x / self.in_scale)
            .round()
            .clamp(f64::from(NPU40_A16_MIN), f64::from(NPU40_A16_MAX)) as i32;
        f64::from(f3_output(&self.table, code)) * self.out_scale
    }

    /// The 17-line FF48 record (record at line 0).
    pub fn record(&self) -> Vec<u8> {
        f3_record(&self.table)
    }
}

/// Build the 17-line FF48 record: header byte 48 = 0 and zero nibbles give
/// shift `max(0, 0 + 0 - 16) = 0`, X offsets and bias are zero and Mx = 1,
/// so the table sees the input code unchanged.
pub fn f3_record(table: &[u8; F3_TABLE_BYTES]) -> Vec<u8> {
    let mut rec = vec![0u8; F3_RECORD_LINES * 64];
    rec[7 * 64..8 * 64].fill(1); // Mx low byte
    rec[F3_TABLE_LINE * 64..F3_TABLE_LINE * 64 + F3_TABLE_BYTES].copy_from_slice(table);
    rec
}

/// The table that returns its input code: segment `i` has intercept
/// `base(i) / 4` and slope 32, so `4 * base / 4 + ((32 t + 16) >> 5) = base + t`.
/// An F3 unary op with this table writes any 16-bit vector into both ACT1
/// planes for use as a binary SFU Y operand.
pub fn f3_identity_table() -> [u8; F3_TABLE_BYTES] {
    let mut table = [0u8; F3_TABLE_BYTES];
    for i in 0..128 {
        table[3 * i..3 * i + 3].copy_from_slice(&encode_entry(segment_base(i) / 4, 32));
    }
    table
}

/// SFU flag of a two-plane binary product (`nx = ny = no = 2`).
pub const SFU_E8: u8 = 0xe8;
/// SFU flag of a two-plane binary weighted add.
pub const SFU_E0: u8 = 0xe0;
/// Lines in the H=0 record of a two-plane binary op.
pub const BINARY_RECORD_LINES: usize = 11;

/// One lane's fields of a two-plane binary SFU record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinaryLane {
    /// `base + nibble - 16`, 0..=63 (header byte 48 holds the base; the
    /// nibble stays 0 unless `shift` needs more than the 7-bit base allows).
    pub shift: u8,
    pub mx: i16,
    pub my: i16,
    pub bias: i32,
}

/// Build the H=0 record of `SFU fl=0xE8/0xE0` with two planes everywhere:
/// line 0 header, 1-2 X offsets (zero), 3-4 Y offsets (zero), 5-6 bias
/// (unsigned low byte, then signed high byte: `low + 256 * high`), 7-8 Mx, 9-10 My (low
/// then high byte). All lanes share header byte 48; per-lane shifts use the
/// nibbles.
pub fn binary_record(lanes: &[BinaryLane; 64]) -> Result<[[u8; 64]; BINARY_RECORD_LINES], String> {
    let min_shift = lanes.iter().map(|l| l.shift).min().unwrap_or(0);
    let base = min_shift + 16;
    if base > 0x7f {
        return Err(format!("shift {min_shift} needs a base above 127"));
    }
    let mut rec = [[0u8; 64]; BINARY_RECORD_LINES];
    rec[0][48] = base;
    for (j, l) in lanes.iter().enumerate() {
        let nibble = l.shift - min_shift;
        if nibble > 15 {
            return Err(format!("lane {j}: shift spread {nibble} exceeds a nibble"));
        }
        if !(-32768..=32639).contains(&l.bias) {
            return Err(format!("lane {j}: bias {} outside A16", l.bias));
        }
        rec[0][j / 2] |= nibble << (4 * (j % 2));
        let hi = l.bias >> 8;
        let lo = l.bias & 0xff;
        rec[5][j] = lo as u8;
        rec[6][j] = hi as u8;
        [rec[7][j], rec[8][j]] = l.mx.to_le_bytes();
        [rec[9][j], rec[10][j]] = l.my.to_le_bytes();
    }
    Ok(rec)
}

/// Integer model of one lane of a two-plane binary SFU op with zero
/// offsets, independent of the VM: each plane is scaled by its gain (and clipped to 17 bits on a
/// product) before the planes recombine with weights 256 and 1.
pub fn binary_lane_ref(flag: u8, x: i32, y: i32, lane: BinaryLane) -> i32 {
    let product = flag & 8 != 0;
    let split = |v: i32, m: i16| -> i64 {
        let (h, l) = n40c_quant::encode_a16_s8s8_lane(v);
        let part = |b: i8| {
            let p = i64::from(b) * i64::from(m);
            if product { p.clamp(-65536, 65535) } else { p }
        };
        256 * part(h) + part(l)
    };
    let (a, b) = (split(x, lane.mx), split(y, lane.my));
    let v = if product { a * b } else { a + b };
    let s = lane.shift;
    let r = match s {
        0 => v,
        1..=49 => (v + (1i64 << (s - 1))) >> s,
        _ => 0,
    };
    (r + i64::from(lane.bias)).clamp(i64::from(NPU40_A16_MIN), i64::from(NPU40_A16_MAX)) as i32
}

/// Split A16 codes into the carrier's input bytes: high plane, then low.
pub fn a16_planes(codes: &[i32; 64]) -> Vec<u8> {
    let mut out = vec![0u8; 128];
    for (j, &v) in codes.iter().enumerate() {
        let (h, l) = n40c_quant::encode_a16_s8s8_lane(v);
        out[j] = h as u8;
        out[64 + j] = l as u8;
    }
    out
}

/// Inverse of [`a16_planes`] for a carrier output.
pub fn a16_codes(bytes: &[u8]) -> [i32; 64] {
    std::array::from_fn(|j| 256 * i32::from(bytes[j] as i8) + i32::from(bytes[64 + j] as i8))
}

/// Where an op runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Host,
    Npu,
}

/// Implementation status of an op's NPU route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteStatus {
    /// Implemented on the NPU in current packs.
    OnNpu,
    /// Uses an existing stream template with data-only or immediate changes.
    TwinReady { window: &'static str },
    /// Requires lowering support not yet implemented in the compiler.
    NeedsProbe { window: &'static str },
    /// Not yet implemented in the compiler offload pipeline.
    Blocked,
    /// Stays on the host by design: light per-token work next to the
    /// projections. Only attention (q·Kᵀ, softmax, P·V, the KV cache) is a
    /// target for the NPU.
    HostByDesign,
}

/// One per-token op of the decoder.
#[derive(Clone, Copy, Debug)]
pub struct OffloadOp {
    pub op: &'static str,
    pub today: Placement,
    pub route: &'static str,
    pub status: RouteStatus,
    pub evidence: &'static str,
}

/// The per-token decode ops of the dense Qwen3 / Llama / Gemma 4 path.
pub const INVENTORY: [OffloadOp; 15] = [
    OffloadOp {
        op: "projections",
        today: Placement::Npu,
        route: "MAC GEMMs, W8/W6/W4/W2 x A16 -> O16",
        status: RouteStatus::OnNpu,
        evidence: "implemented in pack-llm",
    },
    OffloadOp {
        op: "lm_head",
        today: Placement::Npu,
        route: "sharded MAC GEMM",
        status: RouteStatus::OnNpu,
        evidence: "implemented in pack-llm",
    },
    OffloadOp {
        op: "argmax",
        today: Placement::Npu,
        route: "run_sharded_argmax",
        status: RouteStatus::OnNpu,
        evidence: "implemented in pack-llm",
    },
    OffloadOp {
        op: "embedding",
        today: Placement::Host,
        route: "host table lookup",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work",
    },
    OffloadOp {
        op: "rmsnorm",
        today: Placement::Host,
        route: "host",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work; the next projection's A16 quantization follows on the host",
    },
    OffloadOp {
        op: "qk_norm",
        today: Placement::Host,
        route: "host, before RoPE",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work",
    },
    OffloadOp {
        op: "rope",
        today: Placement::Host,
        route: "host; the rotated q, k and v rows then go to the NPU attention",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work",
    },
    OffloadOp {
        op: "kv_append",
        today: Placement::Host,
        route: "v: one 64 B line per position into a resident W8 V tile (positions as input \
                channels); k: a VEC lanes-to-rows move (flag 0x10, or 0x12 for a new tile) into \
                a resident W8 Kᵀ tile (dimensions as input channels, positions as outputs)",
        status: RouteStatus::Blocked,
        evidence: "VEC 0x10/0x12 KV transpose lowering is not yet implemented in compile-llm",
    },
    OffloadOp {
        op: "attention_qk",
        today: Placement::Host,
        route: "MAC with q rows as activations and a resident Kᵀ tile as W8 weights",
        status: RouteStatus::Blocked,
        evidence: "depends on NPU kv_append lowering",
    },
    OffloadOp {
        op: "softmax",
        today: Placement::Host,
        route: "row max across lanes (VEC flag 0x38), broadcast through a MAC, E0 s - max, exp \
                table, masked ones-weight MAC row sum, reciprocal, E8 scale, on multi-row \
                geometry",
        status: RouteStatus::Blocked,
        evidence: "multi-row softmax lowering is not yet implemented in compile-llm",
    },
    OffloadOp {
        op: "attention_pv",
        today: Placement::Host,
        route: "MAC with p rows as A16 activations and resident V tiles as W8 weights",
        status: RouteStatus::Blocked,
        evidence: "depends on NPU softmax lowering",
    },
    OffloadOp {
        op: "residual_add",
        today: Placement::Host,
        route: "host",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work",
    },
    OffloadOp {
        op: "silu_mul",
        today: Placement::Host,
        route: "host",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work",
    },
    OffloadOp {
        op: "a16_quant",
        today: Placement::Host,
        route: "host, around each dispatch; the attention output is divided by the softmax \
                sum here unless the E8 scale runs on the NPU",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work",
    },
    OffloadOp {
        op: "o16_dequant",
        today: Placement::Host,
        route: "host",
        status: RouteStatus::HostByDesign,
        evidence: "light per-token work",
    },
];

/// NPU-target ops whose offload lowering is not yet implemented.
pub fn unproven_ops() -> Vec<&'static OffloadOp> {
    INVENTORY
        .iter()
        .filter(|o| !matches!(o.status, RouteStatus::OnNpu | RouteStatus::HostByDesign))
        .collect()
}

/// The error `compile-llm --npu-offload` returns while any attention offload op is unimplemented.
pub fn npu_offload_refusal() -> Option<String> {
    let pending = unproven_ops();
    if pending.is_empty() {
        return None;
    }
    let mut msg = String::from(
        "--npu-offload refused: NPU attention offload lowering is not yet implemented for these ops:\n",
    );
    for o in pending {
        let status = match o.status {
            RouteStatus::TwinReady { window } => format!("pending template ({window})"),
            RouteStatus::NeedsProbe { window } => format!("unimplemented ({window})"),
            RouteStatus::Blocked => "unimplemented".to_owned(),
            RouteStatus::OnNpu | RouteStatus::HostByDesign => unreachable!(),
        };
        msg.push_str(&format!("  {:<13} {} ({})\n", o.op, status, o.evidence));
    }
    msg.push_str("Build without --npu-offload for the hybrid pack.");
    Some(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_encoding_roundtrips_through_the_vm_decoder() {
        for (intercept, slope) in [(0, 0), (-8192, -512), (8191, 511), (-1, 1), (1234, -77)] {
            let mut table = [0u8; F3_TABLE_BYTES];
            table[..3].copy_from_slice(&encode_entry(intercept, slope));
            for t in [0, 1, 255, 511] {
                assert_eq!(
                    pwl_eval(&table, t),
                    4 * i64::from(intercept) + round_shift5(i64::from(slope) * i64::from(t))
                );
            }
        }
    }

    #[test]
    fn negative_codes_use_the_upper_segments() {
        let mut table = [0u8; F3_TABLE_BYTES];
        table[64 * 3..64 * 3 + 3].copy_from_slice(&encode_entry(-100, 0));
        table[127 * 3..127 * 3 + 3].copy_from_slice(&encode_entry(77, 0));
        assert_eq!(pwl_eval(&table, -32768), -400);
        assert_eq!(pwl_eval(&table, -1), 308);
        assert_eq!(segment_base(64), -32768);
        assert_eq!(segment_base(127), -512);
    }

    #[test]
    fn fitted_tables_stay_within_a_few_codes_of_the_reference() {
        for f in F3Function::ALL {
            let t = F3Table::fit(f);
            // PWL curvature bounds the error; upper bounds in output codes.
            let bound = match f {
                F3Function::Silu | F3Function::GeluTanh => 12.0,
                F3Function::Exp => 140.0,
                F3Function::Rsqrt | F3Function::Reciprocal => 300.0,
                F3Function::Square => 8.0,
            };
            assert!(
                t.max_fit_error_codes <= bound,
                "{}: {}",
                f.name(),
                t.max_fit_error_codes
            );
        }
    }

    #[test]
    fn record_has_identity_input_and_the_table_at_line_11() {
        let t = F3Table::fit(F3Function::Silu);
        let rec = t.record();
        assert_eq!(rec.len(), 17 * 64);
        assert!(rec[..7 * 64].iter().all(|&b| b == 0));
        assert!(rec[7 * 64..8 * 64].iter().all(|&b| b == 1));
        assert!(rec[8 * 64..11 * 64].iter().all(|&b| b == 0));
        assert_eq!(&rec[11 * 64..11 * 64 + F3_TABLE_BYTES], &t.table);
    }

    #[test]
    fn identity_table_returns_every_code() {
        let t = f3_identity_table();
        for x in NPU40_A16_MIN..=NPU40_A16_MAX {
            assert_eq!(f3_output(&t, x), x);
        }
    }

    #[test]
    fn binary_record_places_fields_and_per_lane_shifts() {
        let mut lanes = [BinaryLane {
            shift: 15,
            mx: 1,
            my: -2,
            bias: -300,
        }; 64];
        lanes[3].shift = 20;
        let rec = binary_record(&lanes).unwrap();
        assert_eq!(rec[0][48], 31);
        assert_eq!(rec[0][1], 5 << 4);
        assert_eq!((rec[5][0], rec[6][0] as i8), (212, -2));
        assert_eq!(
            i32::from(rec[5][0]) + 256 * i32::from(rec[6][0] as i8),
            -300
        );
        lanes[1].bias = 767;
        let rec = binary_record(&lanes).unwrap();
        assert_eq!((rec[5][1], rec[6][1]), (0xff, 2));
        assert_eq!(i16::from_le_bytes([rec[9][0], rec[10][0]]), -2);
        lanes[0].shift = 40;
        assert!(binary_record(&lanes).is_err());
    }

    #[test]
    fn binary_lane_reference_is_a_rounded_product_or_sum() {
        let unit = BinaryLane {
            shift: 15,
            mx: 1,
            my: 1,
            bias: 0,
        };
        assert_eq!(binary_lane_ref(SFU_E8, 16384, 16384, unit), 8192);
        assert_eq!(binary_lane_ref(SFU_E8, -300, 1000, unit), -9);
        let add = BinaryLane { shift: 0, ..unit };
        assert_eq!(binary_lane_ref(SFU_E0, 30000, 10000, add), NPU40_A16_MAX);
        assert_eq!(binary_lane_ref(SFU_E0, -1234, 1000, add), -234);
    }

    #[test]
    fn a16_planes_roundtrip() {
        let codes: [i32; 64] = std::array::from_fn(|j| (j as i32 - 32) * 1021);
        assert_eq!(a16_codes(&a16_planes(&codes)), codes);
    }

    #[test]
    fn refusal_lists_the_attention_ops_only() {
        let msg = npu_offload_refusal().unwrap();
        for op in ["kv_append", "attention_qk", "softmax", "attention_pv"] {
            assert!(msg.contains(op), "{op}");
        }
        for op in [
            "embedding",
            "rmsnorm",
            "rope",
            "residual_add",
            "silu_mul",
            "projections",
        ] {
            assert!(!msg.contains(op), "{op}");
        }
        assert!(msg.contains("not yet implemented"));
        let by_design = INVENTORY
            .iter()
            .filter(|o| o.status == RouteStatus::HostByDesign)
            .count();
        assert_eq!(by_design, 8);
    }
}
