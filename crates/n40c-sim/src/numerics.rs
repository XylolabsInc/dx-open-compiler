// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Exact PCIe NPU card device arithmetic and native payload decoders.
//!
//! Covers the MAC post-processor (`i64` wide accumulator, `i24` bias,
//! sign-selected Q0.16 multiplier and paired-nibble shifts), native `0xFF4C` `W8`/`W4`/`W2`
//! 64x64 tile unpacking, inline 640 B `0xFF44` 4x16 piecewise-linear activation LUTs
//! (round-half-up), and `VEC_EXEC` spatial MaxPool / Depthwise Conv2D / AvgPool arithmetic.

use n40c_quant::{
    NPU40_A16_MAX, NPU40_A16_MIN, NPU40_ACC_I30_MAX, NPU40_ACC_I30_MIN, NPU40_O16_SHIFT_DELTA,
    NPU40_POST_MAC_BASE_MAX, NPU40_POST_MAC_HW_Q7_OFFSET, NPU40_POST_MAC_SHIFT_OFFSET,
    PostMacChannelParam, encode_a16_s8s8_lane, pack_weights_npu40_int8, unpack_weights_npu40_int8,
};

#[cfg(target_arch = "x86_64")]
mod vector;

#[cfg(target_arch = "x86_64")]
struct VectorMac {
    tile: unsafe fn(&[u8; 64], &[u8], MacWeightFormat, &mut [i64; 64]),
    dot: unsafe fn(&[i16; 64], &[i8; 64]) -> i32,
    dot_a8: unsafe fn(&[i8; 64], &[i8; 64]) -> i32,
}

#[cfg(target_arch = "x86_64")]
static VECTOR_MAC: std::sync::OnceLock<Option<VectorMac>> = std::sync::OnceLock::new();

/// Enable the host's fastest supported integer SIMD path for this process.
pub fn enable_simd() {
    #[cfg(target_arch = "x86_64")]
    VECTOR_MAC.get_or_init(|| {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx2")
        {
            Some(VectorMac {
                tile: vector::tile_avx512,
                dot: vector::dot_avx512,
                dot_a8: vector::dot_a8_avx512,
            })
        } else if std::is_x86_feature_detected!("avx2") {
            Some(VectorMac {
                tile: vector::tile_avx2,
                dot: vector::dot_avx2,
                dot_a8: vector::dot_a8_avx2,
            })
        } else {
            None
        }
    });
}

fn dot_scalar(x: &[i16], w: &[i8], mut sum: i64, saturate: bool) -> i64 {
    if saturate {
        for (&x, &w) in x.iter().zip(w) {
            sum = (sum + i64::from(x) * i64::from(w)).clamp(NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX);
        }
    } else {
        for (&x, &w) in x.iter().zip(w) {
            sum += i64::from(x) * i64::from(w);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
unsafe fn dot_vector(
    x: &[i16],
    w: &[i8],
    saturate: bool,
    dot: unsafe fn(&[i16; 64], &[i8; 64]) -> i32,
) -> i64 {
    let mut sum = 0;
    let (x_blocks, x_tail) = x.as_chunks::<64>();
    let (w_blocks, w_tail) = w.as_chunks::<64>();
    // Every prefix of a block fits within this distance from the starting sum.
    const MAX_TRAVEL: i64 = 64 * 32_768 * 128;
    for (x, w) in x_blocks.iter().zip(w_blocks) {
        if !saturate
            || (NPU40_ACC_I30_MIN + MAX_TRAVEL..=NPU40_ACC_I30_MAX - MAX_TRAVEL).contains(&sum)
        {
            // SAFETY: the caller selected a dot kernel supported by this CPU.
            sum += i64::from(unsafe { dot(x, w) });
        } else {
            sum = dot_scalar(x, w, sum, true);
        }
    }
    dot_scalar(x_tail, w_tail, sum, saturate)
}

/// Signed row dot product, with optional i30 saturation after each multiply-add.
pub fn dot_i16_i8(x: &[i16], w: &[i8], saturate: bool) -> i64 {
    assert_eq!(x.len(), w.len());
    #[cfg(target_arch = "x86_64")]
    if let Some(Some(mac)) = VECTOR_MAC.get() {
        // SAFETY: runtime detection initialized the selected kernel.
        return unsafe { dot_vector(x, w, saturate, mac.dot) };
    }
    dot_scalar(x, w, 0, saturate)
}

fn dot_a8_scalar(x: &[i8], w: &[i8]) -> i64 {
    if x.len() <= 65_536 {
        i64::from(
            x.iter()
                .zip(w)
                .map(|(&x, &w)| i32::from(x) * i32::from(w))
                .sum::<i32>(),
        )
    } else {
        x.iter()
            .zip(w)
            .map(|(&x, &w)| i64::from(x) * i64::from(w))
            .sum()
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn dot_a8_vector(x: &[i8], w: &[i8], dot: unsafe fn(&[i8; 64], &[i8; 64]) -> i32) -> i64 {
    let (x_blocks, x_tail) = x.as_chunks::<64>();
    let (w_blocks, w_tail) = w.as_chunks::<64>();
    let mut sum = dot_a8_scalar(x_tail, w_tail);
    for (x, w) in x_blocks.iter().zip(w_blocks) {
        // SAFETY: the caller selected a dot kernel supported by this CPU.
        sum += i64::from(unsafe { dot(x, w) });
    }
    sum
}

/// Signed A8 row dot product with a wide accumulator.
pub fn dot_i8_i8(x: &[i8], w: &[i8]) -> i64 {
    assert_eq!(x.len(), w.len());
    #[cfg(target_arch = "x86_64")]
    if let Some(Some(mac)) = VECTOR_MAC.get() {
        // SAFETY: runtime detection initialized the selected kernel.
        return unsafe { dot_a8_vector(x, w, mac.dot_a8) };
    }
    dot_a8_scalar(x, w)
}

/// Weight precision mode decoded from `MAC_EXEC regs[6] bits[15:14]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MacWeightFormat {
    /// `bits[15:14] == 0b00`: W8xA8 (`4,096 B` per `64x64` tile).
    W8,
    /// `bits[15:14] == 0b01`: W4xA8 (`2,048 B` per `64x64` tile, `OC_pair_B32`).
    W4,
    /// `bits[15:14] == 0b10`: W2xA8 (`1,024 B` per `64x64` tile, 4 signed 2-bit weights/byte).
    W2,
}

impl MacWeightFormat {
    /// Bytes occupied by a single `64_ic x 64_oc` tile in Weight SRAM / `0xFF4C`.
    #[inline]
    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::W8 => 4096,
            Self::W4 => 2048,
            Self::W2 => 1024,
        }
    }

    /// Bit shift applied to the Weight SRAM byte offset inside `MAC_EXEC regs[6]`.
    #[inline]
    pub const fn reg6_offset_shift(self) -> u32 {
        match self {
            Self::W8 => 10,
            Self::W4 => 11,
            Self::W2 => 12,
        }
    }

    /// Decode `MAC_EXEC regs[6]` into `(format, weight_sram_byte_offset)`.
    ///
    /// Returns `None` for `11`. This is not a packed tile format; the VM handles
    /// resident SRAM mode separately with its descriptor checks.
    #[inline]
    pub const fn decode_reg6(reg6: u32) -> Option<(Self, u32)> {
        let mode = (reg6 >> 14) & 0x3;
        let fmt = match mode {
            0 => Self::W8,
            1 => Self::W4,
            2 => Self::W2,
            _ => return None,
        };
        // Weight tile offsets are multiples of 1024/2048/4096 B, so shifting left by 12/11/10
        // always places offset bits at bit 22 and above; bits [15:0] carry mode/control flags
        // (bit 13 is ignored on W8/W4/W2).
        let byte_off = (reg6 & 0xffff_0000) >> fmt.reg6_offset_shift();
        Some((fmt, byte_off))
    }
}

/// W5b2 C000/E000. Input lanes 32..63 read signed bytes on B0 lines
/// 96..127 in order. The lower lanes alias signed two-bit fields on
/// lines 127, 125, 126, 127, repeating every four lanes.
pub(crate) fn accumulate_resident_weights(
    act: &[u8; 64],
    rows: &[[u8; 64]; 32],
    acc: &mut [i64; 64],
) {
    for (ic, &x) in act.iter().enumerate() {
        if x == 0 {
            continue;
        }
        let row = if ic < 32 {
            [31, 29, 30, 31][ic % 4]
        } else {
            ic - 32
        };
        for (sum, &byte) in acc.iter_mut().zip(&rows[row]) {
            let w = if ic < 32 {
                ((byte << 6) as i8) >> 6
            } else {
                byte as i8
            };
            *sum += i64::from(x as i8) * i64::from(w);
        }
    }
}

/// Decoded 64-channel `0xFF44` post-MAC parameter tile (512 B standard, or 640 B with inline LUT).
#[derive(Debug, Clone)]
pub struct DecodedParamTile64 {
    pub channels: [PostMacChannelParam; 64],
    /// True when bit 7 (`0x80`) of `byte[496]` enables the 128 B inline 4x16 PWL activation LUT.
    pub inline_lut_enabled: bool,
    /// `byte[496]` as stored, before the 6-bit base is taken from it (kept for diagnostics).
    pub raw_b496: u8,
    /// Per-channel 2-bit LUT table selector (`0..=3`) decoded from `bytes[480..496]`.
    pub lut_sel: [u8; 64],
    /// Four 16-entry piecewise-linear tables `(y0_q2, slope)` from `+0x200..+0x280`, if present.
    pub lut_tables: Option<[[(i16, i8); 16]; 4]>,
}

/// Decode a single 64-channel `0xFF44` post-MAC parameter record (512 B header + optional 128 B LUT).
pub fn decode_param_tile_64(bytes: &[u8]) -> Option<DecodedParamTile64> {
    if bytes.len() < 512 {
        return None;
    }
    let raw_b496 = bytes[496];
    let inline_lut_enabled = (raw_b496 & 0x80) != 0;
    // The hardware reads a 6-bit base; bit 7 is the PWL enable.
    let base_shift_hw = raw_b496 & NPU40_POST_MAC_BASE_MAX;

    let mut channels = [PostMacChannelParam {
        bias_i24: 0,
        mult_pos: 0,
        mult_neg: 0,
        shift_lo: 0,
        shift_hi: 0,
        base_shift_hw,
    }; 64];

    for (lane, ch) in channels.iter_mut().enumerate() {
        let b0 = i32::from(bytes[lane]);
        let b1 = i32::from(bytes[64 + lane]);
        let b2 = i32::from(bytes[128 + lane] as i8);
        let bias_i24 = b0 | (b1 << 8) | (b2 << 16);
        let mult_pos = u16::from(bytes[192 + lane]) | (u16::from(bytes[256 + lane]) << 8);
        let mult_neg = u16::from(bytes[320 + lane]) | (u16::from(bytes[384 + lane]) << 8);
        let nib_byte = bytes[448 + lane / 2];
        let shift_lo = if lane % 2 == 0 {
            nib_byte & 0x0f
        } else {
            (nib_byte >> 4) & 0x0f
        };
        *ch = PostMacChannelParam {
            bias_i24,
            mult_pos,
            mult_neg,
            shift_lo,
            shift_hi: shift_lo,
            base_shift_hw,
        };
    }

    let mut lut_sel = [0u8; 64];
    for (byte_idx, &b) in bytes[480..496].iter().enumerate() {
        lut_sel[byte_idx * 4] = b & 0x03;
        lut_sel[byte_idx * 4 + 1] = (b >> 2) & 0x03;
        lut_sel[byte_idx * 4 + 2] = (b >> 4) & 0x03;
        lut_sel[byte_idx * 4 + 3] = (b >> 6) & 0x03;
    }

    // Only an O8 `fl=0x03` finalize reads the LUT; it reports a missing one there, so a tile near
    // the end of Param SRAM still decodes for O16 and the other O8 activations.
    let lut_tables = if inline_lut_enabled && bytes.len() >= 640 {
        let mut tables = [[(0i16, 0i8); 16]; 4];
        for (ti, tbl) in tables.iter_mut().enumerate() {
            for (ei, slot) in tbl.iter_mut().enumerate() {
                let off = 512 + (ti * 16 + ei) * 2;
                let entry = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                let y0_q2 = (entry as i16) >> 6;
                let slope = (((entry & 0x3f) as i8) << 2) >> 2;
                *slot = (y0_q2, slope);
            }
        }
        Some(tables)
    } else {
        None
    };

    Some(DecodedParamTile64 {
        raw_b496,
        channels,
        inline_lut_enabled,
        lut_sel,
        lut_tables,
    })
}

/// Encode a 640-byte (10-line) `0xFF44` post-MAC parameter record with inline 4x16 PWL LUT.
#[allow(clippy::too_many_arguments)]
pub fn encode_param_tile_64_with_lut(
    bias_i24: &[i32; 64],
    mult_pos: &[u16; 64],
    mult_neg: &[u16; 64],
    shift_nibs: &[u8; 64],
    base_shift_hw: u8,
    lut_sel: &[u8; 64],
    tables: &[[(i16, i8); 16]; 4],
) -> Vec<u8> {
    let mut rec = n40c_quant::encode_post_mac_params_direct(
        bias_i24,
        mult_pos,
        mult_neg,
        shift_nibs,
        base_shift_hw | 0x80,
    );
    for (byte_idx, sel_chunk) in lut_sel.as_chunks::<4>().0.iter().enumerate() {
        rec[480 + byte_idx] = (sel_chunk[0] & 0x03)
            | ((sel_chunk[1] & 0x03) << 2)
            | ((sel_chunk[2] & 0x03) << 4)
            | ((sel_chunk[3] & 0x03) << 6);
    }
    rec.reserve(128);
    for tbl in tables {
        for &(y0_q2, slope) in tbl {
            let y_field = ((y0_q2.clamp(-512, 511) as i32) << 6) as u16;
            let s_field = (slope.clamp(-32, 31) as u8 & 0x3f) as u16;
            let entry = (y_field & !0x003fu16) | s_field;
            rec.extend_from_slice(&entry.to_le_bytes());
        }
    }
    rec
}

/// Round `n / d` to nearest integer, ties away from zero, saturating to signed `i8`.
#[inline]
pub fn rounded_div_i8(n: i128, d: i128) -> i8 {
    let mag = (n.abs() + d / 2) / d;
    (n.signum() * mag).clamp(-128, 127) as i8
}

/// Round `n / d` for positive `d`, with ties toward positive infinity and saturation to the
/// PCIe NPU card O16 `S8_PLANES_HI_LO` range `[-32_768, +32_639]`.
#[inline]
pub fn rounded_div_o16(n: i128, d: i128) -> i32 {
    assert!(d > 0, "O16 divisor must be positive");
    // Use the remainder to apply the rounding bias without overflowing the numerator.
    let q = n.div_euclid(d) + i128::from(n.rem_euclid(d) >= d - (d >> 1));
    q.clamp(i128::from(NPU40_A16_MIN), i128::from(NPU40_A16_MAX)) as i32
}

// The sign includes the i24 bias. Negative shift exponents floor to 0 (right-shift only).
// Mask the 6-bit base and the final 6-bit shift count separately.
#[inline]
fn post_mac_scaled(acc: i64, p: PostMacChannelParam, offset: i32) -> i128 {
    let mult = if acc < 0 { p.mult_neg } else { p.mult_pos };
    let product = i128::from(acc) * i128::from(mult);
    let shift =
        i32::from(p.base_shift_hw & NPU40_POST_MAC_BASE_MAX) + i32::from(p.shift_lo) - offset;
    let exp = shift.max(0) & 63;
    if exp == 0 {
        return product;
    }
    if exp > 48 {
        // Above shift 48, the guard bit in the last 16-bit group clears negative sign fill
        // whenever it is set; positive products remain zero.
        let guard = 1i128 << (exp - 17);
        return -i128::from(product < 0 && product & guard == 0);
    }
    (product + (1i128 << (exp - 1))) >> exp
}

/// O16 uses a shift offset of 15 and the signed high/low byte output range.
#[inline]
pub fn requant_post_mac_o16(acc: i64, p: PostMacChannelParam) -> i32 {
    post_mac_scaled(acc, p, NPU40_POST_MAC_HW_Q7_OFFSET + NPU40_O16_SHIFT_DELTA)
        .clamp(i128::from(NPU40_A16_MIN), i128::from(NPU40_A16_MAX)) as i32
}

/// Round `n / d` for positive `d`, with ties toward positive infinity and saturation to signed
/// 8-bit `[-128, +127]`.
#[inline]
pub fn rounded_div_i8_half_up(n: i128, d: i128) -> i8 {
    assert!(d > 0, "O8 divisor must be positive");
    let q = n.div_euclid(d) + i128::from(n.rem_euclid(d) >= d - (d >> 1));
    q.clamp(-128, 127) as i8
}

/// O8 uses a shift offset of 7. Shifts 1..=48 round half up, including negative
/// products. Exponents at or below 0 apply no scale.
#[inline]
pub fn requant_post_mac(acc: i64, p: PostMacChannelParam) -> i8 {
    post_mac_scaled(acc, p, NPU40_POST_MAC_HW_Q7_OFFSET).clamp(-128, 127) as i8
}

/// Compatibility helper matching legacy `SimPlan` requantization when `paired_shifts` may be false.
#[inline]
pub fn requant_post_mac_with_legacy(
    acc: i64,
    p: PostMacChannelParam,
    base: i32,
    paired: bool,
) -> i8 {
    let (mult, shift) = if acc < 0 {
        (p.mult_neg, p.shift_hi)
    } else {
        (p.mult_pos, p.shift_lo)
    };
    // Paired (current) files carry the 6-bit wire base, the same the VM decodes; older
    // unpaired files keep their 7-bit reading.
    let eff_base = if paired {
        i32::from(p.base_shift_hw & NPU40_POST_MAC_BASE_MAX) - NPU40_POST_MAC_SHIFT_OFFSET
    } else if (p.base_shift_hw & 0x7f) > 0 {
        i32::from(p.base_shift_hw & 0x7f) - NPU40_POST_MAC_SHIFT_OFFSET
    } else {
        base
    };
    let bits = 16 + eff_base + i32::from(shift);
    let n = i128::from(acc) * i128::from(mult);
    if bits > 0 {
        if bits >= 126 {
            return 0;
        }
        rounded_div_i8(n, 1i128 << bits)
    } else {
        // The hardware shifts right only: a lane exponent below 0 applies no scale.
        n.clamp(-128, 127) as i8
    }
}

/// Evaluate the 4x16 inline `0xFF44` piecewise-linear activation LUT
/// (`MAC_EXEC fl=0x03`, `byte[496] | 0x80`) using Q2 knots and round-half-up interpolation:
/// `bin = (x_u8 >> 4) & 0xF`, `dx = x_u8 & 0xF`, `y = ((y0_q2 << 2) + slope * dx + 8) >> 4`.
#[inline]
pub fn eval_inline_pwl_lut(x: i8, table: &[(i16, i8); 16]) -> i8 {
    let raw = x as u8;
    let bin = ((raw >> 4) & 0x0f) as usize;
    let dx = i32::from(raw & 0x0f);
    let (y0_q2, slope) = table[bin];
    let y_q4 = (i32::from(y0_q2) << 2) + i32::from(slope) * dx;
    ((y_q4 + 8) >> 4).clamp(-128, 127) as i8
}

/// Accumulate one `64_ic x 64_oc` weight tile from packed SRAM bytes into `acc[64]`.
///
/// `act_64` holds 64 signed INT8 input activations (`x[0..64]`), and `tile_bytes` holds
/// `4096 B` (W8), `2048 B` (W4 `OC_pair_B32`), or `1024 B` (W2 4-per-byte LSB->MSB).
pub fn mac_accumulate_tile_64x64(
    act_64: &[u8; 64],
    tile_bytes: &[u8],
    fmt: MacWeightFormat,
    acc: &mut [i64; 64],
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(Some(mac)) = VECTOR_MAC.get()
        && tile_bytes.len() == fmt.tile_bytes()
    {
        // SAFETY: runtime detection selected this kernel and the packed tile has its exact size.
        unsafe { (mac.tile)(act_64, tile_bytes, fmt, acc) };
        return;
    }
    mac_accumulate_tile_scalar(act_64, tile_bytes, fmt, acc);
}

fn mac_accumulate_tile_scalar(
    act_64: &[u8; 64],
    tile_bytes: &[u8],
    fmt: MacWeightFormat,
    acc: &mut [i64; 64],
) {
    debug_assert_eq!(tile_bytes.len(), fmt.tile_bytes());
    match fmt {
        MacWeightFormat::W8 => {
            for (ic, &x_u8) in act_64.iter().enumerate() {
                let x = i64::from(x_u8 as i8);
                if x == 0 {
                    continue;
                }
                let row = &tile_bytes[ic * 64..(ic + 1) * 64];
                for (oc, &w_u8) in row.iter().enumerate() {
                    acc[oc] += x * i64::from(w_u8 as i8);
                }
            }
        }
        MacWeightFormat::W4 => {
            for (ic, &x_u8) in act_64.iter().enumerate() {
                let x = i64::from(x_u8 as i8);
                if x == 0 {
                    continue;
                }
                let row = &tile_bytes[ic * 32..(ic + 1) * 32];
                for (pair, &b) in row.iter().enumerate() {
                    let w_lo = (((b & 0x0f) << 4) as i8) >> 4;
                    let w_hi = ((b & 0xf0) as i8) >> 4;
                    acc[pair * 2] += x * i64::from(w_lo);
                    acc[pair * 2 + 1] += x * i64::from(w_hi);
                }
            }
        }
        MacWeightFormat::W2 => {
            for (ic, &x_u8) in act_64.iter().enumerate() {
                let x = i64::from(x_u8 as i8);
                if x == 0 {
                    continue;
                }
                let row = &tile_bytes[ic * 16..(ic + 1) * 16];
                for (quad, &b) in row.iter().enumerate() {
                    let w0 = (((b & 0x03) << 6) as i8) >> 6;
                    let w1 = ((((b >> 2) & 0x03) << 6) as i8) >> 6;
                    let w2 = ((((b >> 4) & 0x03) << 6) as i8) >> 6;
                    let w3 = ((((b >> 6) & 0x03) << 6) as i8) >> 6;
                    let base = quad * 4;
                    acc[base] += x * i64::from(w0);
                    acc[base + 1] += x * i64::from(w1);
                    acc[base + 2] += x * i64::from(w2);
                    acc[base + 3] += x * i64::from(w3);
                }
            }
        }
    }
}

/// The 64-byte table `MAC_EXEC` reads when `regs[0]` bit 14 is set.
///
/// Byte `16q` carries the shift of the 16-input chunk `q` in its high nibble. The low two bits
/// of every byte shift that input before the multiply. The other bits change nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChunkShifts {
    chunk: [u32; 4],
    input: [u32; 64],
}

impl ChunkShifts {
    pub(crate) fn decode(line: &[u8; 64]) -> Self {
        Self {
            chunk: std::array::from_fn(|q| u32::from(line[16 * q] >> 4)),
            input: line.map(|b| u32::from(b & 3)),
        }
    }
}

/// Accumulate one input plane of a tile under [`ChunkShifts`]: floor each input by its own
/// shift, then floor each 16-input partial dot product by its chunk's shift.
pub(crate) fn mac_accumulate_shifted_64x64(
    act_64: &[u8; 64],
    tile_bytes: &[u8],
    fmt: MacWeightFormat,
    shifts: &ChunkShifts,
    acc: &mut [i64; 64],
) {
    for (q, &shift) in shifts.chunk.iter().enumerate() {
        let mut chunk = [0; 64];
        for i in 16 * q..16 * (q + 1) {
            chunk[i] = ((act_64[i] as i8) >> shifts.input[i]) as u8;
        }
        let mut partial = [0; 64];
        mac_accumulate_tile_64x64(&chunk, tile_bytes, fmt, &mut partial);
        for (sum, dot) in acc.iter_mut().zip(partial) {
            *sum += dot >> shift;
        }
    }
}

/// Reduce a whole A16 tile before saturating the running sum at the signed 30-bit rail.
/// Both high and low planes use signed bytes.
pub fn mac_accumulate_tile_a16_64x64(
    act_128: &[u8; 128],
    tile_bytes: &[u8],
    w_fmt: MacWeightFormat,
    acc: &mut [i64; 64],
) {
    accumulate_tile_a16(act_128, tile_bytes, w_fmt, None, 0, acc);
}

/// [`mac_accumulate_tile_a16_64x64`] with the two input-side shifts. `shifts` applies to each
/// plane on its own; `slot_shift` floors the dot product of the whole tile.
pub(crate) fn accumulate_tile_a16(
    act_128: &[u8; 128],
    tile_bytes: &[u8],
    w_fmt: MacWeightFormat,
    shifts: Option<&ChunkShifts>,
    slot_shift: u32,
    acc: &mut [i64; 64],
) {
    let mut hi = [0; 64];
    let mut lo = [0; 64];
    let planes = act_128.as_chunks::<64>().0;
    for (plane, sum) in planes.iter().zip([&mut hi, &mut lo]) {
        match shifts {
            Some(shifts) => mac_accumulate_shifted_64x64(plane, tile_bytes, w_fmt, shifts, sum),
            None => mac_accumulate_tile_64x64(plane, tile_bytes, w_fmt, sum),
        }
    }
    for lane in 0..64 {
        let dot = (256 * hi[lane] + lo[lane]) >> slot_shift;
        acc[lane] = (acc[lane] + dot).clamp(NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX);
    }
}

/// Apply bias addition and O16 post-MAC requantization (`d_out = +8`, `S8_PLANES_HI_LO`), returning
/// `128 B` planar high-first `[hi_s8[0..64], lo_s8[0..64]]`. The VM evaluates every parameter tile
/// on its 6-bit base and full lane shift; the compiler O16 limits (`base <= 63`, `shift <= 48`)
/// are enforced where tiles are constructed and cached, not here.
pub fn mac_finalize_o16_64(
    acc: &[i64; 64],
    params: &DecodedParamTile64,
    mac_flags: u8,
) -> Result<[u8; 128], String> {
    if !matches!(mac_flags, 0x00 | 0x01) {
        return Err(format!("unsupported O16 MAC_EXEC flags 0x{mac_flags:02x}"));
    }
    let mut out = [0u8; 128];
    for lane in 0..64 {
        let p = params.channels[lane];
        let total = acc[lane] + i64::from(p.bias_i24);
        let mut q = requant_post_mac_o16(total, p);
        if mac_flags == 0x01 {
            q = q.max(0);
        }
        let (hi, lo) = encode_a16_s8s8_lane(q);
        out[lane] = hi as u8;
        out[64 + lane] = lo as u8;
    }
    Ok(out)
}

/// Apply bias addition, post-MAC fixed-point requantization, and fused activation (`fl=0x00/0x01/0x03`)
/// to 64 accumulated channels, returning 64 signed INT8 output bytes.
pub fn mac_finalize_64(
    acc: &[i64; 64],
    params: &DecodedParamTile64,
    mac_flags: u8,
) -> Result<[u8; 64], String> {
    let mut out = [0u8; 64];
    for lane in 0..64 {
        let p = params.channels[lane];
        let total = acc[lane] + i64::from(p.bias_i24);
        let mut q = requant_post_mac(total, p);
        match mac_flags {
            0x00 => {}
            0x01 => q = q.max(0),
            0x03 => {
                if params.inline_lut_enabled {
                    let tables = params
                        .lut_tables
                        .as_ref()
                        .ok_or_else(|| "MAC fl=0x03 inline LUT truncated (< 640 B)".to_string())?;
                    let sel = usize::from(params.lut_sel[lane] & 0x03);
                    q = eval_inline_pwl_lut(q, &tables[sel]);
                } else {
                    return Err(
                        "MAC fl=0x03 requires 640 B 0xFF44 record with byte[496] bit 7 (0x80) set"
                            .to_string(),
                    );
                }
            }
            other => {
                return Err(format!("unsupported MAC_EXEC flags 0x{other:02x}"));
            }
        }
        out[lane] = q as u8;
    }
    Ok(out)
}

/// Pack signed INT2 weights (`[-2, 1]`) into native `0xFF4C` 64x64 W2 layout (`1,024 B/tile`).
pub fn pack_weights_npu40_int2_with_interleave(
    q: &[i8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
) -> Vec<u8> {
    let i8_tiled = pack_weights_npu40_int8(q, oc, ic, kh, kw, bank_interleave_fc);
    let mut out = Vec::with_capacity(i8_tiled.len() / 4);
    for row64 in i8_tiled.as_chunks::<64>().0 {
        for c in 0..16 {
            let w0 = (row64[4 * c] as i8).clamp(-2, 1) as u8 & 0x03;
            let w1 = (row64[4 * c + 1] as i8).clamp(-2, 1) as u8 & 0x03;
            let w2 = (row64[4 * c + 2] as i8).clamp(-2, 1) as u8 & 0x03;
            let w3 = (row64[4 * c + 3] as i8).clamp(-2, 1) as u8 & 0x03;
            out.push(w0 | (w1 << 2) | (w2 << 4) | (w3 << 6));
        }
    }
    out
}

/// Pack signed INT2 weights (`[-2, 1]`) into native `0xFF4C` W2 layout without bank interleave.
pub fn pack_weights_npu40_int2(q: &[i8], oc: usize, ic: usize, kh: usize, kw: usize) -> Vec<u8> {
    pack_weights_npu40_int2_with_interleave(q, oc, ic, kh, kw, false)
}

/// Unpack native `0xFF4C` W2 tiled weights back into `[OC, IC, KH, KW]` signed `i8` in `[-2, 1]`.
pub fn unpack_weights_npu40_int2_with_interleave(
    packed: &[u8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
) -> Vec<i8> {
    let mut i8_tiled = vec![0u8; packed.len() * 4];
    for (row_idx, row16) in packed.as_chunks::<16>().0.iter().enumerate() {
        let base = row_idx * 64;
        for (c, &b) in row16.iter().enumerate() {
            for k in 0..4 {
                let bits = (b >> (2 * k)) & 0x03;
                let signed = ((bits << 6) as i8) >> 6;
                i8_tiled[base + 4 * c + k] = signed as u8;
            }
        }
    }
    unpack_weights_npu40_int8(&i8_tiled, oc, ic, kh, kw, bank_interleave_fc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ff44_negative_exponents_leave_the_product_unshifted() {
        let mut p = PostMacChannelParam {
            bias_i24: 0,
            mult_pos: 0,
            mult_neg: 2,
            shift_lo: 5,
            shift_hi: 5,
            base_shift_hw: 0,
        };
        assert_eq!(requant_post_mac(-9, p), -18);
        p.mult_neg = 1;
        p.shift_lo = 2;
        assert_eq!(requant_post_mac(-65 + 1, p), -64);
        p.base_shift_hw = 7;
        p.shift_lo = 0;
        assert_eq!(requant_post_mac_o16(-128, p), -128);

        // Bias addition crosses zero before sign selection.
        p.bias_i24 = -1754;
        p.mult_neg = 1126;
        p.base_shift_hw = 1;
        p.shift_lo = 1;
        let mut params = decode_param_tile_64(&[0; 512]).unwrap();
        params.channels[5] = p;
        let mut acc = [0; 64];
        acc[5] = 1751;
        let out = mac_finalize_o16_64(&acc, &params, 0).unwrap();
        assert_eq!((out[5] as i8, out[69] as i8), (-13, -50)); // -3378

        p.mult_pos = 14;
        p.base_shift_hw = 6;
        p.shift_lo = 5;
        assert_eq!(requant_post_mac_o16(28631 - 28620, p), 154);
    }

    #[test]
    fn post_mac_shift_wrap_and_rounding() {
        let mut p = PostMacChannelParam {
            bias_i24: 0,
            mult_pos: 1,
            mult_neg: 1,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: 70,
        };
        for (x, expected) in [
            (-128, [-128, -128, -64, -32, -16, -8]),
            (5, [5, 5, 3, 1, 1, 0]),
        ] {
            for (n, y) in expected.into_iter().enumerate() {
                p.shift_lo = n as u8;
                assert_eq!(requant_post_mac(x, p), y);
            }
        }
        p.base_shift_hw = 126;
        for (n, y) in [(8, 0), (9, -128), (10, -64)] {
            p.shift_lo = n;
            assert_eq!(requant_post_mac(-128, p), y);
        }
        for (n, y) in [0, 0, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0]
            .into_iter()
            .enumerate()
        {
            p.shift_lo = n as u8;
            p.mult_neg = 65535;
            assert_eq!(requant_post_mac_o16(-8388608 - 128, p), y);
            p.mult_neg = 1;
            assert_eq!(requant_post_mac_o16(-128, p), 0);
        }
    }

    #[test]
    fn post_mac_overshift_reads_the_signed_product_guard() {
        let mut p = PostMacChannelParam {
            bias_i24: -4194304,
            mult_pos: 1,
            mult_neg: 32768,
            shift_lo: 2,
            shift_hi: 2,
            base_shift_hw: 126,
        };
        for (x, expected) in [(-1, 0), (0, -1), (1, -1)] {
            assert_eq!(requant_post_mac_o16(i64::from(p.bias_i24) + x, p), expected);
        }
        p.mult_pos = 65535;
        assert_eq!(requant_post_mac_o16(8388607, p), 0);

        p.mult_neg = 65535;
        for (x, expected) in [(-128, [0, -1, 0]), (-65, [0, -1, 0]), (-5, [-1, 0, 0])] {
            for (n, y) in expected.into_iter().enumerate() {
                p.shift_lo = n as u8;
                assert_eq!(requant_post_mac(-8388608 + 2 * x, p), y);
            }
        }
    }

    #[test]
    fn o16_division_rounds_ties_up_and_clamps() {
        assert_eq!(rounded_div_o16(-3, 2), -1);
        assert_eq!(rounded_div_o16(-5, 4), -1);
        assert_eq!(rounded_div_o16(-7, 4), -2);
        assert_eq!(rounded_div_o16(6, 4), 2);
        assert_eq!(rounded_div_o16(-5, 3), -2);
        assert_eq!(rounded_div_o16(-4, 3), -1);
        assert_eq!(rounded_div_o16(i128::MIN, 1), -32_768);
        assert_eq!(rounded_div_o16(i128::MAX, 1), 32_639);
        assert_eq!(rounded_div_o16(i128::MAX, 1i128 << 126), 2);
    }

    /// The VM and the cached evaluator read the same 6-bit base for paired O8 tiles: raw base
    /// `0x40` (bit 6 set), nibble 0, multiplier 32,768 and accumulator 1 give 127 in both.
    #[test]
    fn paired_o8_base_reads_six_bits_in_vm_and_cache() {
        let mut tile = vec![0u8; 512];
        tile[192] = 0x00;
        tile[256] = 0x80;
        tile[320] = 0x00;
        tile[384] = 0x80;
        tile[496] = 0x40;
        let vm = decode_param_tile_64(&tile).expect("decode");
        assert_eq!(vm.channels[0].base_shift_hw, 0);
        assert_eq!(vm.raw_b496, 0x40);
        let cache = n40c_quant::decode_post_mac_params(&tile, 64)[0];
        let vm_q = requant_post_mac(1, vm.channels[0]);
        let cache_q = requant_post_mac_with_legacy(1, cache, 0, true);
        assert_eq!((vm_q, cache_q), (127, 127));
        // The VM evaluates an O16 tile with bit 6 set on its 6-bit base;
        // the compiler and cached evaluator reject bit 6 set.
        let acc = [0i64; 64];
        assert!(mac_finalize_o16_64(&acc, &vm, 0).is_ok());
        assert!(n40c_quant::check_o16_param_tile(&tile).is_err());
    }

    /// A tile with the LUT bit set but only 512 bytes available (the end of Param SRAM) still
    /// decodes: O16 and the O8 activations that do not read the LUT evaluate it, and only an O8
    /// `fl=0x03` finalize reports the missing LUT.
    #[test]
    fn lut_bit_without_lut_bytes_fails_only_where_the_lut_is_read() {
        let mut tile = vec![0u8; 512];
        tile[192] = 1;
        tile[320] = 1;
        tile[496] = 0x80 | 20;
        let p = decode_param_tile_64(&tile).expect("decode");
        assert!(p.inline_lut_enabled && p.lut_tables.is_none());
        assert_eq!(p.channels[0].base_shift_hw, 20);
        let acc = [100i64; 64];
        assert!(mac_finalize_o16_64(&acc, &p, 0).is_ok());
        assert!(mac_finalize_64(&acc, &p, 0x00).is_ok());
        assert!(mac_finalize_64(&acc, &p, 0x03).is_err());
        tile.extend_from_slice(&[0u8; 128]);
        assert!(
            decode_param_tile_64(&tile)
                .expect("decode")
                .lut_tables
                .is_some()
        );
    }

    /// The hardware shifts right only: a lane exponent below 0 applies no scale, in the O8 VM, the
    /// cached O8 path and O16 alike, so the product passes through to the clamp.
    #[test]
    fn negative_lane_exponents_apply_no_scale() {
        let p = |base: u8| PostMacChannelParam {
            bias_i24: 0,
            mult_pos: 3,
            mult_neg: 3,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: base,
        };
        // O8: exp = base - 7 = -3.
        assert_eq!(requant_post_mac(5, p(4)), 15);
        assert_eq!(requant_post_mac(-5, p(4)), -15);
        assert_eq!(requant_post_mac(100, p(4)), 127);
        // Cached O8, paired file: 16 + (base - 23) = -3.
        assert_eq!(requant_post_mac_with_legacy(5, p(4), 0, true), 15);
        // O16: exp = base - 15 = -3.
        let o16 = |base| PostMacChannelParam {
            base_shift_hw: base,
            ..p(0)
        };
        assert_eq!(requant_post_mac_o16(5, o16(12)), 15);
        assert_eq!(requant_post_mac_o16(20_000, o16(12)), NPU40_A16_MAX);
    }

    #[test]
    fn o16_post_mac_rounds_ties_up_and_clamps() {
        let p = PostMacChannelParam {
            bias_i24: 0,
            mult_pos: 1,
            mult_neg: 1,
            shift_hi: 0,
            shift_lo: 0,
            base_shift_hw: (NPU40_POST_MAC_HW_Q7_OFFSET + NPU40_O16_SHIFT_DELTA + 2) as u8,
        };
        assert_eq!(requant_post_mac_o16(-6, p), -1);
        assert_eq!(requant_post_mac_o16(-7, p), -2);
        assert_eq!(requant_post_mac_o16(6, p), 2);
        assert_eq!(requant_post_mac_o16(-131_076, p), -32_768);
        assert_eq!(requant_post_mac_o16(130_560, p), 32_639);
    }

    #[test]
    fn inline_pwl_lut_matches_reference_exact() {
        let mut tables = [[(0i16, 0i8); 16]; 4];
        for tbl in &mut tables {
            for (idx, slot) in tbl.iter_mut().enumerate() {
                if idx < 8 {
                    *slot = ((idx as i16) * 64, 16);
                } else {
                    let s = idx as i16 - 16;
                    *slot = (-32 * s, -8);
                }
            }
        }
        for x in -32i8..=31 {
            let expected = if x >= 0 {
                x
            } else {
                ((-i32::from(x) + 1) / 2) as i8
            };
            assert_eq!(eval_inline_pwl_lut(x, &tables[0]), expected, "x={x}");
        }
    }

    #[test]
    fn w2_pack_unpack_and_mac_tile_exact() {
        let mut w = vec![0i8; 64 * 64];
        let codes = [-2i8, -1, 0, 1];
        for oc in 0..64 {
            for ic in 0..64 {
                w[oc * 64 + ic] = codes[(oc * 7 + ic * 11 + (oc ^ ic)) % 4];
            }
        }
        let packed = pack_weights_npu40_int2(&w, 64, 64, 1, 1);
        assert_eq!(packed.len(), 1024);
        assert_eq!(
            unpack_weights_npu40_int2_with_interleave(&packed, 64, 64, 1, 1, false),
            w
        );

        let mut x = [0u8; 64];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = (((i as i32 * 13 + 7) % 61) - 30) as i8 as u8;
        }
        let mut acc = [0i64; 64];
        mac_accumulate_tile_64x64(&x, &packed, MacWeightFormat::W2, &mut acc);
        for oc in 0..64 {
            let mut ref_acc = 0i64;
            for ic in 0..64 {
                ref_acc += i64::from(x[ic] as i8) * i64::from(w[oc * 64 + ic]);
            }
            assert_eq!(acc[oc], ref_acc, "oc={oc}");
        }
    }

    #[test]
    fn packed_formats_mask_bit13_and_exclude_resident_mode() {
        assert_eq!(
            MacWeightFormat::decode_reg6(0x2000),
            Some((MacWeightFormat::W8, 0))
        );
        assert_eq!(
            MacWeightFormat::decode_reg6(0x6000),
            Some((MacWeightFormat::W4, 0))
        );
        assert_eq!(
            MacWeightFormat::decode_reg6((0x0002_0000 << 12) | 0x8000),
            Some((MacWeightFormat::W2, 0x0002_0000))
        );
        assert_eq!(MacWeightFormat::decode_reg6(0xC000), None);
        assert_eq!(MacWeightFormat::decode_reg6(0xe000), None);
        assert_eq!(
            MacWeightFormat::decode_reg6(0xa000),
            Some((MacWeightFormat::W2, 0))
        );
    }

    #[test]
    fn resident_weight_tags_reach_only_the_selected_lanes() {
        for line in 96..128 {
            let mut rows = [[0; 64]; 32];
            rows[line - 96][5] = 0x82;
            for ic in 0..64 {
                let mut x = [0; 64];
                x[ic] = 4;
                let mut acc = [0; 64];
                accumulate_resident_weights(&x, &rows, &mut acc);
                let weight = match (line, ic) {
                    (l, i) if l == i + 64 => -126,
                    (125, 0..32) if ic % 4 == 1 => -2,
                    (126, 0..32) if ic % 4 == 2 => -2,
                    (127, 0..32) if matches!(ic % 4, 0 | 3) => -2,
                    _ => 0,
                };
                assert_eq!(acc[5], 4 * weight, "line {line}, IC {ic}");
            }
        }
    }

    #[test]
    fn resident_mode_aliases_signed_low_fields() {
        let mut rows = [[0; 64]; 32];
        rows[29][0] = 0x83;
        rows[30][0] = 0x12;
        rows[31][0] = 0x45;
        for (ic, weight) in [
            (0, 1),
            (1, -1),
            (2, -2),
            (31, 1),
            (61, -125),
            (62, 18),
            (63, 69),
        ] {
            let mut act = [0; 64];
            act[ic] = (-3i8) as u8;
            let mut acc = [0; 64];
            accumulate_resident_weights(&act, &rows, &mut acc);
            assert_eq!(acc[0], -3 * weight);
            assert_eq!(acc[1..], [0; 63]);
        }
    }

    #[test]
    fn rounded_div_i8_half_up_signed_ties() {
        // O8 post-MAC rounds exact halves toward +inf: [-1, -3, 1, 3] / 2 -> [0, -1, 1, 2].
        let got: Vec<i8> = [-1i128, -3, 1, 3]
            .into_iter()
            .map(|n| rounded_div_i8_half_up(n, 2))
            .collect();
        assert_eq!(got, vec![0, -1, 1, 2]);
        assert_eq!(rounded_div_i8_half_up(-255, 2), -127);
        assert_eq!(rounded_div_i8_half_up(-257, 2), -128);
        assert_eq!(rounded_div_i8_half_up(-999, 2), -128);
        assert_eq!(rounded_div_i8_half_up(253, 2), 127);
        assert_eq!(rounded_div_i8_half_up(999, 2), 127);
    }
}
