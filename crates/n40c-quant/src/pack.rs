// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! PCIe NPU card native weight packing (`0xFF4C`), post-MAC parameters (`0xFF44`), and LUTs (`0xFF48`).

use crate::math::PortableMath;
use n40c_ir::FusedAct;

pub const NPU40_TILE_OC: usize = 64;
pub const NPU40_TILE_IC: usize = 64;
/// Rev2 offset of `base_shift_hw` inside a 512-byte `0xFF44` post-MAC parameter tile.
pub const NPU40_POST_MAC_BASE_SHIFT_OFF: usize = 511;

#[inline]
pub fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// Even K blocks precede odd ones within each (possibly partial) 32-block super-tile.
#[inline]
fn packed_ic_block(ib: usize, blocks: usize, interleave: bool) -> usize {
    if !interleave {
        return ib;
    }
    let base = ib / 32 * 32;
    let half = (blocks - base).min(32).div_ceil(2);
    base + (ib - base) / 2 + (ib % 2) * half
}

/// Pack INT8 weights `[OC, IC, KH, KW]` into PCIe NPU card native `0xFF4C` 64x64 tiled layout:
/// `[OC/64, IC/64, KH, KW, 64_ic, 64_oc]`.
///
/// When `bank_interleave_fc` is true and `KH == 1 && KW == 1 && ic_blocks >= 2`, applies
/// 2-way even/odd `ic_blk` bank interleaving (`[0, 2, 4, ..., 1, 3, 5, ...]`) per
/// up-to-32-block (2048-IC) super-tile so Pass 1 reads Bank A (even K-tiles) and Pass 2 reads
/// Bank B (odd K-tiles).
fn pack_weights_npu40_int8_impl(
    q: &[i8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
    bit_reverse: bool,
) -> Vec<u8> {
    let oc_blocks = oc.div_ceil(NPU40_TILE_OC);
    let ic_blocks = ic.div_ceil(NPU40_TILE_IC);
    let oc_pad = oc_blocks * NPU40_TILE_OC;
    let ic_pad = ic_blocks * NPU40_TILE_IC;
    let total = oc_pad * ic_pad * kh * kw;
    let mut out = vec![0u8; total];

    let use_interleave = bank_interleave_fc && kh == 1 && kw == 1 && ic_blocks >= 2;

    for ob in 0..oc_blocks {
        for ib in 0..ic_blocks {
            let dst_ib = packed_ic_block(ib, ic_blocks, use_interleave);

            for h in 0..kh {
                for w in 0..kw {
                    let tile_base = (((ob * ic_blocks + dst_ib) * kh + h) * kw + w)
                        * (NPU40_TILE_IC * NPU40_TILE_OC);
                    for ii in 0..NPU40_TILE_IC {
                        let ic_idx = ib * NPU40_TILE_IC + ii;
                        if ic_idx >= ic {
                            continue;
                        }
                        let row_base = tile_base + ii * NPU40_TILE_OC;
                        for oo in 0..NPU40_TILE_OC {
                            let oc_idx = ob * NPU40_TILE_OC + oo;
                            if oc_idx >= oc {
                                continue;
                            }
                            let src_idx = ((oc_idx * ic + ic_idx) * kh + h) * kw + w;
                            let byte = q[src_idx] as u8;
                            out[row_base + oo] = if bit_reverse {
                                byte.reverse_bits()
                            } else {
                                byte
                            };
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn pack_weights_npu40_int8(
    q: &[i8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
) -> Vec<u8> {
    pack_weights_npu40_int8_impl(q, oc, ic, kh, kw, bank_interleave_fc, true)
}

fn unpack_weights_npu40_int8_impl(
    packed: &[u8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
    bit_reverse: bool,
) -> Vec<i8> {
    let oc_blocks = oc.div_ceil(NPU40_TILE_OC);
    let ic_blocks = ic.div_ceil(NPU40_TILE_IC);
    let use_interleave = bank_interleave_fc && kh == 1 && kw == 1 && ic_blocks >= 2;
    let mut out = vec![0i8; oc * ic * kh * kw];

    for ob in 0..oc_blocks {
        for ib in 0..ic_blocks {
            let dst_ib = packed_ic_block(ib, ic_blocks, use_interleave);
            for h in 0..kh {
                for w in 0..kw {
                    let tile_base = (((ob * ic_blocks + dst_ib) * kh + h) * kw + w)
                        * (NPU40_TILE_IC * NPU40_TILE_OC);
                    for ii in 0..NPU40_TILE_IC {
                        let ic_idx = ib * NPU40_TILE_IC + ii;
                        if ic_idx >= ic {
                            continue;
                        }
                        let row_base = tile_base + ii * NPU40_TILE_OC;
                        for oo in 0..NPU40_TILE_OC {
                            let oc_idx = ob * NPU40_TILE_OC + oo;
                            if oc_idx >= oc {
                                continue;
                            }
                            let dst_idx = ((oc_idx * ic + ic_idx) * kh + h) * kw + w;
                            let byte = packed[row_base + oo];
                            out[dst_idx] = if bit_reverse {
                                byte.reverse_bits() as i8
                            } else {
                                byte as i8
                            };
                        }
                    }
                }
            }
        }
    }
    out
}

/// Unpack PCIe NPU card `0xFF4C` rev2 INT8 packed weights back into `[OC, IC, KH, KW]`.
pub fn unpack_weights_npu40_int8(
    packed: &[u8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
) -> Vec<i8> {
    unpack_weights_npu40_int8_impl(packed, oc, ic, kh, kw, bank_interleave_fc, true)
}

/// Pack signed INT4 weights (`[-8, 7]`) into the native `0xFF4C` 64x64 W4 layout (`2048` bytes/tile).
///
/// Within each `ic` row (`0..64`), adjacent output channel pairs pack into `byte[ic * 32 + c]`
/// (`c = 0..32`) with `oc = 2*c` in the low nibble `[3:0]` and `oc = 2*c + 1` in the high nibble
/// `[7:4]` (signed 4-bit two's complement `-8..=7`).
pub fn pack_weights_npu40_int4_with_interleave(
    q: &[i8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
) -> Vec<u8> {
    if kh == 1 && kw == 1 {
        if oc == 0 || ic == 0 {
            return Vec::new();
        }
        let blocks = ic.div_ceil(NPU40_TILE_IC);
        let stride = NPU40_TILE_OC / 2;
        let tile_bytes = NPU40_TILE_IC * stride;
        let mut out = vec![0; oc.div_ceil(NPU40_TILE_OC) * blocks * tile_bytes];
        // Each adjacent pair of output rows supplies one byte per input channel.
        // Leave the missing lanes of the last tile zero.
        for (src, dst) in q[..oc * ic]
            .chunks(NPU40_TILE_OC * ic)
            .zip(out.chunks_exact_mut(blocks * tile_bytes))
        {
            for ib in 0..blocks {
                let tile = packed_ic_block(ib, blocks, bank_interleave_fc);
                let bytes = &mut dst[tile * tile_bytes..][..tile_bytes];
                let start = ib * NPU40_TILE_IC;
                let width = (ic - start).min(NPU40_TILE_IC);
                for (pair, rows) in src.chunks(2 * ic).enumerate() {
                    let (lo, hi) = rows.split_at(ic);
                    for j in 0..width {
                        let a = lo[start + j].clamp(-8, 7) as u8;
                        let b = hi.get(start + j).copied().unwrap_or(0).clamp(-8, 7) as u8;
                        bytes[j * stride + pair] = ((a & 15) | (b << 4)).reverse_bits();
                    }
                }
            }
        }
        return out;
    }
    let i8_tiled = pack_weights_npu40_int8_impl(q, oc, ic, kh, kw, bank_interleave_fc, false);
    let mut out = Vec::with_capacity(i8_tiled.len() / 2);
    for row64 in i8_tiled.as_chunks::<64>().0 {
        for c in 0..32 {
            let lo = (row64[2 * c] as i8).clamp(-8, 7) as u8 & 0x0f;
            let hi = (row64[2 * c + 1] as i8).clamp(-8, 7) as u8 & 0x0f;
            out.push((lo | (hi << 4)).reverse_bits());
        }
    }
    out
}

/// Pack signed INT4 weights (`[-8, 7]`) into PCIe NPU card native `0xFF4C` W4 layout without bank interleave.
pub fn pack_weights_npu40_int4(q: &[i8], oc: usize, ic: usize, kh: usize, kw: usize) -> Vec<u8> {
    pack_weights_npu40_int4_with_interleave(q, oc, ic, kh, kw, false)
}

/// Unpack PCIe NPU card `0xFF4C` W4 tiled weights back into `[OC, IC, KH, KW]` signed `i8` in `[-8, 7]`.
pub fn unpack_weights_npu40_int4_with_interleave(
    packed: &[u8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
) -> Vec<i8> {
    let mut i8_tiled = vec![0u8; packed.len() * 2];
    for (row_idx, row32) in packed.as_chunks::<32>().0.iter().enumerate() {
        let base = row_idx * 64;
        for c in 0..32 {
            let b = row32[c].reverse_bits();
            let lo = ((b & 0x0f) << 4) as i8 >> 4;
            let hi = (b & 0xf0) as i8 >> 4;
            i8_tiled[base + 2 * c] = lo as u8;
            i8_tiled[base + 2 * c + 1] = hi as u8;
        }
    }
    unpack_weights_npu40_int8_impl(&i8_tiled, oc, ic, kh, kw, bank_interleave_fc, false)
}

/// Unpack INT4 tiled weights back into `[OC, IC, KH, KW]` signed `i8` values in `[-8, 7]`.
pub fn unpack_weights_npu40_int4(
    packed: &[u8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
) -> Vec<i8> {
    unpack_weights_npu40_int4_with_interleave(packed, oc, ic, kh, kw, false)
}

/// Pack signed INT2 weights (`[-2, 1]`) into the native `0xFF4C` 64x64 W2 layout (`1024` bytes/tile).
///
/// For the native W2 encoding (`regs[6] = 0x8000`), within each `ic` row (`0..64`), 4 consecutive
/// output channels pack into `byte[ic * 16 + c]` (`c = 0..16`) from LSB to MSB in 2-bit two's
/// complement (`0b00=0, 0b01=+1, 0b10=-2, 0b11=-1`).
pub fn pack_weights_npu40_int2_with_interleave(
    q: &[i8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    bank_interleave_fc: bool,
) -> Vec<u8> {
    if kh == 1 && kw == 1 {
        if oc == 0 || ic == 0 {
            return Vec::new();
        }
        let blocks = ic.div_ceil(NPU40_TILE_IC);
        let stride = NPU40_TILE_OC / 4;
        let tile_bytes = NPU40_TILE_IC * stride;
        let mut out = vec![0; oc.div_ceil(NPU40_TILE_OC) * blocks * tile_bytes];
        // Four adjacent output rows supply each byte. The last group may have missing rows.
        for (src, dst) in q[..oc * ic]
            .chunks(NPU40_TILE_OC * ic)
            .zip(out.chunks_exact_mut(blocks * tile_bytes))
        {
            for ib in 0..blocks {
                let tile = packed_ic_block(ib, blocks, bank_interleave_fc);
                let bytes = &mut dst[tile * tile_bytes..][..tile_bytes];
                let start = ib * NPU40_TILE_IC;
                let width = (ic - start).min(NPU40_TILE_IC);
                for (group, rows) in src.chunks(4 * ic).enumerate() {
                    for j in 0..width {
                        let [a, b, c, d] = std::array::from_fn(|lane| {
                            let code = rows.get(lane * ic + start + j).copied().unwrap_or(0);
                            code.clamp(-2, 1) as u8 & 3
                        });
                        bytes[j * stride + group] =
                            (a | (b << 2) | (c << 4) | (d << 6)).reverse_bits();
                    }
                }
            }
        }
        return out;
    }
    let i8_tiled = pack_weights_npu40_int8_impl(q, oc, ic, kh, kw, bank_interleave_fc, false);
    let mut out = Vec::with_capacity(i8_tiled.len() / 4);
    for row64 in i8_tiled.as_chunks::<64>().0 {
        for c in 0..16 {
            let w0 = (row64[4 * c] as i8).clamp(-2, 1) as u8 & 0x03;
            let w1 = (row64[4 * c + 1] as i8).clamp(-2, 1) as u8 & 0x03;
            let w2 = (row64[4 * c + 2] as i8).clamp(-2, 1) as u8 & 0x03;
            let w3 = (row64[4 * c + 3] as i8).clamp(-2, 1) as u8 & 0x03;
            out.push((w0 | (w1 << 2) | (w2 << 4) | (w3 << 6)).reverse_bits());
        }
    }
    out
}

/// Pack signed INT2 weights (`[-2, 1]`) into PCIe NPU card native `0xFF4C` W2 layout without bank interleave.
pub fn pack_weights_npu40_int2(q: &[i8], oc: usize, ic: usize, kh: usize, kw: usize) -> Vec<u8> {
    pack_weights_npu40_int2_with_interleave(q, oc, ic, kh, kw, false)
}

/// Unpack PCIe NPU card `0xFF4C` W2 tiled weights back into `[OC, IC, KH, KW]` signed `i8` in `[-2, 1]`.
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
        for c in 0..16 {
            let b = row16[c].reverse_bits();
            for k in 0..4 {
                let bits = (b >> (2 * k)) & 0x03;
                let signed = ((bits << 6) as i8) >> 6;
                i8_tiled[base + 4 * c + k] = signed as u8;
            }
        }
    }
    unpack_weights_npu40_int8_impl(&i8_tiled, oc, ic, kh, kw, bank_interleave_fc, false)
}

/// Unpack INT2 tiled weights back into `[OC, IC, KH, KW]` signed `i8` values in `[-2, 1]`.
pub fn unpack_weights_npu40_int2(
    packed: &[u8],
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
) -> Vec<i8> {
    unpack_weights_npu40_int2_with_interleave(packed, oc, ic, kh, kw, false)
}

/// Encode a 640-byte (10-line) `0xFF44` post-MAC parameter record with an inline 128-byte
/// piecewise-linear activation LUT (`MAC_EXEC fl=0x03`).
///
/// Layout:
/// - Lines `0..7` (512B): standard post-MAC bias/mult/shift header, with:
///   - `byte[480..496]` (16B): per-channel 2-bit LUT table selector (`0..3`) for 64 channels.
///   - `byte[496]`: `0x80 | base_shift_hw` (bit 7 enables the inline activation LUT).
/// - Lines `8..9` (128B): 4 tables of 16 signed 16-bit entries `(y0_q2 << 6) | (slope & 0x3f)`,
///   indexed by `idx = ((x_i8 as u8) >> 4) & 0xf` (`0..7` positive, `8..15` negative).
#[allow(clippy::too_many_arguments)]
pub fn encode_post_mac_params_with_lut_64(
    bias_i24: &[i32; 64],
    mult_pos: &[u16; 64],
    mult_neg: &[u16; 64],
    shift_nibs: &[u8; 64],
    base_shift_hw: u8,
    lut_sel: &[u8; 64],
    tables: &[[(i16, i8); 16]; 4],
) -> Vec<u8> {
    let mut rec = encode_post_mac_params_direct(
        bias_i24,
        mult_pos,
        mult_neg,
        shift_nibs,
        base_shift_hw | 0x80,
    );
    // Pack 64 x 2-bit LUT selectors into Stripe-7 bytes 32..48 (offsets 480..496)
    for (byte_idx, sel_chunk) in lut_sel.as_chunks::<4>().0.iter().enumerate() {
        rec[480 + byte_idx] = (sel_chunk[0] & 0x03)
            | ((sel_chunk[1] & 0x03) << 2)
            | ((sel_chunk[2] & 0x03) << 4)
            | ((sel_chunk[3] & 0x03) << 6);
    }
    // Append lines +8..+9 (128B = 4 tables x 16 entries x 2B)
    rec.reserve(128);
    for tbl in tables {
        for &(y0_q2, slope) in tbl {
            let y_field = ((y0_q2.clamp(-512, 511) as i32) << 6) as u16;
            let s_field = (slope.clamp(-32, 31) as u8 & 0x3f) as u16;
            let entry = (y_field & !0x003fu16) | s_field;
            rec.extend_from_slice(&entry.to_le_bytes());
        }
    }
    debug_assert_eq!(rec.len(), 640);
    rec
}

/// INT8 multiplier-one depthwise records inside `0xFF48`. Each 64-channel record starts with
/// 512 bytes of post-MAC parameters, optionally followed by a 128-byte SiLU coefficient reserve,
/// then `KH * KW` tap-major rows of 64 signed weight bytes.
#[derive(Clone, Copy, Debug)]
pub struct DepthwiseLayout {
    taps: usize,
    header: usize,
}

impl DepthwiseLayout {
    pub fn new(kh: usize, kw: usize, act: FusedAct) -> Option<Self> {
        let header = match (kh, kw, act) {
            (3, 3, FusedAct::Clip { min: 0., max: 6. }) => 512,
            (3, 3, FusedAct::Silu) | (5, 5, FusedAct::Silu) => 640,
            _ => return None,
        };
        Some(Self {
            taps: kh * kw,
            header,
        })
    }

    fn stride(self) -> usize {
        self.header + 64 * self.taps
    }

    pub fn append(self, dst: &mut Vec<u8>, w: &[i8], params: &[u8]) {
        let channels = w.len() / self.taps;
        assert_eq!(w.len(), channels * self.taps);
        assert_eq!(params.len(), channels.div_ceil(64) * 512);
        for (b, stripes) in params.as_chunks::<512>().0.iter().enumerate() {
            let base = dst.len();
            dst.extend_from_slice(stripes);
            dst.resize(base + self.stride(), 0);
            for lane in 0..64.min(channels - 64 * b) {
                for k in 0..self.taps {
                    dst[base + self.header + k * 64 + lane] =
                        w[(64 * b + lane) * self.taps + k] as u8;
                }
            }
        }
    }

    pub fn unpack(self, src: &[u8], channels: usize) -> Option<(Vec<i8>, Vec<u8>)> {
        let blocks = channels.div_ceil(64);
        let src = src.get(..blocks.checked_mul(self.stride())?)?;
        let mut w = vec![0; channels * self.taps];
        let mut params = Vec::with_capacity(blocks * 512);
        for (b, block) in src.chunks_exact(self.stride()).enumerate() {
            params.extend_from_slice(&block[..512]);
            for lane in 0..64.min(channels - 64 * b) {
                for k in 0..self.taps {
                    w[(64 * b + lane) * self.taps + k] = block[self.header + k * 64 + lane] as i8;
                }
            }
        }
        Some((w, params))
    }
}

/// Constant hardware right-shift bias stored in `0xFF44` Stripe-7 `byte[496]`:
/// `eff_scale = mult_u16 * 2^-(byte[496] + nib - 7) = (mult_u16 / 65536) * 2^-(byte[496] + nib - 23)`.
pub const NPU40_POST_MAC_SHIFT_OFFSET: i32 = 23;
pub const NPU40_POST_MAC_HW_Q7_OFFSET: i32 = 7;

/// Decoded per-channel PCIe NPU card `0xFF44` post-MAC parameter entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostMacChannelParam {
    /// 24-bit signed accumulator bias.
    pub bias_i24: i32,
    /// Normalized Q0.16 positive multiplier (`[32768..65535]`, or `0` if zero scale).
    pub mult_pos: u16,
    /// Normalized Q0.16 negative multiplier.
    pub mult_neg: u16,
    /// Per-channel shift nibble `0..=15` packed in Stripe 7 (`bytes[448 + lane/2]`).
    pub shift_lo: u8,
    /// Legacy simulator negative shift (equals `shift_lo` for hardware paired-nibble stripes).
    pub shift_hi: u8,
    /// Per-64-OC-tile hardware `base_shift` stored at `bytes[496]`.
    pub base_shift_hw: u8,
}

impl PostMacChannelParam {
    /// Effective multiplier `mult_pos * 2^-(base_shift_hw + shift_lo - 7)`.
    #[inline]
    pub fn eff_scale_pos(self) -> f64 {
        let exp =
            i32::from(self.base_shift_hw) + i32::from(self.shift_lo) - NPU40_POST_MAC_HW_Q7_OFFSET;
        f64::from(self.mult_pos) * 2.0f64.powi(-exp)
    }

    /// Shift `sh` in `eff_scale = (mult_pos / 65536.0) * 2^-sh`.
    #[inline]
    pub fn total_q16_shift(self) -> i32 {
        (i32::from(self.base_shift_hw) - NPU40_POST_MAC_SHIFT_OFFSET) + i32::from(self.shift_lo)
    }
}

/// Decompose a positive float `eff_scale` into `(mult_q16 in [32768..65535], total_shift)`
/// such that `eff_scale ≈ (mult_q16 / 65536.0) * 2^(-total_shift)`.
fn decompose_multiplier(eff_scale: f64) -> (u16, i32) {
    if eff_scale <= 0.0 || !eff_scale.is_finite() {
        return (0, 0);
    }
    let mut m = eff_scale;
    let mut sh: i32 = 0;
    while m < 0.5 && sh < 60 {
        m *= 2.0;
        sh += 1;
    }
    while m >= 1.0 && sh > -30 {
        m *= 0.5;
        sh -= 1;
    }
    let q = (m * 65536.0).round().clamp(32768.0, 65535.0) as u16;
    (q, sh)
}

/// Encode explicit integer post-MAC parameters directly into PCIe NPU card `0xFF44` 512-byte tiles.
///
/// Stripe 7 layout:
/// - `bytes[448 + lane/2]`: even lane `2k` in low nibble `[3:0]`, odd lane `2k+1` in high nibble `[7:4]`
/// - `bytes[480..496]`: zero
/// - `bytes[496]`: per-tile hardware `base_shift_hw` (`eff_scale = mult * 2^-(base_shift_hw + nib - 7)`)
/// - `bytes[497..512]`: zero
pub fn encode_post_mac_params_direct(
    bias_i24: &[i32],
    mult_pos: &[u16],
    mult_neg: &[u16],
    shift_nibs: &[u8],
    base_shift_hw: u8,
) -> Vec<u8> {
    let oc = mult_pos.len();
    let blocks = oc.div_ceil(NPU40_TILE_OC);
    let mut out = vec![0u8; blocks * 512];
    for blk in 0..blocks {
        let base = blk * 512;
        for lane in 0..NPU40_TILE_OC {
            let c = blk * NPU40_TILE_OC + lane;
            if c >= oc {
                continue;
            }
            let b = bias_i24.get(c).copied().unwrap_or(0);
            let mp = mult_pos[c];
            let mn = mult_neg.get(c).copied().unwrap_or(mp);
            let nib = shift_nibs.get(c).copied().unwrap_or(0) & 0x0f;

            out[base + lane] = (b & 0xff) as u8;
            out[base + 64 + lane] = ((b >> 8) & 0xff) as u8;
            out[base + 128 + lane] = ((b >> 16) & 0xff) as u8;
            out[base + 192 + lane] = (mp & 0xff) as u8;
            out[base + 256 + lane] = (mp >> 8) as u8;
            out[base + 320 + lane] = (mn & 0xff) as u8;
            out[base + 384 + lane] = (mn >> 8) as u8;
            if lane % 2 == 0 {
                out[base + 448 + lane / 2] |= nib << 4;
            } else {
                out[base + 448 + lane / 2] |= nib;
            }
        }
        out[base + NPU40_POST_MAC_BASE_SHIFT_OFF] = base_shift_hw;
    }
    out
}

/// Encode per-channel post-MAC parameters supporting either one shared output scale or
/// per-output-channel terminal scales (e.g., YOLOv8 detection heads).
pub fn encode_mac_scales(
    bias_fp32: &[f32],
    in_scale: f32,
    w_scales: &[f32],
    outputs: &[f32],
    neg_slope: f32,
) -> (Vec<u8>, i32) {
    assert!(outputs.len() == 1 || outputs.len() == w_scales.len());
    let oc = w_scales.len();
    let mut raw_mults = Vec::with_capacity(oc);
    let mut raw_shifts = Vec::with_capacity(oc);
    let mut raw_biases = Vec::with_capacity(oc);

    for (c, &ws) in w_scales.iter().enumerate() {
        let acc_scale = f64::from(in_scale) * f64::from(ws);
        let out_scale = if outputs.len() == 1 {
            outputs[0]
        } else {
            outputs[c]
        };
        let eff = acc_scale / f64::from(out_scale).max(1e-12);
        let (m, sh) = decompose_multiplier(eff);
        let b = if acc_scale > 1e-12 {
            (f64::from(bias_fp32.get(c).copied().unwrap_or(0.0)) / acc_scale)
                .round()
                .clamp(-8_388_608.0, 8_388_607.0) as i32
        } else {
            0
        };
        raw_mults.push(m);
        raw_shifts.push(sh);
        raw_biases.push(b);
    }

    let global_base_shift = raw_shifts
        .iter()
        .copied()
        .min()
        .unwrap_or(0)
        .max(-NPU40_POST_MAC_SHIFT_OFFSET);
    let blocks = oc.div_ceil(NPU40_TILE_OC);
    let mut out = vec![0u8; blocks * 512];

    for blk in 0..blocks {
        let base = blk * 512;
        let c_start = blk * NPU40_TILE_OC;
        let c_end = (c_start + NPU40_TILE_OC).min(oc);
        let blk_min_sh = raw_shifts[c_start..c_end]
            .iter()
            .copied()
            .min()
            .unwrap_or(0)
            .max(-NPU40_POST_MAC_SHIFT_OFFSET);
        let base_shift_hw = (blk_min_sh + NPU40_POST_MAC_SHIFT_OFFSET).clamp(0, 255) as u8;

        for lane in 0..NPU40_TILE_OC {
            let c = c_start + lane;
            if c >= oc {
                continue;
            }
            let b = raw_biases[c];
            let shift = (raw_shifts[c] - blk_min_sh).clamp(0, 15);
            // Preserve effective scale when relative shift exceeds 4-bit nibble range.
            let m = f64::from(raw_mults[c]) * 2f64.powi(blk_min_sh + shift - raw_shifts[c]);
            let m_pos = m.round().clamp(0.0, 65535.0) as u16;
            let m_neg = (m * f64::from(neg_slope.abs())).round().clamp(0.0, 65535.0) as u16;
            let nib = shift as u8;

            // 8 x 64-byte channel-planar stripes:
            out[base + lane] = (b & 0xff) as u8;
            out[base + 64 + lane] = ((b >> 8) & 0xff) as u8;
            out[base + 128 + lane] = ((b >> 16) & 0xff) as u8;
            out[base + 192 + lane] = (m_pos & 0xff) as u8;
            out[base + 256 + lane] = (m_pos >> 8) as u8;
            out[base + 320 + lane] = (m_neg & 0xff) as u8;
            out[base + 384 + lane] = (m_neg >> 8) as u8;
            out[base + 448 + lane / 2] |= nib << (4 * (1 - lane % 2));
        }
        out[base + NPU40_POST_MAC_BASE_SHIFT_OFF] = base_shift_hw;
    }
    (out, global_base_shift)
}

/// Encode per-channel post-MAC parameters into PCIe NPU card `0xFF44` 64-byte channel-planar stripes
/// (512 bytes per 64 output channels) using explicit per-output-channel `out_scales[oc]`.
pub fn encode_post_mac_params_per_channel(
    bias_fp32: &[f32],
    in_scale: f32,
    w_scales: &[f32],
    out_scales: &[f32],
    neg_slope: f32,
) -> (Vec<u8>, i32) {
    encode_mac_scales(bias_fp32, in_scale, w_scales, out_scales, neg_slope)
}

/// Encode per-channel post-MAC parameters into PCIe NPU card `0xFF44` 64-byte channel-planar stripes
/// (512 bytes per 64 output channels) using a single scalar `out_scale`.
/// Returns `(bytes, min_q16_shift)`.
pub fn encode_post_mac_params(
    bias_fp32: &[f32],
    in_scale: f32,
    w_scales: &[f32],
    out_scale: f32,
    neg_slope: f32,
) -> (Vec<u8>, i32) {
    encode_mac_scales(bias_fp32, in_scale, w_scales, &[out_scale], neg_slope)
}

/// Decode PCIe NPU card `0xFF44` 64-byte channel-planar stripes back to per-channel parameters.
pub fn decode_post_mac_params(bytes: &[u8], oc: usize) -> Vec<PostMacChannelParam> {
    let mut out = Vec::with_capacity(oc);
    let blocks = oc.div_ceil(NPU40_TILE_OC);
    for blk in 0..blocks {
        let base = blk * 512;
        if base + 512 > bytes.len() {
            break;
        }
        let base_shift_hw = bytes[base + NPU40_POST_MAC_BASE_SHIFT_OFF];
        for lane in 0..NPU40_TILE_OC {
            let c = blk * NPU40_TILE_OC + lane;
            if c >= oc {
                break;
            }
            let b0 = i32::from(bytes[base + lane]);
            let b1 = i32::from(bytes[base + 64 + lane]);
            let b2 = i32::from(bytes[base + 128 + lane] as i8);
            let bias_i24 = b0 | (b1 << 8) | (b2 << 16);
            let mult_pos =
                u16::from(bytes[base + 192 + lane]) | (u16::from(bytes[base + 256 + lane]) << 8);
            let mult_neg =
                u16::from(bytes[base + 320 + lane]) | (u16::from(bytes[base + 384 + lane]) << 8);
            let nib_byte = bytes[base + 448 + lane / 2];
            let shift_lo = if lane % 2 == 0 {
                (nib_byte >> 4) & 0x0f
            } else {
                nib_byte & 0x0f
            };
            out.push(PostMacChannelParam {
                bias_i24,
                mult_pos,
                mult_neg,
                shift_lo,
                shift_hi: shift_lo,
                base_shift_hw,
            });
        }
    }
    out
}

/// Build a 256-entry `0xFF48` INT8 activation lookup table indexed by `x_i8 as u8`.
pub fn build_activation_lut_i8(act: FusedAct, in_scale: f32, out_scale: f32) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let inv_out = 1.0 / out_scale.max(1e-8);
    for raw in 0..256u16 {
        let x = f32::from(raw as u8 as i8) * in_scale;
        let y = match act {
            FusedAct::None => x,
            FusedAct::Relu => x.max(0.0),
            FusedAct::Clip { min, max } => x.clamp(min, max),
            FusedAct::Gelu => {
                // Standard tanh approximation
                let c = (2.0f32 / std::f32::consts::PI).sqrt();
                0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).p_tanh())
            }
            FusedAct::Silu => x / (1.0 + (-x).p_exp()),
        };
        let q = (y * inv_out).round().clamp(-128.0, 127.0) as i8;
        lut[raw as usize] = q as u8;
    }
    lut
}

/// Minimum representable signed value in PCIe NPU card 16-bit `S8_PLANES_HI_LO` activation format (`(-128, 0)`).
pub const NPU40_A16_MIN: i32 = -32_768;

/// Maximum representable signed value in PCIe NPU card 16-bit `S8_PLANES_HI_LO` activation format (`(+127, +127)`).
pub const NPU40_A16_MAX: i32 = 32_639;

/// Minimum value of the PCIe NPU card signed 30-bit saturating MAC accumulator (`-2^29`).
pub const NPU40_ACC_I30_MIN: i64 = -(1i64 << 29);

/// Maximum value of the PCIe NPU card signed 30-bit saturating MAC accumulator (`+2^29 - 1`).
pub const NPU40_ACC_I30_MAX: i64 = (1i64 << 29) - 1;

/// Safe per-dot-product Cauchy-Schwarz guard ceiling (strictly below `NPU40_ACC_I30_MAX`).
pub const NPU40_ACC_I30_GUARD_MAX: f32 = 500_000_000.0;

/// Extra `byte[496]` right-shift offset required by PCIe NPU card hardware when emitting O16 (`d_out = +8`).
pub const NPU40_O16_SHIFT_DELTA: i32 = 8;

/// Largest post-MAC base the compiler writes into `byte[496]`. The hardware reads the base from
/// the low 6 bits; bit 7 enables the inline PWL LUT and bit 6 must stay clear.
pub const NPU40_POST_MAC_BASE_MAX: u8 = 63;

/// Largest O16 lane right shift `base + nibble - 15` the compiler emits.
pub const NPU40_O16_EXP_MAX: i32 = 48;

/// Largest O8 lane right shift `base + nibble - 7` the compiler emits. Above 48 the hardware
/// keeps only a guard bit and wraps the count at 64, which the cached evaluator does not model.
pub const NPU40_O8_EXP_MAX: i32 = 48;

/// `(byte[496] & 63)` plus the largest lane nibble of one 512-byte `0xFF44` tile.
fn tile_max_base_plus_nibble(tile: &[u8]) -> i32 {
    let max_nib = tile[448..480]
        .iter()
        .flat_map(|&b| [b & 0x0f, b >> 4])
        .max()
        .unwrap_or(0);
    i32::from(tile[NPU40_POST_MAC_BASE_SHIFT_OFF] & NPU40_POST_MAC_BASE_MAX) + i32::from(max_nib)
}

/// Largest O16 lane right shift of one 512-byte `0xFF44` tile: `byte[511] + max_nibble - 15`.
pub fn o16_tile_max_exp(tile: &[u8]) -> i32 {
    tile_max_base_plus_nibble(tile) - NPU40_POST_MAC_HW_Q7_OFFSET - NPU40_O16_SHIFT_DELTA
}

/// Smallest lane exponent `base + nibble - 15` among the lanes of one 512-byte O16 tile that have
/// a nonzero multiplier (`None` when every multiplier is zero, as in padding).
pub fn o16_tile_min_active_exp(tile: &[u8]) -> Option<i32> {
    (0..64)
        .filter(|&lane| (192..=384).step_by(64).any(|plane| tile[plane + lane] != 0))
        .map(|lane| {
            let nib = (tile[448 + lane / 2] >> (4 * (1 - lane % 2))) & 0x0f;
            i32::from(tile[NPU40_POST_MAC_BASE_SHIFT_OFF] & NPU40_POST_MAC_BASE_MAX)
                + i32::from(nib)
                - NPU40_POST_MAC_HW_Q7_OFFSET
                - NPU40_O16_SHIFT_DELTA
        })
        .min()
}

/// Check one 512-byte O16 `0xFF44` tile against the hardware limits: base at most
/// [`NPU40_POST_MAC_BASE_MAX`] with bits 6 and 7 clear, and every lane shift at most
/// [`NPU40_O16_EXP_MAX`]. A lane shift below 0 is allowed; the hardware applies no scale there
/// ([`o16_tile_min_active_exp`]).
pub fn check_o16_param_tile(tile: &[u8]) -> Result<(), String> {
    if tile.len() < 512 {
        return Err(format!(
            "O16 post-MAC tile is {} B, expected 512",
            tile.len()
        ));
    }
    let b = tile[NPU40_POST_MAC_BASE_SHIFT_OFF];
    if b > NPU40_POST_MAC_BASE_MAX {
        return Err(format!(
            "O16 post-MAC base byte 0x{b:02x} exceeds {NPU40_POST_MAC_BASE_MAX} (6-bit base, bits 6 and 7 clear)"
        ));
    }
    let exp = o16_tile_max_exp(tile);
    if exp > NPU40_O16_EXP_MAX {
        return Err(format!(
            "O16 post-MAC lane shift {exp} (base {b}) exceeds {NPU40_O16_EXP_MAX}"
        ));
    }
    Ok(())
}

/// Check one 512-byte O8 `0xFF44` tile. The hardware reads a 6-bit base from `byte[511]`, and
/// bit 7 enables the inline PWL LUT, so bit 6 must stay clear either way: without the LUT
/// `byte[511]` is at most [`NPU40_POST_MAC_BASE_MAX`], with it at most `0x80 | 63`. Every lane
/// shift `base + nibble - 7` must be at most [`NPU40_O8_EXP_MAX`], as for O16.
pub fn check_o8_param_tile(tile: &[u8]) -> Result<(), String> {
    if tile.len() < 512 {
        return Err(format!(
            "O8 post-MAC tile is {} B, expected 512",
            tile.len()
        ));
    }
    let b = tile[NPU40_POST_MAC_BASE_SHIFT_OFF];
    if b & 0x7f > NPU40_POST_MAC_BASE_MAX {
        return Err(format!(
            "O8 post-MAC base byte 0x{b:02x} sets bit 6 (6-bit base; bit 7 is the PWL LUT enable)"
        ));
    }
    let exp = tile_max_base_plus_nibble(tile) - NPU40_POST_MAC_HW_Q7_OFFSET;
    if exp > NPU40_O8_EXP_MAX {
        return Err(format!(
            "O8 post-MAC lane shift {exp} (base {}) exceeds {NPU40_O8_EXP_MAX}",
            b & NPU40_POST_MAC_BASE_MAX
        ));
    }
    Ok(())
}

/// Largest supported `log2` of the O16 output headroom (a factor of 4).
pub const NPU40_O16_HEADROOM_LOG2_MAX: u8 = 2;

/// Largest relative error a widened O16 multiplier may carry: `|q * 2^d - m| <= m / 64`.
pub const NPU40_O16_FOLD_REL_ERR_MAX: f64 = 1.0 / 64.0;

/// Widen one calibrated (headroom 1) 512-byte O16 tile by `2^log2`. The base rises by the
/// largest `k <= log2` for which the base and every lane shift still fit
/// ([`NPU40_POST_MAC_BASE_MAX`], [`NPU40_O16_EXP_MAX`]); both multiplier planes take the rest,
/// divided by `2^(log2 - k)` with half-up rounding. When `k == log2` only the base changes.
///
/// The tile must pass [`check_o16_param_tile`] first. Fails for `log2` above
/// [`NPU40_O16_HEADROOM_LOG2_MAX`], when a nonzero multiplier would round to zero, or when a
/// divided multiplier is off by more than [`NPU40_O16_FOLD_REL_ERR_MAX`] of its value. Returns
/// `true` when the multipliers were divided.
pub fn widen_o16_param_tile(tile: &mut [u8], log2: u8) -> Result<bool, String> {
    if log2 > NPU40_O16_HEADROOM_LOG2_MAX {
        return Err(format!(
            "O16 headroom 2^{log2} is unsupported (1, 2 or 4 only)"
        ));
    }
    check_o16_param_tile(tile)?;
    if log2 == 0 {
        return Ok(false);
    }
    let base = i32::from(tile[NPU40_POST_MAC_BASE_SHIFT_OFF]);
    let exp = o16_tile_max_exp(tile);
    let h = i32::from(log2);
    let k = (0..=h)
        .rev()
        .find(|&k| base + k <= i32::from(NPU40_POST_MAC_BASE_MAX) && exp + k <= NPU40_O16_EXP_MAX)
        .unwrap_or(0);
    let d = (h - k) as u32;
    // Divide into a copy first, so a refused tile is left unchanged.
    let mut out = [0u8; 512];
    out.copy_from_slice(&tile[..512]);
    if d > 0 {
        let round = 1u32 << (d - 1);
        for lane in 0..NPU40_TILE_OC {
            for (lo, hi) in [(192, 256), (320, 384)] {
                let m = u32::from(tile[lo + lane]) | (u32::from(tile[hi + lane]) << 8);
                if m == 0 {
                    continue;
                }
                let q = (m + round) >> d;
                if q == 0 {
                    return Err(format!(
                        "O16 lane {lane}: multiplier {m} rounds to zero after dividing by {}; use a lower headroom",
                        1u32 << d
                    ));
                }
                let err = f64::from((q << d).abs_diff(m)) / f64::from(m);
                if err > NPU40_O16_FOLD_REL_ERR_MAX {
                    return Err(format!(
                        "O16 lane {lane}: multiplier {m} divided by {} becomes {q}, {:.1}% off (at most {:.2}%); use a lower headroom",
                        1u32 << d,
                        100.0 * err,
                        100.0 * NPU40_O16_FOLD_REL_ERR_MAX
                    ));
                }
                out[lo + lane] = (q & 0xff) as u8;
                out[hi + lane] = (q >> 8) as u8;
            }
        }
    }
    out[NPU40_POST_MAC_BASE_SHIFT_OFF] = (base + k) as u8;
    tile[..512].copy_from_slice(&out);
    Ok(d > 0)
}

/// Split a signed integer into PCIe NPU card balanced signed-signed radix-256 `(hi_s8, lo_s8)` bytes
/// where `V = 256 * hi_s8 + lo_s8` and `V` is clamped to `[-32_768, +32_639]`.
#[inline]
pub fn encode_a16_s8s8_lane(val: i32) -> (i8, i8) {
    let vc = val.clamp(NPU40_A16_MIN, NPU40_A16_MAX);
    let hi = ((vc + 128) >> 8) as i8;
    let lo = (vc - 256 * i32::from(hi)) as i8;
    (hi, lo)
}

/// Reconstruct a signed integer from PCIe NPU card `(hi_s8, lo_s8)` bytes: `256 * hi_s8 + lo_s8`.
#[inline]
pub fn decode_a16_s8s8_lane(hi: i8, lo: i8) -> i32 {
    256 * i32::from(hi) + i32::from(lo)
}

/// Encode `vals` (padded with zeros to a multiple of 64) into planar high-first `S8_PLANES_HI_LO`
/// tiles (`[hi[0..64], lo[0..64]]` per 64-channel tile = `128 B/tile`).
pub fn encode_a16_s8s8_vec(vals: &[i32]) -> Vec<u8> {
    let tiles = vals.len().div_ceil(NPU40_TILE_IC).max(1);
    let mut out = vec![0u8; tiles * 128];
    for (i, &v) in vals.iter().enumerate() {
        let t = i / NPU40_TILE_IC;
        let lane = i % NPU40_TILE_IC;
        let (hi, lo) = encode_a16_s8s8_lane(v);
        out[t * 128 + lane] = hi as u8;
        out[t * 128 + 64 + lane] = lo as u8;
    }
    out
}

/// Decode `n_channels` logical elements from planar high-first `S8_PLANES_HI_LO` tiles (`128 B/tile`).
pub fn decode_a16_s8s8_vec(raw: &[u8], n_channels: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(n_channels);
    for i in 0..n_channels {
        let t = i / NPU40_TILE_IC;
        let lane = i % NPU40_TILE_IC;
        let hi_idx = t * 128 + lane;
        let lo_idx = t * 128 + 64 + lane;
        if lo_idx < raw.len() {
            out.push(decode_a16_s8s8_lane(raw[hi_idx] as i8, raw[lo_idx] as i8));
        } else {
            out.push(0);
        }
    }
    out
}

/// Compute `max_n ||w_q[n, :]||_2` across all `oc` rows of a row-major `[oc, ic]` weight matrix
/// for the runtime Cauchy-Schwarz `i30` accumulator overflow guard.
pub fn max_weight_row_l2(w_q: &[i8], oc: usize, ic: usize) -> f32 {
    let mut max_sq = 0u64;
    for row in w_q.chunks_exact(ic).take(oc) {
        let mut sq = 0u64;
        for &w in row {
            let v = i64::from(w);
            sq += (v * v) as u64;
        }
        if sq > max_sq {
            max_sq = sq;
        }
    }
    (max_sq as f64).sqrt() as f32
}

/// Lowest W6 weight code (`c = 4h + l` with `h = -8`, `l = -2`).
pub const NPU40_W6_QMIN: i8 = -34;
/// Highest W6 weight code (`c = 4h + l` with `h = 7`, `l = 1`).
pub const NPU40_W6_QMAX: i8 = 29;
/// Weight of the W4 plane in a W6 projection: the MAC sees `[H | L]` against `[4q ; q]`.
pub const NPU40_W6_PLANE_FACTOR: i32 = 4;
/// Largest A16 input code a W6 projection accepts, so that `4q` stays inside the A16 range
/// (`4 * 8159 = 32636 <= 32639`).
pub const NPU40_W6_A16_CODE_MAX: i32 = 8159;

/// Split a W6 code `c` in `[-34, 29]` into its W4 plane `h = floor((c + 2) / 4)` in `[-8, 7]` and
/// its W2 plane `l = c - 4h` in `{-2, -1, 0, 1}`, so `c = 4h + l`.
#[inline]
pub fn split_w6_code(c: i8) -> (i8, i8) {
    let c = i32::from(c.clamp(NPU40_W6_QMIN, NPU40_W6_QMAX));
    let h = (c + 2).div_euclid(NPU40_W6_PLANE_FACTOR);
    let l = c - NPU40_W6_PLANE_FACTOR * h;
    (h as i8, l as i8)
}

/// Split row-major W6 codes `[OC, IC]` into the W4 plane `h` and the W2 plane `l`.
pub fn split_w6_planes(q: &[i8]) -> (Vec<i8>, Vec<i8>) {
    q.iter().map(|&c| split_w6_code(c)).unzip()
}

/// Pack W6 codes `[OC, IC]` (`[-34, 29]`) into the W6 `@WEG` layout: for every 64-output block,
/// the W4 plane exactly as [`pack_weights_npu40_int4_with_interleave`] packs that K-wide block,
/// immediately followed by the W2 plane as [`pack_weights_npu40_int2_with_interleave`] packs it
/// (`3,072` bytes per `64 x 64` tile).
pub fn pack_weights_npu40_w6_with_interleave(
    q: &[i8],
    oc: usize,
    ic: usize,
    bank_interleave_fc: bool,
) -> Vec<u8> {
    if ic == 0 || oc == 0 {
        return Vec::new();
    }
    let ic_blocks = ic.div_ceil(NPU40_TILE_IC);
    let (hb, lb) = (ic_blocks * 2048, ic_blocks * 1024);
    let mut out = vec![0; oc.div_ceil(NPU40_TILE_OC) * (hb + lb)];
    // Four adjacent outputs fill two W4 bytes and one W2 byte. Write both planes
    // directly, with zero codes for the missing lanes of the last group.
    for (src, dst) in q[..oc * ic]
        .chunks(NPU40_TILE_OC * ic)
        .zip(out.chunks_exact_mut(hb + lb))
    {
        let (high, low) = dst.split_at_mut(hb);
        for ib in 0..ic_blocks {
            let tile = packed_ic_block(ib, ic_blocks, bank_interleave_fc);
            let k = ib * NPU40_TILE_IC;
            let width = (ic - k).min(NPU40_TILE_IC);
            let hi = &mut high[tile * 2048..][..2048];
            let lo = &mut low[tile * 1024..][..1024];
            for (group, rows) in src.chunks(4 * ic).enumerate() {
                for j in 0..width {
                    let [(a, u), (b, v), (c, w), (d, x)] = std::array::from_fn(|lane| {
                        split_w6_code(rows.get(lane * ic + k + j).copied().unwrap_or(0))
                    });
                    let off = j * 16 + group;
                    hi[2 * off] = ((a as u8 & 15) | ((b as u8) << 4)).reverse_bits();
                    hi[2 * off + 1] = ((c as u8 & 15) | ((d as u8) << 4)).reverse_bits();
                    lo[off] = ((u as u8 & 3)
                        | ((v as u8 & 3) << 2)
                        | ((w as u8 & 3) << 4)
                        | ((x as u8) << 6))
                        .reverse_bits();
                }
            }
        }
    }
    out
}

/// Unpack a W6 `@WEG` blob (see [`pack_weights_npu40_w6_with_interleave`]) into its W4 plane `h`
/// and W2 plane `l`, both row-major `[OC, IC]`. `None` when the blob length does not match.
pub fn unpack_weights_npu40_w6_planes(
    packed: &[u8],
    oc: usize,
    ic: usize,
    bank_interleave_fc: bool,
) -> Option<(Vec<i8>, Vec<i8>)> {
    let oc_blocks = oc.div_ceil(NPU40_TILE_OC);
    let ic_blocks = ic.div_ceil(NPU40_TILE_IC);
    let (hb, lb) = (ic_blocks * 2048, ic_blocks * 1024);
    if packed.len() != oc_blocks * (hb + lb) {
        return None;
    }
    if ic == 0 || oc == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let mut hp = Vec::with_capacity(oc_blocks * hb);
    let mut lp = Vec::with_capacity(oc_blocks * lb);
    for blk in packed.chunks_exact(hb + lb) {
        hp.extend_from_slice(&blk[..hb]);
        lp.extend_from_slice(&blk[hb..]);
    }
    Some((
        unpack_weights_npu40_int4_with_interleave(&hp, oc, ic, 1, 1, bank_interleave_fc),
        unpack_weights_npu40_int2_with_interleave(&lp, oc, ic, 1, 1, bank_interleave_fc),
    ))
}

/// Accumulator bound per weight row for a W6 projection: `max_n sqrt(sum_k max(c^2, 16 h^2))`
/// with `c = 4h + l`. With `||q||_2 * bound` under the `i30` guard, every partial sum the MAC
/// forms over `[H | L] . [4q ; q]` stays bounded: any subset of the W4-plane terms `4 h_k q_k`,
/// and the whole W4 plane plus any subset of the W2-plane terms (`sum_S c_k q_k + sum_not_S
/// 4 h_k q_k`), by Cauchy-Schwarz.
pub fn max_weight_row_l2_w6(h: &[i8], l: &[i8], oc: usize, ic: usize) -> f32 {
    let mut max_sq = 0u64;
    for (hr, lr) in h.chunks_exact(ic).zip(l.chunks_exact(ic)).take(oc) {
        let mut sq = 0u64;
        for (&hv, &lv) in hr.iter().zip(lr) {
            let h4 = NPU40_W6_PLANE_FACTOR as i64 * i64::from(hv);
            let c = h4 + i64::from(lv);
            sq += (c * c).max(h4 * h4) as u64;
        }
        max_sq = max_sq.max(sq);
    }
    (max_sq as f64).sqrt() as f32
}
