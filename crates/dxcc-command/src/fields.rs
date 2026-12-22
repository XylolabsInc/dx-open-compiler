// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Named command fields for the M1A command format, as far as we understand them.
//!
//! Names are ours. Each entry says where the value lives and what it does in the commands we
//! generate and compared against reference compiles. Words not listed here are either constant in
//! every reference compile (targets write them as OPAQUE constants) or always zero.

use crate::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Word,
    High,
    Low,
    Byte(u8),
    /// `count` bits from bit `shift` on.
    Bits(u8, u8),
    F32,
}

#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub name: &'static str,
    pub word: usize,
    pub part: Part,
    pub meaning: &'static str,
}

const fn f(name: &'static str, word: usize, part: Part, meaning: &'static str) -> Field {
    Field { name, word, part, meaning }
}

use Part::*;

/// Fields shared by both processing-element blocks are listed once per PE.
pub const FIELDS: &[Field] = &[
    f("class", 0, Word, "command class: 0x820 input conversion, 0x800 store input, 0x2008 linear, 0x2000 store, 0x0 prefetch"),
    f("layer", 2, High, "layer id"),
    f("index", 2, Low, "command index in the stream"),
    f("op_flags", 13, Word, "operation flags (partly known: 0x10000 FP32 output, 0x200 per-channel scale/bias)"),
    f("clamp_max", 14, Word, "INT8 clamp upper bound (127)"),
    f("clamp_min", 15, Word, "INT8 clamp lower bound (-128 as u32)"),
    f("in_offset", 16, F32, "input conversion offset (NCHW form)"),
    f("in_inv_scale", 17, F32, "input conversion multiplier"),
    f("in_offset_2", 18, F32, "input conversion offset (copy, present in both forms)"),
    f("in_inv_scale_2", 21, F32, "input conversion multiplier (copy, NCHW form)"),
    f("conv_width16", 85, High, "input conversion: padded input width / 16"),
    f("pe0_layer_width", 94, High, "PE0: output width of the layer (N); 64 for the conversion"),
    f("pe0_outputs", 94, Low, "PE0: output channels in this tile (conversion: padded K)"),
    f("pe0_in_width", 97, High, "PE0: input rows per output channel"),
    f("pe0_outputs_b", 98, Low, "PE0: output channels in this tile (copy)"),
    f("pe0_in_width_b", 99, High, "PE0: input rows per output channel (copy)"),
    f("pe0_scale_off", 107, Word, "PE0: scale/bias entry of the tile's first channel, 32-channel units"),
    f("pe0_outputs16", 114, Word, "PE0: output channels / 16"),
    f("pe0_in_bank", 120, Byte(0), "PE0: SRAM bank holding the INT8 input (0x3f none)"),
    f("pe0_w_bank", 120, Byte(1), "PE0: first SRAM bank of the tile's weights (0x3f none)"),
    f("pe0_out_bank", 120, Byte(2), "PE0: SRAM bank receiving the outputs (0x3f none)"),
    f("pe0_ctrl", 125, Word, "PE0: 0x1 compute, 0x2 last command of a layer, 0x4 scale reload follows, 0x40 INT8 weight fetch"),
    f("pe0_wwidth", 125, Bits(3, 8), "PE0: weight width in bits on a command that fetches weights: 8 INT8, 7, 6, 5, 4, 2 packed"),
    f("pe0_wdma", 130, Word, "PE0 weight fetch descriptor (0x4001)"),
    f("pe0_wdma_len", 131, High, "PE0 weight bytes fetched, 64-byte units (silicon-confirmed; packed: width / 8 of INT8)"),
    f("pe0_wdma_len_b", 131, Low, "PE0 weight length copy (changing it alone had no effect on silicon)"),
    f("pe0_wdma_src", 132, Word, "PE0 weight source, 64-byte units from the weight base (silicon-confirmed)"),
    f("pe0_wdma_dst", 133, Word, "PE0 weight SRAM destination (0x4000000 | bank * 0x800)"),
    f("in_load", 134, High, "input load descriptor: 0x4001 FP32 from INPUT, 0xC001 INT8 from OUTPUT"),
    f("in_load_units", 134, Low, "input load length, 64-byte units"),
    f("in_load_src", 136, Word, "input load DRAM offset, 64-byte units"),
    f("in_load_dst", 138, Word, "input load SRAM destination"),
    f("pe0_store", 139, High, "PE0 store descriptor (0x4001)"),
    f("pe0_store_units", 140, Word, "PE0 store length, 64-byte units"),
    f("pe0_store_dst", 141, Word, "PE0 store DRAM offset in the OUTPUT region, 64-byte units"),
    f("pe0_store_src", 143, Word, "PE0 store SRAM source"),
    f("sb_seg", 144, Low, "scale/bias segment length, 16-channel units, | 0x4000"),
    f("sb_seg_half", 144, High, "scale/bias segment length / 2, | 0x2000"),
    f("sb_count_stride", 145, Word, "segment count (0x11 one, 0x22 two) << 24 | stride << 12 | stride"),
    f("sb_scale_src", 146, Word, "scale source, 16-channel units from the weight base"),
    f("sb_scale_mem", 147, Word, "scale memory destination (0x8000000)"),
    f("sb_bias_src", 148, Word, "bias source, 16-channel units from the weight base"),
    f("sb_bias_mem", 149, Word, "bias memory destination (0xC000000)"),
    f("pe1_layer_width", 179, High, "PE1: output width of the layer (N)"),
    f("pe1_outputs", 179, Low, "PE1: output channels in this tile"),
    f("pe1_in_width", 182, High, "PE1: input rows per output channel"),
    f("pe1_scale_off", 192, Word, "PE1: scale/bias entry of the tile's first channel, 32-channel units"),
    f("pe1_outputs16", 199, Word, "PE1: output channels / 16"),
    f("pe1_w_bank", 205, Byte(1), "PE1: first SRAM bank of the tile's weights"),
    f("pe1_out_bank", 205, Byte(2), "PE1: SRAM bank receiving the outputs"),
    f("pe1_ctrl", 210, Word, "PE1: control bits as pe0_ctrl"),
    f("pe1_wwidth", 210, Bits(3, 8), "PE1: weight width in bits, as pe0_wwidth"),
    f("pe1_wdma_len", 216, High, "PE1 weight bytes fetched, 64-byte units"),
    f("pe1_wdma_src", 217, Word, "PE1 weight source, 64-byte units (silicon-confirmed)"),
    f("pe1_wdma_dst", 218, Word, "PE1 weight SRAM destination"),
    f("pe1_store_units", 225, Word, "PE1 store length, 64-byte units"),
    f("pe1_store_dst", 226, Word, "PE1 store DRAM offset in the OUTPUT region"),
    f("pe1_store_src", 228, Word, "PE1 store SRAM source"),
    f("pe0_scale_off_b", 108, Word, "PE0: scale/bias offset (copy)"),
    f("chunks_or_pe1_flag", 115, Word, "conversion: 64-channel input chunks; linear: 4 when the graph uses PE1"),
    f("pe0_outputs16_b", 116, Low, "PE0: output channels / 16 (conversion: input chunks)"),
    f("in_load_units_b", 135, Word, "input load length (copy)"),
    f("in_load_units_c", 137, Word, "input load length (copy)"),
    f("pe0_store_units_b", 142, Word, "PE0 store length (copy)"),
    f("pe1_scale_off_b", 193, Word, "PE1: scale/bias offset (copy)"),
    f("pe1_outputs16_b", 201, Low, "PE1: output channels / 16 (conversion: input chunks)"),
    f("pe1_wdma", 215, Word, "PE1 weight fetch descriptor (0x4001)"),
    f("pe1_store", 224, High, "PE1 store descriptor (0x4001)"),
    f("pe1_store_units_b", 227, Word, "PE1 store length (copy)"),
    f("checksum", 237, Word, "XOR of words 0-236 (silicon-confirmed)"),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldValue {
    U(u32),
    F(f32),
}

impl std::fmt::Display for FieldValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FieldValue::U(v) => write!(f, "{v:#x}"),
            FieldValue::F(v) => write!(f, "{v}"),
        }
    }
}

pub fn read(cmd: &Command, field: &Field) -> FieldValue {
    let w = cmd.get(field.word);
    match field.part {
        Word => FieldValue::U(w),
        High => FieldValue::U(w >> 16),
        Low => FieldValue::U(w & 0xFFFF),
        Byte(b) => FieldValue::U((w >> (8 * b as u32)) & 0xFF),
        Bits(shift, count) => FieldValue::U((w >> shift) & ((1u32 << count) - 1)),
        F32 => FieldValue::F(f32::from_bits(w)),
    }
}

pub fn class_name(class: u32) -> &'static str {
    match class {
        0x820 => "input-convert",
        0x800 => "store-input",
        0x2008 => "linear",
        0x2000 => "store",
        0x2020 => "elementwise",
        0x0 => "prefetch",
        _ => "unknown",
    }
}

/// Named non-zero fields of a command, and (word, value) for the non-zero words no field covers.
pub type Description = (Vec<(&'static Field, FieldValue)>, Vec<(usize, u32)>);

/// Named non-zero fields of one command, and the words no field covers.
pub fn describe(cmd: &Command) -> Description {
    // bit fields only when they are set (their word carries other fields)
    let shown = |f: &Field| cmd.get(f.word) != 0 && !(matches!(f.part, Bits(..)) && read(cmd, f) == FieldValue::U(0));
    let named: Vec<_> = FIELDS.iter().filter(|f| shown(f)).map(|f| (f, read(cmd, f))).collect();
    let covered = |i: usize| FIELDS.iter().any(|f| f.word == i);
    let rest = cmd.nonzero().filter(|&(i, _)| !covered(i)).collect();
    (named, rest)
}
