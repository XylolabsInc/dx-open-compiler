// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Data structures representing PCIe NPU card `.n40` v7 and v8 binary containers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;
use crate::msgpack;

pub const N40_MAGIC: [u8; 4] = [0x2e, 0x4d, 0x58, 0x51];
/// Magic of a file without any program, which only the host simulator can run. Runtimes refuse it.
pub const N40_SIM_MAGIC: [u8; 4] = *b".MXS";
pub const SENTINEL: u32 = 0x7856_3412;
pub const SENTINEL_BYTES: [u8; 4] = [0x12, 0x34, 0x56, 0x78];

pub const TARGET_ARCH_NPU40_RB: u32 = 3;

pub const NPU40_DRAM_BASE_ADDR: u64 = 0x0000_0008_0000_0000;
pub const NPU40_IMEM_C0_LOCAL0: u64 = 0x0000_0001_0080_0000;
pub const NPU40_IMEM_C0_GLOBAL: u64 = 0x0000_0001_0880_0000;
pub const NPU40_IMEM_C1_GLOBAL: u64 = 0x0000_0001_1880_0000;

/// Compute the 32-bit unsigned wrapping byte sum used throughout `.n40` files.
#[inline]
pub fn wrapping_byte_sum(data: &[u8]) -> u32 {
    let timer = if data.len() >= 1024 {
        Some(crate::compile_timing::Stage::Checksums.start())
    } else {
        None
    };
    let mut acc: u64 = 0;
    for chunk in data.chunks(1024) {
        let mut s: u32 = 0;
        for &b in chunk {
            s += u32::from(b);
        }
        acc += u64::from(s);
    }
    if let Some(timer) = timer {
        timer.finish(data.len());
    }
    (acc & 0xFFFF_FFFF) as u32
}

/// Complete parsed `.n40` v7 or v8 file.
#[derive(Debug, Clone, PartialEq)]
pub struct N40File {
    pub header: N40Header,
    pub mma: Vec<MmaEntry>,
    pub gcx: Option<[u8; 20]>,
    pub bundles: Vec<Bundle>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct N40Header {
    pub reserved0: u16,
    /// `7` for N40v7, `8` for N40v8.
    pub format_version: u16,
    /// `3` for `npu40-rb` (PCIe NPU card).
    pub target_arch: u32,
    pub compiler_patch: u16,
    pub compiler_minor: u8,
    pub compiler_major: u8,
    /// `0` for plain unencrypted containers.
    pub flags: u32,
    /// Whole-file wrapping byte sum excluding header bytes `0x14..0x18`.
    pub file_checksum: u32,
    pub components: Vec<ComponentRev>,
}

impl N40Header {
    pub fn compiler_version_string(&self) -> String {
        format!(
            "{}.{}.{}",
            self.compiler_major, self.compiler_minor, self.compiler_patch
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentRev {
    pub name: String,
    pub git_rev: [u8; 8],
}

impl ComponentRev {
    pub fn git_rev_str(&self) -> String {
        String::from_utf8_lossy(&self.git_rev).into_owned()
    }
}

/// `@MMA` entry containing raw MessagePack metadata plus its verified byte sum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmaEntry {
    pub schema_flags: u32,
    pub payload: Vec<u8>,
    pub checksum: u32,
}

impl MmaEntry {
    pub fn from_json(schema_flags: u32, value: &Value) -> Self {
        let payload = msgpack::encode_from_json(value);
        let checksum = wrapping_byte_sum(&payload);
        Self {
            schema_flags,
            payload,
            checksum,
        }
    }

    pub fn decode_json(&self) -> Result<Value> {
        msgpack::decode_to_json(&self.payload)
    }
}

/// One compiled subgraph bundle inside `@BDY`.
#[derive(Debug, Clone, PartialEq)]
pub struct Bundle {
    pub mta: [u32; 2],
    pub cores: Vec<CoreConfig>,
    pub inputs: Vec<TensorDesc>,
    pub outputs: Vec<TensorDesc>,
    pub sql: Vec<SqlEntry>,
    pub blobs: Vec<BinBlob>,
    pub rmi: Vec<RmiEntry>,
    pub cad: Vec<CadEntry>,
    pub tail: TailSection,
}

/// `@CRE` core execution slot entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreConfig {
    /// `1..=4` local core, `-2` (`0xFFFE`) global cluster core.
    pub core_id: i16,
    /// `1` = cluster 0, `2` = cluster 1.
    pub cluster_id: u16,
    /// Low nibble: `0=Single, 1=Multi, 3=Global4, 4=Global8`; high bits select local cores.
    pub mode_mask: u32,
}

/// 24-byte NPU target placement descriptor shared by `@IPT`, `@OPT`, `@BIN`, `@CAD`, `@INB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetLoc {
    pub core_id: i16,
    pub cluster_id: u16,
    pub mode_mask: u32,
    pub mem_flags: u32,
    pub reserved: u32,
    /// Full 40-bit NPU physical address (`0x8_0000_0000+` DDR, `0x1_0080_0000+` IMEM).
    pub npu_addr: u64,
}

/// `@IPT` / `@OPT` input or output tensor descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorDesc {
    pub name: String,
    pub locs: Vec<TargetLoc>,
    pub u0: u32,
    pub u1: u32,
    /// Bit 0: per-channel scales (`logical_shape[2]`) vs scalar (1).
    /// Bit 1: scatter-gather host copy map, which can be omitted when empty.
    /// Bit 13 (`0x2000`): per-tensor `i8` zero-point byte present.
    pub tensor_flags: u32,
    pub dtype_code: u16,
    pub layout_ver: u16,
    pub orig_shape: [u32; 3],
    pub logical_shape: [u32; 3],
    pub padded_shape: [u32; 3],
    pub dynamic_axes: [i32; 3],
    pub quant_mode: u32,
    pub scales: Vec<f32>,
    pub scales_checksum: u32,
    pub zero_points: Vec<i8>,
    pub zp_checksum: u32,
    pub copy_map: Option<ScatterGatherMap>,
}

impl TensorDesc {
    pub fn recompute_checksums(&mut self) {
        let mut sb = Vec::with_capacity(self.scales.len() * 4);
        for &s in &self.scales {
            sb.extend_from_slice(&s.to_le_bytes());
        }
        self.scales_checksum = wrapping_byte_sum(&sb);
        let zpb: Vec<u8> = self.zero_points.iter().map(|&z| z as u8).collect();
        self.zp_checksum = wrapping_byte_sum(&zpb);
        if let Some(m) = &mut self.copy_map {
            m.recompute_checksum();
        }
    }
}

/// Host <-> NPU padded row scatter-gather copy descriptor (3 parallel `u32` arrays).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScatterGatherMap {
    pub map_count: u32,
    pub src_offsets: Vec<u32>,
    pub lengths: Vec<u32>,
    pub dst_offsets: Vec<u32>,
    pub checksum: u32,
}

impl ScatterGatherMap {
    pub fn build_nhwc_row_map(h: u32, w: u32, w_pad: u32, c: u32) -> Self {
        let seg_count = if h <= 1 { 1 } else { h };
        let mut src_offsets = Vec::with_capacity(seg_count as usize);
        let mut lengths = Vec::with_capacity(seg_count as usize);
        let mut dst_offsets = Vec::with_capacity(seg_count as usize);
        if h <= 1 {
            src_offsets.push(0);
            lengths.push(w * c);
            dst_offsets.push(0);
        } else {
            let row_src = w * c;
            let row_dst = w_pad * c;
            for r in 0..h {
                src_offsets.push(r * row_src);
                lengths.push(row_src);
                dst_offsets.push(r * row_dst);
            }
        }
        let mut m = Self {
            map_count: 1,
            src_offsets,
            lengths,
            dst_offsets,
            checksum: 0,
        };
        m.recompute_checksum();
        m
    }

    pub fn recompute_checksum(&mut self) {
        let mut buf = Vec::with_capacity(self.src_offsets.len() * 12);
        for &v in &self.src_offsets {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.lengths {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.dst_offsets {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.checksum = wrapping_byte_sum(&buf);
    }
}

/// `@SQL` dynamic sequence / cache descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SqlEntry {
    pub id: u32,
    pub prefill_chunk: u32,
    pub max_seq_len: u32,
    pub max_cache_len: u32,
    pub reserved0: u32,
    pub reserved1: u32,
    pub input_dims: Vec<SqlDynDim>,
    pub output_dims: Vec<SqlDynDim>,
    pub tail_flags: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SqlDynDim {
    pub index: u32,
    pub step: u32,
    pub chunk_unit: u32,
    pub scale: f32,
    pub pad: u32,
}

/// Semantic kind of `@BIN` / `@INB` payload blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlobKind {
    /// `0xFF4C`: Quantized weights (DDR).
    Weights,
    /// `0xFF44`: Per-channel post-MAC bias/multiplier/shift parameters (DDR).
    Params,
    /// `0xFF48`: 256-entry activation / SFU lookup tables (DDR).
    Lut,
    /// `0xFF40`: 64-bit PCIe NPU card NPU instruction stream (DDR).
    Instructions,
    /// `0xFF14`: 128-byte (or 4 KiB) IMEM bootstrap program.
    Bootstrap,
    /// Unclassified raw blob type ID.
    Unknown(u32),
}

impl BlobKind {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0xFF4C => Self::Weights,
            0xFF44 => Self::Params,
            0xFF48 => Self::Lut,
            0xFF40 => Self::Instructions,
            0xFF14 => Self::Bootstrap,
            other => Self::Unknown(other),
        }
    }

    pub fn to_u32(self) -> u32 {
        match self {
            Self::Weights => 0xFF4C,
            Self::Params => 0xFF44,
            Self::Lut => 0xFF48,
            Self::Instructions => 0xFF40,
            Self::Bootstrap => 0xFF14,
            Self::Unknown(v) => v,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Weights => "weights(0xff4c)",
            Self::Params => "params(0xff44)",
            Self::Lut => "lut(0xff48)",
            Self::Instructions => "isa(0xff40)",
            Self::Bootstrap => "imem_boot(0xff14)",
            Self::Unknown(_) => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinBlob {
    pub kind: BlobKind,
    pub locs: Vec<TargetLoc>,
    pub data: Vec<u8>,
    pub checksum: u32,
}

impl BinBlob {
    pub fn new(kind: BlobKind, locs: Vec<TargetLoc>, data: Vec<u8>) -> Self {
        let checksum = wrapping_byte_sum(&data);
        Self {
            kind,
            locs,
            data,
            checksum,
        }
    }

    pub fn recompute_checksum(&mut self) {
        self.checksum = wrapping_byte_sum(&self.data);
    }
}

/// `@RMI` runtime memory/quantization record.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RmiEntry {
    pub id: u32,
    pub index: u32,
    pub scale: f32,
    pub zero_point: u32,
}

/// `@CAD` KV cache address descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CadEntry {
    pub kind: u32,
    pub name: String,
    pub byte_size: u64,
    pub slots: u32,
    pub locs: Vec<TargetLoc>,
    pub reserved: u64,
}

/// Version-specific bundle tail: N40v7 `@RLC` or N40v8 `@INB` + `@IVG`.
#[derive(Debug, Clone, PartialEq)]
pub enum TailSection {
    V7Rlc(Vec<RlcGroup>),
    V8InbIvg {
        inb: Vec<InbEntry>,
        ivg: Vec<IvgMode>,
    },
}

/// One relocation group inside N40v7 `@RLC`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlcGroup {
    pub regions: Vec<RlcRegion>,
    pub patches: Vec<RlcPatch>,
    pub target_blobs: Vec<RlcTargetBlob>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlcRegion {
    pub npu_addr: u64,
    pub size: u64,
    /// `0=scratch, 1=input, 2=output, 3=kv_cache, 4=aux, 5=weights, 6=params/isa`.
    pub kind: u32,
}

/// Per-buffer instruction relocation site lists (64-bit word indices).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlcPatch {
    pub base_addr: u64,
    /// List 0: `MOVI (0x20)` base-address immediate sites.
    pub movi_sites: Vec<u32>,
    /// List 1: `DMA_XFER (0x0C)` read/load sites.
    pub dma_load_sites: Vec<u32>,
    /// List 2: `DMA_XFER (0x0C)` write/store sites.
    pub dma_store_sites: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlcTargetBlob {
    pub blob_addr: u64,
    pub blob_slot: u32,
}

/// N40v8 `@INB` entry: instruction/bootstrap blob + inline relocations + variant ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InbEntry {
    pub blob: BinBlob,
    pub regions: Vec<RlcRegion>,
    pub patches: Vec<RlcPatch>,
    pub variant_id: u32,
}

/// N40v8 `@IVG` per-mode dynamic dispatch table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IvgMode {
    /// `0x80=Single`, `0x83=Global4`, `0x84=Global8`.
    pub mode_id: u32,
    pub variants: Vec<IvgVariant>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IvgVariant {
    pub name: String,
    pub variant_idx: u32,
    pub meta: [u32; 4],
    pub conds: Vec<IvgCond>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IvgCond {
    pub cond_type: u32,
    pub axis: u32,
    pub op: u32,
    pub value: u64,
}
