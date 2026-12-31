// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Binary wire codec for `.dxpack` (`DXPK` v1) headers, TOC entries, alignment, and compression.

use crate::{Error, Result};
use sha2::{Digest, Sha256};

/// Magic bytes for unified `.dxpack` archives.
pub const DXPK_MAGIC: &[u8; 4] = b"DXPK";

/// Format version for `.dxpack` (`DXPK` v1).
pub const DXPK_VERSION: u16 = 1;

/// Fixed byte length of the file header.
pub const HEADER_SIZE: usize = 64;

/// Fixed byte length of each TOC entry.
pub const TOC_ENTRY_SIZE: usize = 96;

/// Page alignment (4 KiB) for zero-copy `mmap` payload sections.
pub const PAGE_ALIGN: u64 = 4096;

/// Header flag: SHA-256 digests are populated in all TOC entries.
pub const FLAG_HAS_SHA256: u16 = 1 << 0;
/// Header flag: at least one section uses LZ4 or Zstd compression.
pub const FLAG_HAS_COMPRESSION: u16 = 1 << 1;
/// Header flag: bundle includes at least one shared weight pool.
pub const FLAG_HAS_SHARED_WEIGHT_POOL: u16 = 1 << 2;

/// TOC entry flag: section starts at a 4 KiB file boundary.
pub const TOC_FLAG_PAGE_ALIGNED: u8 = 1 << 0;

/// Round `n` up to the next multiple of `align` (power of two).
pub const fn align_up(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

/// Payload section type stored in a TOC entry.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionKind {
    WeightPool = 1,
    GraphRmap = 2,
    GraphMeta = 3,
    HostTensor = 4,
    Tokenizer = 5,
    ChatTemplate = 6,
    XyloExt = 7,
    Custom = 8,
}

impl SectionKind {
    pub fn from_u16(v: u16) -> Result<Self> {
        match v {
            1 => Ok(Self::WeightPool),
            2 => Ok(Self::GraphRmap),
            3 => Ok(Self::GraphMeta),
            4 => Ok(Self::HostTensor),
            5 => Ok(Self::Tokenizer),
            6 => Ok(Self::ChatTemplate),
            7 => Ok(Self::XyloExt),
            8 => Ok(Self::Custom),
            _ => Err(Error::Format(format!("unknown DXPK section kind {v}"))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WeightPool => "weight_pool",
            Self::GraphRmap => "graph_rmap",
            Self::GraphMeta => "graph_meta",
            Self::HostTensor => "host_tensor",
            Self::Tokenizer => "tokenizer",
            Self::ChatTemplate => "chat_template",
            Self::XyloExt => "xylo_ext",
            Self::Custom => "custom",
        }
    }
}

/// Per-section compression codec.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Compression {
    #[default]
    None = 0,
    Lz4 = 1,
    Zstd = 2,
}

impl Compression {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Zstd),
            _ => Err(Error::Format(format!("unknown DXPK compression codec {v}"))),
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "raw" => Ok(Self::None),
            "lz4" => Ok(Self::Lz4),
            "zstd" => Ok(Self::Zstd),
            _ => Err(Error::Invalid(format!("unknown compression '{s}' (expected none, lz4, zstd)"))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lz4 => "lz4",
            Self::Zstd => "zstd",
        }
    }
}

/// Fixed 64-byte `.dxpack` (`DXPK` v1) file header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxPackHeader {
    pub version: u16,
    pub flags: u16,
    pub manifest_offset: u64,
    pub manifest_size: u64,
    pub manifest_crc32: u32,
    pub toc_count: u32,
    pub toc_offset: u64,
    pub payload_offset: u64,
    pub total_size: u64,
    pub header_crc32: u32,
    pub toc_crc32: u32,
}

impl DxPackHeader {
    /// Encode to exact 64 little-endian bytes, computing `header_crc32` over bytes `0..56`.
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(DXPK_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..16].copy_from_slice(&self.manifest_offset.to_le_bytes());
        buf[16..24].copy_from_slice(&self.manifest_size.to_le_bytes());
        buf[24..28].copy_from_slice(&self.manifest_crc32.to_le_bytes());
        buf[28..32].copy_from_slice(&self.toc_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.toc_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.payload_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.total_size.to_le_bytes());
        let hcrc = crc32fast::hash(&buf[0..56]);
        buf[56..60].copy_from_slice(&hcrc.to_le_bytes());
        buf[60..64].copy_from_slice(&self.toc_crc32.to_le_bytes());
        buf
    }

    /// Decode and verify magic, version, and header CRC-32.
    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() < HEADER_SIZE {
            return Err(Error::Format("file shorter than 64-byte DXPK header".into()));
        }
        if &raw[0..4] != DXPK_MAGIC {
            return Err(Error::Format("invalid DXPK magic".into()));
        }
        let u16_at = |o: usize| u16::from_le_bytes(raw[o..o + 2].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());

        let version = u16_at(4);
        if version != DXPK_VERSION {
            return Err(Error::Format(format!("unsupported DXPK version {version}")));
        }
        let header_crc32 = u32_at(56);
        let computed = crc32fast::hash(&raw[0..56]);
        if header_crc32 != computed {
            return Err(Error::Checksum(format!("header CRC-32 mismatch: stored {header_crc32:#010x}, computed {computed:#010x}")));
        }
        Ok(Self {
            version,
            flags: u16_at(6),
            manifest_offset: u64_at(8),
            manifest_size: u64_at(16),
            manifest_crc32: u32_at(24),
            toc_count: u32_at(28),
            toc_offset: u64_at(32),
            payload_offset: u64_at(40),
            total_size: u64_at(48),
            header_crc32,
            toc_crc32: u32_at(60),
        })
    }
}

/// Fixed 96-byte TOC entry describing one 4 KiB-aligned payload section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TocEntry {
    pub section_id: u32,
    pub kind: SectionKind,
    pub compression: Compression,
    pub flags: u8,
    pub file_offset: u64,
    pub stored_size: u64,
    pub uncompressed_size: u64,
    pub stored_crc32: u32,
    pub uncompressed_crc32: u32,
    pub sha256: [u8; 32],
}

impl TocEntry {
    pub fn encode(&self) -> [u8; TOC_ENTRY_SIZE] {
        let mut buf = [0u8; TOC_ENTRY_SIZE];
        buf[0..4].copy_from_slice(&self.section_id.to_le_bytes());
        buf[4..6].copy_from_slice(&(self.kind as u16).to_le_bytes());
        buf[6] = self.compression as u8;
        buf[7] = self.flags;
        buf[8..16].copy_from_slice(&self.file_offset.to_le_bytes());
        buf[16..24].copy_from_slice(&self.stored_size.to_le_bytes());
        buf[24..32].copy_from_slice(&self.uncompressed_size.to_le_bytes());
        buf[32..36].copy_from_slice(&self.stored_crc32.to_le_bytes());
        buf[36..40].copy_from_slice(&self.uncompressed_crc32.to_le_bytes());
        buf[40..72].copy_from_slice(&self.sha256);
        buf
    }

    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() < TOC_ENTRY_SIZE {
            return Err(Error::Format("truncated DXPK TOC entry".into()));
        }
        let u16_at = |o: usize| u16::from_le_bytes(raw[o..o + 2].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());

        if raw[72..96].iter().any(|&b| b != 0) {
            return Err(Error::Format("non-zero reserved bytes in DXPK TOC entry".into()));
        }
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&raw[40..72]);
        Ok(Self {
            section_id: u32_at(0),
            kind: SectionKind::from_u16(u16_at(4))?,
            compression: Compression::from_u8(raw[6])?,
            flags: raw[7],
            file_offset: u64_at(8),
            stored_size: u64_at(16),
            uncompressed_size: u64_at(24),
            stored_crc32: u32_at(32),
            uncompressed_crc32: u32_at(36),
            sha256,
        })
    }
}

/// Compute SHA-256 digest of a byte slice.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

/// Format a 32-byte digest as lowercase hexadecimal.
pub fn hex_digest(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Compress bytes according to `codec`. Empty inputs are returned as uncompressed empty bytes.
pub fn compress_bytes(data: &[u8], codec: Compression) -> Result<(Compression, Vec<u8>)> {
    if data.is_empty() || codec == Compression::None {
        return Ok((Compression::None, data.to_vec()));
    }
    match codec {
        Compression::None => Ok((Compression::None, data.to_vec())),
        Compression::Lz4 => Ok((Compression::Lz4, lz4_flex::block::compress(data))),
        Compression::Zstd => {
            let compressed = zstd::stream::encode_all(data, 3).map_err(|e| Error::Compression(format!("zstd compress: {e}")))?;
            Ok((Compression::Zstd, compressed))
        }
    }
}

/// Decompress stored bytes according to `codec`, validating exact `uncompressed_size`.
pub fn decompress_bytes(stored: &[u8], codec: Compression, uncompressed_size: usize) -> Result<Vec<u8>> {
    match codec {
        Compression::None => {
            if stored.len() != uncompressed_size {
                return Err(Error::Format(format!("raw section size mismatch: {} vs {uncompressed_size}", stored.len())));
            }
            Ok(stored.to_vec())
        }
        Compression::Lz4 => {
            // An LZ4 block expands at most 255 times; a larger declared size is not allocated.
            if uncompressed_size > stored.len().saturating_mul(255) {
                return Err(Error::Compression(format!("lz4 size {uncompressed_size} is impossible for {} B", stored.len())));
            }
            let out =
                lz4_flex::block::decompress(stored, uncompressed_size).map_err(|e| Error::Compression(format!("lz4 decompress: {e}")))?;
            if out.len() != uncompressed_size {
                return Err(Error::Compression(format!("lz4 size mismatch: {} vs {uncompressed_size}", out.len())));
            }
            Ok(out)
        }
        Compression::Zstd => {
            // Stop one byte past the declared size.
            let mut out = Vec::new();
            zstd::stream::Decoder::new(stored)
                .and_then(|d| {
                    std::io::Read::read_to_end(&mut std::io::Read::take(d, (uncompressed_size as u64).saturating_add(1)), &mut out)
                })
                .map_err(|e| Error::Compression(format!("zstd decompress: {e}")))?;
            if out.len() != uncompressed_size {
                return Err(Error::Compression(format!("zstd size mismatch: {} vs {uncompressed_size}", out.len())));
            }
            Ok(out)
        }
    }
}
