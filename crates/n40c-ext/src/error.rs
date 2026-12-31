// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Error types for `@MMA` `xylo_ext` and `.n40pack` (`N40P` v1) codecs.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExtError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("N40 container error: {0}")]
    Container(#[from] n40c_container::ContainerError),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("XyloQ container error: {0}")]
    XyloQ(#[from] xyloq::Error),

    #[error("invalid @MMA root payload: expected MessagePack map")]
    MmaRootNotMap,

    #[error("@MMA section boundary not found in container")]
    MmaBoundaryNotFound,

    #[error("internal integrity guard failed: @BDY tail changed during @MMA injection")]
    BodyPreservationFailed,

    #[error("the file holds no program for the card; it runs in `n40c sim` only")]
    SimulatorFile,

    #[error("invalid N40P magic: {0:?}")]
    InvalidMagic([u8; 4]),

    #[error("unsupported N40P version {0} (expected 1)")]
    UnsupportedVersion(u16),

    #[error("truncated N40P buffer: need {needed} bytes at offset {offset}, file is {total} bytes")]
    Truncated {
        offset: u64,
        needed: u64,
        total: u64,
    },

    #[error("N40P total_size mismatch: header says {header}, actual buffer is {actual}")]
    TotalSizeMismatch { header: u64, actual: u64 },

    #[error("CRC-32 mismatch in {context}: expected 0x{expected:08x}, computed 0x{computed:08x}")]
    Crc32Mismatch {
        context: String,
        expected: u32,
        computed: u32,
    },

    #[error("SHA-256 mismatch in {context}: expected {expected}, computed {computed}")]
    Sha256Mismatch {
        context: String,
        expected: String,
        computed: String,
    },

    #[error("unaligned payload offset 0x{offset:x} in {context} (must be 4 KiB aligned)")]
    UnalignedOffset { context: String, offset: u64 },

    #[error("invalid chunk size {bytes} bytes (must be 1..={max})")]
    InvalidChunkSize { bytes: u64, max: u64 },

    #[error("unknown compression code {0}")]
    UnknownCompression(u16),

    #[error("unknown TOC kind code {0}")]
    UnknownEntryKind(u16),

    #[error("compression error ({codec}): {message}")]
    Compression {
        codec: &'static str,
        message: String,
    },

    #[error("entry not found in .n40pack: {0}")]
    EntryNotFound(String),

    #[error("duplicate entry name in .n40pack: {0}")]
    DuplicateEntry(String),

    #[error("duplicate expert (layer={layer}, expert={expert}) in ExpertTable")]
    DuplicateExpert { layer: u32, expert: u32 },

    #[error("invalid Hugging Face bundle directory: {0}")]
    InvalidHfBundle(String),

    #[error("validation error: {0}")]
    Validation(String),
}

pub type Result<T> = std::result::Result<T, ExtError>;
