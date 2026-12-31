// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ContainerError {
    #[error(
        "unexpected end of file at offset 0x{offset:x} (needed {needed} bytes, {remaining} left)"
    )]
    UnexpectedEof {
        offset: usize,
        needed: usize,
        remaining: usize,
    },

    #[error("invalid magic bytes: expected [2e, 4d, 58, 51] or \".MXS\", got {0:02x?}")]
    InvalidMagic([u8; 4]),

    #[error("file with the simulator magic \".MXS\" contains programs")]
    ProgramsInSimFile,

    #[error("unsupported N40 format version {0} (supported: 7, 8)")]
    UnsupportedVersion(u16),

    #[error("expected tag {expected:?} at offset 0x{offset:x}, got {found:?}")]
    InvalidTag {
        offset: usize,
        expected: [u8; 4],
        found: [u8; 4],
    },

    #[error("expected sentinel 0x78563412 at offset 0x{offset:x}, got 0x{found:08x}")]
    InvalidSentinel { offset: usize, found: u32 },

    #[error(
        "checksum mismatch in {context} at offset 0x{offset:x}: expected 0x{expected:08x}, computed 0x{computed:08x}"
    )]
    ChecksumMismatch {
        context: &'static str,
        offset: usize,
        expected: u32,
        computed: u32,
    },

    #[error("invalid UTF-8 string at offset 0x{offset:x}: {source}")]
    InvalidUtf8 {
        offset: usize,
        #[source]
        source: std::string::FromUtf8Error,
    },

    #[error("trailing {0} unparsed bytes after end of container")]
    TrailingBytes(usize),

    #[error("msgpack decode error at offset 0x{offset:x}: {message}")]
    MsgPack { offset: usize, message: String },

    #[error("reading the container: {0}")]
    Read(#[from] std::io::Error),

    #[error("container invariant violation: {0}")]
    InvalidStructure(String),
}

pub type Result<T> = std::result::Result<T, ContainerError>;
