// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Minimal NumPy `.npy` v1/v2 float32 reader and writer.

use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum NpyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid .npy header: {0}")]
    InvalidHeader(String),
}

pub type Result<T> = std::result::Result<T, NpyError>;

#[derive(Debug, Clone)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn read_npy_f32(path: impl AsRef<Path>) -> Result<NpyArray> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(NpyError::InvalidHeader("missing \\x93NUMPY magic".into()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(NpyError::InvalidHeader("truncated v2 header".into()));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(NpyError::InvalidHeader(format!(
                "unsupported npy major version {other}"
            )));
        }
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err(NpyError::InvalidHeader("header exceeds file size".into()));
    }
    let header = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| NpyError::InvalidHeader(e.to_string()))?;

    if !header.contains("<f4") && !header.contains("float32") && !header.contains("|f4") {
        return Err(NpyError::InvalidHeader(format!(
            "expected float32 (<f4) .npy array, got header: {header}"
        )));
    }

    if header.contains("True") {
        return Err(NpyError::InvalidHeader("expected C order".into()));
    }
    let shape = parse_shape(header)?;
    let expected = shape
        .iter()
        .try_fold(4usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| NpyError::InvalidHeader("array size overflow".into()))?;
    let raw = &bytes[data_start..];
    if expected == 0 || raw.len() != expected {
        return Err(NpyError::InvalidHeader(format!(
            "got {} bytes, expected {expected} nonempty bytes",
            raw.len()
        )));
    }
    let data: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(NpyArray { shape, data })
}

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let idx = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| NpyError::InvalidHeader("missing shape key".into()))?;
    let rest = &header[idx..];
    let lp = rest
        .find('(')
        .ok_or_else(|| NpyError::InvalidHeader("missing '(' in shape".into()))?;
    let rp = rest[lp..]
        .find(')')
        .ok_or_else(|| NpyError::InvalidHeader("missing ')' in shape".into()))?;
    let inner = &rest[lp + 1..lp + rp];
    let mut dims = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let d = t
            .parse::<usize>()
            .map_err(|_| NpyError::InvalidHeader(format!("bad dim {t:?}")))?;
        dims.push(d);
    }
    Ok(dims)
}

pub fn write_npy_f32(path: impl AsRef<Path>, shape: &[usize], data: &[f32]) -> Result<()> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let inner: Vec<String> = shape.iter().map(ToString::to_string).collect();
        format!("({})", inner.join(", "))
    };
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');

    let mut out = Vec::with_capacity(10 + dict.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}
