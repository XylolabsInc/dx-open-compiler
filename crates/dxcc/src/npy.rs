// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Minimal .npy reader and writer for C-order float32, float64 and signed INT8 arrays.

use anyhow::{Context, Result, bail};
use std::path::Path;

pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn read(path: impl AsRef<Path>) -> Result<Array> {
    let path = path.as_ref();
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse(&raw).with_context(|| format!("parsing {}", path.display()))
}

/// Read prequantized weights without first expanding the whole matrix
/// to FP32. Also accept losslessly representable floating-point arrays.
pub fn read_i8(path: impl AsRef<Path>) -> Result<(Vec<usize>, Vec<i8>)> {
    let path = path.as_ref();
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let (shape, elem, body) = payload(&raw).with_context(|| format!("parsing {}", path.display()))?;
    if elem == 1 {
        return Ok((shape, body.iter().map(|&v| v as i8).collect()));
    }
    let mut values = Vec::with_capacity(body.len() / elem);
    for chunk in body.chunks_exact(elem) {
        let v = if elem == 4 { f64::from(f32::from_le_bytes(chunk.try_into()?)) } else { f64::from_le_bytes(chunk.try_into()?) };
        if v as i8 as f64 != v {
            bail!("{} must contain signed INT8 values", path.display());
        }
        values.push(v as i8);
    }
    Ok((shape, values))
}

fn payload(raw: &[u8]) -> Result<(Vec<usize>, usize, &[u8])> {
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        bail!("not an .npy file");
    }
    let (hlen, start): (usize, usize) = match raw[6] {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10),
        2 | 3 if raw.len() >= 12 => (u32::from_le_bytes(raw[8..12].try_into()?) as usize, 12),
        2 | 3 => bail!("truncated npy header"),
        v => bail!("npy version {v}"),
    };
    let end = start.checked_add(hlen).filter(|&e| e <= raw.len()).context("truncated npy header")?;
    let header = std::str::from_utf8(&raw[start..end])?;
    let field = |k: &str| -> Result<&str> {
        let i = header.find(k).with_context(|| format!("no {k} in header"))? + k.len();
        Ok(header[i..].trim_start_matches([':', ' ']))
    };
    let descr = field("'descr'")?;
    let elem = if descr.starts_with("'<f4'") {
        4
    } else if descr.starts_with("'<f8'") {
        8
    } else if descr.starts_with("'|i1'") {
        1
    } else {
        bail!("unsupported dtype {}", &descr[..descr.find(',').unwrap_or(descr.len())]);
    };
    if field("'fortran_order'")?.starts_with("True") {
        bail!("Fortran-order arrays are not supported");
    }
    let s = field("'shape'")?;
    let inner = s.split_once('(').context("shape")?.1.split_once(')').context("shape")?.0;
    let shape: Vec<usize> = inner.split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::parse).collect::<Result<_, _>>()?;
    let count = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).context("shape too large")?;
    let body = &raw[end..];
    let len = count.checked_mul(elem).context("shape too large")?;
    Ok((shape, elem, body.get(..len).context("truncated data")?))
}

fn floats(body: &[u8], elem: usize) -> Vec<f32> {
    if elem == 1 {
        body.iter().map(|&b| b as i8 as f32).collect()
    } else if elem == 4 {
        body.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
    } else {
        body.as_chunks::<8>().0.iter().map(|&b| f64::from_le_bytes(b) as f32).collect()
    }
}

pub fn parse(raw: &[u8]) -> Result<Array> {
    let (shape, elem, body) = payload(raw)?;
    Ok(Array { shape, data: floats(body, elem) })
}

pub fn write_f32(path: impl AsRef<Path>, shape: &[usize], data: &[f32]) -> Result<()> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shape_txt = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
    let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_txt}, }}");
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_or_oversized_files_are_errors() {
        assert!(parse(b"\x93NUMPY\x02\x00\x10").is_err());
        assert!(parse(b"\x93NUMPY\x01\x00\xff\x00{'descr'").is_err());
        let h = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1000000000000, 1000000000000), }";
        let mut f = b"\x93NUMPY\x01\x00".to_vec();
        f.extend((h.len() as u16).to_le_bytes());
        f.extend(h);
        assert!(parse(&f).is_err());
    }

    #[test]
    fn quantized_weights_must_fit_int8_exactly() {
        let dir = std::env::temp_dir().join(format!("dxcc-npy-int8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("q.npy");
        write_f32(&p, &[2, 2], &[-128., -1., 0., 127.]).unwrap();
        assert_eq!(read_i8(&p).unwrap(), (vec![2, 2], vec![-128, -1, 0, 127]));
        for v in [-129., 128., 0.25, f32::NAN, f32::INFINITY] {
            write_f32(&p, &[1, 1], &[v]).unwrap();
            assert!(read_i8(&p).is_err());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn round_trip() {
        let dir = std::env::temp_dir().join(format!("dxcc-npy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.npy");
        super::write_f32(&p, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let a = super::read(&p).unwrap();
        assert_eq!(a.shape, vec![2, 3]);
        assert_eq!(a.data[5], 6.0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
