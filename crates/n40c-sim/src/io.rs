// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Tensor I/O helpers supporting `.npy` (`f32`, `i8`, `u8`, `i16`), raw `.bin`/`.i8`/`.i16`/`.f32`,
//! and stdin, using shape and quantization metadata from `.n40` `@IPT` / `@OPT` descriptors.

use std::ffi::OsStr;
use std::io::Read;
use std::path::Path;

use n40c_container::TensorDesc;
use n40c_quant::{NPU40_A16_MAX, NPU40_A16_MIN, encode_a16_s8s8_lane};

use crate::SimError;
use crate::vm::{checked_s8s8_len, checked_tensor_len};

/// Decoded input tensor read from disk or stdin.
#[derive(Debug, Clone)]
pub enum LoadedTensor {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I8 { shape: Vec<usize>, data: Vec<i8> },
    I16 { shape: Vec<usize>, data: Vec<i16> },
}

impl LoadedTensor {
    /// Quantize floats with `scale` and clamp integer values to the signed INT8 range.
    pub fn to_i8(&self, scale: f32) -> Vec<i8> {
        match self {
            Self::I8 { data, .. } => data.clone(),
            Self::I16 { data, .. } => data.iter().map(|&v| v.clamp(-128, 127) as i8).collect(),
            Self::F32 { data, .. } => {
                let s = scale.max(1e-8);
                data.iter()
                    .map(|&v| (v / s).round().clamp(-128.0, 127.0) as i8)
                    .collect()
            }
        }
    }

    /// Pack logical values into high-first 64-channel `S8_PLANES_HI_LO` tiles.
    /// An `I8` input supplies the already packed bytes.
    pub fn to_a16_s8s8(&self, scale: f32, logical_k: usize) -> Result<Vec<i8>, SimError> {
        match self {
            Self::F32 { data, .. } => {
                let scale = scale.max(1e-8);
                let values = data.iter().map(|&v| {
                    (v / scale)
                        .round()
                        .clamp(NPU40_A16_MIN as f32, NPU40_A16_MAX as f32)
                        as i32
                });
                pack_a16_s8s8(values, logical_k)
            }
            Self::I16 { data, .. } => pack_a16_s8s8(data.iter().copied().map(i32::from), logical_k),
            Self::I8 { data, .. } => {
                let expected = checked_s8s8_len(logical_k)?;
                if data.len() != expected {
                    return Err(SimError::Io(format!(
                        "packed A16 input has {} bytes, expected {expected} S8_PLANES_HI_LO bytes",
                        data.len()
                    )));
                }
                Ok(data.clone())
            }
        }
    }

    /// Convert to float32 values, dequantizing integer values with `scale`.
    pub fn to_f32(&self, scale: f32) -> Vec<f32> {
        match self {
            Self::F32 { data, .. } => data.clone(),
            Self::I8 { data, .. } => data.iter().map(|&v| f32::from(v) * scale).collect(),
            Self::I16 { data, .. } => data.iter().map(|&v| f32::from(v) * scale).collect(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32 { shape, .. } | Self::I8 { shape, .. } | Self::I16 { shape, .. } => shape,
        }
    }
}

fn pack_a16_s8s8(
    values: impl ExactSizeIterator<Item = i32>,
    logical_k: usize,
) -> Result<Vec<i8>, SimError> {
    if values.len() != logical_k {
        return Err(SimError::Io(format!(
            "A16 input has {} elements, expected {logical_k}",
            values.len()
        )));
    }
    let mut packed = vec![0; checked_s8s8_len(logical_k)?];
    for (i, value) in values.enumerate() {
        let tile = (i / 64) * 128;
        let lane = i % 64;
        let (hi, lo) = encode_a16_s8s8_lane(value);
        packed[tile + lane] = hi;
        packed[tile + 64 + lane] = lo;
    }
    Ok(packed)
}

/// Read an input tensor from a `.npy` file, raw `.bin`/`.i8`/`.i16`/`.f32` file, or stdin (`"-"`),
/// inferring shape and dtype from the container's `@IPT` descriptor when reading raw bytes.
pub fn load_input_for_desc(
    spec: &str,
    desc: &TensorDesc,
    force_raw_i8: bool,
) -> Result<LoadedTensor, SimError> {
    let logical_elems = checked_tensor_len(desc.logical_shape, "input logical shape")?;
    let padded_elems = checked_tensor_len(desc.padded_shape, "input padded shape")?;
    let bytes = if spec == "-" {
        let mut buf = Vec::new();
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| SimError::Io(format!("reading stdin: {e}")))?;
        buf
    } else {
        std::fs::read(spec).map_err(|e| SimError::Io(format!("reading {spec}: {e}")))?
    };

    // Detect NumPy magic regardless of extension (works over stdin too)
    if bytes.len() >= 10 && &bytes[0..6] == b"\x93NUMPY" {
        return parse_npy_bytes(&bytes);
    }

    let logical_shape = desc.logical_shape.map(|dim| dim as usize);
    let ext = Path::new(spec)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    if !force_raw_i8 && ext.as_deref() == Some("i16") {
        let expected = logical_elems * 2;
        if bytes.len() != expected {
            return Err(SimError::Io(format!(
                "raw INT16 input {spec} has {} bytes, expected {expected} for {:?}",
                bytes.len(),
                desc.logical_shape
            )));
        }
        return Ok(LoadedTensor::I16 {
            shape: logical_shape.to_vec(),
            data: decode_i16_le(&bytes),
        });
    }

    let treat_as_i8 = force_raw_i8
        || matches!(ext.as_deref(), Some("i8"))
        || (ext.as_deref() != Some("f32")
            && (bytes.len() == logical_elems || bytes.len() == padded_elems));

    if treat_as_i8 {
        if bytes.len() != logical_elems && bytes.len() != padded_elems {
            return Err(SimError::Io(format!(
                "raw INT8 input {spec} has {} bytes, expected {logical_elems} (logical {:?}) or {padded_elems} (padded {:?})",
                bytes.len(),
                desc.logical_shape,
                desc.padded_shape
            )));
        }
        let shape = if bytes.len() == logical_elems {
            logical_shape.to_vec()
        } else {
            desc.padded_shape.map(|dim| dim as usize).to_vec()
        };
        return Ok(LoadedTensor::I8 {
            shape,
            data: bytes.into_iter().map(|b| b as i8).collect(),
        });
    }

    let f32_bytes = logical_elems * 4;
    if bytes.len() == f32_bytes {
        let data: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        return Ok(LoadedTensor::F32 {
            shape: logical_shape.to_vec(),
            data,
        });
    }

    Err(SimError::Io(format!(
        "input {spec} has {} bytes; expected {logical_elems} logical or {padded_elems} padded raw i8 bytes or {f32_bytes} raw f32 bytes for {:?}",
        bytes.len(),
        desc.logical_shape
    )))
}

/// Parse a NumPy `.npy` v1/v2/v3 buffer supporting float32, int8, uint8, and little-endian int16.
pub fn parse_npy_bytes(bytes: &[u8]) -> Result<LoadedTensor, SimError> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(SimError::Io("missing \\x93NUMPY magic".into()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(SimError::Io("truncated .npy v2 header".into()));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(SimError::Io(format!("unsupported .npy version {other}")));
        }
    };
    let data_start = hdr_start
        .checked_add(hdr_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| SimError::Io(".npy header exceeds file size".into()))?;
    let header = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| SimError::Io(format!("invalid .npy header UTF-8: {e}")))?;
    if header.contains("True") {
        return Err(SimError::Io(
            "Fortran-order .npy arrays are unsupported".into(),
        ));
    }
    let shape = parse_npy_shape(header)?;
    let elems = npy_elem_count(&shape)?;
    let raw = &bytes[data_start..];

    if header.contains("<f4") || header.contains("|f4") || header.contains("float32") {
        let expected = elems
            .checked_mul(4)
            .ok_or_else(|| SimError::Io(".npy f32 payload length overflow".into()))?;
        if raw.len() != expected {
            return Err(SimError::Io(format!(
                ".npy f32 payload length {} != expected {expected}",
                raw.len()
            )));
        }
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(LoadedTensor::F32 { shape, data })
    } else if header.contains("<i2") || header.contains("|i2") {
        let expected = elems
            .checked_mul(2)
            .ok_or_else(|| SimError::Io(".npy i16 payload length overflow".into()))?;
        if raw.len() != expected {
            return Err(SimError::Io(format!(
                ".npy i16 payload length {} != expected {expected}",
                raw.len()
            )));
        }
        Ok(LoadedTensor::I16 {
            shape,
            data: decode_i16_le(raw),
        })
    } else if header.contains("|i1")
        || header.contains("<i1")
        || header.contains("|u1")
        || header.contains("<u1")
    {
        if raw.len() != elems {
            return Err(SimError::Io(format!(
                ".npy i8/u8 payload length {} != expected {elems}",
                raw.len()
            )));
        }
        let data = raw.iter().map(|&b| b as i8).collect();
        Ok(LoadedTensor::I8 { shape, data })
    } else {
        Err(SimError::Io(format!(
            "unsupported .npy dtype (expected float32, int8, uint8, or little-endian int16): {header}"
        )))
    }
}

fn decode_i16_le(bytes: &[u8]) -> Vec<i16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect()
}

fn npy_elem_count(shape: &[usize]) -> Result<usize, SimError> {
    shape
        .iter()
        .try_fold(1usize, |elems, &dim| elems.checked_mul(dim))
        .ok_or_else(|| SimError::Io(".npy shape overflow".into()))
}

/// Write a signed INT8 NumPy `.npy` v1 file (`|i1`).
pub fn write_npy_i8(path: impl AsRef<Path>, shape: &[usize], data: &[i8]) -> Result<(), SimError> {
    let mut out = npy_v1_header(shape, "|i1")?;
    out.reserve(data.len());
    out.extend(data.iter().map(|&v| v as u8));
    std::fs::write(path, out).map_err(|e| SimError::Io(e.to_string()))
}

/// Write a little-endian signed INT16 NumPy `.npy` v1 file (`<i2`).
pub fn write_npy_i16(
    path: impl AsRef<Path>,
    shape: &[usize],
    data: &[i16],
) -> Result<(), SimError> {
    let elems = npy_elem_count(shape)?;
    if data.len() != elems {
        return Err(SimError::Io(format!(
            ".npy i16 input has {} elements, expected {elems} for {shape:?}",
            data.len()
        )));
    }
    let mut out = npy_v1_header(shape, "<i2")?;
    out.reserve(std::mem::size_of_val(data));
    out.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(path, out).map_err(|e| SimError::Io(e.to_string()))
}

fn npy_v1_header(shape: &[usize], dtype: &str) -> Result<Vec<u8>, SimError> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let inner: Vec<String> = shape.iter().map(ToString::to_string).collect();
        format!("({})", inner.join(", "))
    };
    let mut dict =
        format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape_str}, }}");
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');

    let hdr_len = u16::try_from(dict.len())
        .map_err(|_| SimError::Io(".npy header too long for v1".into()))?;
    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&hdr_len.to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    Ok(out)
}

fn parse_npy_shape(header: &str) -> Result<Vec<usize>, SimError> {
    let idx = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| SimError::Io("missing shape key in .npy header".into()))?;
    let rest = &header[idx..];
    let lp = rest
        .find('(')
        .ok_or_else(|| SimError::Io("missing '(' in .npy shape".into()))?;
    let rp = rest[lp..]
        .find(')')
        .ok_or_else(|| SimError::Io("missing ')' in .npy shape".into()))?;
    let inner = &rest[lp + 1..lp + rp];
    let mut dims = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let d = t
            .parse::<usize>()
            .map_err(|_| SimError::Io(format!("bad .npy shape dim {t:?}")))?;
        dims.push(d);
    }
    Ok(dims)
}

/// Environment variable holding a comma-separated list of directory names that the corpus and
/// pack readers refuse or skip. Only directories below the root being read match: the root's
/// own parents and file names never do. Unset or empty excludes nothing.
pub const EXCLUDED_DIRS_ENV: &str = "PCIECARD_EXCLUDED_DIRS";

/// Whether `name` is one of the comma-separated names in `list`.
pub fn name_is_listed(name: &OsStr, list: &str) -> bool {
    list.split(',')
        .map(str::trim)
        .any(|listed| !listed.is_empty() && name == listed)
}

/// Whether a directory between `root` and the file `path` is one of the comma-separated names
/// in `list`. `path` is relative to `root` or an absolute path below it. The components of
/// `root` and the file name never match, and a path outside `root` matches nothing.
pub fn path_has_listed_dir(root: &Path, path: &Path, list: &str) -> bool {
    let below = if path.is_absolute() {
        match path.strip_prefix(root) {
            Ok(rest) => rest,
            Err(_) => return false,
        }
    } else {
        path
    };
    below.parent().is_some_and(|dirs| {
        dirs.components()
            .any(|c| name_is_listed(c.as_os_str(), list))
    })
}

/// Whether the directory `name` is listed in [`EXCLUDED_DIRS_ENV`].
pub fn is_excluded_dir(name: &OsStr) -> bool {
    std::env::var(EXCLUDED_DIRS_ENV).is_ok_and(|list| name_is_listed(name, &list))
}

/// Whether a directory between `root` and the file `path` is listed in [`EXCLUDED_DIRS_ENV`].
pub fn is_excluded_path(root: &Path, path: &Path) -> bool {
    std::env::var(EXCLUDED_DIRS_ENV).is_ok_and(|list| path_has_listed_dir(root, path, &list))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excluded_dirs_match_only_directories_below_the_root() {
        let root = Path::new("/data/skipped/corpus");
        for path in [
            Path::new("run0/skipped/a.n40"),
            Path::new("/data/skipped/corpus/run0/skipped/a.n40"),
        ] {
            assert!(path_has_listed_dir(root, path, "skipped"), "{path:?}");
            assert!(path_has_listed_dir(root, path, " other , skipped "));
            assert!(path_has_listed_dir(root, path, "run0"));
        }
        let file = Path::new("/data/skipped/corpus/run0/a.n40");
        // Parents of the root, the root itself, the file name and partial names never match.
        for list in [
            "",
            " , ",
            "skip",
            "data",
            "skipped",
            "corpus",
            "a.n40",
            "run0/a.n40",
        ] {
            assert!(!path_has_listed_dir(root, file, list), "{list:?}");
        }
        assert!(!path_has_listed_dir(root, Path::new("a.n40"), "a.n40"));
        assert!(!path_has_listed_dir(
            root,
            Path::new("/elsewhere/run0/a.n40"),
            "run0"
        ));
        assert!(name_is_listed(OsStr::new("run0"), "x, run0"));
        assert!(!name_is_listed(OsStr::new("run"), "run0"));
        assert!(!name_is_listed(OsStr::new(""), " , "));
    }

    #[test]
    fn a16_inputs_pack_signed_lanes_and_pad_the_last_tile() {
        let shape = vec![1, 1, 65];
        let mut data = vec![0; 65];
        data[..6].copy_from_slice(&[i16::MIN, i16::MAX, 127, 128, -128, -129]);
        data[64] = -257;
        let int16 = LoadedTensor::I16 {
            shape: shape.clone(),
            data,
        };
        let float32 = LoadedTensor::F32 {
            shape,
            data: int16.to_f32(0.25),
        };
        let mut expected = vec![0; 256];
        expected[..6].copy_from_slice(&[-128, 127, 0, 1, 0, -1]);
        expected[64..70].copy_from_slice(&[0, 127, 127, -128, -128, 127]);
        expected[128] = -1;
        expected[192] = -1;
        assert_eq!(int16.to_a16_s8s8(0.25, 65).unwrap(), expected);
        assert_eq!(float32.to_a16_s8s8(0.25, 65).unwrap(), expected);
        assert!(matches!(int16.to_a16_s8s8(1.0, 64), Err(SimError::Io(_))));
        assert!(matches!(float32.to_a16_s8s8(1.0, 66), Err(SimError::Io(_))));
    }

    #[test]
    fn npy_i16_checks_payload_length_and_overflow() {
        let mut bytes = npy_v1_header(&[2], "|i2").unwrap();
        bytes.extend([0x00, 0xff, 0xff, 0x7f]);
        let LoadedTensor::I16 { shape, data } = parse_npy_bytes(&bytes).unwrap() else {
            panic!("expected int16");
        };
        assert_eq!(shape, [2]);
        assert_eq!(data, [-256, 32_767]);
        assert!(matches!(
            parse_npy_bytes(&bytes[..bytes.len() - 1]),
            Err(SimError::Io(_))
        ));

        for (dtype, width) in [("<i2", 2), ("<f4", 4)] {
            let bytes = npy_v1_header(&[usize::MAX / width + 1], dtype).unwrap();
            assert!(
                matches!(parse_npy_bytes(&bytes), Err(SimError::Io(msg)) if msg.contains("overflow"))
            );
        }
    }
}
