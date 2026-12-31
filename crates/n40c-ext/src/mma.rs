// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Backward-compatible `@MMA` `"xylo_ext"` MessagePack injector and extractor for `.n40` v7/v8 files.

use std::path::Path;

use n40c_container::{
    N40_MAGIC, N40_SIM_MAGIC, MmaEntry, N40File, SENTINEL, SENTINEL_BYTES, wrapping_byte_sum,
};
use serde_json::{Map, Value};

use crate::error::{ExtError, Result};
use crate::schema::{XYLO_EXT_MMA_KEY, XyloExt};

/// Summary returned after attaching `"xylo_ext"` to an `.n40` container file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachSummary {
    pub format_version: u16,
    pub original_size: usize,
    pub output_size: usize,
    pub mma_payload_bytes: usize,
    pub mma_checksum: u32,
    pub file_checksum: u32,
    pub body_tail_bytes: usize,
}

/// Locate the byte range `[mma_start, mma_end)` of the `@MMA` section inside a raw `.n40` buffer.
fn find_mma_span(raw: &[u8]) -> Result<(usize, usize)> {
    if raw.len() < 0x1C {
        return Err(ExtError::MmaBoundaryNotFound);
    }
    if raw[0..4] != N40_MAGIC && raw[0..4] != N40_SIM_MAGIC {
        return Err(ExtError::Container(
            n40c_container::ContainerError::InvalidMagic([raw[0], raw[1], raw[2], raw[3]]),
        ));
    }
    let comp_count = u32::from_le_bytes([raw[0x18], raw[0x19], raw[0x1A], raw[0x1B]]) as usize;
    let mut pos = 0x1Cusize;
    for _ in 0..comp_count {
        if pos + 4 > raw.len() {
            return Err(ExtError::MmaBoundaryNotFound);
        }
        let name_len =
            u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos = pos
            .checked_add(4)
            .and_then(|p| p.checked_add(name_len))
            .and_then(|p| p.checked_add(8))
            .ok_or(ExtError::MmaBoundaryNotFound)?;
        if pos > raw.len() {
            return Err(ExtError::MmaBoundaryNotFound);
        }
    }
    if pos + 8 > raw.len() || &raw[pos..pos + 4] != b"@MMA" {
        return Err(ExtError::MmaBoundaryNotFound);
    }
    let mma_start = pos;
    pos += 4;
    let entry_count =
        u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
    pos += 4;

    for _ in 0..entry_count {
        if pos + 8 > raw.len() {
            return Err(ExtError::MmaBoundaryNotFound);
        }
        pos += 4; // schema_flags
        let payload_len =
            u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos = pos
            .checked_add(4)
            .and_then(|p| p.checked_add(payload_len))
            .and_then(|p| p.checked_add(8)) // checksum + entry sentinel
            .ok_or(ExtError::MmaBoundaryNotFound)?;
        if pos > raw.len() {
            return Err(ExtError::MmaBoundaryNotFound);
        }
        let sent = u32::from_le_bytes([raw[pos - 4], raw[pos - 3], raw[pos - 2], raw[pos - 1]]);
        if sent != SENTINEL {
            return Err(ExtError::MmaBoundaryNotFound);
        }
    }

    if pos + 4 > raw.len() {
        return Err(ExtError::MmaBoundaryNotFound);
    }
    let sec_sent = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
    if sec_sent != SENTINEL {
        return Err(ExtError::MmaBoundaryNotFound);
    }
    pos += 4;

    Ok((mma_start, pos))
}

/// Inject or replace `"xylo_ext"` inside an `.n40` v7/v8 container's `@MMA` MessagePack map.
///
/// Preserves the container header, `@GCX` (N40v8), and `@BDY` byte-for-byte while recomputing
/// the `@MMA` payload byte-sum checksum and the whole-file checksum at header offset `0x14`.
pub fn attach_xylo_ext(n40_bytes: &[u8], ext: &XyloExt) -> Result<Vec<u8>> {
    let parsed = N40File::parse(n40_bytes)?;
    let (mma_start, mma_end) = find_mma_span(n40_bytes)?;
    let ext_value = serde_json::to_value(ext)?;

    let mut mma_entries = parsed.mma;
    if mma_entries.is_empty() {
        let mut root = Map::new();
        root.insert(XYLO_EXT_MMA_KEY.to_owned(), ext_value);
        mma_entries.push(MmaEntry::from_json(0x1fe0, &Value::Object(root)));
    } else {
        let first = &mma_entries[0];
        let mut root_val = first.decode_json()?;
        let Some(root_map) = root_val.as_object_mut() else {
            return Err(ExtError::MmaRootNotMap);
        };
        root_map.insert(XYLO_EXT_MMA_KEY.to_owned(), ext_value);
        let updated = MmaEntry::from_json(first.schema_flags, &root_val);
        mma_entries[0] = updated;
    }

    let tail = &n40_bytes[mma_end..];
    let mut out = Vec::with_capacity(n40_bytes.len() + 1024);

    // Copy original header + component table verbatim.
    out.extend_from_slice(&n40_bytes[..mma_start]);

    // Write updated @MMA section.
    out.extend_from_slice(b"@MMA");
    out.extend_from_slice(&(mma_entries.len() as u32).to_le_bytes());
    for entry in &mma_entries {
        let csum = wrapping_byte_sum(&entry.payload);
        out.extend_from_slice(&entry.schema_flags.to_le_bytes());
        out.extend_from_slice(&(entry.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&entry.payload);
        out.extend_from_slice(&csum.to_le_bytes());
        out.extend_from_slice(&SENTINEL_BYTES);
    }
    out.extend_from_slice(&SENTINEL_BYTES);

    // Splice original @GCX + @BDY tail verbatim byte-for-byte.
    let out_tail_start = out.len();
    out.extend_from_slice(tail);

    // Recompute whole-file wrapping byte-sum checksum at header offset 0x14..0x18.
    let file_csum = wrapping_byte_sum(&out[..0x14]).wrapping_add(wrapping_byte_sum(&out[0x18..]));
    out[0x14..0x18].copy_from_slice(&file_csum.to_le_bytes());

    // Self-check byte-exact @BDY preservation and full container re-parse.
    if out[out_tail_start..] != *tail {
        return Err(ExtError::BodyPreservationFailed);
    }
    let _verified = N40File::parse(&out)?;
    Ok(out)
}

/// Read an `.n40` file from disk, attach `"xylo_ext"`, and write the result to `out_path`.
pub fn attach_xylo_ext_file(
    in_path: &Path,
    out_path: &Path,
    ext: &XyloExt,
) -> Result<AttachSummary> {
    let raw = std::fs::read(in_path)?;
    let (_, orig_mma_end) = find_mma_span(&raw)?;
    let out = attach_xylo_ext(&raw, ext)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, &out)?;
    let parsed = N40File::parse(&out)?;
    let first_mma = parsed.mma.first();
    Ok(AttachSummary {
        format_version: parsed.header.format_version,
        original_size: raw.len(),
        output_size: out.len(),
        mma_payload_bytes: first_mma.map(|e| e.payload.len()).unwrap_or(0),
        mma_checksum: first_mma.map(|e| e.checksum).unwrap_or(0),
        file_checksum: parsed.header.file_checksum,
        body_tail_bytes: raw.len().saturating_sub(orig_mma_end),
    })
}

/// Extract `"xylo_ext"` from a parsed `N40File`, returning `Ok(None)` if not present.
pub fn extract_xylo_ext_from_n40(n40: &N40File) -> Result<Option<XyloExt>> {
    for entry in &n40.mma {
        let val = entry.decode_json()?;
        if let Some(ext_val) = val.get(XYLO_EXT_MMA_KEY) {
            let ext: XyloExt = serde_json::from_value(ext_val.clone())?;
            return Ok(Some(ext));
        }
    }
    Ok(None)
}

/// Parse an `.n40` byte slice and extract its `"xylo_ext"` namespace if present.
pub fn extract_xylo_ext(n40_bytes: &[u8]) -> Result<Option<XyloExt>> {
    let parsed = N40File::parse(n40_bytes)?;
    extract_xylo_ext_from_n40(&parsed)
}

/// Extract raw trailing `@GCX` + `@BDY` slice from an `.n40` buffer (for preservation checks).
pub fn body_tail_slice(n40_bytes: &[u8]) -> Result<&[u8]> {
    let (_, mma_end) = find_mma_span(n40_bytes)?;
    Ok(&n40_bytes[mma_end..])
}
