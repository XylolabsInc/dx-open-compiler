// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use serde::Deserialize;

use crate::Result;

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

pub struct Checkpoint {
    file: File,
    base: u64,
    index: BTreeMap<String, Entry>,
}

pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut header_len = [0u8; 8];
        file.read_exact(&mut header_len)?;
        let header_len = u64::from_le_bytes(header_len);
        if header_len == 0 || header_len > 4 * 1024 * 1024 {
            return Err("invalid safetensors header extent".into());
        }
        let mut header = vec![0; header_len as usize];
        file.read_exact(&mut header)?;
        let mut entries: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
        entries.remove("__metadata__");
        let index = entries
            .into_iter()
            .map(|(key, value)| Ok((key, serde_json::from_value(value)?)))
            .collect::<std::result::Result<_, serde_json::Error>>()?;
        Ok(Self {
            file,
            base: 8 + header_len,
            index,
        })
    }

    pub fn rows(
        &mut self,
        name: &str,
        shape: &[usize],
        first: usize,
        count: usize,
    ) -> Result<Vec<u16>> {
        let entry = self
            .index
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if entry.dtype != "BF16" || entry.shape != shape {
            return Err(format!(
                "wrong dtype or shape for {name}: {} {:?}",
                entry.dtype, entry.shape
            )
            .into());
        }
        let bad = || format!("invalid tensor extent for {name}");
        let (&all, row) = shape.split_first().ok_or_else(bad)?;
        let row_bytes = row
            .iter()
            .try_fold(2usize, |n, &d| n.checked_mul(d))
            .ok_or_else(bad)?;
        let [start, end] = entry.data_offsets;
        let total = all.checked_mul(row_bytes).ok_or_else(bad)?;
        if start.checked_add(total as u64) != Some(end)
            || first.checked_add(count).is_none_or(|last| last > all)
        {
            return Err(bad().into());
        }
        // Both products are at most `total`.
        self.file.seek(SeekFrom::Start(
            self.base
                .checked_add(start)
                .and_then(|p| p.checked_add((first * row_bytes) as u64))
                .ok_or_else(bad)?,
        ))?;
        let mut data = vec![0u8; count * row_bytes];
        self.file.read_exact(&mut data)?;
        Ok(data
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect())
    }

    pub fn norm(&mut self, name: &str, size: usize) -> Result<Vec<f32>> {
        Ok(self
            .rows(name, &[size], 0, size)?
            .into_iter()
            .map(bf16)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_extent_that_overflows_is_refused() {
        let path = std::env::temp_dir().join(format!("extent-{}", std::process::id()));
        let shape = [1usize << 62, 2];
        // Rows times bytes per row is 2^64, which wraps to the 0 bytes that the file claims.
        let header =
            serde_json::json!({"t": {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}});
        let header = header.to_string();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        std::fs::write(&path, file).unwrap();
        let mut checkpoint = Checkpoint::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let err = checkpoint.rows("t", &shape, 0, 0).unwrap_err();
        assert!(err.to_string().contains("extent"), "{err}");
    }
}
