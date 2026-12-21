// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! DXNN v9 container: a 32-byte prelude, a JSON header and a payload of typed sections.
//!
//! ```text
//! 0   4  magic "DXNN"
//! 4   4  format version (u32, 9)
//! 8   8  header length in bytes (u64)
//! 16  4  CRC-32 (IEEE) of the header text
//! 20  4  flags (u32, 0)
//! 24  8  reserved (zero)
//! 32  L  header text, compact JSON
//! 32+L   payload; each section descriptor {"type","offset","size"} is relative to it
//! ```
//!
//! `Dxnn::from_bytes(b)?.to_bytes()` returns `b` unchanged for every file in our test set.
//! Empty sections are not placed in the payload and keep their descriptor's offset.
//! FORMAT.md lists the evidence for each field.

pub mod pyjson;

use serde_json::{Map, Value, json};
use std::path::Path;

pub const MAGIC: &[u8; 4] = b"DXNN";
pub const FORMAT_VERSION: u32 = 9;
pub const PRELUDE_SIZE: usize = 32;
pub const MAX_HEADER_BYTES: u64 = 16 << 20;

pub type SectionPath = Vec<String>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("not a DXNN v9 file: {0}")]
    Format(String),
    #[error("header JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

fn fmt_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Format(msg.into()))
}

/// Section kind as written in the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bytes,
    Str,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Bytes => "bytes",
            Kind::Str => "str",
        }
    }
}

fn is_section(v: &Value) -> bool {
    v.as_object().is_some_and(|m| m.len() == 3 && m.contains_key("type") && m.contains_key("offset") && m.contains_key("size"))
}

/// Every section descriptor under `data`, in key order.
pub fn section_paths(data: &Value) -> Vec<SectionPath> {
    fn walk(v: &Value, prefix: &mut Vec<String>, out: &mut Vec<SectionPath>) {
        if let Some(map) = v.as_object() {
            for (k, child) in map {
                prefix.push(k.clone());
                if is_section(child) {
                    out.push(prefix.clone());
                } else if child.is_object() {
                    walk(child, prefix, out);
                }
                prefix.pop();
            }
        }
    }
    let mut out = Vec::new();
    walk(data, &mut Vec::new(), &mut out);
    out
}

fn descriptor<'a>(data: &'a Value, path: &[String]) -> Option<&'a Value> {
    path.iter().try_fold(data, |v, k| v.get(k))
}

fn descriptor_mut<'a>(data: &'a mut Value, path: &[String]) -> Option<&'a mut Value> {
    path.iter().try_fold(data, |v, k| v.get_mut(k))
}

fn u64_field(v: &Value, key: &str) -> Result<u64> {
    v.get(key).and_then(Value::as_u64).ok_or_else(|| Error::Format(format!("missing integer {key}")))
}

/// An in-memory DXNN v9 file: the header plus the bytes of each section.
#[derive(Clone, Debug)]
pub struct Dxnn {
    pub header: Value,
    sections: Vec<(SectionPath, Vec<u8>)>,
    /// Payload order; empty sections are not placed.
    order: Vec<SectionPath>,
    pub flags: u32,
}

pub fn header_text(header: &Value) -> String {
    pyjson::to_string(header, pyjson::Style::Compact)
}

impl Dxnn {
    /// A new file with the given top-level header fields; `data` sections are added afterwards.
    pub fn new(hw_config: Value) -> Self {
        let header = json!({
            "schema_version": 1,
            "version": FORMAT_VERSION,
            "payload_offset": 0,
            "payload_size": 0,
            "hw_config": hw_config,
            "data": {},
        });
        Dxnn { header, sections: Vec::new(), order: Vec::new(), flags: 0 }
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < PRELUDE_SIZE {
            return fmt_err("shorter than the prelude");
        }
        if &raw[0..4] != MAGIC {
            return fmt_err("bad magic");
        }
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let version = u32_at(4);
        let length = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let crc = u32_at(16);
        let flags = u32_at(20);
        if version != FORMAT_VERSION {
            return fmt_err(format!("format version {version}"));
        }
        if raw[24..32].iter().any(|&b| b != 0) {
            return fmt_err("reserved prelude bytes are not zero");
        }
        if length > MAX_HEADER_BYTES || PRELUDE_SIZE as u64 + length > raw.len() as u64 {
            return fmt_err("header length out of range");
        }
        let text = &raw[PRELUDE_SIZE..PRELUDE_SIZE + length as usize];
        if crc32fast::hash(text) != crc {
            return fmt_err("header CRC mismatch");
        }
        let header: Value = serde_json::from_slice(text)?;
        if header_text(&header).as_bytes() != text {
            return fmt_err("header JSON is not in canonical compact form");
        }
        let base =
            usize::try_from(u64_field(&header, "payload_offset")?).map_err(|_| Error::Format("payload offset out of range".into()))?;
        let size = usize::try_from(u64_field(&header, "payload_size")?).map_err(|_| Error::Format("payload size out of range".into()))?;
        if Some(base) != PRELUDE_SIZE.checked_add(length as usize) || base.checked_add(size) != Some(raw.len()) {
            return fmt_err("payload extent does not match the file");
        }
        let payload = &raw[base..];
        let data = header.get("data").ok_or_else(|| Error::Format("no data object".into()))?;
        let mut sections = Vec::new();
        let mut placed = Vec::new();
        for path in section_paths(data) {
            let d = descriptor(data, &path).unwrap();
            let (off, sz) = (u64_field(d, "offset")?, u64_field(d, "size")?);
            let end = off.checked_add(sz).filter(|&e| e <= payload.len() as u64);
            let (Some(_), Ok(off), Ok(sz)) = (end, usize::try_from(off), usize::try_from(sz)) else {
                return fmt_err(format!("section {} exceeds the payload", path.join("/")));
            };
            if off + sz > payload.len() {
                return fmt_err(format!("section {} exceeds the payload", path.join("/")));
            }
            if sz > 0 {
                placed.push((off, path.clone()));
            }
            sections.push((path, payload[off..off + sz].to_vec()));
        }
        placed.sort();
        let mut cursor = 0;
        for (off, path) in &placed {
            if *off != cursor {
                return fmt_err(format!("gap or overlap before section {}", path.join("/")));
            }
            cursor += sections.iter().find(|(p, _)| p == path).map(|(_, b)| b.len()).unwrap();
        }
        if cursor != payload.len() {
            return fmt_err("payload bytes outside any section");
        }
        let order = placed.into_iter().map(|(_, p)| p).collect();
        Ok(Dxnn { header, sections, order, flags })
    }

    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub fn paths(&self) -> impl Iterator<Item = &SectionPath> {
        self.sections.iter().map(|(p, _)| p)
    }

    pub fn order(&self) -> &[SectionPath] {
        &self.order
    }

    pub fn section(&self, path: &[&str]) -> Option<&[u8]> {
        self.sections.iter().find(|(p, _)| p.iter().map(String::as_str).eq(path.iter().copied())).map(|(_, b)| b.as_slice())
    }

    pub fn section_json(&self, path: &[&str]) -> Option<Value> {
        self.section(path).and_then(|b| serde_json::from_slice(b).ok())
    }

    /// Add or replace a section. New sections are appended to the payload order.
    pub fn set_section(&mut self, path: &[&str], kind: Kind, bytes: Vec<u8>) {
        let path: SectionPath = path.iter().map(|s| s.to_string()).collect();
        let data = self.header.as_object_mut().unwrap().entry("data").or_insert_with(|| Value::Object(Map::new()));
        let mut node = data;
        for k in &path[..path.len() - 1] {
            node = node.as_object_mut().unwrap().entry(k.clone()).or_insert_with(|| Value::Object(Map::new()));
        }
        node.as_object_mut()
            .unwrap()
            .entry(path.last().unwrap().clone())
            .or_insert_with(|| json!({"type": kind.as_str(), "offset": 0, "size": 0}));
        let placed = self.order.contains(&path);
        if !bytes.is_empty() && !placed {
            self.order.push(path.clone());
        } else if bytes.is_empty() && placed {
            self.order.retain(|p| p != &path);
        }
        match self.sections.iter_mut().find(|(p, _)| *p == path) {
            Some((_, b)) => *b = bytes,
            None => self.sections.push((path, bytes)),
        }
    }

    /// Remove a section if present, cleaning up its descriptor under `data` and payload order.
    pub fn remove_section(&mut self, path: &[&str]) -> bool {
        let target: SectionPath = path.iter().map(|s| s.to_string()).collect();
        let before = self.sections.len();
        self.sections.retain(|(p, _)| *p != target);
        self.order.retain(|p| *p != target);
        if let Some(data) = self.header.as_object_mut().and_then(|h| h.get_mut("data"))
            && let Some((last, parents)) = target.split_last()
        {
            let mut node = Some(data);
            for k in parents {
                node = node.and_then(|v| v.as_object_mut()).and_then(|m| m.get_mut(k));
            }
            if let Some(map) = node.and_then(|v| v.as_object_mut()) {
                map.remove(last);
            }
        }
        self.sections.len() != before
    }

    /// Ensure an (empty) object exists at `path` under `data` without a section in it.
    pub fn set_object(&mut self, path: &[&str]) {
        let data = self.header.as_object_mut().unwrap().entry("data").or_insert_with(|| Value::Object(Map::new()));
        let mut node = data;
        for k in path {
            node = node.as_object_mut().unwrap().entry(k.to_string()).or_insert_with(|| Value::Object(Map::new()));
        }
    }

    fn encode(&mut self, header_limit: u64) -> Result<Vec<u8>> {
        // Keep the sections borrowed until the final header fixes the payload offset.
        let mut payload = Vec::with_capacity(self.order.len());
        let mut payload_size = 0usize;
        for path in &self.order {
            let bytes = &self.sections.iter().find(|(p, _)| p == path).unwrap().1;
            let d = descriptor_mut(self.header.get_mut("data").unwrap(), path).unwrap();
            d["offset"] = json!(payload_size);
            d["size"] = json!(bytes.len());
            payload_size += bytes.len();
            payload.push(bytes);
        }
        // Empty sections keep the offset they were read or created with (0 for new ones; some
        // reference files give an empty weight section the offset where it would start).
        for (path, bytes) in &self.sections {
            if bytes.is_empty() {
                let d = descriptor_mut(self.header.get_mut("data").unwrap(), path).unwrap();
                d["size"] = json!(0);
            }
        }
        self.header["payload_size"] = json!(payload_size);
        // payload_offset is part of the header it measures: iterate to a fixed point.
        self.header["payload_offset"] = json!(PRELUDE_SIZE);
        let mut text = header_text(&self.header);
        for _ in 0..8 {
            let want = PRELUDE_SIZE + text.len();
            if self.header["payload_offset"].as_u64() == Some(want as u64) {
                break;
            }
            self.header["payload_offset"] = json!(want);
            text = header_text(&self.header);
        }
        if text.len() as u64 > header_limit {
            return fmt_err("header length out of range");
        }
        let mut out = Vec::with_capacity(PRELUDE_SIZE + text.len() + payload_size);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(&crc32fast::hash(text.as_bytes()).to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(text.as_bytes());
        for section in payload {
            out.extend_from_slice(section);
        }
        Ok(out)
    }

    pub fn to_bytes(&mut self) -> Vec<u8> {
        self.encode(u64::MAX).expect("unbounded in-memory header")
    }

    pub fn write(&mut self, path: impl AsRef<Path>) -> Result<()> {
        Ok(std::fs::write(path, self.encode(MAX_HEADER_BYTES)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Dxnn {
        let mut d = Dxnn::new(json!({"chip_version": "X", "mac": 1, "is_unsigned": false}));
        d.set_section(&["merged_model"], Kind::Bytes, vec![]);
        d.set_section(&["vis", "g"], Kind::Bytes, vec![1, 2, 3]);
        d.set_section(&["cfg"], Kind::Str, b"{}".to_vec());
        d
    }

    #[test]
    fn round_trip() {
        let mut d = sample();
        let raw = d.to_bytes();
        let mut back = Dxnn::from_bytes(&raw).unwrap();
        assert_eq!(back.to_bytes(), raw);
        assert_eq!(back.section(&["vis", "g"]).unwrap(), &[1, 2, 3]);
        assert_eq!(back.section(&["cfg"]).unwrap(), b"{}");
        assert_eq!(back.header["data"]["merged_model"]["offset"], 0);
    }

    #[test]
    fn file_header_limit_is_inclusive() {
        let mut d = sample();
        d.header["pad"] = json!("");
        // Fix the decimal width of payload_offset before sizing the padding.
        d.header["payload_offset"] = json!(PRELUDE_SIZE + (16 << 20));
        let pad = (16 << 20) - header_text(&d.header).len();
        d.header["pad"] = json!("x".repeat(pad));
        let mut raw = d.encode(MAX_HEADER_BYTES).unwrap();
        assert_eq!(raw.len(), PRELUDE_SIZE + (16 << 20) + 5);
        assert!(Dxnn::from_bytes(&raw).is_ok());
        raw[8..16].copy_from_slice(&((16u64 << 20) + 1).to_le_bytes());
        assert!(Dxnn::from_bytes(&raw).unwrap_err().to_string().contains("header length"));
        d.header["pad"] = json!("x".repeat(pad + 1));
        assert!(d.encode(MAX_HEADER_BYTES).is_err());
    }

    #[test]
    fn rejects_bad_crc() {
        let mut raw = sample().to_bytes();
        raw[PRELUDE_SIZE + 3] ^= 1;
        assert!(Dxnn::from_bytes(&raw).is_err());
    }

    #[test]
    fn replace_resizes() {
        let mut d = sample();
        d.set_section(&["vis", "g"], Kind::Bytes, vec![9; 1000]);
        let raw = d.to_bytes();
        let back = Dxnn::from_bytes(&raw).unwrap();
        assert_eq!(back.section(&["vis", "g"]).unwrap().len(), 1000);
        assert_eq!(back.header["data"]["cfg"]["offset"], 1000);
    }
}
