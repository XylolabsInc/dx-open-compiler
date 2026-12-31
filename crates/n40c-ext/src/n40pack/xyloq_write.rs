// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Streaming XyloQ 1.0 writer for `.n40pack` bundles.
//!
//! # Row Naming and Manifest Layout
//!
//! This writer shares every constant and row-naming helper with the `npu40-ext` runtime reader
//! via [`crate::xyloq_layout`]:
//!
//! - Every stored bundle item is written as an inline (`part = 0`) opaque `"blob"` row with
//!   empty shape (`shape = []`), streamed into `xyloq::Writer` in strictly increasing ASCII order
//!   of row name without buffering the entire model in memory.
//! - [`MANIFEST_ROW_NAME`] (`"n40pack:manifest"`): UTF-8 JSON of `N40PackManifest` normalized to
//!   uncompressed storage (`compression = "none"`, `stored_len = raw_len`, `comp_len = raw_len`,
//!   `file_offset = 0`), preserving every semantic entry field (`name`, `kind`, `dtype`, `shape`,
//!   `raw_len`, `crc32`, `sha256`, `chunk_range`, `npu_ddr_addr`), `stream_chunks`,
//!   `expert_table`, `xylo_ext`, and `required_features`.
//! - Each non-empty `manifest.entries[i]` (`raw_len > 0`) is written under
//!   [`entry_row_name`]`(i, entry.kind.to_code(), &entry.name)` (`{scope}:e{i:06}_{sanitized}`).
//! - Each non-empty `manifest.expert_table.experts` entry (`raw_len > 0`) is written under
//!   [`expert_row_name`]`(layer_idx, expert_idx)` (`moe:l{layer:04}_e{expert:04}`).
//! - Zero-byte entries and experts (`raw_len == 0`) have no XyloQ row because XyloQ requires row
//!   lengths in `1..=2^40`; they are recorded in `n40pack:manifest` and read back as empty bytes.
//! - The XyloQ manifest JSON sets:
//!   - `requires`: `{"xyloq/core": [1, "1.0"]}`, `optional`: `{}`, `programs`: `{}`
//!   - `graph`: minimal Core 1 passthrough entry [`GRAPH_ENTRY_ID`] (`"npu40_bundle"`)
//!   - `assets`: [`MANIFEST_ASSET_ID`] (`"n40pack_manifest"`) -> `["data/json", 1, "n40pack:manifest"]`,
//!     plus optional [`TOKENIZER_ASSET_ID`] (`"tokenizer"`) and [`TEMPLATE_ASSET_ID`] (`"template"`)
//!     pointing to the first non-empty tokenizer / chat template row if present
//!   - `extra`: [`EXTRA_FORMAT_KEY`] (`"npu40-n40pack-v1"`), [`EXTRA_MANIFEST_ROW_KEY`]
//!     (`"n40pack:manifest"`), [`EXTRA_VERSION_KEY`], [`EXTRA_FLAGS_KEY`] (with
//!     `FLAG_COMPRESSED_CHUNKS` cleared), and [`EXTRA_RESERVED_KEY`].

use std::io::Write;

use serde_json::json;

use super::rewrite::Payload;
use super::*;
use crate::xyloq_layout::{
    EXTRA_FLAGS_KEY, EXTRA_FORMAT_KEY, EXTRA_MANIFEST_ROW_KEY, EXTRA_RESERVED_KEY,
    EXTRA_VERSION_KEY, FORMAT_TAG, GRAPH_ENTRY_ID, MANIFEST_ASSET_FORMAT, MANIFEST_ASSET_ID,
    MANIFEST_ROW_NAME, TEMPLATE_ASSET_FORMAT, TEMPLATE_ASSET_ID, TOKENIZER_ASSET_FORMAT,
    TOKENIZER_ASSET_ID, entry_row_name, expert_row_name,
};

const STREAM_BUF_BYTES: usize = 1024 * 1024;

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn build_xyloq_manifest(
    version: u16,
    flags: u16,
    reserved: u32,
    tokenizer_row: Option<&str>,
    template_row: Option<&str>,
) -> xyloq::Value {
    let mut assets = serde_json::Map::new();
    assets.insert(
        MANIFEST_ASSET_ID.to_owned(),
        json!([MANIFEST_ASSET_FORMAT, 1, MANIFEST_ROW_NAME]),
    );
    if let Some(row) = tokenizer_row {
        assets.insert(
            TOKENIZER_ASSET_ID.to_owned(),
            json!([TOKENIZER_ASSET_FORMAT, 1, row]),
        );
    }
    if let Some(row) = template_row {
        assets.insert(
            TEMPLATE_ASSET_ID.to_owned(),
            json!([TEMPLATE_ASSET_FORMAT, 1, row]),
        );
    }

    let mut extra = serde_json::Map::new();
    extra.insert(EXTRA_FORMAT_KEY.to_owned(), json!(FORMAT_TAG));
    extra.insert(EXTRA_MANIFEST_ROW_KEY.to_owned(), json!(MANIFEST_ROW_NAME));
    extra.insert(EXTRA_VERSION_KEY.to_owned(), json!(version));
    extra.insert(
        EXTRA_FLAGS_KEY.to_owned(),
        json!(flags & !FLAG_COMPRESSED_CHUNKS),
    );
    extra.insert(EXTRA_RESERVED_KEY.to_owned(), json!(reserved));

    let mut functions = serde_json::Map::new();
    functions.insert(
        GRAPH_ENTRY_ID.to_owned(),
        json!({
            "in": [["x", "u8"]],
            "body": [],
            "out": ["x"]
        }),
    );

    let mut entries = serde_json::Map::new();
    entries.insert(
        GRAPH_ENTRY_ID.to_owned(),
        json!({
            "fn": GRAPH_ENTRY_ID,
            "in": [["x", "u8", [1], "byte"]],
            "out": [["y", "u8", [1], "byte"]],
            "bounds": {},
            "read": [],
            "write": []
        }),
    );

    json!({
        "requires": {
            "xyloq/core": [1, "1.0"]
        },
        "optional": {},
        "graph": {
            "sets": {},
            "functions": functions,
            "entries": entries,
            "states": {},
            "resources": {}
        },
        "assets": assets,
        "programs": {},
        "extra": extra
    })
}

fn normalize_manifest_for_xyloq(manifest: &mut N40PackManifest) {
    for entry in &mut manifest.entries {
        entry.compression = CompressionKind::None;
        entry.stored_len = entry.raw_len;
    }
    for chunk in &mut manifest.stream_chunks.chunks {
        chunk.compression = CompressionKind::None;
        chunk.comp_len = chunk.raw_len;
        chunk.file_offset = 0;
    }
    if let Some(table) = &mut manifest.expert_table {
        for expert in &mut table.experts {
            expert.compression = CompressionKind::None;
            expert.comp_len = expert.raw_len;
            expert.file_offset = 0;
        }
    }
}

/// Streams raw uncompressed bytes from a slice of [`EncodedStreamChunk`]s, decompressing at most
/// one chunk at a time.
struct EncodedChunksReader<'a> {
    chunks: &'a [EncodedStreamChunk],
    next_idx: usize,
    current: Cow<'a, [u8]>,
    offset: usize,
}

impl<'a> EncodedChunksReader<'a> {
    fn new(chunks: &'a [EncodedStreamChunk]) -> Self {
        Self {
            chunks,
            next_idx: 0,
            current: Cow::Borrowed(&[]),
            offset: 0,
        }
    }
}

impl Read for EncodedChunksReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.offset < self.current.len() {
                let avail = &self.current[self.offset..];
                let n = avail.len().min(buf.len());
                buf[..n].copy_from_slice(&avail[..n]);
                self.offset += n;
                return Ok(n);
            }
            let Some(chunk) = self.chunks.get(self.next_idx) else {
                return Ok(0);
            };
            self.next_idx += 1;
            self.offset = 0;
            self.current = if chunk.compression == CompressionKind::None {
                Cow::Borrowed(chunk.stored_bytes.as_slice())
            } else {
                let decoded = decode_payload(
                    Cow::Borrowed(chunk.stored_bytes.as_slice()),
                    chunk.raw_len as usize,
                    chunk.compression,
                )
                .map_err(|e| io::Error::other(e.to_string()))?;
                Cow::Owned(decoded)
            };
        }
    }
}

enum ActiveSpan<'a> {
    Slice {
        toc_id: u32,
        bytes: &'a [u8],
        offset: usize,
        expected_crc32: u32,
        crc: crc32fast::Hasher,
    },
    PackFile {
        toc_id: u32,
        file: &'a Mutex<File>,
        file_offset: u64,
        remaining: u64,
        expected_crc32: u32,
        crc: crc32fast::Hasher,
        buffered: usize,
        pos: usize,
    },
    StagedFile {
        toc_id: u32,
        file_offset: u64,
        remaining: u64,
        expected_crc32: u32,
        crc: crc32fast::Hasher,
        buffered: usize,
        pos: usize,
    },
    Decoded {
        bytes: Vec<u8>,
        offset: usize,
    },
}

/// Streams raw uncompressed bytes across one or more [`TocEntry`] spans backed by a source
/// `.n40pack` (slice or file) and optional rewrite staging file.
struct SpanStreamReader<'r, 'a> {
    toc: &'r [TocEntry],
    payloads: &'r [Payload<'a>],
    staging: Option<&'r mut File>,
    span_indices: Vec<u32>,
    next_span: usize,
    active: Option<ActiveSpan<'a>>,
    buf: Vec<u8>,
}

impl<'r, 'a> SpanStreamReader<'r, 'a> {
    fn new(
        toc: &'r [TocEntry],
        payloads: &'r [Payload<'a>],
        staging: Option<&'r mut File>,
        span_indices: Vec<u32>,
    ) -> Self {
        Self {
            toc,
            payloads,
            staging,
            span_indices,
            next_span: 0,
            active: None,
            buf: Vec::new(),
        }
    }

    fn read_stored_span(
        payload: &Payload<'a>,
        stored_len: u64,
        staging: &mut Option<&'r mut File>,
    ) -> io::Result<Cow<'a, [u8]>> {
        let len_usize = usize::try_from(stored_len)
            .map_err(|_| io::Error::other("N40P span exceeds address space"))?;
        match payload {
            Payload::Pack(PackSource::Slice(raw), offset) => {
                let start = usize::try_from(*offset)
                    .map_err(|_| io::Error::other("N40P offset exceeds address space"))?;
                let end = start
                    .checked_add(len_usize)
                    .ok_or_else(|| io::Error::other("N40P span overflow"))?;
                raw.get(start..end)
                    .map(Cow::Borrowed)
                    .ok_or_else(|| io::Error::other("truncated N40P slice span"))
            }
            Payload::Pack(PackSource::File { file, len }, offset) => {
                if *offset > *len || stored_len > *len - *offset {
                    return Err(io::Error::other("truncated N40P file span"));
                }
                let mut f = file
                    .lock()
                    .map_err(|e| io::Error::other(e.to_string()))?;
                f.seek(SeekFrom::Start(*offset))?;
                let mut out = vec![0u8; len_usize];
                f.read_exact(&mut out)?;
                Ok(Cow::Owned(out))
            }
            Payload::Staged(offset) => {
                let f = staging
                    .as_deref_mut()
                    .ok_or_else(|| io::Error::other("missing staged N40P payloads"))?;
                f.seek(SeekFrom::Start(*offset))?;
                let mut out = vec![0u8; len_usize];
                f.read_exact(&mut out)?;
                Ok(Cow::Owned(out))
            }
        }
    }

    fn open_next_span(&mut self) -> io::Result<bool> {
        while let Some(&toc_idx) = self.span_indices.get(self.next_span) {
            self.next_span += 1;
            let toc = self
                .toc
                .get(toc_idx as usize)
                .ok_or_else(|| io::Error::other(format!("TOC index {toc_idx} out of bounds")))?;
            let payload = self
                .payloads
                .get(toc_idx as usize)
                .ok_or_else(|| io::Error::other(format!("payload {toc_idx} out of bounds")))?;

            if toc.compression == CompressionKind::None {
                if toc.stored_len != toc.raw_len {
                    return Err(io::Error::other(format!(
                        "TOC[{}] uncompressed length mismatch: stored {}, raw {}",
                        toc.entry_id, toc.stored_len, toc.raw_len
                    )));
                }
                if toc.raw_len == 0 {
                    let crc = crc32fast::hash(&[]);
                    if crc != toc.stored_crc32 {
                        return Err(io::Error::other(format!(
                            "TOC[{}] CRC-32 mismatch: expected 0x{:08x}, computed 0x{:08x}",
                            toc.entry_id, toc.stored_crc32, crc
                        )));
                    }
                    continue;
                }
                let span = match payload {
                    Payload::Pack(PackSource::Slice(raw), offset) => {
                        let start = usize::try_from(*offset)
                            .map_err(|_| io::Error::other("N40P offset exceeds address space"))?;
                        let len = usize::try_from(toc.stored_len)
                            .map_err(|_| io::Error::other("N40P span exceeds address space"))?;
                        let end = start
                            .checked_add(len)
                            .ok_or_else(|| io::Error::other("N40P span overflow"))?;
                        let bytes = raw
                            .get(start..end)
                            .ok_or_else(|| io::Error::other("truncated N40P slice span"))?;
                        ActiveSpan::Slice {
                            toc_id: toc.entry_id,
                            bytes,
                            offset: 0,
                            expected_crc32: toc.stored_crc32,
                            crc: crc32fast::Hasher::new(),
                        }
                    }
                    Payload::Pack(PackSource::File { file, len }, offset) => {
                        if *offset > *len || toc.stored_len > *len - *offset {
                            return Err(io::Error::other("truncated N40P file span"));
                        }
                        if self.buf.is_empty() {
                            self.buf.resize(STREAM_BUF_BYTES, 0);
                        }
                        ActiveSpan::PackFile {
                            toc_id: toc.entry_id,
                            file,
                            file_offset: *offset,
                            remaining: toc.stored_len,
                            expected_crc32: toc.stored_crc32,
                            crc: crc32fast::Hasher::new(),
                            buffered: 0,
                            pos: 0,
                        }
                    }
                    Payload::Staged(offset) => {
                        if self.staging.is_none() {
                            return Err(io::Error::other("missing staged N40P payloads"));
                        }
                        if self.buf.is_empty() {
                            self.buf.resize(STREAM_BUF_BYTES, 0);
                        }
                        ActiveSpan::StagedFile {
                            toc_id: toc.entry_id,
                            file_offset: *offset,
                            remaining: toc.stored_len,
                            expected_crc32: toc.stored_crc32,
                            crc: crc32fast::Hasher::new(),
                            buffered: 0,
                            pos: 0,
                        }
                    }
                };
                self.active = Some(span);
                return Ok(true);
            }

            let stored = Self::read_stored_span(payload, toc.stored_len, &mut self.staging)?;
            let stored_crc = crc32_bytes(&stored);
            if stored_crc != toc.stored_crc32 {
                return Err(io::Error::other(format!(
                    "TOC[{}] stored CRC-32 mismatch: expected 0x{:08x}, computed 0x{:08x}",
                    toc.entry_id, toc.stored_crc32, stored_crc
                )));
            }
            let decoded = decode_payload(stored, toc.raw_len as usize, toc.compression)
                .map_err(|e| io::Error::other(e.to_string()))?;
            let raw_crc = crc32_bytes(&decoded);
            if raw_crc != toc.raw_crc32 {
                return Err(io::Error::other(format!(
                    "TOC[{}] raw CRC-32 mismatch: expected 0x{:08x}, computed 0x{:08x}",
                    toc.entry_id, toc.raw_crc32, raw_crc
                )));
            }
            if !decoded.is_empty() {
                self.active = Some(ActiveSpan::Decoded {
                    bytes: decoded,
                    offset: 0,
                });
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl Read for SpanStreamReader<'_, '_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            if self.active.is_none() && !self.open_next_span()? {
                return Ok(0);
            }
            let mut finished = false;
            let mut copied = 0usize;
            if let Some(span) = self.active.as_mut() {
                match span {
                    ActiveSpan::Slice {
                        toc_id,
                        bytes,
                        offset,
                        expected_crc32,
                        crc,
                    } => {
                        let avail = &bytes[*offset..];
                        let n = avail.len().min(out.len());
                        out[..n].copy_from_slice(&avail[..n]);
                        crc.update(&avail[..n]);
                        *offset += n;
                        copied = n;
                        if *offset == bytes.len() {
                            let computed = std::mem::replace(crc, crc32fast::Hasher::new()).finalize();
                            if computed != *expected_crc32 {
                                return Err(io::Error::other(format!(
                                    "TOC[{toc_id}] CRC-32 mismatch: expected 0x{:08x}, computed 0x{computed:08x}",
                                    *expected_crc32
                                )));
                            }
                            finished = true;
                        }
                    }
                    ActiveSpan::PackFile {
                        toc_id,
                        file,
                        file_offset,
                        remaining,
                        expected_crc32,
                        crc,
                        buffered,
                        pos,
                    } => {
                        if *pos == *buffered {
                            if *remaining == 0 {
                                let computed = std::mem::replace(crc, crc32fast::Hasher::new()).finalize();
                                if computed != *expected_crc32 {
                                    return Err(io::Error::other(format!(
                                        "TOC[{toc_id}] CRC-32 mismatch: expected 0x{:08x}, computed 0x{computed:08x}",
                                        *expected_crc32
                                    )));
                                }
                                finished = true;
                            } else {
                                let to_read = (*remaining).min(self.buf.len() as u64) as usize;
                                let mut f = file
                                    .lock()
                                    .map_err(|e| io::Error::other(e.to_string()))?;
                                f.seek(SeekFrom::Start(*file_offset))?;
                                f.read_exact(&mut self.buf[..to_read])?;
                                crc.update(&self.buf[..to_read]);
                                *file_offset += to_read as u64;
                                *remaining -= to_read as u64;
                                *buffered = to_read;
                                *pos = 0;
                            }
                        }
                        if !finished {
                            let avail = &self.buf[*pos..*buffered];
                            let n = avail.len().min(out.len());
                            out[..n].copy_from_slice(&avail[..n]);
                            *pos += n;
                            copied = n;
                            if *pos == *buffered && *remaining == 0 {
                                let computed = std::mem::replace(crc, crc32fast::Hasher::new()).finalize();
                                if computed != *expected_crc32 {
                                    return Err(io::Error::other(format!(
                                        "TOC[{toc_id}] CRC-32 mismatch: expected 0x{:08x}, computed 0x{computed:08x}",
                                        *expected_crc32
                                    )));
                                }
                                finished = true;
                            }
                        }
                    }
                    ActiveSpan::StagedFile {
                        toc_id,
                        file_offset,
                        remaining,
                        expected_crc32,
                        crc,
                        buffered,
                        pos,
                    } => {
                        if *pos == *buffered {
                            if *remaining == 0 {
                                let computed = std::mem::replace(crc, crc32fast::Hasher::new()).finalize();
                                if computed != *expected_crc32 {
                                    return Err(io::Error::other(format!(
                                        "TOC[{toc_id}] CRC-32 mismatch: expected 0x{:08x}, computed 0x{computed:08x}",
                                        *expected_crc32
                                    )));
                                }
                                finished = true;
                            } else {
                                let to_read = (*remaining).min(self.buf.len() as u64) as usize;
                                let f = self
                                    .staging
                                    .as_deref_mut()
                                    .ok_or_else(|| io::Error::other("missing staged payloads"))?;
                                f.seek(SeekFrom::Start(*file_offset))?;
                                f.read_exact(&mut self.buf[..to_read])?;
                                crc.update(&self.buf[..to_read]);
                                *file_offset += to_read as u64;
                                *remaining -= to_read as u64;
                                *buffered = to_read;
                                *pos = 0;
                            }
                        }
                        if !finished {
                            let avail = &self.buf[*pos..*buffered];
                            let n = avail.len().min(out.len());
                            out[..n].copy_from_slice(&avail[..n]);
                            *pos += n;
                            copied = n;
                            if *pos == *buffered && *remaining == 0 {
                                let computed = std::mem::replace(crc, crc32fast::Hasher::new()).finalize();
                                if computed != *expected_crc32 {
                                    return Err(io::Error::other(format!(
                                        "TOC[{toc_id}] CRC-32 mismatch: expected 0x{:08x}, computed 0x{computed:08x}",
                                        *expected_crc32
                                    )));
                                }
                                finished = true;
                            }
                        }
                    }
                    ActiveSpan::Decoded { bytes, offset } => {
                        let avail = &bytes[*offset..];
                        let n = avail.len().min(out.len());
                        out[..n].copy_from_slice(&avail[..n]);
                        *offset += n;
                        copied = n;
                        if *offset == bytes.len() {
                            finished = true;
                        }
                    }
                }
            }
            if finished {
                self.active = None;
            }
            if copied > 0 {
                return Ok(copied);
            }
        }
    }
}

impl N40PackBuilder {
    /// Stream the bundle directly into a XyloQ 1.0 `.xyloq` file.
    ///
    /// Called automatically by [`Self::write_to_file`] when `path` ends in `.xyloq`.
    pub fn write_xyloq_file(self, path: &Path) -> Result<usize> {
        let timer = Stage::PackAssembly.start();
        enum BuilderRow {
            Manifest,
            Entry(usize),
            Expert(usize),
        }

        let mut entry_metas = Vec::with_capacity(self.entries.len());
        let mut stream_chunk_descs = Vec::new();
        let mut toc_cursor = 0u32;
        let mut planned: Vec<(String, u64, BuilderRow)> = Vec::new();
        let mut tokenizer_row: Option<String> = None;
        let mut template_row: Option<String> = None;

        for (entry_idx, ent) in self.entries.iter().enumerate() {
            let first_toc_idx = toc_cursor;
            let first_chunk_idx = stream_chunk_descs.len() as u32;
            for chunk in &ent.chunks {
                let toc_idx = toc_cursor;
                toc_cursor += 1;
                let chunk_idx = stream_chunk_descs.len() as u32;
                stream_chunk_descs.push(StreamChunkDesc {
                    chunk_index: chunk_idx,
                    toc_index: toc_idx,
                    entry_name: ent.name.clone(),
                    logical_offset: chunk.logical_offset,
                    file_offset: 0,
                    comp_len: chunk.raw_len,
                    raw_len: chunk.raw_len,
                    compression: CompressionKind::None,
                    crc32: chunk.raw_crc32,
                    sha256: hex_encode(&chunk.raw_sha256),
                });
            }
            let chunk_count = (stream_chunk_descs.len() as u32) - first_chunk_idx;
            entry_metas.push(BundleEntryMeta {
                toc_index: first_toc_idx,
                name: ent.name.clone(),
                kind: ent.kind,
                dtype: ent.dtype,
                shape: ent.shape.clone(),
                compression: CompressionKind::None,
                raw_len: ent.raw_len,
                stored_len: ent.raw_len,
                crc32: ent.raw_crc32,
                sha256: hex_encode(&ent.raw_sha256),
                chunk_range: Some([first_chunk_idx, chunk_count]),
                npu_ddr_addr: ent.npu_ddr_addr,
            });
            if ent.raw_len > 0 {
                let row_name = entry_row_name(entry_idx, ent.kind.to_code(), &ent.name);
                if ent.kind == EntryKind::Tokenizer && tokenizer_row.is_none() {
                    tokenizer_row = Some(row_name.clone());
                } else if ent.kind == EntryKind::ChatTemplate && template_row.is_none() {
                    template_row = Some(row_name.clone());
                }
                planned.push((row_name, ent.raw_len, BuilderRow::Entry(entry_idx)));
            }
        }

        let expert_table = self.experts.as_ref().map(|eb| {
            let mut expert_entries = Vec::with_capacity(eb.pending.len());
            for (ex_idx, ex) in eb.pending.iter().enumerate() {
                let toc_idx = toc_cursor;
                toc_cursor += 1;
                expert_entries.push(ExpertEntry {
                    layer_idx: ex.layer_idx,
                    expert_idx: ex.expert_idx,
                    toc_index: toc_idx,
                    file_offset: 0,
                    comp_len: ex.raw_len,
                    raw_len: ex.raw_len,
                    npu_ddr_size: ex.npu_ddr_size,
                    compression: CompressionKind::None,
                    crc32: ex.raw_crc32,
                    sha256: hex_encode(&ex.raw_sha256),
                });
                if ex.raw_len > 0 {
                    let row_name = expert_row_name(ex.layer_idx, ex.expert_idx);
                    planned.push((row_name, ex.raw_len, BuilderRow::Expert(ex_idx)));
                }
            }
            ExpertTable {
                num_layers: eb.num_layers,
                num_experts_per_layer: eb.num_experts_per_layer,
                hot_ddr_budget_bytes: eb.hot_ddr_budget_bytes,
                slot_stride_bytes: eb.slot_stride_bytes,
                experts: expert_entries,
            }
        });

        let mut flags = 0u16;
        if !stream_chunk_descs.is_empty() {
            flags |= FLAG_HAS_STREAM_CHUNKS;
        }
        if expert_table.is_some() {
            flags |= FLAG_HAS_EXPERT_TABLE;
        }
        if !self.xylo_ext.is_empty() {
            flags |= FLAG_HAS_XYLO_EXT;
        }
        if self.required_features.contains(FEATURE_HADAMARD_BLOCK_V1) {
            flags |= FLAG_HAS_HADAMARD_ROTATION;
        }
        if self.required_features.contains(FEATURE_A16_S8S8_V1) {
            flags |= FLAG_HAS_A16_ACTIVATIONS;
        }
        if self.required_features.contains(FEATURE_BATCHED_GEMM_V1) {
            flags |= FLAG_HAS_BATCHED_PREFILL;
        }
        let format_version = if self.required_features.is_empty() {
            N40P_VERSION
        } else {
            N40P_VERSION_EXTENDED
        };

        let manifest = N40PackManifest {
            format_version,
            bundle_name: self.bundle_name,
            default_chunk_bytes: self.chunk_bytes,
            xylo_ext: self.xylo_ext,
            entries: entry_metas,
            stream_chunks: StreamChunkTable {
                max_chunk_bytes: self.chunk_bytes,
                chunks: stream_chunk_descs,
            },
            expert_table,
            required_features: self.required_features.into_iter().collect(),
        };
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        planned.push((
            MANIFEST_ROW_NAME.to_owned(),
            manifest_bytes.len() as u64,
            BuilderRow::Manifest,
        ));
        planned.sort_by(|a, b| a.0.cmp(&b.0));

        ensure_parent_dir(path)?;
        let mut writer = xyloq::Writer::new(path, xyloq::DEFAULT_BUDGET)?;
        for (row_name, length, source) in planned {
            let spec = xyloq::RowSpec {
                name: &row_name,
                dtype: "blob",
                shape: &[],
                part: 0,
                length,
            };
            match source {
                BuilderRow::Manifest => {
                    writer.add_row(spec, io::Cursor::new(manifest_bytes.as_slice()))?;
                }
                BuilderRow::Entry(idx) => {
                    let reader = EncodedChunksReader::new(&self.entries[idx].chunks);
                    writer.add_row(spec, reader)?;
                }
                BuilderRow::Expert(idx) => {
                    let ex = &self.experts.as_ref().expect("expert table").pending[idx];
                    if ex.compression == CompressionKind::None {
                        writer.add_row(spec, io::Cursor::new(ex.stored_bytes.as_slice()))?;
                    } else {
                        let decoded = decode_payload(
                            Cow::Borrowed(ex.stored_bytes.as_slice()),
                            ex.raw_len as usize,
                            ex.compression,
                        )?;
                        writer.add_row(spec, io::Cursor::new(decoded))?;
                    }
                }
            }
        }

        let xyloq_manifest = build_xyloq_manifest(
            format_version,
            flags,
            0,
            tokenizer_row.as_deref(),
            template_row.as_deref(),
        );
        let reader = writer.finish(xyloq_manifest, None)?;
        let written = usize::try_from(reader.file_bytes())
            .map_err(|_| ExtError::Validation("XyloQ file length exceeds usize".into()))?;
        timer.finish(written);
        Ok(written)
    }
}

/// Stream an already-built `.n40pack` reader (slice- or file-backed) directly into a XyloQ 1.0
/// file without duplicating the whole bundle in memory.
pub fn write_n40pack_reader_to_xyloq(reader: &N40PackReader<'_>, path: &Path) -> Result<usize> {
    enum ReaderRow {
        Manifest,
        Spans(Vec<u32>),
    }

    let mut manifest = reader.manifest.clone();
    normalize_manifest_for_xyloq(&mut manifest);
    let manifest_bytes = serde_json::to_vec(&manifest)?;

    let mut planned: Vec<(String, u64, ReaderRow)> = Vec::new();
    let mut tokenizer_row: Option<String> = None;
    let mut template_row: Option<String> = None;

    for (entry_idx, entry) in reader.manifest.entries.iter().enumerate() {
        if entry.raw_len == 0 {
            continue;
        }
        let row_name = entry_row_name(entry_idx, entry.kind.to_code(), &entry.name);
        if entry.kind == EntryKind::Tokenizer && tokenizer_row.is_none() {
            tokenizer_row = Some(row_name.clone());
        } else if entry.kind == EntryKind::ChatTemplate && template_row.is_none() {
            template_row = Some(row_name.clone());
        }
        let chunks = reader.manifest.chunks_for_entry(&entry.name);
        let indices = if chunks.is_empty() {
            vec![entry.toc_index]
        } else {
            chunks.iter().map(|c| c.toc_index).collect()
        };
        planned.push((row_name, entry.raw_len, ReaderRow::Spans(indices)));
    }

    if let Some(table) = &reader.manifest.expert_table {
        for expert in &table.experts {
            if expert.raw_len == 0 {
                continue;
            }
            let row_name = expert_row_name(expert.layer_idx, expert.expert_idx);
            planned.push((
                row_name,
                expert.raw_len,
                ReaderRow::Spans(vec![expert.toc_index]),
            ));
        }
    }

    planned.push((
        MANIFEST_ROW_NAME.to_owned(),
        manifest_bytes.len() as u64,
        ReaderRow::Manifest,
    ));
    planned.sort_by(|a, b| a.0.cmp(&b.0));

    let payloads: Vec<Payload<'_>> = reader
        .toc
        .iter()
        .map(|toc| Payload::Pack(&reader.source, toc.file_offset))
        .collect();

    ensure_parent_dir(path)?;
    let mut writer = xyloq::Writer::new(path, xyloq::DEFAULT_BUDGET)?;
    for (row_name, length, source) in planned {
        let spec = xyloq::RowSpec {
            name: &row_name,
            dtype: "blob",
            shape: &[],
            part: 0,
            length,
        };
        match source {
            ReaderRow::Manifest => {
                writer.add_row(spec, io::Cursor::new(manifest_bytes.as_slice()))?;
            }
            ReaderRow::Spans(indices) => {
                let stream = SpanStreamReader::new(&reader.toc, &payloads, None, indices);
                writer.add_row(spec, stream)?;
            }
        }
    }

    let xyloq_manifest = build_xyloq_manifest(
        reader.header.version,
        reader.header.flags & !FLAG_COMPRESSED_CHUNKS,
        reader.header.reserved,
        tokenizer_row.as_deref(),
        template_row.as_deref(),
    );
    let xq_reader = writer.finish(xyloq_manifest, None)?;
    usize::try_from(xq_reader.file_bytes())
        .map_err(|_| ExtError::Validation("XyloQ file length exceeds usize".into()))
}

/// Stream an in-memory `.n40pack` byte buffer into a XyloQ 1.0 `.xyloq` file.
pub fn write_n40pack_bytes_to_xyloq(bytes: &[u8], path: &Path) -> Result<usize> {
    let reader = N40PackReader::parse(bytes)?;
    write_n40pack_reader_to_xyloq(&reader, path)
}

impl N40PackRewrite<'_> {
    /// Stream the rewritten pack directly into a XyloQ 1.0 file without writing an intermediate
    /// `.n40pack` or buffering the whole model in memory.
    pub fn write_xyloq(mut self, out_path: &Path, mut staging: Option<&mut File>) -> Result<()> {
        if let Some(mut table) = self.manifest.expert_table.take() {
            for expert in &mut table.experts {
                expert.toc_index = self.copy_span(self.base, expert.toc_index)?;
            }
            self.manifest.expert_table = Some(table);
        }

        let mut flags = self.base.header.flags;
        let has_feature = |name| {
            self.manifest
                .required_features
                .iter()
                .any(|feature| feature == name)
        };
        for (bit, enabled) in [
            (
                FLAG_HAS_BATCHED_PREFILL,
                has_feature(FEATURE_BATCHED_GEMM_V1),
            ),
            (FLAG_HAS_A16_ACTIVATIONS, has_feature(FEATURE_A16_S8S8_V1)),
            (
                FLAG_HAS_HADAMARD_ROTATION,
                has_feature(FEATURE_HADAMARD_BLOCK_V1),
            ),
            (
                FLAG_HAS_STREAM_CHUNKS,
                !self.manifest.stream_chunks.chunks.is_empty(),
            ),
            (FLAG_COMPRESSED_CHUNKS, false),
        ] {
            flags = if enabled { flags | bit } else { flags & !bit };
        }

        let mut xq_manifest_data = self.manifest.clone();
        normalize_manifest_for_xyloq(&mut xq_manifest_data);
        let manifest_bytes = serde_json::to_vec(&xq_manifest_data)?;

        enum RewriteRow {
            Manifest,
            Spans(Vec<u32>),
        }

        let mut planned: Vec<(String, u64, RewriteRow)> = Vec::new();
        let mut tokenizer_row: Option<String> = None;
        let mut template_row: Option<String> = None;

        for (entry_idx, entry) in self.manifest.entries.iter().enumerate() {
            if entry.raw_len == 0 {
                continue;
            }
            let row_name = entry_row_name(entry_idx, entry.kind.to_code(), &entry.name);
            if entry.kind == EntryKind::Tokenizer && tokenizer_row.is_none() {
                tokenizer_row = Some(row_name.clone());
            } else if entry.kind == EntryKind::ChatTemplate && template_row.is_none() {
                template_row = Some(row_name.clone());
            }
            let chunks = self.manifest.chunks_for_entry(&entry.name);
            let indices = if chunks.is_empty() {
                vec![entry.toc_index]
            } else {
                chunks.iter().map(|c| c.toc_index).collect()
            };
            planned.push((row_name, entry.raw_len, RewriteRow::Spans(indices)));
        }

        if let Some(table) = &self.manifest.expert_table {
            for expert in &table.experts {
                if expert.raw_len == 0 {
                    continue;
                }
                let row_name = expert_row_name(expert.layer_idx, expert.expert_idx);
                planned.push((
                    row_name,
                    expert.raw_len,
                    RewriteRow::Spans(vec![expert.toc_index]),
                ));
            }
        }

        planned.push((
            MANIFEST_ROW_NAME.to_owned(),
            manifest_bytes.len() as u64,
            RewriteRow::Manifest,
        ));
        planned.sort_by(|a, b| a.0.cmp(&b.0));

        ensure_parent_dir(out_path)?;
        let mut writer = xyloq::Writer::new(out_path, xyloq::DEFAULT_BUDGET)?;
        for (row_name, length, source) in planned {
            let spec = xyloq::RowSpec {
                name: &row_name,
                dtype: "blob",
                shape: &[],
                part: 0,
                length,
            };
            match source {
                RewriteRow::Manifest => {
                    writer.add_row(spec, io::Cursor::new(manifest_bytes.as_slice()))?;
                }
                RewriteRow::Spans(indices) => {
                    let stream = SpanStreamReader::new(
                        &self.toc,
                        &self.payloads,
                        staging.as_deref_mut(),
                        indices,
                    );
                    writer.add_row(spec, stream)?;
                }
            }
        }

        let xyloq_manifest = build_xyloq_manifest(
            self.manifest.format_version,
            flags,
            self.base.header.reserved,
            tokenizer_row.as_deref(),
            template_row.as_deref(),
        );
        writer.finish(xyloq_manifest, None)?;
        Ok(())
    }
}

struct HashSink {
    crc: crc32fast::Hasher,
    sha: Sha256,
}

impl HashSink {
    fn new() -> Self {
        Self {
            crc: crc32fast::Hasher::new(),
            sha: Sha256::new(),
        }
    }
}

impl Write for HashSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.crc.update(buf);
        self.sha.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Verify a XyloQ-packaged `.n40pack` bundle (blocks, manifest, entries, chunks, experts, and
/// `variant_io_v1` program feature declarations) and return its embedded [`N40PackManifest`].
pub fn verify_xyloq_bundle(path: &Path) -> Result<N40PackManifest> {
    let reader = xyloq::Reader::open(path)?;
    reader.verify()?;

    let extra = reader.manifest()["extra"]
        .as_object()
        .ok_or_else(|| ExtError::Validation("XyloQ manifest extra is not an object".into()))?;
    if extra.get(EXTRA_FORMAT_KEY).and_then(|v| v.as_str()) != Some(FORMAT_TAG) {
        return Err(ExtError::Validation(format!(
            "XyloQ file does not declare {EXTRA_FORMAT_KEY}={FORMAT_TAG}"
        )));
    }
    if extra.get(EXTRA_MANIFEST_ROW_KEY).and_then(|v| v.as_str()) != Some(MANIFEST_ROW_NAME) {
        return Err(ExtError::Validation(format!(
            "XyloQ file does not declare {EXTRA_MANIFEST_ROW_KEY}={MANIFEST_ROW_NAME}"
        )));
    }

    let manifest_row = reader
        .row(MANIFEST_ROW_NAME)
        .filter(|r| r.dtype == "blob")
        .ok_or_else(|| ExtError::Validation(format!("missing XyloQ row {MANIFEST_ROW_NAME}")))?;
    let mut manifest_bytes = Vec::new();
    let manifest_len = usize::try_from(manifest_row.len)
        .map_err(|_| ExtError::Validation("XyloQ manifest exceeds usize".into()))?;
    manifest_bytes
        .try_reserve_exact(manifest_len)
        .map_err(|_| ExtError::Validation("no room for XyloQ manifest".into()))?;
    reader.copy_range(MANIFEST_ROW_NAME, 0..manifest_row.len, &mut manifest_bytes)?;
    let manifest: N40PackManifest = serde_json::from_slice(&manifest_bytes)?;

    let check_variant_io = !manifest
        .required_features
        .iter()
        .any(|f| f == FEATURE_VARIANT_IO_V1);

    for (idx, entry) in manifest.entries.iter().enumerate() {
        let mut sink = HashSink::new();
        let row_name = entry_row_name(idx, entry.kind.to_code(), &entry.name);
        if entry.raw_len > 0 {
            let row = reader
                .row(&row_name)
                .filter(|r| r.dtype == "blob")
                .ok_or_else(|| {
                    ExtError::Validation(format!(
                        "missing XyloQ blob row '{row_name}' for entry '{}'",
                        entry.name
                    ))
                })?;
            if row.len != entry.raw_len {
                return Err(ExtError::Validation(format!(
                    "entry '{}' XyloQ row length {} != manifest raw_len {}",
                    entry.name, row.len, entry.raw_len
                )));
            }
            reader.copy_range(&row_name, 0..row.len, &mut sink)?;
        }
        let crc = sink.crc.finalize();
        if crc != entry.crc32 {
            return Err(ExtError::Crc32Mismatch {
                context: format!("entry '{}'", entry.name),
                expected: entry.crc32,
                computed: crc,
            });
        }
        let sha = hex_encode(&sink.sha.finalize());
        if !sha.eq_ignore_ascii_case(&entry.sha256) {
            return Err(ExtError::Sha256Mismatch {
                context: format!("entry '{}'", entry.name),
                expected: entry.sha256.clone(),
                computed: sha,
            });
        }
        if check_variant_io && entry.kind == EntryKind::N40Subgraph && entry.raw_len > 0 {
            let raw_len = usize::try_from(entry.raw_len)
                .map_err(|_| ExtError::Validation("program entry exceeds usize".into()))?;
            if let Ok(program) = N40File::read_programs(raw_len, |offset, len| {
                let mut buf = vec![0u8; len];
                reader
                    .read_range(&row_name, offset as u64, &mut buf)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                Ok(buf)
            }) {
                let own_io = program.mma.first().is_some_and(|mma| {
                    mma.decode_json().is_ok_and(|meta| {
                        meta["n40c_sim"]["gemm_variants_v1"]["variants"]
                            .as_array()
                            .is_some_and(|variants| {
                                variants.iter().any(|v| !v["io_addrs"].is_null())
                            })
                    })
                });
                if own_io {
                    return Err(ExtError::Validation(format!(
                        "program '{}' has io_addrs, but required_features lacks {FEATURE_VARIANT_IO_V1}",
                        entry.name
                    )));
                }
            }
        }
    }

    if let Some(table) = &manifest.expert_table {
        for expert in &table.experts {
            let mut sink = HashSink::new();
            if expert.raw_len > 0 {
                let row_name = expert_row_name(expert.layer_idx, expert.expert_idx);
                let row = reader
                    .row(&row_name)
                    .filter(|r| r.dtype == "blob")
                    .ok_or_else(|| {
                        ExtError::Validation(format!(
                            "missing XyloQ blob row '{row_name}' for expert L{}_E{}",
                            expert.layer_idx, expert.expert_idx
                        ))
                    })?;
                if row.len != expert.raw_len {
                    return Err(ExtError::Validation(format!(
                        "expert L{}_E{} XyloQ row length {} != manifest raw_len {}",
                        expert.layer_idx, expert.expert_idx, row.len, expert.raw_len
                    )));
                }
                reader.copy_range(&row_name, 0..row.len, &mut sink)?;
            }
            let crc = sink.crc.finalize();
            if crc != expert.crc32 {
                return Err(ExtError::Crc32Mismatch {
                    context: format!("expert L{}_E{}", expert.layer_idx, expert.expert_idx),
                    expected: expert.crc32,
                    computed: crc,
                });
            }
            let sha = hex_encode(&sink.sha.finalize());
            if !sha.eq_ignore_ascii_case(&expert.sha256) {
                return Err(ExtError::Sha256Mismatch {
                    context: format!("expert L{}_E{}", expert.layer_idx, expert.expert_idx),
                    expected: expert.sha256.clone(),
                    computed: sha,
                });
            }
        }
    }

    Ok(manifest)
}
