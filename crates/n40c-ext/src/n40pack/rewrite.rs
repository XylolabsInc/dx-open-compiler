// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::io::Write;

use super::*;

pub(super) enum Payload<'a> {
    Pack(&'a PackSource<'a>, u64),
    Staged(u64),
}

/// Encoded replacement ready to stage. Encoding is independent of its position in the pack.
pub struct EncodedReplacement {
    raw_len: u64,
    raw_crc32: u32,
    raw_sha256: [u8; 32],
    uncompressed: Vec<u8>,
    chunks: Vec<(TocEntry, Option<Vec<u8>>)>,
}

impl EncodedReplacement {
    pub fn encode(entry: &BundleEntryMeta, chunk_bytes: u64, raw: Vec<u8>) -> Result<Self> {
        let splitter = StreamChunkSplitter::new(chunk_bytes, entry.compression)?;
        let chunk_size = splitter.max_chunk_bytes() as usize;
        let count = raw.len().div_ceil(chunk_size).max(1);
        let kind = if count > 1 {
            EntryKind::StreamChunk
        } else {
            entry.kind
        };
        let mut chunks = Vec::with_capacity(count);
        for index in 0..count {
            let start = index * chunk_size;
            let data = &raw[start..(start + chunk_size).min(raw.len())];
            let stored = (entry.compression != CompressionKind::None)
                .then(|| compress_bytes(data, entry.compression))
                .transpose()?;
            let raw_crc32 = crc32fast::hash(data);
            let toc = TocEntry {
                entry_id: 0,
                kind,
                compression: entry.compression,
                file_offset: 0,
                stored_len: stored.as_deref().unwrap_or(data).len() as u64,
                raw_len: data.len() as u64,
                stored_crc32: stored.as_deref().map_or(raw_crc32, crc32fast::hash),
                raw_crc32,
                raw_sha256: sha256_bytes(data),
            };
            chunks.push((toc, stored));
        }
        let (raw_crc32, raw_sha256) = if let [(toc, _)] = chunks.as_slice() {
            (toc.raw_crc32, toc.raw_sha256)
        } else {
            (crc32fast::hash(&raw), sha256_bytes(&raw))
        };
        Ok(Self {
            raw_len: raw.len() as u64,
            raw_crc32,
            raw_sha256,
            uncompressed: if entry.compression == CompressionKind::None {
                raw
            } else {
                Vec::new()
            },
            chunks,
        })
    }

    pub fn sha256(&self) -> String {
        hex_encode(&self.raw_sha256)
    }
}

/// Rebuild a pack index while copying stored payloads directly from the source files.
/// Only newly encoded entries need staging space.
pub struct N40PackRewrite<'a> {
    pub(super) base: &'a N40PackReader<'a>,
    pub(super) manifest: N40PackManifest,
    pub(super) toc: Vec<TocEntry>,
    pub(super) payloads: Vec<Payload<'a>>,
    payload_size: u64,
}

impl<'a> N40PackRewrite<'a> {
    pub fn new(base: &'a N40PackReader<'a>, required_features: &[&str]) -> Self {
        let mut manifest = base.manifest.clone();
        manifest.entries.clear();
        manifest.stream_chunks.chunks.clear();
        manifest.stream_chunks.max_chunk_bytes = 0;
        manifest
            .required_features
            .extend(required_features.iter().map(|s| (*s).to_owned()));
        manifest.required_features.sort_unstable();
        manifest.required_features.dedup();
        if !manifest.required_features.is_empty() {
            manifest.format_version = N40P_VERSION_EXTENDED;
        }
        Self {
            base,
            manifest,
            toc: Vec::new(),
            payloads: Vec::new(),
            payload_size: 0,
        }
    }

    pub fn require_feature(&mut self, feature: &str) {
        let features = &mut self.manifest.required_features;
        if let Err(index) = features.binary_search_by(|known| known.as_str().cmp(feature)) {
            features.insert(index, feature.to_owned());
        }
        self.manifest.format_version = N40P_VERSION_EXTENDED;
    }

    fn add_span(&mut self, mut toc: TocEntry, source: Payload<'a>) -> u32 {
        let index = self.toc.len() as u32;
        toc.entry_id = index;
        toc.file_offset = align_up(self.payload_size, PAYLOAD_ALIGN);
        self.payload_size = toc.file_offset + toc.stored_len;
        self.toc.push(toc);
        self.payloads.push(source);
        index
    }

    pub(super) fn copy_span(&mut self, pack: &'a N40PackReader<'a>, index: u32) -> Result<u32> {
        let toc = pack
            .toc
            .get(index as usize)
            .ok_or_else(|| ExtError::Validation(format!("TOC index {index} out of bounds")))?;
        if toc.file_offset < pack.header.payload_offset
            || !toc.file_offset.is_multiple_of(PAYLOAD_ALIGN)
            || toc.file_offset > pack.header.total_size
            || toc.stored_len > pack.header.total_size - toc.file_offset
        {
            return Err(ExtError::Validation(format!("invalid TOC span {index}")));
        }
        Ok(self.add_span(*toc, Payload::Pack(&pack.source, toc.file_offset)))
    }

    /// Copy an entry's payload and integrity records, retaining its identity and placement
    /// metadata from the base entry.
    pub fn copy_entry(
        &mut self,
        base: &BundleEntryMeta,
        source: &'a N40PackReader<'a>,
    ) -> Result<()> {
        let entry = source
            .manifest
            .find_entry(&base.name)
            .filter(|entry| entry.kind == base.kind)
            .ok_or_else(|| ExtError::EntryNotFound(base.name.clone()))?;
        let first_chunk = self.manifest.stream_chunks.chunks.len() as u32;
        let mut meta = base.clone();
        meta.raw_len = entry.raw_len;
        meta.stored_len = entry.stored_len;
        meta.compression = entry.compression;
        meta.crc32 = entry.crc32;
        meta.sha256.clone_from(&entry.sha256);
        meta.toc_index = self.toc.len() as u32;
        let chunks = source.manifest.chunks_for_entry(&entry.name);
        if let Some([_, expected]) = entry.chunk_range
            && (expected == 0 || chunks.len() != expected as usize)
        {
            return Err(ExtError::Validation(format!(
                "invalid chunk range for '{}'",
                entry.name
            )));
        }
        if chunks.is_empty() {
            let index = self.copy_span(source, entry.toc_index)?;
            let toc = &self.toc[index as usize];
            if toc.kind != meta.kind
                || toc.compression != meta.compression
                || toc.raw_len != meta.raw_len
                || toc.stored_len != meta.stored_len
                || toc.raw_crc32 != meta.crc32
                || !hex_encode(&toc.raw_sha256).eq_ignore_ascii_case(&meta.sha256)
            {
                return Err(ExtError::Validation(format!(
                    "entry '{}' disagrees with its TOC",
                    meta.name
                )));
            }
            meta.chunk_range = None;
        } else {
            meta.chunk_range = Some([first_chunk, chunks.len() as u32]);
            let kind = if chunks.len() > 1 {
                EntryKind::StreamChunk
            } else {
                meta.kind
            };
            let mut raw_len = 0u64;
            let mut stored_len = 0u64;
            for (index, original) in chunks.into_iter().enumerate() {
                let mut chunk = original.clone();
                chunk.chunk_index = self.manifest.stream_chunks.chunks.len() as u32;
                chunk.toc_index = self.copy_span(source, chunk.toc_index)?;
                let toc = &self.toc[chunk.toc_index as usize];
                if toc.kind != kind
                    || toc.compression != chunk.compression
                    || chunk.entry_name != meta.name
                    || chunk.logical_offset != raw_len
                    || (index == 0 && original.toc_index != entry.toc_index)
                    || chunk.file_offset != source.toc[original.toc_index as usize].file_offset
                    || chunk.raw_len != toc.raw_len
                    || chunk.comp_len != toc.stored_len
                    || chunk.crc32 != toc.raw_crc32
                    || !hex_encode(&toc.raw_sha256).eq_ignore_ascii_case(&chunk.sha256)
                    || chunk.raw_len > MAX_STREAM_CHUNK_BYTES
                {
                    return Err(ExtError::Validation(format!(
                        "entry '{}' has inconsistent chunk metadata",
                        meta.name
                    )));
                }
                self.manifest.stream_chunks.max_chunk_bytes = self
                    .manifest
                    .stream_chunks
                    .max_chunk_bytes
                    .max(chunk.raw_len);
                raw_len += toc.raw_len;
                stored_len += toc.stored_len;
                self.manifest.stream_chunks.chunks.push(chunk);
            }
            if raw_len != meta.raw_len || stored_len != meta.stored_len {
                return Err(ExtError::Validation(format!(
                    "entry '{}' has inconsistent chunk lengths",
                    meta.name
                )));
            }
        }
        self.manifest.entries.push(meta);
        Ok(())
    }

    /// Encode one replacement under the base entry's name and compression policy.
    pub fn replace_entry(
        &mut self,
        entry: &BundleEntryMeta,
        raw: &[u8],
        staging: &mut File,
    ) -> Result<()> {
        let encoded =
            EncodedReplacement::encode(entry, self.manifest.default_chunk_bytes, raw.to_vec())?;
        self.stage_entry(entry, encoded, staging)
    }

    /// Append a previously encoded entry using the next TOC and stream chunk indices.
    pub fn stage_entry(
        &mut self,
        entry: &BundleEntryMeta,
        encoded: EncodedReplacement,
        staging: &mut File,
    ) -> Result<()> {
        let first_chunk = self.manifest.stream_chunks.chunks.len() as u32;
        let mut meta = entry.clone();
        meta.raw_len = encoded.raw_len;
        meta.stored_len = 0;
        meta.crc32 = encoded.raw_crc32;
        meta.sha256 = encoded.sha256();
        meta.toc_index = self.toc.len() as u32;
        meta.chunk_range = Some([first_chunk, encoded.chunks.len() as u32]);
        let mut logical_offset = 0;
        for (toc, stored) in encoded.chunks {
            let raw_range = logical_offset as usize..(logical_offset + toc.raw_len) as usize;
            let stored = stored
                .as_deref()
                .unwrap_or_else(|| &encoded.uncompressed[raw_range]);
            let offset = staging.stream_position()?;
            staging.write_all(stored)?;
            let toc_index = self.add_span(toc, Payload::Staged(offset));
            let table = &mut self.manifest.stream_chunks;
            table.max_chunk_bytes = table.max_chunk_bytes.max(toc.raw_len);
            let chunks = &mut table.chunks;
            chunks.push(StreamChunkDesc {
                chunk_index: chunks.len() as u32,
                toc_index,
                entry_name: meta.name.clone(),
                logical_offset,
                file_offset: 0,
                comp_len: toc.stored_len,
                raw_len: toc.raw_len,
                compression: toc.compression,
                crc32: toc.raw_crc32,
                sha256: hex_encode(&toc.raw_sha256),
            });
            logical_offset += toc.raw_len;
            meta.stored_len += toc.stored_len;
        }
        self.manifest.entries.push(meta);
        Ok(())
    }

    /// Write the finished pack to an empty file. `staging` is the file supplied to
    /// `replace_entry`, if used.
    pub fn write(mut self, out: &mut File, mut staging: Option<&mut File>) -> Result<()> {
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
            (
                FLAG_COMPRESSED_CHUNKS,
                self.toc
                    .iter()
                    .any(|toc| toc.compression != CompressionKind::None),
            ),
        ] {
            flags = if enabled { flags | bit } else { flags & !bit };
        }
        let manifest_offset = N40P_HEADER_SIZE as u64;
        let mut payload_offset = 0;
        let (manifest_bytes, toc_offset) = loop {
            for ch in &mut self.manifest.stream_chunks.chunks {
                ch.file_offset = payload_offset + self.toc[ch.toc_index as usize].file_offset;
            }
            if let Some(table) = &mut self.manifest.expert_table {
                for expert in &mut table.experts {
                    expert.file_offset =
                        payload_offset + self.toc[expert.toc_index as usize].file_offset;
                }
            }
            let bytes = serde_json::to_vec(&self.manifest)?;
            let toc_offset = align_up(manifest_offset + bytes.len() as u64, 8);
            let next = align_up(
                toc_offset + self.toc.len() as u64 * TOC_ENTRY_SIZE as u64,
                PAYLOAD_ALIGN,
            );
            if next == payload_offset {
                break (bytes, toc_offset);
            }
            payload_offset = next;
        };
        let header = N40PackHeader {
            magic: N40P_MAGIC,
            version: self.manifest.format_version,
            flags,
            manifest_offset,
            manifest_size: manifest_bytes.len() as u64,
            manifest_crc32: crc32fast::hash(&manifest_bytes),
            toc_count: self.toc.len() as u32,
            toc_offset,
            payload_offset,
            total_size: payload_offset + self.payload_size,
            reserved: self.base.header.reserved,
            header_crc32: 0,
        };
        out.write_all(&header.to_bytes())?;
        out.write_all(&manifest_bytes)?;
        out.seek(SeekFrom::Start(toc_offset))?;
        for toc in &mut self.toc {
            toc.file_offset += payload_offset;
            out.write_all(&toc.to_bytes())?;
        }
        let mut buffer = vec![0; 1024 * 1024];
        for (toc, payload) in self.toc.into_iter().zip(self.payloads) {
            out.seek(SeekFrom::Start(toc.file_offset))?;
            let len = toc.stored_len;
            let crc = match payload {
                Payload::Pack(PackSource::Slice(raw), offset) => {
                    let bytes = &raw[offset as usize..(offset + len) as usize];
                    out.write_all(bytes)?;
                    crc32fast::hash(bytes)
                }
                Payload::Pack(PackSource::File { file, .. }, offset) => {
                    let mut file = file.lock().map_err(|e| io::Error::other(e.to_string()))?;
                    copy_span(&mut file, offset, len, out, &mut buffer)?
                }
                Payload::Staged(offset) => {
                    let file = staging.as_deref_mut().ok_or_else(|| {
                        ExtError::Validation("missing staged N40P payloads".into())
                    })?;
                    copy_span(file, offset, len, out, &mut buffer)?
                }
            };
            if crc != toc.stored_crc32 {
                return Err(ExtError::Crc32Mismatch {
                    context: format!("TOC[{}] stored payload during copy", toc.entry_id),
                    expected: toc.stored_crc32,
                    computed: crc,
                });
            }
        }
        out.set_len(header.total_size)?;
        Ok(())
    }
}

fn copy_span(
    file: &mut File,
    offset: u64,
    mut len: u64,
    out: &mut File,
    buffer: &mut [u8],
) -> Result<u32> {
    file.seek(SeekFrom::Start(offset))?;
    let mut crc = crc32fast::Hasher::new();
    while len > 0 {
        let count = len.min(buffer.len() as u64) as usize;
        let bytes = &mut buffer[..count];
        file.read_exact(bytes)?;
        crc.update(bytes);
        out.write_all(bytes)?;
        len -= count as u64;
    }
    Ok(crc.finalize())
}
