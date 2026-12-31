// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `.dxpack` (`DXPK` v1) and XyloQ 1.0 bundle builder, reader, and integrity validator.

use crate::format::{
    Compression, DXPK_VERSION, DxPackHeader, FLAG_HAS_COMPRESSION, FLAG_HAS_SHA256, FLAG_HAS_SHARED_WEIGHT_POOL, HEADER_SIZE, PAGE_ALIGN,
    SectionKind, TOC_ENTRY_SIZE, TOC_FLAG_PAGE_ALIGNED, TocEntry, align_up, compress_bytes, decompress_bytes, sha256_bytes,
};
use crate::pool::{SharedWeightPool, reconstruct_weight_blob_from};
use crate::schema::{
    ArchSpec, BundledGraphDesc, DXPACK_MANIFEST_VERSION, DxPackManifest, ExecChainSpec, GraphRole, GraphTensorDesc, HostDType,
    HostTensorEntry, HostTensorRole, HybridDag, XyloExt,
};
use crate::xylo_ext::{attach_xylo_ext, read_xylo_ext, validate_exec_chain, validate_hybrid_dag, validate_xylo_ext};
use crate::{Error, Result};
use dx_pack::xyloq_layout;
use dxcc_container::{Dxnn, Kind};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::Path;

/// Graph metadata stored inside each `SectionKind::GraphMeta` payload section.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphMetaPayload {
    pub hw_config: serde_json::Value,
    pub graph_info: serde_json::Value,
    pub rmap_info: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compile_config: Option<serde_json::Value>,
    pub target: String,
    pub npu_graph_name: String,
}

/// Summary returned after building or writing a `.dxpack` bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildReport {
    pub total_bytes: u64,
    pub section_count: usize,
    pub graph_count: usize,
    pub host_tensor_count: usize,
    pub logical_weight_bytes: u64,
    pub pooled_weight_bytes: u64,
    pub dedup_saved_bytes: u64,
    pub direct_alias_saved_bytes: u64,
}

/// Summary returned by [`DxPackValidator::validate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationReport {
    pub ok: bool,
    pub sections_checked: usize,
    pub sha256_verified: bool,
    pub issues: Vec<String>,
}

#[derive(Debug)]
struct PendingSection {
    kind: SectionKind,
    compression: Compression,
    data: Vec<u8>,
}

/// Builder for unified `.dxpack` (`DXPK` v1) bundles.
#[derive(Debug)]
pub struct DxPackBuilder {
    bundle_name: String,
    arch: ArchSpec,
    default_compression: Compression,
    pool: SharedWeightPool,
    sections: Vec<PendingSection>,
    graphs: Vec<BundledGraphDesc>,
    host_tensors: Vec<HostTensorEntry>,
    tokenizer_section_id: Option<u32>,
    chat_template_section_id: Option<u32>,
    hybrid_dag: Option<HybridDag>,
    exec_chain: Option<ExecChainSpec>,
    metadata: BTreeMap<String, String>,
    graph_names: BTreeSet<String>,
    tensor_names: BTreeSet<String>,
}

impl DxPackBuilder {
    pub fn new(bundle_name: impl Into<String>, arch: ArchSpec) -> Self {
        Self {
            bundle_name: bundle_name.into(),
            arch,
            default_compression: Compression::None,
            pool: SharedWeightPool::new(0, "main_weights"),
            sections: Vec::new(),
            graphs: Vec::new(),
            host_tensors: Vec::new(),
            tokenizer_section_id: None,
            chat_template_section_id: None,
            hybrid_dag: None,
            exec_chain: None,
            metadata: BTreeMap::new(),
            graph_names: BTreeSet::new(),
            tensor_names: BTreeSet::new(),
        }
    }

    pub fn compression(mut self, codec: Compression) -> Self {
        self.default_compression = codec;
        self
    }

    pub fn set_compression(&mut self, codec: Compression) -> &mut Self {
        self.default_compression = codec;
        self
    }

    pub fn set_chunk_size(&mut self, chunk_size: usize) -> &mut Self {
        self.pool = SharedWeightPool::with_chunk_size(0, "main_weights", chunk_size);
        self
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    pub fn set_hybrid_dag(&mut self, dag: HybridDag) -> Result<&mut Self> {
        validate_hybrid_dag(&dag)?;
        self.hybrid_dag = Some(dag);
        Ok(self)
    }

    pub fn set_exec_chain(&mut self, chain: ExecChainSpec) -> Result<&mut Self> {
        validate_exec_chain(&chain)?;
        self.exec_chain = Some(chain);
        Ok(self)
    }

    fn push_section(&mut self, kind: SectionKind, compression: Compression, data: Vec<u8>) -> u32 {
        let id = self.sections.len() as u32;
        self.sections.push(PendingSection { kind, compression, data });
        id
    }

    /// Add a compiled `.dxnn` v9 graph to the bundle, deduplicating its packed weights into the
    /// shared weight pool and carrying over any attached `xylo_ext`.
    pub fn add_dxnn_graph(&mut self, name: impl Into<String>, role: GraphRole, dxnn: &Dxnn) -> Result<&mut Self> {
        let name = name.into();
        if name.is_empty() {
            return Err(Error::Invalid("graph name must not be empty".into()));
        }
        if !self.graph_names.insert(name.clone()) {
            return Err(Error::Invalid(format!("duplicate graph name '{name}'")));
        }

        let extracted = extract_dxnn_parts(dxnn)?;
        let bitwidths = infer_bitwidths(&extracted.compile_config, extracted.xylo_ext.as_ref());
        let weight_refs = self.pool.add_weight_blob(&extracted.weight, &bitwidths);

        let rmap_bytes = extracted.rmap.len() as u32;
        let weight_bytes = extracted.weight.len() as u32;
        let rmap_section_id = self.push_section(SectionKind::GraphRmap, self.default_compression, extracted.rmap);

        let meta_payload = GraphMetaPayload {
            hw_config: extracted.hw_config,
            graph_info: extracted.graph_info,
            rmap_info: extracted.rmap_info,
            compile_config: extracted.compile_config,
            target: extracted.target.clone(),
            npu_graph_name: extracted.npu_graph_name.clone(),
        };
        let meta_bytes = serde_json::to_vec(&meta_payload)?;
        let meta_section_id = self.push_section(SectionKind::GraphMeta, self.default_compression, meta_bytes);

        self.graphs.push(BundledGraphDesc {
            name,
            role,
            target: extracted.target,
            npu_graph_name: extracted.npu_graph_name,
            rmap_section_id,
            meta_section_id,
            commands: extracted.commands,
            rmap_bytes,
            weight_bytes,
            input_bytes: extracted.input_bytes,
            output_bytes: extracted.output_bytes,
            output_arena: extracted.output_arena,
            inputs: extracted.inputs,
            outputs: extracted.outputs,
            weight_refs,
            xylo_ext: extracted.xylo_ext,
        });
        Ok(self)
    }

    /// Load a `.dxnn` file from disk and add it to the bundle.
    pub fn add_dxnn_file(&mut self, name: impl Into<String>, role: GraphRole, path: impl AsRef<Path>) -> Result<&mut Self> {
        let dxnn = Dxnn::read(path.as_ref())?;
        self.add_dxnn_graph(name, role, &dxnn)
    }

    /// Add an aligned host tensor (embeddings, norms, RoPE tables, outlier weights, LM-head shards).
    pub fn add_host_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: HostDType,
        shape: Vec<usize>,
        role: HostTensorRole,
        bytes: Vec<u8>,
    ) -> Result<&mut Self> {
        self.add_host_tensor_with_compression(name, dtype, shape, role, bytes, self.default_compression)
    }

    /// Add a host tensor with an explicit compression override (e.g., `Compression::None` for
    /// zero-copy `mmap` embeddings).
    pub fn add_host_tensor_with_compression(
        &mut self,
        name: impl Into<String>,
        dtype: HostDType,
        shape: Vec<usize>,
        role: HostTensorRole,
        bytes: Vec<u8>,
        compression: Compression,
    ) -> Result<&mut Self> {
        let name = name.into();
        if name.is_empty() {
            return Err(Error::Invalid("host tensor name must not be empty".into()));
        }
        if !self.tensor_names.insert(name.clone()) {
            return Err(Error::Invalid(format!("duplicate host tensor '{name}'")));
        }
        let byte_len = bytes.len() as u64;
        let section_id = self.push_section(SectionKind::HostTensor, compression, bytes);
        self.host_tensors.push(HostTensorEntry { name, dtype, shape, role, section_id, offset_in_section: 0, byte_len });
        Ok(self)
    }

    /// Embed `tokenizer.json` bytes into the bundle.
    pub fn set_tokenizer(&mut self, bytes: Vec<u8>) -> &mut Self {
        let id = self.push_section(SectionKind::Tokenizer, self.default_compression, bytes);
        self.tokenizer_section_id = Some(id);
        self
    }

    /// Embed a chat template (e.g., `chat_template.jinja`) into the bundle.
    pub fn set_chat_template(&mut self, bytes: Vec<u8>) -> &mut Self {
        let id = self.push_section(SectionKind::ChatTemplate, self.default_compression, bytes);
        self.chat_template_section_id = Some(id);
        self
    }

    /// Serialize the complete `.dxpack` (`DXPK` v1) archive to bytes.
    pub fn build(mut self) -> Result<(Vec<u8>, BuildReport)> {
        let mut weight_pools = Vec::new();
        if !self.pool.is_empty() {
            let pool_bytes = self.pool.bytes().to_vec();
            let pool_section_id = self.push_section(SectionKind::WeightPool, self.default_compression, pool_bytes);
            weight_pools.push(self.pool.descriptor(pool_section_id));
        }

        let manifest = DxPackManifest {
            format_version: DXPACK_MANIFEST_VERSION,
            bundle_name: self.bundle_name,
            created_by: format!("dxcc-pack {}", env!("CARGO_PKG_VERSION")),
            arch: self.arch,
            weight_pools: weight_pools.clone(),
            graphs: self.graphs,
            host_tensors: self.host_tensors,
            tokenizer_section_id: self.tokenizer_section_id,
            chat_template_section_id: self.chat_template_section_id,
            hybrid_dag: self.hybrid_dag,
            exec_chain: self.exec_chain,
            metadata: self.metadata,
        };

        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let manifest_crc32 = crc32fast::hash(&manifest_bytes);

        struct EncodedSection {
            kind: SectionKind,
            codec: Compression,
            stored: Vec<u8>,
            uncomp_len: u64,
            stored_crc: u32,
            uncomp_crc: u32,
            digest: [u8; 32],
        }

        // Compress payload sections and prepare TOC metadata.
        let mut compressed_sections: Vec<EncodedSection> = Vec::with_capacity(self.sections.len());
        let mut any_compressed = false;
        for sec in self.sections {
            let uncomp_len = sec.data.len() as u64;
            let uncomp_crc = crc32fast::hash(&sec.data);
            let digest = sha256_bytes(&sec.data);
            let (actual_codec, stored) = compress_bytes(&sec.data, sec.compression)?;
            if actual_codec != Compression::None {
                any_compressed = true;
            }
            let stored_crc = crc32fast::hash(&stored);
            compressed_sections.push(EncodedSection {
                kind: sec.kind,
                codec: actual_codec,
                stored,
                uncomp_len,
                stored_crc,
                uncomp_crc,
                digest,
            });
        }

        let toc_count = compressed_sections.len() as u32;
        let toc_offset = HEADER_SIZE as u64;
        let toc_bytes_len = (toc_count as u64) * (TOC_ENTRY_SIZE as u64);
        let manifest_offset = align_up(toc_offset + toc_bytes_len, PAGE_ALIGN);
        let payload_offset = align_up(manifest_offset + manifest_bytes.len() as u64, PAGE_ALIGN);

        let mut cursor = payload_offset;
        let mut toc_entries = Vec::with_capacity(compressed_sections.len());
        for (idx, sec) in compressed_sections.iter().enumerate() {
            cursor = align_up(cursor, PAGE_ALIGN);
            toc_entries.push(TocEntry {
                section_id: idx as u32,
                kind: sec.kind,
                compression: sec.codec,
                flags: TOC_FLAG_PAGE_ALIGNED,
                file_offset: cursor,
                stored_size: sec.stored.len() as u64,
                uncompressed_size: sec.uncomp_len,
                stored_crc32: sec.stored_crc,
                uncompressed_crc32: sec.uncomp_crc,
                sha256: sec.digest,
            });
            cursor += sec.stored.len() as u64;
        }
        let total_size = cursor;

        let mut toc_raw = Vec::with_capacity(toc_bytes_len as usize);
        for entry in &toc_entries {
            toc_raw.extend_from_slice(&entry.encode());
        }
        let toc_crc32 = crc32fast::hash(&toc_raw);

        let mut flags = FLAG_HAS_SHA256;
        if any_compressed {
            flags |= FLAG_HAS_COMPRESSION;
        }
        if !weight_pools.is_empty() {
            flags |= FLAG_HAS_SHARED_WEIGHT_POOL;
        }

        let header = DxPackHeader {
            version: DXPK_VERSION,
            flags,
            manifest_offset,
            manifest_size: manifest_bytes.len() as u64,
            manifest_crc32,
            toc_count,
            toc_offset,
            payload_offset,
            total_size,
            header_crc32: 0,
            toc_crc32,
        };

        let mut out = Vec::with_capacity(total_size as usize);
        out.extend_from_slice(&header.encode());
        out.extend_from_slice(&toc_raw);
        out.resize(manifest_offset as usize, 0);
        out.extend_from_slice(&manifest_bytes);
        for (entry, sec) in toc_entries.iter().zip(compressed_sections.iter()) {
            out.resize(entry.file_offset as usize, 0);
            out.extend_from_slice(&sec.stored);
        }
        debug_assert_eq!(out.len() as u64, total_size);

        let pool_summary = weight_pools.first();
        let report = BuildReport {
            total_bytes: total_size,
            section_count: toc_entries.len(),
            graph_count: manifest.graphs.len(),
            host_tensor_count: manifest.host_tensors.len(),
            logical_weight_bytes: pool_summary.map_or(0, |p| p.logical_bytes),
            pooled_weight_bytes: pool_summary.map_or(0, |p| p.total_bytes),
            dedup_saved_bytes: pool_summary.map_or(0, |p| p.dedup_saved_bytes),
            direct_alias_saved_bytes: pool_summary.map_or(0, |p| p.direct_alias_saved_bytes),
        };
        Ok((out, report))
    }

    /// Build and write the bundle to disk.
    ///
    /// Writes a XyloQ 1.0 archive when `path` ends in `.xyloq` (ASCII case-insensitive), and a
    /// native `.dxpack` (`DXPK` v1) archive otherwise.
    pub fn write_to_file(self, path: impl AsRef<Path>) -> Result<BuildReport> {
        let path = path.as_ref();
        if xyloq_layout::is_xyloq_path(path) {
            return self.write_xyloq(path);
        }
        let (bytes, report) = self.build()?;
        std::fs::write(path, bytes)?;
        Ok(report)
    }

    /// Stream this bundle to disk as a lossless XyloQ 1.0 file.
    ///
    /// # Row naming and manifest layout
    ///
    /// All layout constants and row-naming helpers are shared with the runtime reader in
    /// [`dx_pack::xyloq_layout`]:
    ///
    /// - **Bundle manifest row**: `"dxpack:manifest"` (`dtype = "blob"`, inline part `0`) stores
    ///   the exact UTF-8 JSON bytes of [`DxPackManifest`] (preserving floating-point `ArchSpec`
    ///   hyperparameters, `xylo_ext` metadata, `HybridDag`, `ExecChainSpec`, and raw metadata
    ///   strings losslessly outside XyloQ's integer-only canonical JSON manifest). It is also
    ///   indexed in XyloQ `assets["dxpack_manifest"] = ["data/json", 1, "dxpack:manifest"]`.
    /// - **Section rows**: every non-empty payload section `section_id` is stored uncompressed as
    ///   an inline (`part = 0`) XyloQ row named `<scope>:s<section_id:06>[_<sanitized_label>]`,
    ///   sorted in strict ASCII order before streaming to [`xyloq::Writer`]:
    ///   - `SectionKind::WeightPool` -> scope `"pool"`, `dtype = "blob"`
    ///   - `SectionKind::GraphRmap` -> scope `"rmap"`, `dtype = "blob"`
    ///   - `SectionKind::GraphMeta` -> scope `"meta"`, `dtype = "blob"`
    ///   - `SectionKind::HostTensor` -> scope `"host"`, typed XyloQ tensor (`f32`/`f16`/`bf16`/
    ///     `i8`/`u8`/`i16`/`u16`/`i32`/`i64`) when a single tensor owns the section with a valid
    ///     XyloQ shape and finite float values, otherwise `dtype = "blob"`
    ///   - `SectionKind::Tokenizer` -> scope `"asset"`, `dtype = "blob"`, also referenced by
    ///     XyloQ `assets["tokenizer"] = ["data/json", 1, <row>]`
    ///   - `SectionKind::ChatTemplate` -> scope `"asset"`, `dtype = "blob"`, also referenced by
    ///     XyloQ `assets["template"] = ["text/utf8", 1, <row>]`
    ///   - `SectionKind::XyloExt` -> scope `"ext"`, `dtype = "blob"`
    ///   - `SectionKind::Custom` -> scope `"custom"`, `dtype = "blob"`
    /// - **Empty (0-byte) sections**: XyloQ 1.0 forbids zero-length rows, so a 0-byte section has
    ///   no row and is recorded with `null` in `extra["dxpack"]["sections"]`; readers return empty
    ///   bytes directly.
    /// - **XyloQ manifest `extra`**: holds canonical-JSON-safe metadata under `extra["dxpack"]`:
    ///   `{"format": "dxpack-xyloq", "version": 1, "manifest_row": "dxpack:manifest", "sections":
    ///   [[section_id, kind_u16, row_name_or_null, byte_len], ...]}`.
    /// - **XyloQ manifest `graph`**: minimal valid identity `u8` entry (`"dxpack"` ->
    ///   `"dxpack_noop"`) with empty `requires`, `optional`, and `programs`.
    pub fn write_xyloq(mut self, path: impl AsRef<Path>) -> Result<BuildReport> {
        let mut weight_pools = Vec::new();
        if !self.pool.is_empty() {
            let pool_section_id = self.sections.len() as u32;
            let desc = self.pool.descriptor(pool_section_id);
            let pool_bytes = self.pool.into_bytes();
            self.sections.push(PendingSection {
                kind: SectionKind::WeightPool,
                compression: Compression::None,
                data: pool_bytes,
            });
            weight_pools.push(desc);
        }

        let manifest = DxPackManifest {
            format_version: DXPACK_MANIFEST_VERSION,
            bundle_name: self.bundle_name,
            created_by: format!("dxcc-pack {}", env!("CARGO_PKG_VERSION")),
            arch: self.arch,
            weight_pools: weight_pools.clone(),
            graphs: self.graphs,
            host_tensors: self.host_tensors,
            tokenizer_section_id: self.tokenizer_section_id,
            chat_template_section_id: self.chat_template_section_id,
            hybrid_dag: self.hybrid_dag,
            exec_chain: self.exec_chain,
            metadata: self.metadata,
        };
        let manifest_bytes = serde_json::to_vec(&manifest)?;

        let mut labels: BTreeMap<u32, &str> = BTreeMap::new();
        for p in &manifest.weight_pools {
            labels.insert(p.section_id, p.name.as_str());
        }
        for g in &manifest.graphs {
            labels.insert(g.rmap_section_id, g.name.as_str());
            labels.insert(g.meta_section_id, g.name.as_str());
        }
        let mut host_by_section: BTreeMap<u32, Option<&HostTensorEntry>> = BTreeMap::new();
        for t in &manifest.host_tensors {
            labels.entry(t.section_id).or_insert(t.name.as_str());
            host_by_section.entry(t.section_id).and_modify(|slot| *slot = None).or_insert(Some(t));
        }
        if let Some(id) = manifest.tokenizer_section_id {
            labels.insert(id, "tokenizer");
        }
        if let Some(id) = manifest.chat_template_section_id {
            labels.insert(id, "chat_template");
        }

        enum RowSource {
            Manifest,
            Section(usize),
        }
        struct PlannedRow {
            name: String,
            source: RowSource,
        }

        let mut section_records: Vec<(u32, u16, Option<String>, u64)> = Vec::with_capacity(self.sections.len());
        let mut planned_rows: Vec<PlannedRow> = Vec::with_capacity(self.sections.len() + 1);
        planned_rows.push(PlannedRow { name: xyloq_layout::MANIFEST_ROW.to_owned(), source: RowSource::Manifest });

        for (idx, sec) in self.sections.iter().enumerate() {
            let id = idx as u32;
            let kind_u16 = sec.kind as u16;
            let byte_len = sec.data.len() as u64;
            let row_name = if byte_len == 0 {
                None
            } else {
                let name = xyloq_layout::section_row_name(id, kind_u16, labels.get(&id).copied());
                planned_rows.push(PlannedRow { name: name.clone(), source: RowSource::Section(idx) });
                Some(name)
            };
            section_records.push((id, kind_u16, row_name, byte_len));
        }
        planned_rows.sort_by(|a, b| a.name.cmp(&b.name));

        let mut writer = xyloq::Writer::new(path.as_ref(), xyloq::DEFAULT_BUDGET)?;
        for item in &planned_rows {
            match item.source {
                RowSource::Manifest => {
                    writer.add_row(
                        xyloq::RowSpec {
                            name: &item.name,
                            dtype: "blob",
                            shape: &[],
                            part: 0,
                            length: manifest_bytes.len() as u64,
                        },
                        manifest_bytes.as_slice(),
                    )?;
                }
                RowSource::Section(idx) => {
                    let sec = &mut self.sections[idx];
                    let data = std::mem::take(&mut sec.data);
                    let (dtype, shape) = if sec.kind == SectionKind::HostTensor {
                        let entry = host_by_section.get(&(idx as u32)).copied().flatten();
                        host_tensor_xyloq_spec(entry, &data)
                    } else {
                        ("blob", Vec::new())
                    };
                    writer.add_row(
                        xyloq::RowSpec {
                            name: &item.name,
                            dtype,
                            shape: &shape,
                            part: 0,
                            length: data.len() as u64,
                        },
                        data.as_slice(),
                    )?;
                    drop(data);
                }
            }
        }

        let mut assets = serde_json::Map::new();
        assets.insert(
            xyloq_layout::MANIFEST_ASSET_ID.to_owned(),
            serde_json::json!([
                xyloq_layout::ASSET_FORMAT_JSON,
                xyloq_layout::ASSET_FORMAT_VERSION,
                xyloq_layout::MANIFEST_ROW
            ]),
        );
        if let Some(id) = manifest.tokenizer_section_id
            && let Some(row_name) = section_records.get(id as usize).and_then(|r| r.2.as_deref())
        {
            assets.insert(
                xyloq_layout::TOKENIZER_ASSET_ID.to_owned(),
                serde_json::json!([xyloq_layout::ASSET_FORMAT_JSON, xyloq_layout::ASSET_FORMAT_VERSION, row_name]),
            );
        }
        if let Some(id) = manifest.chat_template_section_id
            && let Some(row_name) = section_records.get(id as usize).and_then(|r| r.2.as_deref())
        {
            assets.insert(
                xyloq_layout::CHAT_TEMPLATE_ASSET_ID.to_owned(),
                serde_json::json!([xyloq_layout::ASSET_FORMAT_UTF8, xyloq_layout::ASSET_FORMAT_VERSION, row_name]),
            );
        }

        let section_refs: Vec<(u32, u16, Option<&str>, u64)> =
            section_records.iter().map(|(id, kind, name, len)| (*id, *kind, name.as_deref(), *len)).collect();
        let xyloq_manifest = serde_json::json!({
            "requires": {},
            "optional": {},
            "graph": xyloq_layout::placeholder_graph(),
            "assets": serde_json::Value::Object(assets),
            "programs": {},
            "extra": xyloq_layout::extra_metadata(xyloq_layout::MANIFEST_ROW, &section_refs),
        });
        let reader = writer.finish(xyloq_manifest, None)?;

        let pool_summary = weight_pools.first();
        Ok(BuildReport {
            total_bytes: reader.file_bytes(),
            section_count: section_records.len(),
            graph_count: manifest.graphs.len(),
            host_tensor_count: manifest.host_tensors.len(),
            logical_weight_bytes: pool_summary.map_or(0, |p| p.logical_bytes),
            pooled_weight_bytes: pool_summary.map_or(0, |p| p.total_bytes),
            dedup_saved_bytes: pool_summary.map_or(0, |p| p.dedup_saved_bytes),
            direct_alias_saved_bytes: pool_summary.map_or(0, |p| p.direct_alias_saved_bytes),
        })
    }
}

fn host_tensor_xyloq_spec(entry: Option<&HostTensorEntry>, data: &[u8]) -> (xyloq::Type, Vec<u32>) {
    let Some(entry) = entry else {
        return ("blob", Vec::new());
    };
    if entry.offset_in_section != 0 || entry.byte_len != data.len() as u64 || entry.shape.len() > 8 {
        return ("blob", Vec::new());
    }
    let Some(dtype) = (match entry.dtype {
        HostDType::F32 => Some("f32"),
        HostDType::F16 => Some("f16"),
        HostDType::Bf16 => Some("bf16"),
        HostDType::I8 => Some("i8"),
        HostDType::U8 => Some("u8"),
        HostDType::I16 => Some("i16"),
        HostDType::U16 => Some("u16"),
        HostDType::I32 => Some("i32"),
        HostDType::I64 => Some("i64"),
        HostDType::Raw => None,
    }) else {
        return ("blob", Vec::new());
    };
    let mut shape = Vec::with_capacity(entry.shape.len());
    let mut byte_product = entry.dtype.elem_size() as u64;
    for &d in &entry.shape {
        let Ok(dim) = u32::try_from(d) else {
            return ("blob", Vec::new());
        };
        if dim == 0 || dim > 2_147_483_647 {
            return ("blob", Vec::new());
        }
        let Some(next) = byte_product.checked_mul(u64::from(dim)) else {
            return ("blob", Vec::new());
        };
        byte_product = next;
        shape.push(dim);
    }
    if byte_product != data.len() as u64 {
        return ("blob", Vec::new());
    }
    let values_ok = match dtype {
        "f32" => data.as_chunks::<4>().0.iter().all(|&b| f32::from_le_bytes(b).is_finite()),
        "f16" => data.as_chunks::<2>().0.iter().all(|&b| u16::from_le_bytes(b) & 0x7c00 != 0x7c00),
        "bf16" => data.as_chunks::<2>().0.iter().all(|&b| u16::from_le_bytes(b) & 0x7f80 != 0x7f80),
        _ => true,
    };
    if !values_ok {
        return ("blob", Vec::new());
    }
    (dtype, shape)
}

fn file_has_xyloq_magic(path: &Path) -> Result<bool> {
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0u8; xyloq_layout::XYLOQ_MAGIC.len()];
    let mut read = 0usize;
    while read < magic.len() {
        match file.read(&mut magic[read..]) {
            Ok(0) => return Ok(false),
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(xyloq_layout::has_xyloq_magic(&magic))
}

#[derive(Clone, Debug)]
struct XyloqSection {
    row_name: Option<String>,
    byte_len: u64,
}

struct XyloqReaderBacking {
    reader: xyloq::Reader,
    sections: Vec<XyloqSection>,
}

impl XyloqReaderBacking {
    fn section(&self, section_id: u32) -> Result<&XyloqSection> {
        self.sections.get(section_id as usize).ok_or_else(|| Error::Format(format!("unknown section_id {section_id}")))
    }

    fn read_section_range(&self, section_id: u32, offset: u64, dst: &mut [u8]) -> Result<()> {
        let sec = self.section(section_id)?;
        if offset.checked_add(dst.len() as u64).is_none_or(|e| e > sec.byte_len) {
            return Err(Error::Format(format!("section {section_id} range exceeds section bounds")));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let row = sec.row_name.as_deref().ok_or_else(|| Error::Format(format!("section {section_id} missing backing XyloQ row")))?;
        self.reader.read_range(row, offset, dst)?;
        Ok(())
    }

    fn read_section_all(&self, section_id: u32) -> Result<Cow<'_, [u8]>> {
        let sec = self.section(section_id)?;
        if sec.byte_len == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        let len = usize::try_from(sec.byte_len).map_err(|_| Error::Format(format!("section {section_id} size overflow")))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|e| Error::Format(format!("section {section_id} allocation failed: {e}")))?;
        buf.resize(len, 0);
        self.read_section_range(section_id, 0, &mut buf)?;
        Ok(Cow::Owned(buf))
    }
}

enum ReaderBacking {
    Native(Vec<u8>),
    Xyloq(Box<XyloqReaderBacking>),
}

impl fmt::Debug for ReaderBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(v) => f.debug_struct("Native").field("bytes", &v.len()).finish(),
            Self::Xyloq(xq) => f
                .debug_struct("Xyloq")
                .field("file_bytes", &xq.reader.file_bytes())
                .field("sections", &xq.sections.len())
                .finish(),
        }
    }
}

/// Reader for `.dxpack` (`DXPK` v1) and XyloQ 1.0 archives.
#[derive(Debug)]
pub struct DxPackReader {
    backing: ReaderBacking,
    header: DxPackHeader,
    toc: Vec<TocEntry>,
    manifest: DxPackManifest,
}

impl DxPackReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if file_has_xyloq_magic(path)? {
            return Self::open_xyloq(path);
        }
        Self::from_bytes(std::fs::read(path)?)
    }

    fn open_xyloq(path: &Path) -> Result<Self> {
        let reader = xyloq::Reader::open(path)?;
        let meta = xyloq_layout::parse_extra_metadata(reader.manifest()).map_err(Error::Format)?;

        let manifest_row = reader
            .row(&meta.manifest_row)
            .filter(|r| r.dtype == "blob")
            .ok_or_else(|| Error::Format(format!("XyloQ archive missing blob row '{}'", meta.manifest_row)))?;
        if manifest_row.len > xyloq_layout::MAX_MANIFEST_BYTES {
            return Err(Error::Format(format!(
                "XyloQ embedded manifest {} B exceeds limit {} B",
                manifest_row.len,
                xyloq_layout::MAX_MANIFEST_BYTES
            )));
        }
        let manifest_len = usize::try_from(manifest_row.len).map_err(|_| Error::Format("XyloQ manifest size overflow".into()))?;
        let mut manifest_bytes = vec![0u8; manifest_len];
        reader.read_range(&meta.manifest_row, 0, &mut manifest_bytes)?;
        let manifest: DxPackManifest = serde_json::from_slice(&manifest_bytes)?;
        if manifest.format_version != DXPACK_MANIFEST_VERSION {
            return Err(Error::Format(format!("unsupported manifest format_version {}", manifest.format_version)));
        }

        let mut sections = Vec::with_capacity(meta.sections.len());
        let mut toc = Vec::with_capacity(meta.sections.len());
        for sec in meta.sections {
            let kind = SectionKind::from_u16(sec.kind_u16)?;
            let row_offset = if let Some(ref row_name) = sec.row_name {
                let row = reader
                    .row(row_name)
                    .ok_or_else(|| Error::Format(format!("XyloQ archive missing section row '{row_name}'")))?;
                if row.len != sec.byte_len {
                    return Err(Error::Format(format!("XyloQ row '{row_name}' length {} != declared {}", row.len, sec.byte_len)));
                }
                row.offset
            } else {
                0
            };
            toc.push(TocEntry {
                section_id: sec.section_id,
                kind,
                compression: Compression::None,
                flags: TOC_FLAG_PAGE_ALIGNED,
                file_offset: row_offset,
                stored_size: sec.byte_len,
                uncompressed_size: sec.byte_len,
                stored_crc32: 0,
                uncompressed_crc32: 0,
                sha256: [0u8; 32],
            });
            sections.push(XyloqSection { row_name: sec.row_name, byte_len: sec.byte_len });
        }

        let mut flags = FLAG_HAS_SHA256;
        if !manifest.weight_pools.is_empty() {
            flags |= FLAG_HAS_SHARED_WEIGHT_POOL;
        }
        let header = DxPackHeader {
            version: DXPK_VERSION,
            flags,
            manifest_offset: manifest_row.offset,
            manifest_size: manifest_row.len,
            manifest_crc32: crc32fast::hash(&manifest_bytes),
            toc_count: toc.len() as u32,
            toc_offset: 0,
            payload_offset: 0,
            total_size: reader.file_bytes(),
            header_crc32: 0,
            toc_crc32: 0,
        };

        Ok(Self { backing: ReaderBacking::Xyloq(Box::new(XyloqReaderBacking { reader, sections })), header, toc, manifest })
    }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self> {
        if xyloq_layout::has_xyloq_magic(&raw) {
            return Err(Error::Invalid("XyloQ archives must be opened from a file path via DxPackReader::open".into()));
        }
        let header = DxPackHeader::decode(&raw)?;
        if header.total_size != raw.len() as u64 {
            return Err(Error::Format(format!("DXPK total_size {} does not match file length {}", header.total_size, raw.len())));
        }
        let toc_bytes =
            (header.toc_count as u64).checked_mul(TOC_ENTRY_SIZE as u64).ok_or_else(|| Error::Format("TOC size overflow".into()))?;
        let toc_end = header
            .toc_offset
            .checked_add(toc_bytes)
            .filter(|&e| e <= raw.len() as u64)
            .ok_or_else(|| Error::Format("TOC extends past end of file".into()))?;
        let toc_slice = &raw[header.toc_offset as usize..toc_end as usize];
        let toc_crc = crc32fast::hash(toc_slice);
        if toc_crc != header.toc_crc32 {
            return Err(Error::Checksum(format!("TOC CRC-32 mismatch: stored {:#010x}, computed {toc_crc:#010x}", header.toc_crc32)));
        }
        let mut toc = Vec::with_capacity(header.toc_count as usize);
        for i in 0..header.toc_count as usize {
            let entry = TocEntry::decode(&toc_slice[i * TOC_ENTRY_SIZE..(i + 1) * TOC_ENTRY_SIZE])?;
            if entry.section_id != i as u32 {
                return Err(Error::Format(format!("TOC entry {i} has mismatched section_id {}", entry.section_id)));
            }
            toc.push(entry);
        }

        let m_end = header
            .manifest_offset
            .checked_add(header.manifest_size)
            .filter(|&e| e <= raw.len() as u64)
            .ok_or_else(|| Error::Format("manifest extends past end of file".into()))?;
        let m_slice = &raw[header.manifest_offset as usize..m_end as usize];
        let m_crc = crc32fast::hash(m_slice);
        if m_crc != header.manifest_crc32 {
            return Err(Error::Checksum(format!(
                "manifest CRC-32 mismatch: stored {:#010x}, computed {m_crc:#010x}",
                header.manifest_crc32
            )));
        }
        let manifest: DxPackManifest = serde_json::from_slice(m_slice)?;
        if manifest.format_version != DXPACK_MANIFEST_VERSION {
            return Err(Error::Format(format!("unsupported manifest format_version {}", manifest.format_version)));
        }

        Ok(Self { backing: ReaderBacking::Native(raw), header, toc, manifest })
    }

    pub fn is_xyloq(&self) -> bool {
        matches!(self.backing, ReaderBacking::Xyloq(_))
    }

    pub fn header(&self) -> &DxPackHeader {
        &self.header
    }

    pub fn toc(&self) -> &[TocEntry] {
        &self.toc
    }

    pub fn manifest(&self) -> &DxPackManifest {
        &self.manifest
    }

    /// Borrow stored bytes directly from a native DXPK archive (zero-copy).
    pub fn raw_section_bytes(&self, section_id: u32) -> Result<&[u8]> {
        let ReaderBacking::Native(raw) = &self.backing else {
            return Err(Error::Invalid("raw_section_bytes is only available for native DXPK archives; use read_section".into()));
        };
        let entry = self.toc.get(section_id as usize).ok_or_else(|| Error::Format(format!("unknown section_id {section_id}")))?;
        let start = usize::try_from(entry.file_offset).map_err(|_| Error::Format("section offset overflow".into()))?;
        let len = usize::try_from(entry.stored_size).map_err(|_| Error::Format("section size overflow".into()))?;
        let end = start
            .checked_add(len)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| Error::Format(format!("section {section_id} extends past end of file")))?;
        Ok(&raw[start..end])
    }

    /// Read a logical section, zero-copy when uncompressed in native DXPK, decompressed when
    /// compressed, or block-verified via `xyloq::Reader` when backed by XyloQ 1.0.
    pub fn read_section(&self, section_id: u32) -> Result<Cow<'_, [u8]>> {
        if let ReaderBacking::Xyloq(xq) = &self.backing {
            return xq.read_section_all(section_id);
        }
        let entry = self.toc.get(section_id as usize).ok_or_else(|| Error::Format(format!("unknown section_id {section_id}")))?;
        let stored = self.raw_section_bytes(section_id)?;
        let stored_crc = crc32fast::hash(stored);
        if stored_crc != entry.stored_crc32 {
            return Err(Error::Checksum(format!(
                "section {section_id} stored CRC-32 mismatch: stored {:#010x}, computed {stored_crc:#010x}",
                entry.stored_crc32
            )));
        }
        if entry.compression == Compression::None {
            if stored.len() as u64 != entry.uncompressed_size {
                return Err(Error::Format(format!("section {section_id} size mismatch")));
            }
            return Ok(Cow::Borrowed(stored));
        }
        let uncomp_len = usize::try_from(entry.uncompressed_size).map_err(|_| Error::Format("uncompressed size overflow".into()))?;
        let decompressed = decompress_bytes(stored, entry.compression, uncomp_len)?;
        let uncomp_crc = crc32fast::hash(&decompressed);
        if uncomp_crc != entry.uncompressed_crc32 {
            return Err(Error::Checksum(format!(
                "section {section_id} uncompressed CRC-32 mismatch: stored {:#010x}, computed {uncomp_crc:#010x}",
                entry.uncompressed_crc32
            )));
        }
        Ok(Cow::Owned(decompressed))
    }

    /// Read a host tensor's bytes by name.
    pub fn host_tensor_bytes(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        let entry = self
            .manifest
            .host_tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| Error::Invalid(format!("host tensor '{name}' not found")))?;
        if let ReaderBacking::Xyloq(xq) = &self.backing {
            let sec = xq.section(entry.section_id)?;
            if entry.offset_in_section.checked_add(entry.byte_len).is_none_or(|end| end > sec.byte_len) {
                return Err(Error::Format(format!("host tensor '{name}' exceeds section bounds")));
            }
            if entry.byte_len == 0 {
                return Ok(Cow::Borrowed(&[]));
            }
            let len = usize::try_from(entry.byte_len).map_err(|_| Error::Format(format!("host tensor '{name}' size overflow")))?;
            let mut buf = vec![0u8; len];
            xq.read_section_range(entry.section_id, entry.offset_in_section, &mut buf)?;
            return Ok(Cow::Owned(buf));
        }
        let sec = self.read_section(entry.section_id)?;
        let range = usize::try_from(entry.offset_in_section)
            .ok()
            .zip(usize::try_from(entry.byte_len).ok())
            .and_then(|(start, len)| Some((start, start.checked_add(len)?)))
            .filter(|&(_, end)| end <= sec.len());
        let Some((start, end)) = range else {
            return Err(Error::Format(format!("host tensor '{name}' exceeds section bounds")));
        };
        match sec {
            Cow::Borrowed(b) => Ok(Cow::Borrowed(&b[start..end])),
            Cow::Owned(v) => Ok(Cow::Owned(v[start..end].to_vec())),
        }
    }

    pub fn tokenizer_bytes(&self) -> Result<Option<Cow<'_, [u8]>>> {
        self.manifest.tokenizer_section_id.map(|id| self.read_section(id)).transpose()
    }

    pub fn chat_template_bytes(&self) -> Result<Option<Cow<'_, [u8]>>> {
        self.manifest.chat_template_section_id.map(|id| self.read_section(id)).transpose()
    }

    /// Reassemble the exact packed weight blob for a bundled graph from its shared weight pool.
    pub fn reconstruct_graph_weight(&self, graph_name: &str) -> Result<Vec<u8>> {
        let g = self
            .manifest
            .graphs
            .iter()
            .find(|g| g.name == graph_name)
            .ok_or_else(|| Error::Invalid(format!("graph '{graph_name}' not found")))?;
        if g.weight_bytes == 0 {
            return Ok(Vec::new());
        }
        if g.weight_refs.is_empty() {
            return Err(Error::Format(format!("graph '{graph_name}' has weight_bytes={} but no weight_refs", g.weight_bytes)));
        }
        if let ReaderBacking::Xyloq(xq) = &self.backing {
            let expected_len = g.weight_bytes as usize;
            let mut out = vec![0u8; expected_len];
            let mut written = 0usize;
            for r in &g.weight_refs {
                let desc = self
                    .manifest
                    .weight_pools
                    .iter()
                    .find(|p| p.pool_id == r.pool_id)
                    .ok_or_else(|| Error::Format(format!("missing weight pool {}", r.pool_id)))?;
                let g_start = usize::try_from(r.graph_weight_offset).map_err(|_| Error::Format("graph offset overflow".into()))?;
                let len = usize::try_from(r.byte_len).map_err(|_| Error::Format("slice length overflow".into()))?;
                let g_end = g_start
                    .checked_add(len)
                    .filter(|&e| e <= out.len())
                    .ok_or_else(|| Error::Format("weight slice out of pool or graph bounds".into()))?;
                xq.read_section_range(desc.section_id, r.pool_offset, &mut out[g_start..g_end])?;
                written += len;
            }
            if written != expected_len {
                return Err(Error::Format(format!("reconstructed weight size {written} != expected {expected_len}")));
            }
            return Ok(out);
        }
        let mut pools = std::collections::BTreeMap::new();
        for r in &g.weight_refs {
            if let std::collections::btree_map::Entry::Vacant(slot) = pools.entry(r.pool_id) {
                let desc = self
                    .manifest
                    .weight_pools
                    .iter()
                    .find(|p| p.pool_id == r.pool_id)
                    .ok_or_else(|| Error::Format(format!("missing weight pool {}", r.pool_id)))?;
                slot.insert(self.read_section(desc.section_id)?);
            }
        }
        reconstruct_weight_blob_from(|id| pools.get(&id).map(|p| p.as_ref()), &g.weight_refs, g.weight_bytes as usize)
    }

    /// Reconstruct a standalone valid `.dxnn` v9 container for any bundled graph.
    pub fn reconstruct_dxnn(&self, graph_name: &str) -> Result<Dxnn> {
        let g = self
            .manifest
            .graphs
            .iter()
            .find(|g| g.name == graph_name)
            .ok_or_else(|| Error::Invalid(format!("graph '{graph_name}' not found")))?;
        let rmap = self.read_section(g.rmap_section_id)?.into_owned();
        let meta_bytes = self.read_section(g.meta_section_id)?;
        let meta: GraphMetaPayload = serde_json::from_slice(&meta_bytes)?;
        let weight = self.reconstruct_graph_weight(graph_name)?;

        let mut d = Dxnn::new(meta.hw_config);
        d.set_section(&["merged_model"], Kind::Bytes, Vec::new());
        d.set_object(&["npu_models"]);
        d.set_object(&["cpu_models"]);
        d.set_section(&["graph_info"], Kind::Str, serde_json::to_vec_pretty(&meta.graph_info)?);
        if let Some(cc) = &meta.compile_config {
            d.set_section(&["compile_config"], Kind::Str, serde_json::to_vec(cc)?);
        }
        let t = meta.target.as_str();
        let gn = meta.npu_graph_name.as_str();
        d.set_section(&["compiled_data", t, gn, "rmap"], Kind::Bytes, rmap);
        d.set_section(&["compiled_data", t, gn, "weight"], Kind::Bytes, weight);
        d.set_section(&["compiled_data", t, gn, "rmap_info"], Kind::Str, serde_json::to_vec_pretty(&meta.rmap_info)?);
        d.set_object(&["vis_npu_models"]);
        d.set_object(&["vis_cpu_models"]);
        if let Some(ext) = &g.xylo_ext {
            attach_xylo_ext(&mut d, ext)?;
        }
        Ok(d)
    }
}

/// Comprehensive structural and cryptographic validator for `.dxpack` archives.
pub struct DxPackValidator;

impl DxPackValidator {
    pub fn validate(reader: &DxPackReader, verify_sha256: bool) -> ValidationReport {
        let mut issues = Vec::new();
        let sha256_verified = match &reader.backing {
            ReaderBacking::Xyloq(xq) => {
                if let Err(e) = xq.reader.verify() {
                    issues.push(format!("xyloq verification failed: {e}"));
                }
                true
            }
            ReaderBacking::Native(_) => {
                let h = reader.header();
                if !h.manifest_offset.is_multiple_of(PAGE_ALIGN) {
                    issues.push(format!("manifest_offset {} is not 4 KiB aligned", h.manifest_offset));
                }
                if !h.payload_offset.is_multiple_of(PAGE_ALIGN) {
                    issues.push(format!("payload_offset {} is not 4 KiB aligned", h.payload_offset));
                }
                if h.payload_offset < h.manifest_offset + h.manifest_size {
                    issues.push("payload_offset overlaps manifest".into());
                }

                let mut prev_end = h.payload_offset;
                for entry in reader.toc() {
                    if !entry.file_offset.is_multiple_of(PAGE_ALIGN) {
                        issues.push(format!("section {} offset {} is not 4 KiB aligned", entry.section_id, entry.file_offset));
                    }
                    if entry.file_offset < prev_end {
                        issues.push(format!("section {} overlaps previous section", entry.section_id));
                    }
                    prev_end = entry.file_offset.saturating_add(entry.stored_size);
                    match reader.read_section(entry.section_id) {
                        Ok(data) => {
                            if verify_sha256 {
                                let actual = sha256_bytes(&data);
                                if actual != entry.sha256 {
                                    issues.push(format!("section {} SHA-256 mismatch", entry.section_id));
                                }
                            }
                        }
                        Err(e) => issues.push(format!("section {}: {e}", entry.section_id)),
                    }
                }
                verify_sha256
            }
        };

        let num_sections = reader.toc().len() as u32;
        let m = reader.manifest();
        let mut pool_sizes: BTreeMap<u32, u64> = BTreeMap::new();
        for p in &m.weight_pools {
            if p.section_id >= num_sections {
                issues.push(format!("weight pool {} references invalid section {}", p.pool_id, p.section_id));
            } else {
                let sz = reader.toc()[p.section_id as usize].uncompressed_size;
                if sz != p.total_bytes {
                    issues.push(format!("weight pool {} total_bytes {} != section size {sz}", p.pool_id, p.total_bytes));
                }
                pool_sizes.insert(p.pool_id, sz);
            }
        }

        for g in &m.graphs {
            if g.rmap_section_id >= num_sections {
                issues.push(format!("graph '{}' invalid rmap_section_id {}", g.name, g.rmap_section_id));
            }
            if g.meta_section_id >= num_sections {
                issues.push(format!("graph '{}' invalid meta_section_id {}", g.name, g.meta_section_id));
            }
            let mut covered = 0u64;
            let mut spans = Vec::with_capacity(g.weight_refs.len());
            for r in &g.weight_refs {
                match pool_sizes.get(&r.pool_id) {
                    Some(&psz) => {
                        if r.pool_offset.saturating_add(r.byte_len) > psz {
                            issues.push(format!("graph '{}' weight slice exceeds pool {}", g.name, r.pool_id));
                        }
                    }
                    None => issues.push(format!("graph '{}' references missing pool {}", g.name, r.pool_id)),
                }
                covered = covered.saturating_add(r.byte_len);
                match r.graph_weight_offset.checked_add(r.byte_len).filter(|&end| end <= u64::from(g.weight_bytes)) {
                    Some(end) => spans.push((r.graph_weight_offset, end)),
                    None => issues.push(format!("graph '{}' weight slice lies outside its weight", g.name)),
                }
            }
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[1].0 < w[0].1) {
                issues.push(format!("graph '{}' weight slices overlap", g.name));
            }
            if covered != u64::from(g.weight_bytes) {
                issues.push(format!("graph '{}' weight_refs cover {covered} B != weight_bytes {}", g.name, g.weight_bytes));
            }
            if let Some(ext) = &g.xylo_ext
                && let Err(e) = validate_xylo_ext(ext)
            {
                issues.push(format!("graph '{}' xylo_ext invalid: {e}", g.name));
            }
        }

        for t in &m.host_tensors {
            if t.section_id >= num_sections {
                issues.push(format!("host tensor '{}' invalid section_id {}", t.name, t.section_id));
            } else {
                let sz = reader.toc()[t.section_id as usize].uncompressed_size;
                if t.offset_in_section.saturating_add(t.byte_len) > sz {
                    issues.push(format!("host tensor '{}' exceeds section {} size", t.name, t.section_id));
                }
            }
        }

        if let Some(id) = m.tokenizer_section_id
            && id >= num_sections
        {
            issues.push(format!("invalid tokenizer_section_id {id}"));
        }
        if let Some(id) = m.chat_template_section_id
            && id >= num_sections
        {
            issues.push(format!("invalid chat_template_section_id {id}"));
        }
        if let Some(dag) = &m.hybrid_dag
            && let Err(e) = validate_hybrid_dag(dag)
        {
            issues.push(format!("manifest hybrid_dag invalid: {e}"));
        }
        if let Some(chain) = &m.exec_chain
            && let Err(e) = validate_exec_chain(chain)
        {
            issues.push(format!("manifest exec_chain invalid: {e}"));
        }

        ValidationReport { ok: issues.is_empty(), sections_checked: reader.toc().len(), sha256_verified, issues }
    }
}

struct ExtractedDxnn {
    hw_config: serde_json::Value,
    graph_info: serde_json::Value,
    rmap_info: serde_json::Value,
    compile_config: Option<serde_json::Value>,
    target: String,
    npu_graph_name: String,
    rmap: Vec<u8>,
    weight: Vec<u8>,
    commands: u32,
    input_bytes: u32,
    output_bytes: u32,
    output_arena: u32,
    inputs: Vec<GraphTensorDesc>,
    outputs: Vec<GraphTensorDesc>,
    xylo_ext: Option<XyloExt>,
}

fn extract_dxnn_parts(dxnn: &Dxnn) -> Result<ExtractedDxnn> {
    let rmap_path = dxnn
        .paths()
        .find(|p| p.len() == 4 && p[0] == "compiled_data" && p[3] == "rmap")
        .ok_or_else(|| Error::Format("DXNN file has no compiled_data/<target>/<graph>/rmap section".into()))?
        .clone();
    let target = rmap_path[1].clone();
    let npu_graph_name = rmap_path[2].clone();

    let rmap = dxnn
        .section(&["compiled_data", &target, &npu_graph_name, "rmap"])
        .ok_or_else(|| Error::Format("missing rmap section".into()))?
        .to_vec();
    let weight = dxnn.section(&["compiled_data", &target, &npu_graph_name, "weight"]).unwrap_or(&[]).to_vec();
    let rmap_info = dxnn
        .section_json(&["compiled_data", &target, &npu_graph_name, "rmap_info"])
        .ok_or_else(|| Error::Format("missing rmap_info section".into()))?;
    let graph_info = dxnn.section_json(&["graph_info"]).ok_or_else(|| Error::Format("missing graph_info section".into()))?;
    let compile_config = dxnn.section_json(&["compile_config"]);
    let hw_config = dxnn.header.get("hw_config").cloned().unwrap_or(serde_json::Value::Null);

    let commands = rmap_info.get("counts").and_then(|c| c.get("cmd")).and_then(|v| v.as_u64()).unwrap_or((rmap.len() / 960) as u64) as u32;

    let mem_size = |name: &str| -> u32 {
        rmap_info
            .get("memory")
            .and_then(|m| m.as_array())
            .into_iter()
            .flatten()
            .find(|m| m.get("name").and_then(|n| n.as_str()) == Some(name))
            .and_then(|m| m.get("size").and_then(|s| s.as_u64()))
            .unwrap_or(0) as u32
    };
    let input_bytes = mem_size("INPUT");
    let output_arena = mem_size("OUTPUT");

    let parse_tensors = |key: &str| -> Vec<GraphTensorDesc> {
        rmap_info
            .get(key)
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .map(|t| {
                let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let dtype = t.get("dtype").and_then(|v| v.as_str()).unwrap_or("FLOAT32").to_string();
                let shape = t
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
                    .unwrap_or_default();
                let offset =
                    t.get("memory").and_then(|m| m.get("offset")).or_else(|| t.get("offset")).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let bytes =
                    t.get("memory").and_then(|m| m.get("size")).or_else(|| t.get("size")).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                GraphTensorDesc { name, dtype, shape, offset, bytes }
            })
            .collect()
    };

    let inputs = parse_tensors("inputs");
    let outputs = parse_tensors("outputs");
    let output_bytes = outputs.iter().map(|t| t.offset.saturating_add(t.bytes)).max().unwrap_or(output_arena);
    let xylo_ext = read_xylo_ext(dxnn)?;

    Ok(ExtractedDxnn {
        hw_config,
        graph_info,
        rmap_info,
        compile_config,
        target,
        npu_graph_name,
        rmap,
        weight,
        commands,
        input_bytes,
        output_bytes,
        output_arena,
        inputs,
        outputs,
        xylo_ext,
    })
}

fn infer_bitwidths(compile_config: &Option<serde_json::Value>, ext: Option<&XyloExt>) -> Vec<u8> {
    let mut bits = BTreeSet::new();
    if let Some(q) = ext.and_then(|e| e.quant.as_ref()) {
        if let Some(d) = q.default_bits {
            bits.insert(d.bits());
        }
        for b in &q.blocks {
            bits.insert(b.weight_bits.bits());
        }
    }
    if bits.is_empty()
        && let Some(w) = compile_config.as_ref().and_then(|c| c.get("weight_bit").or_else(|| c.get("wbit"))).and_then(|v| v.as_u64())
    {
        bits.insert(w as u8);
    }
    if bits.is_empty() {
        bits.insert(8);
    }
    bits.into_iter().collect()
}
