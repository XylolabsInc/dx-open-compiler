// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Change how many rows the prompt programs of an N40 pack read at once.
//!
//! Only the core programs of the prompt variant are replaced. Weights, parameters, the one-row
//! variant, cluster controllers, loaders and every address stay as they are in the pack.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use n40c_container::{
    BlobKind, InbEntry, IvgMode, MmaEntry, N40File, RlcRegion, TARGET_ARCH_NPU40_RB, TailSection,
    TargetLoc,
};
use n40c_emit::prompt_programs::{
    Shape, TemporaryFile, check_clusters, check_order, gemm_shape, input_row, is_core_program,
    launch, launch_prompt, metadata, number, same_program,
};
use n40c_ext::{
    ArchComponentRef, CompressionKind, EntryKind, N40P_HEADER_SIZE, N40PackHeader, N40PackReader,
    N40PackValidator, PAYLOAD_ALIGN, StreamChunkDesc, TOC_ENTRY_SIZE, TocEntry, align_up,
    compress_bytes, hex_encode, sha256_bytes,
};
use n40c_isa::Instruction;
use n40c_sim::{Npu40Vm, VmConfig, validate_container};
use n40c_target::gemm::compile_npu40_gemm_variants_at;
use n40c_target::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedActLayout, BatchedGemmKnobs, CoreMode,
    batched_super_chunk_lim,
};
use serde_json::{Value, value::RawValue};
use sha2::{Digest, Sha256};

#[derive(Parser)]
#[command(about = "Change or verify prompt row counts in an N40 pack")]
struct Args {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    #[arg(long, value_name = "ROLE=ROWS")]
    rows: Vec<String>,
    #[arg(long)]
    check: bool,
    #[arg(long, value_name = "PACK", conflicts_with_all = ["input", "output", "rows", "check"])]
    verify: Option<PathBuf>,
    #[arg(long, requires = "verify")]
    against: Option<PathBuf>,
    #[arg(long, value_delimiter = ',', requires = "verify")]
    layers: Vec<usize>,
}

struct Projection {
    shape: Shape,
    rows: usize,
}

fn components<'a>(pack: &'a N40PackReader<'_>) -> Result<&'a [ArchComponentRef]> {
    Ok(&pack
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .context("missing xylo_arch")?
        .components)
}

fn layer(component: &ArchComponentRef) -> Result<Option<usize>> {
    let Some(rest) = component.name.strip_prefix("layer_") else {
        return Ok(None);
    };
    let (index, _) = rest
        .split_once('_')
        .context("malformed layer component name")?;
    Ok(Some(index.parse()?))
}

fn projection(
    n40: &N40File,
    pack: &N40PackReader<'_>,
    component: &ArchComponentRef,
) -> Result<Option<Projection>> {
    let has_prompt = n40.bundles.iter().any(|b| {
        matches!(&b.tail, TailSection::V8InbIvg { ivg, .. }
            if ivg.iter().any(|mode| mode.variants.iter().any(|v| {
                v.name.starts_with("prefill_")
                    || v.conds.iter().any(|c| c.cond_type == 3 && c.axis == 8193 && c.op == 5 && c.value > 1)
            })))
    });
    if !has_prompt && n40.mma.is_empty() {
        return Ok(None);
    }
    let meta = metadata(n40)?;
    let dispatch = &meta["n40c_sim"]["gemm_variants_v1"];
    if dispatch.is_null() && !has_prompt {
        return Ok(None);
    }
    let [bundle] = n40.bundles.as_slice() else {
        bail!("expected one GEMM bundle");
    };
    ensure!(
        n40.header.format_version == 8 && n40.header.target_arch == TARGET_ARCH_NPU40_RB,
        "expected an PCIe NPU card N40v8 container"
    );
    let TailSection::V8InbIvg { inb, ivg } = &bundle.tail else {
        bail!("missing @INB/@IVG");
    };
    let [mode] = ivg.as_slice() else {
        bail!("expected one IVG mode")
    };
    let prompt = match mode.mode_id {
        0x83 => CoreMode::Global4,
        0x84 => CoreMode::Global8,
        id => bail!("unsupported IVG mode {id:#x}"),
    };
    let [dec, pre] = mode.variants.as_slice() else {
        bail!("expected one decode and one prompt variant");
    };
    let [dv, pv] = dispatch["variants"]
        .as_array()
        .context("missing variant metadata")?
        .as_slice()
    else {
        bail!("expected two variant metadata records");
    };
    let rows = number(pv, "rows")?;
    ensure!(
        rows > 1 && rows <= usize::from(u16::MAX),
        "invalid prompt rows {rows}"
    );
    for (id, (variant, desc, m)) in [(dec, dv, 1), (pre, pv, rows)].into_iter().enumerate() {
        let [cond] = variant.conds.as_slice() else {
            bail!("expected one condition per variant")
        };
        ensure!(
            variant.variant_idx as usize == id
                && number(desc, "id")? == id
                && number(desc, "rows")? == m
                && cond.value == m as u64
                && (cond.cond_type, cond.axis, cond.op) == (3, 8193, 5),
            "inconsistent row dispatch for variant {id}"
        );
        ensure!(
            inb.iter()
                .any(|e| e.variant_id as usize == id && e.blob.kind == BlobKind::Instructions)
                && inb
                    .iter()
                    .any(|e| e.variant_id as usize == id && e.blob.kind == BlobKind::Bootstrap),
            "missing program or bootstrap for variant {id}"
        );
    }
    ensure!(
        inb.iter().all(|e| e.variant_id <= 1
            && matches!(e.blob.kind, BlobKind::Instructions | BlobKind::Bootstrap)),
        "unexpected variant or blob kind in @INB"
    );
    ensure!(
        pv.get("core_mode").is_none()
            && number(dispatch, "max_rows")? == rows
            && dv["input_layout"] == "row_major"
            && dv["output_layout"] == "row_major"
            && pv["output_layout"] == "planar_per_oc_tile",
        "unsupported variant metadata"
    );
    let decode = match dv.get("core_mode") {
        None => prompt,
        Some(v) if v == "global4" && prompt == CoreMode::Global8 => CoreMode::Global4,
        Some(v) => bail!("unsupported decode core mode {v}"),
    };
    let layout = match pv["input_layout"].as_str() {
        Some("planar_tile_major") => BatchedActLayout::PlanarTileMajor,
        Some("parity_chunk_row") => BatchedActLayout::ParityChunkRow,
        Some("row_major") => BatchedActLayout::RowMajor,
        Some("tile_major") => BatchedActLayout::TileMajor,
        _ => bail!("unknown prompt input layout"),
    };
    let (name, k, n, bits, [input_bits, output_bits]) = gemm_shape(n40)?;
    ensure!(
        component.input_shape == [1, i64::try_from(k)?]
            && component.output_shape == [1, i64::try_from(n)?],
        "manifest and simulator GEMM shapes disagree"
    );
    if let Some(quant) = &pack.manifest.xylo_ext.xylo_quant {
        // Quantization records use the projection name before OC sharding.
        let stem = if let Some((stem, suffix)) = name.rsplit_once("_s")
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
        {
            stem
        } else {
            name.as_str()
        };
        for q in quant
            .layers
            .iter()
            .filter(|q| q.name == stem || q.name == name)
        {
            ensure!(
                q.weight_bits == bits && q.act_bits == input_bits,
                "manifest precision disagrees"
            );
        }
    }
    let max_k_tiles = number(dispatch, "k_super_lim")?;
    let super_lim = number(pv, "k_super_lim")?;
    let mut knobs = Npu40GemmIsaKnobs::default().with_act_bits(input_bits, output_bits);
    knobs.max_k_tiles_per_super_chunk = max_k_tiles;
    ensure!(
        (2..=32).contains(&max_k_tiles)
            && number(dv, "k_super_lim")? == max_k_tiles
            && super_lim
                == batched_super_chunk_lim(rows as u32, knobs.in_tile_bytes(), max_k_tiles)
                    as usize,
        "inconsistent K super-chunk limit"
    );
    Ok(Some(Projection {
        shape: Shape {
            k,
            n,
            bits,
            version: n40.header.format_version,
            prompt,
            decode,
            knobs,
            layout,
        },
        rows,
    }))
}

#[derive(Clone, PartialEq, Eq)]
struct Placement {
    kind: BlobKind,
    locs: Vec<TargetLoc>,
    len: usize,
}

fn placements(n40: &N40File) -> Result<Vec<Placement>> {
    n40.bundles[0]
        .blobs
        .iter()
        .map(|blob| {
            ensure!(
                matches!(blob.kind, BlobKind::Weights | BlobKind::Params) && blob.locs.len() == 1,
                "unexpected resident blob kind or placement"
            );
            Ok(Placement {
                kind: blob.kind,
                locs: blob.locs.clone(),
                len: blob.data.len(),
            })
        })
        .collect()
}

#[derive(PartialEq, Eq)]
struct CompileKey {
    shape: Shape,
    rows: usize,
    resident: Vec<Placement>,
    io: [u64; 2],
}

struct Template {
    key: CompileKey,
    inb: Vec<InbEntry>,
    ivg: Vec<IvgMode>,
    variants: Value,
}

impl Template {
    fn compile(key: CompileKey) -> Result<Self> {
        let shape = &key.shape;
        let w_q = vec![
            0;
            shape
                .k
                .checked_mul(shape.n)
                .context("weight shape overflows")?
        ];
        let scales = vec![1.0; shape.n];
        let spec = Npu40GemmSpec {
            name: "prompt_rows",
            m: 1,
            k: shape.k,
            n: shape.n,
            bits: shape.bits,
            w_q: &w_q,
            w_scales: &scales,
            bias: None,
            in_scale: 1.0,
            out_scale: 1.0,
            out_scales: None,
            n40_version: shape.version,
            core_mode: shape.prompt,
            knobs: shape.knobs,
        };
        let resident = key
            .resident
            .iter()
            .map(|p| p.locs[0].npu_addr)
            .collect::<Vec<_>>();
        let n40 = compile_npu40_gemm_variants_at(
            &spec,
            &[key.rows],
            BatchedGemmKnobs {
                act_layout: shape.layout,
                decode_global4: shape.decode != shape.prompt,
                ..BatchedGemmKnobs::default()
            },
            &resident,
            key.io,
        )?;
        for (index, (old, new)) in key.resident.iter().zip(placements(&n40)?).enumerate() {
            ensure!(
                *old == new,
                "resident blob {index} ({:?}) differs in kind, placement or size ({} vs {} bytes)",
                old.kind,
                old.len,
                new.len
            );
        }
        ensure!(
            n40.bundles[0].blobs.len() == key.resident.len(),
            "resident blob count changed"
        );
        let variants = metadata(&n40)?["n40c_sim"]["gemm_variants_v1"].clone();
        let bundle = n40
            .bundles
            .into_iter()
            .next()
            .context("compiler returned no bundle")?;
        let TailSection::V8InbIvg { inb, ivg } = bundle.tail else {
            bail!("compiler returned no variant programs")
        };
        for entry in inb.iter().filter(|e| is_core_program(e)) {
            ensure!(
                entry
                    .patches
                    .iter()
                    .all(|p| { resident.contains(&p.base_addr) || key.io.contains(&p.base_addr) }),
                "a core program refers to memory other than its data"
            );
        }
        Ok(Self {
            key,
            inb,
            ivg,
            variants,
        })
    }

    /// Set the row count of the prompt variant in `n40` and, with `programs`, its core programs.
    /// Each new program is padded to the space of the old one, so no address changes and the
    /// original controllers and loaders still copy it.
    fn apply(&self, n40: &mut N40File, programs: bool) -> Result<()> {
        let mut meta = metadata(n40)?;
        let mma = &mut n40.mma[0];
        // Refuse metadata encodings that the codec cannot reproduce byte for byte.
        ensure!(
            MmaEntry::from_json(mma.schema_flags, &meta) == *mma,
            "noncanonical @MMA metadata"
        );
        meta["n40c_sim"]["gemm_variants_v1"] = self.variants.clone();
        *mma = MmaEntry::from_json(mma.schema_flags, &meta);
        let TailSection::V8InbIvg { inb, ivg } = &mut n40.bundles[0].tail else {
            bail!("missing @INB/@IVG");
        };
        ivg.clone_from(&self.ivg);
        check_order(inb, &self.inb)?;
        for (old, new) in inb.iter_mut().zip(&self.inb) {
            for region in &mut old.regions {
                if self.key.io.contains(&region.npu_addr) {
                    region.size = io_size(&new.regions, region)?;
                }
            }
            if !programs || old.variant_id != 1 || !is_core_program(old) {
                continue;
            }
            let space = old.blob.data.len();
            let mut data = new.blob.data.clone();
            ensure!(
                data.len() <= space && space.is_multiple_of(8),
                "a new program needs {} bytes, the pack has room for {space}",
                data.len()
            );
            data.resize(space, 0);
            old.blob.data = data;
            old.patches.clone_from(&new.patches);
        }
        n40.recompute_checksums();
        Ok(())
    }
}

fn io_size(regions: &[RlcRegion], old: &RlcRegion) -> Result<u64> {
    regions
        .iter()
        .find(|r| (r.npu_addr, r.kind) == (old.npu_addr, old.kind))
        .map(|r| r.size)
        .context("compiled program has no such input or output region")
}

#[derive(Default)]
struct Templates(Vec<Template>);

impl Templates {
    fn get(&mut self, key: CompileKey) -> Result<usize> {
        if let Some(i) = self.0.iter().position(|template| template.key == key) {
            return Ok(i);
        }
        self.0.push(Template::compile(key)?);
        Ok(self.0.len() - 1)
    }
}

fn self_check(raw: &[u8], rebuilt: &[u8], offsets: &[usize], n40: &N40File) -> Result<()> {
    if raw == rebuilt {
        return Ok(());
    }
    // Report the cause before the derived whole-file checksum at 0x14.
    let offset = raw
        .iter()
        .zip(rebuilt)
        .enumerate()
        .position(|(i, (a, b))| !(0x14..0x18).contains(&i) && a != b)
        .or_else(|| {
            (raw.len() == rebuilt.len())
                .then(|| raw.iter().zip(rebuilt).position(|(a, b)| a != b))
                .flatten()
        })
        .unwrap_or(raw.len().min(rebuilt.len()));
    let b = &n40.bundles[0];
    let inb = match &b.tail {
        TailSection::V8InbIvg { inb, .. } => inb.as_slice(),
        _ => &[],
    };
    for (index, (&start, blob)) in offsets
        .iter()
        .zip(b.blobs.iter().chain(inb.iter().map(|entry| &entry.blob)))
        .enumerate()
    {
        if let Some(rel) = offset.checked_sub(start).filter(|&i| i < blob.data.len()) {
            let word = rel / 8;
            let decode = |data: &[u8]| {
                data.get(start + word * 8..start + word * 8 + 8)
                    .and_then(|b| <[u8; 8]>::try_from(b).ok())
                    .map(|b| Instruction::from_le_bytes(b).decode())
            };
            if matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap) {
                bail!(
                    "self-check differs at byte {offset:#x}, blob {index} {} +{rel:#x}, word {word}: original {:?}, compiled {:?}",
                    blob.kind.label(),
                    decode(raw),
                    decode(rebuilt)
                );
            }
            bail!(
                "self-check differs at byte {offset:#x}, blob {index} {} +{rel:#x}",
                blob.kind.label()
            );
        }
    }
    bail!(
        "self-check differs at container byte {offset:#x}: original {:?}, compiled {:?}",
        raw.get(offset),
        rebuilt.get(offset)
    );
}

fn validate(n40: &N40File) -> Result<()> {
    let report = validate_container(n40);
    ensure!(
        report.is_ok(),
        "container validation failed: {:?}",
        report.errors().collect::<Vec<_>>()
    );
    Ok(())
}

struct Edit {
    template: usize,
    raw_len: usize,
    input_sha: [u8; 32],
}

fn prepare_edit(
    raw: &[u8],
    pack: &N40PackReader<'_>,
    component: &ArchComponentRef,
    rows: usize,
    templates: &mut Templates,
) -> Result<(Projection, Edit)> {
    let (mut n40, offsets) = N40File::parse_with_blob_offsets(raw)?;
    let proj = projection(&n40, pack, component)?.context("no prompt variant")?;
    ensure!(
        rows <= proj.rows,
        "the pack has room for programs of at most {} rows",
        proj.rows
    );
    let resident = placements(&n40)?;
    let b = &n40.bundles[0];
    let io = [b.inputs[0].locs[0].npu_addr, b.outputs[0].locs[0].npu_addr];
    let key = |rows| CompileKey {
        shape: proj.shape.clone(),
        rows,
        resident: resident.clone(),
        io,
    };
    // The compiler must reproduce the pack as it is: each core program command by command, and
    // the variant table, the variant metadata and the input and output sizes byte for byte. The
    // pack's controllers and loaders stay in place, so `check_clusters` and `validate` cover those.
    let old = templates.get(key(proj.rows))?;
    let TailSection::V8InbIvg { inb, .. } = &mut n40.bundles[0].tail else {
        bail!("missing @INB/@IVG");
    };
    for (variant, mode) in [(0, proj.shape.decode), (1, proj.shape.prompt)] {
        let entries: Vec<_> = inb.iter().filter(|e| e.variant_id == variant).collect();
        check_clusters(&entries, if mode == CoreMode::Global8 { 2 } else { 1 })?;
    }
    check_order(inb, &templates.0[old].inb)?;
    for (index, (old, new)) in inb.iter().zip(&templates.0[old].inb).enumerate() {
        if is_core_program(old) {
            same_program(old, new).with_context(|| {
                format!(
                    "self-check differs in program {index} {} of variant {}",
                    old.blob.kind.label(),
                    old.variant_id
                )
            })?;
        }
    }
    templates.0[old].apply(&mut n40, false)?;
    self_check(raw, &n40.to_bytes(), &offsets[0], &n40)?;
    let template = templates.get(key(rows))?;
    if rows != proj.rows {
        templates.0[template].apply(&mut n40, true)?;
    }
    validate(&n40)?;
    let raw_len = n40.to_bytes().len();
    Ok((
        proj,
        Edit {
            template,
            raw_len,
            input_sha: sha256_bytes(raw),
        },
    ))
}

type JsonObject = BTreeMap<String, Box<RawValue>>;

fn patch_record(raw: &RawValue, old: &Value, new: &Value) -> Result<Box<RawValue>> {
    if old == new {
        return Ok(raw.to_owned());
    }
    let mut object: JsonObject = serde_json::from_str(raw.get())?;
    for (key, value) in new.as_object().context("expected index record")? {
        if old.get(key) != Some(value) {
            object.insert(key.clone(), serde_json::value::to_raw_value(value)?);
        }
    }
    Ok(serde_json::value::to_raw_value(&object)?)
}

fn copy_span(src: &mut File, dst: &mut File, from: u64, len: u64) -> Result<()> {
    src.seek(SeekFrom::Start(from))?;
    ensure!(
        io::copy(&mut src.take(len), dst)? == len,
        "truncated input payload at {from:#x}"
    );
    Ok(())
}

struct PackIndex {
    header: N40PackHeader,
    toc: Vec<TocEntry>,
    copied: Vec<(usize, usize)>,
}

fn rebuild_pack(
    source: &mut File,
    dest: &mut File,
    pack: &N40PackReader<'_>,
    edits: &BTreeMap<usize, Edit>,
    templates: &Templates,
) -> Result<PackIndex> {
    let original = &pack.manifest;
    let mut manifest = original.clone();
    let mut header = pack.header;
    let mut json = vec![0; usize::try_from(header.manifest_size)?];
    source.seek(SeekFrom::Start(header.manifest_offset))?;
    source.read_exact(&mut json)?;
    let mut root: JsonObject = serde_json::from_slice(&json)?;
    let original_entries: Vec<Box<RawValue>> = serde_json::from_str(root["entries"].get())?;
    let mut stream: JsonObject = serde_json::from_str(root["stream_chunks"].get())?;
    let original_chunks: Vec<Box<RawValue>> = serde_json::from_str(stream["chunks"].get())?;

    let chunk_bytes = usize::try_from(original.default_chunk_bytes)?;
    ensure!(
        chunk_bytes > 0
            && chunk_bytes as u64 <= original.stream_chunks.max_chunk_bytes
            && original.stream_chunks.max_chunk_bytes <= n40c_ext::MAX_STREAM_CHUNK_BYTES,
        "invalid input pack chunk size"
    );
    let mut starts = BTreeMap::new();
    let mut index_space = header.manifest_size
        + 256 * (pack.toc.len() + original.entries.len() + original_chunks.len()) as u64;
    let mut toc_space = pack.toc.len() as u64 * TOC_ENTRY_SIZE as u64;
    for (&entry, edit) in edits {
        let meta = &original.entries[entry];
        let chunks = original.chunks_for_entry(&meta.name);
        let first = meta.toc_index as usize;
        let count = chunks.len().max(1);
        ensure!(
            first
                .checked_add(count)
                .is_some_and(|end| end <= pack.toc.len()),
            "invalid TOC range"
        );
        if !chunks.is_empty() {
            ensure!(
                chunks
                    .iter()
                    .enumerate()
                    .all(|(i, c)| c.toc_index as usize == first + i
                        && c.entry_name == meta.name
                        && c.logical_offset == i as u64 * chunk_bytes as u64
                        && (i + 1 == count || c.raw_len == chunk_bytes as u64)
                        && c.compression == meta.compression),
                "unsupported chunk layout for {}",
                meta.name
            );
        }
        ensure!(
            pack.toc[first..first + count]
                .iter()
                .all(|t| t.compression == meta.compression),
            "inconsistent compression for {}",
            meta.name
        );
        let new_count = if chunks.is_empty() {
            1
        } else {
            edit.raw_len.div_ceil(chunk_bytes)
        };
        // Space for the largest decimal offsets/sizes and the escaped entry name in new records.
        index_space += new_count as u64 * (512 + 6 * meta.name.len() as u64);
        toc_space += new_count as u64 * TOC_ENTRY_SIZE as u64;
        ensure!(
            starts
                .insert(first, (entry, count, !chunks.is_empty()))
                .is_none(),
            "entries share a modified TOC index"
        );
    }

    header.manifest_offset = N40P_HEADER_SIZE as u64;
    header.payload_offset = align_up(
        header.manifest_offset + index_space + toc_space + 7,
        PAYLOAD_ALIGN,
    );
    let mut end = header.payload_offset;
    let mut toc = Vec::new();
    let mut copied = Vec::new();
    let mut old_to_new = vec![None; pack.toc.len()];
    let mut replacement_chunks = BTreeMap::new();
    let mut index = 0;
    while index < pack.toc.len() {
        if let Some(&(entry, count, chunked)) = starts.get(&index) {
            ensure!(
                starts.range(index + 1..index + count).next().is_none(),
                "overlapping modified entries"
            );
            let meta = &mut manifest.entries[entry];
            let edit = &edits[&entry];
            let input = pack.read_entry(&meta.name)?;
            ensure!(
                sha256_bytes(&input) == edit.input_sha,
                "entry changed after preflight: {}",
                meta.name
            );
            let mut n40 = N40File::parse(&input)?;
            drop(input);
            templates.0[edit.template].apply(&mut n40, true)?;
            let raw = n40.to_bytes();
            drop(n40);
            ensure!(
                raw.len() == edit.raw_len,
                "entry changed after preflight: {}",
                meta.name
            );
            meta.toc_index = u32::try_from(toc.len())?;
            meta.raw_len = raw.len() as u64;
            meta.stored_len = 0;
            meta.crc32 = crc32fast::hash(&raw);
            meta.sha256 = hex_encode(&sha256_bytes(&raw));
            let step = if chunked { chunk_bytes } else { raw.len() };
            let parts = raw.chunks(step);
            let kind = if parts.len() > 1 {
                EntryKind::StreamChunk
            } else {
                meta.kind
            };
            let mut descriptors = Vec::new();
            for (i, part) in parts.enumerate() {
                let compressed = if meta.compression == CompressionKind::None {
                    None
                } else {
                    Some(compress_bytes(part, meta.compression)?)
                };
                let stored = compressed.as_deref().unwrap_or(part);
                let file_offset = align_up(end, PAYLOAD_ALIGN);
                let span = TocEntry {
                    entry_id: u32::try_from(toc.len())?,
                    kind,
                    compression: meta.compression,
                    file_offset,
                    stored_len: stored.len() as u64,
                    raw_len: part.len() as u64,
                    stored_crc32: crc32fast::hash(stored),
                    raw_crc32: crc32fast::hash(part),
                    raw_sha256: sha256_bytes(part),
                };
                dest.seek(SeekFrom::Start(file_offset))?;
                dest.write_all(stored)?;
                end = file_offset + span.stored_len;
                toc.push(span);
                meta.stored_len += span.stored_len;
                if chunked {
                    descriptors.push(StreamChunkDesc {
                        chunk_index: 0,
                        toc_index: span.entry_id,
                        entry_name: meta.name.clone(),
                        logical_offset: (i * step) as u64,
                        file_offset,
                        comp_len: span.stored_len,
                        raw_len: span.raw_len,
                        compression: span.compression,
                        crc32: span.raw_crc32,
                        sha256: hex_encode(&span.raw_sha256),
                    });
                }
            }
            if chunked {
                replacement_chunks.insert(meta.name.clone(), descriptors);
            }
            index += count;
        } else {
            let mut span = pack.toc[index];
            let from = span.file_offset;
            span.file_offset = align_up(end, PAYLOAD_ALIGN);
            span.entry_id = u32::try_from(toc.len())?;
            dest.seek(SeekFrom::Start(span.file_offset))?;
            copy_span(source, dest, from, span.stored_len)?;
            end = span.file_offset + span.stored_len;
            old_to_new[index] = Some(toc.len());
            copied.push((index, toc.len()));
            toc.push(span);
            index += 1;
        }
    }
    let remap = |old: u32| -> Result<usize> {
        old_to_new
            .get(old as usize)
            .copied()
            .flatten()
            .context("invalid or shared replaced TOC index")
    };

    let mut chunk_records = Vec::new();
    let mut chunk_ranges: BTreeMap<String, [u32; 2]> = BTreeMap::new();
    for (index, old) in original.stream_chunks.chunks.iter().enumerate() {
        let replacements = if let Some(new) = replacement_chunks.get_mut(&old.entry_name) {
            std::mem::take(new)
        } else {
            let mut new = old.clone();
            let toc_index = remap(old.toc_index)?;
            new.toc_index = u32::try_from(toc_index)?;
            new.file_offset = toc[toc_index].file_offset;
            vec![new]
        };
        for (i, mut new) in replacements.into_iter().enumerate() {
            new.chunk_index = u32::try_from(chunk_records.len())?;
            let range = chunk_ranges
                .entry(new.entry_name.clone())
                .or_insert([new.chunk_index, 0]);
            ensure!(
                range[0] + range[1] == new.chunk_index,
                "noncontiguous chunk descriptors"
            );
            range[1] += 1;
            let source_index = index + i;
            let value = serde_json::to_value(&new)?;
            let record = if let Some(old) = original.stream_chunks.chunks.get(source_index)
                && old.entry_name == new.entry_name
            {
                patch_record(
                    &original_chunks[source_index],
                    &serde_json::to_value(old)?,
                    &value,
                )?
            } else {
                serde_json::value::to_raw_value(&value)?
            };
            chunk_records.push(record);
        }
    }
    let entry_records = manifest
        .entries
        .iter_mut()
        .enumerate()
        .map(|(i, new)| {
            let old = &original.entries[i];
            if !edits.contains_key(&i) {
                new.toc_index = u32::try_from(remap(old.toc_index)?)?;
            }
            if new.chunk_range.is_some() {
                new.chunk_range =
                    Some(*chunk_ranges.get(&new.name).context("missing chunk range")?);
            }
            patch_record(
                &original_entries[i],
                &serde_json::to_value(old)?,
                &serde_json::to_value(new)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    root.insert(
        "entries".into(),
        serde_json::value::to_raw_value(&entry_records)?,
    );
    stream.insert(
        "chunks".into(),
        serde_json::value::to_raw_value(&chunk_records)?,
    );
    root.insert(
        "stream_chunks".into(),
        serde_json::value::to_raw_value(&stream)?,
    );

    if let Some(table) = &original.expert_table {
        let mut expert_index: JsonObject = serde_json::from_str(root["expert_table"].get())?;
        let records: Vec<Box<RawValue>> = serde_json::from_str(expert_index["experts"].get())?;
        let mut updated = Vec::with_capacity(records.len());
        for (old, raw) in table.experts.iter().zip(&records) {
            let mut new = old.clone();
            let i = remap(old.toc_index)?;
            new.toc_index = u32::try_from(i)?;
            new.file_offset = toc[i].file_offset;
            updated.push(patch_record(
                raw,
                &serde_json::to_value(old)?,
                &serde_json::to_value(new)?,
            )?);
        }
        expert_index.insert("experts".into(), serde_json::value::to_raw_value(&updated)?);
        root.insert(
            "expert_table".into(),
            serde_json::value::to_raw_value(&expert_index)?,
        );
    }

    let json = serde_json::to_vec(&root)?;
    header.manifest_size = json.len() as u64;
    header.manifest_crc32 = crc32fast::hash(&json);
    header.toc_offset = align_up(header.manifest_offset + header.manifest_size, 8);
    header.toc_count = u32::try_from(toc.len())?;
    header.total_size = end;
    ensure!(
        header.toc_offset + u64::from(header.toc_count) * TOC_ENTRY_SIZE as u64
            <= header.payload_offset,
        "updated pack index exceeds its reserved space"
    );
    dest.set_len(end)?;
    dest.seek(SeekFrom::Start(0))?;
    dest.write_all(&header.to_bytes())?;
    dest.write_all(&json)?;
    dest.seek(SeekFrom::Start(header.toc_offset))?;
    for span in &toc {
        dest.write_all(&span.to_bytes())?;
    }
    Ok(PackIndex {
        header,
        toc,
        copied,
    })
}

fn verify_copy(
    source: &mut File,
    dest: &mut File,
    pack: &N40PackReader<'_>,
    index: &PackIndex,
) -> Result<()> {
    let new = N40PackReader::from_file(dest.try_clone()?)?;
    N40PackValidator::verify_all(&new)?;
    ensure!(
        index.toc == new.toc && index.header.total_size == new.header.total_size,
        "index changed"
    );
    let mut a = [0; 64 * 1024];
    let mut b = [0; 64 * 1024];
    for &(i, j) in &index.copied {
        let (old, new) = (&pack.toc[i], &new.toc[j]);
        ensure!(
            old.stored_len == new.stored_len,
            "unchosen TOC entry {i} changed size"
        );
        source.seek(SeekFrom::Start(old.file_offset))?;
        dest.seek(SeekFrom::Start(new.file_offset))?;
        let mut left = old.stored_len;
        while left > 0 {
            let take = left.min(a.len() as u64) as usize;
            source.read_exact(&mut a[..take])?;
            dest.read_exact(&mut b[..take])?;
            ensure!(
                a[..take] == b[..take],
                "unchosen TOC entry {i} changed bytes"
            );
            left -= take as u64;
        }
    }
    Ok(())
}

fn file_hash(file: &mut File) -> Result<String> {
    file.seek(SeekFrom::Start(0))?;
    let mut hash = Sha256::new();
    let mut buf = [0; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(hex_encode(&hash.finalize()));
        }
        hash.update(&buf[..n]);
    }
}

struct Summary {
    role: String,
    shape: Shape,
    before: usize,
    after: usize,
    layers: BTreeSet<usize>,
}

fn rewrite(input: &Path, output: &Path, requests: &[String], check: bool) -> Result<()> {
    let mut requested = BTreeMap::new();
    for item in requests {
        let (role, rows) = item.split_once('=').context("--rows expects ROLE=ROWS")?;
        let rows = rows.parse::<usize>()?;
        ensure!(
            !role.is_empty() && rows > 1 && rows <= usize::from(u16::MAX),
            "invalid --rows {item}"
        );
        ensure!(
            requested.insert(role, rows).is_none(),
            "duplicate --rows role {role}"
        );
    }
    ensure!(!requested.is_empty(), "at least one --rows is required");
    match fs::symlink_metadata(output) {
        Ok(_) => bail!("output already exists: {}", output.display()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }

    let mut source = File::open(input)?;
    let pack = N40PackReader::from_file(source.try_clone()?)?;
    let mut templates = Templates::default();
    let mut edits = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut summaries: Vec<Summary> = Vec::new();
    for component in components(&pack)? {
        let role = component.role.as_str();
        let Some(&rows) = requested.get(role) else {
            continue;
        };
        let i = pack
            .manifest
            .entries
            .iter()
            .position(|e| e.name == component.name)
            .with_context(|| format!("missing entry {}", component.name))?;
        ensure!(
            pack.manifest.entries[i].kind == EntryKind::N40Subgraph,
            "{} is not a subgraph",
            component.name
        );
        let raw = pack.read_entry(&component.name)?;
        let (proj, edit) = prepare_edit(&raw, &pack, component, rows, &mut templates)
            .with_context(|| component.name.clone())?;
        seen.insert(role);
        if rows != proj.rows {
            ensure!(
                edits.insert(i, edit).is_none(),
                "duplicate component {}",
                component.name
            );
        }
        let summary = summaries.iter_mut().find(|s| {
            s.role == role && s.shape == proj.shape && s.before == proj.rows && s.after == rows
        });
        let layer = layer(component)?;
        if let Some(summary) = summary {
            summary.layers.extend(layer);
        } else {
            summaries.push(Summary {
                role: role.to_string(),
                shape: proj.shape,
                before: proj.rows,
                after: rows,
                layers: layer.into_iter().collect(),
            });
        }
    }
    for role in requested.keys() {
        ensure!(
            seen.contains(role),
            "no manifest components for role {role}"
        );
    }
    for s in summaries {
        let shape = s.shape;
        println!(
            "{} K={} N={} W{} A{} O{} rows={}->{} layers={} self-check=equal N40v{} decode={:?} prompt={:?} layout={:?} k_super_lim={}",
            s.role,
            shape.k,
            shape.n,
            shape.bits,
            shape.knobs.in_act_bits,
            shape.knobs.out_act_bits,
            s.before,
            s.after,
            s.layers.len(),
            shape.version,
            shape.decode,
            shape.prompt,
            shape.layout,
            shape.knobs.max_k_tiles_per_super_chunk,
        );
    }
    if !check {
        let (temp, mut dest) = TemporaryFile::beside(output)?;
        let index = if edits.is_empty() {
            copy_span(&mut source, &mut dest, 0, pack.header.total_size)?;
            PackIndex {
                header: pack.header,
                toc: pack.toc.clone(),
                copied: (0..pack.toc.len()).map(|i| (i, i)).collect(),
            }
        } else {
            rebuild_pack(&mut source, &mut dest, &pack, &edits, &templates)?
        };
        verify_copy(&mut source, &mut dest, &pack, &index)?;
        let sha = file_hash(&mut dest)?;
        dest.sync_all()?;
        temp.persist(output)?;
        println!("size={} sha256={sha}", index.header.total_size);
    }
    Ok(())
}

struct VerifyLocation<'a> {
    layer: usize,
    component: &'a ArchComponentRef,
    row_bytes: usize,
    wide: bool,
}

impl VerifyLocation<'_> {
    fn compare(&self, first_row: usize, label: &str, want: &[u8], got: &[u8]) -> Result<usize> {
        ensure!(
            want.len() == got.len(),
            "{label}: expected {} bytes, got {}",
            want.len(),
            got.len()
        );
        if let Some(i) = want.iter().zip(got).position(|(a, b)| a != b) {
            let byte = i % self.row_bytes;
            let column = if self.wide {
                byte / 128 * 64 + byte % 64
            } else {
                byte
            };
            let row = first_row + i / self.row_bytes;
            bail!(
                "layer={} projection={} row={row} column={column} {label}: expected byte {:#04x}, got {:#04x}{}",
                self.layer,
                self.component.name,
                want[i],
                got[i],
                if self.wide {
                    if byte % 128 < 64 { " (HI)" } else { " (LO)" }
                } else {
                    ""
                }
            );
        }
        Ok(want.len())
    }
}

fn verify_current(
    n40: &N40File,
    p: &Projection,
    loc: &VerifyLocation<'_>,
    input: &[u8],
) -> Result<(Vec<u8>, usize)> {
    let mut vm = Npu40Vm::new(VmConfig::default())?;
    let mut prompt = vm.load_n40_variant(n40, p.rows)?;
    let cold =
        launch_prompt(&mut vm, &mut prompt, &p.shape, p.rows, input).context("cold prompt")?;
    // Other rows for the warm start, so that data left from the cold one gives a wrong output.
    let row_in = input.len() / p.rows;
    let reversed: Vec<u8> = input.rchunks_exact(row_in).flatten().copied().collect();
    let warm =
        launch_prompt(&mut vm, &mut prompt, &p.shape, p.rows, &reversed).context("warm prompt")?;
    // Start decode in a fresh VM so prompt DDR writes and core state cannot affect its reference.
    drop(vm);
    let mut vm = Npu40Vm::new(VmConfig::default())?;
    let mut decode = vm.load_n40_variant(n40, 1)?;
    // Gather the full padded output (including O8 padding) for a bytewise comparison.
    decode.batched_planar_out = true;
    let mut compared = 0;
    for (r, row) in input.chunks_exact(row_in).enumerate() {
        let expected =
            launch(&mut vm, &mut decode, row).with_context(|| format!("decode row {r}"))?;
        let output =
            |rows: &[u8], at: usize| rows[at * loc.row_bytes..(at + 1) * loc.row_bytes].to_vec();
        compared += loc.compare(r, "decode vs cold prompt", &expected, &output(&cold, r))?;
        let warm = output(&warm, p.rows - 1 - r);
        compared += loc.compare(r, "decode vs warm prompt", &expected, &warm)?;
    }
    Ok((cold, compared))
}

fn verify_old(
    pack: &N40PackReader<'_>,
    loc: &VerifyLocation<'_>,
    new: &Projection,
    input: &[u8],
    expected: &[u8],
) -> Result<usize> {
    let component = components(pack)?
        .iter()
        .find(|c| c.name == loc.component.name && c.role == loc.component.role)
        .context("matching projection missing from old pack")?;
    let n40 = N40File::parse(&pack.read_entry(&component.name)?)?;
    let old = projection(&n40, pack, component)?.context("old pack has no prompt variant")?;
    ensure!(
        (
            old.shape.k,
            old.shape.n,
            old.shape.bits,
            old.shape.knobs.in_act_bits,
            old.shape.knobs.out_act_bits
        ) == (
            new.shape.k,
            new.shape.n,
            new.shape.bits,
            new.shape.knobs.in_act_bits,
            new.shape.knobs.out_act_bits
        ),
        "old projection has different shape or precision"
    );
    validate(&n40)?;
    let mut vm = Npu40Vm::new(VmConfig::default())?;
    let mut prog = vm.load_n40_variant(&n40, old.rows)?;
    let row_in = input.len() / new.rows;
    let block_in = row_in * old.rows;
    let mut compared = 0;
    for (block, data) in input.chunks(block_in).enumerate() {
        let mut padded = data.to_vec();
        padded.resize(block_in, 0);
        let got = launch_prompt(&mut vm, &mut prog, &old.shape, old.rows, &padded)?;
        let first_row = block * old.rows;
        let end_row = first_row + data.len() / row_in;
        compared += loc.compare(
            first_row,
            "new vs old prompt",
            &expected[first_row * loc.row_bytes..end_row * loc.row_bytes],
            &got[..(end_row - first_row) * loc.row_bytes],
        )?;
    }
    Ok(compared)
}

fn verify(path: &Path, against: Option<&Path>, layers: &[usize]) -> Result<()> {
    ensure!(!layers.is_empty(), "--verify requires --layers");
    println!("pack sha256={}", file_hash(&mut File::open(path)?)?);
    match against {
        Some(old) => println!("against sha256={}", file_hash(&mut File::open(old)?)?),
        None => println!("against none"),
    }
    let pack = N40PackReader::from_file(File::open(path)?)?;
    let old = against
        .map(File::open)
        .transpose()?
        .map(N40PackReader::from_file)
        .transpose()?;
    let requested: BTreeSet<_> = layers.iter().copied().collect();
    let mut seen = BTreeSet::new();
    for component in components(&pack)? {
        let Some(layer) = layer(component)? else {
            continue;
        };
        if !requested.contains(&layer) {
            continue;
        }
        let entry = pack
            .manifest
            .find_entry(&component.name)
            .context("missing component entry")?;
        if entry.kind != EntryKind::N40Subgraph {
            continue;
        }
        let compare = || -> Result<Option<(usize, usize)>> {
            let n40 = N40File::parse(&pack.read_entry(&component.name)?)?;
            let Some(p) = projection(&n40, &pack, component)? else {
                return Ok(None);
            };
            validate(&n40)?;
            let loc = VerifyLocation {
                layer,
                component,
                row_bytes: p.shape.n.div_ceil(64) * p.shape.knobs.out_tile_bytes() as usize,
                wide: p.shape.knobs.out_is_16(),
            };
            let input: Vec<_> = (0..p.rows).flat_map(|r| input_row(&p.shape, r)).collect();
            let (expected, mut compared) = verify_current(&n40, &p, &loc, &input)?;
            drop(n40);
            if let Some(old) = &old {
                compared += verify_old(old, &loc, &p, &input, &expected)?;
            }
            Ok(Some((p.rows, compared)))
        };
        if let Some((rows, bytes)) =
            compare().with_context(|| format!("layer={layer} {}", component.name))?
        {
            seen.insert(layer);
            println!(
                "layer={layer} projection={} role={} rows={rows} bytes_compared={bytes}",
                component.name, component.role
            );
        }
    }
    for layer in requested {
        ensure!(
            seen.contains(&layer),
            "layer {layer} has no prompt projections"
        );
    }
    println!("VERIFY_OK");
    Ok(())
}

fn run(args: Args) -> Result<()> {
    if let Some(pack) = args.verify {
        verify(&pack, args.against.as_deref(), &args.layers)
    } else {
        rewrite(
            args.input.as_deref().context("missing IN.n40pack")?,
            args.output.as_deref().context("missing OUT.n40pack")?,
            &args.rows,
            args.check,
        )
    }
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_emit::prompt_programs::program_words;
    use n40c_ext::{ArchFamily, N40PackBuilder, XyloArch, XyloExt};
    use n40c_target::compile_npu40_gemm_variants;

    const NAME: &str = "layer_00_qkv_proj.n40";

    fn fixture() -> N40File {
        // K=192, N=512 in Global8 with W8/A16/O16 at M=32 and M=64.
        static WEIGHTS: [i8; 192 * 512] = [1; 192 * 512];
        compile_npu40_gemm_variants(
            &Npu40GemmSpec {
                name: "layer_00_qkv_proj",
                m: 1,
                k: 192,
                n: 512,
                bits: 8,
                w_q: &WEIGHTS,
                w_scales: &[0.02; 512],
                bias: None,
                in_scale: 0.01,
                out_scale: 0.05,
                out_scales: Some(&[0.05; 512]),
                n40_version: 8,
                core_mode: CoreMode::Global8,
                knobs: Npu40GemmIsaKnobs::default().with_act_bits(16, 16),
            },
            &[64],
            BatchedGemmKnobs::default(),
        )
        .unwrap()
    }

    fn pack(n40: &N40File) -> Vec<u8> {
        let mut arch = XyloArch::new(ArchFamily::Gemma4);
        arch.components.push(ArchComponentRef {
            name: NAME.into(),
            role: "qkv_proj".into(),
            input_shape: vec![1, 192],
            output_shape: vec![1, 512],
        });
        let mut builder = N40PackBuilder::new("prompt-rows-test")
            .with_chunk_bytes(8 * 1024)
            .unwrap()
            .with_compression(CompressionKind::Lz4)
            .with_xylo_ext(XyloExt {
                xylo_arch: Some(arch),
                ..XyloExt::default()
            });
        builder.require_batched_gemm().require_a16_activations();
        builder
            .add_tokenizer("tokenizer.json", br#"{"model":"test"}"#)
            .unwrap();
        builder.add_n40_subgraph(NAME, &n40.to_bytes()).unwrap();
        builder
            .add_n40_subgraph("unchosen.n40", &n40.to_bytes())
            .unwrap();
        builder
            .add_config("config.json", br#"{"test":true}"#)
            .unwrap();
        builder.build_bytes().unwrap()
    }

    #[test]
    fn same_rows_self_check_passes() {
        let bytes = pack(&fixture());
        let pack = N40PackReader::parse(&bytes).unwrap();
        let raw = pack.read_entry(NAME).unwrap();
        let component = &components(&pack).unwrap()[0];
        let (p, _) = prepare_edit(&raw, &pack, component, 64, &mut Templates::default()).unwrap();
        assert_eq!(p.rows, 64);
    }

    #[test]
    fn changed_weight_and_unchosen_entries_survive_repacking() {
        let mut n40 = fixture();
        n40.bundles[0].blobs[0].data[0] ^= 1;
        n40.recompute_checksums();
        let bytes = pack(&n40);
        let path = std::env::temp_dir().join("prompt-rows-test.n40pack");
        let (_input_temp, mut input) = TemporaryFile::beside(&path).unwrap();
        let (_output_temp, mut output) = TemporaryFile::beside(&path).unwrap();
        input.write_all(&bytes).unwrap();
        let pack = N40PackReader::from_file(input.try_clone().unwrap()).unwrap();
        let raw = pack.read_entry(NAME).unwrap();
        let component = &components(&pack).unwrap()[0];
        let mut templates = Templates::default();
        let (_, edit) = prepare_edit(&raw, &pack, component, 32, &mut templates).unwrap();
        let index = rebuild_pack(
            &mut input,
            &mut output,
            &pack,
            &BTreeMap::from([(1, edit)]),
            &templates,
        )
        .unwrap();
        verify_copy(&mut input, &mut output, &pack, &index).unwrap();
        let rewritten = N40PackReader::from_file(output).unwrap();
        let edited = N40File::parse(&rewritten.read_entry(NAME).unwrap()).unwrap();
        assert_eq!(edited.bundles[0].blobs, n40.bundles[0].blobs);
        assert_eq!(
            projection(&edited, &rewritten, component)
                .unwrap()
                .unwrap()
                .rows,
            32
        );
        let programs = |m: &N40File| match &m.bundles[0].tail {
            TailSection::V8InbIvg { inb, .. } => inb.clone(),
            _ => panic!("missing variant programs"),
        };
        let mut replaced = 0;
        for (old, new) in programs(&n40).iter().zip(&programs(&edited)) {
            assert_eq!(old.blob.locs, new.blob.locs);
            assert_eq!(old.blob.data.len(), new.blob.data.len());
            if old.variant_id == 1 && is_core_program(old) {
                assert_ne!(old.blob, new.blob);
                replaced += 1;
            } else {
                assert_eq!((&old.blob, &old.patches), (&new.blob, &new.patches));
            }
        }
        assert_eq!(replaced, 8);
        for name in ["tokenizer.json", "unchosen.n40", "config.json"] {
            assert_eq!(
                rewritten.read_entry(name).unwrap(),
                pack.read_entry(name).unwrap()
            );
        }
    }

    #[test]
    fn changed_program_fails_self_check() {
        let mut n40 = fixture();
        let TailSection::V8InbIvg { inb, .. } = &mut n40.bundles[0].tail else {
            panic!("missing variant programs");
        };
        let program = inb
            .iter_mut()
            .find(|e| e.blob.kind == BlobKind::Instructions)
            .unwrap();
        program.blob.data[0] ^= 1;
        n40.recompute_checksums();
        let bytes = pack(&n40);
        let pack = N40PackReader::parse(&bytes).unwrap();
        let raw = pack.read_entry(NAME).unwrap();
        let component = &components(&pack).unwrap()[0];
        let error = prepare_edit(&raw, &pack, component, 64, &mut Templates::default())
            .err()
            .map(|e| format!("{e:#}"))
            .expect("changed instruction should fail the self-check");
        assert!(
            error.contains("self-check differs") && error.contains("isa(0xff40)"),
            "{error}"
        );
    }

    #[test]
    fn self_check_accepts_another_order_of_register_writes_only() {
        let n40 = fixture();
        let TailSection::V8InbIvg { inb, .. } = &n40.bundles[0].tail else {
            panic!("missing variant programs");
        };
        let entry = inb.iter().rfind(|e| is_core_program(e)).unwrap();
        same_program(entry, entry).unwrap();
        let words = program_words(entry);
        let patched = |i: usize| {
            let mut sites = entry.patches.iter().flat_map(|p| &p.movi_sites);
            sites.any(|&s| s as usize == i)
        };
        let movi = |i: usize| words[i].major_opcode() == 0x20;
        let edit = |change: &mut dyn FnMut(&mut [u8])| {
            let mut entry = entry.clone();
            change(&mut entry.blob.data);
            entry
        };
        let i = (8..words.len() - 1)
            .find(|&i| {
                movi(i)
                    && movi(i + 1)
                    && !patched(i)
                    && !patched(i + 1)
                    && words[i].hi & 63 != words[i + 1].hi & 63
            })
            .unwrap();
        let swapped = edit(&mut |data| {
            let (a, b) = data[i * 8..(i + 2) * 8].split_at_mut(8);
            a.swap_with_slice(b);
        });
        assert_ne!(swapped.blob.data, entry.blob.data);
        same_program(&swapped, entry).unwrap();
        // Another value in a register that a transfer or a MAC reads.
        let changed = edit(&mut |data| data[i * 8] ^= 1);
        assert!(same_program(&changed, entry).is_err());
        // The same words with a missing address patch.
        let mut unpatched = entry.clone();
        unpatched.patches[0].movi_sites.pop();
        let error = same_program(&unpatched, entry).unwrap_err().to_string();
        assert!(error.contains("relocated"), "{error}");
    }

    #[test]
    fn more_rows_than_the_pack_has_room_for_are_refused() {
        let bytes = pack(&fixture());
        let pack = N40PackReader::parse(&bytes).unwrap();
        let raw = pack.read_entry(NAME).unwrap();
        let component = &components(&pack).unwrap()[0];
        let result = prepare_edit(&raw, &pack, component, 128, &mut Templates::default());
        let error = result.err().unwrap().to_string();
        assert!(error.contains("at most 64 rows"), "{error}");
    }
}
