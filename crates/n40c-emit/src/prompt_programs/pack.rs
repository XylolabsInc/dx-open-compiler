// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Adds prompt programs to the projections of a finished pack.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use n40c_container::{NPU40_DRAM_BASE_ADDR, BlobKind, N40File, TailSection};
use n40c_ext::{
    ArchComponentRef, ArchFamily, BundleEntryMeta, CompressionKind, EntryKind,
    FEATURE_BATCHED_GEMM_V1, FEATURE_VARIANT_IO_V1, MAX_STREAM_CHUNK_BYTES, N40PackManifest,
    N40PackReader, N40PackRewrite, N40PackValidator, is_xyloq_path, n40pack::EncodedReplacement,
    verify_xyloq_bundle,
};
use n40c_sim::validate_container;
use n40c_sim::vm::rule5::ReplayKey;
use n40c_target::NPU40_DDR_ALLOC_ALIGN;
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use serde_json::Value;

use super::{
    Edited, PromptProgramAdder, Replacement, Reproduced, Shape, about, compare_rows, ensure, err,
    metadata, one_row_shape, rows::compare_prompt_edit, unproven_replays,
};
use crate::{EmitError, Result};

/// Row counts the runtime reads for the dense and for the expert projections.
const DENSE_ROWS: &[usize] = &[64];
const EXPERT_ROWS: &[usize] = &[4, 8];

/// Row counts to add. In replacement mode an empty dense list keeps each projection's rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptRows {
    pub dense: Vec<usize>,
    pub expert: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PromptOptions {
    pub replace: bool,
    pub reuse_prompt_inputs: bool,
    pub simulate: bool,
}

impl PromptRows {
    pub fn check(&self) -> Result<()> {
        ensure!(
            !self.dense.is_empty() || !self.expert.is_empty(),
            "no row counts given"
        );
        for (what, rows, known) in [
            ("dense", &self.dense, DENSE_ROWS),
            ("expert", &self.expert, EXPERT_ROWS),
        ] {
            ensure!(
                rows.iter().all(|r| known.contains(r)),
                "the runtime reads only {known:?} rows for {what} projections, not {rows:?}"
            );
            ensure!(
                rows.is_sorted_by(|a, b| a < b),
                "the row counts for {what} projections must increase: {rows:?}"
            );
        }
        Ok(())
    }
}

/// The size of one added program set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPrograms {
    pub rows: usize,
    /// Bytes from the first to the end of the last program.
    pub program_bytes: u64,
    /// Bytes of the input and output of this many rows.
    pub input_bytes: u64,
    pub output_bytes: u64,
}

/// What was added to the projections of one role and shape.
#[derive(Clone, Debug)]
pub struct Added {
    pub role: String,
    pub shape: Shape,
    pub entries: Vec<String>,
    /// The loosest match among the entries.
    pub reproduced: Reproduced,
    pub programs: Vec<RowPrograms>,
    pub unproven: Vec<ReplayKey>,
    /// Output bytes compared in the simulator.
    pub compared: usize,
    /// For replacements, the original prompts that needed a simulator comparison.
    pub prompt_differences: Option<Vec<String>>,
    pub changed: usize,
}

/// The dense projections that read prompts in blocks, for each family with an expert bank. A pack
/// has either the fused or the separate ones.
pub fn dense_prompt_roles(family: ArchFamily) -> Option<&'static [&'static str]> {
    Some(match family {
        ArchFamily::GptOss | ArchFamily::Qwen3MoE => &["qkv_proj", "o_proj"],
        ArchFamily::Gemma4MoE => &["qkv_proj", "qk_proj", "o_proj", "gate_up_proj", "down_proj"],
        ArchFamily::Glm4MoELite => &[
            "qkv_a_proj",
            "q_b_proj",
            "kv_b_proj",
            "o_proj",
            "gate_up_proj",
            "down_proj",
            "shared_gate_up_proj",
            "shared_down_proj",
        ],
        ArchFamily::Qwen35MoE | ArchFamily::Qwen4MoE => &[
            "gdn_in_proj",
            "gdn_qkv_proj",
            "gdn_z_proj",
            "gdn_out_proj",
            "qkv_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "shared_gate_up_proj",
            "shared_gate_proj",
            "shared_up_proj",
            "shared_down_proj",
        ],
        ArchFamily::MiniCpm5MoE => &[
            "qkv_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "attn_gate_proj",
            "o_proj",
            "gate_up_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "shared_gate_up_proj",
            "shared_down_proj",
        ],
        _ => return None,
    })
}

/// Projections that run for the last row of a prompt only.
fn is_one_row_role(role: &str) -> bool {
    role == "lm_head"
}

fn message(error: impl Display) -> EmitError {
    err(error.to_string())
}

enum Target<'a> {
    Add { role: String, expert: bool },
    Replace(&'a ArchComponentRef),
    Skip(String),
}

/// Select the text projections the runtime can call for a prompt.
fn replacements<'a>(
    pack: &'a N40PackReader<'_>,
    rows: &PromptRows,
    reuse_inputs: bool,
) -> Result<(BTreeMap<String, Target<'a>>, bool)> {
    ensure!(
        rows.expert.is_empty(),
        "--replace does not change expert programs"
    );
    ensure!(
        rows.dense.is_sorted_by(|a, b| a < b) && rows.dense.iter().all(|r| (2..=1024).contains(r)),
        "--rows must increase and be in 2..=1024"
    );
    let arch = pack
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| err("the pack does not name its architecture"))?;
    if let Some(chunk) = arch.prefill_chunk_size.filter(|_| !rows.dense.is_empty()) {
        ensure!(
            rows.dense.contains(&(chunk as usize)),
            "--rows must include the manifest's prefill_chunk_size ({chunk})"
        );
    }
    let mut roles = match arch.family {
        ArchFamily::Qwen2_5
        | ArchFamily::Qwen3
        | ArchFamily::Qwen3_5
        | ArchFamily::Llama3
        | ArchFamily::Mistral
        | ArchFamily::Gemma4
        | ArchFamily::Raon1Nano => vec![
            "qkv_proj",
            "qk_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_up_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "gdn_in_proj",
            "gdn_qkv_proj",
            "gdn_z_proj",
            "gdn_out_proj",
            "conv_in_proj",
            "conv_out_proj",
        ],
        ArchFamily::NemotronH | ArchFamily::Inkling2Loop => {
            return Err(err(format!(
                "{:?} currently emits single-row programs and needs runtime prompt support",
                arch.family
            )));
        }
        family => dense_prompt_roles(family)
            .ok_or_else(|| err(format!("{family:?} packs are not supported")))?
            .to_vec(),
    };
    if reuse_inputs && matches!(arch.family, ArchFamily::Gemma4 | ArchFamily::Raon1Nano) {
        roles.extend(["ple_model_proj", "ple_gate", "ple_proj"]);
    }
    if reuse_inputs
        && matches!(
            arch.family,
            ArchFamily::GptOss | ArchFamily::Qwen3MoE | ArchFamily::Gemma4MoE
        )
    {
        roles.extend(["q_proj", "k_proj", "v_proj"]);
    }
    let mut targets = BTreeMap::new();
    let mut unknown_roles = false;
    for component in &arch.components {
        let name = &component.name;
        let role = component.role.as_str();
        if !roles.contains(&role) {
            let known = is_one_row_role(role)
                || matches!(
                    (arch.family, role),
                    (
                        ArchFamily::Gemma4 | ArchFamily::Raon1Nano,
                        "ple_model_proj" | "ple_gate" | "ple_proj"
                    ) | (
                        ArchFamily::Raon1Nano,
                        "rda_in_proj" | "mla_in_proj" | "q_b_proj" | "kv_b_proj"
                    )
                )
                || (dense_prompt_roles(arch.family).is_some()
                    && matches!(role, "moe_gate_up_proj" | "moe_down_proj"));
            let notice = if known {
                format!("{name}: leaving {role} unchanged (outside prompt replacement)")
            } else {
                unknown_roles = true;
                format!("{name}: leaving unchanged (unknown component role {role:?})")
            };
            targets.insert(name.clone(), Target::Skip(notice));
            continue;
        }
        ensure!(
            pack.manifest
                .find_entry(name)
                .is_some_and(|e| e.kind == EntryKind::N40Subgraph),
            "{name}: missing projection"
        );
        targets.insert(name.clone(), Target::Replace(component));
    }
    Ok((targets, unknown_roles))
}

/// The projections to change by entry name. Every program in the pack must be known, so that no
/// projection is left out unnoticed.
fn targets(
    pack: &N40PackReader<'_>,
    rows: &PromptRows,
) -> Result<BTreeMap<String, Target<'static>>> {
    let arch = pack
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| err("the pack does not name its architecture"))?;
    let roles = dense_prompt_roles(arch.family)
        .ok_or_else(|| err(format!("{:?} packs are not supported", arch.family)))?;
    let mut targets = BTreeMap::new();
    let mut known = BTreeSet::new();
    for component in &arch.components {
        known.insert(component.name.clone());
        if is_one_row_role(&component.role) {
            continue;
        }
        ensure!(
            roles.contains(&component.role.as_str()),
            "{}: unknown projection {} of {:?}",
            component.name,
            component.role,
            arch.family
        );
        targets.insert(
            component.name.clone(),
            Target::Add {
                role: component.role.clone(),
                expert: false,
            },
        );
    }
    ensure!(!targets.is_empty(), "the pack has no dense projections");
    let mut banks = 0;
    for entry in &pack.manifest.entries {
        if entry.kind != EntryKind::Config || !entry.name.ends_with("_moe_meta.json") {
            continue;
        }
        let raw = pack.read_entry(&entry.name).map_err(message)?;
        let meta: Value = serde_json::from_slice(&raw).map_err(message)?;
        for (bank, role) in [
            ("up_bank", "moe_gate_up_proj"),
            ("down_bank", "moe_down_proj"),
        ] {
            let groups = meta[bank]["groups"]
                .as_array()
                .filter(|groups| !groups.is_empty())
                .ok_or_else(|| err(format!("{}: {bank} has no groups", entry.name)))?;
            for group in groups {
                let name = group["template_n40"]
                    .as_str()
                    .ok_or_else(|| err(format!("{}: a group has no template", entry.name)))?;
                known.insert(name.to_owned());
                targets.insert(
                    name.to_owned(),
                    Target::Add {
                        role: role.to_owned(),
                        expert: true,
                    },
                );
                banks += 1;
            }
        }
    }
    ensure!(banks > 0, "the pack has no expert banks");
    for entry in &pack.manifest.entries {
        ensure!(
            entry.kind != EntryKind::N40Subgraph || known.contains(&entry.name),
            "{}: a program that neither the architecture nor an expert bank names",
            entry.name
        );
    }
    for name in targets.keys() {
        ensure!(
            pack.manifest
                .find_entry(name)
                .is_some_and(|entry| entry.kind == EntryKind::N40Subgraph),
            "{name}: missing from the pack"
        );
    }
    targets.retain(|_, target| match target {
        Target::Add { expert: true, .. } => !rows.expert.is_empty(),
        _ => !rows.dense.is_empty(),
    });
    Ok(targets)
}

/// Add prompt programs to every projection of the pack `input` that reads prompts and write the
/// result to `output`, or only check that this works if there is no output. With `simulate`, the
/// new programs of the first projection of each shape run in the simulator against its one-row
/// program.
///
/// The edit preserves the resident data and one-row programs. The finished file is checked
/// against the copied entries' and rebuilt entries' integrity records before publication.
pub fn add_prompt_programs(
    input: &Path,
    output: Option<&Path>,
    rows: &PromptRows,
    simulate: bool,
) -> Result<Vec<Added>> {
    PromptOptions {
        simulate,
        ..Default::default()
    }
    .run(input, output, rows)
}

impl PromptOptions {
    /// Add or replace prompt programs without ever overwriting an existing file.
    pub fn run(self, input: &Path, output: Option<&Path>, rows: &PromptRows) -> Result<Vec<Added>> {
        self.run_with_jobs(input, output, rows, None)
    }

    /// Set the projection and compression concurrency limit for this conversion.
    pub fn run_with_jobs(
        self,
        input: &Path,
        output: Option<&Path>,
        rows: &PromptRows,
        jobs: Option<NonZeroUsize>,
    ) -> Result<Vec<Added>> {
        add_programs(input, output, rows, self, false, jobs)
    }
}

/// Write the finished pack `pack` to `output` with prompt programs, replacing an older file. If
/// that fails, the pack itself is kept next to `output`, and the error names it.
pub fn write_with_prompt_programs(
    pack: &[u8],
    output: &Path,
    rows: &PromptRows,
) -> Result<Vec<Added>> {
    write_with_prompt_reuse(pack, output, rows, false)
}

/// The compile-llm path for a new MoE pack, including optional dense input reuse.
pub fn write_with_prompt_reuse(
    pack: &[u8],
    output: &Path,
    rows: &PromptRows,
    reuse_prompt_inputs: bool,
) -> Result<Vec<Added>> {
    let (one_row, mut file) = TemporaryFile::beside(output)?;
    file.write_all(pack)
        .and_then(|()| file.sync_all())
        .map_err(message)?;
    drop(file);
    let options = PromptOptions {
        reuse_prompt_inputs,
        ..Default::default()
    };
    add_programs(&one_row.0, Some(output), rows, options, true, None).map_err(|e| {
        let mut kept = output.as_os_str().to_owned();
        kept.push(".one-row");
        match one_row.replace(Path::new(&kept)) {
            Ok(()) => about(
                format!(
                    "no prompt programs, the pack without them is {}",
                    Path::new(&kept).display()
                ),
                e,
            ),
            Err(_) => e,
        }
    })
}

enum Prepared {
    Copy(Option<String>),
    Projection(Box<Projection>),
}

struct Projection {
    n40: N40File,
    edited: Edited,
    role: String,
    programs: Vec<RowPrograms>,
    difference: Option<String>,
    old_rows: Vec<usize>,
    separate_io: bool,
}

impl Projection {
    fn prepare(
        pack: &N40PackReader<'_>,
        entry: &BundleEntryMeta,
        target: Option<&Target<'_>>,
        rows: &PromptRows,
        options: PromptOptions,
        adder: &PromptProgramAdder,
    ) -> Result<Prepared> {
        let name = &entry.name;
        let (role, expert, replacement, decoded) = match target {
            Some(Target::Add { role, expert }) => (role, *expert, None, None),
            Some(Target::Replace(component)) => {
                let (n40, raw) = pack.read_programs_with_entry(name).map_err(message)?;
                pack.check_program_features(name, &n40).map_err(message)?;
                let replacement =
                    Replacement::read(&n40, &rows.dense, options.reuse_prompt_inputs)?;
                let add_missing = options.reuse_prompt_inputs
                    && !rows.dense.is_empty()
                    && matches!(n40.bundles.as_slice(), [bundle]
                        if matches!(&bundle.tail, TailSection::V8InbIvg { ivg, .. }
                            if matches!(ivg.as_slice(), [mode]
                                if matches!(mode.mode_id, 0x83 | 0x84) && mode.variants.len() == 1)));
                if replacement.is_none() && !add_missing {
                    return Ok(Prepared::Copy(Some(format!(
                        "{name}: leaving {} unchanged (no eligible prompt variants)",
                        component.role
                    ))));
                }
                let shape = if let Some(replacement) = &replacement {
                    replacement.shape.clone()
                } else {
                    one_row_shape(&n40)?
                };
                for (manifest, width) in [
                    (&component.input_shape, shape.k),
                    (&component.output_shape, shape.n),
                ] {
                    ensure!(
                        manifest.is_empty() || manifest.as_slice() == [1, width as i64],
                        "manifest and GEMM dimensions disagree"
                    );
                }
                (
                    &component.role,
                    false,
                    replacement,
                    raw.map(|raw| (n40, raw)),
                )
            }
            Some(Target::Skip(notice)) => return Ok(Prepared::Copy(Some(notice.clone()))),
            None => {
                let notice = (options.replace && entry.kind == EntryKind::N40Subgraph)
                    .then(|| format!("{name}: leaving unchanged (unlisted subgraph)"));
                return Ok(Prepared::Copy(notice));
            }
        };
        let (mut n40, raw) = if let Some(decoded) = decoded {
            decoded
        } else {
            let raw = pack.read_entry(name).map_err(message)?;
            (N40File::parse(&raw).map_err(message)?, raw)
        };
        ensure!(
            n40.matches_wire_layout(&raw),
            "the container has a layout that the writer does not reproduce"
        );
        drop(raw);
        let (edited, difference) = if let Some(r) = &replacement {
            r.apply_in_place(&mut n40, adder, options.reuse_prompt_inputs)?
        } else {
            let counts = if expert { &rows.expert } else { &rows.dense };
            let reuse = !expert && options.reuse_prompt_inputs;
            let edited = adder.add_in_place(&mut n40, counts, reuse)?;
            if options.replace {
                let validation = validate_container(&n40);
                ensure!(
                    validation.is_ok(),
                    "invalid new prompt variants: {:?}",
                    validation.errors().collect::<Vec<_>>()
                );
            }
            (edited, None)
        };
        let programs = row_programs(&n40)?;
        Ok(Prepared::Projection(Box::new(Self {
            n40,
            edited,
            role: role.clone(),
            programs,
            difference: difference.map(|why| format!("{name}: {why}")),
            old_rows: replacement
                .as_ref()
                .into_iter()
                .flat_map(|r| r.old_rows().iter().copied())
                .filter(|&rows| options.reuse_prompt_inputs || rows == 128)
                .collect(),
            separate_io: replacement.as_ref().is_none_or(|r| r.separate_io),
        })))
    }

    fn report(&mut self, name: &str, first: bool, options: PromptOptions) -> Result<Added> {
        let mut compared = 0;
        if first && options.simulate {
            for program in &self.programs {
                let rows = program.rows;
                let shape = &self.edited.shape;
                compared += if self.old_rows.contains(&rows) {
                    compare_prompt_edit(
                        &mut self.n40,
                        &mut self.edited.previous,
                        shape,
                        rows,
                        true,
                    )?
                } else {
                    compare_rows(&self.n40, shape, rows)?
                };
            }
        }
        Ok(Added {
            role: self.role.clone(),
            unproven: if first {
                unproven_replays(&self.n40)?
            } else {
                Vec::new()
            },
            shape: self.edited.shape.clone(),
            entries: vec![name.to_owned()],
            reproduced: self.edited.reproduced,
            programs: self.programs.clone(),
            compared,
            prompt_differences: options
                .replace
                .then(|| self.difference.take().into_iter().collect()),
            changed: usize::from(self.edited.changed),
        })
    }
}

struct Finished {
    notice: Option<String>,
    report: Option<Added>,
    encoded: Option<EncodedReplacement>,
    separate_io: bool,
    growth: [i64; 4],
}

impl Finished {
    fn new(
        prepared: Prepared,
        first: bool,
        entry: &BundleEntryMeta,
        options: PromptOptions,
        chunk_bytes: Option<u64>,
    ) -> Result<Self> {
        let mut projection = match prepared {
            Prepared::Projection(projection) => projection,
            Prepared::Copy(notice) => {
                return Ok(Self {
                    notice,
                    report: None,
                    encoded: None,
                    separate_io: false,
                    growth: [0; 4],
                });
            }
        };
        let notice = (options.replace && !projection.edited.changed).then(|| {
            format!(
                "{}: leaving {} unchanged (identical programs)",
                entry.name, projection.role
            )
        });
        let report = projection
            .report(&entry.name, first, options)
            .map_err(|e| about(&entry.name, e))?;
        let separate_io = projection.separate_io;
        let growth = if options.replace && options.reuse_prompt_inputs && projection.edited.changed
        {
            let old = bank_allocation(&projection.edited.previous.tail)?;
            let new = bank_allocation(&projection.n40.bundles[0].tail)?;
            std::array::from_fn(|bank| new[bank] as i64 - old[bank] as i64)
        } else {
            [0; 4]
        };
        let raw = if let Some(chunk_bytes) = chunk_bytes.filter(|_| projection.edited.changed) {
            // Replacement preserves the decode entries in place at the start of @INB.
            // Refuse an old layout whose decode entries would move during the edit.
            if options.replace
                && let TailSection::V8InbIvg { inb, .. } = &projection.edited.previous.tail
            {
                ensure!(
                    !inb.windows(2)
                        .any(|pair| pair[0].variant_id != 0 && pair[1].variant_id == 0),
                    "{}: changed while the pack was written",
                    entry.name
                );
            }
            Some((chunk_bytes, projection.n40.to_bytes_with_checksums()))
        } else {
            None
        };
        drop(projection);
        let encoded = raw
            .map(|(chunk_bytes, raw)| EncodedReplacement::encode(entry, chunk_bytes, raw))
            .transpose()
            .map_err(message)?;
        Ok(Self {
            notice,
            report: Some(report),
            encoded,
            separate_io,
            growth,
        })
    }
}

fn add_programs(
    input: &Path,
    output: Option<&Path>,
    rows: &PromptRows,
    options: PromptOptions,
    overwrite_output: bool,
    jobs: Option<NonZeroUsize>,
) -> Result<Vec<Added>> {
    if !options.replace {
        rows.check()?;
    }
    if let Some(output) = output.filter(|_| !overwrite_output) {
        match fs::symlink_metadata(output) {
            Ok(_) => return Err(err(format!("{} already exists", output.display()))),
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(message(e)),
        }
    }
    let mut file = File::open(input).map_err(message)?;
    let pack = N40PackReader::from_file(file.try_clone().map_err(message)?).map_err(message)?;
    check_manifest(&mut file, &pack)?;
    let (targets, unknown_roles) = if options.replace {
        replacements(&pack, rows, options.reuse_prompt_inputs)?
    } else {
        (targets(&pack, rows)?, false)
    };
    let jobs = jobs.map_or_else(
        || {
            std::thread::available_parallelism()
                .map_or(1, NonZeroUsize::get)
                .min(8)
        },
        NonZeroUsize::get,
    );
    let mut names = std::collections::BTreeSet::new();
    if let Some(entry) = (pack.manifest.entries.iter()).find(|entry| !names.insert(&entry.name)) {
        return Err(about(
            &entry.name,
            message("the pack has two entries with this name"),
        ));
    }
    let jobs = jobs.min(pack.manifest.entries.len().max(1));
    let pool = ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .map_err(message)?;
    let jobs = pool.current_num_threads();
    let adder = PromptProgramAdder::default();
    let mut summary: Vec<Added> = Vec::new();
    let mut sampled = Vec::<(String, Shape, Vec<RowPrograms>, Vec<usize>)>::new();
    let mut changed = BTreeMap::new();
    let mut growth = [0i64; 4];

    let staged = output.map(TemporaryFile::beside).transpose()?;
    let (_staged_name, mut staging) = staged.unzip();
    let chunk_bytes = output.map(|_| pack.manifest.default_chunk_bytes);
    let mut rewrite = N40PackRewrite::new(&pack, &[FEATURE_BATCHED_GEMM_V1]);

    // Use indexed batches to bound the number of live projections, including results
    // waiting for earlier entries. Consume errors, diagnostics and staged bytes in order.
    for batch in pack.manifest.entries.chunks(jobs) {
        let prepared: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|entry| {
                    Projection::prepare(
                        &pack,
                        entry,
                        targets.get(&entry.name),
                        rows,
                        options,
                        &adder,
                    )
                    .map_err(|e| about(&entry.name, e))
                })
                .collect()
        });
        let firsts: Vec<_> = prepared
            .iter()
            .map(|result| {
                let Ok(Prepared::Projection(projection)) = result else {
                    return false;
                };
                let first = !sampled.iter().any(|(role, shape, programs, old_rows)| {
                    projection.role == *role
                        && projection.edited.shape == *shape
                        && projection.programs == *programs
                        && projection.old_rows == *old_rows
                });
                if first {
                    sampled.push((
                        projection.role.clone(),
                        projection.edited.shape.clone(),
                        projection.programs.clone(),
                        projection.old_rows.clone(),
                    ));
                }
                first
            })
            .collect();
        let finished: Vec<_> = pool.install(|| {
            prepared
                .into_par_iter()
                .zip(firsts)
                .zip(batch.par_iter())
                .map(|((result, first), entry)| {
                    result.and_then(|prepared| {
                        Finished::new(prepared, first, entry, options, chunk_bytes)
                    })
                })
                .collect()
        });
        for (entry, result) in batch.iter().zip(finished) {
            let Finished {
                notice,
                report,
                encoded,
                separate_io,
                growth: entry_growth,
            } = result?;
            for (bank, bytes) in growth.iter_mut().zip(entry_growth) {
                *bank += bytes;
            }
            if let Some(notice) = notice {
                eprintln!("{notice}");
            }
            if separate_io {
                rewrite.require_feature(FEATURE_VARIANT_IO_V1);
            }
            let is_changed = report.as_ref().is_some_and(|r| r.changed != 0);
            if let Some(mut report) = report {
                let group = summary.iter_mut().find(|a| {
                    a.role == report.role
                        && a.shape == report.shape
                        && a.programs == report.programs
                });
                if let Some(group) = group {
                    group.entries.append(&mut report.entries);
                    group.reproduced = group.reproduced.max(report.reproduced);
                    group.changed += report.changed;
                    group.compared += report.compared;
                    if let Some(differences) = &mut group.prompt_differences {
                        differences.extend(report.prompt_differences.into_iter().flatten());
                    }
                } else {
                    summary.push(report);
                }
            }
            if let Some(encoded) = encoded {
                changed.insert(entry.name.as_str(), encoded.sha256());
                rewrite
                    .stage_entry(
                        entry,
                        encoded,
                        staging.as_mut().expect("replacement staging"),
                    )
                    .map_err(message)?;
            } else if !is_changed {
                rewrite.copy_entry(entry, &pack).map_err(message)?;
            }
        }
    }
    ensure!(!unknown_roles, "the pack has unknown component roles");
    ensure!(
        !options.replace || !summary.is_empty(),
        "the pack has no eligible prompt programs; for a one-row N40v8 pack, specify --rows with --reuse-prompt-inputs"
    );
    if growth.iter().any(|&bytes| bytes > 0) {
        check_card_growth(&pack, growth)?;
    }

    if let Some(output) = output {
        let (temporary, mut file) = TemporaryFile::beside(output)?;
        if is_xyloq_path(output) {
            drop(file);
            rewrite
                .write_xyloq(temporary.path(), staging.as_mut())
                .map_err(message)?;
            check_xyloq_result(&pack, temporary.path(), &changed)?;
        } else {
            rewrite
                .write(&mut file, staging.as_mut())
                .map_err(message)?;
            file.sync_all().map_err(message)?;
            check_result(&pack, file, &changed, &pool)?;
        }
        if overwrite_output {
            temporary.replace(output)?;
        } else {
            temporary.persist(output)?;
        }
    }
    Ok(summary)
}

const BANK_BYTES: u64 = 1 << 32;

/// Span of the relocated regions in each bank. Regions repeated in multiple
/// entries or variants refer to the same allocation.
fn bank_allocation(tail: &TailSection) -> Result<[u64; 4]> {
    let mut spans = [(BANK_BYTES, 0); 4];
    let mut add = |region: &n40c_container::RlcRegion| -> Result<()> {
        if region.size == 0 {
            return Ok(());
        }
        let Some(offset) = region.npu_addr.checked_sub(NPU40_DRAM_BASE_ADDR) else {
            return Ok(());
        };
        let start = offset % BANK_BYTES;
        let end = start
            .checked_add(region.size)
            .filter(|&end| end <= BANK_BYTES);
        let Some((span, end)) = spans.get_mut((offset / BANK_BYTES) as usize).zip(end) else {
            return Err(err(format!(
                "DDR region at {:#x} leaves its bank",
                region.npu_addr
            )));
        };
        span.0 = span.0.min(start);
        span.1 = span.1.max(end);
        Ok(())
    };
    match tail {
        TailSection::V8InbIvg { inb, .. } => {
            for region in inb.iter().flat_map(|entry| &entry.regions) {
                add(region)?;
            }
        }
        TailSection::V7Rlc(groups) => {
            for region in groups.iter().flat_map(|group| &group.regions) {
                add(region)?;
            }
        }
    }
    Ok(spans.map(|(start, end)| {
        let page = NPU40_DDR_ALLOC_ALIGN;
        end.next_multiple_of(page)
            .saturating_sub(start / page * page)
    }))
}

fn check_card_growth(pack: &N40PackReader<'_>, growth: [i64; 4]) -> Result<()> {
    let mut banks = [0u64; 4];
    for entry in &pack.manifest.entries {
        if entry.kind == EntryKind::N40Subgraph {
            let n40 = pack.read_programs(&entry.name).map_err(message)?;
            for bundle in &n40.bundles {
                let spans = bank_allocation(&bundle.tail).map_err(|e| about(&entry.name, e))?;
                for (bank, bytes) in banks.iter_mut().zip(spans) {
                    *bank = bank.saturating_add(bytes);
                }
            }
        } else if entry.kind == EntryKind::HostTensor {
            // Packed expert slabs use these suffixes. Other host tensors are
            // read by the CPU and do not take up space on the card.
            let bank = if entry.name.ends_with("_prm") {
                Some(0)
            } else {
                entry
                    .name
                    .rsplit_once("_weg_b")
                    .and_then(|(_, bank)| bank.parse::<usize>().ok())
            };
            if let Some(total) = bank.and_then(|bank| banks.get_mut(bank)) {
                *total = total.saturating_add(
                    entry.raw_len.saturating_add(NPU40_DDR_ALLOC_ALIGN - 1) / NPU40_DDR_ALLOC_ALIGN
                        * NPU40_DDR_ALLOC_ALIGN,
                );
            }
        }
    }
    let expert_cache = pack.manifest.expert_table.as_ref().map_or(0, |table| {
        table
            .slot_stride_bytes
            .saturating_mul(table.experts.len() as u64)
            .min(table.hot_ddr_budget_bytes)
    });
    let runtime = pack.manifest.xylo_ext.xylo_mesh.as_ref().map_or(0, |mesh| {
        mesh.per_card_budgets
            .iter()
            .map(|budget| budget.kv_cache_bytes.saturating_add(budget.scratch_bytes))
            .max()
            .unwrap_or(0)
    });
    check_ddr_limit(banks, growth, expert_cache.saturating_add(runtime))
}

fn check_ddr_limit(banks: [u64; 4], growth: [i64; 4], reserve: u64) -> Result<()> {
    for (bank, (&old, &extra)) in banks.iter().zip(&growth).enumerate() {
        let new = old.saturating_add_signed(extra);
        ensure!(
            extra <= 0 || new <= BANK_BYTES,
            "prompt programs grow DDR bank {bank} to {new} bytes (limit {BANK_BYTES})"
        );
    }
    let extra: i64 = growth.iter().sum();
    let total = banks
        .into_iter()
        .fold(reserve, u64::saturating_add)
        .saturating_add_signed(extra);
    let limit = 4 * BANK_BYTES;
    ensure!(
        extra <= 0 || total <= limit,
        "prompt programs grow card DDR to {total} bytes (limit {limit})"
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn prompt_growth_cannot_overfill_a_bank_or_the_card() {
    let page = NPU40_DDR_ALLOC_ALIGN;
    assert!(check_ddr_limit([BANK_BYTES - page, 0, 0, 0], [page as i64, 0, 0, 0], 0).is_ok());
    assert!(check_ddr_limit([BANK_BYTES, 0, 0, 0], [1, 0, 0, 0], 0).is_err());
    assert!(check_ddr_limit([BANK_BYTES - page; 4], [1, 0, 0, 0], 4 * page).is_err());
    assert!(check_ddr_limit([BANK_BYTES - page; 4], [1, -1, 0, 0], 4 * page).is_ok());
}

#[cfg(test)]
#[test]
fn repeated_ddr_regions_share_an_allocation_rounded_to_pages() {
    let page = NPU40_DDR_ALLOC_ALIGN;
    let regions = vec![n40c_container::RlcRegion {
        npu_addr: NPU40_DRAM_BASE_ADDR + page - 1,
        size: 2,
        kind: 6,
    }];
    let group = n40c_container::RlcGroup {
        regions,
        patches: Vec::new(),
        target_blobs: Vec::new(),
    };
    let tail = TailSection::V7Rlc(vec![group.clone(), group]);
    assert_eq!(bank_allocation(&tail).unwrap(), [2 * page, 0, 0, 0]);
}

/// A projection shape of a pack that reads prompts in blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptShape {
    pub role: String,
    pub shape: Shape,
    pub rows: Vec<usize>,
    /// Projections of this role and shape.
    pub projections: usize,
}

/// The shapes that [`add_prompt_programs`] would add programs to, without the check of the
/// one-row programs. This reads no weights and also works for a pack from another version.
pub fn prompt_shapes(input: &Path, rows: &PromptRows) -> Result<Vec<PromptShape>> {
    rows.check()?;
    let pack = N40PackReader::from_file(File::open(input).map_err(message)?).map_err(message)?;
    let mut shapes: Vec<PromptShape> = Vec::new();
    let targets = targets(&pack, rows)?;
    for entry in &pack.manifest.entries {
        let Some(Target::Add { role, expert }) = targets.get(&entry.name) else {
            continue;
        };
        let n40 = pack.read_programs(&entry.name).map_err(message)?;
        let shape = one_row_shape(&n40).map_err(|e| about(&entry.name, e))?;
        if let Some(known) = shapes
            .iter_mut()
            .find(|s| s.role == *role && s.shape == shape)
        {
            known.projections += 1;
            continue;
        }
        let rows = if *expert { &rows.expert } else { &rows.dense };
        shapes.push(PromptShape {
            role: role.clone(),
            shape,
            rows: rows.clone(),
            projections: 1,
        });
    }
    Ok(shapes)
}

/// The manifest is written anew, so everything in it must be known.
fn check_manifest(file: &mut File, pack: &N40PackReader<'_>) -> Result<()> {
    let mut raw = vec![0; usize::try_from(pack.header.manifest_size).map_err(message)?];
    file.seek(SeekFrom::Start(pack.header.manifest_offset))
        .and_then(|_| file.read_exact(&mut raw))
        .map_err(message)?;
    let old: Value = serde_json::from_slice(&raw).map_err(message)?;
    ensure!(
        old == manifest_json(&pack.manifest)?,
        "the manifest has fields that this version does not know"
    );
    Ok(())
}

fn manifest_json(manifest: &N40PackManifest) -> Result<Value> {
    serde_json::to_vec(manifest)
        .and_then(|raw| serde_json::from_slice(&raw))
        .map_err(message)
}

/// Verify the new manifest and read back each payload against its expected integrity records.
fn check_result(
    old: &N40PackReader<'_>,
    file: File,
    changed: &BTreeMap<&str, String>,
    pool: &ThreadPool,
) -> Result<()> {
    let new = N40PackReader::from_file(file).map_err(message)?;
    let rest = |pack: &N40PackReader<'_>| {
        let mut manifest = pack.manifest.clone();
        manifest.format_version = 0;
        manifest.entries.clear();
        manifest.stream_chunks.chunks.clear();
        manifest.stream_chunks.max_chunk_bytes = 0;
        let features = &mut manifest.required_features;
        features.retain(|f| f != FEATURE_BATCHED_GEMM_V1 && f != FEATURE_VARIANT_IO_V1);
        features.sort_unstable();
        features.dedup();
        if let Some(table) = &mut manifest.expert_table {
            for expert in &mut table.experts {
                expert.toc_index = 0;
                expert.file_offset = 0;
            }
        }
        manifest_json(&manifest)
    };
    ensure!(rest(old)? == rest(&new)?, "the manifest changed");
    let table = &new.manifest.stream_chunks;
    ensure!(
        (1..=MAX_STREAM_CHUNK_BYTES).contains(&table.max_chunk_bytes)
            && table.chunks.iter().map(|chunk| chunk.raw_len).max() == Some(table.max_chunk_bytes),
        "the largest chunk is recorded as {} bytes",
        table.max_chunk_bytes
    );
    // Without what describes the place in the file and, for a changed projection, the content.
    let entries = |pack: &N40PackReader<'_>| -> Vec<_> {
        let entries = pack.manifest.entries.iter().cloned();
        entries
            .map(|mut entry| {
                entry.toc_index = 0;
                entry.chunk_range = None;
                if changed.contains_key(entry.name.as_str()) {
                    (entry.raw_len, entry.stored_len, entry.crc32) = (0, 0, 0);
                    entry.sha256.clear();
                }
                entry
            })
            .collect()
    };
    ensure!(entries(old) == entries(&new), "the list of entries changed");
    let jobs = pool.current_num_threads();
    for batch in new.manifest.entries.chunks(jobs) {
        let checked: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|entry| {
                    let expected = changed.get(entry.name.as_str());
                    if let Some(expected) = expected {
                        ensure!(
                            entry.sha256 == *expected,
                            "{}: changed while the pack was written",
                            entry.name
                        );
                    }
                    N40PackValidator::verify_rewritten_entry(&new, entry, expected.is_none())
                        .map_err(message)
                })
                .collect()
        });
        for result in checked {
            result?;
        }
    }
    if let Some(table) = &new.manifest.expert_table {
        for batch in table.experts.chunks(jobs) {
            let checked: Vec<_> = pool.install(|| {
                batch
                    .par_iter()
                    .map(|expert| {
                        N40PackValidator::verify_rewritten_expert(&new, expert).map_err(message)
                    })
                    .collect()
            });
            for result in checked {
                result?;
            }
        }
    }
    Ok(())
}

/// Verify a rewritten XyloQ bundle against the source pack's manifest and expected SHA-256s.
fn check_xyloq_result(
    old: &N40PackReader<'_>,
    path: &Path,
    changed: &BTreeMap<&str, String>,
) -> Result<()> {
    let new_manifest = verify_xyloq_bundle(path).map_err(message)?;
    let rest = |manifest: &N40PackManifest| {
        let mut manifest = manifest.clone();
        manifest.format_version = 0;
        manifest.entries.clear();
        manifest.stream_chunks.chunks.clear();
        manifest.stream_chunks.max_chunk_bytes = 0;
        let features = &mut manifest.required_features;
        features.retain(|f| f != FEATURE_BATCHED_GEMM_V1 && f != FEATURE_VARIANT_IO_V1);
        features.sort_unstable();
        features.dedup();
        if let Some(table) = &mut manifest.expert_table {
            for expert in &mut table.experts {
                expert.toc_index = 0;
                expert.file_offset = 0;
                expert.compression = CompressionKind::None;
                expert.comp_len = expert.raw_len;
            }
        }
        manifest_json(&manifest)
    };
    ensure!(
        rest(&old.manifest)? == rest(&new_manifest)?,
        "the manifest changed"
    );
    let table = &new_manifest.stream_chunks;
    ensure!(
        (1..=MAX_STREAM_CHUNK_BYTES).contains(&table.max_chunk_bytes)
            && table.chunks.iter().map(|chunk| chunk.raw_len).max() == Some(table.max_chunk_bytes),
        "the largest chunk is recorded as {} bytes",
        table.max_chunk_bytes
    );
    let entries = |manifest: &N40PackManifest| -> Vec<_> {
        manifest
            .entries
            .iter()
            .cloned()
            .map(|mut entry| {
                entry.toc_index = 0;
                entry.chunk_range = None;
                entry.compression = CompressionKind::None;
                entry.stored_len = entry.raw_len;
                if changed.contains_key(entry.name.as_str()) {
                    (entry.raw_len, entry.stored_len, entry.crc32) = (0, 0, 0);
                    entry.sha256.clear();
                }
                entry
            })
            .collect()
    };
    ensure!(
        entries(&old.manifest) == entries(&new_manifest),
        "the list of entries changed"
    );
    for entry in &new_manifest.entries {
        if let Some(expected) = changed.get(entry.name.as_str()) {
            ensure!(
                entry.sha256 == *expected,
                "{}: changed while the pack was written",
                entry.name
            );
        }
    }
    Ok(())
}

/// Sizes of the prompt programs in a container.
pub fn row_programs(n40: &N40File) -> Result<Vec<RowPrograms>> {
    let TailSection::V8InbIvg { inb, .. } = &n40.bundles[0].tail else {
        return Err(err("missing @INB/@IVG"));
    };
    let bundle = &n40.bundles[0];
    let row_bytes = [&bundle.inputs[0], &bundle.outputs[0]].map(|t| u64::from(t.padded_shape[2]));
    let meta = metadata(n40)?;
    let variants = meta["n40c_sim"]["gemm_variants_v1"]["variants"]
        .as_array()
        .ok_or_else(|| err("missing variant metadata"))?;
    variants[1..]
        .iter()
        .map(|variant| {
            let id = super::number(variant, "id")?;
            let entries = || inb.iter().filter(move |e| e.variant_id as usize == id);
            let spans: Vec<_> = entries()
                .filter(|e| matches!(e.blob.kind, BlobKind::Instructions | BlobKind::Bootstrap))
                .flat_map(|e| {
                    let len = e.blob.data.len() as u64;
                    e.blob
                        .locs
                        .iter()
                        .filter(|loc| loc.npu_addr >= n40c_container::NPU40_DRAM_BASE_ADDR)
                        .map(move |loc| (loc.npu_addr, loc.npu_addr + len))
                })
                .collect();
            let rows = super::number(variant, "rows")?;
            let start = spans.iter().map(|s| s.0).min();
            let end = spans.iter().map(|s| s.1).max();
            Ok(RowPrograms {
                rows,
                program_bytes: end
                    .zip(start)
                    .map(|(end, start)| end - start)
                    .ok_or_else(|| err("a prompt variant has no program"))?,
                input_bytes: rows as u64 * row_bytes[0],
                output_bytes: rows as u64 * row_bytes[1],
            })
        })
        .collect()
}

/// A file next to the final output that goes away unless it is kept.
pub struct TemporaryFile(PathBuf);

impl TemporaryFile {
    pub fn beside(output: &Path) -> Result<(Self, File)> {
        let name = output
            .file_name()
            .ok_or_else(|| err("invalid output filename"))?
            .to_string_lossy();
        for attempt in 0..100 {
            let path =
                output.with_file_name(format!(".{name}.{}.{attempt}.tmp", std::process::id()));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => return Ok((Self(path), file)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(message(e)),
            }
        }
        Err(err(format!(
            "no temporary filename available for {}",
            output.display()
        )))
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// Give the file its final name. Fails if that name exists.
    pub fn persist(self, output: &Path) -> Result<()> {
        fs::hard_link(&self.0, output).map_err(message)
    }

    /// Give the file its final name in place of a file that has it.
    pub fn replace(self, output: &Path) -> Result<()> {
        fs::rename(&self.0, output).map_err(message)
    }
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
