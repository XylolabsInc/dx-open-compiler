// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Adding and replacing prompt programs in finished projections.
//!
//! A prompt program reads several rows at once from the weights and parameters that the one-row
//! program already uses. Adding one needs no weights: the programs depend only on the shape, the
//! widths and the addresses. The one-row programs, the data and every address stay as they are.

use std::fmt::Display;
use std::sync::{Arc, Mutex};

use n40c_container::{
    BlobKind, InbEntry, IvgCond, MmaEntry, N40File, TARGET_ARCH_NPU40_RB, TailSection,
};
use n40c_isa::Instruction;
use n40c_quant::{NPU40_W6_A16_CODE_MAX, NPU40_W6_PLANE_FACTOR, decode_post_mac_params};
use n40c_sim::validate_container;
use n40c_sim::vm::rule5::{Census, ReplayKey};
use n40c_target::gemm::{
    PromptPrograms, compile_npu40_gemm_prompt_programs_at, compile_npu40_gemm_variants_at,
};
use n40c_target::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedActLayout, BatchedGemmKnobs, CoreMode, SimOpKind,
    compile_npu40_gemm, compile_npu40_gemm_prompt_programs,
};
use serde_json::{Value, json};

use crate::{EmitError, Result};

mod compare;
mod pack;
mod replace;
mod rows;
#[cfg(test)]
pub(crate) mod tests;

pub use compare::{check_clusters, check_order, is_core_program, same_program, warm_ddr_bytes};
pub use pack::{
    Added, PromptOptions, PromptRows, PromptShape, RowPrograms, TemporaryFile, add_prompt_programs,
    dense_prompt_roles, prompt_shapes, row_programs, write_with_prompt_programs,
    write_with_prompt_reuse,
};
use replace::Replacement;
pub use rows::{compare_rows, input_row, launch, launch_prompt};

fn err(message: impl Into<String>) -> EmitError {
    EmitError::Other(message.into())
}

/// `error` behind the thing it is about, without the prefix that names this crate again.
fn about(what: impl Display, error: EmitError) -> EmitError {
    match error {
        EmitError::Other(message) => err(format!("{what}: {message}")),
        error => err(format!("{what}: {error}")),
    }
}

macro_rules! ensure {
    ($cond:expr, $($arg:tt)+) => {
        if !$cond {
            return Err($crate::EmitError::Other(format!($($arg)+)));
        }
    };
}
use ensure;

/// What the programs of a projection depend on, apart from the addresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub k: usize,
    pub n: usize,
    pub bits: u8,
    pub version: u16,
    pub prompt: CoreMode,
    pub decode: CoreMode,
    pub knobs: Npu40GemmIsaKnobs,
    pub layout: BatchedActLayout,
}

/// The projection of `n40`: its name, `K`, `N`, weight bits and the input and output bits, after
/// checking that the container describes them in one way everywhere.
pub fn gemm_shape(n40: &N40File) -> Result<(String, usize, usize, u8, [u8; 2])> {
    let [bundle] = n40.bundles.as_slice() else {
        return Err(err("expected one GEMM bundle"));
    };
    let plan = n40c_sim::load_sim_plan(n40).map_err(err)?;
    let [op] = plan.ops.as_slice() else {
        return Err(err("expected one simulator operation"));
    };
    let SimOpKind::Linear {
        ic: k, oc: n, bits, ..
    } = op.kind
    else {
        return Err(err("expected a linear projection"));
    };
    let (input_bits, output_bits) = (plan.in_act_bits, plan.out_act_bits);
    ensure!(
        k > 0
            && n > 0
            && matches!(bits, 2 | 4 | 6 | 8)
            && matches!(input_bits, 8 | 16)
            && matches!(output_bits, 8 | 16),
        "invalid GEMM shape or precision"
    );
    if bits == 6 {
        let meta = metadata(n40)?;
        let planes = &meta["n40c_sim"]["w6_planes_v1"];
        ensure!(
            input_bits == 16
                && k.is_multiple_of(128)
                && number(planes, "k")? == k
                && number(planes, "factor")? == NPU40_W6_PLANE_FACTOR as usize
                && number(planes, "a16_code_max")? == NPU40_W6_A16_CODE_MAX as usize,
            "inconsistent W6 planes metadata"
        );
    }
    ensure!(
        plan.input_shape == [1, k] && plan.output_shape == [1, n],
        "the simulator record does not hold one row"
    );
    let ([input], [output]) = (bundle.inputs.as_slice(), bundle.outputs.as_slice()) else {
        return Err(err("expected one input and one output tensor"));
    };
    let mac_k = k
        .checked_mul(if bits == 6 { 2 } else { 1 })
        .ok_or_else(|| err("MAC K overflows"))?;
    for (tensor, width, channels) in [(input, input_bits, mac_k), (output, output_bits, n)] {
        let channels = u32::try_from(channels).map_err(|e| err(e.to_string()))?;
        let padded = channels
            .checked_next_multiple_of(64)
            .and_then(|v| v.checked_mul(u32::from(width / 8)))
            .ok_or_else(|| err("padded width overflows"))?;
        ensure!(
            tensor.orig_shape == [1, 1, channels]
                && tensor.logical_shape == [1, 1, channels]
                && tensor.padded_shape == [1, 1, padded]
                && tensor.locs.len() == 1,
            "tensor {} shape or placement is inconsistent",
            tensor.name
        );
    }
    Ok((op.name.clone(), k, n, bits, [input_bits, output_bits]))
}

pub fn metadata(n40: &N40File) -> Result<Value> {
    n40.mma
        .first()
        .ok_or_else(|| err("missing @MMA metadata"))?
        .decode_json()
        .map_err(|e| err(e.to_string()))
}

pub fn number(value: &Value, key: &str) -> Result<usize> {
    value[key]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| err(format!("missing or invalid {key}")))
}

fn row_condition(rows: usize) -> IvgCond {
    IvgCond {
        cond_type: 3,
        axis: 8193,
        op: 5,
        value: rows as u64,
    }
}

/// Each row of a prompt has its own input scale, which a bias in the parameters does not follow.
fn check_zero_bias(n40: &N40File, n: usize) -> Result<()> {
    let mut found = 0;
    for blob in &n40.bundles[0].blobs {
        if blob.kind != BlobKind::Params {
            continue;
        }
        let channels = decode_post_mac_params(&blob.data, n);
        ensure!(
            channels.len() == n,
            "the parameters do not cover {n} channels"
        );
        ensure!(
            channels.iter().all(|c| c.bias_i24 == 0),
            "the projection has a bias, which prompt programs do not support"
        );
        found += 1;
    }
    ensure!(found == 1, "expected one parameter blob, found {found}");
    Ok(())
}

fn projection_shape(n40: &N40File) -> Result<Shape> {
    ensure!(
        n40.header.target_arch == TARGET_ARCH_NPU40_RB,
        "expected an PCIe NPU card container"
    );
    ensure!(
        n40.header.format_version == 8,
        "the container is N40v{}, prompt programs need N40v8",
        n40.header.format_version
    );
    let (_, k, n, bits, [input_bits, output_bits]) = gemm_shape(n40)?;
    let TailSection::V8InbIvg { ivg, .. } = &n40.bundles[0].tail else {
        return Err(err("missing @INB/@IVG"));
    };
    let [mode] = ivg.as_slice() else {
        return Err(err("expected one IVG mode"));
    };
    let core_mode = match mode.mode_id {
        0x83 => CoreMode::Global4,
        0x84 => CoreMode::Global8,
        id => return Err(err(format!("unsupported IVG mode {id:#x}"))),
    };
    Ok(Shape {
        k,
        n,
        bits,
        version: 8,
        prompt: core_mode,
        decode: core_mode,
        knobs: Npu40GemmIsaKnobs::default().with_act_bits(input_bits, output_bits),
        layout: BatchedActLayout::PlanarTileMajor,
    })
}

/// The shape of a container that holds exactly one one-row program set.
fn one_row_shape(n40: &N40File) -> Result<Shape> {
    let shape = projection_shape(n40)?;
    let TailSection::V8InbIvg { inb, ivg } = &n40.bundles[0].tail else {
        return Err(err("missing @INB/@IVG"));
    };
    let [one] = ivg[0].variants.as_slice() else {
        return Err(err("the projection already has prompt programs"));
    };
    ensure!(
        metadata(n40)?["n40c_sim"]["gemm_variants_v1"].is_null()
            && one.variant_idx == 0
            && (one.conds.is_empty() || one.conds == [row_condition(1)])
            && inb.iter().all(|entry| entry.variant_id == 0),
        "unexpected one-row variant table"
    );
    Ok(shape)
}

/// Addresses and sizes of the resident data and the addresses of input and output.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Layout {
    resident: Vec<(BlobKind, u64, usize)>,
    io: [u64; 2],
    io_rows: usize,
}

impl Layout {
    fn of(n40: &N40File) -> Result<Self> {
        let bundle = &n40.bundles[0];
        let resident = bundle
            .blobs
            .iter()
            .map(|blob| match blob.locs.as_slice() {
                [loc] if matches!(blob.kind, BlobKind::Weights | BlobKind::Params) => {
                    Ok((blob.kind, loc.npu_addr, blob.data.len()))
                }
                _ => Err(err("unexpected resident blob kind or placement")),
            })
            .collect::<Result<_>>()?;
        let io = [
            bundle.inputs[0].locs[0].npu_addr,
            bundle.outputs[0].locs[0].npu_addr,
        ];
        // Only multi-variant containers can have enlarged decode buffers. Their original
        // sizes stay fixed even after a change of prompt row count.
        let io_rows = if inb(n40)?.iter().any(|entry| entry.variant_id != 0) {
            Self::decode_capacity(n40, io)?
        } else {
            1
        };
        Ok(Self {
            resident,
            io,
            io_rows,
        })
    }

    fn decode_capacity(n40: &N40File, io: [u64; 2]) -> Result<usize> {
        let bundle = &n40.bundles[0];
        let first = decode_entries(n40)?
            .first()
            .ok_or_else(|| err("missing decode program"))?;
        let capacity = |index: usize, width: u32| {
            first
                .regions
                .iter()
                .find(|r| r.kind == index as u32 + 1 && r.npu_addr == io[index])
                .filter(|r| r.size.is_multiple_of(u64::from(width)))
                .and_then(|r| r.size.checked_div(u64::from(width)))
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| err("missing decode I/O region"))
        };
        let io_rows = capacity(0, bundle.inputs[0].padded_shape[2])?;
        ensure!(
            (1..=2048).contains(&io_rows)
                && capacity(1, bundle.outputs[0].padded_shape[2])? == io_rows,
            "inconsistent decode I/O sizes"
        );
        Ok(io_rows)
    }
}

/// How closely the compiler reproduces the one-row programs of a container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Reproduced {
    /// Every program byte is equal.
    Bytes,
    /// The core programs issue the same commands with the same registers. The order of register
    /// writes, the controllers or the loaders come from another compiler version.
    Commands,
}

struct Template {
    shape: Shape,
    layout: Layout,
    one_row: Vec<InbEntry>,
    added: Mutex<Vec<(ProgramRequest, Arc<PromptPrograms>)>>,
}

#[derive(PartialEq, Eq)]
struct ProgramRequest {
    rows: Vec<usize>,
    start: u64,
    separate_io: bool,
    reuse: bool,
}

impl Template {
    fn programs(&self, request: ProgramRequest) -> Result<Arc<PromptPrograms>> {
        let mut added = self.added.lock().map_err(|e| err(e.to_string()))?;
        if let Some((_, programs)) = added.iter().find(|(key, _)| *key == request) {
            return Ok(Arc::clone(programs));
        }
        let mut shape = self.shape.clone();
        shape.knobs.reuse_prompt_inputs = request.reuse;
        let resident: Vec<_> = self.layout.resident.iter().map(|r| r.1).collect();
        let programs = Arc::new(with_weights(&shape, &[], |spec| {
            let knobs = BatchedGemmKnobs {
                act_layout: shape.layout,
                ..Default::default()
            };
            if request.separate_io {
                Ok(compile_npu40_gemm_prompt_programs(
                    spec,
                    &request.rows,
                    knobs,
                    &resident,
                    request.start,
                )?)
            } else {
                Ok(compile_npu40_gemm_prompt_programs_at(
                    spec,
                    &request.rows,
                    knobs,
                    &resident,
                    request.start,
                    self.layout.io,
                )?)
            }
        })?);
        added.push((request, Arc::clone(&programs)));
        Ok(programs)
    }
}

/// Shares compiled programs between projections with the same shape and layout.
#[derive(Default)]
pub struct PromptProgramAdder(Mutex<Vec<Arc<Template>>>);

/// A container with added prompt programs.
pub struct WithPrompt {
    pub n40: N40File,
    pub shape: Shape,
    pub reproduced: Reproduced,
}

impl PromptProgramAdder {
    fn template(&self, shape: &Shape, layout: &Layout) -> Result<Arc<Template>> {
        let mut templates = self.0.lock().map_err(|e| err(e.to_string()))?;
        if let Some(template) = templates
            .iter()
            .find(|t| t.shape == *shape && t.layout == *layout)
        {
            return Ok(Arc::clone(template));
        }
        let compiled = with_spec(shape, |spec| {
            if layout.io_rows == 1 {
                return Ok(compile_npu40_gemm(spec)?);
            }
            let resident: Vec<_> = layout.resident.iter().map(|r| r.1).collect();
            Ok(compile_npu40_gemm_variants_at(
                spec,
                &[layout.io_rows],
                BatchedGemmKnobs {
                    decode_global4: shape.decode != shape.prompt,
                    act_layout: shape.layout,
                    ..Default::default()
                },
                &resident,
                layout.io,
            )?)
        })?;
        let expected = Layout::of(&compiled)?;
        ensure!(
            *layout == expected,
            "its data lies elsewhere: {layout:x?}, compiled {expected:x?}"
        );
        let template = Arc::new(Template {
            shape: shape.clone(),
            layout: layout.clone(),
            one_row: decode_entries(&compiled)?.to_vec(),
            added: Mutex::default(),
        });
        templates.push(Arc::clone(&template));
        Ok(template)
    }

    /// Add programs for `rows` (increasing, each above 1) to a one-row container. Fails if the
    /// compiler does not reproduce the one-row programs that are in it.
    pub fn add(&mut self, n40: &N40File, rows: &[usize]) -> Result<WithPrompt> {
        self.add_with_reuse(n40, rows, false)
    }

    fn prepare(&self, n40: &N40File, shape: &Shape) -> Result<(Arc<Template>, Reproduced)> {
        check_zero_bias(n40, shape.n)?;
        let layout = Layout::of(n40)?;
        let template = self.template(shape, &layout)?;
        let reproduced = check_one_row(n40, &template.one_row, shape).map_err(|e| {
            about(
                "the compiler does not reproduce the one-row programs. A pack built with a version \
                 before v0.4.0 has to be built again",
                e,
            )
        })?;
        Ok((template, reproduced))
    }

    fn add_with_reuse(&mut self, n40: &N40File, rows: &[usize], reuse: bool) -> Result<WithPrompt> {
        let mut n40 = n40.clone();
        let edited = self.add_in_place(&mut n40, rows, reuse)?;
        Ok(WithPrompt {
            n40,
            shape: edited.shape,
            reproduced: edited.reproduced,
        })
    }

    fn add_in_place(&self, n40: &mut N40File, rows: &[usize], reuse: bool) -> Result<Edited> {
        let mut shape = one_row_shape(n40)?;
        let (template, reproduced) = self.prepare(n40, &shape)?;
        shape.knobs.reuse_prompt_inputs = reuse;
        let programs = template.programs(ProgramRequest {
            rows: rows.to_vec(),
            start: programs_end(n40)?,
            separate_io: true,
            reuse,
        })?;
        let edit = PromptEdit::new(n40, &programs, rows, shape.knobs)?;
        let mut one_row = edit.mma.decode_json().map_err(|e| err(e.to_string()))?;
        strip_prompt_dispatch(&mut one_row);
        ensure!(
            MmaEntry::from_json(edit.mma.schema_flags, &one_row) == n40.mma[0],
            "adding the prompt programs changed the one-row part"
        );
        // Findings about the untouched one-row programs are no reason to refuse the new ones.
        let old = validate_container(n40);
        let edited = edit.install(n40, shape, reproduced);
        let report = validate_container(n40);
        let new: Vec<_> = report
            .errors()
            .filter(|e| {
                !old.errors()
                    .any(|o| o.location == e.location && o.message == e.message)
            })
            .map(|e| format!("{}: {}", e.location, e.message))
            .collect();
        ensure!(
            new.is_empty(),
            "the prompt programs are not valid: {}",
            new.join("; ")
        );
        Ok(edited)
    }
}

/// Run `compile` with zero weights of the given shape.
fn with_spec<T>(shape: &Shape, compile: impl FnOnce(&Npu40GemmSpec<'_>) -> Result<T>) -> Result<T> {
    let size = shape
        .k
        .checked_mul(shape.n)
        .ok_or_else(|| err("weight shape overflows"))?;
    let w_q = vec![0; size];
    with_weights(shape, &w_q, compile)
}

fn with_weights<T>(
    shape: &Shape,
    w_q: &[i8],
    compile: impl FnOnce(&Npu40GemmSpec<'_>) -> Result<T>,
) -> Result<T> {
    let scales = vec![1.0; shape.n];
    compile(&Npu40GemmSpec {
        name: "prompt_programs",
        m: 1,
        k: shape.k,
        n: shape.n,
        bits: shape.bits,
        w_q,
        w_scales: &scales,
        bias: None,
        in_scale: 1.0,
        out_scale: 1.0,
        out_scales: None,
        n40_version: shape.version,
        core_mode: shape.prompt,
        knobs: shape.knobs,
    })
}

/// Compare the one-row programs of a container with compiled ones for the same shape.
fn check_one_row(n40: &N40File, new: &[InbEntry], shape: &Shape) -> Result<Reproduced> {
    let old = decode_entries(n40)?;
    if old == new {
        return Ok(Reproduced::Bytes);
    }
    let entries: Vec<_> = old.iter().collect();
    check_clusters(
        &entries,
        if shape.decode == CoreMode::Global8 {
            2
        } else {
            1
        },
    )?;
    check_order(old, new)?;
    for (index, (old, new)) in old.iter().zip(new).enumerate() {
        if is_core_program(old) {
            same_program(old, new).map_err(|e| about(format!("program {index}"), e))?;
        }
    }
    Ok(Reproduced::Commands)
}

fn inb(n40: &N40File) -> Result<&[InbEntry]> {
    match &n40.bundles[0].tail {
        TailSection::V8InbIvg { inb, .. } => Ok(inb),
        TailSection::V7Rlc(_) => Err(err("missing @INB/@IVG")),
    }
}

fn decode_entries(n40: &N40File) -> Result<&[InbEntry]> {
    let entries = inb(n40)?;
    let count = entries.iter().take_while(|e| e.variant_id == 0).count();
    ensure!(
        count != 0 && entries[count..].iter().all(|e| e.variant_id != 0),
        "expected the one-row programs first"
    );
    Ok(&entries[..count])
}

/// The first page in bank 0 behind the resident data and the one-row programs.
fn programs_end(n40: &N40File) -> Result<u64> {
    let bundle = &n40.bundles[0];
    let decode = decode_entries(n40)?;
    let bank_end = n40c_container::NPU40_DRAM_BASE_ADDR + (1 << 32);
    let blobs = bundle
        .blobs
        .iter()
        .chain(decode.iter().map(|entry| &entry.blob))
        .flat_map(|blob| {
            let len = blob.data.len() as u64;
            blob.locs.iter().map(move |loc| (loc.npu_addr, len))
        });
    let regions = decode
        .iter()
        .flat_map(|entry| entry.regions.iter().map(|r| (r.npu_addr, r.size)));
    let mut last = None;
    for (addr, len) in blobs.chain(regions) {
        if !(n40c_container::NPU40_DRAM_BASE_ADDR..bank_end).contains(&addr) {
            continue;
        }
        let end = addr
            .checked_add(len)
            .and_then(|end| end.checked_next_multiple_of(4096))
            .filter(|&end| end <= bank_end)
            .ok_or_else(|| err(format!("{len} bytes at {addr:#x} leave bank 0")))?;
        last = last.max(Some(end));
    }
    last.ok_or_else(|| err("the container places nothing in bank 0"))
}

struct PromptEdit {
    mma: MmaEntry,
    tail: TailSection,
}

struct Edited {
    shape: Shape,
    reproduced: Reproduced,
    previous: PromptEdit,
    changed: bool,
}

impl PromptEdit {
    fn new(
        n40: &N40File,
        programs: &PromptPrograms,
        rows: &[usize],
        knobs: Npu40GemmIsaKnobs,
    ) -> Result<Self> {
        let mut meta = metadata(n40)?;
        let mma = &n40.mma[0];
        // Refuse metadata encodings that the codec cannot reproduce byte for byte.
        ensure!(
            MmaEntry::from_json(mma.schema_flags, &meta) == *mma,
            "noncanonical @MMA metadata"
        );
        let limit = knobs.max_k_tiles_per_super_chunk;
        let dispatch = &mut meta["n40c_sim"]["gemm_variants_v1"];
        if dispatch.is_null() {
            *dispatch = json!({
                "max_rows": rows.last(),
                "k_super_lim": limit,
                "variants": [{
                    "id": 0,
                    "rows": 1,
                    "input_layout": "row_major",
                    "output_layout": "row_major",
                    "k_super_lim": limit,
                }],
            });
        } else {
            dispatch["max_rows"] = json!(rows.last());
        }
        let variants = dispatch["variants"]
            .as_array_mut()
            .ok_or_else(|| err("missing variant metadata"))?;
        // Preserve the decode record, including an optional Global4 override.
        variants.truncate(1);
        variants.extend(programs.metadata.iter().cloned());
        let mma = MmaEntry::from_json(mma.schema_flags, &meta);
        let mut tail = n40.bundles[0].tail.clone();
        let TailSection::V8InbIvg { inb, ivg } = &mut tail else {
            return Err(err("missing @INB/@IVG"));
        };
        inb.retain(|entry| entry.variant_id == 0);
        inb.extend(programs.inb.iter().cloned());
        // With more than one variant the one-row programs need their row condition too.
        ivg[0].variants.truncate(1);
        ivg[0].variants[0].conds = vec![row_condition(1)];
        ivg[0].variants.extend(programs.variants.iter().cloned());
        Ok(Self { mma, tail })
    }

    fn swap(&mut self, n40: &mut N40File) {
        std::mem::swap(&mut self.mma, &mut n40.mma[0]);
        std::mem::swap(&mut self.tail, &mut n40.bundles[0].tail);
        n40.update_file_checksum();
    }

    fn install(mut self, n40: &mut N40File, shape: Shape, reproduced: Reproduced) -> Edited {
        let changed = self.mma != n40.mma[0] || self.tail != n40.bundles[0].tail;
        if changed {
            self.swap(n40);
        }
        Edited {
            shape,
            reproduced,
            previous: self,
            changed,
        }
    }
}

fn strip_prompt_dispatch(meta: &mut Value) {
    if let Some(sim) = meta["n40c_sim"].as_object_mut() {
        sim.retain(|key, _| key != "gemm_variants_v1");
    }
}

/// `n40` without its prompt programs and what selects them. The row condition of the one-row
/// variant follows `original`, which may have none.
pub fn one_row_part(n40: &N40File, original: &N40File) -> Result<N40File> {
    let mut result = n40.clone();
    let mut meta = metadata(n40)?;
    strip_prompt_dispatch(&mut meta);
    let mma = &mut result.mma[0];
    *mma = MmaEntry::from_json(mma.schema_flags, &meta);
    let conds = match &original.bundles[0].tail {
        TailSection::V8InbIvg { ivg, .. } => &ivg[0].variants[0].conds,
        TailSection::V7Rlc(_) => return Err(err("missing @INB/@IVG")),
    };
    let TailSection::V8InbIvg { inb, ivg } = &mut result.bundles[0].tail else {
        return Err(err("missing @INB/@IVG"));
    };
    inb.retain(|entry| entry.variant_id == 0);
    ivg[0].variants.truncate(1);
    ivg[0].variants[0].conds.clone_from(conds);
    result.recompute_checksums();
    Ok(result)
}

/// The replayed multiplies in `n40` that fail structural ISA replay validation.
pub fn unproven_replays(n40: &N40File) -> Result<Vec<ReplayKey>> {
    let mut census = Census::default();
    census.inspect(n40).map_err(err)?;
    Ok(census.replays_without_precedent().copied().collect())
}

/// The instruction words of a program.
pub fn program_words(entry: &InbEntry) -> Vec<Instruction> {
    let words = entry.blob.data.as_chunks::<8>().0.iter();
    words.map(|w| Instruction::from_le_bytes(*w)).collect()
}
