// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use n40c_container::{
    BinBlob, BlobKind, Bundle, MmaEntry, N40File, RlcRegion, ScatterGatherMap, TailSection,
    TensorDesc,
};
use n40c_isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG, DEP_SRAM_REGION,
    DEP_SYNC_ACT_MAC, DEP_VEC, Instruction, SRAM_ACT_1A, SRAM_ACT_2A, SRAM_DUMMY_SCRATCH,
    SRAM_WEIGHT_B1, decode_stream, encode_stream,
};
use n40c_quant::{align_up, check_o8_param_tile, check_o16_param_tile, encode_a16_s8s8_lane};
use serde_json::json;

use super::timing::{Carrier, HOST_LIMIT, pattern};
use super::{CHAR_LOOPS, CharCase, CharFamily, CharMode, begin_loop, end_loop};
use crate::gemm::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedActLayout, BatchedGemmKnobs, batched_super_chunk_lim,
    compile_npu40_gemm_batched, pack_batched_activations_planar_tile_major,
};

#[derive(Clone, Copy)]
pub(super) struct Widths {
    pub w: u8,
    pub a: u8,
    pub o: u8,
}

impl Widths {
    pub fn label(self) -> String {
        format!("w{}a{}o{}", self.w, self.a, self.o)
    }

    pub fn unity_base(self) -> u8 {
        if self.o == 16 { 30 } else { 22 }
    }
}

pub(super) struct GemmData {
    pub rows: usize,
    pub k: usize,
    pub cols: usize,
    pub widths: Widths,
    pub mode: CharMode,
    pub weights: Vec<i8>,
    pub input: Vec<u8>,
    pub params: Vec<u8>,
}

pub(super) fn identity_weights() -> Vec<i8> {
    let mut weights = vec![0; 64 * 64];
    for lane in 0..64 {
        weights[lane * 64 + lane] = 1;
    }
    weights
}

pub(super) fn encode_input(
    rows: usize,
    k: usize,
    bits: u8,
    values: impl Fn(usize, usize) -> i32,
) -> Vec<u8> {
    let mut input = Vec::with_capacity(rows * k * usize::from(bits / 8));
    for row in 0..rows {
        for tile in 0..k / 64 {
            if bits == 16 {
                let mut lo = [0; 64];
                for (lane, dst) in lo.iter_mut().enumerate() {
                    let (high, low) = encode_a16_s8s8_lane(values(row, tile * 64 + lane));
                    input.push(high as u8);
                    *dst = low as u8;
                }
                input.extend(lo);
            } else {
                input.extend((0..64).map(|lane| values(row, tile * 64 + lane) as u8));
            }
        }
    }
    input
}

impl GemmData {
    pub fn compile(self, id: &str) -> Carrier {
        let knobs = Npu40GemmIsaKnobs {
            in_act_bits: self.widths.a,
            out_act_bits: self.widths.o,
            // Other suites graft VEC and SFU work onto these carriers.
            start_vec_sfu: true,
            ..Npu40GemmIsaKnobs::default()
        };
        let input = pack_batched_activations_planar_tile_major(
            &self.input,
            self.rows,
            self.k / 64,
            self.widths.a == 16,
            batched_super_chunk_lim(
                self.rows as u32,
                knobs.in_tile_bytes(),
                knobs.max_k_tiles_per_super_chunk,
            ) as usize,
        );
        // N9 tests post-MAC tiles outside the compiler's limits on purpose.
        // The compiler refuses them, so clear those bases, compile and then
        // restore the recorded bytes. Tile 0 also sets the plan's base shift.
        let mut params = self.params.clone();
        let mut recorded = Vec::new();
        for (t, tile) in params.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            let fits = if self.widths.o == 16 {
                check_o16_param_tile(tile)
            } else {
                check_o8_param_tile(tile)
            };
            if fits.is_err() {
                if t == 0 {
                    return Err(format!("{id}: tile 0 is outside the post-MAC limits"));
                }
                recorded.push((
                    t * 512 + n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF,
                    tile[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF],
                ));
                tile[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF] = 0;
            }
        }
        let mut n40 = compile_npu40_gemm_batched(
            &Npu40GemmSpec {
                name: id,
                m: self.rows,
                k: self.k,
                n: self.cols,
                bits: self.widths.w,
                w_q: &self.weights,
                w_scales: &vec![1.0; self.cols],
                bias: None,
                in_scale: 1.0,
                out_scale: 1.0,
                out_scales: None,
                core_mode: self.mode.core_mode(),
                n40_version: 7,
                knobs,
            },
            &BatchedGemmKnobs {
                act_layout: BatchedActLayout::PlanarTileMajor,
                raw_params_override: Some(params),
                ..BatchedGemmKnobs::default()
            },
        )
        .map_err(|e| e.to_string())?;
        if !recorded.is_empty() {
            let blob = n40.bundles[0]
                .blobs
                .iter_mut()
                .find(|b| b.kind == BlobKind::Params)
                .ok_or_else(|| format!("{id}: missing FF44"))?;
            for (offset, base) in recorded {
                blob.data[offset] = base;
            }
            n40.recompute_checksums();
        }
        Ok((n40, input))
    }
}

fn real_mac(word: Instruction) -> bool {
    matches!(word.major_opcode(), 0x10..=0x13) && word.lo & 0xff != 0x20
}

pub(super) fn set_mac_activation(n40: &mut N40File, flag: u8) -> Result<(), String> {
    let mut changed = 0;
    for blob in &mut n40.bundles[0].blobs {
        if blob.kind != BlobKind::Instructions {
            continue;
        }
        let mut words = decode_stream(&blob.data).map_err(|e| e.to_string())?;
        for word in words.iter_mut().filter(|word| real_mac(**word)) {
            word.lo = (word.lo & !0xff) | u32::from(flag);
            changed += 1;
        }
        blob.data = encode_stream(&words);
    }
    if changed != 1 {
        return Err(format!(
            "expected a single real MAC for flag {flag:#x}, found {changed}"
        ));
    }
    n40.recompute_checksums();
    Ok(())
}

fn is_store(word: Instruction) -> bool {
    word.major_opcode() == 0x0c && (word.hi >> 21) & 7 == 5 && word.lo & 0xf == 8
}

fn is_region(word: Instruction, channel: u32) -> bool {
    word.major_opcode() == 0x08 && (word.hi >> 20) & 0xf == channel
}

/// After the initial G2 pass, replay the MAC configuration and output handoff.
/// Resident passes have no new activation or weight producer. The intra-engine waits are the
/// same as the continuation passes of G2. Each commit reacquires its output region and consumes
/// the out token through u=4 and u=5, so the repeated block leaves no unconsumed store token.
/// Returns the replayed words, each with the index of the original word it copies verbatim (so
/// relocation sites inside the copied range can be re-registered for the replayed copy).
///
/// With `zero_release`, each replayed `MOVI r52` (the activation release size, read only when
/// r51 = 1) is written as 0. The replayed MACs then carry r52 = 0 like the non-releasing MACs of
/// model packs.
fn replay_instructions(
    words: &[Instruction],
    first_mac: usize,
    store: usize,
    zero_release: bool,
) -> Result<Vec<(Instruction, Option<usize>)>, String> {
    let region = words[..first_mac]
        .iter()
        .rposition(|w| is_region(*w, 0xd))
        .ok_or("missing MAC output region")?;
    let commit_tail = words[..store]
        .iter()
        .rposition(|w| *w == Instruction::dma_sync(4))
        .ok_or("missing u=4 output drain")?;
    let start = (region + 1..first_mac)
        .find(|&i| words[i] == Instruction::movi(51, 1))
        .ok_or("missing first MAC input configuration")?;
    if commit_tail <= first_mac {
        return Err("MAC output drain precedes the first pass".into());
    }
    let mut replay = vec![(words[region], Some(region))];
    let mac = &words[start..commit_tail - 1];
    for (i, &word) in mac.iter().enumerate() {
        if word == Instruction::movi(51, 1) {
            replay.push((Instruction::movi(51, 0), None));
        } else if zero_release && word.major_opcode() == 0x20 && word.hi & 0x3f == 52 {
            replay.push((Instruction::movi(52, 0), None));
        } else if word == Instruction::dma_sync(3)
            || mac.get(i + 1) == Some(&Instruction::dma_sync(3))
        {
            // The original G2 pass acquired the input and consumed this u=3 token.
        } else if matches!(word.major_opcode(), 0x04 | 0x06) {
            let ch = (word.hi >> 20) & 0xf;
            let mut word = word;
            if matches!(ch, 3 | 9) {
                word.lo &= !u32::from(DEP_SYNC_ACT_MAC);
            } else if ch == 5 {
                word.lo = (u32::from(DEP_MAC_ENG) << 16) | u32::from(DEP_MAC_ENG);
            }
            replay.push((word, None));
        } else {
            replay.push((word, Some(start + i)));
        }
    }
    replay.extend((commit_tail - 1..=store).map(|i| (words[i], Some(i))));
    Ok(replay)
}

#[derive(Clone, Copy)]
enum Partner {
    ActLoad,
    Store,
    Vec,
    WeightLoad,
}

impl Partner {
    fn label(self) -> &'static str {
        match self {
            Self::ActLoad => "u0_act_load",
            Self::Store => "u5_act_store",
            Self::Vec => "vec_copy",
            Self::WeightLoad => "u1_weight_b1_load",
        }
    }

    fn bytes(self) -> usize {
        if matches!(self, Self::WeightLoad) {
            4096
        } else {
            64
        }
    }

    fn setup(
        self,
        insts: &mut Vec<Instruction>,
        patches: &mut crate::probes::PatchBuilder,
        addr: u64,
    ) {
        patches.movi(addr, insts.len());
        insts.extend([
            Instruction::movi(4, addr as u32),
            Instruction::movi(39, self.bytes() as u32),
            Instruction::movi(
                30,
                if matches!(self, Self::WeightLoad) {
                    SRAM_WEIGHT_B1
                } else {
                    SRAM_ACT_2A
                },
            ),
        ]);
        if matches!(self, Self::Store) {
            insts.push(Instruction::dep_first(
                0,
                0,
                DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
                DEP_DMA_ACT_LOAD,
            ));
            patches.dma_load(addr, insts.len());
            insts.push(Instruction::dma_load_1d_contig(0, 4, 39, 30));
            insts.push(Instruction::dep_first(
                0,
                0,
                DEP_DMA_STORE,
                DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            ));
            patches.dma_store(addr, insts.len());
            insts.push(Instruction::dma_store_1d_contig(30, 39, 4));
        }
    }

    fn issue(
        self,
        insts: &mut Vec<Instruction>,
        patches: &mut crate::probes::PatchBuilder,
        addr: u64,
    ) {
        match self {
            Self::ActLoad => {
                insts.push(Instruction::dep_first(
                    0,
                    0,
                    DEP_DMA_ACT_LOAD,
                    DEP_DMA_ACT_LOAD,
                ));
                patches.dma_load(addr, insts.len());
                insts.push(Instruction::dma_load_1d_contig(0, 4, 39, 30));
            }
            Self::Store => {
                insts.push(Instruction::dep_first(0, 0, DEP_DMA_STORE, DEP_DMA_STORE));
                patches.dma_store(addr, insts.len());
                insts.push(Instruction::dma_store_1d_contig(30, 39, 4));
            }
            Self::WeightLoad => {
                insts.extend([
                    Instruction::movi(54, SRAM_DUMMY_SCRATCH),
                    Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD),
                ]);
                patches.dma_load(addr, insts.len());
                insts.push(Instruction::dma_load_1d(4, 30, 1, 39));
            }
            Self::Vec => {
                // The P2-08a copy uses disjoint SRAM from the G2 MAC and its output.
                insts.extend([
                    Instruction::movi(31, SRAM_ACT_1A + 4096),
                    Instruction::movi(29, u32::from(DEP_DMA_ACT_LOAD)),
                    Instruction::movi(23, u32::from(DEP_VEC)),
                    Instruction::movi(7, u32::from(DEP_DMA_STORE)),
                    Instruction::sram_region(0x9, 0, 29, 0, 30, 39),
                    Instruction::movi(54, SRAM_ACT_2A),
                    Instruction::movi(56, 64),
                    Instruction::movi(62, 0),
                    Instruction::dep_first(
                        0,
                        0,
                        DEP_VEC | DEP_DMA_ACT_LOAD,
                        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
                    ),
                ]);
                patches.dma_load(addr, insts.len());
                insts.push(Instruction::dma_load_1d_contig(0, 4, 39, 30));
                insts.extend([
                    Instruction::sram_region(0x0, 0, 0, 0, 30, 39),
                    Instruction::sram_region(0x3, 0, 23, 0, 31, 39),
                    Instruction::movi(55, SRAM_ACT_1A + 4096),
                    Instruction::movi(57, 64),
                    Instruction::movi_pair(62, 63, 0, 0),
                    Instruction::dep_first(
                        0,
                        0,
                        DEP_DMA_STORE | DEP_VEC,
                        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
                    ),
                    Instruction::vec_exec_10([0, 1, 1, 30, 31, 1, 1, 0, 0, 0], 0),
                ]);
            }
        }
    }

    fn finish_iteration(
        self,
        insts: &mut Vec<Instruction>,
        patches: &mut crate::probes::PatchBuilder,
        addr: u64,
    ) {
        if matches!(self, Self::Vec) {
            insts.extend([
                Instruction::sram_region(0xe, 0, 7, 0, 31, 39),
                Instruction::movi(54, SRAM_ACT_1A + 4096),
                Instruction::movi(56, 64),
                Instruction::movi(62, 0),
                Instruction::dep_first(
                    0,
                    0,
                    DEP_DMA_STORE,
                    DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
                ),
            ]);
            patches.dma_store(addr, insts.len());
            insts.push(Instruction::dma_store_1d_contig(31, 39, 4));
        }
    }

    fn drain(self, insts: &mut Vec<Instruction>) {
        if matches!(self, Self::ActLoad | Self::WeightLoad) {
            let (unit, mask) = if matches!(self, Self::ActLoad) {
                (0, DEP_DMA_ACT_LOAD)
            } else {
                (1, DEP_DMA_SYS_LOAD)
            };
            insts.extend([
                Instruction::dep_first(0, 0, mask, mask),
                Instruction::dma_sync(unit),
            ]);
        }
    }
}

fn append_resident_loop(
    n40: &mut N40File,
    count: usize,
    fence: bool,
    partner: Option<(Partner, u64)>,
    zero_release: bool,
) -> Result<(), String> {
    let bundle = &mut n40.bundles[0];
    let TailSection::V7Rlc(groups) = &mut bundle.tail else {
        return Err("characterization requires N40v7 relocation groups".into());
    };
    for blob in &mut bundle.blobs {
        if blob.kind != BlobKind::Instructions {
            continue;
        }
        let addr = blob.locs[0].npu_addr;
        let group = groups
            .iter_mut()
            .find(|g| g.target_blobs[0].blob_addr == addr)
            .ok_or("missing instruction relocation group")?;
        let mut words = decode_stream(&blob.data).map_err(|e| e.to_string())?;
        let Some(first_mac) = words.iter().position(|w| real_mac(*w)) else {
            continue;
        };
        let store = words
            .iter()
            .position(|w| is_store(*w))
            .ok_or("missing MAC store")?;
        if words[store + 1..].iter().any(|w| real_mac(*w)) {
            return Err("resident loop requires one output tile per core".into());
        }
        let replay = replay_instructions(&words, first_mac, store, zero_release)?;
        let insert = store + 1;
        let mut block = words[..insert].to_vec();
        let mut side_patches = crate::probes::PatchBuilder::default();
        if let Some((side, addr)) = partner {
            side.setup(&mut block, &mut side_patches, addr);
        }
        let skip = begin_loop(&mut block, count);
        if let Some((side, addr)) = partner {
            side.issue(&mut block, &mut side_patches, addr);
        }
        if fence {
            block.push(Instruction::fence());
        }
        let replay_base = block.len();
        block.extend(replay.iter().map(|(w, _)| *w));
        let repeat_store = block.len() - 1;
        if let Some((side, addr)) = partner {
            side.finish_iteration(&mut block, &mut side_patches, addr);
        }
        end_loop(&mut block, skip);
        if let Some((side, _)) = partner {
            side.drain(&mut block);
        }
        let shift = (block.len() - insert) as u32;
        // Existing prologue branches are before the insertion, and the one-tile body is
        // straight-line. Fail if this ceases to hold so no old byte PC can be reused incorrectly.
        if words.iter().any(|w| {
            (w.hi == 0x6800_0000 || matches!(w.major_opcode(), 0x6a | 0x6b))
                && w.lo / 8 >= insert as u32
        }) {
            return Err("unexpected branch across the resident loop insertion".into());
        }
        for patch in &mut group.patches {
            for sites in [
                &mut patch.movi_sites,
                &mut patch.dma_load_sites,
                &mut patch.dma_store_sites,
            ] {
                for wi in sites {
                    if *wi >= insert as u32 {
                        *wi += shift;
                    }
                }
            }
            // Every relocation site the replay copies verbatim (MOVI address words, DMA bank
            // nibbles, including the repeated store) is registered again at its replayed index, so
            // the loop body never uses an unrelocated DDR address.
            for (k, (_, origin)) in replay.iter().enumerate() {
                let Some(o) = *origin else { continue };
                let o = o as u32;
                let new = (replay_base + k) as u32;
                for sites in [
                    &mut patch.movi_sites,
                    &mut patch.dma_load_sites,
                    &mut patch.dma_store_sites,
                ] {
                    // Original sites below the insertion point were not shifted.
                    if sites.contains(&o) && !sites.contains(&new) {
                        sites.push(new);
                    }
                }
            }
            debug_assert!(repeat_store == replay_base + replay.len() - 1);
        }
        group.patches.extend(side_patches.finish());
        group.patches.sort_by_key(|p| p.base_addr);
        let page = blob.data.len().is_multiple_of(4096);
        while words.last() == Some(&Instruction::zero_pad()) {
            words.pop();
        }
        block.extend_from_slice(&words[insert..]);
        let align = if page { 4096 } else { 64 };
        block.resize(
            align_up(block.len() * 8, align) / 8,
            Instruction::zero_pad(),
        );
        if block.len() * 8 > align_up(blob.data.len(), 4096) {
            return Err("resident loop exceeds its allocated IMEM page".into());
        }
        blob.data = encode_stream(&block);
    }
    n40.recompute_checksums();
    Ok(())
}

fn raw_view(desc: &mut TensorDesc, bytes: usize) {
    let shape = [1, 1, bytes as u32];
    desc.orig_shape = shape;
    desc.logical_shape = shape;
    desc.padded_shape = shape;
    desc.copy_map = Some(ScatterGatherMap::build_nhwc_row_map(1, 1, 1, bytes as u32));
    desc.recompute_checksums();
}

fn add_ddr_region(bundle: &mut Bundle, bytes: usize, kind: u32) -> Result<u64, String> {
    let TailSection::V7Rlc(groups) = &mut bundle.tail else {
        return Err("timing carriers require N40v7".into());
    };
    let end = groups[0]
        .regions
        .iter()
        .filter(|r| (r.npu_addr >> 32) == 8)
        .map(|r| (r.npu_addr + r.size) as usize)
        .max()
        .ok_or("timing carrier has no DDR arena")?;
    let addr = align_up(end, 4096) as u64;
    for group in groups {
        group.regions.push(RlcRegion {
            npu_addr: addr,
            size: bytes as u64,
            kind,
        });
    }
    Ok(addr)
}

/// Keep the real input/large output in program DDR and expose a small runner-facing raw view.
fn timing_io(n40: &mut N40File, input: Vec<u8>) -> Result<Vec<u8>, String> {
    let bundle = &mut n40.bundles[0];
    let dummy = add_ddr_region(bundle, 64, 1)?;
    let tail = match &mut bundle.tail {
        TailSection::V7Rlc(groups) => groups,
        _ => return Err("timing carriers require N40v7".into()),
    };
    for group in tail {
        for region in &mut group.regions {
            if region.npu_addr == bundle.inputs[0].locs[0].npu_addr {
                region.kind = 5;
            }
        }
    }
    bundle.blobs.push(BinBlob::new(
        BlobKind::Weights,
        bundle.inputs[0].locs.clone(),
        input,
    ));
    bundle.inputs[0].locs[0].npu_addr = dummy;
    raw_view(&mut bundle.inputs[0], 64);
    let bytes = bundle.outputs[0]
        .padded_shape
        .iter()
        .map(|&v| v as usize)
        .product::<usize>();
    raw_view(&mut bundle.outputs[0], bytes.min(HOST_LIMIT));

    let mut meta = n40.mma[0].decode_json().map_err(|e| e.to_string())?;
    meta["n40c_sim"]["in_act_bits"] = json!(8);
    meta["n40c_sim"]["out_act_bits"] = json!(8);
    meta["info"]["srcShapeMap"]["input"] = json!([1, 1, 1, 64]);
    meta["info"]["srcShapeMap"]["output"] = json!([1, 1, 1, bytes.min(HOST_LIMIT)]);
    n40.mma[0] = MmaEntry::from_json(0x1fe0, &meta);
    n40.recompute_checksums();
    Ok(pattern(64))
}

fn timing_mac(
    id: &str,
    mode: CharMode,
    widths: Widths,
    shape: (usize, usize),
    count: usize,
    fence: bool,
    side: Option<Partner>,
) -> Carrier {
    timing_mac_opts(id, mode, widths, shape, count, fence, side, false)
}

#[allow(clippy::too_many_arguments)]
fn timing_mac_opts(
    id: &str,
    mode: CharMode,
    widths: Widths,
    (rows, k_tiles): (usize, usize),
    count: usize,
    fence: bool,
    side: Option<Partner>,
    zero_release: bool,
) -> Carrier {
    let (mut n40, input) = timing_gemm(id, mode, widths, (rows, k_tiles))?;
    let partner = if let Some(side) = side {
        let bundle = &mut n40.bundles[0];
        let addr = add_ddr_region(bundle, side.bytes(), 5)?;
        let mut loc = bundle.inputs[0].locs[0];
        loc.npu_addr = addr;
        bundle.blobs.push(BinBlob::new(
            BlobKind::Weights,
            vec![loc],
            pattern(side.bytes()),
        ));
        Some((side, addr))
    } else {
        None
    };
    append_resident_loop(&mut n40, count, fence, partner, zero_release)?;
    let input = timing_io(&mut n40, input)?;
    Ok((n40, input))
}

/// The one-output-tile GEMM behind the C3/C6 MAC carriers, before the resident loop is added.
fn timing_gemm(
    id: &str,
    mode: CharMode,
    widths: Widths,
    (rows, k_tiles): (usize, usize),
) -> Carrier {
    let k = k_tiles * 64;
    let cols = mode.cores() * 64;
    let mut weights = vec![0; cols * k];
    for lane in 0..cols {
        for tile in 0..k_tiles {
            weights[lane * k + tile * 64 + (lane % 64)] = 1;
        }
    }
    let input = encode_input(rows, k, widths.a, |row, col| {
        // Rotating one-hot rows keep VM qualification inexpensive and exercise each K tile.
        if col % 64 == row % 64 {
            (row % 29) as i32 - 14 + (col / 64) as i32
        } else {
            0
        }
    });
    let params = crate::probes_a16::TileParamSpec::uniform(widths.unity_base())
        .encode(0)
        .repeat(mode.cores());
    GemmData {
        rows,
        k,
        cols,
        widths,
        mode,
        weights,
        input,
        params,
    }
    .compile(id)
}

pub(super) fn add_timing_cases(cases: &mut Vec<CharCase>, mode: CharMode) {
    if mode != CharMode::Single {
        for fence in [false, true] {
            add_timing_case(cases, mode, Widths { w: 8, a: 8, o: 8 }, 4, 1, fence);
        }
        return;
    }

    for (index, (w, a, o)) in (0..).zip([8, 4, 2].into_iter().flat_map(|w| {
        [(8, 8), (8, 16), (16, 8), (16, 16)]
            .into_iter()
            .map(move |(a, o)| (w, a, o))
    })) {
        let widths = Widths { w, a, o };
        for fence in [false, true] {
            add_timing_case(cases, mode, widths, 4, 1, fence);
        }
        let (rows, k) = [
            (1, 32),
            (2, 16),
            (8, 8),
            (16, 4),
            (32, 3),
            (64, 2),
            (128, 1),
            (31, 1),
            (33, 1),
            (16, 16),
            (8, 32),
            (4, 2),
        ][index];
        add_timing_case(cases, mode, widths, rows, k, index % 2 == 0);
    }
    for k in [2, 3, 4, 8, 16, 32] {
        add_timing_case(cases, mode, Widths { w: 8, a: 8, o: 8 }, 4, k, true);
    }
    for rows in [31, 32, 33] {
        add_timing_case(cases, mode, Widths { w: 8, a: 8, o: 8 }, rows, 1, true);
    }
}

fn add_timing_case(
    cases: &mut Vec<CharCase>,
    mode: CharMode,
    widths: Widths,
    rows: usize,
    k: usize,
    fence: bool,
) {
    if fence && !super::ALLOW_LOOP_FENCE {
        return;
    }
    let family = if mode == CharMode::Single {
        CharFamily::C3
    } else {
        CharFamily::C7
    };
    let style = if fence { "chained" } else { "independent" };
    cases.push(CharCase::new(
        family,
        format!("{}_{}_m{rows}_kt{k}_{style}", mode.label(), widths.label()),
        mode,
        CHAR_LOOPS,
        json!({"operation": "mac", "weight_bits": widths.w, "in_act_bits": widths.a,
               "out_act_bits": widths.o, "m": rows, "k": k * 64, "k_tiles": k,
               "k_tiles_per_pass": k.div_ceil(2), "even_k_tiles": k.div_ceil(2),
               "odd_k_tiles": k / 2, "output_channels": 64 * mode.cores(),
               "local_cores": mode.cores(), "dependency": style, "mac_out_self_wait": true,
               "reference_passes": 1,
               "output_store_per_iteration": true}),
        move |id, count| timing_mac(id, mode, widths, (rows, k), count, fence, None),
    ));
}

/// Arch-mac grid: seven C3 resident-loop shapes, each at W8, W4 and W2 with the selected
/// activation and output widths. Only the weight bytes, the regs[6] width code and the
/// weight-load length change across widths.
pub(super) fn add_arch_mac_cases(cases: &mut Vec<CharCase>) {
    let shapes = [
        (2, 16, 8, 16),
        (16, 16, 8, 16),
        (64, 2, 8, 16),
        (16, 4, 16, 16),
        (4, 2, 16, 16),
        (31, 1, 16, 16),
        (4, 1, 8, 8),
    ];
    for (rows, k, a, o) in shapes {
        for w in [8, 4, 2] {
            add_arch_case(cases, Widths { w, a, o }, rows, k);
        }
    }
}

fn add_arch_case(cases: &mut Vec<CharCase>, widths: Widths, rows: usize, k: usize) {
    let mode = CharMode::Single;
    cases.push(CharCase::new(
        CharFamily::C3,
        format!("arch_{}_m{rows}_kt{k}", widths.label()),
        mode,
        super::ARCH_LOOPS,
        json!({"operation": "mac", "suite": "arch-mac", "weight_bits": widths.w,
               "in_act_bits": widths.a, "out_act_bits": widths.o, "m": rows, "k": k * 64,
               "k_tiles": k, "k_tiles_per_pass": k.div_ceil(2), "even_k_tiles": k.div_ceil(2),
               "odd_k_tiles": k / 2, "output_channels": 64, "local_cores": 1,
               "dependency": "independent", "mac_out_self_wait": true, "reference_passes": 1,
               "output_store_per_iteration": true}),
        move |id, count| timing_mac(id, mode, widths, (rows, k), count, false, None),
    ));
}

/// Arch-gap MAC grid: resident loops at M = 32 and 64 with 2, 12 and 16 K tiles per pass, A8/O16,
/// at W8, W4 and W2, with r52 = 0 on the replayed passes (`zero_release`).
/// The (2, 16) and (16, 16) arch-mac programs come first as byte-identical anchors.
pub(super) fn add_arch_gap_mac_cases(cases: &mut Vec<CharCase>) {
    for (rows, k) in [(2, 16), (16, 16)] {
        for w in [8, 4, 2] {
            add_arch_case(cases, Widths { w, a: 8, o: 16 }, rows, k);
        }
    }
    for rows in [32, 64] {
        for k in [4, 24, 32] {
            for w in [8, 4, 2] {
                add_arch_gap_case(cases, Widths { w, a: 8, o: 16 }, rows, k);
            }
        }
    }
}

/// Arch-gap O8 shape: M = 64, 32 K tiles (16 per pass), A8/O8 at W8, W4 and W2, r52 = 0 on the
/// replayed passes. Its O16 twin is in the arch-gap MAC grid. The arch-mac (4, 1) O8 W8 program is
/// the anchor.
pub(super) fn add_arch_gap_o8_cases(cases: &mut Vec<CharCase>) {
    add_arch_case(cases, Widths { w: 8, a: 8, o: 8 }, 4, 1);
    for w in [8, 4, 2] {
        add_arch_gap_case(cases, Widths { w, a: 8, o: 8 }, 64, 32);
    }
}

/// Arch-gap MAC loops at M = 8 and 4 with 2 and 8 K tiles per pass, A8/O16, W8/W4/W2, r52 = 0 on
/// the replayed passes (`ARCH_GAP_NEW_GEOMETRIES`); the arch-mac (16, 16) programs come first as
/// byte-identical anchors.
pub(super) fn add_arch_gap_mac_new_cases(cases: &mut Vec<CharCase>) {
    for w in [8, 4, 2] {
        add_arch_case(cases, Widths { w, a: 8, o: 16 }, 16, 16);
    }
    for rows in [8, 4] {
        for k in [4, 16] {
            for w in [8, 4, 2] {
                add_arch_gap_case(cases, Widths { w, a: 8, o: 16 }, rows, k);
                let case = cases.last_mut().expect("case");
                case.params["rule5b_precedent"] = json!("none");
            }
        }
    }
}

fn add_arch_gap_case(cases: &mut Vec<CharCase>, widths: Widths, rows: usize, k: usize) {
    let mode = CharMode::Single;
    cases.push(CharCase::new(
        CharFamily::C3,
        format!("archgap_{}_m{rows}_kt{k}_r52z", widths.label()),
        mode,
        super::ARCH_LOOPS,
        json!({"operation": "mac", "suite": "arch-gap", "weight_bits": widths.w,
               "in_act_bits": widths.a, "out_act_bits": widths.o, "m": rows, "k": k * 64,
               "k_tiles": k, "k_tiles_per_pass": k.div_ceil(2), "even_k_tiles": k.div_ceil(2),
               "odd_k_tiles": k / 2, "output_channels": 64, "local_cores": 1,
               "dependency": "independent", "mac_out_self_wait": true, "reference_passes": 1,
               "output_store_per_iteration": true, "replay_r52": 0}),
        move |id, count| timing_mac_opts(id, mode, widths, (rows, k), count, false, None, true),
    ));
}

pub(super) fn add_overlap_cases(cases: &mut Vec<CharCase>) {
    let mode = CharMode::Single;
    let widths = Widths { w: 8, a: 8, o: 8 };
    for partner in [
        Partner::ActLoad,
        Partner::Store,
        Partner::Vec,
        Partner::WeightLoad,
    ] {
        for fence in [false, true] {
            if fence && !super::ALLOW_LOOP_FENCE {
                continue;
            }
            let dependency = if fence { "fenced" } else { "independent" };
            let label = partner.label();
            cases.push(
                CharCase::new(
                    CharFamily::C6,
                    format!("{label}_mac_{dependency}"),
                    mode,
                    CHAR_LOOPS,
                    json!({"pair": [label, "mac"], "dependency": dependency,
                       "line_bytes": partner.bytes(), "lines": 1, "mac_m": 4, "mac_k": 64,
                       "weight_bits": widths.w, "in_act_bits": widths.a, "out_act_bits": widths.o,
                       "mac_weight_bank": "B0", "mac_output_store_per_iteration": true}),
                    move |id, count| {
                        timing_mac(id, mode, widths, (4, 1), count, fence, Some(partner))
                    },
                )
                .stream(
                    match partner {
                        Partner::Vec => 128,
                        _ => partner.bytes(),
                    } + 256,
                    if matches!(partner, Partner::Store) {
                        128
                    } else {
                        0
                    },
                ),
            );
        }
    }
}

#[cfg(test)]
mod arch_gap_tests {
    use n40c_sim::{Npu40Vm, VmConfig};

    use super::*;

    fn run(n40: &N40File, input: &[u8]) -> Vec<u8> {
        let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
        let mut loaded = vm.load_n40(n40).unwrap();
        let input: Vec<i8> = input.iter().map(|&b| b as i8).collect();
        let result = vm.execute_loaded(&mut loaded, &[&input]).unwrap();
        result.outputs[0].data_i8.iter().map(|&b| b as u8).collect()
    }

    /// The replayed passes with r52 = 0 leave the output of the straight GEMM unchanged.
    #[test]
    fn zero_release_replay_matches_the_straight_gemm() {
        for (rows, k, o) in [(32, 4, 16), (64, 32, 8)] {
            for w in [8, 2] {
                let widths = Widths { w, a: 8, o };
                let mode = CharMode::Single;
                let (mut straight, packed) = timing_gemm("t", mode, widths, (rows, k)).unwrap();
                let input = timing_io(&mut straight, packed).unwrap();
                let expected = run(&straight, &input);
                let (looped, input) =
                    timing_mac_opts("t", mode, widths, (rows, k), 4, false, None, true).unwrap();
                assert_eq!(run(&looped, &input), expected, "m{rows} kt{k} w{w} o{o}");
                assert!(expected.iter().any(|&b| b != 0), "m{rows} kt{k} w{w} o{o}");
            }
        }
    }

    /// Only the r52 immediates of the replayed passes differ from the plain resident loop.
    #[test]
    fn zero_release_changes_only_the_replayed_r52_immediates() {
        let (widths, mode) = (Widths { w: 4, a: 8, o: 16 }, CharMode::Single);
        let words = |zero: bool| {
            let (n40, _) =
                timing_mac_opts("t", mode, widths, (32, 4), 4, false, None, zero).unwrap();
            let blob = n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Instructions)
                .unwrap()
                .clone();
            decode_stream(&blob.data).unwrap()
        };
        let (plain, zero) = (words(false), words(true));
        assert_eq!(plain.len(), zero.len());
        let diffs: Vec<_> = plain.iter().zip(&zero).filter(|(a, b)| a != b).collect();
        assert_eq!(diffs.len(), 2, "one MOVI r52 per replayed pass");
        for (a, b) in diffs {
            assert_eq!((a.major_opcode(), a.hi & 0x3f), (0x20, 52));
            assert_eq!(*b, Instruction::movi(52, 0));
        }
    }
}
