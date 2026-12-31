// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! GEMMs over a grid of core modes, widths, row counts and K, exercising replayed MAC geometries.
//!
//! Three output tiles per local core give a program the first, middle and last replay of its shape,
//! covering the replay geometry of that shape at any larger output width. A W6 program runs a W4
//! and a W2 plane over twice its K, so it covers both widths there.

use n40c_container::{BlobKind, N40File, RlcGroup, TailSection};
use n40c_isa::{Instruction, decode_stream, encode_stream};
use n40c_quant::{NPU40_W6_A16_CODE_MAX, decode_post_mac_params, encode_a16_s8s8_lane};
use n40c_sim::{requant_post_mac, requant_post_mac_o16};
use serde_json::json;

use super::mac::{Widths, encode_input};
use super::{CharCase, CharFamily, CharMode};
use crate::gemm::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedGemmKnobs, batched_super_chunk_lim,
    compile_npu40_gemm, compile_npu40_gemm_batched, pack_batched_activations_planar_tile_major,
};

/// One phase of the replay grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayGrid {
    /// Global8 decode rows at W8 and W6, MAC K up to 16,384.
    Decode,
    /// Global8 M = 64 and 128 at W8 and W6, over the K range that replays its input.
    Batched,
    /// Shapes of existing model packs in alternate modes or at A8.
    Served,
    /// Global8 decode rows with a MAC K above 16,384, whose K progress passes 255.
    Long,
    /// Additional shapes from legacy model packs.
    Unchecked,
    /// Global8 decode rows at input widths of further models, W8, W4 and W6.
    Widths,
    /// Global8 M = 64 and 128 at further model widths.
    Rows,
    /// Like `Widths`, with a MAC K above 16,384.
    Wide,
    /// `Single` decode rows over 3 to 24 output tiles, for the fixed time of small programs.
    Ladder,
    /// Batched programs that load their input in chunks over one activation slot, limited by the
    /// weight load. Do the loads wait for the MAC pass that still reads the slot? Each shape comes
    /// first with one input chunk repeated over K, where an early load changes nothing.
    Reload,
    /// The strictest shape of `Reload` in `Global4`, and in `Global8` with the input of a pass
    /// loaded before its weights, so that no `0x70` word lies between a pass and the next input
    /// load.
    ReloadGlobal,
}

struct Shape {
    mode: CharMode,
    /// Weight bits, then activation bits (input and output alike).
    bits: (u8, u8),
    rows: usize,
    k: usize,
    /// Output tiles per local core.
    tiles: usize,
    /// Repeat the input of the first K chunk over all chunks.
    same_chunks: bool,
    /// Move the input load in front of the weight load where a pass has both.
    input_first: bool,
}

impl ReplayGrid {
    pub const ALL: [Self; 11] = [
        Self::Decode,
        Self::Batched,
        Self::Served,
        Self::Long,
        Self::Unchecked,
        Self::Widths,
        Self::Rows,
        Self::Wide,
        Self::Ladder,
        Self::Reload,
        Self::ReloadGlobal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Batched => "batched",
            Self::Served => "served",
            Self::Long => "long",
            Self::Unchecked => "unchecked",
            Self::Widths => "widths",
            Self::Rows => "rows",
            Self::Wide => "wide",
            Self::Ladder => "ladder",
            Self::Reload => "reload",
            Self::ReloadGlobal => "reload-global",
        }
    }

    fn shapes(self) -> Vec<Shape> {
        use CharMode::{Global4, Global8, Single};
        if self == Self::Ladder {
            let ks = [(8, 256), (8, 2048), (8, 4096), (4, 256), (4, 2048)];
            return ks
                .into_iter()
                .flat_map(|(bits, k)| {
                    [3, 4, 6, 12, 24].map(|tiles| Shape {
                        mode: Single,
                        bits: (bits, 16),
                        rows: 1,
                        k,
                        tiles,
                        same_chunks: false,
                        input_first: false,
                    })
                })
                .collect();
        }
        if self == Self::Reload {
            return [Single, Global8]
                .into_iter()
                .flat_map(|mode| [(mode, 16, 12_288, 1), (mode, 64, 2112, 2)])
                .flat_map(|(mode, rows, k, tiles)| {
                    [true, false].map(|same_chunks| Shape {
                        mode,
                        bits: (8, 16),
                        rows,
                        k,
                        tiles,
                        same_chunks,
                        input_first: false,
                    })
                })
                .collect();
        }
        if self == Self::ReloadGlobal {
            return [Global4, Global8]
                .into_iter()
                .flat_map(|mode| {
                    [true, false].map(|same_chunks| Shape {
                        mode,
                        bits: (8, 16),
                        rows: 64,
                        k: 2112,
                        tiles: 2,
                        same_chunks,
                        input_first: mode == Global8,
                    })
                })
                .collect();
        }
        let mut shapes = Vec::new();
        let mut add = |mode, bits, rows, ks: &[usize]| {
            shapes.extend(ks.iter().map(|&k| Shape {
                mode,
                bits,
                rows,
                k,
                tiles: 3,
                same_chunks: false,
                input_first: false,
            }));
        };
        match self {
            Self::Decode => {
                add(
                    Global8,
                    (8, 16),
                    1,
                    &[
                        384, 512, 640, 896, 1152, 1280, 1792, 2304, 3584, 4608, 5120, 5376, 6912,
                        7168, 8960, 10_752, 11_008, 11_264, 12_800, 13_440, 13_824, 16_384,
                    ],
                );
                add(
                    Global8,
                    (6, 16),
                    1,
                    &[
                        384, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 2304, 3584, 3840, 4096,
                        4608, 5376, 6912, 7168,
                    ],
                );
            }
            Self::Batched => {
                add(
                    Global8,
                    (8, 16),
                    64,
                    &[384, 512, 640, 896, 1024, 1152, 1280, 1792],
                );
                add(Global8, (6, 16), 64, &[256, 384, 512, 640, 768, 896]);
                add(Global8, (8, 16), 128, &[256, 384, 512, 640, 896]);
                add(Global8, (6, 16), 128, &[256, 384, 512]);
            }
            Self::Served => {
                add(Single, (4, 16), 1, &[2048, 2560]);
                add(Single, (8, 16), 1, &[2560, 8192, 9728]);
                add(Single, (8, 16), 32, &[1536]);
                add(Single, (8, 16), 64, &[256, 1536]);
                add(Single, (8, 8), 1, &[2048, 6144]);
                add(Global4, (8, 16), 1, &[256, 1536, 4096]);
                add(Global4, (8, 16), 32, &[256, 1536, 4096]);
                add(Global4, (8, 16), 64, &[256, 1536]);
                add(Global8, (8, 8), 64, &[768, 3072]);
            }
            Self::Long => {
                add(
                    Global8,
                    (6, 16),
                    1,
                    &[8960, 9728, 11_008, 12_288, 14_336, 16_384],
                );
                add(
                    Global8,
                    (8, 16),
                    1,
                    &[18_944, 21_504, 24_576, 28_672, 32_768],
                );
            }
            Self::Unchecked => {
                add(Single, (8, 8), 1, &[1536, 3840, 10_240, 15_360]);
                add(Single, (4, 8), 1, &[1536, 2048, 2560]);
                add(Single, (8, 16), 1, &[10_240]);
                add(Global8, (8, 8), 1, &[640, 1024, 1536, 3840, 4096, 6912]);
                add(Global8, (8, 8), 64, &[640, 1024, 1536, 3840, 4096]);
            }
            Self::Widths => {
                add(
                    Global8,
                    (8, 16),
                    1,
                    &[
                        704, 2112, 2816, 2880, 3136, 4352, 4480, 4864, 5632, 12_544, 13_696, 15_680,
                    ],
                );
                add(
                    Global8,
                    (4, 16),
                    1,
                    &[
                        704, 1152, 2112, 2304, 2816, 2880, 3072, 3136, 4480, 4864, 5632, 6656,
                        12_288, 12_544, 13_696, 14_336, 15_680,
                    ],
                );
                add(Global8, (6, 16), 1, &[2816, 3072, 4480, 4864, 5632, 6656]);
            }
            Self::Rows => {
                add(Global8, (8, 16), 64, &[576, 704, 960, 1856, 1920]);
                add(Global8, (6, 16), 64, &[1024]);
                add(Global8, (8, 16), 128, &[576, 704, 960]);
            }
            Self::Wide => {
                add(Global8, (8, 16), 1, &[17_408, 17_920, 25_600]);
                add(Global8, (4, 16), 1, &[17_408, 17_920, 19_968]);
                add(Global8, (6, 16), 1, &[9216, 12_544, 13_696, 17_920, 19_968]);
            }
            Self::Ladder | Self::Reload | Self::ReloadGlobal => unreachable!("returned above"),
        }
        shapes
    }
}

fn lcg(seed: &mut u64) -> i32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) as i32
}

/// How far the loads over an activation slot may run ahead of the MAC passes that read it. The even
/// tiles of a K chunk go to one slot and the odd ones to another, once per output tile.
#[derive(Clone, Copy, Debug)]
enum EarlyLoad {
    /// The next load, in the slot of the even tiles, of the odd tiles or both.
    Next([bool; 2]),
    /// The next load, only after the last pass of an output tile (the replay's order at K = 2,112).
    NextOutputTile,
    /// Two loads per pass, the replay's order at K = 12,288.
    Twice,
    /// All loads finish before the first pass.
    All,
}

impl EarlyLoad {
    const ALL: [Self; 6] = [
        Self::Next([true, false]),
        Self::Next([false, true]),
        Self::Next([true, true]),
        Self::NextOutputTile,
        Self::Twice,
        Self::All,
    ];

    /// For each output tile of a core, the input tile read in place of each input tile.
    fn sources(self, k_tiles: usize, chunk: usize, tiles: usize) -> Vec<Vec<usize>> {
        let mut sources = vec![(0..k_tiles).collect::<Vec<_>>(); tiles];
        for parity in 0..2 {
            let mut loads = Vec::new();
            for tile in 0..tiles {
                for start in (0..k_tiles).step_by(chunk) {
                    let end = (start + chunk).min(k_tiles);
                    let load: Vec<usize> = (start..end).skip(parity).step_by(2).collect();
                    if !load.is_empty() {
                        loads.push((tile, load));
                    }
                }
            }
            let last = loads.len() - 1;
            for (i, (tile, load)) in loads.iter().enumerate() {
                let newest = match self {
                    Self::Next(slots) => i + usize::from(slots[parity]),
                    Self::NextOutputTile => {
                        i + usize::from(loads.get(i + 1).is_some_and(|(next, _)| next != tile))
                    }
                    Self::Twice => 2 * i + 1,
                    Self::All => last,
                }
                .min(last);
                for (place, &own) in load.iter().enumerate() {
                    // A short load leaves the rest of the slot as it was.
                    let read = loads[i..=newest]
                        .iter()
                        .rev()
                        .find_map(|(_, l)| l.get(place));
                    sources[*tile][own] = *read.expect("the pass's own load");
                }
            }
        }
        sources
    }
}

/// In every local stream, move each input load that follows a weight load in front of that load.
/// The words stay the same; only their order changes.
fn load_input_first(n40: &mut N40File) -> Result<(), String> {
    let bundle = &mut n40.bundles[0];
    let TailSection::V7Rlc(groups) = &mut bundle.tail else {
        return Err("a batched program with @RLC groups is expected".into());
    };
    let mut moved = 0;
    for blob in &mut bundle.blobs {
        if blob.kind != BlobKind::Instructions {
            continue;
        }
        let words = decode_stream(&blob.data).map_err(|e| e.to_string())?;
        let op = |i: usize| words[i].hi >> 24;
        let is_dma = |i: usize, unit: u32| {
            words[i].hi >> 21 == ((0x0c << 3) | unit) && words[i].lo & 0x0001_0000 == 0
        };
        let scalar = |i: usize| matches!(op(i), 0x20 | 0x24 | 0x2e | 0x48);
        let mut order: Vec<usize> = (0..words.len()).collect();
        for i in 1..words.len() - 1 {
            // Dependency, weight load, 0x70, dependency, sync.
            if !is_dma(i, 1) || op(i + 1) != 0x70 {
                continue;
            }
            let start = (0..i - 1).rev().find(|&j| !scalar(j)).ok_or("start")? + 1;
            // The step of the weight source register behind the sync belongs to the weight load.
            let middle = i + 4 + usize::from(op(i + 4) == 0x48);
            // Region, scalars, dependency, input load, region, dependency, sync.
            let load = (middle..words.len())
                .find(|&j| !scalar(j) && !matches!(op(j), 0x04 | 0x08))
                .ok_or("load")?;
            if !is_dma(load, 0) || op(load + 3) != 0x0c {
                return Err(format!("no input load after the weight load at word {i}"));
            }
            order[start..load + 4].rotate_left(middle - start);
            moved += 1;
        }
        let sorted: Vec<Instruction> = order.iter().map(|&old| words[old]).collect();
        blob.data = encode_stream(&sorted);
        let own = |g: &&mut RlcGroup| {
            g.target_blobs
                .iter()
                .any(|t| t.blob_addr == blob.locs[0].npu_addr)
        };
        for patch in groups.iter_mut().filter(own).flat_map(|g| &mut g.patches) {
            for sites in [
                &mut patch.movi_sites,
                &mut patch.dma_load_sites,
                &mut patch.dma_store_sites,
            ] {
                for site in sites {
                    let new = order.iter().position(|&old| old == *site as usize);
                    *site = new.ok_or("a patch outside the stream")? as u32;
                }
            }
        }
    }
    if moved == 0 {
        return Err("no input load follows a weight load".into());
    }
    n40.recompute_checksums();
    Ok(())
}

/// `reloads` adds the outputs of early loads (`EarlyLoad::ALL`) as alternatives.
fn case(shape: Shape, reloads: bool) -> CharCase {
    let Shape {
        mode,
        bits: (w_bits, act),
        rows,
        k,
        tiles,
        same_chunks,
        input_first,
    } = shape;
    let outputs = 64 * tiles * mode.cores();
    let widths = Widths {
        w: w_bits,
        a: act,
        o: act,
    };
    let mut name = format!("grid_{}_{}_m{rows}_k{k}", mode.label(), widths.label());
    if tiles != 3 {
        name += &format!("_t{tiles}");
    }
    if same_chunks {
        name += "_same";
    }
    if input_first {
        name += "_input1st";
    }
    let mut params = json!({
        "suite": "replay-grid",
        "operation": "gemm",
        "weight_bits": w_bits,
        "in_act_bits": act,
        "out_act_bits": act,
        "m": rows,
        "k": k,
        "output_channels": outputs,
    });
    if same_chunks {
        params["input"] = json!("first K chunk repeated");
    }
    if input_first {
        params["order"] = json!("input before the weights of a pass");
    }
    CharCase::with_predictions(CharFamily::C3, name, mode, &[1], params, move |id, _| {
        let mut seed = (k * 4096 + rows * 16 + mode.cores()) as u64 * 32 + u64::from(w_bits);
        // Every code of the width, the lowest W4 and W6 plane codes included.
        let (low, high) = match w_bits {
            4 => (-8, 7),
            6 => (-34, 29),
            _ => (-127, 127),
        };
        let weights: Vec<i8> = (0..outputs * k)
            .map(|_| (low + lcg(&mut seed) % (high - low + 1)) as i8)
            .collect();
        let peak = match (w_bits, act) {
            (6, _) => NPU40_W6_A16_CODE_MAX,
            (_, 16) => 16_000,
            _ => 127,
        };
        let mut values: Vec<i32> = (0..rows * k)
            .map(|_| lcg(&mut seed) % (2 * peak + 1) - peak)
            .collect();
        let knobs = Npu40GemmIsaKnobs::default().with_act_bits(act, act);
        let limit = batched_super_chunk_lim(
            rows as u32,
            knobs.in_tile_bytes(),
            knobs.max_k_tiles_per_super_chunk,
        ) as usize;
        if same_chunks {
            for row in values.chunks_exact_mut(k) {
                for i in 64 * limit..k {
                    row[i] = row[i % (64 * limit)];
                }
            }
        }
        // Four sigma of the accumulator lands near the output rails.
        let sigma = |span: i32| span as f32 / 12f32.sqrt();
        let rms = (k as f32).sqrt() * sigma(high - low + 1) * sigma(2 * peak + 1);
        let rail = if act == 16 { 32_000.0 } else { 127.0 };
        let out_scales: Vec<f32> = (0..outputs)
            .map(|o| 4.0 * rms / rail * (1.0 + (o % 7) as f32 / 16.0))
            .collect();
        let spec = Npu40GemmSpec {
            name: id,
            m: rows,
            k,
            n: outputs,
            bits: w_bits,
            w_q: &weights,
            w_scales: &vec![1.0; outputs],
            bias: None,
            in_scale: 1.0,
            out_scale: out_scales[0],
            out_scales: Some(&out_scales),
            core_mode: mode.core_mode(),
            n40_version: 7,
            knobs,
        };
        // The W4 plane reads 4q and the W2 plane q, one after the other along K.
        let mac_k = if w_bits == 6 { 2 * k } else { k };
        let raw = encode_input(rows, mac_k, act, |r, i| {
            values[r * k + i % k] * if mac_k > k && i < k { 4 } else { 1 }
        });
        let (n40, input) = if rows == 1 {
            (compile_npu40_gemm(&spec).map_err(|e| e.to_string())?, raw)
        } else {
            let mut n40 = compile_npu40_gemm_batched(&spec, &BatchedGemmKnobs::default())
                .map_err(|e| e.to_string())?;
            if input_first {
                load_input_first(&mut n40)?;
            }
            let input = pack_batched_activations_planar_tile_major(
                &raw,
                rows,
                mac_k / 64,
                act == 16,
                limit,
            );
            (n40, input)
        };
        let records = n40.bundles[0]
            .blobs
            .iter()
            .find(|b| b.kind == n40c_container::BlobKind::Params)
            .ok_or("missing FF44")?;
        let post = decode_post_mac_params(&records.data, outputs);
        // One [rows x 64] plane per output tile, or two for O16.
        let output = |sources: Option<&[Vec<usize>]>| {
            let mut bytes = Vec::with_capacity(rows * outputs * usize::from(act / 8));
            for tile in 0..outputs / 64 {
                let mut low_plane = Vec::new();
                for row in values.chunks_exact(k) {
                    for o in tile * 64..(tile + 1) * 64 {
                        let dot: i64 = weights[o * k..(o + 1) * k]
                            .as_chunks::<64>()
                            .0
                            .iter()
                            .enumerate()
                            .map(|(kt, w)| {
                                let from = sources.map_or(kt, |s| s[tile % tiles][kt]);
                                w.iter()
                                    .zip(&row[64 * from..])
                                    .map(|(&w, &x)| i64::from(w) * i64::from(x))
                                    .sum::<i64>()
                            })
                            .sum();
                        let acc = dot + i64::from(post[o].bias_i24);
                        if act == 16 {
                            let (h, l) = encode_a16_s8s8_lane(requant_post_mac_o16(acc, post[o]));
                            bytes.push(h as u8);
                            low_plane.push(l as u8);
                        } else {
                            bytes.push(requant_post_mac(acc, post[o]) as u8);
                        }
                    }
                }
                bytes.extend(low_plane);
            }
            bytes
        };
        let mut predictions = vec![output(None)];
        if reloads {
            predictions.extend(
                EarlyLoad::ALL.map(|early| output(Some(&early.sources(k / 64, limit, tiles)))),
            );
        }
        Ok((n40, input, predictions))
    })
}

/// The programs of one grid phase.
pub fn generate_replay_grid_probe_suite(grid: ReplayGrid) -> Vec<CharCase> {
    let reloads = matches!(grid, ReplayGrid::Reload | ReplayGrid::ReloadGlobal);
    grid.shapes()
        .into_iter()
        .map(|s| case(s, reloads))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every phase's generated programs pass structural container validation.
    #[test]
    fn grid_programs_pass_validation() {
        for (grid, programs) in ReplayGrid::ALL
            .into_iter()
            .zip([39, 22, 20, 11, 19, 35, 9, 11, 25, 8, 4])
        {
            let cases = generate_replay_grid_probe_suite(grid);
            assert_eq!(cases.len(), programs, "{grid:?}");
            // Compiling the widest programs takes long, so take the first of each phase.
            let probe = cases[0].build(1).unwrap();
            let report = n40c_sim::validate_container(&probe.n40);
            assert!(
                report.is_ok(),
                "{}: {:?}",
                probe.id,
                report.findings
            );
        }
    }

    /// The reload programs load over a slot that a MAC pass has read, and every early load shows
    /// in the output unless all chunks hold the same input.
    #[test]
    fn reload_programs_separate_early_loads() {
        let grids = [ReplayGrid::Reload, ReplayGrid::ReloadGlobal];
        for case in grids.into_iter().flat_map(generate_replay_grid_probe_suite) {
            let probe = case.build(1).unwrap();
            assert!(
                n40c_sim::validate_container(&probe.n40)
                    .errors()
                    .next()
                    .is_none()
            );
            let [right, early @ ..] = probe.predictions.as_slice() else {
                panic!("no prediction")
            };
            assert_eq!(early.len(), EarlyLoad::ALL.len());
            if probe.id.contains("_same") {
                assert!(early.iter().all(|e| e == right), "{}", probe.id);
            } else {
                assert!(early.iter().any(|e| e != right), "{}", probe.id);
            }
        }
        // K = 2112: 32 tiles, then one that shares the slot of the even tiles.
        let next = EarlyLoad::Next([true, true]).sources(33, 32, 2);
        assert_eq!(
            (next[0][0], next[0][2], next[0][1], next[0][32]),
            (32, 2, 1, 0)
        );
        assert_eq!((next[1][0], next[1][32]), (32, 32));
        let tail = EarlyLoad::NextOutputTile.sources(33, 32, 2);
        assert_eq!(
            (tail[0][0], tail[0][32], tail[1][0], tail[1][32]),
            (0, 0, 0, 32)
        );
        // K = 12,288: the passes read chunks 1, 3 and then always the last one, 5.
        let twice = EarlyLoad::Twice.sources(192, 32, 1);
        let chunks: Vec<_> = (0..6).map(|c| twice[0][32 * c] / 32).collect();
        assert_eq!(chunks, [1, 3, 5, 5, 5, 5]);
    }
}
