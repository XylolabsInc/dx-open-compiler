// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Independent integer reference for compiled USB NPU stick Single kernels.
//!
//! `npu40u_matrix 8|4 [--smoke | --order]`. With NPU40U_MATRIX_DIR set, every compiled file is
//! kept there for the startup audit.

use n40c_container::{BlobKind, N40File, TargetProfile};
use n40c_isa::npu40u::NPU40U_DDR_BASE;
use n40c_sim::{Npu40Vm, VmConfig, validate_container};
use n40c_target::npu40u_kernel::{Geometry, Npu40uKernel};

const EDGES: [usize; 6] = [63, 64, 65, 127, 128, 129];
const ROWS: [usize; 5] = [1, 2, 31, 32, 33];

fn weight(index: usize, bits: u8) -> i8 {
    if bits == 4 {
        ((index * 37 + index / 63 + 2) % 16) as i8 - 8
    } else {
        ((index * 191 + index / 61 + 7) % 256) as i16 as i8
    }
}

fn input_sample(index: usize, bits: u8, seed: usize) -> i16 {
    if bits == 8 {
        ((index * 29 + index / 17 + seed) % 256) as u8 as i8 as i16
    } else {
        (((index * 88_519 + index / 13 + seed * 3157) % 65_280) as i32 - 32_768) as i16
    }
}

fn reference(
    case: &Case,
    x: &[i16],
    w: &[i8],
    bias: &[i32],
    input_bits: u8,
    output_bits: u8,
    shift: u8,
) -> Vec<u8> {
    let rows = case.m;
    let tiles = case.n.div_ceil(64);
    let output_bytes = usize::from(output_bits / 8);
    let mut out = vec![0; rows * tiles * 64 * output_bytes];
    let taps = if case.conv { 9 } else { 1 };
    let reduction = case.k * taps;

    for row in 0..rows {
        for channel in 0..case.n {
            let mut acc = 0i64;
            let mut partial = 0i64;
            for j in 0..reduction {
                let sample = if case.conv {
                    let y = (j % 9) / 3;
                    let x_position = (row + (j % 3)).wrapping_sub(1);
                    if x_position >= rows {
                        0
                    } else {
                        x[(y * rows + x_position) * case.k + j / 9]
                    }
                } else {
                    x[row * case.k + j]
                };
                let sample = if input_bits == 16 {
                    sample.clamp(-32_768, 32_639)
                } else {
                    sample
                };
                partial += i64::from(sample) * i64::from(w[channel * reduction + j]);
                if (j + 1) % 64 == 0 || j + 1 == reduction {
                    acc = (acc + partial).clamp(-(1 << 29), (1 << 29) - 1);
                    partial = 0;
                }
            }
            let half = if shift == 0 { 0 } else { 1i64 << (shift - 1) };
            let scaled = (acc + i64::from(bias[channel]) + half) >> shift;
            let dst = ((channel / 64) * rows * output_bytes + row) * 64 + channel % 64;
            if output_bits == 8 {
                out[dst] = scaled.clamp(-128, 127) as i8 as u8;
            } else {
                let scaled = scaled.clamp(-32_768, 32_639);
                let high = (scaled + 128).div_euclid(256);
                let low = scaled - high * 256;
                out[dst] = high as i8 as u8;
                out[dst + rows * 64] = low as i8 as u8;
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct Case {
    k: usize,
    n: usize,
    m: usize,
    conv: bool,
    edge: bool,
    /// Weights that saturate the accumulator and then take away from it, so that the result
    /// depends on the order of the K tiles.
    order: bool,
}

/// K tiles that `order` needs: enough to saturate, then a tail of mixed signs.
const TAIL: usize = 96;
fn order_tiles(input_bits: u8, weight_bits: u8) -> usize {
    if input_bits == 8 {
        // Below the limit of A8, where the order can't matter but the pairing still does.
        return TAIL - 1;
    }
    let (x, w) = extremes(input_bits, weight_bits);
    (1usize << 29).div_ceil(64 * x as usize * w as usize) + 3 + TAIL
}

fn extremes(input_bits: u8, weight_bits: u8) -> (i16, i8) {
    (
        if input_bits == 16 { 32_639 } else { 127 },
        if weight_bits == 8 { 127 } else { 7 },
    )
}

fn witness(
    case: Case,
    weight_bits: u8,
    input_bits: u8,
    output_bits: u8,
) -> Result<(usize, usize), String> {
    let label = format!("{case:?} W{weight_bits} A{input_bits} O{output_bits}");
    let fail = |e: &dyn std::fmt::Display| format!("{label}: {e}");
    let Case {
        k,
        n,
        m,
        conv,
        edge,
        order,
    } = case;
    let taps = if conv { 9 } else { 1 };
    let saturation = edge && input_bits == 16 && k >= 33 * 64 && weight_bits == 8;
    let w: Vec<i8> = (0..k * n * taps)
        .map(|i| {
            if order {
                let tile = i % k / 64;
                let head = tile + TAIL < k / 64;
                let up = head || (tile * 7 + tile / 5) % 3 == 0;
                let (_, w) = extremes(input_bits, weight_bits);
                if up { w } else { -w }
            } else if saturation {
                if i % k < 30 * 64 { 127 } else { -128 }
            } else {
                weight(i, weight_bits)
            }
        })
        .collect();
    let bias: Vec<i32> = (0..n).map(|i| (i % 7) as i32 - 3).collect();
    let shift = if order {
        if output_bits == 8 { 22 } else { 15 }
    } else if n == 63 && m == 1 {
        // The smallest shift, where nothing is rounded.
        0
    } else if input_bits == 16 && output_bits == 8 {
        15
    } else if input_bits == 16 || output_bits == 8 {
        8
    } else {
        2
    };
    let spec = Npu40uKernel {
        geometry: if conv {
            Geometry::Conv2d {
                input_hw: [3, m as u32],
                input_channels: k as u32,
                output_channels: n as u32,
                kernel_hw: [3, 3],
                stride: [1, 1],
                padding: [0, 1],
                dilation: [1, 1],
            }
        } else {
            Geometry::Linear {
                rows: m as u32,
                k: k as u32,
                n: n as u32,
            }
        },
        weight_bits,
        input_bits,
        output_bits,
        right_shift: shift,
        bias: bias.clone(),
    };
    let file = spec.compile(&w).map_err(|e| fail(&e))?;
    let raw = file.to_bytes();
    if let Some(dir) = std::env::var_os("NPU40U_MATRIX_DIR") {
        let kind = if conv { "conv" } else { "linear" };
        let name = format!("{kind}-w{weight_bits}a{input_bits}o{output_bits}-k{k}-n{n}-m{m}.n40");
        std::fs::write(std::path::Path::new(&dir).join(name), &raw).map_err(|e| fail(&e))?;
    }
    let parsed = N40File::parse(&raw).map_err(|e| fail(&e))?;
    assert_eq!(parsed.to_bytes(), raw, "{label}");
    let validation = validate_container(&parsed);
    if let Some(error) = validation.errors().next() {
        return Err(format!("{label}: {} {}", error.location, error.message));
    }
    let pages = parsed.bundles[0]
        .blobs
        .iter()
        .find(|blob| blob.kind == BlobKind::Instructions)
        .unwrap()
        .data
        .len()
        .div_ceil(4096);
    let mut checked = 0;
    let deltas: &[u64] = if edge { &[0, 0x20_0000] } else { &[0x10_0000] };
    for &delta in deltas {
        let mut vm = Npu40Vm::new(VmConfig {
            relocate_ddr_base: Some(NPU40U_DDR_BASE + delta),
            ..VmConfig::for_target(TargetProfile::Npu40uRbUsb)
        })
        .map_err(|e| fail(&e))?;
        let mut program = vm.load_n40(&parsed).map_err(|e| fail(&e))?;
        for seed in 0..(if edge { 2 } else { 1 }) {
            let input_count = m * k * if conv { 3 } else { 1 };
            let x: Vec<i16> = (0..input_count)
                .map(|i| {
                    if order {
                        // Rows and tiles differ a little, so a swap of either shows as well.
                        extremes(input_bits, weight_bits).0 - (i / k % 3 + i % k / 64 % 5) as i16
                    } else if saturation {
                        32_639
                    } else {
                        input_sample(i, input_bits, seed)
                    }
                })
                .collect();
            let raw_x: Vec<u8> = if input_bits == 8 {
                x.iter().map(|&value| value as u8).collect()
            } else {
                x.iter().flat_map(|value| value.to_le_bytes()).collect()
            };
            let packed = spec.pack_input(&raw_x).map_err(|e| fail(&e))?;
            vm.execute_loaded(&mut program, &[&packed])
                .map_err(|e| fail(&e))?;
            let expected = reference(&case, &x, &w, &bias, input_bits, output_bits, shift);
            let mut got = vec![0; expected.len()];
            vm.ddr
                .read_host(program.outputs[0].1, &mut got)
                .map_err(|e| fail(&e))?;
            if let Some((at, (&a, &b))) = got
                .iter()
                .zip(&expected)
                .enumerate()
                .find(|item| item.1.0 != item.1.1)
            {
                return Err(format!(
                    "{label}: byte {at}: actual {a}, expected {b} (delta={delta:#x}, call={seed})"
                ));
            }
            checked += expected.len();
        }
    }
    Ok((checked, pages))
}

/// Row counts around each change of the K tiles per pass, up to the largest one.
fn order_matrix(bits: u8) -> Result<(), String> {
    let mut failed = 0;
    let k = 1 << (23 - bits);
    let unproven = Npu40uKernel {
        geometry: Geometry::Linear { rows: 1, k, n: 1 },
        weight_bits: bits,
        input_bits: 8,
        output_bits: 8,
        right_shift: 8,
        bias: vec![],
    };
    if unproven.compile(&vec![0; k as usize]).is_ok() {
        failed += 1;
        println!("MISMATCH W{bits} A8 K {k} can pass the 30-bit limit and was accepted");
    }
    for (a, o) in [(8, 8), (8, 16), (16, 8), (16, 16)] {
        let k = order_tiles(a, bits) * 64;
        let largest = 131_072 / (64 * usize::from(a.max(o) / 8));
        for m in [1, 32, 33, 64, 65, 128, 129, largest] {
            if m * k * usize::from(a / 8) > 256 << 20 {
                println!("W{bits} A{a} O{o} rows {m}: not run, input over 256 MiB");
                continue;
            }
            let case = Case {
                k,
                n: 1,
                m,
                conv: false,
                edge: false,
                order: true,
            };
            match witness(case, bits, a, o) {
                Ok((bytes, _)) => println!(
                    "W{bits} A{a} O{o} rows {m}, {} K tiles: {bytes} output bytes matched",
                    k / 64
                ),
                Err(err) => {
                    failed += 1;
                    println!("MISMATCH {err}");
                }
            }
        }
    }
    match failed {
        0 => Ok(()),
        n => Err(format!("{n} row counts give another tile order")),
    }
}

fn main() -> Result<(), String> {
    let bits: u8 = std::env::args()
        .nth(1)
        .ok_or("need W8 or W4 as 8 or 4")?
        .parse()
        .map_err(|_| "need W8 or W4 as 8 or 4")?;
    if !matches!(bits, 4 | 8) {
        return Err("need W8 or W4 as 8 or 4".into());
    }
    if std::env::args().any(|arg| arg == "--order") {
        return order_matrix(bits);
    }
    let smoke = std::env::args().any(|arg| arg == "--smoke");
    let (ks, ns, rows): (&[usize], &[usize], &[usize]) = if smoke {
        (&[63, 65], &[63, 129], &[1, 2])
    } else {
        (&EDGES, &EDGES, &ROWS)
    };

    for conv in [false, true] {
        for (a, o) in [(8, 8), (8, 16), (16, 8), (16, 16)] {
            let mut cases = 0;
            let mut bytes = 0;
            for &k in ks {
                for &n in ns {
                    for &m in rows {
                        bytes += witness(
                            Case {
                                k,
                                n,
                                m,
                                conv,
                                edge: false,
                                order: false,
                            },
                            bits,
                            a,
                            o,
                        )?
                        .0;
                        cases += 1;
                    }
                }
            }
            println!("W{bits} A{a} O{o} conv={conv}: {cases} cases, {bytes} output bytes matched");
        }
    }
    if !smoke {
        let (large_k, _) = witness(
            Case {
                k: 33 * 64,
                n: 65,
                m: 33,
                conv: false,
                edge: true,
                order: false,
            },
            bits,
            16,
            16,
        )?;
        let (large_n, pages) = witness(
            Case {
                k: 33 * 64,
                n: 129 * 64,
                m: 1,
                conv: false,
                edge: true,
                order: false,
            },
            bits,
            8,
            8,
        )?;
        assert!(pages > 1, "large witness did not span multiple IMEM pages");
        println!(
            "W{bits} edge: 33 K tiles, 129 output tiles, {pages} IMEM pages, {} bytes matched at two bases, cold and warm",
            large_k + large_n
        );
    }
    Ok(())
}
