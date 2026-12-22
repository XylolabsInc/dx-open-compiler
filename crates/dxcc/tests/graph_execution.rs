// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Replay the DMA descriptors of aligned graphs against independent
//! host calculations. This exercises aliasing, plane order and K slices
//! that are in bounds even when they refer to the wrong tensor.

use dxcc_command::{Command, decode};
use dxcc_quant::numerics::{InputQuant, linear_int8, r15, t15};
use dxcc_target::m1a::{BANK_BYTES, SRAM_BANKS, compile_linear_batched};
use dxcc_target::m1a_graph::{
    Activation, FfnStage, GraphBuilder, MegaLayer, MegaStage, Projection, Pwl, Pwl32, ShortConv2, ShortConvStage, TwoPlaneFfn, mega,
    mega_until, rmsnorm, shortconv2_until, two_plane_ffn_until,
};
use dxcc_target::{LinearData, LinearSpec, NpuGraph};

fn fp(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
}

fn put(bytes: &mut [u8], i: usize, v: f32) {
    bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}

fn addr(w: u32) -> usize {
    64 * (w as usize - 0x400_0000)
}

fn pwl(c: &Command, x: f32) -> f32 {
    // The rsqrt tables also cover the neighboring exponent intervals.
    // Decode both shifts from the instruction, including their signs.
    let (mut x, mut scale) = (x, 1.);
    if c.get(71) == 1 {
        let [down, right, up, left] = c.get(74).to_le_bytes().map(|v| v as i8 as i32);
        let (dx, dy) = if x < f32::from_bits(c.get(73) << 8) {
            (left, up)
        } else if x >= f32::from_bits(c.get(72) << 8) {
            (right, down)
        } else {
            (0, 0)
        };
        x *= 2f32.powi(dx);
        scale = 2f32.powi(dy);
    }
    let i = (24..39).take_while(|&j| c.f32(j) <= x).count();
    scale * r15(r15(c.f32(39 + i) * x) + c.f32(55 + i))
}

// DX-M1 adds each block of 64 values in a balanced FP24 tree, then the block sums in order.
fn reduce_sum(bytes: &[u8], count: usize) -> f32 {
    let values: Vec<_> = (0..count).map(|i| fp(bytes, i)).collect();
    let block = |v: &[f32]| {
        let mut partial = v.to_vec();
        while partial.len() > 1 {
            partial = partial.chunks(2).map(|p| p.iter().copied().reduce(|a, b| r15(a + b)).unwrap()).collect();
        }
        partial[0]
    };
    values.chunks(64).map(block).reduce(|a, b| r15(a + b)).unwrap()
}

fn run_sram(c: &Command, ram: &mut [u8]) {
    let [src, _, dst, rhs] = c.get(120).to_le_bytes().map(|b| b as usize * BANK_BYTES);
    if c.get(92) == 0x8001_000a {
        let width = (c.get(121) & 0xfff) as usize * 16;
        let rows = c.low(122) as usize;
        assert_eq!(width * rows, c.high(122) as usize * 16);
        for row in 0..rows {
            let v = reduce_sum(&ram[src + 4 * row * width..], width);
            put(&mut ram[dst..], row, v);
        }
        return;
    }
    for i in 0..c.high(85) as usize * 16 {
        let x = fp(&ram[src..], i);
        let a = r15(r15(x * c.f32(17)) + c.f32(18));
        let b = || {
            let index = if c.get(75) != 0 {
                i / c.low(75) as usize
            } else if c.get(87) == 1 {
                i % (c.high(88) as usize * 16)
            } else {
                i
            };
            r15(fp(&ram[rhs..], index) * c.f32(21))
        };
        let value = match c.get(13) {
            0x80 => a,
            0xa0 => r15(a * r15(x * c.f32(21))),
            0x1080 => pwl(c, a),
            0x5080 => r15(pwl(c, a) + b()),
            0x8080 => r15(a * b()),
            op => panic!("unexpected SRAM op {op:#x}"),
        };
        put(&mut ram[dst..], i, value);
    }
}

fn q8(v: f32) -> i8 {
    v.round_ties_even().clamp(-128., 127.) as i8
}

fn run(g: &NpuGraph, x: &[f32]) -> Vec<f32> {
    assert_eq!(4 * x.len(), g.input.size);
    replay(&g.rmap, &g.weight, g.memory[3].size, g.output.size / 4, x)
}

fn replay(rmap: &[u8], weight: &[u8], arena: usize, out_ch: usize, x: &[f32]) -> Vec<f32> {
    let input: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut dram = vec![0xff; arena];
    let mut ram = vec![0xff; SRAM_BANKS * BANK_BYTES];
    let mut scales = vec![f32::NAN; 4096];
    let mut biases = scales.clone();
    for c in decode(rmap).unwrap() {
        let w = |i| c.get(i) as usize;
        // Complete the previous computation's store, including embedded stores.
        for base in [139, 224] {
            let len = c.low(base) as usize * 64;
            for i in 0..(c.high(base) & 0x3fff) as usize {
                let src = addr(c.get(base + 4)) + i * len;
                let dst = 64 * (w(base + 2) + i * w(base + 1));
                dram[dst..dst + len].copy_from_slice(&ram[src..src + len]);
            }
        }
        let src = if c.high(134) & 0x8000 == 0 { &input } else { &dram };
        for i in 0..(c.high(134) & 0x3fff) as usize {
            let len = c.low(134) as usize * 64;
            let start = 64 * (w(136) + i * w(135));
            let dst = addr(c.get(138)) + 64 * i * w(137);
            ram[dst..dst + len].copy_from_slice(&src[start..start + len]);
        }
        if w(126) != 0 {
            let len = w(127) * 64;
            let dst = addr(c.get(129));
            ram[dst..dst + len].copy_from_slice(&dram[w(128) * 64..w(128) * 64 + len]);
        }
        // WEIGHT DMA also runs on standalone prefetches with no ALU flags.
        for base in [130, 215] {
            if w(base) != 0 {
                let len = c.high(base + 1) as usize * 64;
                let start = 64 * w(base + 2);
                let dest = addr(c.get(base + 3));
                ram[dest..dest + len].copy_from_slice(&weight[start..start + len]);
            }
        }
        if w(0) == 0x2020 && w(83) == 0 {
            run_sram(&c, &mut ram);
            continue;
        }
        if w(13) == 0 {
            continue;
        }
        let bank = |word, byte: usize| c.get(word).to_le_bytes()[byte] as usize * BANK_BYTES;
        let dst = bank(120, 2);
        let a = if w(134) != 0 { addr(c.get(138)) } else { bank(120, 0) };
        match w(13) {
            0x60_0088 => {
                let iq = InputQuant::from_constants(c.f32(17), c.f32(18));
                let k = c.high(97) as usize;
                for row in 0..w(96) {
                    for ch in 0..k {
                        let v = iq.quantize(fp(&ram[a..], row * k + ch));
                        ram[dst + (ch / 64 * w(96) + row) * 64 + ch % 64] = v as u8;
                    }
                }
            }
            0x1_0280 => {
                for segment in 0..(w(145) >> 24) / 0x11 {
                    let len = (w(144) & 0x3fff) * 16;
                    for j in 0..len {
                        let offset = segment * (w(145) & 0xfff) * 16 + j;
                        scales[segment * len + j] = fp(weight, 16 * w(146) + offset);
                        biases[segment * len + j] = fp(weight, 16 * w(148) + offset);
                    }
                }
                for pe in [0, 85] {
                    let n = c.low(94 + pe) as usize;
                    if n == 0 {
                        continue;
                    }
                    let weights = bank(120 + pe, 1);
                    let k = c.high(97 + pe) as usize;
                    let rows = w(96 + pe);
                    for row in 0..rows {
                        for ch in 0..n {
                            let mut acc = 0i32;
                            for j in 0..k {
                                let x = ram[a + (j / 64 * rows + row) * 64 + j % 64] as i8;
                                let q = ram[weights + (ch / 64 * k + j) * 64 + ch % 64] as i8;
                                acc += x as i32 * q as i32;
                            }
                            let idx = w(107 + pe) * 32 + ch;
                            let value = r15(r15(t15(scales[idx]) * r15(acc as f32)) + t15(biases[idx]));
                            put(&mut ram[bank(120 + pe, 2)..], row * n + ch, value);
                        }
                    }
                }
            }
            0x60_1088 => {
                assert_eq!(w(126), 0);
                for i in 0..c.low(94) as usize {
                    ram[dst + i] = q8(pwl(&c, fp(&ram[a..], i))) as u8;
                }
            }
            0x60_6088 | 0x60_a088 => {
                // Hardware applies w17 to bank(120, 0) (src = w129) and w21 to bank(120, 3) (rhs = w138).
                let src_bank = bank(120, 0);
                let rhs_bank = bank(120, 3);
                let s_src = c.f32(17);
                let s_rhs = c.f32(21);
                let off = c.f32(19);
                for i in 0..c.low(94) as usize {
                    let xs = r15(t15(fp(&ram[src_bank..], i)) * s_src);
                    let xr = r15(t15(fp(&ram[rhs_bank..], i)) * s_rhs);
                    let v = if w(13) == 0x60_6088 { r15(xs + xr) } else { r15(xs * xr) };
                    ram[dst + i] = q8(r15(v + off)) as u8;
                }
            }
            0x80 if w(0) == 0x2008 => {
                for i in 0..c.low(94) as usize {
                    let v = (ram[a + i] as i8) as f32 * c.f32(17) + c.f32(18);
                    put(&mut ram[dst..], i, v);
                }
            }
            _ => {
                let src_bank = bank(120, 0);
                let rhs_bank = if c.get(120).to_le_bytes()[3] != 0x3f { bank(120, 3) } else { 0 };
                for i in 0..w(114) * 16 {
                    let x = t15(fp(&ram[src_bank..], i));
                    let y = || t15(fp(&ram[rhs_bank..], i));
                    let v = match w(13) {
                        0x80 => r15(x * c.f32(17)),
                        0x1080 => pwl(&c, x),
                        0x6080 => r15(r15(x * c.f32(17)) + r15(y() * c.f32(21))),
                        0xa080 => r15(r15(x * c.f32(17)) * r15(y() * c.f32(21))),
                        op => panic!("unexpected op {op:#x}"),
                    };
                    put(&mut ram[dst..], i, v);
                }
            }
        }
    }
    (0..out_ch).map(|i| fp(&dram, i)).collect()
}

#[path = "graph_execution/decoder_cli.rs"]
mod decoder_cli;

#[test]
fn pwl32_replays_every_segment_and_breakpoint_in_place() {
    let table = Pwl32 {
        breaks: std::array::from_fn(|i| i as f32 - 15.),
        slope: std::array::from_fn(|i| (i + 1) as f32 / 8.),
        icpt: std::array::from_fn(|i| (31 - i) as f32),
    };
    let x: Vec<_> = (0..64).map(|i| i as f32 / 2. - 16.).collect();
    let mut g = GraphBuilder::new(64);
    let out = g.output();
    g.input_scaled(64, 1., out).unwrap();
    table.emit(&mut g, out, out).unwrap();
    let y = run(&g.finish().unwrap(), &x);
    for i in 0..64 {
        assert_eq!(y[i], table.slope[i / 2] * x[i] + table.icpt[i / 2]);
    }
}

#[test]
fn grouped_and_shared_k_splits_keep_pixel_order_and_apply_bias_once() {
    let (k, n) = (448, 192);
    let q: Vec<_> = (0..n * k).map(|i| ((i * 17 + i / k) % 11) as i8 - 5).collect();
    let b: Vec<_> = (0..n).map(|i| i as f32 / 16.).collect();
    let s: Vec<_> = (0..n).map(|i| (i % 3 + 1) as f32 / 4.).collect();
    for px in [1, 2] {
        let input: Vec<_> = (0..px * k).map(|i| (i % 13) as f32 - 6.).collect();
        for grouped in [false, true] {
            let mut g = GraphBuilder::new(px * n);
            let x = g.alloc_i8(px * k).unwrap();
            g.input_pixels(k, px, 1., 0., x).unwrap();
            if grouped {
                g.linear_ksplit_grouped(x, px, &q, &[&s, &vec![0.5; n], &vec![2.; n]], &b, g.output()).unwrap();
            } else {
                g.linear_ksplit(x, px, &q, &s, &b, g.output(), 3).unwrap();
            }
            let graph = g.finish().unwrap();
            let y = run(&graph, &input);
            for row in 0..px {
                for ch in 0..n {
                    let mut want = b[ch];
                    for j in 0..k {
                        let scale = if !grouped || j < 192 {
                            s[ch]
                        } else if j < 320 {
                            0.5
                        } else {
                            2.
                        };
                        want += input[row * k + j] * q[ch * k + j] as f32 * scale;
                    }
                    assert_eq!(y[row * n + ch], want);
                }
            }
        }
    }
}

#[test]
fn batched_strided_conversion_and_stationary_weights_match_individual_rows() {
    let (k, n, seq) = (7680, 128, 128);
    let q: Vec<_> = (0..k * n).map(|i| ((i * 17 + i / k) % 5) as i8 - 2).collect();
    let x: Vec<_> = (0..k * seq).map(|i| (i % 19) as f32 - 9.).collect();
    let data = LinearData { q: &q, scale: &vec![0.25; n], bias: &vec![1.; n], inv: 1., off: -1. };
    let g = compile_linear_batched(LinearSpec { k, n, flat_input: false }, seq, &data).unwrap();
    let y = run(&g, &x);
    for (row, output) in x.chunks_exact(k).zip(y.chunks_exact(n)) {
        let qx: Vec<_> = row.iter().map(|&v| q8(v - 1.)).collect();
        assert_eq!(output, linear_int8(&qx, &q, n, data.scale, data.bias));
    }
}

#[test]
fn uneven_pe_tiles_keep_each_channels_scale_and_bias() {
    // Uneven halves with a scale reload, an idle final PE1, and a split
    // whose short K groups would otherwise mix wide and ordinary tiles.
    for (k, n, seq, chunks) in [(1024, 8384, 1, 1), (7680, 192, 3, 1), (256, 8256, 2, 2)] {
        let q: Vec<_> = (0..k * n).map(|i| ((i / k + i * 7) % 9) as i8 - 4).collect();
        let x: Vec<_> = (0..seq * k).map(|i| (i % 7) as f32 - 3.).collect();
        let s: Vec<_> = (0..n).map(|i| (i % 5 + 1) as f32 / 8.).collect();
        let b: Vec<_> = (0..n).map(|i| (i % 257) as f32 / 16.).collect();
        let spec = LinearSpec { k, n, flat_input: false };
        let data = LinearData { q: &q, scale: &s, bias: &b, inv: 1., off: 0. };
        let g = if chunks == 1 {
            compile_linear_batched(spec, seq, &data).unwrap()
        } else {
            let mut builder = GraphBuilder::new(seq * n);
            let input = builder.alloc_i8(seq * k).unwrap();
            builder.input_pixels(k, seq, 1., 0., input).unwrap();
            builder.linear_ksplit(input, seq, &q, &s, &b, builder.output(), chunks).unwrap();
            builder.finish().unwrap()
        };
        let y = run(&g, &x);
        for (row, output) in x.chunks_exact(k).zip(y.chunks_exact(n)) {
            let qx: Vec<_> = row.iter().copied().map(q8).collect();
            let want = linear_int8(&qx, &q, n, &s, &b);
            for (i, (&actual, expected)) in output.iter().zip(want).enumerate() {
                assert_eq!(actual, expected, "K={k} N={n} row {i}");
            }
        }
    }
}

fn interleave(rows: &[Vec<i8>]) -> Vec<f32> {
    let mut out = Vec::new();
    for i in (0..rows[0].len()).step_by(64) {
        for row in rows {
            out.extend(row[i..i + 64].iter().map(|&v| v as f32));
        }
    }
    out
}

#[test]
fn every_ffn_stage_matches_live_values_for_all_input_modes() {
    use FfnStage::*;
    // Dyadic coefficients make the split sums and bias correction exactly
    // representable, so the test isolates data layout and lifetime errors.
    let (d, f) = (128, 320);
    let mut q13 = vec![0; 2 * f * d];
    let mut q2 = vec![0; d * f];
    for i in 0..2 * f {
        q13[i * d + (i * 13 + 7) % d] = 1;
        q13[i * d + (i * 5 + 3) % d] = -1;
    }
    for i in 0..d {
        for group in [0, 128, 256] {
            q2[i * f + group + (i * 7 + group / 64) % 64] = 1;
        }
    }
    let (k, inv) = (8., 2.);
    let mut silu = Pwl::linear(1.);
    silu.slope[..8].fill(0.);
    let b13: Vec<_> = (0..2 * f).map(|i| if i < f { 1.125 } else { -2.25 }).collect();
    let b2 = vec![1.125; d];
    let x: Vec<_> = (0..d).map(|i| ((i % 31) as f32 - 15.) / 8.).collect();
    let split = |xs: &[f32]| {
        let high: Vec<_> = xs.iter().copied().map(q8).collect();
        let low = xs.iter().zip(&high).map(|(&v, &h)| q8(k * (v - h as f32))).collect();
        vec![high, low]
    };
    let combine = |pair: &[f32], n: usize| {
        if pair.len() == n {
            return pair.to_vec();
        }
        (0..n).map(|i| pair[i] + pair[n + i] / k).collect::<Vec<_>>()
    };
    for (device, one) in [(false, false), (true, false), (false, true)] {
        let m = TwoPlaneFfn {
            d,
            f,
            k,
            inv_x: inv,
            off_x: -0.5,
            q13: &q13,
            s13: &vec![0.5; 2 * f],
            b13: Some(&b13),
            q2: &q2,
            s2: &vec![0.25; d],
            b2: Some(&b2),
            silu: &silu,
            device_split: device,
            one_plane_in: one,
            one_plane_down: false,
            down_k_split: 3,
            wbits: [8, 8],
            compact_ops: true,
        };
        let planes = if one {
            vec![x.iter().map(|&v| q8(inv * v + m.off_x)).collect()]
        } else {
            split(&x.iter().map(|v| inv * v).collect::<Vec<_>>())
        };
        let host = if one || device { x.clone() } else { planes.iter().flatten().map(|&v| v as f32 / inv).collect() };
        let effective: Vec<_> = b13.iter().map(|&v| if one { v } else { v / 1.125 }).collect();
        let raw: Vec<_> = planes.iter().flat_map(|row| linear_int8(row, &q13, 2 * f, m.s13, &effective)).collect();
        let gu = combine(&raw, 2 * f);
        let sg: Vec<_> = gu[..f].iter().map(|v| v.max(0.)).collect();
        let product: Vec<_> = sg.iter().zip(&gu[f..]).map(|(v, u)| v * u).collect();
        let down_input = split(&product);
        let down: Vec<_> = down_input.iter().flat_map(|row| linear_int8(row, &q2, d, m.s2, &vec![1.; d])).collect();
        let y = combine(&down, d);
        for (stage, want) in [
            (XPlanes, interleave(&planes)),
            (GateUp, raw),
            (Combined, gu),
            (Silu, sg),
            (Product, product),
            (Planes, interleave(&down_input)),
            (Down, down),
            (Out, y),
        ] {
            let graph = two_plane_ffn_until(&m, stage).unwrap();
            assert_eq!(run(&graph, &host), want, "{stage:?} device={device} one={one}");
            if stage == Out {
                let commands = decode(&graph.rmap).unwrap();
                let high: Vec<_> = commands.iter().filter(|c| c.get(13) == 0x60_1088 && c.f32(39) == 1.).collect();
                assert_eq!(high.len(), if device { 4 } else { 2 });
                for pair in high.as_chunks::<2>().0 {
                    assert_eq!(pair[0].get(136), pair[1].get(136));
                    assert_eq!(pair[0].get(126), 0);
                    assert_eq!(pair[0].get(120), 0x3f01_3f00);
                    assert_eq!(&pair[0].words[13..=70], &high[0].words[13..=70]);
                    for i in -260..=260 {
                        let product = r15(i as f32 / 2.);
                        assert_eq!(q8(pwl(pair[0], product)), q8(product));
                    }
                }
                assert!(commands.iter().all(|c| c.get(13) != 0x60_a088));
                let w2 = 2 * f * (d + 8);
                assert_eq!(fp(&graph.weight, 2 * f), if one { 1.125 } else { 1. });
                assert_eq!(fp(&graph.weight[w2..], d), 1.);
                for i in [1, 2] {
                    assert_eq!(fp(&graph.weight[w2 + i * d * (128 + 8)..], d), 0.);
                }
            }
        }
        assert!(two_plane_ffn_until(&TwoPlaneFfn { device_split: true, one_plane_in: true, one_plane_down: false, ..m }, Out).is_err());
        assert!(two_plane_ffn_until(&TwoPlaneFfn { b13: Some(&[1.]), ..m }, Out).is_err());
        assert!(two_plane_ffn_until(&TwoPlaneFfn { b2: Some(&[1.]), ..m }, Out).is_err());
    }
}

fn norm_fp32(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(gamma).map(|(v, g)| v / rms * g).collect()
}

fn close(label: &str, actual: &[f32], want: &[f32], max_error: f64) {
    assert_eq!(actual.len(), want.len());
    let cos = dxcc::cosine(actual, want);
    let err = dxcc::rel_rms(actual, want);
    eprintln!("{label} cosine={cos:.10} rel_rms={err:.9}");
    assert!(cos > 0.9995 && err < max_error, "{label}: cosine {cos}, relative RMS error {err}");
}

fn precise(label: &str, actual: &[f32], want: &[f32]) {
    close(label, actual, want, 0.014);
    assert!(dxcc::cosine(actual, want) >= 0.9999, "{label}");
}

#[test]
fn native_rmsnorm_matches_fp32_over_widths_and_exponent_ranges() {
    // 4,032 is the widest row: its length in units has to fit 8 bits, which this replay does not check.
    for d in [64, 896, 1024, 1536, 2048, 3072, 4032] {
        let gamma: Vec<_> = (0..d).map(|i| (i % 37) as f32 / 11. - 0.75).collect();
        let eps = 1e-6;
        let g = rmsnorm(&gamma, eps).unwrap();
        assert_eq!((g.commands, g.memory[3].size), (15, 4 * d));
        assert_eq!(g.weight, gamma.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let cmds = decode(&g.rmap).unwrap();
        let u = (d / 16) as u32;
        assert_eq!(cmds[4].get(121), (4 << 24) | (u << 12) | u);
        assert_eq!(cmds[4].get(122), (u << 16) | 1);
        assert_eq!(cmds[12].get(75), (1 << 24) | (u << 16) | d as u32);
        for amplitude in [0.00001, 0.125, 1., 4., 1024., 65536.] {
            // A nonzero mean distinguishes RMSNorm from LayerNorm.
            let x: Vec<_> = (0..d).map(|i| ((i * 37 % 101) as f32 / 50. - 0.38) * amplitude).collect();
            close(&format!("D={d} amplitude={amplitude}"), &run(&g, &x), &norm_fp32(&x, &gamma, eps), 0.001);
        }
        assert_eq!(run(&g, &vec![0.; d]), vec![0.; d]);
    }
}

#[test]
fn constant_vectors_and_flat_slices_have_independent_offsets() {
    let mut g = GraphBuilder::new(192);
    let (y, z) = (g.output().slice(0, 128), g.output().slice(128, 64));
    let q = g.alloc_i8(64).unwrap();
    g.set_total_input(192).unwrap();
    assert!(g.input_copy_slice(5, 128, 1., y).is_err());
    assert!(g.input_flat_slice(9, 64, 1., 0., q).is_err());
    g.input_copy_slice(0, 128, -0.5, y).unwrap();
    let v: Vec<_> = (0..128).map(|i| (i % 9) as f32 - 3.).collect();
    g.mul_const_vec(y, &v, y).unwrap();
    g.input_flat_slice(8, 64, 2., -1., q).unwrap();
    g.dequant(q, 1., 0., z).unwrap();
    g.mul_const_vec(z, &v[64..], z).unwrap();
    let x: Vec<_> = (0..192).map(|i| i as f32 / 4. - 10.).collect();
    let mut want: Vec<_> = x.iter().zip(&v).map(|(a, b)| -0.5 * a * b).collect();
    want.extend(x[128..].iter().zip(&v[64..]).map(|(a, b)| q8(2. * a - 1.) as f32 * b));
    let graph = g.finish().unwrap();
    assert_eq!(run(&graph, &x), want);
    let mut commands = decode(&graph.rmap).unwrap();
    let load = commands.iter_mut().find(|c| c.get(136) == 8 && c.high(134) == 0x4001).unwrap();
    load.set(136, 9);
    load.seal();
    let regions = dxcc_target::m1a_check::Regions { input: 768, output: graph.memory[3].size as u64, weight: 768 };
    assert!(dxcc_target::m1a_check::check(&commands, &regions).iter().any(|e| e.contains("outside INPUT")));
}

// The reference multiplies FP32 activations by the original row-major
// weights. It never splits planes, packs weights, rounds or applies a PWL.
struct Dense {
    q: Vec<i8>,
    s: Vec<f32>,
    b: Vec<f32>,
    inv: f32,
}

impl Dense {
    fn new(rng: &mut dxcc::Lcg, input: usize, output: usize, inv: f32) -> Self {
        let q = (0..input * output).map(|_| (15. * rng.uniform()) as i8 - 7).collect();
        let s = (0..output).map(|_| (0.15 + 0.1 * rng.uniform() as f32) / (inv * (input as f32).sqrt())).collect();
        let b = (0..output).map(|_| (rng.uniform() as f32 - 0.5) * 0.3).collect();
        Self { q, s, b, inv }
    }

    fn projection(&self, off: f32) -> Projection<'_> {
        Projection { q: &self.q, s: &self.s, b: Some(&self.b), inv: self.inv, off }
    }

    fn reference(&self, x: &[f32], off: f32) -> Vec<f32> {
        self.q
            .chunks_exact(x.len())
            .enumerate()
            .map(|(i, row)| {
                let dot: f32 = row.iter().zip(x).map(|(&w, v)| w as f32 * (v * self.inv + off)).sum();
                dot * self.s[i] + self.b[i]
            })
            .collect()
    }
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

fn silu_table() -> Pwl {
    let mut p = Pwl::linear(1.);
    p.breaks = [-4., -2.8, -2., -1.4, -0.95, -0.6, -0.3, 0., 0.3, 0.6, 0.95, 1.4, 2., 2.8, 4.];
    p.slope[0] = 0.;
    for (i, pair) in p.breaks.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        p.slope[i + 1] = (silu(b) - silu(a)) / (b - a);
        p.icpt[i + 1] = silu(a) - a * p.slope[i + 1];
    }
    p
}

#[test]
fn mega_replays_every_stage_with_and_without_next_qkv() {
    use MegaStage::*;
    let (d, f, q, n) = (128, 448, 192, 320);
    let mut rng = dxcc::Lcg::new(42);
    let o = Dense::new(&mut rng, q, d, 80.);
    let mut gate_up = Dense::new(&mut rng, d, 2 * f, 32.);
    let mut down = Dense::new(&mut rng, f, d, 1.);
    // Up and down scales carry opposite factors for the product grid.
    for s in &mut gate_up.s[f..] {
        *s *= 16.;
    }
    for s in &mut down.s {
        *s /= 16.;
    }
    let next = Dense::new(&mut rng, d, n, 24.);
    let post: Vec<_> = (0..d).map(|_| 0.5 + rng.uniform() as f32).collect();
    let gamma: Vec<_> = (0..d).map(|_| 1.35 - rng.uniform() as f32).collect();
    let input: Vec<_> = (0..q + d).map(|_| 2. * rng.uniform() as f32 - 1.).collect();
    let table = silu_table();
    let eps = 1e-5;
    for (has_o, one) in [(true, false), (true, true), (false, false)] {
        let off = if one { -3. } else { 0. };
        let host = if has_o { &input[..] } else { &input[q..] };
        let proj = o.reference(&input[..q], off);
        let h1: Vec<_> = (0..d).map(|i| input[q + i] + if has_o { proj[i] } else { 0. }).collect();
        let n1 = norm_fp32(&h1, &post, eps);
        let gu = gate_up.reference(&n1, 0.);
        let p: Vec<_> = (0..f).map(|i| silu(gu[i]) * gu[f + i]).collect();
        assert!(p.iter().all(|v| v.abs() < 127.));
        let ffn_out = down.reference(&p, 0.);
        let h2: Vec<_> = (0..d).map(|i| h1[i] + ffn_out[i]).collect();
        let n2 = norm_fp32(&h2, &gamma, eps);
        let qkv = next.reference(&n2, 0.);
        for one_norm in [false, true] {
            for intermediate in [true, false] {
                let m = MegaLayer {
                    o_proj: has_o.then(|| o.projection(off)),
                    one_plane_in: one,
                    one_plane_norm: one_norm,
                    post_op_norm_gamma: None,
                    eps,
                    post_norm_gamma: &post,
                    post_ffn_norm_gamma: None,
                    qkv_next: intermediate.then(|| (gamma.as_slice(), next.projection(0.))),
                    final_norm_gamma: (!intermediate).then_some(&gamma),
                    fast_rsqrt: false,
                    fuse_add_rms: false,
                    ffn: TwoPlaneFfn {
                        d,
                        f,
                        k: 256.,
                        inv_x: gate_up.inv,
                        off_x: 0.,
                        q13: &gate_up.q,
                        s13: &gate_up.s,
                        b13: Some(&gate_up.b),
                        q2: &down.q,
                        s2: &down.s,
                        b2: Some(&down.b),
                        down_k_split: 3,
                        silu: &table,
                        device_split: true,
                        one_plane_in: false,
                        one_plane_down: false,
                        wbits: [8, 8],
                        compact_ops: false,
                    },
                };
                let tol = if one_norm { 0.05 } else { 0.025 };
                let mut residual = Vec::new();
                for (stage, want) in [(O, &proj), (H1, &h1), (N1, &n1), (Ffn, &ffn_out), (H2, &h2), (N2, &n2)] {
                    if stage == O && !has_o {
                        assert!(mega_until(&m, stage).is_err());
                        continue;
                    }
                    let graph = mega_until(&m, stage).unwrap();
                    let y = run(&graph, host);
                    close(&format!("mega {stage:?} one={one} norm1p={one_norm} intermediate={intermediate}"), &y, want, tol);
                    if stage == H2 {
                        residual = y;
                    }
                }
                let graph = mega_until(&m, Out).unwrap();
                let y = run(&graph, host);
                if intermediate {
                    close("next QKV", &y[..n], &qkv, tol);
                    close("packed residual", &y[n..], &h2, tol);
                    assert_eq!(y[n..], residual);
                } else {
                    close("final normalization", &y, &n2, tol);
                    let raw = mega(&MegaLayer { final_norm_gamma: None, ..m }).unwrap();
                    let y = run(&raw, host);
                    assert_eq!(y, residual);
                    precise("raw h2", &y, &h2);
                }
            }
        }
    }
}

#[test]
fn shortconv_replays_every_stage_and_exports_the_exact_ring_update() {
    use ShortConvStage::*;
    let d = 192;
    let mut rng = dxcc::Lcg::new(59);
    let input = Dense::new(&mut rng, d, 3 * d, 96.);
    let output = Dense::new(&mut rng, d, d, 32.);
    let kernel: Vec<_> = (0..d).map(|i| if i % 5 == 0 { 0. } else { rng.uniform() as f32 * 2. - 1. }).collect();
    let x: Vec<_> = (0..2 * d).map(|_| 2. * rng.uniform() as f32 - 1.).collect();
    for one in [false, true] {
        let off = if one { 2. } else { 0. };
        let m = ShortConv2 { in_proj: input.projection(off), out_proj: output.projection(0.), k_last: &kernel, k: 256., one_plane_in: one };
        let bcx = input.reference(&x[..d], off);
        let bx: Vec<_> = (0..d).map(|i| bcx[i] * bcx[2 * d + i]).collect();
        let conv: Vec<_> = (0..d).map(|i| x[d + i] + kernel[i] * bx[i]).collect();
        let y: Vec<_> = (0..d).map(|i| bcx[d + i] * conv[i]).collect();
        let out = output.reference(&y, 0.);
        let mut ring = Vec::new();
        for (stage, want) in [(In, &bcx), (Bx, &bx), (Conv, &conv), (Y, &y)] {
            let graph = shortconv2_until(&m, stage).unwrap();
            let actual = run(&graph, &x);
            close(&format!("shortconv2 {stage:?} one={one}"), &actual, want, 0.02);
            if stage == Conv {
                for i in (0..d).step_by(5) {
                    assert_eq!(actual[i], t15(x[d + i]));
                }
            }
            if stage == Bx {
                ring = actual;
            }
        }
        let graph = shortconv2_until(&m, Out).unwrap();
        let packed = run(&graph, &x);
        close("shortconv2 projection", &packed[..d], &out, 0.02);
        close("shortconv2 ring", &packed[d..], &bx, 0.02);
        assert_eq!(packed[d..], ring);
    }
}

#[test]
fn prefill_ffn_matches_decode_ffn2_row_for_row() {
    let (d, f, seq) = (128, 256, 5);
    let mut rng = dxcc::Lcg::new(101);
    let w13 = Dense::new(&mut rng, d, 2 * f, 48.);
    let w2 = Dense::new(&mut rng, f, d, 16.);
    let silu = Pwl::linear(0.5);
    let x: Vec<f32> = (0..seq * d).map(|_| 2. * rng.uniform() as f32 - 1.).collect();
    let m = TwoPlaneFfn {
        d,
        f,
        k: 256.,
        inv_x: w13.inv,
        off_x: 0.,
        q13: &w13.q,
        s13: &w13.s,
        b13: Some(&w13.b),
        q2: &w2.q,
        s2: &w2.s,
        b2: Some(&w2.b),
        down_k_split: 2,
        silu: &silu,
        device_split: false,
        one_plane_in: true,
        one_plane_down: false,
        wbits: [8, 8],
        compact_ops: false,
    };
    let dec = dxcc_target::m1a_graph::two_plane_ffn(&m).unwrap();
    let pf2 = dxcc_target::m1a_graph::prefill_ffn(&m, seq, true).unwrap();
    let pf1 = dxcc_target::m1a_graph::prefill_ffn(&m, seq, false).unwrap();
    let y2 = run(&pf2, &x);
    let y1 = run(&pf1, &x);
    for r in 0..seq {
        let want = run(&dec, &x[r * d..(r + 1) * d]);
        // Two-plane prefill FFN must match single-token decode two_plane_ffn BIT-EXACTLY!
        assert_eq!(&y2[r * d..(r + 1) * d], &want[..], "2p prefill FFN row {r} mismatch");
        let row1 = &y1[r * d..(r + 1) * d];
        let dot: f64 = row1.iter().zip(&want).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
        let n1: f64 = row1.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
        let n2: f64 = want.iter().map(|&b| f64::from(b).powi(2)).sum::<f64>().sqrt();
        assert!(dot / (n1 * n2) > 0.995, "1p prefill FFN row {r} cosine too low");
    }
}

#[test]
fn mega_head_and_lfm_chain_head_match_reference() {
    use dxcc_target::m1a_graph::{ChainAttnPost, ChainConvBlock, LfmChain, lfm_chain_head, mega_head};
    // 1. mega_head with vocab=65600 > 65472 (exercises linear_wide multi-chunk sharding with odd chunk 32832)
    let (d, f, vocab) = (512, 1024, 65600);
    let mut rng = dxcc::Lcg::new(77);
    let o_proj = Dense::new(&mut rng, d, d, 32.);
    let w13 = Dense::new(&mut rng, d, 2 * f, 48.);
    let w2 = Dense::new(&mut rng, f, d, 16.);
    let head = Dense::new(&mut rng, d, vocab, 40.);
    let silu = Pwl::linear(0.5);
    let post_g: Vec<f32> = (0..d).map(|_| 0.75 + 0.5 * rng.uniform() as f32).collect();
    let head_g: Vec<f32> = (0..d).map(|_| 0.75 + 0.5 * rng.uniform() as f32).collect();
    let mk_ffn = || TwoPlaneFfn {
        d,
        f,
        k: 256.,
        inv_x: w13.inv,
        off_x: 0.,
        q13: &w13.q,
        s13: &w13.s,
        b13: Some(&w13.b),
        q2: &w2.q,
        s2: &w2.s,
        b2: Some(&w2.b),
        down_k_split: 1,
        silu: &silu,
        device_split: true,
        one_plane_in: false,
        one_plane_down: true,
        wbits: [8, 8],
        compact_ops: false,
    };
    let m = MegaLayer {
        o_proj: Some(o_proj.projection(0.)),
        one_plane_in: true,
        one_plane_norm: true,
        post_op_norm_gamma: None,
        post_norm_gamma: &post_g,
        ffn: mk_ffn(),
        post_ffn_norm_gamma: None,
        eps: 1e-5,
        qkv_next: None,
        final_norm_gamma: Some(&head_g),
        fast_rsqrt: false,
        fuse_add_rms: false,
    };
    let host: Vec<f32> = (0..2 * d).map(|_| 2. * rng.uniform() as f32 - 1.).collect();
    let g_ref = mega(&m).unwrap();
    let norm_out = run(&g_ref, &host);
    let logits_ref = head.reference(&norm_out, 0.);
    let g_fused = mega_head(&m, &head_g, head.projection(0.)).unwrap();
    assert_eq!(g_fused.output.shape_encoded, [1, vocab]);
    let logits_fused = run(&g_fused, &host);
    close("mega_head 65600-vocab", &logits_fused, &logits_ref, 0.03);

    // 2. lfm_chain_head with leading_attn + 1 conv + fused head (logits + bit-exact ShortConv ring update)
    let (dc, fc, vc) = (128, 256, 256);
    let oc = Dense::new(&mut rng, dc, dc, 32.);
    let w13c = Dense::new(&mut rng, dc, 2 * fc, 48.);
    let w2c = Dense::new(&mut rng, fc, dc, 16.);
    let head_s = Dense::new(&mut rng, dc, vc, 40.);
    let in_p = Dense::new(&mut rng, dc, 3 * dc, 48.);
    let out_p = Dense::new(&mut rng, dc, dc, 32.);
    let post_gc: Vec<f32> = (0..dc).map(|_| 0.75 + 0.5 * rng.uniform() as f32).collect();
    let head_gc: Vec<f32> = (0..dc).map(|_| 0.75 + 0.5 * rng.uniform() as f32).collect();
    let kl: Vec<f32> = (0..dc).map(|_| rng.uniform() as f32 - 0.5).collect();
    let mk_ffnc = || TwoPlaneFfn {
        d: dc,
        f: fc,
        k: 256.,
        inv_x: w13c.inv,
        off_x: 0.,
        q13: &w13c.q,
        s13: &w13c.s,
        b13: Some(&w13c.b),
        q2: &w2c.q,
        s2: &w2c.s,
        b2: Some(&w2c.b),
        down_k_split: 1,
        silu: &silu,
        device_split: true,
        one_plane_in: false,
        one_plane_down: true,
        wbits: [8, 8],
        compact_ops: false,
    };
    let conv_blk = ChainConvBlock {
        in_norm_gamma: &post_gc,
        in_proj: in_p.projection(0.),
        k_last: &kl,
        out_proj: out_p.projection(0.),
        post_op_norm_gamma: None,
        post_norm_gamma: &post_gc,
        ffn: mk_ffnc(),
        post_ffn_norm_gamma: None,
        one_plane_in: true,
        one_plane_norm: true,
    };
    let chain = LfmChain {
        d: dc,
        eps: 1e-5,
        leading_attn: Some(ChainAttnPost {
            o_proj: oc.projection(0.),
            post_op_norm_gamma: None,
            post_norm_gamma: &post_gc,
            ffn: mk_ffnc(),
            post_ffn_norm_gamma: None,
            one_plane_in: true,
            one_plane_norm: true,
        }),
        convs: std::slice::from_ref(&conv_blk),
        next_proj: None,
        final_norm_gamma: Some(&head_gc),
        fast_rsqrt: false,
    };
    let x_ch: Vec<f32> = (0..3 * dc).map(|_| 2. * rng.uniform() as f32 - 1.).collect();
    let g_ch_ref = dxcc_target::m1a_graph::lfm_chain(&chain).unwrap();
    let y_ch_ref = run(&g_ch_ref, &x_ch);
    let ch_logits_ref = head_s.reference(&y_ch_ref[..dc], 0.);
    let g_ch_fused = lfm_chain_head(&chain, &head_gc, head_s.projection(0.)).unwrap();
    assert_eq!(g_ch_fused.output.shape_encoded, [1, vc + dc]);
    let y_ch_fused = run(&g_ch_fused, &x_ch);
    close("lfm_chain_head logits", &y_ch_fused[..vc], &ch_logits_ref, 0.03);
    assert_eq!(&y_ch_fused[vc..vc + dc], &y_ch_ref[dc..2 * dc]);
}

#[test]
fn fast_rsqrt_and_fuse_add_rms_match_reference_in_replay() {
    let mut rng = dxcc::Lcg::new(131);
    let d = 128;
    let gamma: Vec<f32> = (0..d).map(|_| 0.75 + 0.5 * rng.uniform() as f32).collect();
    let x: Vec<f32> = (0..d).map(|_| 2. * rng.uniform() as f32 - 1.).collect();
    let want = norm_fp32(&x, &gamma, 1e-5);
    let g_fast = dxcc_target::m1a_graph::rmsnorm_with_options(&gamma, 1e-5, true).unwrap();
    let y_fast = run(&g_fast, &x);
    close("rmsnorm fast_rsqrt", &y_fast, &want, 1e-3);

    // Check fused residual add + RMSNorm + INT8 quant path on MegaLayer.
    let (f, q, n) = (256, 128, 192);
    let o = Dense::new(&mut rng, q, d, 48.);
    let w13 = Dense::new(&mut rng, d, 2 * f, 32.);
    let w2 = Dense::new(&mut rng, f, d, 16.);
    let next = Dense::new(&mut rng, d, n, 24.);
    let silu = Pwl::linear(0.5);
    let m_base = MegaLayer {
        o_proj: Some(o.projection(0.)),
        one_plane_in: true,
        one_plane_norm: true,
        post_op_norm_gamma: None,
        post_norm_gamma: &gamma,
        ffn: TwoPlaneFfn {
            d,
            f,
            k: 256.,
            inv_x: w13.inv,
            off_x: 0.,
            q13: &w13.q,
            s13: &w13.s,
            b13: Some(&w13.b),
            q2: &w2.q,
            s2: &w2.s,
            b2: Some(&w2.b),
            down_k_split: 1,
            silu: &silu,
            device_split: true,
            one_plane_in: false,
            one_plane_down: false,
            wbits: [8, 8],
            compact_ops: false,
        },
        post_ffn_norm_gamma: None,
        eps: 1e-5,
        qkv_next: Some((&gamma, next.projection(0.))),
        final_norm_gamma: None,
        fast_rsqrt: false,
        fuse_add_rms: false,
    };
    let host: Vec<f32> = (0..q + d).map(|_| 2. * rng.uniform() as f32 - 1.).collect();
    let mut m = m_base;
    let y_std = run(&mega(&m).unwrap(), &host);
    m.fuse_add_rms = true;
    let y_fused = run(&mega(&m).unwrap(), &host);
    close("mega fuse_add_rms vs unfused", &y_fused, &y_std, 1e-3);
    m.fast_rsqrt = true;
    let y_both = run(&mega(&m).unwrap(), &host);
    close("mega fast_rsqrt+fuse_add_rms vs unfused", &y_both, &y_std, 5e-3);
}
