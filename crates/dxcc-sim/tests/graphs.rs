// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

mod support;

use dxcc_command::Command;
use dxcc_container::{Dxnn, Kind};
use dxcc_emit::Profile;
use dxcc_sim::{Error, Graph};
use dxcc_target::m1a::M1a;
use dxcc_target::m1a_check::{Regions, check};
use dxcc_target::{ConvData, ConvSpec, MemRegion, NpuGraph, Target, m1a_conv};

use support::probes;

const RMAP: &[&str] = &["compiled_data", "M1A_4K", "npu_0", "rmap"];
const WEIGHT: &[&str] = &["compiled_data", "M1A_4K", "npu_0", "weight"];
const META: &[&str] = &["compiled_data", "M1A_4K", "npu_0", "rmap_info"];

fn compiler_issues(file: &Dxnn) -> Vec<String> {
    let cmds = dxcc_command::decode(file.section(RMAP).unwrap()).unwrap();
    let md = file.section_json(META).unwrap();
    let size = |name| md["memory"].as_array().unwrap().iter().find(|v| v["name"] == name).unwrap()["size"].as_u64().unwrap();
    let regions = Regions { weight: file.section(WEIGHT).unwrap().len() as u64, input: size("INPUT"), output: size("OUTPUT") };
    check(&cmds, &regions)
}

#[test]
fn probes_execute_and_pass_compiler_validation() {
    for mut p in probes().unwrap() {
        let parsed = Dxnn::from_bytes(&p.model.to_bytes()).unwrap();
        assert_eq!(compiler_issues(&parsed), Vec::<String>::new(), "{} ({})", p.name, p.foci);
        if let support::Reference::Linear { layer } = &p.reference {
            assert_eq!(p.input_shape[1], layer.k);
            assert_eq!(p.output_shape[1], layer.n);
        }

        let graph = Graph::from_dxnn(&parsed).unwrap_or_else(|e| panic!("{}: {e}", p.name));
        assert_eq!(graph.input_shape(), p.input_shape, "{}", p.name);
        assert_eq!(graph.output_shape(), p.output_shape, "{}", p.name);
        for (i, x) in p.inputs.iter().enumerate() {
            let y = graph.run(x).unwrap_or_else(|e| panic!("{} frame {i}: {e}", p.name));
            assert_eq!(y.len(), p.output_shape.iter().product::<usize>());
        }
    }
}

// Assemble the four-command row convolutions from their documented fields, independently
// of compile_conv's refusal. The follow-up forms use synthetic weights in the same layout.
fn row_conv_fixture(spec: ConvSpec, data: &ConvData, edit: impl FnOnce(&mut [Command; 4])) -> Dxnn {
    let p = m1a_conv::conv_plan(spec).unwrap();
    let io = m1a_conv::ConvIo::single(&p);
    let mut cmds = [
        m1a_conv::input_convert(&p, data.inv, data.off),
        m1a_conv::store_input_at(&p, io.input_at),
        m1a_conv::conv_command(&p, &io, None),
        m1a_conv::store_f32(&p, 3, 0),
    ];
    edit(&mut cmds);
    for (i, c) in cmds.iter_mut().enumerate() {
        c.set_halves(2, c.high(2), i as u32);
    }
    let rmap = dxcc_command::encode(&mut cmds, true);
    let weight = m1a_conv::pack_conv_weights(&p, data).unwrap();
    let memory = vec![
        MemRegion { name: "RMAP", size: rmap.len() },
        MemRegion { name: "WEIGHT", size: weight.len() },
        MemRegion { name: "INPUT", size: p.input_bytes() },
        MemRegion { name: "OUTPUT", size: p.output_arena_bytes() },
        MemRegion { name: "TEMP", size: 0 },
    ];
    let input = support::io_layout(spec.c, 1, spec.w, true);
    let mut output = support::io_layout(spec.n, 1, spec.w, false);
    output.name_encoded = "%9";
    let g = NpuGraph { rmap, weight, memory, layers: 4, commands: cmds.len(), input, output, own_lowering: None };
    support::container(&g, &[1, spec.c, 1, spec.w], &[1, spec.n, 1, spec.w], "Conv", &Profile::own())
}

#[test]
fn refuses_the_legacy_k32_n64_64_pixel_launch() {
    let spec = ConvSpec { c: 32, n: 64, h: 1, w: 64, k: 1, s: 1, depthwise: false };
    let layer = support::Linear::new(spec.c, spec.n, 19, 8, (126.998_05, -0.001_937_866_2));
    let data = ConvData { q: &layer.q, scale: &layer.s, bias: &layer.b, inv: layer.inv, off: layer.off };
    let error = M1a.compile_conv(spec, &data).unwrap_err().to_string();
    assert!(error.contains("stored K=32 and 64 pixels"), "{error}");
    let mut file = row_conv_fixture(spec, &data, |_| {});
    let parsed = Dxnn::from_bytes(&file.to_bytes()).unwrap();
    let issues = compiler_issues(&parsed);
    assert_eq!(issues.len(), 1, "{issues:?}");
    assert!(issues[0].starts_with("command 2: word 1: unbatched PE0-only"), "{issues:?}");
    assert!(matches!(
        Graph::from_dxnn(&parsed),
        Err(Error::Command { command: 2, word: 1, reason }) if reason.contains("stored K=32 and 64 pixels")
    ));
}

#[test]
fn accepts_both_shipped_64_pixel_command_forms() {
    for (k, n, valid_n) in [(32, 768, 720), (720, 64, 32)] {
        let spec = ConvSpec { c: k, n, h: 1, w: 64, k: 1, s: 1, depthwise: false };
        // A channel selector exercises input placement and output stride in both PE blocks.
        let mut q = vec![0; n * k];
        for ch in 0..valid_n {
            q[ch * k + ch % k] = 1;
        }
        let mut scale = vec![0.0; n];
        scale[..valid_n].fill(1.0);
        let data =
            ConvData { q: &q, scale: &scale, bias: &vec![0.0; n], inv: f32::from_bits(0x42fd_ff00), off: f32::from_bits(0xbafd_ff00) };
        let mut file = row_conv_fixture(spec, &data, |[_, _, mac, store]| {
            if k == 32 {
                // action_in_p64 batches by 16 and divides the channels between the PEs.
                mac.set(1, 0x2100_2800);
            } else {
                // action_out_p64 uses a contiguous FP32 result in SRAM bank 1, input in
                // bank 0 and weights in bank 2. The inputs and weights are padded to K=768.
                for (word, value) in [
                    (1, 0x2000_0200),
                    (113, 0x2000_0004),
                    (115, 0),
                    (116, 0x100),
                    (120, 0x3f01_0200),
                    (133, 0x0400_1000),
                    (138, 0x0400_0000),
                ] {
                    mac.set(word, value);
                }
                store.set(143, 0x0400_0800);
            }
        });
        let parsed = Dxnn::from_bytes(&file.to_bytes()).unwrap();
        assert_eq!(compiler_issues(&parsed), Vec::<String>::new());
        let graph = Graph::from_dxnn(&parsed).unwrap();
        let x: Vec<_> = (0..k * 64).map(|i| (i % 67 % 3) as f32 - 1.0).collect();
        let y = graph.run(&x).unwrap();
        assert_eq!(y.len(), n * 64);
        for (ch, row) in y.as_chunks::<64>().0.iter().enumerate() {
            for (pixel, &actual) in row.iter().enumerate() {
                let expected = if ch < valid_n { 127.0 * x[ch % k * 64 + pixel] } else { 0.0 };
                assert_eq!(actual, expected, "K={k}, channel {ch}, pixel {pixel}");
            }
        }
    }
}

#[test]
fn rejects_unknown_words_and_commands_with_coordinates() {
    let mut file = probes().unwrap().remove(0).model;
    let original = dxcc_command::decode(file.section(RMAP).unwrap()).unwrap();
    for (word, value) in [(0, 0x789), (1, 0x4000_0001), (10, 1), (92, 0x8001_0804), (238, 1)] {
        let mut edited = original.clone();
        edited[0].set(word, value);
        file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut edited, true));
        assert!(matches!(Graph::from_dxnn(&file), Err(Error::Command { command: 0, word: w, .. }) if w == word), "word {word}");
    }
    let mut edited = original;
    edited[0].set(17, 1);
    file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut edited, false));
    assert!(matches!(Graph::from_dxnn(&file), Err(Error::Command { command: 0, word: 237, .. })));
}

#[test]
fn rejects_missing_frames_and_incorrect_transfer_regions() {
    let mut p = probes().unwrap().remove(0);
    let g = Graph::from_dxnn(&p.model).unwrap();
    assert!(g.run(&[]).is_err());
    assert!(g.run_bytes(&[], 0).is_err());
    let mut input: Vec<_> = p.inputs[0].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(g.run_bytes(&input, 2).is_err());
    input.extend(p.inputs[1].iter().flat_map(|v| v.to_le_bytes()));
    assert_eq!(
        g.run_bytes(&input, 2).unwrap(),
        p.inputs[..2].iter().flat_map(|frame| g.run(frame).unwrap()).flat_map(f32::to_le_bytes).collect::<Vec<_>>()
    );
    let mut cmds = dxcc_command::decode(p.model.section(RMAP).unwrap()).unwrap();
    cmds[0].set(136, u32::MAX);
    p.model.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut cmds, true));
    assert!(matches!(Graph::from_dxnn(&p.model), Err(Error::Command { command: 0, word: 136, .. })));
}

#[cfg(target_os = "macos")]
#[test]
fn recorded_silicon_is_bit_exact() {
    use std::{fs, path::Path};

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/simulator");
    if !root.try_exists().unwrap() {
        eprintln!("No simulator silicon recordings at {}", root.display());
        return;
    }
    for p in probes().unwrap().into_iter().filter(|p| p.record_on_silicon) {
        let graph = Graph::from_dxnn(&p.model).unwrap();
        for board in ["board-1", "board-2"] {
            for (frame, input) in p.inputs.iter().enumerate() {
                let file = root.join(board).join(format!("{}.out/y_{frame}.bin", p.name));
                let raw = fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
                let values = graph.run(input).unwrap();
                assert_eq!(raw.len(), 4 * values.len(), "{}", file.display());
                for (i, (&v, bytes)) in values.iter().zip(raw.as_chunks::<4>().0).enumerate() {
                    assert_eq!(v.to_bits(), u32::from_le_bytes(*bytes), "{} element {i}", file.display());
                }
            }
        }
    }
}

#[test]
fn matches_single_rounding_python_probes() {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;

    let hashes: std::collections::BTreeMap<String, Vec<String>> = serde_json::from_str(include_str!("reference-sha256.json")).unwrap();
    let cases = probes().unwrap();
    assert_eq!(cases.len(), hashes.len());
    for p in cases {
        let graph = Graph::from_dxnn(&p.model).unwrap();
        assert_eq!(p.inputs.len(), hashes[p.name].len());
        for (i, (frame, expected)) in p.inputs.iter().zip(&hashes[p.name]).enumerate() {
            let data = graph.run(frame).unwrap();
            let mut digest = Sha256::new();
            for v in data {
                digest.update(v.to_le_bytes());
            }
            let mut got = String::new();
            for b in digest.finalize() {
                write!(got, "{b:02x}").unwrap();
            }
            assert_eq!(&got, expected, "{} frame {i}", p.name);
        }
    }
}

#[test]
fn convolution_chain_matches_the_compiler_host_model() {
    use dxcc_emit::Profile;
    use dxcc_target::ConvSpec;
    use dxcc_target::m1a_cnn::{CnnGraph, Conv, Image, Op, compile, emulate};
    use dxcc_target::m1a_conv::ConvAct;

    let (c, h, w) = (64, 4, 5);
    let image = Image { c, h, w, scale: 0.125, zp: -1.0, ..Image::default() };
    let images = vec![image.clone(), image.clone(), Image { fp32: true, ..image }];
    let weights = support::Linear::new(9 * c, c, 5, 8, support::zero_exact());
    let first = Conv {
        x: 0,
        y: 1,
        spec: ConvSpec { c, n: c, h, w, k: 3, s: 1, depthwise: false },
        q: weights.q.clone(),
        scale: vec![1.0 / 2048.0; c],
        bias: vec![-1.0; c],
        act: ConvAct::Relu { floor: -1.0 },
        residual: None,
        post_add: false,
        int8_out: true,
        gap: false,
    };
    let last = Conv {
        x: 1,
        y: 2,
        q: weights.q,
        scale: weights.s,
        bias: weights.b,
        act: ConvAct::None,
        residual: Some((0, 0.125)),
        int8_out: false,
        ..first.clone()
    };
    let cnn = CnnGraph {
        images,
        inv: 26.0,
        off: -1.0,
        ops: vec![Op::Conv(Box::new(first)), Op::Conv(Box::new(last))],
        rgb: false,
        bytes_in: false,
        im2col: None,
        resident: false,
        outputs: Vec::new(),
    };
    let g = compile(&cnn).unwrap();
    let shape = [1, c, h, w];
    let graph = Graph::from_dxnn(&support::container(&g, &shape, &shape, "Conv", &Profile::own())).unwrap();
    let input: Vec<_> = (0..c * h * w).map(|i| ((i * 97 % 139) as f32 - 69.5) / 47.0).collect();
    let expected = emulate(&cnn, &input).unwrap();
    let got = graph.run(&input).unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn prefetch_reassembles_a_full_and_partial_weight_group() {
    use dxcc_emit::Profile;
    use dxcc_target::{LinearData, LinearSpec, Target, m1a::M1a};

    let (k, n) = (64, 273);
    let a = support::Linear::new(k, n, 17, 8, support::zero_exact());
    let g = M1a
        .compile_linear(LinearSpec { k, n, flat_input: false }, &LinearData { q: &a.q, scale: &a.s, bias: &a.b, inv: a.inv, off: a.off })
        .unwrap();
    let file = support::container(&g, &[1, k, 1, 1], &[1, n, 1, 1], "Conv", &Profile::own());
    let graph = Graph::from_dxnn(&file).unwrap();
    assert_eq!(graph.coverage().kinds["prefetch"], 1);
    let x = vec![1.0; k];
    let actual = graph.run(&x).unwrap();
    use dxcc_target::m1a_cnn::{add24, mul24, r24, t15};
    for (i, (&y, q)) in actual.iter().zip(a.q.chunks_exact(k)).enumerate() {
        let acc: i32 = q.iter().map(|&v| i32::from(v) * 127).sum();
        let want = add24(mul24(t15(a.s[i]), r24(f64::from(acc))), t15(a.b[i]));
        assert_eq!(y.to_bits(), want.to_bits(), "channel {i}");
    }
}

#[test]
fn pooling_and_resize_match_the_compiler_host_model() {
    use dxcc_target::m1a_cnn::{Image, Op, Pool, PoolKind, Resize};
    let image = Image { c: 64, h: 4, w: 6, scale: 0.125, zp: -7.0, ..Image::default() };
    for kind in [PoolKind::Max, PoolKind::Avg] {
        let images =
            vec![image.clone(), image.clone(), Image { h: 2, w: 3, ..image.clone() }, image.clone(), Image { fp32: true, ..image.clone() }];
        let steps = vec![
            Op::Conv(Box::new(projection(0, 1, &image, true))),
            Op::Pool(Pool { x: 1, y: 2, kind, k: 2, s: 2, p: 0 }),
            Op::Resize(Resize { x: 2, y: 3 }),
            Op::Conv(Box::new(projection(3, 4, &image, false))),
        ];
        compare_cnn(images, steps);
    }
}

#[test]
fn fused_global_average_and_requantize_match_the_compiler_host_model() {
    use dxcc_target::m1a_cnn::{Image, Op, Requant};
    let image = Image { c: 64, h: 4, w: 6, scale: 0.125, zp: -7.0, ..Image::default() };
    let pixel = Image { h: 1, w: 1, ..image.clone() };
    let images = vec![image.clone(), pixel.clone(), pixel.clone(), Image { fp32: true, ..pixel.clone() }];
    let mut gap = projection(0, 1, &image, true);
    gap.gap = true;
    let steps = vec![
        Op::Conv(Box::new(gap)),
        Op::Requant(Requant { x: 1, y: 2, scale: 0.75, off: -1.0 }),
        Op::Conv(Box::new(projection(2, 3, &pixel, false))),
    ];
    compare_cnn(images, steps);
}

fn projection(x: usize, y: usize, im: &dxcc_target::m1a_cnn::Image, int8_out: bool) -> dxcc_target::m1a_cnn::Conv {
    use dxcc_target::{ConvSpec, m1a_cnn::Conv, m1a_conv::ConvAct};
    let c = im.c;
    let a = support::Linear::new(c, c, 19, 8, support::zero_exact());
    let (scale, bias) = if int8_out { (vec![1.0 / 2048.0; c], vec![im.zp; c]) } else { (a.s, a.b) };
    Conv {
        x,
        y,
        spec: ConvSpec { c, n: c, h: im.h, w: im.w, k: 1, s: 1, depthwise: false },
        q: a.q,
        scale,
        bias,
        act: ConvAct::None,
        residual: None,
        post_add: false,
        int8_out,
        gap: false,
    }
}

fn compare_cnn(images: Vec<dxcc_target::m1a_cnn::Image>, ops: Vec<dxcc_target::m1a_cnn::Op>) {
    use dxcc_emit::Profile;
    use dxcc_target::m1a_cnn::{CnnGraph, compile, emulate};
    let cnn = CnnGraph {
        inv: 26.0,
        off: images[0].zp,
        images,
        ops,
        rgb: false,
        bytes_in: false,
        im2col: None,
        resident: false,
        outputs: Vec::new(),
    };
    let g = compile(&cnn).unwrap();
    let shape = |im: &dxcc_target::m1a_cnn::Image| [1, im.c, im.h, im.w];
    let i = shape(&cnn.images[0]);
    let o = shape(cnn.output());
    let graph = Graph::from_dxnn(&support::container(&g, &i, &o, "Conv", &Profile::own())).unwrap();
    let input: Vec<_> = (0..i.iter().product::<usize>()).map(|j| ((j * 97 % 139) as f32 - 69.5) / 47.0).collect();
    let expected = emulate(&cnn, &input).unwrap();
    let actual = graph.run(&input).unwrap();
    for (j, (a, b)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {j}");
    }
    assert_eq!(actual.len(), expected.len());
}

#[cfg(target_os = "macos")]
#[test]
fn existing_linear_silicon_recordings_are_bit_exact() {
    use dxcc_emit::Profile;
    use dxcc_target::{LinearData, LinearSpec, Target, m1a::M1a};

    // These checked-in fixtures are C-order NPY 1.0 arrays of INT8 or little-endian FP32.
    fn payload(npy: &[u8]) -> &[u8] {
        assert_eq!(&npy[..8], b"\x93NUMPY\x01\x00");
        let header = usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
        &npy[10 + header..]
    }
    macro_rules! fix {
        ($name:literal) => {
            payload(include_bytes!(concat!("../../../tests/fixtures/silicon/", $name, ".npy")))
        };
    }
    fn f32s(bytes: &[u8]) -> Vec<f32> {
        let (values, rest) = bytes.as_chunks::<4>();
        assert!(rest.is_empty());
        values.iter().copied().map(f32::from_le_bytes).collect()
    }

    let (k, n, frames) = (512, 256, 6);
    let spec = LinearSpec { k, n, flat_input: false };
    let identity: Vec<i8> = (0..n * k).map(|i| i8::from(i % k == i / k)).collect();
    let random: Vec<i8> = fix!("rand_q").iter().map(|&q| q as i8).collect();
    let inv = f32s(fix!("inv"))[0];
    let off = f32s(fix!("off"))[0];
    for (q, s, b, measured) in
        [(identity, fix!("prec_S"), fix!("prec_B"), fix!("prec_y")), (random, fix!("rand_S"), fix!("rand_B"), fix!("rand_y"))]
    {
        let g = M1a.compile_linear(spec, &LinearData { q: &q, scale: &f32s(s), bias: &f32s(b), inv, off }).unwrap();
        let dxnn = support::container(&g, &[1, k, 1, 1], &[1, n, 1, 1], "Conv", &Profile::own());
        let got = Graph::from_dxnn(&dxnn).unwrap().run_bytes(fix!("x"), frames).unwrap();
        assert_eq!(got.len(), measured.len());
        for (i, (got, want)) in got.as_chunks::<4>().0.iter().zip(measured.as_chunks::<4>().0).enumerate() {
            assert_eq!(got, want, "frame {}, output {}", i / n, i % n);
        }
    }
}

#[test]
fn rejects_unrecorded_compact_ops_ffn() {
    use dxcc_target::m1a_graph::{Pwl, TwoPlaneFfn, two_plane_ffn};
    let (d, f) = (64, 128);
    let q13 = vec![1i8; 2 * f * d];
    let q2 = vec![1i8; d * f];
    let s13 = vec![0.01f32; 2 * f];
    let s2 = vec![0.01f32; d];
    let silu = Pwl::linear(1.0);
    let g = two_plane_ffn(&TwoPlaneFfn {
        d,
        f,
        k: 256.0,
        inv_x: 10.0,
        off_x: 0.0,
        q13: &q13,
        s13: &s13,
        b13: None,
        q2: &q2,
        s2: &s2,
        b2: None,
        down_k_split: 1,
        silu: &silu,
        device_split: true,
        one_plane_in: false,
        one_plane_down: false,
        wbits: [8, 8],
        compact_ops: true,
    })
    .unwrap();
    let dxnn = support::container(&g, &[1, d], &[1, d], "Gemm", &Profile::own());
    assert!(Graph::from_dxnn(&dxnn).is_err(), "dxcc-sim must reject unrecorded compact 0x8080/scaled-binary commands");
}
