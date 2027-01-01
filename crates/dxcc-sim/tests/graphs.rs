// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

mod support;

use dxcc_command::Command;
use dxcc_container::{Dxnn, Kind};
use dxcc_emit::Profile;
use dxcc_sim::{Error, Graph, InputKind, Program};
use dxcc_target::m1a::M1a;
use dxcc_target::m1a_check::{Regions, check};
use dxcc_target::m1a_cnn::Image;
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

#[test]
fn device_program_matches_flat_graphs() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Program>();

    let mut tested = 0;
    for p in probes().unwrap().into_iter().filter(|p| p.input_shape.len() == 2 && p.output_shape.len() == 2) {
        let graph = Graph::from_dxnn(&p.model).unwrap();
        let meta = p.model.section_json(META).unwrap();
        let size = |name| meta["memory"].as_array().unwrap().iter().find(|r| r["name"] == name).unwrap()["size"].as_u64().unwrap() as usize;
        let (input_bytes, output_bytes) = (size("INPUT"), size("OUTPUT"));
        let commands = p.model.section(RMAP).unwrap();
        let weights = p.model.section(WEIGHT).unwrap();
        let program = Program::decode(commands, InputKind::F32, input_bytes, output_bytes + 64, weights.len()).unwrap();
        assert_eq!(program.approximate_latency().npu_us, graph.approximate_latency().npu_us);
        for x in p.inputs {
            let mut input: Vec<_> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
            let expected = graph.run_bytes(&input, 1).unwrap();
            input.resize(input_bytes, 0);
            let out = program.run(weights, &input).unwrap();
            assert_eq!(out.bytes.len(), output_bytes + 64);
            assert_eq!(&out.bytes[..expected.len()], expected, "{}", p.name);
            assert!((0..expected.len()).all(|i| out.unknown[i / 64] >> (i % 64) & 1 == 0), "{}", p.name);
            assert_eq!(out.unknown[output_bytes / 64], u64::MAX);
            assert_eq!(out.bytes[output_bytes..], [0xff; 64]);
        }
        assert!(program.run(weights, &[]).unwrap_err().to_string().contains("INPUT"));
        assert!(program.run(&[], &vec![0; input_bytes]).unwrap_err().to_string().contains("WEIGHT"));
        assert!(program.run(weights, &vec![0; input_bytes + 64]).unwrap_err().to_string().contains("INPUT"));
        assert!(program.run(&[weights, &[0; 64]].concat(), &vec![0; input_bytes]).unwrap_err().to_string().contains("WEIGHT"));
        let mask = vec![0; input_bytes.div_ceil(64) + 1];
        assert!(program.run_with_unknown_input(weights, &vec![0; input_bytes], &mask).unwrap_err().to_string().contains("mask"));
        tested += 1;
    }
    assert!(tested > 1);
}

#[test]
fn unknown_fp32_input_byte_makes_the_result_word_unknown() {
    let mut builder = dxcc_target::m1a_graph::GraphBuilder::new(64);
    let out = builder.output();
    let other = builder.alloc_f32(64).unwrap();
    builder.set_total_input(128).unwrap();
    builder.input_copy_slice(4, 64, 1.0, other).unwrap();
    builder.input_add_slice(0, other, out).unwrap();
    let file = support::container(&builder.finish().unwrap(), &[1, 128], &[1, 64], "Add", &Profile::own());
    let meta = file.section_json(META).unwrap();
    let size = |name| meta["memory"].as_array().unwrap().iter().find(|r| r["name"] == name).unwrap()["size"].as_u64().unwrap() as usize;
    let program = Program::decode(file.section(RMAP).unwrap(), InputKind::F32, size("INPUT"), size("OUTPUT"), size("WEIGHT")).unwrap();
    let weights = file.section(WEIGHT).unwrap();
    let mut input: Vec<_> = (0..128).flat_map(|v| (v as f32).to_le_bytes()).collect();
    input.resize(size("INPUT"), 0);
    let clean = program.run(weights, &input).unwrap();
    let known = |out: &dxcc_sim::ProgramOutput, i: usize| out.unknown[i / 64] >> (i % 64) & 1 == 0;
    assert!((0..256).all(|i| known(&clean, i)));
    // one byte in the middle of value 5, then of value 64 + 17
    for (byte, word) in [(5 * 4 + 2, 5), ((64 + 17) * 4 + 1, 17)] {
        let mut mask = vec![0; input.len().div_ceil(64)];
        mask[byte / 64] = 1 << (byte % 64);
        let carried = program.run_with_unknown_input(weights, &input, &mask).unwrap();
        for i in 0..256 {
            assert_eq!(known(&carried, i), i / 4 != word, "byte {i}");
            assert_eq!(carried.bytes[i], if i / 4 == word { 0xff } else { clean.bytes[i] }, "byte {i}");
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
    let layout = file.section_json(META).unwrap();
    let size = |name| layout["memory"].as_array().unwrap().iter().find(|r| r["name"] == name).unwrap()["size"].as_u64().unwrap() as usize;
    let bad = Program::decode(file.section(RMAP).unwrap(), InputKind::F32, size("INPUT"), size("OUTPUT"), size("WEIGHT"));
    assert!(matches!(bad, Err(Error::Command { command: 0, word: 237, .. })));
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

#[test]
fn named_input_frames_use_their_own_shapes_and_offsets() {
    use std::{fs, path::Path};

    use dxcc_target::m1a_graph::GraphBuilder;
    use serde_json::json;

    let mut builder = GraphBuilder::new(64);
    let out = builder.output();
    let other = builder.alloc_f32(64).unwrap();
    builder.set_total_input(128).unwrap();
    builder.input_copy_slice(4, 64, 1.0, other).unwrap();
    builder.input_add_slice(0, other, out).unwrap();
    let mut file = support::container(&builder.finish().unwrap(), &[1, 128], &[1, 64], "Add", &Profile::own());
    let mut meta = file.section_json(META).unwrap();
    let mut image = meta["inputs"][0].clone();
    image["name"] = json!("input");
    image["shape"] = json!([1, 2, 2, 2]);
    image["transpose"] = json!("CHANNEL_FIRST_TO_LAST");
    image["align_unit"] = json!(16);
    image["memory"]["size"] = json!(256);
    image["shape_encoded"] = json!([1, 2, 2, 2]);
    let mut bias = meta["inputs"][0].clone();
    bias["name"] = json!("input_1");
    bias["shape"] = json!([1, 2]);
    bias["shape_encoded"] = json!([1, 2]);
    bias["memory"]["size"] = json!(256);
    bias["memory"]["offset"] = json!(256);
    meta["inputs"] = json!([bias, image]);
    file.set_section(META, Kind::Str, serde_json::to_vec(&meta).unwrap());
    let mut info = file.section_json(&["graph_info"]).unwrap();
    info["inputs"] = json!(["input", "input_1"]);
    file.set_section(&["graph_info"], Kind::Str, serde_json::to_vec(&info).unwrap());
    let graph = Graph::from_bytes(&file.to_bytes()).unwrap();
    assert_eq!(graph.inputs().map(|(name, _)| name).collect::<Vec<_>>(), ["input_1", "input"]);

    let frames = |data: &[f32]| data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let x = frames(&[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.]);
    let bias = frames(&[20., 30., 40., 50.]);
    let (x, bias) = (x.as_slice(), bias.as_slice());
    let result = graph.run_named_bytes(&[("input", x), ("input_1", bias)], 2).unwrap();
    let mut expected = [0.0; 128];
    for (i, a, b) in
        [(0, 21., 35.), (16, 2., 6.), (32, 3., 7.), (48, 4., 8.), (64, 49., 63.), (80, 10., 14.), (96, 11., 15.), (112, 12., 16.)]
    {
        expected[i..i + 2].copy_from_slice(&[a, b]);
    }
    assert_eq!(result, frames(&expected));
    let names = "expected input names [\"input_1\", \"input\"]";
    assert!(matches!(graph.run_bytes(x, 2), Err(Error::Input(reason)) if reason.contains(names)));
    for (provided, reason) in [
        (&[("input", x)][..], "missing input \"input_1\""),
        (&[("input", x), ("input", x)][..], "supplied twice"),
        (&[("input", x), ("input_1", bias), ("spare", &[])][..], "unknown input \"spare\""),
    ] {
        let error = graph.run_named_bytes(provided, 2).unwrap_err().to_string();
        assert!(error.contains(reason) && error.contains(names), "{error}");
    }
    assert!(graph.run_named_bytes(&[("input", x), ("input_1", &bias[..8])], 2).is_err());

    let records = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("named-inputs-{}", std::process::id()));
    fs::create_dir_all(&records).unwrap();
    for (name, bytes, size) in [("input", x, 32), ("input_1", bias, 8), (graph.output_name(), &result, 256)] {
        for (i, frame) in bytes.chunks_exact(size).enumerate() {
            fs::write(records.join(format!("{name}_{i}.bin")), frame).unwrap();
        }
    }
    assert_eq!(dxcc_sim::golden::check(&graph, &records, &records).unwrap(), 2);
    fs::write(records.join("input_01.bin"), []).unwrap();
    assert!(dxcc_sim::golden::check(&graph, &records, &records).unwrap_err().to_string().contains("invalid golden frame name"));
    fs::remove_dir_all(records).unwrap();

    for (ptr, value, expected) in [
        ("/inputs/0/memory/offset", json!(64), "overlap"),
        ("/inputs/0/name", json!("input"), "duplicate"),
        ("/inputs/0/name", json!(""), "empty tensor name"),
        ("/outputs/0/name", json!(""), "empty tensor name"),
    ] {
        let (mut file, mut meta) = (file.clone(), meta.clone());
        *meta.pointer_mut(ptr).unwrap() = value;
        file.set_section(META, Kind::Str, serde_json::to_vec(&meta).unwrap());
        assert!(matches!(Graph::from_dxnn(&file), Err(Error::Format(reason)) if reason.contains(expected)), "{ptr}");
    }
    for (key, names) in [("inputs", json!(["input", "input"])), ("inputs", json!(["input", "spare"])), ("outputs", json!(["spare"]))] {
        let mut info = info.clone();
        info[key] = names;
        file.set_section(&["graph_info"], Kind::Str, serde_json::to_vec(&info).unwrap());
        assert!(matches!(Graph::from_dxnn(&file), Err(Error::Format(reason)) if reason.contains("tensor names differ")), "{key}");
    }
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

/// A dense convolution with noise weights, scaled so that INT8 results spread over the codes without saturating.
fn noise_conv(x: usize, y: usize, spec: ConvSpec, zp: f32, int8_out: bool) -> dxcc_target::m1a_cnn::Conv {
    use dxcc_target::{m1a_cnn::Conv, m1a_conv::ConvAct};
    let ConvSpec { c, n, k, .. } = spec;
    let taps = c * k * k;
    let scale = (0..n).map(|i| (1.0 + 0.01 * (i % 17) as f32) / (92.0 * (taps as f32).sqrt())).collect();
    let bias = (0..n).map(|i| zp + (i % 5) as f32 * 0.75).collect();
    Conv {
        x,
        y,
        spec,
        q: support::Linear::new(taps, n, 7 * y + 3, 8, support::zero_exact()).q,
        scale,
        bias,
        act: ConvAct::None,
        residual: None,
        post_add: false,
        int8_out,
        gap: false,
    }
}

fn image(c: usize, h: usize, w: usize, zp: f32) -> dxcc_target::m1a_cnn::Image {
    dxcc_target::m1a_cnn::Image { c, h, w, scale: 0.125, zp, ..Default::default() }
}

/// The container of a CNN graph and its input shape.
fn cnn_file(cnn: &dxcc_target::m1a_cnn::CnnGraph) -> (Dxnn, [usize; 4]) {
    let mut g = dxcc_target::m1a_cnn::compile(cnn).unwrap();
    let x0 = &cnn.images[0];
    let i = match cnn.im2col {
        Some(ic) => [1, ic.h, ic.w, 3],
        None if cnn.rgb => [1, x0.h, x0.w, 3],
        None if cnn.bytes_in => [1, x0.w / 3, 64, 3],
        None => [1, x0.c, x0.h, x0.w],
    };
    let o = if cnn.outputs.is_empty() { vec![1, cnn.output().c, cnn.output().h, cnn.output().w] } else { g.output.shape_encoded.clone() };
    if cnn.rgb {
        // A stem can declare more channels than the three colors of the input.
        g.input.shape_encoded = i.to_vec();
    }
    (support::container(&g, &i, &o, "Conv", &Profile::own()), i)
}

/// Each edited (command, word, value) must be refused at that command and word.
fn assert_refused(cnn: &dxcc_target::m1a_cnn::CnnGraph, edits: &[(usize, usize, u32)]) {
    let mut file = cnn_file(cnn).0;
    let cmds = dxcc_command::decode(file.section(RMAP).unwrap()).unwrap();
    for &(command, word, value) in edits {
        let mut edited = cmds.clone();
        edited[command].set(word, value);
        file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut edited, true));
        let error = Graph::from_dxnn(&file).err().unwrap_or_else(|| panic!("command {command} word {word} = {value:#x} is accepted"));
        assert!(matches!(error, Error::Command { command: at, word: found, .. } if at == command && found == word), "{word}: {error}");
    }
}

/// Runs a graph of FP32 values or UINT8 bytes, compares every output word with the host model and returns the commands.
fn run_cnn(cnn: &dxcc_target::m1a_cnn::CnnGraph) -> Vec<Command> {
    let (file, i) = cnn_file(cnn);
    assert_eq!(compiler_issues(&file), Vec::<String>::new());
    let graph = Graph::from_dxnn(&file).unwrap();

    let elements = i.iter().product::<usize>();
    let (input, bytes): (Vec<f32>, Vec<u8>) = if cnn.rgb || cnn.bytes_in {
        let bytes: Vec<u8> = (0..elements).map(|j| ((j * 97 + j / 7) % 256) as u8).collect();
        (bytes.iter().map(|&b| f32::from(b)).collect(), bytes)
    } else {
        let x: Vec<f32> = (0..elements).map(|j| ((j * 97 % 139) as f32 - 69.5) / 47.0).collect();
        let bytes = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        (x, bytes)
    };
    let trace = dxcc_target::m1a_cnn::emulate_trace(cnn, &input).unwrap();
    let mut want = Vec::new();
    for &y in &cnn.outputs {
        let im = &cnn.images[y];
        match (&trace.codes[y], &trace.fp32[y]) {
            (Some(codes), _) => {
                // The tests list only INT8 outputs of whole 64-channel blocks.
                assert!(im.c.is_multiple_of(64));
                for block in 0..im.c / 64 {
                    want.extend(codes.v.chunks_exact(im.c).flat_map(|px| px[64 * block..64 * (block + 1)].iter().map(|&v| v as u8)));
                }
            }
            (None, Some(values)) => want.extend(values.iter().flat_map(|v| v.to_le_bytes())),
            _ => panic!("image {y} has no result"),
        }
    }
    want.extend(trace.out.iter().flat_map(|v| v.to_le_bytes()));
    let distinct: std::collections::BTreeSet<_> = want.as_chunks::<4>().0.iter().collect();
    assert!(distinct.len() > (want.len() / 16).min(10_000), "the outputs must vary to tell pixels and channels apart");
    let got = graph.run_bytes(&bytes, 1).unwrap();
    assert_eq!(got.len(), want.len());
    for (j, (a, b)) in got.as_chunks::<4>().0.iter().zip(want.as_chunks::<4>().0).enumerate() {
        assert_eq!(a, b, "word {j}");
    }
    dxcc_command::decode(file.section(RMAP).unwrap()).unwrap()
}

fn cnn_graph(images: Vec<dxcc_target::m1a_cnn::Image>, convs: Vec<dxcc_target::m1a_cnn::Conv>) -> dxcc_target::m1a_cnn::CnnGraph {
    dxcc_target::m1a_cnn::CnnGraph {
        inv: 26.0,
        off: images[0].zp,
        images,
        ops: convs.into_iter().map(|c| dxcc_target::m1a_cnn::Op::Conv(Box::new(c))).collect(),
        rgb: false,
        bytes_in: false,
        im2col: None,
        resident: false,
        outputs: Vec::new(),
    }
}

/// The table activation of a layer whose result has zero point `zp`: a different slope on each side of it.
fn bent_table(zp: f32) -> dxcc_target::m1a_conv::ConvAct {
    let mut t = dxcc_target::m1a_graph::Pwl::linear(1.0);
    for (i, b) in t.breaks.iter_mut().enumerate() {
        *b = zp + 8.0 * (i as f32 - 7.0);
    }
    for i in 0..16 {
        t.slope[i] = if i < 8 { 0.25 } else { 0.875 };
        t.icpt[i] = zp * (1.0 - t.slope[i]);
    }
    dxcc_target::m1a_conv::ConvAct::Table(t)
}

#[test]
fn rgb_images_match_the_host_model_through_both_formatters() {
    // Narrow images become one pixel per 64 lanes. The wide one forms patches in two commands per PE.
    for (h, w, patches) in [(32, 32, false), (448, 128, true)] {
        let spec = ConvSpec { c: 3, n: 64, h, w, k: 3, s: 2, depthwise: false };
        let (ho, wo) = (h / 2, w / 2);
        let last = ConvSpec { c: 64, n: 64, h: ho, w: wo, k: 1, s: 1, depthwise: false };
        let mut cnn = cnn_graph(
            vec![image(3, h, w, -11.0), image(64, ho, wo, -3.0), image(64, ho, wo, 0.0)],
            vec![noise_conv(0, 1, spec, -3.0, true), noise_conv(1, 2, last, 0.0, false)],
        );
        (cnn.rgb, cnn.inv, cnn.off) = (true, 1.0, -128.0);
        assert_eq!(dxcc_target::m1a_cnn::im2col_stem(&mut cnn), patches);
        let cmds = run_cnn(&cnn);
        let formats: Vec<_> = cmds.iter().filter(|c| c.get(0) == 8 || (c.get(0) == 0x808 && c.get(1) == 0x2000_0000)).collect();
        assert_eq!(formats.iter().map(|c| c.get(81) != 0).collect::<Vec<_>>(), if patches { vec![false; 2] } else { vec![true] });

        let format = cmds.iter().position(|c| c.get(0) == 8).unwrap();
        // Other byte conversions, then a stride-1 patch or another pixel size.
        let mut edits = vec![(0, 17, 2f32.to_bits()), (0, 18, 0), (0, 125, 5), (format, 13, 1), (format, 125, 5)];
        edits.extend(if patches { [(format, 101, 0x21), (format, 77, 0)] } else { [(format, 81, 0x4000_0000), (format, 94, 0x4_0040)] });
        assert_refused(&cnn, &edits);

        // No operand or result of either PE may share SRAM with another. PE1's load moves with its bank.
        let refused = |command: usize, words: &[(usize, u32)], at: usize| {
            let mut file = cnn_file(&cnn).0;
            let mut edited = cmds.clone();
            for &(word, value) in words {
                edited[command].set(word, value);
            }
            file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut edited, true));
            let error = Graph::from_dxnn(&file).err().expect("overlapping banks are accepted");
            assert!(
                matches!(&error, Error::Command { command: c, word, reason } if *c == command && *word == at && reason.contains("overlap")),
                "{error}"
            );
        };
        // Nor may the result that the next patch command stores.
        if patches {
            let next = &cmds[format + 1];
            for (store, banks) in [(143, 120), (228, 205)] {
                let result = next.get(banks) >> 16 & 0xff;
                refused(format + 1, &[(store, 0x400_0000 + (result << 11))], store);
            }
        }
        for command in [0, format] {
            let (pe0, pe1) = (cmds[command].get(120), cmds[command].get(205));
            refused(command, &[(120, pe0 & 0xff00_ffff | (pe0 & 0xff) << 16)], 120);
            if patches {
                refused(command, &[(205, pe1 & 0xffff_ff00 | pe0 & 0xff), (223, cmds[command].get(138))], 205);
                refused(command, &[(205, pe1 & 0xff00_ffff | pe0 & 0x00ff_0000)], 205);
                refused(command, &[(205, pe1 & 0xff00_ffff | (pe0 & 0xff) << 16)], 205);
            }
        }
    }
}

#[test]
fn padded_rgb_rows_produce_blocked_patches() {
    use dxcc_target::m1a_cnn::Im2col;

    let ic = Im2col { h: 40, w: 100, k: 7, s: 2, pad: 3 };
    let c = 3 * ic.k * ic.k;
    let spec = ConvSpec { c, n: 64, h: ic.ho(), w: ic.wo(), k: 1, s: 1, depthwise: false };
    let mut cnn =
        cnn_graph(vec![image(c, spec.h, spec.w, -128.0), image(64, spec.h, spec.w, 0.0)], vec![noise_conv(0, 1, spec, 0.0, false)]);
    (cnn.rgb, cnn.inv, cnn.off, cnn.im2col) = (true, 1.0, -128.0, Some(ic));
    let commands = run_cnn(&cnn);
    let format = commands.iter().position(|cmd| cmd.get(0) == 8).unwrap();
    assert!(3 * ic.w < ic.pitch());
    assert_refused(
        &cnn,
        &[
            (0, 136, 1),
            (format, 77, commands[format].get(77) ^ 0x1_0000),
            (format, 99, commands[format].get(99) ^ 0x0800),
            (format, 116, commands[format].get(96)),
        ],
    );
}

/// The formatters define 3 or 27 lanes of a unit. A layer that gives the next lane a weight is refused.
#[test]
fn lanes_past_an_rgb_pixel_or_patch_are_unknown() {
    for (size, patches, lanes) in [(32, false, 3), (128, true, 27)] {
        for used in [lanes - 1, lanes] {
            let half = size / 2;
            let stem = ConvSpec { c: 3, n: 64, h: size, w: size, k: 3, s: 2, depthwise: false };
            let last = ConvSpec { c: 64, n: 64, h: half, w: half, k: 1, s: 1, depthwise: false };
            let mut cnn = cnn_graph(
                vec![image(3, size, size, -11.0), image(64, half, half, -3.0), image(64, half, half, 0.0)],
                vec![noise_conv(0, 1, stem, -3.0, true), noise_conv(1, 2, last, 0.0, false)],
            );
            (cnn.rgb, cnn.inv, cnn.off) = (true, 1.0, -128.0);
            assert_eq!(dxcc_target::m1a_cnn::im2col_stem(&mut cnn), patches);
            // Read all 64 lanes, with one weight per tap on the last lane in use.
            cnn.images[0].c = 64;
            let dxcc_target::m1a_cnn::Op::Conv(stem) = &mut cnn.ops[0] else { unreachable!() };
            stem.spec.c = 64;
            stem.q = vec![0; 64 * 64 * stem.spec.k * stem.spec.k];
            for tap in stem.q.as_chunks_mut::<64>().0 {
                tap[used] = 1;
            }
            let result = Graph::from_dxnn(&cnn_file(&cnn).0).unwrap().run_bytes(&vec![7; 3 * size * size], 1);
            if used < lanes {
                result.unwrap();
            } else {
                let reason = format!("input channel {lanes}");
                assert!(matches!(&result, Err(Error::Command { word: 97, reason: r, .. }) if r.contains(&reason)), "{:?}", result.err());
            }
        }
    }
}

#[test]
fn image_bytes_and_a_flat_output_with_int8_blocks_match_the_host_model() {
    let spec = ConvSpec { c: 64, n: 128, h: 4, w: 6, k: 1, s: 1, depthwise: false };
    let mut codes = image(64, 4, 6, -3.0);
    codes.parent = Some((0, 24));
    let mut cnn = cnn_graph(
        vec![image(64, 1, 48, 0.0), codes, image(128, 4, 6, -3.0), Image { fp32: true, ..image(64, 4, 6, 0.0) }],
        vec![noise_conv(1, 2, spec, -3.0, true), noise_conv(2, 3, ConvSpec { c: 128, n: 64, ..spec }, 0.0, false)],
    );
    (cnn.bytes_in, cnn.inv, cnn.off, cnn.outputs) = (true, 1.0, -128.0, vec![2, 3]);
    run_cnn(&cnn);
}

#[test]
fn resident_3x3_chain_copies_boundary_rows_between_the_pes() {
    // Two 3x3 layers read image 1 from SRAM. The one with stride 2 skips the row PE0 holds only for the other.
    let (c, h, w) = (128, 8, 6);
    let at = |k, s| ConvSpec { c, n: c, h, w, k, s, depthwise: false };
    let mut cnn = cnn_graph(
        vec![
            image(c, h, w, -1.0),
            image(c, h, w, -9.0),
            image(c, h / 2, w / 2, 4.0),
            image(c, h, w, 2.0),
            Image { fp32: true, ..image(c, h, w, 0.0) },
        ],
        vec![
            noise_conv(0, 1, at(1, 1), -9.0, true),
            noise_conv(1, 2, at(3, 2), 4.0, true),
            noise_conv(1, 3, at(3, 1), 2.0, true),
            noise_conv(3, 4, at(1, 1), 0.0, false),
        ],
    );
    (cnn.resident, cnn.outputs) = (true, vec![2, 4]);
    let cmds = run_cnn(&cnn);
    assert_eq!(cmds.iter().filter(|c| c.get(134) >> 16 == 0xd002).count(), 2, "one boundary copy per PE");
    assert!(cmds.iter().any(|c| c.get(114) == ((h / 2 + 1) * w) as u32 && c.get(104) == 0 && c.get(189) == w as u32));
    assert!(cmds.iter().any(|c| c.high(101) == w as u32));

    // Each word of the layout has one accepted value.
    let copy = cmds.iter().position(|c| c.get(134) >> 24 == 0xd0).unwrap();
    let writer = cmds.iter().position(|c| c.get(189) != 0).unwrap();
    let skipper = cmds.iter().position(|c| c.high(101) != 0).unwrap();
    let edits = [
        (copy, 134, 0xd000_0006),
        (copy, 135, 1),
        (copy, 137, 1),
        (copy, 138, cmds[copy].get(136)),
        (copy, 219, 0xd001_0006),
        (writer, 103, w as u32),
        (writer, 104, 1),
        (writer, 114, cmds[writer].get(114) + 1),
        (writer, 125, cmds[writer].get(125) & !4),
        (writer, 189, 2 * w as u32),
        (skipper, 101, 0x0001_0042),
        (skipper, 101, 0x000c_0042),
    ];
    assert_refused(&cnn, &edits);

    // A command that loads its input packs the blocks, so it cannot also have a gap between them.
    let mut edited = cmds.clone();
    edited[skipper].set(134, 0xc002_0018);
    let mut file = cnn_file(&cnn).0;
    file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut edited, true));
    let error = Graph::from_dxnn(&file).err().expect("a gap in a loaded input is accepted");
    assert!(matches!(&error, Error::Command { command, word: 101, .. } if *command == skipper), "{error}");
}

#[test]
fn fused_residual_with_a_table_and_a_partial_group_runs_on_two_pes() {
    // A bottleneck whose last layer adds its residual after the table, or before it.
    let (h, w) = (8, 6);
    let at = |c, n, k| ConvSpec { c, n, h, w, k, s: 1, depthwise: false };
    for (post_add, op) in [(true, 0x1_5289), (false, 0x1_7289)] {
        for resident in [false, true] {
            let mut middle = noise_conv(1, 2, at(32, 16, 3), -7.0, true);
            middle.act = bent_table(-7.0);
            let mut sum = noise_conv(2, 3, at(16, 32, 3), 5.0, true);
            (sum.act, sum.residual, sum.post_add) = (bent_table(5.0), Some((1, 0.4375)), post_add);
            let mut cnn = cnn_graph(
                vec![image(64, h, w, -1.0), image(32, h, w, -9.0), image(16, h, w, -7.0), image(32, h, w, 5.0), image(64, h, w, 0.0)],
                vec![noise_conv(0, 1, at(64, 32, 1), -9.0, true), middle, sum, noise_conv(3, 4, at(32, 64, 1), 0.0, false)],
            );
            cnn.resident = resident;
            let cmds = run_cnn(&cnn);
            let sum = cmds.iter().find(|c| c.get(13) == op).unwrap();
            assert!(sum.get(205) >> 24 != 0x3f, "PE1 adds its own residual rows");
            assert_eq!(cmds.iter().any(|c| c.get(134) >> 24 == 0xd0), resident);
        }
    }
}

/// DX-COM lets one PE's second channel load the image of the other PE.
#[test]
fn a_second_channel_can_load_the_other_pes_image() {
    let (h, w) = (8, 6);
    let at = |c, n, k| ConvSpec { c, n, h, w, k, s: 1, depthwise: false };
    let mut sum = noise_conv(1, 2, at(16, 32, 3), 5.0, true);
    sum.residual = Some((0, 0.4375));
    let cnn = cnn_graph(
        vec![image(32, h, w, -1.0), image(16, h, w, -7.0), image(32, h, w, 5.0), image(64, h, w, 0.0)],
        vec![noise_conv(0, 1, at(32, 16, 1), -7.0, true), sum, noise_conv(2, 3, at(32, 64, 1), 0.0, false)],
    );
    let (mut file, _) = cnn_file(&cnn);
    let x: Vec<f32> = (0..32 * h * w).map(|j| ((j * 97 % 139) as f32 - 69.5) / 47.0).collect();
    let want = Graph::from_dxnn(&file).unwrap().run(&x).unwrap();
    let mut cmds = dxcc_command::decode(file.section(RMAP).unwrap()).unwrap();
    let i = cmds.iter().position(|c| c.get(126) != 0 && c.get(211) != 0 && c.get(129) != c.get(214)).unwrap();
    for word in 126..130 {
        let (own, other) = (cmds[i].get(word), cmds[i].get(word + 85));
        cmds[i].set(word, other);
        cmds[i].set(word + 85, own);
    }
    file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut cmds, true));
    assert_eq!(Graph::from_dxnn(&file).unwrap().run(&x).unwrap(), want);
    let bank = cmds[i].get(129);
    cmds[i].set(129, bank + 1);
    file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut cmds, true));
    assert!(matches!(Graph::from_dxnn(&file), Err(Error::Command { command, word: 129, .. }) if command == i));
}

/// DX-M1 recordings of YOLO11n return, past channel 80 of a flat FP32 output, the biases that an
/// earlier layer left in scale memory. Without such a layer the lanes are unknown.
#[test]
fn lanes_past_the_last_channel_return_the_bias_left_in_scale_memory() {
    let (h, w) = (4, 6);
    let at = |c, n| ConvSpec { c, n, h, w, k: 1, s: 1, depthwise: false };
    for wide in [128, 64] {
        let first = noise_conv(0, 1, at(64, wide), -3.0, true);
        let bias = first.bias.clone();
        let mut cnn = cnn_graph(
            vec![image(64, h, w, -1.0), image(wide, h, w, -3.0), Image { fp32: true, ..image(80, h, w, 0.0) }],
            vec![first, noise_conv(1, 2, at(wide, 80), 0.0, false)],
        );
        cnn.outputs = vec![2];
        let g = dxcc_target::m1a_cnn::compile(&cnn).unwrap();
        let file = support::container(&g, &[1, 64, h, w], &g.output.shape_encoded.clone(), "Conv", &Profile::own());
        let x: Vec<f32> = (0..64 * h * w).map(|j| ((j * 97 % 139) as f32 - 69.5) / 47.0).collect();
        let got = Graph::from_dxnn(&file).unwrap().run(&x);
        if wide == 64 {
            assert!(matches!(got, Err(Error::Command { word: 141, .. })), "{got:?}");
            continue;
        }
        let want = dxcc_target::m1a_cnn::emulate_trace(&cnn, &x).unwrap().fp32[2].clone().unwrap();
        for (p, row) in got.unwrap().as_chunks::<128>().0.iter().enumerate() {
            assert_eq!(row[..80], want[80 * p..80 * (p + 1)], "pixel {p}");
            assert_eq!(row[80..], bias[80..], "pixel {p}");
        }
    }
}

/// Parts of 16 channels leave 48 unknown lanes in each block of a concatenation. A layer that
/// gives them zero weights runs, and one that uses them is refused.
#[test]
fn unknown_lanes_between_concatenated_parts_need_zero_weights() {
    let (h, w) = (4, 6);
    let spec = |c, n| ConvSpec { c, n, h, w, k: 1, s: 1, depthwise: false };
    let part = |block: usize| Image { parent: Some((1, (block * h * w) as u32)), ..image(16, h, w, -3.0) };
    let mut last = noise_conv(1, 4, spec(80, 64), 0.0, false);
    for row in last.q.as_chunks_mut::<80>().0 {
        row[16..64].fill(0);
    }
    let mut cnn = cnn_graph(
        vec![image(64, h, w, -1.0), image(80, h, w, -3.0), part(0), part(1), image(64, h, w, 0.0)],
        vec![noise_conv(0, 2, spec(64, 16), -3.0, true), noise_conv(0, 3, spec(64, 16), -3.0, true), last],
    );
    run_cnn(&cnn);

    let dxcc_target::m1a_cnn::Op::Conv(last) = &mut cnn.ops[2] else { unreachable!() };
    last.q[20] = 1;
    let g = dxcc_target::m1a_cnn::compile(&cnn).unwrap();
    let shape = [1, 64, h, w];
    let result = Graph::from_dxnn(&support::container(&g, &shape, &shape, "Conv", &Profile::own())).unwrap().run(&vec![0.5; 64 * h * w]);
    assert!(matches!(&result, Err(Error::Command { word: 97, reason, .. }) if reason.contains("channel 20")), "{result:?}");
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
fn compact_ops_ffn_matches_the_default_form_bit_for_bit() {
    use dxcc_target::m1a_graph::{Pwl, TwoPlaneFfn, two_plane_ffn};

    // Compact graphs scale an operand inside the add and multiply right after the activation. Outputs of
    // published packs with these commands were recorded on DX-M1.
    let (d, f) = (64, 128);
    let codes = |n: usize, step: usize| (0..n).map(|i| ((i * step + i / 7) % 255) as u8 as i8).collect::<Vec<_>>();
    let (q13, q2) = (codes(2 * f * d, 37), codes(d * f, 91));
    let s13: Vec<_> = (0..2 * f).map(|i| 2.0e-6 * (1.0 + i as f32 / 97.0)).collect();
    let s2: Vec<_> = (0..d).map(|i| 3.0e-5 * (1.0 + i as f32 / 31.0)).collect();
    let mut silu = Pwl::linear(1.0);
    silu.slope[..8].fill(0.125);
    let run = |compact_ops| {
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
            compact_ops,
        })
        .unwrap();
        let graph = Graph::from_dxnn(&support::container(&g, &[1, d], &[1, d], "Gemm", &Profile::own())).unwrap();
        let x: Vec<f32> = (0..d).map(|i| (i as f32 * 0.7).sin() * 9.0).collect();
        (graph.coverage().commands, graph.run(&x).unwrap())
    };
    let ((default_commands, want), (compact_commands, got)) = (run(false), run(true));
    assert!(compact_commands < default_commands);
    assert!(want.iter().filter(|&&v| v != 0.0).count() > d / 2, "the graph must do some arithmetic");
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn compact_prefetch_relocates_shared_pe1_prefix_block_bit_exact() {
    use dxcc_target::m1a::UNIT;
    use dxcc_target::m1a_cnn::{CnnGraph, Conv, Image, Op, compile, emulate};
    use dxcc_target::m1a_conv::ConvAct;
    use dxcc_target::m1a_pack::{Width, Widths, pack_with_prefetch, unpack};

    // Build a 3-layer CNN (c=n=128, odd h=3, w=8 so layers channel-split across PE0/PE1):
    // layer 0 and layer 1 are 2-PE INT8-output convs (8-bit weights; layer 1 has pe1_own_scales = true
    // emitting word 144 for PE0 ch 0..64 and word 150 for PE1 ch 64..128 from one shared contiguous
    // scale/bias block with distinct per-channel values), and layer 2 is CLS_LINEAR (FP32 output)
    // on a 6-bit grid so packing shrinks layer 2's tiles.
    let (c, h, w) = (128usize, 3usize, 8usize);
    let img = Image { c, h, w, scale: 0.125, zp: 0.0, ..Image::default() };
    let images = vec![img.clone(), img.clone(), img.clone(), Image { fp32: true, ..img }];
    let q0_src = support::Linear::new(c, c, 11, 8, support::zero_exact());
    let q1_src = support::Linear::new(c, c, 23, 8, support::zero_exact());
    let q2_src = support::Linear::new(c, c, 37, 6, support::zero_exact());
    // Distinct per-channel scales and biases across PE0 (0..64) and PE1 (64..128) so stale PE1 offsets corrupt output.
    let s1: Vec<f32> = (0..c).map(|i| (1.0 + 0.03 * (i as f32)) / 2048.0).collect();
    let b1: Vec<f32> = (0..c).map(|i| ((i as f32 * 1.7).sin()) * 6.0).collect();
    let ops = vec![
        Op::Conv(Box::new(Conv {
            x: 0,
            y: 1,
            spec: ConvSpec { c, n: c, h, w, k: 1, s: 1, depthwise: false },
            q: q0_src.q,
            scale: vec![1.0 / 2048.0; c],
            bias: vec![0.0; c],
            act: ConvAct::None,
            residual: None,
            post_add: false,
            int8_out: true,
            gap: false,
        })),
        Op::Conv(Box::new(Conv {
            x: 1,
            y: 2,
            spec: ConvSpec { c, n: c, h, w, k: 1, s: 1, depthwise: false },
            q: q1_src.q,
            scale: s1,
            bias: b1,
            act: ConvAct::None,
            residual: None,
            post_add: false,
            int8_out: true,
            gap: false,
        })),
        Op::Conv(Box::new(Conv {
            x: 2,
            y: 3,
            spec: ConvSpec { c, n: c, h, w, k: 1, s: 1, depthwise: false },
            q: q2_src.q,
            scale: q2_src.s,
            bias: q2_src.b,
            act: ConvAct::None,
            residual: None,
            post_add: false,
            int8_out: false,
            gap: false,
        })),
    ];
    let cnn =
        CnnGraph { inv: 26.0, off: 0.0, images, ops, rgb: false, bytes_in: false, im2col: None, resident: false, outputs: Vec::new() };
    let g = compile(&cnn).unwrap();
    let orig_cmds = dxcc_command::decode(&g.rmap).unwrap();
    // Locate layer 1 (last command with both PE0 word 144 and PE1 word 150 scale/bias loads).
    let pe1_cmd_idx = orig_cmds
        .iter()
        .rposition(|cmd| cmd.get(144) != 0 && cmd.get(150) != 0 && cmd.get(152) > cmd.get(146))
        .expect("layer 1 must emit both PE0 (144) and PE1 (150) scale/bias loads");

    // Rearrange WEIGHT as: [original prefixes] [layer 2 W6 tiles (CLS_LINEAR)]
    // [layer 1 shared PE0+PE1 scale+bias block] [layer 0 & layer 1 W8 tiles].
    // When layer 2 shrinks (W6), layer 1's shared block must relocate and PE0 (146, 148)
    // plus PE1 (152, 154) must all move with it.
    let l1_cmd = &orig_cmds[pe1_cmd_idx];
    let seg0 = (l1_cmd.low(144) & 0x3FFF) as usize * UNIT;
    let seg1 = (l1_cmd.low(150) & 0x3FFF) as usize * UNIT;
    let s0_off = l1_cmd.get(146) as usize * UNIT;
    let s1_off = l1_cmd.get(152) as usize * UNIT;
    let b0_off = l1_cmd.get(148) as usize * UNIT;
    let b1_off = l1_cmd.get(154) as usize * UNIT;
    assert_eq!(s1_off, s0_off + seg0, "PE0 and PE1 scales must be contiguous in shared block");
    assert_eq!(b1_off, b0_off + seg0, "PE0 and PE1 biases must be contiguous in shared block");

    let mut inter_cmds = orig_cmds.clone();
    let orig_tiles = dxcc_target::m1a_pack::tiles(&orig_cmds);
    let first_tile = orig_tiles.iter().map(|t| t.src).min().unwrap();
    let mut inter_w = g.weight[..first_tile].to_vec();
    let mut set_tile = |t: &dxcc_target::m1a_pack::Tile, buf: &mut Vec<u8>| {
        let dst = buf.len();
        buf.extend_from_slice(&g.weight[t.src..t.src + t.len]);
        let word = if t.pe == 0 { 132 } else { 217 };
        inter_cmds[t.cmd].set(word, (dst / UNIT) as u32);
    };
    // Place layer 2 (CLS_LINEAR, cmd > pe1_cmd_idx) tiles first so their W6 shrinkage moves later blocks.
    let l2_tiles: Vec<_> = orig_tiles.iter().filter(|t| t.cmd > pe1_cmd_idx).collect();
    assert!(!l2_tiles.is_empty(), "layer 2 must fetch weight tiles");
    for t in &l2_tiles {
        set_tile(t, &mut inter_w);
    }
    // Place layer 1's shared PE0+PE1 scale+bias block immediately after layer 2's tiles.
    let shared_base = inter_w.len();
    assert!(shared_base > first_tile);
    inter_w.extend_from_slice(&g.weight[s0_off..s1_off + seg1]);
    let shared_bias = inter_w.len();
    inter_w.extend_from_slice(&g.weight[b0_off..b1_off + seg1]);
    // Place layer 0 & layer 1 (W8) tiles after the shared block.
    for t in orig_tiles.iter().filter(|t| t.cmd <= pe1_cmd_idx) {
        set_tile(t, &mut inter_w);
    }
    inter_cmds[pe1_cmd_idx].set(146, (shared_base / UNIT) as u32);
    inter_cmds[pe1_cmd_idx].set(152, ((shared_base + seg0) / UNIT) as u32);
    inter_cmds[pe1_cmd_idx].set(148, (shared_bias / UNIT) as u32);
    inter_cmds[pe1_cmd_idx].set(154, ((shared_bias + seg0) / UNIT) as u32);
    for cmd in &mut inter_cmds {
        cmd.seal();
    }

    let build_dxnn = |cmds: &[Command], weight: &[u8]| -> Dxnn {
        let mut c_enc = cmds.to_vec();
        let rmap = dxcc_command::encode(&mut c_enc, true);
        let mut mem = g.memory.clone();
        for m in &mut mem {
            if m.name == "RMAP" {
                m.size = rmap.len();
            } else if m.name == "WEIGHT" {
                m.size = weight.len();
            }
        }
        let ng = NpuGraph {
            rmap,
            weight: weight.to_vec(),
            memory: mem,
            layers: g.layers,
            commands: cmds.len(),
            input: g.input.clone(),
            output: g.output.clone(),
            own_lowering: None,
        };
        let mut d = support::container(&ng, &[1, c, h, w], &[1, c, h, w], "Conv", &Profile::own());
        Dxnn::from_bytes(&d.to_bytes()).unwrap()
    };

    let int8_dxnn = build_dxnn(&inter_cmds, &inter_w);
    assert_eq!(compiler_issues(&int8_dxnn), Vec::<String>::new());
    let input: Vec<f32> = (0..c * h * w).map(|j| ((j * 97 % 139) as f32 - 69.5) / 47.0).collect();
    let want = emulate(&cnn, &input).unwrap();
    let y_int8 = Graph::from_dxnn(&int8_dxnn).unwrap().run(&input).unwrap();
    assert_eq!(y_int8.len(), want.len());
    for (j, (a, b)) in y_int8.iter().zip(&want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "interleaved int8 mismatch at {j}");
    }

    // Compare flag-off in-place pack vs compacted pack (both compact_prefetch=false and true).
    let mut off_cmds = inter_cmds.clone();
    let (off_w, off_rep) = pack_with_prefetch(&mut off_cmds, &inter_w, &Widths::all(Width::Auto), false, false).unwrap();
    assert!(!off_rep.compacted);
    let off_dxnn = build_dxnn(&off_cmds, &off_w);
    assert_eq!(compiler_issues(&off_dxnn), Vec::<String>::new());
    let y_off = Graph::from_dxnn(&off_dxnn).unwrap().run(&input).unwrap();

    for compact_prefetch in [false, true] {
        let mut on_cmds = inter_cmds.clone();
        let (on_w, on_rep) = pack_with_prefetch(&mut on_cmds, &inter_w, &Widths::all(Width::Auto), true, compact_prefetch).unwrap();
        assert!(on_rep.compacted && on_rep.moved_blocks >= 1, "compact_prefetch={compact_prefetch}: {on_rep:?}");
        assert!(on_w.len() < off_w.len(), "WEIGHT did not shrink: {} vs {}", on_w.len(), off_w.len());
        // Both PE0 (146, 148) and PE1 (152, 154) sources must have moved earlier with the shared block.
        for word in [146usize, 148, 152, 154] {
            assert!(
                on_cmds[pe1_cmd_idx].get(word) < inter_cmds[pe1_cmd_idx].get(word),
                "word {word} did not relocate (compact_prefetch={compact_prefetch})"
            );
        }
        let on_dxnn = build_dxnn(&on_cmds, &on_w);
        assert_eq!(compiler_issues(&on_dxnn), Vec::<String>::new());
        let y_on = Graph::from_dxnn(&on_dxnn).unwrap().run(&input).unwrap();
        assert_eq!(y_on.len(), y_off.len());
        for (j, (a, b)) in y_on.iter().zip(&y_off).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "compact_prefetch={compact_prefetch} mismatch vs flag-off at {j}");
        }
        // Unpack restores the exact INT8 commands and WEIGHT bytes.
        let (back_w, count) = unpack(&mut on_cmds, &on_w).unwrap();
        assert!(count > 0);
        assert_eq!((back_w, on_cmds), (inter_w.clone(), inter_cmds.clone()));
    }
}

#[test]
fn fp32_output_channel_tiles_store_each_tile_at_its_channels() {
    use dxcc_target::m1a_cnn::{Conv, Image, Op};
    use dxcc_target::m1a_conv::{ConvAct, conv_steps};
    // FP32 layers too large for one command that split into output-channel tiles over the two
    // row halves: each tile stores its own channels of every pixel, strided by the layer's lanes.
    for (c, n, h, w, k, s) in [(512, 512, 14, 14, 3, 1), (1024, 1024, 4, 7, 3, 1), (2048, 512, 4, 7, 1, 1), (768, 768, 16, 1, 3, 1)] {
        let spec = ConvSpec { c, n, h, w, k, s, depthwise: false };
        let steps = conv_steps(spec, false, false).unwrap();
        assert!(steps.len() >= 2, "{spec:?}");
        assert!(steps.iter().all(|p| !p.chan_split && !p.single() && p.chans[0] < n), "{spec:?}");
        assert!(steps.iter().any(|p| p.ch0[0] > 0), "{spec:?}");
        let (ho, wo) = ((h + 2 * (k / 2) - k) / s + 1, (w + 2 * (k / 2) - k) / s + 1);
        let q: Vec<i8> = (0..n * c * k * k).map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) % 19) as i8 - 9).collect();
        let sc = 1.0 / (16.0 * c as f32 * k as f32);
        let images = vec![
            Image { c, h, w, scale: 0.125, zp: 0.0, ..Image::default() },
            Image { c, h, w, scale: 0.125, zp: 0.0, ..Image::default() },
            Image { c: n, h: ho, w: wo, scale: 0.125, zp: 0.0, fp32: true, ..Image::default() },
        ];
        let ops = vec![
            Op::Conv(Box::new(projection(0, 1, &images[1], true))),
            Op::Conv(Box::new(Conv {
                x: 1,
                y: 2,
                spec,
                q,
                scale: (0..n).map(|i| sc * (1.0 + 0.01 * (i % 17) as f32)).collect(),
                bias: (0..n).map(|i| (((i * 29) % 23) as f32 - 11.0) * 0.25).collect(),
                act: ConvAct::None,
                residual: None,
                post_add: false,
                int8_out: false,
                gap: false,
            })),
        ];
        compare_cnn(images, ops);
    }
}

#[test]
fn fp32_1x1_conv_on_two_row_images_stores_each_tile_at_its_channels() {
    use dxcc_target::m1a_cnn::{Conv, Image, Op};
    use dxcc_target::m1a_conv::{ConvAct, conv_steps};
    // The dx-arch row-split forms: a 1x1 C -> C conv on a 2 x W image, one image row per PE. At C = 1024
    // and 2048 the FP32 layer splits into output-channel tiles over the two rows, and each tile must
    // store only its own channels of every pixel (dxcc 180da7a refused these at command 3 or 4, word 143).
    for (c, w) in [(1024, 32), (1024, 64), (2048, 1), (2048, 33), (2048, 64)] {
        let spec = ConvSpec { c, n: c, h: 2, w, k: 1, s: 1, depthwise: false };
        let steps = conv_steps(spec, false, false).unwrap();
        assert!(steps.len() >= 2, "{spec:?}");
        assert!(steps.iter().all(|p| !p.chan_split && !p.single() && p.chans[0] < c), "{spec:?}");
        assert!(steps.iter().all(|p| p.out_rows[0] != p.out_rows[1]), "{spec:?}");
        assert!(steps.iter().any(|p| p.ch0[0] > 0), "{spec:?}");
        let q: Vec<i8> = (0..c * c).map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) % 19) as i8 - 9).collect();
        let sc = 1.0 / (16.0 * c as f32);
        let images = vec![
            Image { c, h: 2, w, scale: 0.125, zp: 0.0, ..Image::default() },
            Image { c, h: 2, w, scale: 0.125, zp: 0.0, ..Image::default() },
            Image { c, h: 2, w, scale: 0.125, zp: 0.0, fp32: true, ..Image::default() },
        ];
        let ops = vec![
            Op::Conv(Box::new(projection(0, 1, &images[1], true))),
            Op::Conv(Box::new(Conv {
                x: 1,
                y: 2,
                spec,
                q,
                scale: (0..c).map(|i| sc * (1.0 + 0.01 * (i % 17) as f32)).collect(),
                bias: (0..c).map(|i| (((i * 29) % 23) as f32 - 11.0) * 0.25).collect(),
                act: ConvAct::None,
                residual: None,
                post_add: false,
                int8_out: false,
                gap: false,
            })),
        ];
        compare_cnn(images, ops);
    }
}

#[test]
fn elementwise_scale_truncates_its_constant_to_fp24() {
    use dxcc_target::{
        m1a_cnn::{mul24, t15},
        m1a_graph::GraphBuilder,
    };

    // DX-M1 recordings of a graph with this factor match only the truncated constant.
    let factor = 1.0 / 128.0f32.sqrt();
    assert_ne!(factor, t15(factor));
    let mut g = GraphBuilder::new(64);
    let y = g.output();
    g.input_scaled(64, factor, y).unwrap();
    let graph = Graph::from_dxnn(&support::container(&g.finish().unwrap(), &[1, 64], &[1, 64], "Gemm", &Profile::own())).unwrap();
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.37).collect();
    let y = graph.run(&x).unwrap();
    assert!(y.iter().zip(&x).all(|(&y, &x)| y == mul24(t15(x), t15(factor))));
    assert!(y.iter().zip(&x).any(|(&y, &x)| y != mul24(t15(x), factor)), "the inputs must tell the two constants apart");
}

#[test]
fn input_conversion_truncates_its_constants_to_fp24() {
    use dxcc_target::m1a_cnn::{add24, mul24, t15};

    let commands = |p: &support::Probe| dxcc_command::decode(p.model.section(RMAP).unwrap()).unwrap();
    let mut p = probes().unwrap().into_iter().find(|p| commands(p)[0].get(13) == 0x60_0088).unwrap();
    let mut cmds = commands(&p);
    let (inv, off) = (f32::from_bits(cmds[0].get(17)), f32::from_bits(cmds[0].get(18)));
    let mut run = |low: u32, x: &[f32]| {
        for word in [17, 18] {
            let kept = cmds[0].get(word) & 0xffff_ff00;
            cmds[0].set(word, kept | low);
        }
        p.model.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut cmds, true));
        Graph::from_dxnn(&p.model).unwrap().run(x).unwrap()
    };
    let code = |x: f32, low: u32| {
        let c = |v: f32| f32::from_bits(v.to_bits() & 0xffff_ff00 | low);
        add24(mul24(x, c(inv)), c(off)).round_ties_even().clamp(-128.0, 127.0)
    };
    // inputs whose code depends on the low bits of the constants
    let told_apart: Vec<f32> = (1..4_000_000).map(|i| t15(i as f32 * 1e-6 / inv * 32.0)).filter(|&x| code(x, 0) != code(x, 0xc0)).collect();
    assert!(!told_apart.is_empty(), "the inputs must tell the two constants apart");
    let x: Vec<f32> = told_apart.iter().copied().cycle().take(p.input_shape.iter().product()).collect();
    assert_eq!(run(0, &x), run(0xc0, &x));
}

fn norm_graph(gamma: &[f32]) -> Dxnn {
    let g = dxcc_target::m1a_graph::rmsnorm(gamma, 1e-6).unwrap();
    support::container(&g, &[1, gamma.len()], &[1, gamma.len()], "Gemm", &Profile::own())
}

/// A DX-M1 returned infinities of the opposite sign for mean squares of 3.3e7 and 3.3e9, and exact values up to 756.
#[test]
fn one_table_rmsnorm_overflows_above_its_range() {
    let n = 1024;
    let g = dxcc_target::m1a_graph::rmsnorm_with_options(&vec![1.0; n], 1e-6, true).unwrap();
    let g = Graph::from_dxnn(&support::container(&g, &[1, n], &[1, n], "Gemm", &Profile::own())).unwrap();
    // every value has the same magnitude, so its square is the mean square
    let x = |rms: f32| (0..n).map(|i| if i % 3 == 0 { -rms } else { rms }).collect::<Vec<_>>();
    for rms in [0.0058f32, 1.0, 27.5, 31.0] {
        let gain = (rms * rms + 1e-6).sqrt().recip();
        for (x, y) in x(rms).iter().zip(g.run(&x(rms)).unwrap()) {
            assert!((y - x * gain).abs() < 1e-3, "{rms}: {x} gives {y}");
        }
    }
    // 33 is an extrapolation: no card has run a mean square between 756 and 3.3e7
    for rms in [33.0, 5724.0, 57_060.0] {
        for (x, y) in x(rms).iter().zip(g.run(&x(rms)).unwrap()) {
            assert_eq!(y, f32::INFINITY.copysign(-x), "{rms}: {x}");
        }
    }
    // the product of zero and infinity has no recording
    let mut zero = x(5724.0);
    zero[7] = 0.0;
    assert!(matches!(g.run(&zero), Err(Error::Command { word: 13, .. })));
}

#[test]
fn rmsnorm_in_sram_follows_its_formula_over_all_input_ranges() {
    for width in [64, 128, 1024, 2560, 4032] {
        let gamma: Vec<f32> = (0..width).map(|i| 0.5 + (i % 13) as f32 / 8.0).collect();
        let graph = Graph::from_dxnn(&norm_graph(&gamma)).unwrap();
        // These reach all three tables of the root, each with and without an exponent shift.
        for gain in [1.0e-2, 0.1, 1.0, 10.0, 3.0e2, 1.0e4, 1.0e5, 1.0e7] {
            let x: Vec<f32> = (0..width).map(|i| gain * ((i * 29 % 101) as f32 / 50.0 - 1.0)).collect();
            let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / width as f64;
            for ((&y, &x), &g) in graph.run(&x).unwrap().iter().zip(&x).zip(&gamma) {
                let want = f64::from(x) * f64::from(g) / (mean + 1e-6).sqrt();
                assert!((f64::from(y) - want).abs() <= 1e-3 * want.abs() + 1e-6, "width {width}, gain {gain}: {y} against {want}");
            }
        }
    }
}

#[test]
fn refuses_vector_forms_without_a_recording() {
    let refused = |file: &Dxnn, pick: &dyn Fn(&Command) -> bool, word: usize, value: u32| {
        let mut file = file.clone();
        let mut commands = dxcc_command::decode(file.section(RMAP).unwrap()).unwrap();
        let command = commands.iter_mut().find(|c| pick(c)).expect("the graph has no such command");
        assert_ne!(command.get(word), value);
        command.set(word, value);
        file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut commands, true));
        match Graph::from_dxnn(&file) {
            Err(Error::Command { reason, .. }) => reason,
            other => panic!("word {word} = {value:#x} was accepted: {:?}", other.err()),
        }
    };
    let norm = norm_graph(&[1.0; 1024]);
    let sram = |op: u32| move |c: &Command| c.get(0) == 0x2020 && c.get(83) == 0 && c.get(13) == op;
    let two = 2.0f32.to_bits();
    assert!(refused(&norm, &sram(0), 121, 4 << 24 | 63 << 12 | 63).contains("no recording covers a sum"));
    assert!(refused(&norm, &sram(0xa0), 17, two).contains("a square takes no factors"));
    assert!(refused(&norm, &sram(0x1080), 71, 0).contains("expected 0x1"));

    // A broadcast over 4,096 values, whose length in units overflows its field.
    let mut commands = dxcc_command::decode(norm.section(RMAP).unwrap()).unwrap();
    let broadcast = commands.iter_mut().find(|c| c.get(75) != 0).unwrap();
    for (word, value) in [(116, 256), (85, 256 << 16), (75, 0x100_1000)] {
        broadcast.set(word, value);
    }
    let mut file = norm.clone();
    file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut commands, true));
    let error = Graph::from_dxnn(&file).err().expect("the overflowed broadcast is accepted");
    assert!(matches!(&error, Error::Command { word: 75, reason, .. } if reason == "invalid broadcast"), "{error}");

    // A product takes no factors, with a DRAM operand or with a constant.
    let mut g = dxcc_target::m1a_graph::GraphBuilder::new(64);
    let y = g.output();
    let (a, b) = (g.alloc_f32(64).unwrap(), g.alloc_f32(64).unwrap());
    g.input_scaled(64, 1.0, a).unwrap();
    g.mul_const(a, &[1.5; 64], b).unwrap();
    g.binary(dxcc_target::m1a_graph::Binary::Mul, a, b, y).unwrap();
    let products = support::container(&g.finish().unwrap(), &[1, 64], &[1, 64], "Gemm", &Profile::own());
    assert!(Graph::from_dxnn(&products).is_ok());
    for fetches in [true, false] {
        let product = move |c: &Command| c.get(13) == 0xa080 && (c.get(130) != 0) == fetches;
        for word in [17, 21] {
            assert!(refused(&products, &product, word, two).contains("a product takes no operand factors"));
        }
    }
}

#[test]
fn refuses_a_store_that_its_own_command_overwrites() {
    use dxcc_target::{LinearData, LinearSpec};

    // Double-buffered tiles store the previous result while they compute the next one in other banks.
    let (k, n) = (2048, 2048);
    let (q, scale, bias) = (vec![1i8; k * n], vec![1.0e-3; n], vec![0.0; n]);
    let data = LinearData { q: &q, scale: &scale, bias: &bias, inv: 127.0, off: 0.0 };
    let g = M1a.compile_linear(LinearSpec { k, n, flat_input: false }, &data).unwrap();
    let mut file = support::container(&g, &[1, k, 1, 1], &[1, n, 1, 1], "Conv", &Profile::own());
    assert!(Graph::from_dxnn(&file).is_ok());
    let commands = dxcc_command::decode(file.section(RMAP).unwrap()).unwrap();
    let at = commands.iter().position(|c| c.get(0) == 0x2008 && c.get(139) != 0).expect("no tile stores the one before it");
    let (result, weights) = (commands[at].get(120) >> 16 & 0xff, commands[at].get(133));
    for source in [0x400_0000 + (result << 11), weights] {
        let mut edited = commands.clone();
        edited[at].set(143, source);
        file.set_section(RMAP, Kind::Bytes, dxcc_command::encode(&mut edited, true));
        let error = Graph::from_dxnn(&file).err().expect("the overlap is accepted");
        assert!(matches!(&error, Error::Command { command, word: 143, reason } if *command == at && reason.contains("overlap")), "{error}");
    }
}

#[test]
fn activation_product_quantizes_like_the_arithmetic() {
    use dxcc_target::m1a_cnn::{mul24, t15};
    use dxcc_target::m1a_graph::{GraphBuilder, Pwl};

    let ch = 256;
    let mut g = GraphBuilder::new(ch);
    g.set_total_input(2 * ch).unwrap();
    let a = g.alloc_f32(ch).unwrap();
    let b = g.alloc_f32(ch).unwrap();
    let q = g.alloc_i8(ch).unwrap();
    g.input_copy_slice(0, ch, 1.0, a).unwrap();
    g.input_copy_slice((ch / 16) as u32, ch, 1.0, b).unwrap();
    let mut pwl = Pwl::linear(1.0);
    pwl.slope[..8].fill(0.25);
    g.act_mul_quant(a, b, &pwl, 1.0, q).unwrap();
    let out = g.output();
    g.dequant(q, 1.0, 0.0, out).unwrap();
    let npu = g.finish().unwrap();
    let file = support::container(&npu, &[1, 2 * ch], &[1, ch], "Gemm", &Profile::own());
    let graph = Graph::from_dxnn(&file).unwrap();
    let x: Vec<f32> = (0..2 * ch).map(|i| ((i % 29) as f32 - 14.0) * 0.5).collect();
    let y = graph.run(&x).unwrap();
    assert_eq!(y.len(), ch);
    for i in 0..ch {
        let av = t15(x[i]);
        let bv = t15(x[ch + i]);
        let act = mul24(av, if av < 0.0 { 0.25 } else { 1.0 });
        let want = mul24(act, bv).round_ties_even().clamp(-128.0, 127.0);
        assert_eq!(y[i], want, "channel {i}");
    }
}

#[test]
fn large_legacy_pixel_input_stays_in_its_bank() {
    use dxcc_target::m1a_graph::{FfnStage, Pwl, TwoPlaneFfn, two_plane_ffn_until};

    let (d, f) = (16448, 64);
    let q13 = vec![1i8; 2 * f * d];
    let s13 = vec![0.01f32; 2 * f];
    let q2 = vec![1i8; d * f];
    let s2 = vec![0.01f32; d];
    let silu = Pwl::linear(1.0);
    let m = TwoPlaneFfn {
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
        device_split: false,
        one_plane_in: false,
        one_plane_down: false,
        wbits: [8, 8],
        compact_ops: false,
    };
    let g = two_plane_ffn_until(&m, FfnStage::GateUp).unwrap();
    let output_bytes = g.memory.iter().find(|r| r.name == "OUTPUT").unwrap().size;
    Program::decode(&g.rmap, InputKind::F32, g.input.size, output_bytes, g.weight.len()).unwrap();
}

#[test]
fn temporal_steps_drain_and_reload_bit_match_host_model_bit_exact() {
    use dxcc_target::m1a_check::unverified;
    use dxcc_target::m1a_conv::conv_steps;

    // 1D stride-2 3x3 convolution hitting temporal_steps with 2 output-channel tiles x 2 column
    // tiles (4 steps), verified bit-exact in dxcc-sim for both FP32 output and INT8 output.
    let spec = ConvSpec { c: 1024, n: 128, h: 1, w: 260, k: 3, s: 2, depthwise: false };
    for int8_out in [false, true] {
        let steps = conv_steps(spec, false, int8_out).unwrap();
        assert_eq!(steps.len(), 4, "int8_out={int8_out}");
        assert!(steps[0].single(), "int8_out={int8_out}");

        let cnn = if int8_out {
            let tail = ConvSpec { c: 128, n: 64, h: 1, w: 130, k: 1, s: 1, depthwise: false };
            cnn_graph(
                vec![image(1024, 1, 260, -3.0), image(128, 1, 130, -5.0), Image { fp32: true, ..image(64, 1, 130, 0.0) }],
                vec![noise_conv(0, 1, spec, -5.0, true), noise_conv(1, 2, tail, 0.0, false)],
            )
        } else {
            cnn_graph(
                vec![image(1024, 1, 260, -3.0), Image { fp32: true, ..image(128, 1, 130, 0.0) }],
                vec![noise_conv(0, 1, spec, 0.0, false)],
            )
        };
        let cmds = run_cnn(&cnn);
        assert_eq!(unverified(&cmds), Vec::<String>::new(), "int8_out={int8_out}");

        let layer_cmds: Vec<_> = cmds.iter().filter(|c| c.high(2) == 3).collect();
        assert_eq!(layer_cmds.len(), 8, "int8_out={int8_out}");
        assert!(layer_cmds.iter().step_by(2).all(|c| c.get(139) == 0), "int8_out={int8_out}: compute must not attach store");
        assert_eq!(layer_cmds[1].get(125), 0);
        assert_eq!(layer_cmds[3].get(125), 0);
        assert_eq!(layer_cmds[5].get(125), 0);
        assert_eq!(layer_cmds[7].get(125), 2);
        assert_eq!(layer_cmds[2].get(125) & 4, 4, "int8_out={int8_out}: step before tile reload must set w125 bit 2");
    }
}
