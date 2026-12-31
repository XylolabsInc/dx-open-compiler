// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Integration and round-trip tests for `dxcc-pack` (`xylo_ext` and `.dxpack` DXPK v1).

use dxcc_container::Dxnn;
use dxcc_emit::{Options, Profile, compile_graph};
use dxcc_pack::*;
use dxcc_quant::{MinMaxCalibrator, weight_quantizer};
use std::borrow::Cow;

fn compile_real_dxnn(k: usize, n: usize, seed: u64) -> Dxnn {
    let mut state = seed;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * 0.25
    };
    let w: Vec<f32> = (0..n * k).map(|_| next_f32()).collect();
    let b: Vec<f32> = (0..n).map(|_| next_f32() * 0.1).collect();
    let onnx = dxcc_onnx::linear_model(k, n, &w, Some(&b), true, 18);
    let graph = dxcc_onnx::from_model(&dxcc_onnx::decode_model(&onnx).expect("decode onnx")).expect("load onnx");
    let samples: Vec<Vec<f32>> = (0..4).map(|_| (0..k).map(|_| next_f32() * 4.0).collect()).collect();
    let tg = dxcc_target::by_name("M1A").expect("M1A target");
    let wq = weight_quantizer("minmax").expect("minmax quantizer");
    let mut cal = MinMaxCalibrator::default();
    let opts = Options { weights: wq.as_ref(), profile: Profile::default(), calib_method: "minmax".into() };
    let (dxnn, _) = compile_graph(tg.as_ref(), &graph, &samples, &mut cal, &opts).expect("compile graph");
    dxnn
}

fn sample_full_xylo_ext() -> XyloExt {
    XyloExt {
        version: XYLO_EXT_VERSION,
        quant: Some(QuantExt {
            default_bits: Some(WeightBits::W6),
            two_plane_residual: true,
            blocks: vec![
                QuantBlock {
                    name: "l00_gate_up".into(),
                    cmd_range: Some([0, 3]),
                    tile_indices: vec![0, 1, 2],
                    weight_bits: WeightBits::W4,
                    act_bits: Some(8),
                    two_plane_residual: true,
                    group_size: Some(64),
                    scales: vec![0.015, 0.022],
                    zero_points: vec![0, 0],
                },
                QuantBlock {
                    name: "l00_down".into(),
                    cmd_range: Some([4, 7]),
                    tile_indices: vec![3, 4],
                    weight_bits: WeightBits::W6,
                    act_bits: Some(8),
                    two_plane_residual: false,
                    group_size: Some(128),
                    scales: vec![0.031],
                    zero_points: vec![0],
                },
            ],
            outliers: vec![OutlierChannelSpec {
                tensor: "l00_down.weight".into(),
                channel_indices: vec![7, 63, 129],
                scales: vec![1.5, 2.25, 0.9],
                zero_points: vec![],
                host_tensor_ref: Some("l00_down_outliers.f16".into()),
            }],
            per_group: Some(GroupQuantSpec {
                group_size: 64,
                symmetric: true,
                scales: vec![0.02, 0.03],
                zero_points: vec![0, 0],
                input_scales: vec![1.0, 0.8],
                bias: vec![0.0, 0.1],
            }),
            method: Some("plus".into()),
            imatrix: Some(ImatrixRef {
                sha256: "0".repeat(64),
                format: "gguf".into(),
                datasets: vec!["calibration.txt".into()],
                chunk_count: Some(256),
                chunk_size: Some(512),
                entries: vec!["blk.0.ffn_gate.weight".into(), "blk.0.ffn_up.weight".into()],
            }),
            calibration: Some("wikitext-2 train 48 x 512".into()),
        }),
        io_hints: Some(IoHints {
            rgb_normalize: Some(RgbNormalizeHint {
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
                scale: 1.0 / 255.0,
                bgr: false,
                output_layout: TensorLayout::Nhwc,
                nhwc_stride_bytes: Some(64),
                letterbox: Some(LetterboxHint { target_width: 640, target_height: 640, pad_value: 114, stride_align: 32 }),
            }),
            yolo: Some(YoloHint {
                anchor_free: true,
                num_classes: 80,
                reg_max: 16,
                strides: vec![8, 16, 32],
                conf_threshold: 0.25,
                iou_threshold: 0.45,
                max_detections: 300,
                input_width: 640,
                input_height: 640,
                class_agnostic: false,
            }),
            classification: Some(ClassificationHint { apply_softmax: true, top_k: 5, temperature: 1.0 }),
            audio_mel: Some(AudioMelHint {
                sample_rate: 16000,
                n_fft: 400,
                hop_length: 160,
                win_length: 400,
                n_mels: 80,
                f_min: 0.0,
                f_max: 8000.0,
                log_floor: 1e-10,
                center: true,
            }),
        }),
        hybrid_dag: Some(HybridDag {
            inputs: vec![DagTensorSpec { name: "x".into(), dtype: HostDType::F32, shape: vec![1, 64] }],
            outputs: vec![DagTensorSpec { name: "probs".into(), dtype: HostDType::F32, shape: vec![1, 64] }],
            nodes: vec![
                DagNode {
                    id: "norm0".into(),
                    op: DagOp::RmsNorm { eps: 1e-5, weight_tensor: Some("norm0.f32".into()) },
                    inputs: vec!["x".into()],
                    outputs: vec!["x_norm".into()],
                },
                DagNode {
                    id: "npu0".into(),
                    op: DagOp::NpuGraph { graph_name: "npu_0".into() },
                    inputs: vec!["x_norm".into()],
                    outputs: vec!["h0".into()],
                },
                DagNode {
                    id: "sm".into(),
                    op: DagOp::Softmax { axis: -1, temperature: 1.0 },
                    inputs: vec!["h0".into()],
                    outputs: vec!["probs".into()],
                },
            ],
        }),
        exec_chain: Some(ExecChainSpec {
            abi_version: 4,
            max_chain: 8,
            steps: vec![
                ChainStep {
                    step_id: 0,
                    graph_name: "npu_0".into(),
                    schedule: CoreSchedule::SingleCore,
                    skip_in: false,
                    skip_out: true,
                    spin_us: Some(500),
                },
                ChainStep {
                    step_id: 1,
                    graph_name: "npu_1".into(),
                    schedule: CoreSchedule::ThreeCoreBatch { batch_group: "head".into() },
                    skip_in: true,
                    skip_out: false,
                    spin_us: Some(500),
                },
            ],
            aliases: vec![BufferAlias {
                src_step: 0,
                src_output_offset: 0,
                dst_step: 1,
                dst_input_offset: 0,
                byte_len: 4096,
                zero_copy: true,
            }],
            async_pipeline: Some(AsyncPipelineSpec { stages: 2, num_cores: 3, use_exec_submit: true, use_exec_chain: true }),
        }),
        metadata: Default::default(),
    }
}

#[test]
fn header_and_toc_exact_wire_sizes() {
    let hdr = DxPackHeader {
        version: DXPK_VERSION,
        flags: FLAG_HAS_SHA256 | FLAG_HAS_SHARED_WEIGHT_POOL,
        manifest_offset: 4096,
        manifest_size: 256,
        manifest_crc32: 0x1234_5678,
        toc_count: 1,
        toc_offset: HEADER_SIZE as u64,
        payload_offset: 8192,
        total_size: 12288,
        header_crc32: 0,
        toc_crc32: 0xdead_beef,
    };
    let enc = hdr.encode();
    assert_eq!(enc.len(), 64);
    let dec = DxPackHeader::decode(&enc).unwrap();
    assert_eq!(dec.version, DXPK_VERSION);
    assert_eq!(dec.manifest_offset, 4096);
    assert_eq!(dec.toc_crc32, 0xdead_beef);

    let mut bad = enc;
    bad[10] ^= 0x01;
    assert!(DxPackHeader::decode(&bad).is_err());

    let toc = TocEntry {
        section_id: 0,
        kind: SectionKind::WeightPool,
        compression: Compression::Lz4,
        flags: TOC_FLAG_PAGE_ALIGNED,
        file_offset: 8192,
        stored_size: 1024,
        uncompressed_size: 4096,
        stored_crc32: 0xaaaa_bbbb,
        uncompressed_crc32: 0xcccc_dddd,
        sha256: sha256_bytes(b"weights"),
    };
    let t_enc = toc.encode();
    assert_eq!(t_enc.len(), 96);
    assert_eq!(TocEntry::decode(&t_enc).unwrap(), toc);
}

#[test]
fn xylo_ext_inject_roundtrip_and_byte_exact_strip() {
    let mut base = compile_real_dxnn(64, 128, 7);
    let orig_bytes = base.to_bytes();

    // Absent xylo_ext -> None and untouched round-trip.
    assert!(read_xylo_ext_from_bytes(&orig_bytes).unwrap().is_none());
    assert_eq!(Dxnn::from_bytes(&orig_bytes).unwrap().to_bytes(), orig_bytes);

    // Attach full xylo_ext and verify standard dxcc-container still reads & round-trips cleanly.
    let ext = sample_full_xylo_ext();
    let with_ext_bytes = attach_xylo_ext_bytes(&orig_bytes, &ext).unwrap();
    assert!(with_ext_bytes.len() > orig_bytes.len());

    let mut parsed = Dxnn::from_bytes(&with_ext_bytes).unwrap();
    assert_eq!(parsed.to_bytes(), with_ext_bytes);
    assert_eq!(read_xylo_ext(&parsed).unwrap(), Some(ext));

    // Existing compiled sections remain byte-for-byte identical.
    let base_ref = Dxnn::from_bytes(&orig_bytes).unwrap();
    assert_eq!(
        parsed.section(&["compiled_data", "M1A_4K", "npu_0", "rmap"]),
        base_ref.section(&["compiled_data", "M1A_4K", "npu_0", "rmap"])
    );
    assert_eq!(
        parsed.section(&["compiled_data", "M1A_4K", "npu_0", "weight"]),
        base_ref.section(&["compiled_data", "M1A_4K", "npu_0", "weight"])
    );

    // Stripping xylo_ext restores the original compiled .dxnn byte-for-byte.
    assert!(strip_xylo_ext(&mut parsed));
    assert!(!strip_xylo_ext(&mut parsed));
    assert_eq!(parsed.to_bytes(), orig_bytes);
}

#[test]
fn xylo_ext_rejects_cyclic_dag_and_bad_chain() {
    let mut ext = sample_full_xylo_ext();
    ext.hybrid_dag = Some(HybridDag {
        inputs: vec![DagTensorSpec { name: "x".into(), dtype: HostDType::F32, shape: vec![1, 4] }],
        outputs: vec![DagTensorSpec { name: "b".into(), dtype: HostDType::F32, shape: vec![1, 4] }],
        nodes: vec![
            DagNode {
                id: "n0".into(),
                op: DagOp::Softmax { axis: -1, temperature: 1.0 },
                inputs: vec!["b".into()],
                outputs: vec!["a".into()],
            },
            DagNode {
                id: "n1".into(),
                op: DagOp::Softmax { axis: -1, temperature: 1.0 },
                inputs: vec!["a".into()],
                outputs: vec!["b".into()],
            },
        ],
    });
    assert!(validate_xylo_ext(&ext).is_err());

    let mut ext2 = sample_full_xylo_ext();
    ext2.exec_chain.as_mut().unwrap().aliases[0].dst_step = 99;
    assert!(validate_xylo_ext(&ext2).is_err());
}

#[test]
fn shared_weight_pool_deduplicates_prefill_and_decode_graphs() {
    let mut g_prefill128 = compile_real_dxnn(64, 128, 42);
    attach_xylo_ext(&mut g_prefill128, &sample_full_xylo_ext()).unwrap();

    // Clone the same compiled graph to simulate prefill_32, prefill_8, decode_1 sharing identical weights.
    let g_prefill32 = Dxnn::from_bytes(&g_prefill128.to_bytes()).unwrap();
    let g_prefill8 = Dxnn::from_bytes(&g_prefill128.to_bytes()).unwrap();
    let g_decode1 = Dxnn::from_bytes(&g_prefill128.to_bytes()).unwrap();

    // And a distinct graph with different weights.
    let g_head = compile_real_dxnn(64, 128, 99);

    let orig_w0 = g_prefill128.section(&["compiled_data", "M1A_4K", "npu_0", "weight"]).unwrap().to_vec();
    let orig_w_head = g_head.section(&["compiled_data", "M1A_4K", "npu_0", "weight"]).unwrap().to_vec();
    assert_ne!(orig_w0, orig_w_head);

    let mut arch = ArchSpec::minimal(ArchFamily::Qwen3, "Qwen3-test");
    arch.num_layers = 1;
    arch.hidden_size = 64;
    arch.num_attention_heads = 4;
    arch.num_kv_heads = 2;
    arch.head_dim = 16;

    let mut b = DxPackBuilder::new("qwen3-test", arch);
    b.add_dxnn_graph("prefill_128", GraphRole::Prefill { seq_len: 128 }, &g_prefill128).unwrap();
    b.add_dxnn_graph("prefill_32", GraphRole::Prefill { seq_len: 32 }, &g_prefill32).unwrap();
    b.add_dxnn_graph("prefill_8", GraphRole::Prefill { seq_len: 8 }, &g_prefill8).unwrap();
    b.add_dxnn_graph("decode_1", GraphRole::Decode, &g_decode1).unwrap();
    b.add_dxnn_graph("lm_head_0", GraphRole::LmHead { shard: 0 }, &g_head).unwrap();
    b.add_host_tensor("embed.bf16", HostDType::Bf16, vec![16, 64], HostTensorRole::Embedding, vec![0x3c; 16 * 64 * 2]).unwrap();
    b.set_tokenizer(br#"{"version":"1.0"}"#.to_vec());
    b.set_chat_template(b"{% for m in messages %}{{ m.content }}{% endfor %}".to_vec());

    let (bytes, report) = b.build().unwrap();
    assert_eq!(report.graph_count, 5);
    assert_eq!(report.direct_alias_saved_bytes, (orig_w0.len() * 3) as u64);
    assert_eq!(report.dedup_saved_bytes, (orig_w0.len() * 3) as u64);

    let reader = DxPackReader::from_bytes(bytes).unwrap();
    let val = DxPackValidator::validate(&reader, true);
    assert!(val.ok, "validation issues: {:?}", val.issues);

    // Every section is 4 KiB aligned and uncompressed reads are zero-copy Cow::Borrowed.
    for entry in reader.toc() {
        assert_eq!(entry.file_offset % PAGE_ALIGN, 0);
        let data = reader.read_section(entry.section_id).unwrap();
        assert!(matches!(data, Cow::Borrowed(_)));
    }

    // All four shared-weight graphs alias the exact same pool offset.
    let m = reader.manifest();
    let off0 = m.graphs[0].weight_refs[0].pool_offset;
    for g in m.graphs.iter().take(4) {
        assert_eq!(g.weight_refs.len(), 1);
        assert!(g.weight_refs[0].direct_alias);
        assert_eq!(g.weight_refs[0].pool_offset, off0);
    }
    assert_ne!(m.graphs[4].weight_refs[0].pool_offset, off0);

    // Byte-exact weight & DXNN reconstruction.
    assert_eq!(reader.reconstruct_graph_weight("decode_1").unwrap(), orig_w0);
    assert_eq!(reader.reconstruct_graph_weight("lm_head_0").unwrap(), orig_w_head);
    let mut rebuilt = reader.reconstruct_dxnn("prefill_128").unwrap();
    let rebuilt_bytes = rebuilt.to_bytes();
    let reparsed = Dxnn::from_bytes(&rebuilt_bytes).unwrap();
    assert_eq!(read_xylo_ext(&reparsed).unwrap(), Some(sample_full_xylo_ext()));
}

#[test]
fn partial_chunk_dedup_saves_bytes_and_reconstructs_exact() {
    let mut pool = SharedWeightPool::with_chunk_size(0, "p", 256);
    let mut blob_a = vec![0x11u8; 512];
    blob_a[256..512].fill(0x22);
    let mut blob_b = vec![0x11u8; 512];
    blob_b[256..512].fill(0x33);

    let refs_a = pool.add_weight_blob(&blob_a, &[4]);
    let refs_b = pool.add_weight_blob(&blob_b, &[4]);
    assert_eq!(refs_a.len(), 1);
    assert!(refs_a[0].direct_alias);
    assert_eq!(refs_b.len(), 2);
    assert_eq!(pool.bytes().len(), 768);
    assert_eq!(reconstruct_weight_blob(pool.bytes(), &refs_a, 512).unwrap(), blob_a);
    assert_eq!(reconstruct_weight_blob(pool.bytes(), &refs_b, 512).unwrap(), blob_b);
}

#[test]
fn compression_roundtrip_and_corruption_detection() {
    let g = compile_real_dxnn(64, 64, 11);
    let host = vec![0x42u8; 16384];

    for codec in [Compression::None, Compression::Lz4, Compression::Zstd] {
        let mut b = DxPackBuilder::new("comp-test", ArchSpec::minimal(ArchFamily::Llama, "llama-tiny")).compression(codec);
        b.add_dxnn_graph("decode_1", GraphRole::Decode, &g).unwrap();
        b.add_host_tensor("norms.f32", HostDType::F32, vec![4096], HostTensorRole::Norm, host.clone()).unwrap();
        let (bytes, _) = b.build().unwrap();

        let reader = DxPackReader::from_bytes(bytes.clone()).unwrap();
        let val = DxPackValidator::validate(&reader, true);
        assert!(val.ok, "codec {codec:?} issues: {:?}", val.issues);
        assert_eq!(reader.host_tensor_bytes("norms.f32").unwrap().as_ref(), host.as_slice());

        if codec != Compression::None {
            assert!(reader.header().flags & FLAG_HAS_COMPRESSION != 0);
            assert!(bytes.len() < 16384 + 16384);
        }

        // Corrupt a payload byte -> must fail CRC validation.
        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xff;
        let bad_reader = DxPackReader::from_bytes(corrupted).unwrap();
        let bad_val = DxPackValidator::validate(&bad_reader, true);
        assert!(!bad_val.ok);

        // Corrupt a manifest byte -> rejected on open.
        let mut bad_manifest = bytes.clone();
        let m_off = reader.header().manifest_offset as usize;
        bad_manifest[m_off + 2] ^= 0x55;
        assert!(DxPackReader::from_bytes(bad_manifest).is_err());

        // Corrupt a TOC byte -> rejected on open.
        let mut bad_toc = bytes;
        bad_toc[HEADER_SIZE + 8] ^= 0x01;
        assert!(DxPackReader::from_bytes(bad_toc).is_err());
    }
}

#[test]
fn convert_dir_roundtrip_lfm3_and_dims_zoo() {
    let base = std::env::temp_dir().join(format!("dxcc_pack_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);

    // 1. LFM3 layout.txt + pack/ + graphs/
    let lfm3_dir = base.join("lfm3-model");
    std::fs::create_dir_all(lfm3_dir.join("pack")).unwrap();
    std::fs::create_dir_all(lfm3_dir.join("graphs")).unwrap();
    std::fs::write(lfm3_dir.join("pack/layout.txt"), "lfm3 1 18 1\n").unwrap();
    std::fs::write(lfm3_dir.join("pack/embed.bf16"), vec![0u8; 512]).unwrap();
    std::fs::write(lfm3_dir.join("pack/host.f32"), vec![0u8; 256]).unwrap();
    std::fs::write(lfm3_dir.join("pack/tokenizer.json"), br#"{"model":{}}"#).unwrap();
    std::fs::write(lfm3_dir.join("pack/chat_template.jinja"), b"{{ bos_token }}").unwrap();

    let mut g = compile_real_dxnn(64, 64, 5);
    let g_bytes = g.to_bytes();
    std::fs::write(lfm3_dir.join("graphs/l00_ffn.dxnn"), &g_bytes).unwrap();
    std::fs::write(lfm3_dir.join("graphs/p00_ffn.dxnn"), &g_bytes).unwrap();
    std::fs::write(lfm3_dir.join("graphs/head00.dxnn"), &g_bytes).unwrap();

    let out_lfm3 = base.join("lfm3.dxpack");
    let rep = convert_dir_to_dxpack(&lfm3_dir, &out_lfm3, &ConvertOptions { compression: Compression::Lz4, ..Default::default() }).unwrap();
    assert_eq!(rep.graph_count, 3);
    assert!(rep.direct_alias_saved_bytes > 0);

    let r = DxPackReader::open(&out_lfm3).unwrap();
    assert!(DxPackValidator::validate(&r, true).ok);
    assert_eq!(r.manifest().arch.family, ArchFamily::Lfm3);
    assert_eq!(r.manifest().arch.num_layers, 24);
    assert_eq!(r.manifest().arch.short_conv_kernel, Some(7));
    assert!(r.tokenizer_bytes().unwrap().is_some());
    assert!(r.chat_template_bytes().unwrap().is_some());

    // 2. dims.txt + zoo.txt (Lfm2_5 hybrid)
    let zoo_dir = base.join("lfm2.5-mini");
    std::fs::create_dir_all(zoo_dir.join("runtime")).unwrap();
    std::fs::create_dir_all(zoo_dir.join("build/baseline")).unwrap();
    std::fs::write(zoo_dir.join("runtime/dims.txt"), "4 64 128 4 2 16 1024 512 2048 1 1e-5 1 2\n").unwrap();
    std::fs::write(zoo_dir.join("runtime/zoo.txt"), "3 1 0 1 0\n").unwrap();
    std::fs::write(zoo_dir.join("runtime/norms.f32"), vec![1u8; 128]).unwrap();
    std::fs::write(zoo_dir.join("build/baseline/l00_qkv.dxnn"), &g_bytes).unwrap();

    let out_zoo = base.join("zoo.dxpack");
    convert_dir_to_dxpack(&zoo_dir, &out_zoo, &ConvertOptions::default()).unwrap();
    let rz = DxPackReader::open(&out_zoo).unwrap();
    assert!(DxPackValidator::validate(&rz, true).ok);
    assert_eq!(rz.manifest().arch.family, ArchFamily::Lfm2_5);
    assert_eq!(
        rz.manifest().arch.layer_kinds,
        vec![LayerKind::ShortConv, LayerKind::Attention, LayerKind::ShortConv, LayerKind::Attention]
    );
    assert_eq!(rz.manifest().arch.short_conv_kernel, Some(3));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn all_fifteen_arch_families_roundtrip() {
    let families = [
        ArchFamily::Llama,
        ArchFamily::Qwen2,
        ArchFamily::Qwen3,
        ArchFamily::Qwen3_5,
        ArchFamily::Qwen4,
        ArchFamily::Lfm2_5,
        ArchFamily::Lfm3,
        ArchFamily::Gemma4,
        ArchFamily::MiniCpm5,
        ArchFamily::Mistral,
        ArchFamily::Whisper,
        ArchFamily::SenseVoice,
        ArchFamily::Vlm,
        ArchFamily::OpenPilot,
        ArchFamily::Vision,
    ];
    for fam in families {
        let spec = ArchSpec::minimal(fam, format!("{fam:?}"));
        let json = serde_json::to_string(&spec).unwrap();
        let back: ArchSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, spec);
    }
}

#[test]
fn quant_provenance_fields_are_optional_and_checked() {
    // a QuantExt written before method / imatrix / calibration existed reads back and writes the same JSON
    let old =
        r#"{"default_bits":"W6","two_plane_residual":false,"blocks":[{"name":"l00_qkv","weight_bits":"W6","two_plane_residual":false}]}"#;
    let q: QuantExt = serde_json::from_str(old).unwrap();
    assert!(q.method.is_none() && q.imatrix.is_none() && q.calibration.is_none());
    assert_eq!(serde_json::to_string(&q).unwrap(), old);
    // the new fields keep their names on the wire
    let ext = sample_full_xylo_ext();
    let v = serde_json::to_value(ext.quant.as_ref().unwrap()).unwrap();
    assert_eq!(v["method"], "plus");
    assert_eq!(v["imatrix"]["format"], "gguf");
    assert_eq!(v["imatrix"]["chunk_size"], 512);
    assert_eq!(v["imatrix"]["entries"][1], "blk.0.ffn_up.weight");
    assert_eq!(v["calibration"], "wikitext-2 train 48 x 512");
    validate_xylo_ext(&ext).unwrap();
    // a bad hash or format is refused
    for (sha, fmt) in [("ABCD".repeat(16), "gguf"), ("0".repeat(63), "gguf"), ("0".repeat(64), "bin")] {
        let mut bad = ext.clone();
        let im = bad.quant.as_mut().unwrap().imatrix.as_mut().unwrap();
        im.sha256 = sha.clone();
        im.format = fmt.into();
        assert!(validate_xylo_ext(&bad).is_err(), "{sha} {fmt}");
    }
}

fn pack_custom_archive(manifest: &DxPackManifest, sections: &[(SectionKind, Vec<u8>)]) -> Vec<u8> {
    let manifest_bytes = serde_json::to_vec(manifest).unwrap();
    let manifest_crc32 = crc32fast::hash(&manifest_bytes);

    let toc_count = sections.len() as u32;
    let toc_offset = HEADER_SIZE as u64;
    let toc_bytes_len = (toc_count as u64) * (TOC_ENTRY_SIZE as u64);
    let manifest_offset = dxcc_pack::format::align_up(toc_offset + toc_bytes_len, PAGE_ALIGN);
    let payload_offset = dxcc_pack::format::align_up(manifest_offset + manifest_bytes.len() as u64, PAGE_ALIGN);

    let mut cursor = payload_offset;
    let mut toc_entries = Vec::with_capacity(sections.len());
    for (idx, (kind, data)) in sections.iter().enumerate() {
        cursor = dxcc_pack::format::align_up(cursor, PAGE_ALIGN);
        let crc = crc32fast::hash(data);
        toc_entries.push(TocEntry {
            section_id: idx as u32,
            kind: *kind,
            compression: Compression::None,
            flags: TOC_FLAG_PAGE_ALIGNED,
            file_offset: cursor,
            stored_size: data.len() as u64,
            uncompressed_size: data.len() as u64,
            stored_crc32: crc,
            uncompressed_crc32: crc,
            sha256: sha256_bytes(data),
        });
        cursor += data.len() as u64;
    }
    let total_size = cursor;

    let mut toc_raw = Vec::with_capacity(toc_bytes_len as usize);
    for entry in &toc_entries {
        toc_raw.extend_from_slice(&entry.encode());
    }
    let toc_crc32 = crc32fast::hash(&toc_raw);

    let mut flags = FLAG_HAS_SHA256;
    if !manifest.weight_pools.is_empty() {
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
    for (entry, (_, data)) in toc_entries.iter().zip(sections.iter()) {
        out.resize(entry.file_offset as usize, 0);
        out.extend_from_slice(data);
    }
    out.resize(total_size as usize, 0);
    out
}

fn minimal_graph_desc(name: &str, weight_bytes: u32, weight_refs: Vec<WeightSliceRef>) -> BundledGraphDesc {
    BundledGraphDesc {
        name: name.into(),
        role: GraphRole::Decode,
        target: "M1A_4K".into(),
        npu_graph_name: "npu_0".into(),
        rmap_section_id: 0,
        meta_section_id: 1,
        commands: 1,
        rmap_bytes: 64,
        weight_bytes,
        input_bytes: 64,
        output_bytes: 64,
        output_arena: 64,
        inputs: Vec::new(),
        outputs: Vec::new(),
        weight_refs,
        xylo_ext: None,
    }
}

#[test]
fn host_tensor_range_overflow_is_an_error() {
    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "overflow-host-tensor".into(),
        created_by: "test".into(),
        arch: ArchSpec::minimal(ArchFamily::Llama, "tiny"),
        weight_pools: Vec::new(),
        graphs: Vec::new(),
        host_tensors: vec![HostTensorEntry {
            name: "t".into(),
            dtype: HostDType::U8,
            shape: vec![1],
            role: HostTensorRole::Generic,
            section_id: 0,
            offset_in_section: u64::MAX,
            byte_len: 1,
        }],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: Default::default(),
    };
    let bytes = pack_custom_archive(&manifest, &[(SectionKind::HostTensor, vec![0x42u8; 16])]);
    let res = DxPackReader::from_bytes(bytes).and_then(|r| r.host_tensor_bytes("t").map(|b| b.into_owned()));
    assert!(matches!(res, Err(Error::Format(_))), "expected Err(Error::Format(_)) on overflowing host tensor bounds, got {res:?}");
}

#[test]
fn decompression_stops_at_the_declared_size() {
    let lz4_res = dxcc_pack::format::decompress_bytes(&[0x00], Compression::Lz4, usize::MAX);
    assert!(lz4_res.is_err(), "expected Err on untrusted LZ4 uncompressed_size=usize::MAX, got {lz4_res:?}");

    let zeros = vec![0u8; 1 << 20];
    let (codec, zstd_payload) = dxcc_pack::format::compress_bytes(&zeros, Compression::Zstd).unwrap();
    assert_eq!(codec, Compression::Zstd);
    let zstd_res = dxcc_pack::format::decompress_bytes(&zstd_payload, Compression::Zstd, 16);
    assert!(zstd_res.is_err(), "expected Err when zstd output exceeds declared uncompressed_size, got {zstd_res:?}");
}

#[test]
fn weight_slices_come_from_their_own_pools() {
    let pool0 = vec![0xAAu8; 64];
    let pool1 = vec![0xBBu8; 64];
    let mut expected = pool0.clone();
    expected.extend_from_slice(&pool1);

    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "two-pool-weights".into(),
        created_by: "test".into(),
        arch: ArchSpec::minimal(ArchFamily::Llama, "tiny"),
        weight_pools: vec![
            WeightPoolDesc {
                pool_id: 0,
                name: "pool0".into(),
                section_id: 2,
                total_bytes: 64,
                logical_bytes: 64,
                dedup_saved_bytes: 0,
                direct_alias_saved_bytes: 0,
                unique_chunks: 1,
                reused_chunks: 0,
                bitwidths: vec![8],
            },
            WeightPoolDesc {
                pool_id: 1,
                name: "pool1".into(),
                section_id: 3,
                total_bytes: 64,
                logical_bytes: 64,
                dedup_saved_bytes: 0,
                direct_alias_saved_bytes: 0,
                unique_chunks: 1,
                reused_chunks: 0,
                bitwidths: vec![8],
            },
        ],
        graphs: vec![minimal_graph_desc(
            "multi_pool",
            128,
            vec![
                WeightSliceRef { pool_id: 0, pool_offset: 0, graph_weight_offset: 0, byte_len: 64, direct_alias: false },
                WeightSliceRef { pool_id: 1, pool_offset: 0, graph_weight_offset: 64, byte_len: 64, direct_alias: false },
            ],
        )],
        host_tensors: Vec::new(),
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: Default::default(),
    };
    let sections = [
        (SectionKind::GraphRmap, vec![0u8; 64]),
        (SectionKind::GraphMeta, b"{}".to_vec()),
        (SectionKind::WeightPool, pool0),
        (SectionKind::WeightPool, pool1),
    ];
    let bytes = pack_custom_archive(&manifest, &sections);
    let reader = DxPackReader::from_bytes(bytes).unwrap();
    let val = DxPackValidator::validate(&reader, true);
    assert!(val.ok, "two-pool archive should validate cleanly: {:?}", val.issues);

    let actual = reader.reconstruct_graph_weight("multi_pool").unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn validator_rejects_misplaced_weight_slices() {
    let base_sections =
        [(SectionKind::GraphRmap, vec![0u8; 64]), (SectionKind::GraphMeta, b"{}".to_vec()), (SectionKind::WeightPool, vec![0x11u8; 64])];
    let pool_desc = WeightPoolDesc {
        pool_id: 0,
        name: "pool0".into(),
        section_id: 2,
        total_bytes: 64,
        logical_bytes: 64,
        dedup_saved_bytes: 0,
        direct_alias_saved_bytes: 0,
        unique_chunks: 1,
        reused_chunks: 0,
        bitwidths: vec![8],
    };

    // (a) Overflowing sum of weight_ref byte_len (u64::MAX + 1) must report an issue instead of panicking or wrapping.
    let overflow_manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "overflow-weight-refs".into(),
        created_by: "test".into(),
        arch: ArchSpec::minimal(ArchFamily::Llama, "tiny"),
        weight_pools: vec![pool_desc.clone()],
        graphs: vec![minimal_graph_desc(
            "g_overflow",
            0,
            vec![
                WeightSliceRef { pool_id: 0, pool_offset: 0, graph_weight_offset: 0, byte_len: u64::MAX, direct_alias: false },
                WeightSliceRef { pool_id: 0, pool_offset: 0, graph_weight_offset: 0, byte_len: 1, direct_alias: false },
            ],
        )],
        host_tensors: Vec::new(),
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: Default::default(),
    };
    let reader_a = DxPackReader::from_bytes(pack_custom_archive(&overflow_manifest, &base_sections)).unwrap();
    let val_a = DxPackValidator::validate(&reader_a, false);
    assert!(!val_a.ok && !val_a.issues.is_empty(), "expected validation failure for overflowing weight_refs");

    // (b) Out-of-bounds graph_weight_offset must fail validation.
    let bad_offset_manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "bad-graph-offset".into(),
        created_by: "test".into(),
        arch: ArchSpec::minimal(ArchFamily::Llama, "tiny"),
        weight_pools: vec![pool_desc.clone()],
        graphs: vec![minimal_graph_desc(
            "g_oob",
            64,
            vec![WeightSliceRef { pool_id: 0, pool_offset: 0, graph_weight_offset: 1024, byte_len: 64, direct_alias: false }],
        )],
        host_tensors: Vec::new(),
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: Default::default(),
    };
    let reader_b = DxPackReader::from_bytes(pack_custom_archive(&bad_offset_manifest, &base_sections)).unwrap();
    let val_b = DxPackValidator::validate(&reader_b, true);
    assert!(!val_b.ok && !val_b.issues.is_empty(), "expected validation failure for out-of-bounds graph_weight_offset");

    // (c) Overlapping destination slices that sum to weight_bytes must fail validation.
    let overlap_manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "overlap-graph-offset".into(),
        created_by: "test".into(),
        arch: ArchSpec::minimal(ArchFamily::Llama, "tiny"),
        weight_pools: vec![pool_desc],
        graphs: vec![minimal_graph_desc(
            "g_overlap",
            64,
            vec![
                WeightSliceRef { pool_id: 0, pool_offset: 0, graph_weight_offset: 0, byte_len: 32, direct_alias: false },
                WeightSliceRef { pool_id: 0, pool_offset: 0, graph_weight_offset: 0, byte_len: 32, direct_alias: false },
            ],
        )],
        host_tensors: Vec::new(),
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: Default::default(),
    };
    let reader_c = DxPackReader::from_bytes(pack_custom_archive(&overlap_manifest, &base_sections)).unwrap();
    let val_c = DxPackValidator::validate(&reader_c, true);
    assert!(!val_c.ok && !val_c.issues.is_empty(), "expected validation failure for overlapping weight_refs");
}

struct TempDirGuard(std::path::PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build_rich_test_bundle(g_shared: &Dxnn, g_head: &Dxnn) -> DxPackBuilder {
    let mut arch = ArchSpec::minimal(ArchFamily::Qwen3, "Qwen3-xyloq-test");
    arch.num_layers = 2;
    arch.hidden_size = 64;
    arch.intermediate_size = 128;
    arch.num_attention_heads = 4;
    arch.num_kv_heads = 2;
    arch.head_dim = 16;
    arch.rope_theta = 1_000_000.0;
    arch.norm_eps = 1e-5;
    arch.rope_scaling = Some(RopeScaling {
        kind: "linear".into(),
        factor: 2.5,
        low_freq_factor: Some(1.0),
        high_freq_factor: Some(4.0),
        original_max_position_embeddings: Some(4096),
    });

    let ext = sample_full_xylo_ext();
    let norms: Vec<f32> = vec![1.0, -2.5, 3.25, 0.5];
    let norm_bytes: Vec<u8> = norms.iter().flat_map(|v| v.to_le_bytes()).collect();
    let non_finite: Vec<u8> = [f32::NEG_INFINITY, 0.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut b = DxPackBuilder::new("qwen3-xyloq", arch);
    b.set_metadata("source_dims.txt", "2 64 128 4 2 16 1024\nsecond line\twith tab");
    b.add_dxnn_graph("prefill_128", GraphRole::Prefill { seq_len: 128 }, g_shared).unwrap();
    b.add_dxnn_graph("decode_1", GraphRole::Decode, g_shared).unwrap();
    b.add_dxnn_graph("lm_head_0", GraphRole::LmHead { shard: 0 }, g_head).unwrap();
    b.add_host_tensor("norms.f32", HostDType::F32, vec![4], HostTensorRole::Norm, norm_bytes).unwrap();
    b.add_host_tensor("embed.bf16", HostDType::Bf16, vec![8, 64], HostTensorRole::Embedding, vec![0x3c; 8 * 64 * 2]).unwrap();
    b.add_host_tensor("raw_blob.bin", HostDType::Raw, vec![4], HostTensorRole::Generic, vec![0xde, 0xad, 0xbe, 0xef]).unwrap();
    b.add_host_tensor("mask.f32", HostDType::F32, vec![2], HostTensorRole::Generic, non_finite).unwrap();
    b.add_host_tensor("empty.u8", HostDType::U8, vec![0], HostTensorRole::Generic, Vec::new()).unwrap();
    b.add_host_tensor("../weird name:0/t.i8", HostDType::I8, vec![4], HostTensorRole::Generic, vec![1, 2, 3, 4]).unwrap();
    b.set_tokenizer(br#"{"version":"1.0","vocab":{"hello":0}}"#.to_vec());
    b.set_chat_template(b"{% for m in messages %}\n{{ m.content }}\n{% endfor %}".to_vec());
    b.set_hybrid_dag(ext.hybrid_dag.unwrap()).unwrap();
    b.set_exec_chain(ext.exec_chain.unwrap()).unwrap();
    b
}

#[test]
fn xyloq_roundtrip_matches_native_dxpack_losslessly() {
    let dir = TempDirGuard::new("dxcc_pack_xyloq_rt");
    let mut g_shared = compile_real_dxnn(64, 128, 42);
    attach_xylo_ext(&mut g_shared, &sample_full_xylo_ext()).unwrap();
    let g_head = compile_real_dxnn(64, 128, 99);

    let native_path = dir.0.join("bundle.dxpack");
    let xyloq_path = dir.0.join("bundle.xyloq");

    let native_rep = build_rich_test_bundle(&g_shared, &g_head).write_to_file(&native_path).unwrap();
    let xyloq_rep = build_rich_test_bundle(&g_shared, &g_head).write_to_file(&xyloq_path).unwrap();
    assert_eq!(native_rep.section_count, xyloq_rep.section_count);
    assert_eq!(native_rep.graph_count, xyloq_rep.graph_count);
    assert_eq!(native_rep.host_tensor_count, xyloq_rep.host_tensor_count);
    assert_eq!(native_rep.logical_weight_bytes, xyloq_rep.logical_weight_bytes);
    assert_eq!(native_rep.pooled_weight_bytes, xyloq_rep.pooled_weight_bytes);
    assert_eq!(native_rep.dedup_saved_bytes, xyloq_rep.dedup_saved_bytes);

    // Confirm on-disk file magic.
    assert!(std::fs::read(&native_path).unwrap().starts_with(DXPK_MAGIC));
    assert!(dx_pack::xyloq_layout::has_xyloq_magic(&std::fs::read(&xyloq_path).unwrap()));

    // Verify directly with xyloq::Reader that row types, names, and assets follow the documented layout.
    let raw_xq = xyloq::Reader::open(&xyloq_path).unwrap();
    raw_xq.verify().unwrap();
    assert_eq!(raw_xq.row(dx_pack::xyloq_layout::MANIFEST_ROW).unwrap().dtype, "blob");
    assert!(raw_xq.manifest()["assets"].get(dx_pack::xyloq_layout::MANIFEST_ASSET_ID).is_some());
    assert!(raw_xq.manifest()["assets"].get(dx_pack::xyloq_layout::TOKENIZER_ASSET_ID).is_some());
    assert!(raw_xq.manifest()["assets"].get(dx_pack::xyloq_layout::CHAT_TEMPLATE_ASSET_ID).is_some());
    let norms_row = raw_xq.rows().find(|r| r.name.ends_with("norms.f32")).unwrap();
    assert_eq!(norms_row.dtype, "f32");
    assert_eq!(norms_row.shape().collect::<Vec<_>>(), vec![4]);
    let mask_row = raw_xq.rows().find(|r| r.name.ends_with("mask.f32")).unwrap();
    assert_eq!(mask_row.dtype, "blob");

    // Compiler reader round-trip comparison.
    let comp_native = DxPackReader::open(&native_path).unwrap();
    let comp_xq = DxPackReader::open(&xyloq_path).unwrap();
    assert!(!comp_native.is_xyloq());
    assert!(comp_xq.is_xyloq());
    assert!(DxPackValidator::validate(&comp_xq, true).ok);
    assert_eq!(comp_native.manifest(), comp_xq.manifest());
    assert_eq!(comp_native.toc().len(), comp_xq.toc().len());
    for i in 0..comp_native.toc().len() as u32 {
        assert_eq!(comp_native.read_section(i).unwrap().as_ref(), comp_xq.read_section(i).unwrap().as_ref());
    }
    for g in ["prefill_128", "decode_1", "lm_head_0"] {
        assert_eq!(comp_native.reconstruct_graph_weight(g).unwrap(), comp_xq.reconstruct_graph_weight(g).unwrap());
        assert_eq!(comp_native.reconstruct_dxnn(g).unwrap().to_bytes(), comp_xq.reconstruct_dxnn(g).unwrap().to_bytes());
    }
    for t in ["norms.f32", "embed.bf16", "raw_blob.bin", "mask.f32", "empty.u8", "../weird name:0/t.i8"] {
        assert_eq!(comp_native.host_tensor_bytes(t).unwrap().as_ref(), comp_xq.host_tensor_bytes(t).unwrap().as_ref());
    }
    assert_eq!(
        comp_native.tokenizer_bytes().unwrap().map(Cow::into_owned),
        comp_xq.tokenizer_bytes().unwrap().map(Cow::into_owned)
    );
    assert_eq!(
        comp_native.chat_template_bytes().unwrap().map(Cow::into_owned),
        comp_xq.chat_template_bytes().unwrap().map(Cow::into_owned)
    );

    // Runtime reader (dx-pack) round-trip comparison, including magic detection under a .dxpack extension.
    let disguised_path = dir.0.join("disguised.dxpack");
    std::fs::copy(&xyloq_path, &disguised_path).unwrap();
    let rt_native = dx_pack::DxPackArchive::open(&native_path).unwrap();
    for xq_file in [&xyloq_path, &disguised_path] {
        let rt_xq = dx_pack::DxPackArchive::open(xq_file).unwrap();
        assert!(rt_xq.is_xyloq());
        assert!(rt_xq.verify(true).ok);
        assert_eq!(rt_native.manifest(), rt_xq.manifest());
        assert_eq!(rt_native.toc().len(), rt_xq.toc().len());
        for i in 0..rt_native.toc().len() as u32 {
            assert_eq!(rt_native.section_bytes(i).unwrap().as_ref(), rt_xq.section_bytes(i).unwrap().as_ref());
        }
        for g in ["prefill_128", "decode_1", "lm_head_0"] {
            assert_eq!(rt_native.graph_rmap_bytes(g).unwrap().as_ref(), rt_xq.graph_rmap_bytes(g).unwrap().as_ref());
            assert_eq!(rt_native.graph_weight_bytes(g).unwrap(), rt_xq.graph_weight_bytes(g).unwrap());
        }
        for t in ["norms.f32", "embed.bf16", "raw_blob.bin", "mask.f32", "empty.u8", "../weird name:0/t.i8"] {
            assert_eq!(rt_native.host_tensor_bytes(t).unwrap().as_ref(), rt_xq.host_tensor_bytes(t).unwrap().as_ref());
        }
        assert_eq!(rt_native.host_tensor_f32("norms.f32").unwrap(), rt_xq.host_tensor_f32("norms.f32").unwrap());
        assert_eq!(
            rt_native.tokenizer_bytes().unwrap().map(Cow::into_owned),
            rt_xq.tokenizer_bytes().unwrap().map(Cow::into_owned)
        );
        assert_eq!(
            rt_native.chat_template_bytes().unwrap().map(Cow::into_owned),
            rt_xq.chat_template_bytes().unwrap().map(Cow::into_owned)
        );
    }
}

#[test]
fn convert_dir_writes_xyloq_identical_to_dxpack() {
    let dir = TempDirGuard::new("dxcc_pack_convert_xyloq");
    let model_dir = dir.0.join("lfm3-model");
    std::fs::create_dir_all(model_dir.join("pack")).unwrap();
    std::fs::create_dir_all(model_dir.join("graphs")).unwrap();
    std::fs::write(model_dir.join("pack/layout.txt"), "lfm3 1 18 1\n").unwrap();
    std::fs::write(model_dir.join("pack/embed.bf16"), vec![0x3cu8; 512]).unwrap();
    std::fs::write(model_dir.join("pack/host.f32"), [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();
    std::fs::write(model_dir.join("pack/tokenizer.json"), br#"{"model":{}}"#).unwrap();
    std::fs::write(model_dir.join("pack/chat_template.jinja"), b"{{ bos_token }}").unwrap();

    let mut g = compile_real_dxnn(64, 64, 5);
    let g_bytes = g.to_bytes();
    std::fs::write(model_dir.join("graphs/l00_ffn.dxnn"), &g_bytes).unwrap();
    std::fs::write(model_dir.join("graphs/p00_ffn.dxnn"), &g_bytes).unwrap();

    let out_native = dir.0.join("model.dxpack");
    let out_xyloq = dir.0.join("model.xyloq");
    let opts = ConvertOptions { compression: Compression::Lz4, ..Default::default() };
    convert_dir_to_dxpack(&model_dir, &out_native, &opts).unwrap();
    convert_dir_to_dxpack(&model_dir, &out_xyloq, &opts).unwrap();

    let rt_native = dx_pack::DxPackArchive::open(&out_native).unwrap();
    let rt_xq = dx_pack::DxPackArchive::open(&out_xyloq).unwrap();
    assert!(rt_xq.is_xyloq());
    assert!(rt_xq.verify(true).ok);
    assert_eq!(rt_native.manifest(), rt_xq.manifest());
    for i in 0..rt_native.toc().len() as u32 {
        assert_eq!(rt_native.section_bytes(i).unwrap().as_ref(), rt_xq.section_bytes(i).unwrap().as_ref());
    }
}

#[test]
fn corrupted_xyloq_bundle_is_refused() {
    let dir = TempDirGuard::new("dxcc_pack_xyloq_corrupt");
    let g = compile_real_dxnn(64, 64, 17);
    let path = dir.0.join("valid.xyloq");
    build_rich_test_bundle(&g, &g).write_to_file(&path).unwrap();

    let valid_bytes = std::fs::read(&path).unwrap();
    let raw_xq = xyloq::Reader::open(&path).unwrap();
    let inline_total: u64 = raw_xq.rows().map(|r| r.len.next_multiple_of(4096)).sum();
    let payload_base = raw_xq.file_bytes() - inline_total;
    let manifest_row_pos = (payload_base + raw_xq.row(dx_pack::xyloq_layout::MANIFEST_ROW).unwrap().offset) as usize;
    let norms_row_pos = (payload_base + raw_xq.rows().find(|r| r.name.ends_with("norms.f32")).unwrap().offset) as usize;
    drop(raw_xq);

    // 1. Corrupted payload row -> verify and ranged read fail in both runtime and compiler readers.
    let mut bad_payload = valid_bytes.clone();
    bad_payload[norms_row_pos] ^= 0x5a;
    let bad_payload_path = dir.0.join("bad_payload.xyloq");
    std::fs::write(&bad_payload_path, &bad_payload).unwrap();
    let rt_bad = dx_pack::DxPackArchive::open(&bad_payload_path).unwrap();
    assert!(!rt_bad.verify(true).ok);
    assert!(rt_bad.host_tensor_bytes("norms.f32").is_err());
    let comp_bad = DxPackReader::open(&bad_payload_path).unwrap();
    assert!(!DxPackValidator::validate(&comp_bad, true).ok);
    assert!(comp_bad.host_tensor_bytes("norms.f32").is_err());

    // 2. Corrupted embedded dxpack:manifest row -> rejected immediately on open.
    let mut bad_manifest_row = valid_bytes.clone();
    bad_manifest_row[manifest_row_pos] ^= 0x01;
    let bad_manifest_row_path = dir.0.join("bad_manifest_row.xyloq");
    std::fs::write(&bad_manifest_row_path, &bad_manifest_row).unwrap();
    assert!(dx_pack::DxPackArchive::open(&bad_manifest_row_path).is_err());
    assert!(DxPackReader::open(&bad_manifest_row_path).is_err());

    // 3. Corrupted XyloQ envelope/manifest JSON -> rejected immediately on open.
    let mut bad_envelope = valid_bytes.clone();
    bad_envelope[80] ^= 0x01;
    let bad_envelope_path = dir.0.join("bad_envelope.xyloq");
    std::fs::write(&bad_envelope_path, &bad_envelope).unwrap();
    assert!(dx_pack::DxPackArchive::open(&bad_envelope_path).is_err());
    assert!(DxPackReader::open(&bad_envelope_path).is_err());

    // 4. Truncated XyloQ file -> rejected immediately on open.
    let trunc_path = dir.0.join("truncated.xyloq");
    std::fs::write(&trunc_path, &valid_bytes[..valid_bytes.len() - 64]).unwrap();
    assert!(dx_pack::DxPackArchive::open(&trunc_path).is_err());
    assert!(DxPackReader::open(&trunc_path).is_err());
}
