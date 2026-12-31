// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Backward-compatible `@MMA` `"xylo_ext"` metadata and `.n40pack` (`N40P` v1) unified
//! streaming & MoE bundle format for PCIe NPU card (`npu40-rb`) NPUs.

#![forbid(unsafe_code)]

pub mod error;
pub mod hf_bundle;
pub mod mma;
pub mod n40pack;
pub mod schema;
#[path = "../../../../xylo-npu-runtime/runtime/crates/npu40-ext/src/xyloq_layout.rs"]
pub mod xyloq_layout;

pub use error::{ExtError, Result};
pub use hf_bundle::{PackHfOptions, PackHfSummary, detect_arch_family, pack_hf_bundle_dir};
pub use mma::{
    AttachSummary, attach_xylo_ext, attach_xylo_ext_file, body_tail_slice, extract_xylo_ext,
    extract_xylo_ext_from_n40,
};
pub use n40pack::{
    BundleEntryMeta, CompressionKind, DEFAULT_HOT_EXPERT_DDR_BUDGET, EncodedStreamChunk, EntryKind,
    ExpertEntry, ExpertTable, ExpertTableBuilder, FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1,
    FEATURE_HADAMARD_BLOCK_V1, FEATURE_ONNX_PLAN_V2, FEATURE_ONNX_PLAN_V3, FEATURE_VARIANT_IO_V1,
    FEATURE_W6_PLANES_V1, FLAG_COMPRESSED_CHUNKS, FLAG_HAS_A16_ACTIVATIONS,
    FLAG_HAS_BATCHED_PREFILL, FLAG_HAS_EXPERT_TABLE, FLAG_HAS_HADAMARD_ROTATION,
    FLAG_HAS_STREAM_CHUNKS, FLAG_HAS_XYLO_EXT, HostTensorDtype, MAX_STREAM_CHUNK_BYTES,
    N40P_HEADER_SIZE, N40P_MAGIC, N40P_VERSION, N40P_VERSION_EXTENDED, N40PackBuilder,
    N40PackHeader, N40PackManifest, N40PackReader, N40PackRewrite, N40PackValidator, PAYLOAD_ALIGN,
    StreamChunkDesc, StreamChunkSplitter, StreamChunkTable, TOC_ENTRY_SIZE, TocEntry,
    ValidationReport, align_up, compress_bytes, decompress_bytes, hex_encode, onnx_plan_feature,
    sha256_bytes, verify_xyloq_bundle, write_n40pack_bytes_to_xyloq, write_n40pack_reader_to_xyloq,
};
pub use xyloq_layout::is_xyloq_path;
pub use schema::{
    NPU40_C0_DYN_PARAM_BASE, NPU40_C1_DYN_PARAM_BASE, NPU40_DEFAULT_CARD_DDR_BYTES,
    ArchComponentRef, ArchFamily, AudioMelHint, BitsMapMeta, BitsMapRuleMeta, CardMemoryBudget,
    ClassificationHint, CollectiveOp, DynParamBinding, DynParamCluster, DynParamSlot,
    GptqPriorMeta, HostOpKind, HybridNode, HybridNodeKind, ImatrixMeta, LayerQuantMeta,
    MeshCollectiveSpec, QuantMethodTag, QuantScheme, RgbNormalizeHint, TensorLayout, W6PlanesMeta,
    XYLO_EXT_MMA_KEY, XYLO_EXT_SCHEMA_VERSION, XyloArch, XyloDynParams, XyloExt, XyloHybridGraph,
    XyloIoHints, XyloMesh, XyloQuant, YoloDecodeHint,
};

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_container::{
        NPU40_DRAM_BASE_ADDR, BinBlob, BlobKind, Bundle, CadEntry, ComponentRev, CoreConfig,
        InbEntry, IvgCond, IvgMode, IvgVariant, MmaEntry, N40File, N40Header, RlcGroup, RlcPatch,
        RlcRegion, RlcTargetBlob, RmiEntry, ScatterGatherMap, TARGET_ARCH_NPU40_RB, TailSection,
        TargetLoc, TensorDesc,
    };
    use serde_json::json;
    use std::collections::BTreeMap;

    #[test]
    fn inkling2_architecture_detection_and_serialization() {
        for config in [
            json!({"model_type": "inkling2_loop"}),
            json!({"text_config": {"model_type": "inkling2_loop_text"}}),
            json!({"architectures": ["Inkling2LoopForConditionalGeneration"]}),
        ] {
            assert_eq!(detect_arch_family(&config), ArchFamily::Inkling2Loop);
        }
        let encoded = serde_json::to_value(ArchFamily::Inkling2Loop).unwrap();
        assert_eq!(encoded, json!("Inkling2Loop"));
        assert_eq!(
            serde_json::from_value::<ArchFamily>(encoded).unwrap(),
            ArchFamily::Inkling2Loop
        );
    }

    fn sample_v7(with_mma: bool) -> N40File {
        let mut ipt = TensorDesc {
            name: "input".to_owned(),
            locs: vec![TargetLoc {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x20,
                mem_flags: 0x3f,
                reserved: 0,
                npu_addr: NPU40_DRAM_BASE_ADDR,
            }],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 1, 64],
            logical_shape: [1, 1, 64],
            padded_shape: [1, 1, 64],
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![0.025],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: Some(ScatterGatherMap::build_nhwc_row_map(1, 1, 1, 64)),
        };
        ipt.recompute_checksums();

        let mut opt = ipt.clone();
        opt.name = "output".to_owned();
        opt.locs[0].npu_addr = NPU40_DRAM_BASE_ADDR + 0x1000;
        opt.tensor_flags = 0x2002;
        opt.zero_points = vec![-12];
        opt.recompute_checksums();

        let mma = if with_mma {
            vec![MmaEntry::from_json(
                0x1fe0,
                &json!({
                    "info": {
                        "source": "onnx",
                        "opset": 16,
                        "layerOrder": ["sg1"],
                        "modelInputList": ["input"],
                        "modelOutputList": ["output"]
                    },
                    "provenance": { "targetDevice": "npu40-rb" },
                    "sg1": { "layerName": "sg1", "layerType": "DeepLearning" }
                }),
            )]
        } else {
            Vec::new()
        };

        let loc = |offset| TargetLoc {
            core_id: 1,
            cluster_id: 1,
            mode_mask: 0x20,
            mem_flags: 0x3f,
            reserved: 0,
            npu_addr: NPU40_DRAM_BASE_ADDR + offset,
        };
        let mut file = N40File {
            header: N40Header {
                reserved0: 0,
                format_version: 7,
                target_arch: TARGET_ARCH_NPU40_RB,
                compiler_patch: 0,
                compiler_minor: 1,
                compiler_major: 0,
                flags: 0,
                file_checksum: 0,
                components: vec![ComponentRev {
                    name: "n40c".to_owned(),
                    git_rev: *b"01234567",
                }],
            },
            mma,
            gcx: None,
            bundles: vec![Bundle {
                mta: [0, 0],
                cores: vec![CoreConfig {
                    core_id: 1,
                    cluster_id: 1,
                    mode_mask: 0x20,
                }],
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs: vec![
                    BinBlob::new(
                        BlobKind::Weights,
                        vec![loc(0x2000)],
                        vec![1, 2, 3, 4, 5, 6, 7, 8],
                    ),
                    // One HALT.
                    BinBlob::new(
                        BlobKind::Instructions,
                        vec![loc(0x4000)],
                        vec![0, 0, 0, 0, 0, 0, 0, 0x7c],
                    ),
                ],
                rmi: vec![RmiEntry {
                    id: 16,
                    index: 0,
                    scale: 1.0,
                    zero_point: 0,
                }],
                cad: vec![],
                tail: TailSection::V7Rlc(vec![RlcGroup {
                    regions: vec![RlcRegion {
                        npu_addr: NPU40_DRAM_BASE_ADDR,
                        size: 0x1000,
                        kind: 1,
                    }],
                    patches: vec![RlcPatch {
                        base_addr: NPU40_DRAM_BASE_ADDR,
                        movi_sites: vec![4],
                        dma_load_sites: vec![8],
                        dma_store_sites: vec![],
                    }],
                    target_blobs: vec![RlcTargetBlob {
                        blob_addr: NPU40_DRAM_BASE_ADDR + 0x4000,
                        blob_slot: 0,
                    }],
                }]),
            }],
        };
        file.recompute_checksums();
        file
    }

    fn sample_v8() -> N40File {
        let mut ipt = TensorDesc {
            name: "embeds".to_owned(),
            locs: vec![TargetLoc {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x04,
                mem_flags: 0x3f,
                reserved: 0,
                npu_addr: NPU40_DRAM_BASE_ADDR,
            }],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0089,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 1, 64],
            logical_shape: [1, 1, 64],
            padded_shape: [1, 1, 64],
            dynamic_axes: [-1, 0, -1],
            quant_mode: 0,
            scales: vec![0.01; 64],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: None,
        };
        ipt.recompute_checksums();

        let mut opt = TensorDesc {
            name: "logits".to_owned(),
            locs: vec![TargetLoc {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x04,
                mem_flags: 0x3f,
                reserved: 0,
                npu_addr: NPU40_DRAM_BASE_ADDR + 0x4000,
            }],
            u0: 0,
            u1: 0,
            tensor_flags: 0,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 1, 128],
            logical_shape: [1, 1, 128],
            padded_shape: [1, 1, 128],
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![0.25],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: None,
        };
        opt.recompute_checksums();

        let mut file = N40File {
            header: N40Header {
                reserved0: 0,
                format_version: 8,
                target_arch: TARGET_ARCH_NPU40_RB,
                compiler_patch: 0,
                compiler_minor: 5,
                compiler_major: 1,
                flags: 0,
                file_checksum: 0,
                components: vec![ComponentRev {
                    name: "n40c".to_owned(),
                    git_rev: *b"89abcdef",
                }],
            },
            mma: vec![MmaEntry::from_json(
                0x1fe0,
                &json!({
                    "info": {
                        "source": "onnx",
                        "opset": 17,
                        "layerOrder": ["decoder"],
                        "modelInputList": ["embeds"],
                        "modelOutputList": ["logits"]
                    },
                    "provenance": { "targetDevice": "npu40-rb" }
                }),
            )],
            gcx: Some([0xA5; 20]),
            bundles: vec![Bundle {
                mta: [1, 2],
                cores: vec![CoreConfig {
                    core_id: -2,
                    cluster_id: 1,
                    mode_mask: 0x04,
                }],
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs: vec![BinBlob::new(
                    BlobKind::Weights,
                    vec![TargetLoc {
                        core_id: -2,
                        cluster_id: 1,
                        mode_mask: 0x04,
                        mem_flags: 0x3f,
                        reserved: 0,
                        npu_addr: NPU40_DRAM_BASE_ADDR + 0x8000,
                    }],
                    vec![0x55; 256],
                )],
                rmi: vec![],
                cad: vec![CadEntry {
                    kind: 0,
                    name: "layer0_k".to_owned(),
                    byte_size: 0x10000,
                    slots: 1,
                    locs: vec![TargetLoc {
                        core_id: -2,
                        cluster_id: 1,
                        mode_mask: 0x04,
                        mem_flags: 0x3f,
                        reserved: 0,
                        npu_addr: NPU40_DRAM_BASE_ADDR + 0x10000,
                    }],
                    reserved: 0,
                }],
                tail: TailSection::V8InbIvg {
                    inb: vec![InbEntry {
                        blob: BinBlob::new(
                            BlobKind::Instructions,
                            vec![TargetLoc {
                                core_id: -2,
                                cluster_id: 1,
                                mode_mask: 0x04,
                                mem_flags: 0x3f,
                                reserved: 0,
                                npu_addr: NPU40_DRAM_BASE_ADDR + 0x30000,
                            }],
                            vec![0x7c; 64],
                        ),
                        regions: vec![],
                        patches: vec![],
                        variant_id: 0,
                    }],
                    ivg: vec![IvgMode {
                        mode_id: 0x84,
                        variants: vec![IvgVariant {
                            name: "decode".to_owned(),
                            variant_idx: 0,
                            meta: [0; 4],
                            conds: vec![IvgCond {
                                cond_type: 3,
                                axis: 8193,
                                op: 5,
                                value: 1,
                            }],
                        }],
                    }],
                },
            }],
        };
        file.recompute_checksums();
        file
    }

    fn full_xylo_ext() -> XyloExt {
        let mut arch = XyloArch::new(ArchFamily::Qwen4MoE);
        arch.model_name = Some("Qwen4-35B-A3B".to_owned());
        arch.hidden_size = Some(2048);
        arch.vocab_size = Some(151936);
        arch.num_hidden_layers = Some(40);
        arch.num_experts = Some(128);
        arch.num_experts_per_tok = Some(8);
        arch.eos_token_ids = vec![151645, 151643];

        XyloExt {
            schema_version: XYLO_EXT_SCHEMA_VERSION,
            xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default().with_named_slot(
                "active_expert_id",
                0x10,
                0x3,
            )),
            xylo_arch: Some(arch),
            xylo_io_hints: Some(XyloIoHints {
                input_layout: TensorLayout::Nhwc,
                output_layout: TensorLayout::SeqHidden,
                tile_alignment: Some([1, 1, 64]),
                simd_stride_bytes: Some(32),
                rgb_normalize: Some(RgbNormalizeHint {
                    mean: [0.485, 0.456, 0.406],
                    std: [0.229, 0.224, 0.225],
                    scale: 1.0 / 255.0,
                    bgr_order: false,
                    letterbox: true,
                    target_hw: [640, 640],
                }),
                yolo_decode: Some(YoloDecodeHint {
                    num_classes: 80,
                    conf_threshold: 0.25,
                    iou_threshold: 0.45,
                    max_detections: 100,
                    strides: vec![8, 16, 32],
                    reg_max: 16,
                    anchor_free: true,
                }),
                classification: Some(ClassificationHint {
                    apply_softmax: true,
                    top_k: 5,
                    labels: vec!["cat".into(), "dog".into()],
                }),
                audio_mel: Some(AudioMelHint {
                    sample_rate: 16000,
                    n_fft: 400,
                    hop_length: 160,
                    n_mels: 80,
                    f_min: 0.0,
                    f_max: 8000.0,
                    log_mel: true,
                }),
            }),
            xylo_quant: Some(XyloQuant {
                scheme: QuantScheme::W4A8,
                default_weight_bits: 4,
                default_act_bits: 8,
                default_group_size: 128,
                layers: vec![LayerQuantMeta {
                    name: "model.layers.0.mlp.gate_proj".into(),
                    weight_bits: 4,
                    act_bits: 8,
                    group_size: 128,
                    method: QuantMethodTag::Gptq,
                    scales: vec![0.0125, 0.015],
                    zero_points: vec![0, -1],
                    smooth_scales: vec![1.0, 1.25],
                    outlier_channels: vec![7, 63],
                    w6_planes: None,
                }],
                imatrix: None,
                bits_map: None,
                gptq_prior: None,
            }),
            xylo_mesh: Some(XyloMesh {
                cards: 2,
                tp: 2,
                pp: 1,
                device_paths: vec!["/dev/npu40_0".into(), "/dev/npu40_1".into()],
                collectives: vec![MeshCollectiveSpec {
                    stage_name: "layer0_o_proj".into(),
                    op: CollectiveOp::AllReduceSum,
                    participating_cards: vec![0, 1],
                    tensor_elements: 2048,
                    dtype_bytes: 2,
                }],
                per_card_budgets: vec![
                    CardMemoryBudget {
                        card_index: 0,
                        ddr_total_bytes: NPU40_DEFAULT_CARD_DDR_BYTES,
                        weights_bytes: 6 * 1024 * 1024 * 1024,
                        kv_cache_bytes: 2 * 1024 * 1024 * 1024,
                        scratch_bytes: 512 * 1024 * 1024,
                        assigned_layers: [0, 40],
                    },
                    CardMemoryBudget {
                        card_index: 1,
                        ddr_total_bytes: NPU40_DEFAULT_CARD_DDR_BYTES,
                        weights_bytes: 6 * 1024 * 1024 * 1024,
                        kv_cache_bytes: 2 * 1024 * 1024 * 1024,
                        scratch_bytes: 512 * 1024 * 1024,
                        assigned_layers: [0, 40],
                    },
                ],
            }),
            xylo_hybrid: Some(XyloHybridGraph {
                inputs: vec!["hidden".into()],
                outputs: vec!["probs".into()],
                nodes: vec![
                    HybridNode {
                        id: "norm0".into(),
                        node: HybridNodeKind::HostOp {
                            op: HostOpKind::RmsNorm,
                            attrs: BTreeMap::from([("eps".into(), json!(1e-6))]),
                        },
                        inputs: vec!["hidden".into()],
                        outputs: vec!["normed".into()],
                    },
                    HybridNode {
                        id: "npu0".into(),
                        node: HybridNodeKind::NpuSubgraph {
                            component: "decoder.n40".into(),
                            entry_point: Some("decode".into()),
                            core_mode: Some("global8".into()),
                        },
                        inputs: vec!["normed".into()],
                        outputs: vec!["logits".into()],
                    },
                    HybridNode {
                        id: "sm0".into(),
                        node: HybridNodeKind::HostOp {
                            op: HostOpKind::Softmax,
                            attrs: BTreeMap::new(),
                        },
                        inputs: vec!["logits".into()],
                        outputs: vec!["probs".into()],
                    },
                ],
            }),
        }
    }

    #[test]
    fn mma_xylo_ext_v7_and_v8_roundtrip_preserves_bdy_byte_for_byte() {
        let ext = full_xylo_ext();

        for (label, orig_n40) in [
            ("v7_with_mma", sample_v7(true)),
            ("v7_legacy_no_mma", sample_v7(false)),
            ("v8_with_gcx_inb_ivg", sample_v8()),
        ] {
            let orig_bytes = orig_n40.to_bytes();
            let orig_tail = body_tail_slice(&orig_bytes).expect("orig tail");

            let enriched = attach_xylo_ext(&orig_bytes, &ext).expect("attach xylo_ext");
            let enriched_tail = body_tail_slice(&enriched).expect("enriched tail");
            assert_eq!(
                orig_tail, enriched_tail,
                "{label}: @GCX/@BDY tail must remain 100% byte-identical"
            );

            // Re-parse with standard n40c-container (verifying whole-file 0x14 + @MMA checksums)
            let reparsed = N40File::parse(&enriched).expect("standard N40File::parse must succeed");
            assert_eq!(
                reparsed.header.format_version,
                orig_n40.header.format_version
            );
            assert_eq!(reparsed.gcx, orig_n40.gcx);
            assert_eq!(reparsed.bundles, orig_n40.bundles);

            // Original @MMA keys (when present) must be preserved untouched.
            if !orig_n40.mma.is_empty() {
                let mma_json = reparsed.mma[0].decode_json().expect("decode mma");
                assert_eq!(mma_json["info"]["source"], json!("onnx"));
            }

            // Round-trip extract xylo_ext.
            let decoded = extract_xylo_ext(&enriched)
                .expect("extract")
                .expect("xylo_ext present");
            assert_eq!(decoded, ext, "{label}: xylo_ext roundtrip mismatch");
        }
    }

    #[test]
    fn n40pack_streaming_chunks_and_compression_roundtrip() {
        let payload: Vec<u8> = (0..(150 * 1024))
            .map(|i| ((i * 31 + (i >> 7)) & 0xFF) as u8)
            .collect();
        let small_n40 = sample_v8().to_bytes();

        for compression in [
            CompressionKind::None,
            CompressionKind::Lz4,
            CompressionKind::Zstd,
        ] {
            let mut builder = N40PackBuilder::new("stream-test")
                .with_chunk_bytes(32 * 1024)
                .expect("32 KiB chunks")
                .with_compression(compression)
                .with_xylo_ext(full_xylo_ext());

            builder
                .add_n40_subgraph("decoder.n40", &small_n40)
                .expect("add decoder");
            builder
                .add_host_tensor(
                    "embed_tokens",
                    HostTensorDtype::Bf16,
                    vec![1024, 75],
                    &payload,
                )
                .expect("add host tensor");
            builder
                .add_tokenizer("tokenizer.json", br#"{"version":"1.0"}"#)
                .expect("add tok");
            builder
                .add_chat_template("chat_template.jinja", "{{ bos_token }}{{ prompt }}")
                .expect("add tpl");

            let pack_bytes = builder.build_bytes().expect("build n40pack");
            let reader = N40PackReader::parse(&pack_bytes).expect("parse n40pack");

            // Payload offset and every TOC entry must be 4 KiB aligned.
            assert_eq!(reader.header.payload_offset % PAYLOAD_ALIGN, 0);
            for toc in &reader.toc {
                assert_eq!(toc.file_offset % PAYLOAD_ALIGN, 0);
            }

            // Uncompressed single-span decoder.n40 supports zero-copy mmap slicing.
            if compression == CompressionKind::None {
                let zc = reader
                    .entry_zero_copy_slice("decoder.n40")
                    .expect("zc")
                    .expect("single-span uncompressed");
                assert_eq!(zc, small_n40.as_slice());
            }

            // Multi-chunk streaming entry split cleanly across 5 chunks (150 KiB / 32 KiB).
            let chunks = reader.manifest.chunks_for_entry("embed_tokens");
            assert_eq!(chunks.len(), 5);
            assert!(chunks.iter().all(|c| c.raw_len <= 32 * 1024));

            let entry = reader.manifest.find_entry("embed_tokens").unwrap();
            assert_eq!(entry.crc32, crc32fast::hash(&payload));
            assert_eq!(entry.sha256, hex_encode(&sha256_bytes(&payload)));
            assert_eq!(reader.read_entry("embed_tokens").expect("read"), payload);
            assert_eq!(reader.read_entry("decoder.n40").expect("read"), small_n40);

            let report = N40PackValidator::verify_all(&reader).expect("validate all");
            assert_eq!(report.entries_verified, 4);
            assert_eq!(report.chunks_verified, 8);
        }
    }

    #[test]
    fn n40pack_moe_expert_table_and_corruption_detection() {
        let mut experts = ExpertTableBuilder::new(2, 4).with_hot_ddr_budget(8 * 1024 * 1024 * 1024);
        for layer in 0..2 {
            for exp in 0..4 {
                let blob: Vec<u8> = (0..4096)
                    .map(|i| ((layer * 17 + exp * 7 + i as u32) & 0xFF) as u8)
                    .collect();
                experts
                    .add_expert(layer, exp, 4096, &blob, CompressionKind::Lz4)
                    .expect("add expert");
            }
        }

        let mut builder = N40PackBuilder::new("moe-test")
            .with_compression(CompressionKind::Lz4)
            .with_expert_table(experts);
        builder
            .add_n40_subgraph("router.n40", &sample_v7(true).to_bytes())
            .expect("add router");

        let pack_bytes = builder.build_bytes().expect("build moe pack");
        let reader = N40PackReader::parse(&pack_bytes).expect("parse moe pack");
        assert_ne!(reader.header.flags & FLAG_HAS_EXPERT_TABLE, 0);
        let report = N40PackValidator::verify_all(&reader).expect("validate moe pack");
        assert_eq!(report.experts_verified, 8);

        let ex_l1_e3 = reader.read_expert(1, 3).expect("read expert");
        assert_eq!(ex_l1_e3.len(), 4096);
        assert_eq!(ex_l1_e3[0], ((17 + 21) & 0xFF) as u8);

        // 1. Corrupt header -> rejected with Crc32Mismatch
        let mut bad_hdr = pack_bytes.clone();
        bad_hdr[6] ^= 0xFF;
        assert!(matches!(
            N40PackReader::parse(&bad_hdr),
            Err(ExtError::Crc32Mismatch { .. })
        ));

        // 2. Corrupt manifest -> rejected with Crc32Mismatch
        let mut bad_manifest = pack_bytes.clone();
        bad_manifest[N40P_HEADER_SIZE + 4] ^= 0x01;
        assert!(matches!(
            N40PackReader::parse(&bad_manifest),
            Err(ExtError::Crc32Mismatch { .. })
        ));

        // 3. Corrupt payload byte -> validator catches stored CRC-32 mismatch
        let mut bad_payload = pack_bytes.clone();
        let off = reader.toc[0].file_offset as usize + 8;
        bad_payload[off] ^= 0x55;
        let bad_reader = N40PackReader::parse(&bad_payload).expect("header ok");
        assert!(matches!(
            N40PackValidator::verify_all(&bad_reader),
            Err(ExtError::Crc32Mismatch { .. })
        ));

        // 4. Reject > 64 MiB chunk size
        assert!(matches!(
            StreamChunkSplitter::new(MAX_STREAM_CHUNK_BYTES + 1, CompressionKind::None),
            Err(ExtError::InvalidChunkSize { .. })
        ));
    }

    #[test]
    fn pack_hf_bundle_dir_roundtrip() {
        let base =
            std::env::temp_dir().join(format!("n40c_ext_hf_bundle_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let hf_dir = base.join("Qwen3-1.7B-npu40-rb");
        std::fs::create_dir_all(&hf_dir).expect("mkdir");

        std::fs::write(hf_dir.join("decoder.n40"), sample_v8().to_bytes()).expect("decoder");
        std::fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&json!({
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "vocab_size": 151936,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "max_position_embeddings": 32768,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                "bos_token_id": 151643,
                "eos_token_id": [151645, 151643],
                "npu_prefill_chunk_size": { "global8": 128 }
            }))
            .unwrap(),
        )
        .expect("config");
        std::fs::write(
            hf_dir.join("HF_RUNTIME_MANIFEST.json"),
            br#"{"kind":"npu40-rb","model":"Qwen3-1.7B"}"#,
        )
        .expect("manifest");
        std::fs::write(hf_dir.join("tokenizer.json"), br#"{"model":{"vocab":{}}}"#)
            .expect("tokenizer");
        std::fs::write(
            hf_dir.join("tokenizer_config.json"),
            br#"{"chat_template":"<|im_start|>{{ content }}<|im_end|>"}"#,
        )
        .expect("tok_cfg");
        std::fs::write(hf_dir.join("model.safetensors"), vec![0xABu8; 8192]).expect("st");

        let out_pack = base.join("qwen3.n40pack");
        let summary = pack_hf_bundle_dir(
            &hf_dir,
            &out_pack,
            PackHfOptions {
                chunk_bytes: 16 * 1024,
                compression: CompressionKind::Zstd,
                enrich_n40_mma: true,
            },
        )
        .expect("pack hf bundle");

        assert_eq!(summary.family, ArchFamily::Qwen3);
        assert_eq!(summary.n40_components, vec!["decoder.n40"]);
        assert!(summary.output_bytes > 0);

        let raw = std::fs::read(&out_pack).expect("read pack");
        let reader = N40PackReader::parse(&raw).expect("parse pack");
        let report = N40PackValidator::verify_all(&reader).expect("validate pack");
        assert!(report.entries_verified >= 5);

        // Verify auto-populated xylo_dyn_params and xylo_arch in manifest AND inside decoder.n40 @MMA!
        let dyn_p = reader
            .manifest
            .xylo_ext
            .xylo_dyn_params
            .as_ref()
            .expect("dyn params");
        assert_eq!(dyn_p.clusters[0].bar4_base, NPU40_C0_DYN_PARAM_BASE);
        assert_eq!(dyn_p.clusters[1].bar4_base, NPU40_C1_DYN_PARAM_BASE);
        assert_eq!(dyn_p.slots.len(), 4);

        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().expect("arch");
        assert_eq!(arch.family, ArchFamily::Qwen3);
        assert_eq!(arch.hidden_size, Some(2048));
        assert_eq!(arch.prefill_chunk_size, Some(128));
        assert!(arch.chat_template.is_some());

        let extracted_n40 = reader.read_entry("decoder.n40").expect("read decoder");
        let mma_ext = extract_xylo_ext(&extracted_n40)
            .expect("extract mma")
            .expect("xylo_ext inside decoder.n40");
        assert_eq!(
            mma_ext.xylo_arch.as_ref().unwrap().family,
            ArchFamily::Qwen3
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_all_supported_arch_families_and_replace_existing_xylo_ext() {
        let cases = [
            (json!({"model_type": "qwen2"}), ArchFamily::Qwen2_5),
            (json!({"model_type": "qwen3"}), ArchFamily::Qwen3),
            (json!({"model_type": "qwen3_moe"}), ArchFamily::Qwen3MoE),
            (
                json!({"architectures": ["Qwen3MoeForCausalLM"]}),
                ArchFamily::Qwen3MoE,
            ),
            (json!({"model_type": "qwen3_5"}), ArchFamily::Qwen3_5),
            (
                json!({"text_config": {"model_type": "qwen3_5_moe_text"}}),
                ArchFamily::Qwen35MoE,
            ),
            (json!({"model_type": "gpt_oss"}), ArchFamily::GptOss),
            (
                json!({"model_type": "glm4_moe_lite"}),
                ArchFamily::Glm4MoELite,
            ),
            (
                json!({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text", "enable_moe_block": false}}),
                ArchFamily::Gemma4,
            ),
            (
                json!({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text", "enable_moe_block": true}}),
                ArchFamily::Gemma4MoE,
            ),
            (json!({"model_type": "qwen4_moe"}), ArchFamily::Qwen4MoE),
            (
                json!({"model_type": "minicpm5_moe"}),
                ArchFamily::MiniCpm5MoE,
            ),
            (
                json!({"architectures": ["MiniCPM5MoEForCausalLM"]}),
                ArchFamily::MiniCpm5MoE,
            ),
            (json!({"model_type": "nemotron_h"}), ArchFamily::NemotronH),
            (
                json!({"architectures": ["NemotronHForCausalLM"]}),
                ArchFamily::NemotronH,
            ),
            (json!({"model_type": "llama"}), ArchFamily::Llama3),
            (json!({"model_type": "gemma4"}), ArchFamily::Gemma4),
            (json!({"model_type": "mistral"}), ArchFamily::Mistral),
            (json!({"model_type": "whisper"}), ArchFamily::Whisper),
            (json!({"model_type": "sensevoice"}), ArchFamily::SenseVoice),
            (json!({"model_type": "qwen2_5_vl"}), ArchFamily::Vlm),
            (json!({"model_type": "yolo11"}), ArchFamily::Yolo),
            (
                json!({"model_type": "depth_anything"}),
                ArchFamily::DepthAnything,
            ),
            (json!({"model_type": "dinov2"}), ArchFamily::DinoV2),
            (json!({"model_type": "resnet"}), ArchFamily::Classifier),
        ];
        for (cfg, expected) in cases {
            assert_eq!(detect_arch_family(&cfg), expected);
        }

        // Attaching twice replaces xylo_ext cleanly without mutating @BDY.
        let base = sample_v7(true).to_bytes();
        let ext1 = XyloExt {
            xylo_arch: Some(XyloArch::new(ArchFamily::Qwen2_5)),
            ..XyloExt::default()
        };
        let ext2 = XyloExt {
            xylo_arch: Some(XyloArch::new(ArchFamily::Gemma4)),
            xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default()),
            ..XyloExt::default()
        };
        let first = attach_xylo_ext(&base, &ext1).expect("first attach");
        let second = attach_xylo_ext(&first, &ext2).expect("second attach");
        assert_eq!(
            body_tail_slice(&base).unwrap(),
            body_tail_slice(&second).unwrap()
        );
        assert_eq!(extract_xylo_ext(&second).unwrap(), Some(ext2));
    }

    #[test]
    fn programs_are_not_read_from_an_entry_with_false_lengths() {
        for compression in [CompressionKind::None, CompressionKind::Lz4] {
            let mut builder = N40PackBuilder::new("lengths").with_compression(compression);
            builder
                .add_n40_subgraph("decoder.n40", &sample_v8().to_bytes())
                .unwrap();
            let bytes = builder.build_bytes().unwrap();
            let mut reader = N40PackReader::parse(&bytes).unwrap();
            reader.read_programs("decoder.n40").unwrap();
            let entry = reader.manifest.entries[0].clone();
            N40PackValidator::verify_rewritten_entry(&reader, &entry, true).unwrap();
            reader.manifest.entries[0].raw_len = u64::MAX;
            let entry = reader.manifest.entries[0].clone();
            if compression == CompressionKind::None {
                assert!(reader.read_programs("decoder.n40").is_err());
            }
            assert!(N40PackValidator::verify_rewritten_entry(&reader, &entry, true).is_err());
            // A part that doesn't start where the one before it ends.
            reader.manifest.entries[0].raw_len = reader.toc[0].raw_len;
            for chunk in &mut reader.manifest.stream_chunks.chunks {
                chunk.logical_offset = 4096;
            }
            if compression == CompressionKind::None
                && !reader.manifest.stream_chunks.chunks.is_empty()
            {
                assert!(reader.read_programs("decoder.n40").is_err());
            }
        }
    }

    #[test]
    fn empty_payload_and_duplicate_guards() {
        let mut builder = N40PackBuilder::new("edge").with_compression(CompressionKind::Zstd);
        builder
            .add_entry(
                "empty.bin",
                EntryKind::Custom,
                &[],
                None,
                vec![],
                None,
                None,
            )
            .expect("empty entry ok");
        assert!(matches!(
            builder.add_entry(
                "empty.bin",
                EntryKind::Custom,
                &[1],
                None,
                vec![],
                None,
                None,
            ),
            Err(ExtError::DuplicateEntry(_))
        ));

        let bytes = builder.build_bytes().expect("build");
        let reader = N40PackReader::parse(&bytes).expect("parse");
        assert!(reader.read_entry("empty.bin").expect("read").is_empty());
        N40PackValidator::verify_all(&reader).expect("verify empty entry");

        let mut et = ExpertTableBuilder::new(1, 2);
        et.add_expert(0, 0, 64, &[1u8; 64], CompressionKind::None)
            .expect("add 0");
        assert!(matches!(
            et.add_expert(0, 0, 64, &[2u8; 64], CompressionKind::None),
            Err(ExtError::DuplicateExpert {
                layer: 0,
                expert: 0
            })
        ));
    }

    #[test]
    fn n40pack_v2_hadamard_guard_rejected_by_v1_parser() {
        let mut v1_builder = N40PackBuilder::new("plain-v1");
        v1_builder
            .add_host_tensor("embed_tokens", HostTensorDtype::Fp32, vec![4], &[0u8; 16])
            .expect("add v1");
        let v1_bytes = v1_builder.build_bytes().expect("build v1");
        let v1_strict = N40PackReader::parse_v1_only(&v1_bytes).expect("v1 strict accepts v1");
        assert_eq!(v1_strict.header.version, N40P_VERSION);
        assert_eq!(v1_strict.header.flags & FLAG_HAS_HADAMARD_ROTATION, 0);
        assert!(v1_strict.manifest.required_features.is_empty());

        let mut v2_builder = N40PackBuilder::new("rotated-v2");
        v2_builder.require_hadamard_rotation();
        v2_builder
            .add_host_tensor("embed_tokens", HostTensorDtype::Fp32, vec![4], &[0u8; 16])
            .expect("add v2");
        let v2_bytes = v2_builder.build_bytes().expect("build v2");

        // Strict N40P v1 parser (modeling npu40-open-runtime@main) must refuse loudly.
        assert!(matches!(
            N40PackReader::parse_v1_only(&v2_bytes),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));

        // Feature-aware parser accepts and validates v2.
        let v2_reader = N40PackReader::parse(&v2_bytes).expect("v2 parse ok");
        assert_eq!(v2_reader.header.version, N40P_VERSION_EXTENDED);
        assert_ne!(v2_reader.header.flags & FLAG_HAS_HADAMARD_ROTATION, 0);
        assert_eq!(
            v2_reader.manifest.required_features,
            vec![FEATURE_HADAMARD_BLOCK_V1.to_string()]
        );
        N40PackValidator::verify_all(&v2_reader).expect("verify v2");
    }

    #[test]
    fn n40pack_v2_rejects_unknown_required_features() {
        let mut builder = N40PackBuilder::new("unknown-feat");
        builder.require_feature("unknown_future_rot_v9");
        builder
            .add_host_tensor("w", HostTensorDtype::Fp32, vec![1], &[0u8; 4])
            .expect("add");
        let bytes = builder.build_bytes().expect("build");
        assert!(matches!(
            N40PackReader::parse_v1_only(&bytes),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));
        assert!(matches!(
            N40PackReader::parse(&bytes),
            Err(ExtError::Validation(_))
        ));
    }

    #[test]
    fn n40pack_v2_a16_activations_and_combined_hadamard_guards() {
        // Standalone a16_s8s8_v1 upgrades to N40P v2 and is rejected by strict v1 parsers.
        let mut a16_builder = N40PackBuilder::new("a16-v2");
        a16_builder.require_a16_activations();
        a16_builder
            .add_host_tensor("embed_tokens", HostTensorDtype::Fp32, vec![4], &[0u8; 16])
            .expect("add a16");
        let a16_bytes = a16_builder.build_bytes().expect("build a16");
        assert!(matches!(
            N40PackReader::parse_v1_only(&a16_bytes),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));
        let r_a16 = N40PackReader::parse(&a16_bytes).expect("parse a16 v2");
        assert_eq!(r_a16.header.version, N40P_VERSION_EXTENDED);
        assert_ne!(r_a16.header.flags & FLAG_HAS_A16_ACTIVATIONS, 0);
        assert_eq!(r_a16.header.flags & FLAG_HAS_HADAMARD_ROTATION, 0);
        assert_eq!(
            r_a16.manifest.required_features,
            vec![FEATURE_A16_S8S8_V1.to_string()]
        );
        N40PackValidator::verify_all(&r_a16).expect("verify a16 v2");

        // Combined hadamard_block_v1 + a16_s8s8_v1 sets both flags and features cleanly.
        let mut both_builder = N40PackBuilder::new("hadamard-a16-v2");
        both_builder.require_hadamard_rotation();
        both_builder.require_a16_activations();
        both_builder
            .add_host_tensor("embed_tokens", HostTensorDtype::Fp32, vec![4], &[0u8; 16])
            .expect("add both");
        let both_bytes = both_builder.build_bytes().expect("build both");
        assert!(matches!(
            N40PackReader::parse_v1_only(&both_bytes),
            Err(ExtError::UnsupportedVersion(N40P_VERSION_EXTENDED))
        ));
        let r_both = N40PackReader::parse(&both_bytes).expect("parse both v2");
        assert_ne!(r_both.header.flags & FLAG_HAS_HADAMARD_ROTATION, 0);
        assert_ne!(r_both.header.flags & FLAG_HAS_A16_ACTIVATIONS, 0);
        assert_eq!(
            r_both.manifest.required_features,
            vec![
                FEATURE_A16_S8S8_V1.to_string(),
                FEATURE_HADAMARD_BLOCK_V1.to_string(),
            ]
        );
        N40PackValidator::verify_all(&r_both).expect("verify both v2");
    }

    #[test]
    fn xyloq_roundtrip_matches_native_bundle_and_refuses_corruption() {
        let base = std::env::temp_dir().join(format!("n40c_ext_xyloq_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("mkdir");

        let n40_bytes = sample_v8().to_bytes();
        let embed_bytes: Vec<u8> = (0..16_384usize)
            .map(|i| ((i * 29 + 11) & 0xff) as u8)
            .collect();
        let clip_bounds: Vec<u8> = [f32::NEG_INFINITY, -1.5, f32::INFINITY, f32::NAN]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tokenizer_bytes = br#"{"version":"1.0","vocab":{"hello":0}}"#;
        let chat_template = "{% for m in messages %}\n\t{{ m.content }}\n{% endfor %}";
        let config_bytes = br#"{"model_type":"llama","hidden_size":256}"#;
        let expert0: Vec<u8> = (0..4096usize).map(|i| (i & 0xff) as u8).collect();
        let expert1: Vec<u8> = (0..4096usize).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();

        let make_builder = || {
            let ext = XyloExt {
                xylo_arch: Some(XyloArch::new(ArchFamily::Qwen3MoE)),
                xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default()),
                ..XyloExt::default()
            };

            let mut experts = ExpertTableBuilder::new(1, 2).with_hot_ddr_budget(16 * 1024);
            experts
                .add_expert(0, 0, 4096, &expert0, CompressionKind::None)
                .expect("expert 0");
            experts
                .add_expert(0, 1, 4096, &expert1, CompressionKind::Lz4)
                .expect("expert 1");

            let mut builder = N40PackBuilder::new("xyloq-rt")
                .with_chunk_bytes(4096)
                .expect("chunk size")
                .with_compression(CompressionKind::Lz4)
                .with_xylo_ext(ext)
                .with_expert_table(experts);
            builder.require_hadamard_rotation();
            builder.require_a16_activations();
            builder
                .add_n40_subgraph("decoder.n40", &n40_bytes)
                .expect("n40");
            builder
                .add_host_tensor(
                    "model.embed_tokens.weight",
                    HostTensorDtype::Bf16,
                    vec![256, 32],
                    &embed_bytes,
                )
                .expect("embed");
            builder
                .add_host_tensor(
                    "layer0/clip_bounds",
                    HostTensorDtype::Fp32,
                    vec![4],
                    &clip_bounds,
                )
                .expect("clip");
            builder
                .add_tokenizer("tokenizer.json", tokenizer_bytes)
                .expect("tok");
            builder
                .add_chat_template("chat_template.jinja", chat_template)
                .expect("tpl");
            builder
                .add_config("config.json", config_bytes)
                .expect("cfg");
            builder
                .add_entry(
                    "empty.bin",
                    EntryKind::Custom,
                    &[],
                    None,
                    vec![],
                    None,
                    None,
                )
                .expect("empty");
            builder
        };

        let native_path = base.join("bundle.n40pack");
        let xyloq_path = base.join("bundle.xyloq");
        let converted_path = base.join("converted.xyloq");

        make_builder()
            .write_to_file(&native_path)
            .expect("write native");
        make_builder()
            .write_to_file(&xyloq_path)
            .expect("write xyloq");

        let native_raw = std::fs::read(&native_path).expect("read native");
        write_n40pack_bytes_to_xyloq(&native_raw, &converted_path).expect("convert to xyloq");

        let native_reader = N40PackReader::parse(&native_raw).expect("parse native");
        N40PackValidator::verify_all(&native_reader).expect("verify native");

        for path in [&xyloq_path, &converted_path] {
            let raw = std::fs::read(path).expect("read xyloq");
            assert!(raw.starts_with(&xyloq_layout::XYLOQ_MAGIC));

            let xq_manifest = verify_xyloq_bundle(path).expect("verify xyloq bundle");
            assert_eq!(xq_manifest.bundle_name, native_reader.manifest.bundle_name);
            assert_eq!(
                xq_manifest.format_version,
                native_reader.manifest.format_version
            );
            assert_eq!(xq_manifest.xylo_ext, native_reader.manifest.xylo_ext);
            assert_eq!(
                xq_manifest.required_features,
                native_reader.manifest.required_features
            );
            assert_eq!(
                xq_manifest.entries.len(),
                native_reader.manifest.entries.len()
            );

            let xq_reader = xyloq::Reader::open(path).expect("xyloq open");
            xq_reader.verify().expect("xyloq verify");
            for (idx, (nat_ent, xq_ent)) in native_reader
                .manifest
                .entries
                .iter()
                .zip(&xq_manifest.entries)
                .enumerate()
            {
                assert_eq!(nat_ent.name, xq_ent.name);
                assert_eq!(nat_ent.kind, xq_ent.kind);
                assert_eq!(nat_ent.dtype, xq_ent.dtype);
                assert_eq!(nat_ent.shape, xq_ent.shape);
                assert_eq!(nat_ent.raw_len, xq_ent.raw_len);
                assert_eq!(nat_ent.crc32, xq_ent.crc32);
                assert_eq!(nat_ent.sha256, xq_ent.sha256);

                let expected = native_reader.read_entry(&nat_ent.name).expect("read entry");
                if nat_ent.raw_len == 0 {
                    assert!(expected.is_empty());
                } else {
                    let row_name = xyloq_layout::entry_row_name(
                        idx,
                        nat_ent.kind.to_code(),
                        &nat_ent.name,
                    );
                    let mut got = vec![0u8; nat_ent.raw_len as usize];
                    xq_reader
                        .read_range(&row_name, 0, &mut got)
                        .expect("read xyloq row");
                    assert_eq!(got, expected, "entry {} mismatch", nat_ent.name);
                }
            }

            for (layer, expert) in [(0, 0), (0, 1)] {
                let expected = native_reader
                    .read_expert(layer, expert)
                    .expect("read expert");
                let row_name = xyloq_layout::expert_row_name(layer, expert);
                let mut got = vec![0u8; expected.len()];
                xq_reader
                    .read_range(&row_name, 0, &mut got)
                    .expect("read xyloq expert");
                assert_eq!(got, expected);
            }
        }

        // Corrupted payload byte must be refused.
        let mut bad_payload = std::fs::read(&xyloq_path).expect("read xyloq");
        let last = bad_payload.len() - 1;
        bad_payload[last] ^= 0xff;
        let bad_payload_path = base.join("bad_payload.xyloq");
        std::fs::write(&bad_payload_path, &bad_payload).expect("write bad payload");
        assert!(verify_xyloq_bundle(&bad_payload_path).is_err());

        // Corrupted header/manifest byte must be refused.
        let mut bad_header = std::fs::read(&xyloq_path).expect("read xyloq");
        bad_header[48] ^= 0x01;
        let bad_header_path = base.join("bad_header.xyloq");
        std::fs::write(&bad_header_path, &bad_header).expect("write bad header");
        assert!(verify_xyloq_bundle(&bad_header_path).is_err());

        // Truncated file must be refused.
        let mut truncated = std::fs::read(&xyloq_path).expect("read xyloq");
        truncated.truncate(truncated.len() - 17);
        let truncated_path = base.join("truncated.xyloq");
        std::fs::write(&truncated_path, &truncated).expect("write truncated");
        assert!(verify_xyloq_bundle(&truncated_path).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn xyloq_rewrite_roundtrip_updates_entry_and_preserves_rest() {
        let base = std::env::temp_dir().join(format!("n40c_ext_xyloq_rw_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("mkdir");

        let mut builder = N40PackBuilder::new("rewrite-xq")
            .with_chunk_bytes(4096)
            .expect("chunk")
            .with_compression(CompressionKind::Lz4);
        builder
            .add_n40_subgraph("decoder.n40", &sample_v8().to_bytes())
            .expect("n40");
        builder
            .add_config("config.json", br#"{"version":1}"#)
            .expect("cfg");
        let native_path = base.join("base.n40pack");
        builder.write_to_file(&native_path).expect("write native");

        let reader =
            N40PackReader::from_file(std::fs::File::open(&native_path).expect("open")).expect("parse");
        let mut staging = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(base.join("staging.tmp"))
            .expect("staging");
        let mut rewrite = N40PackRewrite::new(&reader, &[]);
        let new_cfg = br#"{"version":2,"updated":true}"#;
        for entry in &reader.manifest.entries {
            if entry.name == "config.json" {
                rewrite
                    .replace_entry(entry, new_cfg, &mut staging)
                    .expect("replace");
            } else {
                rewrite.copy_entry(entry, &reader).expect("copy");
            }
        }
        let rewritten_path = base.join("rewritten.xyloq");
        rewrite
            .write_xyloq(&rewritten_path, Some(&mut staging))
            .expect("write xyloq");

        let manifest = verify_xyloq_bundle(&rewritten_path).expect("verify rewritten xyloq");
        let xq_reader = xyloq::Reader::open(&rewritten_path).expect("open xyloq");
        let cfg_idx = manifest
            .entries
            .iter()
            .position(|e| e.name == "config.json")
            .expect("cfg entry");
        let cfg_row = xyloq_layout::entry_row_name(
            cfg_idx,
            EntryKind::Config.to_code(),
            "config.json",
        );
        let mut got_cfg = vec![0u8; new_cfg.len()];
        xq_reader
            .read_range(&cfg_row, 0, &mut got_cfg)
            .expect("read cfg");
        assert_eq!(got_cfg.as_slice(), new_cfg);

        let _ = std::fs::remove_dir_all(&base);
    }
}
