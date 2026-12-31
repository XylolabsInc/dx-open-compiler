// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `.n40` v7 and v8 binary container reader, inspector, writer, and round-trip codec.

pub mod codec;
pub mod compile_timing;
pub mod error;
pub mod msgpack;
mod target;
pub mod types;

pub use error::{ContainerError, Result};
pub use target::{TARGET_ARCH_NPU40U_RB_USB, TargetProfile};
pub use types::*;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_v7() -> N40File {
        let mut ipt = TensorDesc {
            name: "input".to_string(),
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
        opt.name = "output".to_string();
        opt.locs[0].npu_addr = NPU40_DRAM_BASE_ADDR + 0x1000;
        opt.tensor_flags = 0x2002;
        opt.zero_points = vec![-12];
        opt.recompute_checksums();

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
                    name: "n40c".to_string(),
                    git_rev: *b"01234567",
                }],
            },
            mma: vec![MmaEntry::from_json(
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
            )],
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
                blobs: vec![BinBlob::new(
                    BlobKind::Weights,
                    vec![TargetLoc {
                        core_id: 1,
                        cluster_id: 1,
                        mode_mask: 0x20,
                        mem_flags: 0x3f,
                        reserved: 0,
                        npu_addr: NPU40_DRAM_BASE_ADDR + 0x2000,
                    }],
                    vec![1, 2, 3, 4, 5, 6, 7, 8],
                )],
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

    #[test]
    fn synthetic_v7_roundtrip_is_byte_identical() {
        let orig = sample_v7();
        let bytes = orig.to_bytes();
        let parsed = N40File::parse(&bytes).expect("parse v7");
        assert_eq!(parsed, orig);
        let reencoded = parsed.to_bytes();
        assert_eq!(bytes, reencoded);
        let mma_val = parsed.mma[0].decode_json().expect("msgpack");
        assert_eq!(mma_val["info"]["opset"], json!(16));
    }

    #[test]
    fn output_scale_count_tracks_logical_channels() {
        let mut file = sample_v7();
        let t = &mut file.bundles[0].outputs[0];
        t.orig_shape = [1, 2, 64];
        t.padded_shape = t.orig_shape;
        t.logical_shape = [1, 1, 80];
        t.copy_map = Some(ScatterGatherMap::build_nhwc_row_map(1, 1, 1, 80));
        t.tensor_flags |= 1;
        t.scales = vec![0.125; 80];
        t.recompute_checksums();
        file.recompute_checksums();
        assert_eq!(N40File::parse(&file.to_bytes()).unwrap(), file);
    }

    #[test]
    fn flagged_empty_copy_map_roundtrips() {
        let mut file = sample_v7();
        let output = &mut file.bundles[0].outputs[0];
        output.tensor_flags = 0x000a;
        output.copy_map = None;
        output.zero_points.clear();
        file.recompute_checksums();
        assert_eq!(N40File::parse(&file.to_bytes()).unwrap(), file);
    }

    #[test]
    fn corrupted_checksum_is_rejected() {
        let mut bytes = sample_v7().to_bytes();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        let err = N40File::parse(&bytes).unwrap_err();
        assert!(matches!(err, ContainerError::ChecksumMismatch { .. }));
    }

    #[test]
    fn msgpack_roundtrip_nested_types() {
        let val = json!({
            "neg": -42,
            "big": 1000000,
            "flt": 3.5,
            "flag": true,
            "none": null,
            "arr": [1, 2, -3, "hello"],
            "nested": { "k": "v" }
        });
        let enc = msgpack::encode_from_json(&val);
        let dec = msgpack::decode_to_json(&enc).expect("decode");
        assert_eq!(val, dec);
    }
}
