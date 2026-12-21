// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::{fs, path::PathBuf, process::Command, time::SystemTime};

use dxcc_pack::{hex_digest, sha256_bytes};
use dxcc_target::m1a_cnn::{add24, mul24};

#[test]
fn existing_row_graphs_reemit_byte_for_byte() {
    let Some(reference) = std::env::var_os("DX_VLA_ROW_REF_DIR").map(PathBuf::from) else {
        eprintln!("DX_VLA_ROW_REF_DIR not set; skipping");
        return;
    };
    let cases = [
        ("expert_00_qkv_p64.dxnn", "e1e98c93f00b9b675925fd35efae06544bcf9dc171ad57f193d470cdf0381123"),
        ("expert_01_k_p128.dxnn", "976c93bda4569fddee5d7ad848fae27d02c2a2fb9fae11487351d9cd4a518adb"),
        ("prefix_00_up_p128.dxnn", "e46cb006ad53c7cf0c76a2034e95c5cc004a412c6dc528915d71618192c8b0fd"),
        ("vision_00_down_p128.dxnn", "4e7fd75b9c5dac711cfe5e775e85e19bcbef9ca99ba9eec69b6d390b717f22e5"),
        ("vision_00_qkv_p128.dxnn", "da39a1c1532051e565c0ee0a9fc33cd4c1c813788786f0c513ccc273042d8418"),
    ];
    let now = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let scratch = std::env::temp_dir().join(format!("dxcc-vla-row-{}-{now}", std::process::id()));
    fs::create_dir(&scratch).unwrap();
    for (name, digest) in cases {
        let output = scratch.join(name);
        let run =
            Command::new(env!("CARGO_BIN_EXE_dxcc")).arg("vla-row").arg(reference.join(name)).arg("-o").arg(&output).output().unwrap();
        assert!(run.status.success(), "{name}: {}", String::from_utf8_lossy(&run.stderr));
        let actual = fs::read(&output).unwrap();
        fs::remove_file(output).unwrap();
        assert_eq!(hex_digest(&sha256_bytes(&actual)), digest, "{name}");
    }
    fs::remove_dir(scratch).unwrap();
}

/// The re-emitted graph fed with the host's INT8 codes gives the FP32-input graph's output bit for bit,
/// for contiguous (one pixel chunk) and segmented input loads.
#[test]
fn host_encoded_graphs_match_the_fp32_input_graphs() {
    let dir = std::env::temp_dir().join(format!("dxcc-vla-row-sim-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let dxcc = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(&dir).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    };
    for (k, n, s) in [(192usize, 1024usize, 128usize), (1536, 1024, 128), (2048, 2048, 128)] {
        let w: Vec<f32> = (0..k * n).map(|i| ((i * 29) % 127) as f32 / 64. - 1.).collect();
        let x: Vec<f32> = (0..k * s).map(|i| ((i * 7) % 131) as f32 / 65. - 1.).collect(); // channel-major
        fs::write(dir.join("m.onnx"), dxcc_onnx::linear_model(k, n, &w, None, false, 18)).unwrap();
        dxcc::npy::write_f32(dir.join("x.npy"), &[1, k, 1, s], &x).unwrap();
        for f in ["g.dxnn", "h.dxnn"] {
            let _ = fs::remove_file(dir.join(f));
        }
        dxcc(&["compile", "m.onnx", "--calib", "x.npy", "-o", "g.dxnn", "--prefill-seq", &s.to_string()]);
        dxcc(&["vla-row", "g.dxnn", "-o", "h.dxnn"]);
        dxcc(&["validate", "h.dxnn"]);
        let d = dxcc_container::Dxnn::read(dir.join("h.dxnn")).unwrap();
        let meta = d.section_json(&["compiled_data", "M1A_4K", "npu_0", "rmap_info"]).unwrap()["vla_input"].clone();
        let word = |key: &str| f32::from_bits(meta[key].as_u64().unwrap() as u32);
        let (inv, off) = (word("inv_bits"), word("off_bits"));
        let t15 = dxcc_quant::numerics::t15;
        let codes: Vec<u8> =
            x.iter().map(|&v| add24(mul24(t15(v), t15(inv)), t15(off)).round_ties_even().clamp(-128., 127.) as i8 as u8).collect();
        let raw: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want = dxcc_sim::Graph::read(dir.join("g.dxnn")).unwrap().run_bytes(&raw, 1).unwrap();
        let host = dxcc_sim::Graph::read(dir.join("h.dxnn")).unwrap();
        assert!(host.run_bytes(&codes, 1).unwrap() == want, "{k}x{n} S={s}");
        assert!(host.run_bytes(&raw, 1).is_err(), "FP32 bytes must be refused");
    }
    fs::remove_dir_all(dir).unwrap();
}
