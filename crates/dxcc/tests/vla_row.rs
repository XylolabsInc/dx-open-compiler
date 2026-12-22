// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::SystemTime,
};

use dxcc::Lcg;
use dxcc_container::{Dxnn, Kind};
use dxcc_pack::{hex_digest, sha256_bytes};
use dxcc_sim::{Graph, InputOrder::Blocked};
use dxcc_target::m1a_cnn::{quantize_input, r24};

fn dxcc(dir: &Path, args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(dir).args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

fn pack(planes: &[(&[i8], i8)], k: usize, rows: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(k.next_multiple_of(64) * rows * planes.len());
    for block in (0..k).step_by(64) {
        for &(plane, pad) in planes {
            for row in 0..rows {
                bytes.extend((block..block + 64).map(|c| if c < k { plane[c * rows + row] } else { pad } as u8));
            }
        }
    }
    bytes
}

#[test]
fn simulator_runs_host_encoded_rows() {
    const LOW_GAIN: f32 = 33.0 / 8192.0;
    let root = std::env::temp_dir().join(format!("dxcc-vla-row-sim-{}", std::process::id()));
    // 6,208 and 16,448 outputs are an odd number of 64-channel groups, split into two-segment scale loads.
    for (k, n, rows) in [(64_usize, 128, 2), (65, 192, 7), (2048, 1280, 128), (1024, 6208, 64), (2048, 16448, 128)] {
        let dir = root.join(format!("{k}x{n}x{rows}"));
        fs::create_dir_all(&dir).unwrap();
        let padded_k = k.next_multiple_of(64);
        dxcc(&dir, &["testgen", "--k", &padded_k.to_string(), "--n", &n.to_string(), "--frames", "1", "-o", "gen"]);
        dxcc(
            &dir,
            &[
                "compile",
                "gen/model.onnx",
                "--calib",
                "gen/calib.npy",
                "--weights",
                "minmax",
                "--act",
                "minmax",
                "--prefill-seq",
                &rows.to_string(),
                "-o",
                "source.dxnn",
            ],
        );
        let source_path = dir.join("source.dxnn");
        let mut d = Dxnn::read(&source_path).unwrap();
        let source = Graph::from_dxnn(&d).unwrap();
        if k != padded_k {
            // Prefill compilation requires aligned K. Simulate a source exposing only the live
            // channels for vla-row, and keep the full-width FP32 simulator to check the pad codes.
            let path = ["compiled_data", "M1A_4K", "npu_0", "rmap_info"];
            let mut info = d.section_json(&path).unwrap();
            info["inputs"][0]["shape"][1] = k.into();
            info["inputs"][0]["shape_encoded"][3] = k.into();
            d.set_section(&path, Kind::Str, serde_json::to_vec(&info).unwrap());
            d.write(&source_path).unwrap();
        }
        dxcc(&dir, &["vla-row", "source.dxnn", "-o", "single.dxnn"]);
        dxcc(&dir, &["vla-row", "source.dxnn", "--two-plane", "-o", "two.dxnn"]);

        let commands = dxcc_command::decode(d.section(&["compiled_data", "M1A_4K", "npu_0", "rmap"]).unwrap()).unwrap();
        let (inv, off) = (commands[0].f32(17), commands[0].f32(18));
        let value = |q: i8| (f32::from(q) - off) / inv;
        for q in i8::MIN..=i8::MAX {
            assert_eq!(quantize_input(value(q), inv, off), q);
        }
        let high_pad = quantize_input(0.0, inv, off);
        let low_pad = quantize_input(-value(high_pad) / LOW_GAIN, inv, off);
        let single = Graph::read(dir.join("single.dxnn")).unwrap();
        let two = Graph::read(dir.join("two.dxnn")).unwrap();
        if rows == 128 {
            assert!(dxcc_target::m1a_rows::plan_rows(k, n, rows).unwrap().tiles() > 1);
        }
        let mut rng = Lcg::new(37);
        let mut codes = || (0..k * rows).map(|_| (rng.uniform() * 256.0) as u8 as i8).collect::<Vec<_>>();
        let (hi, lo) = (codes(), codes());
        let run_source = |(plane, pad): (&[i8], i8)| {
            let fp32: Vec<u8> =
                plane.iter().copied().chain(std::iter::repeat_n(pad, (padded_k - k) * rows)).flat_map(|q| value(q).to_le_bytes()).collect();
            source.run_bytes(&fp32, 1).unwrap()
        };
        let (hi, lo) = ((hi.as_slice(), high_pad), (lo.as_slice(), low_pad));
        let (high, low) = (run_source(hi), run_source(lo));
        let single_input = pack(&[hi], k, rows);
        let two_input = pack(&[hi, lo], k, rows);

        let frames = [single_input.as_slice(), &pack(&[lo], k, rows)].concat();
        assert!(single.run_bytes_in(&frames, 2, Blocked).unwrap() == [high.as_slice(), &low].concat(), "single plane {k}x{n}x{rows}");

        // The device rounds the scale to FP24 before the separately rounded add.
        let combine = |hi: &[u8], lo: &[u8]| {
            hi.as_chunks::<4>()
                .0
                .iter()
                .zip(lo.as_chunks::<4>().0)
                .flat_map(|(&h, &l)| {
                    let (h, l) = (f64::from(f32::from_le_bytes(h)), f64::from(f32::from_le_bytes(l)));
                    r24(h + f64::from(r24(f64::from(LOW_GAIN) * l))).to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let expected = combine(&high, &low);
        let swapped = pack(&[lo, hi], k, rows);
        let frames = [two_input.as_slice(), &swapped].concat();
        let actual = two.run_bytes_in(&frames, 2, Blocked).unwrap();
        let (first, second) = actual.split_at(expected.len());
        // Files for dx_open_rt hold the codes in the order of the shape [1, K, planes, rows].
        // K is the padded width, so the padding channels carry each plane's pad code.
        let code = |(plane, pad): (&[i8], i8), c: usize, row: usize| if c < k { plane[c * rows + row] } else { pad } as u8;
        let logical = |planes: &[(&[i8], i8)]| {
            let mut file = Vec::with_capacity(padded_k * planes.len() * rows);
            for c in 0..padded_k {
                for &plane in planes {
                    file.extend((0..rows).map(|row| code(plane, c, row)));
                }
            }
            file
        };
        let (one_plane, both) = (logical(&[hi]), logical(&[hi, lo]));
        for (graph, file, blocks, want) in [(&single, one_plane, &single_input, &high), (&two, both, &two_input, &expected)] {
            assert!(graph.run_bytes(&file, 1).unwrap() == *want, "logical order {k}x{n}x{rows}");
            // The same bytes in the other order have the same size and must not give the same result.
            assert_eq!(file.len(), blocks.len());
            if k > 64 && rows < 128 {
                assert!(graph.run_bytes(blocks, 1).unwrap() != *want, "blocked bytes read as logical {k}x{n}x{rows}");
                assert!(graph.run_bytes_in(&file, 1, Blocked).unwrap() != *want, "logical bytes read as blocks {k}x{n}x{rows}");
            }
        }
        if k != padded_k {
            // vla-row never declares an unaligned K. Such a graph has no place for the pad codes in a logical file.
            let mut d = Dxnn::read(dir.join("single.dxnn")).unwrap();
            let path = ["compiled_data", "M1A_4K", "npu_0", "rmap_info"];
            let mut info = d.section_json(&path).unwrap();
            info["inputs"][0]["shape"][1] = k.into();
            info["inputs"][0]["shape_encoded"][3] = k.into();
            d.set_section(&path, Kind::Str, serde_json::to_vec(&info).unwrap());
            let graph = Graph::from_dxnn(&d).unwrap();
            assert!(graph.run_bytes_in(&single_input, 1, Blocked).unwrap() == high);
            let err = graph.run_bytes(&vec![0; k * rows], 1).unwrap_err();
            assert!(err.to_string().contains("padding after channel 65"), "{err}");
        }
        assert!(first == expected, "two planes {k}x{n}x{rows}");
        assert!(first != second && second == combine(&low, &high), "swapped planes {k}x{n}x{rows}");

        for (graph, mut input, unmodified, byte) in [(&single, single_input, &high, 0), (&two, two_input, &expected, rows * 64)] {
            input[byte] ^= 0x80;
            assert!(graph.run_bytes_in(&input, 1, Blocked).unwrap() != *unmodified, "flipped input byte {k}x{n}x{rows}");
            input.pop();
            let err = graph.run_bytes_in(&input, 1, Blocked).unwrap_err();
            assert!(matches!(err, dxcc_sim::Error::Input(_)), "{err}");
        }
    }
    fs::remove_dir_all(root).unwrap();
}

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
