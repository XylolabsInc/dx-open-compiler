// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Replay the actual DXNNs from the CLI. Sparse row patterns make the
//! FP32 result cheap to calculate independently even at full model widths.

use super::{close, norm_fp32, precise, replay, silu, silu_table};
use dxcc::npy;
use dxcc_container::Dxnn;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Files(PathBuf);

impl Files {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dxcc-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn vector(&self, name: &str, v: &[f32]) {
        npy::write_f32(self.0.join(format!("{name}.npy")), &[v.len()], v).unwrap();
    }

    fn matrix(&self, suffix: &str, rows: usize, cols: usize, fill: impl Fn(usize, &mut [u8])) {
        let mut h = format!("{{'descr': '|i1', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
        while !(h.len() + 11).is_multiple_of(64) {
            h.push(' ');
        }
        h.push('\n');
        let mut raw = b"\x93NUMPY\x01\x00".to_vec();
        raw.extend((h.len() as u16).to_le_bytes());
        raw.extend(h.as_bytes());
        let start = raw.len();
        raw.resize(start + rows * cols, 0);
        for (i, row) in raw[start..].chunks_exact_mut(cols).enumerate() {
            fill(i, row);
        }
        fs::write(self.0.join(format!("q{suffix}.npy")), raw).unwrap();
        self.vector(&format!("s{suffix}"), &vec![1. / 16.; rows]);
    }

    fn ffn(&self, d: usize, f: usize, inv: f32) {
        self.matrix("13", 2 * f, d, |i, row| row[i % f % d] = 1);
        self.vector("s13", &[vec![1. / inv; f], vec![16. / inv; f]].concat());
        // Touch both halves of K even when the down projection splits.
        self.matrix("2", d, f, |i, row| {
            row[i] = 1;
            row[f - d + i] = 1;
        });
    }

    fn cli(&self, args: &[&str], success: bool) {
        let result = Command::new(env!("CARGO_BIN_EXE_dxcc")).current_dir(&self.0).args(args).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.success(), success, "{args:?}: {stderr}");
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
    }

    fn run(&self, args: &[&str], x: &[f32], n: usize) -> Vec<f32> {
        let mut args = args.to_vec();
        args.extend(["-o", "test.dxnn"]);
        self.cli(&args, true);
        self.cli(&["validate", "test.dxnn"], true);
        let file = Dxnn::read(self.0.join("test.dxnn")).unwrap();
        let section = |name| file.section(&["compiled_data", "M1A_4K", "npu_0", name]).unwrap();
        let info: serde_json::Value = serde_json::from_slice(section("rmap_info")).unwrap();
        for (field, len) in [("inputs", x.len()), ("outputs", n)] {
            assert_eq!(info[field].as_array().unwrap().len(), 1);
            assert_eq!(info[field][0]["shape"], json!([1, len]));
            assert_eq!(info[field][0]["shape_encoded"], json!([1, len]));
        }
        let arena = info["memory"].as_array().unwrap().iter().find(|r| r["name"] == "OUTPUT").unwrap()["size"].as_u64().unwrap() as usize;
        assert!(arena < 250 * 1024, "{args:?}: {arena} bytes");
        replay(section("rmap"), section("weight"), arena, n, x)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn signal(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 47 % 239) as f32 - 119.) / 160.).collect()
}

#[test]
fn device_split_prefill_ffn_matches_packed_decode_per_row() {
    let t = Files::new("device-split-prefill");
    let (d, f, rows) = (128, 256, 16);
    t.matrix("13", 2 * f, d, |i, row| row[i % d] = 3);
    t.matrix("2", d, f, |i, row| {
        row[i] = 17;
        row[f - d + i] = (-11i8) as u8;
    });
    let table: Vec<f32> = (-15..=15).map(|x| x as f32).chain([1.0; 32]).chain([0.0; 32]).collect();
    t.vector("silu", &table);
    t.vector("b13", &[0.03125; 512]);
    t.vector("b2", &[-0.125; 128]);
    fs::write(t.0.join("ffn2.json"), r#"{"inv_x":16,"k":256}"#).unwrap();
    let flags = ["ffn2", ".", "--device-split", "--compact-ops"];
    t.cli(&[&flags[..], &["-o", "decode.raw.dxnn"]].concat(), true);
    t.cli(&[&flags[..], &["--prefill-seq", "16", "--two-plane-down", "-o", "prompt.raw.dxnn"]].concat(), true);
    for (raw, packed) in [("decode.raw.dxnn", "decode.dxnn"), ("prompt.raw.dxnn", "prompt.dxnn")] {
        t.cli(&["pack", "--bits", "auto", "--compact-prefetch", raw, packed], true);
    }
    let decode_file = Dxnn::read(t.0.join("decode.dxnn")).unwrap();
    let prompt_file = Dxnn::read(t.0.join("prompt.dxnn")).unwrap();
    let path = ["compiled_data", "M1A_4K", "npu_0", "weight"];
    assert!(decode_file.section(&path).unwrap() == prompt_file.section(&path).unwrap());

    let decode = dxcc_sim::Graph::read(t.0.join("decode.dxnn")).unwrap();
    let prompt = dxcc_sim::Graph::read(t.0.join("prompt.dxnn")).unwrap();
    let x = signal(d * rows);
    let nchw: Vec<_> = (0..d).flat_map(|c| x.chunks_exact(d).map(move |row| row[c])).collect();
    let y = prompt.run(&nchw).unwrap();
    for (r, row) in x.chunks_exact(d).enumerate() {
        for (c, v) in decode.run(row).unwrap().into_iter().enumerate() {
            assert_eq!(y[c * rows + r].to_bits(), v.to_bits(), "row {r}, channel {c}");
        }
    }
}

fn prefill_rows(t: &Files, file: &str, x: &[f32], k: usize) -> Vec<f32> {
    let rows = x.len() / k;
    let nchw: Vec<_> = (0..k).flat_map(|c| x.chunks_exact(k).map(move |row| row[c])).collect();
    let y = dxcc_sim::Graph::read(t.0.join(file)).unwrap().run(&nchw).unwrap();
    let n = y.len() / rows;
    (0..rows).flat_map(|r| (0..n).map(move |c| (r, c))).map(|(r, c)| y[c * rows + r]).collect()
}

#[test]
fn compile_prefill_splits_inputs_wider_than_one_linear_command() {
    let t = Files::new("compile-prefill-wide-k");
    let (k, n, rows) = (12544, 64, 16);
    let columns = [0, k / 4, k / 2, k - 1];
    let mut weights = vec![0.0; n * k];
    for (i, row) in weights.chunks_exact_mut(k).enumerate() {
        row[columns[i % columns.len()]] = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    fs::write(t.0.join("model.onnx"), dxcc_onnx::linear_model(k, n, &weights, None, false, 18)).unwrap();
    npy::write_f32(t.0.join("calib.npy"), &[2, k], &[vec![-1.0; k], vec![1.0; k]].concat()).unwrap();
    let mut args = vec!["compile", "model.onnx", "--calib", "calib.npy", "--prefill-seq", "16", "-o", "prompt.dxnn"];
    t.cli(&args, false);
    args.extend(["--k-split", "auto"]);
    t.cli(&args, true);
    t.cli(&["validate", "prompt.dxnn"], true);

    let mut x = vec![0.0; rows * k];
    for (i, row) in x.chunks_exact_mut(k).enumerate() {
        row[columns[i % columns.len()]] = (i as f32 + 1.0) / 16.0;
    }
    let y = prefill_rows(&t, "prompt.dxnn", &x, k);
    for (row, result) in x.chunks_exact(k).zip(y.chunks_exact(n)) {
        for (i, &actual) in result.iter().enumerate() {
            let col = columns[i % columns.len()];
            let expected = row[col] * weights[i * k + col];
            assert!((actual - expected).abs() < 0.02, "channel {i}: {actual}, expected {expected}");
        }
    }
}

#[test]
fn prefill_linear_matches_the_decode_graph_per_row() {
    let t = Files::new("prefill-linear");
    let (k, n, rows) = (2560, 2048, 16);
    // Small codes, so that the same matrix also fits 4 bits.
    let weight = |i: usize, j: usize| ((i * 31 + j * 17 + i * j % 13) % 15) as i8 - 7;
    t.matrix("", n, k, |i, row| row.iter_mut().enumerate().for_each(|(j, v)| *v = weight(i, j) as u8));
    let (s, b): (Vec<f32>, Vec<f32>) = (0..n).map(|i| (1. / (64 + i % 7) as f32, i as f32 / 512. - 2.)).unzip();
    t.vector("s", &s);
    t.vector("b", &b);
    t.cli(&["linear", ".", "--inv", "100", "--off", "-3", "-o", "decode.raw.dxnn"], true);
    t.cli(&["prefill-linear", ".", "--rows", "16", "--inv", "100", "--off", "-3", "-o", "prompt.raw.dxnn"], true);
    let x = signal(k * rows);
    for bits in ["8", "6", "4"] {
        for name in ["decode", "prompt"] {
            let (raw, packed) = (format!("{name}.raw.dxnn"), format!("{name}.dxnn"));
            t.cli(&["pack", "--bits", bits, "--compact-prefetch", &raw, &packed], true);
            t.cli(&["validate", &packed], true);
        }
        let path = ["compiled_data", "M1A_4K", "npu_0", "weight"];
        let read = |name: &str| Dxnn::read(t.0.join(name)).unwrap();
        assert!(read("decode.dxnn").section(&path).unwrap() == read("prompt.dxnn").section(&path).unwrap(), "W{bits}: weights");
        let decode = dxcc_sim::Graph::read(t.0.join("decode.dxnn")).unwrap();
        let y = prefill_rows(&t, "prompt.dxnn", &x, k);
        for (r, (row, got)) in x.chunks_exact(k).zip(y.chunks_exact(n)).enumerate() {
            let want = decode.run(row).unwrap();
            assert!(want.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()), "W{bits}, row {r}");
        }
    }
}

#[test]
fn linear_refuses_shapes_it_cannot_encode() {
    let t = Files::new("linear-shape");
    t.matrix("", 65536, 64, |_, _| {});
    t.cli(&["linear", ".", "--inv", "1", "-o", "wide.dxnn"], false);
    // Its partial group of 16 outputs isn't in the last tile, which leaves PE1 idle.
    t.matrix("", 144, 6144, |_, _| {});
    t.cli(&["linear", ".", "--inv", "1", "-o", "deep.dxnn"], false);
    t.matrix("", 100, 192, |i, row| row[i] = 1);
    t.cli(&["linear", ".", "--inv", "0", "-o", "bad.dxnn"], false);
    t.cli(&["linear", ".", "--inv", "16", "-o", "ok.dxnn"], true);
    t.cli(&["validate", "ok.dxnn"], true);
}

#[test]
fn prefill_linear_matches_the_arithmetic_over_three_chunks() {
    let t = Files::new("prefill-linear-chunks");
    let (k, n, rows, inv, off) = (4096, 832, 65, 128., 2.);
    let code = |i: usize, j: usize| ((i * 7 + j * 5 + i * j % 11) % 251) as i32 - 125;
    t.matrix("", n, k, |i, row| row.iter_mut().enumerate().for_each(|(j, v)| *v = code(i, j) as i8 as u8));
    let (s, b): (Vec<f32>, Vec<f32>) = (0..n).map(|i| (1. / (1024 + 64 * (i % 7)) as f32, 500. - i as f32)).unzip();
    t.vector("s", &s);
    t.vector("b", &b);
    t.cli(&["prefill-linear", ".", "--rows", "65", "--inv", "128", "--off", "2", "-o", "p.dxnn"], true);
    t.cli(&["validate", "p.dxnn"], true);
    // Quarter codes: exact in FP24, ties included.
    let x: Vec<f32> = (0..k * rows).map(|i| ((i * 47 % 479) as f32 - 239.) / 512.).collect();
    let y = prefill_rows(&t, "p.dxnn", &x, k);
    for (r, (x, y)) in x.chunks_exact(k).zip(y.chunks_exact(n)).enumerate() {
        let q: Vec<_> = x.iter().map(|v| (v * inv + off).round_ties_even().clamp(-128., 127.) as i32).collect();
        for (i, got) in y.iter().enumerate() {
            let sum: i32 = q.iter().enumerate().map(|(j, q)| q * code(i, j)).sum();
            let want = sum as f32 * s[i] + b[i];
            assert!(
                (want - got).abs() <= 1e-4 * ((sum as f32 * s[i]).abs() + b[i].abs()) + 1e-3,
                "row {r}, output {i}: {got}, expected {want}"
            );
        }
    }
}

#[test]
fn prefill_linear_rows_do_not_depend_on_their_neighbours() {
    let t = Files::new("prefill-linear-planes");
    let (k, n) = (512, 256);
    t.matrix("", n, k, |i, row| row.iter_mut().enumerate().for_each(|(j, v)| *v = ((i * 7 + j * 5) % 251) as u8));
    for (rows, planes) in [(16, true), (2, true), (1, true), (128, false), (2, false)] {
        let (count, out) = (rows.to_string(), format!("r{rows}{planes}.dxnn"));
        let mut args = vec!["prefill-linear", ".", "--rows", &count, "--inv", "120", "-o", &out];
        if planes {
            args.extend(["--two-plane", "256"]);
        }
        t.cli(&args, true);
        t.cli(&["validate", &out], true);
    }
    for (rows, planes) in [(16, true), (128, false)] {
        let x = signal(rows * k);
        let wide = prefill_rows(&t, &format!("r{rows}{planes}.dxnn"), &x, k);
        for (r, (x, wide)) in x.chunks_exact(2 * k).zip(wide.chunks_exact(2 * n)).enumerate() {
            let two = prefill_rows(&t, &format!("r2{planes}.dxnn"), x, k);
            assert!(two.iter().any(|&v| v != 0.));
            assert!(wide.iter().zip(&two).all(|(a, b)| a.to_bits() == b.to_bits()), "{rows} rows, pair {r}");
        }
    }
    let x = signal(2 * k);
    let pair = prefill_rows(&t, "r2true.dxnn", &x, k);
    let single = dxcc_sim::Graph::read(t.0.join("r1true.dxnn")).unwrap();
    assert_eq!(single.input_shape(), [1, k, 1, 1]);
    assert_eq!(single.output_shape(), [1, n, 1, 1]);
    for (row, expected) in x.chunks_exact(k).zip(pair.chunks_exact(n)) {
        let actual = single.run(row).unwrap();
        assert!(actual.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    for bad in [
        &["--rows", "1", "--inv", "1"][..],
        &["--rows", "129", "--inv", "1"],
        &["--rows", "65", "--inv", "1", "--two-plane", "256"],
        &["--rows", "16", "--inv", "nan"],
        &["--rows", "16", "--inv", "1", "--two-plane", "0"],
        &["--rows", "16", "--inv", "1", "--two-plane", "256", "--off", "1"],
    ] {
        t.cli(&[&["prefill-linear", ".", "-o", "bad.dxnn"], bad].concat(), false);
    }
}

#[test]
fn formatted_prefill_matches_device_quantization_of_exact_codes() {
    let t = Files::new("formatted-prefill");
    let (k, n) = (128, 192);
    t.matrix("", n, k, |i, row| {
        for (j, weight) in row.iter_mut().enumerate() {
            *weight = ((i * 7 + j * 5) % 251) as u8;
        }
    });
    for rows in [16, 128] {
        let count = rows.to_string();
        let args = ["prefill-linear", ".", "--rows", &count];
        t.cli(&[&args[..], &["--formatted-int8", "-o", "codes.dxnn"]].concat(), true);
        t.cli(&[&args[..], &["--inv", "1", "-o", "fp32.dxnn"]].concat(), true);
        t.cli(&["validate", "codes.dxnn"], true);

        let file = Dxnn::read(t.0.join("codes.dxnn")).unwrap();
        let section = |name| file.section(&["compiled_data", "M1A_4K", "npu_0", name]).unwrap();
        let info: serde_json::Value = serde_json::from_slice(section("rmap_info")).unwrap();
        let input = &info["inputs"][0];
        assert_eq!(input["shape"], json!([1, k, 1, rows]));
        assert_eq!(input["shape_encoded"], json!([1, 1, rows, k]));
        assert_eq!(input["dtype_encoded"], "INT8");
        assert_eq!(input["layout"], "FORMATTED");
        assert_eq!(input["memory"]["size"], rows * k);
        assert_eq!(u32::from_le_bytes(section("rmap")[..4].try_into().unwrap()), 0x2008);

        let codes: Vec<_> = (0..k * rows).map(|i| ((i * 47) % 256) as u8).collect();
        let fp32: Vec<_> = codes.iter().flat_map(|&code| f32::from(code as i8).to_le_bytes()).collect();
        let expected = dxcc_sim::Graph::read(t.0.join("fp32.dxnn")).unwrap().run_bytes(&fp32, 1).unwrap();
        let actual = dxcc_sim::Graph::from_dxnn(&file).unwrap().run_bytes(&codes, 1).unwrap();
        assert!(actual == expected, "{rows} rows");
    }
    t.cli(&["prefill-linear", ".", "--rows", "16", "-o", "bad.dxnn"], false);
    t.cli(&["prefill-linear", ".", "--rows", "16", "--formatted-int8", "--inv", "1", "-o", "bad.dxnn"], false);
}

#[test]
fn formatted_prefill_combines_the_host_planes_after_projection() {
    let t = Files::new("formatted-prefill-two-planes");
    let (k, n, rows) = (128, 192, 128);
    t.matrix("", n, k, |i, row| row[i % k] = 1);
    t.vector("b", &vec![0.5; n]);
    t.cli(&["prefill-linear", ".", "--rows", "128", "--formatted-int8", "--formatted-low-scale", "0.125", "-o", "codes.dxnn"], true);
    t.cli(&["validate", "codes.dxnn"], true);
    let high = |c: usize, r: usize| ((31 * c + r) % 256) as u8 as i8;
    let low = |c: usize, r: usize| ((c + 29 * r) % 256) as u8 as i8;
    let input: Vec<_> =
        (0..k).flat_map(|c| (0..rows).map(move |r| high(c, r) as u8).chain((0..rows).map(move |r| low(c, r) as u8))).collect();
    let graph = dxcc_sim::Graph::read(t.0.join("codes.dxnn")).unwrap();
    let output = graph.run_bytes(&input, 1).unwrap();
    assert_eq!(output.len(), n * rows * 4);
    for (i, bytes) in output.chunks_exact(4).enumerate() {
        let (c, r) = (i / rows % k, i % rows);
        let affine = |code: i8| f32::from(code) / 16.0 + 0.5;
        let expected = affine(high(c, r)) + 0.125 * affine(low(c, r));
        assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()).to_bits(), expected.to_bits(), "element {i}");
    }
}

#[test]
fn rmsnorm_cli_accepts_optional_gamma_and_rejects_invalid_inputs() {
    let t = Files::new("rms");
    for d in [896, 1024, 1536, 2048, 3072] {
        let x = signal(d);
        let y = t.run(&["rmsnorm", "--d", &d.to_string()], &x, d);
        close("default gamma", &y, &norm_fp32(&x, &vec![1.; d], 1e-6), 0.001);
    }
    let x = signal(896);
    t.vector("gamma", &x);
    let y = t.run(&["rmsnorm", "--d", "896", "--eps", "0.02", "--gamma", "gamma.npy"], &x, 896);
    close("custom gamma", &y, &norm_fp32(&x, &x, 0.02), 0.001);
    let y_fast = t.run(&["rmsnorm", "--d", "896", "--eps", "0.02", "--gamma", "gamma.npy", "--fast-rsqrt"], &x, 896);
    close("fast rsqrt", &y_fast, &norm_fp32(&x, &x, 0.02), 0.002);
    for args in [&["--d", "900"][..], &["--d", "0"], &["--d", "64", "--eps", "NaN"], &["--d", "128", "--gamma", "gamma.npy"]] {
        t.cli(&[&["rmsnorm", "-o", "bad.dxnn"][..], args].concat(), false);
    }
    assert!(!t.0.join("bad.dxnn").exists());
}

#[test]
fn mega_cli_runs_qwen_and_llama_at_full_width() {
    let t = Files::new("mega");
    let table = silu_table();
    t.vector("silu", &[&table.breaks[..], &table.slope, &table.icpt].concat());
    for (d, f, q, n) in [(896, 4864, 896, 1152), (1024, 3072, 2048, 4096), (2048, 6144, 2048, 4096), (3072, 8192, 3072, 5120)] {
        t.matrix("_o", d, q, |i, row| row[q - d + i] = 1);
        t.ffn(d, f, 16.);
        t.matrix("_qkv", n, d, |i, row| row[i % d] = 1);
        t.vector("b_qkv", &vec![0.125; n]);
        t.vector("post_norm_gamma", &vec![0.875; d]);
        t.vector("next_in_norm_gamma", &vec![0.75; d]);
        t.vector("final_norm_gamma", &vec![1.25; d]);

        let x = signal(q + d);
        let eps = if d == 3072 { 1e-5 } else { 1e-6 };
        let h1: Vec<_> = (0..d).map(|i| x[q + i] + x[q - d + i]).collect();
        let n1 = norm_fp32(&h1, &vec![0.875; d], eps);
        let p: Vec<_> = n1.iter().map(|&x| silu(x) * x).collect();
        let h2: Vec<_> = (0..d).map(|i| h1[i] + p[i] + p[(f - d + i) % d]).collect();
        for intermediate in [true, false] {
            let cfg = json!({"eps":eps, "k":256, "inv_o":16, "inv_x":16, "inv_qkv":16, "qkv_next":intermediate});
            fs::write(t.0.join("mega.json"), cfg.to_string()).unwrap();
            let count = if intermediate { n + d } else { d };
            let out = t.run(&["mega", ".", "--down-k-split", "auto"], &x, count);
            let n2 = norm_fp32(&h2, &vec![if intermediate { 0.75 } else { 1.25 }; d], eps);
            if intermediate {
                let qkv: Vec<_> = (0..n).map(|i| n2[i % d] + 0.125).collect();
                close("full-width next QKV", &out[..n], &qkv, 0.015);
                close("full-width residual", &out[n..], &h2, 0.015);
                if d == 896 {
                    let base_1p = t.run(&["mega", ".", "--one-plane-norm"], &x, count);
                    let fused = t.run(&["mega", ".", "--one-plane-norm", "--fuse-add-rms", "--fast-rsqrt"], &x, count);
                    close("mega --fuse-add-rms --fast-rsqrt vs 1p QKV", &fused[..n], &base_1p[..n], 0.005);
                    close("mega --fuse-add-rms --fast-rsqrt vs 1p residual", &fused[n..], &base_1p[n..], 0.002);
                }
            } else {
                close("full-width final", &out, &n2, 0.015);
                if d == 896 {
                    let raw = t.run(&["mega", ".", "--no-final-norm"], &x, d);
                    precise("mega --no-final-norm", &raw, &h2);
                    let mut cfg = cfg;
                    cfg["final_norm"] = json!(false);
                    fs::write(t.0.join("mega.json"), cfg.to_string()).unwrap();
                    assert_eq!(t.run(&["mega", "."], &x, d), raw);
                }
            }
        }
    }
}

#[test]
fn shortconv_cli_runs_lfm_at_full_width() {
    let t = Files::new("shortconv");
    let d = 2048;
    let kernel = signal(d);
    t.matrix("_in", 3 * d, d, |i, row| row[i % d] = 1);
    t.matrix("_out", d, d, |i, row| row[d - 1 - i] = 1);
    t.vector("k_last", &kernel);
    fs::write(t.0.join("shortconv2.json"), r#"{"inv_in":16,"inv_out":16}"#).unwrap();
    for one in [false, true] {
        let mut x = signal(2 * d);
        let mut args = vec!["shortconv2", "."];
        if one {
            // The host can place x on the input projection's INT8 grid.
            args.push("--one-plane-in");
            for v in &mut x[..d] {
                *v = (*v * 16.).round() / 16.;
            }
        }
        let bx: Vec<_> = x[..d].iter().map(|v| v * v).collect();
        let y: Vec<_> = (0..d).rev().map(|i| x[i] * (x[i + d] + bx[i] * kernel[i])).collect();
        let packed = t.run(&args, &x, 2 * d);
        close("full-width out", &packed[..d], &y, 0.002);
        close("full-width bx", &packed[d..], &bx, 0.002);
        args.extend(["--until", "bx"]);
        let ring = t.run(&args, &x, d);
        assert_eq!(ring, &packed[d..]);
    }
}

#[test]
fn conv_mega_cli_keeps_the_ring_update_across_all_outputs() {
    let t = Files::new("conv-mega");
    let table = silu_table();
    t.vector("silu", &[&table.breaks[..], &table.slope, &table.icpt].concat());
    let eps = 1e-5;
    for (d, f, n, one) in [(128, 320, 192, true), (2048, 7680, 3072, false)] {
        let x = signal(4 * d);
        let last: Vec<_> = signal(d).iter().map(|v| 0.25 * (v - 1.)).collect();
        let kernel: Vec<_> = last.iter().flat_map(|&v| [0.25, 0.5 * v, 0.375]).collect();
        npy::write_f32(t.0.join("conv_w.npy"), &[d, 3], &kernel).unwrap();
        t.vector("k_last", &last);
        t.vector("in_norm_gamma", &vec![0.75; d]);
        t.matrix("_in", 3 * d, d, |i, row| {
            let col = match i / d {
                0 => i,
                1 => (i + 5) % d,
                _ => 3 * d - 1 - i,
            };
            row[col] = 1;
        });
        t.vector("s_in", &vec![1. / 80.; 3 * d]);
        t.matrix("_out", d, d, |i, row| row[d - 1 - i] = 1);
        t.vector("s_out", &vec![0.5 / 128.; d]);
        t.vector("post_norm_gamma", &vec![0.625; d]);
        t.ffn(d, f, 48.);
        t.vector("s2", &vec![1. / 128.; d]);
        t.vector("next_in_norm_gamma", &vec![0.75; d]);
        t.matrix("_next", n, d, |i, row| row[i % d] = 1);
        t.vector("s_next", &vec![1. / 40.; n]);
        t.vector("b_next", &vec![0.125; n]);
        t.vector("final_norm_gamma", &vec![1.25; d]);

        let n0 = norm_fp32(&x[..d], &vec![0.75; d], eps);
        let bx: Vec<_> = (0..d).map(|i| n0[i] * n0[d - 1 - i]).collect();
        let y: Vec<_> = (0..d)
            .map(|i| {
                let history = 0.25 * x[d + i] + 0.5 * last[i] * x[2 * d + i] + 0.375 * x[3 * d + i];
                n0[(i + 5) % d] * (history + last[i] * bx[i])
            })
            .collect();
        let h1: Vec<_> = (0..d).map(|i| x[i] + 0.5 * y[d - 1 - i]).collect();
        let n1 = norm_fp32(&h1, &vec![0.625; d], eps);
        let product: Vec<_> = n1.iter().map(|&v| silu(v) * v).collect();
        let h2: Vec<_> = (0..d).map(|i| h1[i] + 0.125 * (product[i] + product[(f - d + i) % d])).collect();
        let n2 = norm_fp32(&h2, &vec![0.75; d], eps);
        let proj: Vec<_> = (0..n).map(|i| n2[i % d] + 0.125).collect();
        let final_norm = norm_fp32(&h2, &vec![1.25; d], eps);
        for (v, inv) in [(&n0, 80.), (&y, 128.), (&n1, 48.), (&product, 16.), (&n2, 40.)] {
            assert!(v.iter().all(|x| x.abs() * inv < 127.));
        }
        let mut args = vec!["conv-mega", "."];
        if one {
            args.extend(["--one-plane-in", "--one-plane-norm", "--down-k-split", "3"]);
        }
        let mut packed = Vec::new();
        for (next, norm) in [(true, false), (false, true), (false, false)] {
            let cfg =
                json!({"eps":eps, "k":256, "inv_in":80, "inv_out":128, "inv_x":48, "inv_next":40, "next_proj":next, "final_norm":norm});
            fs::write(t.0.join("conv_mega.json"), cfg.to_string()).unwrap();
            let width = if next { n } else { 0 };
            let out = t.run(&args, &x, width + 2 * d);
            precise("conv-mega bx", &out[width + d..], &bx);
            if next {
                precise("conv-mega h2", &out[n..n + d], &h2);
                precise("conv-mega next projection", &out[..n], &proj);
                packed = out[n..].to_vec();
            } else if norm {
                precise("conv-mega final", &out[..d], &final_norm);
                assert_eq!(out[d..], packed[d..]);
            } else {
                assert_eq!(out, packed);
            }
        }
        if one {
            let path = t.0.join("conv_w.npy");
            let four: Vec<_> = last.iter().flat_map(|&v| [0.25, 0.5 * v, 0.375, v]).collect();
            fs::remove_file(t.0.join("k_last.npy")).unwrap();
            npy::write_f32(&path, &[d, 4], &four).unwrap();
            assert_eq!(t.run(&args, &x, 2 * d), packed);
            npy::write_f32(&path, &[d, 3], &kernel).unwrap();
            let implicit = t.run(&args, &x, 2 * d);
            t.vector("k_last", &vec![1.; d]);
            assert_eq!(t.run(&args, &x, 2 * d), implicit);
            npy::write_f32(&path, &[3, d], &kernel).unwrap();
            t.cli(&["conv-mega", ".", "-o", "bad.dxnn"], false);
        }
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh())
}

fn gelu_table(step: f32) -> Vec<f32> {
    let knots: Vec<_> = (-15..=15).map(|i| i as f32 * step).collect();
    let mut slopes = vec![0.];
    let mut intercepts = vec![0.];
    for pair in knots.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let slope = (gelu(b) - gelu(a)) / (b - a);
        slopes.push(slope);
        intercepts.push(gelu(a) - slope * a);
    }
    slopes.push(1.);
    intercepts.push(0.);
    [knots, slopes, intercepts].concat()
}

#[test]
fn gemma4_mega_cli_replays_both_attention_widths_and_output_layouts() {
    let t = Files::new("gemma4-mega");
    let (d, f, p) = (1536, 6144, 256);
    let (eps, scalar) = (1e-6, 0.8125);
    t.ffn(d, f, 80.);
    t.vector("gelu", &gelu_table(0.2));
    t.vector("gelu_ple", &gelu_table(0.25));
    t.matrix("_pg", p, d, |i, row| row[(5 * i + 3) % d] = 1);
    t.vector("s_pg", &vec![1. / 32.; p]);
    t.matrix("_pu", d, p, |i, row| row[i % p] = 1);
    t.vector("s_pu", &vec![1. / 48.; d]);
    t.vector("post_attn_norm_gamma", &vec![0.75; d]);
    t.vector("pre_ffn_norm_gamma", &vec![0.75; d]);
    t.vector("post_ffn_norm_gamma", &vec![0.5; d]);
    t.vector("post_ple_norm_gamma", &vec![0.375; d]);
    t.vector("next_in_norm_gamma", &vec![0.75; d]);
    t.vector("final_norm_gamma", &vec![1.25; d]);
    for (q, one) in [(2048, false), (4096, true)] {
        let n = q + 512;
        t.matrix("_o", d, q, |i, row| row[q - d + i] = 1);
        t.vector("s_o", &vec![1. / 128.; d]);
        t.matrix("_qkv", n, d, |i, row| row[i % d] = 1);
        t.vector("s_qkv", &vec![1. / 48.; n]);
        let x = signal(q + d + p);
        let o = norm_fp32(&x[q - d..q], &vec![0.75; d], eps);
        let h1: Vec<_> = (0..d).map(|i| x[q + i] + o[i]).collect();
        let n1 = norm_fp32(&h1, &vec![0.75; d], eps);
        // F is a multiple of D, so both selected down columns see the same product.
        let ffn: Vec<_> = n1.iter().map(|&v| 2. * gelu(v) * v).collect();
        let ffn_n = norm_fp32(&ffn, &vec![0.5; d], eps);
        let h2: Vec<_> = (0..d).map(|i| h1[i] + ffn_n[i]).collect();
        let pg: Vec<_> = (0..p).map(|i| gelu(h2[(5 * i + 3) % d]) * x[q + d + i]).collect();
        let pu: Vec<_> = (0..d).map(|i| pg[i % p]).collect();
        let pu_n = norm_fp32(&pu, &vec![0.375; d], eps);
        let h3: Vec<_> = (0..d).map(|i| (h2[i] + pu_n[i]) * scalar).collect();
        let n3 = norm_fp32(&h3, &vec![0.75; d], eps);
        let qkv: Vec<_> = (0..n).map(|i| n3[i % d]).collect();
        let final_norm = norm_fp32(&h3, &vec![1.25; d], eps);
        for (v, inv) in [(&x, 128.), (&n1, 80.), (&ffn, 8.), (&h2, 32.), (&pg, 48.), (&n3, 48.)] {
            assert!(v.iter().all(|x| x.abs() * inv < 127.));
        }
        let mut args = vec!["gemma4-mega", "."];
        if one {
            args.extend(["--one-plane-ple", "--down-k-split", "2"]);
        }
        for next in [true, false] {
            let cfg = json!({
                "eps":eps, "k":256, "layer_scalar":scalar, "inv_o":128, "inv_x":80, "inv_pg":32, "inv_pu":48, "inv_qkv":48,
                "qkv_next":next, "one_plane_in":one, "one_plane_norm":one
            });
            fs::write(t.0.join("gemma4_mega.json"), cfg.to_string()).unwrap();
            let out = t.run(&args, &x, if next { n + d } else { d });
            if next {
                precise("gemma4-mega h3", &out[n..], &h3);
                precise("gemma4-mega next QKV", &out[..n], &qkv);
            } else {
                precise("gemma4-mega final", &out, &final_norm);
            }
        }
    }
}
