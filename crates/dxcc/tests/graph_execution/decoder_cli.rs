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
        assert_eq!(result.status.success(), success, "{args:?}: {}", String::from_utf8_lossy(&result.stderr));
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
