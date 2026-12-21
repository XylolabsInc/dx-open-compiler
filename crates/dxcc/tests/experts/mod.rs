// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Same-shape expert prep directories for the expert-table and expert-slots tests.

use dxcc::{Lcg, npy};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const D: usize = 128;
pub const F: usize = 64;

pub fn r15(x: f32) -> f32 {
    let u = x.to_bits() as u64;
    f32::from_bits(((u + 0x7F + ((u >> 8) & 1)) & 0xFFFF_FF00) as u32)
}

/// A SiLU table: 15 breakpoints on [-7, 7] and the chord of each of the 16 segments.
fn silu_table() -> Vec<f32> {
    let silu = |x: f64| x / (1.0 + (-x).exp());
    let br: Vec<f64> = (0..15).map(|i| -7.0 + i as f64).collect();
    let (mut slope, mut icpt) = (Vec::new(), Vec::new());
    for s in 0..16 {
        let (a, b) = match s {
            0 => (-9.0, br[0]),
            15 => (br[14], 9.0),
            _ => (br[s - 1], br[s]),
        };
        let m = (silu(b) - silu(a)) / (b - a);
        slope.push(m as f32);
        icpt.push((silu(a) - m * a) as f32);
    }
    br.iter().map(|&v| v as f32).chain(slope).chain(icpt).collect()
}

/// One expert's prep directory: W4 codes, per-row scales, the shared table and plane settings.
pub fn expert(root: &Path, i: usize, inv_x: f32) -> PathBuf {
    let dir = root.join(format!("e{i:03}"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut rng = Lcg::new(100 + i as u64);
    let mut code = |n: usize| (0..n).map(|_| (rng.uniform() * 16.0).floor() as f32 - 8.0).collect::<Vec<f32>>();
    let (q13, q2) = (code(2 * F * D), code(D * F));
    let s13: Vec<f32> = (0..2 * F).map(|r| (0.002 + 0.0001 * ((r + i) % 7) as f32) / inv_x).collect();
    let s2: Vec<f32> = (0..D).map(|r| 0.01 + 0.001 * ((r * 3 + i) % 5) as f32).collect();
    npy::write_f32(dir.join("q13.npy"), &[2 * F, D], &q13).unwrap();
    npy::write_f32(dir.join("s13.npy"), &[2 * F], &s13).unwrap();
    npy::write_f32(dir.join("q2.npy"), &[D, F], &q2).unwrap();
    npy::write_f32(dir.join("s2.npy"), &[D], &s2).unwrap();
    npy::write_f32(dir.join("silu.npy"), &[47], &silu_table()).unwrap();
    std::fs::write(dir.join("ffn2.json"), format!("{{\"k\": 256.0, \"inv_x\": {inv_x}, \"d\": {D}, \"f\": {F}}}")).unwrap();
    dir
}

pub fn dxcc(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_dxcc")).args(args).output().unwrap()
}
