// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use anyhow::{Context, Result, ensure};
use dxcc_target::m1a_graph::resident as r;
use std::{collections::BTreeSet, fs, path::Path};

pub fn emit(pack: &Path, ctx: usize, draws: usize, seed: u64, out: &Path) -> Result<()> {
    let dims = fs::read_to_string(pack.join("dims.txt"))?;
    let d: Vec<_> = dims.split_whitespace().collect();
    ensure!(d.len() >= 12, "incomplete dims.txt");
    let [_, w, f, h, kv, hd, vocab, shard, rows, norm] =
        d[..10].iter().map(|n| n.parse::<usize>()).collect::<Result<Vec<_>, _>>()?.try_into().unwrap();
    let eps = d[10].parse::<f32>()?;
    ensure!(hd == 128 && norm == 1 && (1..=64).contains(&h) && kv > 0 && h.is_multiple_of(kv), "expected Qwen3 GQA with head_dim=128");
    ensure!(
        ctx <= rows && (64..=2048).contains(&ctx) && ctx.is_multiple_of(64),
        "context must be a multiple of 64 within the stored RoPE rows and 2048"
    );
    ensure!(
        [w, f, shard, vocab].iter().all(|n| *n > 0 && n.is_multiple_of(64)) && w <= 8192 && f <= 16384 && shard <= 32768 && vocab <= 262144,
        "invalid resident dimensions"
    );
    ensure!(draws <= (u32::MAX as usize) / (4 * vocab), "sampling table exceeds the address space");
    fs::create_dir_all(out)?;
    let emit =
        |name: &str, g| super::graphs::write_decoder(name, g, &out.join(format!("{name}.dxnn")), "own").with_context(|| name.to_string());
    let q = h * hd;
    let n = (h + 2 * kv) * hd;
    let last = (vocab - 1) % shard + 1;
    let sizes = BTreeSet::from([64, 128, 256, ctx, w, f, 2 * f, q, n, shard, last]);
    for s in sizes {
        emit(&format!("move-{s}"), r::copy(s)?)?;
    }
    for s in BTreeSet::from([w, q, f]) {
        emit(&format!("balance-{s}"), r::balance(s)?)?;
    }
    for s in BTreeSet::from([w, n, 2 * f]) {
        emit(&format!("post-{s}"), r::post(s)?)?;
    }
    for s in BTreeSet::from([w, q]) {
        emit(&format!("product-{s}"), r::product(s)?)?;
    }
    emit("embed", r::embedding(w)?)?;
    emit("norm", r::pair(w, Some(eps))?)?;
    emit("add", r::pair(w, None)?)?;
    emit("rotate", r::rotate(h, kv, eps)?)?;
    emit("attention", r::attention(ctx)?)?;
    // Select a complete mask row by the position, even across prompt restarts.
    let mask: Vec<u8> = (0..ctx * ctx).flat_map(|i| if i % ctx <= i / ctx { 0f32 } else { -1e6f32 }.to_le_bytes()).collect();
    fs::write(out.join("causal.f32"), mask)?;
    emit("swiglu", r::swiglu(f)?)?;
    if draws != 0 {
        use std::io::{BufWriter, Write};
        for len in BTreeSet::from([shard.min(vocab), last]) {
            emit(&format!("draw-{len}"), r::draw(len)?)?;
        }
        let mut file = BufWriter::new(fs::File::create(out.join(format!("gumbel-{seed}.f32")))?);
        let mut rng = dxcc::Lcg::new(seed);
        for _ in 0..draws * vocab {
            let u = rng.uniform().min(1f64.next_down());
            let z = -(-u.ln()).ln();
            file.write_all(&(z as f32).to_le_bytes())?;
        }
        file.flush()?;
    }
    emit("winner", r::winner(vocab)?)?;
    fs::write(out.join("resident.txt"), format!("QWEN3-R1 {ctx} {dims}"))?;
    Ok(())
}

/// Compile one reusable row graph. Projection inputs are prequantized
/// [out, in] INT8 codes and one FP32 multiplier per output channel.
#[derive(clap::Args)]
pub struct Encoder {
    pub op: String,
    #[arg(long)]
    pub width: usize,
    #[arg(long, default_value_t = 1)]
    pub rows: usize,
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    pub scale: f32,
    #[arg(long, default_value_t = 8)]
    pub bits: u8,
    #[arg(long)]
    pub codes: Option<std::path::PathBuf>,
    #[arg(long)]
    pub scales: Option<std::path::PathBuf>,
    #[arg(short, long)]
    pub output: std::path::PathBuf,
}

pub fn encoder(args: Encoder) -> Result<()> {
    use r::encoder as e;
    let Encoder { op, width: n, rows, scale, bits, codes, scales, output } = args;
    ensure!(scale.is_finite(), "non-finite scale");
    let g = match op.as_str() {
        "move" => r::copy(n)?,
        "embed" => r::embedding(n)?,
        "balance" => r::balance(n)?,
        "post" => r::post(n)?,
        "mul" => r::product(n)?,
        "rms" => r::pair(n, Some(scale))?,
        "add" => r::pair(n, None)?,
        "swiglu" => r::swiglu(n)?,
        "attn" | "relative" => r::attention_hd(n, rows, scale, op == "relative")?,
        "winner" => r::winner(n)?,
        "rope" => e::rope(n, rows)?,
        "ln" => e::layer_norm(n, scale)?,
        "depthwise" => e::depthwise(n, rows)?,
        "mean" => e::mean(n, rows)?,
        "l2" => e::l2(n)?,
        "softmax" => e::softmax(n)?,
        "linear" => {
            let (shape, q) = dxcc::npy::read_i8(&codes.context("missing --codes")?)?;
            let s = dxcc::npy::read(&scales.context("missing --scales")?)?;
            ensure!(shape == [rows, n] && s.shape == [rows], "projection shape mismatch");
            e::linear(n, &q, &s.data, bits)?
        }
        _ => e::activation(n, &op)?,
    };
    super::graphs::write_decoder(&op, g, &output, "own")
}
