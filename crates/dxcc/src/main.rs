// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `dxcc`: compile ONNX models for DEEPX NPUs and inspect DXNN files.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use dxcc::{decode_linear, npy};
use dxcc_command::{decode, fields};
use dxcc_container::Dxnn;
use dxcc_emit::{KSplit, LinearOptions, Options, Profile, compile_graph_with};
use dxcc_quant::{ActivationCalibrator, MinMaxCalibrator, PercentileCalibrator, weight_quantizer};
use std::io::Read;
use std::path::{Path, PathBuf};

mod graphs;
mod vla_row;

fn parse_k_split(value: &str) -> Result<KSplit, String> {
    match value {
        "auto" => Ok(KSplit::Auto),
        "1" | "2" | "3" | "4" => Ok(KSplit::Count(value.parse().unwrap())),
        _ => Err("expected auto, 1, 2, 3 or 4".into()),
    }
}

#[derive(Parser)]
#[command(name = "dxcc", version = concat!(env!("CARGO_PKG_VERSION"), " (commit ", env!("DXCC_COMMIT"), ")"), about = "Open-source compiler for DEEPX NPUs")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args)]
struct LayerArgs {
    /// Directory containing the layer JSON and NPY tensors
    dir: PathBuf,
    #[arg(short, long)]
    output: PathBuf,
    /// Use one plane for attention O (and Gemma's PLE gate) or ShortConv out_proj
    #[arg(long)]
    one_plane_in: bool,
    /// Use one plane for projections after RMSNorm. Down projection stays two-plane.
    #[arg(long)]
    one_plane_norm: bool,
    /// Use 1-table rsqrt in RMSNorm (4 SRAM cmds vs 6; ~3.4e-4 relative accuracy on typical variances)
    #[arg(long)]
    fast_rsqrt: bool,
    #[arg(long, default_value = "auto", value_parser = parse_k_split, value_name = "auto|1|2|3|4")]
    down_k_split: KSplit,
    #[arg(long, default_value = "own")]
    profile: String,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum ResidentVector {
    Rotary,
    Dot,
    Sum,
    Max,
    MaskedExp,
    Reciprocal,
    Winner,
    ShardWinner,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compile an ONNX model to a DXNN file
    Compile {
        model: PathBuf,
        /// Calibration inputs (.npy, float32, first axis = samples)
        #[arg(long)]
        calib: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "M1A")]
        target: String,
        /// minmax, mse, gptq or gptq-mse
        #[arg(long, default_value = "minmax")]
        weights: String,
        /// Activation range: minmax or a percentile such as p99.99
        #[arg(long, default_value = "minmax")]
        act: String,
        /// Write the quantization decisions as JSON
        #[arg(long)]
        report: Option<PathBuf>,
        /// Identity strings in the output: own (dx-open-compiler) or dxcom (the values DX-COM 2.5.1 writes)
        #[arg(long, default_value = "own")]
        profile: String,
        /// Same as --profile dxcom
        #[arg(long)]
        compat_dxcom_strings: bool,
        /// Override compile_version (runtimes parse it as a dotted number, at least 1.18.1)
        #[arg(long)]
        compile_version: Option<String>,
        /// Per-group quantizer (rtn, search, gptq or plus) instead of --weights / --act; the host
        /// then scales inputs per channel and per token (written to --scales)
        #[arg(long)]
        plus: Option<String>,
        /// Host-side scales for --plus (JSON)
        #[arg(long)]
        scales: Option<PathBuf>,
        /// With --plus: split the outputs into graphs of at most N channels (NAME00.dxnn, NAME01.dxnn, ...)
        #[arg(long)]
        split: Option<usize>,
        /// With --plus: also write PREFIX.q.i8, PREFIX.S.f32 and PREFIX.B.f32 (raw little-endian)
        #[arg(long)]
        tensors: Option<PathBuf>,
        /// Accumulate K groups in FP32 inside one graph. Auto splits above 6144 channels.
        #[arg(long, default_value = "1", value_parser = parse_k_split, value_name = "auto|1|2|3|4")]
        k_split: KSplit,
        /// Compile S positions of one linear projection as [1,C,1,S] (1 to 128).
        #[arg(long, value_name = "S", value_parser = clap::value_parser!(u8).range(1..=128))]
        prefill_seq: Option<u8>,
        /// With --plus: weight width 8, 7, 6, 5, 4 or 2. Below 8 the graphs are stored packed. Either
        /// this, --importance or --quant-meta records the width in an xylo_ext quant section
        #[arg(long, value_parser = ["8", "7", "6", "5", "4", "2"])]
        bits: Option<String>,
        /// With --plus: mean square input per channel (FP32 .npy, K values, e.g. from a llama.cpp
        /// imatrix via tools/llm/imatrix.py); weights the row-step search and the GPTQ Hessian
        #[arg(long)]
        importance: Option<PathBuf>,
        /// With --plus: JSON merged into the xylo_ext quant section ({"imatrix": {...},
        /// "calibration": "..."}, FORMAT_EXT.md 1.3)
        #[arg(long)]
        quant_meta: Option<PathBuf>,
    },
    /// Apply the ONNX rewrites (pow2, div-const, softmax, rmsnorm, rotate-half) and write the model
    Rewrite {
        model: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Comma-separated subset of the rewrites to apply
        #[arg(long)]
        only: Option<String>,
    },
    /// Show sections, metadata and commands of a DXNN file
    Inspect {
        file: PathBuf,
        /// Print every command's named fields
        #[arg(long)]
        commands: bool,
    },
    /// Check that reading and writing each file returns the same bytes
    Roundtrip { files: Vec<PathBuf> },
    /// Rebuild a linear-layer file from its decoded tensors and compare the bytes
    Reemit {
        file: PathBuf,
        #[arg(long, default_value = "M1A")]
        target: String,
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Rewrite with these identity strings (own or dxcom) instead of comparing
        #[arg(long)]
        profile: Option<String>,
        #[arg(long)]
        compile_version: Option<String>,
    },
    /// Run a linear graph from a DXNN, DXPack or XyloQ file with the device's INT8 arithmetic
    Sim {
        file: PathBuf,
        /// Graph name for a bundle with multiple graphs
        #[arg(long)]
        graph: Option<String>,
        /// Inputs (.npy, one row per sample)
        #[arg(long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "M1A")]
        target: String,
    },
    /// Word-level difference of two command streams
    Diff { a: PathBuf, b: PathBuf },
    /// Compare a linear graph from a DXNN, DXPack or XyloQ file with the float ONNX model
    Check {
        model: PathBuf,
        file: PathBuf,
        /// Graph name for a bundle with multiple graphs
        #[arg(long)]
        graph: Option<String>,
        /// Inputs (.npy, one row per sample)
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "M1A")]
        target: String,
        /// Also compare with device outputs (.npy, one row per sample)
        #[arg(long)]
        device: Option<PathBuf>,
    },
    /// Write a random one-layer test model, a calibration set and input frames
    Testgen {
        #[arg(long)]
        k: usize,
        #[arg(long)]
        n: usize,
        #[arg(long)]
        bias: bool,
        /// MatMul / Gemm form with a rank-2 input
        #[arg(long)]
        flat: bool,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 4)]
        frames: usize,
        /// Output directory (model.onnx, calib.npy, inputs.npy, inputs/x_<frame>.bin)
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Re-emit a compiled VLA row projection with host-encoded INT8 input
    VlaRow {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
        /// Take a coarse and residual INT8 plane and sum their FP32 projections on device
        #[arg(long)]
        two_plane: bool,
    },
    /// Build a SmolVLA Step A graph from vla_step_a.json and calibrated NPY tensors
    VlaStepA {
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build the decode graph of one quantized linear layer from its tensors
    Linear {
        /// Directory with q.npy (INT8 [N, K]), s.npy and optional b.npy (FP32 [N])
        dir: PathBuf,
        /// The device stores the input as x * inv + off, computed in FP24, rounded (ties to even) and clamped to INT8
        #[arg(long, allow_hyphen_values = true)]
        inv: f32,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        off: f32,
        /// Node name in the file's metadata
        #[arg(long, default_value = "linear")]
        name: String,
        /// Expose NCHW tensors [1, C, 1, 1] for a single spatial position
        #[arg(long)]
        nchw: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a prefill graph of one quantized linear layer, with the weight tiles of the layer's placed decode graph
    PrefillLinear {
        /// Directory with q.npy (INT8 [N, K]), s.npy and optional b.npy (FP32 [N])
        dir: PathBuf,
        /// Tokens per call: 2 to 128, or 1 to 64 with --two-plane
        #[arg(long)]
        rows: usize,
        /// The device stores the input as x * inv + off, computed in FP24, rounded (ties to even) and clamped to INT8
        #[arg(long, allow_hyphen_values = true, required_unless_present = "formatted_int8")]
        inv: Option<f32>,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        off: f32,
        /// Split the input into two INT8 planes on the device: high + low / K, with the ratio K >= 1 and no --off
        #[arg(long, value_name = "K")]
        two_plane: Option<f32>,
        /// Read prequantized INT8 input blocks from the host, with no on-device conversion
        #[arg(long, conflicts_with_all = ["inv", "off", "two_plane"])]
        formatted_int8: bool,
        /// Combine two host INT8 planes as high + SCALE * low after applying the affine to each plane
        #[arg(long, requires = "formatted_int8", value_name = "SCALE")]
        formatted_low_scale: Option<f32>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a gated feed-forward block with two INT8 planes at the down projection
    Ffn2 {
        /// q13.npy (int8 [2F, D]: gate rows, then up rows), s13.npy, q2.npy (int8 [D, F]), s2.npy,
        /// optional b13.npy [2F] and b2.npy [D] (per-row biases), silu.npy (15 breakpoints, 16 slopes,
        /// 16 intercepts) and ffn2.json (k, inv_x, optional off_x and down_split)
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Identity strings in the output: own or dxcom
        #[arg(long, default_value = "own")]
        profile: String,
        /// Stop after a stage and output it (x-planes, gate-up, combined, silu, product, planes, down)
        #[arg(long)]
        until: Option<String>,
        /// Split each FP32 input row into two planes on the device. With --prefill-seq,
        /// use --compact-ops and --two-plane-down to keep the decode weight tiles.
        #[arg(long)]
        device_split: bool,
        /// Build the block over this many tokens at once (a prefill block): the host writes both
        /// INT8 planes of every token as a FORMATTED input [1, D, 2, ROWS], the output is [1, D, 1, ROWS]
        #[arg(long)]
        rows: Option<usize>,
        /// With --rows: logical VLA width and balancing from this FP32 vector (.npy)
        #[arg(long, requires = "rows", conflicts_with_all = ["raw_io", "device_split", "until"])]
        vla_input_scales: Option<PathBuf>,
        /// With --rows: describe the input and output as rank-2 FP32 vectors of the same bytes
        #[arg(long)]
        raw_io: bool,
        /// With --rows: FFN channels per chunk (the scratch holds one chunk's rows)
        #[arg(long, default_value_t = 512)]
        chunk: usize,
        /// Weight widths of the gate/up and down projections: W or W1,W2 with 8 (INT8) or 7, 6, 5, 4, 2
        /// (packed; q13 and q2 must lie on that width's grid)
        #[arg(long)]
        bits: Option<String>,
        /// Convert [1,D] once with inv_x and off_x for a single-pixel gate/up projection
        #[arg(long, conflicts_with = "device_split")]
        one_plane_in: bool,
        /// Accumulate down-projection K groups in FP32 (`auto|1|2|3|4`).
        /// Omit on standard two-plane decode to preserve `main` (`ffn2.json` `down_split`, default 1).
        #[arg(long, value_parser = parse_k_split, value_name = "auto|1|2|3|4")]
        down_k_split: Option<KSplit>,
        /// Compile S positions of the fused FFN as [1,D,1,S] -> [1,D,1,S] (1..=128, or 1..=64 with --two-plane-down)
        #[arg(long, value_name = "S", value_parser = clap::value_parser!(u8).range(1..=128))]
        prefill_seq: Option<u8>,
        /// With --prefill-seq: split the SwiGLU product into two 15-bit INT8 planes for W2 (S <= 64)
        #[arg(long)]
        two_plane_down: bool,
        /// Opt in to Wave 1-3 compact ops (scaled binary add, SRAM 0x8080 SiLU*up multiply, free-list arena).
        /// Default false preserves main's silicon-verified emission byte-for-byte.
        #[arg(long)]
        compact_ops: bool,
    },
    /// Pack same-shape experts into one table and write the one feed-forward graph that runs them all
    ExpertTable {
        /// ffn2 prep directories, one per expert, in table order
        #[arg(required = true)]
        dirs: Vec<PathBuf>,
        /// The shared graph (the first expert's weights in its own WEIGHT section)
        #[arg(short, long)]
        output: PathBuf,
        /// Table file: every expert's WEIGHT section at a fixed 64-byte-aligned stride
        #[arg(long)]
        table: PathBuf,
        /// Index JSON: stride, per-expert offset, bytes and SHA-256
        #[arg(long)]
        index: PathBuf,
        /// Weight widths of the gate/up and down projections (W or W1,W2)
        #[arg(long)]
        bits: Option<String>,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build the slot graph
    ExpertSlots {
        /// The ffn2 prep directory of any expert in the table (they all compile to the table's graph)
        dir: PathBuf,
        /// Index JSON written by expert-table
        #[arg(long)]
        index: PathBuf,
        /// Table file written by expert-table
        #[arg(long)]
        table: PathBuf,
        /// Table entries the slots run, in slot order
        #[arg(long, value_delimiter = ',', required = true)]
        experts: Vec<usize>,
        /// The slot graph
        #[arg(short, long)]
        output: PathBuf,
        /// Weight widths of the gate/up and down projections (W or W1,W2)
        #[arg(long)]
        bits: Option<String>,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a Ling-3.0 MoE router graph ([1, 1536] -> [1, 128] masked weights)
    MoeRouter {
        /// Return the ID packet only and retain the adjacent weights in device scratch.
        #[arg(long, requires = "compact")]
        ids_only: bool,
        /// Use the paired resident slot layout (16 IDs and 16 weights).
        #[arg(long)]
        compact: bool,
        /// Gate matrix (.npy, FP32 [128, 1536])
        #[arg(long)]
        gate: PathBuf,
        /// Expert selection bias (.npy, FP32 [128])
        #[arg(long)]
        bias: PathBuf,
        /// Routed scaling factor
        #[arg(long, default_value_t = 2.5)]
        scale: f32,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build the Ling-3.0 MoE weighted expert combine graph ([1, 13888] -> [1, 1536])
    MoeCombine {
        /// Use the paired resident slot layout (16 IDs and 16 weights).
        #[arg(long)]
        compact: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Cut (1): fused o_proj + residual add + post-attention RMSNorm + MoE router
    MoeOutRouter {
        /// Directory with out_router.json, q_o/s_o/(b_o), gate.npy, bias.npy, optional post_norm_gamma.npy
        dir: PathBuf,
        /// Override o_proj weight width (2, 4, 5, 6, 7 or 8)
        #[arg(long)]
        bits: Option<u8>,
        /// Quantize o_proj input as a single INT8 plane
        #[arg(long)]
        one_plane_o: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Cut (2): fused MoE combine + residual add + RMSNorm + optional next projection
    MoeCombineNext {
        /// Directory with combine_next.json, optional norm_gamma.npy and q_next/s_next/(b_next).npy
        dir: PathBuf,
        /// Override next_proj weight width (2, 4, 5, 6, 7 or 8)
        #[arg(long)]
        bits: Option<u8>,
        /// Quantize next_proj input as a single INT8 plane
        #[arg(long)]
        one_plane_next: bool,
        /// Return rmsnorm(h2) in OUTPUT[0..1536] instead of raw h2 (final layer 23)
        #[arg(long)]
        return_normed: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Ling-3.0 dynamic two-plane input encoder ([1, D + 64] -> [1, 2*D])
    Ling3TwoPlane {
        /// Hidden width D (multiple of 64, up to 16384)
        #[arg(long, default_value_t = 1536)]
        d: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Ling-3.0 residual add graph ([1, 2*D] -> [1, D])
    Ling3Add {
        /// Hidden width D (multiple of 64, up to 32768)
        #[arg(long, default_value_t = 1536)]
        d: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Ling-3.0 dynamic --plus input balance graph ([1, 2*K] -> [1, 64 + K])
    Ling3PlusBalance {
        /// Maximum input width K (multiple of 64, up to 32768)
        #[arg(long, default_value_t = 2048)]
        k: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Ling-3.0 --plus output descale graph ([1, 64 + N] -> [1, N])
    Ling3PlusDescale {
        /// Chunk output width N (multiple of 64, up to 32768)
        #[arg(long, default_value_t = 16384)]
        n: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Ling-3.0 rebound FP32 embedding lookup graph ([1, 64] -> [1, D], WEIGHT [1, D])
    Ling3Embed {
        /// Hidden width D (multiple of 16, up to 32768)
        #[arg(long, default_value_t = 1536)]
        d: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Ling-3.0 dynamic RMSNorm graph ([1, 2*D] -> [1, D], taking [x | gamma])
    Ling3Rmsnorm {
        /// Hidden width D (multiple of 64, up to 4032)
        #[arg(long, default_value_t = 1536)]
        d: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build Ling-3.0 exact-tie greedy argmax graph ([1, ceil64(vocab)] -> [1, 64])
    Ling3Argmax {
        /// Vocabulary size
        #[arg(long, default_value_t = 157184)]
        vocab: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Normalize one FP32 vector in SRAM. Gamma defaults to all ones. (No per-graph parity record.)
    Rmsnorm {
        /// Channels, a multiple of 64 up to 4032
        #[arg(long)]
        d: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        /// Per-channel FP32 vector (.npy)
        #[arg(long)]
        gamma: Option<PathBuf>,
        /// Use 1-table rsqrt (4 SRAM cmds vs 6; ~3.4e-4 relative accuracy on [9.5e-7, 1024] or [3.8e-6, 4096] when eps >= 1e-5)
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Fuse attention output projection, residuals, RMSNorm, FFN and optional next QKV (mega.json; tested in the full LFM3 chain only)
    Mega {
        #[command(flatten)]
        args: LayerArgs,
        /// Fuse residual add + RMSNorm + INT8 quant into one SRAM layer when --one-plane-norm is set (no per-graph parity record)
        #[arg(long)]
        fuse_add_rms: bool,
        /// Return raw h2 when there is no next QKV projection
        #[arg(long)]
        no_final_norm: bool,
        #[arg(long, default_value = "out", value_parser = ["o", "h1", "n1", "ffn", "h2", "n2", "out", "split-a", "split-b"])]
        until: String,
    },
    /// Fuse four-tap ShortConv, FFN and optional next projection, returning B * x last (conv_mega.json; tested in the full LFM3 chain only)
    ConvMega(LayerArgs),
    /// Fuse consecutive non-attention LFM blocks (chain.json; tested in the full LFM3 chain only)
    LfmChain {
        /// Directory containing chain.json and per-block subdirectories
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Use 1-table rsqrt in RMSNorm (4 SRAM cmds vs 6; ~3.4e-4 relative accuracy on typical variances)
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(long, default_value = "own")]
        profile: String,
        #[arg(long, default_value = "auto", value_parser = parse_k_split)]
        down_k_split: KSplit,
    },
    /// Fuse Gemma 4 attention output, GeLU FFN, PLE and next QKV or final RMSNorm (gemma4_mega.json; no per-graph parity record)
    Gemma4Mega {
        #[command(flatten)]
        args: LayerArgs,
        /// Use one plane for both PLE projections
        #[arg(long)]
        one_plane_ple: bool,
    },
    /// Fuse ShortConv with host history, returning output and current B * x_in (tested in the full LFM3 chain only)
    Shortconv2 {
        /// shortconv2.json, q_in/s_in, q_out/s_out, optional b_in/b_out and k_last (.npy)
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Quantize only the input projection in a single plane
        #[arg(long)]
        one_plane_in: bool,
        #[arg(long, default_value = "out", value_parser = ["in", "bx", "conv", "y", "out"])]
        until: String,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Compile [1, time, channels] self-attention, a GELU MLP or a projection
    Sequence {
        model: PathBuf,
        /// Calibration samples, float32 [N, time, channels]
        #[arg(long)]
        calib: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Compile a convolutional network (Conv, activations, residual Add, pooling) into one graph
    Cnn {
        model: PathBuf,
        /// Preserve ONNX tensor names and set the encoded output name for a replacement graph
        #[arg(long)]
        output_name_encoded: Option<String>,
        /// calibration images, float32 [N, C, H, W]
        #[arg(long)]
        calib: PathBuf,
        /// Additional ONNX inputs' calibration arrays, in model input order (repeat for each input)
        #[arg(long)]
        calib_extra: Vec<PathBuf>,
        #[arg(short, long)]
        output: PathBuf,
        /// Identity strings in the output: own or dxcom
        #[arg(long, default_value = "own")]
        profile: String,
        /// Run the host model on these images ([N, C, H, W]) and write its outputs to --emu-out
        #[arg(long)]
        emulate: Option<PathBuf>,
        #[arg(long)]
        emu_out: Option<PathBuf>,
        /// Compare the host model with the float model on the calibration images
        #[arg(long)]
        check: bool,
        /// Maximum calibration samples to compare with --check
        #[arg(long, default_value_t = 8)]
        check_count: usize,
        /// For a multi-input model, write packed calibration inputs as DIR/x_<sample>.bin
        #[arg(long)]
        packed_inputs: Option<PathBuf>,
        /// The graph reads packed uint8 RGB images [H, W, 3] normalized as (u / 255 - MEAN) / STD:
        /// `m0,m1,m2:s0,s1,s2` (calibration stays normalized NCHW; --emulate takes the bytes [N, H, W, 3])
        #[arg(long)]
        rgb: Option<String>,
        /// With --rgb: keep the 64-byte formatter (PRE_FORMATTER input) instead of device-formed
        /// patches of the first convolution (PRE_IM2COL input, rows padded to 64 bytes)
        #[arg(long)]
        rgb_formatter: bool,
        /// Keep images in SRAM between the one-command convolutions that write and read them
        /// (no store and load in between); the default with --rgb
        #[arg(long, conflicts_with = "no_resident")]
        resident: bool,
        /// Store and load every image between layers, also with --rgb
        #[arg(long)]
        no_resident: bool,
        /// With --emulate: also run the float model on the same images and write its outputs here
        #[arg(long)]
        float_out: Option<PathBuf>,
        /// Also write a probe graph to DIR/g.dxnn whose output is every image of the graph (the
        /// whole OUTPUT region), DIR/map.json (each image's place and quantization), and with
        /// --emulate the host model's codes of every INT8 image (DIR/img_I.npy, [N, H, W, C]), the
        /// values of every FP32 image of a cut graph (DIR/fp_I.npy, same shape) and each
        /// convolution's values before rounding (DIR/pre_I.npy). With a cut, --emu-part chooses
        /// the graph
        #[arg(long)]
        probe: Option<PathBuf>,
        /// Activation ranges from the calibration images: minmax, mse (least squared INT8 error)
        /// or pP (the P-th percentile, for example p99.99)
        #[arg(long, default_value = "minmax")]
        calib_method: String,
        /// Explicit ranges of some values, JSON {"name": [lo, hi]} (others use --calib-method)
        #[arg(long)]
        ranges_in: Option<PathBuf>,
        /// Write every method's range of each value, JSON {"name": {"method": [lo, hi]}}
        #[arg(long)]
        ranges_out: Option<PathBuf>,
        /// Values the graphs write as FP32 outputs (comma-separated); with this, --host-in or
        /// --host-out, -o is a directory: g0.dxnn (g1.dxnn), map.json
        #[arg(long, value_delimiter = ',')]
        outputs: Vec<String>,
        /// Values the first graph writes for the host (comma-separated)
        #[arg(long, value_delimiter = ',')]
        host_in: Vec<String>,
        /// Values the host computes from --host-in, read by the second graph (comma-separated)
        #[arg(long, value_delimiter = ',')]
        host_out: Vec<String>,
        /// With a cut: the graph whose inputs --emulate gives (0 the image, 1 the byte input
        /// as float32 [N, bytes]); writes the codes of its exported images (img_I.npy) and its
        /// FP32 outputs (fp_I.npy) into DIR/emuK. Also the graph that --probe writes
        #[arg(long, default_value_t = 0)]
        emu_part: usize,
    },
    /// Build an LFM3 ShortConv operator (in_proj, B*x, causal depthwise conv over the state, C*conv,
    /// out_proj) as one graph with two-plane INT8 inputs to both linear layers (tools/llm/sconv.py prep)
    Sconv {
        /// qin.npy (int8 [3D, D]: B, C, X rows), sin.npy, qout.npy (int8 [D, D]), sout.npy,
        /// taps.npy ([T, D] FP32, tap-major) and sconv.json ({"k", "inv_x"})
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Identity strings in the output: own or dxcom
        #[arg(long, default_value = "own")]
        profile: String,
        /// Stop after a stage and output it (in-proj, combined, conv, product, planes)
        #[arg(long)]
        until: Option<String>,
        /// Weight widths of in_proj and out_proj: W or W1,W2 with 8 (INT8) or 7, 6, 5, 4, 2 (packed)
        #[arg(long)]
        bits: Option<String>,
        /// Opt in to Wave 1-3 compact input plane split (-2 cmds). Default false preserves main byte-for-byte.
        #[arg(long)]
        compact_ops: bool,
    },
    /// Store a file's weights packed at 2, 4, 5, 6 or 7 bits (DX-M1), or with --unpack as INT8 again
    Pack {
        input: PathBuf,
        output: PathBuf,
        /// auto (per command the narrowest even width that holds its values), one width (2, 4, 5, 6, 7, 8)
        /// for every command, or a JSON file {"default": W, "layers": {"<layer>": W},
        /// "commands": {"<index>": W}} (W a width or "auto"; unnamed commands stay INT8 without
        /// "default")
        #[arg(long, default_value = "auto")]
        bits: String,
        /// Pack each tile where it is: the fetches shrink, the weight section keeps its size
        #[arg(long)]
        in_place: bool,
        /// Also relocate non-tile raw prefetches (e.g., RMSNorm gamma loads in mega/sconv) during compaction
        #[arg(long)]
        compact_prefetch: bool,
        /// Write the INT8 form of a packed file instead
        #[arg(long)]
        unpack: bool,
        /// Write what was packed as JSON
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Check command streams before they run on a device: checksums, SRAM bank words, processing
    /// element blocks and DMA ranges against the memory regions (exit status 1 on any problem). Loads
    /// that we haven't run on a card get a warning
    Validate { files: Vec<PathBuf> },
    /// Compare against a directory of reference compiles (see tools/oracle)
    Refcheck {
        dir: PathBuf,
        #[arg(long, default_value = "M1A")]
        target: String,
        /// Print every case
        #[arg(long)]
        verbose: bool,
    },
    /// Attach an optional xylo_ext JSON extension section to a standard .dxnn v9 file
    ExtAttach {
        input: PathBuf,
        /// Path to xylo_ext JSON specification
        #[arg(long)]
        ext: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Inspect the optional xylo_ext JSON section inside a .dxnn v9 file
    ExtInspect { file: PathBuf },
    /// Build a unified .dxpack (DXPK v1) or .xyloq (XyloQ 1.0) multi-graph shared-weight bundle
    Bundle {
        #[arg(short, long)]
        out: PathBuf,
        /// Declarative ArchSpec JSON file
        #[arg(long)]
        arch: PathBuf,
        /// Graph entries in `name=path.dxnn` format (repeatable)
        #[arg(long = "graph")]
        graphs: Vec<String>,
        /// Optional host tensor entries in `name=path.bin` format (repeatable)
        #[arg(long = "host-tensor")]
        host_tensors: Vec<String>,
        /// Optional tokenizer.json path
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Optional chat_template.jinja path
        #[arg(long)]
        chat_template: Option<PathBuf>,
        /// Optional HybridDag JSON file
        #[arg(long)]
        hybrid_dag: Option<PathBuf>,
        /// Optional ExecChainSpec JSON file
        #[arg(long)]
        exec_chain: Option<PathBuf>,
        /// Bundle name (defaults to output file stem)
        #[arg(long)]
        name: Option<String>,
        /// Section compression: none, lz4, or zstd
        #[arg(long, default_value = "none")]
        compress: String,
    },
    /// Convert a standard pack/ + graphs/ directory layout into a single .dxpack or .xyloq bundle
    ConvertDir {
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Optional ArchSpec JSON override
        #[arg(long)]
        arch: Option<PathBuf>,
        /// Section compression: none, lz4, or zstd
        #[arg(long, default_value = "none")]
        compress: String,
    },
    /// Inspect a .dxpack (DXPK v1) or .xyloq (XyloQ 1.0) bundle and optionally verify digests
    InspectBundle {
        file: PathBuf,
        /// Verify every section's CRC-32 and SHA-256 digest
        #[arg(long)]
        verify: bool,
    },
    /// Build an NPU embedding lookup graph (embed.dxnn) and 2-plane INT8+scale arena table (embed_table.bin)
    EmbedTable {
        /// Raw row-major FP16 embedding table (e.g. pack/embed_head.f16)
        #[arg(long, conflicts_with_all = ["bf16", "npy"])]
        f16: Option<PathBuf>,
        /// Raw row-major BF16 embedding table (e.g. pack/embed.bf16, pack/ple.bf16, or pack/token_embed.bf16)
        #[arg(long, conflicts_with_all = ["f16", "npy"])]
        bf16: Option<PathBuf>,
        /// FP32 [V, D] embedding matrix (.npy)
        #[arg(long, conflicts_with_all = ["f16", "bf16"])]
        npy: Option<PathBuf>,
        /// Vocabulary (row) count V (required with --f16 or --bf16)
        #[arg(long)]
        vocab: Option<usize>,
        /// Embedding dimension D, 64-aligned (required with --f16 or --bf16)
        #[arg(long)]
        dim: Option<usize>,
        /// Optional uniform scale folded into every row before encoding (e.g. scale_emb, Gemma 4 embed_scale, or SmolVLA text_gain)
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        /// Also emit embed_acc.dxnn (fused embedding lookup + FP32 residual accumulate)
        #[arg(long)]
        with_acc: bool,
        /// Bake this token's row into the graph's WEIGHT (card smoke test)
        #[arg(long)]
        bake_row: Option<usize>,
        /// Output graph filename inside --out-dir
        #[arg(long, default_value = "embed.dxnn")]
        graph_name: String,
        /// Output table filename inside --out-dir
        #[arg(long, default_value = "embed_table.bin")]
        table_name: String,
        /// Output index filename inside --out-dir
        #[arg(long, default_value = "embed_index.json")]
        index_name: String,
        /// Output directory receiving the graph, table, and index JSON
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a fused [1, D] RMSNorm + linear projection graph (e.g. l00_norm_qkv.dxnn)
    NormLinear {
        /// Directory containing in_norm_gamma.npy, q.npy, s.npy, optional b.npy, and norm_linear.json
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Use single-plane INT8 input quantization (default: two-plane)
        #[arg(long)]
        one_plane: bool,
        /// Use 1-table rsqrt in RMSNorm
        #[arg(long)]
        fast_rsqrt: bool,
        /// Weight width (8, 7, 6, 5, 4, or 2)
        #[arg(long, default_value_t = 8)]
        bits: u8,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a minimal [1, ch] FP32 pass-through copy graph for arena staging (e.g. stage_att0.dxnn)
    StageCopy {
        /// FP32 channel width (multiple of 64)
        #[arg(long)]
        ch: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Read only token indices from Ling's resident argmax
    LingToken {
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Convert the packed road frame into the vision graph's padded device input
    DrivingNative {
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Pad the native openpilot monitoring image from 16 to 64 channels on device
    MonitoringPad {
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Export a WEIGHT-rebound FP32 move with a 256-byte dummy INPUT and exact OUTPUT extent
    ResidentMove {
        /// FP32 words per block, a positive multiple of 64
        #[arg(long)]
        words: usize,
        #[arg(long, default_value_t = 1)]
        rows: usize,
        #[arg(long, default_value_t = 1)]
        columns: usize,
        /// Optional raw source bytes for a standalone replay. Resident calls replace this region.
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Qwen3-TTS device-side repetition penalty update and ID extraction
    TtsCodes {
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// SmolVLA time join, ten-step Euler update and packed action readout
    VlaFlow {
        /// Six little-endian FP32 scales followed by six FP32 offsets
        #[arg(long)]
        affine: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Ling-3.0-tiny compressed latent attention with folded key projection
    LingMla {
        #[arg(long)]
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Ling-3.0-tiny causal convolution, recurrent KDA and output gate
    LingKda {
        #[arg(long)]
        dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Temperature sampling from a normalized LM head shard and a resident Gumbel row
    SampleShard {
        #[arg(long)]
        width: usize,
        #[arg(long)]
        rows: usize,
        #[arg(long)]
        temperature: f32,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Export a v1 resident FP32 vector kernel
    ResidentVector {
        #[arg(value_enum)]
        op: ResidentVector,
        /// Channels, or unpadded shard count for winner
        #[arg(long)]
        width: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Export a fused multi-head Q/K RMSNorm + half-pair RoPE graph (`WEIGHT = [q_norm | k_norm]`)
    ResidentQkNormRotary {
        #[arg(long)]
        heads: usize,
        #[arg(long)]
        kv_heads: usize,
        #[arg(long)]
        head_dim: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        /// Optional 1D FP32 q_norm gamma (.npy); defaults to all ones
        #[arg(long)]
        q_norm: Option<PathBuf>,
        /// Optional 1D FP32 k_norm gamma (.npy); defaults to all ones
        #[arg(long)]
        k_norm: Option<PathBuf>,
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Whole-image Qwen3-VL rotary and matrix attention (two INT8 planes)
    VisionAttention {
        #[arg(long)]
        patches: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Transpose Qwen3-VL camera K/V into the head-major resident slab
    VisionKv {
        #[arg(long)]
        capacity: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Export a resident attention graph over the shared TTS/DX-M1 slab
    ResidentAttention {
        #[arg(long)]
        width: usize,
        #[arg(long)]
        capacity: usize,
        #[arg(long, default_value_t = 1)]
        heads: usize,
        #[arg(long, default_value_t = 1)]
        kv_heads: usize,
        #[arg(long, default_value_t = 0)]
        residual: usize,
        #[arg(long)]
        packed: bool,
        /// INT8 planes of unnormalized PV weights, or 0 for the vector control
        #[arg(long, default_value_t = 0)]
        pv_planes: u8,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Export logits + temperature × Gumbel noise with the noise row in WEIGHT
    ResidentDraw {
        /// Raw little-endian float32 noise row (may be rebound to a different table row)
        noise: PathBuf,
        #[arg(long)]
        temperature: f32,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a [1, ch] FP32 per-channel scale graph (e.g. stage_att.dxnn, reboundable via mega_o_scales_table.bin)
    StageScale {
        /// FP32 channel width (multiple of 64); optional when --scale is provided
        #[arg(long)]
        ch: Option<usize>,
        /// Optional per-channel FP32 scale vector (.npy or raw .f32); defaults to all ones
        #[arg(long)]
        scale: Option<PathBuf>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a fused [1, 2*D] residual add + RMSNorm graph (add_rmsnorm.dxnn, reboundable via rmsnorm_table.bin)
    AddRmsnorm {
        /// Hidden width D, a multiple of 64 up to 4032
        #[arg(long)]
        d: usize,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        /// Optional per-channel FP32 gamma vector (.npy or raw .f32); defaults to all ones
        #[arg(long)]
        gamma: Option<PathBuf>,
        /// Use 1-table rsqrt in RMSNorm
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build an on-NPU head_scale absmax normalization graph (head_norm.dxnn)
    HeadNorm {
        /// Per-channel FP32 head_scale vector (.npy or raw .f32, e.g. pack/head_scale.f32)
        #[arg(long)]
        scale: PathBuf,
        /// Optional hidden width D check
        #[arg(long)]
        dim: Option<usize>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a bit-equal pure-DMA [1, ch] FP32 copy graph for multimodal vision splice
    VisionSplice {
        /// FP32 channel width (multiple of 64)
        #[arg(long)]
        ch: usize,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a standalone [1, D] RMSNorm graph (WEIGHT = gamma, rebindable per layer)
    RmsnormGraph {
        /// Channel width D (multiple of 64; uses unit gamma when --gamma is omitted)
        #[arg(long)]
        dim: Option<usize>,
        /// Optional 1D FP32 gamma (.npy)
        #[arg(long)]
        gamma: Option<PathBuf>,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a [1, 2*D] -> [1, D] residual add graph (also used for DeepStack residual injection)
    ResidualAdd {
        /// Channel width D (multiple of 64)
        #[arg(long)]
        dim: usize,
        /// Optional output scalar multiplier (default 1.0)
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a fused [1, 2*D] [h | proj] -> [1, 2*D] [rmsnorm(h + proj) | h + proj] graph
    ResidualRmsnorm {
        #[arg(long)]
        dim: Option<usize>,
        #[arg(long)]
        gamma: Option<PathBuf>,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a fused [1, 2*D] [h | proj] -> [1, D] (h + rmsnorm(proj)) * scalar graph
    RmsnormResidual {
        #[arg(long)]
        dim: Option<usize>,
        #[arg(long)]
        gamma: Option<PathBuf>,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        /// Emit the rebindable `(gamma, scalar)` form (Gemma 4 post_ple)
        #[arg(long)]
        scalar: Option<f32>,
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build a Gemma 4 per-layer embedding combine graph ([1, 2*P] -> [1, P])
    Gemma4PleCombine {
        /// Model hidden width D (used for 1 / sqrt(D) pre-scale)
        #[arg(long)]
        dim: usize,
        /// 1D FP32 ple_norm vector (.npy, length P)
        #[arg(long)]
        ple_norm: PathBuf,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build an on-device final RMSNorm + head_in_s + absmax normalization graph
    FinalNormHead {
        /// 1D FP32 final_norm gamma (.npy; omitted with --absmax-only)
        #[arg(long)]
        gamma: Option<PathBuf>,
        /// Optional 1D FP32 head input scale vector (.npy)
        #[arg(long)]
        in_scale: Option<PathBuf>,
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
        /// Skip RMSNorm and run in_scale + absmax normalization only (LFM3 mega/chain)
        #[arg(long)]
        absmax_only: bool,
        #[arg(long)]
        fast_rsqrt: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build an LM head shard graph with on-device greedy argmax ([1, 64] FP32: out[0]=val, out[16]=idx)
    HeadArgmax {
        /// Existing compiled headXX.dxnn shard to convert directly
        #[arg(long, conflicts_with = "dir")]
        from_dxnn: Option<PathBuf>,
        /// Directory containing q.npy, s.npy, and optional b.npy
        #[arg(long, conflicts_with = "from_dxnn")]
        dir: Option<PathBuf>,
        /// Input quantization scale (required with --dir)
        #[arg(long, allow_hyphen_values = true)]
        inv: Option<f32>,
        /// Input quantization offset (with --dir)
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        off: f32,
        /// Optional 1D FP32 per-output scale vector (.npy) from scales.f32 to fold into scale/bias
        #[arg(long)]
        out_scale: Option<PathBuf>,
        /// Override weight width (8, 7, 6, 5, 4, or 2); defaults to source width with --from-dxnn or 8 with --dir
        #[arg(long)]
        bits: Option<u8>,
        /// Live row count for a non-64-aligned trailing shard (masks rows valid_n..N with -1e20)
        #[arg(long)]
        valid_n: Option<usize>,
        /// Fuse Talker repetition penalty and control/EOS suppression inputs ([h | neg_mul | pos_mul | bias])
        #[arg(long)]
        talker_penalty: bool,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Build an on-NPU cross-shard argmax reduction graph (via --shards for [vals | local_idxs] or --width for [1, N] values)
    ArgmaxReduce {
        /// Number of LM head shards (1..=4032; reduces [vals | local_idxs] into [val, best_shard, best_local_idx])
        #[arg(long, conflicts_with = "width")]
        shards: Option<usize>,
        /// Input width N (64-aligned in 64..=65472, defaults to 64 when --shards is omitted)
        #[arg(long, conflicts_with = "shards")]
        width: Option<usize>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
    /// Emit openpilot-DEEPX NPU pre/post-processing graphs (driving_prep, monitoring_prep, monitoring_sigmoid)
    Openpilot {
        /// Output directory receiving driving_prep.dxnn, monitoring_prep.dxnn, and monitoring_sigmoid.dxnn
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value = "own")]
        profile: String,
    },
}

/// Problems `dxcc_target::m1a_check` finds in every NPU graph of a file.
fn validate(d: &Dxnn) -> Result<Vec<String>> {
    Ok(validate_with_warnings(d)?.0)
}

/// The problems of a file and what is unusual in it without being known to be wrong.
fn validate_with_warnings(d: &Dxnn) -> Result<(Vec<String>, Vec<String>)> {
    let (mut out, mut warnings) = (Vec::new(), Vec::new());
    let graphs: Vec<Vec<String>> = d.paths().filter(|p| p.last().map(String::as_str) == Some("rmap")).cloned().collect();
    if graphs.is_empty() {
        bail!("no command stream");
    }
    for p in graphs {
        let mut info_path: Vec<&str> = p.iter().map(String::as_str).collect();
        let rmap = d.section(&info_path).context("rmap")?.to_vec();
        *info_path.last_mut().unwrap() = "rmap_info";
        let info = d.section_json(&info_path).context("rmap_info")?;
        let size = |n: &str| -> u64 {
            info["memory"].as_array().into_iter().flatten().find(|m| m["name"] == n).and_then(|m| m["size"].as_u64()).unwrap_or(0)
        };
        let r = dxcc_target::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
        let cmds = decode(&rmap)?;
        out.extend(dxcc_target::m1a_check::check(&cmds, &r).into_iter().map(|e| format!("{}: {e}", p.join("/"))));
        warnings.extend(dxcc_target::m1a_check::unverified(&cmds).into_iter().map(|e| format!("{}: {e}", p.join("/"))));
    }
    Ok((out, warnings))
}

/// Wraps a graph built by the graph builder (rank-2 input and output) in a DXNN file, validates
/// its command stream and writes it.
fn write_graph(g: &dxcc_target::NpuGraph, name: &str, profile: &str, output: &std::path::Path) -> Result<()> {
    write_graph_shaped(g, name, profile, output, (vec![1, g.input.size / 4], vec![1, g.output.size / 4]))
}

/// As [`write_graph`] with the logical input and output shapes.
fn write_graph_shaped(
    g: &dxcc_target::NpuGraph,
    name: &str,
    profile: &str,
    output: &std::path::Path,
    shapes: (Vec<usize>, Vec<usize>),
) -> Result<()> {
    write_graph_with_input(g, name, profile, output, shapes, GraphIo::default())
}

#[derive(Default)]
struct GraphIo<'a> {
    names: Option<(&'a str, &'a str)>,
    output_name_encoded: Option<String>,
    vla_input: Option<serde_json::Value>,
}

fn write_graph_with_input(
    g: &dxcc_target::NpuGraph,
    name: &str,
    profile: &str,
    output: &std::path::Path,
    (input_shape, output_shape): (Vec<usize>, Vec<usize>),
    io: GraphIo<'_>,
) -> Result<()> {
    let prof = Profile::by_name(profile).with_context(|| format!("unknown profile {profile}"))?;
    let (input_name, output_name) = io.names.unwrap_or(("x", "y"));
    let meta = dxcc_emit::LayerMeta {
        input_name: input_name.into(),
        output_name: output_name.into(),
        input_shape,
        output_shape,
        op_type: "Gemm".into(),
        node_name: name.into(),
        node_inputs: vec![input_name.into()],
        attrs: Default::default(),
        calib_num: 0,
        calib_method: "minmax".into(),
    };
    let tg = target("M1A")?;
    let mut dx = dxcc_emit::assemble(tg.as_ref(), &meta, g, &prof);
    if io.vla_input.is_some() || io.output_name_encoded.is_some() {
        let path = ["compiled_data", "M1A_4K", dxcc_emit::GRAPH, "rmap_info"];
        let mut info = dx.section_json(&path).context("rmap_info")?;
        if let Some(vla_input) = io.vla_input {
            info["vla_input"] = vla_input;
        }
        if let Some(encoded) = io.output_name_encoded {
            info["outputs"][0]["name_encoded"] = encoded.into();
        }
        let bytes = dxcc_container::pyjson::to_string(&info, dxcc_container::pyjson::Style::Indent2).into_bytes();
        dx.set_section(&path, dxcc_container::Kind::Str, bytes);
    }
    let issues = validate(&dx)?;
    if !issues.is_empty() {
        bail!("the graph fails validation:\n{}", issues.join("\n"));
    }
    dx.write(output)?;
    Ok(())
}

fn cnn_names<'a>(temporal: bool, encoded: Option<&str>, input: &'a str, output: &'a str) -> Result<Option<(&'a str, &'a str)>> {
    anyhow::ensure!(encoded != Some(""), "--output-name-encoded must not be empty");
    if temporal || encoded.is_some() {
        anyhow::ensure!(!input.is_empty() && !output.is_empty(), "ONNX input and output tensors must be named");
        Ok(Some((input, output)))
    } else {
        Ok(None)
    }
}

/// The logical input shape of a CNN graph: a byte graph's own packed shape, [1, H, W, 3] for RGB
/// bytes, else the model's input shape.
fn cnn_input_shape(bytes: Option<&[usize]>, rgb: bool, model_input: &[usize]) -> Vec<usize> {
    match bytes {
        Some(packed) => packed.to_vec(),
        None if rgb => vec![1, model_input[2], model_input[3], 3],
        None => model_input.to_vec(),
    }
}

/// `dxcc cnn --probe DIR`: DIR/g.dxnn returns the whole OUTPUT region, DIR/map.json places each
/// image in it, and w_I.npy and sb_I.npy hold the weights, scales and biases of convolution I.
fn write_probe(dir: &std::path::Path, g: &dxcc_target::m1a_cnn::CnnGraph, profile: &str, rgb: bool, model_input: &[usize]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let (pg, at) = dxcc_target::m1a_cnn::compile_probe(g)?;
    let input = cnn_input_shape(g.bytes_in.then_some(&pg.input.shape_encoded[..]), rgb, model_input);
    let shapes = (input, vec![1, pg.output.size / 4]);
    write_graph_shaped(&pg, "cnn", profile, &dir.join("g.dxnn"), shapes)?;
    std::fs::write(dir.join("map.json"), dxcc::cnn::probe_map(g, &at).to_string())?;
    for op in &g.ops {
        if let dxcc_target::m1a_cnn::Op::Conv(cv) = op {
            let n = cv.spec.n;
            let q: Vec<f32> = cv.q.iter().map(|&v| v as f32).collect();
            npy::write_f32(dir.join(format!("w_{}.npy", cv.y)), &[n, q.len() / n], &q)?;
            let sb: Vec<f32> = cv.scale.iter().chain(&cv.bias).copied().collect();
            npy::write_f32(dir.join(format!("sb_{}.npy", cv.y)), &[2, n], &sb)?;
        }
    }
    println!("{}: probe of {} images, OUTPUT {} B", dir.join("g.dxnn").display(), at.len(), pg.output.size);
    Ok(())
}

/// The host model's values of every image for a probe: INT8 codes (img_I.npy), FP32 results
/// (fp_I.npy) and each convolution's values before rounding (pre_I.npy).
fn write_probe_values(dir: &std::path::Path, g: &dxcc_target::m1a_cnn::CnnGraph, traces: &[dxcc_target::m1a_cnn::Trace]) -> Result<()> {
    let frames = traces.len();
    for (i, im) in g.images.iter().enumerate() {
        let (name, v): (_, Vec<f32>) = if im.fp32 {
            ("fp", traces.iter().filter_map(|t| t.fp32[i].as_ref()).flatten().copied().collect())
        } else {
            let codes = traces.iter().filter_map(|t| t.codes[i].as_ref());
            ("img", codes.flat_map(|k| k.v.iter().map(|&v| v as f32)).collect())
        };
        if v.len() == frames * im.c * im.pixels() {
            npy::write_f32(dir.join(format!("{name}_{i}.npy")), &[frames, im.h, im.w, im.c], &v)?;
        }
        let pre: Vec<f32> = traces.iter().filter_map(|t| t.pre[i].clone()).flatten().collect();
        if !pre.is_empty() {
            npy::write_f32(dir.join(format!("pre_{i}.npy")), &[frames, pre.len() / frames], &pre)?;
        }
    }
    Ok(())
}

/// `--bits W` or `--bits W1,W2` for the two linear layers of a fused graph (default INT8).
fn two_widths(bits: Option<&str>) -> Result<[u8; 2]> {
    let Some(s) = bits else { return Ok([8, 8]) };
    let v: Vec<u8> = s.split(',').map(|x| x.trim().parse::<u8>().with_context(|| format!("--bits {s}"))).collect::<Result<_>>()?;
    match v[..] {
        [a] => Ok([a, a]),
        [a, b] => Ok([a, b]),
        _ => bail!("--bits takes one or two widths, got {s}"),
    }
}

/// The xylo_ext of a `compile --plus` graph: its weight width (one block covering the graph),
/// the quantizer, and the imatrix and calibration fields of `--quant-meta`.
fn quant_record(name: &str, bits: u8, method: &str, meta: &serde_json::Value) -> Result<dxcc_pack::XyloExt> {
    let wb = dxcc_pack::WeightBits::from_bits(bits).with_context(|| format!("weight width {bits}"))?;
    let obj = meta.as_object().context("--quant-meta: expected a JSON object")?;
    for k in obj.keys() {
        if !["imatrix", "calibration", "method"].contains(&k.as_str()) {
            bail!("--quant-meta: unknown key {k} (imatrix, calibration, method)");
        }
    }
    let imatrix = match obj.get("imatrix") {
        Some(v) => Some(serde_json::from_value::<dxcc_pack::ImatrixRef>(v.clone()).context("--quant-meta: imatrix")?),
        None => None,
    };
    let quant = dxcc_pack::QuantExt {
        default_bits: Some(wb),
        blocks: vec![dxcc_pack::QuantBlock {
            name: name.to_string(),
            cmd_range: None,
            tile_indices: vec![],
            weight_bits: wb,
            act_bits: Some(8),
            two_plane_residual: false,
            group_size: None,
            scales: vec![],
            zero_points: vec![],
        }],
        method: Some(obj.get("method").and_then(|v| v.as_str()).unwrap_or(method).to_string()),
        imatrix,
        calibration: obj.get("calibration").and_then(|v| v.as_str()).map(str::to_string),
        ..Default::default()
    };
    Ok(dxcc_pack::XyloExt { quant: Some(quant), ..Default::default() })
}

fn target(name: &str) -> Result<Box<dyn dxcc_target::Target>> {
    dxcc_target::by_name(name).with_context(|| format!("unknown target {name}"))
}

fn read_linear_graph(path: &Path, graph: Option<&str>) -> Result<Dxnn> {
    let mut magic = [0; 8];
    std::fs::File::open(path)?.read_exact(&mut magic)?;
    if magic.starts_with(dxcc_pack::DXPK_MAGIC) || &magic == dxcc_pack::XYLOQ_MAGIC {
        let bundle = dxcc_pack::DxPackReader::open(path)?;
        let name = match (graph, bundle.manifest().graphs.as_slice()) {
            (Some(name), _) => name,
            (None, [only]) => only.name.as_str(),
            (None, []) => bail!("bundle contains no graphs"),
            (None, _) => bail!("bundle contains multiple graphs; specify --graph"),
        };
        return Ok(bundle.reconstruct_dxnn(name)?);
    }
    anyhow::ensure!(graph.is_none(), "--graph requires a DXPack or XyloQ bundle");
    Ok(Dxnn::read(path)?)
}

fn rows(a: &npy::Array) -> Result<Vec<Vec<f32>>> {
    let n = *a.shape.first().context("empty array")?;
    if n == 0 {
        bail!("no samples");
    }
    let w = a.data.len() / n;
    Ok(a.data.chunks_exact(w).map(<[f32]>::to_vec).collect())
}

/// Keep decode calibration files usable. For a full NCHW prefill sample,
/// expose each pixel as one K-wide calibration row to both quantizers.
fn calibration(mut a: npy::Array, prefill_seq: Option<usize>) -> Result<npy::Array> {
    if a.shape.is_empty() || a.data.is_empty() {
        bail!("calibration must have nonempty samples on the first axis");
    }
    if let Some(seq) = prefill_seq {
        match *a.shape.as_slice() {
            [samples, k, 1, s] if s == seq && s > 1 => {
                let mut rows = Vec::with_capacity(a.data.len());
                for sample in a.data.chunks_exact(k * s) {
                    for pixel in 0..s {
                        rows.extend(sample[pixel..].iter().step_by(s));
                    }
                }
                a.data = rows;
                a.shape = vec![samples * s, k];
            }
            [samples, s, k] if s == seq => a.shape = vec![samples * s, k],
            _ => {}
        }
    }
    Ok(a)
}

fn rmap_of(d: &Dxnn) -> Vec<(String, Vec<u8>)> {
    d.paths()
        .filter(|p| p.last().map(String::as_str) == Some("rmap"))
        .map(|p| {
            let path: Vec<&str> = p.iter().map(String::as_str).collect();
            (p.join("/"), d.section(&path).unwrap().to_vec())
        })
        .collect()
}

/// `dxcc cnn` keeps images in SRAM between layers with an RGB input or `--resident`, never with
/// `--no-resident`.
fn resident_images(rgb: bool, resident: bool, no_resident: bool) -> bool {
    !no_resident && (rgb || resident)
}

fn main() -> Result<()> {
    // Worker threads for the quantizers' matrix products (DXCC_THREADS, default 16).
    let threads = std::env::var("DXCC_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize);
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        // SAFETY: no other thread exists yet.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", threads.to_string()) };
    }
    dxcc_quant::set_threads(threads);
    match Cli::parse().cmd {
        Cmd::Compile {
            model,
            calib,
            output,
            target: t,
            weights,
            act,
            report,
            profile,
            compat_dxcom_strings,
            compile_version,
            plus,
            scales,
            split,
            tensors,
            k_split,
            prefill_seq,
            bits,
            importance,
            quant_meta,
        } => {
            let prefill_seq = prefill_seq.map(usize::from);
            let linear = LinearOptions { k_split, prefill_seq };
            let profile = if compat_dxcom_strings { "dxcom".to_string() } else { profile };
            let tg = target(&t)?;
            let graph = dxcc_onnx::load(&model).with_context(|| format!("reading {}", model.display()))?;
            if let Some(m) = plus {
                use dxcc_quant::plus::Method;
                let method = match m.as_str() {
                    "rtn" => Method::Rtn,
                    "search" => Method::Search,
                    "gptq" => Method::Gptq,
                    "plus" => Method::Plus,
                    _ => bail!("unknown --plus method {m} (rtn, search, gptq, plus)"),
                };
                let scales = scales.context("--plus needs --scales FILE for the host-side scales")?;
                let mut prof = Profile::by_name(&profile).with_context(|| format!("unknown profile {profile}"))?;
                if let Some(v) = compile_version {
                    prof.compile_version = v;
                }
                let t0 = std::time::Instant::now();
                let x = calibration(npy::read(&calib)?, prefill_seq)?;
                if x.shape.len() < 2 {
                    bail!("calibration must have samples on the first axis");
                }
                if std::env::var_os("DXCC_PROFILE").is_some() {
                    eprintln!("profile load: {:.3}s", t0.elapsed().as_secs_f64());
                }
                let samples = dxcc_quant::Matrix::new(x.shape[0], x.data.len() / x.shape[0], x.data);
                let width: u8 = bits.as_deref().unwrap_or("8").parse()?;
                let imp = match &importance {
                    Some(p) => {
                        let a = npy::read(p)?;
                        if a.data.len() != samples.cols {
                            bail!("--importance {} has {} values, the input {}", p.display(), a.data.len(), samples.cols);
                        }
                        if a.data.iter().any(|v| !v.is_finite() || *v < 0.0) {
                            bail!("--importance {}: values must be finite and non-negative", p.display());
                        }
                        Some(a.data)
                    }
                    None => None,
                };
                let record = bits.is_some() || importance.is_some() || quant_meta.is_some();
                let gopts = dxcc_quant::plus::GroupOptions { bits: width, importance: imp };
                let mut pc = if gopts == dxcc_quant::plus::GroupOptions::default() {
                    dxcc_emit::compile_graph_plus_with(tg.as_ref(), &graph, &samples, method, &prof, split, linear)?
                } else {
                    dxcc_emit::compile_graph_plus_opts(tg.as_ref(), &graph, &samples, method, &prof, split, linear, &gopts)?
                };
                let paths: Vec<PathBuf> = if pc.graphs.len() == 1 {
                    vec![output.clone()]
                } else {
                    let stem = output.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                    let ext = output.extension().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "dxnn".into());
                    (0..pc.graphs.len()).map(|i| output.with_file_name(format!("{stem}{i:02}.{ext}"))).collect()
                };
                if width < 8 {
                    let w = dxcc_target::m1a_pack::Widths::all(dxcc_target::m1a_pack::Width::Bits(width));
                    for (d, p) in pc.graphs.iter_mut().zip(&paths) {
                        dxcc::pack_file(d, &w, true)?;
                        // every weight fetch must have taken the width (whole groups of 64 outputs)
                        for (_, rmap) in rmap_of(d) {
                            let ts = dxcc_target::m1a_pack::tiles(&decode(&rmap)?);
                            if let Some(t) = ts.iter().find(|t| t.bits != Some(width)) {
                                bail!(
                                    "{}: command {} kept {:?} bits; --bits needs outputs in whole groups of 64",
                                    p.display(),
                                    t.cmd,
                                    t.bits
                                );
                            }
                        }
                    }
                }
                if record {
                    let meta: serde_json::Value = match &quant_meta {
                        Some(p) => serde_json::from_slice(&std::fs::read(p).with_context(|| format!("reading {}", p.display()))?)
                            .with_context(|| format!("parsing {}", p.display()))?,
                        None => serde_json::json!({}),
                    };
                    for (d, p) in pc.graphs.iter_mut().zip(&paths) {
                        let name = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        dxcc_pack::attach_xylo_ext(d, &quant_record(&name, width, &format!("{method:?}").to_lowercase(), &meta)?)?;
                    }
                }
                for (d, p) in pc.graphs.iter_mut().zip(&paths) {
                    d.write(p)?;
                }
                let hs = &pc.host;
                let v = serde_json::json!({
                    "method": hs.method, "alpha": hs.alpha, "clip": hs.clip, "inv": pc.inv, "off": pc.off,
                    "host_input": "xn = (x * in_scale) / max|x * in_scale| per token",
                    "host_output": "y = device_output * max|x * in_scale| + bias",
                    "graphs": paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>(),
                    "in_scale": hs.in_scale, "bias": hs.bias,
                });
                std::fs::write(&scales, serde_json::to_string(&v)?)?;
                if let Some(prefix) = tensors {
                    let with = |ext: &str| PathBuf::from(format!("{}.{ext}", prefix.display()));
                    std::fs::write(with("q.i8"), pc.q.iter().map(|&v| v as u8).collect::<Vec<u8>>())?;
                    std::fs::write(with("S.f32"), pc.scale.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    std::fs::write(with("B.f32"), pc.bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                }
                println!(
                    "{}: per-group {} alpha={} clip={} graphs={}; host scales in {}",
                    output.display(),
                    hs.method,
                    hs.alpha,
                    hs.clip,
                    paths.len(),
                    scales.display()
                );
                return Ok(());
            }
            if bits.is_some() || importance.is_some() || quant_meta.is_some() {
                bail!("--bits, --importance and --quant-meta need --plus");
            }
            let samples = rows(&calibration(npy::read(&calib)?, prefill_seq)?)?;
            let wq = weight_quantizer(&weights).with_context(|| format!("unknown weight quantizer {weights}"))?;
            let (mut cal, method): (Box<dyn ActivationCalibrator>, String) = match act.as_str() {
                "minmax" => (Box::new(MinMaxCalibrator::default()), "minmax".into()),
                p if p.starts_with('p') => (Box::new(PercentileCalibrator::new(p[1..].parse()?)), format!("percentile{}", &p[1..])),
                _ => bail!("unknown activation calibrator {act}"),
            };
            let mut prof = Profile::by_name(&profile).with_context(|| format!("unknown profile {profile}"))?;
            if let Some(v) = compile_version {
                prof.compile_version = v;
            }
            let opts = Options { weights: wq.as_ref(), profile: prof, calib_method: method };
            let (mut d, qz) = compile_graph_with(tg.as_ref(), &graph, &samples, cal.as_mut(), &opts, linear)?;
            d.write(&output)?;
            println!(
                "{}: K={} N={} range=[{}, {}] inv={} off={} weights={}",
                output.display(),
                qz.spec.k,
                qz.spec.n,
                qz.range.0,
                qz.range.1,
                qz.iq.inv,
                qz.iq.off,
                weights
            );
            if let Some(r) = report {
                let v = serde_json::json!({"k": qz.spec.k, "n": qz.spec.n, "range": [qz.range.0, qz.range.1], "inv": qz.iq.inv, "off": qz.iq.off,
                    "weights": weights, "act": act, "samples": samples.len()});
                std::fs::write(r, serde_json::to_string_pretty(&v)?)?;
            }
        }
        Cmd::Rewrite { model, output, only } => {
            let mut g = dxcc_onnx::load(&model).with_context(|| format!("reading {}", model.display()))?;
            let all = dxcc_ir::rewrite::all();
            let chosen: Vec<&dyn dxcc_ir::Pass> = match &only {
                None => all.to_vec(),
                Some(list) => {
                    let want: Vec<&str> = list.split(',').map(str::trim).collect();
                    if let Some(bad) = want.iter().find(|w| !all.iter().any(|p| p.name() == **w)) {
                        bail!("unknown rewrite {bad}");
                    }
                    all.iter().copied().filter(|p| want.contains(&p.name())).collect()
                }
            };
            let applied = dxcc_ir::run_passes(&mut g, &chosen)?;
            std::fs::write(&output, dxcc_onnx::to_bytes(&g, "dx-open-compiler"))?;
            println!(
                "{}: {} nodes; applied: {}",
                output.display(),
                g.nodes.len(),
                if applied.is_empty() { "none".into() } else { applied.join(", ") }
            );
        }
        Cmd::Inspect { file, commands } => {
            let d = Dxnn::read(&file)?;
            println!("{} hw_config={} payload={} B", file.display(), d.header["hw_config"], d.header["payload_size"]);
            for p in d.order() {
                let path: Vec<&str> = p.iter().map(String::as_str).collect();
                println!("  {:48} {:>12} B", p.join("/"), d.section(&path).unwrap().len());
            }
            for (name, blob) in rmap_of(&d) {
                let cmds = decode(&blob)?;
                println!("{name}: {} commands, checksums {}", cmds.len(), if cmds.iter().all(|c| c.checksum_ok()) { "ok" } else { "BAD" });
                for (i, c) in cmds.iter().enumerate() {
                    println!("  cmd {i:3} {}", fields::class_name(c.get(0)));
                    if commands {
                        let (named, rest) = fields::describe(c);
                        for (f, v) in named {
                            println!("      {:18} {}", f.name, v);
                        }
                        if !rest.is_empty() {
                            let r: Vec<String> = rest.iter().map(|(i, v)| format!("{i}:{v:x}")).collect();
                            println!("      opaque             {}", r.join(" "));
                        }
                    }
                }
            }
        }
        Cmd::Roundtrip { files } => {
            let mut bad = 0;
            for f in &files {
                let raw = std::fs::read(f)?;
                match Dxnn::from_bytes(&raw) {
                    Ok(mut d) => {
                        if d.to_bytes() == raw {
                            println!("ok    {}", f.display())
                        } else {
                            bad += 1;
                            println!("DIFF  {}", f.display())
                        }
                    }
                    Err(e) => {
                        bad += 1;
                        println!("ERROR {}: {e}", f.display())
                    }
                }
            }
            if bad > 0 {
                bail!("{bad} of {} files did not round-trip", files.len());
            }
        }
        Cmd::Reemit { file, target: t, output, profile, compile_version } => {
            let tg = target(&t)?;
            let raw = std::fs::read(&file)?;
            let src = Dxnn::from_bytes(&raw)?;
            let restring = profile.is_some() || compile_version.is_some();
            let prof = match profile {
                Some(p) => Some(Profile::by_name(&p).with_context(|| format!("unknown profile {p}"))?),
                None => compile_version.as_ref().map(|_| Profile::default()),
            };
            let prof = prof.map(|mut p| {
                if let Some(v) = &compile_version {
                    p.compile_version = v.clone();
                }
                p
            });
            let mut d = dxcc::reemit_with(tg.as_ref(), &src, prof)?;
            let out = d.to_bytes();
            if let Some(o) = output {
                std::fs::write(o, &out)?;
            }
            if restring {
                println!("rewrote {} ({} B)", file.display(), out.len());
                return Ok(());
            }
            if out == raw {
                println!("identical {} ({} B)", file.display(), raw.len());
            } else {
                bail!("{} differs ({} vs {} B)", file.display(), out.len(), raw.len());
            }
        }
        Cmd::Sim { file, graph, input, output, target: t } => {
            let tg = target(&t)?;
            let lin = decode_linear(tg.as_ref(), &read_linear_graph(&file, graph.as_deref())?)?;
            let xs = rows(&npy::read(&input)?)?;
            let mut out = Vec::new();
            for x in &xs {
                out.extend(lin.simulate(x));
            }
            npy::write_f32(&output, &[xs.len(), lin.spec.n], &out)?;
        }
        Cmd::VlaRow { input, output, profile, two_plane } => vla_row::reemit(&input, &output, &profile, two_plane)?,
        Cmd::VlaStepA { dir, output, profile } => {
            let g = graphs::vla_step_a(&dir)?;
            graphs::write_decoder("vla_step_a", g, &output, &profile)?;
        }
        Cmd::Linear { dir, inv, off, name, nchw, output, profile } => {
            let mut d = graphs::linear(&dir, name, inv, off, nchw, &profile)?;
            let issues = validate(&d)?;
            anyhow::ensure!(issues.is_empty(), "this layer shape is not supported: {}", issues.join("; "));
            d.write(&output)?;
        }
        Cmd::PrefillLinear { dir, rows, inv, off, two_plane, formatted_int8, formatted_low_scale, output, profile } => {
            let g = if formatted_int8 {
                graphs::formatted_prefill_linear(&dir, rows, formatted_low_scale)?
            } else {
                graphs::prefill_linear(&dir, rows, inv.context("--inv is required for FP32 input")?, off, two_plane)?
            };
            graphs::write_decoder("prefill_linear", g, &output, &profile)?;
        }
        Cmd::Rmsnorm { d, eps, gamma, fast_rsqrt, output, profile } => {
            let g = graphs::rmsnorm(d, eps, gamma.as_deref(), fast_rsqrt)?;
            graphs::write_decoder("rmsnorm", g, &output, &profile)?;
        }
        Cmd::MoeRouter { compact, ids_only, gate, bias, scale, output, profile } => {
            let g = graphs::moe_router(&gate, &bias, scale, compact, ids_only)?;
            graphs::write_decoder("moe_router", g, &output, &profile)?;
        }
        Cmd::MoeCombine { compact, output, profile } => {
            let g = graphs::moe_combine(compact)?;
            graphs::write_decoder("moe_combine", g, &output, &profile)?;
        }
        Cmd::MoeOutRouter { dir, bits, one_plane_o, output, profile } => {
            let g = graphs::moe_out_router(&dir, bits, one_plane_o)?;
            graphs::write_decoder("moe_out_router", g, &output, &profile)?;
        }
        Cmd::MoeCombineNext { dir, bits, one_plane_next, return_normed, output, profile } => {
            let g = graphs::moe_combine_next(&dir, bits, one_plane_next, return_normed)?;
            graphs::write_decoder("moe_combine_next", g, &output, &profile)?;
        }
        Cmd::Ling3TwoPlane { d, output, profile } => {
            let g = graphs::ling3_two_plane(d)?;
            graphs::write_decoder("ling3_two_plane", g, &output, &profile)?;
        }
        Cmd::Ling3Add { d, output, profile } => {
            let g = graphs::ling3_add(d)?;
            graphs::write_decoder("ling3_add", g, &output, &profile)?;
        }
        Cmd::Ling3PlusBalance { k, output, profile } => {
            let g = graphs::ling3_plus_balance(k)?;
            graphs::write_decoder("ling3_plus_balance", g, &output, &profile)?;
        }
        Cmd::Ling3PlusDescale { n, output, profile } => {
            let g = graphs::ling3_plus_descale(n)?;
            graphs::write_decoder("ling3_plus_descale", g, &output, &profile)?;
        }
        Cmd::Ling3Embed { d, output, profile } => {
            let g = graphs::ling3_embed(d)?;
            graphs::write_decoder("ling3_embed", g, &output, &profile)?;
        }
        Cmd::Ling3Rmsnorm { d, eps, output, profile } => {
            let g = graphs::ling3_rmsnorm(d, eps)?;
            graphs::write_decoder("ling3_rmsnorm", g, &output, &profile)?;
        }
        Cmd::Ling3Argmax { vocab, output, profile } => {
            let g = graphs::ling3_argmax(vocab)?;
            graphs::write_decoder("ling3_argmax", g, &output, &profile)?;
        }
        Cmd::Mega { args, fuse_add_rms, no_final_norm, until } => {
            let g = graphs::mega(&args, fuse_add_rms, no_final_norm, &until)?;
            graphs::write_decoder("mega", g, &args.output, &args.profile)?;
        }
        Cmd::ConvMega(args) => {
            let g = graphs::conv_mega(&args)?;
            graphs::write_decoder("conv_mega", g, &args.output, &args.profile)?;
        }
        Cmd::LfmChain { dir, output, fast_rsqrt, profile, down_k_split } => {
            let g = graphs::lfm_chain(&dir, down_k_split, fast_rsqrt)?;
            graphs::write_decoder("lfm_chain", g, &output, &profile)?;
        }
        Cmd::Gemma4Mega { args, one_plane_ple } => {
            let g = graphs::gemma4_mega(&args, one_plane_ple)?;
            graphs::write_decoder("gemma4_mega", g, &args.output, &args.profile)?;
        }
        Cmd::Shortconv2 { dir, output, profile, one_plane_in, until } => {
            let g = graphs::shortconv2(&dir, one_plane_in, &until)?;
            graphs::write_decoder("shortconv2", g, &output, &profile)?;
        }
        Cmd::Ffn2 {
            dir,
            output,
            profile,
            until,
            device_split,
            rows,
            vla_input_scales,
            raw_io,
            chunk,
            bits,
            one_plane_in,
            down_k_split,
            prefill_seq,
            two_plane_down,
            compact_ops,
        } => {
            use dxcc_target::m1a_graph::{FfnStage, Pwl, RowsIo, TwoPlaneFfn, ffn_rows_shapes, two_plane_ffn_rows};
            let stop = match until.as_deref() {
                None => FfnStage::Out,
                Some("x-planes") => FfnStage::XPlanes,
                Some("gate-up") => FfnStage::GateUp,
                Some("combined") => FfnStage::Combined,
                Some("silu") => FfnStage::Silu,
                Some("product") => FfnStage::Product,
                Some("planes") => FfnStage::Planes,
                Some("down") => FfnStage::Down,
                Some(s) => bail!("unknown stage {s}"),
            };
            let wbits = two_widths(bits.as_deref())?;
            let (commands, layers, bytes, d, f) = if let Some(r) = rows {
                let rd = |n: &str| npy::read(dir.join(n));
                let (q13, s13, q2, s2, silu) = (rd("q13.npy")?, rd("s13.npy")?, rd("q2.npy")?, rd("s2.npy")?, rd("silu.npy")?);
                let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("ffn2.json"))?)?;
                let num = |k: &str| cfg[k].as_f64().with_context(|| format!("ffn2.json: {k}"));
                if q13.shape.len() != 2 || q2.shape.len() != 2 || silu.data.len() != 47 {
                    bail!("expected q13 [2F, D], q2 [D, F] and 47 activation-table values");
                }
                let (d, f) = (q13.shape[1], q13.shape[0] / 2);
                let i8s = |a: &npy::Array| a.data.iter().map(|&v| v as i8).collect::<Vec<i8>>();
                let t = &silu.data;
                let pwl = Pwl { breaks: t[..15].try_into()?, slope: t[15..31].try_into()?, icpt: t[31..47].try_into()? };
                let (q13i, q2i) = (i8s(&q13), i8s(&q2));
                let opt = |n: &str| if dir.join(n).exists() { npy::read(dir.join(n)).map(Some) } else { Ok(None) };
                let (b13, b2) = (opt("b13.npy")?, opt("b2.npy")?);
                if b13.as_ref().is_some_and(|b| b.data.len() != 2 * f) || b2.as_ref().is_some_and(|b| b.data.len() != d) {
                    bail!("expected b13 [2F] and b2 [D]");
                }
                let m = TwoPlaneFfn {
                    d,
                    f,
                    k: num("k")? as f32,
                    inv_x: num("inv_x")? as f32,
                    off_x: cfg["off_x"].as_f64().unwrap_or(0.0) as f32,
                    q13: &q13i,
                    s13: &s13.data,
                    b13: b13.as_ref().map(|b| &b.data[..]),
                    q2: &q2i,
                    s2: &s2.data,
                    b2: b2.as_ref().map(|b| &b.data[..]),
                    silu: &pwl,
                    device_split: device_split || cfg["device_split"].as_bool() == Some(true),
                    one_plane_in: false,
                    one_plane_down: false,
                    down_k_split: cfg["down_split"].as_u64().unwrap_or(1) as usize,
                    wbits,
                    compact_ops,
                };
                let io = if raw_io { RowsIo::Raw } else { RowsIo::Formatted };
                let g = two_plane_ffn_rows(&m, r, chunk, stop, io)?;
                let out_ch = g.output.size / 4;
                let vla_input = vla_input_scales
                    .map(|path| -> Result<_> {
                        let scale = npy::read(path)?;
                        let w = scale.data.len();
                        anyhow::ensure!(
                            scale.shape == [w]
                                && w != 0
                                && w.next_multiple_of(64) == d
                                && scale.data.iter().all(|s| s.is_finite() && *s > 0.0)
                                && m.inv_x.is_finite()
                                && m.inv_x > 0.0
                                && m.k.is_finite()
                                && m.k > 0.0
                                && !m.device_split,
                            "invalid VLA FFN input scales, width or plane parameters"
                        );
                        Ok(serde_json::json!({
                            "version": 1, "kind": "ffn2", "logical_input": w,
                            "inv_bits": m.inv_x.to_bits(), "k_bits": m.k.to_bits(),
                            "scale_bits": scale.data.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                        }))
                    })
                    .transpose()?;
                write_graph_with_input(
                    &g,
                    "ffn2",
                    &profile,
                    &output,
                    ffn_rows_shapes(d, r, io, out_ch),
                    GraphIo { vla_input, ..Default::default() },
                )?;
                (g.commands, g.layers, g.weight.len(), d, f)
            } else {
                let (g, d, f) = graphs::ffn2(
                    &dir,
                    device_split,
                    one_plane_in,
                    down_k_split,
                    stop,
                    prefill_seq.map(usize::from),
                    two_plane_down,
                    wbits,
                    compact_ops,
                )?;
                let stats = (g.commands, g.layers, g.weight.len(), d, f);
                graphs::write("ffn2", g, &output, &profile)?;
                stats
            };
            println!("{}: d={d} f={f} commands={commands} layers={layers} weight_bytes={bytes}", output.display());
        }
        Cmd::ExpertTable { dirs, output, table, index, bits, profile } => {
            let wbits = two_widths(bits.as_deref())?;
            let (g, sections) = graphs::expert_table(&dirs, wbits)?;
            let bytes = sections[0].len();
            let stride = bytes.next_multiple_of(64);
            let mut blob = vec![0u8; stride * sections.len()];
            let mut experts = Vec::with_capacity(sections.len());
            for (i, (s, dir)) in sections.iter().zip(&dirs).enumerate() {
                blob[i * stride..i * stride + bytes].copy_from_slice(s);
                experts.push(serde_json::json!({
                    "expert": i, "offset": i * stride, "bytes": bytes, "sha256": dxcc::sha256_hex(s),
                    "source": dir.file_name().map(|n| n.to_string_lossy().into_owned()),
                }));
            }
            std::fs::write(&table, &blob).with_context(|| format!("write {}", table.display()))?;
            let commands = g.commands;
            graphs::write("ffn2", g, &output, &profile)?;
            let meta = serde_json::json!({
                "version": 1, "kind": "expert-table", "graph": output.file_name().map(|n| n.to_string_lossy().into_owned()),
                "bits": wbits, "count": sections.len(), "stride": stride, "weight_bytes": bytes,
                "table_bytes": blob.len(), "commands": commands, "experts": experts,
            });
            std::fs::write(&index, serde_json::to_vec_pretty(&meta)?).with_context(|| format!("write {}", index.display()))?;
            println!(
                "{}: experts={} commands={commands} weight_bytes={bytes} stride={stride} table_bytes={}",
                output.display(),
                sections.len(),
                blob.len()
            );
        }
        Cmd::ExpertSlots { dir, index, table, experts, output, bits, profile } => {
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&index).with_context(|| format!("read {}", index.display()))?)
                    .with_context(|| format!("parse {}", index.display()))?;
            let field = |k: &str| meta[k].as_u64().map(|v| v as usize).with_context(|| format!("{}: no {k}", index.display()));
            let (stride, bytes, count) = (field("stride")?, field("weight_bytes")?, field("count")?);
            let blob = std::fs::read(&table).with_context(|| format!("read {}", table.display()))?;
            anyhow::ensure!(blob.len() == field("table_bytes")?, "{} does not match {}", table.display(), index.display());
            let block = graphs::expert_graph(&dir, two_widths(bits.as_deref())?)?;
            // the table's own graph, next to the index
            let shared = index.with_file_name(meta["graph"].as_str().context("index without a graph")?);
            let d = Dxnn::read(&shared)?;
            let name = d.header["data"]["compiled_data"]["M1A_4K"].as_object().and_then(|g| g.keys().next().cloned());
            let rmap = name.and_then(|n| d.section(&["compiled_data", "M1A_4K", n.as_str(), "rmap"]).map(<[u8]>::to_vec));
            anyhow::ensure!(
                rmap.as_deref() == Some(&block.rmap[..]) && block.weight.len() == bytes,
                "{} does not compile to the commands of {}",
                dir.display(),
                shared.display()
            );
            let single = decode(&block.rmap)?;
            let g = graphs::expert_slots(&block, blob, stride, &experts)?;
            let mut slots = decode(&g.rmap)?;
            let words = dxcc_command::slots::differing_words(&single, &slots);
            let patch = dxcc_command::slots::patch_slot(&mut slots, single.len(), 0, experts[0], (stride / 64) as u64)?;
            let (commands, layers, out_bytes) = (g.commands, g.layers, g.memory.iter().find(|r| r.name == "OUTPUT").map_or(0, |r| r.size));
            graphs::write("ffn2-slots", g, &output, &profile)?;
            println!(
                "{}: slots={} experts={experts:?} of {count} commands={commands} layers={layers} output_bytes={out_bytes} \
                 patch_records_per_slot={:?} patch_words_per_slot={} words_differing_from_the_expert_graph={words:?}",
                output.display(),
                experts.len(),
                patch.records,
                patch.words,
            );
        }
        Cmd::Sequence { model, calib, output } => {
            let (g, x, y) = dxcc::sequence::compile(&model, &calib)?;
            write_graph_with_input(
                &g,
                "sequence",
                "own",
                &output,
                (x.shape, y.shape),
                GraphIo { names: Some((&x.name, &y.name)), ..Default::default() },
            )?;
        }
        Cmd::Cnn {
            model,
            output_name_encoded,
            calib,
            calib_extra,
            output,
            profile,
            emulate,
            emu_out,
            check,
            check_count,
            packed_inputs,
            rgb,
            rgb_formatter,
            resident,
            no_resident,
            float_out,
            probe,
            calib_method,
            ranges_in,
            ranges_out,
            outputs,
            host_in,
            host_out,
            emu_part,
        } => {
            let method = dxcc::cnn::Calib::parse(&calib_method)?;
            if check && check_count == 0 {
                bail!("--check-count must be positive with --check");
            }
            let mut ropts = dxcc::cnn::RangeOpts::default();
            if let Some(p) = &ranges_in {
                let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p)?)?;
                for (k, r) in v.as_object().context("--ranges-in: a JSON object")? {
                    let lo = r[0].as_f64().context("--ranges-in: [lo, hi]")?;
                    let hi = r[1].as_f64().context("--ranges-in: [lo, hi]")?;
                    ropts.fixed.insert(k.clone(), (lo as f32, hi as f32));
                }
            }
            if ranges_out.is_some() {
                ropts.table = Some(Default::default());
            }
            let rgb = rgb.as_deref().map(dxcc::cnn::Rgb::parse).transpose()?.map(|r| dxcc::cnn::Rgb { im2col: !rgb_formatter, ..r });
            let mut arrays = Vec::new();
            for path in std::iter::once(&calib).chain(&calib_extra) {
                let cal = npy::read(path)?;
                if cal.shape.len() != 4 || cal.shape[0] == 0 {
                    bail!("calibration images must be nonempty [N, C, H, W], got {:?}", cal.shape);
                }
                let per: usize = cal.shape[1..].iter().product();
                arrays.push(cal.data.chunks(per).map(<[f32]>::to_vec).collect::<Vec<_>>());
            }
            if arrays.iter().any(|a| a.len() != arrays[0].len()) {
                bail!("calibration arrays must have the same sample count");
            }
            let samples: Vec<Vec<Vec<f32>>> = (0..arrays[0].len()).map(|i| arrays.iter().map(|a| a[i].clone()).collect()).collect();
            let cut = dxcc::cnn::Cut { outputs, host_in, host_out };
            if output_name_encoded.is_some() && (!cut.is_empty() || !calib_extra.is_empty()) {
                bail!("--output-name-encoded requires a single uncut CNN");
            }
            if packed_inputs.is_some() && calib_extra.is_empty() {
                bail!("--packed-inputs requires a multi-input model with --calib-extra");
            }
            let mut c = dxcc::cnn::lower_with_inputs(&model, &samples, rgb, method, &mut ropts, &cut)?;
            let resident = resident_images(rgb.is_some(), resident, no_resident);
            c.graph.resident = resident;
            for part in c.parts.iter_mut() {
                part.graph.resident = resident;
            }
            if let (Some(p), Some(t)) = (&ranges_out, &ropts.table) {
                std::fs::write(p, serde_json::to_string(t)?)?;
            }
            if !cut.is_empty() || !calib_extra.is_empty() {
                std::fs::create_dir_all(&output)?;
                let mut placed = Vec::new();
                for (k, part) in c.parts.iter().enumerate() {
                    let (pg, at) = dxcc_target::m1a_cnn::compile_placed(&part.graph)?;
                    let ishape = cnn_input_shape(part.graph.bytes_in.then_some(&pg.input.shape_encoded[..]), rgb.is_some(), &c.input_shape);
                    let path = output.join(format!("g{k}.dxnn"));
                    write_graph_shaped(&pg, "cnn", &profile, &path, (ishape, vec![1, pg.output.size / 4]))?;
                    println!(
                        "{}: {} ops, {} commands, weight {} B, OUTPUT {} B, output {} B",
                        path.display(),
                        part.graph.ops.len(),
                        pg.commands,
                        pg.weight.len(),
                        pg.memory.iter().find(|m| m.name == "OUTPUT").map_or(0, |m| m.size),
                        pg.output.size
                    );
                    placed.push(at);
                }
                std::fs::write(output.join("map.json"), dxcc::cnn::parts_map(&c.parts, &placed).to_string())?;
                if let Some(dir) = &packed_inputs {
                    let model_graph = dxcc_onnx::load(&model)?;
                    let names: Vec<_> =
                        model_graph.inputs.iter().filter(|v| model_graph.konst(&v.name).is_none()).map(|v| v.name.clone()).collect();
                    std::fs::create_dir_all(dir)?;
                    for (i, sample) in samples.iter().enumerate() {
                        let packed = dxcc::cnn::pack_multi_input(&c.parts[0], &names, sample)?;
                        let bytes: Vec<u8> = packed.into_iter().map(|v| v as u8).collect();
                        std::fs::write(dir.join(format!("x_{i}.bin")), bytes)?;
                    }
                }
                if check && !calib_extra.is_empty() {
                    let model_graph = dxcc_onnx::load(&model)?;
                    let inputs: Vec<_> = model_graph.inputs.iter().filter(|v| model_graph.konst(&v.name).is_none()).collect();
                    let names: Vec<_> = inputs.iter().map(|v| v.name.clone()).collect();
                    let shapes: Vec<_> = inputs.iter().map(|v| v.shape.clone()).collect();
                    let fm = dxcc_calib::FloatModel::load_multi(&model, &shapes, &[])?;
                    let part = &c.parts[0];
                    for (sample_index, sample) in samples.iter().enumerate().take(check_count) {
                        let float = fm.run_multi(&sample.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
                        let packed = dxcc::cnn::pack_multi_input(part, &names, sample)?;
                        let trace = dxcc_target::m1a_cnn::emulate_trace(&part.graph, &packed)?;
                        for (output_index, output_value) in model_graph.outputs.iter().enumerate() {
                            let (_, id, lanes) = part
                                .values
                                .iter()
                                .find(|(name, _, _)| name == &output_value.name)
                                .with_context(|| format!("missing output {}", output_value.name))?;
                            let im = &part.graph.images[*id];
                            let hwc = trace.fp32[*id].as_ref().with_context(|| format!("missing FP32 output {}", output_value.name))?;
                            let mut nchw = vec![0.0; im.pixels() * lanes.len()];
                            for (ch, &lane) in lanes.iter().enumerate() {
                                for p in 0..im.pixels() {
                                    nchw[ch * im.pixels() + p] = hwc[p * im.c + lane];
                                }
                            }
                            let expected = &float[output_index];
                            if expected.len() != nchw.len() {
                                bail!("{}: output size differs from float model", output_value.name);
                            }
                            println!(
                                "sample {sample_index} output {}: cosine to float {:.6}, rel rms {:.5}",
                                output_value.name,
                                dxcc::cosine(&nchw, expected),
                                dxcc::rel_rms(&nchw, expected)
                            );
                        }
                    }
                }
                if let Some(dir) = &probe {
                    let part = c.parts.get(emu_part).context("--emu-part: no such graph")?;
                    write_probe(dir, &part.graph, &profile, rgb.is_some(), &c.input_shape)?;
                }
                if let Some(inp) = emulate {
                    use rayon::prelude::*;
                    let part = c.parts.get(emu_part).context("--emu-part: no such graph")?;
                    let a = npy::read(&inp)?;
                    let per: usize = a.shape[1..].iter().product();
                    let xs: Vec<Vec<f32>> = a.data.chunks(per).map(<[f32]>::to_vec).collect();
                    let traces: Vec<_> =
                        xs.par_iter().map(|x| dxcc_target::m1a_cnn::emulate_trace(&part.graph, x)).collect::<Result<_, _>>()?;
                    if let Some(dir) = &probe {
                        write_probe_values(dir, &part.graph, &traces)?;
                    }
                    let dir = output.join(format!("emu{emu_part}"));
                    std::fs::create_dir_all(&dir)?;
                    for &o in &part.graph.outputs {
                        let im = &part.graph.images[o];
                        if im.fp32 {
                            let f: Vec<f32> = traces.iter().flat_map(|t| t.fp32[o].clone().unwrap_or_default()).collect();
                            npy::write_f32(
                                dir.join(format!("fp_{o}.npy")),
                                &[xs.len(), im.pixels(), f.len() / xs.len() / im.pixels().max(1)],
                                &f,
                            )?;
                        } else {
                            let v: Vec<f32> = traces
                                .iter()
                                .flat_map(|t| {
                                    t.codes[o].as_ref().map(|k| k.v.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap_or_default()
                                })
                                .collect();
                            npy::write_f32(dir.join(format!("img_{o}.npy")), &[xs.len(), im.h, im.w, im.c], &v)?;
                        }
                    }
                    println!("{}: host model of graph {emu_part} on {} inputs", dir.display(), xs.len());
                }
                return Ok(());
            }
            let g = dxcc_target::m1a_cnn::compile(&c.graph)?;
            let ishape = match rgb {
                Some(_) => vec![1, c.input_shape[2], c.input_shape[3], 3],
                None => c.input_shape.clone(),
            };
            // New one-row filters retain the ONNX interface. Preserve x/y for all
            // previously supported graphs unless an encoded name was requested.
            let temporal =
                c.graph.ops.iter().any(|op| matches!(op, dxcc_target::m1a_cnn::Op::Conv(cv) if cv.spec.h == 1 && cv.spec.k == 3));
            let names = cnn_names(temporal, output_name_encoded.as_deref(), &c.input_name, &c.output_name)?;
            let io = GraphIo { names, output_name_encoded, ..Default::default() };
            write_graph_with_input(&g, "cnn", &profile, &output, (ishape, c.output_shape.clone()), io)?;
            println!(
                "{}: {} ops, {} commands, weight {} B, OUTPUT {} B",
                output.display(),
                c.graph.ops.len(),
                g.commands,
                g.weight.len(),
                g.memory.iter().find(|m| m.name == "OUTPUT").map_or(0, |m| m.size)
            );
            let run = |xs: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
                use rayon::prelude::*;
                xs.par_iter().map(|x| Ok(dxcc_target::m1a_cnn::emulate(&c.graph, x)?)).collect()
            };
            if check {
                let fm = dxcc_calib::FloatModel::load(&model, &c.input_shape, &[])?;
                for (i, xs) in samples.iter().enumerate().take(check_count) {
                    let x = &xs[0];
                    let f = &fm.run(x)?[0];
                    let xe = match rgb {
                        Some(r) => r.bytes(x, c.input_shape[2], c.input_shape[3]),
                        None => x.clone(),
                    };
                    let e = &run(std::slice::from_ref(&xe))?[0];
                    println!("sample {i}: cosine to float {:.6}, rel rms {:.5}", dxcc::cosine(e, f), dxcc::rel_rms(e, f));
                }
            }
            if let Some(dir) = &probe {
                write_probe(dir, &c.graph, &profile, rgb.is_some(), &c.input_shape)?;
            }
            if let Some(inp) = emulate {
                let a = npy::read(&inp)?;
                let per: usize = a.shape[1..].iter().product();
                let xs: Vec<Vec<f32>> = a.data.chunks(per).map(<[f32]>::to_vec).collect();
                if let Some(dir) = &probe {
                    use rayon::prelude::*;
                    let traces: Vec<_> =
                        xs.par_iter().map(|x| dxcc_target::m1a_cnn::emulate_trace(&c.graph, x)).collect::<Result<_, _>>()?;
                    write_probe_values(dir, &c.graph, &traces)?;
                }
                let ys = run(&xs)?;
                let flat: Vec<f32> = ys.concat();
                let mut shape = vec![xs.len()];
                shape.extend(&c.output_shape[1..]);
                npy::write_f32(emu_out.context("--emulate needs --emu-out")?, &shape, &flat)?;
                if let Some(fo) = float_out {
                    // the float model on the same images (normalized from the bytes for --rgb)
                    let fm = dxcc_calib::FloatModel::load(&model, &c.input_shape, &[])?;
                    let (h, w) = (c.input_shape[2], c.input_shape[3]);
                    let mut fl = Vec::new();
                    for x in &xs {
                        let xin = match rgb {
                            Some(r) => {
                                let mut v = vec![0f32; 3 * h * w];
                                for ch in 0..3 {
                                    for p in 0..h * w {
                                        v[ch * h * w + p] = (x[p * 3 + ch] / 255.0 - r.mean[ch]) / r.std[ch];
                                    }
                                }
                                v
                            }
                            None => x.clone(),
                        };
                        fl.extend(fm.run(&xin)?.swap_remove(0));
                    }
                    npy::write_f32(fo, &shape, &fl)?;
                }
            }
        }
        Cmd::Sconv { dir, output, profile, until, bits, compact_ops } => {
            use dxcc_target::m1a_graph::{ConvStage, TwoPlaneShortConv, two_plane_short_conv_until};
            let stop = match until.as_deref() {
                None => ConvStage::Out,
                Some("in-proj") => ConvStage::InProj,
                Some("combined") => ConvStage::Combined,
                Some("conv") => ConvStage::Conv,
                Some("product") => ConvStage::Product,
                Some("planes") => ConvStage::Planes,
                Some(s) => bail!("unknown stage {s}"),
            };
            let rd = |n: &str| npy::read(dir.join(n));
            let (qin, sin, qout, sout, taps) = (rd("qin.npy")?, rd("sin.npy")?, rd("qout.npy")?, rd("sout.npy")?, rd("taps.npy")?);
            let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("sconv.json"))?)?;
            let num = |k: &str| cfg[k].as_f64().with_context(|| format!("sconv.json: {k}"));
            if qin.shape.len() != 2 || qout.shape.len() != 2 || taps.shape.len() != 2 {
                bail!("expected qin [3D, D], qout [D, D] and taps [T, D]");
            }
            let d = qin.shape[1];
            let i8s = |a: &npy::Array| a.data.iter().map(|&v| v as i8).collect::<Vec<i8>>();
            let (qi, qo) = (i8s(&qin), i8s(&qout));
            let m = TwoPlaneShortConv {
                d,
                k: num("k")? as f32,
                inv_x: num("inv_x")? as f32,
                q_in: &qi,
                s_in: &sin.data,
                q_out: &qo,
                s_out: &sout.data,
                taps: &taps.data,
                wbits: two_widths(bits.as_deref())?,
                compact_ops,
            };
            let g = two_plane_short_conv_until(&m, stop)?;
            write_graph(&g, "sconv", &profile, &output)?;
            println!(
                "{}: d={d} taps={} commands={} layers={} weight_bytes={}",
                output.display(),
                taps.shape[0],
                g.commands,
                g.layers,
                g.weight.len()
            );
        }
        Cmd::Pack { input, output, bits, in_place, compact_prefetch, unpack, report } => {
            let mut d = Dxnn::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let reps = if unpack {
                let n = dxcc::unpack_file(&mut d)?;
                println!("{}: {n} commands back to INT8", output.display());
                Vec::new()
            } else {
                dxcc::pack_file_with_prefetch(&mut d, &dxcc::parse_widths(&bits)?, !in_place, compact_prefetch)?
            };
            let issues = validate(&d)?;
            if !issues.is_empty() {
                bail!("the packed file fails validation:\n{}", issues.join("\n"));
            }
            d.write(&output)?;
            for (g, r) in &reps {
                let mut by_width = std::collections::BTreeMap::new();
                for &(_, b) in &r.commands {
                    *by_width.entry(b).or_insert(0usize) += 1;
                }
                let widths: Vec<String> = by_width.iter().map(|(b, n)| format!("{n} at {b} bits")).collect();
                println!(
                    "{}: {g}: commands packed: {}; weight {} -> {} B ({}), fetched {} -> {} B",
                    output.display(),
                    if widths.is_empty() { "none".into() } else { widths.join(", ") },
                    r.weight_bytes.0,
                    r.weight_bytes.1,
                    if r.compacted { "tiles moved together" } else { "in place" },
                    r.fetch_bytes.0,
                    r.fetch_bytes.1
                );
                for n in &r.notes {
                    println!("  {n}");
                }
            }
            if let Some(path) = report {
                let v: Vec<serde_json::Value> = reps
                    .iter()
                    .map(|(g, r)| {
                        serde_json::json!({
                            "graph": g, "commands": r.commands, "compacted": r.compacted, "moved_blocks": r.moved_blocks,
                            "weight_bytes": [r.weight_bytes.0, r.weight_bytes.1], "fetch_bytes": [r.fetch_bytes.0, r.fetch_bytes.1],
                            "notes": r.notes,
                        })
                    })
                    .collect();
                std::fs::write(path, serde_json::to_string_pretty(&v)?)?;
            }
        }
        Cmd::Validate { files } => {
            let mut bad = 0;
            for f in &files {
                let (issues, warnings) = match Dxnn::read(f) {
                    Ok(d) => validate_with_warnings(&d).unwrap_or_else(|e| (vec![e.to_string()], Vec::new())),
                    Err(e) => (vec![e.to_string()], Vec::new()),
                };
                for w in warnings {
                    println!("{}: warning: {w}", f.display());
                }
                if issues.is_empty() {
                    println!("{}: ok", f.display());
                } else {
                    bad += 1;
                    for e in issues {
                        println!("{}: {e}", f.display());
                    }
                }
            }
            if bad > 0 {
                bail!("{bad} of {} files failed validation", files.len());
            }
        }
        Cmd::Refcheck { dir, target: t, verbose } => {
            let tg = target(&t)?;
            let res = dxcc::refcheck::check_dir(tg.as_ref(), &dir)?;
            let rt = res.iter().filter(|r| r.roundtrip).count();
            let emitted: Vec<_> = res.iter().filter(|r| r.emit_identical.is_some()).collect();
            let same = emitted.iter().filter(|r| r.emit_identical == Some(true)).count();
            let consts = res.iter().filter(|r| r.inv_off_equal == Some(true)).count();
            let quant: Vec<_> = res.iter().filter(|r| r.inv_off_equal.is_some()).collect();
            let mean = |f: &dyn Fn(&dxcc::refcheck::CaseResult) -> f64| quant.iter().map(|r| f(r)).sum::<f64>() / quant.len().max(1) as f64;
            for r in &res {
                if verbose || !r.roundtrip || r.emit_identical == Some(false) {
                    println!(
                        "{:28} roundtrip={} emit={:?} consts={:?} q={:.5} S={:.4} B={:.4} {}",
                        r.name,
                        r.roundtrip,
                        r.emit_identical,
                        r.inv_off_equal,
                        r.q_equal,
                        r.scale_equal,
                        r.bias_equal,
                        r.first_diff.clone().unwrap_or_default()
                    );
                }
            }
            println!(
                "cases {}: round-trip identical {rt}/{}; emitter identical {same}/{} lowered ({} outside the phase-1 lowering)",
                res.len(),
                res.len(),
                emitted.len(),
                res.len() - emitted.len()
            );
            println!(
                "own quantizer vs reference over {} cases: input constants equal {consts}; mean equal fraction q {:.6}, scale {:.4}, bias {:.4}",
                quant.len(),
                mean(&|r| r.q_equal),
                mean(&|r| r.scale_equal),
                mean(&|r| r.bias_equal)
            );
            let e2e = res.iter().filter(|r| r.end_to_end_identical == Some(true)).count();
            println!("end to end from ONNX + calibration (own quantizer): {e2e}/{} files identical", emitted.len());
            if rt != res.len() || same != emitted.len() {
                bail!("reference mismatch");
            }
        }
        Cmd::Check { model, file, graph, input, target: t, device } => {
            let tg = target(&t)?;
            let lin = decode_linear(tg.as_ref(), &read_linear_graph(&file, graph.as_deref())?)?;
            let xs = rows(&npy::read(&input)?)?;
            let fm = dxcc_calib::FloatModel::load(&model, &lin.input_shape, &[])?;
            let dev = device.map(|p| npy::read(p).and_then(|a| rows(&a))).transpose()?;
            for (i, x) in xs.iter().enumerate() {
                let fp = fm.run(x)?.remove(0);
                let sim = lin.simulate(x);
                let mut line =
                    format!("sample {i}: cos(sim, fp32) {:.6} rel_rms {:.3e}", dxcc::cosine(&sim, &fp), dxcc::rel_rms(&sim, &fp));
                if let Some(d) = &dev {
                    let y = &d[i];
                    line += &format!(" | cos(dev, fp32) {:.6} max|dev-sim|/max|sim| {:.3e}", dxcc::cosine(y, &fp), dxcc::max_rel(y, &sim));
                }
                println!("{line}");
            }
        }
        Cmd::Testgen { k, n, bias, flat, seed, frames, output } => {
            std::fs::create_dir_all(output.join("inputs"))?;
            let mut rng = dxcc::Lcg::new(seed);
            // rows with magnitudes spread over 1.6 decades, like real projections
            let mut w = vec![0f32; n * k];
            for r in 0..n {
                let mag = (0.05f64.ln() + rng.uniform() * (2.0f64 / 0.05).ln()).exp() / (k as f64).sqrt();
                for c in 0..k {
                    w[r * k + c] = (rng.normal() * mag) as f32;
                }
            }
            let b: Option<Vec<f32>> = bias.then(|| (0..n).map(|_| (rng.normal() * 0.3) as f32).collect());
            std::fs::write(output.join("model.onnx"), dxcc_onnx::linear_model(k, n, &w, b.as_deref(), flat, 18))?;
            let mut calib: Vec<f32> = (0..8 * k).map(|_| (rng.uniform() * 2.0 - 1.0) as f32).collect();
            calib[0] = -1.0;
            calib[k - 1] = 1.0;
            npy::write_f32(output.join("calib.npy"), &[8, k], &calib)?;
            let xs: Vec<f32> = (0..frames * k).map(|_| (rng.uniform() * 2.0 - 1.0) as f32).collect();
            npy::write_f32(output.join("inputs.npy"), &[frames, k], &xs)?;
            for f in 0..frames {
                let bytes: Vec<u8> = xs[f * k..(f + 1) * k].iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(output.join("inputs").join(format!("x_{f}.bin")), bytes)?;
            }
            println!("wrote {}", output.display());
        }
        Cmd::Diff { a, b } => {
            let (da, db) = (Dxnn::read(&a)?, Dxnn::read(&b)?);
            let (ra, rb) = (rmap_of(&da), rmap_of(&db));
            for ((na, ba), (_, bb)) in ra.iter().zip(&rb) {
                let (ca, cb) = (decode(ba)?, decode(bb)?);
                println!("{na}: {} vs {} commands", ca.len(), cb.len());
                for (i, (x, y)) in ca.iter().zip(&cb).enumerate() {
                    let d: Vec<String> = (0..dxcc_command::WORDS)
                        .filter(|&w| x.get(w) != y.get(w))
                        .map(|w| format!("w{w}:{:x}/{:x}", x.get(w), y.get(w)))
                        .collect();
                    if !d.is_empty() {
                        println!("  cmd {i}: {}", d.join(" "));
                    }
                }
            }
        }
        Cmd::ExtAttach { input, ext, output } => {
            let ext_spec: dxcc_pack::XyloExt =
                serde_json::from_slice(&std::fs::read(&ext).with_context(|| format!("reading {}", ext.display()))?)
                    .with_context(|| format!("parsing {}", ext.display()))?;
            let mut d = Dxnn::read(&input).with_context(|| format!("reading {}", input.display()))?;
            dxcc_pack::attach_xylo_ext(&mut d, &ext_spec)?;
            let out_bytes = d.to_bytes();
            std::fs::write(&output, &out_bytes)?;
            println!("{}: attached xylo_ext v{} ({} B total)", output.display(), ext_spec.version, out_bytes.len());
        }
        Cmd::ExtInspect { file } => {
            let d = Dxnn::read(&file).with_context(|| format!("reading {}", file.display()))?;
            match dxcc_pack::read_xylo_ext(&d)? {
                Some(ext) => println!("{}", serde_json::to_string_pretty(&ext)?),
                None => println!("{}: no xylo_ext section", file.display()),
            }
        }
        Cmd::Bundle { out, arch, graphs, host_tensors, tokenizer, chat_template, hybrid_dag, exec_chain, name, compress } => {
            let codec = dxcc_pack::Compression::parse(&compress)?;
            let arch_spec: dxcc_pack::ArchSpec =
                serde_json::from_slice(&std::fs::read(&arch).with_context(|| format!("reading {}", arch.display()))?)
                    .with_context(|| format!("parsing {}", arch.display()))?;
            let bundle_name = name.unwrap_or_else(|| {
                out.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| arch_spec.model_name.clone())
            });
            let mut builder = dxcc_pack::DxPackBuilder::new(bundle_name, arch_spec).compression(codec);
            if graphs.is_empty() {
                bail!("bundle requires at least one --graph name=file.dxnn");
            }
            for item in &graphs {
                let (gname, gpath) = item.split_once('=').with_context(|| format!("expected --graph name=file.dxnn, got '{item}'"))?;
                let role = dxcc_pack::infer_graph_role(gname);
                builder.add_dxnn_file(gname, role, gpath)?;
            }
            for item in &host_tensors {
                let (tname, tpath) = item.split_once('=').with_context(|| format!("expected --host-tensor name=file.bin, got '{item}'"))?;
                let bytes = std::fs::read(tpath).with_context(|| format!("reading {tpath}"))?;
                let dtype = if tpath.ends_with(".f32") {
                    dxcc_pack::HostDType::F32
                } else if tpath.ends_with(".f16") {
                    dxcc_pack::HostDType::F16
                } else if tpath.ends_with(".bf16") {
                    dxcc_pack::HostDType::Bf16
                } else if tpath.ends_with(".i8") {
                    dxcc_pack::HostDType::I8
                } else {
                    dxcc_pack::HostDType::Raw
                };
                let elems = bytes.len() / dtype.elem_size().max(1);
                builder.add_host_tensor(tname, dtype, vec![elems], dxcc_pack::HostTensorRole::Generic, bytes)?;
            }
            if let Some(p) = tokenizer {
                builder.set_tokenizer(std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?);
            }
            if let Some(p) = chat_template {
                builder.set_chat_template(std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?);
            }
            if let Some(p) = hybrid_dag {
                let dag: dxcc_pack::HybridDag = serde_json::from_slice(&std::fs::read(&p)?)?;
                builder.set_hybrid_dag(dag)?;
            }
            if let Some(p) = exec_chain {
                let chain: dxcc_pack::ExecChainSpec = serde_json::from_slice(&std::fs::read(&p)?)?;
                builder.set_exec_chain(chain)?;
            }
            let report = builder.write_to_file(&out)?;
            println!(
                "{}: {} graphs, {} host tensors, {} B total (weights {} -> {} B pooled, saved {} B dedup / {} B direct alias)",
                out.display(),
                report.graph_count,
                report.host_tensor_count,
                report.total_bytes,
                report.logical_weight_bytes,
                report.pooled_weight_bytes,
                report.dedup_saved_bytes,
                report.direct_alias_saved_bytes
            );
        }
        Cmd::ConvertDir { dir, output, arch, compress } => {
            let codec = dxcc_pack::Compression::parse(&compress)?;
            let arch_override = match arch {
                Some(p) => Some(serde_json::from_slice(&std::fs::read(&p)?)?),
                None => None,
            };
            let opts = dxcc_pack::ConvertOptions { bundle_name: None, arch_override, compression: codec };
            let report = dxcc_pack::convert_dir_to_dxpack(&dir, &output, &opts)?;
            println!(
                "{}: converted {} ({} graphs, {} host tensors, {} B total, saved {} B dedup)",
                output.display(),
                dir.display(),
                report.graph_count,
                report.host_tensor_count,
                report.total_bytes,
                report.dedup_saved_bytes
            );
        }
        Cmd::InspectBundle { file, verify } => {
            let reader = dxcc_pack::DxPackReader::open(&file).with_context(|| format!("reading {}", file.display()))?;
            let h = reader.header();
            let m = reader.manifest();
            let kind = if reader.is_xyloq() { "XYLOQ".to_owned() } else { format!("DXPK v{}", h.version) };
            println!(
                "{}: {kind} bundle='{}' arch={:?} ({}) sections={} graphs={} host_tensors={} total={} B",
                file.display(),
                m.bundle_name,
                m.arch.family,
                m.arch.model_name,
                reader.toc().len(),
                m.graphs.len(),
                m.host_tensors.len(),
                h.total_size
            );
            for p in &m.weight_pools {
                println!(
                    "  pool[{}] '{}': stored={} B logical={} B saved={} B (direct_alias_saved={} B) bits={:?}",
                    p.pool_id, p.name, p.total_bytes, p.logical_bytes, p.dedup_saved_bytes, p.direct_alias_saved_bytes, p.bitwidths
                );
            }
            for g in &m.graphs {
                println!(
                    "  graph {:24} role={:?} cmds={} rmap={} B weight={} B slices={}{}",
                    g.name,
                    g.role,
                    g.commands,
                    g.rmap_bytes,
                    g.weight_bytes,
                    g.weight_refs.len(),
                    if g.xylo_ext.is_some() { " [xylo_ext]" } else { "" }
                );
            }
            for t in &m.host_tensors {
                println!("  tensor {:23} {:?} {:?} role={:?} bytes={}", t.name, t.dtype, t.shape, t.role, t.byte_len);
            }
            if verify {
                let rep = dxcc_pack::DxPackValidator::validate(&reader, true);
                if rep.ok {
                    println!("verify: OK ({} sections CRC-32 + SHA-256 verified)", rep.sections_checked);
                } else {
                    for issue in &rep.issues {
                        println!("verify: FAIL: {issue}");
                    }
                    bail!("bundle verification failed with {} issue(s)", rep.issues.len());
                }
            }
        }
        Cmd::EmbedTable { f16, bf16, npy, vocab, dim, scale, with_acc, out_dir, profile, bake_row, graph_name, table_name, index_name } => {
            graphs::embed_table(
                f16.as_deref(),
                bf16.as_deref(),
                npy.as_deref(),
                vocab,
                dim,
                scale,
                with_acc,
                &out_dir,
                &profile,
                bake_row,
                &graph_name,
                &table_name,
                &index_name,
            )?;
        }
        Cmd::NormLinear { dir, output, one_plane, fast_rsqrt, bits, profile } => {
            let g = graphs::norm_linear(&dir, one_plane, fast_rsqrt, bits)?;
            graphs::write_decoder("norm_linear", g, &output, &profile)?;
        }
        Cmd::StageCopy { ch, output, profile } => {
            let g = dxcc_target::m1a_graph::stage_copy_graph(ch)?;
            graphs::write_decoder("stage_copy", g, &output, &profile)?;
        }
        Cmd::LingToken { output, profile } => {
            let g = dxcc_target::m1a_graph::device_core::ling_token()?;
            graphs::write_decoder("ling_token", g, &output, &profile)?;
        }
        Cmd::DrivingNative { output, profile } => {
            let g = dxcc_target::m1a_graph::openpilot::driving_native()?;
            graphs::write_decoder("driving_native", g, &output, &profile)?;
        }
        Cmd::MonitoringPad { output, profile } => {
            let g = dxcc_target::m1a_graph::device_core::monitoring_pad()?;
            graphs::write_decoder("monitoring_pad", g, &output, &profile)?;
        }
        Cmd::ResidentMove { words, rows, columns, weights, output, profile } => {
            use dxcc_target::m1a_graph::step_a::{resident_block_transpose_graph, resident_move_graph};
            let mut g =
                if rows == 1 && columns == 1 { resident_move_graph(words)? } else { resident_block_transpose_graph(rows, columns, words)? };
            if let Some(path) = weights {
                let bytes = std::fs::read(path)?;
                anyhow::ensure!(bytes.len() == g.weight.len(), "source must contain exactly {} bytes", g.weight.len());
                g.weight = bytes;
            }
            graphs::write_decoder("resident_move_v1", g, &output, &profile)?;
        }
        Cmd::TtsCodes { output, profile } => graphs::tts_codes(&output, &profile)?,
        Cmd::VlaFlow { affine, output, profile } => graphs::vla_flow(&affine, &output, &profile)?,
        Cmd::LingMla { dir, output, profile } => graphs::ling_mla(&dir, &output, &profile)?,
        Cmd::LingKda { dir, output, profile } => {
            graphs::write_decoder("ling_kda_v1", graphs::ling_kda(&dir)?, &output, &profile)?;
        }
        Cmd::SampleShard { width, rows, temperature, output, profile } => {
            let g = dxcc_target::m1a_graph::step_a::sample_shard_graph(width, rows, temperature)?;
            graphs::write_decoder("sample_shard_v1", g, &output, &profile)?;
        }
        Cmd::ResidentVector { op, width, output, profile } => {
            use dxcc_target::m1a_graph::device_core::{VectorOp, vector_graph};
            let (name, kind) = match op {
                ResidentVector::Rotary => ("resident_rotary_v1", VectorOp::Rotary),
                ResidentVector::Dot => ("resident_dot_v1", VectorOp::Dot),
                ResidentVector::Sum => ("resident_sum_v1", VectorOp::Sum),
                ResidentVector::Max => ("resident_max_v1", VectorOp::Max),
                ResidentVector::MaskedExp => ("resident_masked_exp_v1", VectorOp::MaskedExp),
                ResidentVector::Reciprocal => ("resident_reciprocal_v1", VectorOp::Reciprocal),
                ResidentVector::Winner => ("resident_winner_v1", VectorOp::Winner),
                ResidentVector::ShardWinner => ("resident_shard_winner_v1", VectorOp::ShardWinner),
            };
            graphs::write_decoder(name, vector_graph(kind, width)?, &output, &profile)?;
        }
        Cmd::ResidentQkNormRotary { heads, kv_heads, head_dim, eps, q_norm, k_norm, fast_rsqrt, output, profile } => {
            let g = graphs::resident_qk_norm_rotary(heads, kv_heads, head_dim, eps, q_norm.as_deref(), k_norm.as_deref(), fast_rsqrt)?;
            graphs::write_decoder("resident_qk_norm_rotary_v1", g, &output, &profile)?;
        }
        Cmd::VisionAttention { patches, output, profile } => {
            let g = dxcc_target::m1a_graph::device_core::camera::attention_graph(patches)?;
            graphs::write_named("vision_attention_v1", g, "vision_qkv_rope_v1", "context", &output, &profile)?;
        }
        Cmd::VisionKv { capacity, output, profile } => {
            let g = dxcc_target::m1a_graph::device_core::attention::camera_kv_graph(capacity)?;
            graphs::write_named("vision_kv_v1", g, "position_kv", "head_kv", &output, &profile)?;
        }
        Cmd::ResidentAttention { width, capacity, heads, kv_heads, residual, packed, pv_planes, output, profile } => {
            use dxcc_target::m1a_graph::device_core::attention::{Shape, attention_graph};
            let shape = Shape { width, capacity, heads, kv_heads, residual, packed };
            let name = format!("resident_attention_v1_pv{pv_planes}");
            graphs::write_named(&name, attention_graph(shape, pv_planes)?, &shape.input_name(), "context", &output, &profile)?;
        }
        Cmd::ResidentDraw { noise, temperature, output, profile } => {
            let bytes = std::fs::read(noise)?;
            let (words, remainder) = bytes.as_chunks::<4>();
            anyhow::ensure!(remainder.is_empty(), "noise row must contain whole float32 values");
            let row: Vec<_> = words.iter().copied().map(f32::from_le_bytes).collect();
            let g = dxcc_target::m1a_graph::device_core::draw_graph(&row, temperature)?;
            graphs::write_decoder("resident_draw_v1", g, &output, &profile)?;
        }
        Cmd::StageScale { ch, scale, output, profile } => {
            let g = graphs::stage_scale(ch, scale.as_deref())?;
            graphs::write_decoder("stage_scale", g, &output, &profile)?;
        }
        Cmd::AddRmsnorm { d, eps, gamma, fast_rsqrt, output, profile } => {
            let g = graphs::add_rmsnorm(d, eps, gamma.as_deref(), fast_rsqrt)?;
            graphs::write_decoder("add_rmsnorm", g, &output, &profile)?;
        }
        Cmd::HeadNorm { scale, dim, output, profile } => {
            let g = graphs::head_norm(&scale, dim)?;
            graphs::write_decoder("head_norm", g, &output, &profile)?;
        }
        Cmd::VisionSplice { ch, output, profile } => {
            let g = dxcc_target::m1a_graph::vision_splice_graph(ch)?;
            graphs::write_decoder("vision_splice", g, &output, &profile)?;
        }
        Cmd::RmsnormGraph { dim, gamma, eps, fast_rsqrt, output, profile } => {
            let g = graphs::rmsnorm_graph(dim, gamma.as_deref(), eps, fast_rsqrt)?;
            graphs::write_decoder("rmsnorm", g, &output, &profile)?;
        }
        Cmd::ResidualAdd { dim, scale, output, profile } => {
            let g = dxcc_target::m1a_graph::residual_add_scaled_graph(dim, scale)?;
            graphs::write_decoder("residual_add", g, &output, &profile)?;
        }
        Cmd::ResidualRmsnorm { dim, gamma, eps, fast_rsqrt, output, profile } => {
            let g = graphs::residual_rmsnorm(dim, gamma.as_deref(), eps, fast_rsqrt)?;
            graphs::write_decoder("residual_rmsnorm", g, &output, &profile)?;
        }
        Cmd::RmsnormResidual { dim, gamma, eps, scalar, fast_rsqrt, output, profile } => {
            let g = graphs::rmsnorm_residual(dim, gamma.as_deref(), eps, scalar, fast_rsqrt)?;
            graphs::write_decoder("rmsnorm_residual", g, &output, &profile)?;
        }
        Cmd::Gemma4PleCombine { dim, ple_norm, eps, fast_rsqrt, output, profile } => {
            let g = graphs::gemma4_ple_combine(dim, &ple_norm, eps, fast_rsqrt)?;
            graphs::write_decoder("gemma4_ple_combine", g, &output, &profile)?;
        }
        Cmd::FinalNormHead { gamma, in_scale, eps, absmax_only, fast_rsqrt, output, profile } => {
            let g = graphs::final_norm_head(gamma.as_deref(), in_scale.as_deref(), eps, absmax_only, fast_rsqrt)?;
            graphs::write_decoder("final_norm_head", g, &output, &profile)?;
        }
        Cmd::HeadArgmax { from_dxnn, dir, inv, off, out_scale, bits, valid_n, talker_penalty, output, profile } => {
            let g =
                graphs::head_argmax(from_dxnn.as_deref(), dir.as_deref(), inv, off, bits, valid_n, out_scale.as_deref(), talker_penalty)?;
            graphs::write_decoder("head_argmax", g, &output, &profile)?;
        }
        Cmd::ArgmaxReduce { shards, width, output, profile } => {
            let g = if let Some(shards) = shards {
                dxcc_target::m1a_graph::argmax_reduce_graph(shards)?
            } else {
                dxcc_target::m1a_graph::argmax_reduce_values_graph(width.unwrap_or(64))?
            };
            graphs::write_decoder("argmax_reduce", g, &output, &profile)?;
        }
        Cmd::Openpilot { out_dir, profile } => {
            graphs::openpilot(&out_dir, &profile)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cnn_preserved_names_must_be_nonempty() {
        for (temporal, encoded) in [(true, None), (false, Some("%18")), (true, Some("%18"))] {
            assert!(cnn_names(temporal, encoded, "", "y").is_err());
            assert!(cnn_names(temporal, encoded, "x", "").is_err());
            assert_eq!(cnn_names(temporal, encoded, "x", "y").unwrap(), Some(("x", "y")));
        }
        assert!(cnn_names(false, Some(""), "x", "y").is_err());
        assert_eq!(cnn_names(false, None, "", "").unwrap(), None);
    }

    /// The images of an RGB graph stay in SRAM unless --no-resident; other graphs only with
    /// --resident; the two flags exclude each other.
    #[test]
    fn resident_is_the_default_with_rgb() {
        let parse = |extra: &[&str]| -> Option<bool> {
            let base = ["dxcc", "cnn", "m.onnx", "--calib", "c.npy", "-o", "g.dxnn"];
            let cli = Cli::try_parse_from(base.iter().chain(extra)).ok()?;
            match cli.cmd {
                Cmd::Cnn { rgb, resident, no_resident, .. } => Some(resident_images(rgb.is_some(), resident, no_resident)),
                _ => None,
            }
        };
        let rgb = ["--rgb", "0.485,0.456,0.406:0.229,0.224,0.225"];
        assert_eq!(parse(&rgb), Some(true));
        assert_eq!(parse(&[&rgb[..], &["--no-resident"]].concat()), Some(false));
        assert_eq!(parse(&[]), Some(false));
        assert_eq!(parse(&["--resident"]), Some(true));
        assert_eq!(parse(&["--resident", "--no-resident"]), None);
    }

    #[test]
    fn cnn_input_shape_follows_the_input_kind() {
        let model = [1, 3, 480, 640];
        assert_eq!(cnn_input_shape(None, false, &model), [1, 3, 480, 640]);
        assert_eq!(cnn_input_shape(None, true, &model), [1, 480, 640, 3]);
        assert_eq!(cnn_input_shape(Some(&[1, 20, 64, 3]), true, &model), [1, 20, 64, 3]);
    }

    #[test]
    fn pack_subcommands_parse() {
        assert!(Cli::try_parse_from(["dxcc", "ext-attach", "in.dxnn", "--ext", "e.json", "-o", "out.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ext-inspect", "out.dxnn"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "dxcc",
                "bundle",
                "--out",
                "m.dxpack",
                "--arch",
                "arch.json",
                "--graph",
                "prefill=p.dxnn",
                "--graph",
                "decode=d.dxnn",
                "--host-tensor",
                "embed=e.bin",
                "--tokenizer",
                "tok.json",
                "--compress",
                "zstd",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["dxcc", "convert-dir", "model_dir", "-o", "m.dxpack", "--compress", "lz4"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "inspect-bundle", "m.dxpack", "--verify"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "moe-router", "--gate", "g.npy", "--bias", "b.npy", "-o", "r.dxnn"]).is_ok());
        assert!(
            Cli::try_parse_from(["dxcc", "moe-router", "--gate", "g.npy", "--bias", "b.npy", "--scale", "2.5", "-o", "r.dxnn"]).is_ok()
        );
        assert!(Cli::try_parse_from(["dxcc", "moe-combine", "-o", "c.dxnn"]).is_ok());
        assert!(
            Cli::try_parse_from(["dxcc", "embed-table", "--f16", "e.f16", "--vocab", "151936", "--dim", "2048", "--out-dir", "out"])
                .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "dxcc",
                "embed-table",
                "--f16",
                "e.f16",
                "--vocab",
                "151936",
                "--dim",
                "2048",
                "--scale",
                "12.0",
                "--out-dir",
                "out"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "dxcc",
                "embed-table",
                "--bf16",
                "e.bf16",
                "--vocab",
                "262144",
                "--dim",
                "1536",
                "--scale",
                "39.19",
                "--out-dir",
                "out"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "dxcc",
                "embed-table",
                "--bf16",
                "embed.bf16",
                "--vocab",
                "33792",
                "--dim",
                "1024",
                "--with-acc",
                "--out-dir",
                "out"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["dxcc", "norm-linear", "l00_dir", "--bits", "6", "-o", "l00_norm_qkv.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "stage-copy", "--ch", "2048", "-o", "stage_att0.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "stage-scale", "--ch", "4096", "-o", "stage_att.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "add-rmsnorm", "--d", "3072", "--eps", "1e-5", "-o", "add_rmsnorm.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "head-norm", "--scale", "head_scale.f32", "--dim", "3072", "-o", "head_norm.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "vision-splice", "--ch", "2048", "-o", "vision_splice.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "rmsnorm-graph", "--dim", "2048", "--eps", "1e-6", "-o", "rmsnorm.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "residual-add", "--dim", "2048", "-o", "residual_add.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "residual-rmsnorm", "--dim", "2048", "--eps", "1e-6", "-o", "res_rms.dxnn"]).is_ok());
        assert!(
            Cli::try_parse_from(["dxcc", "rmsnorm-residual", "--dim", "1536", "--eps", "1e-6", "--scalar", "1.0", "-o", "rms_res_s.dxnn"])
                .is_ok()
        );
        assert!(
            Cli::try_parse_from(["dxcc", "gemma4-ple-combine", "--dim", "1536", "--ple-norm", "p.npy", "--eps", "1e-6", "-o", "ple.dxnn"])
                .is_ok()
        );
        assert!(Cli::try_parse_from(["dxcc", "final-norm-head", "--gamma", "g.npy", "--in-scale", "s.npy", "-o", "fn.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "final-norm-head", "--in-scale", "s.npy", "--absmax-only", "-o", "am.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "argmax-reduce", "--shards", "25", "-o", "argmax_reduce.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "argmax-reduce", "--width", "64", "-o", "reduce.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "head-argmax", "--from-dxnn", "head00.dxnn", "-o", "head00_argmax.dxnn"]).is_ok());
        assert!(
            Cli::try_parse_from(["dxcc", "head-argmax", "--from-dxnn", "head00.dxnn", "--valid-n", "40", "-o", "head00_argmax.dxnn"])
                .is_ok()
        );
        assert!(
            Cli::try_parse_from(["dxcc", "head-argmax", "--from-dxnn", "head00.dxnn", "--out-scale", "os.npy", "-o", "head00_argmax.dxnn"])
                .is_ok()
        );
        assert!(
            Cli::try_parse_from(["dxcc", "head-argmax", "--from-dxnn", "t_head.dxnn", "--talker-penalty", "-o", "t_head_argmax.dxnn"])
                .is_ok()
        );
        assert!(Cli::try_parse_from(["dxcc", "openpilot", "--out-dir", "openpilot_graphs"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "moe-out-router", "d", "--bits", "6", "-o", "or.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "moe-combine-next", "d", "--bits", "6", "--return-normed", "-o", "cn.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ling3-two-plane", "--d", "1536", "-o", "tp.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ling3-add", "--d", "1536", "-o", "add.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ling3-plus-balance", "--k", "2048", "-o", "bal.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ling3-plus-descale", "--n", "8192", "-o", "des.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ling3-embed", "--d", "1536", "-o", "emb.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ling3-rmsnorm", "--d", "1536", "--eps", "1e-6", "-o", "rms.dxnn"]).is_ok());
        assert!(Cli::try_parse_from(["dxcc", "ling3-argmax", "--vocab", "157184", "-o", "am.dxnn"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "dxcc",
                "resident-qk-norm-rotary",
                "--heads",
                "16",
                "--kv-heads",
                "8",
                "--head-dim",
                "128",
                "--eps",
                "1e-6",
                "-o",
                "qk.dxnn",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["dxcc", "resident-vector", "shard-winner", "--width", "19", "-o", "sw.dxnn"]).is_ok());
    }
}
