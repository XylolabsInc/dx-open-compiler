// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#![forbid(unsafe_code)]

use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use dxcc_sim::{Graph, golden, latency::Calibration};

#[derive(Parser)]
#[command(version, about = "Host simulator for documented DEEPX DX-M1 graphs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run concatenated logical FP32 or device-formatted INT8 input frames
    Run {
        graph: PathBuf,
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 1)]
        frames: usize,
        /// Read the WEIGHT region from this file instead of the graph (a rebound WEIGHT base)
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Byte offset of the rebound region in --weights (a multiple of 64, like the device base)
        #[arg(long, default_value_t = 0, requires = "weights")]
        weights_offset: usize,
    },
    /// Compare logical FP32 outputs with recorded device files
    Check {
        graph: PathBuf,
        #[arg(long)]
        golden: PathBuf,
    },
    /// Describe the decoded command forms and weight widths
    Coverage { graph: PathBuf },
    /// Estimate approximate serial latency per submission
    Time {
        graph: PathBuf,
        /// Use the fit from before the silicon calibration (4.861 µs per command)
        #[arg(long)]
        legacy: bool,
        /// Also print the work counts the estimate is built from
        #[arg(long)]
        work: bool,
    },
}

fn main() -> Result<()> {
    let args = Cli::parse();
    let path = match &args.command {
        Command::Run { graph, .. } | Command::Check { graph, .. } | Command::Coverage { graph } | Command::Time { graph, .. } => graph,
    };
    let mut graph = Graph::read(path).with_context(|| format!("decode {}", path.display()))?;
    match &args.command {
        Command::Run { input, output, frames, weights, weights_offset, .. } => {
            if let Some(file) = weights {
                let region = fs::read(file).with_context(|| format!("read {}", file.display()))?;
                let (at, len) = (*weights_offset, graph.weight_bytes());
                if at % 64 != 0 || at.checked_add(len).is_none_or(|end| end > region.len()) {
                    anyhow::bail!(
                        "--weights-offset {at} with {len} bytes does not fit {} ({} bytes, 64-byte units)",
                        file.display(),
                        region.len()
                    );
                }
                graph.bind_weights(&region[at..at + len])?;
            }
            let raw = fs::read(input).with_context(|| format!("read {}", input.display()))?;
            let result = graph.run_bytes(&raw, *frames)?;
            fs::write(output, result).with_context(|| format!("write {}", output.display()))?;
        }
        Command::Check { golden, .. } => {
            let probe_inputs = path.with_extension("inputs");
            let inputs = if golden.join(format!("{}_0.bin", graph.input_name())).is_file() { golden } else { &probe_inputs };
            let frames = golden::check(&graph, inputs, golden)?;
            println!("{frames} frame(s) match bit for bit");
        }
        Command::Time { legacy, work, .. } => {
            let calibration = if *legacy { Calibration::Legacy } else { Calibration::Silicon };
            let t = graph.approximate_latency_with(calibration);
            if *work {
                let w = graph.work();
                println!(
                    "work commands={} weight_bytes={} weight_codes={} macs={} device_tensor_bytes={} input_bytes={} output_bytes={}",
                    w.commands, w.weight_bytes, w.weight_codes, w.macs, w.device_tensor_bytes, w.input_bytes, w.output_bytes
                );
            }
            println!("Approximate per frame, one core and one serial submission ({calibration:?} calibration)");
            println!("  NPU          {:9.2} µs", t.npu_us);
            println!("  Host/DMA     {:9.2} µs", t.host_dma_us);
            println!("  Serial total {:9.2} µs", t.serial_us());
        }
        Command::Coverage { .. } => {
            let coverage = graph.coverage();
            println!("{} · {:?} → {:?}", graph.name(), graph.input_shape(), graph.output_shape());
            println!("{} decoded commands", coverage.commands);
            for (kind, count) in coverage.kinds {
                let words = coverage.fields[kind].iter().map(usize::to_string).collect::<Vec<_>>().join(" ");
                println!("  {kind} {count} · word offsets {words}");
            }
            for (width, count) in coverage.weight_fetches {
                println!("  W{width} weight fetches {count}");
            }
        }
    }
    Ok(())
}
