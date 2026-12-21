// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#![forbid(unsafe_code)]

use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use dxcc_sim::{Graph, golden};

#[derive(Parser)]
#[command(version, about = "Host simulator for documented DEEPX DX-M1 graphs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Replay synchronous resident calls over stdin/stdout without reloading each graph.
    Stream {
        #[arg(required = true)]
        graphs: Vec<PathBuf>,
    },
    /// Run concatenated logical FP32 frames
    Run {
        graph: PathBuf,
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 1)]
        frames: usize,
        /// Use a resident row instead of the graph's WEIGHT section.
        #[arg(long)]
        weights: Option<PathBuf>,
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
    Time { graph: PathBuf },
}

fn main() -> Result<()> {
    let args = Cli::parse();
    let path = match &args.command {
        Command::Stream { graphs } => return stream(graphs),
        Command::Run { graph, .. } | Command::Check { graph, .. } | Command::Coverage { graph } | Command::Time { graph } => graph,
    };
    let mut graph = Graph::read(path).with_context(|| format!("decode {}", path.display()))?;
    match &args.command {
        Command::Stream { .. } => unreachable!(),
        Command::Run { input, output, frames, weights, .. } => {
            if let Some(file) = weights {
                graph.bind_weights(&fs::read(file)?)?;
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
        Command::Time { .. } => {
            let t = graph.approximate_latency();
            println!("Approximate per frame, one core and one serial submission");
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

// LE graph index, bound WEIGHT byte count (0 for ordinary graphs), then
// WEIGHT and one FP32 frame. Reply with one logical FP32 output frame.
fn stream(paths: &[PathBuf]) -> Result<()> {
    use std::io::{BufRead, Read, Write};
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let mut graphs: Vec<_> = paths.iter().map(|path| Graph::read(path).map(|g| (g, None))).collect::<Result<_, _>>()?;
    while !input.fill_buf()?.is_empty() {
        let mut header = [0; 8];
        input.read_exact(&mut header)?;
        let id = u32::from_le_bytes(header[..4].try_into()?) as usize;
        let weight = u32::from_le_bytes(header[4..].try_into()?) as usize;
        let (g, expected) = graphs.get_mut(id).context("invalid graph index")?;
        anyhow::ensure!(weight <= 32768 * 4 && *expected.get_or_insert(weight) == weight, "invalid or inconsistent WEIGHT binding");
        if weight > 0 {
            let mut bytes = vec![0; weight];
            input.read_exact(&mut bytes)?;
            g.bind_weights(&bytes)?;
        }
        let mut frame = vec![0; g.input_shape().iter().product::<usize>() * 4];
        input.read_exact(&mut frame)?;
        output.write_all(&g.run_bytes(&frame, 1)?)?;
        output.flush()?;
    }
    Ok(())
}
