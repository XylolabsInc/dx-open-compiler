// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#![forbid(unsafe_code)]

use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use dxcc_sim::{Graph, InputOrder, golden, latency::Calibration};

#[derive(Parser)]
#[command(version, about = "Host simulator for documented DEEPX DX-M1 graphs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Order {
    /// The graph's input shape order, which dx_open_rt --inputs reads
    Logical,
    /// The blocks of 64 channels in the device's INPUT region
    Blocked,
}

impl From<Order> for InputOrder {
    fn from(order: Order) -> Self {
        match order {
            Order::Logical => Self::Logical,
            Order::Blocked => Self::Blocked,
        }
    }
}

/// The order for `--input-order`, logical when it is absent.
fn chosen(order: Option<Order>) -> InputOrder {
    order.map_or_else(InputOrder::default, Into::into)
}

/// Both orders usually have the same size, so say which one an INT8 input is read in.
fn input_order(graph: &Graph, order: Option<Order>) -> InputOrder {
    if order.is_none() && graph.takes_int8() {
        eprintln!("INT8 input read in logical order, as dx_open_rt reads it (--input-order blocked for device blocks)");
    }
    chosen(order)
}

fn named_files(input: &str) -> Result<Vec<(&str, &str)>> {
    input
        .split(',')
        .map(|pair| {
            pair.split_once('=')
                .filter(|(name, path)| !name.is_empty() && !path.is_empty())
                .with_context(|| format!("expected name=path, found {pair:?}"))
        })
        .collect()
}

#[derive(Subcommand)]
enum Command {
    /// Run concatenated FP32, INT8 or UINT8 image frames
    Run {
        graph: PathBuf,
        /// Input file, or comma-separated name=path pairs for a graph with multiple inputs
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 1)]
        frames: usize,
        /// Byte order of an INT8 input [default: logical]
        #[arg(long, value_enum)]
        input_order: Option<Order>,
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
        /// Byte order of an INT8 input [default: logical]
        #[arg(long, value_enum)]
        input_order: Option<Order>,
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
        Command::Run { input, output, frames, input_order: order, weights, weights_offset, .. } => {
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
            let order = input_order(&graph, *order);
            let result = if graph.inputs().len() == 1 {
                let raw = fs::read(input).with_context(|| format!("read {}", input.display()))?;
                graph.run_bytes_in(&raw, *frames, order)?
            } else {
                let input = input.to_str().context("expected UTF-8 name=path input pairs")?;
                let files = named_files(input)?;
                let raw =
                    files.iter().map(|&(_, path)| fs::read(path).with_context(|| format!("read {path}"))).collect::<Result<Vec<_>>>()?;
                let named: Vec<_> = files.iter().zip(&raw).map(|(&(name, _), bytes)| (name, bytes.as_slice())).collect();
                graph.run_named_bytes_in(&named, *frames, order)?
            };
            fs::write(output, result).with_context(|| format!("write {}", output.display()))?;
        }
        Command::Check { golden, input_order: order, .. } => {
            let probe_inputs = path.with_extension("inputs");
            let inputs =
                if graph.inputs().all(|(name, _)| golden.join(format!("{name}_0.bin")).is_file()) { golden } else { &probe_inputs };
            let frames = golden::check_in(&graph, inputs, golden, input_order(&graph, *order))?;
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
            if graph.inputs().len() == 1 {
                println!("{} · {:?} → {:?}", graph.name(), graph.input_shape(), graph.output_shape());
            } else {
                println!("{} · {:?} → {:?}", graph.name(), graph.inputs().collect::<Vec<_>>(), graph.output_shape());
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn order(args: &[&str]) -> InputOrder {
        match Cli::try_parse_from([&["dxcc-sim"], args].concat()).unwrap().command {
            Command::Run { input_order, .. } | Command::Check { input_order, .. } => chosen(input_order),
            _ => unreachable!(),
        }
    }

    #[test]
    fn int8_files_default_to_the_runtime_order() {
        for args in [&["run", "g", "x", "y"][..], &["check", "g", "--golden", "d"]] {
            assert_eq!(order(args), InputOrder::Logical);
            assert_eq!(order(&[args, &["--input-order", "logical"]].concat()), InputOrder::Logical);
            assert_eq!(order(&[args, &["--input-order", "blocked"]].concat()), InputOrder::Blocked);
        }
    }

    #[test]
    fn named_input_paths_use_the_first_equals_sign() {
        assert_eq!(named_files("image=one.bin,calib=version=2.bin").unwrap(), [("image", "one.bin"), ("calib", "version=2.bin")]);
        for input in ["x.bin", "=x.bin", "x=", "x=one.bin,"] {
            assert!(named_files(input).is_err());
        }
    }
}
