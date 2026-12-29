// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use dxcc_container::Dxnn;
use dxcc_sim::{Graph, InputOrder, golden, latency::Calibration};

#[derive(Parser)]
#[command(version, about = "Host simulator for documented DEEPX DX-M1 graphs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// The NPU graph to use from a file that holds several (see the `graphs` command)
    #[arg(long, global = true, value_name = "NAME")]
    npu_graph: Option<String>,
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

fn output_paths<'a>(names: &[&str], output: &'a Path) -> Result<Vec<&'a Path>> {
    if names.len() == 1 {
        return Ok(vec![output]);
    }
    let output = output.to_str().context("expected UTF-8 name=path output pairs")?;
    let mut by_name = BTreeMap::new();
    let mut paths = BTreeSet::new();
    for (name, file) in named_files(output).map_err(|err| anyhow::anyhow!("{err} (expected {names:?})"))? {
        let path = Path::new(file);
        ensure!(names.contains(&name), "unknown output {name:?} (expected {names:?})");
        ensure!(by_name.insert(name, path).is_none(), "output {name:?} supplied twice");
        ensure!(paths.insert(path), "output file {file:?} supplied twice");
    }
    names.iter().map(|name| by_name.get(name).copied().with_context(|| format!("missing output {name:?} (expected {names:?})"))).collect()
}

#[derive(Subcommand)]
enum Command {
    /// Run concatenated FP32, INT8 or UINT8 image frames
    Run {
        graph: PathBuf,
        /// Input file, or comma-separated name=path pairs for a graph with multiple inputs
        input: PathBuf,
        /// Output file, or comma-separated name=path pairs for a graph with multiple outputs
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
        /// Read recorded input frames from this directory
        #[arg(long)]
        inputs: Option<PathBuf>,
        /// Byte order of an INT8 input [default: logical]
        #[arg(long, value_enum)]
        input_order: Option<Order>,
    },
    /// List the NPU graphs of a file in execution order
    Graphs { graph: PathBuf },
    /// Describe the decoded command forms and weight widths
    Coverage { graph: PathBuf },
    /// Estimate approximate serial latency per submission
    Time {
        graph: PathBuf,
        /// Use the fit from before the silicon calibration (4.861 µs per command)
        #[arg(long)]
        legacy: bool,
        /// Also print the work counts of the graph
        #[arg(long)]
        work: bool,
    },
}

fn main() -> Result<()> {
    let args = Cli::parse();
    let path = match &args.command {
        Command::Run { graph, .. }
        | Command::Check { graph, .. }
        | Command::Graphs { graph }
        | Command::Coverage { graph }
        | Command::Time { graph, .. } => graph,
    };
    if let Command::Graphs { .. } = args.command {
        let file = Dxnn::read(path).with_context(|| format!("read {}", path.display()))?;
        for name in dxcc_sim::npu_graphs(&file)? {
            println!("{name}");
        }
        return Ok(());
    }
    let mut graph = match &args.npu_graph {
        Some(name) => Dxnn::read(path).map_err(Into::into).and_then(|file| Graph::from_dxnn_named(&file, name)),
        None => Graph::read(path),
    }
    .with_context(|| format!("decode {}", path.display()))?;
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
            let names = graph.outputs().map(|(name, _)| name).collect::<Vec<_>>();
            let paths = output_paths(&names, output)?;
            let files = if graph.inputs().len() == 1 {
                vec![(graph.input_name(), input.as_path())]
            } else {
                let input = input.to_str().context("expected UTF-8 name=path input pairs")?;
                named_files(input)?.into_iter().map(|(name, path)| (name, Path::new(path))).collect()
            };
            let raw = files
                .iter()
                .map(|&(_, path)| fs::read(path).with_context(|| format!("read {}", path.display())))
                .collect::<Result<Vec<_>>>()?;
            let named: Vec<_> = files.iter().zip(&raw).map(|(&(name, _), bytes)| (name, bytes.as_slice())).collect();
            let result = graph.run_named_outputs_bytes_in(&named, *frames, order)?;
            for ((_, bytes), path) in result.into_iter().zip(paths) {
                fs::write(path, bytes).with_context(|| format!("write {}", path.display()))?;
            }
        }
        Command::Check { golden, inputs, input_order: order, .. } => {
            let probe_inputs = path.with_extension("inputs");
            let inputs = inputs.as_deref().unwrap_or_else(|| {
                if graph.inputs().all(|(name, _)| golden.join(format!("{name}_0.bin")).is_file()) { golden } else { &probe_inputs }
            });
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
        Command::Graphs { .. } => {}
        Command::Coverage { .. } => {
            let coverage = graph.coverage();
            if graph.outputs().len() > 1 {
                println!("{} · {:?} → {:?}", graph.name(), graph.inputs().collect::<Vec<_>>(), graph.outputs().collect::<Vec<_>>());
            } else if graph.inputs().len() == 1 {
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

    #[test]
    fn named_output_paths_follow_tensor_names() {
        let names = ["right", "left"];
        assert_eq!(output_paths(&names, Path::new("left=a.bin,right=b=2.bin")).unwrap(), [Path::new("b=2.bin"), Path::new("a.bin")]);
        assert_eq!(output_paths(&["one"], Path::new("file=version.bin")).unwrap(), [Path::new("file=version.bin")]);
        for (file, reason) in [
            ("o.bin", r#"expected name=path, found "o.bin" (expected ["right", "left"])"#),
            ("left=a.bin", "missing output"),
            ("left=a.bin,left=b.bin", "supplied twice"),
            ("left=a.bin,right=a.bin", "output file"),
            ("left=a.bin,bad=b.bin", "unknown output"),
        ] {
            assert!(output_paths(&names, Path::new(file)).unwrap_err().to_string().contains(reason));
        }
    }
}
