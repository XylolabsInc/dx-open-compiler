// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Extract the quantized matrix of a serial or batched linear DXNN.

use anyhow::{Context, Result, ensure};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: extract_linear GRAPH.dxnn DIR [--with-rows | --published-rows]";
    let file = PathBuf::from(args.next().context(usage)?);
    let dir = PathBuf::from(args.next().context(usage)?);
    let rows_flag = args.next();
    ensure!(rows_flag.as_ref().is_none_or(|arg| arg == "--with-rows" || arg == "--published-rows") && args.next().is_none(), "{usage}");
    let file = dxcc_container::Dxnn::read(&file)?;
    let (linear, rows) = if rows_flag.as_ref().is_some_and(|arg| arg == "--published-rows") {
        dxcc_sim::Graph::from_dxnn(&file)?;
        dxcc::decode_published_linear_rows(&file)?
    } else {
        dxcc::decode_linear_rows(&dxcc_target::m1a::M1a, &file)?
    };
    let (n, k) = (linear.spec.n, linear.spec.k);

    std::fs::create_dir_all(&dir)?;
    let mut header = format!("{{'descr': '|i1', 'fortran_order': False, 'shape': ({n}, {k}), }}");
    header.push_str(&" ".repeat((64 - (11 + header.len()) % 64) % 64));
    header.push('\n');
    let mut file = BufWriter::new(std::fs::File::create(dir.join("q.npy"))?);
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&u16::try_from(header.len())?.to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for chunk in linear.q.chunks(8192) {
        let bytes: Vec<u8> = chunk.iter().map(|&value| value as u8).collect();
        file.write_all(&bytes)?;
    }
    file.flush()?;
    dxcc::npy::write_f32(dir.join("s.npy"), &[n], &linear.scale)?;
    dxcc::npy::write_f32(dir.join("b.npy"), &[n], &linear.bias)?;
    if rows_flag.is_some() {
        println!("{n} {k} {:?} {:?} {rows}", linear.inv, linear.off);
    } else {
        println!("{n} {k} {:?} {:?}", linear.inv, linear.off);
    }
    Ok(())
}
