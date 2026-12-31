// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Structural only. No disassembly or payload bytes in the output.
use anyhow::Result;
use n40c_container::{BinBlob, BlobKind, N40File, TailSection};
use n40c_ext::{hex_encode, sha256_bytes};
use n40c_isa::{decode_stream, ledger::check_bundle};
use serde_json::{Value, json};
use std::{collections::BTreeMap, io};

pub(super) fn print(file: &N40File, offsets: &[Vec<usize>]) -> Result<()> {
    let mut bundles = vec![];
    let describe = |b: &BinBlob, offset: usize| -> Result<Value> {
        let len = b.data.len();
        let mut v = json!({"kind":b.kind.to_u32(),"bytes":len,"locs":b.locs});
        if matches!(b.kind, BlobKind::Instructions | BlobKind::Bootstrap) {
            let mut ops = BTreeMap::<String, usize>::new();
            for w in decode_stream(&b.data).map_err(anyhow::Error::msg)? {
                *ops.entry(format!("{:02x}", w.major_opcode())).or_default() += 1;
            }
            v["offset"] = json!(offset);
            v["sha256"] = json!(hex_encode(&sha256_bytes(&b.data)));
            v["ops"] = json!(ops);
        }
        Ok(v)
    };
    for (b, offsets) in file.bundles.iter().zip(offsets) {
        check_bundle(b, file.header.target_arch, file.header.format_version)
            .map_err(anyhow::Error::msg)?;
        let blobs = b
            .blobs
            .iter()
            .zip(offsets)
            .map(|(blob, &offset)| describe(blob, offset))
            .collect::<Result<Vec<_>>>()?;
        let mut groups = vec![];
        let mut modes = Value::Null;
        let mut entries = vec![];
        match &b.tail {
            TailSection::V7Rlc(gs) => {
                for g in gs {
                    groups.push(
                        json!({"regions":g.regions,"patches":g.patches,"targets":g.target_blobs}),
                    );
                }
            }
            TailSection::V8InbIvg { inb, ivg } => {
                modes = json!(ivg);
                for (e, &offset) in inb.iter().zip(&offsets[b.blobs.len()..]) {
                    let mut v = describe(&e.blob, offset)?;
                    v["variant"] = json!(e.variant_id);
                    entries.push(v);
                    groups.push(json!({"regions":e.regions,"patches":e.patches}));
                }
            }
        }
        bundles.push(json!({"mta":b.mta,"cores":b.cores,"inputs":b.inputs,"outputs":b.outputs,
            "sql":b.sql,"cad":b.cad,"rmi":b.rmi,"blobs":blobs,"groups":groups,"inb":entries,"ivg":modes}));
    }
    let metadata = file
        .mma
        .iter()
        .map(|e| e.decode_json())
        .collect::<Result<Vec<_>, _>>()?;
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"header":file.header,"mma":metadata,"bundles":bundles}),
    )?;
    println!();
    Ok(())
}
