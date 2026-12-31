// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! One linear and one convolution program, compared with a direct calculation.
//!
//! Run with the path of a disposable output directory. No device or external weights.
use n40c_container::{NPU40_DRAM_BASE_ADDR, N40File, TARGET_ARCH_NPU40U_RB_USB, TailSection};
use n40c_sim::{Npu40Vm, VmConfig, VmMode, validate_container};
use n40c_target::probes_p2::npu40u::{Kernel, emit};
use std::{fs, path::PathBuf};

fn samples(mut seed: u32, n: usize, radius: i8) -> Vec<i8> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) % (2 * radius as u32 + 1)) as i8 - radius
        })
        .collect()
}

// Direct OIHW cross-correlation. No packed bytes, simulator math, or plan evaluator.
fn reference(x: &[i8], w: &[i8], s: usize, k: usize) -> Vec<i8> {
    let mut y = Vec::new();
    for row in 0..s {
        for col in 0..s {
            for out in 0..64 {
                let mut acc = 0i32;
                for r in 0..k {
                    for t in 0..k {
                        let a = (row + r).wrapping_sub(k / 2);
                        let b = (col + t).wrapping_sub(k / 2);
                        if a >= s || b >= s {
                            continue;
                        }
                        for c in 0..64 {
                            acc += i32::from(x[(a * s + b) * 64 + c])
                                * i32::from(w[((out * 64 + c) * k + r) * k + t]);
                        }
                    }
                }
                y.push(((acc + 2) >> 2).clamp(-128, 127) as i8);
            }
        }
    }
    y
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::args_os().nth(1).ok_or("need output directory")?);
    fs::create_dir_all(&dir)?;
    assert!(emit(Kernel::LinearW8, &[0; 64]).is_err());
    assert!(emit(Kernel::Conv3x3W4, &vec![8; 64 * 64 * 9]).is_err());
    audit_containers(&dir)?;
    for (op, name, s, k) in [
        (Kernel::LinearW8, "linear", 1, 1),
        (Kernel::Conv3x3W4, "conv", 4, 3),
    ] {
        let weights = samples(20261227, 4096 * k * k, if k == 1 { 19 } else { 7 });
        let bytes = emit(op, &weights)?.to_bytes();
        let path = dir.join(format!("{name}.n40"));
        fs::write(&path, &bytes)?;
        let file = N40File::parse(&fs::read(&path)?)?;
        assert_eq!(file.to_bytes(), bytes);
        assert_eq!(
            (file.header.target_arch, file.header.format_version),
            (TARGET_ARCH_NPU40U_RB_USB, 7)
        );
        let b = &file.bundles[0];
        assert_eq!(b.cores.len(), 1);
        assert_eq!(b.cores[0].mode_mask, 32);
        let TailSection::V7Rlc(g) = &b.tail else {
            panic!("version")
        };
        assert_eq!(g.len(), 2);
        assert_eq!(g[1].target_blobs[0].blob_slot, 16);
        let report = validate_container(&file);
        println!(
            "{name} {} bytes, roundtrip exact, {} validation errors, {} warnings",
            bytes.len(),
            report.errors().count(),
            report.warnings().count()
        );
        assert!(report.is_ok(), "{report:?}");
        for delta in [0, 0x200000] {
            let mut vm = Npu40Vm::new(VmConfig {
                mode: VmMode::Single,
                ddr_banks: 1,
                relocate_ddr_base: Some(NPU40_DRAM_BASE_ADDR + delta),
                ..VmConfig::for_target(n40c_container::TargetProfile::Npu40uRbUsb)
            })?;
            let mut prog = vm.load_n40(&file)?;
            for call in 0..2 {
                assert_eq!(prog.has_booted_cold, call == 1);
                let x = samples(11 + call, s * s * 64, 5);
                let y = reference(&x, &weights, s, k);
                // Poison output before every call to catch stale or skipped stores.
                vm.ddr.write_host(prog.outputs[0].1, &vec![0x5a; y.len()])?;
                let result = vm.execute_loaded(&mut prog, &[&x])?;
                let got = &result.outputs[0].data_i8;
                let miss = got.iter().zip(&y).filter(|(a, b)| a != b).count()
                    + got.len().abs_diff(y.len());
                println!(
                    "{name} relocation +{delta:#x} call {call} mismatch {miss}/{} distinct {}",
                    y.len(),
                    y.iter().collect::<std::collections::BTreeSet<_>>().len()
                );
                if miss != 0 {
                    return Err("byte mismatch".into());
                }
            }
        }
    }
    Ok(())
}

// Fixtures contain only instructions emitted by the open builders.
fn audit_containers(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    use n40c_container::{BlobKind, InbEntry, TARGET_ARCH_NPU40_RB};
    use n40c_isa::{ledger::check_bundle, npu40u::NPU40U_DDR_BASE};
    let usb = emit(Kernel::LinearW8, &[1; 4096])?;
    for target in [TARGET_ARCH_NPU40_RB, TARGET_ARCH_NPU40U_RB_USB] {
        for version in [7, 8] {
            let mut model = usb.clone();
            model.header.target_arch = target;
            model.header.format_version = version;
            if version == 8 {
                model.gcx = Some([0; 20]);
                let b = &mut model.bundles[0];
                let TailSection::V7Rlc(groups) = &b.tail else {
                    unreachable!()
                };
                let mut inb = Vec::new();
                let mut remain = Vec::new();
                for blob in b.blobs.drain(..) {
                    if matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap) {
                        let addr = blob.locs[0].npu_addr;
                        let group = groups
                            .iter()
                            .find(|g| g.target_blobs[0].blob_addr == addr)
                            .unwrap();
                        inb.push(InbEntry {
                            blob,
                            regions: group.regions.clone(),
                            patches: group.patches.clone(),
                            variant_id: 0,
                        });
                    } else {
                        remain.push(blob);
                    }
                }
                b.blobs = remain;
                b.tail = TailSection::V8InbIvg {
                    inb,
                    ivg: Vec::new(),
                };
            }
            model.recompute_checksums();
            let raw = model.to_bytes();
            let (parsed, spans) = N40File::parse_with_blob_offsets(&raw)?;
            assert_eq!(parsed.to_bytes(), raw);
            check_bundle(&parsed.bundles[0], target, version)?;
            fs::write(dir.join(format!("fixture-{target}-v{version}.n40")), &raw)?;
            let mut checksum = raw.clone();
            checksum[spans[0][0]] ^= 1;
            assert!(N40File::parse(&checksum).is_err());
        }
    }
    println!("full fixtures 4/4 exact round trips; 4/4 rejected checksum mutations");

    for (name, mutation) in [
        ("slot", 0),
        ("PC", 1),
        ("duplicate", 2),
        ("wrong side", 3),
        ("missing L0", 4),
        ("missing L1", 5),
        ("overlapping input and output", 6),
    ] {
        let mut model = usb.clone();
        let b = &mut model.bundles[0];
        let TailSection::V7Rlc(groups) = &mut b.tail else {
            unreachable!()
        };
        let load = groups[0]
            .patches
            .iter_mut()
            .find(|p| !p.dma_load_sites.is_empty())
            .unwrap();
        match mutation {
            0 => groups[0].target_blobs[0].blob_slot = 91,
            1 => load.dma_load_sites[0] = u32::MAX,
            2 => load.dma_load_sites.push(load.dma_load_sites[0]),
            3 => load.dma_store_sites.push(load.dma_load_sites.remove(0)),
            4 => load.movi_sites.clear(),
            5 => load.dma_load_sites.clear(),
            6 => b.outputs[0].locs[0].npu_addr = b.inputs[0].locs[0].npu_addr,
            _ => unreachable!(),
        }
        let mut vm = Npu40Vm::new(VmConfig::for_target(
            n40c_container::TargetProfile::Npu40uRbUsb,
        ))?;
        assert!(vm.load_n40(&model).is_err(), "{name}");
        assert_eq!(vm.ddr.allocated_pages(), 0, "{name}");
        println!("rejected {name} before allocating DDR pages");
    }

    let mut vm = Npu40Vm::new(VmConfig {
        relocate_ddr_base: Some(NPU40U_DDR_BASE + 0xffff_f000),
        ..VmConfig::for_target(n40c_container::TargetProfile::Npu40uRbUsb)
    })?;
    assert!(vm.load_n40(&usb).is_err());
    assert_eq!(vm.ddr.allocated_pages(), 0);
    println!("rejected relocated extent past the virtual bank before allocating DDR pages");
    Ok(())
}
