// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Odd packed widths. DX-M1 decodes 7- and 5-bit weights in the layout of the even widths (width
//! in bits at word 125/210 bits 10:3, 64 signed lanes LSB-first per row) and gives the same outputs
//! as the INT8 storage of the same values; widths 3 and 1 return wrong outputs. `dxcc pack` must
//! write W5 and W7 tiles that dxcc-sim runs to the INT8 outputs bit for bit.
//!
//! With `DXCC_W7_KIT` set, the silicon receipts of the dx-arch `w7-width` kit are golden outputs:
//! the directory holds `graphs/p{5,7}_{dram,mac}.dxnn` (the probes that ran on DX-M1 on
//! 2026-12-21), `twins/w7_{dram,mac}_t{5,7}.dxnn` (their INT8 twins) and
//! `in/k2048_s{1,128}/x_0.bin`. Both the probe and our own pack of its twin must simulate to the
//! output DX-M1 returned.

use dxcc::{Lcg, pack_file, unpack_file};
use dxcc_container::Dxnn;
use dxcc_emit::{LinearLayer, Profile, emit_linear};
use dxcc_sim::Graph;
use dxcc_target::m1a_check::{Regions, check};
use dxcc_target::m1a_pack::{Width, Widths, tiles, width, width_field};
use sha2::{Digest, Sha256};
use std::path::Path;

fn section<'a>(d: &'a Dxnn, name: &'a str) -> &'a [u8] {
    d.section(&["compiled_data", "M1A_4K", "npu_0", name]).unwrap()
}

fn issues(d: &Dxnn) -> Vec<String> {
    let info: serde_json::Value = serde_json::from_slice(section(d, "rmap_info")).unwrap();
    let size = |n: &str| info["memory"].as_array().unwrap().iter().find(|m| m["name"] == n).unwrap()["size"].as_u64().unwrap();
    let r = Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
    assert_eq!(r.weight, section(d, "weight").len() as u64);
    check(&dxcc_command::decode(section(d, "rmap")).unwrap(), &r)
}

/// An INT8 linear layer of `n` outputs over `k` inputs whose codes lie on the grid of `bits`.
fn linear(k: usize, n: usize, bits: u8, rng: &mut Lcg) -> Dxnn {
    let target = dxcc_target::by_name("M1A").unwrap();
    let half = 1i32 << (bits - 1);
    let q: Vec<i8> = (0..n * k).map(|_| (((rng.uniform() * f64::from(2 * half)) as i32 - half).min(half - 1)) as i8).collect();
    let scale: Vec<f32> = (0..n).map(|_| 0.001 + 0.01 * rng.uniform() as f32).collect();
    let bias: Vec<f32> = (0..n).map(|_| rng.normal() as f32).collect();
    let layer = LinearLayer {
        spec: dxcc_target::LinearSpec { k, n, flat_input: false },
        input_name: "x".into(),
        output_name: "y".into(),
        input_shape: vec![1, k, 1, 1],
        output_shape: vec![1, n, 1, 1],
        op_type: "Conv".into(),
        node_name: "fc".into(),
        node_inputs: vec!["x".into(), "w".into()],
        attrs: Default::default(),
        calib_num: 8,
        calib_method: "minmax".into(),
    };
    let data = dxcc_target::LinearData { q: &q, scale: &scale, bias: &bias, inv: 120.0, off: 0.0 };
    let mut d = emit_linear(target.as_ref(), &layer, &data, &Profile::own()).unwrap();
    Dxnn::from_bytes(&d.to_bytes()).unwrap()
}

fn reread(mut d: Dxnn) -> Dxnn {
    Dxnn::from_bytes(&d.to_bytes()).unwrap()
}

fn bits_of(d: &Dxnn) -> Vec<Option<u8>> {
    tiles(&dxcc_command::decode(section(d, "rmap")).unwrap()).iter().map(|t| t.bits).collect()
}

#[test]
fn w5_and_w7_linear_layers_simulate_as_their_int8_values() {
    let mut rng = Lcg::new(57);
    for (k, n) in [(512, 320), (2048, 256)] {
        for bits in [5u8, 7] {
            let int8 = linear(k, n, bits, &mut rng);
            // automatic packing still picks the next even width
            let mut auto = int8.clone();
            let reps = pack_file(&mut auto, &Widths::all(Width::Auto), true).unwrap();
            assert!(reps[0].1.commands.iter().all(|&(_, b)| b == bits + 1), "{k}x{n} W{bits}: {reps:?}");

            let mut packed = int8.clone();
            let reps = pack_file(&mut packed, &Widths::all(Width::Bits(bits)), true).unwrap();
            let rep = &reps[0].1;
            assert!(rep.compacted && !rep.commands.is_empty() && rep.commands.iter().all(|&(_, b)| b == bits), "{rep:?}");
            let packed = reread(packed);
            assert_eq!(issues(&packed), Vec::<String>::new(), "{k}x{n} W{bits}");
            assert_eq!(section(&packed, "weight").len(), 8 * n + n * k * usize::from(bits) / 8);
            assert!(bits_of(&packed).iter().all(|&b| b == Some(bits)));
            for c in dxcc_command::decode(section(&packed, "rmap")).unwrap() {
                for w in [125, 210] {
                    let f = width_field(c.get(w));
                    assert!(f == 0 || f == u32::from(bits) || f == 8, "word {w}: {:#x}", c.get(w));
                }
            }

            let x: Vec<f32> = (0..k).map(|_| rng.normal() as f32).collect();
            let a = Graph::from_dxnn(&int8).unwrap().run(&x).unwrap();
            let b = Graph::from_dxnn(&packed).unwrap().run(&x).unwrap();
            assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "{k}x{n} W{bits}: outputs differ");

            let mut back = packed.clone();
            assert_eq!(unpack_file(&mut back).unwrap(), rep.commands.len());
            let back = reread(back);
            assert_eq!((section(&back, "rmap"), section(&back, "weight")), (section(&int8, "rmap"), section(&int8, "weight")));
        }
    }
}

#[test]
fn widths_three_and_one_are_refused() {
    let mut rng = Lcg::new(31);
    let int8 = linear(512, 320, 2, &mut rng);
    for bits in [1u8, 3] {
        assert!(pack_file(&mut int8.clone(), &Widths::all(Width::Bits(bits)), true).is_err());
    }
    // a W2 graph whose width fields say 3 (or 1) is refused by the checker and by the simulator
    let mut w2 = int8.clone();
    pack_file(&mut w2, &Widths::all(Width::Bits(2)), true).unwrap();
    let w2 = reread(w2);
    for field in [1u32, 3] {
        let mut cmds = dxcc_command::decode(section(&w2, "rmap")).unwrap();
        for c in &mut cmds {
            for w in [125, 210] {
                if width(c.get(w)) == Some(2) {
                    let v = (c.get(w) & !(0xFF << 3)) | (field << 3);
                    c.set(w, v);
                }
            }
        }
        let mut d = w2.clone();
        d.set_section(&["compiled_data", "M1A_4K", "npu_0", "rmap"], dxcc_container::Kind::Bytes, dxcc_command::encode(&mut cmds, true));
        let d = reread(d);
        assert!(!issues(&d).is_empty(), "width field {field}");
        assert!(Graph::from_dxnn(&d).is_err(), "width field {field}");
    }
}

fn sha256_hex(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

/// DX-M1 outputs of the `w7-width` probes (M.2 module, driver 3.2.2, 2026-12-21 19:14). The DRAM
/// base files are the device's own `y_0.bin`; on the MAC base the run reported `out=match` against
/// these expected outputs.
const SILICON: [(&str, &str, u8, &str); 4] = [
    ("p5_dram", "k2048_s1", 5, "5cd6de4cfabf73e5bacb4358af18f27349f762f2b7e7dcfae90008fee8f8791d"),
    ("p7_dram", "k2048_s1", 7, "4238ff1fe58b609a113090e2b9a4b568c0550c138a881855a16598ab532dba41"),
    ("p5_mac", "k2048_s128", 5, "27d7f927719cab3a1e496220a02656df6e9603dc3c2e65319c157d920936c568"),
    ("p7_mac", "k2048_s128", 7, "4c8aa2e87f6ef8559e13997cfc7e2bc027ab6a234084682faf22adc26a7b42fd"),
];

#[test]
fn w7_width_kit_matches_silicon() {
    let Some(kit) = std::env::var_os("DXCC_W7_KIT") else {
        eprintln!("DXCC_W7_KIT unset: silicon receipts not checked");
        return;
    };
    let kit = Path::new(&kit);
    for (name, input, bits, silicon) in SILICON {
        let x = std::fs::read(kit.join("in").join(input).join("x_0.bin")).unwrap();
        let probe = Dxnn::from_bytes(&std::fs::read(kit.join("graphs").join(format!("{name}.dxnn"))).unwrap()).unwrap();
        assert!(bits_of(&probe).iter().all(|&b| b == Some(bits)), "{name}");
        let y = Graph::from_dxnn(&probe).unwrap().run_bytes(&x, 1).unwrap();
        assert_eq!(sha256_hex(&y), silicon, "{name}: the probe that ran on DX-M1");

        let base = name.split('_').nth(1).unwrap();
        let twin = Dxnn::from_bytes(&std::fs::read(kit.join("twins").join(format!("w7_{base}_t{bits}.dxnn"))).unwrap()).unwrap();
        let mut ours = twin.clone();
        pack_file(&mut ours, &Widths::all(Width::Bits(bits)), true).unwrap();
        let ours = reread(ours);
        assert_eq!(issues(&ours), Vec::<String>::new(), "{name}");
        assert!(bits_of(&ours).iter().all(|&b| b == Some(bits)), "{name}");
        let y = Graph::from_dxnn(&ours).unwrap().run_bytes(&x, 1).unwrap();
        assert_eq!(sha256_hex(&y), silicon, "{name}: dxcc pack --bits {bits} of the INT8 twin");
    }
}
