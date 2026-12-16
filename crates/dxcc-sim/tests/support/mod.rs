// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use anyhow::Result;
use dxcc_command::{Command, encode};
use dxcc_container::Dxnn;
use dxcc_emit::{LayerMeta, Profile, assemble};
use dxcc_quant::numerics::{InputQuant, t15};
use dxcc_target::m1a::M1a;
use dxcc_target::m1a_graph::{GraphBuilder, Pwl, TwoPlaneFfn, two_plane_ffn};
use dxcc_target::{ConvData, ConvSpec, LinearData, LinearSpec, MemRegion, NpuGraph, Target, TensorLayout, m1a_rows};
use serde::Serialize;

pub const FRAMES: usize = 3;

#[derive(Serialize)]
pub struct Linear {
    pub k: usize,
    pub n: usize,
    pub q: Vec<i8>,
    pub s: Vec<f32>,
    pub b: Vec<f32>,
    pub inv: f32,
    pub off: f32,
}

impl Linear {
    pub fn new(k: usize, n: usize, seed: usize, bits: u8, (inv, off): (f32, f32)) -> Self {
        let half = 1usize << (bits - 1);
        let q = (0..k * n).map(|i| (noise(i, seed) as usize % (2 * half)) as i16 - half as i16).map(|q| q as i8).collect();
        // Include low FP32 significand bits so coefficient truncation changes the result.
        let s = (0..n).map(|i| f32::from_bits(0x3790_0081 + ((i % 31) as u32) * 37_125)).collect();
        let b = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.0023).collect();
        Self { k, n, q, s, b, inv, off }
    }

    fn linear_data(&self) -> LinearData<'_> {
        LinearData { q: &self.q, scale: &self.s, bias: &self.b, inv: self.inv, off: self.off }
    }

    fn conv_data(&self) -> ConvData<'_> {
        ConvData { q: &self.q, scale: &self.s, bias: &self.b, inv: self.inv, off: self.off }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Reference {
    Linear { layer: Linear },
    Conv { layer: Linear, kernel: usize, stride: usize, depthwise: bool },
    Ffn { up: Linear, down: Linear, k: f32, silu: Vec<f32>, down_split: usize },
    Chain { first: Linear, second: Linear, middle_scale: f32 },
}

pub struct Probe {
    pub name: &'static str,
    pub foci: &'static str,
    pub record_on_silicon: bool,
    pub model: Dxnn,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub inputs: Vec<Vec<f32>>,
    pub reference: Reference,
}

fn noise(i: usize, seed: usize) -> u32 {
    let mut x = (i as u32).wrapping_add((seed as u32).wrapping_mul(0x9e37_79b9));
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

pub fn symmetric() -> Result<(f32, f32)> {
    let iq = InputQuant::from_range(-1.0, 1.0)?;
    Ok((iq.inv, iq.off))
}

fn asymmetric() -> Result<(f32, f32)> {
    let iq = InputQuant::from_range(-0.375, 1.125)?;
    Ok((iq.inv, iq.off))
}

pub fn zero_exact() -> (f32, f32) {
    (127.0, 0.0)
}

pub fn io_layout(c: usize, h: usize, w: usize, input: bool) -> TensorLayout {
    let align = if input || c > 64 { 64 } else { 16 };
    TensorLayout {
        shape_encoded: vec![1, h, w, c],
        size: h * w * c.next_multiple_of(align) * 4,
        align_unit: align,
        transpose: Some(if input { "CHANNEL_FIRST_TO_LAST" } else { "CHANNEL_LAST_TO_FIRST" }),
        name_encoded: if input { "%arg0" } else { "%out" },
        region: if input { "INPUT" } else { "OUTPUT" },
        formatted: None,
    }
}

pub fn row_graph(layer: &Linear, pixels: usize) -> Result<NpuGraph> {
    let (k, n) = (layer.k, layer.n);
    let kp = k.next_multiple_of(64);
    let input = io_layout(k, 1, pixels, true);
    let output = io_layout(n, 1, pixels, false);
    let input_at = (output.size / 64) as u32;
    let mut cmds: Vec<Command> = Vec::new();
    let mut first = 0;
    for count in m1a_rows::conversion_groups(kp, pixels)? {
        let (c, bank) = m1a_rows::convert(kp, count, ((first * kp / 16) as u32, false), layer.inv, layer.off);
        cmds.push(c);
        cmds.push(m1a_rows::store_blocks(kp, count, bank, (input_at, pixels, first)));
        first += count;
    }
    let mut rows = m1a_rows::plan_rows(kp, n, pixels)?;
    rows.place.input = (input_at, pixels, 0, false);
    cmds.extend(m1a_rows::commands(&rows, cmds.len()));
    for (index, c) in cmds.iter_mut().enumerate() {
        c.set_halves(2, c.high(2), index as u32);
    }
    let rmap = encode(&mut cmds, true);
    let weight = M1a.pack_linear(LinearSpec { k, n, flat_input: false }, &layer.linear_data())?;
    let memory = vec![
        MemRegion { name: "RMAP", size: rmap.len() },
        MemRegion { name: "WEIGHT", size: weight.len() },
        MemRegion { name: "INPUT", size: input.size },
        MemRegion { name: "OUTPUT", size: output.size + kp * pixels },
        MemRegion { name: "TEMP", size: 0 },
    ];
    Ok(NpuGraph { rmap, weight, memory, layers: 2, commands: cmds.len(), input, output, own_lowering: None })
}

pub fn container(graph: &NpuGraph, i: &[usize], o: &[usize], op: &str, profile: &Profile) -> Dxnn {
    let layer = LayerMeta {
        input_name: "x".into(),
        output_name: "y".into(),
        input_shape: i.to_vec(),
        output_shape: o.to_vec(),
        op_type: op.into(),
        node_name: String::new(),
        node_inputs: vec!["x".into()],
        attrs: Default::default(),
        calib_num: 0,
        calib_method: "minmax".into(),
    };
    assemble(&M1a, &layer, graph, profile)
}

impl Probe {
    fn new(name: &'static str, foci: &'static str, graph: NpuGraph, i: Vec<usize>, o: Vec<usize>, reference: Reference) -> Self {
        let seed: usize = name.bytes().map(usize::from).sum();
        let inputs = (0..FRAMES)
            .map(|frame| {
                let size = i.iter().product::<usize>();
                (0..size)
                    .map(|j| match (frame, j % 17) {
                        (0, _) => 0.0,
                        (1, 0) => -3.0,
                        (1, 1) => 3.0,
                        (1, 2) => -0.0,
                        (1, 3) => 0.5 / 127.0,
                        (1, 4) => 1.5 / 127.0,
                        (1, 5) => -2.5 / 127.0,
                        (_, _) => ((noise(j, seed + frame) % 16_385) as f32 - 8192.0) / 8192.0,
                    })
                    .collect()
            })
            .collect();
        let op = match &reference {
            Reference::Linear { .. } if i.len() == 2 => "MatMul",
            Reference::Linear { .. } | Reference::Conv { .. } => "Conv",
            _ => "Identity",
        };
        Self {
            name,
            foci,
            record_on_silicon: false,
            model: container(&graph, &i, &o, op, &Profile::own()),
            input_shape: i,
            output_shape: o,
            inputs,
            reference,
        }
    }
}

fn scalar(name: &'static str, foci: &'static str, layer: Linear, flat: bool) -> Result<Probe> {
    let (k, n) = (layer.k, layer.n);
    let graph = M1a.compile_linear(LinearSpec { k, n, flat_input: flat }, &layer.linear_data())?;
    let shape = |c| if flat { vec![1, c] } else { vec![1, c, 1, 1] };
    Ok(Probe::new(name, foci, graph, shape(k), shape(n), Reference::Linear { layer }))
}

fn rows(name: &'static str, foci: &'static str, layer: Linear, pixels: usize) -> Result<Probe> {
    let graph = row_graph(&layer, pixels)?;
    let shape = |c| vec![1, c, 1, pixels];
    let (i, o) = (shape(layer.k), shape(layer.n));
    Ok(Probe::new(name, foci, graph, i, o, Reference::Linear { layer }))
}

pub fn conv(name: &'static str, foci: &'static str, spec: ConvSpec, inv: f32, off: f32) -> Result<Probe> {
    let k = spec.k * spec.k * if spec.depthwise { 1 } else { spec.c };
    let layer = Linear::new(k, spec.n, 19, 8, (inv, off));
    let g = M1a.compile_conv(spec, &layer.conv_data())?;
    let output_axis = |axis| (axis + 2 * (spec.k / 2) - spec.k) / spec.s + 1;
    let i = vec![1, spec.c, spec.h, spec.w];
    let o = vec![1, spec.n, output_axis(spec.h), output_axis(spec.w)];
    Ok(Probe::new(name, foci, g, i, o, Reference::Conv { layer, kernel: spec.k, stride: spec.s, depthwise: spec.depthwise }))
}

fn silu() -> Pwl {
    let breaks = std::array::from_fn(|i| (i as f32 - 7.0) / 2.0);
    let mut table = Pwl { breaks, slope: [0.0; 16], icpt: [0.0; 16] };
    let f = |x: f64| x / (1.0 + (-x).exp());
    for i in 1..15 {
        let (a, b) = (f64::from(breaks[i - 1]), f64::from(breaks[i]));
        let slope = (f(b) - f(a)) / (b - a);
        table.slope[i] = t15(slope as f32);
        table.icpt[i] = t15((f(a) - slope * a) as f32);
    }
    table.slope[15] = 1.0;
    table
}

fn ffn() -> Result<Probe> {
    let (d, f, k) = (64, 128, 256.0);
    let mut up = Linear::new(d, 2 * f, 41, 6, zero_exact());
    let down = Linear::new(f, d, 43, 4, zero_exact());
    for s in &mut up.s {
        *s *= 8.0;
    }
    let table = silu();
    let plane_scale = 1.0 + 1.0 / k;
    let b13: Vec<f32> = up.b.iter().map(|&b| b * plane_scale).collect();
    let b2: Vec<f32> = down.b.iter().map(|&b| b * plane_scale).collect();
    let graph = two_plane_ffn(&TwoPlaneFfn {
        d,
        f,
        k,
        inv_x: up.inv,
        off_x: 0.0,
        q13: &up.q,
        s13: &up.s,
        b13: Some(&b13),
        q2: &down.q,
        s2: &down.s,
        b2: Some(&b2),
        silu: &table,
        device_split: true,
        one_plane_in: false,
        one_plane_down: false,
        down_k_split: 2,
        wbits: [6, 4],
    })?;
    let silu = table.breaks.into_iter().chain(table.slope).chain(table.icpt).collect();
    Ok(Probe::new(
        "ffn2-silu-w6-w4",
        "two INT8 planes, SiLU table, W6 gate/up, W4 split down projection",
        graph,
        vec![1, d],
        vec![1, d],
        Reference::Ffn { up, down, k, silu, down_split: 2 },
    ))
}

fn chain() -> Result<Probe> {
    let mut g = GraphBuilder::new(64);
    let first = Linear::new(64, 128, 23, 8, symmetric()?);
    let second = Linear::new(128, 64, 29, 8, asymmetric()?);
    let middle_scale = 0.625;
    let q = g.alloc_i8(first.k)?;
    g.input_flat(first.k, first.inv, first.off, q)?;
    let y = g.alloc_f32(first.n)?;
    g.linear(q, 1, &first.q, &first.s, &first.b, y)?;
    let m = g.alloc_f32(first.n)?;
    g.scale(y, middle_scale, m)?;
    let v = g.alloc_i8(first.n)?;
    g.convert_rows(m, 1, (second.inv, second.off), dxcc_target::m1a_graph::Blocks { at: v.at, k: first.n, pixels: 1, input: false }, 0)?;
    g.linear(v, 1, &second.q, &second.s, &second.b, g.output())?;
    Ok(Probe::new(
        "linear-chain",
        "two linears with an FP32 scale and OUTPUT-region requantization",
        g.finish()?,
        vec![1, 64],
        vec![1, 64],
        Reference::Chain { first, second, middle_scale },
    ))
}

pub fn probes() -> Result<Vec<Probe>> {
    // The recording lane has already run these exact graphs on silicon.
    let mut cases = vec![
        scalar("linear-k32-n64-s1", "symmetric range, unpadded stored K, NCHW", Linear::new(32, 64, 2, 8, symmetric()?), false)?,
        scalar(
            "linear-k96-n97-s1",
            "asymmetric range, padded input and partial output group, rank 2",
            Linear::new(96, 97, 3, 8, asymmetric()?),
            true,
        )?,
        scalar("linear-k64-n19-s1", "zero-exact range, output compaction, FP24 ties", Linear::new(64, 19, 5, 8, zero_exact()), false)?,
        rows(
            "linear-k720-n128-s16",
            "K=720 stored as 768, segmented input and output DMA",
            Linear::new(720, 128, 7, 8, asymmetric()?),
            16,
        )?,
        rows(
            "linear-k1440-n128-s128",
            "K=1440 stored as 1472, weight reuse across pixel groups",
            Linear::new(1440, 128, 11, 8, symmetric()?),
            128,
        )?,
    ];
    let (inv, off) = symmetric()?;
    cases.extend([
        ffn()?,
        conv(
            "conv3x3-s2",
            "strided 3x3 convolution with two PEs and the signed zero pad code",
            ConvSpec { c: 32, n: 64, h: 8, w: 5, k: 3, s: 2, depthwise: false },
            inv,
            off,
        )?,
        chain()?,
    ]);
    for case in &mut cases {
        case.record_on_silicon = true;
    }
    Ok(cases)
}
