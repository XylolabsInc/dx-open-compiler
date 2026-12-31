// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Simulator-only two-layer Qwen3-0.6B with full vocabulary and tied embedding.

mod checkpoint;
mod math;
mod usb;

use checkpoint::{Checkpoint, bf16};
use math::{Error as NumericError, Math};
use n40c_container::BlobKind;
use n40c_sim::validate_container;
use n40c_target::npu40u_kernel::{Geometry, Npu40uKernel};
use rayon::prelude::*;
use serde_json::json;
use std::{
    error::Error,
    fs,
    ops::Range,
    path::{Path, PathBuf},
};
use usb::{Counts, Device};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const DEFAULT_LAYERS: usize = 2;
const HIDDEN: usize = 1024;
const HEAD_WIDTH: usize = 128;
const QUERY_HEADS: usize = 16;
const KV_HEADS: usize = 8;
const QUERY: usize = QUERY_HEADS * HEAD_WIDTH;
const KV: usize = KV_HEADS * HEAD_WIDTH;
const FFN: usize = 3072;
const VOCAB: usize = 151_936;
const HEAD_SHARD: usize = 32_768;
const EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 1_000_000.0;
const PROMPT: [usize; 4] = [785, 6722, 314, 476];
const TOKENS: usize = 32;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Schedule {
    Separate,
    Qkv,
    Compact,
    Hybrid,
    Resident,
}

impl Schedule {
    fn fuse_qkv(self) -> bool {
        self != Self::Separate
    }

    fn head_shard(self) -> usize {
        if matches!(self, Self::Compact | Self::Hybrid | Self::Resident) {
            VOCAB
        } else {
            HEAD_SHARD
        }
    }

    fn layer_starts(self) -> usize {
        match self {
            Self::Separate => 5,
            Self::Qkv | Self::Compact | Self::Resident => 4,
            Self::Hybrid => 4 + 3 * 3 + 3 + 2 + 3,
        }
    }

    fn head_starts(self) -> usize {
        VOCAB.div_ceil(self.head_shard()) + if self == Self::Hybrid { 3 } else { 0 }
    }
}

struct Projection {
    kernel: Npu40uKernel,
    file: PathBuf,
    k: usize,
    weights: Vec<i8>,
    scales: Vec<f32>,
    is_head: bool,
    w8_tail: usize,
}

impl Projection {
    fn compile(
        checkpoint: &mut Checkpoint,
        output: &Path,
        label: &str,
        k: usize,
        tensors: &[(&str, usize, Range<usize>)],
        bits: u8,
        is_head: bool,
        decode: Option<usize>,
    ) -> Result<Self> {
        let w8_tail = decode.unwrap_or(0);
        let n = tensors
            .iter()
            .map(|(_, _, range)| range.len())
            .sum::<usize>();
        let mut weights = Vec::with_capacity(k * n);
        let mut scales = Vec::with_capacity(n);
        for (key, rows, range) in tensors {
            let tensor = checkpoint.rows(key, &[*rows, k], range.start, range.len())?;
            let weights_start = weights.len();
            let scales_start = scales.len();
            let limit = if bits == 8 || scales_start >= n - w8_tail {
                127.0
            } else {
                7.0
            };
            weights.resize(weights_start + tensor.len(), 0);
            scales.resize(scales_start + range.len(), 1.0);
            weights[weights_start..]
                .par_chunks_exact_mut(k)
                .zip(scales[scales_start..].par_iter_mut())
                .zip(tensor.par_chunks_exact(k))
                .for_each(|((quantized, scale), source)| {
                    let max = source.iter().map(|&x| bf16(x).abs()).fold(0.0, f32::max);
                    if max != 0.0 {
                        *scale = max / limit;
                    }
                    for (value, &src) in quantized.iter_mut().zip(source) {
                        *value = (bf16(src) / *scale).round().clamp(-limit, limit) as i8;
                    }
                });
        }
        let kernel = Npu40uKernel {
            geometry: Geometry::Linear {
                rows: 1,
                k: k as u32,
                n: n as u32,
            },
            weight_bits: bits,
            input_bits: 8,
            output_bits: 16,
            right_shift: if bits == 8 { 8 } else { 4 },
            bias: Vec::new(),
        };
        let artifact = match decode {
            Some(tail) => kernel.compile_decode(&weights, tail)?,
            None => kernel.compile(&weights)?,
        };
        let report = validate_container(&artifact);
        let errors: Vec<_> = report.errors().collect();
        if !errors.is_empty() {
            return Err(format!("{label} failed N40 validation: {errors:?}").into());
        }
        let file = output.join(format!("{label}.n40"));
        fs::write(&file, artifact.to_bytes())?;
        let body = artifact.bundles[0]
            .blobs
            .iter()
            .find(|blob| blob.kind == BlobKind::Instructions)
            .ok_or("missing body")?;
        println!(
            "compiled {label} W{bits} {n}x{k}, {w8_tail} W8 tail rows, {} body B / {} loader B, {} validation warnings, simulator only",
            body.data.len(),
            body.data.len().div_ceil(4096) * 4096,
            report.warnings().count(),
        );
        Ok(Self {
            kernel,
            file,
            k,
            weights,
            scales,
            is_head,
            w8_tail,
        })
    }

    fn run(&self, input: &[f32], device: &mut Option<&mut Device>) -> Result<Vec<f32>> {
        assert_eq!(input.len(), self.k);
        if !input.iter().all(|x| x.is_finite()) {
            return Err("non-finite projection input".into());
        }
        let peak = input.iter().map(|&x| x.abs()).fold(0.0, f32::max);
        let act_scale = if peak == 0.0 { 1.0 } else { peak / 127.0 };
        let quant: Vec<i8> = input
            .iter()
            .map(|x| (x / act_scale).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let normal_shift = self.kernel.right_shift;
        let narrow_rows = self.scales.len() - self.w8_tail;
        let row_shift = |row| if row < narrow_rows { normal_shift } else { 8 };
        let output = if let Some(usb) = device.as_deref_mut() {
            let logical: Vec<u8> = quant.iter().map(|&value| value as u8).collect();
            let packed = self.kernel.pack_input(&logical)?;
            let raw = usb.run(&self.file, &packed, self.is_head)?;
            self.kernel.output_values(&raw)?.1
        } else {
            // Unpacked mathematical dot product. A8 × W8 at K <= 3072 cannot reach
            // 30-bit saturation, so a full signed sum is equivalent to tile saturation.
            self.weights
                .par_chunks_exact(self.k)
                .enumerate()
                .map(|(index, row)| {
                    let shift = row_shift(index);
                    let sum: i32 = row
                        .iter()
                        .zip(&quant)
                        .map(|(&w, &a)| i32::from(w) * i32::from(a))
                        .sum();
                    ((sum + (1 << (shift - 1))) >> shift).clamp(-32768, 32639) as i16
                })
                .collect()
        };
        Ok(output
            .into_iter()
            .zip(&self.scales)
            .enumerate()
            .map(|(index, (value, &scale))| {
                let factor = act_scale * (1u32 << row_shift(index)) as f32;
                f32::from(value) * (factor * scale)
            })
            .collect())
    }
}

struct Layer {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    qk: Projection,
    v: Option<Projection>,
    o: Projection,
    gate_up: Projection,
    down: Projection,
}

impl Layer {
    fn compile(
        checkpoint: &mut Checkpoint,
        out: &Path,
        index: usize,
        bits: u8,
        schedule: Schedule,
    ) -> Result<Self> {
        let name = |suffix: &str| format!("model.layers.{index}.{suffix}");
        let label = |suffix: &str| format!("layer-{index}-{suffix}");
        let q_name = name("self_attn.q_proj.weight");
        let k_name = name("self_attn.k_proj.weight");
        let v_name = name("self_attn.v_proj.weight");
        let qkv = [
            (q_name.as_str(), QUERY, 0..QUERY),
            (k_name.as_str(), KV, 0..KV),
            (v_name.as_str(), KV, 0..KV),
        ];
        let (qk, v) = if schedule.fuse_qkv() {
            (
                Projection::compile(
                    checkpoint,
                    out,
                    &label("qkv"),
                    HIDDEN,
                    &qkv,
                    bits,
                    false,
                    Some(if bits == 4 { KV } else { 0 }),
                )?,
                None,
            )
        } else {
            (
                Projection::compile(
                    checkpoint,
                    out,
                    &label("qk"),
                    HIDDEN,
                    &qkv[..2],
                    bits,
                    false,
                    None,
                )?,
                Some(Projection::compile(
                    checkpoint,
                    out,
                    &label("value"),
                    HIDDEN,
                    &qkv[2..],
                    8,
                    false,
                    None,
                )?),
            )
        };
        let o = Projection::compile(
            checkpoint,
            out,
            &label("attention-out"),
            QUERY,
            &[(&name("self_attn.o_proj.weight"), HIDDEN, 0..HIDDEN)],
            bits,
            false,
            None,
        )?;
        let gate_up = Projection::compile(
            checkpoint,
            out,
            &label("gate-up"),
            HIDDEN,
            &[
                (&name("mlp.gate_proj.weight"), FFN, 0..FFN),
                (&name("mlp.up_proj.weight"), FFN, 0..FFN),
            ],
            bits,
            false,
            None,
        )?;
        let down = Projection::compile(
            checkpoint,
            out,
            &label("down"),
            FFN,
            &[(&name("mlp.down_proj.weight"), HIDDEN, 0..HIDDEN)],
            bits,
            false,
            None,
        )?;
        Ok(Self {
            input_norm: checkpoint.norm(&name("input_layernorm.weight"), HIDDEN)?,
            post_norm: checkpoint.norm(&name("post_attention_layernorm.weight"), HIDDEN)?,
            q_norm: checkpoint.norm(&name("self_attn.q_norm.weight"), HEAD_WIDTH)?,
            k_norm: checkpoint.norm(&name("self_attn.k_norm.weight"), HEAD_WIDTH)?,
            qk,
            v,
            o,
            gate_up,
            down,
        })
    }

    fn step(
        &self,
        state: &mut KvCache,
        hidden: &mut [f32],
        device: &mut Option<&mut Device>,
        math: &mut Option<&mut Math>,
    ) -> Result<()> {
        let mut input = hidden.to_vec();
        norm_on(&mut input, &self.input_norm, device, math)?;
        let mut qk = self.qk.run(&input, device)?;
        let v = match &self.v {
            Some(value) => value.run(&input, device)?,
            None => qk.split_off(QUERY + KV),
        };
        let position = state.keys.len();
        let gamma = |head| {
            if head < QUERY_HEADS {
                self.q_norm.as_slice()
            } else {
                self.k_norm.as_slice()
            }
        };
        if let (Some(m), Some(usb)) = (math.as_deref_mut(), device.as_deref_mut()) {
            m.norm_rope(usb, &mut qk, position, gamma)?;
        } else {
            for (i, head) in qk.chunks_exact_mut(HEAD_WIDTH).enumerate() {
                norm(head, gamma(i));
                rope(head, position);
            }
        }
        let (q, k) = qk.split_at(QUERY);
        state.keys.push(k.to_vec());
        state.values.push(v);
        let attn = state.attention(q, device, math)?;
        let out = self.o.run(&attn, device)?;
        add_on(hidden, &out, device, math)?;
        input.copy_from_slice(hidden);
        norm_on(&mut input, &self.post_norm, device, math)?;
        let gate_up = self.gate_up.run(&input, device)?;
        let (gate, up) = gate_up.split_at(FFN);
        let ffn = if let (Some(m), Some(usb)) = (math.as_deref_mut(), device.as_deref_mut()) {
            m.silu_mul(usb, gate, up)?
        } else {
            gate.iter()
                .zip(up)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect()
        };
        let down = self.down.run(&ffn, device)?;
        add_on(hidden, &down, device, math)
    }
}

fn norm_on(
    row: &mut [f32],
    weights: &[f32],
    device: &mut Option<&mut Device>,
    math: &mut Option<&mut Math>,
) -> Result<()> {
    if let (Some(m), Some(usb)) = (math.as_deref_mut(), device.as_deref_mut()) {
        m.norm(usb, row, weights.len(), |_| weights)
    } else {
        norm(row, weights);
        Ok(())
    }
}

fn add_on(
    hidden: &mut [f32],
    other: &[f32],
    device: &mut Option<&mut Device>,
    math: &mut Option<&mut Math>,
) -> Result<()> {
    if let (Some(m), Some(usb)) = (math.as_deref_mut(), device.as_deref_mut()) {
        m.add(usb, hidden, other)
    } else {
        for (value, &addend) in hidden.iter_mut().zip(other) {
            *value += addend;
        }
        Ok(())
    }
}

fn norm(row: &mut [f32], weights: &[f32]) {
    let rms = (row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32 + EPS).sqrt();
    for (value, &weight) in row.iter_mut().zip(weights) {
        *value = (*value / rms) * weight;
    }
}

fn rope(head: &mut [f32], pos: usize) {
    let half = HEAD_WIDTH / 2;
    for i in 0..half {
        let angle = pos as f32 * ROPE_THETA.powf(-(2.0 * i as f32) / HEAD_WIDTH as f32);
        let (sin, cos) = angle.sin_cos();
        let (first, second) = (head[i], head[half + i]);
        head[i] = first * cos - second * sin;
        head[half + i] = first * sin + second * cos;
    }
}

#[derive(Default)]
struct KvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl KvCache {
    fn attention(
        &self,
        q: &[f32],
        device: &mut Option<&mut Device>,
        math: &mut Option<&mut Math>,
    ) -> Result<Vec<f32>> {
        let head_range = |i| {
            let first = (i / (QUERY_HEADS / KV_HEADS)) * HEAD_WIDTH;
            first..first + HEAD_WIDTH
        };
        let logits: Vec<Vec<f32>> = q
            .chunks_exact(HEAD_WIDTH)
            .enumerate()
            .map(|(i, query)| {
                let head = head_range(i);
                self.keys
                    .iter()
                    .map(|k| {
                        query
                            .iter()
                            .zip(&k[head.clone()])
                            .map(|(q, k)| q * k)
                            .sum::<f32>()
                            / (HEAD_WIDTH as f32).sqrt()
                    })
                    .collect()
            })
            .collect();
        let probabilities =
            if let (Some(m), Some(usb)) = (math.as_deref_mut(), device.as_deref_mut()) {
                let before = usb.layers;
                let probabilities = m.probabilities(usb, &logits)?;
                usb.attention_math += usb.layers.since(before);
                probabilities
            } else {
                logits
                    .into_iter()
                    .map(|mut scores| {
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for score in &mut scores {
                            *score = (*score - max).exp();
                        }
                        let sum = scores.iter().sum::<f32>();
                        scores.iter_mut().for_each(|score| *score /= sum);
                        scores
                    })
                    .collect()
            };
        let mut output = vec![0.0; QUERY];
        for (i, (scores, out)) in probabilities
            .into_iter()
            .zip(output.chunks_exact_mut(HEAD_WIDTH))
            .enumerate()
        {
            let head = head_range(i);
            for (score, value) in scores.into_iter().zip(&self.values) {
                for (out, v) in out.iter_mut().zip(&value[head.clone()]) {
                    *out += score * v;
                }
            }
        }
        Ok(output)
    }
}

struct Model {
    embedding: Vec<u16>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    head: Vec<Projection>,
}

impl Model {
    fn compile(
        checkpoint: &mut Checkpoint,
        out: &Path,
        bits: u8,
        schedule: Schedule,
        depth: usize,
    ) -> Result<Self> {
        let layers = (0..depth)
            .map(|index| Layer::compile(checkpoint, out, index, bits, schedule))
            .collect::<Result<_>>()?;
        let final_norm = checkpoint.norm("model.norm.weight", HIDDEN)?;
        let tied = "model.embed_tokens.weight";
        let shard = schedule.head_shard();
        let head = (0..VOCAB)
            .step_by(shard)
            .map(|first| {
                Projection::compile(
                    checkpoint,
                    out,
                    &format!("head-{first}"),
                    HIDDEN,
                    &[(tied, VOCAB, first..(first + shard).min(VOCAB))],
                    bits,
                    true,
                    matches!(
                        schedule,
                        Schedule::Compact | Schedule::Hybrid | Schedule::Resident
                    )
                    .then_some(0),
                )
            })
            .collect::<Result<_>>()?;
        let embedding = checkpoint.rows(tied, &[VOCAB, HIDDEN], 0, VOCAB)?;
        Ok(Self {
            embedding,
            layers,
            final_norm,
            head,
        })
    }

    fn resident(&self) -> Result<Device> {
        let mut files = Vec::new();
        for layer in &self.layers {
            files.extend(
                [&layer.qk, &layer.o, &layer.gate_up, &layer.down].map(|p| p.file.as_path()),
            );
        }
        files.extend(self.head.iter().map(|p| p.file.as_path()));
        Device::resident(&files)
    }

    fn step(
        &self,
        state: &mut [KvCache],
        token: usize,
        head: bool,
        mut device: Option<&mut Device>,
        mut math: Option<&mut Math>,
    ) -> Result<Vec<f32>> {
        let mut hidden: Vec<f32> = self.embedding[token * HIDDEN..(token + 1) * HIDDEN]
            .iter()
            .map(|&x| bf16(x))
            .collect();
        for (layer, cache) in self.layers.iter().zip(state) {
            layer.step(cache, &mut hidden, &mut device, &mut math)?;
        }
        if !head {
            return Ok(Vec::new());
        }
        let before = device.as_ref().map(|usb| usb.layers);
        norm_on(&mut hidden, &self.final_norm, &mut device, &mut math)?;
        if let (Some(before), Some(usb)) = (before, device.as_deref_mut()) {
            usb.final_math += usb.layers.since(before);
        }
        let mut logits = Vec::with_capacity(VOCAB);
        for part in &self.head {
            logits.extend(part.run(&hidden, &mut device)?);
        }
        Ok(logits)
    }
}

fn kv_bits_equal(reference: &[KvCache], actual: &[KvCache]) -> bool {
    reference.len() == actual.len()
        && reference.iter().zip(actual).all(|(a, b)| {
            [(&a.keys, &b.keys), (&a.values, &b.values)]
                .into_iter()
                .all(|(a, b)| {
                    a.len() == b.len()
                        && a.iter().zip(b).all(|(a, b)| {
                            a.len() == b.len()
                                && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
                        })
                })
        })
}

fn argmax(logits: &[f32]) -> Result<usize> {
    let mut best = 0;
    for (i, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(format!("logit {i} is non-finite").into());
        }
        if value > logits[best] {
            best = i;
        }
    }
    Ok(best)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let weights = args.next();
    if weights.as_deref() == Some("math-witness") {
        let output = PathBuf::from(args.next().ok_or("math-witness expects an output folder")?);
        fs::create_dir_all(&output)?;
        fs::write(output.join("STATUS.txt"), "simulator only\n")?;
        let counts = Math::attention_witness(&output)?;
        fs::write(
            output.join("counts.json"),
            serde_json::to_vec_pretty(&counts)?,
        )?;
        println!("1,025-position attention math witness {counts:?}");
        return Ok(());
    }
    let (Some(weights), Some(out), Some(bits)) = (weights, args.next(), args.next()) else {
        return Err("usage: npu40u-qwen3 model.safetensors OUTPUT_DIR 8|4 [separate|qkv|compact|hybrid|resident] [2|28]".into());
    };
    let schedule_name = args.next().unwrap_or_else(|| "separate".into());
    let schedule = match schedule_name.as_str() {
        "separate" => Schedule::Separate,
        "qkv" => Schedule::Qkv,
        "compact" => Schedule::Compact,
        "hybrid" => Schedule::Hybrid,
        "resident" => Schedule::Resident,
        _ => return Err("expected schedule separate, qkv, compact, hybrid or resident".into()),
    };
    let depth = args
        .next()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(DEFAULT_LAYERS);
    if !matches!(depth, 2 | 28)
        || args.next().is_some()
        || (depth != 2 && schedule == Schedule::Hybrid)
    {
        return Err("expected 2 or 28 layers; hybrid covers two layers".into());
    }
    let starts_per_token = (schedule.layer_starts() * depth + schedule.head_starts()) as u64;
    let approximate = schedule == Schedule::Hybrid;
    let bits: u8 = bits.parse()?;
    if !matches!(bits, 8 | 4) {
        return Err("weight bits must be 8 or 4".into());
    }
    let out = Path::new(&out);
    fs::create_dir_all(out)?;
    fs::write(out.join("STATUS.txt"), "simulator only\n")?;
    println!("simulator only, npu40u-rb-usb, W{bits} (V at W8), {depth} layers, {VOCAB} logits");
    if approximate {
        println!(
            "go/stop: {TOKENS}/{TOKENS} equal greedy IDs, logit RMS <= 0.25 and max <= 2.0, {starts_per_token} STARTs/token"
        );
    } else {
        println!(
            "go/stop: {TOKENS}/{TOKENS} equal greedy IDs, zero logit or KV differences, {starts_per_token} STARTs/decode token"
        );
    }
    let model = Model::compile(
        &mut Checkpoint::open(Path::new(&weights))?,
        out,
        bits,
        schedule,
        depth,
    )?;
    let mut usb = if schedule == Schedule::Resident {
        model.resident()?
    } else {
        Device::new()?
    };
    let mut math = approximate.then(|| Math::new(out));
    let mut logit_error = NumericError::default();
    let mut key_error = NumericError::default();
    let mut value_error = NumericError::default();
    let mut matched = 0;
    let mut reference_state: Vec<_> = (0..depth).map(|_| KvCache::default()).collect();
    let mut simulated_state: Vec<_> = (0..depth).map(|_| KvCache::default()).collect();
    for &token in &PROMPT[..PROMPT.len() - 1] {
        model.step(&mut reference_state, token, false, None, None)?;
        model.step(
            &mut simulated_state,
            token,
            false,
            Some(&mut usb),
            math.as_mut(),
        )?;
        if !approximate && !kv_bits_equal(&reference_state, &simulated_state) {
            return Err("prefill KV mismatch".into());
        }
    }
    let prefill = usb.layers;
    usb.layers = Counts::default();
    usb.attention_math = Counts::default();
    let mut token = PROMPT[PROMPT.len() - 1];
    let mut ids = Vec::with_capacity(TOKENS);
    let mut per_token = Vec::with_capacity(TOKENS);
    let mut previous = Counts::default();
    let mut reference_ids = Vec::with_capacity(TOKENS);
    let mut attention_per_token = Vec::with_capacity(TOKENS);
    let mut last_attention = Counts::default();
    for step in 0..TOKENS {
        let expected = model.step(&mut reference_state, token, true, None, None)?;
        let actual = model.step(
            &mut simulated_state,
            token,
            true,
            Some(&mut usb),
            math.as_mut(),
        )?;
        let expected_id = argmax(&expected)?;
        let actual_id = argmax(&actual)?;
        if approximate {
            logit_error.compare(&expected, &actual)?;
            for (expected, actual) in reference_state.iter().zip(&simulated_state) {
                for (a, b) in expected.keys.iter().zip(&actual.keys) {
                    key_error.compare(a, b)?;
                }
                for (a, b) in expected.values.iter().zip(&actual.values) {
                    value_error.compare(a, b)?;
                }
            }
        } else if actual_id != expected_id
            || actual.len() != VOCAB
            || actual
                .iter()
                .zip(&expected)
                .any(|(&l, r)| l.to_bits() != r.to_bits())
            || !kv_bits_equal(&reference_state, &simulated_state)
        {
            return Err(format!("decode {step}: reference ID {expected_id}, USB VM ID {actual_id}, logit or KV check failed").into());
        }
        if approximate && actual_id != expected_id {
            println!(
                "decode {} top-1 changed, reference margin {:.8}, actual margin {:.8}",
                step + 1,
                expected[expected_id] - expected[actual_id],
                actual[actual_id] - actual[expected_id]
            );
        }
        matched += usize::from(actual_id == expected_id);
        let mut totals = usb.layers;
        totals += usb.head;
        let token_counts = totals.since(previous);
        if token_counts.starts != starts_per_token {
            return Err(format!("decode {step}: unexpected START count").into());
        }
        per_token.push(token_counts);
        previous = totals;
        ids.push(actual_id);
        reference_ids.push(expected_id);
        attention_per_token.push(usb.attention_math.since(last_attention));
        last_attention = usb.attention_math;
        // Float parity after a mismatch uses the same reference tokens on both paths.
        token = expected_id;
        println!(
            "decode {:02}: reference {expected_id}, USB VM {actual_id}, {}",
            step + 1,
            if approximate {
                "recorded float errors"
            } else {
                "all logits and KV equal"
            }
        );
    }
    let mut total = usb.layers;
    total += usb.head;
    if total.starts != starts_per_token * TOKENS as u64 {
        return Err("unexpected decode dispatch count".into());
    }
    usb.lifecycle(total.starts + prefill.starts)?;
    let report = serde_json::json!({
        "status": "simulator only",
        "target": "npu40u-rb-usb",
        "weight_bits": bits,
        "schedule": schedule_name,
        "layers": depth,
        "resident_setup": usb.resident_setup,
        "prompt": PROMPT,
        "ids": ids,
        "matched": matched,
        "reference_ids": reference_ids,
        "approximate": approximate,
        "numeric": math.as_ref().map(|m| json!({
            "logits": logit_error.report(), "keys": key_error.report(), "values": value_error.report(),
            "math": m.report(),
        })),
        "attention_math_per_token": attention_per_token,
        "decode_final_math": usb.final_math,
        "decode_steps": TOKENS,
        "prefill": prefill,
        "decode_layers": usb.layers,
        "decode_head": usb.head,
        "decode_total": total,
        "per_token": per_token,
        "assumed_clock_mhz": usb::SCENARIO_MHZ,
        "effective_ddr_bytes_per_us": usb::DDR_BYTES_PER_US,
    });
    let report = serde_json::to_string_pretty(&report)?;
    fs::write(out.join("counts.json"), &report)?;
    println!("{report}");
    if approximate && (matched != TOKENS || logit_error.rms() > 0.25 || logit_error.max() > 2.0) {
        return Err(format!(
            "hybrid float gate missed: {matched}/{TOKENS} IDs, logit max {}, RMS {}",
            logit_error.max(),
            logit_error.rms()
        )
        .into());
    }
    println!("QWEN3_REPLAY_COMPLETE");
    Ok(())
}
