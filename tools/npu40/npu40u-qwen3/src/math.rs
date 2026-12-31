// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Verified-form offload experiments. Host reductions remain explicit.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use n40c_sim::validate_container;
use n40c_target::{
    offload::{
        BinaryLane, F3Function, F3Table, SFU_E0, a16_codes, a16_planes, binary_lane_ref, f3_output,
    },
    npu40u_math::{Window, compile},
};
use serde_json::{Value, json};

use crate::{
    EPS, HEAD_WIDTH, ROPE_THETA, Result, norm, rope,
    usb::{Counts, Device},
};

#[derive(Default)]
pub struct Error {
    n: u64,
    different: u64,
    max: f64,
    squared: f64,
}

impl Error {
    pub fn compare(&mut self, expected: &[f32], actual: &[f32]) -> Result<()> {
        if expected.len() != actual.len() {
            return Err("different float lengths".into());
        }
        for (&expected, &actual) in expected.iter().zip(actual) {
            if !expected.is_finite() || !actual.is_finite() {
                return Err("non-finite offload value".into());
            }
            let diff = (f64::from(expected) - f64::from(actual)).abs();
            self.max = self.max.max(diff);
            self.squared += diff * diff;
            self.different += u64::from(expected.to_bits() != actual.to_bits());
            self.n += 1;
        }
        Ok(())
    }

    pub fn rms(&self) -> f64 {
        (self.squared / self.n.max(1) as f64).sqrt()
    }

    pub fn max(&self) -> f64 {
        self.max
    }

    pub fn report(&self) -> Value {
        json!({"values": self.n, "different_bits": self.different, "max": self.max, "rms": self.rms()})
    }
}

pub struct Math {
    output: PathBuf,
    exp: F3Table,
    reciprocal: F3Table,
    rsqrt: F3Table,
    errors: BTreeMap<&'static str, Error>,
    integer_values: u64,
    warnings: usize,
}

impl Math {
    pub fn new(out: &Path) -> Self {
        Self {
            output: out.into(),
            exp: F3Table::reduced_exp(),
            reciprocal: F3Table::fit(F3Function::Reciprocal),
            rsqrt: F3Table::fit(F3Function::Rsqrt),
            errors: BTreeMap::new(),
            integer_values: 0,
            warnings: 0,
        }
    }

    pub fn report(&self) -> Value {
        json!({
            "integer_values_with_zero_mismatches": self.integer_values,
            "max_warnings_per_container": self.warnings,
            "local_errors": self.errors.iter().map(|(&name, err)| (name, err.report())).collect::<BTreeMap<_, _>>(),
        })
    }

    fn record(&mut self, name: &'static str, expected: &[f32], actual: &[f32]) -> Result<()> {
        self.errors
            .entry(name)
            .or_default()
            .compare(expected, actual)
    }

    fn run(
        &mut self,
        usb: &mut Device,
        window: Window<'_>,
        blocks: usize,
        raw: &[u8],
    ) -> Result<Vec<u8>> {
        let name = match window {
            Window::Unary(table) => table.function.name(),
            Window::WeightedSum(_) => "weighted-sum",
            Window::MaxPool => "max-pool",
        };
        let output = self.output.join(format!("math-{name}-simulator-only.n40"));
        let file = compile(window, blocks)?;
        let report = validate_container(&file);
        let errors: Vec<_> = report.errors().collect();
        if !errors.is_empty() {
            return Err(format!("USB NPU stick math validation failed: {errors:?}").into());
        }
        self.warnings = self.warnings.max(report.warnings().count());
        fs::write(&output, file.to_bytes())?;
        let packed: Vec<i8> = raw.iter().map(|&v| v as i8).collect();
        let output = usb.run(&output, &packed, false)?;
        Ok(output.into_iter().map(|v| v as u8).collect())
    }

    fn unary(&mut self, usb: &mut Device, function: F3Function, input: &[f32]) -> Result<Vec<f32>> {
        let table = match function {
            F3Function::Exp => &self.exp,
            F3Function::Reciprocal => &self.reciprocal,
            F3Function::Rsqrt => &self.rsqrt,
            F3Function::Silu | F3Function::Square | F3Function::GeluTanh => {
                return Err("unused Qwen3 table".into());
            }
        }
        .clone();
        let mut raw = Vec::with_capacity(input.len().div_ceil(64) * 128);
        let mut expected_codes = Vec::with_capacity(raw.capacity() / 2);
        for tile in input.chunks(64) {
            let codes = std::array::from_fn(|lane| {
                code(f64::from(*tile.get(lane).unwrap_or(&0.0)), table.in_scale)
            });
            raw.extend(a16_planes(&codes));
            expected_codes.extend(codes.map(|c| f3_output(&table.table, c)));
        }
        let actual = self.run(usb, Window::Unary(&table), input.len().div_ceil(64), &raw)?;
        let actual = self.check_codes(&actual, &expected_codes)?;
        Ok(actual
            .into_iter()
            .take(input.len())
            .map(|q| (f64::from(q) * table.out_scale) as f32)
            .collect())
    }

    fn check_codes(&mut self, raw: &[u8], expected: &[i32]) -> Result<Vec<i32>> {
        if raw.len() != expected.len() * 2 {
            return Err("SFU output extent differs from the integer oracle".into());
        }
        let actual: Vec<_> = raw.chunks_exact(128).flat_map(a16_codes).collect();
        if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
            return Err(format!(
                "SFU lane {i} differs from the integer oracle: {} != {}",
                actual[i], expected[i]
            )
            .into());
        }
        self.integer_values += expected.len() as u64;
        Ok(actual)
    }

    fn weighted(
        &mut self,
        usb: &mut Device,
        x: &[f32],
        y: &[f32],
        coefficients: impl Fn(usize) -> (f32, f32),
    ) -> Result<Vec<f32>> {
        let blocks = x.len().div_ceil(64);
        let mut raw = Vec::with_capacity(blocks * 256);
        let mut records = Vec::with_capacity(blocks);
        let mut out_scales = Vec::with_capacity(blocks);
        let mut expected = Vec::with_capacity(blocks * 64);
        for (block, (x, y)) in x.chunks(64).zip(y.chunks(64)).enumerate() {
            let weights: [(f64, f64); 64] = std::array::from_fn(|j| {
                let (a, b) = if j < x.len() {
                    coefficients(block * 64 + j)
                } else {
                    (0.0, 0.0)
                };
                (f64::from(a), f64::from(b))
            });
            let x_max = peak(x);
            let y_max = peak(y);
            let sx = scale(x_max);
            let sy = scale(y_max);
            let out_scale = scale(
                weights
                    .iter()
                    .map(|&(a, b)| (a * x_max).abs() + (b * y_max).abs())
                    .fold(0.0, f64::max),
            );
            let lanes = weights.map(|(a, b)| BinaryLane {
                shift: 15,
                mx: (a * sx / out_scale * 32768.0).round() as i16,
                my: (b * sy / out_scale * 32768.0).round() as i16,
                bias: 0,
            });
            let x = std::array::from_fn(|j| code(f64::from(*x.get(j).unwrap_or(&0.0)), sx));
            let y = std::array::from_fn(|j| code(f64::from(*y.get(j).unwrap_or(&0.0)), sy));
            raw.extend(a16_planes(&x));
            raw.extend(a16_planes(&y));
            expected.extend((0..64).map(|j| binary_lane_ref(SFU_E0, x[j], y[j], lanes[j])));
            records.push(lanes);
            out_scales.push(out_scale);
        }
        let actual = self.run(usb, Window::WeightedSum(&records), blocks, &raw)?;
        let actual = self.check_codes(&actual, &expected)?;
        Ok(actual
            .into_iter()
            .take(x.len())
            .enumerate()
            .map(|(j, c)| (f64::from(c) * out_scales[j / 64]) as f32)
            .collect())
    }

    fn norm_gains<'a>(
        &mut self,
        usb: &mut Device,
        values: &[f32],
        width: usize,
        gamma: &impl Fn(usize) -> &'a [f32],
    ) -> Result<Vec<f32>> {
        let factors: Vec<_> = values
            .chunks_exact(width)
            .map(|row| {
                let factor = (peak(row) / 3.875) as f32;
                if factor == 0.0 { 1.0 } else { factor }
            })
            .collect();
        let scaled: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(i, &x)| x / factors[i / width])
            .collect();
        // E0 multiplies each activation by a matching per-lane coefficient. A16 avoids
        // the square-table offset near zero when a norm row contains a large outlier.
        let zero = vec![0.0; scaled.len()];
        let square = self.weighted(usb, &scaled, &zero, |i| (scaled[i], 0.0))?;
        let ideal: Vec<_> = scaled.iter().map(|&x| x * x).collect();
        self.record("rmsnorm-square-scaled", &ideal, &square)?;
        let means: Vec<_> = square
            .chunks_exact(width)
            .zip(factors)
            .map(|(row, s)| {
                row.iter().map(|x| x.max(0.0)).sum::<f32>() / width as f32 * s * s + EPS
            })
            .collect();
        let powers: Vec<_> = means
            .iter()
            .map(|x| 2.0_f32.powi((x.log2().floor() as i32).div_euclid(2)))
            .collect();
        let inverse_input: Vec<_> = means
            .iter()
            .zip(&powers)
            .map(|(x, s)| x / (s * s))
            .collect();
        let inverse = self.unary(usb, F3Function::Rsqrt, &inverse_input)?;
        // One scalar correction per row uses the device lookup as the initial estimate.
        let inverse: Vec<_> = inverse
            .iter()
            .zip(inverse_input)
            .zip(powers)
            .map(|((&x, squared), s)| (x * (1.5 - 0.5 * squared * x * x)) / s)
            .collect();
        let ideal: Vec<_> = means.iter().map(|x| x.sqrt().recip()).collect();
        self.record("rmsnorm-inverse", &ideal, &inverse)?;
        Ok((0..values.len())
            .map(|i| inverse[i / width] * gamma(i / width)[i % width])
            .collect())
    }

    pub fn norm<'a>(
        &mut self,
        usb: &mut Device,
        values: &mut [f32],
        width: usize,
        gamma: impl Fn(usize) -> &'a [f32],
    ) -> Result<()> {
        let mut reference = values.to_vec();
        for (row, slice) in reference.chunks_exact_mut(width).enumerate() {
            norm(slice, gamma(row));
        }
        let gains = self.norm_gains(usb, values, width, &gamma)?;
        let zero = vec![0.0; values.len()];
        let result = self.weighted(usb, values, &zero, |i| (gains[i], 0.0))?;
        self.record("rmsnorm", &reference, &result)?;
        values.copy_from_slice(&result);
        Ok(())
    }

    pub fn norm_rope<'a>(
        &mut self,
        usb: &mut Device,
        values: &mut [f32],
        position: usize,
        gamma: impl Fn(usize) -> &'a [f32],
    ) -> Result<()> {
        let gains = self.norm_gains(usb, values, HEAD_WIDTH, &gamma)?;
        let extent = values.len();
        let half = HEAD_WIDTH / 2;
        let angle: Vec<_> = (0..half)
            .map(|i| {
                (position as f32 * ROPE_THETA.powf(-(2.0 * i as f32) / HEAD_WIDTH as f32)).sin_cos()
            })
            .collect();
        let x = values.repeat(2);
        let mut y = vec![0.0; extent];
        y.extend((0..extent).map(|i| values[i ^ half]));
        // Return unrotated lanes as well so the norm check observes device output.
        let result = self.weighted(usb, &x, &y, |i| {
            if i < extent {
                (gains[i], 0.0)
            } else {
                let i = i - extent;
                let (sin, cos) = angle[i % half];
                let sin = if i % HEAD_WIDTH < half { -sin } else { sin };
                (cos * gains[i], sin * gains[i ^ half])
            }
        })?;
        let (normalized, rotated) = result.split_at(extent);
        let mut ideal = values.to_vec();
        for (i, slice) in ideal.chunks_exact_mut(HEAD_WIDTH).enumerate() {
            norm(slice, gamma(i));
        }
        self.record("rmsnorm", &ideal, normalized)?;
        let mut ideal = normalized.to_vec();
        for slice in ideal.chunks_exact_mut(HEAD_WIDTH) {
            rope(slice, position);
        }
        self.record("rope", &ideal, rotated)?;
        values.copy_from_slice(rotated);
        Ok(())
    }

    pub fn add(&mut self, usb: &mut Device, hidden: &mut [f32], other: &[f32]) -> Result<()> {
        let reference: Vec<_> = hidden.iter().zip(other).map(|(a, b)| a + b).collect();
        let result = self.weighted(usb, hidden, other, |_| (1.0, 1.0))?;
        self.record("residual-add", &reference, &result)?;
        hidden.copy_from_slice(&result);
        Ok(())
    }

    fn exp_negative(&mut self, usb: &mut Device, input: &[f32]) -> Result<Vec<f32>> {
        const LN_2: f32 = std::f32::consts::LN_2;
        const LOG2_E: f32 = std::f32::consts::LOG2_E;
        let exponents: Vec<_> = input
            .iter()
            .map(|&x| (x.clamp(-80.0, 0.0) * LOG2_E).ceil() as i32)
            .collect();
        let remainder: Vec<_> = input
            .iter()
            .zip(&exponents)
            .map(|(&x, &p)| x.max(-80.0) - p as f32 * LN_2)
            .collect();
        let f3 = self.unary(usb, F3Function::Exp, &remainder)?;
        Ok(f3
            .into_iter()
            .zip(exponents)
            .map(|(x, p)| x.max(0.0) * 2.0f32.powi(p))
            .collect())
    }

    fn inverse(&mut self, usb: &mut Device, sums: &[f32]) -> Result<Vec<f32>> {
        let powers: Vec<_> = sums
            .iter()
            .map(|s| 2.0_f32.powi(s.log2().floor() as i32 - 1))
            .collect();
        let scaled: Vec<_> = sums.iter().zip(&powers).map(|(s, p)| s / p).collect();
        let reciprocal = self.unary(usb, F3Function::Reciprocal, &scaled)?;
        Ok(reciprocal
            .iter()
            .zip(scaled)
            .zip(powers)
            .map(|((&x, sum), p)| (x * (2.0 - sum * x)) / p)
            .collect())
    }

    pub fn silu_mul(&mut self, usb: &mut Device, gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
        let negative: Vec<_> = gate.iter().map(|x| -x.abs()).collect();
        let exp = self.exp_negative(usb, &negative)?;
        let denominators: Vec<_> = exp.iter().map(|e| 1.0 + e).collect();
        let inverse = self.inverse(usb, &denominators)?;
        let sigmoid: Vec<_> = gate
            .iter()
            .zip(exp)
            .zip(inverse)
            .map(|((&x, e), inv)| if x >= 0.0 { inv } else { e * inv })
            .collect();
        let reference: Vec<_> = gate.iter().map(|&g| g / (1.0 + (-g).exp())).collect();
        let extent = gate.len();
        let repeated = gate.repeat(2);
        let zeros = vec![0.0; repeated.len()];
        let result = self.weighted(usb, &repeated, &zeros, |i| {
            if i < extent {
                (sigmoid[i], 0.0)
            } else {
                (sigmoid[i - extent] * up[i - extent], 0.0)
            }
        })?;
        let (silu, product) = result.split_at(extent);
        self.record("silu", &reference, silu)?;
        let reference: Vec<_> = reference.iter().zip(up).map(|(a, b)| a * b).collect();
        self.record("silu-mul", &reference, product)?;
        Ok(product.to_vec())
    }

    pub fn probabilities(
        &mut self,
        usb: &mut Device,
        logits: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        if logits.len() != 16
            || logits[0].is_empty()
            || logits.iter().any(|row| row.len() != logits[0].len())
        {
            return Err("softmax expects 16 equal nonempty score rows".into());
        }
        let width = logits[0].len();
        let groups = width.div_ceil(5);
        let blocks = groups.div_ceil(8);
        let mut raw = Vec::with_capacity(blocks * 640);
        for block in 0..blocks {
            for row in 0..5 {
                for group in 0..8 {
                    for scores in logits {
                        let value = scores
                            .get((8 * block + group) * 5 + row)
                            .copied()
                            .unwrap_or(-64.0);
                        let encoded = (2.0 * value).ceil();
                        if !value.is_finite() || encoded > 127.0 {
                            return Err(
                                "score exceeds the checked VEC max-pool bound of 63.5".into()
                            );
                        }
                        raw.push(encoded.max(-128.0) as i8 as u8);
                    }
                }
            }
        }
        let pooled = self.run(usb, Window::MaxPool, blocks, &raw)?;
        if pooled.len() != blocks * 256 {
            return Err("max pool output extent differs".into());
        }
        let mut maxima = [-128i8; 16];
        for (block, output) in pooled.chunks_exact(256).enumerate() {
            let input = &raw[block * 640..(block + 1) * 640];
            for (lane, &actual) in output.iter().enumerate() {
                let start = (lane / 128) * 256 + lane % 128;
                let expected = (0..3).map(|i| input[start + i * 128] as i8).max().unwrap();
                if actual as i8 != expected {
                    return Err(
                        format!("VEC pool lane differs in block {block}, lane {lane}").into(),
                    );
                }
                maxima[lane % 16] = maxima[lane % 16].max(actual as i8);
            }
        }
        self.integer_values += pooled.len() as u64;
        let maxima = maxima.map(|x| f32::from(x) * 0.5);
        let ideal_max: Vec<_> = logits
            .iter()
            .map(|row| row.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        self.record("softmax-max-bound", &ideal_max, &maxima)?;
        let shifted: Vec<_> = logits
            .iter()
            .zip(maxima)
            .flat_map(|(row, bound)| row.iter().map(move |x| x - bound))
            .collect();
        let numerators = self.exp_negative(usb, &shifted)?;
        let ideal: Vec<_> = shifted.iter().map(|x| x.exp()).collect();
        self.record("softmax-exp", &ideal, &numerators)?;
        let sums: Vec<f32> = numerators
            .chunks_exact(width)
            .map(|row| row.iter().sum())
            .collect();
        if sums.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err("invalid softmax normalizer".into());
        }
        let inverse = self.inverse(usb, &sums)?;
        let ideal: Vec<_> = sums.iter().map(|x| x.recip()).collect();
        self.record("softmax-reciprocal", &ideal, &inverse)?;
        let out: Vec<Vec<_>> = numerators
            .chunks_exact(width)
            .zip(inverse)
            .map(|(row, scale)| row.iter().map(|x| x * scale).collect())
            .collect();
        for ((row, &max), actual) in logits.iter().zip(&ideal_max).zip(&out) {
            let mut ideal: Vec<_> = row.iter().map(|x| (x - max).exp()).collect();
            let sum: f32 = ideal.iter().sum();
            ideal.iter_mut().for_each(|x| *x /= sum);
            self.record("softmax", &ideal, actual)?;
        }
        Ok(out)
    }

    pub fn attention_witness(out: &Path) -> Result<Counts> {
        let mut math = Self::new(out);
        let mut usb = Device::new()?;
        let scores: Vec<Vec<_>> = (0..16)
            .map(|i| {
                (0..1025)
                    .map(|j| ((13 * j + 7 * i) % 211) as f32 * 0.0625 - 6.5)
                    .collect()
            })
            .collect();
        math.probabilities(&mut usb, &scores)?;
        usb.lifecycle(3)?;
        Ok(usb.layers)
    }
}

fn peak(input: &[f32]) -> f64 {
    input
        .iter()
        .map(|x| f64::from(*x).abs())
        .fold(0.0, f64::max)
}

fn scale(max: f64) -> f64 {
    if max == 0.0 { 1.0 } else { max / 30_000.0 }
}

fn code(value: f64, scale: f64) -> i32 {
    (value / scale).round().clamp(-32_768.0, 32_639.0) as i32
}
