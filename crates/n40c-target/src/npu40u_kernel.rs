// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Static signed linear and convolution lowering for the USB NPU stick USB functional VM.

use crate::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedGemmKnobs, CoreMode, Result, TargetError,
    gemm::{Npu40uDecode, batched_tile_order, compile_batched_with_decode},
    pack_batched_activations_planar_tile_major,
    npu40u_plan::{DirectTile, halo_bytes},
};
use n40c_container::{MmaEntry, N40File, TargetProfile, TensorDesc};
use n40c_isa::npu40u::{NPU40U_DDR_BYTES, NPU40U_IMEM_BYTES, relocate_bundle};
use n40c_quant::{encode_a16_s8s8_lane, encode_post_mac_params_direct};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Geometry {
    Linear {
        rows: u32,
        k: u32,
        n: u32,
    },
    Conv2d {
        input_hw: [u32; 2],
        input_channels: u32,
        output_channels: u32,
        kernel_hw: [u32; 2],
        stride: [u32; 2],
        padding: [u32; 2],
        dilation: [u32; 2],
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Npu40uKernel {
    #[serde(flatten)]
    pub geometry: Geometry,
    pub weight_bits: u8,
    pub input_bits: u8,
    pub output_bits: u8,
    pub right_shift: u8,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bias: Vec<i32>,
}

struct Matrix {
    rows: usize,
    k: usize,
    n: usize,
    input_hw: [usize; 2],
    in_channels: usize,
    output_hw: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
}

fn unsupported(message: &str) -> TargetError {
    TargetError::UnsupportedProfile(message.into())
}

impl Geometry {
    fn matrix(&self) -> Result<Matrix> {
        let (input, ci, co, kernel, stride, padding, dilation) = match *self {
            Self::Linear { rows, k, n } => ([rows, 1], k, n, [1; 2], [1; 2], [0; 2], [1; 2]),
            Self::Conv2d {
                input_hw,
                input_channels,
                output_channels,
                kernel_hw,
                stride,
                padding,
                dilation,
            } => (
                input_hw,
                input_channels,
                output_channels,
                kernel_hw,
                stride,
                padding,
                dilation,
            ),
        };
        if ci == 0
            || co == 0
            || input.contains(&0)
            || kernel.contains(&0)
            || stride.contains(&0)
            || dilation.contains(&0)
        {
            return Err(unsupported(
                "USB NPU stick tensor dimensions, stride and dilation must be positive",
            ));
        }
        let mut output = [0; 2];
        for axis in 0..2 {
            let effective = u64::from(kernel[axis] - 1) * u64::from(dilation[axis]) + 1;
            let padded = u64::from(input[axis]) + 2 * u64::from(padding[axis]);
            let steps = padded
                .checked_sub(effective)
                .ok_or_else(|| unsupported("kernel exceeds the padded image"))?;
            output[axis] = u32::try_from(steps / u64::from(stride[axis]) + 1)
                .map_err(|_| unsupported("convolution output axis overflow"))?;
        }
        let rows = output[0]
            .checked_mul(output[1])
            .ok_or_else(|| unsupported("convolution output area overflow"))?;
        let k = ci
            .checked_mul(kernel[0])
            .and_then(|v| v.checked_mul(kernel[1]))
            .ok_or_else(|| unsupported("convolution reduction extent overflow"))?;
        Ok(Matrix {
            rows: rows as usize,
            k: k as usize,
            n: co as usize,
            input_hw: input.map(|v| v as usize),
            in_channels: ci as usize,
            output_hw: output.map(|v| v as usize),
            kernel: kernel.map(|v| v as usize),
            stride: stride.map(|v| v as usize),
            padding: padding.map(|v| v as usize),
            dilation: dilation.map(|v| v as usize),
        })
    }
}

impl Npu40uKernel {
    fn knobs(&self) -> Npu40GemmIsaKnobs {
        Npu40GemmIsaKnobs {
            // Each parameter load is an 8 KiB panel. Large N reuses that SRAM range.
            max_param_oc_tiles_per_chunk: 16,
            ..Npu40GemmIsaKnobs::default().with_act_bits(self.input_bits, self.output_bits)
        }
    }

    /// Where each logical K tile goes, so that the accumulator saturates in logical K order.
    fn tile_places(&self, matrix: &Matrix) -> Vec<usize> {
        let tiles = matrix.k.div_ceil(64) as u32;
        batched_tile_order(tiles, matrix.rows as u32, self.weight_bits, self.knobs())
    }

    fn checked_matrix(&self) -> Result<Matrix> {
        let matrix = self.geometry.matrix()?;
        let plan = DirectTile::new(
            matrix.rows as u32,
            self.input_bits,
            self.output_bits,
            self.weight_bits,
        )
        .map_err(unsupported)?;
        // Reject A8 reductions that could overflow the 30-bit accumulator.
        if self.input_bits == 8 && matrix.k >= 1 << (23 - self.weight_bits) {
            return Err(unsupported(
                "USB NPU stick A8 reduction could exceed the 30-bit accumulator",
            ));
        }
        if plan.rows as usize != matrix.rows {
            return Err(unsupported(
                "USB NPU stick row tile exceeds its local activation window",
            ));
        }
        if let Geometry::Conv2d {
            kernel_hw,
            stride,
            dilation,
            input_channels,
            ..
        } = self.geometry
        {
            let size = input_channels
                .checked_mul(u32::from(self.input_bits / 8))
                .ok_or_else(|| unsupported("convolution channel plane overflow"))?;
            halo_bytes(
                matrix.output_hw.map(|v| v as u32),
                kernel_hw,
                stride,
                dilation,
                size,
            )
            .ok_or_else(|| unsupported("convolution halo extent overflow"))?;
        }
        Ok(matrix)
    }

    /// Compile raw signed [N,K] linear or [O,I,H,W] convolution weights.
    /// Convolution uses an NHWC-to-matrix host scatter before the Single instruction stream.
    pub fn compile(&self, weights: &[i8]) -> Result<N40File> {
        self.compile_with_schedule(weights, None)
    }

    /// Compile a one-row A8/O16 decode projection with a compact output-panel loop.
    /// When supplied, the W8 tail has an output shift of eight bits.
    pub fn compile_decode(&self, weights: &[i8], w8_tail: usize) -> Result<N40File> {
        let Geometry::Linear { rows: 1, n, .. } = self.geometry else {
            return Err(unsupported(
                "USB NPU stick decode scheduling requires a single linear row",
            ));
        };
        let n = n as usize;
        if self.input_bits != 8
            || self.output_bits != 16
            || !self.bias.is_empty()
            || (w8_tail != 0
                && (self.weight_bits != 4
                    || w8_tail >= n
                    || !(n - w8_tail).is_multiple_of(16 * 64)
                    || !w8_tail.is_multiple_of(64)))
        {
            return Err(unsupported(
                "USB NPU stick decode requires A8/O16 and panel-aligned mixed weights",
            ));
        }
        self.compile_with_schedule(weights, Some(Npu40uDecode { w8_tail }))
    }

    fn compile_with_schedule(
        &self,
        weights: &[i8],
        decode: Option<Npu40uDecode>,
    ) -> Result<N40File> {
        let matrix = self.checked_matrix()?;
        if decode.is_some_and(|d| d.w8_tail != 0) {
            let mut wide = self.without_bias();
            wide.weight_bits = 8;
            wide.checked_matrix()?;
        }
        let max_raw_bytes = if decode.is_some() {
            192 << 20
        } else {
            crate::MAX_BANK_WEIGHT_BYTES
        };
        let narrow_rows = matrix.n - decode.map_or(0, |d| d.w8_tail);
        if matrix.k.checked_mul(matrix.n) != Some(weights.len())
            || weights.len() as u64 > max_raw_bytes
            || (self.weight_bits == 4
                && weights[..narrow_rows * matrix.k]
                    .iter()
                    .any(|w| !(-8..=7).contains(w)))
            || (!self.bias.is_empty() && self.bias.len() != matrix.n)
            || self
                .bias
                .iter()
                .any(|b| !(-(1 << 23)..(1 << 23)).contains(b))
            || self.right_shift > 30
        {
            return Err(unsupported(
                "invalid USB NPU stick weight extent, signed weights, i24 bias or right shift",
            ));
        }
        let tiles = matrix.k.div_ceil(64);
        let padded_k = tiles * 64;
        let stored = padded_k
            .checked_mul(matrix.n)
            .filter(|&bytes| bytes as u64 <= max_raw_bytes)
            .ok_or_else(|| unsupported("USB NPU stick padded weight bank exceeds its budget"))?;
        // Both widths share one packed input. Below the limit of the accumulator, the order in which
        // the MAC adds its tiles changes nothing.
        let places = self.tile_places(&matrix);
        let mut issue_ordered_weights = vec![0; stored];
        for (from, to) in weights
            .chunks_exact(matrix.k)
            .zip(issue_ordered_weights.chunks_exact_mut(padded_k))
        {
            for (data, place) in from.chunks(64).zip(&places) {
                let start = place * 64;
                to[start..start + data.len()].copy_from_slice(data);
            }
        }
        let unit = vec![1; matrix.n];
        let base = (if self.output_bits == 16 { 15 } else { 7 }) + self.right_shift;
        let mut params = encode_post_mac_params_direct(&self.bias, &unit, &unit, &[], base);
        if narrow_rows != matrix.n {
            for tile in params
                .as_chunks_mut::<512>()
                .0
                .iter_mut()
                .skip(narrow_rows / 64)
            {
                tile[496] = 15 + 8;
            }
        }
        let scales = vec![1.0; matrix.n];
        let spec = Npu40GemmSpec {
            name: match self.geometry {
                Geometry::Linear { .. } => "npu40u_linear",
                Geometry::Conv2d { .. } => "npu40u_conv2d",
            },
            m: matrix.rows,
            k: padded_k,
            n: matrix.n,
            bits: self.weight_bits,
            w_q: &issue_ordered_weights,
            w_scales: &scales,
            bias: None,
            in_scale: 1.0,
            out_scale: 1.0,
            out_scales: None,
            n40_version: 7,
            core_mode: CoreMode::Single,
            knobs: self.knobs(),
        };
        let mut file = compile_batched_with_decode(
            &spec,
            &BatchedGemmKnobs {
                raw_params_override: Some(params),
                ..Default::default()
            },
            TargetProfile::Npu40uRbUsb,
            decode,
        )?;
        let mut metadata = file.mma[0]
            .decode_json()
            .map_err(|e| unsupported(&e.to_string()))?;
        metadata["sg1"]["programStatus"] = serde_json::json!("experimental-simulator-only");
        metadata["provenance"]["npu40uKernel"] =
            serde_json::to_value(self.without_bias()).map_err(|e| unsupported(&e.to_string()))?;
        file.mma[0] = MmaEntry::from_json(file.mma[0].schema_flags, &metadata);
        let relocated = relocate_bundle(&file.bundles[0], 0, NPU40U_DDR_BYTES)
            .map_err(|stop| unsupported(&stop.to_string()))?;
        let body_len = relocated.values().map(|code| code.len()).max().unwrap_or(0);
        let loaded = body_len.div_ceil(4096) * 4096;
        if loaded > NPU40U_IMEM_BYTES as usize {
            return Err(unsupported(&format!(
                "USB NPU stick body has {body_len} instruction bytes, loader needs {loaded}, IMEM permits {}",
                NPU40U_IMEM_BYTES
            )));
        }
        file.recompute_checksums();
        Ok(file)
    }

    fn without_bias(&self) -> Self {
        Self {
            bias: Vec::new(),
            geometry: self.geometry.clone(),
            weight_bits: self.weight_bits,
            input_bits: self.input_bits,
            output_bits: self.output_bits,
            right_shift: self.right_shift,
        }
    }

    pub fn from_n40(file: &N40File) -> Result<Option<Self>> {
        if file.header.target_arch != TargetProfile::Npu40uRbUsb.wire_id() {
            return Ok(None);
        }
        let Some(mma) = file.mma.first() else {
            return Ok(None);
        };
        let metadata = mma.decode_json().map_err(|e| unsupported(&e.to_string()))?;
        let Some(value) = metadata
            .get("provenance")
            .and_then(|p| p.get("npu40uKernel"))
        else {
            return Ok(None);
        };
        let kernel: Self =
            serde_json::from_value(value.clone()).map_err(|e| unsupported(&e.to_string()))?;
        // The metadata decides how buffers are packed, so it has to agree with the real tensors.
        // The width of the weights doesn't change that.
        let m = kernel.checked_matrix()?;
        let agrees = |tensors: &[TensorDesc], values: usize, bits: u8| {
            let padded = values.div_ceil(64) * 64 * usize::from(bits / 8);
            matches!(tensors, [t]
                if t.logical_shape.map(|d| d as usize) == [m.rows, 1, values]
                    && t.padded_shape.map(|d| d as usize) == [m.rows, 1, padded])
        };
        let [bundle] = file.bundles.as_slice() else {
            return Err(unsupported("a USB NPU stick kernel has one bundle"));
        };
        // Inputs are stored in whole tiles of 64.
        if !agrees(&bundle.inputs, m.k.div_ceil(64) * 64, kernel.input_bits)
            || !agrees(&bundle.outputs, m.n, kernel.output_bits)
        {
            return Err(unsupported(
                "USB NPU stick kernel metadata differs from the tensors of the file",
            ));
        }
        Ok(Some(kernel))
    }

    /// Convert the VM's padded per-channel-tile output to logical row-major/NHWC integers.
    pub fn output_values(&self, data: &[i8]) -> Result<([usize; 3], Vec<i16>)> {
        let m = self.checked_matrix()?;
        let shape = [m.output_hw[0], m.output_hw[1], m.n];
        if self.output_bits == 8 && m.rows == 1 && data.len() == m.n {
            return Ok((shape, data.iter().map(|&b| i16::from(b)).collect()));
        }
        let width = usize::from(self.output_bits / 8);
        if m.n.div_ceil(64).checked_mul(m.rows * 64 * width) != Some(data.len()) {
            return Err(unsupported("unexpected USB NPU stick VM output extent"));
        }
        let mut values = Vec::with_capacity(m.rows * m.n);
        for row in 0..m.rows {
            for ch in 0..m.n {
                let idx = (ch / 64 * m.rows * width + row) * 64 + ch % 64;
                let high = i16::from(data[idx]);
                values.push(if width == 1 {
                    high
                } else {
                    high * 256 + i16::from(data[idx + m.rows * 64])
                });
            }
        }
        Ok((shape, values))
    }

    /// Pack signed bytes, or little-endian i16 values for A16, in row-major/NHWC logical order.
    pub fn pack_input(&self, input: &[u8]) -> Result<Vec<i8>> {
        let m = self.checked_matrix()?;
        let width = usize::from(self.input_bits / 8);
        let [h, w] = m.input_hw;
        let input_len = h
            .checked_mul(w)
            .and_then(|area| area.checked_mul(m.in_channels))
            .and_then(|elements| elements.checked_mul(width));
        if input_len != Some(input.len()) {
            return Err(unsupported(
                "USB NPU stick input length does not match the logical tensor",
            ));
        }
        let tiles = m.k.div_ceil(64);
        let padded = tiles
            .checked_mul(64 * width)
            .and_then(|row| row.checked_mul(m.rows))
            .filter(|&size| size <= 256 * 1024 * 1024)
            .ok_or_else(|| unsupported("USB NPU stick packed input exceeds the VM tensor limit"))?;
        let places = self.tile_places(&m);
        let mut rows = vec![0; padded];
        for row in 0..m.rows {
            let [y, x] = [row / m.output_hw[1], row % m.output_hw[1]];
            for ky in 0..m.kernel[0] {
                let Some(iy) = (y * m.stride[0] + ky * m.dilation[0]).checked_sub(m.padding[0])
                else {
                    continue;
                };
                if iy >= h {
                    continue;
                }
                for kx in 0..m.kernel[1] {
                    let Some(ix) = (x * m.stride[1] + kx * m.dilation[1]).checked_sub(m.padding[1])
                    else {
                        continue;
                    };
                    if ix >= w {
                        continue;
                    }
                    for ch in 0..m.in_channels {
                        let k = (ch * m.kernel[0] + ky) * m.kernel[1] + kx;
                        let src = ((iy * w + ix) * m.in_channels + ch) * width;
                        let dst = (row * tiles + places[k / 64]) * 64 * width + k % 64;
                        if width == 1 {
                            rows[dst] = input[src];
                        } else {
                            let raw = i16::from_le_bytes(input[src..src + 2].try_into().unwrap());
                            let (hi, lo) = encode_a16_s8s8_lane(i32::from(raw));
                            rows[dst] = hi as u8;
                            rows[dst + 64] = lo as u8;
                        }
                    }
                }
            }
        }
        // The established local schedule places even and odd tiles in separate activation slots.
        Ok(
            pack_batched_activations_planar_tile_major(&rows, m.rows, tiles, width == 2, 32)
                .into_iter()
                .map(|b| b as i8)
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_that_differs_from_the_tensors_is_refused() {
        for (rows, k, n) in [(1, 64, 64), (3, 130, 70)] {
            for bits in [8, 16] {
                let kernel = Npu40uKernel {
                    geometry: Geometry::Linear { rows, k, n },
                    weight_bits: 8,
                    input_bits: bits,
                    output_bits: bits,
                    right_shift: 0,
                    bias: vec![],
                };
                let file = kernel.compile(&vec![1; (k * n) as usize]).unwrap();
                assert!(Npu40uKernel::from_n40(&file).unwrap().is_some());
                for (rows, k, n) in [(rows + 1, k, n), (rows, k + 64, n), (rows, k, n + 64)] {
                    let mut lie = kernel.clone();
                    lie.geometry = Geometry::Linear { rows, k, n };
                    let mut changed = file.clone();
                    let mut json = changed.mma[0].decode_json().unwrap();
                    json["provenance"]["npu40uKernel"] = serde_json::to_value(&lie).unwrap();
                    changed.mma[0] = MmaEntry::from_json(changed.mma[0].schema_flags, &json);
                    assert!(Npu40uKernel::from_n40(&changed).is_err(), "{rows} {k} {n}");
                }
            }
        }
    }

    #[test]
    fn metadata_of_the_same_size_is_refused_too() {
        let linear = |rows, k, n, weight_bits, bits| Npu40uKernel {
            geometry: Geometry::Linear { rows, k, n },
            weight_bits,
            input_bits: bits,
            output_bits: bits,
            right_shift: 0,
            bias: vec![],
        };
        let refused = |real: Npu40uKernel, lie: Npu40uKernel| {
            let Geometry::Linear { k, n, .. } = real.geometry else {
                unreachable!()
            };
            let mut file = real.compile(&vec![1; (k * n) as usize]).unwrap();
            let mut json = file.mma[0].decode_json().unwrap();
            json["provenance"]["npu40uKernel"] = serde_json::to_value(&lie).unwrap();
            file.mma[0] = MmaEntry::from_json(file.mma[0].schema_flags, &json);
            Npu40uKernel::from_n40(&file).is_err()
        };
        assert!(refused(linear(2, 64, 64, 8, 8), linear(1, 64, 64, 8, 16)));
        assert!(refused(linear(2, 64, 64, 8, 8), linear(1, 128, 128, 8, 8)));
        assert!(refused(linear(1, 64, 64, 8, 8), linear(1, 1, 1, 8, 8)));
    }

    #[test]
    fn a_program_that_cannot_be_followed_is_checked_otherwise() {
        use n40c_container::{BlobKind, Bundle, TailSection};
        use n40c_isa::npu40u::{Stop, check_executable};
        let kernel = Npu40uKernel {
            geometry: Geometry::Linear {
                rows: 1,
                k: 64,
                n: 64,
            },
            weight_bits: 8,
            input_bits: 8,
            output_bits: 8,
            right_shift: 0,
            bias: vec![],
        };
        let mut bundle = kernel.compile(&[1; 64 * 64]).unwrap().bundles.remove(0);
        let place = |kind| move |b: &Bundle| b.blobs.iter().position(|x| x.kind == kind).unwrap();
        let body = place(BlobKind::Instructions)(&bundle);
        let loader = place(BlobKind::Bootstrap)(&bundle);
        let whole = bundle.clone();
        // An operation nobody knows, in place of the first rule after the common start-up.
        let odd = 0x3002_402e_0003_0103u64.to_le_bytes();
        let data = &mut bundle.blobs[body].data;
        let at = (74..).find(|i| data[i * 8 + 7] == 4).unwrap() * 8;
        data[at..at + 8].copy_from_slice(&odd);
        assert!(matches!(check_executable(&bundle), Err(Stop::Unknown(_))));

        type Change = Box<dyn Fn(&mut Bundle)>;
        let region = |from: u64, size: u64| -> Change {
            Box::new(move |b| {
                let TailSection::V7Rlc(groups) = &mut b.tail else {
                    unreachable!()
                };
                let mut region = groups[0].regions[0];
                (region.npu_addr, region.size) = (from, size);
                groups[0].regions.push(region);
            })
        };
        let code = bundle.blobs[body].locs[0].npu_addr;
        let input = bundle.inputs[0].locs[0].npu_addr;
        let other = bundle.outputs[0].locs[0].npu_addr;
        let faults: [(&str, Change); 7] = [
            ("no loader", Box::new(move |b| drop(b.blobs.remove(loader)))),
            (
                "a loader of another size",
                Box::new(move |b| b.blobs[loader].data.truncate(64)),
            ),
            (
                "a loader that copies nothing",
                Box::new(move |b| b.blobs[loader].data.fill(0)),
            ),
            (
                "two buffers in one place",
                Box::new(move |b| b.outputs[0].locs[0].npu_addr = input),
            ),
            (
                "a buffer over the code",
                Box::new(move |b| b.outputs[0].locs[0].npu_addr = code),
            ),
            ("a region over part of the code", region(code - 4096, 8192)),
            ("a region outside the memory", region(other, 1 << 40)),
        ];
        for (name, change) in faults {
            let mut wrong = bundle.clone();
            change(&mut wrong);
            assert!(
                matches!(check_executable(&wrong), Err(Stop::Refused(_))),
                "{name}"
            );
        }
        // In a program that can be followed, a blob has one place and a region one buffer.
        let weights = place(BlobKind::Weights)(&bundle);
        let twice = |b: &mut Bundle| {
            let mut loc = b.blobs[weights].locs[0];
            loc.npu_addr += 1 << 24;
            b.blobs[weights].locs.push(loc);
        };
        for (first, start) in [(true, false), (false, true), (true, true)] {
            for (followed, sample) in [(true, &whole), (false, &bundle)] {
                let mut changed = sample.clone();
                if first {
                    twice(&mut changed);
                }
                if start {
                    region(code + (1 << 25), 4096)(&mut changed);
                }
                let stop = check_executable(&changed).unwrap_err();
                assert_eq!(matches!(stop, Stop::Refused(_)), followed, "{stop}");
            }
        }
        // The published files have regions without a buffer of their own.
        let mut arena = bundle.clone();
        region(code + (1 << 24), 4096)(&mut arena);
        assert!(matches!(check_executable(&arena), Err(Stop::Unknown(_))));
    }

    #[test]
    fn no_word_excuses_a_wrong_start_up() {
        use n40c_container::{BlobKind, TargetProfile};
        use n40c_sim::{Npu40Vm, VmConfig};
        let kernel = Npu40uKernel {
            geometry: Geometry::Linear {
                rows: 1,
                k: 64,
                n: 64,
            },
            weight_bits: 8,
            input_bits: 8,
            output_bits: 8,
            right_shift: 0,
            bias: vec![],
        };
        let mut file = kernel.compile(&[1; 64 * 64]).unwrap();
        let blobs = &mut file.bundles[0].blobs;
        let body = blobs
            .iter_mut()
            .find(|b| b.kind == BlobKind::Instructions)
            .unwrap();
        let at = body
            .data
            .chunks(8)
            .position(|w| {
                let op = n40c_isa::Instruction::from_le_bytes(w.try_into().unwrap()).hi >> 24;
                (0x14..=0x17).contains(&op)
            })
            .unwrap()
            * 8;
        // The empty vector operation gives way to the word that marks a global core of PCIe NPU card, then
        // to a barrier between clusters.
        for word in [0x0c00_0000_0101_0801u64, 0x7000_0000_0000_0000] {
            let mut wrong = file.clone();
            let blobs = &mut wrong.bundles[0].blobs;
            let body = blobs
                .iter_mut()
                .find(|b| b.kind == BlobKind::Instructions)
                .unwrap();
            let wire = n40c_isa::Instruction::new((word >> 32) as u32, word as u32).to_le_bytes();
            body.data[at..at + 8].copy_from_slice(&wire);
            wrong.recompute_checksums();
            let report = n40c_isa::validate_container(&wrong);
            let found = report
                .findings
                .iter()
                .any(|f| f.severity == n40c_isa::Severity::Error && f.message.contains("start-up"));
            assert!(found, "{word:#x}: {:?}", report.findings);
            // The simulator doesn't load it either.
            let mut vm = Npu40Vm::new(VmConfig::for_target(TargetProfile::Npu40uRbUsb)).unwrap();
            let refused = vm.load_n40(&wrong).map(|_| ()).unwrap_err().to_string();
            assert!(refused.contains("start-up"), "{word:#x}: {refused}");
            // Nor does it hide a rule for programs of one core: the output is declared first.
            let blobs = &mut wrong.bundles[0].blobs;
            let body = blobs
                .iter_mut()
                .find(|b| b.kind == BlobKind::Instructions)
                .unwrap();
            for chunk in body.data.chunks_mut(8) {
                let mut inst = n40c_isa::Instruction::from_le_bytes(chunk.try_into().unwrap());
                if (inst.hi >> 24) == 8 {
                    let ch = (inst.hi >> 20) & 0x0f;
                    let swapped = match ch {
                        0x9 => 0xd,
                        0xd => 0x9,
                        other => other,
                    };
                    inst.hi = (inst.hi & !(0x0f << 20)) | (swapped << 20);
                    chunk.copy_from_slice(&inst.to_le_bytes());
                }
            }
            wrong.recompute_checksums();
            let report = n40c_isa::validate_container(&wrong);
            let found = report
                .findings
                .iter()
                .any(|f| f.message.contains("before input ch=0x9"));
            assert!(found, "{word:#x}: {:?}", report.findings);
        }
    }

    #[test]
    fn a_relocation_region_covers_one_whole_buffer() {
        use n40c_container::{BlobKind, TailSection};
        use n40c_isa::npu40u::check_executable;
        let kernel = Npu40uKernel {
            geometry: Geometry::Linear {
                rows: 1,
                k: 64,
                n: 64,
            },
            weight_bits: 8,
            input_bits: 8,
            output_bits: 8,
            right_shift: 0,
            bias: vec![],
        };
        let file = kernel.compile(&[1; 64 * 64]).unwrap();
        let bundle = &file.bundles[0];
        check_executable(bundle).unwrap();
        let TailSection::V7Rlc(groups) = &bundle.tail else {
            panic!("no relocation section");
        };
        let ends = |b: &n40c_container::Bundle| {
            let blobs = b.blobs.iter().filter(|b| b.kind != BlobKind::Bootstrap);
            blobs
                .map(|b| b.locs[0].npu_addr + b.data.len() as u64)
                .max()
        };
        let (start, end) = (bundle.inputs[0].locs[0].npu_addr, ends(bundle).unwrap());
        for (g, group) in groups.iter().enumerate() {
            for r in (0..group.regions.len()).filter(|&r| group.regions[r].size != 0) {
                let own = &group.regions[r];
                let page_after = own.npu_addr + own.size.next_multiple_of(4096) + 4096;
                for (from, to) in [
                    (start, end),
                    (own.npu_addr, page_after),
                    (end.next_multiple_of(4096) + (1 << 20), end + (2 << 20)),
                ] {
                    let mut wide = bundle.clone();
                    let TailSection::V7Rlc(groups) = &mut wide.tail else {
                        unreachable!()
                    };
                    let mut region = groups[g].regions[r];
                    (region.npu_addr, region.size) = (from, to - from);
                    groups[g].regions.push(region);
                    assert!(check_executable(&wide).is_err(), "{g} {r}: {from:#x}");
                }
            }
        }
        // Only the program may use the rest of its last page.
        let mut short = bundle.clone();
        for blob in &mut short.blobs {
            if !matches!(blob.kind, BlobKind::Bootstrap | BlobKind::Instructions) {
                assert!(blob.locs[0].npu_addr.is_multiple_of(4096));
                blob.data.truncate(blob.data.len() - 64);
                break;
            }
        }
        assert!(check_executable(&short).is_err());
    }

    #[test]
    fn the_interleave_flag_changes_nothing_in_one_block() {
        // The two W4 emitters pass different flags. Up to 64 inputs that makes no difference.
        let q: Vec<i8> = (0..64 * 64).map(|i| (i * 7 % 16) as i8 - 8).collect();
        let pack = |interleave| {
            n40c_quant::pack_weights_npu40_int4_with_interleave(&q, 64, 64, 1, 1, interleave)
        };
        assert_eq!(pack(false), pack(true));
    }

    #[test]
    fn a_wide_tail_keeps_the_limit_of_its_width() {
        let kernel = |k| Npu40uKernel {
            geometry: Geometry::Linear {
                rows: 1,
                k,
                n: 1088,
            },
            weight_bits: 4,
            input_bits: 8,
            output_bits: 16,
            right_shift: 4,
            bias: vec![],
        };
        let k = 1 << 15;
        let weights = vec![0; k * 1088];
        let Err(err) = kernel(k as u32).compile_decode(&weights, 64) else {
            panic!("compiled past the limit");
        };
        assert!(err.to_string().contains("30-bit"));
    }
}
