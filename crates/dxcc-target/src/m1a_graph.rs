// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Graphs of several layers on M1A: linear layers over one or two pixels, elementwise commands on
//! FP32 tensors, quantizers from FP32 tensors to INT8 and a dequantizer. Each tensor sits at an
//! explicit position of the OUTPUT region (64-byte units); the graph output is the tensor at 0.
//!
//! The word layouts come from reference compiles of small graphs (tools/oracle/fusion_refs.py):
//! constant and tensor operands, Sigmoid and SiLU, elementwise chains, elementwise results that
//! feed a linear layer, and linear layers over [1, K, 1, 2] inputs. Every elementwise command reads
//! FP32 operands from DRAM into SRAM bank 0 (and bank 2 for a second operand), writes its result
//! to bank 1, and is followed by a store; intermediate results stay FP32 (`ELEMENTWISE` and
//! `STORE`), so a chain of elementwise commands never requantizes.

use crate::m1a::{
    self, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA_INT8_IN, LANES, NO_EVENT, NONE4, Placement, sram,
    store, units, unsupported,
};
use crate::{LinearSpec, MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, encode};

/// OPAQUE descriptor class of an elementwise command's second operand load.
const DMA_SECOND: u32 = 0x0301;

/// A piecewise-linear activation: 15 ascending breakpoints, then the slope and intercept of each
/// of the 16 segments (segment i covers breaks[i - 1] <= x < breaks[i]).
#[derive(Clone, Debug, PartialEq)]
pub struct Pwl {
    pub breaks: [f32; 15],
    pub slope: [f32; 16],
    pub icpt: [f32; 16],
}

impl Pwl {
    /// y = slope * x on every segment.
    pub fn linear(slope: f32) -> Pwl {
        Pwl { breaks: std::array::from_fn(|i| i as f32 - 7.0), slope: [slope; 16], icpt: [0.0; 16] }
    }
    fn write(&self, c: &mut Command) {
        for (i, v) in self.breaks.iter().enumerate() {
            c.set_f32(24 + i, *v);
        }
        for i in 0..16 {
            c.set_f32(39 + i, self.slope[i]);
            c.set_f32(55 + i, self.icpt[i]);
        }
    }
    fn check(&self) -> Result<(), TargetError> {
        let finite = self.breaks.iter().chain(&self.slope).chain(&self.icpt).all(|v| v.is_finite());
        if !finite || self.breaks.windows(2).any(|w| w[0] > w[1]) {
            return Err(TargetError::Invalid("activation table: breakpoints must be finite and ascending".into()));
        }
        Ok(())
    }
}

/// A tensor in the OUTPUT region: `ch` FP32 or INT8 values starting at unit `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub at: u32,
    pub ch: usize,
    pub int8: bool,
}

impl Tensor {
    pub fn units(&self) -> u32 {
        units(if self.int8 { self.ch } else { 4 * self.ch })
    }
    /// Channels [from, from + ch) of this tensor.
    pub fn slice(&self, from: usize, ch: usize) -> Tensor {
        assert!(from + ch <= self.ch && from.is_multiple_of(LANES), "slice out of range or unaligned");
        Tensor { at: self.at + units(if self.int8 { from } else { 4 * from }), ch, int8: self.int8 }
    }
    /// Row r of a tensor holding `rows` rows back to back.
    pub fn row(&self, r: usize, rows: usize) -> Tensor {
        let ch = self.ch / rows;
        self.slice(r * ch, ch)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Mul,
}

impl Binary {
    /// Operation bits of word 13.
    fn bits(self) -> u32 {
        match self {
            Binary::Add => 0x6000,
            Binary::Mul => 0xA000,
        }
    }
}

/// Builds the command stream, weight section and memory map of one graph.
pub struct GraphBuilder {
    cmds: Vec<Command>,
    weight: Vec<u8>,
    layer: u32,
    top: u32,
    input: Option<(usize, usize)>,
    output: Tensor,
}

impl GraphBuilder {
    /// A graph whose output is `out_ch` FP32 values at the start of the OUTPUT region.
    pub fn new(out_ch: usize) -> GraphBuilder {
        let output = Tensor { at: 0, ch: out_ch, int8: false };
        GraphBuilder { cmds: Vec::new(), weight: Vec::new(), layer: 0, top: output.units(), input: None, output }
    }
    pub fn output(&self) -> Tensor {
        self.output
    }
    fn alloc(&mut self, ch: usize, int8: bool) -> Result<Tensor, TargetError> {
        if ch == 0 || !ch.is_multiple_of(LANES) {
            return unsupported(format!("tensors of {ch} channels (multiples of 64 only)"));
        }
        let t = Tensor { at: self.top, ch, int8 };
        self.top += t.units();
        Ok(t)
    }
    pub fn alloc_f32(&mut self, ch: usize) -> Result<Tensor, TargetError> {
        self.alloc(ch, false)
    }
    pub fn alloc_i8(&mut self, ch: usize) -> Result<Tensor, TargetError> {
        self.alloc(ch, true)
    }
    fn next_layer(&mut self) -> u32 {
        let l = self.layer;
        self.layer += 1;
        l
    }
    fn push(&mut self, mut c: Command, layer: u32) {
        c.set_halves(2, layer, self.cmds.len() as u32);
        self.cmds.push(c);
    }

    /// The graph input: a rank-2 [1, K] FP32 vector converted to INT8 with (inv, off) into `dst`.
    pub fn input_flat(&mut self, k: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the input conversion must come first, once".into()));
        }
        if !dst.int8 || dst.ch != k || !k.is_multiple_of(LANES) {
            return Err(TargetError::Invalid(format!("input of {k} channels into {dst:?}")));
        }
        let p = m1a::plan(LinearSpec { k, n: LANES, flat_input: true })?;
        let layer = self.next_layer();
        self.push(m1a::input_convert(&p, inv, off), layer);
        let mut st = m1a::store_input(&p);
        st.set(141, dst.at);
        self.push(st, layer);
        self.input = Some((k, m1a::ceil_div(k, LANES) * LANES * 4));
        Ok(())
    }

    /// The graph input: `pixels` rank-2 FP32 vectors of K back to back ([1, pixels * K]), converted
    /// to INT8 with (inv, off) into `dst` in the layout a linear layer over `pixels` reads.
    pub fn input_pixels(&mut self, k: usize, pixels: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        if pixels == 1 {
            return self.input_flat(k, inv, off, dst);
        }
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the input conversion must come first, once".into()));
        }
        if !dst.int8 || dst.ch != k * pixels || !k.is_multiple_of(LANES) {
            return Err(TargetError::Invalid(format!("input of {pixels} x {k} channels into {dst:?}")));
        }
        let (kc, px, k32) = ((k / LANES) as u32, pixels as u32, k as u32);
        let layer = self.next_layer();
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, 0x60_0088); // OPAQUE conversion flags
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
        c.set_f32(17, inv);
        c.set_f32(18, off);
        c.set(83, 0x81); // OPAQUE
        c.set_halves(85, 4 * kc * px, 4);
        c.set_halves(86, 4 * kc, px);
        c.set(87, 0x4_0000);
        c.set(92, 0x8001_0004); // OPAQUE
        c.set_halves(94, k32, k32);
        c.set_halves(95, px, 1);
        c.set(96, px);
        c.set_halves(97, k32, px);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(113, 0x2000_0000);
        c.set(116, kc * px);
        c.set(118, 0x1E00); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, m1a::DMA, 4 * kc * px); // FP32 input, 64-byte units
        c.set(135, 4 * kc * px);
        c.set(137, 4 * kc * px);
        c.set(138, sram(0));
        Self::second_block(&mut c, kc * px);
        c.set(205, NONE4); // no PE1 banks
        self.push(c, layer);
        let mut st = Command::default();
        st.set(0, CLS_STORE_INPUT);
        st.set_halves(94, k32, 0);
        st.set(120, NONE4);
        st.set(125, 2);
        store(&mut st, 139, kc * px, dst.at, sram(1));
        st.set(205, NONE4);
        self.push(st, layer);
        self.input = Some((k * pixels, k * pixels * 4));
        Ok(())
    }

    /// y = S (W x) + b over `pixels` input vectors stored back to back in `x` (INT8), written to
    /// `out` as `pixels` FP32 rows of N. q is N x K row-major.
    pub fn linear(&mut self, x: Tensor, pixels: usize, q: &[i8], s: &[f32], b: &[f32], out: Tensor) -> Result<(), TargetError> {
        if !x.int8 || out.int8 || !x.ch.is_multiple_of(pixels) || !out.ch.is_multiple_of(pixels) {
            return Err(TargetError::Invalid(format!("linear from {x:?} to {out:?} over {pixels} pixels")));
        }
        let (k, n) = (x.ch / pixels, out.ch / pixels);
        let base = units(self.weight.len());
        let nq = m1a::ceil_div(n, 16) * 16;
        let layer = self.next_layer();
        let place = Placement {
            layer: Some(layer),
            dram_in: Some(x.at),
            dram_out: Some(out.at),
            weights: Some((base, base + (nq / 16) as u32, base + units(8 * nq))),
        };
        let p = m1a::plan_placed(LinearSpec { k, n, flat_input: false }, pixels, place)?;
        self.weight.extend(m1a::pack_weights(&p, q, s, b)?);
        for c in m1a::tile_commands(&p, self.cmds.len()) {
            self.cmds.push(c);
        }
        Ok(())
    }

    fn check_f32(ts: &[&Tensor], ch: usize) -> Result<(), TargetError> {
        if ts.iter().any(|t| t.int8 || t.ch != ch) {
            return Err(TargetError::Invalid(format!("elementwise operands {ts:?} must be FP32 of {ch} channels")));
        }
        if units(4 * ch) > m1a::BANK_UNITS {
            return unsupported(format!("elementwise commands over {ch} channels (one SRAM bank per operand)"));
        }
        Ok(())
    }

    /// Words shared by the elementwise, quantizer and dequantizer commands.
    fn common(c: &mut Command) {
        c.set(92, 0x8001_0004); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(125, 1);
        c.set(205, NONE4);
    }

    /// Second-block words of the elementwise and quantizer commands (OPAQUE).
    fn second_block(c: &mut Command, last: u32) {
        for (w, v) in [
            (168, 1),
            (170, 0x1_0001),
            (171, 1),
            (172, 1),
            (173, 0x1_0000),
            (177, 0x1_0004),
            (187, 0x41_0000),
            (198, 0x4000_0001),
            (200, 1),
        ] {
            c.set(w, v);
        }
        c.set(201, last);
        c.set(210, 1);
    }

    /// Operand loads: the first operand into bank 0 (unary) or bank 2 (binary), the second into bank 0.
    fn loads(c: &mut Command, a: &Tensor, b: Option<&Tensor>) {
        let u = a.units();
        if let Some(b) = b {
            c.set_halves(126, DMA_SECOND, u);
            c.set(127, u);
            c.set(128, b.at);
            c.set(129, sram(0));
        }
        c.set_halves(134, DMA_INT8_IN, u);
        c.set(135, u);
        c.set(136, a.at);
        c.set(137, u);
        c.set(138, sram(if b.is_some() { 2 } else { 0 }));
        let first = if b.is_some() { 2 } else { NO_EVENT };
        c.set_bytes(120, [0, NO_EVENT, 1, first]);
    }

    fn store_after(&mut self, out: &Tensor, layer: u32, int8: bool) {
        self.store_strided(out, out.ch, layer, int8, None);
    }

    /// Store of `ch` values from SRAM bank 1; with `plane = (i, n)` the 64-value groups go to
    /// plane i of n planes interleaved every 64 values in `out` (one unit each, n units apart).
    fn store_strided(&mut self, out: &Tensor, ch: usize, layer: u32, int8: bool, plane: Option<(usize, usize)>) {
        let mut c = Command::default();
        c.set(0, if int8 { CLS_STORE_INPUT } else { CLS_STORE });
        c.set_halves(94, ch as u32, 0);
        c.set(120, NONE4);
        c.set(125, 2);
        match plane {
            None => store(&mut c, 139, out.units(), out.at, sram(1)),
            Some((i, n)) => {
                c.set_halves(139, 0x4000 | (ch / LANES) as u32, 1);
                c.set(140, n as u32);
                c.set(141, out.at + i as u32);
                c.set(142, 1);
                c.set(143, sram(1));
            }
        }
        c.set(205, NONE4);
        self.push(c, layer);
    }

    /// FP32 elementwise command (w13 op flags, scales w17 / w21) plus its store.
    fn elementwise(&mut self, flags: u32, a: &Tensor, b: Option<&Tensor>, s: f32, pwl: Option<&Pwl>, out: &Tensor) {
        let u = a.units();
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, flags);
        c.set_f32(17, s);
        if let Some(p) = pwl {
            p.write(&mut c);
        }
        c.set(83, 1);
        c.set_halves(85, u, u);
        c.set_halves(86, u, 1);
        if b.is_some() {
            c.set_f32(21, 1.0);
            c.set(87, 1);
            c.set_halves(88, u, u);
            c.set(89, 0x1_0000);
        }
        Self::common(&mut c);
        c.set_halves(94, LANES as u32, 0);
        c.set(113, 0x2000_0000 | u);
        c.set(114, u);
        c.set(115, 1);
        c.set(116, u);
        c.set(118, 4); // OPAQUE
        Self::loads(&mut c, a, b);
        Self::second_block(&mut c, u);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_after(out, layer, false);
    }

    /// The graph input: a rank-2 [1, K] FP32 vector kept in FP32 as out = s * x, read by an
    /// elementwise command straight from the INPUT region (no INT8 conversion).
    pub fn input_scaled(&mut self, k: usize, s: f32, out: Tensor) -> Result<(), TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the graph input must come first, once".into()));
        }
        Self::check_f32(&[&out], k)?;
        let x = Tensor { at: 0, ch: k, int8: false };
        self.elementwise(0x80, &x, None, s, None, &out);
        // the first operand load reads the INPUT region (descriptor class 0x4001, as the input conversion)
        let c = &mut self.cmds[0];
        c.set_halves(134, m1a::DMA, x.units());
        self.input = Some((k, 4 * k));
        Ok(())
    }

    /// out = s * a (FP32).
    pub fn scale(&mut self, a: Tensor, s: f32, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        self.elementwise(0x80, &a, None, s, None, &out);
        Ok(())
    }

    /// out = a op b (FP32).
    pub fn binary(&mut self, op: Binary, a: Tensor, b: Tensor, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &b, &out], a.ch)?;
        self.elementwise(op.bits() | 0x80, &a, Some(&b), 1.0, None, &out);
        Ok(())
    }

    /// out = pwl(a) (FP32).
    pub fn act(&mut self, a: Tensor, pwl: &Pwl, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        pwl.check()?;
        self.elementwise(0x1080, &a, None, 1.0, Some(pwl), &out);
        Ok(())
    }

    /// INT8 quantizer from FP32 DRAM operands: q = clamp(round(f(a, b) + off)) with f a binary
    /// operation or an activation table, then its store.
    fn quantizer(
        &mut self,
        flags: u32,
        a: &Tensor,
        b: Option<&Tensor>,
        off: f32,
        pwl: Option<&Pwl>,
        (out, plane): (&Tensor, Option<(usize, usize)>),
    ) {
        let q = units(a.ch);
        let (u, ch) = (a.units(), a.ch as u32);
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, flags);
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
        c.set_f32(17, 1.0);
        if let Some(p) = pwl {
            p.write(&mut c);
        }
        c.set(83, 0x41);
        c.set_halves(85, u, 4);
        c.set_halves(86, u, 1);
        if b.is_some() {
            c.set_f32(19, off);
            c.set_f32(21, 1.0);
            c.set(87, 0x4_0001);
            c.set_halves(88, 4, u);
            c.set(89, 0x1_0004);
        } else {
            c.set(87, 0x4_0000);
        }
        Self::common(&mut c);
        c.set_halves(94, ch, ch);
        c.set(95, 0x1_0001); // OPAQUE (1 x 1 spatial)
        c.set(96, 1);
        c.set_halves(97, ch, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(113, 0x2000_0000);
        c.set(116, q);
        c.set(118, 0x1E00); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        Self::loads(&mut c, a, b);
        Self::second_block(&mut c, q);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_strided(out, a.ch, layer, true, plane);
    }

    /// `out` takes the quantizer's result: the same channel count, or `n` interleaved planes.
    fn check_q(a: &[&Tensor], out: &Tensor, plane: Option<(usize, usize)>) -> Result<(), TargetError> {
        let ch = a[0].ch;
        Self::check_f32(a, ch)?;
        let want = plane.map_or(ch, |(i, n)| if i < n { n * ch } else { 0 });
        if !out.int8 || out.ch != want {
            return Err(TargetError::Invalid(format!("quantizer output {out:?} must be INT8 of {want} channels")));
        }
        Ok(())
    }

    /// out = clamp(round(a op b + off)) as INT8.
    pub fn quant_binary(&mut self, op: Binary, a: Tensor, b: Tensor, off: f32, out: Tensor) -> Result<(), TargetError> {
        self.quant_binary_plane(op, a, b, off, out, None)
    }

    /// As [`Self::quant_binary`], into plane i of n planes interleaved every 64 channels of `out`
    /// (the input layout of a linear layer over n pixels) when `plane` is `Some((i, n))`.
    pub fn quant_binary_plane(
        &mut self,
        op: Binary,
        a: Tensor,
        b: Tensor,
        off: f32,
        out: Tensor,
        plane: Option<(usize, usize)>,
    ) -> Result<(), TargetError> {
        Self::check_q(&[&a, &b], &out, plane)?;
        self.quantizer(0x60_0088 | op.bits(), &a, Some(&b), off, None, (&out, plane));
        Ok(())
    }

    /// out = clamp(round(pwl(a))) as INT8, optionally into plane i of n interleaved planes.
    pub fn quant_act(&mut self, a: Tensor, pwl: &Pwl, out: Tensor, plane: Option<(usize, usize)>) -> Result<(), TargetError> {
        Self::check_q(&[&a], &out, plane)?;
        pwl.check()?;
        self.quantizer(0x60_1088, &a, None, 0.0, Some(pwl), (&out, plane));
        Ok(())
    }

    /// out = s * a + off (INT8 to FP32).
    pub fn dequant(&mut self, a: Tensor, s: f32, off: f32, out: Tensor) -> Result<(), TargetError> {
        if !a.int8 || out.int8 || a.ch != out.ch {
            return Err(TargetError::Invalid(format!("dequantize {a:?} into {out:?}")));
        }
        Self::check_f32(&[&out], out.ch)?;
        let (q, u, ch) = (a.units(), out.units(), a.ch as u32);
        let mut c = Command::default();
        c.set(0, CLS_LINEAR);
        c.set(1, 0x2080_2000); // OPAQUE (no weights)
        c.set(13, 0x80);
        c.set_f32(17, s);
        c.set_f32(18, off);
        c.set(83, 0x40);
        c.set_halves(85, q, 0);
        c.set(92, 0x8001_0004); // OPAQUE
        c.set_halves(94, ch, ch);
        c.set(95, 0x1_0001); // OPAQUE (1 x 1 spatial)
        c.set(96, 1);
        c.set_halves(97, ch, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(113, 0x4000_0004);
        c.set(114, u);
        c.set(115, 4);
        c.set_halves(116, 4, u);
        c.set(118, 0x1E04); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, DMA_INT8_IN, q);
        c.set(135, q);
        c.set(136, a.at);
        c.set(137, q);
        c.set(138, sram(0));
        c.set(177, 0x8001_0000); // OPAQUE idle-PE marker
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_after(&out, layer, false);
        Ok(())
    }

    /// The finished graph: commands sealed, memory regions sized, a rank-2 input and output.
    pub fn finish(mut self) -> Result<NpuGraph, TargetError> {
        let (k, input_bytes) = self.input.ok_or_else(|| TargetError::Invalid("graph without an input conversion".into()))?;
        for c in &mut self.cmds {
            c.seal();
        }
        let rmap = encode(&mut self.cmds, false);
        let out = self.output;
        let memory = vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: self.weight.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: self.top as usize * m1a::UNIT },
            MemRegion { name: "TEMP", size: 0 },
        ];
        Ok(NpuGraph {
            commands: self.cmds.len(),
            layers: self.layer as usize,
            input: TensorLayout {
                shape_encoded: vec![1, k],
                align_unit: 64,
                transpose: None,
                size: input_bytes,
                name_encoded: "%arg0",
                region: "INPUT",
            },
            output: TensorLayout {
                shape_encoded: vec![1, out.ch],
                align_unit: 64,
                transpose: None,
                size: 4 * out.ch,
                name_encoded: "%out",
                region: "OUTPUT",
            },
            rmap,
            weight: self.weight,
            memory,
            own_lowering: Some("graph built by dxcc's graph builder"),
        })
    }
}

/// A gated feed-forward block y = W2 (SiLU(W1 x) * (W3 x)) with two-plane INT8 inputs to both
/// linear layers. The host passes [x_hi, k * r] (r = x - x_hi, x_hi on the grid of 1 / inv_x);
/// the device splits the down-projection input the same way:
///
/// ```text
/// [x_hi | k r] --convert(inv_x)--> INT8 planes --W13, 2 px--> [g u]_hi, [g u]_lo
/// gu = hi + lo / k;  sg = silu(g);  p = sg * u          (u rows carry inv_p, so p is in steps)
/// q_hi = round(sg * u);  d = -q_hi;  q_lo = round(k (p + d))
/// [q_hi | q_lo] --W2, 2 px--> y_hi, y_lo;  y = y_hi + y_lo / k
/// ```
pub struct TwoPlaneFfn<'a> {
    /// model width (gate/up input, down output) and FFN width
    pub d: usize,
    pub f: usize,
    pub k: f32,
    pub inv_x: f32,
    /// [2f x d]: gate rows, then up rows; per-row scales (up rows already multiplied by inv_p)
    pub q13: &'a [i8],
    pub s13: &'a [f32],
    /// [d x f] and per-row scales (with 1 / inv_p)
    pub q2: &'a [i8],
    pub s2: &'a [f32],
    pub silu: &'a Pwl,
    /// Split x into its two planes on the device (graph input [1, d]); otherwise the host passes
    /// [x_hi, k r] ([1, 2d]).
    pub device_split: bool,
}

/// Where [`two_plane_ffn_until`] stops: the graph then outputs that intermediate as FP32 (for
/// checks on the device). `Planes` outputs the two INT8 planes of the down-projection input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FfnStage {
    XPlanes,
    GateUp,
    Combined,
    Silu,
    Product,
    Planes,
    Down,
    Out,
}

pub fn two_plane_ffn(m: &TwoPlaneFfn) -> Result<NpuGraph, TargetError> {
    two_plane_ffn_until(m, FfnStage::Out)
}

pub fn two_plane_ffn_until(m: &TwoPlaneFfn, stop: FfnStage) -> Result<NpuGraph, TargetError> {
    use FfnStage::*;
    let (d, f) = (m.d, m.f);
    if m.q13.len() != 2 * f * d || m.s13.len() != 2 * f || m.q2.len() != d * f || m.s2.len() != d {
        return Err(TargetError::Invalid(format!("two-plane FFN tensors do not match d={d}, f={f}")));
    }
    let out_ch = match stop {
        XPlanes => 2 * d,
        GateUp => 4 * f,
        Combined | Planes => 2 * f,
        Silu | Product => f,
        Down => 2 * d,
        Out => d,
    };
    let mut g = GraphBuilder::new(out_ch);
    // the stage's result goes to the graph output, earlier ones to fresh tensors
    let dst = |g: &mut GraphBuilder, s: FfnStage, ch: usize| if s == stop { Ok(g.output()) } else { g.alloc_f32(ch) };
    let xin = g.alloc_i8(2 * d)?;
    if m.device_split {
        // xs = inv_x x; q_hi = round(xs); q_lo = round(k (xs - q_hi)), interleaved every 64 channels
        let xs = g.alloc_f32(d)?;
        g.input_scaled(d, m.inv_x, xs)?;
        g.quant_act(xs, &Pwl::linear(1.0), xin, Some((0, 2)))?;
        let xh = g.alloc_i8(d)?;
        g.quant_act(xs, &Pwl::linear(1.0), xh, None)?;
        let dx = g.alloc_f32(d)?;
        g.dequant(xh, -1.0, 0.0, dx)?;
        let rx = g.alloc_f32(d)?;
        g.binary(Binary::Add, xs, dx, rx)?;
        g.quant_act(rx, &Pwl::linear(m.k), xin, Some((1, 2)))?;
        if stop == XPlanes {
            let out = g.output();
            g.dequant(xin, 1.0, 0.0, out)?;
            return g.finish();
        }
    } else {
        g.input_pixels(d, 2, m.inv_x, 0.0, xin)?;
    }
    let gu2 = dst(&mut g, GateUp, 4 * f)?;
    g.linear(xin, 2, m.q13, m.s13, &vec![0.0; 2 * f], gu2)?;
    if stop == GateUp {
        return g.finish();
    }
    let lo = g.alloc_f32(2 * f)?;
    g.scale(gu2.row(1, 2), 1.0 / m.k, lo)?;
    let gu = dst(&mut g, Combined, 2 * f)?;
    g.binary(Binary::Add, gu2.row(0, 2), lo, gu)?;
    if stop == Combined {
        return g.finish();
    }
    let (gate, up) = (gu.slice(0, f), gu.slice(f, f));
    let sg = dst(&mut g, Silu, f)?;
    g.act(gate, m.silu, sg)?;
    if stop == Silu {
        return g.finish();
    }
    let p = dst(&mut g, Product, f)?;
    g.binary(Binary::Mul, sg, up, p)?;
    if stop == Product {
        return g.finish();
    }
    // the down projection reads its two planes interleaved every 64 channels
    let planes = g.alloc_i8(2 * f)?;
    g.quant_binary_plane(Binary::Mul, sg, up, 0.0, planes, Some((0, 2)))?;
    let hi = g.alloc_i8(f)?;
    g.quant_binary(Binary::Mul, sg, up, 0.0, hi)?;
    let dq = g.alloc_f32(f)?;
    g.dequant(hi, -1.0, 0.0, dq)?;
    let r = g.alloc_f32(f)?;
    g.binary(Binary::Add, p, dq, r)?;
    g.quant_act(r, &Pwl::linear(m.k), planes, Some((1, 2)))?;
    if stop == Planes {
        let out = g.output();
        g.dequant(planes, 1.0, 0.0, out)?;
        return g.finish();
    }
    let y2 = dst(&mut g, Down, 2 * d)?;
    g.linear(planes, 2, m.q2, m.s2, &vec![0.0; d], y2)?;
    if stop == Down {
        return g.finish();
    }
    let ylo = g.alloc_f32(d)?;
    g.scale(y2.row(1, 2), 1.0 / m.k, ylo)?;
    let out = g.output();
    g.binary(Binary::Add, y2.row(0, 2), ylo, out)?;
    g.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a::{plan_placed, tile_commands};

    /// Nonzero words of command `c` must equal `want` (other words zero), checksum aside.
    fn words(c: &Command, want: &[(usize, u32)]) {
        for (i, v) in c.nonzero() {
            if i == 237 || (24..=70).contains(&i) {
                continue;
            }
            let w = want.iter().find(|(j, _)| *j == i).map(|(_, v)| *v);
            assert_eq!(Some(v), w, "word {i}: {v:#x}");
        }
        for (i, v) in want {
            assert_eq!(c.get(*i), *v, "word {i}");
        }
    }

    #[test]
    fn elementwise_words_match_reference_compiles() {
        // 7680 FP32 channels (480 units): our LFM3-size reference graph, unary scale by 1/256 of
        // the tensor at 0xA20 into 0, then an add of 0x840 and 0 into 0x3C0.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0xA20, ch: 7680, int8: false };
        let o = Tensor { at: 0, ch: 7680, int8: false };
        g.scale(a, 1.0 / 256.0, o).unwrap();
        let common = [
            (0, 0x2020),
            (1, 0x4040_2000),
            (83, 1),
            (85, 0x1E0_01E0),
            (86, 0x1E0_0001),
            (92, 0x8001_0004),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_01E0),
            (114, 0x1E0),
            (115, 1),
            (116, 0x1E0),
            (118, 4),
            (125, 1),
            (134, 0xC001_01E0),
            (135, 0x1E0),
            (137, 0x1E0),
            (168, 1),
            (170, 0x1_0001),
            (171, 1),
            (172, 1),
            (173, 0x1_0000),
            (177, 0x1_0004),
            (187, 0x41_0000),
            (198, 0x4000_0001),
            (200, 1),
            (201, 0x1E0),
            (205, NONE4),
            (210, 1),
        ];
        let mut w: Vec<(usize, u32)> = common.to_vec();
        w.extend([(13, 0x80), (17, 0x3B80_0000), (120, 0x3F01_3F00), (136, 0xA20), (138, 0x400_0000)]);
        words(&g.cmds[0], &w);
        words(
            &g.cmds[1],
            &[
                (0, 0x2000),
                (2, 1),
                (94, 0x1E00_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_01E0),
                (140, 0x1E0),
                (142, 0x1E0),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
        let b = Tensor { at: 0x840, ch: 7680, int8: false };
        let o2 = Tensor { at: 0x3C0, ch: 7680, int8: false };
        g.binary(Binary::Add, o, b, o2).unwrap();
        let mut w: Vec<(usize, u32)> = common.to_vec();
        w.extend([
            (2, 0x1_0002),
            (13, 0x6080),
            (17, 0x3F80_0000),
            (21, 0x3F80_0000),
            (87, 1),
            (88, 0x1E0_01E0),
            (89, 0x1_0000),
            (120, 0x0201_3F00),
            (126, 0x0301_01E0),
            (127, 0x1E0),
            (128, 0x840),
            (129, 0x400_0000),
            (138, 0x400_1000),
        ]);
        words(&g.cmds[2], &w);
    }

    #[test]
    fn quantizer_words_match_reference_compiles() {
        // 7680 channels: binary multiply of 0x1E0 (second operand) and 0 into INT8 at 0x3C0.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0, ch: 7680, int8: false };
        let b = Tensor { at: 0x1E0, ch: 7680, int8: false };
        let o = Tensor { at: 0x3C0, ch: 7680, int8: true };
        g.quant_binary(Binary::Mul, a, b, 11.106_689, o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, 0x60_A088),
                (14, 0x7F),
                (15, 0xFFFF_FF80),
                (17, 0x3F80_0000),
                (19, 0x4131_B500),
                (21, 0x3F80_0000),
                (83, 0x41),
                (85, 0x1E0_0004),
                (86, 0x1E0_0001),
                (87, 0x4_0001),
                (88, 0x4_01E0),
                (89, 0x1_0004),
                (92, 0x8001_0004),
                (94, 0x1E00_1E00),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x1E00_0001),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, 0x78),
                (118, 0x1E00),
                (119, 0x4000_0001),
                (120, 0x0201_3F00),
                (125, 1),
                (126, 0x0301_01E0),
                (127, 0x1E0),
                (128, 0x1E0),
                (129, 0x400_0000),
                (134, 0xC001_01E0),
                (135, 0x1E0),
                (137, 0x1E0),
                (138, 0x400_1000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x78),
                (205, NONE4),
                (210, 1),
            ],
        );
        words(
            &g.cmds[1],
            &[
                (0, 0x800),
                (2, 1),
                (94, 0x1E00_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_0078),
                (140, 0x78),
                (141, 0x3C0),
                (142, 0x78),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn two_pixel_input_words_match_reference_compiles() {
        // [1, 2048, 1, 2] input: FP32 conversion and the INT8 store at 0x780.
        let mut g = GraphBuilder::new(30720);
        let dst = Tensor { at: 0x780, ch: 4096, int8: true };
        g.input_pixels(2048, 2, f32::from_bits(0x42FE_FF00), f32::from_bits(0xBF00_7F00), dst).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, 0x60_0088),
                (14, 0x7F),
                (15, 0xFFFF_FF80),
                (17, 0x42FE_FF00),
                (18, 0xBF00_7F00),
                (83, 0x81),
                (85, 0x100_0004),
                (86, 0x80_0002),
                (87, 0x4_0000),
                (92, 0x8001_0004),
                (94, 0x800_0800),
                (95, 0x2_0001),
                (96, 2),
                (97, 0x800_0002),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, 0x40),
                (118, 0x1E00),
                (119, 0x4000_0001),
                (120, 0x3F01_3F00),
                (125, 1),
                (134, 0x4001_0100),
                (135, 0x100),
                (137, 0x100),
                (138, 0x400_0000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x40),
                (205, NONE4),
                (210, 1),
            ],
        );
        words(
            &g.cmds[1],
            &[
                (0, 0x800),
                (2, 1),
                (94, 0x800_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_0040),
                (140, 0x40),
                (141, 0x780),
                (142, 0x40),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn interleaved_plane_store_matches_reference_compiles() {
        // A store of 2048 INT8 values as plane 1 of 2 (the row-interleaved input store of our
        // [1, 2048, 2, 1] reference, PE1 half).
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0x10, ch: 2048, int8: false };
        let planes = Tensor { at: 0, ch: 4096, int8: true };
        g.quant_act(a, &Pwl::linear(1.0), planes, Some((1, 2))).unwrap();
        let st = &g.cmds[1];
        for (i, v) in [(139, 0x4020_0001), (140, 2), (141, 1), (142, 1), (143, 0x400_0800)] {
            assert_eq!(st.get(i), v, "word {i}");
        }
    }

    #[test]
    fn every_command_names_its_banks() {
        // Words 120 and 205 hold each PE's SRAM banks; an unused PE must say so (0x3F bytes), or
        // the device waits on it.
        let (d, f) = (128, 256);
        let (q13, q2) = (vec![1i8; 2 * f * d], vec![1i8; d * f]);
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            silu: &silu,
            device_split: false,
        };
        let g = two_plane_ffn(&m).unwrap();
        for (i, c) in dxcc_command::decode(&g.rmap).unwrap().iter().enumerate() {
            assert_ne!(c.get(120), 0, "command {i}: word 120");
            assert_ne!(c.get(205), 0, "command {i}: word 205");
        }
    }

    #[test]
    fn dequantizer_words_match_reference_compiles() {
        // 2048 channels: INT8 at 0x80 to FP32 at 0x120.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0x80, ch: 2048, int8: true };
        let o = Tensor { at: 0x120, ch: 2048, int8: false };
        g.dequant(a, f32::from_bits(0x3C00_8100), f32::from_bits(0x3B81_0100), o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x2008),
                (1, 0x2080_2000),
                (13, 0x80),
                (17, 0x3C00_8100),
                (18, 0x3B81_0100),
                (83, 0x40),
                (85, 0x20_0000),
                (92, 0x8001_0004),
                (94, 0x800_0800),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x800_0001),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x4000_0004),
                (114, 0x80),
                (115, 4),
                (116, 0x4_0080),
                (118, 0x1E04),
                (119, 0x4000_0001),
                (120, 0x3F01_3F00),
                (125, 1),
                (134, 0xC001_0020),
                (135, 0x20),
                (136, 0x80),
                (137, 0x20),
                (138, 0x400_0000),
                (177, 0x8001_0000),
                (179, 0x40_0000),
                (187, 0x41_0000),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn two_pixel_linear_words_match_reference_compiles() {
        // K = 7680, N = 2048 over two pixels (single-buffered): INT8 input at 0x100, output at 0,
        // weights after 0x80 units of scales and biases.
        let place = Placement { layer: Some(3), dram_in: Some(0x100), dram_out: Some(0), weights: None };
        let p = plan_placed(LinearSpec { k: 7680, n: 2048, flat_input: false }, 2, place).unwrap();
        let cmds = tile_commands(&p, 2);
        assert_eq!(cmds.len(), 32);
        let (c, s) = (&cmds[0], &cmds[1]);
        for (i, v) in [
            (2, 0x3_0002),
            (83, 0x80),
            (92, 0x8102_0100),
            (93, 0x800_0000),
            (95, 0x1_0002),
            (96, 2),
            (119, 0x2000_0001),
            (131, 0x1E00_1E00),
            (132, 0x100),
            (134, 0xC001_00F0),
            (135, 0xF0),
            (136, 0x100),
            (137, 0xF0),
            (217, 0x1E100),
        ] {
            assert_eq!(c.get(i), v, "tile word {i}");
        }
        for (i, v) in [
            (139, 0x4002_0004),
            (140, 0x80),
            (141, 0),
            (142, 4),
            (143, 0x400_0800),
            (224, 0x4002_0004),
            (225, 0x80),
            (226, 0x40),
            (227, 4),
            (228, 0x400_3000),
        ] {
            assert_eq!(s.get(i), v, "store word {i}");
        }
        // K = 2048, N = 15360, double-buffered: the second tile stores the first tile's two rows.
        let place = Placement { layer: Some(3), dram_in: Some(0x780), dram_out: Some(0), weights: None };
        let p = plan_placed(LinearSpec { k: 2048, n: 15360, flat_input: false }, 2, place).unwrap();
        let cmds = tile_commands(&p, 2);
        assert_eq!(cmds.len(), 41);
        for (i, v) in [(139, 0x4002_000C), (140, 0x3C0), (141, 0), (142, 0xC), (224, 0x4002_000C), (225, 0x3C0), (226, 0x1E0)] {
            assert_eq!(cmds[1].get(i), v, "tile 1 word {i}");
        }
    }

    #[test]
    fn two_plane_ffn_builds() {
        let (d, f) = (128, 256);
        let q13 = vec![1i8; 2 * f * d];
        let q2 = vec![1i8; d * f];
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            silu: &silu,
            device_split: false,
        };
        let g = two_plane_ffn(&m).unwrap();
        assert_eq!(g.rmap.len(), g.commands * 960);
        assert_eq!(g.input.size, 4 * 2 * d);
        assert!(two_plane_ffn(&TwoPlaneFfn { d: 100, ..m }).is_err());
    }
}
