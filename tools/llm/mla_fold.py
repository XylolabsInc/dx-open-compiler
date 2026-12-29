#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ling-3.0 MLA with W_UK folded into q_b and W_UV folded into dense, checked in dxcc-sim.

The publisher's MLA layer (inclusionAI/Ling-3.0-tiny, bailing_hybrid) expands every cached latent c
into k_nope = W_UK c and v = W_UV c per head, both from kv_b_proj. A decoder can cache c alone:
q_nope . (W_UK c) = (W_UK^T q_nope) . c, and dense(concat_h W_UV_h p c) = sum_h (dense_h W_UV_h) p c.
Folding both into the NPU projections gives

    q_b'    [heads (kv_rank + rope), q_rank]   per head W_UK_h^T q_b_nope_h, then q_b_rope_h
    dense'  [hidden, heads kv_rank]            per head dense_h W_UV_h

and leaves the host the latent attention alone: scores (q_lat . c + q_rope . k_rope) / sqrt(nope +
rope), softmax, ctx = sum p c, times the head's sigmoid gate.

`check` runs one MLA layer on token embeddings through the layer's input RMSNorm (a calibration text
for the graphs, a different test text for the numbers) and reports, against the publisher's
non-absorbed math in float64:

- the three layouts in float32 with no quantization: unfolded (host W_UK and W_UV), W_UK folded,
  both folded;
- the same three with q_b, q_b', dense and dense' compiled by `dxcc compile --plus` and run by
  `dxcc sim` (one INT8 input plane, per-token gain on the host), and each graph's own error against
  float32 math on its input.

`dxcc sim` decodes single-pass graphs only, so dense' (K = heads * kv_rank = 8192) is compiled here
without `--k-split`; on the device a K above 6144 would be split inside the graph. The inputs are
embeddings, not the hidden states the layer sees in the model, as in moe_experts.py.

    mla_fold.py check --ckpt DIR --layer 3 --dxcc BIN --out DIR [--bits 6] [--method rtn] [--json FILE]

Tokenizing calibration text needs the Python package tokenizers<1: 1.0.0 has no Tokenizer.encode.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

CALIB_TEXT = (
    "The library opens at nine in the morning and closes at eight in the evening. Visitors can borrow up to "
    "ten books at a time, renew them online, and reserve rooms for group study. def fibonacci(n):\n    a, b = 0, 1\n"
    "    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    "서울의 겨울은 춥고 건조하며, 봄에는 미세먼지가 자주 발생한다. 지하철은 새벽 다섯 시 반부터 운행한다. "
    "The derivative of x squared is two x, and the integral of one over x is the natural logarithm of x. "
    "<|role_start|>user<|role_end|>Can you explain how photosynthesis works in simple terms? "
    "Plants use sunlight, water and carbon dioxide to make glucose and release oxygen."
)
TEST_TEXT = (
    "A robot in the reading room helps visitors find books on quantum mechanics and cooking, then answers "
    "questions about opening hours, printing costs and where the children's section is."
)
NAMES = ("q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "g_proj",
         "dense")


class Ckpt:
    def __init__(self, path):
        from safetensors import safe_open

        self.path = Path(path)
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self._open, self._handles = safe_open, {}

    def get(self, name):
        f = self.map[name]
        if f not in self._handles:
            self._handles[f] = self._open(str(self.path / f), framework="pt")
        return self._handles[f].get_tensor(name).double()

    def tokens(self, text):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        if hasattr(tok, "compile"):  # tokenizers 1.0 encodes only after compile()
            tok = tok.compile()
        return tok.encode(text).ids


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_cos_sin(t, dim, theta):
    """The publisher's default rotary tables, computed in float32 as its code does."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    fr = torch.arange(t).float()[:, None] * inv[None]
    emb = torch.cat([fr, fr], -1)
    return emb.cos().double(), emb.sin().double()


def rope_interleave(x, cos, sin):
    s = x.shape
    x = x.reshape(*s[:-1], s[-1] // 2, 2).transpose(-1, -2).reshape(s)
    h = s[-1] // 2
    return x * cos.to(x.dtype) + torch.cat([-x[..., h:], x[..., :h]], -1) * sin.to(x.dtype)


class Layer:
    def __init__(self, ck, i):
        c = ck.cfg
        self.h, self.qr, self.r = c["num_attention_heads"], c["q_lora_rank"], c["kv_lora_rank"]
        self.nope, self.rope, self.vd = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        self.theta, self.eps = float(c["rope_theta"]), c["rms_norm_eps"]
        a = f"model.layers.{i}.attention."
        self.w = {n: ck.get(a + n + ".weight") for n in NAMES}
        self.in_norm = ck.get(f"model.layers.{i}.input_layernorm.weight")
        h, nope, r = self.h, self.nope, self.r
        kvb = self.w["kv_b_proj"].view(h, nope + self.vd, r)
        self.uk, self.uv = kvb[:, :nope], kvb[:, nope:]  # [H, nope, r], [H, v, r]
        qb = self.w["q_b_proj"].view(h, nope + self.rope, self.qr)
        q_lat = self.uk.transpose(1, 2) @ qb[:, :nope]  # [H, r, q_rank]
        self.q_b_fold = torch.cat([q_lat, qb[:, nope:]], 1).reshape(h * (r + self.rope), self.qr)
        dense = self.w["dense"].view(-1, h, self.vd)
        self.dense_fold = torch.einsum("ohv,hvr->ohr", dense, self.uv).reshape(-1, h * r)

    def inputs(self, ck, text):
        emb = ck.get("model.word_embeddings.weight")[ck.tokens(text)]
        return rms(emb, self.in_norm, self.eps)

    def reference(self, x):
        """The publisher's non-absorbed layer (float64): k_nope and v from kv_b for every position."""
        w, h, t, qk = self.w, self.h, x.shape[0], self.nope + self.rope
        q = (rms(x @ w["q_a_proj"].T, w["q_a_layernorm"], self.eps) @ w["q_b_proj"].T).view(t, h, qk).transpose(0, 1)
        ckv = x @ w["kv_a_proj_with_mqa"].T
        c = rms(ckv[:, : self.r], w["kv_a_layernorm"], self.eps)
        cos, sin = rope_cos_sin(t, self.rope, self.theta)
        kr = rope_interleave(ckv[:, self.r :], cos, sin)
        kv = (c @ w["kv_b_proj"].T).view(t, h, self.nope + self.vd).transpose(0, 1)
        k = torch.cat([kv[..., : self.nope], kr[None].expand(h, t, self.rope)], -1)
        qf = torch.cat([q[..., : self.nope], rope_interleave(q[..., self.nope :], cos, sin)], -1)
        att = self.softmax(qf @ k.transpose(-1, -2) * qk**-0.5)
        o = (att @ kv[..., self.nope :]).transpose(0, 1) * torch.sigmoid(x @ w["g_proj"].T)[..., None]
        return o.reshape(t, -1) @ w["dense"].T

    @staticmethod
    def softmax(s):
        t = s.shape[-1]
        mask = torch.ones(t, t, dtype=torch.bool).tril()
        return s.masked_fill(~mask, float("-inf")).softmax(-1)

    def stage1(self, x, dt):
        """The first NPU call (q_a | kv_a | g, here in dt) and the host's norms and RoPE key."""
        w = {n: v.to(dt) for n, v in self.w.items()}
        x = x.to(dt)
        ckv = x @ w["kv_a_proj_with_mqa"].T
        q_in = rms(x @ w["q_a_proj"].T, w["q_a_layernorm"], self.eps)
        c = rms(ckv[:, : self.r], w["kv_a_layernorm"], self.eps)
        cos, sin = rope_cos_sin(x.shape[0], self.rope, self.theta)
        return q_in, c, rope_interleave(ckv[:, self.r :], cos, sin), torch.sigmoid(x @ w["g_proj"].T), cos, sin

    def attend(self, q_lat, q_pe, c, kr, cos, sin):
        """Latent attention: q_lat [T, H, r], q_pe [T, H, rope] -> ctx [T, H, r]."""
        q_rot = rope_interleave(q_pe.transpose(0, 1), cos, sin)
        s = (q_lat.transpose(0, 1) @ c.T + q_rot @ kr.T) * (self.nope + self.rope) ** -0.5
        return (self.softmax(s) @ c).transpose(0, 1)

    def run(self, x, layout, proj, dt):
        """The layer with NPU projections proj[name](input) -> output; returns (y, graph inputs)."""
        h, t = self.h, x.shape[0]
        q_in, c, kr, gate, cos, sin = self.stage1(x, dt)
        uk, uv = self.uk.to(dt), self.uv.to(dt)
        seen = {}
        if layout == "unfolded":
            seen["q_b"] = q_in
            q = proj["q_b"](q_in).view(t, h, self.nope + self.rope)
            q_lat = torch.einsum("thn,hnr->thr", q[..., : self.nope], uk)
            q_pe = q[..., self.nope :]
        else:
            seen["q_b_fold"] = q_in
            q = proj["q_b_fold"](q_in).view(t, h, self.r + self.rope)
            q_lat, q_pe = q[..., : self.r], q[..., self.r :]
        ctx = self.attend(q_lat, q_pe, c, kr, cos, sin) * gate[..., None]
        if layout == "both":
            seen["dense_fold"] = ctx.reshape(t, -1)
            return proj["dense_fold"](seen["dense_fold"]), seen
        o = torch.einsum("thr,hvr->thv", ctx, uv).reshape(t, -1)
        seen["dense"] = o
        return proj["dense"](o), seen

    def matrices(self):
        w = self.w
        return {"q_b": w["q_b_proj"], "q_b_fold": self.q_b_fold, "dense": w["dense"], "dense_fold": self.dense_fold}


LAYOUTS = {"unfolded": ("q_b", "dense"), "uk": ("q_b_fold", "dense"), "both": ("q_b_fold", "dense_fold")}


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max())


def conv_model(path, w):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    n, k = w.shape
    g = helper.make_graph(
        [helper.make_node("Conv", ["x", "const_0"], ["y"], name="y", kernel_shape=[1, 1])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, k, 1, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, n, 1, 1])],
        [numpy_helper.from_array(w.reshape(n, k, 1, 1), "const_0")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(path))


class Graph:
    """One projection compiled with `dxcc compile --plus` and run with `dxcc sim`: the host scales
    the input per channel and per token as the runtime does, the graph sees the normalized row."""

    def __init__(self, a, name, w, calib):
        d = Path(a.out)
        d.mkdir(parents=True, exist_ok=True)
        self.a, self.name, self.dir = a, name, d
        w32 = w.float().numpy()
        conv_model(d / f"{name}.onnx", w32)
        np.save(d / f"{name}.calib.npy", calib.float().numpy())
        cmd = [a.dxcc, "compile", str(d / f"{name}.onnx"), "--calib", str(d / f"{name}.calib.npy"), "-o",
               str(d / f"{name}.dxnn"), "--plus", a.method, "--bits", str(a.bits), "--scales", str(d / f"{name}.json"),
               "--tensors", str(d / name)]
        if w.shape[0] > a.split:
            cmd += ["--split", str(a.split)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        self.sc = json.loads((d / f"{name}.json").read_text())
        self.graphs = sorted(d.glob(f"{name}[0-9][0-9].dxnn")) or [d / f"{name}.dxnn"]
        self.w32 = w.float()

    def __call__(self, x):
        xs = x.float() * torch.tensor(self.sc["in_scale"], dtype=torch.float32)
        gain = xs.abs().amax(1, keepdim=True).clamp_min(1e-8)
        np.save(self.dir / "in.npy", (xs * (1.0 / gain)).numpy())
        outs = []
        for g in self.graphs:
            cmd = [self.a.sim, "sim", str(g), "--input", str(self.dir / "in.npy"), "-o", str(self.dir / "out.npy")]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            outs.append(torch.from_numpy(np.load(self.dir / "out.npy")))
        return torch.cat(outs, 1) * gain


def cmd_check(a):
    torch.set_num_threads(1)  # threaded float32 matmuls sum in a varying order; one thread repeats
    ck = Ckpt(a.ckpt)
    lay = Layer(ck, a.layer)
    x_cal, x = lay.inputs(ck, CALIB_TEXT), lay.inputs(ck, TEST_TEXT)
    ref = lay.reference(x)
    fp32 = {n: (lambda m: (lambda v: v.float() @ m.T))(m.float()) for n, m in lay.matrices().items()}
    res = {"layer": a.layer, "bits": a.bits, "method": a.method, "test_tokens": int(x.shape[0]),
           "calibration_tokens": int(x_cal.shape[0]), "fp32": {}, "sim": {}, "graph": {}}
    for layout in LAYOUTS:
        y, _ = lay.run(x, layout, fp32, torch.float32)
        res["fp32"][layout] = rel(y, ref)
    # calibration inputs of every graph: float32 math on the calibration text
    cal = {}
    for layout in LAYOUTS:
        cal.update(lay.run(x_cal, layout, fp32, torch.float32)[1])
    mats = lay.matrices()
    graphs = {n: Graph(a, n, mats[n], cal[n]) for n in mats}
    for layout in LAYOUTS:
        y, seen = lay.run(x, layout, graphs, torch.float32)
        res["sim"][layout] = rel(y, ref)
        for n, v in seen.items():
            res["graph"][n] = rel(graphs[n](v), fp32[n](v))
    res["weights"] = {n: int(m.numel()) for n, m in mats.items()}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--layer", type=int, default=3)
    c.add_argument("--dxcc", required=True, help="the dxcc binary (compile and sim)")
    c.add_argument("--out", required=True, help="work folder for graphs, scales and tensors")
    c.add_argument("--bits", type=int, default=6, choices=[8, 6, 4, 2])
    c.add_argument("--method", default="rtn", choices=["rtn", "search", "gptq", "plus"])
    c.add_argument("--split", type=int, default=8192, help="most output channels in one graph")
    c.add_argument("--json")
    a = ap.parse_args()
    a.sim = a.dxcc
    cmd_check(a)


if __name__ == "__main__":
    main()
