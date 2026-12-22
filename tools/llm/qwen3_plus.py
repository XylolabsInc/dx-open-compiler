# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build a Qwen3 pack for dx-open-runtime with `dxcc compile --plus`, and measure packs.

  build   FP32 checkpoint -> one ONNX model and one calibration set per projection group, the
          inputs captured with every earlier group already running in the device arithmetic ->
          `dxcc compile --plus` -> graphs/ (l00_qkv.dxnn ... head18.dxnn) and pack/ (the runtime's
          host files, "zoo" layout: per-channel input scales, per-token gains, head scales).
          Then scores the emulated pack against FP32 on WikiText-2 (8 x 512) and the chat prompts.
          --bits-map gives each group a weight width (8, 7, 6, 5, 4 or 2; packed below 8), --imatrix a
          llama.cpp importance matrix (GGUF or legacy .dat) for the weight quantizer; either writes
          pack/quant.json and an xylo_ext quant section in every graph. --imatrix-out writes the
          calibration inputs' importance matrix (llama.cpp GGUF) as captured during the build.
          --rotate fold rotates the residual stream offline (QuaRot style): one randomized block
          Walsh-Hadamard R goes into the embeddings, every residual writer's rows and every reader's
          columns (RMSNorm gammas folded in), and a 128 Hadamard into each V head and the matching
          o_proj columns. The model computes the same function, the runtime runs the pack unchanged
          with no extra work, and the quantized graphs see flatter inputs; the `down` input is not
          rotated. --rotate search (experimental) picks a rotation per group instead and needs a
          runtime that rotates each group's input (pack/quant.json version 2; main refuses it).
          --rotate-down search (variant, costs NPU time) rotates the `down` input on the NPU: per
          layer a Walsh-Hadamard block (at most --down-block-max) and sign draw are searched on the
          calibration SwiGLU product, the signs go into the `up` rows, `mlp_out` is compiled for the
          rotated input, and exact W2 rotation graphs (rot<W>_b<B>.dxnn, W <= 2048 wide) hold the
          blocks. The runtime sends the product to them as two INT8 planes (hi + lo / 256) and
          combines the results (pack/quant.json version 3, `down_rotation`; it needs a dx-open-runtime
          that runs the down rotation, and older ones refuse the pack).
  ids     writes the same evaluation sequences as ids files for `dx_open_llm --trace`.
  score   KL and top-1 against FP32 for logits traced on a module (<stem>.logits.f32 files).

`build --device cuda` runs the emulated model on a GPU (FP64 integer products, FP32 without TF32);
dxcc and the FP32 references stay on the CPU.
GPU and CPU builds are not byte-identical: FP32 rounding differs, so the calibration inputs do too.

The emulation is the runtime's host arithmetic (per-token gain, FP32 attention, f16 embeddings)
around the device's input conversion and INT8 product as measured on silicon.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EVAL = {
    "en_capital": "What is the capital of France? Answer with the city name.",
    "en_science": "In one sentence, why does the Moon appear to change shape?",
    "ko_capital": "대한민국의 수도는 어디인가요?",
    "ko_science": "하늘이 파랗게 보이는 이유를 한 문장으로 설명해 주세요.",
    "math_product": "Calculate 17 × 23. Give the number and one line of working.",
    "math_fraction": "What is three quarters of 48? Answer briefly.",
    "code_python": "Write a Python function that reverses a list without changing the input.",
    "code_sql": "Write SQL to count orders by customer_id from a table named orders.",
}
SHARD = 8192
ROTARY_ROWS = 2048
GROUPS = ("qkv", "o", "mlp_in", "mlp_out")
ALIASES = {"gate_up": "mlp_in", "down": "mlp_out"}
# where the build emulates the device arithmetic (--device); the FP32 references stay on the CPU
DEV = torch.device("cpu")


# ------------------------------------------------------------------------------- device arithmetic
def t15(x):
    return (x.contiguous().view(torch.int32) & ~0xFF).view(torch.float32)


def r15(x):
    u = x.contiguous().view(torch.int32)
    return ((u + 0x7F + ((u >> 8) & 1)) & ~0xFF).view(torch.float32)


class Npu:
    """One compiled group: host scaling, device input conversion, INT8 product, prefix step."""

    def __init__(self, prefix, scales):
        self.inv = torch.tensor(scales["inv"], dtype=torch.float32, device=DEV)
        self.off = torch.tensor(scales["off"], dtype=torch.float32, device=DEV)
        self.in_scale = torch.tensor(scales["in_scale"], dtype=torch.float32, device=DEV)
        k = self.in_scale.numel()
        q = torch.from_numpy(np.fromfile(f"{prefix}.q.i8", np.int8).reshape(-1, k))
        # integer products are exact in FP64; a GPU keeps the INT8 codes and widens them per call
        self.q = q.double() if DEV.type == "cpu" else q.to(DEV)
        self.S = t15(torch.from_numpy(np.fromfile(f"{prefix}.S.f32", "<f4")).to(DEV))
        self.B = t15(torch.from_numpy(np.fromfile(f"{prefix}.B.f32", "<f4")).to(DEV))

    def weights(self):
        return self.q if self.q.dtype == torch.float64 else self.q.double()

    def __call__(self, x, chunk=2048):
        outs = []
        q = self.weights()
        for i in range(0, x.shape[0], chunk):
            xs = x[i:i + chunk].float() * self.in_scale
            gain = xs.abs().amax(1, keepdim=True).clamp_min(1e-8)
            xn = xs * (1.0 / gain)
            t = r15(r15(t15(xn) * self.inv) + self.off)
            qx = torch.clamp(torch.round(t), -128, 127).double()
            acc = (qx @ q.t()).float()
            y = r15(r15(self.S * r15(acc)) + self.B)
            outs.append(y * gain)
        return torch.cat(outs)


# ------------------------------------------------------------------------------- model
class Qwen3:
    """Qwen3 decoder with every projection group replaceable (FP32 by default)."""

    def __init__(self, path):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True).eval()
        c = m.config
        self.hf = m
        self.L, self.D, self.F = c.num_hidden_layers, c.hidden_size, c.intermediate_size
        self.H, self.KV, self.hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.V, self.eps = c.vocab_size, c.rms_norm_eps
        # transformers 5 keeps the base in rope_parameters; earlier releases had config.rope_theta
        rp = getattr(c, "rope_parameters", None) or {}
        self.theta = rp["rope_theta"] if "rope_theta" in rp else c.rope_theta
        g = lambda t: t.detach().float().contiguous()
        self.embed = g(m.model.embed_tokens.weight)
        self.embed16 = self.embed.half().float()
        self.final_norm = g(m.model.norm.weight)
        self.head_w = g(m.lm_head.weight)
        self.layers = []
        for lay in m.model.layers:
            a, f = lay.self_attn, lay.mlp
            self.layers.append({
                "in_norm": g(lay.input_layernorm.weight), "post_norm": g(lay.post_attention_layernorm.weight),
                "q_norm": g(a.q_norm.weight), "k_norm": g(a.k_norm.weight),
                "qkv": torch.cat([g(a.q_proj.weight), g(a.k_proj.weight), g(a.v_proj.weight)]),
                "o": g(a.o_proj.weight), "mlp_in": torch.cat([g(f.gate_proj.weight), g(f.up_proj.weight)]),
                "mlp_out": g(f.down_proj.weight),
            })
        self.npu = {}
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2, dtype=torch.int64).float() / self.hd))
        pos = torch.arange(ROTARY_ROWS, dtype=torch.int64).float()
        freqs = torch.outer(pos, inv_freq)
        self.cos, self.sin = freqs.cos(), freqs.sin()

    def to(self, dev):
        """Move the emulated model's tensors (not the FP32 reference self.hf) to `dev`."""
        for k in ("embed", "embed16", "final_norm", "head_w", "cos", "sin"):
            setattr(self, k, getattr(self, k).to(dev))
        for lay in self.layers:
            for k in lay:
                lay[k] = lay[k].to(dev)
        return self

    def rms(self, x, w):
        return (x * (1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + self.eps))) * w

    def project(self, name, w, x):
        if name in self.npu:
            return self.npu[name](x)
        return x @ w.t()

    def rope(self, x, n):
        half = self.hd // 2
        c, s = self.cos[:n, None, :], self.sin[:n, None, :]
        a, b = x[..., :half], x[..., half:]
        return torch.cat([a * c - b * s, b * c + a * s], -1)

    def attention(self, i, qkv, n):
        lay = self.layers[i]
        qw, kw = self.H * self.hd, self.KV * self.hd
        q = qkv[:, :qw].reshape(n, self.H, self.hd)
        k = qkv[:, qw:qw + kw].reshape(n, self.KV, self.hd)
        v = qkv[:, qw + kw:].reshape(n, self.KV, self.hd)
        q = self.rope(self.rms(q, lay["q_norm"]), n)
        k = self.rope(self.rms(k, lay["k_norm"]), n)
        rep = self.H // self.KV
        k = k.repeat_interleave(rep, 1)
        v = v.repeat_interleave(rep, 1)
        s = torch.einsum("thd,uhd->htu", q, k) / math.sqrt(self.hd)
        s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool, device=s.device), 1), float("-inf"))
        return torch.einsum("htu,uhd->thd", s.softmax(-1), v).reshape(n, qw)

    def layer_parts(self, i, hidden, seqs, n, until=None):
        """Run layer i over `seqs` sequences of n tokens ([seqs * n, D]); stop and return the input
        of group `until` if given."""
        lay = self.layers[i]
        x = self.rms(hidden, lay["in_norm"])
        if until == "qkv":
            return x
        qkv = self.project(f"l{i:02}_qkv", lay["qkv"], x)
        att = torch.cat([self.attention(i, qkv[s * n:(s + 1) * n], n) for s in range(seqs)])
        if until == "o":
            return att
        hidden = hidden + self.project(f"l{i:02}_o", lay["o"], att)
        x = self.rms(hidden, lay["post_norm"])
        if until == "mlp_in":
            return x
        gu = self.project(f"l{i:02}_mlp_in", lay["mlp_in"], x)
        prod = F.silu(gu[:, :self.F]) * gu[:, self.F:]
        if until == "mlp_out":
            return prod
        return hidden + self.project(f"l{i:02}_mlp_out", lay["mlp_out"], prod)

    def logits(self, ids):
        n = ids.numel()
        hidden = self.embed16[ids.to(self.embed16.device)]
        for i in range(self.L):
            hidden = self.layer_parts(i, hidden, 1, n)
        return self.project("head", self.head_w, self.rms(hidden, self.final_norm))


# ------------------------------------------------------------------------------- data
def wiki(tok, path, nseq, seqlen, offset=0):
    ids = tok(Path(path).read_text(), return_tensors="pt").input_ids[0]
    return list(ids[offset:offset + nseq * seqlen].view(nseq, seqlen))


@torch.no_grad()
def prompt_set(tok, hf, new_tokens=16):
    seqs = {}
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    for key, text in EVAL.items():
        out = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False, return_dict=False)
        ids = torch.tensor(out["input_ids"] if hasattr(out, "keys") else out).reshape(-1)
        for _ in range(new_tokens):
            nxt = hf(ids[None]).logits[0, -1].argmax()
            ids = torch.cat([ids, nxt[None]])
            if nxt.item() in stop:
                break
        seqs[key] = ids
    return seqs


def eval_sets(tok, hf, a):
    w = wiki(tok, a.wiki_test, 8, 512)
    return {"wiki": {f"wiki_{i}": s for i, s in enumerate(w)}, "prompts": prompt_set(tok, hf)}


class Metrics:
    """KL(FP32 || quant), top-1 agreement, perplexity and raw-logit cosine over predicted rows."""

    def __init__(self):
        self.kl = self.top1 = self.n = self.nll = 0.0
        self.cos = []

    def add(self, logits, ref, ids):
        lp, lr = F.log_softmax(logits.double(), -1), F.log_softmax(ref.double(), -1)
        self.kl += (lr.exp() * (lr - lp)).sum().item()
        self.top1 += (logits.argmax(-1) == ref.argmax(-1)).sum().item()
        self.n += logits.shape[0]
        self.nll += -lp.gather(-1, ids[1:, None]).sum().item()
        self.cos.append(F.cosine_similarity(logits.double(), ref.double(), -1))

    def result(self):
        c = torch.cat(self.cos)
        return {"kl": self.kl / self.n, "top1": self.top1 / self.n, "ppl": math.exp(self.nll / self.n),
                "cos_mean": c.mean().item(), "cos_min": c.min().item(), "rows": int(self.n)}


# ------------------------------------------------------------------------------- build
def conv_model(path, w):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    n, k = w.shape
    w = w.cpu()
    g = helper.make_graph([helper.make_node("Conv", ["x", "const_0"], ["y"], name="y", kernel_shape=[1, 1])], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, k, 1, 1])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, n, 1, 1])],
                          [numpy_helper.from_array(w.numpy().reshape(n, k, 1, 1), "const_0")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(path))


# ------------------------------------------------------------------------------- widths and importance
def canonical(name):
    for old, new in ALIASES.items():
        if name.endswith("_" + old):
            return name[: -len(old)] + new
    return name


def group_names(layers):
    return [f"l{i:02}_{g}" for i in range(layers) for g in GROUPS] + ["head"]


def bits_map(spec, layers):
    """Weight width per group from a JSON file ({"bits": {...}} or {"default": W, "groups": {...}}) or an
    inline list of glob=width items applied in order, e.g. "*=6,head=8,l0[0-3]_mlp_out=8"."""
    import fnmatch
    names = group_names(layers)
    if spec is None:
        return None
    if Path(spec).is_file():
        js = json.loads(Path(spec).read_text())
        table = js.get("bits") or js.get("groups") or {}
        out = {n: int(js.get("default", 8)) for n in names}
        # a version-3 quant.json also lists its rotation graphs, which every build makes itself
        rotation_graphs = (js.get("down_rotation") or {}).get("graph_widths") or {}
        for k, v in table.items():
            if k in rotation_graphs:
                continue
            k = canonical(k)
            if k not in out:
                raise SystemExit(f"--bits-map: unknown group {k}")
            out[k] = int(v)
    else:
        out = {n: 8 for n in names}
        for item in spec.split(","):
            pat, _, b = item.partition("=")
            hit = [n for n in names if fnmatch.fnmatchcase(n, canonical(pat.strip()))]
            if not hit or not b:
                raise SystemExit(f"--bits-map: {item!r} names no group or no width")
            for n in hit:
                out[n] = int(b)
    bad = {n: b for n, b in out.items() if b not in (2, 4, 5, 6, 7, 8)}
    if bad:
        raise SystemExit(f"--bits-map: widths must be 2, 4, 5, 6, 7 or 8: {bad}")
    return out


# ------------------------------------------------------------------------------- rotation (experimental)
INV_UNIT, OFF_UNIT = 127.498046875, -0.5019378662109375
GRIDS = {8: (-127, 127), 7: (-64, 63), 6: (-32, 31), 5: (-16, 15), 4: (-8, 7), 2: (-2, 1)}


def hadamard(n):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).float()


class Rotation:
    """x -> blockdiag(H_b)(x * signs): orthonormal Walsh-Hadamard blocks in Sylvester order."""

    def __init__(self, k, block, signs=None):
        self.k, self.block = k, block
        self.signs = None if signs is None else np.asarray(signs, bool)
        self.h = hadamard(block)
        self.flip = None if signs is None else torch.from_numpy(np.where(self.signs, -1.0, 1.0).astype(np.float32))

    def __call__(self, x):
        shp = x.shape
        x = x.reshape(-1, self.k).float()
        if self.flip is not None:
            x = x * self.flip.to(x.device)
        return (x.reshape(-1, self.k // self.block, self.block) @ self.h.to(x.device)).reshape(shp)

    def to_json(self):
        signs = None if self.signs is None else np.packbits(self.signs, bitorder="little").tobytes().hex()
        return {"block": self.block, "signs": signs}


def fold_rotation(m, signed=False, seed=3000):
    """Rotate the residual stream of a Qwen3 model offline (out of place, m.hf untouched). Returns
    the record for quant.json. Random signs are optional: on Qwen3-1.7B they changed W6 KL by
    less than the run-to-run spread of the recipes, so the default is the plain Hadamard."""
    d, hd, dev = m.D, m.hd, m.embed.device
    block = d & (-d)
    r = torch.block_diag(*([hadamard(block).double()] * (d // block))).to(dev)
    signs = np.random.default_rng(seed + d).integers(0, 2, d).astype(bool) if signed else None
    if signed:
        r = torch.from_numpy(np.where(signs, -1.0, 1.0)).to(dev)[:, None] * r
    rh = hadamard(hd).double().to(dev)
    m.embed = (m.embed.double() @ r).float()
    m.embed16 = m.embed.half().float()
    for lay in m.layers:
        g1, g2 = lay["in_norm"].double(), lay["post_norm"].double()
        qkv = (lay["qkv"].double() * g1[None, :]) @ r
        qw, kw = m.H * hd, m.KV * hd
        v = qkv[qw + kw:]
        v = torch.cat([rh.t() @ v[i * hd:(i + 1) * hd] for i in range(m.KV)])
        lay["qkv"] = torch.cat([qkv[:qw + kw], v]).float()
        lay["o"] = ((r.t() @ lay["o"].double()) @ torch.block_diag(*([rh] * m.H))).float()
        lay["mlp_in"] = ((lay["mlp_in"].double() * g2[None, :]) @ r).float()
        lay["mlp_out"] = (r.t() @ lay["mlp_out"].double()).float()
        lay["in_norm"], lay["post_norm"] = torch.ones_like(lay["in_norm"]), torch.ones_like(lay["post_norm"])
    m.head_w = ((m.head_w.double() * m.final_norm.double()[None, :]) @ r).float()
    m.final_norm = torch.ones_like(m.final_norm)
    return {"mode": "fold", "block": block, "head_dim_block": hd,
            "signs": None if signs is None else np.packbits(signs, bitorder="little").tobytes().hex()}


class Rotated:
    def __init__(self, npu, rot):
        self.npu, self.rot = npu, rot

    def __call__(self, x):
        return self.npu(self.rot(x))


def rotation_error(x, w, y, bits):
    """Squared output error of per-row absmax rounding on the width's grid, inputs through the device conversion."""
    lo, hi = GRIDS[bits]
    gain = x.abs().amax(1, keepdim=True).clamp_min(1e-8)
    q = torch.clamp(torch.round(r15(r15(t15((x / gain).contiguous()) * INV_UNIT) + OFF_UNIT)), -128, 127)
    xq = (q - OFF_UNIT) / INV_UNIT
    s = w.abs().amax(1).clamp_min(1e-12) / hi
    wq = torch.clamp(torch.round(w / s[:, None]), lo, hi) * s[:, None]
    return (((xq @ wq.t()) * gain - y) ** 2).sum().item()


def search_rotation(x, w, bits, seeds=3, tokens=2048, rows=8192, max_block=4096):
    """The rotation (or None) with the least rounded output error over block sizes and sign draws."""
    k = w.shape[1]
    xs = x[torch.linspace(0, x.shape[0] - 1, min(tokens, x.shape[0])).long()].float()
    ws = w[torch.linspace(0, w.shape[0] - 1, min(rows, w.shape[0])).long()].float() if w.shape[0] > rows else w.float()
    y = xs @ ws.t()
    best = (rotation_error(xs, ws, y, bits), None)
    top = k & (-k)
    blocks = [b for b in (64, 128, 256, 512, 1024, 2048, 4096) if b <= min(top, max_block) and k % b == 0]
    for b in blocks:
        for seed in [None] + list(range(seeds)):
            signs = None if seed is None else np.random.default_rng(1000 + seed).integers(0, 2, k).astype(bool)
            r = Rotation(k, b, signs)
            e = rotation_error(r(xs), r(ws), y, bits)
            if e < best[0]:
                best = (e, r)
    return best[1]


# ------------------------------------------------------------------------------- down rotation on the NPU
PLANE_K = 256          # the low plane carries 256 x the high plane's rounding residual


def plane_codes(x):
    """Host side of the on-NPU `down` rotation: per row, v = x * (127 / max|x|), q_hi = rint(v) in
    [-127, 127], q_lo = rint(256 (v - q_hi)) in [-128, 127]. Plain FP32 (round half to even), as
    dx-open-runtime computes it. Returns (q_hi, q_lo, absmax)."""
    x = x.float()
    absmax = x.abs().amax(1, keepdim=True)
    r = torch.where(absmax > 0, torch.tensor(127.0, device=x.device) / absmax, torch.zeros_like(absmax))
    v = x * r
    q_hi = torch.clamp(torch.round(v), -127, 127)
    q_lo = torch.clamp(torch.round((v - q_hi) * float(PLANE_K)), -128, 127)
    return q_hi, q_lo, absmax


def plane_inputs(inv, off):
    """FP32 input values that the device's input conversion maps to each INT8 code: x(q) = (q - off) / inv,
    checked against the conversion model (t15, FP24 products, rounding). Index q + 128."""
    q = torch.arange(-128, 128, dtype=torch.float64)
    x = ((q - off) / inv).float()
    back = torch.round(r15(r15(t15(x) * torch.tensor(inv, dtype=torch.float32)) + torch.tensor(off, dtype=torch.float32)))
    if not torch.equal(back, q.float()):
        bad = (back != q.float()).nonzero().flatten().tolist()
        raise SystemExit(f"plane_inputs: codes {[int(q[i]) for i in bad]} do not survive the input conversion")
    return x


class RotationGraph:
    """One compiled W2 rotation graph (blockdiag of Hadamard blocks, `width` channels), emulated on INT8 codes."""

    def __init__(self, prefix, scales, width, block):
        self.width, self.block = width, block
        self.inv, self.off = float(scales["inv"]), float(scales["off"])
        q = torch.from_numpy(np.fromfile(f"{prefix}.q.i8", np.int8).reshape(width, width))
        self.q = q.double() if DEV.type == "cpu" else q.to(DEV)
        self.S = t15(torch.from_numpy(np.fromfile(f"{prefix}.S.f32", "<f4")).to(DEV))
        self.B = t15(torch.from_numpy(np.fromfile(f"{prefix}.B.f32", "<f4")).to(DEV))

    def codes(self, qx):
        """Device output for input codes qx (the plane_inputs values make the device see exactly these)."""
        q = self.q if self.q.dtype == torch.float64 else self.q.double()
        acc = (qx.double() @ q.t()).float()
        return r15(r15(self.S * r15(acc)) + self.B)


class DownRotation:
    """x -> blockdiag(H_b) x through the rotation graphs: two INT8 planes per row, one graph call per plane
    and chunk, (y_hi - B) + (y_lo - B) / 256 per chunk, scaled back by max|x| * inv / 127 on the host."""

    def __init__(self, chunks):
        self.chunks = chunks            # [(start, RotationGraph)]
        g = chunks[0][1]
        self.block = g.block
        self.k = torch.tensor(g.inv, dtype=torch.float32) / torch.tensor(127.0, dtype=torch.float32)

    def __call__(self, x, chunk=4096):
        outs = []
        for i in range(0, x.shape[0], chunk):
            q_hi, q_lo, absmax = plane_codes(x[i:i + chunk])
            z = torch.empty_like(q_hi)
            for start, g in self.chunks:
                sl = slice(start, start + g.width)
                y_hi, y_lo = g.codes(q_hi[:, sl]), g.codes(q_lo[:, sl])
                z[:, sl] = (y_hi - g.B) + (y_lo - g.B) * (1.0 / PLANE_K)
            outs.append(z * (absmax * self.k.to(z.device)))
        return torch.cat(outs)


def rotation_graph_name(width, block):
    return f"rot{width}_b{block:04d}"


def compile_rotation_graph(a, width, block):
    """dxcc compile --plus rtn --bits 2 of blockdiag(H_block) (width x width). Calibration rows of +-1 make every
    channel's activation quantile equal, so the smoothing vector is 1 at any exponent, the input scales are 1
    and the +-1/sqrt(block) weights round to exactly +-1 on the W2 grid; both are checked."""
    name = rotation_graph_name(width, block)
    if name in a.rot_graphs:
        return a.rot_graphs[name]
    out = Path(a.out)
    tmp, graphs, scales, tensors = out / "tmp", out / "graphs", out / "scales", out / "tensors"
    for d in (tmp, graphs, scales, tensors):
        d.mkdir(parents=True, exist_ok=True)
    js, prefix = scales / f"{name}.json", tensors / name
    w = torch.block_diag(*([hadamard(block)] * (width // block)))
    if not (js.exists() and (graphs / f"{name}.dxnn").exists() and Path(f"{prefix}.B.f32").exists()):
        conv_model(tmp / f"{name}.onnx", w)
        cal = np.where(np.random.default_rng(4000 + width + block).integers(0, 2, (64, width)) > 0, 1.0, -1.0)
        np.save(tmp / f"{name}.npy", cal.astype(np.float32))
        (tmp / f"{name}.meta.json").write_text(json.dumps(
            {"calibration": f"64 rows of +-1 (exact Hadamard weights, unit input scales); block {block}"}))
        cmd = [a.dxcc, "compile", str(tmp / f"{name}.onnx"), "--calib", str(tmp / f"{name}.npy"), "-o",
               str(graphs / f"{name}.dxnn"), "--plus", "rtn", "--bits", "2", "--scales", str(js), "--tensors", str(prefix),
               "--quant-meta", str(tmp / f"{name}.meta.json")]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        for f in tmp.glob(f"{name}.*"):
            f.unlink()
    sc = json.loads(js.read_text())
    q = np.fromfile(f"{prefix}.q.i8", np.int8).reshape(width, width)
    if any(v != 1.0 for v in sc["in_scale"]) or not np.array_equal(q, np.sign(w.numpy()).astype(np.int8)):
        raise SystemExit(f"{name}: the W2 rotation graph is not exact (input scales or weights differ from +-1)")
    if (float(sc["inv"]), float(sc["off"])) != (INV_UNIT, OFF_UNIT):
        raise SystemExit(f"{name}: unexpected input conversion {sc['inv']}, {sc['off']}")
    plane_inputs(float(sc["inv"]), float(sc["off"]))
    print(f"{name}: W2 rotation graph, block {block}, exact", flush=True)
    a.rot_graphs[name] = RotationGraph(str(prefix), sc, width, block)
    return a.rot_graphs[name]


def down_rotation(a, ffn, block):
    """The rotation graphs covering `ffn` channels for one block size: chunks of --down-graph channels, then
    the remainder."""
    width = a.down_graph
    chunks, start = [], 0
    while start < ffn:
        wdt = min(width, ffn - start)
        if wdt % block:
            raise SystemExit(f"down rotation: chunk {wdt} is not a multiple of block {block}")
        chunks.append((start, compile_rotation_graph(a, wdt, block)))
        start += wdt
    return DownRotation(chunks)


def imatrix_module():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import imatrix
    return imatrix


def load_imatrix(path):
    mod = imatrix_module()
    return mod, mod.read(path)


def calibration_note(a):
    return f"{Path(a.wiki_train).name}: {a.ncal} x {a.seqlen} tokens from token 1000"


def compile_group(a, name, w, x, split=None):
    """Compile one group with dxcc (or reuse an earlier run's result) and return its emulation."""
    out = Path(a.out)
    tmp, graphs, scales, tensors = out / "tmp", out / "graphs", out / "scales", out / "tensors"
    for d in (tmp, graphs, scales, tensors):
        d.mkdir(parents=True, exist_ok=True)
    js, prefix = scales / f"{name}.json", tensors / name
    first = graphs / (f"{name}00.dxnn" if split else f"{name}.dxnn")
    # a rerun reuses a group only if it was built with the same width, importance matrix and rotation
    rot = a.rotations.get(name) if a.rotate == "search" else None
    key = None if (a.widths is None and a.im is None and not a.rotate and not a.rotate_down) else json.dumps(
        {"bits": a.widths[name] if a.widths else 8, "imatrix": a.im.sha256 if a.im is not None else None,
         **({"down": a.down_keys.get(name)} if a.rotate_down else {}),
         **({"rotation": rot.to_json() if rot else None} if a.rotate == "search" else {}),
         **({"fold": [a.fold["block"], (a.fold["signs"] or "")[:16]]} if a.rotate in ("fold", "fold-signed") else {})})
    stamp = scales / f"{name}.quant"
    stale = key is not None and (not stamp.exists() or stamp.read_text() != key)
    if stale or not (js.exists() and first.exists() and Path(f"{prefix}.B.f32").exists()):
        conv_model(tmp / f"{name}.onnx", w)
        np.save(tmp / f"{name}.npy", x.cpu().numpy())
        cmd = [a.dxcc, "compile", str(tmp / f"{name}.onnx"), "--calib", str(tmp / f"{name}.npy"),
               "-o", str(graphs / f"{name}.dxnn"), "--plus", a.method, "--scales", str(js), "--tensors", str(prefix)]
        if split:
            cmd += ["--split", str(split)]
        cmd += quant_args(a, name, w.shape[1], tmp)
        t = time.time()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        if key is not None:
            stamp.write_text(key)
        seconds = time.time() - t
        sc = json.loads(js.read_text())
        line = f"{name}: alpha={sc['alpha']:.1f} clip={sc['clip']:.2f} {seconds:.1f}s"
        if a.reference:
            line += " " + compare_group(a, name, split, tmp)
        for f in tmp.glob(f"{name}.*"):
            f.unlink()
        print(line, flush=True)
    if a.reference:
        # emulate with the reference build's tensors so a difference stays local to one group
        ref = Path(a.reference)
        return Npu(str(ref / "tensors" / name), json.loads((ref / "scales" / f"{name}.json").read_text()))
    return Npu(str(prefix), json.loads(js.read_text()))


def compile_rotated(a, name, w, x, split=None):
    """compile_group, after choosing and applying this group's rotation when --rotate is set."""
    if a.rotate != "search":
        return compile_group(a, name, w, x, split)
    bits = a.widths[name] if a.widths else 8
    rot = search_rotation(x, w, bits)
    a.rotations[name] = rot
    if rot is None:
        return compile_group(a, name, w, x, split)
    return Rotated(compile_group(a, name, rot(w), rot(x), split), rot)


def quant_args(a, name, k, tmp):
    """--bits / --importance / --quant-meta for one group; none for a default build."""
    if a.widths is None and a.im is None and not a.rotate and not a.rotate_down:
        return []
    args = ["--bits", str(a.widths[name] if a.widths else 8)]
    meta = {"calibration": calibration_note(a)}
    if a.im is not None:
        imp, entries = a.imx.group_importance(a.im, name, k)
        if imp is not None:
            np.save(tmp / f"{name}.imp.npy", imp.astype(np.float32))
            args += ["--importance", str(tmp / f"{name}.imp.npy")]
            meta["imatrix"] = a.im.ref(entries)
    (tmp / f"{name}.meta.json").write_text(json.dumps(meta))
    return args + ["--quant-meta", str(tmp / f"{name}.meta.json")]


def collect_importance(a, name, x):
    """Sum of squared calibration inputs for --imatrix-out, under llama.cpp's tensor names."""
    if a.imatrix_out is None:
        return
    sq = (x.double() ** 2).sum(0).cpu().numpy()
    for entry in a.imx.group_entries(name)[:1 if name == "head" else None]:
        a.collected.add(entry, sq, x.shape[0])


def compare_group(a, name, split, tmp):
    """Bytes of this group's graphs, tensors and scales against the reference build."""
    out, ref = Path(a.out), Path(a.reference)
    files = [f"graphs/{g.name}" for g in sorted((ref / "graphs").glob(f"{name}{'[0-9][0-9]' if split else ''}.dxnn"))]
    files += [f"tensors/{name}.{x}" for x in ("q.i8", "S.f32", "B.f32")]
    bad = [f for f in files if (out / f).read_bytes() != (ref / f).read_bytes()]
    strip = lambda p: {k: v for k, v in json.loads(p.read_text()).items() if k != "graphs"}
    if strip(out / "scales" / f"{name}.json") != strip(ref / "scales" / f"{name}.json"):
        bad.append("scales")
    return "identical" if not bad else "DIFFERS " + " ".join(bad)


def write_pack(a, m):
    out = Path(a.out) / "pack"
    out.mkdir(parents=True, exist_ok=True)
    sc = lambda name: json.loads((Path(a.out) / "scales" / f"{name}.json").read_text())["in_scale"]
    (out / "dims.txt").write_text(f"{m.L} {m.D} {m.F} {m.H} {m.KV} {m.hd} {m.V} {SHARD} {ROTARY_ROWS} 1 {m.eps:g} 2 151645 151643\n")
    (out / "zoo.txt").write_text(" ".join(["0"] * (m.L + 1)) + "\n")
    norms = []
    for lay in m.layers:
        norms += [lay["in_norm"], lay["post_norm"], lay["q_norm"], lay["k_norm"]]
    torch.cat(norms + [m.final_norm]).cpu().numpy().astype("<f4").tofile(out / "norms.f32")
    widths = {"qkv": (m.D, (m.H + 2 * m.KV) * m.hd), "o": (m.H * m.hd, m.D), "mlp_in": (m.D, 2 * m.F), "mlp_out": (m.F, m.D)}
    parts = []
    for i in range(m.L):
        for g, (_, n_out) in widths.items():
            parts += [np.asarray(sc(f"l{i:02}_{g}"), "<f4"), np.ones(n_out, "<f4")]
    np.concatenate(parts).tofile(out / "balanced.f32")
    np.asarray(sc("head"), "<f4").tofile(out / "head_scale.f32")
    m.embed.half().cpu().numpy().tofile(out / "embed_head.f16")
    torch.cat([m.cos, m.sin], 1).cpu().numpy().astype("<f4").tofile(out / "rotary.f32")
    if a.widths is not None or a.im is not None or a.rotate or a.rotate_down:
        write_quant_json(a, m, out)


def write_quant_json(a, m, out):
    """pack/quant.json: the weight width of every group (dx-open-runtime checks the graphs against it)."""
    shapes = {"qkv": (m.D, (m.H + 2 * m.KV) * m.hd), "o": (m.H * m.hd, m.D), "mlp_in": (m.D, 2 * m.F), "mlp_out": (m.F, m.D)}
    widths = dict(a.widths) if a.widths else {n: 8 for n in group_names(m.L)}
    params = nbytes = bits = 0
    for n, b in widths.items():
        k, nout = (m.D, m.V) if n == "head" else shapes[n.split("_", 1)[1]]
        params += k * nout
        bits += k * nout * b
        nbytes += k * nout * b // 8 + 8 * nout
    js = {"version": 1, "method": a.method, "bits": widths, "bits_per_weight": round(bits / params, 4),
          "weight_bytes": nbytes, "calibration": calibration_note(a)}
    if a.im is not None:
        js["imatrix"] = a.im.ref()
    if a.rotate == "search":
        # version 2: a runtime that cannot rotate the inputs must refuse the pack
        js["version"] = 2
        js["rotations"] = {n: r.to_json() for n, r in a.rotations.items() if r is not None}
    elif a.rotate in ("fold", "fold-signed"):
        js["rotation_fold"] = a.fold     # folded into the weights and host tables; nothing to do at run time
    if a.rotate_down:
        # version 3: a runtime without the two-plane rotation calls must refuse the pack
        js["version"] = 3
        layers, rot_bytes = [], 0
        for i in range(m.L):
            d = a.down.get(i)
            layers.append({"block": d.block, "graphs": [rotation_graph_name(g.width, g.block) for _, g in d.chunks]}
                          if d is not None else {"block": 0, "graphs": []})
        for name, g in sorted(a.rot_graphs.items()):
            js["bits"][name] = 2
            rot_bytes += g.width * g.width * 2 // 8 + 8 * g.width
        js["down_rotation"] = {
            "version": 1, "planes": 2, "plane_scale": PLANE_K, "plane_range": [[-127, 127], [-128, 127]],
            "inv": INV_UNIT, "off": OFF_UNIT, "graph_width": a.down_graph, "block_max": a.down_block_max,
            "signs": "folded into the up rows of mlp_in", "graph_bytes": rot_bytes,
            "graph_widths": {n: g.width for n, g in sorted(a.rot_graphs.items())}, "layers": layers}
    (out / "quant.json").write_text(json.dumps(js, indent=1) + "\n")


def choose_down_rotation(a, m, i, x):
    """Search layer i's `down` rotation on the SwiGLU product of its mlp_in input x (mlp_in still FP32), fold
    its signs into the `up` rows (and the matching `down` columns, so the FP32 model is unchanged) and set up
    its graphs."""
    lay = m.layers[i]
    gu = x @ lay["mlp_in"].t()
    prod = F.silu(gu[:, :m.F]) * gu[:, m.F:]
    del gu
    name = f"l{i:02}_mlp_out"
    rot = search_rotation(prod, lay["mlp_out"], a.widths[name] if a.widths else 8, max_block=a.down_block_max)
    del prod
    key = None
    if rot is not None:
        if rot.flip is not None:
            f = rot.flip.to(lay["mlp_in"].device)
            lay["mlp_in"] = torch.cat([lay["mlp_in"][:m.F], lay["mlp_in"][m.F:] * f[:, None]])
            lay["mlp_out"] = lay["mlp_out"] * f[None, :]
        a.down[i] = down_rotation(a, m.F, rot.block)
        key = rot.to_json()
    a.down_keys[f"l{i:02}_mlp_in"] = a.down_keys[name] = key
    print(f"l{i:02}: down rotation " + (f"block {rot.block}, signs {(key['signs'] or 'none')[:16]}" if rot else "none"),
          flush=True)


def build_layer(a, m, i, hidden, seqs, n):
    """Compile layer i's groups in order and return the layer's output. Each group calibrates on its input
    with the groups before it already in the device arithmetic, and each group runs once (the same values
    m.layer_parts computes)."""
    lay = m.layers[i]

    def group(g, x):
        name = f"l{i:02}_{g}"
        collect_importance(a, name, x)
        m.npu[name] = compile_rotated(a, name, lay[g], x)
        return m.npu[name](x)

    qkv = group("qkv", m.rms(hidden, lay["in_norm"]))
    att = torch.cat([m.attention(i, qkv[s * n:(s + 1) * n], n) for s in range(seqs)])
    del qkv
    hidden = hidden + group("o", att)
    del att
    x = m.rms(hidden, lay["post_norm"])
    if a.rotate_down:
        choose_down_rotation(a, m, i, x)
    gu = group("mlp_in", x)
    del x
    prod = F.silu(gu[:, :m.F]) * gu[:, m.F:]
    del gu
    d = a.down.get(i)
    if d is None:
        return hidden + group("mlp_out", prod)
    # the rotation graphs run first; mlp_out calibrates on their output
    name = f"l{i:02}_mlp_out"
    collect_importance(a, name, prod)
    xr = d(prod)
    del prod
    out = compile_group(a, name, Rotation(m.F, d.block)(lay["mlp_out"]), xr)
    m.npu[name] = Rotated(out, d)
    return hidden + out(xr)


def check_rotation_options(a):
    """Refuse option pairs that would quantize a rotated input with the unrotated input's statistics."""
    if (a.rotate or a.rotate_down) and a.imatrix:
        raise SystemExit("--rotate or --rotate-down with --imatrix: the importance of rotated inputs is not a "
                         "diagonal; use one of them")
    if a.rotate_down and a.rotate == "search":
        raise SystemExit("--rotate-down with --rotate search: use --rotate fold (or no residual rotation)")


@torch.no_grad()
def build(a):
    global DEV
    check_rotation_options(a)
    torch.set_num_threads(a.threads)
    DEV = torch.device(a.device)
    if DEV.type == "cuda":
        if not torch.cuda.is_available() or (DEV.index or 0) >= torch.cuda.device_count():
            raise SystemExit(f"--device {a.device}: no such CUDA device")
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    m = Qwen3(a.model)
    a.widths = bits_map(a.bits_map, m.L)
    a.imx, a.im = load_imatrix(a.imatrix) if a.imatrix else (None, None)
    a.rotations = {}
    a.down, a.down_keys, a.rot_graphs = {}, {}, {}
    m.to(DEV)
    a.fold = fold_rotation(m, signed=a.rotate == "fold-signed") if a.rotate in ("fold", "fold-signed") else None
    if a.imatrix_out:
        a.imx = a.imx or imatrix_module()
        a.collected = a.imx.Imatrix()
    cal = torch.stack(wiki(tok, a.wiki_train, a.ncal, a.seqlen, offset=1000))
    seqs, n = cal.shape
    hidden = m.embed16[cal.reshape(-1).to(DEV)]
    t0 = time.time()
    layers = range(m.L) if a.layers is None else range(a.layers)
    for i in layers:
        hidden = build_layer(a, m, i, hidden, seqs, n)
        print(f"layer {i} done at {time.time() - t0:.0f}s", flush=True)
    if a.layers is not None:
        return
    xf = m.rms(hidden, m.final_norm)
    collect_importance(a, "head", xf)
    m.npu["head"] = compile_rotated(a, "head", m.head_w, xf, split=SHARD)
    write_pack(a, m)
    if a.imatrix_out:
        a.collected.datasets = [Path(a.wiki_train).name]
        a.collected.chunk_count, a.collected.chunk_size = a.ncal, a.seqlen
        writer = a.imx.write_dat if str(a.imatrix_out).endswith(".dat") else a.imx.write_gguf
        writer(a.collected, a.imatrix_out)
    shutil.rmtree(Path(a.out) / "tmp", ignore_errors=True)
    res = {"method": a.method, "cal_sequences": a.ncal, "build_seconds": time.time() - t0}
    sets = eval_sets(tok, m.hf, a)
    for name, group in sets.items():
        mq, mf = Metrics(), Metrics()
        for s in group.values():
            ref = m.hf(s[None]).logits[0, :-1]
            mq.add(m.logits(s)[:-1].cpu(), ref, s)
        res[name] = mq.result()
        print(name, json.dumps(res[name]), flush=True)
    (Path(a.out) / "emulated.json").write_text(json.dumps(res, indent=1))


def write_ids(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, local_files_only=True).eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, group in eval_sets(tok, hf, a).items():
        for stem, s in group.items():
            v = s.tolist()
            (out / f"{stem}.ids").write_text(f"{v[0]}\n{' '.join(map(str, v[1:]))}\n")


@torch.no_grad()
def score(a):
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(a.threads)
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, local_files_only=True).eval()
    res = {}
    for name in ("wiki", "prompts"):
        mt = Metrics()
        for f in sorted(Path(a.ids).glob("*.ids")):
            if f.stem.startswith("wiki") != (name == "wiki"):
                continue
            lines = f.read_text().split("\n")
            s = torch.tensor([int(lines[0])] + [int(t) for t in lines[1].split()])
            lg = torch.from_numpy(np.fromfile(Path(a.logits) / f"{f.stem}.logits.f32", "<f4")).reshape(len(s) - 1, -1)
            mt.add(lg, hf(s[None]).logits[0, :-1], s)
        res[name] = mt.result()
        print(name, json.dumps(res[name]), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "ids", "score"])
    p.add_argument("--model", required=True, help="local Hugging Face snapshot directory")
    p.add_argument("--wiki-train")
    p.add_argument("--wiki-test")
    p.add_argument("--out", help="build: output directory; ids: directory for the ids files")
    p.add_argument("--dxcc", default="dxcc")
    p.add_argument("--method", default="plus")
    p.add_argument("--ncal", type=int, default=48)
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--layers", type=int, help="build only the first N layers (timing runs)")
    p.add_argument("--reference", help="build: compare every group with this earlier build and emulate with its tensors")
    p.add_argument("--bits-map", help="build: weight width per group (JSON file or glob=width list, e.g. '*=6,head=8')")
    p.add_argument("--imatrix", help="build: llama.cpp importance matrix (GGUF or legacy .dat) for the weight quantizer")
    p.add_argument("--imatrix-out", help="build: write the calibration inputs' importance matrix here (.gguf or .dat)")
    p.add_argument("--rotate", choices=["fold", "fold-signed", "search"], help="build: fold = offline residual-stream "
                   "Hadamard (fold-signed adds random signs; no runtime change); search = per-group input rotation "
                   "(experimental, needs host rotation)")
    p.add_argument("--rotate-down", choices=["search"], help="build: rotate the down input on the NPU (searched "
                   "Hadamard blocks per layer, exact W2 rotation graphs, two-plane input; pack/quant.json version 3)")
    p.add_argument("--down-block-max", type=int, default=2048, help="build: largest --rotate-down block")
    p.add_argument("--down-graph", type=int, default=2048, help="build: --rotate-down graph width (channels per call)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--device", default="cpu", help="build: torch device for the emulated model (e.g. cuda); the "
                   "FP32 references stay on the CPU and dxcc always runs on the CPU")
    p.add_argument("--ids", help="score: directory with the ids files")
    p.add_argument("--logits", help="score: directory with <stem>.logits.f32")
    p.add_argument("--json", help="score: write the result here")
    a = p.parse_args()
    {"build": build, "ids": write_ids, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
