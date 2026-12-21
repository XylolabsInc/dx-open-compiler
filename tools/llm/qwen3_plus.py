# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build a Qwen3 pack for dx-open-runtime with `dxcc compile --plus`, and measure packs.

  build   FP32 checkpoint -> one ONNX model and one calibration set per projection group, the
          inputs captured with every earlier group already running in the device arithmetic ->
          `dxcc compile --plus` -> graphs/ (l00_qkv.dxnn ... head18.dxnn) and pack/ (the runtime's
          host files, "zoo" layout: per-channel input scales, per-token gains, head scales).
          Then scores the emulated pack against FP32 on WikiText-2 (8 x 512) and the chat prompts.
          --bits-map gives each group a weight width (8, 6, 4 or 2; packed below 8), --imatrix a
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
  ids     writes the same evaluation sequences as ids files for `dx_open_llm --trace`.
  score   KL and top-1 against FP32 for logits traced on a module (<stem>.logits.f32 files).

`build --device cuda` runs the emulated model on a GPU (FP64 integer products, FP32 without TF32);
dxcc and the FP32 references stay on the CPU.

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
# Chat calibration prompts (--calib-chat), disjoint from EVAL: the same languages and kinds of task.
CHAT_CAL = (
    "Explain in two sentences what photosynthesis does for a plant.",
    "Give three tips for writing a clear email to a busy colleague.",
    "What is the difference between weather and climate?",
    "Summarize the plot of a heist movie in three sentences.",
    "Why do metals conduct electricity well? Keep it short.",
    "List four common causes of a car engine overheating.",
    "Translate 'Where is the train station?' into Spanish and French.",
    "Describe how a refrigerator keeps food cold.",
    "서울에서 부산까지 KTX로 얼마나 걸리나요?",
    "김치를 처음 담그는 사람에게 주의할 점을 세 가지 알려 주세요.",
    "광합성이 무엇인지 초등학생에게 설명해 주세요.",
    "좋은 수면 습관을 세 가지만 추천해 주세요.",
    "Calculate 125 + 378 - 96 and show the steps.",
    "A train travels 180 km in 2.5 hours. What is its average speed?",
    "Solve for x: 3x + 7 = 31.",
    "What is 15% of 260? Explain briefly.",
    "Is 221 a prime number? Show how you checked.",
    "Convert 3/8 to a decimal and a percentage.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Write a JavaScript function that removes duplicate values from an array.",
    "Write SQL that returns the five most recent rows from a table named events.",
    "Explain what a Python list comprehension is, with one example.",
    "Write a bash one-liner that counts the lines in every .txt file in a folder.",
    "Write a C function that swaps two integers through pointers.",
)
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

    def layer_parts(self, i, hidden, lens, until=None):
        """Run layer i over sequences of the given lengths, stacked ([sum(lens), D]; each starts at
        position 0); stop and return the input of group `until` if given."""
        lay = self.layers[i]
        x = self.rms(hidden, lay["in_norm"])
        if until == "qkv":
            return x
        qkv = self.project(f"l{i:02}_qkv", lay["qkv"], x)
        starts = np.cumsum([0] + list(lens[:-1])).tolist()
        att = torch.cat([self.attention(i, qkv[s:s + n], n) for s, n in zip(starts, lens)])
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
            hidden = self.layer_parts(i, hidden, [n])
        return self.project("head", self.head_w, self.rms(hidden, self.final_norm))


# ------------------------------------------------------------------------------- data
def wiki(tok, path, nseq, seqlen, offset=0):
    ids = tok(Path(path).read_text(), return_tensors="pt").input_ids[0]
    return list(ids[offset:offset + nseq * seqlen].view(nseq, seqlen))


@torch.no_grad()
def chat_seqs(tok, hf, count, new_tokens, cache=None):
    """The first `count` CHAT_CAL prompts in the chat template, each answered greedily by the FP model
    (up to `new_tokens`); every prompt and answer stays its own calibration sequence, starting at
    position 0 like the evaluation prompts. (Packing them into --seqlen rows put many template starts
    in the middle of long rows and made the builds worse.) `cache` (a text file: one header line, then
    one sequence per line) skips the generation on a rerun."""
    if count > len(CHAT_CAL):
        raise SystemExit(f"--calib-chat: at most {len(CHAT_CAL)} prompts")
    header = f"qwen3_plus chat-calibration v2 batched prompts={count} new_tokens={new_tokens} vocab={len(tok)}"
    if cache is not None and Path(cache).exists():
        lines = Path(cache).read_text().split("\n")
        if lines[0] == header:
            return [torch.tensor([int(t) for t in line.split()]) for line in lines[1:] if line.strip()]
    prompts = []
    for text in CHAT_CAL[:count]:
        out = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False, return_dict=False)
        prompts.append(torch.tensor(out["input_ids"] if hasattr(out, "keys") else out).reshape(-1))
    # one left-padded batch: a few hundred decode steps instead of one per prompt and token
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    width = max(p.numel() for p in prompts)
    ids = torch.full((count, width), pad, dtype=torch.long)
    mask = torch.zeros((count, width), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, width - p.numel():], mask[i, width - p.numel():] = p, 1
    full = hf.generate(ids.to(hf.device), attention_mask=mask.to(hf.device), max_new_tokens=new_tokens,
                       do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad).cpu()
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    seqs = []
    for i, p in enumerate(prompts):
        answer = full[i, width:].tolist()
        end = next((j + 1 for j, t in enumerate(answer) if t in stop), len(answer))
        seqs.append(torch.cat([p, torch.tensor(answer[:end], dtype=torch.long)]))
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(header + "\n" + "".join(" ".join(map(str, q.tolist())) + "\n" for q in seqs))
    return seqs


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
        for k, v in table.items():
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
    bad = {n: b for n, b in out.items() if b not in (2, 4, 6, 8)}
    if bad:
        raise SystemExit(f"--bits-map: widths must be 2, 4, 6 or 8: {bad}")
    return out


# ------------------------------------------------------------------------------- rotation (experimental)
INV_UNIT, OFF_UNIT = 127.498046875, -0.5019378662109375
GRIDS = {8: (-127, 127), 6: (-32, 31), 4: (-8, 7), 2: (-2, 1)}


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


def search_rotation(x, w, bits, seeds=3, tokens=2048, rows=8192):
    """The rotation (or None) with the least rounded output error over block sizes and sign draws."""
    k = w.shape[1]
    xs = x[torch.linspace(0, x.shape[0] - 1, min(tokens, x.shape[0])).long()].float()
    ws = w[torch.linspace(0, w.shape[0] - 1, min(rows, w.shape[0])).long()].float() if w.shape[0] > rows else w.float()
    y = xs @ ws.t()
    best = (rotation_error(xs, ws, y, bits), None)
    top = k & (-k)
    blocks = [b for b in (64, 128, 256, 512, 1024, 2048, 4096) if b <= top and k % b == 0]
    for b in blocks:
        for seed in [None] + list(range(seeds)):
            signs = None if seed is None else np.random.default_rng(1000 + seed).integers(0, 2, k).astype(bool)
            r = Rotation(k, b, signs)
            e = rotation_error(r(xs), r(ws), y, bits)
            if e < best[0]:
                best = (e, r)
    return best[1]


def imatrix_module():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import imatrix
    return imatrix


def load_imatrix(path):
    mod = imatrix_module()
    return mod, mod.read(path)


def calibration_note(a):
    note = f"{Path(a.wiki_train).name}: {a.ncal} x {a.seqlen} tokens from token 1000"
    if getattr(a, "chat_seqs", 0):
        note += (f"; chat: {a.calib_chat} prompts answered greedily (up to {a.calib_chat_tokens} new tokens),"
                 f" {a.chat_seqs} separate sequences, {a.chat_tokens} tokens")
    return note


def default_build(a):
    """No width map, importance matrix, rotation or chat calibration: the old byte-identical build."""
    return a.widths is None and a.im is None and not a.rotate and not a.calib_chat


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
    key = None if default_build(a) else json.dumps(
        {"bits": a.widths[name] if a.widths else 8, "imatrix": a.im.sha256 if a.im is not None else None,
         **({"calibration": calibration_note(a)} if a.calib_chat else {}),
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
    if default_build(a):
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
    if a.widths is not None or a.im is not None or a.rotate:
        write_quant_json(a, m, out)


def write_quant_json(a, m, out):
    """pack/quant.json: the weight width of every group (dx-open-runtime checks the graphs against it)."""
    shapes = {"qkv": (m.D, (m.H + 2 * m.KV) * m.hd), "o": (m.H * m.hd, m.D), "mlp_in": (m.D, 2 * m.F), "mlp_out": (m.F, m.D)}
    widths = a.widths or {n: 8 for n in group_names(m.L)}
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
    (out / "quant.json").write_text(json.dumps(js, indent=1) + "\n")


def build_layer(a, m, i, hidden, lens):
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
    starts = np.cumsum([0] + list(lens[:-1])).tolist()
    att = torch.cat([m.attention(i, qkv[s:s + n], n) for s, n in zip(starts, lens)])
    del qkv
    hidden = hidden + group("o", att)
    del att
    gu = group("mlp_in", m.rms(hidden, lay["post_norm"]))
    prod = F.silu(gu[:, :m.F]) * gu[:, m.F:]
    del gu
    return hidden + group("mlp_out", prod)


@torch.no_grad()
def build(a):
    global DEV
    torch.set_num_threads(a.threads)
    DEV = torch.device(a.device)
    if DEV.type == "cuda":
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    m = Qwen3(a.model)
    a.widths = bits_map(a.bits_map, m.L)
    a.imx, a.im = load_imatrix(a.imatrix) if a.imatrix else (None, None)
    if a.rotate and a.im is not None:
        raise SystemExit("--rotate with --imatrix: the importance of rotated inputs is not a diagonal; use one of them")
    a.rotations = {}
    m.to(DEV)
    a.fold = fold_rotation(m, signed=a.rotate == "fold-signed") if a.rotate in ("fold", "fold-signed") else None
    if a.imatrix_out:
        a.imx = a.imx or imatrix_module()
        a.collected = a.imx.Imatrix()
    cal = torch.stack(wiki(tok, a.wiki_train, a.ncal, a.seqlen, offset=1000))
    lens, ids = [a.seqlen] * cal.shape[0], [cal.reshape(-1)]
    a.chat_seqs = a.chat_tokens = 0
    if a.calib_chat:
        chats = chat_seqs(tok, m.hf, a.calib_chat, a.calib_chat_tokens, Path(a.out) / "calib_chat.ids")
        a.chat_seqs, a.chat_tokens = len(chats), sum(c.numel() for c in chats)
        lens += [c.numel() for c in chats]
        ids += chats
        print(f"chat calibration: {a.chat_seqs} separate sequences, {a.chat_tokens} tokens", flush=True)
    hidden = m.embed16[torch.cat(ids).to(DEV)]
    t0 = time.time()
    layers = range(m.L) if a.layers is None else range(a.layers)
    for i in layers:
        hidden = build_layer(a, m, i, hidden, lens)
        print(f"layer {i} done at {time.time() - t0:.0f}s", flush=True)
    if a.layers is not None:
        return
    xf = m.rms(hidden, m.final_norm)
    collect_importance(a, "head", xf)
    m.npu["head"] = compile_rotated(a, "head", m.head_w, xf, split=SHARD)
    write_pack(a, m)
    if a.imatrix_out:
        a.collected.datasets = [Path(a.wiki_train).name] + (["qwen3_plus chat"] if a.chat_seqs else [])
        a.collected.chunk_count, a.collected.chunk_size = a.ncal + a.chat_seqs, a.seqlen
        writer = a.imx.write_dat if str(a.imatrix_out).endswith(".dat") else a.imx.write_gguf
        writer(a.collected, a.imatrix_out)
    shutil.rmtree(Path(a.out) / "tmp", ignore_errors=True)
    res = {"method": a.method, "cal_sequences": a.ncal + a.chat_seqs, "build_seconds": time.time() - t0}
    sets = eval_sets(tok, m.hf, a)
    for name, group in sets.items():
        mq, mf = Metrics(), Metrics()
        for s in group.values():
            ref = m.hf(s[None]).logits[0, :-1]
            mq.add(m.logits(s)[:-1].cpu(), ref, s)
        res[name] = mq.result()
        print(name, json.dumps(res[name]), flush=True)
    (Path(a.out) / "emulated.json").write_text(json.dumps(res, indent=1))


@torch.no_grad()
def write_chat_ids(a):
    """Write --out/calib_chat.ids for a later build with the same --calib-chat and --calib-chat-tokens
    (generation on a GPU takes seconds; --device cuda)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, local_files_only=True).eval().to(a.device)
    seqs = chat_seqs(tok, hf, a.calib_chat or len(CHAT_CAL), a.calib_chat_tokens, Path(a.out) / "calib_chat.ids")
    print(f"chat calibration: {len(seqs)} sequences, {sum(q.numel() for q in seqs)} tokens in {Path(a.out) / 'calib_chat.ids'}")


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
    p.add_argument("cmd", choices=["build", "ids", "score", "chat-ids"])
    p.add_argument("--model", required=True, help="local Hugging Face snapshot directory")
    p.add_argument("--wiki-train")
    p.add_argument("--wiki-test")
    p.add_argument("--out", help="build: output directory; ids: directory for the ids files; chat-ids: the build's --out")
    p.add_argument("--dxcc", default="dxcc")
    p.add_argument("--method", default="plus")
    p.add_argument("--ncal", type=int, default=48)
    p.add_argument("--calib-chat", type=int, default=0, help="build: also calibrate on this many chat prompts (up to "
                   f"{len(CHAT_CAL)}), answered greedily by the FP model, each its own sequence")
    p.add_argument("--calib-chat-tokens", type=int, default=160, help="build: new tokens per chat calibration answer")
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--layers", type=int, help="build only the first N layers (timing runs)")
    p.add_argument("--reference", help="build: compare every group with this earlier build and emulate with its tensors")
    p.add_argument("--bits-map", help="build: weight width per group (JSON file or glob=width list, e.g. '*=6,head=8')")
    p.add_argument("--imatrix", help="build: llama.cpp importance matrix (GGUF or legacy .dat) for the weight quantizer")
    p.add_argument("--imatrix-out", help="build: write the calibration inputs' importance matrix here (.gguf or .dat)")
    p.add_argument("--rotate", choices=["fold", "fold-signed", "search"], help="build: fold = offline residual-stream "
                   "Hadamard (fold-signed adds random signs; no runtime change); search = per-group input rotation "
                   "(experimental, needs host rotation)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--device", default="cpu", help="build: torch device for the emulated model (e.g. cuda); the "
                   "FP32 references stay on the CPU and dxcc always runs on the CPU")
    p.add_argument("--ids", help="score: directory with the ids files")
    p.add_argument("--logits", help="score: directory with <stem>.logits.f32")
    p.add_argument("--json", help="score: write the result here")
    a = p.parse_args()
    {"build": build, "ids": write_ids, "score": score, "chat-ids": write_chat_ids}[a.cmd](a)


if __name__ == "__main__":
    main()
