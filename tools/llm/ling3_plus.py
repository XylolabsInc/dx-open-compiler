# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build a Ling-3.0-tiny (bailing_hybrid) pack for the DX-M1: NPU graphs for every projection, the
feed-forward blocks and the LM head, and the host tensors around them.

  build   ling3_plus.py build --ckpt DIR --out DIR [--rotate fold] [--bits-map MAP] [--imatrix FILE]
                              [--layers N] [--slots S] [--wiki-train FILE] [--ncal N] [--seqlen T]
  check   ling3_plus.py check --out DIR --sim BIN     every graph in dxcc-sim against the build's
                                                      own emulation of it (inputs saved by build)
  export  ling3_plus.py export --ckpt DIR --out DIR   ling3.json for dx-open-runtime's ling3::device,
                                                      hf/ (its host tensors), slot specs and patches,
                                                      check/<graph>.x.f32 and .y_emu.f32 pairs
  selftest ling3_plus.py selftest --ckpt DIR          FP64: absorbed MLA = explicit MLA; the fold
                                                      leaves a KDA mixer and the router unchanged

The model (24 layers, hidden 1536): layer i mixes tokens with MLA when (i + 1) % 4 == 0 and with
KDA (Kimi Delta Attention, 16 heads of 128) otherwise; layer 0 has a SwiGLU of 4608 and layers 1-23
an MoE of 128 SwiGLU experts of 512 (sigmoid router with an expert bias, 4 of 8 groups, top 8,
x2.5) plus one shared expert of 512.

Graphs per layer (graphs/):
  KDA  lNN_qkv  q|k|v|f|g|b projections, 1536 -> 10256      lNN_o     o_proj, 2048 -> 1536
  MLA  lNN_qa   q_a|kv_a|g, 1536 -> 848                     lNN_qb    q_b with W_UK folded in,
       lNN_o    dense, 2048 -> 1536                                   256 -> 16 x (512 + 64)
  FFN  l00_mlp  the layer-0 SwiGLU (ffn2 graph)
       lNN_router.dxnn  the layer-NN MoE router (dxcc moe-router, 1536 -> 128 masked weights)
       lNN_experts/  the 128 routed experts and the shared expert (the last entry, "shared"): one
                     ffn2 graph, table.bin and index.json (dxcc expert-table); with --slots S also
                     slots.dxnn (dxcc expert-slots)
       moe_combine.dxnn  shared MoE weighted expert combine (dxcc moe-combine, 13888 -> 1536)
  Packed weights need whole groups of 64 outputs, so the 16 b rows of lNN_qkv and the 16 g rows
  of lNN_qa are a separate W8 shard (lNN_qkv_tail, lNN_qa_tail) after the packed rows.
  head00 .. head19  the LM head in shards of 8192 rows
Projection groups are single-plane graphs of `dxcc compile --plus` (host per-token gain);
feed-forward blocks are two-plane `dxcc ffn2` graphs (hi + lo / 256 planes on one input step per
layer, so every expert of a layer reads the same input and shares one command stream).

Host (pack/, FP32 little-endian unless noted): embed.f32 [V, H] (rotated), per layer the router
(gate.f32 [128, H], expert_bias.f32), KDA conv taps (conv.f32 [3, 2048, 4]), A_log, dt_bias,
o_norm; MLA q_a and kv_a norms and W_UV (wuv.f32 [16, 128, 512]); final norm gains are folded.

Recipe (defaults): --rotate fold rotates the residual stream by blockdiag(3 x H512) (sign-free
Walsh-Hadamard) and folds every RMSNorm gain into the rows that read it, the router included;
the model computes the same function in FP32. Weights: GPTQ with an MSE clip on the Hessian
diagonal (`dxcc compile --plus` for projections, the same per-row GPTQ for the feed-forward
blocks, each expert on the calibration rows routed to it, with a down-projection smoothing folded
into the up rows and a per-row bias correction), routed experts W4, the rest W6 (the shared expert shares its table's width, or has a graph of its own with --shared-bits). --bits-map overrides per graph ("*_experts=4,head=4,*=6" style globs, first match wins,
or a JSON {"default": W, "groups": {...}}). Widths: 2, 4, 6 and 8; a W5 entry is refused (this
builder has no W5 or W7 path yet).

Calibration: --ncal sequences of --seqlen tokens of --wiki-train (a text file) or WikiText-2
train from `datasets`. Every graph is quantized on its inputs with all earlier graphs already
running in their emulated device arithmetic. --device cuda runs the expert quantization and the
exact emulations on a GPU, and --mixer-threads N the KDA and MLA mixers in N threads. Eight layers
matched the host build byte for byte except four FP32 bias values, 1 to 4 units apart in the last
place, which the device's FP24 truncation makes equal. --layers N builds the first N layers (no head;
--head adds one on layer N's output to check its form).

Tokenizing calibration text needs the Python package tokenizers<1: 1.0.0 has no Tokenizer.encode.
"""
import argparse
import fnmatch
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffn2  # noqa: E402
import wq  # noqa: E402
from qwen3_plus import Npu, conv_model, hadamard, r15, t15  # noqa: E402

LB = -5.0       # kda_lower_bound
K_PLANES = 256.0
SHARD = 8192
HR = 2.0        # two-plane input grid: twice the calibration maximum
GiB = 1 << 30


# ------------------------------------------------------------------------------- checkpoint
class Ckpt:
    def __init__(self, path):
        from safetensors import safe_open
        self.path = Path(path)
        self.cfg = json.loads((self.path / "config.json").read_text())
        c = self.cfg
        if c.get("model_type") != "bailing_hybrid" or not c.get("no_kda_lora") or c.get("kda_lower_bound") != LB:
            raise SystemExit("expected a Ling-3.0 bailing_hybrid checkpoint (no KDA LoRA, lower bound -5)")
        self.map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self._open, self._h = safe_open, {}

    def get(self, name):
        f = self.map[name]
        if f not in self._h:
            self._h[f] = self._open(str(self.path / f), framework="pt")
        return self._h[f].get_tensor(name).to(torch.float32)

    def layer(self, i):
        pre = f"model.layers.{i}."
        return {k[len(pre):]: self.get(k) for k in self.map if k.startswith(pre) and ".experts." not in k}

    def experts(self, i, e):
        p = f"model.layers.{i}.mlp.experts.{e}."
        return torch.cat([self.get(p + "gate_proj.weight"), self.get(p + "up_proj.weight")]), self.get(p + "down_proj.weight")


def is_mla(i, cfg):
    g, n = cfg["layer_group_size"], cfg["num_hidden_layers"]
    return (i + 1) % g == 0 or i >= n // g * g


# The lNN_qb rows: all heads' latents, then all heads' rope rows (mla_core reads them so). ling3.json
# names the order because the runner cannot see it in the graphs.
MLA_Q_ROWS = "latents_then_rope"


# ------------------------------------------------------------------------------- host arithmetic
def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def l2n(x, eps=1e-6):
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps)


class OneThread:
    """Run the host token mixers on one intra-op thread: multi-threaded reductions over their 4-D
    tensors crashed this torch build on a many-core host, and the mixers are small."""

    def __enter__(self):
        self.n = torch.get_num_threads()
        torch.set_num_threads(1)

    def __exit__(self, *exc):
        torch.set_num_threads(self.n)


def conv_silu(x, w):
    """Causal depthwise conv over [B, T, C] with taps w [C, 1, K] (tap K-1 on the newest token), then silu."""
    k, t = w.shape[-1], x.shape[1]
    full = F.pad(x, (0, 0, k - 1, 0))
    return F.silu(sum(full[:, j:j + t] * w[:, 0, j] for j in range(k)))


def kda_core(p, y, b, t, nh, d):
    """KDA token mixing from the fused projection y [B*T, 5*nh*d + nh] to the o_proj input [B*T, nh*d]."""
    n = nh * d
    q, k, v, f, g, bl = y.view(b, t, -1).split([n, n, n, n, n, nh], -1)
    q, k, v = conv_silu(q, p["q_conv"]), conv_silu(k, p["k_conv"]), conv_silu(v, p["v_conv"])
    shp = (b, t, nh, d)
    decay = LB * torch.sigmoid(p["A_log"].exp().view(nh, 1) * (f.reshape(shp) + p["dt_bias"].view(nh, d)))
    beta = torch.sigmoid(bl)
    qn, kn, v = l2n(q.reshape(shp)) * d ** -0.5, l2n(k.reshape(shp)), v.reshape(shp)
    S = y.new_zeros(b, nh, d, d)
    outs = []
    for i in range(t):
        S = S * decay[:, i].exp()[..., None]
        u = (kn[:, i, :, :, None] * S).sum(-2)
        S = S + (beta[:, i, :, None] * kn[:, i])[..., None] * (v[:, i] - u)[..., None, :]
        outs.append((qn[:, i, :, :, None] * S).sum(-2))
    o = rms(torch.stack(outs, 1), p["o_norm"]) * torch.sigmoid(g.reshape(shp))
    return o.reshape(b * t, n)


def rope_cs(t, dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    fr = torch.arange(t).float()[:, None] * inv[None]
    emb = torch.cat([fr, fr], -1)
    return emb.cos(), emb.sin()


def rope_interleave(x, cos, sin):
    s = x.shape
    x = x.reshape(*s[:-1], s[-1] // 2, 2).transpose(-1, -2).reshape(s)
    h = s[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin


def mla_core(p, qa, qb, b, t, cfg):
    """Absorbed MLA from the q_a|kv_a|g output qa [B*T, 848] and the q_b' output qb [B*T, nh*(512+64)]:
    scores q_abs . c + q_rope . k_rope over the normed latent c, the latent context through W_UV,
    times the head gate. Returns the dense input [B*T, nh*128]."""
    nh, r, kvr, vd = cfg["num_attention_heads"], cfg["qk_rope_head_dim"], cfg["kv_lora_rank"], cfg["v_head_dim"]
    ql = cfg["q_lora_rank"]
    c = rms(qa[:, ql:ql + kvr], p["kv_a_norm"]).view(b, t, kvr)
    cos, sin = rope_cs(t, r, cfg["rope_theta"])
    kr = rope_interleave(qa[:, ql + kvr:ql + kvr + r].view(b, t, r), cos, sin)
    gate = torch.sigmoid(qa[:, ql + kvr + r:]).view(b, t, nh)
    q_abs = qb[:, :nh * kvr].view(b, t, nh, kvr).transpose(1, 2)               # [B, H, T, 512]
    q_rope = rope_interleave(qb[:, nh * kvr:].view(b, t, nh, r).transpose(1, 2), cos, sin)
    att = (q_abs @ c[:, None].transpose(-1, -2) + q_rope @ kr[:, None].transpose(-1, -2)) * p["scale"]
    mask = torch.ones(t, t, dtype=torch.bool).tril()
    att = att.masked_fill(~mask, float("-inf")).softmax(-1)
    ctx = att @ c[:, None]                                                      # [B, H, T, 512]
    o = torch.einsum("bhtc,hvc->bthv", ctx, p["wuv"]) * gate[..., None]
    return o.reshape(b * t, nh * vd)


def route(x, gw, bias, cfg):
    """(ids [N, k], weights [N, k]) of the publisher's sigmoid router with the group limit."""
    s = torch.sigmoid(x.float() @ gw.t())
    key = s + bias
    n, g = key.shape[0], cfg["n_group"]
    gs = key.view(n, g, -1).topk(2, -1)[0].sum(-1)
    gm = torch.zeros_like(gs).scatter_(1, gs.topk(cfg["topk_group"], -1, sorted=False)[1], 1.0).bool()
    key = key.masked_fill(~gm[:, :, None].expand(n, g, key.shape[1] // g).reshape(n, -1), float("-inf"))
    ids = key.topk(cfg["num_experts_per_tok"], -1)[1]
    w = s.gather(1, ids)
    return ids, w / (w.sum(-1, keepdim=True) + 1e-20) * cfg["routed_scaling_factor"]


# ------------------------------------------------------------------------------- rotation
def rotation(d, block=512):
    if d % block:
        raise SystemExit(f"hidden {d} is not a multiple of the rotation block {block}")
    return torch.block_diag(*([hadamard(block).double()] * (d // block)))


def fold_layer(p, R, mla, moe):
    """Fold the input and post-attention norm gains into their readers and rotate every residual
    reader ((W * g) @ R) and writer (R^T @ W) of one layer, in place."""
    rd = lambda w, g: ((w.double() * g.double()[None, :]) @ R).float()
    wr = lambda w: (R.t() @ w.double()).float()
    g1, g2 = p.pop("input_layernorm.weight"), p.pop("post_attention_layernorm.weight")
    readers = (["q_a_proj", "kv_a_proj_with_mqa", "g_proj"] if mla else ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj"])
    for n in readers:
        p[f"attention.{n}.weight"] = rd(p[f"attention.{n}.weight"], g1)
    o = "attention.dense.weight" if mla else "attention.o_proj.weight"
    p[o] = wr(p[o])
    mlp = "mlp.shared_experts." if moe else "mlp."
    for n in ("gate_proj", "up_proj"):
        p[f"{mlp}{n}.weight"] = rd(p[f"{mlp}{n}.weight"], g2)
    p[f"{mlp}down_proj.weight"] = wr(p[f"{mlp}down_proj.weight"])
    if moe:
        p["mlp.gate.weight"] = rd(p["mlp.gate.weight"], g2)
    return g2


# ------------------------------------------------------------------------------- widths
def group_names(cfg, layers, own_shared=False):
    names = []
    for i in range(layers):
        names += [f"l{i:02}_qa", f"l{i:02}_qb", f"l{i:02}_o"] if is_mla(i, cfg) else [f"l{i:02}_qkv", f"l{i:02}_o"]
        names += ["l00_mlp"] if i < cfg["first_k_dense_replace"] else [f"l{i:02}_experts"] + [f"l{i:02}_shared"] * own_shared
    return names + ["head"]


def bits_map(spec, names):
    """Width per graph: defaults (experts 4, the rest 6), then the map (glob=width list, first
    match wins, or a JSON file {"default": W, "groups": {glob: W}})."""
    rules = [("*_experts", 4), ("*", 6)]
    if spec:
        if Path(spec).is_file():
            js = json.loads(Path(spec).read_text())
            user = list((js.get("groups") or js.get("bits") or {}).items()) + ([("*", js["default"])] if "default" in js else [])
        else:
            user = [tuple(x.strip().split("=")) for x in spec.split(",") if x.strip()]
        rules = [(p, int(b)) for p, b in user] + rules
    out = {}
    for n in names:
        out[n] = next(b for p, b in rules if fnmatch.fnmatchcase(n, p))
    if any(b == 5 for b in out.values()):
        raise SystemExit("--bits-map: this builder has no W5 path yet")
    bad = {n: b for n, b in out.items() if b not in (2, 4, 6, 8)}
    if bad:
        raise SystemExit(f"--bits-map: widths must be 2, 4, 6 or 8: {bad}")
    return out


# ------------------------------------------------------------------------------- importance
class Importance:
    """Per-input-channel importance from a llama.cpp imatrix (GGUF or .dat), by graph."""

    NAMES = {"qkv": ["attn_q", "attn_k", "attn_v", "ssm_f_a", "ssm_g_a", "ssm_beta"], "qa": ["attn_q_a", "attn_kv_a_mqa", "attn_gate"],
             "qb": ["attn_q_b"], "o": ["attn_output"], "mlp13": ["ffn_gate", "ffn_up"], "mlp2": ["ffn_down"],
             "sh13": ["ffn_gate_shexp", "ffn_up_shexp"], "sh2": ["ffn_down_shexp"]}

    def __init__(self, path):
        import imatrix
        self.im = imatrix.read(path)

    def _v(self, name):
        s, c = self.im.sums[name], self.im.counts[name]
        v = s / np.clip(c, 1e-30, None)[:, None]
        v[c == 0] = 1.0
        return v

    def group(self, i, kind):
        vs = [self._v(f"blk.{i}.{n}.weight")[0] for n in self.NAMES[kind] if f"blk.{i}.{n}.weight" in self.im.sums]
        if len(vs) != len(self.NAMES[kind]):
            raise SystemExit(f"--imatrix: layer {i} has no entries for {self.NAMES[kind]}")
        return np.mean(vs, 0)

    def experts(self, i):
        b = f"blk.{i}."
        return ((self._v(b + "ffn_gate_exps.weight") + self._v(b + "ffn_up_exps.weight")) / 2, self._v(b + "ffn_down_exps.weight"))

    def ref(self):
        return self.im.ref()


# ------------------------------------------------------------------------------- GPTQ
@torch.no_grad()
def gptq_batched(W, H, s, lo, hi, damp=0.01, block=128):
    """wq.gptq for E independent matrices at once: W [E, N, K], H [E, K, K], s [E, N] (float64);
    activation order per matrix, damping 0.01, blocks of 128 columns. Returns the codes [E, N, K]."""
    E, N, K = W.shape
    W, H = W.clone(), H.clone()
    dead = torch.diagonal(H, dim1=1, dim2=2) == 0
    ei, ki = dead.nonzero(as_tuple=True)
    H[ei, ki, ki] = 1
    W.masked_fill_(dead[:, None, :], 0)
    perm = torch.argsort(torch.diagonal(H, dim1=1, dim2=2), dim=1, descending=True)
    W = torch.gather(W, 2, perm[:, None, :].expand(E, N, K))
    H = torch.gather(torch.gather(H, 1, perm[:, :, None].expand(E, K, K)), 2, perm[:, None, :].expand(E, K, K))
    H = H + damp * torch.diagonal(H, dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(K, dtype=H.dtype, device=H.device)[None]
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1, Hi = W[:, :, i1:i2].clone(), Hinv[:, i1:i2, i1:i2]
        Q1, E1 = torch.zeros_like(W1), torch.zeros_like(W1)
        for i in range(i2 - i1):
            q = torch.clamp(torch.round(W1[:, :, i] / s), lo, hi)
            Q1[:, :, i] = q
            e = (W1[:, :, i] - q * s) / Hi[:, i, i][:, None]
            W1[:, :, i:] -= e[:, :, None] * Hi[:, i, i:][:, None, :]
            E1[:, :, i] = e
        Q[:, :, i1:i2] = Q1
        if i2 < K:
            W[:, :, i2:] -= E1 @ Hinv[:, i1:i2, i2:]
    return torch.gather(Q, 2, torch.argsort(perm, dim=1)[:, None, :].expand(E, N, K))


def f64(a, dev):
    """a (numpy or torch) as float64 on dev."""
    return a.to(dev, torch.float64) if torch.is_tensor(a) else torch.as_tensor(np.asarray(a), dtype=torch.float64).to(dev)


@torch.no_grad()
def quant_many(Ws, Xs, bits, imps=None, chunk=32, dev=torch.device("cpu")):
    """wq.quant's recipe (H = X^T X / n, optionally rescaled to an importance diagonal, MSE clip on
    the H diagonal, GPTQ) for many same-shape matrices: [(codes int8 [N, K], steps [N])]. All of it
    in float64, on dev."""
    lo, hi = wq.grid(bits)
    out = []
    for c0 in range(0, len(Ws), chunk):
        W = torch.stack([f64(w, dev) for w in Ws[c0:c0 + chunk]])
        Hs, ss = [], []
        for j, X in enumerate(Xs[c0:c0 + chunk]):
            X = f64(X, dev)
            H = X.t() @ X / X.shape[0]
            del X
            imp = None if imps is None else imps[c0 + j]
            if imp is not None:
                H = wq.with_importance(H.cpu(), imp).to(dev)
            Hs.append(H)
            ss.append(wq.mse_scale(W[j], torch.diag(H), bits))
        Q = gptq_batched(W, torch.stack(Hs), torch.stack(ss), lo, hi)
        out += [(Q[j].cpu().numpy().astype(np.int8), ss[j].cpu().numpy()) for j in range(len(Hs))]
        del W, Hs, Q
    return out


@torch.no_grad()
def smooth_search_dev(W, X, b, alphas, dev, ntok=1024):
    """wq.smooth_search's vector for host weights W and rows X on dev. The candidate vectors come
    from the host's float32 powers (a GPU rounds pow differently); their errors are scored on dev
    with float64 products, so only a near tie between two alphas could change the choice."""
    lo_q, hi_q = wq.grid(b)
    Wt = torch.from_numpy(np.asarray(W, np.float32))
    sub = X[torch.linspace(0, X.shape[0] - 1, min(ntok, X.shape[0])).long().to(dev)]
    xmax, wmax = X.abs().amax(0).cpu().clamp_min(1e-8), Wt.abs().amax(0).clamp_min(1e-8)
    Wd = Wt.to(dev)
    Y = sub.double() @ Wd.double().t()
    svs, errs = [], []
    for a in [None] + list(alphas):
        svs.append(torch.ones_like(xmax) if a is None else (xmax ** a / wmax ** (1 - a)).clamp_min(1e-5))
        sv = svs[-1].to(dev)
        Ws, Xs = Wd * sv[None, :], (sub / sv[None, :]).double()
        sc = wq.mse_scale(Ws, (Xs ** 2).mean(0).float(), b, steps=8)
        q = torch.clamp(torch.round(Ws / sc[:, None]), lo_q, hi_q) * sc[:, None]
        errs.append(((Xs @ q.double().t() - Y) ** 2).sum())
    return svs[int(torch.stack(errs).argmin())].numpy()


# ------------------------------------------------------------------------------- device emulation
# With --device cuda the build runs its exact arithmetic on the GPU: INT8 products are sums of
# integers in float64 (exact in any order) and FP24 rounding is a bit operation, so these give the
# host emulation's outputs bit for bit. Every float32 step is one IEEE operation, as on the host.
class NpuDev:
    """qwen3_plus.Npu on dev."""

    def __init__(self, npu, dev):
        self.dev = dev
        self.inv, self.off, self.in_scale = npu.inv.to(dev), npu.off.to(dev), npu.in_scale.to(dev)
        self.q, self.S, self.B = npu.q.to(dev), npu.S.to(dev), npu.B.to(dev)

    @torch.no_grad()
    def __call__(self, x, chunk=8192):
        outs = []
        for i in range(0, x.shape[0], chunk):
            xs = x[i:i + chunk].to(self.dev).float() * self.in_scale
            gain = xs.abs().amax(1, keepdim=True).clamp_min(1e-8)
            xn = xs * (1.0 / gain)
            t = r15(r15(t15(xn) * self.inv) + self.off)
            qx = torch.clamp(torch.round(t), -128, 127).double()
            acc = (qx @ self.q.t()).float()
            y = r15(r15(self.S * r15(acc)) + self.B)
            outs.append((y * gain).cpu())
        return torch.cat(outs)


class FfnDev:
    """ffn2.emulate on dev for the blocks this builder writes (host input split, PWL SiLU, one
    down slice)."""

    def __init__(self, P, dev):
        if P.get("device_split") or P.get("rows") or int(P.get("down_split", 1) or 1) != 1:
            raise SystemExit("FfnDev covers host-split, single-slice ffn2 blocks only")
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)
        self.f = P["q13"].shape[0] // 2
        self.q13, self.s13, self.q2, self.s2 = t(P["q13"]), t15(t(P["s13"])), t(P["q2"]), t15(t(P["s2"]))
        self.b13 = None if P.get("b13") is None else t15(t(P["b13"]))
        self.b2 = None if P.get("b2") is None else t15(t(P["b2"]))
        tab = t(P["silu"])
        self.br, self.sl, self.ic = tab[:15].contiguous(), tab[15:31], tab[31:47]
        self.k, self.inv = t(np.float32(P["k"])), t(np.float32(P["inv_x"]))
        self.rk = t(np.float32(1 / np.float32(P["k"])))

    def linear(self, q_in, q_w, s, b):
        acc = r15((q_in.double() @ q_w.double().t()).float())
        y = r15(s[None, :] * acc)
        return y if b is None else r15(y + b[None, :])

    @torch.no_grad()
    def __call__(self, x, chunk=8192):
        return torch.cat([self.rows(v) for v in x.float().split(chunk)])

    def rows(self, x):
        qh = torch.clamp(torch.round(x * self.inv), -127, 127)
        xh = qh / self.inv
        conv = lambda v: torch.clamp(torch.round(r15(t15(v) * self.inv)), -128, 127)
        q_hi, q_lo = conv(xh), conv(self.k * (x - xh))
        gu = r15(self.linear(q_hi, self.q13, self.s13, self.b13) + r15(self.linear(q_lo, self.q13, self.s13, self.b13) * self.rk))
        g, u = gu[:, :self.f], gu[:, self.f:]
        seg = torch.searchsorted(self.br, g.contiguous(), right=True)
        p = r15(r15(r15(self.sl[seg] * g) + self.ic[seg]) * u)
        ph = torch.clamp(torch.round(p), -128, 127)
        pl = torch.clamp(torch.round(r15(self.k * r15(p - ph))), -128, 127)
        y_hi, y_lo = self.linear(ph, self.q2, self.s2, self.b2), self.linear(pl, self.q2, self.s2, self.b2)
        return r15(y_hi + r15(y_lo * self.rk))


def by_batch(threads, b, t, call, *rows, step=4):
    """call(*chunks, bc) over batch chunks of step sequences of the [B*T, ...] tensors rows, in
    threads (each torch op on one intra-op thread); the token mixers act per sequence, so the
    result is one call's bit for bit."""
    if threads <= 1:
        return call(*rows, b)
    from concurrent.futures import ThreadPoolExecutor
    parts = [(c, min(c + step, b)) for c in range(0, b, step)]
    with ThreadPoolExecutor(threads) as ex:
        outs = list(ex.map(lambda c: call(*[r[c[0] * t:c[1] * t] for r in rows], c[1] - c[0]), parts))
    return torch.cat(outs)


# ------------------------------------------------------------------------------- graphs
class Builder:
    def __init__(self, a, cfg):
        self.a, self.cfg = a, cfg
        self.out = Path(a.out)
        for d in ("graphs", "tensors", "scales", "tmp", "check", "pack", "ffn"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        self.manifest = {"graphs": {}}
        self.rng = np.random.default_rng(0)
        self.dev = torch.device(getattr(a, "device", None) or "cpu")

    def keep_check(self, name, kind, x, extra=None):
        """Save a few input rows of a graph for `check`."""
        rows = x[torch.from_numpy(self.rng.choice(x.shape[0], min(8, x.shape[0]), replace=False))]
        np.save(self.out / "check" / f"{name}.x.npy", rows.numpy().astype(np.float32))
        rec = {"kind": kind, **(extra or {})}
        (self.out / "check" / f"{name}.json").write_text(json.dumps(rec))

    def record(self, name, files, bits, shape):
        size = sum((self.out / f).stat().st_size for f in files)
        self.manifest["graphs"][name] = {"files": files, "bits": bits, "shape": shape, "file_bytes": size,
                                         "sha256": [hashlib.sha256((self.out / f).read_bytes()).hexdigest() for f in files]}

    def compile_plus(self, name, w, x, bits, split=None, importance=None):
        """One dxcc compile --plus call; returns (graph files, emulation)."""
        a = self.a
        tmp, prefix, js = self.out / "tmp", self.out / "tensors" / name, self.out / "scales" / f"{name}.json"
        conv_model(tmp / f"{name}.onnx", w)
        np.save(tmp / f"{name}.npy", x.numpy())
        meta = {"calibration": a.calibration}
        cmd = [a.dxcc, "compile", str(tmp / f"{name}.onnx"), "--calib", str(tmp / f"{name}.npy"), "-o",
               str(self.out / "graphs" / f"{name}.dxnn"), "--plus", "plus", "--scales", str(js), "--tensors", str(prefix),
               "--bits", str(bits)]
        if split:
            cmd += ["--split", str(split)]
        if importance is not None:
            np.save(tmp / f"{name}.imp.npy", np.asarray(importance, np.float32))
            cmd += ["--importance", str(tmp / f"{name}.imp.npy")]
            meta["imatrix"] = a.im.ref()
        (tmp / f"{name}.meta.json").write_text(json.dumps(meta))
        cmd += ["--quant-meta", str(tmp / f"{name}.meta.json")]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        for f in tmp.glob(f"{name}.*"):
            f.unlink()
        files = sorted(f"graphs/{g.name}" for g in (self.out / "graphs").glob(f"{name}[0-9][0-9].dxnn" if split else f"{name}.dxnn"))
        npu = Npu(str(prefix), json.loads(js.read_text()))
        return files, (npu if self.dev.type == "cpu" else NpuDev(npu, self.dev))

    def projection(self, name, w, x, split=None, importance=None):
        """A single-plane projection (dxcc compile --plus): packed weights need whole groups of 64
        outputs, so a partial last group (the 16 b or g rows) becomes its own W8 shard. Returns the
        emulation of the shards' outputs in order."""
        bits, n = self.a.widths[name], w.shape[0]
        t0 = time.time()
        main = n - n % 64 if bits < 8 else n
        shards = [(name, slice(0, main), bits)] + ([(f"{name}_tail", slice(main, n), 8)] if main < n else [])
        files, npus, rec = [], [], []
        for sname, rows, b in shards:
            f, npu = self.compile_plus(sname, w[rows], x, b, split if sname == name else None, importance)
            files += f
            npus.append(npu)
            rec += [{"graph": g, "scales": f"scales/{sname}.json", "bits": b, "rows": None, "tensors": f"tensors/{sname}"} for g in f]
        self.record(name, files, bits, [n, int(w.shape[1])])
        self.manifest["graphs"][name]["shards"] = rec
        self.keep_check(name, "projection", x)
        print(f"{name}: W{bits} {n} x {w.shape[1]}{' + W8 tail' if main < n else ''} {time.time() - t0:.1f}s", flush=True)
        return lambda v: torch.cat([npu(v) for npu in npus], 1)

    def prep_ffn(self, dirs, w13s, w2s, xs, inv_x, bits, imps=None):
        """Two-plane ffn2 prep directories on one input step inv_x (every block reads the same input
        grid, so the gate/up input gets no smoothing): per block a SmoothQuant vector for the down
        projection, folded into the up rows (exact: up / s_d, down * s_d); per-row GPTQ of W13 on
        its rows x, then of W2 on the product of the quantized gate/up rows; and a per-row bias
        correction for both layers (the mean output error over the rows; both planes add the stored
        bias, so it holds the correction times k / (k + 1))."""
        n = len(dirs)
        imps = imps or [None] * n
        if self.dev.type != "cpu":
            return self._prep_ffn_dev(dirs, w13s, w2s, xs, inv_x, bits, imps)
        w13s, w2s, imp2s = [np.array(w, np.float32) for w in w13s], [np.array(w, np.float32) for w in w2s], []
        for j in range(n):
            f = w13s[j].shape[0] // 2
            gu0 = np.asarray(xs[j], np.float64) @ w13s[j].T.astype(np.float64)
            s_d, _ = wq.smooth_search(w2s[j], ffn2.silu(gu0[:, :f]) * gu0[:, f:], bits, wq.ALPHAS)
            w13s[j][f:] /= s_d[:, None]
            w2s[j] *= s_d[None, :]
            imp2s.append(None if imps[j] is None else imps[j][1] / s_d.astype(np.float64) ** 2)
        q13 = quant_many(w13s, xs, bits, [None if i is None else i[0] for i in imps])
        prods, inv_ps = [], []
        for (q, sw), x, w13 in zip(q13, xs, w13s):
            f = w13.shape[0] // 2
            gu = np.asarray(x, np.float64) @ (q.astype(np.float64) * sw[:, None]).T
            prod = ffn2.silu(gu[:, :f]) * gu[:, f:]
            prods.append(prod)
            inv_ps.append(float(ffn2.r15(np.float32(127.0 / max(float(np.abs(prod).max()) * HR, 1e-6)))[0]))
        q2 = quant_many(w2s, prods, bits, imp2s)
        Ps = []
        for d, w13, w2, x, prod, (q, sw13), (qd, sw2), inv_p in zip(dirs, w13s, w2s, xs, prods, q13, q2, inv_ps):
            f = w13.shape[0] // 2
            s13 = sw13 / inv_x
            s13[f:] *= inv_p
            e13 = (np.asarray(x, np.float64) @ (w13.astype(np.float64) - q.astype(np.float64) * sw13[:, None]).T).mean(0)
            e13[f:] *= inv_p
            e2 = (prod @ (w2.astype(np.float64) - qd.astype(np.float64) * sw2[:, None]).T).mean(0)
            Ps.append(self._write_ffn(d, q, s13, e13, qd, sw2, e2, inv_x, inv_p, int(w13.shape[1]), int(f), bits))
        return Ps

    def _write_ffn(self, d, q, s13, e13, qd, sw2, e2, inv_x, inv_p, dim, f, bits):
        kk = K_PLANES / (K_PLANES + 1.0)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "q13.npy", q.astype(np.float32))
        np.save(d / "s13.npy", s13.astype(np.float32))
        np.save(d / "b13.npy", (e13 * kk).astype(np.float32))
        np.save(d / "q2.npy", qd.astype(np.float32))
        np.save(d / "s2.npy", (sw2 / inv_p).astype(np.float32))
        np.save(d / "b2.npy", (e2 * kk).astype(np.float32))
        np.save(d / "silu.npy", self.silu)
        (d / "ffn2.json").write_text(json.dumps({"k": K_PLANES, "inv_x": inv_x, "inv_p": inv_p, "d": dim,
                                                 "f": f, "wbits": [bits, bits], "smooth_down": True, "bias": True}))
        return ffn2.load_dir(d)

    @torch.no_grad()
    def _prep_ffn_dev(self, dirs, w13s, w2s, xs, inv_x, bits, imps, chunk=32):
        """prep_ffn with its float64 products, Hessians and GPTQ on self.dev, in the GPTQ batches of
        the host path (entries [c0, c0 + 32)). Only rounding order differs from the host path."""
        dev, n, Ps = self.dev, len(dirs), []

        def products(x, wt, f, dtype=torch.float64, rows=8192):  # SiLU(gate) * up of x @ wt^T
            out = []
            for v in x.split(rows):
                gu = v.double() @ wt.t()
                g = gu[:, :f]
                out.append((g / (1.0 + torch.exp(-g)) * gu[:, f:]).to(dtype))
            return torch.cat(out)

        def mean_error(x, dw, rows=8192):  # mean over the rows of x @ dw^T
            return (sum((v.double() @ dw.t()).sum(0) for v in x.split(rows)) / x.shape[0]).cpu().numpy()

        for c0 in range(0, n, chunk):
            js = list(range(c0, min(c0 + chunk, n)))
            w13c, w2c = [np.array(w13s[j], np.float32) for j in js], [np.array(w2s[j], np.float32) for j in js]
            X = [torch.from_numpy(np.ascontiguousarray(xs[j], np.float32)).to(dev) for j in js]
            imp2 = []
            for i, j in enumerate(js):
                f = w13c[i].shape[0] // 2
                prod0 = products(X[i], f64(w13c[i], dev), f, torch.float32)
                s_d = smooth_search_dev(w2c[i], prod0, bits, wq.ALPHAS, dev)
                del prod0
                w13c[i][f:] /= s_d[:, None]
                w2c[i] *= s_d[None, :]
                imp2.append(None if imps[j] is None else imps[j][1] / s_d.astype(np.float64) ** 2)
            q13 = quant_many(w13c, X, bits, [None if imps[j] is None else imps[j][0] for j in js], chunk, dev)
            prods, inv_ps = [], []
            for (q, sw), x, w13 in zip(q13, X, w13c):
                f = w13.shape[0] // 2
                prod = products(x, f64(q, dev) * f64(sw, dev)[:, None], f)
                prods.append(prod)
                inv_ps.append(float(ffn2.r15(np.float32(127.0 / max(float(prod.abs().max()) * HR, 1e-6)))[0]))
            q2 = quant_many(w2c, prods, bits, imp2, chunk, dev)
            for i, j in enumerate(js):
                (q, sw13), (qd, sw2), inv_p, w13, w2 = q13[i], q2[i], inv_ps[i], w13c[i], w2c[i]
                f = w13.shape[0] // 2
                s13 = sw13 / inv_x
                s13[f:] *= inv_p
                e13 = mean_error(X[i], f64(w13, dev) - f64(q, dev) * f64(sw13, dev)[:, None])
                e13[f:] *= inv_p
                e2 = mean_error(prods[i], f64(w2, dev) - f64(qd, dev) * f64(sw2, dev)[:, None])
                Ps.append(self._write_ffn(dirs[j], q, s13, e13, qd, sw2, e2, inv_x, inv_p, int(w13.shape[1]), int(f), bits))
            del X, prods
            torch.cuda.empty_cache()
        return Ps

    def ffn_graph(self, name, w13, w2, x, imp=None):
        """A standalone two-plane feed-forward graph (layer 0, shared expert); returns its emulation."""
        bits = self.a.widths[name]
        inv_x = input_step(x)
        P = self.prep_ffn([self.out / "ffn" / name], [w13.numpy()], [w2.numpy()], [x.numpy()], inv_x, bits, [imp] if imp else None)[0]
        dst = self.out / "graphs" / f"{name}.dxnn"
        subprocess.run([self.a.dxcc, "ffn2", str(self.out / "ffn" / name), "-o", str(dst), "--bits", str(bits)], check=True,
                       stdout=subprocess.DEVNULL)
        self.record(name, [f"graphs/{name}.dxnn"], bits, [int(w13.shape[0] // 2), int(w13.shape[1])])
        self.manifest["graphs"][name].update(inv_x=inv_x, k=K_PLANES)
        self.keep_check(name, "ffn2", x, {"prep": f"ffn/{name}"})
        if self.dev.type != "cpu":
            D = FfnDev(P, self.dev)
            return lambda v: D(v.to(self.dev)).cpu()
        return lambda v: torch.from_numpy(ffn2.emulate(v.numpy(), P).astype(np.float32))

    def router_graph(self, name, layer, gw, gb, scale, x):
        """One layer's MoE router graph (dxcc moe-router): [1, H] -> [1, E] masked weights."""
        t0 = time.time()
        tmp = self.out / "tmp"
        gate_p, bias_p = tmp / f"{name}_gate.npy", tmp / f"{name}_bias.npy"
        dst = self.out / "graphs" / f"{name}.dxnn"
        np.save(gate_p, gw.numpy().astype(np.float32))
        np.save(bias_p, gb.numpy().astype(np.float32))
        subprocess.run(
            [self.a.dxcc, "moe-router", "--gate", str(gate_p), "--bias", str(bias_p), "--scale", str(scale), "-o", str(dst)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        gate_p.unlink(missing_ok=True)
        bias_p.unlink(missing_ok=True)
        self.record(name, [f"graphs/{name}.dxnn"], 16, [int(gw.shape[0]), int(gw.shape[1])])
        self.manifest["graphs"][name]["kind"] = "router"
        self.keep_check(
            name,
            "router",
            x,
            {
                "layer": layer,
                "scale": float(scale),
                "n_group": int(self.cfg["n_group"]),
                "topk_group": int(self.cfg["topk_group"]),
                "num_experts_per_tok": int(self.cfg["num_experts_per_tok"]),
            },
        )
        print(f"{name}: router {gw.shape[0]} x {gw.shape[1]} {time.time() - t0:.1f}s", flush=True)

    def combine_graph(self, name):
        """The MoE weighted expert combine graph (dxcc moe-combine): [1, 64 + (K+1)*H] -> [1, H]."""
        t0 = time.time()
        dst = self.out / "graphs" / f"{name}.dxnn"
        subprocess.run([self.a.dxcc, "moe-combine", "-o", str(dst)], check=True, stdout=subprocess.DEVNULL)
        h, k, pad = int(self.cfg["hidden_size"]), int(self.cfg["num_experts_per_tok"]), 64
        in_len = pad + (k + 1) * h
        self.record(name, [f"graphs/{name}.dxnn"], 0, [h, in_len])
        self.manifest["graphs"][name]["kind"] = "combine"
        rows = 8
        raw_w = self.rng.uniform(0.05, 1.0, size=(rows, k)).astype(np.float32)
        w = raw_w / raw_w.sum(axis=1, keepdims=True) * np.float32(self.cfg["routed_scaling_factor"])
        sample = np.zeros((rows, in_len), dtype=np.float32)
        sample[:, :k] = w
        sample[:, pad:] = self.rng.standard_normal((rows, (k + 1) * h)).astype(np.float32)
        self.keep_check(name, "combine", torch.from_numpy(sample), {"hidden": h, "top_k": k, "weight_pad": pad})
        print(f"{name}: combine {in_len} -> {h} {time.time() - t0:.1f}s", flush=True)

    def experts(self, name, i, x, ids, w, ck, shared, imp=None, imp_sh=None):
        """The routed experts of layer i and its shared expert (w13, w2): per-expert GPTQ on the rows
        routed to it (the shared expert on every row), one expert-table graph."""
        bits, E = self.a.widths[name], self.cfg["num_experts"]
        inv_x = input_step(x)
        root = self.out / "ffn" / name
        fallback = x[torch.linspace(0, x.shape[0] - 1, min(1024, x.shape[0])).long()]
        counts, w13s, w2s, xs = [], [], [], []
        for e in range(E):
            rows = (ids == e).any(1).nonzero().flatten()
            counts.append(int(rows.numel()))
            xs.append((x[rows] if rows.numel() >= 16 else fallback).numpy())
            w13, w2 = self.fold_expert(*ck.experts(i, e))
            w13s.append(w13.numpy())
            w2s.append(w2.numpy())
        # the shared expert is the table's last entry ("shared"), called like a routed one on every row
        w13s.append(shared[0].numpy())
        w2s.append(shared[1].numpy())
        xs.append(x.numpy())
        imps = None if imp is None else [(imp[0][e], imp[1][e]) for e in range(E)] + [imp_sh]
        names = [f"e{e:03}" for e in range(E)] + ["shared"]
        t0 = time.time()
        P = self.prep_ffn([root / n for n in names], w13s, w2s, xs, inv_x, bits, imps)
        print(f"{name}: {E} experts and the shared expert quantized in {time.time() - t0:.0f}s", flush=True)
        dirs = [str(root / n) for n in names]
        dst = self.out / "graphs" / name
        dst.mkdir(exist_ok=True)
        subprocess.run([self.a.dxcc, "expert-table", *dirs, "-o", str(dst / "experts.dxnn"), "--table", str(dst / "table.bin"),
                        "--index", str(dst / "index.json"), "--bits", str(bits)], check=True, stdout=subprocess.DEVNULL)
        files = [f"graphs/{name}/{f}" for f in ("experts.dxnn", "table.bin", "index.json")]
        if self.a.slots:
            ids0 = ",".join(str(e) for e in range(self.a.slots))
            subprocess.run([self.a.dxcc, "expert-slots", dirs[0], "--index", str(dst / "index.json"), "--table", str(dst / "table.bin"),
                            "--experts", ids0, "-o", str(dst / "slots.dxnn"), "--bits", str(bits)], check=True, stdout=subprocess.DEVNULL)
            files.append(f"graphs/{name}/slots.dxnn")
        self.record(name, files, bits, [E + 1, self.cfg["moe_intermediate_size"], self.cfg["hidden_size"]])
        self.manifest["graphs"][name].update(inv_x=inv_x, k=K_PLANES)
        self.manifest["graphs"][name]["routed_rows"] = {"min": min(counts), "max": max(counts), "below_16": sum(c < 16 for c in counts)}
        busy = int(np.argmax(counts))
        rows = (ids == busy).any(1).nonzero().flatten()
        self.keep_check(name, "experts", x[rows], {"expert": busy, "prep": f"ffn/{name}/e{busy:03}"})

        # a graph of its own reads the same input grid: input_step(x) again
        own = self.ffn_graph(f"l{i:02}_shared", *shared, x, imp_sh) if self.a.shared_bits else None

        def run(v, ids, w):
            out = own(v) if own else torch.from_numpy(ffn2.emulate(v.numpy(), P[E]).astype(np.float32))  # the shared expert
            for e in ids.unique().tolist():
                r, slot = (ids == e).nonzero(as_tuple=True)
                y = torch.from_numpy(ffn2.emulate(v[r].numpy(), P[e]).astype(np.float32))
                out.index_add_(0, r, y * w[r, slot, None])
            return out

        def run_dev(v, ids, w):
            # each row gets one add per expert, in the host order (experts ascending)
            dev = self.dev
            v, ids, w = v.to(dev), ids.to(dev), w.to(dev)
            out = own(v).to(dev) if own else FfnDev(P[E], dev)(v)
            for e in ids.unique().tolist():
                r, slot = (ids == e).nonzero(as_tuple=True)
                out.index_add_(0, r, FfnDev(P[e], dev)(v[r]) * w[r, slot, None])
            return out.cpu()
        return run if self.dev.type == "cpu" else run_dev


def input_step(x):
    """The two-plane input step for rows x: 127 over twice the calibration maximum, FP24-rounded."""
    return float(ffn2.r15(np.float32(127.0 / (float(x.abs().max()) * HR)))[0])


# ------------------------------------------------------------------------------- build
def calibration(a, ck):
    if a.cal_ids:
        cal = torch.tensor(json.loads(Path(a.cal_ids).read_text())["windows"])
        return cal, f"{Path(a.cal_ids).name}: {cal.shape[0]} x {cal.shape[1]} tokens"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ck.path / "tokenizer.json"))
    if hasattr(tok, "compile"):  # tokenizers 1.0 encodes only after compile()
        tok = tok.compile()
    if a.wiki_train:
        text, src = Path(a.wiki_train).read_text(), Path(a.wiki_train).name
    else:
        from datasets import load_dataset
        text, src = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"]), "wikitext-2-raw-v1 train"
    ids = tok.encode(text).ids
    stride = len(ids) // (a.ncal + 1)
    cal = torch.tensor([ids[j * stride:j * stride + a.seqlen] for j in range(a.ncal)])
    return cal, f"{src}: {a.ncal} x {a.seqlen} tokens at a stride of {stride}"


@torch.no_grad()
def build(a):
    torch.set_num_threads(a.threads)
    ck = Ckpt(a.ckpt)
    cfg = ck.cfg
    L = a.layers or cfg["num_hidden_layers"]
    names = group_names(cfg, L, bool(a.shared_bits))
    a.widths = bits_map(a.bits_map, names)
    a.widths.update({n: a.shared_bits for n in names if n.endswith("_shared")})
    if a.rotate == "fold" and a.imatrix:
        raise SystemExit("--rotate fold with --imatrix: the importance of rotated inputs is not a diagonal")
    a.im = Importance(a.imatrix) if a.imatrix else None
    cal, a.calibration = calibration(a, ck)
    B, T = cal.shape
    H, nh, hd = cfg["hidden_size"], cfg["num_attention_heads"], cfg["head_dim"]
    R = rotation(H) if a.rotate == "fold" else torch.eye(H, dtype=torch.float64)
    bld = Builder(a, cfg)
    table, err = ffn2.fit_silu()
    bld.silu = table
    pack = bld.out / "pack"
    # the runtime keeps the (rotated) embedding in BF16; the build reads the same rounded rows
    emb = (ck.get("model.word_embeddings.weight").double() @ R).to(torch.bfloat16).float()
    h = emb[cal.reshape(-1)]
    t0 = time.time()
    for i in range(L):
        p = ck.layer(i)
        mla, moe = is_mla(i, cfg), i >= cfg["first_k_dense_replace"]
        g2 = fold_layer(p, R, mla, moe)
        # the routed experts are read one at a time; they get the same fold
        bld.fold_expert = lambda w13, w2, g2=g2: (((w13.double() * g2.double()[None, :]) @ R).float(), (R.t() @ w2.double()).float())
        x = rms(h)
        lp = pack / f"l{i:02}"
        lp.mkdir(exist_ok=True)
        if mla:
            ql, kvr = cfg["q_lora_rank"], cfg["kv_lora_rank"]
            nope, rope, vd = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
            wqa = torch.cat([p["attention.q_a_proj.weight"], p["attention.kv_a_proj_with_mqa.weight"], p["attention.g_proj.weight"]])
            imp = a.im.group(i, "qa") if a.im else None
            qa = bld.projection(f"l{i:02}_qa", wqa, x, importance=imp)(x)
            qn = rms(qa[:, :ql], p["attention.q_a_layernorm.weight"])
            qb = p["attention.q_b_proj.weight"].view(nh, nope + rope, ql)
            kvb = p["attention.kv_b_proj.weight"].view(nh, nope + vd, kvr)
            absorbed = torch.einsum("hnc,hnq->hcq", kvb[:, :nope].double(), qb[:, :nope].double()).float()  # W_UK^T W_q_nope
            wqb = torch.cat([absorbed.reshape(nh * kvr, ql), qb[:, nope:].reshape(nh * rope, ql)])
            qbo = bld.projection(f"l{i:02}_qb", wqb, qn, importance=a.im.group(i, "qb") if a.im else None)(qn)
            mp = {"kv_a_norm": p["attention.kv_a_layernorm.weight"], "wuv": kvb[:, nope:].contiguous(), "scale": (nope + rope) ** -0.5}
            with OneThread():
                o_in = by_batch(a.mixer_threads, B, T, lambda qa_, qb_, bc: mla_core(mp, qa_, qb_, bc, T, cfg), qa, qbo)
            for k, v in (("q_a_norm", p["attention.q_a_layernorm.weight"]), ("kv_a_norm", mp["kv_a_norm"]), ("wuv", mp["wuv"])):
                v.numpy().astype("<f4").tofile(lp / f"{k}.f32")
        else:
            wqkv = torch.cat([p[f"attention.{n}_proj.weight"] for n in ("q", "k", "v", "f", "g", "b")])
            y = bld.projection(f"l{i:02}_qkv", wqkv, x, importance=a.im.group(i, "qkv") if a.im else None)(x)
            kp = {"q_conv": p["attention.q_conv1d.weight"], "k_conv": p["attention.k_conv1d.weight"],
                  "v_conv": p["attention.v_conv1d.weight"], "A_log": p["attention.A_log"], "dt_bias": p["attention.dt_bias"],
                  "o_norm": p["attention.o_norm.weight"]}
            with OneThread():
                o_in = by_batch(a.mixer_threads, B, T, lambda y_, bc: kda_core(kp, y_, bc, T, nh, hd), y)
            torch.stack([kp["q_conv"][:, 0], kp["k_conv"][:, 0], kp["v_conv"][:, 0]]).numpy().astype("<f4").tofile(lp / "conv.f32")
            for k in ("A_log", "dt_bias", "o_norm"):
                kp[k].numpy().astype("<f4").tofile(lp / f"{k}.f32")
        wo = p["attention.dense.weight" if mla else "attention.o_proj.weight"]
        h = h + bld.projection(f"l{i:02}_o", wo, o_in, importance=a.im.group(i, "o") if a.im else None)(o_in)
        del o_in
        x = rms(h)
        if not moe:
            w13 = torch.cat([p["mlp.gate_proj.weight"], p["mlp.up_proj.weight"]])
            imp = (a.im.group(i, "mlp13"), a.im.group(i, "mlp2")) if a.im else None
            h = h + bld.ffn_graph(f"l{i:02}_mlp", w13, p["mlp.down_proj.weight"], x, imp)(x)
        else:
            gw, gb = p["mlp.gate.weight"], p["mlp.gate.expert_bias"]
            ids, w = route(x, gw, gb, cfg)
            gw.numpy().astype("<f4").tofile(lp / "gate.f32")
            gb.numpy().astype("<f4").tofile(lp / "expert_bias.f32")
            bld.router_graph(f"l{i:02}_router", i, gw, gb, cfg["routed_scaling_factor"], x)
            w13 = torch.cat([p["mlp.shared_experts.gate_proj.weight"], p["mlp.shared_experts.up_proj.weight"]])
            run_experts = bld.experts(f"l{i:02}_experts", i, x, ids, w, ck, (w13, p["mlp.shared_experts.down_proj.weight"]),
                                      a.im.experts(i) if a.im else None, (a.im.group(i, "sh13"), a.im.group(i, "sh2")) if a.im else None)
            h = h + run_experts(x, ids, w)
        print(f"layer {i} done at {time.time() - t0:.0f}s", flush=True)
    if L > cfg["first_k_dense_replace"]:
        bld.combine_graph("moe_combine")
    if L == cfg["num_hidden_layers"] or a.head:
        nw = ck.get("model.norm.weight")
        hw = ((ck.get("lm_head.weight").double() * nw.double()[None, :]) @ R).float()
        x = rms(h)
        bld.projection("head", hw, x, split=SHARD)
    emb.numpy().astype("<f4").tofile(pack / "embed.f32")
    write_meta(a, cfg, bld, L, err)
    shutil.rmtree(bld.out / "tmp", ignore_errors=True)


# ------------------------------------------------------------------------------- budget and metadata
def device_budget(cfg, widths_of, qb_absorbed=True):
    """Device bytes of the full model from the shapes: weights at their width plus 8 bytes per
    output row (FP32 scale and bias), per graph kind."""
    H, nh, hd = cfg["hidden_size"], cfg["num_attention_heads"], cfg["head_dim"]
    E, I, S, F0 = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["moe_shared_expert_intermediate_size"], cfg["intermediate_size"]
    ql, kvr, rope, nope, vd = cfg["q_lora_rank"], cfg["kv_lora_rank"], cfg["qk_rope_head_dim"], cfg["qk_nope_head_dim"], cfg["v_head_dim"]
    by = lambda n, k, b: n * k * b // 8 + 8 * n
    ffn = lambda f, b: by(2 * f, H, b) + by(H, f, b)
    parts = {}
    for i in range(cfg["num_hidden_layers"]):
        if is_mla(i, cfg):
            qb_rows = nh * (kvr + rope) if qb_absorbed else nh * (nope + rope)
            att = by(ql + kvr + rope + nh, H, widths_of("qa")) + by(qb_rows, ql, widths_of("qb")) + by(H, nh * vd, widths_of("o"))
            parts["mla"] = parts.get("mla", 0) + att
        else:
            att = by(5 * nh * hd + nh, H, widths_of("qkv")) + by(H, nh * hd, widths_of("o"))
            parts["kda"] = parts.get("kda", 0) + att
        if i < cfg["first_k_dense_replace"]:
            parts["layer0_mlp"] = ffn(F0, widths_of("mlp"))
        else:
            parts["experts"] = parts.get("experts", 0) + E * ffn(I, widths_of("experts"))
            parts["shared"] = parts.get("shared", 0) + ffn(S, widths_of("experts"))  # the table's last entry
    parts["head"] = by(cfg["vocab_size"], H, widths_of("head"))
    return parts


def write_meta(a, cfg, bld, L, silu_err):
    kind = lambda n: n.split("_", 1)[1] if "_" in n else n
    first = {}
    for n, b in a.widths.items():
        first.setdefault(kind(n), b)
    budget = device_budget(cfg, lambda k: first.get(k, 6))
    total = sum(budget.values())
    q = {"version": 1, "model": "Ling-3.0-tiny", "layers_built": L, "method": "plus", "bits": a.widths,
         "rotation_fold": {"block": 512, "signs": None} if a.rotate == "fold" else None, "calibration": a.calibration,
         "planes": {"k": K_PLANES, "input_headroom": HR}, "silu_table_max_error": silu_err,
         "imatrix": a.im.ref() if a.im else None}
    (bld.out / "pack" / "quant.json").write_text(json.dumps(q, indent=1) + "\n")
    built = sum(g["file_bytes"] for g in bld.manifest["graphs"].values())
    m = {"version": 1, "model": "Ling-3.0-tiny", "checkpoint": cfg.get("_name_or_path", Path(a.ckpt).name),
         "layers_built": L, "layers": cfg["num_hidden_layers"], "graphs": bld.manifest["graphs"],
         "graph_file_bytes_built": built,
         "device_budget_full_model": {**{k: v for k, v in budget.items()}, "total_bytes": total, "total_gib": round(total / GiB, 3)},
         "host": {"embed": "pack/embed.f32", "per_layer": "pack/lNN/: gate.f32, expert_bias.f32, conv.f32 [3, 2048, 4], "
                  "A_log.f32, dt_bias.f32, o_norm.f32 (KDA); q_a_norm.f32, kv_a_norm.f32, wuv.f32 [16, 128, 512] (MLA)"},
         "layout": {"qkv_rows": "q 2048 | k 2048 | v 2048 | f 2048 | g 2048 | b 16", "qa_rows": "q_a 256 | kv_a 512 + 64 | g 16",
                    "qb_rows": "16 x 512 (q_nope W_UK folded) | 16 x 64 (q_rope)"}}
    (bld.out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")


# ------------------------------------------------------------------------------- check
# The build emulates each device step in FP32 and then rounds to FP24, which rounds twice; the device
# and dxcc-sim round once. The two differ by a unit in the last place now and then, so `check` has
# its own arithmetic: every step in FP64, rounded once.
def r24(x):
    """FP64 rounded to the device's 15 mantissa bits, ties to even."""
    u = np.ascontiguousarray(x, np.float64).view(np.uint64)
    k = np.uint64(37)   # 52 - 15
    one = np.uint64(1)
    return ((u + (one << (k - one)) - one + ((u >> k) & one)) >> k << k).view(np.float64)


def t24(x):
    """FP32 operands truncated to 15 mantissa bits, as FP64."""
    return ffn2.t15(np.asarray(x, np.float32)).astype(np.float64)


def linear_once(q_in, q_w, s, b):
    y = r24(t24(s)[None, :] * r24(q_in.astype(np.float64) @ q_w.T.astype(np.float64)))
    return y if b is None else r24(y + t24(b)[None, :])


def ffn_once(x, P):
    """ffn2.emulate (host input split, one down slice) with single rounding."""
    f, d, k = P["q13"].shape[0] // 2, x.shape[1], float(P["k"])
    q = np.clip(np.rint(r24(t24(ffn2.split_host(x, P["inv_x"], P["k"])) * t24(P["inv_x"]))), -128, 127)
    hi, lo = (linear_once(v, P["q13"], P["s13"], P.get("b13")) for v in (q[:, :d], q[:, d:]))
    gu = r24(hi + r24(lo / k))
    g, u = gu[:, :f], gu[:, f:]
    br, sl, ic = (np.asarray(P["silu"][a:b], np.float64) for a, b in ((0, 15), (15, 31), (31, 47)))
    seg = np.searchsorted(br, g, side="right")
    p = r24(r24(r24(sl[seg] * g) + ic[seg]) * u)
    ph = np.clip(np.rint(p), -128, 127)
    pl = np.clip(np.rint(r24(k * r24(p - ph))), -128, 127)
    y_hi, y_lo = (linear_once(v, P["q2"], P["s2"], P.get("b2")) for v in (ph, pl))
    return r24(y_hi + r24(y_lo / k)).astype(np.float32)


def projection_device(npu, x):
    """The device input and output of a projection graph for host rows x (Npu without the gain),
    rounded once per step."""
    xs = x.float() * npu.in_scale
    gain = xs.abs().amax(1, keepdim=True).clamp_min(1e-8)
    xn = xs * (1.0 / gain)
    t = r24(r24(t24(xn.numpy()) * t24(npu.inv.numpy())) + t24(npu.off.numpy()))
    q_in, q = np.clip(np.rint(t), -128, 127), npu.q.double().numpy()
    return xn, torch.from_numpy(linear_once(q_in, q, npu.S.numpy(), npu.B.numpy()).astype(np.float32))


def sim(binary, graph, x, frames, extra=()):
    tmp = Path(graph).parent / ".chk"
    tmp.mkdir(exist_ok=True)
    np.asarray(x, "<f4").tofile(tmp / "x")
    subprocess.run([binary, "run", str(graph), str(tmp / "x"), str(tmp / "y"), "--frames", str(frames), *extra], check=True,
                   stdout=subprocess.DEVNULL)
    y = np.fromfile(tmp / "y", "<f4").reshape(frames, -1)
    shutil.rmtree(tmp)
    return y


def compare(y, ref):
    y, ref = np.asarray(y, np.float32), np.asarray(ref, np.float32)
    exact = int((y.view(np.int32) == ref.view(np.int32)).all(1).sum())
    # distance in units of the 15-bit mantissa the device keeps (FP24), on the sign-magnitude order
    order = lambda v: np.where(v.view(np.int32) < 0, -(v.view(np.int32) & 0x7FFFFFFF), v.view(np.int32)).astype(np.int64) >> 8
    return {"rows": int(y.shape[0]), "bit_exact_rows": exact, "max_abs": float(np.abs(y.astype(np.float64) - ref).max()),
            "values": int(y.size), "values_equal": int((y.view(np.int32) == ref.view(np.int32)).sum()),
            "max_fp24_ulp": int(np.abs(order(y) - order(ref)).max())}


def route_masked(x, gw, gb, meta):
    """FP32 masked router weights [N, E] for rows x (numpy float32)."""
    cfg = {
        "n_group": meta["n_group"],
        "topk_group": meta["topk_group"],
        "num_experts_per_tok": meta["num_experts_per_tok"],
        "routed_scaling_factor": meta["scale"],
    }
    ids, w = route(torch.from_numpy(x), torch.from_numpy(gw), torch.from_numpy(gb), cfg)
    out = np.zeros((x.shape[0], gw.shape[0]), dtype=np.float32)
    out[np.arange(x.shape[0])[:, None], ids.numpy()] = w.numpy()
    return out


def combine_ref(x, meta):
    """FP32 MoE combine [N, H] from packed [w_0..w_{K-1}, pad.., y_0..y_{K-1}, y_shared]."""
    h, k, pad = meta["hidden"], meta["top_k"], meta["weight_pad"]
    w = x[:, :k]
    ys = x[:, pad:pad + k * h].reshape(x.shape[0], k, h)
    shared = x[:, pad + k * h:pad + (k + 1) * h]
    out = np.zeros((x.shape[0], h), dtype=np.float32)
    for j in range(k):
        out += ys[:, j, :] * w[:, j:j + 1]
    out += shared
    return out


def check(a):
    out = Path(a.out)
    man = json.loads((out / "manifest.json").read_text())
    res = {}
    for name, g in man["graphs"].items():
        meta = json.loads((out / "check" / f"{name}.json").read_text())
        x = np.load(out / "check" / f"{name}.x.npy")
        if meta["kind"] == "projection":
            parts = []
            for prefix in dict.fromkeys(sh["tensors"] for sh in g["shards"]):   # one compile each, in order
                group = [sh for sh in g["shards"] if sh["tensors"] == prefix]
                npu = Npu(str(out / prefix), json.loads((out / group[0]["scales"]).read_text()))
                xn, ref = projection_device(npu, torch.from_numpy(x))
                y = np.concatenate([sim(a.sim, out / sh["graph"], xn.numpy(), len(x)) for sh in group], 1)
                parts.append(compare(y, ref.numpy()))
            # shards see the same rows: values add up, a row counts as exact only as far as every shard says so
            res[name] = {k: (max if k.startswith("max") else (min if k in ("rows", "bit_exact_rows") else sum))(p[k] for p in parts)
                         for k in parts[0]}
        elif meta["kind"] == "router":
            lp = out / "pack" / f"l{meta['layer']:02}"
            gw = np.fromfile(lp / "gate.f32", "<f4").reshape(g["shape"])
            gb = np.fromfile(lp / "expert_bias.f32", "<f4")
            ref = route_masked(x, gw, gb, meta)
            y = sim(a.sim, out / g["files"][0], x, len(x))[:, :ref.shape[1]]
            r = compare(y, ref)
            nnz = (y != 0.0).sum(1)
            sets = int((((y != 0.0) == (ref != 0.0)).all(1)).sum())
            sum_err = float(np.abs(y.sum(1) - meta["scale"]).max())
            r.update(
                matched_sets=sets,
                max_sum_err=sum_err,
                ok=bool(np.isfinite(y).all() and (nnz >= 1).all() and (nnz <= meta["num_experts_per_tok"]).all() and sum_err < 5e-2),
            )
            res[name] = r
        elif meta["kind"] == "combine":
            ref = combine_ref(x, meta)
            y = sim(a.sim, out / g["files"][0], x, len(x))[:, :ref.shape[1]]
            r = compare(y, ref)
            rel = float(np.abs(y.astype(np.float64) - ref).max() / max(float(np.abs(ref).max()), 1e-12))
            r.update(max_rel=rel, ok=bool(np.isfinite(y).all() and rel < 2e-3))
            res[name] = r
        else:
            P = ffn2.load_dir(out / meta["prep"])
            ref = ffn_once(x, P)
            frames = ffn2.split_host(x, P["inv_x"], P["k"])
            if meta["kind"] == "experts":
                idx = json.loads((out / f"graphs/{name}/index.json").read_text())
                off = idx["experts"][meta["expert"]]["offset"]
                y = sim(a.sim, out / f"graphs/{name}/experts.dxnn", frames, len(x),
                        ("--weights", str(out / f"graphs/{name}/table.bin"), "--weights-offset", str(off)))
                slots = out / f"graphs/{name}/slots.dxnn"
                if slots.exists():  # written for experts 0, 1, ...: every slot against its expert's emulation
                    ys = sim(a.sim, slots, frames, len(x))
                    d = ref.shape[1]
                    for e in range(ys.shape[1] // d):
                        res[f"{name}/slot{e}"] = compare(ys[:, e * d:(e + 1) * d], ffn_once(x, ffn2.load_dir(out / f"ffn/{name}/e{e:03}")))
            else:
                y = sim(a.sim, out / g["files"][0], frames, len(x))
            res[name] = compare(y[:, :ref.shape[1]], ref)
        g["device_bytes"], g["formula_bytes"] = device_bytes(out, name, g), formula_bytes(g)
        res[name].update(device_bytes=g["device_bytes"], formula_bytes=g["formula_bytes"])
        print(name, json.dumps(res[name]), flush=True)
    (out / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    bad = [n for n, r in res.items() if not r.get("ok", r["bit_exact_rows"] == r["rows"])]
    print(json.dumps({"checks": len(res), "bit_exact": len(res) - len(bad), "differ": bad}))
    sys.exit(1 if bad else 0)


def device_bytes(out, name, g):
    """Device memory of a built graph: the DXNN file of a projection or feed-forward graph (its
    commands and weights, plus a small header); for an expert table, the table and the commands."""
    if name.endswith("_experts"):
        idx = json.loads((out / f"graphs/{name}/index.json").read_text())
        return idx["table_bytes"] + 960 * idx["commands"]
    return sum((out / f).stat().st_size for f in g["files"])


def formula_bytes(g):
    """The budget's count for a graph: weights at their width plus 8 bytes per output row."""
    by = lambda n, k, b: n * k * b // 8 + 8 * n
    b, shape = g["bits"], g["shape"]
    if g.get("kind") == "combine":
        return 0
    if g.get("kind") == "router":
        n, k = shape
        return by(n, k, b)
    if len(shape) == 3:                       # experts [E, I, H]
        e, f, h = shape
        return e * (by(2 * f, h, b) + by(h, f, b))
    if "shards" not in g:                     # a feed-forward graph [F, H]
        f, h = shape
        return by(2 * f, h, b) + by(h, f, b)
    n, k = shape
    return by(n, k, b)


# ------------------------------------------------------------------------------- export
SOURCES = ((130, (132,)), (215, (217,)), (144, (146, 148)), (150, (152, 154)))  # WEIGHT-relative words


def rmap(path):
    """The command records of a DXNN v9 file's one M1A_4K graph, as uint32 words [commands, 240]."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"DXNN":
        raise SystemExit(f"{path}: not a DXNN file")
    n = int.from_bytes(raw[8:16], "little")
    head = json.loads(raw[32:32 + n])
    graphs = head["data"]["compiled_data"]["M1A_4K"]
    sec = graphs[next(iter(graphs))]["rmap"]
    body = raw[32 + n + sec["offset"]:32 + n + sec["offset"] + sec["size"]]
    return np.frombuffer(body, "<u4").reshape(-1, 240).copy()


def patch_slot(words, per_slot, slot, expert, stride_units):
    """dxcc_command::slots::patch_slot on uint32 records: move slot `slot`'s WEIGHT sources to table
    section `expert` and reseal word 237. Returns the record numbers it rewrites."""
    rows = range(slot * per_slot, (slot + 1) * per_slot)
    live = [(r, w) for r in rows for d, ws in SOURCES if words[r, d] for w in ws]
    current = {int(words[r, w]) // stride_units for r, w in live}
    if len(current) != 1:
        raise SystemExit(f"slot {slot} reads table sections {sorted(current)}")
    delta = (expert - current.pop()) * stride_units
    for r, w in live:
        words[r, w] = int(words[r, w]) + delta
    records = sorted({r for r, _ in live})
    for r in records:
        words[r, 237] = np.bitwise_xor.reduce(words[r, :237])
    return records


def host_folder(a, out, ck, q):
    """hf/: config, tokenizer and one safetensors file with the host tensors in the checkpoint's
    names, as dx-open-runtime's ling3 host reads them: the rotated BF16 embedding, unit RMSNorm
    gains where the build folded them, the folded router, and the mixers' small tensors as stored."""
    from safetensors.torch import save_file
    cfg = ck.cfg
    H = cfg["hidden_size"]
    R = rotation(H) if q["rotation_fold"] else torch.eye(H, dtype=torch.float64)
    hf = out / "hf"
    hf.mkdir(exist_ok=True)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
              "chat_template.jinja"):
        if (ck.path / f).exists():
            shutil.copy(ck.path / f, hf / f)
    emb = np.fromfile(out / "pack" / "embed.f32", "<f4").reshape(-1, H)
    t = {"model.word_embeddings.weight": torch.from_numpy(emb).to(torch.bfloat16), "model.norm.weight": torch.ones(H)}
    for i in range(cfg["num_hidden_layers"]):
        pre = f"model.layers.{i}."
        t[pre + "input_layernorm.weight"] = torch.ones(H)
        t[pre + "post_attention_layernorm.weight"] = torch.ones(H)
        if i >= cfg["first_k_dense_replace"]:
            g2 = ck.get(pre + "post_attention_layernorm.weight")
            t[pre + "mlp.gate.weight"] = ((ck.get(pre + "mlp.gate.weight").double() * g2.double()[None, :]) @ R).float()
            t[pre + "mlp.gate.expert_bias"] = ck.get(pre + "mlp.gate.expert_bias")
        keep = (["q_a_layernorm.weight", "kv_a_layernorm.weight", "kv_b_proj.weight"] if is_mla(i, cfg) else
                ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "A_log", "dt_bias", "o_norm.weight"])
        for k in keep:
            t[pre + "attention." + k] = ck.get(pre + "attention." + k)
    save_file({k: v.contiguous() for k, v in t.items()}, str(hf / "model.safetensors"))


def emulation_pairs(out, man):
    """check/<graph>.x.f32 (host input rows) and check/<graph>.y_emu.f32 (the build's emulated
    host output of those rows) for every graph."""
    for name, g in man["graphs"].items():
        meta = json.loads((out / "check" / f"{name}.json").read_text())
        x = np.load(out / "check" / f"{name}.x.npy")
        if meta["kind"] == "projection":
            ys = []
            for prefix in dict.fromkeys(sh["tensors"] for sh in g["shards"]):
                sh = next(s for s in g["shards"] if s["tensors"] == prefix)
                ys.append(Npu(str(out / prefix), json.loads((out / sh["scales"]).read_text()))(torch.from_numpy(x)).numpy())
            y = np.concatenate(ys, 1)
        elif meta["kind"] == "router":
            lp = out / "pack" / f"l{meta['layer']:02}"
            gw = np.fromfile(lp / "gate.f32", "<f4").reshape(g["shape"])
            gb = np.fromfile(lp / "expert_bias.f32", "<f4")
            y = route_masked(x, gw, gb, meta)
        elif meta["kind"] == "combine":
            y = combine_ref(x, meta)
        else:
            y = ffn2.emulate(x, ffn2.load_dir(out / meta["prep"]))
        x.astype("<f4").tofile(out / "check" / f"{name}.x.f32")
        np.asarray(y, "<f4").tofile(out / "check" / f"{name}.y_emu.f32")
        meta.update(rows=int(x.shape[0]), x_width=int(x.shape[1]), y_width=int(y.shape[1]))
        (out / "check" / f"{name}.json").write_text(json.dumps(meta))


def slot_files(a, out, name, g):
    """lNN_slots.json, .cmd and lNN_slot_patches.bin for a layer's slot graph (see ling3::device)."""
    d = out / "graphs" / name
    idx = json.loads((d / "index.json").read_text())
    stride, entries, per = idx["stride"], idx["count"], idx["commands"]
    words = rmap(d / "slots.dxnn")
    slots = len(words) // per
    base = words.copy()
    records, patches = [], []
    for s_ in range(slots):
        rec = None
        for e in range(entries):
            w = base.copy()
            r = patch_slot(w, per, s_, e, stride // 64)
            rec = rec or r
            if r != rec:
                raise SystemExit(f"{name}: slot {s_} patches records {r}, not {rec}")
            patches.append(w[r].astype("<u4").tobytes())
        records.append(rec)
    stem = name.split("_")[0]
    (out / f"{stem}_slots.cmd").write_bytes(base.astype("<u4").tobytes())
    (out / f"{stem}_slot_patches.bin").write_bytes(b"".join(patches))
    # the Python patch against dxcc's own: graphs built for two other expert choices
    rng = np.random.default_rng(1)
    for _ in range(2):
        pick = [int(v) for v in rng.integers(0, entries, slots)]
        w = base.copy()
        for s_, e in enumerate(pick):
            patch_slot(w, per, s_, e, stride // 64)
        ref = d / ".pick.dxnn"
        subprocess.run([a.dxcc, "expert-slots", str(out / "ffn" / name / "e000"), "--index", str(d / "index.json"), "--table",
                        str(d / "table.bin"), "--experts", ",".join(map(str, pick)), "-o", str(ref), "--bits", str(g["bits"])],
                       check=True, stdout=subprocess.DEVNULL)
        same = np.array_equal(rmap(ref), w)
        ref.unlink()
        if not same:
            raise SystemExit(f"{name}: the Python patch for {pick} differs from dxcc expert-slots")
    spec = {"slots": slots, "commands": int(len(words)), "record_bytes": 960, "stride": stride, "entries": entries,
            "list": f"{stem}_slots.cmd", "patches": f"{stem}_slot_patches.bin", "records": records}
    (out / f"{stem}_slots.json").write_text(json.dumps(spec, indent=1) + "\n")
    return {"graph": f"graphs/{name}/slots.dxnn", "spec": f"{stem}_slots.json"}


@torch.no_grad()
def export(a):
    """ling3.json for dx-open-runtime's ling3::device, its host folder, slot specs and emulation pairs."""
    out = Path(a.out)
    man = json.loads((out / "manifest.json").read_text())
    q = json.loads((out / "pack" / "quant.json").read_text())
    ck = Ckpt(a.ckpt)
    cfg = ck.cfg
    shards = lambda n: [{k: sh[k] for k in ("graph", "scales", "bits")} for sh in man["graphs"][n]["shards"]]
    layers = []
    for i in range(man["layers_built"]):
        lay = {"mla_a": shards(f"l{i:02}_qa"), "mla_q": shards(f"l{i:02}_qb")} if is_mla(i, cfg) else {"kda_in": shards(f"l{i:02}_qkv")}
        lay["out"] = shards(f"l{i:02}_o")
        if i < cfg["first_k_dense_replace"]:
            g = man["graphs"][f"l{i:02}_mlp"]
            lay["dense"] = {"graph": g["files"][0], "inv_x": g["inv_x"], "k": g["k"], "bits": g["bits"]}
        else:
            name = f"l{i:02}_experts"
            g = man["graphs"][name]
            rname = f"l{i:02}_router"
            if rname in man["graphs"]:
                lay["router"] = {"graph": man["graphs"][rname]["files"][0]}
            lay["experts"] = {"graph": f"graphs/{name}/experts.dxnn", "table": f"graphs/{name}/table.bin",
                              "index": f"graphs/{name}/index.json", "inv_x": g["inv_x"], "k": g["k"], "bits": g["bits"]}
            own = man["graphs"].get(f"l{i:02}_shared")
            if own:
                lay["shared"] = {"graph": own["files"][0], "inv_x": own["inv_x"], "k": own["k"], "bits": own["bits"]}
            elif (out / "graphs" / name / "slots.dxnn").exists():
                lay["experts"]["slots"] = slot_files(a, out, name, g)
        layers.append(lay)
    head = shards("head") if "head" in man["graphs"] else []
    if len({"shared" in lay for lay in layers if "experts" in lay}) > 1:
        raise SystemExit("some MoE layers have a shared graph and some do not")
    pack_json = {"version": 2 if any("shared" in lay for lay in layers) else 1, "checkpoint": "hf", "mla_q_rows": MLA_Q_ROWS, "layers": layers, "head": head}
    if "moe_combine" in man["graphs"]:
        pack_json["combine"] = {"graph": man["graphs"]["moe_combine"]["files"][0]}
    (out / "ling3.json").write_text(json.dumps(pack_json, indent=1) + "\n")
    host_folder(a, out, ck, q)
    emulation_pairs(out, man)
    print(json.dumps({"layers": len(layers), "head_shards": len(head), "ling3": str(out / "ling3.json")}))


@torch.no_grad()
def selftest(a):
    """FP64 checks on the checkpoint's weights: the absorbed MLA (q_b' and W_UV) equals the explicit
    q_b / kv_b form, and the folded rotation leaves a KDA layer's mixer output (rotated back) and the
    router logits unchanged."""
    torch.set_default_dtype(torch.float64)
    ck = Ckpt(a.ckpt)
    cfg = ck.cfg
    H, nh, hd = cfg["hidden_size"], cfg["num_attention_heads"], cfg["head_dim"]
    ql, kvr, nope, rope, vd = cfg["q_lora_rank"], cfg["kv_lora_rank"], cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    g = torch.Generator().manual_seed(0)
    B, T = 2, 24
    x = torch.randn(B * T, H, generator=g)
    res = {}
    i = next(j for j in range(cfg["num_hidden_layers"]) if is_mla(j, cfg))
    p = {k: v.double() for k, v in ck.layer(i).items()}
    A = lambda n: p[f"attention.{n}"]
    q = (rms(x @ A("q_a_proj.weight").t(), A("q_a_layernorm.weight")) @ A("q_b_proj.weight").t()).view(B, T, nh, nope + rope).transpose(1, 2)
    ckv = x @ A("kv_a_proj_with_mqa.weight").t()
    c = rms(ckv[:, :kvr], A("kv_a_layernorm.weight")).view(B, T, kvr)
    cos, sin = rope_cs(T, rope, cfg["rope_theta"])
    kr = rope_interleave(ckv[:, kvr:].view(B, T, rope), cos.double(), sin.double())
    kv = (c @ A("kv_b_proj.weight").t()).view(B, T, nh, nope + vd).transpose(1, 2)
    k = torch.cat([kv[..., :nope], kr[:, None].expand(B, nh, T, rope)], -1)
    qf = torch.cat([q[..., :nope], rope_interleave(q[..., nope:], cos.double(), sin.double())], -1)
    att = ((qf @ k.transpose(-1, -2)) * (nope + rope) ** -0.5).masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    o = (att.softmax(-1) @ kv[..., nope:]).transpose(1, 2) * torch.sigmoid(x @ A("g_proj.weight").t()).view(B, T, nh, 1)
    ref = o.reshape(B * T, nh * vd)
    qa = torch.cat([x @ A("q_a_proj.weight").t(), ckv, x @ A("g_proj.weight").t()], 1)
    qbw = A("q_b_proj.weight").view(nh, nope + rope, ql)
    kvb = A("kv_b_proj.weight").view(nh, nope + vd, kvr)
    wqb = torch.cat([torch.einsum("hnc,hnq->hcq", kvb[:, :nope], qbw[:, :nope]).reshape(nh * kvr, ql), qbw[:, nope:].reshape(nh * rope, ql)])
    mp = {"kv_a_norm": A("kv_a_layernorm.weight"), "wuv": kvb[:, nope:], "scale": (nope + rope) ** -0.5}
    got = mla_core(mp, qa, rms(qa[:, :ql], A("q_a_layernorm.weight")) @ wqb.t(), B, T, cfg)
    res[f"mla_absorbed_l{i:02}_max_rel"] = float((got - ref).abs().max() / ref.abs().max())
    i = 1
    p = {k: v.double() for k, v in ck.layer(i).items()}
    kp = {"q_conv": p["attention.q_conv1d.weight"], "k_conv": p["attention.k_conv1d.weight"], "v_conv": p["attention.v_conv1d.weight"],
          "A_log": p["attention.A_log"], "dt_bias": p["attention.dt_bias"], "o_norm": p["attention.o_norm.weight"]}
    h = torch.randn(B * T, H, generator=g)
    names = ("q", "k", "v", "f", "g", "b")
    xin = rms(h, p["input_layernorm.weight"])
    plain = kda_core(kp, xin @ torch.cat([p[f"attention.{n}_proj.weight"] for n in names]).t(), B, T, nh, hd) @ p["attention.o_proj.weight"].t()
    logits = rms(h, p["post_attention_layernorm.weight"]) @ p["mlp.gate.weight"].t()
    R = rotation(H).double()
    folded = {k: v.float() for k, v in p.items()}
    fold_layer(folded, R.float().double(), False, True)
    folded = {k: v.double() for k, v in folded.items()}
    hr = h @ R
    rot = kda_core(kp, rms(hr) @ torch.cat([folded[f"attention.{n}_proj.weight"] for n in names]).t(), B, T, nh, hd) @ folded["attention.o_proj.weight"].t()
    res["fold_kda_l01_max_rel"] = float((rot @ R.t() - plain).abs().max() / plain.abs().max())
    res["fold_router_l01_max_rel"] = float((rms(hr) @ folded["mlp.gate.weight"].t() - logits).abs().max() / logits.abs().max())
    print(json.dumps(res, indent=1))
    sys.exit(0 if all(v < 1e-5 for v in res.values()) else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "check", "export", "selftest"])
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--dxcc", default="dxcc")
    ap.add_argument("--sim", default="dxcc-sim")
    ap.add_argument("--rotate", choices=["fold", "none"], default="fold")
    ap.add_argument("--bits-map")
    ap.add_argument("--imatrix")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--head", action="store_true", help="with --layers: also build the head on the last layer's output (a form check)")
    ap.add_argument("--shared-bits", type=int, choices=[6, 8], help="give each MoE layer's shared expert a graph of its own at this "
                    "width; the table's entry stays, unused (needs a dx-open-runtime that reads version 2 packs)")
    ap.add_argument("--slots", type=int, default=0, help="also write an expert-slots graph of S slots per MoE layer")
    ap.add_argument("--wiki-train")
    ap.add_argument("--cal-ids", help="calibrate on the token windows of this JSON file ({\"windows\": [[id, ...], ...]}, equal lengths) "
                    "instead of WikiText-2; --ncal and --seqlen are then unused")
    ap.add_argument("--ncal", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cpu", help="build: run the expert quantization (float64) and the exact emulations "
                    "on this torch device, e.g. cuda (the host path's results up to float64 rounding order)")
    ap.add_argument("--mixer-threads", type=int, default=1, help="build: run the KDA and MLA token mixers over batch chunks "
                    "in this many threads (bit for bit the one-thread result)")
    a = ap.parse_args()
    if a.cmd in ("build", "export", "selftest") and not a.ckpt:
        ap.error(f"{a.cmd} needs --ckpt")
    if a.cmd in ("build", "check", "export") and not a.out:
        ap.error(f"{a.cmd} needs --out")
    {"build": build, "check": check, "export": export, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
