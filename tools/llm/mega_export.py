# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export Step-A `dxcc norm-linear` and `dxcc mega` input directories for Qwen3-1.7B (DX-M1).

Reads a local Hugging Face snapshot (--model) plus a `qwen3_plus.py build` output (--base) and
writes every $WORK directory needed to compile Step-A decode graphs:

  $WORK/l00_norm_qkv/   in_norm_gamma.npy, q.npy, s.npy, [b.npy], norm_linear.json
  $WORK/l00_mega/       mega.json, post_norm_gamma.npy, silu.npy, q_o/s_o, q13/s13, q2/s2,
   ...                  next_in_norm_gamma.npy, q_qkv/s_qkv   (layers 0 .. L-2)
  $WORK/l{L-1}_mega/    mega.json, post_norm_gamma.npy, silu.npy, q_o/s_o, q13/s13, q2/s2,
                        final_norm_gamma.npy                   (layer L-1)
  $WORK/mega_o_scales.f32   per-layer attention-output SmoothQuant in_scale vectors ([L, Q] <f4), a record
  $WORK/export_summary.json per-layer calibration scales, weight bitwidths, and diagnostics

Weight reuse (zero requantization):
  Every projection reuses the exact INT8 codes `q.i8` (already on the pack's W6/W8 grid), row
  steps `s_w = S.f32 * inv_plus`, and SmoothQuant `in_scale` vectors from BASE:
  - `qkv` (l00_norm_qkv and next_qkv): `in_scale` folds into `in_norm_gamma` / `next_in_norm_gamma`.
  - `o`: `in_scale` is written to `lXX_mega/att_scale.npy` (the mega graph multiplies `att_i` by it).
  - `mlp_in`: `in_scale` folds into `post_norm_gamma`.
  - `mlp_out`: `in_scale` and `inv_p` fold into the `up` rows `s13[F:]`, and `1/inv_p` into `s2`.

Differences from the unfused BASE pack required by the `norm-linear` / `mega` loaders:
  - Two-plane INT8 activations (`off = 0`, `k = 256`, fixed `inv` calibrated with headroom `--hr`)
    replace single-plane INT8 with per-token host gain (`inv_plus`, `off_plus`).
  - Consequently, the per-token-gain-scaled bias correction and `off_plus` zero-point offset baked
    into BASE's `B.f32` are NOT copied into `b*.npy` (true architectural biases in `scales/*.json`
    `"bias"`, if any, are preserved).
  - SwiGLU uses a 16-segment FP24 PWL `silu.npy` table on device.

Memory stays bounded on both GPU and host: embeddings are memory-mapped from `embed_head.f16`,
only one layer's quantized tensors are resident at a time, and calibration streams one sequence
at a time.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffn2  # noqa: E402
import qwen3_plus as qp  # noqa: E402


MAX_SUM_WIDTH = 4032
MAX_LINEAR_WIDTH = 32768
MAX_FFN_WIDTH = 32736


@dataclass(frozen=True)
class ModelDims:
    layers: int
    width: int
    ffn: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    shard: int
    rotary_rows: int
    qk_norm: bool
    eps: float
    eos: tuple[int, ...]

    @property
    def query_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qkv_width(self) -> int:
        return self.query_width + 2 * self.kv_width


@dataclass
class PackGroup:
    name: str
    q: np.ndarray          # int8 [out_dim, in_dim]
    s_w: np.ndarray        # float64 [out_dim] = S * inv_plus (smoothed-input weight steps)
    in_scale: np.ndarray   # float32 [in_dim]
    bias: np.ndarray | None  # float32 [out_dim] or None (architectural bias only)
    scales_json: dict
    prefix: Path
    max_b_corr: float      # max |B - (-S * off * row_sum)| in BASE (diagnostic only)


def parse_dims(pack_dir: Path) -> ModelDims:
    dims_path = pack_dir / "dims.txt"
    words = dims_path.read_text().split()
    if len(words) < 13:
        raise ValueError(f"{dims_path}: expected at least 13 fields, got {len(words)}")
    L, D, F_dim, H, KV, hd, V, shard, rotary_rows, qk_flag = (int(words[i]) for i in range(10))
    eps = float(words[10])
    n_eos = int(words[11])
    if len(words) != 12 + n_eos:
        raise ValueError(f"{dims_path}: expected {12 + n_eos} fields, got {len(words)}")
    eos = tuple(int(words[12 + i]) for i in range(n_eos))
    dims = ModelDims(
        layers=L,
        width=D,
        ffn=F_dim,
        heads=H,
        kv_heads=KV,
        head_dim=hd,
        vocab=V,
        shard=shard,
        rotary_rows=rotary_rows,
        qk_norm=bool(qk_flag),
        eps=eps,
        eos=eos,
    )
    validate_dims(dims)
    return dims


def validate_dims(d: ModelDims) -> None:
    if d.layers < 1:
        raise ValueError(f"layers must be >= 1, got {d.layers}")
    if d.width < 64 or d.width > MAX_SUM_WIDTH or d.width % 64 != 0:
        raise ValueError(f"D={d.width} must be a multiple of 64 in 64..={MAX_SUM_WIDTH}")
    if d.ffn < 64 or d.ffn > MAX_FFN_WIDTH or d.ffn % 64 != 0:
        raise ValueError(f"F={d.ffn} must be a multiple of 64 in 64..={MAX_FFN_WIDTH}")
    if d.heads < 1 or d.kv_heads < 1 or d.heads % d.kv_heads != 0:
        raise ValueError(f"invalid head counts H={d.heads}, KV={d.kv_heads}")
    if d.head_dim < 2 or d.head_dim % 2 != 0:
        raise ValueError(f"invalid head_dim={d.head_dim}")
    for label, w in (("Q", d.query_width), ("QKV", d.qkv_width)):
        if w < 64 or w > MAX_LINEAR_WIDTH or w % 64 != 0:
            raise ValueError(f"{label}={w} must be a multiple of 64 in 64..={MAX_LINEAR_WIDTH}")
    if not math.isfinite(d.eps) or d.eps <= 0.0:
        raise ValueError(f"invalid eps={d.eps}")


def check_hf_config(model_dir: Path, d: ModelDims) -> float:
    """Cross-check HF config.json against pack/dims.txt and return rope_theta."""
    cfg_path = model_dir / "config.json"
    theta = 1_000_000.0
    if not cfg_path.is_file():
        return theta
    cfg = json.loads(cfg_path.read_text())
    checks = [
        ("num_hidden_layers", d.layers),
        ("hidden_size", d.width),
        ("intermediate_size", d.ffn),
        ("num_attention_heads", d.heads),
        ("num_key_value_heads", d.kv_heads),
        ("vocab_size", d.vocab),
    ]
    for key, expected in checks:
        if key in cfg and int(cfg[key]) != expected:
            raise ValueError(f"{cfg_path}: {key}={cfg[key]} disagrees with pack/dims.txt ({expected})")
    if "head_dim" in cfg and int(cfg["head_dim"]) != d.head_dim:
        raise ValueError(f"{cfg_path}: head_dim={cfg['head_dim']} disagrees with pack/dims.txt ({d.head_dim})")
    rp = cfg.get("rope_parameters") or {}
    if "rope_theta" in rp:
        theta = float(rp["rope_theta"])
    elif "rope_theta" in cfg:
        theta = float(cfg["rope_theta"])
    return theta


def check_base_quant_json(base_dir: Path) -> dict | None:
    qpath = base_dir / "pack" / "quant.json"
    if not qpath.is_file():
        return None
    js = json.loads(qpath.read_text())
    version = int(js.get("version", 1))
    if version == 2 or js.get("rotations"):
        raise SystemExit(
            f"{qpath}: version {version} uses per-group host rotations (--rotate search), "
            "which fused mega graphs do not support; rebuild BASE without --rotate search "
            "(plain or --rotate fold is supported)"
        )
    if version == 3 or js.get("down_rotation"):
        raise SystemExit(
            f"{qpath}: version {version} uses on-NPU down rotation (--rotate-down search), "
            "which fused mega graphs do not support; rebuild BASE without --rotate-down"
        )
    return js


def load_norms(pack_dir: Path, d: ModelDims) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    """Read pack/norms.f32 in the exact layout written by qwen3_plus.write_pack."""
    path = pack_dir / "norms.f32"
    raw = np.fromfile(path, dtype="<f4")
    per_layer = 2 * d.width + (2 * d.head_dim if d.qk_norm else 0)
    expected = d.layers * per_layer + d.width
    if raw.size != expected:
        raise ValueError(f"{path}: has {raw.size} floats, expected {expected}")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{path}: contains non-finite values")
    layers: list[dict[str, np.ndarray]] = []
    pos = 0
    for _ in range(d.layers):
        in_norm = raw[pos:pos + d.width].copy()
        pos += d.width
        post_norm = raw[pos:pos + d.width].copy()
        pos += d.width
        entry: dict[str, np.ndarray] = {"in_norm": in_norm, "post_norm": post_norm}
        if d.qk_norm:
            entry["q_norm"] = raw[pos:pos + d.head_dim].copy()
            pos += d.head_dim
            entry["k_norm"] = raw[pos:pos + d.head_dim].copy()
            pos += d.head_dim
        layers.append(entry)
    final_norm = raw[pos:pos + d.width].copy()
    return layers, final_norm


def load_rotary(pack_dir: Path, d: ModelDims, needed_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Read pack/rotary.f32 ([rotary_rows, hd] = [cos | sin]) and extend if needed_len > rotary_rows."""
    path = pack_dir / "rotary.f32"
    raw = np.fromfile(path, dtype="<f4")
    expected = d.rotary_rows * d.head_dim
    if raw.size != expected:
        raise ValueError(f"{path}: has {raw.size} floats, expected {expected}")
    half = d.head_dim // 2
    mat = raw.reshape(d.rotary_rows, d.head_dim)
    cos = torch.from_numpy(mat[:, :half].copy())
    sin = torch.from_numpy(mat[:, half:].copy())
    if needed_len > d.rotary_rows:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d.head_dim, 2, dtype=torch.int64).float() / d.head_dim))
        pos = torch.arange(d.rotary_rows, needed_len, dtype=torch.int64).float()
        freqs = torch.outer(pos, inv_freq)
        cos = torch.cat([cos, freqs.cos()], dim=0)
        sin = torch.cat([sin, freqs.sin()], dim=0)
    return cos, sin


def load_group(base_dir: Path, name: str, out_dim: int, in_dim: int) -> PackGroup:
    """Load one projection group's tensors and scales from a qwen3_plus.py build directory."""
    scales_path = base_dir / "scales" / f"{name}.json"
    prefix = base_dir / "tensors" / name
    sc = json.loads(scales_path.read_text())
    in_scale = np.asarray(sc["in_scale"], dtype=np.float32)
    if in_scale.shape != (in_dim,) or not np.all(np.isfinite(in_scale)):
        raise ValueError(f"{scales_path}: expected {in_dim} finite in_scale values, got shape {in_scale.shape}")
    inv_plus = float(sc["inv"])
    off_plus = float(sc["off"])
    if not math.isfinite(inv_plus) or inv_plus <= 0.0 or not math.isfinite(off_plus):
        raise ValueError(f"{scales_path}: invalid inv={inv_plus}, off={off_plus}")

    q_path = Path(f"{prefix}.q.i8")
    s_path = Path(f"{prefix}.S.f32")
    b_path = Path(f"{prefix}.B.f32")
    q = np.fromfile(q_path, dtype=np.int8)
    if q.size != out_dim * in_dim:
        raise ValueError(f"{q_path}: has {q.size} int8 values, expected {out_dim}x{in_dim}={out_dim * in_dim}")
    q = q.reshape(out_dim, in_dim)
    S = np.fromfile(s_path, dtype="<f4")
    if S.size != out_dim or not np.all(np.isfinite(S)):
        raise ValueError(f"{s_path}: expected {out_dim} finite float32 values, got {S.size}")
    B = np.fromfile(b_path, dtype="<f4")
    if B.size != out_dim or not np.all(np.isfinite(B)):
        raise ValueError(f"{b_path}: expected {out_dim} finite float32 values, got {B.size}")

    # Recover per-row weight steps in smoothed-input units: S = t15(s_w / inv_plus).
    s_w = S.astype(np.float64) * inv_plus
    # Measure how much bias correction beyond -S * off * row_sum existed in BASE's B.f32.
    row_sums = q.astype(np.int64).sum(axis=1)
    zp_term = -S.astype(np.float64) * off_plus * row_sums.astype(np.float64)
    max_b_corr = float(np.max(np.abs(B.astype(np.float64) - zp_term))) if out_dim > 0 else 0.0

    raw_bias = sc.get("bias")
    bias = None
    if raw_bias is not None:
        bias = np.asarray(raw_bias, dtype=np.float32)
        if bias.shape != (out_dim,) or not np.all(np.isfinite(bias)):
            raise ValueError(f"{scales_path}: expected {out_dim} finite bias values, got shape {bias.shape}")

    return PackGroup(
        name=name,
        q=q,
        s_w=s_w,
        in_scale=in_scale,
        bias=bias,
        scales_json=sc,
        prefix=prefix,
        max_b_corr=max_b_corr,
    )


def bits_needed(q: np.ndarray) -> int:
    lo, hi = int(q.min()), int(q.max())
    for b in (2, 4, 5, 6, 7):
        g_lo, g_hi = -(1 << (b - 1)), (1 << (b - 1)) - 1
        if lo >= g_lo and hi <= g_hi:
            return b
    return 8


def choose_inv(max_abs: float, hr: float) -> tuple[float, float]:
    """Compute FP24-rounded activation quantization scale inv = r15(127 / (max_abs * hr))."""
    r = max(float(max_abs) * float(hr), 1e-6)
    inv = float(ffn2.r15(np.array([127.0 / r], dtype=np.float32))[0])
    if not math.isfinite(inv) or inv <= 0.0:
        raise ValueError(f"invalid inv={inv} from max_abs={max_abs}, hr={hr}")
    return inv, r


def save_npy_f32(path: Path, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{path}: refusing to write non-finite float32 tensor")
    np.save(path, a)


def save_npy_i8(path: Path, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype=np.int8)
    np.save(path, a)


def rms_torch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)) * w


def rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    n = x.shape[0]
    c, s = cos[:n, None, :], sin[:n, None, :]
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


def attention_seq(
    qkv: torch.Tensor,
    d: ModelDims,
    q_norm: torch.Tensor | None,
    k_norm: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Causal GQA attention for one sequence [n, QKV] -> [n, Q] (matching qwen3_plus.Qwen3.attention)."""
    n = qkv.shape[0]
    qw, kw = d.query_width, d.kv_width
    q = qkv[:, :qw].reshape(n, d.heads, d.head_dim)
    k = qkv[:, qw:qw + kw].reshape(n, d.kv_heads, d.head_dim)
    v = qkv[:, qw + kw:].reshape(n, d.kv_heads, d.head_dim)
    if d.qk_norm:
        assert q_norm is not None and k_norm is not None
        q = rms_torch(q, q_norm, d.eps)
        k = rms_torch(k, k_norm, d.eps)
    q = rope_torch(q, cos, sin)
    k = rope_torch(k, cos, sin)
    rep = d.heads // d.kv_heads
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = torch.einsum("thd,uhd->htu", q, k) / math.sqrt(d.head_dim)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=scores.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.einsum("htu,uhd->thd", scores.softmax(-1), v).reshape(n, qw)


def load_calibration_sequences(args: argparse.Namespace, d: ModelDims) -> list[np.ndarray]:
    """Return a list of 1D int64 token-ID sequences for activation calibration."""
    if args.calib_ids:
        arr = np.load(args.calib_ids)
        if arr.ndim == 1:
            seqs = [np.asarray(arr, dtype=np.int64)]
        elif arr.ndim == 2:
            seqs = [np.asarray(row, dtype=np.int64) for row in arr]
        else:
            raise ValueError(f"--calib-ids {args.calib_ids}: expected 1D or 2D array, got shape {arr.shape}")
        if not seqs or any(s.size == 0 for s in seqs):
            raise ValueError(f"--calib-ids {args.calib_ids}: empty sequence")
        for s in seqs:
            if int(s.min()) < 0 or int(s.max()) >= d.vocab:
                raise ValueError(f"--calib-ids {args.calib_ids}: token IDs outside [0, {d.vocab})")
        return seqs

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.wiki_train:
        return [s.numpy().astype(np.int64) for s in qp.wiki(tok, args.wiki_train, args.ncal, args.seqlen, offset=args.wiki_offset)]

    # Fallback when neither --wiki-train nor --calib-ids is provided: tokenize qwen3_plus.EVAL prompts.
    seqs = []
    for text in qp.EVAL.values():
        if getattr(tok, "chat_template", None):
            out = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            ids = out["input_ids"] if hasattr(out, "keys") else out
        else:
            ids = tok(text).input_ids
        seqs.append(np.asarray(ids, dtype=np.int64).reshape(-1))
    return seqs


def run_npu_group(npu: qp.Npu, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    y = npu(x)
    if bias is not None:
        y = y + bias
    return y


def write_norm_linear_dir(
    out_dir: Path,
    in_norm: np.ndarray,
    group: PackGroup,
    inv: float,
    range_val: float,
    d: ModelDims,
    k: float,
    one_plane: bool,
    fast_rsqrt: bool,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gamma_eff = (in_norm.astype(np.float64) * group.in_scale.astype(np.float64)).astype("<f4")
    s_eff = (group.s_w / float(inv)).astype("<f4")
    save_npy_f32(out_dir / "in_norm_gamma.npy", gamma_eff)
    save_npy_i8(out_dir / "q.npy", group.q)
    save_npy_f32(out_dir / "s.npy", s_eff)
    if group.bias is not None:
        save_npy_f32(out_dir / "b.npy", group.bias)
    elif (out_dir / "b.npy").exists():
        (out_dir / "b.npy").unlink()
    cfg = {
        "inv": float(inv),
        "off": 0.0,
        "eps": float(d.eps),
        "k": float(k),
        "one_plane": bool(one_plane),
        "fast_rsqrt": bool(fast_rsqrt),
        "range": float(range_val),
        "d": d.width,
        "n": d.qkv_width,
        "bits_needed": bits_needed(group.q),
    }
    (out_dir / "norm_linear.json").write_text(json.dumps(cfg, indent=1) + "\n")
    return cfg


def write_mega_dir(
    out_dir: Path,
    layer_idx: int,
    d: ModelDims,
    k: float,
    post_norm: np.ndarray,
    o_group: PackGroup,
    inv_o: float,
    range_o: float,
    mlp_in_group: PackGroup,
    inv_x: float,
    range_x: float,
    mlp_out_group: PackGroup,
    inv_p: float,
    range_p: float,
    silu_table: np.ndarray,
    silu_meta: dict,
    next_in_norm: np.ndarray | None,
    next_qkv_group: PackGroup | None,
    inv_qkv_next: float | None,
    range_qkv_next: float | None,
    final_norm: np.ndarray | None,
    one_plane_in: bool,
    one_plane_norm: bool,
    one_plane_down: bool,
    fast_rsqrt: bool,
    fuse_add_rms: bool,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    f = d.ffn

    # 1. post_norm_gamma with mlp_in SmoothQuant in_scale folded in.
    post_gamma_eff = (post_norm.astype(np.float64) * mlp_in_group.in_scale.astype(np.float64)).astype("<f4")
    save_npy_f32(out_dir / "post_norm_gamma.npy", post_gamma_eff)

    # 2. SiLU PWL table ([47] FP24-truncated float32).
    if silu_table.shape != (47,) or not np.all(np.isfinite(silu_table)) or np.any(np.diff(silu_table[:15]) < 0):
        raise ValueError(f"layer {layer_idx}: invalid 47-element SiLU PWL table")
    save_npy_f32(out_dir / "silu.npy", silu_table)

    # 3. o_proj (in_scale stays in pack/mega_o_scales.f32 on host).
    s_o = (o_group.s_w / float(inv_o)).astype("<f4")
    save_npy_i8(out_dir / "q_o.npy", o_group.q)
    save_npy_f32(out_dir / "s_o.npy", s_o)
    if o_group.bias is not None:
        save_npy_f32(out_dir / "b_o.npy", o_group.bias)
    elif (out_dir / "b_o.npy").exists():
        (out_dir / "b_o.npy").unlink()

    # 4. W13 (gate_up) with mlp_out in_scale and inv_p folded into up rows [F:2F].
    s13 = np.empty(2 * f, dtype=np.float64)
    s13[:f] = mlp_in_group.s_w[:f] / float(inv_x)
    s13[f:] = (mlp_in_group.s_w[f:] / float(inv_x)) * mlp_out_group.in_scale.astype(np.float64) * float(inv_p)
    save_npy_i8(out_dir / "q13.npy", mlp_in_group.q)
    save_npy_f32(out_dir / "s13.npy", s13.astype("<f4"))
    if mlp_in_group.bias is not None:
        b13 = mlp_in_group.bias.astype(np.float64).copy()
        b13[f:] *= mlp_out_group.in_scale.astype(np.float64) * float(inv_p)
        save_npy_f32(out_dir / "b13.npy", b13.astype("<f4"))
    elif (out_dir / "b13.npy").exists():
        (out_dir / "b13.npy").unlink()

    # 5. W2 (down) with 1/inv_p folded into s2.
    s2 = (mlp_out_group.s_w / float(inv_p)).astype("<f4")
    save_npy_i8(out_dir / "q2.npy", mlp_out_group.q)
    save_npy_f32(out_dir / "s2.npy", s2)
    if mlp_out_group.bias is not None:
        save_npy_f32(out_dir / "b2.npy", mlp_out_group.bias)
    elif (out_dir / "b2.npy").exists():
        (out_dir / "b2.npy").unlink()

    # 6. Tail: next_in_norm + qkv_next (layers 0..L-2) OR final_norm (layer L-1).
    cfg: dict = {
        "layer": layer_idx,
        "k": float(k),
        "inv_o": float(inv_o),
        "off_o": 0.0,
        "inv_x": float(inv_x),
        "inv_p": float(inv_p),
        "eps": float(d.eps),
        "o_proj": True,
        "qkv_next": next_qkv_group is not None,
        "final_norm": final_norm is not None and next_qkv_group is None,
        "one_plane_in": bool(one_plane_in),
        "one_plane_norm": bool(one_plane_norm),
        "one_plane_down": bool(one_plane_down),
        "fast_rsqrt": bool(fast_rsqrt),
        "fuse_add_rms": bool(fuse_add_rms),
        "d": d.width,
        "f": d.ffn,
        "q": d.query_width,
        "qkv": d.qkv_width,
        "range_o": float(range_o),
        "range_x": float(range_x),
        "range_p": float(range_p),
        "silu": silu_meta,
        "bits_needed": {
            "o": bits_needed(o_group.q),
            "mlp_in": bits_needed(mlp_in_group.q),
            "mlp_out": bits_needed(mlp_out_group.q),
        },
    }

    if next_qkv_group is not None:
        assert next_in_norm is not None and inv_qkv_next is not None and range_qkv_next is not None
        next_gamma_eff = (next_in_norm.astype(np.float64) * next_qkv_group.in_scale.astype(np.float64)).astype("<f4")
        s_qkv = (next_qkv_group.s_w / float(inv_qkv_next)).astype("<f4")
        save_npy_f32(out_dir / "next_in_norm_gamma.npy", next_gamma_eff)
        save_npy_i8(out_dir / "q_qkv.npy", next_qkv_group.q)
        save_npy_f32(out_dir / "s_qkv.npy", s_qkv)
        if next_qkv_group.bias is not None:
            save_npy_f32(out_dir / "b_qkv.npy", next_qkv_group.bias)
        elif (out_dir / "b_qkv.npy").exists():
            (out_dir / "b_qkv.npy").unlink()
        if (out_dir / "final_norm_gamma.npy").exists():
            (out_dir / "final_norm_gamma.npy").unlink()
        cfg["inv_qkv"] = float(inv_qkv_next)
        cfg["range_qkv"] = float(range_qkv_next)
        cfg["bits_needed"]["qkv_next"] = bits_needed(next_qkv_group.q)
    else:
        assert final_norm is not None
        # Keep final_norm unmodified; runtime applies pack/head_scale.f32 before LM head shards.
        save_npy_f32(out_dir / "final_norm_gamma.npy", final_norm.astype("<f4"))
        for stale in ("next_in_norm_gamma.npy", "q_qkv.npy", "s_qkv.npy", "b_qkv.npy"):
            if (out_dir / stale).exists():
                (out_dir / stale).unlink()

    (out_dir / "mega.json").write_text(json.dumps(cfg, indent=1) + "\n")
    return cfg


@torch.no_grad()
def export(args: argparse.Namespace) -> dict:
    model_dir = Path(args.model)
    base_dir = Path(args.base)
    work_dir = Path(args.out)
    pack_dir = base_dir / "pack"

    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available() or (dev.index or 0) >= torch.cuda.device_count():
            raise SystemExit(f"--device {args.device}: no such CUDA device")
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
    qp.DEV = dev

    d = parse_dims(pack_dir)
    theta = check_hf_config(model_dir, d)
    quant_js = check_base_quant_json(base_dir)
    layer_norms, final_norm = load_norms(pack_dir, d)

    seqs = load_calibration_sequences(args, d)
    max_seq_len = max(int(s.size) for s in seqs)
    cos, sin = load_rotary(pack_dir, d, max_seq_len, theta)
    cos_dev, sin_dev = cos.to(dev), sin.to(dev)

    # Memory-map embed_head.f16 and slice only the calibration tokens so the full table stays on disk.
    embed_path = pack_dir / "embed_head.f16"
    expected_emb_bytes = d.vocab * d.width * 2
    if embed_path.stat().st_size != expected_emb_bytes:
        raise ValueError(f"{embed_path}: size {embed_path.stat().st_size} != expected {expected_emb_bytes}")
    emb_mm = np.memmap(embed_path, dtype="<f2", mode="r", shape=(d.vocab, d.width))
    hidden_seqs: list[torch.Tensor] = [
        torch.from_numpy(np.array(emb_mm[ids], dtype=np.float32)) for ids in seqs
    ]
    del emb_mm

    work_dir.mkdir(parents=True, exist_ok=True)
    base_silu_table, base_silu_err = ffn2.fit_silu()
    per_seq_silu = max(1, args.max_silu_samples // len(seqs))

    t0 = time.time()
    mega_o_scales: list[np.ndarray] = []
    summary_layers: list[dict] = []
    max_dropped_b_corr = 0.0

    # Layer 0's QKV is carried across into layer 0; each layer i loads next_qkv (i+1) once and
    # passes it forward so each group on disk is read only once.
    qkv_group = load_group(base_dir, "l00_qkv", d.qkv_width, d.width)
    norm_linear_cfg: dict | None = None

    for i in range(d.layers):
        t_layer = time.time()
        o_group = load_group(base_dir, f"l{i:02d}_o", d.width, d.query_width)
        mlp_in_group = load_group(base_dir, f"l{i:02d}_mlp_in", 2 * d.ffn, d.width)
        mlp_out_group = load_group(base_dir, f"l{i:02d}_mlp_out", d.width, d.ffn)
        next_qkv_group = (
            load_group(base_dir, f"l{i + 1:02d}_qkv", d.qkv_width, d.width) if i + 1 < d.layers else None
        )
        for grp in (qkv_group, o_group, mlp_in_group, mlp_out_group):
            max_dropped_b_corr = max(max_dropped_b_corr, grp.max_b_corr)
        mega_o_scales.append(o_group.in_scale.astype("<f4"))

        # Instantiate qwen3_plus.Npu ONLY for this single layer (released at end of loop).
        npu_qkv = qp.Npu(str(qkv_group.prefix), qkv_group.scales_json)
        npu_o = qp.Npu(str(o_group.prefix), o_group.scales_json)
        npu_mlp_in = qp.Npu(str(mlp_in_group.prefix), mlp_in_group.scales_json)
        npu_mlp_out = qp.Npu(str(mlp_out_group.prefix), mlp_out_group.scales_json)

        b_qkv_t = None if qkv_group.bias is None else torch.from_numpy(qkv_group.bias).to(dev)
        b_o_t = None if o_group.bias is None else torch.from_numpy(o_group.bias).to(dev)
        b_mlp_in_t = None if mlp_in_group.bias is None else torch.from_numpy(mlp_in_group.bias).to(dev)
        b_mlp_out_t = None if mlp_out_group.bias is None else torch.from_numpy(mlp_out_group.bias).to(dev)

        in_norm_t = torch.from_numpy(layer_norms[i]["in_norm"]).to(dev)
        post_norm_t = torch.from_numpy(layer_norms[i]["post_norm"]).to(dev)
        q_norm_t = torch.from_numpy(layer_norms[i]["q_norm"]).to(dev) if d.qk_norm else None
        k_norm_t = torch.from_numpy(layer_norms[i]["k_norm"]).to(dev) if d.qk_norm else None
        next_in_norm_t = torch.from_numpy(layer_norms[i + 1]["in_norm"]).to(dev) if i + 1 < d.layers else None

        in_scale_qkv_t = torch.from_numpy(qkv_group.in_scale).to(dev)
        in_scale_o_t = torch.from_numpy(o_group.in_scale).to(dev)
        in_scale_mlp_in_t = torch.from_numpy(mlp_in_group.in_scale).to(dev)
        in_scale_mlp_out_t = torch.from_numpy(mlp_out_group.in_scale).to(dev)
        in_scale_next_qkv_t = (
            torch.from_numpy(next_qkv_group.in_scale).to(dev) if next_qkv_group is not None else None
        )

        max_abs_qkv0 = 0.0
        max_abs_o = 0.0
        max_abs_x = 0.0
        max_abs_p = 0.0
        max_abs_next_qkv = 0.0
        g_samples: list[np.ndarray] = []
        w_samples: list[np.ndarray] = []

        for s_idx, h_cpu in enumerate(hidden_seqs):
            h = h_cpu.to(dev)

            # 1. in_norm -> qkv
            x_in = rms_torch(h, in_norm_t, d.eps)
            if i == 0:
                max_abs_qkv0 = max(max_abs_qkv0, float((x_in * in_scale_qkv_t).abs().max().item()))
            qkv = run_npu_group(npu_qkv, x_in, b_qkv_t)
            del x_in

            # 2. attention -> o_proj + residual
            att = attention_seq(qkv, d, q_norm_t, k_norm_t, cos_dev, sin_dev)
            del qkv
            max_abs_o = max(max_abs_o, float((att * in_scale_o_t).abs().max().item()))
            h1 = h + run_npu_group(npu_o, att, b_o_t)
            del h, att

            # 3. post_norm -> mlp_in -> SwiGLU -> mlp_out + residual
            x_post = rms_torch(h1, post_norm_t, d.eps)
            max_abs_x = max(max_abs_x, float((x_post * in_scale_mlp_in_t).abs().max().item()))
            gu = run_npu_group(npu_mlp_in, x_post, b_mlp_in_t)
            del x_post
            gate = gu[:, :d.ffn]
            up = gu[:, d.ffn:]
            prod = F.silu(gate) * up
            prod_smoothed = prod * in_scale_mlp_out_t
            max_abs_p = max(max_abs_p, float(prod_smoothed.abs().max().item()))
            del prod_smoothed

            if args.silu == "data":
                gf = gate.reshape(-1)
                # Weight SiLU error by (up * in_scale_mlp_out)^2 to match smoothed product error entering W2.
                up_sm = up * in_scale_mlp_out_t
                wf = (up_sm * up_sm).reshape(-1)
                m_elems = gf.numel()
                if m_elems <= per_seq_silu:
                    g_samples.append(gf.cpu().numpy())
                    w_samples.append(wf.cpu().numpy())
                else:
                    idx = torch.linspace(0, m_elems - 1, per_seq_silu, device=dev).long()
                    g_samples.append(gf[idx].cpu().numpy())
                    w_samples.append(wf[idx].cpu().numpy())
                del up_sm, gf, wf

            del gate, up, gu
            h2 = h1 + run_npu_group(npu_mlp_out, prod, b_mlp_out_t)
            del h1, prod

            # 4. next_in_norm (for layers 0..L-2)
            if next_in_norm_t is not None and in_scale_next_qkv_t is not None:
                x_next = rms_torch(h2, next_in_norm_t, d.eps)
                max_abs_next_qkv = max(max_abs_next_qkv, float((x_next * in_scale_next_qkv_t).abs().max().item()))
                del x_next

            hidden_seqs[s_idx] = h2.cpu()
            del h2

        # Release GPU/CPU emulation buffers for this layer immediately.
        del (
            npu_qkv, npu_o, npu_mlp_in, npu_mlp_out,
            b_qkv_t, b_o_t, b_mlp_in_t, b_mlp_out_t,
            in_norm_t, post_norm_t, q_norm_t, k_norm_t, next_in_norm_t,
            in_scale_qkv_t, in_scale_o_t, in_scale_mlp_in_t, in_scale_mlp_out_t, in_scale_next_qkv_t,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Fit SiLU PWL table for this layer.
        if args.silu == "data" and g_samples:
            g_arr = np.concatenate(g_samples)
            w_arr = np.concatenate(w_samples)
            w_sum = float(w_arr.sum(dtype=np.float64))
            if w_sum > 0.0 and math.isfinite(w_sum):
                gx = np.linspace(-16.0, 16.0, 200001)
                wx = np.full(gx.shape, args.silu_uniform * w_sum / len(gx))
                silu_table, wmse = ffn2.fit_silu_data(
                    np.concatenate([g_arr, gx]),
                    np.concatenate([w_arr, wx]),
                    base_silu_table,
                )
                silu_meta = {"mode": "data", "wmse": float(wmse), "samples": int(g_arr.size)}
            else:
                silu_table = base_silu_table.copy()
                silu_meta = {"mode": "uniform_fallback", "max_error": float(base_silu_err)}
            del g_arr, w_arr
        else:
            silu_table = base_silu_table.copy()
            silu_meta = {"mode": "uniform", "max_error": float(base_silu_err)}
        del g_samples, w_samples

        # Compute FP24 inv scales with headroom.
        if i == 0:
            inv_qkv0, range_qkv0 = choose_inv(max_abs_qkv0, args.hr)
            norm_linear_cfg = write_norm_linear_dir(
                work_dir / "l00_norm_qkv",
                layer_norms[0]["in_norm"],
                qkv_group,
                inv_qkv0,
                range_qkv0,
                d,
                args.k,
                args.one_plane_norm,
                args.fast_rsqrt,
            )

        inv_o, range_o = choose_inv(max_abs_o, args.hr)
        inv_x, range_x = choose_inv(max_abs_x, args.hr)
        inv_p, range_p = choose_inv(max_abs_p, args.hr)
        inv_qkv_next, range_qkv_next = (
            choose_inv(max_abs_next_qkv, args.hr) if next_qkv_group is not None else (None, None)
        )

        mega_cfg = write_mega_dir(
            work_dir / f"l{i:02d}_mega",
            layer_idx=i,
            d=d,
            k=args.k,
            post_norm=layer_norms[i]["post_norm"],
            o_group=o_group,
            inv_o=inv_o,
            range_o=range_o,
            mlp_in_group=mlp_in_group,
            inv_x=inv_x,
            range_x=range_x,
            mlp_out_group=mlp_out_group,
            inv_p=inv_p,
            range_p=range_p,
            silu_table=silu_table,
            silu_meta=silu_meta,
            next_in_norm=layer_norms[i + 1]["in_norm"] if next_qkv_group is not None else None,
            next_qkv_group=next_qkv_group,
            inv_qkv_next=inv_qkv_next,
            range_qkv_next=range_qkv_next,
            final_norm=final_norm if next_qkv_group is None else None,
            one_plane_in=args.one_plane_in,
            one_plane_norm=args.one_plane_norm,
            one_plane_down=args.one_plane_down,
            fast_rsqrt=args.fast_rsqrt,
            fuse_add_rms=args.fuse_add_rms,
        )
        save_npy_f32(work_dir / f"l{i:02d}_mega" / "att_scale.npy", o_group.in_scale.astype("<f4"))
        summary_layers.append(mega_cfg)

        tail_desc = f"inv_qkv={inv_qkv_next:.4g}" if inv_qkv_next is not None else "final_norm"
        print(
            f"l{i:02d}_mega: inv_o={inv_o:.4g} inv_x={inv_x:.4g} inv_p={inv_p:.4g} {tail_desc} "
            f"bits={mega_cfg['bits_needed']} ({time.time() - t_layer:.1f}s)",
            flush=True,
        )

        # Advance qkv_group -> next_qkv_group and drop layer i weights.
        del o_group, mlp_in_group, mlp_out_group
        qkv_group = next_qkv_group  # type: ignore[assignment]
        gc.collect()

    mega_o_bytes = np.concatenate(mega_o_scales).astype("<f4")
    o_scales_path = work_dir / "mega_o_scales.f32"
    mega_o_bytes.tofile(o_scales_path)
    if args.pack_out:
        # The mega graphs hold the scales; a table left in the pack would apply them twice.
        (Path(args.pack_out) / "mega_o_scales.f32").unlink(missing_ok=True)

    summary = {
        "model": str(model_dir),
        "base": str(base_dir),
        "out": str(work_dir),
        "dims": {
            "layers": d.layers,
            "d": d.width,
            "f": d.ffn,
            "heads": d.heads,
            "kv_heads": d.kv_heads,
            "head_dim": d.head_dim,
            "vocab": d.vocab,
            "qk_norm": d.qk_norm,
            "eps": d.eps,
        },
        "calibration": {
            "sequences": len(seqs),
            "tokens": int(sum(s.size for s in seqs)),
            "hr": float(args.hr),
            "k": float(args.k),
            "silu": args.silu,
        },
        "base_quant_version": None if quant_js is None else quant_js.get("version"),
        "max_dropped_base_bias_corr": max_dropped_b_corr,
        "l00_norm_qkv": norm_linear_cfg,
        "layers": summary_layers,
        "mega_o_scales": str(o_scales_path),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (work_dir / "export_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"exported {d.layers} mega dirs + l00_norm_qkv + mega_o_scales.f32 to {work_dir} in {time.time() - t0:.1f}s", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="local Hugging Face snapshot directory")
    p.add_argument("--base", required=True, help="output directory of `qwen3_plus.py build`")
    p.add_argument("--out", required=True, help="output $WORK directory receiving l00_norm_qkv and lXX_mega folders")
    p.add_argument("--pack-out", help="pack/ directory of this export; a mega_o_scales.f32 left there is removed")
    p.add_argument("--wiki-train", help="calibration text file (tokenized via --model, same as qwen3_plus.py)")
    p.add_argument("--calib-ids", help="optional .npy of [N, seqlen] or [seqlen] token IDs (skips tokenizer)")
    p.add_argument("--ncal", type=int, default=16, help="number of calibration sequences from --wiki-train (default: 16)")
    p.add_argument("--seqlen", type=int, default=512, help="tokens per calibration sequence (default: 512)")
    p.add_argument("--wiki-offset", type=int, default=1000, help="token offset into --wiki-train (default: 1000)")
    p.add_argument("--hr", type=float, default=2.0, help="headroom multiplier on calibration absmax (default: 2.0)")
    p.add_argument("--k", type=float, default=256.0, help="two-plane INT8 multiplier (default: 256.0)")
    p.add_argument("--silu", choices=["data", "uniform"], default="data", help="SiLU PWL table fit mode (default: data)")
    p.add_argument("--silu-uniform", type=float, default=0.1, help="uniform [-16, 16] weight share in data SiLU fit")
    p.add_argument("--max-silu-samples", type=int, default=262144, help="max (gate, up) pairs kept per layer for SiLU fit")
    p.add_argument("--one-plane-in", action="store_true", help="set one_plane_in=true in mega.json")
    p.add_argument("--one-plane-norm", action="store_true", help="set one_plane=true / one_plane_norm=true")
    p.add_argument("--one-plane-down", action="store_true", help="set one_plane_down=true in mega.json")
    p.add_argument("--fast-rsqrt", action="store_true", help="set fast_rsqrt=true in norm_linear.json and mega.json")
    p.add_argument("--fuse-add-rms", action="store_true", help="set fuse_add_rms=true in mega.json (needs --one-plane-norm)")
    p.add_argument("--device", default="cpu", help="torch device for calibration forward pass (cpu or cuda)")
    p.add_argument("--threads", type=int, default=16, help="CPU torch threads (default: 16)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.fuse_add_rms and not args.one_plane_norm:
        raise SystemExit("--fuse-add-rms requires --one-plane-norm")
    export(args)


if __name__ == "__main__":
    main()
