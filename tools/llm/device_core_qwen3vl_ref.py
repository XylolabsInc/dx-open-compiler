#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""FP32 reference runner, pure-stdlib+numpy Safetensors reader, config.json parser,
and MRoPE verifier for Qwen3-VL text-only greedy decode.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

from device_core_tables import rotary_row

DEFAULT_PROMPT = [785, 6722, 315, 9625, 374]  # "The capital of France is" in Qwen3 BPE


def fnv1a_64(data: bytes) -> int:
    """64-bit FNV-1a digest matching runtime/sim/src/tests/qwen3_vl_*.rs."""
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & mask
    return h


class SafetensorsStore:
    """Lazy pure-stdlib + numpy reader for single or sharded Hugging Face .safetensors."""

    def __init__(self, path: Path) -> None:
        self._entries: Dict[str, Tuple[Path, int, str, Tuple[int, ...], int, int]] = {}
        if path.is_file():
            self._index_file(path)
        elif path.is_dir():
            index = path / "model.safetensors.index.json"
            if index.is_file():
                weight_map = json.loads(index.read_text())["weight_map"]
                files = sorted({path / fname for fname in weight_map.values()})
            else:
                files = sorted(path.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"no .safetensors files found in {path}")
            for sf in files:
                self._index_file(sf)
        else:
            raise FileNotFoundError(f"safetensors path does not exist: {path}")

    def _index_file(self, sf: Path) -> None:
        with sf.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"truncated safetensors header length in {sf}")
            header_len = struct.unpack("<Q", raw_len)[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            self._entries[key] = (sf, data_base, dtype, shape, start, end)

    def keys(self) -> List[str]:
        return list(self._entries.keys())

    def has(self, key: str) -> bool:
        return key in self._entries

    def shape(self, key: str) -> Tuple[int, ...]:
        return self._entries[key][3]

    def get_f32(self, key: str) -> np.ndarray:
        sf, data_base, dtype, shape, start, end = self._entries[key]
        with sf.open("rb") as f:
            f.seek(data_base + start)
            raw = f.read(end - start)
        if len(raw) != end - start:
            raise IOError(f"short read for tensor {key} in {sf}")
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view("<f4")
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype!r} for {key}")
        return arr.reshape(shape)

    def find_prefix(self) -> str:
        for pref in ("model.language_model.", "language_model.model.", "model.", ""):
            if f"{pref}embed_tokens.weight" in self._entries:
                return pref
        raise KeyError(f"could not locate embed_tokens.weight (sample keys: {self.keys()[:8]})")

    def resolve_lm_head_key(self, prefix: str, tie_word_embeddings: bool) -> str:
        if tie_word_embeddings:
            return f"{prefix}embed_tokens.weight"
        for cand in ("lm_head.weight", f"{prefix}lm_head.weight", "language_model.lm_head.weight"):
            if cand in self._entries:
                return cand
        raise KeyError("tie_word_embeddings is false, but no lm_head.weight found in safetensors")


@dataclass(frozen=True)
class Qwen3VlTextConfig:
    num_layers: int
    width: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    eps: float
    rope_theta: float
    tie_word_embeddings: bool
    mrope_section: Tuple[int, int, int]
    mrope_interleaved: bool
    deepstack_visual_indexes: Tuple[int, ...]
    deepstack_layers: Tuple[int, ...]

    @property
    def q_words(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_words(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qk_words(self) -> int:
        return self.q_words + self.kv_words

    @property
    def qkv_words(self) -> int:
        return self.q_words + 2 * self.kv_words


def load_qwen3vl_text_config(model_dir: Path) -> Qwen3VlTextConfig:
    """Read Qwen3-VL text geometry, theta, tying, MRoPE and DeepStack indices from config.json."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text())
    text_cfg = cfg.get("text_config", cfg)

    num_layers = int(text_cfg["num_hidden_layers"])
    width = int(text_cfg["hidden_size"])
    heads = int(text_cfg["num_attention_heads"])
    kv_heads = int(text_cfg["num_key_value_heads"])
    head_dim = int(text_cfg.get("head_dim", width // heads))
    ffn = int(text_cfg["intermediate_size"])
    vocab = int(text_cfg["vocab_size"])
    eps = float(text_cfg["rms_norm_eps"])

    if bool(text_cfg.get("attention_bias", False)):
        raise ValueError("attention_bias=true is unsupported by the bias-free Qwen3-VL device path")

    if "tie_word_embeddings" in text_cfg:
        tie_word_embeddings = bool(text_cfg["tie_word_embeddings"])
    elif "tie_word_embeddings" in cfg:
        tie_word_embeddings = bool(cfg["tie_word_embeddings"])
    else:
        raise ValueError("config.json missing tie_word_embeddings")

    rope_cfg = (
        text_cfg.get("rope_scaling")
        or text_cfg.get("rope_parameters")
        or cfg.get("rope_scaling")
        or cfg.get("rope_parameters")
        or {}
    )
    rope_theta_raw = rope_cfg.get("rope_theta", text_cfg.get("rope_theta", cfg.get("rope_theta")))
    if rope_theta_raw is None:
        raise ValueError("config.json missing rope_theta")
    rope_theta = float(rope_theta_raw)

    if "mrope_section" not in rope_cfg:
        raise ValueError("config.json missing mrope_section under rope_scaling / rope_parameters")
    mrope_section_list = [int(x) for x in rope_cfg["mrope_section"]]
    if len(mrope_section_list) != 3 or sum(mrope_section_list) != head_dim // 2:
        raise ValueError(
            f"mrope_section {mrope_section_list} must have 3 entries summing to head_dim//2 ({head_dim // 2})"
        )
    mrope_interleaved = bool(rope_cfg.get("mrope_interleaved", False))

    vision_cfg = cfg.get("vision_config", {})
    ds_vis = tuple(int(x) for x in vision_cfg.get("deepstack_visual_indexes", []))
    ds_text = tuple(range(len(ds_vis)))

    return Qwen3VlTextConfig(
        num_layers=num_layers,
        width=width,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        ffn=ffn,
        vocab=vocab,
        eps=eps,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_word_embeddings,
        mrope_section=(mrope_section_list[0], mrope_section_list[1], mrope_section_list[2]),
        mrope_interleaved=mrope_interleaved,
        deepstack_visual_indexes=ds_vis,
        deepstack_layers=ds_text,
    )


def compute_mrope_cos_sin(
    pos_3d: np.ndarray,
    head_dim: int,
    rope_theta: float,
    mrope_section: Tuple[int, int, int],
    mrope_interleaved: bool,
) -> np.ndarray:
    """Compute Qwen3-VL MRoPE `[N, head_dim]` FP32 table (`[cos(D/2) | sin(D/2)]`) for `pos_3d` `[3, N]`."""
    assert pos_3d.ndim == 2 and pos_3d.shape[0] == 3
    half = head_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    freqs = pos_3d.astype(np.float64)[:, :, None] * inv_freq[None, None, :]  # [3, N, half]
    if mrope_interleaved:
        freqs_out = freqs[0].copy()
        for dim, offset in ((1, 1), (2, 2)):
            length = mrope_section[dim] * 3
            freqs_out[:, offset:length:3] = freqs[dim, :, offset:length:3]
    else:
        s0, s1, _s2 = mrope_section
        freqs_out = np.concatenate(
            [freqs[0, :, :s0], freqs[1, :, s0 : s0 + s1], freqs[2, :, s0 + s1 :]],
            axis=-1,
        )
    assert freqs_out.shape == (pos_3d.shape[1], half)
    cos = np.cos(freqs_out)
    sin = np.sin(freqs_out)
    return np.concatenate([cos, sin], axis=-1).astype(np.float32)


def build_and_verify_text_mrope_table(cfg: Qwen3VlTextConfig, capacity: int) -> Tuple[np.ndarray, float]:
    """Build text-only MRoPE table (`T=H=W=pos`) and verify it against 1D RoPE and a 3D sanity test."""
    # Non-trivial 3D MRoPE axis-routing check (distinct T, H, W positions).
    probe = np.array([[5], [2], [7]], dtype=np.int64)
    half = cfg.head_dim // 2
    inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float64) / cfg.head_dim))
    probe_tbl = compute_mrope_cos_sin(probe, cfg.head_dim, cfg.rope_theta, cfg.mrope_section, cfg.mrope_interleaved)[0]
    if cfg.mrope_interleaved:
        h_idx = np.arange(1, cfg.mrope_section[1] * 3, 3)
        w_idx = np.arange(2, cfg.mrope_section[2] * 3, 3)
        expected_axes = np.full(half, 5.0, dtype=np.float64)
        expected_axes[h_idx] = 2.0
        expected_axes[w_idx] = 7.0
    else:
        s0, s1, s2 = cfg.mrope_section
        expected_axes = np.concatenate([np.full(s0, 5.0), np.full(s1, 2.0), np.full(s2, 7.0)])
    expected_probe = np.concatenate([np.cos(expected_axes * inv_freq), np.sin(expected_axes * inv_freq)]).astype(np.float32)
    if not np.array_equal(probe_tbl, expected_probe):
        raise AssertionError("3D MRoPE axis-routing self-check failed")

    positions = np.arange(capacity, dtype=np.int64)
    pos_3d = np.stack([positions, positions, positions], axis=0)
    mrope_table = compute_mrope_cos_sin(pos_3d, cfg.head_dim, cfg.rope_theta, cfg.mrope_section, cfg.mrope_interleaved)

    # Verify against standard 1D rotary_row from device_core_tables.py for every position 0..capacity.
    ref_1d = np.array([rotary_row(cfg.head_dim, pos, cfg.rope_theta) for pos in range(capacity)], dtype=np.float32)
    max_diff = float(np.max(np.abs(mrope_table - ref_1d)))
    if max_diff > 1e-6:
        raise AssertionError(f"text-only MRoPE table differs from 1D RoPE by {max_diff}")
    return mrope_table, max_diff


def check_no_layer_biases(store: SafetensorsStore, prefix: str, num_layers: int) -> None:
    for i in range(num_layers):
        for proj in (
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
            "self_attn.o_proj.bias",
            "mlp.gate_proj.bias",
            "mlp.up_proj.bias",
            "mlp.down_proj.bias",
        ):
            key = f"{prefix}layers.{i}.{proj}"
            if store.has(key):
                raise ValueError(f"unexpected bias tensor {key}; bias-free Qwen3-VL expected")


def rmsnorm_f32(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    mean_sq = np.mean(x32 * x32, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))
    return (x32 * inv) * gamma.astype(np.float32, copy=False)


def apply_rope_half_pair_f32(x: np.ndarray, cos_sin: np.ndarray) -> np.ndarray:
    """Apply half-pair RoPE to `x` (`[..., head_dim]`) with `cos_sin` (`[..., head_dim]`)."""
    half = x.shape[-1] // 2
    cos = cos_sin[..., :half]
    sin = cos_sin[..., half:]
    a = x[..., :half]
    b = x[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1).astype(np.float32)


def silu_f32(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    y = np.where(x64 >= 0.0, x64 / (1.0 + np.exp(-x64)), x64 * np.exp(x64) / (1.0 + np.exp(x64)))
    return y.astype(np.float32)


@dataclass
class CalibrationPeaks:
    in_norm: List[float]
    attn_ctx: List[float]
    post_norm: List[float]
    swiglu_per_ch: List[np.ndarray]
    final_norm_per_ch: np.ndarray


def fp32_prefill(
    store: SafetensorsStore,
    cfg: Qwen3VlTextConfig,
    prefix: str,
    rotary_table: np.ndarray,
    prompt: List[int],
    *,
    image: tuple[int, np.ndarray] | None = None,
) -> Tuple[np.ndarray, CalibrationPeaks]:
    """Run a fresh causal FP32 prefill and return final normalized rows and activation peaks."""
    t = len(prompt)
    if t == 0 or t > rotary_table.shape[0]:
        raise ValueError(f"calibration prompt length {t} outside 1..={rotary_table.shape[0]}")

    embed_w = store.get_f32(f"{prefix}embed_tokens.weight")
    tokens = np.asarray(prompt, dtype=np.int64)
    if np.any(tokens < 0) or np.any(tokens >= cfg.vocab):
        raise ValueError("prompt token outside the model vocabulary")
    h = embed_w[tokens]  # [T, D]
    del embed_w
    if image is not None:
        start, grids = image
        if grids.ndim != 3 or grids.shape[0] != 4 or grids.shape[2] != cfg.width:
            raise ValueError("expected main and three DeepStack image grids")
        stop = start + grids.shape[1]
        if not 0 <= start < stop <= t or not np.all(tokens[start:stop] == 151655):
            raise ValueError("image grid must match its placeholder span")
        h[start:stop] = grids[0]

    rope = rotary_table[:t]  # [T, HD]
    group = cfg.heads // cfg.kv_heads
    scale = np.float32(1.0 / math.sqrt(cfg.head_dim))

    peak_in_norm: List[float] = []
    peak_attn_ctx: List[float] = []
    peak_post_norm: List[float] = []
    peak_swiglu: List[np.ndarray] = []

    causal_mask = np.tril(np.ones((t, t), dtype=bool))
    for i in range(cfg.num_layers):
        lp = f"{prefix}layers.{i}."
        in_gamma = store.get_f32(f"{lp}input_layernorm.weight")
        n0 = rmsnorm_f32(h, in_gamma, cfg.eps)
        peak_in_norm.append(float(np.max(np.abs(n0))))

        wq = store.get_f32(f"{lp}self_attn.q_proj.weight")
        wk = store.get_f32(f"{lp}self_attn.k_proj.weight")
        wv = store.get_f32(f"{lp}self_attn.v_proj.weight")
        q = (n0 @ wq.T).reshape(t, cfg.heads, cfg.head_dim)
        k = (n0 @ wk.T).reshape(t, cfg.kv_heads, cfg.head_dim)
        v = (n0 @ wv.T).reshape(t, cfg.kv_heads, cfg.head_dim)
        del wq, wk, wv

        q_gamma = store.get_f32(f"{lp}self_attn.q_norm.weight")
        k_gamma = store.get_f32(f"{lp}self_attn.k_norm.weight")
        q = apply_rope_half_pair_f32(rmsnorm_f32(q, q_gamma, cfg.eps), rope[:, None, :])
        k = apply_rope_half_pair_f32(rmsnorm_f32(k, k_gamma, cfg.eps), rope[:, None, :])

        # Causal GQA attention [T, H, HD].
        ctx = np.zeros((t, cfg.heads, cfg.head_dim), dtype=np.float32)
        for head in range(cfg.heads):
            kv = head // group
            scores = (q[:, head, :] @ k[:, kv, :].T) * scale
            scores = np.where(causal_mask, scores, np.float32(-1e30))
            scores -= np.max(scores, axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights = np.where(causal_mask, weights, np.float32(0.0))
            weights /= np.sum(weights, axis=-1, keepdims=True)
            ctx[:, head, :] = weights @ v[:, kv, :]
        ctx_flat = ctx.reshape(t, cfg.q_words)
        peak_attn_ctx.append(float(np.max(np.abs(ctx_flat))))

        wo = store.get_f32(f"{lp}self_attn.o_proj.weight")
        h = h + (ctx_flat @ wo.T)
        del wo

        post_gamma = store.get_f32(f"{lp}post_attention_layernorm.weight")
        n1 = rmsnorm_f32(h, post_gamma, cfg.eps)
        peak_post_norm.append(float(np.max(np.abs(n1))))

        wg = store.get_f32(f"{lp}mlp.gate_proj.weight")
        wu = store.get_f32(f"{lp}mlp.up_proj.weight")
        wd = store.get_f32(f"{lp}mlp.down_proj.weight")
        prod = silu_f32(n1 @ wg.T) * (n1 @ wu.T)
        peak_swiglu.append(np.max(np.abs(prod), axis=0))
        h = h + (prod @ wd.T)
        del wg, wu, wd
        if image is not None and i < len(grids) - 1:
            h[start:stop] += grids[i + 1]

    final_gamma = store.get_f32(f"{prefix}norm.weight")
    h_norm = rmsnorm_f32(h, final_gamma, cfg.eps)
    peak_final_ch = np.max(np.abs(h_norm), axis=0).astype(np.float32)

    return h_norm, CalibrationPeaks(
        in_norm=peak_in_norm,
        attn_ctx=peak_attn_ctx,
        post_norm=peak_post_norm,
        swiglu_per_ch=peak_swiglu,
        final_norm_per_ch=peak_final_ch,
    )


def calibrate_fp32_activations(
    store: SafetensorsStore,
    cfg: Qwen3VlTextConfig,
    prefix: str,
    rotary_table: np.ndarray,
    prompts: List[List[int]],
) -> CalibrationPeaks:
    """Take maxima across independently prefetched prompts with fresh causal histories."""
    if not prompts:
        raise ValueError("calibration requires at least one prompt")
    runs = [fp32_prefill(store, cfg, prefix, rotary_table, prompt)[1] for prompt in prompts]
    return CalibrationPeaks(
        in_norm=np.max([run.in_norm for run in runs], axis=0).tolist(),
        attn_ctx=np.max([run.attn_ctx for run in runs], axis=0).tolist(),
        post_norm=np.max([run.post_norm for run in runs], axis=0).tolist(),
        swiglu_per_ch=list(np.max([run.swiglu_per_ch for run in runs], axis=0)),
        final_norm_per_ch=np.max([run.final_norm_per_ch for run in runs], axis=0),
    )


def run_fp32_greedy_reference(
    model_dir: Path,
    prompt: List[int],
    decode_steps: int,
    out_json: Path,
    out_hidden: Optional[Path] = None,
) -> Dict[str, object]:
    """Compute FP32 greedy token IDs, per-step logit margins, and final hidden FNV hashes."""
    if not prompt:
        raise ValueError("prompt must be non-empty")
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")

    cfg = load_qwen3vl_text_config(model_dir)
    store = SafetensorsStore(model_dir)
    prefix = store.find_prefix()
    check_no_layer_biases(store, prefix, cfg.num_layers)
    lm_head_key = store.resolve_lm_head_key(prefix, cfg.tie_word_embeddings)

    total_pos = len(prompt) + decode_steps
    capacity = ((total_pos + 63) // 64) * 64
    rotary_table, mrope_diff = build_and_verify_text_mrope_table(cfg, capacity)
    print(
        f"ref: layers={cfg.num_layers} width={cfg.width} heads={cfg.heads}/{cfg.kv_heads} "
        f"head_dim={cfg.head_dim} vocab={cfg.vocab} theta={cfg.rope_theta} "
        f"tie={cfg.tie_word_embeddings} mrope={list(cfg.mrope_section)} "
        f"interleaved={cfg.mrope_interleaved} text_mrope_vs_1d_max_diff={mrope_diff:.3e}"
    )

    embed_w = store.get_f32(f"{prefix}embed_tokens.weight")
    final_gamma = store.get_f32(f"{prefix}norm.weight")
    lm_head_w = embed_w if cfg.tie_word_embeddings else store.get_f32(lm_head_key)

    k_cache = np.zeros((cfg.num_layers, cfg.kv_heads, total_pos, cfg.head_dim), dtype=np.float32)
    v_cache = np.zeros((cfg.num_layers, cfg.kv_heads, total_pos, cfg.head_dim), dtype=np.float32)
    group = cfg.heads // cfg.kv_heads
    scale = np.float32(1.0 / math.sqrt(cfg.head_dim))

    def step_layer(layer_idx: int, x: np.ndarray, pos_start: int) -> np.ndarray:
        """Run layer `layer_idx` over `x` (`[S, D]`), appending K/V at `pos_start..pos_start+S`."""
        s = x.shape[0]
        lp = f"{prefix}layers.{layer_idx}."
        n0 = rmsnorm_f32(x, store.get_f32(f"{lp}input_layernorm.weight"), cfg.eps)
        q = (n0 @ store.get_f32(f"{lp}self_attn.q_proj.weight").T).reshape(s, cfg.heads, cfg.head_dim)
        k = (n0 @ store.get_f32(f"{lp}self_attn.k_proj.weight").T).reshape(s, cfg.kv_heads, cfg.head_dim)
        v = (n0 @ store.get_f32(f"{lp}self_attn.v_proj.weight").T).reshape(s, cfg.kv_heads, cfg.head_dim)

        rope = rotary_table[pos_start : pos_start + s]
        q = apply_rope_half_pair_f32(rmsnorm_f32(q, store.get_f32(f"{lp}self_attn.q_norm.weight"), cfg.eps), rope[:, None, :])
        k = apply_rope_half_pair_f32(rmsnorm_f32(k, store.get_f32(f"{lp}self_attn.k_norm.weight"), cfg.eps), rope[:, None, :])

        for kv in range(cfg.kv_heads):
            k_cache[layer_idx, kv, pos_start : pos_start + s, :] = k[:, kv, :]
            v_cache[layer_idx, kv, pos_start : pos_start + s, :] = v[:, kv, :]

        ctx = np.zeros((s, cfg.heads, cfg.head_dim), dtype=np.float32)
        for j in range(s):
            live = pos_start + j + 1
            for head in range(cfg.heads):
                kv = head // group
                scores = (k_cache[layer_idx, kv, :live, :] @ q[j, head, :]) * scale
                scores = scores - np.max(scores)
                w = np.exp(scores)
                w = w / np.sum(w)
                ctx[j, head, :] = w @ v_cache[layer_idx, kv, :live, :]

        h1 = x + (ctx.reshape(s, cfg.q_words) @ store.get_f32(f"{lp}self_attn.o_proj.weight").T)
        n1 = rmsnorm_f32(h1, store.get_f32(f"{lp}post_attention_layernorm.weight"), cfg.eps)
        prod = silu_f32(n1 @ store.get_f32(f"{lp}mlp.gate_proj.weight").T) * (
            n1 @ store.get_f32(f"{lp}mlp.up_proj.weight").T
        )
        return h1 + (prod @ store.get_f32(f"{lp}mlp.down_proj.weight").T)

    # Prefill the entire prompt once layer-by-layer.
    h_prompt = embed_w[np.asarray(prompt, dtype=np.int64)].copy()
    for i in range(cfg.num_layers):
        h_prompt = step_layer(i, h_prompt, 0)

    steps_out: List[Dict[str, object]] = []
    hidden_rows: List[np.ndarray] = []

    def score_step(step_idx: int, pos: int, input_token: int, h_row: np.ndarray) -> int:
        h_f32 = h_row.astype("<f4", copy=False)
        hidden_rows.append(h_f32.copy())
        h_fnv = f"{fnv1a_64(h_f32.tobytes()):016x}"
        h_norm = rmsnorm_f32(h_f32, final_gamma, cfg.eps)
        logits = (lm_head_w @ h_norm).astype(np.float32)
        top5_idx = np.argpartition(logits, -5)[-5:]
        top5_idx = top5_idx[np.argsort(-logits[top5_idx], kind="stable")]
        top1_id = int(top5_idx[0])
        top2_id = int(top5_idx[1])
        top1_val = float(logits[top1_id])
        top2_val = float(logits[top2_id])
        margin = top1_val - top2_val
        entry = {
            "step": step_idx,
            "pos": pos,
            "input_token": input_token,
            "predicted_token": top1_id,
            "top1_logit": top1_val,
            "top2_token": top2_id,
            "top2_logit": top2_val,
            "margin": margin,
            "top5": [[int(idx), float(logits[idx])] for idx in top5_idx],
            "hidden_fnv": h_fnv,
        }
        steps_out.append(entry)
        print(
            f"ref step={step_idx} pos={pos} in_tok={input_token} pred_tok={top1_id} "
            f"top1={top1_val:.4f} top2={top2_val:.4f}({top2_id}) margin={margin:.4f} hidden_fnv={h_fnv}"
        )
        return top1_id

    next_tok = score_step(0, len(prompt) - 1, prompt[-1], h_prompt[-1])
    for step_idx in range(1, decode_steps):
        pos = len(prompt) - 1 + step_idx
        h_cur = embed_w[next_tok : next_tok + 1].copy()
        for i in range(cfg.num_layers):
            h_cur = step_layer(i, h_cur, pos)
        next_tok = score_step(step_idx, pos, next_tok, h_cur[0])

    payload = {
        "version": 1,
        "model_dir": str(model_dir),
        "prompt": list(prompt),
        "steps": steps_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    if out_hidden is not None:
        out_hidden.parent.mkdir(parents=True, exist_ok=True)
        np.stack(hidden_rows, axis=0).astype("<f4").tofile(out_hidden)
    return payload


def parse_prompt(spec: str) -> List[int]:
    vals = [int(tok.strip()) for tok in spec.split(",") if tok.strip()]
    if not vals:
        raise ValueError("empty --prompt")
    return vals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Hugging Face Qwen3-VL checkpoint directory (config.json + safetensors)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output reference.json path")
    parser.add_argument("--hidden-out", type=Path, default=None, help="Optional raw FP32 final hidden rows output (.f32)")
    parser.add_argument(
        "--prompt",
        default=",".join(map(str, DEFAULT_PROMPT)),
        help="Comma-separated prompt token IDs",
    )
    parser.add_argument("--steps", type=int, default=8, help="Number of greedy decode steps to record")
    args = parser.parse_args()
    run_fp32_greedy_reference(args.model_dir, parse_prompt(args.prompt), args.steps, args.output, args.hidden_out)


if __name__ == "__main__":
    main()
