#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Add Step-A NPU graphs and tables to an existing dx_open_vlm or dx_open_llm --lfm3 pack.

Reads embeddings, per-layer embeddings (Gemma 4), and RMSNorm weights from the model's
safetensors checkpoint, combines them with the existing pack's headXX.dxnn shards and
scales.f32, and emits `<out-dir>/step_a_manifest.json` together with all Step-A graphs and
arena tables:

  - step_a_embed.dxnn + embed_table.bin (2-plane INT8 + per-row FP32 scale)
  - step_a_vision_splice.dxnn (bit-equal pure-DMA FP32 copy for multimodal vision splice)
  - step_a_rmsnorm.dxnn (WEIGHT = gamma, rebound per layer via Session::arena_call)
  - step_a_residual_add.dxnn (residual add + DeepStack injection)
  - step_a_residual_rmsnorm.dxnn (Qwen3-VL-2B, Qwen3.5, Nemotron-3-Nano)
  - step_a_rmsnorm_residual.dxnn (LFM3, Gemma 4)
  - step_a_rmsnorm_residual_scaled.dxnn (Gemma 4 post_ple + layer_scalar)
  - step_a_ple_embed.dxnn + ple_table.bin + step_a_ple_combine.dxnn + step_a_stage_ple.dxnn (Gemma 4)
  - step_a_final_norm_head.dxnn (and step_a_head_absmax.dxnn for LFM3 mega/chain packs)
  - headXX_argmax.dxnn (with scales.f32 out_s folded into scale and bias)
  - step_a_argmax_reduce.dxnn (64-wide cross-shard argmax with lowest-index tie break)
  - norm_table.bin (64-byte aligned FP32 norm/scalar table for arena WEIGHT rebinding)

Supported model kinds (implementation order):
  1. qwen3       (Qwen3-VL-2B)
  2. lfm3        (LFM3-1.7B / LFM3-VL-2B)
  3. qwen35      (Qwen3.5 0.8B / 2B / 4B)
  4. nemotron_h  (Nemotron-3-Nano 4B)
  5. gemma4      (Gemma 4 E2B / E4B)
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

UNIT = 64
EMBED_PLANE_K = 256.0
LFM3_LAYERS = 24
LFM3_WIDTH = 2048
LFM3_FFN = 7680
LFM3_VOCAB = 128000
LFM3_EPS = 1e-5
LFM3_FILTER = 7
LFM3_HEADS = 16
LFM3_KV_HEADS = 4
LFM3_HEAD_DIM = 128
LFM3_QKV_GATE = LFM3_WIDTH + 2 * (LFM3_KV_HEADS * LFM3_HEAD_DIM) + LFM3_HEADS  # 3088
LFM3_CONV_LAYERS = {i for i in range(LFM3_LAYERS) if not (i % 4 == 2 or (i > 0 and i % 4 == 0))}


class SafetensorsReader:
    """Lazy reader over a single .safetensors file or sharded HF checkpoint directory."""

    def __init__(self, path: Path):
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise SystemExit(f"safetensors package is required: {exc}") from exc
        self._safe_open = safe_open
        self._handles = {}
        self._weight_map: Dict[str, Path] = {}

        if path.is_file():
            with safe_open(str(path), framework="numpy") as f:
                for k in f.keys():
                    self._weight_map[k] = path
        elif path.is_dir():
            index = path / "model.safetensors.index.json"
            if index.exists():
                wm = json.loads(index.read_text())["weight_map"]
                for k, fname in wm.items():
                    self._weight_map[k] = path / fname
            else:
                files = sorted(path.glob("*.safetensors"))
                if not files:
                    raise SystemExit(f"no .safetensors files found in {path}")
                for sf in files:
                    with safe_open(str(sf), framework="numpy") as f:
                        for k in f.keys():
                            self._weight_map[k] = sf
        else:
            raise SystemExit(f"safetensors path does not exist: {path}")

    def keys(self) -> List[str]:
        return list(self._weight_map.keys())

    def has(self, key: str) -> bool:
        return key in self._weight_map

    def get_f32(self, key: str) -> np.ndarray:
        sf = self._weight_map[key]
        if sf not in self._handles:
            self._handles[sf] = self._safe_open(str(sf), framework="pt")
        t = self._handles[sf].get_tensor(key)
        return t.detach().float().cpu().numpy().copy()

    def first_key(self, candidates: List[str]) -> str:
        for k in candidates:
            if k in self._weight_map:
                return k
        raise KeyError(f"none of {candidates} found in safetensors (sample keys: {self.keys()[:8]})")

    def find_prefix(self, suffixes: List[str]) -> str:
        prefixes = [
            "model.language_model.",
            "language_model.model.",
            "model.",
            "backbone.",
            "",
        ]
        for pref in prefixes:
            for suf in suffixes:
                if f"{pref}{suf}" in self._weight_map:
                    return pref
        raise KeyError(f"could not locate model prefix for any of {suffixes}")


def read_dims(pack: Path) -> Dict[str, List[str]]:
    kv: Dict[str, List[str]] = {}
    for line in (pack / "dims.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            kv.setdefault(parts[0], []).extend(parts[1:])
    return kv


def read_graphs_txt(pack: Path) -> List[Tuple[str, int, int]]:
    rows: List[Tuple[str, int, int]] = []
    for line in (pack / "graphs.txt").read_text().splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) != 3:
            continue
        rows.append((parts[0], int(parts[1]), int(parts[2])))
    return rows


def read_lfm3_head_info(pack: Path, graphs: Path) -> Tuple[np.ndarray, List[Tuple[str, int, np.ndarray]]]:
    """Extract LFM3 head input scales and per-shard output scales from pack/scales.f32 and layout.txt."""
    words = (pack / "layout.txt").read_text().split()
    if len(words) != 4 or words[0] != "lfm3" or words[1] != "1":
        raise SystemExit(f"unexpected LFM3 layout.txt: {words}")
    head_shards, mlp_shards = int(words[2]), int(words[3])
    head_rows = math.ceil(math.ceil(LFM3_VOCAB / head_shards) / 64) * 64
    scales = np.fromfile(pack / "scales.f32", dtype="<f4")
    # Walk decode scales in the exact order of lfm3.rs::GraphPlan::build.
    off = 0
    for i in range(LFM3_LAYERS):
        op_rows = 3 * LFM3_WIDTH if i in LFM3_CONV_LAYERS else LFM3_QKV_GATE
        off += LFM3_WIDTH + op_rows
        off += 2 * LFM3_WIDTH
        off += mlp_shards * LFM3_WIDTH + 2 * LFM3_FFN
        off += LFM3_FFN + LFM3_WIDTH

    head_in_s = scales[off : off + LFM3_WIDTH].copy()
    head_shards_info: List[Tuple[str, int, np.ndarray]] = []
    for s in range(head_shards):
        rows = min(head_rows, LFM3_VOCAB - s * head_rows)
        in_s = scales[off : off + LFM3_WIDTH]
        if not np.allclose(in_s, head_in_s, rtol=0, atol=0):
            raise SystemExit(f"LFM3 head{s:02} input scales differ from head00; cannot share final_norm_head")
        off += LFM3_WIDTH
        out_s = scales[off : off + rows].copy()
        off += rows
        head_shards_info.append((f"head{s:02}", rows, out_s))
    if off != scales.size:
        raise SystemExit(f"LFM3 scales.f32 length mismatch: walked {off} floats, file has {scales.size}")
    return head_in_s, head_shards_info


def read_vlm_head_info(pack: Path, width: int) -> Tuple[np.ndarray, List[Tuple[str, int, np.ndarray]]]:
    """Extract VLM head input scales and per-shard output scales from pack/graphs.txt + scales.f32."""
    entries = read_graphs_txt(pack)
    scales = np.fromfile(pack / "scales.f32", dtype="<f4")
    off = 0
    head_in_s: Optional[np.ndarray] = None
    shards: List[Tuple[str, int, np.ndarray]] = []
    for name, inp, out in entries:
        in_s = scales[off : off + inp]
        out_s = scales[off + inp : off + inp + out]
        off += inp + out
        if name.startswith("head"):
            if inp != width:
                raise SystemExit(f"head shard {name} input {inp} != width {width}")
            if head_in_s is None:
                head_in_s = in_s.copy()
            elif not np.allclose(in_s, head_in_s, rtol=0, atol=0):
                raise SystemExit(f"head shard {name} input scales differ from first head shard")
            shards.append((name, out, out_s.copy()))
    if head_in_s is None or not shards:
        raise SystemExit("no head shards found in graphs.txt")
    return head_in_s, shards


def run_dxcc(dxcc: Path, args: List[str]) -> None:
    cmd = [str(dxcc)] + args
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def encode_embed_table_2plane(rows: np.ndarray, scale: float = 1.0) -> bytes:
    """Encode float32 [V, D] matrix into 2-plane INT8 + FP32 scale rows (2*D + 64 B each).

    Matches `dxcc_target::m1a_graph::encode_embed_row_2plane` identically.
    """
    rows = np.asarray(rows, dtype=np.float32)
    assert rows.ndim == 2
    v, d = rows.shape
    assert d % 64 == 0 and 64 <= d <= 4032, f"unsupported width {d}"
    stride = 2 * d + UNIT
    out = bytearray(v * stride)
    if scale != 1.0:
        rows = rows * np.float32(scale)
    # Vectorized per-chunk encoding matching f64 round/clamp semantics of encode_embed_row_2plane.
    chunk = 4096
    for start in range(0, v, chunk):
        end = min(v, start + chunk)
        block = rows[start:end].astype(np.float64)
        max_abs = np.max(np.abs(block), axis=1)
        sc = np.where(max_abs > 0.0, (max_abs / 127.0).astype(np.float32), np.float32(0.0))
        inv = np.where(sc > 0.0, 1.0 / sc.astype(np.float64), 0.0)[:, None]
        xs = block * inv
        # Rust f64::round rounds half away from zero.
        qh = np.clip(np.sign(xs) * np.floor(np.abs(xs) + 0.5), -127.0, 127.0).astype(np.int8)
        rem = EMBED_PLANE_K * (xs - qh.astype(np.float64))
        ql = np.clip(np.sign(rem) * np.floor(np.abs(rem) + 0.5), -128.0, 127.0).astype(np.int8)
        for i in range(end - start):
            base = (start + i) * stride
            out[base : base + d] = qh[i].tobytes()
            out[base + d : base + 2 * d] = ql[i].tobytes()
            out[base + 2 * d : base + 2 * d + 4] = np.float32(sc[i]).tobytes()
    return bytes(out)


def pack_norm_table(rows: List[Tuple[str, bytes]]) -> Tuple[bytes, Dict[str, int]]:
    buf = bytearray()
    offsets: Dict[str, int] = {}
    for name, payload in rows:
        assert len(buf) % UNIT == 0
        assert len(payload) % UNIT == 0, f"norm row {name} length {len(payload)} is not 64-byte aligned"
        offsets[name] = len(buf)
        buf.extend(payload)
    return bytes(buf), offsets


def encode_f32_row(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype="<f4").reshape(-1)
    assert arr.size % 16 == 0, f"f32 row len {arr.size} not 64-byte aligned"
    return arr.tobytes()


def encode_norm_scalar_row(gamma: np.ndarray, scalar: float) -> bytes:
    arr = np.asarray(gamma, dtype="<f4").reshape(-1)
    pad = bytearray(UNIT)
    pad[0:4] = np.float32(scalar).tobytes()
    return arr.tobytes() + bytes(pad)


def resolve_norm(
    st_vec: np.ndarray,
    pack_vec: Optional[np.ndarray],
    zero_centered_default: bool,
    prefer_pack_norms: bool,
    label: str,
) -> np.ndarray:
    """Resolve effective RMSNorm gamma from safetensors, reconciling +1.0 offset or folded pack norms."""
    cand = st_vec + 1.0 if zero_centered_default else st_vec
    if pack_vec is None:
        return cand.astype(np.float32)
    diff_direct = float(np.max(np.abs(st_vec - pack_vec)))
    diff_plus1 = float(np.max(np.abs((st_vec + 1.0) - pack_vec)))
    if diff_plus1 < diff_direct and diff_plus1 < 1e-3:
        return (st_vec + 1.0).astype(np.float32)
    if diff_direct <= diff_plus1 and diff_direct < 1e-3:
        return st_vec.astype(np.float32)
    if prefer_pack_norms:
        print(
            f"[info] {label}: using pack/host.f32 norm (folded scales detected; "
            f"max|st-pack|={diff_direct:.3e}, max|(1+st)-pack|={diff_plus1:.3e})"
        )
        return pack_vec.astype(np.float32)
    print(
        f"[warn] {label}: safetensors norm differs from pack/host.f32 "
        f"(max|st-pack|={diff_direct:.3e}, max|(1+st)-pack|={diff_plus1:.3e}); "
        f"pass --prefer-pack-norms if the pack folds ffn.txt/raw.txt scales into host.f32"
    )
    return cand.astype(np.float32)


def read_pack_host_norms(kind: str, pack: Path, dims: Dict[str, List[str]]) -> Dict[str, np.ndarray]:
    """Read norm vectors from pack/host.f32 (if present) for cross-checking or folded-scale packs."""
    host_path = pack / "host.f32"
    if not host_path.exists():
        return {}
    h = np.fromfile(host_path, dtype="<f4")
    pos = 0

    def take(n: int) -> np.ndarray:
        nonlocal pos
        out = h[pos : pos + n].copy()
        pos += n
        return out

    norms: Dict[str, np.ndarray] = {}
    if kind == "qwen3":
        l, d, hd = int(dims["layers"][0]), int(dims["width"][0]), int(dims["head_dim"][0])
        for i in range(l):
            norms[f"l{i:02}_in_norm"] = take(d)
            norms[f"l{i:02}_post_norm"] = take(d)
            _ = take(hd)
            _ = take(hd)
        norms["final_norm"] = take(d)
    elif kind == "lfm3":
        for i in range(LFM3_LAYERS):
            norms[f"l{i:02}_in_norm"] = take(LFM3_WIDTH)
            norms[f"l{i:02}_post_op_norm"] = take(LFM3_WIDTH)
            norms[f"l{i:02}_pre_ffn_norm"] = take(LFM3_WIDTH)
            norms[f"l{i:02}_post_ffn_norm"] = take(LFM3_WIDTH)
            if i in LFM3_CONV_LAYERS:
                _ = take(LFM3_FILTER * LFM3_WIDTH)
            else:
                _ = take(2 * LFM3_HEAD_DIM)
        norms["final_norm"] = take(LFM3_WIDTH)
    elif kind == "qwen35":
        l, d, hd = int(dims["layers"][0]), int(dims["width"][0]), int(dims["head_dim"][0])
        hk, hv = int(dims["lin_k_heads"][0]), int(dims["lin_v_heads"][0])
        dk, dv, k = int(dims["lin_k_dim"][0]), int(dims["lin_v_dim"][0]), int(dims["conv_kernel"][0])
        conv_dim = 2 * hk * dk + hv * dv
        types = dims["layer_types"][0]
        for i in range(l):
            norms[f"l{i:02}_in_norm"] = take(d)
            norms[f"l{i:02}_post_norm"] = take(d)
            if types[i] == "F":
                _ = take(hd)
                _ = take(hd)
            else:
                _ = take(conv_dim * k)
                _ = take(hv)
                _ = take(hv)
                _ = take(dv)
        norms["final_norm"] = take(d)
    elif kind == "nemotron_h":
        l, d = int(dims["layers"][0]), int(dims["width"][0])
        mh, md, state = int(dims["mamba_heads"][0]), int(dims["mamba_head_dim"][0]), int(dims["state_dim"][0])
        groups, kernel = int(dims["mamba_groups"][0]), int(dims["conv_kernel"][0])
        inner = mh * md
        conv = 2 * groups * state + inner
        types = dims["layer_types"][0]
        for i in range(l):
            norms[f"l{i:02}_in_norm"] = take(d)
            if types[i] == "M":
                _ = take(conv * kernel)
                _ = take(conv)
                _ = take(mh)
                _ = take(mh)
                _ = take(mh)
                _ = take(inner)
        norms["final_norm"] = take(d)
    elif kind == "gemma4":
        l, d, p = int(dims["layers"][0]), int(dims["width"][0]), int(dims["ple_dim"][0])
        hd, ghd = int(dims["head_dim"][0]), int(dims["global_head_dim"][0])
        types = dims["layer_types"][0]
        kv_source = [int(x) for x in dims["kv_source"][1:]]
        norms["ple_norm"] = take(p)
        for i in range(l):
            full = types[i] == "F"
            shared = kv_source[i] != i
            lhd = ghd if full else hd
            norms[f"l{i:02}_in_norm"] = take(d)
            norms[f"l{i:02}_post_op_norm"] = take(d)
            norms[f"l{i:02}_pre_ffn_norm"] = take(d)
            norms[f"l{i:02}_post_ffn_norm"] = take(d)
            norms[f"l{i:02}_post_ple_norm"] = take(d)
            _ = take(lhd)
            if not shared:
                _ = take(lhd)
            norms[f"l{i:02}_scalar"] = take(1)
        norms["final_norm"] = take(d)
    return norms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["qwen3", "lfm3", "qwen35", "nemotron_h", "gemma4"], required=True)
    ap.add_argument("--pack", type=Path, required=True, help="Existing pack directory (dims.txt/layout.txt, scales.f32)")
    ap.add_argument("--graphs", type=Path, required=True, help="Existing graphs directory containing headXX.dxnn")
    ap.add_argument("--safetensors", type=Path, required=True, help="HF checkpoint dir or single .safetensors file")
    ap.add_argument("--dxcc", type=Path, required=True, help="Path to built dxcc binary")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <graphs>/step_a)")
    ap.add_argument("--bits", type=int, default=None, help="Optional weight bit-width override for headXX_argmax.dxnn")
    ap.add_argument("--fast-rsqrt", action="store_true", help="Use 1-table fast rsqrt in Step-A RMSNorm graphs")
    ap.add_argument(
        "--prefer-pack-norms",
        action="store_true",
        help="Use pack/host.f32 norms when folded ffn.txt/raw.txt scales differ from raw safetensors",
    )
    ap.add_argument("--skip-validate", action="store_true", help="Skip dxcc validate on emitted graphs")
    ap.add_argument("--profile", default="own", help="dxcc output profile (own or dxcom)")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.graphs / "step_a")
    out_dir.mkdir(parents=True, exist_ok=True)
    st = SafetensorsReader(args.safetensors)

    dims = {} if args.kind == "lfm3" else read_dims(args.pack)
    pack_norms = read_pack_host_norms(args.kind, args.pack, dims)

    if args.kind == "lfm3":
        width, vocab, layers, eps = LFM3_WIDTH, LFM3_VOCAB, LFM3_LAYERS, LFM3_EPS
        embed_scale, ple_dim, ple_scale = 1.0, None, 1.0
        head_in_s, head_shards = read_lfm3_head_info(args.pack, args.graphs)
    else:
        width = int(dims["width"][0])
        vocab = int(dims["vocab"][0])
        layers = int(dims["layers"][0])
        eps = float(dims["eps"][0])
        embed_scale = float(dims["embed_scale"][0]) if args.kind == "gemma4" else 1.0
        ple_dim = int(dims["ple_dim"][0]) if args.kind == "gemma4" else None
        ple_scale = float(dims["ple_embed_scale"][0]) if args.kind == "gemma4" else 1.0
        head_in_s, head_shards = read_vlm_head_info(args.pack, width)

    prefix = st.find_prefix(["embed_tokens.weight", "embeddings.weight"])
    embed_key = st.first_key([f"{prefix}embed_tokens.weight", f"{prefix}embeddings.weight"])
    embed_w = st.get_f32(embed_key)
    if embed_w.shape != (vocab, width):
        raise SystemExit(f"embedding tensor {embed_key} shape {embed_w.shape} != ({vocab}, {width})")

    with tempfile.TemporaryDirectory(prefix="dx_step_a_") as tmp_s:
        tmp = Path(tmp_s)

        # 1. Embedding lookup graph + 2-plane arena table (pre-multiplied by embed_scale for Gemma 4).
        embed_npy = tmp / "embed.npy"
        np.save(embed_npy, embed_w.astype(np.float32))
        embed_args = [
            "embed-table",
            "--npy",
            str(embed_npy),
            "--scale",
            str(embed_scale),
            "--graph-name",
            "step_a_embed.dxnn",
            "--table-name",
            "embed_table.bin",
            "--index-name",
            "embed_index.json",
            "--out-dir",
            str(out_dir),
            "--profile",
            args.profile,
        ]
        run_dxcc(args.dxcc, embed_args)

        # 2. Bit-equal pure-DMA vision splice copy graph (all multimodal kinds).
        vision_splice_graph: Optional[str] = None
        if args.kind in ("qwen3", "lfm3", "qwen35", "gemma4"):
            vision_splice_graph = "step_a_vision_splice.dxnn"
            run_dxcc(
                args.dxcc,
                [
                    "vision-splice",
                    "--ch",
                    str(width),
                    "-o",
                    str(out_dir / vision_splice_graph),
                    "--profile",
                    args.profile,
                ],
            )

        # 3. Reusable norm + residual graphs (single graph per op kind, WEIGHT rebound from norm_table.bin).
        fast_flag = ["--fast-rsqrt"] if args.fast_rsqrt else []
        stage64_graph = "step_a_stage64.dxnn"
        run_dxcc(
            args.dxcc,
            ["stage-copy", "--ch", "64", "-o", str(out_dir / stage64_graph), "--profile", args.profile],
        )
        rmsnorm_graph = "step_a_rmsnorm.dxnn"
        run_dxcc(
            args.dxcc,
            ["rmsnorm-graph", "--dim", str(width), "--eps", str(eps), "-o", str(out_dir / rmsnorm_graph), "--profile", args.profile]
            + fast_flag,
        )

        residual_add_graph = "step_a_residual_add.dxnn"
        run_dxcc(
            args.dxcc,
            ["residual-add", "--dim", str(width), "-o", str(out_dir / residual_add_graph), "--profile", args.profile],
        )

        residual_rmsnorm_graph: Optional[str] = None
        rmsnorm_residual_graph: Optional[str] = None
        rmsnorm_residual_scaled_graph: Optional[str] = None
        if args.kind in ("qwen3", "qwen35", "nemotron_h"):
            residual_rmsnorm_graph = "step_a_residual_rmsnorm.dxnn"
            run_dxcc(
                args.dxcc,
                [
                    "residual-rmsnorm",
                    "--dim",
                    str(width),
                    "--eps",
                    str(eps),
                    "-o",
                    str(out_dir / residual_rmsnorm_graph),
                    "--profile",
                    args.profile,
                ]
                + fast_flag,
            )
        if args.kind in ("lfm3", "gemma4"):
            rmsnorm_residual_graph = "step_a_rmsnorm_residual.dxnn"
            run_dxcc(
                args.dxcc,
                [
                    "rmsnorm-residual",
                    "--dim",
                    str(width),
                    "--eps",
                    str(eps),
                    "-o",
                    str(out_dir / rmsnorm_residual_graph),
                    "--profile",
                    args.profile,
                ]
                + fast_flag,
            )
        if args.kind == "gemma4":
            rmsnorm_residual_scaled_graph = "step_a_rmsnorm_residual_scaled.dxnn"
            run_dxcc(
                args.dxcc,
                [
                    "rmsnorm-residual",
                    "--dim",
                    str(width),
                    "--eps",
                    str(eps),
                    "--scalar",
                    "1.0",
                    "-o",
                    str(out_dir / rmsnorm_residual_scaled_graph),
                    "--profile",
                    args.profile,
                ]
                + fast_flag,
            )

        # 4. Collect RMSNorm gammas from safetensors into norm_table.bin.
        norm_rows: List[Tuple[str, bytes]] = []
        layer_norm_keys: List[Dict[str, Optional[str]]] = []

        final_key = st.first_key([f"{prefix}norm.weight", f"{prefix}norm_f.weight", f"{prefix}embedding_norm.weight"])
        final_gamma = resolve_norm(
            st.get_f32(final_key),
            pack_norms.get("final_norm"),
            zero_centered_default=(args.kind == "qwen35"),
            prefer_pack_norms=args.prefer_pack_norms,
            label="final_norm",
        )
        norm_rows.append(("final_norm", encode_f32_row(final_gamma)))

        for i in range(layers):
            entry: Dict[str, Optional[str]] = {
                "in_norm": None,
                "post_norm": None,
                "post_op_norm": None,
                "pre_ffn_norm": None,
                "post_ffn_norm": None,
                "post_ple_scaled": None,
            }
            if args.kind in ("qwen3", "qwen35"):
                in_k = f"{prefix}layers.{i}.input_layernorm.weight"
                post_k = f"{prefix}layers.{i}.post_attention_layernorm.weight"
                in_g = resolve_norm(
                    st.get_f32(in_k),
                    pack_norms.get(f"l{i:02}_in_norm"),
                    zero_centered_default=(args.kind == "qwen35"),
                    prefer_pack_norms=args.prefer_pack_norms,
                    label=f"l{i:02}_in_norm",
                )
                post_g = resolve_norm(
                    st.get_f32(post_k),
                    pack_norms.get(f"l{i:02}_post_norm"),
                    zero_centered_default=(args.kind == "qwen35"),
                    prefer_pack_norms=args.prefer_pack_norms,
                    label=f"l{i:02}_post_norm",
                )
                norm_rows.append((f"l{i:02}_in_norm", encode_f32_row(in_g)))
                norm_rows.append((f"l{i:02}_post_norm", encode_f32_row(post_g)))
                entry["in_norm"] = f"l{i:02}_in_norm"
                entry["post_norm"] = f"l{i:02}_post_norm"
            elif args.kind == "lfm3":
                in_k = st.first_key([f"{prefix}layers.{i}.operator_norm.weight", f"{prefix}layers.{i}.input_layernorm.weight"])
                po_k = st.first_key([f"{prefix}layers.{i}.post_operator_norm.weight", f"{prefix}layers.{i}.post_attention_layernorm.weight"])
                pf_k = st.first_key([f"{prefix}layers.{i}.ffn_norm.weight", f"{prefix}layers.{i}.pre_feedforward_layernorm.weight"])
                pfo_k = st.first_key([f"{prefix}layers.{i}.post_ffn_norm.weight", f"{prefix}layers.{i}.post_feedforward_layernorm.weight"])
                for slot, key in [
                    ("in_norm", in_k),
                    ("post_op_norm", po_k),
                    ("pre_ffn_norm", pf_k),
                    ("post_ffn_norm", pfo_k),
                ]:
                    g = resolve_norm(
                        st.get_f32(key),
                        pack_norms.get(f"l{i:02}_{slot}"),
                        zero_centered_default=False,
                        prefer_pack_norms=args.prefer_pack_norms,
                        label=f"l{i:02}_{slot}",
                    )
                    norm_rows.append((f"l{i:02}_{slot}", encode_f32_row(g)))
                    entry[slot] = f"l{i:02}_{slot}"
            elif args.kind == "nemotron_h":
                in_k = st.first_key([f"{prefix}layers.{i}.norm.weight", f"{prefix}layers.{i}.input_layernorm.weight"])
                in_g = resolve_norm(
                    st.get_f32(in_k),
                    pack_norms.get(f"l{i:02}_in_norm"),
                    zero_centered_default=False,
                    prefer_pack_norms=args.prefer_pack_norms,
                    label=f"l{i:02}_in_norm",
                )
                norm_rows.append((f"l{i:02}_in_norm", encode_f32_row(in_g)))
                entry["in_norm"] = f"l{i:02}_in_norm"
            elif args.kind == "gemma4":
                for slot, candidates in [
                    ("in_norm", [f"{prefix}layers.{i}.input_layernorm.weight"]),
                    ("post_op_norm", [f"{prefix}layers.{i}.post_attention_layernorm.weight"]),
                    ("pre_ffn_norm", [f"{prefix}layers.{i}.pre_feedforward_layernorm.weight"]),
                    ("post_ffn_norm", [f"{prefix}layers.{i}.post_feedforward_layernorm.weight"]),
                ]:
                    g = resolve_norm(
                        st.get_f32(st.first_key(candidates)),
                        pack_norms.get(f"l{i:02}_{slot}"),
                        zero_centered_default=False,
                        prefer_pack_norms=args.prefer_pack_norms,
                        label=f"l{i:02}_{slot}",
                    )
                    norm_rows.append((f"l{i:02}_{slot}", encode_f32_row(g)))
                    entry[slot] = f"l{i:02}_{slot}"
                ple_k = f"{prefix}layers.{i}.post_per_layer_input_norm.weight"
                ple_g = resolve_norm(
                    st.get_f32(ple_k),
                    pack_norms.get(f"l{i:02}_post_ple_norm"),
                    zero_centered_default=False,
                    prefer_pack_norms=args.prefer_pack_norms,
                    label=f"l{i:02}_post_ple_norm",
                )
                sc_key = f"{prefix}layers.{i}.layer_scalar"
                scalar = float(st.get_f32(sc_key).reshape(-1)[0]) if st.has(sc_key) else float(pack_norms[f"l{i:02}_scalar"][0])
                norm_rows.append((f"l{i:02}_post_ple_scaled", encode_norm_scalar_row(ple_g, scalar)))
                entry["post_ple_scaled"] = f"l{i:02}_post_ple_scaled"
            layer_norm_keys.append(entry)

        norm_blob, norm_offs = pack_norm_table(norm_rows)
        (out_dir / "norm_table.bin").write_bytes(norm_blob)

        # 5. Gemma 4 PLE table, PLE embed graph, PLE combine graph, and 64-wide DMA stage helper.
        ple_meta = None
        if args.kind == "gemma4":
            assert ple_dim is not None
            ple_w_key = st.first_key([f"{prefix}embed_tokens_per_layer.weight"])
            ple_w = st.get_f32(ple_w_key)
            if ple_w.shape != (vocab, layers * ple_dim):
                raise SystemExit(f"PLE tensor {ple_w_key} shape {ple_w.shape} != ({vocab}, {layers * ple_dim})")
            # Stream-encode [V * L, P] directly without calling dxcc on a 5+ GB temporary .npy.
            ple_rows = ple_w.reshape(vocab * layers, ple_dim)
            ple_stride = 2 * ple_dim + UNIT
            ple_table_bytes = encode_embed_table_2plane(ple_rows, scale=ple_scale)
            (out_dir / "ple_table.bin").write_bytes(ple_table_bytes)
            # Emit step_a_ple_embed.dxnn via dxcc embed-table on a 1-row dummy matrix.
            dummy_ple = tmp / "ple_dummy.npy"
            np.save(dummy_ple, np.zeros((1, ple_dim), dtype=np.float32))
            run_dxcc(
                args.dxcc,
                [
                    "embed-table",
                    "--npy",
                    str(dummy_ple),
                    "--graph-name",
                    "step_a_ple_embed.dxnn",
                    "--table-name",
                    "ple_dummy_table.bin",
                    "--index-name",
                    "ple_dummy_index.json",
                    "--out-dir",
                    str(tmp),
                    "--profile",
                    args.profile,
                ],
            )
            (out_dir / "step_a_ple_embed.dxnn").write_bytes((tmp / "step_a_ple_embed.dxnn").read_bytes())

            ple_norm_k = st.first_key([f"{prefix}per_layer_projection_norm.weight"])
            ple_norm_g = resolve_norm(
                st.get_f32(ple_norm_k),
                pack_norms.get("ple_norm"),
                zero_centered_default=False,
                prefer_pack_norms=args.prefer_pack_norms,
                label="ple_norm",
            )
            ple_norm_npy = tmp / "ple_norm.npy"
            np.save(ple_norm_npy, ple_norm_g.astype(np.float32))
            run_dxcc(
                args.dxcc,
                [
                    "gemma4-ple-combine",
                    "--dim",
                    str(width),
                    "--ple-norm",
                    str(ple_norm_npy),
                    "--eps",
                    str(eps),
                    "-o",
                    str(out_dir / "step_a_ple_combine.dxnn"),
                    "--profile",
                    args.profile,
                ]
                + fast_flag,
            )
            ple_meta = {
                "dim": ple_dim,
                "embed_graph": "step_a_ple_embed.dxnn",
                "table": "ple_table.bin",
                "stride": ple_stride,
                "combine_graph": "step_a_ple_combine.dxnn",
                "stage_graph": stage64_graph,
            }

        # 6. Final RMSNorm + head_in_s + absmax normalization graph (and absmax-only for LFM3 mega/chain).
        final_gamma_npy = tmp / "final_gamma.npy"
        head_in_s_npy = tmp / "head_in_s.npy"
        np.save(final_gamma_npy, final_gamma.astype(np.float32))
        np.save(head_in_s_npy, head_in_s.astype(np.float32))
        final_norm_head_graph = "step_a_final_norm_head.dxnn"
        run_dxcc(
            args.dxcc,
            [
                "final-norm-head",
                "--gamma",
                str(final_gamma_npy),
                "--in-scale",
                str(head_in_s_npy),
                "--eps",
                str(eps),
                "-o",
                str(out_dir / final_norm_head_graph),
                "--profile",
                args.profile,
            ]
            + fast_flag,
        )

        head_absmax_graph: Optional[str] = None
        if args.kind == "lfm3":
            head_absmax_graph = "step_a_head_absmax.dxnn"
            run_dxcc(
                args.dxcc,
                [
                    "final-norm-head",
                    "--in-scale",
                    str(head_in_s_npy),
                    "--absmax-only",
                    "-o",
                    str(out_dir / head_absmax_graph),
                    "--profile",
                    args.profile,
                ],
            )

        # 7. LM head argmax shards (folding out_s from scales.f32) + cross-shard argmax_reduce(64).
        head_argmax_entries = []
        for name, rows, out_s in head_shards:
            src_dxnn = args.graphs / f"{name}.dxnn"
            if not src_dxnn.exists():
                raise SystemExit(f"missing source head shard: {src_dxnn}")
            os_npy = tmp / f"{name}_out_s.npy"
            np.save(os_npy, out_s.astype(np.float32))
            dst_name = f"{name}_argmax.dxnn"
            cmd = [
                "head-argmax",
                "--from-dxnn",
                str(src_dxnn),
                "--out-scale",
                str(os_npy),
                "-o",
                str(out_dir / dst_name),
                "--profile",
                args.profile,
            ]
            if args.bits is not None:
                cmd += ["--bits", str(args.bits)]
            run_dxcc(args.dxcc, cmd)
            head_argmax_entries.append({"graph": dst_name, "rows": rows})

        if len(head_argmax_entries) > 64:
            raise SystemExit(f"{len(head_argmax_entries)} head shards exceed 64-wide argmax_reduce")
        argmax_reduce_graph = "step_a_argmax_reduce.dxnn"
        run_dxcc(
            args.dxcc,
            ["argmax-reduce", "--width", "64", "-o", str(out_dir / argmax_reduce_graph), "--profile", args.profile],
        )

    # 8. Validate every emitted DXNN graph.
    if not args.skip_validate:
        dxnn_files = sorted(str(p) for p in out_dir.glob("*.dxnn"))
        run_dxcc(args.dxcc, ["validate"] + dxnn_files)

    # 9. Write step_a_manifest.json.
    resolved_layers = [
        {k: (norm_offs[v] if v is not None else None) for k, v in entry.items()} for entry in layer_norm_keys
    ]
    manifest = {
        "version": 1,
        "kind": args.kind,
        "width": width,
        "vocab": vocab,
        "layers": layers,
        "eps": eps,
        "embed_graph": "step_a_embed.dxnn",
        "embed_table": "embed_table.bin",
        "embed_stride": 2 * width + UNIT,
        "stage64_graph": stage64_graph,
        "vision_splice_graph": vision_splice_graph,
        "rmsnorm_graph": rmsnorm_graph,
        "residual_add_graph": residual_add_graph,
        "residual_rmsnorm_graph": residual_rmsnorm_graph,
        "rmsnorm_residual_graph": rmsnorm_residual_graph,
        "rmsnorm_residual_scaled_graph": rmsnorm_residual_scaled_graph,
        "ple": ple_meta,
        "final_norm_head_graph": final_norm_head_graph,
        "head_absmax_graph": head_absmax_graph,
        "argmax_reduce_graph": argmax_reduce_graph,
        "head_argmax_graphs": head_argmax_entries,
        "norm_table": "norm_table.bin",
        "norm_offsets": {
            "final_norm": norm_offs["final_norm"],
            "layers": resolved_layers,
        },
    }
    manifest_path = out_dir / "step_a_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path} ({len(head_argmax_entries)} head argmax shards, norm_table={len(norm_blob)} B)")


if __name__ == "__main__":
    main()
