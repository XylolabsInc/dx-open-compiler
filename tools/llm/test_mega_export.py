# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""End-to-end CPU test for `mega_export.py` against `dxcc`, `dxcc-sim`, and an FP32 reference.

Builds a tiny synthetic 2-layer GQA Qwen3 model (widths accepted by `dxcc`: D=128, F=256, H=4,
KV=2, head_dim=32, Q=128, QKV=256, V=192, shard=128) with non-trivial SmoothQuant `in_scale`
vectors on every projection, runs `mega_export.py`, compiles every Step-A graph (`embed`,
`l00_norm_qkv`, `stage_att0`, `l00_mega`, `l01_mega`, `head00_argmax`, `head01_argmax`) with the
`DXCC` binary, runs multi-token autoregressive decode through `DXCC_SIM`, and compares every
intermediate and final output against both the true FP32 reference and the dequantized-pack FP32
reference.

Usage:
    DXCC=/path/to/dxcc DXCC_SIM=/path/to/dxcc-sim python3 compiler/tools/llm/test_mega_export.py
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffn2  # noqa: E402
import mega_export  # noqa: E402
import qwen3_plus as qp  # noqa: E402


def resolve_binary(env_name: str, fallback: str) -> str:
    val = os.environ.get(env_name)
    if val:
        p = Path(val)
        if not p.is_file():
            raise FileNotFoundError(f"{env_name}={val} does not exist")
        return str(p)
    found = shutil.which(fallback)
    if found:
        return found
    raise FileNotFoundError(f"Set environment variable {env_name} to the `{fallback}` binary path")


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc.stdout


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / max(denom, 1e-30))


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a64 - b64) / max(float(np.linalg.norm(b64)), 1e-30))


def rms_np(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    g64 = gamma.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 * inv * g64).astype(np.float32)


def rope_single(x: np.ndarray, cos_row: np.ndarray, sin_row: np.ndarray) -> np.ndarray:
    """Apply RoPE to [heads, head_dim] at one sequence position."""
    half = x.shape[-1] // 2
    a, b = x[:, :half], x[:, half:]
    return np.concatenate([a * cos_row[None, :] - b * sin_row[None, :], b * cos_row[None, :] + a * sin_row[None, :]], axis=-1)


def silu_np(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def quantize_pack_group(
    w: np.ndarray,
    bits: int,
    rng: np.random.Generator,
    tensors_dir: Path,
    scales_dir: Path,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a `qwen3_plus.py build` group (W6 or W8) with non-trivial SmoothQuant in_scale."""
    n, k = w.shape
    in_scale = rng.uniform(0.5, 2.0, size=(k,)).astype(np.float32)
    wp = w.astype(np.float64) / in_scale.astype(np.float64)[None, :]
    lo_q, hi_q = (-127, 127) if bits == 8 else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    s_w = np.maximum(np.abs(wp).max(axis=1), 1e-12) / float(hi_q)
    q = np.clip(np.rint(wp / s_w[:, None]), lo_q, hi_q).astype(np.int8)

    inv, off = float(qp.INV_UNIT), float(qp.OFF_UNIT)
    S = ffn2.t15((s_w / inv).astype(np.float32))
    row_sums = q.astype(np.int64).sum(axis=1)
    B = ffn2.t15((-S.astype(np.float64) * off * row_sums.astype(np.float64)).astype(np.float32))

    prefix = tensors_dir / name
    q.tofile(f"{prefix}.q.i8")
    S.astype("<f4").tofile(f"{prefix}.S.f32")
    B.astype("<f4").tofile(f"{prefix}.B.f32")

    sc = {
        "method": "plus",
        "alpha": 0.5,
        "clip": 1.0,
        "inv": inv,
        "off": off,
        "host_input": "xn = (x * in_scale) / max|x * in_scale| per token",
        "host_output": "y = device_output * max|x * in_scale| + bias",
        "graphs": [f"{name}.dxnn"],
        "in_scale": in_scale.tolist(),
        "bias": None,
    }
    (scales_dir / f"{name}.json").write_text(json.dumps(sc))

    # Effective dequantized matrix encoded in the BASE pack.
    w_deq = ((q.astype(np.float64) * (S.astype(np.float64) * inv)[:, None]) * in_scale.astype(np.float64)[None, :]).astype(np.float32)
    return q, S, B, in_scale, w_deq


def sim_run(
    dxcc_sim: str,
    graph: Path,
    inp: np.ndarray,
    out_elems: int,
    scratch: Path,
    tag: str,
    weights: Path | None = None,
    weights_offset: int = 0,
) -> np.ndarray:
    in_path = scratch / f"{tag}.in.bin"
    out_path = scratch / f"{tag}.out.bin"
    np.ascontiguousarray(inp, dtype="<f4").tofile(in_path)
    cmd = [dxcc_sim, "run", str(graph), str(in_path), str(out_path)]
    if weights is not None:
        cmd += ["--weights", str(weights), "--weights-offset", str(weights_offset)]
    run_cmd(cmd)
    out = np.fromfile(out_path, dtype="<f4")
    if out.size != out_elems:
        raise AssertionError(f"{graph.name}: expected {out_elems} float32 outputs, got {out.size}")
    return out


class SyntheticQwen3:
    """Tiny 2-layer Qwen3-style model for deterministic CPU testing."""

    def __init__(self, seed: int = 42):
        self.L = 2
        self.D = 128
        self.F = 256
        self.H = 4
        self.KV = 2
        self.hd = 32
        self.Q = self.H * self.hd       # 128
        self.KV_w = self.KV * self.hd   # 64
        self.QKV = self.Q + 2 * self.KV_w  # 256
        self.V = 192
        self.shard = 128                # 2 shards: 128 + 64
        self.rotary_rows = 64
        self.eps = 1e-6
        self.theta = 1_000_000.0
        self.eos = (190, 191)

        rng = np.random.default_rng(seed)
        self.embed_f16 = (rng.standard_normal((self.V, self.D)) * 0.25).astype(np.float16)
        self.embed = self.embed_f16.astype(np.float32)
        self.final_norm = rng.uniform(0.7, 1.3, size=(self.D,)).astype(np.float32)
        self.head_w = (rng.standard_normal((self.V, self.D)) * (0.8 / math.sqrt(self.D))).astype(np.float32)

        self.layers: list[dict[str, np.ndarray]] = []
        for _ in range(self.L):
            self.layers.append({
                "in_norm": rng.uniform(0.7, 1.3, size=(self.D,)).astype(np.float32),
                "post_norm": rng.uniform(0.7, 1.3, size=(self.D,)).astype(np.float32),
                "q_norm": rng.uniform(0.7, 1.3, size=(self.hd,)).astype(np.float32),
                "k_norm": rng.uniform(0.7, 1.3, size=(self.hd,)).astype(np.float32),
                "qkv": (rng.standard_normal((self.QKV, self.D)) * (0.8 / math.sqrt(self.D))).astype(np.float32),
                "o": (rng.standard_normal((self.D, self.Q)) * (0.8 / math.sqrt(self.Q))).astype(np.float32),
                "mlp_in": (rng.standard_normal((2 * self.F, self.D)) * (0.8 / math.sqrt(self.D))).astype(np.float32),
                "mlp_out": (rng.standard_normal((self.D, self.F)) * (0.8 / math.sqrt(self.F))).astype(np.float32),
            })

        inv_freq = 1.0 / (self.theta ** (np.arange(0, self.hd, 2, dtype=np.float64) / self.hd))
        pos = np.arange(self.rotary_rows, dtype=np.float64)
        freqs = np.outer(pos, inv_freq)
        self.cos = np.cos(freqs).astype(np.float32)
        self.sin = np.sin(freqs).astype(np.float32)

    def write_hf_and_base(self, hf_dir: Path, base_dir: Path, dxcc: str, seed: int = 123) -> dict[str, np.ndarray]:
        """Write synthetic HF config.json and BASE directory (pack/, scales/, tensors/, graphs/head*.dxnn)."""
        hf_dir.mkdir(parents=True, exist_ok=True)
        (hf_dir / "config.json").write_text(json.dumps({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "num_hidden_layers": self.L,
            "hidden_size": self.D,
            "intermediate_size": self.F,
            "num_attention_heads": self.H,
            "num_key_value_heads": self.KV,
            "head_dim": self.hd,
            "vocab_size": self.V,
            "rms_norm_eps": self.eps,
            "rope_theta": self.theta,
        }, indent=1))

        pack_dir = base_dir / "pack"
        scales_dir = base_dir / "scales"
        tensors_dir = base_dir / "tensors"
        graphs_dir = base_dir / "graphs"
        for d in (pack_dir, scales_dir, tensors_dir, graphs_dir):
            d.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(seed)
        deq: dict[str, np.ndarray] = {}
        balanced_parts: list[np.ndarray] = []
        bits_map: dict[str, int] = {}

        for i in range(self.L):
            lay = self.layers[i]
            for gname, w in (
                ("qkv", lay["qkv"]),
                ("o", lay["o"]),
                ("mlp_in", lay["mlp_in"]),
                ("mlp_out", lay["mlp_out"]),
            ):
                full = f"l{i:02d}_{gname}"
                _, _, _, in_scale, w_deq = quantize_pack_group(w, 6, rng, tensors_dir, scales_dir, full)
                deq[full] = w_deq
                balanced_parts.extend([in_scale.astype("<f4"), np.ones(w.shape[0], dtype="<f4")])
                bits_map[full] = 6

        q_h, S_h, B_h, head_scale, w_head_deq = quantize_pack_group(
            self.head_w, 8, rng, tensors_dir, scales_dir, "head"
        )
        deq["head"] = w_head_deq
        bits_map["head"] = 8

        # Emit head00.dxnn and head01.dxnn with `dxcc linear` (no ONNX dependency needed).
        inv, off = float(qp.INV_UNIT), float(qp.OFF_UNIT)
        with tempfile.TemporaryDirectory(prefix="head-lin-") as tmp:
            tmp_p = Path(tmp)
            for s_idx, start in enumerate(range(0, self.V, self.shard)):
                end = min(start + self.shard, self.V)
                sdir = tmp_p / f"s{s_idx}"
                sdir.mkdir()
                np.save(sdir / "q.npy", np.ascontiguousarray(q_h[start:end], dtype=np.int8))
                np.save(sdir / "s.npy", np.ascontiguousarray(S_h[start:end], dtype="<f4"))
                np.save(sdir / "b.npy", np.ascontiguousarray(B_h[start:end], dtype="<f4"))
                run_cmd([
                    dxcc, "linear", str(sdir),
                    f"--inv={inv}", f"--off={off}",
                    "--name", f"head{s_idx:02d}",
                    "-o", str(graphs_dir / f"head{s_idx:02d}.dxnn"),
                ])

        # Write pack/ metadata matching qwen3_plus.write_pack.
        (pack_dir / "dims.txt").write_text(
            f"{self.L} {self.D} {self.F} {self.H} {self.KV} {self.hd} {self.V} "
            f"{self.shard} {self.rotary_rows} 1 {self.eps:g} 2 {self.eos[0]} {self.eos[1]}\n"
        )
        (pack_dir / "zoo.txt").write_text(" ".join(["0"] * (self.L + 1)) + "\n")
        norms: list[np.ndarray] = []
        for lay in self.layers:
            norms.extend([lay["in_norm"], lay["post_norm"], lay["q_norm"], lay["k_norm"]])
        norms.append(self.final_norm)
        np.concatenate(norms).astype("<f4").tofile(pack_dir / "norms.f32")
        np.concatenate(balanced_parts).astype("<f4").tofile(pack_dir / "balanced.f32")
        head_scale.astype("<f4").tofile(pack_dir / "head_scale.f32")
        self.embed_f16.astype("<f2").tofile(pack_dir / "embed_head.f16")
        np.concatenate([self.cos, self.sin], axis=1).astype("<f4").tofile(pack_dir / "rotary.f32")
        (pack_dir / "quant.json").write_text(json.dumps({
            "version": 1,
            "method": "plus",
            "bits": bits_map,
            "calibration": "synthetic",
        }, indent=1) + "\n")
        return deq

    def attend_step(
        self,
        layer_idx: int,
        pos: int,
        qkv: np.ndarray,
        k_cache: list[np.ndarray],
        v_cache: list[np.ndarray],
    ) -> np.ndarray:
        """Single-token host attention matching dx-llm dense.rs (qk_norm + RoPE + causal GQA)."""
        lay = self.layers[layer_idx]
        q = qkv[:self.Q].reshape(self.H, self.hd)
        k = qkv[self.Q:self.Q + self.KV_w].reshape(self.KV, self.hd)
        v = qkv[self.Q + self.KV_w:].reshape(self.KV, self.hd)

        q = rope_single(rms_np(q, lay["q_norm"], self.eps), self.cos[pos], self.sin[pos])
        k = rope_single(rms_np(k, lay["k_norm"], self.eps), self.cos[pos], self.sin[pos])

        k_cache[layer_idx][pos] = k
        v_cache[layer_idx][pos] = v

        rep = self.H // self.KV
        ks = np.repeat(k_cache[layer_idx][:pos + 1], rep, axis=1)  # [T, H, hd]
        vs = np.repeat(v_cache[layer_idx][:pos + 1], rep, axis=1)  # [T, H, hd]

        out = np.empty((self.H, self.hd), dtype=np.float32)
        scale = 1.0 / math.sqrt(self.hd)
        for h in range(self.H):
            scores = (ks[:, h, :].astype(np.float64) @ q[h].astype(np.float64)) * scale
            scores -= scores.max()
            probs = np.exp(scores)
            probs /= probs.sum()
            out[h] = (probs @ vs[:, h, :].astype(np.float64)).astype(np.float32)
        return out.reshape(self.Q)

    def forward_ref_step(
        self,
        token: int,
        pos: int,
        k_cache: list[np.ndarray],
        v_cache: list[np.ndarray],
        weights_override: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Run one autoregressive decode step in FP32 and return intermediate checkpoints."""
        def get_w(layer_idx: int, kind: str) -> np.ndarray:
            if weights_override is not None:
                return weights_override[f"l{layer_idx:02d}_{kind}"]
            return self.layers[layer_idx][kind]

        w_head = weights_override["head"] if weights_override is not None else self.head_w

        h = self.embed[token].copy()
        out: dict[str, np.ndarray] = {"h0": h.copy()}
        for i in range(self.L):
            lay = self.layers[i]
            x = rms_np(h, lay["in_norm"], self.eps)
            qkv = (x.astype(np.float64) @ get_w(i, "qkv").astype(np.float64).T).astype(np.float32)
            out[f"qkv_{i}"] = qkv.copy()
            att = self.attend_step(i, pos, qkv, k_cache, v_cache)
            h1 = h + (att.astype(np.float64) @ get_w(i, "o").astype(np.float64).T).astype(np.float32)
            xp = rms_np(h1, lay["post_norm"], self.eps)
            gu = (xp.astype(np.float64) @ get_w(i, "mlp_in").astype(np.float64).T).astype(np.float32)
            prod = silu_np(gu[:self.F]) * gu[self.F:]
            h = h1 + (prod.astype(np.float64) @ get_w(i, "mlp_out").astype(np.float64).T).astype(np.float32)
            out[f"h{i + 1}"] = h.copy()
        fn = rms_np(h, self.final_norm, self.eps)
        out["final_norm"] = fn.copy()
        logits = (fn.astype(np.float64) @ w_head.astype(np.float64).T).astype(np.float32)
        out["logits"] = logits
        return out


class TestMegaExport(unittest.TestCase):
    def test_step_a_export_build_and_sim_parity(self) -> None:
        dxcc = resolve_binary("DXCC", "dxcc")
        dxcc_sim = resolve_binary("DXCC_SIM", "dxcc-sim")

        model = SyntheticQwen3(seed=42)
        with tempfile.TemporaryDirectory(prefix="mega-export-test-") as tmp:
            root = Path(tmp)
            hf_dir = root / "hf"
            base_dir = root / "base"
            work_dir = root / "work"
            out_dir = root / "out"
            sim_dir = root / "sim"
            out_pack = out_dir / "pack"
            out_graphs = out_dir / "graphs"
            out_pack.mkdir(parents=True)
            out_graphs.mkdir(parents=True)
            sim_dir.mkdir(parents=True)

            deq_weights = model.write_hf_and_base(hf_dir, base_dir, dxcc, seed=123)

            # Copy shared pack metadata (excluding BASE's unfused quant.json!) and head shards.
            for f in (base_dir / "pack").iterdir():
                if f.name != "quant.json":
                    shutil.copy2(f, out_pack / f.name)
            for f in sorted((base_dir / "graphs").glob("head*.dxnn")):
                shutil.copy2(f, out_graphs / f.name)

            # Synthetic calibration token IDs (16 sequences x 16 tokens, CPU only, no tokenizer).
            calib_rng = np.random.default_rng(7)
            calib_ids = calib_rng.integers(0, model.V, size=(16, 16), dtype=np.int64)
            calib_ids_path = root / "calib_ids.npy"
            np.save(calib_ids_path, calib_ids)

            # Run mega_export.py to populate $WORK and keep the pack free of mega_o_scales.f32.
            mega_export.main([
                "--model", str(hf_dir),
                "--base", str(base_dir),
                "--out", str(work_dir),
                "--pack-out", str(out_pack),
                "--calib-ids", str(calib_ids_path),
                "--hr", "2.0",
                "--k", "256",
                "--silu", "data",
                "--device", "cpu",
                "--threads", "2",
            ])

            # Verify exported directory structure and dtypes/shapes.
            self.assertTrue((work_dir / "l00_norm_qkv" / "norm_linear.json").is_file())
            self.assertEqual(np.load(work_dir / "l00_norm_qkv" / "q.npy").dtype, np.int8)
            self.assertEqual(np.load(work_dir / "l00_norm_qkv" / "q.npy").shape, (model.QKV, model.D))
            self.assertEqual(np.load(work_dir / "l00_norm_qkv" / "s.npy").dtype, np.float32)
            self.assertEqual(np.load(work_dir / "l00_norm_qkv" / "in_norm_gamma.npy").shape, (model.D,))

            self.assertTrue((work_dir / "l00_mega" / "next_in_norm_gamma.npy").is_file())
            self.assertTrue((work_dir / "l00_mega" / "q_qkv.npy").is_file())
            self.assertFalse((work_dir / "l00_mega" / "final_norm_gamma.npy").exists())
            self.assertTrue((work_dir / "l01_mega" / "final_norm_gamma.npy").is_file())
            self.assertFalse((work_dir / "l01_mega" / "q_qkv.npy").exists())
            self.assertEqual(np.load(work_dir / "l00_mega" / "silu.npy").shape, (47,))
            self.assertFalse((out_pack / "mega_o_scales.f32").exists())
            for i in range(model.L):
                self.assertEqual(np.load(work_dir / f"l{i:02d}_mega" / "att_scale.npy").shape, (model.Q,))

            # Build every Step-A graph with `dxcc`.
            run_cmd([
                dxcc, "embed-table",
                "--f16", str(out_pack / "embed_head.f16"),
                "--vocab", str(model.V),
                "--dim", str(model.D),
                "--out-dir", str(out_graphs),
            ])
            run_cmd([
                dxcc, "norm-linear", str(work_dir / "l00_norm_qkv"),
                "--bits", "8",
                "-o", str(work_dir / "l00_norm_qkv_w8.dxnn"),
            ])
            run_cmd([
                dxcc, "pack", str(work_dir / "l00_norm_qkv_w8.dxnn"),
                str(out_graphs / "l00_norm_qkv.dxnn"),
                "--bits", "6", "--compact-prefetch",
            ])
            # Also verify single-step `dxcc norm-linear --bits 6` builds and validates cleanly.
            run_cmd([
                dxcc, "norm-linear", str(work_dir / "l00_norm_qkv"),
                "--bits", "6",
                "-o", str(work_dir / "l00_norm_qkv_inplace_w6.dxnn"),
            ])
            run_cmd([dxcc, "validate", str(work_dir / "l00_norm_qkv_inplace_w6.dxnn")])
            run_cmd([
                dxcc, "stage-copy",
                "--ch", str(model.Q),
                "-o", str(out_graphs / "stage_att0.dxnn"),
            ])
            for i in range(model.L):
                w8_path = work_dir / f"l{i:02d}_mega_w8.dxnn"
                packed_path = out_graphs / f"l{i:02d}_mega.dxnn"
                run_cmd([
                    dxcc, "mega", str(work_dir / f"l{i:02d}_mega"),
                    "--down-k-split", "1",
                    "-o", str(w8_path),
                ])
                run_cmd([
                    dxcc, "pack", str(w8_path), str(packed_path),
                    "--bits", "6", "--compact-prefetch",
                ])
            n_shards = math.ceil(model.V / model.shard)
            for s_idx in range(n_shards):
                run_cmd([
                    dxcc, "head-argmax",
                    "--from-dxnn", str(out_graphs / f"head{s_idx:02d}.dxnn"),
                    "-o", str(out_graphs / f"head{s_idx:02d}_argmax.dxnn"),
                ])

            # Validate every compiled Step-A graph.
            all_graphs = [
                out_graphs / "embed.dxnn",
                out_graphs / "l00_norm_qkv.dxnn",
                out_graphs / "stage_att0.dxnn",
                *(out_graphs / f"l{i:02d}_mega.dxnn" for i in range(model.L)),
                *(out_graphs / f"head{s:02d}.dxnn" for s in range(n_shards)),
                *(out_graphs / f"head{s:02d}_argmax.dxnn" for s in range(n_shards)),
            ]
            run_cmd([dxcc, "validate", *[str(p) for p in all_graphs]])

            # Load host tables used by the Step-A runtime.
            head_scale = np.fromfile(out_pack / "head_scale.f32", dtype="<f4")
            embed_table = out_graphs / "embed_table.bin"
            embed_stride = 2 * model.D + 64

            # Run 4 autoregressive decode tokens through dxcc-sim vs both FP32 references.
            tokens = [5, 42, 117, 13]
            max_pos = len(tokens)
            make_kv = lambda: (
                [np.zeros((max_pos, model.KV, model.hd), dtype=np.float32) for _ in range(model.L)],
                [np.zeros((max_pos, model.KV, model.hd), dtype=np.float32) for _ in range(model.L)],
            )
            ref_k, ref_v = make_kv()
            deq_k, deq_v = make_kv()
            sim_k, sim_v = make_kv()

            dummy_in = np.zeros(64, dtype=np.float32)
            for pos, tok in enumerate(tokens):
                ref = model.forward_ref_step(tok, pos, ref_k, ref_v, weights_override=None)
                deq = model.forward_ref_step(tok, pos, deq_k, deq_v, weights_override=deq_weights)

                # 1. NPU embedding lookup via WEIGHT rebinding
                h0 = sim_run(
                    dxcc_sim, out_graphs / "embed.dxnn", dummy_in, model.D, sim_dir,
                    f"p{pos}_embed", weights=embed_table, weights_offset=tok * embed_stride,
                )
                # 2. Layer 0 fused in_norm + QKV
                qkv0 = sim_run(dxcc_sim, out_graphs / "l00_norm_qkv.dxnn", h0, model.QKV, sim_dir, f"p{pos}_nq0")
                # 3. Layer 0 host attention + stage_att0
                att0 = model.attend_step(0, pos, qkv0, sim_k, sim_v)
                att0_staged = sim_run(
                    dxcc_sim, out_graphs / "stage_att0.dxnn", att0.astype(np.float32), model.Q, sim_dir, f"p{pos}_stage0"
                )
                # 4. Layer 0 mega block -> [qkv1 | h1]
                mega0_in = np.concatenate([att0_staged, h0])
                mega0_out = sim_run(
                    dxcc_sim, out_graphs / "l00_mega.dxnn", mega0_in, model.QKV + model.D, sim_dir, f"p{pos}_mega0"
                )
                qkv1 = mega0_out[:model.QKV]
                h1 = mega0_out[model.QKV:]
                # 5. Layer 1 host attention + layer 1 mega block -> final_norm(h2)
                att1 = model.attend_step(1, pos, qkv1, sim_k, sim_v)
                mega1_in = np.concatenate([att1.astype(np.float32), h1])
                final_norm = sim_run(
                    dxcc_sim, out_graphs / "l01_mega.dxnn", mega1_in, model.D, sim_dir, f"p{pos}_mega1"
                )

                # 6. LM head: full-logits shards AND greedy argmax shards
                xs = final_norm * head_scale
                gain = max(float(np.abs(xs).max()), 1e-8)
                xn = (xs / gain).astype(np.float32)

                shard_logits: list[np.ndarray] = []
                best_val = float("-inf")
                best_idx = 0
                for s_idx in range(n_shards):
                    off_tok = s_idx * model.shard
                    n_s = min(model.shard, model.V - off_tok)
                    raw_logits = sim_run(
                        dxcc_sim, out_graphs / f"head{s_idx:02d}.dxnn", xn, n_s, sim_dir, f"p{pos}_h{s_idx}"
                    )
                    am_out = sim_run(
                        dxcc_sim, out_graphs / f"head{s_idx:02d}_argmax.dxnn", xn, 64, sim_dir, f"p{pos}_am{s_idx}"
                    )
                    # Verify bit-exact parity between headXX_argmax and headXX full logits.
                    expected_local = int(np.argmax(raw_logits))
                    self.assertEqual(am_out[16], float(expected_local), f"pos={pos} shard={s_idx} argmax idx mismatch")
                    self.assertEqual(
                        am_out[0].tobytes(), raw_logits[expected_local].tobytes(),
                        f"pos={pos} shard={s_idx} max logit must be bit-exact FP24",
                    )
                    for lane in range(64):
                        if lane not in (0, 16):
                            self.assertEqual(am_out[lane], 0.0, f"pos={pos} shard={s_idx} nonzero lane {lane}")

                    if s_idx == 0 or best_val < float(am_out[0]):
                        best_val = float(am_out[0])
                        best_idx = off_tok + int(am_out[16])
                    shard_logits.append(raw_logits * gain)

                sim_logits = np.concatenate(shard_logits)
                self.assertEqual(best_idx, int(np.argmax(sim_logits)))

                # Tight parity against dequantized-pack FP32 reference (isolates exporter + graph wiring).
                self.assertLess(rel_l2(h0, deq["h0"]), 2e-4, f"pos={pos} h0 rel_l2")
                self.assertGreater(cosine(att0_staged, att0), 0.99999, f"pos={pos} stage_att0")
                self.assertGreater(cosine(qkv0, deq["qkv_0"]), 0.999, f"pos={pos} qkv0 vs deq")
                self.assertGreater(cosine(qkv1, deq["qkv_1"]), 0.999, f"pos={pos} qkv1 vs deq")
                self.assertGreater(cosine(h1, deq["h1"]), 0.999, f"pos={pos} h1 vs deq")
                self.assertGreater(cosine(final_norm, deq["final_norm"]), 0.999, f"pos={pos} final_norm vs deq")
                self.assertGreater(cosine(sim_logits, deq["logits"]), 0.995, f"pos={pos} logits vs deq")

                # End-to-end parity against unquantized FP32 reference (includes W6/W8 quantization).
                self.assertGreater(cosine(qkv0, ref["qkv_0"]), 0.99, f"pos={pos} qkv0 vs fp32")
                self.assertGreater(cosine(h1, ref["h1"]), 0.99, f"pos={pos} h1 vs fp32")
                self.assertGreater(cosine(final_norm, ref["final_norm"]), 0.985, f"pos={pos} final_norm vs fp32")
                self.assertGreater(cosine(sim_logits, ref["logits"]), 0.98, f"pos={pos} logits vs fp32")

    def test_rejects_rotated_base_packs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mega-export-rot-") as tmp:
            base = Path(tmp)
            (base / "pack").mkdir()
            for version, payload in (
                (2, {"version": 2, "bits": {}, "rotations": {"l00_qkv": {"block": 64, "signs": None}}}),
                (3, {"version": 3, "bits": {}, "down_rotation": {"version": 1}}),
            ):
                (base / "pack" / "quant.json").write_text(json.dumps(payload))
                with self.assertRaises(SystemExit, msg=f"version {version} must be rejected"):
                    mega_export.check_base_quant_json(base)


if __name__ == "__main__":
    unittest.main()
