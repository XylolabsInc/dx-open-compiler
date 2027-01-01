#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export a device-only Qwen3-VL 2B text decoder block kit and CPU reference inputs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import tempfile

from device_core_kit import check_files, pack_floats, run
from device_core_tables import causal_rows, rotary_row

# Qwen3-VL 2B text decoder geometry.
WIDTH = 2048
HEADS = 16
KV_HEADS = 8
HEAD_DIM = 128
Q_W = HEADS * HEAD_DIM
KV_W = KV_HEADS * HEAD_DIM
QKV_W = Q_W + 2 * KV_W
FFN = 6144
EPS = 1e-6
ROPE_THETA = 5_000_000.0
DEFAULT_VOCAB = 16
DEFAULT_CAPACITY = 128

# Two-plane INT8 quantization parameters chosen so activations stay well within [-127, 127].
PLANE_K = 256.0
INV_QKV = 16.0
INV_O = 16.0
INV_X = 16.0
INV_P = 4.0


def write_npy(path: Path, descr: str, shape: tuple[int, ...], payload: bytes) -> None:
    shape_txt = f"({shape[0]},)" if len(shape) == 1 else f"({', '.join(map(str, shape))})"
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_txt}, }}".encode("ascii")
    header += b" " * ((-len(header) - 11) % 64) + b"\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload)


def write_npy_f32(path: Path, shape: tuple[int, ...], values: list[float]) -> None:
    write_npy(path, "<f4", shape, pack_floats(values))


def write_npy_i8(path: Path, shape: tuple[int, ...], raw: bytes) -> None:
    write_npy(path, "|i1", shape, raw)


def silu(x: float) -> float:
    if x < -40.0:
        return 0.0
    if x > 40.0:
        return x
    return x / (1.0 + math.exp(-x))


def build_silu_pwl32() -> list[float]:
    """32-segment minimax PWL for SiLU (31 breaks, 32 slopes, 32 intercepts; max err < 1.5e-3)."""
    left = [-10.0, -7.2, -5.2, -3.7]
    mid = [-2.4 + (4.8 * i) / 22.0 for i in range(23)]  # -2.4 .. +2.4 (22 convex segments)
    right = [3.7, 5.2, 7.2, 10.0]
    breaks = left + mid + right
    assert len(breaks) == 31
    assert all(a < b for a, b in zip(breaks, breaks[1:]))

    slopes = [0.0]
    icpts = [0.0]
    samples = 64
    for a, b in zip(breaks, breaks[1:]):
        fa, fb = silu(a), silu(b)
        m = (fb - fa) / (b - a)
        c0 = fa - m * a
        errs = [silu(a + (b - a) * k / samples) - (m * (a + (b - a) * k / samples) + c0) for k in range(samples + 1)]
        slopes.append(m)
        icpts.append(c0 + 0.5 * (min(errs) + max(errs)))
    slopes.append(1.0)
    icpts.append(0.0)
    assert len(slopes) == 32 and len(icpts) == 32
    return breaks + slopes + icpts


def make_i8_matrix(rows: int, cols: int, seed: int, bound: int = 31) -> bytes:
    """Fast deterministic zero-mean signed INT8 matrix using prime-strided pool slices."""
    pool_size = 65536
    rng = random.Random(seed)
    pool = bytes((rng.randrange(-bound, bound + 1) & 0xFF) for _ in range(pool_size + cols))
    stride = 7919
    base = rng.randrange(pool_size)
    return b"".join(pool[((r * stride + base) & 0xFFFF):((r * stride + base) & 0xFFFF) + cols] for r in range(rows))


def make_scales(count: int, lo: float, hi: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [lo + (hi - lo) * rng.random() for _ in range(count)]


def make_gamma(count: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [0.75 + 0.5 * rng.random() for _ in range(count)]


def make_embeddings(vocab: int, width: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.randrange(-96, 97) / 64.0 for _ in range(vocab * width)]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_kit(args: argparse.Namespace) -> None:
    kit: Path = args.directory
    vocab: int = args.vocab
    capacity: int = args.capacity
    if capacity < 64 or capacity > 2048 or capacity % 64 != 0:
        raise ValueError(f"capacity must be a 64-aligned integer in 64..=2048, got {capacity}")
    if vocab <= 0:
        raise ValueError("vocab must be positive")

    g_dir = kit / "g"
    t_dir = kit / "tables"
    r_dir = kit / "ref"
    for d in (g_dir, t_dir, r_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Generate deterministic Qwen3-VL 2B block weights and immutable tables.
    embed_rows = make_embeddings(vocab, WIDTH, seed=101)
    in_norm = make_gamma(WIDTH, seed=102)
    q_norm = make_gamma(HEAD_DIM, seed=103)
    k_norm = make_gamma(HEAD_DIM, seed=104)
    post_norm = make_gamma(WIDTH, seed=105)

    q_qkv = make_i8_matrix(QKV_W, WIDTH, seed=201)
    s_qkv_w = make_scales(QKV_W, 0.0012, 0.0018, seed=202)

    q_o = make_i8_matrix(WIDTH, Q_W, seed=301)
    s_o_w = make_scales(WIDTH, 0.0008, 0.0012, seed=302)

    q_gu = make_i8_matrix(2 * FFN, WIDTH, seed=401)
    s_gu_w = make_scales(2 * FFN, 0.0010, 0.0014, seed=402)

    q_down = make_i8_matrix(WIDTH, FFN, seed=501)
    s_down_w = make_scales(WIDTH, 0.0005, 0.0008, seed=502)

    silu_pwl = build_silu_pwl32()

    # Write immutable arena tables (q_norm, k_norm, rotary, causal).
    (t_dir / "q_norm.f32").write_bytes(pack_floats(q_norm))
    (t_dir / "k_norm.f32").write_bytes(pack_floats(k_norm))
    rotary_bytes = b"".join(pack_floats(rotary_row(HEAD_DIM, pos, ROPE_THETA)) for pos in range(capacity))
    (t_dir / "rotary.f32").write_bytes(rotary_bytes)
    causal_bytes = b"".join(pack_floats(row) for row in causal_rows(capacity, capacity))
    (t_dir / "causal.f32").write_bytes(causal_bytes)

    # Write CPU float reference inputs (true unscaled float parameters).
    (r_dir / "meta.json").write_text(
        json.dumps(
            {
                "width": WIDTH,
                "heads": HEADS,
                "kv_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "ffn": FFN,
                "vocab": vocab,
                "capacity": capacity,
                "eps": EPS,
                "rope_theta": ROPE_THETA,
            },
            indent=2,
        )
        + "\n"
    )
    (r_dir / "embed_rows.f32").write_bytes(pack_floats(embed_rows))
    (r_dir / "in_norm.f32").write_bytes(pack_floats(in_norm))
    (r_dir / "post_norm.f32").write_bytes(pack_floats(post_norm))
    (r_dir / "qkv.q.i8").write_bytes(q_qkv)
    (r_dir / "qkv.s.f32").write_bytes(pack_floats(s_qkv_w))
    (r_dir / "o.q.i8").write_bytes(q_o)
    (r_dir / "o.s.f32").write_bytes(pack_floats(s_o_w))
    (r_dir / "gu.q.i8").write_bytes(q_gu)
    (r_dir / "gu.s.f32").write_bytes(pack_floats(s_gu_w))
    (r_dir / "down.q.i8").write_bytes(q_down)
    (r_dir / "down.s.f32").write_bytes(pack_floats(s_down_w))

    reports: list[str] = []
    with tempfile.TemporaryDirectory(prefix="qwen3vl-block-") as tmp:
        scratch = Path(tmp)

        # 2. Embedding lookup graph + 2-plane INT8 table (Step A embed-table).
        embed_npy = scratch / "embed.npy"
        write_npy_f32(embed_npy, (vocab, WIDTH), embed_rows)
        run(
            args.dxcc,
            "embed-table",
            "--npy",
            embed_npy,
            "--out-dir",
            t_dir,
            "--graph-name",
            "embed.dxnn",
            "--table-name",
            "embed_table.bin",
            "--index-name",
            "embed_index.json",
        )
        embed_graph = g_dir / "embed.dxnn"
        (t_dir / "embed.dxnn").replace(embed_graph)

        # 3. Pre-attention RMSNorm + QKV projection (Step A norm-linear).
        qkv_dir = scratch / "norm_qkv"
        qkv_dir.mkdir()
        (qkv_dir / "norm_linear.json").write_text(
            json.dumps({"inv": INV_QKV, "off": 0.0, "eps": EPS, "k": PLANE_K})
        )
        write_npy_f32(qkv_dir / "in_norm_gamma.npy", (WIDTH,), in_norm)
        write_npy_i8(qkv_dir / "q.npy", (QKV_W, WIDTH), q_qkv)
        write_npy_f32(qkv_dir / "s.npy", (QKV_W,), [s / INV_QKV for s in s_qkv_w])
        norm_qkv_graph = g_dir / "norm_qkv.dxnn"
        run(args.dxcc, "norm-linear", qkv_dir, "--bits", 8, "-o", norm_qkv_graph)

        # 4. Per-head Q/K RMSNorm (Step A/2 rmsnorm-graph, WEIGHT rebound per head).
        qk_norm_graph = g_dir / "rmsnorm-128.dxnn"
        run(args.dxcc, "rmsnorm-graph", "--dim", HEAD_DIM, "--eps", EPS, "-o", qk_norm_graph)

        # 5. Half-pair RoPE (Step 2 resident-vector rotary).
        rotary_graph = g_dir / "rotary-128.dxnn"
        run(args.dxcc, "resident-vector", "rotary", "--width", HEAD_DIM, "-o", rotary_graph)

        # 6. Shared attention with resident KV cache (Step 3 resident-attention).
        attn_graph = g_dir / "attention.dxnn"
        run(
            args.dxcc,
            "resident-attention",
            "--width",
            HEAD_DIM,
            "--capacity",
            capacity,
            "--heads",
            HEADS,
            "--kv-heads",
            KV_HEADS,
            "--residual",
            WIDTH,
            "-o",
            attn_graph,
        )

        # 7. Output projection + residual 1 + post-norm + SwiGLU MLP + residual 2 (MegaLayer).
        mega_dir = scratch / "post_mlp"
        mega_dir.mkdir()
        (mega_dir / "mega.json").write_text(
            json.dumps(
                {
                    "k": PLANE_K,
                    "inv_x": INV_X,
                    "inv_o": INV_O,
                    "off_o": 0.0,
                    "eps": EPS,
                    "o_proj": True,
                    "qkv_next": False,
                    "final_norm": False,
                }
            )
        )
        write_npy_i8(mega_dir / "q_o.npy", (WIDTH, Q_W), q_o)
        write_npy_f32(mega_dir / "s_o.npy", (WIDTH,), [s / INV_O for s in s_o_w])
        write_npy_f32(mega_dir / "post_norm_gamma.npy", (WIDTH,), post_norm)
        write_npy_i8(mega_dir / "q13.npy", (2 * FFN, WIDTH), q_gu)
        s13 = [s / INV_X for s in s_gu_w[:FFN]] + [(s / INV_X) * INV_P for s in s_gu_w[FFN:]]
        write_npy_f32(mega_dir / "s13.npy", (2 * FFN,), s13)
        write_npy_i8(mega_dir / "q2.npy", (WIDTH, FFN), q_down)
        write_npy_f32(mega_dir / "s2.npy", (WIDTH,), [s / INV_P for s in s_down_w])
        write_npy_f32(mega_dir / "silu.npy", (len(silu_pwl),), silu_pwl)
        post_mlp_graph = g_dir / "post_mlp.dxnn"
        run(args.dxcc, "mega", mega_dir, "--no-final-norm", "--down-k-split", "auto", "-o", post_mlp_graph)

        # 8. Exact-width Step 1 resident row movers (including 64 for diagnostic guard reads).
        move_widths = sorted({64, HEAD_DIM, capacity, KV_W, WIDTH, Q_W + WIDTH, QKV_W + WIDTH})
        move_graphs = []
        for words in move_widths:
            mg = g_dir / f"move-{words}.dxnn"
            run(args.dxcc, "resident-move", "--words", words, "-o", mg)
            move_graphs.append(mg)

        # 9. Validate every graph through dxcc validate (m1a_check::unverified gate),
        #    roundtrip, dxcc-sim coverage, and dxcc-sim time --work.
        all_graphs = [
            embed_graph,
            norm_qkv_graph,
            qk_norm_graph,
            rotary_graph,
            attn_graph,
            post_mlp_graph,
            *move_graphs,
        ]
        for graph in all_graphs:
            details = check_files(args.dxcc, args.dxcc_sim, graph)
            reports.append(f"{graph.name} {sha256_file(graph)}\n{details}")

    (kit / "verification.txt").write_text("\n".join(reports))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output kit directory")
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dxcc-sim", default="dxcc-sim")
    parser.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    parser.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    args = parser.parse_args()
    export_kit(args)


if __name__ == "__main__":
    main()
