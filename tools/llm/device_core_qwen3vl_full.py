#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export the complete device-only Qwen3-VL 2B text decoder from real Hugging Face
safetensors + config.json into reusable DXNN graphs, rebound weight banks, tables,
and manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

from device_core_kit import check_files, pack_floats, run
from device_core_qwen3vl_block import build_silu_pwl32
from device_core_qwen3vl_ref import (
    DEFAULT_PROMPT,
    Qwen3VlTextConfig,
    SafetensorsStore,
    build_and_verify_text_mrope_table,
    calibrate_fp32_activations,
    check_no_layer_biases,
    load_qwen3vl_text_config,
    parse_prompt,
    run_fp32_greedy_reference,
)
from device_core_tables import causal_rows

UNIT = 64
PAGE = 4096
PLANE_K = 256.0
DEFAULT_CAPACITY = 256
DEFAULT_HEAD_SHARD_SIZE = 8192
DEFAULT_MAX_DEVICE_MIB = 4016  # dx-llm::resident::LIMIT = (4096 - 80) MiB


def align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_dxnn_sections(path: Path) -> Tuple[bytes, bytes, Dict[str, object]]:
    """Extract `(rmap, weight, rmap_info_json)` from a DXNN v9 file using pure stdlib."""
    raw = path.read_bytes()
    if raw[:4] != b"DXNN":
        raise ValueError(f"{path}: not a DXNN file")
    version, header_len = struct.unpack_from("<II", raw, 4)
    if version != 9:
        raise ValueError(f"{path}: expected DXNN v9, got v{version}")
    header = json.loads(raw[32 : 32 + header_len].decode("utf-8"))
    base = int(header["payload_offset"])
    m1a_graphs = header["data"]["compiled_data"]["M1A_4K"]
    if len(m1a_graphs) != 1:
        raise ValueError(f"{path}: expected 1 M1A_4K graph, got {len(m1a_graphs)}")
    entry = next(iter(m1a_graphs.values()))

    def sec_bytes(name: str) -> bytes:
        s = entry[name]
        off = base + int(s["offset"])
        return raw[off : off + int(s["size"])]

    rmap = sec_bytes("rmap")
    weight = sec_bytes("weight")
    info = json.loads(sec_bytes("rmap_info").decode("utf-8"))
    return rmap, weight, info


def dxnn_mem_size(info: Dict[str, object], name: str) -> int:
    for region in info["memory"]:
        if region["name"] == name:
            return int(region["size"])
    raise KeyError(f"missing {name} region in rmap_info")


def quantize_rows_sym_i8(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization: `W[r, :] ~= s[r] * q[r, :]` with `q in [-127, 127]`."""
    w32 = np.asarray(w, dtype=np.float32)
    row_max = np.max(np.abs(w32), axis=1)
    scales = np.where(row_max > 0.0, row_max / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales.astype(np.float64), 0.0)[:, None]
    q = np.clip(np.rint(w32.astype(np.float64) * inv), -127.0, 127.0).astype(np.int8)
    return q, scales


def encode_embed_table_2plane_to_file(embed_w: np.ndarray, out_path: Path) -> Tuple[int, int]:
    """Stream-encode `[V, D]` FP32 embeddings into `embed_table.bin` (`2*D + 64` B per row).

    Matches `dxcc_target::m1a_graph::encode_embed_row_2plane` bit-for-bit.
    """
    v, d = embed_w.shape
    if d % 64 != 0 or not (64 <= d <= 4032):
        raise ValueError(f"unsupported embedding width {d}")
    stride = 2 * d + UNIT
    total = 0
    chunk = 4096
    with out_path.open("wb") as f:
        for start in range(0, v, chunk):
            end = min(v, start + chunk)
            block = embed_w[start:end].astype(np.float64)
            max_abs = np.max(np.abs(block), axis=1)
            sc = np.where(max_abs > 0.0, (max_abs / 127.0).astype(np.float32), np.float32(0.0))
            inv = np.where(sc > 0.0, 1.0 / sc.astype(np.float64), 0.0)[:, None]
            xs = block * inv
            # Rust f64::round rounds ties away from zero.
            qh = np.clip(np.sign(xs) * np.floor(np.abs(xs) + 0.5), -127.0, 127.0).astype(np.int8)
            rem = PLANE_K * (xs - qh.astype(np.float64))
            ql = np.clip(np.sign(rem) * np.floor(np.abs(rem) + 0.5), -128.0, 127.0).astype(np.int8)
            buf = bytearray((end - start) * stride)
            for i in range(end - start):
                base = i * stride
                buf[base : base + d] = qh[i].tobytes()
                buf[base + d : base + 2 * d] = ql[i].tobytes()
                buf[base + 2 * d : base + 2 * d + 4] = np.float32(sc[i]).tobytes()
            f.write(buf)
            total += len(buf)
    return stride, total


def head_shard_geometry(vocab: int, shard_size: int) -> Tuple[int, int, int]:
    """Return `(full_shards, tail_rows, total_shards)` matching `ModelConfig` in `qwen3_vl_full.rs`."""
    if shard_size < 64 or shard_size > 65472 or shard_size % 64 != 0:
        raise ValueError(f"head shard_size must be 64-aligned in 64..=65472, got {shard_size}")
    if vocab <= shard_size:
        return 1, 0, 1
    full = vocab // shard_size
    tail = vocab % shard_size
    return full, tail, full + (1 if tail > 0 else 0)


def estimate_device_budget(
    cfg: Qwen3VlTextConfig,
    capacity: int,
    shard_size: int,
    packed_kv: bool,
) -> Dict[str, int]:
    """Analytical pre-write device byte ledger matching `ModelLayout` and `SessionPlan`."""
    embed_stride = 2 * cfg.width + UNIT
    embed_table_bytes = cfg.vocab * embed_stride

    # norm_qkv: gamma (4*D) + QKV weights [QKV, D] + scales/biases (8*QKV)
    norm_qkv_per_layer = align_up(4 * cfg.width + 8 * cfg.qkv_words + cfg.qkv_words * cfg.width, UNIT)
    norm_qkv_total = cfg.num_layers * norm_qkv_per_layer

    # post_mlp (MegaLayer with att_scale + o_proj + post_norm + gate_up + down):
    post_mlp_per_layer = align_up(
        4 * cfg.q_words  # att_scale
        + 8 * cfg.width
        + cfg.width * cfg.q_words  # o_proj
        + 4 * cfg.width  # post_norm_gamma
        + 8 * (2 * cfg.ffn)
        + (2 * cfg.ffn) * cfg.width  # gate_up
        + 8 * cfg.width
        + cfg.width * cfg.ffn,  # down
        UNIT,
    )
    post_mlp_total = cfg.num_layers * post_mlp_per_layer

    # LM head shards (each shard: linear weights + scales/biases + ~32 KiB argmax constants)
    full_shards, tail_rows, total_shards = head_shard_geometry(cfg.vocab, shard_size)
    first_n = align_up(min(cfg.vocab, shard_size), 64)
    head_shard_per = align_up(8 * first_n + first_n * cfg.width + 4 * first_n + 4096, UNIT)
    head_tail_bytes = 0
    if tail_rows > 0:
        tail_n = align_up(tail_rows, 64)
        head_tail_bytes = align_up(8 * tail_n + tail_n * cfg.width + 4 * tail_n + 4096, UNIT)
    head_total = full_shards * head_shard_per + head_tail_bytes

    # KV slabs: per layer [header + mask + 2*G*C*HD + output_arena]
    header_words = cfg.q_words + 2 * cfg.kv_words + cfg.width
    slab_in_words = header_words + capacity + 2 * cfg.kv_heads * capacity * cfg.head_dim
    attn_out_words = cfg.q_words + cfg.width
    attn_scratch_est = 4 * (3 * capacity + cfg.head_dim + 256)
    slab_per_layer = align_up(4 * slab_in_words + 4 * attn_out_words + attn_scratch_est, UNIT)
    kv_total = cfg.num_layers * slab_per_layer

    # Small immutable tables + stages + guards + command streams (~8 MiB conservative allowance)
    tables_bytes = (
        4 * cfg.num_layers * 2 * cfg.head_dim  # qk_norms
        + 4 * capacity * cfg.head_dim  # rotary
        + 4 * capacity * capacity  # causal
        + 4 * (cfg.kv_words if packed_kv else cfg.head_dim)  # zero_row
    )
    buffers_and_cmds_est = 8 << 20

    total = (
        embed_table_bytes
        + norm_qkv_total
        + post_mlp_total
        + head_total
        + kv_total
        + tables_bytes
        + buffers_and_cmds_est
    )
    return {
        "embed_table_bytes": embed_table_bytes,
        "norm_qkv_weight_bytes": norm_qkv_total,
        "post_mlp_weight_bytes": post_mlp_total,
        "head_weight_bytes": head_total,
        "kv_cache_slab_bytes": kv_total,
        "tables_bytes": tables_bytes,
        "buffers_and_commands_est_bytes": buffers_and_cmds_est,
        "total_estimated_device_bytes": total,
        "full_head_shards": full_shards,
        "tail_head_rows": tail_rows,
        "total_head_shards": total_shards,
    }


def print_budget(title: str, ledger: Dict[str, int], limit_bytes: int) -> None:
    mib = 1024 * 1024
    print(f"=== {title} ===")
    for k, v in ledger.items():
        if k.endswith("_bytes"):
            print(f"  {k:34s}: {v:>14,d} B ({v / mib:8.2f} MiB)")
    tot = ledger.get("total_measured_device_bytes", ledger.get("total_estimated_device_bytes", 0))
    print(f"  {'card_memory_limit':34s}: {limit_bytes:>14,d} B ({limit_bytes / mib:8.2f} MiB)")
    print(f"  {'headroom':34s}: {limit_bytes - tot:>14,d} B ({(limit_bytes - tot) / mib:8.2f} MiB)")


def choose_inv(peak: float, *, target: float = 64.0, hi: float = 64.0) -> float:
    """Never force the high INT8 plane to clip even the calibration peak."""
    if not math.isfinite(peak) or peak < 0:
        raise ValueError(f"invalid activation peak {peak}")
    return min(hi, target / max(peak, 1.0))


def down_scales(peaks: np.ndarray) -> Tuple[float, np.ndarray]:
    """Balance rare SwiGLU spikes without coarsening every channel's low plane.

    The up projection can divide channel j by balance[j] before the product
    if column j of the down projection absorbs the same factor before W8
    rounding. Leave ordinary columns alone to preserve their weight grid.
    """
    # With a 256:1 plane ratio this keeps the low-plane step at most 1/48
    # for ordinary channels. Target 96 of 127 positive high-plane codes
    # and allow for unseen spikes when the calibration prompt is short.
    balance = np.maximum(1.0, peaks / 512.0)
    inv = choose_inv(float(np.max(peaks / balance)), target=96.0, hi=1.0)
    return inv, balance


def export_full_model(args: argparse.Namespace) -> None:
    model_dir: Path = args.model_dir
    kit: Path = args.output_dir
    capacity: int = args.capacity
    shard_size: int = args.shard_size
    packed_kv: bool = args.packed_kv
    limit_bytes: int = args.max_device_mib * 1024 * 1024

    if capacity < 64 or capacity > 2048 or capacity % 64 != 0:
        raise ValueError(f"capacity must be 64-aligned in 64..=2048, got {capacity}")

    cfg = load_qwen3vl_text_config(model_dir)
    store = SafetensorsStore(model_dir)
    prefix = store.find_prefix()
    check_no_layer_biases(store, prefix, cfg.num_layers)
    lm_head_key = store.resolve_lm_head_key(prefix, cfg.tie_word_embeddings)

    print(
        f"config: layers={cfg.num_layers} width={cfg.width} heads={cfg.heads}/{cfg.kv_heads} "
        f"head_dim={cfg.head_dim} ffn={cfg.ffn} vocab={cfg.vocab} eps={cfg.eps} "
        f"theta={cfg.rope_theta} tie={cfg.tie_word_embeddings} "
        f"mrope_section={list(cfg.mrope_section)} interleaved={cfg.mrope_interleaved} "
        f"deepstack_visual={list(cfg.deepstack_visual_indexes)} -> text_layers={list(cfg.deepstack_layers)}"
    )

    # 1. Check total device memory against DX-M1 limit BEFORE creating or writing any files.
    est = estimate_device_budget(cfg, capacity, shard_size, packed_kv)
    print_budget("Pre-write DX-M1 device memory estimate", est, limit_bytes)
    if est["total_estimated_device_bytes"] > limit_bytes:
        raise SystemExit(
            f"estimated device footprint ({est['total_estimated_device_bytes']:,} B) exceeds "
            f"card limit ({limit_bytes:,} B = {args.max_device_mib} MiB); aborting before writing"
        )

    # 2. Verify text-only MRoPE table matches 1D RoPE before writing outputs.
    rotary_table, mrope_max_diff = build_and_verify_text_mrope_table(cfg, capacity)
    print(f"MRoPE text-only verification passed: max|mrope(p,p,p) - rope_1d(p)| = {mrope_max_diff:.3e}")

    # 3. Calibrate per-layer activation peaks and LM head SmoothQuant scale from real weights.
    calib_prompt = parse_prompt(args.calib_prompt or ",".join(map(str, DEFAULT_PROMPT)))
    if args.calib_sequences is None:
        calibration = {"prompt": calib_prompt}
    else:
        calibration = json.loads(args.calib_sequences.read_text())
        if not isinstance(calibration, dict) or not calibration or any(
            not isinstance(sequence, list)
            or not sequence
            or any(type(token) is not int for token in sequence)
            for sequence in calibration.values()
        ):
            raise ValueError("--calib-sequences must map prompt names to nonempty integer token lists")
        if len({tuple(sequence) for sequence in calibration.values()}) != len(calibration):
            raise ValueError("--calib-sequences contains duplicate sequences")
    print(f"calibration: sequences={len(calibration)} tokens={sum(map(len, calibration.values()))}", flush=True)
    peaks = calibrate_fp32_activations(store, cfg, prefix, rotary_table, list(calibration.values()))

    g_dir = kit / "g"
    t_dir = kit / "tables"
    w_dir = kit / "weights"
    for d in (g_dir, t_dir, w_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Write immutable rotary and causal tables.
    rotary_table.astype("<f4").tofile(t_dir / "rotary.f32")
    causal_bytes = b"".join(pack_floats(row) for row in causal_rows(capacity, capacity))
    (t_dir / "causal.f32").write_bytes(causal_bytes)

    # 4. Write 2-plane INT8+scale embedding table directly and compile embed.dxnn.
    embed_w = store.get_f32(f"{prefix}embed_tokens.weight")
    if embed_w.shape != (cfg.vocab, cfg.width):
        raise ValueError(f"embed_tokens.weight shape {embed_w.shape} != ({cfg.vocab}, {cfg.width})")
    embed_stride, embed_table_bytes = encode_embed_table_2plane_to_file(embed_w, t_dir / "embed_table.bin")

    fast_flag = ["--fast-rsqrt"] if args.fast_rsqrt else []
    silu_pwl = np.asarray(build_silu_pwl32(), dtype=np.float32)

    all_graphs: List[Path] = []
    with tempfile.TemporaryDirectory(prefix="qwen3vl-full-") as tmp_s:
        tmp = Path(tmp_s)

        # embed.dxnn (using a 1-row dummy .npy so dxcc doesn't re-encode 151,936 rows).
        dummy_embed_npy = tmp / "embed_dummy.npy"
        np.save(dummy_embed_npy, embed_w[:1].astype(np.float32))
        run(
            args.dxcc,
            "embed-table",
            "--npy",
            dummy_embed_npy,
            "--out-dir",
            tmp,
            "--graph-name",
            "embed.dxnn",
            "--table-name",
            "embed_dummy.bin",
            "--index-name",
            "embed_dummy.json",
        )
        embed_graph = g_dir / "embed.dxnn"
        shutil.move(tmp / "embed.dxnn", embed_graph)
        all_graphs.append(embed_graph)

        # 5. Collect per-layer [q_norm | k_norm] into tables/qk_norms.f32 and emit ONE fused qk_norm_rotary.dxnn.
        qk_norm_rows = []
        for i in range(cfg.num_layers):
            qn = store.get_f32(f"{prefix}layers.{i}.self_attn.q_norm.weight").reshape(cfg.head_dim)
            kn = store.get_f32(f"{prefix}layers.{i}.self_attn.k_norm.weight").reshape(cfg.head_dim)
            qk_norm_rows.append(np.concatenate([qn, kn], axis=0).astype("<f4"))
        np.concatenate(qk_norm_rows, axis=0).tofile(t_dir / "qk_norms.f32")

        qk_rot_graph = g_dir / "qk_norm_rotary.dxnn"
        run(
            args.dxcc,
            "resident-qk-norm-rotary",
            "--heads",
            cfg.heads,
            "--kv-heads",
            cfg.kv_heads,
            "--head-dim",
            cfg.head_dim,
            "--eps",
            cfg.eps,
            *fast_flag,
            "-o",
            qk_rot_graph,
        )
        all_graphs.append(qk_rot_graph)

        # 6. Shared attention graph (reused across all layers on disjoint KV slabs).
        attn_graph = g_dir / "attention.dxnn"
        attn_args = [
            "resident-attention",
            "--width",
            cfg.head_dim,
            "--capacity",
            capacity,
            "--heads",
            cfg.heads,
            "--kv-heads",
            cfg.kv_heads,
            "--residual",
            cfg.width,
            "-o",
            attn_graph,
        ]
        if packed_kv:
            attn_args.append("--packed")
        run(args.dxcc, *attn_args)
        all_graphs.append(attn_graph)

        # 7. DeepStack residual_add graph (reused after every layer in cfg.deepstack_layers).
        res_add_graph = g_dir / "residual_add.dxnn"
        run(args.dxcc, "residual-add", "--dim", cfg.width, "-o", res_add_graph)
        all_graphs.append(res_add_graph)

        # 8. Compile norm_qkv and post_mlp for every layer; keep layer 0 as the template graph,
        #    verify byte-identical rmap across layers 1..L, and pack layers 1..L weights into bin files.
        norm_qkv_graph = g_dir / "norm_qkv.dxnn"
        post_mlp_graph = g_dir / "post_mlp.dxnn"
        norm_qkv_weights_path = w_dir / "norm_qkv_weights.bin" if cfg.num_layers > 1 else None
        post_mlp_weights_path = w_dir / "post_mlp_weights.bin" if cfg.num_layers > 1 else None

        nq_rmap0: Optional[bytes] = None
        nq_wstride = 0
        pm_rmap0: Optional[bytes] = None
        pm_wstride = 0

        nq_wf = norm_qkv_weights_path.open("wb") if norm_qkv_weights_path else None
        pm_wf = post_mlp_weights_path.open("wb") if post_mlp_weights_path else None
        try:
            for i in range(cfg.num_layers):
                lp = f"{prefix}layers.{i}."
                inv_qkv = choose_inv(peaks.in_norm[i])
                # A short prefix can miss large values selected by later attention.
                inv_o = choose_inv(peaks.attn_ctx[i], hi=1.0)
                inv_x = choose_inv(peaks.post_norm[i])
                inv_p, balance = down_scales(peaks.swiglu_per_ch[i])

                # --- norm_qkv ---
                in_gamma = store.get_f32(f"{lp}input_layernorm.weight")
                wq = store.get_f32(f"{lp}self_attn.q_proj.weight")
                wk = store.get_f32(f"{lp}self_attn.k_proj.weight")
                wv = store.get_f32(f"{lp}self_attn.v_proj.weight")
                wqkv = np.concatenate([wq, wk, wv], axis=0)
                del wq, wk, wv
                q_qkv, s_qkv = quantize_rows_sym_i8(wqkv)
                del wqkv

                qkv_dir = tmp / f"qkv_l{i:02d}"
                qkv_dir.mkdir()
                (qkv_dir / "norm_linear.json").write_text(
                    json.dumps({"inv": inv_qkv, "off": 0.0, "eps": cfg.eps, "k": PLANE_K})
                )
                np.save(qkv_dir / "in_norm_gamma.npy", in_gamma.astype(np.float32))
                np.save(qkv_dir / "q.npy", q_qkv)
                np.save(qkv_dir / "s.npy", (s_qkv / np.float32(inv_qkv)).astype(np.float32))
                del q_qkv, s_qkv

                nq_out = norm_qkv_graph if i == 0 else (tmp / f"norm_qkv_l{i:02d}.dxnn")
                run(args.dxcc, "norm-linear", qkv_dir, "--bits", 8, *fast_flag, "-o", nq_out)
                rmap, weight, _ = read_dxnn_sections(nq_out)
                if len(weight) % UNIT != 0:
                    raise ValueError(f"layer {i} norm_qkv weight size {len(weight)} is not 64-byte aligned")
                if i == 0:
                    nq_rmap0 = rmap
                    nq_wstride = len(weight)
                else:
                    if rmap != nq_rmap0 or len(weight) != nq_wstride:
                        raise ValueError(f"layer {i} norm_qkv rmap/weight size diverged from layer 0; cannot reuse graph")
                    assert nq_wf is not None
                    nq_wf.write(weight)
                    nq_out.unlink()
                shutil.rmtree(qkv_dir)

                # --- post_mlp (MegaLayer with att_scale folding inv_o, and post_norm_gamma folding inv_x) ---
                wo = store.get_f32(f"{lp}self_attn.o_proj.weight")
                q_o, s_o = quantize_rows_sym_i8(wo)
                del wo
                post_gamma = store.get_f32(f"{lp}post_attention_layernorm.weight")
                wg = store.get_f32(f"{lp}mlp.gate_proj.weight")
                wu = store.get_f32(f"{lp}mlp.up_proj.weight")
                wgu = np.concatenate([wg, wu], axis=0)
                del wg, wu
                q_gu, s_gu = quantize_rows_sym_i8(wgu)
                del wgu
                wd = store.get_f32(f"{lp}mlp.down_proj.weight")
                q_down, s_down = quantize_rows_sym_i8(wd * balance)
                del wd

                mega_dir = tmp / f"mega_l{i:02d}"
                mega_dir.mkdir()
                # Keep inv_o = 1.0 and inv_x = 1.0 in mega.json so rmap is bit-identical across all layers;
                # per-layer inv_o lives in att_scale.npy (WEIGHT) and inv_x in post_norm_gamma.npy (WEIGHT).
                (mega_dir / "mega.json").write_text(
                    json.dumps(
                        {
                            "k": PLANE_K,
                            "inv_x": 1.0,
                            "inv_o": 1.0,
                            "off_o": 0.0,
                            "eps": cfg.eps,
                            "o_proj": True,
                            "qkv_next": False,
                            "final_norm": False,
                        }
                    )
                )
                np.save(mega_dir / "att_scale.npy", np.full((cfg.q_words,), inv_o, dtype=np.float32))
                np.save(mega_dir / "q_o.npy", q_o)
                np.save(mega_dir / "s_o.npy", (s_o / np.float32(inv_o)).astype(np.float32))
                np.save(mega_dir / "post_norm_gamma.npy", (post_gamma * np.float32(inv_x)).astype(np.float32))
                np.save(mega_dir / "q13.npy", q_gu)
                s13 = np.concatenate(
                    [
                        (s_gu[: cfg.ffn] / np.float32(inv_x)).astype(np.float32),
                        (s_gu[cfg.ffn :] / np.float32(inv_x)) * (np.float32(inv_p) / balance),
                    ],
                    axis=0,
                )
                np.save(mega_dir / "s13.npy", s13)
                np.save(mega_dir / "q2.npy", q_down)
                np.save(mega_dir / "s2.npy", (s_down / np.float32(inv_p)).astype(np.float32))
                np.save(mega_dir / "silu.npy", silu_pwl)
                del q_o, s_o, q_gu, s_gu, q_down, s_down

                pm_out = post_mlp_graph if i == 0 else (tmp / f"post_mlp_l{i:02d}.dxnn")
                run(
                    args.dxcc,
                    "mega",
                    mega_dir,
                    "--no-final-norm",
                    "--down-k-split",
                    "auto",
                    *fast_flag,
                    "-o",
                    pm_out,
                )
                rmap, weight, _ = read_dxnn_sections(pm_out)
                if len(weight) % UNIT != 0:
                    raise ValueError(f"layer {i} post_mlp weight size {len(weight)} is not 64-byte aligned")
                if i == 0:
                    pm_rmap0 = rmap
                    pm_wstride = len(weight)
                else:
                    if rmap != pm_rmap0 or len(weight) != pm_wstride:
                        raise ValueError(f"layer {i} post_mlp rmap/weight size diverged from layer 0; cannot reuse graph")
                    assert pm_wf is not None
                    pm_wf.write(weight)
                    pm_out.unlink()
                shutil.rmtree(mega_dir)
                print(
                    f"exported layer {i:02d}/{cfg.num_layers - 1:02d} "
                    f"(inv_qkv={inv_qkv:.4g} inv_o={inv_o:.4g} inv_x={inv_x:.4g} inv_p={inv_p:.4g} "
                    f"balanced_down={np.count_nonzero(balance > 1)})"
                )
        finally:
            if nq_wf is not None:
                nq_wf.close()
            if pm_wf is not None:
                pm_wf.close()

        all_graphs.extend([norm_qkv_graph, post_mlp_graph])

        # 9. Final RMSNorm + SmoothQuant head_in_s + absmax normalization.
        lm_head_w = embed_w if cfg.tie_word_embeddings else store.get_f32(lm_head_key)
        if lm_head_w.shape != (cfg.vocab, cfg.width):
            raise ValueError(f"LM head shape {lm_head_w.shape} != ({cfg.vocab}, {cfg.width})")
        act_max = np.maximum(peaks.final_norm_per_ch.astype(np.float64), 1e-3)
        w_max = np.maximum(np.max(np.abs(lm_head_w), axis=0).astype(np.float64), 1e-3)
        # Equalize the peaks of the scaled activation and weight column.
        # Capping this ratio leaves outliers in the single-plane head input
        # and coarsens its per-token absmax grid for every other channel.
        sq_scale = np.sqrt(act_max / w_max).astype(np.float32)
        head_in_s = (1.0 / sq_scale).astype(np.float32)

        final_gamma = store.get_f32(f"{prefix}norm.weight")
        final_gamma_npy = tmp / "final_gamma.npy"
        head_in_s_npy = tmp / "head_in_s.npy"
        np.save(final_gamma_npy, final_gamma.astype(np.float32))
        np.save(head_in_s_npy, head_in_s)
        final_norm_graph = g_dir / "final_norm_head.dxnn"
        run(
            args.dxcc,
            "final-norm-head",
            "--gamma",
            final_gamma_npy,
            "--in-scale",
            head_in_s_npy,
            "--eps",
            cfg.eps,
            *fast_flag,
            "-o",
            final_norm_graph,
        )
        all_graphs.append(final_norm_graph)

        # 10. Sharded LM head argmax (reuse head_shard.dxnn across all full shards via WEIGHT rebinding).
        full_shards, tail_rows, total_shards = head_shard_geometry(cfg.vocab, shard_size)
        head_shard_graph = g_dir / "head_shard.dxnn"
        head_tail_graph = g_dir / "head_tail.dxnn" if tail_rows > 0 else None
        head_weights_path = w_dir / "head_shard_weights.bin" if full_shards > 1 else None

        hs_rmap0: Optional[bytes] = None
        hs_wstride = 0
        hs_wf = head_weights_path.open("wb") if head_weights_path else None
        try:
            for s in range(full_shards):
                r0 = s * shard_size
                r1 = min(cfg.vocab, r0 + shard_size)
                live = r1 - r0
                padded = align_up(live, 64)
                w_slice = lm_head_w[r0:r1] * sq_scale[None, :]
                if padded > live:
                    w_slice = np.pad(w_slice, ((0, padded - live), (0, 0)), mode="constant")
                q_h, s_h = quantize_rows_sym_i8(w_slice)
                s_dir = tmp / f"head_s{s:02d}"
                s_dir.mkdir()
                np.save(s_dir / "q.npy", q_h)
                np.save(s_dir / "s.npy", (s_h / np.float32(127.0)).astype(np.float32))
                hs_out = head_shard_graph if s == 0 else (tmp / f"head_s{s:02d}.dxnn")
                cmd = ["head-argmax", "--dir", s_dir, "--inv", 127.0, "--off", 0.0, "--bits", 8, "-o", hs_out]
                if live < padded:
                    cmd += ["--valid-n", live]
                run(args.dxcc, *cmd)
                rmap, weight, _ = read_dxnn_sections(hs_out)
                if len(weight) % UNIT != 0:
                    raise ValueError(f"head shard {s} weight size {len(weight)} is not 64-byte aligned")
                if s == 0:
                    hs_rmap0 = rmap
                    hs_wstride = len(weight)
                else:
                    if rmap != hs_rmap0 or len(weight) != hs_wstride:
                        raise ValueError(f"head shard {s} rmap/weight size diverged from shard 0; cannot reuse graph")
                    assert hs_wf is not None
                    hs_wf.write(weight)
                    hs_out.unlink()
                shutil.rmtree(s_dir)
        finally:
            if hs_wf is not None:
                hs_wf.close()

        all_graphs.append(head_shard_graph)

        if head_tail_graph is not None:
            r0 = full_shards * shard_size
            live = cfg.vocab - r0
            padded = align_up(live, 64)
            w_slice = lm_head_w[r0 : cfg.vocab] * sq_scale[None, :]
            if padded > live:
                w_slice = np.pad(w_slice, ((0, padded - live), (0, 0)), mode="constant")
            q_h, s_h = quantize_rows_sym_i8(w_slice)
            t_sdir = tmp / "head_tail"
            t_sdir.mkdir()
            np.save(t_sdir / "q.npy", q_h)
            np.save(t_sdir / "s.npy", (s_h / np.float32(127.0)).astype(np.float32))
            cmd = ["head-argmax", "--dir", t_sdir, "--inv", 127.0, "--off", 0.0, "--bits", 8, "-o", head_tail_graph]
            if live < padded:
                cmd += ["--valid-n", live]
            run(args.dxcc, *cmd)
            shutil.rmtree(t_sdir)
            all_graphs.append(head_tail_graph)

        # 11. Cross-shard exact-tie winner reduction graph.
        winner_graph = g_dir / "shard_winner.dxnn"
        run(args.dxcc, "resident-vector", "shard-winner", "--width", total_shards, "-o", winner_graph)
        all_graphs.append(winner_graph)

        # 12. Exact-width Step 1 resident movers.
        header_words = cfg.q_words + 2 * cfg.kv_words + cfg.width
        attn_out_words = cfg.q_words + cfg.width
        cache_move_words = cfg.kv_words if packed_kv else cfg.head_dim
        move_widths = sorted(
            {64, cfg.head_dim, capacity, cfg.kv_words, cfg.width, cfg.qk_words, header_words, cache_move_words, attn_out_words}
        )
        move_map: Dict[str, str] = {}
        for words in move_widths:
            mg = g_dir / f"move-{words}.dxnn"
            run(args.dxcc, "resident-move", "--words", words, "-o", mg)
            move_map[str(words)] = f"g/{mg.name}"
            all_graphs.append(mg)

        # 13. Validate EVERY emitted graph (dxcc validate + m1a_check::unverified gate, roundtrip, sim coverage/work).
        if not args.skip_verify:
            reports = []
            for graph in all_graphs:
                details = check_files(args.dxcc, args.dxcc_sim, graph)
                reports.append(f"{graph.name} {sha256_file(graph)}\n{details}")
            (kit / "verification.txt").write_text("\n".join(reports))

    # 14. Compute exact measured device byte footprint from emitted artifacts and verify against card limit.
    graph_bytes = 0
    max_io = 0
    attn_slab_stride = 0
    for gp in all_graphs:
        _, _, info = read_dxnn_sections(gp)
        graph_bytes += align_up(dxnn_mem_size(info, "RMAP"), PAGE) + align_up(dxnn_mem_size(info, "WEIGHT"), PAGE)
        io_span = dxnn_mem_size(info, "INPUT") + dxnn_mem_size(info, "OUTPUT")
        max_io = max(max_io, io_span)
        if gp.name == "attention.dxnn":
            attn_slab_stride = io_span
    session_bytes = PAGE + align_up(max_io, PAGE) + graph_bytes
    arena_data_bytes = (
        embed_table_bytes
        + (norm_qkv_weights_path.stat().st_size if norm_qkv_weights_path else 0)
        + (post_mlp_weights_path.stat().st_size if post_mlp_weights_path else 0)
        + (head_weights_path.stat().st_size if head_weights_path else 0)
        + (t_dir / "qk_norms.f32").stat().st_size
        + (t_dir / "rotary.f32").stat().st_size
        + (t_dir / "causal.f32").stat().st_size
        + cfg.num_layers * attn_slab_stride
        + (2 << 20)  # working stages, guards, alignment
    )
    measured = {
        "session_graphs_and_io_bytes": session_bytes,
        "embed_table_bytes": embed_table_bytes,
        "rebound_norm_qkv_bytes": norm_qkv_weights_path.stat().st_size if norm_qkv_weights_path else 0,
        "rebound_post_mlp_bytes": post_mlp_weights_path.stat().st_size if post_mlp_weights_path else 0,
        "rebound_head_shards_bytes": head_weights_path.stat().st_size if head_weights_path else 0,
        "kv_cache_slab_bytes": cfg.num_layers * attn_slab_stride,
        "arena_est_bytes": align_up(arena_data_bytes, PAGE),
        "total_measured_device_bytes": session_bytes + align_up(arena_data_bytes, PAGE),
    }
    print_budget("Measured DX-M1 device memory footprint", measured, limit_bytes)
    if measured["total_measured_device_bytes"] > limit_bytes:
        raise SystemExit(
            f"measured device footprint ({measured['total_measured_device_bytes']:,} B) exceeds "
            f"card limit ({limit_bytes:,} B = {args.max_device_mib} MiB)"
        )

    # 15. Write manifest.json consumed by dx_llm::resident::qwen3_vl_full::ModelManifest.
    manifest = {
        "version": 1,
        "model_type": "qwen3_vl_text",
        "num_layers": cfg.num_layers,
        "width": cfg.width,
        "heads": cfg.heads,
        "kv_heads": cfg.kv_heads,
        "head_dim": cfg.head_dim,
        "ffn": cfg.ffn,
        "vocab": cfg.vocab,
        "capacity": capacity,
        "limit": capacity,
        "calibration": {
            "sequence_lengths": {name: len(sequence) for name, sequence in calibration.items()},
            "sha256": hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest(),
        },
        "packed_kv": packed_kv,
        "eps": cfg.eps,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "mrope_section": list(cfg.mrope_section),
        "mrope_interleaved": cfg.mrope_interleaved,
        "mrope_text_vs_1d_max_abs_diff": mrope_max_diff,
        "deepstack_visual_indexes": list(cfg.deepstack_visual_indexes),
        "deepstack_layers": list(cfg.deepstack_layers),
        "head_shard_size": shard_size,
        "full_head_shards": full_shards,
        "tail_head_rows": tail_rows,
        "num_head_shards": total_shards,
        "embed_stride": embed_stride,
        "norm_qkv_weight_stride": nq_wstride,
        "post_mlp_weight_stride": pm_wstride,
        "head_shard_weight_stride": hs_wstride,
        "measured_bytes": measured,
        "graphs": {
            "embed": "g/embed.dxnn",
            "norm_qkv": "g/norm_qkv.dxnn",
            "qk_norm_rotary": "g/qk_norm_rotary.dxnn",
            "attention": "g/attention.dxnn",
            "post_mlp": "g/post_mlp.dxnn",
            "residual_add": "g/residual_add.dxnn",
            "final_norm_head": "g/final_norm_head.dxnn",
            "head_shard": "g/head_shard.dxnn",
            "head_tail": "g/head_tail.dxnn" if head_tail_graph is not None else None,
            "shard_winner": "g/shard_winner.dxnn",
            "moves": move_map,
        },
        "tables": {
            "embed_table": "tables/embed_table.bin",
            "qk_norms": "tables/qk_norms.f32",
            "rotary": "tables/rotary.f32",
            "causal": "tables/causal.f32",
        },
        "weights": {
            "norm_qkv": "weights/norm_qkv_weights.bin" if norm_qkv_weights_path is not None else None,
            "post_mlp": "weights/post_mlp_weights.bin" if post_mlp_weights_path is not None else None,
            "head_shards": "weights/head_shard_weights.bin" if head_weights_path is not None else None,
        },
    }
    (kit / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {kit / 'manifest.json'}")

    if args.write_ref is not None:
        run_fp32_greedy_reference(
            model_dir,
            calib_prompt,
            args.write_ref,
            kit / "reference.json",
            kit / "ref_hidden.f32",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Hugging Face Qwen3-VL checkpoint directory (config.json + safetensors)")
    parser.add_argument("output_dir", type=Path, help="Output kit directory")
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dxcc-sim", default="dxcc-sim")
    parser.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY, help="KV cache capacity (64-aligned, default 256)")
    parser.add_argument("--shard-size", type=int, default=DEFAULT_HEAD_SHARD_SIZE, help="LM head shard rows (default 8192)")
    parser.add_argument("--packed-kv", action="store_true", help="Use position-major KV slab order (2 cache moves/layer vs 16)")
    parser.add_argument("--fast-rsqrt", action="store_true", help="Use 1-table rsqrt in RMSNorm graphs")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument(
        "--calib-prompt",
        help="Comma-separated prompt token IDs used for activation peak calibration",
    )
    calibration.add_argument("--calib-sequences", type=Path, help="JSON mapping prompt names to token ID lists")
    parser.add_argument("--max-device-mib", type=int, default=DEFAULT_MAX_DEVICE_MIB, help="DX-M1 memory ceiling in MiB (default 4016)")
    parser.add_argument("--skip-verify", action="store_true", help="Skip dxcc validate/roundtrip/sim checks on emitted graphs")
    parser.add_argument("--write-ref", type=int, default=None, metavar="STEPS", help="Also write reference.json and ref_hidden.f32 for STEPS greedy tokens")
    args = parser.parse_args()
    if args.write_ref is not None and args.calib_sequences is not None:
        parser.error("--write-ref requires a single --calib-prompt")
    export_full_model(args)


if __name__ == "__main__":
    main()
