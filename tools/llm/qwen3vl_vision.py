#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export resident Qwen3-VL 2B still-image profiles."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from device_core_kit import check_files, run
from device_core_qwen3vl_full import quantize_rows_sym_i8
from device_core_qwen3vl_ref import (
    SafetensorsStore, apply_rope_half_pair_f32, compute_mrope_cos_sin, load_qwen3vl_text_config,
)

WIDTH = 1024
HEADS = 16
HEAD_DIM = 64
PATCHES = 4
MERGED = WIDTH * PATCHES
DEPTH = 24
TAPS = (5, 11, 17)


def gelu(x, tanh):
    if tanh:
        return x * np.float32(0.5) * (
            1 + np.tanh(np.float32(math.sqrt(2 / math.pi)) * (x + np.float32(0.044715) * x**3))
        )
    erf = np.fromiter((math.erf(float(t) / math.sqrt(2)) for t in x.flat), np.float32, x.size)
    return x * np.float32(0.5) * (1 + erf.reshape(x.shape))


def gelu_table(tanh, adaptive=False):
    if adaptive:
        # Linear interpolation error grows with |f''| times step squared.
        # Equalize its bound over the 15 positive intervals and mirror.
        x = np.linspace(0, 5, 5001)
        arc = np.cumsum(np.sqrt(np.abs(np.gradient(np.gradient(gelu(x, tanh), x), x))))
        pos = np.interp(np.linspace(0, arc[-1], 16), arc, x)
        breaks = np.r_[-pos[:0:-1], pos]
    else:
        breaks = np.r_[np.linspace(-5.0, -2.5, 4), np.linspace(-2.3, 2.3, 23), np.linspace(2.5, 5.0, 4)]
    slope, intercept = [0.0], [0.0]
    for a, b in zip(breaks[:-1], breaks[1:]):
        x = np.linspace(a, b, 65)
        y = gelu(x, tanh)
        m = (y[-1] - y[0]) / (b - a)
        c = y[0] - m * a
        error = y - (m * x + c)
        slope.append(m)
        intercept.append(c + (error.min() + error.max()) / 2)
    table = np.asarray([*breaks, *slope, 1.0, *intercept, 0.0], dtype=np.float32)
    if adaptive:
        # Round coefficients and knots to the device's 15 fraction bits
        # instead of losing the low eight bits when loading each table.
        bits = table.view(np.uint32)
        bits[:] = (bits + 0x7f + ((bits >> 8) & 1)) & np.uint32(0xffffff00)
    return table


def layer_norm(x, params):
    gamma, beta = params
    z = x - x.mean(axis=-1, keepdims=True)
    return z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + np.float32(1e-6)) * gamma + beta


def linear(x, params):
    weight, bias = params
    return x @ weight.T + bias


def inv_range(x):
    # Two signed activation planes. Reserve headroom for quantization error.
    return 64.0 / max(float(np.max(np.abs(x))), 1.0)


def input_pixels():
    row, col, rgb = np.indices((32, 32, 3), dtype=np.int32)
    return np.asarray([
        (row * 3 + col * 5 + rgb * 47) % 256,
        np.where(((row // 6) + (col // 5) + rgb) % 2 == 0, 33, 215),
        (row * col + 69 * (row > col) + 51 * rgb) % 256,
    ], dtype=np.float32)


def resize_and_patch_reference(args):
    from transformers import Qwen2VLImageProcessorFast

    height, width = args.frame
    if width % 64 or not 64 <= width <= 1024 or not 32 <= height <= 1024:
        raise ValueError("expected packed RGB8 input and a width divisible by 64")
    processor = Qwen2VLImageProcessorFast.from_pretrained(args.model, local_files_only=True)
    paths = [*args.calibration_rgb, args.held_out_rgb]
    if len(paths) < 2 or paths[-1] is None:
        raise ValueError("frame export needs at least one calibration RGB and one held-out RGB")
    raw = [path.read_bytes() for path in paths]
    hashes = [hashlib.sha256(data).hexdigest() for data in raw]
    if len(set(hashes)) != len(hashes):
        raise ValueError("calibration and held-out RGB files must be distinct")
    imgs = [np.frombuffer(data, np.uint8).reshape(height, width, 3) for data in raw]
    batch = processor(images=imgs, return_tensors="pt")
    grids = np.asarray(batch["image_grid_thw"])
    t, h, w = grids[0].tolist()
    if t != 1 or not np.all(grids == grids[0]) or w * 16 != width or h * w > 2048:
        raise ValueError(f"stock resize grid {grids.tolist()} is outside the fixed-width image profile")
    # The stock processor's C,T,H,W patch uses two identical time slices for a still.
    pixels = np.asarray(batch["pixel_values"]).reshape(len(paths), h * w, 3, 2, 16, 16)
    if not np.array_equal(pixels[:, :, :, 0], pixels[:, :, :, 1]):
        raise ValueError("expected two identical temporal patches for a still image")
    if not args.estimate:
        (args.out / "image.rgb").write_bytes(raw[-1])
    return pixels[:, :, :, 0].transpose(0, 1, 3, 4, 2).reshape(len(paths), h * w, 768), h, w, hashes


def merged_patch_coords(h, w):
    return np.asarray([
        (y + dy, x + dx)
        for y in range(0, h, 2) for x in range(0, w, 2)
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))
    ])


def position_embeddings(store, coords, h, w):
    table = store.get_f32("model.visual.pos_embed.weight").reshape(48, 48, WIDTH)
    y = np.linspace(0, 47, h, dtype=np.float32)[coords[:, 0]]
    x = np.linspace(0, 47, w, dtype=np.float32)[coords[:, 1]]
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, 47), np.minimum(x0 + 1, 47)
    fy, fx = (y - y0).astype(np.float32)[:, None], (x - x0).astype(np.float32)[:, None]
    return ((1 - fy) * (1 - fx) * table[y0, x0] + (1 - fy) * fx * table[y0, x1]
            + fy * (1 - fx) * table[y1, x0] + fy * fx * table[y1, x1])


def text_axis_table(cfg, capacity):
    positions = np.arange(capacity)
    rope = compute_mrope_cos_sin(
        np.broadcast_to(positions, (3, capacity)),
        cfg.head_dim, cfg.rope_theta, cfg.mrope_section, cfg.mrope_interleaved,
    )
    # The first three flattened frequency sections are interleaved for Qwen3-VL.
    half = cfg.head_dim // 2
    owner = np.zeros(half, dtype=int)
    if cfg.mrope_interleaved:
        for axis in (1, 2):
            owner[axis:3 * cfg.mrope_section[axis]:3] = axis
    else:
        temporal, height, _ = cfg.mrope_section
        owner[temporal:temporal + height] = 1
        owner[temporal + height:] = 2
    lane_mask = np.tile(owner, 2)[None, :] == np.arange(3)[:, None]
    return (rope[:, None, :] * lane_mask).astype("<f4")


def approximation_linear(x, params, inverse):
    # Match symmetric W8 and two activation planes. Arithmetic between
    # graphs here is FP32, so this cannot produce a card byte oracle.
    weight, bias = params
    quantized, step = quantize_rows_sym_i8(weight)
    z = x * np.float32(inverse)
    high = np.rint(z).clip(-128, 127)
    low = np.rint((z - high) * 256).clip(-128, 127)
    return ((high + low / np.float32(256)) @ quantized.astype(np.float32).T) * (
        step / np.float32(inverse)
    ) + bias


def approximation_pwl(x, table):
    breaks, slopes, intercepts = np.split(table, [31, 63])
    piece = np.searchsorted(breaks, x, side="right")
    return x * slopes[piece] + intercepts[piece]


def approximation_attention(x, qkv, inverse, rope):
    q, k, v = (
        t.reshape(-1, HEADS, HEAD_DIM)
        for t in np.split(approximation_linear(x, qkv, inverse), 3, axis=-1)
    )
    q = apply_rope_half_pair_f32(q, rope[:, None]).transpose(1, 0, 2)
    k = apply_rope_half_pair_f32(k, rope[:, None]).transpose(1, 0, 2)
    scores = (q @ k.swapaxes(-1, -2)) * np.float32(1 / math.sqrt(HEAD_DIM))
    scores -= scores.max(axis=-1, keepdims=True)
    knots = np.array([-16., -12., -9., -7., -5.5, -4.25, -3.25, -2.5, -1.875, -1.375,
                      -1., -0.6875, -0.4375, -0.1875, 0.], np.float32)
    weights = np.interp(scores, knots, np.exp(knots / np.float32(8)), left=0.0).astype(np.float32)
    weights **= 8
    weights /= weights.sum(axis=-1, keepdims=True)
    return (weights @ v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(-1, WIDTH)


def estimate_held_out(args):
    pixels, h, w, _ = resize_and_patch_reference(args)
    store = SafetensorsStore(args.model)

    def params(key):
        return tuple(store.get_f32(f"model.visual.{key}.{suffix}") for suffix in ("weight", "bias"))

    pos = np.fromfile(args.out / "positions.f32", dtype="<f4").reshape(h * w, WIDTH)
    rope = np.fromfile(args.out / "rope.f32", dtype="<f4").reshape(h * w, HEAD_DIM)
    weight, bias = params("patch_embed.proj")
    patch = weight.sum(axis=2).transpose(0, 2, 3, 1).reshape(WIDTH, -1)
    cal = linear(pixels[:-1], (patch, bias)) + pos
    centered = np.rint(pixels[-1] * np.float32(255 / 2) - np.float32(0.5))
    q_patch = patch * np.float32(2 / 255)
    q_bias = bias + patch.sum(axis=-1) / np.float32(255)
    held = approximation_linear(centered, (q_patch, q_bias), 1.0) + pos
    np.asarray(held, dtype="<f4").tofile(args.out / "image.patch.proxy")
    exact_gelu, tanh_gelu = gelu_table(False), gelu_table(True, args.matrix_attention)
    taps = []

    def merge(key, group):
        norm, first, second = (params(f"{key}.{name}") for name in ("norm", "linear_fc1", "linear_fc2"))
        calib = layer_norm(cal.reshape(len(cal), -1, group), norm).reshape(len(cal), -1, MERGED)
        held_norm = layer_norm(held.reshape(-1, group), norm).reshape(-1, MERGED)
        inv = inv_range(calib)
        inv_out = inv_range(gelu(linear(calib, first), False))
        return approximation_linear(approximation_pwl(approximation_linear(held_norm, first, inv), exact_gelu),
                                    second, inv_out)

    for i in range(DEPTH):
        norm1, qkv, proj, norm2, up, down = (
            params(f"blocks.{i}.{name}") for name in
            ("norm1", "attn.qkv", "attn.proj", "norm2", "mlp.linear_fc1", "mlp.linear_fc2")
        )
        n = layer_norm(cal, norm1)
        q, k, v = (
            t.reshape(len(cal), -1, HEADS, HEAD_DIM)
            for t in np.split(linear(n, qkv), 3, axis=-1)
        )
        q = apply_rope_half_pair_f32(q, rope[:, None]).transpose(0, 2, 1, 3)
        k = apply_rope_half_pair_f32(k, rope[:, None]).transpose(0, 2, 1, 3)
        scores = (q @ k.swapaxes(-1, -2)) * np.float32(1 / math.sqrt(HEAD_DIM))
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        cal_context = (probs @ v.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3).reshape(cal.shape)
        held_context = approximation_attention(layer_norm(held, norm1), qkv, inv_range(n), rope)
        cal += linear(cal_context, proj)
        held += approximation_linear(held_context, proj, inv_range(cal_context))
        post = layer_norm(cal, norm2)
        ffn = gelu(linear(post, up), True)
        held_ffn = approximation_linear(layer_norm(held, norm2), up, inv_range(post))
        held_ffn = approximation_pwl(held_ffn, tanh_gelu)
        cal += linear(ffn, down)
        held += approximation_linear(held_ffn, down, inv_range(ffn))
        if i in TAPS:
            taps.append(merge(f"deepstack_merger_list.{TAPS.index(i)}", MERGED))
        print(f"W8 proxy block {i + 1}/{DEPTH}", flush=True)
    spans = np.asarray([merge("merger", WIDTH), *taps], dtype="<f4")
    spans.tofile(args.out / "image.features.proxy")
    ref = np.fromfile(args.out / "image.features.fp32", dtype="<f4").reshape(spans.shape)
    for i, (a, b) in enumerate(zip(spans.astype(np.float64), ref.astype(np.float64))):
        cosine = np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        rel_l2 = np.linalg.norm(a - b) / np.linalg.norm(b)
        print(f"W8 proxy grid={i} cosine={cosine:.7f} rel_l2={rel_l2:.7f}", flush=True)


def make_kit(args):
    cfg = json.loads((args.model / "config.json").read_text())["vision_config"]
    expected = {
        "depth": DEPTH, "hidden_size": WIDTH, "num_heads": HEADS, "intermediate_size": MERGED,
        "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3,
        "num_position_embeddings": 2304, "out_hidden_size": 2048,
        "deepstack_visual_indexes": list(TAPS), "hidden_act": "gelu_pytorch_tanh",
    }
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("checkpoint does not match the supported Qwen3-VL 2B vision geometry")
    processor = json.loads((args.model / "preprocessor_config.json").read_text())
    if processor["image_mean"] != [0.5] * 3 or processor["image_std"] != [0.5] * 3:
        raise ValueError("checkpoint does not match the supported RGB normalization")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    store = SafetensorsStore(args.model)
    names = []

    def params(key):
        return tuple(store.get_f32(f"model.visual.{key}.{suffix}") for suffix in ("weight", "bias"))

    def compile_graph(name, cfg, matrices=(), norm=None, act=None):
        path = out / f"{name}.dxnn"
        with tempfile.TemporaryDirectory(prefix="qwen3vl-vision-") as directory:
            tmp = Path(directory)
            (tmp / "vla_step_a.json").write_text(json.dumps(cfg))
            if norm is not None:
                np.save(tmp / "gamma.npy", norm[0])
                np.save(tmp / "beta.npy", norm[1])
            if act is not None:
                np.save(tmp / "act.npy", act)
            for suffix, (weight, bias), input_multiplier in matrices:
                q, scales = quantize_rows_sym_i8(weight)
                np.save(tmp / f"q{suffix}.npy", q)
                # The device quantizer multiplies the input before splitting
                # it into two planes. Undo that multiplier in the row scales.
                np.save(tmp / f"s{suffix}.npy", scales / np.float32(input_multiplier))
                np.save(tmp / f"b{suffix}.npy", bias)
            run(args.dxcc, "vla-step-a", tmp, "-o", path)
        validate(path)
        return path.name

    def validate(path):
        report = check_files(args.dxcc, args.dxcc_sim, path)
        print(f"{path.name}\n{report}", flush=True)
        names.append(path.name)

    # A still image repeats the same temporal patch twice.
    w_conv, b_conv = params("patch_embed.proj")
    w_patch = w_conv.sum(axis=2).transpose(0, 2, 3, 1).reshape(WIDTH, -1)
    frame = {}
    if args.frame:
        pixels, h, w, hashes = resize_and_patch_reference(args)
        if args.matrix_attention and h * w not in (784, 1200):
            raise ValueError("matrix attention requires 784 or 1200 patches")
        positions = position_embeddings(store, merged_patch_coords(h, w), h, w)
        x = linear(pixels, (w_patch, b_conv)) + positions
        positions.astype("<f4").tofile(out / "positions.f32")
        np.asarray(x[-1], dtype="<f4").tofile(out / "image.patch.fp32")
        # Raster rows contain 48 RGB samples in 64 lanes. Fold the byte affine
        # and constant temporal duplication into the projection.
        padded_patch = np.pad(w_patch.reshape(WIDTH, 16, 48), ((0, 0), (0, 0), (0, 16))).reshape(WIDTH, WIDTH)
        patch = compile_graph("rgb-frame", {
            "kind": "rgb_frame", "height": args.frame[0], "width": args.frame[1], "resized_height": h * 16,
        })
        project = compile_graph("patch", {
            "kind": "patch_embed", "rows": PATCHES, "img_scale": 1.0, "img_bias": 0.0,
        }, [("", (padded_patch * np.float32(2 / 255), b_conv + w_patch.sum(axis=-1) / np.float32(255)), 1.0)])
        text_cfg = load_qwen3vl_text_config(args.model)
        text_axis_table(text_cfg, 8192).tofile(out / "text-axes.f32")
        mrope = compile_graph("text-mrope", {"kind": "vision_mrope", "width": text_cfg.head_dim})
        frame = {
            "format": "qwen3vl-vision-frame-v3",
            "height": args.frame[0], "width": args.frame[1], "resized_height": h * 16,
            "project": project, "mrope": mrope, "positions": "positions.f32", "text_axes": "text-axes.f32",
            "calibration_rgb_sha256": hashes[:-1], "held_out_rgb_sha256": hashes[-1],
        }
    else:
        pixels = input_pixels()
        pixels[-1].astype(np.uint8).tofile(out / "image.rgb")
        h, w = 2, 2
        positions = position_embeddings(store, merged_patch_coords(h, w), h, w)
        patch_map = np.arange(32 * 32 * 3).reshape(32, 32, 3)
        patch_indices = [patch_map[y:y+16, x:x+16].ravel() for y in (0, 16) for x in (0, 16)]
        flat = pixels.reshape(len(pixels), -1)
        normalized = flat * np.float32(2 / 255) - 1.0
        x = np.stack([linear(normalized[:, i], (w_patch, b_conv)) for i in patch_indices], axis=1)
        x += positions
        patch_w = np.zeros((MERGED, flat.shape[-1]), np.float32)
        for tile, indices in enumerate(patch_indices):
            patch_w[tile * WIDTH:(tile + 1) * WIDTH, indices] = w_patch * np.float32(2 / 255)
        patch_b = (positions + b_conv + w_patch.sum(axis=-1) / np.float32(255)).reshape(-1)
        patch = compile_graph("patch", {"kind": "rgb_patch"}, [("", (patch_w, patch_b), 1.0)])
    patches = h * w

    freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32.0))
    angles = (merged_patch_coords(h, w)[:, :, None] * freq).reshape(patches, HEAD_DIM // 2)
    rope = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype("<f4")
    rope.tofile(out / "rope.f32")
    block_rows = {784: 112, 1200: 80}[patches] if args.matrix_attention else PATCHES
    merger_rows = block_rows // PATCHES
    attention = out / "attention.dxnn"
    capacity = (patches + 63) // 64 * 64
    if args.matrix_attention:
        frame["format"] = "qwen3vl-vision-frame-v5"
        run(args.dxcc, "vision-attention", "--patches", patches, "-o", attention)
    else:
        frame["rotary"] = compile_graph("rotary", {"kind": "rotary_heads", "width": HEAD_DIM, "heads": 2 * HEADS})
        if args.frame:
            kv = out / "vision-kv.dxnn"
            run(args.dxcc, "vision-kv", "--capacity", capacity, "-o", kv)
            validate(kv)
            frame["kv_transpose"] = kv.name
        run(args.dxcc, "resident-attention", "--width", HEAD_DIM, "--capacity", capacity, "--heads", HEADS,
            "--kv-heads", HEADS, *([] if args.frame else ["--packed"]), "-o", attention)
    validate(attention)
    moves = {}
    tile = block_rows * WIDTH
    tile_moves = (tile, 3 * tile, tile // 2) if args.matrix_attention else ()
    for words in (64, 1024, 2048, 4096, *((128,) if args.frame else ()), *tile_moves):
        path = out / f"move-{words}.dxnn"
        run(args.dxcc, "resident-move", "--words", words, "-o", path)
        validate(path)
        moves[str(words)] = path.name

    erf_activation = compile_graph("merger-gelu", {"kind": "activation", "width": MERGED * merger_rows}, act=gelu_table(False))
    block_gelu = gelu_table(True, args.matrix_attention)
    layers, deepstack, features = [], [], []

    def merger(src, key, tag, group):
        norm, first, second = (params(f"{key}.{n}") for n in ("norm", "linear_fc1", "linear_fc2"))
        n = layer_norm(src.reshape(len(pixels), -1, group), norm).reshape(len(pixels), patches // PATCHES, MERGED)
        hidden = gelu(linear(n, first), False)
        features.append(linear(hidden, second)[-1])
        inv_in = inv_range(n[:-1])
        inv_out = inv_range(hidden[:-1])
        up = compile_graph(f"{tag}-up",
                           {"kind": "norm_linear", "rows": merger_rows, "norm_group": group, "norm": {"kind": "layer"},
                            "inv": inv_in}, [("", first, inv_in)], norm=norm)
        down = compile_graph(f"{tag}-down", {"kind": "norm_linear", "rows": merger_rows, "inv": inv_out},
                             [("", second, inv_out)])
        return [up, down]

    for layer in range(DEPTH):
        prefix = f"blocks.{layer}."
        norm1, qkv, proj, norm2, up, down = (
            params(prefix + key) for key in
            ("norm1", "attn.qkv", "attn.proj", "norm2", "mlp.linear_fc1", "mlp.linear_fc2")
        )
        n = layer_norm(x, norm1)
        q, k, v = (t.reshape(len(pixels), patches, HEADS, HEAD_DIM) for t in np.split(linear(n, qkv), 3, axis=-1))
        q = apply_rope_half_pair_f32(q, rope[:, None])
        k = apply_rope_half_pair_f32(k, rope[:, None])
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        scores = (q @ k.swapaxes(-1, -2)) * np.float32(1 / math.sqrt(HEAD_DIM))
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        context = (probs @ v).transpose(0, 2, 1, 3).reshape(len(pixels), patches, WIDTH)
        x = x + linear(context, proj)
        post = layer_norm(x, norm2)
        hidden = gelu(linear(post, up), True)
        x = x + linear(hidden, down)
        stem = f"block-{layer:02d}"
        inv_qkv = inv_range(n[:-1])
        inv_proj = inv_range(context[:-1])
        inv_in = inv_range(post[:-1])
        inv_down = inv_range(hidden[:-1])
        qkv_graph = compile_graph(f"{stem}-qkv", {"kind": "norm_linear", "rows": block_rows,
                                  "norm": {"kind": "layer"}, "inv": inv_qkv}, [("", qkv, inv_qkv)], norm=norm1)
        proj_graph = compile_graph(f"{stem}-proj", {"kind": "linear_residual", "rows": block_rows,
                                   "inv": inv_proj}, [("", proj, inv_proj)])
        mlp_graph = compile_graph(f"{stem}-mlp", {
            "kind": "norm_ffn_residual", "rows": block_rows, "gated": False,
            "pre_norm": {"kind": "layer"}, "inv_in": inv_in, "inv_down": inv_down,
        }, [("_up", up, inv_in), ("_down", down, inv_down)], norm=norm2, act=block_gelu)
        layers.append([qkv_graph, proj_graph, mlp_graph])
        if layer in TAPS:
            idx = TAPS.index(layer)
            deepstack.append(merger(x, f"deepstack_merger_list.{idx}", f"deepstack-{idx}", MERGED))

    main = merger(x, "merger", "main", WIDTH)
    np.asarray([features[-1], *features[:-1]], dtype="<f4").tofile(out / "image.features.fp32")
    manifest = {
        "format": "qwen3vl-vision-still32-v1", "patch": patch, "rope": "rope.f32",
        "attention": attention.name, "moves": moves, "blocks": layers, "activation": erf_activation,
        "merger": main, "deepstack": deepstack, **frame,
    }
    (out / "vision.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Validated {len(names)} graphs, {sum((out / path).stat().st_size for path in names)} file bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matrix-attention", action="store_true",
                        help="v5 frame kit with tiled linears and two-plane whole-frame attention")
    parser.add_argument("--frame", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--calibration-rgb", type=Path, nargs="+", default=[])
    parser.add_argument("--held-out-rgb", type=Path)
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dxcc-sim", default="dxcc-sim")
    parser.add_argument("--estimate", action="store_true", help="compare a W8 vision approximation after export")
    args = parser.parse_args()
    if args.matrix_attention and args.frame is None:
        parser.error("--matrix-attention requires --frame")
    if args.estimate and args.frame is None:
        parser.error("--estimate requires the original camera profile inputs")
    (estimate_held_out if args.estimate else make_kit)(args)
