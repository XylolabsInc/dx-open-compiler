# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Patch input to language-width resident features for two vision towers."""

import numpy as np

from program import align, norm, replace, residual, rotary


def clipped(p, w, key, xs):
    def bound(rows, name):
        lo, hi = [w[key + "." + name + "_" + side].item() for side in ("min", "max")]
        if not lo <= hi or lo == np.inf or hi == -np.inf:
            raise ValueError("invalid clipping range")
        if lo == -np.inf and hi == np.inf:
            return rows
        # Use representable sentinels for a single absent bound.
        limit = np.float32(3e38)
        a, b = (p.broadcast(v, rows[0].n) for v in (max(-limit, lo), min(limit, hi)))
        return [p.op("clip", row, a, b) for row in rows]

    y = p.project(key, bound(xs, "input"), w[key + ".linear.weight"])
    return bound(y, "output")


def blocks(height, width, side):
    """Raster-order indices of contiguous square windows."""
    if height % side or width % side:
        raise ValueError("partial patch window")
    for y in range(0, height, side):
        for x in range(0, width, side):
            yield [(y + i) * width + x + j for i in range(side) for j in range(side)]


def gemma(p, w, c, patches, grid):
    h, wid = grid
    v = c["vision_config"]
    pool, d, heads = v["pooling_kernel_size"], v["head_dim"], v["num_attention_heads"]
    if h * wid != len(patches) or h % pool or wid % pool or v.get("standardize", False):
        raise ValueError("expected an unpadded Gemma 4 patch grid")
    prefix = "model.vision_tower."
    key = prefix + "patch_embedder."
    coords = np.array([(x, y) for y in range(h) for x in range(wid)])
    angles = rotary(coords, d, v["rope_parameters"]["rope_theta"])
    pos = w[key + "position_embedding_table"]
    hidden = [p.alloc(v["hidden_size"]) for _ in patches]
    with p.scratch():
        minus = p.broadcast(-1, patches[0].n)
        scaled = [p.op("add", p.mul(x, 2), minus) for x in patches]
        x = p.project(key + "input_proj", scaled, w[key + "input_proj.weight"])
        offsets = [p.op("add", p.const(pos[0, i]), p.const(pos[1, j])) for i, j in coords]
        replace(p, hidden, residual(p, x, offsets))
    for i in range(v["num_hidden_layers"]):
        layer = prefix + f"encoder.layers.{i}."
        att = layer + "self_attn."
        with p.scratch():
            x = norm(p, hidden, w[layer + "input_layernorm.weight"])
            q, k, val = [clipped(p, w, att + s + "_proj", x) for s in "qkv"]
            q = p.heads(q, d, w[att + "q_norm.weight"], angles)
            k = p.heads(k, d, w[att + "k_norm.weight"], angles)
            val = p.heads(val, d, np.ones(d))
            a = p.attention(q, k, val, heads, v["num_key_value_heads"], 1.0, [np.zeros(len(k))] * len(q))
            o = clipped(p, w, att + "o_proj", a)
            x = residual(p, hidden, norm(p, o, w[layer + "post_attention_layernorm.weight"]))
            z = norm(p, x, w[layer + "pre_feedforward_layernorm.weight"])
            gate, up = [clipped(p, w, layer + "mlp." + s + "_proj", z) for s in ("gate", "up")]
            prod = [p.op("geglu", g, u) for g, u in zip(gate, up, strict=True)]
            y = clipped(p, w, layer + "mlp.down_proj", prod)
            replace(p, hidden, residual(p, x, norm(p, y, w[layer + "post_feedforward_layernorm.weight"])))
    n = v["hidden_size"]
    pooled = [p.mul(p.mean([hidden[i] for i in block]), n**0.5) for block in blocks(h, wid, pool)]
    name = "model.embed_vision.embedding_projection"
    return p.project(name, norm(p, pooled, np.ones(n)), w[name + ".weight"])


def layer_norm(p, w, key, xs, eps=1e-6):
    gamma, beta = [p.const(w[key + "." + field]) for field in ("weight", "bias")]
    return [p.op("ln", x, gamma, beta, scale=eps) for x in xs]


def dense(p, w, key, xs):
    return p.project(key, xs, w[key + ".weight"], w[key + ".bias"])


def siglip_block(p, w, v, key, hidden):
    # Each 72-channel head is independent. Pad within every head and
    # insert inverse padding in the output weights, retaining 1/sqrt(72).
    n, h = v["hidden_size"], v["num_attention_heads"]
    d = n // h
    pad = align(d) - d
    x = layer_norm(p, w, key + "layer_norm1", hidden)
    att = key + "self_attn."
    qkv = []
    for name in "qkv":
        proj = att + name + "_proj"
        weight = w[proj + ".weight"].reshape(h, d, n)
        bias = w[proj + ".bias"].reshape(h, d)
        qkv.append(
            p.project(
                proj,
                x,
                np.pad(weight, ((0, 0), (0, pad), (0, 0))).reshape(-1, n),
                np.pad(bias, ((0, 0), (0, pad))).reshape(-1),
            )
        )
    a = p.attention(*qkv, h, h, d**-0.5, [np.zeros(len(x))] * len(x))
    name = att + "out_proj"
    out_w = np.pad(w[name + ".weight"].reshape(n, h, d), ((0, 0), (0, 0), (0, pad))).reshape(n, -1)
    x = residual(p, hidden, p.project(name, a, out_w, w[name + ".bias"]))
    z = layer_norm(p, w, key + "layer_norm2", x)
    first, second = [key + "mlp.fc" + s for s in "12"]
    pad = align(v["intermediate_size"]) - v["intermediate_size"]
    z = p.project(
        first, z, np.pad(w[first + ".weight"], ((0, pad), (0, 0))), np.pad(w[first + ".bias"], (0, pad))
    )
    z = [p.op("gelu", t) for t in z]
    z = p.project(second, z, np.pad(w[second + ".weight"], ((0, 0), (0, pad))), w[second + ".bias"])
    replace(p, hidden, residual(p, x, z))


def qformer(p, w, c, name, hidden, side, corner):
    cfg = c["qformer_config"]
    eps = cfg["layer_norm_eps"]
    h = cfg["num_attention_heads"]
    d = cfg["hidden_size"] // h
    small, large = map(int, c["downsample_rate"].split("/"))
    if small * 2 != large or cfg["num_hidden_layers"] != 1 or align(d) != d:
        raise ValueError("unsupported window projector")
    full = layer_norm(p, w, name + "norm", hidden)
    sampled = []
    for cell in blocks(side, side, 2):
        sampled.append(p.mean([full[i] for i in cell]) if corner is None else full[cell[corner]])
    queries, images = [], []
    indices = list(blocks(side // 2, side // 2, small))
    for dest, src in zip(indices, blocks(side, side, large), strict=True):
        for rows, idx, table, param in [
            (queries, dest, sampled, "query"),
            (images, src, full, "image_positions"),
        ]:
            offsets = w[name + param][0]
            rows.extend(p.op("add", table[i], p.const(offsets[j])) for j, i in enumerate(idx))
    x = layer_norm(p, w, name + "qformer.layernorm", queries, eps)
    block = name + "qformer.encoder.layer.0."
    # Project across all windows, then apply attention within each window.
    for mode in ("attention", "crossattention"):
        base = block + mode + "."
        source = x if mode == "attention" else images
        q, k, v = [
            dense(p, w, base + "attention." + sub, rows)
            for sub, rows in (("query", x), ("key", source), ("value", source))
        ]
        nq, nk = small**2, len(k) // len(indices)
        context = []
        for i in range(len(indices)):
            s = slice(nk * i, nk * (i + 1))
            context.extend(
                p.attention(q[nq * i : nq * (i + 1)], k[s], v[s], h, h, d**-0.5, [np.zeros(nk)] * nq)
            )
        x = residual(p, x, dense(p, w, base + "output.dense", context))
        x = layer_norm(p, w, base + "output.LayerNorm", x, eps)
    ff = dense(p, w, block + "intermediate_query.dense", x)
    ff = dense(p, w, block + "output_query.dense", [p.op("gelu_erf", a) for a in ff])
    x = layer_norm(p, w, block + "output_query.LayerNorm", residual(p, x, ff), eps)
    raster = [None] * len(x)
    for i, row in zip((j for window in indices for j in window), x, strict=True):
        raster[i] = row
    return dense(p, w, name + "out_linear", raster)


def mosaic(grid, image_size, s):
    """Each item identifies a view and row. None inserts an image newline."""
    layout = [(0, i) for i in range(s * s)]
    if not grid:
        return layout + [None]
    height, width = grid[0] * s, grid[1] * s
    top = left = 0
    if image_size:
        ih, iw = image_size
        if iw * height > ih * width:
            top = (height - int(round(ih * width / iw, 7))) // 2
        else:
            left = (width - int(round(iw * height / ih, 7))) // 2
    if top * 2 >= height or left * 2 >= width:
        raise ValueError("empty image after unpadding")
    for y in range(top, height - top):
        for x in range(left, width - left):
            layout.append((1 + (y // s) * grid[1] + x // s, (y % s) * s + x % s))
        layout.append(None)
    return layout


def granite(p, w, c, patches, grid, image_size):
    v = c["vision_config"]
    side = v["image_size"] // v["patch_size"]
    views = 1 + (grid[0] * grid[1] if grid else 0)
    if len(patches) != views * side**2 or side % 2 or c["vision_feature_select_strategy"] != "full":
        raise ValueError("expected full SigLIP base view followed by the specified tiles")
    if image_size and not grid:
        raise ValueError("unpadding requires a tile grid")
    layout = mosaic(grid, image_size, side // 2)
    layers = v["num_hidden_layers"]

    def tap(i):
        # Hidden state 0 is the patch embedding. Taps address block outputs.
        idx = layers + i if i < 0 else i - 1
        if not 0 <= idx < layers:
            raise ValueError("invalid vision layer")
        return idx

    taps = [
        (tap(src), dst, f"model.layerwise_projectors.{j}.", None)
        for j, (src, dst) in enumerate(c["deepstack_layer_map"])
    ]
    taps.extend(
        (tap(c["spatial_vision_layer"]), dst, f"model.spatial_projectors.{j}.", j)
        for j, dst in enumerate(c["spatial_target_layers"])
    )
    n = c["text_config"]["hidden_size"]
    outputs = {dst: p.alloc(len(layout) * n).split(n) for _, dst, _, _ in taps}
    newline = p.const(w["model.image_newline"])
    for i, item in enumerate(layout):
        if item is None:
            for rows in outputs.values():
                p.move(newline, rows[i])
    prefix = "model.vision_tower.vision_model."
    name = prefix + "embeddings.patch_embedding"
    coeff = w[name + ".weight"].reshape(v["hidden_size"], -1)
    positions = [p.const(row) for row in w[prefix + "embeddings.position_embedding.weight"]]
    for tile in range(views):
        with p.scratch():
            x = p.project(name, patches[tile * side**2 : (tile + 1) * side**2], coeff, w[name + ".bias"])
            hidden = residual(p, x, positions)
            for i in range(layers):
                with p.scratch():
                    siglip_block(p, w, v, prefix + f"encoder.layers.{i}.", hidden)
                for src, dst, proj, corner in taps:
                    if src != i:
                        continue
                    with p.scratch():
                        rows = qformer(p, w, c, proj, hidden, side, corner)
                        for j, item in enumerate(layout):
                            if item is not None and item[0] == tile:
                                p.move(rows[item[1]], outputs[dst][j])
    return outputs


def vision(p, w, c, grid=None, image_size=None):
    if any(min(pair) < 1 for pair in (grid, image_size) if pair):
        raise ValueError("grid and image dimensions must be positive")
    patches = p.features(3 * c["vision_config"]["patch_size"] ** 2)
    n = c["text_config"]["hidden_size"]
    if p.meta["family"] == "granite-vision":
        outputs = granite(p, w, c, patches, grid, image_size)
    else:
        if not grid or image_size:
            raise ValueError("supply the Gemma grid of valid patches only")
        outputs = {0: gemma(p, w, c, patches, grid)}
    frames = len(next(iter(outputs.values())))
    p.meta.update(output=n, frames=frames, vision=[(layer, x[0].at) for layer, x in outputs.items()])
    # Optional CLI parity exports. A consumer can skip this suffix and use
    # the original contiguous feature spans without any host round trip.
    dummy = p.alloc(64 + n).part(64, n)
    for rows in outputs.values():
        if len(rows) != frames or any(r.at != rows[0].at + i * n for i, r in enumerate(rows)):
            raise ValueError("noncontiguous vision features")
        for row in rows:
            p.move(row, dummy, read=n)
