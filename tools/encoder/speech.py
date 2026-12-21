# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite Speech 5 CTC and Nemotron 3.5 streaming-model schedules."""

import numpy as np

from program import FRAME, PREDICTED, align


def linear(p, w, key, xs, bias=True):
    weight = w[key + ".weight"]
    return p.project(key, xs, weight.reshape(len(weight), -1), w[key + ".bias"] if bias else None)


def layernorm(p, w, key, xs):
    gamma, beta = [p.const(w[key + "." + suffix]) for suffix in ("weight", "bias")]
    return [p.op("ln", x, gamma, beta, scale=1e-5) for x in xs]


def plus(p, xs, ys):
    return [p.op("add", x, y) for x, y in zip(xs, ys, strict=True)]


def stack(p, xs):
    size = sum(x.n for x in xs)
    y = p.alloc(size + 64).part(64, size)
    offset = 0
    for x in xs:
        p.move(x, y.part(offset, x.n))
        offset += x.n
    return y


def depthwise(p, rows, taps, bias):
    # Each tap is a complete FP32 channel vector. No inter-tap quantization.
    coeffs = p.const(np.vstack([taps, bias]))
    return [p.op("depthwise", *patch, coeffs, rows=len(taps)) for patch in rows]


def subsample(p, w, c):
    """Causal 3x3 stem followed by two separable 3x3 stages.

    Expand the first kernel across frequency once at compile time. This
    consumes three entire mel frames as one GEMM input. Subsequent kernels
    gather complete channel rows, including zero rows on both boundaries.
    """
    prefix = "encoder.subsampling."
    bins = c["num_mel_bins"]
    channels = c["subsampling_conv_channels"]
    feats = p.features(bins)
    zero = p.broadcast(0, bins)
    x = [
        stack(p, [feats[r] if 0 <= r < len(feats) else zero for r in range(t - 2, t + 1)])
        for t in range(0, len(feats) + 1, 2)
    ]
    stem = w[prefix + "conv_in.weight"].reshape(channels, 3, 3)
    freq = bins // 2 + 1
    matrix = np.zeros((freq, channels, 3, bins), np.float32)
    for i in range(freq):
        for j in range(3):
            col = 2 * i - 2 + j
            if 0 <= col < bins:
                matrix[i, :, :, col] = stem[:, :, j]
    bias = np.tile(w[prefix + "conv_in.bias"], freq)
    x = p.project(prefix + "conv_in", x, matrix.reshape(freq * channels, 3 * bins), bias)
    grid = [p.op("relu", row).split(channels) for row in x]
    zero = p.broadcast(0, channels)
    for layer in range(2):
        name = prefix + f"layers.{layer}."
        patches = []
        for t in range(0, len(grid) + 1, 2):
            for j in range(0, freq + 1, 2):
                patches.append(
                    [
                        grid[a][b] if 0 <= a < len(grid) and 0 <= b < freq else zero
                        for a in range(t - 2, t + 1)
                        for b in range(j - 2, j + 1)
                    ]
                )
        taps = w[name + "depthwise_conv.weight"].reshape(channels, 9).T
        x = depthwise(p, patches, taps, w[name + "depthwise_conv.bias"])
        x = [p.op("relu", r) for r in linear(p, w, name + "pointwise_conv", x)]
        freq = freq // 2 + 1
        grid = [x[i : i + freq] for i in range(0, len(x), freq)]
    # Layout conversion for the final flatten is folded into the weights.
    key = prefix + "linear"
    matrix = w[key + ".weight"].reshape(-1, channels, freq).transpose(0, 2, 1)
    return p.project(
        key, [stack(p, row) for row in grid], matrix.reshape(-1, freq * channels), w[key + ".bias"]
    )


def self_attention(p, w, c, key, x, nemo):
    heads = c["num_attention_heads"]
    d = c["hidden_size"] // heads
    q, k, v = [linear(p, w, key + s + "_proj", x, False) for s in "qkv"]
    if nemo:
        block = c["default_num_lookahead_tokens"] + 1
        previous = ((c["sliding_window"] - 1) // block) * block
        span = align(previous + block)
        # relative_k_proj acts only on constant sinusoids. Fold it once.
        angles = np.arange(span - 1, -span, -1)[:, None] * 10000.0 ** (
            -np.arange(0, heads * d, 2) / (heads * d)
        )
        sincos = np.stack([np.sin(angles), np.cos(angles)], -1).reshape(len(angles), -1)
        projected = sincos.astype(np.float32) @ w[key + "relative_k_proj.weight"].T
        tables = [p.const(m) for m in np.split(projected, heads, axis=1)]
        bias_u = [p.const(b) for b in w[key + "bias_u"]]
        bias_v = [p.const(b) for b in w[key + "bias_v"]]
    else:
        block = c["context_size"]
        previous = 0
        span = align(block)
        center = c["max_position_embeddings"]
        table = w[key + "rel_pos_emb.weight"]
        tables = [p.const(table[center + np.arange(span - 1, -span, -1)])] * heads
    out = []
    for start in range(0, len(x), block):
        lo = max(0, start - previous)
        stop = min(start + block, len(x))

        # All queries in a chunk see the same set of keys, including
        # lookahead. The first relative row changes with the query.
        def relative(i, j, query, cap, offset=start - lo):
            r = tables[j].part((span - 1 - offset - i) * d, cap * d)
            if nemo:
                return p.op("add", query, bias_u[j]), p.op("add", query, bias_v[j]), r
            return query, query, r

        masks = np.zeros((stop - start, stop - lo), np.float32)
        out.extend(p.attention(q[start:stop], k[lo:stop], v[lo:stop], heads, heads, d**-0.5, masks, relative))
    return linear(p, w, key + "o_proj", out, not nemo)


def convolution(p, w, c, key, x, nemo, stride):
    prefix = key + ("pointwise_conv" if nemo else "pointwise_lin")
    gates = linear(p, w, prefix + "1", x, not nemo)
    n = gates[0].n // 2
    values = [p.op("glu", *r.split(n)) for r in gates]
    taps = w[key + "depthwise_conv.weight"][:, 0].T
    bias = np.zeros(n, np.float32)
    if not nemo:
        name = key + "norm."
        scale = w[name + "weight"] / np.sqrt(w[name + "running_var"] + 1e-5)
        taps = taps * scale
        bias = w[name + "bias"] - w[name + "running_mean"] * scale
    zero = p.broadcast(0, n)
    pad = len(taps) - 1 if nemo else len(taps) // 2
    patches = [
        [values[j] if 0 <= j < len(x) else zero for j in range(t - pad, t - pad + len(taps))]
        for t in range(0, (len(x) // stride) * stride, stride)
    ]
    y = depthwise(p, patches, taps, bias)
    if nemo:
        y = layernorm(p, w, key + "norm", y)
    return linear(p, w, prefix + "2", [p.op("silu", r) for r in y], not nemo)


def macaron(p, w, key, x, i, nemo):
    name = key + f"feed_forward{i}."
    z = layernorm(p, w, key + f"norm_feed_forward{i}", x)
    z = linear(p, w, name + "linear1", z, not nemo)
    y = linear(p, w, name + "linear2", [p.op("silu", r) for r in z], not nemo)
    return plus(p, x, [p.mul(r, 0.5) for r in y])


def rnnt(p, w, c, h):
    n = c["decoder_hidden_size"]
    prompt = np.zeros(c["num_prompts"], np.float32)
    prompt[c["default_prompt_id"]] = 1
    x = [stack(p, [r, p.const(prompt)]) for r in h]
    x = linear(p, w, "prompt_projector.linear_1", x)
    x = linear(p, w, "prompt_projector.linear_2", [p.op("relu", r) for r in x])
    frames = stack(p, linear(p, w, "encoder_projector", x))
    zero = p.broadcast(0, n)
    state = [(p.save(zero), p.save(zero)) for _ in range(c["num_decoder_layers"])]
    p.phase()
    x = p.lookup(w["decoder.embedding.weight"], [PREDICTED])[0]
    for i, (hidden, cell) in enumerate(state):
        parts = []
        for kind, src in (("ih", x), ("hh", hidden)):
            name = "decoder.lstm."
            suffix = f"_{kind}_l{i}"
            parts.append(
                p.project(name + suffix, [src], w[name + "weight" + suffix], w[name + "bias" + suffix])[0]
            )
        gates = p.op("add", *parts).split(n)
        a, b, z, o = [
            p.op(fn, v) for fn, v in zip(("sigmoid", "sigmoid", "tanh", "sigmoid"), gates, strict=True)
        ]
        new = p.op("add", p.op("mul", cell, b), p.op("mul", a, z))
        x = p.op("mul", o, p.op("tanh", new))
        p.move(new, cell)
        p.move(x, hidden)
    pred = linear(p, w, "decoder.decoder_projector", [x])[0]
    p.phase()
    frame = p.move(frames.part(0, n), p.alloc(n), selector=FRAME)
    joint = p.op("relu", p.op("add", frame, pred))
    # Never let an alignment lane beat negative real logits.
    vocab = c["vocab_size"]
    extra = align(vocab) - vocab
    mat = np.pad(w["joint.head.weight"], ((0, extra), (0, 0)))
    bias = np.pad(w["joint.head.bias"], (0, extra), constant_values=-1e20)
    p.winner(p.project("joint.head", [joint], mat, bias)[0])


def speech(p, w, c):
    nemo = p.meta["family"] == "nemotron"
    cfg = c["encoder_config"]
    if nemo:
        if c["blank_token_id"] != c["vocab_size"] - 1 or c["max_symbols_per_step"] != 10:
            raise ValueError("unexpected RNNT alphabet or symbol cap")
        h = subsample(p, w, cfg)
    else:
        if p.meta["length"] < 4:
            raise ValueError("expected at least four stacked feature frames")
        h = linear(p, w, "encoder.input_linear", p.features(4 * cfg["num_mel_bins"]))
    for i in range(cfg["num_hidden_layers"]):
        key = f"encoder.layers.{i}."
        with p.scratch():
            x = macaron(p, w, key, h, 1, nemo)
            z = layernorm(p, w, key + "norm_self_att", x)
            x = plus(p, x, self_attention(p, w, cfg, key + "self_attn.", z, nemo))
            z = layernorm(p, w, key + "norm_conv", x)
            stride = 2 if i in cfg.get("subsample_layers", []) else 1
            y = convolution(p, w, cfg, key + "conv.", z, nemo, stride)
            if stride == 2:
                x = [p.mean(x[j : j + 2]) for j in range(0, len(x) - 1, 2)]
            x = macaron(p, w, key, plus(p, x, y), 2, nemo)
            x = layernorm(p, w, key + "norm_out", x)
            if not nemo and i + 1 == cfg["num_hidden_layers"] // 2:
                prob = [p.op("softmax", r) for r in linear(p, w, "encoder.out", x)]
                x = plus(p, x, linear(p, w, "encoder.out_mid", prob))
            h = h[: len(x)]
            for dst, src in zip(h, x, strict=True):
                p.move(src, dst)
    p.meta.update(output=1, frames=len(h))
    if nemo:
        rnnt(p, w, c, h)
    else:
        for logits in linear(p, w, "encoder.out", h):
            p.winner(logits)
