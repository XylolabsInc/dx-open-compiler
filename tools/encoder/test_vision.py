# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare the actual resident and hybrid CLIs against FP32 vision towers."""

import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from test_models import Fixture
from vision import vision, mosaic


def check(f, x, ref):
    for hybrid in (False, True):
        got = f.run(x, hybrid=hybrid).reshape_as(ref)
        cos = F.cosine_similarity(got, ref, dim=-1)
        print(
            f"{f.family} hybrid={hybrid} max_abs={(got - ref).abs().max():.7g} min_cos={cos.min():.7f}",
            flush=True,
        )
        assert cos.min() > 0.99
        assert (got - ref).abs().max() < 0.1
    f.run(x[:-1], fail=True)
    path = f.root / "encoder.json"
    meta = json.loads(path.read_text())
    meta["vision"][0][1] += 64
    path.write_text(json.dumps(meta))
    f.run(x, fail=True)


def gemma_test(root):
    h, w, n, d = 3, 6, 128, 64
    f = Fixture(root, "gemma4-vision", h * w, 0)
    v = dict(
        patch_size=16,
        hidden_size=n,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=d,
        pooling_kernel_size=3,
        num_hidden_layers=1,
        rope_parameters=dict(rope_theta=100.0),
    )
    c = dict(vision_config=v, text_config=dict(hidden_size=192))
    patches = torch.rand(h * w, 768)
    prefix = "model.vision_tower."
    key = prefix + "patch_embedder."
    x = F.linear(2 * patches - 1, f.weight(key + "input_proj.weight", n, 768))
    f.p.targets[key + "input_proj"].append(x)
    positions = f.weight(key + "position_embedding_table", 2, w, n, gain=1.1)
    iy, ix = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    x = x + positions[0, ix.flatten()] + positions[1, iy.flatten()]
    layer = prefix + "encoder.layers.0."

    def rms(x, name=None, gain=1.0):
        shape = x.shape[-1:]
        if name:
            f.w[layer + name + ".weight"] = np.full(shape, gain, np.float32)
        return F.rms_norm(x, shape, eps=1e-6) * gain

    def project(x, name, width=n):
        key = layer + name + "_proj."
        for tag, limit in [
            ("input_min", -1.7),
            ("input_max", 1.5),
            ("output_min", -0.48),
            ("output_max", 0.52),
        ]:
            f.w[key + tag] = np.array(limit, np.float32)
        mat = f.weight(key + "linear.weight", width, x.size(-1))
        return F.linear(x.clamp(-1.7, 1.5), mat).clamp(-0.48, 0.52)

    def rotate(x):
        out = []
        for half, ids in zip(x.chunk(2, -1), (ix, iy), strict=True):
            a, b = half.chunk(2, -1)
            theta = ids.reshape(-1, 1, 1) / 100 ** (torch.arange(d // 4) / (d // 4))
            out.extend([a * theta.cos() - b * theta.sin(), a * theta.sin() + b * theta.cos()])
        return torch.cat(out, -1)

    z = rms(x, "input_layernorm")
    q, k, val = [project(z, "self_attn." + s).reshape(h * w, 2, d) for s in "qkv"]
    q = rotate(rms(q, "self_attn.q_norm", 0.42)).transpose(0, 1)
    k = rotate(rms(k, "self_attn.k_norm", 0.33)).transpose(0, 1)
    a = (q @ k.transpose(1, 2)).softmax(-1) @ rms(val).transpose(0, 1)
    x = x + rms(project(a.transpose(0, 1).reshape(h * w, n), "self_attn.o"), "post_attention_layernorm")
    z = rms(x, "pre_feedforward_layernorm")
    gate = F.gelu(project(z, "mlp.gate", 256), approximate="tanh")
    x = x + rms(project(gate * project(z, "mlp.up", 256), "mlp.down"), "post_feedforward_layernorm")
    pool = F.avg_pool2d(x.T.reshape(n, h, w), 3).reshape(n, -1).T * n**0.5
    y = F.linear(rms(pool), f.weight("model.embed_vision.embedding_projection.weight", 192, n))
    with f.p as p:
        vision(p, f.w, c, (h, w))
    check(f, patches, y)


def granite_test(root):
    # Two views, one 4x4 patch window per view, four spatial corner groups.
    side, n, hidden = 4, 64, 128
    f = Fixture(root, "granite-vision", 2 * side**2, 0)
    v = dict(
        patch_size=16,
        image_size=64,
        hidden_size=n,
        num_attention_heads=1,
        num_hidden_layers=1,
        intermediate_size=111,
    )
    c = dict(
        vision_config=v,
        text_config=dict(hidden_size=hidden),
        vision_feature_select_strategy="full",
        qformer_config=dict(hidden_size=n, num_hidden_layers=1, num_attention_heads=1, layer_norm_eps=1e-12),
        deepstack_layer_map=[(-1, 0)],
        spatial_target_layers=[12, 15, 18, 21],
        spatial_vision_layer=-1,
        downsample_rate="2/4",
    )

    def linear(x, name, width=n):
        return F.linear(x, f.weight(name + ".weight", width, x.size(-1)), f.weight(name + ".bias", width))

    def ln(x, name, eps=1e-6):
        f.w[name + ".weight"] = np.ones(n, np.float32)
        return F.layer_norm(x, (n,), bias=f.weight(name + ".bias", n), eps=eps)

    def attn(q, k, v):
        return ((q @ k.transpose(-1, -2)) / n**0.5).softmax(-1) @ v

    pixels = torch.randn(2, 3, 64, 64)
    prefix = "model.vision_tower.vision_model."
    emb = prefix + "embeddings."
    weight = f.weight(emb + "patch_embedding.weight", n, 3, 16, 16, gain=0.05)
    x = (
        F.conv2d(pixels, weight, f.weight(emb + "patch_embedding.bias", n), stride=16)
        .flatten(2)
        .transpose(1, 2)
    )
    f.p.targets[emb + "patch_embedding"].extend(x.unbind(0))
    x = x + f.weight(emb + "position_embedding.weight", side**2, n)
    layer = prefix + "encoder.layers.0."
    z = ln(x, layer + "layer_norm1")
    a = attn(*(linear(z, layer + "self_attn." + s + "_proj") for s in "qkv"))
    x = x + linear(a, layer + "self_attn.out_proj")
    ff = linear(ln(x, layer + "layer_norm2"), layer + "mlp.fc1", 111)
    x = x + linear(F.gelu(ff, approximate="tanh"), layer + "mlp.fc2")
    newline = f.weight("model.image_newline", hidden)
    outputs = []
    for offset in range(-1, 4):
        name = "model.layerwise_projectors.0." if offset < 0 else f"model.spatial_projectors.{offset}."
        norm = ln(x, name + "norm").reshape(2, side, side, n)
        if offset < 0:
            y = F.interpolate(norm.permute(0, 3, 1, 2), size=(2, 2), mode="area").permute(0, 2, 3, 1)
        else:
            y = norm[:, offset // 2 :: 2, offset % 2 :: 2]
        y = y.reshape(2, 4, n) + f.weight(name + "query", 1, 4, n)
        enc = norm.flatten(1, 2) + f.weight(name + "image_positions", 1, 16, n)
        y = ln(y, name + "qformer.layernorm", 1e-12)
        block = name + "qformer.encoder.layer.0."
        for mode in ("attention", "crossattention"):
            base = block + mode + "."
            src = y if mode == "attention" else enc
            a = attn(
                linear(y, base + "attention.query"),
                linear(src, base + "attention.key"),
                linear(src, base + "attention.value"),
            )
            y = ln(y + linear(a, base + "output.dense"), base + "output.LayerNorm", 1e-12)
        z = F.gelu(linear(y, block + "intermediate_query.dense", 192))
        y = ln(y + linear(z, block + "output_query.dense"), block + "output_query.LayerNorm", 1e-12)
        base, tile = linear(y, name + "out_linear", hidden).unbind(0)
        f.p.targets[name + "out_linear"].extend([base, tile])
        tiled = torch.cat([tile.reshape(2, 2, hidden), newline.expand(2, 1, hidden)], 1)
        outputs.append(torch.cat([base, tiled.flatten(0, 1)]))
    with f.p as p:
        vision(p, f.w, c, (1, 1), (64, 64))
    assert [layer for layer, _ in p.meta["vision"]] == [0, 12, 15, 18, 21]
    check(f, F.unfold(pixels, 16, stride=16).transpose(1, 2).reshape(-1, 768), torch.stack(outputs))
    assert mosaic(None, None, 12)[-1] is None
    assert mosaic((1, 2), (10, 10), 2)[4:] == [(1, 1), (2, 0), None, (1, 3), (2, 2), None]


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(204)
    for test in (granite_test, gemma_test):
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
