# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Cross-repository tests with deterministic small, nonzero checkpoints."""

import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from bank import BIN
from export import embedding
from numeric import NumericProgram

RT = Path(os.environ["DXRT_BIN"])


class Fixture:
    def __init__(self, root, family, length, vocab):
        self.root = root
        self.family = family
        self.p = NumericProgram(root, family, length, vocab)
        self.w = {}

    def weight(self, key, *shape, gain=0.3):
        value = torch.randn(shape) * gain / (shape[-1] ** 0.5)
        self.w[key] = value.numpy()
        return value

    def run(self, x, *, hybrid=False, fail=False):
        if not fail and not hybrid:
            self.p.check_once(x)
        src, dst = self.root / "in", self.root / "out"
        if isinstance(x, list):
            src.write_text(" ".join(map(str, x)))
            args = [RT / "dx_open_llm", "--embed", "--ids", src]
        else:
            x.contiguous().numpy().tofile(src)
            args = [RT / "dx_open_encoder", "--input", src]
        args += ["--pack", self.root, "--output", dst, "--simulate", BIN / "dxcc-sim"]
        if hybrid:
            args.append("--hybrid")
        if fail:
            assert subprocess.run(args, capture_output=True).returncode != 0
            return
        subprocess.run(args, check=True)
        dtype = torch.int32 if self.family in ("granite-ctc", "nemotron") else torch.float32
        return torch.frombuffer(bytearray(dst.read_bytes()), dtype=dtype)


def text_test(root, gemma):
    family = "embeddinggemma2" if gemma else "qwen3"
    t, width, ff, heads, vocab = 3, 128, 256, 2, 192
    f = Fixture(root, family, t, vocab)
    layers = [(64, 2), (128, 1)] if gemma else [(128, 1)]
    c = dict(
        hidden_size=width,
        num_hidden_layers=len(layers),
        num_attention_heads=heads,
        num_key_value_heads=layers[0][1],
        head_dim=layers[0][0],
        rope_theta=1e6,
    )
    prefix = "language_model." if gemma else ""

    def param(name, *shape):
        return f.weight(prefix + name + ".weight", *shape)

    param("embed_tokens", vocab, width)
    if gemma:
        c.update(
            hidden_size_per_layer_input=64,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=1,
            per_layer_config={"01": {"num_key_value_heads": 1, "head_dim": 128}},
            rope_parameters={"sliding_attention": {"rope_theta": 1e4}, "full_attention": {"rope_theta": 1e6}},
        )
        param("ple.per_layer_model_projection", 128, width)
        param("embedding_projection", 192, width)
        f.w[prefix + "ple.per_layer_projection_norm.weight"] = np.ones(64)
    for i, (d, kv) in enumerate(layers):
        key = f"layers.{i}."
        for name, n, k in [
            ("self_attn.q_proj", heads * d, width),
            ("self_attn.o_proj", width, heads * d),
            ("self_attn.k_proj", kv * d, width),
            ("self_attn.v_proj", kv * d, width),
            ("mlp.gate_proj", ff, width),
            ("mlp.up_proj", ff, width),
            ("mlp.down_proj", width, ff),
        ]:
            param(key + name, n, k)
        for name in ("q", "k"):
            f.w[prefix + key + "self_attn." + name + "_norm.weight"] = np.full(d, 0.3)
        names = ["input_layernorm", "post_attention_layernorm"]
        if gemma:
            names += [
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "ple_block.post_per_layer_input_norm",
            ]
            param(key + "ple_block.per_layer_input_gate", 64, width)
            param(key + "ple_block.per_layer_projection", width, 64)
            f.w[prefix + key + "layer_scalar"] = np.array([0.87])
        for name in names:
            f.w[prefix + key + name + ".weight"] = np.ones(width)
    f.w[prefix + "norm.weight"] = np.ones(width)

    def ref(ids):
        def mat(name):
            return torch.from_numpy(f.w[prefix + name + ".weight"]).float()

        def norm(x):
            return F.rms_norm(x, (x.size(-1),), eps=1e-6)

        h = mat("embed_tokens")[ids] * (width**0.5 if gemma else 1.0)
        if gemma:
            cond = norm((h @ mat("ple.per_layer_model_projection").T / width**0.5).reshape(t, 2, 64))
        pos = torch.arange(t)
        for i, (d, kv) in enumerate(layers):
            key = f"layers.{i}."

            def proj(x, name):
                y = F.linear(x, mat(key + name))
                graph = prefix + key + name
                if (
                    name in ("self_attn.o_proj", "mlp.down_proj", "ple_block.per_layer_projection")
                    and graph not in f.p.targets
                ):
                    f.p.targets[graph].append(y)
                return y

            q, k, v = [proj(norm(h), "self_attn." + s + "_proj").view(t, -1, d) for s in "qkv"]
            theta = 1e4 if gemma and i == 0 else 1e6
            a = pos[:, None, None] / theta ** (torch.arange(d // 2) * 2 / d)

            def rotate(x):
                u, b = (norm(x) * 0.3).chunk(2, -1)
                return torch.cat([u * a.cos() - b * a.sin(), b * a.cos() + u * a.sin()], -1)

            q, k = rotate(q), rotate(k)
            if gemma:
                v = norm(v)
            k, v = [u.repeat_interleave(heads // kv, dim=1).transpose(0, 1) for u in (k, v)]
            score = q.transpose(0, 1) @ k.transpose(-1, -2)
            if not gemma:
                score = (score / d**0.5).masked_fill(pos[None, :] > pos[:, None], -torch.inf)
            elif i == 0:
                score = score.masked_fill((pos[None, :] - pos[:, None]).abs() > 1, -torch.inf)
            y = proj((score.softmax(-1) @ v).transpose(0, 1).reshape(t, -1), "self_attn.o_proj")
            h = h + (norm(y) if gemma else y)
            gate, up = [proj(norm(h), "mlp." + s + "_proj") for s in ("gate", "up")]
            g = F.gelu(gate, approximate="tanh") if gemma else F.silu(gate)
            y = proj(g * up, "mlp.down_proj")
            h = h + (norm(y) if gemma else y)
            if gemma:
                z = F.gelu(proj(h, "ple_block.per_layer_input_gate"), approximate="tanh")
                h = 0.87 * (h + norm(proj(z * cond[:, i], "ple_block.per_layer_projection")))
        if gemma:
            projected = F.linear(norm(h), mat("embedding_projection"))
            if prefix + "embedding_projection" not in f.p.targets:
                f.p.targets[prefix + "embedding_projection"].append(projected)
            y = projected.mean(0)
        else:
            y = norm(h[-1])
        return F.normalize(y, dim=0)

    samples = [[0, 2, 191], [7, 8, 6], [33, 33, 1]]
    refs = torch.stack([ref(ids) for ids in samples])
    with f.p as p:
        embedding(p, f.w, {"text_config": c} if gemma else c)
    subprocess.run([RT / "dx_open_llm", "--embed", "--pack", root, "--plan"], check=True)

    actual = torch.stack([f.run(ids) for ids in samples])
    cosine = F.cosine_similarity(actual, refs)
    print(
        f"{family} max_abs={(actual - refs).abs().max():.6g} min_cos={cosine.min():.7f} norms={actual.norm(dim=1)}"
    )
    assert cosine.min() > 0.99
    assert torch.equal((actual @ refs.T).argmax(1), torch.arange(len(refs)))
    torch.testing.assert_close(actual.norm(dim=1), torch.ones(3), atol=5e-4, rtol=0)
    assert F.cosine_similarity(f.run(samples[0], hybrid=True), actual[0], dim=0) > 0.999
    for bad in ([], [0, 1], [0, 1, vocab]):
        f.run(bad, fail=True)
    path = root / "encoder.json"
    m = json.loads(path.read_text())
    m["graphs"][0]["input"] += 64
    path.write_text(json.dumps(m))
    f.run(samples[0], fail=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    for gemma in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            text_test(Path(tmp), gemma)
