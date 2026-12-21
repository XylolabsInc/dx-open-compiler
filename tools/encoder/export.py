# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compile a length-specialized encoder from a local Transformers checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np

from program import Program, norm, residual, replace, rotary
from speech import speech
from vision import vision


class Checkpoint:
    def __init__(self, root):
        from safetensors import safe_open

        self.files = {}
        for path in sorted(root.glob("model*.safetensors")):
            file = safe_open(path, framework="pt", device="cpu")
            for key in file.keys():
                if key in self.files:
                    raise ValueError(f"duplicate checkpoint tensor {key}")
                self.files[key] = file

    def __getitem__(self, key):
        return self.files[key].get_tensor(key).float().numpy()


def project(p, w, key, xs, bits=8):
    return p.project(key, xs, w[key + ".weight"], bits=bits)


def embedding(p, w, config):
    gemma = p.meta["family"] == "embeddinggemma2"
    c = config["text_config"] if gemma else config
    width, layers = c["hidden_size"], c["num_hidden_layers"]
    heads = c["num_attention_heads"]
    length = p.meta["length"]
    bits = 8 if gemma else 6
    prefix = "language_model." if gemma else ""
    h = p.lookup(w[prefix + "embed_tokens.weight"], range(1, length + 1), width**0.5 if gemma else 1.0)
    if gemma:
        # Projection-only PLE, no second vocabulary table. The scalar
        # multiplier is constant, so fold it before weight quantization.
        name = prefix + "ple.per_layer_model_projection"
        ple = p.project(name, h, w[name + ".weight"] * width**-0.5)
        ple_dim = c["hidden_size_per_layer_input"]
    pos = np.arange(length)
    for i in range(layers):
        key = prefix + f"layers.{i}."
        attn = key + "self_attn."
        override = c.get("per_layer_config", {}).get(f"{i:02}", {})
        d = override.get("head_dim", c["head_dim"])
        kv = override.get("num_key_value_heads", c["num_key_value_heads"])
        if gemma:
            kind = c["layer_types"][i]
            theta = c["rope_parameters"][kind]["rope_theta"]
            window = c["sliding_window"] if kind == "sliding_attention" else length
            allowed = np.abs(pos[:, None] - pos) <= window
        else:
            theta = c["rope_theta"]
            allowed = pos[:, None] >= pos
        angles = rotary(pos[:, None], d, theta)
        with p.scratch():
            x = norm(p, h, w[key + "input_layernorm.weight"])
            q, k, v = [project(p, w, attn + name + "_proj", x, bits) for name in "qkv"]
            q = p.heads(q, d, w[attn + "q_norm.weight"], angles)
            k = p.heads(k, d, w[attn + "k_norm.weight"], angles)
            if gemma:
                v = p.heads(v, d, np.ones(d))
            a = p.attention(q, k, v, heads, kv, 1.0 if gemma else d**-0.5, np.where(allowed, 0.0, -1e6))
            o = project(p, w, attn + "o_proj", a, bits)
            if gemma:
                o = norm(p, o, w[key + "post_attention_layernorm.weight"])
            x = residual(p, h, o)
            ff_norm = "pre_feedforward_layernorm" if gemma else "post_attention_layernorm"
            z = norm(p, x, w[key + ff_norm + ".weight"])
            gate, up = [project(p, w, key + "mlp." + name + "_proj", z, bits) for name in ("gate", "up")]
            prod = [p.op("geglu" if gemma else "swiglu", g, u) for g, u in zip(gate, up, strict=True)]
            y = project(p, w, key + "mlp.down_proj", prod, bits)
            if gemma:
                y = norm(p, y, w[key + "post_feedforward_layernorm.weight"])
            x = residual(p, x, y)
            if gemma:
                name = key + "ple_block."
                gates = project(p, w, name + "per_layer_input_gate", x)
                cond = norm(
                    p,
                    [a.part(i * ple_dim, ple_dim) for a in ple],
                    w[prefix + "ple.per_layer_projection_norm.weight"],
                )
                mix = [p.op("geglu", g, cnd) for g, cnd in zip(gates, cond, strict=True)]
                y = project(p, w, name + "per_layer_projection", mix)
                y = norm(p, y, w[name + "post_per_layer_input_norm.weight"])
                x = [p.mul(row, w[key + "layer_scalar"].item()) for row in residual(p, x, y)]
            replace(p, h, x)
    z = norm(p, h if gemma else h[-1:], w[prefix + "norm.weight"])
    p.terminal(p.mean(project(p, w, prefix + "embedding_projection", z)) if gemma else z[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "family",
        choices=["qwen3", "embeddinggemma2", "granite-ctc", "nemotron", "granite-vision", "gemma4-vision"],
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--grid",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        help="Granite tile grid after the base view, or Gemma patch grid",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        help="Original Granite image size for unpadding",
    )
    args = parser.parse_args()
    c = json.loads((args.model / "config.json").read_text())
    if args.family.endswith("-vision"):
        v = c["vision_config"]
        if (v["hidden_size"], v["num_hidden_layers"], v["patch_size"]) != {
            "granite-vision": (1152, 27, 16),
            "gemma4-vision": (768, 16, 16),
        }[args.family]:
            parser.error("unexpected vision checkpoint dimensions")
        if not 1 <= args.length <= (6336 if args.family == "granite-vision" else 4096):
            parser.error("invalid patch count")
        args.output.mkdir(parents=True)
        with Program(args.output, args.family, args.length) as p:
            vision(p, Checkpoint(args.model), c, args.grid, args.image_size)
        return
    if args.grid or args.image_size:
        parser.error("grid and image size are for vision only")
    if not 1 <= args.length <= 4096:
        parser.error("length must be in 1..4096")
    text = c.get("text_config", c.get("encoder_config", c))
    if (text["hidden_size"], text["num_hidden_layers"]) != {
        "granite-ctc": (1024, 16),
        "nemotron": (1024, 24),
        "qwen3": (2560, 36),
        "embeddinggemma2": (512, 24),
    }[args.family]:
        parser.error("unexpected checkpoint dimensions")
    args.output.mkdir(parents=True)
    with Program(args.output, args.family, args.length, c.get("vocab_size", text.get("vocab_size"))) as p:
        method = speech if args.family in ("granite-ctc", "nemotron") else embedding
        method(p, Checkpoint(args.model), c)


if __name__ == "__main__":
    main()
