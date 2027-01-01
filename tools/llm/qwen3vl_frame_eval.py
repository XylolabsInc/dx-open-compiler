#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare FP32 image-conditioned text rows and score full-vocabulary simulator logits."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from device_core_qwen3vl_ref import (
    SafetensorsStore, compute_mrope_cos_sin, fp32_prefill, load_qwen3vl_text_config,
)
from qwen3vl_held_out import log_probs, summary
from qwen3vl_vision import text_axis_table


def prepare(args):
    import torch
    from tokenizers import Tokenizer
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    cfg = load_qwen3vl_text_config(args.model)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    start = tokenizer.encode("<|im_start|>user\n<|vision_start|>", add_special_tokens=False).ids
    end = tokenizer.encode("<|vision_end|>Describe this image.<|im_end|>\n<|im_start|>assistant\n",
                           add_special_tokens=False).ids
    image_token = tokenizer.token_to_id("<|image_pad|>")
    manifest = json.loads((args.vision / "vision.json").read_text())
    height = manifest["resized_height"] // 32
    width = manifest["width"] // 32
    tiles = height * width
    ids = [*start, *([image_token] * tiles), *end]
    cfg_hf = Qwen3VLConfig.from_pretrained(args.model, local_files_only=True)
    coords_hf, _ = Qwen3VLModel.get_rope_index(
        SimpleNamespace(config=cfg_hf), input_ids=torch.tensor([ids]),
        image_grid_thw=torch.tensor([[1, 2 * height, 2 * width]]),
    )
    base = len(start)
    after = base + max(height, width)
    coords = np.concatenate((
        np.broadcast_to(np.arange(base), (3, base)),
        np.stack((
            np.full(tiles, base),
            base + np.arange(tiles) // width,
            base + np.arange(tiles) % width,
        )),
        np.broadcast_to(np.arange(after, after + len(end)), (3, len(end))),
    ), axis=1)
    np.testing.assert_array_equal(coords, coords_hf[:, 0].numpy())
    rope = compute_mrope_cos_sin(coords, cfg.head_dim, cfg.rope_theta, cfg.mrope_section, cfg.mrope_interleaved)
    # Verify the exact table row selection used in the device schedule.
    axis_tables = text_axis_table(cfg, int(coords.max()) + 1)
    np.testing.assert_array_equal(axis_tables[coords, np.arange(3)[:, None]].sum(axis=0), rope)
    scored = [base + tiles - 1, base + tiles, len(ids) - 3, len(ids) - 2, len(ids) - 1]
    plan = [*start, image_token, *end]
    flags = [False] * base + [True] + [pos in scored for pos in range(base + tiles, len(ids))]
    if args.features is None:
        (args.vision / "image.plan").write_text(
            "".join(f"{token} {int(flag)}\n" for token, flag in zip(plan, flags, strict=True))
        )
        np.save(args.vision / "positions.text.npy", coords)
    features = np.fromfile(args.features or args.vision / "image.features.fp32", dtype="<f4").reshape(4, tiles, cfg.width)
    store = SafetensorsStore(args.model)
    prefix = store.find_prefix()
    hidden, _ = fp32_prefill(store, cfg, prefix, rope, ids, image=(base, features))
    head = store.get_f32(store.resolve_lm_head_key(prefix, cfg.tie_word_embeddings))
    (hidden[scored] @ head.T).astype("<f4").tofile(args.output or args.vision / "image.logits.fp32")
    if args.features is None:
        (args.vision / "image.score.json").write_text(json.dumps({
            "tokens": len(ids), "image_tokens": tiles, "positions": scored,
            "first_image_slot": base, "last_image_slot": base + tiles - 1, "first_text_position_after_image": after,
        }, indent=2) + "\n")
    print(f"{len(ids)} slots, {tiles} image tokens, {len(scored)} full-vocabulary FP32 predictions")


def score(args):
    cfg = load_qwen3vl_text_config(args.model)
    meta = json.loads((args.vision / "image.score.json").read_text())
    expected = np.fromfile(args.vision / "image.logits.fp32", dtype="<f4").reshape(-1, cfg.vocab)
    actual = np.fromfile(args.logits, dtype="<f4").reshape(-1, cfg.vocab)
    if expected.shape != actual.shape or len(expected) != len(meta["positions"]):
        raise ValueError("logit capture does not match the reference score rows")
    p, q = log_probs(expected), log_probs(actual)
    samples = [
        {"slot": pos, "fp32_top1": int(ref.argmax()), "sim_top1": int(obs.argmax()),
         "top1": bool(ref.argmax() == obs.argmax()), "kl_nats": float(np.dot(np.exp(ref), ref - obs))}
        for pos, ref, obs in zip(meta["positions"], p, q, strict=True)
    ]
    print(json.dumps({**meta, **summary(samples), "scored_slots": meta["positions"], "samples": samples}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("vision", type=Path)
    parser.add_argument("--features", type=Path, help="substitute these grids into the FP32 text reference")
    parser.add_argument("--output", type=Path, help="write substituted feature predictions here")
    parser.add_argument("--logits", type=Path, help="score this full-vocabulary logit capture")
    args = parser.parse_args()
    if args.features and not args.output:
        parser.error("--features requires a separate --output path")
    (score if args.logits else prepare)(args)
