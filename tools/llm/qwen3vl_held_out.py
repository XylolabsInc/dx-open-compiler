#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare held-out FP32 references and score simulator logits over the full vocabulary."""

import argparse
import json
from pathlib import Path

import numpy as np

from device_core_qwen3vl_ref import (
    SafetensorsStore,
    build_and_verify_text_mrope_table,
    fp32_prefill,
    load_qwen3vl_text_config,
)


def positions(length):
    if length <= 64:
        return list(range(length))
    return sorted(set(range(0, length, 4)) | {length - 1})


def prepare(args):
    calibration = json.loads(args.calibration.read_text())
    held_out = json.loads(args.held_out.read_text())
    if calibration.keys() & held_out.keys() or (
        {tuple(ids) for ids in calibration.values()} & {tuple(ids) for ids in held_out.values()}
    ):
        raise ValueError("calibration and held-out sets overlap")
    cfg = load_qwen3vl_text_config(args.model)
    store = SafetensorsStore(args.model)
    prefix = store.find_prefix()
    rope, _ = build_and_verify_text_mrope_table(cfg, args.capacity)
    head = store.get_f32(store.resolve_lm_head_key(prefix, cfg.tie_word_embeddings))
    args.work.mkdir(parents=True, exist_ok=True)
    for name, ids in held_out.items():
        if not name.isascii() or not name.replace("_", "").isalnum():
            raise ValueError(f"invalid sequence name {name!r}")
        selected = positions(len(ids))
        (args.work / f"{name}.plan").write_text(
            "".join(f"{token} {int(i in selected)}\n" for i, token in enumerate(ids))
        )
        hidden, _ = fp32_prefill(store, cfg, prefix, rope, ids)
        logits = hidden[selected] @ head.T
        logits.astype("<f4", copy=False).tofile(args.work / f"{name}.fp32")
        print(f"{name}: {len(ids)} causal positions, {len(selected)} scored", flush=True)


def log_probs(logits):
    if not np.all(np.isfinite(logits)):
        raise ValueError("non-finite logits")
    shifted = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def summary(samples):
    kl = [sample["kl_nats"] for sample in samples]
    return {
        "positions": len(samples),
        "top1_matches": sum(sample["top1"] for sample in samples),
        "top1_fraction": sum(sample["top1"] for sample in samples) / len(samples),
        "mean_kl_nats": float(np.mean(kl)),
        "p95_kl_nats": float(np.percentile(kl, 95)),
        "max_kl_nats": max(kl),
    }


def score(args):
    held_out = json.loads(args.held_out.read_text())
    cfg = load_qwen3vl_text_config(args.model)
    sequences = {}
    all_samples = []
    for name, ids in held_out.items():
        selected = positions(len(ids))
        shape = (len(selected), cfg.vocab)
        expected_bytes = 4 * shape[0] * shape[1]
        paths = [args.work / f"{name}.{suffix}" for suffix in ("fp32", "sim")]
        if any(path.stat().st_size != expected_bytes for path in paths):
            raise ValueError(f"{name}: incomplete score data")
        ref, actual = [np.memmap(path, mode="r", dtype="<f4", shape=shape) for path in paths]
        samples = []
        for i in range(0, len(selected), 8):
            ref_lp = log_probs(ref[i:i + 8])
            actual_lp = log_probs(actual[i:i + 8])
            kl = np.sum(np.exp(ref_lp) * (ref_lp - actual_lp), axis=-1)
            correct = ref_lp.argmax(axis=-1) == actual_lp.argmax(axis=-1)
            for pos, divergence, match in zip(selected[i:i + 8], kl, correct, strict=True):
                samples.append({"context": pos + 1, "kl_nats": float(divergence), "top1": bool(match)})
        sequences[name] = {"length": len(ids), **summary(samples), "samples": samples}
        all_samples.extend(samples)
    buckets = {}
    for start, end in ((1, 16), (17, 64), (65, 128), (129, 192), (193, 255), (256, 256)):
        group = [sample for sample in all_samples if start <= sample["context"] <= end]
        if group:
            buckets[f"{start}-{end}"] = summary(group)
    data = {"aggregate": summary(all_samples), "context_buckets": buckets, "sequences": sequences}
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"aggregate": data["aggregate"], "context_buckets": buckets}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    for name, execute in (("prepare", prepare), ("score", score)):
        cmd = subcommands.add_parser(name)
        cmd.add_argument("model", type=Path)
        cmd.add_argument("held_out", type=Path)
        cmd.add_argument("work", type=Path)
        cmd.set_defaults(execute=execute)
        if name == "prepare":
            cmd.add_argument("--calibration", required=True, type=Path)
            cmd.add_argument("--capacity", type=int, default=256)
        else:
            cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.execute(args)


if __name__ == "__main__":
    main()
