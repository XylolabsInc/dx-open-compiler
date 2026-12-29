# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Routed SwiGLU experts of a MoE layer as one DX-M1 graph and a table of expert weights.

Every routed expert of a layer (and the shared expert, which has the same shape) is quantized per
output row onto one width's grid with the layer's common input step, product headroom and SiLU
table. `dxcc expert-table` then checks that all of them compile to the same command stream, writes
that one graph, and lays the WEIGHT sections out at a fixed stride. A token runs its top-k experts
and the shared expert as calls of the one graph with the WEIGHT base moved to each expert's
section; the host combines the outputs with the router weights.

    moe_experts.py prep  --ckpt DIR --layer L --out DIR [--bits 4] [--gptq] [--dxcc BIN]
    moe_experts.py check --ckpt DIR --layer L --dir DIR --sim BIN [--json FILE]
    moe_experts.py slots --ckpt DIR --layer L --dir DIR --dxcc BIN --slots-check BIN [--slots 3] [--random N]

The router follows the checkpoint's own code for sigmoid-scored, group-limited top-k routing
(Ling 3.0 / bailing_hybrid): sigmoid scores, the expert bias added for selection only, the best
`topk_group` of `n_group` groups by the sum of their top two scores, top-k, the selected raw scores
renormalized and scaled by `routed_scaling_factor`.

Inputs are token embeddings through the layer's post-attention RMSNorm: a calibration text in
prep and a different test text in check. check reports the simulated layer output against FP32
math on the checkpoint weights, against FP32 math on the same quantized weights, and against the
Python model of the graph (ffn2.emulate).

slots runs every test token's experts (its top-k, then the shared expert) as calls of one
`dxcc expert-slots` graph of `--slots` slots, the last call of a token padded with the shared
expert, plus `--random` calls of random table entries. `expert_slots_check` (an example of the
dxcc crate) patches each call's entries into the slots and compares every slot with the table's
own graph rebound to that entry, bit for bit.

Tokenizing calibration text needs the Python package tokenizers<1: 1.0.0 has no Tokenizer.encode.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffn2  # noqa: E402

CALIB_TEXT = (
    "The library opens at nine in the morning and closes at eight in the evening. Visitors can borrow up to "
    "ten books at a time, renew them online, and reserve rooms for group study. def fibonacci(n):\n    a, b = 0, 1\n"
    "    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    "서울의 겨울은 춥고 건조하며, 봄에는 미세먼지가 자주 발생한다. 지하철은 새벽 다섯 시 반부터 운행한다. "
    "The derivative of x squared is two x, and the integral of one over x is the natural logarithm of x. "
    "<|role_start|>user<|role_end|>Can you explain how photosynthesis works in simple terms? "
    "Plants use sunlight, water and carbon dioxide to make glucose and release oxygen."
)
TEST_TEXT = "A robot in the reading room helps visitors find books on quantum mechanics and cooking."


class Ckpt:
    """Lazy tensor access to a safetensors checkpoint directory."""

    def __init__(self, path, embed="model.word_embeddings.weight"):
        from safetensors import safe_open
        self.path, self.embed = Path(path), embed
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self._open, self._handles = safe_open, {}

    def get(self, name):
        import torch
        f = self.map[name]
        if f not in self._handles:
            self._handles[f] = self._open(str(self.path / f), framework="pt")
        return self._handles[f].get_tensor(name).to(torch.float32).numpy()

    def tokens(self, text):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        if hasattr(tok, "compile"):  # tokenizers 1.0 encodes only after compile()
            tok = tok.compile()
        return tok.encode(text).ids

    def layer_input(self, layer, text):
        """Embeddings of the text's tokens through the layer's post-attention RMSNorm."""
        ids = self.tokens(text)
        emb = self.get(self.embed)[ids].astype(np.float64)
        w = self.get(f"model.layers.{layer}.post_attention_layernorm.weight").astype(np.float64)
        eps = self.cfg.get("rms_norm_eps", 1e-6)
        x = emb / np.sqrt((emb ** 2).mean(1, keepdims=True) + eps) * w
        return np.asarray(ids), x.astype(np.float32)

    def expert(self, layer, e):
        """(W13 [2F, D] gate rows then up rows, W2 [D, F]) of routed expert e, or the shared expert."""
        p = f"model.layers.{layer}.mlp." + ("shared_experts" if e == "shared" else f"experts.{e}")
        w13 = np.concatenate([self.get(f"{p}.gate_proj.weight"), self.get(f"{p}.up_proj.weight")])
        return w13, self.get(f"{p}.down_proj.weight")


def route(x, wg, bias, cfg):
    """Selected experts [T, k] and their weights [T, k], as the checkpoint's gate computes them."""
    logits = x.astype(np.float32) @ wg.astype(np.float32).T
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    sel = scores + bias[None, :]
    t, n = sel.shape
    g, k, kg = cfg["n_group"], cfg["num_experts_per_tok"], cfg["topk_group"]
    group = np.sort(sel.reshape(t, g, n // g), axis=-1)[..., -2:].sum(-1)
    keep = np.argsort(-group, axis=1, kind="stable")[:, :kg]
    mask = np.zeros((t, g), bool)
    np.put_along_axis(mask, keep, True, axis=1)
    masked = np.where(np.repeat(mask, n // g, axis=1), sel, -np.inf)
    idx = np.argsort(-masked, axis=1, kind="stable")[:, :k]
    raw = np.take_along_axis(scores, idx, axis=1)
    w = raw / (raw.sum(1, keepdims=True) + 1e-20) * cfg["routed_scaling_factor"]
    return idx, w


def quant_rows(w, x, b, gptq):
    """Codes on the b-bit grid and per-row steps; GPTQ or a clipped round to nearest."""
    import wq
    return wq.quant(w, x, b, rtn=not gptq)


def names(cfg):
    return [f"e{e:03d}" for e in range(cfg["num_experts"])] + ["shared"]


def cmd_prep(a):
    ck = Ckpt(a.ckpt, a.embed)
    cfg = ck.cfg
    _, x = ck.layer_input(a.layer, CALIB_TEXT)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    range_x = float(np.abs(x).max()) * a.hr
    inv_x = float(ffn2.r15(np.float32(127.0 / range_x))[0])
    table, err = ffn2.fit_silu()  # one table for every expert, so the command streams agree
    ids = list(range(cfg["num_experts"])) + ["shared"]
    for e, name in zip(ids, names(cfg)):
        w13, w2 = ck.expert(a.layer, e)
        f = w13.shape[0] // 2
        q13, sw13 = quant_rows(w13, x, a.bits, a.gptq)
        gu = x.astype(np.float64) @ (q13.astype(np.float64) * sw13[:, None]).T
        p = ffn2.silu(gu[:, :f]) * gu[:, f:]
        range_p = max(float(np.abs(p).max()) * a.hr, 1e-6)
        inv_p = float(ffn2.r15(np.float32(127.0 / range_p))[0])
        q2, sw2 = quant_rows(w2, p, a.bits, a.gptq)
        s13 = sw13.astype(np.float64) / inv_x
        s13[f:] *= inv_p
        d = out / name
        d.mkdir(exist_ok=True)
        np.save(d / "q13.npy", q13)
        np.save(d / "s13.npy", s13.astype(np.float32))
        np.save(d / "q2.npy", q2)
        np.save(d / "s2.npy", (sw2 / inv_p).astype(np.float32))
        np.save(d / "silu.npy", table)
        (d / "ffn2.json").write_text(json.dumps({"k": a.k, "inv_x": inv_x, "inv_p": inv_p, "d": int(w13.shape[1]),
                                                 "f": int(f), "wbits": [a.bits, a.bits]}, indent=1))
    meta = {"layer": a.layer, "bits": a.bits, "quant": "gptq" if a.gptq else "rtn", "inv_x": inv_x, "range_x": range_x,
            "hr": a.hr, "k": a.k, "silu_max_error": err, "calibration_tokens": int(len(x)), "experts": names(cfg)}
    (out / "moe.json").write_text(json.dumps(meta, indent=1))
    if a.dxcc:
        cmd = [a.dxcc, "expert-table", *[str(out / n) for n in names(cfg)], "-o", str(out / "experts.dxnn"),
               "--table", str(out / "table.bin"), "--index", str(out / "index.json"), "--bits", str(a.bits)]
        print(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip())
    print(json.dumps({k: meta[k] for k in ("layer", "bits", "quant", "inv_x", "calibration_tokens")}))


def stats(y, ref):
    y, ref = y.astype(np.float64), ref.astype(np.float64)
    cos = (y * ref).sum(1) / np.maximum(np.linalg.norm(y, axis=1) * np.linalg.norm(ref, axis=1), 1e-30)
    rel = np.linalg.norm(y - ref, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-30)
    return {"cos_mean": float(cos.mean()), "cos_min": float(cos.min()), "rel_l2_mean": float(rel.mean()),
            "rel_l2_max": float(rel.max()), "max_abs": float(np.abs(y - ref).max())}


def cmd_check(a):
    ck = Ckpt(a.ckpt, a.embed)
    cfg = ck.cfg
    d = Path(a.dir)
    meta = json.loads((d / "moe.json").read_text())
    index = json.loads((d / "index.json").read_text())
    offset = {Path(e["source"]).name: e["offset"] for e in index["experts"]}
    ids, x = ck.layer_input(a.layer, a.text)
    p = f"model.layers.{a.layer}.mlp.gate"
    idx, w = route(x, ck.get(f"{p}.weight"), ck.get(f"{p}.expert_bias"), cfg)
    t, dim = x.shape
    calls = {"shared": list(range(t))}
    for i in range(t):
        for e in idx[i]:
            calls.setdefault(f"e{e:03d}", []).append(i)
    y_ref, y_q, y_emu, y_sim = (np.zeros((t, dim)) for _ in range(4))
    tmp = Path(tempfile.mkdtemp())
    for name, rows in calls.items():
        P = ffn2.load_dir(d / name)
        e = "shared" if name == "shared" else int(name[1:])
        w13, w2 = ck.expert(a.layer, e)
        f = w13.shape[0] // 2
        sw13 = P["s13"].astype(np.float64) * P["inv_x"]
        sw13[f:] /= P["inv_p"]
        w13q, w2q = P["q13"] * sw13[:, None], P["q2"] * (P["s2"].astype(np.float64) * P["inv_p"])[:, None]
        xr = x[rows]
        frames = ffn2.split_host(xr, P["inv_x"], P["k"])  # the graph's [1, 2D] host-split input
        frames.astype("<f4").tofile(tmp / "x")
        subprocess.run([a.sim, "run", str(d / "experts.dxnn"), str(tmp / "x"), str(tmp / "y"), "--frames", str(len(rows)),
                        "--weights", str(d / "table.bin"), "--weights-offset", str(offset[name])], check=True)
        ys = np.fromfile(tmp / "y", "<f4").reshape(len(rows), -1)[:, :dim]
        parts = (ffn2.ffn_fp32(xr, w13, w2), ffn2.ffn_fp32(xr, w13q, w2q), ffn2.emulate(xr, P), ys)
        for j, i in enumerate(rows):
            g = 1.0 if name == "shared" else float(w[i][list(idx[i]).index(e)])
            for acc, part in zip((y_ref, y_q, y_emu, y_sim), parts):
                acc[i] += g * part[j]
    res = {"layer": a.layer, "bits": meta["bits"], "quant": meta["quant"], "inputs": a.embed, "tokens": int(t), "token_ids": ids.tolist(),
           "experts": idx.tolist(), "weights": np.round(w, 5).tolist(), "sim_calls": len(calls),
           "distinct_experts": len(calls) - 1, "graph_commands": index["commands"], "table_stride": index["stride"],
           "sim_vs_fp32": stats(y_sim, y_ref), "sim_vs_same_quant_fp32": stats(y_sim, y_q),
           "same_quant_fp32_vs_fp32": stats(y_q, y_ref), "sim_vs_emulated": stats(y_sim, y_emu)}
    print(json.dumps({k: v for k, v in res.items() if k not in ("experts", "weights", "token_ids")}, indent=1))
    print("experts per token:", res["experts"])
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def cmd_slots(a):
    ck = Ckpt(a.ckpt, a.embed)
    cfg = ck.cfg
    d = Path(a.dir)
    meta = json.loads((d / "moe.json").read_text())
    _, x = ck.layer_input(a.layer, a.text)
    p = f"model.layers.{a.layer}.mlp.gate"
    idx, _ = route(x, ck.get(f"{p}.weight"), ck.get(f"{p}.expert_bias"), cfg)
    shared = len(names(cfg)) - 1
    P = ffn2.load_dir(d / "shared")  # every expert of the table has the same inv_x and k
    tmp = Path(tempfile.mkdtemp())
    ffn2.split_host(x, P["inv_x"], P["k"]).astype("<f4").tofile(tmp / "x")
    calls = []
    for i, row in enumerate(idx):
        ids = [int(e) for e in row] + [shared]
        ids += [shared] * (-len(ids) % a.slots)
        calls += [{"frame": i, "kind": "routed", "experts": ids[j:j + a.slots]} for j in range(0, len(ids), a.slots)]
    rng = np.random.default_rng(0)
    calls += [{"frame": int(rng.integers(len(x))), "kind": "random", "experts": rng.integers(0, shared + 1, a.slots).tolist()}
              for _ in range(a.random)]
    (tmp / "calls.json").write_text(json.dumps(calls))
    graph = tmp / "slots.dxnn"
    built = subprocess.run([a.dxcc, "expert-slots", str(d / names(cfg)[0]), "--index", str(d / "index.json"), "--table",
                            str(d / "table.bin"), "--experts", ",".join(map(str, calls[0]["experts"])), "-o", str(graph),
                            "--bits", str(meta["bits"])], check=True, capture_output=True, text=True).stdout.strip()
    print(built)
    out = subprocess.run([a.slots_check, str(graph), str(d / "index.json"), str(d / "table.bin"), str(tmp / "x"),
                          str(tmp / "calls.json")], capture_output=True, text=True)
    shutil.rmtree(tmp)
    sys.stderr.write(out.stderr)
    res = {"layer": a.layer, "bits": meta["bits"], "tokens": int(len(x)), "routed_calls": len(calls) - a.random,
           "random_calls": a.random, "build": built, **(json.loads(out.stdout) if out.stdout.strip() else {})}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({**res, "call_experts": calls}, indent=1))
    sys.exit(out.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "check", "slots"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out")
    ap.add_argument("--dir")
    ap.add_argument("--bits", type=int, default=4, choices=[2, 4, 6, 8])
    ap.add_argument("--gptq", action="store_true", help="GPTQ rows instead of a clipped round to nearest")
    ap.add_argument("--hr", type=float, default=2.0, help="headroom over the calibration maximum")
    ap.add_argument("--k", type=float, default=256.0, help="plane ratio")
    ap.add_argument("--dxcc", help="dxcc binary: also build the graph and the table")
    ap.add_argument("--sim", help="dxcc-sim binary")
    ap.add_argument("--text", default=TEST_TEXT, help="check: the test text")
    ap.add_argument("--embed", default="model.word_embeddings.weight", help="token vectors for the inputs")
    ap.add_argument("--slots", type=int, default=3, help="slots: experts per call")
    ap.add_argument("--random", type=int, default=0, help="slots: calls of random table entries")
    ap.add_argument("--slots-check", help="slots: the expert_slots_check binary")
    ap.add_argument("--json")
    a = ap.parse_args()
    {"prep": cmd_prep, "check": cmd_check, "slots": cmd_slots}[a.cmd](a)


if __name__ == "__main__":
    main()
