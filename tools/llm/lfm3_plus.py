# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build LiquidAI LFM3-1.7B graphs and scales for dx-open-runtime with `dxcc compile --plus`.

The runtime's LFM3 engine reads embed.bf16, host.f32 and layout.txt from a pack folder; this tool
writes the other two pieces, graphs/ (l00_operator_in.dxnn ... head17.dxnn, outputs padded to 64)
and scales.f32 (per graph: per-channel input scales, then ones for the outputs), so a pack is
those three host files next to our scales.f32.

Calibration inputs of every group are captured layer by layer with every earlier group already in
the device arithmetic (same emulation as qwen3_plus.py), on the Hugging Face model's own layers.

  build   --model SNAPSHOT --wiki-train FILE --wiki-test FILE --fixtures DIR --out DIR
  ids     write the WikiText and prompt sequences as ids files for `dx_open_llm --lfm3 --trace`
  score   KL and top-1 against FP32 for traced logits
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
import qwen3_plus as q  # noqa: E402  (Npu, Metrics, conv_model)

WIDTH, FFN, VOCAB, HEAD_SHARDS = 2048, 7680, 128000, 18
HEAD_ROWS = math.ceil(math.ceil(VOCAB / HEAD_SHARDS) / 64) * 64
PROMPTS = ["en_capital", "en_science", "ko_capital", "ko_science", "math_product", "math_fraction", "code_python", "code_sql"]


class Stop(Exception):
    pass


class Group:
    """Projections that read one NPU input."""

    def __init__(self, name, lins):
        self.name, self.lins = name, lins
        self.npu = None
        self.last, self.out, self.calls = None, None, 0
        self.active = True

    def weight(self):
        return torch.cat([lin.weight.detach().float() for lin in self.lins])


class Proj(nn.Module):
    """Stands in for one nn.Linear of a group; runs the whole group once per input."""

    def __init__(self, lin, group, offset):
        super().__init__()
        self.lin, self.group, self.offset, self.rows = lin, group, offset, lin.out_features

    def forward(self, x):
        g = self.group
        if g.npu is None or not g.active:
            return self.lin(x)
        if g.last is not x:
            g.last, g.out, g.calls = x, g.npu(x.reshape(-1, x.shape[-1])), 0
        y = g.out[:, self.offset:self.offset + self.rows].reshape(*x.shape[:-1], self.rows)
        g.calls += 1
        if g.calls == len(g.lins):
            g.last, g.out = None, None
        return y


def load(path):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True, trust_remote_code=True,
                                             attn_implementation="eager").eval()
    m.requires_grad_(False)
    if m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr():
        m.lm_head.weight = nn.Parameter(m.model.embed_tokens.weight.detach().clone(), requires_grad=False)
    return m


def wrap(m):
    """Groups in session order, with every projection replaced by a Proj."""
    groups = []
    for i, lay in enumerate(m.model.layers):
        if hasattr(lay, "self_attn"):
            a = lay.self_attn
            spec = [("operator_in", [a.q_proj, a.k_proj, a.v_proj, a.gate_proj]), ("operator_out", [a.o_proj])]
            parents = [(a, "q_proj"), (a, "k_proj"), (a, "v_proj"), (a, "gate_proj"), (a, "o_proj")]
        else:
            c = lay.conv
            spec = [("operator_in", [c.in_proj]), ("operator_out", [c.out_proj])]
            parents = [(c, "in_proj"), (c, "out_proj")]
        f = lay.feed_forward
        spec += [("gate_up", [f.w1, f.w3]), ("down", [f.w2])]
        parents += [(f, "w1"), (f, "w3"), (f, "w2")]
        owner = {id(getattr(p, n)): (p, n) for p, n in parents}
        for name, lins in spec:
            g = Group(f"l{i:02}_{name}", lins)
            off = 0
            for lin in lins:
                p, n = owner[id(lin)]
                setattr(p, n, Proj(lin, g, off))
                off += lin.out_features
            groups.append(g)
    head = Group("head", [m.lm_head])
    m.lm_head = Proj(m.lm_head, head, 0)
    groups.append(head)
    return groups


class Context:
    """What the model's forward computes once per batch before the layers."""

    def __init__(self, m, ids):
        inner = m.model
        mod = sys.modules[type(inner).__module__]
        self.hidden = inner.embed_tokens(ids)
        self.pos = torch.arange(ids.shape[1])[None]
        self.masks = mod.create_masks_by_layer_type(inner.config, self.hidden, None, None, self.pos)
        self.pe = {lt: inner.rotary_emb(self.hidden, position_ids=self.pos, layer_type=lt) for lt in inner.rotary_emb.layer_types}

    def layer(self, m, i, h):
        lt = m.model.config.layer_types[i]
        return m.model.layers[i](h, attention_mask=self.masks[lt], position_embeddings=self.pe.get(lt),
                                 position_ids=self.pos, past_key_values=None, seq_idx=None)


def capture(module, run):
    store = []

    def hook(mod, inp):
        store.append(inp[0].reshape(-1, inp[0].shape[-1]).detach())
        raise Stop

    h = module.register_forward_pre_hook(hook)
    for f in run:
        try:
            f()
        except Stop:
            pass
    h.remove()
    return torch.cat(store)


def compile_group(a, g, x, split=None):
    out = Path(a.out)
    tmp, graphs, scales, tensors = out / "tmp", out / "graphs", out / "scales", out / "tensors"
    for d in (tmp, graphs, scales, tensors):
        d.mkdir(parents=True, exist_ok=True)
    js, prefix = scales / f"{g.name}.json", tensors / g.name
    first = graphs / (f"{g.name}00.dxnn" if split else f"{g.name}.dxnn")
    if not (js.exists() and first.exists() and Path(f"{prefix}.B.f32").exists()):
        w = g.weight()
        if not split and w.shape[0] % 64:
            w = torch.cat([w, torch.zeros(64 - w.shape[0] % 64, w.shape[1])])
        q.conv_model(tmp / f"{g.name}.onnx", w)
        np.save(tmp / f"{g.name}.npy", x.numpy())
        cmd = [a.dxcc, "compile", str(tmp / f"{g.name}.onnx"), "--calib", str(tmp / f"{g.name}.npy"),
               "-o", str(graphs / f"{g.name}.dxnn"), "--plus", a.method, "--scales", str(js), "--tensors", str(prefix)]
        if split:
            cmd += ["--split", str(split)]
        t = time.time()
        import subprocess
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        for f in tmp.glob(f"{g.name}.*"):
            f.unlink()
        sc = json.loads(js.read_text())
        print(f"{g.name}: alpha={sc['alpha']:.1f} clip={sc['clip']:.2f} {time.time() - t:.1f}s", flush=True)
    g.npu = q.Npu(str(prefix), json.loads(js.read_text()))


def calibration(tok, a):
    ids = tok(Path(a.wiki_train).read_text(), return_tensors="pt").input_ids[0]
    return ids[1000:1000 + a.ncal * a.seqlen].view(a.ncal, a.seqlen)


def eval_sets(tok, a):
    ids = tok(Path(a.wiki_test).read_text(), return_tensors="pt").input_ids[0]
    wiki = {f"wiki_{i}": s for i, s in enumerate(ids[:8 * 512].view(8, 512))}
    prompts = {}
    for key in PROMPTS:
        lines = (Path(a.fixtures) / f"{key}.ids").read_text().splitlines()
        prompts[key] = torch.tensor([int(t) for t in (lines[0] + " " + lines[1]).split()])
    return {"wiki": wiki, "prompts": prompts}


@torch.no_grad()
def build(a):
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    m = load(a.model)
    groups = wrap(m)
    sets = eval_sets(tok, a) if a.layers is None else {}
    refs = {name: {k: m(s[None]).logits[0, :-1] for k, s in grp.items()} for name, grp in sets.items()}
    cal = calibration(tok, a)
    ctxs = [Context(m, cal[i:i + a.batch]) for i in range(0, cal.shape[0], a.batch)]
    hidden = [c.hidden for c in ctxs]
    t0 = time.time()
    by_name = {g.name: g for g in groups}
    for i in range(len(m.model.layers) if a.layers is None else a.layers):
        for kind in ("operator_in", "operator_out", "gate_up", "down"):
            g = by_name[f"l{i:02}_{kind}"]
            mod = next(p for p in m.modules() if isinstance(p, Proj) and p.group is g)
            x = capture(mod, [lambda c=c, h=h: c.layer(m, i, h) for c, h in zip(ctxs, hidden)])
            compile_group(a, g, x)
            del x
        hidden = [c.layer(m, i, h) for c, h in zip(ctxs, hidden)]
        print(f"layer {i} done at {time.time() - t0:.0f}s", flush=True)
    if a.layers is not None:
        return
    xf = torch.cat([m.model.embedding_norm(h).reshape(-1, WIDTH) for h in hidden])
    compile_group(a, by_name["head"], xf, split=HEAD_ROWS)
    write_scales(a, groups)
    res = {"method": a.method, "cal_sequences": a.ncal, "build_seconds": time.time() - t0}
    for name, grp in sets.items():
        mt = q.Metrics()
        for k, s in grp.items():
            mt.add(m(s[None]).logits[0, :-1], refs[name][k], s)
        res[name] = mt.result()
        print(name, json.dumps(res[name]), flush=True)
    (Path(a.out) / "emulated.json").write_text(json.dumps(res, indent=1))


def write_scales(a, groups):
    parts = []
    for g in groups:
        sc = json.loads((Path(a.out) / "scales" / f"{g.name}.json").read_text())
        rows = sum(lin.out_features for lin in g.lins)
        if g.name == "head":
            for start in range(0, rows, HEAD_ROWS):
                parts += [np.asarray(sc["in_scale"], "<f4"), np.ones(min(HEAD_ROWS, rows - start), "<f4")]
        else:
            parts += [np.asarray(sc["in_scale"], "<f4"), np.ones(rows, "<f4")]
    np.concatenate(parts).tofile(Path(a.out) / "scales.f32")


def write_ids(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for grp in eval_sets(tok, a).values():
        for stem, s in grp.items():
            v = s.tolist()
            (out / f"{stem}.ids").write_text(f"{v[0]}\n{' '.join(map(str, v[1:]))}\n")


@torch.no_grad()
def score(a):
    torch.set_num_threads(a.threads)
    m = load(a.model)
    res = {}
    for name in ("wiki", "prompts"):
        mt = q.Metrics()
        for f in sorted(Path(a.ids).glob("*.ids")):
            if f.stem.startswith("wiki") != (name == "wiki"):
                continue
            lines = f.read_text().split("\n")
            s = torch.tensor([int(lines[0])] + [int(t) for t in lines[1].split()])
            lg = torch.from_numpy(np.fromfile(Path(a.logits) / f"{f.stem}.logits.f32", "<f4")).reshape(len(s) - 1, -1)
            mt.add(lg, m(s[None]).logits[0, :-1], s)
        res[name] = mt.result()
        print(name, json.dumps(res[name]), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "ids", "score"])
    p.add_argument("--model", required=True)
    p.add_argument("--wiki-train")
    p.add_argument("--wiki-test")
    p.add_argument("--fixtures", help="prompt ids (<key>.ids: prompt line, continuation line)")
    p.add_argument("--out")
    p.add_argument("--dxcc", default="dxcc")
    p.add_argument("--method", default="plus")
    p.add_argument("--ncal", type=int, default=48)
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--layers", type=int, help="build only the first N layers (timing runs)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--ids")
    p.add_argument("--logits")
    p.add_argument("--json")
    a = p.parse_args()
    {"build": build, "ids": write_ids, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
