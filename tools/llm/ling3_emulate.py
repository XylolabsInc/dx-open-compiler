#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A Ling-3.0 pack of ling3_plus.py in host arithmetic, bit for bit what its graphs return.

  serve  ling3_emulate.py serve --out PACK --ckpt DIR --socket PATH [--workers N]
         Answers dxcc-sim's `run GRAPH IN OUT --frames 1 [--weights T --weights-offset N]` on a Unix
         socket, one tab-separated line a call. dx-open-runtime takes the socket for its simulator
         (`dx_open_llm --ling3-sim PACK --sim PATH`), so its whole decoder runs on long prompts in
         minutes; dxcc-sim starts a process and walks the weights for every call.
  check  ling3_emulate.py check --out PACK --ckpt DIR --seqs FILE.json [--trace DIR] [--report FILE]
         Compares a runner with the builder's own model (ling3_plus.py's mixers, router and row
         layouts, none of the runner's code). FILE.json is
         [{"id": "...", "ids": [prompt and generated tokens], "n_prompt": N}, ...].
         With --trace, a `dx_open_llm --trace` folder of the one sequence in FILE.json, it checks each
         host step on its own: the builder's mixers, router and sums take the graph outputs the runner
         recorded, and what they give must be what the runner sent the next graph (every call, both
         input planes), with the same experts and the same tokens. `first` names the first step that
         is wrong; later ones may only follow from it.
         Without --trace the two run apart. They round differently in FP32, one INT8 code that flips
         grows over the layers, and near ties can go either way: a sequence with a differing token is
         inconclusive, not passed. Exit status: 0 passed, 1 wrong, 3 inconclusive.
  replay ling3_emulate.py replay --out PACK --ckpt DIR --trace DIR
         Every call of a trace recorded on the device must come out bit for bit.

Needs the pack's build folders (`ffn/`, `tensors/`, `scales/`, `pack/embed.f32`), not only its graphs.
Memory: about 10 GB for Ling-3.0-tiny.
"""

import argparse
import json
import os
import re
import signal
import socketserver
import stat
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffn2  # noqa: E402
import ling3_plus as L  # noqa: E402
from ling3_plus import r24, t24  # noqa: E402

EDGE = 1e-3  # of an INT8 step: how far FP32 rounding moves a plane off its grid
FAR = 1e-4  # a relative difference after one host step that FP32 rounding does not explain


class Codes:
    """INT8 weight codes; products are exact in FP32 while no partial sum can reach 2^24."""

    def __init__(self, q, keep=False):
        self.w = torch.from_numpy(np.ascontiguousarray(q).astype(np.int8))
        self.dtype = torch.float32 if 128 * self.w.abs().double().sum(1).max() < 2 ** 24 else torch.float64
        if keep:
            self.w = self.w.to(self.dtype)

    def linear(self, q_in, s, b):
        """ling3_plus.linear_once with these codes."""
        acc = torch.from_numpy(np.ascontiguousarray(q_in)).to(self.dtype) @ self.w.to(self.dtype).t()
        y = r24(t24(s)[None] * r24(acc.double().numpy()))
        return y if b is None else r24(y + t24(b)[None])


class Plus:
    """A `dxcc compile --plus` graph, rows `rows` of its projection."""

    def __init__(self, npu, rows):
        self.inv, self.off, self.scale = npu.inv.double().numpy(), npu.off.double().numpy(), npu.in_scale
        self.q, self.s, self.b = Codes(npu.q[rows].numpy(), keep=True), npu.S[rows].numpy(), npu.B[rows].numpy()

    def encode(self, x):
        """Host rows to (the graph's input, the gain its output takes)."""
        xs = x.float() * self.scale
        gain = xs.abs().amax(1, keepdim=True).clamp_min(1e-8)
        return xs * (1.0 / gain), gain

    def run(self, xn):
        t = r24(r24(t24(xn.numpy()) * self.inv) + self.off)
        return torch.from_numpy(self.q.linear(np.clip(np.rint(t), -128, 127), self.s, self.b).astype(np.float32))


class Ffn:
    """A two-plane SwiGLU graph, as ling3_plus.ffn_once."""

    def __init__(self, d):
        p = ffn2.load_dir(d)
        if p.get("device_split") or int(p.get("down_split", 1) or 1) != 1:
            raise SystemExit(f"{d}: only host-split blocks with one down slice are supported")
        self.inv, self.k, self.silu = np.float32(p["inv_x"]), np.float32(p["k"]), np.asarray(p["silu"], np.float64)
        self.up, self.down = Codes(p["q13"]), Codes(p["q2"])
        self.s13, self.b13, self.s2, self.b2 = p["s13"], p.get("b13"), p["s2"], p.get("b2")

    def encode(self, x):
        return torch.from_numpy(ffn2.split_host(x.numpy(), self.inv, self.k)), 1.0

    def run(self, xn):
        k, d = float(self.k), xn.shape[1] // 2
        q = np.clip(np.rint(r24(t24(xn.numpy()) * float(self.inv))), -128, 127)
        hi, lo = (self.up.linear(v, self.s13, self.b13) for v in (q[:, :d], q[:, d:]))
        g, u = np.split(r24(hi + r24(lo / k)), 2, 1)
        seg = np.searchsorted(self.silu[:15], g, side="right")
        p = r24(r24(r24(self.silu[15:31][seg] * g) + self.silu[31:47][seg]) * u)
        ph = np.clip(np.rint(p), -128, 127)
        pl = np.clip(np.rint(r24(k * r24(p - ph))), -128, 127)
        hi, lo = (self.down.linear(v, self.s2, self.b2) for v in (ph, pl))
        return torch.from_numpy(r24(hi + r24(lo / k)).astype(np.float32))


def full(op, x):
    xn, gain = op.encode(x)
    return op.run(xn) * gain


def as_list(v):
    return v if isinstance(v, list) else [v]


class Pack:
    def __init__(self, out, ckpt):
        self.out, self.ck = Path(out), L.Ckpt(ckpt)
        self.cfg = self.ck.cfg
        self.ling = json.loads((self.out / "ling3.json").read_text())
        man = json.loads((self.out / "manifest.json").read_text())["graphs"]
        self.graphs, self.experts, self.offsets = {}, {}, {}
        for name, g in man.items():
            if name.endswith("_experts"):
                continue
            if "shards" not in g:
                self.graphs[g["files"][0]] = Ffn(self.out / "ffn" / name)
                continue
            for prefix in dict.fromkeys(s["tensors"] for s in g["shards"]):
                group = [s for s in g["shards"] if s["tensors"] == prefix]
                npu = L.Npu(str(self.out / prefix), json.loads((self.out / group[0]["scales"]).read_text()))
                for j, s in enumerate(group):  # several graphs of one tensor hold SHARD rows each, in order
                    rows = slice(None) if len(group) == 1 else slice(j * L.SHARD, (j + 1) * L.SHARD)
                    self.graphs[s["graph"]] = Plus(npu, rows)
        names = [n for n in man if n.endswith("_experts")]

        def layer(name):
            index = json.loads((self.out / "graphs" / name / "index.json").read_text())["experts"]
            of = {e["offset"]: Path(e["source"]).name for e in index}
            return name, of, {e: Ffn(self.out / "ffn" / name / e) for e in of.values()}

        with ThreadPoolExecutor(8) as ex:
            for name, of, ops in ex.map(layer, names):
                self.offsets[name], self.experts[name] = of, ops
        # the runner's graph numbers (dx-open-runtime ling3::device), slot graphs left out
        self.order = []
        for lay in self.ling["layers"]:
            for k in ("kda_in", "mla_a", "mla_q", "out", "dense", "shared"):
                self.order += [g["graph"] for g in as_list(lay.get(k, []))]
            if "experts" in lay:
                self.order.append(lay["experts"]["graph"])
        self.order += [g["graph"] for g in self.ling["head"]]

    def expert(self, graph, offset):
        return self.offsets[Path(graph).parent.name][offset]

    def op(self, graph, offset=None):
        return self.graphs[graph] if offset is None else self.experts[Path(graph).parent.name][self.expert(graph, offset)]

    def trace(self, d):
        """(input file, graph, table offset or None) of a trace folder's calls, in order."""
        for f in sorted(Path(d).glob("*.in"), key=lambda f: int(f.name.split("-")[0])):
            m = re.fullmatch(r"\d+-g(\d+)-.+?(?:-at(\d+))?\.in", f.name)
            yield f, self.order[int(m[1])], None if m[2] is None else int(m[2])

    def recorded(self, d, steps):
        """A trace's first `steps` tokens: {graph: input rows}, {graph: output rows}, for expert graphs
        {graph: [{expert: output row} a step]}, and the (step, graph) of expert calls whose input is
        not their layer's first one."""
        sent, got, runs, odd, step = {}, {}, {}, [], -1
        load = lambda f: torch.from_numpy(np.fromfile(f, "<f4"))
        for f, g, off in self.trace(d):
            step += g == self.order[0]
            if step >= steps:
                break
            y = load(f.with_suffix(".out"))
            if off is None:
                sent.setdefault(g, []).append(load(f))
                got.setdefault(g, []).append(y)
                continue
            rows = runs.setdefault(g, [])
            if len(rows) == step:
                rows.append({})
                sent.setdefault(g, []).append(load(f))
            elif not torch.equal(sent[g][step], load(f)):  # a NaN is unequal too
                odd.append((step, g))
            if self.expert(g, off) in rows[step]:
                odd.append((step, g))
            rows[step][self.expert(g, off)] = y
        short = sorted(g for g in self.order if len(sent.get(g, [])) != steps)
        if short:
            raise SystemExit(f"{d}: {short[0]} has {len(sent.get(short[0], []))} steps, want {steps}")
        return {g: torch.stack(v) for g, v in sent.items()}, {g: torch.stack(v) for g, v in got.items()}, runs, odd

    def model(self, ids, first, trace=None):
        """The builder's model over `ids`: logits from position `first` on. With `trace`, the graphs
        return what the runner recorded, and each host step is compared with the runner's: also a
        report {"steps", "largest", "wrong_inputs", "wrong_expert_choices", "first"}."""
        cfg, n = self.cfg, len(ids)
        nh, hd, width = cfg["num_attention_heads"], cfg["head_dim"], cfg["hidden_size"]
        rot = L.rotation(width) if json.loads((self.out / "pack" / "quant.json").read_text())["rotation_fold"] else \
            torch.eye(width, dtype=torch.float64)
        h = torch.from_numpy(np.array(np.memmap(self.out / "pack" / "embed.f32", "<f4", mode="r").reshape(-1, width)[ids]))
        sent, got, runs, odd = self.recorded(trace, n) if trace else ({}, {}, {}, [])
        largest, off_by, choices = {}, [(s, g) for s, g in odd], []

        def compare(graph, op, v):
            x = sent[graph].double()
            want = op.encode(v)[0].double()
            good = torch.ones(len(x), dtype=torch.bool)
            if isinstance(op, Ffn):
                # At a rounding edge the high plane may take either code, so the planes are not compared one by
                # one: high on the grid of 1 / inv, low within half a step of it, and their sum the value.
                hi, lo, want = x[:, :width] * float(op.inv), x[:, width:] * float(op.inv) / float(op.k), v.double()
                inside = ((hi.abs() < 126.5) | ((want * float(op.inv)).abs() < 126.5)) & ((lo.abs() - 0.5) > EDGE)
                good = ((hi - hi.round()).abs() <= EDGE).all(1) & ~inside.any(1) & (hi.abs() <= 127 + EDGE).all(1)
                x = (hi + lo) / float(op.inv)
            d = (x - want).norm(dim=1) / want.norm(dim=1)
            largest[graph] = float(d.nan_to_num(float("inf")).max())
            off_by.extend((int(s), graph) for s in (~(good & (d <= FAR))).nonzero().flatten())

        def run(entries, v):
            outs = []
            for g in as_list(entries):
                op = self.graphs[g["graph"]]
                xn, gain = op.encode(v)
                if trace:
                    compare(g["graph"], op, v)
                outs.append((got[g["graph"]][:, :len(op.s2)] if trace and isinstance(op, Ffn) else got[g["graph"]] if trace
                             else op.run(xn)) * gain)
            return torch.cat(outs, 1)

        for i, lay in enumerate(self.ling["layers"]):
            p = self.ck.layer(i)
            mla, moe = L.is_mla(i, cfg), i >= cfg["first_k_dense_replace"]
            L.fold_layer(p, rot, mla, moe)
            v = L.rms(h)
            if mla:
                ql, nope, rope = cfg["q_lora_rank"], cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"]
                qa = run(lay["mla_a"], v)
                qb = run(lay["mla_q"], L.rms(qa[:, :ql], p["attention.q_a_layernorm.weight"]))
                kvb = p["attention.kv_b_proj.weight"].view(nh, nope + cfg["v_head_dim"], cfg["kv_lora_rank"])
                o = L.mla_core({"kv_a_norm": p["attention.kv_a_layernorm.weight"], "wuv": kvb[:, nope:].contiguous(),
                                "scale": (nope + rope) ** -0.5}, qa, qb, 1, n, cfg)
            else:
                kp = {"q_conv": p["attention.q_conv1d.weight"], "k_conv": p["attention.k_conv1d.weight"],
                      "v_conv": p["attention.v_conv1d.weight"], "A_log": p["attention.A_log"],
                      "dt_bias": p["attention.dt_bias"], "o_norm": p["attention.o_norm.weight"]}
                o = L.kda_core(kp, run(lay["kda_in"], v), 1, n, nh, hd)
            h = h + run(lay["out"], o)
            v = L.rms(h)
            if not moe:
                h = h + run(lay["dense"], v)
                continue
            graph = lay["experts"]["graph"]
            ops = self.experts[Path(graph).parent.name]
            ids_, w = L.route(v, p["mlp.gate.weight"], p["mlp.gate.expert_bias"], cfg)
            own = lay.get("shared")  # a graph of its own; the table's entry must then not run
            if own:
                y = run(own, v)
            if trace:
                compare(graph, ops["shared"], v)
                if not own:
                    y = torch.stack([r["shared"][:width] for r in runs[graph]])
                for s, row in enumerate(ids_.tolist()):
                    names = [f"e{k:03}" for k in row]
                    if set(names) | ({"shared"} if not own else set()) != set(runs[graph][s]):
                        choices.append((s, graph))
                    for j, k in enumerate(names):
                        if k in runs[graph][s]:
                            y[s] += runs[graph][s][k][:width] * w[s, j]
            else:
                y = y if own else full(ops["shared"], v)
                for k in ids_.unique().tolist():
                    r, s = (ids_ == k).nonzero(as_tuple=True)
                    y.index_add_(0, r, full(ops[f"e{k:03}"], v[r]) * w[r, s, None])
            h = h + y
        logits = run(self.ling["head"], L.rms(h))[first:]
        if not trace:
            return logits
        at = {g: i for i, g in enumerate(self.order)}
        wrong = [(s, at[g], g, "input") for s, g in off_by] + [(s, at[g], g, "expert choice") for s, g in choices]
        report = {"steps": n, "largest": max((d, g) for g, d in largest.items()), "wrong_inputs": len(off_by),
                  "wrong_expert_choices": len(choices), "first": min(wrong, key=lambda w: (*w[:2], w[3] != "input"), default=None)}
        return logits, report


def replay(pack, trace):
    n, bad = 0, []
    for f, g, off in pack.trace(trace):
        y = pack.op(g, off).run(torch.from_numpy(np.fromfile(f, "<f4"))[None])[0].numpy()
        d = np.fromfile(f.with_suffix(".out"), "<f4")
        n += 1
        if len(d) < len(y) or not np.array_equal(y.view(np.uint32), d[:len(y)].view(np.uint32)):
            bad.append(f.name)
    print(json.dumps({"calls": n, "exact": n - len(bad), "differ": bad[:20]}))
    return n > 0 and not bad


def check(pack, seqs, trace, report):
    """0 passed, 1 wrong, 3 inconclusive."""
    items = json.loads(Path(seqs).read_text())
    if not items or (trace and len(items) != 1):
        raise SystemExit("--seqs needs a sequence, and exactly one with --trace")
    res, status = [], 0
    for x in items:
        first = x["n_prompt"] - 1
        out = pack.model(x["ids"][:-1], first, trace)
        logits, steps = out if trace else (out, None)
        want = torch.tensor(x["ids"][x["n_prompt"]:])
        top = logits.topk(2, -1)
        miss = (top[1][:, 0] != want).nonzero().flatten().tolist()
        r = {"id": x["id"], "steps": len(want), "differ": len(miss), "smallest_gap": float((top[0][:, 0] - top[0][:, 1]).min()),
             "first": [{"step": i, "runner": int(want[i]), "builder": int(top[1][i, 0]),
                        "margin": float(top[0][i, 0] - logits[i, want[i]])} for i in miss[:5]]}
        if trace:
            r["host_steps"] = steps
            r["result"] = "wrong" if miss or steps["first"] or not torch.isfinite(logits).all() else "passed"
        else:
            r["result"] = "inconclusive" if miss else "passed"
        status = max(status, {"passed": 0, "inconclusive": 3, "wrong": 1}[r["result"]])
        res.append(r)
        print(json.dumps(r), flush=True)
    if report:
        Path(report).write_text(json.dumps(res, indent=1) + "\n")
    return status


def serve(pack, path, workers, threads):
    root = pack.out.resolve()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                a = self.rfile.readline().decode().rstrip("\n").split("\t")
                if a[0] != "run" or a[a.index("--frames") + 1] != "1":
                    raise ValueError(f"only run ... --frames 1 is served, not {a}")
                off = int(a[a.index("--weights-offset") + 1]) if "--weights-offset" in a else None
                graph = Path(a[1]).resolve()
                if "--weights" in a and not Path(a[a.index("--weights") + 1]).samefile(graph.parent / "table.bin"):
                    raise ValueError(f"{a[a.index('--weights') + 1]} is not the table of {a[1]}")
                if len({"--weights" in a, off is not None, graph.name == "experts.dxnn"}) != 1:
                    raise ValueError("an expert graph, and only that, runs with --weights and --weights-offset")
                op = pack.op(str(graph.relative_to(root)), off)
                op.run(torch.from_numpy(np.fromfile(a[2], "<f4"))[None])[0].numpy().astype("<f4").tofile(a[3])
                self.wfile.write(b"ok\n")
            except Exception as e:
                traceback.print_exc()
                self.wfile.write(f"{type(e).__name__}: {e}\n".encode())

    class Server(socketserver.UnixStreamServer):
        request_queue_size = 64

        def get_request(self):
            c, a = super().get_request()
            c.setblocking(True)
            return c, a

    if Path(path).exists():
        if not stat.S_ISSOCK(Path(path).stat().st_mode):
            raise SystemExit(f"{path} exists and is not a socket")
        Path(path).unlink()
    server = Server(path, Handler)
    server.socket.setblocking(False)  # the workers share it; the one that loses the race waits again
    children = []
    for _ in range(workers - 1):
        pid = os.fork()
        if pid == 0:
            children = []
            break
        children.append(pid)

    def stop(*_):  # the workers go with the process that was started
        for pid in children:
            os.kill(pid, signal.SIGTERM)
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    torch.set_num_threads(threads)
    print(f"serving {path}", flush=True)
    server.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["serve", "check", "replay"])
    ap.add_argument("--out", required=True, help="the pack ling3_plus.py built")
    ap.add_argument("--ckpt", required=True, help="the publisher's checkpoint folder")
    ap.add_argument("--socket")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seqs")
    ap.add_argument("--trace")
    ap.add_argument("--report")
    a = ap.parse_args()
    need = {"serve": "socket", "check": "seqs", "replay": "trace"}[a.mode]
    if not getattr(a, need):
        ap.error(f"{a.mode} needs --{need}")
    torch.set_grad_enabled(False)
    if a.mode == "serve":
        torch.set_num_threads(1)  # no thread pool before the fork
    else:
        torch.set_num_threads(a.threads)
    pack = Pack(a.out, a.ckpt)
    if a.mode == "serve":
        serve(pack, a.socket, a.workers, a.threads)
    sys.exit((0 if replay(pack, a.trace) else 1) if a.mode == "replay" else check(pack, a.seqs, a.trace, a.report))


if __name__ == "__main__":
    main()
