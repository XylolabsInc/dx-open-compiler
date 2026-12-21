# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Choose a weight width (8, 6 or 4 bits) per projection group of a Qwen3 pack under a size budget.

  sens    measured sensitivity: each group is compiled alone with `dxcc compile --plus --bits B`
          (inputs from the FP32 model), emulated in the device arithmetic with every other group
          in FP32, and scored by KL(FP32 || model) on a held-out set (4 x 512 WikiText-2 train
          tokens from token 400,000, plus the chat prompts). Resumes from --out.
  proxy   no compiles: per group and width, the importance-weighted relative weight error
          sum_j imp_j (w - q)^2 / sum_j imp_j w^2 of rounded rows on the width's grid, with imp from
          --imatrix (llama.cpp GGUF or .dat) or from the calibration inputs. Minutes, not hours.
  solve   pick the widths: minimise the summed cost (KL increase or proxy error) subject to a
          budget in bits per weight (--bpw), weight bytes (--bytes) or GiB of device memory
          (--gib, weights plus the 8-byte prefix per output channel). Lagrangian relaxation with
          a bisection on the multiplier; costs are made monotone in the width first. Writes a
          bits map for `qwen3_plus.py build --bits-map`.

  bits_search.py sens  --model SNAP --wiki-train TRAIN --dxcc DXCC --out sens.json [--imatrix F]
  bits_search.py proxy --model SNAP --out sens.json (--imatrix F | --wiki-train TRAIN)
  bits_search.py solve --sens sens.json --out bits.json (--bpw 5.5 | --bytes N | --gib 3.5) [--head-bits 8]
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen3_plus as Q  # noqa: E402

WIDTHS = (8, 6, 4)
# Every width the packer writes; W7 and W5 decode on silicon but are opt-in (--widths / --allowed).
ALL_WIDTHS = (8, 7, 6, 5, 4, 2)
GRID = {8: (-127, 127, 0.80, 16), 7: (-64, 63, 0.70, 32), 6: (-32, 31, 0.60, 32), 5: (-16, 15, 0.50, 32),
        4: (-8, 7, 0.45, 32), 2: (-2, 1, 0.45, 32)}


def group_weights(m):
    out = {}
    for i, lay in enumerate(m.layers):
        for g in Q.GROUPS:
            out[f"l{i:02}_{g}"] = lay[g]
    out["head"] = m.head_w
    return out


def round_rows(w, imp, bits, rows=8192):
    """Rows on the width's grid with the importance-weighted clip search of `dxcc compile --plus`."""
    lo, hi, rlo, steps = GRID[bits]
    imp = imp.float()
    out = []
    for r0 in range(0, w.shape[0], rows):
        wc = w[r0:r0 + rows].float()
        amax = wc.abs().amax(1).clamp_min(1e-12)
        best_s, best_e = amax / hi, None
        for i in range(steps + 1):
            s = amax * (1 - (1 - rlo) * i / steps) / hi
            e = (((wc - torch.clamp(torch.round(wc / s[:, None]), lo, hi) * s[:, None]) ** 2) * imp[None, :]).sum(1)
            if best_e is None:
                best_s, best_e = s, e
            else:
                better = e < best_e
                best_s, best_e = torch.where(better, s, best_s), torch.where(better, e, best_e)
        out.append(torch.clamp(torch.round(wc / best_s[:, None]), lo, hi) * best_s[:, None])
    return torch.cat(out)


def save(path, res):
    Path(path).write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------- proxy
@torch.no_grad()
def proxy(a):
    torch.set_num_threads(a.threads)
    m = Q.Qwen3(a.model)
    weights = group_weights(m)
    imps = {}
    if a.imatrix:
        imx, im = Q.load_imatrix(a.imatrix)
        for name, w in weights.items():
            imps[name] = imx.group_importance(im, name, w.shape[1])[0]
        source = {"imatrix": im.ref()}
    else:
        if not a.wiki_train:
            raise SystemExit("proxy needs --imatrix or --wiki-train")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        cal = torch.stack(Q.wiki(tok, a.wiki_train, a.ncal, a.seqlen, offset=1000))
        seqs, n = cal.shape
        hidden = m.embed16[cal.reshape(-1)]
        for i in range(m.L):
            for g in Q.GROUPS:
                x = m.layer_parts(i, hidden, seqs, n, until=g)
                imps[f"l{i:02}_{g}"] = (x.double() ** 2).mean(0).numpy()
            hidden = m.layer_parts(i, hidden, seqs, n)
        imps["head"] = (m.rms(hidden, m.final_norm).double() ** 2).mean(0).numpy()
        source = {"calibration": Q.calibration_note(a)}
    res = {"mode": "proxy", "model": a.model, **source, "sens": {}}
    for name, w in weights.items():
        imp = imps.get(name)
        imp = torch.ones(w.shape[1], dtype=torch.float64) if imp is None else torch.from_numpy(np.asarray(imp, np.float64))
        ref = ((w.double() ** 2) * imp[None, :]).sum().item()
        row = {"N": w.shape[0], "K": w.shape[1]}
        for b in a.widths:
            err = ((w.double() - round_rows(w, imp, b).double()) ** 2 * imp[None, :]).sum().item()
            row[str(b)] = err / max(ref, 1e-30)
        res["sens"][name] = row
        print(name, {k: f"{v:.3g}" for k, v in row.items() if k not in ("N", "K")}, flush=True)
    save(a.out, res)


# ------------------------------------------------------------------------------- measured
def heldout(a, tok, hf):
    w = Q.wiki(tok, a.wiki_train, a.nheld, a.seqlen, offset=400000)
    seqs = list(w) + list(Q.prompt_set(tok, hf).values()) if a.chat else list(w)
    return seqs


@torch.no_grad()
def kl_of(m, seqs, refs):
    kl = n = 0.0
    for s, r in zip(seqs, refs):
        lp, lr = F.log_softmax(m.logits(s)[:-1].double(), -1), F.log_softmax(r.double(), -1)
        kl += (lr.exp() * (lr - lp)).sum().item()
        n += lp.shape[0]
    return kl / n


def compile_one(a, name, w, x, bits, tmp, imp):
    """`dxcc compile --plus --bits` of one group into tmp; returns its emulation."""
    Q.conv_model(tmp / f"{name}.onnx", w)
    np.save(tmp / f"{name}.npy", x.numpy())
    js, prefix = tmp / f"{name}.{bits}.json", tmp / f"{name}.{bits}"
    cmd = [a.dxcc, "compile", str(tmp / f"{name}.onnx"), "--calib", str(tmp / f"{name}.npy"), "-o", str(tmp / f"{name}.{bits}.dxnn"),
           "--plus", a.method, "--scales", str(js), "--tensors", str(prefix), "--bits", str(bits)]
    if name == "head":
        cmd += ["--split", str(Q.SHARD)]
    if imp is not None:
        np.save(tmp / f"{name}.imp.npy", imp.astype(np.float32))
        cmd += ["--importance", str(tmp / f"{name}.imp.npy")]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return Q.Npu(str(prefix), json.loads(js.read_text()))


@torch.no_grad()
def sens(a):
    from transformers import AutoTokenizer
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    m = Q.Qwen3(a.model)
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {"mode": "kl", "model": a.model, "method": a.method, "sens": {}}
    imx, im = Q.load_imatrix(a.imatrix) if a.imatrix else (None, None)
    if im is not None:
        res["imatrix"] = im.ref()
    held = heldout(a, tok, m.hf)
    refs = [m.hf(s[None]).logits[0, :-1] for s in held]
    res["held_rows"] = sum(len(s) - 1 for s in held)
    cal = torch.stack(Q.wiki(tok, a.wiki_train, a.ncal, a.seqlen, offset=1000))
    seqs, n = cal.shape
    hidden = m.embed16[cal.reshape(-1)]
    weights = group_weights(m)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="bits_search_") as td:
        tmp = Path(td)

        def measure(name, x):
            w = weights[name]
            imp = imx.group_importance(im, name, w.shape[1])[0] if im is not None else None
            row = {"N": w.shape[0], "K": w.shape[1]}
            for b in a.widths:
                m.npu = {name: compile_one(a, name, w, x, b, tmp, imp)}
                row[str(b)] = kl_of(m, held, refs)
            m.npu = {}
            for f in tmp.glob(f"{name}.*"):
                f.unlink()
            res["sens"][name] = row
            save(a.out, res)
            print(name, {k: f"{v:.3g}" for k, v in row.items() if k not in ("N", "K")}, f"{time.time() - t0:.0f}s", flush=True)

        for i in range(m.L):
            for g in Q.GROUPS:
                name = f"l{i:02}_{g}"
                if name not in res["sens"]:
                    measure(name, m.layer_parts(i, hidden, seqs, n, until=g))
            hidden = m.layer_parts(i, hidden, seqs, n)
        if "head" not in res["sens"]:
            measure("head", m.rms(hidden, m.final_norm))


# ------------------------------------------------------------------------------- solve
def solve(sens, allowed=WIDTHS, bpw=None, nbytes=None, fixed=None):
    """(bits per group, bits per weight, weight bytes) minimising sum of costs under the budget."""
    names = list(sens)
    missing = sorted({str(b) for b in allowed} - set.intersection(*(set(sens[n]) for n in names)))
    if missing:
        raise SystemExit(f"--allowed widths {missing} are not in the sensitivity file")
    nk = {n: sens[n]["N"] * sens[n]["K"] for n in names}
    total = sum(nk.values())
    cost = {}
    for n in names:
        c, prev = {}, 0.0
        for b in sorted(allowed, reverse=True):
            prev = max(float(sens[n][str(b)]), prev)
            c[b] = prev
        cost[n] = c

    def size(bits):
        return sum(nk[n] * bits[n] // 8 + 8 * sens[n]["N"] for n in names)

    def pick(lam):
        return {n: fixed[n] if fixed and n in fixed else min(allowed, key=lambda b: cost[n][b] + lam * nk[n] * b / total) for n in names}

    def over(bits):
        if nbytes is not None:
            return size(bits) > nbytes
        return sum(nk[n] * bits[n] for n in names) / total > bpw

    lo, hi = 1e-12, 1e6
    if over(pick(hi)):
        raise SystemExit("the budget is below what the allowed widths reach (with any fixed groups)")
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if over(pick(mid)):
            lo = mid
        else:
            hi = mid
    bits = pick(hi)
    return bits, sum(nk[n] * bits[n] for n in names) / total, size(bits)


def cmd_solve(a):
    s = json.loads(Path(a.sens).read_text())
    budget = sum(x is not None for x in (a.bpw, a.bytes, a.gib))
    if budget != 1:
        raise SystemExit("give one of --bpw, --bytes, --gib")
    nbytes = a.bytes if a.bytes is not None else (int(a.gib * 2 ** 30) if a.gib is not None else None)
    fixed = {"head": a.head_bits} if a.head_bits else None
    bits, bpw, size = solve(s["sens"], tuple(a.allowed), a.bpw, nbytes, fixed)
    share = {}
    for n, b in bits.items():
        share[str(b)] = share.get(str(b), 0) + s["sens"][n]["N"] * s["sens"][n]["K"]
    tot = sum(share.values())
    out = {"bits": bits, "bits_per_weight": round(bpw, 4), "weight_bytes": size, "cost": s.get("mode", "kl"),
           "share": {k: round(v / tot, 4) for k, v in sorted(share.items())}}
    save(a.out, out)
    print(f"{a.out}: {bpw:.3f} bits/weight, {size / 2 ** 30:.3f} GiB, share {out['share']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("sens", "proxy"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--wiki-train")
        s.add_argument("--imatrix")
        s.add_argument("--ncal", type=int, default=48)
        s.add_argument("--seqlen", type=int, default=512)
        s.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS), choices=ALL_WIDTHS)
        s.add_argument("--threads", type=int, default=16)
        if name == "sens":
            s.add_argument("--dxcc", default="dxcc")
            s.add_argument("--method", default="plus")
            s.add_argument("--nheld", type=int, default=4)
            s.add_argument("--no-chat", dest="chat", action="store_false")
    s = sub.add_parser("solve")
    s.add_argument("--sens", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--bpw", type=float)
    s.add_argument("--bytes", type=int)
    s.add_argument("--gib", type=float)
    s.add_argument("--allowed", type=int, nargs="+", default=list(WIDTHS), choices=ALL_WIDTHS)
    s.add_argument("--head-bits", type=int, default=0)
    a = p.parse_args()
    {"sens": sens, "proxy": proxy, "solve": cmd_solve}[a.cmd](a)


if __name__ == "__main__":
    main()
