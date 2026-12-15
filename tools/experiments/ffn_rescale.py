# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""How much accuracy does an FFN lose when its intermediate stays on the NPU?

Three treatments of h = silu(x Wg^T) * (x Wu^T) before the down projection Wd:
  A   one static per-tensor INT8 range (what a single compiled graph does)
  Br  per-token RMS normalization, as a LayerNorm between the linears would give, restored exactly
  C   per-token absmax rescale on the host between two graphs

`prep` captures real FFN inputs (Hugging Face model, CPU), runs the gate/up pair through the device
arithmetic model and writes, per layer and treatment, a down-projection ONNX model, its calibration
set and the device inputs. Compile each with `dxcc compile --weights minmax --act minmax`, simulate
with `dxcc sim` (sim.npy) and run on a module (run_on_device.sh, outputs in <case>.out/). `score`
prints per-row cosines of (output * gain) against the FP32 layer.
"""
import argparse
import os

import numpy as np

F = np.float32
EPS = F(np.finfo(np.float32).eps)


def t15(a):
    return (np.ascontiguousarray(a, F).view("<u4") & np.uint32(0xFFFFFF00)).view("<f4")


def r15(a):
    u = np.ascontiguousarray(a, F).view("<u4").astype(np.uint64)
    return ((u + 0x7F + ((u >> 8) & 1)) & 0xFFFFFF00).astype("<u4").view("<f4")


class DeviceLinear:
    """y = W x on the device for a static input range (min-max weights)."""

    def __init__(self, w, lo, hi):
        w = np.asarray(w, F)
        step = (np.abs(w).max(1) / F(127) + EPS).astype(F)
        self.q = np.clip(np.rint(w / step[:, None]), -127, 127).astype(np.int32)
        s = F(F(hi - lo) / F(255)) + EPS
        self.inv = F(r15(np.array([F(1) / s]))[0])
        zp = -128.0 - lo / float(s)
        self.off = F(r15(np.array([zp], F))[0])
        exact = (step * s).astype(F)
        self.scale = r15(exact)
        self.bias = r15((-exact.astype(np.float64) * zp * self.q.sum(1)).astype(F))

    def __call__(self, x):
        t = r15(r15(t15(x) * self.inv) + self.off)
        qx = np.clip(np.rint(t), -128, 127)
        acc = (qx @ self.q.T.astype(np.float64)).astype(F)
        return r15(r15(t15(self.scale) * r15(acc)) + t15(self.bias))


def silu(x):
    return x / (1 + np.exp(-x))


def cosine_rows(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)


def capture(model_dir, layers, texts, counts):
    import torch
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True,
                                                 trust_remote_code=True).eval()
    mlps = {}
    for L in layers:
        lay = model.model.layers[L]
        m = getattr(lay, "mlp", None) or lay.feed_forward
        proj = (m.gate_proj, m.up_proj, m.down_proj) if hasattr(m, "gate_proj") else (m.w1, m.w3, m.w2)
        mlps[L] = (m, proj)
    caps = {L: [] for L in layers}
    hooks = [mlps[L][0].register_forward_pre_hook(
        lambda mod, inp, L=L: caps[L].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().numpy()))
        for L in layers]
    sets = []
    for text, n in zip(texts, counts):
        ids = torch.tensor(tok.encode(open(text).read()[:400000]).ids)
        for L in layers:
            caps[L].clear()
        with torch.no_grad():
            for pos in range(0, min(n, len(ids) - 256), 256):
                model(ids[pos:pos + 256][None])
        sets.append({L: np.concatenate(caps[L])[:n] for L in layers})
    for h in hooks:
        h.remove()
    weights = {L: tuple(p.weight.detach().float().numpy() for p in mlps[L][1]) for L in layers}
    return sets[0], sets[1], weights


def prep(a):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    layers = [int(v) for v in a.layers.split(",")]
    cal, ev, weights = capture(a.model, layers, [a.cal_text, a.eval_text], [a.cal_tokens, a.eval_tokens])
    for L in layers:
        wg, wu, wd = weights[L]
        nf = wg.shape[0]
        gate_up = DeviceLinear(np.concatenate([wg, wu]), -1.0, 1.0)

        def first(x):
            g = np.abs(x).max(1, keepdims=True)
            o = gate_up(x / g) * g
            return r15(silu(o[:, :nf]) * o[:, nf:])
        hc, h = first(cal[L]), first(ev[L])
        x = ev[L]
        ref = ((silu(x @ wg.T) * (x @ wu.T)) @ wd.T).astype(F)
        rms_c = np.sqrt((hc.astype(np.float64) ** 2).mean(1, keepdims=True)).astype(F)
        rms = np.sqrt((h.astype(np.float64) ** 2).mean(1, keepdims=True)).astype(F)
        mx_c, mx = np.abs(hc).max(1, keepdims=True), np.abs(h).max(1, keepdims=True)
        pin = np.zeros((1, hc.shape[1]), F)
        pin[0, :2] = (1.0, -1.0)
        cases = {"A": (hc, h, np.ones_like(rms)), "Br": (hc / rms_c, h / rms, rms),
                 "C": (np.concatenate([hc / mx_c, pin]), h / mx, mx)}
        for name, (c, xin, gain) in cases.items():
            d = os.path.join(a.out, f"L{L}_{name}")
            os.makedirs(os.path.join(d, "inputs"), exist_ok=True)
            w = numpy_helper.from_array(np.ascontiguousarray(wd.T, F), "w")
            g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"], name="down")], "down",
                                  [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, wd.shape[1]])],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, wd.shape[0]])], [w])
            m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
            m.ir_version = 9
            onnx.save(m, os.path.join(d, "model.onnx"))
            np.save(os.path.join(d, "calib.npy"), np.ascontiguousarray(c, F))
            np.save(os.path.join(d, "eval.npy"), np.ascontiguousarray(xin, F))
            for f in range(xin.shape[0]):
                np.ascontiguousarray(xin[f], F).tofile(os.path.join(d, "inputs", f"x_{f}.bin"))
            np.save(os.path.join(d, "ref.npy"), ref)
            np.save(os.path.join(d, "gain.npy"), gain.astype(F))
            print(d, flush=True)


def score(a):
    for case in sorted(os.listdir(a.out)):
        d = os.path.join(a.out, case)
        if not os.path.exists(os.path.join(d, "sim.npy")):
            continue
        ref, gain, sim = (np.load(os.path.join(d, f)) for f in ("ref.npy", "gain.npy", "sim.npy"))
        c = cosine_rows(sim * gain, ref)
        line = f"{case:10s} model cos mean {c.mean():.6f} p1 {np.percentile(c, 1):.6f}"
        od = os.path.join(d, f"{case}.out") if a.device is None else os.path.join(a.device, f"{case}.out")
        if os.path.isdir(od):
            dev = np.stack([np.fromfile(os.path.join(od, f"y_{f}.bin"), "<f4") for f in range(sim.shape[0])])
            c = cosine_rows(dev * gain, ref)
            line += f" | device cos mean {c.mean():.6f} p1 {np.percentile(c, 1):.6f} bit-equal {(dev == sim).mean():.4f}"
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--model", required=True, help="local Hugging Face model directory")
    a.add_argument("--layers", required=True, help="comma-separated layer indices")
    a.add_argument("--cal-text", required=True)
    a.add_argument("--eval-text", required=True)
    a.add_argument("--cal-tokens", type=int, default=1024)
    a.add_argument("--eval-tokens", type=int, default=256)
    a.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--device", help="directory holding <case>.out/ from the module")
    args = p.parse_args()
    prep(args) if args.cmd == "prep" else score(args)


if __name__ == "__main__":
    main()
