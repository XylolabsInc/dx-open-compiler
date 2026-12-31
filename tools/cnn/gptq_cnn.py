# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""gptq_cnn.py MODEL.onnx CALIB.npy OUT.onnx [N] [--bc] [--skip-first]: GPTQ weight rounding for dxcc's INT8 per-channel
weights (step absmax / 127 + eps, round half to even, clamp 127), written back as float weights q x step that dxcc
quantizes to exactly q (each row keeps its largest weight at +-127). Hessians from the float model's layer inputs on the
first N calibration images (NCHW float, disjoint from the evaluation images); dense 1x1 convolutions and Gemm share one
Hessian per layer, depthwise convolutions one per channel. --bc also corrects each layer's bias for the mean of
its rounding error on the same inputs. The first convolution (whose weights take the RGB normalization) keeps
round-to-nearest with --skip-first."""
import sys
import numpy as np
import onnx, onnxruntime as ort
from onnx import helper, numpy_helper
EPS = np.finfo(np.float32).eps
args = [a for a in sys.argv[1:] if not a.startswith("--")]
model, calib, out = args[:3]
n_img = int(args[3]) if len(args) > 3 else 256
bc, skip_first = "--bc" in sys.argv, "--skip-first" in sys.argv
m = onnx.load(model)
inits = {i.name: i for i in m.graph.initializer}
layers = []  # (node, kind, weight name, bias name)
for nd in m.graph.node:
    if nd.op_type == "Conv" and nd.input[1] in inits:
        w = numpy_helper.to_array(inits[nd.input[1]])
        att = {a.name: helper.get_attribute_value(a) for a in nd.attribute}
        att.setdefault("kernel_shape", list(w.shape[2:]))
        g = att.get("group", 1)
        k = w.shape[2:]
        if g == 1 and tuple(k) == (1, 1):
            kind = "dense"
        elif g == w.shape[0] and w.shape[1] == 1:
            kind = "dw"
        else:
            kind = "other"
        layers.append((nd, kind, att))
    elif nd.op_type == "Gemm" and nd.input[1] in inits:
        layers.append((nd, "gemm", {a.name: helper.get_attribute_value(a) for a in nd.attribute}))
first = layers[0][0].name
mm = onnx.load(model)
need = sorted({nd.input[0] for nd, kind, _ in layers if kind != "other"})
for v in need:
    mm.graph.output.append(helper.make_tensor_value_info(v, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions(); so.intra_op_num_threads = 16
sess = ort.InferenceSession(mm.SerializeToString(), so, providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name
cal = np.load(calib, mmap_mode="r")
H, MEAN, CNT = {}, {}, {}
def patches_dw(x, att):
    # x [C, H, W] -> [C, kh*kw, P] patches of the node's kernel, with its stride and padding
    kh, kw = att["kernel_shape"]; s = att.get("strides", [1, 1])[0]; p = att.get("pads", [0, 0, 0, 0])
    xp = np.pad(x, ((0, 0), (p[0], p[2]), (p[1], p[3])))
    C, Hh, Ww = xp.shape
    ho, wo = (Hh - kh) // s + 1, (Ww - kw) // s + 1
    return np.stack([xp[:, ky:ky + s * ho:s, kx:kx + s * wo:s].reshape(C, -1) for ky in range(kh) for kx in range(kw)], 1)
for i in range(n_img):
    outs = dict(zip(need, sess.run(need, {iname: np.ascontiguousarray(cal[i:i + 1]).astype(np.float32)})))
    for nd, kind, att in layers:
        if kind == "other":
            continue
        x = outs[nd.input[0]][0]
        if kind in ("dense", "gemm"):
            X = x.reshape(x.shape[0], -1).astype(np.float64)
            H[nd.name] = H.get(nd.name, 0) + X @ X.T
            MEAN[nd.name] = MEAN.get(nd.name, 0) + X.sum(1)
            CNT[nd.name] = CNT.get(nd.name, 0) + X.shape[1]
        else:
            P = patches_dw(x, att).astype(np.float64)
            H[nd.name] = H.get(nd.name, 0) + np.einsum("ckp,clp->ckl", P, P)
            MEAN[nd.name] = MEAN.get(nd.name, 0) + P.sum(2)
            CNT[nd.name] = CNT.get(nd.name, 0) + P.shape[2]
    if i % 32 == 0:
        print("calib", i, flush=True)

def gptq_rows(W, Hm, damp=0.01):
    """W [R, K] rows sharing Hessian Hm [K, K] (or one per row: Hm [R, K, K]); returns integer q [R, K] and steps."""
    R, K = W.shape
    step = np.abs(W).max(1) / 127 + EPS
    amax = np.abs(W).argmax(1)
    Q = np.zeros_like(W)
    per_row = Hm.ndim == 3
    def solve(w, h, r_idx):
        h = h.copy()
        dead = np.diag(h) == 0
        h[dead, dead] = 1
        h += damp * np.mean(np.diag(h)) * np.eye(K)
        hinv = np.linalg.cholesky(np.linalg.inv(h)).T  # upper
        w = w.copy()
        q = np.zeros_like(w)
        for j in range(K):
            d = hinv[j, j]
            qj = np.clip(np.round(w[:, j] / step[r_idx]), -127, 127)
            fix = amax[r_idx] == j
            qj[fix] = np.sign(W[r_idx[fix], j]) * 127
            q[:, j] = qj
            err = (w[:, j] - qj * step[r_idx]) / d
            w[:, j + 1:] -= np.outer(err, hinv[j, j + 1:])
        return q
    if per_row:
        for r in range(R):
            Q[r] = solve(W[r:r + 1], Hm[r], np.array([r]))[0]
    else:
        Q = solve(W, Hm, np.arange(R))
    return Q, step

changed = 0
for nd, kind, att in layers:
    if kind == "other" or (skip_first and nd.name == first):
        continue
    wi = inits[nd.input[1]]
    W0 = numpy_helper.to_array(wi).astype(np.float64)
    shape = W0.shape
    if kind == "gemm":
        trans = att.get("transB", 0)
        W = W0 if trans else W0.T
    else:
        W = W0.reshape(shape[0], -1)
    Q, step = gptq_rows(W, H[nd.name])
    Wq = Q * step[:, None]
    rtn = np.clip(np.round(W / step[:, None]), -127, 127) * step[:, None]
    if bc and len(nd.input) > 2 and nd.input[2] in inits:
        mu = MEAN[nd.name] / CNT[nd.name]
        shift = ((Wq - W) * mu).sum(1) if kind == "dw" else (Wq - W) @ mu
        bi = inits[nd.input[2]]
        b = numpy_helper.to_array(bi).astype(np.float64) - shift
        bi.CopyFrom(numpy_helper.from_array(b.astype(np.float32), bi.name))
    hm = H[nd.name]
    def loss(Wx):
        D = Wx - W
        return float(np.einsum("rk,rkl,rl->", D, hm, D) if hm.ndim == 3 else np.einsum("rk,kl,rl->", D, hm, D))
    print(f"{nd.name:40s} {kind:5s} {shape} loss rtn {loss(rtn):.4e} gptq {loss(Wq):.4e}", flush=True)
    Wn = Wq if kind != "gemm" else (Wq if att.get("transB", 0) else Wq.T)
    wi.CopyFrom(numpy_helper.from_array(Wn.reshape(shape).astype(np.float32), wi.name))
    changed += 1
onnx.save(m, out)
print("wrote", out, changed, "layers")
