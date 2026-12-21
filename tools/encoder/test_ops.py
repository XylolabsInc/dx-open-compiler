# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Exercise actual encoder commands at production row widths, on CPU only."""

from pathlib import Path
import subprocess
import tempfile

import torch
import torch.nn.functional as F
from bank import Bank, BIN, quantize


def test_graphs():
    torch.manual_seed(416)
    torch.set_num_threads(1)
    rand = torch.randn
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        bank = Bank(root)

        def run(name, n, x, rows=1, scale=1., **kwargs):
            i = bank.graph(name, n, rows, scale, **kwargs)
            src, dst = root / "input", root / "output"
            torch.cat([a.flatten() for a in x]).float().numpy().tofile(src)
            subprocess.run([BIN/"dxcc-sim", "run", root/f"{i}.dxnn", src, dst], check=True)
            return torch.frombuffer(bytearray(dst.read_bytes()), dtype=torch.float32)

        def check(name, actual, expected, atol=6e-4, rtol=6e-4):
            expected = expected.flatten()
            print(f"{name} max_abs={(actual-expected).abs().max().item():.7g}", flush=True)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

        for n in (512, 768, 2560):
            x = rand(n)
            check(f"l2-{n}", run("l2", n, [x]), F.normalize(x, dim=0))
            for length in (1, 9, 17):
                v = rand(length, n)
                check(f"mean-{length}-{n}", run("mean", n, [v], length), v.mean(0))
        for n in (64, 256, 512):
            x = rand(n)
            g = rand(n)
            check(f"rms-{n}", run("rms", n, [x, g], scale=1e-6), F.rms_norm(x, (n,), g, 1e-6))
            for axes in (1, 2):
                r = rand(axes, n//(2*axes))
                a, b = x.reshape(axes,-1).chunk(2, dim=-1)
                ref = torch.cat([a*r.cos()-b*r.sin(), b*r.cos()+a*r.sin()], dim=-1)
                check(f"rope-{n}-{axes}", run("rope", n, [x, torch.cat([r.cos(), r.sin()], -1)], axes), ref)
        for n, eps in ((1024, 1e-5), (1152, 1e-6), (1152, 1e-12)):
            x, w, b = rand(n), rand(n), rand(n)
            check(f"ln-{n}-{eps}", run("ln", n, [x,w,b], scale=eps), F.layer_norm(x, (n,), w, b, eps))
        for n in (640, 2048, 3072, 4352):
            x, up = rand(n)*4, rand(n)
            gelu = F.gelu(x, approximate="tanh")
            check(f"gelu_erf-{n}", run("gelu_erf", n, [x]), F.gelu(x))
            lo, hi = torch.full_like(x, -1.875), torch.full_like(x, 2.125)
            check(f"clip-{n}", run("clip", n, [x, lo, hi]), x.clamp(lo, hi))
            for kind, ref in (("silu", F.silu(x)), ("sigmoid", x.sigmoid()), ("tanh", x.tanh()),
                              ("relu", x.relu()), ("glu", x*up.sigmoid()), ("gelu", gelu),
                              ("geglu", gelu*up), ("swiglu", F.silu(x)*up)):
                check(f"{kind}-{n}", run(kind, n, [x, up] if kind.endswith("glu") else [x]), ref)
        for n, t, denominator, relative in [(64, 576, 1, False), (128, 576, 72, False),
                                           (256, 128, 1, False), (512, 64, 1, False),
                                           (128, 128, 128, True), (128, 64, 128, True),
                                           (64, 2560, 1, False)]:
            q, k, v = rand(n), rand(t,n), rand(t,n)
            mask = torch.zeros(t)
            mask[t-7:] = -1e6
            args = [q,mask,k,v]
            if denominator == 72:
                q[72:] = 0
                k[:,72:] = v[:,72:] = 0
            score = k @ q
            if relative:
                rq, rk = rand(n), rand(t,n)
                args += [rq,rk]
                score += rk @ rq
            scale = denominator**-0.5
            ref = (score*scale + mask).softmax(0) @ v
            kind = "relative" if relative else "attn"
            check(f"{kind}-{n}-{t}", run(kind, n, args, t, scale), ref, 0.003, 0.002)
        x = rand(16384)*4
        check("softmax-16384", run("softmax", x.numel(), [x]), x.softmax(0), 2e-4)
        for n in (13120,16384):
            x = rand(n)
            x[7] = x[n-34] = 99.
            result = run("winner",n,[x])
            assert (0x40000000 - int(result.view(torch.int32)[0])) >> 8 == int(x.argmax())
            print(f"winner-{n} exact")
        # Exercise stride and edge choices independently of the shape planner.
        for d,k,stride,left in [(2048,7,2,3),(2048,7,1,3),(1024,9,1,8)]:
            frames = rand(11,d)
            coeff = rand(d,1,k)*.25
            bias = rand(d)
            pad = F.pad(frames.T[None],(left,k-1-left))
            ref = F.conv1d(pad,coeff,bias,stride=stride,groups=d)[0].T
            rows = [run("depthwise",d,[pad[0,:,j*stride:j*stride+k].T,coeff[:,0,:].T,bias],k)
                    for j in range(len(ref))]
            check(f"depthwise-{d}-{k}-s{stride}",torch.cat(rows),ref)
        d=640
        gates, cell = rand(4,d),rand(d)
        i,f,g,o = [run(op,d,[v]) for op,v in zip(("sigmoid","sigmoid","tanh","sigmoid"),gates,strict=True)]
        c=run("add",d,[run("mul",d,[f,cell]),run("mul",d,[i,g])])
        h=run("mul",d,[o,run("tanh",d,[c])])
        c_ref=gates[1].sigmoid()*cell+gates[0].sigmoid()*gates[2].tanh()
        check("lstm-cell",c,c_ref)
        check("lstm-hidden",h,gates[3].sigmoid()*c_ref.tanh())
        for bits in (6,8):
            k,n = 512,768
            # Start from the activation grid to isolate MAC error from A8 rounding.
            x,w = torch.randint(-127,128,(k,)).float()/127, rand(n,k)*0.03
            q,s = (torch.from_numpy(a).float() for a in quantize(w, bits))
            y = run("linear", k, [x], n, weights=w, bits=bits)
            check(f"gemm-W{bits}", y, (q @ (x*127).round())*s)
            assert F.cosine_similarity(y, w@x, dim=0) > 0.998
            print(f"gemm-W{bits} vs original FP32 max_abs={(y-w@x).abs().max().item():.7g}")


if __name__ == "__main__":
    test_graphs()
