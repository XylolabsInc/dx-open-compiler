# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run emitted DXNN commands against independent CPU PyTorch references."""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import torch
import torch.nn.functional as F


def raw(t):
    t = t.contiguous().clone()
    return bytes(t.untyped_storage())


def check(root, tools, width, ffn, heads, layers, ctx):
    hd, kv, vocab = 128, 8, 151936
    eps = 1e-6
    (root / "dims.txt").write_text(
        f"{layers} {width} {ffn} {heads} {kv} {hd} {vocab} 8192 {ctx} 1 {eps} 2 151645 151643\n"
    )
    out = root / f"aux-{width}"
    subprocess.run([tools / "dxcc", "resident", "--pack", root, "--context", str(ctx),
                    "--draws", "2", "--seed", "41", "-o", out], check=True, stdout=subprocess.DEVNULL)
    pending = set(out.glob("*.dxnn"))
    for graph in sorted(pending):
        subprocess.run([tools / "dxcc", "validate", graph], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([tools / "dxcc", "roundtrip", graph], check=True, stdout=subprocess.DEVNULL)

    def run(name, x, weight=None):
        graph = out / f"{name}.dxnn"
        pending.discard(graph)
        src, dst = root / "x", root / "y"
        src.write_bytes(raw(x.reshape(-1).float()))
        cmd = [tools / "dxcc-sim", "run", graph, src, dst]
        if weight is not None:
            (root / "w").write_bytes(raw(weight))
            cmd += ["--weights", root / "w"]
        subprocess.run(cmd, check=True)
        return torch.frombuffer(bytearray(dst.read_bytes()), dtype=torch.float32)

    def compare(label, actual, expected, atol=5e-4, rtol=5e-4):
        expected = expected.flatten()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        print(f"{width} {label} max_abs={(actual-expected).abs().max().item():.7g}")

    rand = torch.randn
    for graph in sorted(out.glob("move-*.dxnn")):
        x = rand(int(graph.stem.split("-")[1]))
        compare(graph.stem, run(graph.stem, torch.zeros(64), x), x, 0, 0)

    # Exercise every finite half, including both zeros and subnormals.
    bits = torch.arange(65536)
    bits = bits[(bits & 0x7c00) != 0x7c00]
    for row in bits.split(width):
        row = F.pad(row, (0, width-len(row)))
        hi = (((row >> 8) & 127)+1) * (1 - 2*(row >> 15))
        planes = torch.cat([hi, (row & 255)-128]).to(torch.int8)
        actual = run("embed", torch.zeros(64), planes)
        torch.testing.assert_close(actual, row.short().view(torch.float16).float(), atol=0, rtol=0)
    print(f"{width} embed exact={len(bits)}")

    x, gamma = rand(width), rand(width)
    norm = lambda a, g: F.rms_norm(a, (a.shape[-1],), g, eps)
    compare("norm", run("norm", torch.cat([x, gamma])), norm(x, gamma))
    for scale in [0., 1e-4, 0.02, 32.]:
        small = x*scale
        compare("norm", run("norm", torch.cat([small, gamma])), norm(small, gamma))
    compare("add", run("add", torch.cat([x, gamma])), x+gamma)
    for n in sorted({width, heads*hd}):
        a, b = rand(n), rand(n)
        name = f"product-{n}"
        compare(name, run(name, torch.cat([a, b])), a*b)
    for n in sorted({width, heads*hd, ffn}):
        a, b = rand(n), rand(n)
        gain = (a*b).abs().max().clamp_min(1e-8)
        name = f"balance-{n}"
        compare(name, run(name, torch.cat([a, b])), torch.cat([gain.repeat(64), a*b/gain]))
        z = run(name, torch.zeros(2*n))
        torch.testing.assert_close(z[:64], torch.full((64,), 1e-8), atol=1e-12, rtol=0)
        assert not z[64:].count_nonzero()
    for n in sorted({width, (heads+2*kv)*hd, 2*ffn}):
        a, b = rand(n), rand(n)
        name = f"post-{n}"
        compare(name, run(name, torch.cat([a, b, torch.full((64,), 3.5)])), a*b*3.5)
    gate, up = rand(ffn)*6, rand(ffn)
    compare("swiglu", run("swiglu", torch.cat([gate, up])), F.silu(gate)*up)
    q, k, v = rand(heads, hd), rand(kv, hd), rand(kv, hd)
    gq, gk = rand(hd), rand(hd)
    angle = torch.arange(0, hd, 2).float()
    angle = (ctx-1) / (1e6 ** (angle/hd))
    c, s = angle.cos(), angle.sin()

    def rotate(a):
        left, right = a.chunk(2, -1)
        return torch.cat([left*c-right*s, right*c+left*s], -1)
    packed = torch.cat([q.flatten(), k.flatten(), v.flatten(), gq, gk, c, s])
    compare("rotate", run("rotate", packed), torch.cat([rotate(norm(q, gq)), rotate(norm(k, gk)), v]))

    q, k, v = rand(hd), rand(ctx, hd), rand(ctx, hd)
    masks = torch.frombuffer(bytearray((out / "causal.f32").read_bytes()), dtype=torch.float32).view(ctx, ctx)
    for live in [1, 15, 16, 17, ctx-1, ctx]:
        mask = masks[live-1]
        assert torch.equal(mask, torch.where(torch.arange(ctx) < live, 0., -1e6))
        # Invalid cache rows can be stale from the previous prompt.
        x = torch.cat([q, mask, k.flatten(), v.flatten()])
        expected = F.scaled_dot_product_attention(q[None, None], k[None, :live], v[None, :live])
        compare(f"attention-{live}", run("attention", x), expected)
    for ids in [[0], [65535], [65537], [vocab-1], [vocab-1, 8192, 8191], [123456, 65539]]:
        score = torch.full((vocab,), -20.)
        score[ids] = -1.
        y = run("winner", score)
        word, = struct.unpack("<I", raw(y[:1]))
        assert 0x40000000-word == int(score.argmax()) << 8 and torch.all(y == y[0])
    # Adjacent FP24 codes, including two classes in different head shards.
    score = torch.ones(vocab)
    score[8191] += 2**-15
    score[-1] += 2**-14
    word, = struct.unpack("<I", raw(run("winner", score)[:1]))
    assert 0x40000000-word == int(score.argmax()) << 8
    print(f"{width} winner exact=7")
    noise = torch.frombuffer(bytearray((out / "gumbel-41.f32").read_bytes()), dtype=torch.float32).view(2, vocab)
    assert noise.isfinite().all() and not torch.equal(noise[0], noise[1])
    for draw in noise:
        scores = rand(vocab)
        perturbed = []
        for a, z in zip(scores.split(8192), draw.split(8192)):
            x = torch.cat([a, torch.full((64,), 2.), torch.full((64,), 0.7)])
            perturbed.append(run(f"draw-{len(a)}", x, z))
        perturbed = torch.cat(perturbed)
        expected = 2*scores + 0.7*draw
        compare("draw", perturbed, expected)
        word, = struct.unpack("<I", raw(run("winner", perturbed)[:1]))
        assert 0x40000000-word == int(expected.argmax()) << 8
    assert not pending, pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--context", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    with tempfile.TemporaryDirectory() as folder:
        for shape in [(2048, 6144, 16, 28), (2560, 9728, 32, 36)]:
            check(Path(folder), args.bin.resolve(), *shape, args.context)
