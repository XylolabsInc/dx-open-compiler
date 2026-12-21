# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Importance matrices (llama.cpp `imatrix`) for the DX-M1 weight quantizers.

An importance matrix holds, for every weight tensor, the mean square of each input channel over a
calibration text: imp[j] = sum_t x[t, j]^2 / T. It is the diagonal of the GPTQ Hessian X^T X / T,
measured on whatever text the file was made from. This module reads and writes both file formats
llama.cpp uses (checked against ggml-org/llama.cpp master 6a72ead, 2026-12-20:
tools/imatrix/imatrix.cpp, common/imatrix-loader.cpp):

  GGUF (`.gguf`, current default)
    KV `general.type` = "imatrix", `imatrix.datasets` (string array), `imatrix.chunk_count` and
    `imatrix.chunk_size` (u32). Per weight tensor NAME: `NAME.in_sum2` (F32 [ne0, nmat], sum of
    squared inputs), `NAME.counts` (F32 [1, nmat], rows seen), optionally `NAME.in_sum` and
    `NAME.stats`. Importance = in_sum2 / counts; a matrix with count 0 reads as all ones.
  legacy (`.dat`, `--output-format dat`)
    int32 n_entries; per entry int32 len, name bytes, int32 ncall, int32 nval, float[nval] holding
    mean(x^2) * ncall; then optionally int32 chunk_count, int32 len, dataset name.
    Importance = value / ncall.

Tensor names follow llama.cpp (`blk.N.attn_q.weight`, ..., `output.weight`). `group_importance`
maps them onto the projection groups of `qwen3_plus.py` (l00_qkv, l00_o, l00_mlp_in, l00_mlp_out,
head) and of the dxsim-style names (qkv, o, gate_up, down). Projections that read the same input
(q/k/v, gate/up) carry the same statistic; their entries are averaged.

  imatrix.py info FILE                          entries, datasets, chunks, SHA-256
  imatrix.py compute --model SNAPSHOT --text FILE --out imatrix.gguf [--ctx 512] [--chunks N]
                                                    an importance matrix from the FP32 model
  imatrix.py convert IN OUT                     GGUF <-> legacy (by OUT's suffix)
  imatrix.py compare A B                        per-entry cosine and ratio of mean importance
  imatrix.py selftest                           write and read both formats, check the group mapping
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_VERSION = 3
GGUF_ALIGN = 32
# GGUF value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<?",
           U64: "<Q", I64: "<q", F64: "<d"}
GGML_F32 = 0


class Imatrix:
    """Per-tensor sums of squared inputs and counts, plus the file's metadata."""

    def __init__(self):
        self.sums = {}       # name -> float64 [nmat, ne0]
        self.counts = {}     # name -> float64 [nmat]
        self.datasets = []
        self.chunk_count = 0
        self.chunk_size = 0
        self.format = None   # "gguf" | "dat" once read
        self.sha256 = None   # of the file bytes once read

    def importance(self, name):
        """Mean square input per channel ([ne0] for a dense tensor, [nmat, ne0] for experts)."""
        s, c = self.sums[name], self.counts[name]
        out = np.ones_like(s)
        live = c > 0
        out[live] = s[live] / c[live, None]
        return out[0] if out.shape[0] == 1 else out

    def add(self, name, sum_sq, count):
        """Accumulate a dense tensor's statistic: sum_sq [ne0] of squared inputs over `count` rows."""
        sum_sq = np.asarray(sum_sq, np.float64).reshape(1, -1)
        if name in self.sums:
            self.sums[name] = self.sums[name] + sum_sq
            self.counts[name] = self.counts[name] + count
        else:
            self.sums[name] = sum_sq
            self.counts[name] = np.array([float(count)])

    def ref(self, entries=None):
        """The `xylo_ext` / quant.json record of this file (ImatrixRef)."""
        r = {"sha256": self.sha256, "format": self.format}
        if self.datasets:
            r["datasets"] = list(self.datasets)
        if self.chunk_count:
            r["chunk_count"] = int(self.chunk_count)
        if self.chunk_size:
            r["chunk_size"] = int(self.chunk_size)
        if entries:
            r["entries"] = list(entries)
        return r


# ------------------------------------------------------------------------------- GGUF reader/writer
class _Reader:
    def __init__(self, data):
        self.b, self.o = data, 0

    def take(self, fmt):
        v = struct.unpack_from(fmt, self.b, self.o)[0]
        self.o += struct.calcsize(fmt)
        return v

    def string(self):
        n = self.take("<Q")
        s = self.b[self.o:self.o + n].decode("utf-8")
        self.o += n
        return s

    def value(self, t):
        if t == STR:
            return self.string()
        if t == ARR:
            et, n = self.take("<I"), self.take("<Q")
            return [self.value(et) for _ in range(n)]
        return self.take(_SCALAR[t])


def _read_gguf(data):
    r = _Reader(data)
    if r.take("<I") != GGUF_MAGIC:
        return None
    version = r.take("<I")
    if version < 2:
        raise ValueError(f"GGUF version {version} is not supported")
    n_tensors, n_kv = r.take("<Q"), r.take("<Q")
    kv = {}
    for _ in range(n_kv):
        key = r.string()
        kv[key] = r.value(r.take("<I"))
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.take("<I")
        dims = [r.take("<Q") for _ in range(nd)]
        typ, off = r.take("<I"), r.take("<Q")
        infos.append((name, dims, typ, off))
    align = int(kv.get("general.alignment", GGUF_ALIGN))
    base = (r.o + align - 1) // align * align
    tensors = {}
    for name, dims, typ, off in infos:
        if typ != GGML_F32:
            raise ValueError(f"{name}: tensor type {typ}, expected F32")
        n = int(np.prod(dims)) if dims else 1
        arr = np.frombuffer(data, "<f4", n, base + off)
        # GGUF dims are innermost first: [ne0, nmat] is stored as nmat rows of ne0
        tensors[name] = arr.reshape(list(reversed(dims))) if len(dims) > 1 else arr
    return kv, tensors


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, t, v):
    out = _str(key) + struct.pack("<I", t)
    if t == STR:
        return out + _str(v)
    if t == ARR:
        return out + struct.pack("<IQ", STR, len(v)) + b"".join(_str(s) for s in v)
    return out + struct.pack(_SCALAR[t], v)


def write_gguf(im, path):
    """Write `im` as a llama.cpp GGUF importance matrix (in_sum2 + counts per tensor, sorted names)."""
    names = sorted(im.sums)
    tensors = []
    for n in names:
        s = np.asarray(im.sums[n], "<f4")
        c = np.asarray(im.counts[n], "<f4").reshape(-1, 1)
        tensors.append((f"{n}.in_sum2", s))
        tensors.append((f"{n}.counts", c))
    kvs = [_kv("general.type", STR, "imatrix"), _kv("imatrix.datasets", ARR, list(im.datasets)),
           _kv("imatrix.chunk_count", U32, int(im.chunk_count)), _kv("imatrix.chunk_size", U32, int(im.chunk_size))]
    head = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs)) + b"".join(kvs)
    infos, blobs, off = [], [], 0
    for name, arr in tensors:
        dims = list(reversed(arr.shape))       # innermost first
        infos.append(_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
                     + struct.pack("<IQ", GGML_F32, off))
        raw = arr.tobytes()
        pad = (-len(raw)) % GGUF_ALIGN
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    meta = head + b"".join(infos)
    meta += b"\0" * ((-len(meta)) % GGUF_ALIGN)
    Path(path).write_bytes(meta + b"".join(blobs))


def write_dat(im, path):
    """Write `im` in llama.cpp's legacy format (values = mean square x ncall, ncall = chunks)."""
    names = sorted(im.sums)
    out = [struct.pack("<i", len(names))]
    chunk = max(int(im.chunk_size), 1)
    for n in names:
        s, c = im.sums[n], im.counts[n]
        if s.shape[0] != 1:
            raise ValueError(f"{n}: the legacy format holds one matrix per entry here")
        ncall = max(1, int((c.max() + chunk - 1) // chunk)) if im.chunk_size else max(1, int(im.chunk_count))
        vals = (s[0] / max(c[0], 1.0) * ncall).astype("<f4") if c[0] > 0 else np.full(s.shape[1], ncall, "<f4")
        b = n.encode("utf-8")
        out += [struct.pack("<i", len(b)), b, struct.pack("<ii", ncall, vals.size), vals.tobytes()]
    ds = (im.datasets[-1] if im.datasets else "").encode("utf-8")
    out += [struct.pack("<i", int(im.chunk_count)), struct.pack("<i", len(ds)), ds]
    Path(path).write_bytes(b"".join(out))


def _read_dat(data):
    im = Imatrix()
    o = 0

    def take(fmt):
        nonlocal o
        v = struct.unpack_from(fmt, data, o)
        o += struct.calcsize(fmt)
        return v

    (n,) = take("<i")
    if n < 1:
        raise ValueError("legacy imatrix: no entries")
    for _ in range(n):
        (ln,) = take("<i")
        name = data[o:o + ln].decode("utf-8")
        o += ln
        ncall, nval = take("<ii")
        if nval < 1:
            raise ValueError(f"legacy imatrix: entry {name} has {nval} values")
        vals = np.frombuffer(data, "<f4", nval, o).astype(np.float64)
        o += 4 * nval
        # value = mean(x^2) * ncall: keep sums so that sums / counts = value / ncall
        im.sums[name] = vals.reshape(1, -1)
        im.counts[name] = np.array([float(ncall)])
    if o + 4 <= len(data):
        (im.chunk_count,) = take("<i")
        if o + 4 <= len(data):
            (ln,) = take("<i")
            if ln > 0 and o + ln <= len(data):
                im.datasets.append(data[o:o + ln].decode("utf-8", "replace"))
    im.format = "dat"
    return im


def read(path):
    """Read a GGUF or legacy importance matrix (the format is detected from the magic, like llama.cpp)."""
    data = Path(path).read_bytes()
    parsed = _read_gguf(data) if len(data) >= 4 and struct.unpack_from("<I", data)[0] == GGUF_MAGIC else None
    if parsed is None:
        im = _read_dat(data)
    else:
        kv, tensors = parsed
        im = Imatrix()
        im.format = "gguf"
        im.datasets = list(kv.get("imatrix.datasets", []))
        im.chunk_count = int(kv.get("imatrix.chunk_count", 0))
        im.chunk_size = int(kv.get("imatrix.chunk_size", 0))
        for key, arr in tensors.items():
            if not key.endswith(".in_sum2"):
                continue
            name = key[:-len(".in_sum2")]
            cnt = tensors.get(name + ".counts")
            if cnt is None:
                raise ValueError(f"{name}: in_sum2 without counts")
            s = np.asarray(arr, np.float64).reshape(cnt.size, -1)
            im.sums[name] = s
            im.counts[name] = np.rint(np.asarray(cnt, np.float64).reshape(-1))
        if not im.sums:
            raise ValueError(f"{path}: no imatrix entries")
    im.sha256 = hashlib.sha256(data).hexdigest()
    return im


# ------------------------------------------------------------------------------- group mapping
_GROUP_TENSORS = {
    "qkv": ("attn_q", "attn_k", "attn_v"), "o": ("attn_output",),
    "mlp_in": ("ffn_gate", "ffn_up"), "gate_up": ("ffn_gate", "ffn_up"),
    "mlp_out": ("ffn_down",), "down": ("ffn_down",),
}
HEAD_TENSORS = ("output.weight", "token_embd.weight")


def group_entries(group):
    """llama.cpp tensor names behind a projection group name such as l03_qkv or head."""
    if group == "head":
        return list(HEAD_TENSORS)
    layer, kind = group.split("_", 1)
    i = int(layer.lstrip("l"))
    return [f"blk.{i}.{t}.weight" for t in _GROUP_TENSORS[kind]]


def group_importance(im, group, k=None):
    """(importance [K] float64, entry names used) for a group, or (None, []) when the file has none
    of its tensors. Entries of the same input are averaged."""
    names = [n for n in group_entries(group) if n in im.sums]
    if group == "head":
        names = names[:1]
    if not names:
        return None, []
    vals = [im.importance(n) for n in names]
    if any(v.ndim != 1 for v in vals):
        raise ValueError(f"{group}: expert (3D) entries are not a dense projection")
    if len({v.size for v in vals}) != 1:
        raise ValueError(f"{group}: entries of different widths {[v.size for v in vals]}")
    imp = np.mean(vals, 0)
    if k is not None and imp.size != k:
        raise ValueError(f"{group}: importance has {imp.size} channels, the weights {k}")
    return imp, names


# ------------------------------------------------------------------------------- compute from a model
class Collector:
    """Accumulates sum of squares of the inputs of nn.Linear modules under llama.cpp names."""

    def __init__(self, model, names):
        self.im = Imatrix()
        self.hooks = []
        for mod_name, gname in names.items():
            mod = model.get_submodule(mod_name)
            self.hooks.append(mod.register_forward_pre_hook(self._hook(gname)))

    def _hook(self, gname):
        def f(_mod, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
            self.im.add(gname, (x * x).sum(0).cpu().numpy(), x.shape[0])
        return f

    def close(self):
        for h in self.hooks:
            h.remove()


def llama_names(model):
    """HF module name -> llama.cpp tensor name for Llama/Qwen-family decoders."""
    out = {}
    for i in range(len(model.model.layers)):
        p = f"model.layers.{i}."
        for hf, gg in (("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
                       ("self_attn.o_proj", "attn_output"), ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"),
                       ("mlp.down_proj", "ffn_down")):
            out[p + hf] = f"blk.{i}.{gg}.weight"
    out["lm_head"] = "output.weight"
    return out


def compute(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(a.threads)
    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, local_files_only=True).to(dev).eval()
    ids = tok(Path(a.text).read_text(), return_tensors="pt").input_ids[0]
    if tok.bos_token_id is not None and getattr(tok, "add_bos_token", False):
        bos = tok.bos_token_id
    else:
        bos = None
    n = ids.numel() // a.ctx
    if a.chunks:
        n = min(n, a.chunks)
    col = Collector(model, llama_names(model))
    with torch.no_grad():
        for c in range(n):
            chunk = ids[c * a.ctx:(c + 1) * a.ctx].clone()
            if bos is not None:
                chunk[0] = bos
            model(chunk[None].to(dev))
    col.close()
    im = col.im
    im.datasets = [Path(a.text).name]
    im.chunk_count, im.chunk_size = n, a.ctx
    (write_dat if str(a.out).endswith(".dat") else write_gguf)(im, a.out)
    print(f"{a.out}: {len(im.sums)} entries, {n} chunks of {a.ctx}")


def info(a):
    im = read(a.file)
    print(json.dumps({"format": im.format, "sha256": im.sha256, "entries": len(im.sums), "datasets": im.datasets,
                      "chunk_count": im.chunk_count, "chunk_size": im.chunk_size,
                      "first": sorted(im.sums)[:4]}, indent=1, ensure_ascii=False))


def convert(a):
    im = read(a.src)
    (write_dat if str(a.dst).endswith(".dat") else write_gguf)(im, a.dst)


def compare(a):
    x, y = read(a.a), read(a.b)
    rows = []
    for n in sorted(set(x.sums) & set(y.sums)):
        u, v = x.importance(n).ravel(), y.importance(n).ravel()
        cos = float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-30))
        rows.append((n, cos, float(u.mean() / max(v.mean(), 1e-30))))
    for n, c, r in rows:
        print(f"{n:40s} cos {c:.6f} ratio {r:.4f}")
    cs = [c for _, c, _ in rows]
    print(f"{len(rows)} common entries; cosine min {min(cs):.6f} mean {np.mean(cs):.6f}; "
          f"only in A {len(set(x.sums) - set(y.sums))}, only in B {len(set(y.sums) - set(x.sums))}")


def selftest(_a):
    import tempfile
    rng = np.random.default_rng(0)
    im = Imatrix()
    im.datasets, im.chunk_count, im.chunk_size = ["calibration.txt"], 4, 512
    for i in range(2):
        x = rng.normal(size=(2048, 64)) * (1 + np.arange(64))
        for t in ("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up"):
            im.add(f"blk.{i}.{t}.weight", (x * x).sum(0), x.shape[0])
        h = rng.normal(size=(2048, 96))
        im.add(f"blk.{i}.ffn_down.weight", (h * h).sum(0), h.shape[0])
        im.add(f"blk.{i}.attn_output.weight", (x * x).sum(0), x.shape[0])
    im.add("output.weight", np.ones(64) * 2048 * 3, 2048)
    with tempfile.TemporaryDirectory() as d:
        for suffix in ("gguf", "dat"):
            path = Path(d) / f"t.{suffix}"
            (write_gguf if suffix == "gguf" else write_dat)(im, path)
            back = read(path)
            assert back.format == suffix and back.datasets == ["calibration.txt"], (back.format, back.datasets)
            assert back.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
            for n in im.sums:
                assert np.allclose(back.importance(n), im.importance(n), rtol=1e-6), n
            imp, ents = group_importance(back, "l01_qkv", 64)
            assert ents == ["blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight"]
            assert np.allclose(imp, im.importance("blk.1.attn_q.weight"), rtol=1e-6)
            assert group_importance(back, "l00_mlp_out", 96)[1] == ["blk.0.ffn_down.weight"]
            assert group_importance(back, "l00_down", 96)[1] == ["blk.0.ffn_down.weight"]
            assert np.allclose(group_importance(back, "head", 64)[0], 3.0)
            assert group_importance(back, "l05_o", 64) == (None, [])
            try:
                group_importance(back, "l00_qkv", 65)
                raise AssertionError("width mismatch not caught")
            except ValueError:
                pass
            r = back.ref(["blk.0.attn_q.weight"])
            assert set(r) == {"sha256", "format", "datasets", "chunk_count", "entries"} | ({"chunk_size"} if suffix == "gguf" else set())
    print("imatrix selftest: ok")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("info")
    s.add_argument("file")
    s = sub.add_parser("compute")
    s.add_argument("--model", required=True)
    s.add_argument("--text", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ctx", type=int, default=512)
    s.add_argument("--chunks", type=int, default=0)
    s.add_argument("--threads", type=int, default=16)
    s.add_argument("--device", default="cpu")
    s = sub.add_parser("convert")
    s.add_argument("src")
    s.add_argument("dst")
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    sub.add_parser("selftest")
    a = p.parse_args()
    {"info": info, "compute": compute, "convert": convert, "compare": compare, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
