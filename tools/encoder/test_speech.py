# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Nonzero Conformer fixtures with independent FP32 speech references."""

from pathlib import Path
import tempfile
import torch
import torch.nn.functional as F

from speech import speech
from test_models import Fixture


class Audio(Fixture):
    def __init__(self, root, nemo):
        t = 17 if nemo else 13
        self.nemo = nemo
        self.v = 96 if nemo else 128
        super().__init__(root, "nemotron" if nemo else "granite-ctc", t, self.v)
        self.c = dict(
            vocab_size=self.v,
            blank_token_id=self.v - 1,
            max_symbols_per_step=10,
            decoder_hidden_size=64,
            num_decoder_layers=2,
            num_prompts=64,
            default_prompt_id=17,
            encoder_config=dict(
                hidden_size=64,
                num_hidden_layers=2,
                num_mel_bins=64 if nemo else 16,
                subsampling_conv_channels=64,
                num_attention_heads=1,
                default_num_lookahead_tokens=1,
                sliding_window=3,
                context_size=8,
                max_position_embeddings=128,
                subsample_layers=[] if nemo else [0, 1],
            ),
        )
        self.input = torch.randn(t, 64)

    def linear(self, x, key, size=64, bias=True, gain=0.65):
        if key + ".weight" not in self.w:
            self.weight(key + ".weight", size, x.size(-1), gain=gain)
            if bias:
                self.weight(key + ".bias", size, gain=0.07)
        w = torch.from_numpy(self.w[key + ".weight"])
        b = torch.from_numpy(self.w[key + ".bias"]) if bias else None
        y = F.linear(x, w, b)
        if key.endswith((".linear2", ".o_proj", "conv2", "lin2")) or key in {
            "encoder.subsampling.linear",
            "encoder.out",
            "encoder.out_mid",
            "encoder_projector",
        }:
            self.p.targets[key].append(y)
        if key in ("decoder.decoder_projector", "joint.head") and key not in self.p.targets:
            self.p.targets[key].append(y)
        return y

    def ln(self, x, key):
        gamma = self.weight(key + ".weight", x.size(-1))
        gamma.add_(1.0)
        beta = self.weight(key + ".bias", x.size(-1))
        return F.layer_norm(x, (x.size(-1),), gamma, beta)

    def stem(self, x):
        name = "encoder.subsampling."
        x = x[None, None]
        for i in range(3):
            base = name + "conv_in" if i == 0 else name + f"layers.{i - 1}.depthwise_conv"
            w = self.weight(base + ".weight", 64, 1, 3, 3, gain=0.45)
            bias = self.weight(base + ".bias", 64)
            x = F.conv2d(F.pad(x, (2, 1, 2, 1)), w, bias, stride=2, groups=1 if i == 0 else 64)
            if i:
                base = name + f"layers.{i - 1}.pointwise_conv"
                w = self.weight(base + ".weight", 64, 64, 1, 1, gain=0.1)
                bias = self.weight(base + ".bias", 64)
                x = F.conv2d(x, w, bias)
            x = x.relu()
        return self.linear(x.transpose(1, 2).flatten(2)[0], name + "linear")

    def ff(self, x, key, number):
        z = self.ln(x, key + "norm_feed_forward" + number)
        prefix = key + "feed_forward" + number
        z = F.silu(self.linear(z, prefix + ".linear1", 128, not self.nemo))
        return x + 0.5 * self.linear(z, prefix + ".linear2", 64, not self.nemo)

    def attention(self, x, key):
        a = key + "self_attn."
        z = self.ln(x, key + "norm_self_att")
        q, k, v = [self.linear(z, a + s + "_proj", bias=False) for s in "qkv"]
        t = torch.arange(len(x))
        distance = t[:, None] - t[None, :]
        if self.nemo:
            pos = distance[:, :, None] / 10000.0 ** (torch.arange(0, 64, 2) / 64)
            emb = torch.stack([pos.sin(), pos.cos()], -1).flatten(-2)
            r = self.linear(emb, a + "relative_k_proj", bias=False)
            u = self.weight(a + "bias_u", 1, 64)
            b = self.weight(a + "bias_v", 1, 64)
            score = (q + u) @ k.T + torch.einsum("td,tsd->ts", q + b, r)
            chunk = t // 2
            allowed = (chunk[:, None] - chunk[None, :]).abs() <= 1
            allowed &= chunk[:, None] >= chunk[None, :]
        else:
            r = self.weight(a + "rel_pos_emb.weight", 257, 64)[128 + distance]
            score = torch.einsum("td,tsd->ts", q, k[None, :, :] + r)
            allowed = t[:, None] // 8 == t[None, :] // 8
        a_out = (score / 8).masked_fill(~allowed, -torch.inf).softmax(-1) @ v
        return x + self.linear(a_out, a + "o_proj", bias=not self.nemo)

    def conv(self, x, key):
        n = 64 if self.nemo else 128
        name = key + "conv."
        base = name + ("pointwise_conv" if self.nemo else "pointwise_lin")
        z = self.ln(x, key + "norm_conv")
        z = F.glu(self.linear(z, base + "1", n * 2, not self.nemo))
        k = 9 if self.nemo else 7
        w = self.weight(name + "depthwise_conv.weight", n, 1, k)
        y = F.conv1d(
            F.pad(z.T[None], (8, 0) if self.nemo else (3, 3)), w, stride=1 if self.nemo else 2, groups=n
        )
        if self.nemo:
            z = self.ln(y[0].T, name + "norm")
        else:
            gamma, beta, mu, var = [
                self.weight(name + "norm." + s, n) for s in ("weight", "bias", "running_mean", "running_var")
            ]
            gamma.add_(1.0)
            var.add_(1.0)
            z = F.batch_norm(y, mu, var, gamma, beta, training=False)[0].T
            x = F.avg_pool1d(x.T[None], 2)[0].T
            z = z[: len(x)]
        return x + self.linear(F.silu(z), base + "2", bias=not self.nemo)

    def predictor(self, h):
        prompt = torch.eye(64)[17].expand(len(h), -1)
        z = self.linear(torch.cat([h, prompt], -1), "prompt_projector.linear_1", 128)
        z = self.linear(z.relu(), "prompt_projector.linear_2")
        frames = self.linear(z, "encoder_projector")
        table = self.weight("decoder.embedding.weight", self.v, 64, gain=3.0)
        lstm = torch.nn.LSTM(64, 64, 2)
        for key, param in lstm.named_parameters():
            self.w["decoder.lstm." + key] = param.detach().numpy()
        # Score the start prediction high for a label. Subsequent symbols
        # use the updated state. Include both blank and nonblank decisions.
        blank = self.v - 1

        def predict(token, state=None):
            h, state = lstm(table[token].reshape(1, 1, 64), state)
            return self.linear(h[0, 0], "decoder.decoder_projector"), state

        pred, state = predict(blank)
        next_pred, _ = predict(3, state)
        direction = (pred - next_pred) * 100
        self.w["joint.head.weight"] = torch.zeros(self.v, 64).numpy()
        self.w["joint.head.weight"][3] = direction.numpy()
        bias = torch.full((self.v,), -100.0)
        bias[blank] = 0.0
        x1 = (frames[0] + pred).relu()
        x2 = (frames[0] + next_pred).relu()
        bias[3] = -direction @ ((x1 + x2) / 2)
        self.w["joint.head.bias"] = bias.numpy()
        result = []
        for frame in frames:
            for _ in range(10):
                scores = self.linear((frame + pred).relu(), "joint.head", self.v)
                index = int(scores.argmax())
                result.append(index)
                if index == blank:
                    break
                pred, state = predict(index, state)
        assert blank in result and 3 in result
        return result

    def reference(self):
        x = self.stem(self.input) if self.nemo else self.linear(self.input, "encoder.input_linear")
        for i in range(2):
            key = f"encoder.layers.{i}."
            x = self.ff(x, key, "1")
            x = self.attention(x, key)
            x = self.conv(x, key)
            x = self.ln(self.ff(x, key, "2"), key + "norm_out")
            if not self.nemo and i == 0:
                prob = self.linear(x, "encoder.out", self.v).softmax(-1)
                x = x + self.linear(prob, "encoder.out_mid")
        if self.nemo:
            return self.predictor(x)
        return self.linear(x, "encoder.out", self.v).argmax(-1).tolist()


def check():
    torch.set_num_threads(1)
    torch.manual_seed(881)
    for nemo in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            f = Audio(Path(tmp), nemo)
            with torch.no_grad():
                ref = f.reference()
            with f.p as p:
                speech(p, f.w, f.c)
            for hybrid in (False, True):
                actual = f.run(f.input, hybrid=hybrid).tolist()
                print(f.family, hybrid, "IDs", actual, "FP32", ref, flush=True)
                assert actual == ref
            f.run(f.input[:-1], fail=True)


if __name__ == "__main__":
    check()
