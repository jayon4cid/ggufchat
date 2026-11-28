import math

import torch
import torch.nn.functional as F
from torch import nn

import gguf

_SIXBIT_RUNS = [0, 2, 4, 6, 8, 10, 12, 14, 8, 10, 12, 14, 16, 18, 20, 22]
_MATERIALIZE_LIMIT = 192 * 1024 * 1024


def _to_float(t):
    if isinstance(t, gguf.Packed):
        return t.dequant(torch.float32)
    return t.float()


def _maybe_materialize(t):
    if isinstance(t, gguf.Packed) and t.num_bytes() <= _MATERIALIZE_LIMIT:
        return t.dequant(torch.float16)
    return t


class QLinear(nn.Module):
    def __init__(self, w, bias=None):
        super().__init__()
        self.w = w
        self.bias = bias

    def forward(self, x):
        if isinstance(self.w, gguf.Packed):
            wt = self.w.dequant(x.dtype)
        elif self.w.dtype == x.dtype:
            wt = self.w
        else:
            wt = self.w.to(x.dtype)
        return F.linear(x, wt, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = _to_float(weight)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight).to(x.dtype)


def _apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1) * cos + torch.cat([x1, x2], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, hidden, n_heads, n_kv, eps, rope_base, q, k, v, o, q_norm=None, k_norm=None, biases=None):
        super().__init__()
        self.nh = n_heads
        self.nkv = n_kv
        self.hd = hidden // n_heads
        self.rope_base = rope_base
        bias = biases[0] if biases else None
        self.q = QLinear(q, bias)
        self.k = QLinear(k, biases[1] if biases else None)
        self.v = QLinear(v, biases[2] if biases else None)
        self.o = QLinear(o, None)
        self.q_norm = RMSNorm(q_norm, eps) if q_norm is not None else None
        self.k_norm = RMSNorm(k_norm, eps) if k_norm is not None else None

    def forward(self, x, pos0, cache):
        t = x.shape[1]
        q = self.q(x).view(t, self.nh, self.hd)
        k = self.k(x).view(t, self.nkv, self.hd)
        v = self.v(x).view(t, self.nkv, self.hd)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        positions = pos0 + torch.arange(t)
        inv = 1.0 / (self.rope_base ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        freqs = positions.float()[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos(), emb.sin()
        q = _apply_rope(q, cos[:, None, :], sin[:, None, :])
        k = _apply_rope(k, cos[:, None, :], sin[:, None, :])
        ck, cv = cache
        ck[:, pos0:pos0 + t] = k.permute(1, 0, 2).to(ck.dtype)
        cv[:, pos0:pos0 + t] = v.permute(1, 0, 2).to(cv.dtype)
        kk = ck[:, :pos0 + t].float()
        vv = cv[:, :pos0 + t].float()
        rep = self.nh // self.nkv
        if rep > 1:
            kk = kk.repeat_interleave(rep, dim=0)
            vv = vv.repeat_interleave(rep, dim=0)
        q = q.permute(1, 0, 2)
        scores = torch.matmul(q, kk.transpose(-1, -2)) / math.sqrt(self.hd)
        if t > 1:
            mask = torch.triu(torch.ones(t, t + pos0, dtype=torch.bool), diagonal=pos0 + 1)
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(probs, vv)
        out = out.permute(1, 0, 2).reshape(t, -1)
        return self.o(out)


class MLP(nn.Module):
    def __init__(self, gate, up, down):
        super().__init__()
        self.gate = QLinear(gate)
        self.up = QLinear(up)
        self.down = QLinear(down)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, attn_norm, attn, ffn_norm, mlp):
        super().__init__()
        self.attn_norm = attn_norm
        self.attn = attn
        self.ffn_norm = ffn_norm
        self.mlp = mlp

    def forward(self, x, pos0, cache):
        h = self.attn_norm(x) if self.attn_norm is not None else x
        x = x + self.attn(h, pos0, cache)
        h = self.ffn_norm(x) if self.ffn_norm is not None else x
        return x + self.mlp(h)


class Model(nn.Module):
    def __init__(self, kv, weights):
        super().__init__()
        arch = _s(kv, "general.architecture")
        if arch not in ("llama", "qwen2"):
            raise ValueError("unsupported architecture %r (supported: llama, qwen2)" % arch)
        p = arch
        hidden = int(kv[p + ".embedding_length"])
        self.n_layers = int(kv[p + ".block_count"])
        n_heads = int(kv[p + ".attention.head_count"])
        n_kv = int(kv.get(p + ".attention.head_count_kv", n_heads))
        rope_base = float(kv.get(p + ".rope.freq_base", 10000.0))
        eps = float(kv.get(p + ".attention.layer_norm_rms_epsilon", 1e-5))
        self.context_length = min(int(kv.get(p + ".context_length", 2048)), 1024)
        has_bias = bool(kv.get(p + ".attention.bias", False))

        self.embed = _maybe_materialize(self._need(weights, "token_embd.weight"))
        head_src = weights.get("output.weight", weights["token_embd.weight"])
        self.head = QLinear(_maybe_materialize(head_src))

        self.blocks = nn.ModuleList()
        for i in range(self.n_layers):
            b = "blk.%d." % i
            attn = Attention(
                hidden, n_heads, n_kv, eps, rope_base,
                self._need(weights, b + "attn_q.weight"),
                self._need(weights, b + "attn_k.weight"),
                self._need(weights, b + "attn_v.weight"),
                self._need(weights, b + "attn_output.weight"),
                q_norm=weights.get(b + "attn_q_norm.weight"),
                k_norm=weights.get(b + "attn_k_norm.weight"),
                biases=[self._need(weights, b + "attn_q.bias"),
                        self._need(weights, b + "attn_k.bias"),
                        self._need(weights, b + "attn_v.bias")] if has_bias else None,
            )
            mlp = MLP(
                self._need(weights, b + "ffn_gate.weight"),
                self._need(weights, b + "ffn_up.weight"),
                self._need(weights, b + "ffn_down.weight"),
            )
            attn_norm = RMSNorm(weights[b + "attn_norm.weight"], eps) if b + "attn_norm.weight" in weights else None
            ffn_norm = RMSNorm(weights[b + "ffn_norm.weight"], eps) if b + "ffn_norm.weight" in weights else None
            self.blocks.append(Block(attn_norm, attn, ffn_norm, mlp))
        self.norm = RMSNorm(self._need(weights, "output_norm.weight"), eps)

    def _need(self, weights, name):
        if name not in weights:
            raise ValueError("missing tensor %s in GGUF file" % name)
        return weights[name]

    def embed_tokens(self, tokens):
        if isinstance(self.embed, gguf.Packed):
            return self.embed.dequant_rows(tokens).float()
        return F.embedding(tokens, self.embed).float()

    def new_cache(self, seq_cap=None):
        cap = self.context_length if seq_cap is None else min(seq_cap, self.context_length)
        caches = []
        for block in self.blocks:
            a = block.attn
            shape = (a.nkv, cap, a.hd)
            caches.append([torch.zeros(shape, dtype=torch.float16), torch.zeros(shape, dtype=torch.float16)])
        return caches

    def forward(self, tokens, pos0, caches):
        x = self.embed_tokens(tokens)
        for i, block in enumerate(self.blocks):
            x = block(x, pos0, caches[i])
        x = self.norm(x)
        return self.head(x)



def _s(kv, key):
    v = kv[key]
    return v.decode() if isinstance(v, bytes) else str(v)
