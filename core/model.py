"""Transformer forward pass for small GGUF chat models (pure PyTorch, CPU).

Supported architectures: llama (Llama 2/3.x, SmolLM, TinyLlama, Mistral-style),
qwen2 (Qwen2/2.5), qwen3, phi3 (Phi-3/3.5-mini), gemma2, gemma3 (text).

Speed design (decode on a phone CPU is memory-bandwidth bound):
  * Weights are dequantized ONCE at load and kept resident.  The default is
    int8 with one scale per output row, multiplied with torch's fused
    int8-weight kernel (_weight_int8pack_mm): ~1 byte/param in RAM and the
    fastest matmul available to PyTorch on CPU.  Re-quantizing a Q4/Q5 weight
    to per-row int8 adds an error ~16x smaller than the 4/5-bit error itself.
  * If that kernel is missing (old torch) the weights are kept as float when
    they fit the RAM budget, otherwise as int8 dequantized per matmul.
  * The KV cache is fp16, allocated once, and reused across turns, so a new
    chat turn only has to process the tokens that were not seen before.
  * GQA attention groups query heads instead of copying K/V per head.
"""
import math
import os
import time

import torch
import torch.nn.functional as F

import gguf

SUPPORTED_ARCHS = ("llama", "qwen2", "qwen3", "phi3", "gemma2", "gemma3")

# ---------------------------------------------------------------------------
# kernel / precision selection
# ---------------------------------------------------------------------------


def _mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 4 * 1024 ** 3


def _bench(fn, reps=8):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


_DT = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}
WEIGHT_MODES = ("auto", "int8", "bf16", "f16", "f32")


def _dtname(dt):
    return str(dt).replace("torch.", "")


def probe_backend(pref="auto"):
    """Pick (weight storage, activation dtype) for this torch build + CPU.

    pref: auto | int8 | bf16 | f16 | f32
      int8      ~1 byte/param, fastest where torch has the fused kernel
      bf16/f16  ~2 bytes/param, closer to the exact GGUF weights
      f32       4 bytes/param, exact dequantized weights (reference quality)
    Returns dict(mode='int8'|'float', act=torch.dtype, fused=bool, note=str).
    Every candidate kernel is verified numerically (decode + prefill shapes)
    and timed before it is trusted.
    """
    pref = os.environ.get("GGUFCHAT_WEIGHTS", pref) or "auto"
    if pref not in WEIGHT_MODES:
        raise ValueError("weights must be one of %s" % ", ".join(WEIGHT_MODES))
    torch.manual_seed(1234)
    n, k = 1024, 2048
    w = torch.randn(n, k) * 0.05
    x1 = torch.randn(1, k)
    x32 = torch.randn(32, k)
    s = w.abs().amax(1) / 127.0
    q8 = torch.round(w / s[:, None]).to(torch.int8)
    w8 = q8.float() * s[:, None]

    def close(a, b):
        return bool(torch.isfinite(a).all()) and float((a.float() - b).abs().max()) <= 0.03 * float(b.abs().max())

    def score(make):
        """time of 16 decode matvecs + one 32-row prefill matmul, or None."""
        try:
            f1, f32_ = make(x1), make(x32)
            if not (close(f1(), F.linear(x1, make.ref)) and close(f32_(), F.linear(x32, make.ref))):
                return None
            return 16 * _bench(f1) + _bench(f32_, 3)
        except (RuntimeError, TypeError, AttributeError, NotImplementedError):
            return None

    if pref in ("auto", "int8") and hasattr(torch, "_weight_int8pack_mm"):
        best = None
        for dt in (torch.bfloat16, torch.float32):
            def make(x, dt=dt):
                xd, sd = x.to(dt), s.to(dt)
                return lambda: torch._weight_int8pack_mm(xd, q8, sd)
            make.ref = w8
            t = score(make)
            if t is not None and (best is None or t < best[0]):
                best = (t, dt)
        if best is not None:
            dt = best[1]
            # Prefill: an exact int8->act conversion + regular GEMM can beat the
            # fused kernel on many-row inputs (CPU dependent), so measure it.
            convert = False
            try:
                xp = torch.randn(128, k).to(dt)
                sd = s.to(dt)
                fused_t = _bench(lambda: torch._weight_int8pack_mm(xp, q8, sd), 3)
                conv_t = _bench(lambda: F.linear(xp, q8.to(dt)) * sd, 3)
                convert = conv_t < 0.85 * fused_t and close(F.linear(xp, q8.to(dt)) * sd, F.linear(xp.float(), w8))
            except (RuntimeError, TypeError):
                pass
            return dict(mode="int8", act=dt, fused=True, prefill_convert=convert,
                        note="int8 weights, fused kernel, %s activations%s" % (
                            _dtname(dt), ", GEMM prefill" if convert else ""))
    if pref == "int8":
        return dict(mode="int8", act=torch.float32, fused=False,
                    note="int8 weights, dequantized per matmul (no fused kernel in this torch: slow)")
    if pref in ("bf16", "f16", "f32"):
        cands = [_DT[pref], torch.float32]
    else:
        cands = [torch.bfloat16, torch.float16, torch.float32]
    best = None
    for dt in cands:
        def make(x, dt=dt):
            xd, wd = x.to(dt), w.to(dt)
            return lambda: F.linear(xd, wd)
        make.ref = w
        t = score(make)
        if t is None:
            continue
        if pref != "auto":
            best = (t, dt)
            break
        t *= 1.0 if dt == torch.float32 else 0.6     # half the RAM: prefer unless much slower
        if best is None or t < best[0]:
            best = (t, dt)
    dt = best[1] if best else torch.float32
    note = "%s weights" % _dtname(dt)
    if pref == "auto":
        note += " (no fused int8 kernel in this torch)"
    elif dt != _DT.get(pref, dt):
        note += " (%s matmul unsupported here)" % pref
    return dict(mode="float", act=dt, fused=False, note=note)


def pick_threads():
    """Use only the fast cores on big.LITTLE phones (slow cores stall GEMV)."""
    env = os.environ.get("GGUFCHAT_THREADS")
    if env:
        return max(1, int(env))
    n = os.cpu_count() or 4
    freqs = []
    for i in range(n):
        try:
            with open("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq" % i) as f:
                freqs.append(int(f.read().strip()))
        except (OSError, ValueError):
            freqs = []
            break
    if freqs and len(set(freqs)) > 1:
        top = max(freqs)
        fast = sum(1 for f in freqs if f >= 0.7 * top)
        return max(1, min(n, max(fast, 2)))
    return n


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------


class Linear(object):
    """y = x @ W.T (+ b), W resident as per-row int8 or as float."""

    __slots__ = ("q", "s", "w", "b", "act", "fused", "convert", "out_features")

    def __init__(self, chunks, rows, cols, bias, be):
        """chunks: iterable of float32 (r, cols) row blocks covering `rows` rows."""
        self.act = be["act"]
        self.fused = be["fused"]
        self.convert = be.get("prefill_convert", False)
        self.out_features = rows
        self.b = bias.float() if bias is not None else None
        int8 = be["mode"] == "int8"
        if int8:
            self.q = torch.empty(rows, cols, dtype=torch.int8)
            s = torch.empty(rows)
            self.w = None
        else:
            self.q = self.s = None
            self.w = torch.empty(rows, cols, dtype=self.act)
        r = 0
        for w in chunks:
            n = w.shape[0]
            if int8:
                sc = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-12)
                self.q[r:r + n] = torch.round(w / sc[:, None]).clamp_(-127, 127).to(torch.int8)
                s[r:r + n] = sc
            else:
                self.w[r:r + n] = w.to(self.act)
            r += n
        if r != rows:
            raise ValueError("tensor row count mismatch")
        if int8:
            self.s = s.to(self.act) if self.fused else s

    def __call__(self, x):
        if self.w is not None:
            y = F.linear(x.to(self.act), self.w).float()
        elif self.convert and x.shape[0] >= 64:
            y = (F.linear(x.to(self.act), self.q.to(self.act)) * self.s).float()
        elif self.fused:
            y = torch._weight_int8pack_mm(x.to(self.act).contiguous(), self.q, self.s).float()
        else:
            y = F.linear(x, self.q.float()) * self.s
        if self.b is not None:
            y = y + self.b
        return y

    def rows(self, idx):
        """Dequantized rows (used for tied embeddings)."""
        if self.w is not None:
            return self.w[idx].float()
        return self.q[idx].float() * self.s[idx].float()[..., None]

    def state(self):
        return {"q": self.q, "s": self.s, "w": self.w, "b": self.b}

    @classmethod
    def from_state(cls, st, be):
        self = cls.__new__(cls)
        self.act = be["act"]
        self.fused = be["fused"]
        self.convert = be.get("prefill_convert", False)
        self.q, self.s, self.w, self.b = st["q"], st["s"], st["w"], st["b"]
        self.out_features = (self.w if self.w is not None else self.q).shape[0]
        return self

    def nbytes(self):
        if self.w is not None:
            return self.w.numel() * self.w.element_size()
        return self.q.numel() + self.s.numel() * 4


def _gelu_tanh(x):
    try:
        return F.gelu(x, approximate="tanh")
    except TypeError:  # torch < 1.12
        return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def rms_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class Layer(object):
    pass


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


def _s(g, key, default=None):
    return g.get_str(key, default)


class Model(object):
    def __init__(self, g, n_ctx=2048, backend=None, log=None, cache_dir=None):
        log = log or (lambda m: None)
        t0 = time.time()
        kv = g.kv
        arch = _s(g, "general.architecture")
        if arch not in SUPPORTED_ARCHS:
            raise ValueError("unsupported architecture %r (supported: %s)" % (arch, ", ".join(SUPPORTED_ARCHS)))
        self.arch = arch
        p = arch + "."
        be = backend or probe_backend()
        self.backend = be
        hidden = int(kv[p + "embedding_length"])
        self.hidden = hidden
        self.n_layers = int(kv[p + "block_count"])
        nh = int(kv[p + "attention.head_count"])
        nkv = kv.get(p + "attention.head_count_kv", nh)
        if isinstance(nkv, list):
            nkv = nkv[0]
        nkv = int(nkv)
        hd = int(kv.get(p + "attention.key_length", hidden // nh))
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.n_rot = int(kv.get(p + "rope.dimension_count", hd))
        self.eps = float(kv.get(p + "attention.layer_norm_rms_epsilon", 1e-5))
        train_ctx = int(kv.get(p + "context_length", 4096))
        self.n_ctx = max(256, min(int(n_ctx), train_ctx))
        self.attn_scale = 1.0 / math.sqrt(hd)
        self.attn_softcap = None
        self.final_softcap = None
        self.embed_scale = None
        self.act_fn = F.silu
        self.swa = [None] * self.n_layers
        if arch in ("gemma2", "gemma3"):
            self.embed_scale = math.sqrt(hidden)
            self.act_fn = _gelu_tanh
            qpa = kv.get(p + "attention.query_pre_attn_scalar")  # not always exported
            if qpa:
                self.attn_scale = 1.0 / math.sqrt(float(qpa))
        if arch == "gemma2":
            self.attn_softcap = float(kv.get(p + "attn_logit_softcapping", 50.0)) or None
            self.final_softcap = float(kv.get(p + "final_logit_softcapping", 30.0)) or None
            win = int(kv.get(p + "attention.sliding_window", 4096))
            self.swa = [win if i % 2 == 0 else None for i in range(self.n_layers)]
        if arch == "gemma3":
            win = int(kv.get(p + "attention.sliding_window", 512))
            self.swa = [win if (i + 1) % 6 != 0 else None for i in range(self.n_layers)]
        if arch == "phi3":
            win = kv.get(p + "attention.sliding_window")
            if win:
                self.swa = [int(win)] * self.n_layers

        # ---- RoPE tables -------------------------------------------------
        base = float(kv.get(p + "rope.freq_base", 10000.0))
        factors = None
        if "rope_freqs.weight" in g.tensors:                       # llama 3.x
            factors = gguf.read_tensor(g, g.tensors["rope_freqs.weight"])
        elif "rope_factors_long.weight" in g.tensors:                # phi-3.5 longrope
            orig = int(kv.get(p + "rope.scaling.original_context_length", train_ctx))
            name = "rope_factors_short.weight" if self.n_ctx <= orig else "rope_factors_long.weight"
            factors = gguf.read_tensor(g, g.tensors[name])
        scale = 1.0
        if _s(g, p + "rope.scaling.type") == "linear":
            scale = float(kv.get(p + "rope.scaling.factor", 1.0)) or 1.0
        mscale = float(kv.get(p + "rope.scaling.attn_factor", 1.0))
        self._rope_main = self._rope_table(base, factors, scale, mscale)
        self.rope = [self._rope_main] * self.n_layers
        if arch == "gemma3":
            local = self._rope_table(10000.0, None, 1.0, 1.0)
            self.rope = [local if self.swa[i] else self._rope_main for i in range(self.n_layers)]

        # ---- weights -----------------------------------------------------
        T = g.tensors

        def need(name):
            if name not in T:
                raise ValueError("missing tensor %s in GGUF file" % name)
            return T[name]

        def vec(name):
            return gguf.read_tensor(g, T[name]).float() if name in T else None

        cache_file = self._cache_file(g, be, cache_dir)
        cached = {}
        if cache_file and os.path.exists(cache_file):
            try:
                cached = torch.load(cache_file)
                log("using converted-weight cache")
            except Exception:
                cached = {}
        states = {}

        def lin(*parts):
            """Linear from one or more row ranges stacked vertically.

            part = (name, row0, row1, permute_spec, bias); row1 None = all rows.
            Stacking (e.g. Q|K|V or gate|up) gives one matmul instead of 2-3;
            per-row int8 scales keep the concatenation exact.
            """
            key = ";".join("%s:%s:%s" % (pt[0], pt[1], pt[2]) for pt in parts)
            if key in cached:
                lin_ = Linear.from_state(cached[key], be)
                states[key] = cached[key]
                return lin_
            chunks, biases, rows, cols = [], [], 0, None
            any_bias = any(pt[4] is not None for pt in parts)
            for name, row0, row1, perm, bias in parts:
                info = need(name)
                row1 = info.shape[0] if row1 is None else row1
                cols = info.shape[1]
                n = row1 - row0
                if perm:
                    chunks.append([self._unpermute_rows(gguf.read_tensor(g, info, row0, row1), perm)])
                    if bias is not None:
                        bias = self._unpermute_rows(bias[:, None], perm)[:, 0]
                else:
                    chunks.append(self._row_chunks(g, info, row0, row1))
                if any_bias:
                    biases.append(bias if bias is not None else torch.zeros(n))
                rows += n
            flat = (c for group in chunks for c in group)
            lin_ = Linear(flat, rows, cols, torch.cat(biases) if any_bias else None, be)
            states[key] = lin_.state()
            return lin_

        def one(name, bias=None):
            return lin((name, 0, None, None, bias))

        # llama GGUFs store q/k rows in the interleaved (GPT-J) RoPE order;
        # reorder once so every arch can use the cheaper half-split rotation.
        interleaved = arch == "llama"
        self.layers = []
        for i in range(self.n_layers):
            b = "blk.%d." % i
            L = Layer()
            L.attn_norm = vec(b + "attn_norm.weight")
            L.ffn_norm = vec(b + "ffn_norm.weight")
            L.post_attn_norm = vec(b + "post_attention_norm.weight")
            L.post_ffn_norm = vec(b + "post_ffw_norm.weight")
            L.q_norm = vec(b + "attn_q_norm.weight")
            L.k_norm = vec(b + "attn_k_norm.weight")
            if b + "attn_qkv.weight" in T:                         # phi3: already fused
                L.qkv = one(b + "attn_qkv.weight", vec(b + "attn_qkv.bias"))
            else:
                ph = (nh, hd, self.n_rot) if interleaved else None
                pk = (nkv, hd, self.n_rot) if interleaved else None
                L.qkv = lin((b + "attn_q.weight", 0, None, ph, vec(b + "attn_q.bias")),
                            (b + "attn_k.weight", 0, None, pk, vec(b + "attn_k.bias")),
                            (b + "attn_v.weight", 0, None, None, vec(b + "attn_v.bias")))
            L.o = one(b + "attn_output.weight", vec(b + "attn_output.bias"))
            if b + "ffn_gate.weight" in T:
                L.gate_up = lin((b + "ffn_gate.weight", 0, None, None, None),
                                (b + "ffn_up.weight", 0, None, None, None))
            else:                                                   # phi3: up holds gate|up
                L.gate_up = one(b + "ffn_up.weight")
            L.n_ff = L.gate_up.out_features // 2
            L.down = one(b + "ffn_down.weight")
            self.layers.append(L)
            if i == 0 or (i + 1) % 8 == 0:
                log("loading layers %d/%d" % (i + 1, self.n_layers))
        self.out_norm = vec("output_norm.weight")
        emb = need("token_embd.weight")
        self.vocab = emb.shape[0]
        if "output.weight" in T:
            self.head = one("output.weight")
            self._embed_info = emb                                  # rows read from mmap
            self._g = g
        else:
            self.head = lin(("token_embd.weight", 0, None, None, None))
            self._embed_info = None
        # fp32 KV avoids converting the whole cache every decode step (~2x
        # faster attention at long context); fall back to fp16 when large.
        kv_env = os.environ.get("GGUFCHAT_KV")
        f32_bytes = 2 * self.n_layers * self.nkv * self.n_ctx * self.hd * 4
        if kv_env in ("f16", "f32"):
            self.kv_dtype = torch.float32 if kv_env == "f32" else torch.float16
        else:
            self.kv_dtype = torch.float32 if f32_bytes <= 512 * 1024 ** 2 else torch.float16
        shape = (self.nkv, self.n_ctx, self.hd)
        self.cache_k = [torch.zeros(shape, dtype=self.kv_dtype) for _ in range(self.n_layers)]
        self.cache_v = [torch.zeros(shape, dtype=self.kv_dtype) for _ in range(self.n_layers)]
        self.cached_tokens = []          # tokens whose K/V are valid in cache[:len]
        if cache_file and len(cached) != len(states):
            try:
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                tmp = cache_file + ".tmp"
                torch.save(states, tmp)
                os.replace(tmp, cache_file)
                log("saved converted-weight cache")
            except OSError:
                pass
        self.load_seconds = time.time() - t0

    # -- load helpers -------------------------------------------------------
    @staticmethod
    def _cache_file(g, be, cache_dir):
        """Converted weights depend on the file and on the chosen kernel setup."""
        if not cache_dir:
            return None
        st = os.stat(g.path)
        tag = "%s-%d-%d-%s-%s-%d-v1" % (os.path.basename(g.path), st.st_size, int(st.st_mtime),
                                       be["mode"], _dtname(be["act"]), int(be["fused"]))
        return os.path.join(os.path.expanduser(cache_dir), tag + ".pt")

    @staticmethod
    def _row_chunks(g, info, row0, row1, chunk_bytes=32 * 1024 * 1024):
        """Yield float32 row blocks (bounded size keeps peak RAM low on phones)."""
        step = max(1, chunk_bytes // (info.shape[1] * 4))
        for r in range(row0, row1, step):
            yield gguf.read_tensor(g, info, r, min(row1, r + step))

    @staticmethod
    def _unpermute_rows(w, spec):
        n_head, hd, n_rot = spec
        w = w.reshape(n_head, hd, -1)
        rot = w[:, :n_rot]
        rot = torch.cat([rot[:, 0::2], rot[:, 1::2]], dim=1)   # (x0,x1,x2,x3..) -> (x0,x2..|x1,x3..)
        return torch.cat([rot, w[:, n_rot:]], dim=1).reshape(n_head * hd, -1)

    def _rope_table(self, base, factors, scale, mscale):
        half = self.n_rot // 2
        inv = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / self.n_rot))
        if factors is not None:
            inv = inv / factors[:half].double()
        pos = torch.arange(self.n_ctx, dtype=torch.float64) / scale
        ang = pos[:, None] * inv[None, :]
        return (ang.cos() * mscale).float(), (ang.sin() * mscale).float()

    def weight_bytes(self):
        n = 0
        for L in self.layers:
            for lin in (L.qkv, L.o, L.gate_up, L.down):
                n += lin.nbytes()
        return n + self.head.nbytes()

    def kv_bytes(self):
        return 2 * self.n_layers * self.nkv * self.n_ctx * self.hd * self.cache_k[0].element_size()

    # -- forward ------------------------------------------------------------
    def embed(self, tokens):
        if self._embed_info is None:
            x = self.head.rows(tokens)
        else:
            x = gguf.read_rows(self._g, self._embed_info, tokens)
        if self.embed_scale is not None:
            x = x * self.embed_scale
        return x

    def _rope(self, x, cos, sin):
        r = self.n_rot
        h = r // 2
        x1 = x[..., :h]
        x2 = x[..., h:r]
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        if r < x.shape[-1]:
            out = torch.cat([out, x[..., r:]], dim=-1)
        return out

    def _attention(self, i, L, h, pos0):
        t = h.shape[0]
        nh, nkv, hd = self.nh, self.nkv, self.hd
        qkv = L.qkv(h)
        qd, kd = nh * hd, nkv * hd
        q = qkv[:, :qd].reshape(t, nh, hd)
        k = qkv[:, qd:qd + kd].reshape(t, nkv, hd)
        v = qkv[:, qd + kd:].reshape(t, nkv, hd)
        if L.q_norm is not None:
            q = rms_norm(q, L.q_norm, self.eps)
            k = rms_norm(k, L.k_norm, self.eps)
        cos, sin = self.rope[i]
        cos = cos[pos0:pos0 + t, None, :]
        sin = sin[pos0:pos0 + t, None, :]
        q = self._rope(q, cos, sin)
        k = self._rope(k, cos, sin)
        end = pos0 + t
        ck, cv = self.cache_k[i], self.cache_v[i]
        ck[:, pos0:end] = k.transpose(0, 1).to(self.kv_dtype)
        cv[:, pos0:end] = v.transpose(0, 1).to(self.kv_dtype)
        win = self.swa[i]
        start = 0
        if win is not None and t == 1:
            start = max(0, end - win)
        kk = ck[:, start:end]                               # (nkv, Lk, hd)
        vv = cv[:, start:end]
        if kk.dtype != torch.float32:
            kk, vv = kk.float(), vv.float()
        rep = nh // nkv
        qg = q.view(t, nkv, rep, hd).permute(1, 2, 0, 3).reshape(nkv, rep * t, hd)
        scores = torch.matmul(qg, kk.transpose(1, 2)) * self.attn_scale
        if self.attn_softcap:
            scores = torch.tanh(scores / self.attn_softcap) * self.attn_softcap
        if t > 1:
            qpos = torch.arange(pos0, end)[:, None]
            kpos = torch.arange(start, end)[None, :]
            mask = kpos > qpos
            if win is not None:
                mask = mask | (qpos - kpos >= win)
            scores = scores.view(nkv, rep, t, -1).masked_fill(mask, float("-inf")).view(nkv, rep * t, -1)
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, vv)                       # (nkv, rep*t, hd)
        out = out.view(nkv, rep, t, hd).permute(2, 0, 1, 3).reshape(t, nh * hd)
        return L.o(out)

    def forward(self, tokens, pos0, last_only=True):
        """tokens: list[int]. Writes K/V at [pos0, pos0+len). Returns logits."""
        idx = torch.tensor(tokens, dtype=torch.long)
        x = self.embed(idx)
        for i, L in enumerate(self.layers):
            h = rms_norm(x, L.attn_norm, self.eps)
            a = self._attention(i, L, h, pos0)
            if L.post_attn_norm is not None:
                a = rms_norm(a, L.post_attn_norm, self.eps)
            x = x + a
            h = rms_norm(x, L.ffn_norm, self.eps)
            gu = L.gate_up(h)
            m = L.down(self.act_fn(gu[:, :L.n_ff]) * gu[:, L.n_ff:])
            if L.post_ffn_norm is not None:
                m = rms_norm(m, L.post_ffn_norm, self.eps)
            x = x + m
        if last_only:
            x = x[-1:]
        x = rms_norm(x, self.out_norm, self.eps)
        logits = self.head(x)
        if self.final_softcap:
            logits = torch.tanh(logits / self.final_softcap) * self.final_softcap
        return logits

    # -- prompt processing with KV reuse ------------------------------------
    def prefill(self, tokens, chunk=256):
        """Make the cache hold exactly `tokens`; returns logits of the last one.

        Tokens shared with the previous call's sequence are not recomputed.
        Sliding-window layers are recomputed whenever a chunk spans the window,
        which the chunked prefill handles through its causal+window mask.
        """
        if len(tokens) > self.n_ctx:
            raise ValueError("prompt longer than context")
        common = 0
        old = self.cached_tokens
        lim = min(len(old), len(tokens) - 1)   # always recompute >= 1 token for logits
        while common < lim and old[common] == tokens[common]:
            common += 1
        self.cached_tokens = list(tokens[:common])
        logits = None
        pos = common
        while pos < len(tokens):
            part = tokens[pos:pos + chunk]
            logits = self.forward(part, pos)
            pos += len(part)
            self.cached_tokens.extend(part)
        return logits[-1], common

    def step(self, token):
        pos = len(self.cached_tokens)
        if pos >= self.n_ctx:
            raise ValueError("context full")
        logits = self.forward([token], pos)
        self.cached_tokens.append(token)
        return logits[-1]
