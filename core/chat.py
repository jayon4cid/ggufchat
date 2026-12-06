"""Chat session on top of the llama.cpp backend (used by the TUI).

Public API (kept stable for the frontends):
    load_model(path, **opts) -> info string
    stream_reply(text, max_new_tokens=None) -> generator of text chunks
    chat_reply(text, max_new_tokens=None) -> full reply
    reset(), info(), stats(), set_system(text), configure(**sampling)
"""
import codecs
import datetime
import json
import os
import re
import time
import warnings

import numpy as np

import llamacpp_backend

warnings.filterwarnings("ignore", message=".*NumPy array is not writable.*")

MAX_NEW_TOKENS = 512
# Context window: "auto" = AUTO_CTX tokens (capped by the model's training
# length), lowered automatically when RAM is short (see plan_memory).
AUTO_CTX = 4096
DEFAULT_CTX = "auto"
# Pixel 8 Pro (Tensor G3): 1x Cortex-X3 + 4x Cortex-A715 are the big cores; the
# 4x A510 efficiency cores would slow every step down.  Override: --threads.
THREADS = 5
# llama.cpp file types (general.file_type): 4-bit up to Q5_K_M, the 4-bit
# importance quants, and Q8_0 for small models only.
ALLOWED_FTYPES = {2: "Q4_0", 3: "Q4_1", 14: "Q4_K_S", 15: "Q4_K_M",
                  8: "Q5_0", 9: "Q5_1", 16: "Q5_K_S", 17: "Q5_K_M",
                  25: "IQ4_NL", 30: "IQ4_XS", 7: "Q8_0"}
# Up to ~5 GB fits a 7-8B Q4_K_M on a 12 GB phone (Pixel 8 Pro); Q8_0 is only
# worth it (and only safe) for small models, so it gets a lower cap.
MAX_GB = float(os.environ.get("GGUFCHAT_MAX_GB", "5.0"))
Q8_MAX_GB = min(MAX_GB, 4.5)
# RAM planning: share of MemAvailable we allow ourselves, and a reserve for
# llama.cpp's compute buffers, Python and the terminal.
RAM_SHARE = 0.85
RAM_RESERVE_GB = 0.5
# Only the last N (user, reply) pairs are remembered and sent back to the model;
# older turns are dropped from memory as well as from the prompt.
# Override: GGUFCHAT_HISTORY_TURNS.  When the cap is exceeded the history is
# cut back to half of it in one go (not one turn per reply): dropping a turn
# changes the start of the prompt, so trimming in batches keeps the KV-cache
# prefix reusable on most turns instead of re-reading everything every turn.
MAX_HISTORY_TURNS = max(1, int(os.environ.get("GGUFCHAT_HISTORY_TURNS", "8")))
KEEP_AFTER_TRIM = max(1, MAX_HISTORY_TURNS // 2)


class Sampling(object):
    def __init__(self):
        self.temperature = 0.7
        self.top_k = 40
        self.top_p = 0.95
        self.min_p = 0.05
        self.repeat_penalty = 1.1
        self.repeat_last_n = 64
        self.seed = None


# ---------------------------------------------------------------------------
# chat templates
# ---------------------------------------------------------------------------

def _render_jinja(template, messages, bos, eos, enable_thinking):
    import jinja2  # optional dependency
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=True, bos_token=bos, eos_token=eos,
        enable_thinking=enable_thinking, tools=None, documents=None,
        date_string=datetime.datetime.now().strftime("%d %b %Y"))


def detect_family(template, tok, arch):
    t = template or ""
    if "<|im_start|>" in t or (not t and tok.id_of("<|im_start|>") is not None):
        return "chatml"
    if "<|start_header_id|>" in t or (not t and tok.id_of("<|start_header_id|>") is not None):
        return "llama3"
    if "<start_of_turn>" in t or arch.startswith("gemma"):
        return "gemma"
    if "<|assistant|>" in t and "<|end|>" in t or arch == "phi3":
        return "phi3"
    if "<|assistant|>" in t:
        return "zephyr"
    if "[INST]" in t:
        return "llama2"
    return "plain"


def _render_builtin(family, messages, tok, enable_thinking):
    """Hand-written equivalents of the common templates (no jinja2 needed)."""
    out = []
    bos = tok.bos_text if tok.bos is not None else ""
    eos = tok.eos_text
    sys_msg = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
    rest = messages[1:] if sys_msg is not None else messages
    if family == "chatml":
        for m in messages:
            out.append("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]))
        out.append("<|im_start|>assistant\n")
        if not enable_thinking and tok.id_of("<think>") is not None:
            out.append("<think>\n\n</think>\n\n")
    elif family == "llama3":
        out.append(bos)
        for m in messages:
            out.append("<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>" % (m["role"], m["content"].strip()))
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    elif family == "gemma":
        out.append(bos)
        first = True
        for m in rest:
            role = "model" if m["role"] == "assistant" else "user"
            content = m["content"].strip()
            if first and sys_msg:
                content = sys_msg.strip() + "\n\n" + content
            first = False
            out.append("<start_of_turn>%s\n%s<end_of_turn>\n" % (role, content))
        out.append("<start_of_turn>model\n")
    elif family == "phi3":
        for m in messages:
            out.append("<|%s|>\n%s<|end|>\n" % (m["role"], m["content"]))
        out.append("<|assistant|>\n")
    elif family == "zephyr":
        for m in messages:
            out.append("<|%s|>\n%s%s\n" % (m["role"], m["content"], eos))
        out.append("<|assistant|>\n")
    elif family == "llama2":
        sys_prefix = ("<<SYS>>\n%s\n<</SYS>>\n\n" % sys_msg) if sys_msg else ""
        for m in rest:
            if m["role"] == "user":
                out.append("%s[INST] %s%s [/INST]" % (bos, sys_prefix, m["content"].strip()))
                sys_prefix = ""
            else:
                out.append(" %s%s" % (m["content"].strip(), eos))
    else:
        if sys_msg:
            out.append(sys_msg + "\n\n")
        for m in rest:
            out.append("%s: %s\n" % ("User" if m["role"] == "user" else "Assistant", m["content"]))
        out.append("Assistant:")
    return "".join(out)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def sample(logits, recent, cfg, rng):
    """Repetition penalty -> top-k -> top-p -> min-p -> temperature -> draw.

    logits: 1-D float numpy array (modified in place); rng: numpy Generator.
    Works on the k best candidates only, so a 150k-256k vocab costs one
    argpartition per token.
    """
    if cfg.repeat_penalty != 1.0 and recent:
        ids = np.unique(np.asarray(recent[-cfg.repeat_last_n:], dtype=np.int64))
        sel = logits[ids]
        logits[ids] = np.where(sel > 0, sel / cfg.repeat_penalty, sel * cfg.repeat_penalty)
    if cfg.temperature <= 0:
        return int(np.argmax(logits))
    n = logits.shape[0]
    k = min(cfg.top_k, n) if cfg.top_k and cfg.top_k > 0 else n
    idx = np.argpartition(-logits, k - 1)[:k] if k < n else np.arange(n)
    idx = idx[np.argsort(-logits[idx], kind="stable")]                  # best first
    vals = logits[idx].astype(np.float64)
    probs = np.exp(vals - vals[0])
    probs /= probs.sum()
    keep = k
    if 0 < cfg.top_p < 1.0:
        keep = min(keep, int((np.cumsum(probs) < cfg.top_p).sum()) + 1)
    if cfg.min_p and cfg.min_p > 0:
        keep = min(keep, max(1, int((probs >= cfg.min_p * probs[0]).sum())))
    v = vals[:keep] / cfg.temperature
    p = np.exp(v - v[0])
    p /= p.sum()
    return int(idx[rng.choice(keep, p=p)])


# ---------------------------------------------------------------------------
# session
# ---------------------------------------------------------------------------

def mem_available():
    """Bytes the kernel reports as available (MemAvailable); override with
    GGUFCHAT_MEM_AVAILABLE=<GiB> (e.g. to rehearse a smaller phone)."""
    env = os.environ.get("GGUFCHAT_MEM_AVAILABLE")
    if env:
        return int(float(env) * 1024 ** 3)
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _md_int(md, key, default=None):
    v = md.get(key)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:                      # per-layer arrays arrive as text
        nums = [int(x) for x in re.findall(r"\d+", str(v))]
        return max(nums) if nums else default


def kv_bytes_per_token(md, kv_type):
    """KV-cache bytes per context token, from the model metadata."""
    arch = md.get("general.architecture", "")
    layers = _md_int(md, arch + ".block_count", 0)
    heads = _md_int(md, arch + ".attention.head_count", 1)
    kv_heads = _md_int(md, arch + ".attention.head_count_kv", heads)
    emb = _md_int(md, arch + ".embedding_length", 0)
    k_len = _md_int(md, arch + ".attention.key_length", emb // max(1, heads))
    v_len = _md_int(md, arch + ".attention.value_length", k_len)
    per_elem = 2.0 if kv_type == "f16" else 34.0 / 32.0      # q8_0: 34 bytes per 32 values
    return int(layers * kv_heads * (k_len + v_len) * per_elem)


def plan_memory(md, file_bytes, n_ctx, kv_type, avail):
    """Pick (n_ctx, kv_type) that fit in RAM, or raise before loading.

    n_ctx: int or "auto"; kv_type: "auto", "f16" or "q8_0".  Prefers fp16 KV
    (fastest prompt processing) down to 2048 tokens, then 8-bit KV, then
    smaller contexts, so the app is not killed by Android's low-memory killer.
    """
    arch = md.get("general.architecture", "")
    train = _md_int(md, arch + ".context_length", AUTO_CTX) or AUTO_CTX
    want = min(AUTO_CTX if n_ctx == "auto" else int(n_ctx), train)
    kvs = ["f16", "q8_0"] if kv_type == "auto" else [kv_type]
    if avail is None:                                         # unknown RAM: trust the request
        return want, kvs[0], ""
    budget = avail * RAM_SHARE - file_bytes - RAM_RESERVE_GB * 1024 ** 3
    cands = []
    for kv in kvs:
        floor = 2048 if (kv == "f16" and len(kvs) > 1) else 1024
        c = want
        while True:
            cands.append((c, kv))
            if c <= floor:
                break
            c = max(floor, c // 2)
    for c, kv in cands:
        if c * kv_bytes_per_token(md, kv) <= budget:
            note = "" if (c, kv) == (want, kvs[0]) else " (reduced to fit %.1f GB free RAM)" % (avail / 1024 ** 3)
            return c, kv, note
    need = file_bytes + RAM_RESERVE_GB * 1024 ** 3 + 1024 * kv_bytes_per_token(md, kvs[-1])
    raise MemoryError(
        "not enough free RAM: this model needs about %.1f GB but only %.1f GB is available. "
        "Close other apps, use a smaller --ctx, or pick a smaller model." % (need / RAM_SHARE / 1024 ** 3,
                                                                    avail / 1024 ** 3))


class ChatSession(object):
    def __init__(self, path, n_ctx=DEFAULT_CTX, threads=None, kv_type="auto", gpu_layers=0):
        nt = int(threads or THREADS)
        file_bytes = os.path.getsize(path)
        size_gb = file_bytes / 1024 ** 3
        if size_gb > MAX_GB:
            raise ValueError("model file is %.2f GB; the limit is %.1f GB (override with GGUFCHAT_MAX_GB)"
                             % (size_gb, MAX_GB))
        # Check quantization and RAM from the header *before* loading weights.
        md = llamacpp_backend.read_metadata(path)
        ftype = md.get("general.file_type")          # absent in some older exports: allowed
        ftype = int(ftype) if ftype is not None else None
        if ftype is not None and ftype not in ALLOWED_FTYPES:
            raise ValueError("unsupported quantization (file type %d); use 4-bit to Q5_K_M "
                             "(Q4_K_M recommended), IQ4_XS/IQ4_NL, or Q8_0 for small models" % ftype)
        if ftype == 7 and size_gb > Q8_MAX_GB:
            raise ValueError("Q8_0 is only accepted up to %.1f GB (this file is %.2f GB); "
                             "use the Q4_K_M version of this model" % (Q8_MAX_GB, size_gb))
        self.quant = ALLOWED_FTYPES.get(ftype, "unknown quant")
        ctx, kv, ram_note = plan_memory(md, file_bytes, n_ctx, kv_type, mem_available())
        self.model = llamacpp_backend.LlamaCppModel(path, ctx, nt, kv_type=kv, gpu_layers=gpu_layers)
        md = self.model.metadata
        self.arch = md.get("general.architecture", "")
        self.tok = self.model.vocab
        self._stop = False
        self.phase = "idle"
        self.template = md.get("tokenizer.chat_template", "")
        self.family = detect_family(self.template, self.tok, self.arch)
        self.thinking_model = "<think>" in self.template or self.tok.id_of("<think>") is not None
        self.enable_thinking = False
        self.system = self._default_system()
        self.history = []
        self.cfg = Sampling()
        self.gen = np.random.default_rng()
        self.last = {}
        self.think_open = self.tok.id_of("<think>")
        self.think_close = self.tok.id_of("</think>")
        self._use_jinja = True
        name = md.get("general.name") or os.path.basename(path)
        g = self.model.gpu_layers
        gpu = (" | gpu %d layers" % g) if g > 0 else (" | gpu: not in this build (CPU)" if g < 0 else "")
        self.info = "%s | %s %.2fB | %s | ctx %d KV %s%s | %d thr%s" % (
            name, self.arch, self.model.n_params / 1e9, self.quant, self.model.n_ctx, kv,
            ram_note, nt, gpu)
        self.backend_note = self.model.backend["note"]

    def _default_system(self):
        # chatml templates often hard-code a default system prompt; reuse it
        m = re.search(r"<\|im_start\|>system(?:\\n|\n)([^'\"{}<]+?)<\|im_end\|>", self.template)
        return m.group(1) if m else ""

    def reset(self):
        self.history = []

    def _clean(self, text):
        """Stop typed control-token text (e.g. "<|im_end|>") from becoming a real
        control token and breaking the chat structure: a zero-width space after
        its first character keeps it visible but plain text."""
        rx = self.tok.special_re
        if rx is None:
            return text
        return rx.sub(lambda m: m.group(0)[0] + "\u200b" + m.group(0)[1:], text)

    def _messages(self, user_text, history):
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self._clean(self.system)})
        for u, a in history:
            msgs.append({"role": "user", "content": self._clean(u)})
            msgs.append({"role": "assistant", "content": self._clean(a)})
        msgs.append({"role": "user", "content": self._clean(user_text)})
        return msgs

    def render(self, messages):
        if self.template and self._use_jinja:
            try:
                return _render_jinja(self.template, messages, self.tok.bos_text, self.tok.eos_text,
                                     self.enable_thinking)
            except Exception:  # jinja2 missing or template uses unsupported features
                self._use_jinja = False
        return _render_builtin(self.family, messages, self.tok, self.enable_thinking)

    def build_prompt(self, user_text, max_new):
        """Returns (token ids, rendered prompt text) that fit n_ctx - max_new."""
        budget = self.model.n_ctx - max_new
        history = list(self.history)[-MAX_HISTORY_TURNS:]
        while True:
            text = self.render(self._messages(user_text, history))
            ids = self.tok.encode(text)
            if len(ids) <= budget or not history:
                break
            history = history[1:]                     # drop oldest turn
        self.history = history
        # A single message that is still too long: shorten the *message* (keep
        # its end, which usually holds the question) and re-render, so the
        # template's turn markers stay intact.
        tries = 0
        while len(ids) > budget and user_text and tries < 8:
            over = len(ids) - budget
            keep = max(0, len(user_text) - int(over * len(user_text) / max(1, len(ids)) * 1.5) - 16)
            user_text = user_text[len(user_text) - keep:] if keep else ""
            text = self.render(self._messages(user_text, history))
            ids = self.tok.encode(text)
            tries += 1
        if len(ids) > budget:
            raise ValueError("system prompt is too long for the %d-token context" % self.model.n_ctx)
        return ids, text

    def _stop_strings(self):
        if self.family == "plain":
            return ["\nUser:", "\nUSER:"]
        return []

    def stream(self, user_text, max_new_tokens=None):
        max_new = int(max_new_tokens or MAX_NEW_TOKENS)
        max_new = max(1, min(max_new, self.model.n_ctx // 2))
        ids, prompt = self.build_prompt(user_text, max_new)
        self._stop = False
        self.phase = "prompt"
        t0 = time.time()
        logits, reused = self.model.prefill(ids)
        t1 = time.time()
        recent = list(ids[-self.cfg.repeat_last_n:])
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        visible = []
        # templates of reasoning models may open <think> in the prompt itself
        in_think = prompt.rfind("<think>") > prompt.rfind("</think>")
        self.phase = "thinking" if in_think else "answering"
        stops = self._stop_strings()
        hold = ""            # text withheld because it may start a stop string
        hit_stop = False
        first = True
        n_gen = 0
        try:
            for _ in range(max_new):
                if self._stop:
                    break
                nxt = sample(logits, recent, self.cfg, self.gen)
                if nxt in self.tok.eog:
                    break
                recent.append(nxt)
                n_gen += 1
                if nxt == self.think_open:
                    in_think = True
                    self.phase = "thinking"
                elif nxt == self.think_close:
                    in_think = False
                    self.phase = "answering"
                elif not in_think:
                    chunk = dec.decode(self.tok.piece_bytes(nxt))
                    if first and chunk:
                        chunk = chunk.lstrip()
                        first = not chunk
                    if chunk and stops:
                        hold += chunk
                        hit = min([i for i in (hold.find(x) for x in stops) if i >= 0] or [-1])
                        if hit >= 0:
                            chunk, hold = hold[:hit], ""
                            hit_stop = True
                        else:
                            keep = max([k for x in stops for k in range(1, len(x))
                                        if hold.endswith(x[:k])] or [0])
                            chunk, hold = hold[:len(hold) - keep], hold[len(hold) - keep:]
                    if chunk:
                        visible.append(chunk)
                        yield chunk
                if hit_stop or len(self.model.cached_tokens) >= self.model.n_ctx:
                    break
                logits = self.model.step(nxt)
            tail = dec.decode(b"", True) + hold
            if tail and not in_think:
                visible.append(tail)
                yield tail
        finally:
            # runs even if the consumer abandons the generator mid-reply
            t2 = time.time()
            self.phase = "idle"
            reply = "".join(visible).strip()
            if reply:
                self.history.append((user_text, reply))
            if len(self.history) > MAX_HISTORY_TURNS:      # never remember more than N turns
                del self.history[:-KEEP_AFTER_TRIM]
            self.last = {
                "prompt_tokens": len(ids), "reused_tokens": reused, "new_tokens": n_gen,
                "prefill_s": t1 - t0, "gen_s": t2 - t1,
                "prefill_tps": (len(ids) - reused) / max(t1 - t0, 1e-6),
                "gen_tps": n_gen / max(t2 - t1, 1e-6),
            }

    def stats_line(self):
        s = self.last
        if not s:
            return ""
        return "prompt %d tok (%d cached) %.1f tok/s | gen %d tok %.1f tok/s" % (
            s["prompt_tokens"], s["reused_tokens"], s["prefill_tps"], s["new_tokens"], s["gen_tps"])


# ---------------------------------------------------------------------------
# module-level API used by the frontends
# ---------------------------------------------------------------------------

_session = [None]


def load_model(path, n_ctx=DEFAULT_CTX, threads=None, kv_type="auto", gpu_layers=None):
    old = _session[0]
    _session[0] = None            # free the previous model before loading
    if old is not None and hasattr(old.model, "close"):
        old.model.close()
    del old
    if n_ctx != "auto":
        n_ctx = int(n_ctx)
    if gpu_layers is None:
        gpu_layers = int(os.environ.get("GGUFCHAT_GPU_LAYERS", "0"))
    _session[0] = ChatSession(path, n_ctx=n_ctx, threads=threads, kv_type=kv_type,
                              gpu_layers=int(gpu_layers))
    return _session[0].info


def stop():
    """Ask a running stream_reply() to finish after the current token."""
    if _session[0] is not None:
        _session[0]._stop = True


def _need():
    if _session[0] is None:
        raise RuntimeError("no model loaded")
    return _session[0]


def session():
    return _session[0]


def reset():
    if _session[0] is not None:
        _session[0].reset()


def info():
    return _session[0].info if _session[0] is not None else ""


def stats():
    return _session[0].stats_line() if _session[0] is not None else ""


def set_system(text):
    _need().system = text or ""


def configure(**kw):
    s = _need()
    for k, v in kw.items():
        if k == "thinking":
            s.enable_thinking = bool(v)
        elif hasattr(s.cfg, k):
            setattr(s.cfg, k, type(getattr(s.cfg, k))(v) if getattr(s.cfg, k) is not None else v)
        else:
            raise ValueError("unknown setting %r" % k)
        if k == "seed" and v is not None:
            s.gen = np.random.default_rng(int(v))


def stream_reply(user_text, max_new_tokens=None):
    return _need().stream(user_text, max_new_tokens)


def chat_reply(user_text, max_new_tokens=None):
    return "".join(stream_reply(user_text, max_new_tokens)).strip()
