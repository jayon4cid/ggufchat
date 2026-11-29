"""Chat session on top of the GGUF engine (used by the TUI and the Android app).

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

import gguf
import hw
import tokenizer as tokmod

# torch and the PyTorch engine (model.py) are imported only when that engine
# is used: a llama.cpp-only install never pays torch's multi-second import.

warnings.filterwarnings("ignore", message=".*NumPy array is not writable.*")
BACKENDS = ("auto", "torch", "llamacpp")

MAX_NEW_TOKENS = 512
DEFAULT_CTX = 2048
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

class ChatSession(object):
    def __init__(self, path, n_ctx=DEFAULT_CTX, weights="auto", threads=None, backend="auto", log=None,
                 cache_dir=None):
        nt = int(threads or hw.pick_threads())
        g = gguf.GGUFFile(path)
        self.quant = g.check_supported()
        self.arch = g.get_str("general.architecture")
        if backend not in BACKENDS:
            raise ValueError("backend must be one of %s" % ", ".join(BACKENDS))
        use_lc = backend == "llamacpp" or (backend == "auto" and weights == "auto" and _llamacpp_ok())
        if not use_lc and not _torch_ok():
            raise RuntimeError("no inference engine: install llama-cpp-python (fast, recommended) "
                               "or torch (bash setup_termux.sh)")
        self.tok = tokmod.Tokenizer(g)
        self.n_params = sum(t.numel for t in g.tensors.values())
        if use_lc:
            # llama.cpp runs any architecture it knows; tokenization also goes
            # through llama.cpp's C++ tokenizer (exact and fast).
            import llamacpp_backend
            train_ctx = int(g.kv.get(self.arch + ".context_length", n_ctx))
            self.model = llamacpp_backend.LlamaCppModel(path, n_ctx, nt, train_ctx)
            self.tok.external_encode = self.model.tokenize
            self._to_np = _identity
            be = self.model.backend
            mode = "llama.cpp"
        else:
            import torch
            import model as modelmod
            if self.arch not in modelmod.SUPPORTED_ARCHS:
                raise ValueError("architecture %r needs the llama.cpp backend (PyTorch engine supports: %s)" % (
                    self.arch, ", ".join(modelmod.SUPPORTED_ARCHS)))
            torch.set_grad_enabled(False)
            torch.set_num_threads(nt)
            self._to_np = _torch_to_np
            be = modelmod.probe_backend(weights)
            if be["mode"] == "float" and weights == "auto":
                # no fused int8 kernel: only keep float weights if they fit in RAM
                need = self.n_params * torch.tensor([], dtype=be["act"]).element_size()
                if need > 0.6 * modelmod._mem_available():
                    be = dict(mode="int8", act=torch.float32, fused=False,
                              note="int8 weights, dequantized per matmul (low-RAM fallback)")
            self.model = modelmod.Model(g, n_ctx=n_ctx, backend=be, log=log,
                                        cache_dir=cache_dir or os.environ.get("GGUFCHAT_CACHE"))
            mode = "int8" if be["mode"] == "int8" else str(be["act"]).replace("torch.", "")
        self._stop = False
        self.phase = "idle"
        self.template = g.get_str("tokenizer.chat_template") or ""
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
        name = g.get_str("general.name") or os.path.basename(path)
        self.info = "%s | %s %.2fB | %s | ctx %d | %s | %d thr" % (
            name, self.arch, self.n_params / 1e9, self.quant, self.model.n_ctx, mode, nt)
        self.backend_note = be["note"]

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
        rx = self.tok._special_re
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
        logits = self._to_np(logits)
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
                logits = self._to_np(self.model.step(nxt))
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


def _identity(x):
    return x


def _torch_to_np(t):
    return t.float().numpy()


def _torch_ok():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _llamacpp_ok():
    if os.environ.get("GGUFCHAT_BACKEND") == "torch":
        return False
    try:
        import llamacpp_backend
        return llamacpp_backend.available()
    except Exception:
        return False


def load_model(path, n_ctx=DEFAULT_CTX, weights="auto", threads=None, backend=None, log=None, cache_dir=None):
    backend = backend or os.environ.get("GGUFCHAT_BACKEND", "auto")
    old = _session[0]
    _session[0] = None            # free the previous model before loading
    if old is not None and hasattr(old.model, "close"):
        old.model.close()
    del old
    _session[0] = ChatSession(path, n_ctx=int(n_ctx), weights=weights, threads=threads,
                              backend=backend, log=log, cache_dir=cache_dir)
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
