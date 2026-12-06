"""llama.cpp (via llama-cpp-python): model loading, vocabulary and forward pass.

Chat templates, sampling, stop handling and KV-prefix reuse live in chat.py.

Install on Termux (builds llama.cpp from source, takes a while): bash setup.sh
"""
import ctypes
import os
import re

import numpy as np


_SILENT = []


def _silence(llama_cpp):
    """llama.cpp prints some warnings to stderr even with verbose=False, which
    corrupts the curses screen.  Route its log to a no-op (load errors still
    surface as Python exceptions)."""
    if _SILENT:
        return
    try:
        import llama_cpp._logger  # noqa: F401  (installs its callback first)
    except Exception:
        pass
    try:
        cb = llama_cpp.llama_log_callback(lambda level, text, user_data: None)
        llama_cpp.llama_log_set(cb, ctypes.c_void_p(0))
        _SILENT.append(cb)       # keep the ctypes callback alive
    except Exception:
        pass


class Vocab(object):
    """Tokens and special tokens, all answered by llama.cpp's own tokenizer."""

    def __init__(self, llm, llama_cpp):
        self.llm = llm
        self._lc = llama_cpp
        self._v = llama_cpp.llama_model_get_vocab(llm.model)
        n = llama_cpp.llama_vocab_n_tokens(self._v)
        bos, eos = llm.token_bos(), llm.token_eos()
        self.bos = bos if bos >= 0 else None
        self.add_bos = bool(llama_cpp.llama_vocab_get_add_bos(self._v)) and self.bos is not None
        self.bos_text = self._text(bos) if bos >= 0 else ""
        self.eos_text = self._text(eos) if eos >= 0 else ""
        self.eog = set(i for i in range(n) if llama_cpp.llama_vocab_is_eog(self._v, i))
        special = llama_cpp.LLAMA_TOKEN_ATTR_CONTROL | llama_cpp.LLAMA_TOKEN_ATTR_USER_DEFINED
        texts = set(self._text(i) for i in range(n) if llama_cpp.llama_vocab_get_attr(self._v, i) & special)
        texts.discard("")
        # matches control-token text, longest first
        self.special_re = (re.compile("|".join(re.escape(t) for t in sorted(texts, key=len, reverse=True)))
                           if texts else None)

    def _text(self, i):
        return (self._lc.llama_vocab_get_text(self._v, i) or b"").decode("utf-8", "replace")

    def id_of(self, text):
        """Id of a token whose text is exactly `text`, else None."""
        ids = self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
        return ids[0] if len(ids) == 1 else None

    def encode(self, text):
        """Parses control tokens; adds BOS if the model wants one and the
        template didn't already write it."""
        ids = self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
        if self.add_bos and (not ids or ids[0] != self.bos):
            ids = [self.bos] + ids
        return ids

    def piece_bytes(self, token):
        """UTF-8 bytes of one generated token (empty for control tokens)."""
        buf = ctypes.create_string_buffer(256)
        n = self._lc.llama_token_to_piece(self._v, token, buf, len(buf), 0, False)
        if n < 0:                                   # buffer too small: -n bytes needed
            buf = ctypes.create_string_buffer(-n)
            n = self._lc.llama_token_to_piece(self._v, token, buf, len(buf), 0, False)
        return buf.raw[:max(0, n)]


def _import():
    try:
        import llama_cpp
    except ImportError:
        raise RuntimeError("llama-cpp-python is not installed; run: bash setup.sh")
    if not os.environ.get("GGUFCHAT_LLAMA_LOG"):
        _silence(llama_cpp)
    return llama_cpp


def read_metadata(path):
    """GGUF metadata (string values) without loading weights or allocating a
    context: a vocab-only load, ~0.1-0.2 s."""
    llama_cpp = _import()
    llm = llama_cpp.Llama(model_path=path, vocab_only=True, verbose=False)
    try:
        return dict(llm.metadata)
    finally:
        llm.close()


class LlamaCppModel(object):
    def __init__(self, path, n_ctx, threads, kv_type="f16", gpu_layers=0):
        llama_cpp = _import()
        self._lc = llama_cpp
        kw = dict(model_path=path, n_ctx=int(n_ctx), n_threads=threads, n_threads_batch=threads,
                  n_batch=256, logits_all=False, use_mmap=True, verbose=False)
        self.gpu_layers = 0
        if gpu_layers:
            # needs a Vulkan build (bash setup.sh --vulkan); a CPU-only build ignores it
            kw["n_gpu_layers"] = int(gpu_layers)
            try:
                gpu_ok = bool(llama_cpp.llama_supports_gpu_offload())
            except Exception:
                gpu_ok = False
            self.gpu_layers = int(gpu_layers) if gpu_ok else -1      # -1: requested, unsupported
        flash = os.environ.get("GGUFCHAT_FLASH_ATTN", "1") == "1"
        if kv_type == "q8_0":
            # 8-bit KV cache: ~half the memory of fp16. llama.cpp requires flash
            # attention for a quantized V cache.
            kw["type_k"] = kw["type_v"] = llama_cpp.GGML_TYPE_Q8_0
            flash = True
        self.kv_type = kv_type
        # flash attention: less memory traffic per token on CPU.  Older
        # llama-cpp-python releases don't accept the argument, so fall back.
        if flash:
            try:
                self.llm = llama_cpp.Llama(flash_attn=True, **kw)
            except TypeError:
                self.llm = llama_cpp.Llama(**kw)
        else:
            self.llm = llama_cpp.Llama(**kw)
        self.n_ctx = self.llm.n_ctx()
        self.n_vocab = self.llm.n_vocab()
        self.cached_tokens = []
        self.metadata = self.llm.metadata
        self.n_params = llama_cpp.llama_model_n_params(self.llm.model)
        self.vocab = Vocab(self.llm, llama_cpp)
        self.backend = {"mode": "llama.cpp", "note": "llama.cpp %s kernels" % getattr(llama_cpp, "__version__", "")}

    def _logits(self):
        """Last token's logits as a fresh float32 numpy array (no torch)."""
        lc = self._lc
        if hasattr(lc, "llama_get_logits_ith"):
            ptr = lc.llama_get_logits_ith(self.llm.ctx, -1)
        else:
            ptr = lc.llama_get_logits(self.llm.ctx)
        arr = np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=(self.n_vocab,))
        return arr.copy()

    def prefill(self, tokens):
        if len(tokens) > self.n_ctx:
            raise ValueError("prompt longer than context")
        old = self.cached_tokens
        lim = min(len(old), len(tokens) - 1)
        common = 0
        while common < lim and old[common] == tokens[common]:
            common += 1
        self.llm.n_tokens = common          # eval() drops KV entries past n_tokens
        self.llm.eval(tokens[common:])
        self.cached_tokens = list(tokens)
        return self._logits(), common

    def step(self, token):
        if len(self.cached_tokens) >= self.n_ctx:
            raise ValueError("context full")
        self.llm.eval([token])
        self.cached_tokens.append(token)
        return self._logits()

    def close(self):
        try:
            self.llm.close()
        except Exception:
            pass
