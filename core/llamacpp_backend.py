"""Optional forward-pass backend using llama.cpp (via llama-cpp-python).

llama.cpp has hand-written NEON/dotprod kernels that run Q4_K/Q5_K weights
directly, so on Termux it is usually several times faster than the PyTorch
engine.  Only the transformer forward pass is delegated: tokenization, chat
templates, sampling, stop handling and KV-prefix reuse stay in ggufchat, so
behaviour is identical whichever backend runs.

Install on Termux (builds llama.cpp from source, takes a while):
    pkg install clang cmake ninja
    pip install llama-cpp-python
"""
import ctypes
import os

import numpy as np


def available():
    try:
        import llama_cpp  # noqa: F401
        return True
    except Exception:
        return False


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


class LlamaCppModel(object):
    def __init__(self, path, n_ctx, threads, train_ctx=None):
        import llama_cpp
        self._lc = llama_cpp
        if not os.environ.get("GGUFCHAT_LLAMA_LOG"):
            _silence(llama_cpp)
        n_ctx = int(min(n_ctx, train_ctx or n_ctx))
        kw = dict(model_path=path, n_ctx=n_ctx, n_threads=threads, n_threads_batch=threads,
                  n_batch=256, logits_all=False, use_mmap=True, verbose=False)
        # flash attention: less memory traffic per token on CPU.  Older
        # llama-cpp-python releases don't accept the argument, so fall back.
        if os.environ.get("GGUFCHAT_FLASH_ATTN", "1") == "1":
            try:
                self.llm = llama_cpp.Llama(flash_attn=True, **kw)
            except TypeError:
                self.llm = llama_cpp.Llama(**kw)
        else:
            self.llm = llama_cpp.Llama(**kw)
        self.n_ctx = self.llm.n_ctx()
        self.n_vocab = self.llm.n_vocab()
        self.cached_tokens = []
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

    def tokenize(self, text):
        """llama.cpp's own tokenizer (C++, exact for every model it loads):
        parses control tokens, never adds BOS (the caller decides)."""
        return self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)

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

    def weight_bytes(self):
        return 0

    def close(self):
        try:
            self.llm.close()
        except Exception:
            pass
