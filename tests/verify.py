#!/usr/bin/env python3
"""Accuracy checks for the ggufchat engine against reference implementations.

    python tests/verify.py MODEL.gguf [MODEL2.gguf ...] [--weights auto|int8|bf16|f16|f32]

Checks (each is skipped if its reference package is not installed):
  1. dequant   - every tensor (first 32 rows) vs gguf-py's numpy reference
                 (pip install gguf).  Expect max error 0.
  2. tokenizer - our encoding vs llama.cpp's on varied text incl. special
                 tokens (pip install llama-cpp-python).  Expect 0 mismatches.
  3. logits    - per-position KL divergence and top-1 agreement of our forward
                 pass vs llama.cpp on the same tokens.  Typical: KL < 0.03.
                 (llama.cpp quantizes activations to 8 bit, so it is itself
                 not exact; perplexity of both is printed for comparison.)
Run it in a separate venv from the app: the pip package `gguf` and our
core/gguf.py share a name, so core/ is loaded under the name `gg_core`.
"""
import argparse
import importlib.util
import os
import sys

import torch

CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")


def _load_core():
    spec = importlib.util.spec_from_file_location("gguf", os.path.join(CORE, "gguf.py"))
    gg = importlib.util.module_from_spec(spec)
    sys.modules["gguf"] = gg          # model.py / tokenizer.py do `import gguf`
    spec.loader.exec_module(gg)
    sys.path.insert(0, os.path.abspath(CORE))
    import model
    import tokenizer
    del sys.modules["gguf"]           # let the reference package import cleanly
    sys.path.remove(os.path.abspath(CORE))
    sys.modules["gg_core"] = gg
    return gg, model, tokenizer


gg, modelmod, tokmod = _load_core()

TEXTS = [
    "Hello world", " Hello  world!\n\nNew para   with   spaces", "1234567 numbers 3.14159 and 2025-11-28",
    "Caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u65e5\u672c\u8a9e \U0001F642 emoji",
    "<|im_start|>user\nWhat's up? I'm fine, they'll go.<|im_end|>\n<|im_start|>assistant\n",
    "def f(x):\n    return x**2  # comment\n\tTab",
    "<|start_header_id|>user<|end_header_id|>\n\nHi there<|eot_id|>",
    "<start_of_turn>user\nhello<end_of_turn>\n<start_of_turn>model\n",
    "<|user|>\nhello<|end|>\n<|assistant|>\n", "[INST] Who are you? [/INST]",
    "   leading spaces and trailing   ", "UPPER CASE DON'T WON'T",
]
PASSAGE = ("The quick brown fox jumps over the lazy dog. In 1969, Neil Armstrong became the first person to "
           "walk on the Moon. Photosynthesis converts light energy into chemical energy stored in glucose. "
           "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)")


def check_dequant(path, g):
    try:
        import gguf as ref
        from gguf.quants import dequantize as rdq
    except ImportError:
        print("  dequant   : skipped (pip install gguf)")
        return
    r = ref.GGUFReader(path)
    worst = {}
    for t in r.tensors:
        info = g.tensors[t.name]
        rows = min(info.shape[0], 32) if len(info.shape) > 1 else None
        want = rdq(t.data, t.tensor_type).reshape(info.shape)
        if rows:
            want = want[:rows]
        got = gg.read_tensor(g, info, 0, rows).numpy()
        name = gg.type_name(info.gtype)
        worst[name] = max(worst.get(name, 0.0), float(abs(want - got).max()))
    print("  dequant   : max abs error per type %s" % worst)


def check_tokenizer(path, tk, llm):
    bad = 0
    for t in TEXTS:
        a = tk.encode(t, add_bos=False)
        b = llm.tokenize(t.encode("utf-8"), add_bos=False, special=True)
        if a != b:
            bad += 1
            print("    mismatch on %r:\n      ours %s\n      ref  %s" % (t[:40], a[:24], b[:24]))
    print("  tokenizer : %d/%d texts mismatch (%s, pre=%s)" % (bad, len(TEXTS), tk.kind, tk.pre))


def check_logits(path, g, tk, weights):
    from llama_cpp import Llama
    import numpy as np
    ids = tk.encode(PASSAGE, add_bos=True)
    llm = Llama(path, n_ctx=512, logits_all=True, verbose=False)
    llm.eval(ids)
    R = torch.tensor(np.array(llm.scores[:len(ids)]), dtype=torch.float32)
    llm.close()
    be = modelmod.probe_backend(weights)
    m = modelmod.Model(g, n_ctx=512, backend=be)
    M = torch.cat([m.forward(ids[c:c + 64], c, last_only=False) for c in range(0, len(ids), 64)])
    lr, lm = torch.log_softmax(R, -1), torch.log_softmax(M, -1)
    kl = (lr.exp() * (lr - lm)).sum(-1)[1:]        # skip position 0 (prediction right after BOS)
    top1 = (R.argmax(-1) == M.argmax(-1)).float()[1:].mean()
    tgt = torch.tensor(ids[1:])[:, None]
    ppl_r = (-lr[:-1].gather(1, tgt).mean()).exp()
    ppl_m = (-lm[:-1].gather(1, tgt).mean()).exp()
    print("  logits    : [%s] KL mean %.4f max %.3f | top-1 agree %.1f%% | ppl llama.cpp %.2f ours %.2f" % (
        be["note"], kl.mean(), kl.max(), top1 * 100, ppl_r, ppl_m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--weights", default="auto")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    for path in a.models:
        g = gg.GGUFFile(path)
        try:
            q = g.check_supported()
        except ValueError as e:
            print("%s: REJECTED - %s" % (os.path.basename(path), e))
            continue
        tk = tokmod.Tokenizer(g)
        print("%s: %s %s" % (os.path.basename(path), g.get_str("general.architecture"), q))
        check_dequant(path, g)
        try:
            from llama_cpp import Llama
        except ImportError:
            print("  tokenizer/logits: skipped (pip install llama-cpp-python)")
            continue
        llm = Llama(path, vocab_only=True, verbose=False)
        check_tokenizer(path, tk, llm)
        llm.close()
        check_logits(path, g, tk, a.weights)


if __name__ == "__main__":
    main()
