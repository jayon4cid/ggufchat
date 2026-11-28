import codecs
import os

import torch

import gguf
import model
import tokenizer as tokmod

MAX_NEW_TOKENS = 192

_state = {"model": None, "tok": None, "info": "", "history": []}


def load_model(path):
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    torch.manual_seed(0)
    kv, weights, quant_counts, n_params = gguf.load_model(path)
    tok = tokmod.Tokenizer(kv)
    m = model.Model(kv, weights)
    m.eval()
    _state["model"] = m
    _state["tok"] = tok
    _state["history"] = []
    arch = kv.get("general.architecture", b"?")
    if isinstance(arch, bytes):
        arch = arch.decode()
    quants = ", ".join("%s x%d" % (q, c) for q, c in sorted(quant_counts.items()))
    _state["info"] = "%s | %.1fM params | ctx %d | %s | %s tokenizer" % (
        arch, n_params / 1e6, m.context_length, quants, tok.kind)
    return _state["info"]


def reset():
    _state["history"] = []


def info():
    return _state["info"]


def _stop_ids(tok):
    ids = set()
    for piece in ("<|im_end|>", "</s>", "<end_of_turn>", "end_of_turn", "###", "User:"):
        i = tok.id_of(piece)
        if i is not None:
            ids.add(i)
    if tok.eos is not None:
        ids.add(tok.eos)
    return ids


def _build_prompt(tok, user_text):
    if tok.has("<|im_start|>"):
        s = ""
        for u, a in _state["history"]:
            s += "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n" % (u, a)
        s += "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % user_text
        return s
    s = ""
    for u, a in _state["history"]:
        s += "User: %s\nAssistant: %s\n\n" % (u, a)
    s += "User: %s\nAssistant:" % user_text
    return s


def stream_reply(user_text, max_new_tokens=MAX_NEW_TOKENS):
    m = _state["model"]
    tok = _state["tok"]
    if m is None:
        raise RuntimeError("no model loaded")
    prompt = _build_prompt(tok, user_text)
    ids = tok.encode(prompt)
    if tok.kind == "llama" and tok.bos is not None:
        ids = [tok.bos] + ids
    budget = m.context_length - max_new_tokens
    if budget < 64:
        budget = 64
    if len(ids) > budget:
        ids = ids[-budget:]
    stop_ids = _stop_ids(tok)
    caches = m.new_cache(len(ids) + max_new_tokens)
    tokens = torch.tensor([ids], dtype=torch.long)
    logits = m(tokens, 0, caches)
    out = []
    pos = len(ids)
    nxt = int(logits[0, -1].argmax().item())
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    for _ in range(max_new_tokens):
        if nxt in stop_ids:
            break
        out.append(nxt)
        chunk = dec.decode(tok.decode_piece_bytes(nxt))
        if chunk:
            yield chunk
        logits = m(torch.tensor([[nxt]], dtype=torch.long), pos, caches)
        pos += 1
        nxt = int(logits[0, -1].argmax().item())
    tail = dec.decode(b"", True)
    if tail:
        yield tail
    text = tok.decode(out)
    if len(_state["history"]) >= 8:
        _state["history"] = _state["history"][-4:]
    _state["history"].append((user_text, text))


def chat_reply(user_text, max_new_tokens=MAX_NEW_TOKENS):
    return "".join(stream_reply(user_text, max_new_tokens))
