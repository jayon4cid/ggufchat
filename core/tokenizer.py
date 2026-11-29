"""Tokenizers for GGUF chat models, matching llama.cpp's behaviour.

  * "gpt2"  - byte-level BPE (Llama 3.x, Qwen2/2.5/3, SmolLM2, ...)
  * "llama" - SentencePiece/SPM with byte fallback (Llama 2, TinyLlama,
              Mistral, Phi-3, Gemma, ...)

Special/control tokens embedded in text (e.g. "<|im_start|>") are matched
first and emitted as single ids; only the text between them is run through
BPE/SPM.  Encodings of text fragments are memoized, so re-encoding a growing
chat transcript every turn is cheap.
"""
import heapq
import re

TT_NORMAL, TT_UNKNOWN, TT_CONTROL, TT_USER_DEFINED, TT_UNUSED, TT_BYTE = 1, 2, 3, 4, 5, 6

_EOG_TEXTS = ("<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>",
              "<|end_of_text|>", "<eos>", "<EOT>", "_<EOT>", "<|eom_id|>", "<｜end▁of▁sentence｜>")


def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Python `re` has no \p{..}; [^\W\d_] == letters, \d == digits, (?:[^\s\w]|_) ==
# "not space, letter or digit".
_NOT_LN_S = r"(?:[^\s\w]|_)"
_NOT_LN_NL = r"(?:[^\r\n\w]|_)"
_RE_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?" + _NOT_LN_S + r"+|\s+(?!\S)|\s+"
_RE_LLAMA3 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|" + _NOT_LN_NL + r"?[^\W\d_]+|\d{1,3}| ?" + _NOT_LN_S +
              r"+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_RE_QWEN2 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|" + _NOT_LN_NL + r"?[^\W\d_]+|\d| ?" + _NOT_LN_S +
             r"+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

_PRE_LLAMA3 = {"llama-bpe", "llama3", "smaug-bpe", "falcon3", "falcon-h1", "pixtral", "tekken", "llama4"}
_PRE_QWEN2 = {"qwen2", "deepseek-r1-qwen", "stablelm2", "megrez", "hunyuan", "qwen35"}
_PRE_DIGITS_GPT2 = {"smollm", "starcoder", "refact", "command-r", "codeshell", "exaone", "minerva-7b"}


class Tokenizer(object):
    def __init__(self, g):
        kv = g.kv
        self.kind = g.get_str("tokenizer.ggml.model")
        if self.kind not in ("gpt2", "llama"):
            raise ValueError("unsupported tokenizer %r (supported: gpt2 BPE, llama SPM)" % self.kind)
        self.tokens = kv["tokenizer.ggml.tokens"]
        n = len(self.tokens)
        self.types = kv.get("tokenizer.ggml.token_type") or [TT_NORMAL] * n
        self.bos = self._opt(kv, "tokenizer.ggml.bos_token_id")
        self.eos = self._opt(kv, "tokenizer.ggml.eos_token_id")
        self.eot = self._opt(kv, "tokenizer.ggml.eot_token_id")
        self.eom = self._opt(kv, "tokenizer.ggml.eom_token_id")
        self.unk = self._opt(kv, "tokenizer.ggml.unknown_token_id")
        default_bos = self.kind == "llama"
        self.add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", default_bos)) and self.bos is not None
        self.add_space_prefix = bool(kv.get("tokenizer.ggml.add_space_prefix", True))
        self.pre = g.get_str("tokenizer.ggml.pre", "default")
        self._cache = {}
        self._kv = kv
        self.external_encode = None   # e.g. llama.cpp's tokenizer (set by the backend)
        # Big lookup tables (full vocab map, BPE merge ranks: 100k-300k
        # entries, ~1 s to build) are created lazily on first Python-side
        # encode; with the llama.cpp backend they are usually never needed.
        self._text_to_id = None
        self._vocab = None
        self._ranks = None

        # special tokens are matched verbatim in text, longest first
        self._special_ids = {}
        for i in range(n):
            if self.types[i] in (TT_CONTROL, TT_USER_DEFINED) and self.tokens[i]:
                self._special_ids.setdefault(self.tokens[i].decode("utf-8", "replace"), i)
        specials = sorted(self._special_ids, key=len, reverse=True)
        self._special_re = re.compile("|".join(re.escape(s) for s in specials)) if specials else None

        if self.kind == "gpt2":
            self.ignore_merges = self.pre in _PRE_LLAMA3
            if self.pre in _PRE_LLAMA3:
                self._pre_res = [re.compile(_RE_LLAMA3)]
            elif self.pre in _PRE_QWEN2:
                self._pre_res = [re.compile(_RE_QWEN2)]
            elif self.pre in _PRE_DIGITS_GPT2:
                self._pre_res = [re.compile(r"\d|\D+"), re.compile(_RE_GPT2)]
            else:
                self._pre_res = [re.compile(_RE_GPT2)]
        else:
            self.scores = kv.get("tokenizer.ggml.scores") or [0.0] * n

        self.eog = set(i for i in (self.eos, self.eot, self.eom) if i is not None)
        for t in _EOG_TEXTS:
            i = self._special_ids.get(t)
            if i is not None:
                self.eog.add(i)

    # ---- lazily built tables ------------------------------------------------
    @property
    def text_to_id(self):
        if self._text_to_id is None:
            d = {}
            for i, t in enumerate(self.tokens):
                d.setdefault(t, i)
            self._text_to_id = d
        return self._text_to_id

    @property
    def vocab(self):
        if self._vocab is None:
            if self.kind == "gpt2":
                v = {}
                for i, t in enumerate(self.tokens):
                    if self.types[i] in (TT_NORMAL, TT_UNKNOWN, TT_BYTE):
                        v.setdefault(self._to_raw(t), i)
                self._vocab = v
            else:
                self._vocab = self.text_to_id
                self._byte_ids = [self._vocab.get(("<0x%02X>" % b).encode()) for b in range(256)]
        return self._vocab

    @property
    def ranks(self):
        if self._ranks is None:
            r = {}
            for i, m in enumerate(self._kv.get("tokenizer.ggml.merges", [])):
                pos = m.find(b" ", 1)
                if pos > 0:
                    r[(self._to_raw(m[:pos]), self._to_raw(m[pos + 1:]))] = i
            self._ranks = r
        return self._ranks

    @staticmethod
    def _opt(kv, key):
        v = kv.get(key)
        return int(v) if v is not None else None

    @staticmethod
    def _to_raw(token_bytes):
        """GPT-2 byte-level unicode string -> original bytes."""
        try:
            s = token_bytes.decode("utf-8")
            return bytes(_BYTE_DECODER[ch] for ch in s)
        except (UnicodeDecodeError, KeyError):
            return token_bytes

    # ---- lookups -----------------------------------------------------------
    def id_of(self, text):
        i = self._special_ids.get(text)
        return i if i is not None else self.text_to_id.get(text.encode("utf-8"))

    def text_of(self, i):
        return self.tokens[i].decode("utf-8", "replace")

    @property
    def bos_text(self):
        return self.text_of(self.bos) if self.bos is not None else ""

    @property
    def eos_text(self):
        return self.text_of(self.eos) if self.eos is not None else ""

    # ---- decoding ------------------------------------------------------------
    def piece_bytes(self, i):
        if i < 0 or i >= len(self.tokens):
            return b""
        tt = self.types[i]
        if tt in (TT_CONTROL, TT_UNUSED):
            return b""
        t = self.tokens[i]
        if tt == TT_USER_DEFINED:
            return t
        if self.kind == "gpt2":
            return self._to_raw(t)
        if tt == TT_BYTE:
            try:
                return bytes([int(t[3:5], 16)])
            except ValueError:
                return b""
        if tt == TT_UNKNOWN:
            return b""
        return t.replace(b"\xe2\x96\x81", b" ")

    def decode(self, ids):
        return b"".join(self.piece_bytes(i) for i in ids).decode("utf-8", "replace")

    # ---- encoding ------------------------------------------------------------
    def encode(self, text, add_bos=None, parse_special=True):
        if add_bos is None:
            add_bos = self.add_bos
        if self.external_encode is not None and parse_special:
            ids = self.external_encode(text)
            if add_bos and self.bos is not None and (not ids or ids[0] != self.bos):
                ids = [self.bos] + ids
            return ids
        ids = []
        if add_bos and self.bos is not None:
            ids.append(self.bos)
        prev_special = True   # SPM: space-prefix the first fragment and those after specials
        pos = 0
        matches = self._special_re.finditer(text) if (parse_special and self._special_re) else ()
        for m in matches:
            if m.start() > pos:
                ids.extend(self._encode_text(text[pos:m.start()], prev_special))
            ids.append(self._special_ids[m.group(0)])
            prev_special = True
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_text(text[pos:], prev_special))
        if add_bos and len(ids) > 1 and ids[0] == ids[1] == self.bos:
            ids.pop(0)         # template already emitted BOS
        return ids

    def _encode_text(self, text, prefix_space):
        key = (text, prefix_space)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if self.kind == "gpt2":
            out = self._encode_bpe(text)
        else:
            if self.add_space_prefix and prefix_space:
                text = " " + text
            out = self._encode_spm(text.replace(" ", "▁"))
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = out
        return out

    def _pretokenize(self, text):
        parts = [text]
        for rx in self._pre_res:
            nxt = []
            for p in parts:
                nxt.extend(rx.findall(p))
            parts = nxt
        return parts

    def _encode_bpe(self, text):
        ids = []
        vocab = self.vocab
        for word in self._pretokenize(text):
            wb = word.encode("utf-8")
            if self.ignore_merges:
                i = vocab.get(wb)
                if i is not None:
                    ids.append(i)
                    continue
            parts = [wb[k:k + 1] for k in range(len(wb))]
            ranks = self.ranks
            while len(parts) > 1:
                best, best_rank = -1, None
                for k in range(len(parts) - 1):
                    r = ranks.get((parts[k], parts[k + 1]))
                    if r is not None and (best_rank is None or r < best_rank):
                        best, best_rank = k, r
                if best < 0:
                    break
                parts[best:best + 2] = [parts[best] + parts[best + 1]]
            for p in parts:
                i = vocab.get(p)
                if i is not None:
                    ids.append(i)
                else:
                    for b in p:
                        j = vocab.get(bytes([b]))
                        if j is not None:
                            ids.append(j)
        return ids

    def _encode_spm(self, text):
        """Highest-score bigram merging (llama.cpp llm_tokenizer_spm)."""
        if not text:
            return []
        sym = list(text)                      # one symbol per unicode char
        n = len(sym)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        alive = [True] * n
        vocab, scores = self.vocab, self.scores
        heap = []

        def push(l, r):
            if l < 0 or r < 0:
                return
            tid = vocab.get((sym[l] + sym[r]).encode("utf-8"))
            if tid is not None:
                heapq.heappush(heap, (-scores[tid], l, r, len(sym[l]) + len(sym[r])))

        for k in range(n - 1):
            push(k, k + 1)
        while heap:
            _, l, r, size = heapq.heappop(heap)
            if not (alive[l] and alive[r]) or nxt[l] != r or len(sym[l]) + len(sym[r]) != size:
                continue
            sym[l] += sym[r]
            alive[r] = False
            nxt[l] = nxt[r]
            if nxt[r] >= 0:
                prev[nxt[r]] = l
            push(prev[l], l)
            push(l, nxt[l])
        ids = []
        k = 0
        while k >= 0 and k < n:
            if alive[k]:
                s = sym[k]
                tid = vocab.get(s.encode("utf-8"))
                if tid is not None:
                    ids.append(tid)
                else:
                    for b in s.encode("utf-8"):
                        bid = self._byte_ids[b]
                        if bid is None:
                            bid = self.unk
                        if bid is not None:
                            ids.append(bid)
            k = nxt[k]
        return ids
