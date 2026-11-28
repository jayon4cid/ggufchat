import re

SPECIAL_PIECES = {"<s>", "</s>", "<unk>", "<pad>", "<|im_end|>", "<|im_start|>", "<start_of_turn>", "<end_of_turn>", "###"}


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

_PRETOKEN = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+", re.UNICODE)


class Tokenizer:
    def __init__(self, kv):
        tokens = kv["tokenizer.ggml.tokens"]
        self.kind = kv["tokenizer.ggml.model"]
        if isinstance(self.kind, bytes):
            self.kind = self.kind.decode()
        self.tokens = tokens
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.bos = self._opt_id(kv, "tokenizer.ggml.bos_token_id")
        self.eos = self._opt_id(kv, "tokenizer.ggml.eos_token_id")
        self.unk = self._opt_id(kv, "tokenizer.ggml.unknown_token_id")
        self.add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", False)) if self.kind == "llama" else False
        if self.kind == "gpt2":
            self.vocab = {self._to_raw(t): i for t, i in self.vocab.items()}
            merges = kv["tokenizer.ggml.merges"]
            self.ranks = {}
            for i, m in enumerate(merges):
                a, _, b = m.rpartition(b" ")
                self.ranks[(a, b)] = i
        else:
            self.scores = kv.get("tokenizer.ggml.scores", [0.0] * len(tokens))

    def _opt_id(self, kv, key):
        v = kv.get(key)
        return int(v) if v is not None else None

    def _to_raw(self, token_bytes):
        try:
            s = token_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return token_bytes
        out = bytearray()
        for ch in s:
            b = _BYTE_DECODER.get(ch)
            if b is None:
                return token_bytes
            out.append(b)
        return bytes(out)

    def id_of(self, piece):
        t = piece.encode("utf-8")
        return self.vocab.get(t) if self.kind == "llama" else self.vocab.get(self._to_raw(t))

    def has(self, piece):
        return self.id_of(piece) is not None

    def decode_piece_bytes(self, i):
        t = self.tokens[i]
        if self.kind == "gpt2":
            return self._to_raw(t)
        s = t.decode("utf-8", "replace")
        if s in SPECIAL_PIECES:
            return b""
        if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            try:
                return bytes([int(s[3:5], 16)])
            except ValueError:
                pass
        return s.replace("\u2581", " ").encode("utf-8", "replace")

    def decode(self, ids):
        out = bytearray()
        first = True
        for i in ids:
            if i >= len(self.tokens):
                continue
            b = self.decode_piece_bytes(i)
            if b:
                if first and self.kind != "gpt2":
                    b = b.lstrip(b" ")
                out.extend(b)
                first = False
        return out.decode("utf-8", "replace").strip()


    def encode(self, text):
        if self.kind == "gpt2":
            return self._encode_bpe(text)
        return self._encode_spm(text)

    def _encode_bpe(self, text):
        ids = []
        for word in _PRETOKEN.findall(text):
            wb = word.encode("utf-8")
            parts = [bytes([b]) for b in wb]
            while len(parts) > 1:
                best = None
                best_rank = None
                for i in range(len(parts) - 1):
                    r = self.ranks.get((parts[i], parts[i + 1]))
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best = i
                if best is None:
                    break
                parts[best:best + 2] = [parts[best] + parts[best + 1]]
            for p in parts:
                i = self.vocab.get(p)
                if i is not None:
                    ids.append(i)
                else:
                    ids.extend(self.vocab[bytes([b])] for b in p)
        return ids

    def _encode_spm(self, text):
        s = "▁" + text.replace(" ", "▁").replace("\n", "▁")
        chars = [c for c in s]
        pieces = [c for c in chars]
        while len(pieces) > 1:
            best_score = None
            best_i = None
            for i in range(len(pieces) - 1):
                merged = pieces[i] + pieces[i + 1]
                tid = self.vocab.get(merged.encode("utf-8"))
                if tid is None:
                    continue
                sc = self.scores[tid]
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_i = i
            if best_i is None:
                break
            pieces[best_i:best_i + 2] = [pieces[best_i] + pieces[best_i + 1]]
        ids = []
        for p in pieces:
            tid = self.vocab.get(p.encode("utf-8"))
            if tid is not None:
                ids.append(tid)
                continue
            for b in p.encode("utf-8"):
                bt = ("<0x%02X>" % b).encode("utf-8")
                bid = self.vocab.get(bt)
                if bid is None and self.unk is not None:
                    bid = self.unk
                if bid is not None:
                    ids.append(bid)
        return ids
