"""GGUF reader + dequantizer for the 4/5-bit family of quantizations.

ggufchat only accepts *model files* quantized as Q4_0, Q4_1, Q4_K_S, Q4_K_M,
Q5_0, Q5_1, Q5_K_S or Q5_K_M (Q4_K_M is the primary target).  Inside such a
file llama.cpp mixes several *tensor* types (e.g. a Q4_K_M file holds Q4_K,
Q6_K, Q5_0, Q8_0 and F32 tensors), so all of those are decoded here.

Two different numbering schemes exist in GGUF and must not be confused:
  * tensor types  (ggml_type)  - per tensor, e.g. Q4_K = 12
  * file types    (llama_ftype) - general.file_type, e.g. MOSTLY_Q4_K_M = 15

Weights are read in bounded row chunks with pread(), so the file is never
held in process memory in one piece (important for Android's low-memory
killer, which counts mapped pages against the app).  Dequantization runs in PyTorch (multi-threaded) and
mirrors ggml's reference C code exactly (see ggml-quants.c).
"""
import os
import struct

import numpy as np

try:  # only needed to dequantize weights (PyTorch engine)
    import torch
except ImportError:  # llama.cpp-only installs (e.g. Termux without torch)
    torch = None

GGUF_MAGIC = 0x46554747

# ---- ggml tensor types (ggml.h: enum ggml_type) -------------------------
T_F32, T_F16, T_Q4_0, T_Q4_1 = 0, 1, 2, 3
T_Q5_0, T_Q5_1, T_Q8_0 = 6, 7, 8
T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K = 10, 11, 12, 13, 14
T_BF16 = 30

# type -> (block elements, block bytes, name)
_BLOCK = {
    T_F32: (1, 4, "F32"),
    T_F16: (1, 2, "F16"),
    T_BF16: (1, 2, "BF16"),
    T_Q4_0: (32, 18, "Q4_0"),
    T_Q4_1: (32, 20, "Q4_1"),
    T_Q5_0: (32, 22, "Q5_0"),
    T_Q5_1: (32, 24, "Q5_1"),
    T_Q8_0: (32, 34, "Q8_0"),
    T_Q4_K: (256, 144, "Q4_K"),
    T_Q5_K: (256, 176, "Q5_K"),
    T_Q6_K: (256, 210, "Q6_K"),
}
_OTHER_TYPE_NAMES = {T_Q2_K: "Q2_K", T_Q3_K: "Q3_K", 9: "Q8_1", 15: "Q8_K",
                     16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
                     20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
                     29: "IQ1_M", 34: "TQ1_0", 35: "TQ2_0"}

# ---- llama file types (llama.h: enum llama_ftype) -----------------------
FTYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0",
}
# The quantizations this app is built for: 4-bit up to and including Q5_K_M.
ALLOWED_FTYPES = {2: "Q4_0", 3: "Q4_1", 14: "Q4_K_S", 15: "Q4_K_M",
                  8: "Q5_0", 9: "Q5_1", 16: "Q5_K_S", 17: "Q5_K_M"}
# dominant 2-D tensor type -> family name (used when general.file_type is absent)
_DOMINANT_FAMILY = {T_Q4_0: "Q4_0", T_Q4_1: "Q4_1", T_Q4_K: "Q4_K",
                    T_Q5_0: "Q5_0", T_Q5_1: "Q5_1", T_Q5_K: "Q5_K"}

MAX_FILE_BYTES = int(float(os.environ.get("GGUFCHAT_MAX_GB", "3.2")) * 1024 ** 3)

_SCALAR_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
               10: "Q", 11: "q", 12: "d"}


def type_name(t):
    if t in _BLOCK:
        return _BLOCK[t][2]
    return _OTHER_TYPE_NAMES.get(t, "type%d" % t)


class TensorInfo(object):
    __slots__ = ("name", "shape", "gtype", "offset", "nbytes")

    def __init__(self, name, dims, gtype, offset):
        self.name = name
        self.shape = tuple(int(d) for d in reversed(dims))  # row-major (rows, cols)
        self.gtype = gtype
        self.offset = offset
        n = 1
        for d in dims:
            n *= int(d)
        if gtype in _BLOCK:
            be, bb, _ = _BLOCK[gtype]
            self.nbytes = n // be * bb
        else:
            self.nbytes = None

    @property
    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


class GGUFFile(object):
    """Parses the header; tensor data is accessed through a memory map."""

    def __init__(self, path):
        self.path = path
        self.file_size = os.path.getsize(path)
        with open(path, "rb") as f:
            self._f = f
            magic, version = struct.unpack("<II", f.read(8))
            if magic != GGUF_MAGIC:
                raise ValueError("not a GGUF file")
            if version < 2:
                raise ValueError("unsupported GGUF version %d (need v2+)" % version)
            tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
            self.kv = {}
            for _ in range(kv_count):
                key = self._string().decode("utf-8", "replace")
                self.kv[key] = self._value(struct.unpack("<I", f.read(4))[0])
            self.tensors = {}
            for _ in range(tensor_count):
                name = self._string().decode("utf-8", "replace")
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack("<%dQ" % n_dims, f.read(8 * n_dims))
                gtype, offset = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = TensorInfo(name, dims, gtype, offset)
            align = int(self.kv.get("general.alignment", 32))
            self.data_start = (f.tell() + align - 1) // align * align
        del self._f
        self._fd = os.open(path, os.O_RDONLY)

    def __del__(self):
        try:
            os.close(self._fd)
        except Exception:
            pass

    def _pread(self, n, off):
        if hasattr(os, "pread"):
            buf = os.pread(self._fd, n, off)
        else:  # pragma: no cover - non-POSIX
            os.lseek(self._fd, off, 0)
            buf = os.read(self._fd, n)
        if len(buf) != n:
            raise ValueError("truncated GGUF file")
        return np.frombuffer(buf, dtype=np.uint8)

    # -- header parsing ---------------------------------------------------
    def _string(self):
        n = struct.unpack("<Q", self._f.read(8))[0]
        return self._f.read(n)

    def _value(self, t):
        f = self._f
        if t == 7:
            return f.read(1)[0] != 0
        if t == 8:
            return self._string()
        if t == 9:
            etype, n = struct.unpack("<IQ", f.read(12))
            if etype == 8:
                return [self._string() for _ in range(n)]
            fmt = _SCALAR_FMT.get(etype)
            if fmt is not None:
                size = struct.calcsize(fmt)
                return list(struct.unpack("<%d%s" % (n, fmt), f.read(n * size)))
            if etype == 7:
                return [b != 0 for b in f.read(n)]
            return [self._value(etype) for _ in range(n)]
        fmt = _SCALAR_FMT.get(t)
        if fmt is None:
            raise ValueError("unsupported GGUF metadata value type %d" % t)
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

    # -- helpers ------------------------------------------------------------
    def get_str(self, key, default=None):
        v = self.kv.get(key, default)
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
        return v

    def raw(self, info, row0=0, row1=None):
        """uint8 bytes of rows [row0, row1) of a tensor."""
        rows = info.shape[0] if len(info.shape) > 1 else 1
        if row1 is None:
            row1 = rows
        row_bytes = info.nbytes // rows
        return self._pread((row1 - row0) * row_bytes, self.data_start + info.offset + row0 * row_bytes)

    def quant_summary(self):
        counts = {}
        for t in self.tensors.values():
            n = type_name(t.gtype)
            counts[n] = counts.get(n, 0) + 1
        return counts

    def file_quant(self):
        """Returns the file-level quantization name, e.g. 'Q4_K_M'."""
        ft = self.kv.get("general.file_type")
        if ft is not None:
            return FTYPE_NAMES.get(int(ft), "ftype%d" % int(ft)), int(ft)
        # Older exports lack general.file_type: infer from the dominant type
        # (by bytes) of the 2-D weight tensors.
        by_type = {}
        for t in self.tensors.values():
            if len(t.shape) == 2 and t.nbytes:
                by_type[t.gtype] = by_type.get(t.gtype, 0) + t.nbytes
        if not by_type:
            return "unknown", None
        dom = max(by_type, key=by_type.get)
        return _DOMINANT_FAMILY.get(dom, type_name(dom)), None

    def check_supported(self):
        """Raises ValueError unless this is a 4-bit..Q5_K_M model <= size cap."""
        if self.file_size > MAX_FILE_BYTES:
            raise ValueError(
                "model file is %.2f GB; ggufchat is tuned for small/mobile models up to %.1f GB "
                "(override with GGUFCHAT_MAX_GB)" % (self.file_size / 1024 ** 3, MAX_FILE_BYTES / 1024 ** 3))
        name, ft = self.file_quant()
        ok = (ft in ALLOWED_FTYPES) if ft is not None else (name in _DOMINANT_FAMILY.values())
        if not ok:
            raise ValueError(
                "model quantization is %s; ggufchat only runs 4-bit to Q5_K_M models "
                "(Q4_0, Q4_1, Q4_K_S, Q4_K_M, Q5_0, Q5_1, Q5_K_S, Q5_K_M). "
                "Q4_K_M is recommended." % name)
        for t in self.tensors.values():
            if t.gtype not in _BLOCK:
                raise ValueError("tensor %s uses unsupported type %s" % (t.name, type_name(t.gtype)))
        return name


# ---------------------------------------------------------------------------
# Dequantization (exact port of ggml-quants.c dequantize_row_* functions)
# ---------------------------------------------------------------------------

def _t(arr):
    return torch.from_numpy(np.ascontiguousarray(arr))


def _f16(b):
    """(..., 2) uint8 -> (...,) float32 from little-endian fp16."""
    return _t(np.ascontiguousarray(b).view("<f2")[..., 0].astype(np.float32))


def _nibbles(qs):
    """qs (..., 16) uint8 -> (..., 32): low nibbles first, then high nibbles."""
    return torch.cat([qs & 0xF, qs >> 4], dim=-1)


def _scale_min_k4(sc):
    """Q4_K/Q5_K 12-byte packed 6-bit scales -> (scales, mins), each (..., 8)."""
    sc = sc.to(torch.int32)
    q0, q1, q2 = sc[..., 0:4], sc[..., 4:8], sc[..., 8:12]
    s = torch.cat([q0 & 63, (q2 & 0xF) | ((q0 >> 6) << 4)], dim=-1)
    m = torch.cat([q1 & 63, (q2 >> 4) | ((q1 >> 6) << 4)], dim=-1)
    return s.float(), m.float()


def dequantize(raw, gtype, shape):
    """raw: uint8 numpy array of whole rows. Returns float32 tensor of `shape`."""
    if torch is None:
        raise RuntimeError("PyTorch is required to dequantize weights (torch engine)")
    raw = np.ascontiguousarray(raw)
    if gtype == T_F32:
        return _t(raw.view("<f4").astype(np.float32)).view(shape)
    if gtype == T_F16:
        return _t(raw.view("<f2").astype(np.float32)).view(shape)
    if gtype == T_BF16:
        u = raw.view("<u2").astype(np.uint32) << 16
        return _t(u.view(np.float32)).view(shape)
    be, bb, _ = _BLOCK[gtype]
    blk = raw.reshape(-1, bb)
    if gtype == T_Q8_0:
        d = _f16(blk[:, 0:2])
        q = _t(blk[:, 2:34].view(np.int8)).float()
        return (q * d[:, None]).view(shape)
    if gtype in (T_Q4_0, T_Q4_1):
        d = _f16(blk[:, 0:2])
        if gtype == T_Q4_0:
            q = _nibbles(_t(blk[:, 2:18])).float() - 8.0
            return (q * d[:, None]).view(shape)
        m = _f16(blk[:, 2:4])
        q = _nibbles(_t(blk[:, 4:20])).float()
        return (q * d[:, None] + m[:, None]).view(shape)
    if gtype in (T_Q5_0, T_Q5_1):
        d = _f16(blk[:, 0:2])
        off = 2 if gtype == T_Q5_0 else 4
        qh = _t(np.ascontiguousarray(blk[:, off:off + 4]).view("<u4").astype(np.int64))  # (n,1)
        bits = (qh >> torch.arange(32, dtype=torch.int64)) & 1            # (n,32): bit j -> elem j
        q = _nibbles(_t(blk[:, off + 4:off + 20])).to(torch.int64) | (bits << 4)
        if gtype == T_Q5_0:
            return ((q.float() - 16.0) * d[:, None]).view(shape)
        m = _f16(blk[:, 2:4])
        return (q.float() * d[:, None] + m[:, None]).view(shape)
    if gtype in (T_Q4_K, T_Q5_K):
        d = _f16(blk[:, 0:2])
        dmin = _f16(blk[:, 2:4])
        sc, mn = _scale_min_k4(_t(blk[:, 4:16]))
        if gtype == T_Q4_K:
            qs = _t(blk[:, 16:144]).view(-1, 4, 32)
            q = torch.stack([qs & 0xF, qs >> 4], dim=2).float()            # (n,4,2,32)
        else:
            qh = _t(blk[:, 16:48]).view(-1, 1, 1, 32)
            qs = _t(blk[:, 48:176]).view(-1, 4, 32)
            q = torch.stack([qs & 0xF, qs >> 4], dim=2)                     # (n,4,2,32)
            shift = torch.arange(8, dtype=torch.uint8).view(1, 4, 2, 1)     # bit 2t / 2t+1
            q = (q | (((qh >> shift) & 1) << 4)).float()
        q = q.view(-1, 8, 32)
        w = q * (d[:, None] * sc)[:, :, None] - (dmin[:, None] * mn)[:, :, None]
        return w.view(shape)
    if gtype == T_Q6_K:
        ql = _t(blk[:, 0:128]).view(-1, 2, 2, 32)    # half, (l / l+32), l
        qh = _t(blk[:, 128:192]).view(-1, 2, 1, 32)  # half, -, l
        sc = _t(blk[:, 192:208].view(np.int8)).float().view(-1, 2, 8)
        d = _f16(blk[:, 208:210])
        lo = ql & 0xF                                 # quarters 0,1
        hi = ql >> 4                                  # quarters 2,3
        nib = torch.cat([lo, hi], dim=2)              # (n,2,4,32): q1,q2,q3,q4
        shift = torch.tensor([0, 2, 4, 6], dtype=torch.uint8).view(1, 1, 4, 1)
        q = (nib | (((qh >> shift) & 3) << 4)).float() - 32.0              # (n,2,4,32)
        q = q.view(-1, 2, 8, 16)                      # 16-element groups -> scale index
        w = q * (d[:, None, None] * sc)[..., None]
        return w.view(shape)
    raise ValueError("cannot dequantize %s" % type_name(gtype))


def read_rows(g, info, idx):
    """Dequantize arbitrary rows (e.g. embedding lookups) -> (len(idx), cols)."""
    rows, cols = info.shape
    row_bytes = info.nbytes // rows
    base = g.data_start + info.offset
    idx = [int(i) for i in (idx.tolist() if hasattr(idx, "tolist") else idx)]
    uniq = sorted(set(idx))
    got = {i: g._pread(row_bytes, base + i * row_bytes) for i in uniq}
    sel = np.concatenate([got[i] for i in idx])
    return dequantize(sel, info.gtype, (len(idx), cols))


def read_tensor(g, info, row0=0, row1=None):
    """Dequantize rows [row0,row1) of a tensor to float32."""
    rows = info.shape[0] if len(info.shape) > 1 else 1
    if row1 is None:
        row1 = rows
    shape = (row1 - row0,) + tuple(info.shape[1:]) if len(info.shape) > 1 else info.shape
    return dequantize(g.raw(info, row0, row1), info.gtype, shape)
