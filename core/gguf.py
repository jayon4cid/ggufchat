import struct

import numpy as np
import torch

GGUF_MAGIC = 0x46554747

F32 = 0
F16 = 1
Q4_0 = 2
Q8_0 = 8
Q4_K_S = 14
Q4_K_M = 15
Q5_K_S = 16
Q5_K_M = 17
Q6_K = 18

_TYPE_NAMES = {
    F32: "F32", F16: "F16", Q4_0: "Q4_0", Q8_0: "Q8_0",
    Q4_K_S: "Q4_K", Q4_K_M: "Q4_K", Q5_K_S: "Q5_K", Q5_K_M: "Q5_K",
    Q6_K: "Q6_K",
}
_K_KIND = {Q4_K_S: "q4_k", Q4_K_M: "q4_k", Q5_K_S: "q5_k", Q5_K_M: "q5_k"}

_CACHE_BUDGET = 512 * 1024 * 1024
_cache_used = [0]

_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}


def _u32(f):
    return struct.unpack("<I", f.read(4))[0]


def _u64(f):
    return struct.unpack("<Q", f.read(8))[0]


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        magic, version, tensor_count, kv_count = struct.unpack("<IIQQ", self.f.read(24))
        if magic != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        if version < 2:
            raise ValueError("unsupported GGUF version %d" % version)
        self.kv = {}
        for _ in range(kv_count):
            key = self._string()
            self.kv[key.decode("utf-8", "replace")] = self._value(_u32(self.f))
        self.tensors = {}
        for _ in range(tensor_count):
            name = self._string().decode("utf-8", "replace")
            n_dims = _u32(self.f)
            dims = [_u64(self.f) for _ in range(n_dims)]
            gtype = _u32(self.f)
            offset = _u64(self.f)
            self.tensors[name] = (dims, gtype, offset)
        self.alignment = int(self.kv.get("general.alignment", 32))
        self.data_start = (self.f.tell() + self.alignment - 1) // self.alignment * self.alignment

    def _string(self):
        n = _u64(self.f)
        return self.f.read(n)

    def _value(self, t):
        if t == 7:
            return self.f.read(1)[0] != 0
        if t == 8:
            return self._string()
        if t == 9:
            etype = _u32(self.f)
            n = _u64(self.f)
            if etype == 8:
                return [self._string() for _ in range(n)]
            fmt = _SCALAR_FMT.get(etype)
            if fmt is not None:
                size = struct.calcsize(fmt)
                raw = self.f.read(n * size)
                return list(struct.unpack("<" + fmt[1] * n, raw))
            return [self._value(etype) for _ in range(n)]
        fmt = _SCALAR_FMT.get(t)
        if fmt is None:
            raise ValueError("unsupported gguf value type %d" % t)
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]


def _scale_min_k4(j, q):
    if j < 4:
        return int(q[j] & 63), int(q[j + 4] & 63)
    return int((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)), int((q[j + 4] >> 4) | ((q[j - 4] >> 6) << 4))


def _u8(raw):
    return np.frombuffer(bytearray(raw), dtype=np.uint8)


def _f16_view(arr):
    return arr[..., 0:2].copy().view("<f2")[..., 0]


def _torch_u8(arr):
    return torch.from_numpy(np.ascontiguousarray(arr))


class Packed:
    def __init__(self, kind, q, ds, ms, shape, qh=None):
        self.kind = kind
        self.q = q
        self.qh = qh
        self.ds = ds
        self.ms = ms
        self.shape = shape
        self.memo = None

    def num_bytes(self):
        n = self.q.numel() + self.ds.numel() * 4 + (self.ms.numel() * 4 if self.ms is not None else 0)
        if self.qh is not None:
            n += self.qh.numel()
        return n

    def _core_all(self, rows):
        kind = self.kind
        q = self.q
        if kind == "q8_0":
            return q.view(rows, -1, 32).float() * self.ds.view(rows, -1, 1).float()
        if kind == "q4_0":
            qp = q.view(rows, -1, 16)
            v = torch.cat([qp & 0xF, qp >> 4], dim=-1).float() - 8.0
            return v * self.ds.view(rows, -1, 1).float()
        if kind in ("q4_k", "q5_k"):
            sb = q.shape[1] // 128
            qs = q.view(rows, sb, 4, 32)
            ds = self.ds.view(rows, sb, 8).float()
            ms = self.ms.view(rows, sb, 8).float()
            w = torch.empty(rows, sb, 256)
            for t in range(4):
                chunk = qs[:, :, t]
                lo = (chunk & 0xF).float()
                hi = (chunk >> 4).float()
                if kind == "q5_k":
                    qhb = self.qh.view(rows, sb, 32)
                    lo = lo + 16.0 * ((qhb >> (2 * t)) & 1).float()
                    hi = hi + 16.0 * ((qhb >> (2 * t + 1)) & 1).float()
                w[:, :, 64 * t:64 * t + 32] = lo * ds[:, :, 2 * t:2 * t + 1] + ms[:, :, 2 * t:2 * t + 1]
                w[:, :, 64 * t + 32:64 * t + 64] = hi * ds[:, :, 2 * t + 1:2 * t + 2] + ms[:, :, 2 * t + 1:2 * t + 2]
            return w
        if kind == "q6_k":
            sb = q.shape[1] // 192
            q3 = q.view(rows, sb, 192)
            ql = q3[:, :, :128].view(rows, sb, 2, 64)
            qh = q3[:, :, 128:].view(rows, sb, 2, 32)
            ds = self.ds.view(rows, sb, 16).float()
            ms = self.ms.view(rows, sb, 16).float()
            w = torch.empty(rows, sb, 256)
            for h in range(2):
                qlh = ql[:, :, h]
                qhh = qh[:, :, h]
                base = 128 * h
                w[:, :, base + 0:base + 32] = ((qlh[:, :, 0:32] & 0xF) | ((qhh[:, :, 0:32] & 3) << 4)).float()
                w[:, :, base + 32:base + 64] = ((qlh[:, :, 32:64] & 0xF) | ((qhh[:, :, 0:32] >> 2 & 3) << 4)).float()
                w[:, :, base + 64:base + 96] = ((qlh[:, :, 0:32] >> 4) | ((qhh[:, :, 0:32] >> 4 & 3) << 4)).float()
                w[:, :, base + 96:base + 128] = ((qlh[:, :, 32:64] >> 4) | ((qhh[:, :, 0:32] >> 6 & 3) << 4)).float()
                for r in range(16):
                    sl = slice(base + 16 * r, base + 16 * r + 16)
                    scale = ds[:, :, 8 * h + r:8 * h + r + 1]
                    w[:, :, sl] = w[:, :, sl] * scale + ms[:, :, 8 * h + r:8 * h + r + 1]
            return w
        raise ValueError(kind)

    def dequant(self, dtype=torch.float32):
        if self.memo is not None:
            return self.memo if self.memo.dtype == dtype else self.memo.to(dtype)
        w = self._core_all(self.shape[0]).view(self.shape)
        if w.numel() * 4 <= 64 * 1024 * 1024 and _cache_used[0] < _CACHE_BUDGET:
            self.memo = w
            _cache_used[0] += w.numel() * 4
            return w if w.dtype == dtype else w.to(dtype)
        return w.to(dtype)

    def dequant_rows(self, idx):
        n = int(idx.numel())
        sub = Packed(self.kind, self.q[idx], self.ds[idx], self.ms[idx] if self.ms is not None else None,
                     (n, self.shape[1]), qh=self.qh[idx] if self.qh is not None else None)
        return sub._core_all(n).view(idx.shape + (self.shape[1],))


def dequantize(raw, dims, gtype):
    shape = tuple(reversed(dims))
    if gtype == F32:
        return torch.from_numpy(_u8(raw).view("<f4").astype(np.float32)).view(shape)
    if gtype == F16:
        return torch.from_numpy(_u8(raw).view("<f2").astype(np.float32)).view(shape)
    if gtype == Q8_0:
        rows, groups = shape[0], shape[1] // 32
        arr = _u8(raw).reshape(rows, groups, 34)
        d = _f16_view(arr[:, :, 0:2]).astype(np.float32)
        q = arr[:, :, 2:].copy().view(np.int8).reshape(rows, groups * 32)
        return Packed("q8_0", torch.from_numpy(q), torch.from_numpy(d), None, shape)
    if gtype == Q4_0:
        rows, groups = shape[0], shape[1] // 32
        arr = _u8(raw).reshape(rows, groups, 18)
        d = _f16_view(arr[:, :, 0:2]).astype(np.float32)
        q = arr[:, :, 2:].reshape(rows, groups * 16)
        return Packed("q4_0", _torch_u8(q), torch.from_numpy(d), None, shape)
    if gtype in (Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M):
        kind = _K_KIND[gtype]
        rows = shape[0]
        sb = shape[1] // 256
        width = 176 if kind == "q5_k" else 144
        arr = _u8(raw).reshape(rows, sb, width)
        d = _f16_view(arr[:, :, 0:2]).astype(np.float32)
        dmin = _f16_view(arr[:, :, 2:4]).astype(np.float32)
        scales = arr[:, :, 4:16]
        sc = np.empty((rows, sb, 8), np.float32)
        mn = np.empty((rows, sb, 8), np.float32)
        for j in range(8):
            idx_src = scales[:, :, j] if j < 4 else scales[:, :, j - 4]
            byte = scales[:, :, j + 4]
            if j < 4:
                sc[:, :, j] = idx_src & 63
                mn[:, :, j] = byte & 63
            else:
                sc[:, :, j] = (byte & 0xF) | ((idx_src >> 6) << 4)
                mn[:, :, j] = (byte >> 4) | ((idx_src >> 6) << 4)
        ds = d[:, :, None] * sc
        ms = -(dmin[:, :, None] * mn)
        if kind == "q4_k":
            q = arr[:, :, 16:144].reshape(rows, sb * 128)
            return Packed(kind, _torch_u8(q), torch.from_numpy(ds.reshape(rows, sb * 8)), torch.from_numpy(ms.reshape(rows, sb * 8)), shape)
        qh = arr[:, :, 16:48].reshape(rows, sb * 32)
        q = arr[:, :, 48:176].reshape(rows, sb * 128)
        return Packed(kind, _torch_u8(q), torch.from_numpy(ds.reshape(rows, sb * 8)), torch.from_numpy(ms.reshape(rows, sb * 8)), shape, qh=_torch_u8(qh))
    if gtype == Q6_K:
        rows = shape[0]
        sb = shape[1] // 256
        arr = _u8(raw).reshape(rows, sb, 210)
        d = _f16_view(arr[:, :, 0:2]).astype(np.float32)
        ql = arr[:, :, 2:130]
        qh = arr[:, :, 130:194]
        sc = arr[:, :, 194:210].copy().view(np.int8).astype(np.float32)
        ds = d[:, :, None] * sc
        ms = -(32.0 * ds)
        q6 = np.concatenate([ql.reshape(rows, sb, 128), qh.reshape(rows, sb, 64)], axis=-1)
        return Packed("q6_k", _torch_u8(q6.reshape(rows, sb * 192)), torch.from_numpy(ds.reshape(rows, sb * 16)), torch.from_numpy(ms.reshape(rows, sb * 16)), shape)
    name = _TYPE_NAMES.get(gtype, str(gtype))
    raise ValueError("unsupported tensor quantization %s (supported: F16, F32, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K)" % name)


def load_model(path):
    r = Reader(path)
    f = r.f
    weights = {}
    quant_counts = {}
    n_params = 0
    for name, (dims, gtype, offset) in r.tensors.items():
        f.seek(r.data_start + offset)
        n = tensor_numel(dims)
        n_params += n
        if gtype in (F32, F16):
            itemsize = 4 if gtype == F32 else 2
            raw = f.read(n * itemsize)
            weights[name] = dequantize(raw, dims, gtype)
        elif gtype in (Q4_0, Q8_0):
            nbytes = n // 32 * (18 if gtype == Q4_0 else 34)
            weights[name] = dequantize(f.read(nbytes), dims, gtype)
        elif gtype in (Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M):
            nbytes = n // 256 * (176 if gtype in (Q5_K_S, Q5_K_M) else 144)
            weights[name] = dequantize(f.read(nbytes), dims, gtype)
        elif gtype == Q6_K:
            weights[name] = dequantize(f.read(n // 256 * 210), dims, gtype)
        else:
            raise ValueError("tensor %r uses unsupported quantization %s (supported: F16, F32, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K)"
                             % (name, _TYPE_NAMES.get(gtype, gtype)))
        tname = _TYPE_NAMES.get(gtype, str(gtype))
        quant_counts[tname] = quant_counts.get(tname, 0) + 1
    return r.kv, weights, quant_counts, n_params


def tensor_numel(dims):
    n = 1
    for d in dims:
        n *= d
    return n
