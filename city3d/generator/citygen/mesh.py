"""Lightweight mesh accumulation + geometry primitives (no bpy dependency).

All geometry is accumulated into MeshBuilders keyed by (category, chunk).
Faces carry their own vertices (flat shading, per-face UVs), which keeps
UV seams trivial and is what a low-poly city wants anyway.
Coordinates: Blender convention, metres, X east, Y north, Z up.
"""
import math
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, GeometryCollection, box as sbox
from shapely.geometry.polygon import orient

from .materials import MATS

CHUNK = 500.0


class MeshBuilder:
    __slots__ = ("v", "uv", "f", "m")

    def __init__(self):
        self.v, self.uv, self.f, self.m = [], [], [], []

    def face(self, pts, uvs, mat):
        self.v.extend(pts)
        self.uv.extend(uvs)
        self.f.append(len(pts))
        self.m.append(mat)

    def __len__(self):
        return len(self.f)


class World:
    """Holds every MeshBuilder; routes geometry into spatial chunks."""

    def __init__(self):
        self.b = {}

    def get(self, cat, x=0.0, y=0.0, chunked=True):
        key = (cat, int(math.floor(x / CHUNK)), int(math.floor(y / CHUNK))) if chunked else (cat, 0, 0)
        mb = self.b.get(key)
        if mb is None:
            mb = self.b[key] = MeshBuilder()
        return mb

    def stats(self):
        return sum(len(m) for m in self.b.values()), sum(len(m.v) for m in self.b.values())


# ------------------------------------------------------------ polygons --
def polys(geom):
    """Yield the Polygons inside any shapely geometry."""
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for g in geom.geoms:
            yield from polys(g)


def _ccw(pts):
    a = 0.0
    for i in range(3):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 3]
        a += x0 * y1 - x1 * y0
    return pts if a > 0 else pts[::-1]


def triangles(poly):
    poly = poly.buffer(0) if not poly.is_valid else poly
    for p in polys(poly):
        if p.area < 1e-3:
            continue
        p = shapely.set_precision(p, 0.001)
        try:
            tri = shapely.constrained_delaunay_triangles(p)
        except Exception:
            continue
        for t in getattr(tri, "geoms", []):
            c = list(t.exterior.coords)[:3]
            if abs((c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[2][0] - c[0][0]) * (c[1][1] - c[0][1])) < 1e-6:
                continue
            yield _ccw(c)


def flat(mb, geom, z, mat, uv_off=(0.0, 0.0), up=True):
    """Horizontal surface with world-planar UVs."""
    tw, th = MATS[mat]["tile"]
    for p in polys(geom):
        for t in triangles(p):
            if not up:
                t = t[::-1]
            mb.face([(x, y, z) for x, y in t],
                    [(x / tw + uv_off[0], y / th + uv_off[1]) for x, y in t], mat)


def _ring_walls(mb, coords, z0, z1, mat, vref, u0=0.0):
    tw, th = MATS[mat]["tile"]
    u = u0
    n = len(coords) - 1
    for i in range(n):
        (x0, y0), (x1, y1) = coords[i][:2], coords[i + 1][:2]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-4:
            continue
        ua, ub = u / tw, (u + L) / tw
        va, vb = (z0 - vref) / th, (z1 - vref) / th
        mb.face([(x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)],
                [(ua, va), (ub, va), (ub, vb), (ua, vb)], mat)
        u += L
    return u


def walls(mb, geom, z0, z1, mat, vref=None):
    vref = z0 if vref is None else vref
    for p in polys(geom):
        p = orient(p, 1.0)
        _ring_walls(mb, list(p.exterior.coords), z0, z1, mat, vref)
        for h in p.interiors:
            _ring_walls(mb, list(h.coords), z0, z1, mat, vref)


def prism(mb, geom, z0, z1, wall_mat, top_mat=None, vref=None, bottom_mat=None):
    walls(mb, geom, z0, z1, wall_mat, vref)
    if top_mat:
        flat(mb, geom, z1, top_mat)
    if bottom_mat:
        flat(mb, geom, z0, bottom_mat, up=False)


def rect(cx, cy, w, d, ang=0.0):
    c, s = math.cos(ang), math.sin(ang)
    pts = []
    for dx, dy in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)):
        pts.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return Polygon(pts)


def box(mb, cx, cy, z0, w, d, h, mat, top=None, ang=0.0, bottom=False):
    prism(mb, rect(cx, cy, w, d, ang), z0, z0 + h, mat, top or mat,
          bottom_mat=(top or mat) if bottom else None)


def circle(cx, cy, r, n=16, rot=0.0):
    return Polygon([(cx + r * math.cos(rot + 2 * math.pi * i / n),
                     cy + r * math.sin(rot + 2 * math.pi * i / n)) for i in range(n)])


def ellipse(cx, cy, rx, ry, n=48):
    return Polygon([(cx + rx * math.cos(2 * math.pi * i / n),
                     cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)])


def frustum(mb, cx, cy, z0, z1, r0, r1, mat, n=12, top=None, vref=None):
    """Tapered cylinder (n-gon) with optional cap."""
    tw, th = MATS[mat]["tile"]
    vref = z0 if vref is None else vref
    per = 2 * math.pi * r0
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p = [(cx + r0 * math.cos(a0), cy + r0 * math.sin(a0), z0),
             (cx + r0 * math.cos(a1), cy + r0 * math.sin(a1), z0),
             (cx + r1 * math.cos(a1), cy + r1 * math.sin(a1), z1),
             (cx + r1 * math.cos(a0), cy + r1 * math.sin(a0), z1)]
        u0, u1 = per * i / n / tw, per * (i + 1) / n / tw
        v0, v1 = (z0 - vref) / th, (z1 - vref) / th
        mb.face(p, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], mat)
    if top:
        flat(mb, circle(cx, cy, r1, n), z1, top)


def tube(mb, path, radii, mat, n=6, cap=None):
    """Loft an n-gon along a 3D polyline (trunks, cables, fuselages)."""
    tw, th = MATS[mat]["tile"]
    path = [np.array(p, float) for p in path]
    rings = []
    for i, p in enumerate(path):
        t = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        t /= (np.linalg.norm(t) + 1e-9)
        ref = np.array([0, 0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0, 0])
        a = np.cross(t, ref); a /= np.linalg.norm(a)
        b = np.cross(t, a)
        r = radii[i]
        rings.append([p + r * (math.cos(2 * math.pi * k / n) * a + math.sin(2 * math.pi * k / n) * b)
                      for k in range(n)])
    L = 0.0
    for i in range(len(rings) - 1):
        seg = float(np.linalg.norm(path[i + 1] - path[i]))
        for k in range(n):
            k1 = (k + 1) % n
            pts = [rings[i][k], rings[i][k1], rings[i + 1][k1], rings[i + 1][k]]
            mb.face([tuple(q) for q in pts],
                    [(k / n, L / th), ((k + 1) / n, L / th), ((k + 1) / n, (L + seg) / th), (k / n, (L + seg) / th)],
                    mat)
        L += seg
    if cap:
        for ring, rev in ((rings[0], False), (rings[-1], True)):
            pts = [tuple(q) for q in ring]
            if not rev:
                pts = pts[::-1]
            mb.face(pts, [(0.5, 0.5)] * len(pts), cap)


def blob(mb, cx, cy, cz, rx, ry, rz, mat, rng, seg=7, rings=4, jitter=0.12):
    """Jittered low-poly ellipsoid (tree canopies, bushes)."""
    tw, th = MATS[mat]["tile"]
    pts = []
    for j in range(rings + 1):
        phi = math.pi * j / rings
        row = []
        for i in range(seg):
            th_ = 2 * math.pi * i / seg + (j % 2) * math.pi / seg
            k = 1.0 + (rng.uniform(-jitter, jitter) if 0 < j < rings else 0)
            row.append((cx + rx * k * math.sin(phi) * math.cos(th_),
                        cy + ry * k * math.sin(phi) * math.sin(th_),
                        cz + rz * k * math.cos(phi)))
        pts.append(row)
    for j in range(rings):
        for i in range(seg):
            i1 = (i + 1) % seg
            a, b, c, d = pts[j][i], pts[j][i1], pts[j + 1][i1], pts[j + 1][i]
            uvs = [(a[0] / tw + a[2] / th, a[1] / tw), (b[0] / tw + b[2] / th, b[1] / tw),
                   (c[0] / tw + c[2] / th, c[1] / tw), (d[0] / tw + d[2] / th, d[1] / tw)]
            if j == 0:
                mb.face([a, d, c], [uvs[0], uvs[3], uvs[2]], mat)
            elif j == rings - 1:
                mb.face([a, d, b], [uvs[0], uvs[3], uvs[1]], mat)
            else:
                mb.face([a, d, c, b], [uvs[0], uvs[3], uvs[2], uvs[1]], mat)


def strip(mb, pts2d, width, zfun, mat, uv_mode="world"):
    """Flat ribbon along a 2D polyline (lane markings, decks, paths).
    zfun(i) gives the height at sample i."""
    tw, th = MATS[mat]["tile"]
    P = [np.array(p, float) for p in pts2d]
    L = 0.0
    for i in range(len(P) - 1):
        d = P[i + 1] - P[i]
        seg = float(np.linalg.norm(d))
        if seg < 1e-6:
            continue
        n = np.array([-d[1], d[0]]) / seg * width / 2
        a, b = P[i] - n, P[i] + n
        c, e = P[i + 1] + n, P[i + 1] - n
        z0, z1 = zfun(i), zfun(i + 1)
        quad = [(a[0], a[1], z0), (e[0], e[1], z1), (c[0], c[1], z1), (b[0], b[1], z0)]
        if uv_mode == "world":
            uvs = [(q[0] / tw, q[1] / th) for q in quad]
        else:
            uvs = [(0, L / th), (0, (L + seg) / th), (1, (L + seg) / th), (1, L / th)]
        mb.face(quad, uvs, mat)
        L += seg


def resample(line_coords, step):
    """Evenly resample a 2D polyline."""
    from shapely.geometry import LineString
    ls = LineString(line_coords)
    n = max(1, int(ls.length / step))
    return [tuple(ls.interpolate(ls.length * i / n).coords[0]) for i in range(n + 1)]
