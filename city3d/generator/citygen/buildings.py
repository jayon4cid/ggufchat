"""Building generators: one function per architectural style."""
import math
from shapely.geometry import Polygon, box as sbox
from shapely.affinity import rotate

from .mesh import prism, box, flat, rect, circle, frustum, tube
from .materials import MATS
from .plan import BLOCK_Z


def pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]

ZB = BLOCK_Z


def _floors(h, mat):
    fh = MATS[mat]["floor_h"] or 3.3
    return max(1, round(h / fh)) * fh


def parapet(mb, fp, z, mat="roof_concrete", h=0.9, t=0.45):
    inner = fp.buffer(-t, join_style="mitre")
    if inner.is_empty:
        return
    prism(mb, fp.difference(inner), z, z + h, mat, mat)


def rooftop_clutter(mb, fp, z, rng, n=None):
    minx, miny, maxx, maxy = fp.buffer(-3).bounds if not fp.buffer(-3).is_empty else fp.bounds
    if maxx - minx < 4 or maxy - miny < 4:
        return
    for _ in range(rng.integers(1, 4) if n is None else n):
        w, d = rng.uniform(2, 5), rng.uniform(2, 5)
        cx, cy = rng.uniform(minx + w / 2, maxx - w / 2 + 1e-3), rng.uniform(miny + d / 2, maxy - d / 2 + 1e-3)
        if rng.random() < 0.5:
            box(mb, cx, cy, z, w, d, rng.uniform(1.2, 2.5), "metal_grey")
        else:
            box(mb, cx, cy, z, w, d, rng.uniform(2.5, 3.5), "facade_midrise_grey", "roof_gravel")


def flat_block(mb, fp, h, facade, roof, rng, base=None, clutter=True, z0=ZB):
    """Plain extruded building with optional storefront base."""
    h = _floors(h, facade)
    if base and h > 8:
        prism(mb, fp, z0 - 0.3, z0 + 4.5, base, None, vref=z0)
        prism(mb, fp, z0 + 4.5, z0 + h, facade, roof, vref=z0 + 4.5)
    else:
        prism(mb, fp, z0 - 0.3, z0 + h, facade, roof, vref=z0)
    parapet(mb, fp, z0 + h)
    if clutter:
        rooftop_clutter(mb, fp, z0 + h, rng)
    return z0 + h


def roof_frame(mb, fp, z, rng, mat="paint_white"):
    """Open beam frame on condo roofs."""
    minx, miny, maxx, maxy = fp.bounds
    hh = rng.uniform(3, 5)
    for x in (minx + 0.6, maxx - 0.6):
        for y in (miny + 0.6, maxy - 0.6):
            box(mb, x, y, z, 0.8, 0.8, hh, mat)
    box(mb, (minx + maxx) / 2, miny + 0.6, z + hh, maxx - minx, 0.8, 0.8, mat)
    box(mb, (minx + maxx) / 2, maxy - 0.6, z + hh, maxx - minx, 0.8, 0.8, mat)
    box(mb, minx + 0.6, (miny + maxy) / 2, z + hh, 0.8, maxy - miny, 0.8, mat)
    box(mb, maxx - 0.6, (miny + maxy) / 2, z + hh, 0.8, maxy - miny, 0.8, mat)


def chamfer(fp, c):
    return fp.buffer(-c, join_style="mitre").buffer(c, join_style="bevel")


def tower(mb, fp, h, rng, style):
    """Downtown high-rise: 1-3 setback tiers, crown, optional antenna."""
    facade = {"glass": pick(rng, ["facade_glass_blue", "facade_glass_green", "facade_glass_dark"]),
              "stripe": "facade_office_stripe", "tan": "facade_office_tan",
              "condo": pick(rng, ["facade_condo_white", "facade_condo_mint", "facade_condo_peach"])}[style]
    minx, miny, maxx, maxy = fp.bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    w, d = maxx - minx, maxy - miny
    shape = rng.random()
    if shape < 0.2 and style in ("glass", "stripe"):
        base = circle(cx, cy, min(w, d) / 2, 20)
    elif shape < 0.45:
        base = chamfer(fp, min(w, d) * 0.18)
    else:
        base = fp
    tiers = 1 if h < 60 else rng.integers(1, 4)
    z = ZB
    cur = base
    # podium with storefronts
    if style != "condo" and rng.random() < 0.6:
        pod = fp.buffer(1.5, join_style="mitre")
        prism(mb, pod, z - 0.3, z + 9, "storefront", "roof_concrete", vref=z)
        parapet(mb, pod, z + 9)
    remaining = h
    for t in range(tiers):
        th = _floors(remaining * (0.6 if t < tiers - 1 else 1.0), facade)
        prism(mb, cur, z - (0.3 if t == 0 else 0), z + th, facade, "roof_concrete", vref=ZB)
        parapet(mb, cur, z + th, "paint_white" if style == "condo" else "roof_concrete", 1.2)
        z += th
        remaining -= th
        nxt = cur.buffer(-min(w, d) * 0.12, join_style="mitre")
        if nxt.is_empty or nxt.area < 150 or remaining < 10:
            break
        cur = nxt
    if style == "condo":
        roof_frame(mb, cur, z, rng)
    else:
        crown = cur.buffer(-2.5, join_style="mitre")
        if not crown.is_empty:
            prism(mb, crown, z, z + rng.uniform(3, 7), "facade_midrise_grey", "roof_gravel")
        if h > 120 and rng.random() < 0.5:
            c = cur.centroid
            tube(mb, [(c.x, c.y, z), (c.x, c.y, z + rng.uniform(15, 35))], [0.6, 0.2], "metal_grey", n=4)
        else:
            rooftop_clutter(mb, cur, z, rng)
    return z


def deco(mb, fp, front, rng):
    """Two to four storey streamline-moderne hotel with a vertical fin and eyebrows."""
    facade, accent = pick(rng, [("facade_deco_yellow", "paint_teal"), ("facade_deco_pink", "paint_white"),
                                 ("facade_deco_mint", "paint_pink"), ("facade_deco_white", "paint_teal"),
                                 ("facade_deco_white", "paint_yellow")])
    h = _floors(rng.uniform(7, 14), facade)
    top = flat_block(mb, fp, h, facade, "roof_concrete", rng, clutter=False)
    # front edge geometry
    (x0, y0), (x1, y1) = front
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = uy, -ux                      # outward normal for a CCW ring
    ang = math.atan2(uy, ux)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    off = rng.uniform(-0.2, 0.2) * L
    fx, fy = mx + ux * off + nx * 0.6, my + uy * off + ny * 0.6
    box(mb, fx, fy, ZB, 3.0, 1.4, (top - ZB) + rng.uniform(3, 6), accent, ang=ang)
    fh = MATS[facade]["floor_h"]
    z = ZB + fh * 0.75
    while z < top - 1:
        box(mb, mx + nx * 0.5, my + ny * 0.5, z, L - 0.6, 1.0, 0.22, "paint_white", ang=ang)
        z += fh
    # a parapet step in the middle of the front
    box(mb, mx + nx * 0.1, my + ny * 0.1, top, L * 0.35, 1.0, 1.6, accent, ang=ang)


def hip_roof(mb, cx, cy, w, d, ang, z, rh, mat, overhang=0.5):
    w += 2 * overhang
    d += 2 * overhang
    if w < d:
        w, d = d, w
        ang += math.pi / 2
    r = (w - d) / 2
    c, s = math.cos(ang), math.sin(ang)
    T = lambda lx, ly, lz: (cx + lx * c - ly * s, cy + lx * s + ly * c, lz)
    c0, c1, c2, c3 = T(-w / 2, -d / 2, z), T(w / 2, -d / 2, z), T(w / 2, d / 2, z), T(-w / 2, d / 2, z)
    r0, r1 = T(-r, 0, z + rh), T(r, 0, z + rh)
    tw, th = MATS[mat]["tile"]
    uv = lambda p: (p[0] / tw + p[2] / th, p[1] / tw + p[2] / th)
    for f in ([c0, c1, r1, r0], [c2, c3, r0, r1], [c1, c2, r1], [c3, c0, r0]):
        mb.face(f, [uv(p) for p in f], mat)
    flat(mb, rect(cx, cy, w, d, ang), z, mat, up=False)


def house(mb, cx, cy, w, d, ang, rng, big=False):
    facade = pick(rng, ["facade_house", "facade_house", "facade_house_blue"]) if not big else \
        pick(rng, ["facade_house", "facade_deco_white"])
    floors = pick(rng, [1, 1, 2]) if not big else 2
    fh = MATS[facade]["floor_h"]
    h = floors * fh if facade.startswith("facade_house") else _floors(floors * 3.4, facade)
    prism(mb, rect(cx, cy, w, d, ang), ZB - 0.3, ZB + h, facade, None, vref=ZB)
    roof = pick(rng, ["roof_terracotta", "roof_terracotta", "roof_slate"])
    hip_roof(mb, cx, cy, w, d, ang, ZB + h, min(w, d) * rng.uniform(0.25, 0.38), roof)
    return ZB + h


def villa(mb, cx, cy, rng, ang=0.0, scale=1.0):
    w, d = rng.uniform(16, 22) * scale, rng.uniform(11, 15) * scale
    house(mb, cx, cy, w, d, ang, rng, big=True)
    # side wing
    c, s = math.cos(ang), math.sin(ang)
    wx, wy = cx + c * (w / 2 + 4), cy + s * (w / 2 + 4)
    house(mb, wx - s * 2, wy + c * 2, 9, d * 0.8, ang, rng)
    # pool
    px, py = cx - s * (d / 2 + 7), cy + c * (d / 2 + 7)
    pool = rect(px, py, w * 0.6, 5, ang)
    prism(mb, pool.buffer(1.2, join_style="mitre").difference(pool), ZB - 0.1, ZB + 0.15, "sidewalk", "sidewalk")
    flat(mb, pool, ZB + 0.05, "pool_water")
    return [rect(cx, cy, w + 2, d + 2, ang), rect(wx - s * 2, wy + c * 2, 11, d, ang), pool.buffer(1.5)]


def warehouse(mb, fp, rng):
    h = rng.uniform(7, 13)
    prism(mb, fp, ZB - 0.3, ZB + h, "facade_warehouse", "roof_metal", vref=ZB)
    parapet(mb, fp, ZB + h, "facade_warehouse", 0.6, 0.3)
    if rng.random() < 0.4:
        rooftop_clutter(mb, fp, ZB + h, rng, 2)
    return ZB + h
