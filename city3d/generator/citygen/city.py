"""Turns the Plan into geometry: terrain, roads, blocks, buildings, bridges, trees."""
import math
import numpy as np
from shapely.geometry import Point, LineString, Polygon, box as sbox
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree
from shapely.geometry.polygon import orient

from .mesh import (CHUNK, polys, flat, walls, prism, box, strip, resample, rect, circle,
                   tube, frustum)
from .plan import LAND_Z, ROAD_Z, BLOCK_Z, SEA_FLOOR
from . import buildings as B
from .nature import tree


def pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def chunked_flat(W, cat, geom, z, mat):
    minx, miny, maxx, maxy = geom.bounds
    for i in range(int(math.floor(minx / CHUNK)), int(math.floor(maxx / CHUNK)) + 1):
        for j in range(int(math.floor(miny / CHUNK)), int(math.floor(maxy / CHUNK)) + 1):
            cell = sbox(i * CHUNK, j * CHUNK, (i + 1) * CHUNK, (j + 1) * CHUNK)
            part = geom.intersection(cell)
            if not part.is_empty:
                flat(W.get(cat, (i + 0.5) * CHUNK, (j + 0.5) * CHUNK), part, z, mat)


# ------------------------------------------------------------- terrain --
def terrain(W, plan):
    for name, isl in plan.islands.items():
        c = isl.centroid
        mb = W.get("Terrain", c.x, c.y)
        for p in polys(isl):
            p = orient(p, 1.0)
            coords = list(p.exterior.coords)
            for i in range(len(coords) - 1):
                (x0, y0), (x1, y1) = coords[i], coords[i + 1]
                L = math.hypot(x1 - x0, y1 - y0)
                if L < 1e-3:
                    continue
                beach = name == "barrier" and min(x0, x1) > 1150
                mat = "sand" if beach else "seawall"
                z1 = LAND_Z
                mb.face([(x0, y0, SEA_FLOOR), (x1, y1, SEA_FLOOR), (x1, y1, z1), (x0, y0, z1)],
                        [(0, -1.4), (L / 8, -1.4), (L / 8, 1), (0, 1)] if not beach else
                        [(x0 / 20, 0), (x1 / 20, 0), (x1 / 20, .3), (x0 / 20, .3)], mat)
    special = unary_union([plan.districts["port"], plan.islands["stadium"]])
    chunked_flat(W, "Terrain", plan.land.difference(plan.beach).difference(special), LAND_Z, "grass")
    chunked_flat(W, "Terrain", plan.beach, LAND_Z, "sand")
    chunked_flat(W, "Terrain", special, LAND_Z, "concrete")
    # surf line along the beach
    edge = plan.beach.buffer(4).difference(plan.land)
    flat(W.get("Water", 1300, 0), edge, 0.04, "paint_white")
    # ocean: 30 km square in 2.5 km tiles so the horizon reads as open sea
    mb = W.get("Water", 0, 0, chunked=False)
    tw, th = 40.0, 40.0
    for i in range(-6, 6):
        for j in range(-6, 6):
            x0, y0, x1, y1 = i * 2500, j * 2500, (i + 1) * 2500, (j + 1) * 2500
            mb.face([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)],
                    [(x0 / tw, y0 / th), (x1 / tw, y0 / th), (x1 / tw, y1 / th), (x0 / tw, y1 / th)], "water")


# --------------------------------------------------------------- roads --
def roads(W, plan):
    chunked_flat(W, "Roads", plan.roads, ROAD_Z, "asphalt")
    lines = [(l, w, k) for l, w, k in plan.road_lines if not l.is_empty]
    tree_idx = STRtree([l for l, _, _ in lines])
    plan.lamp_points = []
    for idx, (l, w, kind) in enumerate(lines):
        for seg in getattr(l, "geoms", [l]):
            if seg.length < 10:
                continue
            pts = resample(list(seg.coords), 3.0)
            for i in range(0, len(pts) - 1, 3):
                a, b = pts[i], pts[min(i + 1, len(pts) - 1)]
                mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                near = [j for j in tree_idx.query(mid.buffer(w * 0.8 + 6)) if j != idx]
                if near or not plan.roads.contains(mid):
                    continue
                mat = "marking_yellow" if kind == "avenue" else "marking_white"
                strip(W.get("Roads", mid.x, mid.y), [a, b], 0.3 if kind != "avenue" else 0.5,
                      lambda _: ROAD_Z + 0.02, mat)
            if kind in ("avenue", "drive"):
                for d in np.arange(15, seg.length - 15, 38):
                    p = seg.interpolate(d)
                    q = seg.interpolate(min(d + 1, seg.length))
                    tx, ty = q.x - p.x, q.y - p.y
                    tl = math.hypot(tx, ty) or 1
                    nx, ny = -ty / tl, tx / tl
                    for side in (1, -1):
                        lp = Point(p.x + nx * side * (w / 2 + 1.2), p.y + ny * side * (w / 2 + 1.2))
                        if tree_idx.query(lp.buffer(w / 2 + 3), predicate="intersects").size > 1:
                            continue
                        plan.lamp_points.append((lp.x, lp.y, -nx * side, -ny * side))


def street_lights(W, plan):
    for x, y, dx, dy in plan.lamp_points:
        mb = W.get("Props", x, y)
        z = BLOCK_Z
        tube(mb, [(x, y, z), (x, y, z + 8.5)], [0.14, 0.1], "metal_grey", n=4)
        ex, ey = x + dx * 2.2, y + dy * 2.2
        tube(mb, [(x, y, z + 8.3), (ex, ey, z + 8.6)], [0.07, 0.07], "metal_grey", n=4)
        box(mb, ex, ey, z + 8.35, 0.9, 0.45, 0.25, "lamp", ang=math.atan2(dy, dx))


# -------------------------------------------------------------- bridges --
def _smoothstep(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def bridges(W, plan):
    land = prep(plan.land)
    for pts, H, width in plan.bridges:
        samples = resample(pts, 5.0)
        ls = LineString(samples)
        total = ls.length
        dist = [ls.project(Point(p)) for p in samples]
        ramp = max(40.0, H * 9)
        zfun = lambda i: LAND_Z + 0.12 + (H - LAND_Z) * _smoothstep(min(dist[i], total - dist[i]) / ramp)
        c = ls.interpolate(0.5, normalized=True)
        mb = W.get("Bridges", c.x, c.y)
        # deck top, sides and underside
        P = np.array(samples)
        for i in range(len(P) - 1):
            d = P[i + 1] - P[i]
            L = np.linalg.norm(d)
            n = np.array([-d[1], d[0]]) / L
            z0, z1 = zfun(i), zfun(i + 1)
            hw = width / 2
            a0, a1 = P[i] - n * hw, P[i + 1] - n * hw
            b0, b1 = P[i] + n * hw, P[i + 1] + n * hw
            T = lambda p, z: (float(p[0]), float(p[1]), float(z))
            uv = lambda p: (float(p[0]) / 12, float(p[1]) / 12)
            mb.face([T(a0, z0), T(a1, z1), T(b1, z1), T(b0, z0)], [uv(a0), uv(a1), uv(b1), uv(b0)], "asphalt")
            th = 1.6
            mb.face([T(b0, z0 - th), T(b1, z1 - th), T(a1, z1 - th), T(a0, z0 - th)],
                    [uv(b0), uv(b1), uv(a1), uv(a0)], "concrete")
            for side, (p0, p1) in ((1, (b0, b1)), (-1, (a0, a1))):
                # outer face of the deck + parapet as one wall
                q = [T(p0, z0 - th), T(p1, z1 - th), T(p1, z1 + 1.0), T(p0, z0 + 1.0)]
                uvq = [(0, 0), (L / 8, 0), (L / 8, 0.5), (0, 0.5)]
                if side == 1:
                    mb.face(q, uvq, "concrete")
                else:
                    mb.face(q[::-1], uvq[::-1], "concrete")
                # parapet inner face + top
                inner0, inner1 = p0 - n * side * 0.45, p1 - n * side * 0.45
                q2 = [T(inner0, z0), T(inner1, z1), T(inner1, z1 + 1.0), T(inner0, z0 + 1.0)]
                if side == 1:
                    mb.face(q2[::-1], uvq[::-1], "concrete")
                else:
                    mb.face(q2, uvq, "concrete")
                top = [T(inner0, z0 + 1.0), T(inner1, z1 + 1.0), T(p1, z1 + 1.0), T(p0, z0 + 1.0)]
                mb.face(top if side == -1 else top[::-1], [(0, 0)] * 4, "concrete")
            # centre line
            if i % 3 == 0:
                strip(mb, [P[i], P[i + 1]], 0.4, lambda k, z0=z0, z1=z1: (z0, z1)[k] + 0.03, "marking_yellow")
        # piers over water
        for dd in np.arange(30, total - 20, 42):
            p = ls.interpolate(dd)
            if land.contains(p):
                continue
            q = ls.interpolate(min(dd + 1, total))
            ang = math.atan2(q.y - p.y, q.x - p.x)
            i = int(np.argmin([abs(x - dd) for x in dist]))
            zt = zfun(i) - 1.6
            nx, ny = -math.sin(ang), math.cos(ang)
            for s in (-1, 1):
                off = width * 0.28 * s
                box(mb, p.x + nx * off, p.y + ny * off, -3, 1.6, 1.6, zt + 3, "concrete", ang=ang)
            box(mb, p.x, p.y, zt - 1.2, 2.2, width * 0.8, 1.2, "concrete", ang=ang)
            box(mb, p.x, p.y, -3, 4, width * 0.75, 3.6, "seawall", ang=ang)
        # little gate houses at the land ends of long bridges
        if total > 250:
            for end, nxt in ((samples[0], samples[3]), (samples[-1], samples[-4])):
                ang = math.atan2(nxt[1] - end[1], nxt[0] - end[0])
                nx, ny = -math.sin(ang), math.cos(ang)
                for s in (-1, 1):
                    hx = end[0] + nx * s * (width / 2 + 3) + math.cos(ang) * 6
                    hy = end[1] + ny * s * (width / 2 + 3) + math.sin(ang) * 6
                    box(mb, hx, hy, LAND_Z, 4.5, 4.5, 5.5, "facade_deco_yellow", "roof_terracotta", ang=ang)
                    B.hip_roof(mb, hx, hy, 4.5, 4.5, ang, LAND_Z + 5.5, 1.6, "roof_terracotta", 0.4)


# --------------------------------------------------------- blocks/lots --
DISTRICT = {
    "downtown":    dict(cell=(30, 30), setback=5, merge=0.65, top="concrete"),
    "industrial":  dict(cell=(38, 28), setback=3, merge=0.35, top="concrete"),
    "suburb":      dict(cell=(19, 22), setback=3, merge=0.0, top="grass"),
    "midtown":     dict(cell=(30, 28), setback=4, merge=0.3, top="grass"),
    "beach_north": dict(cell=(32, 32), setback=5, merge=0.6, top="grass"),
    "beach_mid":   dict(cell=(24, 26), setback=3, merge=0.15, top="grass"),
    "beach_south": dict(cell=(30, 30), setback=4, merge=0.35, top="grass"),
    "palm":        dict(cell=(40, 40), setback=3, merge=0.0, top="grass"),
}


def _cells(inner, cw, ch, rng, merge):
    minx, miny, maxx, maxy = inner.bounds
    nx, ny = int((maxx - minx) // cw), int((maxy - miny) // ch)
    if nx < 1 or ny < 1:
        return []
    ox = minx + ((maxx - minx) - nx * cw) / 2
    oy = miny + ((maxy - miny) - ny * ch) / 2
    pinner = prep(inner)
    ok = {}
    for i in range(nx):
        for j in range(ny):
            c = sbox(ox + i * cw, oy + j * ch, ox + (i + 1) * cw, oy + (j + 1) * ch)
            ok[(i, j)] = pinner.contains(c)
    used, lots = set(), []
    for i in range(nx):
        for j in range(ny):
            if not ok[(i, j)] or (i, j) in used:
                continue
            if merge and rng.random() < merge:
                quad = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
                if all(ok.get(q) and q not in used for q in quad):
                    used.update(quad)
                    lots.append((sbox(ox + i * cw, oy + j * ch, ox + (i + 2) * cw, oy + (j + 2) * ch), True))
                    continue
            used.add((i, j))
            lots.append((sbox(ox + i * cw, oy + j * ch, ox + (i + 1) * cw, oy + (j + 1) * ch), False))
    return lots


def _front_edge(fp, roads_geom):
    coords = list(orient(fp, 1.0).exterior.coords)
    best, edge = 1e9, None
    for i in range(len(coords) - 1):
        a, b = coords[i], coords[i + 1]
        m = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        d = roads_geom.distance(m)
        if d < best:
            best, edge = d, (a, b)
    return edge


def blocks_and_buildings(W, plan, rng):
    footprints = []
    reserved = unary_union(plan.reserved)
    dt = plan.supertall
    roads_near = plan.roads
    plan.park_areas = []
    for blk in plan.blocks:
        poly, dist = blk["poly"], blk["district"]
        cfg = DISTRICT[dist]
        c = poly.centroid
        mb_t = W.get("Terrain", c.x, c.y)
        # curb + sidewalk ring + interior surface
        prism(mb_t, poly, LAND_Z, BLOCK_Z, "sidewalk", None)
        ring_in = poly.buffer(-3.5, join_style="mitre")
        flat(mb_t, poly.difference(ring_in), BLOCK_Z, "sidewalk")
        top = "concrete" if blk.get("plaza") else ("grass" if blk["park"] else cfg["top"])
        flat(mb_t, ring_in, BLOCK_Z + 0.005, top)
        if blk["park"]:
            plan.park_areas.append(ring_in)
            # cross paths
            mnx, mny, mxx, mxy = ring_in.bounds
            for ln in (LineString([(mnx, (mny + mxy) / 2), (mxx, (mny + mxy) / 2)]),
                       LineString([((mnx + mxx) / 2, mny), ((mnx + mxx) / 2, mxy)])):
                flat(mb_t, ln.buffer(2.0).intersection(ring_in), BLOCK_Z + 0.02, "sidewalk")
            continue
        inner = ring_in.buffer(-cfg["setback"] + 3.5, join_style="mitre").difference(reserved)
        if inner.is_empty:
            continue
        mb = W.get("Buildings", c.x, c.y)
        if dist == "palm":
            for lot, _ in _cells(inner, *cfg["cell"], rng, 0):
                lc = lot.centroid
                footprints += B.villa(mb, lc.x, lc.y - 4, rng, 0.0, 0.8)
            continue
        for lot, merged in _cells(inner, *cfg["cell"], rng, cfg["merge"]):
            g = rng.uniform(1.0, 3.0)
            fp = lot.buffer(-g, join_style="mitre")
            if fp.is_empty or fp.area < 40:
                continue
            lc = fp.centroid
            if dist == "downtown":
                d = math.hypot(lc.x - dt[0], lc.y - dt[1])
                hmax = 26 + 190 * math.exp(-d / 330)
                if merged:
                    h = rng.uniform(0.45, 1.0) * hmax
                    B.tower(mb, fp, max(h, 30), rng, pick(rng, ["glass", "glass", "stripe", "tan", "condo"]))
                else:
                    h = rng.uniform(0.3, 0.7) * hmax
                    if h > 45 and rng.random() < 0.6:
                        B.tower(mb, fp, h, rng, pick(rng, ["glass", "stripe", "condo"]))
                    else:
                        B.flat_block(mb, fp, max(h, 10), pick(rng, ["facade_midrise", "facade_midrise_grey",
                                                                      "facade_office_tan", "facade_brick"]),
                                     "roof_concrete", rng, base="storefront")
            elif dist == "industrial":
                if rng.random() < 0.65:
                    B.warehouse(mb, fp, rng)
                else:
                    B.flat_block(mb, fp, rng.uniform(8, 22), pick(rng, ["facade_brick", "facade_midrise_grey",
                                                                         "facade_warehouse"]),
                                 pick(rng, ["roof_concrete", "roof_gravel"]), rng)
            elif dist == "suburb":
                mnx, mny, mxx, mxy = fp.bounds
                w, d = min(mxx - mnx, rng.uniform(9, 13)), min(mxy - mny, rng.uniform(8, 11))
                B.house(mb, lc.x, lc.y, w, d, 0.0, rng)
                fp = rect(lc.x, lc.y, w + 1, d + 1)
            elif dist == "midtown":
                if merged or rng.random() < 0.15:
                    B.tower(mb, fp, rng.uniform(35, 85), rng, "condo")
                else:
                    B.flat_block(mb, fp, rng.uniform(10, 28), pick(rng, ["facade_midrise", "facade_midrise",
                                                                          "facade_midrise_grey"]),
                                 "roof_concrete", rng, base="storefront" if rng.random() < 0.4 else None)
            elif dist == "beach_north":
                if merged:
                    B.tower(mb, fp, rng.uniform(45, 130), rng, pick(rng, ["condo", "condo", "glass"]))
                else:
                    B.flat_block(mb, fp, rng.uniform(10, 25), pick(rng, ["facade_midrise", "facade_condo_white"]),
                                 "roof_concrete", rng)
            elif dist == "beach_mid":
                if lc.x > 975 or rng.random() < 0.35:
                    B.deco(mb, fp, _front_edge(fp, roads_near), rng)
                elif merged:
                    B.tower(mb, fp, rng.uniform(30, 70), rng, "condo")
                else:
                    B.flat_block(mb, fp, rng.uniform(9, 22), "facade_midrise", "roof_concrete", rng,
                                 base="storefront" if rng.random() < 0.5 else None)
            elif dist == "beach_south":
                if merged:
                    B.tower(mb, fp, rng.uniform(30, 80), rng, "condo")
                elif rng.random() < 0.4:
                    B.deco(mb, fp, _front_edge(fp, roads_near), rng)
                else:
                    B.flat_block(mb, fp, rng.uniform(9, 20), pick(rng, ["facade_midrise", "facade_condo_peach",
                                                                         "facade_condo_mint"]),
                                 "roof_concrete", rng)
            footprints.append(fp)
    return footprints


# ----------------------------------------------------------- vegetation --
class Planter:
    """Places trees while avoiding roads, buildings and water."""

    def __init__(self, W, plan, footprints, rng):
        self.W, self.rng = W, rng
        self.land = prep(plan.land.buffer(-2.5))
        self.roads = prep(plan.roads.buffer(1.5))
        self.blocked = []
        self.fp_tree = STRtree([f.buffer(2.5) for f in footprints]) if footprints else None
        self.count = 0

    def block(self, geom):
        self.blocked.append(prep(geom))

    def ok(self, x, y):
        p = Point(x, y)
        if not self.land.contains(p) or self.roads.contains(p):
            return False
        if self.fp_tree is not None and self.fp_tree.query(p, predicate="intersects").size:
            return False
        return not any(b.contains(p) for b in self.blocked)

    def plant(self, x, y, z, kind):
        if self.ok(x, y):
            tree(self.W.get("Vegetation", x, y), kind, x, y, z, self.rng)
            self.count += 1
            return True
        return False

    def scatter(self, geom, spacing, fill, z, kinds, weights=None):
        rng = self.rng
        minx, miny, maxx, maxy = geom.bounds
        pg = prep(geom)
        for x in np.arange(minx, maxx, spacing):
            for y in np.arange(miny, maxy, spacing):
                if rng.random() > fill:
                    continue
                px, py = x + rng.uniform(-spacing * .4, spacing * .4), y + rng.uniform(-spacing * .4, spacing * .4)
                if pg.contains(Point(px, py)):
                    k = kinds[int(rng.choice(len(kinds), p=weights))] if weights else pick(rng, kinds)
                    self.plant(px, py, z, k)

    def along(self, line, step, offset, z, kinds, jitter=2.0):
        rng = self.rng
        for seg in getattr(line, "geoms", [line]):
            for d in np.arange(step / 2, seg.length, step):
                p = seg.interpolate(d)
                q = seg.interpolate(min(d + 1, seg.length))
                tx, ty = q.x - p.x, q.y - p.y
                tl = math.hypot(tx, ty) or 1
                for s in ((1, -1) if offset else (0,)):
                    x = p.x - ty / tl * offset * s + rng.uniform(-jitter, jitter) * 0.3
                    y = p.y + tx / tl * offset * s + rng.uniform(-jitter, jitter) * 0.3
                    self.plant(x, y, BLOCK_Z if offset else z, pick(rng, kinds))


def vegetation(W, plan, footprints, rng, extra_blocked=()):
    P = Planter(W, plan, footprints, rng)
    for g in extra_blocked:
        P.block(g)
    beachy = ("beach_north", "beach_mid", "beach_south", "palm")
    # street trees on avenues/drives and every other street
    for l, w, kind in plan.road_lines:
        if l.is_empty:
            continue
        c = l.centroid
        d = plan.district_at(c.x, c.y) or ""
        kinds = ["palm", "palm", "broadleaf"] if d in beachy or kind == "drive" else ["broadleaf", "broadleaf", "palm"]
        if kind in ("avenue", "drive"):
            P.along(l, 16, w / 2 + 2.2, BLOCK_Z, kinds)
        elif kind == "street" and rng.random() < 0.5:
            P.along(l, 22, w / 2 + 2.2, BLOCK_Z, kinds)
    # parks
    for a in plan.park_areas:
        P.scatter(a, 11, 0.75, BLOCK_Z, ["broadleaf", "palm", "conifer", "bush"], [0.45, 0.3, 0.1, 0.15])
    # yards in the suburbs and on the palm isle
    for blk in plan.blocks:
        if blk["district"] in ("suburb", "palm", "midtown") and not blk["park"]:
            P.scatter(blk["poly"].buffer(-4), 13, 0.45, BLOCK_Z, ["broadleaf", "palm", "bush"], [0.5, 0.3, 0.2])
        elif blk["district"] in beachy and not blk["park"]:
            P.scatter(blk["poly"].buffer(-4), 15, 0.3, BLOCK_Z, ["palm", "bush"], [0.7, 0.3])
    # waterfront palms on the strip between the ring drive and the seawall
    for isl in ("mainland_n", "mainland_s", "barrier", "palm", "golf", "estate"):
        g = plan.islands[isl]
        for p in polys(g.buffer(-6)):
            P.along(LineString(p.exterior.coords), 15, 0, LAND_Z, ["palm", "palm", "palm", "bush"])
    # beach: sparse palms at the back of the sand
    P.scatter(plan.beach.intersection(sbox(1100, -3000, 1150, 3000)), 14, 0.6, LAND_Z, ["palm"])
    return P
