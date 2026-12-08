"""Set pieces: airport, port, stadium, supertall, golf island, estate, marina, lighthouse, beach."""
import math
import numpy as np
from shapely.geometry import Point, LineString, Polygon, box as sbox
from shapely.ops import unary_union

from .mesh import (polys, flat, walls, prism, box, strip, rect, circle, ellipse, frustum,
                   tube, blob, resample)
from .materials import MATS, CONTAINERS
from .plan import LAND_Z, ROAD_Z, BLOCK_Z
from . import buildings as B
from .city import pick, chunked_flat


def _two(mb, pts, uvs, mat):
    mb.face(pts, uvs, mat)
    mb.face(pts[::-1], uvs[::-1], mat)


# ------------------------------------------------------------- vehicles --
def airliner(mb, x, y, z, heading, s=1.0, livery="paint_teal"):
    c, sn = math.cos(heading), math.sin(heading)
    P = lambda lx, ly, lz: (x + (lx * c - ly * sn) * s, y + (lx * sn + ly * c) * s, z + lz * s)
    # fuselage along local +x (nose)
    xs = [-19, -17, -12, 10, 15, 17.5, 19]
    rs = [0.3, 1.2, 2.0, 2.0, 1.8, 1.1, 0.25]
    zs = [3.6, 3.2, 3.0, 3.0, 3.0, 2.9, 2.8]
    tube(mb, [P(a, 0, b) for a, b in zip(xs, zs)], [r * s for r in rs], "paint_white", n=10, cap="paint_white")
    # cheat line
    tube(mb, [P(a, 0, b - 0.15) for a, b in zip(xs[2:5], zs[2:5])], [2.03 * s] * 3, livery, n=10)

    def wing(pts, zz, th=0.35):
        poly = Polygon([P(a, b, 0)[:2] for a, b in pts])
        prism(mb, poly, z + zz * s, z + (zz + th) * s, "paint_white", "paint_white", bottom_mat="paint_white")
    wing([(2, 1.5), (-6, 17), (-9, 17), (-5, 1.5)], 2.0)
    wing([(2, -1.5), (-5, -1.5), (-9, -17), (-6, -17)], 2.0)
    wing([(-15, 1), (-19, 6.5), (-20.5, 6.5), (-19, 1)], 3.4, 0.25)
    wing([(-15, -1), (-19, -1), (-20.5, -6.5), (-19, -6.5)], 3.4, 0.25)
    fin = [P(-14, 0, 4.5), P(-19.5, 0, 4.5), P(-21, 0, 11), P(-18.5, 0, 11)]
    _two(mb, fin, [(0, 0), (1, 0), (1, 1), (0, 1)], livery)
    for side in (-1, 1):
        tube(mb, [P(-1, side * 7, 1.3), P(3.5, side * 7, 1.3)], [1.0 * s, 1.1 * s], "metal_grey", n=8, cap="paint_dark")
    for gx, gy in ((12, 0), (-4, 2.5), (-4, -2.5)):   # gear
        tube(mb, [P(gx, gy, 0), P(gx, gy, 2.0)], [0.25 * s, 0.25 * s], "paint_dark", n=4)


def boat(mb, x, y, ang, L, rng, kind="motor"):
    c, s = math.cos(ang), math.sin(ang)
    hull = Polygon([(x + (a * c - b * s), y + (a * s + b * c)) for a, b in
                    ((L / 2, 0), (L * 0.25, L * 0.17), (-L / 2, L * 0.15), (-L / 2, -L * 0.15), (L * 0.25, -L * 0.17))])
    prism(mb, hull, -0.4, 0.9, "paint_white", "planks")
    col = pick(rng, ["paint_blue", "paint_teal", "paint_red", "paint_white"])
    walls(mb, hull, -0.4, 0.2, col)
    cab = rect(x - c * L * 0.08, y - s * L * 0.08, L * 0.35, L * 0.2, ang)
    prism(mb, cab, 0.9, 0.9 + L * 0.12, "paint_white", "paint_white")
    if kind == "sail":
        tube(mb, [(x + c * L * 0.1, y + s * L * 0.1, 0.9), (x + c * L * 0.1, y + s * L * 0.1, 0.9 + L * 1.1)],
             [0.12, 0.08], "metal_grey", n=4)


# -------------------------------------------------------------- airport --
def airport(W, plan, rng):
    mb = W.get("Landmarks", -900, -1300)
    mbr = W.get("Roads", -900, -1500)
    z = LAND_Z + 0.03
    runways = [((-1600, -1590), (-300, -1590), 45), ((-1550, -1440), (-400, -1440), 40)]
    taxi = [((-1500, -1335), (-350, -1335), 22)] + [((x, -1590), (x, -1240), 20) for x in (-1450, -1000, -550)]
    apron = sbox(-1320, -1300, -380, -1110)
    chunked_flat(W, "Roads", apron, z - 0.01, "concrete")
    paved = unary_union([LineString([a, b]).buffer(w / 2, cap_style="flat") for a, b, w in runways + taxi])
    flat(mbr, paved, z + 0.005, "asphalt")
    for (a, b, w) in runways:
        L = b[0] - a[0]
        for xx in np.arange(a[0] + 80, b[0] - 80, 50):        # centre dashes
            flat(mbr, sbox(xx, a[1] - 0.5, xx + 25, a[1] + 0.5), z + 0.02, "marking_white")
        for edge in (-1, 1):                                    # edge lines
            flat(mbr, sbox(a[0], a[1] + edge * (w / 2 - 1.5) - 0.4, b[0], a[1] + edge * (w / 2 - 1.5) + 0.4),
                 z + 0.02, "marking_white")
        for x0, sgn in ((a[0] + 8, 1), (b[0] - 8, -1)):         # threshold piano keys
            for k in range(-w // 2 + 4, w // 2 - 3, 4):
                flat(mbr, sbox(min(x0, x0 + sgn * 30), a[1] + k - 0.9, max(x0, x0 + sgn * 30), a[1] + k + 0.9),
                     z + 0.02, "marking_white")
    for (a, b, w) in taxi:
        flat(mbr, LineString([a, b]).buffer(0.25, cap_style="flat"), z + 0.02, "marking_yellow")

    # wave-roofed terminal: three swooping shells over a glass box
    x0, x1, y0, y1 = -1060, -640, -1230, -1150
    zr = lambda x: 13 + 9 * abs(math.sin(math.pi * (x - x0) / ((x1 - x0) / 3)))
    xs = np.linspace(x0, x1, 61)
    ys = np.linspace(y0 - 6, y1 + 6, 9)
    yc, hy = (y0 + y1) / 2, (y1 - y0) / 2 + 6
    Z = lambda x, y: LAND_Z + zr(x) * (0.55 + 0.45 * math.cos(math.pi / 2 * (y - yc) / hy))
    tw, th = MATS["roof_metal"]["tile"]
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            q = [(xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])]
            pts = [(a, b, Z(a, b)) for a, b in q]
            uvs = [(a / tw, b / th) for a, b in q]
            mb.face(pts, uvs, "roof_metal")
            mb.face(pts[::-1], uvs[::-1], "paint_white")
    prism(mb, sbox(x0 + 4, y0, x1 - 4, y1), LAND_Z, LAND_Z + 10, "facade_glass_blue", "roof_concrete", vref=LAND_Z)
    # jet bridges + parked aircraft
    for k, gx in enumerate(np.linspace(x0 + 40, x1 - 40, 6)):
        box(mb, gx, y0 - 16, LAND_Z + 4, 4, 32, 3.2, "paint_white")
        box(mb, gx, y0 - 30, LAND_Z, 1.2, 1.2, 4, "metal_grey")
        if k % 2 == 0 or rng.random() < 0.5:
            airliner(mb, gx + 2, y0 - 58, LAND_Z, -math.pi / 2, 1.0, pick(rng, ["paint_teal", "paint_red", "paint_blue"]))
    airliner(mb, -820, -1335, LAND_Z, 0.0, 1.0, "paint_red")              # taxiing
    airliner(mb, -1350, -1590, LAND_Z, 0.0, 1.05, "paint_blue")           # lining up
    airliner(mb, -380, -1255, LAND_Z, math.pi * 0.8, 0.7, "paint_yellow")   # regional jet
    # control tower
    tx, ty = -470, -1185
    frustum(mb, tx, ty, LAND_Z, LAND_Z + 46, 4.5, 3.5, "paint_white", 12, vref=LAND_Z)
    box(mb, tx, ty, LAND_Z, 18, 12, 6, "facade_midrise_grey", "roof_concrete")
    frustum(mb, tx, ty, LAND_Z + 46, LAND_Z + 47.5, 6, 7.5, "paint_white", 12, top="paint_white")
    frustum(mb, tx, ty, LAND_Z + 47.5, LAND_Z + 52, 7.0, 8.0, "glass_dark", 12)
    frustum(mb, tx, ty, LAND_Z + 52, LAND_Z + 54, 8.5, 7.5, "paint_red", 12, top="paint_red")
    frustum(mb, tx, ty, LAND_Z + 54, LAND_Z + 57, 3, 2.5, "paint_red", 8, top="paint_red")
    tube(mb, [(tx, ty, LAND_Z + 57), (tx, ty, LAND_Z + 66)], [0.3, 0.1], "metal_grey", n=4)
    # hangars (barrel vaults)
    for k in range(4):
        hx, hy, hw, hd = -1620 + k * 70, -1210, 58, 80
        n = 10
        for i in range(n):
            a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
            p0 = (hx + hw / 2 * math.cos(a0), LAND_Z + 4 + 16 * math.sin(a0))
            p1 = (hx + hw / 2 * math.cos(a1), LAND_Z + 4 + 16 * math.sin(a1))
            q = [(p1[0], hy - hd / 2, p1[1]), (p0[0], hy - hd / 2, p0[1]), (p0[0], hy + hd / 2, p0[1]), (p1[0], hy + hd / 2, p1[1])]
            mb.face(q, [(p1[0] / 8, -hd / 16), (p0[0] / 8, -hd / 16), (p0[0] / 8, hd / 16), (p1[0] / 8, hd / 16)], "roof_metal")
        prism(mb, sbox(hx - hw / 2, hy - hd / 2, hx + hw / 2, hy + hd / 2), LAND_Z, LAND_Z + 4, "facade_warehouse", None)
        for end, sgn in ((hy - hd / 2, -1), (hy + hd / 2, 1)):
            pts = [(hx + hw / 2 * math.cos(math.pi * i / n), end, LAND_Z + 4 + 16 * math.sin(math.pi * i / n)) for i in range(n + 1)]
            if sgn > 0:
                pts = pts[::-1]
            mb.face(pts, [((p[0] - hx) / hw + 0.5, (p[2] - LAND_Z) / 20) for p in pts], "facade_warehouse")
    # fuel farm + helipad
    for k in range(3):
        frustum(mb, -1620 + k * 32, -1070, LAND_Z, LAND_Z + 12, 12, 12, "paint_white", 16, top="metal_grey")
    flat(mb, circle(-260, -1150, 16, 24), LAND_Z + 0.04, "concrete")
    flat(mb, circle(-260, -1150, 14, 24).difference(circle(-260, -1150, 13, 24)), LAND_Z + 0.06, "marking_yellow")
    for g in (sbox(-266, -1157, -263, -1143), sbox(-257, -1157, -254, -1143), sbox(-263, -1151.5, -257, -1148.5)):
        flat(mb, g, LAND_Z + 0.06, "marking_white")
    return [apron.buffer(10), sbox(-1660, -1260, -1360, -1050)] + \
        [LineString([a, b]).buffer(w / 2 + 25) for a, b, w in runways + taxi]


# ----------------------------------------------------------------- port --
def crane(mb, x, y, ang, rng):
    c, s = math.cos(ang), math.sin(ang)
    T = lambda a, b: (x + a * c - b * s, y + a * s + b * c)
    col = pick(rng, ["paint_red", "paint_blue"])
    for a in (-8, 8):
        for b in (-6, 6):
            px, py = T(a, b)
            box(mb, px, py, LAND_Z, 1.6, 1.6, 38, col, ang=ang)
    for a in (-8, 8):
        px, py = T(a, 0)
        box(mb, px, py, LAND_Z + 36, 2, 14, 2, col, ang=ang)
    # boom out over the water (local +x) and back-reach
    px, py = T(10, 0)
    box(mb, px, py, LAND_Z + 40, 80, 3, 3, col, ang=ang)
    px, py = T(0, 0)
    box(mb, px, py, LAND_Z + 43, 8, 6, 6, "paint_white", ang=ang)
    tube(mb, [(*T(-8, 0), LAND_Z + 43), (*T(0, 0), LAND_Z + 58), (*T(45, 0), LAND_Z + 43)], [0.4, 0.4, 0.4], col, n=4)


def containers(mb, x0, y0, cols, rows, rng, ang=0.0, max_stack=4):
    c, s = math.cos(ang), math.sin(ang)
    for i in range(cols):
        for j in range(rows):
            n = int(rng.integers(0, max_stack + 1))
            for k in range(n):
                a, b = i * 13.0, j * 2.9
                box(mb, x0 + a * c - b * s, y0 + a * s + b * c, LAND_Z + k * 2.6, 12.2, 2.45, 2.55,
                    pick(rng, CONTAINERS), ang=ang)


def ship(mb, x, y, ang, L, rng):
    c, s = math.cos(ang), math.sin(ang)
    T = lambda a, b: (x + a * c - b * s, y + a * s + b * c)
    B_ = L * 0.15
    hull = Polygon([T(a, b) for a, b in ((L / 2, 0), (L * 0.38, B_ / 2), (-L / 2, B_ / 2),
                                          (-L / 2, -B_ / 2), (L * 0.38, -B_ / 2))])
    walls(mb, hull, -5, 7, "paint_blue")
    walls(mb, hull, 7, 10, "paint_white")
    flat(mb, hull, 10, "paint_red")
    # superstructure aft
    hx, hy = T(-L * 0.38, 0)
    box(mb, hx, hy, 10, B_ * 0.35, B_ * 0.9, 18, "facade_midrise", "paint_white", ang=ang)
    box(mb, hx, hy, 28, B_ * 0.4, B_ * 1.1, 1.2, "paint_white", ang=ang)
    fx, fy = T(-L * 0.45, 0)
    box(mb, fx, fy, 28, 5, 4, 7, "paint_red", ang=ang)
    # container bays
    for a in np.arange(-L * 0.28, L * 0.32, 13.5):
        for b in np.arange(-B_ / 2 + 2.5, B_ / 2 - 1.5, 2.6):
            for k in range(int(rng.integers(1, 5))):
                px, py = T(a, b)
                box(mb, px, py, 10 + k * 2.6, 12.2, 2.45, 2.55, pick(rng, CONTAINERS), ang=ang)


def port(W, plan, rng):
    mb = W.get("Landmarks", -1200, 1450)
    for k, x in enumerate(np.arange(-1650, -800, 115)):
        fp = sbox(x, 1340, x + 95, 1390 + (k % 2) * 25)
        B.warehouse(mb, fp, rng)
    containers(mb, -1640, 1450, 22, 6, rng)
    for pier in plan.port_piers:
        minx, miny, maxx, maxy = pier.bounds
        containers(mb, minx + 25, miny + 40, 4, 6, rng, ang=math.pi / 2, max_stack=3)
        for yy in (miny + 90, miny + 200):
            crane(mb, maxx - 8, yy, 0.0, rng)
    ship(W.get("Landmarks", -1060, 1700), plan.port_piers[1].bounds[2] + 25, 1710, math.pi / 2, 210, rng)
    ship(W.get("Landmarks", -800, 1700), plan.port_piers[2].bounds[2] + 25, 1690, math.pi / 2, 170, rng)
    return [plan.districts["port"]]


# -------------------------------------------------------------- stadium --
def stadium(W, plan):
    cx, cy = -95, 560
    mb = W.get("Landmarks", cx, cy)
    n = 48
    R = lambda k, sx, sy: (cx + sx * math.cos(2 * math.pi * k / n), cy + sy * math.sin(2 * math.pi * k / n))
    def ring(sx, sy):
        return [R(k, sx, sy) for k in range(n)]
    def band(r0, z0, r1, z1, mat, flip=False):
        a, b = ring(*r0), ring(*r1)
        tw, th = MATS[mat]["tile"]
        u = 0.0
        for k in range(n):
            k1 = (k + 1) % n
            seg = math.dist(a[k], a[k1])
            pts = [(*a[k], z0), (*a[k1], z0), (*b[k1], z1), (*b[k], z1)]
            uvs = [(u / tw, z0 / th), ((u + seg) / tw, z0 / th), ((u + seg) / tw, z1 / th), (u / tw, z1 / th)]
            if flip:
                pts, uvs = pts[::-1], uvs[::-1]
            mb.face(pts, uvs, mat)
            u += seg
    z0 = LAND_Z
    band((110, 90), z0, (118, 98), z0 + 26, "concrete")                        # outer wall, leaning out
    band((118, 98), z0 + 26, (125, 104), z0 + 30, "paint_white")              # fascia
    band((125, 104), z0 + 30, (96, 76), z0 + 30, "roof_metal")                # roof ring top
    band((96, 76), z0 + 30, (96, 76), z0 + 25, "paint_white", flip=True)      # roof inner lip
    band((96, 76), z0 + 25, (125, 104), z0 + 25, "metal_grey")                # roof underside
    band((100, 80), z0 + 24, (64, 46), z0 + 3, "roof_concrete", flip=True)     # seating bowl
    flat(mb, ellipse(cx, cy, 64, 46, n), z0 + 3, "pitch")
    flat(mb, ellipse(cx, cy, 52, 34, n).difference(ellipse(cx, cy, 51.5, 33.5, n)), z0 + 3.02, "marking_white")
    flat(mb, sbox(cx - 0.25, cy - 34, cx + 0.25, cy + 34), z0 + 3.02, "marking_white")
    for k in range(0, n, 3):                                                  # buttress fins
        x, y = R(k, 117, 97)
        a = 2 * math.pi * k / n
        box(mb, x, y, z0, 7, 1.6, 30, "paint_white", ang=a)
    return [circle(cx, cy, 150, 40)]


# ------------------------------------------------------------ supertall --
def supertall(W, plan):
    x, y = plan.supertall
    mb = W.get("Landmarks", x, y)
    flat(mb, circle(x, y, 52, 32), BLOCK_Z + 0.02, "sidewalk")
    flat(mb, circle(x + 34, y - 30, 9, 24), BLOCK_Z + 0.05, "pool_water")
    tiers = [(30, 0, 250), (25, 250, 350), (19, 350, 420)]
    for r, a, b in tiers:
        poly = circle(x, y, r, 8, math.pi / 8)
        prism(mb, poly, BLOCK_Z + a - (0.3 if a == 0 else 0), BLOCK_Z + b, "facade_glass_dark", "roof_concrete", vref=BLOCK_Z)
        prism(mb, poly.buffer(0.6, join_style="mitre").difference(poly), BLOCK_Z + b - 0.8, BLOCK_Z + b + 1.2,
              "metal_grey", "metal_grey")
    frustum(mb, x, y, BLOCK_Z + 420, BLOCK_Z + 440, 18, 10, "facade_glass_dark", 8, top="metal_grey")
    tube(mb, [(x, y, BLOCK_Z + 440), (x, y, BLOCK_Z + 495)], [1.4, 0.2], "metal_grey", n=6)
    return [circle(x, y, 55, 24)]


# ----------------------------------------------------------- golf island --
def golf(W, plan, rng):
    isl = plan.islands["golf"]
    mb = W.get("Landmarks", 200, 0)
    play = isl.buffer(-25)
    roadband = sbox(-400, -95, 600, -25)
    fairways, greens = [], []
    starts = [(120, 300), (260, 250), (90, 120), (300, 80), (110, -200), (300, -180), (200, -330)]
    ends = [(250, 120), (160, 30), (210, 270), (180, 200), (290, -300), (120, -320), (100, -140)]
    for s, e in zip(starts, ends):
        line = LineString([s, ((s[0] + e[0]) / 2 + rng.uniform(-30, 30), (s[1] + e[1]) / 2), e])
        fw = line.buffer(17, cap_style="round").intersection(play).difference(roadband)
        if fw.is_empty:
            continue
        fairways.append(fw)
        greens.append(Point(e).buffer(13, 16).intersection(play))
        flat(mb, Point(s).buffer(6, 8).intersection(play), LAND_Z + 0.03, "fairway")
    fw = unary_union(fairways)
    flat(mb, fw, LAND_Z + 0.02, "fairway")
    flat(mb, unary_union(greens), LAND_Z + 0.04, "pitch")
    for g in greens:                      # flag pins + bunkers
        c = g.centroid
        tube(mb, [(c.x, c.y, LAND_Z), (c.x, c.y, LAND_Z + 2.4)], [0.04, 0.04], "paint_white", n=3)
        box(mb, c.x + 0.4, c.y, LAND_Z + 1.8, 0.8, 0.05, 0.5, "paint_red")
        bx, by = c.x + rng.uniform(-18, 18), c.y + rng.uniform(-18, 18)
        bunker = ellipse(bx, by, rng.uniform(5, 9), rng.uniform(3, 6), 12).difference(g)
        flat(mb, bunker.intersection(play), LAND_Z + 0.045, "sand")
    ponds = [ellipse(200, 170, 35, 18, 20), ellipse(160, -260, 28, 22, 20)]
    for p in ponds:
        flat(mb, p.difference(fw.buffer(2)), LAND_Z + 0.05, "water")
    # clubhouse, car park, tennis courts
    B.villa(mb, 60, -125, rng, 0.0, 1.3)
    flat(mb, sbox(20, -50, 120, -30), LAND_Z + 0.03, "asphalt")
    for k in range(2):
        cx = 330 + k * 22
        court = sbox(cx - 9, -140, cx + 9, -104)
        flat(mb, court.buffer(3), LAND_Z + 0.03, "court")
        for g in (court.exterior.buffer(0.15), LineString([(cx - 9, -122), (cx + 9, -122)]).buffer(0.15),
                  LineString([(cx, -134), (cx, -110)]).buffer(0.1)):
            flat(mb, g, LAND_Z + 0.05, "marking_white")
        prism(mb, court.buffer(3.2).difference(court.buffer(3.0)), LAND_Z, LAND_Z + 3, "paint_dark", "paint_dark")
    return [fw.buffer(2), unary_union(greens).buffer(3), sbox(15, -165, 110, -25), sbox(310, -146, 365, -98)] + ponds


# ------------------------------------------------------------ estate isle --
def estate(W, plan, rng):
    cx, cy = 200, -700
    mb = W.get("Landmarks", cx, cy)
    # U-shaped mansion around a courtyard pool
    parts = [(cx, cy + 22, 70, 20), (cx - 30, cy, 18, 40), (cx + 30, cy, 18, 40)]
    for x, y, w, d in parts:
        prism(mb, rect(x, y, w, d), LAND_Z - 0.3, LAND_Z + 10.2, "facade_deco_white", None, vref=LAND_Z)
        B.hip_roof(mb, x, y, w, d, 0.0, LAND_Z + 10.2, min(w, d) * 0.32, "roof_terracotta", 0.8)
    flat(mb, sbox(cx - 21, cy - 18, cx + 21, cy + 11), LAND_Z + 0.04, "sidewalk")
    flat(mb, sbox(cx - 14, cy - 12, cx + 14, cy + 4), LAND_Z + 0.08, "pool_water")
    for k in range(6):                     # colonnade
        box(mb, cx - 18 + k * 7.2, cy + 11.5, LAND_Z, 0.9, 0.9, 6.5, "paint_white")
    # garden terraces + guest villas
    blocked = [sbox(cx - 42, cy - 25, cx + 42, cy + 36)]
    for vx, vy in ((cx - 120, cy - 40), (cx + 110, cy - 90), (cx - 60, cy - 110), (cx + 20, cy + 95)):
        if plan.islands["estate"].buffer(-20).contains(Point(vx, vy)):
            blocked += B.villa(mb, vx, vy, rng, rng.uniform(-0.3, 0.3), 0.9)
    # dock with boats
    dock = sbox(cx - 10, cy - 210, cx + 10, cy - 150)
    prism(mb, dock, 0.4, 1.4, "planks", "planks")
    for k in range(3):
        boat(mb, cx + 18, cy - 200 + k * 20, math.pi / 2, 14, rng)
    flat(mb, LineString([(cx, cy - 25), (cx, cy - 150)]).buffer(3), LAND_Z + 0.03, "sidewalk")
    return blocked + [dock, LineString([(cx, cy - 25), (cx, cy - 150)]).buffer(4)]


# ---------------------------------------------------------------- marina --
def marina(W, plan, rng):
    bi = plan.islands["barrier"]
    mb = W.get("Landmarks", 600, -1000)
    for y in (-1110, -1040, -970, -900):
        hit = LineString([(400, y), (900, y)]).intersection(bi)
        x0 = hit.bounds[0] - 2 if not hit.is_empty else 650
        main = sbox(x0 - 160, y - 2.5, x0 + 4, y + 2.5)
        prism(mb, main, 0.5, 1.4, "planks", "planks")
        for xx in np.arange(x0 - 150, x0 - 10, 16):
            for s in (-1, 1):
                prism(mb, sbox(xx - 1, y + s * 2.5, xx + 1, y + s * 18), 0.5, 1.3, "planks", "planks")
                if rng.random() < 0.7:
                    boat(mb, xx + 7, y + s * 11, math.pi / 2 * s, rng.uniform(9, 14), rng,
                         "sail" if rng.random() < 0.4 else "motor")
            for s in (-1, 1):
                box(mb, xx, y + s * 2.6, -2, 0.5, 0.5, 4, "planks")
    # marina pavilion on the reserved plaza
    flat(mb, plan.reserved[1], BLOCK_Z + 0.02, "sidewalk")
    prism(mb, sbox(800, -1060, 1060, -1030), BLOCK_Z - 0.3, BLOCK_Z + 9, "facade_glass_green", "roof_concrete", vref=BLOCK_Z)
    B.parapet(mb, sbox(800, -1060, 1060, -1030), BLOCK_Z + 9, "paint_white", 1.0)
    for k in range(5):
        box(mb, 830 + k * 50, -1068, BLOCK_Z, 8, 8, 0.6, "sidewalk")
        flat(mb, circle(830 + k * 50, -1068, 3.5, 12), BLOCK_Z + 0.65, "grass")
    return [sbox(795, -1075, 1065, -1025)]


# ------------------------------------------------------- beach & coast --
def beach(W, plan, rng):
    mb = W.get("Landmarks", 1180, 0)
    blocked = []
    for y in np.arange(-1250, 1550, 260):
        x = 1200
        if not plan.beach.contains(Point(x, y)):
            continue
        col = pick(rng, ["paint_pink", "paint_teal", "paint_yellow", "paint_blue"])
        for dx in (-1.5, 1.5):
            for dy in (-1.5, 1.5):
                box(mb, x + dx, y + dy, LAND_Z, 0.3, 0.3, 2.5, "paint_white")
        box(mb, x, y, LAND_Z + 2.5, 4, 4, 0.3, "planks")
        box(mb, x, y, LAND_Z + 2.8, 3.4, 3.4, 2.4, col)
        B.hip_roof(mb, x, y, 3.4, 3.4, 0.0, LAND_Z + 5.2, 1.0, "roof_slate", 0.4)
        blocked.append(Point(x, y).buffer(5))
        # a few umbrellas
        for _ in range(6):
            ux, uy = x + rng.uniform(-30, 40), y + rng.uniform(-80, 80)
            if plan.beach.buffer(-8).contains(Point(ux, uy)):
                tube(mb, [(ux, uy, LAND_Z), (ux, uy, LAND_Z + 2.4)], [0.05, 0.05], "metal_grey", n=3)
                frustum(mb, ux, uy, LAND_Z + 2.0, LAND_Z + 2.6, 1.6, 0.1, pick(rng, ["paint_red", "paint_teal", "paint_yellow", "paint_white"]), 8)
    # lighthouse on the south tip
    bi = plan.islands["barrier"]
    lx, ly = 975, -1545
    p = Point(lx, ly)
    if not bi.buffer(-12).contains(p):
        q = bi.buffer(-15).boundary.interpolate(bi.buffer(-15).boundary.project(p))
        lx, ly = q.x, q.y
    for k in range(6):
        z0 = LAND_Z + k * 6
        frustum(W.get("Landmarks", lx, ly), lx, ly, z0, z0 + 6, 4.2 - k * 0.3, 3.9 - k * 0.3,
                "paint_red" if k % 2 else "paint_white", 14)
    mbl = W.get("Landmarks", lx, ly)
    frustum(mbl, lx, ly, LAND_Z + 36, LAND_Z + 37, 3.6, 3.6, "paint_dark", 14, top="paint_dark")
    frustum(mbl, lx, ly, LAND_Z + 37, LAND_Z + 40, 2.2, 2.2, "lamp", 10)
    frustum(mbl, lx, ly, LAND_Z + 40, LAND_Z + 42.5, 2.6, 0.3, "paint_red", 10)
    box(mbl, lx + 8, ly, LAND_Z, 9, 7, 4, "facade_house", "roof_slate")
    blocked.append(Point(lx, ly).buffer(14))
    return blocked
