"""Low-poly vegetation meshes: palms, broadleaf trees, bushes."""
import math
from .mesh import tube, blob, MATS


def _two_sided(mb, pts, uvs, mat):
    mb.face(pts, uvs, mat)
    mb.face(pts[::-1], uvs[::-1], mat)


def palm(mb, x, y, z, h, rng):
    lean = rng.uniform(0.0, 0.18) * h
    la = rng.uniform(0, 2 * math.pi)
    path, radii = [], []
    for i in range(6):
        t = i / 5
        path.append((x + math.cos(la) * lean * t * t, y + math.sin(la) * lean * t * t, z - 0.3 + h * t))
        radii.append(0.36 - 0.14 * t)
    tube(mb, path, radii, "palm_trunk", n=5)
    top = path[-1]
    fronds = rng.integers(8, 11)
    L = h * rng.uniform(0.32, 0.42)
    _, tv = MATS["palm_leaf"]["tile"]
    for k in range(fronds):
        a = 2 * math.pi * k / fronds + rng.uniform(-0.25, 0.25)
        lift = rng.uniform(0.25, 0.6)
        ca, sa = math.cos(a), math.sin(a)
        segs = 5
        prev = None
        for s in range(segs + 1):
            t = s / segs
            cx = top[0] + ca * L * t
            cy = top[1] + sa * L * t
            cz = top[2] + L * (lift * t - 0.95 * t * t)
            w = 1.6 * math.sin(math.pi * min(0.12 + t, 1.0)) + 0.1
            lx, ly = -sa * w / 2, ca * w / 2
            fold = 0.25 * w
            row = [(cx - lx, cy - ly, cz - fold), (cx, cy, cz), (cx + lx, cy + ly, cz - fold)]
            if prev:
                v0, v1 = (t - 1 / segs) * L / tv, t * L / tv
                for j in range(2):
                    pts = [prev[j], prev[j + 1], row[j + 1], row[j]]
                    uvs = [(j * 0.5, v0), ((j + 1) * 0.5, v0), ((j + 1) * 0.5, v1), (j * 0.5, v1)]
                    _two_sided(mb, pts, uvs, "palm_leaf")
            prev = row
    # crown knob
    blob(mb, top[0], top[1], top[2], 0.7, 0.7, 0.6, "palm_trunk", rng, seg=5, rings=3)


def broadleaf(mb, x, y, z, h, rng):
    th = h * 0.45
    tube(mb, [(x, y, z - 0.3), (x + rng.uniform(-.4, .4), y + rng.uniform(-.4, .4), z + th)],
         [0.4, 0.25], "bark", n=5)
    r = h * rng.uniform(0.28, 0.36)
    for _ in range(rng.integers(2, 4)):
        ox, oy = rng.uniform(-r * .4, r * .4), rng.uniform(-r * .4, r * .4)
        blob(mb, x + ox, y + oy, z + th + r * rng.uniform(0.5, 0.9),
             r * rng.uniform(0.8, 1.1), r * rng.uniform(0.8, 1.1), r * rng.uniform(0.75, 0.95),
             "tree_leaf", rng)


def conifer(mb, x, y, z, h, rng):
    """Slender columnar tree, adds variety to parks and estates."""
    tube(mb, [(x, y, z - 0.3), (x, y, z + h * 0.3)], [0.3, 0.22], "bark", n=5)
    blob(mb, x, y, z + h * 0.62, h * 0.17, h * 0.17, h * 0.4, "tree_leaf", rng, seg=6, rings=4)


def bush(mb, x, y, z, s, rng):
    blob(mb, x, y, z + s * 0.35, s, s * rng.uniform(0.8, 1.2), s * 0.7, "tree_leaf", rng, seg=6, rings=3)


def tree(mb, kind, x, y, z, rng):
    if kind == "palm":
        palm(mb, x, y, z, rng.uniform(8, 15), rng)
    elif kind == "conifer":
        conifer(mb, x, y, z, rng.uniform(9, 14), rng)
    elif kind == "bush":
        bush(mb, x, y, z, rng.uniform(1.0, 2.2), rng)
    else:
        broadleaf(mb, x, y, z, rng.uniform(7, 13), rng)
