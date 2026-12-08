"""Procedural, seamlessly tiling textures painted with numpy + Pillow.

Every texture here is generated from code: no external images,
so the output has no third-party copyright attached.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .materials import MATS

S = 512  # default texture size


# ---------------------------------------------------------------- helpers --
def noise(size, cells, seed, octaves=4, persistence=0.5):
    """Tileable value noise in [0,1]."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    amp, tot, c = 1.0, 0.0, cells
    for _ in range(octaves):
        if c > size:
            break
        g = rng.random((c, c)).astype(np.float32)
        t = np.tile(g, (3, 3))
        im = Image.fromarray((t * 255).astype(np.uint8)).resize(
            (size * 3, size * 3), Image.BICUBIC)
        a = np.asarray(im, np.float32)[size:2 * size, size:2 * size] / 255.0
        out += a * amp
        tot += amp
        amp *= persistence
        c *= 2
    return out / tot


def rgb(c):
    return np.array(c, np.float32).reshape(1, 1, 3)


def fill(color, size=S):
    return np.ones((size, size, 3), np.float32) * rgb(color)


def vary(img, seed, amount=0.12, cells=8):
    n = noise(img.shape[0], cells, seed)
    return img * (1.0 - amount + 2 * amount * n[..., None])


def grime(img, seed, amount=0.25):
    """Dirty streaks running down, as on weathered concrete."""
    size = img.shape[0]
    n = noise(size, 16, seed, octaves=5)
    streak = np.asarray(Image.fromarray((n * 255).astype(np.uint8)).resize(
        (size // 16, size)).resize((size, size), Image.BILINEAR), np.float32) / 255
    g = 1.0 - amount * np.clip((streak - 0.45) * 2.5, 0, 1)
    return img * g[..., None]


def to_img(arr):
    return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8))


def draw_rects(arr, rects, color, jitter=0.0, rng=None):
    """rects: list of (x0,y0,x1,y1) in pixels."""
    for (x0, y0, x1, y1) in rects:
        c = np.array(color, np.float32)
        if jitter and rng is not None:
            c = np.clip(c * (1 + rng.uniform(-jitter, jitter)), 0, 1)
        arr[int(y0):int(y1), int(x0):int(x1)] = c
    return arr


def glass_panel(arr, x0, y0, x1, y1, base, rng, reflect=0.25, curtains=0.18):
    """Window glass with a vertical reflection gradient and random tint."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    h = max(1, y1 - y0)
    grad = np.linspace(1.0 + reflect, 1.0 - reflect * 0.6, h, dtype=np.float32)[:, None, None]
    tint = 1.0 + rng.uniform(-0.12, 0.12)
    c = np.array(base, np.float32).reshape(1, 1, 3) * tint
    if rng.random() < curtains:  # curtains / blinds
        c = c * 0.6 + np.array([0.75, 0.72, 0.65]).reshape(1, 1, 3) * 0.4
    arr[y0:y1, x0:x1] = np.clip(c * grad, 0, 1)


# --------------------------------------------------------------- facades --
def facade_punched(wall, glass, bays, floors, seed, win=(0.55, 0.52), frame=(0.3, 0.3, 0.32),
                   sill=True, grime_amt=0.1, size=S):
    rng = np.random.default_rng(seed)
    a = vary(fill(wall, size), seed, 0.06, 16)
    cw, ch = size / bays, size / floors
    for f in range(floors):
        for b in range(bays):
            ww, wh = cw * win[0], ch * win[1]
            x0 = b * cw + (cw - ww) / 2
            y0 = f * ch + ch * 0.18
            draw_rects(a, [(x0 - 3, y0 - 3, x0 + ww + 3, y0 + wh + 3)], frame)
            glass_panel(a, x0, y0, x0 + ww, y0 + wh, glass, rng)
            # mullion
            draw_rects(a, [(x0 + ww / 2 - 1.5, y0, x0 + ww / 2 + 1.5, y0 + wh)], frame)
            if sill:
                draw_rects(a, [(x0 - 5, y0 + wh + 3, x0 + ww + 5, y0 + wh + 8)],
                           np.array(wall) * 0.82)
    return grime(a, seed + 1, grime_amt)


def facade_ribbon(wall, glass, floors, seed, band=0.45, size=S):
    """Horizontal strips of glass: classic 70s office tower."""
    rng = np.random.default_rng(seed)
    a = vary(fill(wall, size), seed, 0.05, 16)
    ch = size / floors
    for f in range(floors):
        y0 = f * ch + ch * (1 - band) * 0.5
        y1 = y0 + ch * band
        glass_panel(a, 0, y0, size, y1, glass, rng, 0.35)
        for x in range(0, size, size // 16):
            draw_rects(a, [(x, y0, x + 2, y1)], np.array(glass) * 0.5)
    return grime(a, seed + 2, 0.12)


def facade_curtain(glass, mullion, seed, cols=8, rows=8, size=S, curtains=0.18):
    rng = np.random.default_rng(seed)
    a = np.zeros((size, size, 3), np.float32)
    cw, ch = size / cols, size / rows
    for r in range(rows):
        for c in range(cols):
            glass_panel(a, c * cw, r * ch, (c + 1) * cw, (r + 1) * ch, glass, rng, 0.2, curtains)
    for c in range(cols + 1):
        draw_rects(a, [(c * cw - 2, 0, c * cw + 2, size)], mullion)
    for r in range(rows + 1):
        draw_rects(a, [(0, r * ch - 3, size, r * ch + 3)], mullion)
    return a


def facade_balcony(wall, accent, glass, bays, floors, seed, size=S):
    """Condo: recessed windows, balcony slabs and railings."""
    rng = np.random.default_rng(seed)
    a = vary(fill(wall, size), seed, 0.05, 16)
    cw, ch = size / bays, size / floors
    for f in range(floors):
        for b in range(bays):
            x0, y0 = b * cw + cw * 0.1, f * ch + ch * 0.12
            glass_panel(a, x0, y0, x0 + cw * 0.8, y0 + ch * 0.62, glass, rng)
            draw_rects(a, [(x0 + cw * 0.38, y0, x0 + cw * 0.42, y0 + ch * 0.62)], (0.3, 0.3, 0.3))
            # balcony slab + railing
            yb = y0 + ch * 0.62
            draw_rects(a, [(b * cw + 2, yb, (b + 1) * cw - 2, yb + ch * 0.08)], np.array(wall) * 0.85)
            for x in np.arange(b * cw + 4, (b + 1) * cw - 4, 6):
                draw_rects(a, [(x, yb - ch * 0.2, x + 1.5, yb)], (0.35, 0.35, 0.38))
            draw_rects(a, [(b * cw + 3, yb - ch * 0.21, (b + 1) * cw - 3, yb - ch * 0.19)], (0.35, 0.35, 0.38))
        # accent pier between bays
    draw_rects(a, [(size / 2 - 8, 0, size / 2 + 8, size)], accent)
    return grime(a, seed + 3, 0.12)


def facade_deco(wall, trim, glass, seed, size=S):
    """Pastel streamline-moderne: eyebrow ledges over windows, coloured trim bands."""
    rng = np.random.default_rng(seed)
    a = vary(fill(wall, size), seed, 0.05, 16)
    bays, floors = 4, 4
    cw, ch = size / bays, size / floors
    for f in range(floors):
        draw_rects(a, [(0, f * ch + ch * 0.05, size, f * ch + ch * 0.1)], trim)
        for b in range(bays):
            x0, y0 = b * cw + cw * 0.15, f * ch + ch * 0.28
            glass_panel(a, x0, y0, x0 + cw * 0.7, y0 + ch * 0.5, glass, rng)
            draw_rects(a, [(x0 - 4, y0 - 7, x0 + cw * 0.7 + 4, y0 - 2)], np.array(wall) * 0.8)
            for k in range(1, 3):
                xm = x0 + cw * 0.7 * k / 3
                draw_rects(a, [(xm - 1.5, y0, xm + 1.5, y0 + ch * 0.5)], (0.95, 0.95, 0.95))
    return grime(a, seed + 4, 0.08)


def facade_industrial(wall, seed, size=S):
    rng = np.random.default_rng(seed)
    a = vary(fill(wall, size), seed, 0.08, 16)
    for x in range(0, size, 8):           # corrugation
        a[:, x:x + 3] *= 0.86
    for b in range(4):                     # high strip windows
        x0 = b * size / 4 + 20
        y0 = size * 0.12
        glass_panel(a, x0, y0, x0 + size / 4 - 40, y0 + 26, (0.35, 0.42, 0.45), rng)
    draw_rects(a, [(size * 0.3, size * 0.55, size * 0.7, size)], (0.45, 0.47, 0.5))  # roller door
    for y in range(int(size * 0.55), size, 8):
        a[y:y + 2, int(size * 0.3):int(size * 0.7)] *= 0.8
    return grime(a, seed + 5, 0.4)


def facade_brick(seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill((0.58, 0.33, 0.26), size)
    bh, bw = 8, 22
    for r in range(0, size // bh):
        off = (bw // 2) * (r % 2)
        for c in range(-1, size // bw + 1):
            x0 = c * bw + off
            col = np.array([0.58, 0.33, 0.26]) * rng.uniform(0.8, 1.15)
            draw_rects(a, [(max(0, x0 + 1), r * bh + 1, min(size, x0 + bw - 1), r * bh + bh - 1)], col)
    win = facade_punched((0, 0, 0), (0.30, 0.38, 0.45), 4, 4, seed, (0.5, 0.5),
                         frame=(0.85, 0.83, 0.78), grime_amt=0.0, size=size)
    mask = (win.sum(-1) > 0.05)[..., None]
    a = np.where(mask, win, a)
    return grime(a, seed + 6, 0.3)


def facade_house(wall, seed, size=S):
    """2 bays x 1 floor: a window with shutters and a door."""
    rng = np.random.default_rng(seed)
    a = vary(fill(wall, size), seed, 0.06, 8)
    draw_rects(a, [(0, size * 0.92, size, size)], np.array(wall) * 0.7)   # base course
    x0, y0 = size * 0.12, size * 0.25
    draw_rects(a, [(x0 - 40, y0, x0 - 8, y0 + size * 0.45)], (0.25, 0.45, 0.42))
    draw_rects(a, [(x0 + size * 0.3 + 8, y0, x0 + size * 0.3 + 40, y0 + size * 0.45)], (0.25, 0.45, 0.42))
    draw_rects(a, [(x0 - 4, y0 - 4, x0 + size * 0.3 + 4, y0 + size * 0.45 + 4)], (0.95, 0.95, 0.95))
    glass_panel(a, x0, y0, x0 + size * 0.3, y0 + size * 0.45, (0.35, 0.45, 0.55), rng)
    xd = size * 0.66
    draw_rects(a, [(xd - 4, size * 0.3 - 4, xd + size * 0.18 + 4, size * 0.92)], (0.95, 0.95, 0.95))
    draw_rects(a, [(xd, size * 0.3, xd + size * 0.18, size * 0.92)], (0.45, 0.30, 0.20))
    return grime(a, seed + 7, 0.12)


def storefront(seed, size=S):
    rng = np.random.default_rng(seed)
    a = vary(fill((0.85, 0.84, 0.80), size), seed, 0.05)
    cols = [(0.85, 0.25, 0.25), (0.20, 0.55, 0.60), (0.95, 0.75, 0.30), (0.30, 0.35, 0.65)]
    for b in range(3):
        x0 = b * size / 3 + 10
        x1 = (b + 1) * size / 3 - 10
        glass_panel(a, x0, size * 0.42, x1, size * 0.95, (0.30, 0.38, 0.42), rng, 0.4)
        c = cols[rng.integers(len(cols))]
        stripes = np.array(c, np.float32)
        for k in range(int(x0), int(x1), 16):
            draw_rects(a, [(k, size * 0.26, k + 8, size * 0.38)], stripes)
            draw_rects(a, [(k + 8, size * 0.26, k + 16, size * 0.38)], (0.95, 0.95, 0.92))
        draw_rects(a, [(x0, size * 0.08, x1, size * 0.2)], (0.2, 0.2, 0.22))  # sign board
    return grime(a, seed + 8, 0.1)


# ----------------------------------------------------------------- roofs --
def roof_concrete(seed, size=S):
    a = vary(fill((0.62, 0.60, 0.56), size), seed, 0.15, 8)
    n = noise(size, 4, seed + 9, 5)
    stain = np.clip((n - 0.5) * 3, 0, 1)[..., None]
    a = a * (1 - 0.45 * stain) + rgb((0.35, 0.33, 0.28)) * 0.45 * stain * 0.5
    for i in range(0, size, size // 4):                       # expansion joints
        a[i:i + 2, :] *= 0.8
        a[:, i:i + 2] *= 0.8
    return a


def roof_gravel(seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill((0.62, 0.62, 0.60), size)
    speck = rng.random((size, size)).astype(np.float32)
    a *= (0.8 + 0.4 * speck)[..., None]
    return vary(a, seed, 0.1, 8)


def roof_tiles(base, seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill(base, size)
    rows, cols = 16, 16
    rh, cw = size // rows, size // cols
    for r in range(rows):
        off = (cw // 2) * (r % 2)
        for c in range(-1, cols + 1):
            x0 = c * cw + off
            shade = rng.uniform(0.85, 1.1)
            for k in range(cw):
                t = k / cw
                s = shade * (0.75 + 0.35 * np.sin(np.pi * t))
                x = x0 + k
                if 0 <= x < size:
                    a[r * rh:(r + 1) * rh, x] = np.array(base) * s
        a[r * rh + rh - 2:(r + 1) * rh, :] *= 0.6
    return vary(a, seed, 0.08, 8)


def roof_metal(seed, size=S):
    a = fill((0.72, 0.74, 0.76), size)
    for x in range(0, size, 16):
        a[:, x:x + 4] *= 0.8
        a[:, x + 4:x + 6] *= 1.1
    return grime(vary(a, seed, 0.05), seed, 0.2)


# ---------------------------------------------------------------- ground --
def grass(seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill((0.36, 0.54, 0.18), size)
    a = vary(a, seed, 0.18, 4)
    blade = rng.random((size, size)).astype(np.float32)
    a *= (0.88 + 0.24 * blade)[..., None]
    n = noise(size, 8, seed + 1)
    yellow = np.clip((n - 0.6) * 3, 0, 1)[..., None]
    return a * (1 - yellow * 0.3) + rgb((0.62, 0.62, 0.32)) * yellow * 0.3


def asphalt(seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill((0.34, 0.34, 0.35), size)
    a *= (0.85 + 0.3 * rng.random((size, size)).astype(np.float32))[..., None]
    a = vary(a, seed, 0.1, 4)
    im = to_img(a)
    d = ImageDraw.Draw(im)
    for _ in range(6):     # cracks
        x, y = rng.integers(0, size, 2)
        pts = [(int(x), int(y))]
        for _ in range(8):
            x += rng.integers(-20, 21)
            y += rng.integers(-20, 21)
            pts.append((int(x), int(y)))
        d.line(pts, fill=(60, 60, 62), width=1)
    return np.asarray(im, np.float32) / 255


def sidewalk(seed, size=S):
    a = vary(fill((0.74, 0.73, 0.70), size), seed, 0.08, 8)
    step = size // 4
    for i in range(0, size, step):
        a[i:i + 3, :] *= 0.75
        a[:, i:i + 3] *= 0.75
    return a


def concrete(seed, size=S):
    a = vary(fill((0.66, 0.66, 0.64), size), seed, 0.1, 4)
    for i in range(0, size, size // 2):
        a[i:i + 2, :] *= 0.7
        a[:, i:i + 2] *= 0.7
    return grime(a, seed, 0.12)


def sand(seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill((0.84, 0.76, 0.58), size)
    a *= (0.92 + 0.16 * rng.random((size, size)).astype(np.float32))[..., None]
    return vary(a, seed, 0.06, 4)


def seawall(seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill((0.60, 0.60, 0.57), size)
    bh, bw = size // 6, size // 3
    for r in range(6):
        off = (bw // 2) * (r % 2)
        for c in range(-1, 4):
            col = np.array([0.60, 0.60, 0.57]) * rng.uniform(0.85, 1.1)
            draw_rects(a, [(max(0, c * bw + off + 2), r * bh + 2, min(size, c * bw + off + bw - 2), r * bh + bh - 2)], col)
    # algae line at the waterline (bottom of the V range)
    y = np.linspace(0, 1, size)[:, None, None]
    algae = np.clip((y - 0.62) * 4, 0, 1)
    a = a * (1 - algae * 0.55) + rgb((0.20, 0.28, 0.18)) * algae * 0.55
    return grime(a, seed, 0.25)


def water(seed, size=S):
    a = fill((0.13, 0.34, 0.52), size)
    n1 = noise(size, 16, seed, 4, 0.6)
    n2 = noise(size, 4, seed + 1, 3)
    ridges = np.abs(np.sin((n1 * 6 + n2 * 2) * np.pi))
    a *= (0.85 + 0.3 * ridges)[..., None]
    foam = np.clip((ridges - 0.96) * 20, 0, 1)[..., None]
    return a * (1 - foam * 0.3) + foam * 0.3 * rgb((0.75, 0.82, 0.88))


def stripes(base, seed, n=8, size=S):
    a = vary(fill(base, size), seed, 0.08, 8)
    w = size // n
    for i in range(0, n, 2):
        a[:, i * w:(i + 1) * w] *= 1.1
    return a


def planks(seed, size=S):
    rng = np.random.default_rng(seed)
    a = fill((0.55, 0.45, 0.35), size)
    w = size // 8
    for i in range(8):
        a[:, i * w:(i + 1) * w] *= rng.uniform(0.85, 1.1)
        a[:, i * w:i * w + 3] *= 0.6
    return grime(a, seed, 0.2)


# ------------------------------------------------------------ vegetation --
def palm_leaf(seed, size=S):
    a = fill((0.33, 0.52, 0.18), size)
    rng = np.random.default_rng(seed)
    for x in range(0, size, 6):    # leaflet streaks across the frond
        a[:, x:x + 2] *= rng.uniform(0.7, 0.95)
    a[:, size // 2 - 4:size // 2 + 4] = (0.55, 0.55, 0.30)   # midrib
    return vary(a, seed, 0.15, 8)


def tree_leaf(seed, size=S):
    n = noise(size, 32, seed, 4, 0.6)
    a = fill((0.30, 0.50, 0.18), size)
    a *= (0.55 + 0.8 * n)[..., None]
    hi = np.clip((n - 0.7) * 4, 0, 1)[..., None]
    return a * (1 - hi * 0.4) + rgb((0.65, 0.72, 0.35)) * hi * 0.4


def bark(base, seed, size=S):
    a = fill(base, size)
    rng = np.random.default_rng(seed)
    for y in range(0, size, 12):    # rings
        a[y:y + 3, :] *= rng.uniform(0.6, 0.85)
    return vary(a, seed, 0.15, 8)


# ------------------------------------------------------------------ main --
def build_all(outdir, log=print):
    os.makedirs(outdir, exist_ok=True)
    W = (0.92, 0.92, 0.90)
    G = (0.30, 0.42, 0.55)
    P = {
        "facade_glass_blue": lambda: facade_curtain((0.42, 0.60, 0.78), (0.75, 0.78, 0.80), 11),
        "facade_glass_dark": lambda: facade_curtain((0.08, 0.12, 0.17), (0.20, 0.22, 0.25), 12, 6, 8, curtains=0.03),
        "facade_glass_green": lambda: facade_curtain((0.33, 0.55, 0.52), (0.85, 0.87, 0.86), 13),
        "facade_office_stripe": lambda: facade_ribbon((0.88, 0.88, 0.86), (0.12, 0.16, 0.22), 4, 14),
        "facade_office_tan": lambda: facade_punched((0.60, 0.54, 0.44), (0.25, 0.30, 0.36), 4, 4, 15, (0.35, 0.6)),
        "facade_condo_white": lambda: facade_balcony(W, (0.80, 0.80, 0.78), G, 4, 4, 16),
        "facade_condo_mint": lambda: facade_balcony((0.55, 0.80, 0.72), (0.90, 0.92, 0.90), G, 4, 4, 17),
        "facade_condo_peach": lambda: facade_balcony((0.93, 0.80, 0.70), (0.95, 0.95, 0.93), G, 4, 4, 18),
        "facade_midrise": lambda: facade_punched(W, (0.12, 0.35, 0.75), 4, 4, 19, (0.42, 0.5)),
        "facade_midrise_grey": lambda: facade_punched((0.72, 0.73, 0.75), (0.25, 0.32, 0.40), 4, 4, 20),
        "facade_deco_yellow": lambda: facade_deco((0.96, 0.88, 0.62), (0.30, 0.75, 0.75), G, 21),
        "facade_deco_pink": lambda: facade_deco((0.96, 0.76, 0.78), (0.95, 0.95, 0.92), G, 22),
        "facade_deco_mint": lambda: facade_deco((0.72, 0.93, 0.87), (0.95, 0.70, 0.40), G, 23),
        "facade_deco_white": lambda: facade_deco((0.96, 0.96, 0.94), (0.30, 0.78, 0.78), G, 24),
        "facade_warehouse": lambda: facade_industrial((0.66, 0.66, 0.64), 25),
        "facade_brick": lambda: facade_brick(26),
        "facade_house": lambda: facade_house((0.93, 0.90, 0.82), 27),
        "facade_house_blue": lambda: facade_house((0.72, 0.82, 0.92), 28),
        "storefront": lambda: storefront(29),
        "roof_concrete": lambda: roof_concrete(30),
        "roof_gravel": lambda: roof_gravel(31),
        "roof_terracotta": lambda: roof_tiles((0.72, 0.38, 0.26), 32),
        "roof_slate": lambda: roof_tiles((0.40, 0.42, 0.46), 33),
        "roof_metal": lambda: roof_metal(34),
        "grass": lambda: grass(35),
        "asphalt": lambda: asphalt(36),
        "sidewalk": lambda: sidewalk(37),
        "concrete": lambda: concrete(38),
        "sand": lambda: sand(39),
        "seawall": lambda: seawall(40),
        "water": lambda: water(41),
        "fairway": lambda: stripes((0.45, 0.66, 0.28), 42),
        "pitch": lambda: stripes((0.34, 0.58, 0.24), 43, 10),
        "planks": lambda: planks(44),
        "palm_leaf": lambda: palm_leaf(45),
        "palm_trunk": lambda: bark((0.52, 0.44, 0.34), 46),
        "tree_leaf": lambda: tree_leaf(47),
        "bark": lambda: bark((0.36, 0.29, 0.22), 48),
    }
    for name, mat in MATS.items():
        if not mat["tex"]:
            continue
        path = os.path.join(outdir, mat["tex"])
        to_img(P[name]()).save(path, optimize=True)
    log(f"textures: {sum(1 for m in MATS.values() if m['tex'])} written to {outdir}")
