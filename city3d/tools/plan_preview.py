"""Draw the 2D city plan to a PNG (debug aid): python plan_preview.py out.png"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "generator"))
from PIL import Image, ImageDraw
from citygen.plan import Plan
from citygen.mesh import polys

S, X0, Y0, X1, Y1 = 1400, -1800, -1800, 1400, 2000
sc = S / max(X1 - X0, Y1 - Y0)
T = lambda x, y: ((x - X0) * sc, S - (y - Y0) * sc)
p = Plan()
im = Image.new("RGB", (S, S), (40, 90, 140)); d = ImageDraw.Draw(im)
def fillg(g, c):
    for q in polys(g):
        d.polygon([T(*xy) for xy in q.exterior.coords], fill=c)
        for h in q.interiors:
            d.polygon([T(*xy) for xy in h.coords], fill=(40, 90, 140))
fillg(p.land, (120, 160, 90)); fillg(p.beach, (220, 205, 160))
for q in polys(p.roads):
    d.polygon([T(*xy) for xy in q.exterior.coords], fill=(70, 70, 72))
cols = dict(downtown=(200, 200, 210), industrial=(160, 140, 120), suburb=(200, 180, 150),
            midtown=(230, 230, 230), beach_north=(230, 210, 230), beach_mid=(240, 230, 180),
            beach_south=(200, 230, 230), palm=(220, 200, 170))
for b in p.blocks:
    fillg(b["poly"], (110, 170, 80) if b["park"] else cols.get(b["district"], (255, 0, 0)))
for pts, h, w in p.bridges:
    d.line([T(*q) for q in pts], fill=(250, 250, 250), width=3)
im.save(sys.argv[1] if len(sys.argv) > 1 else "plan.png")
