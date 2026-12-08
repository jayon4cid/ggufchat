"""The city plan: an original coastal layout for "Port Solana".

            N (+Y)
   +-------------------+      bay      +--------------+   ocean
   | PORT (docks/ship) |               | BEACH NORTH  |
   | INDUSTRIAL | DOWNTOWN  ~ palm isle| (hi-rise)    | sand
   |            | (supertall) stadium  | BEACH MID    | beach
   ======== canal ===========  golf    | (deco strip) |
   | SUBURB     | MIDTOWN |   island   | BEACH SOUTH  |
   |            |         | estate isle| (marina)     |
   +-------------------+               +--------------+
   ===== channel =====
   | AIRPORT ISLAND (2 runways, terminal, tower)      |

Units: metres. X east, Y north, Z up. Land tops sit at LAND_Z, sea at 0.
"""
import math
import random
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union

from .mesh import ellipse, circle, polys

LAND_Z = 1.0
ROAD_Z = 1.03
BLOCK_Z = 1.18
SEA_FLOOR = -6.0


def _smooth(pts, r=40):
    return Polygon(pts).buffer(r, join_style="round").buffer(-2 * r, join_style="round").buffer(r)


class Plan:
    def __init__(self, seed=7):
        self.rng = random.Random(seed)
        self._land()
        self._districts()
        self._roads()
        self._blocks()

    # ------------------------------------------------------------ land --
    def _land(self):
        mn = _smooth([(-1700, 230), (-290, 230), (-250, 480), (-300, 800), (-240, 1050),
                      (-380, 1250), (-600, 1330), (-650, 1600), (-1700, 1600)])
        piers = [box(x, 1560, x + 110, 1860) for x in (-1550, -1300, -1050)]
        ms = _smooth([(-1700, -850), (-1700, 170), (-300, 170), (-265, -100), (-330, -400),
                      (-280, -700), (-420, -850)])
        airport = box(-1700, -1700, -150, -1010).buffer(30).buffer(-30)
        stadium = circle(-95, 560, 150, 40)
        golf = ellipse(200, 0, 230, 380, 64)
        estate = ellipse(220, -760, 200, 165, 48)
        palm = ellipse(230, 790, 170, 130, 48)
        bi = _smooth([(700, -1450), (640, -1100), (680, -700), (630, -300), (690, 100),
                      (640, 500), (700, 900), (660, 1300), (760, 1700), (1260, 1700),
                      (1260, -1500), (900, -1620)], 40)
        self.islands = dict(mainland_n=unary_union([mn] + piers), mainland_s=ms,
                            airport=airport, stadium=stadium, golf=golf, estate=estate,
                            palm=palm, barrier=bi)
        self.port_piers = piers
        self.land = unary_union(list(self.islands.values()))
        self.beach = bi.intersection(box(1105, -3000, 3000, 3000))

    # ------------------------------------------------------- districts --
    def _districts(self):
        I = self.islands
        self.districts = {
            "port": I["mainland_n"].intersection(box(-1800, 1300, -200, 2000)),
            "industrial": I["mainland_n"].intersection(box(-1800, 230, -850, 1300)),
            "downtown": I["mainland_n"].intersection(box(-850, 230, -200, 1300)),
            "suburb": I["mainland_s"].intersection(box(-1800, -900, -820, 230)),
            "midtown": I["mainland_s"].intersection(box(-820, -900, -200, 230)),
            "beach_north": I["barrier"].intersection(box(600, 620, 1095, 1800)),
            "beach_mid": I["barrier"].intersection(box(600, -420, 1095, 620)),
            "beach_south": I["barrier"].intersection(box(600, -1700, 1095, -420)),
            "palm": I["palm"],
        }
        self.supertall = (-560, 760)
        self.reserved = [Point(*self.supertall).buffer(55),
                         box(780, -1130, 1095, -900)]   # marina plaza

    def district_at(self, x, y):
        p = Point(x, y)
        for k, g in self.districts.items():
            if g.contains(p):
                return k
        return None

    # ----------------------------------------------------------- roads --
    def _grid(self, area, x0, x1, y0, y1, sx, sy, ox=0, oy=0):
        lines = []
        x = math.floor((x0 - ox) / sx) * sx + ox
        while x <= x1:
            lines.append(LineString([(x, y0), (x, y1)]))
            x += sx
        y = math.floor((y0 - oy) / sy) * sy + oy
        while y <= y1:
            lines.append(LineString([(x0, y), (x1, y)]))
            y += sy
        out = []
        for l in lines:
            g = l.intersection(area)
            for part in getattr(g, "geoms", [g]):
                if part.geom_type == "LineString" and part.length > 30:
                    out.append(part)
        return out

    def _roads(self):
        I, D = self.islands, self.districts
        inset = lambda g, d=14: g.buffer(-d)
        self.road_lines = []   # (LineString, width, kind)

        def add(lines, w, kind="street"):
            for l in lines:
                self.road_lines.append((l, w, kind))

        # mainland north (downtown + industrial): 120 m grid, avenues 20 m
        mn_city = inset(I["mainland_n"].intersection(box(-1800, 200, -200, 1310)))
        add(self._grid(mn_city, -1800, -200, 200, 1320, 125, 115, ox=-35, oy=20), 16)
        add([LineString([(-1700, 1310), (-260, 1310)]).intersection(inset(I["mainland_n"]))], 20, "avenue")
        # mainland south: suburb has half-depth blocks
        ms_city = inset(I["mainland_s"])
        add(self._grid(ms_city, -1800, -200, -900, 230, 125, 115, ox=-35, oy=-20), 16)
        add(self._grid(inset(D["suburb"], 4), -1800, -820, -900, 230, 1e9, 115, oy=37.5), 10, "lane")
        # canal-front boulevards
        add([LineString([(-1680, 250), (-300, 250)]).intersection(inset(I["mainland_n"], 6))], 18, "avenue")
        add([LineString([(-1680, 150), (-300, 150)]).intersection(inset(I["mainland_s"], 6))], 18, "avenue")
        # barrier island: three N-S avenues and cross streets
        bi_city = inset(I["barrier"]).intersection(box(600, -2000, 1092, 2000))
        for x, w, k in ((770, 18, "avenue"), (920, 16, "street"), (1078, 20, "avenue")):
            add([LineString([(x, -1700), (x, 1750)]).intersection(bi_city if x < 1070 else inset(I["barrier"], 30))], w, k)
        add(self._grid(bi_city, 600, 1092, -1700, 1750, 1e9, 125, oy=40), 14)
        # waterfront ring drives close the network so every block is bounded
        for area in (I["mainland_n"].intersection(box(-1800, 200, -200, 1316)), I["mainland_s"],
                     I["barrier"].intersection(box(600, -2000, 1086, 2000))):
            for p in polys(area.buffer(-17)):
                add([LineString(p.exterior.coords)], 12, "drive")
        # islands
        add([LineString([(-60, -60), (460, -60)]).intersection(inset(I["golf"], 8))], 14, "street")
        add([LineString([(60, 790), (420, 790)]).intersection(inset(I["palm"], 6))], 14, "street")
        add([inset(I["palm"], 45).exterior], 10, "lane")
        add([LineString([(430, -760), (220, -760)]).intersection(inset(I["estate"], 6))], 10, "lane")
        # airport access
        add([LineString([(-900, -1010), (-900, -1110)]), LineString([(-1250, -1060), (-420, -1060)])], 18, "avenue")
        # stadium causeway
        add([LineString([(-330, 560), (-200, 560)])], 18, "avenue")

        self.bridges = [
            # (polyline, deck height, width)
            ([(-900, -790), (-900, -1060)], 7.0, 18),     # mainland -> airport
            ([(-280, 1000), (-60, 900), (110, 800)], 9.0, 16),   # downtown -> palm isle
            ([(380, 790), (560, 785), (730, 780)], 9.0, 16),     # palm isle -> barrier
            ([(-300, -60), (-20, -60)], 6.0, 16),           # midtown -> golf island
            ([(420, -60), (720, -60)], 6.0, 16),            # golf -> barrier
            ([(-310, -480), (200, -470), (690, -480)], 10.0, 18),  # long bay causeway
            ([(690, -760), (390, -760)], 5.0, 12),          # barrier -> estate
            ([(-335, 560), (-215, 560)], 3.0, 18),          # stadium causeway
        ]
        for x in (-1410, -1035, -660, -410):                 # canal crossings
            self.bridges.append(([(x, 140), (x, 262)], 3.5, 16))
        for pts, h, w in self.bridges:
            # approach road from the bridge ends into the street grid
            for a, b in ((pts[0], pts[1]), (pts[-1], pts[-2])):
                dx, dy = a[0] - b[0], a[1] - b[1]
                L = math.hypot(dx, dy)
                end = (a[0] + dx / L * 70, a[1] + dy / L * 70)
                stub = LineString([a, end]).intersection(self.land.buffer(-2))
                if not stub.is_empty:
                    add([stub], w, "avenue")

        geoms, self.road_widths = [], []
        for l, w, k in self.road_lines:
            if l.is_empty:
                continue
            geoms.append(l.buffer(w / 2, cap_style="flat", join_style="mitre"))
        self.roads = unary_union(geoms).intersection(self.land.buffer(-1.5)).buffer(0)

    # ---------------------------------------------------------- blocks --
    def _blocks(self):
        city = unary_union([g for k, g in self.districts.items() if k != "port"])
        city = city.buffer(-6)
        raw = city.difference(self.roads.buffer(0.5))
        self.blocks = []
        for p in polys(raw):
            if p.area < 300 or p.area / p.length < 4:
                continue
            c = p.representative_point()
            d = self.district_at(c.x, c.y)
            if d is None:
                continue
            park = self.rng.random() < {"downtown": 0.08, "midtown": 0.1, "suburb": 0.08,
                                         "beach_mid": 0.06, "beach_north": 0.06,
                                         "beach_south": 0.06}.get(d, 0.0)
            self.blocks.append(dict(poly=p, district=d, park=park))
        # always a park around the supertall plaza
        for b in self.blocks:
            if b["poly"].distance(Point(*self.supertall)) < 1:
                b["plaza"] = True
