"""Material registry shared by the texture painter, the mesh builder,
the Blender material setup and the Unity manifest.

tile = size in metres that one repeat of the texture covers (U, V).
For facades the texture holds `bays` x `floors` window cells, so
tile = (bays * bay_width, floors * floor_height) keeps windows to scale.
"""

# name: dict(tex, color, tile, smooth, metal, emit)
MATS = {}


def _m(name, color, tile=(1.0, 1.0), tex=True, smooth=0.15, metal=0.0, emit=0.0,
       floor_h=None):
    MATS[name] = dict(tex=(name + ".png") if tex else None, color=color,
                      tile=tile, smooth=smooth, metal=metal, emit=emit,
                      floor_h=floor_h)


# ---- facades (4 bays x 4 floors unless noted) -----------------------------
_m("facade_glass_blue",   (0.45, 0.62, 0.78), (14.0, 14.4), smooth=0.75, floor_h=3.6)
_m("facade_glass_dark",   (0.10, 0.14, 0.20), (12.0, 14.4), smooth=0.85, floor_h=3.6)
_m("facade_glass_green",  (0.35, 0.55, 0.52), (14.0, 14.4), smooth=0.75, floor_h=3.6)
_m("facade_office_stripe", (0.85, 0.85, 0.84), (14.0, 14.4), smooth=0.45, floor_h=3.6)
_m("facade_office_tan",   (0.62, 0.56, 0.46), (14.0, 14.4), smooth=0.30, floor_h=3.6)
_m("facade_condo_white",  (0.90, 0.90, 0.88), (14.0, 12.4), smooth=0.25, floor_h=3.1)
_m("facade_condo_mint",   (0.55, 0.80, 0.72), (14.0, 12.4), smooth=0.25, floor_h=3.1)
_m("facade_condo_peach",  (0.93, 0.80, 0.70), (14.0, 12.4), smooth=0.25, floor_h=3.1)
_m("facade_midrise",      (0.90, 0.90, 0.90), (14.0, 13.2), smooth=0.20, floor_h=3.3)
_m("facade_midrise_grey", (0.70, 0.72, 0.74), (14.0, 13.2), smooth=0.20, floor_h=3.3)
_m("facade_deco_yellow",  (0.95, 0.88, 0.62), (12.0, 13.6), smooth=0.20, floor_h=3.4)
_m("facade_deco_pink",    (0.95, 0.75, 0.78), (12.0, 13.6), smooth=0.20, floor_h=3.4)
_m("facade_deco_mint",    (0.70, 0.92, 0.86), (12.0, 13.6), smooth=0.20, floor_h=3.4)
_m("facade_deco_white",   (0.95, 0.95, 0.93), (12.0, 13.6), smooth=0.20, floor_h=3.4)
_m("facade_warehouse",    (0.62, 0.62, 0.62), (16.0, 12.0), smooth=0.10, floor_h=6.0)
_m("facade_brick",        (0.55, 0.32, 0.26), (14.0, 13.2), smooth=0.10, floor_h=3.3)
_m("facade_house",        (0.92, 0.89, 0.82), (8.0, 3.2), smooth=0.10, floor_h=3.2)
_m("facade_house_blue",   (0.70, 0.80, 0.90), (8.0, 3.2), smooth=0.10, floor_h=3.2)
_m("storefront",          (0.70, 0.72, 0.75), (12.0, 4.5), smooth=0.50, floor_h=4.5)

# ---- roofs ------------------------------------------------------------------
_m("roof_concrete",   (0.55, 0.53, 0.50), (24.0, 24.0))
_m("roof_gravel",     (0.62, 0.62, 0.60), (16.0, 16.0))
_m("roof_terracotta", (0.70, 0.36, 0.25), (6.0, 6.0))
_m("roof_slate",      (0.38, 0.40, 0.44), (6.0, 6.0))
_m("roof_metal",      (0.72, 0.74, 0.76), (8.0, 8.0), smooth=0.4, metal=0.5)

# ---- ground -----------------------------------------------------------------
_m("grass",     (0.42, 0.58, 0.25), (16.0, 16.0))
_m("asphalt",   (0.35, 0.35, 0.36), (12.0, 12.0))
_m("sidewalk",  (0.72, 0.71, 0.68), (6.0, 6.0))
_m("concrete",  (0.66, 0.66, 0.64), (20.0, 20.0))
_m("sand",      (0.84, 0.76, 0.58), (20.0, 20.0))
_m("seawall",   (0.55, 0.55, 0.52), (8.0, 5.0))
_m("water",     (0.12, 0.33, 0.50), (40.0, 40.0), smooth=0.92)
_m("fairway",   (0.45, 0.68, 0.28), (24.0, 24.0))
_m("pitch",     (0.36, 0.60, 0.26), (20.0, 20.0))
_m("court",     (0.18, 0.40, 0.45), (1.0, 1.0), tex=False)
_m("planks",    (0.55, 0.45, 0.35), (4.0, 4.0))

# ---- vegetation ---------------------------------------------------------------
_m("palm_leaf",  (0.35, 0.55, 0.20), (2.0, 6.0))
_m("palm_trunk", (0.50, 0.42, 0.33), (2.0, 3.0))
_m("tree_leaf",  (0.30, 0.50, 0.18), (6.0, 6.0))
_m("bark",       (0.35, 0.28, 0.22), (2.0, 4.0))

# ---- flat paints / props --------------------------------------------------
_m("marking_white",  (0.92, 0.92, 0.90), tex=False)
_m("marking_yellow", (0.95, 0.80, 0.20), tex=False)
_m("paint_white",    (0.92, 0.92, 0.92), tex=False, smooth=0.3)
_m("paint_red",      (0.75, 0.12, 0.10), tex=False, smooth=0.3)
_m("paint_blue",     (0.12, 0.30, 0.62), tex=False, smooth=0.3)
_m("paint_teal",     (0.22, 0.72, 0.70), tex=False, smooth=0.3)
_m("paint_yellow",   (0.95, 0.80, 0.30), tex=False, smooth=0.3)
_m("paint_pink",     (0.95, 0.55, 0.65), tex=False, smooth=0.3)
_m("paint_dark",     (0.12, 0.12, 0.14), tex=False, smooth=0.4)
_m("metal_grey",     (0.55, 0.57, 0.60), tex=False, smooth=0.5, metal=0.8)
_m("glass_dark",     (0.08, 0.12, 0.16), tex=False, smooth=0.95)
_m("pool_water",     (0.25, 0.70, 0.85), tex=False, smooth=0.9)
_m("container_red",    (0.62, 0.18, 0.12), tex=False)
_m("container_blue",   (0.15, 0.30, 0.55), tex=False)
_m("container_green",  (0.20, 0.45, 0.30), tex=False)
_m("container_orange", (0.85, 0.45, 0.12), tex=False)
_m("container_grey",   (0.60, 0.62, 0.62), tex=False)
_m("lamp",           (1.00, 0.95, 0.80), tex=False, emit=2.0)

CONTAINERS = ["container_red", "container_blue", "container_green",
              "container_orange", "container_grey"]


def tile(name):
    return MATS[name]["tile"]
