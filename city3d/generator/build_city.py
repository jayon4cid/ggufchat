#!/usr/bin/env python3
"""Port Solana: procedural coastal city generator -> Unity.

Run with the Blender Python module (pip install bpy) or inside Blender:

    python build_city.py --out ../out                       # bpy module
    blender -b -P build_city.py -- --out ../out             # Blender binary

Outputs (under --out):
    Unity/Assets/PortSolana/Models/PortSolana.fbx   Unity-ready model (metres, Y-up)
    Unity/Assets/PortSolana/Textures/*.png          procedural textures
    Unity/Assets/PortSolana/city_manifest.json      materials + landmark/spawn points
    Unity/Assets/PortSolana/Editor|Scripts/*.cs     importer + demo scene tools (copied)
    PortSolana.glb                                   optional (--glb), for glTFast / other engines
    PortSolana.blend                                 editable Blender scene
    previews/*.png                                   optional (--render)
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import bpy

from citygen.materials import MATS
from citygen import textures
from citygen.plan import Plan
from citygen.mesh import World, CHUNK
from citygen import city, landmarks

NAME = "PortSolana"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--glb", action="store_true", help="also export a .glb")
    ap.add_argument("--render", action="store_true", help="render preview images (Cycles, CPU)")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--res", type=int, nargs=2, default=(1600, 900))
    ap.add_argument("--no-trees", action="store_true")
    ap.add_argument("--views", nargs="*", default=None, help="subset of preview views")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- blender --
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0
    return sc


def make_materials(tex_dir):
    mats = {}
    for name, m in MATS.items():
        mat = bpy.data.materials.new(name)
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 1.0 - m["smooth"]
        bsdf.inputs["Metallic"].default_value = m["metal"]
        c = (*m["color"], 1.0)
        if m["tex"]:
            img = bpy.data.images.load(os.path.join(tex_dir, m["tex"]), check_existing=True)
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = img
            tn.location = (-400, 200)
            nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = c
        if m["emit"]:
            bsdf.inputs["Emission Color"].default_value = c
            bsdf.inputs["Emission Strength"].default_value = m["emit"]
        mat.diffuse_color = c
        mats[name] = mat
    return mats


def to_object(name, mb, mats, parent, coll):
    verts = np.asarray(mb.v, dtype=np.float32)
    uvs = np.asarray(mb.uv, dtype=np.float32)
    counts = np.asarray(mb.f, dtype=np.int32)
    starts = np.zeros_like(counts)
    starts[1:] = np.cumsum(counts)[:-1]
    used = sorted(set(mb.m))
    slot = {m: i for i, m in enumerate(used)}
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(len(verts))
    mesh.loops.foreach_set("vertex_index", np.arange(len(verts), dtype=np.int32))
    mesh.polygons.add(len(counts))
    mesh.polygons.foreach_set("loop_start", starts)
    mesh.polygons.foreach_set("material_index", np.array([slot[m] for m in mb.m], dtype=np.int32))
    uvl = mesh.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs.ravel())
    for m in used:
        mesh.materials.append(mats[m])
    mesh.update(calc_edges=True)
    mesh.validate(verbose=False)
    # weld duplicate vertices so Unity gets a compact mesh; normals stay flat via sharp edges
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
    bm.to_mesh(mesh)
    bm.free()
    mesh.shade_flat()
    ob = bpy.data.objects.new(name, mesh)
    ob.parent = parent
    coll.objects.link(ob)
    return ob


def build_objects(W, mats):
    coll = bpy.data.collections.new(NAME)
    bpy.context.scene.collection.children.link(coll)
    root = bpy.data.objects.new(NAME, None)
    coll.objects.link(root)
    cats = {}
    for (cat, cx, cy), mb in sorted(W.b.items()):
        if not len(mb):
            continue
        if cat not in cats:
            e = bpy.data.objects.new(cat, None)
            e.parent = root
            coll.objects.link(e)
            cats[cat] = e
        tag = lambda v: (f"m{-v}" if v < 0 else str(v))
        to_object(f"{cat}_{tag(cx)}_{tag(cy)}", mb, mats, cats[cat], coll)
    return root


# ----------------------------------------------------------------- export --
# Gameplay reference points, in Blender coordinates (X east, Y north, Z up).
SPAWNS = {
    "downtown_plaza": (-500, 760, 1.3),
    "beach_ocean_drive": (1078, 100, 1.1),
    "airport_terminal": (-850, -1110, 1.1),
    "port_gate": (-1200, 1300, 1.1),
    "stadium": (-260, 560, 1.1),
    "golf_clubhouse": (60, -45, 1.1),
    "marina": (900, -1000, 1.3),
    "suburbs": (-1300, -400, 1.1),
}
VIEWPOINTS = {   # name: (camera position, look-at target)
    "overview": ((-2200, -2300, 900), (-100, 100, 0)),
    "downtown": ((-150, 250, 160), (-560, 760, 120)),
    "beach": ((1400, -600, 120), (950, 300, 10)),
    "airport": ((-300, -900, 180), (-900, -1350, 0)),
}


def add_markers(root):
    """Empties exported inside the FBX, so spawn/viewpoint positions survive any
    importer axis conversion: Unity reads them straight from the model hierarchy."""
    coll = root.users_collection[0]
    markers = bpy.data.objects.new("Markers", None)
    markers.parent = root
    coll.objects.link(markers)

    def mk(name, xyz):
        e = bpy.data.objects.new(name, None)
        e.empty_display_type = "ARROWS"
        e.empty_display_size = 10
        e.location = xyz
        e.parent = markers
        coll.objects.link(e)
    for k, p in SPAWNS.items():
        mk(f"Spawn_{k}", p)
    for k, (p, t) in VIEWPOINTS.items():
        mk(f"View_{k}", p)
        mk(f"ViewTarget_{k}", t)


def export_fbx(path):
    # NOTE: bake_space_transform ("Apply Transform") is experimental in Blender and
    # mirrors parented objects, so it stays off; Unity bakes the axis conversion
    # on import instead (see PortSolanaModelPostprocessor: bakeAxisConversion).
    bpy.ops.export_scene.fbx(
        filepath=path, use_selection=False, object_types={"EMPTY", "MESH"},
        apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Z", axis_up="Y", bake_space_transform=False,
        mesh_smooth_type="FACE", use_mesh_modifiers=True, use_tspace=False,
        add_leaf_bones=False, bake_anim=False, path_mode="RELATIVE", embed_textures=False)


def write_manifest(path, plan):
    # arrays of objects (not dicts) so Unity's JsonUtility can read it directly
    mats = [dict(name=k, texture=(f"Textures/{v['tex']}" if v["tex"] else ""), color=list(v["color"]),
                 smoothness=v["smooth"], metallic=v["metal"], emission=v["emit"]) for k, v in MATS.items()]
    data = dict(name=NAME, units="metres",
                note="Positions are in Blender space (X east, Y north, Z up). In Unity use the "
                     "Markers/Spawn_* and Markers/View_* transforms inside the model instead.",
                land_height=1.0, sea_level=0.0, chunk_size=CHUNK, materials=mats,
                spawns_blender=[dict(name=k, position=list(v)) for k, v in SPAWNS.items()],
                districts=sorted(plan.districts.keys()))
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


# ----------------------------------------------------------------- render --
def setup_render(sc, args):
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = args.samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 4
    sc.render.resolution_x, sc.render.resolution_y = args.res
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = -0.75
    w = bpy.data.worlds.new("Sky")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except Exception:
        sky.sky_type = "HOSEK_WILKIE"
    try:
        sky.sun_elevation = math.radians(38)
        sky.sun_rotation = math.radians(150)
        sky.altitude = 200
    except Exception:
        pass
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.2
    sun_d = bpy.data.lights.new("Sun", "SUN")
    sun_d.energy = 2.6
    sun_d.angle = math.radians(1.0)
    sun = bpy.data.objects.new("Sun", sun_d)
    sun.rotation_euler = (math.radians(52), 0, math.radians(150 + 90))
    sc.collection.objects.link(sun)


def render_views(sc, out_dir, only=None):
    os.makedirs(out_dir, exist_ok=True)
    views = {
        "overview": ((-2300, -2500, 1100), (-150, 150, 0), 35),
        "downtown": ((-120, 180, 140), (-620, 820, 120), 40),
        "beach_strip": ((1450, -700, 140), (930, 350, 5), 38),
        "airport": ((-250, -820, 230), (-950, -1400, 0), 35),
        "bay_islands": ((700, -1100, 260), (60, 300, 0), 35),
        "port": ((-500, 2100, 200), (-1200, 1550, 0), 35),
    }
    cam_d = bpy.data.cameras.new("Cam")
    cam_d.clip_end = 40000
    cam = bpy.data.objects.new("Cam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    from mathutils import Vector
    for name, (pos, look, lens) in views.items():
        if only and name not in only:
            continue
        cam.location = pos
        d = Vector(look) - Vector(pos)
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        cam_d.lens = lens
        sc.render.filepath = os.path.join(out_dir, f"{name}.png")
        t = time.time()
        bpy.ops.render.render(write_still=True)
        log(f"rendered {name} in {time.time() - t:.0f}s")


# ------------------------------------------------------------------- main --
def main():
    args = parse_args()
    out = os.path.abspath(args.out)
    unity_root = os.path.join(out, "Unity", "Assets", NAME)
    tex_dir = os.path.join(unity_root, "Textures")
    model_dir = os.path.join(unity_root, "Models")
    os.makedirs(model_dir, exist_ok=True)

    log("painting textures")
    textures.build_all(tex_dir, log)

    log("planning city")
    plan = Plan(args.seed)
    rng = np.random.default_rng(args.seed)
    W = World()

    log("terrain / roads")
    city.terrain(W, plan)
    city.roads(W, plan)
    log("bridges")
    city.bridges(W, plan)
    log("landmarks")
    blocked = []
    blocked += landmarks.airport(W, plan, rng)
    blocked += landmarks.port(W, plan, rng)
    blocked += landmarks.stadium(W, plan)
    blocked += landmarks.supertall(W, plan)
    blocked += landmarks.golf(W, plan, rng)
    blocked += landmarks.estate(W, plan, rng)
    blocked += landmarks.marina(W, plan, rng)
    blocked += landmarks.beach(W, plan, rng)
    log("blocks + buildings")
    footprints = city.blocks_and_buildings(W, plan, rng)
    log(f"  {len(footprints)} building footprints")
    city.street_lights(W, plan)
    if not args.no_trees:
        log("vegetation")
        P = city.vegetation(W, plan, footprints, rng, blocked)
        for isl in ("golf", "estate"):
            P.scatter(plan.islands[isl].buffer(-8), 12, 0.55, 1.0, ["broadleaf", "palm", "bush", "conifer"],
                      [0.4, 0.35, 0.15, 0.1])
        P.scatter(plan.islands["airport"].difference(
            __import__("shapely.geometry", fromlist=["box"]).box(-1700, -1700, -150, -1100)).buffer(-8),
            20, 0.35, 1.0, ["palm", "broadleaf"])
        log(f"  {P.count} trees")
    faces, verts = W.stats()
    log(f"geometry: {faces:,} faces, {verts:,} face-vertices in {len(W.b)} chunks")

    log("building blender scene")
    sc = reset_scene()
    mats = make_materials(tex_dir)
    root = build_objects(W, mats)
    add_markers(root)
    del W

    fbx = os.path.join(model_dir, f"{NAME}.fbx")
    log("exporting FBX")
    export_fbx(fbx)
    log(f"  {fbx} ({os.path.getsize(fbx) / 1e6:.1f} MB)")
    write_manifest(os.path.join(unity_root, "city_manifest.json"), plan)

    unity_src = os.path.join(HERE, "..", "unity", "Assets", NAME)
    if os.path.isdir(unity_src):
        for sub in os.listdir(unity_src):
            s, d = os.path.join(unity_src, sub), os.path.join(unity_root, sub)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)

    if args.glb:
        log("exporting GLB")
        bpy.ops.export_scene.gltf(filepath=os.path.join(out, f"{NAME}.glb"), export_format="GLB")

    blend = os.path.join(out, f"{NAME}.blend")
    if args.render:
        setup_render(sc, args)
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    log(f"saved {blend}")
    if args.render:
        render_views(sc, os.path.join(out, "previews"), args.views)
    log("done")


if __name__ == "__main__":
    main()
