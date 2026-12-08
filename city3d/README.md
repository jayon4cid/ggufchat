# Port Solana: a procedural coastal city for Unity

An original, fully procedural tropical coastal city, about 3 × 3.6 km, built from
code with Blender's Python API and exported for Unity. It was inspired by the
general feel of a sunny coastal metropolis: a beach strip, art-deco hotels, a
glassy downtown, bay islands and bridges. The layout, buildings and textures
are all generated here, with no ripped or third-party assets.

![overview](docs/overview.jpg)

| | |
|---|---|
| ![downtown](docs/downtown.jpg) | ![beach](docs/beach_strip.jpg) |
| ![airport](docs/airport.jpg) | ![bay](docs/bay_islands.jpg) |
| ![port](docs/port.jpg) | ![plan](docs/plan.png) |

## What's in the city

| District | Contents |
|---|---|
| Downtown | Grid of towers (glass curtain wall, ribbon-window offices, condos), height peaks at a 495 m supertall with a plaza and fountain |
| Industrial | Warehouses, brick and grey mid-rises |
| Port | Three container piers, 6 gantry cranes, 2 container ships, container yards, sheds |
| Suburbs | About 450 houses with hip roofs (terracotta or slate), yards and trees |
| Midtown | White mid-rises with storefronts, condo towers |
| Barrier island | Ocean-side sand beach, palm-lined beach drive, pastel art-deco strip, high-rise condos (north), marina with piers and boats (south), lifeguard huts, umbrellas, lighthouse |
| Bay islands | Golf island (7 fairways, greens, bunkers, ponds, clubhouse, tennis), estate island (U-shaped mansion, guest villas, dock), villa isle |
| Stadium | Bowl stadium on a platform in the bay with a causeway |
| Airport island | 2 runways with markings, taxiways, apron, wave-roof terminal, jet bridges, 7 airliners, control tower, hangars, fuel farm, helipad |
| Connections | 12 bridges on piers (decks, parapets, gate houses), canal crossings, waterfront ring drives |

Stats for the default seed: about 1.49M faces (1.36M welded vertices), 1,669
building lots, 9,591 trees, about 800 street lights and 38 procedural textures,
split into 225 spatial chunks of 500 m.

## Pipeline

```
generator/build_city.py  (Python + bpy, headless)
   ├─ citygen/plan.py       2D plan: land, districts, road grid, bridges (shapely)
   ├─ citygen/textures.py   38 tileable textures (numpy + Pillow)
   ├─ citygen/city.py       terrain, roads, markings, blocks, lot packing, bridges, trees
   ├─ citygen/buildings.py  towers, condos, deco hotels, houses, villas, warehouses
   ├─ citygen/landmarks.py  airport, port, stadium, supertall, golf, estate, marina, beach
   └─ citygen/nature.py     palms, broadleaf trees, conifers, bushes
        │
        ▼
out/Unity/Assets/PortSolana/   drop this folder into a Unity project
   Models/PortSolana.fbx      the city (metres, hierarchy: Terrain/Roads/Buildings/...)
   Textures/*.png
   city_manifest.json         materials (+ reference points)
   Editor/*.cs                import rules + "Tools > Port Solana" menu
   Scripts/*.cs               FlyCamera, WaterScroll
out/PortSolana.blend           editable Blender scene
out/PortSolana.glb             optional (--glb): glTFast / Godot / web
out/previews/*.png             optional (--render)
```

## 1. Generate (Linux Mint / Ubuntu)

```bash
cd city3d
./tools/setup_env.sh                        # one time: uv venv with Python 3.13 + bpy + shapely + Pillow
.venv/bin/python generator/build_city.py --out out             # about 40 s
.venv/bin/python generator/build_city.py --out out --render    # plus 6 Cycles preview renders (CPU, a few minutes)
```

Options: `--seed N` (different buildings, trees and parks), `--glb`, `--render`,
`--samples 32`, `--res 1920 1080`, `--views downtown airport`, `--no-trees`.

To use the Blender app instead of the bpy module: install the generator's
dependencies into Blender's bundled Python, then run it headless.

```bash
~/blender-5.x/5.x/python/bin/python3.* -m pip install shapely pillow
~/blender-5.x/blender -b -P generator/build_city.py -- --out out
```

`tools/plan_preview.py out.png` draws the 2D plan, which is quick to check
after layout edits.

## 2. Import into Unity (2022.3 LTS or Unity 6; URP, HDRP or Built-in)

1. Copy `out/Unity/Assets/PortSolana` into your project's `Assets/` folder.
   On first import the postprocessor sets scale 1, **Bake Axis Conversion**
   (no -90° root rotation), 32-bit indices, no animation or cameras, then adds
   `MeshCollider`s to Terrain, Roads, Buildings, Bridges and Landmarks chunks
   and marks everything static. Vegetation and Props get no colliders.
2. Run **Tools > Port Solana > Set Up Everything**. This:
   - creates `Assets/PortSolana/Materials/*.mat` with the right Lit shader for
     the active pipeline and remaps them onto the FBX, then
   - builds `Assets/PortSolana/Scenes/PortSolana_Demo.unity` with sun, fog,
     ambient light, an animated sea, a fly camera, and `SpawnPoints` /
     `Viewpoints` objects created from the marker empties inside the FBX.
3. Press Play. Hold the right mouse button to look, WASD to move, Q/E for
   down/up, Shift for fast, mouse wheel to change speed, and 1–4 to jump
   between viewpoints.

Coordinates: 1 unit = 1 m, land top at y = 1.0, sea at y = 0, roads at about
1.03, sidewalks at 1.18. For gameplay positions use the `Markers/Spawn_*`
transforms inside the model rather than hard-coded numbers.

## Customising

- **Layout:** `citygen/plan.py` holds the land polygons, district rectangles,
  grid spacing, extra roads and the bridge list. Everything downstream adapts.
- **District style:** `DISTRICT` in `citygen/city.py` sets lot size, setback,
  lot merging (bigger towers) and ground cover. The style choice per lot is in
  `blocks_and_buildings`.
- **Look:** colours, texture scale (`tile`) and smoothness are in
  `citygen/materials.py`. The texture painters are in `citygen/textures.py`.
- **Performance:** `CHUNK` in `citygen/mesh.py` (500 m) controls chunk size.
  Smaller chunks give finer frustum culling but more draw calls.

## Known limits and next steps

- No LODs yet. For big view distances, add LOD groups per chunk (for example a
  decimated copy, or roof-only boxes for buildings).
- No interiors. Facades are textured, flat-shaded boxes, which suits a stylised
  or open-world blockout.
- Trees are merged into chunk meshes. For wind animation or culling per tree,
  export them as instances instead.
- No traffic lanes or NavMesh are baked. `plan.road_lines` already holds every
  road centreline and width, so it could be exported as a lane graph for AI
  traffic. Bake a NavMesh on the Roads and Terrain chunks for pedestrians.
- The Unity editor scripts were checked for syntax only. They were not compiled
  against a Unity install in this environment.
