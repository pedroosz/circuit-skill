"""A whole road in one Blender file: every tile's file linked at its place, one sun, one sky, a view from above. Run by `way.py whole`: blender -b --factory-startup --python whole.py -- PLAN.json OUT.blend
PLAN.json: {"name": ..., "tiles": [[id, file, [east, north]], ...]}. The tiles stay where they are: OUT.blend is small and wants to lie above their folders."""

import json
import math
import sys

import bpy

plan_path, out_path = sys.argv[sys.argv.index("--") + 1 :]
plan = json.load(open(plan_path, encoding="utf-8"))

KEEP_COLLS = (
    "01_Road",
    LAND := "02_Land",
    "03_Paint",
    "04_Rails_and_Walls",
    "05_Signs_Gantries_Things",
    "06_Bridges",
    "07_Trees",
    "08_Streets",
    "09_Houses",
)

bpy.ops.wm.read_factory_settings()
scene = bpy.context.scene
scene.name = plan["name"]
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
for col in list(scene.collection.children):
    scene.collection.children.unlink(col)
for col in list(bpy.data.collections):
    bpy.data.collections.remove(col)

# Linked and not yet in the scene: whatever is in it is worked out at once, tile by tile.
tiles_info = []
for label, path, zero in plan["tiles"]:
    with bpy.data.libraries.load(path, link=True) as (src, dst):
        dst.collections = [c for c in src.collections if c in KEEP_COLLS and c != LAND]
        dst.objects = [o for o in src.objects if o == "Land" or o.startswith("Ground_")]
    # A tile alone shows its wide surroundings too; here they would lie over the roads of the tiles beside it.
    land = bpy.data.collections.new(LAND)
    for o in dst.objects:
        land.objects.link(o)
    colls = [land] + [c for c in dst.collections if c is not None]
    tiles_info.append((label, path, zero, colls))

cx = round(sum(z[0] for _, _, z, _ in tiles_info) / len(tiles_info), 1)
cy = round(sum(z[1] for _, _, z, _ in tiles_info) / len(tiles_info), 1)
scene["center_zero"] = [cx, cy]

ROAD, TREES, EACH = "01_Road", "07_Trees", 8
roads = bpy.data.collections.new("Roads")
scene.collection.children.link(roads)
parts = []  # (name, collection, its trees) for each EACH tiles in the order given
for k in range(0, len(tiles_info), EACH):
    some = [t[0] for t in tiles_info[k : k + EACH]]
    name = f"Tiles {some[0]} to {some[-1]}"
    whole, trees = bpy.data.collections.new(name), bpy.data.collections.new(f"Trees {some[0]} to {some[-1]}")
    scene.collection.children.link(whole)
    whole.children.link(trees)
    parts.append((name, whole, trees))

# One view layer, "Road": the roads of all tiles are ticked, so that a hundred kilometres open quickly; each part, with its land, houses and things, and in it its trees, waits for its tick in the outliner.
# Ticks, not a view layer for each part: Blender keeps the geometry of every view layer that was looked at, and after a few of them the memory is full; what loses its tick is given back.
# Made while the scene is still empty: whatever touches a view layer later works out the geometry of every tile, and that is more than the memory holds.
first = scene.view_layers[0]
first.name = "Road"
vl_nothing = scene.view_layers.new("Nothing (to save with)")
for lc in vl_nothing.layer_collection.children:
    lc.exclude = True
trees_of = {whole.name: trees.name for _, whole, trees in parts}
for lc in first.layer_collection.children:
    if lc.name in trees_of:
        lc.children[trees_of[lc.name]].exclude = True
        lc.exclude = True

for n, (label, path, zero, colls) in enumerate(tiles_info):
    _, whole, trees = parts[n // EACH]
    tcoll = bpy.data.collections.new(label)
    whole.children.link(tcoll)
    dx, dy = float(zero[0]) - cx, float(zero[1]) - cy
    for c in colls:
        inst = bpy.data.objects.new(f"{label}_{LAND if c is colls[0] else c.name}", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = c
        inst.location = (dx, dy, 0.0)
        inst.empty_display_size = 5.0
        {ROAD: roads, TREES: trees}.get(c.name, tcoll).objects.link(inst)

# Shared sky & sun.
world = bpy.data.worlds.new("Sky")
nt = world.node_tree
nt.nodes.clear()
sky = nt.nodes.new("ShaderNodeTexSky")
sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_elevation = math.radians(42.0)
sky.sun_rotation = math.radians(150.0)
bg = nt.nodes.new("ShaderNodeBackground")
bg.inputs["Strength"].default_value = 0.7
out_n = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
nt.links.new(bg.outputs["Background"], out_n.inputs["Surface"])
scene.world = world

cam_coll = bpy.data.collections.new("Cameras_and_Sun")
scene.collection.children.link(cam_coll)
sun_data = bpy.data.lights.new("Sun", type="SUN")
sun_data.energy = 3.0
sun_obj = bpy.data.objects.new("Sun", sun_data)
sun_obj.rotation_euler = (math.radians(48.0), 0.0, math.radians(-30.0))
cam_coll.objects.link(sun_obj)

cam_data = bpy.data.cameras.new("Overview_Cam")
cam_data.clip_start = 1.0
cam_data.lens = 35.0
cam_obj = bpy.data.objects.new("Overview_Cam", cam_data)
xs, ys = ([z[k] - c for _, _, z, _ in tiles_info] for k, c in ((0, cx), (1, cy)))
middle, wide = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 0.0), max(max(xs) - min(xs), 1.6 * (max(ys) - min(ys))) + 4000.0
cam_data.clip_end = 200_000.0
cam_obj.location = (middle[0], middle[1], wide)  # above the middle, all tiles in sight
cam_coll.objects.link(cam_obj)
scene.camera = cam_obj

for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.clip_start = 1.0
                    space.clip_end = 200_000.0
                    look = space.region_3d
                    look.view_perspective, look.view_rotation, look.view_location, look.view_distance = "ORTHO", (1.0, 0.0, 0.0, 0.0), middle, wide  # from above, north up

# An operator first works out the view layer it is called from.
with bpy.context.temp_override(scene=scene, view_layer=vl_nothing):
    bpy.ops.wm.save_as_mainfile(filepath=out_path, compress=False)
print(f"| {len(tiles_info)} tiles, the middle at {cx:.0f}, {cy:.0f} on the road's map", flush=True)
