"""What the Blender file is put together from: plain materials, curves as guides, areas and walls."""
import bpy
import numpy as np
from mathutils import Vector

from graph import set_input


# ---------- materials: name: colour as light, roughness, how much of a metal
PLAIN = {
    "road": ((0.11, 0.11, 0.12), 0.85, 0), "road_line": ((0.86, 0.86, 0.84), 0.6, 0), "patch": ((0.06, 0.06, 0.07), 0.88, 0), "pit": ((0.16, 0.16, 0.17), 0.85, 0),
    "kerb": ((0.72, 0.11, 0.09), 0.72, 0), "kerb_three": ((0.14, 0.36, 0.72), 0.72, 0), "kerb_white": ((0.85, 0.85, 0.83), 0.7, 0),
    "run_off": ((0.24, 0.24, 0.25), 0.88, 0), "run_off_pale": ((0.38, 0.37, 0.35), 0.9, 0), "concrete": ((0.55, 0.54, 0.5), 0.85, 0),
    "gravel": ((0.42, 0.38, 0.32), 0.95, 0), "gravel_pale": ((0.58, 0.53, 0.44), 0.95, 0), "grass": ((0.12, 0.27, 0.08), 0.95, 0), "dry_grass": ((0.34, 0.28, 0.14), 0.95, 0),
    "gold_grass": ((0.46, 0.37, 0.15), 0.95, 0), "earth": ((0.32, 0.16, 0.1), 0.95, 0), "pale_earth": ((0.48, 0.4, 0.29), 0.95, 0),
    "painted_blue": ((0.08, 0.22, 0.55), 0.72, 0), "painted_light_blue": ((0.2, 0.52, 0.78), 0.72, 0), "painted_blue_green": ((0.06, 0.36, 0.36), 0.72, 0),
    "painted_teal": ((0.06, 0.44, 0.48), 0.72, 0), "painted_red": ((0.62, 0.1, 0.09), 0.72, 0), "painted_green": ((0.1, 0.42, 0.14), 0.72, 0),
    "painted_yellow": ((0.76, 0.62, 0.08), 0.72, 0), "painted_white": ((0.82, 0.82, 0.8), 0.72, 0), "painted_grey": ((0.36, 0.36, 0.38), 0.75, 0),
    "barrier_wall": ((0.58, 0.57, 0.54), 0.86, 0), "barrier_rail": ((0.52, 0.55, 0.58), 0.42, 0.75), "barrier_tyre": ((0.04, 0.04, 0.045), 0.9, 0),
    "barrier_fence": ((0.36, 0.39, 0.42), 0.5, 0.6), "barrier_wood": ((0.28, 0.18, 0.1), 0.88, 0), "stand_in": ((0.58, 0.56, 0.52), 0.75, 0),
}
# What the map calls a ground: its material.
GROUND = {"Asphalt": "road", "AsphaltPatch": "patch", "AsphaltRunoff": "run_off", "AsphaltPale": "run_off_pale", "Concrete": "concrete", "RoadPaint": "road_line", "Kerb": "kerb",
          "KerbThree": "kerb_three", "Grass": "grass", "DryGrass": "dry_grass", "GoldGrass": "gold_grass", "RedEarth": "earth", "PaleEarth": "pale_earth", "Gravel": "gravel", "GravelPale": "gravel_pale"}


def material(name):
    """The material of that name, made when it is asked for first."""
    m = bpy.data.materials.get(name)
    if m is None:
        colour, rough, metal = PLAIN.get(name, ((0.5, 0.5, 0.5), 0.8, 0))
        m = bpy.data.materials.new(name)
        m.use_nodes = m.use_backface_culling = True
        m.diffuse_color = (*colour, 1)
        m["plain"] = True  # until surfaces.py has dressed it
        b = m.node_tree.nodes["Principled BSDF"]
        for k, v in {"Base Color": (*colour, 1), "Roughness": rough, "Metallic": metal}.items():
            b.inputs[k].default_value = v
    return m


def blocks_of(name, colours, long=2.5):
    """The material of a kerb: blocks of paint by turns along the road, whose metres stand in the map's second number."""
    m = material(name)
    t, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    uv, cut, part, ramp = (t.nodes.new(k) for k in ("ShaderNodeUVMap", "ShaderNodeSeparateXYZ", "ShaderNodeMath", "ShaderNodeValToRGB"))
    uv.uv_map = "UVMap"
    whole = t.nodes.new("ShaderNodeMath")
    whole.operation, part.operation = "MULTIPLY", "FRACT"
    whole.inputs[1].default_value = 1 / (long * len(colours))
    ramp.color_ramp.interpolation = "CONSTANT"
    for k, c in enumerate(colours):
        e = ramp.color_ramp.elements[k] if k < 2 else ramp.color_ramp.elements.new(k / len(colours))
        e.position, e.color = k / len(colours), (*PLAIN["painted_" + c][0], 1)
    for x, n in zip((-1100, -900, -700, -520, -340), (uv, cut, whole, part, ramp)):
        n.location = (x, 250)
    for a, z in ((uv.outputs[0], cut.inputs[0]), (cut.outputs["Y"], whole.inputs[0]), (whole.outputs[0], part.inputs[0]), (part.outputs[0], ramp.inputs[0]), (ramp.outputs[0], b.inputs["Base Color"])):
        t.links.new(a, z)
    m.diffuse_color = (*PLAIN["painted_" + colours[0]][0], 1)
    return m


# ---------- guides: curves that one edits, and the objects that show what the nodes make of them
def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def guide(name, points, closed, coll, **attributes):
    """One curve through these points; `attributes` are numbers, one for each point."""
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([len(points)])
    cd.attributes["position"].data.foreach_set("vector", np.asarray(points, np.float32).ravel())
    (cd.attributes.get("cyclic") or cd.attributes.new("cyclic", "BOOLEAN", "CURVE")).data[0].value = bool(closed)
    for k, v in attributes.items():
        v = np.asarray(v)
        whole = v.dtype.kind == "i"
        cd.attributes.new(k, "INT" if whole else "FLOAT", "POINT").data.foreach_set("value", v.astype(np.int32 if whole else np.float32))
    o = bpy.data.objects.new(name, cd)
    o.show_in_front = True
    coll.objects.link(o)
    return o


def shown(name, coll, nodes, called, data=None, **inputs):
    """An object without a shape of its own: its nodes make it. Not to be clicked, so that a click finds the guide."""
    o = bpy.data.objects.new(name, data or bpy.data.meshes.new(name))
    coll.objects.link(o)
    m = o.modifiers.new(called, "NODES")
    m.node_group = nodes
    put(o, **inputs)
    o.hide_select = True
    return o


def put(o, **inputs):
    """Inputs of an object's nodes; `Road_Pressed_Flat` is the input "Road Pressed Flat"."""
    for k, v in inputs.items():
        set_input(o.modifiers[0], k.replace("_", " "), v)
    o.update_tag()  # or Blender does not notice, and what lies on it is measured on how it was before


def dropped(points, bvh, lift=0.0):
    """Points of the map, each on the ground below it."""
    out = []
    for x, y in points:
        at = bvh.ray_cast(Vector((x, y, 5000.0)), Vector((0, 0, -1)), 10000.0)[0] or bvh.find_nearest(Vector((x, y, 0.0)))[0]
        out.append((x, y, at.z + lift if at else 0.0))
    return out


def area(name, points, ground, bvh, nodes, mat, guides, coll, **inputs):
    s = guide(f"Area_{name}_Outline", dropped(points, bvh, 0.04), True, guides)
    s["surface"] = mat
    return shown(f"Area_{name}", coll, nodes, "Area", Outline_Spline=s, Terrain=ground, Surface_Material=material(mat), **inputs)


# Height, thickness, how deep in the ground, material.
WALL = {"Steel": (1.05, 0.24, 0.35, "barrier_rail"), "Concrete": (1.2, 0.36, 0.4, "barrier_wall"), "TyreWall": (1.0, 0.85, 0.3, "barrier_tyre"),
        "Fence": (3.2, 0.18, 0.4, "barrier_fence"), "PostRail": (1.3, 0.22, 0.35, "barrier_wood")}


def wall(name, points, closed, kind, ground, bvh, nodes, guides, coll):
    s = guide(f"Wall_{name}_Line", dropped(points, bvh), closed, guides)
    s["kind"] = kind
    high, thick, deep, mat = WALL[kind]
    return shown(f"Wall_{name}", coll, nodes, "Wall", Barrier_Spline=s, Ground_Target=ground, Height=high, Thickness=thick, Embed_Depth=deep, Barrier_Material=material(mat))
