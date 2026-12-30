"""blender -b --factory-startup --python shelf.py -- own|kit kit.blend OUT.blend PICTURES MODEL.py ...        (called by ../models.py)

Runs model files with the builder in shapes.py and puts each into a Blender file as "NAME best" and "NAME middle". `own`: a new file with
these alone. `kit`: the box of models itself, with these added or renewed and all others as they were. Then a picture of each from six sides,
beside a person of 1.75 m and a rule of whole metres."""

import json
import math
import os
import runpy
import sys

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shapes import Shapes  # noqa: E402

HOW, BOX, OUT, PICTURES, *FILES = sys.argv[sys.argv.index("--") + 1 :]
CELL = (760, 470)

if HOW == "kit":
    bpy.ops.wm.open_mainfile(filepath=BOX)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(BOX, link=False) as (there, here):
        here.materials = [m for m in there.materials if m.startswith("kit ")]
KIT = {m.name[4:]: m for m in bpy.data.materials if m.name.startswith("kit ")}

told, made, whose = {}, [], {}


def one(name, its, folder, *kind):
    pair = {}
    for what in ("best", "middle"):
        b = Shapes(name, what == "best", KIT, folder)
        its["make"](b, *kind)
        if not b.f:
            raise ValueError("it made no face")
        old = bpy.data.objects.get(f"{name} {what}")
        if old:
            me = old.data
            bpy.data.objects.remove(old)
            if not me.users:
                bpy.data.meshes.remove(me)
        o = b.object(what)
        o.name = f"{name} {what}"
        o.use_fake_user, o["repeat_m"], o["front_m"] = True, float(its.get("REPEAT", 0)), float(its.get("FRONT", 0))
        co = [v.co for v in o.data.vertices]
        lo, hi = ([f(c[k] for c in co) for k in range(3)] for f in (min, max))
        pair[what] = o
        told.setdefault(name, {})[what] = dict(faces=len(o.data.polygons), triangles=sum(len(p.vertices) - 2 for p in o.data.polygons), low=[round(v, 2) for v in lo], high=[round(v, 2) for v in hi], faults=b.faults())
    told[name]["repeat"] = float(its.get("REPEAT", 0))
    told[name]["near"] = float(its.get("NEAR", 5 if told[name]["best"]["high"][2] < 5.5 else 30))
    made.append((name, pair))


for file in FILES:
    stem = os.path.splitext(os.path.basename(file))[0]
    its = runpy.run_path(file)
    # KINDS: one file, several models of the same form, {"tyre_wall_belt_red": "red", ...}; the word is given to make(b, word).
    for name, *kind in its["KINDS"].items() if "KINDS" in its else [(stem,)]:
        if name in whose:
            raise SystemExit(f"{name}: {whose[name]}.py and {stem}.py both make it; leave it in one of them")
        whose[name] = stem
        try:
            one(name, its, os.path.join(os.path.dirname(file), "textures"), *kind)
        except Exception as e:  # one bad file must not cost the others
            told[name] = dict(error=f"{type(e).__name__}: {e}")
            if os.environ.get("CIRCUIT_DEBUG"):
                raise
for m in [m for m in bpy.data.meshes if not m.users]:
    bpy.data.meshes.remove(m)
for m in [m for m in bpy.data.materials if not m.users or (not m.name.startswith("kit ") and not any(m.name in o.data.materials for o in bpy.data.objects))]:
    bpy.data.materials.remove(m)
for i in [i for i in bpy.data.images if not i.users]:
    bpy.data.images.remove(i)
for i in bpy.data.images:  # no folder of this machine stays in the file
    i.filepath = ""
    for q in i.packed_files:
        q.filepath = "//" + os.path.basename(q.filepath or i.name)
bpy.ops.wm.save_as_mainfile(filepath=f"{PICTURES}/plain.blend", compress=False, copy=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(OUT), compress=True)
with open(f"{PICTURES}/models.json", "w") as f:
    json.dump(told, f, indent=1)

# ---------- the pictures: a scene of their own, never saved
S = bpy.context.scene
r = S.render
r.engine, r.resolution_x, r.resolution_y, r.image_settings.file_format = "BLENDER_EEVEE", *CELL, "JPEG"
S.eevee.taa_render_samples, S.eevee.use_raytracing = 32, True
S.view_settings.view_transform = "Khronos PBR Neutral"
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy, sun.data.angle, sun.rotation_euler = 4.0, 0.01, (math.radians(48), 0, math.radians(145))
S.collection.objects.link(sun)
w = bpy.data.worlds.new("sky")
S.world, w.use_nodes = w, True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.42, 0.55, 0.75, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.75
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
S.collection.objects.link(cam)
S.camera, cam.data.clip_end = cam, 5000


def plain(name, x, y, z, colour):
    b = Shapes(name, True)
    b.paint("show " + name, colour)
    b.box(x, y, z, "show " + name)
    o = b.object("shown")
    S.collection.objects.link(o)
    return o


def person(x, y):
    b = Shapes("person", True)
    b.paint("show shirt", (0.8, 0.28, 0.03))
    b.paint("show legs", (0.06, 0.08, 0.16))
    b.paint("show skin", (0.55, 0.33, 0.23))
    for s in (-0.1, 0.1):
        b.tube([(s, 0, 0), (s, 0, 0.85)], "show legs", 0.085, 8)
        b.tube([(2.5 * s, 0, 1.42), (2.7 * s, 0, 0.8)], "show shirt", 0.045, 6)
    b.box((-0.2, 0.2), (-0.12, 0.12), (0.85, 1.45), "show shirt")
    b.tube([(0, 0, 1.45), (0, 0, 1.75)], "show skin", 0.1, 8)
    o = b.object("shown")
    o.location = (x, y, 0)
    S.collection.objects.link(o)
    return o


def shoot(name, eye, aim, flat=None, lens=35.0):
    d = Vector(aim) - Vector(eye)
    cam.location = eye
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler() if abs(d.x) + abs(d.y) > 1e-3 else (0, 0, math.pi)
    cam.data.type = "ORTHO" if flat else "PERSP"
    if flat:
        cam.data.ortho_scale = flat
    cam.data.lens = lens
    r.filepath = f"{PICTURES}/{name}.jpg"
    bpy.ops.render.render(write_still=True)


wide = CELL[0] / CELL[1]
floor = plain("floor", (-900, 900), (-900, 900), (-0.6, -0.02), (0.16, 0.2, 0.11))
for name, pair in made:
    t, repeat = told[name]["best"], told[name]["repeat"]
    # A piece for rows is shown as one: with its neighbours.
    many = max(1, round(min(3, 14 / repeat))) if repeat else 1
    here = []
    for what in ("best", "middle"):
        for k in range(many):
            o = bpy.data.objects.new("shown", pair[what].data)
            o["tint"] = [1.0, 1.0, 1.0]
            o.location.x = (k - (many - 1) / 2) * repeat
            S.collection.objects.link(o)
            here.append((what, o))
    lo, hi = Vector(t["low"]), Vector(t["high"])
    lo.x, hi.x = lo.x - (many - 1) / 2 * repeat, hi.x + (many - 1) / 2 * repeat
    c, size = (lo + hi) / 2, hi - lo
    c.z = max(hi.z, 1.75) / 2
    extra = [person(lo.x - 0.9, hi.y - 0.2)]
    n = max(1, math.ceil(size.x))
    step = 1 if n < 30 else 5
    for k in range(0, n, step):
        extra.append(plain(f"rule {k // step % 2}", (hi.x - k, hi.x - k - step), (hi.y + 0.5, hi.y + 0.7), (0, 0.06), ((0.9, 0.9, 0.9), (0.02, 0.02, 0.02))[k // step % 2]))

    def show(level):
        for what, o in here:
            o.hide_render = what != level

    show("best")
    far = 400
    tall = max(hi.z, 1.8)
    shoot(f"{name}.front", (c.x - 0.3, far, c.z), (c.x - 0.3, 0, c.z), max(size.x + 3, tall * 1.15 * wide))
    shoot(f"{name}.side", (far, c.y, c.z), (0, c.y, c.z), max(size.y + 2.4, tall * 1.15 * wide))
    shoot(f"{name}.above", (c.x, c.y, far), (c.x, c.y, 0), max(size.x + 3, (size.y + 3) * wide))
    big = max(size.length, 2.5, 1.62 * tall)
    a = Vector((-0.55, 0.72, 0.42)).normalized()
    aim = Vector((c.x, c.y, tall * 0.5))
    shoot(f"{name}.corner", aim + a * big * 1.12, aim)
    # As it is really seen: eyes at 1.5 m, so far away as one comes to it. No face may show here.
    near = told[name]["near"]
    eye = Vector((lo.x + 0.3 * min(size.x, 2 * near), hi.y + near * 0.85, 1.5))
    toward = Vector((min(hi.x, lo.x + 0.3 * min(size.x, 2 * near) + near * 0.5), c.y, min(tall * 0.45, near * 0.45 + 1.0)))
    r.resolution_x, r.resolution_y = 1440, 890
    shoot(f"{name}.road", eye, toward, lens=22 if tall > near else 28)
    r.resolution_x, r.resolution_y = CELL
    show("middle")
    shoot(f"{name}.middle", aim + a * big * 1.12, aim)
    for o in [o for _, o in here] + extra:
        bpy.data.objects.remove(o)
print("| shown", len(made))
