"""blender -b --factory-startup --python lay_tile.py -- BUILD_FOLDER kit.blend models.blend OUT.blend        (called by ../lay.py)

A piece of a long road as a live Blender file: guides, points and outlines out of lay.npz and lay.json, from which Geometry Nodes make road, land, paint, rails, bridges, streets, houses and trees.
x east, y north, z up, metres, zero = the tile's zero."""

import collections
import json
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FOLDER, BOX, OWN, OUT = sys.argv[sys.argv.index("--") + 1 :][:4]
T0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
import looks  # noqa: E402
import nodes as G  # noqa: E402
import tile_nodes as T  # noqa: E402
from graph import set_input  # noqa: E402
from parts import collection, guide, material, put, shown  # noqa: E402
from raised import Raised  # noqa: E402


def say(*a):
    print("| " + " ".join(str(v) for v in a), flush=True)


D = np.load(os.path.join(FOLDER, "lay.npz"))
TOLD = json.load(open(os.path.join(FOLDER, "lay.json"), encoding="utf-8"))
scene = bpy.context.scene
scene.name = f"{TOLD['way']} {TOLD['tile']}"
rng = np.random.default_rng(5)

# ---------- collections
SP = collection("00_Guides")
GUIDE = {n: collection("Guides: " + n, SP) for n in ("paint", "walls", "streets")}
ROADS, LAND, HELP = collection("01_Road"), collection("02_Land"), collection("Helpers (never drawn)")
PAINT, WALLS, THINGS, BRIDGES = collection("03_Paint"), collection("04_Rails_and_Walls"), collection("05_Signs_Gantries_Things"), collection("06_Bridges")
UNDERS, OVERS, TUBES = collection("Bridges under the road", BRIDGES), collection("Bridges over the road", BRIDGES), collection("Tunnels", BRIDGES)
PLANTS, STREETS, HOUSES = collection("07_Trees"), collection("08_Streets"), collection("09_Houses")
VIEW, MODELS = collection("10_Cameras_and_Sun"), collection("11_Models (hidden)")
FLOOR, INSIDE = collection("Road on the ground", HELP), collection("Road in tunnels", HELP)
FAR = collection("Far land, no part of the tile", LAND)
BESIDE = collection("Land round the tile, others make it", LAND)
GROUNDS = collection("Ground of another kind", LAND)


def host(name, coll, group, data=None, **inputs):
    o = shown(name, coll, group, group.name, data, **inputs)
    o.hide_select = False
    o["tint"] = [1.0, 1.0, 1.0]
    return o


def curves(name, points, count, wide, coll):
    """Many open lines in one guide, each with one width or one at each of its points."""
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([int(v) for v in count])
    cd.attributes["position"].data.foreach_set("vector", np.asarray(points, np.float32).ravel())
    cd.attributes.new("width", "FLOAT", "POINT").data.foreach_set("value", np.asarray(wide, np.float32) if len(wide) == len(points) else np.repeat(np.asarray(wide, np.float32), count))
    o = bpy.data.objects.new(name, cd)
    o.show_in_front = True
    coll.objects.link(o)
    return o


# ---------- materials
looks.PICTURES = TOLD.get("pictures", "")
looks.asphalt(material("road"))
looks.paint(material("road_line"))
looks.paint(material("road_line_yellow"), (0.72, 0.5, 0.05, 1))
looks.land(material("grass"), os.path.join(FOLDER, TOLD["ground"]["file"]), TOLD["ground"]["box"])
looks.land(material("verge"), os.path.join(FOLDER, TOLD["ground"]["file"]), TOLD["ground"]["box"], crumbs=True)
looks.loose(material("gravel"))
looks.concrete(material("concrete"))

# ---------- the road: one guide for each stretch
ROAD, FLATTEN, STREET, BARRIER, PLANT, TOGETHER = G.road(material), G.asphalt(), G.streets(), G.barrier(material("barrier_rail")), G.plants(), G.together()
GROUND_ROAD, TUBE_ROAD = T.on_the_ground(), T.in_the_tunnels()
guides, surfaces = [], []
for k in range(TOLD["roads"]):
    r = D[f"road_{k}"]
    one = np.ones(len(r), np.float32)
    s = guide(f"Road_{k + 1}_Line", r[:, :3], False, SP, bank_deg=r[:, 3], width_left=r[:, 4], width_right=r[:, 5], bridge=r[:, 6], tone=r[:, 7], concrete=r[:, 8], crown=0 * one, verge_left=r[:, 9] - 0.4, verge_right=r[:, 10] - 0.4, verge_lift_left=r[:, 11], verge_lift_right=r[:, 12], kerb_left=0 * one, kerb_right=0 * one)
    s.data.attributes.new("tube", "FLOAT", "POINT").data.foreach_set("value", D[f"road_{k}_tube"].astype(np.float32))
    o = shown(f"Road_{k + 1}", ROADS, ROAD, "Road", Spline=s, Verge_Material=material("verge"), Edge_White_Lines=False, Kerb_Width=0.4, Smooth_Bank=0, Segment_Length=2.0)
    shown(f"Road_{k + 1}_On_The_Ground", FLOOR, GROUND_ROAD, "On the ground", Road_Surface=o)
    if D[f"road_{k}_tube"].any():
        shown(f"Road_{k + 1}_In_Tunnels", INSIDE, TUBE_ROAD, "In tunnels", Road_Surface=o)
    guides.append(s)
    surfaces.append(o)
say("road:", ", ".join(f"{len(D[f'road_{k}'])} control points" for k in range(TOLD["roads"])))

# ---------- the land
count = D["land_count"]
starts = np.r_[0, np.cumsum(count)[:-1]]


def land_mesh(name, faces, coll):
    """Some faces of the land as a mesh of their own, with the points they need."""
    n = count[faces]
    which = np.repeat(starts[faces] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
    corners = D["land_corners"][which]
    used, corners = np.unique(corners, return_inverse=True)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(used))
    me.vertices.foreach_set("co", D["land_points"][used].astype(np.float32).ravel())
    me.loops.add(len(corners))
    me.loops.foreach_set("vertex_index", corners.astype(np.int32))
    me.polygons.add(len(n))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(n)[:-1]].astype(np.int32))
    me.materials.append(material("grass"))
    me.update(calc_edges=True)
    me.validate()
    me.shade_smooth()
    me.attributes.new("own_z", "FLOAT", "POINT").data.foreach_set("value", D["land_points"][used, 2].astype(np.float32))
    me.attributes.new("free", "FLOAT", "POINT").data.foreach_set("value", D["land_free"][used].astype(np.float32))
    me.attributes.new("under", "FLOAT", "POINT").data.foreach_set("value", D["land_under"][used].astype(np.float32))
    o = bpy.data.objects.new(name, me)
    coll.objects.link(o)
    o.modifiers.new("Land_To_The_Road", "NODES").node_group = LAND_NODES
    put(o, Road_Surfaces=FLOOR)
    under = o.modifiers.new("Free_Under_Bridges", "NODES")
    under.node_group = FREE
    set_input(under, "Roads", FLOOR)
    o.hide_select = True
    return o


LAND_NODES, FREE = G.land(), T.free_ground()
mine = D["land_mine"]
land = land_mesh("Land", np.flatnonzero(mine), LAND)
beyond = land_mesh("Land_Of_The_Neighbours", np.flatnonzero(~mine), BESIDE) if (~mine).any() else None
say(f"land: {mine.sum()} faces, {(count[mine] == 4).mean() * 100:.0f} % of them quads; {(~mine).sum()} of the neighbours', to look at")

# ---------- the far land: hills and woods to the horizon, nothing of it measured nearer than some metres
if "far_points" in D:
    me = bpy.data.meshes.new("Far_Land")
    f = D["far_faces"].astype(np.int32)
    me.vertices.add(len(D["far_points"]))
    me.vertices.foreach_set("co", D["far_points"].astype(np.float32).ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
    names = ["", *sorted(set(TOLD["far_kinds"].values()))]
    for n in names:
        me.materials.append(looks.far("far_" + (n or "meadow"), n))
    number = np.zeros(256, np.int32)
    for k, n in TOLD["far_kinds"].items():
        number[int(k)] = names.index(n)
    me.polygons.foreach_set("material_index", number[D["far_kind"]])
    me.update(calc_edges=True)
    me.shade_smooth()
    o = bpy.data.objects.new("Far_Land", me)
    FAR.objects.link(o)
    o.hide_select = True

# ---------- bridges and tunnels
raised = Raised(TOLD, host, lambda k: guides[k - 1], lambda k, along: along, ROAD, SP)
spans = raised.bridges(UNDERS)
raised.tunnels(TUBES)
if TOLD["tunnels"]:
    say(f"tunnels: {len(TOLD['tunnels'])}")

# What stands on something asks one of these: the ground with road and bridges, or the ground alone with what of the road lies on it.
whole = host("Helper_Ground_Whole", HELP, TOGETHER, Terrain=land, Road_Surfaces=BESIDE) if beyond else land  # woods and streets do not end where another tile's land begins
if TOLD["tunnels"]:  # a lid that comes out of the ground is ground for what stands on it
    whole = host("Helper_Ground_And_Lids", HELP, TOGETHER, Terrain=whole, Road_Surfaces=TUBES)
inside = host("Helper_Road_In_Tunnels", HELP, TOGETHER, Road_Surfaces=INSIDE) if TOLD["tunnels"] else None
upper = host("Helper_Ground_And_Road", HELP, TOGETHER, Terrain=whole, Road_Surfaces=ROADS)
if TOLD["bridges"]:
    decks = host("Helper_Ground_Road_Bridges", HELP, TOGETHER, Terrain=upper, Road_Surfaces=UNDERS)
else:
    decks = upper
lower = host("Helper_Ground_Below", HELP, TOGETHER, Terrain=whole, Road_Surfaces=FLOOR)
top = host("Helper_On_Bridges_Over_The_Road", HELP, TOGETHER, Terrain=upper, Road_Surfaces=OVERS) if TOLD["overs"] else upper
beneath = {}  # for each road: the ground with this road and its own bridges, and none of the other roads' bridges


def under_a_deck(points, k):
    """What runs over each of the places beside road `k`, given with the height of its own road there: 0 nothing, 1 a bridge of another road, 2 a bridge of the same road, which comes round and crosses itself.
    Asked from above, what stands there would stand on that bridge."""
    p = np.asarray(points, float)
    out = np.zeros(len(p), int)
    for j in range(TOLD["roads"]):
        r = D[f"road_{j}"]
        r = r[r[:, 6] > 0.01]
        for a in range(0, len(p) if len(r) else 0, 500):
            q = p[a : a + 500]
            far = np.hypot(q[:, None, 0] - r[None, :, 0], q[:, None, 1] - r[None, :, 1])
            on = ((far < r[None, :, 4:6].max(2) + 3) & (r[None, :, 2] > q[:, 2:3] + 3)).any(1)
            out[a : a + 500] = np.maximum(out[a : a + 500], on * (2 if j == k else 1))
    return out


def ground_of(k, over):
    """What stands beside road `k` asks this one where a bridge goes over it."""
    if over == 2:
        return lower
    if k not in beneath:
        own = collection(f"Road {k + 1} and its bridges", HELP)
        for o in [surfaces[k], *FLOOR.objects, *(o for o, w in spans if w["stretch"] == k + 1)]:
            own.objects.link(o)
        beneath[k] = host(f"Helper_Ground_Below_The_Bridges_Over_Road_{k + 1}", HELP, TOGETHER, Terrain=whole, Road_Surfaces=own)
    return beneath[k]


def close(line, step=1.0):
    """A line's places with their heights, one every so many metres."""
    p = np.asarray(line, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 2))
    return np.stack([np.interp(t, s, p[:, c]) for c in range(3)], 1)


pressed = [host(f"Helper_Asphalt_{k + 1}_Pressed_Flat", HELP, FLATTEN, Road_Surface=o) for k, o in enumerate(surfaces)]
PRESSED = collection("Pressed flat", HELP)
for o in FLOOR.objects:
    host("Helper_" + o.name + "_Flat", PRESSED, FLATTEN, Road_Surface=o)
floor_flat = host("Helper_All_Asphalt_Pressed_Flat", HELP, TOGETHER, Road_Surfaces=PRESSED)

# ---------- bridges over the road: their street, slab and pillars
looks.asphalt(material("street"), plain=True)
looks.asphalt(material("street_pale"), plain=True, colour=(0.42, 0.385, 0.33))
if TOLD["pillars"]:
    raised.pillars("Bridge_Pillars", UNDERS, TOLD["pillars"], lower)
for _, line, side in raised.overs(OVERS, upper):
    TOLD["walls"].append({"what": "bridge_parapet", "line": line, "stretch": 1, "on": "over", "faces": "away" if side == "Left" else "road"})
if TOLD["overs"]:
    say(f"bridges over the road: {len(TOLD['overs'])}")

# ---------- paint
def in_a_tunnel(points):
    """Which places, given with their heights, lie on the road of a tunnel."""
    p, out = np.asarray(points, float), np.zeros(len(points), bool)
    for j in range(TOLD["roads"]):
        t = D[f"road_{j}_tube"] > 0.5
        for a, b in zip(*(np.flatnonzero(np.diff(np.r_[0, t.astype(int), 0]))[i::2] for i in (0, 1))) if t.any() else ():
            q = close(D[f"road_{j}"][a:b, :3])
            wide = D[f"road_{j}"][a:b, 4:6].max() + 1
            for i in range(0, len(p), 500):
                d = np.hypot(p[i : i + 500, None, 0] - q[None, :, 0], p[i : i + 500, None, 1] - q[None, :, 1])
                d[:, [0, -1]] += wide - 0.3  # beyond its mouths it is none
                out[i : i + 500] |= ((d < wide) & (np.abs(p[i : i + 500, 2:3] - q[None, :, 2]) < 1.5)).any(1)
    return out


def parted_strokes(points, count, wide):
    """The strokes, and by themselves those pieces of them that lie below a bridge or in a tunnel: (where, points, how many in each, widths), where: 0 in the open, 1 below, 2 in a tunnel."""
    below = np.where(in_a_tunnel(points), 2, under_a_deck(points, -1) > 0).astype(int)
    ends = np.r_[0, np.cumsum(count)].astype(int)
    some = {0: [], 1: [], 2: []}
    for a, b in zip(ends, ends[1:]):
        low = below[a:b]
        if low.any() and not low.all():  # a piece goes on to the first place that is free again, and there the next one begins
            low = np.maximum.reduce([low, np.r_[low[1:], 0], np.r_[0, low[:-1]]])
        cuts = [0, *(np.flatnonzero(np.diff(low)) + 1), b - a]
        for i, j in zip(cuts, cuts[1:]):
            q = np.arange(a + i, a + min(j + 1, b - a))
            if len(q) > 1:
                some[int(low[i])].append(q)
    return [(k, points[np.concatenate(v)], np.array([len(q) for q in v]), wide[np.concatenate(v)]) for k, v in some.items() if v]


LINES = T.paint_lines(material("road_line"))
for i, c in enumerate(TOLD["paints"]):
    for below, q, n, wide in parted_strokes(D[f"paint_{c}"], D[f"paint_{c}_count"], D[f"paint_{c}_wide"]):
        name = ("Paint_", "Paint_Below_", "Paint_In_Tunnels_")[below] + c
        s = curves(name + "_Strokes", q, n, wide, GUIDE["paint"])
        host(name, PAINT, LINES, Strokes=s, Roads=(ROADS, FLOOR, INSIDE)[below], Lift=0.003 if c == "seam" else 0.006, Material=material({"white": "road_line", "seam": "patch"}.get(c, "road_line_" + c)))
    say(f"paint, {c}: {len(D[f'paint_{c}_count'])} strokes")

# ---------- ground of another kind beside the road
SHEET = T.ground_sheets()
KIND = {"asphalt": "street", "yard": "street", "concrete": "concrete", "slab": "concrete", "gravel": "gravel", "water": "water"}  # everything else is bare earth
looks.earth(material("earth"))
looks.water(material("water"))
by_kind = collections.defaultdict(list)
for i, what in enumerate(TOLD["grounds"]):
    if len(D[f"ground_{i}"]):
        by_kind[KIND.get(what, "earth")].append(i)
for what, some in by_kind.items():
    many = [(D[f"ground_{i}"], D[f"ground_{i}_corners"], D[f"ground_{i}_count"]) for i in some]
    ahead = np.r_[0, np.cumsum([len(p) for p, *_ in many])]
    me = bpy.data.meshes.new("grounds")
    c = np.concatenate([n + a for (_, n, _), a in zip(many, ahead)]).astype(np.int32)
    p, n = np.concatenate([p for p, *_ in many]), np.concatenate([n for *_, n in many])
    me.vertices.add(len(p))
    me.vertices.foreach_set("co", np.c_[p, np.full(len(p), 500.0)].astype(np.float32).ravel())
    me.loops.add(len(c))
    me.loops.foreach_set("vertex_index", c)
    me.polygons.add(len(n))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(n)[:-1]].astype(np.int32))
    me.update(calc_edges=True)
    me.validate()
    host(f"Ground_{what}", GROUNDS, SHEET, me, Ground=lower, Material=material(what))
if by_kind:
    say("ground of another kind:", ", ".join(f"{len(v)} {k}" for k, v in by_kind.items()))

# ---------- streets round about
kinds = np.array(TOLD["streets_of"])
ends = np.r_[0, np.cumsum(D["streets_count"])].astype(int)
for i, of in enumerate(sorted(set(kinds))):
    on = np.flatnonzero(kinds == of)
    p = np.concatenate([D["streets"][ends[j] : ends[j + 1]] for j in on])
    s = curves(f"Streets_{of}_Middle", np.c_[p, np.full(len(p), 500.0)], D["streets_count"][on], D["streets_wide"][on], GUIDE["streets"])
    host(f"Streets_{of}", STREETS, STREET, Middle_Lines=s, Ground=lower, Road_Pressed_Flat=floor_flat, Lift=0.05 + 0.01 * i, Step=3.0, Material=material({"road": "street", "road_pale": "street_pale"}.get(of, of)))

# ---------- models
KIT = {}
for box in (BOX, OWN):
    if not os.path.isfile(box):
        continue
    with bpy.data.libraries.load(box, link=False) as (there, here):
        here.objects = list(there.objects)
    fresh = {}
    for o in here.objects:
        name, _, what = o.name.split(".")[0].rpartition(" ")
        if what in ("best", "middle"):
            fresh.setdefault(name, {})[what] = o
    for name, two in fresh.items():
        KIT[name] = {"best": two.get("best") or two["middle"], "middle": two.get("middle") or two["best"]}
strange = collections.Counter()


def keepsake(name):
    """Best and simpler model of a name; a plain box stands in for one that nobody made yet."""
    if name not in KIT:
        me = bpy.data.meshes.new(name)
        v = [(x, y, z) for z in (0, 1) for x, y in ((-0.5, -0.1), (0.5, -0.1), (0.5, 0.1), (-0.5, 0.1))]
        me.from_pydata(v, [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        me.materials.append(material("stand_in"))
        o = bpy.data.objects.new(name + " stands in", me)
        o["repeat_m"] = 1.0
        KIT[name] = dict(best=o, middle=o)
        strange[name] += 0
    r = [KIT[name][k] for k in ("best", "middle")]
    for o in r:
        if o.name not in MODELS.objects:
            MODELS.objects.link(o)
    return r


def tall(name):
    b = np.array([c[:] for c in keepsake(name)[0].bound_box])
    return b.min(0), b.max(0)


# ---------- rails and walls
made = collections.Counter()
for i, w in enumerate(TOLD["walls"]):
    name = w["what"]
    if w.get("on") == "bridge" and name + "_bridge" in KIT:  # its posts stand on plates there
        name += "_bridge"
    if name not in KIT:
        strange[name] += 1
    best, middle = keepsake(name)
    top_ = tall(name)[1][2]
    high = w["high_m"] / top_ if "high_m" in w and top_ > 0.5 and name in KIT else 1.0
    s = guide(f"Wall_{i + 1:02d}_{name}_Line", w["line"], False, GUIDE["walls"], **({"lift": w["lift"]} if "lift" in w else {}))
    k = w["stretch"] - 1
    over = under_a_deck(close(w["line"]), k).max()
    stands_on = inside if w.get("in") else top if w.get("on") == "over" else ground_of(k, over) if over else decks
    long = float(best.get("repeat_m") or 0) or float(tall(name)[1][0] - tall(name)[0][0])
    o = host(f"Wall_{i + 1:02d}_{name}", WALLS, BARRIER, Barrier_Spline=s, Ground_Target=stands_on, Show_Box=False, Piece=best, Piece_In_The_Viewport=middle, Piece_Length=long, Road_Pressed_Flat=pressed[k], Even_Height=2,
             Segment_Length=4.0, Turn_Round=w.get("faces") == "away", Set_Back=float(best.get("front_m") or 0), Piece_Height=high)
    made[name] += 1
say("rails and walls:", ", ".join(f"{n} {k}" for k, n in made.items()) or "none")


# ---------- single things, trees: a point each
def planted(called, coll, model, at, shape, above=None, follow=True, on=None):
    best, middle = keepsake(model)
    me = bpy.data.meshes.new(called)
    me.vertices.add(len(at))
    me.vertices.foreach_set("co", np.asarray(at, np.float32).ravel())
    four = np.zeros((len(at), 4, 4), np.float32)
    four[:, 3, 3] = 1
    four[:, :3, :3] = shape
    me.attributes.new("shape", "FLOAT4X4", "POINT").data.foreach_set("value", four.transpose(0, 2, 1).ravel())
    me.attributes.new("above_ground", "FLOAT", "POINT").data.foreach_set("value", np.asarray(np.zeros(len(at)) if above is None else above, np.float32))
    light = rng.uniform(0.82, 1.08, (len(at), 1)) * rng.uniform(0.94, 1.06, (len(at), 3)) if coll == PLANTS else np.ones((len(at), 3))
    if some := TOLD.get("tints", {}).get(model):  # each plant is one of the greens that its kind has here
        often = np.cumsum([q[0] for q in some])
        light *= np.array([q[1:] for q in some])[np.searchsorted(often / often[-1], rng.random(len(at)) * 0.999999)]
    me.attributes.new("tint", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", light.astype(np.float32).ravel())
    me.update()
    return host(called, coll, PLANT, me, Best=best, In_The_Viewport=middle, Ground=on or decks, Follow_The_Ground=follow)


def turned(degrees, size=(1, 1, 1)):
    """Shapes of things whose front looks `degrees` clockwise from the north; a model's front looks along its y."""
    a = np.radians(np.asarray(degrees, float))
    c, s = np.cos(a), np.sin(a)
    m = np.zeros((len(a), 3, 3))
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1], m[:, 2, 2] = c, s, -s, c, 1
    return m * np.asarray(size, float).reshape(-1, 1, 3)


def away(q, metres):
    """Which places are further than so many metres from the road's line."""
    where = D["line"][:: max(1, len(D["line"]) // 400)]
    return np.min([np.hypot(*(np.asarray(q)[:, :2] - p).T) for p in where], 0) > metres


rows = collections.defaultdict(list)
for t in TOLD["things"]:
    rows[t["what"]].append(t)
for name, some in sorted(rows.items()):
    if name not in KIT:
        strange[name] += len(some)
    lo, hi = tall(name)
    size = np.ones((len(some), 3))
    for i, t in enumerate(some):
        if "size" in t:  # width, depth, height as they are in the real one
            size[i] = [w / max(h, 1e-3) if w else 1 for w, h in zip([*t["size"], 0, 0, 0][:3], (*(hi - lo)[:2], hi[2] if hi[2] > 0.3 else 1e9))]
            if hi[2] <= 0.3:  # what lies in the ground is as thick as it is
                size[i][2] = 1
        elif "high_m" in t:
            size[i] = t["high_m"] / max(hi[2], 1e-3)
    off = away([t["at"] for t in some], 150)
    low = [(t["stretch"], 3) if t.get("in") else (t["stretch"], int(under_a_deck([t["at"]], t["stretch"] - 1)[0])) if "stretch" in t else (0, 0) for t in some]
    low = [(k, over) if over else (0, 0) for k, over in low]
    for far_off, (k, over) in sorted(set(zip(off.tolist(), low))):
        on = np.array([i for i in range(len(some)) if off[i] == far_off and low[i] == (k, over)])
        o = planted("Things_" + name + ("_Far" if far_off else "") + (f"_In_Tunnel_{k}" if over == 3 else f"_Below_{k}" if k else ""), THINGS, name, [some[i]["at"] for i in on], turned([some[i]["turn"] for i in on], size[on]), [some[i].get("up_m", 0.0) for i in on],
                    on=inside if over == 3 else ground_of(k - 1, over) if k else None)
        put(o, Lie_On_The_Ground=bool(hi[2] < 0.12))
        if far_off:
            put(o, Best=keepsake(name)[1])
say("things:", ", ".join(f"{len(v)} {k}" for k, v in sorted(rows.items())) or "none")

tree = D["trees"]
if len(tree):
    kind = D["trees_kind"]
    names = TOLD["trees_of"]
    far = away(tree, 90)
    told = []
    for i, name in enumerate(names):
        lo, hi = tall(name)
        for off in (False, True):
            on = np.flatnonzero((kind == i) & (far == off))
            if not len(on):
                continue
            h, w = tree[on, 2] / hi[2], tree[on, 3] * 2 / np.mean(hi[:2] - lo[:2])
            w = np.clip(w, 0.6 * h, 1.7 * h)
            size = np.stack([w, w, h], 1)
            o = planted(f"Trees_{name}" + ("_Far" if off else ""), PLANTS, name, np.c_[tree[on, :2], np.zeros(len(on))], turned(rng.uniform(0, 360, len(on)), size), on=lower)
            if off:
                put(o, Best=keepsake(name)[1])
            told.append(f"{len(on)} {name}{' far off' if off else ''}")
    say("trees:", ", ".join(told))
if strange:
    say("no model yet, a box stands in: " + ", ".join(f"{k} ({v})" for k, v in strange.items()))

# ---------- houses
if TOLD["houses"]:
    v, f, foot, wall, roof = [], [], [], [], []
    for one in TOLD["houses"]:
        number = {}
        light = np.array(one["colour"]) / 255
        light = np.where(light <= 0.04045, light / 12.92, ((light + 0.055) / 1.055) ** 2.4)
        plaster = one["wall"]
        for r in one["roofs"]:
            q = []
            for p in r[:-1]:
                key = tuple(np.round(p, 2))
                if key not in number:
                    number[key] = len(v)
                    v.append(p)
                    foot.append(one["foot"] - 0.4)
                    wall.append((*plaster, 1))
                    roof.append((*light, 1))
                q.append(number[key])
            if len(set(q)) == len(q) > 2:
                f.append(q)
    me = bpy.data.meshes.new("Houses")
    me.from_pydata(v, [], f)
    me.attributes.new("foot", "FLOAT", "POINT").data.foreach_set("value", np.array(foot, np.float32))
    for n, c in ("wall", wall), ("roof", roof):
        me.attributes.new(n, "FLOAT_COLOR", "POINT").data.foreach_set("color", np.array(c, np.float32).ravel())
    host("Houses", HOUSES, T.under_roofs(looks.skin("house", "house_wall"), looks.skin("house_top", "house_roof")), me)
    q = D["panels"]
    if len(q):
        me = bpy.data.meshes.new("Windows")
        me.from_pydata(q[:, :3], [], [])
        for k, n in enumerate(("turn", "wide", "high", "out"), 3):
            me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", q[:, k].astype(np.float32))
        me.attributes.new("skin", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[q[:, 7:10], np.ones(len(q))].astype(np.float32).ravel())
        me.attributes.new("glass", "FLOAT", "POINT").data.foreach_set("value", q[:, 10].astype(np.float32))
        host("Windows", HOUSES, T.panels(looks.skin("window_frame"), looks.skin("window_glass", rough=0.08)), me)
    say(f"houses: {len(TOLD['houses'])}, windows, doors and shutters on them: {len(q)} boards")


# ---------- cameras, sun, sky
def camera(name, eye, aim, fov=0.85):
    c = bpy.data.cameras.new(name)
    c.sensor_fit = "VERTICAL"
    c.angle_y, c.clip_start, c.clip_end = fov, max(0.1, (Vector(eye) - Vector(aim)).length / 400), 20000
    o = bpy.data.objects.new(name, c)
    VIEW.objects.link(o)
    o.location, o.rotation_euler = eye, (Vector(aim) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    return o


line = D["line"]
middle = Vector((*((line.min(0) + line.max(0)) / 2), float(D["road_0"][:, 2].mean())))
wide = float(np.ptp(line, axis=0).max())
scene.camera = camera("00 whole tile", middle + Vector((-0.35, -0.9, 0.6)) * wide, middle, 0.75)
for s in TOLD["seats"]:
    eye, aim = np.array(s["eye"]) + (0, 0, 1.2), np.array(s["aim"]) + (0, 0, 1.0)
    camera(s["name"], eye, aim)
looks.sky(scene, VIEW)

# ---------- what is seen
r = scene.render
r.resolution_x, r.resolution_y, r.engine = 1920, 1080, "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 32
scene.view_settings.view_transform = "Khronos PBR Neutral"
scene.unit_settings.system = "METRIC"


def layers(lc):
    """A collection, or a layer of the view, and all under it."""
    yield lc
    for c in lc.children:
        yield from layers(c)


for c in layers(HELP):
    for o in c.objects:
        if not any(q in o.users_collection for q in (ROADS, UNDERS)):  # the roads themselves are in a list of the helpers too
            o.hide_viewport = o.hide_render = True
for lc in layers(bpy.context.view_layer.layer_collection):
    if lc.collection == MODELS:
        lc.exclude = True
    if lc.collection in GUIDE.values():
        lc.hide_viewport = True
for o in bpy.data.objects:
    if o.type == "CURVES":
        o.hide_render = True
SP.color_tag = "COLOR_02"
for sc in bpy.data.screens:
    for a in sc.areas:
        for v in a.spaces:
            if v.type == "VIEW_3D":
                v.clip_start, v.clip_end = 0.5, 20000
                v.shading.type, v.shading.color_type = "SOLID", "MATERIAL"
                v.region_3d.view_perspective, v.region_3d.view_location, v.region_3d.view_distance = "PERSP", middle, wide * 1.2
# For whoever makes something else out of the file: where the picture of the ground lies, whom to name, and where its zero is, on earth and on the map that all tiles share.
scene["ground_box"], scene["sources"], scene["place"], scene["zero"] = TOLD["ground"]["box"], json.dumps(TOLD["sources"]), json.dumps(TOLD["place"]), TOLD["zero"]
page = bpy.data.texts.new("Read me")
page.write(f"""{scene.name}: a piece of a long road, made by the circuit skill out of open data. Metres, x east, y north, z up.

Nothing here is baked. Geometry Nodes make everything out of the guides in 00_Guides:
- Road_1_Line, Road_2_Line ...: select one, press Tab, move its points. The land follows, paint and rails stay on the surface.
  Its points have width_left, width_right (from the line to the asphalt's rim, m), bank_deg (+ lifts the right edge), bridge (1: no ground below), tone (how light the asphalt is).
- Paint_Strokes: one line for each painted stroke, with its width. Rails and walls: a line each. Open the eye beside "Guides: ..." to see them.
- A bridge knows from which metre to which it goes, how deep its slab is and how far its caps reach: select it, its modifier has them.
- Trees and things: one point is one of them. The models lie in 11_Models (hidden): change one there, and it changes everywhere.
- Within 40 m of both ends nothing may be moved: there the next pieces join.

Sources (whoever gives this file on has to name them, and to keep to what they ask):
""" + "\n".join(f"- {q.get('what', '')}: {q.get('licence', '')}" for q in TOLD["sources"]) + "\n")
page.cursor_set(0)
bpy.context.view_layer.update()
notes = [(o.name, w.message) for o in scene.objects for m in o.modifiers if m.type == "NODES" for w in m.node_warnings]
if notes:
    say(f"{len(notes)} warnings of the nodes, the first: {notes[0][0]}: {notes[0][1]}")
for o in [o for o in bpy.data.objects if not o.users_collection]:
    bpy.data.objects.remove(o)
for many in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
    for d in [d for d in many if not d.users or (d.users == 1 and d.use_fake_user)]:
        many.remove(d)
bpy.ops.file.pack_all()
for i in bpy.data.images:
    if i.filepath:
        i.filepath = "//" + os.path.basename(i.filepath)
    for q in i.packed_files:
        q.filepath = "//" + os.path.basename(q.filepath)
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
say(f"{len(scene.objects)} objects in {time.time() - T0:.0f} s")
