"""blender -b --factory-startup --python make.py -- CIRCUIT_FOLDER road.npz kit.blend OUT.blend        (called by ../blend.py)

A written circuit as a live Blender file that needs no add-on: curves, points and outlines that Geometry Nodes turn into road,
land, areas, walls, streets, buildings and trees. Everything comes from the circuit's folder and from the box of models, kit.blend.
Blender: x east, y north, z up, metres, zero = the map's zero."""

import collections
import json
import math
import os
import shutil
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.dirname(HERE))
CIRCUIT, ROAD_FILE, BOX, OUT = sys.argv[sys.argv.index("--") + 1 :][:4]
T0 = time.time()


def say(*a):
    print("| " + " ".join(str(v) for v in a), flush=True)


def stop(why):
    print("! " + why, flush=True)
    sys.exit(3)


if bpy.app.version < (5, 0, 0):
    stop(f"this is Blender {bpy.app.version_string}; the nodes need 5.0 or later, 5.2 is what they were tried with")
bpy.ops.wm.read_factory_settings(use_empty=True)
import fit  # noqa: E402
import foot  # noqa: E402
import steps  # noqa: E402
import surfaces  # noqa: E402
import nodes as G  # noqa: E402
import tile_nodes as T  # noqa: E402
from graph import set_input  # noqa: E402
from parts import GROUND, area, blocks_of, collection, guide, material, put, shown, wall  # noqa: E402
from raised import Raised  # noqa: E402
from ronfile import Named, parse  # noqa: E402


def read(name):
    file = os.path.join(CIRCUIT, name)
    return parse(open(file, encoding="utf-8").read()) if os.path.isfile(file) else {}


def tag(v, other=None):
    return v.tag if isinstance(v, Named) else other if v is None else v


scene = bpy.context.scene
MAP, TOWN, ABOUT = read("map.map.ron"), read("town.ron"), read("circuit.ron")
RACE = read("layouts/race.ron")
# Bridges and tunnels, if the lap has any: levels.py told them, and cut the land open round the tunnels.
RAISED, PATCH = (os.path.join(CIRCUIT, "levels." + k) for k in ("json", "npz"))
RAISED = json.load(open(RAISED, encoding="utf-8")) if os.path.isfile(RAISED) else None
PATCH = dict(np.load(PATCH)) if RAISED and os.path.isfile(PATCH) else None
LAND, ROAD = MAP["land"], MAP["roads"][0]
ID = os.path.basename(os.path.normpath(CIRCUIT))
rng = np.random.default_rng(int(LAND.get("seed", 7)))
scene.name = str(ABOUT.get("name") or ID)
for k in ("id", "name", "say", "made_by"):
    scene["circuit_" + k] = str(ABOUT.get(k) or "")
for k, v in (ABOUT.get("location") or {}).items():
    scene["place_" + k] = v

# ---------- collections, and rooms inside them
cols = {k: collection(v) for k, v in dict(splines="00_Guides", roads="01_Road", terrain="02_Land_and_Areas", walls="03_Walls", scenery="04_Buildings_Trees_Things", lap="05_Lap_and_Places").items()}


SP = cols["splines"]
GUIDE = {n: collection("Guides: " + n, SP) for n in ("areas", "walls", "buildings", "streets and water")}
AREAS, HELP = collection("Areas", cols["terrain"]), collection("Helpers (never drawn)", cols["terrain"])
BUILT, HOUSES, PLANTS, STREETS = (collection(n, cols["scenery"]) for n in ("Pits, bridges, boards", "Buildings", "Trees and vines", "Streets and water"))
FLOOR = cols["roads"]  # what of the road the land follows
if RAISED:
    HIGH = collection("08_Bridges_and_Tunnels")
    UNDERS, OVERS, TUBES = (collection(n, HIGH) for n in ("The lap's own bridges", "Bridges over the lap", "Tunnels"))
    FLOOR, INSIDE = collection("Road on the ground", HELP), collection("Road in tunnels", HELP)
VIEW, MODELS = collection("06_Cameras_and_Sun"), collection("07_Models (hidden)")


# ---------- materials: plain ones; the land takes the colours seen from above
def simple(name, colour, attribute=None, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    if attribute:
        a = m.node_tree.nodes.new("ShaderNodeAttribute")
        a.attribute_name, a.location = attribute, (-300, 200)
        m.node_tree.links.new(a.outputs["Color"], b.inputs["Base Color"])
    m.diffuse_color = (*colour, 1)
    return m


def picture(name):
    """A picture of the circuit's folder: its points, row 0 in the south."""
    file = os.path.join(CIRCUIT, name)
    if not os.path.isfile(file):
        return None, None
    # A path once held stays in the file's bytes, even under a shorter one: the picture comes from beside the new file, not from the user's folders.
    near = os.path.join(os.path.dirname(OUT), name)
    if not os.path.exists(near):
        shutil.copyfile(file, near)
    im = bpy.data.images.load(near)
    px = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_get(px)
    return im, px.reshape(im.size[1], im.size[0], 4)


LANDS = ("grass", "dry_grass", "pale_earth", "gold_grass")
TINT = LAND.get("tint")
PHOTO = {}  # pictures of the place that the ground's materials take
kinds = None
if TINT:
    im, px = picture(TINT.get("kind") or "-")
    if im:
        kinds = np.clip(np.rint(px[..., 0] * 255).astype(int), 0, 3)
        bpy.data.images.remove(im)
    im, px = picture(TINT.get("colour") or "-")
    if im:
        big = np.array(TINT["size"], float) * TINT["cell_m"]
        where = (*map(float, TINT["at"]), *big.tolist())
        # Beyond the picture the land has the mean of its rim.
        rim = np.concatenate([px[:8].reshape(-1, 4), px[-8:].reshape(-1, 4), px[:, :8].reshape(-1, 4), px[:, -8:].reshape(-1, 4)])[:, :3]
        PHOTO["rim"] = np.where(rim <= 0.04045, rim / 12.92, ((rim + 0.055) / 1.055) ** 2.4).mean(0).tolist()
        # The sharp one, if there was a sharp photo.
        for what, name, space in (("land", "ground_photo.jpg", "sRGB"), ("worn", "ground_worn.jpg", "Non-Color")):
            sharp = picture(name)[0]
            if sharp or what == "land":
                sharp = sharp or im
                sharp.colorspace_settings.name = space
                sharp.pack()
                PHOTO[what] = (sharp, where)
        if PHOTO["land"][0] != im:
            bpy.data.images.remove(im)
    else:
        say("the pictures of the land's colours are not there ('tint' makes them): it has the colour of its kind")
blocks_of("kerb", LAND.get("kerb_colours") or ["red", "white"])
blocks_of("kerb_three", ["red", "white", "light_blue", "white"])
plain_land = GROUND.get(tag(LAND.get("surface"), "Grass"), "grass")

# ---------- the road
r = np.load(ROAD_FILE)
C, HW, crown = r["line"][:, :3], r["line"][:, 3], float(r["crown"])
bank, n = np.degrees(r["line"][:, 4]), len(C)
flat_c = np.c_[C[:, :2], np.zeros(n)]
kd = KDTree(n)
for i, p in enumerate(flat_c):
    kd.insert(p, i)
kd.balance()
raw = ROAD["nodes"]
# The number of each node's metre on the line, growing all the way round.
node_s = np.array([kd.find((q["pos"][0], q["pos"][1], 0))[1] for q in raw], float)
node_s[np.arange(len(raw)) < len(raw) // 4] -= n * (node_s[: len(raw) // 4] > n * 0.75)
node_s = np.maximum.accumulate(node_s)
ahead = np.roll(C, -1, 0) - np.roll(C, 1, 0)
ahead = ahead[:, :2] / np.linalg.norm(ahead[:, :2], axis=1)[:, None]
RIGHT = np.stack([ahead[:, 1], -ahead[:, 0]], 1)


def metre(node):
    """The metre of the lap at a node's number with its fraction."""
    k = len(raw)
    return float(np.interp(node % k, np.arange(k + 1), np.r_[node_s, node_s[0] + n]))


def beside(side, first, last, off):
    """The line `off` metres outside the road's edge, from node to node."""
    a, b = metre(first), metre(last)
    b += n * (b <= a)
    s = np.r_[np.arange(a, b, 2.0), b]
    i = np.round(s).astype(int) % n
    return C[i, :2] + RIGHT[i] * ((HW[i] + off) * (1 if side == "Right" else -1))[:, None]


kerb, look, hard = {}, {}, []
for side in ("left", "right"):
    on, k = [bool(q.get("kerb_" + side)) for q in raw], np.zeros(n, bool)
    for i in np.flatnonzero(on):
        a, b = int(round(node_s[i])), int(round(node_s[(i + 1) % len(raw)]))
        k[np.arange(a, b if b >= a else b + n) % n] = True
    kerb[side], look[side] = k, np.full(n, 1 if tag(LAND.get("kerbs"), "Two") == "Three" else 0)
    d = np.diff(k.astype(int), append=k[:1].astype(int))
    hard += [v for i in np.flatnonzero(d > 0) for v in (i + 1, i - 3)] + [v for i in np.flatnonzero(d < 0) for v in (i, i + 4)]
for w in ROAD.get("white_kerbs") or []:
    a, b = metre(w["from"]), metre(w["to"])
    look[tag(w["side"]).lower()][np.arange(int(a), int(b + n * (b < a)) + 1) % n] = 2
for side, k in kerb.items():
    # A kerb runs out over the next metres and keeps its colour to its end.
    d = np.diff(k.astype(int), append=k[:1].astype(int))
    for i in np.flatnonzero(d < 0):
        look[side][np.arange(i + 1, i + 9) % n] = look[side][i]
    for i in np.flatnonzero(d > 0):
        look[side][np.arange(i - 7, i + 1) % n] = look[side][(i + 1) % n]
# In a hairpin nearly as tight as it is wide a hand's breadth of the middle line is a dent in the inner edge: more points there.
turn_ = np.angle(np.exp(1j * np.diff(np.arctan2(RIGHT[:, 1], RIGHT[:, 0]), append=np.arctan2(RIGHT[0, 1], RIGHT[0, 0]))))
narrow = np.convolve(np.r_[turn_[-4:], turn_, turn_[:4]], np.ones(9) / 9, "valid")
narrow = np.flatnonzero(np.abs(narrow) * (HW + 3) > 0.6)
hard += narrow[narrow % 3 == 0].tolist()
lies, bored = np.ones(n, bool), np.zeros(n, bool)  # on the ground, in a tunnel
for what, some in (("bridges", lies), ("tunnels", bored)):
    for q in RAISED[what] if RAISED else ():
        k = np.arange(math.ceil(q["from"] * n / RAISED["metres"]), math.floor(q["to"] * n / RAISED["metres"]) + 1) % n
        some[k] = what == "tunnels"
        hard += [int(v) % n for v in (k[0] - 1, k[0], k[-1], k[-1] + 1)]
pick = fit.choose(C, hard)
one = np.ones(len(pick), np.float32)
sp = guide("Road_Main_Spline", C[pick], True, SP, width_left=HW[pick], width_right=HW[pick], bank_deg=bank[pick], crown=one * crown, verge_left=one, verge_right=one,
           kerb_left=kerb["left"][pick] * one, kerb_right=kerb["right"][pick] * one, kerb_left_style=look["left"][pick], kerb_right_style=look["right"][pick])
if RAISED:
    for name, some in (("bridge", ~lies), ("tube", bored)):
        sp.data.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", some[pick].astype(np.float32))
ROAD_NODES = G.road(material)
road = shown("Road_Main_Surface", cols["roads"], ROAD_NODES, "Road", Spline=sp, Verge_Material=material(plain_land))
low_road = road
if RAISED:
    low_road = shown("Road_On_The_Ground", FLOOR, T.on_the_ground(), "On the ground", Road_Surface=road)
    if bored.any():
        shown("Road_In_Tunnels", INSIDE, T.in_the_tunnels(), "In tunnels", Road_Surface=road)
lap = shown("lap", cols["lap"], G.lap(), "Lap", Spline=sp)
say(f"road: {len(pick)} control points for {n} m")

# ---------- nodes
LAND_NODES, FLATTEN, TOGETHER, AREA, STRIP, WALL_NODES = G.land(), G.asphalt(), G.together(), G.zone(material("gravel")), G.strip(material("gravel")), G.barrier(material("barrier_rail"))
THROUGH = G.through()
PLANT, STREET, MARKS, HOUSE = G.plants(), G.streets(), G.marks(), G.building()


def host(name, coll, group, data=None, **inputs):
    o = shown(name, coll, group, group.name, data, **inputs)
    o.hide_select = False
    o["tint"] = [1.0, 1.0, 1.0]
    return o


round_ = np.linalg.norm(np.roll(C[pick], -1, 0) - C[pick], axis=1)


def on_guide(_, metres):
    """Metres of the lap as the road's guide counts them: it has fewer points than the road, and is a little shorter."""
    s, far_ = np.asarray(metres, float) * n / RAISED["metres"], np.r_[0, np.cumsum(round_)]
    return [float(np.interp(v % n, np.r_[pick, n], far_) + far_[-1] * (v // n)) for v in s]


pressed = host("Helper_Asphalt_Pressed_Flat", HELP, FLATTEN, Road_Surface=low_road)
edges = host("Helper_Road_Edges", HELP, FLATTEN, Road_Surface=low_road, Only_The_Edges=True)

def close_points(p, step=2.0):
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    t = np.arange(0, s[-1] + step, step)
    return np.stack([np.interp(t, s, p[:, k]) for k in (0, 1)], 1)


def within(p, q):
    """Which of the points q lie in the outline p. From south to north, some at a time and only against the edges at their height: all against all fills the memory for a large outline."""
    a, b, out = p, np.roll(p, -1, 0), np.zeros(len(q), bool)
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    near = np.flatnonzero((q >= p.min(0)).all(1) & (q <= p.max(0)).all(1))
    near = near[np.argsort(q[near, 1])]
    for some in np.array_split(near, len(near) // 4000 + 1):
        if len(some):
            x, y = q[some, 0, None], q[some, 1, None]
            on = (lo <= y[-1]) & (hi > y[0])
            c, d = a[on], b[on]
            with np.errstate(divide="ignore", invalid="ignore"):
                k = ((c[:, 1] > y) != (d[:, 1] > y)) & (x < (d[:, 0] - c[:, 0]) * (y - c[:, 1]) / (d[:, 1] - c[:, 1]) + c[:, 0])
            out[some] = k.sum(1) % 2 == 1
    return out


def outline(shape):
    if shape.tag == "Outline":
        v = shape.value
        v = v[0] if isinstance(v, tuple) and len(v) == 1 else v
        return np.array([(float(a), float(b)) for a, b in v])
    v = shape.value
    if shape.tag == "Band":
        # What begins within a metre of the road is drawn from its edge on, if the map says so.
        inner = 0.0 if LAND.get("areas_to_the_road") and v["inner"] < 1.0 else v["inner"]
        return np.vstack([beside(tag(v["side"]), v["from"], v["to"], inner), beside(tag(v["side"]), v["from"], v["to"], v["outer"])[::-1]])
    p, w = np.array(v["points"], float), v["width"] / 2
    d = np.diff(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    nr = np.stack([d[:, 1], -d[:, 0]], 1)
    a, b = np.vstack([nr[:1], nr]), np.vstack([nr, nr[-1:]])
    m = a + b
    m /= np.linalg.norm(m, axis=1)[:, None]
    m *= (w / np.maximum((m * a).sum(1), 0.5))[:, None]
    return np.vstack([p - m, (p + m)[::-1]])


# ---------- the land: its own squares where it needs them, larger ones where those say the same, one mesh without gaps
H = LAND.get("heights")
if H:
    nx, ny = H["size"]
    cell, west, south = float(H["cell_m"]), *map(float, H["at"])
    told = np.fromfile(os.path.join(CIRCUIT, H["file"]), "<u2").reshape(ny, nx)
    grid = steps.filled(np.where(told == 65535, np.nan, H["low_m"] + H["step_m"] * told))
else:
    lo, hi = C[:, :2].min(0) - 300, C[:, :2].max(0) + 300
    cell = float(np.clip((hi - lo).max() / 1000, 2.0, 5.0))  # larger squares would come through the road
    (west, south), (nx, ny) = lo, (np.ceil((hi - lo) / cell).astype(int) + 1)
    grid = np.full((ny, nx), float(LAND.get("plain_m", C[:, 2].mean())))


def kind_at(q):
    """What grows at places of the map."""
    if kinds is None:
        return np.full(len(q), LANDS.index(plain_land) if plain_land in LANDS else 0)
    u = np.floor((q - np.array(TINT["at"], float)) / TINT["cell_m"]).astype(int)
    ok = (u >= 0).all(1) & (u[:, 0] < kinds.shape[1]) & (u[:, 1] < kinds.shape[0])
    v = kinds[np.clip(u[:, 1], 0, kinds.shape[0] - 1), np.clip(u[:, 0], 0, kinds.shape[1] - 1)]
    return np.where(ok, v, LANDS.index(plain_land) if plain_land in LANDS else 0)


# Blocks of up to 16 m. Each is cut as coarsely as the land in it allows: where it is paved to half a hand's breadth, elsewhere it may miss more, and the more the farther
# away it is. As far as the road's bed goes, and some metres more for who moves the road, the grid's own squares stay: the bed presses the points under the asphalt down, and
# wider squares would take the ground beside the verge along.
MOST, ROOM = 2 ** max(2, round(math.log2(16 / cell))), 10.0
bx, by = (nx - 1 + MOST - 1) // MOST, (ny - 1 + MOST - 1) // MOST
mid = np.stack(np.meshgrid(west + (np.arange(bx) + 0.5) * MOST * cell, south + (np.arange(by) + 0.5) * MOST * cell), -1)
far = np.array([[kd.find((*p, 0))[2] for p in row] for row in mid])
paved = far < HW.max() + 12
for a in LAND.get("areas") or []:
    if tag(a.get("surface"), "").startswith(("Asphalt", "Concrete")):
        p = outline(a["shape"])
        paved |= within(p, mid.reshape(-1, 2)).reshape(paved.shape)
        on = np.floor((np.concatenate([np.linspace(v, w, max(2, int(np.linalg.norm(w - v) / 5)), endpoint=False) for v, w in zip(p, np.roll(p, -1, 0))]) - (west, south)) / cell / MOST).astype(int)
        on = on[(on >= 0).all(1) & (on < (bx, by)).all(1)]
        paved[on[:, 1], on[:, 0]] = True
# Where the ground makes a step its points go to the edge of it: `write` found them, steps.py.
place, high, found = np.stack(np.meshgrid(west + np.arange(nx) * cell, south + np.arange(ny) * cell), -1), grid.copy(), []
moved, dug = np.zeros((ny, nx), bool), []
if H and os.path.isfile(os.path.join(CIRCUIT, "steps.json")):
    with open(os.path.join(CIRCUIT, "steps.json")) as f:
        at_steps = json.load(f)
    for i, j, x, y, z in at_steps["points"]:
        place[j, i], high[j, i], moved[j, i] = (x, y), z, True
    found = [one | {"line": np.array(one["line"], float)} for one in at_steps["steps"]]
    dug = [np.array(q, float) for q in at_steps.get("dug", [])]
    say(f"steps in the ground: {len(found)}, {sum(np.hypot(*np.diff(one['line'], axis=0).T).sum() for one in found):.0f} m, {sum(one['wall'] for one in found)} of them held by a wall beside road or paving")
may, wide = np.where(paved, 0.05, 0.1 + 0.004 * np.maximum(far - 20, 0)), np.where(far < HW.max() + 11 + ROOM + 0.71 * MOST * cell, cell, np.where(far < 40, 4.0, np.where(far < 80, 8.0, 16.0)))
padded = np.pad(grid, ((0, by * MOST + 1 - ny), (0, bx * MOST + 1 - nx)), mode="edge")
size = np.ones((by, bx), int)
for s in 2 ** np.arange(1, round(math.log2(MOST)) + 1):
    rough = padded
    for axis in (0, 1):
        t = np.arange(rough.shape[axis]) / s
        k = np.minimum(t.astype(int), rough.shape[axis] // s - 1)
        t = (t - k).reshape((-1, 1) if axis == 0 else (1, -1))
        rough = np.take(rough, k * s, axis) * (1 - t) + np.take(rough, (k + 1) * s, axis) * t
    off = np.abs(rough - padded)[:-1, :-1].reshape(by, MOST, bx, MOST).max((1, 3))
    size[(size == s // 2) & (off < may) & (s * cell <= wide)] = s
for j, i in zip(*np.nonzero(moved)):
    size[max(0, (j - 1) // MOST) : min(by, j // MOST + 1), max(0, (i - 1) // MOST) : min(bx, i // MOST + 1)] = 1
if (nx - 1) % MOST:
    size[:, -1] = 1
if (ny - 1) % MOST:
    size[-1, :] = 1
squares, used = [], np.zeros((ny, nx), bool)
for j in range(by):
    for i in range(bx):
        s = int(size[j, i])
        for y in range(j * MOST, min(j * MOST + MOST, ny - 1), s):
            for x in range(i * MOST, min(i * MOST + MOST, nx - 1), s):
                squares.append((x, y, s))
                used[y : y + s + 1 : s, x : x + s + 1 : s] = True
number = np.full((ny, nx), -1)
yy, xx = np.nonzero(used)
number[yy, xx] = np.arange(len(yy))
faces = []
for x, y, s in squares:
    walk = [(x + k, y) for k in range(s)] + [(x + s, y + k) for k in range(s)] + [(x + s - k, y + s) for k in range(s)] + [(x, y + s - k) for k in range(s)]
    faces.append([int(number[b, a]) for a, b in walk if number[b, a] >= 0])


points = np.concatenate([place[yy, xx], high[yy, xx][:, None]], 1)
centres = [(x + s / 2, y + s / 2) for x, y, s in squares]
if PATCH:
    # Round a tunnel lies the land that was cut open there: its rim has the points of the squares round it.
    there = np.zeros((ny, nx), bool)
    there[PATCH["cells"][:, 0], PATCH["cells"][:, 1]] = True
    stay = [k for k, (x, y, s) in enumerate(squares) if not there[y, x]]
    faces, centres = [faces[k] for k in stay], [centres[k] for k in stay]
    at = PATCH["at"]
    own = np.where(at[:, 0] >= 0, number[np.clip(at[:, 1], 0, ny - 1), np.clip(at[:, 0], 0, nx - 1)], -1)
    own = np.where(own < 0, len(points) + np.cumsum(own < 0) - 1, own)
    points = np.concatenate([points, PATCH["points"][own >= len(points)]])
    ends_ = np.cumsum(PATCH["count"])
    for a, b in zip(ends_ - PATCH["count"], ends_):
        f = PATCH["corners"][a:b]
        faces.append(own[f].tolist())
        centres.append(tuple((PATCH["points"][f, :2].mean(0) - (west, south)) / cell))
masonry = [False] * len(faces)


def along_the_walls():
    """A square that lies half on a wall and half on level ground is cut along the wall's edge, or neither half would have its own light; and which halves are masonry."""
    to = np.r_[moved[yy, xx], np.zeros(len(points) - len(yy), bool)]
    # On an edge is what went there. A square with two of those across from each other is folded between them, for there the edge goes through it.
    edge = np.r_[np.hypot(points[: len(yy), 0] - west - xx * cell, points[: len(yy), 1] - south - yy * cell) > 0.01, np.zeros(len(points) - len(yy), bool)]
    cuts = []
    for k in [k for k, f in enumerate(faces) if len(f) == 4 and to[f].any()]:
        f = faces[k]
        one, two = edge[f[0]] and edge[f[2]], edge[f[1]] and edge[f[3]]
        # At a corner of the edge a square may be hollow: only one of its two folds lies within it, over the other the ground would lie on itself.
        turn = [(points[b, 0] - points[a, 0]) * (points[c, 1] - points[a, 1]) - (points[b, 1] - points[a, 1]) * (points[c, 0] - points[a, 0]) for a, b, c in ((f[-1], *f[:2]), f[:3], f[1:], (*f[2:], f[0]))]
        inside = min(turn[1], turn[3]) > 0, min(turn[0], turn[2]) > 0
        if inside[1] if inside[0] != inside[1] else two if one != two else abs(points[f[1], 2] - points[f[3], 2]) < abs(points[f[0], 2] - points[f[2], 2]):
            f = f[1:] + f[:1]
        up = [np.cross(points[b] - points[a], points[c] - points[a]) for a, b, c in (f[:3], (f[0], f[2], f[3]))]
        flat = [v[2] / max(np.linalg.norm(v), 1e-9) for v in up]
        faces[k] = f
        if up[0] @ up[1] > (0.9995 if one != two else 0.77) * np.linalg.norm(up[0]) * np.linalg.norm(up[1]) and min(flat) > 0.6:
            continue
        cuts.append((k, f, flat))
    # What was moved without a step near it was dug out of a building: earth, behind its wall.
    here = np.array([points[f, :2].mean(0) for _, f, _ in cuts]).reshape(-1, 2)
    close, stone = np.full(len(here), np.inf), np.zeros(len(here), bool)
    for one in found:
        d = np.hypot(*(steps.nearest(one["line"], here)[0] - here).T)
        stone = np.where(d < close, one["wall"], stone & (one["wall"] | (d > close)))
        close = np.minimum(close, d)
    for (k, f, flat), mason in zip(cuts, stone & (close < 1.5 * cell)):
        faces[k], masonry[k] = f[:3], bool(mason and flat[0] < 0.6)
        faces.append([f[0], f[2], f[3]])
        masonry.append(bool(mason and flat[1] < 0.6))
        centres.append(centres[k])


if moved.any():
    along_the_walls()
FOOT = simple("house_base", (0.3, 0.3, 0.29))


def ground_mesh(name, v, f, middles, masonry=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f)
    for m in LANDS if plain_land in LANDS or kinds is not None else (plain_land,) * 4:
        me.materials.append(material(m))
    kind = kind_at(middles).astype(np.int32)
    if masonry is not None and masonry.any():
        kind[masonry] = len(me.materials)
        me.materials.append(FOOT)
    me.polygons.foreach_set("material_index", kind)
    me.shade_smooth()
    if masonry is not None:
        me.set_sharp_from_angle(angle=math.radians(40))
    me.update()
    o = bpy.data.objects.new(name, me)
    cols["terrain"].objects.link(o)
    return o


land = ground_mesh("Terrain_Base", points, faces, np.array(centres) * cell + (west, south), np.array(masonry, bool))
land.modifiers.new("Land_To_The_Road", "NODES").node_group = LAND_NODES
put(land, Road_Surfaces=FLOOR)
if RAISED:
    # Under a bridge and round a tunnel the land keeps its own height: it belongs to what goes below, or above.
    some = lambda outlines: np.any([np.zeros(len(points), bool)] + [within(np.array(q, float), points[:, :2]) for q in outlines], axis=0)
    free = some(RAISED["free"]).astype(np.float32)
    if PATCH:
        free[own] = np.maximum(free[own], PATCH["free"])
    for name, v in (("own_z", points[:, 2]), ("free", free), ("under", some(RAISED["ends"]))):
        land.data.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", np.asarray(v, np.float32))
    m = land.modifiers.new("Free_Under_Bridges", "NODES")
    m.node_group = T.free_ground()
    set_input(m, "Roads", FLOOR)
land.hide_select = True
whole_land = land
if RAISED:
    raised = Raised(RAISED, host, lambda k: sp, on_guide, ROAD_NODES, SP)
    raised.bridges(UNDERS)
    raised.tunnels(TUBES)
    if RAISED["tunnels"]:  # a lid that comes out of the ground is ground for what stands on it
        whole_land = host("Helper_Ground_And_Lids", HELP, TOGETHER, Terrain=land, Road_Surfaces=TUBES)
ground = host("Helper_Ground_Together", HELP, TOGETHER, Terrain=whole_land, Road_Surfaces=FLOOR)
on_top = ground
if RAISED:
    if RAISED["pillars"]:
        raised.pillars("Bridge_Pillars", UNDERS, RAISED["pillars"], ground)
    RAILS = raised.overs(OVERS, ground)
    upper = host("Helper_Ground_And_Road", HELP, TOGETHER, Terrain=whole_land, Road_Surfaces=cols["roads"])
    on_top = host("Helper_Ground_Road_Bridges", HELP, TOGETHER, Terrain=upper, Road_Surfaces=UNDERS)
    say(f"on more than one level: {len(RAISED['bridges'])} bridges of the lap, {len(RAISED['overs'])} over it, {len(RAISED['tunnels'])} tunnels")
say(f"land: {len(faces)} faces, {sum(len(f) == 4 for f in faces)} of them quads")


# ---------- beyond it: hills that close the view; nobody measured them
def soft(a, b, v):
    v = np.clip((v - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def bumps(q, wave):
    """Soft hills and hollows of about so many metres, -1 to 1."""
    lattice = rng.uniform(-1, 1, (64, 64))
    u = q / wave
    i, t = np.floor(u).astype(int), soft(0, 1, u - np.floor(u))
    at = lambda a, b: lattice[(i[..., 1] + b) % 64, (i[..., 0] + a) % 64]
    return (at(0, 0) * (1 - t[..., 0]) + at(1, 0) * t[..., 0]) * (1 - t[..., 1]) + (at(0, 1) * (1 - t[..., 0]) + at(1, 1) * t[..., 0]) * t[..., 1]


east, north = west + (nx - 1) * cell, south + (ny - 1) * cell
reach = max(float(LAND.get("reach_m", 700)), 200.0)


def reaching(a, b):
    """Coarse outside, 32 m along the land; the first line within it lies a little deeper, so that no gap shows."""
    m = max(2, round((b - a) / 32))
    return np.r_[a - np.arange(math.ceil(reach / 40), 0, -1) * 40.0, np.linspace(a, b, m + 1), b + np.arange(1, math.ceil(reach / 40) + 1) * 40.0]


gx, gy = reaching(west, east), reaching(south, north)
q = np.stack(np.meshgrid(gx, gy), -1)
inner = np.clip(q, (west, south), (east, north))
u = (inner - (west, south)) / cell
i0 = np.minimum(np.floor(u).astype(int), (nx - 2, ny - 2))
f = u - i0
rim = (grid[i0[..., 1], i0[..., 0]] * (1 - f[..., 0]) + grid[i0[..., 1], i0[..., 0] + 1] * f[..., 0]) * (1 - f[..., 1]) + (grid[i0[..., 1] + 1, i0[..., 0]] * (1 - f[..., 0]) + grid[i0[..., 1] + 1, i0[..., 0] + 1] * f[..., 0]) * f[..., 1]
out = np.linalg.norm(q - inner, axis=-1)
low, high = map(float, LAND.get("skyline_m") or (28.0, 60.0))
plain = float(LAND.get("plain_m", 0.0))
z = rim + (plain - rim) * soft(0, 400, out)
z += soft(20, 320, out) * (1 - 0.55 * soft(400, 580, out)) * (low + (high - low) * (0.5 + 0.5 * bumps(q, 310.0))) * (1 + 0.38 * (0.7 * bumps(q, 170.0) + 0.3 * bumps(q, 85.0)))
for h in LAND.get("hills") or []:
    t, d = math.radians(h["turn_deg"]), q - np.array(h["at"], float)
    along, across = d @ (math.cos(t), -math.sin(t)), d @ (math.sin(t), math.cos(t))
    z += soft(0, 150, out) * h["height"] * np.exp(-((along / h["radius"][0]) ** 2) - (across / h["radius"][1]) ** 2)
within_ = (q[..., 0] > west + 1) & (q[..., 0] < east - 1) & (q[..., 1] > south + 1) & (q[..., 1] < north - 1)
z = np.where(within_, z - 5.0, np.where(out < 0.5, z - 0.3, z))
index = np.arange(q.shape[0] * q.shape[1]).reshape(q.shape[:2])
corners_in = np.stack([within_[:-1, :-1], within_[:-1, 1:], within_[1:, 1:], within_[1:, :-1]], -1).sum(-1)
fs = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], -1)[corners_in < 4]
u_, fs = np.unique(fs, return_inverse=True)
fs = fs.reshape(-1, 4)
v = np.c_[q.reshape(-1, 2), z.ravel()][u_]
hills = ground_mesh("Land_Beyond", v, fs.tolist(), v[fs].mean(1)[:, :2])
hills.hide_select = True


def tree_of(o):
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = e.to_mesh()
    v = np.zeros(3 * len(m.vertices))
    m.vertices.foreach_get("co", v)
    m.calc_loop_triangles()
    f = np.zeros(3 * len(m.loop_triangles), np.int32)
    m.loop_triangles.foreach_get("vertices", f)  # cut as the nodes cut them
    e.to_mesh_clear()
    return BVHTree.FromPolygons(v.reshape(-1, 3).tolist(), f.reshape(-1, 3).tolist())


BED, BEYOND = tree_of(ground), tree_of(hills)


def height(x, y):
    """The ground's; beyond the measured land that of the hills."""
    for t in (BED, BEYOND):
        h = t.ray_cast(Vector((x, y, 9000)), Vector((0, 0, -1)), 20000)[0]
        if h is not None:
            return h.z
    return plain


def area2(p):
    x, y = np.asarray(p)[:, 0], np.asarray(p)[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def to_road(p):
    """Metres from the road's edge."""
    _, i, d = kd.find((float(p[0]), float(p[1]), 0))
    return d - HW[i]


# ---------- areas, the first of the file on top
def of_ground(a):
    s = tag(a.get("surface"), "Gravel")
    # Asphalt beside the lap must not count as road.
    return "painted_" + (a.get("colour") or "blue") if s == "Painted" else "pit" if s == "Asphalt" else GROUND.get(s, "gravel")


def lay(name, p, mat, lift, cell_, guides, coll, **more):
    return area(name, p, ground, BED, AREA, mat, guides, coll, Road_Pressed_Flat=pressed, Road_Edges=edges, Road_Surface=road, Cell=cell_, Preview_Lift=lift, **more)


def fitting(p, most):
    round_ = np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum()
    return float(np.clip(abs(area2(p)) / round_ / 3, 0.5, most))


def net(p):
    """Its squares on the net that all areas share: 1 m, half of it for a small or narrow one, whose tails would come to pieces, or one beside the road, and half again for the smallest."""
    big = abs(area2(p)) / 2
    # Beside the road it lies on the verge, whose rim is a fold in the ground: there it needs the finer squares too.
    return 0.25 if big < 300 else 0.5 if big < 5000 or fitting(p, 1.0) < 1.0 or big < 40000 and min(map(to_road, p[:: max(1, len(p) // 200)])) < 3 else 1.0


def dots(p, step=1.5):
    e = [a + (b - a) * t for a, b in zip(p, np.roll(p, -1, 0)) for t in np.arange(0, 1, step / max(np.linalg.norm(b - a), step))]
    g = np.stack(np.meshgrid(*(np.arange(p[:, k].min(), p[:, k].max(), step) for k in (0, 1))), -1).reshape(-1, 2)
    return np.vstack([np.array(e), g[within(p, g)]])


areas = LAND.get("areas") or []
SHAPES = [outline(a["shape"]) for a in areas]
DOTS, VERGE = [dots(p) for p in SHAPES], 2.0 if LAND.get("areas_to_the_road") else 0.0
if VERGE:
    # What comes so near to the asphalt goes on up to it: two that both take the same verge lie over each other there, though as drawn they only touch.
    for i, (p, a) in enumerate(zip(SHAPES, areas)):
        if a["shape"].tag != "Band":
            for side in (1, -1):
                k = within(p, C[:, :2] + side * RIGHT * (HW + VERGE)[:, None])
                DOTS[i] = np.vstack([DOTS[i], *[C[k, :2] + side * RIGHT[k] * (HW[k] + off)[:, None] for off in (0.3, 1.0, 1.7)]])
under = [[j for j in range(i + 1, len(areas)) if (SHAPES[j].min(0) - VERGE < SHAPES[i].max(0)).all() and (SHAPES[j].max(0) + VERGE > SHAPES[i].min(0)).all() and (within(SHAPES[j], DOTS[i]).any() or within(SHAPES[i], DOTS[j]).any())] for i in range(len(areas))]


def along(node):
    """Metres along the road's guide at a node's number: the guide has fewer points than the road, and is a little shorter."""
    s = metre(node) % n
    return float(np.interp(s, np.r_[pick, n], np.r_[0, np.cumsum(round_)]))


LAYERS, LIFT = [], (0.035, 0.012)  # on the ground, on another area
sheets = {}  # number: the object, its cell, how much lift it needs
# What lies on another area lies on that area's own surface, layer over layer: so none comes through the other.
flat_ones = [i for i, p in enumerate(SHAPES) if abs(area2(p)) >= 0.4]
LINE = {i for i in flat_ones if areas[i]["shape"].tag == "Path" and areas[i]["shape"].value["width"] < 1.2}  # narrower than a square
layer = {}
for i in reversed(flat_ones):
    if i not in LINE:
        layer[i] = max((layer[j] + 1 for j in under[i] if j in layer), default=0)
# The neighbourhood's yards lie under all of them; the map often knows the same one as the photo.
box = np.array([(west, south), (east, north)])


def on_land(p):
    """The part of an outline that lies on the measured land; None if none does."""
    p = [np.array(v, float) for v in p]
    for k in (0, 1):
        for edge, sign in ((box[0][k] + 1, 1), (box[1][k] - 1, -1)):
            q = []
            for a, b in zip(p, p[1:] + p[:1]):
                da, db = (a[k] - edge) * sign, (b[k] - edge) * sign
                if da >= 0:
                    q.append(a)
                if da * db < 0:
                    q.append(a + (b - a) * da / (da - db))
            p = q
            if len(p) < 3:
                return None
    return np.array(p)


yards = [(p, y) for y in TOWN.get("yards") or [] if (p := on_land(y["outline"])) is not None]
YARDS = collection("Yards", STREETS)
parks = [lay(f"Yard_{i:02d}", p, of_ground(y), 0.026 + 0.0002 * i, net(p), GUIDE["streets and water"], YARDS) for i, (p, y) in enumerate(yards)]


def places(p):
    """The squares of 8 m in which an outline lies."""
    return set(map(tuple, np.floor(dots(p, 3.0) / 8).astype(int).tolist()))


def bed(name, objects):
    """All lie on the one ground. On which sheets the areas of a layer lie besides is a helper of its own, without the land and without what they do not come near."""
    if not objects:
        return None
    c = collection(f"Under {name}", HELP)
    for o in objects:
        c.objects.link(o)
    return host(f"Helper_{name.replace(' ', '_')}_Lies_On", HELP, TOGETHER, Road_Surfaces=c)


lower = [(o, places(p)) for o, (p, _) in zip(parks, yards)]  # every sheet that is laid already
below = []  # what the areas of each layer lie on
for i in sorted(flat_ones, key=lambda i: (layer.get(i, 0), i)):
    a, p = areas[i], SHAPES[i]
    called = f"{i:02d}_{a['id'].rstrip('0123456789')}"
    if i in LINE:
        continue
    k = layer[i]
    while len(LAYERS) <= k:
        LAYERS.append(collection(f"Areas, layer {len(LAYERS) + 1}", AREAS))
        here = {(x + dx, y + dy) for j in layer if layer[j] == len(LAYERS) - 1 for x, y in places(SHAPES[j]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        below.append(bed(f"Layer {len(LAYERS)}", [o for o, at in lower if at & here]))
    if a["shape"].tag == "Band":
        # Along the road: its own rows of squares, and it goes with the road when that is moved.
        v, near = a["shape"].value, LAND.get("areas_to_the_road") and a["shape"].value["inner"] < 1.0
        o = shown(f"Strip_{called}", LAYERS[k], STRIP, "Strip", Spline=sp, Terrain=ground, Sheets_Below=below[k], On_The_Right=tag(v["side"]) == "Right", From=along(v["from"]), To=along(v["to"]),
                  Inner=0.0 if near else float(v["inner"]), Outer=float(v["outer"]), Preview_Lift=LIFT[k > 0], Surface_Material=material(of_ground(a)))
        o["surface"] = of_ground(a)
        sheets[i] = [o, 0.5, LIFT[k > 0]]
        lower.append((o, places(p)))
        continue
    # Over finer squares than its own it needs a little more.
    up = LIFT[k > 0] + 0.012 * any(net(SHAPES[j]) < net(p) for j in under[i] if j in layer)
    o = lay(called, p, of_ground(a), up, net(p), GUIDE["areas"], LAYERS[k], Sheets_Below=below[k], Take_The_Verge=VERGE)
    sheets[i] = [o, net(p), up]
    lower.append((o, places(p)))
whole = bed("Paint", [o for o, _ in lower])
below_of = {o.name: below[layer[i]] for i, (o, *_) in sheets.items()}


AT_WALLS = np.concatenate([np.zeros((0, 2)), *(steps.spread(q, 0.5) for q in [*(one["line"] for one in found), *dug])])
WALL_TREE = KDTree(len(AT_WALLS))
for i, q in enumerate(AT_WALLS):
    WALL_TREE.insert((*q, 0), i)
WALL_TREE.balance()


def poking(objects, at_walls=np.inf):
    """How far the ground comes through sheets that lie on it, between the sheets' own points; how many faces each has; and where it is worst. `at_walls`: so much is forgiven
    beside a wall."""
    if not objects:
        return []  # asking would make everything anew for nobody
    for o in objects:
        m = o.modifiers.new("Through", "NODES")
        m.node_group = THROUGH
        set_input(m, "Terrain", ground)
        set_input(m, "Sheets Below", below_of.get(o.name))
    now, out = bpy.context.evaluated_depsgraph_get(), []
    for o in objects:
        me = o.evaluated_get(now).data
        worst, at = 0.0, None
        if "_miss" in me.attributes and len(me.loops):
            v = np.zeros(len(me.loops), np.float32)
            me.attributes["_miss"].data.foreach_get("value", v)
            if len(AT_WALLS) and v.max() > 0:
                # Beside a wall the sheet's corner may be cut short by some centimetres: it lies inside the wall then, where nobody sees it.
                k = np.flatnonzero(v > 0)
                at_ = np.array([me.vertices[me.loops[int(j)].vertex_index].co[:2] for j in k])
                k = k[[WALL_TREE.find((*q, 0))[2] < 1.0 for q in at_]]
                v[k[v[k] < at_walls]] = 0
            if v.max() > 0:
                k = int(v.argmax())
                worst, at = float(v[k]), tuple(round(c) for c in me.vertices[me.loops[k].vertex_index].co[:2])
        out.append((worst, len(me.polygons), at))
    for o in objects:
        o.modifiers.remove(o.modifiers["Through"])
    return out


def settle(sheets, least):
    """Where the ground comes through, smaller squares, and where that does not help enough, more lift."""
    open_ = list(sheets)
    for go in range(3):
        again = []
        for k, (much, many, _) in zip(open_, poking([sheets[k][0] for k in open_])):
            o, cell_, lift = sheets[k]
            if much > 0.002:
                if go < 2 and cell_ > least and many < 12000:
                    sheets[k][1] = max(cell_ / 2, least)
                    again.append(k)
                else:
                    sheets[k][2] = lift + min(much, 0.3) + 0.005
        for k in again:
            put(sheets[k][0], Cell=sheets[k][1])
        open_ = again


strips_ = {i: sheets[i] for i in sheets if areas[i]["shape"].tag == "Band"}
for up in range(len(LAYERS)):
    # From below: what is lifted lies higher under the next.
    those = {i: v for i, v in strips_.items() if layer[i] == up}
    settle(those, 0.6)
    for o, _, lift in those.values():
        put(o, Preview_Lift=lift)
laid = [o for o, *_ in sheets.values()] + parks
bad = [f"{o.name} {much:.2f} m at {at}" for o, (much, _, at) in zip(laid, poking(laid, 0.15)) if much > 0.01]
if bad:
    say("the ground comes through: " + ", ".join(bad))
say(f"areas: {len(sheets) + len(LINE)}, in {len(LAYERS)} layers")


# ---------- streets, yards, water round about
def curves(name, lines, coll, width):
    cd = bpy.data.hair_curves.new(name)
    cd.add_curves([len(line) for line in lines])
    cd.attributes["position"].data.foreach_set("vector", np.array([(x, y, height(x, y)) for line in lines for x, y in line], np.float32).ravel())
    cd.attributes.new("width", "FLOAT", "POINT").data.foreach_set("value", np.concatenate([[w] * len(line) for line, w in zip(lines, width)]).astype(np.float32))
    o = bpy.data.objects.new(name, cd)
    o.show_in_front = True
    coll.objects.link(o)
    return o


streets = collections.defaultdict(list)
for s in TOWN.get("roads") or []:
    p = np.array(s["points"], float)
    if len(p) > 1 and ((p > box[0]) & (p < box[1])).all(1).any():
        streets[tag(s["surface"], "Asphalt")].append((p, float(s["width_m"])))
for i in sorted(LINE):
    v = areas[i]["shape"].value
    s = curves(f"Area_{i:02d}_Middle", [np.array(v["points"], float)], GUIDE["areas"], [float(v["width"])])
    host(f"Area_{i:02d}_{areas[i]['id'].rstrip('0123456789')}", AREAS, STREET, Middle_Lines=s, Ground=ground, Sheets_Below=whole, Road_Pressed_Flat=pressed, Step=1.0, Lift=0.015,
         Material=material(of_ground(areas[i])))
for i, (k, lines) in enumerate(sorted(streets.items(), key=lambda kv: (kv[0] == "Asphalt", kv[0] == "Concrete", kv[0]))):
    s = curves(f"Streets_{k}_Middle", [p for p, _ in lines], GUIDE["streets and water"], [w for _, w in lines])
    o = host(f"Streets_{k}", STREETS, STREET, Middle_Lines=s, Ground=ground, Road_Pressed_Flat=pressed, Lift=0.04 + 0.002 * i, Material=material(of_ground({"surface": Named(k)})))
    o.hide_select = True
loose = {}
water = simple("water", (0.03, 0.06, 0.07), rough=0.1)
waters = [p for w in TOWN.get("water") or [] if (p := on_land(w)) is not None]
for i, p in enumerate(waters):
    o = lay(f"Water_{i:02d}", p, water.name, 0.034, fitting(p, 4.0), GUIDE["streets and water"], STREETS)
    loose[f"water {i}"] = [o, fitting(p, 4.0), 0.034]
settle(loose, 1.0)
bpy.data.node_groups.remove(THROUGH)
for o, _, lift in loose.values():
    put(o, Preview_Lift=lift)
if TOWN:
    say(f"streets: {sum(map(len, streets.values()))}, yards: {len(yards)}, water: {len(waters)}")

# ---------- models
with bpy.data.libraries.load(BOX, link=False) as (there, here):
    here.objects = list(there.objects)
KIT = {}


def take(objects):
    fresh = {}
    for o in objects:
        name, _, what = o.name.split(".")[0].rpartition(" ")
        if what in ("best", "middle"):
            fresh.setdefault(name, {})[what] = o
    for name, two in fresh.items():
        KIT[name] = {"best": two.get("best") or two["middle"], "middle": two.get("middle") or two["best"]}


take(here.objects)
# The things that only this circuit has; a name in both boxes is the circuit's.
OWN = os.path.join(CIRCUIT, "models.blend")
if os.path.isfile(OWN):
    with bpy.data.libraries.load(OWN, link=False) as (there, here):
        here.objects = list(there.objects)
    take(here.objects)
    say(f"models of its own: {len(here.objects) // 2}")
strange = collections.Counter()


def keepsake(name):
    """The best and the middle model of a name; a plain box stands in for one that the kit does not know."""
    if name not in KIT:
        me = bpy.data.meshes.new(name)
        v = [(x, y, z) for z in (0, 3) for x, y in ((-2, -2), (2, -2), (2, 2), (-2, 2))]
        me.from_pydata(v, [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        me.materials.append(material("stand_in"))
        o = bpy.data.objects.new(name + " stands in", me)
        o["repeat_m"] = 4.0
        KIT[name] = dict(best=o, middle=o)
    r = [KIT[name][k] for k in ("best", "middle")]
    for o in r:
        if o.name not in MODELS.objects:
            MODELS.objects.link(o)
    return r


def cables():
    """One 3 m field of the wire fence: a post and six cables."""
    v, f = [], []

    def bar(x0, x1, y0, y1, z0, z1):
        b = len(v)
        v.extend([(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        f.extend([tuple(b + k for k in q) for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))])

    bar(-1.545, -1.455, -0.045, 0.045, -0.2, 2.7)
    for z in (0.12, 0.6, 1.1, 1.6, 2.1, 2.55):
        bar(-1.5, 1.5, -0.012, 0.012, z - 0.014, z + 0.014)
    m = bpy.data.meshes.new("wire fence")
    m.from_pydata(v, [], f)
    m.materials.append(material("barrier_fence"))
    o = bpy.data.objects.new("wire fence", m)
    MODELS.objects.link(o)
    return o, o


def railing():
    """Two metres of a bridge's railing: a post, a hand rail and upright bars."""
    v, f = [], []
    for x0, x1, y, z0, z1 in [(-1.0, -0.94, 0.03, 0.0, 1.1), (-1.0, 1.0, 0.03, 1.04, 1.1), (-1.0, 1.0, 0.02, 0.12, 0.16), *((x - 0.01, x + 0.01, 0.01, 0.16, 1.04) for x in np.arange(-0.8, 1.0, 0.2))]:
        b = len(v)
        v.extend([(x, s, z) for z in (z0, z1) for x, s in ((x0, -y), (x1, -y), (x1, y), (x0, y))])
        f.extend([tuple(b + k for k in q) for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))])
    m = bpy.data.meshes.new("bridge railing")
    m.from_pydata(v, [], f)
    m.materials.append(material("barrier_fence"))
    o = bpy.data.objects.new("bridge railing", m)
    MODELS.objects.link(o)
    return o


# ---------- walls: kind of the map -> its sizes, the piece, how long it is, height and thickness of a plain box within it
WALLS = {
    "smooth": ("Concrete", "wall_smooth", 4.0, (0.9, 0.15)), "Concrete": ("Concrete", "pit_wall", 4.0, (0.9, 0.2)), "TyreWall": ("TyreWall", "tyre_stack", 0.6, (0.85, 0.3)),
    "Steel": ("Steel", "steel_barrier", 4.0, None), "PostRail": ("PostRail", "fence_rail", 3.0, None), "Fence": ("Fence", None, 3.0, None),
}
LABEL = {"smooth": "Wall", "Concrete": "Plain_Wall", "TyreWall": "Tyres", "Steel": "Rail", "PostRail": "Wooden_Rail", "Fence": "Wire"}
count, wire, FENCED = collections.Counter(), None, []


def on_a_deck(p):
    """Does a wall run along the lap over one of its own bridges? One that goes through below stands on the ground."""
    q = close_points(np.asarray(p, float), 1.0) if RAISED and not lies.all() else np.zeros((0, 2))
    for a, b in zip(q[:-1], q[1:]):
        d = np.hypot(*(C[~lies, :2] - a).T)
        k = np.flatnonzero(~lies)[d.argmin()]
        if d.min() < HW[k] + 3 and abs((b - a) @ ahead[k]) > 0.7 * np.hypot(*(b - a)):
            return True
    return False


for i, w in enumerate(LAND.get("barriers") or []):
    colour, fenced = w.get("colour"), bool(w.get("fenced"))
    kind = "smooth" if tag(w["kind"]) == "Concrete" and (colour or fenced) else tag(w["kind"])
    sizes, piece, long, inside = WALLS[kind]
    # The piece that the inventory names, or the likely one: rails of three beams and tyres behind a belt, if the box of models has them.
    likely = {"Steel": "guard_rail_3", "TyreWall": "tyre_wall_belt"}.get(kind)
    named = w.get("piece") if w.get("piece") in KIT else likely if likely in KIT else None
    blocks = [b for c in w.get("blocks") or [] if (b := f"{named}_{c}") in KIT]
    if named:
        piece, long, inside = named, float(KIT[named]["best"].get("repeat_m") or long), None
    v = w["line"].value
    p = np.array(v["points"], float) if w["line"].tag == "Through" else beside(tag(v["side"]), v["from"], v["to"], v["offset"])
    name = f"{i:03d}_{LABEL[kind]}" + (f"_{colour}" if colour and colour != "grey" else "") + ("_fenced" if fenced else "")
    o = wall(name, p, bool(v.get("closed")), sizes, on_top if on_a_deck(p) else ground, BED, WALL_NODES, GUIDE["walls"], cols["walls"])
    if piece is None:
        wire = wire or cables()
    best, middle = keepsake(piece) if piece else wire
    put(o, Road_Pressed_Flat=pressed, Piece=best, Piece_In_The_Viewport=middle, Piece_Length=long, Show_Box=inside is not None)
    if inside:
        put(o, Height=inside[0], Thickness=inside[1], Embed_Depth=0.1)
    if kind == "smooth":
        if colour and colour != "grey":
            c = material("painted_" + colour).diffuse_color
            put(o, Paint=(*(x / 0.36 for x in c[:3]), 1))
        if fenced:
            top = keepsake("wall_fence")
            put(o, On_Top=top[0], On_Top_In_The_Viewport=top[1])
    elif blocks:
        # Blocks of colour, some ten metres each, by turns.
        many = max(1, round(9.0 / long))
        one_, two = keepsake(blocks[-1]), keepsake(blocks[0])
        put(o, Piece=one_[0], Piece_In_The_Viewport=one_[1], Other_Piece=two[0], Other_Piece_In_The_Viewport=two[1], Pattern=2 * many, Others_In_The_Pattern=many if len(blocks) > 1 else 0)
    elif kind == "TyreWall" and piece == "tyre_stack":
        other = keepsake("tyre_stack_white")
        put(o, Other_Piece=other[0], Other_Piece_In_The_Viewport=other[1], Pattern=6, Others_In_The_Pattern=2)
    count[LABEL[kind]] += 1
    FENCED.append(p)
if RAISED and (RAILS or RAISED["rails"]):
    on_overs, rail_piece = host("Helper_On_Bridges_Over_The_Lap", HELP, TOGETHER, Terrain=ground, Road_Surfaces=OVERS), railing()
    for (name, line, side), below in [(r, on_overs) for r in RAILS] + [(r, on_top) for r in RAISED["rails"]]:
        s = guide(f"{name}_{side}_Railing_Line", np.array(line), False, GUIDE["walls"])
        o = shown(f"{name}_{side}_Railing", cols["walls"], WALL_NODES, "Wall", Barrier_Spline=s, Ground_Target=below, Show_Box=False, Piece=rail_piece, Piece_In_The_Viewport=rail_piece, Piece_Length=2.0, Even_Height=2)
        o["tint"] = [1.0, 1.0, 1.0]
say("walls:", ", ".join(f"{v} {k}" for k, v in count.items()) or "none")


# ---------- what stands where: a map of 2 m squares, for whatever is set by lot
class Taken:
    def __init__(self):
        self.at = C[:, :2].min(0) - 1500
        self.n = np.ceil((C[:, :2].max(0) + 1500 - self.at) / 2).astype(int)
        self.on = np.zeros(self.n[::-1], bool)

    def spot(self, q):
        i = np.floor((np.atleast_2d(q) - self.at) / 2).astype(int)
        return np.clip(i, 0, self.n - 1)

    def outline(self, p):
        p = np.asarray(p, float)
        g = np.stack(np.meshgrid(*(np.arange(p[:, k].min() - 1, p[:, k].max() + 3, 2.0) for k in (0, 1))), -1).reshape(-1, 2)
        if len(g) < 4_000_000:
            self.put(np.vstack([p, g[within(p, g)]]))

    def put(self, q, wide=0):
        i = self.spot(q)
        for dx in range(-wide, wide + 1):
            for dy in range(-wide, wide + 1):
                k = np.clip(i + (dx, dy), 0, self.n - 1)
                self.on[k[:, 1], k[:, 0]] = True

    def __call__(self, q):
        i = self.spot(q)
        return self.on[i[:, 1], i[:, 0]]


# ---------- is this the ground that was written? Nothing that is done to it here may move a yard
yards = [d for d, a in zip(DOTS, areas) if of_ground(a).startswith(("pit", "run_off", "patch", "concrete")) and len(d)]
if yards:
    yards = np.concatenate(yards)
    yards = yards[rng.permutation(len(yards))[:6000]]
    yards = yards[[1 < to_road(v) and west < v[0] < east and south < v[1] < north for v in yards], :2]
if len(yards) and LAND.get("heights"):
    u = (yards - (west, south)) / cell
    i0 = np.minimum(np.floor(u).astype(int), (nx - 2, ny - 2))
    f = u - i0
    there = (grid[i0[:, 1], i0[:, 0]] * (1 - f[:, 0]) + grid[i0[:, 1], i0[:, 0] + 1] * f[:, 0]) * (1 - f[:, 1]) + (grid[i0[:, 1] + 1, i0[:, 0]] * (1 - f[:, 0]) + grid[i0[:, 1] + 1, i0[:, 0] + 1] * f[:, 0]) * f[:, 1]
    off = np.abs([height(*v) for v in yards] - there)
    # At a wall the written squares have a slope of their own width; here is an edge.
    off[np.any([moved[i0[:, 1] + a, i0[:, 0] + b] for a in (0, 1) for b in (0, 1)], axis=0)] = 0
    say(f"paved ground: here it lies {100 * np.median(off):.0f} cm beside the written one at half the places, {100 * np.percentile(off, 95):.0f} cm at 95 %; most, {off.max():.1f} m, at ({yards[off.argmax()][0]:.0f}, {yards[off.argmax()][1]:.0f})")

taken = Taken()
taken.put(C[:, :2] if not RAISED else C[~bored, :2], int(HW.max() / 2) + 1)
for p in RAISED["decks"] if RAISED else ():
    taken.outline(np.array(p, float))
for p in [*(b["outline"] for b in LAND.get("buildings") or []), *waters]:
    taken.outline(p)
# A house of the map may stand on a yard, garages do, but not on gravel or paint.
for p, a in zip(SHAPES, areas):
    if not of_ground(a).startswith(("pit", "run_off", "patch", "concrete", "road")):
        taken.outline(p)
circuit_only = taken.on.copy()
for p in SHAPES:
    taken.outline(p)
for p in FENCED:
    taken.put(close_points(p), 1)
for lines in streets.values():
    for p, w in lines:
        taken.put(close_points(p), int(w / 4) + 1)

# ---------- one thing out of the box of models
def front_to(x, y):
    """A thing whose right hand goes along (x, y); its front is to the left of that."""
    return ((x, -y, 0), (y, x, 0), (0, 0, 1))


singles = 0
NAMES = dict(tree_gum="Gum_Trees", tree_oak="Oaks", tree_broad="Broad_Trees", tree_tall="Tall_Trees", tree_palm="Palms", tree_thorn="Thorn_Trees", tree_spruce="Spruces",
             tree_beech="Beeches", shrub="Shrubs", scrub_round="Scrub", vine_row="Rows_Of_Vines")
planted = collections.defaultdict(list)


soles, tall_plinths = {}, []


def sole(o):
    """What of a model touches the ground: left, back, right, front."""
    if o.data.name not in soles:
        v = np.zeros(3 * len(o.data.vertices))
        o.data.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        v = v[v[:, 2] < max(v[:, 2].min() + 0.25, 0.3)]  # its floor is at 0, though a stair or a post may go deeper
        soles[o.data.name] = (*v[:, :2].min(0), *v[:, :2].max(0))
    return soles[o.data.name]


def plinth(o, r):
    """Masonry from the floor down to the ground, where the ground falls away under a building."""
    x0, y0, x1, y1 = sole(o)
    size = np.array(r.to_scale())
    x0, y0, x1, y1 = x0 - 0.05 / size[0], y0 - 0.05 / size[1], x1 + 0.05 / size[0], y1 + 0.05 / size[1]
    rim = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    rim = np.concatenate([np.linspace(a, b, max(1, math.ceil(np.linalg.norm((b - a) * size[:2]) / 4)), endpoint=False) for a, b in zip(rim, np.roll(rim, -1, 0))])
    top = np.array([r @ Vector((*p, 0)) for p in rim])
    low = np.array([height(*p[:2]) for p in top])
    if (top[:, 2] - low).max() < 0.1:
        return
    n, base = len(rim), np.array(r.translation)
    v = np.r_[top, np.c_[top[:, :2], np.minimum(low, top[:, 2]) - 0.3]] - base
    me = bpy.data.meshes.new(o.name + "_Plinth")
    me.from_pydata(v.tolist(), [], [(k, k + n, (k + 1) % n + n, (k + 1) % n) for k in range(n)])
    me.materials.append(FOOT)
    p = bpy.data.objects.new(me.name, me)
    BUILT.objects.link(p)
    p.parent, p.matrix_parent_inverse = o, o.matrix_world.inverted()
    p.matrix_world = Matrix.Translation(base)
    if (deep := (top[:, 2] - low).max()) > 3:
        tall_plinths.append((float(deep), o.name, *base[:2]))


def stand(model, x, y, shape, up=0.0):
    """`up`: metres above the floor that a building finds by itself (foot.py), or above the ground where it is no building."""
    global singles
    if model not in KIT:
        strange[model] += 1
    if model in NAMES:
        planted[model, False].append(((x, y, height(x, y) + up), shape))
        return
    o = bpy.data.objects.new(model + "", keepsake(model)[0].data)
    BUILT.objects.link(o)
    r = Matrix(shape).to_4x4()
    b = np.array([c[:] for c in o.bound_box])
    floored = foot.has_floor(model, b[:, 2].max() * r.to_scale()[2])
    if floored:
        (left, _, _), (right, front, _) = b.min(0), b.max(0)
        wide, ahead = r.to_scale()[0], np.array(shape, float)[:2, 1]
        long, middle = (right - left) * wide, np.array(r @ Vector(((left + right) / 2, front, 0)))[:2] + ahead / np.linalg.norm(ahead) * foot.BEFORE
        way = np.array(shape, float)[:2, 0] / wide
        level, climbs = foot.floor([height(x + d[0], y + d[1]) for d in middle + foot.along(long)[:, None] * way], long)
        r[2][0] = climbs * wide
        level -= climbs * wide * (left + right) / 2
    r.translation = (x, y, (level if floored else height(x, y)) + up)
    # An object of Blender can be turned but not slanted: what climbs with its site gets a mesh of its own, whose walls stay upright.
    straight = r.copy()
    straight[2][0] = 0.0
    o.matrix_world = straight
    o["tint"] = [1.0, 1.0, 1.0]
    singles += 1
    if floored:
        plinth(o, r)
        if r[2][0]:
            o.data = o.data.copy()
            o.data.transform(straight.inverted() @ r)


# ---------- buildings from their outlines
PALE = (0.6, 0.56, 0.49)
skins = dict(Wall_Material=simple("house", PALE, "skin"), Roof_Material=simple("house_top", (0.3, 0.3, 0.28), "skin"), Glass_Material=simple("house_glass", (0.02, 0.03, 0.04), rough=0.15), Foot_Material=FOOT)


def clean(p):
    q = []
    for v in np.asarray(p, float):
        if not q or np.linalg.norm(v - q[-1]) > 0.3:
            q.append(v)
    while len(q) > 1 and np.linalg.norm(q[0] - q[-1]) < 0.3:
        q.pop()
    q = np.array(q)
    return None if len(q) < 3 else q if area2(q) > 0 else q[::-1]


def house(name, p, top, **k):
    s = guide(name + "_Outline", [(x, y, height(x, y)) for x, y in p], True, GUIDE["buildings"])
    o = host(name, HOUSES, HOUSE, Outline=s, Ground=ground, Top=float(top), **(skins | k))
    o.hide_select = True


WALL_COLOURS = [(0.62, 0.58, 0.5), (0.7, 0.69, 0.65), (0.5, 0.42, 0.33), (0.42, 0.22, 0.15), (0.55, 0.57, 0.58), (0.66, 0.6, 0.44)]
ROOF_COLOURS = [(0.3, 0.12, 0.08), (0.2, 0.2, 0.2), (0.35, 0.33, 0.3), (0.45, 0.46, 0.46)]


COLOURS = {}


def seats(p, to):
    """A stand out of the box of models: its pieces side by side along the longest side that looks to the road, as deep and as high as the outline says."""
    e = np.roll(p, -1, 0) - p
    k = np.linalg.norm(e, axis=1).argmax()
    along = e[k] / np.linalg.norm(e[k])
    front = np.array([-along[1], along[0]])
    centre = np.array([(np.ptp(p @ d) / 2 + (p @ d).min()) for d in (along, front)])
    middle = along * centre[0] + front * centre[1]
    _, i, _ = kd.find((*middle, 0))
    long, deep = np.ptp(p @ along), np.ptp(p @ front)
    if deep > long:
        along, front, long, deep = front, -along, deep, long
    # One that runs round a bend or an open square is no row of straight pieces.
    if abs(area2(p)) / 2 < 0.7 * long * deep:
        return False
    if front @ (C[i, :2] - middle) < 0:
        along, front = -along, -front
    tall = to - float(np.median([height(*v) for v in np.r_[p, [middle]]]))
    # Which one is the least changed by its size.
    fits = []
    for name in ("stand_seats", "stand_seats_high", "stand_covered", "stand_benches"):
        if name in KIT:
            o = KIT[name]["best"]
            v = np.array([c[:] for c in o.bound_box])
            size = np.ptp(v, axis=0)
            fits.append((abs(math.log(deep / size[1])) + abs(math.log(tall / size[2])), name, v, size))
    if not fits or long < 5 or deep < 3:
        return False
    _, name, v, size = min(fits, key=lambda t: t[0])
    repeat = float(KIT[name]["best"].get("repeat_m") or size[0])
    many = max(1, round(long / repeat))
    sx, sy, sz = long / many / repeat, deep / size[1], tall / size[2]
    back = (v[:, 1].max() + v[:, 1].min()) / 2 * sy
    for j in range(many):
        at = middle + along * ((j + 0.5) / many - 0.5) * long - front * back
        shape = np.stack([np.r_[along * sx, 0], np.r_[front * sy, 0], (0, 0, sz)], 1)
        stand(name, *at.tolist(), shape)
    return True


def build(name, w, near):
    p = clean(w["outline"])
    if p is None:
        return False
    low, to = min(height(*v) for v in p), float(w["to_m"])
    if w.get("from_m") is not None:
        low = min(low - 0.3, float(w["from_m"]))
    # A roof that the slope swallows is no roof: the highest ground at its walls counts.
    to = max(to, max(height(*v) for v in p) + 2.4)
    if to < low + 1.5:
        return False
    if (w.get("look") or "") == "stand" and seats(p, to):
        taken.outline(p)
        return True
    # The bays of one long building have one colour.
    paint_ = COLOURS.setdefault(w.get("row", name), (WALL_COLOURS[rng.integers(len(WALL_COLOURS))], ROOF_COLOURS[rng.integers(len(ROOF_COLOURS))]))
    wall, roof = (w.get(k) or v for k, v in zip(("wall", "roof"), paint_))
    e = np.roll(p, -1, 0) - p
    long = np.linalg.norm(e, axis=1)
    k = dict(Foot=float(low), Wall_Colour=(*map(float, wall), 1), Roof_Colour=(*map(float, roof), 1))
    look = w.get("look") or "house"
    if look == "hall":
        k |= dict(Rise=0.35, Overhang=0.3, Edge_Above=0.35, Openings=2)
    elif look == "tower":
        k |= dict(Rise=0.3, Overhang=0.6, Edge_Above=0.3, Openings=3)
    elif look == "roof":
        k |= dict(Rise=0.0, Overhang=0.0, Edge_Above=0.0, On_Posts=True, Openings=0, Wall_Colour=(*map(float, roof), 1))
    else:
        a = np.roll(e, 1, 0)
        k["Openings"] = 1 if near else 4
        if (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0] > 0).all() and len(p) <= 6 and long.min() < 16 and to - low < 13:
            d = e[long.argmax()] / long.max()
            x = np.array([-d[1], d[0]])
            d = x if np.ptp(p @ d) < np.ptp(p @ x) else d
            rise = float(min(np.clip(0.22 * long.min(), 0.6, 2.4), 0.4 * (to - low)))
            k |= dict(Roof=2, Rise=rise, Overhang=0.45, Edge_Below=0.06, Edge_Above=0.06, Ridge_Turn=float(math.atan2(d[1], d[0])))
    house(name, p, to, **k)
    taken.outline(p)
    return True


own = sum(build(f"Building_{i:02d}_{(w.get('look')) or 'house'}", w, to_road(np.mean(w["outline"], 0)) < 220) for i, w in enumerate(LAND.get("buildings") or []))
# Of the town the nearest are live, each for itself; the many behind them are plain blocks in one mesh.
town = []
for i, w in enumerate(TOWN.get("buildings") or []):
    m = np.mean(w["outline"], 0)
    if not circuit_only[tuple(taken.spot(m)[0][::-1])] and ((m > box[0]) & (m < box[1])).all():
        town.append((to_road(m), i, w))
town.sort(key=lambda t: t[:2])
stood = sum(build(f"House_{i:04d}", w, d < 220) for d, i, w in town[:600])
v, f, skin, blocks = [], [], [], 0
for _, _, w in town[600:]:
    p = clean(w["outline"])
    if p is None:
        continue
    low, to = min(height(*q) for q in p) - 0.3, float(w["to_m"])
    if to < low + 1.8:
        continue
    k, b = len(p), len(v)
    v += [(*q, z) for z in (low, to) for q in p]
    f += [(b + i, b + (i + 1) % k, b + k + (i + 1) % k, b + k + i) for i in range(k)] + [tuple(range(b + k, b + 2 * k))]
    skin += [(*WALL_COLOURS[rng.integers(len(WALL_COLOURS))], 1)] * k + [(*ROOF_COLOURS[rng.integers(len(ROOF_COLOURS))], 1)]
    taken.outline(p)
    blocks += 1
if blocks:
    me = bpy.data.meshes.new("Houses_Far")
    me.from_pydata(v, [], f)
    me.materials.append(skins["Wall_Material"])
    me.attributes.new("skin", "FLOAT_COLOR", "FACE").data.foreach_set("color", np.array(skin, np.float32).ravel())
    o = bpy.data.objects.new("Houses_Far", me)
    o.hide_select = True
    HOUSES.objects.link(o)
if own or stood:
    say(f"buildings: {own} of the circuit, {stood} round about" + (f", {blocks} more behind them as plain blocks" if blocks else ""))

# ---------- trees and vines: a point each
HIGH = dict(broad="tree_broad", tall="tree_tall", shrub="shrub", palm="tree_palm", thorn="tree_thorn", oak="tree_oak", scrub="scrub_round", gum="tree_gum", spruce="tree_spruce", beech="tree_beech")
HIGH = {k: v for k, v in HIGH.items() if v in KIT}
grows = [k for k in LAND.get("tree_kinds") or [] if k in HIGH]
TALL = {k: float(np.array([c[:] for c in KIT[v]["best"].bound_box])[:, 2].max()) for k, v in HIGH.items()}


# No tree in a pit building or through the seats of a stand.
for t in RACE.get("things") or []:
    if t["model"] in KIT and t["model"] not in NAMES:
        b = np.array([c[:] for c in KIT[t["model"]]["best"].bound_box]) * float(t.get("scale", 1.0))
        if np.ptp(b[:, 2]) > 2.2 and not t["model"].startswith(("gantry", "foot_bridge", "road_bridge", "wire")):
            a = -math.radians(t.get("turn_deg", 0.0))
            r = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
            taken.outline(np.array([(x, y) for x, y in ((b[:, 0].min() - 2, b[:, 1].min() - 2), (b[:, 0].max() + 2, b[:, 1].min() - 2), (b[:, 0].max() + 2, b[:, 1].max() + 2), (b[:, 0].min() - 2, b[:, 1].max() + 2))]) @ r + t["at"])
for r in RACE.get("rows") or []:
    if r["model"] in KIT and r["model"] not in NAMES:
        b = np.array([c[:] for c in KIT[r["model"]]["best"].bound_box])
        taken.put(close_points(np.array(r["line"], float)), int(np.ptp(b[:, 1]) / 4) + 1)

# What the photographs tell of the woods beside the road: along these lines, and as far behind them as one sees, stand these trees.
SEEN = []
for w in TOWN.get("woods_seen") or []:
    if fits_ := [k for k in w["trees"] if k in HIGH]:
        SEEN.append((close_points(np.array(w["line"], float), 8.0), fits_, float(w.get("tall_m", 0))))
SEEN_AT = KDTree(max(1, sum(len(p) for p, _, _ in SEEN)))
for n_, (x, y) in enumerate(q for p, _, _ in SEEN for q in p):
    SEEN_AT.insert((x, y, 0), n_)
SEEN_AT.balance()
SEEN_IS = [k for k, (p, _, _) in enumerate(SEEN) for _ in p]


def seen_here(x, y):
    """(kinds, how tall) of the wood that a photograph shows here, or None."""
    _, n, d = SEEN_AT.find((float(x), float(y), 0)) if SEEN else (0, None, 1e9)
    return SEEN[SEEN_IS[n]][1:] if n is not None and d < 120 else None


def plant(x, y, tall, kinds=None):
    """One tree, its kind by lot out of those that grow here; what is lower than 3 m is a bush. What nobody sees from near is a simpler one."""
    if tall >= 5 and (told := seen_here(x, y)):
        kinds = told[0]
    fits = kinds or [k for k in grows if (k in ("shrub", "scrub")) == (tall < 3)] or grows or (["shrub"] if tall < 3 else ["broad"] * 6 + ["tall"])
    kind = fits[rng.integers(len(fits))]
    s, t = float(np.clip(tall / TALL[kind], 0.4, 2.2)), rng.uniform(0, 2 * math.pi)
    # A crown in the wood is narrower than that of a tree alone.
    c, d = s * math.cos(t), s * math.sin(t)
    planted[HIGH[kind], to_road((x, y)) > 45].append(((x, y, height(x, y)), ((c, -d, 0), (d, c, 0), (0, 0, s))))


for x, y, tall in LAND.get("trees_at") or []:
    if to_road((x, y)) > 1.0:
        plant(x, y, tall)
taken.put(np.array([(t[0][0], t[0][1]) for v in planted.values() for t in v] or [(C[0, 0], C[0, 1])]))
for x, y, tall in TOWN.get("trees") or []:
    if not taken((x, y))[0]:
        plant(x, y, tall if tall > 0 else float(np.clip(rng.normal(8, 2.2), 4, 15)))
# A wood as thick as a real one: near the road a tree every 5.5 m, farther out, where only its roof is seen, every 7.5 m and more.
LEAVES = {"needles": (["spruce"] if "spruce" in HIGH else ["tall"], (21.0, 3.0)), "leaves": (["beech"] if "beech" in HIGH else ["broad"], (17.0, 3.0)),
          "both": ([k for k in ("spruce", "beech") if k in HIGH] or ["broad", "tall"], (19.0, 3.0))}
woods = [np.array(w, float) for w in TOWN.get("woods") or []]
leaves = list(TOWN.get("wood_leaves") or [])
wide_wood = sum(abs(area2(w)) / 2 for w in woods)
MOST_TREES = 60000
thin = math.sqrt(max(1.0, wide_wood / 45 / MOST_TREES))
for i, w in enumerate(woods):
    kinds_, (mean, spread) = LEAVES.get(leaves[i] if i < len(leaves) else "?", (None, (12.0, 3.0)))
    if kinds_ is None or (grows and not {"spruce", "beech"} & set(grows) and "tree_kinds" in LAND):
        kinds_ = [k for k in grows if k not in ("shrub", "scrub")] or None
    for step, near_, far_ in (5.5 * min(thin, 1.3), -1e9, 150.0), (7.5 * thin, 150.0, 1000.0):
        nx_, ny_ = np.ceil(np.ptp(w, axis=0) / step).astype(int) + 1
        if nx_ * ny_ > 4_000_000:
            continue
        g = np.stack(np.meshgrid(np.arange(nx_), np.arange(ny_)), -1).reshape(-1, 2).astype(float)
        g[:, 0] += (g[:, 1] % 2) * 0.5
        q = w.min(0) + (g + rng.uniform(-0.32, 0.32, g.shape)) * step
        q = q[((q > box[0] - 200) & (q < box[1] + 200)).all(1)]
        q = q[within(w, q)] if len(q) else q
        for x, y in q[~taken(q)] if len(q) else []:
            if near_ <= to_road((x, y)) < far_:
                m = (told[1] if (told := seen_here(x, y)) else 0) or mean
                plant(x, y, float(np.clip(rng.normal(m, spread * m / mean), m * 0.6, m * 1.4)), kinds_)
# Where a photograph shows a wood and the map has none, it stands 25 m deep behind its edge.
for p, fits_, tall in SEEN:
    if len(p) < 2:
        continue
    way = np.gradient(p, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    aside = np.stack([-way[:, 1], way[:, 0]], 1)
    middle = p[len(p) // 2]
    if to_road(middle + 6 * aside[len(p) // 2]) < to_road(middle):
        aside = -aside
    n_, r = np.meshgrid(np.linspace(0, len(p) - 1, max(2, int(len(p) * 8 / 5.5))), np.arange(1.0, 25, 5.5))
    n_, r = n_.ravel() + rng.uniform(-0.2, 0.2, n_.size), r.ravel() + rng.uniform(-1.2, 1.2, n_.size)
    n_ = np.clip(n_, 0, len(p) - 1)
    q = np.stack([np.interp(n_, np.arange(len(p)), (p[:, k])) + r * np.interp(n_, np.arange(len(p)), aside[:, k]) for k in (0, 1)], 1)
    q = q[~taken(q)]
    for w in woods:
        q = q[~within(w, q)] if len(q) else q
    for x, y in q:
        if to_road((x, y)) > 3:
            tall_ = tall or 15.0
            plant(x, y, float(np.clip(rng.normal(tall_, tall_ / 7), tall_ * 0.6, tall_ * 1.4)), fits_)
# Trees that the map only counts stand in clumps on the hills beyond the measured land, bushes near the road.
lone = int(LAND.get("trees") or 0) if "trees" in LAND else 0
centre, half = (box[0] + box[1]) / 2, (box[1] - box[0]) / 2
for k in range(max(lone // 42, 0)):
    t = rng.uniform(0, 2 * math.pi)
    d = np.array([math.cos(t), math.sin(t)])
    at = centre + d * (min(half[0] / max(abs(d[0]), 1e-6), half[1] / max(abs(d[1]), 1e-6)) + rng.uniform(40, 160))
    for x, y in at + rng.normal(0, 1, (42, 2)) * (45, 18) @ np.array([(-d[1], d[0]), d]):
        plant(x, y, float(np.clip(rng.normal(9, 2), 4, 15)))
q = rng.uniform(C[:, :2].min(0) - 180, C[:, :2].max(0) + 180, (int(LAND.get("shrubs") or 0), 2))
for x, y in q[~taken(q)] if len(q) else []:
    if to_road((x, y)) > 4:
        plant(x, y, float(rng.uniform(1.0, 2.4)))


# ---------- pits, bridges, boards, huts, vines: what the layout names
for t in RACE.get("things") or []:
    a, s = -math.radians(t.get("turn_deg", 0.0)), float(t.get("scale", 1.0))
    stand(t["model"], *map(float, t["at"]), np.array(front_to(math.cos(a), math.sin(a))) * s, float(t.get("up_m", 0.0)))
for r in RACE.get("rows") or []:
    p, s = np.array(r["line"], float), float(r.get("scale", 1.0))
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    at = np.r_[0, np.cumsum(d)]
    first = float(r.get("first_m", 0.0))
    free = at[-1] - first - float(r.get("last_m", 0.0))
    repeat = float(keepsake(r["model"])[0].get("repeat_m", 0.0)) * s
    many = int(r.get("count") or max(1, round(free / float(r.get("step_m") or repeat or 4.0))))
    step, side = free / many, 1 if tag(r.get("faces"), "Right") == "Left" else -1
    for i in range(many):
        m = first + (i + 0.5) * step
        k = min(int(np.searchsorted(at, m, "right")) - 1, len(d) - 1)
        way = (p[k + 1] - p[k]) / d[k]
        front = np.array([-way[1], way[0]]) * side
        x, y = p[k] + way * (m - at[k]) - front * float(r.get("back_m", 0.0))
        shape = np.array(front_to(*(way * side))) * s
        shape[:, 0] *= step / repeat if repeat else 1.0
        stand(r["model"], float(x), float(y), shape, float(r.get("up_m", 0.0)))
say(f"things of the layout: {singles} pieces")
for deep, name, x, y in sorted(tall_plinths, reverse=True)[:12]:
    say(f"  {name} at {x:.0f}, {y:.0f} stands on {deep:.1f} m of masonry: is its place right, or is there a storey below?")
if strange:
    say("not in the kit, a box stands in: " + ", ".join(f"{k} ({v})" for k, v in strange.items()))

for (model, far_), s in planted.items():
    best, middle = keepsake(model)
    best = middle if far_ else best
    called = NAMES[model] + ("_Far" if far_ else "")
    me = bpy.data.meshes.new(called)
    me.vertices.add(len(s))
    me.vertices.foreach_set("co", np.array([t[0] for t in s], np.float32).ravel())
    four = np.zeros((len(s), 4, 4), np.float32)
    four[:, 3, 3] = 1
    four[:, :3, :3] = np.array([t[1] for t in s])
    me.attributes.new("shape", "FLOAT4X4", "POINT").data.foreach_set("value", four.transpose(0, 2, 1).ravel())
    light = rng.uniform(0.82, 1.08, (len(s), 1)) * rng.uniform(0.94, 1.06, (len(s), 3))
    me.attributes.new("tint", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", light.astype(np.float32).ravel())
    me.attributes.new("above_ground", "FLOAT", "POINT")
    me.update()
    host(called, PLANTS, PLANT, me, Best=best, In_The_Viewport=middle, Ground=ground)
say("plants:", ", ".join(f"{len(s)} {NAMES[k].replace('_', ' ').lower()}{' far off' if far_ else ''}" for (k, far_), s in planted.items()) or "none")

# ---------- places on the lap, and what is painted there
start = RACE.get("start")
s0 = kd.find((start[0], start[1], 0))[1] if start else int(round(node_s[0])) % n


def marker(name, kind, x, y, turn=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type, e.empty_display_size = ("SINGLE_ARROW", 2.0) if turn is not None else ("PLAIN_AXES", 4.0)
    e.location, e["kind"] = (x, y, height(x, y) + 0.5), kind
    cols["lap"].objects.link(e)
    if turn is not None:
        e.rotation_euler, e["turn_deg"] = (0, 0, -math.radians(turn)), turn


places = [(*map(float, g["at"]), float(g.get("turn_deg", 0.0))) for g in RACE.get("grid_at") or []]
if not places:
    g = dict(slots=24, first_m=6.0, gap_m=4.0, side_m=2.2, pole="Left") | {k: v for k, v in (RACE.get("grid") or MAP.get("grid") or LAND.get("grid") or {}).items()}
    for i in range(int(g["slots"])):
        k = int(round(s0 - g["first_m"] - g["gap_m"] * i)) % n
        x, y = C[k, :2] + RIGHT[k] * g["side_m"] * (1 if (i % 2 == 0) == (tag(g["pole"]) == "Right") else -1)
        places.append((float(x), float(y), math.degrees(math.atan2(ahead[k, 0], ahead[k, 1])) % 360))
for i, g in enumerate(places):
    marker(f"Grid_{i + 1:02d}", "GRID", *g)
for i, g in enumerate(RACE.get("pits") or []):
    marker(f"Pit_{i + 1:02d}", "PIT", *map(float, g["at"]), float(g.get("turn_deg", 0.0)))
for i, g in enumerate(RACE.get("sectors") or []):
    marker(f"Sector_{i + 1:02d}", "SECTOR", *map(float, g))
marker("Start", "START", *C[s0, :2].tolist())
v, f = [], []


def paint(at, along, right, a0, a1, r0, r1, cuts=1):
    """A painted strip from `a0` to `a1` metres ahead, from `r0` to `r1` to the right."""
    for k in range(cuts):
        x, y = r0 + (r1 - r0) * k / cuts, r0 + (r1 - r0) * (k + 1) / cuts
        f.append(tuple(range(len(v), len(v) + 4)))
        v.extend([(*(at + along * a + right * b), 0.0) for a, b in ((a0, x), (a0, y), (a1, y), (a1, x))])


paint(C[s0, :2], ahead[s0], RIGHT[s0], -0.25, 0.25, -HW[s0] + 0.1, HW[s0] - 0.1, 12)
for x, y, t in places:
    a = np.array([math.sin(math.radians(t)), math.cos(math.radians(t))])
    b = np.array([a[1], -a[0]])
    paint(np.array([x, y]), a, b, 0.0, 0.12, -1.25, 1.25, 2)
    for s in (-1.25, 1.13):
        paint(np.array([x, y]), a, b, -0.9, 0.0, s, s + 0.12)
me = bpy.data.meshes.new("Painted_Marks")
me.from_pydata(v, [], f)
me.materials.append(material("road_line"))
host("Painted_Marks", cols["lap"], MARKS, me, Ground=ground, Sheets_Below=whole, Road_Pressed_Flat=pressed, Lift_Beside_It=0.02)

# ---------- cameras round the lap, sun, sky


def camera(name, eye, aim, fov=0.85):
    c = bpy.data.cameras.new(name)
    c.sensor_fit = "VERTICAL"
    # Near and far too wide apart, and flat things that lie on each other flicker.
    c.angle_y, c.clip_start, c.clip_end = fov, max(0.1, (Vector(eye) - Vector(aim)).length / 300), 20000
    o = bpy.data.objects.new(name, c)
    VIEW.objects.link(o)
    o.location, o.rotation_euler = eye, (Vector(aim) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    return o


wide = float(np.ptp(C[:, :2], axis=0).max())
middle = Vector(((C[:, :2].min(0) + C[:, :2].max(0)) / 2).tolist() + [float(C[:, 2].mean())])
scene.camera = camera("01 whole circuit", middle + Vector((-0.25, -0.95, 0.75)) * wide, middle, 0.75)
for i in range(8):
    k = (s0 + i * n // 8) % n
    at, to = Vector(C[k]), Vector(C[(k + 40) % n])
    camera(f"{2 * i + 2:02d} seat, {i * n // 8} m", at + Vector((0, 0, 1.15)), to + Vector((0, 0, 1)))
    back = Vector((*(-ahead[k]), 0)) * 60
    camera(f"{2 * i + 3:02d} air, {i * n // 8} m", at + back + Vector((0, 0, 55)), Vector(C[(k + 60) % n]))
EL, AZ = math.radians(32), math.radians(317 if ABOUT and (ABOUT.get("location") or {}).get("lat", 1) < 0 else 220)
sun = bpy.data.lights.new("sun", "SUN")
sun.energy, sun.angle, sun.color = 5.0, math.radians(0.53), (1.0, 0.95, 0.88)
so = bpy.data.objects.new("sun", sun)
VIEW.objects.link(so)
so.rotation_euler = Vector((math.sin(AZ) * math.cos(EL), math.cos(AZ) * math.cos(EL), math.sin(EL))).to_track_quat("Z", "Y").to_euler()
so.location = (0, 0, 400)
w = bpy.data.worlds.new("sky")
scene.world = w
if not w.node_tree:
    w.use_nodes = True
t = w.node_tree
t.nodes.clear()
sky, bg, end = (t.nodes.new(k) for k in ("ShaderNodeTexSky", "ShaderNodeBackground", "ShaderNodeOutputWorld"))
sky.sky_type, sky.sun_disc, sky.sun_elevation, sky.sun_rotation = "MULTIPLE_SCATTERING", False, EL, AZ
bg.inputs[1].default_value = 0.05
sky.location, bg.location, end.location = (-300, 0), (0, 0), (250, 0)
# Under the horizon lies hazy land, not the sky's own dark sea.
way, parts_, up, below, haze, tone = (t.nodes.new(k) for k in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMath", "ShaderNodeMapRange", "ShaderNodeMix", "ShaderNodeCombineXYZ"))
up.operation, up.inputs[1].default_value = "MAXIMUM", 0.01
below.inputs[1].default_value, below.inputs[2].default_value = 0.0, -0.03
haze.data_type, haze.blend_type, haze.inputs[7].default_value = "RGBA", "MULTIPLY", (0.42, 0.47, 0.40, 1)
for k, x in zip((way, parts_, up, tone, below, haze), (-1300, -1100, -900, -700, -500, -150)):
    k.location = (x, -250)
for a, z in ((way.outputs["Generated"], parts_.inputs[0]), (parts_.outputs[2], up.inputs[0]), (parts_.outputs[0], tone.inputs[0]), (parts_.outputs[1], tone.inputs[1]),
             (up.outputs[0], tone.inputs[2]), (tone.outputs[0], sky.inputs["Vector"]), (parts_.outputs[2], below.inputs[0]), (below.outputs[0], haze.inputs[0]), (sky.outputs[0], haze.inputs[6]), (haze.outputs[2], bg.inputs[0])):
    t.links.new(a, z)
t.links.new(bg.outputs[0], end.inputs[0])
r = scene.render
r.resolution_x, r.resolution_y, r.engine = 1920, 1080, "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 32
scene.view_settings.view_transform = "Khronos PBR Neutral"
scene.unit_settings.system = "METRIC"

# ---------- what is seen
for o in HELP.objects:
    o.hide_viewport = o.hide_render = True


def layers(lc):
    yield lc
    for c in lc.children:
        yield from layers(c)


for lc in layers(bpy.context.view_layer.layer_collection):
    if lc.collection == MODELS:
        lc.exclude = True
    # Hundreds of guides at once hide the picture: the road's is on, the others have their eye beside their name.
    if lc.collection in GUIDE.values():
        lc.hide_viewport = True
    # What stands in two collections is seen until both are shut.
    if lc.collection.name.startswith("Under "):
        lc.hide_viewport = lc.collection.hide_render = True
SP.hide_render = cols["lap"].hide_render = False
for o in bpy.data.objects:
    if o.type == "CURVES":
        o.hide_render = True  # guides are for the eye, not for a picture
cols["lap"].color_tag, SP.color_tag = "COLOR_05", "COLOR_02"
for sc in bpy.data.screens:
    for a in sc.areas:
        for v in a.spaces:
            if v.type == "VIEW_3D":
                v.clip_start, v.clip_end = 0.5, 20000
                v.shading.type, v.shading.color_type = "SOLID", "MATERIAL"
                v.region_3d.view_perspective, v.region_3d.view_location, v.region_3d.view_distance = "PERSP", middle, wide * 1.2
page = bpy.data.texts.new("Read me")
page.write(f"""{scene.name}, made by the circuit skill out of open data. Metres, x east, y north, z up.

Nothing here is baked. Geometry Nodes make everything out of the guides in the collection 00_Guides:

- Road: select Road_Main_Spline, press Tab, move its points. Kerbs, areas, walls and land follow.
  Its points have width_left, width_right (from the middle, m), bank_deg (+ lifts the right edge), crown, kerb_left, kerb_right (0 or 1),
  kerb_left_style, kerb_right_style (0 {" and ".join(LAND.get("kerb_colours") or ["red", "white"])}, 1 with blue, 2 white), verge_left, verge_right.
  To change one: in Edit Mode choose the points and the attribute (Properties, Data, Attributes), then Curves, Set Attribute.
- Strip_..: paint and gravel that lie along the road follow it by themselves; From, To, Inner and Outer in the modifier say where, in metres.
- Areas, walls, streets, buildings: each has a guide of its own. Open the eye beside "Guides: ..." to see them.
- An area lies on the ground and on the areas below it that are near. One that is moved far away, onto another area: select it in the outliner and choose that other area
  under "Sheets Below" in its modifier. If it is to lie on several, and is in a higher layer than all of them, link them into the collection "Under Layer ..." of its layer
  instead (drag them there with Ctrl). What it lies on must not lie on it in turn.
- Sizes and materials: select the object in the outliner, its modifier has them. Walls take another model under "Piece".
- Bridges and tunnels lie in "08_Bridges_and_Tunnels", if there are any: deck, pillars, walls and lamps are made by nodes from the lines in there. The land is cut open where a tunnel lies: move its mouths in the recipe, not here.
- Trees: one point is one tree. Points added in Edit Mode become trees too.
- The models lie in the collection "07_Models (hidden)": change one there, and it changes everywhere.
- Cameras: 01 the whole, the others go round the lap, even numbers at the height of a driver's eyes, odd ones from the air.

Sources (whoever gives this file on has to name them, and to keep to what they ask):
""" + "\n".join(f"- {q.get('what', '')}: {q.get('licence', '')}" for q in ABOUT.get("sources") or []) + "\n")
page.cursor_set(0)
for o in scene.objects:
    o.select_set(False)
bpy.context.view_layer.objects.active = sp
sp.select_set(True)
notes = [(o.name, w.message) for o in scene.objects for m in o.modifiers if m.type == "NODES" for w in m.node_warnings]
if notes:
    say(f"{len(notes)} warnings of the nodes, the first: {notes[0][0]}: {notes[0][1]}")
surfaces.dress(PHOTO)
# Models that this circuit does not use stay out of the file.
for o in [o for o in bpy.data.objects if not o.users_collection]:
    bpy.data.objects.remove(o)
for many in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
    for d in [d for d in many if not d.users or (d.users == 1 and d.use_fake_user)]:
        many.remove(d)
bpy.ops.file.pack_all()
# No folder of this machine stays in the file.
for i in bpy.data.images:
    if i.filepath:
        i.filepath = "//" + os.path.basename(i.filepath)
    for q in i.packed_files:
        q.filepath = "//" + os.path.basename(q.filepath)
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
say(f"{len(scene.objects)} objects in {time.time() - T0:.0f} s")
