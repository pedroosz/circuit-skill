"""A lap on more than one level: its own bridges, bridges over it, tunnels, and a lap that goes over itself. The recipe says them in the words of a long road's tile, `[[bridge]]`, `[[over]]`, `[[tunnel]]`, with the metres of the lap;
what they are made of comes from the same places as there. The land has one height at each place: it follows the road only where the road lies on it, neither on a deck nor in a tunnel. Which metres those are is said once,
by `marks`, and everything else asks that."""

import json
import math
import tomllib
from pathlib import Path

import numpy as np
import shapely

import crossings
import measured
import over
import tunnel
from ground import OBJECT, STANDING, knows_bridges
from shape import meetings  # noqa: F401  (others ask for it here)

GROUND, BRIDGE, TUNNEL = 0, 1, 2
WORDS = ("bridge", "over", "tunnel", "nothing")
CLEAR = 6.0  # metres from the road below up to a deck's surface, where no survey shows both
AROUND = 25.0  # metres of the road before and behind a crossing where another piece of the lap may be the nearest one from above
FINE = 1.5  # metres: the squares of the land round a tunnel


def itself_file(recipe):
    """What `crossings` wrote down by itself."""
    return recipe["file"].with_suffix(".crossings.toml")


def said(recipe, itself=True):
    """What the recipe says of them, looked through. `itself`: with what `crossings` wrote down where the recipe says nothing."""
    from stock import KINDS

    if itself and "file" in recipe and (file := itself_file(recipe)).is_file():
        hand, auto = said(recipe, False), said(tomllib.loads(file.read_text()) | {"file": file}, False)
        return {what: hand[what] + rows for what, rows in crossings.unsaid(auto, hand, entered).items()}
    out = {}
    for what in WORDS:
        need, may = (words.split() for words in KINDS[what])
        may = [*may, "why", *(["up_m"] if what == "bridge" else [])]
        rows = recipe.get(what, [])
        if not isinstance(rows, list):
            raise SystemExit(f"{recipe.get('file', 'the recipe')}: write [[{what}]], with two brackets: there may be several")
        for i, q in enumerate(rows, 1):
            at = f"{recipe.get('file', 'the recipe')}, [[{what}]] number {i}: "
            if gone := [k for k in need if k not in q]:
                raise SystemExit(f"{at}{', '.join(gone)} is missing")
            if odd := [k for k in q if k not in (*need, *may)]:
                raise SystemExit(f"{at}nobody knows {', '.join(odd)}; it may have {', '.join([*need, *may])}")
            if "along" in q and len(q["along"]) != 2:
                raise SystemExit(f"{at}`along` has two numbers, from metre and to metre")
            if what != "nothing" and "along" in q and not q["along"][0] < q["along"][1]:
                raise SystemExit(f"{at}it goes from metre {q['along'][0]} to {q['along'][1]}. One that lies over the start line cannot be built: put `start` of the recipe somewhere else")
        out[what] = [q | {"stretch": 1} for q in rows]
    return out


def on_metres(along, long, n):
    """From and to in metres of the lap as numbers of a closed row of `n` places; the last is past the end where it goes over the start line."""
    a, b = (float(v) * n / long for v in along)
    return a, b + n * (b < a)


def marks(entries, n, long):
    """For each of `n` places round the lap: does the road lie on the ground there, on a deck of its own, or in a tunnel?"""
    out = np.zeros(n, "u1")
    for what, mark in (("bridge", BRIDGE), ("tunnel", TUNNEL)):
        for q in entries.get(what, []):
            a, b = on_metres(q["along"], long, n)
            out[np.arange(int(np.ceil(a)), int(np.floor(b)) + 1) % n] = mark
    return out


def unsaid(pairs, mark):
    """Those of them of which nobody has said which piece goes over the other."""
    n = len(mark)
    on = lambda i: mark[np.arange(i - 3, i + 4) % n].any()
    return [(i, k, h) for i, k, h in pairs if on(i) == on(k) and not (mark[i % n] == TUNNEL) != (mark[k % n] == TUNNEL)]


def which(i, k, h):
    """The sentence for one of them."""
    text = f"the lap crosses itself at its metres {i} and {k}"
    if abs(h) > 2.5:
        text += f", which lies {abs(h):.1f} m {'over' if h > 0 else 'under'} the first"
    return text + ". Say in the recipe which one is on a bridge, [[bridge]] along = [from, to], or in a tunnel, [[tunnel]]: references/levels.md. Two pieces that meet at one height cannot be built"


def crossing_zone(pairs, n, reach=AROUND):
    """The metres near a place where the lap goes over itself: whoever asks from above for the nearest piece of road may get the other one there."""
    out = np.zeros(n, bool)
    for i, k, _ in pairs:
        for m in (i, k):
            out[np.arange(int(m - reach), int(m + reach) + 1) % n] = True
    return out


def below(c, l, r, pairs, mark):
    """The metres that a deck of the lap's own hides from above."""
    n, out = len(c), np.zeros(len(c), bool)
    for i, k, _ in pairs:
        top, low = (i, k) if mark[i] == BRIDGE else (k, i)
        a, b = (np.arange(m - 40, m + 41) % n for m in (top, low))
        d = np.hypot(*(c[b][:, None] - c[a][None]).transpose(2, 0, 1)).min(1)
        out[b[d < max(l[top], r[top]) + 3]] = True
    return out


def through(c, right, l, r, a, b, line):
    """In a tunnel nobody sees the road: from metre `a` to metre `b` it runs beside the map's line `line` as it does at both mouths."""
    from scipy.spatial import cKDTree

    n, k = len(c), np.arange(a, b + 1)
    q = np.asarray(line, float)
    q = q[:-1] if np.hypot(*(q[0] - q[-1])) < 1e-6 else q
    s = np.r_[0, np.cumsum(np.hypot(*(np.roll(q, -1, 0) - q).T))]
    fine = np.stack([np.interp(np.arange(0, s[-1], 0.5), s, np.r_[q[:, j], q[:1, j]]) for j in (0, 1)], 1)
    ends = c[[a % n, b % n]]
    i, j = cKDTree(fine).query(ends)[1]
    if (j - i) % len(fine) > (i - j) % len(fine):  # the map's line runs the other way
        fine = fine[::-1]
        i, j = len(fine) - 1 - i, len(fine) - 1 - j
    way = fine[np.arange(i, j + 1 + len(fine) * (j < i)) % len(fine)]
    t = np.linspace(0, 1, len(k))[:, None]
    way = np.stack([np.interp(t[:, 0], np.linspace(0, 1, len(way)), way[:, v]) for v in (0, 1)], 1)
    way = way + (1 - t) * (ends[0] - way[0]) + t * (ends[1] - way[-1])
    c, right, l, r = c.copy(), right.copy(), l.copy(), r.copy()
    c[k % n] = way
    for w in (l, r):
        w[k % n] = (1 - t[:, 0]) * w[a % n] + t[:, 0] * w[b % n]
    d = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    right[k % n] = np.stack([d[:, 1], -d[:, 0]], 1)[k % n]
    return c, right, l, r


def raised(up, entries, pairs, mark, long):
    """The heights of the lap's own bridges where the source has one height for both roads: the deck runs evenly from end to end, and as high over what goes below as `up_m` says. -> heights, sentences about what was guessed. One height for every metre."""
    up, told, n = up.copy(), [], len(up)
    for q in entries.get("bridge", []):
        a, b = (int(round(v)) for v in on_metres(q["along"], long, n))
        k = np.arange(a, b + 1)
        t = (k - a) / max(b - a, 1)
        up[k % n] = (1 - t) * up[a % n] + t * up[b % n]
        for i, j, _ in pairs:
            top, low = (i, j) if (i - a) % n <= b - a else (j, i)
            if (top - a) % n > b - a:
                continue
            want = float(q.get("up_m", CLEAR)) - (up[top % n] - up[low % n])
            if want > 0.05 and ("up_m" in q or want > CLEAR - 5.0):
                # Both roads give way, each over a length that a road can climb: most of it the upper one.
                far = max(120.0, 40 * want)
                m = np.arange(int(-far), int(far) + 1)
                bump = lambda m, half: np.where(np.abs(m) < half, 1, 0.5 + 0.5 * np.cos(np.pi * np.clip((np.abs(m) - half) / (far - half), 0, 1)))
                up[(top + m) % n] += want * bump(m, min((b - a) / 2, far / 2))
                told.append((a, b % n, f"the deck was laid {float(q.get('up_m', CLEAR)):.1f} m over the road below it, {want:.1f} m more than the heights have: `up_m` of its [[bridge]] says how high it is"))
    return up, told


def objects(p, lap, here):
    """The laser's points as `over.find` wants them: what stands high over the road or over the ground, plants left out, is an object. Some surveys know the kind, some call a deck ground."""
    q, z = np.stack([p["x"], p["y"]], 1).astype(float), np.asarray(p["z"], float)
    part = lap.parts[0]
    d, i = part["tree"].query(q, distance_upper_bound=60.0)
    near = np.isfinite(d)
    q, z, i, kind = q[near], z[near], i[near], np.asarray(p["kind"])[near].copy()
    over_it = (d[near] < np.maximum(part["paved_right"], -part["paved_left"])[i] + 1) & (z - part["up"][i] > 2.5)
    high = np.where(over_it, 9.0, np.where((kind == 2) & knows_bridges(p), 0.0, z - here(q)))
    kind = np.where((high > 2.5) & ~np.isin(kind, [v for v in STANDING if v not in (6, OBJECT)]), OBJECT, np.where(kind == OBJECT, 1, kind))
    return {"x": q[:, 0], "y": q[:, 1], "z": z, "kind": kind}


# --- what `trace` tells ------------------------------------------------------------------------------------------------
def listed(folder, place, lap, here, points, shift=(0.0, 0.0)):
    """Everything that passes over the lap and under it (crossings.py), out of the map and, if there is one, the laser. -> rows, ways, the decks over it"""
    file, ways = folder / "town.json", []
    if file.is_file():
        for e in json.loads(file.read_text())["elements"]:
            if e["type"] == "way" and e.get("geometry") and e.get("tags") and any(k in e["tags"] for k in ("highway", "railway", "waterway")):
                ways.append((e["tags"], (place.line([[g["lat"], g["lon"]] for g in e["geometry"] if g]) + shift).tolist()))
    decks = over.find(lap, objects(points, lap, here), here) if points is not None else []
    rows = crossings.find(lap, ways, here, decks, points)
    if points is not None:
        rows = crossings.mouths(lap, rows, objects(points, lap, here))
    return rows, ways, decks


def entered(entries):
    """The recipe's entries as `crossings.said` asks for them."""
    return [(what, 1, *(float(v) for v in q["along"])) for what in ("bridge", "tunnel", "nothing") for q in entries.get(what, [])] + [("over", 1, float(q["at"][0]), float(q["at"][0])) for q in entries.get("over", [])]


def crossed(recipe, folder):
    """`circuit.py crossings`: the list, the entries that need nobody, and a picture of every place."""
    from PIL import Image

    import strips
    from sources import Place

    t, entries = json.loads((folder / "trace.json").read_text()), entered(said(recipe, itself=False))
    way, n = strips.way_of(t["nodes"]), len(t["nodes"])
    at = lambda v: np.interp(np.arange(len(way.c)) * n / len(way.c), np.arange(n + 1), np.r_[v, v[:1]])
    lap = crossings.Lap(way.c, way.right, way.l, way.r, at([q["z"] for q in t["nodes"]]), np.tan(np.radians(at([q["bank"] for q in t["nodes"]]))))
    bare = np.load(folder / "bare.npz")
    from ground import Grid

    earth, high = Grid(bare["box"], float(bare["cell"])), bare["bare"]
    here = lambda q: earth.at(high, np.asarray(q, float))
    points = dict(np.load(folder / "points.npz")) if (folder / "points.npz").is_file() else None
    rows, ways, decks = listed(folder, Place(recipe["where"], recipe.get("metres")), lap, here, points, t["shift"])
    seen = objects(points, lap, here) if points else {k: np.zeros(0) for k in ("x", "y", "z", "kind")}
    west, north, cell, *_ = t["above"]
    above = np.asarray(Image.open(folder / "above.png").convert("RGB"))

    def look(q):
        i, j = ((q[..., 0] - west) / cell).astype(int), ((north - q[..., 1]) / cell).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < above.shape[1]) & (j < above.shape[0])
        return np.where(ok[..., None], above[np.clip(j, 0, above.shape[0] - 1), np.clip(i, 0, above.shape[1] - 1)], 40)

    crossings.pictures(lap, rows, ways, seen, look, folder / "crossings")
    crossings.told(rows, entries)
    file = itself_file(recipe)
    was = file.read_text() if file.is_file() else ""
    made = measured.written(file, rows, lap, decks, points, here, stretches=False) if points else []
    crossings.close(rows, entries, made, folder / "crossings", file)
    if (file.read_text() if file.is_file() else "") != was:
        print("What it wrote is new: run `trace` again, which lays the road over the bridges and through the tunnels")
    if points is None:
        print("  there is no laser here: what the open map does not know is not in the list. Look the lap over in the photo")


# --- what `write` makes ------------------------------------------------------------------------------------------------
def patch(tubes, corner, z, net):
    """The land round the tunnels, cut open at their mouths: whole blocks of the land's squares, finer inside, whose rim is that of the squares round it. -> {cells: which squares it takes the place of, points, corners, count, free,
    at: column and row of the points on its rim, -1 elsewhere}. `net`: the land's grid; `z`: heights every metre from `corner` on."""
    import lay

    cell, west = net["cell"], np.asarray(net["at"], float)
    round_ = shapely.union_all([t.outline(tunnel.BESIDE + 4, tunnel.BESIDE) for t in tubes])
    x = np.stack(np.meshgrid(np.arange(net["columns"] - 1), np.arange(net["rows"] - 1)), -1)
    on = shapely.intersects(round_, shapely.box(*np.moveaxis(west + x * cell, -1, 0), *np.moveaxis(west + (x + 1) * cell, -1, 0)))
    most = 2 ** max(2, round(np.log2(16 / cell)))  # as large as the blocks of blender/make.py: each is taken as a whole
    j, i = np.nonzero(on)
    cells = np.zeros_like(on)
    for b, a in {(int(b) // most, int(a) // most) for b, a in zip(j, i)}:
        cells[b * most : (b + 1) * most, a * most : (a + 1) * most] = True
    fine = max(1, int(np.ceil(cell / FINE)))
    from scipy.ndimage import binary_erosion

    inner = binary_erosion(cells, np.ones((3, 3)))
    number, places, faces = {}, [], []

    def at(a, b):
        if (a, b) not in number:
            number[a, b] = len(places)
            places.append((a, b))
        return number[a, b]

    js, is_ = np.nonzero(inner)
    for b, a in zip((js * fine).tolist(), (is_ * fine).tolist()):
        for v in range(fine):
            for u in range(fine):
                faces.append([at(a + u, b + v), at(a + u + 1, b + v), at(a + u + 1, b + v + 1), at(a + u, b + v + 1)])
    js, is_ = np.nonzero(cells & ~inner)
    for b, a in zip((js * fine).tolist(), (is_ * fine).tolist()):  # those at the rim take up the points of the finer ones beside them
        walk = [(a + k, b) for k in range(fine)] + [(a + fine, b + k) for k in range(fine)] + [(a + fine - k, b + fine) for k in range(fine)] + [(a, b + fine - k) for k in range(fine)]
        faces.append([at(*q) for k, q in enumerate(walk) if k % fine == 0 or q in number])
    places = np.array(places)
    q = west + places * (cell / fine)
    count = np.array([len(f) for f in faces])
    corners = np.concatenate([np.array(f) for f in faces])
    starts = np.r_[0, np.cumsum(count)[:-1]]
    ground = lambda v: lay.between(z, corner, v)
    land = {"points": np.c_[q, ground(q)], "corners": corners, "count": count, "mine": np.ones(len(count), bool), "middle": np.add.reduceat(q[corners], starts) / count[:, None]}
    land, of = tunnel.cut(land, [(t.outline(), tunnel.laid(t, t.over)) for t in tubes], ground)
    # The rim's points are the land's own; whatever `cut` did to their order, they are found by their place.
    p = (land["points"][:, :2] - west) / cell
    whole = np.abs(p - np.rint(p)).max(1) < 1e-4
    c = np.rint(p).astype(int)
    grown = np.pad(cells, 1)
    outside = ~(grown[1:, 1:] & grown[1:, :-1] & grown[:-1, 1:] & grown[:-1, :-1])  # a point of the grid with a square beside it that stays
    rim = whole & outside[np.clip(c[:, 1], 0, outside.shape[0] - 1), np.clip(c[:, 0], 0, outside.shape[1] - 1)]
    near = shapely.contains_xy(shapely.union_all([t.outline(tunnel.BESIDE) for t in tubes]), land["points"][:, :2])
    return {"cells": np.argwhere(cells).astype("i4"), "points": land["points"], "corners": land["corners"].astype("i4"), "count": np.asarray(land["count"]).astype("i4"), "free": np.where((of >= 0) | near, 2.0, 0.0), "at": np.where(rim[:, None], c, -1).astype("i4")}


def build(recipe, folder, entries, road, up, tilt, long, grid, net, low):
    """All that is built: {bridges, blocks, pillars, overs, tunnels, ...} in the map's heights with the metres of the written line, and the land's patch round the tunnels, or None. `road`: beside.Road metre by metre; `long`: metres of the lap that
    the recipe's numbers count; `grid`, `net`: the written land."""
    import lay
    from scipy.ndimage import map_coordinates

    n = len(road.c)
    lap = crossings.Lap(road.c, road.right, road.l, road.r, up, tilt)
    lap.folder = folder
    turn = lap.long / long
    scaled = lambda q: q | ({"along": [v * turn for v in q["along"]]} if "along" in q else {}) | ({"at": [q["at"][0] * turn, *q["at"][1:]]} if "at" in q else {}) | ({"piers": [v * turn for v in q["piers"]]} if "piers" in q and "along" in q else {})
    entries = {k: [scaled(q) for q in v] for k, v in entries.items()}
    raw = net["low"] + net["step"] * np.where(grid == 65535, 0, grid).astype(float)
    if (grid == 65535).any():
        raw[grid == 65535] = np.median(raw[grid != 65535])
    bare = lambda q: map_coordinates(raw, [(np.asarray(q, float)[:, 1] - net["at"][1]) / net["cell"], (np.asarray(q, float)[:, 0] - net["at"][0]) / net["cell"]], order=1, mode="nearest")
    m = lap.parts[0]["m"]
    s = {"stretches": [{"left": np.c_[m, lap.parts[0]["paved_left"]], "right": np.c_[m, lap.parts[0]["paved_right"]]}], "bridges": entries["bridge"], "tunnels": entries["tunnel"], "pillars": []}
    guides = [{"metres": m, "gone": m}]
    file = folder / "points.npz"
    points = None
    if file.is_file():
        p = np.load(file)
        points = objects({k: p[k] for k in ("x", "y", "z", "kind")} | {"z": p["z"] - low}, lap, bare)
    decks = over.find(lap, points, bare) if points is not None and entries["over"] else []
    for q in entries["over"]:
        over.as_read(lap, decks, q)
    s["overs"] = [one for one in decks if one.get("cut")]
    told = {}
    lay.own_bridges(lap, s, guides, bare, told)
    lay.bridges_over(lap, s, bare, told)
    told["tunnels"], ground = [], None
    if entries["tunnel"]:
        round_ = shapely.union_all([shapely.buffer(shapely.LineString(lap.at(0, np.linspace(*q["along"], 40))[:, :2]), 90) for q in entries["tunnel"]]).bounds
        a, b = np.array(net["at"]), np.array(net["at"]) + net["cell"] * (np.array([net["columns"], net["rows"]]) - 1)
        corner, far = np.maximum(np.floor(round_[:2]), np.ceil(a)), np.minimum(np.ceil(round_[2:]), np.floor(b))
        g = np.stack(np.meshgrid(np.arange(corner[0], far[0] + 1), np.arange(corner[1], far[1] + 1)), -1)
        z = bare(g.reshape(-1, 2)).reshape(g.shape[:2])
        tubes, z = lay.tunnels(lap, s, guides, z, corner, told, points or {k: np.zeros(0) for k in ("x", "y", "z", "kind")})
        ground = patch(tubes, corner, z, net)
        # Before its mouths the land stays below the asphalt, as everywhere: there it does not follow the road by itself.
        q = ground["points"]
        along, off = lap.of(0, q[:, :2])
        surface = np.interp(along, m, lap.parts[0]["up"]) + np.interp(along, m, lap.parts[0]["tilt"]) * off
        under = (off > np.interp(along, m, lap.parts[0]["paved_left"]) - 0.5) & (off < np.interp(along, m, lap.parts[0]["paved_right"]) + 0.5) & (np.abs(q[:, 2] - surface) < 1.0) & (ground["at"][:, 0] < 0)
        q[under, 2] = np.minimum(q[under, 2], surface[under] - 0.15)
        mouths = np.array([v for t in told["tunnels"] for v in (t["from"], t["to"])])
        ground["free"][under & (np.abs(along[:, None] - mouths).min(1) < 8 + np.abs(off))] = 2.0
        told["tubes"] = [np.asarray(t.outline(0.25).exterior.coords)[:-1].round(3).tolist() for t in tubes]
    st = s["stretches"][0]
    outline = lambda a, b, more: np.concatenate([lap.at(0, v := np.linspace(a, b, max(12, round((b - a) / 10))), np.interp(v, m, st["left"][:, 1]) - more)[:, :2], lap.at(0, v, np.interp(v, m, st["right"][:, 1]) + more)[::-1, :2]]).round(3).tolist()
    told["free"] = [outline(b["from"] + 0.05, b["to"] - 0.05, 12) for b in told["bridges"]]
    told["ends"] = [outline(b["from"] - 4, b["to"] + 4, 0) for b in told["bridges"]]
    told["decks"] = [np.asarray(shape.convex_hull.exterior.coords)[:-1].round(3).tolist() for shape, _ in lay.decks_of(lap, s, told)]
    told["metres"] = lap.long
    return told, ground


def bare_sides(told, road, up, tilt, walls, reach=3.5):
    """Nobody builds a bridge without anything at its rims: those sides of the lap's own bridges along which no wall runs. -> [(name, line, side)], the line on the raised rim. `walls`: their lines."""
    line, n, out = road.c, len(road.c), []
    for i, b in enumerate(told["bridges"], 1):
        k = np.arange(math.ceil(b["from"] * n / told["metres"]), math.floor(b["to"] * n / told["metres"]) + 1) % n
        ahead = np.array([-road.right[k[len(k) // 2]][1], road.right[k[len(k) // 2]][0]])
        for side, wide, cap, word in ((-1, road.l, b["caps"][0], "Left"), (1, road.r, b["caps"][1], "Right")):
            rim = line[k] + (side * wide[k])[:, None] * road.right[k]
            there = np.zeros(len(k), bool)
            for w in walls:
                q = crossings.dense(w)
                d = np.gradient(q, axis=0)
                along = np.abs(d @ ahead) > 0.7 * np.maximum(np.hypot(*d.T), 1e-9)  # one that goes through below does not count
                if along.any():
                    there |= np.hypot(*(rim[:, None] - q[along][None]).transpose(2, 0, 1)).min(1) < reach
            if there.mean() < 0.5:
                off = side * (wide[k] + max(cap - 0.25, 0.2))
                out.append((f"Bridge_{i:02d}", np.c_[line[k] + off[:, None] * road.right[k], up[k] + tilt[k] * off + 0.1].round(3).tolist(), word))
    return out


def clipped(ground, told, mark, count):
    """The areas without what of them would lie in a tunnel or below a deck of the lap's own. `count`: nodes of the lap, which strips count."""
    from shapely.geometry import Polygon

    tubes = [Polygon(q) for q in told["tubes"]] if "tubes" in told else []
    out, n = [], len(mark)
    free = np.interp(np.arange(0, count, 0.25) * n / count, np.arange(n), mark != GROUND) < 0.5
    for a in ground:
        if "strip" in a:
            side, i, j, inner, outer = a["strip"]
            at = np.arange(float(i), float(j) + count * (j < i) + 1e-6, 0.25)
            on = free[np.floor(at * 4).astype(int) % len(free)]
            if on.all():
                out.append(a)
                continue
            edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            out += [a | {"strip": [side, float(at[p] % count), float(at[q - 1] % count), inner, outer]} for p, q in zip(edge[::2], edge[1::2]) if q - p > 2]
            continue
        if "path" in a or len(a.get("points", ())) < 3:
            out.append(a)
            continue
        shape = Polygon(a["points"])
        hit = [t for t in tubes if t.intersects(shape)] if shape.is_valid else []
        if not hit:
            out.append(a)
            continue
        for t in hit:
            shape = shapely.difference(shape, t)
        for q in shapely.get_parts(shape):
            if q.geom_type == "Polygon" and q.area > 2:
                out.append(a | {"points": np.asarray(q.exterior.coords)[:-1].tolist()})
    return out


def write(place, told, ground):
    """Into the circuit's folder; what an earlier `write` left there goes."""
    for name in ("levels.json", "levels.npz"):
        (Path(place) / name).unlink(missing_ok=True)
    if told:
        (Path(place) / "levels.json").write_text(json.dumps(told, default=float))
    if ground is not None:
        np.savez_compressed(Path(place) / "levels.npz", **ground)


def read(place):
    file = Path(place) / "levels.json"
    return json.loads(file.read_text()) if file.is_file() else None


def of_line(place, line):
    """`marks` for the places of the written road as it is driven, a metre apart from the first node on."""
    out = np.zeros(len(line), "u1")
    if told := read(place):
        n = len(line)
        for what, mark in (("bridges", BRIDGE), ("tunnels", TUNNEL)):
            for q in told[what]:
                out[np.arange(int(np.ceil(q["from"] * n / told["metres"])), int(np.floor(q["to"] * n / told["metres"])) + 1) % n] = mark
    return out
