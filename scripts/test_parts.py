#!/usr/bin/env python3
"""The small parts by themselves, some seconds: what a person reads off and writes down (strips, things, woods, excuses), the ground that nobody makes nicer than
it is, the colours of the land, a hairpin whose inner edge must not fold. `test.py` runs these too:  python test_parts.py [followed tiles ...]"""

import contextlib
import io
import json
import sys
import tempfile
import tomllib
import types
import urllib.parse
from pathlib import Path

import numpy as np
import pyproj
import shapely
from PIL import Image
from scipy import ndimage as nd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import alike  # noqa: E402
import along  # noqa: E402
import asbuilt  # noqa: E402
import asked  # noqa: E402
import beside  # noqa: E402
import built  # noqa: E402
import crossings  # noqa: E402
import desk  # noqa: E402
import far  # noqa: E402
import fixes  # noqa: E402
import follow  # noqa: E402
import fronts  # noqa: E402
import lay  # noqa: E402
import led  # noqa: E402
import limits  # noqa: E402
import measured  # noqa: E402
import level as level_  # noqa: E402
import over  # noqa: E402
import pieces  # noqa: E402
import raster  # noqa: E402
import ready  # noqa: E402
import road as road_  # noqa: E402
import seam  # noqa: E402
import spans  # noqa: E402
import squares  # noqa: E402
import stock  # noqa: E402
import strokes  # noqa: E402
import strips  # noqa: E402
import things  # noqa: E402
import tile  # noqa: E402
import tint  # noqa: E402
import tunnel  # noqa: E402
import verge  # noqa: E402
import waver  # noqa: E402
import way as way_  # noqa: E402
import write  # noqa: E402
from blender import foot, steps  # noqa: E402
from check import crown_shape  # noqa: E402
import ground as ground_  # noqa: E402
from ground import Grid  # noqa: E402
from sources import Place  # noqa: E402

LAP = 1200


def refused(what, *a):
    """The words with which something is refused."""
    try:
        what(*a)
    except SystemExit as e:
        return str(e)
    raise AssertionError(f"{what.__name__} took it")


def ring(half=5.0):
    """A round lap of 1200 m, driven to the left: what is left of the road lies nearer to the middle (0, 0)."""
    a = np.arange(0, LAP, 4) / LAP * 2 * np.pi
    r = LAP / 2 / np.pi
    return {"nodes": [{"at": [r * np.cos(v), r * np.sin(v)], "right": [np.cos(v), np.sin(v)], "l": half, "r": half, "z": 100.0, "bank": 0.0, "kl": False, "kr": False} for v in a],
            "lap_m": LAP, "shift": [0, 0], "areas": [], "walls": [], "houses": [], "trees": [], "weak": []}


def recipe(t, strips_="", things_="", **more):
    (t / "r.toml").write_text('id = "r"\n')
    for name, words in (("r.strips.toml", strips_), ("r.things.toml", things_)):
        (t / name).unlink(missing_ok=True)
        if words:
            (t / name).write_text(words)
    return {"id": "r", "file": t / "r.toml", "corrections": t / "none.json", **more}


def read_off(t):
    r = LAP / 2 / np.pi
    words = f"""lap_m = {LAP}
[[pit]]
side = "right"
near = [[1150, 0.0], [20, 8.0], [100, 8.0], [160, 0.0]]
far = [[1150, 4.0], [20, 13.0], [100, 13.0], [160, 4.0]]
[[rail]]
side = "left"
kind = "TyreWall"
blocks = ["red", "yellow"]
line = [[300, 6.0], [340, 6.0], [{-(r - 11)}, 0, "map"]]
[[ground]]
side = "right"
kind = "Gravel"
inner = [[400, 0.4], [440, 0.4], [480, 3.0]]
outer = [[400, 9.0], [440, 9.0], [480, 9.0]]
[[kerb]]
side = "right"
along = [1190, 20]
"""
    got = strips.onto_map(ring(), recipe(t, words))
    far = lambda q: np.hypot(*np.asarray(q, float).T) - r
    rail = got["walls"][0]
    assert abs(far(rail["points"][0]) + 11) < 0.1 and rail["blocks"] == ["red", "yellow"], "six metres past the left edge"
    assert np.allclose(rail["points"][-1], [-(r - 11), 0]), "a place on the map stays"
    gravel = next(np.array(a["points"]) for a in got["areas"] if a["kind"] == "Gravel")
    assert abs(far(gravel).min() - (5 - 0.3)) < 0.1 and abs(far(gravel).max() - 14) < 0.1, "it begins under the road's edge"
    middle, wide = far(got["pit"]["points"]), got["pit"]["width"]
    assert 3.8 < wide < 5.2 and abs(np.median(middle) - (5 + 10.5)) < 1.2, (wide, np.median(middle))
    lane = np.array(next(a["points"] for a in got["areas"] if a.get("name") == "lane"))
    assert len(lane) > 100 and np.isfinite(lane).all()
    kerb = np.array([n["kr"] for n in got["nodes"]])
    assert kerb[0] and kerb[-1] and not kerb[20:-20].any() and not any(n["kl"] for n in got["nodes"]), "over the start line"
    assert "every metre" in refused(strips.onto_map, ring(), recipe(t, words.replace(f"lap_m = {LAP}", "lap_m = 1190")))
    assert "colr is not known" in refused(strips.onto_map, ring(), recipe(t, words.replace('blocks = ["red", "yellow"]', 'colr = "red"')))
    assert "kind is one of" in refused(strips.onto_map, ring(), recipe(t, words.replace("TyreWall", "Tires")))
    print("strips: what was read off lies where it was read")


def corrected(t):
    """What was changed on the page counts, over the drawn file and over the strips; and it is found again by its place."""
    trace = ring() | {"walls": [{"kind": "Steel", "points": [[0, 0], [5, 0], [9, 0]]}], "trees": [[50, 50, 6], [60, 50, 6]], "pit": None}
    (t / "trace.json").write_text(json.dumps(trace))
    square = lambda x: [[x, 0], [x + 9, 0], [x + 9, 9], [x, 9]]
    (t / "r.drawn.json").write_text(json.dumps({"areas": [{"name": "bay", "kind": "Paint", "colour": "red", "strip": ["left", [191, 10], [185, 48], 1, 2]}, {"kind": "Concrete", "points": square(0)}, {"kind": "Gravel", "points": square(0)}],
                                                "houses": [{"look": "hall", "height_m": 5, "points": square(40)}]}))
    r = recipe(t, "lap_m = 1200\n[[kerb]]\nside = 'left'\nalong = [100, 140]\n", drawn="r.drawn.json") | {"corrections": t / "r.fix.json"}
    r["corrections"].unlink(missing_ok=True)
    now, _, lost, before = fixes.told(r, t)
    assert not lost and [a["kind"] for a in now["areas"]] == ["Paint", "Concrete", "Gravel"] and now["walls"][0]["was"] == 0 and "was" not in now["areas"][0]
    kerb = next(k for k, n in enumerate(before["nodes"]) if n["kl"])
    at = lambda a: fixes.anchor("areas", a)
    fix = {"edges": [{"side": "l", "at": fixes.edge(before["nodes"][0], "l"), "to": 7}], "nodes": [{"at": before["nodes"][kerb]["at"], "kl": False}],
           "changed": [{"what": "areas", "at": at(before["areas"][0]), "kind": "Paint", "now": {"kind": "Asphalt"}}, {"what": "houses", "at": [49, 9], "kind": "hall", "now": {"height_m": 8}}],
           "gone": [{"what": "areas", "at": at(before["areas"][2]), "kind": "Gravel"}, {"what": "trees", "at": [60.4, 50]}, {"what": "walls", "at": [500, 500]}],
           "new": [{"what": "areas", "now": {"kind": "Grass", "points": square(80)}}], "pit": {"points": [[0, 0], [9, 0]], "width": 5}, "done": ["x"]}
    r["corrections"].write_text(json.dumps(fix))
    now, _, lost, again = fixes.told(r, t)
    assert [a["kind"] for a in now["areas"]] == ["Grass", "Asphalt", "Concrete"], "of two on one spot the kind says which is meant, and what is new lies on top"
    assert now["areas"][1]["strip"][0] == "left" and now["areas"][1]["name"] == "bay", "it stays a strip along the road"
    assert now["houses"][0]["height_m"] == 8 and len(now["trees"]) == 1 and now["pit"]["width"] == 5 and now["done"] == ["x"] and lost == ["walls at [500, 500]"], (now["houses"], lost)
    assert now["nodes"][0]["l"] == 7 and not now["nodes"][kerb]["kl"] and now["nodes"][kerb + 1]["kl"], "over the strips too"
    assert again["nodes"][0]["l"] == 5 and again["nodes"][kerb]["kl"] and again["houses"][0]["height_m"] == 5, "the page can put it back"
    r["corrections"].unlink()
    print("corrected: what the page says is said last")


def listed(t):
    box = things.kit()
    stand = next(k for k in box if k.startswith("stand"))
    words = f"""[[thing]]
what = "a stand"
photos = [1]
model = "{stand}"
at = [250, 0]
turn_deg = 90
foot_m = 97.5
[[thing]]
what = "a row"
photos = [1]
model = "{stand}"
side = "right"
along = [[600, 20.0], [640, 20.0]]
[[thing]]
what = "a pole"
why = "no model"
[[barrier]]
side = "left"
from = 300
to = 400
kind = "tyre_wall_belt"
photos = [1]
[[wood]]
side = "right"
along = [[700, 10], [800, 10]]
trees = ["spruce"]
tall_m = 24
photos = [1]
"""
    r, track = recipe(t, things_=words), ring()
    way = strips.way_of(track["nodes"])
    single, rows = things.placed(r, way)
    assert len(single) == 1 and len(rows) == 1 and single[0]["foot_m"] == 97.5, (single, rows)
    feet = things.feet(single, rows, box)
    assert feet[0][1:] == (97.5, 0) and all(q[1:] == (None, None) for q in feet[1:]) and len(feet) > 1
    x0, y0, x1, y1 = box[stand][:4]
    want = np.array([250.0, 0.0]) + [(y0 + y1) / 2, -(x0 + x1) / 2]  # its front looks east: what was depth lies along x
    assert np.allclose(np.mean(feet[0][0], 0), want), (np.mean(feet[0][0], 0), want)
    track["walls"] = [{"kind": "TyreWall", "points": strips.spot(way, "left", [[310, 6], [390, 6]]).tolist()}, {"kind": "TyreWall", "points": strips.spot(way, "left", [[500, 6], [560, 6]]).tolist()}]
    a, b = things.kinds(track, r, way)["walls"]
    assert a["piece"] == "tyre_wall_belt" and "piece" not in b, "the barrier of the list goes onto the line that was read off there, and no other"
    assert "every piece of a row" in refused(things.placed, recipe(t, things_=words.replace("along = [[600", "foot_m = 1\nalong = [[600")), way)
    r = recipe(t, things_=words)
    (line, trees, tall), = things.woods(r, way)
    assert trees == ["spruce"] and tall == 24 and abs(np.hypot(*line.T).mean() - (LAP / 2 / np.pi + 15)) < 0.2
    assert "modl is not known" in refused(things.read, recipe(t, things_=words.replace("model =", "modl =", 1)))
    own = t / "r.models"
    own.mkdir()
    (own / "one.py").write_text("SIZE = (1, 1, 1)\n")
    (own / "two.py").write_text('KINDS = {"two_long": 1, "two_short": 2}\n')
    assert things.own_models(r) == {"one", "two_long", "two_short"}, "a file may hold several"
    for f in own.iterdir():
        f.unlink()
    own.rmdir()
    print("things: placed, on their feet, barriers and woods where they were seen")


def floors():
    """How a building finds its floor: level at the ground along its front, a long one on an even fall goes with it, and a stone or a hollow moves neither."""
    at = foot.along
    assert foot.floor(100 + 0.05 * at(20), 20)[1] == 0 and 100.2 < foot.floor(100 + 0.05 * at(20), 20)[0] <= 100.5, "a short one is level, and no door lies in the earth"
    high, climbs = foot.floor(100 + 0.02 * at(200), 200)
    assert abs(high - 100) < 1e-6 and abs(climbs - 0.02) < 1e-6, "a long one steps with its site"
    assert foot.floor(100 + 0.02 * at(200) + 0.8 * (at(200) > 0), 200)[1] == 0, "a site with a wall in it is not one ramp"
    stone = np.full(len(at(30)), 100.0)
    stone[3] += 1
    assert foot.floor(stone, 30) == (100.0, 0.0)
    assert foot.has_floor("pit_building", 9) and not foot.has_floor("gantry_start", 9) and not foot.has_floor("hut", 1)
    assert foot.has_floor("signal_box", 7) and not foot.has_floor("sign_tower", 7) and not foot.has_floor("mast", 9), "by whole words"
    print("floors: the building comes to the ground")


def walls_of_houses():
    """Windows and doors lie on the walls that the road sees, under the roof, and on no wall that another house stands against."""
    ring = lambda x0, y0, x1, y1: [[x0, y0, 100.0], [x1, y0, 100.0], [x1, y1, 100.0], [x0, y1, 100.0], [x0, y0, 100.0]]
    gable = lambda x0, y0, x1, y1, low, top: [[[x0, y0, low], [x1, y0, low], [x1, (y0 + y1) / 2, top], [x0, (y0 + y1) / 2, top], [x0, y0, low]], [[x1, y1, low], [x0, y1, low], [x0, (y0 + y1) / 2, top], [x1, (y0 + y1) / 2, top], [x1, y1, low]]]
    home = {"ground": ring(0, 20, 14, 30), "roofs": gable(0, 20, 14, 30, 105.8, 109.5), "kind": "A1"}
    beside = {"ground": ring(14, 20, 24, 30), "roofs": gable(14, 20, 24, 30, 105.8, 109.5), "kind": "A1"}
    shelter, far_off = {"ground": ring(40, 20, 50, 26), "roofs": gable(40, 20, 50, 26, 103, 104), "kind": "R"}, {"ground": ring(0, 900, 14, 910), "roofs": gable(0, 900, 14, 910, 105, 108), "kind": "A1"}
    line, uses = np.c_[np.arange(-200, 200, 2.0), np.zeros(200)], {"A": "home", "R": "open"}
    q = fronts.dress([home, beside, shelter, far_off], line, uses)
    x, y, z, turn = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    assert len(q) > 30 and np.allclose(q, fronts.dress([home, beside, shelter, far_off], line, uses)), "the same house, the same face"
    assert (x < 24.01).all() and (y < 30.01).all(), "none on a mere roof or far off"
    assert (y < 29.9).all(), "none at the back, that nobody sees"
    assert not ((abs(x - 14) < 0.05) & (y > 20.1)).any(), "none where the two houses touch"
    roof = np.where(abs(y - 20) < 0.05, 105.8, 105.8 + 3.7 * (1 - abs(y - 25) / 5))
    assert (z + q[:, 5] / 2 < roof + 0.05).all() and (z - q[:, 5] / 2 > 99.9).all() and (q[:, 6] > 0).all()
    front = abs(y - 20) < 0.05
    assert np.allclose(np.cos(turn[front]), -1) and (q[front, 10] == 1).any(), "they look away from the house"
    assert home["wall"] and fronts.use("31", 30, {}) == "garage" and fronts.use("A17", 300, {"A": "home", "A17": "work"}) == "work"
    print(f"walls: {len(q)} boards on two houses that stand side by side")


def ground():
    """What is built takes earth away inside itself and moves none beside it. Ground that was guessed meets the road and the pit lane, and is even where it is paved."""
    cell = 2.0
    x, y = np.meshgrid(np.arange(-150, 151, cell), np.arange(-150, 151, cell))
    hill = 100 + 0.2 * y
    square = lambda cx, cy, w, d: np.array([[cx + w, cy + d], [cx - w, cy + d], [cx - w, cy - d], [cx + w, cy - d]], float)  # its front looks down the hill
    house, deep, low = square(-60, 0, 8, 8), square(60, 0, 15, 10), square(0, 80, 10, 10)
    z = hill.copy()
    to = {}
    own, round_them = write.dug(z, x, y, cell, [(house, None), (deep, 96.0), (low, 200.0)], to)
    assert np.allclose(own, [100 - 0.2 * 8.5, 100 - 0.2 * 10.5, 100 + 0.2 * 69.5], atol=0.01), own
    on = lambda q: beside.inside(q, np.stack([x, y], -1).reshape(-1, 2)).reshape(x.shape)
    assert (z == hill)[~on(house) & ~on(deep)].all(), "nothing beside a building is moved"
    assert (z == hill)[on(low)].all(), "and nothing is heaped up under one"
    deeper = nd.binary_erosion(on(deep), iterations=2)
    assert z[deeper].max() <= 96 and z[nd.binary_erosion(on(house), iterations=2)].max() <= own[0], "no earth in the rooms"
    there = np.array([v for v in to.values()])
    walls = [steps.spread(np.r_[q, q[:1]], 0.1) for q in (deep, house)]
    assert len(to) > 30 and max(np.min([np.hypot(*(w - v[:2]).T).min() for w in walls]) for v in there) < 0.1, "what was moved stands at an outer wall"
    out = np.array([not beside.inside(deep, v[None, :2])[0] and not beside.inside(house, v[None, :2])[0] for v in there])
    assert out.any() and (~out).any() and np.abs(there[out, 2] - 100 - 0.2 * there[out, 1]).max() < 0.05, "outside it the ground is as high as it was"
    assert all(there[beside.inside(q, there[:, :2]), 2].max() <= high + 0.01 for q, high in ((deep, 96), (house, own[0]))), "and no earth along the walls inside"
    assert len(round_them) == 2 and all(np.allclose(q[0], q[-1]) for q in round_them), "and what is laid there ends at both"

    # A guess that lies 0.8 m over the road: next to it the road holds it, further out the hill is as it was. Paved ground is no lumpier than a road.
    road = strips.way_of(ring()["nodes"])
    n = len(road.c)
    x, y = np.meshgrid(np.arange(-300, 301, 4.0), np.arange(-300, 301, 4.0))
    off = road.place(np.stack([x, y], -1).reshape(-1, 2))[2]
    lumps = gaussian_filter1d(gaussian_filter1d(np.random.default_rng(1).normal(0, 1, x.shape), 3, axis=0), 3, axis=1)
    lumps *= 0.4 / lumps.std()
    up, tilt = np.full(n, 100.0), np.zeros(n)
    z = np.full(x.shape, 100.8)
    write.met(z, x, y, 4.0, road, up, tilt)
    h = z.ravel()
    assert np.abs(h[(off > 0) & (off < 2)] - 100).max() < 0.1 and h[off > 90].min() > 100.7, (np.abs(h[(off > 0) & (off < 2)] - 100).max(), h[off > 90].min())
    z = np.full(x.shape, 100.8)
    write.met(z, x, y, 4.0, road, up, tilt, crown=0.02)
    low = 100 - 0.02 * crown_shape(road.r[0])
    assert low < 99.95 and np.abs(z.ravel()[(off > 0) & (off < 2)] - low).max() < 0.02, "it meets the road's edge, which lies lower than its middle"
    q = (road.c + road.right * np.interp(np.arange(n), [0, 40, 90, 250, 300, 340], [2, 9, 25, 25, 9, 2])[:, None])[:340]
    yard = np.r_[road.c + road.right * 30, (road.c + road.right * 70)[::-1]][np.r_[400:500, 2 * n - 500 : 2 * n - 400]]
    guess = 100 + lumps
    z = guess.copy()
    write.met(z, x, y, 4.0, road, up, tilt, (q, 8.0), paved=[yard])
    along = lambda g, q: nd.map_coordinates(g, [(q[:, 1] + 300) / 4, (q[:, 0] + 300) / 4], order=1)
    waves = lambda h: np.abs(h - gaussian_filter1d(h, 12))[30:-30].max()
    assert waves(along(guess, q)) > 0.15 and waves(along(z, q)) < waves(along(guess, q)) / 5 and np.abs(along(z, q)[[0, -1]] - 100).max() < 0.1, (waves(along(guess, q)), waves(along(z, q)), along(z, q)[[0, -1]])
    inner = nd.binary_erosion(on_yard := beside.inside(yard, np.stack([x, y], -1).reshape(-1, 2)).reshape(x.shape))
    rough = lambda g: np.abs(nd.laplace(g))[inner].max()
    assert on_yard.any() and rough(z) < 0.35 * rough(guess), (rough(z), rough(guess))
    # Rebuilt since the survey: a platform is gone, and the slope goes on where it stood.
    slope = 100 + 0.05 * x + 0.02 * y
    z, hole = slope.copy(), (np.abs(x) < 20) & (np.abs(y) < 14)
    z[hole] += 3
    write.carried(z, hole)
    assert np.abs(z - slope).max() < 1e-6, np.abs(z - slope).max()
    # A long building down a slope: bays, each a little lower than the one before.
    bays = beside.stepped(np.array([[0, 0], [60, 0], [60, 10], [0, 10]], float), lambda q: 0.05 * np.atleast_2d(q)[:, 0])
    assert 3 <= len(bays) <= 7 and abs(sum(abs(beside.size_of(np.asarray(b))) for b in bays) - 600) < 1, len(bays)
    assert len(beside.stepped(np.array([[0, 0], [60, 0], [60, 10], [0, 10]], float), lambda q: np.zeros(len(np.atleast_2d(q))))) == 1, "on the level it stays whole"
    print("ground: it stays as it was found, or meets the road where it was guessed")


def edges():
    """A wall on a net of squares: one line, all points beside it at the upper or the lower level, and what is paved cut there. A gap that somebody drives through stays."""
    x, y = np.meshgrid(np.arange(0, 161, 2.0), np.arange(0, 121, 2.0))
    p, turned = np.stack([x, y], -1), lambda deg: np.array([[np.cos(np.radians(deg)), np.sin(np.radians(deg))], [-np.sin(np.radians(deg)), np.cos(np.radians(deg))]])
    (u, n), start = turned(17), np.array([-10, 30.0])
    along, off = (p - start) @ u, (p - start) @ n
    level = 100 + 0.02 * x
    z = level + 2 * np.clip(off / 0.6 + 0.5, 0, 1)
    ledge = (along > 40) & (along < 52) & (off > -2.5) & (off < -0.3)
    z[ledge] += 0.9  # stones at its foot, on twelve metres
    drive = np.clip((14 - np.abs(along - 106)) / 8, 0, 1)
    z = z * (1 - drive) + drive * (level + 2 * np.clip(off / 40 + 0.5, 0, 1))
    for hard, lean in ((None, steps.THICK), (lambda q: np.zeros(len(q), bool), 2.0)):
        points, found, _ = steps.find(z, 2.0, hard=hard)
        assert len(found) == 2 and all(q["wall"] == (hard is None) and abs(q["lean"] - lean) < 0.15 for q in found), [(q["lean"], q["wall"]) for q in found]
        lines = [np.asarray(q["line"]) for q in found]
        assert all(np.abs((q - start) @ n).max() < 0.4 for q in lines), "beside the true wall"
        assert not any(102 < (q - start) @ u < 110 for line in lines for q in steps.spread(line, 1.0)), "the drive is no wall"
        i, j, east, north, high = np.array(points).T
        q = np.stack([east, north], 1)
        for line in lines:
            _, metre, side, _ = steps.nearest(line, q)
            k = (np.abs(side) < 2.5) & (metre > 0) & (metre < np.hypot(*(line[-1] - line[0])) - 0.1) & (np.abs((q - start) @ u - 106) > 16)
            assert k.sum() > 20 and np.abs(high - (100 + 0.02 * east + 2 * (side > 0)))[k].max() < 0.15, "every point beside it at the one level or at the other"
    assert {(int(a), int(b)) for b, a in np.argwhere(ledge)} <= {(int(a), int(b)) for a, b, *_ in steps.find(z, 2.0)[0]}, "nothing stands half way up a wall"

    # Over the whole length of a wall an outline becomes two, each on its own level and none on the wall; an outline beside it stays as it is.
    wall = {"line": np.array([[0, 50.0], [60, 50], [100, 70]]), "lean": 0.2, "wall": True}
    yard = np.array([[10, 20], [90, 20], [90, 100], [10, 100]], float)
    size = lambda parts: sum(abs(beside.size_of(q)) for q in parts)
    parts = pieces.cut(yard, wall)
    assert len(parts) == 2 and abs(size(parts) - 6400) < 40, size(parts)
    sides = sorted((steps.nearest(wall["line"], np.asarray(beside.spread(q)))[2] for q in parts), key=np.mean)
    assert sides[1].min() > -0.01 and sides[0].max() < 0.01, "one above, one below"
    assert all(len(pieces.cut(q, wall)) == 1 for q in parts), "and that was all"
    assert len(pieces.cut(yard + [0, 200], wall)) == 1 and len(pieces.cut(yard[::-1], wall)) == 2
    short = pieces.cut(yard, wall | {"line": np.array([[30, 50.0], [60, 50]])})
    assert len(short) == 2 and abs(size(short) - 6400) < 15, "a wall that ends in the yard: beyond its ends nothing is missing"
    a = np.linspace(0, 2 * np.pi, 40)
    island = pieces.cut(yard, wall | {"line": np.stack([50 + 15 * np.cos(a), 60 + 15 * np.sin(a)], 1)})
    assert len(island) == 3 and abs(size(island) - 6400) < 40, "an island: one piece on it, two round it"
    dock = pieces.cut(yard, wall | {"line": np.array([[40, 20.0], [40, 60], [60, 60], [60, 20]])})
    assert len(dock) == 2 and abs(size(dock) - 6400) < 40, "a loading dock with walls on three sides"

    # A bank as wide as three squares: no wall, but no tarmac lies on it either.
    (u, n), start = turned(-28), np.array([10, 90.0])
    bank = 100 + 0.01 * x + 1.2 * np.clip((p - start) @ n / 3 + 0.5, 0, 1) + np.random.default_rng(1).normal(0, 0.03, x.shape)
    assert not steps.find(bank, 2.0)[1]
    (one,) = steps.banks(bank, 2.0, (0, 0), np.ones(x.shape, bool), 0.2)
    assert np.abs((one["line"] - start) @ n).max() < 0.3 and 2.5 <= one["lean"] <= 4, one
    assert not steps.banks(100 + 0.15 * y, 2.0, (0, 0), np.ones(x.shape, bool), 0.2), "a slope that a road may have is none"
    lap = np.stack([np.arange(400.0), np.zeros(400)], 1)
    flat = pieces.too_steep(np.array([[200.0, 10], [200, 90]]), lap, np.zeros(400), np.zeros(400), "measured")
    assert (flat >= 0.25).all(), "nor is a ramp between two yards, however flat the lap is"
    assert pieces.too_steep(np.array([[200.0, 10]]), lap, np.zeros(400), np.full(400, 0.3), "measured")[0] >= 0.6, "beside a banked bend it is as steep as that"

    # A terrace that bends is an even curve; a gate in it, with its ramp behind, stays open.
    mean = lambda f, c: np.mean([f(x + a, y + b) for a in c for b in c], axis=0)
    fine = (np.arange(4) + 0.5) / 4 * 2 - 1
    round_ = mean(lambda x, y: 100 + 1.8 * np.clip((np.hypot(x - 80, y + 40) - 100) / 0.3 + 0.5, 0, 1), fine)
    (one,) = steps.find(round_, 2.0)[1]
    off, way = np.hypot(*(steps.spread(one["line"], 1.0) - [80, -40]).T) - 100, np.diff(one["line"], axis=0)
    turns = np.degrees(np.abs(np.arcsin((way[:-1, 0] * way[1:, 1] - way[:-1, 1] * way[1:, 0]) / np.hypot(*way[:-1].T) / np.hypot(*way[1:].T))))
    assert np.median(np.abs(off)) < 0.4 and np.abs(off).max() < 1.2 and turns.max() < 15, (np.abs(off).max(), turns.max())
    gate = lambda x, y: 100 + np.where(np.abs(x - 80) < 3, np.clip((y - 60) * 0.12, 0, 1), np.clip((y - 60) / 0.3 + 0.5, 0, 1))
    high = lambda q: gate(q[:, 0], q[:, 1])
    for squares in (2.0, 4.0):
        gx, gy = np.meshgrid(np.arange(0, 161, squares), np.arange(0, 121, squares))
        found = steps.find(gate(gx, gy), squares, source=(high, 1.0))[1]
        assert found and not any((np.abs(steps.spread(q["line"], 0.5)[:, 0] - 80) < 1.5).any() for q in found), "nobody walls up a gate"

    # A low wall as a survey with cells of 1 m has it, some 1.8 m wide: for no ramp is it too steep, and no gap between those that look for walls and for banks.
    for deg in (0, 20, 52):
        t = np.radians(deg)
        low = lambda q: 100 + np.clip((-(q[:, 0] - 80) * np.sin(t) + (q[:, 1] - 60) * np.cos(t)) / 1.8 + 0.5, 0, 1)
        gx, gy = np.meshgrid(np.arange(0, 161, 2.0), np.arange(0, 121, 2.0))
        net = np.stack([gx.ravel(), gy.ravel()], 1)
        found = steps.find(low(net).reshape(gx.shape), 2.0, source=(low, 1.0))[1]
        found += steps.banks(low(net).reshape(gx.shape), 2.0, (0, 0), np.ones(gx.shape, bool), 0.35, found, (low, 1.0))
        along_ = np.array([80, 60]) + np.linspace(-40, 40, 41)[:, None] * [np.cos(t), np.sin(t)]
        assert found and np.min([np.hypot(*(steps.nearest(q["line"], along_)[0] - along_).T) for q in found], axis=0).max() < 1.1, (deg, found)  # half a square
    # And where both have looked, the gate is open still: a bank that lies along two walls is none, and nothing of it is left between them.
    for squares in (2.0, 4.0):
        gx, gy = np.meshgrid(np.arange(0, 161, squares), np.arange(0, 121, squares))
        wide_gate = lambda x, y: 100 + np.where(np.abs(x - 80) < 5, np.clip((y - 60) * 0.12 + 0.5, 0, 1), np.clip((y - 60) / 0.3 + 0.5, 0, 1))
        high = lambda q: wide_gate(q[:, 0], q[:, 1])
        found = steps.find(wide_gate(gx, gy), squares, source=(high, 1.0))[1]
        found = found + steps.banks(wide_gate(gx, gy), squares, (0, 0), np.ones(gx.shape, bool), 0.2, found, (high, 1.0))
        assert len(found) == 2 and not any((np.abs(steps.spread(q["line"], 0.5)[:, 0] - 80) < 2).any() for q in found), found

    # A bank wider than some squares is one, from its head to its foot, whatever way it runs.
    for deg in (0, 35, 80):
        n = np.array([-np.sin(np.radians(deg)), np.cos(np.radians(deg))])
        wide = lambda q: 100 + 8 * np.clip((q - [80, 60]) @ n / 16 + 0.5, 0, 1)
        z = wide(p) + np.random.default_rng(3).normal(0, 0.02, x.shape)
        # Not at the rim of the land, where it is softened with nothing beyond.
        near = [(one["lean"], q) for one in steps.banks(z, 2.0, (0, 0), np.ones(x.shape, bool), 0.25) if len(q := (v := steps.spread(one["line"], 1.0))[np.hypot(*(v - [80, 60]).T) < 35])]
        assert len(near) == 1 and 14 < near[0][0] < 18 and len(near[0][1]) > 60 and np.abs((near[0][1] - [80, 60]) @ n).max() < 1, (deg, near)

    # Two walls that cross: beside each of them the ground is as high as it is there, and not as high as round the corner. Every point stays on its side of the line.
    for deg in (20, 45):
        a = np.radians(deg)
        u_, n_ = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        both = lambda q: 50 + 3 * np.clip((q - [80, 60]) @ n_ / 0.5 + 0.5, 0, 1) + 2 * np.clip((q - [80, 60]) @ u_ / 0.5 + 0.5, 0, 1)
        gx, gy = np.meshgrid(np.arange(0, 161, 2.0), np.arange(0, 121, 2.0))
        z = both(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gx.shape)
        moved, found, _ = steps.find(z, 2.0, source=(both, 0.5))
        to = np.array([v[2:] for v in moved])
        round_ = np.array([both(to[:, :2] + 1.5 * np.array([np.cos(t), np.sin(t)])) for t in np.linspace(0, 6, 13)])
        assert len(found) >= 2 and (to[:, 2] < round_.max(0) + 0.3).all() and (to[:, 2] > round_.min(0) - 0.3).all(), deg
    # A landing at the foot of a long wall may be too close to it to be drawn; the wall is there all the same.
    lost = []
    for k in range(12):
        a = np.radians(15 * k + 5)
        w, v = lambda q: (q - [80, 60]) @ [-np.sin(a), np.cos(a)], lambda q: (q - [80, 60]) @ [np.cos(a), np.sin(a)]
        stair = lambda q: 100 + 1.1 * np.clip(w(q) + 0.5, 0, 1) + 0.9 * np.where(np.abs(v(q)) < 10, np.clip(w(q) + 4, 0, 1), np.clip(w(q) + 0.5, 0, 1))
        found = steps.find(stair(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gx.shape), 2.0, source=(stair, 1.0))[1]
        lost.append(sum(np.hypot(*np.diff(q["line"], axis=0).T).sum() for q in found) < 80)
    assert not any(lost), lost

    # The corner of a terrace, however it lies on the squares: the wall goes round it in one piece, and one point of the ground stands right in it on each side, also where it is cut
    # off and has two corners closer to each other than a square is wide. A gate right beside it stays open.
    whole_, own_, shut = [], [], []
    for deg in range(0, 360, 30):
        turn = np.array([[np.cos(np.radians(deg)), np.sin(np.radians(deg))], [-np.sin(np.radians(deg)), np.cos(np.radians(deg))]])
        for off in (0.0, 0.7):
            for cut in (0.0, 1.2):
                wall = np.array([[0, 60.0], [0, cut], [cut, 0], [60, 0]])[[0, 1, 2, 3] if cut else [0, 1, 3]] @ turn + [80 + off, 60 + off / 2]
                terrace = lambda q: 2 + 4.5 * np.clip(steps.nearest(wall, q)[2] / 0.3 + 0.5, 0, 1)
                net = np.stack([gx.ravel(), gy.ravel()], 1)
                moved, found, _ = steps.find(terrace(net).reshape(gx.shape), 2.0, source=(terrace, 0.5), where=(np.hypot(*(net - [80, 60]).T) < 45).reshape(gx.shape))
                whole_.append(len(found) == 1)
                to = np.array([v[2:4] for v in moved])
                own_.append(max(np.hypot(*(to - c).T).min() for q in found for o in (q["lean"] / 2, -q["lean"] / 2) for c in steps.beside(q["line"], np.full(len(q["line"]), o))[1:-1]))
            def gate(q):
                l = (q - [80 + off, 60 + off / 2]) @ turn.T
                return np.where((l[:, 0] > 1) & (l[:, 0] < 7) & (l[:, 1] < 40), 2 + 4.5 * np.clip(l[:, 1] / 40, 0, 1), terrace(q))
            found = steps.find(gate(net).reshape(gx.shape), 2.0, source=(gate, 0.5), where=(np.hypot(*(net - [80, 60]).T) < 35).reshape(gx.shape))[1]
            shut.append(min(np.hypot(*(steps.nearest(q["line"], m[None])[0][0] - m)) for q in found for m in np.array([[3.0, 0], [4, 0], [5, 0]]) @ turn + [80 + off, 60 + off / 2]) < 0.8)
    assert np.mean(whole_) > 0.95 and max(own_) < 0.06 and not any(shut), (np.mean(whole_), max(own_), sum(shut))

    # Whatever is cut, nothing of it is lost and nothing goes wrong: a strip along or across a wall, a yard that lies on a bank as a whole, two yards that meet in a point.
    box_ = lambda a, b, c, d: np.array([[a, b], [c, b], [c, d], [a, d]], float)
    across = {"line": np.array([[-50.0, 0], [50, 0]]), "lean": 0.15}
    assert [round(size([q])) for q in pieces.cut(box_(-0.5, -20, 0.5, 20), across)] == [20, 20] and len(pieces.cut(box_(-20, -1, 20, 1), across)) == 2
    steep_ = box_(-5, -4, 5, 4)
    assert pieces.cut(steep_, across | {"lean": 10})[0] is steep_, "that is for `check` to say"
    knot = np.array([[0, 0], [40, 0], [40, 30], [20, 30], [35, 45], [5, 45], [20, 30], [0, 30.0]])
    assert sorted(round(size([q]), -1) for q in pieces.cut(knot, across | {"line": np.array([[-5.0, 10], [45, 10]])})) == [220, 400, 800]
    assert len(pieces.cut(knot, across | {"line": np.array([[-5.0, 40], [45, 40]])})) == 3

    # The paving of a bank: its head and its foot are lines, and in between it falls evenly.
    line = np.array([[20.0, 60.7], [140, 60.7]])
    slope = 100 + 3 * np.clip((y - 60.7) / 8 + 0.5, 0, 1)
    to, _ = steps.shaped(slope, 2.0, (0, 0), {"line": line, "whole": line, "lean": 8.0}, {})
    to = np.array(list(to.values()))
    assert len(to) > 200 and np.abs(to[:, 2] - 100 - 3 * np.clip((to[:, 1] - 60.7) / 8 + 0.5, 0, 1)).max() < 0.05 and (np.abs(np.abs(to[:, 1] - 60.7) - 4) < 0.01).sum() > 100

    # A paved yard gets as even as it is built, but nothing goes over from one side of a wall to the other.
    one = {"line": np.array([[-1.0, 61], [161, 61]]), "lean": 0.15, "wall": True}
    rough = 100 + 0.3 * (y > 61) + np.random.default_rng(5).normal(0, 0.04, x.shape)
    assert steps.parted([one], 2.0, (0, 0), x.shape)[0].sum() == x.shape[1] and not steps.parted([one], 2.0, (0, 0), x.shape)[1].any()
    even_, _ = steps.calmed(rough, 2.0, (0, 0), {}, [one], np.ones(x.shape, bool), 0.25)
    assert even_[y < 61].std() < 0.6 * rough[y < 61].std() and abs(even_[y == 62].mean() - even_[y == 60].mean() - 0.3) < 0.03, "each side by itself"
    melted, _ = steps.calmed(rough, 2.0, (0, 0), {}, [], np.ones(x.shape, bool), 0.25)
    assert melted[y == 62].mean() - melted[y == 60].mean() < 0.2, "without the wall they would flow together"

    # Behind a border the ground goes on as it was, without a cliff.
    hill = 100 + 0.15 * x
    known = np.where(x > 100, np.nan, hill)
    got = steps.filled(known)
    assert (got == hill)[x <= 100].all() and np.abs(np.diff(got, axis=1)).max() < 0.9 and got[x > 100].min() > 110 and got.max() < 117, (np.abs(np.diff(got, axis=1)).max(), got[x > 100].min())

    # Heights with cells of 5 m: a wall in them is a bank for all that anybody knows, and the yard ends at it all the same.
    wide = 100 + 2.4 * np.clip((x[::2, ::2] * 0.3 + y[::2, ::2] - 80) / 6 + 0.5, 0, 1)
    source = lambda q: 100 + 2.4 * np.clip((q[:, 0] * 0.3 + q[:, 1] - 80) / 6 + 0.5, 0, 1)
    _, walls, _ = steps.find(wide, 4.0, source=(source, 5.0))
    slopes = steps.banks(wide, 4.0, (0, 0), np.ones(wide.shape, bool), 0.1, walls, (source, 5.0))
    assert not any(q["wall"] for q in walls) and len(walls) + len(slopes) == 1 and len(write.on_one_level(yard, walls + slopes)) == 2, (walls, slopes)

    # The ground beside a wall is asked too.
    line = np.array([[10, 60.0], [150, 60]])
    at = lambda up: [[0, 0, e, 60 + s * 0.1, 102.0 * (s > 0) + 100 * (s < 0) + up] for e in range(10, 151, 2) for s in (1, -1)]
    says = lambda q: np.where(q[:, 1] > 60, 102.0, 100.0)
    ask = lambda up: level_.along(at(up), [{"line": line, "lean": 0.2}], says, 1.0, 2.0, lambda q: np.ones(len(q), bool), lambda q: np.ones(len(q), bool))
    assert ask(0.0) == 0 and ask(1.5) > 0, "raised by a metre and a half it is found"
    # No step goes across the lap: the outline to take it away keeps to the lap, however long the walls of the way below it are.
    a = np.linspace(0, 2 * np.pi, 1200, endpoint=False)
    lap = np.stack([190 * np.cos(a), 190 * np.sin(a)], 1)
    below = [{"line": np.array([[60.0, s], [320, s]]), "lean": 0.15} for s in (-4, 4)]
    (said,) = level_.over_the_lap(below, lap)
    whole = np.array(json.loads(said.split("under_bridges = ")[1]))[0]
    assert beside.inside(whole, np.array([[190.0, 0], [170, 3], [210, -3]])).all() and np.abs(np.hypot(*whole.T) - 190).max() < 60 and level_.over_the_lap(below[:0], lap) == []
    print("edges: a wall is one line, and what is paved ends there")


def asking():
    """Heights asked by place: closely at the road and where there is a wall, widely elsewhere; every cell that is asked is right and none of the others far off."""
    class Server:
        many = 0

        def heights(self, p):
            self.many += len(p)
            return 0.03 * p[:, 0] + 5 * np.sin(p[:, 1] / 200) + 4.0 * (p[:, 0] > 101)

    grid, server = Grid([-1000, -1000, 1000, 1000], 2.0), Server()
    near = np.stack([np.zeros(500), np.linspace(-500, 500, 500)], 1)
    z, many = asked.land(server, grid, near, 400)
    assert many == server.many < 0.2 * grid.w * grid.h, "far from all cells are asked"
    p = grid.metres(np.stack(np.meshgrid(np.arange(grid.w), np.arange(grid.h)), -1))
    off = np.abs(z - Server().heights(p.reshape(-1, 2)).reshape(z.shape))
    close = np.abs(p[..., 1]) < 500
    assert off[close & (np.abs(p[..., 0]) < 300) & (np.abs(p[..., 0] - 101) > 3)].max() < 0.1, "at the road and up to the foot of the wall"
    assert np.percentile(off, 95) < 0.1, np.percentile(off, 95)
    # Beyond a border nobody knows anything, and nothing is made up.
    class Border(Server):
        def heights(self, p):
            return np.where(p[:, 0] < 300, super().heights(p), np.nan)

    z, _ = asked.land(Border(), grid, near, 400)
    assert np.isnan(z[p[..., 0] > 340]).all() and np.isfinite(z[p[..., 0] < 260]).all()

    # Servers that say one metre and were drawn out of wider cells; that answer at most 1000 places; that say how wide their cells are, one in metres, another in degrees.
    class Made(asked.Server):
        def __init__(self, cell, said=None, steep=1.0, digits=6):
            self.digits = digits
            self.cell, self.told, self.steep, self.image, self.degrees, self.wkid = cell, said, steep, True, False, 32633
            self.step, self.most, self.memory, self.of, self.unit, self.said, self.sizes = 500, 1000, None, "", 1.0, [], []
            self.keys, self.known = np.zeros(0, np.int64), np.zeros(0)
            self.turn = type("Same", (), {"transform": staticmethod(lambda x, y: (x, y))})

        def words(self, what, **ask):
            q = np.array(json.loads(ask["geometry"])["points"])[:1000]
            self.sizes.append(len(q))
            k = np.arange(-3000, 3001, self.cell)
            high = [self.steep * np.random.default_rng(n).normal(0, 0.3, len(k)) for n in (3, 4)]
            v = np.round(212.34 + np.interp(q[:, 0], k, high[0]) + np.interp(q[:, 1], k, high[1]), self.digits)
            return {"samples": [{"locationId": n, "value": str(h)} | ({"resolution": self.told} if self.told else {}) for n, h in enumerate(v)]}

    there = near + np.linspace(0, 700, 500)[:, None] * 1.007
    grains = [Made(c).grain(there) for c in (1, 2, 5, 10, 30)]
    assert grains[0] == 2 and grains[1] < 2.6 and 4 < grains[2] < 7 and 8 < grains[3] < 13 and grains[4] > 20, grains
    assert Made(1, 2.78e-4).grain(there) > 30 and Made(1, 5).grain(there) == 5, "its own word, in degrees or in metres"
    assert Made(1, steep=0.0).grain(there) == 2, "flat ground says nothing about its cells"
    assert all(ground_.how(Made(c, steep=s, digits=d).grain(there)) != "measured" for c in (1, 30) for s in (0.0, 0.3, 3.0) for d in (0, 1)), "whole metres or tenths of them are no measured road"
    lot = np.random.default_rng(1).uniform(-900, 900, (2600, 2))
    made = Made(1)
    assert np.isfinite(made.some(lot)).all() and max(made.sizes) == 1000, "what one answer left out is asked again"
    assert asked.height({"OBJECTID": "17", "Stretch.Pixel Value": "212.4"}) == 212.4 and np.isnan(asked.height({"Pixel Value": "NoData", "Class": "5"}))
    assert "does not say which" in refused(asked.height, {"Row": "17", "Value": "212.4"})
    assert [ground_.how(c) for c in (1, 2, 5, 10, 30)] == ["measured", "measured", "drawn", "drawn", "rough"]
    print(f"heights by asking: {100 * many / grid.w / grid.h:.0f} % of the cells tell the land, its wall too")


def units():
    """Heights in feet: as the files say, as the recipe says, and a word where neither does."""
    import contextlib
    import io

    import pyproj

    import sources
    told = io.StringIO()
    with contextlib.redirect_stdout(told):
        got = [sources.height_unit(pyproj.CRS(c), u, "a file") for c, u in (("EPSG:2227", None), ("EPSG:2227", 0.3048), ("EPSG:2227+6360", None), ("EPSG:32633", None))]
    assert np.allclose(got, [1, 0.3048, 0.3048, 1], atol=1e-4) and told.getvalue().count("unit_m") == 1, (got, told.getvalue())
    # Two files over the same place, the coarse one first by its name: the fine one is right wherever it knows something, and the lap is as good as what is left to the other.
    from PIL import Image, TiffImagePlugin

    import raster
    place = sources.Place([47.0, 15.0])
    e, n = pyproj.Transformer.from_crs(4326, 32633, always_xy=True).transform(15.0, 47.0)
    with tempfile.TemporaryDirectory() as t:
        for name, cell, west, wide, high in (("a_wide.tif", 5.0, -200, 400, 200.0), ("b_fine.tif", 1.0, -200, 200, 100.0)):
            tags = TiffImagePlugin.ImageFileDirectory_v2()
            for k, kind, v in ((33550, 12, (cell, cell, 0.0)), (33922, 12, (0.0, 0.0, 0.0, e + west, n + 200, 0.0)), (34735, 3, (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32633))):
                tags.tagtype[k] = kind
                tags[k] = v
            Image.fromarray(np.full((int(400 / cell), int(wide / cell)), high, "f4")).save(Path(t) / name, tiffinfo=tags)
        files = [raster.Tiff(f) for f in sorted(Path(t).iterdir())]
        east, west_ = np.array([[100.0, 0], [120, 30]]), np.array([[-100.0, 0], [-120, 30]])
        for lap, widest in ((np.vstack([east, west_]), 5.0), (west_, 1.0)):
            grid, z, step, got = sources.one_land(files, place, (-150, -150, 150, 150), lap)
            assert np.allclose(grid.at(z, west_), 100) and np.allclose(grid.at(z, east), 200) and abs(step - 1) < 0.01 and abs(got - widest) < 0.05, (grid.at(z, lap), step, got)
    print("heights: in feet or in metres")


def hairpin():
    """A hairpin nearly as wide as it is round, read unevenly: its inner edge never runs back on itself."""
    line = built.Line(0, 0, 0, np.array([0.05, 0.08, 0.42, 0.45, 0.55, 0.58, 0.92, 0.95]), np.array([0, 1, 1, 0, 0, 1, 1, 0]) * np.pi / (0.37 * 170), 170.0)
    c, right, _ = line.frame()
    n = len(c)
    s = np.arange(n)
    half = 8 + sum(8 * np.exp(-(((s - n * at) / 10) ** 2)) for at in (0.25, 0.75))
    for seed in range(3):
        rough = gaussian_filter1d(np.random.default_rng(seed).normal(0, 1, n), 4, mode="wrap")
        rough *= 0.8 / rough.std()
        _, _, wide, bend, _ = asbuilt.build(c, right, half + rough, half - rough, [np.ones(n), np.ones(n)], None, None, lambda *_: None)
        assert (1 - wide * np.abs(bend)).min() > 0.03, (seed, (1 - wide * np.abs(bend)).min())
        assert (1 - (wide + 1.5) * np.abs(bend)).min() > 0, "there is room for the kerb"
    half = np.full(n, 15.0)
    # What a person drew is where the road is: beside it `check` says so, however far away the next line of the photo is.
    side = [{"side": "right", "line": (c + right * 15)[40:70].tolist()}]
    bad, _ = waver.waver(c, half - 4, None, drawn=side)
    assert any(q[:2] == ("BESIDE THE LINE DRAWN BY HAND", "right") for q in bad), bad
    assert not any(q[0].startswith("BESIDE") for q in waver.waver(c, half, None, drawn=side)[0])
    print("hairpin: nothing folds, and the line drawn by hand is held")


def colours():
    grid = Grid([0, 0, 100, 100], 1.0)
    rgb = np.full((grid.h, grid.w, 3), 100.0)
    rgb[..., 2] = 130  # a bluish picture
    across = np.stack([np.linspace(5, 95, 200), np.full(200, 50.0)], 1)
    got = tint.grey_road(rgb, grid, across)
    seen = np.ravel(got)[-3:] * [100.0, 100, 130]
    assert np.ptp(seen) < 3, f"asphalt is grey, whatever the camera saw: {seen}"
    on = np.array(tint.filled(grid, [np.array([[10, 10], [40, 10], [40, 40], [10, 40]], float)])[0])
    assert 800 < on.sum() < 1000, on.sum()
    print("colours: the road is grey")


def sharpened(t):
    """Out of a sharp photo comes the land as sharp: a tree and the road are gone from it, a path that nobody drew stays, and rubber on the road is told apart."""
    folder = t / "sharp"
    folder.mkdir()
    rng = np.random.default_rng(3)
    high, wide = 640, 800  # 200 x 160 m
    rgb = np.clip(np.array([96, 100, 60]) + rng.normal(0, 7, (high, wide, 1)), 0, 255)
    x, y = (np.arange(wide) + 0.5) * 0.25, 160 - (np.arange(high) + 0.5) * 0.25
    road = np.abs(y - 80) < 5
    rgb[road] = 120
    rgb[np.abs(y - 82) < 1] = 105  # where the wheels go
    rgb[:, np.abs(x - 150) < 1] = np.where(road[:, None, None], rgb[:, np.abs(x - 150) < 1], [150, 130, 100])
    tree = np.hypot(*np.meshgrid(x - 60, y - 120)) < 5
    rgb[tree] = [22, 30, 18]
    np.savez(folder / "photo.npz", rgb=rgb.astype("u1"), box=[0.0, 0.0, 200.0, 160.0], step=0.25, cell=0.25)
    ring = {"nodes": [{"at": [float(a), 80.0], "right": [0.0, -1.0], "l": 5.0, "r": 5.0} for a in [*range(0, 201, 4), *range(198, 0, -4)]], "areas": [], "houses": [], "trees": []}
    seen, grid, coarse = tint.from_above(folder)
    seen, ok, has, about = tint.land_only(seen, grid, ring, coarse)
    cells, there = tint.onto_cells(seen, ok, grid, [0, 0], [50, 40])
    plain = tint.gone_on(cells, there)
    big, cell = tint.sharp(folder, grid, about, plain, plain * 2, 2.0, [0, 0], [50, 40])
    got = np.asarray(big).astype(float).mean(2)
    assert cell == 0.25 and got.shape == (high, wide)
    grass = got[(y > 130) & (y < 150)][:, 90:300]
    for where in (tree, np.broadcast_to((np.abs(y - 80) < 3)[:, None], tree.shape)):
        assert abs(got[where].mean() - grass.mean()) < 8 and got[where].std() > 0.4 * grass.std(), ("the land goes on below, with its grain", got[where].mean(), grass.mean(), got[where].std(), grass.std())
    assert got[(y > 100) & (y < 150)][:, np.abs(x - 150) < 0.7].mean() > grass.mean() + 20, "the path is there"
    dark = np.asarray(tint.worn(seen, grid, ring, about)).astype(float) / 127.5
    row = lambda m: int((160 - m) / grid.cell)
    assert dark[row(82), 100:300].mean() < 0.95 < 0.99 < dark[row(77.5), 100:300].mean() and abs(dark[row(120)].mean() - 1) < 0.01, (dark[row(82)].mean(), dark[row(77.5)].mean())
    print("sharpened: the land as the photo has it, without tree and road")


def gates(t):
    """Each step waits for the one before; what looks wrong and is right wants a reason; what stands on the road nothing excuses."""
    folder, place = t / "work", t / "circuits/r"
    folder.mkdir()
    (folder / "sources.json").write_text("[]")
    r = recipe(t)
    assert not ready.ready(r, folder, place, 1, quiet=True), "no photographs, no heights"
    track = ring()
    way = strips.way_of(track["nodes"])
    for side in ("left", "right"):
        track["walls"].append({"kind": "Steel", "points": strips.spot(way, side, [[0, 8], [400, 8], [800, 8], [1100, 8]]).tolist()})
    (folder / "trace.json").write_text(json.dumps(track))
    wall = {"kind": "Concrete", "points": strips.spot(way, "right", [[600, -3], [620, -3]]).tolist()}
    say = lambda **more: ready.parsed(recipe(t, **more), folder)
    kinds = lambda bad: sorted({(q["what"], q["side"]) for q in bad})
    bad = say()
    assert {("pit", None), ("barrier", "left"), ("barrier", "right")} <= set(kinds(bad)), kinds(bad)
    assert all(1090 <= q["along"][0] <= 1110 for q in bad if q["what"] == "barrier"), bad
    nothing = [{"what": "barrier", "side": "left", "along": [1090, 0], "why": "open field"}]
    left, right = ([q for q in bad if q["what"] == "barrier" and q["side"] == s][0] for s in ("left", "right"))
    assert ready.excused(left, nothing) and not ready.excused(right, nothing), "an excuse holds where it says"
    track["walls"].append(wall)
    (folder / "trace.json").write_text(json.dumps(track))
    on_road = [q for q in say() if q["what"] == "across"]
    assert on_road and not ready.excused(on_road[0], [{"what": "across", "why": "it is so"}]), "nobody drives through a wall"
    # A road that is twice as wide ten metres on.
    for n in track["nodes"][100:110]:
        n["l"] = n["r"] = 10.0
    track["walls"].pop()
    (folder / "trace.json").write_text(json.dumps(track))
    assert any(q["what"] == "width" for q in say())
    # In a bend the wall far outside is nearest to other metres of the lap; who looks straight out sees it.
    walls = np.stack([np.full(400, 300.0), np.linspace(-200, 200, 400)], 1)
    seen = ready.straight_out(way, walls, 1, np.ones(len(way.c), bool))
    assert seen[0] and seen[-20] and not seen[LAP // 2], "the wall is seen from here, and not from the other side"
    print("steps: each waits for the one before")


def by_rows():
    """A picture made some rows at a time is the picture made at once, and a map server's comes through that unchanged."""
    grid = Grid([-60, -40, 63.2, 51.7], 0.5)
    image = np.random.default_rng(1).integers(0, 255, (grid.h, grid.w, 3), "u1")
    wave = lambda xy: np.stack([grid.at(image[..., b], xy + 0.3) for b in range(3)], -1)
    whole = ground_.in_rows(grid, wave, grid.h)
    assert whole.shape == (grid.h, grid.w, 3) and all(np.array_equal(whole, ground_.in_rows(grid, wave, n)) for n in (1, 7, 64, 256))

    def server(url, **_):
        ask = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        w, s, e, n = map(float, ask["BBOX"].split(","))
        x, y = np.meshgrid(np.linspace(w, e, int(ask["WIDTH"])), np.linspace(n, s, int(ask["HEIGHT"])))
        out = io.BytesIO()
        Image.fromarray(np.stack([127 + 100 * np.sin(x / 9), 127 + 100 * np.sin(y / 9), 127 + 100 * np.sin((x + y) / 7)], -1).astype("u1")).save(out, "PNG")
        return out.getvalue()

    place, was = Place([48.0, 11.0]), (raster.get, raster.in_rows)
    raster.get = server
    try:
        pieces_ = raster.map_server({"wms": "https://none.example/wms", "layer": "a", "cell_m": 0.5}, grid, place)
        raster.in_rows = lambda grid, colours: ground_.in_rows(grid, colours, grid.h)
        once = raster.map_server({"wms": "https://none.example/wms", "layer": "a", "cell_m": 0.5}, grid, place)
    finally:
        raster.get, raster.in_rows = was
    x, y = pyproj.Transformer.from_crs(place.crs, 3857, always_xy=True).transform(*np.moveaxis(grid.metres(np.stack(np.meshgrid(np.arange(grid.w), np.arange(grid.h)), -1)), -1, 0))
    assert np.array_equal(pieces_, once) and np.abs(pieces_[..., 0] - (127 + 100 * np.sin(x / 9)))[2:-2, 2:-2].max() < 12, "the picture lies where it was asked for"
    print("pictures: the same some rows at a time as at once")


def kinds_of_points():
    """A survey that puts trees, cars and the decks of bridges into one kind: they are no ground, the road goes over the bridge all the same, and trees are found."""
    rng = np.random.default_rng(2)
    raw = np.array([1, 2, 5, 20, 22, 255], "u1")
    assert ground_.by_name(raw, None).tolist() == [1, 2, 5, 20, 22, 1], "without a word the standard holds, and no survey's number is taken for ours"
    assert ground_.by_name(raw, {"20": "object", "22": "mistake"}).tolist() == [1, 2, 5, ground_.OBJECT, 7, 1]
    assert "kinds" in refused(ground_.by_name, raw, {"20": "bridge"}) and "kinds" in refused(ground_.by_name, raw, {"300": "ground"})
    # A road along x at 10 m; from 80 to 120 m there is a valley of 8 m below it and only the deck, 10 m wide, carries it. A wood stands north of it, a lorry on it at 40 m.
    x, y = rng.uniform(0, 200, 60000), rng.uniform(-30, 30, 60000)
    valley, deck = (x > 80) & (x < 120), np.abs(y) < 5
    z, kind, last = np.where(valley & ~deck, 2.0, 10.0) + rng.normal(0, 0.015, len(x)), np.where(valley & deck, 20, 2), np.ones(len(x), "u1")
    lorry = (np.abs(x - 40) < 6) & (np.abs(y) < 1.3) & (rng.random(len(x)) < 0.8)
    wood = (y > 12) & ~valley & (rng.random(len(x)) < 0.7)
    crown = wood & (rng.random(len(x)) < 0.6)
    z[lorry], kind[lorry] = 13.5, 20
    z[wood], kind[wood] = 10 + rng.uniform(1.0, 9.0, wood.sum()), 20
    last[crown] = 0
    p = {"x": x.astype("f4"), "y": y.astype("f4"), "z": z.astype("f4"), "kind": kind.astype("u1"), "last": last, "strip": np.zeros(len(x), "u2")}
    named = {**p, "kind": ground_.by_name(p["kind"], {"20": "object"})}
    c = np.stack([np.arange(10, 190.0), np.zeros(180)], 1)
    right, half = np.tile([0.0, -1.0], (180, 1)), np.full(180, 5.0)
    high = road_.heights(named, c, right, half, half)[1]
    assert np.abs(high - 10).max() < 0.05, f"over the bridge and past the lorry the road stays level: {high.round(2)}"
    grid = Grid([0, -30, 200, 30], 1.0)
    bare = ground_.bare_ground(grid, named)[0]
    at = lambda e, n: float(grid.at(bare, [[e, n]])[0])
    assert abs(at(100, 0) - 2) < 0.3 and abs(at(40, 0) - 10) < 0.1, "the ground goes on under the deck, and no lorry is in it"
    worst = [np.abs(ground_.bare_ground(grid, q)[0][:14, :70] - 10).max() for q in (named, p)]
    assert worst[0] < 0.1 < worst[1], f"no tree is ground, and it would be without the word: {worst}"
    named["high"] = named["z"] - grid.at(bare, np.stack([x, y], 1))
    assert ground_.leaves(named)[crown].all() and not ground_.leaves(named)[deck].any()
    print("kinds of points: what stands on the ground is no ground, and a deck still carries the road")


def cuts():
    """A road at a cut out of a picture with painted lines and a plane of heights, and a tile's own road run into it."""
    run = (0.004, 1 / 900, 2e-6)
    at, ahead = np.array([1003.7, -512.2]), np.array([0.6, 0.8])
    fine = np.arange(-120, 120.01, 0.05)
    c, r = seam.line_at(at, ahead, run, fine)
    middle = cKDTree(c)
    rng = np.random.default_rng(4)

    class Photo:
        def at(self, p):
            q = np.asarray(p, float).reshape(-1, 2)
            i = middle.query(q)[1]
            x, along = ((q - c[i]) * r[i]).sum(1), fine[i]
            v = np.full(len(q), 95.0)
            v[(np.abs(x + 3.55) < 0.09) | (np.abs(x - 7.4) < 0.09) | ((np.abs(x - 0.1) < 0.07) & (along % 18 < 6)) | ((np.abs(x - 3.7) < 0.07) & (along % 18 < 6))] = 215
            v[np.abs(x - 1.9) < 0.3] += 14  # a polished wheel track, without a gap
            v = v[:, None] + rng.normal(0, 3, (len(q), 1)) + [0, 1, 2]
            v[(x < -4.6) | (x > 10.4)] = [90, 125, 70]
            return v.reshape(*np.shape(p)[:-1], 3)

    class Road:
        zero = np.zeros(2)

    def ground(way, cache, p):
        i = middle.query(p)[1]
        return 430 + 0.02 * fine[i] - 0.025 * ((p - c[i]) * r[i]).sum(1) + rng.normal(0, 0.02, len(p)) + 1.5 * (rng.random(len(p)) < 0.02)

    was, seam.ground_at = seam.ground_at, ground
    try:
        m, _ = seam.strand(Road, Photo(), {}, at, ahead)
    finally:
        seam.ground_at = was
    off = np.abs(((m["c"] - seam.line_at(at, ahead, run, m["here"])[0]) * m["r"]).sum(1))
    assert off[20:-20].max() < 0.04, f"the road lies where it was painted: {off.max():.3f} m beside"
    assert np.abs(np.subtract(m["sides"], [-3.55, 7.4])).max() < 0.05 and np.abs(np.subtract(m["rims"], [-4.6, 10.4])).max() < 0.25, f"lanes {m['sides']}, asphalt {m['rims']}"
    assert np.abs(m["up"] - 430 - 0.02 * m["here"])[20:-20].max() < 0.006 and np.abs(m["tilt"] + 0.025).max() < 0.002, "height and fall out of rough points with cars among them"

    # A tile's own road beside it runs into the piece: exact near the cut, untouched far off, no corner between.
    piece = {"metre": 5.0, "rows": np.c_[m["here"], m["c"], m["up"], m["tilt"], np.stack([-m["r"][:, 1], m["r"][:, 0]], 1)][20:-20]}
    long, metre = 4000.0, np.arange(0.0, 4000.0)
    d = (metre - 5 + long / 2) % long - long / 2
    mine = at + np.outer(d, ahead) + [0.3, -0.2]
    up, tilt = 430.4 + 0.02 * d, np.full(len(d), -0.02)
    p, u, t = seam.hold(metre, mine, up, tilt, piece, closed_long=long)
    held, free = np.abs(d) <= seam.HELD, np.abs(d) >= seam.HELD + seam.RUN
    want = np.array(piece["rows"])[np.round(d[held] + 40).astype(int)]
    assert np.abs(p[held] - want[:, 1:3]).max() < 1e-9 and np.abs(u[held] - want[:, 3]).max() < 1e-9 and np.abs(t[held] - want[:, 4]).max() < 1e-9
    assert (p[free] == mine[free]).all() and (u[free] == up[free]).all()
    turn = np.roll(u, 200)[:400]
    assert np.abs(np.diff(turn, 2)).max() < 0.002, "no corner in the height where the two meet"
    print("cuts: the road at a cut is read out of paint and points, and a tile's own road runs into it")


def followed():
    """One side of a wide road, a kilometre and a half with two bends and a lane that begins on the outside: followed by its paint from the piece at one end to the piece at the other."""
    long, fine = 1500, np.arange(-60, 1560.01, 0.05)
    bend = np.interp(fine, [0, 250, 370, 600, 720, 900, 1000, 1250, 1350, 1600], [0, 0, 1 / 700, 1 / 700, 0, 0, -1 / 900, -1 / 900, 0, 0])
    way = 0.7 + np.cumsum(bend) * 0.05
    c = np.array([200.0, 300.0]) + np.cumsum(np.stack([np.cos(way), np.sin(way)], 1), 0) * 0.05
    r = np.stack([np.sin(way), -np.cos(way)], 1)
    tree, rng = cKDTree(c), np.random.default_rng(6)

    class Photo:
        def at(self, p):
            q = np.asarray(p, float).reshape(-1, 2)
            i = tree.query(q)[1]
            x, along = ((q - c[i]) * r[i]).sum(1), fine[i]
            edge = np.interp(along, [800, 840], [5.5, 9.1])
            v = np.full(len(q), 120.0)
            dash = along % 18 < 6
            v[(np.abs(x + 5.5) < 0.09) | (np.abs(x - edge) < 0.09) | (dash & ((np.abs(x + 1.8) < 0.08) | (np.abs(x - 1.8) < 0.08) | ((along > 840) & (np.abs(x - 5.5) < 0.12))))] = 225
            v[(np.abs(x) < 12) & (np.abs(along - 480) < 6)] = 60  # the shadow of a bridge
            v = v[:, None] + rng.normal(0, 4, (len(q), 1)) + [0, 1, 2]
            v[(x < -6.8) | (x > edge + 2.6)] = [90, 125, 70]
            return v.reshape(*np.shape(p)[:-1], 3)

    class Road:
        zero = np.zeros(2)

    def piece(at, right):
        k = [int(np.abs(fine - (at + d)).argmin()) for d in range(-40, 41)]
        dash = [{"at": v, "wide": 0.2, "share": 0.33, "bright": 100} for v in (-1.8, 1.8)]
        return {"metre": float(at), "driven": True, "radius_m": None, "one_way": True, "lanes_between": [-5.5, right], "lines": [{"at": v, "wide": 0.2, "share": 1.0, "bright": 100} for v in (-5.5, right)] + dash,
                "rows": np.c_[np.arange(-40, 41), c[k], 50 + 0.01 * fine[k], np.full(81, -0.025), np.stack([-r[k][:, 1], r[k][:, 0]], 1)].tolist()}

    def ground(way, cache, p):
        i = tree.query(p)[1]
        z = 50 + 0.01 * fine[i] - 0.025 * ((p - c[i]) * r[i]).sum(1) + rng.normal(0, 0.02, len(p))
        return np.where(np.abs(fine[i] - 1100) < 15, 40.0, z)  # a valley under a bridge

    # A tunnel in the first bend: the photo shows a wood there with a pale lane across, the open map's line runs a metre beside the road's.
    class Hill(Photo):
        def at(self, p):
            q = np.asarray(p, float).reshape(-1, 2)
            i = tree.query(q)[1]
            v = super().at(q)
            v[(fine[i] > 380) & (fine[i] < 560)] = [70, 95, 60]
            v[(np.abs(q[:, 0] - c[int(np.abs(fine - 470).argmin()), 0] - 6) < 0.3) & (fine[i] > 380) & (fine[i] < 560)] = 225
            return v.reshape(*np.shape(p)[:-1], 3)

    class Mapped(Road):
        at = staticmethod(lambda m: np.stack([np.interp(m, fine, (c + r)[:, k]) for k in (0, 1)], -1))
        heading = staticmethod(lambda m: np.array([np.cos(np.interp(m, fine, way)), np.sin(np.interp(m, fine, way))]))

    through = follow.follow(Mapped, Hill(), piece(0, 5.5), 1000, [(380, 560)])
    away = {f["s"]: abs(float(((f["c"] - c[(k := tree.query(f["c"])[1])]) @ r[k]))) for f in through}
    assert max(v for s, v in away.items() if s < 1000) < 0.25 and sum(f.get("dark", False) for f in through) == 8, away

    line = lambda at, share: {"at": at, "share": share, "wide": 0.2, "bright": 100}
    worn = [([line(-10.8, 0.95), line(-5.5, v), line(-1.8, 0.33), line(1.8, 0.33), line(3.3, w), line(5.5, 1.0)], [None, None]) for v, w in ((0.9, 0.9), (0.7, 1.0), (0.5, 0.5), (0.6, 0.9), (0.9, 1.0))]
    assert (follow.sides(worn, (-5.5, 5.5), True) == [-5.5, 5.5]).all(), "a worn edge line is still the edge, not the whole one of the road beside it and not a joint in the concrete"
    anew = [([line(-7.2, 0.95), line(v, 1.0), line(-1.8, 0.33), line(1.8, 0.33), line(5.5, 1.0)], [None, None]) for v in (-5.5, -5.5, -6.1, -6.2, -5.9)]
    assert (follow.sides(anew, (-5.5, 5.5), True)[:, 0] == [-5.5, -5.5, -6.1, -6.2, -5.9]).all(), "where the paving changes the edge line is painted half a metre further out, and is still the edge"
    begin, end = piece(0, 5.5), piece(long, 9.1)
    found = follow.follow(Road, Photo(), begin, long + seam.HELD - 5)
    side = follow.sides([(f["lines"], f["rims"]) for f in found], begin["lanes_between"], True)
    line, half, _, _ = follow.lay_out(found, side, begin, end, long)
    d, i = tree.query(line)
    off = np.abs(((line - c[i]) * r[i]).sum(1))
    assert off.max() < 0.06, f"the road lies {off.max():.3f} m beside its paint, at metre {fine[i][off.argmax()]:.0f}"
    blind = np.where(np.array([200 < f["s"] < 680 for f in found])[:, None], np.nan, side)
    i_ = tree.query(gap := follow.lay_out(found, blind, begin, end, long)[0])[1]
    assert (miss := np.abs(((gap - c[i_]) * r[i_]).sum(1)).max()) < 0.25, f"where no edge is seen for long the road still bends as it was followed: {miss:.2f} m beside it"
    right = built.heading(line, False)[1]
    _, lanes, _ = follow.paint(Road, Photo(), line, right, (-5.5, 5.5), True, (-11.0, 18.0))
    at = np.arange(len(lanes)) * 10.0 - 40
    assert np.nanmax(np.abs(lanes[:, 0] + 5.5)) < 0.1 and np.nanmax(np.abs(lanes[at < 780, 1] - 5.5)) < 0.1 and np.nanmax(np.abs(lanes[at > 860, 1] - 9.1)) < 0.1, "a lane that begins on the outside moves that side and not the road"
    was, seam.ground_at = seam.ground_at, ground
    try:
        n = len(line)
        spans = np.abs(fine[i] - 1100) < 18
        up, tilt, _, _ = follow.heights(Road, {}, line, right, np.full(n, -5.5), np.full(n, 5.5), spans)
    finally:
        seam.ground_at = was
    assert np.abs(up - 50 - 0.01 * fine[i]).max() < 0.03 and np.abs(tilt + 0.025).max() < 0.004, f"the height goes over the bridge and not down into the valley: {np.abs(up - 50 - 0.01 * fine[i]).max():.3f} m"
    print("followed: a road drawn after its own paint, through two bends, a shadow, a new lane and over a bridge")


def wound():
    """A country road with narrow bends, drawn after its two edges along a map's line that lies metres beside it: through a shadow, through a village without paint, and past a pavement as grey as the road, where an eye has to say what is what."""
    long, fine = 700, np.arange(-140, 840.01, 0.05)
    bend = np.interp(fine, [0, 60, 90, 170, 200, 260, 290, 380, 410, 700], [0, 0, 1 / 90, 1 / 90, 0, 0, -1 / 70, -1 / 70, 0, 0])
    turn = 0.4 + np.cumsum(bend) * 0.05
    c = np.array([100.0, 200.0]) + np.cumsum(np.stack([np.cos(turn), np.sin(turn)], 1), 0) * 0.05
    r = np.stack([np.sin(turn), -np.cos(turn)], 1)
    tree, rng = cKDTree(c), np.random.default_rng(3)
    beside = lambda s: 1.6 * np.sin(np.asarray(s, float) / 45)  # so far the open map's line lies to the right of the road

    class Photo:
        def at(self, p):
            q = np.asarray(p, float).reshape(-1, 2)
            i = tree.query(q)[1]
            x, s = ((q - c[i]) * r[i]).sum(1), fine[i]
            v = np.where((np.abs(x) < 3.3)[:, None], [120.0, 121, 122], [90.0, 125, 70])
            v[(s > 520) & (s < 600) & (x > -6.2) & (x <= -3.3)] = [124, 124, 123]
            v[(np.abs(np.abs(x) - 3.05) < 0.08) & ((s < 440) | (s > 610))] = 215
            v[(np.abs(s - 230) < 15) & (x > -1.0)] *= 0.25
            v[(s > 525) & (s < 595) & (x > 0.5)] = [18, 25, 48]
            return (v + rng.normal(0, 3, (len(q), 1))).reshape(*np.shape(p)[:-1], 3)

    class Road:
        zero, long, closed = np.zeros(2), 5000.0, False

        @staticmethod
        def at(s):
            i = np.clip(np.round((np.asarray(s, float) - fine[0]) / 0.05).astype(int), 0, len(fine) - 1)
            return c[i] + beside(s)[:, None] * r[i]

    def piece(at):
        k = [int(np.abs(fine - (at + d)).argmin()) for d in range(-40, 41)]
        return {"metre": float(at), "one_way": False, "lanes_between": [-3.05, 3.05], "rows": np.c_[np.arange(-40, 41), c[k]].tolist()}

    def miss(read):
        some, arrives = led.follow(Road, Photo(), 0.0, long, piece(0), piece(long), read)
        p = np.array([f["c"] for f in some])
        i = tree.query(p)[1]
        assert abs(arrives - long) < 1.5 and [f["read"] for f in some] == [bool(read) and 505 < f["s"] < 615 for f in some], (arrives, [f["s"] for f in some if f["read"]])
        return fine[i], ((p - c[i]) * r[i]).sum(1), np.array([f["half"] for f in some])

    s, off, half = miss([])
    free = (s < 490) | (s > 630)
    assert np.abs(off[free]).max() < 0.2 and np.abs(half[free] - 3.1).max() < 0.3, f"{np.abs(off[free]).max():.2f} m beside the road at metre {s[free][np.abs(off[free]).argmax()]:.0f}"
    assert np.abs(off[~free]).max() > 0.6, "houses' shadows on one side and a pavement on the other mislead the program: else this proves nothing about the eye"
    at = np.arange(510, 611, 10)
    s, off, half = miss([{"line": [[float(m), float(-beside(m)), 3.2] for m in at]}])
    assert np.abs(off).max() < 0.35 and np.abs(half - 3.1).max() < 0.35, f"where an eye read the middle the road keeps to it: {np.abs(off).max():.2f} m beside it at {s[np.abs(off).argmax()]:.0f}"
    print("wound: a country road drawn after its edges along the open map's line, and after an eye where they do not show")


def tiles(t):
    """A made-up long road: out on one side of a wide road, a turn, back on its other side, over itself and round through open country."""
    turn = np.linspace(0, np.pi, 20)
    line = np.concatenate([[[0, 0], [0, 9000]], np.c_[-112 + 112 * np.cos(turn), 9000 + 112 * np.sin(turn)][1:], [[-224, 8800], [-24, 8300], [-24, 6000], [40, 5600], [600, 5200], [4500, 5000], [8000, 3500], [8000, 500],
                           [5000, -1500], [1500, -1600], [500, -1200], [60, -600], [0, 0]]]).astype(float)
    fine = way_.dense(line, 10.0)
    fine = np.stack([gaussian_filter1d(fine[:-1, k], 6, mode="wrap") for k in (0, 1)], 1)
    fine = np.r_[fine, fine[:1]]
    metre, zero = np.r_[0, np.cumsum(np.hypot(*np.diff(fine, axis=0).T))], np.array([500000, 5300000])
    np.savetxt(t / "made.line.csv", np.c_[metre, fine + zero], "%.3f", delimiter=",", header="metre,east,north", comments="")
    recipe_ = 'id="made"\nname="Made"\nline="made.line.csv"\ncrs="EPSG:25832"\nzero=[500000,5300000]\n%s\n[tile]\nlong_m=3000\nmost_m=3960\nland_m=400\n'
    (t / "made.way.toml").write_text(recipe_ % "")
    way = way_.Way(t / "made.way.toml", t / "work")
    to = pyproj.Transformer.from_crs(25832, 4326, always_xy=True)
    lonlat = lambda q: [{"lat": b, "lon": a} for a, b in zip(*to.transform(*(np.asarray(q, float) + zero).T))]
    things_ = [{"type": "way", "id": 1, "nodes": list(range(1000, 1000 + len(fine))), "geometry": lonlat(fine), "tags": {"highway": "motorway", "lanes": "3"}},
               {"type": "way", "id": 2, "nodes": [1, 2], "geometry": lonlat([[-300, 2900], [300, 2900]]), "tags": {"highway": "secondary", "bridge": "yes"}},
               {"type": "way", "id": 3, "nodes": [3, 4, 5, 6, 3], "geometry": lonlat([[20, 6900], [60, 6900], [60, 6950], [20, 6950], [20, 6900]]), "tags": {"building": "yes"}}]
    (way.store / "map").mkdir(parents=True)
    for k, q in enumerate(way.map_squares()):
        (way.store / "map" / f"{q[0]}_{q[1]}.json").write_text(json.dumps({"elements": things_ if k == 0 else []}))

    def split(way):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            way_.split(way)
            holds = tile.check(way)
        told = json.loads(way.tiles_file.read_text())
        assert not holds and said.getvalue().count("things are not right") == 1 and "\n  the cuts are not measured" in said.getvalue(), said.getvalue()
        return told["tiles"], told["seams"]

    parts, seams = split(way)
    assert 7 <= len(parts) <= 14 and all(max(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]) <= 3960 for p in parts), [p["long_m"] for p in parts]
    both = [c for c in seams if len(c["metres"]) == 2]
    assert both and all(abs(way.at(c["metres"][0])[1] - way.at(c["metres"][1])[1]) < 1 for c in both), "a cut goes through both sides of the wide road, straight across"
    at_y = [way.at(m)[1] for c in both for m in c["metres"]]
    assert min(abs(y - 2900) for y in at_y) > 60 and min(abs(y - 6925) for y in at_y) > 30, "not through a bridge, not through a house"
    # Somebody has seen a better place, and somebody else what the map does not know.
    a = round(parts[3]["road"][0][1])
    (t / "made.way.toml").write_text(recipe_ % f"cuts=[{a + 150}]")
    assert min(abs(m - a - 150) for c in split(way_.Way(t / "made.way.toml", t / "work"))[1] for m in c["metres"]) < 10
    (t / "made.way.toml").write_text(recipe_ % f"[[keep]]\nalong=[{a - 100},{a + 100}]")
    assert min(abs(m - a) for c in split(way_.Way(t / "made.way.toml", t / "work"))[1] for m in c["metres"]) >= 145
    # The board: the first who takes a tile has it.
    with contextlib.redirect_stdout(io.StringIO()):
        way_.board(way, "t02", "one")
        assert "one" in refused(way_.board, way, "t02", "two") and "one" in refused(way_.board, way, "t02", "two", "done")
        way_.board(way, "t02", "one", "leave")
        way_.board(way, "t02", "two")
    print(f"tiles: a long road that comes back beside itself in {len(parts)} tiles, every metre and every place in one of them")


def made_road(long=1300.0):
    """One side of a wide road in a bend, as `along.Road` has a finished one."""
    m = np.arange(-40.0, long + 41)
    way = 0.4 + np.cumsum(np.interp(m, [200, 400, 900, 1100], [0, 1 / 900, 1 / 900, 0]))
    c = np.cumsum(np.stack([np.cos(way), np.sin(way)], 1), 0)
    r = object.__new__(along.Road)
    t, right = built.heading(c, False)
    one = np.ones(len(m))
    r.way, r.zero = type("Way", (), {"closed": False, "long": long, "zero": np.zeros(2)}), np.zeros(2)
    r.parts = [{"m": m, "c": c, "up": 100 + 0.02 * m, "tilt": -0.025 * one, "right": right, "ahead": t, "from": 0.0, "to": long, "bend": 0 * one, "lanes_left": -5.5 * one, "lanes_right": 5.5 * one, "paved_left": -6.2 * one, "paved_right": 8 * one,
                "tree": cKDTree(c)}]
    return r


def stood():
    """What lies and stands along a finished road: its paint stroke by stroke with a shadow on it, what a reader says against the program, trees but no wires, a bridge over the road but no gantry."""
    road, rng = made_road(), np.random.default_rng(8)

    class Photo:
        def at(self, p):
            q = np.asarray(p, float).reshape(-1, 2)
            m, x = road.of(0, q)
            v = np.full(len(q), 120.0)
            v[(np.abs(x + 5.5) < 0.12) | ((np.abs(x + 1.8) < 0.1) & (m % 18 < 6))] = 225
            v[np.abs(m - 489) < 5] = 60  # one dash and some of the line lie in a shadow
            return (v[:, None] + rng.normal(0, 4, (len(q), 1)) + [0, 1, 2]).reshape(*np.shape(p)[:-1], 3)

    m = np.arange(0.0, 1300, 10)
    rows = np.concatenate([np.stack([m, np.full(len(m), x), np.full(len(m), 0.3), np.full(len(m), share)], 1) for x, share in ((-5.5, 1.0), (-1.8, 0.33))])
    edge, dashes = strokes.find(road, 0, Photo(), rows)
    assert edge["kind"] == "whole" and len(edge["strokes"]) == 1 and edge["strokes"][0][1] - edge["strokes"][0][0] > 1290, "a shadow does not cut a line in two"
    assert np.allclose(dashes["kind"], [6, 18], atol=0.25), dashes["kind"]
    first = np.array(dashes["strokes"])[:, 0]
    assert np.abs((first + 9) % 18 - 9).max() < 0.35 and np.abs(np.diff(first) - 18).max() < 0.5, "every dash where it is painted, the one in the shadow too"

    # The pale strip between two wheel tracks is no paint; a worn edge line beside a bright one is, and so are dashes.
    long = lambda x, share, bright: np.stack([m, np.full(len(m), x), np.full(len(m), 0.3), np.full(len(m), share), np.full(len(m), bright)], 1)
    assert strokes.worn([long(-3.2, 1.0, 34.0), long(-1.4, 0.8, 14.0), long(0.0, 0.33, 14.0), long(1.4, 0.8, 14.0), long(3.2, 1.0, 70.0)]) == [False, True, False, True, False]
    assert strokes.even([3.4, 12.2], [0] * 19) and not strokes.even("whole", [0] * 19) and not strokes.even([5.7, 11.3], [0] * 3) and not strokes.even([1.4, 6.0], [0] * 23)

    # Where the ground between two roads is as pale as the asphalt, the picture's rim lies on the other one: this road's is just beyond its line, or at the barrier that stands there, or where a reader says.
    ends, auto = {"one_way": True, "paved": []}, [[float(x), -18.0, 9.0] for x in range(0, 1300, 5)]
    lane = float(np.median(road.parts[0]["lanes_left"]))
    solid = [{"seen": 1.0, "line": [[float(x), lane - 1.4, 0.8] for x in range(600, 900, 10)]}]
    got = stock.rims(None, road, 0, auto, [{"stretch": 1, "side": "left", "line": [[1000, lane - 1.1], [1100, lane - 1.1]]}], solid, ends)
    at = lambda x: round(lane - float(np.interp(x, got[:, 0], got[:, 1])), 2)
    assert (at(300), at(750), at(1050)) == (0.7, 1.4, 1.1), (at(300), at(750), at(1050))

    # At a tile's end the rim is where the readers have it, both tiles' the same: the middle of their two; where nobody says it, as it was measured.
    end = float(road.metre(0, [1290])[0])
    for hand, beside, want in ([(1100, 1.1), (end, 1.1)], None, 1.1), ([(1100, 1.1), (end, 1.1)], [lane - 1.5, None], 1.3), ([], [lane - 1.5, None], 1.5), ([], None, 2.0):
        said = [{"stretch": 1, "side": "left", "line": [[m, lane - x] for m, x in hand]}] if hand else []
        got = stock.rims(None, road, 0, auto, said, [], {"one_way": True, "paved": [(end, [lane - 2.0, 9.0], beside)]})
        assert at(end) == want, (at(end), want)

    # Where a whole line stops and goes on, and nothing else is painted, a reader is told.
    line = lambda kind, off, *runs: {"wide": 0.15, "kind": kind, "line": [[0, off], [1300, off]], "strokes": [list(r) for r in runs]}
    said = stock.bare(road, 0, [line("whole", 5.4, (0, 300), (320, 700), (702, 1000), (1200, 1300)), line("whole", -5.4, (0, 500), (530, 1300)), line([6, 12], -5.4, (500, 506), (512, 518), (524, 530))], 0, 1300)
    assert said == [(300, 320, 5.4)], said

    # A reader's line takes the place of the program's within half a metre; `no` takes some of it away.
    paint = stock.replaced(road, 0, [json.loads(json.dumps(edge))], {"stretch": 1, "line": [[300, -5.4], [500, -5.4]], "dash": [3, 6], "colour": "yellow"})
    assert [round(b - a) for a, b in paint[0]["strokes"]] == [round(300 - edge["strokes"][0][0]), round(edge["strokes"][0][1] - 500)] and paint[1]["colour"] == "yellow" and len(paint[1]["strokes"]) == 34
    left = stock.without(road, 0, paint, [{"what": "paint", "stretch": 1, "along": [250, 600], "off": [-6, -5]}])
    assert sum(b - a for p in left for a, b in p["strokes"] if b > 250 and a < 600) < 1.5
    line = stock.simple(np.c_[np.arange(100.0), np.r_[np.zeros(50), np.linspace(0, 2, 50)]], 0.05)
    assert len(line) == 3 and stock.on([[0, 1], [10, 1], [10, 3], [20, 3]], np.array([9.9, 10.1])).tolist() == [1, 3], "two points at one metre are a step"

    # Out of the laser's points: a round tree, a wire, a bridge over the road and a gantry.
    here = lambda q: 100 + 0.02 * road.of(0, np.asarray(q, float))[0] - 0.6
    spread = lambda n, *half: rng.uniform(-1, 1, (n, len(half))) * half
    tree, wire = road.at(0, 700, 25)[:2], road.at(0, 800, 30)[:2]
    ball = spread(900, 3, 3, 4)
    ball = ball[(ball[:, 0] ** 2 + ball[:, 1] ** 2) / 9 + ball[:, 2] ** 2 / 16 < 1]
    q = [np.c_[tree + ball[:, :2], here(tree[None]) + 8 + ball[:, 2]], np.c_[wire + spread(60, 20, 0.1), here(wire[None]) + np.full(60, 14.0)]]
    for at, wide in (400, 10.0), (600, 1.5):  # along the road, and 30 m to both sides of it
        a = np.stack([at + spread(4000, wide / 2)[:, 0], spread(4000, 30 if wide > 4 else 8)[:, 0]], 1)
        q.append(np.c_[road.at(0, a[:, 0], a[:, 1])[:, :2], 100 + 0.02 * at + 6.0 + rng.normal(0, 0.03, len(a))])
    crown, wires = np.stack([500 + spread(4000, 5)[:, 0], spread(4000, 9)[:, 0]], 1), np.stack([rng.uniform(645, 655, 260), rng.uniform(-30, 30, 260)], 1)  # what else is wide enough over the lanes
    q.append(np.c_[road.at(0, crown[:, 0], crown[:, 1])[:, :2], 100 + 0.02 * 500 + rng.uniform(4, 11, len(crown))])
    q.append(np.c_[road.at(0, wires[:, 0], wires[:, 1])[:, :2], np.full(len(wires), 100 + 0.02 * 650 + 8.0)])
    ground = np.stack([rng.uniform(300, 900, 20000), rng.uniform(-60, 60, 20000)], 1)
    q.append(np.c_[road.at(0, ground[:, 0], ground[:, 1])[:, :2], here(road.at(0, ground[:, 0], ground[:, 1])[:, :2])])
    q = np.concatenate(q)
    paved = road.at(0, rng.uniform(300, 900, 20000), rng.uniform(-3, 3, 20000))[:, :2]
    q = np.concatenate([q, np.c_[paved, here(paved)]])
    points = {"x": q[:, 0], "y": q[:, 1], "z": q[:, 2], "kind": np.r_[np.full(len(q) - len(paved), 255), np.full(len(paved), 2)]}
    bridge, = over.find(road, points, here)
    metre, off = road.of(0, np.array(bridge["line"])[:, :2])
    assert abs(bridge["wide"] - 10) < 0.8 and np.abs(metre - 400).max() < 1.5 and np.ptp(off) > 54 and np.abs(np.array(bridge["line"])[:, 2] - 114).max() < 0.1, "the deck, and not the gantry, nor a crown over the road, nor wires"
    rims = lambda k, m: (np.full(len(m), -6.2), np.full(len(m), 8.0))
    deck = {"line": [road.at(0, m, 0).tolist() for m in np.arange(480.0, 521, 5)], "wide": 14.0}
    assert over.own(road, bridge, rims) == 0 and over.own(road, deck, rims) > 0.85, "a deck above the road, and one that is the road"
    (x, y, z, turn, wide), = over.stands(road, bridge, {"stretch": 1, "at": [402, 0], "piers": [-9.0]})
    assert np.hypot(*(road.at(0, 402, -9)[:2] - (x, y))) < 0.01 and abs(z - 114) < 0.2 and wide == bridge["wide"], "a pillar where somebody saw it"
    st = {"stretches": [{"left": [[-40, -6.2], [1340, -6.2]], "right": [[-40, 8.0], [1340, 8.0]]}]}
    legs = [q[0] for q in lay.under(road, st, {"stretch": 1, "along": [200, 328]})]
    assert np.abs(np.array(legs) - [232, 264, 296]).max() < 0.5 and not lay.under(road, st, {"stretch": 1, "along": [200, 240]}), "a long bridge stands on pillars, a short one on its ends"
    legs = [q[0] for q in lay.under(road, st, {"stretch": 1, "along": [200, 328], "piers": [210, 300]})]
    assert np.abs(np.array(legs) - [210, 300]).max() < 0.5 and not lay.under(road, st, {"stretch": 1, "along": [200, 328], "piers": []}), "or on those that its entry names"
    stands = over.piers(road, bridge, lambda k, m: (np.full(len(m), -6.2), np.full(len(m), 8.0)))
    assert len(stands) == 2 and over.near_deck([bridge], np.array([road.at(0, 400, 0)[:2], road.at(0, 420, 0)[:2]])).tolist() == [True, False]
    (e, n, high, half, _), = [t for t in stock.trees(road, points, here, lambda q: over.near_deck([bridge], q, 3)) if np.hypot(*(t[:2] - tree)) < 40 or np.hypot(*(t[:2] - wire)) < 30]
    assert np.hypot(e - tree[0], n - tree[1]) < 1.5 and abs(high - 12) < 0.6 and 2 < half < 3.4, "the tree, and not the wire"
    # Somebody saw between which walls it is open: from there on it is shorter, or longer.
    stock.over.as_read(road, [bridge], {"stretch": 1, "at": [402, 0], "opening": [-12.0, 14.0], "piers": [-6.0]})
    off = road.of(0, np.array(bridge["line"])[:, :2])[1]
    assert abs(np.ptp(off) - 27) < 0.4 and len(bridge["piers"]) == 1 and bridge["walls"] > 5, "a wall under each end, half a metre behind the opening"
    try:
        stock.over.as_read(road, [bridge], {"stretch": 1, "at": [900, 0], "opening": [-12, 14]})
        raise AssertionError("no bridge there")
    except SystemExit as e:
        assert "no bridge" in str(e)

    # Roofs and panels are smooth, a thicket is not: only that one is planted.
    side = lambda n, m, off, *half: road.at(0, m + rng.uniform(-half[0], half[0], n), off + rng.uniform(-half[1], half[1], n))[:, :2]
    panel, thick = side(3000, 500, 30, 12, 4), side(3000, 560, 30, 12, 4)
    q = np.concatenate([panel, thick])
    z = np.r_[here(panel) + 1.5 + 0.02 * (panel[:, 0] - panel[0, 0]), here(thick) + rng.uniform(0.3, 2.6, len(thick))]
    smooth = stock.built_smooth(q, z)
    assert smooth[:3000].mean() > 0.9 and smooth[3000:].mean() < 0.05
    low = np.array(stock.bushes(road, {"x": q[:, 0], "y": q[:, 1], "z": z, "kind": np.full(len(q), 255)}, here, lambda q: np.zeros(len(q), bool)))
    metre, off = road.of(0, low[:, :2])
    assert len(low) > 15 and (np.abs(metre - 560) < 14).all() and (np.abs(off - 30) < 6).all(), f"{len(low)} bushes, all of them in the thicket"
    print("stood: paint stroke by stroke, a reader's word over the program's, a tree and no wire, a bridge and no gantry, a thicket and no solar panels")


def grew():
    """What nobody names each time: grass at the rim and under the rails, the pieces that close a double rail, a row with holes in it, pieces of another kind in between."""
    road = made_road()
    wall = lambda what, a, b, off, **more: {"stretch": 1, "what": what, "line": [[a, off], [b, off]], **more}
    s = {"stretches": [{"left": [[-40, -6.2], [1340, -6.2]], "right": [[-40, 8.0], [800, 8.0], [801, 11.0], [900, 11.0], [901, 8.0], [1340, 8.0]]}], "bridges": [{"stretch": 1, "along": [1000, 1030]}],
         "grounds": [{"stretch": 1, "what": "concrete", "outline": [[200, 8.0], [204, 8.0], [204, 11], [200, 11]]}, {"stretch": 1, "what": "earth", "outline": [[300, 8.0], [340, 8.0], [340, 11], [300, 11]]}],
         "walls": [wall("concrete_barrier", 0, 1300, -6.4), wall("guard_rail", 100, 400, 8.6, ends=["down", "on"]), wall("guard_rail_double", 400, 500, 8.6, ends=["on", "on"]), wall("guard_rail", 500, 560, 8.6), wall("guard_rail", 600, 700, 10.5)]}
    strips = verge.grown(road, s, {"edge": "low", "rail": "tall"})
    where = lambda what: [(w["line"][0][0], w["line"][-1][0]) for w in strips if w["what"] == what]
    assert where("tall") == [(100, 199), (205, 560)], f"under the rail, not on the chute of concrete, but on bare earth: {where('tall')}"
    ends = np.array(where("low"))
    assert len(ends) == 5 and ends[0].tolist() == [0, 99] and ends[1][0] == 561 and np.abs(ends[1:].ravel() - [561, 799, 802, 899, 902, 998, 1032, 1300]).max() <= 1, "beside the rail that stands far off too, round the bay, not on the bridge"
    assert all(abs(v - 0.05 - np.interp(m, *np.array(s["stretches"][0]["right"], float).T)) < 0.07 for w in strips for m, v in w["line"]), "all of it at the right rim: on the left stands a wall"

    twice = verge.pavings(types.SimpleNamespace(parts=road.parts * 2, at=lambda k, *a: road.at(0, *a)), {"stretches": [s["stretches"][0]] * 2})
    m = np.array([100.0, 500, 1200])
    assert verge.elsewhere(verge.pavings(road, s), 0, m, road.at(0, m, 7.5)[:, :2]).tolist() == [False] * 3 and verge.elsewhere(twice, 0, m, road.at(0, m, [7.5, 8.35, 7.5])[:, :2]).tolist() == [True, False, True], "no grass on the asphalt of a road that leaves here"
    assert verge.elsewhere(verge.pavings(road, s), 0, m + 300, road.at(0, m, 7.5)[:, :2]).all(), "nor on its own where it comes by again"
    read = types.SimpleNamespace(tile={"road": [[0, 1300]], "there": [{"what": "bridge", "from": a, "to": a + 30, "small": small} for a, small in ((100, False), (400, False), (700, True))]}, parts=[{"from": 0, "to": 1300}], metre=lambda k, m: np.asarray(m, float))
    assert [q["along"] for q in stock.unread(read, [{"stretch": 1, "along": [95, 128]}])] == [[400, 430]], "the bridge nobody wrote down"

    first, last = verge.closed(road, s, {"guard_rail_double": {"begin": "up", "end": "down", "back_m": 0.27}})
    assert (first["what"], first["at"], first["turn"]) == ("up", [400.0, 8.87], 270.0) and (last["what"], last["at"]) == ("down", [500.0, 8.87])
    s["walls"][2]["ends"] = ["cut", "on"]
    assert len(verge.closed(road, s, {"guard_rail_double": {"begin": "up", "end": "down"}})) == 1

    m = np.unique(np.r_[0.0, np.arange(10.0, 600, 10), 600])
    some = verge.broken({"what": "weeds", "gaps": 0.33}, m, 3)
    long = sum(q[-1] - q[0] for _, q in some)
    assert 280 < long < 520 and len(some) > 20 and all(abs((q[-1] - q[0]) / 6 - round((q[-1] - q[0]) / 6)) < 1e-6 for _, q in some), long
    parts = verge.broken({"what": "wall", "other": "wall_open", "other_along": [[100, 199]]}, m, 0)
    assert [(n, q[0], q[-1]) for n, q in parts] == [("wall", 0, 102), ("wall_open", 102, 198), ("wall", 198, 600)] and len(parts[1][1]) == 11, "cut where a piece ends"
    assert verge.broken({"what": "wall"}, m, 0)[0][1] is m
    print("grew: grass at the rim and under the rails and on no concrete, a rail's ends closed, rows with holes")


def repeated():
    """Grates in the paving and posts behind a rail are found by themselves, also where steps are uneven and some are hidden; and one that somebody points at finds all like it."""
    road, rng = made_road(), np.random.default_rng(5)
    grates = np.arange(200, 700, 10.0) + rng.uniform(-0.4, 0.4, 50)
    seen = np.delete(grates, [7, 20, 21, 40])  # under a car

    class Photo:
        def at(self, p):
            m, off = road.of(0, np.asarray(p, float).reshape(-1, 2))
            v = np.where(off < 8.0, 175.0, 90.0) + 60 * (np.abs(off - 5.6) < 0.12) - 50 * (np.abs(off - 8.3) < 0.2) + rng.normal(0, 4, len(m))
            v -= 70 * np.exp(-(np.min(np.hypot(m[:, None] - seen, off[:, None] - 7.2), 1) / 0.25) ** 2)
            return np.repeat(v[:, None], 3, 1).reshape(*np.shape(p)[:-1], 3)

    # Posts every 50 m behind a rail: two have no point in the laser, and later six in a row; a bush as high as they stands between two, a lamp in the row, and one had to give way to a mouth.
    m, off = rng.uniform(150, 1250, 200000), rng.uniform(-10, 14, 200000)
    high, light = np.where(np.abs(off - 8.6) < 0.15, 0.72, 0.05) + rng.normal(0, 0.02, len(m)), np.full(len(m), 900)
    posts = np.arange(175, 1200, 50.0)
    posts[4] += 6
    hit = np.delete(posts, [2, 3, 10, 11, 12, 13, 14, 15])
    bush, lamp = np.c_[rng.normal(290, 0.5, 60), rng.normal(9.6, 0.5, 60), rng.uniform(0.3, 1.2, 60), np.full(60, 500)], np.c_[np.full(9, 440.0), np.full(9, 8.8), np.linspace(0.8, 6, 9), np.full(9, 900)]
    things_ = np.concatenate([np.c_[np.repeat(hit, 2) + rng.normal(0, 0.05, 2 * len(hit)), np.full(2 * len(hit), 8.75), np.full(2 * len(hit), 1.1), np.full(2 * len(hit), 1000)], bush, lamp])
    m, off, high, light = (np.r_[v, w] for v, w in zip((m, off, high, light), things_.T))
    rims = np.array([[0, -6.0, 8.0], [1300, -6.0, 8.0]])
    up = road.at(0, m, off)[:, 2] + high
    found = alike.posts(road, 0, {"metre": m, "off": off, "high": high, "up": up, "light": light, "last": np.ones(len(m), bool)}, rims[:, [0, 2]])
    assert len(found) == len(posts) and np.abs(found[:, 0] - posts).max() < 6.1 and np.abs(found[found[:, 2] == 1, 0] - hit).max() < 0.2 and (found[:, 2] == 0).sum() == 8 and (found[:, 3] == 1).all(), found
    some = [tomllib.loads(q)["row"][0] for q in alike.proposals(road, Photo(), rims, found, 0, 150.0, 750.0)]
    assert len(some) == 3 and all(q["what"] == "?" for q in some) and "NOT seen" in some[2]["why"], some
    for q, true, right, off_by in zip(some, (grates, hit[hit < 750], found[(found[:, 2] == 0) & (found[:, 0] < 750), 0]), (7.2, 8.75, 8.75), (0.8, 0.2, 0.1)):
        near = np.abs(np.array(q["at_m"])[None] - true[:, None]).min(1)
        assert len(q["at_m"]) == len(true) and near.max() < off_by and np.abs(np.array(q["right"]) - right).max() < 0.25, (q, near.max())
        assert len(stock.single(road, q | {"what": "lid"}, [])) == len(true)
    assert alike.rows(np.c_[np.sort(rng.uniform(0, 700, 45)), np.full(45, 7.0)], steps=(15.0, 60.0), least=8) == [], "what lies anyhow is no row"
    old = squares.Photo
    squares.Photo = lambda *_: Photo()
    road.way.about, road.way.store = {"photo": None}, Path()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            found = alike.like(road, 0, 150.0, 750.0, (grates[3] + 0.2, 7.1))
    finally:
        squares.Photo = old
    line = found[np.abs(found[:, 1] - 7.2) < 0.3]
    assert (np.abs(line[None, :, 0] - seen[:, None]).min(1) < 0.25).mean() > 0.95 and len(line) < 1.1 * len(seen), (len(line), len(seen))
    print("repeated: grates and posts in rows by themselves, and all that look like one of them")


def rails():
    """A rail that was read beside its place goes onto the photo's one, where the laser saw nothing; and what stands in even steps on it."""
    road, rng = made_road(), np.random.default_rng(8)
    true = lambda m: 9.0 + 3 * np.exp(-(((m - 900) / 60) ** 2))

    class Photo:
        def at(self, p):
            m, off = road.of(0, np.asarray(p, float).reshape(-1, 2))
            v = np.where(off < 8.4, 180.0, 90.0) + rng.normal(0, 6, len(m))  # paving, then grass
            d = off - true(m)
            v += 40 * (np.abs(d) < 0.12) - 45 * (np.abs(d - 0.5) < 0.15)  # the rail, and its shadow beside it
            return np.repeat(v[:, None], 3, 1).reshape(*np.shape(p)[:-1], 3)

    m = np.arange(100.0, 320, 5)
    seen = [{"seen": 0.6, "line": np.c_[m, true(m), np.full(len(m), 0.75)].tolist()}, {"seen": 0.9, "line": np.c_[m, np.full(len(m), -7.0), np.full(len(m), 0.8)].tolist()}]
    look = stock.look_of_rails(road, 0, Photo(), seen)
    assert look is not None and stock.look_of_rails(road, 0, Photo(), seen[1:]) is None, "learnt from the rail and not from the wall between the roads"
    read = np.arange(400.0, 1201, 50)
    q = {"what": "guard_rail", "line": np.c_[read, true(read) + 0.8 + rng.normal(0, 0.1, len(read))].tolist()}
    fine = np.arange(405.0, 1196)
    miss = lambda w: np.abs(stock.on(w, fine) - true(fine))
    got = stock.snapped(road, 0, q, seen, Photo(), look)
    assert np.percentile(miss(got), 95) < 0.25 < np.median(miss(q["line"])), f"{np.percentile(miss(got), 95):.2f} m beside its place"
    assert miss(stock.snapped(road, 0, q | {"as_said": True}, seen, Photo(), look)).max() > miss(q["line"]).max() - 0.02
    assert stock.moves([[0, 5.0], [100, 5.0]], [[0, 5.0], [40, 5.0], [41, 4.4], [60, 4.4], [61, 5.0], [80, 5.0], [81, 5.9], [84, 5.9], [85, 5.0], [100, 5.0]]) == ["metres 41 to 60, 0.6 m to the left"], "a short jerk is nobody's business"
    walls = [{"stretch": 1, "what": "guard_rail_double", "line": got}, {"stretch": 1, "what": "guard_rail", "line": [[100, -9.0], [1200, -9.0]]}]
    row = stock.single(road, {"stretch": 1, "what": "post", "along": [500, 1000], "each_m": 50, "right": 9.5, "on": "guard_rail", "behind": 0.1, "skip": [651], "turn": 180}, walls)
    at = np.array([t["at"] for t in row])
    assert at[:, 0].tolist() == [500, 550, 600, *range(700, 1001, 50)] and np.abs(at[:, 1] - 0.1 - true(at[:, 0])).max() < 0.3 and set(row[0]) == {"stretch", "what", "turn", "at"}
    assert [t["at"] for t in stock.single(road, {"stretch": 1, "what": "lid", "along": [10, 40.5], "each_m": 10.1, "right": -6}, [])] == [[10, -6], [20.1, -6], [30.2, -6], [40.3, -6]]
    # Two roads 16 m apart, one goes north and one comes back; the readers of both have written down what lies in the middle.
    both = types.SimpleNamespace(at=lambda k, m, off=0.0: np.stack(np.broadcast_arrays(np.asarray(off, float) if k == 0 else 16.0 - np.asarray(off, float) - 32, np.asarray(m, float) if k == 0 else 1000.0 - np.asarray(m, float), 0.0), -1))
    walls = [{"stretch": 1, "what": "weeds", "line": [[100, -8.0], [500, -8.0]]}, {"stretch": 1, "what": "wall", "line": [[100, -6.5], [900, -6.5]]}, {"stretch": 2, "what": "wall", "line": [[100, -6.5], [900, -6.5]], "ends": ["down", "cut"]}, {"stretch": 2, "what": "weeds", "line": [[300, -8.3], [800, -8.3]], "ends": ["down", "cut"]}]
    masts = [{"stretch": 1, "what": "mast", "at": [200, -8.0]}, {"stretch": 2, "what": "mast", "at": [800.4, -8.2]}, {"stretch": 2, "what": "lamp", "at": [800.4, -8.2]}, {"stretch": 1, "what": "mast", "at": [200.5, -8.0]}]
    kept, stand, n = stock.once(both, walls, masts)
    assert n == 2 and kept[:3] == walls[:3] and len(kept) == 4 and kept[3]["ends"] == ["down", "on"] and np.abs(np.array(kept[3]["line"])[[0, -1], 0] - [300, 499]).max() < 1.1, kept
    assert [t["what"] for t in stand] == ["mast", "lamp", "mast"], "two of one reader stay two"
    print("rails: from beside their place onto the photo's, and what stands on them in even steps")


def both_ways():
    """A road that takes one side of two: the other side is laid from cut to cut too, and each side's things, photographs and pieces are its own."""
    road = made_road()
    one = road.parts[0]
    c = (one["c"] - 15 * one["right"])[::-1]
    ahead, right = built.heading(c, False)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    n = np.arange(0, s[-1])
    on = lambda v: np.stack([np.interp(n, s, v[:, j]) for j in (0, 1)], 1)
    k = np.argmin(np.hypot(*(on(c) - (one["c"] - 15 * one["right"])[-41]).T))
    m = 2000.0 + n - k
    end = float(m[np.argmin(np.hypot(*(on(c) - (one["c"] - 15 * one["right"])[40]).T))])
    flat = np.ones(len(n))
    two = {**{w: np.interp(n, s, one[w][::-1]) for w in ("up", "tilt")}, "m": m, "c": on(c), "ahead": on(ahead), "right": on(right), "from": 2000.0, "to": end, "lanes_left": -5.5 * flat, "lanes_right": 5.5 * flat, "paved_left": -6.2 * flat, "paved_right": 8 * flat, "bend": 0 * flat, "driven": False, "tree": cKDTree(on(c))}

    # From the cuts' pieces alone: which strand comes in, which goes out, and how long it is between them.
    def strand(p, at, driven):
        i = np.flatnonzero(np.abs(p["m"] - at) < 40.5)
        return {"driven": driven, "metre": float(at) if driven else None, "one_way": True, "rows": np.c_[p["m"][i] - at, p["c"][i], p["up"][i], p["tilt"][i], p["ahead"][i]].tolist()}

    class Way:
        long = 1e6

    seams = {"a": {"strands": [strand(one, 0, True), strand(two, end, False)]}, "b": {"strands": [strand(one, 1300, True), strand(two, 2000, False)]}}
    (a, b, come, go), = follow.across(Way, {"road": [[0.0, 1300.0]]}, seams)
    assert b is None and a == 2000 and come is seams["b"]["strands"][1] and go is seams["a"]["strands"][1], "the other side's traffic comes in where this one's goes out"
    assert not follow.across(Way, {"road": [[0.0, 1300.0]]}, {"a": {"strands": [strand(one, 0, True)]}}), "a road that is alone has nothing beside it"
    at = np.arange(0.0, 1300, 20)
    found = [{"s": v, "c": road_at[:2], "a": np.arctan2(*h[::-1])} for v, road_at, h in zip(at, two["c"][k + at.astype(int)], two["ahead"][k + at.astype(int)])]
    long = follow.arrives(found, go)
    assert abs(long - (end - 2000)) < 0.6, f"{long:.2f} m from cut to cut, {end - 2000:.2f} are true"
    u, v = follow.evenly(two["c"], a, long, come, go)
    assert abs(np.interp(a, v, u) - k) < 0.6 and np.abs(np.diff(u) - 1).max() < 0.01

    # What the readers get.
    road.parts.append(two)
    some = desk.pieces(road, 750)
    assert [q[0] for q in some] == [0, 0, 1, 1] and all(x[2] == y[1] for x, y in zip(some, some[1:]) if x[0] == y[0]) and some[0][1] == 0 and some[1][2] == 1300 and some[3][2] == end
    for i in (0, 1):
        _, left, right_ = desk.own(road, i, road.parts[i]["from"] + 100, road.parts[i]["to"] - 100)
        assert np.abs(left + 7.5).max() < 0.6 and (right_ == desk.SEEN).all(), "a side ends half way to the other one"
    rng = np.random.default_rng(3)
    posts = np.array([[10.0, 9.0, 1.1], [60.0, 9.0, 1.1], [35.0, 12.0, 8.0]])
    some = [np.c_[p[0] + rng.normal(0, 0.05, 9), p[1] + rng.normal(0, 0.05, 9), np.linspace(0.4, p[2], 9)] for p in posts] + [np.c_[rng.uniform(20, 25, 400), rng.uniform(0, 2, 400), rng.uniform(0.4, 1.6, 400)], np.c_[rng.uniform(0, 80, 300), rng.uniform(-5, 20, 300), rng.uniform(0, 0.2, 300)]]
    look = lambda those: (lambda found: (np.array([t[:4] for t in found]), found))(desk.narrow(*np.concatenate(those).T))
    got, _ = look(some)
    assert len(got) == 3 and np.abs(got[:, :3] - posts[[0, 2, 1]]).max() < 0.1, f"two posts and a mast, no car and no grass: {got.round(1).tolist()}"
    edge = np.array([[45.0, 9.0, 2.3], [45.1, 9.0, 2.6], [50.0, 9.0, 1.0], [50.1, 9.0, 1.1], [22.0, 2.9, 2.4], [22.1, 2.9, 2.5]])
    got, _ = look([*some, edge])
    assert len(got) == 4 and np.abs(got[:, 0] - 45.05).min() < 0.01, f"a sign seen on its edge has two points; two tips of grass and two beside a car are none: {got.round(1).tolist()}"
    # A round sign across the road, a board as wide as a lane that is turned a little, a long low fence beside it.
    plate = lambda at, x, turn, half, low, high, n: (lambda u, z: np.c_[at + u * np.sin(np.radians(turn)), x - u * np.cos(np.radians(turn)), z])(rng.uniform(-half, half, n), rng.uniform(low, high, n))
    got, all_ = look([some[-1], plate(30, 9, 180, 0.3, 1.9, 2.5, 12), plate(50, 12, 200, 2.4, 1.6, 3.4, 90), plate(70, 11, 270, 6, 0.4, 1.2, 200)])
    assert len(got) == 2 and all(min(abs(t[4] - want) % 360, 360 - abs(t[4] - want) % 360) < 12 for t, want in zip(all_, (180, 200))) and got[1][3] > 3.5, all_
    assert [float(v.split("@")[0]) for v in all_[0][5].split()] == sorted((float(v.split("@")[0]) for v in all_[0][5].split()), reverse=True)
    # A line in a shadow comes out, what lies in the sun stays as it is.
    photo = np.full((400, 400, 3), 120.0)
    photo[:, 200:] *= 0.2
    photo[100:104] *= 1.6
    light = desk.lit(photo)
    assert np.abs(light[:, :120] - photo[:, :120]).max() < 1 and light[300, 350, 0] > 2.2 * photo[300, 350, 0] and light[102, 350, 0] - light[90, 350, 0] > 2.2 * (photo[102, 350, 0] - photo[90, 350, 0])
    # Two rides in either way, both nearer to the wrong side than their receivers are exact.
    ride = lambda i, name, off: [{"place": road.at(i, v, off)[:2].tolist(), "ride": name, "day": f"2026-01-01T10:00:{n:02d}", "key": f"{name}{n}", "round": True} for n, v in enumerate(road.parts[i]["from"] + np.arange(200, 1000, 100))]
    rows = ride(0, "there", -9.0) + ride(1, "back", -9.0)
    for i, name in enumerate(("there", "back")):
        got = desk.taken(road, rows, i)
        assert len(got) == 8 and {g["ride"] for g, _ in got} == {name} and np.abs(np.array([m for _, m in got]) - road.parts[i]["from"] - np.arange(200, 1000, 100)).max() < 1, "a ride belongs to the side whose metres grow with its time"
    row = f"stretch = 1\nwhat = \"guard_rail\"\nline = {json.dumps([[100.0, 9.0], [600.0, 9.0], [900.0, 11.0]])}\n\n"
    assert json.loads(desk.clipped(row, road, 0, 650.0, 1300.0).split("line = ")[1]) == [[650.0, 9.33], [900.0, 11.0]] and desk.clipped(row, road, 1, 2000.0, 2700.0) is None and desk.clipped(row, road, 0, 950.0, 1300.0) is None
    print("both ways: the side of a wide road that is not driven, and a reader's piece of either")


def laid():
    """What Blender gets: few points for a line a hand can move, and squares of ground without a gap."""
    road = made_road()
    p = road.parts[0]
    rows = np.c_[p["c"], p["up"], np.interp(p["m"], [600, 640], [8.0, 11.0])]
    i = lay.few(rows, (0.02, 0.008, 0.05))
    line = lay.spline(rows[i]).reshape(-1, 4)
    d, j = p["tree"].query(line[:, :2])
    side = np.abs(((line[:, :2] - p["c"][j]) * p["right"][j]).sum(1))
    assert len(i) < 110 and side.max() < 0.03, f"{len(i)} points, {side.max():.3f} m beside the road"

    y, x = np.mgrid[0:257, 0:193].astype(float)
    z = 5 * np.sin(x / 30) + np.where(y > 120, 3.0, 0) + 0.02 * y
    line = lambda q: np.abs(q[:, 0] - 1090) - 8
    g = lay.ground_mesh(z, np.array([1000.0, 2000]), line, lambda q: q[:, 1] < 2100)
    v, count = g["points"], g["count"]
    face = np.repeat(np.arange(len(count)), count)
    first = np.r_[0, np.cumsum(count)[:-1]]
    a, b = g["corners"], g["corners"][np.where(np.arange(len(face)) + 1 < (first + count)[face], np.arange(len(face)) + 1, first[face])]
    area = np.bincount(face, v[a, 0] * v[b, 1] - v[b, 0] * v[a, 1]) / 2
    assert (area > 0).all() and abs(area.sum() - 192 * 256) < 1e-6, "round to the left, and all of it once"
    there = set(zip(a.tolist(), b.tolist()))
    alone = np.array([e for e in there if e[::-1] not in there]).ravel()
    rim = (v[alone, 0] == 1000) | (v[alone, 0] == 1192) | (v[alone, 1] == 2000) | (v[alone, 1] == 2256)
    assert len(there) == len(a) and rim.all(), "no gap where small squares meet large ones"
    assert np.abs(v[:, 2] - z[(v[:, 1] - 2000).astype(int), (v[:, 0] - 1000).astype(int)]).max() < 1e-9 and 0.3 < g["mine"].mean() < 0.45
    assert len(count) < 0.4 * 192 * 256 and (area[np.abs(g["middle"][:, 0] - 1090) < 8] == 1).all(), "small ones at the road, large ones where nothing is"

    strokes_ = [{"wide": 0.4, "kind": "whole", "line": [[0, 1], [1300, 1]], "strokes": [[-20, 100]]}, {"wide": 0.4, "kind": [6, 18], "line": [[0, 2], [1300, 2]], "strokes": [[10, 16]]}, {"wide": 0.5, "said": True, "colour": "seam", "kind": "whole", "line": [[0, 3], [1300, 3]], "strokes": [[10, 16]]}]
    whole, dash, said = lay.painted(road, {"stretches": [{"paint": strokes_}]}, {"whole_m": 0.3, "broken_m": 0.15})
    assert [set(q[1]) for q in (whole, dash, said)] == [{0.3}, {0.15}, {0.5}] and said[2] == "seam" and np.allclose(whole[0][0], road.at(0, 0.0, 1.0)), "widths by the rule, a reader's own stay, and nothing beyond the tile's end"
    # An arrow, as long as it was read, with its tip ahead and its head beside the shaft on the side it leads to; and none that sticks out over the tile's end.
    arrows = lay.painted(road, {"stretches": [{"paint": []}], "arrows": [{"stretch": 1, "at": [600, 3.5], "ahead": "right", "long_m": 7.0}, {"stretch": 1, "at": [1299, 3.5]}]}, {})
    metre, off = road.of(0, np.concatenate([q[0][:, :2] for q in arrows]))
    assert len(arrows) == 2 and abs(np.ptp(metre) - 7) < 0.1 and arrows[1][1][-1] < 0.05 < arrows[1][1][0] and abs(metre[-1] - 603.5) < 0.1 and off[-1] - off[0] > 0.3 and abs(off.mean() - 3.5) < 0.3
    # A patch lies on the ground as if painted there: no piece of it goes across a fold, neither that of a square nor that of a strip beside the road.
    patch, strip, hole = shapely.box(1080.3, 2010.2, 1096.6, 2041.7), shapely.box(1085.4, 2000, 1086.8, 2256), shapely.box(1088.5, 2020.5, 1090.5, 2024.5)
    under, top = lay.sheets(g, [patch, hole], [strip])
    for (q, n, many), want in (under, patch.area - hole.area), (top, hole.area):
        some = shapely.polygons(shapely.linearrings(q[n], indices=np.repeat(np.arange(len(many)), many)))
        assert abs(shapely.area(some).sum() - want) < 0.01
        lo, hi = shapely.bounds(some)[:, :2], shapely.bounds(some)[:, 2:]
        assert ((hi[:, 0] <= 1085.401) | (lo[:, 0] >= 1085.399)).all(), "cut along the strip's edge"
        fine = np.abs((lo[:, 0] + hi[:, 0]) / 2 - 1090) < 8
        assert (hi[fine] - lo[fine] < 1.001).all() and (np.abs(shapely.area(some[fine])) < 0.501).all(), "never more than half a square"

    assert [lay.worded({"what": n} | w, ["speed_sign"]) for n, w in (("speed_sign", {"words": ["60"]}), ("speed_sign", {}), ("board", {"words": ["60"]}))] == ["speed_sign_60", "speed_sign", "board"]
    asphalt = shapely.box(-5, 0, 5, 1000)
    for turn_, want in ((0.2, "away"), (-0.2, "road")):  # a table that goes out from the road to the east, a little askew, and always looks south
        for flip in (1, -1):
            line = np.array([[30, 500], [30 + 50 * np.cos(turn_), 500 + 50 * np.sin(turn_)]])[::flip]
            assert lay.looks_to(line, asphalt, 180) == want != lay.looks_to(line, asphalt, 0), (turn_, flip)
    # A corner of the box that nobody fetched gets the world's heights, which lie five metres higher here, and no step at its rim.
    with tempfile.TemporaryDirectory() as some:
        b, a = np.mgrid[0:60, 0:60] * 50.0 + 25
        hill = lambda x, y: 400 + 0.02 * x + 6 * np.sin(y / 300)
        np.savez(Path(some) / "far.npz", z=hill(a, 3000 - b).astype("f4") + 5, kind=np.zeros((60, 60), "u1"), box=np.array([0.0, 0, 3000, 3000]), cell=50.0)
        y, x = np.mgrid[1000:1801, 500:1501].astype(float)
        whole = hill(x, y)
        holed = np.where((x > 1100) & (y > 1300), np.nan, whole)
        full = far.filled(types.SimpleNamespace(store=Path(some)), holed, np.array([500.0, 1000]))
        assert (full == whole)[np.isfinite(holed)].all() and np.isfinite(full).all() and np.abs(np.diff(full, axis=0)).max() < 0.2 and np.abs(np.diff(full, axis=1)).max() < 0.2
        assert np.abs(full - whole)[310:330].max() < 0.5 < np.abs(full - whole)[-1, -1] < 5, "it meets the survey, and goes over to the world's farther in"

    # What a field carries, and what a small street is made of, by the photo.
    turn = lambda a: np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    field = shapely.Polygon(np.array([[0, 0], [200, 0], [200, 80], [0, 80]]) @ turn(0.5) + 300)
    rule = {"hop": {"model": "frame", "each_m": [10, 20], "bare": True}}
    stands_ = lay.crops([("hop", field), ("meadow", field)], rule, shapely.Point(0, 0).buffer(1), lambda p: 0.1)
    at = (np.array([q["at"] for q in stands_]) - 300) @ turn(0.5).T
    assert 60 <= len(at) <= 80 and len(np.unique((at[:, 1]).round(2))) == 4 and np.allclose(np.diff(np.sort(at[np.abs(at[:, 1] - at[0, 1]) < 0.1, 0])), 10), "rows along the long side"
    assert not lay.crops([("hop", field)], rule, shapely.Point(0, 0).buffer(1), lambda p: 0.9), "the photo shows it green: another crop by now"
    box = [0.0, 0.0, 400.0, 400.0]
    picture = np.zeros((1000, 1000, 3), "u1") + np.array([60, 90, 70], "u1")
    picture[480:520] = (200, 195, 180)
    look = lambda q: picture[np.clip(((400 - q[:, 1]) / lay.DOT).astype(int), 0, 999), np.clip((q[:, 0] / lay.DOT).astype(int), 0, 999)]
    seen = lambda y, of, woods=shapely.Point(-9, -9).buffer(1): lay.as_seen(np.array([[10.0, y], [300.0, y]]), of, look, np.ones((1000, 1000), bool), box, woods)
    assert (seen(200, "road"), seen(200, "gravel"), seen(100, "road"), seen(100, "gravel"), seen(100, "gravel", shapely.box(0, 0, 400, 150))) == ("road_pale", "gravel", "road", None, "gravel")
    wall, house, paved = [[0, 0], [60, 0]], [[0, 20, 5], [10, 20, 5], [10, 30, 5], [0, 30, 5]], shapely.box(0, -20, 60, -10)
    assert lay.a_house(house, [wall], paved) and not lay.a_house([[0, -0.4, 5], [60, -0.4, 5], [60, 0.4, 5], [0, 0.4, 5]], [wall], paved) and not lay.a_house([[0, -21, 5], [9, -21, 5], [9, -9, 5], [0, -9, 5]], [wall], paved), "a wall and a bridge are no houses"
    # A rail: into the ground at its end, on plates over a bridge, and nothing of that where only the tile ends.
    w = {"what": "guard_rail", "line": [[-30, 9.0], [200, 9.0]], "ends": ["down", "down"], "faces": "road"}
    one, over_, two = lay.rail(road, 0, w, np.arange(0, 201, 10.0), [np.array([120, 150.0])])
    assert [(q["from"], q["to"], q.get("on")) for q in (one, over_, two)] == [(0, 120, None), (120, 150, "bridge"), (150, 200, None)] and one["line"][-1] == over_["line"][0]
    assert one["lift"][0] == 0 and two["lift"][-1] == -0.75 and two["lift"][-2] == round(-0.75 * 2 / 12, 3) and sum(v < 0 for v in two["lift"]) == 2, (one["lift"], two["lift"])
    low, = lay.rail(road, 0, w | {"what": "fence", "ends": ["on", "on"]}, np.arange(0, 201, 10.0), [np.array([120, 150.0])])
    assert "lift" not in low and len(low["line"]) == 21
    laid_trees()
    print(f"laid: a road of {len(p['m'])} m on {len(i)} points, ground of {len(count)} squares without a gap")


def laid_trees():
    """What has become of the laser's trees by the day of the photographs, what are no trees at all, and what one sees under them and behind them."""
    rng = np.random.default_rng(5)
    rows = np.array([[0, 0, h, 1.0, 0] for h in (0.8, 3.0, 6.5, 14.0)])
    got = lay.grown(rows, 1.0)
    assert np.allclose(got[:, 2], [0.8, 4.0, 7.0, 14.0]) and rows[1, 2] == 3.0 and got[1, 3] > 1 == got[3, 3], "a thicket grows, a tree and what is mown do not"
    field = shapely.box(0, 0, 100, 100)
    rows = np.array([[50, 50, 7.0, 1.5, 0], [50, 50, 7.0, 4.0, 0], [50, 50, 14.0, 1.5, 0], [300, 50, 7.0, 1.5, 0], [50, 50, 7.0, 1.5, -1]])
    assert lay.frames(rows, [("hop", field), ("meadow", shapely.box(200, 0, 400, 100))], {"hop": {}}).tolist() == [True, False, False, False, False], "poles of a frame are no trees"
    assert not lay.frames(rows, [("meadow", field)], {"hop": {}}).any()
    # Forty metres of closed wood in a meadow, one tree by itself, and a thicket.
    box = [0.0, 0.0, 200.0, 200.0]
    side = round(200 / lay.DOT)
    green = np.full((side, side, 3), (90, 120, 60), "u1")
    stand = np.stack(np.meshgrid(np.arange(20, 60, 5.0), np.arange(20, 60, 5.0)), -1).reshape(-1, 2)
    trees = np.concatenate([np.c_[stand, np.full(len(stand), 18.0)], [[150, 150, 18]], np.c_[stand + 100, np.full(len(stand), 3.0)]])
    floor = lay.floor_of_woods(green, trees, box)
    at = lambda e, n: floor[int((200 - n) / lay.DOT), int(e / lay.DOT)].astype(int)
    assert at(40, 40)[0] > at(40, 40)[1] and all((at(*q) == (90, 120, 60)).all() for q in ((150, 152), (120, 40), (140, 125))), "litter under the wood and nowhere else"
    # A wood of the map that the laser did not reach: a wall near the road, thinner behind, nothing where the laser saw a clearing.
    road = made_road()
    c = road.parts[0]["c"][600]
    near, beyond = shapely.box(c[0] - 60, c[1] + 60, c[0] + 60, c[1] + 160), shapely.box(c[0] - 60, c[1] - 1200, c[0] + 60, c[1] - 1100)
    known = [[c[0], c[1] + 62, 21.0 + rng.normal(0, 1), 3.0, 0] for _ in range(30)]
    clear = shapely.box(c[0] - 60, c[1] + 60, c[0] - 20, c[1] + 160)
    seen = lambda q: shapely.contains_xy(clear, q)
    got = lay.wood(road, {"trees": known}, [("forest", near), ("forest", beyond), ("meadow", clear)], [], seen)[len(known) :]
    in_ = lambda shape: shapely.contains_xy(shape, got[:, :2])
    rim = shapely.box(c[0] - 20, c[1] + 60, c[0] + 60, c[1] + 82)
    deep = shapely.box(c[0], c[1] + 100, c[0] + 30, c[1] + 130)
    dense = lambda shape: in_(shape).sum() / shape.area
    assert not in_(clear).any() and dense(rim) > 1 / 25 and dense(rim) > 1.5 * dense(deep) > 0 and dense(beyond) < 0.6 * dense(rim), (dense(rim), dense(deep), dense(beyond))
    assert 19 < np.median(got[in_(near), 2]) < 24, "as high as those that were measured at its side"
    # Woods on the hills afar get an uneven roof whose rim stays where it was.
    y, x = np.mgrid[0:5, 0:5] * 100.0
    p = np.c_[x.ravel(), y.ravel(), 0.05 * x.ravel()]
    j, i = (q.ravel() for q in np.mgrid[:4, :4])
    faces = np.stack([j * 5 + i, j * 5 + i + 1, j * 5 + i + 6, j * 5 + i + 5], 1)
    kind = next(k for k, n in far.KINDS.items() if n == "forest")
    kinds = np.where((i >= 1) & (i <= 2) & (j >= 1) & (j <= 2), kind, next(k for k, n in far.KINDS.items() if n != "forest"))
    land = far.crowns({"points": p, "faces": faces, "kind": kinds, "off": np.full(len(p), 900.0)})
    q, f = land["points"], land["faces"]
    up = q[:, 2] - 0.05 * q[:, 0]
    roof = np.unique(f[land["kind"] == kind])
    rim = (np.isin(q[roof, 0].round(3), (100, 300)) & (q[roof, 1] >= 100) & (q[roof, 1] <= 300)) | (np.isin(q[roof, 1].round(3), (100, 300)) & (q[roof, 0] >= 100) & (q[roof, 0] <= 300))
    assert len(f) == 12 + 4 * 16 and np.abs(up[roof][rim]).max() < 1e-9 and 4 < up[roof][~rim].mean() < 10 and up[roof][~rim].std() > 1.5
    assert np.abs(up[np.unique(f[land["kind"] != kind])]).max() < 1e-9, "the fields stay as they are"


def crossed():
    """A road that passes over another does not lie beside it, and the ground beside a bridge's end keeps its own height."""
    m = np.arange(0, 100, 2.0)
    rim = np.c_[m, 0 * m, 0 * m]
    over, next_ = np.c_[0 * m + 50, m - 50, 0 * m + 7.0], np.c_[m, 0 * m + 3, 0 * m + 0.6]
    far, high = lay.beside(rim, [over])
    assert far.min() > 100 and (high == 0).all()
    far, high = lay.beside(rim, [over, next_])
    assert np.allclose(far, 3) and np.allclose(high, 0.6)
    road = made_road()
    st = {"left": [[0, -5.0], [1300, -5.0]], "right": [[0, 5.0], [1300, 5.0]]}
    m, off = (q.ravel() for q in np.meshgrid(np.arange(400, 700, 1.0), np.arange(-20, 21, 1.0)))
    ground = road.at(0, m, off).astype(float)
    ground[(m > 470) & (np.abs(off) > 5), 2] -= 6  # the bank ends thirty metres before the bridge
    kept = lay.beside_the_ends(road, [{"stretch": 1, "from": 500.0, "to": 520.0, "caps": [1.0, 1.0]}], [st], ground, shapely.Polygon())
    free = lambda m, off: shapely.contains_xy(kept[0], *road.at(0, np.array([float(m)]), np.array([float(off)]))[0, :2])
    assert free(490, 8) and free(475, -8) and free(530, 8) and not free(460, 8) and not free(490, 5.5) and not free(510, 8)



def passed_over():
    """Every crossing is found by the map or by the laser, told once, and open until somebody has written it down."""
    road = made_road()
    across = lambda m, long=60: road.at(0, np.full(2, float(m)), np.array([-long, long], float))[:, :2]
    rim = lambda m: road.at(0, m, 0 * m)[:, :2]
    own = lambda a, b, **tags: ({"highway": "motorway"} | tags, rim(np.arange(a, b + 1.0, 5)))
    ways = [own(-40, 300), own(300, 340, bridge="yes", layer="1"), own(340, 800), own(800, 900, tunnel="yes"), own(900, 1340), ({"waterway": "stream"}, across(320)), ({"highway": "track", "tunnel": "yes"}, across(500)),
            ({"waterway": "ditch", "tunnel": "culvert"}, across(600)), ({"highway": "residential", "bridge": "yes", "layer": "1"}, across(700)), ({"highway": "service"}, road.at(0, np.array([1000.0, 1000]), np.array([0.0, 40]))[:, :2])]

    def here(q):
        m, off = road.of(0, np.asarray(q, float))
        z = 100 + 0.02 * m - 0.025 * off
        z = np.where((m > 305) & (m < 335), z - 6, z)  # the valley under its bridge
        z = np.where((m > 800) & (m < 900), z + 9, z)  # the hill over its tunnel
        return np.where((np.abs(m - 1100) < 4) & (np.abs(off) > 9), z - 3, z)  # a way below that no map knows

    deck = road.at(0, np.full(20, 702.0), np.linspace(-40, 40, 20))
    deck[:, 2] = 100 + 0.02 * 702 + 6.5
    rows = crossings.find(road, ways, here, [{"line": deck.tolist(), "wide": 8.0}])
    kinds = [(r["is"], r["small"]) for r in rows]
    assert kinds == [("bridge", False), ("below", False), ("below", True), ("over", False), ("tunnel", False), ("below", False)], rows
    bridge, track, _, over_, tunnel, hidden = rows
    assert abs(bridge["from"] - 306) < 2 and abs(bridge["to"] - 334) < 2 and "stream" in bridge["below"][0], "its ends are the laser's, not the map's"
    assert abs(over_["from"] - 698) < 1.5 and "6.5" in over_["laser"][0] and over_["map"] and abs(track["from"] - 500) < 2
    assert abs(tunnel["from"] - 801) < 3 and not hidden["map"] and abs(hidden["from"] - 1097) < 5
    text = crossings.told(rows, [("bridge", 1, 305.0, 335.0), ("nothing", 1, 495.0, 505.0), ("over", 1, 702.0, 702.0)])
    assert [t.split()[0] for t in text] == ["ok", "ok", "small", "ok", "?", "?"]
    # A lap in the shape of an eight goes over itself once, and is told at both metres.
    t = np.linspace(0, 2 * np.pi, 4001)[:-1]
    c = built_even(np.stack([500 * np.sin(t), 260 * np.sin(2 * t)], 1))
    n = len(c)
    ahead = np.gradient(c, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    up = 50 + 7 * np.exp(-(((np.arange(n) - n / 2) / 120) ** 2))
    lap = crossings.Lap(c, np.stack([ahead[:, 1], -ahead[:, 0]], 1), np.full(n, 6.0), np.full(n, 6.0), up, np.zeros(n))
    rows = crossings.find(lap, [], lambda q: np.full(np.shape(q)[:-1], 50.0))
    itself = [r for r in rows if r["itself"]]
    assert sorted(r["is"] for r in itself) == ["bridge", "over"] and abs(next((r["from"] + r["to"]) / 2 for r in itself if r["is"] == "bridge") - n / 2) < 25, rows


def by_itself():
    """What map and laser both say is written down without anybody, the same each time; what only one of them says is only proposed, and what somebody wrote counts more."""
    road = made_road()
    m, off = (q.ravel() for q in np.meshgrid(np.arange(0, 1300, 0.5), np.arange(-30, 30.5, 0.5)))
    valley = lambda m: ((m > 300) & (m < 330)) | ((m > 1000) & (m < 1020))  # two bridges, of which the map knows the first
    level = lambda m, off: 100 + 0.02 * m - 0.025 * off

    def here(q):
        m, off = road.of(0, np.asarray(q, float))
        return level(m, off) + np.where(np.abs(m - 700) < 12, np.clip(np.abs(off) - 15, 0, 6), 0)  # banks to both sides below the street

    left, right = (float(road.parts[0][n][0]) for n in ("paved_left", "paved_right"))
    deck = (off > left - 1.6) & (off < right + 1.6)
    q = road.at(0, m, off)[:, :2]
    points = {"x": q[:, 0], "y": q[:, 1], "z": level(m, off) - np.where(valley(m) & ~deck, 5, 0), "kind": np.where(valley(m) & deck, 1, 2)}
    post = road.at(0, np.full(12, 700.0), np.full(12, right + 2))
    points = {k: np.r_[v, w] for (k, v), w in zip(points.items(), (post[:, 0], post[:, 1], level(700, 9) + np.linspace(1.2, 3.8, 12), np.full(12, 1)))}
    over_ = road.at(0, np.full(20, 700.0), np.linspace(-40, 40, 20))
    over_[:, 2] = level(700, 0) + 6.5
    decks = [{"line": over_.tolist(), "wide": 8.0}]
    line = lambda a, b, **tags: ({"highway": "motorway"} | tags, road.at(0, np.arange(a, b + 1.0, 5), 0)[:, :2])
    ways = [line(-40, 295), line(295, 340, bridge="yes"), line(340, 1340), ({"highway": "residential", "bridge": "yes"}, over_[:, :2])]
    rows = crossings.find(road, ways, here, decks, points)
    with tempfile.TemporaryDirectory(prefix="circuit-itself.") as t:
        way = types.SimpleNamespace(file=Path(t) / "road.way.toml", id="road", closed=False)
        file = stock.itself_file(way, "t01")
        assert file.name == "t01.crossings.toml"
        crossings.told(rows, [])
        made = measured.written(file, rows, road, decks, points, here)
        first = file.read_text()
        assert [(r["is"], sure) for r, _, sure in made] == [("bridge", True), ("over", True), ("bridge", False)], made
        measured.written(file, rows, road, decks, points, here)
        assert file.read_text() == first
        stock.hand_file(way, "t01").write_text("# nothing yet")
        got = stock.read(way, road, "t01")
        (own,), (street,) = got["bridge"], got["over"]
        assert abs(own["along"][0] - 300) < 1.5 and abs(own["along"][1] - 330) < 1.5 and np.abs(np.array(own["caps"]) - 1.5).max() < 0.6, own
        assert abs(street["at"][0] - 700) < 0.3 and np.abs(np.abs(street["opening"]) - 15.7).max() < 0.8 and len(street["piers"]) == 1 and abs(street["piers"][0] - right - 2) < 0.2, street
        # An entry of one's own for the same place counts instead, and so does the word that there is nothing.
        stock.hand_file(way, "t01").write_text('[[bridge]]\nalong = [305, 326]\n[[nothing]]\nalong = [695, 705]\nwhy = "a gantry"\n')
        got = stock.read(way, road, "t01")
        assert [q["along"] for q in got["bridge"]] == [[305, 326]] and not got["over"], got
        assert file.read_text() == first and "over" not in stock.read(way, road, "t01", itself=False)
        # Once all is written down by hand, or gone, there is no such file any more.
        measured.written(file, [r for r in rows if r["from"] > 900], road, decks, points, here)
        assert not file.exists()
    assert "along = [9.0, 3.0]" in measured.text("bridge", {"along": [1009.0, 1003.0]}, 1, 1000) and "at = [5.0, 0.0]" in measured.text("over", {"at": [1005.0, 0.0]}, 1, 1000), "a closed way's metres begin anew"


def carried_():
    """How a bridge is made follows from what is known of it: its open stretches, its height, what goes through below, how the bank lies behind its ends."""
    small, wide_, far = spans.made({}, 12.0, 14.0, []), spans.made({}, 12.0, 60.0, [30.0]), spans.made({}, 12.0, 300.0, list(range(45, 300, 45)))
    assert [q["deck"] for q in (small, wide_, far)] == ["slab", "beams", "box"] and small["deep"] < wide_["deep"] < far["deep"] and wide_["beams"] > 3 and far["reach"] > small["reach"]
    assert spans.made({}, 12.0, 60.0, [30.0], 5.9)["deep"] <= 1.2 + 1e-6, "a road below keeps its room"
    assert spans.made({"deck": "slab", "deep_m": 0.9}, 12.0, 60.0, [], 5.9)["deep"] == 0.9, "who saw it is right"
    assert "deck" in refused(spans.made, {"deck": "wood"}, 12.0, 60.0, [])
    assert abs(spans.skewed(0.0, 90.0)) < 1e-9 and abs(spans.skewed(0.0, 45.0) - 1) < 1e-6 and spans.skewed(0.0, 5.0) == 0
    rows = spans.posts([0.0, 0.0, 10.0], 0.0, 12.0, wide_, {}, 6.5)
    beam, columns = rows[0], rows[1:]
    assert beam[7] is not None and len(columns) >= 2 and all(q[6] == 1 and q[7] is None and abs(q[1]) < 1e-6 for q in columns) and abs(sum(q[0] for q in columns)) < 1e-6, "a row of columns square to the deck, a beam on them"
    assert all(q[2] <= 10 - wide_["deep"] for q in rows)
    turned = spans.posts([0.0, 0.0, 10.0], 0.0, 12.0, small, {"stands_on": "columns", "columns": 3}, 6.5, across=45.0)
    assert len(turned) == 3 and all(abs(q[0] - q[1]) < 1e-6 for q in turned), "in line with the road below"
    assert len(spans.posts([0, 0, 40.0], 0.0, 12.0, far, {}, 30.0)) == 1 and spans.posts([0, 0, 40.0], 0.0, 12.0, far, {}, 30.0)[0][6] == 0, "a high one stands on piers"
    # The deck ends at a wall, the bank comes up to it nine metres behind; or a valley goes on.
    line = np.array([[0.0, y, 7.0] for y in np.arange(0, 21.0, 2)])
    ramp = lambda q: np.clip((np.asarray(q)[:, 1] - 22) * 1.0, 0, 7.0)
    got = spans.bank(line, 8.0, ramp, -1)
    assert 8 < got[-1][1] - 20 < 11 and abs(got[-1][2] - 7) < 0.1
    assert spans.bank(line, 8.0, lambda q: np.zeros(len(q)), -1) is False and spans.bank(line, 8.0, lambda q: np.full(len(q), 6.9), -1) is None
    street = spans.goes_on(got, ramp)
    assert abs(street[-1][2] - 7.0) < 0.05 and np.abs(np.diff(street[:, 2])).max() < 0.6
    # A river goes through below it, askew, and the survey has filled the hole up to the road.
    road = made_road()
    paved = road.at(0, np.arange(300, 501.0)[:, None], np.array([[-6.2, 8.0]])).reshape(-1, 3)
    corner = np.floor(paved[:, :2].min(0)) - 70
    far = np.ceil(paved[:, :2].max(0) - corner).astype(int) + 70
    g = np.stack(np.meshgrid(np.arange(far[0]), np.arange(far[1])), -1).reshape(-1, 2) + corner
    m, off = road.of(0, g)
    up = road.at(0, m, 0.0)[:, 2]
    river = np.abs(m - 400 - 0.6 * off) < 10
    true = up - np.where(river, 6.0, np.clip((np.abs(off) - 9) / 2, 0, 3))
    deck = (np.abs(m - 400) < 16) & (off > -7.5) & (off < 9.5)
    filled = np.where(deck, up, true).reshape(far[::-1])
    st = {"stretches": [{"left": [[-40, -6.2], [1341, -6.2]], "right": [[-40, 8.0], [1341, 8.0]]}], "bridges": [{"stretch": 1, "along": [384, 416]}]}
    low, hole = lay.below_decks(road, st, filled, corner, np.c_[g, np.where(deck, up, 1e3)][deck])
    middle = river & deck & (np.abs(m - 400 - 0.6 * off) < 7) & (np.abs(m - 400) < 10)
    assert np.abs(low.ravel() - true)[middle].max() < 0.7 and (low <= filled).all() and (low == filled).ravel()[~deck & (shapely.distance(hole, shapely.points(g)) > 3)].all(), "it goes on below as it is on both sides"
    # Water lies level, below a bridge too; through a bank that nothing bridges it goes in a pipe.
    path = lambda a: road.at(0, 400 + a + 0.6 * np.arange(-40, 41.0), np.arange(-40, 41.0))[:, :2]
    water = shapely.buffer(shapely.LineString(path(0.0)), 6.0)
    flat, there = lay.level_water(low, corner, water, hole)
    v = flat.ravel()[shapely.contains_xy(shapely.buffer(shapely.LineString(path(0.0)), 4.0), g) & (np.abs(off) < 30)]
    assert np.ptp(v) < 2.0 and there.area > 0.99 * water.area
    dam = np.where(river & (np.abs(off) < 5), up, true).reshape(far[::-1])
    _, there = lay.level_water(dam, corner, water, shapely.Polygon())
    assert not there.contains(shapely.Point(road.at(0, 400.0, 0.0)[:2])) and 0.6 * water.area < there.area < 0.95 * water.area
    trees = np.array([[0.0, 10, 15, 3], [0.0, 10, 3, 1], [30.0, 10, 15, 3]])
    deck = [(shapely.box(-4, 0, 4, 20), line - [0, 0, 1.0])]
    assert lay.under_decks(trees, deck, lambda q: np.zeros(len(q))).tolist() == [True, False, False], "nothing grows through a deck, but a bush may stand below it"


def bored():
    """A tunnel: what it is made of, where the laser shows its mouths, how the ground is cut open, and what goes through it and what goes over it."""
    box_, vault = tunnel.made({}, 8.0, 40.0, 6.2), tunnel.made({}, 8.0, 900.0, 60.0)
    assert box_["shape"] == "box" and box_["high"] + box_["thick"] < 6.2 and box_["rise"] == 0 and vault["shape"] == "vault" and vault["rise"] + vault["wall"] == vault["high"] and vault["lights"] > 0 == box_["lights"]
    assert tunnel.made({"high_m": 4.4, "open": "left"}, 8.0, 40.0)["high"] == 4.4 and "round" in refused(tunnel.made, {"shape": "round"}, 8.0, 40.0) and "askew" in refused(tunnel.made, {"turn": 80}, 8.0, 40.0)
    road = made_road()
    rims = lambda m: (np.full(np.shape(m), -4.0), np.full(np.shape(m), 4.0))
    slant = 1.0  # its mouths lie a metre further on for each metre to the right
    rng = np.random.default_rng(3)
    m, off = rng.uniform(530, 680, 90000), rng.uniform(-20, 20, 90000)
    lid = (m - slant * off > 590) & (m - slant * off < 620)
    q = road.at(0, m, off)
    hill = np.abs(off) > 5
    points = {"x": q[:, 0], "y": q[:, 1], "z": q[:, 2] + np.where(lid | hill, 6.2, 0.0) + rng.normal(0, 0.02, len(m)), "kind": np.where(lid, 255, 2).astype("u1")}
    got = tunnel.seen(road, 0, 585.0, 630.0, points, (-3.0, 3.0))
    assert np.abs(np.subtract(got["along"], [590, 620])).max() < 1.5 and np.abs(np.add(got["turn"], 45)).max() < 8 and abs(got["lid"] - 6.2) < 0.1, got
    assert tunnel.seen(road, 0, 640.0, 660.0, points, (-3.0, 3.0)) is None, "there one sees the road"
    # Its place on the ground; what the survey took for a bridge is ground over it.
    how = tunnel.made({"turn": -45}, 8.0, 30.0, 6.2)
    tube = tunnel.Tube(road, 0, 590.0, 620.0, rims, how)
    a, b, c, d = tube.outline().bounds
    corner = np.floor([a - 40, b - 40])
    x, y = np.arange(corner[0], c + 40), np.arange(corner[1], d + 40)
    grid = np.stack(np.meshgrid(x, y), -1)
    metre, side = (v.reshape(grid.shape[:2]) for v in road.of(0, grid.reshape(-1, 2)))
    surface = road.at(0, metre, np.clip(side, -4, 4))[..., 2]
    z = surface + np.where(np.abs(side) > 6, 6.2, 0.0)  # beside the road the hill, on it nothing: the survey has a hole under the lid
    over_it = tunnel.built_over(points, tube)
    up = over_it(grid[lay.raster_near(tube.outline(0.0), z, corner)])
    assert np.isfinite(up).all()
    z[lay.raster_near(tube.outline(tunnel.BESIDE), z, corner)] = np.fmax(z, over_it(grid.reshape(-1, 2)).reshape(z.shape))[lay.raster_near(tube.outline(tunnel.BESIDE), z, corner)]
    level = lambda p: lay.between(z, corner, p)
    # Squares of two metres.
    ny, nx = (np.array(z.shape) - 1) // 2
    j, i = (v.ravel() for v in np.mgrid[:ny, :nx])
    at = lambda j, i: j * (nx + 1) + i
    spots = np.stack(np.meshgrid(corner[0] + 2.0 * np.arange(nx + 1), corner[1] + 2.0 * np.arange(ny + 1)), -1).reshape(-1, 2)
    land = {"points": np.c_[spots, level(spots)], "corners": np.stack([at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)], 1).ravel(), "count": np.full(len(j), 4), "mine": np.ones(len(j), bool), "middle": spots[at(j, i)] + 1}
    cut, of = tunnel.cut(land, [(tube.outline(), tunnel.laid(tube, level))], level)
    first = np.r_[0, np.cumsum(cut["count"])[:-1]]
    faces = [cut["points"][cut["corners"][s : s + n]] for s, n in zip(first, cut["count"])]
    flat = [shapely.Polygon(f[:, :2]) for f in faces]
    assert abs(sum(f.area for f in flat) - 4 * len(j)) < 0.5 and all(f.exterior.is_ccw for f in flat), "nothing is lost and nothing lies twice"
    shape = tube.outline()
    for f, p in zip(faces, flat):
        if shape.contains(p.centroid):
            assert (f[:, 2] > tube.lid(f[:, :2])[1] - 0.01).all(), "over the lid"
        elif abs(road.of(0, np.array([[p.centroid.x, p.centroid.y]]))[1][0]) < 3:
            assert np.ptp(f[:, 2]) < 4.5 or p.distance(shape) < 0.01
    # Between the walls the way to the mouth is free, whatever the survey made up there.
    heap = z + 5.0 * (np.abs(side) < 5)
    clear, before = tunnel.before(tube, heap, corner)
    p = tube.place(1.0, np.array([-3.0, 0, 3]), 2.0)
    assert (lay.nearest(clear, corner, p[:, :2]) - p[:, 2] < 0.3).all() and len(before) == 2 and (tube.inside(np.array([605.0, 605, 580, 612]), np.array([0.0, 12, 0, 5 - 0.2]))).tolist() == [True, False, False, True]
    ends = tunnel.mouths(tube, level, (True, False))
    assert ends[1] is None and how["high"] + how["thick"] < ends[0]["top"] < 8 and ends[0]["wing"] > how["thick"]
    # A path beside the road goes in, a lane crosses over it, and each stays what it is.
    path, lane = road.at(0, np.arange(560, 660, 4.0), 4.5)[:, :2], road.at(0, np.full(2, 605.0), np.array([-60.0, 60]))[:, :2]
    parts = tunnel.stays_out((path, "path"), [tube])
    assert len(parts) == 2 and all(len(q) == 2 and q[1] == "path" for q in parts) and len(tunnel.stays_out((lane, "lane"), [tube])) == 1
    # Paving along the road goes in as well and leaves nothing on the hill beside the walls; a yard up there keeps all that is not in the tube.
    area = lambda a, b, lo, hi: shapely.Polygon(road.at(0, np.r_[np.arange(a, b + 1, 4.0), np.arange(a, b + 1, 4.0)[::-1]], np.repeat([lo, hi], len(np.arange(a, b + 1, 4.0))))[:, :2])
    paving, yard = area(560, 660, 4.0, how["room"][1] + 4 + how["thick"] + 2), area(600, 612, 0.0, 30.0)
    middle = shapely.Point(road.at(0, np.array([605.0 + slant * 8]), np.array([8.0]))[0, :2]).buffer(6)
    left, kept = tunnel.below(paving, [tube]), tunnel.below(yard, [tube])
    assert len(shapely.get_parts(left)) == 2 and not left.intersects(middle) and left.area > 0.5 * paving.area
    assert abs(kept.area - shapely.difference(yard, shapely.buffer(tube.outline(), 0.25)).area) < 1e-6 and kept.area > 0.5 * yard.area
    # Paint: whole and broken lines go through, one that ends before the mouth does not.
    paint = [{"wide": 0.12, "kind": "whole", "line": [[500, -3.5], [588, -3.5], [625, -3.4], [700, -3.4]], "strokes": [[500, 588], [600, 603], [624, 700]]},
             {"wide": 0.12, "kind": [4.0, 12.0], "line": [[500, 0.0], [700, 0.0]], "strokes": [[s, s + 4] for s in np.arange(500, 700, 12.0) if not 586 < s < 621]}, {"wide": 0.12, "kind": "whole", "line": [[500, 2.0], [580, 2.0]], "strokes": [[500, 580]]}]
    got = tunnel.carried(paint, 590.0, 620.0)
    fresh = got[3:]
    assert len(fresh) == 2 and next(p for p in fresh if p["kind"] == "whole")["strokes"] == [[588, 624]] and [600, 603] not in got[0]["strokes"]
    assert np.allclose(next(p for p in fresh if p["kind"] != "whole")["strokes"], [[596, 600], [608, 612], [620, 624]]), fresh
    # A handrail on the walk is a piece of its own in there, a step higher than the road.
    pieces_ = lay.rail(road, 0, {"what": "fence", "line": [[560, 4.6], [650, 4.6]]}, np.arange(560, 651, 10.0), [], [tube])
    assert [q.get("in", False) for q in pieces_] == [False, True, False] and abs(pieces_[1]["from"] - 594) < 1 and set(pieces_[1]["lift"]) == {0.15}


def built_even(c):
    """A closed line with a place every metre."""
    s = np.r_[0, np.cumsum(np.hypot(*(np.roll(c, -1, 0) - c).T))]
    at = np.linspace(0, s[-1], round(s[-1]), endpoint=False)
    return np.stack([np.interp(at, s, np.r_[c[:, k], c[0, k]]) for k in (0, 1)], 1)


def held(t):
    """A track is held to nothing that a Blender file does not ask for; a program with less room says so in a file, and names only what it knows."""
    free = limits.read(None)
    assert free["walls"] > 1e6 and free["width_m"][0] < 5 < 45 < free["width_m"][1] and free["wall_off_m"] < 0.5
    (t / "small.toml").write_text("walls = 3\n[town]\nroads = 2\n")
    small = limits.read(t / "small.toml")
    assert small["walls"] == 3 and small["areas"] == free["areas"] and small["town"]["roads"] == 2 and small["town"]["woods"] == free["town"]["woods"]
    (t / "odd.toml").write_text("wals = 3\n")
    assert "wals" in refused(limits.read, t / "odd.toml") and "nowhere.toml" in refused(limits.read, t / "nowhere.toml")
    assert "short" in limits.why_not(77, 23) and "tiles" in limits.why_not(30_000, 5000) and "tiles" in limits.why_not(20_000, 8000) and not limits.why_not(4000, 1500)


def main(names=()):
    """All parts, or those that are named."""
    parts = (read_off, corrected, listed, floors, walls_of_houses, ground, edges, asking, units, by_rows, kinds_of_points, hairpin, colours, sharpened, gates, cuts, followed, wound, stood, repeated, rails, both_ways, grew, crossed, passed_over, by_itself, carried_, bored, laid, tiles, held)
    with tempfile.TemporaryDirectory(prefix="circuit-parts.") as t:
        for part in parts:
            if not names or part.__name__ in names:
                part(*[Path(t)][: part.__code__.co_argcount])
    print("the small parts: all right")


if __name__ == "__main__":
    main(sys.argv[1:])
