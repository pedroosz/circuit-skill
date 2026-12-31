#!/usr/bin/env python3
"""Makes a small circuit up, flies over it with a pretended laser, and looks whether the tools find what was put there.
No internet, a minute; the Blender file only where there is a Blender 5:  python test.py"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import laspy
import numpy as np
import pyproj
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beside  # noqa: E402
import check  # noqa: E402
import fixes  # noqa: E402
import new  # noqa: E402
import raster  # noqa: E402
import road  # noqa: E402
import sources  # noqa: E402
import town  # noqa: E402
from beside import inside  # noqa: E402
from ground import Grid  # noqa: E402
from sources import Place  # noqa: E402

WHERE, CRS = [47.0, 8.0], "EPSG:2056"  # some field; a country's own coordinates, so that turning them is tested too
WIDE, HILL = 10.0, 9.0


def lap(n=4000):
    """A bean of about a kilometre, driven clockwise."""
    a = -np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 150 + 30 * np.cos(2 * a) + 12 * np.sin(3 * a)
    return np.stack([1.2 * r * np.cos(a), r * np.sin(a)], 1)


def ground(p):
    return 400 + HILL * np.sin(p[:, 0] / 90) + 0.02 * p[:, 1]


def survey(folder, colours=True):
    rng = np.random.default_rng(5)
    c = lap()
    half = np.array([1.2 * 200, 200]) + 60
    p = rng.uniform(-half, half, (int(4 * half.prod() * 7), 2))
    from scipy.spatial import cKDTree

    d = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    d /= np.hypot(*d.T)[:, None]
    right = np.stack([d[:, 1], -d[:, 0]], 1)
    far, k = cKDTree(c).query(p)
    p, k = p[far < 60], k[far < 60]
    side = ((p - c[k]) * right[k]).sum(1)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    s = along[k]
    z = ground(c[k]) * 0.5 + ground(p) * 0.5
    kind = np.full(len(p), 2)
    rgb = np.tile([[110.0, 135, 70]], (len(p), 1))
    light = np.full(len(p), 900.0)
    road = np.abs(side) < WIDE / 2
    rgb[road], light[road] = (92, 92, 96), 250
    line = (np.abs(np.abs(side) - WIDE / 2 + 0.1) < 0.1)
    rgb[line] = 225
    kerb = (side > WIDE / 2) & (side < WIDE / 2 + 1.2) & (s > 200) & (s < 300)
    rgb[kerb] = np.where((s[kerb] % 2 < 1)[:, None], (235, 235, 235), (200, 40, 40))
    run_off = (side < -WIDE / 2) & (side > -22) & (s > 400) & (s < 480)  # asphalt on the left
    rgb[run_off], light[run_off] = (100, 100, 103), 270
    wall = (np.abs(side - 14) < 0.35) & (s > 100) & (s < 260)
    z[wall] += rng.uniform(0.7, 1.1, wall.sum())
    # On the left one with two holes: in the first stand only thin posts, in the second nothing.
    wall = (np.abs(side + 12) < 0.5) & (((s > 690) & (s < 740)) | ((s > 770) & (s < 820)) | ((s > 850) & (s < 900)))
    posts = (np.abs(side + 12) < 0.2) & (s > 740) & (s < 770) & (s % 2 < 0.3)
    z[wall | posts] += rng.uniform(0.7, 1.1, (wall | posts).sum())
    house = (np.abs(p[:, 0]) < 12) & (np.abs(p[:, 1]) < 8)  # nobody lives in the middle; it is put beside the road
    move = c[2600] - 35 * right[2600]
    house = (np.abs(p - move) < (10, 7)).all(1)
    z[house], kind[house], rgb[house] = ground(move[None])[0] + 6, 6, (190, 90, 60)
    tree = np.hypot(*(p - (c[1500] + 30 * right[1500])).T) < 3
    z[tree] += rng.uniform(3, 9, tree.sum())
    kind[tree], rgb[tree] = 5, (50, 80, 40)
    bridge = (s > 620) & (s < 634) & (np.abs(side) < 30)  # its deck is called ground, as some surveys do
    z[bridge] = ground(p[bridge]).mean() + 6
    rgb[bridge] = (170, 170, 165)
    passes = rng.integers(0, 2, len(p))  # two flights, three centimetres apart
    z += np.where(passes == 1, 0.03, 0) + rng.normal(0, 0.02, len(p))
    turn = pyproj.Transformer.from_crs(Place(WHERE).crs, CRS, always_xy=True)
    x, y = turn.transform(*p.T)
    h = laspy.LasHeader(point_format=3, version="1.2")
    h.scales, h.offsets = [0.001] * 3, [x.min(), y.min(), 0]
    h.add_crs(pyproj.CRS(CRS))
    las = laspy.LasData(h)
    las.x, las.y, las.z = x, y, z
    las.classification, las.intensity = kind.astype("u1"), light.astype("u2")
    las.return_number = las.number_of_returns = np.ones(len(p), "u1")
    las.gps_time = 1000 + passes * 600 + rng.uniform(0, 60, len(p))
    if colours:
        for k, name in enumerate(("red", "green", "blue")):
            setattr(las, name, (np.clip(rgb[:, k] + rng.normal(0, 3, len(p)), 0, 255) * 256).astype("u2"))
    folder.mkdir()
    las.write(folder / "one.laz")
    return c, right, along, move


def run(*words, good=True):
    words = [*words, "--anyway"] if words[0] in ("write", "blend", "build") else words  # nobody photographed this circuit; the steps have their own test
    p = subprocess.run([sys.executable, str(HERE / "circuit.py"), *map(str, words)], capture_output=True, text=True, env={**os.environ, "CIRCUIT_DEBUG": "1" if good else ""})
    said = p.stdout + p.stderr
    assert (p.returncode == 0) == good, f"{words}: ended with {p.returncode}\n{said}"
    assert "Traceback" not in said, said
    return said


def laps():
    """Two tracks that are not joined: a small course on the infield of a large one, and which of them is taken."""
    # Where no survey is known, so that nothing is asked over the internet.
    where = [10.0, 100.0]
    place = Place(where)

    def ring(x, y, a, b, n):
        u = np.linspace(0, 2 * np.pi, n, endpoint=False)
        lon, lat = place.to_degrees.transform(x + a * np.cos(u), y + b * np.sin(u))
        q = list(zip(lat.tolist(), lon.tolist()))
        return q + q[:1]

    large, small = ring(0, 0, 400, 300, 90), ring(60, 40, 90, 60, 40)
    # The large one has a short cut, and is drawn in two pieces, one of them backwards.
    ways = [(small, {}), (large[:41], {}), (large[40:][::-1], {}), ([large[10], large[20]], {}), (large[60:62] + [place.to_degrees.transform(0, 0)[::-1]], {})]
    real, sources.ask_map = sources.ask_map, lambda *_: ways
    try:
        with tempfile.TemporaryDirectory(prefix="circuit-test.") as t:
            t, ways_round = Path(t), set()
            for name, at, want in (("middle", (-150, -60), 2210), ("on_small", (150, 40), 476), ("on_large", (0, -300), 2210)):
                lat, lon = place.to_degrees.transform(*at)[::-1]
                file = t / f"{name}.toml"
                new.new(str(file), f"{lat},{lon}", None, t, t)
                recipe = tomllib.loads(file.read_text())
                spot = Place(recipe["where"])
                _, found, track = sources.list_laps(recipe, spot, t)
                assert sorted(round(sources.length(l), -1) for l in found) == [480, 520, 2210, 2210], [sources.length(l) for l in found]
                lap, _ = sources.choose_lap(recipe, spot, t)
                assert abs(sources.length(lap) - want) < 8, (name, sources.length(lap))
                ways_round |= {(want, np.sum(lap[:-1, 0] * lap[1:, 1] - lap[1:, 0] * lap[:-1, 1]) > 0)}
                assert sources.aside(spot.line([recipe["start"]])[0], lap) < 2, name
            assert ways_round == {(2210, False), (476, True)}, "always the way round that most of it is drawn"
        lat, lon = place.to_degrees.transform(150, 40)[::-1]
        track = sources.list_laps({"start": [lat, lon]}, place, None)[2]
        assert track == [0, 1, 1, 1], "the track one stands on comes first"
    finally:
        sources.ask_map = real


def silence():
    """A server that takes the call and says nothing is given up after a while, and every new try is told."""
    with socket.create_server(("127.0.0.1", 0)) as s, tempfile.TemporaryFile("w+") as said:
        out, sys.stdout = sys.stdout, said
        begun = time.time()
        try:
            raster.get(f"http://127.0.0.1:{s.getsockname()[1]}/x", tries=2, wait=0.5, who="the picture server")
            raise AssertionError("it answered?")
        except SystemExit as e:
            assert "does not answer" in str(e)
        finally:
            sys.stdout = out
        said.seek(0)
        assert "the picture server" in (text := said.read()) and "try 2 of 2" in text and time.time() - begun < 6, text


def humps():
    """Land that stands over the laser's lowest points beside the road is told, and nothing else."""
    n = 400
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    line = np.stack([64 * np.cos(a), 64 * np.sin(a), 0 * a + 5, 0 * a + 4, 0 * a], 1)
    x, y = np.random.default_rng(1).uniform(-80, 80, (2, 200_000))
    p = {"x": x, "y": y, "z": np.full(len(x), 5.0), "last": np.ones(len(x)), "kind": np.full(len(x), 2)}
    assert not len(check.humps(line, p, lambda q: np.full(len(q), 5.1)))
    # Anticlockwise the outside is on the right; the heap lies there, 60 degrees round.
    heap = lambda q: 5 + 1.0 * (np.hypot(q[:, 0] - 35.5, q[:, 1] - 61.5) < 2.5)
    s, o, high = check.humps(line, p, heap).T
    assert len(s) and np.abs(s - n / 6).max() < 5 and (o > 5).all() and np.allclose(high, 1), (s, o, high)


def coarse():
    """A picture of 2 m, as a satellite takes it: a road 13 m wide between uneven dry grass, noise, and a colour laid beside it."""
    c, _, right = road.frame(lap())
    box, dice = [-300, -300, 300, 300], np.random.default_rng(3)
    fine, points = Grid(box, 0.5), Grid(box, 2.0)
    y, x = np.mgrid[0 : fine.h, 0 : fine.w]
    at = fine.metres(np.stack([x, y], -1))
    truth = np.where(cKDTree(c).query(at, workers=2)[0] < 6.5, 60.0, 120.0) + 60 * gaussian_filter(dice.normal(size=x.shape), 8)
    seen = gaussian_filter(truth, 1.6).reshape(points.h, 4, points.w, 4).mean((1, 3))
    seen = points.at(seen + dice.normal(size=seen.shape), at)
    rough, _, side = road.frame(c + right * (1.2 * np.sin(np.arange(len(c)) / 9))[:, None])
    six = np.full(len(rough), 6.0)
    m, side, l, r, high = road.fine_edges(fine, np.repeat(seen[..., None], 3, 2), rough, side, six, six, points.cell, 4, 10)
    assert np.median(high) > 40, "how high the step is"
    m, side, l, r = road.calm(m, side, l, r, np.ones(len(m)), 60)
    off, wide = cKDTree(c).query(m)[0], l + r
    print(f"a picture of 2 m: middle {np.median(off):.2f} m off, most {off.max():.2f}; width {wide.min():.1f} to {wide.max():.1f} m for 13")
    assert off.max() < 0.9 and np.median(off) < 0.4 and abs(np.median(wide) - 13) < 0.5 and np.ptp(wide) < 0.8
    east, south, sure = raster.lies_off(np.roll(seen, (10, 6), (0, 1)), seen, 0.5, 2.0)
    assert sure and abs(east - 3) < 0.4 and abs(south - 5) < 0.4, (east, south, sure)


def own_metres():
    """A country's own metres with the zero moved are its coordinates less that zero, and nothing else."""
    at = pyproj.Transformer.from_crs(4326, "EPSG:32720", always_xy=True).transform(-60.01, -20.02)
    q = Place([-20.0, -60.0], ["EPSG:32720", 800000, 7780000]).line([(-20.02, -60.01)])[0]
    assert np.abs(q - [at[0] - 800000, at[1] - 7780000]).max() < 0.001, (q, at)


def by_hand():
    """What the drawn file and the neighbourhood do with lines."""
    ring = [[20 * np.cos(a), 20 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    q = np.hypot(*np.array(fixes.rounded_off(ring)).T)
    assert len(q) > 24 and q.min() > 19.7 and q.max() < 20.3, (q.min(), q.max())
    box = np.array(fixes.rounded_off([[0, 0], [30, 0], [30, 10], [0, 10]]))
    assert (np.minimum.reduce([abs(box[:, 0]), abs(box[:, 0] - 30), abs(box[:, 1]), abs(box[:, 1] - 10)]) < 1e-6).all(), "corners stay corners"
    lake = town.cut_off(np.array([[-900, -50], [900, -50], [900, -900], [-900, -900]]), [-100, -100, 100, 100])
    assert abs(beside.size_of(lake)) == 200 * 50 and np.abs(lake).max() == 100, lake
    assert not len(town.cut_off(np.array([[500, 500], [600, 500], [600, 600]]), [-100, -100, 100, 100]))
    # A service road that the open map draws half a metre inside the wall it runs behind; and one that goes through a gate.
    c, _, right = road.frame(lap())
    half = np.full(len(c), 6.0)
    track = beside.Road(c, right, half, half)
    walls = town.Walls([(c - 15 * right)[100:300]], track)
    old = (c - 14.5 * right)[80:320]
    new_line = walls.behind(old, 4.0)
    far = track.place(road.even(new_line, 1.0, False))
    along = (far[0] > 130) & (far[0] < 270)
    assert along.sum() > 100 and far[2][along].min() > 9 + 2.4 and np.hypot(*(new_line[[0, -1]] - old[[0, -1]]).T).max() < 0.5, far[2][along].min()
    gate = np.array([c[200] - 5 * right[200], c[200] - 40 * right[200]])
    assert walls.behind(gate, 4.0) is gate


def lines_of_a_hill():
    """Contour lines, 2 m apart, of a round hill: the land between them has no terraces, the top is not flat, a road over it has no steps."""
    import contours
    h = lambda p: 700 + 30 * np.exp(-(p[..., 0] ** 2 + p[..., 1] ** 2) / (2 * 120**2))
    a = np.linspace(0, 2 * np.pi, 90)
    lines = [(np.stack([np.cos(a), np.sin(a)], 1) * 120 * np.sqrt(-2 * np.log((z - 700) / 30)), float(z), 0.0) for z in range(702, 730, 2)]
    grid, land, *_ = contours.land(lines, [-250, -250, 250, 250], 5.0, 0.1)
    road = np.stack([np.linspace(-180, 180, 361), np.full(361, 7.0)], 1)
    z = contours.at(grid, land, road)
    assert np.abs(z - h(road)).max() < 0.7, np.abs(z - h(road)).max()
    assert np.abs(np.diff(z, 2)).max() < 0.004 and z.max() > 729.2, (np.abs(np.diff(z, 2)).max(), z.max())
    print("contours: no terraces")


def as_built():
    """A line that wavers as an edge read off a photo does, through straights and bends: what is built out of it does not, and lies on the true one."""
    import built
    import proof
    true = built.Line(0, 0, 0, np.array([0.05, 0.12, 0.38, 0.45, 0.55, 0.62, 0.88, 0.95]), np.array([0, 1, 1, 0, 0, 1, 1, 0]) * np.pi / (0.33 * 1000), 1000.0)
    c, right, _ = true.frame()
    s = np.arange(len(c))
    seen = c + right * (0.25 * np.sin(s / 7) + 0.15 * np.sin(s / 23))[:, None]
    dense = built.Line.along(seen, 10.0)
    dense.fit([(seen, 0.0, np.ones(len(seen)))], 1.5, stiff=200.0, rounds=6)
    line = built.Line.of_bends(dense, [[60, 440], [560, 940]])
    line.fit([(seen, 0.0, np.ones(len(seen)))], 1.0, rounds=60, slide=6)
    got, _, bend = line.frame()
    assert np.abs(line.open_by()).max() < 0.01
    off = built.cKDTree(got).query(c)[0]
    assert off.max() < 0.55, off.max()
    kinds = [which for a, b, which in proof.pieces(bend) if b - a > 5]
    assert kinds.count("left") == 2 and "right" not in kinds, kinds
    wide = built.steady([[100, 300, 8.0], [400, 900, 10.0]], 1000, 1000.0)
    assert np.allclose(wide[100:300], 8) and np.allclose(wide[400:900], 10) and np.abs(np.diff(wide)).max() < 0.04, "steady, and even in between"
    print("built: straight is straight")


def a_bulge():
    """An edge that bulges out, as one does that followed the asphalt of a side road: `check` finds it, where it is and how far; `trace` draws the
    road without it, although the edges have it; and a road that bends and grows wider as roads do is left alone."""
    import asbuilt
    import built
    import waver
    true = built.Line(0, 0, 0, np.array([0.05, 0.12, 0.38, 0.45, 0.55, 0.62, 0.88, 0.95]), np.array([0, 1, 1, 0, 0, 1, 1, 0]) * np.pi / (0.33 * 1000), 1000.0)
    c, right, _ = true.frame()
    n = len(c)
    s = np.arange(n)
    half = built.steady([[100, 300, 9.0], [400, 900, 11.0]], n, 1000.0) / 2
    # A photo of it: dark road, a white line at each edge, green beside it.
    box = [*(c.min(0) - 20), *(c.max(0) + 20)]
    grid = Grid(box, 0.1)
    y, x = np.mgrid[0 : grid.h, 0 : grid.w]
    d, k = cKDTree(c).query(grid.metres(np.stack([x, y], -1)), workers=2)
    rgb = np.where((d < half[k])[..., None], (90.0, 90, 94), (105.0, 130, 70))
    rgb = gaussian_filter(np.where((np.abs(d - half[k] + 0.08) < 0.08)[..., None], 225.0, rgb), (1, 1, 0)).astype("f4")
    assert not waver.waver(c, half, (grid, rgb))[0], "a true road"
    out = 0.7 * np.exp(-(((s - 520) / 9) ** 2))  # 70 cm, some 25 m long, on the left
    bad = waver.waver(c - right * out[:, None] / 2, half + out / 2, None)[0]
    assert [q[:2] for q in bad] == [("WAVERS", "left")] and abs(bad[0][4] - 520) < 6 and 0.25 < bad[0][5] < 0.8, bad
    assert not waver.waver(c - right * out[:, None] / 2, half + out / 2, None, [[490, 550, "looked at"]])[0], "said to be right"
    bad = waver.waver(c - right * out[:, None] / 2, half + out / 2, (grid, rgb))[0]
    assert {q[0] for q in bad} == {"WAVERS", "BESIDE THE PHOTO"}, bad
    noise = np.random.default_rng(2).normal(0, 0.08, (2, n))
    got, _, wide, _, _ = asbuilt.build(c, right, half + out + noise[0], half + noise[1], [np.ones(n), np.ones(n)], (grid, rgb), None, lambda *_: None)
    off, k = cKDTree(c).query(got)
    assert off.max() < 0.15 and np.abs(wide - half[k]).max() < 0.15 and not waver.waver(got, wide, (grid, rgb))[0], (off.max(), np.abs(wide - half[k]).max())
    # The same road in a photo that shows nothing of it: what was traced has to hold it.
    blank = np.full_like(rgb, 100) + np.random.default_rng(3).normal(0, 2, rgb.shape).astype("f4")
    said = []
    got = asbuilt.build(c, right, half + noise[0], half + noise[1], [np.ones(n), np.ones(n)], (grid, blank), None, said.append)[0]
    off = cKDTree(c).query(got)[0]
    assert off.max() < 0.3 and abs(len(got) - n) < 5 and "at only" in said[0], ("a photo without lines", off.max(), len(got), said)
    print("edges: a bulge is found, and none is built")


def swept_walls():
    """A wall of three runs with corners: rounded through the joints, its ends where they were, the runs still meeting."""
    from write import rounded_walls
    one, two, three = [[0, 0], [20, 0], [40, 6]], [[80, 30], [60, 16], [40, 6]], [[80, 30], [90, 45]]
    out = [np.array(w["points"]) for w in rounded_walls([{"kind": "Concrete", "points": q} for q in (one, two, three)], 2.0)]
    assert np.allclose(out[0][0], one[0]) and np.allclose(out[2][-1], three[-1]), "the ends stay"
    assert np.allclose(out[0][-1], out[1][-1]) and np.allclose(out[1][0], out[2][0]), "joints stay joints"
    whole = np.r_[out[0][:-1], out[1][::-1][:-1], out[2]]
    d = np.diff(whole, axis=0)
    assert np.abs(np.degrees(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))).max() < 9, "no corner"
    print("walls: one sweep")


def the_lap_is_no_street():
    from beside import Road
    from town import off_the_lap
    s = np.arange(0, 2 * np.pi * 200) / 200
    c, right = 200 * np.stack([np.cos(s), np.sin(s)], 1), np.stack([np.cos(s), np.sin(s)], 1)
    road = Road(c, right, np.full(len(c), 4.0), np.full(len(c), 4.0))
    along = off_the_lap(c[100:300] + 0.7, road)
    into = off_the_lap(np.array([[260.0, 0.0], [200.0, 0.0]]), road)
    assert along == [] and len(into) == 1 and 202.5 < into[0][-1][0] < 204.5, (along, into)
    assert len(off_the_lap(np.array([[300.0, 0.0], [300.0, 90.0]]), road)[0]) == 2


def honest():
    """What no photo and no contour line can say is named as a guess, and in no more letters than a source should have."""
    import sources
    from trace import unseen
    assert unseen({"kerbs": [["left", 1, 2]]}, laser=False) == ["crown", "kerb shape and height"] and unseen({}, False) == ["crown"] and unseen({"kerbs": [1]}, True) == []
    lines = [(None, 700, 5), (None, 702, 1), (None, 704, 0)]
    said = sources.how_exact(4, lines)
    assert "contour lines true to 1 to 5 m;" in said and "measured" not in said and "true to 5 m;" in sources.how_exact(4, lines[:1]) and "true" not in sources.how_exact(4, lines[2:]), said
    assert "contour" not in sources.how_exact(4) and "contour" not in sources.how_exact(1, lines)
    for rung in sources.RUNGS:
        assert len("How exact: " + sources.how_exact(rung)) <= 160 and len("How exact: " + said) <= 160, rung
    print("sources: said plainly")


def words():
    from ronfile import Named, parse
    got = parse('// said\n(a: -1.5, b: Some((x: 2)), c: [Band(side: Left), Steel, "q\\"/*no*/"], d: (1, 2e1), /* gone */ e: {"k": true}, f: None, g: Some(3),)')
    assert got == {"a": -1.5, "b": {"x": 2}, "c": [Named("Band", {"side": Named("Left")}), Named("Steel"), 'q"/*no*/'], "d": (1, 20.0), "e": {"k": True}, "f": None, "g": 3}, got
    for bad in ("(a: ", "(a 1)", "[1, @]", "(1, 2"):
        try:
            parse(bad)
        except (ValueError, IndexError):
            continue
        raise AssertionError(bad)
    print("the files: read")


def live(recipe, work, out, t):
    """The circuit as a Blender file: built, saved, and it follows when a point of its road is moved. Without a Blender only the sentences are tried."""
    assert "run 'write' first" in run("blend", recipe, *work, "--to", t / "nowhere", good=False)
    assert "Blender did not get through" in run("blend", recipe, *work, *out, "--blender", sys.executable, good=False)
    program = os.environ.get("BLENDER") or shutil.which("blender")
    version = re.search(r"Blender (\d+)", subprocess.run([program, "--version"], capture_output=True, text=True).stdout) if program else None
    if not version or int(version[1]) < 5:
        print("the Blender file: NOT TRIED, there is no Blender 5 here")
        return
    # A circuit written down by hand: all of it can be built.
    ring = t / "out/my_ring"
    shutil.copytree(HERE / "test_ring", ring)
    (t / "my_ring.toml").write_text(f'id = "my_ring"\nname = "My Ring"\nwhere = {WHERE}\n')
    said = run("blend", t / "my_ring.toml", *work, *out, "--out", t / "my_ring.blend", "--blender", program)
    assert "areas: 2" in said and "streets: 1, yards: 1, water: 1" in said and "walls: 1 Rail" in said and "buildings: 1 of the circuit, 1 round about" in said and "warnings" not in said, said
    file = t / "bean.blend"
    said = run("build", recipe, *work, *out, "--out", file, "--blender", program)  # write, check, tint and blend, one after the other
    print(said)
    assert "comes through" not in said and all(float(v) <= 10 for v in re.search(r"lies (\d+) cm beside the written one at half the places, (\d+) cm at 95 %", said).groups()), "the ground is the written one, and stays below what lies on it"
    look = t / "look.py"
    look.write_text("""import bpy, numpy as np
road = bpy.data.objects["Road_Main_Spline"].data
def shape(name):
    o = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = o.to_mesh(); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v)
    quads = np.mean([len(p.vertices) == 4 for p in me.polygons]); o.to_mesh_clear()
    return v.reshape(-1, 3), quads
land = next(o.name for o in bpy.data.objects if o.type == "MESH" and any(m.type == "NODES" and "Land" in m.node_group.name for m in o.modifiers))
before = {n: shape(n) for n in ("Road_Main_Surface", land)}
print("QUADS", min(q for v, q in before.values()))
warned = sum(len(m.node_warnings) for o in bpy.data.objects for m in o.evaluated_get(bpy.context.evaluated_depsgraph_get()).modifiers if m.type == "NODES")
print("WARNED", warned)
print("BARE", [m.name for m in bpy.data.materials if m.name in ("road", "road_line", "grass", "gravel", "concrete") and len(m.node_tree.nodes) < 9])
x, y = road.attributes["position"].data[5].vector[:2]
v = before[land][0]
there = v[np.hypot(v[:, 0] - x, v[:, 1] - y).argmin(), :2]  # a point of the land under the road
def high(name):
    now = bpy.context.evaluated_depsgraph_get()
    return bpy.data.objects[name].evaluated_get(now).ray_cast((*there, 5000), (0, 0, -1))[1].z
low = {n: high(n) for n in before}
for name in ("position", "handle_left", "handle_right"):
    if name in road.attributes:
        road.attributes[name].data[5].vector.z += 3
road.update_tag(); bpy.context.view_layer.update()
up = {n: high(n) - low[n] for n in before}
print("MOVED", up["Road_Main_Surface"])
print("BESIDE_IT", abs(up[land] - up["Road_Main_Surface"]))
""")
    said = subprocess.run([program, "-b", "--factory-startup", str(file), "--python-exit-code", "3", "--python", str(look)], capture_output=True, text=True)
    got = dict(re.findall(r"^(QUADS|WARNED|MOVED|BESIDE_IT) (-?[\d.]+)", said.stdout, re.M))
    assert said.returncode == 0 and "BARE []" in said.stdout and float(got["QUADS"]) > 0.9 and got["WARNED"] == "0" and 1 < float(got["MOVED"]) < 4 and float(got["BESIDE_IT"]) < 0.05, said.stdout[-3000:] + said.stderr[-2000:]
    print("the Blender file: live", got)
    terrace(ring, out[-1] if out else t / "out", t, program)


def terrace(ring, to, t, program):
    """The ring once more, on land with a wall between two paved yards, a slope with a long building on it, and a border behind which nobody measured: what `steps.json` and
    `land.grid` say, is it so in the Blender file?"""
    from blender import steps
    from write import on_one_level
    at, cell, n = np.array([-400.0, -400.0]), 2.0, 451
    way = np.array([np.sin(np.radians(20)), np.cos(np.radians(20))])  # of the wall, which runs through (370, 0); the upper ground lies to its right
    across = lambda q: (q - [370, 0]) @ [way[1], -way[0]]
    # Five terraces with a corner cut off, each turned otherwise: some squares at their corners are hollow, and two corners of a wall are closer to each other than a square is wide.
    turned = lambda a: np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    terraces = [np.array([[-22, -22], [22 - cut, -22], [22, cut - 22], [22, 22], [-22, 22.0], [-22, -22]]) @ turned(np.radians(deg)) + [-299.7, y] for deg, cut, y in ((16, 6, -298.9), (64, 6, -168.9), (64, 1.2, -38.9), (80, 10, 91.1), (45, 1.2, 221.1))]
    raised = lambda q: sum(4.5 * np.clip(steps.nearest(one, q)[2] / 0.3 + 0.5, 0, 1) for one in terraces)
    land = lambda q: 4 + raised(q) + 2.5 * np.clip(across(q) / 0.3 + 0.5, 0, 1) + np.interp(q[:, 0], [-10, 130, 240], [0, 7, 0]) * np.clip((-60 - q[:, 1]) / 60, 0, 1)
    net = at + cell * np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2).astype(float)
    z = land(net).reshape(n, n)
    moved, found, _ = steps.find(z, cell, tuple(at), source=(land, 0.5))
    assert len(found) == 6, "one wall and five terraces"
    place = to / "my_terrace"
    shutil.copytree(ring, place)
    told = np.round(z / 0.01).astype("<u2")
    told[:, net[:n, 0] > 460] = 65535
    (place / "land.grid").write_bytes(told.tobytes())
    (place / "steps.json").write_text(json.dumps({"points": [[int(c), int(r), *v] for c, r, *v in moved], "steps": [q | {"line": q["line"].tolist()} for q in found], "unclear": [], "dug": []}))
    yard = np.array([[320.0, -40], [420, -40], [420, 40], [320, 40]])
    pieces = on_one_level(yard, found)
    assert len(pieces) == 2
    words = (place / "map.map.ron").read_text().replace("my_ring", "my_terrace")
    i, j = words.index("areas: ["), words.index("barriers: [")
    list_ = ['(id: "line", surface: RoadPaint, shape: Band(side: Right, from: 0.2, to: 1.8, inner: 0.1, outer: 0.6))', '(id: "verge", surface: Asphalt, shape: Band(side: Right, from: 0.2, to: 1.8, inner: 0.8, outer: 8))',
             *(f'(id: "yard", surface: Asphalt, shape: Outline([{", ".join(f"({x:.3f}, {y:.3f})" for x, y in q)}]))' for q in pieces)]
    heights = f'heights: (file: "land.grid", at: ({at[0]}, {at[1]}), cell_m: {cell}, size: ({n}, {n}), low_m: 0.0, step_m: 0.01), areas_to_the_road: true,'
    (place / "map.map.ron").write_text(words[:i] + heights + " areas: [" + ", ".join(list_) + "], " + words[j:])
    (place / "circuit.ron").write_text((place / "circuit.ron").read_text().replace("my_ring", "my_terrace"))
    race = place / "layouts/race.ron"
    race.write_text(race.read_text().replace("things: [", 'things: [(model: "pit_barrel_long", at: (60, -200), turn_deg: 0), '))
    (t / "my_terrace.toml").write_text(f'id = "my_terrace"\nname = "My Ring"\nwhere = {WHERE}\n')
    said = run("blend", t / "my_terrace.toml", "--work", t / "work", "--to", to, "--out", t / "my_terrace.blend", "--blender", program)
    assert "steps in the ground: 6," in said and "comes through" not in said and "areas: 4, in 2 layers" in said, said
    look = t / "look_terrace.py"
    look.write_text(f"""import bpy, json, numpy as np
now = bpy.context.evaluated_depsgraph_get()
land = next(o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "NODES" and "Land" in m.node_group.name for m in o.modifiers)).evaluated_get(now)
high = lambda x, y: land.ray_cast((x, y, 5000), (0, 0, -1))[1].z
right = np.array([{way[1]}, {-way[0]}])
me = land.data
me.calc_loop_triangles()
v = np.array([q.co[:] for q in me.vertices])
a, b, c = (v[[q.vertices[k] for q in me.loop_triangles]] for k in range(3))
turned = np.maximum(0, (b - a)[:, 1] * (c - a)[:, 0] - (b - a)[:, 0] * (c - a)[:, 1]) / 2
wall = [[high(*(np.array([370.0, 0]) + np.array([{way[0]}, {way[1]}]) * s + right * o)) for s in range(-36, 37, 4)] for o in (-0.7, 0.7)]
def top(x, y):
    ok, at, _, _, o, _ = bpy.context.scene.ray_cast(now, (x, y, 5000), (0, 0, -1))
    return o.name, at.z
yard = [(*top(x, y), high(x, y)) for x, y in {[(x, y) for x in range(324, 420, 8) for y in range(-36, 40, 8) if abs(across(np.array([[x, y]], float))[0]) > 1]!r}]
hall = next(o for o in bpy.data.objects if o.name.startswith("pit_barrel_long") and o.type == "MESH" and "Plinth" not in o.name)
v = np.array([hall.matrix_world @ q.co for q in hall.data.vertices])
own = next(m for m in bpy.data.meshes if m.name == hall.data.name.rsplit(".", 1)[0])  # the model as it is in the box, on the level
floor = v[:, 2] - np.array([q.co.z for q in own.vertices])
ends = [float(floor[k]) - high(float(v[k, 0]), float(v[:, 1].max()) + 0.5) for k in (v[:, 0].argmin(), v[:, 0].argmax())]
line = next(o for o in bpy.data.objects if o.name.startswith("Strip_") and "line" in o.name)
me = line.evaluated_get(now).to_mesh()
middle = [line.matrix_world @ p.center for p in me.polygons]
seen = [top(q.x, q.y)[0] == line.name for q in middle[:: max(1, len(middle) // 60)]]
print("FOUND " + json.dumps(dict(turned=float(turned.sum()), wall=wall, yard=yard, ends=ends, upright=float(hall.matrix_world.col[2].normalized().z), line=float(np.mean(seen)), behind=[high(x, 100.0) for x in (455, 470, 490)])))
""")
    said = subprocess.run([program, "-b", "--factory-startup", str(t / "my_terrace.blend"), "--python-exit-code", "3", "--python", str(look)], capture_output=True, text=True)
    assert said.returncode == 0, said.stdout[-3000:] + said.stderr[-2000:]
    got = json.loads(re.search(r"^FOUND (.*)$", said.stdout, re.M)[1])
    assert got["turned"] < 0.05, ("the ground lies on itself nowhere", got["turned"])
    low, up = np.array(got["wall"])
    assert np.abs(low - 4).max() < 0.05 and np.abs(up - 6.5).max() < 0.05, "at the wall's foot and at its head, no squares half way up: " + str(got["wall"])
    assert all("yard" in name and 0 < on - ground_ < 0.12 for name, on, ground_ in got["yard"]), [q for q in got["yard"] if not ("yard" in q[0] and 0 < q[1] - q[2] < 0.12)][:5]
    assert np.abs(got["ends"]).max() < 0.4 and got["upright"] > 0.99999, ("a long building climbs with its site and stands upright", got["ends"], got["upright"])
    assert got["line"] > 0.97, ("what stands first in the list lies on top", got["line"])
    assert np.abs(np.array(got["behind"]) - 6.5).max() < 0.2, ("no cliff at the border", got["behind"])
    print("the Blender file: walls, yards, a long building, a border as they were written")


def main():
    import test_parts
    test_parts.main()
    words()
    honest()
    laps()
    humps()
    silence()
    coarse()
    own_metres()
    by_hand()
    lines_of_a_hill()
    as_built()
    a_bulge()
    swept_walls()
    the_lap_is_no_street()
    with tempfile.TemporaryDirectory(prefix="circuit-test.") as t:
        t = Path(t)
        c, right, along, home = survey(t / "laz")
        long = float(along[-1])
        place = Place(WHERE)
        lon, lat = place.to_degrees.transform(*(c[::160] + [2.0, 1.0]).T)  # the rough line lies two metres off
        start = place.to_degrees.transform(*c[0])[::-1]
        recipe = t / "bean.toml"
        text = f"""id = "bean"\nname = "Bean"\nwhere = {WHERE}\nstart = {list(start)}\nland_m = 60\nclose_m = 55\ntown_m = 0
rough_line = {[[float(a), float(b)] for a, b in zip(lat, lon)]}\n[laser]\nfolder = "{t / 'laz'}"\n"""
        recipe.write_text(text)
        work, out = ["--work", t / "work"], ["--to", t / "out"]
        run("trace", recipe, *work, good=False)
        # A picture server that is not there: one sentence, and the laser points need not come again.
        with socket.create_server(("127.0.0.1", 0)) as s:
            nobody = s.getsockname()[1]
        recipe.write_text(text + f'[photo]\nwms = "http://127.0.0.1:{nobody}/wms"\nlayer = "0"\n')
        said = run("fetch", recipe, *work, good=False)
        assert "passes" in said and "try 3 of 3" in said and "[photo]" in said, said
        run("trace", recipe, *work, good=False)
        recipe.write_text(text)
        said = run("fetch", recipe, *work)
        assert "from the last time" in said and "with colour" in said, said
        recipe.write_text(text.replace("close_m = 55", "close_m = 54"))
        assert "passes" in run("fetch", recipe, *work), "other limits need other points"
        recipe.write_text(text)
        assert "passes" in run("fetch", recipe, *work)
        print(run("trace", recipe, *work))
        found = json.loads((t / "work/bean/trace.json").read_text())
        nodes = found["nodes"]

        # --- the road ---
        assert abs(found["lap_m"] - long) < 6, (found["lap_m"], long)
        at = np.array([n["at"] for n in nodes])
        off = np.array([np.hypot(*(c - p).T).min() for p in at])
        assert np.percentile(off, 95) < 0.3 and off.max() < 1, (np.percentile(off, 95), off.max())  # under the bridge nothing is seen
        wide = np.array([n["l"] + n["r"] for n in nodes])
        assert abs(np.median(wide) - WIDE) < 0.4 and np.percentile(np.abs(wide - WIDE), 95) < 0.6, (wide.min(), wide.max())
        z = np.array([n["z"] for n in nodes])
        level = z - ground(at)
        assert np.abs(level - np.median(level)).max() < 0.10, "the bridge or the two flights are in the heights"
        assert any("bridge" in w["say"] for w in found["weak"])
        s = np.array([along[np.hypot(*(c - p).T).argmin()] for p in at])
        kerb = np.array([n["kr"] for n in nodes])
        assert kerb[(s > 215) & (s < 285)].all() and not kerb[(s < 180) | (s > 320)].any(), s[kerb]
        assert not any(n["kl"] for n in nodes)

        # --- beside it ---
        middle = lambda a: np.mean(a["points"], 0)
        assert any(np.hypot(*(middle(h) - home)) < 3 and 4.5 < h["to"] - h["from"] < 7.5 for h in found["houses"]), found["houses"]
        i = np.searchsorted(along, 180)
        wall = c[i] + 14 * right[i]
        near = [np.array(w["points"]) for w in found["walls"] if np.hypot(*(np.array(w["points"]) - wall).T).min() < 90]
        assert sum(np.hypot(*np.diff(w, axis=0).T).sum() for w in near) > 100 and all(12 < np.hypot(*(c - q).T).min() < 16 for w in near for q in w), near
        holes = [(w["from"], w["to"], int(re.search(r"along (\d+) %", w["say"])[1])) for w in found["weak"] if w["what"] == "wall" and "left: a gap" in w["say"]]
        assert len(holes) == 2 and all(abs(h[0] - a) < 5 and abs(h[1] - a - 30) < 5 for h, a in zip(holes, (740, 820))), holes
        assert holes[0][2] > 60 and holes[1][2] < 30, holes
        i = np.searchsorted(along, 440)
        assert any(a["kind"] == "Asphalt" and np.hypot(*(middle(a) - (c[i] - 13 * right[i]))) < 9 for a in found["areas"]), [(a["kind"], middle(a)) for a in found["areas"]]
        tree = c[1500] + 30 * right[1500]
        assert any(np.hypot(q[0] - tree[0], q[1] - tree[1]) < 4 for q in found["trees"])

        # --- the page, corrections, and that they outlive another trace ---
        run("look", recipe, *work)
        page = (t / "work/bean/look.html").read_text()
        assert "/*DATA*/null" not in page and not re.search(r"""(src|href)=["']?https?:""", page)
        n = nodes[20]
        edge = [n["at"][k] + n["r"] * n["right"][k] for k in (0, 1)]
        h = min(found["houses"], key=lambda h: np.hypot(*(middle(h) - home)))
        recipe.with_suffix(".fix.json").write_text(json.dumps({
            "edges": [{"side": "r", "at": edge, "to": n["r"] + 2}], "nodes": [{"at": n["at"], "bank": 4.0, "kl": True}], "changed": [],
            "gone": [{"what": "houses", "at": h["points"][len(h["points"]) // 2]}, {"what": "walls", "at": [9999, 9999]}],
            "new": [{"what": "walls", "now": {"kind": "Steel", "high": 1, "points": [(c[k] - 12 * right[k]).tolist() for k in np.searchsorted(along, range(738, 774, 5))]}},
                    {"what": "areas", "now": {"kind": "Paint", "colour": "red", "points": [[0, 0], [9, 0], [9, 9]]}}], "done": []}))
        said = run("write", recipe, *work, *out)
        assert "not used" in said and "in the walls that nobody looked at" in said and f"left {holes[1][0]} to {holes[1][1]}" in said and f"left {holes[0][0]} to" not in said, said
        folder = t / "out/bean"
        one = (folder / "map.map.ron").read_text()
        assert not (folder / "town.ron").exists()
        assert "kerb_left: true" in one and "bank_deg: 4.0" in one and 'Some("red")' in one
        assert one.count("look: ") == len(found["houses"]) - 1
        columns, rows = map(int, re.search(r"size: \((\d+), (\d+)\)", one).groups())
        assert (folder / "land.grid").stat().st_size == 2 * columns * rows
        widths = [float(w) for w in re.findall(r"half_width: ([\d.]+)", one)]
        assert abs(widths[20] * 2 - wide[20] - 2) < 0.02, widths[18:23]
        # The layout is written once and then belongs to a person.
        layout = folder / "layouts/race.ron"
        first = layout.read_text()
        assert "it is never written again" in said and "sectors: [(" in first and "sectors" not in one and "grid: (" not in one
        layout.write_text(first.replace('"Race"', '"Mine"'))
        run("trace", recipe, *work)
        said = run("write", recipe, *work, *out)
        assert "stays as it is" in said and layout.read_text() == first.replace('"Race"', '"Mine"'), said
        assert (folder / "map.map.ron").read_text() == one, "the same data and corrections must give the same file"

        # A gap that a person ticked on the page is not told again.
        fix = json.loads(recipe.with_suffix(".fix.json").read_text())
        fix["done"] = [w["say"] + str(w["from"]) for w in found["weak"] if w["what"] == "wall"]
        recipe.with_suffix(".fix.json").write_text(json.dumps(fix))
        assert "in the walls" not in run("write", recipe, *work, *out)

        # --- the road beside the laser ---
        # Its right edge was pulled out by 2 m at one place, on the page: that is a bulge, and there is no other, not under the bridge either.
        said = run("check", recipe, *work, *out, good=False)
        assert "NOT GOOD YET: 1 place " in said and said.count("WAVERS: right edge") == 1, said
        assert float(re.search(r"95 % within ([\d.]+)", said)[1]) < 6, said

        # The made-up road has no crown, but a road has one unless the map says how much; and the bridge's deck lies on the land beside it.
        shown = lambda said: abs(float(re.search(r"the laser shows (-?[\d.]+)", said)[1]))
        assert "crown: 0.0150 on the map, 3.1 cm down" in said and shown(said) < 0.002, said
        assert "crown:" not in one and "white_kerbs" not in one, one[:900]
        beside = lambda: check.land_of(folder)(np.array([spot(627, side) for side in (-12, -9, 9, 12)])) - ground(np.array([spot(627, 0)]))
        spot = lambda m, side: (c[np.searchsorted(along, m)] + side * right[np.searchsorted(along, m)]).round(2).tolist()
        # A deck that was taken for ground, as it comes from a survey that is less clear than this one.
        file = t / "work/bean/bare.npz"
        bare = dict(np.load(file))
        column = np.stack(np.meshgrid(np.arange(bare["bare"].shape[1]), np.arange(bare["bare"].shape[0])), -1)
        put = Grid(bare["box"], float(bare["cell"])).metres(column) - spot(627, 0)
        to_the_right = right[np.searchsorted(along, 627)]
        deck = (np.abs(put @ [-to_the_right[1], to_the_right[0]]) < 7) & (np.abs(put @ to_the_right) < 30)
        np.savez(file, **{**bare, "bare": np.where(deck, bare["bare"] + 6, bare["bare"])})
        run("write", recipe, *work, *out)
        assert beside().min() > 3, beside()
        # A wall across the lap is none: `check` says so, and what to write down instead.
        said = run("check", recipe, *work, *out, good=False)
        assert said.count("A WALL ACROSS THE LAP") == 1, said
        level = json.loads(re.search(r"under_bridges = \[(\[\[.*\]\])\]", said)[1])
        assert inside(level, np.array([spot(m, side) for m in (621, 633) for side in (-29, 29)])).all(), level
        recipe.write_text(text.replace("land_m = 60", f'land_m = 60\ncrown = 0.005\nunder_bridges = [{level}]\nkerbs = [["right", {spot(200, 6)}, {spot(300, 6)}, 10, 25], ["left", 500, 540]]'))
        before = np.frombuffer((folder / "land.grid").read_bytes(), "<u2").astype(int)
        run("write", recipe, *work, *out)
        cured = (folder / "map.map.ron").read_text()
        said = run("check", recipe, *work, *out, good=False)
        assert "crown: 0.005," in cured and "crown: 0.0050 on the map, 1.0 cm down" in said and np.abs(beside()).max() < 0.5 and "ACROSS THE LAP" not in said, (beside(), said)
        ends = [[float(v) * long / len(nodes) for v in w] for w in re.findall(r"\(side: Right, from: ([\d.]+), to: ([\d.]+)\)", cured)]
        assert len(ends) == 2 and "side: Left, from" not in cured, cured[:900]
        assert abs(ends[0][1] - 210) < 3 and 187 < ends[0][0] < 200 and abs(ends[1][0] - 275) < 3 and 300 < ends[1][1] < 313, ends
        after = np.frombuffer((folder / "land.grid").read_bytes(), "<u2").astype(int)
        assert before.size != after.size or (np.abs(before - after) > 3).mean() < 0.1, "only the land under the bridge"
        recipe.write_text(text.replace("land_m = 60", "land_m = 60\nunder_bridges = [[[9000, 0], [9010, 0], [9010, 9]]]"))
        assert "under_bridges" in run("write", recipe, *work, *out, good=False)

        # --- drawn by a person as a whole: it takes the place of what was found, in its order; what was corrected on the page stays, on top ---
        a, b = (c[np.searchsorted(along, v)].tolist() for v in (100, 160))
        recipe.with_suffix(".drawn.json").write_text(json.dumps({
            "areas": [{"name": "mine", "kind": "Paint", "colour": "sea", "strip": ["left", b, a, 0.9, 1.9]}, {"name": "bed", "kind": "Pebbles", "points": [[0, 0], [9, 0], [9, 9]]}],
            "walls": [{"kind": "Concrete", "colour": "red", "fenced": True, "points": [[0, 0], [4, 0]]}, {"kind": "Concrete", "points": [[0, 9], [4, 9]]}],
            "houses": [{"points": [[0, 0], [6, 0], [6, 6], [0, 6]], "height_m": 5, "look": "Shed"}], "trees": [[1, 20, 1.0]]}))
        recipe.write_text(text.replace("land_m = 60", 'land_m = 60\ndrawn = "bean.drawn.json"\nleast_tree_m = 2\nhills = [[300, 0, 20, 80, 60, 10]]\nstand_in = { Pebbles = "Gravel", sea = "blue" }\nsurface = "GoldGrass"\ntrees = ["oak", "scrub"]\nareas_to_the_road = true\nno_repairs = true'))
        run("write", recipe, *work, *out)
        two = (folder / "map.map.ron").read_text()
        band = re.search(r'id: "mine1", surface: Painted, colour: Some\("blue"\), shape: Band\(side: Left, from: ([\d.]+), to: ([\d.]+), inner: 0.9, outer: 1.9\)', two)
        assert band and 50 < (float(band[2]) - float(band[1])) * found["lap_m"] / len(nodes) < 70, two[two.index("areas:"):][:600]
        assert all(w in two for w in ("surface: GoldGrass,", 'tree_kinds: ["oak", "scrub"],', "areas_to_the_road: true,", "no_repairs: true,")), two[-900:]
        assert two.count("kind: Concrete") == 1 and 'colour: Some("red"), fenced: true),' in two, "a painted wall may be short, a plain bit is a crumb"
        assert two.index('"a0", surface: Painted, colour: Some("red")') < two.index("mine1") < two.index("bed2") and "kind: Steel" in two and "surface: Gravel" in two and two.count("look: ") == 1 and "(1.0, 20.0, 2.0)" in two and "(at: (300.0, 0.0), height: 20.0" in two, two[-900:]
        text = text.replace("land_m = 60", f"land_m = 60\nunder_bridges = [{level}]")
        recipe.write_text(text)

        # --- the land's colours, out of the laser's own: there is no photo ---
        run("write", recipe, *work, *out)
        plain = (folder / "map.map.ron").read_text()
        print(run("tint", recipe, *work, *out))
        line = re.search(r"\n        tint: Some\(.*at: \(([-\d.]+), ([-\d.]+)\), cell_m: 4.0, size: \((\d+), (\d+)\)", tinted := (folder / "map.map.ron").read_text())
        colour, kind = (np.asarray(Image.open(folder / f"ground_{v}.png")).astype(int) for v in ("tint", "kind"))
        assert colour.shape == (int(line[4]), int(line[3]), 3) and kind.shape == colour.shape[:2] and re.sub(r"\n +tint: .*", "", tinted) == plain, line
        assert not (folder / "ground_photo.jpg").exists(), "the laser's colours are not sharp"
        assert (kind == 0).mean() > 0.95 and np.ptp(colour, (0, 1)).max() < 25, "one green field: no road, roof, kerb or tree in it"
        assert (np.median(colour, (0, 1)) @ [[-1, 0], [1, 1], [0, -1]] > [5, 30]).all(), np.median(colour, (0, 1))
        run("write", recipe, *work, *out)
        assert (folder / "map.map.ron").read_text() == tinted, "write knows of the pictures from now on"
        run("tint", recipe, *work, *out)
        (t / "work/bean/tint.json").unlink()
        assert "not made here" in run("tint", recipe, *work, *out, good=False)
        live(recipe, work, out, t)

        # --- what cannot be is said in one sentence ---
        eight = [place.to_degrees.transform(200 * np.sin(a), 100 * np.sin(2 * a))[::-1] for a in np.linspace(0, 2 * np.pi, 60, endpoint=False)]
        for change, word in (
            (text.replace(str(t / "laz"), str(t / "none")), "no folder"),
            (re.sub(r"rough_line = .*", f"rough_line = {[[float(a) + 0.05, float(b)] for a, b in zip(lat, lon)]}", text), "0 % of the lap"),
            (re.sub(r"rough_line = .*", f"rough_line = {[list(map(float, q)) for q in eight]}", text), "crosses itself"),
            (re.sub(r"rough_line = .*", "rough_line = [[47.0, 8.0], [47.0002, 8.0], [47.0002, 8.0003]]", text), "100 m"),
        ):
            bad = t / "bad.toml"
            bad.write_text(change.replace('"bean"', '"bad"'))
            said = run("fetch", bad, *work, good=False)
            assert word in said and len(said.strip().splitlines()[-1]) < 400, said
            print("said:", said.strip().splitlines()[-1])
        run("new", t / "x.toml", "--at=95,1", *work, good=False)
    print("all right")


if __name__ == "__main__":
    main()
