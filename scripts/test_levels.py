#!/usr/bin/env python3
"""A made-up lap that goes over itself, through a hill and below a street, flown over by a pretended laser: does what is built have the right piece on top, and is the way free all round?  python test_levels.py [FOLDER to keep it in]"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import check
import ground as earth
import levels
import level
import test
from ground import Grid
from test import WHERE, WIDE, run

HIGH = 6.4  # metres from the lower road to the upper one, and from the road to the street over it
LID = 50.0  # metres of the tunnel


class Eight:
    """The lap: 220 m to both sides. It starts in the left bend, goes over itself at a quarter of its length, through the hill in the right bend, and under itself at three quarters."""

    def __init__(self, n=8000):
        a = np.linspace(-np.pi / 2, 1.5 * np.pi, 4 * n, endpoint=False)
        c = np.stack([220 * np.sin(a), 110 * np.sin(2 * a)], 1)
        s = np.r_[0, np.cumsum(np.hypot(*(np.roll(c, -1, 0) - c).T))]
        self.long = s[-1]
        self.s = np.arange(n) * self.long / n
        a = np.interp(self.s, s, np.r_[a, a[0] + 2 * np.pi])
        self.c = np.stack([220 * np.sin(a), 110 * np.sin(2 * a)], 1)
        self.z = 400 + HIGH / 2 * np.cos(a)
        d = np.roll(self.c, -1, 0) - np.roll(self.c, 1, 0)
        d /= np.hypot(*d.T)[:, None]
        self.right = np.stack([d[:, 1], -d[:, 0]], 1)
        self.over, self.hill, self.under = self.long / 4, self.long / 2, self.long * 3 / 4
        self.street = 0.04 * self.long  # where a street goes over it
        self.up = np.cos(a) > 0
        self.half = (cKDTree(self.c[self.up]), np.flatnonzero(self.up)), (cKDTree(self.c[~self.up]), np.flatnonzero(~self.up))

    def at(self, s, side=0.0, up=0.0):
        k = np.round(np.asarray(s, float) / self.long * len(self.c)).astype(int) % len(self.c)
        return np.concatenate([self.c[k] + np.asarray(side, float)[..., None] * self.right[k], (self.z[k] + up)[..., None]], -1)

    def beside(self, p, which):
        tree, at = self.half[which]
        far, k = tree.query(p)
        k = at[k]
        return self.s[k], ((p - self.c[k]) * self.right[k]).sum(1), far, self.z[k]

    def surface(self, p):
        """-> the ground, and what the laser sees from above: heights, and what is a deck."""
        (s1, o1, d1, z1), (s2, o2, d2, z2) = (self.beside(p, k) for k in (0, 1))
        near = lambda s, m: (s - m + self.long / 2) % self.long - self.long / 2
        s, o, z, d = (np.where(d1 < d2, a, b) for a, b in ((s1, s2), (o1, o2), (z1, z2), (d1, d2)))
        bank = np.maximum(400, z1 - 0.6 * np.maximum(0, d1 - 8))
        low = z2 + 0.6 * np.maximum(0, d2 - 8)
        ground = np.minimum(bank, low)
        # A hill, cut away beside the road before its mouths.
        top = 408 - 0.25 * np.maximum(0, np.hypot(*(p - self.at(self.hill)[:2]).T) - 45)
        lid = np.abs(near(s, self.hill)) < LID / 2
        ground = np.where((d < 90) & (top > ground), np.where(lid, top, np.minimum(top, z + 1.0 * np.maximum(0, d - 8))), ground)
        # The street's banks.
        u, zs = near(s, self.street), self.at(self.street)[2] + HIGH
        beyond = np.where(np.abs(o) > 14, zs - 0.6 * np.maximum(0, np.abs(u) - 7) - 0.12 * np.maximum(0, np.abs(o) - 25), -np.inf)
        ground = np.maximum(ground, beyond)
        street = (np.abs(u) < 4.5) & (np.abs(o) <= 14.5)
        deck = (d1 < WIDE / 2 + 1) & (z1 > low - 0.05) & (np.abs(near(s1, self.over)) < 40)
        return ground, np.where(street, zs, np.where(deck, z1, ground)), street, deck, (s1, o1, d1), (s2, o2, d2)


def flown(folder, lap):
    rng = np.random.default_rng(5)
    half = np.array([290.0, 180.0])
    p = rng.uniform(-half, half, (int(4 * half.prod() * 9), 2))
    _, z, street, deck, (s1, o1, d1), (s2, o2, d2) = lap.surface(p)
    near = np.minimum(d1, d2) < 60
    p, z, street, deck, s1, o1, d1, s2, o2, d2 = (v[near] for v in (p, z, street, deck, s1, o1, d1, s2, o2, d2))
    first = (d1 < d2) | deck
    s, o = np.where(first, s1, s2), np.where(first, o1, o2)
    seen = (np.abs(s - lap.hill) > LID / 2) & ~street
    kind = np.where(street | deck, 17, 2)
    rgb, light = np.tile([[110.0, 135, 70]], (len(p), 1)), np.full(len(p), 900.0)
    asphalt = seen & (np.abs(o) < WIDE / 2)
    rgb[asphalt], light[asphalt] = (92, 92, 96), 250
    rgb[seen & (np.abs(np.abs(o) - WIDE / 2 + 0.1) < 0.1)] = 225
    rgb[street] = (170, 170, 165)
    rgb[deck & ~asphalt] = (170, 170, 165)
    yard = ~first & seen & (o2 < -WIDE / 2 - 1.5) & (o2 > -11) & (s2 > lap.under - 80) & (s2 < lap.under + 40)  # asphalt beside the lower road, on both sides of the bridge
    rgb[yard], light[yard] = (100, 100, 103), 270
    wall = ~first & ~deck & (np.abs(o2 - 7.4) < 0.3) & (np.abs(s2 - lap.under) < 60)  # it goes through below
    z[wall] += rng.uniform(0.7, 1.1, wall.sum())
    test.fly(folder, rng, p, z, kind, light, rgb)


def small(lap):
    """The rules by themselves, without a survey."""
    n = int(lap.long)
    k = np.arange(n) * len(lap.c) // n
    c, up = lap.c[k], lap.z[k]
    pairs = levels.meetings(c, up)
    assert len(pairs) == 1 and abs(pairs[0][0] - lap.over) < 3 and abs(pairs[0][1] - lap.under) < 3 and abs(abs(pairs[0][2]) - HIGH) < 0.1, pairs
    here = lambda **q: levels.marks({what: [{"along": v}] for what, v in q.items()}, n, n)
    a, b = lap.over, lap.under
    assert len(levels.unsaid(pairs, here())) == 1 and "references/levels.md" in levels.which(*pairs[0])
    assert not levels.unsaid(pairs, here(bridge=[a - 20, a + 20])) and not levels.unsaid(pairs, here(tunnel=[b - 20, b + 20])) and not levels.unsaid(pairs, here(bridge=[a - 20, a + 20], tunnel=[b - 20, b + 20]))
    assert len(levels.unsaid(pairs, here(bridge=[a - 90, a - 40]))) == 1, "a bridge somewhere else"
    mark = here(bridge=[a - 20, a + 20], tunnel=[lap.hill - 25, lap.hill + 25])
    assert (mark == levels.BRIDGE).sum() in (40, 41) and mark[int(a)] == levels.BRIDGE and mark[int(lap.hill)] == levels.TUNNEL and mark[0] == levels.GROUND
    half = np.full(n, WIDE / 2)
    hidden = np.flatnonzero(levels.below(c, half, half, pairs, mark))
    assert 12 < len(hidden) < 24 and abs(hidden.mean() - b) < 2, hidden
    # Heights that know of one level only: the deck comes to lie over the other road, and nowhere is it steep.
    flat = np.full(n, 400.0)
    got, told = levels.raised(flat, {"bridge": [{"along": [a - 20, a + 20], "up_m": 5.5}]}, pairs, mark, n)
    assert abs(got[int(a)] - got[int(b)] - 5.5) < 0.05 and np.abs(np.diff(got)).max() < 0.06 and len(told) == 1 and got[int(lap.hill)] == 400
    assert (levels.raised(up, {"bridge": [{"along": [a - 20, a + 20]}]}, pairs, mark, n)[0] == up).mean() > 0.95, "both heights are known"
    # Through the hill beside the map's line, which lies two metres off.
    off = c.copy()
    off[mark == levels.TUNNEL] += [6, 3]
    way, *_ = levels.through(off, lap.right[k], half, half, int(lap.hill) - 27, int(lap.hill) + 27, c[::7] + [1.5, -1.0])
    assert np.hypot(*(way - c).T).max() < 0.4, np.hypot(*(way - c).T).max()
    # A bank that the search for the ground takes away like a house: where the road lies on it, it comes back, and the bridge stays a bridge.
    q = np.random.default_rng(2).uniform([-110, -110], [110, 110], (300000, 2))
    z = lap.surface(q)[1]
    p = {"x": q[:, 0], "y": q[:, 1], "z": z.astype("f4"), "kind": np.full(len(q), 2), "last": np.ones(len(q), "u1")}
    grid = Grid(np.array([-110.0, -110, 110, 110]), 1.0)
    bare = earth.bare_ground(grid, p)[0]
    ahead = lambda m, o=0.0: lap.at(np.full(3, m), np.array([o - 3, o, o + 3]))
    miss = lambda land, m, o=0.0: float(np.median(ahead(m, o)[:, 2] - grid.at(land, ahead(m, o)[:, :2])))
    assert miss(bare, a - 55) > 0.7 and miss(bare, a) > 5
    back = earth.banks(grid, p, bare, c, lap.right[k], half, half, up, np.zeros(n), np.ones(n, bool))
    assert abs(miss(back, a - 55)) < 0.1 and abs(miss(back, a - 55, 7)) < 0.3 and miss(back, a) > 5, (miss(back, a - 55), miss(back, a - 55, 7), miss(back, a))
    # A step of the ground across the lap is a fault, but not where the lap is on a deck.
    across = lambda m: {"line": np.stack([lap.at(m, v)[:2] for v in (-9.0, 9.0)])}
    got = level.over_the_lap([across(a + 12), across(a + 120)], c, mark == levels.GROUND)
    assert len(got) == 1, got
    for words, said in ((dict(bridge=[{"along": [5, 9]}]), ""), (dict(nothing=[{"along": [5], "why": "a drain"}]), "two numbers"), (dict(bridge=[{"along": [900, 20]}]), "start line"), (dict(over=[{"at": [5, 0]}]), "opening is missing"), (dict(tunnel=[{"along": [5, 9], "wide": 3}]), "nobody knows wide"), (dict(tunnel={"along": [5, 9]}), "two brackets")):
        try:
            levels.said(words)
        except SystemExit as e:
            assert said and said in str(e), e
        else:
            assert not said, said


def main(keep=None):
    lap = Eight()
    small(lap)
    with tempfile.TemporaryDirectory(prefix="circuit-levels.") as t:
        t = Path(keep or t)
        t.mkdir(parents=True, exist_ok=True)
        if not (t / "laz").is_dir():
            flown(t / "laz", lap)
        place = test.Place(WHERE)
        lon, lat = place.to_degrees.transform(*(lap.c[::60] + [2.0, 1.0]).T)  # the rough line lies two metres off
        start = place.to_degrees.transform(*lap.c[0])[::-1]
        file = t / "eight.toml"
        text = f"""id = "eight"\nname = "Eight"\nwhere = {WHERE}\nstart = {list(start)}\nland_m = 60\nclose_m = 55\ntown_m = 0
rough_line = {[[float(a), float(b)] for a, b in zip(lat, lon)]}\n[laser]\nfolder = "{t / 'laz'}"\n"""
        file.write_text(text)
        work, to = ["--work", t / "work"], ["--to", t / "out"]
        said = run("fetch", file, *work)
        assert "crosses itself near" in said and "[[bridge]]" in said, said
        said = run("trace", file, *work)
        assert "the lap crosses itself" in said, said
        found = json.loads((t / "work/eight/trace.json").read_text())
        assert any(w["what"] == "crossing" for w in found["weak"])
        said = run("write", file, *work, *to, good=False)
        assert "the lap crosses itself at its metres" in said and "[[bridge]]" in said, said

        # --- `crossings` writes down what two know of, and says what it would write of the others ---
        said = run("crossings", file, *work)
        print(said)
        itself = t / "eight.crossings.toml"
        alone = itself.read_text()
        assert run("crossings", file, *work) and itself.read_text() == alone, "asked twice it says the same"
        turn = found["lap_m"] / lap.long
        wrote, would = tomllib.loads(alone), tomllib.loads(said[said.index("[["):said.rindex("\n", 0, said.index(" crossings, "))])
        assert list(wrote) == ["bridge"] and len(wrote["bridge"]) == 1 and sorted(would) == ["over", "tunnel"] and "1 written down by itself, 2 that somebody" in said, (wrote, would)
        near = lambda one, *true, miss: np.abs(np.array(one) - np.array(true) * turn).max() < miss
        assert near(wrote["bridge"][0]["along"], lap.over - 19, lap.over + 19, miss=6) and near(would["tunnel"][0]["along"], lap.hill - LID / 2, lap.hill + LID / 2, miss=2.5), (wrote, would, lap.over, lap.hill)
        assert near(would["over"][0]["at"], lap.street, 0, miss=1) and near(would["over"][0]["opening"], -14, 14, miss=2.5), (would, lap.street)
        # Somebody looked at the two and took them over; the bridge needs nobody.
        file.write_text(text + said[said.index("[["):said.rindex("\n", 0, said.index(" crossings, "))])
        said = run("trace", file, *work)
        print(said)
        assert "?" not in said[said.index("over the lap and under it"):].split("\n", 1)[1].split("crossings")[0], said
        found = json.loads((t / "work/eight/trace.json").read_text())
        assert not any(w["what"] == "crossing" for w in found["weak"]), found["weak"]
        n = len(found["nodes"])
        at, z = np.array([q["at"] for q in found["nodes"]]), np.array([q["z"] for q in found["nodes"]])
        s = np.arange(n) * lap.long / n
        d = np.array([np.hypot(*(lap.c - p).T).min() for p in at])
        high = z - lap.at(s)[:, 2]
        assert np.percentile(d, 95) < 0.3 and d.max() < 0.9 and np.abs(high - np.median(high)).max() < 0.25, (d.max(), np.abs(high - np.median(high)).max())
        said = run("write", file, *work, *to)
        print(said)
        assert "1 bridges of the lap, 1 over it, 1 tunnels" in said, said
        folder = t / "out/eight"
        assert "along 2 sides" in said, said
        told = levels.read(folder)
        assert told["overs"][0]["posts"] == [] and 0.5 < told["bridges"][0]["deep"] < 3 and told["tunnels"][0]["high"] < HIGH, told
        low = np.median(z - lap.at(s)[:, 2]) + 0  # the written map counts from its own zero
        land = check.land_of(folder)
        ground = lambda m, o=0.0: float(land(lap.at(np.array([m]), np.array([o]))[:, :2])[0])
        assert abs(ground(lap.under) - ground(lap.under - 40) - (lap.at(lap.under)[2] - lap.at(lap.under - 40)[2])) < 0.3, "under the bridge lies the ground of the lower road"
        assert ground(lap.hill) - ground(lap.hill - 60) > 6, "over the tunnel lies the hill"
        said = run("check", file, *work, *to, good=None)
        print(said)
        assert "ACROSS THE LAP" not in said and "THE GROUND" not in said, said
        live(file, work, to, t, lap)


def live(file, work, to, t, lap):
    program = os.environ.get("BLENDER") or shutil.which("blender")
    if not program:
        print("the Blender file: NOT TRIED, there is no Blender here")
        return
    print(run("blend", file, *work, *to, "--out", t / "eight.blend", "--blender", program))
    look = t / "look.py"
    look.write_text(f"""import bpy, numpy as np
from mathutils import Vector
now = bpy.context.evaluated_depsgraph_get()
warned = [(o.name, w.message) for o in bpy.data.objects for m in o.evaluated_get(now).modifiers if m.type == "NODES" for w in m.node_warnings]
print("WARNED", warned)
road = bpy.data.objects["Road_Main_Surface"].evaluated_get(now)
way = np.array({np.round(lap.at(np.arange(0, lap.long, 3.0))[:, :2], 3).tolist()})
def on(p, z):
    ok, at, *_ = road.ray_cast((*p, z), (0, 0, -1))
    return at.z if ok else None
base = {np.round(lap.at(np.arange(0, lap.long, 3.0))[:, 2], 3).tolist()}
off = np.median([on(p, 5000) - z for p, z in zip(way[::20], base[::20])])
for side in (-4.0, 0.0, 4.0):
    d = np.roll(way, -1, 0) - way
    d /= np.hypot(*d.T)[:, None]
    q = way + side * np.stack([d[:, 1], -d[:, 0]], 1)
    p = [Vector((*xy, on(xy, z + off + 2) + 1.0)) for xy, z in zip(q, base)]
    for i, a in enumerate(p):
        b = p[(i + 1) % len(p)]
        hit, at, _, _, o, _ = bpy.context.scene.ray_cast(now, a, (b - a).normalized(), distance=(b - a).length)
        if hit: print("IN THE WAY", i * 3, side, o.name, tuple(round(v, 2) for v in at))
        hit, at, _, _, o, _ = bpy.context.scene.ray_cast(now, a, (0, 0, -1))
        if not hit or abs(a.z - 1 - at.z) > 0.06 or not o.name.startswith(("Road_Main", "Painted")): print("NOT THE ROAD", i * 3, side, o.name if hit else None, round(a.z - 1 - at.z, 2))
for name, m in (("over", {lap.over}), ("street", {lap.street}), ("hill", {lap.hill}), ("under", {lap.under})):
    k = round(m / 3) % len(way)
    ok, at, _, _, o, _ = bpy.context.scene.ray_cast(now, (*way[k], base[k] + off + 1), (0, 0, 1))
    print("ABOVE", name, o.name if ok else None, round(at.z - base[k] - off, 2) if ok else 0)
""")
    said = subprocess.run([program, "-b", "--factory-startup", str(t / "eight.blend"), "--python-exit-code", "3", "--python", str(look)], capture_output=True, text=True)
    print(said.stdout[-6000:], said.stderr[-2000:])
    above = {n: (o, float(h)) for n, o, h in re.findall(r"^ABOVE (\w+) (\S+) (\S+)", said.stdout, re.M)}
    assert said.returncode == 0 and "WARNED []" in said.stdout and "IN THE WAY" not in said.stdout and "NOT THE ROAD" not in said.stdout, "the way is not free"
    assert above["over"][0] == "None" and above["street"][0].startswith("Over_01") and above["hill"][0].startswith("Tunnel_01") and above["under"][0].startswith("Bridge_01") and all(above[k][1] > 4 for k in ("street", "hill", "under")), above


if __name__ == "__main__":
    main(*sys.argv[1:2])
    print("all right")
