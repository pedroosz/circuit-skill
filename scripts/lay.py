"""A tile laid out for Blender: guides of its road, paint, rails, things, trees, ground, streets and houses as places on the tile's map. Everything that needs the surveys is worked out here, once; `blender/lay_tile.py` makes the
live file out of it."""

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyproj
import shapely
from PIL import Image
from scipy.ndimage import distance_transform_edt, median_filter, uniform_filter
from scipy.spatial import cKDTree

import along
import far
import fronts
import over
import spans
import squares
import stock
import tunnel
import verge

HERE = Path(__file__).resolve().parent
BLOCK = 16  # metres: the largest square of the ground
VERGE, FLAT = 1.4, 0.4  # metres beside the asphalt that belong to the road, and as many of them on the road's own plane
DOT = 0.4  # metres a dot in the picture of the ground's colours
# Streets of the open map: how wide when it does not say, and what they are made of.
STREET = {"motorway_link": (6.5, "road"), "trunk_link": (6.0, "road"), "primary": (7.0, "road"), "secondary": (6.5, "road"), "tertiary": (6.0, "road"), "unclassified": (5.0, "road"), "residential": (5.5, "road"),
          "service": (3.5, "road"), "track": (3.0, "gravel"), "path": (1.5, "gravel"), "footway": (1.8, "gravel"), "cycleway": (2.5, "road")}
LOOSE = {"gravel", "fine_gravel", "compacted", "unpaved", "ground", "dirt", "grass", "earth", "pebblestone", "sand"}


def on_earth(crs, zero):
    """Where the map's zero lies, for the sun: to a hundredth of a degree, and where the true north is for somebody who looks to the map's north, clockwise."""
    turn = pyproj.Transformer.from_crs(crs, 4326, always_xy=True)
    (lon, to), (lat, up) = turn.transform([zero[0], zero[0]], [zero[1], zero[1] + 1000.0])
    return {"lat": round(lat, 2), "lon": round(lon, 2), "north_deg": round(math.degrees(math.atan2((lon - to) * math.cos(math.radians(lat)), up - lat)), 1)}


# --- few points for a line that a hand can still move ----------------------------------------------------------------
def spline(P, per=12):
    """An open Catmull-Rom line through P as Blender draws it: (spans, per, columns)."""
    a, b, c, d = np.concatenate([P[:1], P[:-2]]), P[:-1], P[1:], np.concatenate([P[2:], P[-1:]])
    t = (np.arange(per) / per)[None, :, None]
    a, b, c, d = (v[:, None, :] for v in (a, b, c, d))
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3)


def few(rows, miss, hard=(), most=24, least=2, ratio=2.2):
    """Numbers of the rows (a metre apart; the first two columns are the place) that become control points: the line through them keeps every column within its `miss`, measured beside the place where it passes."""
    n = len(rows)
    keep = np.zeros(n, bool)
    keep[[0, n - 1, *(int(h) for h in hard if 0 <= h < n)]] = True
    way = np.gradient(rows[:, :2], axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    tree = cKDTree(rows[:, :2])

    def spread():
        while True:
            i = np.flatnonzero(keep)
            gap = np.diff(i).astype(float)
            limit = np.minimum(np.minimum(np.r_[most, gap[:-1]], np.r_[gap[1:], most]) * ratio + 2, most)
            wide = np.flatnonzero(gap > limit)
            if not len(wide):
                return i
            keep[i[wide] + (gap[wide] // 2).astype(int)] = True

    for _ in range(40):
        i = spread()
        q = spline(rows[i])
        flat = q.reshape(-1, q.shape[-1])
        j = tree.query(flat[:, :2])[1]
        d = flat[:, :2] - rows[j, :2]
        ahead = (d * way[j]).sum(1)
        across = d[:, 0] * way[j, 1] - d[:, 1] * way[j, 0]
        x = np.clip(j + ahead, 0, n - 1)
        off = [np.abs(across) / miss[0]] + [np.abs(flat[:, c] - np.interp(x, np.arange(n), rows[:, c])) / miss[c - 1] for c in range(2, rows.shape[1])]
        bad = np.max(off, axis=0).reshape(q.shape[:2]).max(1) > 1
        bad &= np.diff(i) >= 2 * least
        if not bad.any():
            return i
        keep[i[:-1][bad] + np.diff(i)[bad] // 2] = True
    return np.flatnonzero(keep)


def tones(road, k, s, photo, m):
    """How light the pavement is in the photo at the metres `m`, 1 for the tile's middle: old and new, asphalt and concrete differ, and one sees where they change. Between the painted lines, for cars and paint are not the pavement."""
    part, st = road.parts[k], s["stretches"][k]
    across = np.linspace(0.08, 0.92, 30)
    lo, hi = np.interp(m, part["m"], part["lanes_left"]), np.interp(m, part["m"], part["lanes_right"])
    off = lo[:, None] + (hi - lo)[:, None] * across
    c = photo.at(road.at(k, np.repeat(m[:, None], 30, 1), off)[..., :2] + road.way.zero + road.zero).mean(-1) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    v = np.nanmedian(c, 1)
    v = np.where(np.isfinite(v), v, np.nanmedian(v)) if np.isfinite(v).any() else np.ones(len(m))
    return median_filter(v, 25, mode="nearest")


def beside(rim, others, level=1.5):
    """For each place of a rim: how far the nearest rim of another road is, and how high that lies. A road that passes over or under this one does not lie beside it."""
    far, high = np.full(len(rim), 1e3), rim[:, 2].copy()
    for q in others:
        d, i = cKDTree(q[:, :2]).query(rim[:, :2])
        near = (d < far) & (np.abs(q[i, 2] - rim[:, 2]) < level)
        far[near], high[near] = d[near], q[i[near], 2]
    return far, high


def road_guides(road, s, hand_bridges, photo, tunnels=()):
    out, light = [], []
    for k, part in enumerate(road.parts):
        st = s["stretches"][k]
        m = np.arange(math.ceil(part["from"]), math.floor(part["to"]) + 1.0)
        m = np.unique(np.r_[part["from"], m, part["to"]])
        m = m[np.r_[True, np.diff(m) > 0.3]]
        p = road.at(k, m)
        tilt = np.interp(m, part["m"], part["tilt"])
        left, right = -stock.on(st["left"], m), stock.on(st["right"], m)
        bridge = np.zeros(len(m))
        for b in hand_bridges:
            if b["stretch"] == k + 1:
                a, z = road.metre(k, b["along"])
                bridge[(m >= a - 0.01) & (m <= z + 0.01)] = 1
        tube = np.zeros(len(m))
        for b in tunnels:
            if b["stretch"] == k + 1:
                a, z = road.metre(k, b["along"])
                tube[(m >= a - 0.01) & (m <= z + 0.01)] = 1
        rows = np.c_[p, np.degrees(np.arctan(tilt)), left, right]
        tone = tones(road, k, s, photo, m)
        light.append(tone)
        # A corner of the rim, where a bay begins or an apron ends, is a point of its own, and so are both ends of a bridge.
        hard = [i + d for i in np.flatnonzero(np.abs(np.diff(left, 2)) + np.abs(np.diff(right, 2)) > 0.08) for d in (1,)]
        hard += [i + d for v in (bridge, tube) for i in np.flatnonzero(np.diff(v)) for d in (0, 1)]
        hard += [i + d for i in np.flatnonzero(np.abs(np.diff(tone)) > 0.12 * np.median(tone)) for d in (0, 1)]
        # A curve ends in the direction of its last two points: they lie so close together that the next tile's road, which begins there, goes on the same way.
        hard += [3, len(m) - 4]
        i = few(rows, (0.02, 0.008, 0.08, 0.05, 0.05), hard)
        made = np.zeros(len(m))
        for q in s.get("pavement", []):
            if q["stretch"] == k + 1 and q["what"] == "concrete":
                made[(m >= q["along"][0]) & (m <= q["along"][1])] = 1
        i = np.unique(np.r_[i, [j + d for j in np.flatnonzero(np.diff(made)) for d in (0, 1)]]).astype(int)
        out.append({"rows": np.c_[rows[i], bridge[i], tone[i], made[i]], "tube": tube[i], "rims": [road.at(k, m, v) for v in (-left, right)], "offs": (-left, right), "at": i, "metres": m, "gone": np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]})
        print(f"  stretch {k + 1}: {len(i)} control points for {m[-1] - m[0]:.0f} m")
    # The strip beside the asphalt hides where the land goes down under it: as wide as one of the land's squares is across. Between two roads that lie close together both strips meet, half way up from the lower one to the higher.
    for k, g in enumerate(out):
        others = [q for o in out if o is not g for q in o["rims"]]
        g["verges"], wides, lifts = [], [], []
        for side, rim, off in zip((-1, 1), g["rims"], g.pop("offs")):
            wide, lift = np.full(len(rim), VERGE), np.zeros(len(rim))
            if others:
                d, high = beside(rim, others)
                wide = np.clip(d / 2 + 0.05, FLAT + 0.25, VERGE)
                lift = ((rim[:, 2] + high) / 2 - road.at(k, g["metres"], off + side * wide)[:, 2]) * np.clip((2 * VERGE + 0.6 - d) / 0.6, 0, 1)
            wides.append(wide[g["at"]])
            lifts.append(lift[g["at"]])
            wide = np.interp(g["metres"], g["metres"][g["at"]], wides[-1]) - 0.03
            line = [rim[:, :2], *(road.at(k, g["metres"], off + side * v)[:, :2] for v in (FLAT, wide))]
            g["verges"] += [shapely.make_valid(shapely.Polygon(np.concatenate([a, b[::-1]]))) for a, b in zip(line[:-1], line[1:])]
        g["rows"] = np.c_[g["rows"], np.stack(wides + lifts, 1)]
    middle = np.median(np.concatenate(light))
    for g in out:
        g["rows"][:, 7] = np.clip(g["rows"][:, 7] / middle, 0.55, 1.9)
    return out


# --- paint -----------------------------------------------------------------------------------------------------------
def painted(road, s, rule):
    """Every stroke as a line of places with its width and colour. In a photo of twenty centimetres a dot a stroke looks a dot or two too wide, and broad ones cannot be told from narrow ones; the rules by which roads are painted
    in a country know only a few widths: `rule`, the recipe's [paint], says how wide a whole line and a broken one is. What the reader wrote down stays as it is."""
    out = []
    for k, part in enumerate(road.parts):
        for p in s["stretches"][k]["paint"]:
            wide = p["wide"] if p.get("said") else rule.get("thin_m", 0.12) if p["wide"] < 0.38 else rule.get("whole_m", 0.25) if p["kind"] == "whole" else rule.get("broken_m", 0.15)
            for a, b in p["strokes"]:
                a, b = max(a, part["from"]), min(b, part["to"])
                if b - a > 0.3:
                    m = np.linspace(a, b, max(2, math.ceil((b - a) / 5) + 1))
                    out.append((road.at(k, m, stock.on(p["line"], m)), np.full(len(m), wide), p.get("colour", "white")))
    for a in s.get("arrows", []):
        k = a["stretch"] - 1
        for line, wide in arrow(*a["at"], a.get("ahead", "straight"), a.get("turn", 0.0), a.get("long_m", 7.0)):
            m = road.metre(k, line[:, 0])
            if road.parts[k]["from"] < m.min() and m.max() < road.parts[k]["to"]:
                out.append((np.array([road.at(k, x, o) for x, o in zip(m, line[:, 1])]), wide, a.get("colour", "white")))
    return out


def arrow(metre, off, ahead, turn, long):
    """An arrow on the road as strokes, [(places, width at each), ...]: a shaft, and a head that is a stroke as wide as itself at its foot and nothing at its tip. "right" and "left" lead over into the next lane. `turn`: degrees
    clockwise from the way one drives, for a lane that leaves it."""
    over = {"right": 0.45, "left": -0.45}.get(ahead, 0.0) * long / 7
    y = np.array([0.0, 4.1, 5.15]) / 7 * long - long / 2
    x = np.array([-over / 2, -over / 2, over / 2])
    a = math.radians(turn)
    place = lambda x, y: np.stack([metre + np.asarray(y) * math.cos(a) - np.asarray(x) * math.sin(a), off + np.asarray(x) * math.cos(a) + np.asarray(y) * math.sin(a)], -1)
    # The head's foot is as broad as the head: half a hand of the shaft's end lies under it.
    return [(place(x, y), np.full(3, 0.15)), (place([over / 2, over / 2], [y[2] - 0.05, long / 2]), np.array([0.6, 0.01]))]


# --- the ground --------------------------------------------------------------------------------------------------------
def good_enough(s, far, off, at_cut):
    """Whether squares of `s` metres will do, so far from the asphalt, where they miss the ground by `off`. Beside a cut only the distance decides, so that the neighbour, who asks the same way, has the same points."""
    fine = np.where(far < 4, 1, np.where(far < 14, 2, np.where(far < 45, 4, np.where(far < 110, 8, 16))))
    return (s <= fine) & (at_cut | (off < np.clip(0.04 + 0.004 * far, 0.05, 1.2)))


def ground_mesh(z, corner, near, whose, enough=good_enough):
    """Squares of 16 m down to one, each as coarse as the ground in it allows, one skin without gaps. `near(places)`: metres to the asphalt, negative on it. `whose(places)`: True on this tile's own land."""
    ny, nx = ((np.array(z.shape) - 1) // BLOCK) * BLOCK + 1
    z = z[:ny, :nx]
    by, bx = (ny - 1) // BLOCK, (nx - 1) // BLOCK
    centre = lambda s: np.stack(np.meshgrid(corner[0] + (np.arange((nx - 1) // s) + 0.5) * s, corner[1] + (np.arange((ny - 1) // s) + 0.5) * s), -1)
    c = centre(BLOCK)
    own = whose(c.reshape(-1, 2)).reshape(by, bx)
    edge = np.zeros_like(own)
    for axis in (0, 1):
        d = np.diff(own.astype(int), axis=axis) != 0
        edge |= np.concatenate([d, np.zeros_like(d.take([0], axis))], axis) | np.concatenate([np.zeros_like(d.take([0], axis)), d], axis)
    leaf, open_ = {}, np.ones((by, bx), bool)
    s = BLOCK
    while s:
        if s < BLOCK:
            open_ = open_.repeat(2, 0).repeat(2, 1)
        if s == 1:
            leaf[1] = open_
            break
        far = near(centre(s).reshape(-1, 2)).reshape((ny - 1) // s, (nx - 1) // s) - 0.71 * s
        rough = coarse(z, s)
        off = np.abs(rough - z)
        off = np.maximum.reduce([off[:-1, :-1], off[1:, :-1], off[:-1, 1:], off[1:, 1:]]).reshape((ny - 1) // s, s, (nx - 1) // s, s).max((1, 3))
        at_cut = edge.repeat(BLOCK // s, 0).repeat(BLOCK // s, 1)
        leaf[s] = open_ & enough(s, far, off, at_cut)
        open_ = open_ & ~leaf[s]
        s //= 2
    used = np.zeros((ny, nx), bool)
    for s, on in leaf.items():
        j, i = np.nonzero(on)
        for a, b in ((0, 0), (0, s), (s, 0), (s, s)):
            used[j * s + a, i * s + b] = True
    number = np.full((ny, nx), -1, np.int64)
    yy, xx = np.nonzero(used)
    number[yy, xx] = np.arange(len(yy))
    corners, count, mine, seen = [], [], [], []
    j, i = np.nonzero(leaf[1])
    corners.append(np.stack([number[j, i], number[j, i + 1], number[j + 1, i + 1], number[j + 1, i]], 1).ravel())
    count.append(np.full(len(j), 4))
    seen.append(np.stack([i + 0.5, j + 0.5], 1))
    mine.append(own[j // BLOCK, i // BLOCK])
    for s, on in leaf.items():
        if s == 1:
            continue
        j, i = np.nonzero(on)
        # All points on the square's rim, round to the left, as the finer squares beside it have them.
        k = np.arange(s)
        dx, dy = np.r_[k, np.full(s, s), s - k, np.zeros(s, int)], np.r_[np.zeros(s, int), k, np.full(s, s), s - k]
        n = number[j[:, None] * s + dy, i[:, None] * s + dx]
        ok = n >= 0
        corners.append(n[ok])
        count.append(ok.sum(1))
        seen.append(np.stack([(i + 0.5) * s, (j + 0.5) * s], 1))
        mine.append(own[j * s // BLOCK, i * s // BLOCK])
    count = np.concatenate(count)
    return {"points": np.stack([corner[0] + xx, corner[1] + yy, z[yy, xx]], 1), "corners": np.concatenate(corners), "count": count, "mine": np.concatenate(mine), "middle": np.concatenate(seen) + corner}


def sheets(land, shapes, strips=()):
    """Flat shapes cut along the ground's own squares, and along the `strips` that lie on it, so that each lies there as if painted: [(points, corners, corners of each face), ...]. The later one lies on top: where two overlap, the
    earlier has a hole."""
    q, n, first = land["points"][land["corners"], :2], land["count"], np.r_[0, np.cumsum(land["count"])[:-1]]
    four = first[n == 4]  # beside the road a square is bent: a patch across its fold would lie below one half of it, so it is cut along the fold too
    more = np.repeat(n != 4, n)
    halves = shapely.polygons(np.concatenate([q[four[:, None] + (0, 1, 2)], q[four[:, None] + (0, 2, 3)]]))
    tree, out = shapely.STRtree(np.concatenate([halves, shapely.polygons(shapely.linearrings(q[more], indices=np.repeat(np.arange((n != 4).sum()), n[n != 4])))]) if more.any() else halves), []
    for i, shape in enumerate(shapes):
        shape = shapely.difference(shape, shapely.union_all(shapes[i + 1 :]))
        some = [q for q in (*(shapely.intersection(shape, v) for v in strips), shapely.difference(shape, shapely.union_all(strips)) if len(strips) else shape) if not q.is_empty]
        got = np.concatenate([shapely.get_parts(shapely.intersection(tree.geometries[tree.query(q, predicate="intersects")], q)) for q in some]) if some else np.array([])
        got = got[(shapely.get_type_id(got) == 3) & (shapely.area(got) > 1e-4)] if len(got) else got
        whole = [g if not g.interiors else None for g in got]
        got = np.array([g for g in whole if g is not None] + [t for g, w in zip(got, whole) if w is None for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g))], object)
        if not len(got):
            out.append((np.zeros((0, 2)), np.zeros(0, int), np.zeros(0, int)))
            continue
        rings = shapely.get_exterior_ring(shapely.orient_polygons(got))
        q, k = shapely.get_coordinates(rings, return_index=True)
        ok = np.r_[k[1:] == k[:-1], False]  # a ring ends on its first corner
        p, n = np.unique(q[ok].round(4), axis=0, return_inverse=True)
        out.append((p, n.ravel(), np.bincount(k[ok])))
    return out


def nearest(z, corner, q):
    """The ground at places, to the next metre; row 0 of `z` lies in the south."""
    i = np.clip(np.rint(q - corner).astype(int), 0, (z.shape[1] - 1, z.shape[0] - 1))
    return z[i[:, 1], i[:, 0]]


def coarse(z, s):
    """The ground as squares of `s` metres would have it, at every metre."""
    for axis in (0, 1):
        t = np.arange(z.shape[axis]) / s
        k = np.minimum(t.astype(int), (z.shape[axis] - 1) // s - 1)
        t = (t - k).reshape((-1, 1) if axis == 0 else (1, -1))
        z = np.take(z, k * s, axis) * (1 - t) + np.take(z, (k + 1) * s, axis) * t
    return z


# --- the colours of the ground ----------------------------------------------------------------------------------------
def colours(way, road, shapes, box, paved, photo):
    """A picture of the ground from above, row 0 in the north: the photo where it was loaded; elsewhere the map's fields, each in a colour that fields of its kind have in the photo. The road, its cars and its paint are taken out of it."""
    zero = way.zero + road.zero
    w, h = (int(round(v / DOT)) for v in (box[2] - box[0], box[3] - box[1]))
    out, there = np.zeros((h, w, 3), "f4"), np.zeros((h, w), bool)
    fold = int(round(DOT / photo.cell))
    side = photo.POINTS * photo.cell
    lo, hi = np.floor((np.array(box[:2]) + zero) / side).astype(int), np.floor((np.array(box[2:]) + zero) / side).astype(int)
    for e in range(lo[0], hi[0] + 1):
        for n in range(lo[1], hi[1] + 1):
            im = photo.block((e, n))
            if im is None:
                continue
            q = im[: len(im) // fold * fold, : im.shape[1] // fold * fold].astype("f4")
            q = q.reshape(len(q) // fold, fold, -1, fold, 3).mean((1, 3))
            x, y = int(round((e * side - zero[0] - box[0]) / DOT)), int(round((box[3] - ((n + 1) * side - zero[1])) / DOT))
            a, b, c, d = max(0, y), min(h, y + len(q)), max(0, x), min(w, x + q.shape[1])
            if a < b and c < d:
                out[a:b, c:d], there[a:b, c:d] = q[a - y : b - y, c - x : d - x], True
    rng = np.random.default_rng(7)
    learned = {}
    coat = raster(shapes, box, (h, w))
    few_ = (slice(None, None, 5), slice(None, None, 5))
    for i, (kind, _) in enumerate(shapes, 1):
        on = (coat[few_] == i) & there[few_]
        if on.sum() > 300:
            learned.setdefault(kind, []).append(np.median(out[few_][on], 0))
    plain = np.median(out[few_][there[few_]], 0) if there.any() else np.array([92.0, 104, 70])
    table = np.array([plain] + [learned[k][rng.integers(len(learned[k]))] if k in learned else plain for k, _ in shapes], "f4")
    out = np.where(there[..., None], out, table[coat])
    # Where the photo ends it goes over into the map's colours within some metres.
    rim = np.clip(distance_transform_edt(there) * DOT / 25, 0, 1)[..., None]
    out = out * rim + (table[coat] * (1 - rim)).astype("f4")
    # Under the asphalt and a step beside it lies what grows next to it.
    ys, xs = np.nonzero(raster([("paved", paved)], box, (h, w)))
    if len(ys):
        a, b, c, d = max(0, ys.min() - 40), ys.max() + 40, max(0, xs.min() - 40), xs.max() + 40
        hole = np.zeros((h, w), bool)
        hole[ys, xs] = True
        near = distance_transform_edt(hole[a:b, c:d], return_distances=False, return_indices=True)
        soft = uniform_filter(out[a:b, c:d], (9, 9, 1))
        out[a:b, c:d] = np.where(hole[a:b, c:d][..., None], soft[near[0], near[1]], out[a:b, c:d])
    return np.clip(out, 0, 255).astype("u1"), there


def lattice(shape, each, skew=0.0):
    """Places in rows within a shape: `each` metres along x in a row, and from row to row along y; every row lies `skew` metres further along for each metre it lies deeper."""
    a, b = np.broadcast_to(each, 2)
    x0, y0, x1, y1 = shape.bounds
    at = [np.c_[x, np.full(len(x), y)] for y in np.arange(y0 + b / 2, y1, b) for x in [np.arange(x0 + (a / 2 + skew * (y - y0)) % a, x1, a)]]
    at = np.concatenate(at) if at else np.zeros((0, 2))
    return at[shapely.contains_xy(shape, at)]


def planted(road, rows):
    """What stands in rows or fills a field, out of the reader's [[trees]]: a place, a turn and a height each. `each_m`: one number, or along the road and across it. Trees get out of line a little, poles do not."""
    rng, out = np.random.default_rng(17), []
    for q in rows:
        k = q["stretch"] - 1
        at = lattice(shapely.Polygon([(float(road.metre(k, m)), off) for m, off in q["outline"]]), q.get("each_m", 6.0), q.get("skew", 0.0))
        tree = q["what"].startswith(("tree", "shrub", "bush"))
        if tree:
            at = at + rng.uniform(-0.35, 0.35, at.shape) * q.get("each_m", 6.0)
        i = np.clip(np.searchsorted(road.parts[k]["m"], at[:, 0]), 0, len(road.parts[k]["m"]) - 1)
        ahead = road.parts[k]["ahead"][i]
        out += [{"what": q["what"], "tree": tree, "at": p, "turn": t, "high": h} for p, t, h in zip(road.at(k, at[:, 0], at[:, 1]), np.degrees(np.arctan2(ahead[:, 0], ahead[:, 1])) + q.get("turn", 180.0), q.get("high_m", 8.0) * (rng.uniform(0.8, 1.12, len(at)) if tree else np.ones(len(at))))]
    return out


def grown(trees, more):
    """What was low when the laser flew has grown since: `more` metres on a thicket, less on what was higher, nothing on what was a tree already, nor on what is so low that somebody cuts it."""
    out = trees.copy()
    add = more * np.clip((9 - out[:, 2]) / 5, 0, 1) * (out[:, 2] > 1.6)
    out[:, 2] += add
    out[:, 3] += 0.3 * add
    return out


def frames(trees, shapes, rules):
    """Which of the laser's trees are the poles of a frame: in a field whose crop is grown on one, thin things of one height."""
    fields = [p for kind, p in shapes if kind in rules]
    if not fields or not len(trees):
        return np.zeros(len(trees), bool)
    return (trees[:, 4] >= 0) & (trees[:, 2] > 5) & (trees[:, 2] < 9.5) & (trees[:, 3] < 2.8) & shapely.contains_xy(shapely.buffer(shapely.union_all(fields), 5.0), trees[:, :2])


LITTER = (88.0, 73.0, 52.0)  # old leaves and needles, as the photo would show them if it could look under a wood


def floor_of_woods(picture, trees, box):
    """Under a closed wood grows no grass. The photo shows its roof there, and whoever stands at its edge looks in below: old leaves in the shade, and grass only from the last trees outwards."""
    h, w = picture.shape[0] // 5, picture.shape[1] // 5  # two metres a dot are enough
    high = trees[trees[:, 2] > 7]
    if len(high) < 5:
        return picture
    x, y = (high[:, 0] - box[0]) / (5 * DOT), (box[3] - high[:, 1]) / (5 * DOT)
    here = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    many = np.zeros((h, w))
    np.add.at(many, (y[here].astype(int), x[here].astype(int)), 1)
    # So many trees round it that their crowns touch: a tree for every eighty square metres within twelve metres.
    close = uniform_filter(many, 11, mode="constant") * 11**2 / (22.0**2 / 80)
    share = np.clip((uniform_filter(close, 3) - 0.8) / 0.5, 0, 1)
    full = np.zeros(picture.shape[:2], np.float32)
    full[: h * 5, : w * 5] = share.repeat(5, 0).repeat(5, 1)
    full = uniform_filter(full, 9)
    middle = max(float(np.median(picture[::4, ::4].mean(-1))), 1)
    out = np.empty_like(picture, "u1")
    for i in range(0, len(picture), 500):  # strip by strip: a wide tile's picture as numbers with a point is some gigabytes
        some, f = picture[i : i + 500].astype(np.float32), full[i : i + 500, :, None]
        own = np.array(LITTER, np.float32) * np.clip(0.75 + 0.25 * some.mean(-1, keepdims=True) / middle, 0.7, 1.2)
        out[i : i + 500] = np.clip(some * (1 - f) + own * f + 0.5, 0, 255)
    return out


def green_part(p, picture, there, box):
    """How much of a field the photo shows green; None where it does not reach."""
    a, b, c, d = p.bounds
    q = np.stack(np.meshgrid(np.arange(a + 2, c, 5.0), np.arange(b + 2, d, 5.0)), -1).reshape(-1, 2)
    q = q[shapely.contains_xy(p, q)] if len(q) else q
    i, j = np.clip(((box[3] - q[:, 1]) / DOT).astype(int), 0, len(there) - 1), np.clip(((q[:, 0] - box[0]) / DOT).astype(int), 0, there.shape[1] - 1)
    c = picture[i, j][there[i, j]].astype(float)
    return float((c[:, 1] > 1.08 * c[:, 0]).mean()) if len(c) > 20 else None


def crops(shapes, rules, taken, green):
    """Fields whose crop is seen all the year, by its frames or its rows: the open map names the crop, the recipe's [crops] says what stands there. The rows go along the field's long side; nobody says so, but that is how one works a
    field. `skew`: how far to a piece's right the next row stands for each metre it lies further back. `taken`: where a reader has said it better. `green(shape)`: how much of a field the photo shows green, None where there is no photo; a crop that is still
    bare at that time of the year (`bare = true`) no longer stands where the photo is green: maps grow old."""
    out = []
    for kind, p in shapes:
        if kind not in rules:
            continue
        rule = rules[kind]
        if rule.get("bare") and (green(p) or 0) > 0.5:
            continue
        for one in shapely.get_parts(shapely.difference(p, taken)):
            if one.geom_type != "Polygon" or one.area < 400:
                continue
            q = np.array(shapely.minimum_rotated_rectangle(one).exterior.coords)
            d = np.diff(q, axis=0)[:2]
            u = d[np.argmax(np.hypot(*d.T))]
            u = u / np.hypot(*u)
            turn = np.array([u, [-u[1], u[0]]])  # into the field's own directions; and back by its transpose
            at = lattice(shapely.transform(one.buffer(-1.0), lambda v: v @ turn.T), rule["each_m"], -rule.get("skew", 0.0)) @ turn
            out += [{"what": rule["model"], "at": v, "turn": math.degrees(math.atan2(turn[1][0], turn[1][1])) + 180.0} for v in at]
    return out


def as_seen(q, of, look, there, box, woods):
    """What a small street is made of, by the photo from above: old asphalt bleaches until it is lighter than new concrete, and a track as green as its field is grass, where nothing was ever laid (None). Under trees nobody sees it."""
    gone = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    s = np.arange(min(4.0, gone[-1] / 2), gone[-1], 4.0)
    p = np.c_[np.interp(s, gone, q[:, 0]), np.interp(s, gone, q[:, 1])]
    p = p[there[np.clip(((box[3] - p[:, 1]) / DOT).astype(int), 0, len(there) - 1), np.clip(((p[:, 0] - box[0]) / DOT).astype(int), 0, there.shape[1] - 1)]]
    p = p[~shapely.contains_xy(woods, p)] if len(p) else p
    if len(p) < 4:
        return of
    c = look(p).astype(float)
    if of == "gravel":
        return None if (c[:, 1] > 1.08 * c[:, 0]).mean() > 0.7 else of
    return "road_pale" if np.median(c.mean(1)) > 172 else of


def raster(shapes, box, size):
    """Numbers of the shapes from above, 1 for the first; the later lies on top."""
    from PIL import ImageDraw

    im = Image.new("I", (size[1], size[0]), 0)
    d = ImageDraw.Draw(im)
    for i, (_, p) in enumerate(shapes, 1):
        for one in getattr(p, "geoms", [p]):
            if one.geom_type == "Polygon" and not one.is_empty:
                d.polygon([((x - box[0]) / DOT, (box[3] - y) / DOT) for x, y in np.array(one.exterior.coords)[:, :2]], fill=i)
    return np.asarray(im)


# --- the open map ----------------------------------------------------------------------------------------------------
def number(text):
    try:
        return float(str(text).replace(",", ".").split()[0])
    except (ValueError, IndexError):
        return None


def of_the_map(road, box, decks):
    """Streets [(points, width, material, what)], fields and woods [(kind, shape)] of the open map; the tile's own road is none of them, and where a street goes over it on a bridge that is made by itself: `decks`."""
    data = json.loads((road.folder / "map.json").read_text())["elements"]
    room = shapely.box(box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1)
    free = shapely.difference(room, shapely.union_all(decks)) if decks else room
    streets, shapes = [], []
    for e in data:
        t, p = e.get("tags", {}), e.get("points")
        if e["type"] != "way" or not p or len(p) < 2:
            continue
        kind = t.get("highway")
        if kind in STREET and t.get("area") != "yes" and t.get("tunnel") != "yes":
            wide, of = STREET[kind]
            of = "gravel" if t.get("surface") in LOOSE or t.get("tracktype") in ("grade2", "grade3", "grade4", "grade5") else "road" if t.get("surface") else of
            q = shapely.intersection(shapely.LineString(p), free)
            for one in getattr(q, "geoms", [q]):
                if one.length > 4:
                    streets.append((np.array(one.coords)[:, :2], number(t.get("width")) or wide, of, kind))
        use = t.get("crop") or t.get("landuse") or t.get("natural")
        if use and len(p) > 3 and np.hypot(*np.subtract(p[0], p[-1])) < 1:
            q = shapely.make_valid(shapely.Polygon(p))
            q = shapely.intersection(q, room)
            if not q.is_empty:
                shapes.append((use, q))
    shapes.sort(key=lambda s: -s[1].area)
    return streets, shapes


WATER = {"river": 8.0, "canal": 8.0, "stream": 1.6, "ditch": 0.8, "drain": 0.8}  # metres wide, where neither the map nor a reader says it


def waters(road, box, seen, near=150.0):
    """Water of the open map: lakes and rivers as areas, and those that it has only as a line as wide as the map says, or as the reader's outlines on them are. A reader sees thirty metres to each side; the water goes on."""
    room, areas, lines = shapely.box(box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1), [], []
    for e in json.loads((road.folder / "map.json").read_text())["elements"]:
        t, p = e.get("tags", {}), e.get("points")
        if e["type"] != "way" or not p or len(p) < 2:
            continue
        if (t.get("natural") == "water" or t.get("waterway") == "riverbank" or t.get("landuse") in ("basin", "reservoir")) and len(p) > 3 and np.hypot(*np.subtract(p[0], p[-1])) < 1:
            areas.append(shapely.make_valid(shapely.Polygon(p)))
        elif t.get("waterway") in WATER and t.get("tunnel", "no") == "no" and t.get("intermittent") != "yes":
            lines.append((shapely.LineString(p), t))
    whole, seen, wide = shapely.union_all(areas), shapely.union_all(seen), []
    close = shapely.buffer(shapely.union_all([shapely.LineString(p["c"][::5]) for p in road.parts]), near)
    for line, t in lines:
        on = shapely.intersection(line, seen).length
        w = seen.area / shapely.intersection(shapely.union_all([q for q, _ in lines]), seen).length if on > 5 else number(t.get("width")) or WATER[t["waterway"]]
        rest = shapely.difference(shapely.intersection(line, close), whole)
        if rest.length > 1:
            wide.append(shapely.buffer(rest, min(w, 60.0) / 2, cap_style="flat", join_style="round"))
    return shapely.intersection(shapely.union_all([whole, *wide]), room)


def seen_from_afar(road, box, wind):
    """What the open map knows of high single things that one sees over the woods: wind turbines, as high as their tags say. They look into the `wind`, degrees clockwise from the north."""
    out = []
    for e in json.loads((road.folder / "map.json").read_text())["elements"]:
        t, p = e.get("tags", {}), e.get("at") or np.mean(e.get("points") or [[1e9, 1e9]], 0).tolist()
        if t.get("generator:source") == "wind" and box[0] < p[0] < box[2] and box[1] < p[1] < box[3]:
            hub = number(t.get("center_height") or t.get("height:hub")) or 100.0
            out.append({"what": "wind_turbine", "at": [*p, 0.0], "turn": wind, "high_m": hub + (number(t.get("rotor:diameter")) or 0.72 * hub) / 2})
    return out


# --- trees ------------------------------------------------------------------------------------------------------------
def where_the_laser_was(road, cell=8.0):
    """A function of places: did the points that were kept come so far?"""
    p = np.load(road.folder / "points.npz")
    x, y = p["x"][::20], p["y"][::20]
    lo = np.array([x.min(), y.min()]) - cell
    size = (np.ceil((np.array([x.max(), y.max()]) - lo) / cell) + 2).astype(int)
    on = np.zeros(size, bool)
    on[((x - lo[0]) / cell).astype(int), ((y - lo[1]) / cell).astype(int)] = True

    def seen(q):
        i = np.floor((q - lo) / cell).astype(int)
        ok = ((i >= 0) & (i < size)).all(1)
        i = np.clip(i, 0, size - 1)
        return ok & on[i[:, 0], i[:, 1]]

    return seen


def wood(road, s, shapes, box, seen, deep=70.0, each=4.2, wall=22.0, near=450.0):
    """Beyond the laser's reach a wood of the map goes on: as deep as one can see into it, trees as high as the high ones that were measured at its side. From outside a wood is a wall: in its first `wall` metres, where the road is
    `near`, the trees stand as close as they do; behind them only what stands out over them is needed. `seen(places)`: where the laser was; there it has the last word, for the map does not know of clearings."""
    line = cKDTree(np.concatenate([p["c"][::10] for p in road.parts]))
    rng = np.random.default_rng(11)
    got = np.array(s["trees"]) if s["trees"] else np.zeros((0, 5))
    known = cKDTree(got[:, :2]) if len(got) else None
    out = []
    for kind, p in shapes:
        if kind not in ("forest", "wood", "scrub"):
            continue
        a, b, c, d = p.bounds
        g = np.stack(np.meshgrid(np.arange(a, c, each), np.arange(b, d, each)), -1).reshape(-1, 2)
        g = g + rng.uniform(-0.35, 0.35, g.shape) * each
        g = g[~seen(g)]
        g = g[shapely.contains_xy(p, g)] if len(g) else g
        if not len(g):
            continue
        inside = shapely.distance(shapely.boundary(shapely.make_valid(p)), shapely.points(g))
        close = line.query(g)[0] < near
        g = g[rng.random(len(g)) < np.where((inside < wall) & close, 1.0, np.where(inside < deep, 0.42, 0.15))]
        if known is not None and len(g):
            g = g[known.query(g)[0] > 3.6]
        tall, wide = (4.0, 1.8) if kind == "scrub" else (20.0, 3.2)
        if known is not None and kind != "scrub":
            beside = got[shapely.distance(p, shapely.points(got[:, :2])) < 5]
            tall = float(np.percentile(beside[:, 2], 88)) if len(beside) > 20 else tall
        h = np.clip(rng.normal(tall, tall / 9, len(g)), tall * 0.65, tall * 1.25)
        out.append(np.c_[g, h, wide * h / tall, np.full(len(g), -1.0)])
    return np.concatenate([got, *out])


BUSH = -2.0  # in a tree's last number: this is one of the thicket
def seen_from_above(trees, picture, there, box):
    """Of the photo in five metres round each tree: how much of it is plants, their mean colour, and whether the photo reaches so far. Soil, roads and roofs are as red as they are green, or redder."""
    x, y = ((trees[:, 0] - box[0]) / DOT).astype(int), ((box[3] - trees[:, 1]) / DOT).astype(int)
    r = int(round(2.6 / DOT))
    x, y = np.clip(x, r, picture.shape[1] - r - 1), np.clip(y, r, picture.shape[0] - r - 1)
    n, total = np.zeros(len(trees)), np.zeros((len(trees), 3))
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            c = picture[y + i, x + j].astype(float)
            plant = c[:, 1] > 1.03 * c[:, 0]
            n += plant
            total += c * plant[:, None]
    return n / (2 * r + 1) ** 2, total / np.maximum(n, 1)[:, None], there[y, x]


GROW = {"needle": {"tree_spruce": 1}, "leaf": {"tree_beech": 2, "tree_broad": 1}, "bush": {"shrub": 1}}  # which models, and how often each; [trees] in the way's recipe says it for a place


def kinds_of_trees(trees, picture, there, box, grow):
    """What each tree is, a number into the names. From above, needles are dark and bluish, leaves are green: how much more green than blue is in five metres round a tree, and the line between the two where the high trees of this
    photo part best. Beyond the photo by lot, as often as within it. Which needle tree or leafy tree it is, no survey says: that goes by the recipe's shares, in clumps, as they grow."""
    grow = GROW | grow
    names = list(dict.fromkeys(n for some in grow.values() for n in some))
    high = trees[:, 2]
    leaves, colour, known = seen_from_above(trees, picture, there, box)
    green = colour[:, 1] - colour[:, 2]
    # Where the photo shows bare soil at a tree's foot, its neighbours say what it is.
    sure = known & (leaves > 0.4)
    if sure.any() and not sure.all():
        green[~sure] = green[sure][cKDTree(trees[sure, :2]).query(trees[~sure, :2])[1]]
    # Where a tree is only the map's, its place is made up: there the middle of its neighbours says more than the grass beside the wood.
    made_up = trees[:, 4] == -1
    if made_up.sum() > 40:
        q = trees[made_up, :2]
        tree = cKDTree(q)
        round_it = tree.query(q, 13)[1]
        # A tree with others on all its sides stands within; the photo round one at the rim shows the meadow, and it is of the kind its neighbours within are.
        deep = np.hypot(*(q[round_it[:, 1:]].mean(1) - q).T) < 0.3 * np.hypot(*(q[round_it[:, -1]] - q).T)
        if deep.sum() > 20:
            green[made_up] = np.median(green[made_up][deep][cKDTree(q[deep]).query(q, 9)[1]], 1)
    v = green[known & (high > 8)]
    rng = np.random.default_rng(3)
    if len(v) > 30:
        at = np.linspace(*np.percentile(v, [4, 96]), 60)
        part = lambda x: (v < x).mean() * (v >= x).mean() * (v[v < x].mean() - v[v >= x].mean()) ** 2 if (v < x).any() and (v >= x).any() else 0
        needle = green < max(at, key=part)
        share = needle[known & (high > 8)].mean()
    else:
        needle, share = np.zeros(len(trees), bool), 0.5
    needle = np.where(known, needle, rng.random(len(trees)) < share)
    out = np.zeros(len(trees), int)
    # Of two trees in one clump most are of one kind.
    clump = np.floor(trees[:, :2] / 24.0).astype(int) - np.floor(trees[:, :2].min(0) / 24.0).astype(int)
    lot = rng.random(clump.max(0) + 1)[clump[:, 0], clump[:, 1]]
    lot = np.where(rng.random(len(trees)) < 0.55, lot, rng.random(len(trees)))
    low = (high < 4.5) | (trees[:, 4] == BUSH)
    for of, on in (("bush", low), ("needle", ~low & needle & (high > 7)), ("leaf", ~low & ~(needle & (high > 7)))):
        some = list(grow[of])
        often, least, most = np.array([[*v, 0, 1e9][:3] if isinstance(v, list) else [v, 0, 1e9] for v in grow[of].values()], float).T
        # Each only as high as it grows; what is too high or too low for all is any of them.
        fits = (high[on, None] >= least) & (high[on, None] <= most) & (often > 0)
        odds = np.cumsum(np.where(fits.any(1, keepdims=True), fits, True) * often, 1)
        k = (lot[on, None] * odds[:, -1:] >= odds).sum(1)
        out[on] = np.array([names.index(n) for n in some])[np.minimum(k, len(some) - 1)]
    return out, names


# --- all of it --------------------------------------------------------------------------------------------------------
def a_house(ground, walls, paved):
    """A survey counts walls and bridges among its houses. Where somebody read a wall, that wall stands, and what the road goes under or over is no house."""
    p = shapely.make_valid(shapely.Polygon(np.array(ground)[:, :2]))
    if p.intersection(paved).area > 0.1 * p.area:
        return False
    thin = 2 * p.area / p.length < 1.5
    near = shapely.union_all([shapely.LineString(w).buffer(3.0 if thin else 1.6) for w in walls])
    return p.intersection(near).area < 0.5 * p.area


def beside_the_ends(road, bridges, stretches, ground, paved, most=40.0, step=2.0):
    """Where a road goes up to its bridge the ground beside it is already far below, and a bank pulled up to the road would stand there as a spike: from a little beyond the rim the ground keeps its own height, back to where it reaches the road's."""
    tree, out = cKDTree(ground[:, :2]), []
    for b in bridges:
        k = b["stretch"] - 1
        part = road.parts[k]
        for end, way in ((b["from"], -1), (b["to"], 1)):
            for side, cap, n in ((-1, b["caps"][0], "left"), (1, b["caps"][1], "right")):
                m = end + way * np.arange(0, most + step, step)
                m = m[(m >= part["from"]) & (m <= part["to"])]
                if len(m) < 2:
                    continue
                rim = stock.on(stretches[k][n], m)
                top = road.at(k, m, rim)[:, 2]
                there = ground[tree.query(road.at(k, m, rim + side * (cap + 2))[:, :2])[1], 2]
                low = top - there > 1.0
                many = len(m) if low.all() else int(np.argmin(low))
                if many < 1:
                    continue
                m, rim = m[: many + 1], rim[: many + 1]
                out.append(shapely.make_valid(shapely.Polygon(np.concatenate([road.at(k, m, rim + side * (cap + 0.3))[:, :2], road.at(k, m, rim + side * (cap + 12))[::-1, :2]]))))
    return [shapely.difference(shapely.union_all(out), shapely.buffer(paved, 1.0))] if out else []


def prepare(way, name):
    from way import Owner

    road = along.Road(way, name)
    s = json.loads((road.folder / "stock.json").read_text())
    names = [t["id"] for t in way.tiles()]
    owner = Owner(way)
    h = np.load(road.folder / "heights.npz")
    box = [float(v) for v in h["box"]]
    z = h["z"][::-1].astype("f8")  # row 0 in the south from here on
    z = z if float(h["cell"]) == 1.0 else stock_error(name)
    data, told = {}, {"tile": name, "way": way.id, "zero": road.zero.tolist(), "sources": way.about.get("sources", []), "place": on_earth(way.about["crs"], way.zero + road.zero) | ({"utc_offset": way.about["utc_offset"]} if "utc_offset" in way.about else {})}

    photo = squares.Photo(way.about["photo"], way.store / "photo")
    guides = road_guides(road, s, s["bridges"], photo, s.get("tunnels", []))
    for k, g in enumerate(guides):
        data[f"road_{k}"], data[f"road_{k}_tube"] = g["rows"], g["tube"]
    corner = np.array(box[:2])
    grounds = [shapely.make_valid(shapely.Polygon([road.at(g["stretch"] - 1, *q)[:2] for q in g["outline"]])) for g in s["grounds"]]
    water = waters(road, box, [p for p, g in zip(grounds, s["grounds"]) if g["what"] == "water"])
    if s["bridges"]:
        some = np.load(road.folder / "points.npz")
        z, holes = below_decks(road, s, z, corner, np.stack([some["x"], some["y"], some["z"]], 1)[some["kind"] == 2].astype(float))
    z, water = level_water(z, corner, water, holes if s["bridges"] else shapely.Polygon())
    tubes, z = tunnels(road, s, guides, z, corner, told)
    told["roads"] = len(guides)

    strokes = painted(road, s, way.about.get("paint", {}))
    told["paints"] = sorted({c for *_, c in strokes})
    for c in told["paints"]:
        some = [q for q in strokes if q[2] == c]
        data[f"paint_{c}"] = np.concatenate([p for p, *_ in some])
        data[f"paint_{c}_count"], data[f"paint_{c}_wide"] = np.array([len(p) for p, *_ in some]), np.concatenate([w for _, w, _ in some])

    told["walls"], told["things"] = [], []
    for i, w in enumerate(s["walls"] + verge.grown(road, s, way.about.get("grows", {}))):
        k = w["stretch"] - 1
        a, b = max(w["line"][0][0], road.parts[k]["from"]), min(w["line"][-1][0], road.parts[k]["to"])
        if b - a < 1:
            continue
        m = np.unique(np.r_[a, [q[0] for q in w["line"] if a < q[0] < b], np.arange(math.ceil(a / 10) * 10, b, 10.0), b])
        if "other_along" in w:
            w = w | {"other_along": [road.metre(k, q).tolist() for q in w["other_along"]]}
        for what, some in verge.broken(w, m, i):
            told["walls"] += rail(road, k, w | {"what": what}, some, [road.metre(k, q["along"]) for q in s["bridges"] if q["stretch"] == k + 1], [t for t in tubes if t.k == k])
    for t in s["things"] + verge.closed(road, s, way.about.get("ends", {})):
        k = t["stretch"] - 1
        m = float(road.metre(k, t["at"][0]))
        if not road.parts[k]["from"] <= m <= road.parts[k]["to"]:
            continue
        p = road.at(k, m, t["at"][1])
        i = int(np.clip(np.searchsorted(road.parts[k]["m"], m), 0, len(road.parts[k]["m"]) - 1))
        ahead = road.parts[k]["ahead"][i]
        turn = math.degrees(math.atan2(ahead[0], ahead[1])) + float(t.get("turn", 180.0))  # clockwise from the north
        told["things"].append({"what": worded(t, way.about.get("worded", [])), "at": p.round(3).tolist(), "turn": round(turn % 360, 2), **{n: t[n] for n in ("size", "up_m", "high_m") if n in t}, "stretch": k + 1, "metre": m, "off": t["at"][1]}
                              | next(({"in": True, "up_m": t.get("up_m", 0.0) + float(q.step(m, t["at"][1]))} for q in tubes if q.k == k and q.inside(m, t["at"][1])), {}))
    bare = lambda q: nearest(z, np.array(box[:2]), np.asarray(q, float))
    own_bridges(road, s, guides, bare, told)
    free, ends = [], []
    for b in told["bridges"]:
        k, st = b["stretch"] - 1, s["stretches"][b["stretch"] - 1]
        for a_, e_, more, to in ((b["from"] + 0.05, b["to"] - 0.05, 12, free), (b["from"] - 4, b["to"] + 4, 0, ends)):
            m = np.linspace(a_, e_, max(12, round((e_ - a_) / 10)))
            to.append(shapely.Polygon(np.concatenate([road.at(k, m, stock.on(st["left"], m) - more)[:, :2], road.at(k, m, stock.on(st["right"], m) + more)[::-1, :2]])))
    bridges_over(road, s, bare, told)
    decks = decks_of(road, s, told)
    told["things"] += seen_from_afar(road, box, float(way.about.get("wind_from", 250.0)))
    streets, shapes = of_the_map(road, box, [shapely.Polygon(over.footprint({"line": one["street"], "wide": one["wide"]}, 1.0)) for one in told["overs"]])
    streets = [one for q in streets for one in tunnel.stays_out(q, tubes)]
    own_line = np.concatenate([p["c"][::2] for p in road.parts])

    # How far a place is from the asphalt.
    rims, polygons = [], []
    for k, part in enumerate(road.parts):
        m, st = part["m"], s["stretches"][k]
        a, b = (road.at(k, m, stock.on(st[n], m))[:, :2] for n in ("left", "right"))
        polygons.append(shapely.make_valid(shapely.Polygon(np.concatenate([a, b[::-1]]))))
        rims += [a, b]
    paved = shapely.union_all(polygons)
    for w in told["walls"]:
        if w["what"] in way.about.get("looks_to", {}):
            w["faces"] = looks_to(w["line"], polygons[w["stretch"] - 1], way.about["looks_to"][w["what"]])
    tree = cKDTree(np.concatenate(rims))
    shapely.prepare(paved)

    def near(q):
        d = tree.query(q, distance_upper_bound=500)[0]
        d = np.where(np.isfinite(d), d, 500.0)
        d[shapely.contains_xy(paved, q)] = -1
        return d

    me = names.index(name)
    corner = np.array(box[:2])
    if (np.mod(corner + road.zero, BLOCK) != 0).any():  # the squares of all tiles lie on one lattice
        skip = np.mod(-(corner + road.zero), BLOCK).astype(int)
        z, corner = z[skip[1] :, skip[0] :], corner + skip
    z = far.filled(way, z, corner + road.zero)
    land = ground_mesh(z, corner, near, lambda q: owner.of(q + road.zero) == me)
    level = lambda q: between(z, corner, q)
    tube_of = np.full(len(land["points"]), -1)
    if tubes:
        land, tube_of = tunnel.cut(land, [(t.outline(), tunnel.laid(t, t.over)) for t in tubes], level)
    for k, v in land.items():
        data["land_" + k] = v
    within = lambda of: shapely.contains_xy(shapely.union_all(of), land["points"][:, :2]) if of else np.zeros(len(land["points"]), bool)
    data["land_free"], data["land_under"] = within(free), within(ends)
    data["land_free"] |= within(beside_the_ends(road, told["bridges"], s["stretches"], land["points"], paved))
    # Beside a tunnel and over it the ground is what was measured; another road that comes close there still has its own.
    in_tubes = shapely.union_all([t.outline() for t in tubes])
    data["land_free"] = np.where((tube_of >= 0) | within([shapely.difference(shapely.union_all([t.outline(tunnel.BESIDE) for t in tubes]), shapely.buffer(shapely.difference(paved, shapely.union_all([t.outline(3.0, 4.0) for t in tubes])), 8.0))] if tubes else []), 2.0, data["land_free"])
    print(f"  ground: {len(land['count'])} faces, {land['mine'].sum()} of them this tile's own")
    # What passes below a bridge goes on below it.
    laid = shapely.difference(paved, shapely.union_all([in_tubes, *(p for (p, _), _ in zip(decks, told["bridges"]))]))
    beside = [shapely.difference(p, laid) for p in [water, *(tunnel.below(p, tubes) for p in grounds)]]
    told["grounds"] = ["water", *(g["what"] for g in s["grounds"])]
    for i, (p, n, c) in enumerate(sheets(land, list(beside), [v for g in guides for v in g["verges"]])):
        data[f"ground_{i}"], data[f"ground_{i}_corners"], data[f"ground_{i}_count"] = p, n, c

    lo, hi = land["points"][:, :2].min(0), land["points"][:, :2].max(0)
    beyond = far.round_about(way, [*(lo + road.zero), *(hi + road.zero)])
    beyond["points"][:, :2] -= road.zero
    # The world's heights and the survey's lie some metres apart; at the tile's rim they meet, or it lies a little deeper.
    edge = beyond["off"] < 1
    at_rim = nearest(z, corner, np.clip(beyond["points"][:, :2], lo, hi))
    beyond["points"][:, 2] = np.where(edge, at_rim - 0.3, beyond["points"][:, 2] - 4 * np.exp(-beyond["off"] / 600))
    beyond = far.crowns(beyond)
    for k in ("points", "faces", "kind"):
        data["far_" + k] = beyond[k]
    told["far_kinds"] = far.KINDS
    told["sources"] = told["sources"] + far.SOURCES

    folder = road.folder / "build"
    folder.mkdir(exist_ok=True)
    picture, there = colours(way, road, shapes, box, shapely.difference(shapely.buffer(paved, 1.2), in_tubes), photo)
    told["ground"] = {"box": box, "file": "ground.jpg"}
    told["pictures"] = str((way.file.parent / f"{way.id}.models" / "textures").resolve())  # photographs of surfaces, for looks.py
    look_down = lambda q: picture[np.clip(((box[3] - q[:, 1]) / DOT).astype(int), 0, len(picture) - 1), np.clip(((q[:, 0] - box[0]) / DOT).astype(int), 0, picture.shape[1] - 1)]

    all_trees = wood(road, s, shapes, box, where_the_laser_was(road))
    rows = planted(road, s.get("planted", []))
    told["things"] += [{"what": q["what"], "at": q["at"].round(3).tolist(), "turn": round(q["turn"] % 360, 2)} for q in rows if not q["tree"]]
    said_so = [shapely.buffer(shapely.Polygon([road.at(q["stretch"] - 1, *v)[:2] for v in q["outline"]]), 12.0) for q in s.get("planted", [])]
    rules = way.about.get("crops", {})
    rims = [shapely.buffer(shapely.LineString(np.array(w["line"])[:, :2]), 22.0) for w in told["walls"] if w["what"] in {r.get("rim") for r in rules.values()}]
    in_rows = crops(shapes, rules, shapely.union_all([*said_so, *rims, shapely.buffer(paved, 14.0)]), lambda p: green_part(p, picture, there, box))
    told["things"] += [{"what": q["what"], "at": [*q["at"].round(3).tolist(), 0.0], "turn": round(q["turn"] % 360, 2)} for q in in_rows]
    if in_rows:
        print(f"  fields with frames or rows: {len(in_rows)} pieces")
    all_trees = all_trees[~frames(all_trees, shapes, rules)]
    if s.get("bushes"):
        low = np.array(s["bushes"])
        all_trees = np.concatenate([all_trees, np.c_[low, np.full(len(low), BUSH)]])
    grow = dict(way.about.get("trees", {}))
    all_trees = grown(all_trees, grow.pop("grown_m", 0.0))
    told["tints"] = grow.pop("tints", {})
    said = [q for q in rows if q["tree"]]
    if said:
        all_trees = np.concatenate([all_trees, [[*q["at"][:2], q["high"], 0.22 * q["high"], 5.0] for q in said]])

    houses = json.loads((road.folder / "houses.json").read_text()) if (road.folder / "houses.json").is_file() else []
    houses = [q for q in houses if a_house(q["ground"], [np.array(w["line"])[:, :2] for w in told["walls"] if "grown" not in w], shapely.difference(paved, in_tubes))]
    told["houses"] = [{"roofs": q["roofs"], "foot": float(np.min(np.array(q["ground"])[:, 2])), "kind": q["kind"], "colour": None} for q in houses]
    data["panels"] = fronts.dress(houses, own_line, way.about.get("houses", {}).get("uses"))
    for one, q in zip(told["houses"], houses):
        one["wall"] = q["wall"]
    woods = shapely.union_all([p for kind, p in shapes if kind in ("forest", "wood", "scrub")])
    streets = [(q, w, as_seen(q, of, look_down, there, box, woods), kind) for q, w, of, kind in streets]
    streets = [q for q in streets if q[2]]
    data["streets"] = np.concatenate([q for q, *_ in streets]) if streets else np.zeros((0, 2))
    data["streets_count"] = np.array([len(q) for q, *_ in streets])
    data["streets_wide"] = np.array([w for _, w, *_ in streets])
    told["streets_of"], told["streets_kind"] = [of for *_, of, _ in streets], [k for *_, k in streets]
    for one in told["houses"]:
        q = np.concatenate([np.array(r)[:-1, :2] * 0.6 + np.array(r)[:-1, :2].mean(0) * 0.4 for r in one["roofs"]])
        one["colour"] = np.median(look_down(q), 0).round().tolist()
    # The map draws a wood's edge in straight lines; the photo has the last word where a field is.
    plants, _, known = seen_from_above(all_trees, picture, there, box)
    all_trees = all_trees[~((all_trees[:, 4] == -1) & known & (plants < 0.35))]
    for t in tubes:  # on a bare lid nothing grows
        all_trees = all_trees[~shapely.contains_xy(shapely.union_all(t.before), all_trees[:, :2])]
        on = shapely.contains_xy(t.outline(0.5), all_trees[:, :2])
        on[on] = ~tunnel.laid(t, t.over)(all_trees[on, :2])[1]
        all_trees = all_trees[~on]
    under_them = under_decks(all_trees, decks, bare)
    all_trees = all_trees[~under_them]
    if not water.is_empty:
        all_trees = all_trees[~shapely.contains_xy(water, all_trees[:, :2])]
    data["trees"] = all_trees
    print(f"  trees: {len(all_trees)}, {(all_trees[:, 4] == -1).sum()} of them beyond the laser's reach by the map's woods, {(all_trees[:, 4] == BUSH).sum()} bushes; {under_them.sum()} left out that would grow through a bridge")
    data["trees_kind"], told["trees_of"] = kinds_of_trees(all_trees, picture, there, box, grow)
    Image.fromarray(floor_of_woods(picture, all_trees, box)).save(folder / "ground.jpg", quality=88)
    for i, q in enumerate(reversed(said), 1):
        if q["what"] in told["trees_of"]:
            data["trees_kind"][-i] = told["trees_of"].index(q["what"])
    print("  trees: " + ", ".join(f"{(data['trees_kind'] == i).sum()} {n}" for i, n in enumerate(told["trees_of"])))
    # The driver's seat: every 250 m in the middle of the right lane.
    told["seats"] = []
    for k, part in enumerate(road.parts):
        for m in np.arange(part["from"] + 20, part["to"] - 100, 250.0):
            off = float(np.interp(m, part["m"], part["lanes_right"])) - 1.9
            told["seats"].append({"name": f"{k + 1} at {m:.0f}", "eye": road.at(k, m, off).round(3).tolist(), "aim": road.at(k, m + 80, off).round(3).tolist()})
    data["line"] = own_line
    np.savez(folder / "lay.npz", **data)
    (folder / "lay.json").write_text(json.dumps(told))
    return folder


def rail(road, k, w, m, bridges, tubes=()):
    """A wall or rail as it is laid: at an end that goes down into the ground (`ends`, "down") it sinks over its last `down_m` metres, and what of it runs over a bridge of the road is a piece of its own."""
    a, b = m[0], m[-1]
    down, deep = float(w.get("down_m", 12.0)), float(w.get("high_m", 0.75))
    ends = [e if abs(q[0] - v) < 0.5 else "on" for e, q, v in zip(w.get("ends", ["on", "on"]), (w["line"][0], w["line"][-1]), (a, b))]  # an end that lies in the next tile is none here
    sunk = lambda x: -deep * max(max(0.0, 1 - (x - a) / down) if ends[0] == "down" else 0.0, max(0.0, 1 - (b - x) / down) if ends[1] == "down" else 0.0)
    cuts = [(max(a, p), min(b, q)) for p, q in bridges if min(b, q) - max(a, p) > 4] if w["what"].startswith("guard_rail") else []
    # What stands in a tunnel is a piece of its own too: it asks the road there and not the hill.
    fine = np.arange(a, b, 0.5)
    here = np.zeros(len(fine), bool)
    for t in tubes:
        here |= t.inside(fine, stock.on(w["line"], fine), 0.6)  # and a step before its mouth, whose wall it would climb
    mouths = (fine[np.flatnonzero(np.diff(here.astype(int)))] + 0.25).tolist()
    more = [v for e, v in zip(ends, (a + down, b - down)) if e == "down" and a < v < b] + [v for c in cuts for v in c] + mouths
    m = np.unique(np.r_[m, more])
    at = [a, *sorted({float(v) for v in [*(v for c in cuts for v in c), *mouths] if a < v < b}), b]
    out = []
    for p, q in zip(at, at[1:]):
        x = np.unique(np.r_[p, m[(m > p) & (m < q)], q])  # cut where the bridge begins, not at the last whole step before it
        one = {"what": w["what"], "line": road.at(k, x, stock.on(w["line"], x)).round(3).tolist(), **{n: w[n] for n in ("faces", "high_m", "ends", "grown") if n in w}, "stretch": k + 1, "from": float(p), "to": float(q)}
        if "down" in ends:
            one["lift"] = [round(sunk(v), 3) for v in x]
        if any(c[0] - 0.01 <= p and q <= c[1] + 0.01 for c in cuts):
            one["on"] = "bridge"
        if len(fine) and here[np.abs(fine - (p + q) / 2).argmin()]:
            one["in"] = True
            lift = np.max([t.step(x, stock.on(w["line"], x)) for t in tubes], 0)
            one["lift"] = (np.array(one.get("lift", 0.0)) + lift).round(3).tolist()
        out.append(one)
    return out


def under(road, s, bridge, each=32.0):
    """Where a long bridge of the road stands, where nobody has said it: every `each` metres or so, and not on the asphalt of what goes through below. `piers` of its entry says it: at each of these metres and nowhere else.
    [(metre, [east, north, height of the deck], turn, width of the asphalt)]"""
    k = bridge["stretch"] - 1
    a, b = (float(v) for v in road.metre(k, bridge["along"]))
    said = bridge.get("piers")
    if said is None and b - a < 1.5 * each:
        return []
    paved, st, out = verge.pavings(road, s), s["stretches"][k], []
    for m in np.linspace(a, b, round((b - a) / each) + 1)[1:-1] if said is None else road.metre(k, said):
        for m in m + (np.array([0, 4, -4, 8, -8, 12, -12, 16, -16]) if said is None else np.zeros(1)):
            l, r = (float(stock.on(st[side], np.array([m]))[0]) for side in ("left", "right"))
            wide = np.linspace(l - 1, r + 1, 9)
            if said is not None or not verge.elsewhere(paved, k, np.full(9, m), road.at(k, np.full(9, m), wide)[:, :2]).any():
                c, d = road.at(k, m, (l + r) / 2), road.at(k, m + 1, (l + r) / 2)[:2] - road.at(k, m - 1, (l + r) / 2)[:2]
                out.append((float(m), c.round(3).tolist(), math.degrees(math.atan2(d[0], d[1])), round(r - l, 2)))
                break
    return out


def nearest_to(z, corner):
    """The ground at places, as `nearest` has it."""
    return lambda q: nearest(z, corner, np.asarray(q, float))


def between(z, corner, q):
    """The ground at places, between the four metres round each."""
    q = np.clip(np.asarray(q, float) - corner, 0, np.array(z.shape[::-1]) - 1.001)
    i, t = np.floor(q).astype(int), q - np.floor(q)
    row = lambda j: z[j, i[:, 0]] * (1 - t[:, 0]) + z[j, i[:, 0] + 1] * t[:, 0]
    return row(i[:, 1]) * (1 - t[:, 1]) + row(i[:, 1] + 1) * t[:, 1]


def tunnels(road, s, guides, z, corner, told, points=None):
    """The road's tunnels: what each is made of and where it lies. What the survey took for a bridge or a building on one of them is ground from here on. `points`: the laser's, if they are not to be read from the road's folder. -> [`tunnel.Tube`], the heights."""
    told["tunnels"], out = [], []
    for t in s.get("tunnels", []):
        k, part = t["stretch"] - 1, road.parts[t["stretch"] - 1]
        said = [float(v) for v in road.metre(k, t["along"])]
        a, b = max(said[0], part["from"]), min(said[1], part["to"])
        if b - a < 3:
            continue
        st = s["stretches"][k]
        rims = lambda m, st=st: (stock.on(st["left"], m), stock.on(st["right"], m))
        m = np.linspace(a, b, 20)
        wide = float(np.median(rims(m)[1] - rims(m)[0]))
        if points is None:
            some = np.load(road.folder / "points.npz")
            points = {n: some[n] for n in ("x", "y", "z", "kind")}
        # Once with a lid as they mostly are, to find what lies on it, and then as it fits below that.
        tube = tunnel.Tube(road, k, a, b, rims, tunnel.made(t, wide, b - a))
        lifted = tunnel.built_over(points, tube)
        j, i = np.nonzero(raster_near(tube.outline(tunnel.BESIDE), z, corner))
        q = np.c_[i, j] + corner
        up = lifted(q)
        ok = np.isfinite(up)
        z = z.copy()
        z[j[ok], i[ok]] = np.maximum(z[j[ok], i[ok]], up[ok])
        ground = nearest_to(z, corner)
        least, most = tunnel.cover(road, k, a, b, rims, ground)
        tube.how = how = tunnel.made(t, wide, b - a, least)
        ends = [v > part["from"] + 1 if i == 0 else v < part["to"] - 1 for i, v in enumerate((a, b))]
        out.append(tube)
        out[-1].over = lambda q, z=z: between(z, corner, q)  # what lies over it, before the ways to its mouths are cleared
        z, tube.before = tunnel.before(tube, z, corner, ends)
        told["tunnels"].append({"stretch": k + 1, "from": a, "to": b, "along": np.interp([a, b], guides[k]["metres"], guides[k]["gone"]).round(2).tolist(), "mouths": tunnel.mouths(tube, ground, ends), **how})
        print(f"  the road's tunnel, metre {a:.0f} to {b:.0f}: {how['shape']}, {how['high']:.1f} m high, " + (f"{least:.1f} to {most:.1f} m from the road up to what lies over it" if least else "nothing lies over it"))
    return out, z


def below_decks(road, s, z, corner, seen, beside=1.0, together=12.0):
    """Below the road's own bridges nobody saw the ground, and many a survey fills the hole from bank to bank, up to the road. There it goes on as it lies on one side of the bridge and on the other, along the way that what goes through takes, however
    askew; at both ends a bank rises to the road. It only ever gets lower. Decks side by side count as one. `seen`: the laser's points on the ground; some surveys call the deck itself so. -> the heights, and the shape of all such decks."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree

    decks = []
    for b in s["bridges"]:
        k, st = b["stretch"] - 1, s["stretches"][b["stretch"] - 1]
        a, e = (float(v) for v in road.metre(k, b["along"]))
        m, caps = np.linspace(a, e, max(6, round(e - a) // 3)), b.get("caps", [1.0, 1.0])
        l, r = stock.on(st["left"], m) - caps[0], stock.on(st["right"], m) + caps[1]
        decks.append((k, a, e, shapely.make_valid(shapely.Polygon(np.concatenate([road.at(k, m, l)[:, :2], road.at(k, m, r)[::-1, :2]])))))
    out, holes = z.copy(), []
    for one in shapely.get_parts(shapely.buffer(shapely.union_all([d[3] for d in decks]), together / 2, join_style="mitre")):
        k, a, e, _ = max((d for d in decks if d[3].intersects(one)), key=lambda d: d[2] - d[1])
        hole = shapely.union_all([d[3] for d in decks if d[3].intersects(one)])
        hole = shapely.make_valid(shapely.buffer(shapely.buffer(hole, together / 2, join_style="mitre"), -together / 2, join_style="mitre"))
        holes.append(hole)
        j, i = np.nonzero(raster_near(shapely.buffer(hole, 2.5), z, corner))  # the survey's deck is a little wider than ours
        m, off = road.of(k, np.c_[i, j] + corner)
        ok = shapely.contains_xy(shapely.buffer(hole, 0.5), np.c_[i, j] + corner) | ((m > a) & (m < e))
        i, j, m, off = i[ok], j[ok], m[ok], off[ok]
        q = np.c_[i, j] + corner
        if len(q) < 9 or e - a < 3:
            continue
        lo, hi = float(off.min()) - beside, float(off.max()) + beside
        t = np.arange(a - 40, e + 40.5, 1.0)
        top = lambda v: road.at(k, np.clip(v, a, e), 0.0)[..., 2]
        side = lambda x: gaussian_filter1d(np.min([nearest(z, corner, road.at(k, t, x + d)[:, :2]) for d in (-1.0, 0.0, 1.0)], 0), 1.0) - top(t)
        left, right = side(lo), side(hi)
        if not np.isfinite(left + right).all():
            continue  # beyond what was surveyed
        # How much further along it leaves than it comes in: where both sides look most alike.
        far = int(min(1.3 * (hi - lo), 0.8 * (e - a) + 20, 60))
        inner = (t >= a - 5) & (t <= e + 5)
        miss = {d: np.mean(np.abs(left[inner] - np.interp(t[inner] + d, t, right)) + np.abs(np.interp(t[inner] - d, t, left) - right[inner])) + 0.004 * abs(d) for d in range(-far, far + 1)}
        d = min(miss, key=miss.get)
        u = np.clip((off - lo) / (hi - lo), 0, 1)
        low = (1 - u) * np.interp(m - u * d, t, left) + u * np.interp(m + (1 - u) * d, t, right)
        # The bank at its ends comes down from below the deck.
        steep = max(1.0, -float(low.min()) / max(0.2 * (e - a), 1.0))
        into = np.zeros(len(q))
        for k_, a_, e_, shape in decks:
            if shape.intersects(one):
                m_ = road.of(k_, q)[0]
                into = np.maximum(into, np.minimum(m_ - a_, e_ - m_))
        low = np.maximum(low, -1.0 - steep * into)
        near = seen[((seen[:, :2] > q.min(0) - 2) & (seen[:, :2] < q.max(0) + 2)).all(1)]
        near = near[near[:, 2] < top(road.of(k, near[:, :2])[0]) - 1.2] if len(near) else near
        blind = cKDTree(near[:, :2]).query(q, distance_upper_bound=1.0)[0] > 1.0 if len(near) else np.ones(len(q), bool)
        new = top(m) + low
        blind |= z[j, i] > top(m) - 1.2  # that is the deck
        out[j[blind], i[blind]] = np.minimum(z[j[blind], i[blind]], new[blind])
    return out, shapely.union_all(holes)


def level_water(z, corner, water, decks, pipe=1.5):
    """Water lies level from bank to bank: where it is, the ground is as low as the lowest of it some metres round. What the map draws of it over a bank's foot goes below the bank. Where it would have to go through a bank and nothing bridges it, it is
    in a pipe, and there is no water to be seen. `decks`: the shape of the bridges. -> the heights, the water."""
    from scipy.ndimage import gaussian_filter, grey_erosion

    out, gone = z.copy(), []
    for one in shapely.get_parts(water):
        reach = int(np.clip(2.6 * one.area / max(one.length, 1), 4, 20))
        a, b, c, d = one.bounds
        x0, y0 = (max(int(v) - 2 * reach, 0) for v in (a - corner[0], b - corner[1]))
        x1, y1 = min(int(c - corner[0]) + 2 * reach, z.shape[1]), min(int(d - corner[1]) + 2 * reach, z.shape[0])
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        at = corner + (x0, y0)
        part, on = z[y0:y1, x0:x1], raster_near(shapely.buffer(one, 1.2), z[y0:y1, x0:x1], at) & np.isfinite(z[y0:y1, x0:x1])
        if not on.any():
            continue  # with a metre round it, so that no edge of the water climbs its bank
        even = lambda v, wide: gaussian_filter(np.where(on, v, 0.0), wide) / np.maximum(gaussian_filter(on.astype(float), wide), 1e-6)
        low = np.minimum(part, even(grey_erosion(np.where(on, part, 1e6), size=(2 * reach + 1,) * 2, mode="nearest"), reach / 2))
        hidden = on & (even((part - low > pipe).astype(float), 2.0) > 0.7) & ~raster_near(shapely.buffer(decks, 4.0), part, at)
        out[y0:y1, x0:x1] = np.where(on & ~hidden, np.minimum(low, out[y0:y1, x0:x1]), out[y0:y1, x0:x1])
        j, i = np.nonzero(hidden)
        gone.append(shapely.union_all(shapely.box(i + at[0] - 1, j + at[1] - 1, i + at[0] + 1, j + at[1] + 1)))
    return out, shapely.difference(water, shapely.union_all(gone))


def raster_near(shape, z, corner):
    """Which metres of the heights lie in a shape."""
    on = np.zeros(z.shape, bool)
    if shape.is_empty:
        return on
    a, b, c, d = shape.bounds
    x, y = np.arange(max(0, int(a - corner[0])), min(z.shape[1], int(c - corner[0]) + 2)), np.arange(max(0, int(b - corner[1])), min(z.shape[0], int(d - corner[1]) + 2))
    if len(x) and len(y):
        g = np.stack(np.meshgrid(x + corner[0], y + corner[1]), -1)
        on[y[0] : y[-1] + 1, x[0] : x[-1] + 1] = shapely.contains_xy(shape, g.reshape(-1, 2)).reshape(g.shape[:2])
    return on


def own_bridges(road, s, guides, bare, told):
    """The road's own bridges: what each is made of, what it stands on, and the walls beside the road where the bank falls away at its ends."""
    told["bridges"], told["pillars"], told["blocks"] = [], [], []
    seen = [q for q in s.get("pillars", [])]  # somebody saw these from below, on the road that goes through
    for b in s["bridges"]:
        k, st = b["stretch"] - 1, s["stretches"][b["stretch"] - 1]
        a, e = (float(v) for v in road.metre(k, b["along"]))
        caps = b.get("caps", [1.0, 1.0])
        m = np.linspace(a, e, max(5, round((e - a) / 4)))
        left, right = stock.on(st["left"], m), stock.on(st["right"], m)
        top = road.at(k, m, (left + right) / 2)
        # Some surveys go on over a small bridge as if it were ground; what lies below it shows beside its rims.
        gap = float(np.percentile(top[:, 2] - np.min([bare(road.at(k, m, v)[:, :2]) for v in ((left + right) / 2, left - caps[0] - 2, right + caps[1] + 2)], 0), 80))
        line, wide = top[:, :2], float(np.median(right - left)) + sum(caps)
        here = [q for q in seen if np.hypot(*(line - q[:2]).T).min() < wide / 2 + 2 and abs(q[2] - top[np.hypot(*(line - q[:2]).T).argmin(), 2]) < 2]
        stands = [q for q in under(road, s, b) if not any(np.hypot(q[1][0] - h[0], q[1][1] - h[1]) < 14 for h in here)]
        at = [q[0] - a for q in stands] + [float(road.of(k, np.array([h[:2]]))[0][0]) - a for h in here]
        # Of the roads below it the highest has the least room.
        less = [gap]
        for j, o in enumerate(road.parts):
            i, n = o["tree"].query(top[:, :2])
            on = (i < 6) & (top[:, 2] - o["up"][n] > 3)
            less += (top[on, 2] - o["up"][n[on]]).tolist()
        deck = spans.made(b, wide, e - a, at, min(less), gap)
        side = (caps[1] - caps[0]) / 2
        for q in stands:
            t = math.radians(q[2])
            p = [q[1][0] + side * math.cos(t), q[1][1] - side * math.sin(t), q[1][2]]
            told["pillars"] += spans.posts(p, q[2], q[3] + sum(caps), deck, b, q[1][2] - float(bare(np.array([p[:2]]))[0]))
        for h in here:
            told["pillars"] += spans.posts(h[:3], h[3], wide, deck, b, h[2] - float(bare(np.array([h[:2]]))[0]))
        told["bridges"].append({"stretch": k + 1, "from": a, "to": e, "along": np.interp([a, e], guides[k]["metres"], guides[k]["gone"]).round(2).tolist(), "caps": caps, "gap": round(gap, 1), **deck})
        for end, way in ((a, -1), (e, 1)):
            v = end + way * np.arange(0, 16.1, 1.0)
            v = v[(v >= road.parts[k]["m"][0]) & (v <= road.parts[k]["m"][-1])]
            rims = [(stock.on(st["left"], v), -1, caps[0]), (stock.on(st["right"], v), 1, caps[1])]
            falls = [road.at(k, v, r)[:, 2] - bare(road.at(k, v, r + s_ * (c + 0.7))[:, :2]) > 1.2 for r, s_, c in rims]
            n = max((int(np.argmin(f)) if not f.all() else len(f)) for f in falls)
            if n >= 2 and gap > 2:
                w = v[: n + 1]
                told["blocks"].append({"line": road.at(k, w, 0.0).round(3).tolist(), "stretch": k + 1, "along": np.interp(sorted([w[0], w[-1]]), guides[k]["metres"], guides[k]["gone"]).round(2).tolist(), "caps": caps, "deep": round(gap + 2, 1)})
    if told["bridges"]:
        print("  the road's bridges: " + "; ".join(f"metre {b['from']:.0f} to {b['to']:.0f} {b['deck']} {b['deep']:.1f} m deep, {b['gap']:.0f} m over the ground" for b in told["bridges"]))


def bridges_over(road, s, bare, told):
    """Bridges over the road: the deck between its walls, what it stands on in between, and at both ends the solid piece over which its street comes from the bank."""
    told["overs"] = []
    for one in s.get("overs", []):
        q = np.array(one["line"])
        found, cut, solid = np.array(one.get("found", q)), one.get("cut", False), []
        piers = list(one["piers"])
        for end in (0, -1):
            tail = found if end == -1 else found[::-1]
            back = tail[::-1]
            d = tail[-1, :2] - tail[0, :2]
            more = tail[((tail[:, :2] - q[end, :2]) @ d) > 0.5]
            made = spans.bank(q, one["wide"], bare, end, more=np.concatenate([q[end][None], more]) if len(more) else ())
            if made is False and cut and len(more):  # behind the wall that was named it is still open: a pillar stands there, and the deck goes on
                gone = float(np.hypot(*np.diff(more[:, :2], axis=0).T).sum() + np.hypot(*(more[0, :2] - q[end, :2]))) if end == 0 else 0.0
                piers = [v + gone for v in piers] + [gone] if end == 0 else piers + [float(spans.along(q)[-1])]
                q = np.concatenate([more[::-1], q]) if end == 0 else np.concatenate([q, more])
                made = spans.bank(q, one["wide"], bare, end)
            solid.append(made if made is not None and made is not False else None)
        gone = spans.along(q)
        at = np.linspace(0, gone[-1], max(3, math.ceil(gone[-1] / 6) + 1))
        line = np.stack([np.interp(at, gone, q[:, k]) for k in range(3)], 1)
        d = np.gradient(line[:, :2], axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        heading = lambda v: math.degrees(math.atan2(np.interp(v, at, d[:, 0]), np.interp(v, at, d[:, 1])))
        lanes, rows = [], []
        for k, part in enumerate(road.parts):
            i, m = part["tree"].query(line[:, :2])
            if i.min() < 12:
                n = int(m[i.argmin()])
                lanes.append((float(i.min()), math.degrees(math.atan2(*part["ahead"][n])), float(np.interp(0, [0], [line[i.argmin(), 2] - part["up"][n]]))))
        below, free = (min(lanes)[1], min(v[2] for v in lanes)) if lanes else (heading(gone[-1] / 2) + 90, None)
        deck = spans.made(one, one["wide"], gone[-1], piers, free, free)
        skew = spans.skewed(heading(gone[-1] / 2), below)
        for v in piers:
            p = [float(np.interp(v, at, line[:, k])) for k in range(3)]
            rows += spans.posts(p, heading(v), one["wide"], deck, one, p[2] - float(bare(np.array([p[:2]]))[0]), below)
        blocks = [np.asarray(v) for v in solid if v is not None]
        # Its street runs over all of it and lies down on the ground behind.
        street = line
        for end, v in zip((0, -1), solid):
            tail = street if end == -1 else street[::-1]
            tail = spans.goes_on(np.concatenate([tail, v[1:]]) if v is not None else tail, bare)
            street = tail if end == -1 else tail[::-1]
        # Railings stay a hand's breadth inside its rims, so that they never drop past the slab onto the ground below.
        rail = np.concatenate([*([solid[0][:0:-1]] if solid[0] is not None else []), line, *([solid[1][1:]] if solid[1] is not None else [])])
        far = spans.along(rail)
        half = max(one["wide"] / 2 - 0.25, 0.2)
        rims = []
        for side in (-1, 1):
            shift = side * half * skew
            v = np.linspace(max(0.25, 0.25 + shift if solid[0] is None else 0.25), min(far[-1] - 0.25, far[-1] - 0.25 + shift if solid[1] is None else far[-1] - 0.25), max(3, math.ceil(far[-1] / 4)))
            c = np.stack([np.interp(v, far, rail[:, k]) for k in range(3)], 1)
            t = np.gradient(c[:, :2], axis=0)
            t /= np.linalg.norm(t, axis=1)[:, None]
            rims.append((c + side * half * np.c_[t[:, 1], -t[:, 0], np.zeros(len(t))]).round(3).tolist())
        told["overs"].append({"line": line.round(3).tolist(), "street": street.round(3).tolist(), "wide": one["wide"], "walls": one.get("walls", 3.0), "rims": rims, "posts": rows, "skew": round(skew, 3), "free": free, **deck,
                              "blocks": [{"line": v.round(3).tolist(), "deep": round(float((v[:, 2] - bare(v[:, :2])).max()) + 2, 1)} for v in blocks]})


def decks_of(road, s, told):
    """Every deck as [(outline, a place in its middle every few metres with the height of its underside)]: nothing that is higher grows there."""
    out = []
    for b in told["bridges"]:
        k, st = b["stretch"] - 1, s["stretches"][b["stretch"] - 1]
        m = np.linspace(b["from"], b["to"], max(4, round((b["to"] - b["from"]) / 6)))
        l, r = stock.on(st["left"], m) - b["caps"][0], stock.on(st["right"], m) + b["caps"][1]
        c = road.at(k, m, (l + r) / 2)
        out.append((shapely.make_valid(shapely.Polygon(np.concatenate([road.at(k, m, l)[:, :2], road.at(k, m, r)[::-1, :2]]))), c - [0, 0, b["deep"]]))
    for one in told["overs"]:
        out.append((shapely.make_valid(shapely.Polygon(over.footprint({"line": one["street"], "wide": one["wide"]}))), np.array(one["line"]) - [0, 0, one["deep"]]))
    return out


def under_decks(trees, decks, bare, room=1.0):
    """Which trees would grow through a deck: rows of [east, north, height, crown]."""
    bad = np.zeros(len(trees), bool)
    for shape, line in decks:
        near = np.flatnonzero(shapely.distance(shape, shapely.points(trees[:, :2])) < np.minimum(trees[:, 3], 3.0))
        if len(near):
            low = line[cKDTree(line[:, :2]).query(trees[near, :2])[1], 2]
            bad[near] |= bare(trees[near, :2]) + trees[near, 2] > low - room
    return bad


def worded(thing, kinds):
    """The model of a thing: of a kind in `worded` there is one for each thing it can say, `speed_sign` with the words ["60"] is `speed_sign_60`."""
    said = "_".join(re.findall(r"[a-z0-9]+", " ".join(thing.get("words", [])).lower()))
    return f"{thing['what']}_{said}" if said and thing["what"] in kinds else thing["what"]


def looks_to(line, road, compass):
    """Which way a long thing must face ("road" or "away") so that its front looks towards that direction of the compass, whatever the road beside it does: tables of solar panels look to the sun. `road`: the asphalt's area."""
    p = np.array(line, float)[:, :2]
    middle, along_ = (p[0] + p[-1]) / 2, p[-1] - p[0]
    front = np.array([along_[1], -along_[0]])
    near = np.array(shapely.shortest_line(shapely.Point(middle), road).coords[-1])
    front = front * (1 if front @ (near - middle) > 0 else -1)  # the side that looks at the road
    return "road" if front @ (math.sin(math.radians(compass)), math.cos(math.radians(compass))) > 0 else "away"


def stock_error(name):
    raise SystemExit(f"{name}: heights.npz has no height a metre: fetch the tile again")


def whole(way, only=None):
    """All tiles that are built, linked in one file beside their folders. Nothing in them is worked out for it, so it is made in a minute."""
    program = os.environ.get("BLENDER") or shutil.which("blender")
    if not program:
        raise SystemExit("there is no program blender: install Blender 5.2 or later, or say where it is with BLENDER")
    want = [t for t in way.tiles() if not only or t["id"] in only]
    there = [t for t in want if (way.folder / t["id"] / f"{t['id']}.blend").is_file()]
    if missing := [t["id"] for t in want if t not in there]:
        print(f"not built yet, left out: {', '.join(missing)}")
    if not there:
        raise SystemExit("no tile is built yet: way.py blend")
    out = way.folder / f"{'_'.join([way.id, *(only or [])[:1], *(only or [])[1:][-1:]])}.blend"  # a few tiles never take the place of the whole
    half = out.with_name(f".{out.stem}.making.blend")
    with tempfile.TemporaryDirectory(prefix="whole-blend.") as tmp:
        plan = Path(tmp) / "plan.json"
        plan.write_text(json.dumps({"name": way.about.get("name", way.id), "tiles": [[t["id"], str(way.folder / t["id"] / f"{t['id']}.blend"), t["zero"]] for t in there]}))
        how = [*os.environ.get("CIRCUIT_HEAVY", "").split(), program, "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(HERE / "blender" / "whole.py"), "--"]
        r = subprocess.run([*how, str(plan), str(half)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        if r.returncode or not half.is_file():
            raise SystemExit(f"Blender did not get through: {(r.stdout.strip().splitlines() or ['it said nothing'])[-1]}")
        half.replace(out)
    finally:
        half.unlink(missing_ok=True)
    print("\n".join("  " + v[2:] for v in r.stdout.splitlines() if v.startswith("| ")))
    print(f"{out}: opens with all roads and nothing else. Tick a part of it for its land and houses, and in it its trees; what loses its tick gives its memory back. It needs the tiles' folders beside it")


def make(way, name, out=None, blender=None, models=None):
    """The tile's live file. Blender is a heavy job: whoever shares the machine gives a program that waits its turn in CIRCUIT_HEAVY."""
    folder = prepare(way, name)
    program = blender or os.environ.get("BLENDER") or shutil.which("blender")
    if not program:
        raise SystemExit("there is no program blender: install Blender 5.2 or later, or say where it is with BLENDER")
    out = Path(out or way.folder / name / f"{name}.blend")
    models = models or way.folder / "models.blend"
    with tempfile.TemporaryDirectory(prefix="tile-blend.") as tmp:
        made = Path(tmp) / out.name
        how = [*os.environ.get("CIRCUIT_HEAVY", "").split(), program, "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(HERE / "blender" / "lay_tile.py"), "--"]
        r = subprocess.run([*how, str(folder), str(HERE / "blender" / "kit.blend"), str(models), str(made)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print("\n".join("  " + v[2:] for v in r.stdout.splitlines() if v.startswith("| ")))
        if r.returncode or not made.is_file():
            if os.environ.get("CIRCUIT_DEBUG"):
                print(r.stdout)
            raise SystemExit(f"Blender did not get through: {(r.stdout.strip().splitlines() or ['it said nothing'])[-1]}. CIRCUIT_DEBUG=1 before the command shows all it said")
        half = out.with_name(f".{out.stem}.making.blend")
        try:
            shutil.copyfile(made, half)
            half.replace(out)
        finally:
            half.unlink(missing_ok=True)
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB, opens in Blender, everything inside")
