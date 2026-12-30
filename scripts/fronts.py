"""Windows, doors and gates on houses of which a survey knows only the outline and the roof. No photo from above shows a wall, so what is on it is a guess after the house's use, its height and the length of its walls: storeys at even heights, windows at
even distances, a door, a gate in a barn, high narrow windows in a church. Each is flat panels a little in front of the wall: a frame and the glass in it, shutters, a door's leaf. The same house gets the same face whenever it is made."""
import math
import zlib

import numpy as np
import shapely

NEAR = 140.0  # metres from the road: further off nobody sees a window
STOREY, SILL = 2.75, 0.95
PANEL = ("x", "y", "z", "turn", "wide", "high", "out", "red", "green", "blue", "glass")  # turn: where it looks, radians clockwise from the north; out: metres in front of the wall
WHITE, GREY, BROWN = (0.72, 0.72, 0.69), (0.33, 0.34, 0.35), (0.16, 0.085, 0.045)
PLASTER = {  # light, and how often
    "home": [((0.74, 0.73, 0.69), 5), ((0.72, 0.68, 0.57), 3), ((0.71, 0.62, 0.42), 2), ((0.69, 0.55, 0.42), 1), ((0.62, 0.63, 0.61), 1), ((0.56, 0.62, 0.55), 0.6)],
    "work": [((0.70, 0.68, 0.62), 4), ((0.60, 0.59, 0.56), 2), ((0.24, 0.15, 0.09), 3), ((0.46, 0.48, 0.48), 1)],
    "garage": [((0.72, 0.70, 0.65), 4), ((0.62, 0.61, 0.57), 2), ((0.26, 0.17, 0.10), 1)],
    "church": [((0.76, 0.72, 0.60), 2), ((0.75, 0.74, 0.71), 2)],
}


def use(kind, area, uses):
    """What a house is for: what the recipe says of the survey's number for it (`uses`, the longest beginning that fits), else by its size."""
    fits = [k for k in uses if (kind or "").startswith(k)]
    if fits:
        said = uses[max(fits, key=len)]
        return "garage" if said == "work" and area < 60 else said
    return "garage" if area < 45 else "work" if area > 500 else "home"


def walls(ground):
    """An outline's sides as (from, to, normal outwards); pieces that go on in the same direction are one."""
    p = np.array(ground, float)[:, :2]
    p = p[:-1] if np.allclose(p[0], p[-1]) else p
    p = p[np.hypot(*(np.roll(p, -1, 0) - p).T) > 0.05]
    if len(p) < 3:
        return []
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    way = np.roll(p, -1, 0) - p
    way /= np.hypot(*way.T)[:, None]
    p = p[(np.roll(way, 1, 0) * way).sum(1) < 0.998]
    q = np.roll(p, -1, 0)
    long = np.hypot(*(q - p).T)
    return [(a, b, np.array([b[1] - a[1], a[0] - b[0]]) / d) for a, b, d in zip(p, q, long) if d > 1.4]


class Roof:
    """The roof's height at a place, from its measured faces."""

    def __init__(self, faces):
        self.of = []
        for f in faces:
            f = np.array(f, float)[:-1]
            if len(f) < 3 or np.linalg.matrix_rank(f[:, :2] - f[:, :2].mean(0), 1e-3) < 2:
                continue
            c = np.linalg.lstsq(np.c_[f[:, :2] - f[:, :2].mean(0), np.ones(len(f))], f[:, 2], rcond=None)[0]
            self.of.append((shapely.make_valid(shapely.Polygon(f[:, :2])), f[:, :2].mean(0), c))

    def at(self, p):
        z = np.full(len(p), -1e9)
        for shape, o, c in self.of:
            on = shapely.distance(shape, shapely.points(p)) < 0.05
            z[on] = np.maximum(z[on], (p[on] - o) @ c[:2] + c[2])
        return z


def dress(houses, line, uses=None):
    """Gives each house a colour (`wall`) and returns the panels of those near `line` (places on the road), a row of PANEL each. A house: `ground`, `roofs`, `kind`."""
    uses, out = uses or {}, []
    shapes = [shapely.make_valid(shapely.Polygon(np.array(h["ground"])[:, :2])) for h in houses]
    if not shapes:
        return np.zeros((0, len(PANEL)))
    tree, road = shapely.STRtree(shapes), shapely.points(np.asarray(line)[:, :2])
    points, near = np.asarray(line)[:, :2], shapely.STRtree(road)
    for i, h in enumerate(houses):
        p = shapes[i]
        dice = np.random.default_rng(zlib.crc32(np.round(h["ground"][0][:2], 1).tobytes()))
        what = h["use"] = use(h.get("kind"), p.area, uses)
        some = PLASTER.get(what, PLASTER["home"])
        odds = np.array([n for _, n in some], float)
        h["wall"] = [round(float(v), 4) for v in some[dice.choice(len(some), p=odds / odds.sum())][0]]
        seen = near.query(p.buffer(NEAR), "intersects")
        if len(seen) and what != "open":
            out += face(h, p, i, what, points[seen], tree, dice)
    return np.array(out).reshape(-1, len(PANEL))


def face(h, p, i, what, eyes, tree, dice):
    foot, roof = float(np.min(np.array(h["ground"])[:, 2])), Roof(h["roofs"])
    out, sides = [], []
    for a, b, n in walls(h["ground"]):
        long = float(np.hypot(*(b - a)))
        # Who drives by sees it only if it looks at some of the road.
        d = eyes - (a + b) / 2
        if ((d @ n) > 0.12 * np.hypot(*d.T)).any():
            sides.append((a, (b - a) / long, n, long))
    if not sides:
        return out
    frame = [WHITE, BROWN, GREY][dice.choice(3, p=[0.62, 0.23, 0.15])]
    shutter = [None, BROWN, (0.07, 0.15, 0.07), (0.28, 0.05, 0.03)][dice.choice(4, p=[0.7, 0.14, 0.12, 0.04])] if what == "home" else None
    turn = lambda n: math.atan2(n[0], n[1])

    def free(q, n, z, wide, high):
        """Whether the wall is there, up to the panel's top and at both its sides, and no other house stands against it."""
        along = np.array([-n[1], n[0]])
        at = np.array([q + along * s - n * 0.12 for s in (-wide / 2 - 0.15, 0, wide / 2 + 0.15)])
        if (roof.at(at) < z + high / 2 + 0.2).any():
            return False
        ahead = shapely.points(q + n * 0.5)
        return not any(k != i for k in tree.query(ahead, "intersects"))

    def put(q, n, z, wide, high, deep, colour, glass=0.0):
        out.append([*q, z, turn(n), wide, high, deep, *colour, glass])

    def window(q, n, z, wide, high):
        if not free(q, n, z, wide, high):
            return
        along = np.array([-n[1], n[0]])
        put(q, n, z, wide + 0.12, high + 0.12, 0.02, frame)
        tone = np.array((0.045, 0.055, 0.065)) * dice.uniform(0.6, 1.5) if dice.random() < 0.7 else np.array((0.23, 0.225, 0.21)) * dice.uniform(0.7, 1.2)  # a curtain behind it
        leaves = max(1, round(wide / 0.6))
        each = wide / leaves
        for k in range(leaves):
            put(q + along * ((k + 0.5) * each - wide / 2), n, z, each - 0.07, high - 0.05, 0.035, tone, 1.0)
        if shutter:
            for s in (-1, 1):
                put(q + along * s * (wide / 2 + 0.36), n, z, 0.52, high + 0.06, 0.05, shutter)

    def row(side, z, wide, high, bay, skip=()):
        a, way, n, long = side
        many = int((long - 0.9) // bay) or int(long > wide + 0.9)
        for k in range(many):
            s = long / 2 + (k - (many - 1) / 2) * bay
            if not any(abs(s - q) < w / 2 + wide / 2 + 0.3 for q, w in skip):
                window(a + way * s, n, z, wide, high)

    def leaf(side, wide, high, colour, where=0.5):
        a, way, n, long = side
        s = min(max(long * where, wide / 2 + 0.4), long - wide / 2 - 0.4)
        q = a + way * s
        if long < wide + 0.8 or not free(q, n, foot + high / 2, wide, high):
            return []
        put(q, n, foot + high / 2, wide + 0.16, high + 0.08, 0.02, tuple(0.6 * v for v in colour))
        put(q, n, foot + high / 2, wide, high, 0.035, colour)
        return [(s, wide)]

    top = max(float(np.max(np.array(r)[:, 2])) for r in h["roofs"]) - foot
    by_length = sorted(sides, key=lambda s: -s[3])
    if what == "garage":
        near = min(sides, key=lambda s: np.hypot(*(eyes - s[0] - s[1] * s[3] / 2).T).min())
        long, colour = near[3], [WHITE, GREY, BROWN][dice.integers(3)]
        for k in range(max(1, min(6, int(long // 2.9)))):
            leaf(near, min(2.4, long - 0.9), min(2.1, top - 0.35), colour, (k + 0.5) / max(1, int(long // 2.9)))
    elif what == "work":
        doors = {}
        if top > 3.2:
            for side in by_length[:2]:
                doors[id(side)] = leaf(side, min(3.4, side[3] - 1.0), min(3.4, top - 0.8), [BROWN, GREY, (0.12, 0.2, 0.12)][dice.integers(3)], dice.uniform(0.25, 0.75)) if side[3] > 4 else []
        for side in sides:
            if top > 2.6 and dice.random() < 0.75:
                row(side, foot + min(2.0, top - 0.9), 1.0, 0.75, 4.2, doors.get(id(side), []))
            if top > 6:
                row(side, foot + 4.7, 1.0, 0.8, 4.2)
    elif what == "church":
        tower = p.area < 90 and top > 13
        for side in sides:
            if tower:
                for z in (top * 0.45, top - 3.2 if top < 30 else top * 0.7):
                    window(side[0] + side[1] * side[3] / 2, side[2], foot + z, 0.9, 1.9)
            else:
                row(side, foot + max(2.6, 0.38 * top), 1.1, min(3.4, 0.4 * top), 4.6)
        leaf(by_length[-1], 1.7, 2.8, BROWN)
    else:
        bay = dice.uniform(2.5, 3.2)
        wide, high, levels = dice.choice([1.0, 1.15, 1.35]), dice.uniform(1.15, 1.35), min(12, max(1, math.ceil((top - 1.9) / STOREY)))
        first = leaf(by_length[int(dice.integers(min(2, len(by_length))))], 1.05, 2.1, [BROWN, GREY, WHITE, (0.1, 0.16, 0.1)][dice.integers(4)], dice.uniform(0.3, 0.7))
        for side in sides:
            for level in range(levels):
                here = [(s, w) for s, w in first if level == 0]
                row(side, foot + 0.15 + SILL + level * STOREY + high / 2, wide, high, bay, here)
    return out
