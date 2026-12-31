"""A tunnel, an underpass or a gallery: a tube round the road with a mouth at each end, and the ground cut open where it lies. The survey from above has the hill over it and never the road in it: line and height go through from one
mouth to the other, and what the tube looks like inside is said by whoever has a photograph. What nobody says follows from how long it is and how much ground lies over it; that is a guess and is said to be one."""

import math

import numpy as np
import shapely

KEYS = "shape high_m room walk_m thick_m open sill_m columns_m lights_m turn"  # what an entry may say about it
SHAPES = ("box", "vault")
DEEP, LONG = 12.0, 300.0  # metres of ground over the road, and of road: from there on it was driven through the hill and has a vault; what is less was dug from above and has a flat lid
UNDER = 0.35  # metres: so far below the asphalt the ground lies in the tube
SILL = 1.0  # metres: a lid that comes out of the ground by less than this is covered with it
BESIDE = 12.0  # metres beside the tube the ground keeps its own height
WING = 2.0  # metres: so far the wall round a mouth goes on to both sides where it holds a bank
ARCH = 13  # points of the ceiling; blender/tile_nodes.py has as many


def made(said, wide, long, cover=None):
    """What it is made of: {high: from the asphalt to the ceiling where that is highest, rise: how much of it is the vault's, wall: the rest, room, walk, thick, open, sill, columns, lights, skew}. `wide`: of the asphalt; `cover`: metres from the
    asphalt up to what lies over it, where that is least."""
    room = [float(v) for v in said.get("room", (1.0, 1.0))]
    shape = said.get("shape") or ("vault" if (cover or 0) > DEEP or long > LONG else "box")
    if shape not in SHAPES:
        raise SystemExit(f'shape = "{shape}": it is one of {", ".join(SHAPES)}')
    if (open_ := said.get("open", "")) not in ("", "left", "right", "both"):
        raise SystemExit(f'open = "{open_}": it is left, right or both')
    half = wide / 2 + sum(room) / 2
    thick = float(said.get("thick_m") or (0.6 if shape == "vault" else min(max(half / 9, 0.6), 1.2)))
    high = said.get("high_m")
    if high is None:
        high = max(6.2, half + 1.4) if shape == "vault" else 5.0 if cover is None else min(max(cover - thick - 0.2, 4.2), 5.2)
    rise = min(0.95 * half, high - 2.2) if shape == "vault" else 0.0
    turn = said.get("turn", 0.0)
    turn = [float(v) for v in (turn if isinstance(turn, list) else (turn, turn))]
    if max(map(abs, turn)) > 60:
        raise SystemExit(f"turn = {turn}: a mouth stands up to 60 degrees askew, clockwise from square across the road")
    lit = said.get("lights_m", 12.0 if long > 60 and not open_ else 0.0)
    return {"shape": shape, "room": room, "walk": float(said.get("walk_m", 0.15)), "thick": round(thick, 2), "high": round(float(high), 2), "rise": round(rise, 2), "wall": round(float(high) - rise, 2), "open": open_,
            "sill": float(said.get("sill_m", 0.9)), "columns": float(said.get("columns_m", 5.0)), "lights": float(lit), "skew": [round(-math.tan(math.radians(v)), 3) for v in turn]}


class Tube:
    """Where a tunnel lies: `at(k, metre, off)` gives places of the road, `rims(metre)` both rims of its asphalt."""

    def __init__(self, road, k, a, b, rims, how):
        self.road, self.k, self.a, self.b, self.rims, self.how = road, k, a, b, rims, how
        self.long = b - a

    def place(self, u, x, along=0.0):
        """East, north and the road's height `x` metres to the right of the line, `u` of the way through, `along` metres further on. At the mouths the walls may stand askew: each cut across the tube is a straight one, as Blender makes it."""
        u, x, along = np.broadcast_arrays(np.asarray(u, float), np.asarray(x, float), np.asarray(along, float))
        m, (s0, s1) = self.a + self.long * u, self.how["skew"]
        c, one, on = self.road.at(self.k, m), self.road.at(self.k, m, 1.0), self.road.at(self.k, m + 0.5) - self.road.at(self.k, m - 0.5)
        on = on / np.hypot(on[..., 0], on[..., 1])[..., None]
        return c + x[..., None] * (one - c) + ((s0 + (s1 - s0) * u) * x + along)[..., None] * on

    def outline(self, more=0.0, along=0.0, step=2.0):
        """From above: the tube with its walls, `more` metres wider on both sides, `along` metres longer at both ends."""
        u = np.linspace(0, 1, max(3, math.ceil(self.long / step) + 1))
        lo, hi = self.rims(self.a + self.long * u)
        ends = np.zeros(len(u))
        ends[[0, -1]] = -along, along
        sides = [self.place(u, x, ends)[:, :2] for x in (lo - self.how["room"][0] - self.how["thick"] - more, hi + self.how["room"][1] + self.how["thick"] + more)]
        return shapely.make_valid(shapely.Polygon(np.concatenate([sides[0], sides[1][::-1]])))

    def fronts(self):
        """The two lines across its mouths, from wall to wall."""
        out = []
        for u in (0.0, 1.0):
            lo, hi = (float(v[0]) for v in self.rims(np.array([self.a + u * self.long])))
            x = np.array([lo - self.how["room"][0], hi + self.how["room"][1]])
            out.append(shapely.LineString(self.place(u, x)[:, :2]))
        return out

    def step(self, m, off):
        """How high what stands there stands over the road: on the walk beside the asphalt, or on the asphalt."""
        lo, hi = self.rims(m)
        return np.where(self.inside(m, off, 1.0) & ((off < lo - 0.02) | (off > hi + 0.02)), self.how["walk"], 0.0)

    def floor(self, m):
        """The height from which the walls are measured: the higher rim of the asphalt."""
        lo, hi = self.rims(m)
        return np.maximum(self.road.at(self.k, m, lo)[..., 2], self.road.at(self.k, m, hi)[..., 2])

    def lid(self, q):
        """At places over it: (the road's height, the height of the lid's upper side)."""
        h = self.how
        m, off = self.road.of(self.k, np.asarray(q, float))
        lo, hi = self.rims(m)
        half = (hi - lo + sum(h["room"])) / 2 + h["thick"]
        x = np.clip((off - (lo - h["room"][0] + hi + h["room"][1]) / 2) / half, -1, 1)
        top = h["wall"] + h["thick"] if h["rise"] <= 0 else h["wall"] + (h["rise"] + h["thick"]) * np.sqrt(1 - x**2)
        return self.road.at(self.k, m, np.clip(off, lo, hi))[:, 2], self.floor(m) + top

    def inside(self, m, off, more=0.0):
        """Which places, given on the road, are in it."""
        q = self.road.at(self.k, m, off)
        return shapely.contains_xy(self.outline(0.05 - self.how["thick"], more), q[..., 0], q[..., 1])


def seen(road, k, a, b, points, wide=(-6.0, 6.0), more=25.0, low=2.5):
    """Where the laser no longer sees the road, beside each other for every metre and a half of its width: a tunnel's mouths, and how far askew they stand: {along: [from, to], turn: [begin, end], lid: metres from the road up to what
    lies over it} or None. `a`, `b`: about where it is; `wide`: from where to where across the road."""
    q = np.stack([points["x"], points["y"]], 1).astype(float)
    c = road.at(k, np.linspace(a, b, 9))[:, :2]
    near = np.flatnonzero(((q >= c.min(0) - more - 20) & (q <= c.max(0) + more + 20)).all(1))
    if len(near) < 200:
        return None
    m, off = road.of(k, q[near])
    up = points["z"][near] - road.at(k, m, off)[:, 2]
    across = np.arange(wide[0], wide[1] - 0.7, 1.5)
    n, first = int(b - a + 2 * more), a - more
    ok = (m >= first) & (m < first + n) & (up > -1.5) & (np.asarray(points["kind"])[near] != 7)
    m, off, up = m[ok], off[ok], up[ok]
    rows, lids = [], []
    for x in across:
        on = (off >= x) & (off < x + 1.5)
        i = (m[on] - first).astype(int)
        there, floor = np.bincount(i, minlength=n), np.bincount(i, up[on] < low, minlength=n)
        hidden = (floor <= 0.05 * there) & (np.convolve(there, np.ones(5), "same") > 0)
        edge = np.flatnonzero(np.diff(np.r_[0, hidden.astype(int), 0]))
        some = [list(v) for v in zip(edge[::2], edge[1::2])]
        some = [v for v in some if v[1] - v[0] >= 4 and min(v[1], more + b - a) - max(v[0], more) > 0.4 * min(v[1] - v[0], b - a)]
        if some:
            u, v = max(some, key=lambda v: v[1] - v[0])
            rows.append((x + 0.75, first + u, first + v))
            lids += up[on][(i >= u) & (i < v) & (up[on] > low)].tolist()
    if len(rows) < 0.6 * len(across) or not lids:
        return None
    x, begin, end = np.array(rows).T
    if begin.min() < first + 2 or end.max() > first + n - 2:
        return None  # it goes on beyond what was looked at
    out = []
    for v in (begin, end):
        slope = np.median([(v[j] - v[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x))])
        out.append((float(np.median(v - slope * x)), float(np.clip(-math.degrees(math.atan(slope)), -55, 55))))
    if out[1][0] - out[0][0] < 3:
        return None
    return {"along": [round(v, 1) for v, _ in out], "turn": [round(t) if abs(t) > 4 else 0 for _, t in out], "lid": round(float(np.median(lids)), 1)}


def cover(road, k, a, b, rims, ground):
    """How high the ground lies over the road in there: (where it is least, where it is most), of the places at which it is no floor. None: nothing lies over it."""
    m = np.linspace(a + 1, b - 1, max(8, int(b - a) // 2))
    lo, hi = rims(m)
    p = np.concatenate([road.at(k, m, lo + v * (hi - lo)) for v in (0.05, 0.3, 0.5, 0.7, 0.95)])
    up = ground(p[:, :2]) - p[:, 2]
    up = up[up > 3.5]
    return (float(np.percentile(up, 20)), float(np.percentile(up, 95))) if len(up) > 0.15 * len(p) else (None, None)


def built_over(points, tube, reach=(1.2, 2.0), fill=4.0):
    """What the survey took for a bridge or a building over it, tracks or a square on its lid, as ground: a function of places that gives its height, nan where there is none. `points`: the laser's, without what is ground."""
    from scipy.interpolate import griddata
    from scipy.spatial import cKDTree

    shape = tube.outline(BESIDE)
    q = np.stack([points["x"], points["y"]], 1).astype(float)
    a, b, c, d = shape.bounds
    q_in = np.flatnonzero((points["kind"] == 255) & (q[:, 0] > a) & (q[:, 0] < c) & (q[:, 1] > b) & (q[:, 1] < d))
    q_in = q_in[shapely.contains_xy(shape, q[q_in])] if len(q_in) else q_in
    if len(q_in) < 30:
        return lambda p: np.full(len(p), np.nan)
    q, z = q[q_in], points["z"][q_in].astype(float)
    top = tube.lid(q)[1]
    on = (z > top - reach[0]) & (z < top + reach[1])
    cell, k = np.unique(np.floor(q[on]).astype(int), axis=0, return_inverse=True)
    if len(cell) < 20:
        return lambda p: np.full(len(p), np.nan)
    order = np.lexsort((z[on], k.ravel()))
    first = np.r_[0, np.cumsum(np.bincount(k.ravel()))[:-1]]
    many = np.bincount(k.ravel())
    level = z[on][order][first + (many * 0.3).astype(int)]  # over the ballast and not over the rails and wagons
    # A sheet and not single things: most of the squares round it have a height like its own.
    tree = cKDTree(cell + 0.5)
    near = tree.query(cell + 0.5, k=9, distance_upper_bound=2.3)
    alike = np.array([(np.abs(level[i[np.isfinite(e)]] - v) < 0.4).sum() for e, i, v in zip(*near, level)])
    cell, level = cell[alike >= 5] + 0.5, level[alike >= 5]
    if len(cell) < 20:
        return lambda p: np.full(len(p), np.nan)
    tree = cKDTree(cell)

    def height(p):
        p = np.asarray(p, float)
        e, i = tree.query(p)
        out = griddata(cell, level, p, "linear")
        return np.where(e > fill, np.nan, np.where(np.isnan(out), level[i], out))

    return height


def mouths(tube, ground, ends=(True, True)):
    """The wall round each mouth: [{top: metres over the road's rims up to which it goes, wing: how far it goes on to both sides} or None where the tunnel goes on into the next tile]."""
    h, out = tube.how, []
    roof = h["wall"] + h["rise"] + h["thick"]
    for end, there in zip((0.0, 1.0), ends):
        if not there:
            out.append(None)
            continue
        into = min(4.0, tube.long / 3) / tube.long
        lo, hi = tube.rims(np.array([tube.a + end * tube.long]))
        x = np.linspace(lo[0] - h["room"][0], hi[0] + h["room"][1], 9)
        p = tube.place(abs(end - into * np.array([0.3, 0.65, 1.0]))[:, None], x[None])
        base = float(tube.floor(np.array([tube.a + end * tube.long]))[0])
        over = ground(p.reshape(-1, 3)[:, :2]) - base
        side = [ground(tube.place(abs(end - into / 2), np.array([v]))[:, :2])[0] - base for v in (x[0] - h["thick"] - 1.5, x[-1] + h["thick"] + 1.5)]
        out.append({"top": round(min(max(roof + 0.35, float(np.percentile(over, 90)) + 0.4), roof + 6.0), 2), "wing": round(h["thick"] + (WING if max(side) > 1.5 else 0.0), 2)})
    return out


def before(tube, z, corner, ends=(True, True), long=9.0, flat=4.0):
    """The heights before the mouths: between the walls the way is free. There the survey has often filled the hole under the lid and beside a retaining wall with a slope, and that would stand in the mouth. -> the heights, and the outlines of
    what was looked at."""
    old, z, out = z, z.copy(), []
    for end, there in zip((0.0, 1.0), ends):
        if not there:
            continue
        lo, hi = (float(v[0]) for v in tube.rims(np.array([tube.a + end * tube.long])))
        x = np.arange(lo - tube.how["room"][0], hi + tube.how["room"][1] + 0.01, 0.4)
        away = np.arange(-0.5, long, 0.4)
        p = tube.place(end, x[None], (away if end else -away)[:, None])
        i = np.rint(p[..., :2] - corner).astype(int).reshape(-1, 2)
        most = (p[..., 2] + np.where((x < lo) | (x > hi), tube.how["walk"], 0.0)[None] + 0.7 * np.clip(away - flat, 0, None)[:, None]).ravel()
        ok = ((i >= 0) & (i < z.shape[::-1])).all(1)
        i, most = i[ok], most[ok]
        np.minimum.at(z, (i[:, 1], i[:, 0]), most)
        # Beside it the wall holds the hill: what lies close before the wall is as low as a few steps away from it, or the slope between both heights would come out through the wall as a spike.
        for side in (lo - tube.how["room"][0] - tube.how["thick"] - np.arange(-0.4, WING + 0.5, 0.4), hi + tube.how["room"][1] + tube.how["thick"] + np.arange(-0.4, WING + 0.5, 0.4)):
            low = tube.place(end, side, 3.0 if end else -3.0)
            low = old[tuple(np.clip(np.rint(low[:, :2] - corner).astype(int), 0, np.array(old.shape[::-1]) - 1).T[::-1])]
            close = np.arange(-0.7, 2.2, 0.4)
            i = np.rint(tube.place(end, side[None], (close if end else -close)[:, None])[..., :2] - corner).astype(int).reshape(-1, 2)
            ok = ((i >= 0) & (i < z.shape[::-1])).all(1)
            np.minimum.at(z, (i[ok, 1], i[ok, 0]), np.broadcast_to(low + 0.3, (len(close), len(side))).ravel()[ok])
        out.append(shapely.make_valid(shapely.Polygon(np.concatenate([p[0, :, :2], p[-1, ::-1, :2]]))))
    return z, out


def stays_out(street, tubes):
    """A street of the map, (points, ...), without what of it goes in at a mouth: a path beside the road runs on in the tunnel, on its walk, and not over the hill. What crosses over the tunnel stays."""
    some = [shapely.LineString(np.asarray(street[0])[:, :2])]
    for t in tubes:
        shape, fronts = t.outline(0.3), shapely.union_all(t.fronts())
        some = [q for one in some for q in (shapely.get_parts(shapely.difference(one, shape)) if one.intersects(fronts) else [one])]
    return [(np.array(q.coords)[:, :2], *street[1:]) for q in some if q.length > 1]


def below(ground, tubes, clear=4.0):
    """A ground read off beside the road (a polygon) without what of it lies in a tunnel. A piece that goes in at a mouth ends there and leaves nothing beside the walls, up on the hill; what does not reach a mouth lies on the hill and only leaves the tube."""
    for t in tubes:
        mouths, at_mouth, on_hill = shapely.union_all(t.fronts()), shapely.buffer(t.outline(clear), 0.25), shapely.buffer(t.outline(), 0.25)
        ground = shapely.union_all([shapely.difference(q, at_mouth if q.intersects(mouths) else on_hill) for q in shapely.get_parts(ground)])
    return ground


def laid(tube, ground, rim=1.6):
    """The ground where the tube lies: a function of places -> (heights, True where it lies over the lid, heights within the lid itself). What does not reach up to the lid was never ground: there the survey has only filled its hole. Close to the tube's edge, where the
    heights beside it are mixed in, it is as high as a little further in."""
    core = shapely.buffer(tube.outline(), -rim)

    def height(q):
        road_, lid = tube.lid(q)
        q = np.asarray(q, float)
        if not core.is_empty and len(q):
            far = np.flatnonzero(~shapely.contains_xy(core, q))
            q = q.copy()
            q[far] = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(shapely.points(q[far]), core), 1)) if len(far) else q[far]
        g = ground(q)
        over = g > lid - SILL
        return np.where(over, np.maximum(g, lid + 0.04), road_ - UNDER), over, lid - 0.6 * tube.how["thick"]

    return height


def cut(land, tubes, ground):
    """The land cut along the tubes. Inside, it lies on the lid or below the road; what would stand in between, across the way, is taken out, and so the mouths are open. `land`: {points, corners, count, mine, middle}; `tubes`: [(outline, `laid`)];
    `ground(places)`: heights beside them. -> the land, and for every point the number of the tube it lies in, -1 beside them all."""
    points, corners, count = land["points"], land["corners"], land["count"]
    start = np.r_[0, np.cumsum(count)[:-1]]
    faces = shapely.polygons(shapely.linearrings(points[corners, :2], indices=np.repeat(np.arange(len(count)), count)))
    shapes, tree = [shape for shape, _ in tubes], shapely.STRtree(faces)
    of = np.full(len(points), -1)
    for i, shape in enumerate(shapes):
        shapely.prepare(shape)
        of[(of < 0) & shapely.contains_xy(shape, points[:, :2])] = i
    whole, gone = shapely.union_all(shapes), np.zeros(len(count), bool)
    number, fresh, tris, whose = {}, [], [], []
    for f in np.unique(np.concatenate([tree.query(shapely.boundary(shape), predicate="intersects") for shape in shapes])):
        known = {tuple(np.round(points[i, :2], 3)): i for i in corners[start[f] : start[f] + count[f]]}
        for side, piece in [(-1, shapely.difference(faces[f], whole)), *((i, shapely.intersection(faces[f], shape)) for i, shape in enumerate(shapes) if shapely.intersects(shape, faces[f]))]:
            for one in shapely.get_parts(piece):
                if one.geom_type != "Polygon" or one.area < 1e-5:
                    continue
                for t in shapely.get_parts(shapely.constrained_delaunay_triangles(one)):
                    row = []
                    for x, y in np.asarray(shapely.orient_polygons(t).exterior.coords)[:3, :2]:
                        key = (round(x, 3), round(y, 3))
                        i = known.get(key)
                        if i is None or of[i] != side:
                            i = number.setdefault((*key, side), len(points) + len(fresh))
                            if i == len(points) + len(fresh):
                                fresh.append((x, y, side))
                        row.append(i)
                    if len(set(row)) == 3 and t.area > 1e-6:
                        tris.append(row)
                        whose.append(land["mine"][f])
        gone[f] = True
    fresh = np.array(fresh, float).reshape(-1, 3)
    points = np.concatenate([points, np.c_[fresh[:, :2], ground(fresh[:, :2]) if len(fresh) else np.zeros((0, 1))]])
    of = np.r_[of, fresh[:, 2].astype(int)]
    over, within = np.ones(len(points), bool), points[:, 2].copy()
    for i, (_, height) in enumerate(tubes):
        if (on := of == i).any():
            points[on, 2], over[on], within[on] = height(points[on, :2])

    def level(c, n):
        """Of a face in there either all corners lie over the lid or none."""
        first = np.r_[0, np.cumsum(n)[:-1]].astype(int)
        many = np.add.reduceat(over[c].astype(int), first)
        return (np.add.reduceat((of[c] >= 0).astype(int), first) == 0) | (many == 0) | (many == n)

    tris, whose = np.array(tris, int).reshape(-1, 3), np.array(whose, bool)
    count, corners, mine, middle = np.r_[count[~gone], np.full(len(tris), 3)], np.concatenate([corners[np.repeat(~gone, count)], tris.ravel()]), np.r_[land["mine"][~gone], whose], np.concatenate([land["middle"][~gone], points[tris, :2].mean(1)])
    # Where the lid comes out of the ground, the ground runs on into it by one more row and does not end in teeth before it.
    first = np.r_[0, np.cumsum(count)[:-1]].astype(int)
    some = np.maximum.reduceat(over[corners] & (of[corners] >= 0), first)
    last = np.unique(corners[np.repeat(some, count)])
    last = last[~over[last]]
    points[last, 2], over[last] = within[last], True
    ok = level(corners, count)
    return {"points": points, "corners": corners[np.repeat(ok, count)], "count": count[ok], "mine": mine[ok], "middle": middle[ok]}, of


def carried(paint, a, b, near=45.0, same=0.45):
    """The lines painted on a road go on through its tunnel, where no picture from above has them: a line that arrives at one mouth and leaves at the other is painted all the way, a broken one in its own rhythm."""
    out = []
    for p in paint:
        q = np.array(p["line"], float)
        s = [[u, min(v, a)] for u, v in p["strokes"] if u < a - 0.5] + [[max(u, b), v] for u, v in p["strokes"] if v > b + 0.5]
        out.append(p | {"strokes": s if not p.get("said") else p["strokes"], "line": q[(q[:, 0] <= a) | (q[:, 0] >= b)].tolist() if not p.get("said") else p["line"]})
    out = [p for p in out if p["strokes"] and len(p["line"])]
    ends = lambda p: ([v for v in p["strokes"] if a - near < v[1] <= a + 0.5], [v for v in p["strokes"] if b - 0.5 <= v[0] < b + near])
    off = lambda p, m: float(np.interp(m, *np.array(p["line"], float).T))
    kind = lambda p: "whole" if p["kind"] == "whole" else "broken"
    came, went = [p for p in out if not p.get("said") and ends(p)[0]], [p for p in out if not p.get("said") and ends(p)[1]]
    pairs = sorted((abs(off(p, a) - off(q, b)), i, j) for i, p in enumerate(came) for j, q in enumerate(went) if kind(p) == kind(q))
    used, done = set(), []
    for d, i, j in pairs:
        if d > same or ("in", i) in used or ("out", j) in used:
            continue
        used |= {("in", i), ("out", j)}
        p, q = came[i], went[j]
        if any(h.get("said") and h["strokes"][0][0] < (a + b) / 2 < h["strokes"][-1][1] and abs(off(h, (a + b) / 2) - (off(p, a) + off(q, b)) / 2) < 0.6 for h in out):
            continue  # somebody has said it
        line = [[a - 1, off(p, a)], [b + 1, off(q, b)]]
        if kind(p) == "whole":
            got = [[ends(p)[0][-1][1], ends(q)[1][0][0]]]
        else:
            size, period = p["kind"] if isinstance(p["kind"], list) else q["kind"] if isinstance(q["kind"], list) else (None, None)
            if not size:
                continue
            first, last = sum(ends(p)[0][-1]) / 2, sum(ends(q)[1][0]) / 2
            n = round((last - first) / period)
            got = [[first + (last - first) * v / n - size / 2, first + (last - first) * v / n + size / 2] for v in range(1, n)]
        if got:
            done.append({"wide": p["wide"], "kind": p["kind"], "colour": p.get("colour", "white"), "line": np.round(line, 2).tolist(), "strokes": np.round(got, 2).tolist()})
    return out + done
