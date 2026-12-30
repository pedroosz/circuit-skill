"""A tile's road as a ruler: places as (stretch, metre of the road, metres to its right), and pictures of what lies along it, pulled straight: the photo, and under it how high the laser found something over the
ground. Whoever reads a rail, a wall or a painted line off them writes down the same two numbers, and the builder sets it there."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter, uniform_filter1d
from scipy.spatial import cKDTree

import built
import squares
from ground import Grid

LONG, REACH = 250, 30.0  # metres of road in one picture, and so far to each side
DOT = 0.125  # metres a dot
# Height over the ground: its colour.
TALL = ((0.0, (38, 40, 44)), (0.15, (60, 64, 72)), (0.45, (40, 110, 200)), (0.8, (40, 200, 190)), (1.2, (110, 220, 60)), (2.5, (240, 210, 40)), (4.0, (240, 120, 30)), (6.0, (230, 40, 60)), (12.0, (255, 235, 245)))


class Road:
    """The finished road of a tile, out of its `road.csv`, in the tile's metres."""

    def __init__(self, way, name):
        self.way, self.tile, self.folder = way, way.tile(name), way.folder / name
        self.zero = np.array(self.tile["zero"], float)
        if not (self.folder / "road.csv").is_file():
            raise SystemExit(f"{name}: no road.csv yet: run `road` first")
        r = np.genfromtxt(self.folder / "road.csv", delimiter=",", names=True)
        # Behind the driven stretches the carriageways beside them, if the road takes only one of two: with metres of their own.
        self.beside = json.loads((self.folder / "beside.json").read_text()) if (self.folder / "beside.json").is_file() else []
        self.parts = []
        for k, (a, b) in enumerate([*self.tile["road"], *((q["from"], q["to"]) for q in self.beside)]):
            q = r[r["stretch"] == k]
            m = a - 40 + ((q["metre"] - (a - 40)) % way.long if way.closed else q["metre"] - (a - 40))  # growing, over the beginning of the road too
            c = np.stack([q["east"], q["north"]], 1)
            t, right = built.heading(c, False)
            self.parts.append({"m": m, "c": c, "up": q["up"], "tilt": q["tilt"], "right": right, "ahead": t, "from": a, "to": a + (b - a) % way.long if way.closed else b, "driven": k < len(self.tile["road"]), "bend": q["bend"],
                               **{n: q[n] for n in ("lanes_left", "lanes_right", "paved_left", "paved_right")}, "tree": cKDTree(c)})

    def cuts(self, k, seams):
        """What was measured where a stretch begins and ends: [(metre, strand)]."""
        p = self.parts[k]
        if not p["driven"]:
            return list(zip((p["from"], p["to"]), self.beside[k - len(self.tile["road"])]["ends"]))
        return [(m, s) for one in seams.values() for s in one["strands"] if s["driven"] for m in [self.metre(k, s["metre"])] if min(abs(m - p["from"]), abs(m - p["to"])) < 0.6]

    def metre(self, k, metre):
        """A metre as it is written, in this stretch's growing count."""
        m = self.parts[k]["m"][0]
        return m + (np.asarray(metre, float) - m) % self.way.long if self.way.closed else np.asarray(metre, float)

    def at(self, k, metre, off=0.0):
        """Places on the map: east, north, and the height of the road's surface there."""
        p = self.parts[k]
        m, off = np.broadcast_arrays(self.metre(k, metre), np.asarray(off, float))
        on = lambda v: np.interp(m, p["m"], v)
        r = np.stack([on(p["right"][:, 0]), on(p["right"][:, 1])], -1)
        r /= np.linalg.norm(r, axis=-1, keepdims=True)
        return np.concatenate([np.stack([on(p["c"][:, 0]), on(p["c"][:, 1])], -1) + off[..., None] * r, (on(p["up"]) + on(p["tilt"]) * off)[..., None]], -1)

    def of(self, k, q):
        """The other way round: metre and metres to the right of places on the map."""
        p = self.parts[k]
        i = p["tree"].query(q)[1]
        d = q - p["c"][i]
        return p["m"][i] + (d * p["ahead"][i]).sum(-1), (d * p["right"][i]).sum(-1)


def ground(folder):
    """The bare ground of a tile: a function of places."""
    h = np.load(folder / "heights.npz")
    grid, z = Grid(h["box"], float(h["cell"])), h["z"]
    return lambda q: grid.at(z, np.asarray(q, float))


def best_path(gain, step=0.15, jump=None, whole=False):
    """The way through a picture, one column after the other, that gathers most: rows are places across, `step` is what a move by one row costs, `jump` what a leap to anywhere costs (none allowed if left out).
    Unless it has to be `whole` it begins and ends where that pays. Returns the first column, and the row in every column from there on."""
    n, m = gain.shape
    best, back = np.zeros((n, m), "f4"), np.zeros((n, m), "i4")
    best[:, 0] = gain[:, 0]
    back[:, 0] = -1
    rows = np.arange(n)
    for j in range(1, m):
        was = best[:, j - 1]
        top, src = was.copy(), rows.copy()
        for d in (1, 2, 3):
            for sign in (1, -1):
                k = np.clip(rows + sign * d, 0, n - 1)
                v = was[k] - step * d
                on = v > top
                top[on], src[on] = v[on], k[on]
        if jump is not None:
            k = int(was.argmax())
            on = was[k] - jump > top
            top[on], src[on] = was[k] - jump, k
        if not whole:
            on = top <= 0
            top[on], src[on] = 0, -1
        best[:, j], back[:, j] = top + gain[:, j], src
    j = m - 1 if whole else int(best.max(0).argmax())
    i, out = int(best[:, j].argmax()), []
    total = float(best[i, j])
    while i >= 0:
        out.append(i)
        i, j = int(back[i, j]), j - 1
        if j < 0:
            break
    return j + 1, np.array(out[::-1]), total


def standing(m, off, high, first, last, reach=REACH, least=16.0):
    """Rails and low walls along the road, out of the laser's points, by themselves: [{line: [[metre, metres to the right, height over the ground], ...] every 5 m, seen}]. A car is wide and short, a bush is wide;
    what is thin and goes on at the same place was built. A steel rail is so thin that only every second metre of it has a point."""
    cell = 0.1
    on = (high > 0.28) & (high < 9) & (np.abs(off) < reach) & (m >= first) & (m < last)
    m, off, high = m[on], off[on], high[on]
    n, long = int(2 * reach / cell), int(np.ceil(last - first))
    j, i = np.clip((m - first).astype(int), 0, long - 1), np.clip(((off + reach) / cell).astype(int), 0, n - 1)
    every = np.zeros((n, long), "f4")
    every[i, j] = 1
    every = np.maximum(every, np.maximum(np.pad(every, ((0, 0), (1, 0)))[:, :-1], np.pad(every, ((0, 0), (0, 1)))[:, 1:]))  # a metre before and behind too
    low = high < 1.7
    hit = np.zeros((n, long), bool)
    hit[i[low], j[low]] = True
    sums = np.cumsum(np.pad(every, ((1, 0), (0, 0))), 0)
    k = np.arange(n)
    within = lambda a, b: sums[np.clip(k + b + 1, 0, n)] - sums[np.clip(k + a, 0, n)]
    beside = within(-14, -4) + within(4, 14)  # half a metre to a metre and a half away on both sides: 22 places
    thin = hit & (beside < 5)
    out = []
    for _ in range(60):
        near = thin | np.roll(thin, 1, 0) | np.roll(thin, -1, 0)
        a, path, total = best_path(np.where(near, 0.8, -0.22) - 0.25 * (beside > 9), step=0.7)
        if total < least * 0.4 or len(path) < 8:
            break
        at, metre = -reach + (path + 0.5) * cell, first + a + np.arange(len(path)) + 0.5
        away = np.abs(off - np.interp(m, metre, at)) < 0.4
        mine = away & (m > metre[0] - 0.6) & (m < metre[-1] + 0.6)
        thin[i[mine], j[mine]] = False
        for d in (-1, 0, 1):
            thin[np.clip(path + d, 0, n - 1), a + np.arange(len(path))] = False
        if len(path) < least or mine.sum() < 6:
            continue
        line = []
        for s in np.r_[np.arange(metre[0], metre[-1] - 2, 5.0), metre[-1]]:
            q = mine & (np.abs(m - s) < 5) & (high < 2.5)
            if q.sum() < 2:
                continue
            top = np.percentile(high[q], 80)
            line.append([round(float(s), 1), round(float(np.median(off[q & (high > top - 0.3)])), 2), round(float(top), 2)])
        if len(line) > 1:
            out.append({"line": line, "seen": round(float(np.unique(j[mine & low]).size / len(path)), 2)})
    return sorted(out, key=lambda q: np.median([p[1] for p in q["line"]]))


def rims(rgb, s, e, near, far):
    """Where the paved ground ends to one side, at every place along the road: `near` the side of the lanes there, `far` how far to look. Paving is grey, whatever its age and light; what lies beyond it is not.
    It goes on evenly, or jumps where a bay begins."""
    v = rgb.astype("f4")
    light = v.mean(2)
    green = (2 * v[..., 1] - v[..., 0] - v[..., 2]) / np.maximum(light, 25)
    brown = (v[..., 0] - v[..., 2]) / np.maximum(light, 25)
    sign = 1 if far > 0 else -1
    # The asphalt of this place: what lies between the lanes' sides.
    lane = np.abs(e) < 4
    g0, b0, l0 = (np.median(q[lane], 0) for q in (green, brown, light))
    grey = np.clip(1.15 - (np.abs(green - g0) / 0.10) ** 2 * 0.5 - (np.clip(brown - b0, 0, None) / 0.16) ** 2 * 0.5 - (np.clip(0.55 * l0 - light, 0, None) / 25) ** 2, -1, 1)
    order = np.flatnonzero(e * sign > 0)  # this side only, from the middle out
    order = order[np.argsort(np.abs(e[order]))]
    x, grey = np.abs(e[order]), grey[order]
    start = np.abs(near)
    ok = (x[:, None] > start[None] + 0.15) & (x[:, None] < abs(far))
    total = np.cumsum(np.where(ok, np.clip(grey, -1, 0.6), 0), 0)  # paved so far out: what is gained by ending here
    total = np.where((x[:, None] > start[None]) & (x[:, None] < abs(far)), total, -99)
    cell = abs(e[1] - e[0])
    _, path, _ = best_path(total * cell, step=0.05, jump=1.5, whole=True)
    return sign * before_shadow(x, light[order], start, x[path])


def before_shadow(x, light, start, rim, far=1.4):
    """A rail or a low wall at the edge is as grey as the paving, and its shadow lies before it: a thin dark line that goes on, with hardly anything behind it. There the paving ends, as far as anybody can say, and not behind
    the rail. Where it goes on for more than `far` beyond the line, the line is a joint or a rail that stands on the paving."""
    calm = uniform_filter(light, (1, 15), mode="nearest")
    lane = np.array([np.median(c[(x > a + 0.3) & (x < max(a + 0.9, b - 0.8))]) for c, a, b in zip(calm.T, start, rim)])
    dark = (calm < 0.86 * lane) & (x[:, None] > start + 0.25) & (x[:, None] > rim - far) & (x[:, None] < rim)
    first = np.where(dark.any(0), x[dark.argmax(0)], rim)
    # Once here and there is a car or a tree's shadow; a rail's goes on.
    lies = maximum_filter1d(uniform_filter1d((first < rim).astype(float), 41, mode="nearest"), 41, mode="nearest") > 0.6
    return np.where(lies, median_filter(first, 9, mode="nearest"), rim)


def rims_of(way, road, k, photo, cell=0.1, every=1.0):
    """Both rims of the paved ground along a stretch: [[metre, left, right], ...] each metre."""
    part = road.parts[k]
    s, e = np.arange(part["m"][0], part["m"][-1], every), np.arange(-18, 18.01, cell)
    rgb = np.empty((len(e), len(s), 3), "f4")
    for j in range(0, len(s), 256):
        rgb[:, j : j + 256] = sum(np.nan_to_num(photo.at(road.at(k, s[None, j : j + 256] + d, e[:, None])[..., :2] + road.zero + way.zero)) for d in (-0.35, 0, 0.35)) / 3
    on = lambda n: np.interp(s, part["m"], part[n])
    left, right = rims(rgb, s, e, on("lanes_left"), -18), rims(rgb, s, e, on("lanes_right"), 18)
    return np.stack([s, left, right], 1).round(2).tolist()


def pictures(way, name):
    road = Road(way, name)
    photo = squares.Photo(way.about["photo"], way.store / "photo")
    here = ground(road.folder)
    p = np.load(road.folder / "points.npz") if (road.folder / "points.npz").is_file() else None
    if p is not None:
        xy, z = np.stack([p["x"], p["y"]], 1).astype(float), p["z"].astype(float)
        high = z - here(xy)
        ok = np.isfinite(high) & (high > -1) & (p["kind"] != 7) & (p["kind"] != 18)
        xy, high = xy[ok], high[ok]
        order = np.argsort(high)
        xy, high = xy[order], high[order]
    found = {"standing": [], "rims": []}
    out = road.folder / "along" / "bare"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    colours = [np.interp(np.linspace(0, 12, 256), [h for h, _ in TALL], [c[i] for _, c in TALL]) for i in range(3)]
    n = 0
    for k, part in enumerate(road.parts):
        if p is not None:
            m, off = road.of(k, xy)
            lines = standing(m, off, high, part["m"][0], part["m"][-1])
            found["standing"].append(lines)
        found["rims"].append(rims_of(way, road, k, photo))
        for a in np.arange(np.floor(part["from"] / LONG) * LONG, part["to"], LONG):
            s, e = a + (np.arange(int(LONG / DOT)) + 0.5) * DOT, -REACH + (np.arange(int(2 * REACH / DOT)) + 0.5) * DOT
            there = (s > part["m"][0]) & (s < part["m"][-1])
            q = road.at(k, s[None, :], e[:, None])
            rgb = np.nan_to_num(photo.at(q[..., :2] + road.zero + way.zero))
            rgb[:, ~there] = 0
            up = np.zeros((len(e), len(s)))
            if p is not None:
                on = (m > a) & (m < a + LONG) & (np.abs(off) < REACH)
                i, j = ((off[on] + REACH) / DOT).astype(int), ((m[on] - a) / DOT).astype(int)
                for di, dj in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):  # a point covers a little more than its dot
                    y, x = np.clip(i + di, 0, len(e) - 1), np.clip(j + dj, 0, len(s) - 1)
                    np.maximum.at(up, (y, x), high[on])
            shade = np.clip(up / 12 * 255, 0, 255).astype(int)
            low = np.stack([c[shade] for c in colours], -1)
            # Left of the road above, right of it below, as a driver has it who goes from left to right.
            both = np.concatenate([np.clip(rgb, 0, 255), np.zeros((26, len(s), 3)), low]).astype("u1")
            page = Image.new("RGB", (len(s) + 34, both.shape[0] + 26), (16, 16, 16))
            page.paste(Image.fromarray(both), (34, 26))
            d = ImageDraw.Draw(page)
            for x in range(0, LONG, 10):
                px = 34 + x / DOT
                d.line([(px, 18 if x % 50 else 6), (px, 26)], fill=(255, 255, 255))
                if x % 50 == 0:
                    d.text((px + 3, 4), f"{(a + x) % way.long if way.closed else a + x:.0f}", fill=(255, 255, 255))
                    d.text((px + 3, 26 + len(e) + 6), f"{(a + x) % way.long if way.closed else a + x:.0f}", fill=(255, 255, 255))
            for y0 in (26, 26 + len(e) + 26):
                for v in range(int(-REACH), int(REACH) + 1, 5):
                    y = y0 + (v + REACH) / DOT
                    d.line([(28, y), (34, y)], fill=(255, 255, 255))
                    d.text((2, y - 5), f"{v:+d}", fill=(255, 255, 255))
            if p is not None:
                for i, one in enumerate(lines):
                    q = np.array(one["line"])
                    w = q[(q[:, 0] >= a) & (q[:, 0] <= a + LONG)]
                    if len(w) > 1:
                        d.text((34 + (w[0, 0] - a) / DOT + 4, 26 + len(e) + 26 + (w[0, 1] + REACH) / DOT - 15), f"L{i}  {np.median(w[:, 2]):.1f} m", fill=(200, 200, 200))
            page.save(out / f"{k + 1}_{(a % way.long if way.closed else a):06.0f}.jpg", quality=90)
            n += 1
    (road.folder / "along.json").write_text(json.dumps(found))
    (out / "colours.json").write_text(json.dumps({"height over the ground, m: colour": TALL}))
    print(f"{n} pictures in {out}: {LONG} m each, the photo above, the laser below (dark: ground; blue: half a metre; green: a metre; yellow: 2.5; orange: 4; red: 6)")
