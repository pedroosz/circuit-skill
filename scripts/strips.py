"""The ground beside the road pulled straight: along the lap to the right, away from the road up and down. What runs beside a road, a rail, a
wall, tyres, a pit lane, runs along such a picture too, and is seen at a glance and read off in two simple numbers: the metre of the lap and
the metres past the road's edge, [2740, 8.5]. `rails` proposes where a barrier stands; a person or an agent looks and says what it is."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

import beside
import built
import road

REACH = 45.0  # metres past the edge that a picture shows on each side
ROW = 300  # metres of the lap in one picture
WIDE, TALL = 6, 10  # points of the picture for a metre along and across
LEAST = 1.2  # a barrier stands no nearer to the edge


def way_of(nodes):
    """The traced road metre by metre: beside.Road out of the nodes of trace.json, and its length."""
    mid = np.array([q["at"] for q in nodes], float)
    half = np.array([(q["l"] + q["r"]) / 2 for q in nodes])
    mid = mid + np.array([q["right"] for q in nodes]) * ((np.array([q["r"] for q in nodes]) - np.array([q["l"] for q in nodes])) / 2)[:, None]
    c = road.even(mid)
    w = np.interp(np.arange(len(c)) / len(c), np.arange(len(half) + 1) / len(half), np.r_[half, half[:1]])
    return beside.Road(c, built.heading(c)[1], w, w)


def spot(way, side, along):
    """[[metre of the lap, metres past the edge], ...] beside one side as places on the map, a point every two metres. In a tight bend, where one place
    has many metres, a point may be a place on the map itself: [x, y, "map"]."""
    out = []
    for on_map, run in runs(along):
        out.append(road.even(np.asarray(run, float), 2.0, False) if on_map and len(run) > 1 else np.asarray(run, float) if on_map else _beside(way, side, run))
    return np.concatenate(out)


def runs(along):
    """The line cut where it goes over from metres of the lap to places on the map and back: [(on the map, [[a, b], ...]), ...]."""
    out = []
    for q in along:
        on_map = len(q) == 3
        if not out or out[-1][0] != on_map:
            out.append((on_map, []))
        out[-1][1].append([float(q[0]), float(q[1])])
    return out


def _beside(way, side, along):
    q = np.asarray(along, float)
    n = len(way.c)
    s = np.r_[q[0, 0], q[0, 0] + np.cumsum((np.diff(q[:, 0]) + n / 2) % n - n / 2)]
    back = s[-1] < s[0]
    if back:
        s, q = s[::-1], q[::-1]
    if len(s) == 1 or s[-1] - s[0] < 1 or not (np.diff(s) >= 0).all():  # straight across, or to and fro
        at, off = s, q[:, 1]
    else:
        at = np.unique(np.r_[np.arange(s[0], s[-1], 2.0), s])
        off = np.interp(at, s, q[:, 1])
    f = lambda v: v[np.floor(at).astype(int) % n] * (1 - at % 1)[:, None] + v[np.ceil(at).astype(int) % n] * (at % 1)[:, None]
    half = (way.l if side == "left" else way.r)[np.round(at).astype(int) % n]
    got = f(way.c) + (-1 if side == "left" else 1) * f(way.right) * (half + off)[:, None]
    return got[::-1] if back else got


def pulled(grid, rgb, way, first, last, reach, along, across):
    """The photo from metre `first` to `last`, so many points a metre; left of the road above. What lies in the shade is lit up."""
    n = len(way.c)
    s, e = np.arange(first, last, 1 / along), np.arange(-reach, reach, 1 / across)
    ring = lambda v: np.interp(s, np.arange(first - 2, last + 3), v[np.arange(first - 2, last + 3) % n])
    c, r = (np.stack([ring(v[:, k]) for k in (0, 1)], 1) for v in (way.c, way.right))
    half = np.where(e[:, None] < 0, ring(way.l)[None], ring(way.r)[None])
    mid = ring(way.l) + ring(way.r)
    xy = c[None] + e[:, None, None] * r[None]
    out = np.stack([grid.at(rgb[..., k], xy) for k in range(3)], 2)
    return out, half, mid


def lit(a, size):
    """A picture in which shade is as bright as sun."""
    m = nd.uniform_filter(a.mean(2), size)
    return np.clip(a * np.clip(105 / np.maximum(m, 8), 0.8, 4.0)[..., None], 0, 255)


def ridges(grid, rgb, way, side, reach=REACH):
    """How much every place beside the road is part of a thin line that runs on for some twenty metres, and in which direction: rows are metres of
    the lap, columns 0.2 m past the edge."""
    step = 0.2
    e = np.arange(0, reach, step)
    half = way.l if side < 0 else way.r
    xy = way.c[:, None] + side * way.right[:, None] * (half[:, None] + e)[..., None]
    v = grid.at(rgb.mean(2), xy)
    v = v / np.maximum(nd.uniform_filter(v, (15, 41), mode=("wrap", "nearest")), 12)
    # Against what lies a metre or more to both sides: a line is darker or brighter than both.
    a, b = np.roll(v, 6, 1), np.roll(v, -6, 1)
    line = np.maximum(np.minimum(a, b) - v, 1.0 * (v - np.maximum(a, b)))
    line[:, :6] = line[:, -6:] = 0
    line = np.clip(line, -0.05, 0.35)
    best, k = np.full(line.shape, -1.0), np.arange(-10, 11)
    for lean in np.r_[-0.8, -0.55, -0.35, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.35, 0.55, 0.8]:
        total = np.zeros(line.shape)
        for j in k:
            total += np.roll(nd.shift(line, (0, -lean * j / step), order=1, mode="constant") if lean else line, -j, 0)
        best = np.maximum(best, total / len(k))
    return e, best


def best_way(gain, e, most=0.8, turn=0.35):
    """The one line round the lap that collects most: how far it stands off at every metre."""
    n, m = gain.shape
    k = np.arange(-int(most / (e[1] - e[0])), int(most / (e[1] - e[0])) + 1)
    toll = turn * 0.05 * np.abs(k) * (e[1] - e[0]) / 0.2
    two = np.r_[gain, gain]
    back, total = np.zeros((2 * n, m), np.int8), two[0].copy()
    for i in range(1, 2 * n):
        tries = np.full((len(k), m), -1e9)
        for j, d in enumerate(k):
            a, b = max(0, -d), min(m, m - d)
            tries[j, a:b] = total[a + d : b + d] - toll[j]
        w = tries.argmax(0)
        back[i] = k[w]
        total = tries[w, np.arange(m)] + two[i]
    at = np.zeros(2 * n, int)
    at[-1] = total.argmax()
    for i in range(2 * n - 1, 0, -1):
        at[i - 1] = at[i] + back[i, at[i]]
    return np.r_[at[n : n + n // 2], at[n // 2 : n]]


def rails(grid, rgb, way):
    """Where a barrier seems to stand: for each side the metres past the edge at every metre of the lap, and how much of a line is there, 0 to 1."""
    out = {}
    for side in (-1, 1):
        e, g = ridges(grid, rgb, way, side)
        g[:, e < LEAST] = -1
        # Of two lines the nearer one is what stops a car.
        at = best_way(np.clip(g, -0.02, 0.15) - 0.0004 * e[None], e)
        sure = np.clip(g[np.arange(len(g)), at] / 0.09, 0, 1)
        out[side] = (nd.median_filter(e[at], 5, mode="wrap"), nd.gaussian_filter1d(sure, 4, mode="wrap"))
    return out


def sheets(grid, rgb, way, folder, lines=(), row=ROW):
    """Pictures strips/NNNN.jpg, NNNN the first metre. `lines`: [(name, colour, points on the map)]."""
    out = folder / "strips"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    n, laid = len(way.c), []
    for name, colour, q in lines:
        i, side, off = way.place(road.even(np.asarray(q, float), 1.0, False) if len(q) > 1 else np.asarray(q, float))
        laid.append((name, colour, i, side * (off + np.where(side < 0, way.l[i], way.r[i])), off < REACH + 5))
    for first in range(0, n, row):
        a, half, _ = pulled(grid, rgb, way, first, min(first + row, n) + 10, REACH + 7, WIDE, TALL)
        im = Image.fromarray(lit(a, (12 * TALL, 25 * WIDE)).astype("u1"))
        d = ImageDraw.Draw(im)
        y0 = (REACH + 7) * TALL
        s = first + np.arange(im.width) / WIDE
        for v, colour in ((-np.interp(s, np.arange(first, first + row + 20), way.l[np.arange(first, first + row + 20) % n]), (0, 224, 255)),
                          (np.interp(s, np.arange(first, first + row + 20), way.r[np.arange(first, first + row + 20) % n]), (255, 80, 48))):
            for off in range(0, int(REACH) + 1, 10):
                y = y0 + (v + np.sign(v) * off) * TALL
                d.line(list(zip(range(im.width), y)), fill=colour if off == 0 else (200, 200, 90), width=1)
                for x in range(4, im.width, 60 * WIDE):
                    d.text((x, y[x] + 1), str(off) if off else "edge", fill="yellow")
        for m in range(0, row + 10, 10):
            d.line([(m * WIDE, 0), (m * WIDE, 12 if m % 50 else im.height)], fill=(255, 255, 0) if m % 50 else (170, 170, 70))
            d.text((m * WIDE + 2, 12), str((first + m) % n), fill="yellow")
        for name, colour, i, y, ok in laid:
            put = False
            for p in range(1, len(i)):
                x0, x1 = ((i[q] - first + n // 2) % n - n // 2 for q in (p - 1, p))
                if ok[p] and ok[p - 1] and 0 <= x1 <= row + 10 and abs(int(x1) - int(x0)) < 8 and abs(y[p] - y[p - 1]) < 8:
                    d.line([(x0 * WIDE, y0 + y[p - 1] * TALL), (x1 * WIDE, y0 + y[p] * TALL)], fill=colour, width=2)
                    if not put:
                        d.text((x1 * WIDE + 3, y0 + y[p] * TALL + 3), name, fill=colour)
                        put = True
        im.save(out / f"{first:05}.jpg", quality=88)
    return out


# ---------- what was read off the pictures: recipes/ID.strips.toml
KEYS = {"ground": {"side", "kind", "colour", "inner", "outer", "name"}, "rail": {"side", "kind", "line", "colour", "fenced", "piece", "blocks"}, "pit": {"side", "near", "far"}, "kerb": {"side", "along"}}
SHOWN = {"Steel": (0, 255, 255), "TyreWall": (255, 0, 255), "Concrete": (255, 255, 255), "Fence": (255, 200, 0), "PostRail": (200, 140, 60)}
KINDS = {"Steel", "Concrete", "TyreWall", "PostRail", "Fence"}


def curve(along, lap=None):
    """Metres past the edge between the points that were read: evenly curved, never beyond them. Where a line goes back or straight across, straight."""
    from scipy.interpolate import PchipInterpolator

    out = []
    for on_map, run in runs(along):
        q = np.asarray(run, float)
        if lap and not on_map:  # over the start line
            q[:, 0] = np.r_[q[0, 0], q[0, 0] + np.cumsum((np.diff(q[:, 0]) + lap / 2) % lap - lap / 2)]
        d = np.diff(q[:, 0])
        if not on_map and len(q) > 2 and ((d > 0).all() or (d < 0).all()):
            up = q if d[0] > 0 else q[::-1]
            s = np.unique(np.r_[np.arange(up[0, 0], up[-1, 0], 3.0), up[:, 0]])
            up = np.stack([s, PchipInterpolator(up[:, 0], up[:, 1])(s)], 1)
            q = up if d[0] > 0 else up[::-1]
        out += [[*p, "map"] if on_map else list(p) for p in q.tolist()]
    return out


def read_off(recipe):
    """The file beside the recipe, or nothing. A word that nobody knows is an error and not silence."""
    file = recipe["file"].with_suffix(".strips.toml")
    if not file.is_file():
        return {}
    import tomllib

    got = tomllib.loads(file.read_text())
    got.pop("lap_m", None)
    for what, rows in got.items():
        if what not in KEYS:
            raise SystemExit(f"{file.name}: [[{what}]] is not known; there are {', '.join(KEYS)}")
        for k, r in enumerate(rows):
            here = f"{file.name}: [[{what}]] number {k + 1}"
            if odd := set(r) - KEYS[what]:
                raise SystemExit(f"{here}: {', '.join(odd)} is not known; there are {', '.join(sorted(KEYS[what]))}")
            if r.get("side") not in ("left", "right"):
                raise SystemExit(f"{here}: side is left or right")
            for key in {"ground": ("inner", "outer", "kind"), "rail": ("line", "kind"), "pit": ("near", "far"), "kerb": ("along",)}[what]:
                if key not in r:
                    raise SystemExit(f"{here}: {key} is missing")
            if what == "rail" and r["kind"] not in KINDS:
                raise SystemExit(f"{here}: kind is one of {', '.join(sorted(KINDS))}")
    return got


def lap_read(recipe):
    file = recipe["file"].with_suffix(".strips.toml")
    if not file.is_file():
        return None
    import tomllib

    return tomllib.loads(file.read_text()).get("lap_m")


def onto_map(t, recipe):
    """What was read off the strips, as places on the map, in the trace: grounds and rails take the place of all that the machine found of that kind."""
    got = read_off(recipe)
    if not got:
        return t
    way, n = way_of(t["nodes"]), len(t["nodes"])
    if read := lap_read(recipe):
        if abs(read - len(way.c)) > 2:
            raise SystemExit(f"the strips were read on a lap of {read:.0f} m, the road now is {len(way.c)} m long: every metre in the .strips.toml after the changed place "
                             "is off. Run `look`, compare the lines with the photo, put them right, and write the new lap_m.")
    else:
        print(f"  the .strips.toml does not say on which lap it was read: put lap_m = {len(way.c)} on top of it")
    kerbs = got.get("kerb", [])

    def line(r, key):
        rows = r[key]
        if key == "inner":
            # What begins at the road, or behind its kerb, goes a little under it: no thread of grass between them.
            behind = lambda m: any(k["side"] == r["side"] and (k["along"][0] <= m <= k["along"][1] if k["along"][0] <= k["along"][1] else not k["along"][1] < m < k["along"][0]) for k in kerbs)
            rows = [[p[0], -0.3, *p[2:]] if len(p) == 2 and p[1] < (1.3 if behind(p[0]) else 0.6) else p for p in rows]
        return spot(way, r["side"], curve(rows, len(way.c)))

    if "ground" in got:
        t["areas"] = [{"kind": r["kind"], **({"colour": r["colour"]} if "colour" in r else {}), "name": r.get("name", "a"),
                       "points": np.r_[line(r, "inner"), line(r, "outer")[::-1]].tolist()} for r in got["ground"]]
    if "rail" in got:
        t["walls"] = [{"kind": r["kind"], "points": line(r, "line").tolist(), **{k: r[k] for k in ("colour", "fenced", "piece", "blocks") if k in r}} for r in got["rail"]]
    if "kerb" in got:
        m = np.arange(n) * len(way.c) / n
        for side, key in (("left", "kl"), ("right", "kr")):
            on = np.zeros(n, bool)
            for r in got["kerb"]:
                if r["side"] == side:
                    a, b = r["along"]
                    on |= (m >= a) & (m <= b) if a <= b else (m >= a) | (m <= b)
            for q, v in zip(t["nodes"], on):
                q[key] = bool(v)
    for k, r in enumerate(got.get("pit", [])):
        near, far = line(r, "near"), line(r, "far")
        a, b = road.even(near, 1.0, False), road.even(far, 0.5, False)
        # Its middle: half way to the nearest place of the other side, so that a bend, longer outside than inside, does not pull it askew.
        over = b[cKDTree(b).query(a)[1]]
        wide = float(np.median(np.hypot(*(a - over).T)))
        mid = nd.gaussian_filter1d((a + over) / 2, 3, axis=0, mode="nearest")
        t["areas"].append({"kind": "Asphalt", "name": "lane", "points": np.r_[a, b[::-1]].tolist()})
        # Its two white lines, for they tell a lane from the yard beside it.
        for q in (a, b):
            t["areas"].insert(0, {"kind": "RoadPaint", "name": "line", "path": beside.thin_out(q, 0.05).tolist(), "width": 0.15, "points": q.tolist()})
        if k == 0:
            t["pit"] = {"points": beside.thin_out(mid, 0.1).tolist(), "width": round(wide, 2)}
    return t
