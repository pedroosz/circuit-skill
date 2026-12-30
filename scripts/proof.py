"""check without a laser: is the finished road as even as a real one, and does it lie on the photo's edges? It reads
the written map or, with `--line`, the line that a simulator made of it, nothing of what the trace believed; the edges are looked for anew."""

import numpy as np
from PIL import Image, ImageDraw

import built
from check import as_driven, nodes_of
from ground import Grid

FLAT = 1 / 2500  # a straight: less turn than that
SOLID = 40  # metres: a shorter piece without turn between two bends is only where one goes over into the other


def road_of(place, line=None):
    """Every metre: east, north, height, half width, bank in degrees (+ right edge up), climb, curvature (+ left)."""
    if line:
        v = np.genfromtxt(line, delimiter=",", names=True)
        return np.stack([v["east"], v["north"], v["up"], v["half_width"], v["bank_deg"], v["grade"], -v["curve"]], 1)
    p, _ = as_driven(*nodes_of(place / "map.map.ron"))
    step = lambda k: (np.roll(p, -k, 0) - np.roll(p, k, 0))[:, :3] / (2 * k)
    t, away = step(1), np.hypot(*step(1)[:, :2].T)
    t2 = np.roll(t, -1, 0) - np.roll(t, 1, 0)
    return np.concatenate([p[:, :4], np.degrees(p[:, 4:5]), (t[:, 2] / away)[:, None], ((t[:, 0] * t2[:, 1] - t[:, 1] * t2[:, 0]) / 2 / away**3)[:, None]], 1)


def pieces(k):
    """[(first, one after the last, "straight", "left" or "right")] round the lap, from the start line on."""
    way = np.where(np.abs(k) < FLAT, 0, np.sign(k)).astype(int)
    cut = [0, *(np.nonzero(np.diff(way))[0] + 1), len(k)]
    out = [(a, b, ("right", "straight", "left")[way[a] + 1]) for a, b in zip(cut[:-1], cut[1:])]
    # Where a bend goes over into one the other way it has no curvature for a moment.
    keep = []
    for i, (a, b, which) in enumerate(out):
        if which == "straight" and b - a < 12 and 0 < i < len(out) - 1 and out[i - 1][2] != out[i + 1][2]:
            keep[-1] = (keep[-1][0], b, keep[-1][2])
        else:
            keep.append((a, b, which))
    return keep


def waves(v, least):
    """How often a row of values turns round, up to down or down to up, by at least so much."""
    n, way, last = 0, 0, v[0]
    for x in v:
        if way >= 0 and x < last - least:
            n, way, last = n + (way > 0), -1, x
        elif way <= 0 and x > last + least:
            n, way, last = n + (way < 0), 1, x
        elif way > 0:
            last = max(last, x)
        elif way < 0:
            last = min(last, x)
    return n


def bow(q):
    """How far a row of points leaves the straight line that fits it best."""
    m = q - q.mean(0)
    return float(np.abs(m @ np.linalg.svd(m, full_matrices=False)[2][1]).max())


def seen_edges(folder, road):
    """Metres from the middle to the road's end in the photo, left and right, and how sure."""
    p = np.load(folder / "photo.npz")
    grid, rgb = Grid(p["box"], float(p["step"])), p["rgb"]
    c = road[:, :2]
    return built.lines(grid, rgb, c, built.heading(c)[1], road[:, 3], 1.6)


def proof(recipe, folder, place, stretch=None, line=None):
    road = road_of(place, line)
    n, k, half = len(road), road[:, 6], road[:, 3]
    right = built.heading(road[:, :2])[1]
    (l, sl), (r, sr) = seen_edges(folder, road) if (folder / "photo.npz").is_file() else ((half, 0 * half),) * 2
    print(f"{place.name}: {n} m, " + ("the line of that file" if line else "worked out from the map"))
    print("  from    to  which     radius  turns  width            bow of the straight  beside the photo's edges, middle and most, at")
    odd, rows = [], []
    for a, b, which in pieces(k):
        i = np.arange(a, b)
        off = np.where(sl[i] > 0.4, np.abs(l - half)[i], 0), np.where(sr[i] > 0.4, np.abs(r - half)[i], 0)
        ok = np.r_[off[0][sl[i] > 0.4], off[1][sr[i] > 0.4]]
        most = np.maximum(*off)
        turned = abs(np.degrees(k[i].sum()))
        tight = np.abs(k[i]).max()
        bent = max(bow(road[i, :2] + s * right[i] * half[i, None]) for s in (-1, 0, 1)) if which == "straight" and b - a > 2 else 0.0
        middle = bow(road[i, :2]) if which == "straight" and b - a > 2 else 0.0
        rows.append((a, b, which, tight))
        where = f"{a + most.argmax():6d} {'left' if off[0].max() >= off[1].max() else 'right'}" if most.max() > 0.5 else ""
        print(f"  {a:5d} {b:5d}  {which:8}  {'' if which == 'straight' else f'{1 / tight:6.1f}':>6} {turned:5.1f}  {2 * half[i].min():5.2f} to {2 * half[i].max():5.2f}  "
              + (f"{100 * middle:5.0f} cm, edges {100 * bent:3.0f}" if which == "straight" else " " * 19)
              + (f"  {np.median(ok):5.2f} {ok.max():5.2f} {where}" if len(ok) else "  not seen"))
        if which != "straight" and turned < 1.0:
            odd.append(f"{a} to {b} m: turns {turned:.2f} degrees to the {which} and no more")
        if which != "straight" and (w := waves(np.abs(k[i]), max(0.08 * tight, 0.0008))) > 1:
            odd.append(f"{a} to {b} m: the bend opens and tightens again {w // 2} times")
    for (a, b, which, _), before, after in zip(rows, rows[-1:] + rows[:-1], rows[1:] + rows[:1]):
        if which == "straight" and b - a < SOLID and before[2] == after[2] != "straight" and b - a > 2:
            odd.append(f"{a} to {b} m: flat between two bends to the {before[2]}")
    ring = lambda v, by: np.roll(v, -by) - v
    for name, v, by, most, unit in (("width", 2 * half, 10, 0.75, "m in 10 m"), ("climb", 100 * road[:, 5], 10, 3.0, "% in 10 m"), ("bank", road[:, 4], 10, 1.5, "degrees in 10 m")):
        d = np.abs(ring(v, by))
        print(f"  {name}: {v.min():.2f} to {v.max():.2f}, changes at most {d.max():.2f} {unit}, at {d.argmax()} m")
        if d.max() > most:
            odd.append(f"{name} changes {d.max():.2f} {unit} at {d.argmax()} m")
    jerk = np.abs(ring(k, 5)) / 5
    print(f"  curvature changes at most {jerk.max():.5f} 1/m in a metre, at {jerk.argmax()} m; steepest {100 * road[:, 5].max():.1f} % and {100 * road[:, 5].min():.1f} %; sharpest crest a radius of "
          f"{1 / max(-built.calm(np.gradient(road[:, 5]), 1.0, 10).min(), 1e-6):.0f} m, sharpest dip {1 / max(built.calm(np.gradient(road[:, 5]), 1.0, 10).max(), 1e-6):.0f} m")
    for s in odd:
        print("  LOOK: " + s)
    if not odd:
        print("  no waver found: every bend turns one way, tightens once and opens once or more evenly, every straight is one")
    a, b = stretch or (0, n)
    for j in range(a, b, 1600 if b - a > 1700 else b - a):
        picture(folder / f"road_{j}.png", road, (l, sl, r, sr), np.arange(j, min(b, j + (1600 if b - a > 1700 else b - a))) % n)
    return road, odd


def picture(file, road, seen, i):
    """Curvature, width, climb with height, and bank along the lap, one under the other."""
    l, sl, r, sr = seen
    w, h, x0, x1 = 1900, 1060, 70, 1880
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    x = lambda s: x0 + (x1 - x0) * s / max(len(i) - 1, 1)
    half = road[i, 3]
    here = np.where(sl[i] > 0.4, -l[i], np.nan), np.where(sr[i] > 0.4, r[i], np.nan)
    rows = [("curvature, 1/m, left is up (0.02 is a radius of 50 m)", [(road[i, 6], "black")], 0.004),
            ("edges, metres from the middle, left is up: black the road, red what the photo shows", [(half, "black"), (-half, "black"), (-here[0], "red"), (-here[1], "red")], 1.0),
            ("climb, %", [(100 * road[i, 5], "black")], 1.0), ("height, m", [(road[i, 2], "black")], 5.0), ("bank, degrees, right edge up", [(road[i, 4], "black")], 0.5)]
    for m, (name, lines, least) in enumerate(rows):
        y0, y1 = 24 + m * (h - 20) / len(rows), (m + 1) * (h - 20) / len(rows) - 14
        both = np.concatenate([v for v, _ in lines])
        lo, hi = np.nanmin(both), np.nanmax(both)
        lo, hi = (lo, hi) if hi - lo > least else ((lo + hi - least) / 2, (lo + hi + least) / 2)
        y = lambda v: y1 - (y1 - y0) * (v - lo) / (hi - lo)
        for g in np.linspace(lo, hi, 5):
            d.line([(x0, y(g)), (x1, y(g))], fill=(226, 226, 226))
            d.text((6, y(g) - 6), f"{g:.4g}", fill="black")
        for s in range(0, len(i)):
            if i[s] % 100 == 0:
                d.line([(x(s), y0), (x(s), y1)], fill=(232, 232, 232))
                d.text((x(s) - 10, y1), str(i[s]), fill=(120, 120, 120))
        for v, colour in lines[::-1]:
            run = []
            for s, q in enumerate(v):
                if np.isfinite(q):
                    run.append((x(s), y(q)))
                if (not np.isfinite(q) or s == len(v) - 1) and run:
                    d.line(run if len(run) > 1 else run * 2, fill=colour, width=2)
                    run = []
        d.text((x0, y0 - 18), name, fill="black")
    im.save(file)
    print(f"  {file}")
