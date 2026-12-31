"""check: the finished road, smoothed as `as_driven` does it, laid beside the laser's own points: height along the lap,
bank, and how steep. What the trace believes is not asked here, only the points and the written map."""

import re

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ground import STANDING, lies
from ronfile import parse

CROWN = 0.015  # where the map says nothing, a level road falls that much to both sides


def road_in(file):
    return parse(file.read_text())["roads"][0]


def crown_of(file):
    """How much crown the written map gives its road."""
    crown = road_in(file).get("crown")
    return CROWN if crown is None else float(crown)


def crown_shape(v, bank=0.0):
    """How far the road falls from its middle to `v` metres beside it, for a crown of 1; less where it is banked."""
    soft = np.clip(np.abs(bank) / np.radians(1.5), 0, 1)
    return (1 - soft * soft * (3 - 2 * soft)) * (np.sqrt(v * v + 0.25) - 0.5)


def crown_seen(i, v, off, bank):
    """The crown that the laser's points show, one number for each ten metres of road whose bank is under three degrees: how the middle
    stands over the two sides once the piece has its own height and tilt. `off`: points over a road without any crown."""
    seen = []
    order = np.argsort(i, kind="stable")
    i, v, off = i[order], v[order], off[order]
    for k in range(0, len(bank), 10):
        a, b = np.searchsorted(i, (k, k + 10))
        if b - a < 60 or np.abs(bank[k : k + 10]).max() > np.radians(3):
            continue
        fit = np.stack([np.ones(b - a), v[a:b], crown_shape(v[a:b])], 1)
        ok = np.abs(off[a:b] - np.median(off[a:b])) < 0.12
        for _ in range(2):  # without cars and single wild points
            if ok.sum() < 60:
                break
            c = np.linalg.lstsq(fit[ok], off[a:b][ok], rcond=None)[0]
            ok = np.abs(off[a:b] - fit @ c) < 0.04
        else:
            seen.append(-c[2])
    return np.array(seen)


def nodes_of(file):
    """Position, half width and bank of every node, and the two lengths of the smoothing."""
    r = road_in(file)
    return np.array([[*q["pos"], q["half_width"], q.get("bank_deg") or 0] for q in r["nodes"]], float), [float(r.get(k) or 0) for k in ("smooth_m", "smooth_height_m")]


def even(v, spacing):
    """A closed line at even steps along its plan."""
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[v, v[:1]], axis=0)[:, :2].T))]
    n = max(16, round(at[-1] / spacing))
    s = np.arange(n) * at[-1] / n
    return np.stack([np.interp(s, at, np.r_[c, c[:1]]) for c in v.T], 1), at[-1]


def as_driven(nodes, waves, spacing=1.0):
    """The road as it is driven: a curve through the nodes, then waves shorter than the two lengths turned down.
    Columns: east, north, height, half width, bank in radians; and the length of the lap."""
    v = nodes.copy()
    v[:, 4] = np.radians(v[:, 4])
    a, b, c, d = (np.roll(v, k, 0)[:, None] for k in (1, 0, -1, -2))
    t = (np.arange(32) / 32)[None, :, None]
    raw = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * (b - c) + d - a) * t**3)
    line, long = even(raw.reshape(-1, 5), 1.0)
    k = np.fft.rfftfreq(len(line), long / len(line))
    for cols, wave in ((slice(0, 2), waves[0]), (slice(2, 5), waves[1])):
        line[:, cols] = np.fft.irfft(np.fft.rfft(line[:, cols], axis=0) / (1 + (k * wave) ** 4)[:, None], len(line), axis=0)
    return even(line, spacing)


def laid(line, p, crown):
    """Every laser point on the asphalt: metre of the lap, metres to the right of the middle, how much it lies above the road as driven."""
    d = np.roll(line[:, :2], -1, 0) - np.roll(line[:, :2], 1, 0)
    step = np.hypot(*d.T) / 2
    d /= np.hypot(*d.T)[:, None]
    grade = (np.roll(line[:, 2], -1) - np.roll(line[:, 2], 1)) / (2 * step)
    on = (p["last"] > 0) & ~np.isin(p["kind"], STANDING)
    q, z = np.stack([p["x"][on], p["y"][on]], 1), p["z"][on].astype(float)
    far, i = cKDTree(line[:, :2]).query(q, distance_upper_bound=float(line[:, 3].max()), workers=2)
    ok = np.isfinite(far)
    q, z, i = q[ok], z[ok], i[ok]
    e = q - line[i, :2]
    u, v = (e * d[i]).sum(1), e[:, 0] * d[i, 1] - e[:, 1] * d[i, 0]
    ok = np.abs(v) < line[i, 3] - 0.4
    u, v, z, i = u[ok], v[ok], z[ok], i[ok]
    return i, v, z - (line[i, 2] + grade[i] * u + v * np.tan(line[i, 4]) - crown * crown_shape(v, line[i, 4])), grade


def humps(line, p, land, reach=(2.0, 6.5), over=0.45):
    """Where the land beside the road stands higher than the laser's lowest points there: what is left of a bridge's deck, a hedge taken
    for ground. A wheel that leaves the road drives up it. `land`: heights at points of the map. Rows of metre of the lap, metres to the
    right of the middle, how much too high; `reach`: metres past the road's edge."""
    d = np.roll(line[:, :2], -1, 0) - np.roll(line[:, :2], 1, 0)
    d /= np.hypot(*d.T)[:, None]
    right = np.stack([d[:, 1], -d[:, 0]], 1)
    on = (p["last"] > 0) & lies(p)
    q, z = np.stack([p["x"][on], p["y"][on]], 1), p["z"][on].astype(float)
    far, i = cKDTree(line[:, :2]).query(q, distance_upper_bound=float(line[:, 3].max()) + reach[1], workers=2)
    ok = np.isfinite(far)
    ok[ok] = (far[ok] > line[i[ok], 3] + reach[0]) & (far[ok] < line[i[ok], 3] + reach[1])
    q, z, i = q[ok], z[ok], i[ok]
    side = ((q - line[i, :2]) * right[i]).sum(1)
    # Pieces of three metres by one; the second lowest point of each, for a single one may be a mistake.
    piece = i // 3 * 200 + np.floor(side).astype(int) + 100
    order = np.lexsort((z, piece))
    piece, z = piece[order], z[order]
    first = np.nonzero(np.r_[True, np.diff(piece) > 0])[0]
    many = np.diff(np.r_[first, len(piece)])
    first = first[many >= 4]
    s, o = piece[first] // 200 * 3 + 1, piece[first] % 200 - 99.5
    s = np.minimum(s, len(line) - 1)
    much = land(line[s, :2] + right[s] * o[:, None]) - z[first + 1]
    bad = much > over
    return np.stack([s[bad], o[bad], much[bad]], 1)


def land_of(place):
    """The written land as it is read, metres above the sea at points of the map; without the road's own earthworks."""
    s = (place / "map.map.ron").read_text()
    low = float(re.search(r"0 m on the map is ([-\d.]+) m", s)[1])
    m = re.search(r"at: \(([-\d.]+), ([-\d.]+)\), cell_m: ([\d.]+), size: \((\d+), (\d+)\), low_m: ([-\d.]+), step_m: ([\d.]+)", s)
    e, n, cell, wide, high, bottom, step = map(float, m.groups())
    grid = np.frombuffer((place / "land.grid").read_bytes(), "<u2").reshape(int(high), int(wide)) * step + bottom + low
    return lambda q: map_coordinates(grid, [(q[:, 1] - n) / cell, (q[:, 0] - e) / cell], order=3, mode="nearest")


def check(recipe, folder, place, stretch=None):
    nodes, waves = nodes_of(place / "map.map.ron")
    low = float(re.search(r"0 m on the map is ([-\d.]+) m", (place / "map.map.ron").read_text())[1])
    line, long = as_driven(nodes, waves)
    line[:, 2] += low
    p, crown = dict(np.load(folder / "points.npz")), crown_of(place / "map.map.ron")
    i, v, off, grade = laid(line, p, crown)
    ok = np.abs(off) < 0.6  # cars, bridges
    i, v, off, wild = i[ok], v[ok], off[ok], ~ok
    n = len(line)
    # Three metres of road at a time: how far the laser's plane lies from the road's, and its tilt beside the road's.
    count = np.bincount(i, minlength=n).astype(float)
    sums = lambda w: sum(np.roll(np.bincount(i, w, minlength=n), k) for k in (-1, 0, 1))
    m, sv, svv, so, svo = (sums(w) for w in (np.ones(len(i)), v, v * v, off, v * off))
    with np.errstate(all="ignore"):
        tilt = (m * svo - sv * so) / (m * svv - sv * sv)
        high = so / m
        lift = high - tilt * sv / m
    good = m > 15
    say = lambda name, x, unit: print(f"  {name}: middle half within {np.percentile(np.abs(x[good]), 50):.1f}, 95 % within {np.percentile(np.abs(x[good]), 95):.1f}, worst {np.abs(x[good]).max():.1f} {unit} at {int(np.argmax(np.where(good, np.abs(x), 0)))} m")
    print(f"{place / 'map.map.ron'}: {long:.0f} m as driven, {count.sum():.0f} laser points on it, {wild.sum()} more stand high over it (bridges, cars)")
    say("height beside the laser", 100 * lift, "cm")
    say("bank beside the laser", np.degrees(np.arctan(tilt)), "degrees")
    fall = lambda c: f"{100 * c * crown_shape(2.5):.1f} cm"
    seen = crown_seen(i, v, off - crown * crown_shape(v, line[i, 4]), line[:, 4])
    print(f"  crown: {crown:.4f} on the map, {fall(crown)} down at 2.5 m from the middle of a level road; " + (
        f"the laser shows {np.median(seen):.4f}, {fall(np.median(seen))}, on {10 * len(seen)} m of the lap, the middle half {fall(np.percentile(seen, 25))} to {fall(np.percentile(seen, 75))}" if len(seen) > 4 else "too little of the lap is level enough to measure it"))
    import levels

    off = levels.of_line(place, line) != levels.GROUND  # at a bridge's ends and before a tunnel stand walls and banks
    far = np.convolve(np.r_[off[-12:], off, off[:12]], np.ones(25), "valid") > 0
    high_land = humps(line[~far], p, land_of(place))
    if len(high_land):
        print(f"  the land beside the road stands higher than the laser's lowest points, up to 6.5 m past the edge, at {len(high_land)} places; behind a wall that is no harm, in front of one a car drives up it: "
              + ", ".join(f"{int(s)} {o:+.0f} m ({h:.1f} m)" for s, o, h in high_land[np.argsort(-high_land[:, 2])][:8]))
    print(f"  steepest climb {100 * grade.max():.1f} % at {grade.argmax()} m, steepest fall {100 * grade.min():.1f} % at {grade.argmin()} m")
    if stretch:
        a, b = stretch
        k = np.arange(a, b + 1) % n
        print("  metre  height   laser   grade  bank  laser's  wide")
        for j in k[::5]:
            print(f"  {j:5d} {line[j, 2]:7.2f} {line[j, 2] + lift[j]:7.2f} {100 * grade[j]:6.1f} % {np.degrees(line[j, 4]):5.1f} {np.degrees(np.arctan(np.tan(line[j, 4]) + tilt[j])):6.1f} {2 * line[j, 3]:6.1f}")
        picture(folder / f"profile_{a}.png", a, k, line, lift, tilt, grade)
    return line, lift, tilt, grade, good


def picture(file, a, k, line, lift, tilt, grade):
    w, h, pad = 1800, 1000, 60
    im = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(im)
    x = pad + (w - 2 * pad) * np.arange(len(k)) / (len(k) - 1)
    rows = [("height, m: black as driven, red the laser", line[k, 2], line[k, 2] + lift[k]),
            ("off the laser, cm", 100 * lift[k], None), ("climb, %", 100 * grade[k], None),
            ("bank, degrees, right edge up: black as driven, red the laser", np.degrees(line[k, 4]), np.degrees(np.arctan(np.tan(line[k, 4]) + tilt[k])))]
    tall = [0.4, 0.15, 0.2, 0.25]
    top = 0
    for (name, one, two), part in zip(rows, tall):
        y0, y1 = top + 25, top + part * h - 12
        top += part * h
        both = np.r_[one, two if two is not None else one]
        lo, hi = np.nanmin(both), np.nanmax(both)
        hi = max(hi, lo + 0.1)
        y = lambda v: y1 - (y1 - y0) * (v - lo) / (hi - lo)
        for g in np.linspace(lo, hi, 5):
            draw.line([(pad, y(g)), (w - pad, y(g))], fill=(225, 225, 225))
            draw.text((5, y(g) - 6), f"{g:.1f}", fill="black")
        for j in range(0, len(k), 20):
            draw.line([(x[j], y0), (x[j], y1)], fill=(235, 235, 235))
            draw.text((x[j] - 10, y1), str(a + j), fill=(120, 120, 120))
        if two is not None:
            draw.line([(p, y(q)) for p, q in zip(x, two) if np.isfinite(q)], fill=(230, 0, 0), width=5)
        draw.line([(p, y(q)) for p, q in zip(x, one) if np.isfinite(q)], fill="black", width=2)
        draw.text((pad, top - part * h + 6), name, fill="black")
    im.save(file)
    print(f"  {file}")
