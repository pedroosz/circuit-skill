"""What the laser alone says of a bridge or a tunnel, as the entry of the recipe that builds it: from where to where a deck of the road's own goes and how far it reaches past the asphalt, between which walls a bridge over the road stands open, and
where the laser hit a pillar below it. Where the map, or a second thing in the laser, says the same, the entry is written down without anybody; everything else is only proposed, and somebody looks at its picture."""

import json

import numpy as np
from scipy.ndimage import median_filter

FLUSH = 0.45  # metres: what lies so close to the road's own height is its surface
OWN = 0.3  # a survey that calls more of the road than this something else than ground does not tell decks from ground
FOOT = 0.7  # metres over the road: so high the ground beside a bridge has risen where its wall stands
SEEN = 3  # points of the laser under a deck, on a strip that nobody drives on, that make a pillar
WIDE = 25.0  # metres: a bridge over the road that is open so far most likely stands on something in between
USUAL = 2.0  # metres that a deck reaches past the asphalt where nothing shows it
HEAD = "# Written by `crossings` out of the laser and the map, and written anew each time. Do not change it: an entry of your own for the same place, in the list beside it, counts instead.\n"


def runs(on, m, gap=3):
    """[(from, to)] of the metres where something holds; holes of up to `gap` places are closed."""
    k = np.flatnonzero(on)
    if not len(k):
        return []
    cut = np.flatnonzero(np.diff(k) > gap + 1)
    return [(float(m[k[a]]), float(m[k[b]])) for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(k) - 1])]


def surface(road, k, points, beside=6.0):
    """The points that lie on the road's own surface and `beside` it: (metre, metres to the right, is it ground?)."""
    p = road.parts[k]
    q = np.stack([points["x"], points["y"]], 1).astype(float)
    reach = float(np.nanmax(np.maximum(-p["paved_left"], p["paved_right"]))) + beside
    lo, hi = p["c"].min(0) - reach, p["c"].max(0) + reach
    near = np.flatnonzero(((q > lo) & (q < hi)).all(1))
    near = near[np.isfinite(p["tree"].query(q[near], distance_upper_bound=reach)[0])]
    m, off = road.of(k, q[near])
    up = np.asarray(points["z"])[near] - np.interp(m, p["m"], p["up"]) - np.interp(m, p["m"], p["tilt"]) * off
    on = np.abs(up) < FLUSH
    return m[on], off[on], np.asarray(points["kind"])[near][on] == 2


def own_decks(road, k, flat):
    """[(from, to)]: where the survey calls the road's surface something else than ground, over its whole width, it is a deck. Its ends may stand askew: each of eight tracks along the road has its own, and the middle one counts. `flat`: `surface`."""
    p, (m, off, ground) = road.parts[k], flat
    n, first = len(p["m"]), p["m"][0]
    wide = p["lanes_right"] - p["lanes_left"]
    i = np.round(m - first).astype(int)
    ok = (i >= 0) & (i < n)
    i, x, ground = i[ok], (off[ok] - p["lanes_left"][np.clip(i[ok], 0, n - 1)]) / wide[np.clip(i[ok], 0, n - 1)], ground[ok]
    track = np.floor(x * 8).astype(int)
    ok = (track >= 0) & (track < 8)
    if not ok.any() or (~ground[ok]).mean() > OWN:
        return []
    many = lambda which: np.bincount(track[ok & which] * n + i[ok & which], minlength=8 * n).reshape(8, n)
    deck = median_filter(many(~ground) > many(ground), (1, 5))
    out = []
    for a, b in runs(deck.mean(0) > 0.5, p["m"]):
        if b - a < 3:
            continue
        each = []
        some = (p["m"] >= a - 40) & (p["m"] <= b + 40)
        for t in deck:
            hit = [q for q in runs(t[some], p["m"][some]) if q[1] >= a and q[0] <= b]
            if hit:
                each.append(max(hit, key=lambda q: min(q[1], b) - max(q[0], a)))
        if len(each) >= 6:
            out.append(tuple(float(v) for v in np.median(each, 0)))
    return out


def caps(road, k, a, b, flat):
    """How far a deck reaches past the asphalt, left and right: as far as something lies there at its height. Beside another carriageway, half of what is between them."""
    p, (m, off, _) = road.parts[k], flat
    more = (b - a) / 4  # its ends may stand askew
    on = (m > a + more) & (m < b - more)
    m, off, out = m[on], off[on], []
    n = max(len(np.unique(np.floor(m))), 1)
    for side, rim in ((-1, "paved_left"), (1, "paved_right")):
        away = side * (off - np.interp(m, p["m"], p[rim]))
        steps = np.arange(-1.0, 6.0, 0.25)
        full = np.array([len(np.unique(np.floor(m[(away >= v) & (away < v + 0.5)]))) for v in steps]) / n
        end = np.flatnonzero((full < 0.5 * max(np.median(full[:4]), 0.3)) & (steps >= 0))
        wide = float(steps[end[0]]) if len(end) else 6.0
        if not 0.4 <= wide <= 4.0:
            wide = USUAL
        for j, o in enumerate(road.parts):
            if j != k:
                c = road.at(k, (a + b) / 2, side * abs(float(np.interp((a + b) / 2, p["m"], p[rim]))))[:2]
                d, i = o["tree"].query(c)
                lies = float((c - o["c"][i]) @ o["right"][i])
                between = max(lies - o["paved_right"][i], o["paved_left"][i] - lies)
                if d < 40 and 0 < between < 8:
                    wide = min(wide, max(between / 2 - 0.05, 0.3))
        out.append(round(wide, 1))
    return out


def over_us(road, k, deck, at, points, here):
    """A bridge over the road: {at, opening, piers}, or None. It stands open from where the ground beside it begins to rise on the left to where it does on the right; `deck`: what `over.find` found, `at`: about where."""
    line = np.array(deck["line"])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    fine = np.stack([np.interp(np.linspace(0, s[-1], 300), s, line[:, i]) for i in range(3)], 1)
    m, off = road.of(k, fine[:, :2])
    on = (np.abs(off) < 25) & (np.abs(m - at) < 60)
    if on.sum() < 8 or np.ptp(off[on]) < 5:
        return None
    lean, middle = np.polyfit(off[on], m[on], 1)
    p, half = road.parts[k], deck["wide"] / 2 * np.hypot(1, lean)
    x = np.arange(0.25, 70, 0.5)
    up = float(np.interp(middle, p["m"], p["up"]))
    opening = []
    for side, rim, end in ((-1, "paved_left", off.min()), (1, "paved_right", off.max())):
        z = [np.asarray(here(road.at(k, middle + lean * side * x + way * (half + e), side * x)[:, :2])) - up for way in (-1, 1) for e in (1.5, 3.0, 4.5)]
        z = np.median(z, 0)
        least = abs(float(np.interp(middle, p["m"], p[rim]))) + 0.5
        rise = x[(z > FOOT) & (x > least)]
        opening.append(round(side * max(least, min(rise[0] if len(rise) else 70.0, abs(end))), 1))  # it ends there at the latest
    out = {"at": [round(middle, 1), 0.0], "opening": opening}
    # What the laser hit below it, over the height of rails and below the deck, where nobody drives.
    q = np.stack([points["x"], points["y"]], 1).astype(float)
    c = road.at(k, middle)[:2]
    near = np.flatnonzero((np.abs(q - c) < 60).all(1))
    m, off = road.of(k, q[near])
    z = np.asarray(points["z"])[near] - np.interp(m, p["m"], p["up"])
    hit = (np.abs(m - middle - lean * off) < half - 0.5) & (z > 1.0) & (z < 4.0) & (off > opening[0] + 1.5) & (off < opening[1] - 1.5)
    off, paved = np.sort(off[hit]), np.zeros(hit.sum(), bool)
    for j, o in enumerate(road.parts):
        mj, oj = road.of(j, road.at(k, middle + lean * off, off)[:, :2]) if len(off) else (off, off)
        paved |= (oj > np.interp(mj, o["m"], o["paved_left"]) - 0.3) & (oj < np.interp(mj, o["m"], o["paved_right"]) + 0.3)
    if paved.sum() <= 0.5 * len(off):  # more over the lanes: that was a lorry
        for a in np.split(off[~paved], np.flatnonzero(np.diff(off[~paved]) > 1.5) + 1):
            if len(a) >= SEEN and np.ptp(a) < 3:
                out.setdefault("piers", []).append(round(float(np.median(a)), 1))
    return out


def beside(road, k, row, here):
    """Where the survey goes on over a small bridge as if it were ground: its ends out of the hollows that lie on both sides of it. [from, to] or None."""
    p = road.parts[k]
    m = np.arange(row["from"] - 25, row["to"] + 25.5, 0.5)
    ends = []
    for side, rim in ((-1, "paved_left"), (1, "paved_right")):
        z = np.min([np.asarray(here(road.at(k, m, np.interp(m, p["m"], p[rim]) + side * v)[:, :2])) for v in (3.0, 4.5)], 0) - np.interp(m, p["m"], p["up"])
        deep = z < (z.min() + np.median(z)) / 2
        hit = [q for q in runs(deep, m, 2) if q[1] > row["from"] - 6 and q[0] < row["to"] + 6]
        if z.min() > np.median(z) - 0.8 or not hit:
            return None
        ends.append(max(hit, key=lambda q: q[1] - q[0]))
    return [round(float(v), 1) for v in np.mean(ends, 0)]


def entry(road, row, decks, points, here, flat):
    """The entry for one row of the list: (kind, {...}, is it sure?) or None where nothing can be said. Sure is what two of them say that know nothing of each other."""
    k, about, by = row["stretch"] - 1, (row["from"] + row["to"]) / 2, "; ".join(row["map"] + row["below"] + row["laser"])
    if row["is"] == "over" and row["deck"] and not row["itself"]:
        near = [d for d in decks if np.abs((v := road.of(k, np.array(d["line"])[:, :2]))[0][np.abs(v[1]).argmin()] - about) < 25]
        for d in sorted(near, key=lambda d: np.hypot(*(np.array(d["line"])[:, :2] - road.at(k, about)[:2]).T).min()):
            if got := over_us(road, k, d, about, points, here):
                return "over", got | {"why": f"measured: {by}; it stands open as far as the ground beside it is level" + ("; the laser hit its pillars" if "piers" in got else "; the laser hit no pillar below it" + (", but it is wide: look for one" if np.ptp(got["opening"]) > WIDE else ""))}, bool(row["map"])
    if row["is"] == "tunnel" and (turn := next((q for q in row["laser"] if "turn = " in q), None)):
        lean = json.loads(turn.split("turn = ")[1].split("]")[0] + "]")
        return "tunnel", {"along": [row["from"], row["to"]]} | ({"turn": lean} if any(lean) else {}) | {"why": f"measured: {by}"}, bool(row["map"])
    if row["is"] == "bridge" and row["exact"]:
        a, b = row["from"], row["to"]
        two = bool(row["map"] or row["below"] or row["itself"]) or sum(w in by for w in ("but a deck", "below the road", "a hollow")) > 1
        return "bridge", {"along": [a, b], "caps": caps(road, k, a, b, flat), "why": f"measured: {by}"}, two and b - a >= 4
    if row["is"] in ("bridge", "below") and (ends := beside(road, k, row, here)) and ends[1] - ends[0] >= 2:
        return "bridge", {"along": ends, "caps": caps(road, k, *ends, flat), "why": f"measured beside the road, whose ends of the deck nobody saw: {by}"}, False
    if row["is"] == "bridge" and row["to"] - row["from"] >= 2:
        return "bridge", {"along": [row["from"], row["to"]], "caps": caps(road, k, row["from"], row["to"], flat), "why": f"its ends are only the map's: {by}"}, False
    return None


def text(kind, one, stretch=None, long=None):
    """An entry as it is written into a recipe. `long`: of a closed way, whose metres begin anew."""
    if long:
        one = {n: [round(v % long, 1) for v in w] if n == "along" else [round(w[0] % long, 1), w[1]] if n == "at" else w for n, w in one.items()}
    word = lambda v: json.dumps(v, ensure_ascii=False)
    return f"[[{kind}]]\n" + (f"stretch = {stretch}\n" if stretch else "") + "".join(f"{n} = {word(v)}\n" for n, v in one.items())


def written(file, rows, road, decks, points, here, stretches=True, long=None):
    """Entries for all rows that nobody has written down (`told` has marked them): the sure ones go into `file`, the others are told, to be looked at. -> [(row, text, sure)]"""
    out, flat = [], {}
    for r in rows:
        if r["said"] or r["small"]:
            continue
        k = r["stretch"] - 1
        if k not in flat:
            flat[k] = surface(road, k, points)
        if got := entry(road, r, decks, points, here, flat[k]):
            p = road.parts[k]
            whole = stretches or p["from"] <= r["from"] and r["to"] <= p["to"]  # a lap's own may not lie over its start line
            out.append((r, text(got[0], got[1], r["stretch"] if stretches else None, long), got[2] and whole))
    sure = [t for _, t, s in out if s]
    if sure:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(HEAD + "\n" + "\n".join(sure))
    else:
        file.unlink(missing_ok=True)
    return out
