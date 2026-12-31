"""Bridges over the road, found in the laser's points: whatever the open map says there, a deck is a level sheet of points high over the lanes, wider than any gantry, that goes on to both sides until it meets the ground."""

import numpy as np

import spans

LEAST = 4.0  # metres along the road: a sheet narrower than this is a gantry with its boards, or a pipe
FLAT, FULL = 0.7, 0.5  # a deck: this share of its points lies within a quarter of a metre of one plane, and it has this many of them a square metre, of what the road has. A tree's crown over the road is not flat, wires are not full


def sheet(q, z):
    """Which share of the points lies on one plane, which may slope as a road does."""
    a = np.c_[q - q.mean(0), np.ones(len(q))]
    good = np.ones(len(q), bool)
    for _ in range(6):
        off = np.abs(z - a @ np.linalg.lstsq(a[good], z[good], rcond=None)[0])
        good = off <= max(0.15, np.median(off))
    return float((off < 0.25).mean())


def a_square_metre(q):
    """How many points stand on a square metre where there are any."""
    return len(q) / max(len(np.unique(np.floor(q).astype(int), axis=0)), 1)


def find(road, points, here, floor=3.6, roof=16.0):
    """[{line: [[east, north, height of the deck], ...], wide: [left, right] of that line, stretches}], each deck once, however many lanes it crosses."""
    use = points["kind"] == 255
    q, z = np.stack([points["x"][use], points["y"][use]], 1).astype(float), points["z"][use].astype(float)
    over, taken = [], []
    all_ = np.stack([points["x"], points["y"]], 1).astype(float)[~use]
    for k, part in enumerate(road.parts):
        road_has = a_square_metre(all_[part["tree"].query(all_, distance_upper_bound=2.0)[0] < 2])
        near = part["tree"].query(q, distance_upper_bound=9.0)[0] < 9
        m, off = road.of(k, q[near])
        up = z[near] - np.interp(m, part["m"], part["up"]) - np.interp(m, part["m"], part["tilt"]) * off
        lanes = (off > np.interp(m, part["m"], part["lanes_left"])) & (off < np.interp(m, part["m"], part["lanes_right"])) & (up > floor) & (up < roof)
        # In every metre of the road: how many of the metre squares across the lanes have something above them.
        first, n = part["m"][0], int(np.ceil(part["m"][-1] - part["m"][0])) + 1
        a, b = (m[lanes] - first).astype(int), np.floor(off[lanes] + 20).astype(int)
        cover = np.zeros((n, 40), bool)
        cover[np.clip(a, 0, n - 1), np.clip(b, 0, 39)] = True
        full = cover.sum(1) >= 0.7 * np.interp(first + np.arange(n), part["m"], part["lanes_right"] - part["lanes_left"])
        edge = np.flatnonzero(np.diff(np.r_[0, full.astype(int), 0]))
        for i, j in zip(edge[::2], edge[1::2]):
            if j - i < LEAST or not part["from"] <= first + (i + j) / 2 <= part["to"]:
                continue
            c = road.at(k, first + (i + j) / 2)[:2]
            in_it = lanes & (m >= first + i) & (m <= first + j)
            if near_deck(over, c[None], 2.0).any() or any(np.hypot(*(c - t)) < 4 for t in taken):  # found already, from another lane
                continue
            taken.append(c)
            if sheet(q[near][in_it], z[near][in_it]) < FLAT or a_square_metre(q[near][in_it]) < FULL * road_has:
                continue
            if (one := follow(q, z, q[near][in_it], z[near][in_it], here)) is not None:
                over.append(one)
    return over


def follow(q, z, seed, seed_z, here, step=2.0, most=150.0):
    """From the sheet over the lanes along its own way, to both sides, until it lies on the ground. Its way is across what lies below it, or along it; the longer of the two is the bridge."""
    c = seed.mean(0)
    near = np.hypot(*(q - c).T) < most
    q, z = q[near], z[near]
    # Points that hang together with the seed: at every step sideways the height changes by a hand, not by a metre.
    cell = 1.0
    key = lambda p: np.floor((p - c) / cell).astype(int)
    top = {}
    for (i, j), h in zip(map(tuple, key(q)), z):
        top.setdefault((i, j), []).append(h)
    top = {k: float(np.percentile(v, 60)) for k, v in top.items()}
    start = {t for t in map(tuple, key(seed)) if t in top}
    seen, todo = set(start), list(start)
    while todo:
        i, j = todo.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            t = (i + di, j + dj)
            if t in top and t not in seen and abs(top[t] - top[i, j]) < 0.35:
                seen.add(t)
                todo.append(t)
    p = np.array(sorted(seen), float) * cell + cell / 2 + c
    h = np.array([top[t] for t in sorted(seen)])
    free = h - here(p) > 1.0
    if free.sum() < 40:
        return None
    p, h = p[free], h[free]
    centre = p.mean(0)
    _, _, axes = np.linalg.svd(p - centre, full_matrices=False)
    way = axes[0]
    s, t = (p - centre) @ way, (p - centre) @ np.array([way[1], -way[0]])
    # A deck may lie in a bend: its middle is taken anew every few metres.
    at = np.arange(np.percentile(s, 0.5), np.percentile(s, 99.5) + step, step)
    rows = []
    for a in at:
        on = np.abs(s - a) < 2 * step
        if on.sum() > 12:
            lo, hi = np.percentile(t[on], [3, 97])
            mid = np.abs(t[on] - (lo + hi) / 2) < max((hi - lo) / 4, 1)
            rows.append((a, lo, hi, np.median(h[on][mid]) if mid.any() else np.median(h[on])))
    rows = np.array(rows)
    if len(rows) < 3:
        return None
    wide = float(np.median(rows[:, 2] - rows[:, 1])) + 0.6  # half a cell is lost on each side
    middle = np.polyval(np.polyfit(rows[:, 0], (rows[:, 1] + rows[:, 2]) / 2, 2 if len(rows) > 8 else 1), rows[:, 0])
    level = np.polyval(np.polyfit(rows[:, 0], rows[:, 3], 2 if len(rows) > 8 else 1), rows[:, 0])
    line = centre + rows[:, :1] * way + middle[:, None] * np.array([way[1], -way[0]])
    return {"line": np.c_[line, level].round(3).tolist(), "wide": round(wide, 2)}


def footprint(one, more=0.0):
    """Its outline on the map."""
    q = np.array(one["line"])[:, :2]
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    right = np.stack([d[:, 1], -d[:, 0]], 1) * (one["wide"] / 2 + more)
    return np.concatenate([q - right, (q + right)[::-1]])


def own(road, one, rims, step=2.0):
    """How much of a deck is the road itself, on its own bridge: where a slip road goes below it, or the road under itself, the laser finds a deck there as well. The rest of it may be the carriageway beside."""
    line = np.array(one["line"])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    at = np.arange(0, s[-1] + step / 2, step)
    c = np.stack([np.interp(at, s, line[:, k]) for k in range(3)], 1)
    d = np.gradient(c[:, :2], axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    across = np.arange(-one["wide"] / 2 + 0.5, one["wide"] / 2, step)
    p = np.concatenate([np.c_[c[:, :2] + v * np.stack([d[:, 1], -d[:, 0]], 1), c[:, 2]] for v in across])
    is_road = np.zeros(len(p), bool)
    for k, part in enumerate(road.parts):
        for i in np.array_split(np.arange(len(part["m"])), max(1, len(part["m"]) // 60)):  # piece by piece: the road may go by twice
            to = p[:, None, :2] - part["c"][i][None]
            j = np.hypot(*np.moveaxis(to, 2, 0)).argmin(1)
            m = part["m"][i][j] + (to[np.arange(len(p)), j] * part["ahead"][i][j]).sum(1)
            off = (to[np.arange(len(p)), j] * part["right"][i][j]).sum(1)
            lo, hi = rims(k, m)
            inside = (m >= part["m"][i[0]] - 1) & (m <= part["m"][i[-1]] + 1)
            is_road |= inside & (off > lo) & (off < hi) & (np.abs(road.at(k, m, off)[:, 2] - p[:, 2]) < 1.0)
    return float(is_road.mean())


def piers(road, one, rims, least=1.2):
    """Where it stands: in the middle of every strip of ground between the roads below it, and beside the outermost, when the way to its ends is long. `rims(k, metre)`: both rims of the asphalt there. Metres along its line."""
    line = np.array(one["line"])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    fine = np.arange(0, s[-1], 0.25)
    p = np.stack([np.interp(fine, s, line[:, k]) for k in (0, 1)], 1)
    paved = np.zeros(len(fine), bool)
    for k in range(len(road.parts)):
        m, off = road.of(k, p)
        lo, hi = rims(k, m)
        paved |= (off > lo) & (off < hi) & (np.abs(off) < 40)
    edge = np.flatnonzero(np.diff(np.r_[1, paved.astype(int), 1]))
    out = []
    for i, j in zip(edge[::2], edge[1::2]):  # strips without asphalt
        a, b = fine[i], fine[min(j, len(fine) - 1)]
        first, last = i == 0, j >= len(fine) - 1
        if b - a < least:
            continue
        if not first and not last:
            out.append((a + b) / 2)
        elif b - a > 9:  # beside the hard shoulder, a rail's room behind its rim
            out.append(b - 2.5 if first else a + 2.5)
    return np.round(out, 2).tolist()


def by_hand(road, said, step=2.0):
    """A bridge that no laser has: square across the road at its place, or turned by `turn` degrees clockwise, level, from one side of its opening to the other and some metres on."""
    k = said["stretch"] - 1
    c, d = road.at(k, said["at"][0]), road.at(k, said["at"][0] + 1.0)[:2] - road.at(k, said["at"][0] - 1.0)[:2]
    a = np.arctan2(d[0], d[1]) + np.pi / 2 + np.radians(said.get("turn", 0.0))
    way, far = np.array([np.sin(a), np.cos(a)]), 1 / max(np.cos(np.radians(said.get("turn", 0.0))), 0.3)
    v = np.arange((said["opening"][0] - 4) * far, (said["opening"][1] + 4) * far + step, step)
    return {"line": np.c_[c[:2] + v[:, None] * way, np.full(len(v), c[2] + said["top_m"])].round(3).tolist(), "wide": float(said["wide_m"])}


def as_read(road, over, said):
    """What somebody saw below a bridge that the laser found: between which two walls it is open, and where it stands in between. All of it in metres to the right of the road's line; the laser looks at a deck from above and knows neither."""
    k = said["stretch"] - 1
    c = road.at(k, said["at"][0])[:2]
    away = lambda one: np.hypot(*(np.array(one["line"])[:, :2] - c).T).min()
    if not over or away(one := min(over, key=away)) > 15:
        if not {"top_m", "wide_m"} <= set(said):
            raise SystemExit(f"[[over]] at {said['at'][0]}: the laser has no bridge over the road there. Say how high its surface is over the road, top_m, and how wide it is, wide_m; `turn` if it does not go square across")
        one = by_hand(road, said)
        over.append(one)
    line = np.array(one["line"])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    # It may go on in both directions as it lies: a wall can stand behind what the laser took for the deck's end.
    way = [(line[0] - line[1]) / (s[1] - s[0]), (line[-1] - line[-2]) / (s[-1] - s[-2])]
    line, s = np.concatenate([[line[0] + 20 * way[0]], line, [line[-1] + 20 * way[1]]]), np.r_[-20, s, s[-1] + 20]
    fine = np.arange(s[0], s[-1], 0.1)
    p = np.stack([np.interp(fine, s, line[:, i]) for i in range(3)], 1)
    off = road.of(k, p[:, :2])[1]
    at = lambda v: float(fine[np.abs(off - v).argmin()])
    a, b = sorted(at(v) for v in said["opening"])
    a, b = a - 0.5, b + 0.5  # the wall under its end is a metre thick
    keep = np.unique(np.r_[a, s[(s > a + 1) & (s < b - 1)], b])
    one["found"], one["cut"] = one["line"], True  # as the laser had it: behind the wall the road goes on over a bank that nobody has measured
    one["line"] = np.stack([np.interp(keep, s, line[:, i]) for i in range(3)], 1).round(3).tolist()
    one |= {n: said[n] for n in spans.KEYS.split() if n in said}
    one["piers"] = [round(at(v) - a, 2) for v in said.get("piers", [])]
    one["walls"] = 9.0


def stands(road, one, said):
    """The pillars somebody saw under a deck that is the road's own bridge: [east, north, height of the deck, turn, width]."""
    k, line = said["stretch"] - 1, np.array(one["line"])
    out = []
    for v in said.get("piers", []):
        p = road.at(k, said["at"][0], v)
        i = int(np.hypot(*(line[:, :2] - p[:2]).T).argmin())
        d = line[min(i + 1, len(line) - 1), :2] - line[max(i - 1, 0), :2]
        out.append([*p[:2].round(3).tolist(), round(float(line[i, 2]), 3), float(np.degrees(np.arctan2(d[0], d[1]))), one["wide"]])
    return out


def near_deck(over, q, more=1.0):
    """Which places lie under one of them."""
    import shapely

    bad = np.zeros(len(q), bool)
    for one in over:
        bad |= shapely.contains_xy(shapely.Polygon(footprint(one, more)), q)
    return bad
