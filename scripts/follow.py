"""The road of one tile, drawn after its own paint: from the piece that is given at a cut along the painted lines to the next one, a window of the photo after the other, each pulled straight. Then as builders
lay a road out, of straights, even bends and what eases between them (`asbuilt.fit`), with height and fall out of the bare ground. Writes `road.csv` and `lines.csv` into the tile's folder, and pictures to look at.

The next cut was measured by itself: how far the followed lines lie beside it when they arrive says how good all of it is."""

import json
import tomllib

import numpy as np
from PIL import Image, ImageDraw
from scipy import sparse as sp
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import asbuilt
import built
import led
import road
import seam
import squares

NEXT = 20.0  # metres from window to window
REACH = 45.0  # each looks so far before and behind
# How a road may differ from what the window before let one expect: little.
FINE = (((6e-4, 6e-5, 0, 4), (1.5e-4, 1.5e-5, 0, 4)), ((4e-4, 0, 5e-7, 3), (1.3e-4, 0, 1.6e-7, 3)), ((4e-5, 5e-6, 0, 3),))
NEAR = 0.45  # a line so near to where one was seen in the window before is the same
WAVE = 30.0  # waves of the road's height that are shorter are the survey's grain
TURN = 60.0  # the same for its fall to the side
ASIDE = 0.95  # so far the inner edge line moves over where the asphalt gives way to concrete and all is painted anew


def follow(way, photo, strand, until, dark=()):
    """The painted lines from the beginning of a cut's piece over `until` metres of road: [{s, at, ahead, run, lines, rims}], places in the map's metres. `dark`: from which metre to which of them it runs in a tunnel; the photo shows what lies over it, and the
    road goes beside the open map's line as it did before the mouth."""
    rows = np.array(strand["rows"], float)
    c, a, s = rows[0, 1:3], np.arctan2(rows[0, 6], rows[0, 5]), rows[0, 0]
    known = [dict(q, seen=s) for q in strand["lines"] if q["share"] > 0.2]
    last = np.array([0.0, 1 / strand["radius_m"] if strand["radius_m"] else 0.0, 0.0])
    lo, hi = strand["lanes_between"]
    room = (lo - 5.5, hi + 6.0)
    out, beside = [], None
    while True:
        if any(p < s < q for p, q in dark) and s < until:
            if beside is None:
                far = strand["metre"] + s + np.arange(-60, 60.5, 0.5)
                i = np.hypot(*(way.at(far) - c).T).argmin()
                h = way.heading(far[i])
                beside = far[i], float((c - way.at(far[i])) @ [h[1], -h[0]])
            out.append({"s": s, "c": c, "a": a, "bend": last[1], "rate": 0.0, "lines": [], "rims": [None, None], "matched": 0, "shift": 0.0, "dark": True})
            beside, s = (beside[0] + NEXT, beside[1]), s + NEXT
            h = way.heading(beside[0])
            c, turned = way.at(beside[0]) + beside[1] * np.array([h[1], -h[0]]), np.arctan2(h[1], h[0])
            last, a = np.array([0.0, ((turned - a + np.pi) % (2 * np.pi) - np.pi) / NEXT, 0.0]), a + (turned - a + np.pi) % (2 * np.pi) - np.pi
            known = [dict(k, seen=s) for k in known]
            continue
        beside = None
        ahead = np.array([np.cos(a), np.sin(a)])
        wide = max(-room[0], room[1]) + 1
        s_, e, rgb = seam.straightened(photo, way.zero, c, ahead, (0.0, last[1], last[2]), REACH, wide)
        own = (e > room[0]) & (e < room[1])
        more = np.array(seam.straight(np.nan_to_num(rgb).mean(2)[:, own], s_, e[own], FINE))
        run = np.array([more[0], last[1] + more[1], last[2] + more[2]])
        s_, e, rgb = seam.straightened(photo, way.zero, c, ahead, run, REACH, wide)
        lines, left, right, _ = seam.lines_in(rgb, e, room)
        # The middle keeps its distance from the paint: what was seen before is where it was, or everything has moved aside by the same.
        pairs = [(q["at"] - k["at"], min(q["share"], 0.6) * min(q["bright"], 60)) for q in lines for k in known if abs(q["at"] - k["at"]) < NEAR]
        shift = 0.0
        if pairs:
            d, w = np.array(sorted(pairs)).T
            shift = float(np.interp(w.sum() / 2, np.cumsum(w) - w / 2, d))
        a += run[0]
        side = np.array([np.sin(a), -np.cos(a)])
        c = c + shift * side
        lines = [q | {"at": round(q["at"] - shift, 3)} for q in lines]
        rims = [None if v is None else v - shift for v in (left, right)]
        out.append({"s": s, "c": c, "a": a, "bend": run[1], "rate": run[2], "lines": lines, "rims": rims, "matched": len(pairs), "shift": shift})
        fresh = [dict(q, seen=s) for q in lines if q["share"] > 0.2]
        known = fresh + [k for k in known if s - k["seen"] < 120 and all(abs(k["at"] - q["at"]) > NEAR for q in fresh)]
        if s >= until:
            return out
        # On along the run to the next window.
        p, r = seam.line_at(c, [np.cos(a), np.sin(a)], (0.0, run[1], run[2]), np.array([NEXT]))
        c, a, s = p[0], a + run[1] * NEXT + run[2] * NEXT**2 / 2, s + NEXT
        last = np.array([0.0, run[1] + run[2] * NEXT, run[2] * 0.7])


def one_way_sides(windows, first):
    """The same on a road with traffic one way. It is laid after its inner edge line, which so stays about where it began: worn thin it is still the one, and a whole one beside it belongs to the other road or is a kerb.
    The outer edge is chosen over all windows at once: the nearest whole line that is no joint in the concrete, changing as seldom as what is seen allows; where it is broken into blocks for long, the lanes go on beyond it."""
    seen, was = [], first[0]
    for lines, _ in windows:
        left = next((min(at, key=lambda v: abs(v - was)) for far in (NEAR, ASIDE) for share in (0.75, 0.45)
                     if (at := [q["at"] for q in lines if q["share"] > share and abs(q["at"] - was) < far and abs(q["at"] - first[0]) < ASIDE])), None)
        was = was if left is None else left
        # Joints and patches run on without a gap too, but nearer than a lane is wide to the dashes, which have a lane on either side.
        dashes = [q for q in lines if 0.25 < q["share"] < 0.42 and abs(q["at"]) < 12]
        paint = max((q["bright"] for q in dashes), default=0)
        dashes = [q["at"] for q in dashes if q["bright"] > 0.5 * paint]
        can = [(q["at"], q["share"]) for q in lines if q["share"] > 0.45 and q["at"] > first[0] + 4.5 and q["bright"] > 0.3 * paint]
        lane = [d for d in dashes if any(share > 0.75 and 2.8 < v - d < 4.6 for v, share in can)]
        can = [(v, share) for v, share in can if not any(0.3 < v - d < 2.6 for d in dashes) and not any(0.3 < d - v < 2.6 for d in lane)]
        seen.append((left, can))
    # The cheapest way through the windows; the last place of each is "not seen", which keeps the line it came from in mind.
    ways = [(0.0, first[1], [])]
    for _, can in seen:
        new = {}
        for cost, at, before in ways:
            for v, share in can + [(None, 0)]:
                here = 0.8 if v is None else 3 * max(0, 0.75 - share) + 0.5 * sum(w > 0.75 and u < v - NEAR for u, w in can) + (0 if abs(v - at) < NEAR else 1.5)
                key = round(at if v is None else v, 1), v is None
                if key not in new or cost + here < new[key][0]:
                    new[key] = (cost + here, at if v is None else v, before + [v])
        ways = sorted(new.values(), key=lambda q: q[0])[:12]
    return np.array([[np.nan if v is None else v for v in (left, right)] for (left, _), right in zip(seen, min(ways, key=lambda q: q[0])[2])], float).reshape(-1, 2)


def sides(windows, first, one_way):
    """At every window the two sides of the lanes: the lines that go on from the window before, or, where one ends, those that a road has there. nan where nothing is seen. `windows`: [(lines, rims)]."""
    if one_way:
        return one_way_sides(windows, first)
    l, r = first
    out = []
    for lines, rims in windows:
        whole = [q["at"] for q in lines if q["share"] > 0.75]
        a, b = seam.through(lines, rims, one_way)
        near = lambda v: min(whole, key=lambda q: abs(q - v), default=None)
        keep = [near(v) if near(v) is not None and abs(near(v) - v) < NEAR else None for v in (l, r)]
        new = [k if k is not None else n for k, n in zip(keep, (a, b))]
        # A side that is not seen, or only something far off that no lane explains, is left to the windows round about.
        if new[0] is not None and new[1] is not None and 4.5 < new[1] - new[0] < 25:
            l, r = new
        elif keep[0] is not None:
            l, new = keep[0], [keep[0], None]
        elif keep[1] is not None:
            r, new = keep[1], [None, keep[1]]
        else:
            new = [None, None]
        out.append([np.nan if v is None else v for v in new])
    return np.array(out, float)


def lay_out(found, side, begin, end, long):
    """The road's line as somebody would have built it, after the followed paint: places a metre apart, half the width that went with it, curvature, and what was seen. `begin`, `end`: the given pieces, which count in full."""
    one_way = begin["one_way"]
    a, b = begin["lanes_between"]
    half = seam.INNER if one_way else (b - a) / 2
    # Where the inner edge line has moved over, the road's line goes with it, but calmly: the lanes do not swing because their edge was painted anew.
    aside = np.zeros(len(found))
    if one_way and (ok := np.isfinite(side[:, 0])).any():
        aside = gaussian_filter1d(np.interp(np.arange(len(found)), np.nonzero(ok)[0], side[ok, 0] - a), 3, mode="nearest")
    edges = []
    for k, v in enumerate((a, b)):
        given = []
        for one in (begin, end):
            g, w = np.array(one["rows"]), (2 * k - 1) * half if one_way else one["lanes_between"][k]
            given.append((g[:, 0] + (0 if one is begin else long), g[:, 1:3] + w * np.stack([g[:, 6], -g[:, 5]], 1)))
        # On one side of a wide road the line hangs on the inner edge; the other side helps as long as it keeps its distance, and says nothing where lanes begin or end.
        at, p, seen = [], [], []
        for f, x, o in zip(found, side[:, k], aside):
            if not seam.HELD + 8 < f["s"] < long - seam.HELD - 8:
                continue
            known = np.isfinite(x) and not (one_way and k and abs(x - v - o) > NEAR)
            if one_way:
                x = (2 * k - 1) * half + (x - v if known and (k or abs(x - v - o) < 0.12) else o)
            elif not known:
                x = v
            # Where the edge is not seen the followed line still says how the road bends; a chord from one seen place to the next would not.
            at.append(f["s"])
            p.append(f["c"] + x * np.array([np.sin(f["a"]), -np.cos(f["a"])]))
            seen += [f["s"]] * bool(known)
        s = np.concatenate([given[0][0], at, given[1][0]])
        q = np.concatenate([given[0][1], np.array(p).reshape(-1, 2), given[1][1]])
        fine = np.arange(s[0], s[-1] + 0.01, 0.5)
        edges.append((np.stack([PchipInterpolator(s, q[:, j])(fine) for j in (0, 1)], 1), fine, np.concatenate([given[0][0], seen, given[1][0]])))
    middle = road.even((edges[0][0] + edges[1][0]) / 2, 1.0, False)
    tree = cKDTree(middle)

    def look(q, right, half, turn):
        out = []
        for sign, (e, fine, s) in zip((-1, 1), edges):
            v = road.reach_to(q, right, sign, e, False)
            # Between two windows that saw the line it is known; across a longer gap only that the road went about there.
            i = np.interp(cKDTree(e).query(q + sign * right * half[:, None])[1], np.arange(len(fine)), fine)
            gap = np.diff(s)[np.clip(np.searchsorted(s, i) - 1, 0, len(s) - 2)]
            sure = np.where((i <= seam.HELD) | (i >= long - seam.HELD), 20.0, np.where(gap < 2.5 * NEXT, 0.8, 0.05))
            out += [np.where(np.isfinite(v), v, half), np.where(np.isfinite(v), sure, 0)]
        return out

    return asbuilt.fit(middle, np.full(len(middle), half), look, closed=False)


def paint(way, photo, c, right, first, one_way, room, dark=()):
    """What is painted along the finished line: the photo pulled straight along it, a window of 30 m every 10 m: ([(row, lines)], sides of the lanes, rims of the asphalt)."""
    fine = np.arange(0, len(c) - 1, seam.ALONG)
    e = np.arange(room[0] - 1, room[1] + 1, seam.ACROSS)
    on = lambda v: np.interp(fine, np.arange(len(c)), v)
    p, r = np.stack([on(c[:, 0]), on(c[:, 1])], 1), np.stack([on(right[:, 0]), on(right[:, 1])], 1)
    every, reach = int(10 / seam.ALONG), int(15 / seam.ALONG)
    out = []
    for i in range(0, len(fine), every):
        k = slice(max(i - reach, 0), min(i + reach, len(fine)))
        lines, *rims, _ = seam.lines_in(photo.at(p[k, None] + e[None, :, None] * r[k, None] + way.zero), e, room)
        if any(p < i * seam.ALONG < q for p, q in dark):
            lines, rims = [], [None, None]
        out.append((i * seam.ALONG, lines, rims))
    side = sides([q[1:] for q in out], first, one_way)
    rims = [seam.shoulder(lines, [None if np.isnan(v) else v for v in s], rim, one_way) for (_, lines, rim), s in zip(out, side)]
    return out, side, np.array([[np.nan if v is None else v for v in q] for q in rims], float)


def heights(way, cache, c, right, left, far, spans, decks=None):
    """Height of the middle and fall to the right at every metre: one calm surface through the bare ground between the edge lines. `spans`: which rows lie on a bridge, where the bare ground is that below;
    there the deck's own points count, `decks(places) -> heights`, and where there are none the road goes over as it came."""
    n = len(c)
    lo, hi = np.nan_to_num(left, nan=-2.5) + 0.2, np.nan_to_num(far, nan=2.5) - 0.2
    x = lo[:, None] + np.linspace(0, 1, 12)[None] * (hi - lo)[:, None]
    p = c[:, None] + x[..., None] * right[:, None]
    z = seam.ground_at(way, cache, p.reshape(-1, 2)).reshape(n, -1)
    z[spans] = np.nan
    row, off, val = np.repeat(np.arange(n), x.shape[1]), x.ravel(), z.ravel()
    by_laser = 0
    if decks is not None and spans.any():
        q, w = decks
        d, i = cKDTree(c[spans]).query(q)
        i = np.flatnonzero(spans)[i]
        a = ((q - c[i]) * right[i]).sum(1)
        on = (a > lo[i]) & (a < hi[i])
        row, off, val = np.r_[row, i[on]], np.r_[off, a[on]], np.r_[val, w[on]]
    ok = np.isfinite(val)
    row, off, val = row[ok], off[ok], val[ok]
    m = len(val)
    a = sp.csr_matrix((np.r_[np.ones(m), off], (np.r_[np.arange(m), np.arange(m)], np.r_[row, n + row])), (m, 2 * n))
    d3, d2 = asbuilt.ring(n, {-1: -1.0, 0: 3.0, 1: -3.0, 2: 1.0}, False), asbuilt.ring(n, {-1: 1.0, 0: -2.0, 1: 1.0}, False)
    per = m / n
    calm = sp.block_diag([per * (WAVE / 2 / np.pi) ** 6 * d3.T @ d3, per * float((off**2).mean()) * (TURN / 2 / np.pi) ** 4 * d2.T @ d2])
    base = float(np.median(val))
    w = np.ones(m)
    # Over a bridge the first guess is what goes over from one end to the other; only then the points on it, and not the cars and rails there, find the deck.
    w[spans[row]] = 0
    for k in range(14):
        f = splu((a.T @ sp.diags(w) @ a + calm + 1e-9 * sp.identity(2 * n)).tocsc()).solve(a.T @ (w * (val - base)))
        miss = val - base - a @ f
        w = 1 / (1 + (miss / (0.03 + 0.3 * 0.6**k)) ** 2)
    if spans.any():
        by_laser = int(((np.bincount(row, w > 0.3, minlength=n) >= 3) & spans).sum())
    return base + f[:n], f[n:], float(np.sqrt(np.average(miss**2, weights=w))), by_laser


def run_in(way, t, k_begin, k_end, seams):
    """The given pieces at both ends of a stretch of the road: (strand at its beginning, strand at its end)."""
    def at(metre):
        for one in seams.values():
            for s in one["strands"]:
                if s["driven"] and abs(s["metre"] - metre) < 0.05:
                    return s
        raise SystemExit(f"{t['id']}: no cut is measured at metre {metre:.0f}: run `seams`")

    return at(k_begin), at(k_end)


def across(way, t, seams):
    """The other carriageway of a road of which this one takes only one: it has to be there, and it is laid like the driven one, from the cut where its traffic comes in to the cut where it goes out."""
    a, b = t["road"][0]
    come, go = [], []
    if len(t["road"]) == 1:
        for one in seams.values():
            for s in one["strands"]:
                if not s["driven"] and s["one_way"] and s["rows"]:
                    driven = next(q for q in one["strands"] if q["driven"])
                    g, d = np.array(s["rows"], float), np.array(driven["rows"], float)
                    along = g[len(g) // 2, 5:7] @ d[len(d) // 2, 5:7] > 0
                    first = abs((driven["metre"] - a + 1) % way.long - 1) < 1
                    (come if along == first else go).append(s)
    elif len(t["road"]) == 2:
        # Interchange tile: stretch 1 is a one-way motorway cut-to-cut, and one cut has a non-driven opposing
        # carriageway whose matching opposite end at the other cut is driven by stretch 2.
        s_begin, s_end = run_in(way, t, a, b, seams)
        if s_begin["one_way"] and s_end["one_way"]:
            for one in seams.values():
                strands = one["strands"]
                for s in strands:
                    if not s["one_way"] or not s["rows"]:
                        continue
                    on_begin = any(q is s_begin for q in strands)
                    on_end = any(q is s_end for q in strands)
                    if not (on_begin or on_end) or s is s_begin or s is s_end:
                        continue
                    ref = s_begin if on_begin else s_end
                    g, d = np.array(s["rows"], float), np.array(ref["rows"], float)
                    # Opposing direction to stretch 1: enters tile at s_end, leaves tile at s_begin.
                    if g[len(g) // 2, 5:7] @ d[len(d) // 2, 5:7] < 0:
                        (come if on_end else go).append(s)
    if not come and not go:
        return []
    if len(come) != 1 or len(go) != 1:
        print(f"  beside it {len(come)} carriageways come in at the cuts and {len(go)} go out: none of them is laid here")
        return []
    # A metre says in this tile which road is meant: the other one's begin whole kilometres further on, behind the last of the driven one.
    return [(a + 1000.0 * np.ceil((b - a) % way.long / 1000 + 0.05), None, come[0], go[0])]


def arrives(found, end):
    """How far along the followed line the next cut lies."""
    g = np.array(end["rows"], float)
    j = np.abs(g[:, 0]).argmin()
    d = [(np.hypot(*(f["c"] - g[j, 1:3])), f["s"] + float((g[j, 1:3] - f["c"]) @ [np.cos(f["a"]), np.sin(f["a"])])) for f in found]
    return min(d)[1] if min(d)[0] < 1.5 * NEXT else None


def in_turn(c, q, first, ahead=40):
    """The nearest place of the line `c` to each of the places `q`, which come one after the other along it: looked for near the one before, because a road that crosses over itself is close by twice. `first`: where the first one lies."""
    out, i = np.empty(len(q), int), int(first)
    for n, p in enumerate(q):
        k = np.arange(max(i - 5, 0), min(i + ahead, len(c)))
        i = int(k[((c[k] - p) ** 2).sum(1).argmin()])
        out[n] = i
    return out


def met(found, side, one, at, close=0.6):
    """The sides of the lanes at a cut, for a road followed between its two edges. Where the followed middle meets the given line, both sides lie as far from it as they were followed, and it goes straight on; else as the cut says."""
    f = min(range(len(found)), key=lambda i: abs(found[i]["s"] - at))
    g = np.array(one["rows"], float)
    i = np.hypot(*(g[:, 1:3] - found[f]["c"]).T).argmin()
    aside = (found[f]["c"] - g[i, 1:3]) @ [g[i, 6], -g[i, 5]]
    half = (side[f][1] - side[f][0]) / 2
    return [-half, half] if abs(aside) < close else one["lanes_between"]


def evenly(c, a, long, begin, end):
    """The same as `metres` for a road that has none on the map: evenly from cut to cut."""
    tree, t = cKDTree(c), built.heading(c, False)[0]
    at = []
    for one in (begin, end):
        g = np.array(one["rows"], float)
        q = g[np.abs(g[:, 0]).argmin(), 1:3]
        k = tree.query(q)[1]
        at.append(k + (q - c[k]) @ t[k])
    m = np.arange(np.ceil(a - seam.HELD), a + long + seam.HELD)
    u = at[0] + (m - a) * (at[1] - at[0]) / long
    ok = (u >= 0) & (u <= len(c) - 1)
    return u[ok], m[ok]


def tight(way, a, long, min_radius=200.0):
    """True when the open map's line has a bend tighter than `min_radius` m (ramps, roundabouts, interchanges), where a window-by-window paint follower loses the road."""
    m = np.arange(a, a + long, 10.0)
    if len(m) < 4:
        return False
    p = np.asarray(way.at(m), float)
    d = np.diff(p, axis=0)
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    curv = np.abs(np.diff(ang)) / np.maximum(np.hypot(d[:-1, 0], d[:-1, 1]), 1.0)
    return bool(curv.max() > 1.0 / min_radius)


def make(way, name):
    from way import length

    t = way.tile(name)
    folder, zero = way.folder / name, np.array(t["zero"], float)
    folder.mkdir(parents=True, exist_ok=True)
    seams = {k: v for k, v in json.loads(way.seams_file.read_text()).items() if k in t["seams"]}
    photo, cache = squares.Photo(way.about["photo"], way.store / "photo"), {}
    rows, painted, beside = [], [], []
    for k, (a, b, begin, end) in enumerate([(a, b, *run_in(way, t, a, b, seams)) for a, b in t["road"]] + across(way, t, seams)):
        own = b is None  # a carriageway that this road does not take: its metres are its own
        one_way, long = begin["one_way"], length(way, *t["road"][0]) if own else length(way, a, b)
        if None in begin["lanes_between"] or None in end["lanes_between"]:
            raise SystemExit(f"{name}: at metre {a:.0f} or {a + long:.0f} nobody knows the sides of the lanes: name them in the recipe, [[seam]]")
        real = t["road"][0][0] if own else a
        photo.fetch(photo.blocks(way.at(np.arange(real - 160, real + long + 160, 5.0)) + way.zero, 60 if own else 30))
        through = [] if own else [(p, q) for p, q in read_tunnels(way, name, t, k + 1)]  # metres of the whole road
        dark = [((p - a) % way.long if way.closed else p - a, (q - a) % way.long if way.closed else q - a) for p, q in through]
        dark = [(p, q) for p, q in dark if p < q < long + 100]
        read_m = [q for q in read_middle(way, name) if q.get("stretch", 1) == k + 1]
        guided = (not one_way) or (not end["one_way"]) or bool(read_m) or (not own and tight(way, a, long))
        if not guided:
            found = follow(way, photo, begin, long + seam.HELD + (60 if own else -5), () if own else dark)
            if own:
                long = arrives(found, end) or long
                found = [f for f in found if f["s"] <= long + seam.HELD - 5]
            side, drawn = sides([(f["lines"], f["rims"]) for f in found], begin["lanes_between"], one_way), long
        else:
            found, drawn = led.follow(way, photo, a, long, begin, end, read_m, dark=dark)
            side = np.array([[-f["half"], f["half"]] for f in found])
        # The proof: where the followed lines arrive, beside where the next cut has them.
        g, off = np.array(end["rows"]), []
        for f, sd in zip(found, side):
            if abs(f["s"] - (drawn if guided else long)) > 100:  # the way back may run close beside it
                continue
            d, i = cKDTree(g[:, 1:3]).query(f["c"])
            if d < 20 and 2 < i < len(g) - 3:
                x = float((f["c"] - g[i, 1:3]) @ [g[i, 6], -g[i, 5]])
                off += [v + x - w for v, w in zip(sd, end["lanes_between"]) if np.isfinite(v)]
        lost = [f["s"] + a for f in found if not any(p < f["s"] < q for p, q in dark) and (f["matched"] < 2 if not guided else f["seen"] < 0.9 and not f["read"])]
        print(("  beside it, " if own else "  ") + f"metres {a:.0f} to {a + long:.0f}: {len(found)} windows, {100 * np.isfinite(side).mean():.0f} % of the sides seen" + (f"; the lines arrive {100 * np.abs(off).max():.0f} cm beside the next cut's" if off else "; THE LINES DO NOT ARRIVE at the next cut")
              + (f"; hardly any paint near {', '.join(format(v % way.long, '.0f') for v in lost[:12])}" if lost else ""), flush=True)
        if not off:
            folder.joinpath("road.csv").unlink(missing_ok=True)
            m = np.arange(a - seam.HELD, a + long + seam.HELD)
            s, c = a + np.array([f["s"] for f in found]), np.array([f["c"] for f in found])
            picture(way, photo, folder / f"road_{k + 1}.jpg", m, np.stack([np.interp(m, s, c[:, j]) for j in (0, 1)], 1), np.zeros((len(m), 4)))
            raise SystemExit(f"{name}: the paint was lost on the way, nothing is written: {folder}/road_{k + 1}.jpg shows where")
        lay_begin, lay_end = (dict(q, one_way=False, lanes_between=met(found, side, q, at)) for q, at in ((begin, 0.0), (end, drawn))) if guided else (begin, end)
        c, half, bend, (l, sl, r, sr) = lay_out(found, side, lay_begin, lay_end, drawn)
        miss = np.abs(np.r_[l - half, r - half][np.r_[sl, sr] > 0.1])
        u, metre = evenly(c, a, long, begin, end) if own else metres(way, c, a, long, begin, end)
        c, bend = np.stack([np.interp(u, np.arange(len(c)), c[:, j]) for j in (0, 1)], 1), np.interp(u, np.arange(len(bend)), bend)
        right = built.heading(c, False)[1]
        # What is painted along it, and with that the sides of the lanes and of the asphalt at every metre.
        lo = min(begin["lanes_between"][0], end["lanes_between"][0])
        hi = max(begin["lanes_between"][1], end["lanes_between"][1])
        seen, side, rims = paint(way, photo, c, right, begin["lanes_between"], one_way and not guided, (lo - 5.5, hi + 9.0), [(p - 10, q + 10) for p, q in ((np.searchsorted(metre, a + p), np.searchsorted(metre, a + q)) for p, q in dark)])
        at = np.array([q[0] for q in seen])
        if guided:  # its sides were looked for together, and that says more than a window that sees one of them
            i = in_turn(np.array([f["c"] for f in found]), c[np.minimum(at.astype(int), len(c) - 1)], 0, 8)
            side = np.array([[-found[j]["half"], found[j]["half"]] for j in i])
        full = lambda v: np.interp(np.arange(len(c)), at[np.isfinite(v)], v[np.isfinite(v)]) if np.isfinite(v).any() else np.full(len(c), np.nan)
        wide = np.stack([full(v) for v in (*side.T, *rims.T)], 1)
        # When a guided stretch meets a one-way cut whose road line is offset from the physical middle of its lanes,
        # glide the reference line smoothly onto each cut's offset so seam.hold causes zero lateral kink.
        if guided:
            cb, ce = (0.5 * sum(q["lanes_between"]) for q in (lay_begin, lay_end))
            if abs(cb) > 0.05 or abs(ce) > 0.05:
                ramp = min(300.0, long / 3.0)
                wb = seam.smooth(1.0 - np.clip((metre - a - seam.HELD) / max(ramp, 1.0), 0.0, 1.0))
                we = seam.smooth(1.0 - np.clip((a + long - seam.HELD - metre) / max(ramp, 1.0), 0.0, 1.0))
                shift = cb * wb + ce * we
                c = c - shift[:, None] * right
                wide = wide + shift[:, None]
                for idx_s in range(len(seen)):
                    s_off = float(np.interp(seen[idx_s][0], np.arange(len(shift)), shift))
                    seen[idx_s] = (seen[idx_s][0], [v | {"at": v["at"] + s_off} for v in seen[idx_s][1]], seen[idx_s][2])
        spans, on = np.zeros(len(c), bool), metre % way.long
        if own:
            m = np.arange(t["road"][0][0] - 60, t["road"][0][0] + long + 60)
            on = m[cKDTree(way.at(m)).query(c)[1]] % way.long
            beside.append({"from": a, "to": round(a + long, 2), "ends": [{n: v for n, v in one.items() if n != "rows"} for one in (begin, end)]})
        for e in t["there"]:
            if e["what"] == "bridge":
                spans |= (on > e["from"] - 4) & (on < e["to"] + 4)
        decks = laser(folder, zero, c[spans]) if spans.any() else None
        for p, q in through:  # the ground there is the hill over it, or what the survey filled its hole with: the road goes on evenly from one mouth to the other
            spans |= (metre > a + (p - a) % way.long - 3) & (metre < a + (q - a) % way.long + 3) if way.closed else (metre > p - 3) & (metre < q + 3)
        up, tilt, rough, by_laser = heights(way, cache, c, right, wide[:, 0], wide[:, 1], spans, decks)
        for one, m in ((begin, a), (end, a + long)):
            c, up, tilt = seam.hold(metre, c, up, tilt, dict(one, metre=m))
        print(f"    {pieces(bend)} straights and even bends, {100 * np.median(miss):.1f} cm beside the paint in the middle, 95 % within {100 * np.percentile(miss, 95):.0f}; the ground missed by {100 * rough:.1f} cm"
              + (f"; {spans.sum()} m on bridges and in tunnels, {by_laser} of them by laser points on the deck, the rest carried over from both ends" if spans.any() else ""), flush=True)
        rows.append(np.c_[metre % way.long, c - zero, up, tilt, wide, bend, np.full(len(c), k)])
        painted += [[metre[min(int(i), len(metre) - 1)] % way.long, k, v["at"], v["wide"], v["share"], v["bright"]] for i, lines, _ in seen for v in lines]
        picture(way, photo, folder / f"road_{k + 1}.jpg", metre, c, wide)
        if guided:
            for i, p in enumerate(np.arange(a, a + long, 360.0)):
                led.sheet(way, photo, p, min(p + 360, a + long), folder / f"road_{k + 1}_map_{i + 1}.jpg", c[::4])
    np.savetxt(folder / "road.csv", np.concatenate(rows), "%.3f,%.4f,%.4f,%.4f,%.5f,%.3f,%.3f,%.3f,%.3f,%.7f,%d", header="metre,east,north,up,tilt,lanes_left,lanes_right,paved_left,paved_right,bend,stretch", comments="")
    np.savetxt(folder / "lines.csv", np.array(painted), "%.1f,%d,%.3f,%.2f,%.2f,%d", header="metre,stretch,off,wide,share,bright", comments="")
    (folder / "beside.json").write_text(json.dumps(beside))
    print(f"{folder / 'road.csv'}; look at {folder}/road_*.jpg: every line has to stand upright" + ("" if one_way else "; where one does not, read the middle off road_N_map_*.jpg and write it down, [[middle]]"))


def read_middle(way, name):
    """Where somebody read the road's middle off `road_N_map_*.jpg`: [[middle]] in the tile's files, best in one of its own, NAME.middle.toml."""
    return [q for f in sorted((way.file.parent / f"{way.id}.tiles").glob(f"{name}.*toml")) for q in tomllib.loads(f.read_text()).get("middle", [])]


def read_tunnels(way, name, t, stretch):
    """From which metre to which a stretch runs in a tunnel: as somebody wrote it down, [[tunnel]], and else as the open map has it."""
    said = [q["along"] for f in sorted((way.file.parent / f"{way.id}.tiles").glob(f"{name}.*toml")) for q in tomllib.loads(f.read_text()).get("tunnel", []) if q.get("stretch", 1) == stretch]
    a, b = t["road"][stretch - 1] if stretch <= len(t["road"]) else (0, -1)
    long = (b - a) % way.long if way.closed else b - a
    known = [(e["from"], e["to"]) for e in t["there"] if e["what"] == "tunnel" and not e["small"] and ((e["from"] - a) % way.long if way.closed else e["from"] - a) < long]
    return [tuple(q) for q in said] + [q for q in known if not any(q[0] < d and q[1] > c for c, d in said)]


def pieces(bend):
    """How many straights and even bends a road has: runs on which its curvature hardly changes."""
    still = np.abs(np.gradient(bend)) < 1.5e-6
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, still, 0])))[::2]
    return int((runs > 30).sum())


def metres(way, c, a, long, begin, end):
    """Where on the drawn line, in metres of its own, each whole metre of the road lies: straight across from the open map's line, and near a cut exactly as far from it as the numbers say."""
    m = np.arange(np.ceil(a - seam.HELD), a + long + seam.HELD)
    tree, t = cKDTree(c), built.heading(c, False)[0]
    q = way.at(m)
    i = in_turn(c, q, tree.query(q[0])[1])
    u = i + ((q - c[i]) * t[i]).sum(1)
    u = gaussian_filter1d(u - m, 25, mode="nearest") + m
    for one, at in ((begin, a), (end, a + long)):
        g = np.array(one["rows"])
        j = len(g) // 2
        k = tree.query(g[j, 1:3])[1]
        at_ = k + (g[j, 1:3] - c[k]) @ t[k]
        d = m - at
        w = seam.smooth((seam.HELD + seam.RUN - np.abs(d)) / seam.RUN)
        u = (1 - w) * u + w * (at_ + d)
    ok = (u >= 0) & (u <= len(c) - 1)
    return u[ok], m[ok]


def laser(folder, zero, near):
    """Laser points on and round some places, out of what of the tile's laser is here already: (places, heights)."""
    files = [folder / "points.npz"] if (folder / "points.npz").is_file() else sorted((folder / "laser").glob("*[0-9].npz"))
    at, z = [np.zeros((0, 2))], [np.zeros(0)]
    tree = cKDTree(near)
    for f in files:
        p = np.load(f)
        q = np.stack([p["x"], p["y"]], 1).astype(float) + zero
        on = np.isfinite(tree.query(q, distance_upper_bound=14)[0])
        at.append(q[on])
        z.append(p["z"][on].astype(float))
    return np.concatenate(at), np.concatenate(z)


def picture(way, photo, file, metre, c, wide, tall=1500, reach=15.0):
    """The photo pulled straight along the finished road, in columns from left to right, each from below upwards; ticks: green the sides of the lanes, orange those of the asphalt, red the road's own line."""
    r = built.heading(c, False)[1]
    e, cell = np.arange(-reach, reach, 0.1), 0.1
    fine = np.arange(0, len(c) - 1, 0.5)
    on = lambda v: np.interp(fine, np.arange(len(c)), v)
    p = np.stack([on(c[:, 0]), on(c[:, 1])], 1)[:, None] + e[None, :, None] * np.stack([on(r[:, 0]), on(r[:, 1])], 1)[:, None]
    rgb = np.clip(np.nan_to_num(photo.at(p + way.zero)), 0, 255).astype("u1")
    n = int(np.ceil(len(fine) / tall))
    out = Image.new("RGB", (n * (len(e) + 46), tall), (18, 18, 18))
    d = ImageDraw.Draw(out)
    marks = [(np.zeros(len(fine)), (255, 70, 70))] + [(on(np.nan_to_num(wide[:, j], nan=99.0)), (60, 255, 90) if j < 2 else (255, 150, 40)) for j in range(4)]
    for k in range(n):
        part = rgb[k * tall : (k + 1) * tall][::-1]
        x0 = k * (len(e) + 46) + 42
        out.paste(Image.fromarray(part), (x0, tall - len(part)))
        for i in range(k * tall, min((k + 1) * tall, len(fine))):
            y, m = tall - 1 - (i - k * tall), metre[int(fine[i])]
            if fine[i] % 1 == 0 and round(m) % 50 == 0:
                d.text((x0 - 40, y - 6), f"{m % way.long:.0f}", fill=(255, 255, 255))
                d.line([(x0 - 6, y), (x0, y)], fill=(255, 255, 255))
            if i % 40 < 8:
                for v, colour in marks:
                    if abs(v[i]) < reach:
                        d.point((x0 + (v[i] + reach) / cell, y), fill=colour)
    out.save(file, quality=88)
