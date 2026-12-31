"""What stands and lies along a tile's road, in one list: what the programs found in the laser's points and in the photo, put right and named by whoever read the pictures. The reader writes NAME.tiles/TILE.toml beside the
way's recipe (`../references/long-entries.md`), this makes `stock.json` out of both, and draws it back over the pictures: so one sees whether it lies where the thing is."""

import json
import math
import tomllib

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import convolve, gaussian_filter1d, maximum_filter, median_filter, uniform_filter1d
from scipy.spatial import cKDTree

import along
import crossings
import over
import seam
import spans
import strokes
import tunnel

# Every kind of entry: what it must have, and what it may have besides `stretch` and `why`.
KINDS = {"rim": ("side line", ""), "wall": ("what line", "faces high_m as_said ends down_m other other_along piece_m gaps"), "thing": ("what at", "turn size high_m up_m clear_m span beam_m words"), "row": ("what right", "at_m along each_m on behind skip turn size high_m up_m clear_m"),
         "ground": ("what outline", ""), "paint": ("line", "wide dash first colour"), "arrow": ("at", "ahead turn long_m"), "pavement": ("what along", ""), "no": ("what along", "off"), "trees": ("what outline", "high_m each_m skew turn"), "bridge": ("along", "caps under piers " + spans.KEYS),
         "over": ("at opening", "piers top_m wide_m turn " + spans.KEYS), "middle": ("line", "smooth"), "tunnel": ("along", "under " + tunnel.KEYS), "nothing": ("along why", ""), "say": ("", "")}


def hand_file(way, name):
    return way.file.parent / f"{way.id}.tiles" / f"{name}.toml"


def itself_file(way, name):
    """The bridges and tunnels that `crossings` wrote down by itself."""
    return hand_file(way, f"{name}.crossings")


def pieces(way, name):
    """The files of those who read a part of the tile each."""
    return sorted(set(hand_file(way, name).parent.glob(f"{name}.*.toml")) - {itself_file(way, name)})


def read(way, road, name, itself=True):
    """The reader's file, looked through: what is wrong in it is said with the place where it stands. `itself`: with what `crossings` wrote down where the reader says nothing."""
    file, more = hand_file(way, name), pieces(way, name)
    if not file.is_file() and not more:  # where somebody has read a piece already, the programs' proposal would build everything a second time
        draft(way, road, name, file)
    t, came = {}, {}
    auto = [f for f in [itself_file(way, name)] if itself and f.is_file()]
    mine = set()
    for f in [*([file] if file.is_file() else []), *more, *auto]:  # one file a tile, or one more for each of several readers
        for what, rows in tomllib.loads(f.read_text()).items():
            mine |= {id(q) for q in rows} if f in auto else set()
            t[what] = t.get(what, []) + rows if isinstance(rows, list) else rows
            came[what] = came.get(what, []) + [f"{f.name}, [[{what}]] number {i}" for i in range(1, len(rows) + 1)] if isinstance(rows, list) else []
    bad = [f"[[{k}]] is no word of this file: {', '.join(sorted(KINDS))}" for k in t if k not in KINDS]
    for what, rows in t.items():
        if what not in KINDS or what == "say":
            continue
        for q, at in zip(rows, came[what]):
            at += (f" ({q['what']})" if "what" in q else "")
            k = q.setdefault("stretch", 1) - 1
            if not 0 <= k < len(road.parts):
                bad.append(f"{at}: this tile has stretches 1 to {len(road.parts)}")
                continue
            part = road.parts[k]
            for m in [p[0] for key in ("line", "outline") for p in q.get(key, [])] + ([q["at"][0]] if "at" in q else []) + list(q.get("along", [])) + list(q.get("at_m", [])):
                if what != "middle" and not part["m"][0] - 1 <= road.metre(k, m) <= part["m"][-1] + 1:
                    bad.append(f"{at}: metre {m} does not lie on stretch {k + 1}, which has the metres {part['m'][0]:.0f} to {part['m'][-1]:.0f}")
            need, may = (words.split() for words in KINDS[what])
            need = need + (["along", "each_m"] if what == "row" and "at_m" not in q else [])
            bad += [f"{at}: `{n}` is missing" for n in need if n not in q]
            bad += [f"{at}: `{n}` is no key of a [[{what}]]: {', '.join([*need, *may])}" for n in q if n not in (*need, *may, "stretch", "why")]
            m = road.metre(k, [p[0] for p in q["line"]]) if what in ("wall", "rim", "paint") and "line" in q else [0, 9]
            if (np.diff(m) < 0).any():
                bad.append(f"{at}: the metres of its `line` have to grow from point to point; where it runs back, that is a [[{what}]] of its own")
            elif what == "wall" and m[-1] - m[0] < 1:
                bad.append(f"{at}: its ends lie less than a metre apart along the road and it would be left out; let a side that goes straight away from the road end some metres further on")
            if isinstance(q.get("right"), list) and len(q["right"]) != len(q.get("at_m", [])):
                bad.append(f"{at}: `right` has {len(q['right'])} numbers and `at_m` {len(q.get('at_m', []))}; it is one number for all, or one for each")
    for q, at in zip(t.get("row", []), came.get("row", [])):
        if "on" in q and not any(w.get("stretch", 1) == q["stretch"] and str(w.get("what", "")).startswith(q["on"]) for w in t.get("wall", [])):
            bad.append(f"{at}: `on = \"{q['on']}\"`: no [[wall]] of this stretch has a name that begins so, and nothing would stand")
    if bad:
        raise SystemExit(f"{file.parent}:\n  " + "\n  ".join(bad))
    if mine:
        part = lambda own: {what: [q for q in t.get(what, []) if (id(q) in mine) == own] for what in ("bridge", "over", "tunnel", "nothing")}
        hand = part(False)
        for what, rows in crossings.unsaid(part(True), hand, lambda some: crossings.entries(road, some)).items():
            t[what] = hand[what] + rows
    return t


def found(way, road):
    file = road.folder / "along.json"
    if not file.is_file():
        along.pictures(way, road.tile["id"])
    return json.loads(file.read_text())


def draft(way, road, name, file):
    """The reader's file as the programs would write it: long things by their height and how the laser saw them. All of it is a proposal."""
    out = [f"# Tile {name} of {way.id}: what stands and lies along its road, read off the pictures in along/. How: the skill's references/long-entries.md.",
           "# Places are [metre of the road, metres to the right of the road's line]. A proposal of the program: look at each, name it, put it right.", ""]
    for k, some in enumerate(found(way, road)["standing"]):
        for one in some:
            q = np.array(one["line"])
            h = float(np.median(q[:, 2]))
            mid = road.at(k, q[:, 0], q[:, 1])[:, :2]
            nearer = any(np.median(np.abs(road.of(j, mid)[1])) < np.median(np.abs(q[:, 1])) for j in range(len(road.parts)) if j != k)
            if one["seen"] < 0.35 or len(q) < 6 or h > 1.4 or nearer:
                continue
            line = simple(np.c_[q[:, 0], median_filter(q[:, 1], 9, mode="nearest")], 0.15)
            what = "concrete_barrier" if one["seen"] > 0.93 and h < 0.85 else "guard_rail"
            out += ["[[wall]]", f"stretch = {k + 1}", f'what = "{what}"  # {h:.2f} m high, seen on {100 * one["seen"]:.0f} % of its metres', f"line = {json.dumps(line.round(2).tolist())}", ""]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("\n".join(out))
    print(f"{file}: a first draft by the program")


def simple(q, miss):
    """A line with as few points as keep it within `miss` metres to the side; its first number is the way along."""
    q = np.asarray(q, float)
    keep, todo = {0, len(q) - 1}, [(0, len(q) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        x = np.interp(q[a + 1 : b, 0], q[[a, b], 0], q[[a, b], 1])
        d = np.abs(q[a + 1 : b, 1] - x)
        i = int(d.argmax())
        if d[i] > miss:
            keep.add(a + 1 + i)
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return q[sorted(keep)]


def on(line, m):
    """A read line at the metres `m`; at a place that is named twice it makes a step."""
    x, y = np.array(line, float).T
    x = x + 1e-6 * np.arange(len(x))
    return np.interp(m, x, y)


# --- the asphalt's rims ----------------------------------------------------------------------------------------------
def rims(way, road, k, auto, hand, standing, seams):
    """Both rims of the paved ground, a row a metre: [metre, left, right]. On one side of a wide road the inner one goes to the barrier that stands there."""
    part = road.parts[k]
    q = np.array(auto)
    m, left, right = q.T
    one_way = seams["one_way"]
    for side, v, sign in ((0, left, -1), (1, right, 1)):
        v[:] = median_filter(v, 21, mode="nearest")
        lane = np.interp(m, part["m"], part["lanes_left" if side == 0 else "lanes_right"])
        if one_way and side == 0:
            near = [np.array(w["line"]) for w in standing if w["seen"] > 0.9 and len(w["line"]) > 8]
            for w in near:
                there = (m >= w[0, 0] - 3) & (m <= w[-1, 0] + 3)
                x = median_filter(np.interp(m, w[:, 0], w[:, 1]), 41, mode="nearest")
                v[there & (x < lane) & (x > v)] = x[there & (x < lane) & (x > v)]
            # Nothing solid there: a rail on posts, with ground under it as pale as the road. The rim is no lane's width away.
            v[lane - v > 2.5] = lane[lane - v > 2.5] - 0.7
        v[:] = np.clip(v, lane + 0.15, None) if sign > 0 else np.clip(v, None, lane - 0.15)
        for r in hand:
            if r["stretch"] == k + 1 and (r["side"] == "right") == (sign > 0):
                x = road.metre(k, [p[0] for p in r["line"]])
                there = (m >= x[0]) & (m <= x[-1])
                v[there] = on(np.c_[x, [p[1] for p in r["line"]]], m[there])
        # At a cut both tiles take one and the same number: what their readers saw there, else what was measured. The shape that a reader gave the rim before the cut stays, all of it moves over by the rest.
        for at, given, beside in seams["paved"]:
            mine = at_cut(road, k, hand, side, at)
            both = [q for q in (mine, beside and beside[side]) if q is not None]
            to = np.mean(both) if both else given[side]
            if to is not None:
                w = seam.smooth((seam.HELD + 30 - np.abs(m - at)) / 30)
                v[:] = v * (1 - w) + to * w if mine is None else v + (to - np.interp(at, m, v)) * w
    return np.stack([m, left, right], 1)


def at_cut(road, k, hand, side, at):
    """Where a reader has the rim at a cut, if their line goes on up to it."""
    for r in hand:
        if r["stretch"] == k + 1 and r["side"] == ("left", "right")[side]:
            x = road.metre(k, [p[0] for p in r["line"]])
            if x[0] - 1.5 <= at <= x[-1] + 1.5:
                return float(on(np.c_[x, [p[1] for p in r["line"]]], at))


def said_at_cuts(way, road, hand, ends):
    """Where this tile's readers have the rims at its cuts, written down for the tiles beside it. Given back, for each end of each stretch: what the readers of the tile beside it wrote, or None. `ends`: the metres of the ends, stretch by stretch."""
    place = lambda k, m: (road.at(k, m)[:2] + road.zero).round(2).tolist()
    mine = [{"at": place(k, m), "paved": [at_cut(road, k, hand, side, m) for side in (0, 1)]} for k, some in enumerate(ends) for m in some]
    (road.folder / "said.json").write_text(json.dumps(mine))
    theirs = [(name, q) for name in road.tile.get("beside", []) for f in [way.folder / name / "said.json"] if f.is_file() for q in json.loads(f.read_text()) if q["paved"] != [None, None]]
    out = []
    for k, some in enumerate(ends):
        out.append([])
        for m in some:
            here = np.array(place(k, m))
            name, near = next(((n, q["paved"]) for n, q in theirs if np.hypot(*(here - q["at"])) < 3), (None, None))
            out[-1].append(near)
            for side, word in enumerate(("left", "right")):
                own = at_cut(road, k, hand, side, m)
                if near and None not in (own, near[side]) and abs(own - near[side]) > 0.25:
                    print(f"  cut at metre {m:.0f} of stretch {k + 1}: the {word} rim is {own:+.2f} here and {near[side]:+.2f} in {name}; both take the middle")
    return out


# --- trees -------------------------------------------------------------------------------------------------------------
def trees(road, points, here, keep_off, least=2.6):
    """Every tree the laser saw near the road: [east, north, height, half the crown's width, how full of leaves in winter]. `keep_off(places)`: where no tree can be."""
    x, y, z = (points[k].astype(float) for k in "xyz")
    use = points["kind"] == 255
    q = np.stack([x[use], y[use]], 1)
    high = z[use] - here(q)
    ok = (high > 1.2) & (high < 45)
    q, high = q[ok], high[ok]
    good = ~keep_off(q)
    q, high, z = q[good], high[good], z[use][ok][good]
    if len(q):
        good = ~built_smooth(q, z)
        q, high = q[good], high[good]
    if not len(q):
        return np.zeros((0, 5))
    cell, lo = 0.5, q.min(0) - 2
    size = np.ceil((q.max(0) + 2 - lo) / cell).astype(int)
    i, j = ((q - lo) / cell).astype(int).T
    top = np.zeros(size, "f4")
    np.maximum.at(top, (i, j), high)
    many = np.zeros(size, "f4")
    np.add.at(many, (i, j), 1)
    # The top of a crown is the highest place in it, and a high tree has a wide one.
    tops = np.zeros(size, bool)
    for a, b, wide in ((least, 6, 1.5), (6, 11, 2.2), (11, 18, 2.7), (18, 46, 3.2)):
        r = int(round(wide / cell))
        disc = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r
        tops |= (top >= a) & (top < b) & (top == maximum_filter(top, footprint=disc))
    a, b = np.nonzero(tops)
    at = lo + (np.stack([a, b], 1) + 0.5) * cell
    h = top[a, b]
    tree = cKDTree(at)
    # Every point belongs to the nearest top, measured in crowns; the crown reaches as far as most of its points do.
    d, who = tree.query(q, distance_upper_bound=9)
    mine = np.isfinite(d) & (high > 0.35 * h[np.minimum(who, len(h) - 1)])
    n = np.bincount(who[mine], minlength=len(h))
    wide = np.array([np.percentile(v, 88) if len(v) else 0 for v in np.split(d[mine][np.argsort(who[mine], kind="stable")], np.cumsum(n)[:-1])])
    full = n / np.maximum(np.pi * np.maximum(wide, 0.7) ** 2, 1)
    # Wires, poles and nets are high and hold hardly a point; a tree is full of them.
    ok = (n > 12) & (wide > 0.5) & ((full > 1.8) | (h < 4))
    # A bush whose neighbours are too low for tops of their own is not as wide as they are together, and no crown was seen over the road: `keep_off` took its points away.
    rim = np.full(len(at), 1e9)
    for part in road.parts:
        i = part["tree"].query(at)[1]
        off = ((at - part["c"][i]) * part["right"][i]).sum(-1)
        rim = np.minimum(rim, np.maximum(part["paved_left"][i] - off, off - part["paved_right"][i]))
    wide = np.minimum(wide, np.minimum(0.45 * h + 0.6, np.maximum(rim - 0.3, 0.8)))
    return np.c_[at, h, np.clip(wide, 0.6, 9), full][ok]


# --- all together ------------------------------------------------------------------------------------------------------
def unread(road, bridges, only=None, what="bridge"):
    """The road's own bridges, or its tunnels, that the open map knows and nobody has written down: without them the ground is drawn up to the deck, over whatever goes through below, or lies on the road."""
    out = []
    for k, (a, b) in enumerate(road.tile["road"]):
        said = [road.metre(k, q["along"]) for q in bridges if q["stretch"] == k + 1]
        for e in road.tile.get("there", []):
            p, q = road.metre(k, [e["from"], e["to"]])
            if only and (only[0] != k or q < road.metre(k, only[1]) or p > road.metre(k, only[2])):
                continue  # another reader's
            if e["what"] == what and not e["small"] and road.parts[k]["from"] < p < q < road.parts[k]["to"] and not any(p < d and q > c for c, d in said):
                out.append({"stretch": k + 1, "along": [e["from"], e["to"]], "why": "the open map; nobody looked"})
    if out:
        print(f"the road's own {what}s as the open map has them; look where each begins and ends, and write [[{what}]] ({len(out)}):", *(f"  stretch {q['stretch']}, metres {q['along'][0]:.0f} to {q['along'][1]:.0f}" for q in out), sep="\n")
    return out


def bare(road, k, paint, lo, hi, least=4.0, most=120.0):
    """Where a whole line stops and goes on again, and nothing else is painted at that place: [(from, to, metres to the right)]. At a mouth and at the end of a lane that is right; under a bridge and in a shadow it was only not seen."""
    out = []
    for p in paint:
        runs = sorted(p["strokes"])
        if p["kind"] != "whole" or sum(b - a for a, b in runs) < 60:
            continue
        for (_, a), (b, _) in zip(runs, runs[1:]):
            x = float(on(p["line"], (a + b) / 2))
            other = any(q is not p and abs(float(on(q["line"], (a + b) / 2)) - x) < 0.6 and any(u < b - 1 and v > a + 1 for u, v in q["strokes"]) for q in paint)
            if least < b - a < most and lo < b and hi > a and not other:
                out.append((a, b, x))
    return sorted(out)


def crosses(road, one, k, a, b):
    """Does the middle of a deck go over stretch `k` between two of its metres?"""
    q = np.array(one["line"], float)[:, :2]
    s = np.linspace(0, len(q) - 1, 4 * len(q))
    m, off = road.of(k, np.stack([np.interp(s, np.arange(len(q)), q[:, i]) for i in (0, 1)], 1))
    i = np.abs(off).argmin()
    return bool(abs(off[i]) < 3 and a <= m[i] <= b)


def make(way, name, only=None):
    """`only`: stretch, from, to: of which metres it says more, for the reader of a piece."""
    road = along.Road(way, name)
    hand, auto = read(way, road, name), found(way, road)
    import squares

    photo = squares.Photo(way.about["photo"], way.store / "photo")
    lines = np.genfromtxt(road.folder / "lines.csv", delimiter=",", names=True)
    out = {"stretches": [], "walls": [], "things": [], "grounds": [], "trees": [], "bridges": []}
    points = np.load(road.folder / "points.npz")
    points = {k: points[k] for k in ("x", "y", "z", "kind")}
    tunnels = out["tunnels"] = hand.get("tunnel", []) + [q | ({n: lid[n] for n in ("along", "turn")} if (lid := tunnel.seen(road, q["stretch"] - 1, *road.metre(q["stretch"] - 1, q["along"]), points)) else {}) for q in unread(road, hand.get("tunnel", []), only, "tunnel")]
    seams = json.loads(way.seams_file.read_text())
    others = said_at_cuts(way, road, hand.get("rim", []), [[m for m, _ in road.cuts(k, seams)] for k in range(len(road.parts))])
    for k, part in enumerate(road.parts):
        ends = road.cuts(k, seams)
        about = {"one_way": ends[0][1]["one_way"], "paved": [(m, s["paved_between"], beside) for (m, s), beside in zip(ends, others[k])]}
        r = rims(way, road, k, auto["rims"][k], hand.get("rim", []), auto["standing"][k], about)
        q = lines[lines["stretch"] == k]
        rows = np.stack([road.metre(k, q["metre"]), q["off"], q["wide"], q["share"], q["bright"]], 1)
        lo, hi = np.interp(rows[:, 0], r[:, 0], r[:, 1]), np.interp(rows[:, 0], r[:, 0], r[:, 2])
        rows = rows[(rows[:, 1] > lo + 0.2) & (rows[:, 1] < hi + 0.25)]
        paint = strokes.find(road, k, photo, rows)
        paint = [p for p in paint if sensible(p)]
        if about["one_way"]:  # no mouth and no lane that leaves on the side of the other traffic: there a line only hides, under a bridge or in a shadow; and on both sides under a lorry
            for a, b, x in bare(road, k, paint, part["m"][0], part["m"][-1]):
                if x < 0 or b - a < 22:
                    p = min((p for p in paint if p["kind"] == "whole"), key=lambda p: abs(float(on(p["line"], (a + b) / 2)) - x) + 100 * (not any(abs(v - a) < 0.01 for _, v in p["strokes"])))
                    p["strokes"] = sorted([*p["strokes"], [a, b]])
        for t in tunnels:
            if t["stretch"] == k + 1:
                paint = tunnel.carried(paint, *road.metre(k, t["along"]))
        paint = without(road, k, paint, hand.get("no", []))
        for h in hand.get("paint", []):
            if h["stretch"] == k + 1:
                paint = replaced(road, k, paint, h)
        if only is None or only[0] == k:
            gaps = bare(road, k, paint, *(road.metre(k, only[1:]) if only else (part["m"][0], part["m"][-1])))
            if gaps:
                print("\n".join([f"whole lines that stop and go on; look at each: a mouth, or not seen under a bridge or in a shadow ({len(gaps)}):", *(f"  stretch {k + 1}, line at {x:+.1f}: nothing from metre {a:.0f} to {b:.0f}" for a, b, x in gaps)]))
        out["stretches"].append({"from": part["from"], "to": part["to"], "one_way": about["one_way"], "left": simple(r[:, [0, 1]], 0.1).round(2).tolist(), "right": simple(r[:, [0, 2]], 0.1).round(2).tolist(), "paint": paint})
    looks, shifted = {}, []
    for q in hand.get("wall", []):
        k = q["stretch"] - 1
        if k not in looks and "rail" in q["what"]:
            looks[k] = look_of_rails(road, k, photo, auto["standing"][k])
        written = np.array(q["line"], float)
        written[:, 0] = road.metre(k, written[:, 0])
        q["line"] = snapped(road, k, q, auto["standing"][k], photo, looks.get(k) if "rail" in q["what"] else None)
        shifted += [f"  stretch {k + 1}, {q['what']}: {said}" for said in moves(written, q["line"])]
        out["walls"].append(q)
    if shifted:
        print("\n".join([f"moved from where they were written; look at each ({len(shifted)}):", *shifted]))
    out["things"], out["grounds"], out["bridges"] = hand.get("thing", []) + [t for q in hand.get("row", []) for t in single(road, q, out["walls"])], hand.get("ground", []), hand.get("bridge", [])
    out["bridges"] += unread(road, out["bridges"], only)
    out["walls"], out["things"], twice = once(road, out["walls"], out["things"])
    if twice:
        print(f"written down by the readers of two roads, and taken once: {twice}")
    out["planted"], out["arrows"] = hand.get("trees", []), hand.get("arrow", [])
    out["pavement"] = [q | {"along": [float(v) for v in road.metre(q["stretch"] - 1, q["along"])]} for q in hand.get("pavement", [])]
    here = along.ground(road.folder)
    rim = lambda k, m: (on(out["stretches"][k]["left"], m), on(out["stretches"][k]["right"], m))
    decks = [(one, over.own(road, one, rim)) for one in over.find(road, points, here)]
    mine = [one for one, share in decks if share > 0.25]
    if mine:
        print(f"decks over the road that are the road's own bridge, and not built twice: {len(mine)}")
    out["overs"] = [one | {"piers": over.piers(road, one, rim)} for one, share in decks if share <= 0.25]
    through = [(t["stretch"] - 1, *road.metre(t["stretch"] - 1, t["along"])) for t in tunnels]
    lid = [one for one in out["overs"] if any(crosses(road, one, *t) for t in through)]
    if lid:
        print(f"decks that are a tunnel's lid, and no bridges of their own: {len(lid)}")
    out["overs"] = [one for one in out["overs"] if not any(one is q for q in lid)]
    out["pillars"] = []
    for q in hand.get("over", []):
        c = road.at(q["stretch"] - 1, q["at"][0], q["at"][1])[:2]
        if one := next((one for one in mine if over.near_deck([one], c[None], 5).any()), None):  # the deck is there already, and somebody has seen what it stands on
            out["pillars"] += over.stands(road, one, q)
        else:
            over.as_read(road, out["overs"], q)
    off = no_tree(road, out, hand)
    out["trees"], out["bushes"] = (f(road, points, here, off).round(2).tolist() for f in (trees, bushes))
    asked = [t for t in out["things"] if t["what"] == "?"]  # drawn, so that somebody looks at them, but not built
    out["things"] = [t for t in out["things"] if t["what"] != "?"]
    (road.folder / "stock.json").write_text(json.dumps(out))
    n = sum(len(p["strokes"]) for s in out["stretches"] for p in s["paint"])
    print(f"{name}: {n} painted strokes on {sum(len(s['paint']) for s in out['stretches'])} lines, {len(out['walls'])} rails and walls, {len(out['things'])} things, {len(out['grounds'])} grounds, {len(out['trees'])} trees, {len(out['bushes'])} bushes, {len(out['overs'])} bridges over the road")
    known = way.folder / "models.json"
    if known.is_file():
        known = json.loads(known.read_text())
        new = sorted({q["what"] for q in out["walls"] + out["things"] if q["what"] not in known})
        if new:
            print(f"no model has these names, so somebody must make them; if you meant one of names.json, put it right: {', '.join(new)}")
    if asked:
        print(f'{sum(q["what"] == "?" for q in hand.get("row", []))} rows are still called "?" ({len(asked)} things): give each a model\'s name, or take it out')
    draw(way, road, out | {"things": out["things"] + asked})
    return out


def built_smooth(q, z, cell=1.0, least=6, off=0.06):
    """Which points lie on something even that was built: a roof, a solar panel, a board. Leaves and twigs never lie in one plane. Square by square the best plane through its points, and how far they lie from it."""
    lo = q.min(0) - 2 * cell
    i = np.floor((q - lo) / cell).astype(int)
    size = i.max(0) + 3
    at = np.ravel_multi_index(i.T, size)
    x, y = ((q - lo) / cell - i - 0.5).T
    h = z - np.bincount(at, z, size.prod())[at] / np.maximum(np.bincount(at, minlength=size.prod())[at], 1)
    total = lambda v: np.bincount(at, v, size.prod())
    n = total(np.ones(len(z)))
    use = np.flatnonzero(n >= least)
    rows = [np.ones(len(z)), x, y]
    A = np.array([[total(u * v)[use] for v in rows] for u in rows]).transpose(2, 0, 1) + 1e-6 * np.eye(3)
    B = np.array([total(u * h)[use] for u in rows]).T
    fit = np.linalg.solve(A, B[..., None])[..., 0]
    left = np.sqrt(np.maximum(total(h * h)[use] - (fit * B).sum(1), 0) / n[use])
    flat, known = np.zeros(size.prod()), np.zeros(size.prod())
    flat[use], known[use] = left < off, 1
    flat, known = flat.reshape(size), known.reshape(size)
    # What has mostly even squares round it belongs to the same thing: its rim and its feet.
    near = np.ones((3, 3))
    share = convolve(flat, near, mode="constant") / np.maximum(convolve(known, near, mode="constant"), 1)
    return (share > 0.45).ravel()[at]


def bushes(road, points, here, keep_off, each=2.4, reach=60.0):
    """What grows low and dense along the road, hedges and thickets and what stands under a wood's edge: [east, north, height, half its width]. A bush has no top of its own that the laser could tell from the next one's; what
    it tells is how much hangs between knee and first branches, and how high that goes. One looks no further into it than some metres, so it ends `reach` metres from the asphalt."""
    x, y = points["x"], points["y"]
    lo = np.array([x.min(), y.min()], float) - 2
    size = (np.ceil((np.array([x.max(), y.max()]) + 2 - lo) / each) + 1).astype(int)
    cell = lambda x, y: ((x - lo[0]) / each).astype(int) * size[1] + ((y - lo[1]) / each).astype(int)
    all_ = np.bincount(cell(x, y), minlength=size.prod())
    use = points["kind"] == 255
    q, z = np.stack([x[use], y[use]], 1).astype(float), points["z"][use].astype(float)
    high = z - here(q)
    some = (high > 0.5) & (high < 12)
    q, z, high = q[some], z[some], high[some]
    if not len(q):
        return np.zeros((0, 4))
    leaf = ~built_smooth(q, z)
    low = leaf & (high < 4.5)
    n = np.bincount(cell(*q[low].T), minlength=size.prod())
    # By share and by number: a thin survey has few points everywhere, and a trunk or a post gives some of its own.
    i, j = np.unravel_index(np.flatnonzero((n > 0.22 * all_) & (n >= 4)), size)
    at = lo + (np.stack([i, j], 1) + 0.5) * each + np.random.default_rng(5).uniform(-0.3, 0.3, (len(i), 2)) * each
    away = np.full((len(road.parts), len(at)), 1e9)
    for i, part in enumerate(road.parts):
        k = part["tree"].query(at)[1]
        off = ((at - part["c"][k]) * part["right"][k]).sum(-1)
        away[i] = np.maximum(part["paved_left"][k] - off, off - part["paved_right"][k])
    # Between two roadways a few metres apart nothing is left to grow as high as a bush.
    at = at[(away.min(0) > 0.8) & (away.min(0) < reach) & ((away < 2.6).sum(0) < 2)]
    at = at[~keep_off(at)] if len(at) else at
    if not len(at):
        return np.zeros((0, 4))
    tree = cKDTree(q[leaf])
    h = np.array([np.percentile(high[leaf][v], 80) if len(v) else 0 for v in tree.query_ball_point(at, 0.75 * each)])
    h = np.clip(h, 0.9, 5.0)  # what is higher belongs to a crown above it
    return np.c_[at, h, np.clip(0.42 * h, 0.7 * each, 0.95 * each)]


def sensible(p):
    q = np.diff(np.array(p["strokes"]), axis=1).sum()
    return q > 40 if p["kind"] == "whole" else p["kind"] != "single" and len(p["strokes"]) >= 5 and p["kind"][0] >= 2.4


def replaced(road, k, paint, h):
    """A line as the reader has it: it takes the place of what the program found within half a metre of it, and of nothing the reader wrote. A joint of the pavement lies beside paint and takes nothing's place."""
    line = np.array(h["line"], float)
    line[:, 0] = road.metre(k, line[:, 0])
    a, b = line[0, 0], line[-1, 0]
    for p in paint if h.get("colour") != "seam" else []:
        q = np.array(p["line"])
        lo, hi = max(a, q[0, 0]), min(b, q[-1, 0])
        if p.get("said") or hi <= lo:
            continue
        beside = lambda m: np.abs(np.interp(m, q[:, 0], q[:, 1]) - on(line, m)) < 0.5
        if p["kind"] != "whole":
            p["strokes"] = [s for s in p["strokes"] if not (a - 1 < (s[0] + s[1]) / 2 < b + 1 and beside((s[0] + s[1]) / 2))]
        elif np.median(beside(np.linspace(lo, hi, 20))) > 0.5:
            p["strokes"] = cut(p["strokes"], a, b)
    if "dash" in h:
        long, period = h["dash"]
        first = road.metre(k, h["first"]) if "first" in h else a
        got = [[s, min(s + long, b)] for s in np.arange(first, b - 0.3 * long, period)]
        kind = [long, period]
    else:
        got, kind = [[a, b]], "whole"
    return [p for p in paint if p["strokes"]] + [{"wide": h.get("wide", 0.15), "said": True, "colour": h.get("colour", "white"), "kind": kind, "line": line.round(2).tolist(), "strokes": np.round(got, 2).tolist()}]


def cut(strokes_, a, b):
    out = []
    for s, e in strokes_:
        out += [q for q in ([s, min(e, a)], [max(s, b), e]) if q[1] - q[0] > 1]
    return out


def once(road, walls, things, side=0.7, near=1.0):
    """What lies between two roads is written down by the readers of both: of long things with the same name the later one is cut where it runs within `side` metres of an earlier one of another road, of single things the later one goes that stands within `near` metres."""
    out, done, n = [], {}, 0
    for w in walls:
        k, line = w["stretch"] - 1, np.array(w["line"], float)
        m = np.unique(np.r_[line[:, 0], np.arange(line[0, 0], line[-1, 0], 1.0)])
        p = road.at(k, m, on(w["line"], m))[:, :2]
        others = [q for j, q in done.get(w["what"], []) if j != k]
        twice = np.isfinite(cKDTree(np.concatenate(others)).query(p, distance_upper_bound=side)[0]) if others else np.zeros(len(m), bool)
        done.setdefault(w["what"], []).append((k, p))
        if not twice.any():
            out.append(w)
            continue
        n += 1
        edge = np.flatnonzero(np.diff(np.r_[1, twice, 1]))
        for a, b in edge.reshape(-1, 2):  # the runs that are its own
            if m[b - 1] - m[a] > 3:
                x = np.unique(np.r_[m[a], line[(line[:, 0] > m[a]) & (line[:, 0] < m[b - 1]), 0], m[b - 1]])
                ends = w.get("ends", ["on", "on"])
                out.append(w | {"line": np.c_[x, on(w["line"], x)].round(2).tolist()} | ({"ends": [ends[0] if a == 0 else "on", ends[1] if b == len(m) else "on"]} if "ends" in w else {}))
    kept, places = [], {}
    for t in things:
        p = road.at(t["stretch"] - 1, *t["at"])[:2]
        if t["what"] != "?" and any(j != t["stretch"] and np.hypot(*(p - q)) < near for j, q in places.get(t["what"], [])):
            n += 1
            continue
        places.setdefault(t["what"], []).append((t["stretch"], p))
        kept.append(t)
    return out, kept, n


def without(road, k, paint, no):
    for h in no:
        if h["what"] != "paint" or h["stretch"] != k + 1:
            continue
        a, b = road.metre(k, h["along"])
        lo, hi = h.get("off", (-99, 99))
        for p in paint:
            q = np.array(p["line"])
            if lo <= np.interp((a + b) / 2, q[:, 0], q[:, 1]) <= hi:
                p["strokes"] = cut(p["strokes"], a, b)
    return [p for p in paint if p["strokes"]]


ACROSS = np.arange(-1.0, 1.05, 0.1)  # metres to both sides of a rail that tell how it looks from above
BESIDE = np.arange(-1.3, 1.35, 0.1)  # so far a rail may have been read wrong
LIKE = 0.72  # from here on what looks like a rail is one: tried on six kilometres of road whose rails were known, 19 of 20 such places lay within 0.35 m


def across(road, k, photo, m, off, u):
    """How bright the photo is beside a line, every half metre along: a row for each metre, a column for each of `u` metres to its right. Only what is narrow is left, a rail or its shadow: the step from paving to grass
    is stronger than both and lies elsewhere."""
    more = np.r_[u[0] + np.arange(-10, 0) * 0.1, u, u[-1] + np.arange(1, 11) * 0.1]
    p = road.at(k, m[:, None], off[:, None] + more[None])
    v = uniform_filter1d(np.nan_to_num(photo.at(p[..., :2] + road.zero + road.way.zero)).mean(-1), 12, axis=0, mode="nearest")
    return (v - uniform_filter1d(v, 11, axis=1, mode="nearest"))[:, 10:-10]


def look_of_rails(road, k, photo, standing):
    """What a rail and its shadow look like from above on this stretch, learnt where the laser saw one; None if it saw too little."""
    part, rows = road.parts[k], []
    for one in standing:
        q = np.array(one["line"])
        m = np.arange(q[0, 0], q[-1, 0], 0.5)
        off = np.interp(m, q[:, 0], q[:, 1])
        out = np.maximum(off - np.interp(m, part["m"], part["paved_right"]), np.interp(m, part["m"], part["paved_left"]) - off)
        if one["seen"] > 0.3 and 0.45 < np.median(q[:, 2]) < 1.2 and 0 < np.median(out) < 6 and np.median(off) > 0:  # to the left stands what parts two roads, and mostly that is no rail
            rows.append(across(road, k, photo, m, off, ACROSS))
    if sum(len(r) for r in rows) < 120:
        return None
    v = np.concatenate(rows)
    v = v - v.mean(1, keepdims=True)
    v = np.median(v / np.maximum(v.std(1, keepdims=True), 2), 0)
    return (v - v.mean()) / v.std() if v.std() > 0.2 else None


def by_photo(road, k, photo, look, line):
    """A rail that was read a little beside its place goes where the photo shows one: metres, and how far to the right it has to move there. Where the photo does not say it, it moves as it does before and behind."""
    m = np.arange(line[0, 0], line[-1, 0] + 0.25, 0.5)
    w = across(road, k, photo, m, on(line, m), np.arange(ACROSS[0] + BESIDE[0], ACROSS[-1] + BESIDE[-1] + 0.05, 0.1))
    w = np.lib.stride_tricks.sliding_window_view(w, len(look), axis=1)
    w = w - w.mean(-1, keepdims=True)
    like = (w / np.maximum(w.std(-1, keepdims=True), 2) * look).mean(-1)[:, : len(BESIDE)]
    path = along.best_path((like - 0.12 * (BESIDE / BESIDE[-1]) ** 2).T.astype("f4"), step=0.35, whole=True)[1]
    move, sure = gaussian_filter1d(BESIDE[path], 8, mode="nearest"), gaussian_filter1d(like[np.arange(len(m)), path], 12, mode="nearest") > LIKE
    return m, np.interp(m, m[sure], move[sure]) if sure.sum() > 40 else np.zeros(len(m))


def single(road, q, walls):
    """The things of a [[row]]: at the metres `at_m`, or one every `each_m` metres from the first metre of `along` on; `right` metres from the road's line (one number, or one for each) or, with `on`, on the long thing of that name
    that is nearest to there."""
    k = q["stretch"] - 1
    m = road.metre(k, np.array(q["at_m"], float)) if "at_m" in q else np.arange(*(road.metre(k, np.array(q["along"], float)) + [0, 1e-6]), float(q["each_m"]))
    off = np.broadcast_to(np.array(q["right"], float), len(m)).copy()
    keep = np.array([min((abs(v - road.metre(k, s)) for s in q.get("skip", [])), default=99) > (3 if "at_m" in q else q["each_m"] / 2) for v in m], bool)
    m, off = m[keep], off[keep]
    if "on" in q:
        side = np.full(len(m), np.nan)
        for w in walls:
            if w["stretch"] == q["stretch"] and w["what"].startswith(q["on"]):
                line = np.array(w["line"], float)
                there = (m >= line[0, 0]) & (m <= line[-1, 0])
                v = on(line, m)
                side = np.where(there & ~(np.abs(side - off) < np.abs(v - off)), v, side)
        m, off = m[np.isfinite(side)], (side + q.get("behind", 0.0))[np.isfinite(side)]
    rest = {n: v for n, v in q.items() if n not in ("along", "each_m", "at_m", "right", "on", "behind", "skip")}
    return [rest | {"at": [round(float(a), 2), round(float(b), 2)]} for a, b in zip(m, off)]


def snapped(road, k, q, standing, photo=None, look=None):
    """A long thing as it was read goes onto the laser's points where the program found a line within 0.6 m of it, and a rail elsewhere onto its picture in the photo, unless it says `as_said`."""
    line = np.array(q["line"], float)
    line[:, 0] = road.metre(k, line[:, 0])
    if q.get("as_said"):
        return line.round(2).tolist()
    m = np.unique(np.concatenate([line[:, 0], np.arange(np.ceil(line[0, 0] / 5) * 5, line[-1, 0], 5.0)]))
    v = on(line, m)
    if look is not None and line[-1, 0] - line[0, 0] > 20:
        v = v + np.interp(m, *by_photo(road, k, photo, look, line))
    seen = np.full(len(m), np.nan)
    for w in standing:
        a = np.array(w["line"])
        there = (m >= a[0, 0] - 2) & (m <= a[-1, 0] + 2)
        x = np.interp(m, a[:, 0], a[:, 1])
        ok = there & (np.abs(x - v) < 0.6) & ~(np.abs(seen - v) < np.abs(x - v))
        seen[ok] = x[ok]
    ok = np.isfinite(seen)
    if ok.sum() > 3:
        v = np.where(ok, seen, v)
        # What was built beside a road keeps its distance from it; what wavers by a hand is the laser's.
        v = np.where(ok, median_filter(v, 9, mode="nearest"), v)
    return simple(np.c_[m, v], 0.1).round(2).tolist()


def moves(read, drawn, far=0.35, long=8):
    """Where a line was drawn more than `far` beside where it was written, for at least `long` metres: a reader has to see whether the program went to the right thing or to its neighbour."""
    m = np.arange(np.ceil(read[0][0]), read[-1][0], 1.0)
    d = on(drawn, m) - on(read, m)
    away, said = np.r_[False, np.abs(d) > far, False], []
    for a, b in np.flatnonzero(np.diff(away)).reshape(-1, 2):
        if b - a >= long:
            said.append(f"metres {m[a]:.0f} to {m[b - 1]:.0f}, {abs(np.median(d[a:b])):.1f} m to the {'right' if d[a] > 0 else 'left'}")
    return said


def no_tree(road, out, hand):
    """Where no tree stands: on the paving and a metre and a half beside it, at walls, at things, on houses, and where the reader says so."""
    houses = json.loads((road.folder / "houses.json").read_text()) if (road.folder / "houses.json").is_file() else []
    shapes = shapely.buffer([shapely.Polygon(np.array(h["ground"], float)[:, :2]) for h in houses], 0.8) if houses else []
    spots = np.array([road.at(q["stretch"] - 1, *q["at"])[:2] for q in out["things"]]).reshape(-1, 2)
    wide = np.array([q.get("clear_m", 4.0) for q in out["things"]])
    lines = [np.concatenate([road.at(w["stretch"] - 1, np.arange(w["line"][0][0], w["line"][-1][0], 1.0), on(w["line"], np.arange(w["line"][0][0], w["line"][-1][0], 1.0)))[:, :2]]) for w in out["walls"]]
    walls = [(room, cKDTree(np.concatenate(some))) for room, some in ((1.1, lines), (2.6, [v for v, w in zip(lines, out["walls"]) if w.get("high_m", 0) >= 2.2])) if some]
    # A wide thing keeps its whole ground free, not a circle round its middle.
    grounds = []
    for t in out["things"]:
        if "span" in t:  # from foot to foot: feet of steel are full of the laser's points, as a tree is
            k, m = t["stretch"] - 1, float(road.metre(t["stretch"] - 1, t["at"][0]))
            grounds.append(shapely.Polygon([road.at(k, m + a, b)[:2] for a, b in ((-2.5, t["span"][0] - 2.5), (-2.5, t["span"][1] + 2.5), (2.5, t["span"][1] + 2.5), (2.5, t["span"][0] - 2.5))]))
        if max(t.get("size", [0])[:2]) > 3:
            c, on_ = road.at(t["stretch"] - 1, t["at"][0], t["at"][1])[:2], road.at(t["stretch"] - 1, t["at"][0] + 1, t["at"][1])[:2]
            a = math.atan2(*(on_ - c)) + math.radians(t.get("turn", 180.0))
            across, along_ = np.array([math.cos(a), -math.sin(a)]) * (t["size"][0] / 2 + 1), np.array([math.sin(a), math.cos(a)]) * (t["size"][1] / 2 + 1)
            grounds.append(shapely.Polygon([c + across + along_, c + across - along_, c - across - along_, c - across + along_]))

    def off(q):
        bad = np.zeros(len(q), bool)
        for k, part in enumerate(road.parts):
            m, x = road.of(k, q)
            s = out["stretches"][k]
            bad |= (m > part["m"][0] + 1) & (m < part["m"][-1] - 1) & (x > on(s["left"], m) - 1.2) & (x < on(s["right"], m) + 1.2)
            for h in hand.get("no", []):
                if h["what"] == "tree" and h["stretch"] == k + 1:
                    a, b = road.metre(k, h["along"])
                    lo, hi = h.get("off", (-99, 99))
                    bad |= (m > a) & (m < b) & (x > lo) & (x < hi)
        bad |= over.near_deck(out["overs"], q)
        for room, tree in walls:
            bad |= np.isfinite(tree.query(q, distance_upper_bound=room)[0])
        if len(spots):
            d, i = cKDTree(spots).query(q)
            bad |= d < wide[i]
        for p in [*shapes, *grounds]:
            x0, y0, x1, y1 = p.bounds
            near = np.flatnonzero((q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1))
            bad[near] |= shapely.contains_xy(p, q[near])
        return bad

    return off


def draw(way, road, out):
    """Everything drawn back over the pictures of `along`: orange the asphalt's rims, green paint, magenta rails and walls, yellow things, rings for trees, blue grounds."""
    to, base = road.folder / "along", road.folder / "along" / "bare"
    long, reach, dot, top = along.LONG, along.REACH, along.DOT, 26
    tall = int(2 * reach / dot)
    for f in sorted(base.glob("*.jpg")):
        k = int(f.name[0]) - 1
        a = road.metre(k, float(f.stem[2:]))
        a -= way.long if a > road.parts[k]["m"][-1] else 0  # the first picture begins before the stretch does
        im = Image.open(f).convert("RGB")
        d = ImageDraw.Draw(im)
        px = lambda m, off, low=False: (34 + (m - a) / dot, top + (tall + top) * low + (off + reach) / dot)
        under = im.crop((0, top + tall, *im.size))  # what lies further out than the upper picture reaches must not run on into the lower one
        for g in out["grounds"]:
            if g["stretch"] - 1 == k:
                q = [px(road.metre(k, m_), v) for m_, v in g["outline"]]
                d.line(q + q[:1], fill=(90, 170, 255))
                d.text(q[0], g["what"], fill=(150, 200, 255))
        for one in out["overs"]:
            q, v = road.of(k, over.footprint(one))
            if (np.abs(v) < 3 * reach).all() and (q > a - 50).all() and (q < a + long + 50).all():
                q = [px(*r) for r in zip(q, v)]
                d.line(q + q[:1], fill=(0, 230, 230))
                d.text(q[0], "bridge over the road", fill=(0, 230, 230))
        im.paste(under, (0, top + tall))
        s = out["stretches"][k]
        m = np.arange(a, a + long + 0.5, 0.5)
        for side in ("left", "right"):
            d.line([px(x, v) for x, v in zip(m, on(s[side], m))], fill=(255, 150, 40))
        for p in s["paint"]:
            for u, v in p["strokes"]:
                if v > a and u < a + long:
                    x = np.linspace(max(u, a), min(v, a + long), max(2, int((min(v, a + long) - max(u, a)) / 5) + 1))
                    d.line([px(q, w) for q, w in zip(x, on(p["line"], x))], fill=(0, 230, 60))
        for low in (False, True):
            for w in out["walls"]:
                j = w["stretch"] - 1
                x = np.arange(w["line"][0][0], w["line"][-1][0] + 0.5, 1.0)
                q, v = (x, on(w["line"], x)) if j == k else road.of(k, road.at(j, x, on(w["line"], x))[:, :2])
                in_ = (q >= a) & (q <= a + long) & (np.abs(v) < reach)
                for part in np.split(np.flatnonzero(in_), np.flatnonzero(np.diff(np.flatnonzero(in_)) != 1) + 1):
                    if len(part) > 1:
                        d.line([px(q[i], v[i], low) for i in part], fill=(255, 60, 255))
                        d.text((px(q[part].min(), 0)[0] + 3, px(0, v[part[0]], low)[1] - 13), w["what"], fill=(255, 150, 255))
            for t in out["things"]:
                j = t["stretch"] - 1
                q, v = (road.metre(j, t["at"][0]), t["at"][1]) if j == k else (float(x) for x in road.of(k, road.at(j, *t["at"])[:2]))
                if a <= q <= a + long and abs(v) < reach:
                    x, y = px(q, v, low)
                    d.line([(x - 7, y), (x + 7, y)], fill=(255, 255, 0))
                    d.line([(x, y - 7), (x, y + 7)], fill=(255, 255, 0))
                    d.text((x + 6, y + 3), t["what"], fill=(255, 255, 0))
        if out["trees"]:
            t = np.array(out["trees"])
            q, v = road.of(k, t[:, :2])
            for i in np.flatnonzero((q > a) & (q < a + long) & (np.abs(v) < reach) & (np.hypot(*(road.at(k, q, v)[:, :2] - t[:, :2]).T) < 0.5)):
                x, y = px(q[i], v[i], True)
                r = t[i, 3] / dot
                d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255))
        im.save(to / f.name, quality=90)
    print(f"drawn over the pictures in {to}: orange the asphalt's rims, green paint, magenta rails and walls, yellow things, white rings trees, blue grounds")
