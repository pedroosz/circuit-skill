"""What comes along with a road without anybody naming it each time: grass at the asphalt's rim and under the rails, the piece that closes a rail where another kind goes on, gaps in what grows in rows. The way's recipe says it once
(`[grows]`, `[ends]`, ../references/long-recipe.md); a wall of the reader's file with the same name at the same place counts more."""

import math

import numpy as np
import shapely

import stock

SOFT = {"earth", "grass", "meadow", "soil"}  # grounds beside the road that grass grows on; on all others none does
STEP = 1.0


def runs(ok, m, least):
    """Stretches of the metres `m` where `ok` holds, no shorter than `least`."""
    edge = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
    return [(a, b - 1) for a, b in zip(edge[::2], edge[1::2]) if m[b - 1] - m[a] >= least]


def pavings(road, s, step=8.0):
    """The asphalt of all stretches in pieces of a few metres: outlines on the map, the stretch and the metre of each."""
    out, of = [], []
    for k, st in enumerate(s["stretches"]):
        part = road.parts[k]
        m = np.linspace(part["from"], part["to"], max(2, math.ceil((part["to"] - part["from"]) / step) + 1))
        l, r = (road.at(k, m, stock.on(st[side], m))[:, :2] for side in ("left", "right"))
        out.append(shapely.make_valid(shapely.polygons(np.stack([l[:-1], l[1:], r[1:], r[:-1]], 1))))
        of.append(np.c_[np.full(len(m) - 1, k), (m[:-1] + m[1:]) / 2])
    return shapely.STRtree(np.concatenate(out)), np.concatenate(of)


def elsewhere(paved, k, m, q, far=60.0):
    """Which of the places `q`, at the metres `m` of stretch `k`, lie on asphalt all the same: on another stretch's, where a slip road leaves, or on that of the same road where it comes by again."""
    tree, of = paved
    i, j = tree.query(shapely.points(q), predicate="within")
    on = np.zeros(len(q), bool)
    on[i[(of[j, 0] != k) | (np.abs(of[j, 1] - np.asarray(m)[i]) > far)]] = True
    return on


def grown(road, s, rule):
    """Strips of grass as walls are given: [metre, metres to the right]. `rule`: `edge`: what stands along the rim where nothing else does; `rail`: what stands under a rail that runs close beside it; `off_m`: so far behind the rim it begins;
    `reach_m`: a rail within so many metres of the rim has it under itself; `rails`: how the names of rails begin."""
    if not rule:
        return []
    paved = pavings(road, s)
    off, reach, names = float(rule.get("off_m", 0.05)), float(rule.get("reach_m", 1.6)), rule.get("rails", "guard_rail")
    out = []
    for k, st in enumerate(s["stretches"]):
        part = road.parts[k]
        m = np.arange(part["from"], part["to"] + STEP / 2, STEP)
        for side, sign in (("left", -1), ("right", 1)):
            rim = stock.on(st[side], m)
            soft, railed = np.ones(len(m), bool), np.zeros(len(m), bool)
            for b in s["bridges"]:
                if b["stretch"] == k + 1:
                    p, q = road.metre(k, b["along"])
                    soft &= (m < p - 1) | (m > q + 1)
            just = np.c_[m, rim + sign * 0.35]
            soft &= ~elsewhere(paved, k, m, road.at(k, m, just[:, 1])[:, :2])
            for g in s["grounds"]:
                if g["stretch"] == k + 1 and g["what"] not in SOFT:
                    x = np.c_[road.metre(k, [q[0] for q in g["outline"]]), [q[1] for q in g["outline"]]]
                    soft &= ~shapely.contains_xy(shapely.buffer(shapely.make_valid(shapely.Polygon(x)), 0.3), just)
            for w in s["walls"]:
                if w["stretch"] != k + 1:
                    continue
                x = road.metre(k, [q[0] for q in w["line"]])
                there = (m >= x[0]) & (m <= x[-1])
                gap = sign * (np.interp(m, x, [q[1] for q in w["line"]]) - rim)
                if w["what"].startswith(names):
                    railed |= there & (gap > -0.3) & (gap < reach)
                else:  # a wall that stands at the rim itself, or somebody has said what grows there
                    soft &= ~(there & (gap > -0.8) & (gap < (reach if w["what"] in rule.values() else 0.6)))
            jump = np.abs(np.gradient(rim, STEP)) > 0.7  # the corner of a bay
            for what, ok in ((rule.get("rail"), soft & railed & ~jump), (rule.get("edge"), soft & ~railed & ~jump)):
                for a, b in runs(ok, m, 3.0) if what else ():
                    line = stock.simple(np.c_[m[a : b + 1], rim[a : b + 1] + sign * off], 0.06)
                    out.append({"stretch": k + 1, "what": what, "line": line.round(2).tolist(), "faces": "road", "grown": True})
    return out


def broken(w, m, seed):
    """A row with `gaps`, so great a share of it missing here and there, or with `other` pieces at the metres `other_along`: its parts, each with its name and its metres. The parts are whole pieces long where the row says how long one is (`piece_m`)."""
    a, b, long = m[0], m[-1], float(w.get("piece_m", 6.0))
    if "other" in w:
        cuts = sorted({min(b, max(a, a + round((v - a) / long) * long)) for q in w["other_along"] for v in q} | {a, b})
        inside = lambda v: any(p <= v <= q for p, q in w["other_along"])
        parts = [(w["other"] if inside((p + q) / 2) else w["what"], p, q) for p, q in zip(cuts, cuts[1:]) if q > p]
    elif w.get("gaps"):
        dice, parts, at = np.random.default_rng(seed), [], a
        while at < b - 0.5 * long:
            some, none = 1 + dice.geometric(0.5), dice.geometric(min(1.0, 0.5 * (1 - w["gaps"]) / max(w["gaps"], 1e-3)))
            parts.append((w["what"], at, min(b, at + some * long)))
            at += (some + none) * long
    else:
        return [(w["what"], m)]
    return [(n, np.unique(np.r_[p, m[(m > p) & (m < q)], q])) for n, p, q in parts]


def closed(road, s, rules):
    """Where a rail of one kind ends and does not go into the ground, the piece that belongs there: `[ends]` NAME = { begin = MODEL, end = MODEL, back_m = .. }; an end the reader calls "cut" gets none. As things are given."""
    out = []
    for w in s["walls"]:
        r = rules.get(w["what"])
        if not r:
            continue
        k = w["stretch"] - 1
        x, y = np.array(w["line"], float).T
        x = road.metre(k, x)
        right = np.median(y) > np.median(stock.on(s["stretches"][k]["right"], x)) - 3
        for first, how in zip((True, False), w.get("ends", ["on", "on"])):
            at = x[0 if first else -1]
            if how != "on" or not road.parts[k]["from"] + 1 < at < road.parts[k]["to"] - 1:  # at a cut the next tile has the rest of it
                continue
            i, j = (0, 1) if first else (-2, -1)
            askew = math.degrees(math.atan2(y[j] - y[i], x[j] - x[i]))
            back = float(r.get("back_m", 0.0)) * (1 if right else -1)
            # The pieces are made for a rail on the right; on the left the one that begins there is the one that ends here.
            out.append({"stretch": k + 1, "what": r["begin" if first == bool(right) else "end"], "at": [float(at), round(float(y[0 if first else -1]) + back, 2)], "turn": (270.0 if right else 90.0) + askew})
    return out
