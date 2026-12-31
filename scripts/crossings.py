"""Everything that passes over a road, under it, or that it runs through itself, in one list: bridges over it, its own bridges, tunnels, ways and water below, and the places where it crosses itself. The open map and the
laser are asked by themselves and laid beside each other, for each of them misses some: the map does not know a deck's ends, and the laser never sees the inside of a tunnel."""

import numpy as np
from scipy.ndimage import maximum_filter1d

import measured
import over
import tunnel
from ground import OBJECT

GONE = ("proposed", "construction", "razed", "abandoned", "disused", "platform", "platform_edge", "elevator", "corridor")
LEAST_DEEP, LEAST_LONG = 1.0, 3.0  # metres: a hollow under the road that is less than this is a rut in the survey's ground
HOLLOW = 1.2  # metres: a hollow on both sides of the bank that is deeper than this is a way or a stream that goes through
ROOF = 3.0  # metres over the road: ground so high above it is a hill it goes through
NEAR = 14.0  # metres along the road: what is told of the same thing by two of them lies no further apart
WORDS = {"over": "over the road", "bridge": "the road is on a bridge", "tunnel": "the road is in a tunnel", "below": "below the road", "level": "at the road's own height?"}
yes = lambda t, k: t.get(k, "no") not in ("no", "")


class Lap:
    """A closed lap as `along.Road` tells a tile's road, so that the same questions can be asked of both. `c`: a place every metre; `right`, `l`, `r`, `up`, `tilt` at each."""

    def __init__(self, c, right, l, r, up, tilt):
        from scipy.spatial import cKDTree

        self.n, more = len(c), 60
        k = np.arange(-more, self.n + more) % self.n  # beyond the start line it goes on
        step = np.r_[0, np.cumsum(np.hypot(*np.diff(c[k], axis=0).T))]
        t = np.gradient(c[k], axis=0)
        self.parts = [{"m": step - step[more], "c": c[k], "up": up[k], "tilt": tilt[k], "right": right[k], "ahead": t / np.linalg.norm(t, axis=1)[:, None], "from": 0.0, "to": float(step[more + self.n] - step[more]), "driven": True,
                       "lanes_left": -l[k], "lanes_right": r[k], "paved_left": -l[k], "paved_right": r[k], "tree": cKDTree(c[k])}]
        self.long = self.parts[0]["to"]

    def metre(self, k, metre):
        return np.asarray(metre, float)

    def at(self, k, metre, off=0.0):
        p = self.parts[k]
        m, off = np.broadcast_arrays(np.asarray(metre, float), np.asarray(off, float))
        on = lambda v: np.interp(m, p["m"], v)
        r = np.stack([on(p["right"][:, 0]), on(p["right"][:, 1])], -1)
        r /= np.linalg.norm(r, axis=-1, keepdims=True)
        return np.concatenate([np.stack([on(p["c"][:, 0]), on(p["c"][:, 1])], -1) + off[..., None] * r, (on(p["up"]) + on(p["tilt"]) * off)[..., None]], -1)

    def of(self, k, q):
        p = self.parts[k]
        i = p["tree"].query(q)[1]
        d = q - p["c"][i]
        return p["m"][i] + (d * p["ahead"][i]).sum(-1), (d * p["right"][i]).sum(-1)


def dense(q, step=2.0):
    q = np.asarray(q, float)[:, :2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1)


def called(tags):
    """What the open map says of a way, in words."""
    what = next(w for w in ("highway", "railway", "waterway") if w in tags)
    kind = tags[what].replace("_", " ")
    more = [k if tags[k] == "yes" else f"{k}={tags[k]}" for k in ("bridge", "bridge:structure", "tunnel", "covered", "layer", "maxheight", "width", "lanes", "surface") if yes(tags, k)]
    return {"highway": "road", "railway": "railway", "waterway": "water"}[what] + f" ({kind}{', ' + tags['ref'] if 'ref' in tags else ''})" + (": " + ", ".join(more) if more else "")


def layer(tags):
    try:
        return int(float(tags["layer"]))
    except (KeyError, ValueError):
        return 1 if yes(tags, "bridge") else -1 if yes(tags, "tunnel") else 0


def runs(on, m, gap=3.0):
    """[(from, to)] of the metres where something holds; what is parted by less than `gap` belongs together."""
    k = np.flatnonzero(on)
    if not len(k):
        return []
    cut = np.flatnonzero(np.diff(m[k]) > gap + 1)
    return [(float(m[k[a]]), float(m[k[b]])) for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(k) - 1])]


def by_map(road, k, ways, here):
    """What the open map has at stretch `k`: (rows, own rows)."""
    p, out = road.parts[k], []
    lo, hi = (np.interp(p["m"], p["m"], p[n]) for n in ("paved_left", "paved_right"))
    near = []
    for tags, line in ways:
        if not any(w in tags and tags[w] not in GONE for w in ("highway", "railway", "waterway")) or tags.get("area") == "yes" or len(line) < 2:
            continue
        q = dense(line)
        d, i = p["tree"].query(q, distance_upper_bound=60)
        if not np.isfinite(d).any():
            continue
        m, off = road.of(k, q)
        t = np.gradient(q, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        i = np.minimum(i, len(p["m"]) - 1)
        turn = np.abs((t * p["ahead"][i]).sum(1))
        on = np.isfinite(d) & (off > lo[i] - 1.5) & (off < hi[i] + 1.5)
        near.append((tags, np.asarray(line, float)[:, :2], q, m, off, turn, on, np.isfinite(d), i))
    own = [v for v in near if "highway" in v[0] and v[6].sum() > 2 and (v[5][v[6]] > 0.94).mean() > 0.8 and (v[6] & (v[5] > 0.94)).sum() > 0.5 * v[7].sum()]
    corners = np.concatenate([v[1] for v in own]) if own else np.zeros((0, 2))
    for tags, _, _, m, _, _, on, _, _ in own:
        for word, says in (("bridge", yes(tags, "bridge")), ("tunnel", yes(tags, "tunnel") or yes(tags, "covered"))):
            if says:
                out.append({"is": word, "from": float(m[on].min()), "to": float(m[on].max()), "map": called(tags)})
    mine = {id(v) for v in own}
    for v in near:
        tags, line, q, m, off, turn, on, _, i = v
        if id(v) in mine:
            continue
        # Where it goes from one side to the other, and beyond both rims.
        for j in np.flatnonzero((np.sign(off[1:]) != np.sign(off[:-1])) & (np.abs(off[1:]) < 6) & (np.abs(off[:-1]) < 6) & (np.abs(np.diff(m)) < 12)):
            a, b = max(0, j - 40), min(len(q), j + 42)
            part = off[a:b]
            room = -2.5 if yes(tags, "tunnel") or yes(tags, "bridge") else 2  # the map cuts a way where its bridge or pipe ends
            if part.min() > lo[i[j]] - room or part.max() < hi[i[j]] + room:
                continue
            at = float(m[j])
            if len(corners) and any(np.hypot(*(corners - c).T).min() < 0.6 for c in line[np.hypot(*(line - q[j]).T) < 12]):
                continue  # they meet: a mouth, not a crossing
            layers = [layer(o[0]) for o in own if o[3][o[6]].min() - 5 <= at <= o[3][o[6]].max() + 5]
            up = np.interp(at, p["m"], p["up"])
            beside = [(off[a:b] < lo[i[j]] - 3) & (off[a:b] > lo[i[j]] - 25), (off[a:b] > hi[i[j]] + 3) & (off[a:b] < hi[i[j]] + 25)]
            low = [float(np.median(here(q[a:b][s])) - up) if s.sum() > 1 else np.nan for s in beside]
            mine_ = max(layers, default=0)
            word = "over" if layer(tags) > mine_ else "below" if layer(tags) < mine_ or "waterway" in tags or np.nanmax(low) < -1.5 else "level"
            out.append({"is": word, "from": at, "to": at, "map": called(tags), "beside": [None if np.isnan(z) else round(z, 1) for z in low]})
    return out


def before(z, far=(12, 30)):
    """The ground some way before each place, as it mostly is there."""
    k = np.arange(len(z))[:, None] - np.arange(*far, 3)[None]
    return np.median(z[np.clip(k, 0, len(z) - 1)], 1)


def behind(road, k, side, rim, most=16.0):
    """The rim of the whole road on one side: where a carriageway of its own runs close beside, that one's far rim."""
    p, out = road.parts[k], rim.copy()
    for j, o in enumerate(road.parts):
        if j == k:
            continue
        q = p["c"] + (rim + side * 4.0)[:, None] * p["right"]
        d, i = o["tree"].query(q, distance_upper_bound=most)
        on = np.flatnonzero(np.isfinite(d))
        i = i[on]
        far = [((o["c"][i] + o[n][i][:, None] * o["right"][i] - p["c"][on]) * p["right"][on]).sum(1) for n in ("paved_left", "paved_right")]
        out[on] = side * np.maximum(side * out[on], np.maximum(side * far[0], side * far[1]))
    return out


def by_laser(road, k, here):
    """Where the bare ground is not under the road's surface: a hollow that it goes over, or a hill that it goes through."""
    p, out = road.parts[k], []
    m = p["m"]
    x = p["lanes_left"][:, None] + np.linspace(0.1, 0.9, 7)[None] * (p["lanes_right"] - p["lanes_left"])[:, None]
    off = np.nan_to_num(x)
    q = p["c"][:, None] + off[..., None] * p["right"][:, None]
    gap = np.median(np.asarray(here(q.reshape(-1, 2))).reshape(off.shape) - p["up"][:, None] - p["tilt"][:, None] * off, 1)
    for word, on, say in (("bridge", gap < -LEAST_DEEP, "ground {:.1f} m below the road"), ("tunnel", gap > ROOF, "ground {:.1f} m over the road")):
        for a, b in runs(on, m):
            if b - a + 1 >= LEAST_LONG:
                here_ = gap[(m >= a) & (m <= b)]
                out.append({"is": word, "from": a, "to": b, "laser": say.format(abs(float(here_.min() if word == "bridge" else here_.max())))})
    # What goes through below shows on both sides of the bank at the same place, although the road's own ground goes on over it.
    deep = []
    for side, rim in ((-1, p["paved_left"]), (1, p["paved_right"])):
        rim = behind(road, k, side, rim)
        z = np.min([here(p["c"] + (rim + side * v)[:, None] * p["right"]) - p["up"] for v in (3.0, 5.0, 7.0, 9.0)], 0)
        round_ = np.minimum(before(z), before(z[::-1])[::-1])
        deep.append(round_ - z)
    both = np.minimum(maximum_filter1d(deep[0], 21), maximum_filter1d(deep[1], 21))  # it may go through at a slant
    for a, b in runs(both > HOLLOW, m, 8.0):
        in_it = m[(np.maximum(*deep) > HOLLOW) & (m >= a - 11) & (m <= b + 11)]
        a, b = float(in_it.min()), float(in_it.max())
        out.append({"is": "below", "from": a, "to": b, "laser": f"a hollow on both sides of the road, {np.maximum(*deep)[(m >= a) & (m <= b)].max():.1f} m deeper than the ground before and behind"})
    # In a tunnel the survey has the hill above it: a road laid on that climbs like none.
    slope = np.abs(np.gradient(p["up"], m))
    for a, b in runs(slope > 0.25, m, 12.0):
        out.append({"is": "tunnel", "from": a, "to": b, "laser": f"the road's height jumps by {np.ptp(p['up'][(m >= a - 2) & (m <= b + 2)]):.1f} m: it was read off what lies above it, or below"})
    return out


def by_itself(road):
    """Where the road goes over itself: the one that is higher is a bridge there, the other lies below it."""
    out = [[] for _ in road.parts]
    for k, p in enumerate(road.parts):
        for j, o in enumerate(road.parts[: k + 1]):
            if not (p.get("driven", True) and o.get("driven", True)):
                continue
            d, i = o["tree"].query(p["c"], k=min(12, len(o["c"])), distance_upper_bound=14.0) if j == k else (v[:, None] for v in o["tree"].query(p["c"], distance_upper_bound=3.0))
            if j == k:  # its own next metres are no crossing
                d, i = near_but_not_next(p, d, i)
            i_ = np.minimum(i, len(o["m"]) - 1)
            ok = np.isfinite(d) & (d < 3.0)
            turn = np.abs((p["ahead"][:, None] * o["ahead"][i_]).sum(-1))
            ok &= turn < 0.97
            for a, b in runs(ok.any(1), p["m"], 6.0):
                r = np.flatnonzero((p["m"] >= a) & (p["m"] <= b) & ok.any(1))
                r = r[len(r) // 2]
                h = float(p["up"][r] - o["up"][i_[r][ok[r]][0]])
                other = float(o["m"][i_[r][ok[r]][0]])
                if j == k and other > p["m"][r]:
                    continue  # told once, at the later of both metres
                for own, at, hi in ((k, float(p["m"][r]), h > 0), (j, other, h <= 0)):
                    there = other if at == float(p["m"][r]) and own == k else float(p["m"][r])
                    word = "level" if abs(h) < 2.5 else "bridge" if hi else "over"
                    out[own].append({"is": word, "from": at, "to": at, "map": f"the road itself, at its metre {there:.0f}", "laser": f"{abs(h):.1f} m between both", "itself": True})
    return out


def near_but_not_next(p, d, i, least=60.0):
    """Of the nearest places of a line to itself those that are a good way on. Asked again with more room, because its own next metres are always nearer."""
    m = p["m"]
    out_d, out_i = np.full((len(m), 1), np.inf), np.zeros((len(m), 1), int)
    for r, js in enumerate(p["tree"].query_ball_point(p["c"], 3.0)):
        js = np.array([j for j in js if abs(m[j] - m[r]) > least])
        if len(js):
            e = np.hypot(*(p["c"][js] - p["c"][r]).T)
            out_d[r], out_i[r] = e.min(), js[e.argmin()]
    return out_d, out_i


def by_decks(road, decks, rims):
    """What the laser found above the lanes: [(stretch, row)]. A deck counts for every stretch it goes over; one that is the road itself is its own bridge."""
    out = []
    for one in decks:
        line = np.array(one["line"])
        own = over.own(road, one, rims)
        for k, p in enumerate(road.parts):
            fine = np.stack([np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(line)), line[:, c]) for c in range(3)], 1)
            m, off = road.of(k, fine[:, :2])
            on = (off > np.interp(m, p["m"], p["lanes_left"])) & (off < np.interp(m, p["m"], p["lanes_right"])) & (m >= p["from"] - 1) & (m <= p["to"] + 1)
            clear = fine[:, 2] - np.interp(m, p["m"], p["up"])
            on &= clear > 3
            a, at = one["wide"] / 2, np.sort(m[on])
            for part in np.split(at, np.flatnonzero(np.diff(at) > 30) + 1) if on.any() else []:  # one deck may go over two legs of the same road
                c = clear[on & (m >= part[0]) & (m <= part[-1])]
                out.append((k, {"is": "over", "from": float(part[0] - a), "to": float(part[-1] + a), "laser": f"deck {one['wide']:.1f} m wide, its top {c.min():.1f} to {c.max():.1f} m over the road" + (", the road's own bridge" if own > 0.25 else ""), "deck": True}))
    return out


def joined(rows):
    """What several of them say of one thing becomes one row; what passes below one of the road's bridges is told with it."""
    out = []
    order = {"tunnel": 0, "bridge": 1, "over": 2, "below": 3, "level": 4}
    # What was measured comes first, so that a place with exact ends is not lost among those with a middle only.
    for r in sorted(rows, key=lambda r: (order[r["is"]], "laser" not in r, r["from"])):
        fits = [o for o in out if (o["is"] == r["is"] or (o["is"] in ("bridge", "tunnel") and r["is"] in ("below", "level")) or (o["is"] == "over" and r["is"] == "level")) and r["from"] < o["to"] + NEAR and r["to"] > o["from"] - NEAR]
        # Two roads over ours, 20 m apart, are two bridges; so are two hollows that were measured.
        if r["is"] in ("bridge", "tunnel", "over") and "laser" in r:
            fits = [o for o in fits if not o["laser"] or (r["from"] <= o["to"] + 1 and r["to"] >= o["from"] - 1)]
        if fits:
            o = min(fits, key=lambda o: abs(o["from"] + o["to"] - r["from"] - r["to"]))
            key = "below" if o["is"] == "bridge" and r["is"] != "bridge" else "map"
            if "map" in r and r["map"] not in o[key]:
                o[key].append(r["map"])
            if "laser" in r and r["laser"] not in o["laser"]:
                o["laser"].append(r["laser"])
            if o["is"] == r["is"] and not o["exact"]:
                o["from"], o["to"] = min(o["from"], r["from"]), max(o["to"], r["to"])
            o["itself"] |= r.get("itself", False)
            continue
        out.append({"is": r["is"], "from": r["from"], "to": r["to"], "map": [r["map"]] if "map" in r else [], "below": [], "laser": [r["laser"]] if "laser" in r else [], "beside": r.get("beside"), "exact": "laser" in r and r["to"] > r["from"], "deck": r.get("deck", False), "itself": r.get("itself", False)})
    for o in out:  # a stream in a pipe is nothing that anybody sees from the road
        o["small"] = o["is"] == "below" and not o["laser"] and all(q.startswith("water") for q in o["map"])
    return sorted(out, key=lambda o: o["from"])


def one_deck(rows, decks):
    """Where the survey calls the road's surface a deck and where its ground lies far below it: both say from where to where the road is on a bridge, and what overlaps is one."""
    out = [r for r in rows if r["is"] != "bridge"]
    some = sorted([r | {"laser": [r["laser"]]} for r in rows if r["is"] == "bridge"] + [{"is": "bridge", "from": a, "to": b, "laser": ["the road's surface is no ground there but a deck"]} for a, b in decks], key=lambda r: r["from"])
    whole = []
    for r in some:
        if whole and r["from"] <= whole[-1]["to"] + 1:
            whole[-1]["to"] = max(whole[-1]["to"], r["to"])
            whole[-1]["laser"] += [q for q in r["laser"] if q not in whole[-1]["laser"]]
        else:
            whole.append(r)
    return out + [r | {"laser": ", ".join(r["laser"])} for r in whole]


def find(road, ways, here, decks=(), points=None):
    """All of it: [{stretch, is, from, to, map, below, laser, beside, ...}] in the order of the metres. `ways`: [(tags, line)] of the open map; `here`: the bare ground; `decks`: what `over.find` found; `points`: the laser's, with the kinds that the survey gave them."""
    rims = lambda k, m: tuple(np.interp(m, road.parts[k]["m"], road.parts[k][n]) for n in ("paved_left", "paved_right"))
    rows, itself = [[] for _ in road.parts], by_itself(road)
    for k, r in by_decks(road, decks, rims):
        rows[k].append(r)
    out = []
    for k, p in enumerate(road.parts):
        seen = by_laser(road, k, here)
        if points is not None:
            seen = one_deck(seen, measured.own_decks(road, k, measured.surface(road, k, points)))
        for r in joined(rows[k] + by_map(road, k, ways, here) + seen + itself[k]):
            if p["from"] - 1 <= (r["from"] + r["to"]) / 2 <= p["to"] + 1:
                out.append({"stretch": k + 1} | {n: round(v, 1) if isinstance(v, float) else v for n, v in r.items()})
    return out


def said(row, entries):
    """Has somebody looked at this one? The entry of the recipe that says it, or None. `entries`: [(kind, stretch, from, to)]; `nothing`: somebody looked, and there is no such thing."""
    fits = {"bridge": ("bridge", "nothing"), "tunnel": ("tunnel", "nothing"), "over": ("over", "tunnel", "nothing"), "below": ("bridge", "nothing"), "level": ("bridge", "over", "nothing")}[row["is"]]
    return next((e for e in entries if e[0] in fits and e[1] == row["stretch"] and e[2] < row["to"] + NEAR and e[3] > row["from"] - NEAR), None)


def unsaid(itself, hand, entries):
    """What `crossings` wrote by itself, {kind: rows}, without what somebody has said of the same place. `entries`: makes of such rows what `said` wants."""
    known = entries(hand)
    return {what: [q for q in rows if not any(said({"is": what, "stretch": k, "from": a, "to": b}, known) for _, k, a, b in entries({what: [q]}))] for what, rows in itself.items()}


def told(rows, entries, itself=()):
    """The list as it is read. `itself`: the rows whose entry was written without anybody."""
    out = []
    for r in rows:
        e = said(r, entries)
        # Where the road goes over itself, or a carriageway of its own over another, the bridge is written down up there, not here.
        r["said"] = e is not None or (r["is"] == "over" and (r["itself"] or any("own bridge" in q for q in r["laser"])))
        where = f"{r['from']:.0f}" if r["to"] - r["from"] < 1 else f"{r['from']:.0f} to {r['to']:.0f}"
        text = [f"map: {', '.join(r['map'])}" if r["map"] else "map: nothing", f"below: {', '.join(r['below'])}" if r["below"] else "", f"laser: {', '.join(r['laser'])}" if r["laser"] else "laser: nothing"]
        out.append(f"  {'auto ' if any(r is q for q in itself) else 'ok   ' if r['said'] else 'small' if r['small'] else '?    '} {'stretch ' + str(r['stretch']) + ', ' if max(q['stretch'] for q in rows) > 1 else ''}metre {where}: {WORDS[r['is']]}. " + "; ".join(t for t in text if t))
    return out


def close(rows, entries, made, folder, file):
    """What `crossings` says at its end: the list, what it wrote down by itself, and what it would write where it is not sure. `made`: what `measured.written` gave."""
    itself = [r for r, _, sure in made if sure]
    print("\n".join(told(rows, entries, itself)) or "  nothing passes over this road or under it")
    if itself:
        print(f"auto: map and laser say the same, or two things in the laser. {len(itself)} written down in {file}")
    if some := [t for _, t, sure in made if not sure]:
        print("?: what the entry would be. Look at the picture, put it right, and write it down yourself:\n\n" + "\n".join(some))
    todo = sum(not r["said"] and not r["small"] for r in rows) - len(itself)
    print(f"{len(rows)} crossings, {len(itself)} written down by itself, {todo} that somebody has to look at (?). A picture of each: {folder}")


# --- pictures: one a place -----------------------------------------------------------------------------------------------
INK = {2: (150, 110, 70), 6: (230, 150, 60), 9: (70, 130, 230), OBJECT: (235, 235, 235)}
DOTS = 900  # of a panel's width


def panel(x, z, kind, wide, marks, title, steps=5):
    """Points seen from the side: `x` along the panel, `z` over the road; `marks`: [(x from, x to, colour)] at the road's height."""
    from PIL import Image, ImageDraw

    from photos import font

    lo, hi = wide
    ok = (x > lo) & (x < hi) & (z > -45) & (z < 30)
    x, z, kind = x[ok], z[ok], kind[ok]
    low, high = (min(-4.0, float(np.percentile(z, 0.2)) - 2), max(9.0, min(float(np.percentile(z, 99.8)) + 2, 22.0))) if len(z) else (-4.0, 9.0)
    k = DOTS / (hi - lo)
    tall = int(min(max((high - low) * k, 160), 620))
    up = tall / (high - low)  # a long bridge is drawn higher than it is
    page = np.full((tall, DOTS, 3), 24, np.uint8)
    i, j = np.clip(((high - z) * up).astype(int), 0, tall - 1), np.clip(((x - lo) * k).astype(int), 0, DOTS - 1)
    for what in (None, 2, 6, 9, OBJECT):  # what stands comes over the ground
        on = kind == what if what else ~np.isin(kind, list(INK))
        for d in (0, 1) if k > 6 else (0,):
            page[np.clip(i[on] + d, 0, tall - 1), j[on]] = INK.get(what, (110, 160, 110))
    im = Image.fromarray(page)
    d = ImageDraw.Draw(im)
    for h in range(int(np.ceil(low / steps)) * steps, int(high) + 1, steps):
        y = (high - h) * up
        d.line([(0, y), (DOTS, y)], fill=(70, 70, 80))
        d.text((3, y - 14), f"{h:+d}", fill=(150, 150, 160), font=font(12))
    each = 10 if hi - lo < 160 else 50
    for m in range(int(np.ceil(lo / each)) * each, int(hi) + 1, each):
        d.line([((m - lo) * k, tall - 6), ((m - lo) * k, tall)], fill=(150, 150, 160))
        d.text(((m - lo) * k + 2, tall - 16), f"{m}", fill=(150, 150, 160), font=font(12))
    for a, b, colour in marks:
        d.line([((a - lo) * k, high * up), ((b - lo) * k, high * up)], fill=colour, width=3)
    d.text((6, 4), title, fill="yellow", font=font(15))
    if abs(up / k - 1) > 0.05:
        d.text((6, 22), f"heights drawn {up / k:.1f} times as large", fill="yellow", font=font(13))
    return im


def picture(road, row, ways, points, look):
    """One place: the photo from above with the road straight up and what the map has there, a cut across the road, and one along it. `points`: {x, y, z, kind}; `look(places)`: the photo's colours, or None."""
    from PIL import Image, ImageDraw

    from photos import font

    k = row["stretch"] - 1
    p, a, b = road.parts[k], row["from"], row["to"]
    mid, half = (a + b) / 2, (b - a) / 2
    q = np.stack([points["x"], points["y"]], 1)
    c = road.at(k, mid)[:2]
    near = np.hypot(*(q - c).T) < half + 75
    q, z, kind = q[near].astype(float), points["z"][near].astype(float), points["kind"][near]
    m, off = road.of(k, q)
    z = z - np.interp(m, p["m"], p["up"]) - np.interp(m, p["m"], p["tilt"]) * off
    lo, hi = (float(np.interp(mid, p["m"], p[n])) for n in ("paved_left", "paved_right"))
    thick = max(half, 1.5) if row["is"] in ("over", "below") else 3.0
    red, blue = (230, 60, 60), (90, 170, 255)
    s = np.abs(m - mid) < thick
    rows = [panel(off[s], z[s], kind[s], (-45, 45), [(lo, hi, red)], f"cut across the road, metre {mid - thick:.0f} to {mid + thick:.0f}; numbers: metres to the right of its line, and over the road")]
    s = (off > lo - 4) & (off < hi + 4)
    rows.append(panel(m[s], z[s], kind[s], (mid - half - 40, mid + half + 40), [(a, b, red)], "along the road, its asphalt and 4 m beside; numbers: metres of the road, and over it"))
    # From above, the road upwards.
    side, dot = min(half + 32, 130.0), 0.2 if half < 60 else 0.4
    n = int(2 * side / dot)
    t = np.array(p["ahead"][np.abs(p["m"] - mid).argmin()])
    r = np.array([t[1], -t[0]])
    v = (np.arange(n) + 0.5) * dot - side
    place = c + v[None, :, None] * r - v[:, None, None] * t
    rgb = np.clip(np.nan_to_num(look(place)), 0, 255).astype(np.uint8) if look else np.full((n, n, 3), 40, np.uint8)
    top = Image.fromarray(rgb)
    d = ImageDraw.Draw(top)
    dots = lambda w: [((float((o - c) @ r) + side) / dot, (side - float((o - c) @ t)) / dot) for o in np.asarray(w, float)[:, :2]]
    for tags, line in ways:
        if any(w in tags for w in ("highway", "railway", "waterway")) and tags.get("area") != "yes":
            d.line(dots(dense(line)), fill=(255, 210, 60) if layer(tags) > 0 else blue if layer(tags) < 0 or "waterway" in tags else (190, 190, 190), width=2)
    for e in (a, b):
        d.line(dots([road.at(k, e, lo)[:2], road.at(k, e, hi)[:2]]), fill=red, width=3)
    high = max(sum(i.height for i in rows) + 6, 640)
    top = top.resize((high, high), Image.LANCZOS)
    page = Image.new("RGB", (top.width + 6 + DOTS, high + 30), (12, 12, 14))
    page.paste(top, (0, 30))
    y = 30
    for i in rows:
        page.paste(i, (top.width + 6, y))
        y += i.height + 6
    ImageDraw.Draw(page).text((6, 6), told([dict(row)], [])[0].strip("? ")[:230], fill="white", font=font(15))
    return page


def pictures(road, rows, ways, points, look, folder):
    """All places that are not small, a picture each, named by stretch and metre."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.jpg"):
        f.unlink()
    for r in rows:
        if not r["small"]:
            picture(road, r, ways, points, look).save(folder / f"{r['stretch']}_{(r['from'] + r['to']) / 2:06.0f}_{r['is']}.jpg", quality=88)


# --- for a long road's tile ------------------------------------------------------------------------------------------------
def entries(road, hand):
    """What the recipe says already, as `said` wants it."""
    out = [(what, q.get("stretch", 1), *(float(v) for v in road.metre(q.get("stretch", 1) - 1, q["along"]))) for what in ("bridge", "tunnel", "nothing") for q in hand.get(what, [])]
    for q in hand.get("over", []):
        m = float(road.metre(q.get("stretch", 1) - 1, q["at"][0]))
        out.append(("over", q.get("stretch", 1), m, m))
    return out


def mouths(road, rows, points):
    """Where the laser no longer sees the road begins a tunnel, and there is its other end: that is truer than what the ground or the map says. What it took for a deck in there is the tunnel's lid."""
    lids = []
    for r in rows:
        if r["is"] == "tunnel" and (lid := tunnel.seen(road, r["stretch"] - 1, r["from"], r["to"], points)):
            a, b = lid["along"]
            r["laser"].append(f"it does not see the road from metre {a:.0f} to {b:.0f}, turn = {lid['turn']}, and what lies over it is {lid['lid']:.1f} m above the road")
            r["from"], r["to"] = float(a), float(b)
            lids.append((r["stretch"], a - 2, b + 2))
    return [r for r in rows if not (r["is"] == "over" and not r["map"] and any(k == r["stretch"] and a < (r["from"] + r["to"]) / 2 < b for k, a, b in lids))]


def of_tile(way, name):
    """The list of one tile, kept in its folder. -> road, rows, ways, points, the decks over it, the ground."""
    import json

    import along

    road = along.Road(way, name)
    here = along.ground(road.folder)
    points = np.load(road.folder / "points.npz")
    points = {k: points[k] for k in ("x", "y", "z", "kind")}
    ways = [(e["tags"], e["points"]) for e in json.loads((road.folder / "map.json").read_text())["elements"] if e["type"] == "way" and e.get("points") and e.get("tags")]
    decks = over.find(road, points, here)
    rows = find(road, ways, here, decks, points)
    rows = mouths(road, rows, points)
    (road.folder / "crossings.json").write_text(json.dumps(rows))
    return road, rows, ways, points, decks, here


def make(way, name):
    """`way.py crossings`: the list, the entries that need nobody, and a picture of every place."""
    import squares
    import stock

    road, rows, ways, points, decks, here = of_tile(way, name)
    photo = squares.Photo(way.about["photo"], way.store / "photo")
    pictures(road, rows, ways, points, lambda q: photo.at(q + road.zero + way.zero), road.folder / "crossings")
    file = stock.hand_file(way, name)
    hand = entries(road, stock.read(way, road, name, itself=False) if file.is_file() or stock.pieces(way, name) else {})
    told(rows, hand)
    file = stock.itself_file(way, name)
    close(rows, hand, measured.written(file, rows, road, decks, points, here, long=way.long if way.closed else None), road.folder / "crossings", file)
    return rows
