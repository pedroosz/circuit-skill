#!/usr/bin/env python3
"""A long road in tiles, so that one worker can make one tile without knowing the others. ../references/long.md says why each step is as it is.

    way.py gather WAY            the open map and the terrain along the whole road, once, for all tiles
    way.py split  WAY            where the road is cut, and which ground belongs to which tile: WAY.tiles.json
    way.py seams  WAY            measures the road where it is cut: WAY.seams.json, and a picture of each cut to look at
    way.py look   WAY --from A --to B      the road from metre A to B pulled straight, one picture: to find a better place for a cut, or to see what stands along it
    way.py map    WAY            the tiles drawn, one picture
    way.py fetch  WAY TILE       everything that one tile is made of, into its own folder, with a page that says what is to do
    way.py road   WAY TILE       the tile's road, drawn after its own painted lines from cut to cut: road.csv, and pictures to look at
    way.py along  WAY TILE       photo and laser pulled straight along that road, with the rails, walls and rims the program finds
    way.py crossings WAY TILE    every bridge, tunnel and way below that road, by the map and by the laser, with a picture of each; writes down the sure ones by itself, WAY.tiles/TILE.crossings.toml
    way.py desk   WAY TILE       the tile in pieces for readers, a folder with task and pictures for each; --take brings home what they wrote
    way.py stock  WAY TILE       that and what a reader wrote in WAY.tiles/TILE.toml as one list, drawn back over the pictures
    way.py models WAY            the models of WAY.models that only this road has, each beside its photographs
    way.py blend  WAY TILE       all of it as a live Blender file, TILE.blend in the tile's folder
    way.py whole  WAY            all tiles that are built in one Blender file, NAME.blend beside their folders; --only t05,t06 for some
    way.py photos WAY TILE       open photographs that were taken on that road, for looking: --ask "words; other words" for more
    way.py beside WAY TILE       photographs and what was built, side by side from the same places: --at 12,40:90 picks numbers and degrees to the right
    way.py board  WAY            who works at what
    way.py take   WAY TILE --who NAME      nobody else gets this tile until it is given back; `leave` gives it back, `done` says that it is finished
    way.py check  WAY [TILE]     do the tiles cover the road and the ground once, and does what was made keep to the seams

WAY is a file, or just NAME for NAME.way.toml in the folder of recipes. What is loaded and made goes to --work FOLDER/NAME; CIRCUIT_RECIPES and CIRCUIT_WORK name the folders for good."""

import argparse
import datetime
import json
import os
import sys
import tomllib
from pathlib import Path

import numpy as np
import pyproj
import shapely
from scipy.spatial import cKDTree

import squares
from shape import dense

HERE = Path(__file__).resolve().parent
RECIPES = Path(os.environ.get("CIRCUIT_RECIPES", "recipes")).expanduser()
STEP = 10.0  # metres from row to row where a cut is looked for
BESIDE = 150.0  # metres: another stretch of the same road so near has to be in the same tile, and is cut together with this one
AWAY = 400.0  # metres along the road from which on it is "another stretch"
CLEAR = 50.0  # what the recipe's [[keep]] names stays so far away from a cut: on 40 m to each side nobody may change anything
CHOSEN = 400.0  # metres round a place named in the recipe's `cuts` where nothing else is cut
ROOM = 60.0  # no cut so near to a bridge, a mouth, a change of lanes
CALM = 300.0  # from here on more room is no better
SMALL = {"track", "path", "footway", "cycleway", "steps", "bridleway", "service", "pedestrian", "proposed", "construction"}
KNOWN = {"id", "name", "paint", "line", "crs", "zero", "closed", "tile", "heights", "laser", "photo", "houses", "keep", "cuts", "seam", "sources", "trees", "crops", "grows", "ends", "looks_to", "posts", "worded", "wind_from", "say", "utc_offset", "made_by"}


class Way:
    """The long road: one line with one running metre, on one flat map, for ever. A tile is cut out of it and never measures it anew."""

    def __init__(self, name, work):
        self.file = Path(name) if str(name).endswith(".toml") else RECIPES / f"{name}.way.toml"
        if not self.file.is_file():
            raise SystemExit(f"no such road: {self.file}")
        self.about = a = tomllib.loads(self.file.read_text())
        if odd := set(a) - KNOWN:
            raise SystemExit(f"{self.file}: nobody knows {', '.join(sorted(odd))}")
        self.id, self.closed, self.zero = a["id"], a.get("closed", True), np.array(a["zero"], float)
        if (self.zero % 1000).any():
            raise SystemExit(f"{self.file}: zero = [east, north] in whole kilometres, so that every survey's squares lie on the same lattice")
        rows = np.loadtxt(self.file.parent / a["line"], delimiter=",", skiprows=1)
        self.metre, self.points = rows[:, 0], rows[:, 1:3] - self.zero  # from here on all places are the map's own: metres from its zero
        if (np.diff(self.metre) <= 0).any():
            raise SystemExit(f"{a['line']}: its metres have to grow from row to row")
        if self.closed and np.hypot(*(self.points[0] - self.points[-1])) > 0.5:
            raise SystemExit(f"{a['line']}: a closed road ends where it began: its last row is its first place once more")
        self.long = float(self.metre[-1])
        self.folder = Path(work).expanduser() / self.id
        self.store = self.folder / "store"
        t = a.get("tile", {})
        self.most, self.land = float(t.get("most_m", 3960)), float(t.get("land_m", 400))
        self.want, self.least = float(t.get("long_m", 3200)), float(t.get("least_m", 1200))
        self.tiles_file, self.seams_file = (self.file.parent / f"{self.id}.{w}.json" for w in ("tiles", "seams"))

    def at(self, metre):
        """Places on the line, metres of the road; over the end of a closed one it begins again."""
        m = np.asarray(metre, float)
        m = np.mod(m, self.long) if self.closed else m
        return np.stack([np.interp(m, self.metre, self.points[:, k]) for k in (0, 1)], -1)

    def heading(self, metre, over=20.0):
        m = np.asarray(metre, float)
        lo, hi = (m - over, m + over) if self.closed else (np.maximum(m - over, 0), np.minimum(m + over, self.long))
        d = self.at(hi) - self.at(lo)
        return d / np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-9)[..., None]

    def rows(self, step=STEP):
        n = max(int(round(self.long / step)), 1)
        s = np.arange(n + (not self.closed)) * self.long / n
        return s, self.at(s), self.heading(s)

    def apart(self, a, b):
        """Metres along the road between two of its metres."""
        d = np.abs(np.asarray(a, float) - b)
        return np.minimum(d, self.long - d) if self.closed else d

    def degrees(self, e, n):
        """Of places in the survey's own metres."""
        return pyproj.Transformer.from_crs(self.about["crs"], 4326, always_xy=True).transform(e, n)

    def flat(self, elements):
        """The geometry of things of the open map in the map's metres: {key: points}."""
        keys = [k for k, e in elements.items() if e["type"] == "way" and e.get("geometry")]
        long = [len(elements[k]["geometry"]) for k in keys]
        if not keys:
            return {}
        ll = np.array([(g["lon"], g["lat"]) for k in keys for g in elements[k]["geometry"]])
        xy = np.stack(pyproj.Transformer.from_crs(4326, self.about["crs"], always_xy=True).transform(*ll.T), 1) - self.zero
        return dict(zip(keys, np.split(xy, np.cumsum(long)[:-1])))

    def tiles(self):
        if not self.tiles_file.is_file():
            raise SystemExit(f"{self.tiles_file} is not there: run 'split' first")
        return json.loads(self.tiles_file.read_text())["tiles"]

    def tile(self, name):
        for t in self.tiles():
            if t["id"] == name:
                return t
        raise SystemExit(f"no tile {name}: there are {', '.join(t['id'] for t in self.tiles())}")

    def map_squares(self):
        return squares.touched(self.points + self.zero, self.land + 100, squares.MAP_SIDE)


# --- what lies along the road ----------------------------------------------------------------------------------------
def along(way):
    """What a cut must keep away from and a worker wants to know, out of the open map: [{from, to, what, say, small}], metres of the road. `small`: a farm track, a culvert."""
    known = squares.known_here(way.map_squares(), way.store / "map")
    if not known:
        raise SystemExit("the open map is not here yet: run 'gather' first")
    lines = way.flat(known)
    s, p, t = way.rows(5.0)
    tree, out = cKDTree(p), []
    near = {}  # of every street, rail and water: its places every 4 m, how far from the road, at which metre, and across it or along
    for k, q in lines.items():
        tags = known[k].get("tags", {})
        what = next((w for w in ("highway", "railway", "waterway") if w in tags), None)
        if what is None or tags.get(what) in ("proposed", "construction", "razed", "abandoned", "disused"):
            continue
        fine = dense(q, 4.0)
        d, i = tree.query(fine, distance_upper_bound=70)
        on = np.isfinite(d)
        if not on.any() or len(fine) < 2:
            continue
        g = np.gradient(fine, axis=0)
        g /= np.maximum(np.hypot(*g.T), 1e-9)[:, None]
        turn = np.abs((g[on] * t[i[on]]).sum(1))
        near[k] = (what, tags, d[on], s[i[on]], turn, fine[on])
    own = {k for k, (what, _, d, _, turn, _) in near.items() if what == "highway" and len(d) > 1 and ((d < 3) & (turn > 0.94)).mean() > 0.6 and known[k]["tags"]["highway"] not in SMALL - {"service"}}
    nodes = {}
    for k in own:
        for n in known[k]["nodes"]:
            nodes.setdefault(n, set()).add(k)

    def spans(metres, gap=60.0):
        """Metres that belong together, over the road's end too."""
        m = np.sort(np.asarray(metres))
        cut = np.flatnonzero(np.diff(m) > gap)
        parts = [(m[a], m[b]) for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(m) - 1])]
        if way.closed and len(parts) > 1 and parts[0][0] + way.long - parts[-1][1] < gap:
            parts = [(parts[-1][0], parts[0][1])] + parts[1:-1]
        return parts

    def tell(metres, what, say, small=False):
        out.extend({"from": round(float(a), 1), "to": round(float(b), 1), "what": what, "say": say, "small": small} for a, b in spans(metres))

    for k in own:
        _, tags, d, m, turn, _ = near[k]
        on = m[(d < 3) & (turn > 0.94)]
        if tags.get("bridge", "no") != "no" and len(on):
            tell(on, "bridge", f"the road lies on a bridge{', ' + tags['bridge:structure'] if 'bridge:structure' in tags else ''}")
        if (tags.get("tunnel", "no") != "no" or tags.get("covered") == "yes") and len(on):
            tell(on, "tunnel", "the road runs in a tunnel")
        if tags.get("junction") == "roundabout" and len(on):
            tell(on, "roundabout", "a roundabout")
    # Where one piece of the road ends and the next begins with other lanes.
    lanes = lambda k: (known[k]["tags"].get("lanes"), known[k]["tags"].get("oneway"), known[k]["tags"]["highway"])
    where = lambda n, k: lines[k][known[k]["nodes"].index(n)]
    for n, ks in nodes.items():
        if len({lanes(k) for k in ks}) > 1:
            m = s[tree.query(where(n, next(iter(ks))))[1]]
            told = " to ".join(sorted({str(lanes(k)[0] or "?") for k in ks}))
            tell([m], "lanes", f"the lanes change ({told})")
    for k, (what, tags, d, m, turn, _) in near.items():
        if k in own:
            continue
        kind = tags[what]
        small = (what == "highway" and kind in SMALL) or what == "waterway"
        word = {"highway": f"a road ({kind.replace('_', ' ')})", "railway": f"a railway ({kind})", "waterway": f"water ({kind})"}[what]
        shared = [n for n in known[k].get("nodes", ()) if n in nodes] if what == "highway" else []
        for n in shared:
            tell([s[tree.query(where(n, k))[1]]], "mouth", f"{word} joins", small)
        ends = lines[k][[0, -1]] if what == "highway" and kind.endswith("_link") else []
        for q in ends:
            e, i = tree.query(q)
            if e < 60 and not shared:
                tell([s[i]], "ramp", f"{word} begins or ends beside the road")
        across = m[(d < 6) & (turn < 0.9)]
        if len(across) and not shared:
            up, down = tags.get("bridge", "no") != "no", tags.get("tunnel", "no") != "no"
            tell(across, "over" if up else "under" if down or what == "waterway" else "crosses", f"{word} {'on a bridge over the road' if up else 'below the road' if down or what == 'waterway' else 'crosses, over or under the road'}", small and not up)
        elif not small and len(q := m[(d < 45) & (turn < 0.8)]) and not shared:
            tell(q, "near", f"{word} close beside the road")
    out.sort(key=lambda e: (e["from"], e["to"]))
    # The two halves of a wide road and its cycle way often say the same thing in the same place.
    kept = []
    for e in out:
        twin = next((k for k in reversed(kept[-12:]) if k["what"] == e["what"] and k["say"] == e["say"] and abs(k["from"] - e["from"]) < 40 and abs(k["to"] - e["to"]) < 40), None)
        if twin is None:
            kept.append(e)
    return kept, {k: known[k] for k in own}


def houses(way):
    known = squares.known_here(way.map_squares(), way.store / "map")
    lines = way.flat({k: e for k, e in known.items() if "building" in e.get("tags", {})})
    return [shapely.Polygon(q) for q in lines.values() if len(q) > 3]


# --- where it is cut -------------------------------------------------------------------------------------------------
def strands(way, s, p, t):
    """Of every row: does another stretch of the same road run beside it (its row there), or is it alone (-1), or do several meet, cross or part here (-2): there nobody cuts."""
    tree, state = cKDTree(p), np.full(len(s), -1)
    step = way.long / len(s)
    for i, js in enumerate(tree.query_ball_point(p, BESIDE)):
        js = np.sort([j for j in js if way.apart(s[j], s[i]) > AWAY])
        if not len(js):
            continue
        runs = np.split(js, np.flatnonzero(np.diff(js) > 5) + 1)
        if way.closed and len(runs) > 1 and runs[0][0] + len(s) - runs[-1][-1] <= 5:
            runs = [np.r_[runs[-1], runs[0]]] + runs[1:-1]
        j = js[np.hypot(*(p[js] - p[i]).T).argmin()]
        state[i] = j if len(runs) == 1 and abs(t[i] @ t[j]) > 0.97 and np.hypot(*(p[j] - p[i])) > 5 else -2
    # A row whose partner does not answer stands at the end of the common stretch.
    back = state.copy()
    for i in np.flatnonzero(state >= 0):
        if abs(back[back[i]] - i) > 3 and way.closed is False or back[back[i]] < 0:
            state[i] = -2
    # Where two stretches cross or part the ground is one: room for 200 m on each side.
    for i in np.flatnonzero(state == -2):
        k = np.arange(i - round(200 / step), i + round(200 / step) + 1)
        k = k % len(s) if way.closed else k[(k >= 0) & (k < len(s))]
        state[k] = -2
    return state


def prices(way, s, p, t, found, blocks):
    """What a cut costs at every row: nothing on a long even straight with nothing near, `inf` where nobody may cut."""
    clear = np.full(len(s), CALM)
    for e in found:
        a, b = e["from"], e["to"]
        inside = ((s >= a) & (s <= b)) if a <= b else ((s >= a) | (s <= b))
        d = np.where(inside, 0.0, np.minimum(way.apart(s, a), way.apart(s, b)))
        clear = np.minimum(clear, d * (2.4 if e["small"] else 1.0))
    # How tight the bend is within 100 m, by the turn over 60 m.
    a = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    k = max(int(round(30 / (way.long / len(s)))), 1)
    turn = np.abs(np.angle(np.exp(1j * (np.roll(a, -k) - np.roll(a, k))))) / 60
    turn = np.max([np.roll(turn, j) for j in range(-3 * k, 3 * k + 1)], 0)
    price = ((CALM - clear) / CALM) ** 2 * 1.5 + np.minimum(4, (1500 * turn) ** 2) * 0.8
    price[(clear < ROOM) | (turn > 1 / 500)] = np.inf
    # No house is cut in two: not at all near the road, and further out only if there is no better place.
    tree = shapely.STRtree(blocks) if blocks else None
    side = np.stack([t[:, 1], -t[:, 0]], 1)
    for far, more in ((70, np.inf), (way.land, 0.6)):
        if tree is None:
            break
        rule = shapely.linestrings(np.stack([p - side * far, p + side * far], 1))
        hit = np.unique(tree.query(shapely.buffer(rule, 6), predicate="intersects")[0])
        price[hit] += more
    for q in way.about.get("keep", []):
        a, b = q["along"][0] - CLEAR, q["along"][1] + CLEAR
        if way.closed:
            a, b = a % way.long, b % way.long
        price[((s >= a) & (s <= b)) if a <= b else ((s >= a) | (s <= b))] = np.inf
    if not way.closed:
        price[(s < way.least) | (s > way.long - way.least)] = np.inf
    return price


def split(way):
    found, own = along(way)
    s, p, t = way.rows()
    n, step = len(s), way.long / (len(way.rows()[0]) if way.closed else len(way.rows()[0]) - 1)
    state, price = strands(way, s, p, t), prices(way, s, p, t, found, houses(way))
    # A cut goes through all that runs side by side, so it costs what it costs there too.
    both = price.copy()
    for i in np.flatnonzero(state >= 0):
        both[i] = price[i] + price[max(state[i] - 2, 0) : state[i] + 3].max()
    # Places that somebody chose with their own eyes: no other cut round about, and this one if a tile can be made with it at all.
    for m in way.about.get("cuts", []):
        i = int(np.argmin(way.apart(s, m)))
        for j in {i, int(state[i]) if state[i] >= 0 else i}:
            both[way.apart(s, s[j]) < CHOSEN] = np.inf
            both[j] = -4.0
    room = way.most - 2 * way.land  # of the road itself, east to west and south to north
    wide = lambda q: float(np.ptp(np.concatenate(q), axis=0).max()) if len(q) else 0.0

    # Links: stretches between two places where nobody cuts because strands meet, cross or part. The second strand of a pair is not looked at by itself.
    kind = np.where(state == -2, 2, np.where(state >= 0, 1, 0))
    change = np.flatnonzero(kind != np.roll(kind, 1)) if way.closed else np.r_[0, np.flatnonzero(np.diff(kind)) + 1]
    links, knots, seen = [], [], set()
    if len(change) == 0:
        # One plain ring: it begins at its best place.
        first = int(np.argmin(both))
        links.append((np.arange(first, first + n + 1), None, None))
    else:
        for c, a in enumerate(change):
            b = change[(c + 1) % len(change)] if way.closed else (change[c + 1] if c + 1 < len(change) else n)
            rows_ = np.arange(a, b if b > a else b + n)
            if kind[a % n] == 2:
                knots.append(rows_)
                continue
            if kind[a % n] == 1:
                if any(int(j) in seen for j in state[rows_ % n]):
                    continue
                seen |= {int(i) for i in rows_ % n}
            links.append((rows_, a, b))
    # How far a link may run on from its end before it is cut: as far as all that meets there still fits into one tile.
    ends = {}
    tree = cKDTree(p)

    def tail(rows_, at_start, metres):
        k = max(int(round(metres / step)), 1)
        return rows_[:k] if at_start else rows_[-k:]

    groups = join_knots(knots, links, p, n, tree)
    for group in groups:
        lo, hi = 50.0, 2.0 * way.most
        fits = lambda x: wide([p[k % n] for k in group["knots"]] + [p[tail(links[j][0], start, x) % n] for j, start in group["ends"]]) <= room
        if not fits(lo):
            raise SystemExit(f"what meets near metre {s[group['knots'][0][0] % n]:.0f} is larger than a tile of {way.most:.0f} m: make most_m larger or land_m smaller")
        for _ in range(20):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if fits(mid) else (lo, mid)
        for j, start in group["ends"]:
            ends[j, start] = lo * 0.98
    cuts = []
    for j, (rows_, a, b) in enumerate(links):
        chosen = best_cuts(rows_, both, p, step, n, way, room, ends.get((j, True)), ends.get((j, False)), whole=a is None)
        for i in chosen:
            i = int(i) % n
            pair = [float(s[i])]
            if state[i] >= 0:
                pair.append(opposite(way, s[i], s[state[i]]))
            cuts.append(pair)
    # A cut with the same tile on both sides parts nothing: a loop that comes back into the tile it left.
    while True:
        tiles = pieces(way, cuts, s, p)
        who = lambda m: next((t["id"] for t in tiles if inside(way, m, t["road"])), None)
        idle = [c for c in cuts if len(tiles) > 1 and all(who((v - 1) % way.long) == who((v + 1) % way.long) for v in c)]
        if not idle:
            break
        cuts.remove(idle[0])
    if left := [m for m in way.about.get("cuts", []) if min(float(way.apart(np.array(c), m).min()) for c in cuts) > 1.5 * STEP]:
        print(f"not cut at {', '.join(format(m, '.0f') for m in left)} as the recipe wants: with it a tile would be larger than {way.most:.0f} m, or two carriageways would not be cut together")
    tell(way, tiles, cuts, found, both, s)
    return tiles


def join_knots(knots, links, p, n, tree):
    """Which knots lie at one place (two stretches that cross are two rows of numbers), and which ends of links run into them: [{knots, ends}]."""
    group = list(range(len(knots)))
    for a in range(len(knots)):
        for b in range(a):
            if cKDTree(p[knots[a] % n]).query(p[knots[b] % n])[0].min() < BESIDE:
                old, new = group[a], group[b]
                group = [new if g == old else g for g in group]
    out = {g: {"knots": [knots[k] for k in range(len(knots)) if group[k] == g], "ends": []} for g in set(group)}
    first, last = {int(k[0] % n): g for k, g in zip(knots, group)}, {int(k[-1] % n): g for k, g in zip(knots, group)}
    for j, (rows_, a, _) in enumerate(links):
        if a is None:
            continue
        for start, row, those in ((True, int((rows_[0] - 1) % n), last), (False, int((rows_[-1] + 1) % n), first)):
            if row in those:
                out[those[row]]["ends"].append((j, start))
    return list(out.values())


def best_cuts(rows_, price, p, step, n, way, room, before, behind, whole=False):
    """The cheapest places to cut one link: cheap for themselves, tiles about as long as wanted, none larger than its box. `before`, `behind`: how far the link may run on at its two
    ends, because it belongs to a larger tile there; None: the road itself ends."""
    ok = np.flatnonzero(np.isfinite(price[rows_ % n]))
    q, want = p[rows_ % n], way.want / step
    long = len(rows_)
    if whole:
        ok = np.unique(np.r_[0, ok, long - 1])
    box = lambda a, b: np.ptp(q[a : b + 1], axis=0).max()
    end = lambda k, limit: 3.0 * max(0.0, k * step / limit - 1) * 10 + 0.4 * (1 - min(k * step / limit, 1)) ** 2 if limit else ((k - want) / want) ** 2 * 2
    if not len(ok):
        return []
    best, came = {}, {}

    def back(i):
        """How wide the stretch from each earlier row to row i is, as far back as it still fits into a tile."""
        for rows_back in (1000, 4000, i + 1):
            a = max(i + 1 - rows_back, 0)
            r = q[a : i + 1][::-1]
            wide = (np.maximum.accumulate(r) - np.minimum.accumulate(r)).max(1)
            if a == 0 or wide[-1] > room:
                return wide
        return wide

    for i in ok:
        i = int(i)
        wide = back(i)
        own = 0.0 if whole and i in (0, long - 1) else float(price[rows_[i] % n])
        cost = (0.0 if i == 0 else np.inf) if whole else (end(i, before) if before or box(0, i) <= room else np.inf)
        who = None
        for j in reversed(list(best)):
            if i - j >= len(wide) or wide[i - j] > room:
                break
            m = i - j
            if m * step < way.least:
                continue
            c = best[j] + ((m - want) / want) ** 2 * 4
            if c < cost:
                cost, who = c, j
        if np.isfinite(cost):
            best[i], came[i] = cost + own, who
    last = [i for i in best if (i == long - 1 if whole else (behind or box(i, long - 1) <= room))]
    if not last:
        raise SystemExit(f"no way to cut between row {rows_[0]} and {rows_[-1]} so that every tile fits into {way.most:.0f} m: too much stands in the way, or most_m is too small")
    i = min(last, key=lambda i: best[i] + (0 if whole else end(long - 1 - i, behind)))
    out = []
    while i is not None:
        out.append(i)
        i = came[i]
    return [rows_[i] for i in out[::-1]][:-1] if whole else [rows_[i] for i in out[::-1]]


def opposite(way, metre, about):
    """The metre of the other strand that lies straight across from this one."""
    q, side = way.at(metre), way.heading(metre)
    m = np.arange(about - 60, about + 60, 0.1)
    return float(np.mod(m[np.abs((way.at(m) - q) @ side).argmin()], way.long))


def pieces(way, cuts, s, p):
    """The tiles: stretches of the road between two cuts, and stretches that run beside each other or meet are one tile."""
    at = np.sort([c for pair in cuts for c in pair])
    if not len(at):
        return [{"id": "t01", "road": [[0.0, way.long]]}]
    part = np.searchsorted(at, s, side="right") % len(at) if way.closed else np.searchsorted(at, s, side="right")
    count = len(at) if way.closed else len(at) + 1
    head = list(range(count))
    find = lambda k: k if head[k] == k else find(head[k])
    tree = cKDTree(p)
    clear = np.min([way.apart(s, c) for c in at], 0) > 60
    for i, js in enumerate(tree.query_ball_point(p, BESIDE)):
        js = np.sort([j for j in js if way.apart(s[j], s[i]) > AWAY]).astype(int)
        for run in np.split(js, np.flatnonzero(np.diff(js) > 5) + 1) if clear[i] and len(js) else ():
            # Of each other stretch only what lies straight across: further along it may be behind a cut.
            j = run[np.hypot(*(p[run] - p[i]).T).argmin()]
            if clear[j] and find(part[i]) != find(part[j]):
                head[find(part[i])] = find(part[j])
    groups = {}
    for k in range(count):
        if way.closed:
            a, b = float(at[k - 1]), float(at[k])
        else:
            a, b = (0.0 if k == 0 else float(at[k - 1])), (way.long if k == count - 1 else float(at[k]))
        groups.setdefault(find(k), []).append([a, b])
    out = sorted(groups.values(), key=lambda g: min(0.0 if way.closed and a > b else a for a, b in g))
    return [{"id": f"t{k + 1:02d}", "road": sorted(g)} for k, g in enumerate(out)]


def length(way, a, b):
    return b - a if b > a else b - a + way.long


def inside(way, m, road):
    """Which metres belong to a tile's stretches."""
    m = np.asarray(m, float)
    out = np.zeros(m.shape, bool)
    for a, b in road:
        out |= ((m >= a) & (m < b)) if a < b else ((m >= a) | (m < b))
    return out


def tell(way, tiles, cuts, found, price, s):
    """Everything a worker has to know about its tile besides the data, and the file itself."""
    seams = []
    for pair in sorted(cuts):
        q, d = way.at(pair[0]), way.heading(pair[0], 40)
        seams.append({"id": f"s{len(seams) + 1:02d}", "at": q.round(3).tolist(), "ahead": d.round(6).tolist(), "metres": [round(v, 2) for v in pair]})
    for t in tiles:
        # Every corner of the line, not only a place now and then: a bend must not poke out of the box between two of them.
        m = np.concatenate([way.metre[inside(way, way.metre, t["road"])], np.ravel(t["road"])])
        q = way.at(m)
        lo, hi = np.floor((q.min(0) - way.land) / 2) * 2, np.ceil((q.max(0) + way.land) / 2) * 2
        t["road"] = [[round(a, 2), round(b, 2)] for a, b in t["road"]]
        t["long_m"] = round(sum(length(way, a, b) for a, b in t["road"]))
        t["box"] = [int(v) for v in (*lo, *hi)]
        t["zero"] = [int(v) for v in np.round((lo + hi) / 200) * 100]
        t["seams"] = [c["id"] for c in seams if any(abs(v - w) < 0.02 for v in c["metres"] for ab in t["road"] for w in ab)]
        t["there"] = [e for e in found if inside(way, [e["from"], e["to"]], t["road"]).any()]
    for t in tiles:
        t["beside"] = sorted({u["id"] for u in tiles if u is not t and set(u["seams"]) & set(t["seams"])})
        # Tiles that share no seam but come so near that their grounds meet.
        t["meets"] = sorted({u["id"] for u in tiles if u is not t and u["id"] not in t["beside"] and t["box"][0] < u["box"][2] and u["box"][0] < t["box"][2] and t["box"][1] < u["box"][3] and u["box"][1] < t["box"][3]
                             and near_each_other(way, t, u)})
    way.tiles_file.write_text(json.dumps({"id": way.id, "long_m": round(way.long, 2), "land_m": way.land, "seams": seams, "tiles": tiles}, indent=1) + "\n")
    print(f"{len(tiles)} tiles, {len(seams)} seams: {way.tiles_file}")
    for t in tiles:
        w, h = t["box"][2] - t["box"][0], t["box"][3] - t["box"][1]
        big = sorted({e["what"] for e in t["there"] if not e["small"]})
        print(f"  {t['id']}  {t['long_m']:5d} m  {w:4d} x {h:4d} m  metres " + ", ".join(f"{a:.0f}-{b:.0f}" for a, b in t["road"]) + f"; next to {', '.join(t['beside'])}" + (f"; its ground meets {', '.join(t['meets'])}" if t["meets"] else "")
              + f"; {', '.join(big) or 'nothing special'}")


def near_each_other(way, t, u):
    line = lambda t: np.concatenate([way.at(np.arange(a, a + length(way, a, b), 20.0)) for a, b in t["road"]])
    return bool(cKDTree(line(t)).query(line(u))[0].min() < 2 * way.land)


# --- whose ground ----------------------------------------------------------------------------------------------------
class Owner:
    """Which tile a place belongs to: that of the nearest metre of the road. Every tile asks the same way, so no place has two owners and none is forgotten."""

    def __init__(self, way):
        self.way, self.names = way, [t["id"] for t in way.tiles()]
        self.s = np.arange(0, way.long, 1.0) + 0.5
        self.tree, self.part = cKDTree(way.at(self.s)), np.full(len(self.s), -1)
        for k, t in enumerate(way.tiles()):
            self.part[inside(way, self.s, t["road"])] = k

    def of(self, p):
        """Number of the tile for each place, -1 beyond the land that anybody makes."""
        d, i = self.tree.query(np.asarray(p, float), distance_upper_bound=self.way.land)
        return np.where(np.isfinite(d), self.part[np.minimum(i, len(self.part) - 1)], -1)


# --- all along the road, once ----------------------------------------------------------------------------------------
def gather(way):
    from raster import get
    from sources import OVERPASS
    import urllib.parse

    def ask(words):
        data = get(OVERPASS, urllib.parse.urlencode({"data": f"[out:json][timeout:120];{words}"}).encode(), wait=140, tries=2, who="the open map's server")
        if not data.lstrip().startswith(b"{"):
            raise SystemExit("the map's server is busy")
        return data

    here = way.map_squares()
    print(f"open map: {len(here)} squares of {squares.MAP_SIDE / 1000:.0f} km along the road")
    squares.open_map(here, way.store / "map", lambda e, n: way.degrees(np.array(e), np.array(n)), ask)
    if "heights" in way.about:
        files = load_squares(way, "heights", way.points, way.land * 1.4143)
        print(f"heights: {len(files)} squares are here")


def load_squares(way, what, line, reach):
    """The survey's files for a line's surroundings, loaded if they are not here yet."""
    a = way.about[what]
    side = float(a.get("side_m", 1000))
    want = squares.touched(np.asarray(line) + way.zero, reach, side)
    out = []
    for k, q in enumerate(want):
        url = squares.address(a["squares"], q, side)
        file = way.store / what / url.rsplit("/", 1)[-1]
        if not file.is_file():
            print(f"{what}: {k + 1} of {len(want)}: {file.name}", flush=True)
        out.append(squares.load(url, file))
    return out


# --- who works at what -----------------------------------------------------------------------------------------------
def board(way, tile=None, who=None, what="take", say=""):
    """One file a tile. It is made in one stroke or not at all, so of two who want the same tile at the same moment only one gets it."""
    folder = way.folder / "board"
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now().astimezone().isoformat(timespec="minutes")
    if tile:
        way.tile(tile)
        file = folder / f"{tile}.json"
        has = json.loads(file.read_text()) if file.is_file() else None
        if not who:
            raise SystemExit(f"{what}: say who: --who NAME")
        if what == "take":
            try:
                with open(file, "x") as f:
                    f.write(json.dumps({"who": who, "since": now, "done": None, "say": say}))
            except FileExistsError:
                raise SystemExit(f"{tile} is {'finished' if has and has.get('done') else 'taken'}: {has['who']} since {has['since']}. Take another one, or let them `leave` it")
        elif has is None or has["who"] != who:
            raise SystemExit(f"{tile} is not {who}'s: " + (f"{has['who']} has it since {has['since']}" if has else "nobody has it"))
        elif what == "leave":
            file.unlink()
        else:
            part = file.with_suffix(".part")
            part.write_text(json.dumps(has | {"done": now, "say": say or has.get("say", "")}))
            part.replace(file)
    for t in way.tiles():
        f = folder / f"{t['id']}.json"
        b = json.loads(f.read_text()) if f.is_file() else None
        print(f"  {t['id']}  {t['long_m']:5d} m  " + ("free" if b is None else f"{'done ' + b['done'] if b['done'] else 'taken ' + b['since']} by {b['who']}" + (f": {b['say']}" if b["say"] else "")))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["gather", "split", "seams", "look", "map", "fetch", "road", "along", "crossings", "desk", "like", "stock", "models", "blend", "whole", "photos", "beside", "board", "take", "leave", "done", "check"])
    a.add_argument("way")
    a.add_argument("tile", nargs="?")
    a.add_argument("--who", help="take, leave, done: the name of the one who works at it")
    a.add_argument("--say", default="", help="take, done: a word about it, for the board")
    a.add_argument("--only", help="seams, models, whole: only these, with commas between them")
    a.add_argument("--ask", help="photos: words to look for, with ; between them")
    a.add_argument("--at", help="beside: numbers of photographs, each with :degrees to the right of ahead and :degrees up if wanted; like: METRE,RIGHT")
    a.add_argument("--file", help="beside: another Blender file than the tile's own")
    a.add_argument("--long", type=float, default=750, help="desk: metres of road for one reader")
    a.add_argument("--take", action="store_true", help="desk: bring the readers' files home, beside the recipe")
    a.add_argument("--stretch", type=int, default=1, help="like, stock: which of the tile's roads")
    a.add_argument("--wide", type=float, default=0.8, help="like: how large the thing is, metres")
    a.add_argument("--from", dest="start", type=float, help="look, like, stock: metre of the road")
    a.add_argument("--to", type=float)
    a.add_argument("--work", default=os.environ.get("CIRCUIT_WORK", "~/.cache/circuit-work"))
    a = a.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    way = Way(a.way, a.work)
    if a.what in ("fetch", "road", "along", "crossings", "desk", "like", "stock", "blend", "photos", "beside", "take", "leave", "done") and not a.tile:
        raise SystemExit(f"{a.what} wants a tile")
    if a.what == "gather":
        gather(way)
    elif a.what == "split":
        split(way)
    elif a.what == "board":
        board(way)
    elif a.what in ("take", "leave", "done"):
        board(way, a.tile, a.who, a.what, a.say)
    elif a.what == "seams":
        import seam
        seam.measure(way, a.only.split(",") if a.only else None)
    elif a.what == "look":
        if a.start is None or a.to is None or not 0 < a.to - a.start <= 2000:
            raise SystemExit("look wants --from and --to, at most 2000 m apart")
        import seam
        seam.look(way, a.start, a.to)
    elif a.what == "map":
        import tilemap
        tilemap.draw(way)
    elif a.what == "fetch":
        import tile
        tile.fetch(way, a.tile)
    elif a.what == "road":
        import follow
        follow.make(way, a.tile)
    elif a.what == "along":
        import along
        along.pictures(way, a.tile)
    elif a.what == "crossings":
        import crossings
        crossings.make(way, a.tile)
    elif a.what == "desk":
        import desk
        desk.take(way, a.tile) if a.take else desk.lay(way, a.tile, a.long)
    elif a.what == "like":
        import alike
        import along
        road = along.Road(way, a.tile)
        k, at = a.stretch - 1, [float(v) for v in a.at.split(",")]
        ends = road.parts[k]["from"], road.parts[k]["to"]
        alike.like(road, k, *(float(road.metre(k, v)) if v is not None else e for v, e in zip((a.start, a.to), ends)), (float(road.metre(k, at[0])), at[1]), a.wide, picture=a.file)
    elif a.what == "models":
        from models import run
        files = sorted((way.file.parent / f"{way.id}.models").glob("*.py"))
        files = [f for f in files if not a.only or f.stem in a.only.split(",")] or sys.exit(f"{way.id}.models beside the recipe has no such model file: references/photos.md, \"Model it\"")
        run("own", files, way.folder / ("models.blend" if not a.only else "models_try.blend"), way.folder / "models", None)
    elif a.what == "stock":
        import stock
        stock.make(way, a.tile, (a.stretch - 1, a.start, a.to) if a.start is not None and a.to is not None else None)
    elif a.what == "blend":
        import lay
        lay.make(way, a.tile)
    elif a.what == "whole":
        import lay
        lay.whole(way, a.only.split(",") if a.only else None)
    elif a.what == "photos":
        import street
        street.fetch(way, a.tile, a.ask)
    elif a.what == "beside":
        import street
        street.compare(way, a.tile, [v for v in (a.at or "").split(",") if v], a.file)
    else:
        import tile
        return 0 if tile.check(way, a.tile) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("stopped")
