"""fetch: brings the laser points round a circuit into one file, and asks the map where the circuit is.

All that follows works on `points.npz`: metres east and north of the recipe's `where`, height as the survey has it."""

import concurrent.futures as cf
import io
import json
import re
import time
import urllib.parse
from pathlib import Path

import laspy
import numpy as np
import pyproj

from scipy.spatial import cKDTree

import ground
import raster
from limits import MOST, why_not
from ground import Grid
from raster import get
from shape import meetings, meets

OVERPASS = "https://overpass-api.de/api/interpreter"
MOST_POINTS = 60_000_000  # about 1.6 GB of memory


class Place:
    """A flat map in metres whose zero is `where`; north is up there. Any survey's own coordinates are turned into it. With `metres`,
    [coordinate system, east, north], it is that system's own map with its zero moved to there: for lists and pictures that exist in it already."""

    def __init__(self, where, metres=None):
        if metres:
            whole = pyproj.CRS.from_user_input(metres[0]).to_json_dict()
            moved = 0
            for p in whole.get("conversion", {}).get("parameters", []):
                for name, by in (("False easting", metres[1]), ("False northing", metres[2])):
                    if p["name"] == name and p.get("unit") == "metre":
                        p["value"] -= by
                        moved += 1
            if moved != 2:
                raise SystemExit(f"metres: {metres[0]} is no flat map in metres with a zero that can be moved")
            for key in ("id", "bbox", "area", "scope", "usages"):
                whole.pop(key, None)
            whole["conversion"].pop("id", None)
            self.crs = pyproj.CRS.from_json_dict(whole | {"name": "round the circuit"})
        else:
            self.crs = pyproj.CRS.from_proj4(f"+proj=tmerc +lat_0={where[0]} +lon_0={where[1]} +k=1 +ellps=GRS80 +units=m")
        self.from_degrees = pyproj.Transformer.from_crs(4326, self.crs, always_xy=True)
        self.to_degrees = pyproj.Transformer.from_crs(self.crs, 4326, always_xy=True)

    def line(self, degrees):
        """[(lat, lon), ...] to metres."""
        d = np.asarray(degrees, float).reshape(-1, 2)
        return np.stack(self.from_degrees.transform(d[:, 1], d[:, 0]), 1)


def level_unit(crs):
    """Metres in one unit of height (US surveys often count in feet)."""
    axes = crs.axis_info
    up = next((a for a in axes if a.direction == "up"), None)
    return up.unit_conversion_factor if up else 1.0


def pick(las, turn, unit, box):
    """The wanted columns of some laser points, only those inside `box` (west, south, east, north)."""
    x, y = np.asarray(las.x), np.asarray(las.y)
    if turn:
        x, y = turn.transform(x, y)
    ok = (x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])
    has = set(las.point_format.dimension_names)

    def field(name, kind):
        return np.asarray(las[name])[ok].astype(kind) if name in has else np.zeros(ok.sum(), kind)

    out = {
        "x": x[ok].astype("f4"),
        "y": y[ok].astype("f4"),
        "z": (np.asarray(las.z)[ok] * unit).astype("f4"),
        "light": field("intensity", "u2"),
        "kind": field("classification", "u1"),
        "strip": field("point_source_id", "u2"),
        "second": field("gps_time", "f8").astype("i8"),
        "last": (field("return_number", "u1") >= field("number_of_returns", "u1")).astype("u1"),
    }
    for a, b in (("r", "red"), ("g", "green"), ("b", "blue")):
        out[a] = field(b, "u2")
    return out


def height_unit(crs, unit_m, name):
    """Metres in one unit of height of laser points: as the recipe says, or their coordinate system. One that says nothing of heights but lies in feet mostly has them in feet too."""
    if unit_m:
        return float(unit_m)
    flat = crs.sub_crs_list[0] if crs.is_compound else crs
    if not any(a.direction == "up" for a in crs.axis_info) and 0.2 < (foot := flat.axis_info[0].unit_conversion_factor) < 0.4 and not flat.is_geographic:
        print(f"{name}: its places are in feet, and of its heights it says nothing: they are taken as metres. If they are in feet too, write unit_m = {foot:.7g} under [laser]")
    return level_unit(crs)


def from_tiles(url, place, box, near, close_m, unit_m=None):
    """An Entwine set (a folder with ept.json, as many public surveys have it): only the tiles that are needed."""
    base = url.rsplit("/", 1)[0] + "/"
    ept = json.loads(get(url))
    srs = ept["srs"]
    crs = pyproj.CRS.from_wkt(srs["wkt"]) if srs.get("wkt") else pyproj.CRS.from_authority(srs["authority"], srs["horizontal"])
    flat = crs.sub_crs_list[0] if crs.is_compound else crs
    turn = pyproj.Transformer.from_crs(flat, place.crs, always_xy=True)
    back = pyproj.Transformer.from_crs(place.crs, flat, always_xy=True)
    print("survey:", flat.name, f"{ept['points'] / 1e9:.1f} thousand million points in all")
    b = ept["bounds"]
    side = b[3] - b[0]
    corners = [back.transform(x, y) for x in np.linspace(box[0], box[2], 5) for y in np.linspace(box[1], box[3], 5)]
    lo, hi = np.min(corners, 0), np.max(corners, 0)
    road = np.stack(back.transform(near[:, 0], near[:, 1]), 1)
    # A web map's metre is longer than a real one, the more so far from the equator.
    stretch = np.hypot(*(np.array(back.transform(100.0, 0.0)) - back.transform(0.0, 0.0))) / 100

    def wanted(key):
        d, x, y, _ = key
        s = side / 2**d
        c = np.array([b[0] + x * s, b[1] + y * s])
        if (c > hi).any() or (c + s < lo).any():
            return False
        if s / ept["span"] / stretch > 0.9:  # coarse layers: for the land all round
            return True
        return (np.hypot(*(np.clip(road, c, c + s) - road).T) < close_m * stretch).any()

    found = {}

    def walk(name):
        more = []
        for q, n in json.loads(get(f"{base}ept-hierarchy/{name}.json")).items():
            if wanted(tuple(map(int, q.split("-")))):
                if n == -1:
                    more.append(q)
                elif n > 0:
                    found[q] = n
        return more

    todo, seen = ["0-0-0-0"], set()
    with cf.ThreadPoolExecutor(16) as pool:
        while todo:
            seen |= set(todo)
            todo = [q for m in pool.map(walk, todo) for q in m if q not in seen]
        total = sum(found.values())
        print(f"{len(found)} tiles, {total / 1e6:.1f} million points")
        if total > 2 * MOST_POINTS:
            raise SystemExit("too many points: make close_m or land_m in the recipe smaller")
        unit = height_unit(crs, unit_m, "survey")
        load = lambda q: pick(laspy.read(io.BytesIO(get(f"{base}ept-data/{q}.laz"))), turn, unit, box)
        return list(pool.map(load, found))


def from_files(folder, place, box, near, close_m, crs=None, unit_m=None):
    """Plain .laz or .las files in a folder: what the surveys of France, England or the United States hand out."""
    if not Path(folder).expanduser().is_dir():
        raise SystemExit(f"laser: there is no folder {folder}")
    files = sorted(p for p in Path(folder).expanduser().iterdir() if p.suffix.lower() in (".laz", ".las"))
    if not files:
        raise SystemExit(f"no .laz or .las file in {folder}")
    out = []
    for f in files:
        with laspy.open(f) as r:
            own = pyproj.CRS.from_user_input(crs) if crs else r.header.parse_crs()
            if own is None:
                raise SystemExit(f"{f.name} does not say its coordinate system: write it into the recipe, for example crs = \"EPSG:2154\"")
            flat = own.sub_crs_list[0] if own.is_compound else own
            turn = pyproj.Transformer.from_crs(flat, place.crs, always_xy=True)
            unit = height_unit(own, unit_m, f.name)
            h = r.header
            xs, ys = turn.transform([h.mins[0], h.maxs[0], h.mins[0], h.maxs[0]], [h.mins[1], h.mins[1], h.maxs[1], h.maxs[1]])
            if min(xs) > box[2] or max(xs) < box[0] or min(ys) > box[3] or max(ys) < box[1]:
                print(f"{f.name}: not near the circuit")
                continue
            before = sum(len(p["x"]) for p in out)
            for part in r.chunk_iterator(2_000_000):
                out.append(thin(pick(part, turn, unit, box), near, close_m))
            print(f"{f.name}: {flat.name}, {h.point_count / 1e6:.1f} million points, {(sum(len(p['x']) for p in out) - before) / 1e6:.1f} taken")
            if sum(len(p["x"]) for p in out) > 2 * MOST_POINTS:
                raise SystemExit("too many points: make close_m or land_m in the recipe smaller")
    return out


def thin(p, near, close_m):
    """Far from the road one point a square metre is plenty."""
    xy = np.stack([p["x"], p["y"]], 1)
    far = cKDTree(near).query(xy, distance_upper_bound=close_m, workers=2)[0] == np.inf
    key = np.floor(xy[far]).astype("i8")
    first = np.unique(key[:, 0] * 1_000_003 + key[:, 1], return_index=True)[1]
    keep = ~far
    keep[np.nonzero(far)[0][first]] = True
    return {k: v[keep] for k, v in p.items()}


def ask_map(recipe, place, folder):
    """OpenStreetMap: the roads marked as race track. Only to find the circuit and to choose the lap."""
    file = folder / "race.json"
    if not file.exists():
        file.write_bytes(overpass(f"way(around:{recipe.get('radius_m', 3000)},{recipe['where'][0]},{recipe['where'][1]})[highway=raceway];out tags geom;"))
    ways = []
    for w in json.loads(file.read_text())["elements"]:
        t = w.get("tags", {})
        if t.get("highway") == "raceway" and len(w.get("geometry", [])) > 1 and t.get("sport") not in NOT_CARS:
            ways.append(([(p["lat"], p["lon"]) for p in w["geometry"]], t))
    return ways


def on_two_levels(ways, place, lap, near=6.0):
    """Does the open map say, at every place where this lap comes back to itself, that one of the two pieces is on a bridge, in a tunnel or in another layer?"""
    fine = np.stack([np.interp(np.arange(0, length(lap)), np.r_[0, np.cumsum(np.hypot(*np.diff(lap, axis=0).T))], lap[:, k]) for k in (0, 1)], 1)
    layers = [(place.line(g), str(t.get("layer", 1 if t.get("bridge", "no") != "no" else -1 if t.get("tunnel", "no") != "no" else 0))) for g, t in ways]
    return all(len({level for q, level in layers if aside(fine[i], q) < near}) > 1 for i, *_ in meetings(fine))


NOT_CARS = {"bmx", "cycling", "horse_racing", "running", "drag_racing", "dog_racing", "motocross", "equestrian", "athletics", "rc_car", "toy", "model_aerodrome"}


def overpass(ask):
    data = get(OVERPASS, urllib.parse.urlencode({"data": f"[out:json][timeout:90];{ask}"}).encode(), wait=100, who="the open map's server")
    if not data.lstrip().startswith(b"{"):
        raise SystemExit("the map (OpenStreetMap, overpass-api.de) is busy: try again in a minute")
    return data


def is_pit(tags):
    said = " ".join(tags.get(k, "") for k in ("name", "service", "raceway", "description")).lower()
    return bool(re.search(r"\bpit(s|lane|s?[ -_]?lane)?\b|boxengasse|calle de boxes|voie des stands|corsia box|pitstraat", said))


def is_kart(tags):
    return "kart" in tags.get("sport", "") or "kart" in tags.get("name", "").lower()


MOST_LAPS = 12  # so many of each track are listed, the longest


def closed_ways(edges):
    """Every closed way round through `edges` (point to the points one can go on to) that passes no point twice."""
    edges = {a: set(to) for a, to in edges.items()}
    back = {}
    for a, to in edges.items():
        for b in to:
            back.setdefault(b, set()).add(a)
    # Dead ends lead nowhere; of what is left only the forks matter.
    todo = list(set(edges) | set(back))
    while todo:
        p = todo.pop()
        around = edges.get(p, set()) | back.get(p, set())
        if around and (not edges.get(p) or not back.get(p) or len(around) == 1):
            for q in edges.pop(p, ()):
                back[q].discard(p)
            for q in back.pop(p, ()):
                edges[q].discard(p)
            todo += around
    edges = {a: to for a, to in edges.items() if to}
    if not edges:
        return []
    forks = {p for p in edges if len(edges[p] | back[p]) > 2}
    # A plain round has no fork: any point will do.
    left, todo = set(edges), list(forks)
    while left:
        while todo:
            p = todo.pop()
            if p in left:
                left.discard(p)
                todo += edges[p] | back[p]
        if left:
            todo = [min(left)]
            forks |= set(todo)

    def on(a, b):
        """From a fork over b to the next fork."""
        line = [a, b]
        while line[-1] not in forks:
            to = edges[line[-1]] - {line[-2]}
            if not to:
                return None
            line.append(min(to))
        return tuple(line)

    roads = {a: [r for b in sorted(edges[a]) if (r := on(a, b))] for a in forks}
    found, steps = [], 0
    # All rounds in which `first` is the first of the forks, then all without it: each round comes once.
    order = {p: k for k, p in enumerate(sorted(forks))}
    for first in order:
        stack = [(first, (), frozenset())]
        while stack and steps < 200_000 and len(found) < 2000:
            steps += 1
            at, path, seen = stack.pop()
            for r in roads[at]:
                to, name = r[-1], frozenset(r)
                if name in seen or order[to] < order[first]:
                    continue
                if to == first:
                    found.append([p for q in path + (r,) for p in q[:-1]] + [first])
                elif to not in seen:
                    stack.append((to, path + (r,), seen | {to, name}))
    return [l for l in found if len(l) > 3]


def laps(ways, place, kart=False):
    """The laps of every track in reach that is not joined to another one: [[lap in metres, longest first], ...]. They go in
    the direction the map gives, else in the drawn one, else either."""
    edges, twice = {}, {}
    for g, t in ways:
        if is_pit(t) or is_kart(t) != kart:
            continue
        for a, b in zip(g[:-1], g[1:]):
            if a == b:
                continue
            edges.setdefault(a, set()).add(b)
            twice.setdefault(a, set()).add(b)
            twice.setdefault(b, set())
            if t.get("oneway") not in ("yes", "-1"):
                twice[b].add(a)
    joined = {a: set(to) for a, to in twice.items()}
    for a, to in twice.items():
        for b in to:
            joined[b].add(a)
    tracks, left = [], set(joined)
    while left:
        piece, todo = set(), [min(left)]
        while todo:
            p = todo.pop()
            if p not in piece:
                piece.add(p)
                todo += joined[p] - piece
        left -= piece
        rounds = lambda e: closed_ways({a: to for a, to in e.items() if a in piece})
        found = {frozenset(l): l for l in rounds(edges)}
        # Drawn in pieces that run against each other, a lap closes only if some are taken backwards. Each comes both ways
        # round: the way that more of it was drawn is taken.
        free, drawn = {}, lambda l: sum(b in edges.get(a, ()) for a, b in zip(l[:-1], l[1:]))
        for l in rounds(twice):
            if (k := frozenset(l)) not in free or drawn(l) > drawn(free[k]):
                free[k] = l
        long = lambda those: max((length(place.line(l)) for l in those.values()), default=0)
        if long(free) > 1.3 * long(found):
            found = {**free, **found}
        found = sorted((place.line(l) for l in found.values()), key=length, reverse=True)
        # Loops that are too short are only named if there is nothing else.
        if found:
            tracks.append(([l for l in found if length(l) >= MOST["lap_m"][0]] or found)[:MOST_LAPS])
    return tracks


def pit_ways(ways, lap, place):
    """The ways marked as pit lane that run beside this lap, in metres, the likeliest first. A circuit may have two, one for the big races and one for the small ones: the map's
    word for the second counts, then the length. Which it is, a person sees on the strips."""
    lanes = [(bool(re.search(r"support|second|old|former|club|paddock", t.get("name", "").lower())), place.line(g)) for g, t in ways if is_pit(t) and len(g) > 4]
    lanes = [(s, q) for s, q in lanes if np.median([aside(p, np.r_[lap, lap[:1]]) for p in q]) < 60]
    return [q for _, q in sorted(lanes, key=lambda v: (v[0], -length(v[1])))]


def pit_way(ways, lap, place):
    return next(iter(pit_ways(ways, lap, place)), None)


def length(line):
    return float(np.hypot(*np.diff(line, axis=0).T).sum())


def list_laps(recipe, place, folder):
    """All laps in metres and the number of the track each belongs to: first the track on which `start` lies, then the
    others, the one with the longest lap first; within a track the longest lap first."""
    ways = ask_map(recipe, place, folder)
    start = place.line([recipe["start"]])[0]
    tracks = laps(ways, place, recipe.get("kart", False))
    tracks.sort(key=lambda t: (min(aside(start, l) for l in t) > ON_ROAD, -length(t[0])))
    return ways, [begin_near(l, start) for t in tracks for l in t], [k for k, t in enumerate(tracks) for _ in t]


def begin_near(lap, p):
    """The closed line begun at its point nearest to `p`, so that a new order of the map's points changes nothing."""
    k = int(np.hypot(*(lap[:-1] - p).T).argmin())
    return np.r_[lap[k:-1], lap[: k + 1]]


ON_ROAD = 25.0  # so near to the map's line a place lies on the road, m


def aside(p, line):
    """How far a point lies from a line, m."""
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    return float(np.hypot(*(a + t[:, None] * d - p).T).min())


def say_lap(k, found, track, chosen, place, more=""):
    l, own = found[k], found[chosen]
    turn = "clockwise" if np.sum(l[:-1, 0] * l[1:, 1] - l[1:, 0] * l[:-1, 1]) < 0 else "anticlockwise"
    far = [q for q in l if aside(q, own) > 8]
    q = far[len(far) // 2] if far else l[len(l) // 2]
    where = "{:.5f},{:.5f}".format(*place.to_degrees.transform(*q)[::-1])
    where = "" if k == chosen else f", another track, at {where}" if track[k] != track[chosen] else f", goes another way near {where}" if far else ""
    print(f"  {k}: {length(l):.0f} m, {turn}{where}{more}")


def choose_lap(recipe, place, folder, say=True):
    """The rough middle line of the wanted lap and of the pit lane, metres."""
    if "rough_line" in recipe:
        lap = place.line(recipe["rough_line"])
        return np.r_[lap, lap[:1]], place.line(recipe["rough_pit"]) if "rough_pit" in recipe else None
    ways, found, track = list_laps(recipe, place, folder)
    if not found:
        raise SystemExit("the map has no closed lap of a race track here. Write rough_line = [[lat, lon], ...] into the recipe, a point about "
                         "every 50 m, more in bends, in the direction one drives; any map's coordinates will do")
    want = int(recipe.get("lap", 0))
    if not 0 <= want < len(found):
        raise SystemExit(f"the recipe wants lap {want}, but there are only laps 0 to {len(found) - 1}")
    lap = found[want]
    if say:
        print("laps in the open map:")
        for k in range(len(found)):
            say_lap(k, found, track, want, place, "  <- the recipe's" if k == want else "")
    if recipe.get("reverse"):
        lap = lap[::-1]
    pits = pit_ways(ways, lap, place)
    if say:
        for k, q in enumerate(pits):
            print(f"  pit lane {k}: {length(q):.0f} m, begins at " + "{:.5f},{:.5f}".format(*place.to_degrees.transform(*q[0])[::-1]) + ("  <- taken" if k == 0 else ""))
    return lap, next(iter(pits), None)


RUNGS = {
    1: "laser points with colour: road, kerbs, bank, heights, walls, trees and roofs are measured",
    2: "laser points and an aerial photo: road, kerbs, bank, heights, walls, trees and roofs are measured",
    3: "laser points without any picture: heights, bank, walls, trees and roofs are measured; edges only where asphalt ends; kerbs by hand",
    4: "an aerial photo and a height model of the ground: the road and where its kerbs lie are seen, {}; walls and roofs by hand",
    5: "a picture and only the world's coarse heights: the road is seen; hills rough; bank, kerbs, walls by hand",
    6: "only the open map and coarse heights: a rough start, nearly everything by hand",
}


def how_exact(rung, lines=(), how="measured"):
    """The step of the ladder in words. Heights read between contour lines (`contours.load`) are not measured on the road: then how true the map says it is."""
    if rung != 4 or not lines:
        return RUNGS[rung].format("heights and bank measured" if how == "measured" else "heights read between wide cells; bank by hand")
    true = sorted({t for *_, t in lines if t})
    word = f" true to {f'{true[0]:g} to ' if len(true) > 1 else ''}{true[-1]:g} m" if true else ""
    return f"road and places of kerbs seen in an aerial photo; heights read between contour lines{word}; bank, shape of kerbs, walls and roofs by hand"


def fetch(recipe, folder):
    place = Place(recipe["where"], recipe.get("metres"))
    lap, pit = choose_lap(recipe, place, folder)
    size = np.ptp(lap, axis=0).max()
    if no := why_not(length(lap), size):
        raise SystemExit(f"this lap is {length(lap):.0f} m long and {size:.0f} m across, {no}")
    fine = np.stack([np.interp(np.arange(0, length(lap)), np.r_[0, np.cumsum(np.hypot(*np.diff(lap, axis=0).T))], lap[:, k]) for k in (0, 1)], 1)
    if (at := meets(fine)) is not None:
        lon, lat = place.to_degrees.transform(*fine[at[0]])
        words = f"this lap crosses itself near {lat:.5f}, {lon:.5f}"
        if not MOST["levels"]:
            raise SystemExit(words + ": what this is made for has one height at each place, so a road cannot lie over itself or cross itself")
        print(f"  {words}. If one piece goes over the other, that is right: `trace` says at which metres, and [[bridge]] in the recipe which of them is on a bridge (references/levels.md). At one height it cannot be built")
    close, land = recipe.get("close_m", 90), recipe.get("land_m", 700)
    step = [a + (b - a) * t for a, b in zip(lap[:-1], lap[1:]) for t in np.arange(0, 1, 10 / max(10, np.hypot(*(b - a))))]
    near = np.array(step) if pit is None else np.r_[step, pit]
    box = np.r_[np.floor(lap.min(0) - land), np.ceil(lap.max(0) + land)]
    inner = np.r_[np.floor(lap.min(0)) - close - 5, np.ceil(lap.max(0)) + close + 5]
    laser, photo, heights = recipe.get("laser", {}), recipe.get("photo", {}), recipe.get("heights", {})
    # Laser points take the longest: they stay if nothing that chose them has changed. All else is made anew, and without
    # sources.json, which comes last, `trace` does not begin.
    stamp = {"laser": laser, "where": recipe["where"], "close": close, "box": box.tolist(), "line": sorted(near.round(1).tolist()), "files": files_of(laser)}
    kept = folder / "points.json"
    same = kept.is_file() and (folder / "points.npz").is_file() and json.loads(kept.read_text())["from"] == stamp
    # The photo stays too, if the same was asked for.
    want, note = {"photo": photo, "where": recipe["where"], "box": inner.tolist()}, folder / "photo.json"
    have = bool(photo) and "file" not in photo and note.is_file() and (folder / "photo.npz").is_file() and json.loads(note.read_text())["from"] == want
    # So do heights that were asked place by place: they take minutes, and the server has other visitors.
    asked = {"from": {"ask": heights.get("ask"), "cell": heights.get("cell_m"), "unit": heights.get("unit_m"), "where": recipe["where"], "close": close, "box": box.tolist(), "line": sorted(near.round(1).tolist())}}
    told = folder / "heights.json"
    known = bool(heights.get("ask")) and not laser and told.is_file() and (folder / "heights.npz").is_file() and json.loads(told.read_text())["from"] == asked["from"]
    for old in ("sources.json",) + (() if known else ("heights.npz", "heights.json")) + (() if have else ("photo.npz", "photo.json")) + (() if same else ("points.json", "points.npz")):
        (folder / old).unlink(missing_ok=True)
    said, colour, light = [], False, False

    if laser and same:
        colour, light = json.loads(kept.read_text())["colour"], True
        print(f"laser: the points are here from the last time (take {folder / 'points.npz'} away to load them again)")
    elif laser:
        t = time.time()
        if "tiles" in laser:
            parts = from_tiles(laser["tiles"], place, box, near, close, laser.get("unit_m"))
        else:
            where = laser.get("folder")
            if "files" in laser:
                where = folder / "laser"
                load_files(laser["files"], where)
            if not where:
                raise SystemExit("laser: the recipe must say tiles = \"..ept.json\", files = [urls] or folder = \"..\"")
            parts = from_files(where, place, box, near, close, laser.get("crs"), laser.get("unit_m"))
        p = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]} if parts else {}
        if p:
            p["kind"] = ground.by_name(p["kind"], laser.get("kinds"))
        reach = 0 if not p else np.mean(cKDTree(np.stack([p["x"], p["y"]], 1)).query(near, distance_upper_bound=3)[0] < np.inf)
        if reach < 0.9:
            raise SystemExit(f"only {100 * reach:.0f} % of the lap has laser points: another survey, or more files, are needed. Without a laser take the part "
                             "[laser] out of the recipe; a photo and the world's heights will do for a start")
        # Colours come as 8 or 16 bits.
        top = max(int(p[c].max()) for c in "rgb")
        for c in "rgb":
            p[c] = (p[c] >> 8 if top > 255 else p[c]).astype("u1")
        # One pass of the aeroplane is what was measured without a pause: the numbers in the files are not always that.
        second = p.pop("second")
        passes = np.unique(second)
        if len(passes) > 1:
            p["strip"] = np.cumsum(np.r_[False, np.diff(passes) > 20])[np.searchsorted(passes, second)].astype("u2")
        np.savez(folder / "points.npz", **p)
        n, colour, light = len(p["x"]), top > 0, True
        print(f"laser: {n / 1e6:.1f} million points in {time.time() - t:.0f} s, heights {p['z'].min():.0f} to {p['z'].max():.0f} m, "
              f"{len(np.unique(p['strip']))} passes of the aeroplane, colours: {'yes' if colour else 'no'}")
        print("  kinds of points:", dict(zip(*[v.tolist() for v in np.unique(p["kind"], return_counts=True)])))
        kept.write_text(json.dumps({"from": stamp, "colour": colour}))
        del p, parts

    cell = None
    if have:
        said += json.loads(note.read_text())["said"]
        print(f"photo: it is here from the last time (take {folder / 'photo.npz'} away to load it again)")
    elif photo:
        before = len(said)
        if "satellite" in photo:
            cell = raster.SATELLITES.get(photo["satellite"], {}).get("cell", 2.0)
        elif "aerial" in photo:
            cell = raster.AERIALS.get(photo["aerial"], {}).get("cell", 0.6)
        else:
            cell = float(photo.get("cell_m", 0.25))
        grid = Grid(inner, max(cell / (4 if "satellite" in photo else 2), 0.25) if "satellite" in photo or "aerial" in photo else max(cell, 0.25))
        try:
            if "satellite" in photo:
                rgb, scene, about = raster.satellite(photo["satellite"], photo.get("scene"), grid, place)
                print(f"photo: {scene}")
                said.append({"what": f"{about['what']}, scene {scene}", "licence": about["licence"]})
            elif "aerial" in photo:
                rgb, day, about = raster.aerial(photo, grid, place)
                print(f"photo: taken on {day}")
                said.append({"what": f"{about['what']}, {day}", "licence": about["licence"]})
            elif "wms" in photo:
                rgb = raster.map_server(photo, grid, place)
            elif "file" in photo:
                rgb = raster.photo_file(photo, grid, place)
            else:
                raise SystemExit("photo: the recipe must say file = .., wms = .. and layer = .., aerial = .. or satellite = ..")
        except SystemExit as e:
            raise SystemExit(f"{e}. Run 'fetch' again later" + (", the laser points stay here; or go on without a picture" if light else "; or do without a picture")
                             + ": take the part [photo] out of the recipe")
        np.savez_compressed(folder / "photo.npz", rgb=np.clip(rgb, 0, 255).astype("u1"), box=grid.box, step=grid.cell, cell=cell)
        note.write_text(json.dumps({"from": want, "said": said[before:]}))
        print(f"photo: {grid.w} x {grid.h} points of {grid.cell} m")

    how, lines = "rough", ()
    if known:
        how = ground.known(folder)
        print(f"heights: they are here from the last time (to ask for them again take {told} away, and asked.npz beside it if the server itself has newer ones)")
    elif not laser:
        files = heights.get("folder")
        if "ask" in heights:
            import asked as net
            t = time.time()
            server = net.Server(heights["ask"], place, folder / "asked.npz", float(heights.get("unit_m", 1.0)))
            grain = server.grain(near)
            if not np.isfinite(grain):
                raise SystemExit("heights: that server knows none at this lap: take [heights] out, or look for another one (references/data.md)")
            how = ground.how(grain)
            print(f"heights: the server's own cells are {'2 m wide or less' if how == 'measured' else 'any width, but it tells its heights in steps of 10 cm or more, as good as cells of 10 m' if server.stairs and grain == net.TOLD_ROUGHLY else f'about {grain:.0f} m wide'}" + {"measured": "", "drawn": ": a road's tilt, walls and level yards are not in them, so they count as drawn, not as measured",
                  "rough": ": nothing smaller than a hill is in them, they are no better than the world's own, which one has without [heights]"}[how])
            grid = Grid(box, float(heights.get("cell_m", ground.TILT if how == "measured" else 5.0)))
            z, many = net.land(server, grid, near, close, grain=grain)
            # Some places by lot that were not used: so far the land between the asked ones is from the truth.
            lot = np.random.default_rng(1)
            p = near[lot.integers(len(near), size=1000)] + lot.uniform(-30, 30, (1000, 2))
            off = np.abs(server.heights(p) - grid.at(z, p))
            none = np.mean(~np.isfinite(off))
            print(f"heights: {many} places known after {time.time() - t:.0f} s; at 1000 others within 30 m of the lap the land lies {100 * np.nanmedian(off):.0f} cm beside the server's at half of them, "
                  f"{100 * np.nanpercentile(off, 95):.0f} cm at 95 %" + (f"; {100 * none:.0f} % of them have no height there" if none > 0.005 else ""))
            how = max(how, ground.how(grid.cell), key=("measured", "drawn", "rough").index)
        elif "contours" in heights:
            import contours
            lines = contours.load(heights, place, box, folder)
            print(f"contours: {len(lines)} lines, {min(h for _, h, _ in lines):g} to {max(h for _, h, _ in lines):g} m")
            grid, z, _, _, off = contours.land(lines, box, float(heights.get("cell_m", 5.0)), float(heights.get("true_m", 0.3)))
            print(f"  the land through them misses them by {np.sqrt((off**2).mean()):.2f} m on the mean, most {np.abs(off).max():.1f} m")
            how = "drawn"
        elif files:
            if not Path(files).expanduser().is_dir():
                raise SystemExit(f"heights: there is no folder {files}")
            tiffs = [raster.Tiff(f) for f in sorted(Path(files).expanduser().iterdir()) if f.suffix.lower() in (".tif", ".tiff")]
            if not tiffs:
                raise SystemExit(f"heights: no .tif in {files}")
            grid, z, step_m, widest = one_land(tiffs, place, box, near, heights.get("crs"), float(heights.get("unit_m", 1.0)))
            how = ground.how(widest)
            print(f"heights: the files' cells are {step_m:.3g} m wide" + (f", but for a part of the lap only {widest:.3g} m, and that decides" if widest > 1.01 * step_m else "") + {"measured": "", "drawn": ": a road's tilt, walls and level yards are not in them, so they count as drawn, not as measured", "rough": ": nothing smaller than a hill is in them"}[how])
        else:
            grid = Grid(box, 10.0)
            z = raster.world_heights(grid, place)
            said.append(raster.WORLD)
        line = Grid.at(grid, np.isfinite(z).astype("f4"), near)
        if line.min() < 0.5:
            raise SystemExit(f"heights: {100 * np.mean(line < 0.5):.0f} % of the lap has none here: more files or another server are needed, or take [heights] out for the world's 30 m ones")
        np.savez_compressed(folder / "heights.npz", z=z, box=grid.box, cell=grid.cell, fine=how != "rough", how=how)
        print(f"heights: cells of {grid.cell:g} m, {np.nanmin(z):.0f} to {np.nanmax(z):.0f} m")
        if "ask" in heights:
            told.write_text(json.dumps(asked))

    seen = "satellite" not in photo and bool(photo)
    rung = (1 if colour else 2 if photo else 3) if light else (4 if seen and how != "rough" else 5 if photo else 6)
    np.savez(folder / "rough.npz", lap=lap, pit=np.zeros((0, 2)) if pit is None else pit)
    (folder / "sources.json").write_text(json.dumps({"rung": rung, "about": how_exact(rung, lines, how), "sources": said}))
    import town
    town.gather(recipe, folder, place, lap)
    print(f"what there is: {how_exact(rung, lines, how)}")


def one_land(tiffs, place, box, near, crs=None, unit_m=1.0):
    """One land out of several files of heights: where two of them know a place the finer one is right. -> its net, the heights, the finest cells, and the widest cells that
    anything of the lap `near` lies in: the ground is only as good as those."""
    tiffs = sorted(tiffs, key=lambda t: t.cell_m(place))
    step_m, widest = max(1.0, tiffs[0].cell_m(place)), 0.0
    grid = Grid(box, step_m)
    z = np.full((grid.h, grid.w), np.nan, "f4")
    for t in tiffs:
        one = t.onto(grid, place, crs)
        if one is not None:
            new = ~np.isfinite(z) & np.isfinite(one[..., 0])
            z = np.where(new, one[..., 0] * unit_m, z)
            if new.any() and (grid.at(new.astype("f4"), near) > 0.5).mean() > 0.01:
                widest = max(widest, t.cell_m(place))
    return grid, z, step_m, max(widest, step_m)


def files_of(laser):
    """What lies in the recipe's own folder of laser files, so that a new file is noticed."""
    if "tiles" in laser or "files" in laser or not laser.get("folder") or not Path(laser["folder"]).expanduser().is_dir():
        return []
    return sorted([f.name, f.stat().st_size, int(f.stat().st_mtime)] for f in Path(laser["folder"]).expanduser().iterdir())


def load_files(urls, where):
    where.mkdir(exist_ok=True)
    for u in urls:
        file = where / u.split("?")[0].rsplit("/", 1)[-1]
        if not file.exists():
            print(f"loading {file.name}")
            data = get(u)
            part = file.with_name(file.name + ".part")
            part.write_bytes(data)
            part.rename(file)
