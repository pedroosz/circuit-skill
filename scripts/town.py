"""The neighbourhood out of OpenStreetMap: houses, streets, water, woods, into a file of its own (`town.ron`), because that map
has a licence of its own (ODbL). Names, addresses and every other word of it are thrown away."""

import json

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

import beside
import limits
from ground import Grid
from road import even
from sources import Place, is_pit, overpass

SOURCE = ("Neighbourhood (town.ron): houses, streets, water and woods, (c) OpenStreetMap contributors, openstreetmap.org/copyright", "ODbL 1.0")
WIDE = {"motorway": 12, "trunk": 11, "primary": 10, "secondary": 9, "tertiary": 8, "unclassified": 6, "residential": 6.5, "living_street": 5, "service": 4, "track": 3,
        "motorway_link": 6, "trunk_link": 6, "primary_link": 6, "secondary_link": 6, "tertiary_link": 6, "road": 6, "raceway": 9, "pedestrian": 5}
LOOSE = {"gravel": "Gravel", "fine_gravel": "Gravel", "pebblestone": "Gravel", "compacted": "Gravel", "unpaved": "RedEarth", "ground": "RedEarth", "dirt": "RedEarth", "earth": "RedEarth",
         "mud": "RedEarth", "sand": "RedEarth", "grass": "RedEarth", "concrete": "Concrete", "concrete:plates": "Concrete", "paving_stones": "Concrete", "sett": "Concrete"}
MOST = limits.MOST["town"]


def gather(recipe, folder, place, lap):
    """What the open map knows round about the lap, for `fetch`: so that everything lies here before anything is built. It is kept as long as the place is the same."""
    reach = min(recipe.get("town_m", 700), recipe.get("land_m", 700))
    if reach <= 0:
        return
    box = [round(float(v)) for v in np.r_[lap.min(0) - reach - 20, lap.max(0) + reach + 20]]
    note = folder / "town.box.json"
    if note.is_file() and json.loads(note.read_text()) != box:
        (folder / "town.json").unlink(missing_ok=True)
    try:
        got = ask(place, folder, box)
    except SystemExit as e:
        print(f"neighbourhood: {e}. Run 'fetch' again later, the rest stays here")
        return
    note.write_text(json.dumps(box))
    print(f"neighbourhood: {sum('building' in e.get('tags', {}) for e in got)} houses, {sum('highway' in e.get('tags', {}) for e in got)} streets and paths")


def ask(place, folder, box):
    file = folder / "town.json"
    if not file.exists():
        lon, lat = place.to_degrees.transform([box[0], box[2]], [box[1], box[3]])
        b = f"({lat[0]:.5f},{lon[0]:.5f},{lat[1]:.5f},{lon[1]:.5f})"
        print("asking OpenStreetMap for the neighbourhood")
        file.write_bytes(overpass(
            f'(way[building]{b};way[highway]{b};way[railway]{b};way[waterway]{b};way[amenity=parking]{b};node[natural=tree]{b};);out tags geom({lat[0]:.5f},{lon[0]:.5f},{lat[1]:.5f},{lon[1]:.5f});'
            # Lakes and woods as a whole: what the server cuts off at the box is no ring any more. `cut_off` does that here.
            f'(way[natural~"^(water|wood)$"]{b};way[landuse~"^(forest|basin|reservoir)$"]{b};);out tags geom;'
            f'(relation[natural~"^(water|wood)$"]{b};relation[landuse=forest]{b};);out body geom;'))
    return json.loads(file.read_text())["elements"]


def rings(e):
    """The outer lines of a way or a relation, as [(lat, lon), ...]; what the map cut off at the box ends there."""
    if e["type"] == "way":
        return [[(p["lat"], p["lon"]) for p in e.get("geometry", []) if p]]
    parts = [[(p["lat"], p["lon"]) for p in m.get("geometry", []) if p] for m in e.get("members", []) if m.get("role") in ("outer", "") and m.get("geometry")]
    parts, out = [p for p in parts if len(p) > 1], []
    while parts:
        line = parts.pop()
        while line[0] != line[-1]:
            k = next((k for k, p in enumerate(parts) if line[-1] in (p[0], p[-1])), None)
            if k is None:
                break
            p = parts.pop(k)
            line += p[1:] if p[0] == line[-1] else p[-2::-1]
        out.append(line)
    return out


def cut_off(q, box):
    """What of an outline lies inside the box (west, south, east, north); along the box's own edge it is closed again."""
    for k, limit, sign in ((0, box[0], 1), (1, box[1], 1), (0, box[2], -1), (1, box[3], -1)):
        out = []
        for a, b in zip(q, np.roll(q, -1, 0)):
            inside = [(p[k] - limit) * sign >= 0 for p in (a, b)]
            if inside[0]:
                out.append(a)
            if inside[0] != inside[1]:
                out.append(a + (b - a) * (limit - a[k]) / (b[k] - a[k]))
        q = np.array(out).reshape(-1, 2)
        if len(q) < 3:
            return q[:0]
    return q


class Walls:
    """The circuit's walls and fences, for keeping the streets behind them: the open map draws a service road some metres
    beside its place, and then it runs through the wall it lies behind."""

    def __init__(self, lines, road):
        at, out = [], []
        for q in lines:
            q = np.asarray(q, float)
            q = q[np.r_[True, np.hypot(*np.diff(q, axis=0).T) > 0.01]]
            if len(q) < 2:
                continue
            q = even(q, 1.0, False)
            along = np.gradient(q, axis=0)
            across = np.stack([along[:, 1], -along[:, 0]], 1) / np.hypot(*along.T)[:, None]
            # Away from the road.
            i = road.tree.query(q)[1]
            across *= np.where(((q - road.c[i]) * across).sum(1) < 0, -1, 1)[:, None]
            at.append(q)
            out.append(across)
        self.at, self.out = (np.concatenate(v) if v else np.zeros((0, 2)) for v in (at, out))
        self.tree = cKDTree(self.at) if len(self.at) else None

    def behind(self, q, wide):
        """The street's line, moved out where it runs along a wall and touches it. One that crosses a wall stays: there is a gate."""
        if self.tree is None:
            return q
        need, p, moved = wide / 2 + 0.6, even(q, 2.0, False), False
        for _ in range(4):
            along = np.gradient(p, axis=0)
            along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
            d, i = self.tree.query(p)
            off = p - self.at[i]
            over = (off * self.out[i]).sum(1)
            touch = (d < need) & (np.abs((along * self.out[i]).sum(1)) < 0.5) & (d - np.abs(over) < 1)
            if not touch.any():
                break
            moved = True
            push = np.where(touch, need + 0.1 - over, 0)
            k = nd.maximum_filter1d(push, 31)
            way = nd.gaussian_filter1d(np.where(touch, push, 0)[:, None] * self.out[i], 14, axis=0)
            way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
            # Its two ends stay where they are, so that it still meets the street it comes from.
            n, on = np.arange(len(p)), np.flatnonzero(touch)
            t = np.clip(np.minimum(n / max(on[0], 1e-9), (n[-1] - n) / max(n[-1] - on[-1], 1e-9)), 0, 1)
            t[on] = 1
            p = p + way * (nd.gaussian_filter1d(k, 9) * t * t * (3 - 2 * t))[:, None]
        return beside.thin_out(p, 0.3) if moved else q


def metres(tag):
    """'12', '12.5 m' or '40 ft' to metres, None if it is neither."""
    try:
        t = str(tag).lower().replace(",", ".").strip()
        return float(t[:-2]) * 0.3048 if t.endswith("ft") else float(t.removesuffix("m"))
    except ValueError:
        return None


def height_of(tags, size):
    """Height by the map: written, or by storeys, else a sensible low house."""
    h = metres(tags.get("height", ""))
    if h is None or not 2 <= h <= 300:
        n = metres(tags.get("building:levels", ""))
        h = 3.0 * n + 0.8 if n and 0 < n < 90 else None
    if h is None:
        kind = tags.get("building", "")
        h = 2.8 if kind in ("garage", "garages", "shed", "hut", "carport", "kiosk") or size < 30 else 7.0 if kind in ("industrial", "warehouse", "retail", "hangar", "church") or size > 700 else 4.2 if size < 90 else 6.0
    return h


def box_of(recipe, road):
    """How far round the lap the neighbourhood goes, and its box."""
    reach = min(recipe.get("town_m", 700), recipe.get("land_m", 700))
    return reach, np.r_[road.c.min(0) - reach, road.c.max(0) + reach]


def yards(recipe, folder, trace, road):
    """The car parks of the neighbourhood: [(outline, what they are made of), ...], the nearest first."""
    if recipe.get("town_m", 700) <= 0:
        return []
    place, (reach, box), out = Place(recipe["where"], recipe.get("metres")), box_of(recipe, road), []
    shift, wrong = np.asarray(trace["shift"], float), np.array(recipe.get("town_not_at", []), float).reshape(-1, 2)
    for e in ask(place, folder, box):
        t = e.get("tags", {})
        if t.get("amenity") != "parking" or "building" in t or "highway" in t or t.get("parking") in ("underground", "multi-storey", "rooftop"):
            continue
        for ring in rings(e):
            if len(ring) < 4 or ring[0] != ring[-1] and e["type"] != "relation":
                continue
            q = ground_of(place.line(ring) + shift, ring[0] == ring[-1], box)
            if len(q) > 2 and (far := float(road.place(np.r_[q, q.mean(0)[None]])[2].min())) <= reach and not beside.inside(q, wrong).any():
                out.append((far, len(out), q, LOOSE.get(t.get("surface", ""), "Asphalt")))
    return [v[2:] for v in sorted(out, key=lambda v: v[:2])[: MOST["yards"]]]


def ground_of(q, closed, box):
    """An outline of the map as a circuit's file takes it: within the box, and without points that nobody would miss."""
    q = cut_off(q[:-1] if closed else q, box)
    off = 0.8
    q = beside.thin_out(q, off, True) if len(q) else q
    while len(q) > 2000:
        off *= 1.5
        q = beside.thin_out(q, off, True)
    return q


def town(recipe, folder, trace, road, low, number, points, text, yards=()):
    """Writes nothing itself: gives the text of town.ron, or None if the map has nothing here; and what there is, in words. `yards`: as the function of that name gives them."""
    place = Place(recipe["where"], recipe.get("metres"))
    reach, box = box_of(recipe, road)
    f = np.load(folder / "bare.npz")
    grid = Grid(f["box"], float(f["cell"]))
    bare, roofs = f["bare"], f["roofs"]
    seen = nd.maximum_filter((roofs > 0).astype("u1"), 3) if roofs.size else None
    shift = np.asarray(trace["shift"], float)
    lists = {k: [] for k in ("buildings", "roads", "water", "woods", "trees", "yards")}
    measured = 0
    walls = Walls([w["points"] for w in trace["walls"]], road)
    earth = recipe.get("earth", "RedEarth")  # what bare ground looks like there
    # Where a person has drawn everything themselves the map's houses stay away; and single yards and fields that are wrong.
    # And where one drew a house of the circuit itself, the map's house of the same place would stand in it.
    drawn = [np.asarray(h["points"], float) for h in trace["houses"] if "height_m" in h] + trace.get("built_over", [])
    grounds = [np.asarray(a["points"], float) for a in trace["areas"] if len(a.get("points", [])) > 2]
    row = 0
    boxes, wrong = recipe.get("town_not_inside", []), np.array(recipe.get("town_not_at", []), float).reshape(-1, 2)

    def far_of(q):
        return float(road.place(np.r_[q, q.mean(0)[None]])[2].min())

    for e in ask(place, folder, box):
        t = e.get("tags", {})
        if e["type"] == "node":
            p = place.line([(e["lat"], e["lon"])])[0] + shift
            lists["trees"].append((far_of(p[None]), f"({number(p[0], 1)}, {number(p[1], 1)}, {number(np.clip(metres(t.get('height', '')) or 8, 2, 40), 1)})"))
            continue
        for ring in rings(e):
            if len(ring) < 2:
                continue
            closed = ring[0] == ring[-1] and len(ring) > 3
            q = place.line(ring) + shift
            if "building" in t:
                if not closed or t["building"] == "no" or t.get("location") == "underground":
                    continue
                q = beside.thin_out(q[:-1], 0.35, True)
                size = abs(beside.size_of(q))
                far = far_of(q)
                if size < 12 or far > reach or len(q) < 3:
                    continue
                e, n = q.mean(0)
                if any(b[0] < e < b[2] and b[1] < n < b[3] for b in boxes):
                    continue
                if any(beside.inside(h, np.r_[q, q.mean(0)[None]]).any() or beside.inside(q, np.r_[h, h.mean(0)[None]]).any() for h in drawn):
                    continue
                p = beside.spread(q)
                foot = float(np.median(grid.at(bare, np.r_[q, p] if len(p) else q)))
                h = height_of(t, size)
                if len(p) and seen is not None:
                    # The laser saw the roof itself: that is better than any number written down.
                    k = grid.pixel(p).round().astype(int)
                    v = roofs[np.clip(k[:, 1], 0, grid.h - 1), np.clip(k[:, 0], 0, grid.w - 1)]
                    if (v > 0).mean() > 0.4:
                        h = float(np.percentile(v[v > 0], 75)) + float(np.median(grid.at(bare, p))) - foot
                        measured += 1
                off = 0.5
                while len(q) > 60:
                    off *= 1.5
                    q = beside.thin_out(q, off, True)
                kind = t["building"]
                look = "stand" if kind in ("grandstand", "bleachers") or t.get("leisure") == "bleachers" else "tower" if h > 24 and size < 1500 else "house" if size < 260 and h < 13 and kind not in ("industrial", "warehouse", "garage", "garages", "roof") else "hall"
                # A long one on a slope has its bays step down; a stand's pieces find their own foot.
                bays = [q] if look == "stand" else beside.stepped(q, lambda v: grid.at(bare, v))
                row += 1
                for q in bays:
                    one_row = f", row: {row}" if len(bays) > 1 else ""
                    p = beside.spread(q)
                    foot = float(np.median(grid.at(bare, np.r_[q, p] if len(p) else q)))
                    lists["buildings"].append((far, len(q), f"(outline: {points(q)}, from_m: {number(foot - low, 1)}, to_m: {number(foot - low + max(h, 2.2), 1)}, look: {text(look)}{one_row})"))
            elif "highway" in t:
                wide = WIDE.get(t["highway"])
                if wide is None or len(q) < 2 or t.get("tunnel") == "yes" or t.get("bridge") == "yes" or (t["highway"] == "raceway" and (is_pit(t) or not beside_track(q, road))):
                    continue
                lanes = metres(t.get("lanes", ""))
                wide = metres(t.get("width", "")) or (3.2 * lanes if lanes else wide)
                surface = LOOSE.get(t.get("surface", ""), "RedEarth" if t["highway"] == "track" and "surface" not in t else "Asphalt")
                surface = earth if surface == "RedEarth" else surface
                for q in [v for u in off_the_lap(beside.thin_out(q, 0.3), road) for v in off_the_ground(u, grounds)]:
                    q = walls.behind(q, wide)
                    far = far_of(q)
                    if far < reach:
                        lists["roads"].append((far, float(np.hypot(*np.diff(q, axis=0).T).sum()), f"(points: {points(q)}, width_m: {number(np.clip(wide, 1.5, 40), 1)}, surface: {surface})"))
            elif closed or e["type"] == "relation":
                if t.get("amenity") == "parking":
                    continue
                q = ground_of(q, closed, box)
                if len(q) < 3 or far_of(q) > reach or beside.inside(q, wrong).any():
                    continue
                wood = t.get("natural") == "wood" or t.get("landuse") == "forest"
                lists["woods" if wood else "water"].append((far_of(q), t.get("leaf_type", "?"), points(q)))
    lists["yards"] = [(k, f"(outline: {points(q)}, surface: {earth if surface == 'RedEarth' else surface})") for k, (q, surface) in enumerate(yards)]
    if not any(lists.values()):
        return None, ""
    kept = {}
    for name, rows in lists.items():
        rows.sort(key=lambda r: r[0])
        rows = rows[: MOST[name]]
        if name in ("buildings", "roads"):
            total = np.cumsum([r[1] for r in rows]) if rows else np.zeros(0)
            rows = rows[: int((total <= MOST["corners" if name == "buildings" else "road_m"]).sum())]
        kept[name] = [r[-1] for r in rows]
        if name == "woods" and rows:
            leaves = "[" + ", ".join(text({"needleleaved": "needles", "broadleaved": "leaves", "mixed": "both"}.get(r[1], "?")) for r in rows) + "]"
    nl = ",\n    "
    said = "".join(f"\n{name}: [\n    {nl.join(rows)}\n]," for name, rows in kept.items() if rows)
    said += f"\nwood_leaves: {leaves}," if kept["woods"] else ""  # one for each wood
    if seen := trace.get("woods_seen"):
        said += "\nwoods_seen: [" + "".join(f"\n    (line: {points(q)}, trees: [{', '.join(text(k) for k in trees)}], tall_m: {number(tall, 1)})," for q, trees, tall in seen) + "\n],"
    about = ", ".join(f"{len(rows)} {name}" for name, rows in kept.items() if rows) + (f"; {measured} roofs measured by the laser" if measured else "")
    return f"""// The neighbourhood. This file is made from OpenStreetMap, (c) OpenStreetMap contributors, and stands under the ODbL 1.0
// (openstreetmap.org/copyright); the other files of this folder do not come from there.
(
sources: [(what: {text(SOURCE[0])}, licence: {text(SOURCE[1])})],{said}
)
""", about


def off_the_ground(q, grounds):
    """The parts of a street that do not run over ground that was read off the photo: there the photo shows better what it is."""
    p = even(q, 1.0, False)
    on = np.zeros(len(p), bool)
    for g in grounds:
        if (p.min(0) < g.max(0)).all() and (p.max(0) > g.min(0)).all():
            on |= beside.inside(g, p)
    if not on.any():
        return [q]
    cut = np.nonzero(on[1:] != on[:-1])[0] + 1
    return [beside.thin_out(p[a:b], 0.3) for a, b in zip(np.r_[0, cut], np.r_[cut, len(p)]) if not on[a] and b - a > 8]


def off_the_lap(q, road):
    """The parts of a street that are not the lap itself. A circuit on public roads is in the open map as streets: drawn again, a little beside
    the measured road, they would stick out of it. A side road ends a metre inside the lap's edge."""
    if road.place(q)[2].min() > 40:
        return [q]
    p = even(q, 1.0, False)
    i, _, off = road.place(p)
    along = np.gradient(p, axis=0)
    along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    same = np.abs((along * road.right[i]).sum(1)) < 0.5
    on = (off < -1) | (same & (off < 2))
    if not on.any():
        return [q]
    cut = np.nonzero(on[1:] != on[:-1])[0] + 1
    parts = [p[a:b] for a, b in zip(np.r_[0, cut], np.r_[cut, len(p)]) if not on[a]]
    return [beside.thin_out(v, 0.3) for v in parts if len(v) > 8]


def beside_track(q, road):
    """Is a race track of the map another one than the circuit itself? Then it is drawn like a street."""
    return float(np.median(road.place(q)[2])) > 12
