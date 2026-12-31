"""check, for every circuit: is the ground that was written the ground that the source knows? It is asked where a wrong one is seen: on what is paved, and beside the
road. No number of this place or that stands here: how even, and how steep, paved ground may be the road itself says, and how close the land can come its squares do."""

import json
import math
import re

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import beside
import levels
import pieces
from blender import steps
from check import as_driven, crown_of, crown_shape, nodes_of
from ground import Grid, known
from ronfile import Named, parse

FEEL = 0.1  # metres: less than that beside the source nobody sees or feels
SPAN = 5.0  # metres: a piece twice as long is laid on the ground, and how far it bridges a hollow or rocks on a hump is measured
LEAST = 10  # square metres: a smaller place is not worth a word


def written(place):
    """The written land: heights above the sea at points of the map, as straight between its points as whoever draws it does it; its cell and one of its points."""
    s = (place / "map.map.ron").read_text()
    low = low_of(place)
    e, n, cell, wide, high, bottom, step = map(float, re.search(r"at: \(([-\d.]+), ([-\d.]+)\), cell_m: ([\d.]+), size: \((\d+), (\d+)\), low_m: ([-\d.]+), step_m: ([\d.]+)", s).groups())
    raw = np.frombuffer((place / "land.grid").read_bytes(), "<u2").reshape(int(high), int(wide))
    grid = np.where(raw == 65535, np.nan, raw * step + bottom + low)
    return lambda q: nd.map_coordinates(grid, [(q[:, 1] - n) / cell, (q[:, 0] - e) / cell], order=1, cval=np.nan), cell, np.array([e, n]), np.nan_to_num(grid, nan=float(np.nanmedian(grid)))


def shapes(place, line, right, metre):
    """(paved outlines: name, points, how it was drawn; what is built: points). A strip beside the road and a lane are outlines too, and so are the yards that the open map
    brought, as far as steps are looked for. `line`, `right`: the road at every metre and the way to its right; `metre`: of a node."""
    land = parse((place / "map.map.ron").read_text()).get("land") or {}
    points = lambda v: np.array(v[0] if isinstance(v, tuple) and len(v) == 1 and np.ndim(v[0]) == 2 else v, float)
    tag, paved = lambda v: v.tag if isinstance(v, Named) else str(v), []
    for a in land.get("areas") or []:
        if not tag(a["surface"]).startswith(("Asphalt", "Concrete")):
            continue
        kind, v = tag(a["shape"]), a["shape"].value
        if kind == "Outline":
            paved.append((a["id"], points(v), kind))
        elif kind == "Path":
            q = steps.spread(points(v["points"]), 2.0)
            paved.append((a["id"], np.r_[steps.beside(q, np.full(len(q), v["width"] / 2)), steps.beside(q, np.full(len(q), -v["width"] / 2))[::-1]], kind))
        elif kind == "Band":
            first, last = metre(float(v["from"])), metre(float(v["to"]))
            k = np.arange(int(first), int(last if last > first else last + len(line)) + 1) % len(line)
            side = 1 if tag(v["side"]) == "Right" else -1
            edge = lambda out: line[k, :2] + right[k] * side * (line[k, 3] + out)[:, None]
            if len(k) > 1:
                paved.append((a["id"], np.r_[edge(float(v["inner"])), edge(float(v["outer"]))[::-1]], kind))
    note, near = place / "town.ron", cKDTree(line[:, :2])
    for k, y in enumerate((parse(note.read_text()).get("yards") or []) if note.is_file() else []):
        q = points(y["outline"])
        if tag(y["surface"]).startswith(("Asphalt", "Concrete")) and near.query(q)[0].min() < steps.REACH:
            paved.append((f"yard{k} of the open map", q, "Yard"))
    return paved, [points(b["outline"]) for b in land.get("buildings") or []]


def inside(q, step=1.0):
    """Points a metre apart in an outline."""
    x, y = (np.arange(np.ceil(a / step) * step, b, step) for a, b in zip(q.min(0), q.max(0)))
    p = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    return p[beside.inside(q, p)] if len(p) else p


def bent(high, p, ok, wall=None, clear=0.0):
    """How far the middle of a straight piece of 2 x SPAN metres lies off the ground, the worse of two ways; nan where an end is off what is asked for, or where the piece
    comes nearer than `clear` to a wall in the ground (points every half metre of them)."""
    worst = np.full(len(p), np.nan)
    for d in ((SPAN, 0), (0, SPAN)):
        a, b = p + d, p - np.array(d)
        v = np.where(ok(a) & ok(b), high(p) - (high(a) + high(b)) / 2, np.nan)
        if wall is not None and len(wall):
            room = np.array(d) + max(clear, 0.3)
            v[cKDTree(wall / room).query(p / room, p=np.inf, distance_upper_bound=1)[0] < 1] = np.nan
        worst = np.fmax(worst, np.abs(v))
    return worst


def steep(high, p, d=1.0):
    return np.hypot(*((high(p + e) - high(p - e)) / 2 / d for e in (np.array([d, 0]), np.array([0, d]))))


def places(p, much, words=lambda k: ""):
    """The points that are bad, put together to places: the largest first."""
    if not len(p):
        return []
    pairs = cKDTree(p).query_pairs(3.0, output_type="ndarray")
    _, of = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (len(p), len(p))), directed=False)
    out = [(int(n), words(of == k), p[of == k].mean(0), float(much[of == k].max())) for k, n in enumerate(np.bincount(of)) if n >= LEAST]
    return sorted(out, key=lambda v: -v[0])


def told(what, found, unit, size="m2"):
    if found:
        print(f"  {what}: " + ", ".join(f"{n} {size} {w}at ({at[0]:.0f}, {at[1]:.0f}), up to {much:{unit}}" for n, w, at, much in found[:8]) + (f", and {len(found) - 8} smaller ones" if len(found) > 8 else ""))


def ways(names, kinds):
    """What cures an outline that lies over a step or a bank, by how it was drawn."""
    says = {"Outline": "end the outline at its head and begin another one at its foot", "Path": "a lane: read its two edges nearer to its middle, up to the wall or the bank's head",
            "Band": "a strip beside the road: make it narrower, up to the wall or the bank's head", "Yard": "a yard of the open map: name it under town_not_at, or draw it yourself"}
    return ". " + "; ".join(says[k] for k in says if k in {kinds.get(n) for n in names})


def over_the_lap(edges, line, lies=None):
    """No wall and no bank goes across the lap: where one does, the source has the deck of a bridge there, or the way below one. A sentence for each such place, with the outline
    that takes it away. `line`: the lap, east and north first; `lies`: where it lies on the ground: the way below a bridge of its own has its banks there, and a tunnel its mouths."""
    from shapely import LineString, MultiLineString, MultiPoint, Polygon

    n, found = len(line), []
    ok = np.ones(n, bool) if lies is None else np.convolve(np.r_[lies[-4:], lies, lies[:4]], np.ones(9), "valid") > 8.5
    lap = MultiLineString([line[[i, (i + 1) % n], :2].tolist() for i in range(n) if ok[i] and ok[(i + 1) % n]])
    for one in edges:
        q = LineString(one["line"])
        # Where the squares end it may run a little beyond its last point.
        hits = [p for p in getattr(q.intersection(lap), "geoms", [q.intersection(lap)]) if not p.is_empty]
        if hits:
            found.append((q, MultiPoint([p.centroid for p in hits]).centroid))
    out = []
    while found:
        q, at = found.pop()
        same = [v for v in found if v[1].distance(at) < 40]  # both edges of one deck
        found = [v for v in found if v not in same]
        # Only what is near the lap: the walls of a way below it may go on for long, and there they are right.
        near = [v[0].intersection(at.buffer(45)) for v in [(q, at), *same]]
        whole = MultiPoint([p for v in near for one in getattr(v, "geoms", [v]) for p in one.coords]).minimum_rotated_rectangle.buffer(2, join_style="mitre")
        words = f"\n    under_bridges = [{[[round(x, 1), round(y, 1)] for x, y in whole.exterior.coords[:-1]]}]" if isinstance(whole, Polygon) and whole.area < 6000 else ""
        out.append(f"  A WALL ACROSS THE LAP at ({at.x:.0f}, {at.y:.0f}): the source has a bridge's deck there, or the way below one. The ground goes on as the road does (`under_bridges`), "
                   f"the bridge is a thing of its own{'; from what it looks like:' + words if words else ''}")
    return out


def along(moved, edges, source, grain, cell, known, beside_paved):
    """The points that went to a step, are they as high as the source says its two sides are? The other questions leave them out. -> how many places `beside_paved` ground are
    not; those out in the country are told, and that is all. `known`: whether the source knows the ground of today there."""
    v = np.array([q[2:5] for q in moved], float)
    off, where, short = [], [], []
    for one in edges:
        line = np.asarray(one.get("whole", one["line"]), float)
        q, _, _, left = steps.nearest(line, steps.spread(line, 1.0))
        q, left = q[known(q)], left[known(q)]
        # What the source has on each side, from close beside the step to where it is level again.
        true = [np.array([source(q + left * side * (one["lean"] / 2 + o)) for o in np.linspace(0.25, 1, 5) * max(1.2 * grain, 1.5)]) for side in (1, -1)]
        box = v[((v[:, :2] > line.min(0) - cell) & (v[:, :2] < line.max(0) + cell)).all(1)]
        aside, have = steps.nearest(line, box[:, :2])[2] if len(box) else np.zeros(0), []
        for side, high in zip((1, -1), true):
            own = np.abs(aside * side - one["lean"] / 2) < 0.06
            d, k = cKDTree(box[own, :2]).query(q + left * side * one["lean"] / 2, distance_upper_bound=0.75 * cell) if own.any() else (np.full(len(q), np.inf), np.zeros(len(q), int))
            have.append(np.where(d < np.inf, np.r_[box[own, 2], 0][k], np.nan))
            off.append(np.maximum(np.maximum(high.min(0) - have[-1], have[-1] - high.max(0)), 0 * have[-1]))
            where.append(q)
        more = np.nan_to_num(have[0] - have[1]) - (true[0].max(0) - true[1].min(0))
        short.append(np.c_[q, more][more > steps.LEAST])
    off, where = np.concatenate(off), np.concatenate(where)
    if not len(off):
        return 0
    seen = np.isfinite(off)
    print(f"  beside the walls: the ground lies {100 * np.nanmedian(np.abs(off)):.0f} cm beside the source at half the places, {100 * np.nanpercentile(np.abs(off), 95):.0f} cm at 95 %")
    wrong = seen & (np.abs(off) > steps.LEAST)
    found = places(where[wrong], np.abs(off[wrong]))
    told("nowhere so high or so low in the source", found, ".1f", "m")
    no = np.concatenate(short)
    gone = places(no[:, :2], no[:, 2])
    told("a step higher than the source has it", gone, ".1f", "m")
    return sum(bool(beside_paved(np.array([at]))[0]) for _, _, at, _ in found + gone)


def level(recipe, folder, place):
    """-> how many places of the ground are not as they should be."""
    if not (folder / "bare.npz").is_file():
        print(f"the ground: NOT CHECKED, there are no heights to compare with in {folder}: run `trace`")
        return 0
    f = np.load(folder / "bare.npz")
    bare, g, how = f["bare"], Grid(f["box"], float(f["cell"])), known(folder)
    source = lambda q: g.at(bare, q)
    land, cell, at, raw = written(place)
    net = np.stack(np.meshgrid(at[0] + cell * np.arange(raw.shape[1]), at[1] + cell * np.arange(raw.shape[0])), -1).reshape(-1, 2)
    nodes = nodes_of(place / "map.map.ron")
    line, _ = as_driven(*nodes)
    way = np.roll(line[:, :2], -1, 0) - np.roll(line[:, :2], 1, 0)
    right = np.stack([way[:, 1], -way[:, 0]], 1) / np.hypot(*way.T)[:, None]
    road = cKDTree(line[:, :2])
    k = road.query(nodes[0][:, :2])[1]
    k = np.r_[k, k[0] + len(line)] + len(line) * (np.r_[k, k[0] + len(line)] < k[0])
    paved, built = shapes(place, line, right, lambda v: np.interp(v % len(nodes[0]), np.arange(len(k)), k))
    kinds = {name: kind for name, _, kind in paved}
    # What is on a deck or in a tunnel does not lie on the ground, and the ground need not follow it.
    lies = levels.of_line(place, line) == levels.GROUND
    whole_line, line, right = line, line[lies], right[lies]
    road = cKDTree(line[:, :2])
    note = folder / "stands.json"  # what `write` dug its earth away for
    # Under a bridge the source has its deck, or what is left of it, and what was rebuilt it does not know: `write` laid the ground anew there.
    built += [np.asarray(q, float) for q in recipe.get("under_bridges", []) + recipe.get("rebuilt", [])]
    built += [np.asarray(q, float) for q in json.loads(note.read_text())] if note.is_file() else []

    rims = [cKDTree(beside.spread(np.r_[q, q[:1]])) for q in built]

    def free(p):
        """Neither road nor under a roof."""
        d, i = road.query(p)
        ok = d > line[i, 3] + 1
        for q, rim in zip(built, rims):
            near = ok & (p > q.min(0) - cell).all(1) & (p < q.max(0) + cell).all(1)
            if near.any():
                ok[near] = ~beside.inside(q, p[near]) & (rim.query(p[near])[0] > cell)
        return ok

    def known_there(p):
        return ~np.any([np.zeros(len(p), bool)] + [beside.inside(q, p) | (rim.query(p, distance_upper_bound=3 * cell)[0] < 3 * cell) for q, rim in zip(built, rims)], axis=0)

    # What is paved, a point for every square metre, and which outline it is in.
    parts = [(name, (v := inside(q))[road.query(v)[0] < steps.REACH] if kind == "Yard" else inside(q)) for name, q, kind in paved]
    p = np.concatenate([np.zeros((0, 2))] + [q for _, q in parts])
    names = np.repeat([name for name, _ in parts], [len(q) for _, q in parts]) if parts else np.zeros(0, str)
    p, first = np.unique(p, axis=0, return_index=True)
    names = names[first]
    ok = free(p) & np.isfinite(land(p))
    p, names = p[ok], names[ok]
    where = cKDTree(p) if len(p) else None
    on = lambda q: where.query(q)[0] < 0.8
    print(f"the ground: squares of {cell:g} m; its heights are " + {"measured": "measured", "drawn": "read between lines or wide cells, a guess of some decimetres", "rough": "the world's 30 m, a guess of metres"}[how])
    bad = 0

    # 1. At the right height? Only somebody who measured can say so. The land's own squares cannot follow an edge: that much is theirs.
    note = place / "steps.json"
    walls, in_ground = [np.full((1, 2), 1e9)], json.loads(note.read_text()) if note.is_file() else {"steps": [], "points": []}
    for one in in_ground["steps"]:
        foot, half = np.asarray(one.get("whole", one["line"]), float), one["lean"] / 2
        walls += [steps.spread(steps.beside(foot, np.full(len(foot), o)), 0.5) for o in np.linspace(-half, half, 1 + 2 * math.ceil(half / cell))]
    walls = cKDTree(np.concatenate(walls))
    if how == "measured":
        ridges = bare - nd.grey_opening(bare, max(2, round(2 * cell / g.cell)))
        ramps = nd.maximum_filter(np.abs(bare - nd.gaussian_filter(bare, 1.5 * cell / g.cell)), 3)
        ridge = lambda q: g.at(nd.maximum_filter(ridges, 3), q)
        lattice = lambda q: at + np.floor((q - at) / cell) * cell
        def squares(q):
            """What the land would be, if its points had the source's heights."""
            o, t = lattice(q), (q - lattice(q)) / cell
            h = [source(o + np.array(c) * cell) for c in ((0, 0), (1, 0), (0, 1), (1, 1))]
            return (h[0] * (1 - t[:, 0]) + h[1] * t[:, 0]) * (1 - t[:, 1]) + (h[2] * (1 - t[:, 0]) + h[3] * t[:, 0]) * t[:, 1]
        rim = np.concatenate([line[:, :2] + right * side * (line[:, 3] + k)[:, None] for side in (-1, 1) for k in np.arange(2.0, 21, 2)])
        rim = rim[free(rim) & np.isfinite(land(rim))]
        for what, q in (("paved ground", p), ("20 m beside the road", rim)):
            if not len(q):
                continue
            # Single ridges, narrower than two of its points, were left out: a wall's foot and no ground.
            # Under paving a low drop is made a ramp, and beside a wall no point is left half way up.
            off, may = land(q) - source(q), np.abs(squares(q) - source(q)) + FEEL + (np.minimum(g.at(ramps, q), steps.LEAST / 2) * on(q) if where else 0)
            wrong = (np.abs(off) > may) & ~(ridge(q) > 0.5 * FEEL) & ~(walls.query(q)[0] < 1.5 * cell)
            print(f"  {what}: {100 * np.median(np.abs(off)):.0f} cm beside the source at half of it, {100 * np.percentile(np.abs(off), 95):.0f} cm at 95 %; {100 * wrong.mean():.1f} % is off by more than its squares must be")
            found = places(q[wrong], np.abs(off[wrong]))
            told("there", found, ".1f")
            bad += len(found)

    # 2. As even as paved ground is? No less so than the road, or than the source itself where that was measured.
    whole = bent(source, line[:, :2], lambda q: road.query(q)[0] < line[:, 3].min()) if how == "measured" else np.abs(line[:, 2] - (np.roll(line[:, 2], int(SPAN)) + np.roll(line[:, 2], -int(SPAN))) / 2)
    may = float(np.nanpercentile(whole, 99)) + FEEL / 2
    if len(p):
        # At a step the land is drawn as `steps.json` has it, not as its squares do.
        if note.is_file():
            edges = in_ground
            for i, j, _, _, high in edges["points"]:
                raw[j, i] = high + low_of(place)
            land = lambda q: nd.map_coordinates(raw, [(q[:, 1] - at[1]) / cell, (q[:, 0] - at[0]) / cell], order=1, cval=np.nan)
        else:
            edges = {"steps": steps.find(raw, cell, at, cKDTree(line[:, :2]).query(net)[0].reshape(raw.shape) < steps.REACH)[1], "points": []}
        moved, unclear, edges = edges["points"], edges.get("unclear", []), edges["steps"]
        lines = [np.asarray(q["line"], float) for q in edges]
        wall = np.concatenate([steps.spread(q, 0.5) for q in lines]) if lines else np.full((1, 2), 1e9)
        waves = bent(land, p, on, wall, 2.5 * cell)  # so far a point that went to a wall changes the squares round it
        most = may if how != "measured" else np.fmax(may, bent(source, p, on) + FEEL / 2)
        wrong = np.nan_to_num(waves) > most
        print(f"  paved ground: a straight piece of {2 * SPAN:.0f} m lies {100 * np.nanmedian(waves):.0f} cm off it at half the places, {100 * np.nanpercentile(waves, 95):.0f} cm at 95 %; the road allows {100 * may:.0f} cm, {100 * wrong.mean():.1f} % is more uneven")
        found = places(p[wrong], waves[wrong])
        told("uneven" + ("" if how == "measured" else ", and a better source is what cures it"), found, ".1f")
        bad += len(found) if how == "measured" else 0

        # 3. Is a wall under it? `write` cuts every outline there, but no strip beside the road and no lane. And steeper than anybody paves: one outline lies over two levels.
        # Nothing is wrong with the ground there, but with the outline.
        most = pieces.too_steep(p, line[:, :2], line[:, 2], np.tan(line[:, 4]), how)
        fall = steep(land, p)
        long = sum(np.hypot(*np.diff(q, axis=0).T).sum() for q in lines)
        over = [name for name, q, _ in paved if any(len(r := pieces.cut(q, v, 0.0)) != 1 or r[0] is not q for v in edges)]
        print(f"  walls in the ground: {len(lines)}, {long:.0f} m of them" + (f"; PAVED OVER THEM: {', '.join(over[:8])}" + ways(over, kinds) if over else "; everything paved ends at them"))
        bad += len(over)
        if how == "measured" and moved and edges:
            bad += along(moved, edges, lambda q: source(q) - low_of(place), g.cell, cell, known_there, lambda q: (road.query(q)[0] < line[road.query(q)[1], 3] + 10) | (where.query(q)[0] < 5 if where else False))
        if unclear:
            print("  steps so close beside each other that the squares cannot hold both, left as they were measured: " + ", ".join(f"({np.mean(q, 0)[0]:.0f}, {np.mean(q, 0)[1]:.0f})" for q in unclear[:8]))
        # A wall with paving at its head and at its foot, close to the road: seldom there. More often the place was rebuilt between the survey and the photo.
        seen, within = [], lambda q: np.any([beside.inside(v, q) for _, v, _ in paved], axis=0)
        for one, q in zip(edges, lines):
            q = steps.spread(q, 1.0)
            q, _, _, left = steps.nearest(np.asarray(one["line"], float), q)
            head, foot = (q + left * side * (one["lean"] / 2 + 1) for side in (1, -1))
            d, i = road.query(q)
            both = (d - line[i, 3] < 20) & within(head) & within(foot)
            if both.sum() > 4:
                k = np.flatnonzero(both)
                high = np.median(land(head[k] + left[k] * cell) - land(foot[k] - left[k] * cell))
                seen.append(f"{high:.1f} m high and {len(k)} m long at ({q[k][:, 0].mean():.0f}, {q[k][:, 1].mean():.0f})")
        if seen:
            print("  steps in the paving beside the road: " + ", ".join(seen) + ". Look each up in the photo: a wall is right; where it is level today, or a stair or a shaft goes down, name the place in `rebuilt`")
        clear, excused = cKDTree(wall).query(p)[0] > 1.5 * cell, [e for e in recipe.get("excuse", []) if e.get("what") == "steep"]
        if any("at" not in e for e in excused):
            raise SystemExit("[[excuse]] with what = \"steep\" wants at = [e, n], the place as `check` names it")
        name = lambda k: f"of {max(set(names[of][k]), key=list(names[of][k]).count)} "
        of = (fall > most) & clear
        found = [q for q in places(p[of], 100 * fall[of], name) if not any(np.hypot(*(np.array(e["at"], float) - q[2])) < 15 for e in excused)]
        told(f"paved over a bank, steeper than the {100 * most.min():.0f} % that somebody would pave here", found, ".0f")
        if found:
            print("   " + ways([w.split(" ", 1)[1].strip() for _, w, *_ in found], kinds) + ". A ramp that really is so steep: [[excuse]] what = \"steep\", at, why")
        bad += len(found) if how == "measured" else 0
        climb = 2 * max(float(np.abs(np.roll(line[:, 2], -2) - np.roll(line[:, 2], 2)).max()) / 4, 0.05)
        of = (fall > climb) & (fall <= most) & clear
        told(f"paved and steeper than {100 * climb:.0f} %, twice the lap's own climbs: a ramp somebody drives on, or a bank? The photo says it", places(p[of], 100 * fall[of], name), ".0f")

    # Whether anything is paved beside it or not: no step goes across the lap.
    across = over_the_lap(in_ground["steps"], whole_line, lies)
    for q in across:
        print(q)
    bad += len(across)

    # 4. Does it meet the road? What is left between them becomes a slope beside the road.
    gap = np.concatenate([land(line[:, :2] + right * side * (line[:, 3] + 1)[:, None]) - (line[:, 2] + low_of(place) + side * line[:, 3] * np.tan(line[:, 4]) - crown_of(place / "map.map.ron") * crown_shape(line[:, 3], line[:, 4])) for side in (-1, 1)])
    print(f"  beside the road's edge the land lies {100 * np.nanmedian(np.abs(gap)):.0f} cm off the road at half the places, {100 * np.nanpercentile(np.abs(gap), 95):.0f} cm at 95 %")
    return bad


def low_of(place):
    return float(re.search(r"0 m on the map is ([-\d.]+) m", (place / "map.map.ron").read_text())[1])

