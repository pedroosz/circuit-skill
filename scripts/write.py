"""write: from the trace and the corrections to the circuit's folder: circuit.ron, map.map.ron, land.grid, steps.json, and the layout with all that stands there."""

import hashlib
import json
import re

import numpy as np
import shapely
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

import beside
import levels
import pieces
import road as roads
import strips
import things
import town
from blender import foot, steps
from check import CROWN, crown_shape
from fixes import between, edge, told
from ground import Grid, known
from limits import MOST, why_not
from shape import crosses, dense
from tint import line_of

UNKNOWN = 65535


def text(s):
    return '"' + re.sub(r"\s+", " ", str(s)).replace("\\", "").replace('"', "'") + '"'


def number(v, digits=2):
    if not np.isfinite(float(v)):
        raise SystemExit("a number came out as nan: something in the recipe or the corrections has two points in the same place; nothing was written")
    s = f"{float(v):.{digits}f}"
    s = s.rstrip("0")
    return s + "0" if s.endswith(".") else "0.0" if s in ("-0", "") else s


def points(line, digits=1):
    return "[" + ", ".join(f"({number(x, digits)}, {number(y, digits)})" for x, y in line) + "]"


def colours(h):
    return "".join(f", {k}: Some(({', '.join(number(v, 3) for v in h[k])}))" for k in ("wall", "roof") if k in h)


def paint_of(wall):
    """Of a concrete wall: its colour, and whether a wire fence stands on it."""
    return (f', colour: Some({text(wall["colour"])})' if wall.get("colour") else "") + (", fenced: true" if wall.get("fenced") else "")


def uncrossed(line):
    """Smooths an outline until it no longer crosses itself; None if that does not help."""
    q = np.asarray(line, float)
    for off in (0, 0.8, 1.5, 3.0):
        t = beside.thin_out(q, off, True) if off else q
        if len(t) >= 3 and crosses(t) is None:
            return t
    return None


def on_one_level(outline, found):
    """An outline as the pieces of it that lie on one level each; [outline] itself where no step touches it."""
    parts = [outline]
    for one in found:
        parts = [r for q in parts for r in pieces.cut(q, one)]
    return parts


def write(recipe, folder, to):
    t, by_hand, lost, _ = told(recipe, folder)
    for what in lost:
        print(f"correction not used, nothing of that kind is there any more: {what}")
    way = strips.way_of(t["nodes"])
    t = things.kinds(t, recipe, way)
    listed = things.read(recipe).get("thing", [])
    models = things.placed(recipe, way)
    sizes = things.kit() | own_sizes(to / recipe["id"])
    feet = things.feet(*models, sizes)
    # What a model stands for, and what stands in its way, goes.
    swept = np.array([p for q in listed if not isinstance(q.get("instead_of"), str) for p in q.get("instead_of", [])], float).reshape(-1, 2)
    stands = lambda q: beside.inside(np.asarray(q, float), swept).any() if len(swept) else False
    t["houses"] = [h for h in t["houses"] if not stands(h["points"])]
    t["woods_seen"] = things.woods(recipe, way)
    t["built_over"] = [np.asarray(q) for q, *_ in feet]
    said = []

    # --- the road ---
    nodes = t["nodes"]
    ends = np.array([[edge(n, "l"), edge(n, "r")] for n in nodes])
    mid = ends.mean(1)
    shift = np.array([(n["r"] - n["l"]) / 2 for n in nodes])
    bank = np.array([n["bank"] for n in nodes])
    # The middle may have been moved by hand: the height goes with it along the road's own tilt.
    z = np.array([n["z"] for n in nodes]) + np.tan(np.radians(bank)) * shift
    half = np.hypot(*(ends[:, 1] - ends[:, 0]).T) / 2
    least, most = (v / 2 for v in MOST["width_m"])
    if half.min() < least or half.max() > most:
        said.append(f"the road is {2 * half.min():.1f} to {2 * half.max():.1f} m wide: held between {2 * least:g} and {2 * most:g}")
    half = np.clip(half, least, most)
    entries = levels.said(recipe)
    if not MOST["levels"] and (at := crosses(mid)) is not None:
        raise SystemExit(f"the lap crosses itself near {at}: what this is made for has one height at each place")
    lap = np.hypot(*(np.roll(mid, -1, 0) - mid).T).sum()
    if no := why_not(lap, 0):
        raise SystemExit(f"the lap is {lap:.0f} m long, {no}")
    low = float(np.floor(z.min()))
    n = len(nodes)
    rows = [
        f"        (pos: ({number(m[0], 3)}, {number(m[1], 3)}, {number(h - low, 3)}), half_width: {number(w, 3)}, bank_deg: {number(b)}"
        + (", kerb_left: true" if k["kl"] else "") + (", kerb_right: true" if k["kr"] else "") + "),"
        for m, h, w, b, k in zip(mid, z, half, bank, nodes)
    ]
    crown = f" crown: {number(recipe['crown'], 4)}," if "crown" in recipe else ""
    whites = white_ends(recipe.get("kerbs", []), mid)
    # The road as a line of metres, to keep everything else off it.
    s = np.arange(round(lap)) * n / round(lap)
    fine = lambda v: np.interp(s, np.arange(n + 1), np.r_[v, v[:1]])
    c = np.stack([fine(mid[:, 0]), fine(mid[:, 1])], 1)
    d = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    d /= np.hypot(*d.T)[:, None]
    road = beside.Road(c, np.stack([d[:, 1], -d[:, 0]], 1), fine(half), fine(half))

    mark = levels.marks(entries if MOST["levels"] else {}, len(c), t["lap_m"])
    pairs = levels.meetings(c, fine(z))
    if open_ := levels.unsaid(pairs, mark):
        raise SystemExit(levels.which(*open_[0]))
    zone, tunnels = levels.crossing_zone(pairs, len(c)), mark == levels.TUNNEL
    # The land, and all that lies on it, knows the road only where that is on the ground.
    low_road, lies = road, mark == levels.GROUND
    if not lies.all():
        low_road = beside.Road(*(v[lies] for v in (road.c, road.right, road.l, road.r)))
    tilt = np.tan(np.radians(fine(bank)))

    # --- the ground, before anything is laid on it ---
    parks = town.yards(recipe | by_hand, folder, t, road)
    paved = [a["points"] for a in t["areas"] if a["kind"].startswith(("Asphalt", "Concrete")) and len(a.get("points", ())) > 2] + [q for q, kind in parks if kind in ("Asphalt", "Concrete")]
    grid, net, floors, edges = land(recipe, folder, low_road, low, c[lies], (fine(z) - low)[lies], tilt[lies], [(q, high) for q, high, _ in feet], paved,
                              (t["pit"]["points"], t["pit"]["width"]) if t.get("pit") else None)
    # Where it makes a step an outline ends, and another one begins.
    level = lambda q: on_one_level(q, edges["steps"] + [{"line": r, "lean": 0.1} for r in edges["dug"]])
    whole, parks_before = [], len(parks)
    parks = [(p, kind) for q, kind in parks for p in level(q)]
    for a in t["areas"]:
        parts = level(a["points"]) if len(a.get("points", ())) > 2 and "strip" not in a and "path" not in a else [a["points"]]
        # A part keeps the place in the pile that the whole had.
        whole += [a] if parts[0] is a["points"] else [a | {"points": q.tolist(), "of": abs(beside.size_of(a["points"]))} for q in parts]
    if edges["steps"]:
        said.append(f"the ground makes {len(edges['steps'])} steps, {sum(q['wall'] for q in edges['steps'])} of them held by a wall; {len(whole) - len(t['areas']) + len(parks) - parks_before} cuts through what is laid over them")
    built = None
    if MOST["levels"] and any(entries[k] for k in ("bridge", "over", "tunnel")):
        built, ground_there = levels.build(recipe, folder, entries, road, fine(z) - low, tilt, t["lap_m"], grid, net, low)
        whole = levels.clipped(whole, built, mark, n)
        # What the survey took for a house is the deck itself.
        decks = [np.asarray(q, float) for q in built["decks"]]
        t["houses"] = [h for h in t["houses"] if not any(beside.inside(q, np.mean(h["points"], 0)[None])[0] for q in decks)]
        t["built_over"] += decks
        said.append(f"on more than one level: {len(built['bridges'])} bridges of the lap, {len(built['overs'])} over it, {len(built['tunnels'])} tunnels")
    t["areas"] = whole

    # --- areas: what stands first lies on top ---
    areas = []
    lane = None
    if t.get("pit"):
        lane = (f'        (id: "pit", surface: Asphalt, shape: Path(points: {points(t["pit"]["points"])}, width: {number(t["pit"]["width"])})),')
    ground = [a for a in t["areas"] if len(a["points"]) >= 3]
    # Small ones first, so that an island in a yard shows; drawn by hand before found. The file of `drawn` has its own order.
    if by_machine := any("was" in a for a in ground):
        ground.sort(key=lambda a: ("was" in a, a.get("of") or abs(beside.size_of(a["points"]))))
    if len(ground) > MOST["areas"] - 1:
        keep = sorted(ground, key=lambda a: abs(beside.size_of(a["points"])))[-(MOST["areas"] - 1) :]
        said.append(f"{len(ground) - len(keep)} of the smallest areas left out")
        ground = [a for a in ground if any(a is k for k in keep)]
    taken = set()
    for k, a in enumerate(ground):
        kind = f'Painted, colour: Some({text(a.get("colour") or "blue")})' if a["kind"] == "Paint" else a["kind"]
        name = f"{a.get('name', 'a')}{k}"
        # The pit lane lies over every ground, and paint that a person drew over the pit lane; so does what the page put on top of a drawn file.
        if lane and not (a["kind"] == "Paint" and "was" not in a or "page" in a and not by_machine):
            areas.append(lane)
            lane = None
        if "strip" in a:
            side, i, j, inner, outer = a["strip"]
            areas.append(f'        (id: "{name}", surface: {kind}, shape: Band(side: {side.capitalize()}, from: {number(i)}, to: {number(j)}, inner: {number(inner)}, outer: {number(outer)})),')
            continue
        if "path" in a:
            areas.append(f'        (id: "{name}", surface: {kind}, shape: Path(points: {points(a["path"])}, width: {number(a["width"])})),')
            continue
        line = uncrossed(a["points"])
        if line is None:
            said.append(f"an area near {a['points'][0]} crosses itself: left out")
            continue
        # Two pieces that share a corner would give the ground the same point twice.
        line = np.round(line, 2)
        for p in line:
            while (key := (round(p[0], 2), round(p[1], 2))) in taken:
                p += 0.04
            taken.add(key)
        areas.append(f'        (id: "{name}", surface: {kind}, shape: Outline({points(line, 2)})),')

    if lane:
        areas.append(lane)

    # --- walls ---
    walls = []
    round_m = float(recipe.get("round_walls_m", 0))
    for w in rounded_walls(t["walls"], round_m) if round_m else t["walls"]:
        q = np.asarray(w["points"], float)
        if len(q) < 2:
            continue
        q = steps.spread(q, 2.0)
        painted = w.get("colour") or w.get("fenced")
        clear, least = (MOST["painted_wall_off_m"], 2) if painted else (MOST["wall_off_m"], 6)  # a painted one is drawn on purpose: a shut gate is short
        # No wall stands on the road or closer to it than the limits say. In a tight bend a point that was moved
        # lies beside another place of the road: again.
        for _ in range(4):
            i, side, off = road.place(q)
            off = np.where(zone[i], clear, off)  # it may stand beside the other piece of the lap, above or below
            q = q + (np.where((off > -1) & (off < clear), clear - off, 0) * side)[:, None] * road.right[i]
        i, _, off = road.place(q)
        ok = ((off > clear - 0.1) | zone[i]) & ~(tunnels[i] & (off < 5))  # a tunnel has walls of its own
        cut = np.nonzero(ok[1:] != ok[:-1])[0] + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(q)]):
            # A curve is drawn through its points, and after a long straight piece it swings out by a hand or two, over the road where a wall stands close.
            piece = dense(beside.thin_out(q[a:b], 0.08 if round_m else 0.3), 15.0)
            if ok[a] and len(piece) > 1 and np.hypot(*np.diff(piece, axis=0).T).sum() > least:
                walls.append((float(np.hypot(*np.diff(piece, axis=0).T).sum()), w["kind"], piece, paint_of(w) + piece_of(w)))
    walls.sort(key=lambda w: -w[0])
    if len(walls) > MOST["walls"]:
        said.append(f"{len(walls) - MOST['walls']} of the shortest walls left out")
    holes = beside.gaps([w[2] for w in walls], [h["points"] for h in t["houses"]], road)
    said += open_gaps(t, holes, t["lap_m"] / len(road.c))
    if built:
        built["rails"] = levels.bare_sides(built, road, fine(z) - low, tilt, [w[2] for w in walls])
        if built["rails"]:
            said.append(f"nobody has drawn a wall or a rail along {len(built['rails'])} sides of the lap's own bridges: a plain railing is put there, a guess")
    walls = [f"        (kind: {kind}, line: Through(closed: false, points: {points(q, 2 if round_m else 1)}){paint})," for _, kind, q, paint in walls[: MOST["walls"]]]

    # --- buildings of the circuit: the near and the big ones ---
    houses = []
    bare = dict(np.load(folder / "bare.npz"))  # unpacked once, not at every question
    earth = Grid(bare["box"], float(bare["cell"]))
    t["houses"] = [h | {"points": q} for h in t["houses"] for q in (beside.stepped(h["points"], lambda v: earth.at(bare["bare"], v)) if "height_m" in h and h["look"] != "stand" else [h["points"]])]
    for h in t["houses"]:
        q = np.asarray(h["points"], float)
        if "height_m" in h:
            # Drawn by hand: it stands on the lowest ground under it and is so high over the mean.
            foot = earth.at(bare["bare"], q)
            h["floor"] = float(np.median(foot))
            h["from"], h["to"] = float(foot.min()), h["floor"] + h["height_m"]
        far = max(road.place(q)[2].min(), 1.0)
        size = np.sqrt(abs(beside.size_of(q))) * max(h["to"] - h["from"], 2)
        # The circuit's own: what stands near it, and large halls a little further. All others come from the neighbourhood's file.
        if len(q) >= 3 and (far < recipe.get("houses_m", 60) or (far < 200 and abs(beside.size_of(q)) > 800) or "was" not in h):
            houses.append((0 if "was" not in h else far / size, h, q))
    houses.sort(key=lambda h: h[0])
    houses = [
        f"        (outline: {points(uncrossed(q)[:40])}, from_m: {number(h['from'] - low - 0.5)}, to_m: {number(max(h['to'], h['from'] + 2) - low)}, look: {text(h['look'])}{colours(h)}),"
        for _, h, q in houses[: MOST["houses"]] if uncrossed(q) is not None
    ]

    # --- trees ---
    trees = np.array([x["tree"][:3] for x in t["trees"]], float).reshape(-1, 3)
    if built and len(trees):
        trees = trees[~np.any([np.zeros(len(trees), bool)] + [beside.inside(q, trees[:, :2]) for q in decks], axis=0)]
    if len(trees):
        far = road.place(trees[:, :2])[2]
        least = float(recipe.get("least_tree_m", 2))  # lower ones are shrubs; what was drawn by hand is not left out for that
        if "drawn" in recipe:
            trees[:, 2] = np.maximum(trees[:, 2], least)
        trees, far = trees[(far > 2) & (trees[:, 2] >= least)], far[(far > 2) & (trees[:, 2] >= least)]
        trees[:, 2] = np.minimum(trees[:, 2], 40)
        # No crown grows through the seats of a stand.
        for q in [np.asarray(h["points"], float) for h in t["houses"] if h["look"] == "stand"] + t["built_over"]:
            rim = np.hypot(*(trees[:, None, :2] - beside.spread(np.r_[q, q[:1]])[None]).transpose(2, 0, 1)).min(1)
            ok = (rim > 1 + 0.3 * trees[:, 2]) & ~beside.inside(q, trees[:, :2])
            trees, far = trees[ok], far[ok]
        # All of them near the road; far away the high ones, thinned evenly.
        worth = np.argsort(np.where(far < 60, 0, far / np.clip(trees[:, 2], 3, 20)), kind="stable")
        trees = trees[np.sort(worth[: MOST["trees"]])]

    whole, about = town.town(recipe | by_hand, folder, t, low_road, low, number, points, text, parks) if recipe.get("town_m", 700) > 0 else (None, "")
    (folder / "stands.json").write_text(json.dumps([np.round(q, 2).tolist() for q, *_ in feet]))
    # A height that was given by hand is written as so much above the one that the building finds by itself.
    for (_, high, one), own in zip(feet, floors):
        if high is not None:
            models[0][one]["up_m"] = models[0][one].get("up_m", 0) + high - low - own
    # What stands on posts finds no floor: it is put on the ground at its place, and so much above that.
    for k in {k for k, t in enumerate(models[0]) if t.get("foot_m") is not None} - {one for *_, one in feet}:
        i = np.clip(np.round((np.asarray(models[0][k]["at"], float) - net["at"]) / net["cell"]).astype(int), 0, (net["columns"] - 1, net["rows"] - 1))
        if grid[i[1], i[0]] != UNKNOWN:
            models[0][k]["up_m"] = models[0][k].get("up_m", 0) + models[0][k]["foot_m"] - low - (net["low"] + net["step"] * float(grid[i[1], i[0]]))
    place = to / recipe["id"]
    place.mkdir(parents=True, exist_ok=True)
    (place / "land.grid").write_bytes(grid.tobytes())
    (place / "steps.json").write_text(json.dumps(edges))
    levels.write(place, built, ground_there if built else None)
    margin = recipe.get("land_m", 700)
    surface = f'\n        surface: {recipe["surface"]},' if "surface" in recipe else ""
    note = folder / "tint.json"  # what `tint` has made
    if tint := by_hand.get("tint") or (json.loads(note.read_text()) if note.is_file() else None):
        for name in (tint.get("colour"), tint.get("kind")):
            if name and not (place / name).is_file():
                said.append(f"the picture {name} belongs into {place}: the map names it; 'tint' makes it out of the photo")
        surface += "\n        " + line_of(tint)
    if kinds := recipe.get("trees"):
        surface += f"\n        tree_kinds: [{', '.join(text(k) for k in kinds)}],"
    if "kerb_colours" in recipe:
        surface += f"\n        kerb_colours: [{', '.join(text(k) for k in recipe['kerb_colours'])}],"
    if "kerb_look" in recipe:
        surface += f"\n        kerbs: {recipe['kerb_look']},"
    surface += "".join(f"\n        {key}: true," for key in ("areas_to_the_road", "no_repairs") if recipe.get(key))
    nl = "\n"
    plain = float(np.median(grid[grid != UNKNOWN])) * net["step"] + net["low"]
    (place / "map.map.ron").write_text(f"""// Made by the circuit skill from public data: change its recipe or its corrections, not this file.
// Metres; positions are (east, north) or (east, north, up); 0 m on the map is {number(low)} m above the sea.
(
    id: {text(recipe["id"])}, name: {text(recipe["name"])}, description: {text(recipe.get("say", ""))},
    roads: [(id: "main", name: "Main circuit", closed: true, smooth_m: {number(recipe.get("smooth_m", 12 if recipe.get("kart") else 24))}, smooth_height_m: {number(recipe.get("smooth_height_m", 24))},{crown}{whites} nodes: [
{nl.join(rows)}
    ])],
    land: (
        seed: {int(recipe.get("seed", 7))}, reach_m: {number(min(recipe.get("reach_m", margin + 400), 2000))}, plain_m: {number(plain)}, skyline_m: ({", ".join(number(v) for v in recipe.get("skyline_m", [15, 40]))}),
        hills: [{", ".join(f"(at: ({number(e)}, {number(n)}), height: {number(h)}, radius: ({number(a)}, {number(b)}), turn_deg: {number(turn)})" for e, n, h, a, b, turn in recipe.get("hills", []))}],
        heights: Some((file: "land.grid", at: ({number(net["at"][0])}, {number(net["at"][1])}), cell_m: {number(net["cell"])}, size: ({net["columns"]}, {net["rows"]}), low_m: {number(net["low"], 3)}, step_m: {number(net["step"], 5)})),{surface}
        areas: [
{nl.join(areas)}
        ],
        barriers: [
{nl.join(walls)}
        ],
        buildings: [
{nl.join(houses)}
        ],
        trees_at: {"[" + ", ".join(f"({number(x, 1)}, {number(y, 1)}, {number(h, 1)})" for x, y, h in trees) + "]"},
        trees: {int(recipe.get("far_trees", 500))}, shrubs: {int(recipe.get("shrubs", 300))},
    ),
)
""")
    # --- the neighbourhood, a file of its own ---
    (place / "town.ron").unlink(missing_ok=True)
    named = list(recipe.get("sources", [])) + [q for q in t.get("sources", []) if q not in recipe.get("sources", [])]
    if recipe.get("town_m", 700) > 0:
        if whole:
            (place / "town.ron").write_text(whole)
            print(f"  neighbourhood: {about}")
            named.append({"what": "Neighbourhood, file town.ron: (c) OpenStreetMap contributors", "licence": town.SOURCE[1]})
        else:
            print("  neighbourhood: the map has nothing here; the land stays as it is")
    if t["rung"] == 6:
        named.append({"what": "Line of the road (map.map.ron): (c) OpenStreetMap contributors", "licence": "ODbL 1.0, for the map file too"})
    named.append({"what": "How exact: " + t["about"], "licence": "-"})
    guessed = list(dict.fromkeys(t.get("guessed", []) + recipe.get("guesses", []) + ["ground that was rebuilt after its heights were taken"] * ("rebuilt" in recipe)))
    if guessed:
        # First: what is guessed is what whoever uses it should know.
        named.insert(0, {"what": "Guessed: " + ", ".join(guessed), "licence": "own"})
    for q in named:
        if len(q["what"]) > MOST["letters"]:
            print(f"  a source should fit into {MOST['letters']} letters, make it shorter: \"..{q['what'][MOST['letters'] - 30:]}\"")
    sources = "".join(f"\n        (what: {text(q['what'])}, licence: {text(q['licence'])})," for q in named)
    where = recipe.get("where")
    hours = f", utc_offset: Some({number(recipe['utc_offset'])})" if "utc_offset" in recipe else ""
    loc = (
        f"\n    location: Some((lat: {number(where[0], 5)}, lon: {number(where[1], 5)}, north_deg: 0.0{hours})),"
        if where and len(where) >= 2
        else ""
    )
    (place / "circuit.ron").write_text(f"""(
    id: {text(recipe["id"])}, name: {text(recipe["name"])},
    say: {text(recipe.get("say", ""))},
    made_by: {text(recipe.get("made_by", ""))},{loc}
    sources: [{sources}
    ],
)
""")
    layout(place, recipe, mid, lap, folder, models)
    for line in said:
        print(line)
    if not recipe.get("sources"):
        print("the recipe names no sources: write [[sources]] what = .., licence = .. before you give this circuit to anybody")
    total = sum(f.stat().st_size for f in place.rglob("*") if f.is_file())
    climb = np.diff(np.r_[z, z[:1]])
    print(f"{place}: lap {lap:.0f} m, {2 * half.min():.1f} to {2 * half.max():.1f} m wide, up and down {z.max() - z.min():.0f} m, steepest {100 * np.abs(climb / np.hypot(*(np.roll(mid, -1, 0) - mid).T)).max():.0f} %")
    print(f"  {n} nodes, {len(areas)} areas, {len(walls)} walls, {len(houses)} buildings, {len(trees)} trees, land {net['columns']} x {net['rows']}; {total / 1e6:.1f} MB")


def own_sizes(place):
    """The models of this circuit alone, as `models` measured them: [left, back, right, front, height, repeat]."""
    file = place / "models.json"
    return json.loads(file.read_text()) if file.is_file() else {}


def piece_of(wall):
    """Which piece of the box of models shows this barrier, and the colours that its blocks have by turns."""
    return (f", piece: {text(wall['piece'])}" if wall.get("piece") else "") + (f", blocks: [{', '.join(text(c) for c in wall['blocks'])}]" if wall.get("blocks") else "")


def layout(place, recipe, mid, lap, folder, models):
    """layouts/race.ron. As long as nobody has touched it, it is made anew from the list of things; from then on it is a person's and never written over."""
    file, note = place / "layouts" / "race.ron", folder / "race.sha256"
    mark = lambda s: hashlib.sha256(s.encode()).hexdigest()
    ours = file.is_file() and note.is_file() and note.read_text() == mark(file.read_text())
    if ours:
        file.unlink()
    if file.exists() or file.is_symlink():
        if models[0] or models[1]:
            print(f"  {file} was changed by hand: the {len(models[0]) + len(models[1])} entries of the list of things do NOT go into it. Take the file away to have it made anew")
        others = len(list(file.parent.glob("*.ron"))) - 1
        print(f"  {file} stays as it is{f', and {others} more beside it' if others else ''}: grid, sectors and things are changed there, not in the recipe. "
              "Look whether everything in it still stands in its place")
        return
    start = recipe.get("grid", {})
    ends = np.r_[mid, mid[:1]]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(ends, axis=0).T))]
    sectors = [[np.interp(x % lap, along, ends[:, k]) for k in (0, 1)] for x in recipe.get("sectors_m", [lap / 3, 2 * lap / 3])]
    file.parent.mkdir(exist_ok=True)
    said = f"""// What stands here is yours to change: the tools make it anew from the recipe's list of things until you do, and leave it alone from then on.
// Metres on the map (east, north), degrees clockwise from north.
(
    name: "Race",
    say: {text(recipe.get("say", ""))},
    grid: (slots: {int(start.get("slots", 24))}, first_m: {number(start.get("first_m", 6))}, gap_m: {number(start.get("gap_m", 8))}, side_m: {number(start.get("side_m", 2.5))}, pole: {start.get("pole", "Left").capitalize()}),
    sectors: {points(sectors, 2)},
{things.ron(*models, number, points, text)})
"""
    # "x": should it have come meanwhile, it is not touched either.
    with open(file, "x") as f:
        f.write(said)
    note.write_text(mark(said))
    print(f"  {file}: start places, sectors, {len(models[0])} things and {len(models[1])} rows. Change it by hand and it is yours: then it is never written again")


def white_ends(kerbs, mid):
    """Where the kerbs of the recipe are white from side to side: `[side, place, place, metres of white at the first, at the second]`."""
    n = len(mid)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[mid, mid[:1]], axis=0).T))]
    out = []
    for side, a, b, *white in kerbs:
        if not white:
            continue
        # A kerb told in metres of the lap starts at nodes, one told by places too.
        spots = [between(mid, np.asarray(p, float)) if isinstance(p, list) else float(np.interp(p, along, np.arange(n + 1))) for p in (a, b)]
        turned = isinstance(a, list) and (spots[1] - spots[0]) % n > n / 2
        for spot, metres, end in zip(spots, white, (turned, not turned)):
            if metres <= 0:
                continue
            into = float(np.interp((np.interp(spot, np.arange(n + 1), along) + (-metres if end else metres)) % along[-1], along, np.arange(n + 1)))
            # A node more to the outside: where a kerb ends is decided by whole nodes.
            i, j = (into, (spot + 1) % n) if end else ((spot - 1) % n, into)
            out.append(f"(side: {side.capitalize()}, from: {number(i)}, to: {number(j)})")
    return f" white_kerbs: [{', '.join(out)}]," if out else ""


def open_gaps(t, gaps, stretch):
    """One sentence on the gaps in the walls which `trace` pointed at, which are still open and were not ticked on the page.
    `stretch`: metres of the trace's lap in one of the road's."""
    n, left = t["lap_m"], []
    for w in t["weak"]:
        side = "left" if w["say"].startswith("left") else "right"
        if w["what"] != "wall" or w["say"] + str(w["from"]) in t.get("done", []):
            continue
        there = (w["from"] + np.arange((w["to"] - w["from"]) % n)) % n
        still = [((there - g["from"] * stretch) % n < g["long"]) for g in gaps if g["side"] == (-1 if side == "left" else 1)]
        if len(there) and still and np.any(still, 0).mean() > 0.5:
            left.append(f"{side} {w['from']} to {w['to']}")
    return [f"{len(left)} gap{'s' * (len(left) > 1)} in the walls that nobody looked at, metres of the lap: {', '.join(left)}. On the page draw what is missing there, or tick the place"] if left else []


def rounded_walls(walls, metres):
    """Walls whose corners are rounded over so many metres. They were drawn point by point, real ones run in one sweep, and a car that rubs
    along one hangs at a corner. Runs of one kind that share an end are rounded as one, and stay the runs they were."""
    lines = [np.asarray(w["points"], float) for w in walls]
    key = lambda p: (round(float(p[0]), 2), round(float(p[1]), 2))
    meets = {}
    for i, q in enumerate(lines):
        for end in (0, -1):
            meets.setdefault((walls[i]["kind"], key(q[end])), []).append((i, end))
    joint = {who: next((o for o in v if o != who), None) for v in meets.values() if len(v) == 2 for who in v}
    out, done = [dict(w) for w in walls], set()
    for start in range(len(walls)):
        if start in done:
            continue
        # Back to the first run of the chain, then all of it in order; each with whether it is walked from its end.
        at, way, seen = start, 0, {start}
        while (n := joint.get((at, way))) and n[0] not in seen:
            at, way = n[0], -1 if n[1] == 0 else 0
            seen.add(at)
        chain, way = [], -1 if way == 0 else 0
        while at not in done:
            done.add(at)
            chain.append((at, way == 0))
            n = joint.get((at, way))
            if not n:
                break
            at, way = n[0], -1 if n[1] == 0 else 0
        parts = [steps.spread(lines[i][::-1] if back else lines[i], 1.0) for i, back in chain]
        cut = np.r_[0, np.cumsum([len(p) - 1 for p in parts])]
        whole = np.concatenate([p[:-1] for p in parts] + [parts[-1][-1:]])
        # Turned over at both ends, so that the ends stay where they are.
        n = len(whole)
        pad = min(n - 1, int(4 * metres))
        long = np.r_[2 * whole[0] - whole[pad:0:-1], whole, 2 * whole[-1] - whole[-2 : -pad - 2 : -1]] if pad else whole
        whole = nd.gaussian_filter1d(long, metres, axis=0)[pad : pad + n]
        for (i, back), a, b in zip(chain, cut[:-1], cut[1:]):
            out[i]["points"] = (whole[a : b + 1][::-1] if back else whole[a : b + 1]).tolist()
    return out


def met(z, x, y, cell, road, up, tilt, lane=None, wave=150.0, paved=(), crown=0.0, parted=None):
    """Land that is only a guess, bent so that it meets what is known: the road, and the pit lane `lane` (points, width), which lies as evenly as a road does. Contour lines
    and wide cells are some decimetres beside the truth, everywhere by another amount. Waves shorter than `wave` are the map's, not the place's. So the land is lifted
    or lowered by an amount that itself has no shorter waves: next to the road it is what the road wants, further out it fades, and the hill's own form stays. Paved ground
    lies in no shorter waves either; where it ends, the hill does as it likes. `up`, `tilt`: the road's height and its fall to the side at every metre; `crown`: how far it
    falls from its middle to its edges, or the land would stand over them. `parted`: between which neighbours a step passes (steps.parted): there each side is level by itself."""
    spots = np.stack([x, y], -1).reshape(-1, 2)
    reach = wave / 2
    k, side, off = road.place(spots)
    k, side, off = (v.reshape(z.shape) for v in (k, side, off))
    half = np.minimum(road.l, road.r)
    edge = crown * crown_shape(half, np.arctan(tilt))
    plane = lambda k, side, off: up[k] - edge[k] + tilt[k] * side * (half[k] + np.clip(off, -half[k], cell))
    here, want, fast = off < reach, np.zeros(z.shape), off < cell
    want[fast] = plane(k, side, off)[fast] - z[fast]
    if lane:
        q = roads.even(np.asarray(lane[0], float), 1.0, False)
        at = nd.map_coordinates(z, [(q[:, 1] - y[0, 0]) / cell, (q[:, 0] - x[0, 0]) / cell], order=1, mode="nearest")
        i, s, away = road.place(q)
        away = np.maximum(away, 0)
        at += (plane(i, s, away) - at) * np.exp(-away / (wave / 2 / np.pi))
        sure = 1 + 1000 * np.exp(-away / 2)
        bent = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], (len(q) - 2, len(q)))
        high = spsolve((sparse.diags(sure) + (wave / 2 / np.pi) ** 4 * bent.T @ bent).tocsc(), sure * at)
        far, i = (v.reshape(z.shape) for v in cKDTree(q).query(spots, distance_upper_bound=reach))
        on = (far < lane[1] / 2 + cell) & ~fast
        want[on] = high[i[on]] - z[on]
        fast, here = fast | on, here | np.isfinite(far)
    hard = np.zeros(z.shape, bool)
    for q in paved:
        q = np.asarray(q, float)
        i = np.searchsorted(x[0], [q[:, 0].min(), q[:, 0].max()])
        j = np.searchsorted(y[:, 0], [q[:, 1].min(), q[:, 1].max()])
        part = np.s_[j[0] : j[1] + 1, i[0] : i[1] + 1]
        if min(z[part].shape):
            hard[part] |= beside.inside(q, np.stack([x[part], y[part]], -1).reshape(-1, 2)).reshape(z[part].shape)
    here = here | hard
    here[[0, -1]] = here[:, [0, -1]] = False
    name = np.full(z.shape, -1)
    name[here] = np.arange(here.sum())
    many = int(here.sum())
    stiff = (wave / 2 / np.pi / cell) ** 4
    m, right = sparse.diags(np.where(fast[here], 1e4 * stiff, 1.0)).tocsr(), np.where(fast[here], 1e4 * stiff * want[here], 0.0)
    for dj, di in ((0, 1), (1, 0)):
        j, i = np.nonzero(here)
        three = [name[j + t * dj, i + t * di] for t in (-1, 0, 1)]
        rows = lambda pick: sparse.csr_matrix((np.concatenate([np.full(p.sum(), w) for p, w in pick]), (np.concatenate([np.nonzero(p)[0] for p, _ in pick]), np.concatenate([t[p] for t, (p, _) in zip(three, pick)]))), (len(j), many))
        by = rows([(t >= 0, w) for t, w in zip(three, (1.0, -2.0, 1.0))])
        m = m + stiff * by.T @ by
        flat = hard[j, i] & hard[j - dj, i - di] & hard[j + dj, i + di] & (three[0] >= 0) & (three[2] >= 0)
        if parted is not None:
            flat &= ~(parted[0][np.maximum(j - 1, 0), i] | parted[0][np.minimum(j, z.shape[0] - 2), i] if dj else parted[1][j, np.maximum(i - 1, 0)] | parted[1][j, np.minimum(i, z.shape[1] - 2)])
        if flat.any():
            by = rows([(flat, w) for w in (1.0, -2.0, 1.0)])
            m = m + 10 * stiff * by.T @ by
            right -= 10 * stiff * by.T @ (by @ z[here])
    z[here] += spsolve(m.tocsc(), right)


def dug(z, x, y, cell, stands, to):
    """Takes away the earth that would stand inside what is built, and nothing else: not a grain is moved beside it, or a yard would follow the houses round it. Where a square
    lies half within, its inner points go to the outer wall from within, down at the floor, and those beside it from outside, up on the ground.
    `stands`: [(outline, its two front corners last, height of its floor or None: as the ground at its front says)]; `to`: the points of the land that went to a step
    already; what is moved here is added. -> the floor each one would find by itself, and closed lines round what was dug out: what is laid there ends at the wall too."""
    ground = lambda q: nd.map_coordinates(z, [(q[:, 1] - y[0, 0]) / cell, (q[:, 0] - x[0, 0]) / cell], order=1, mode="nearest")
    out, under, top = [], np.zeros(z.shape, bool), np.full(z.shape, np.inf)
    for q, given in stands:
        q = np.asarray(q, float)
        long, middle = np.hypot(*(q[2] - q[3])), (q[2] + q[3]) / 2
        way, ahead = (q[2] - q[3]) / max(long, 1e-9), (q[3] - q[0]) / max(np.hypot(*(q[3] - q[0])), 1e-9)
        own, climbs = foot.floor(ground(middle + way * foot.along(long)[:, None] + ahead * foot.BEFORE), long)
        out.append((q, middle, way, own, own if given is None else given, climbs))
    rim = []
    for q, middle, way, _, high, climbs in out:
        part = np.s_[slice(*np.searchsorted(y[:, 0], [q[:, 1].min(), q[:, 1].max()])), slice(*np.searchsorted(x[0], [q[:, 0].min(), q[:, 0].max()]))]
        floor = lambda p: high + climbs * ((p - middle) @ way) - 0.05
        if min(z[part].shape):
            p = np.stack([x[part], y[part]], -1)
            on = beside.inside(q, p.reshape(-1, 2)).reshape(z[part].shape)
            under[part] |= on
            top[part] = np.where(on, np.minimum(top[part], floor(p)), top[part])
        # Its outer wall, a place every hand's breadth, but not where the next bay of the same row begins: between two bays there is no earth either.
        for a, b in zip(q, np.roll(q, -1, 0)):
            long = np.hypot(*(b - a))
            p = a + (b - a) * ((np.arange(max(int(long / 0.1), 1)) + 0.5) / max(int(long / 0.1), 1))[:, None]
            away = np.array([(b - a)[1], -(b - a)[0]]) / max(long, 1e-9) * (1 if beside.size_of(q) > 0 else -1)
            rim.append(np.c_[p, np.tile(away, (len(p), 1)), floor(p)])
    if not out:
        return [], []
    rim = np.concatenate(rim)
    rim = rim[~np.any([beside.inside(q, rim[:, :2] + 0.3 * rim[:, 2:4]) for q, *_ in out], axis=0)]
    high, deep = z.copy(), under & (z > top)
    j, i = np.nonzero(under & (z > top + foot.SILL))
    spots = shapely.points(x[j, i], y[j, i])
    # Bays of one row are one house.
    holes = shapely.union_all([p.buffer(0.02, join_style="mitre") for q, *_ in out if (p := shapely.Polygon(q)).is_valid and shapely.contains(p, spots).any()])
    round_them = [np.array(p.exterior.coords) for p in getattr(holes, "geoms", [holes]) if not p.is_empty]
    inner = deep & nd.binary_erosion(under, np.ones((3, 3)))
    z[inner] = top[inner]
    for c, r in [k for k in to if inner[k[1], k[0]]]:
        del to[c, r]
    if len(rim):
        near, grid, new = cKDTree(rim[:, :2]), lambda j, i: np.array([x[j, i], y[j, i]]), {}
        for j, i in np.argwhere(deep & ~inner).tolist():
            round_ = [(j + a, i + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if 0 <= j + a < z.shape[0] and 0 <= i + b < z.shape[1] and not under[j + a, i + b]]
            goes = {k: near.query(grid(*k)) for k in [(j, i), *round_]}
            # A neighbour that stands at a step already cannot come here too: then this one stays, and some earth with it.
            if any((k[1], k[0]) in to or d > 1.5 * cell for k, (d, _) in goes.items()):
                continue
            for k, (_, n) in goes.items():
                p, side = rim[n, :2], -1 if k == (j, i) else 1
                p = p + side * 0.05 * rim[n, 2:4]
                new[k[1], k[0]] = (*p, min(rim[n, 4], high[j, i]) if side < 0 else float(high[k] + (ground_at(high, p, x, y, cell) - ground_at(high, grid(*k), x, y, cell))))
        to.update(new)
    return [own for *_, own, _, _ in out], round_them


def ground_at(z, p, x, y, cell):
    return float(nd.map_coordinates(z, [[(p[1] - y[0, 0]) / cell], [(p[0] - x[0, 0]) / cell]], order=1, mode="nearest")[0])


def cell_of(recipe, how, found, wide):
    """How fine the written land is: as fine as its source has something to say, but no more than 2000 squares across."""
    if "cell_m" in recipe:
        return float(recipe["cell_m"])
    least = max(found, 2.0) if how == "measured" else max(found, 4.0) if how == "drawn" else 4.0
    return next((c for c in (2.0, 2.5, 4.0, 5.0, 8.0, 10.0) if c >= least - 1e-6 and wide / c < 1990), 10.0)


def carried(z, hole):
    """The ground in a hole out of the ground round it, as evenly bent as it can be."""
    j, i = np.nonzero(hole)
    box = np.s_[max(j.min() - 3, 0) : j.max() + 4, max(i.min() - 3, 0) : i.max() + 4]
    part, open_ = z[box], hole[box]
    index = np.arange(part.size).reshape(part.shape)
    three = np.concatenate([np.stack([v[:-2], v[1:-1], v[2:]], -1).reshape(-1, 3) for v in (index, index.T)])
    three = three[open_.ravel()[three].any(1)]
    by = sparse.csr_matrix((np.tile([1.0, -2.0, 1.0], len(three)), (np.repeat(np.arange(len(three)), 3), three.ravel())), (len(three), part.size))
    free, known_ = by[:, open_.ravel()], by[:, ~open_.ravel()]
    part[open_] = spsolve((free.T @ free).tocsc(), -free.T @ (known_ @ part[~open_]))


def land(recipe, folder, road, low, line, up, tilt, stands=(), paved=(), lane=None):
    """The bare ground as a grid of numbers, south to north and west to east; the road itself comes from the nodes. Where it was measured it is left as it was found, but for
    its steps, the earth inside buildings, and what is narrower than two squares: the foot of a wall that the survey took for ground, and with it the top of a sharp ridge.
    `up`, `tilt`: height of the road's middle on the map and its fall to the side, at every metre. `stands`: what `dug` wants to know. -> grid, how to read it, floors, its steps
    as steps.find tells them."""
    f = np.load(folder / "bare.npz")
    bare, empty, g = f["bare"], f["empty"], Grid(f["box"], float(f["cell"]))
    how, margin = known(folder), recipe.get("land_m", 700)
    lo = np.maximum(line.min(0) - margin, g.box[:2])
    hi = np.minimum(line.max(0) + margin, [g.box[0] + g.w * g.cell, g.box[1] + g.h * g.cell])
    cell = cell_of(recipe, how, g.cell, (hi - lo).max())
    if how == "measured" and cell > max(g.cell, steps.TELLS) + 1e-6 and "cell_m" not in recipe:
        print(f"  the ground is written in squares of {cell:g} m, wider than its source's {g.cell:g} m: the land is {(hi - lo).max():.0f} m wide, and it has at most 2000 squares. A smaller land_m makes them finer")
    # Its points lie on points of the source where they can: in between, heights are only a mean of two.
    first = np.array([g.box[0], g.box[3]]) + np.array([0.5, -0.5]) * g.cell
    lo, hi = first + np.ceil((lo - first) / cell) * cell, first + np.floor((hi - first) / cell) * cell
    nx, ny = (np.round((hi - lo) / cell) + 1).astype(int)
    if max(nx, ny) > 2000:
        raise SystemExit("the land is more than 2000 cells wide: make cell_m in the recipe bigger or land_m smaller")
    # As much softer as the new cells are bigger, so that no furrow becomes a wave.
    calm = nd.gaussian_filter(bare, 0.4 * np.sqrt(max(cell / g.cell, 1) ** 2 - 1))
    x, y = np.meshgrid(lo[0] + cell * np.arange(nx), lo[1] + cell * np.arange(ny))
    z = g.at(calm, np.stack([x, y], -1)) - low
    # What the laser called ground under a bridge is what is left of its deck. Inside these outlines the land lies as the road beside it does.
    for q in recipe.get("under_bridges", []):
        k = np.nonzero(beside.inside(np.asarray(q, float), np.stack([x.ravel(), y.ravel()], 1)))[0]
        spot = np.stack([x.flat[k], y.flat[k]], 1)
        i = road.place(spot)[0]
        side = ((spot - road.c[i]) * road.right[i]).sum(1)
        if not len(k) or np.abs(side).max() > 60:
            raise SystemExit(f"under_bridges: the outline at {q[0]} has no point of the land's grid in it, or lies further than 60 m from the road")
        z.flat[k] = up[i] + tilt[i] * side
    # Rebuilt since the heights were taken: a photograph shows what is there now, and the ground goes on there from what lies round it.
    for q in recipe.get("rebuilt", []):
        hole = beside.inside(np.asarray(q, float), np.stack([x.ravel(), y.ravel()], 1)).reshape(z.shape)
        if not hole.any():
            raise SystemExit(f"rebuilt: the outline at {q[0]} has no point of the land's grid in it")
        carried(z, hole)
    # Where no ground was seen for a long way, nothing is known.
    far = nd.distance_transform_edt(empty) * g.cell
    unknown = g.at(far.astype("f4"), np.stack([x, y], -1)) > 60
    near = cKDTree(line).query(np.stack([x, y], -1).reshape(-1, 2), distance_upper_bound=steps.REACH)[0].reshape(z.shape) < steps.REACH
    way = steps.spread(np.asarray(lane[0], float), 1.0) if lane else line[:1] + 1e9

    def hard(q):
        """Is it the road, the pit lane or paved?"""
        on = (road.place(q)[2] < 2) | (cKDTree(way).query(q)[0] < (lane[1] / 2 if lane else 0))
        for p in paved:
            on |= beside.inside(np.asarray(p, float), q)
        return on

    def within(outlines):
        out = np.zeros(z.shape, bool)
        for p in outlines:
            p = np.asarray(p, float)
            (i0, j0), (i1, j1) = np.maximum(((p.min(0) - lo) / cell).astype(int), 0), np.maximum(((p.max(0) - lo) / cell).astype(int) + 2, 0)
            box = np.s_[j0:j1, i0:i1]
            if min(z[box].shape):
                out[box] |= beside.inside(p, np.stack([x[box], y[box]], -1).reshape(-1, 2)).reshape(x[box].shape)
        return out

    # A slope that nobody would pave is not paved either: an outline that lies over one has another piece at its head and at its foot.
    under, steep = within(paved), np.zeros(z.shape)
    steep[near] = pieces.too_steep(np.stack([x, y], -1)[near], line, up, tilt, how)
    # What was laid anew above, the source does not know.
    asked, fresh = bare - low, [np.asarray(q, float) for q in recipe.get("under_bridges", []) + recipe.get("rebuilt", [])]
    for q in fresh:
        (i0, j1), (i1, j0) = np.clip(g.pixel(np.array([q.min(0), q.max(0)])).astype(int) + [[-1, 2], [2, -1]], 0, [g.w, g.h])
        jj, ii = np.mgrid[j0:j1, i0:i1]
        p = g.metres(np.stack([ii, jj], -1)).reshape(-1, 2)
        k = beside.inside(q, p)
        asked[jj.ravel()[k], ii.ravel()[k]] = nd.map_coordinates(z, [(p[k, 1] - lo[1]) / cell, (p[k, 0] - lo[0]) / cell], order=1, mode="nearest")
    source = lambda q: g.at(asked, q), g.cell

    def steps_of(z):
        to, found, unclear = steps.find(z, cell, lo, near & ~unknown, hard, source)
        slopes = steps.banks(z, cell, lo, nd.binary_dilation(under, iterations=2) & near & ~unknown, steep, found, source)
        return {(c, r): v for c, r, *v in to}, found, slopes, unclear

    if how == "measured":
        # A ridge of a single point is the foot of a concrete wall or a hedge that the survey took for ground: squares would make a row of beads of it.
        z = np.where(z - (flat := nd.grey_opening(z, 2)) > 0.1, flat, z)
        # A single point deeper than all eight round it is a shaft or a fault; a ditch goes on.
        round_ = nd.minimum_filter(z, footprint=np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]))
        z = np.where(round_ - z > 0.1, round_, z)
    else:
        # What is paved becomes level, but on each side of a step by itself: so the steps are looked for first.
        _, found, slopes, _ = steps_of(z)
        level = [q for p in paved for q in on_one_level(p, found + slopes)]
        met(z, x, y, cell, road, up, tilt, lane, float(recipe.get("wave_height_m", 150)), level, float(recipe.get("crown", CROWN)), steps.parted(found + slopes, cell, lo, z.shape))
    to, found, slopes, unclear = steps_of(z)
    found, free = found + slopes, set()
    for one in slopes:
        more, fades = steps.shaped(z, cell, lo, one, to)
        to, free = to | more, free | fades
    # What is left of a drop under paving is a ramp. The pit lane is paved too, whether somebody drew it or not.
    if lane:
        q = np.stack([x, y], -1)[near]
        under[near] |= cKDTree(way).query(q)[0] < lane[1] / 2
    # A strip of one or two points has nothing to be even with but the ground beside it.
    under = nd.binary_opening(under & ~unknown, np.ones((3, 3)))
    z, to = steps.calmed(z, cell, lo, to, found, under, steep, free)
    # Last of all what is built: the edge of the earth it takes away is no step of the ground.
    floors, round_them = dug(z, x, y, cell, [(q, None if h is None else h - low) for q, h in stands], to)
    bottom = float(np.floor(z.min()))
    step = max(0.01, (float(z.max()) - bottom) / 65000)
    out = np.where(unknown, UNKNOWN, np.round((z - bottom) / step)).astype("<u2")
    edges = {"points": [[c, r, *np.round(v, 3).tolist()] for (c, r), v in to.items()], "steps": [q | {k: np.round(q[k], 3).tolist() for k in ("line", "whole") if k in q} | {"lean": round(q["lean"], 2)} for q in found],
             "unclear": [np.round(q, 1).tolist() for q in unclear], "dug": [np.round(q, 3).tolist() for q in round_them]}
    return out, {"at": lo, "cell": cell, "columns": int(nx), "rows": int(ny), "low": bottom, "step": step}, floors, edges
