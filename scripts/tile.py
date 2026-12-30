"""One tile of a long road: brings everything it is made of into its folder, and says on one page what is to do. And looks whether tiles cover the road, and whether what was made keeps to the cuts.

All places in a tile's folder are the tile's own metres: those of the road's map less the tile's `zero`, whole hundreds of metres, so that numbers stay small and the squares of the ground lie on the
same lattice in all tiles."""

import json
import xml.etree.ElementTree as xml

import laspy
import numpy as np
import pyproj
from scipy.spatial import cKDTree

import ground
import seam
import squares
from way import Owner, inside, length

CLOSE = 90.0  # metres from the road: all laser points, and the photo
OVER = 150.0  # metres of the road beyond a cut that a worker sees, but does not make
POINT = {"x": "f4", "y": "f4", "z": "f4", "light": "u2", "kind": "u1", "strip": "u2", "last": "u1"}


def lines(way, t, over=0.0):
    """The tile's stretches of the road, a row a metre: [(metres that only grow, places)], `over` metres longer at each cut."""
    out = []
    for a, b in t["road"]:
        m = np.arange(np.ceil(a - over), a + length(way, a, b) + over + 0.5)
        if not way.closed:
            m = m[(m >= 0) & (m <= way.long)]
        out.append((m, way.at(m)))
    return out


def fetch(way, name):
    t = way.tile(name)
    folder, zero = way.folder / name, np.array(t["zero"], float)
    folder.mkdir(parents=True, exist_ok=True)
    line = np.concatenate([p for _, p in lines(way, t, OVER)])

    # --- the ground, on the lattice that all tiles share ---
    from way import load_squares

    lo, hi = np.array(t["box"][:2], float), np.array(t["box"][2:], float)
    corners = np.array([[x, y] for x in np.arange(lo[0], hi[0] + 1, 200) for y in np.arange(lo[1], hi[1] + 1, 200)])
    corners = corners[cKDTree(line).query(corners)[0] < way.land + 300]
    grid = squares.on_lattice(lo, hi, 1.0)
    z = squares.terrain(load_squares(way, "heights", corners, 150), grid, way.zero, float(way.about["heights"].get("unit_m", 1.0)))
    np.savez_compressed(folder / "heights.npz", z=z, box=grid.box - np.r_[zero, zero], cell=1.0, fine=True, how="measured")
    print(f"ground: {grid.w} x {grid.h} m, {np.nanmin(z):.1f} to {np.nanmax(z):.1f} m, {100 * np.isfinite(z).mean():.0f} % of the box known")

    # --- the open map and the houses ---
    known = squares.known_here(way.map_squares(), way.store / "map")
    flat, here = way.flat(known), []
    turn = pyproj.Transformer.from_crs(4326, way.about["crs"], always_xy=True)
    for k, e in known.items():
        if k in flat:
            q = flat[k]
            if (q.max(0) > lo).all() and (q.min(0) < hi).all():
                here.append({"type": "way", "id": e["id"], "tags": e.get("tags", {}), "nodes": e.get("nodes", []), "points": (q - zero).round(2).tolist()})
        elif e["type"] == "node" and e.get("tags"):
            p = np.array(turn.transform(e["lon"], e["lat"])) - way.zero
            if (p > lo).all() and (p < hi).all():
                here.append({"type": "node", "id": e["id"], "tags": e["tags"], "at": (p - zero).round(2).tolist()})
        elif e["type"] == "relation" and e.get("bounds"):
            here.append({"type": "relation", "id": e["id"], "tags": e.get("tags", {}), "members": [[m["ref"], m.get("role", "")] for m in e.get("members", []) if m["type"] == "way"]})
    ways = {e["id"] for e in here if e["type"] == "way"}
    here = [e for e in here if e["type"] != "relation" or any(m in ways for m, _ in e["members"])]
    (folder / "map.json").write_text(json.dumps({"credit": "(c) OpenStreetMap contributors, ODbL 1.0", "elements": here}, separators=(",", ":")))
    print(f"open map: {len(here)} things")
    if "houses" in way.about:
        found = houses(way, line, lo, hi, zero)
        (folder / "houses.json").write_text(json.dumps(found, separators=(",", ":")))
        print(f"houses: {len(found)}")

    # --- photo and laser along the road ---
    photo = squares.Photo(way.about["photo"], way.store / "photo")
    blocks = photo.blocks(line + way.zero, CLOSE + 5)
    photo.fetch(blocks)
    if "laser" in way.about:
        laser(way, t)
        parts = [dict(np.load(f)) for f in sorted((folder / "laser").glob("*.npz"))]
        p = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        np.savez(folder / "points.npz", **p)
        near = np.concatenate([q for _, q in lines(way, t)]) - zero
        d = cKDTree(np.stack([p["x"], p["y"]], 1)[::3]).query(near)[0]
        print(f"laser: {len(p['x']) / 1e6:.1f} million points; {100 * (d < 1.5).mean():.1f} % of the road's metres have some")

    # --- the road, its cuts and the page ---
    rows = [np.c_[m if not way.closed else np.mod(m, way.long), p - zero, np.full(len(m), k), inside(way, m % way.long if way.closed else m, t["road"])] for k, (m, p) in enumerate(lines(way, t, OVER))]
    np.savetxt(folder / "line.csv", np.concatenate(rows), "%.2f,%.3f,%.3f,%d,%d", header="metre,east,north,stretch,own", comments="")
    seams = json.loads(way.seams_file.read_text()) if way.seams_file.is_file() else {}
    mine = {k: moved(seams[k], zero) for k in t["seams"] if k in seams}
    (folder / "seams.json").write_text(json.dumps(mine))
    (folder / "TILE.md").write_text(page(way, t, mine, blocks))
    print(f"{folder / 'TILE.md'}: read it first")


def moved(one, zero):
    out = json.loads(json.dumps(one))
    out["at"] = (np.array(one["at"]) - zero).round(4).tolist()
    for s in out["strands"]:
        r = np.array(s["rows"])
        r[:, 1:3] -= zero
        s["rows"] = r.round(4).tolist()
    return out


def laser(way, t):
    """The points round the road, square by square. A survey's file is large and holds little of the road: it is cut once for every tile that needs it, and then taken away."""
    a, close = way.about["laser"], CLOSE
    side = float(a.get("side_m", 1000))
    need = lambda u: {q: np.concatenate([p for _, p in lines(way, u, OVER)]) for q in squares.touched(np.concatenate([p for _, p in lines(way, u, OVER)]) + way.zero, close, side)}
    name = lambda q: squares.address("{e}_{n}", q, side)
    others = [(u, need(u)) for u in way.tiles()]
    for q in need(t):
        if (way.folder / t["id"] / "laser" / f"{name(q)}.npz").is_file():
            continue
        with squares.alone(way.store / "laser" / f"{name(q)}.lock"):  # a neighbour's worker may want the same file at the same time
            if (way.folder / t["id"] / "laser" / f"{name(q)}.npz").is_file():
                continue
            url = squares.address(a["squares"], q, side)
            file = squares.load(url, way.store / "laser" / url.rsplit("/", 1)[-1])
            want = [(u, n[q], []) for u, n in others if q in n and not (way.folder / u["id"] / "laser" / f"{name(q)}.npz").is_file()]
            trees = [cKDTree(line) for _, line, _ in want]
            with laspy.open(file) as r:
                own = pyproj.CRS.from_user_input(a.get("crs", way.about["crs"]))
                turn = None if own == pyproj.CRS.from_user_input(way.about["crs"]) else pyproj.Transformer.from_crs(own, way.about["crs"], always_xy=True)
                for part in r.chunk_iterator(2_000_000):
                    x, y = np.asarray(part.x), np.asarray(part.y)
                    if turn:
                        x, y = turn.transform(x, y)
                    xy = np.stack([x, y], 1) - way.zero
                    for (u, _, out), tree in zip(want, trees):
                        lo, hi = tree.mins - close, tree.maxes + close
                        k = np.flatnonzero(((xy > lo) & (xy < hi)).all(1))
                        k = k[np.isfinite(tree.query(xy[k], distance_upper_bound=close, workers=2)[0])]
                        if len(k):
                            c = xy[k] - np.array(u["zero"], float)
                            out.append({"x": c[:, 0], "y": c[:, 1], "z": np.asarray(part.z)[k] * float(a.get("unit_m", 1.0)), "light": np.asarray(part.intensity)[k],
                                        "kind": ground.by_name(np.asarray(part.classification)[k].astype("u1"), a.get("kinds")), "strip": np.asarray(part.point_source_id)[k],
                                        "last": np.asarray(part.return_number)[k] >= np.asarray(part.number_of_returns)[k]})
            for u, _, out in want:
                folder = way.folder / u["id"] / "laser"
                folder.mkdir(parents=True, exist_ok=True)
                p = {k: (np.concatenate([o[k] for o in out]) if out else np.zeros(0)).astype(kind) for k, kind in POINT.items()}
                np.savez(folder / f"{name(q)}.part.npz", **p)
                (folder / f"{name(q)}.part.npz").rename(folder / f"{name(q)}.npz")
            file.unlink()
            print(f"  {name(q)}: cut for {', '.join(u['id'] for u, *_ in want)}", flush=True)


def houses(way, line, lo, hi, zero):
    """Houses with their roofs, out of the survey's CityGML: outline on the ground, kind of roof, every piece of the roof as it stands in the air. Each once, with the tile it belongs to."""
    a = way.about["houses"]
    side = float(a.get("side_m", 1000))
    owner, out, near = Owner(way), [], cKDTree(line)
    for q in squares.touched(line + way.zero, way.land, side):
        kept = way.store / "houses" / f"{squares.address('{e}_{n}', q, side)}.json"
        with squares.alone(kept.with_suffix(".lock")):
            if not kept.is_file():
                url = squares.address(a["squares"], q, side)
                file = squares.load(url, way.store / "houses" / url.rsplit("/", 1)[-1])
                part = kept.with_suffix(".part")
                part.write_text(json.dumps(citygml(file), separators=(",", ":")))
                part.rename(kept)
                file.unlink()
        for h in json.loads(kept.read_text()):
            g = np.array(h["ground"], float)[:, :2] - way.zero
            middle = (g.min(0) + g.max(0)) / 2
            if (middle > lo).all() and (middle < hi).all() and near.query(middle)[0] < way.land:
                k = int(owner.of(middle[None])[0])
                move = lambda r: (np.array(r, float) - np.r_[way.zero + zero, 0]).round(2).tolist()
                out.append(h | {"ground": move(h["ground"]), "roofs": [move(r) for r in h["roofs"]], "tile": owner.names[k] if k >= 0 else None})
    return out


def citygml(file):
    """Buildings of a CityGML file of the second level (LoD2), whatever the numbers of its version."""
    bare = lambda tag: tag.rsplit("}", 1)[-1]
    ring = lambda e: [np.array(p.text.split(), float).reshape(-1, 3).round(3).tolist() for p in e.iter() if bare(p.tag) == "posList" and p.text]
    out = []
    for _, e in xml.iterparse(file):
        if bare(e.tag) not in ("Building", "BuildingPart"):
            continue
        one = {"ground": None, "roofs": [], "kind": None, "roof": None}
        for c in e.iter():
            what = bare(c.tag)
            if what == "GroundSurface" and one["ground"] is None:
                r = ring(c)
                one["ground"] = r[0] if r else None
            elif what == "RoofSurface":
                one["roofs"] += ring(c)
            elif what in ("function", "roofType") and c.text and c.text.strip():
                one["kind" if what == "function" else "roof"] = c.text.strip()
        if one["ground"] and one["roofs"]:
            out.append(one)
        e.clear()
    return out


def page(way, t, seams, blocks):
    """What the worker reads first. Everything on it follows from the road's files; nothing is meant for one place."""
    w, h = t["box"][2] - t["box"][0], t["box"][3] - t["box"][1]
    told = lambda e: f"{e['from']:.0f}" + (f" to {e['to']:.0f}" if e["to"] - e["from"] > 5 or e["to"] < e["from"] else "")
    big, small = [e for e in t["there"] if not e["small"]], [e for e in t["there"] if e["small"]]
    cut = []
    for k, one in seams.items():
        other = [u for u in t["beside"] if k in way.tile(u)["seams"]]
        cut.append(f"- **{k}**, towards {', '.join(other)}: " + "; ".join(f"{'metre ' + format(s['metre'], '.2f') if s['driven'] else 'beside it (' + str(s['kind']).replace('_', ' ') + ')'}, " + seam.said(s).split(': ', 1)[1] for s in one["strands"]))
    nl = "\n"
    return f"""# Tile {t['id']} of {way.id}

{t['long_m']} m of road: metres {', '.join(f'{a:.2f} to {b:.2f}' for a, b in t['road'])} of {way.long:.0f}. Its ground and everything on it out to {way.land:.0f} m from the road, {w} x {h} m in all.
How tiles are made: `references/long-tile.md`, and why: `references/long.md`. Take it before you begin (`way.py take {way.id} {t['id']} --who NAME`), and nobody else gets it.

## Fixed: nobody changes this
- The map: {way.about['crs']} less {way.zero.astype(int).tolist()} is the road's map; less {t['zero']} more is this tile's. All files here are in the tile's metres; heights are the survey's.
- The metres of the road, `line.csv`. A thing beside the road is told by that metre in every tile.
- The cuts, `seams.json`. Within {seam.HELD} m of a cut the road's place, height, fall and lines are given, a row a metre; over {seam.RUN} m more your own road runs into them (`seam.hold`).
{nl.join(cut) or '- not measured yet: run `seams` first'}
- The ground's lattice: points at whole metres of this map and a half, as in `heights.npz`. Within 30 m of a cut its heights stay as they are there.
- What is yours: every place whose nearest metre of the road is yours (`way.Owner`). A thing that stands across the line belongs to the tile of its middle. Beyond a cut you see {OVER:.0f} m of the neighbour's data, to look at.
{'- Your ground also meets that of ' + ', '.join(t['meets']) + ', without a cut: there the lattice alone is the seam, and nobody changes a height within 30 m of the line between you.' if t['meets'] else ''}
## Here
| File | What |
|---|---|
| `heights.npz` | bare ground, a height a metre, without the decks of bridges |
| `points.npz` | laser points within {CLOSE:.0f} m of the road: x, y, z, light, kind (by the standard; {ground.OBJECT} is "something stands there": trees, cars, rails, decks), strip, last |
| `{way.store / 'photo'}` | the photo, {len(blocks)} blocks of {squares.Photo.POINTS * way.about['photo']['cell_m']:.0f} m; `squares.Photo(way.about["photo"], way.store / "photo").at(places + way.zero + zero)` gives colours |
| `map.json` | the open map: streets, waters, woods, barriers, signs, with their words |
| `houses.json` | houses with every piece of their roofs, and whose they are |
| `line.csv` | the road's middle by the open map, a row a metre: metre, east, north, which stretch, own or the neighbour's. A first guess, up to some metres beside the truth |
| `road.csv`, `lines.csv` | written by `way.py road {way.id} {t['id']}`: the road after its own paint, a row a metre, and what is painted along it. `road_*.jpg` show whether it worked |

## On the way
{nl.join(f"- {told(e)}: {e['say']}" for e in big) or '- nothing but road'}
{('Small: ' + '; '.join(f"{told(e)} {e['say']}" for e in small) + '.') if small else ''}

## Done when
`way.py check {way.id} {t['id']}` finds nothing, and you have looked at the whole tile from the driver's seat, in both directions over each cut. Then `way.py done {way.id} {t['id']} --who NAME --say "what is guessed"`.
"""


# --- does it all hold ------------------------------------------------------------------------------------------------
def check(way, name=None):
    bad, tiles = [], way.tiles()
    told = json.loads(way.tiles_file.read_text())
    s = np.arange(0.5, way.long, 1.0)
    count = np.sum([inside(way, s, t["road"]) for t in tiles], 0)
    if (count != 1).any():
        bad.append(f"{(count != 1).sum()} metres of the road have no tile or two, the first at {s[count != 1][0]:.0f}")
    for t in tiles:
        if max(t["box"][2] - t["box"][0], t["box"][3] - t["box"][1]) > way.most:
            bad.append(f"{t['id']} is larger than {way.most:.0f} m")
        q = np.concatenate([p for _, p in lines(way, t)])
        if (q.min(0) - way.land < np.array(t["box"][:2]) - 0.01).any() or (q.max(0) + way.land > np.array(t["box"][2:]) + 0.01).any():
            bad.append(f"{t['id']}: its box does not hold its ground")
        if np.mod(t["zero"], 100).any():
            bad.append(f"{t['id']}: its zero is no whole hundred metres")
    sides = {c["id"]: [t["id"] for t in tiles if c["id"] in t["seams"]] for c in told["seams"]}
    for k, v in sides.items():
        if len(v) != 2:
            bad.append(f"cut {k} has {len(v)} tiles beside it, not two")
    # Whose is the ground: every place near the road has one owner, and that owner's box holds it.
    owner, rng = Owner(way), np.random.default_rng(1)
    p = way.at(rng.uniform(0, way.long, 200_000)) + rng.uniform(-way.land, way.land, (200_000, 2))
    k = owner.of(p)
    boxes = np.array([t["box"] for t in tiles], float)
    out = (k >= 0) & ~((p >= boxes[k, :2]) & (p <= boxes[k, 2:])).all(1)
    if out.any():
        bad.append(f"{out.sum()} of {(k >= 0).sum()} places lie outside the box of the tile they belong to")
    if not way.seams_file.is_file():
        bad.append("the cuts are not measured: run 'seams'")
        seams = {}
    else:
        seams = json.loads(way.seams_file.read_text())
        for c in told["seams"]:
            if c["id"] not in seams or np.hypot(*(np.array(seams[c["id"]]["at"]) - c["at"])) > 0.01:
                bad.append(f"cut {c['id']} was moved or is new, and not measured: run 'seams --only {c['id']}'")
    for t in tiles if name is None else [way.tile(name)]:
        file = way.folder / t["id"] / "road.csv"
        if file.is_file():
            bad += [f"{t['id']}: {w}" for w in kept(way, t, seams, np.loadtxt(file, delimiter=",", skiprows=1, ndmin=2))]
        elif name:
            bad.append(f"{name}: {file} is not there yet: the finished road, a row a metre: metre, east, north, up, tilt")
    for w in bad:
        print("  " + w)
    print(f"{len(tiles)} tiles, {len(sides)} cuts: " + ("all right" if not bad else f"{len(bad)} things are not right"))
    return not bad


def kept(way, t, seams, rows):
    """Does a finished road run through its cuts as they were given? `rows`: metre, east, north (the tile's metres), up, tilt."""
    bad = []
    for k in t["seams"]:
        for s in seams.get(k, {}).get("strands", []):
            if not s["driven"]:
                continue
            r = np.array(s["rows"])
            d = rows[:, 0] - s["metre"]
            d = (d + way.long / 2) % way.long - way.long / 2 if way.closed else d
            on = np.abs(d) <= seam.HELD
            if on.sum() < seam.HELD * 0.8:
                bad.append(f"cut {k}: only {on.sum()} rows of the road lie within {seam.HELD} m of metre {s['metre']:.2f}")
                continue
            at = lambda i: np.interp(d[on], r[:, 0], r[:, i])
            aside = np.hypot(rows[on, 1] + t["zero"][0] - at(1), rows[on, 2] + t["zero"][1] - at(2)).max()
            up, tilt = np.abs(rows[on, 3] - at(3)).max(), np.abs(rows[on, 4] - at(4)).max()
            if aside > 0.002 or up > 0.002 or tilt > 0.0005:
                bad.append(f"cut {k}, metre {s['metre']:.0f}: the road lies {1000 * aside:.0f} mm beside the given one, {1000 * up:.0f} mm higher or lower, its fall is {100 * tilt:.2f} % another")
    return bad
