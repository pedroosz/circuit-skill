"""new: from a place to a recipe. Looks for a race track in the open map, lists its laps, says which open surveys and pictures
are known there, and writes a recipe that `fetch` can use at once."""

import json
import re
import tomllib
from pathlib import Path

import numpy as np

import asked
import ground
import sources
from beside import inside
import raster
from limits import MOST, why_not
from raster import get
from road import even
from shape import crosses, meets
from write import text


def known(kind, at):
    lat, lon = at
    all_of = tomllib.loads((Path(__file__).parent / "surveys.toml").read_text())
    return [s for s in all_of.get(kind, []) if s["box"][0] <= lon <= s["box"][2] and s["box"][1] <= lat <= s["box"][3]]


def besides(s):
    """What a survey has to say of its files that they do not say themselves, as lines for the recipe's [laser]."""
    kinds = ", ".join(f"{k} = {text(v)}" for k, v in s.get("kinds", {}).items())
    return (f"\ncrs = {text(s['crs'])}" if "crs" in s else "") + (f"\nkinds = {{ {kinds} }}" if kinds else "")


def surveys_in(index, folder, line):
    """The surveys of a list whose outline holds the whole lap, the newest first: [(year, name, address)]. `line` is lat, lon."""
    file = folder / "surveys.geojson"
    if not file.exists():
        file.write_bytes(get(index))
    found = []
    p = np.asarray(line)[:, ::-1]
    for f in json.loads(file.read_text())["features"]:
        g = f["geometry"]
        if not g:
            continue
        for part in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            rim = np.asarray(part[0], float)[:, :2]
            if (rim.min(0) < p.max(0)).all() and (rim.max(0) > p.min(0)).all() and inside(rim, p).mean() > 0.97:
                name = f["properties"]["name"]
                year = max((int(y) for y in re.findall(r"(?:19|20)\d\d", name)), default=0)
                found.append((year, name, f["properties"]["url"]))
                break
    return sorted(found, reverse=True)


def begin(lap, pit):
    """A likely place for the start line: on the longest straight, beside the pit lane if the map has one."""
    q = lap[:-1]
    t = np.roll(q, -1, 0) - q
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(*t.T[::-1]) - np.roll(np.arctan2(*t.T[::-1]), 1))))))
    if pit is not None and len(pit):
        middle = pit[int(np.searchsorted(np.r_[0, np.cumsum(np.hypot(*np.diff(pit, axis=0).T))], sources.length(pit) / 2))]
        return q[int(np.hypot(*(q - middle).T).argmin())]
    best, k0 = (0, 0), 0
    long = np.hypot(*t.T)
    n = len(q)
    for k in range(2 * n):
        if turn[k % n] > 6:
            k0 = k
        run = long[np.arange(k0, min(k, k0 + n - 1) + 1) % n].sum()
        if run > best[0]:
            best = (run, (k0 + k) // 2 % n)
    return q[best[1]]


def files_in(survey, degrees):
    """The addresses of a survey's files round the lap, asked from its server."""
    south, west = degrees.min(0) - 0.001
    north, east = degrees.max(0) + 0.001
    try:
        got = json.loads(get(survey["files"].format(south=south, west=west, north=north, east=east)))["features"]
    except (SystemExit, ValueError, KeyError) as e:
        print(f"laser: {survey['name']}: its server gave no list ({e})")
        return []
    return sorted({f["properties"][survey["field"]] for f in got if f["properties"].get(survey["field"])})


def new(name, at, called, work, recipes):
    file = Path(name) if name.endswith(".toml") else recipes / f"{name}.toml"
    name = file.stem
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise SystemExit("the name of a recipe: small letters, numbers and _ only")
    if file.exists():
        raise SystemExit(f"{file} is there already; change it by hand, or take it away first")
    try:
        lat, lon = (float(v) for v in at.split(","))
        assert -85 < lat < 85 and -180 <= lon <= 180
    except (ValueError, AssertionError):
        raise SystemExit("--at wants two numbers in degrees, latitude first: --at 47.12,8.55")
    folder = work / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "race.json").unlink(missing_ok=True)
    recipe = {"id": name, "where": [lat, lon], "start": [lat, lon]}
    place = sources.Place(recipe["where"])
    ways, found, track = sources.list_laps(recipe, place, folder)
    _, karts, kart_track = sources.list_laps({**recipe, "kart": True}, place, folder)
    kart = not found and bool(karts)
    if kart:
        found, track = karts, kart_track
    elif karts:
        print(f"there is a kart track too, {sources.length(karts[0]):.0f} m: kart = true in the recipe takes that one")
    if not found:
        bits = sum(sources.length(place.line(g)) for g, _ in ways)
        raise SystemExit(f"the open map has {'pieces of race track, ' + format(bits, '.0f') + ' m, but no closed lap' if ways else 'no race track'} within 3 km of {lat:.4f}, {lon:.4f}. "
                         "Try the exact middle of the circuit; if the map does not know it, write the recipe yourself, `id`, `name`, `where`, `start` (references/recipe.md), and give the lap by hand: rough_line = [[lat, lon], ...]")
    why, here = [], sources.aside(np.zeros(2), found[0]) < sources.ON_ROAD
    for l in found:
        long, wide = sources.length(l), np.ptp(l, axis=0).max()
        why.append(why_not(long, wide) or (
                   "crosses itself at one height, which these tools cannot make" if (crosses(l[:-1]) or meets(even(l[:-1]))) and not (MOST["levels"] and sources.on_two_levels(ways, place, l)) else ""))
    fits = [k for k in range(len(found)) if not why[k]]
    if not fits:
        for k in range(len(found)):
            sources.say_lap(k, found, track, 0, place, f"  ({why[k]})")
        raise SystemExit("none of these laps can be built")
    # On a road: the longest lap of that track. Anywhere else: the longest of all.
    best = min(fits, key=lambda k: (here and track[k] != 0, -sources.length(found[k])))
    lap = found[best]
    pit = sources.pit_way(ways, lap, place)
    degrees = np.stack(place.to_degrees.transform(*lap.T)[::-1], 1)
    middle = degrees.min(0) / 2 + degrees.max(0) / 2
    start = np.array(place.to_degrees.transform(*begin(lap, pit))[::-1])
    # The start line picks the track from now on: numbers as `fetch` will count them.
    longest = {t: max(sources.length(l) for l, u in zip(found, track) if u == t) for t in track}
    order = sorted(range(len(found)), key=lambda k: (track[k] != track[best], -longest[track[k]]))
    found, track, why = ([v[k] for k in order] for v in (found, track, why))
    best = order.index(best)
    print(f"laps in the open map{' (kart track)' if kart else ''}:")
    for k in range(len(found)):
        sources.say_lap(k, found, track, best, place, "  <- taken" if k == best else f"  ({why[k]})" if why[k] else "")
    if len(set(track)) > 1:
        print("not the track you mean? Take the recipe away and give --at a place on its road, as it stands behind the lap")

    laser, picture, given = [], [], []
    for s in known("laser", middle):
        if "index" in s:
            for year, survey, url in surveys_in(s["index"], folder, degrees)[:4]:
                laser.append((f'tiles = "{url}"' + besides(s), f"{s['name']}: {survey}", s["licence"]))
        elif "tiles" in s:
            laser.append((f'tiles = "{s["tiles"]}"' + besides(s), s["name"], s["licence"]))
        elif "files" in s:
            urls = files_in(s, degrees)
            if urls:
                laser.append(("files = [\n" + "".join(f'    "{u}",\n' for u in urls) + "]" + besides(s), f"{s['name']}, {len(urls)} file{'s' * (len(urls) > 1)}", s["licence"]))
        else:
            print(f"laser by hand: {s['name']}: {s['by_hand']}; {s['licence']}" + (f"; beside the folder write under [laser]:{besides(s)}" if besides(s) else ""))
    for s in known("photo", middle):
        # A box round a country takes in its neighbours: only a server that shows something here is one.
        if "wms" in s and not (seen := raster.shows(s, place, lap)):
            print(f"picture: {s['name']} {'does not answer' if seen is None else 'shows nothing here'}: left out")
            continue
        picture.append((f'satellite = "{s["satellite"]}"' if "satellite" in s else f'wms = "{s["wms"]}"\nlayer = "{s["layer"]}"\ncell_m = {s["cell_m"]}', s["name"], s["licence"]))
    # Where no laser is known, a survey's terrain model that answers place by place. It has to know the lap itself: a box round a country takes in its neighbours.
    heights = []
    for s in known("heights", middle) if not laser else ():
        try:
            grain = asked.Server(s["ask"], place).grain(lap)
        except SystemExit as e:
            print(f"heights: {s['name']} does not answer ({e}): left out")
            continue
        if ground.how(grain) == "rough":
            print(f"heights: {s['name']} {f'has only cells of about {grain:.0f} m here, no better than the world' + chr(39) + 's own' if np.isfinite(grain) else 'knows none here'}: left out")
        else:
            heights.append((f'ask = "{s["ask"]}"', s["name"] + ("" if ground.how(grain) == "measured" else f", cells of about {grain:.0f} m"), s["licence"]))
    if not laser and not heights:
        print('heights: no terrain model known here, so the world\'s 30 m heights are taken: the pits and yards will be a guess. Look for a finer one first: references/data.md, "Where to look"')
    for what, those in (("laser", laser), ("heights", heights), ("picture", picture)):
        for k, (_, who, licence) in enumerate(those):
            print(f"{what}{' (taken)' if k == 0 and not (what == 'picture' and laser and picture and 'satellite' in picture[0][0]) else ''}: {who}; {licence}")
        if not those and what != "heights":
            print(f"{what}: none known here; see references/data.md, \"More data\"")
    block = lambda title, those: "\n".join((f"[{title}]\n{q[0]}" if k == 0 else f"# or, {q[1]}:\n# " + q[0].replace("\n", "\n# ")) for k, q in enumerate(those))
    # Beside a laser a picture with points of 2 m says nothing new.
    spare = bool(laser) and bool(picture) and "satellite" in picture[0][0]
    given = laser[:1] + heights[:1] + ([] if spare else picture[:1])
    parts = [
        "# One circuit. Everything that a person has to say about it stands here; what is cured by hand comes from the page.\n"
        "# No real name of a circuit, a bend, a sponsor or an event, here or in the file's name.",
        f"id = {text(name)}\nname = {text(called or name.replace('_', ' ').title())}\nsay = \"\"                          # one line about it\nmade_by = \"\"",
        f"where = [{middle[0]:.5f}, {middle[1]:.5f}]      # latitude, longitude: somewhere in the middle; the map's zero\n"
        f"start = [{start[0]:.5f}, {start[1]:.5f}]      # the start line: a guess, look at the page and put it right\n"
        f"lap = {best}                           # which of the laps that `fetch` lists\n"
        + ("kart = true\n" if kart else "") + "# reverse = true                  # if one drives it the other way round",
        "close_m = 90                      # all points so near to the road\nland_m = 700                      # and thin ones so far round it",
        block("laser", laser) or "# [laser]                         # none known: folder = \"..\" with .laz files, or tiles = \"../ept.json\"",
        ("# " + block("photo", picture).replace("\n", "\n# ") if spare else block("photo", picture)) or "# [photo]                         # none known: file = \"..tif\", or wms = \"..\" and layer = \"..\"",
        block("heights", heights) or "# [heights]                       # " + ("the laser's are better" if laser else "none known: ask = \"https://../MapServer\", folder = \"..\" with GeoTIFFs, or contours = \"..\""),
        "[grid]                            # the painted places in front of the line: a guess\nfirst_m = 6\ngap_m = 8\nside_m = 3",
        "\n\n".join(f"[[sources]]\nwhat = {text(('Laser: ' if q in laser else 'Heights: ' if q in heights else 'Picture: ') + q[1])}\nlicence = {text(q[2])}" for q in given if "satellite" not in q[0]) or "# [[sources]]\n# what = \"..\"\n# licence = \"..\"",
    ]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("\n\n".join(parts) + "\n")
    print(f"{file}: read it and put it right, then: circuit.py fetch {name if file.parent == recipes else file}")
