#!/usr/bin/env python3
"""Makes a circuit out of open data of a real place.

    circuit.py new    NAME --at LATITUDE,LONGITUDE    looks what there is at a place and writes a recipe
    circuit.py fetch  RECIPE     brings laser points, pictures, heights, and asks the map where the lap is
    circuit.py trace  RECIPE     finds road, kerbs, run-off, walls, trees, buildings and says how sure it is
    circuit.py crossings RECIPE  everything that passes over the lap and under it, its own bridges and tunnels, with a picture of each; writes down the sure ones by itself, NAME.crossings.toml
    circuit.py photos RECIPE     brings open photographs of the place from the ground, to look at; --ask "WORDS; OTHER WORDS" looks for more
    circuit.py look   RECIPE     makes one page to look at it all and to correct it by hand
    circuit.py models RECIPE     makes the models that only this place has, out of recipes/ID.models, and lays each beside its photographs
    circuit.py ready  RECIPE     are the three steps done: 1 gathered, 2 parsed, 3 inventory?
    circuit.py build  RECIPE     makes the Blender file, in the work folder or --out FILE, once they are done and the road is good; --anyway for a try-out

What `build` does, one by one:

    circuit.py write  RECIPE     puts road, ground and all that stands there together
    circuit.py check  RECIPE     is the finished road even, does it lie on the photo's edges and the laser's points, is the ground right; --at FROM,TO draws that stretch of the lap
    circuit.py tint   RECIPE     the bare land's colours and what grows on it, out of the photo
    circuit.py blend  RECIPE     the live Blender file out of all that

RECIPE is a file, or just NAME for ./recipes/NAME.toml. What is fetched and worked out goes to --work FOLDER.
CIRCUIT_RECIPES and CIRCUIT_WORK in the environment name other folders for good.
See ../references/commands.md."""

import argparse
import difflib
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The threads of numpy wait for each other with full power: on a machine that has other work, many are slower than few.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
RECIPES = Path(os.environ.get("CIRCUIT_RECIPES", "recipes")).expanduser()


KNOWN = set("""areas_m areas_to_the_road bank bridge built cell_m close_m crown drawn earth edge edges_are_right excuse far_trees grid guesses heights hills houses_m id kart kerb_colours
    kerb_look kerbs land_m lap laser least_tree_m line_m made_by metres name narrowest_m no_repairs node_m nothing over photo reach_m rebuilt reverse rough_line rough_pit
    round_walls_m say sectors_m seed shrubs skyline_m smooth_height_m smooth_m sources stand_in start surface tint town_m town_not_at town_not_inside trees tunnel under_bridges
    utc_offset wave_height_m wave_m where widest_m width_m widths""".split())
PARTS = {"edge": {"side", "line"}, "excuse": {"what", "side", "along", "at", "why"}, "sources": {"what", "licence"}, "grid": {"slots", "first_m", "gap_m", "side_m", "pole"}}


def read_recipe(name):
    file = Path(name) if name.endswith(".toml") else RECIPES / f"{name}.toml"
    if not file.is_file():
        raise SystemExit(f"no recipe {file}")
    try:
        r = tomllib.loads(file.read_text())
    except tomllib.TOMLDecodeError as e:
        raise SystemExit(f"{file}: {e}")
    for key in ("id", "name", "where"):
        if key not in r:
            raise SystemExit(f"{file}: '{key}' is missing")
    if not (r["id"].replace("_", "").isalnum() and r["id"].isascii() and r["id"] == r["id"].lower()):
        raise SystemExit(f"{file}: id: small letters, numbers and _ only")
    if odd := [k for k in r if k not in KNOWN]:
        near = {k: difflib.get_close_matches(k, KNOWN, 1) for k in odd}
        raise SystemExit(f"{file}: nobody knows " + ", ".join(k + (f" (meant {v[0]}?)" if v else "") for k, v in near.items()))
    for part, keys in PARTS.items():
        for q in r[part] if isinstance(r.get(part), list) else [r.get(part, {})]:
            if odd := set(q) - keys:
                raise SystemExit(f"{file}: under [{part}] nobody knows {', '.join(sorted(odd))}. What belongs to the whole recipe stands above the first [..] or [[..]]")
    r.setdefault("start", r["where"])
    r["file"] = file
    r["corrections"] = file.with_suffix(".fix.json")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["new", "fetch", "trace", "crossings", "photos", "look", "models", "ready", "build", "write", "tint", "blend", "check"])
    p.add_argument("recipe")
    p.add_argument("--at", help="new: a place in the middle of the circuit, latitude,longitude (write --at=-20.5,-60.5 if the first is less than 0); check: from,to in metres of the lap")
    p.add_argument("--line", help=argparse.SUPPRESS)  # check: a line that another program made of this road
    p.add_argument("--name", help="new: its name, one of your own")
    p.add_argument("--work", default=os.environ.get("CIRCUIT_WORK", "~/.cache/circuit-work"))
    p.add_argument("--to", default=os.environ.get("CIRCUIT_TO"), help="where the files go that `write` makes and `blend` reads (in the work folder)")
    p.add_argument("--out", help="build, blend: the Blender file to make")
    p.add_argument("--blender", help="models, build, blend: the program, if it is not simply `blender`")
    p.add_argument("--ask", help="photos: words to look for, several with ; between them")
    p.add_argument("--anyway", action="store_true", help="build, write, blend: a try-out, although a step before it is still open")
    a = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # what goes on is seen at once, in a pipe too
    work = Path(a.work).expanduser()
    if a.what == "new":
        if not a.at:
            raise SystemExit("new wants a place: --at LATITUDE,LONGITUDE")
        from new import new
        return new(a.recipe, a.at, a.name, work, RECIPES)
    recipe = read_recipe(a.recipe)
    folder = work / recipe["id"]
    folder.mkdir(parents=True, exist_ok=True)
    need, before = {"trace": ("sources.json", "fetch"), "look": ("trace.json", "trace"), "crossings": ("trace.json", "trace"), "write": ("trace.json", "trace"), "build": ("trace.json", "trace"), "tint": ("trace.json", "trace"), "check": ("sources.json", "fetch")}.get(a.what, ("", ""))
    if need and not (folder / need).is_file():
        raise SystemExit(f"{folder / need} is not there: run '{before}' first")
    to = Path(a.to).expanduser() if a.to else work / "for-blender"  # with a hyphen, which no id has
    place = to / recipe["id"]
    wants = {"write": 2, "blend": 3, "build": 3, "ready": 3}.get(a.what)
    if wants and not (a.anyway and a.what != "ready"):
        from ready import ready
        good = ready(recipe, folder, place, wants, quiet=a.what != "ready")
        if a.what == "ready":
            return 0 if good else 1
        if not good:
            raise SystemExit(f"{a.what} waits for that. `ready` shows it again; --anyway makes a try-out")
    if a.what == "fetch":
        from sources import fetch
        fetch(recipe, folder)
    elif a.what == "trace":
        from trace import trace
        trace(recipe, folder)
    elif a.what == "crossings":
        from levels import crossed
        crossed(recipe, folder)
    elif a.what == "photos":
        from photos import photos
        photos(recipe, folder, a.ask)
    elif a.what == "models":
        from models import models
        models(recipe, folder, place, a.blender)
    elif a.what == "look":
        from look import look
        look(recipe, folder)
    elif a.what == "tint":
        from tint import tint
        tint(recipe, folder, place)
    elif a.what == "blend":
        blended(recipe, folder, place, a)
    elif a.what == "check":
        if bad := checked(recipe, folder, place, [int(v) for v in a.at.split(",")] if a.at else None, a.line):
            raise SystemExit("NOT GOOD YET: " + "; ".join(bad))
    elif a.what == "build":
        from tint import tint
        from write import write
        write(recipe, folder, to)
        if bad := checked(recipe, folder, place):
            if not a.anyway:
                raise SystemExit("NOT GOOD YET, so no Blender file was made: " + "; ".join(bad))
            print("NOT GOOD YET, built all the same: " + "; ".join(bad))
        try:
            tint(recipe, folder, place)
        except SystemExit as e:
            print(f"  the land's colours were not taken from the photo: {e}")
        blended(recipe, folder, place, a)
    else:
        from write import write
        write(recipe, folder, to)


def blended(recipe, folder, place, a):
    from blend import blend
    blend(place.resolve(), Path(a.out).expanduser().resolve() if a.out else (folder / f"{recipe['id']}.blend").resolve(), a.blender)


def checked(recipe, folder, place, stretch=None, line=None):
    """What is not good yet about the written road and ground, in sentences."""
    if (folder / "points.npz").is_file():
        from check import check
        check(recipe, folder, place, stretch)
    if line or not (folder / "points.npz").is_file():
        from proof import proof
        proof(recipe, folder, place, stretch, line)
    from level import level
    from waver import edges
    bad = []
    if n := level(recipe, folder, place):
        bad.append(f"{n} place{'s' * (n > 1)} where the ground is not as it should be: references/ground.md says what that can be")
    if n := edges(recipe, folder, place, line):
        bad.append(f"{n} place{'s' * (n > 1)} where an edge of the road wavers or lies beside the photo's: {folder / 'unrolled'} has the pictures, if there is a photo; references/corrections.md, \"When an edge wavers\"")
    return bad


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("stopped")
    except ModuleNotFoundError as e:
        sys.exit(f"python has no {e.name}: pip install -r {HERE / 'requirements.txt'}")
    except MemoryError:
        sys.exit("not enough memory: make close_m or land_m in the recipe smaller")
    except Exception as e:
        if os.environ.get("CIRCUIT_DEBUG"):
            raise
        sys.exit(f"this went wrong inside the tool: {type(e).__name__}: {e}. CIRCUIT_DEBUG=1 before the command shows where")
