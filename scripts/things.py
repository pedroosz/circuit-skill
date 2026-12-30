"""What stands there, thing by thing: recipes/ID.things.toml, the result of step 3 (references/photos.md). Each entry says what it is, on which photographs it was
seen, how large it is and how that is known, which model serves for it, and where it stands. From here it goes into the circuit's layout, onto level ground."""

import json
import tomllib
from pathlib import Path

import numpy as np

import beside
import strips
from blender import foot

HERE = Path(__file__).resolve().parent
THING = {"what", "photos", "why", "size", "size_from", "model", "at", "turn_deg", "line", "faces", "along", "side", "instead_of", "count", "step_m", "back_m", "first_m", "last_m", "scale", "up_m", "solid", "foot_m"}
RAIL = {"what", "side", "from", "to", "along", "kind", "fence", "off_m", "photos", "why"}
WOOD = {"at", "along", "side", "trees", "tall_m", "photos", "why", "what"}
# What a barrier of the list is on the map, and which piece of the box of models shows it.
PIECES = {"guard_rail_2": ("Steel", "guard_rail_2"), "guard_rail_3": ("Steel", "guard_rail_3"), "tyre_wall_belt": ("TyreWall", "tyre_wall_belt"), "tyre_stack": ("TyreWall", "tyre_stack"),
          "debris_fence": ("Concrete", "debris_fence"), "plastic_block": ("TyreWall", "plastic_block"), "pit_wall": ("Concrete", "pit_wall"), "wall_smooth": ("Concrete", "wall_smooth"),
          "steel_barrier": ("Steel", "steel_barrier"), "fence": ("Fence", None), "none": (None, None)}


def kit():
    """The box of models: name -> [left, back, right, front, height, repeat], metres."""
    return json.loads((HERE / "blender" / "kit.json").read_text())


def own_models(recipe):
    folder = recipe["file"].with_suffix(".models")
    if not folder.is_dir():
        return set()
    from models import constants
    # One file may hold several of one form.
    return {name for f in folder.glob("*.py") for name in (constants(f).get("KINDS") or [f.stem])}


def read(recipe):
    file = recipe["file"].with_suffix(".things.toml")
    if not file.is_file():
        return {}
    got = tomllib.loads(file.read_text())
    for what, rows in got.items():
        keys = {"thing": THING, "barrier": RAIL, "wood": WOOD}.get(what)
        if keys is None:
            raise SystemExit(f"{file.name}: [[{what}]] is not known; there are thing, barrier, wood")
        for k, r in enumerate(rows):
            if odd := set(r) - keys:
                raise SystemExit(f"{file.name}: [[{what}]] number {k + 1}: {', '.join(sorted(odd))} is not known; there are {', '.join(sorted(keys))}")
    return got


def placed(recipe, way):
    """(things, rows) of the layout, as dictionaries, with places on the map. `foot_m` is the height of a thing's floor above the sea; without it
    the thing finds its own (`blender/foot.py`)."""
    things, rows = [], []
    for t in read(recipe).get("thing", []):
        if "model" not in t:
            continue
        more = {k: t[k] for k in ("scale", "up_m", "solid") if k in t}
        if "line" in t or np.ndim(t.get("along", [0])) == 2:
            if "foot_m" in t:
                raise SystemExit(f"things: {t['what']}: foot_m is for a single thing; every piece of a row finds its own floor")
            line = t["line"] if "line" in t else strips.spot(way, t["side"], t["along"]).tolist()
            # Straight pieces do not need a point every two metres.
            line = beside.thin_out(np.asarray(line, float), 0.3).tolist()
            rows.append({"model": t["model"], "line": line, "faces": t.get("faces", "Right"), **{k: t[k] for k in ("count", "step_m", "back_m", "first_m", "last_m") if k in t}, **more})
        elif "at" in t or "along" in t:
            at = t["at"] if "at" in t else strips.spot(way, t["side"], [t["along"]])[0].tolist()
            things.append({"model": t["model"], "at": at, "turn_deg": t.get("turn_deg", 0), "foot_m": t.get("foot_m"), **more})
    return things, rows


def feet(things, rows, sizes):
    """[(outline, its two front corners last; height of the floor if one was given; number of the single thing)]: what every building among the things and every
    piece of a row stands on."""
    out = []

    def one(model, at, right, scale, long=1.0, high=None, number=None):
        if model not in sizes or not foot.has_floor(model, sizes[model][4]):
            return
        x0, y0, x1, y1 = sizes[model][:4]
        front = np.array([-right[1], right[0]])
        out.append(([(np.asarray(at) + right * x * scale * long + front * y * scale).tolist() for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], high, number))

    for k, t in enumerate(things):
        a = -np.radians(t.get("turn_deg", 0.0))
        one(t["model"], t["at"], np.array([np.cos(a), np.sin(a)]), float(t.get("scale", 1)), high=t.get("foot_m"), number=k)
    for r in rows:
        p, scale = np.asarray(r["line"], float), float(r.get("scale", 1))
        d = np.hypot(*np.diff(p, axis=0).T)
        s, first = np.r_[0, np.cumsum(d)], float(r.get("first_m", 0))
        free = s[-1] - first - float(r.get("last_m", 0))
        repeat = sizes.get(r["model"], [0] * 6)[5] * scale
        many = int(r.get("count") or max(1, round(free / float(r.get("step_m") or repeat or 4))))
        step, turn = free / many, 1 if r.get("faces") == "Left" else -1
        for i in range(many):
            m = first + (i + 0.5) * step
            k = min(int(np.searchsorted(s, m, "right")) - 1, len(d) - 1)
            along = (p[k + 1] - p[k]) / d[k]
            front = np.array([-along[1], along[0]]) * turn
            one(r["model"], p[k] + along * (m - s[k]) - front * float(r.get("back_m", 0)), along * turn, scale, step / repeat if repeat else 1.0)
    return out


def woods(recipe, way):
    """[(points, kinds of trees, how tall)]: the edge of every wood that a photograph shows, on the map. The trees behind it are such ones."""
    out = []
    for r in read(recipe).get("wood", []):
        if "at" in r:
            line = np.atleast_2d(np.asarray(r["at"], float))
        else:
            line = strips.spot(way, r["side"], r["along"])
        if r.get("trees"):
            out.append((line, r["trees"], float(r.get("tall_m", 0))))
    return out


def kinds(t, recipe, way):
    """What the photographs say about the barriers, put onto the lines that were read off: how many rails, tyres with a belt, a fence on the wall."""
    said = []
    for r in read(recipe).get("barrier", []):
        if r.get("kind") not in PIECES:
            raise SystemExit(f"things: barrier kind {r.get('kind')}: there are {', '.join(PIECES)}")
        a, b = (_metre(way, r, key) for key in ("from", "to"))
        said.append((r["side"], a, b, r))
    n = len(way.c)
    for w in t["walls"]:
        if w.get("piece"):
            continue
        q = np.asarray(w["points"], float)
        i, side, _ = way.place(q)
        m, left = int(np.median(i)) if np.ptp(i) < n / 2 else int(i[len(i) // 2]), np.mean(side) < 0
        for where, a, b, r in said:
            kind, piece = PIECES[r["kind"]]
            if (where == "left") == left and (m - a) % n <= (b - a) % n and kind == w["kind"]:
                w["piece"] = piece
                if r.get("fence") and kind == "Concrete":
                    w["fenced"] = True
    return t


def _metre(way, r, key):
    if "along" in r:
        return int(r["along"][0 if key == "from" else 1][0])
    v = r[key]
    return int(v) if np.isscalar(v) else int(way.place(np.asarray([v], float))[0][0])


def ron(things, rows, number, points, text):
    """Both lists as the layout's file has them."""
    def rest(t):
        return "".join(f", {k}: {str(v).lower() if isinstance(v, bool) else number(v)}" for k, v in t.items() if k in ("scale", "up_m", "solid", "step_m", "back_m", "first_m", "last_m", "count"))

    a = "".join(f"\n        (model: {text(t['model'])}, at: ({number(t['at'][0])}, {number(t['at'][1])}), turn_deg: {number(t.get('turn_deg', 0), 1)}{rest(t)})," for t in things)
    b = "".join(f"\n        (model: {text(r['model'])}, line: {points(r['line'], 2)}, faces: {r['faces'].capitalize()}{rest(r)})," for r in rows)
    return (f"    things: [{a}\n    ],\n" if a else "") + (f"    rows: [{b}\n    ],\n" if b else "")
