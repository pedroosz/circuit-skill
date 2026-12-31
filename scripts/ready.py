"""ready: the three steps before anything is built, and what is still open in each.

    1 gathered     heights, a photo from above that covers the lap, the neighbourhood, photographs from the ground
    2 parsed       what was read off them makes sense: the road's width, a pit lane that is joined at both ends and free, nothing across the road, barriers on both sides
    3 inventory    every thing has a model, a photograph and a measured size; which barriers and which trees stand where

`write` wants 1 and 2, `blend` all three; --anyway builds a try-out. What is as it should be although it looks wrong is excused in the recipe, with its reason:

    [[excuse]]
    what = "barrier"          # the word at the beginning of the line
    side = "left"             # where the line has one
    along = [1200, 1450]      # metres of the lap, where the line has them
    why = "open field, nothing stands there; photographs 41, 42"

`check` takes one kind more, for paving that really is so steep: what = "steep", at = [e, n] as `check` names the place, why."""

import json

import numpy as np
from scipy.spatial import cKDTree

import beside
import crossings
import levels
import strips
import things
from fixes import told
from shape import crosses, dense

STEPS = {1: "gathered", 2: "parsed", 3: "inventory"}
NEVER = ("across", "pit across", "crossed")  # these no reason excuses
OPEN = 80  # metres of the lap without a barrier that ask for a word
FAR = 120  # metres from the road where a barrier may still stand


def say(what, text, side=None, along=None):
    return {"what": what, "text": text, "side": side, "along": along}


def runs(on, least=1):
    """Stretches of a closed lap where `on` holds: (first metre, last metre), the last smaller than the first over the start."""
    n = len(on)
    if on.all():
        return [(0, n - 1)]
    if not on.any():
        return []
    a = np.flatnonzero(on & ~np.roll(on, 1))
    out = []
    for i in a:
        long = int(np.argmin(np.roll(on, -i)))
        if long >= least:
            out.append((int(i), int((i + long - 1) % n)))
    return out


def gathered(recipe, folder):
    bad = []
    laser = (folder / "points.npz").is_file()
    if not laser and not (folder / "heights.npz").is_file():
        bad.append(say("heights", "no heights: run `fetch`"))
    if not (folder / "race.json").is_file():
        bad.append(say("lap", "nobody has asked the map where the lap is: run `fetch`"))
    if not (folder / "photo.npz").is_file():
        if not laser:
            bad.append(say("above", "no photo from above: run `fetch`, or name another source under [photo]"))
    else:
        p = np.load(folder / "photo.npz")
        if float(p["cell"]) > 1.2:
            bad.append(say("above", f"the photo from above has points of {float(p['cell']):.1f} m: kerbs, rails and paint are not seen in it. Look for a finer one (references/data.md)"))
        if (folder / "trace.json").is_file():
            rgb, step, (west, _, _, north) = p["rgb"], float(p["step"]), p["box"]
            at = np.array([q["at"] for q in json.loads((folder / "trace.json").read_text())["nodes"]])
            j, i = ((north - at[:, 1]) / step).astype(int), ((at[:, 0] - west) / step).astype(int)
            ok = (j >= 0) & (i >= 0) & (j < rgb.shape[0]) & (i < rgb.shape[1])
            ok[ok] = rgb[j[ok], i[ok]].max(1) > 0
            if ok.mean() < 0.995:
                bad.append(say("above", f"the photo from above shows only {100 * ok.mean():.0f} % of the lap"))
    if recipe.get("town_m", 700) > 0 and not (folder / "town.json").is_file():
        bad.append(say("neighbourhood", "the houses, streets and woods round about are missing: run `fetch` again"))
    seen = folder / "photos" / "photos.json"
    many = len(json.loads(seen.read_text())) if seen.is_file() else 0
    if not many:
        bad.append(say("photographs", "no photographs from the ground: run `photos` and look at them (references/photos.md)"))
    return bad


def whole(recipe, folder):
    """The trace with everything a person has said about it, as `write` takes it; and the road metre by metre."""
    t, *_ = told(recipe, folder)
    way = strips.way_of(t["nodes"])
    return things.kinds(t, recipe, way), way


def parsed(recipe, folder):
    if not (folder / "trace.json").is_file():
        return [say("trace", "the road has not been traced: run `trace`")]
    bad = []
    t, way = whole(recipe, folder)
    n = len(way.c)
    laser = (folder / "points.npz").is_file()
    if not laser and not strips.read_off(recipe):
        bad.append(say("strips", f"without a laser nobody finds rails, run-off and the pit lane but a person: read them off {folder / 'strips'} into {recipe['file'].stem}.strips.toml"))
    # The road's width: nobody builds a road that is two metres wider ten metres on.
    wide = way.l + way.r
    jump = np.abs(np.roll(wide, -10) - wide) > 2.5
    for a, b in runs(jump | np.roll(jump, 5)):
        bad.append(say("width", f"{a} to {b} m: it goes from {wide[(a - 5) % n]:.1f} to {wide[(b + 15) % n]:.1f} m at once", along=(a, b)))
    entries = levels.said(recipe)
    zone, tunnels = levels.crossing_zone(levels.meetings(way.c), n), levels.marks(entries, n, t["lap_m"]) == levels.TUNNEL
    # Nothing lies or stands across the road.
    for w in t["walls"]:
        q = dense(w["points"], 0.5)
        i, _, off = way.place(q)
        off = np.where(zone[i], 0, off)  # over or under the lap it may stand beside another piece of it
        if (off < -0.3).any():
            k = i[off < -0.3]
            bad.append(say("across", f"a {w['kind']} stands on the road at {int(k.min())} to {int(k.max())} m", along=(int(k.min()), int(k.max()))))
    for a in t["areas"] + t["houses"]:
        if len(a.get("points", ())) < 3:
            continue
        q = np.asarray(a["points"], float)
        if "path" not in a and (at := crosses(q)) is not None:
            bad.append(say("crossed", f"{a.get('kind', 'a house')} {a.get('name', '')}: its outline crosses itself near {tuple(round(float(v)) for v in at)}"))
        if "kind" in a and a["kind"] in ("RoadPaint", "Paint"):
            continue
        i, _, off = way.place(dense(np.r_[q, q[:1]], 0.5))
        half = np.minimum(way.l, way.r)[i]
        off = np.where(zone[i] | tunnels[i], 0, off)
        if (off < np.maximum(-0.6 * half, -3)).any():
            k = i[off < np.maximum(-0.6 * half, -3)]
            bad.append(say("across", f"{a.get('kind', 'a house')} {a.get('name', '')} lies over the road at {int(np.median(k))} m", along=(int(k.min()), int(k.max()))))
    bad += pit(recipe, t, way)
    # What passes over the lap or under it, and what of the lap itself is a bridge or a tunnel: each is written down, or somebody has looked and says that there is nothing.
    if rows := t.get("crossings"):
        crossings.told(rows, levels.entered(entries))
        for r in rows:
            a, b = int(r["from"]), int(r["to"])
            here = way.c[(a + b) // 2 % n]
            known_ = r["said"] or r["small"] or r["is"] == "below" or any(beside.inside(np.asarray(q, float), here[None])[0] for q in recipe.get("under_bridges", []))
            if not known_ and (r["is"] != "level" or r["itself"]):
                bad.append(say("crossing", f"{a} to {b} m: {crossings.WORDS[r['is']]} ({'; '.join(r['map'] + r['laser'])}). Look at its picture, `crossings`, and write [[{'bridge' if r['is'] == 'level' else r['is']}]] or [[nothing]]", along=(a, b)))
    walls = np.vstack([dense(w["points"], 1.0) for w in t["walls"]] or [np.full((1, 2), 1e9)])
    # Barriers: along every metre, on both sides, one is seen or somebody has said that there is none.
    for side, sign in (("left", -1), ("right", 1)):
        there = np.zeros(n, bool)
        for w in t["walls"]:
            i, s, off = way.place(dense(w["points"], 2.0))
            for k in i[(s == sign) & (off < FAR)]:
                there[np.arange(k - 4, k + 5) % n] = True
        there |= levels.marks(entries, n, t["lap_m"]) == levels.TUNNEL  # it has walls of its own
        there |= straight_out(way, walls, sign, ~there)
        for r in things.read(recipe).get("barrier", []):
            if r["side"] == side and r.get("kind") == "none":
                a, b = things._metre(way, r, "from"), things._metre(way, r, "to")
                there[np.arange(a, b + n * (b < a) + 1) % n] = True
        for a, b in runs(~there, OPEN):
            bad.append(say("barrier", f"{side} {a} to {b} m: no rail, wall, tyres or fence. Read it off the strip, or say that there is none", side, (a, b)))
    return bad


def straight_out(way, walls, sign, asked):
    """Where one sees a barrier looking straight out from the road's edge. In a bend the wall far outside is nearest to another metre of the lap."""
    seen, tree = np.zeros(len(way.c), bool), cKDTree(walls)
    ahead = np.roll(way.c, -3, 0) - np.roll(way.c, 3, 0)
    out = np.stack([ahead[:, 1], -ahead[:, 0]], 1) / np.hypot(*ahead.T)[:, None] * sign
    for k in np.nonzero(asked)[0]:
        far = np.arange(0.5, FAR, 1.0)
        ray = way.c[k] + out[k] * (far + (way.l if sign < 0 else way.r)[k])[:, None]
        # Behind another piece of the road it is the other piece's barrier.
        again = np.nonzero(way.place(ray)[2][3:] < 0)[0]
        ray = ray[: again[0] + 3] if len(again) else ray
        seen[k] = (tree.query(ray)[0] < 1.0).any()
    return seen


def pit(recipe, t, way):
    """The pit lane leaves the road and comes back to it, and nothing stands in it."""
    if not t.get("pit"):
        return [say("pit", "no pit lane: read it off the strips ([[pit]]: side, near, far); if the place has none, excuse it")]
    bad, line, half = [], dense(t["pit"]["points"], 1.0), t["pit"]["width"] / 2
    i, _, off = way.place(line)
    for k, what in ((0, "begins"), (-1, "ends")):
        if off[k] - half > 1.5:
            bad.append(say("pit", f"the lane {what} {off[k] - half:.0f} m beside the road at {int(i[k])} m: it has to run into it", along=(int(i[k]), int(i[k]))))
    if not 3 <= 2 * half <= 20:
        bad.append(say("pit", f"the lane is {2 * half:.1f} m wide"))
    bend = np.hypot(*np.diff(line, 2, axis=0).T)
    if len(bend) and bend.max() > 0.5:
        bad.append(say("pit", f"the lane has a sharp corner at {int(i[int(bend.argmax()) + 1])} m of the lap"))
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    free = (along > 30) & (along < along[-1] - 30)
    tree = cKDTree(line)
    for what, shapes in (("wall", [dense(w["points"], 0.5) for w in t["walls"]]), ("house", [dense(np.r_[h["points"], h["points"][:1]], 0.5) for h in t["houses"]])):
        for q in shapes:
            d, k = tree.query(q)
            hit = (d < half - 0.4) & free[k]
            if hit.any():
                bad.append(say("pit across", f"a {what} stands in the lane at {int(i[k[hit][0]])} m", along=(int(i[k[hit]].min()), int(i[k[hit]].max()))))
    return bad


def inventory(recipe, folder, place):
    got, bad = things.read(recipe), []
    file = recipe["file"].with_suffix(".things.toml").name
    if not got:
        return [say("things", f"there is no {file}: look at the photographs and write down what stands there (references/photos.md)")]
    known, own = things.kit(), things.own_models(recipe)
    seen = folder / "photos" / "photos.json"
    numbers = {g["number"] for g in json.loads(seen.read_text())} if seen.is_file() else set()

    def proof(r, name):
        if not r.get("photos") and not r.get("why"):
            bad.append(say("photographs", f"{name}: on which photograph was it seen? If on none, say why"))
        if numbers and (odd := [k for k in r.get("photos", []) if (k[0] if isinstance(k, list) else k) not in numbers]):
            bad.append(say("photographs", f"{name}: there is no photograph {', '.join(map(str, odd))}"))

    for r in got.get("thing", []):
        name = r.get("what", "a thing without a name")
        if "model" not in r and not r.get("why"):
            bad.append(say("model", f"{name}: no model serves for it, and no reason is given"))
        elif "model" in r and r["model"] not in known and r["model"] not in own:
            bad.append(say("model", f"{name}: there is no model {r['model']}, neither in the box nor in {recipe['file'].stem}.models"))
        if "size" in r and not r.get("size_from"):
            bad.append(say("size", f"{name}: {r['size']} m, but measured against what? (size_from)"))
        proof(r, name)
    way = whole(recipe, folder)[1] if (folder / "trace.json").is_file() else None
    for side in ("left", "right"):
        if way is None:
            break
        told = np.zeros(len(way.c), bool)
        for r in got.get("barrier", []):
            if r["side"] == side:
                a, b = things._metre(way, r, "from"), things._metre(way, r, "to")
                told[np.arange(a, b + len(told) * (b < a) + 1) % len(told)] = True
        for a, b in runs(~told, OPEN):
            bad.append(say("barrier", f"{side} {a} to {b} m: which one? Nobody has looked at a photograph of this stretch", side, (a, b)))
    for r in got.get("barrier", []):
        proof(r, f"{r['side']} {r.get('along', [[r.get('from')]])[0][0]} m, {r.get('kind')}")
    if not got.get("wood"):
        bad.append(say("trees", "which trees grow there? One [[wood]] at least"))
    if own:
        made = place / "models.blend"
        newest = max(f.stat().st_mtime for f in recipe["file"].with_suffix(".models").glob("*.py"))
        if not made.is_file() or made.stat().st_mtime < newest:
            bad.append(say("model", "the models of its own are not built, or older than their files: run `models`"))
    return bad


def excused(r, excuses):
    for e in excuses:
        if e["what"] != r["what"] or r["what"] in NEVER or (r["side"] and e.get("side") not in (None, r["side"])):
            continue
        if not r["along"] or "along" not in e:
            return not r["along"] or "along" not in e and r["what"] not in ("barrier", "width")
        a, b = e["along"]
        inside = lambda m: a - 15 <= m <= b + 15 if a <= b else m >= a - 15 or m <= b + 15
        if all(map(inside, r["along"])):
            return True
    return False


def ready(recipe, folder, place, upto=3, quiet=False):
    """Says for each step whether it is done. True if all up to `upto` are."""
    excuses, good = recipe.get("excuse", []), True
    for e in excuses:
        if not str(e.get("why", "")).strip() or "what" not in e:
            raise SystemExit("[[excuse]] wants what and why")
    for k in range(1, upto + 1):
        all_ = gathered(recipe, folder) if k == 1 else parsed(recipe, folder) if k == 2 else inventory(recipe, folder, place)
        bad = [r for r in all_ if not excused(r, excuses)]
        by_reason = len(all_) - len(bad)
        if not quiet or bad:
            print(f"step {k}, {STEPS[k]}: " + (f"{len(bad)} open" if bad else "done") + (f", {by_reason} excused" if by_reason else ""))
        for r in bad:
            print(f"  {r['what']}: {r['text']}")
        good &= not bad
        if bad and k < upto:
            print("  steps after this one are looked at when it is done")
            break
    return good
