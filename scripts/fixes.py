"""What a person said about the circuit, put onto what the machine found: the drawn file, what was read off the strips, and on top of
both the corrections of the page. A correction is found again by its place, not by a number, so it still fits after another `trace`."""

import json

import numpy as np

import strips

LISTS = ("areas", "walls", "houses", "trees")
FAR = 8.0  # so far may a thing have moved between two traces, m


def anchor(what, item):
    if what == "trees":
        return item[:2]
    return item["points"][len(item["points"]) // 2]


def edge(node, side):
    sign = -1 if side == "l" else 1
    return [node["at"][k] + sign * node[side] * node["right"][k] for k in (0, 1)]


def told(recipe, folder):
    """The trace with everything a person said about it; what the drawn file holds besides; the corrections that fit nothing any more;
    and how it would be without the page's own corrections. What the page says is said last, so it counts."""
    found = json.loads((folder / "trace.json").read_text())
    file = recipe["corrections"]
    fix = json.loads(file.read_text()) if file.is_file() else {}
    for what in LISTS:
        # What the machine found carries its number: it gives way to what a person made.
        found[what] = [{"tree": t, "was": k} if what == "trees" else {**t, "was": k} for k, t in enumerate(found[what])]
    # The road first: what was drawn or read off beside it is measured from its edges.
    now, lost = road(json.loads(json.dumps(found)), fix)
    now, more = drawn(now, recipe)
    now = strips.onto_map(now, recipe)
    before = json.loads(json.dumps(now))
    for n, f in zip(before["nodes"], found["nodes"]):
        n |= {key: f[key] for key in ("l", "r", "z", "bank")}
    return kerbs(things(now, fix, lost), fix), more, lost, before


def nearest(places, at, reach, lost, what, more=0.0):
    """The number of the place that is meant, if there is one within reach. `more` makes some of them count as further away."""
    if len(places):
        d = np.hypot(*(places - np.asarray(at, float)).T)
        k = int((d + more).argmin())
        if d[k] <= reach:
            return k
    lost.append(f"{what} at {at}")
    return None


def road(t, fix):
    """Edges, heights and bank."""
    lost = []
    ends = {s: np.array([edge(n, s) for n in t["nodes"]]) for s in "lr"}
    middle = np.array([n["at"] for n in t["nodes"]])
    for e in fix.get("edges", []):
        if (k := nearest(ends[e["side"]], e["at"], 12, lost, "edge")) is not None:
            t["nodes"][k][e["side"]] = float(e["to"])
    for e in fix.get("nodes", []):
        if (k := nearest(middle, e["at"], 12, lost, "node")) is not None:
            t["nodes"][k] |= {key: e[key] for key in ("z", "bank") if key in e}
    return t, lost


def kerbs(t, fix):
    middle = np.array([n["at"] for n in t["nodes"]])
    for e in fix.get("nodes", []):
        if (k := nearest(middle, e["at"], 12, [], "node")) is not None:
            t["nodes"][k] |= {key: e[key] for key in ("kl", "kr") if key in e}
    return t


def things(t, fix, lost):
    """Grounds, walls, houses, trees and the pit lane. Each one that was there before carries its number in `nr`, and what the page made or changed says `page`."""
    for what in LISTS:
        for k, one in enumerate(t[what]):
            one["nr"] = k
    before = {what: list(t[what]) for what in LISTS}
    places = {w: np.array([anchor(w, one["tree"] if w == "trees" else one) for one in t[w]], float).reshape(-1, 2) for w in LISTS}
    kind = lambda one: one.get("kind", one.get("look"))

    def meant(e):
        what = e["what"]
        # Two may lie on the same spot, paint on asphalt: then the kind tells them apart.
        other = np.array([3.0 * ("kind" in e and kind(one) != e["kind"]) for one in before[what]])
        return nearest(places[what], e["at"], 2.5 if what == "trees" else FAR, lost, what, other)

    gone = {w: set() for w in LISTS}
    for e in fix.get("changed", []):
        if (k := meant(e)) is not None:
            one = before[e["what"]][k]
            # Without points only its kind or height was changed, and it lies where it lay.
            now = dict(e["now"]) if "points" in e["now"] or "tree" in e["now"] else one | e["now"]
            t[e["what"]][k] = now | {key: one[key] for key in ("nr", "was") if key in one} | {"page": True}
    for e in fix.get("gone", []):
        if (k := meant(e)) is not None:
            gone[e["what"]].add(k)
    for w in LISTS:
        t[w] = [one for k, one in enumerate(t[w]) if k not in gone[w]]
        # What was made on the page lies on top.
        t[w] = [e["now"] | {"page": True} for e in fix.get("new", []) if e["what"] == w] + t[w]
    if "pit" in fix:
        t["pit"] = fix["pit"]
    t["done"] = fix.get("done", [])
    return t


def drawn(t, recipe):
    """What a person drew as a whole, in the file that the recipe names in `drawn`: each list in it takes the place of what the
    machine found. Areas keep their order, the first lies on top; an area may be a `strip`, [side, from, to, metres, metres]
    beside the road from one place on the map to another, or a `path`, the middle of a lane, and its `width`.
    `soft` rounds an outline between its points. The keys that the trace has no list for are given back beside it."""
    if "drawn" not in recipe:
        return t, {}
    file = recipe["file"].parent / recipe["drawn"]
    try:
        d = json.loads(file.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"{file}: {e}")
    more = {k: d[k] for k in ("tint", "town_not_inside", "town_not_at") if k in d}
    stand_in = recipe.get("stand_in", {})
    for what in LISTS:
        if what in d:
            t[what] = [{"tree": x} if what == "trees" else dict(x) for x in d[what]]
    if "pit" in d:
        t["pit"] = d["pit"]
    middle = np.array([n["at"] for n in t["nodes"]])
    n = len(middle)
    for a in t["areas"]:
        for key in ("kind", "colour"):
            a[key] = stand_in.get(a.get(key), a.get(key))
        if "path" in a:
            # A lane: its middle and its width; the outline is only for those who look at it.
            q = np.asarray(a["path"], float)
            out = np.gradient(q, axis=0)
            out = 0.5 * a["width"] * np.stack([out[:, 1], -out[:, 0]], 1) / np.hypot(*out.T)[:, None]
            a["points"] = [*(q + out).tolist(), *(q - out)[::-1].tolist()]
        if a.get("soft"):
            a["points"] = rounded_off(a["points"])
        if "strip" not in a:
            continue
        side, begin, end, inner, outer = a["strip"]
        i, j = (between(middle, p) for p in (begin, end))
        i, j = (i, j) if (j - i) % n <= n / 2 else (j, i)
        a["strip"] = [side, i, j, inner, outer]
        k = np.arange(int(np.ceil(i)), int(np.ceil(i)) + max(2, int((j - i) % n)) + 1) % n
        lines = [[(np.array(edge(q, side[0])) + (1 if side == "right" else -1) * m * np.array(q["right"])).tolist() for q in (t["nodes"][int(x)] for x in k)] for m in (inner, outer)]
        a["points"] = lines[0] + lines[1][::-1]
    return t, more


def rounded_off(points, corner=40.0, step=4.0):
    """An outline as a curve through its points, as a machine paves and paints it; where it turns by more than `corner` degrees there is a corner."""
    q = np.asarray(points, float)
    # The same corner twice, or the first again at the end, has no direction.
    q = q[np.hypot(*(q - np.roll(q, 1, 0)).T) > 0.01]
    n = len(q)
    if n < 3:
        return q.tolist()
    into, away = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
    turn = np.degrees(np.abs(np.arctan2(into[:, 0] * away[:, 1] - into[:, 1] * away[:, 0], (into * away).sum(1))))
    long = np.hypot(*away.T)
    out = []
    for i in range(n):
        j = (i + 1) % n
        # The direction in a point: along both its neighbours, each worth more the nearer it is; at a corner along the one side.
        way = [away[i] / long[i]] * 2
        for k, at in enumerate((i, j)):
            if turn[at] <= corner:
                a, b = long[at - 1], long[at]
                way[k] = (into[at] / a * b + away[at] / b * a) / (a + b)
        t = np.linspace(0, 1, max(1, round(long[i] / step)), endpoint=False)[:, None]
        out += ((2 * t**3 - 3 * t**2 + 1) * q[i] + (t**3 - 2 * t**2 + t) * long[i] * way[0] + (3 * t**2 - 2 * t**3) * q[j] + (t**3 - t**2) * long[i] * way[1]).tolist()
    return out


def between(middle, at):
    """The place on a closed line of nodes nearest to a point, as a node number such as 20.5."""
    a, b = middle, np.roll(middle, -1, 0)
    u = np.clip(((at - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
    k = int(np.hypot(*(a + u[:, None] * (b - a) - at).T).argmin())
    return round(float(k + u[k]), 2) % len(middle)
