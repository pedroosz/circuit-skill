"""What a person corrected on the page, put onto what the machine found. Everything is found again by its place, not by a
number, so the corrections still fit after another `trace`."""

import json

import numpy as np

LISTS = ("areas", "walls", "houses", "trees")
FAR = 8.0  # so far may a thing have moved between two traces, m


def anchor(what, item):
    if what == "trees":
        return item[:2]
    return item["points"][len(item["points"]) // 2]


def edge(node, side):
    sign = -1 if side == "l" else 1
    return [node["at"][k] + sign * node[side] * node["right"][k] for k in (0, 1)]


def corrected(found, file):
    """The trace with the corrections in it. Things that were there before carry their number in `was`."""
    out = json.loads(json.dumps(found))
    lost = []
    for what in LISTS:
        out[what] = [{"tree": t, "was": k} if what == "trees" else {**t, "was": k} for k, t in enumerate(out[what])]
    for k, n in enumerate(out["nodes"]):
        n["was"] = k
    if not file.is_file():
        return out, lost
    fix = json.loads(file.read_text())

    ends = {s: np.array([edge(n, s) for n in found["nodes"]]) for s in "lr"}
    middle = np.array([n["at"] for n in found["nodes"]])
    moved = {}

    def node(place, at, what):
        d = np.hypot(*(place - np.asarray(at, float)).T)
        if d.min() > 12:
            lost.append(f"{what} at {at}")
            return None
        return int(d.argmin())

    for e in fix.get("edges", []):
        k = node(ends[e["side"]], e["at"], "edge")
        if k is not None:
            moved[k, e["side"]] = float(e["to"])
    for (k, side), to in moved.items():
        out["nodes"][k][side] = to
    for e in fix.get("nodes", []):
        k = node(middle, e["at"], "node")
        if k is not None:
            out["nodes"][k].update({key: e[key] for key in ("z", "bank", "kl", "kr") if key in e})
    places = {w: np.array([anchor(w, t) for t in found[w]], float).reshape(-1, 2) for w in LISTS}

    def thing(e):
        what = e["what"]
        if not len(places[what]):
            return None
        d = np.hypot(*(places[what] - np.asarray(e["at"], float)).T)
        if d.min() > (2.5 if what == "trees" else FAR):
            lost.append(f"{what} at {e['at']}")
            return None
        return int(d.argmin())

    for e in fix.get("changed", []):
        k = thing(e)
        if k is not None:
            out[e["what"]][k] = {**e["now"], "was": k}
    gone = {w: set() for w in LISTS}
    for e in fix.get("gone", []):
        k = thing(e)
        if k is not None:
            gone[e["what"]].add(k)
    for w in LISTS:
        out[w] = [t for k, t in enumerate(out[w]) if k not in gone[w]]
    for e in fix.get("new", []):
        out[e["what"]].append(dict(e["now"]))
    if "pit" in fix:
        out["pit"] = fix["pit"]
    out["done"] = fix.get("done", [])
    return out, lost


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
