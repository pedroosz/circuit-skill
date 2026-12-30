"""What is painted on a tile's road, stroke by stroke, each where it really lies: the lines that `road` found every ten metres are joined to long ones, and along each of them the photo says where paint begins and ends.
A car or a shadow may hide a dash; where the others go on at an even distance it is put back."""

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

STEP = 0.1


def tracks(rows, near=0.42, gap=65.0, least=3):
    """Long lines out of single finds, [(metre, off, wide, share), ...] every ten metres: each a list of such rows, growing."""
    open_, done = [], []
    for m in np.unique(rows[:, 0]):
        here = [r for r in rows[rows[:, 0] == m]]
        done += [t for t in open_ if m - t[-1][0] > gap]
        open_ = [t for t in open_ if m - t[-1][0] <= gap]

        def ahead(t):
            """Where a line will be: as it was, or a little on in the way it was going."""
            if len(t) < 3:
                return t[-1][1]
            a, b = t[-1], t[-3]
            return a[1] + np.clip((a[1] - b[1]) / (a[0] - b[0]), -0.12, 0.12) * min(m - a[0], 20)

        pairs = sorted((min(abs(r[1] - ahead(t)), abs(r[1] - t[-1][1])), i, j) for i, t in enumerate(open_) for j, r in enumerate(here))
        used_t, used_r = set(), set()
        for d, i, j in pairs:
            if d < near and i not in used_t and j not in used_r:
                open_[i].append(here[j])
                used_t.add(i)
                used_r.add(j)
        open_ += [[r] for j, r in enumerate(here) if j not in used_r]
    return [np.array(t) for t in done + open_ if len(t) >= least]


def worn(some, whole=0.45, pale=0.5, near=30.0):
    """Which of the long lines are none: the pale strip between two wheel tracks, or a joint, is as long as a whole painted line and has a fraction of its brightness. It lies inside a lane, so there is a whole line on either side of it,
    and it is held against the weaker of the two, there where it is: a line in the shade has its neighbours in the shade. Dashes stay: tyres leave none."""
    all_ = np.concatenate(some) if some else np.zeros((0, 5))
    if all_.shape[1] < 5:
        return [False] * len(some)
    all_, out = all_[all_[:, 3] > 0.6], []

    def beside(r, side):
        return max(all_[(np.abs(all_[:, 0] - r[0]) <= near) & (side * (all_[:, 1] - r[1]) > 0.8), 4], default=0)

    for t in some:
        if np.median(t[:, 3]) < whole:
            out.append(False)
            continue
        weaker = np.array([min(beside(r, -1), beside(r, 1)) for r in t])
        out.append(bool(np.median(t[:, 4] / np.maximum(weaker, 1)) < pale))
    return out


def even(kind, got, least=5):
    """Is it a row of dashes as somebody paints them: longer than two metres, with more road between them than paint?"""
    return isinstance(kind, list) and len(got) >= least and kind[0] > 2 and kind[1] > 1.8 * kind[0]


def along_line(look, m, off, wide):
    """How much brighter the line's own strip is than the asphalt on both sides of it, at every tenth of a metre. `look(metres, offs)` gives brightness."""
    side = max(0.38, wide / 2 + 0.28)
    on = np.max([look(m, off + d) for d in (-0.05, 0.05)], 0)
    beside = [np.mean([look(m, off + s * (side + d)) for d in (0, 0.12)], 0) for s in (-1, 1)]
    return on - np.maximum(*beside), on - np.minimum(*beside)


def runs(on):
    """[(first, last + 1)] of what is true."""
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def strokes(track, look):
    """The painted pieces of one long line: [[from, to], ...], and what it is: "whole", or the length of a dash and from one to the next."""
    a, b = track[0, 0] - 5, track[-1, 0] + 5
    m = np.arange(a, b, STEP)
    off = np.interp(m, track[:, 0], median_filter(track[:, 1], 3, mode="nearest"))
    v, w = along_line(look, m, off, float(np.median(track[:, 2])))
    v = uniform_filter1d(v, 5)
    high = np.percentile(v, 97 if np.median(track[:, 3]) < 0.6 else 60)
    on = v > max(0.45 * high, 5)
    on = uniform_filter1d(on.astype("f4"), 9) > 0.5
    got = [(m[i], m[j - 1] + STEP) for i, j in runs(on)]
    if np.median(track[:, 3]) > 0.72:
        # A whole line: what is missing for a few metres was hidden, unless it is missing again and again.
        out = []
        for p, q in got:
            if out and p - out[-1][1] < 12:
                out[-1][1] = q
            elif q - p > 4:
                out.append([p, q])
        return out, "whole"
    long = np.array([q - p for p, q in got if q - p > 1])
    if len(long) < 3:
        return [[p, q] for p, q in got if q - p > 1.5], "single"
    size = float(np.median(long))
    fit = [(p, q) for p, q in got if abs(q - p - size) < 0.35 * size]
    if len(fit) < 3:
        return [[p, q] for p, q in got if q - p > 1.5], "single"
    mid = np.array([(p + q) / 2 for p, q in fit])
    d = np.diff(mid)
    period = float(np.median(d[d < 2.6 * np.median(d)])) if len(d) else 0
    # Each dash as long as the rest, at its own middle; and where one or a few are missing in an even row they were hidden.
    out = [mid[0]]
    for x in mid[1:]:
        n = round((x - out[-1]) / period)
        if n < 1:
            continue
        if n > 1 and n <= 6 and abs((x - out[-1]) / n - period) < 0.12 * period:
            out += [out[-1] + (x - out[-1]) * k / n for k in range(1, n)]
        out.append(x)
    return [[x - size / 2, x + size / 2] for x in out], [round(size, 2), round(period, 2)]


def find(road, k, photo, rows):
    """All painted lines of a stretch: [{wide, kind, line: [[metre, off], ...], strokes: [[from, to], ...]}]."""
    part = road.parts[k]
    way = road.way
    e0, cell = -20.0, 0.1
    s = np.arange(part["m"][0], part["m"][-1], STEP)
    e = np.arange(e0, -e0, cell)
    bright = np.empty((len(e), len(s)), "f4")
    for j in range(0, len(s), 4096):
        bright[:, j : j + 4096] = np.nan_to_num(photo.at(road.at(k, s[None, j : j + 4096], e[:, None])[..., :2] + road.zero + way.zero)).mean(-1)
    from scipy.ndimage import map_coordinates

    look = lambda m, off: map_coordinates(bright, [(np.asarray(off) - e0) / cell, (np.asarray(m) - s[0]) / STEP], order=1, mode="nearest")
    out = []
    some = tracks(rows)
    for t, pale in zip(some, worn(some)):
        got, kind = strokes(t, look)
        if not got or (pale and not even(kind, got)):
            continue
        line = np.array([[q[0], q[1]] for q in t])
        line[:, 1] = median_filter(line[:, 1], 5, mode="nearest") if len(line) > 5 else line[:, 1]
        out.append({"wide": round(float(np.median(t[:, 2])), 2), "kind": kind, "line": line.round(2).tolist(), "strokes": np.round(got, 2).tolist()})
    return sorted(out, key=lambda q: np.median([p[1] for p in q["line"]]))
