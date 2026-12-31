"""A road with traffic both ways, drawn after its two edges. A wide road is followed from window to window (`follow.follow`), because it runs on as it came; a country road does not: it bends within its own width, its paint ends at every
village, trees hang over it. But the open map has every one of its bends to within a few metres. So the photo is pulled straight along the map's line, all of it at once, and in that picture the two edges are looked for together: a white
line or the end of the paving on either side, a lane's width to each side of a middle that moves calmly. Then once more along the line that came out, finely."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

import built

ROW, DOT = 0.5, 0.1  # metres a dot of the picture, along and across
STEP = 2.0  # metres from one place to the next at which the edges are looked for
WINDOW = 10.0  # metres from one place to the next that is handed on
CALM = 3.0  # corners of the map's line are rounded over so many metres


def pulled(way, photo, line, reach):
    """The photo straight along a line of places a metre apart: rows along it, columns across it, and the finer places with the direction to the right of each."""
    n = len(line)
    s, e = np.arange(0, n - 1, ROW), np.arange(-reach, reach + DOT / 2, DOT)
    on = lambda v: np.interp(s, np.arange(n), v)
    r = built.heading(line, False)[1]
    p, r = np.stack([on(line[:, 0]), on(line[:, 1])], 1), np.stack([on(r[:, 0]), on(r[:, 1])], 1)
    out = [np.nan_to_num(photo.at(p[i : i + 800, None] + e[None, :, None] * r[i : i + 800, None] + way.zero)) for i in range(0, len(s), 800)]
    return s, e, np.clip(np.concatenate(out), 0, 255).astype("f4")


def edges(rgb, e, along_m=6.0):
    """How much every place looks like the left and like the right edge of a road, 0 to about 2: a white line, and paving on the one side with something else on the other. Shadow lies over both alike, so all is set against the light there."""
    light = gaussian_filter1d(rgb.mean(2), 0.8, axis=1)
    calm = lambda v: uniform_filter1d(v, max(1, int(along_m / ROW)), axis=0, mode="nearest")
    near = int(1.5 / DOT)
    level = np.maximum(uniform_filter1d(light, 2 * near + 1, axis=1, mode="nearest"), 18)
    side = int(0.4 / DOT)
    left, right = np.roll(light, side, 1), np.roll(light, -side, 1)
    white = calm(np.clip((light - np.maximum(left, right)) / level, 0, 0.35)) / 0.2
    # Paving is grey in any light; what grows or lies beside it is green or brown.
    tone = np.maximum(np.abs(2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / 2, (rgb[..., 0] - rgb[..., 2]) - 8) / np.maximum(light, 25)
    bare = calm(np.clip(1 - tone / 0.12, 0, 1))
    n = int(1.0 / DOT)
    before = lambda v: np.roll(uniform_filter1d(v, n, axis=1, mode="nearest"), n // 2 + 1, 1)
    after = lambda v: np.roll(uniform_filter1d(v, n, axis=1, mode="nearest"), -(n // 2 + 2), 1)
    ends = np.clip(before(bare) - after(bare), 0, 1), np.clip(after(bare) - before(bare), 0, 1)
    return np.minimum(white, 1.2) + ends[1], np.minimum(white, 1.2) + ends[0], bare


def both(left, right, bare, e, half, reach, wide=(-0.9, 1.6), read=None):
    """The best pair of edges at every row: (middle, half the width, how well they are seen). `half`: what the half width is at every row where nothing says otherwise. `read`: the middle at every row where somebody read it, else nan."""
    o = np.arange(-reach, reach + DOT / 2, DOT)
    h = np.arange(np.floor((half.min() + wide[0]) / DOT) * DOT, half.max() + wide[1], DOT)
    col = lambda x: np.clip(np.round((x - e[0]) / DOT).astype(int), 0, len(e) - 1)
    a, b = col(o[:, None] - h[None]), col(o[:, None] + h[None])
    inside = np.cumsum(bare, 1)
    n = len(left)
    gain, back = None, np.empty((n, len(o), len(h)), "i2")
    moves = [(i, j) for i in (-3, -2, -1, 0, 1, 2, 3) for j in (-1, 0, 1)]
    cost = np.array([0.05 * i * i + 0.12 * abs(j) for i, j in moves], "f4")
    seen = np.empty((n, len(o), len(h)), "f4")
    held = np.zeros((n, len(o)), "f4") if read is None else -np.nan_to_num(8 * np.clip(np.abs(o[None] - read[:, None]) - 0.25, 0, None))
    for k in range(n):
        seen[k] = left[k][a] + right[k][b]
        here = seen[k] + 0.8 * (inside[k][b] - inside[k][a]) / np.maximum(b - a, 1) - 0.35 * ((h - half[k]) / 0.5)[None] ** 2 - 0.02 * np.abs(o)[:, None] + held[k][:, None]
        if gain is None:
            gain = here
            continue
        wide_ = np.pad(gain, ((3, 3), (1, 1)), constant_values=-1e6)
        many = np.stack([wide_[3 + i : 3 + i + len(o), 1 + j : 1 + j + len(h)] - c for (i, j), c in zip(moves, cost)])
        back[k] = many.argmax(0)
        gain = np.take_along_axis(many, back[k][None].astype(int), 0)[0] + here
    i, j = np.unravel_index(gain.argmax(), gain.shape)
    path = [(i, j)]
    for k in range(n - 1, 0, -1):
        di, dj = moves[back[k, i, j]]
        i, j = i + di, j + dj
        path.append((i, j))
    i, j = np.array(path[::-1]).T
    return o[i], h[j], seen[np.arange(n), i, j]


def follow(way, photo, a, long, begin, end, read=(), more=60.0, dark=()):
    """The road from metre `a` over `long` metres: [{s, c, a, half, seen, ...}] every WINDOW metres, `c` its middle, half way between its edges. `begin`, `end`: the given pieces at both cuts. `read`: [{line = [[metre, metres to the
    right of the map's line, half the width if it is another there], ...]}], where somebody says where the middle runs, because the edges are hidden or there are others close by. With `smooth = true` the places read are joined by an even
    curve over the ground and not along the map's line: that has a corner where a slip road leaves, and no road has."""
    m = np.arange(-more, long + more + 1)
    line = np.array(way.at(a + m), float)
    first = np.stack([gaussian_filter1d(line[:, j], CALM, mode="nearest") for j in (0, 1)], 1)
    said, wide = np.full(len(m), np.nan), np.full(len(m), np.nan)
    side_ = built.heading(first, False)[1]
    places, begun = first.copy(), False
    for q in read:
        x, y, h = np.array([[*p, np.nan][:3] for p in q["line"]], float).T
        x = (x - a + way.long / 2) % way.long - way.long / 2 if way.closed else x - a
        on = (m >= x[0]) & (m <= x[-1])
        said[on] = np.interp(m[on], x, y)
        wide[on] = np.interp(m[on], x[np.isfinite(h)], h[np.isfinite(h)]) if np.isfinite(h).any() else np.nan
        if not q.get("smooth"):
            places[on] = first[on] + said[on, None] * side_[on]
            continue
        k = np.stack([np.interp(x, m, first[:, j]) + y * np.interp(x, m, side_[:, j]) for j in (0, 1)], 1)
        far = np.r_[0, np.cumsum(np.hypot(*np.diff(k, axis=0).T))]
        if (np.diff(k, axis=0) * np.diff(np.stack([np.interp(x, m, first[:, j]) for j in (0, 1)], 1), axis=0)).sum(1).min() <= 0:
            raise SystemExit("[[middle]], smooth: two places read lie the wrong way round on the ground; leave out what lies inside the corner of the map's line")
        places[on] = CubicSpline(far, k)(np.interp(m[on], x, far))
        line[on], begun = places[on], True
        # Beyond its ends it goes over to the map's line within 60 m.
        for i, there, end_ in ((np.nonzero(on)[0][0], (m < x[0]) & (m > x[0] - 60), x[0]), (np.nonzero(on)[0][-1], (m > x[-1]) & (m < x[-1] + 60), x[-1])):
            fade = 0.5 + 0.5 * np.cos(np.pi * np.abs(m[there] - end_) / 60)
            line[there] = first[there] + (fade * ((places[i] - first[i]) @ side_[i]))[:, None] * side_[there]
    halves = [(q["lanes_between"][1] - q["lanes_between"][0]) / 2 for q in (begin, end)]
    lo_h = min(min(halves) - 0.9, 2.5) if max(halves) > 5.0 else min(halves) - 0.9
    seen = None
    passes = ((5.5 if max(halves) > 5.0 else 4.5, CALM), (1.4, 4.0), (0.8, 4.0))
    for reach, calm in passes[1:] if begun and np.isfinite(said).mean() > 0.8 else passes:
        line = np.stack([gaussian_filter1d(line[:, j], calm, mode="nearest") for j in (0, 1)], 1)
        s, e, rgb = pulled(way, photo, line, reach + max(halves) + 3.5)
        left, right, bare = edges(rgb, e, 6.0 if reach > 2 else 4.0)
        for p, q in dark:  # in a tunnel the photo shows what lies over it: there the road goes on beside the map's line as it came
            on = (s - more > p) & (s - more < q)
            left[on] = right[on] = bare[on] = 0
        every = int(STEP / ROW)
        k = s[::every].astype(int)
        right_ = built.heading(line, False)[1]
        known = np.where(np.isfinite(said), ((places - line) * right_).sum(1), np.nan)[k]  # measured anew from the line as it is now
        even = np.where(np.isfinite(wide[k]), wide[k], np.interp(s[::every], [0, len(m) - 1], halves))
        off, half, seen = both(left[::every], right[::every], bare[::every], e, even, reach, wide=(lo_h - even.min(), 1.6), read=known)
        off, half = gaussian_filter1d(off, 1.5, mode="nearest"), gaussian_filter1d(half, 2.0, mode="nearest")
        line = line + np.interp(np.arange(len(m)), s[::every], off)[:, None] * built.heading(line, False)[1]
    # Metres of its own: it is a little longer or shorter than the map's line.
    line = np.stack([gaussian_filter1d(line[:, j], 1.5, mode="nearest") for j in (0, 1)], 1)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    t = built.heading(line, False)[0]
    at = lambda one: (lambda g, j: d[np.hypot(*(line - g[j, 1:3]).T).argmin()])(np.array(one["rows"], float), np.abs(np.array(one["rows"], float)[:, 0]).argmin())
    d -= at(begin)
    until, turn = at(end), np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    place = np.arange(np.ceil(-30 / WINDOW) * WINDOW, until + 31, WINDOW)
    on = lambda v: np.interp(place, d, v)
    k = np.arange(len(m))
    good = maximum_filter1d(np.interp(k, s[::every], seen), 3)
    return [{"s": float(p), "c": np.array([x, y]), "a": float(w), "half": float(h), "seen": float(g), "read": bool(r > 0), "lines": [], "rims": [None, None]}
            for p, x, y, w, h, g, r in zip(place, on(line[:, 0]), on(line[:, 1]), on(turn), on(np.interp(k, s[::every], half)), on(good), on(np.isfinite(said).astype(float)))], float(until)


def sheet(way, photo, a, b, file, found=(), dot=0.05, reach=8.5, long=90):
    """The photo straight along the map's own line, for an eye to read the middle off where the program lost it: `long` metres a strip, the road from left to right, metres to the right of the map's line at the rim; the followed middle in red.
    Light and dark are pulled apart by what lies on the road: so its wheel tracks show, two in each lane, and a pavement beside it, which has none."""
    m = np.arange(a - 20.0, b + 21)  # a little more, so the ends are drawn too
    line = np.array(way.at(m), float)
    line = np.stack([gaussian_filter1d(line[:, j], CALM, mode="nearest") for j in (0, 1)], 1)
    right = built.heading(line, False)[1]
    e, strips = np.arange(-reach, reach + dot / 2, dot), []
    for p in np.arange(a, b, long):
        s = np.arange(p, min(p + long, b), dot)
        at, r = (np.stack([np.interp(s, m, v[:, j]) for j in (0, 1)], 1) for v in (line, right))
        rgb = np.nan_to_num(photo.at(at[None] + e[:, None, None] * r[None] + way.zero))
        lit = (v := rgb[np.abs(e) < 4].mean(2))[v > 70]
        lo, hi = np.percentile(lit, (4, 97)) if len(lit) > 99 else (0, 255)
        rgb = np.clip((rgb - lo) / max(hi - lo, 20) * 200 + 30, 0, 255).astype("u1")
        page = Image.new("RGB", (int(long / dot) + 40, len(e) + 26), (16, 16, 16))
        page.paste(Image.fromarray(rgb), (40, 22))
        d = ImageDraw.Draw(page)
        for v in np.arange(np.ceil(p / 10) * 10, s[-1], 10):
            d.text((40 + (v - p) / dot, 4), f"{v % way.long if way.closed else v:.0f}", fill="white", anchor="ma")
            d.line((40 + (v - p) / dot, 16, 40 + (v - p) / dot, 24), fill="yellow")
        for v in np.arange(np.ceil(-reach), reach + 0.1):
            y = 22 + (v + reach) / dot
            d.text((34, y), f"{v:+.0f}", fill="white", anchor="rm")
            d.line((36, y, 44, y), fill="yellow")
        if len(found):
            q = np.asarray(found, float)
            i = np.hypot(*(q[:, None] - line[None]).transpose(2, 0, 1)).argmin(1)
            x, y = 40 + (m[i] - p) / dot, 22 + (((q - line[i]) * right[i]).sum(1) + reach) / dot
            for u, v in zip(x, y):
                if 40 < u < page.width and 22 < v < page.height:
                    d.ellipse((u - 2, v - 2, u + 2, v + 2), outline=(255, 60, 60))
        strips.append(page)
    out = Image.new("RGB", (strips[0].width, sum(p.height + 6 for p in strips)))
    for k, p in enumerate(strips):
        out.paste(p, (0, k * (strips[0].height + 6)))
    out.save(file, quality=90)
