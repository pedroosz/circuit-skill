"""check, for every circuit: does an edge of the finished road waver, does it lie where the photo shows it? The written road is worked
out in full. Beside its edges are put the evenest road that they allow (`asbuilt.py`): what bulges out of that nobody has built. And the
photo's edges, looked for anew. The road is also drawn unrolled over the photo and pulled wide: there a bulge of a hand's breadth is seen
at a glance, and so is whatever else runs along the road."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import median_filter

import asbuilt
import built
import road
from ground import Grid
from ronfile import Named, parse

OFF = 0.25  # metres: an edge that leaves the even one by more
LONG = 8  # over so many metres
BESIDE = 0.5  # and one that lies so far beside the photo's
FINE = 0.7  # a photo with larger points shows no edges


def outlines(place):
    """The areas of the written map that are given as points: name, points."""
    land = parse((place / "map.map.ron").read_text()).get("land") or {}
    out = []
    for a in land.get("areas") or []:
        shape = a["shape"]
        if isinstance(shape, Named) and shape.tag == "Outline":
            v = shape.value
            out.append((a["id"], np.array(v[0] if isinstance(v, tuple) and len(v) == 1 else v, float)))
    return out


def photo_of(folder):
    file = folder / "photo.npz"
    if not file.is_file():
        return None
    p = np.load(file)
    if float(p["cell"]) > FINE:
        return None
    return Grid(p["box"], float(p["step"]), float(p["cell"])), p["rgb"].astype("f4")


def even_road(c, half):
    """The evenest road beside this one: metres from the middle `c` to its left and its right edge."""
    right = built.heading(c)[1]
    ends = [c - right * half[:, None], c + right * half[:, None]]

    def look(at, across, wide, turn):
        l, r = (road.reach_to(at, across, s, e) for s, e in zip((-1, 1), ends))
        return np.where(np.isfinite(l), l, wide), np.ones(len(at)), np.where(np.isfinite(r), r, wide), np.ones(len(at))

    new, wide, _, _ = asbuilt.fit(c, half, look)
    across = built.heading(new)[1]
    l, r = (road.reach_to(c, right, s, new + s * across * wide[:, None]) for s in (-1, 1))
    return np.where(np.isfinite(l), l, half), np.where(np.isfinite(r), r, half)


def runs(on, least):
    """(first, one after the last) of every run of yes on a closed row; the last may lie past the end."""
    n = len(on)
    return [(a, b) for a, b in built.runs_of(np.r_[on, on]) if b - a >= least and a < n and not (a == 0 and on[-1])]


def waver(c, half, photo, real=(), drawn=()):
    """What is wrong with the edges of the road with the middle `c` (metre by metre) and half the width `half`: [(what, side, from, to, at,
    metres outwards)], and the lines for the pictures. `real`: [from, to, why], stretches that somebody looked at and found true.
    `drawn`: the [[edge]] lines of the recipe: what a person read off the photo is where the road has to be."""
    n = len(c)
    l, r = even_road(c, half)
    off = np.abs(np.r_[half - l, half - r])
    print(f"  edges beside the evenest road that they allow: {100 * np.median(off):.0f} cm in the middle, 95 % within {100 * np.percentile(off, 95):.0f}, most {100 * off.max():.0f} cm")
    found = []

    def gather(what, side, v, over, least):
        for way in (1, -1):
            for a, b in runs(v * way > over, least):
                k = np.arange(a, b) % n
                at = int(k[np.argmax(v[k] * way)])
                found.append((what, side, a, b % n, at, float(v[at])))

    seen = None
    if photo:
        (sl, wl), (sr, wr) = built.lines(*photo, c, built.heading(c)[1], half, 1.8)
        seen = [(sl, wl), (sr, wr)]
        away = np.abs(np.r_[(half - sl)[wl > 0.4], (half - sr)[wr > 0.4]])
        print(f"  edges beside the photo's: {100 * np.median(away):.0f} cm in the middle, 95 % within {100 * np.percentile(away, 95):.0f}, most {100 * away.max():.0f} cm; the photo shows {100 * (np.r_[wl, wr] > 0.4).mean():.0f} % of them")
    else:
        print("  no photo fine enough to lay the edges on")
    *hand, dl, dr = road.by_hand(c, built.heading(c)[1], half, half, drawn)
    for k, (side, v) in enumerate((("left", l), ("right", r))):
        gather("BESIDE THE LINE DRAWN BY HAND", side, np.where((dl, dr)[k], half - hand[k], 0), BESIDE, LONG)
        gather("WAVERS", side, half - v, OFF, LONG)
        if photo:
            s, w = seen[k]
            gather("BESIDE THE PHOTO", side, np.where(median_filter(w, 9, mode="wrap") > 0.4, median_filter(half - s, 9, mode="wrap"), 0), BESIDE, LONG)
    bad = []
    for what, side, a, b, k, much in sorted(found, key=lambda f: -abs(f[5])):
        why = next((w for p, q, w in real if (p <= k <= q if p <= q else k >= p or k <= q)), None)
        print(f"  {what}{'' if why is None else ' (' + why + ')'}: {side} edge, {a} to {b} m, {abs(much):.2f} m too far {'out' if much > 0 else 'in'} at {k} m, {tuple(c[k].round().astype(int).tolist())} on the map")
        if why is None:
            bad.append((what, side, a, b, k, much))
    if not found:
        print("  no edge wavers" + (", and all lie on the photo's" if photo else ""))
    return bad, (l, r, seen)


def unrolled(folder, c, half, even, photo, areas, bad, reach=13.0, row=300, px=6, py=20):
    """Pictures unrolled/NNNN.jpg, NNNN the first metre: the photo as a straight road, 300 m a row."""
    grid, rgb = photo
    right, n = built.heading(c)[1], len(c)
    out = folder / "unrolled"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    from beside import Road

    way = Road(c, right, half, half)
    flat = []
    for _, q in areas:
        q = road.even(q, 1.0)
        i, side, off = way.place(q)
        flat.append((i, side * (off + half[i]), off < reach))
    l, r, seen = even
    for first in range(0, n, 3 * row):
        im = Image.new("RGB", (row * px, int(6 * reach * py)), "black")
        for q in range(3):
            a = first + q * row
            if a >= n:
                break
            s = a + np.arange(row * px) / px
            ring = lambda v: np.interp(s, np.arange(n), v, period=n)
            o = np.arange(int(2 * reach * py)) / py - reach
            xy = np.stack([ring(c[:, k])[None] + o[:, None] * ring(right[:, k])[None] for k in (0, 1)], 2)
            part = Image.fromarray(np.clip(np.stack([grid.at(rgb[..., k], xy) for k in range(3)], 2), 0, 255).astype("u1"))
            d = ImageDraw.Draw(part)
            line = lambda v, colour, wide: d.line([(x, (y + reach) * py) for x, y in enumerate(v)], fill=colour, width=wide)
            for i, y, ok in flat:
                for p in range(len(i)):
                    if ok[p] and ok[p - 1] and a <= i[p] < a + row and abs(int(i[p]) - int(i[p - 1])) < 6:
                        d.line([((i[p - 1] - a) * px, (y[p - 1] + reach) * py), ((i[p] - a) * px, (y[p] + reach) * py)], fill=(127, 176, 255))
            line(-ring(l), "white", 1), line(ring(r), "white", 1)
            line(-ring(half), (0, 224, 255), 2), line(ring(half), (255, 80, 48), 2)
            for sign, (v, w) in zip((-1, 1), seen):
                for m in range(a, min(a + row, n)):
                    if w[m] > 0.4:
                        x, y = (m - a) * px, (sign * v[m] + reach) * py
                        d.rectangle([x, y, x + 1, y + 1], fill="magenta")
            for _, side, _, _, k, much in bad:
                if a <= k < a + row:
                    x, y = (k - a) * px, ((-1 if side == "left" else 1) * half[k] + reach) * py
                    d.ellipse([x - 60, y - 30, x + 60, y + 30], outline="yellow", width=3)
                    d.text((x + 64, y - 6), f"{abs(much):.2f} m too far {'out' if much > 0 else 'in'}", fill="yellow")
            for m in range(0, row, 20):
                d.text((m * px + 2, 2), str((a + m) % n), fill="yellow")
            im.paste(part, (0, q * part.height))
        im.save(out / f"{first:04}.jpg", quality=88)
    print(f"  {out}: the road unrolled over the photo, {2 * reach:.0f} m wide, across {py / px:.0f} times as large as along; blue and red the map's edges, white the even ones, dots what the photo shows")


def edges(recipe, folder, place, line=None):
    """The whole check; says how many places are not good."""
    from proof import road_of

    way, photo = road_of(place, line), photo_of(folder)
    import levels

    # Under a deck and in a tunnel the photo shows something else, and beside those places the edge goes over from the one to the other.
    told, n = levels.read(place), len(way)
    hidden = levels.of_line(place, way) == levels.TUNNEL
    if told:
        for q in told["overs"]:
            line = np.array(q["line"])
            hidden |= np.hypot(*(way[:, None, :2] - line[None, :, :2]).transpose(2, 0, 1)).min(1) < q["wide"] / 2 + 3
        mark = levels.of_line(place, way)
        hidden |= levels.below(way[:, :2], way[:, 3], way[:, 3], levels.meetings(way[:, :2]), mark)
    real = [*recipe.get("edges_are_right", ()), *([(a - 6) % n, (b + 6) % n, "nobody sees the road there from above"] for a, b in runs(hidden, 1))]
    bad, even = waver(way[:, :2], way[:, 3], photo, real, recipe.get("edge", ()))
    if photo:
        unrolled(folder, way[:, :2], way[:, 3], even, photo, outlines(place), bad)
    return len(bad)
