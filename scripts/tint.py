"""tint: the bare land's own colours and what grows on it, as two small pictures out of the photo, one point for 4 m. Trees and their
shadows, roofs, roads, water, everything drawn on the land are left out, and the ground round about goes on under them."""

import json
import re

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from fixes import corrected, drawn
from ground import Grid, fill
from road import even
from ronfile import parse

CELL = 4.0
MOST = 2048  # columns and rows that a map takes
LIGHT = np.float32([0.2126, 0.7152, 0.0722])
# How bright land is as a rule: green 0.115, golden 0.16. A photo is made as bright as its maker liked, so its middle is put here.
GREEN, GOLDEN = 0.115, 0.16
WOODEN = 0.05  # under the crowns of a wood
NATURAL = ("Grass", "DryGrass", "GoldGrass", "PaleEarth")  # grounds that take the picture's colour themselves
KINDS = ("grass", "dry grass", "pale earth", "golden grass")


def linear(a):
    a = np.arange(256) / 255 if a is None else np.asarray(a, float)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype("f4")


def picture(a):
    return (np.where(a <= 0.0031308, a * 12.92, 1.055 * np.clip(a, 1e-6, 1) ** (1 / 2.4) - 0.055) * 255 + 0.5).astype("u1")


def smaller(a, n):
    """Mean of n x n points."""
    h, w = a.shape[0] // n, a.shape[1] // n
    a = a[: h * n, : w * n]
    return a.reshape(h, n, w, n, *a.shape[2:]).mean((1, 3), dtype="f4")


def line_of(t):
    """The line of the map file that names the pictures."""
    name = lambda v: f'Some("{v}")' if v else "None"
    n = lambda v: f"{float(v):.2f}".rstrip("0") + ("0" if float(v) == int(v) else "")
    return f"tint: Some((colour: {name(t.get('colour'))}, kind: {name(t.get('kind'))}, at: ({n(t['at'][0])}, {n(t['at'][1])}), cell_m: {n(t['cell_m'])}, size: ({t['size'][0]}, {t['size'][1]}))),"


def from_above(folder):
    """The photo as light on its grid, about 0.5 m a point, else the laser points' own colours; and whether it is a coarse one."""
    if (folder / "photo.npz").is_file():
        p = np.load(folder / "photo.npz")
        step = float(p["step"])
        n = max(1, round(0.5 / step)) if step < 0.5 else 1
        rgb = smaller(linear(None)[p["rgb"]], n)
        west, _, _, north = p["box"]
        step *= n
        grid = Grid([west, north - rgb.shape[0] * step, west + rgb.shape[1] * step, north], step)
        grid.w, grid.h = rgb.shape[1], rgb.shape[0]
        return rgb, grid, float(p["cell"]) > 1.2
    p = np.load(folder / "points.npz") if (folder / "points.npz").is_file() else {}
    if "r" not in p or not p["r"].any():
        raise SystemExit("there is no photo of this place and the laser has no colours: the land keeps the one ground that `surface` in the recipe names")
    x, y = p["x"], p["y"]
    grid = Grid([x.min(), y.min(), x.max(), y.max()], 0.5)
    k, ok = grid.cells(x, y)
    empty = grid.mean(k, p["r"][ok])[1] == 0
    beyond = nd.distance_transform_edt(empty) > 4  # smaller holes lie between two points
    rgb = np.dstack([fill(linear(np.clip(grid.mean(k, p[c][ok])[0] / 255, 0, 1)), empty) for c in "rgb"])
    return np.where(beyond[..., None], 0, rgb), grid, False


def filled(grid, shapes):
    image = Image.new("1", (int(grid.w), int(grid.h)))
    pen = ImageDraw.Draw(image)
    for q in shapes:
        if len(q) >= 3:
            pen.polygon([tuple(v) for v in grid.pixel(np.asarray(q, float))], fill=1, outline=1)
    return image, pen


def covered(grid, t, woods=()):
    """Where something is known that is not bare land: what the trace has, and whole woods, whose crowns would pass for dark grass."""
    image, pen = filled(grid, [a["points"] for a in t["areas"] if a["kind"] not in NATURAL] + [h["points"] for h in t["houses"]] + list(woods))
    for x, y, high in (x["tree"][:3] for x in t["trees"]):
        (i, j), r = grid.pixel([x, y]), (1.0 + 0.3 * high) / grid.cell
        pen.ellipse([i - r, j - r, i + r, j + r], fill=1)
    return nd.binary_dilation(np.array(image), iterations=max(1, round(1.5 / grid.cell)))


def grey_road(rgb, grid, line):
    """What each colour is taken times so that the road is grey, as asphalt is: a photo is often bluish all over, and so would be its grass."""
    p = np.floor(grid.pixel(line)).astype(int)
    p = p[(p >= 1).all(1) & (p[:, 0] < grid.w - 1) & (p[:, 1] < grid.h - 1)]
    if len(p) < 50:
        return np.ones(3, "f4")
    v = nd.uniform_filter(rgb, (3, 3, 1))[p[:, 1], p[:, 0]]
    v = v[v.sum(1) > 0.01]
    # Crowns over the road and their shadows are the dark half of it.
    v = np.median(v[v @ LIGHT >= np.median(v @ LIGHT)], 0)
    return np.clip((v @ LIGHT) / v, 0.7, 1.4).astype("f4")


def land_only(rgb, grid, t, coarse, woods=()):
    """Colours of the photo as light, and where it shows bare land. `coarse`: a picture of 2 m or so, in which a tree is a single dot."""
    grow = lambda m, metres: nd.binary_dilation(m, iterations=max(1, round(metres / grid.cell)))
    has = rgb.sum(2) > 0.01
    if not has.any():
        raise SystemExit("the photo is empty here")
    seen = np.maximum(rgb, 1e-4) ** (1 / 2.2)  # as the eye sees it
    colour = 1 - seen.min(2) / seen.max(2)
    # Haze lies as an even veil over all, most of it blue; the darkest shadows show how much. Without shadows it cannot be told.
    dark, usual = np.percentile(rgb[has][::7], (0.5, 50), axis=0).astype("f4")
    rgb = np.maximum(rgb - np.minimum(0.8 * dark, 0.2 * usual), 1e-4)
    rgb *= grey_road(rgb, grid, even(np.array([n["at"] for n in t["nodes"]])))
    y = rgb @ LIGHT
    r, g, b = np.moveaxis(rgb, 2, 0)
    middle = np.array([n["at"] for n in t["nodes"]])
    half = max(max(n["l"], n["r"]) for n in t["nodes"])
    n = max(1, round(2 / grid.cell))
    q = np.stack(np.meshgrid(np.arange(0, grid.w, n), np.arange(0, grid.h, n)), -1)
    far = cKDTree(even(middle)).query(grid.metres(q), workers=4)[0].astype("f4")
    far = np.repeat(np.repeat(far, n, 0), n, 1)[: grid.h, : grid.w]
    known = covered(grid, t, woods)
    bad = ~has | known | (far < half + 2)
    # What is much darker than the land within some 50 m is a crown or a shadow, what is much brighter a roof, sand or a wall.
    s = max(1, round(4 / grid.cell))
    # Bright asphalt all round must not make grass a shadow: what has hardly a colour does not count.
    grown = has & ~known & (colour > 0.16)
    if grown.mean() < 0.005:
        grown = has
    share = smaller(grown.astype("f4"), s)
    some = np.where(share > 0.2, smaller(np.where(grown, y, 0).astype("f4"), s) / np.maximum(share, 1e-6), np.nan)
    hole = np.isnan(some)
    some = some[tuple(nd.distance_transform_edt(hole, return_distances=False, return_indices=True))]
    wide = nd.median_filter(some, 13)
    wide = np.repeat(np.repeat(wide, s, 0), s, 1)
    wide = np.pad(wide, ((0, grid.h - wide.shape[0]), (0, grid.w - wide.shape[1])), "edge")
    soft = nd.gaussian_filter(y, 0.7 / grid.cell) if not coarse else y
    bad |= grow(soft < 0.62 * wide, 1.5) | grow(soft > 2.6 * wide, 2)
    # Water, blue and red roofs, green and turquoise paint: nothing that grows is so poor in red.
    bad |= grow((b > 0.9 * g) | (r > 1.8 * g) | (r < 0.42 * g), 2)
    # Asphalt and concrete have hardly a colour. Where the whole land has little, less counts as none.
    colour = nd.gaussian_filter(colour, 0.5 / grid.cell) if not coarse else colour
    usual = float(np.median(colour[~bad])) if (~bad).any() else 0.4
    bad |= grow(nd.binary_opening(colour < min(0.2, 0.6 * usual)), 2)
    # Gravel beside the lap that nobody drew.
    bad |= (far < 60) & grow(nd.binary_opening(soft > 1.45 * wide, iterations=max(1, round(1.5 / grid.cell))), 3)
    return rgb, ~bad, has


def onto_cells(rgb, ok, grid, at, size):
    """The median of the bare land in each 4 m, and in which of them enough of it is seen. Row 0 is the northernmost."""
    out, seen = np.zeros((size[1], size[0], 3), "f4"), np.zeros((size[1], size[0]), bool)
    n = max(1, round(CELL / grid.cell))
    top = at[1] + size[1] * CELL
    # Photo's points in the picture's cells, by the middle of each point.
    i = np.floor((grid.box[0] + (np.arange(grid.w) + 0.5) * grid.cell - at[0]) / CELL).astype(int)
    j = np.floor((top - grid.box[3] + (np.arange(grid.h) + 0.5) * grid.cell) / CELL).astype(int)
    for row in np.unique(j[(j >= 0) & (j < size[1])]):
        rows = np.flatnonzero(j == row)
        some, good = rgb[rows[0] : rows[-1] + 1], ok[rows[0] : rows[-1] + 1]
        k, inside = np.broadcast_to(i, good.shape), good & (i >= 0) & (i < size[0])
        k, v = k[inside], some[inside]
        count = np.bincount(k, minlength=size[0])
        begin = np.r_[0, np.cumsum(count)]
        enough = np.flatnonzero(count >= max(1, 0.22 * n * n))
        for c in range(3):
            q = v[np.lexsort((v[:, c], k)), c]
            out[row, enough, c] = q[(begin[enough] + begin[enough + 1]) // 2]
        seen[row, enough] = True
    return out, seen


def gone_on(cells, seen):
    """The land goes on under what covers it: small holes from close by, large ones from farther."""
    out, done, q = cells.copy(), seen.copy(), seen.astype("f4")
    for wide in (1.2, 2.5, 5, 10, 25):
        w = nd.gaussian_filter(q, wide)
        m = ~done & (w > 0.12)
        for c in range(3):
            out[m, c] = nd.gaussian_filter(cells[..., c] * q, wide)[m] / w[m]
        done |= m
    # Where nothing is seen far and wide, as beyond the photo, it runs over softly into what is usual here.
    if not done.all():
        w = nd.gaussian_filter(q, 25)
        near = np.clip(w * 8, 0, 1)
        for c in range(3):
            v = nd.gaussian_filter(cells[..., c] * q, 25) / np.maximum(w, 1e-6)
            out[~done, c] = (v * near + np.median(cells[seen, c]) * (1 - near))[~done]
    return np.dstack([nd.gaussian_filter(nd.median_filter(out[..., c], 3), 0.55) for c in range(3)])


def kinds(rgb):
    r, g, y = rgb[..., 0], rgb[..., 1], rgb @ LIGHT
    kind = np.full(y.shape, 1, "u1")
    kind[(r > 1.05 * g) & (y > 0.115)] = 3
    kind[y > 0.21] = 2
    kind[(g >= r) & (y < 0.15)] = 0
    return nd.median_filter(kind, 3)


def tint(recipe, folder, place):
    file, note = place / "map.map.ron", folder / "tint.json"
    if not file.is_file():
        raise SystemExit(f"{file} is not there: run 'write' first")
    t, _ = corrected(json.loads((folder / "trace.json").read_text()), recipe["corrections"])
    t, by_hand = drawn(t, recipe)
    given = by_hand.get("tint")
    names = [(given or {}).get(k) or f"ground_{v}.png" for k, v in (("colour", "tint"), ("kind", "kind"))]
    # Pictures that somebody made with more care are not painted over.
    if any((place / n).is_file() for n in names) and not note.is_file():
        raise SystemExit(f"{place} has {' and '.join(n for n in names if (place / n).is_file())} already, not made here: take them away first, or work in another folder with --to")
    rgb, grid, coarse = from_above(folder)
    town = place / "town.ron"
    woods = [w for w in parse(town.read_text()).get("woods") or [] if len(w) >= 3] if town.is_file() else []
    rgb, ok, has = land_only(rgb, grid, t, coarse, woods)
    if ok.sum() < 0.01 * has.sum():
        raise SystemExit("hardly any bare land is to be seen in the photo: no colours could be taken from it")
    if given:
        if float(given["cell_m"]) != CELL:
            raise SystemExit(f"{recipe['drawn']}: tint: cell_m is {given['cell_m']}, this makes pictures of {CELL:.0f} m")
        at, size = given["at"], given["size"]
    else:
        at = [int(np.ceil(v / CELL) * CELL) for v in grid.box[:2]]
        size = [int(min((grid.box[k + 2] - at[k]) // CELL, MOST)) for k in (0, 1)]
    cells, seen = onto_cells(rgb, ok, grid, at, size)
    # A speck between two things is no ground: at least 100 square metres in one piece.
    piece, _ = nd.label(seen, np.ones((3, 3)))
    seen &= np.bincount(piece.ravel())[piece] >= 6
    if not seen.any():
        raise SystemExit("the photo does not lie where the pictures are to be")
    land = gone_on(cells, seen)
    middle = np.median(land[seen], 0)
    dry = np.clip((middle[0] / middle[1] - 1) / 0.3, 0, 1)
    land *= (GREEN + (GOLDEN - GREEN) * dry) / np.median((land @ LIGHT)[seen])
    y = (land @ LIGHT)[..., None]
    land = np.clip(y + (land - y) * 1.08, 0.02, 0.5)
    kind = kinds(land)
    if woods:
        # A wood's floor is dark and has the colour of its crowns, not that of the field beside it.
        crowns, wood = onto_cells(rgb, np.array(filled(grid, woods)[0]) & has, grid, at, size)
        crowns = np.dstack([nd.gaussian_filter(crowns[..., c] * wood, 3) for c in range(3)])
        crowns *= WOODEN / np.maximum(crowns @ LIGHT, 1e-6)[..., None]
        share = nd.gaussian_filter(wood.astype("f4"), 0.8)[..., None]
        land = np.clip(land * (1 - share) + crowns * share, 0.015, 0.5)
        kind[wood] = 0
    Image.fromarray(picture(land)).save(place / names[0], optimize=True)
    Image.fromarray(kind).save(place / names[1], optimize=True)
    made = given or {"colour": names[0], "kind": names[1], "at": at, "cell_m": CELL, "size": size}
    note.write_text(json.dumps(made))
    # The map names them; `write` does it by itself from now on.
    text = file.read_text()
    text = re.sub(r"\n +tint: Some\(.*", "", text)
    file.write_text(re.sub(r"(\n        heights: Some\(.*(?:\n        surface: .*)?)", lambda m: f"{m[1]}\n        {line_of(made)}", text, count=1))
    line = np.array([q["at"] for q in t["nodes"]])
    rim = min((line - at).min(), (np.array(at) + np.array(size) * CELL - line).min())
    share = np.bincount(kind.ravel(), minlength=4) / kind.size
    print(f"  bare land seen in {100 * seen.mean():.0f} % of {size[0]} x {size[1]} squares of {CELL:.0f} m, the rest goes on from round about")
    print("  " + ", ".join(f"{k} {100 * s:.0f} %" for k, s in zip(KINDS, share) if s > 0.004))
    if rim < 100:
        print(f"  look: the pictures end {max(rim, 0):.0f} m from the road, and over their last 60 m the land goes back to `surface`")
    print(f"{place / names[0]} and {names[1]}: look at them beside the photo")
