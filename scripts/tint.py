"""tint: the bare land's own colours and what grows on it, as two small pictures out of the photo, one point for 4 m. Trees and their
shadows, roofs, roads, water, everything drawn on the land are left out, and the ground round about goes on under them.
Out of a sharp photo come two large pictures more: the same land with all that the photo shows of it, and how worn the paved ground is."""

import json
import re

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from fixes import told
from ground import Grid, fill
from road import even
from ronfile import parse

CELL = 4.0
MOST = 2048  # columns and rows that a map takes
SHARP, WORN = "ground_photo.jpg", "ground_worn.jpg"  # as large as the other two; for Blender alone, no map names them
WIDEST = 8192  # columns and rows of the sharp picture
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
    haze = np.minimum(0.8 * dark, 0.2 * usual)
    rgb = np.maximum(rgb - haze, 1e-4)
    grey = grey_road(rgb, grid, even(np.array([n["at"] for n in t["nodes"]])))
    rgb *= grey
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
    crowns = grow(soft < 0.62 * wide, 1.5) | grow(soft > 2.6 * wide, 2)
    bad |= crowns
    # Water, blue and red roofs, green and turquoise paint: nothing that grows is so poor in red.
    roofs = grow((b > 0.9 * g) | (r > 1.8 * g) | (r < 0.42 * g), 2)
    bad |= roofs
    # Rock, tracks and gravel are no colour of the land, but they are the ground: the sharp picture keeps them.
    hidden = ~has | known | (far < half - 1) | crowns | roofs
    # Asphalt and concrete have hardly a colour. Where the whole land has little, less counts as none.
    colour = nd.gaussian_filter(colour, 0.5 / grid.cell) if not coarse else colour
    usual = float(np.median(colour[~bad])) if (~bad).any() else 0.4
    bad |= grow(nd.binary_opening(colour < min(0.2, 0.6 * usual)), 2)
    # Gravel beside the lap that nobody drew.
    bad |= (far < 60) & grow(nd.binary_opening(soft > 1.45 * wide, iterations=max(1, round(1.5 / grid.cell))), 3)
    return rgb, ~bad, has, {"hidden": hidden, "haze": haze, "grey": grey, "far": far, "half": half}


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


def between(cells, at, x, y):
    """The picture of 4 m a point, softly, at these places of the map."""
    i = np.clip((x - at[0]) / CELL - 0.5, 0, cells.shape[1] - 1.001)
    j = np.clip((at[1] + cells.shape[0] * CELL - y) / CELL - 0.5, 0, cells.shape[0] - 1.001)
    b, a = i.astype(int), j.astype(int)
    u, v = (i - b).astype("f4")[..., None], (j - a).astype("f4")[..., None]
    return (cells[a, b] * (1 - u) + cells[a, b + 1] * u) * (1 - v) + (cells[a + 1, b] * (1 - u) + cells[a + 1, b + 1] * u) * v


def sharp(folder, grid, about, plain, land, bright, at, size):
    """The land as sharp as the photo has it, in the light and colour of the small picture. Where something hides it stands the small picture's colour with the
    grain of open land from some metres away. `plain`: the small picture before it was made brighter `bright` times."""
    p = np.load(folder / "photo.npz")
    photo, step, (west, _, _, north) = p["rgb"], float(p["step"]), p["box"]
    lit = np.maximum(linear(None)[:, None] - about["haze"], 1e-4) * about["grey"]  # each of the 256 steps of each colour as light
    lit = lit.astype("f4")
    cell = max(step, max(size) * CELL / WIDEST)
    wide, high = (int(v * CELL / cell) for v in size)
    x, y = at[0] + (np.arange(wide) + 0.5) * cell, at[1] + size[1] * CELL - (np.arange(high) + 0.5) * cell
    column = lambda v: np.clip(((v - west) / step).astype(int), 0, photo.shape[1] - 1)
    row = lambda v: np.clip(((north - v) / step).astype(int), 0, photo.shape[0] - 1)
    soft = nd.gaussian_filter(about["hidden"].astype("f4"), 0.6)
    on = lambda x, y: (np.clip(((grid.box[3] - y) / grid.cell).astype(int), 0, grid.h - 1), np.clip(((x - grid.box[0]) / grid.cell).astype(int), 0, grid.w - 1))
    # From close by first; what lies far away is another meadow. The rims of what hides the land would come again and again, so they give none.
    ways = [(d * np.cos(a), d * np.sin(a)) for d, a in zip(np.geomspace(9, 160, 22), np.arange(22) * 2.4)]
    bare = nd.distance_transform_edt(~about["hidden"]) * grid.cell > 3
    out = np.empty((high, wide, 3), "u1")
    light = lambda some: np.stack([lit[..., c][some[..., c]] for c in range(3)], -1)
    for k in range(0, high, 256):
        q = y[k : k + 256]
        got = light(photo[np.ix_(row(q), column(x))])
        v = got @ LIGHT
        got = bright * (v[..., None] + (got - v[..., None]) * 1.08)
        gone = np.clip(soft[np.ix_(*on(x, q))] * 2, 0, 1)
        r, c = np.nonzero(gone > 0)
        if len(r):
            px, py, grain = x[c], q[r], np.ones((len(r), 3), "f4")
            open_ = np.arange(len(r))
            for dx, dy in ways:
                there = px[open_] + dx, py[open_] + dy
                good = bare[on(*there)]
                sx, sy = there[0][good], there[1][good]
                grain[open_[good]] = np.clip(light(photo[row(sy), column(sx)]) / np.maximum(between(plain, at, sx, sy), 1e-3), 0.55, 1.7)
                open_ = open_[~good]
            much = gone[r, c][:, None]
            got[r, c] = got[r, c] * (1 - much) + between(land, at, px, py) * grain * much
        out[k : k + 256] = picture(np.clip(got, 0.01, 0.6))
    return Image.fromarray(out), cell


def worn(rgb, grid, t, about):
    """How much lighter or darker paved ground is at each place than it is as a rule: rubber, patches, stains. Paint, cars and the shadows of trees are left out."""
    y = rgb @ LIGHT
    out = np.ones(y.shape, "f4")
    shapes = [np.array(filled(grid, [a["points"]])[0]) for a in t["areas"] if a["kind"] not in (*NATURAL, "Paint")]
    edge = [np.array([np.array(n["at"]) + np.array(n["right"]) * s * n[k] for n in t["nodes"]]) for s, k in ((-1, "l"), (1, "r"))]
    road = Image.new("1", (int(grid.w), int(grid.h)))
    pen = ImageDraw.Draw(road)
    for i in range(len(edge[0])):
        a = i - 1
        pen.polygon([tuple(v) for v in grid.pixel(np.array([edge[0][a], edge[0][i], edge[1][i], edge[1][a]]))], fill=1)
    for on in [*shapes, np.array(road)]:
        box = nd.find_objects(on.astype("u1"))
        if not box:
            continue
        on, v = on[box[0]], y[box[0]]
        inner = nd.binary_erosion(on, iterations=max(1, round(0.9 / grid.cell)))
        if inner.sum() < 50:
            continue
        usual = np.median(v[inner])
        good = inner & (v > 0.55 * usual) & (v < 1.6 * usual)
        # Against its own neighbourhood of some 30 m: a cloud's shadow or a haze is no wear.
        w = nd.gaussian_filter(good.astype("f4"), 30 / grid.cell)
        near = nd.gaussian_filter(np.where(good, v, 0), 30 / grid.cell) / np.maximum(w, 1e-4)
        ratio = v / np.maximum(near, 1e-4)
        good &= (ratio > 0.62) & (ratio < 1.4)
        good = nd.binary_erosion(good, iterations=1)
        share = nd.gaussian_filter(good.astype("f4"), 0.8)
        got = nd.gaussian_filter(np.where(good, ratio, 0), 0.5) / np.maximum(nd.gaussian_filter(good.astype("f4"), 0.5), 1e-3)
        out[box[0]] = np.where(on, 1 + (np.where(good, np.clip(got, 0.6, 1.4), 1) - 1) * share, out[box[0]])
    return Image.fromarray((np.clip(out / 2, 0, 1) * 255 + 0.5).astype("u1"))


def tint(recipe, folder, place):
    file, note = place / "map.map.ron", folder / "tint.json"
    if not file.is_file():
        raise SystemExit(f"{file} is not there: run 'write' first")
    t, by_hand, *_ = told(recipe, folder)
    given = by_hand.get("tint")
    names = [(given or {}).get(k) or f"ground_{v}.png" for k, v in (("colour", "tint"), ("kind", "kind"))]
    # Pictures that somebody made with more care are not painted over.
    if any((place / n).is_file() for n in names) and not note.is_file():
        raise SystemExit(f"{place} has {' and '.join(n for n in names if (place / n).is_file())} already, not made here: take them away first, or work in another folder with --to")
    rgb, grid, coarse = from_above(folder)
    town = place / "town.ron"
    woods = [w for w in parse(town.read_text()).get("woods") or [] if len(w) >= 3] if town.is_file() else []
    rgb, ok, has, about = land_only(rgb, grid, t, coarse, woods)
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
    plain = land = gone_on(cells, seen)
    middle = np.median(land[seen], 0)
    dry = np.clip((middle[0] / middle[1] - 1) / 0.3, 0, 1)
    bright = (GREEN + (GOLDEN - GREEN) * dry) / np.median((land @ LIGHT)[seen])
    land = land * bright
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
    for name in (SHARP, WORN):
        (place / name).unlink(missing_ok=True)
    if not coarse and not given and (folder / "photo.npz").is_file():
        big, cell = sharp(folder, grid, about, plain, land, bright, at, size)
        big.save(place / SHARP, quality=90)
        one = worn(rgb, grid, t, about)
        # The same piece of land as the others show.
        x0, y0 = (at[0] - grid.box[0]) / grid.cell, (grid.box[3] - at[1] - size[1] * CELL) / grid.cell
        w, h = (round(v * CELL / grid.cell) for v in size)
        one.transform((w, h), Image.AFFINE, (1, 0, x0, 0, 1, y0), Image.BILINEAR, fillcolor=128).save(place / WORN, quality=88)
        print(f"  and the land as sharp as the photo, {cell:.2f} m a point: {SHARP}, {(place / SHARP).stat().st_size / 1e6:.0f} MB")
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
