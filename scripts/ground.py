"""Pictures from above out of the points: colours, how much laser light came back, the bare ground, what stands on it."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, grey_opening, map_coordinates

# Kinds of laser points by the common standard (LAS 1.4), in one place for all who ask. What is surely no ground: low, middle and high plants, houses, mistakes far below and far above.
STANDING = (3, 4, 5, 6, 7, 18)
BRIDGE = 17
OBJECT = 255  # ours, in no survey's files: "something stands there", from surveys that put trees, cars, rails and the decks of bridges into one kind
KINDS = {"unknown": 1, "ground": 2, "plants": 5, "house": 6, "mistake": 7, "water": 9, "object": OBJECT}

TILT = 2.0  # metres: with wider cells a road's fall from side to side is not in a height model
HILLS = 20.0  # metres: with wider cells nothing smaller than a hill is in it


def how(cell):
    """What a terrain model with cells so wide is worth, in the words of `known`."""
    return "measured" if cell <= 1.25 * TILT else "drawn" if cell <= HILLS else "rough"


def known(folder):
    """How the heights of this place are known; everything that is done to its ground hangs on it. "measured": a laser, or a terrain model so fine that a road's
    tilt is in it: the ground is as it was found, and nobody makes it nicer. "drawn": contour lines or wide cells: right in the large, and a guess between. "rough":
    the world's 30 m, and other models as wide, in which nothing smaller than a hill is true."""
    if (folder / "points.npz").is_file():
        return "measured"
    if not (folder / "heights.npz").is_file():
        return "rough"
    f = np.load(folder / "heights.npz")
    if "how" in f:
        return str(f["how"])
    return "rough" if not f["fine"] else how(f["cell"])


class Grid:
    """Square cells over a box (west, south, east, north); row 0 is the northernmost, as in a picture."""

    def __init__(self, box, cell, sharp=None):
        """`sharp`: how large the points of the picture were before it was laid on these cells, if larger."""
        self.box, self.cell, self.sharp = np.asarray(box, float), cell, max(sharp or 0, cell)
        self.w, self.h = (np.ceil((self.box[2:] - self.box[:2]) / cell)).astype(int)

    def cells(self, x, y):
        """Number of the cell of every point, and which points lie inside."""
        i, j = np.floor((x - self.box[0]) / self.cell).astype(int), np.floor((self.box[3] - y) / self.cell).astype(int)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        return (j * self.w + i)[ok], ok

    def pixel(self, p):
        """Metres to picture coordinates (column, row); the middle of the first cell is 0, 0."""
        p = np.asarray(p, float)
        return np.stack([(p[..., 0] - self.box[0]) / self.cell - 0.5, (self.box[3] - p[..., 1]) / self.cell - 0.5], -1)

    def metres(self, q):
        q = np.asarray(q, float)
        return np.stack([self.box[0] + (q[..., 0] + 0.5) * self.cell, self.box[3] - (q[..., 1] + 0.5) * self.cell], -1)

    def at(self, image, p, order=1):
        q = self.pixel(p)
        return map_coordinates(image, [q[..., 1], q[..., 0]], order=order, mode="nearest", output=np.float32)

    def mean(self, k, v):
        n = np.bincount(k, minlength=self.w * self.h)
        s = np.bincount(k, v, minlength=self.w * self.h)
        return (s / np.maximum(n, 1)).reshape(self.h, self.w).astype("f4"), n.reshape(self.h, self.w)

    def lowest(self, k, v, start=np.inf, pick=np.minimum):
        out = np.full(self.w * self.h, start, "f4")
        pick.at(out, k, v.astype("f4"))
        return out.reshape(self.h, self.w)


def in_rows(grid, colours, rows=256):
    """A picture of three colours on the grid, made some rows at a time: the places of all its points at once take many times the room of the picture itself.
    `colours`: what stands at places in metres."""
    out = np.empty((grid.h, grid.w, 3), "f4")
    for j in range(0, grid.h, rows):
        jj, ii = np.mgrid[j : min(j + rows, grid.h), 0 : grid.w]
        out[j : j + rows] = colours(grid.metres(np.stack([ii, jj], -1)))
    return out


def by_name(kind, names):
    """A survey's own numbers for its kinds of points as the standard's. `names`: {"20": "object"}, as the recipe says them; what it does not name follows the standard."""
    turn = np.arange(256, dtype="u1")
    turn[OBJECT] = KINDS["unknown"]
    for number, name in (names or {}).items():
        if name not in KINDS or not str(number).isdigit() or int(number) > 255:
            raise SystemExit(f"laser: kinds = {{ {number} = \"{name}\" }}: a number from 0 to 255 and one of these words are wanted: {', '.join(KINDS)}")
        turn[int(number)] = KINDS[name]
    return turn[kind]


def lies(p):
    """Which points may be ground."""
    return ~np.isin(p["kind"], (*STANDING, OBJECT))


def leaves(p, low=4):
    """Which points are plants, from kind `low` on (3: grass and bushes too). Of objects those that let some of the light through: a deck, a car, a rail do not."""
    return ((p["kind"] >= low) & (p["kind"] <= 5)) | ((p["kind"] == OBJECT) & (p["last"] == 0))


def fill(image, empty):
    """Empty cells take the nearest full one's value."""
    if not empty.any() or empty.all():
        return image
    return image[tuple(distance_transform_edt(empty, return_distances=False, return_indices=True))]


def knows_bridges(p):
    """A survey that calls bridges by their own name has been looked through: what it calls ground is ground, narrow banks too."""
    return bool((p["kind"] == BRIDGE).any())


def lowest_points(grid, p):
    """The lowest point in every cell, the nearest one's where there is none, and which cells those are."""
    maybe = (p["last"] > 0) & (p["kind"] == 2 if knows_bridges(p) else lies(p))
    k, ok = grid.cells(p["x"][maybe], p["y"][maybe])
    low = grid.lowest(k, p["z"][maybe][ok])
    empty = ~np.isfinite(low)
    return fill(low, empty), empty


def bare_ground(grid, p):
    """Height of the ground without houses, trees and cars: the lowest points, opened with wider and wider windows
    (the idea of Pingel, Clarke and McBride 2013); what stands out by more than the slope allows is taken off."""
    low, empty = lowest_points(grid, p)
    # Single points far under all others are mistakes of the laser.
    around = grey_opening(-low, 5)
    low = np.where(-low - around > 1.0, -around, low)
    stands = np.zeros(low.shape, bool)
    surface = low
    # Classed houses are gone already; without classes the windows must reach over a hall.
    widest = 4 if knows_bridges(p) else 13 if (p["kind"] == 6).any() else 45
    for r in range(1, int(widest / grid.cell) + 1, max(1, int(widest / grid.cell / 13))):
        opened = grey_opening(surface, size=(2 * r + 1, 2 * r + 1))
        stands |= surface - opened > 0.16 * r * grid.cell + 0.12
        surface = opened
    gone = empty | stands
    return smooth_holes(np.where(gone, np.nan, low)), gone


def banks(grid, p, bare, c, right, l, r, up, tilt, on, far=14.0, step=0.5):
    """A road on a narrow bank: the windows of `bare_ground` take that away like a long house. Beside a road on a bank the ground falls away in a slope; beside a bridge's deck it is gone at once. So one goes outwards from
    the road's edge, as long as there is no jump, and what one walks on is ground, the road itself too. `on`: where the road lies on the ground at all. -> the ground with the banks, one height for each cell."""
    from scipy.ndimage import minimum_filter1d

    low = grey_opening(lowest_points(grid, p)[0], max(3, round(5 / grid.cell)))  # no wall, no post
    n, v = len(c), np.arange(0, far, step)
    out, sides, places, heights = bare.copy(), [], [], []
    for side, wide in ((-1, l), (1, r)):
        off = side * (wide[:, None] + v[None])
        q = c[:, None] + off[..., None] * right[:, None]
        z = grid.at(low, q)
        walk = np.cumprod(np.abs(np.diff(np.c_[up + tilt * side * wide, z], axis=1)) < 1.2 * step + 0.1, axis=1).sum(1) * on
        walk = minimum_filter1d(walk, 5, mode="wrap")
        good = np.arange(len(v))[None] < walk[:, None]
        sides.append(walk * step >= 3)
        places.append(q[good])
        heights.append(z[good])
    t = np.linspace(-1, 1, 25)[None]
    off = np.where(t < 0, t * l[:, None], t * r[:, None])
    good = np.broadcast_to((sides[0] | sides[1])[:, None], (n, 25))
    places.append((c[:, None] + off[..., None] * right[:, None])[good])
    heights.append((up[:, None] + tilt[:, None] * off)[good])
    k, ok = grid.cells(*np.concatenate(places).T)
    z = np.concatenate(heights)[ok]
    count = np.bincount(k, minlength=bare.size)
    mean = np.bincount(k, z, bare.size) / np.maximum(count, 1)
    there = (count > 0).reshape(bare.shape)
    mean = mean.reshape(bare.shape)
    out[there & (mean > bare + 0.1)] = mean[there & (mean > bare + 0.1)]
    return out


def under_decks(grid, bare, empty, c, right, up, tilt, l, r, on, beside=2.5, most=80):
    """Under a deck nobody saw the ground, and what was filled in between its banks lies too high for the road that goes through. There the ground goes on as it is before and behind the deck, the road and a strip beside it, and rises from there to its banks.
    `on`: where the road lies on the ground. Longer stretches than `most` metres that nobody saw are no deck's."""
    n, out = len(c), bare.copy()
    v = np.linspace(-0.8, 0.8, 9)[None]
    off = np.where(v < 0, -v * -l[:, None], v * r[:, None])
    dark = (grid.at(empty.astype("f4"), c[:, None] + off[..., None] * right[:, None]).mean(1) > 0.5) & on
    if not dark.any() or dark.all():
        return out
    first = int(np.flatnonzero(~dark)[0])  # a stretch may lie over the start line
    turned = np.roll(dark, -first)
    edge = np.flatnonzero(np.diff(np.r_[0, turned.astype(int), 0]))
    side = np.arange(-30, 31.0)
    known = np.where(empty, np.nan, bare)
    near = np.zeros(bare.shape, bool)
    section = lambda m: np.median([grid.at(bare, c[k % n] + side[:, None] * right[k % n]) - up[k % n] - tilt[k % n] * side for k in m], 0)
    for a, b in zip(edge[::2] + first, edge[1::2] + first):
        if not 3 <= b - a <= most:
            continue
        before, behind = section(range(a - 9, a - 4)), section(range(b + 4, b + 9))
        m = np.arange(a - 4, b + 4, 0.5)
        k = np.round(m).astype(int) % n
        t = np.clip((m - a) / max(b - a, 1), 0, 1)[:, None]
        fine = np.arange(-30, 30.1, 0.5)
        at = lambda s: np.interp(fine, side, s)[None]
        z = up[k][:, None] + tilt[k][:, None] * fine + (1 - t) * at(before) + t * at(behind)
        q = c[k][:, None] + fine[None, :, None] * right[k][:, None]
        i, ok = grid.cells(*q.reshape(-1, 2).T)
        low = np.full(bare.size, np.inf)
        np.minimum.at(low, i, np.where((fine > -l[k][:, None] - beside) & (fine < r[k][:, None] + beside), z, np.inf).ravel()[ok])
        low = low.reshape(bare.shape)
        known = np.where(empty & np.isfinite(low), low, known)
        near[np.unravel_index(i, bare.shape)] = True
    return np.where(near & empty, smooth_holes(known), out).astype(bare.dtype)


def smooth_holes(z):
    """Fills what is not known by going from coarse to fine, so that holes become smooth, not stepped."""
    if min(z.shape) < 4 or not np.isnan(z).any():
        return np.nan_to_num(z)
    h, w = z.shape
    a = np.full((h + h % 2, w + w % 2), np.nan, "f4")
    a[:h, :w] = z
    four = np.stack([a[::2, ::2], a[1::2, ::2], a[::2, 1::2], a[1::2, 1::2]])
    known = np.isfinite(four)
    n = known.sum(0)
    half = np.where(n > 0, np.where(known, four, 0).sum(0) / np.maximum(n, 1), np.nan)
    if np.isnan(half).all():
        return np.zeros_like(z)
    half = smooth_holes(half.astype("f4"))
    jj, ii = np.mgrid[0:h, 0:w]
    up = map_coordinates(half, [(jj - 0.5) / 2, (ii - 0.5) / 2], order=1, mode="nearest", output=np.float32)
    return np.where(np.isfinite(z), z, up).astype("f4")


def pictures(folder, p, box, photo):
    """Everything the tracing looks at: (grid, colours, light that came back, has colours). Colours come from the photo that
    `fetch` brought, else from the points' own; without either the light stands in for them. No laser: light is None."""
    cell = 0.25 if p is not None else float(np.clip(photo["cell"] / 2, 0.25, 0.5))
    fine = Grid(box, cell)
    light, rgb = None, None
    if p is not None:
        k, ok = fine.cells(p["x"], p["y"])
        light, n = fine.mean(k, p["light"][ok])
        light = fill(light, n == 0)
        if p["r"].any():
            rgb = np.stack([fill(fine.mean(k, p[c][ok])[0], n == 0) for c in "rgb"], 2)
    if photo is not None:
        old = Grid(photo["box"], float(photo["step"]))
        seen = photo["rgb"]  # out of the file once, not once for every piece
        rgb = in_rows(fine, lambda xy: np.stack([old.at(seen[..., b], xy) for b in range(3)], -1))
    has_colour = rgb is not None
    if rgb is None:
        grey = np.clip(light / max(1, np.percentile(light, 98)) * 235, 0, 255)
        rgb = np.stack([grey] * 3, 2)
    Image.fromarray(np.clip(rgb, 0, 255).astype("u1")).save(folder / "above.png", compress_level=3)
    return fine, rgb.astype("f4"), light, has_colour


def tops(grid, p):
    """How high roofs stand over the ground, metres, 0 where there is none: for houses whose outline comes from elsewhere."""
    has = (p["kind"] == 6).any()
    pick = (p["kind"] == 6) if has else (p["last"] > 0) & ~np.isin(p["kind"], (3, 4, 5, 7, 18))
    pick = pick & (p["high"] > 1.8) & (p["high"] < 250)
    k, ok = grid.cells(p["x"][pick], p["y"][pick])
    return grid.mean(k, p["high"][pick][ok])[0].astype("f2")
