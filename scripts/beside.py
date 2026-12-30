"""What lies and stands beside the road: run-off and yards, walls and fences, buildings, trees, the pit lane."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from ground import OBJECT, Grid, fill, leaves
from road import even, find_edges, runs, see


# --- from cells to lines ---------------------------------------------------------------------------------------------
def thin_out(line, off, closed=False):
    """Leaves out points that lie nearer than `off` to the line through the others (Douglas and Peucker)."""
    line = np.asarray(line, float)
    if closed:
        if len(line) < 5:
            return line
        far = int(np.hypot(*(line - line[0]).T).argmax())
        a, b = thin_out(line[: far + 1], off), thin_out(np.r_[line[far:], line[:1]], off)
        return np.r_[a[:-1], b[:-1]]
    keep = np.zeros(len(line), bool)
    keep[[0, -1]] = True
    todo = [(0, len(line) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        a, d = line[i], line[j] - line[i]
        q = line[i + 1 : j] - a
        t = np.clip(q @ d / max(d @ d, 1e-9), 0, 1)
        e = np.hypot(*(q - t[:, None] * d).T)
        k = int(e.argmax())
        if e[k] > off:
            keep[i + 1 + k] = True
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return line[keep]


def size_of(line):
    x, y = np.asarray(line, float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def rims(mask, grid):
    """The rims of all patches of a yes-no picture as closed lines in metres: (line, is a hole)."""
    m = np.pad(mask, 1)
    step = {}
    # Along each cell's side with the patch on the left hand; corners as (column, row).
    for dj, di, a, b in ((-1, 0, (1, 0), (0, 0)), (1, 0, (0, 1), (1, 1)), (0, -1, (0, 0), (0, 1)), (0, 1, (1, 1), (1, 0))):
        j, i = np.nonzero(m & ~np.roll(m, (-dj, -di), (0, 1)))
        for p, q in zip(zip((i + a[0]).tolist(), (j + a[1]).tolist()), zip((i + b[0]).tolist(), (j + b[1]).tolist())):
            step.setdefault(p, []).append(q)
    out = []
    while step:
        first = next(iter(step))
        line, at, came = [first], first, None
        while True:
            ways = step[at]
            # Where two patches touch at a corner, keep to the left.
            k = 0
            if len(ways) > 1 and came:
                turn = lambda q: (at[0] - came[0]) * (q[1] - at[1]) - (at[1] - came[1]) * (q[0] - at[0])
                k = min(range(len(ways)), key=lambda k: turn(ways[k]))
            to = ways.pop(k)
            if not ways:
                del step[at]
            came, at = at, to
            if at == first:
                break
            line.append(at)
        q = grid.metres(np.array(line, float) - 1.5)
        out.append((q, size_of(q) < 0))
    return out


def soften(line, cells=2.0):
    """Takes the steps of the cells out of a closed line."""
    if len(line) < 12:
        return line
    return np.stack([nd.gaussian_filter1d(line[:, k], cells, mode="wrap") for k in (0, 1)], 1)


def patch(shape, r):
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r + 0.5


# --- run-off, yards, side roads --------------------------------------------------------------------------------------
class Road:
    """The finished road, for asking where a point lies beside it."""

    def __init__(self, c, right, l, r):
        self.c, self.right, self.l, self.r = c, right, l, r
        self.tree = cKDTree(c)
        # The land the lap goes round, with the bays between its legs, coarsely.
        self.coarse = Grid(np.r_[c.min(0) - 200, c.max(0) + 200], 8.0)
        im = Image.new("L", (int(self.coarse.w), int(self.coarse.h)))
        ImageDraw.Draw(im).polygon([tuple(q) for q in self.coarse.pixel(c[::3]).tolist()], fill=1)
        self.land = nd.binary_closing(np.asarray(im) > 0, patch(None, 15)).astype("f4")

    def round_it(self, p):
        """Which points lie on the land that the lap goes round."""
        return self.coarse.at(self.land, p, 0) > 0.5

    def place(self, p):
        """Number of the nearest metre, side (-1 left, 1 right), metres past the edge."""
        d, i = self.tree.query(p, workers=2)
        side = np.where(((p - self.c[i]) * self.right[i]).sum(-1) >= 0, 1, -1)
        return i, side, d - np.where(side < 0, self.l[i], self.r[i])


VERGE = 4.5  # the strip beside the road ends 2 to 3 m past the edge: an area joins it over all of that, or not at all


def surfaces(grid, rgb, light, has_colour, road, close):
    """Cells of half a metre: what the ground is made of. Asphalt is dark for the laser, grass is bright; paint has a colour."""
    half = Grid(grid.box, 0.5)
    jj, ii = np.mgrid[0 : half.h, 0 : half.w]
    p = half.metres(np.stack([ii, jj], -1)).reshape(-1, 2)
    small = lambda v: grid.at(nd.uniform_filter(v, 3), p).reshape(half.h, half.w)
    lit = small(rgb.mean(2) if light is None else light)
    i, side, off = road.place(p)
    i, side, off = (v.reshape(half.h, half.w) for v in (i, side, off))
    on = off < -1.5
    base = np.median(lit[on])
    grass = np.percentile(lit[(off > 3) & (off < close)], 80)
    dark = (lit - base) / max(grass - base, 4.0)
    sealed = dark < 0.42
    painted = np.zeros(sealed.shape, bool)
    if has_colour:
        r, g, b = (small(rgb[..., k]) for k in range(3))
        mid = [np.median(v[on]) for v in (r, g, b)]
        cold = (b - g) - (mid[2] - mid[1])
        green = (g - r) - (mid[1] - mid[0])
        painted = ((green > 14) & (cold > -30) & (g > 75) & (dark < 1.3)) | ((green > 60) & (b > r))
        plain = (cold > -22) & (np.abs(green) < 14)
        if light is not None:
            # Pale concrete: bright for the laser too, but grey.
            sealed = ((dark < 0.6) & plain) | painted | ((dark < 1.6) & plain & (cold > -14) & (r > mid[0] + 25))
        else:
            # A picture alone: every season and satellite has its own green. Paint is what looks like neither the road nor the land.
            land = [np.median(v[(off > 5) & (off < close)]) for v in (cold, green)]
            far = np.hypot(cold - land[0], green - land[1])
            painted = (far > 45) & (np.hypot(cold, green) > 40) & ((green < land[1]) | (cold > land[0] + 30))
            sealed = ((dark < 0.6) & plain & (np.hypot(cold, green) < 0.8 * far)) | painted
    return half, sealed, painted, i, side, off


def drawn(outlines, grid):
    """The cells under some closed lines."""
    im = Image.new("L", (int(grid.w), int(grid.h)))
    for q in outlines:
        ImageDraw.Draw(im).polygon([tuple(p) for p in grid.pixel(q).tolist()], fill=1)
    return np.asarray(im) > 0


def areas(half, sealed, painted, high, i, side, off, road, close):
    """Outlines of everything sealed beside the road, green paint and grass islands as pieces of their own, small ones first."""
    n = len(road.c)
    # Inside the lap everything counts, outside only what lies near.
    jj, ii = np.mgrid[0 : half.h, 0 : half.w]
    near = (off > 0) & (off < np.where(road.round_it(half.metres(np.stack([ii, jj], -1))), close, min(close, 40)))
    disc = patch(None, 2)
    clean = lambda m, a, b: nd.binary_opening(nd.binary_closing(m, disc, iterations=a), disc, iterations=b)
    m = clean(sealed & near & ~high, 1, 1)
    # Strip beside the road: joined to it where the ground is sealed over the whole VERGE for 10 m or more.
    ways = {}
    for s in (-1, 1):
        strip = near & (side == s) & (off < VERGE)
        share = np.bincount(i[strip], m[strip], minlength=n) / np.maximum(np.bincount(i[strip], minlength=n), 1)
        ways[s] = runs(nd.gaussian_filter1d(share, 2, mode="wrap") > 0.62, 10, 8)
        m[strip] = ways[s][i[strip]]
    label, count = nd.label(m)
    # One piece may not go round to the other side of the road: the ground cannot be joined there. It keeps its longer side.
    for k, box in enumerate(nd.find_objects(label), 1):
        here = label[box] == k
        edge = here & (off[box] < VERGE)
        left, right = (len(np.unique(i[box][edge & (side[box] == s)])) for s in (-1, 1))
        if left and right:
            lose = edge & (side[box] == (-1 if left < right else 1))
            m[box][lose] = False
    out = []
    # Down to the asphalt's very edge, so that the outline runs under the strip beside the road.
    joined = m & (off < VERGE)
    under = nd.binary_dilation(joined, disc, iterations=2) & (off > 0.4) & (off < 2.0)
    m |= under
    for kind, mask, least in (("Asphalt", m, 60.0), ("Paint", clean(painted & m, 1, 1) & m, 40.0)):
        if kind == "Paint":
            strip = mask & (off < VERGE)
            for s in (-1, 1):
                here = near & (side == s) & (off < VERGE)
                share = np.bincount(i[here], strip[here], minlength=n) / np.maximum(np.bincount(i[here], minlength=n), 1)
                go = runs((share > 0.62) & ways[s], 10, 8)
                mask[here] = go[i[here]] & m[here]
        label, count = nd.label(mask)
        for line, hole in rims(mask, half):
            big = abs(size_of(line))
            # Behind the fences nobody drives: only large yards count there.
            away = road.place(line)[2].min()
            if not hole and (away > 25 or (away > 8 and big < 250) or (away > 14 and kind == "Paint")):
                continue
            if big < (150.0 if hole else least):
                continue
            line = thin_out(soften(line), 0.55, True)
            if len(line) < 4:
                continue
            out.append({"kind": "Grass" if hole and kind == "Asphalt" else "Asphalt" if hole else kind, "size": big, "points": line})
    out.sort(key=lambda a: a["size"])
    return out


COLOURS = {"blue": (60, 110, 190), "red": (190, 60, 50), "green": (60, 170, 140), "yellow": (220, 190, 70), "white": (225, 225, 225), "grey": (140, 140, 140)}


def inside(line, p):
    """Which points lie inside a closed line."""
    out = np.zeros(len(p), bool)
    if not len(line) or not len(p):
        return out
    # Most points lie nowhere near it: only those in its box are counted.
    near = np.flatnonzero((p >= np.min(line, 0)).all(1) & (p <= np.max(line, 0)).all(1))
    if not len(near):
        return out
    x, y = p[near, 0], p[near, 1]
    odd = np.zeros(len(near), bool)
    for (ax, ay), (bx, by) in zip(line, np.roll(line, -1, 0)):
        if ay != by:
            odd ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    out[near] = odd
    return out


def ramp(q, height):
    """The way of a building's longer side, and how the ground falls along it: (direction, metres up for each metre, height where the direction's number is 0)."""
    q = np.asarray(q, float)
    e = np.roll(q, -1, 0) - q
    along = e[np.hypot(*e.T).argmax()]
    along = along / max(np.hypot(*along), 1e-9)
    if np.ptp(q @ along) < np.ptp(q @ [-along[1], along[0]]):
        along = np.array([-along[1], along[0]])
    p = spread(q)
    p = np.r_[q, p] if len(p) else q
    if np.ptp(q @ along) < 16:
        return along, 0.0, float(np.median(height(p)))
    return along, *map(float, np.polyfit(p @ along, height(p), 1))


def stepped(q, height, drop=0.8, least=8.0):
    """A long building on a falling street as its bays, each on a floor of its own, as such houses are built: outlines one after the other along its longer way.
    One that is short or stands on fairly level ground comes back as it is. `height`: the ground at places."""
    q = np.asarray(q, float)
    along, falls, _ = ramp(q, height)
    first, long = float((q @ along).min()), float(np.ptp(q @ along))
    many = min(int(long // least), int(np.ceil(abs(falls) * long / drop)))
    if many < 2:
        return [q]
    out = []
    for k in range(many):
        piece = q
        for edge, sign in ((first + long * k / many, 1), (first + long * (k + 1) / many, -1)):
            d, kept = (piece @ along - edge) * sign, []
            for a, b, da, db in zip(piece, np.roll(piece, -1, 0), d, np.roll(d, -1)):
                if da >= 0:
                    kept.append(a)
                if da * db < 0:
                    kept.append(a + (b - a) * da / (da - db))
            piece = np.array(kept) if len(kept) else np.zeros((0, 2))
            if len(piece) < 3:
                break
        if len(piece) >= 3 and abs(size_of(piece)) > 4:
            out.append(piece)
    return out or [q]


def spread(line, step=1.0):
    """Even points inside a closed line."""
    line = np.asarray(line, float)
    lo, hi = line.min(0), line.max(0)
    step = max(step, np.sqrt(np.prod(hi - lo) / 20_000))
    p = np.stack(np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)), -1).reshape(-1, 2)
    return p[inside(line, p)]


def colour_of(line, grid, rgb):
    """The name of the paint, by its tone; brightness counts less, for paint gets old and dusty."""
    p = spread(line)
    if not len(p):
        return "blue"
    c = np.array([np.median(grid.at(rgb[..., k], p, 0)) for k in range(3)])
    tone = lambda v: np.r_[2.0 * (v - v.mean()) / max(v.mean(), 1), 0.4 * v.mean() / 255]
    return min(COLOURS, key=lambda n: np.hypot(*(tone(c) - tone(np.array(COLOURS[n], float)))[:2]) + abs((tone(c) - tone(np.array(COLOURS[n], float)))[2:]).sum())


# --- walls, fences, houses, trees ------------------------------------------------------------------------------------
def skeleton(m):
    """A yes-no picture down to lines one cell wide (Zhang and Suen 1984)."""
    m = np.pad(m, 1).astype(np.uint8)
    ring = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    while True:
        gone = 0
        for first in (True, False):
            q = [np.roll(m, (-j, -i), (0, 1)) for j, i in ring]
            b = sum(q)
            a = sum((q[k] == 0) & (q[(k + 1) % 8] == 1) for k in range(8))
            if first:
                c = (q[0] * q[2] * q[4] == 0) & (q[2] * q[4] * q[6] == 0)
            else:
                c = (q[0] * q[2] * q[6] == 0) & (q[0] * q[4] * q[6] == 0)
            off = (m == 1) & (b >= 2) & (b <= 6) & (a == 1) & c
            gone += int(off.sum())
            m[off] = 0
        if not gone:
            return m[1:-1, 1:-1].astype(bool)


def lines_of(thin, grid, least):
    """Lines of cells to lines of points, cut where three meet, then joined again end to end where they go straight on."""
    cells = set(zip(*(v.tolist() for v in np.nonzero(thin))))
    around = lambda q: [(q[0] + j, q[1] + i) for j in (-1, 0, 1) for i in (-1, 0, 1) if (j or i) and (q[0] + j, q[1] + i) in cells]
    degree = {q: len(around(q)) for q in cells}
    left, out = set(cells), []
    for start in sorted(cells, key=lambda q: (degree[q] != 1, q)):
        if start not in left:
            continue
        line = [start]
        left.discard(start)
        while True:
            ways = [q for q in around(line[-1]) if q in left]
            if not ways:
                break
            if len(line) > 3:
                back = (line[-1][0] - line[-4][0], line[-1][1] - line[-4][1])
                ways.sort(key=lambda q: -((q[0] - line[-1][0]) * back[0] + (q[1] - line[-1][1]) * back[1]))
            line.append(ways[0])
            left.discard(ways[0])
        if len(line) > 3:
            out.append(grid.metres(np.array(line, float)[:, ::-1]))
    long = lambda a: np.hypot(*np.diff(a, axis=0).T).sum()
    out = [a for a in out if long(a) > 2.0]
    # Join ends that look at each other over a gap.
    while len(out) > 1:
        ends = np.array([e for a in out for e in (a[0], a[-1])])
        used, joined = set(), []
        for d, a, b in sorted((float(np.hypot(*(ends[a] - ends[b]))), a, b) for a, b in cKDTree(ends).query_pairs(6.0)):
            if a // 2 == b // 2 or a // 2 in used or b // 2 in used:
                continue
            p, q = out[a // 2], out[b // 2]
            p = p if a % 2 else p[::-1]  # p ends here
            q = q[::-1] if b % 2 else q  # q begins here
            u, v = p[-1] - p[-min(8, len(p))], q[min(7, len(q) - 1)] - q[0]
            w = q[0] - p[-1]
            u, v = u / max(np.hypot(*u), 1e-9), v / max(np.hypot(*v), 1e-9)
            if u @ v > 0.8 and (d < 1.2 or (w @ u > 0.85 * d and w @ v > 0.85 * d)):
                used |= {a // 2, b // 2}
                joined.append(np.r_[p, q])
        if not joined:
            break
        out = [x for k, x in enumerate(out) if k not in used] + joined
    return [a for a in out if long(a) >= least]


def walls(p, road, close, box):
    """Long things half a metre to four metres high near the road: thin ones are walls, rails and fences, bands of one to
    four metres are stacks of tyres and the like."""
    grid = Grid(box, 0.4)
    near = (p["high"] > 0.35) & (p["high"] < 4.5) & (p["kind"] != 5) & (p["kind"] != 7)
    x, y, h = p["x"][near], p["y"][near], p["high"][near]
    k, ok = grid.cells(x, y)
    top = np.maximum(grid.lowest(k, h[ok], 0.0, np.maximum), 0)
    # What is thicker than five metres is a house or a hedge; the rest becomes lines, however thick.
    m = nd.binary_closing(top > 0.45, patch(None, 2))
    m &= ~nd.binary_dilation(nd.binary_opening(m, patch(None, 6)), patch(None, 7))
    label, count = nd.label(m, np.ones((3, 3)))
    big = np.bincount(label.ravel(), minlength=count + 1) > 25
    big[0] = False
    m = big[label]
    thick = nd.distance_transform_edt(m) * 2 * grid.cell
    out = []
    for line in lines_of(skeleton(m), grid, 14.0):
        line = np.stack([nd.gaussian_filter1d(line[:, k], 2.0, mode="nearest") for k in (0, 1)], 1)
        i, side, off = road.place(line)
        if off.min() > close:
            continue
        # Nothing stands on the road; a gantry over it is not a wall.
        good = off > 0.3
        cut = np.nonzero(good[1:] != good[:-1])[0] + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(line)]):
            q = line[a:b]
            long = np.hypot(*np.diff(q, axis=0).T).sum()
            if not good[a] or long < 14:
                continue
            step = long / max(np.hypot(*(q[-1] - q[0])), 1.0)
            if long < 40 and step > 1.3:
                continue  # a crooked little thing: a bush, a tent, a car
            high = grid.at(top, q, 0)
            full = (high > 0).mean()
            high = high[high > 0]
            tall = float(np.median(high)) if len(high) else 1.0
            out.append({"points": thin_out(q, 0.35), "high": round(tall, 2), "band": bool(np.median(grid.at(thick, q, 0)) > 2.1),
                        "sure": round(float(np.clip(full, 0, 1) * (0.5 if step > 1.6 else 1)), 2)})
    return out


def gaps(walls, houses, road, least=6, most=250):
    """Where a wall ends and one goes on in the same line further along the road, with nothing between: a rail the laser hit
    too seldom, or a gate. The outlines of `houses` count as something between. Each gap: its two ends as metres of the lap,
    side (-1 left, 1 right), metres past the edge at both ends, length."""
    n, ends, there = len(road.c), {-1: [], 1: []}, {-1: [], 1: []}

    def beside_road(line):
        q = np.asarray(line, float)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        at = np.linspace(0, s[-1], max(2, int(2 * s[-1])))
        i, side, off = road.place(np.stack([np.interp(at, s, q[:, k]) for k in (0, 1)], 1))
        for t in (-1, 1):
            there[t].append(np.stack([i[side == t], off[side == t]], 1))
        return i, side, off

    for q in houses:
        beside_road(np.r_[q, q[:1]])
    for q in walls:
        i, side, off = beside_road(q)
        back = min(16, len(i) - 1)
        for a, b in ((0, back), (-1, -1 - back)):
            along = (i[b] - i[a] + n / 2) % n - n / 2
            # Only what runs beside the road in its last 8 m goes on beside it.
            if off[a] < 25 and side[a] == side[b] and abs(along) > 2 and abs(off[b] - off[a]) < 0.6 * abs(along):
                ends[side[a]].append((int(i[a]), float(off[a]), along > 0))
    out = []
    for side in (-1, 1):
        lie = np.concatenate(there[side] or [np.zeros((0, 2))])
        found = []
        for a, off_a, _ in (e for e in ends[side] if not e[2]):
            for b, off_b, _ in (e for e in ends[side] if e[2]):
                long = (b - a) % n
                if least <= long <= most and abs(off_a - off_b) < 2.5 + 0.03 * long:
                    found.append((long, a, b, off_a, off_b))
        taken = np.zeros(n, bool)
        for long, a, b, off_a, off_b in sorted(found):
            at = np.arange(a + 1, a + long) % n
            t = (lie[:, 0] - a) % n
            # What stands nearer to the road closes the gap too.
            same = (t < long) & (lie[:, 1] < off_a + (off_b - off_a) * t / long + 3)
            if np.isin(at, lie[same, 0].astype(int)).mean() < 0.3 and not taken[at].any():
                taken[at] = True
                out.append({"from": a, "to": b, "side": side, "off": (off_a, off_b), "long": long})
    return sorted(out, key=lambda g: g["from"])


def gap_line(gap, road):
    """Where the wall would stand if it went on."""
    t = np.linspace(0, 1, max(2, gap["long"] // 5))
    i = np.round(gap["from"] + t * gap["long"]).astype(int) % len(road.c)
    edge = (road.l if gap["side"] < 0 else road.r)[i]
    return road.c[i] + gap["side"] * road.right[i] * (edge + np.interp(t, (0, 1), gap["off"]))[:, None]


def shows(gaps, p, road):
    """Along which share of each gap the laser hit something that stands a little higher than the ground right beside it,
    0 to 1. On open grass it is under 0.2; the slope of the ground does not count."""
    xy = np.stack([p["x"], p["y"]], 1)
    near = np.nonzero((road.tree.query(xy, distance_upper_bound=45, workers=2)[0] < np.inf) & (p["kind"] != 5) & (p["high"] < 4))[0]
    i, side, off = road.place(xy[near])
    out = []
    for g in gaps:
        t = (i - g["from"]) % len(road.c)
        x = off - np.interp(t, (0, g["long"]), g["off"])
        m = (t < g["long"]) & (side == g["side"]) & (np.abs(x) < 4.5)
        t, k, high = t[m] // 4, ((x[m] + 4.5) * 2).astype(int), p["high"][near][m]
        yes = []
        for part in np.unique(t):
            rows = [high[(t == part) & (k == c)] for c in range(18)]
            if sum(map(len, rows)) < 15:
                continue
            low = [np.percentile(r, 30) if len(r) > 2 else np.nan for r in rows]
            yes.append(False)
            for c in range(3, 15):
                sides = [np.array([low[c + a], low[c + b]]) for a, b in ((-3, -2), (2, 3))]
                if all(np.isfinite(s).any() for s in sides):
                    yes[-1] |= bool((rows[c] > np.mean([np.nanmean(s) for s in sides]) + 0.35).sum() > 1)
        out.append(float(np.mean(yes)) if yes else 0.0)
    return out


def in_sight(walls, road, most):
    """What a driver can see: how far from the edge the first long wall stands, for every metre and both sides (-1, 1), and
    the walls without those that stand behind it. A second fence close behind the first stays."""
    n = len(road.c)
    first = {s: np.full(n, float(most)) for s in (-1, 1)}
    placed = []
    for w in walls:
        q = np.asarray(w["points"], float)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        at = np.linspace(0, s[-1], max(2, int(s[-1])))
        i, side, off = road.place(np.stack([np.interp(at, s, q[:, k]) for k in (0, 1)], 1))
        placed.append((i, side, off, s[-1]))
        if s[-1] > 25:
            for t in (-1, 1):
                np.minimum.at(first[t], i[side == t], off[side == t])
    # A gap of a few metres in a wall hides nothing.
    first = {s: nd.grey_closing(nd.grey_opening(v, 25, mode="wrap"), 9, mode="wrap") for s, v in first.items()}
    keep = []
    for w, (i, side, off, length) in zip(walls, placed):
        limit = np.where(side < 0, first[-1][i], first[1][i])
        if (off < limit + 4).mean() > (0.35 if length > 25 else 0.6):
            keep.append(w)
    return first, keep


def strips(half, sealed, painted, grounds, i, side, off, road, first):
    """The narrow ground between the road and a wall close to it, narrower than an area must be to join the road: as sealed or
    painted as the picture shows it. The outline ends behind the wall."""
    n, out = len(road.c), []
    there, coloured = (drawn([a["points"] for a in grounds if a["kind"] in kinds], half) for kinds in (("Asphalt", "Paint"), ("Paint",)))
    for s in (-1, 1):
        wall = np.minimum(first[s], VERGE + 0.5)
        here = (side == s) & (off > 0.4) & (off < np.maximum(wall[i] - 0.4, 1.4))
        count = np.maximum(np.bincount(i[here], minlength=n), 1)
        share = lambda m: nd.gaussian_filter1d(np.bincount(i[here], m[here], minlength=n) / count, 4, mode="wrap")
        close = first[s] < VERGE
        paint = runs(close & (share(coloured) < 0.4) & (share(painted) > 0.6), 15, 8)
        plain = runs(close & (share(there) < 0.85) & ~paint & (share(sealed) > 0.45), 8, 15) & ~paint
        for kind, on in (("Paint", paint), ("Asphalt", plain)):
            if not on.any():
                continue
            cut = int(np.nonzero(~on)[0][0]) if not on.all() else 0
            label, many = nd.label(np.roll(on, -cut))
            for k in range(1, many + 1):
                at = (np.nonzero(label == k)[0] + cut) % n
                if len(at) < 10 or len(at) > n - 20:
                    continue
                edge = (road.l if s < 0 else road.r)[at]
                far = nd.gaussian_filter1d(np.maximum(wall[at] + 0.3, 2.7), 3, mode="nearest")
                line = np.r_[road.c[at] + s * road.right[at] * (edge - 0.6)[:, None], (road.c[at] + s * road.right[at] * (edge + far)[:, None])[::-1]]
                line = thin_out(line, 0.1, True)
                out.append({"kind": kind, "size": abs(size_of(line)), "points": line})
    return out


def seen(area, road, first):
    """Does enough of a piece of ground lie before the first wall? Inside the lap everything belongs to the circuit."""
    if road.round_it(np.asarray(area["points"], float)).mean() > 0.5:
        return True
    i, side, off = road.place(spread(area["points"], 2.0))
    if not len(i):
        return False
    here = off < np.where(side < 0, first[-1][i], first[1][i]) + 2
    return here.mean() > 0.3 or here.sum() * 4 > 1500


def houses(p, bare, bare_grid, road, box):
    """Patches of roof with one height each. Without classed houses: whatever is high, flat and not green."""
    grid = Grid(box, 1.0)
    has = (p["kind"] == 6).any()
    pick = (p["kind"] == 6) if has else (p["high"] > 2.5) & (p["last"] > 0) & (p["kind"] != 5)
    pick &= p["high"] > 1.8
    k, ok = grid.cells(p["x"][pick], p["y"][pick])
    high, n = grid.mean(k, p["z"][pick][ok])
    m = nd.binary_opening(nd.binary_closing(n > 0, patch(None, 1)), patch(None, 2))
    high = np.where(n > 0, high, np.nan)
    high = nd.median_filter(fill(high, n == 0), 5)
    out = []

    def split(cells, depth):
        """One patch of cells into parts of about one height."""
        z = high[cells]
        j0, i0 = cells[0].min() - 2, cells[1].min() - 2
        shape = (cells[0].max() - j0 + 3, cells[1].max() - i0 + 3)
        own = (cells[0] - j0, cells[1] - i0)
        if depth and len(z) > 160 and z.max() - z.min() > 4 and np.std(z) > 1.6:
            a, b = np.percentile(z, [15, 85])
            for _ in range(20):
                mid = (a + b) / 2
                a, b = z[z <= mid].mean(), z[z > mid].mean()
            part = np.zeros((2,) + shape, bool)
            part[(z > (a + b) / 2).astype(int), own[0], own[1]] = True
            for q in part:
                lab, c = nd.label(nd.binary_opening(nd.binary_closing(q, patch(None, 2)) & part.any(0), patch(None, 2)))
                for s in np.nonzero(np.bincount(lab.ravel())[1:] >= 30)[0]:
                    j, i = np.nonzero(lab == s + 1)
                    split((j + j0, i + i0), depth - 1)
            return
        if len(z) < 30:
            return
        one = np.zeros(shape, bool)
        one[own] = True
        lines = [line for line, hole in rims(one, grid) if not hole]
        line = max(lines, key=lambda q: abs(size_of(q))) + [i0 * grid.cell, -j0 * grid.cell]
        line, share = boxed(line)
        foot = bare_grid.at(bare, line)
        out.append({"points": line, "from": float(foot.min()), "to": float(np.percentile(z, 70)), "size": float(len(z)),
                    "slope": float(np.percentile(z, 95) - np.percentile(z, 5)), "share": share})

    label, count = nd.label(m)
    for k, where in enumerate(nd.find_objects(label), 1):
        here = np.nonzero(label[where] == k)
        if len(here[0]) >= 30:
            split((here[0] + where[0].start, here[1] + where[1].start), 3)
    if not has and out:
        # A survey that does not tell houses from trees: light comes back once from a roof, which is flat in pieces; from
        # leaves it comes back many times and from all heights.
        up = p["high"] > 2
        xy, z, last = np.stack([p["x"][up], p["y"][up]], 1), p["z"][up], p["last"][up]
        tree = cKDTree(xy)

        def roof(h):
            m = h["points"].mean(0)
            k = np.array(tree.query_ball_point(m, 12), int)
            k = k[inside(h["points"], xy[k])] if len(k) else k
            if len(k) < 8:
                return True
            a = np.c_[np.ones(len(k)), xy[k] - m]
            left = z[k] - a @ np.linalg.lstsq(a, z[k], rcond=None)[0]
            return last[k].mean() > 0.75 and np.median(np.abs(left)) < 0.8

        out = [h for h in out if roof(h)]
    # Awnings and stairs cut off a large roof lie half under its outline: they are part of it.
    middle = cKDTree(np.array([h["points"].mean(0) for h in out]).reshape(-1, 2))
    keep = []
    for k, h in enumerate(out):
        own = spread(h["points"], 0.7) if h["size"] < 120 else []
        near = [out[m] for m in middle.query_ball_point(h["points"].mean(0), 130) if out[m]["size"] > 5 * h["size"]] if len(own) else []
        if not any(b["to"] > h["to"] - 3 and inside(b["points"], own).mean() > 0.3 for b in near):
            keep.append(h)
    return keep


def boxed(line):
    """The smallest box round an outline if it fills it well, else the outline with few corners, along its main direction."""
    d = np.roll(line, -1, 0) - line
    best = None
    for a in np.radians(np.arange(0, 90, 1.5)):
        t = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        q = line @ t.T
        lo, hi = q.min(0), q.max(0)
        size = np.prod(hi - lo)
        if best is None or size < best[0]:
            best = (size, t, lo, hi)
    size, t, lo, hi = best
    share = abs(size_of(line)) / max(size, 1e-9)
    few = thin_out(line, 1.3, True)
    back, on = few - np.roll(few, 1, 0), np.roll(few, -1, 0) - few
    # Two roofs whose heights run into each other give an outline like a saw: the box is nearer to the truth.
    sharp = ((back * on).sum(1) < -0.35 * np.hypot(*back.T) * np.hypot(*on.T)).sum()
    if share > 0.80 or (share > 0.5 and sharp > 3):
        lo, hi = lo + 0.25, hi - 0.25
        return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ t, round(share, 2)
    off = 1.3
    q = thin_out(line, off, True)
    while len(q) > 24:
        off *= 1.3
        q = thin_out(line, off, True)
    return q, round(share, 2)


def rim_shows(line, grid, soft):
    """How strongly the picture changes across an outline. Little: on the day of the picture no roof was there."""
    q = np.asarray(line, float)
    q = q if size_of(q) > 0 else q[::-1]
    out = []
    for a, b in zip(q, np.roll(q, -1, 0)):
        d, long = b - a, np.hypot(*(b - a))
        if long < 1:
            continue
        c = a + np.arange(0.5, long, 1.0)[:, None] / long * d
        across = np.array([d[1], -d[0]]) / long
        v = np.stack([np.stack([grid.at(soft[..., k], c + across * o) for k in range(3)], 1) for o in range(-3, 4)])
        out.append(np.abs(v[3:] - v[:4]).sum(2).max(0))
    return float(np.median(np.concatenate(out))) if out else 255.0


def look_of(h, road):
    """What a block most likely is, from its size alone; the person sees it on the page."""
    w = np.hypot(*(h["points"] - np.roll(h["points"], -1, 0)).T)
    high = h["to"] - h["from"]
    narrow = 2 * h["size"] / max(w.sum() / 2, 1)
    if high > 24 or (high > 9 and h["size"] < 90):
        return "tower"
    if h["slope"] > 3.5 and h["size"] > 350 and w.max() > 40 and road.place(h["points"].mean(0)[None])[2][0] < 60:
        return "stand"
    return "house" if h["size"] < 260 and high < 11 else "hall"


def trees(p, box, road):
    """Tops of the leaves' height, one tree for each, the further from the next the higher they are."""
    grid = Grid(box, 1.0)
    leaf = leaves(p) if np.isin(p["kind"], (5, OBJECT)).any() else (p["last"] == 0)
    leaf &= (p["high"] > 2.0) & (p["high"] < 45)
    k, ok = grid.cells(p["x"][leaf], p["y"][leaf])
    top = np.maximum(grid.lowest(k, p["high"][leaf][ok], 0.0, np.maximum), 0)
    full = nd.uniform_filter((top > 2).astype("f4"), 3)
    calm = nd.gaussian_filter(top, 1.2)
    out = []
    for low, high, r in ((2.5, 5, 2), (5, 9, 3), (9, 14, 4), (14, 60, 5)):
        peak = (calm == nd.maximum_filter(calm, footprint=patch(None, r))) & (calm > low * 0.75) & (calm <= high * 0.75) & (full > 0.45)
        j, i = np.nonzero(peak)
        out += [(a, b, float(top[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].max())) for (a, b), y, x in zip(grid.metres(np.stack([i, j], 1)), j, i)]
    out = np.array(out).reshape(-1, 3)
    if not len(out):
        return out
    # The higher one keeps its place.
    out = out[np.argsort(-out[:, 2])]
    keep, taken = [], cKDTree(out[:, :2])
    gone = np.zeros(len(out), bool)
    for k in range(len(out)):
        if not gone[k]:
            keep.append(k)
            gone[taken.query_ball_point(out[k, :2], 3.6)] = True
    out = out[keep]
    return out[road.place(out[:, :2])[2] > 5.0]


# --- the pit lane ----------------------------------------------------------------------------------------------------
def pit_lane(grid, rgb, light, has_colour, rough):
    """Middle and width of the pit lane from the map's rough line, by the same search as for the road."""
    if len(rough) < 5:
        return None
    line = even(rough, 1.0, closed=False)
    # There and back, so that it is closed for the search.
    n = len(line)
    for _ in range(3):
        line = np.stack([nd.gaussian_filter1d(line[:, k], 4, mode="nearest") for k in (0, 1)], 1)
        t = np.gradient(line, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        right = np.stack([t[:, 1], -t[:, 0]], 1)
        odd = see(grid, rgb, light, has_colour, line, right)
        (l, r), sure = find_edges(np.r_[odd, odd[::-1]], 1.75, 6.5)
        l, r = (nd.gaussian_filter1d((v[:n] + v[: n - 1 : -1]) / 2, 4, mode="nearest") for v in (l, r))
        # A lorry or a crane beside the lane must not bend it.
        line = line + right * nd.gaussian_filter1d(nd.median_filter(np.clip((r - l) / 2, -2, 2), 41, mode="nearest"), 6, mode="nearest")[:, None]
    width = float(np.clip(np.median(l + r), 3.5, 9.0))
    return {"points": thin_out(line, 0.25), "width": round(width, 2), "line": line}
