"""Where the ground makes a step: a wall, a terrace, a stair. Heights on a net of squares know that there is one, but not where between two of their points; drawn as they are, a
slanting wall becomes a saw. So the line of the wall is looked for, as few straight pieces as pass between the points above and those below, and the land's points beside it
go to that line, the upper ones to its upper side and the lower ones to its foot. Numpy only: `write.py` finds them, `pieces.py` cuts the paving there, `make.py` draws the
land and the wall."""

import numpy as np

REACH = 150.0  # metres round the road: farther off nobody sees whether a wall is straight
LEAST = 0.5  # metres: a lower step is a kerb or a ramp
FADED = 0.15  # metres: so low is a step where it ends in the ground
THICK = 0.15  # metres between its upper edge and its foot: a wall leans a little
TELLS = 2.0  # metres: a source with wider cells does not know a wall from a bank
WIDE_ONE = 16  # so many times the land is softened to find the middle of a slope that is wider than four squares


def _across(z, axis):
    return z if axis == 0 else z.T


def sharpened(z, least=LEAST):
    """A point that happens to lie on the face of a step, half way up, goes to the nearer of the two levels: nothing stands at half the height of a wall."""
    out, best = z.copy(), np.zeros(z.shape)
    for axis in (0, 1):
        v = _across(z, axis)
        d = np.diff(v, axis=0)
        a, b, before, after = d[1:-2], d[2:-1], d[:-3], d[3:]
        t, lower = np.abs(a + b), np.abs(a) < np.abs(b)
        # What it lies beside the level next to it is more than that level's own slope explains.
        more = np.where(lower, np.abs(a - before), np.abs(b - after))
        on = (a * b > 0) & (t > least) & (more > 0.12 * t) & (np.maximum(np.abs(before), np.abs(after)) < 0.35 * t)
        to = np.where(lower, v[1:-3] + before, v[3:-1] - after)
        w, m = _across(out, axis), _across(best, axis)
        on &= t > m[2:-2]
        w[2:-2][on], m[2:-2][on] = to[on], t[on]
    return out


def jumps(z, least=LEAST):
    """Between which neighbours the whole step lies: two maps, for neighbours along y and along x. Beside a step the ground is a level or a slope of its own, much less steep."""
    out = []
    for axis in (0, 1):
        d = np.abs(np.diff(_across(z, axis), axis=0))
        wide = np.pad(d, ((1, 1), (0, 0)), mode="edge")
        out.append(_across((d > least) & (np.maximum(wide[:-2], wide[2:]) < 0.35 * d), axis))
    return out


def chains(up, side):
    """The jumps put in order, each beside the next: [[(axis, row, column), ...], ...]. Two that border on the same square belong together."""
    links = {}
    ny, nx = up.shape[0] + 1, up.shape[1]
    seen = np.zeros((ny - 1, nx - 1), int)
    seen += side[:-1].astype(int) + side[1:].astype(int) + up[:, :-1].astype(int) + up[:, 1:].astype(int)
    for j, i in zip(*np.nonzero(seen)):
        here = [e for e, on in (((1, j, i), side[j, i]), ((1, j + 1, i), side[j + 1, i]), ((0, j, i), up[j, i]), ((0, j, i + 1), up[j, i + 1])) if on]
        for e in here:
            links.setdefault(e, [])
        if len(here) == 2:
            links[here[0]].append(here[1])
            links[here[1]].append(here[0])
    out, done = [], set()
    for start in sorted(links, key=lambda e: len(links[e])):  # from the ends first, rings last
        if start in done:
            continue
        chain = [start]
        done.add(start)
        while True:
            on = [e for e in links[chain[-1]] if e not in done]
            if not on:
                break
            chain.append(on[0])
            done.add(on[0])
        out.append(chain)
    return out


def _way(q):
    return (q[-1] - q[0]) / max(np.hypot(*(q[-1] - q[0])), 1e-9)


def corner_of(a, b, most):
    """Where a line that ends meets the next one round a corner, for both go there: at its very tip no two points of the land may have the step between them. None if they do not
    turn, turn right back, or meet somewhere far off."""
    u, v, gap = _way(a[-6:]), _way(b[:6]), b[0] - a[-1]
    turn = u[0] * v[1] - u[1] * v[0]
    if not -0.75 < u @ v <= 0.3 or len(a) < 2 or len(b) < 2:
        return None
    on, back = (gap[0] * v[1] - gap[1] * v[0]) / turn, (gap[0] * u[1] - gap[1] * u[0]) / turn
    return a[-1] + u * on if -most / 4 < on < most and -most / 4 < -back < most else None


def joined(lines, near, corners=False):
    """Lines that end and begin close to each other, going the same way or, with `corners`, meeting round one, as one: [numbers of the lines in order, ...]."""
    pairs, heads, tails = [], np.array([q[0] for q in lines]).reshape(-1, 2), np.array([q[-1] for q in lines]).reshape(-1, 2)
    for i, a in enumerate(lines):
        d = np.hypot(*(heads - tails[i]).T)
        pairs += [(d[j], i, int(j)) for j in np.flatnonzero(d <= near) if i != j and (corner_of(a, lines[j], near / 2) is not None if corners else _way(a[-6:]) @ _way(lines[j][:6]) > 0.3)]
    after, before = {}, {}
    for _, i, j in sorted(pairs):
        if i in after or j in before:
            continue
        k = j
        while k in after:
            k = after[k]
        if k != i:
            after[i], before[j] = j, i
    out = []
    for i in range(len(lines)):
        if i not in before:
            out.append([i])
            while out[-1][-1] in after:
                out[-1].append(after[out[-1][-1]])
    return out


def straight(p, may):
    """The fewest straight pieces that pass within `may` of all points of a line, one after the other; corners where two of them meet."""
    n = len(p)
    if n < 3:
        return p
    s = np.concatenate([np.zeros((1, 5)), np.cumsum(np.c_[p, p[:, :1] ** 2, p[:, 1:] ** 2, p[:, :1] * p[:, 1:]], axis=0)])

    def fit(i, j):
        m = j - i
        x, y, xx, yy, xy = (s[j] - s[i]) / m
        a, b, c = xx - x * x, yy - y * y, xy - x * y
        t = 0.5 * np.arctan2(2 * c, a - b)
        way, at = np.array([np.cos(t), np.sin(t)]), np.array([x, y])
        q = p[i:j] - at
        return at, way, np.abs(q[:, 0] * way[1] - q[:, 1] * way[0])

    cost, back = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    cost[0] = 0
    for j in range(2, n + 1):
        for i in range(j - 2, max(-1, j - 200), -1):
            if not np.isfinite(cost[i]) and i:
                continue
            off = fit(i, j)[2]
            if off.max() > may:
                if j - i > 12:
                    break
                continue
            c = cost[i] + 1 + 0.5 * (off**2).mean() / may**2
            if c < cost[j]:
                cost[j], back[j] = c, i
    cuts, j = [n], n
    if not np.isfinite(cost[n]):
        return p
    while j:
        j = back[j]
        cuts.append(j)
    cuts = cuts[::-1]
    lines = [fit(i, j)[:2] for i, j in zip(cuts[:-1], cuts[1:])]
    on = lambda k, q: lines[k][0] + lines[k][1] * ((q - lines[k][0]) @ lines[k][1])
    out = [on(0, p[0])]
    for k in range(1, len(lines)):
        (a, u), (b, v) = lines[k - 1], lines[k]
        joint = (p[cuts[k] - 1] + p[cuts[k]]) / 2
        turn = u[0] * v[1] - u[1] * v[0]
        meet = a + u * (((b - a)[0] * v[1] - (b - a)[1] * v[0]) / turn) if abs(turn) > 0.05 else joint
        # Two walls that hardly turn meet somewhere far off: then in the middle between them.
        out.append(meet if np.hypot(*(meet - joint)) < 3 * may else (on(k - 1, joint) + on(k, joint)) / 2)
    return np.array([*out, on(len(lines) - 1, p[-1])])


def swept(p, cell):
    """The line through a step's points `p`: straight pieces with corners, as walls are built, and an even curve where it bends: there the pieces turn one way three times or
    more, a little each time."""
    line = straight(p, 0.6 * cell)
    if len(line) < 5:
        return line
    way = np.diff(line, axis=0)
    way = way / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    turn = np.degrees(np.arctan2(way[:-1, 0] * way[1:, 1] - way[:-1, 1] * way[1:, 0], (way[:-1] * way[1:]).sum(1)))
    kind = np.where((np.abs(turn) > 2) & (np.abs(turn) < 60), np.sign(turn), 0)
    ends = np.r_[0, np.flatnonzero(np.diff(kind)) + 1, len(kind)]
    at, out, done = nearest(line, p)[1], [], 0
    corner = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    for a, b in zip(ends[:-1], ends[1:]):
        if kind[a] and b - a >= 3:
            # From the middle of the piece before its first corner to the middle of the piece after its last.
            first, last = (corner[a] + corner[a + 1]) / 2 if a else 0.0, (corner[b] + corner[b + 1]) / 2 if b + 1 < len(corner) - 1 else corner[-1]
            near = (at > first - 8 * cell) & (at < last + 8 * cell)
            curve = []
            for t in np.linspace(first, last, max(3, int((last - first) / (2 * cell)) + 1)):
                # A parabola through what lies some squares round it.
                w = np.exp(-(((at[near] - t) / (5 * cell)) ** 2) / 2)[:, None]
                m = np.stack([np.ones(near.sum()), at[near] - t, (at[near] - t) ** 2], 1)
                curve.append(np.linalg.lstsq(m * w, p[near] * w, rcond=None)[0][0])
            out += [line[done : a + 1] if a else line[:0], np.array(curve)]
            done = b + 1 if b + 1 < len(line) - 1 else len(line)
    return np.concatenate([*out, line[done:]]) if out else line


def spread(line, step):
    """Points every so many metres on a line."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    at = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(at, s, line[:, k]) for k in (0, 1)], 1)


def nearest(line, q):
    """For points: the nearest place on a line, the metre of it, and how far to the left of the line they lie."""
    if len(q) > 50_000:
        return tuple(map(np.concatenate, zip(*(nearest(line, part) for part in np.array_split(q, len(q) // 50_000 + 1)))))
    a, d = line[:-1], np.diff(line, axis=0)
    long = np.hypot(*d.T)
    t = np.clip(((q[:, None] - a) * d).sum(-1) / np.maximum(long**2, 1e-12), 0, 1)
    at = a + d * t[..., None]
    # At a corner two pieces are as near as each other: the one that sees the point more from the side knows on which side it is.
    e = q[:, None] - at
    k = (np.hypot(e[..., 0], e[..., 1]) - 1e-6 * np.abs(d[:, 0] * e[..., 1] - d[:, 1] * e[..., 0]) / np.maximum(long, 1e-9)).argmin(1)
    r = np.arange(len(q))
    u, e = d[k] / np.maximum(long[k], 1e-9)[:, None], q - at[r, k]
    return at[r, k], np.r_[0, np.cumsum(long)][k] + t[r, k] * long[k], u[:, 0] * e[:, 1] - u[:, 1] * e[:, 0], np.stack([-u[:, 1], u[:, 0]], 1)


def even(metre, height, to, edge, reach=5.0):
    """Heights along a wall's edge as somebody builds it, a line without teeth, at the metres `to`. `edge`: 1 the upper one, -1 the foot. A point half way up the wall is
    not the level beside it, so what lies on the wall's side of the line hardly counts. Nor does it go beyond what is close by: a hole further on pulls nothing down."""
    def fit(to, count):
        d = metre - to[:, None]
        w = np.exp(-np.minimum((d / reach) ** 2, 600)) * count
        all_ = w.sum(1)
        x, y = (w * d).sum(1) / all_, (w * height).sum(1) / all_
        xx, xy = (w * d * d).sum(1) / all_ - x * x, (w * d * height).sum(1) / all_ - x * y
        return y - np.where(xx > 0.1, xy / np.maximum(xx, 0.1), 0) * x

    count = np.ones(len(metre))
    for _ in range(4):
        count = np.where(edge * (height - fit(metre, count)) < -0.05, 0.05, 1.0)
    to = np.asarray(to, float)
    near = np.abs(metre - to[:, None]) < reach / 2
    some = near.any(1)
    low, high = np.where(near, height, np.inf).min(1), np.where(near, height, -np.inf).max(1)
    return np.where(some, np.clip(fit(to, count), np.where(some, low, 0), np.where(some, high, 0)), fit(to, count))


def find(z, cell, at=(0.0, 0.0), where=None, hard=None, source=None, least=LEAST):
    """The steps of the land `z` (rows from south to north, squares of `cell`, first point `at`), only where `where` is true. `hard`: says of places whether they are road or
    paved: beside those masonry holds the step, upright; elsewhere it is earth, which stands no steeper than as wide as it is high. `source`: what the land was made of, (heights
    at places, how wide its cells are): it knows better than the squares how wide a step is, and whether it goes on; left out, the squares are all there is. With cells wider
    than TELLS nobody knows whether it is a wall: it becomes earth as wide as the source shows it.
    -> `points`: [column, row, east, north, height] of every point of the land that goes to a step's edge; `steps`: dictionaries with `line` (the upper ground on its left),
    `lean`, how wide it is, and `wall`; `unclear`: lines of steps so close beside each other that the squares cannot hold both: there nothing is moved."""
    fixed = sharpened(z, least)
    where = np.ones(z.shape, bool) if where is None else where
    fixed = np.where(where, fixed, z)
    up, side = jumps(fixed, least / 2)
    all_of_it = jumps(z, least)
    up &= where[1:] & where[:-1]
    side &= where[:, 1:] & where[:, :-1]
    spot = lambda q: np.asarray(at, float) + q[:, ::-1] * cell
    high_at = lambda q: _between(z, (q - np.asarray(at, float)) / cell)
    true_at, grain = source or (high_at, cell)
    out = max(1.2 * grain, 1.5)
    if cell > max(TELLS, 2 * grain):
        # Between points so far apart a ramp rises as much as a low wall: the source has a wall within two of its own cells.
        for on, way in ((up, (1, 0)), (side, (0, 1))):
            k = np.argwhere(on)
            a, b = spot(k), spot(k + way)
            u = (b - a) / cell
            most = np.max([np.abs(true_at((a + b) / 2 + u * (o + grain)) - true_at((a + b) / 2 + u * (o - grain))) for o in np.linspace(-cell / 2, cell / 2, 9)], axis=0) if len(k) else np.zeros(0)
            on[tuple(k[most < 0.7 * np.abs(fixed[tuple(k.T)] - fixed[tuple((k + way).T)])].T)] = False
    points, steps = {}, []
    # The ground's own fall on each side of a step, for its height at the place that a point goes to.
    fall = np.zeros((*z.shape, 2))
    for axis, on in ((1, side), (0, up)):
        d = np.where(on, np.nan, np.diff(fixed, axis=axis) / cell)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (1, 1)
        d = np.pad(d, pad, constant_values=np.nan)
        a, b = (d[:, :-1], d[:, 1:]) if axis == 1 else (d[:-1], d[1:])
        n = np.isfinite(a).astype(int) + np.isfinite(b)
        fall[..., 0 if axis == 1 else 1] = np.where(n, (np.nan_to_num(a) + np.nan_to_num(b)) / np.maximum(n, 1), 0)
    runs = []
    for chain in chains(up, side):
        e = np.array(chain)
        a, b = e[:, 1:], e[:, 1:] + np.where(e[:, :1] == 0, (1, 0), (0, 1))
        flip = fixed[a[:, 0], a[:, 1]] < fixed[b[:, 0], b[:, 1]]
        top, foot = np.where(flip[:, None], b, a), np.where(flip[:, None], a, b)
        run = [top, foot, fixed[top[:, 0], top[:, 1]] - fixed[foot[:, 0], foot[:, 1]], np.array([all_of_it[k][j, i] for k, j, i in chain]), (spot(top) + spot(foot)) / 2]
        # Every run goes so that the upper ground is on its left.
        d, up_there = np.gradient(run[4], axis=0) if len(chain) > 1 else np.zeros((1, 2)), spot(top) - spot(foot)
        runs.append([v[::-1] for v in run] if (d[:, 0] * up_there[:, 1] - d[:, 1] * up_there[:, 0]).sum() < 0 else run)
    whole = runs
    for corners in (False, True):  # what goes straight on belongs together first
        those = _split(joined([r[4] for r in whole], 5 * cell, corners), lambda i, j: goes_on(true_at, out, cell, whole[i][4], whole[j][4]))
        whole = [[np.concatenate([whole[k][n] for k in q]) for n in range(5)] for q in those]
    # Shorter than some squares it is a stone.
    whole = [[*r, _width(true_at, grain, swept(r[4], cell), cell)] for r in whole if len(r[2]) >= 4 and r[2].max() >= least]
    # A ramp of some metres never lies between two points alone; a wall does so every other time, but for one that runs along a row of them, or that the source shows a little
    # wider than it is: a finer source knows that it is steeper than one in one, and no ramp is that.
    whole = [r for r in whole if r[3].mean() >= 0.3 or grain < 0.75 * cell and r[5] < np.median(r[2])]
    close = _crowded([r[4] for r in whole], 1.9 * cell)
    unclear, whole = [swept(r[4], cell) for r, no in zip(whole, close) if no], [r for r, no in zip(whole, close) if not no]
    for own_, (top, foot, rise, _, middle, width) in enumerate(whole):
        others = np.concatenate([np.zeros((0, 2))] + [r[4] for k, r in enumerate(whole) if k != own_])
        line, head, tail = swept(middle, cell), np.zeros((0, 2)), np.zeros((0, 2))
        q, _, _, left = nearest(line, spread(line, 3.0))
        # Earth stands no steeper than as wide as it is high, and masonry beside what is paved holds what is steeper.
        wall = grain <= TELLS and width < max(np.median(rise), 0.5 * grain) and (hard is None or hard(np.r_[q + 1.5 * left, q - 1.5 * left]).mean() > 0.25)
        if wall:
            head, tail = (led_on(true_at, q, cell, 0.6 * grain, out, others, lambda q: _on(z, cell, at, q) & (hard is None or hard(q))) for q in (middle[::-1], middle))
            line = swept(np.concatenate([head[::-1], middle, tail]), cell)
        lean = THICK if wall else float(np.clip(max(np.median(rise), width if grain <= TELLS else width + grain), THICK, 1.2 * cell))
        # Every point near the line belongs to the ground above it or to that at its foot, and those with the line between them and a neighbour go to it.
        (r0, c0), (r1, c1) = _window(line, cell, at, z.shape)
        q = np.stack(np.mgrid[r0:r1, c0:c1], -1).reshape(-1, 2)
        p = spot(q)
        on, metre, off, left = nearest(line, p)
        long = np.hypot(*np.diff(line, axis=0).T).sum()
        shape = (r1 - r0, c1 - c0)
        # The line says on which side a point is, not its neighbours' heights: two of them would pass each other on their way to it.
        above, chain = (off >= 0).reshape(shape), np.zeros(shape, bool)
        for v in (top, foot):
            chain[v[:, 0] - r0, v[:, 1] - c0] = True
        inner = ((metre > 0) & (metre < long) & (np.abs(off) < 1.1 * cell)).reshape(shape)
        edge = chain.copy()
        for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            apart = (above[a] != above[b]) & inner[a] & inner[b]
            edge[a] |= apart
            edge[b] |= apart
        above, edge, chain, inner = (v.ravel() for v in (above, edge, chain, inner))
        go = on + left * np.where(above, lean / 2, -lean / 2)[:, None] - p
        edge &= (np.hypot(*go.T) < 1.6 * cell) & where[q[:, 0], q[:, 1]]
        if not (edge & above & chain).any() or not (edge & ~above & chain).any():
            continue
        # At a corner of the line one point of each side stands right in it, or the ground would cut it short.
        ahead = np.gradient(line, axis=0)[np.abs(np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))] - metre[:, None]).argmin(1)]
        for is_above, off_ in ((True, lean / 2), (False, -lean / 2)):
            k = np.flatnonzero(edge & (above == is_above))
            k = k[np.lexsort((((p[k] - on[k]) * ahead[k]).sum(1), metre[k]))]
            corners = beside(line, np.full(len(line), off_))[1:-1]
            for n, corner in zip(_each_its_own(p[k], p[k] + go[k], corners, 1.6 * cell), corners):
                if n is not None:
                    go[k[n]] = corner - p[k[n]]
        own = fixed[q[:, 0], q[:, 1]]
        flat = own + (fall[q[:, 0], q[:, 1]] * go).sum(1)
        # Where it fades it has no two points of its own: there the ground says it some way beside the line.
        more = np.concatenate([head, tail])
        far, beside_ = nearest(line, more)[1] if len(more) else np.zeros(0), edges_of(high_at, line, more, lean / 2, 1.5 * cell - lean / 2)
        levels, close = np.zeros((len(q), 2)), np.flatnonzero(edge | (np.abs(off) < 1.6 * cell) & (np.hypot(*(p - on).T) < 3 * cell))
        levels[close] = np.stack([even(np.r_[metre[k], far], np.r_[flat[k], b], metre[close], e) for k, b, e in ((edge & above & chain, beside_[0], 1), (edge & ~above & chain, beside_[1], -1))], 1)
        for n in np.flatnonzero(edge):
            points[int(q[n, 1]), int(q[n, 0])] = (*(p[n] + go[n]), levels[n, 0 if above[n] else 1])
        if wall:
            # What is left half way up beside masonry is a ledge or a stone of the survey: a bump on what is laid there.
            up_there, part = levels[:, 0] - levels[:, 1], (own - levels[:, 1]) / np.maximum(levels[:, 0] - levels[:, 1], 1e-9)
            near = (metre > 0) & (metre < long) & (np.abs(off) < 1.6 * cell) & ~edge & (up_there > FADED / 2) & where[q[:, 0], q[:, 1]] & (part > 0.15) & (part < 0.85)
            for n in np.flatnonzero(near):
                points.setdefault((int(q[n, 1]), int(q[n, 0])), (*p[n], levels[n, 0 if above[n] else 1]))
        steps.append({"line": line, "lean": lean, "wall": bool(wall)})
    # Where two steps meet the level beside one changes all at once: no point stands higher or lower there than the ground round the place it goes to.
    keys = list(points)
    if len(steps) > 1 and keys:
        to = np.array([points[k] for k in keys], float)
        met = np.sum([np.hypot(*(nearest(q["line"], to[:, :2])[0] - to[:, :2]).T) < 3 * cell for q in steps], axis=0) > 1
        turn = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        round_ = np.stack([true_at(to[met, :2] + out * np.array([np.cos(t), np.sin(t)])) for t in turn] + [true_at(to[met, :2])]) if met.any() else np.zeros((1, 0))
        to[met, 2] = np.clip(to[met, 2], round_.min(0), round_.max(0))
        points = dict(zip(keys, to))
    return [(*k, *map(float, v)) for k, v in points.items()], steps, unclear


def _width(high_at, grain, line, cell):
    """How wide a step is where its rise is in the source, less what the source's own cells make of an upright one; the middle of all its metres."""
    on, _, _, left = nearest(line, spread(line, 1.0))
    out = 0.6 * cell + 1.5 * grain
    a, c = _levels(high_at, on, left * out)
    off = np.arange(-out, out + 0.01, 0.1)
    part = (np.stack([high_at(on + left * o) for o in off]) - c) / np.maximum(a - c, 1e-6)
    low, high = off[(part > 0.25).argmax(0)], off[len(off) - 1 - (part < 0.75)[::-1].argmax(0)]
    ok = a - c > FADED
    return float(max(np.median(2 * (high - low)[ok]) - grain, 0)) if ok.any() else np.inf


def _crowded(lines, near):
    """Which lines run beside another one, nearer than that, for half of their own length: a landing between two walls, a stair, a ditch. A long wall with a short stair at its
    foot stays; the stair does not."""
    out, box = np.zeros(len(lines), bool), [(q.min(0) - near, q.max(0) + near) for q in lines]
    for i, a in enumerate(lines):
        for j in range(i + 1, len(lines)):
            if (box[i][0] < box[j][1]).all() and (box[j][0] < box[i][1]).all():
                d = np.hypot(*(a[:, None] - lines[j][None]).transpose(2, 0, 1)) < near
                out[i] |= d.any(1).mean() > 0.5
                out[j] |= d.any(0).mean() > 0.5
    return out


def goes_on(high_at, out, cell, a, b):
    """Between two rows of points in line the step itself, though no two points of the land show it there; or is it a gap that somebody drives through? `out`: so close to it the
    source can tell its two sides apart, and so near a ramp rises by little."""
    p, q = a[-1], b[0]
    if np.hypot(*(q - p)) < 1.1 * cell:
        return True
    # Wherever within a square it is.
    rise = lambda m, left: np.max([high_at(m + left * (o + out)) - high_at(m + left * (o - out)) for o in np.linspace(-0.6, 0.6, 7) * cell], axis=0)
    left = lambda way: np.array([-way[1], way[0]])
    c = corner_of(a, b, 2.5 * cell)
    if c is None:
        way = left(_way(np.array([p, q])))
        return rise(p + (q - p) * np.linspace(0, 1, 13)[1:-1, None], way).min() > 0.6 * min(np.median(rise(a[-4:], way)), np.median(rise(b[:4], way)))
    # To the corner and on from there; but the line is only known to half a square, and beyond the corner there is nothing.
    for e, m, way in ((p, a[-4:], left(_way(a[-6:]))), (q, b[:4], left(_way(b[:6])))):
        far = np.hypot(*(c - e))
        if rise(e + (c - e) * np.linspace(0, max(0.0, 1 - 0.6 * cell / max(far, 1e-9)), 6)[:, None], way).min() < 0.6 * np.median(rise(m, way)):
            return False
    return True


def sides(high_at, line, q, out):
    """Upper and lower level at places of a step: as the ground `out` beside it is, less what it falls by itself there. For the question whether there is a step at all."""
    if not len(q):
        return np.zeros((2, 0))
    on, _, _, left = nearest(line, q)
    return np.stack(_levels(high_at, on, left * out))


def edges_of(high_at, line, q, half, out):
    """How high the head and the foot of a step lie at places of it, `half` a step's width beside its line: as the ground `out` further away is, and each by the slope of its own
    side. On a hillside that goes on above it the head is no shelf, and the level yard below it is none either."""
    if not len(q):
        return np.zeros((2, 0))
    on, _, _, left = nearest(line, q)
    a, b, c, d = (high_at(on + left * o) for o in (half + out, half + 2 * out, -half - out, -half - 2 * out))
    most = np.maximum(a - c, 0) / 2
    return np.stack([a - np.clip(b - a, 0, most), c + np.clip(c - d, 0, most)])


def _levels(high_at, p, aside, most=np.inf):
    """The ground on both sides of a place; the slope that goes on over both of them, up to `most`, is no step. `aside`: towards the upper side, so far that both levels are
    reached."""
    a, b, c, d = (high_at(p + k * aside) for k in (1, 2, -1, -2))
    fall = np.clip((b - a + c - d) / 2, 0, np.minimum(np.maximum(a - c, 0) / 2, most * np.hypot(*np.atleast_2d(aside).T)))
    return a - fall, c + fall


def led_on(high_at, middle, cell, half, out, others, laid, most=40):
    """Where a step goes on beyond its last point, until it has faded into the ground; `middle`: its points so far, the last of them at the end in question, the upper ground
    on its left or, turned round, on its right. `half` as wide as it is, or as the source shows it; so far `out` beside it the ground is level again. It ends too where another
    step begins, where nothing is `laid` on the ground any more: open country stays as it was measured, and where most of it is gone all at once: there is a gate, and what
    still rises is its ramp. -> more points of it."""
    p, long = middle[-1], np.hypot(*(middle - middle[-1]).T)
    back = middle[max(0, len(middle) - 1 - int(np.argmax(long[::-1] > 5 * cell)))] if (long > 5 * cell).any() else middle[0]
    way = (p - back) / max(np.hypot(*(p - back)), 1e-9)
    left = np.array([-way[1], way[0]])
    up = np.sign(np.subtract(*high_at(middle[-min(4, len(middle)):].mean(0) + np.outer((1, -1), left * out))))
    found, slide, tries = [], np.linspace(-0.5, 0.5, 9) * cell, 0
    rise = lambda p: float(np.subtract(*_levels(high_at, p[None], up * left * out, 0.25))[0])
    before = [rise(q) for q in middle[-4:]]
    while len(found) < most and tries < 3:
        p = p + way * cell / 2
        # It bends as walls do, a little at a time: it lies where the ground falls most.
        fall = up * (high_at(p + np.outer(slide + half, left)) - high_at(p + np.outer(slide - half, left)))
        p = p + left * slide[np.argmax(fall - 0.02 * np.abs(slide) / cell)] * 0.5
        if len(others) and np.hypot(*(others - p).T).min() < 1.5 * cell or not laid(p + np.outer((1, -1), left * (half + 0.5))).any():
            break
        before.append(rise(p))
        if before[-1] < 0.4 * max(before[-1 - int(np.ceil(2 * out / cell)) :]):
            tries = 3
            break
        tries = tries + 1 if before[-1] < FADED else 0
        found.append(p)
    return np.array(found[: max(len(found) - tries, 0)]).reshape(-1, 2)


def banks(z, cell, at, where, steep, known=(), source=None, least=LEAST):
    """Slopes too steep to be paved, `steep` metres for a metre (one number, or one for every point of the land), where `where` is true: a step as wide as it is, for
    `pieces.cut`; and `whole`, its line until it has faded into the ground, for `shaped`. `known`: steps that are found already. `source`: as for `find`."""
    steep, finer = np.broadcast_to(np.asarray(steep, float), z.shape), source is not None and source[1] <= TELLS
    # On an even slope wider than a square no place is the steepest until it is softened some more; a narrow one is lost by that. So the widest first.
    out = []
    for times in (WIDE_ONE, 2, 1):
        out += _banks(z, cell, at, where, steep, 0.7 * steep * cell, [*known, *out], source if finer else None, least, times)
    # Wide squares make a gentle slope of a low bank narrower than they are: a finer source is asked about all that rises enough.
    return out + _banks(z, cell, at, where, steep, np.minimum(0.7 * steep * cell, 0.35 * least), [*known, *out], source, least) if finer and cell > TELLS else out


def _banks(z, cell, at, where, steep, least_rise, known, source, least, times=1):
    """`banks` among the slopes that rise by at least so much from one point of the land to the next, softened so many times."""
    soft, crest, wide_one = z, [], times == WIDE_ONE
    for _ in range(times):
        soft = _soft(soft)
    for axis in (0, 1):
        v, w, s = _across(soft, axis), _across(where, axis), _across(least_rise, axis)
        d = np.pad(np.abs(np.diff(v, axis=0)), ((1, 1), (0, 0)))
        crest.append(_across((d[1:-1] > s[1:]) & (d[1:-1] > d[:-2]) & (d[1:-1] >= d[2:]) & w[1:] & w[:-1], axis))
    spot, high_at, out = lambda q: np.asarray(at, float) + q[:, ::-1] * cell, lambda q: _between(z, (q - np.asarray(at, float)) / cell), []
    there = lambda q: _on(z, cell, at, q) & (_between(where.astype(float), (q - np.asarray(at, float)) / cell) > 0.5)
    (true_at, grain), reach = source or (high_at, cell), (15 if wide_one else 3) * cell
    runs = []
    for chain in chains(*crest):
        e = np.array(chain)
        a, b = e[:, 1:], e[:, 1:] + np.where(e[:, :1] == 0, (1, 0), (0, 1))
        middle, up_there = (spot(a) + spot(b)) / 2, (spot(b) - spot(a)) * np.sign(soft[b[:, 0], b[:, 1]] - soft[a[:, 0], a[:, 1]])[:, None]
        d = np.gradient(middle, axis=0) if len(chain) > 1 else np.zeros((1, 2))
        runs.append(middle[::-1] if (d[:, 0] * up_there[:, 1] - d[:, 1] * up_there[:, 0]).sum() < 0 else middle)
    groups = [np.concatenate([runs[k] for k in those]) for those in _split(joined(runs, 4 * cell), lambda i, j: goes_on(true_at, max(1.2 * grain, 1.5), cell, runs[i], runs[j]))]
    # What lies along steps that are found already is no other one: what is left of it beside them, or in line with them behind their ends.
    free = lambda q: np.all([np.hypot(*(nearest(one["line"], q)[0] - q).T) >= max(1.5 * cell, 0 if one["wall"] else one["lean"] / 2 + 0.5 * cell) for one in known], axis=0) if known else np.ones(len(q), bool)
    groups = [part for q in groups for part in np.split(q, np.flatnonzero(np.diff(free(q).astype(int))) + 1) if len(part) > 4 and free(part[:1])[0]]
    for middle in groups:
        line = swept(middle, cell)
        on = spread(line, 1.0)
        on, _, _, left = nearest(line, on)
        # How it falls, as the middle of all its metres: its head and its foot are where it is half as steep as at most.
        limit = float(np.median(_between(steep, (on - np.asarray(at, float)) / cell)))
        off = np.arange(-reach, reach + 0.01, 0.25)
        fall = np.diff(np.median([true_at(on + left * o) for o in off], axis=1)) / 0.25
        close = np.flatnonzero(np.abs(off[:-1]) < reach - (12 * cell if wide_one else 3))
        top = close[int(fall[close].argmax())] if len(close) else int(fall.argmax())
        low = high = top
        while low > 0 and fall[low - 1] > fall[top] / 2:
            low -= 1
        while high < len(fall) - 1 and fall[high + 1] > fall[top] / 2:
            high += 1
        lean, rise = 0.25 * (high + 1 - low), 0.25 * fall[low : high + 1].sum()
        # So much softened two terraces look like one slope, and a gate like none: only what is as wide as that, nearly everywhere, is one.
        if wide_one and (lean < 4 * cell or ((true_at(on + left * off[high + 1]) - true_at(on + left * off[low])) > 0.7 * rise).mean() < 0.9):
            continue
        if rise > least and rise > limit * lean:
            others = np.concatenate([np.zeros((0, 2))] + [spread(np.asarray(one["line"], float), cell) for one in known] + [q for q in groups if q is not middle and len(q) > 4])
            head, tail = (led_on(true_at, q, cell, wide := max(lean / 2, 0.6 * grain), wide + max(1.2 * grain, 1.5), others, there) for q in (middle[::-1], middle))
            line = swept(np.concatenate([head[::-1], middle, tail]), cell)
            line = beside(line, np.full(len(line), (off[low] + off[high + 1]) / 2))
            # Where it fades it is no steeper than paving can be: that goes on over it.
            on = spread(line, 1.0)
            k = np.flatnonzero(np.subtract(*sides(high_at, line, on, lean / 2 + 0.75 * cell)) > max(0.6 * limit * lean, least))
            if len(k) and k[-1] - k[0] > 4:
                out.append({"line": straight(on[k[0] : k[-1] + 1], 0.05), "lean": float(lean), "wall": False, "whole": line})
    return out


def _each_its_own(p, to, corners, most):
    """For every corner of a line the point that goes there, or None; both in the order of the line. Two corners close to each other do not take the same point, and no two
    points pass each other. `p`: where the points are, `to`: where they would go otherwise."""
    best, chosen = np.zeros(len(p) + 1), []
    for c in corners:
        far = np.where(np.hypot(*(p - c).T) < most, np.hypot(*(to - c).T), np.inf) + best[:-1]
        without = best + 100 * most
        taken = np.minimum.accumulate(np.r_[np.inf, far])
        chosen.append((taken < without, far))
        best = np.minimum(taken, without)
    out, end = [], len(p)
    for with_, far in chosen[::-1]:
        n = int(far[:end].argmin()) if with_[end] else None
        out.append(n)
        end = end if n is None else n
    return out[::-1]


def _window(line, cell, at, shape, room=3):
    """The rows and columns round a line: (first, first), (last + 1, last + 1)."""
    lo, hi = ((f(line[:, ::-1], axis=0) - np.asarray(at, float)[::-1]) / cell for f in (np.min, np.max))
    return np.maximum(np.floor(lo).astype(int) - room, 0), np.minimum(np.ceil(hi).astype(int) + room + 1, shape)


def shaped(z, cell, at, bank, taken):
    """The land's points at a bank under paving: those beside its head and its foot go there, those between lie on an even slope; as `find` gives them. `taken`: points that
    lie at another step already. And which of them lie where the bank fades and paving goes on over it."""
    line, wide = bank["whole"], bank["lean"]
    (r0, c0), (r1, c1) = _window(line, cell, at, z.shape, 3 + int(np.ceil(wide / 2 / cell)))
    q = np.stack(np.mgrid[r0:r1, c0:c1], -1).reshape(-1, 2)
    p, high_at = np.asarray(at, float) + q[:, ::-1] * cell, lambda q: _between(z, (q - np.asarray(at, float)) / cell)
    on, metre, off, left = nearest(line, p)
    s = spread(line, cell / 2)
    m, beside_ = nearest(line, s)[1], edges_of(high_at, line, s, wide / 2, 0.75 * cell)
    head, foot = (even(m, b, metre, e) for b, e in zip(beside_, (1, -1)))
    long, shape = np.hypot(*np.diff(line, axis=0).T).sum(), (r1 - r0, c1 - c0)
    inner, to = (metre > 0) & (metre < long), np.zeros(len(q), int)
    number = np.arange(len(q)).reshape(shape)
    for a, b in ((number[1:].ravel(), number[:-1].ravel()), (number[:, 1:].ravel(), number[:, :-1].ravel())):
        k = inner[a] & inner[b]
        a, b = a[k], b[k]
        for edge in (1, -1):
            u, v = off[a] - edge * wide / 2, off[b] - edge * wide / 2
            k = u * v < 0
            # The nearer of the two goes; where both edges of a narrow bank would have the same one, each takes the one on its own side.
            n = np.where(np.abs(u[k]) < np.abs(v[k]), a[k], b[k])
            n = np.where((to[n] == -edge) & (off[n] * edge < 0), np.where(n == a[k], b[k], a[k]), n)
            to[n] = edge
    out = {}
    for n in np.flatnonzero(inner & ((to != 0) | (np.abs(off) < wide / 2))):
        key = int(q[n, 1]), int(q[n, 0])
        go = to[n] * wide / 2 - off[n] if to[n] else 0.0
        if key not in taken and abs(go) < cell:
            t = np.clip((off[n] + go) / wide + 0.5, 0, 1)
            out[key] = (*(p[n] + left[n] * go), float(foot[n] + (head[n] - foot[n]) * t))
    # Beside it nothing stands half way up either.
    part = (z[q[:, 0], q[:, 1]] - foot) / np.maximum(head - foot, 1e-9)
    for n in np.flatnonzero(inner & (to == 0) & (np.abs(off) >= wide / 2) & (np.abs(off) < wide / 2 + 1.1 * cell) & (part > 0.1) & (part < 0.9) & (head - foot > FADED / 2)):
        key = int(q[n, 1]), int(q[n, 0])
        if key not in taken:
            out.setdefault(key, (*p[n], float(head[n] if off[n] > 0 else foot[n])))
    first, last = nearest(line, bank["line"][[0, -1]])[1]
    fades = dict(zip(map(tuple, q[:, ::-1].tolist()), (metre < first) | (metre > last)))
    return out, {key for key in out if fades[key]}


def calmed(z, cell, at, points, steps, paved, steep, free=(), rounds=6):
    """Paved ground as even as it is built. A drop too low for a wall lies between two or three points of the land, and where it goes slanting over the squares they make teeth of
    it: under paving it becomes a ramp some squares wide. `points`: those at a step, they stay but for the `free` ones. Nothing goes over from one side of a step to the other. At its rim the paving
    comes to the ground beside it, which stays as it is; but not to a bank, half as steep as `steep` or more, metres for a metre: that does not lift the yard at its foot.
    -> the land and the points, with their new heights."""
    v, still, steep = z.copy(), ~paved, np.broadcast_to(np.asarray(steep, float), z.shape)
    for (c, r), (_, _, high) in points.items():
        v[r, c], still[r, c] = high, still[r, c] or (c, r) not in free
    both, open_ = (paved[1:] & paved[:-1], paved[:, 1:] & paved[:, :-1]), [paved[1:] | paved[:-1], paved[:, 1:] | paved[:, :-1]]
    open_ = [w & ~no for w, no in zip(open_, parted(steps, cell, at, z.shape))]
    # What is higher than a step's least is a step nobody found: it stays.
    open_ = [w & (np.abs(np.diff(v, axis=k)) < np.where(both[k], LEAST, np.minimum(LEAST, 0.5 * (steep[1:] if k == 0 else steep[:, 1:]) * cell))) for k, w in enumerate(open_)]
    for _ in range(rounds):
        add = np.zeros_like(v)
        up, side = 0.2 * open_[0] * np.diff(v, axis=0), 0.2 * open_[1] * np.diff(v, axis=1)
        add[:-1] += up
        add[1:] -= up
        add[:, :-1] += side
        add[:, 1:] -= side
        v += np.where(still, 0, add)
    return np.where(still, z, v), points | {(c, r): (*points[c, r][:2], float(v[r, c])) for c, r in free}


def parted(steps, cell, at, shape):
    """Between which neighbours a step passes: two maps, for neighbours along y and along x."""
    out = [np.zeros((shape[0] - 1, shape[1]), bool), np.zeros((shape[0], shape[1] - 1), bool)]
    for one in steps:
        line = np.asarray(one["line"], float)
        (r0, c0), (r1, c1) = _window(line, cell, at, shape)
        q = np.stack(np.mgrid[r0:r1, c0:c1], -1).reshape(-1, 2)
        _, metre, off, _ = nearest(line, np.asarray(at, float) + q[:, ::-1] * cell)
        inner, off = ((metre > 0) & (metre < np.hypot(*np.diff(line, axis=0).T).sum())).reshape(r1 - r0, c1 - c0), off.reshape(r1 - r0, c1 - c0)
        for axis, w in enumerate(out):
            a, b = (np.s_[1:], np.s_[:-1]) if axis == 0 else (np.s_[:, 1:], np.s_[:, :-1])
            w[r0 : r1 - (axis == 0), c0 : c1 - (axis == 1)] |= (off[a] * off[b] <= 0) & inner[a] & inner[b]
    return out


def filled(z):
    """Heights nobody measured (nan) out of those round about: from squares twice as large, and those from larger ones still, so that the ground goes on evenly behind a border."""
    hole = np.isnan(z)
    if not hole.any() or hole.all():
        return np.nan_to_num(z)
    h, w = z.shape
    four = np.pad(z, ((0, h % 2), (0, w % 2)), constant_values=np.nan)
    four = np.stack([four[::2, ::2], four[1::2, ::2], four[::2, 1::2], four[1::2, 1::2]])
    many = np.isfinite(four).sum(0)
    half = filled(np.where(many > 0, np.nansum(four, 0) / np.maximum(many, 1), np.nan))
    if min(half.shape) > 1:
        r, c = np.nonzero(hole)
        z = z.copy()
        z[r, c] = _between(half, np.stack([(c - 0.5) / 2, (r - 0.5) / 2], 1))
    else:
        z = np.where(hole, half.repeat(2, 0).repeat(2, 1)[:h, :w], z)
    for _ in range(4):
        v = np.pad(z, 1, mode="edge")
        z = np.where(hole, (v[:-2, 1:-1] + v[2:, 1:-1] + v[1:-1, :-2] + v[1:-1, 2:]) / 4, z)
    return z


def _between(z, u):
    """Heights between the points of the land; `u`: column and row."""
    u = np.clip(u, 0, np.array(z.shape)[::-1] - 1.001)
    i, t = np.floor(u).astype(int), u - np.floor(u)
    row = lambda k: z[i[:, 1] + k, i[:, 0]] * (1 - t[:, 0]) + z[i[:, 1] + k, i[:, 0] + 1] * t[:, 0]
    return row(0) * (1 - t[:, 1]) + row(1) * t[:, 1]


def _soft(z):
    v = np.pad(z, 1, mode="edge")
    v = (v[:-2] + 2 * v[1:-1] + v[2:]) / 4
    return (v[:, :-2] + 2 * v[:, 1:-1] + v[:, 2:]) / 4


def _on(z, cell, at, q):
    """Whether places lie on the land at all."""
    u = (q - np.asarray(at, float)) / cell
    return ((u >= 0) & (u <= np.array(z.shape)[::-1] - 1)).all(1)


def _split(lists, holds):
    """Lists taken apart between two neighbours that do not hold together."""
    out = []
    for q in lists:
        out.append(q[:1])
        for i, j in zip(q[:-1], q[1:]):
            if holds(i, j):
                out[-1].append(j)
            else:
                out.append([j])
    return out


def beside(line, off):
    """A line moved to its left, every point by so much."""
    d = np.diff(line, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    m = np.r_[n[:1], n[:-1] + n[1:], n[-1:]]
    m /= np.maximum(np.hypot(*m.T), 1e-9)[:, None]
    return line + m * (off / np.maximum((m * np.r_[n, n[-1:]]).sum(1), 0.5))[:, None]
