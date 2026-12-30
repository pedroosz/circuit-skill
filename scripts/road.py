"""The road itself: middle, both edges, kerbs, heights, bank, and how sure each of them is."""

import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.ndimage import gaussian_filter1d as soft
from scipy.ndimage import median_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.special import erf

from ground import STANDING

REACH, FINE = 40.0, 0.25  # the road unrolled: so far to each side, m, and one column's width


def even(line, step=1.0, closed=True):
    d = np.r_[line, line[:1]] if closed else line
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(d, axis=0).T))]
    n = max(4, round(s[-1] / step))
    at = np.arange(n) * s[-1] / n if closed else np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(at, s, d[:, k]) for k in (0, 1)], 1)


def frame(line, wave=4.0):
    """Even steps of a metre on a softened closed line, with the direction to the driver's right."""
    c = even(np.stack([soft(even(line)[:, k], wave, mode="wrap") for k in (0, 1)], 1))
    t = np.roll(c, -2, 0) - np.roll(c, 2, 0)
    t /= np.hypot(*t.T)[:, None]
    return c, t, np.stack([t[:, 1], -t[:, 0]], 1)


def across():
    return np.arange(-REACH, REACH + FINE / 2, FINE)


def unroll(grid, image, c, right):
    e = across()
    p = c[:, None] + e[None, :, None] * right[:, None]
    return grid.at(image, p) if image.ndim == 2 else np.stack([grid.at(image[..., k], p) for k in range(image.shape[2])], 2)


def strange(light, rgb, has_colour, core=3.5):
    """0 where it looks like the asphalt in the middle of the road near by, 1 where it surely is something else."""
    e = across()
    mid = np.abs(e) < core
    here = lambda v, q=50: median_filter(np.percentile(v[:, mid], q, axis=1), 61, mode="wrap")[:, None]
    grey = rgb.mean(2)
    if light is None:
        # No laser: a road is darker than what lies beside it, by how much depends on the picture.
        base = here(grey)
        span = np.percentile(grey[:, (np.abs(e) > 8) & (np.abs(e) < 25)], 60) - np.median(base)
        out = (grey - base) / max(abs(span), 12.0) / 0.55
        return np.clip(out if span > 0 else np.abs(out), 0, 1)
    base = here(light)
    span = max(np.percentile(light, 85) - np.median(base), 4.0)
    out = (light - base) / span / 0.45
    if has_colour:
        # Colour without brightness: green paint is as dark as asphalt.
        tint = np.stack([rgb[..., 1] - rgb[..., 0], rgb[..., 2] - rgb[..., 1]], 2)
        off = np.sqrt(sum((tint[..., k] - here(tint[..., k])) ** 2 for k in (0, 1)))
        # Dust makes asphalt paler and browner beside the line that everybody drives: only more than that counts.
        out = np.maximum(out, np.maximum((grey - here(grey) - 40) / 35, (off - 9) / 14))
    return np.clip(out, 0, 1)


def find_edges(odd, narrow, wide, before=None):
    """Both edges, metres from the middle, by the best way round the lap: road inside, something else just outside, few jumps."""
    e = across()
    zero = len(e) // 2
    off = np.arange(narrow, wide + 0.01, FINE)
    found, sure = [], []
    for side in (-1, 1):
        lane = odd[:, zero:] if side > 0 else odd[:, zero::-1]
        # What runs along the road counts, what lies across it (grid places, tyre marks) does not.
        lane = np.minimum(soft(lane, 2.0, axis=0, mode="wrap") * 1.15, 1)
        # Paler or darker asphalt is still asphalt.
        firm = np.clip(lane - 0.5, 0, 1) * 2
        inside = np.cumsum(firm, 1) - firm
        cost = []
        for x in off:
            i = round(x / FINE)
            outside = lane[:, i : i + 4].mean(1)
            step = outside - lane[:, i - 3 : i].mean(1)
            cost.append(0.55 * inside[:, i] - 1.6 * step - 1.0 * outside - 0.012 * x / FINE)
        cost = np.array(cost).T
        if before is not None:
            cost += 0.02 * np.abs(off[None] - before[0 if side < 0 else 1][:, None])
        n, m = cost.shape
        turn = 2.2 * np.abs(off[:, None] - off[None])
        two = np.r_[cost, cost]
        back = np.zeros((2 * n, m), np.int16)
        total = two[0].copy()
        for i in range(1, 2 * n):
            t = total[None] + turn
            back[i] = t.argmin(1)
            total = t[np.arange(m), back[i]] + two[i]
        way = np.zeros(2 * n, int)
        way[-1] = total.argmin()
        for i in range(2 * n - 1, 0, -1):
            way[i - 1] = back[i, way[i]]
        h = n // 2
        way = np.r_[way[n : n + h], way[h:n]]
        found.append(off[way])
        # Sure where one place is much better than all others more than a metre away.
        best = cost[np.arange(n), way]
        other = np.where(np.abs(off[None] - off[way][:, None]) > 1.0, cost, np.inf).min(1)
        k = np.round(off[way] / FINE).astype(int)
        there = np.array([lane[i, k[i] : k[i] + 4].max() for i in range(n)])
        sure.append(np.clip(0.55 * there + 0.45 * np.clip((soft(other - best, 3, mode="wrap") + 0.4) / 0.9, 0, 1), 0, 1))
    return found, sure


def see(grid, rgb, light, has_colour, c, right, core=3.5):
    return strange(None if light is None else unroll(grid, light, c, right), unroll(grid, rgb, c, right), has_colour, core)


def shift_of(grid, rgb, light, line, most=16):
    """How far the picture lies beside the map as a whole, east and north: where the band under the lap is darkest and calmest."""
    look = rgb.mean(2) if light is None else light
    c, _, right = frame(line[:-1])
    c, right = c[::4], right[::4]
    e = np.arange(-5, 5.1, 1.0)
    best = (np.inf, 0, 0)
    for a in range(-most, most + 1):
        for b in range(-most, most + 1):
            v = grid.at(look, c[:, None] + [a, b] + e[None, :, None] * right[:, None])
            cost = v.mean() + v.std(1).mean() + 0.15 * np.hypot(a, b)
            best = min(best, (float(cost), a, b))
    return np.array(best[1:], float)


def follow(grid, rgb, light, has_colour, rough, narrow=4.0, wide=11.0, rounds=4):
    """From the map's rough line to the true middle: find both edges, move to their middle, again."""
    c, _, right = frame(rough[:-1])
    before = None
    for k in range(rounds):
        odd = see(grid, rgb, light, has_colour, c, right, min(3.5, narrow - 0.5))
        (l, r), sure = find_edges(odd, narrow - (1.0 if k == 0 else 0.0), wide + (4 if k == 0 else 0), before)
        l, r = soft(l, 2.5, mode="wrap"), soft(r, 2.5, mode="wrap")
        print(f"  round {k + 1}: width {np.percentile(l + r, 5):.1f} {np.median(l + r):.1f} {np.percentile(l + r, 95):.1f} m, middle moved {np.abs(r - l).mean() / 2:.2f} m")
        if k + 1 == rounds:
            return c, right, l, r, sure, odd
        c, _, right = frame(c + right * ((r - l) / 2)[:, None])
        before = None


def fine_edges(grid, rgb, c, right, l, r, cell, narrow, wide, rounds=3):
    """Both edges to a tenth of the point of a coarse picture: at every metre the blurred step from the dark road to what lies beside
    it, or to a painted line there, that fits the picture best over some metres along the road. Gives also how high that step is."""
    look = rgb.mean(2)
    blur = 0.55 * cell
    e = np.arange(-wide - 3 * cell, wide + 3 * cell + 0.01, 0.25)
    for k in range(rounds):
        v = grid.at(look, c[:, None] + e[None, :, None] * right[:, None], order=1)
        v = soft(v, 3 * cell, axis=0, mode="wrap")
        found, high = [], []
        for side in (-1, 1):
            x, row = side * e[::side], v[:, ::side]
            best, at, step = np.full(len(c), np.inf), np.zeros(len(c)), np.zeros(len(c))
            for w in np.arange(narrow, wide + 0.01, 0.1):
                near = (x > w - 2 * cell) & (x < w + 1.4 * cell)
                z = (x[near] - w) / blur
                a = np.stack([np.ones(near.sum()), 0.5 * (1 + erf(z / 2**0.5)), np.exp(-0.5 * z * z)], 1)
                b = row[:, near] @ np.linalg.pinv(a).T
                # Of two that fit alike the higher step is the road's edge; a line darker than the road is a shadow.
                miss = ((row[:, near] - b @ a.T) ** 2).mean(1) / (1 + np.maximum(0.5 * b[:, 1] + b[:, 2], 0))
                miss[b[:, 2] < -3] = np.inf
                better = miss < best
                best[better], at[better], step[better] = miss[better], w, b[better, 1]
            found.append(at)
            high.append(step)
        l, r = found
        if k + 1 < rounds:
            c, _, right = frame(c + right * soft(np.clip((r - l) / 2, -cell, cell), 8, mode="wrap")[:, None])
    return c, right, l, r, high


def calm(c, right, l, r, trust, wave, width_wave=250.0):
    """The road as it is built: its bend changes evenly and its width slowly, so what wavers in the edges of a coarse picture within
    `wave` metres is the picture's. `trust` says how much each metre is worth, 0 to 1; where that is little the line goes on evenly."""
    n = len(c)

    def even_out(v, weight, order, long):
        d = sparse.eye(n, format="csc")
        for _ in range(order):
            d = sparse.csc_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), (n, n)) @ d - d
        a = sparse.diags(weight) + (long / (2 * np.pi)) ** (2 * order) * (d.T @ d)
        return spsolve(a.tocsc(), weight[:, None] * v if v.ndim > 1 else weight * v)

    weight = np.maximum(trust, 1e-4)
    middle = even_out(c + right * ((r - l) / 2)[:, None], weight, 3, wave)
    wide = l + r
    smooth = np.median(wide)
    for _ in range(4):
        # A place that is wider than its neighbours by a metre is a mistake more often than a wide place.
        smooth = even_out(wide, weight / (1 + ((wide - smooth) / 0.5) ** 2), 2, width_wave)
    new, _, across_ = frame(middle, 0.5)
    half = smooth[cKDTree(middle).query(new)[1]] / 2
    return new, across_, half, half.copy()


def reach_to(c, right, side, line, closed=True, most=25.0):
    """How far from each point of the middle line, straight across the road to one side (-1 left, 1 right), a line runs; nan where it does not."""
    line = even(np.asarray(line, float), 0.5, closed)
    if closed:
        line = np.r_[line, line[:1]]
    t = np.stack([-right[:, 1], right[:, 0]], 1)
    out = np.full(len(c), np.nan)
    for i, near in enumerate(cKDTree(line).query_ball_point(c, most, workers=2)):
        k = np.sort(np.array(near, int))
        k = k[k + 1 < len(line)]
        if not len(k):
            continue
        a, b = line[k] - c[i], line[k + 1] - c[i]
        u, w = a @ t[i], b @ t[i]
        hit = (u <= 0) != (w <= 0)
        if hit.any():
            x = u[hit] / (u[hit] - w[hit])
            far = side * ((a[hit] + x[:, None] * (b - a)[hit]) @ right[i])
            far = far[far > 0]
            if len(far):
                out[i] = far.min()
    return out


def centred(c, right, l, r, *more):
    """The same two edges round a middle line that lies in their middle again; what else is known per metre goes with it."""
    ends = c - right * l[:, None], c + right * r[:, None]
    new, _, across = frame(c + right * ((r - l) / 2)[:, None])
    k = cKDTree(c).query(new)[1]
    a, b = (reach_to(new, across, s, e) for s, e in zip((-1, 1), ends))
    a, b = np.where(np.isfinite(a), a, l[k]), np.where(np.isfinite(b), b, r[k])
    return new, across, a, b, [v[k] for v in more]


def by_hand(c, right, l, r, lines):
    """Edges that a person drew: {side, line = [[east, north], ...]}; each holds from its first to its last point and joins what was
    found over the 6 m beyond."""
    out = {-1: l.copy(), 1: r.copy()}
    drawn = {-1: np.zeros(len(c), bool), 1: np.zeros(len(c), bool)}
    for q in lines:
        side = {"left": -1, "right": 1}[q["side"]]
        at = reach_to(c, right, side, q["line"], closed=False)
        ok = np.isfinite(at)
        if not ok.any():
            print(f"  an edge drawn by hand is nowhere beside the road: {q['line'][0]}")
            continue
        out[side][ok] = at[ok]
        drawn[side] |= ok
    for side, first in ((-1, l), (1, r)):
        d, n = drawn[side], len(c)
        if not d.any():
            continue
        # The step at each end is spread over the metres outside.
        step = np.where(d, out[side] - first, 0)
        near = cKDTree(np.nonzero(d)[0][:, None])
        far, k = near.query(np.arange(n)[:, None])
        fade = np.clip(1 - far / 6, 0, 1)
        out[side] = np.where(d, out[side], first + step[np.nonzero(d)[0][k]] * fade)
    return out[-1], out[1], drawn[-1], drawn[1]


def apart(l, r, sl, sr, least):
    """Both edges cannot be the same line. Where a shadow, a way in or the pit lane's own line has drawn them together closer than `least`, one of
    them is not the edge: the one that strays more from where it runs before and after. It is laid as far from the other as the road is wide round
    about, and no longer believed. Gives both edges, how sure each is, and where that was."""
    close = l + r < least
    if not close.any():
        return l, r, sl, sr, close
    k, ok = np.arange(len(l)), ~nd.binary_dilation(close, iterations=5)
    if ok.sum() < len(l) / 4:
        return l, r, sl, sr, close
    usual, bl, br = (np.interp(k, k[ok], median_filter(v[ok], 61, mode="wrap"), period=len(l)) for v in (l + r, l, r))
    left = np.abs(l - bl) > np.abs(r - br)
    # From metre to metre the same one, or the edge would jump from side to side.
    label, count = nd.label(close)
    for q in range(1, count + 1):
        m = label == q
        left[m] = left[m].mean() > 0.5
    return (np.where(close & left, usual - r, l), np.where(close & ~left, usual - l, r), np.where(close & left, 0, sl), np.where(close & ~left, 0, sr), close)


def to_paint(grid, rgb, c, right, l, r, reach=2.2):
    """Both edges moved onto the painted line or the pale kerb that a fine photo shows beside dark asphalt: where the picture has
    risen half-way from the asphalt just inside to the brightest within the next metre. Also: where such a line was found."""
    look = rgb.mean(2)
    step = 0.1
    out, seen = [], []
    for side, w in ((-1, l), (1, r)):
        e = np.arange(-reach - 1.5, reach + 1.3, step)
        xy = c[:, None] + side * right[:, None] * (w[:, None] + e)[..., None]
        v = soft(grid.at(look, xy), 1.5, axis=0, mode="wrap")
        one = round(1.0 / step)
        inside = np.stack([v[:, k - one : k - 3].mean(1) for k in range(one, len(e) - one)], 1)
        ahead = np.stack([v[:, k : k + one].max(1) for k in range(one, len(e) - one)], 1)
        off = e[one : len(e) - one]
        here = v[:, one : len(e) - one]
        # Where the picture crosses the half height, by how much it climbs there.
        climb = ahead - inside
        half = np.abs(here - (inside + ahead) / 2) / np.maximum(climb, 1)
        # Never over a line that lies nearer: from there on it is no longer the road.
        base = np.median(v[:, : 2 * one], 1)[:, None]
        over = np.maximum.accumulate(v, 1)[:, one - 5 : len(e) - one - 5] > base + 45
        cost = 1.2 * np.minimum(half, 1) - np.clip(climb / 60, 0, 1.5) + 0.12 * np.abs(off) + 1.5 * over
        n, m = cost.shape
        turn = 6.0 * np.minimum(np.abs(off[:, None] - off[None]), 0.6)
        two = np.r_[cost, cost]
        back, total = np.zeros((2 * n, m), np.int16), two[0].copy()
        for i in range(1, 2 * n):
            t = total[None] + turn
            back[i] = t.argmin(1)
            total = t[np.arange(m), back[i]] + two[i]
        way = np.zeros(2 * n, int)
        way[-1] = total.argmin()
        for i in range(2 * n - 1, 0, -1):
            way[i - 1] = back[i, way[i]]
        way = np.r_[way[n : n + n // 2], way[n // 2 : n]]
        at, rise = off[way], climb[np.arange(n), way]
        good = rise > 25
        # The line itself belongs to the road; between good places the edge goes on evenly.
        found = w + at + 0.15
        k = np.arange(n)
        if good.sum() > n / 4:
            found = np.where(good, found, np.interp(k, k[good], found[good], period=n))
        out.append(soft(median_filter(found, 7, mode="wrap"), 1.5, mode="wrap"))
        seen.append(good)
    return out, seen


def kerbs(grid, rgb, light, c, right, l, r):
    """Where painted kerbs stand, by their stripes: colour that comes and goes along the edge every metre or so.
    Gives for both sides how much it looks like one (0 to 1) and how wide it is, m."""
    n = len(c)
    fine = 4
    at = np.arange(n * fine) / fine
    wrap = lambda v: np.interp(at, np.arange(n + 1), np.r_[v, v[:1]])
    p, q = np.stack([wrap(c[:, 0]), wrap(c[:, 1])], 1), np.stack([wrap(right[:, 0]), wrap(right[:, 1])], 1)
    out = []
    for side, w in ((-1, l), (1, r)):
        e = np.arange(0.4, 3.6, 0.2)
        xy = p[:, None] + side * (wrap(w)[:, None] + e)[..., None] * q[:, None]
        v = np.stack([grid.at(rgb[..., k], xy) for k in range(3)], 2)
        # A white block is bright and a coloured one is not; a shadow of a fence is dark on dark.
        waves = v - soft(v, 1.5 * fine, axis=0, mode="wrap")
        strong = np.sqrt(soft((waves**2).mean(2), 1.3 * fine, axis=0, mode="wrap"))
        bright = soft(v.max(2), 1.5 * fine, axis=0, mode="wrap")
        like = np.clip((strong - 13) / 14, 0, 1) * np.clip((bright - 125) / 40, 0, 1)
        whole = lambda a: a.reshape(n, fine, -1).mean(1)
        like = whole(like)
        look = soft(like[:, 1:4].mean(1), 1.5, mode="wrap")
        wide = 0.4 + 0.2 * np.cumprod(like > 0.3, 1).sum(1)
        out.append((look, soft(wide, 3, mode="wrap")))
    return out


def runs(on, shortest, bridge):
    """Closed row of yes and no: closes gaps up to `bridge`, drops pieces under `shortest`."""
    n = len(on)
    for value, least in ((True, bridge), (False, shortest)):
        on = on.copy()
        if on.all() or not on.any():
            return on
        first = int(np.nonzero(on != np.roll(on, 1))[0][0])
        a = np.roll(on, -first)
        edges = np.r_[0, np.nonzero(a[1:] != a[:-1])[0] + 1, n]
        for i, j in zip(edges[:-1], edges[1:]):
            if a[i] != value and j - i < least:
                a[i:j] = value
        on = np.roll(a, first)
    return on


def heights(p, c, right, l, r, step=2):
    """Height and bank every `step` metres: a plane through all laser points of a few metres of road, those that do not
    belong to it left out. Compares the passes of the aeroplane with each other."""
    t = np.stack([-right[:, 1], right[:, 0]], 1)
    on = ~np.isin(p["kind"], STANDING)  # objects stay: on a bridge the road is one of them, and what stands on it is left out below
    xy = np.stack([p["x"][on], p["y"][on]], 1)
    near = cKDTree(c).query(xy, distance_upper_bound=float(max(l.max(), r.max())), workers=2)[0] < np.inf
    xy, z, strip = xy[near], p["z"][on][near].astype("f8"), p["strip"][on][near]
    tree = cKDTree(xy)
    at = np.arange(0, len(c), step)
    high, bank, error, count, between = (np.full(len(at), np.nan) for _ in range(5))
    passes = []
    last = None
    for m, i in enumerate(at):
        k = np.array(tree.query_ball_point(c[i], np.hypot(max(l[i], r[i]), 4.0)), int)
        d = xy[k] - c[i]
        u, v = d @ t[i], d @ right[i]
        ok = (np.abs(u) < 4) & (v < r[i] - 0.4) & (v > 0.4 - l[i])
        k, u, v = k[ok], u[ok], v[ok]
        count[m] = len(k)
        if len(k) < 25:
            continue
        # Bridges, cars and masts lie over the road: begin with the lowest thing that many points agree on.
        low = np.percentile(z[k], 25)
        if last is not None and abs(low - last) > 1.5:
            near_last = np.abs(z[k] - last) < 1.0
            low = np.median(z[k][near_last]) if near_last.sum() > 25 else low
        a = np.stack([np.ones(len(k)), u, v, u * u], 1)
        good = np.abs(z[k] - low) < 0.9
        for _ in range(6):
            if good.sum() < 20:
                break
            x = np.linalg.lstsq(a[good], z[k][good], rcond=None)[0]
            e = z[k] - a @ x
            spread = 1.48 * np.median(np.abs(e[good]))
            good = np.abs(e) < max(0.05, 2.5 * spread)
        if good.sum() < 20:
            continue
        last = high[m] = x[0]
        bank[m] = x[2]
        error[m] = spread / np.sqrt(good.sum())
        # Each pass by itself, one that lies a hand higher too: the plane above may have left it out as a whole.
        all_of = np.abs(e) < 0.35
        by = [(q, np.median(e[all_of & (strip[k] == q)]), (all_of & (strip[k] == q)).sum()) for q in np.unique(strip[k][all_of])]
        by = [b for b in by if b[2] > 15]
        if len(by) > 1:
            between[m] = max(b[1] for b in by) - min(b[1] for b in by)
            passes.append((m, by))
    return at, high, bank, error, count, between, passes


def decks(high, step=2, most=80):
    """(first, behind the last) place where the height jumps up and soon down again: some surveys take the deck of a bridge
    over the road for the ground."""
    n = len(high)
    jump = np.nan_to_num(np.roll(high, -2) - high)
    limit = 0.45 * 2 * step  # nobody builds a road that steep
    out, behind = [], -1
    for a in np.nonzero(jump > limit)[0]:
        if a < behind:
            continue
        down = np.nonzero(jump[(a + np.arange(1, most // step)) % n] < -limit)[0]
        if len(down):
            last = down[0]
            while last + 1 in down:
                last += 1
            behind = int(a + last + 4)
            out.append((int(a), behind))
    return out


def under(c, right, l, r, a, b):
    """Nobody sees the road under a bridge: from metre a to metre b both edges go on as they came and as they leave."""
    n = len(c)
    a, b = a - 6, b + 6
    k = np.arange(a, b + 1) % n
    t = ((np.arange(a, b + 1) - a) / (b - a))[:, None]
    ends = []
    for side, w in ((-1, l), (1, r)):
        e = c + side * right * w[:, None]
        p, q = e[a % n], e[b % n]
        u, v = (p - e[(a - 8) % n]) / 8 * (b - a), (e[(b + 8) % n] - q) / 8 * (b - a)
        ends.append((2 * t**3 - 3 * t**2 + 1) * p + (t**3 - 2 * t**2 + t) * u + (3 * t**2 - 2 * t**3) * q + (t**3 - t**2) * v)
    c, right, l, r = c.copy(), right.copy(), l.copy(), r.copy()
    across = ends[1] - ends[0]
    wide = np.hypot(*across.T)
    c[k], right[k], l[k], r[k] = (ends[0] + ends[1]) / 2, across / wide[:, None], wide / 2, wide / 2
    return c, right, l, r


def level_passes(at, c, high, passes):
    """Each pass of the aeroplane lies a few centimetres higher, lower or askew to the others, so where one begins or ends
    the road would get a step. Gives each pass its own small lift and tilt so that they agree, and the height without them.
    Also returns by how much they disagree before and after, m (typical, worst)."""
    seen = {}
    for m, by in passes:
        if not np.isfinite(high[m]):
            continue
        for q, d, n in by:
            seen.setdefault(int(q), []).append((m, high[m] + d, np.sqrt(n)))
    if len(seen) < 2:
        return high, (0.0, 0.0), (0.0, 0.0)
    seen = {q: np.array(v) for q, v in seen.items() if len(v) > 8}
    # The rim of a pass is its worst part, up to 15 cm off: it comes in and goes out over 60 m of road, not at once.
    n = len(at)
    for q, v in seen.items():
        there = np.zeros(n, bool)
        there[v[:, 0].astype(int)] = True
        there = nd.binary_closing(np.tile(there, 3), iterations=8)
        rim = nd.distance_transform_edt(there)[n : 2 * n] if not there.all() else np.full(n, 1e9)
        v[:, 2] *= np.clip(rim[v[:, 0].astype(int)] / 30, 0.01, 1)
    where = (c[at] - c[at].mean(0)) / 500.0
    a = np.c_[np.ones(len(at)), where]
    lift = {q: np.zeros(3) for q in seen}

    def joint():
        s, w = np.zeros(len(at)), np.zeros(len(at))
        for q, v in seen.items():
            m = v[:, 0].astype(int)
            np.add.at(s, m, v[:, 2] * (v[:, 1] - a[m] @ lift[q]))
            np.add.at(w, m, v[:, 2])
        return s / np.maximum(w, 1e-9), w

    def apart():
        h, _ = joint()
        d = np.concatenate([v[:, 1] - a[v[:, 0].astype(int)] @ lift[q] - h[v[:, 0].astype(int)] for q, v in seen.items()])
        return float(np.std(d)), float(np.percentile(np.abs(d), 99))

    before = apart()
    for _ in range(300):
        h, _ = joint()
        for q, v in seen.items():
            m = v[:, 0].astype(int)
            lift[q] = np.linalg.solve(a[m].T @ a[m] + np.eye(3) * 2, a[m].T @ (v[:, 1] - h[m]))
        mean = np.mean(list(lift.values()), 0)
        lift = {q: x - mean for q, x in lift.items()}
    h, w = joint()
    return np.where(w > 0, h, high), before, apart()
