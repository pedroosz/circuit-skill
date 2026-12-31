"""The road out of as few pieces as the picture allows: straights, arcs and the even change between them, and a width that is steady or
changes evenly. Nobody builds a road whose edge bulges by a hand's breadth every thirty metres; what a picture shows of that is its
own grain, a painted strip beside the white line, a shadow, a tree. Here a change has to be worth it: every new piece costs something,
and is only taken where the edges in the picture say so over a long way. No list of bends is needed (`built.py` takes one)."""

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import built
import road

PIECE = 2.5  # what one more change in how the road bends costs, in m2 of picture and road apart, times metres
BEND = 0.02  # what a metre that is not straight costs: nothing beside a bend, enough to make a straight of one that is nearly so
WIDTH = 0.1  # the same for the width: one more place where it begins or ends to change
WIDEN = 0.01  # a metre on which it changes
STEEP = 0.5  # and how much worse a quick change is than a slow one
ROOM = 2.3  # metres past the inner edge that a hairpin leaves room for: the kerb and what follows it would fold over themselves in a narrower one
HAND = 1.01  # an edge that a person drew: as sure as can be, and above one it counts in full, however far the road still is from it
FAR = 0.3  # metres: an edge in the picture that lies further off counts less and less
SHOWN = 0.2  # with a line at fewer of the edges than that a photo is not asked where they are


def ring(n, row, closed=True):
    """The matrix that lays the numbers of `row`, {how far ahead: factor}, over every place of a closed row; of an open one over every place that has all its neighbours."""
    if not closed:
        i = np.arange(max(-min(row), 0), n - max(max(row), 0))
        return sum(sp.csr_matrix((np.full(len(i), v), (i, i + j)), (n, n)) for j, v in row.items())
    i = np.arange(n)
    return sum(sp.csr_matrix((np.full(n, v), (i, (i + j) % n)), (n, n)) for j, v in row.items())


def fit(c, half, look, rounds=5, least=0.0, closed=True):
    """The even road nearest to a rough one: a closed row of points a metre apart, its half width, its curvature (left is +), and what was seen.
    `closed=False`: a road with two ends. `least`: half of the narrowest road there is. `look(c, right, half, round)` gives the edges in the picture from any middle line: metres to the left, how sure, to the right, how sure."""
    for turn in range(rounds):
        was = len(half)
        c = road.even(c, 1.0, closed)
        n = len(c)
        half = np.interp(np.arange(n) / n, np.arange(was) / was, half, period=1.0) if closed else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, was), half)
        h = np.hypot(*(np.roll(c, -1, 0) - c)[: None if closed else -1].T).mean()
        t, right = built.heading(c, closed)
        a = np.arctan2(t[:, 1], t[:, 0])
        bend = np.angle(np.exp(1j * (np.roll(a, -1) - np.roll(a, 1)))) / (2 * h) if closed else np.gradient(np.unwrap(a)) / h
        l, sl, r, sr = look(c, right, half, turn)
        # Unknown at every metre: how far the middle moves to the right, and the half width.
        slope, curve = ring(n, {0: -1 / h, 1: 1 / h}, closed), ring(n, {-1: 1 / h**2, 0: -2 / h**2, 1: 1 / h**2}, closed)
        one, nil = sp.identity(n, format="csr"), sp.csr_matrix((n, n))
        edges, seen, sure = sp.bmat([[-one, one], [one, one]]).tocsr(), np.r_[l, r], np.r_[sl, sr]
        turned = -curve - sp.diags(bend**2)
        k, kk = sp.hstack([turned, nil]).tocsr(), sp.hstack([curve @ turned, nil]).tocsr()
        w1, w2 = sp.hstack([nil, slope]).tocsr(), sp.hstack([nil, curve]).tocsr()
        x, bends = np.r_[np.zeros(n), half], curve @ bend
        far = max(FAR, 0.6 - 0.12 * turn)  # an edge so far beside the road is something else
        # A change costs by whether it is there, hardly by how much: the logarithm. From forgiving to strict, or it would keep the first pieces it finds.
        dear = lambda v, least, cost: sp.diags(cost / 2 / (np.abs(v) + least) ** 2)
        for i in range(40):
            soft = max(0.0, 1 - i / 25)
            off = edges @ x - seen
            # What a person read off counts in full, however far the road still is from it.
            w = np.where(sure > 1, sure, sure / (1 + (off / (far * 12**soft)) ** 2))
            pk, pb = dear(kk @ x + bends, 2e-5 * 10 ** (1.5 * soft), PIECE / 3.3), dear(k @ x + bend, 2e-4 * 10**soft, BEND)
            pw, ps = dear(w2 @ x, 3e-4 * 10 ** (1.5 * soft), WIDTH / 3.3), dear(w1 @ x, 1e-3 * 10**soft, WIDEN) + STEEP * one
            tight = np.r_[np.zeros(n), np.where(x[n:] < least, 2.0, 0.0)]
            # Inside a hairpin as wide as a square the edge would run back over itself.
            now, most = k @ x + bend, 1 / (np.maximum(x[n:], 1.0) + ROOM)
            fold = sp.diags(np.where(np.abs(now) > most, 3e4, 0.0))
            m = edges.T @ sp.diags(w) @ edges + sp.diags(tight) + kk.T @ pk @ kk + k.T @ (pb + fold) @ k + w2.T @ pw @ w2 + w1.T @ ps @ w1 + 1e-9 * sp.identity(2 * n)
            x = splu(m.tocsc()).solve(edges.T @ (w * seen) + tight * least - kk.T @ (pk @ bends) - k.T @ (pb @ bend) + k.T @ (fold @ (np.sign(now) * np.minimum(np.abs(now), most) - bend)))
        move, half = x[:n], x[n:]
        c, bend = c + right * move[:, None], k @ x + bend
    # Where the width begins to change nobody leaves a corner.
    half = gaussian_filter1d(half, 4, mode="wrap" if closed else "nearest")
    return c, half, bend, (l + move, sl, r - move, sr)


def hairpins(c, half, bend, left, right_, sure):
    """Bends nearly as tight as the road is wide, once more and by themselves: there a middle line that is a little askew leaves a dent in the inner edge. Both edges are
    laid on what was seen, `left` and `right_`, and may not bend the other way. `sure`: how far to believe each. Elsewhere the road stays as it is."""
    n, reach = len(c), 45
    tight = np.abs(bend) * (half + ROOM) > 0.9
    if not tight.any():
        return c, half
    wide = np.convolve(np.r_[tight[-reach:], tight, tight[:reach]], np.ones(2 * reach + 1), "valid") > 0
    if wide.all():
        return c, half
    c, half = c.copy(), half.copy()
    first = np.flatnonzero(wide & ~np.roll(wide, 1))

    def aside(q, line, weight):
        k = np.clip(cKDTree(line).query(q)[1], 1, len(line) - 2)
        t = line[k + 1] - line[k - 1]
        t = t / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        return weight[k] * (t[:, 0] * (q - line[k])[:, 1] - t[:, 1] * (q - line[k])[:, 0])

    way = lambda q: np.unwrap(np.arctan2(*np.gradient(q, axis=0).T[::-1]))
    for a in first:
        i = np.arange(a, a + int(np.argmin(np.roll(wide, -a)))) % n
        m, at, was = len(i), c[i], half[i]
        side = built.heading(c)[1][i]
        turn = np.sign(bend[i].sum())
        far = np.arange(a - 20, a + m + 20) % n
        seen = [(road.even(np.asarray(q)[far], 0.25, False), w[far]) for q, w in zip((left, right_), sure)]
        seen = [(q, np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(w)), np.minimum(w, 1.0))) for q, w in seen]

        def cost(x):
            q, h = at + side * x[:m, None], x[m:]
            t = way(q)
            out = np.stack([np.sin(t), -np.cos(t)], 1) * h[:, None]
            k = np.gradient(t)
            both = (q - out, q + out)
            back = [30 * np.minimum(turn * np.diff(way(e))[15:-15], 0) for e in both]
            ends = [30 * v for v in (x[:3], x[m - 3 : m], (h - was)[:3], (h - was)[-3:])]
            return np.concatenate([aside(e, *s) for e, s in zip(both, seen)] + back + ends + [150 * np.diff(k), 20 * np.diff(h, 2), 50 * np.maximum(np.abs(k) * (h + ROOM) - 1, 0)])

        x = least_squares(cost, np.r_[np.zeros(m), was], max_nfev=60).x
        c[i], half[i] = at + side * x[:m, None], x[m:]
    return c, half


def build(c, right, l, r, sure, photo, drawn, say, hidden=None, least=0.0, dark=None):
    """`c`, `right`, `l`, `r`: the road as traced metre by metre; `sure`: how far to believe each edge; `photo`: (grid, colours) of one fine
    enough to show a white line, or None: then the traced edges themselves are what was seen. `drawn`: the edges a person drew ([[edge]] of the
    recipe), which count where no picture shows a line right beside them. `hidden`: where a
    bridge lies over the road and nothing seen is its edge; `dark`: where it runs in a tunnel, and its edges are those it was given. `least`: no road is narrower. Gives the middle line, the direction to the right, half the width, the curvature, and what was seen."""
    ends, start, old = [c - right * l[:, None], c + right * r[:, None]], c[0], c

    def look(c, right, half, turn):
        at, believed = [], []
        near = cKDTree(old).query(c)[1]
        for side, e, s in zip((-1, 1), ends, sure):
            v = road.reach_to(c, right, side, e)
            at.append(np.where(np.isfinite(v), v, half))
            believed.append(np.where(np.isfinite(v), s[near], 0))
        if photo:
            (l, sl), (r, sr) = built.lines(*photo, c, right, tuple(median_filter(v, 25, mode="wrap") for v in at), max(1.2, 2.2 - 0.3 * turn))
        else:
            (l, r), (sl, sr) = at, believed
        l, r, sl, sr, _ = road.apart(l, r, sl, sr, least)
        if hidden is not None:
            sl, sr = (np.where(hidden[near], 0.0, s) for s in (sl, sr))
        if dark is not None and dark.any():
            l, r = (np.where(dark[near], v, w) for v, w in zip(at, (l, r)))
            sl, sr = (np.where(dark[near], HAND, s) for s in (sl, sr))
        if drawn:
            # A line in the picture right beside it is nearer to the truth than the hand was.
            hl, hr, dl, dr = road.by_hand(c, right, l, r, drawn)
            dl, dr = (on & ((s < 0.4) | (np.abs(h - v) > 0.3)) for on, s, h, v in ((dl, sl, hl, l), (dr, sr, hr, r)))
            l, r, sl, sr = np.where(dl, hl, l), np.where(dr, hr, r), np.where(dl, HAND, sl), np.where(dr, HAND, sr)
        return l, sl, r, sr

    if photo:
        # A road without painted edges, or a blurred picture: nothing in it would hold the road in its place.
        _, sl, _, sr = look(c, right, np.maximum((l + r) / 2, least / 2), 0)
        if (share := np.mean(np.r_[sl, sr] > 0.4)) < SHOWN:
            say(f"  the photo shows a line at only {100 * share:.0f} % of the edges: the edges as they were traced count instead")
            photo = None
    c, half, bend, (l, sl, r, sr) = fit(c, np.maximum((l + r) / 2, least / 2), look, least=least / 2)
    seen = built.heading(c)[1]
    now = hairpins(c, half, bend, c - seen * l[:, None], c + seen * r[:, None], (sl, sr))
    if now[0] is not c:
        old, (c, half) = c, now
        t, side = built.heading(c)
        a = np.arctan2(t[:, 1], t[:, 0])
        bend = np.angle(np.exp(1j * (np.roll(a, -1) - np.roll(a, 1)))) / np.hypot(*(np.roll(c, -1, 0) - np.roll(c, 1, 0)).T)
        # What was seen, measured from where the middle lies now.
        l, r = (np.where(np.isfinite(v := road.reach_to(c, side, sign, old + sign * seen * q[:, None])), v, half) for sign, q in ((-1, l), (1, r)))
    i = int(np.hypot(*(c - start).T).argmin())
    c, half, bend, l, sl, r, sr = (np.roll(v, -i, 0) for v in (c, half, bend, l, sl, r, sr))
    sl, sr = np.minimum(sl, 1), np.minimum(sr, 1)
    ok = np.r_[sl, sr] > 0.4
    off = np.abs(np.r_[l - half, r - half])[ok] if ok.any() else np.zeros(1)
    say(f"  drawn anew out of straights and even bends: {'the photo shows' if photo else 'sure are'} {100 * ok.mean():.0f} % of the edges, the road lies {100 * np.median(off):.0f} cm beside them in the middle, "
        f"95 % within {100 * np.percentile(off, 95):.0f} cm, most {100 * off.max():.0f} cm")
    return c, built.heading(c)[1], half, bend, (l, sl, r, sr)
