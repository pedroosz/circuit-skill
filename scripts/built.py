"""The road as somebody builds it: straights that are straight, bends whose curvature grows and falls evenly, one steady width for each
stretch. What the picture shows metre by metre (a white line, half hidden by a tree, a way in, a repair) only says where that road lies.

The middle line is a row of pieces along which the curvature changes evenly (straight, arc, and the clothoid between them); as few of them
as the painted edges allow. The width is steady between places where it really changes, and changes there evenly over a long way."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as soft
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from road import even

STRAIGHT = 1 / 2500  # flatter than that over a long way is a straight
NEAR = 12.0  # metres: a change of curvature takes at least so long


def heading(c, closed=True):
    """Direction to the driver's right at every point of a line, closed or with two ends."""
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0) if closed else np.gradient(c, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return t, np.stack([t[:, 1], -t[:, 0]], 1)


def lines(grid, rgb, c, right, half, reach):
    """Where the road ends on both sides, metres from the middle, and how far each place is to be believed (0 to 1): the outer rim of the
    white line, or the foot of the kerb, seen as asphalt on the inside and something much brighter right behind it. `half`: about how far
    from the middle to look, one row for both sides or a pair, left and right."""
    step = 0.1
    look = rgb.mean(2)
    out = []
    for side, half in zip((-1, 1), half if isinstance(half, tuple) else (half, half)):
        e = np.arange(-reach - 1.6, reach + 1.2, step)
        xy = c[:, None] + side * right[:, None] * (half[:, None] + e)[..., None]
        v = grid.at(look, xy)
        v = soft(v, 1.2, axis=0, mode="wrap")
        colour = np.stack([grid.at(rgb[..., k], xy) for k in (0, 1, 2)], 2)
        warm = soft(np.abs(colour[..., 0] - colour[..., 2]), 1.2, axis=0, mode="wrap")
        k0, k1 = round(1.5 / step), len(e) - round(1.0 / step)
        inner = np.stack([v[:, k - 14 : k - 3].mean(1) for k in range(k0, k1)], 1)
        rough = np.stack([v[:, k - 14 : k - 3].std(1) for k in range(k0, k1)], 1)
        tint = np.stack([warm[:, k - 14 : k - 3].mean(1) for k in range(k0, k1)], 1)
        ahead = np.stack([v[:, k : k + 6].max(1) for k in range(k0, k1)], 1)
        here = v[:, k0:k1]
        base = median_filter(np.median(v[:, : k0], 1), 81, mode="wrap")[:, None]
        climb = ahead - inner
        half_way = np.abs(here - (inner + ahead) / 2)
        off = e[k0:k1]
        # The inside must be asphalt: as bright as the road near by, calm, grey.
        bad = np.abs(inner - base) / 18 + np.maximum(rough - 5, 0) / 8 + np.maximum(tint - 30, 0) / 25
        cost = half_way / np.maximum(climb, 8) - np.clip(climb / 45, 0, 1.6) + bad + 0.25 * np.abs(off) / reach
        # The best row of places round the lap; a jump costs.
        n, m = cost.shape
        turn = 7.0 * np.minimum(np.abs(off[:, None] - off[None]), 0.5)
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
        i = np.arange(n)
        sure = np.clip((climb[i, way] - 14) / 25, 0, 1) * np.clip(1.4 - bad[i, way], 0, 1)
        # What jumps about is a tree.
        at = off[way]
        calm = np.abs(at - median_filter(at, 15, mode="wrap")) < 0.25
        # From the foot of the line's brightness to its outer rim. The coarser the picture, the further in the brightness begins: a third
        # of a point, as a laser over the same road showed (0.6 m: 20 cm).
        out.append((half + at + 0.12 + grid.sharp / 3, sure * calm))
    return out


def run(x0, y0, a0, at, k, long):
    """The closed line that begins at x0, y0 in direction a0 and has the curvature `k` (left is +) at the parts `at` of its length, evenly
    between them: points a metre apart or nearly, their direction, their curvature."""
    n = int(round(long))
    h = long / n
    s = np.arange(2 * n + 1) / (2 * n)
    bend = np.interp(s, at, k, period=1.0)
    # The turn from knot to knot is known exactly.
    gap = np.diff(np.r_[at, at[0] + 1])
    turned = np.r_[0, np.cumsum(gap * (k + np.roll(k, -1)) / 2)]
    j = np.searchsorted(at, s, side="right") - 1
    d = np.where(j < 0, s + 1 - at[-1], s - at[j])
    t = turned[j] + d * k[j] + d**2 * (np.roll(k, -1) - k)[j] / (2 * gap[j]) + np.where(j < 0, turned[-2] - turned[j] - turned[-1], 0)
    a = a0 + long * (t - t[0])
    f = lambda v: np.r_[0, np.cumsum(h / 6 * (v[:-2:2] + 4 * v[1:-1:2] + v[2::2]))]
    return np.stack([f(np.cos(a)) + x0, f(np.sin(a)) + y0], 1), a[::2], bend[::2]


def turns(at, k, n):
    """How much more the line has turned at every of n + 1 places, for the whole lap as 1, when a knot's curvature or its place grows by one."""
    s = (np.arange(n + 1) / n)[:, None]
    a, b = (at - np.roll(at, 1)) % 1.0, (np.roll(at, -1) - at) % 1.0
    first = at - a
    laps = np.floor(s - first)
    d = s - first - laps
    u, v = np.clip(d / a, 0, 1), np.clip((d - a) / b, 0, 1)
    in_a, in_b = a * u**2 / 2, b * (v - v**2 / 2)
    up, down = (k - np.roll(k, 1)) / a, (np.roll(k, -1) - k) / b
    bent, moved = in_a + in_b + laps * (a + b) / 2, -(up * in_a + down * in_b) - laps * (up * a + down * b) / 2
    return bent - bent[0], moved - moved[0]


class Line:
    """A closed line of few pieces, fitted to points seen left and right of it."""

    def __init__(self, x0, y0, a0, at, k, long):
        self.x0, self.y0, self.a0, self.at, self.k, self.long = x0, y0, a0, np.asarray(at, float), np.asarray(k, float), long
        self.flat = np.zeros(len(self.at), bool)  # knots that are held at no curvature: the ends of a straight

    @classmethod
    def along(cls, c, every):
        """A first line with a knot every so many metres."""
        c = even(np.stack([soft(even(c)[:, k], 8, mode="wrap") for k in (0, 1)], 1))
        t, _ = heading(c)
        a = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
        turn = np.round((a[-1] - a[0]) / (2 * np.pi)) * 2 * np.pi
        bend = soft((np.roll(a, -1) - np.roll(a, 1) + np.r_[turn, np.zeros(len(a) - 2), turn]) / 2, 5, mode="wrap")
        m = round(len(c) / every)
        at = np.arange(m) / m
        long = np.hypot(*(np.roll(c, -1, 0) - c).T).sum()
        return cls(c[0, 0], c[0, 1], a[0], at, np.interp(at * len(c), np.arange(len(c)), bend, period=len(c)), long)

    def points(self):
        return run(self.x0, self.y0, self.a0, self.at, self.k, self.long)

    def frame(self):
        """Points without the last, which is the first again, and the direction to the right."""
        p, a, bend = self.points()
        return p[:-1], np.stack([np.sin(a[:-1]), -np.cos(a[:-1])], 1), bend[:-1]

    def system(self, seen, scale, stiff):
        """The normal equations for a small change of (x0, y0, a0, length, curvatures, places of the knots)."""
        p, a, bend = self.points()
        n, m = len(p) - 1, len(self.at)
        h = self.long / n
        # A knot moved along the road changes the curvature on both sides of it.
        da = self.long * np.concatenate(turns(self.at, self.k, n), 1)
        cos, sin = np.cos(a)[:, None], np.sin(a)[:, None]
        add = lambda v: np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(h / 2 * (v[:-1] + v[1:]), 0)])
        dx, dy = add(-sin * da), add(cos * da)
        one, nil = np.ones((n + 1, 1)), np.zeros((n + 1, 1))
        part = (np.arange(n + 1) / n)[:, None]
        dx = np.concatenate([one, nil, -(p[:, 1:] - self.y0), part * cos, dx], 1)
        dy = np.concatenate([nil, one, p[:, :1] - self.x0, part * sin, dy], 1)
        dth = np.concatenate([nil, nil, one, nil, da], 1)
        # longer: every piece longer, the same curvature: the angle grows too
        dth[:, 3] = (a - self.a0) / self.long
        dx[:, 3:4], dy[:, 3:4] = part * cos * 0 + (p[:, :1] - self.x0) / self.long + add(-sin * dth[:, 3:4]), (p[:, 1:] - self.y0) / self.long + add(cos * dth[:, 3:4])
        right = np.stack([sin[:, 0], -cos[:, 0]], 1)
        big = np.zeros((dx.shape[1],) * 2)
        rhs = np.zeros(dx.shape[1])
        cost = 0.0
        if isinstance(seen, np.ndarray):
            # A first guess that runs along the same way: point for point at the same part of the lap.
            q = np.stack([np.interp(np.arange(n) / n, np.arange(len(seen)) / len(seen), seen[:, k], period=1.0) for k in (0, 1)], 1)
            for j, k in ((dx[:-1], 0), (dy[:-1], 1)):
                r = q[:, k] - p[:-1, k]
                big += j.T @ j
                rhs += j.T @ r
                cost += (r**2).sum()
            seen = []
        tree = cKDTree(p[:-1]) if len(seen) else None
        for q, off, w in seen:
            i = tree.query(q)[1]
            # `off`: how far to the right of the middle this point should lie.
            r = ((q - p[i]) * right[i]).sum(1) - off
            soft_w = w / (1 + (r / scale) ** 2) ** 2
            j = right[i, :1] * dx[i] + right[i, 1:] * dy[i]
            big += (j * soft_w[:, None]).T @ j
            rhs += j.T @ (soft_w * r)
            cost += (w * scale**2 * (1 - 1 / (1 + (r / scale) ** 2))).sum()
        # It closes, and in one direction.
        shut = np.stack([dx[-1] - dx[0], dy[-1] - dy[0], 1e3 * (dth[-1] - dth[0])])
        # Many knots: no more change of slope between them than the points ask for.
        if stiff:
            k2 = np.zeros((m, dx.shape[1]))
            i = np.arange(m)
            k2[i, 4 + (i - 1) % m], k2[i, 4 + i], k2[i, 4 + (i + 1) % m] = 1, -2, 1
            r = -(k2[:, 4 : 4 + m] @ self.k)
            big += stiff * k2.T @ k2
            rhs += stiff * k2.T @ r
        return big, rhs, shut

    def open_by(self):
        """How far the line is from closing: east, north, and the turn (1000 times)."""
        p, a, _ = self.points()
        turn = np.round((a[-1] - self.a0) / (2 * np.pi)) * 2 * np.pi
        return np.r_[p[0] - p[-1], 1e3 * (self.a0 + turn - a[-1])]

    def merit(self, seen, scale, stiff):
        """How badly the line lies: a step that makes this bigger was too long."""
        p, a, _ = self.points()
        cost = stiff * ((np.roll(self.k, 1) - 2 * self.k + np.roll(self.k, -1)) ** 2).sum()
        if isinstance(seen, np.ndarray):
            n = len(p) - 1
            q = np.stack([np.interp(np.arange(n) / n, np.arange(len(seen)) / len(seen), seen[:, k], period=1.0) for k in (0, 1)], 1)
            return cost + ((q - p[:-1]) ** 2).sum()
        tree = cKDTree(p[:-1])
        for q, off, w in seen:
            i = tree.query(q)[1]
            r = (q[:, 0] - p[i, 0]) * np.sin(a[i]) - (q[:, 1] - p[i, 1]) * np.cos(a[i]) - off
            cost += (w * scale**2 * (1 - 1 / (1 + (r / scale) ** 2))).sum()
        return cost

    def bend(self, n):
        """The curvature at n even places."""
        return np.interp(np.arange(n) / n, self.at, self.k, period=1.0)

    def state(self):
        return np.r_[self.x0, self.y0, self.a0, self.long, self.k, self.at]

    def put(self, v):
        m = len(self.k)
        self.x0, self.y0, self.a0, self.long = v[:4]
        self.k, self.at = v[4 : 4 + m].copy(), v[4 + m :].copy()

    def fit(self, seen, scale, stiff=0.0, rounds=12, slide=None, near=NEAR):
        """Moves the line onto the points and keeps it closed; `slide`: metres a knot may be moved in one round, None: they stay; `near`:
        so many metres apart two knots stay at least."""
        m = len(self.at)
        now = self.merit(seen, scale, stiff) if np.abs(self.open_by()).max() < 0.5 else np.inf
        tame, idle = 1.0, 0
        for _ in range(rounds):
            big, rhs, shut = self.system(seen, scale, stiff)
            old, gap0 = self.state(), self.open_by()
            for _ in range(8 if slide is not None else 1):
                whole = big + np.diag(np.r_[np.full(4, 1e-6), np.full(m, 1e-2), np.full(m, tame * 0.03 * self.long**2)])
                x, up, tie, used = self.step(whole, rhs, shut, gap0, slide, near)
                if abs(x[3]) > 0.05 * self.long:
                    x *= 0.05 * self.long / abs(x[3])
                for part in (1.0,) if slide is not None else (1.0, 0.5, 0.25, 0.1, 0.03):
                    self.put(old + part * x)
                    for _ in range(6):
                        gap = self.open_by()
                        if np.abs(gap).max() < 1e-4:
                            break
                        v = self.state()
                        v[used] += up[:, 1:] @ (tie @ gap)
                        self.put(v)
                    new = self.merit(seen, scale, stiff) if np.abs(self.open_by()).max() < 0.5 else np.inf
                    if good := new < now or (now == np.inf and np.abs(self.open_by()).max() < 0.7 * np.abs(gap0).max()):
                        break
                    self.put(old)
                if good:
                    tame = max(tame / 4, 1e-3)
                    break
                tame *= 6
            if not good:
                break
            gain, now = now - new if now < np.inf else np.inf, new
            if (self.at < 0).any() or (self.at >= 1).any():
                self.at = self.at % 1.0
                o = np.argsort(self.at)
                self.at, self.k, self.flat = self.at[o], self.k[o], self.flat[o]
            idle = idle + 1 if gain < 3e-5 * now else 0
            if idle > 6:
                break
        return now

    def step(self, big, rhs, shut, gap, slide, near):
        """The best change that closes the line, those knots held that have come to the end of their room."""
        m = len(self.at)
        keep = np.r_[np.ones(4, bool), ~self.flat, np.full(m, slide is not None)]
        held = np.zeros(len(rhs))
        while True:
            used = keep.copy()
            up = np.linalg.solve(big[np.ix_(keep, keep)], np.concatenate([(rhs[keep] - big[np.ix_(keep, ~keep)] @ held[~keep])[:, None], shut[:, keep].T], 1))
            tie = np.linalg.pinv(shut[:, keep] @ up[:, 1:], rcond=1e-14)
            x = held.copy()
            x[keep] = up[:, 0] + up[:, 1:] @ (tie @ (gap - shut[:, keep] @ up[:, 0] - shut[:, ~keep] @ held[~keep]))
            if slide is None:
                return x, up, tie, used
            after, before = (np.roll(self.at, -1) - self.at) % 1.0, (self.at - np.roll(self.at, 1)) % 1.0
            hi = np.clip((after - near / self.long) / 2, 0, slide / self.long)
            lo = -np.clip((before - near / self.long) / 2, 0, slide / self.long)
            over = keep[4 + m :] & ((x[4 + m :] > hi * 1.001) | (x[4 + m :] < lo * 1.001))
            if not over.any():
                return x, up, tie, used
            held[4 + m :] = np.where(over, np.clip(x[4 + m :], lo, hi), held[4 + m :])
            keep[4 + m :] &= ~over

    @classmethod
    def of_bends(cls, dense, bends):
        """A line that is straight but for the named bends, begun from a line with many knots. A bend is [from, to] in metres: its curvature
        grows evenly, holds or changes evenly, and falls evenly. [from, over, to]: two such one after the other in the same direction,
        without a straight between them."""
        at, k, flat = [], [], []
        n, long = 20000, dense.long
        bend = np.interp(np.arange(n) / n, dense.at, dense.k, period=1.0)
        # Curvature must give the same turn.
        whole = lambda a, b: bend[np.arange(int(a / long * n), max(int(a / long * n) + 1, int(b / long * n))) % n].mean()
        for b in bends:
            a, z = b[0], b[-1]
            if at and a <= at[-1] + 0.5:
                a = at[-1]
            else:
                at.append(a), k.append(0.0), flat.append(True)
            cut = [a, *b[1:-1], z]
            ramp = min(0.25 * (z - a), 30.0)
            for i, (u, v) in enumerate(zip(cut[:-1], cut[1:])):
                u, v = u + (ramp if i == 0 else 6.0), v - (ramp if i == len(cut) - 2 else 6.0)
                if v < u + NEAR:
                    u, v = (u + v) / 2 - NEAR / 2, (u + v) / 2 + NEAR / 2
                at += [u, v]
                k += [whole(u, v)] * 2
                flat += [False, False]
            at.append(z), k.append(0.0), flat.append(True)
        out = cls(dense.x0, dense.y0, dense.a0, np.array(at) / long, k, long)
        out.flat = np.array(flat)
        # Each bend turns as much as the first line does from the middle of the straight before it to the middle of the one after.
        ends = np.nonzero(out.flat)[0]
        turned = np.r_[0, np.cumsum(bend)] * long / n
        met = lambda x: np.interp(x % long, np.arange(n + 1) * long / n, turned) + np.floor(x / long) * turned[-1]
        for i, j in zip(ends, np.roll(ends, -1)):
            inner = np.arange(i + 1, j if j > i else i + 1)
            if not len(inner):
                continue
            before = at[i] - (at[i - 1] if out.flat[i - 1] else at[i]) if i else at[0] + long - at[-1]
            after = (at[j + 1] if out.flat[j + 1] else at[j]) - at[j] if j + 1 < len(at) else at[0] + long - at[-1]
            want = met(at[j] + after / 2) - met(at[i] - before / 2)
            q = np.array(at[i : j + 1])
            have = (np.diff(q) * (out.k[i:j] + out.k[i + 1 : j + 1]) / 2).sum()
            out.k[inner] *= want / have
        return out

    def begin_at(self, p):
        """The same line, begun where it passes nearest to a point. Fitting lets the beginning slide along the road. Says by how much."""
        q, a, bend = self.points()
        i = int(np.hypot(*(q[:-1] - p).T).argmin())
        t = np.array([np.cos(a[i]), np.sin(a[i])])
        far = i * self.long / (len(q) - 1) + float((p - q[i]) @ t)
        part = far / self.long
        k = np.interp(part % 1.0, self.at, self.k, period=1.0)
        self.x0, self.y0 = q[i] + t * float((p - q[i]) @ t)
        self.a0 = a[i] + (k + bend[i]) / 2 * float((p - q[i]) @ t)
        self.at = (self.at - part) % 1.0
        o = np.argsort(self.at)
        self.at, self.k, self.flat = self.at[o], self.k[o], self.flat[o]
        return far if far < self.long / 2 else far - self.long

    def one_way(self):
        """Within a bend the road turns one way only, and a straight before it is straight up to it. Gives the knots that turned the other
        way, and those that hardly turn at all at the end of a bend that does."""
        ends = np.nonzero(self.flat)[0]
        wrong = np.zeros(len(self.at), bool)
        for i, j in zip(ends, np.roll(ends, -1)):
            k = np.arange(i + 1, j if j > i else j + len(self.at)) % len(self.at)
            if len(k) > 1:
                gap = (np.roll(self.at, -1) - np.roll(self.at, 1)) % 1.0
                wrong[k] = np.sign(self.k[k]) != np.sign((self.k[k] * gap[k]).sum())
                size = np.abs(self.k[k])
                for i in (k[0], k[-1]):
                    wrong[i] |= abs(self.k[i]) < min(1 / 700, 0.15 * size.max())
        return wrong


def steady(widths, n, long):
    """The width at every metre: [[from, to, width], ...] are steady, from one to the next it changes evenly."""
    s = np.arange(n) * long / n
    out = np.zeros(n)
    rows = sorted(widths)
    for (a, b, w), (c, _, v) in zip(rows, rows[1:] + [[rows[0][0] + long, 0, rows[0][2]]]):
        if not a < b <= c:
            raise SystemExit(f"built: the widths from {a} and from {c} m overlap")
        for turn in (0, long):
            t = np.clip((s + turn - b) / max(c - b, 1e-9), 0, 1)
            here = (s + turn >= a) & (s + turn < c)
            out[here] = (w + (v - w) * t * t * (3 - 2 * t))[here]
    return out


def calm(v, step, wave, order=4):
    """A closed row of values without the waves that are shorter than so many metres."""
    f = np.fft.rfftfreq(len(v), step)
    return np.fft.irfft(np.fft.rfft(v) / (1 + (f * wave) ** order), len(v))


def lean(k, n, most):
    """Bank in degrees at every metre where nothing measured it: the road leans into its bends, half of `most` at a radius of 100 m, more in
    the tight ones, and turns over evenly. + lifts the right edge."""
    k = np.interp(np.arange(n) / n, np.arange(len(k)) / len(k), k, period=1.0)
    return calm(most * k / (np.abs(k) + 0.01), 1.0, 50)


def bends_of(line):
    """Where a line with many knots bends, as a first list for the recipe: runs that turn one way by more than a degree or so."""
    n = int(line.long)
    k = np.interp(np.arange(n) / n, line.at, line.k, period=1.0)
    way = np.where(np.abs(k) < STRAIGHT, 0, np.sign(k)).astype(int)
    out, i = [], 0
    while i < n:
        j = i
        while j < n and way[j] == way[i]:
            j += 1
        if way[i] and abs(k[i:j].sum()) > 0.02 and j - i > 15:
            out.append([i, j])
        i = j
    return out


def build(grid, rgb, rough, half, say, about):
    """The road out of a first line `rough` (a closed row of points that begins at the start line) and a photo with painted edges:
    points a metre apart, the direction to the right, half the width, and how sure both edges are. `about` is what the recipe says."""
    dense = Line.along(rough, 10.0)
    dense.fit(rough, 1.0, stiff=200.0, rounds=4)
    dense.fit([(even(rough), 0.0, np.ones(len(even(rough))))], 1.5, stiff=200.0, rounds=6)
    again = lambda v, n: np.interp(np.arange(n) / n, np.arange(len(v)) / len(v), v, period=1.0)

    def look(line, half, reach):
        c, right, _ = line.frame()
        half = again(half, len(c))
        (l, sl), (r, sr) = lines(grid, rgb, c, right, half, reach)
        return c, right, half, l, sl, r, sr

    witnesses = lambda c, right, half, l, sl, r, sr: [(q[k::3], (side * half)[k::3], 3 * w[k::3]) for k, (q, side, w) in enumerate(((c - right * l[:, None], -1, sl), (c + right * r[:, None], 1, sr)))]
    for reach, scale in ((2.8, 1.0), (2.2, 0.8), (1.6, 0.6), (1.2, 0.5)):
        c, right, half, l, sl, r, sr = look(dense, half, reach)
        ok, i = (sl > 0.4) & (sr > 0.4), np.arange(len(c))
        wide = np.interp(i, i[ok], (l + r)[ok], period=len(c))
        half = soft(median_filter(wide, 31, mode="wrap"), 10, mode="wrap") / 2
        dense.fit(witnesses(c, right, half, l, sl, r, sr), scale, stiff=200.0, rounds=8)
    dense.begin_at(rough[0])
    say(f"  painted edges found on {100 * (sl > 0.4).mean():.0f} % of the left side and {100 * (sr > 0.4).mean():.0f} % of the right")
    bends = about.get("bends") or bends_of(dense)
    line = Line.of_bends(dense, bends)
    c = dense.frame()[0]
    line.fit(c, 1.0, rounds=6)
    middle = [(c[::3], 0.0, np.full(len(c[::3]), 3.0))]
    for scale in (4.0, 1.5, 0.6):
        line.fit(middle, scale, rounds=10)
        line.fit(middle, scale, rounds=200, slide=6)
    c, right, half, l, sl, r, sr = look(line, half, 1.6)
    if about.get("widths"):
        half = steady(about["widths"], len(c), line.long) / 2
    for scale in (1.0, 0.5, 0.35):
        seen = witnesses(c, right, half, l, sl, r, sr)
        line.fit(seen, scale, rounds=200, slide=4)
        while (wrong := line.one_way()).any():
            # It is straight there instead.
            was = line.frame()[0]
            line.k[wrong], line.flat[wrong] = 0.0, True
            line.fit(was, 1.0, rounds=6)
            line.fit(seen, scale, rounds=60, slide=4)
        c, right, half, l, sl, r, sr = look(line, half, 1.6)
        if about.get("widths"):
            half = steady(about["widths"], len(c), line.long) / 2
    line.begin_at(rough[0])
    c, right, half, l, sl, r, sr = look(line, half, 1.6)
    if about.get("widths"):
        half = steady(about["widths"], len(c), line.long) / 2
    was = dense.frame()[0]
    off = cKDTree(c).query(was)[0]
    for a, b in runs_of(off > 1.2):
        say(f"  {a} to {b} m: the road as built lies up to {off[a:b].max():.1f} m beside the one seen: is a bend missing in the recipe?")
    return line, c, right, half, (l, sl, r, sr)


def runs_of(on):
    """(first, one after the last) of every run of yes in a row."""
    e = np.diff(np.r_[0, on.astype(int), 0])
    return list(zip(np.nonzero(e == 1)[0].tolist(), np.nonzero(e == -1)[0].tolist()))


def stretches(line, half, seen):
    """The table of the finished design: [from, to, "straight" or "left" or "right", smallest radius, width at both ends, how far the
    picture's edges lie from the road's: the middle value and the largest]."""
    l, sl, r, sr = seen
    n = len(half)
    out = []
    ends = np.nonzero(line.flat)[0]
    # Straight on both sides: no end of anything.
    ends = ends[~(line.flat[ends - 1] & line.flat[(ends + 1) % len(line.flat)])]
    for i, j in zip(ends, np.roll(ends, -1)):
        a, b = line.at[i] * line.long, line.at[j] * line.long
        k = np.arange(int(a), int(b if b > a else b + line.long)) % n
        if not len(k):
            continue
        inner = np.arange(i + 1, j if j > i else j + len(line.at)) % len(line.at)
        tight = np.abs(line.k[inner]).max() if len(inner) else 0.0
        kind = "straight" if tight == 0 else "left" if line.k[inner][np.abs(line.k[inner]).argmax()] > 0 else "right"
        off = np.r_[np.abs(l - half)[k][sl[k] > 0.4], np.abs(r - half)[k][sr[k] > 0.4]]
        out.append([round(a, 1), round(b, 1), kind, round(1 / tight, 1) if tight else None, round(2 * half[k[0]], 2), round(2 * half[k[-1]], 2),
                    round(float(np.median(off)), 2) if len(off) else None, round(float(off.max()), 2) if len(off) else None])
    return out
