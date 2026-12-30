"""A Norway spruce of a planted forest: dark, narrow, tier over tier of boughs that hang at their sides."""
import math
import random

import numpy as np

SIZE = (7.8, 7.8, 24.7)
FROM = "planted spruces of 60 to 80 years stand 22 to 28 m high; the crown is about a third as wide as the tree is high"
MOST = (4000, 400)
NEAR = 8
LIKE = "tree_spruce"
HIGH = 24.0


def picture():
    """Two boughs from above, one over the other: the axis goes to the right, twigs on both sides with needles. Our own drawing."""
    rng, h, w = np.random.default_rng(5), 256, 768
    cover, colour = np.zeros((2 * h, w)), np.zeros((2 * h, w, 3))
    dark, light = np.array((0.15, 0.2, 0.09)), np.array((0.4, 0.46, 0.2))

    def line(half, a, b, wide, tone):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 1.6) + 2
        for t in np.linspace(0, 1, n):
            x, y, r = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, wide * (1 - 0.6 * t)
            i, j = int(y), int(x)
            for q in range(i - 1, i + 2):
                for p in range(j - 1, j + 2):
                    if 2 <= q < h - 2 and 0 <= p < w - 1 and math.hypot(q + 0.5 - y, p + 0.5 - x) < r:
                        cover[half * h + q, p], colour[half * h + q, p] = 1, tone

    for half in (0, 1):
        for x in np.arange(6, w - 14, 5.6):
            t = x / w
            reach = h * 0.47 * min(1, 0.55 + 1.3 * t) * (1 - t) ** 0.55 * rng.uniform(0.35, 1.0)
            for side in (1, -1):
                a = math.radians(rng.uniform(48, 66))
                end = (min(x + reach * math.cos(a) * 0.9, w - 4), h / 2 + side * reach * math.sin(a) * 1.08)
                tone = dark + (light - dark) * rng.uniform(0.05, 0.6)
                line(half, (x, h / 2), end, 1.5, tone * 0.7)
                for s in np.arange(0.08, 1.0, 0.05):
                    c = (x + (end[0] - x) * s, h / 2 + (end[1] - h / 2) * s)
                    for k in (1, -1):
                        e = a * side + k * math.radians(rng.uniform(32, 60))
                        long = rng.uniform(7, 13) * (1.15 - 0.5 * s)
                        line(half, c, (c[0] + long * math.cos(e), c[1] + long * math.sin(e)), 1.25, tone * rng.uniform(0.8, 1.2) * (0.8 + 0.35 * s))
        line(half, (0, h / 2), (w - 16, h / 2), 3.0, np.array((0.2, 0.17, 0.12)))
    colour[cover == 0] = colour[cover > 0].mean(0)
    return np.dstack([np.round(np.clip(colour, 0, 1) * 31) / 31, cover])


def make(b):
    b.leaves("foliage_spruce", picture())
    b.from_kit("bark tinted")
    lot = random.Random(11)
    b.tube([(0, 0, -0.3), (0, 0, 0.5), (0.04, 0, 7), (0, 0.04, 15), (0, 0, 23)] if b.best else [(0, 0, -0.3), (0, 0, 21)], "bark tinted", 0.27, 12 if b.best else 5, taper=0.025)
    many = 236 if b.best else 78
    for k in range(many):
        # Bough after bough up a screw, closer together towards the top, none at the height of its neighbour.
        t = ((k + 0.5) / many) ** 1.1
        z = 2.7 + (HIGH - 3.3) * t + lot.uniform(-0.35, 0.35)
        a = k * 2.39996 + lot.uniform(-0.3, 0.3)
        r = (3.3 * (1 - t) ** 0.78 * min(1.0, 0.8 + 1.8 * t) + 0.42) * lot.choice((0.62, 0.8, 0.9, 1.0, 1.12))
        w = r * (0.36 if b.best else 0.56) + 0.2
        fall = 0.45 * (1 - t) + 0.1  # low boughs hang, high ones reach out
        out, side = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        put = lambda d, s, h: (out[0] * d + side[0] * s, out[1] * d + side[1] * s, h)
        # A soft roof: its ridge the bough, its two sides the hanging twigs. The tip lifts again.
        ridge = [(0.0, z + 0.1 * r), (0.36 * r, z - fall * r * 0.2), (0.72 * r, z - fall * r * 0.75), (r, z - fall * r * 0.7)] if b.best else [(0.0, z + 0.12 * r), (r, z - fall * r * 0.75)]
        low, n, hang = 0.5 * lot.randrange(2), len(ridge), w * lot.uniform(0.45, 1.0)
        shade = lot.uniform(0.0, 0.14)
        for s in (1, -1):
            edge = [put(d, s * w * (0.8 if i else 0.95), h - hang * (1.0 if i < n - 1 else 0.6)) for i, (d, h) in enumerate(ridge)]
            mid, u = [put(d, 0, h) for d, h in ridge], [d / r for d, _ in ridge]
            # The light lies on the tree as on one soft body: every bough looks out and up, whatever its own slope.
            look = lambda f, v: (out[0] * f + side[0] * s * v, out[1] * f + side[1] * s * v, 0.75)
            n_mid, n_edge = [look(0.5 + 0.5 * q, 0.0) for q in u], [look(0.6 + 0.4 * q, 0.45) for q in u]
            d_mid, d_edge = [shade + 0.5 * (1 - q) for q in u], [shade + 0.1 + 0.42 * (1 - q) for q in u]
            pick = lambda x, y: (x, y) if s < 0 else (y, x)
            v = (0.25, 0.01) if s < 0 else (0.49, 0.25)
            b.sheet(pick(mid, edge), "foliage_spruce", uv=[[(q, low + v[0]) for q in u], [(q, low + v[1]) for q in u]], normals=pick(n_mid, n_edge), dark=pick(d_mid, d_edge))
    # Dark twigs near the trunk, so that no sky shows through the tree.
    for k in range(70 if b.best else 14):
        t = (k + 0.5) / (70 if b.best else 14)
        z, a = 3.0 + (HIGH - 5.5) * t, k * 2.39996
        r = 2.1 * (1 - t) ** 0.8 + 0.25
        x, y, h = math.cos(a), math.sin(a), 1.5 * (1 - 0.55 * t)
        p = [(-y * r + x * 0.3, x * r + y * 0.3, z - h * 0.7), (y * r + x * 0.3, -x * r + y * 0.3, z - h * 0.7), (y * r * 0.8 + x * 0.1, -x * r * 0.8 + y * 0.1, z + h * 0.6), (-y * r * 0.8 + x * 0.1, x * r * 0.8 + y * 0.1, z + h * 0.6)]
        b.quad(*p[::-1], mat="foliage_spruce", uv=[(0.05, 0.03), (0.9, 0.03), (0.9, 0.47), (0.05, 0.47)], normals=[(x, y, 0.6)] * 4, dark=[0.6] * 4)
    # The leader.
    for a in (0.3, 1.87):
        x, y = 0.42 * math.cos(a), 0.42 * math.sin(a)
        b.quad((x, y, HIGH - 1.9), (x * 0.1, y * 0.1, HIGH + 0.4), (-x * 0.1, -y * 0.1, HIGH + 0.4), (-x, -y, HIGH - 1.9), mat="foliage_spruce", uv=[(0.35, 0.04), (0.98, 0.2), (0.98, 0.3), (0.35, 0.46)], normals=[(0.1, 0.1, 1)] * 4)
