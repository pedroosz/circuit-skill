"""A tall broad tree of the forest, as beech, maple or lime: a grey trunk, a high crown out of several round heaps of leaves."""
import math
import random

import numpy as np

SIZE = (13.8, 13.8, 22.7)
FROM = "beeches at the edge of a forest are 20 to 28 m high, the crown begins at a quarter and is about 13 m wide"
MOST = (4000, 400)
NEAR = 8
LIKE = "tree_beech"


def picture():
    """Four ragged bunches of small leaves. Our own drawing."""
    rng, n = np.random.default_rng(8), 512
    cover, colour = np.zeros((2 * n, 2 * n)), np.zeros((2 * n, 2 * n, 3))
    yy, xx = np.mgrid[0:27, 0:27] - 13.0
    for q in range(4):
        oy, ox = n * (q // 2), n * (q % 2)
        knots = [(rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.07, 0.17)) for _ in range(14)]
        for i in range(2300):
            kx, ky, r = knots[i % 14]
            a, d = rng.uniform(0, 2 * math.pi), r * abs(rng.normal(0, 0.85))
            x, y = (kx + d * math.cos(a)) * n, (ky + d * math.sin(a) * 0.85) * n
            if not (14 < x < n - 14 and 14 < y < n - 14):
                continue
            t, s = rng.uniform(0, math.pi), rng.uniform(7.0, 12.0)
            u, v = xx * math.cos(t) + yy * math.sin(t), -xx * math.sin(t) + yy * math.cos(t)
            leaf = (u / s) ** 2 + (v / (s * 0.56 * (1 - 0.25 * u / s))) ** 2 < 1
            rib = np.where(np.abs(v) < 0.55, 1.18, 0.94 + 0.12 * (v > 0))[..., None]
            # Later leaves lie on top: they are lighter.
            light = 0.38 + 0.6 * i / 2300 + rng.uniform(-0.16, 0.16)
            tone = np.array((0.42, 0.52, 0.17)) * max(light, 0.2) + np.array((0.03, 0.02, 0.0)) * rng.uniform(0, 1)
            j, k = oy + int(y) - 13, ox + int(x) - 13
            cover[j : j + 27, k : k + 27][leaf] = 1
            colour[j : j + 27, k : k + 27][leaf] = (tone * rib)[leaf]
    colour[cover == 0] = colour[cover > 0].mean(0) * 0.8
    return np.dstack([np.round(np.clip(colour, 0, 1) * 31) / 31, cover])


def make(b):
    b.leaves("foliage_beech", picture())
    b.from_kit("bark tinted")
    lot = random.Random(4)
    # Heaps of leaves on the main branches: middle, radius, half its height.
    heaps = [(0.0, 0.2, 18.4, 3.0, 3.3), (2.5, 1.0, 15.6, 3.0, 3.1), (-2.5, 1.5, 15.2, 3.1, 3.2), (0.4, -2.7, 15.4, 3.0, 3.2), (-0.6, 3.1, 11.8, 2.8, 2.7), (3.3, -1.4, 11.0, 2.7, 2.6), (-3.2, -1.6, 10.8, 2.8, 2.7),
             (0.6, 0.4, 11.7, 3.4, 3.2), (2.9, 2.6, 8.8, 2.2, 1.9), (-1.6, -3.3, 8.0, 2.1, 1.8), (-3.0, 2.2, 8.4, 1.9, 1.6)]
    b.tube([(0, 0, -0.3), (0, 0, 0.15), (0.03, 0, 1.2), (0.1, 0.05, 5.5), (0.05, 0.1, 11), (0, 0.2, 17)] if b.best else [(0, 0, -0.3), (0, 0, 13)], "bark tinted", 0.4, 12 if b.best else 6, taper=0.06)
    if b.best:
        for x, y, z, r, _ in heaps[1:]:
            if math.hypot(x, y) > 1:
                b.tube([(0.05, 0.05, z - 4.6), (x * 0.3, y * 0.3, z - 3.0), (x * 0.62, y * 0.62, z - 1.6), (x * 0.95, y * 0.95, z + 0.4)], "bark tinted", 0.13, 8, taper=0.02)
    middle, whole = np.array((0.0, 0.2, 13.0)), sum(r * r for *_, r, _ in heaps)
    cards = 1230 if b.best else 175
    for x, y, z, r, tall in heaps:
        n, ball = round(cards * r * r / whole), np.array((x, y, z))
        for k in range(n):
            # Over and through the ball, more of them outside; the cards lie on it like scales, not quite.
            h = 1 - 1.8 * (k + 0.5) / n
            a, c = k * 2.39996 + lot.uniform(-0.3, 0.3), math.sqrt(max(0.0, 1 - h * h))
            out = np.array((c * math.cos(a), c * math.sin(a), h))
            d = lot.choice((0.62, 0.8, 0.92, 1.0, 1.08))
            p = ball + out * (r * d, r * d, tall * d)
            tilt = out + np.array([lot.uniform(-0.6, 0.6) for _ in range(3)]) + (0, 0, 0.2)
            tilt /= np.linalg.norm(tilt)
            right = np.cross((0, 0, 1), tilt)
            right = right / np.linalg.norm(right) if np.linalg.norm(right) > 0.1 else np.array((1.0, 0, 0))
            up, w = np.cross(tilt, right), lot.uniform(0, 2 * math.pi)
            right, up = right * math.cos(w) + up * math.sin(w), up * math.cos(w) - right * math.sin(w)
            s = (lot.uniform(0.85, 1.25) if b.best else lot.uniform(1.9, 2.5)) * (0.8 + 0.07 * r)
            q = lot.randrange(4)
            u, v = 0.5 * (q % 2), 0.5 * (q // 2)
            corners = [p + right * i * s + up * j * s * 0.92 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            # Soft light: a leaf looks away from the middle of its heap, and a little away from the middle of the tree. Deep inside and below it is dark.
            look = [(g - ball) / r + 0.35 * (g - middle) / 6 + (0, 0, 0.3) for g in corners]
            deep = min(0.6, max(0.0, 0.62 - 0.6 * d + 0.2 * max(0.0, -h) + (0.22 if np.linalg.norm((p - middle) / (5.6, 5.6, 9.0)) < 0.62 else 0)) + lot.uniform(0, 0.1))
            b.quad(*(tuple(g) for g in corners), mat="foliage_beech", uv=[(u + 0.01, v + 0.01), (u + 0.49, v + 0.01), (u + 0.49, v + 0.49), (u + 0.01, v + 0.49)], normals=look, dark=[deep] * 4)
