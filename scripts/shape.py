"""Does a line cross itself?"""

import numpy as np
from scipy.spatial import cKDTree


def crosses(line, closed=True):
    """Does a line cross itself? Then where."""
    a = np.asarray(line, float)
    b = np.roll(a, -1, 0) if closed else a[1:]
    a = a if closed else a[:-1]
    n = len(a)
    d = b - a
    for i in range(n - 2):
        j = np.arange(i + 2, n if i or not closed else n - 1)
        if not len(j):
            continue
        w = a[j] - a[i]
        k = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * d[j, 1] - w[:, 1] * d[j, 0]) / k
            u = (w[:, 0] * d[i, 1] - w[:, 1] * d[i, 0]) / k
        hit = (k != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1)
        if hit.any():
            return (a[i] + d[i] * t[hit][0]).round(1).tolist()
    return None


def meets(c):
    """The two places (numbers) where a closed line of points a metre apart comes back to itself, or None."""
    for i, k in cKDTree(c).query_pairs(1.5):
        if min((k - i) % len(c), (i - k) % len(c)) > 40:
            return min(i, k), max(i, k)
    return None


def dense(line, step):
    """A line with a point every `step` metres or closer, its corners kept."""
    q = np.asarray(line, float)
    parts = [np.linspace(a, b, max(1, int(np.ceil(np.hypot(*(b - a)) / step))), endpoint=False) for a, b in zip(q[:-1], q[1:])]
    return np.concatenate([*parts, q[-1:]]) if parts else q
