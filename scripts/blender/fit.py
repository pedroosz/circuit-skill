"""Few control points for a closed line: many in bends, few on straights, so that a Catmull-Rom spline through them
(as Blender draws it) stays on the line. Numpy only."""
import numpy as np

def catmull(P, per=24):
    """Closed, uniform Catmull-Rom through P (n, k)."""
    a, b, c, d = np.roll(P, 1, 0), P, np.roll(P, -1, 0), np.roll(P, -2, 0)
    t = (np.arange(per) / per)[None, :, None]
    a, b, c, d = (v[:, None, :] for v in (a, b, c, d))
    return .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)

def choose(C, hard=(), most=32, least=5, flat=.04, high=.02, ratio=2.2):
    """Numbers of the samples of C (1 m apart, closed) that become control points. `hard`: numbers that must be there."""
    n = len(C)
    keep = np.zeros(n, bool); keep[0] = True
    keep[np.asarray(sorted(hard), int) % n] = True
    def spread():
        # No span more than `ratio` times its neighbours, or the spline swings.
        while True:
            i = np.flatnonzero(keep); gap = np.diff(np.r_[i, i[0] + n]).astype(float)
            limit = np.minimum(np.minimum(np.roll(gap, 1), np.roll(gap, -1)) * ratio + 2, most)
            wide = np.flatnonzero(gap > limit)
            if not len(wide): return
            for k in wide: keep[(i[k] + int(gap[k]) // 2) % n] = True
    spread()
    for _ in range(60):
        i = np.flatnonzero(keep); gap = np.diff(np.r_[i, i[0] + n])
        q = catmull(C[i]).reshape(len(i), -1, 3)
        bad = []
        for k in range(len(i)):
            ids = np.arange(i[k] - 1, i[k] + gap[k] + 2) % n
            a, b = C[ids[:-1]], C[ids[1:]]
            p = q[k][:, None, :]; ab = (b - a)[None]
            u = np.clip(((p - a[None])[..., :2] * ab[..., :2]).sum(-1) / np.maximum((ab[..., :2] ** 2).sum(-1), 1e-9), 0, 1)
            near = a[None] + ab * u[..., None]
            d = np.linalg.norm((p - near)[..., :2], axis=-1); j = d.argmin(1); r = np.arange(len(d))
            if (d[r, j].max() > flat or np.abs((p[:, 0] - near[r, j])[:, 2]).max() > high) and gap[k] >= 2 * least: bad.append(k)
        if not bad: break
        for k in bad: keep[(i[k] + gap[k] // 2) % n] = True
        spread()
    return np.flatnonzero(keep)
