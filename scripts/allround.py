"""Pictures that look all round (360 degrees in one, twice as wide as high): set upright, turned to the compass, and cut into plain views.

A camera on a handlebar or a helmet hangs askew, and few files say how. Two things are found out of the pictures of one ride together:
where up is (the sky is bright and the ground is not), and which way the ride goes (from one picture to the next everything moves away
from there). Directions of a picture: right, up, front; front is its middle."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


def directions(w, h):
    lon, lat = np.meshgrid(((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, (0.5 - (np.arange(h) + 0.5) / h) * np.pi)
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def upright(up):
    """The shortest turn that brings `up` upright."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    v, c = np.cross(u, (0, 1, 0)), u[1]
    if c < -0.9999:
        return np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def up_of(im):
    """Where up is in this picture: the half of the sphere that is brighter than the other by most."""
    a = np.asarray(im.convert("RGB").resize((96, 48), Image.BOX), float) / 255
    d = directions(96, 48).reshape(-1, 3)
    size = np.sqrt(1 - d[:, 1] ** 2)
    light = np.clip(a[..., 2].ravel() * 1.4 - 0.3, 0, 1)
    tries = directions(48, 24).reshape(-1, 3)
    for wide in (None, 0.16, 0.05):
        if wide:
            tries = best + wide * np.stack(np.meshgrid(*[np.linspace(-1, 1, 7)] * 3), -1).reshape(-1, 3)
            tries /= np.linalg.norm(tries, axis=1)[:, None]
        high = d @ tries.T
        over, under = (high > 0.15) * size[:, None], (high < -0.05) * size[:, None]
        best = tries[np.argmax(light @ over / over.sum(0) - light @ under / under.sum(0))]
    return best


def common_up(ups):
    """Up for a whole ride: the middle of them, without those that were dazzled."""
    ups = np.array(ups)
    m = np.median(ups, 0)
    near = ups @ (m / np.linalg.norm(m)) > np.cos(np.radians(25))
    m = ups[near].mean(0) if near.any() else m
    return m / np.linalg.norm(m)


def view(im, turn, toward, wide=90.0, size=(640, 480), lift=0.0):
    """A plain view: `toward` degrees to the right of the upright picture's middle, `wide` degrees from side to side, `lift` degrees up."""
    a = np.asarray(im.convert("RGB"), np.float32)
    f = size[0] / 2 / np.tan(np.radians(wide) / 2)
    x, y = np.meshgrid(np.arange(size[0]) - size[0] / 2 + 0.5, size[1] / 2 - 0.5 - np.arange(size[1]))
    e, t = np.radians(lift), np.radians(toward)
    up, ahead = y * np.cos(e) + f * np.sin(e), f * np.cos(e) - y * np.sin(e)
    d = np.stack([x * np.cos(t) + ahead * np.sin(t), up, ahead * np.cos(t) - x * np.sin(t)], -1) @ turn
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    h, w = a.shape[:2]
    col = (np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5) * w - 0.5
    row = (0.5 - np.arcsin(np.clip(d[..., 1], -1, 1)) / np.pi) * h - 0.5
    a = np.concatenate([a, a[:, :2]], 1)
    out = np.stack([map_coordinates(a[..., k], [np.clip(row, 0, h - 1), col % w], order=1, mode="nearest") for k in range(3)], -1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def runs_together(im, wide):
    """Where the edges of a road run together in a plain view along it: degrees to the right of its middle, and what share of all straight lines goes there; None where there are too few. It is the way the road goes, whatever the camera's compass says."""
    import cv2

    grey = np.asarray(im.convert("L"))
    h, w = grey.shape
    line = cv2.createLineSegmentDetector().detect(grey)[0]
    line = np.zeros((0, 4)) if line is None else line.reshape(-1, 4)
    d = line[:, 2:] - line[:, :2]
    long = np.maximum(np.hypot(*d.T), 1e-6)
    steep = np.abs(d[:, 1]) / long
    on = (long > 0.026 * w) & (steep > 0.05) & (steep < 0.97) & (line[:, [1, 3]].max(1) > 0.45 * h)  # neither the horizon nor what stands upright, and not the sky
    if on.sum() < 8:
        return None
    line, d, long = line[on], d[on], long[on]
    away = np.stack([-d[:, 1], d[:, 0]], 1) / long[:, None]
    x, y = np.meshgrid(np.arange(0, w, w / 240), np.arange(0.3 * h, 0.7 * h, w / 240))
    miss = x[..., None] * away[:, 0] + y[..., None] * away[:, 1] - (away * line[:, :2]).sum(1)
    weight = np.minimum(long, 0.16 * w)
    some = (np.exp(-((miss / (w / 240)) ** 2)) * weight).sum(-1)
    i, j = np.unravel_index(some.argmax(), some.shape)
    return float(np.degrees(np.arctan((x[i, j] - w / 2) / (w / 2) * np.tan(np.radians(wide / 2))))), float(some[i, j] / weight.sum())


def belt(im, turn, w=720, low=-14.0, high=24.0):
    """The grey belt round the horizon of the upright picture, half a degree a point."""
    a = np.asarray(im.convert("L").resize((1440, 720)), np.float32)
    lon, lat = np.meshgrid(((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, np.radians(np.arange(high, low, -360 / w)))
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1) @ turn
    col, row = (np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5) * 1440 - 0.5, (0.5 - np.arcsin(np.clip(d[..., 1], -1, 1)) / np.pi) * 720 - 0.5
    return map_coordinates(a, [np.clip(row, 0, 719), col % 1440], order=1)


def goes_to(first, second, turn):
    """How well each direction, 0 to 355 degrees to the right of the middle, would do as the way from the first picture to the second."""
    a, b = belt(first, turn), belt(second, turn)
    w, half, far = a.shape[1], 18, 60
    at, moved, good = [], [], []
    for c in range(0, w, 12):
        p = np.take(a, np.arange(c - half, c + half), 1, mode="wrap")
        q = np.take(b, np.arange(c - half - far, c + half + far), 1, mode="wrap")
        p = p - p.mean()
        r = np.array([(p * (s := q[:, k : k + 2 * half] - q[:, k : k + 2 * half].mean())).sum() / (np.sqrt((s * s).sum() * (p * p).sum()) + 1e-6) for k in range(2 * far + 1)])
        at.append((c / w - 0.5) * 360)
        moved.append((r.argmax() - far) * 360 / w)
        good.append(r.max())
    at, moved, good = np.radians(at), np.array(moved), np.array(good)
    ok = good >= np.quantile(good, 0.35)
    # What stands at the side moves back, however near it is: right of the way to the right, left of it to the left. The camera may have turned a little besides.
    s = np.sin(at[ok][None] - np.radians(np.arange(0, 360, 5))[:, None])
    return np.max([(s * np.clip((moved[ok] - turned) / 6, -1, 1)).mean(1) for turned in np.arange(-20, 20.1, 2)], 0)


def common_way(pairs):
    """What is to be added to the direction the pictures say, and how sure that is (0 to 1), out of (the way on the map less the said direction, `goes_to` of the pair).
    One pair is often led astray, by a rider at the side or a bend; the sum of all is not. Sure is what stands out from the same pairs, each turned by chance."""
    if len(pairs) < 3:
        return 0.0, 0.0
    put = np.array([np.interp((said - np.arange(0, 360, 5)) % 360, np.arange(0, 361, 5), np.append(score, score[0])) for said, score in pairs])
    whole, by_chance = put.mean(0), np.random.default_rng(1)
    chance = np.array([np.mean([np.roll(p, k) for p, k in zip(put, by_chance.integers(0, 72, len(put)))], 0).max() for _ in range(200)])
    k = int(whole.argmax())
    a, b, c = whole[k - 1], whole[k], whole[(k + 1) % 72]
    top = k * 5 + 2.5 * (a - c) / min(a - 2 * b + c, -1e-9)
    stands_out = (whole[k] - chance.mean()) / max(chance.std(), 1e-9)
    return float((top + 180) % 360 - 180), float(np.clip((stands_out - 2) / 6, 0, 1))
