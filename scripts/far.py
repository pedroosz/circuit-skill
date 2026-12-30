"""What lies beyond the tiles of a long road, once for all of them: hills and woods out to the horizon, from open data of the whole world. Heights every 50 m (with the tops of trees and roofs in them) and what covers the ground there."""

from types import SimpleNamespace

import numpy as np
import pyproj
from scipy.ndimage import distance_transform_edt, gaussian_filter

from ground import Grid
from raster import WORLD, Tiff, world_heights

REACH, CELL = 10_000.0, 50.0
COVER = {"what": "Cover of the land: ESA WorldCover 10 m 2021 v200, (c) ESA WorldCover project, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium", "licence": "CC BY 4.0"}
# What a number means in it.
KINDS = {10: "forest", 20: "scrub", 30: "meadow", 40: "farmland", 50: "residential", 60: "farmland", 70: "meadow", 80: "water", 90: "meadow", 95: "forest", 100: "meadow"}


def fetch(way):
    file = way.store / "far.npz"
    if file.is_file():
        return file
    lo, hi = np.floor((way.points.min(0) - REACH) / CELL) * CELL, np.ceil((way.points.max(0) + REACH) / CELL) * CELL
    grid = Grid([*(lo + way.zero), *(hi + way.zero)], CELL)
    place = SimpleNamespace(to_degrees=pyproj.Transformer.from_crs(way.about["crs"], 4326, always_xy=True), crs=pyproj.CRS.from_user_input(way.about["crs"]))
    print(f"far land: {(hi - lo)[0] / 1000:.0f} x {(hi - lo)[1] / 1000:.0f} km, a height every {CELL:.0f} m", flush=True)
    z = world_heights(grid, place)
    ii = np.stack(np.meshgrid(np.arange(grid.w), np.arange(grid.h)), -1)
    lon, lat = place.to_degrees.transform(*grid.metres(ii).reshape(-1, 2).T)
    kind = np.zeros(len(lon), "u1")
    for b in np.unique(np.floor(lon / 3) * 3):
        for a in np.unique(np.floor(lat / 3) * 3):
            on = (np.floor(lon / 3) * 3 == b) & (np.floor(lat / 3) * 3 == a)
            if not on.any():
                continue
            name = f"{'S' if a < 0 else 'N'}{int(abs(a)):02}{'W' if b < 0 else 'E'}{int(abs(b)):03}"
            t = Tiff(f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{name}_Map.tif")
            c, r = ((lon[on] - t.x0) / t.dx).astype(int), ((lat[on] - t.y0) / t.dy).astype(int)
            w = t.window(c.min(), r.min(), c.max() + 1, r.max() + 1)[..., 0]
            kind[on] = w[r - r.min(), c - c.min()]
    np.savez_compressed(file, z=z, kind=kind.reshape(grid.h, grid.w), box=np.array([*lo, *hi]), cell=CELL)
    print(f"far land: {file.stat().st_size / 1e6:.1f} MB; {(kind == 10).mean() * 100:.0f} % of it woods")
    return file


def filled(way, z, corner):
    """The survey's heights (row 0 in the south, its first at `corner` in the way's metres), with the world's where nobody fetched any: a tile's box is a rectangle, and what lies in it far from the road was left out. At the hole's rim the two
    meet, and the step between them fades away over some hundred metres."""
    gone = ~np.isfinite(z)
    if not gone.any():
        return z
    f = np.load(fetch(way))
    away, (r, c) = distance_transform_edt(gone, return_indices=True)
    r, c = r[gone], c[gone]
    world = lambda row, col: Grid(f["box"], float(f["cell"])).at(f["z"], np.stack([col, row], -1) + corner)
    z = z.copy()
    step = np.zeros(z.shape)
    step[gone] = z[r, c] - world(r, c)
    # Along the rim the step jumps with every tree in the world's heights: the wider away, the wider the mean.
    calm = np.where(gone, gaussian_filter(step, 25.0) / np.maximum(gaussian_filter(gone.astype(float), 25.0), 1e-6), 0)
    near = np.exp(-away[gone] / 25)
    z[gone] = world(*np.nonzero(gone)) + (step[gone] * near + calm[gone] * (1 - near)) * np.exp(-away[gone] / 600)
    return z


def round_about(way, box, reach=7000.0, step=100.0, near=2800.0):
    """The far land round one tile's box (in the way's metres) as squares, two and a half times as wide beyond `near`: a frame, open where the tile's own land lies. Beside the box it lies a little deeper than it says, so that it
    never comes through."""
    f = np.load(fetch(way))
    grid = Grid(f["box"], float(f["cell"]))
    out = np.r_[np.arange(1, round(near / step) + 1) * step, np.arange(near + 2.5 * step, reach + 1, 2.5 * step)]
    side = lambda a, b: np.r_[a - out[::-1], np.linspace(a, b, max(2, round((b - a) / step)) + 1), b + out]
    x, y = side(box[0], box[2]), side(box[1], box[3])
    q = np.stack(np.meshgrid(x, y), -1)
    z = grid.at(f["z"], q)
    inside = (q[..., 0] > box[0] + 1) & (q[..., 0] < box[2] - 1) & (q[..., 1] > box[1] + 1) & (q[..., 1] < box[3] - 1)
    off = np.maximum.reduce([box[0] - q[..., 0], q[..., 0] - box[2], box[1] - q[..., 1], q[..., 1] - box[3], np.zeros(q.shape[:2])])
    c = np.rint(grid.pixel(np.stack([(q[:-1, :-1] + q[1:, 1:]) / 2], 0)[0])).astype(int)
    kind = f["kind"][np.clip(c[..., 1], 0, grid.h - 1), np.clip(c[..., 0], 0, grid.w - 1)]
    keep = np.ones(kind.shape, bool)
    keep[(q[:-1, :-1, 0] >= box[0] - 1) & (q[1:, 1:, 0] <= box[2] + 1) & (q[:-1, :-1, 1] >= box[1] - 1) & (q[1:, 1:, 1] <= box[3] + 1)] = False
    number = np.arange(q.shape[0] * q.shape[1]).reshape(q.shape[:2])
    j, i = np.nonzero(keep)
    faces = np.stack([number[j, i], number[j, i + 1], number[j + 1, i + 1], number[j + 1, i]], 1)
    return {"points": np.concatenate([q, z[..., None]], -1).reshape(-1, 3), "faces": faces, "kind": kind[j, i], "off": off.reshape(-1), "inside": inside.reshape(-1)}


def crowns(land, within=2700.0, parts=4, high=7.0, uneven=4.0):
    """The last step, when the land lies at its height: woods on the hills nearby get an uneven roof with an edge: each square of wood in `parts` by `parts` smaller ones, whose points stand up to different heights. The world's heights have the woods in them, but as soft swellings.
    Where a wood ends its points stay on the old edge, so nothing gapes."""
    p, f = land["points"], land["faces"]
    wood = np.isin(land["kind"], [k for k, n in KINDS.items() if n == "forest"]) & (land["off"][f].min(1) < within) & (land["off"][f].max(1) > 0)
    if not wood.any():
        return land
    t = np.linspace(0, 1, parts + 1)
    u, v = np.meshgrid(t, t)
    a, b, c, d = (p[f[wood][:, i]][:, None] for i in range(4))
    u_, v_ = u.reshape(1, -1, 1), v.reshape(1, -1, 1)
    q = ((a * (1 - u_) + b * u_) * (1 - v_) + (d * (1 - u_) + c * u_) * v_).reshape(-1, 3)
    shared = np.tile((np.where(np.isin(u, (0, 1)), 2, 1) * np.where(np.isin(v, (0, 1)), 2, 1)).ravel(), int(wood.sum()))
    _, first, back, times = np.unique(np.round(q[:, :2] * 4).astype(np.int64), axis=0, return_index=True, return_inverse=True, return_counts=True)
    back = back.reshape(-1)
    within_ = times == shared[first]
    new = q[first]
    rng = np.random.default_rng(29)
    new[:, 2] += within_ * np.maximum(high + rng.normal(0, uneven, len(new)), 0)
    new[:, :2] += within_[:, None] * rng.uniform(-6, 6, (len(new), 2))
    n = parts + 1
    j, i = (w.ravel() for w in np.mgrid[:parts, :parts])
    one = np.stack([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i], 1)
    faces = back[(np.arange(wood.sum())[:, None, None] * n * n + one[None]).reshape(-1, 4)] + len(p)
    return {"points": np.concatenate([p, new]), "faces": np.concatenate([f[~wood], faces]), "kind": np.concatenate([land["kind"][~wood], np.repeat(land["kind"][wood], parts * parts)])}


SOURCES = [WORLD, COVER]
