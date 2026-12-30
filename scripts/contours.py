"""Heights out of contour lines: the calmest land that goes through the lines of a map as exactly as the lines are true. Joining the
lines by flat triangles makes a terrace at each of them and flat tops; here the land bends as little as it can (a thin plate), so
that between two lines it goes on as it came. What lies between the lines nobody knows: no bank, no small crest, no kerb is in it."""

import json
import urllib.parse
from pathlib import Path

import numpy as np
import pyproj
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ground import Grid
from raster import get

NAMES = ("elevation", "height", "contour", "elev", "z", "hoehe", "altitude")  # what the height of a line is called, if the recipe does not say it


def load(heights, place, box, folder=None):
    """[(points in metres round the circuit, height in metres, how true, 0: not said), ...] out of `contours`: a file (GeoJSON, or what a map server of the
    ArcGIS kind answers), or the address of one layer of such a server, which is asked for the lines round the circuit."""
    where = heights["contours"]
    if isinstance(where, list):
        # A map office may keep its thick lines in one layer and the thin ones between them in another.
        out = []
        for k, one in enumerate(where):
            sub = folder and folder / f"contours_{k}"
            if sub:
                sub.mkdir(exist_ok=True)
            out += load(heights | {"contours": one}, place, box, sub)
        return out
    if str(where).startswith("http"):
        features = ask(where, place, box, folder)
    else:
        file = Path(where).expanduser()
        if not file.is_file():
            raise SystemExit(f"heights: no file {file}")
        try:
            features = json.loads(file.read_text())["features"]
        except (ValueError, KeyError, TypeError):
            raise SystemExit(f"{file.name}: neither GeoJSON nor the answer of an ArcGIS map server")
    turn = pyproj.Transformer.from_crs(pyproj.CRS.from_user_input(heights.get("crs", 4326)), place.crs, always_xy=True)
    unit, out, key = float(heights.get("unit_m", 1.0)), [], heights.get("field")
    for f in features:
        about, g = f.get("properties") or f.get("attributes") or {}, f.get("geometry") or {}
        if key is None:
            key = next((k for k in about if k.lower() in NAMES), None)
        if key is None or key not in about:
            raise SystemExit(f"contours: which of {', '.join(about) or 'no fields at all'} is the height? Write field = \"..\" under [heights]")
        if about[key] is None:
            continue
        parts = g.get("paths") or {"LineString": [g.get("coordinates")], "MultiLineString": g.get("coordinates")}.get(g.get("type"), [])
        for part in parts:
            p = np.array([q[:2] for q in part], float)
            if len(p) < 2:
                continue
            p = np.stack(turn.transform(p[:, 0], p[:, 1]), 1)
            if (p.max(0) > box[:2]).all() and (p.min(0) < box[2:]).all():
                out.append((p, float(about[key]) * unit, float(about.get(heights.get("true")) or 0)))
    return out


def ask(url, place, box, folder=None):
    """All lines in the box from one layer of an ArcGIS server, a page at a time. What came is kept in the folder: the server need not send it twice."""
    lon, lat = place.to_degrees.transform([box[0], box[2], box[0], box[2]], [box[1], box[1], box[3], box[3]])
    stamp, kept = [url, *np.round([*lon, *lat], 6).tolist()], folder and folder / "contours.json"
    if kept and kept.is_file() and (was := json.loads(kept.read_text()))["from"] == stamp:
        print("contours: the lines are here from the last time")
        return was["features"]
    out = []
    while True:
        q = {"where": "1=1", "geometry": f"{min(lon):.6f},{min(lat):.6f},{max(lon):.6f},{max(lat):.6f}", "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
             "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "returnGeometry": "true", "resultOffset": len(out), "f": "json"}
        got = json.loads(get(url.rstrip("/") + "/query?" + urllib.parse.urlencode(q), tries=2, wait=60, who="the height server"))
        if "features" not in got:
            raise SystemExit(f"heights: {url.split('/')[2]} did not send lines but: {str(got)[:200]}")
        out += got["features"]
        if not got["features"] or not got.get("exceededTransferLimit"):
            if kept:
                kept.write_text(json.dumps({"from": stamp, "features": out}))
            return out


def rows(grid, p):
    """For every point the four cells round it and how much each counts."""
    q = grid.pixel(p)
    i, j = (np.clip(np.floor(q[:, k]).astype(int), 0, n - 2) for k, n in ((0, grid.w), (1, grid.h)))
    u, v = np.clip(q[:, 0] - i, 0, 1), np.clip(q[:, 1] - j, 0, 1)
    k = j * grid.w + i
    at = np.repeat(np.arange(len(p)), 4)
    cell = np.stack([k, k + 1, k + grid.w, k + grid.w + 1], 1).ravel()
    much = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1).ravel()
    return sparse.csr_matrix((much, (at, cell)), (len(p), grid.w * grid.h))


def bending(w, h):
    """How much a plate on these cells is bent, as a matrix: along both ways and twisted."""
    second = lambda n: sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], (n - 2, n))
    first = lambda n: sparse.diags([-1.0, 1.0], [0, 1], (n - 1, n))
    a = sparse.kron(sparse.eye(h), second(w))
    b = sparse.kron(second(h), sparse.eye(w))
    c = sparse.kron(first(h), first(w))
    return (a.T @ a + b.T @ b + 2 * (c.T @ c)).tocsc()


def plate(grid, p, z, weight, start=None):
    """The calmest land through the points; `weight` says how strongly they hold it."""
    a = rows(grid, p)
    middle = z.mean()
    m = (bending(grid.w, grid.h) + weight * (a.T @ a) + 1e-9 * sparse.eye(grid.w * grid.h)).tocsc()
    out = splu(m, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.0).solve(weight * (a.T @ (z - middle))) + middle
    return out.reshape(grid.h, grid.w), a @ out - z


def points_on(lines, step):
    """As many points as pieces of line: a line drawn with many corners holds no more than one with few."""
    p, z = [np.zeros((0, 2))], [np.zeros(0)]
    for q, h, _ in lines:
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        at = np.arange(0, s[-1] + 1e-6, step)
        p.append(np.stack([np.interp(at, s, q[:, k]) for k in (0, 1)], 1))
        z.append(np.full(len(at), h))
    return np.concatenate(p), np.concatenate(z)


def fitted(box, p, z, cell, true_m):
    """The plate that misses the points by `true_m` on the mean. How strongly they hold is found on coarse cells, where it costs
    nothing: what bending counts grows with the square of the cell."""
    rough = Grid(box, max(cell, 10.0))
    lo, hi = -4.0, 3.0
    for _ in range(7):
        mid = (lo + hi) / 2
        off = plate(rough, p, z, 10**mid)[1]
        lo, hi = (mid, hi) if np.sqrt((off**2).mean()) > true_m else (lo, mid)
    grid = Grid(box, cell)
    return (grid, *plate(grid, p, z, 10**hi * (cell / rough.cell) ** 2))


def land(lines, box, cell=5.0, true_m=0.3, clear=60.0):
    """The land as (grid, heights, points, their heights, how far the land misses them). `true_m`: by how much the lines may be missed on
    the mean; the more, the calmer. A map drawn at a large scale often ends in the middle and an older, coarser one goes on: of two
    lines the truer counts, the other only `clear` metres beyond its last line, lifted there so that both meet."""
    box = np.asarray(box, float)
    p, z = np.zeros((0, 2)), np.zeros(0)
    for true in sorted({t for _, _, t in lines}):
        q, h = points_on([l for l in lines if l[2] == true], cell)
        ok = (q > box[:2]).all(1) & (q < box[2:]).all(1)
        q, h = q[ok], h[ok]
        if len(p) > 50 and len(q):
            far = cKDTree(p).query(q)[0]
            grid, now, _ = fitted(box, p, z, max(cell, 10.0), true_m)
            both = np.nonzero(far < cell * 2)[0]
            if len(both):
                apart = at(grid, now, q[both]) - h[both]
                near, k = cKDTree(q[both]).query(q, k=min(60, len(both)))
                much = np.exp(-((near / 120.0) ** 2)) + 1e-12
                lift = (much * apart[k]).sum(1) / much.sum(1) * np.exp(-((near[:, 0] / 400.0) ** 2))
                print(f"  lines true to {true:g} m lie {np.median(apart):+.1f} m (most {np.abs(apart).max():.1f}) beside the truer ones: used only beyond those, and lifted to meet them")
                h = h + lift
            q, h = q[far > clear], h[far > clear]
        p, z = np.r_[p, q], np.r_[z, h]
    if len(p) < 50:
        raise SystemExit("contours: hardly any line lies round this circuit")
    grid, out, off = fitted(box, p, z, cell, true_m)
    return grid, out.astype("f4"), p, z, off


def at(grid, z, xy):
    q = grid.pixel(xy)
    return map_coordinates(z, [q[..., 1], q[..., 0]], order=3, mode="nearest")
