"""Surveys that hand out their data in whole squares, one file each, named by the square's corner: loaded once into a store that all tiles of a
long road share, one after the other, going on where a load broke off. Also the open map and the photo along the road, kept the same way."""

import contextlib
import fcntl
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ground import Grid
from raster import AGENT, Tiff, get


def touched(line, reach, side):
    """The south-west corners, in whole sides, of all squares that come within `reach` metres of a line (points in the survey's own metres)."""
    line, found = np.asarray(line, float), set()
    out = int(math.ceil(reach / side))
    near = np.unique(np.floor(line / side).astype(int), axis=0)
    tree = cKDTree(line)
    for e, n in {(int(a) + i, int(b) + j) for a, b in near for i in range(-out, out + 1) for j in range(-out, out + 1)}:
        lo = np.array([e, n], float) * side
        # The nearest place of the square to any point of the line: from its middle first, then exactly.
        k = tree.query_ball_point(lo + side / 2, reach + side * 0.7072)
        if k and np.hypot(*(np.clip(line[k], lo, lo + side) - line[k]).T).min() <= reach:
            found.add((e, n))
    return sorted(found)


def address(pattern, square, side):
    """`{e}` and `{n}` in the pattern are the whole kilometres east and north of the square's south-west corner."""
    return pattern.format(e=round(square[0] * side / 1000), n=round(square[1] * side / 1000))


@contextlib.contextmanager
def alone(file):
    """Only one worker at a time, whichever of them comes first; the others wait here and then find the work done."""
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def load(url, file, tries=8, wait=60):
    """One large file, whole or not at all. What came before a line broke stays in a `.part`, and the server is asked for the rest only."""
    file = Path(file)
    if file.is_file():
        return file
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(file.name + ".part")
    error = None
    for k in range(tries):
        have = part.stat().st_size if part.is_file() else 0
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT | ({"Range": f"bytes={have}-"} if have else {})), timeout=wait) as r:
                if have and r.status != 206:
                    have = 0  # this server gives only whole files: from the beginning
                want = have + int(r.headers.get("Content-Length") or 0)
                with open(part, "ab" if have else "wb") as f:
                    while piece := r.read(1 << 20):
                        f.write(piece)
            if not want or part.stat().st_size == want:
                part.rename(file)
                return file
            error = f"{part.stat().st_size} of {want} bytes came"
        except urllib.error.HTTPError as e:
            if e.code == 416:  # the part is longer than the file: another file than before
                part.unlink(missing_ok=True)
            elif e.code in (400, 401, 403, 404, 410):
                raise SystemExit(f"{url}: the server says {e.code} {e.reason}")
            error = e
        except OSError as e:
            error = getattr(e, "reason", e)
        print(f"  {file.name}: {error}: try {k + 2} of {tries}", flush=True)
        time.sleep(min(2 + 4 * k, 30))
    raise SystemExit(f"{url} does not come: {error}. What is here stays; try again later")


# --- heights ---------------------------------------------------------------------------------------------------------
def terrain(files, grid, zero, unit_m=1.0):
    """The bare ground out of squares of a terrain model, on a grid whose metres are the survey's own with the zero moved to `zero`: cells that lie on the model's own take its
    numbers as they are, nothing between two of them is made up. nan where no file knows it."""
    out = np.full((grid.h, grid.w), np.nan, "f4")
    for f in files:
        t = Tiff(f)
        west, north = t.x0 - zero[0], t.y0 - zero[1]
        c0, r0 = max((grid.box[0] - west) / t.dx, 0), max((grid.box[3] - north) / t.dy, 0)
        c1, r1 = min((grid.box[0] + grid.w * grid.cell - west) / t.dx, t.w), min((grid.box[3] - grid.h * grid.cell - north) / t.dy, t.h)
        if c1 <= c0 or r1 <= r0:
            continue
        c0, r0, c1, r1 = int(c0), int(r0), int(math.ceil(c1)), int(math.ceil(r1))
        a = t.window(c0, r0, c1, r1)[..., 0].astype("f4") * unit_m
        if t.none is not None:
            a[a == np.float32(t.none * unit_m)] = np.nan
        i0, i1 = int(max((west + c0 * t.dx - grid.box[0]) / grid.cell, 0)), int(min(math.ceil((west + c1 * t.dx - grid.box[0]) / grid.cell), grid.w))
        j0, j1 = int(max((grid.box[3] - north - r0 * t.dy) / grid.cell, 0)), int(min(math.ceil((grid.box[3] - north - r1 * t.dy) / grid.cell), grid.h))
        jj, ii = np.mgrid[j0:j1, i0:i1]
        xy = grid.metres(np.stack([ii, jj], -1))
        col, row = (xy[..., 0] - west) / t.dx - 0.5, (xy[..., 1] - north) / t.dy - 0.5
        inside = (col > -0.5) & (col < t.w - 0.5) & (row > -0.5) & (row < t.h - 0.5)
        if np.abs(col - np.round(col)).max() < 1e-6 and np.abs(row - np.round(row)).max() < 1e-6:
            v = a[np.clip(np.round(row).astype(int) - r0, 0, a.shape[0] - 1), np.clip(np.round(col).astype(int) - c0, 0, a.shape[1] - 1)]
        else:
            v = map_coordinates(a, [row - r0, col - c0], order=1, mode="nearest", output=np.float32)
        part = out[j0:j1, i0:i1]
        out[j0:j1, i0:i1] = np.where(inside & np.isfinite(v) & ~np.isfinite(part), v, part)
    return out


# --- the photo -------------------------------------------------------------------------------------------------------
class Photo:
    """An aerial photo along a road, in blocks of `POINTS` x `POINTS` of its own points: asked from a map server (WMS) in the survey's own system, so that no point is made up between two
    others, and kept as it came. A whole box round a long road would be a hundred times as much."""

    POINTS = 1500

    def __init__(self, about, store):
        self.about, self.store, self.cell = about, Path(store), float(about["cell_m"])
        self.side, self.held = self.POINTS * self.cell, {}

    def blocks(self, line, reach):
        return touched(line, reach, self.side)

    def file(self, block):
        return self.store / f"{block[0]}_{block[1]}.jpg"

    def fetch(self, blocks):
        want = [b for b in blocks if not self.file(b).is_file()]
        if want:
            print(f"photo: {len(want)} pieces of {len(blocks)} to load from {self.about['wms'].split('/')[2]}", flush=True)
        self.store.mkdir(parents=True, exist_ok=True)
        for k, (e, n) in enumerate(want):
            box = (e * self.side, n * self.side, (e + 1) * self.side, (n + 1) * self.side)
            ask = {"SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.1.1", "LAYERS": self.about["layer"], "STYLES": self.about.get("style", ""), "SRS": self.about["crs"],
                   "BBOX": ",".join(f"{v:.2f}" for v in box), "WIDTH": self.POINTS, "HEIGHT": self.POINTS, "FORMAT": "image/jpeg"}
            data = get(self.about["wms"] + ("&" if "?" in self.about["wms"] else "?") + urllib.parse.urlencode(ask), tries=5, wait=90, who="the picture server")
            try:
                assert Image.open(io.BytesIO(data)).size == (self.POINTS, self.POINTS)
            except (OSError, AssertionError):
                raise SystemExit("photo: the map server did not send the picture but: " + data[:300].decode("utf-8", "replace"))
            part = self.file((e, n)).with_suffix(f".{os.getpid()}.part")
            part.write_bytes(data)
            part.rename(self.file((e, n)))
            if (k + 1) % 10 == 0 or k + 1 == len(want):
                print(f"  {k + 1} of {len(want)}", flush=True)
            time.sleep(0.3)

    def block(self, b):
        if b not in self.held:
            while len(self.held) > 40:
                self.held.pop(next(iter(self.held)))
            f = self.file(b)
            self.held[b] = np.asarray(Image.open(f).convert("RGB")) if f.is_file() else None
        return self.held[b]

    def at(self, p):
        """The colours at places in the survey's metres, softly between its points; nan where no block was loaded."""
        p = np.asarray(p, float)
        q, out = p.reshape(-1, 2), np.full((p.size // 2, 3), np.nan, "f4")
        # A place takes four points: near a block's rim they lie in two of them or more. Each point is fetched from its own block.
        x, y = q[:, 0] / self.cell - 0.5, q[:, 1] / self.cell - 0.5
        i, j = np.floor(x).astype("i8"), np.floor(y).astype("i8")
        fx, fy = (x - i)[:, None], (y - j)[:, None]
        total = np.zeros_like(out)
        for di, dj, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            total += w.astype("f4") * self.points(i + di, j + dj)
        out[:] = total
        return out.reshape(*p.shape[:-1], 3)

    def points(self, i, j):
        out = np.full((len(i), 3), np.nan, "f4")
        e, n = i // self.POINTS, j // self.POINTS
        key = e * 1_000_000 + n
        for k in np.unique(key):
            on = key == k
            im = self.block((int(e[on][0]), int(n[on][0])))
            if im is not None:
                out[on] = im[self.POINTS - 1 - (j[on] % self.POINTS), i[on] % self.POINTS]
        return out


# --- the open map ----------------------------------------------------------------------------------------------------
MAP_SIDE = 3000.0
WANTED = ("way[highway]", "way[railway]", "way[waterway]", "way[building]", "way[barrier]", "way[power]", "way[landuse]", "way[natural]", "way[man_made]", "way[amenity=parking]", "way[amenity=fuel]",
          "node[highway]", "node[barrier]", "node[power]", "node[man_made]", "node[natural=tree]", "relation[building]", "relation[landuse]", "relation[natural]")


def open_map(squares, store, to_degrees, ask):
    """What OpenStreetMap knows in some squares of MAP_SIDE metres, all asked on one day and kept, so that neighbours build on the same map. `ask`: sends one question."""
    store.mkdir(parents=True, exist_ok=True)
    want = [s for s in squares if not (store / f"{s[0]}_{s[1]}.json").is_file()]
    for k, (e, n) in enumerate(want):
        lon, lat = to_degrees([e * MAP_SIDE, (e + 1) * MAP_SIDE] * 2, [n * MAP_SIDE, n * MAP_SIDE, (n + 1) * MAP_SIDE, (n + 1) * MAP_SIDE])
        box = f"({min(lat):.5f},{min(lon):.5f},{max(lat):.5f},{max(lon):.5f})"
        for again in range(6):
            try:
                data = ask("(" + "".join(f"{w}{box};" for w in WANTED) + ");out body geom;")
                json.loads(data)
                break
            except (SystemExit, ValueError) as why:
                if again == 5:
                    raise SystemExit(f"open map: {why}. {k} of {len(want)} squares are here and stay; try again later")
                print(f"  open map: {str(why)[:90]}: again in a while", flush=True)
                time.sleep(20 + 20 * again)
        part = store / f"{e}_{n}.part"
        part.write_bytes(data)
        part.rename(store / f"{e}_{n}.json")
        print(f"  open map: {k + 1} of {len(want)}, {len(data) / 1e6:.1f} MB", flush=True)
        time.sleep(2)


def known_here(squares, store):
    """Everything of these squares of the open map, each thing once: {(type, number): element}."""
    out = {}
    for e, n in squares:
        f = store / f"{e}_{n}.json"
        if f.is_file():
            for one in json.loads(f.read_text())["elements"]:
                out.setdefault((one["type"], one["id"]), one)
    return out


def on_lattice(lo, hi, cell):
    """A grid round a box whose cells are the same for everybody on this map: its rims are whole cells from the map's zero."""
    lo, hi = np.floor(np.asarray(lo, float) / cell) * cell, np.ceil(np.asarray(hi, float) / cell) * cell
    return Grid(np.r_[lo, hi], cell)
