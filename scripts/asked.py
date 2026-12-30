"""Heights asked by place. Many survey offices show their terrain model on a map server and give the model itself only as files of a whole province. Such a server
tells the height at places one names, many at a time. So the land is asked for widely spaced points first, and more closely only near the road and where an
answer was not what its neighbours led one to expect: at a wall, a bank, a ditch. Flat ground costs next to nothing, and no step is missed that a wide net feels."""

import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyproj
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from raster import get

FELT = 0.1  # metres: an answer further than this from what was expected is a sign of more to find there; less nobody sees or feels
MOST = 600_000  # places: more is no longer asking but taking the whole model
MANY = 400  # places for every point of `near`, one each 10 m of the lap: so much a long lap in hills needs, and no short one
AT_ONCE = 3  # questions: fewer than a map in a browser asks
TOLD_ROUGHLY = 10.0  # metres: as good as cells that wide are heights without centimetres, however narrow the cells are
AT_MOST = 1000  # places in one question to an image server: many answer no more than that, and do not say so


class Server:
    """One layer of an ArcGIS map server (`.../MapServer`, `.../MapServer/3`) or an image server (`.../ImageServer`)."""

    def __init__(self, url, place, memory=None, unit=1.0):
        """`memory`: a file for the answers, so that nobody is asked the same twice. `unit`: metres in one unit of the server's heights."""
        url = url.rstrip("/")
        last = url.rsplit("/", 1)[-1]
        self.layer = last if last.isdigit() else "0"
        self.url = url.rsplit("/", 1)[0] if last.isdigit() else url
        self.image = self.url.endswith("ImageServer")
        if not self.image and not self.url.endswith("MapServer"):
            raise SystemExit(f"heights: ask = \"{url}\": it must end in MapServer, MapServer/NUMBER or ImageServer")
        about = self.words("", f="json")
        where = about.get("spatialReference") or about.get("extent", {}).get("spatialReference") or {}
        self.wkid = where.get("latestWkid") or where.get("wkid") or 4326
        try:
            self.turn = pyproj.Transformer.from_crs(place.crs, self.wkid, always_xy=True)
        except pyproj.exceptions.CRSError:
            self.wkid = 4326
            self.turn = place.to_degrees
        # Many countries have degrees of their own, each with its own number: thousandths are a hand's breadth in metres and a street's length in degrees.
        self.degrees = pyproj.CRS(self.wkid).is_geographic
        self.step, self.most, self.memory, self.unit = 500, AT_MOST if self.image else 2000, memory, unit
        self.stairs = False  # whether it tells its heights in steps of 10 cm or more
        self.said = []  # how wide its cells are, as an image server says beside every height
        self.keys, self.known = np.zeros(0, np.int64), np.zeros(0)
        if memory and memory.is_file():
            f = np.load(memory)
            if str(f["of"]) == self.whose(place):
                self.keys, self.known = f["keys"], f["known"]
        self.of = self.whose(place)

    def whose(self, place):
        return f"{self.url}/{self.layer} {place.crs}" + (" in its own degrees" if self.degrees and self.wkid != 4326 else "")

    def words(self, what, **ask):
        got = get(self.url + what, urllib.parse.urlencode(ask).encode(), wait=90, who="the height server")
        try:
            got = json.loads(got)
        except ValueError:
            raise SystemExit("heights: the server did not send an answer but: " + got[:200].decode("utf-8", "replace"))
        if "error" in got:
            raise SystemExit(f"heights: the server says: {got['error'].get('message', '')} {' '.join(map(str, got['error'].get('details', [])))}")
        return got

    def some(self, p, between="RSP_BilinearInterpolation"):
        """The heights at some places in the server's own unit, nan where there is none. `between`: how an image server gets them out of its cells."""
        x, y = self.turn.transform(p[:, 0], p[:, 1])
        fine = 8 if self.degrees else 3
        ask = {"f": "json", "geometryType": "esriGeometryMultipoint", "geometry": json.dumps({"points": np.round(np.c_[x, y], fine).tolist(), "spatialReference": {"wkid": self.wkid}})}
        out = np.full(len(p), np.nan)
        if self.image:
            here = np.zeros(len(p), bool)
            for one in self.words("/getSamples", returnFirstValueOnly="true", interpolation=between, **ask).get("samples", []):
                k = int(one["locationId"])
                here[k], out[k] = True, number(one.get("value"))
                self.said.append(number(one.get("resolution")))
            # Cut short, or places beyond its border: the rest is asked again, and only what stays without an answer then has none.
            if here.any() and not here.all():
                out[~here] = self.some(p[~here], between)
            return out
        edge = 1e-4 if self.degrees else 10
        got = self.words("/identify", sr=self.wkid, layers=f"all:{self.layer}", tolerance=0, returnGeometry="false", imageDisplay="800,800,96",
                         mapExtent=f"{x.min() - edge},{y.min() - edge},{x.max() + edge},{y.max() + edge}", **ask).get("results", [])
        if len(got) == len(p):
            return np.array([height(one["attributes"]) for one in got])
        # A place without an answer is left out of the list, or the list is cut: which one it was is seen by asking for fewer.
        if len(p) == 1 or not got:
            return out
        half = len(p) // 2
        return np.r_[self.some(p[:half]), self.some(p[half:])]

    def heights(self, p):
        """The heights at places of the map in metres, some questions at a time, each for places that lie together."""
        cm = np.round(np.asarray(p, float) * 100).astype(np.int64) + 2**30
        keys = cm[:, 0] << 32 | cm[:, 1]
        at = np.searchsorted(self.keys, keys)
        have = at < len(self.keys)
        have[have] = self.keys[at[have]] == keys[have]
        out = np.full(len(p), np.nan)
        out[have] = self.known[at[have]]
        rest = np.flatnonzero(~have)
        rest = rest[np.lexsort((p[rest, 0] // 200, p[rest, 1] // 200))]
        k, told = 0, time.time()
        with ThreadPoolExecutor(AT_ONCE) as many:
            while k < len(rest):
                now = [v for v in np.split(rest[k : k + AT_ONCE * self.step], range(self.step, AT_ONCE * self.step, self.step)) if len(v)]
                clock = time.time()
                for v, h in zip(now, many.map(lambda v: self.some(p[v]), now)):
                    out[v] = h
                took = time.time() - clock
                k += sum(map(len, now))
                # Questions that take some ten seconds each: a server gives up on longer ones, and works on them all the same.
                self.step = int(np.clip(self.step * 8 / max(took, 0.1), max(self.step / 2, 100), min(self.step * 2, self.most)))
                if time.time() - told > 20 or k >= len(rest):
                    # What is here is kept at once: a server that falls silent takes none of it back.
                    self.remember(keys[rest[:k]], out[rest[:k]])
                    if k < len(rest):
                        print(f"  {k} of {len(rest)} places of this net have answered", flush=True)
                    told = time.time()
        return out * self.unit

    def grain(self, near):
        """How wide the cells really are, in metres; 2 for all that are as fine or finer; at least TOLD_ROUGHLY for one that tells its heights in steps of a hand's breadth or
        more: a road's tilt is not in them. An image server says it of every height. But a server answers at every place one
        names, and many a model that says one metre was drawn out of wider cells: then its heights run straight, or stand still, for as long as a cell is, and only there they
        turn. So it is asked metre by metre too, at some places round the lap, along both ways of its cells, and for the cells' own heights: evened out between them and
        rounded to centimetres, wide cells turn at every step as fine ones do."""
        at = near[np.linspace(0, len(near), 10, endpoint=False).astype(int)]
        p = (at[:, None] + np.arange(60.0)[None, :, None] * np.eye(2)[np.arange(10) % 2][:, None]).reshape(-1, 2)
        self.said = []
        z = (self.some(p, "RSP_NearestNeighbor") * self.unit if self.image else self.heights(p)).reshape(len(at), 60)
        if not np.isfinite(z).any():
            return np.inf
        # Some say it in degrees, whatever their heights lie in: no land was ever measured in cells of a centimetre.
        said = np.array([v * 111_320 if v < 0.01 else v for v in self.said if v > 0])
        tenths = z[np.isfinite(z)] / self.unit * 10
        self.stairs = bool(np.abs(tenths - np.round(tenths)).max() < 1e-3)
        return float(max(2.0, turns(z), np.quantile(said, 0.8) if len(said) else 0, TOLD_ROUGHLY if self.stairs else 0))

    def remember(self, keys, heights):
        keys, first = np.unique(np.r_[self.keys, keys], return_index=True)
        self.keys, self.known = keys, np.r_[self.known, heights][first]
        if self.memory:
            np.savez(self.memory, keys=self.keys, known=self.known, of=self.of)


def turns(z):
    """How far apart the ground turns, in steps along the rows of `z`: that is how wide the cells are it was drawn from. 0 where that cannot be said: it turns at every step,
    or it is so flat that nothing would show."""
    long, gaps, bend = [], [], np.nan_to_num(np.abs(np.diff(z, 2, axis=1)))
    rise = np.nanmedian(np.ptp(z, axis=1)) if np.isfinite(z).all(1).any() else 0
    # On flat ground the last digit that is told goes up and down, and nothing else.
    digit = np.abs(np.diff(z, axis=1))
    if rise < 0.5 and (bend > 0.003).any() and np.quantile(bend[bend > 0.003], 0.9) < 1.5 * digit[digit > 1e-4].min(initial=np.inf):
        return 0.0
    for row in bend > 0.003:
        k = np.flatnonzero(row)
        if len(k):
            # A corner between two straight pieces is felt at the two places beside it.
            run = np.split(k, np.flatnonzero(np.diff(k) > 1) + 1)
            long += [len(r) for r in run]
            gaps += np.diff([r[0] for r in run]).tolist()
    long = np.array(long)
    if not len(long) or long[long > 2].sum() > long.sum() / 2:
        return 0.0
    if len(gaps) >= 5:
        # Not every seam of two cells is felt: the near ones say how far apart they are.
        return float(np.quantile(gaps, 0.25))
    return float(z.size / len(long)) if rise > 0.5 else 0.0


def height(answer):
    """The height among the fields in which a map server answers. A row's number, a class or the grey of its picture may stand beside it."""
    for name, v in answer.items():
        if name.lower().endswith("pixel value"):
            return number(v)
    numbers = {name: v for name, v in answer.items() if np.isfinite(number(v))}
    if len(numbers) > 1:
        raise SystemExit(f"heights: the server answers with several numbers and does not say which is the height: {numbers}. Look for another layer or server (references/data.md)")
    return number(next(iter(numbers.values()), None))


def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def land(server, grid, near, close, wide=32.0, grain=0.0):
    """The land on `grid`, asked from widely to closely. `near`: points of the lap and the pit lane; `close`: so far round them the land matters to who drives.
    Within it a net of 8 m is asked everywhere, one of 4 m half as far, and the road itself and its verges closely; a finer net elsewhere only where the one before was
    surprised. Farther off more has to happen before anybody sees it. Where the server knows nothing (beyond a border, in the sea) the heights stay empty: what is to be
    done there is not decided here. `grain`: how wide the server's own cells are: wide ones are often answered as stairs, and a stair is no wall, so what is smaller than a
    cell goes. -> heights, and how many of the grid's cells were asked themselves."""
    h, w = grid.h, grid.w
    step = 1
    while step * 2 * grid.cell <= wide:
        step *= 2
    jj, ii = np.mgrid[0:h, 0:w]
    far = cKDTree(near).query(grid.metres(np.stack([ii, jj], -1)).reshape(-1, 2), workers=2)[0].reshape(h, w)
    asked, z = np.zeros((h, w), bool), np.full((h, w), np.nan)
    first, turns, felt = step, np.zeros((h, w), bool), FELT + 0.002 * np.maximum(far - close / 2, 0)
    while step >= 1:
        want = np.zeros((h, w), bool)
        want[::step, ::step] = True
        want &= ~asked
        if step < first:
            want &= turns | (far <= (close if step * grid.cell >= 8 else close / 2 if step * grid.cell >= 4 else 15.0))
        k = np.nonzero(want)
        if asked.sum() + len(k[0]) > (most := max(MOST, MANY * len(near))):
            raise SystemExit(f"heights: more than {most} places would be asked: make close_m in the recipe smaller, so far round the lap the land is asked for closely")
        thought = between(z, asked)[k] if asked.any() else None
        print(f"  net of {step * grid.cell:g} m: {len(k[0])} places", flush=True)
        z[k] = server.heights(grid.metres(np.stack([k[1], k[0]], -1)))
        asked[k] = True
        if thought is not None:
            wrong = np.zeros((h, w), bool)
            wrong[k] = np.abs(z[k] - thought) > felt[k]
            turns = nd.binary_dilation(wrong, iterations=step)
        step //= 2
    empty = ~np.isfinite(z[tuple(nd.distance_transform_edt(~asked, return_distances=False, return_indices=True))])
    out = between(z, asked)
    if grain > 2 * grid.cell or grain > 4:
        out = nd.gaussian_filter(out, 0.3 * grain / grid.cell)  # as wide as a cell
    return np.where(empty, np.nan, out).astype("f4"), int(asked.sum())


def between(z, asked):
    """The land between the places that were asked, bent as softly as the net is wide."""
    known = asked & np.isfinite(z)
    out, sizes = None, [1]
    while sizes[-1] < 32:
        sizes.append(sizes[-1] * 2)
    # From the widest net to the finest: each says only by how much the one before was wrong.
    for step in reversed(sizes):
        rows, columns = np.arange(0, z.shape[0], step), np.arange(0, z.shape[1], step)
        have = known[np.ix_(rows, columns)]
        if not have.any():
            continue
        before = np.zeros(z.shape) if out is None else out
        miss = np.where(have, np.nan_to_num(z[np.ix_(rows, columns)]) - before[np.ix_(rows, columns)], 0)
        if out is None and not have.all():
            miss = miss[tuple(nd.distance_transform_edt(~have, return_distances=False, return_indices=True))]
        jj, ii = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
        out = before + nd.map_coordinates(miss, [jj / step, ii / step], order=1, mode="nearest")
    return np.where(known, z, out)
