"""Pictures and height models that know where they lie: windows out of GeoTIFFs (a file here, or a huge one on a server, of
which only the wanted rows are fetched), map servers (WMS), a satellite archive, the world's 30 m heights."""

import io
import json
import struct
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pyproj
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, map_coordinates
from scipy.ndimage import shift as move

from ground import in_rows

AGENT = {"User-Agent": "circuit-fetch/1"}
KIND = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q", 17: "q", 18: "Q"}


def get(url, data=None, tries=5, span=None, wait=40, who="the server"):
    """Loads something. A server that says nothing for `wait` seconds is asked again, and that is said."""
    head = dict(AGENT, **({"Range": f"bytes={span[0]}-{span[1]}"} if span else {}))
    error = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, head), timeout=wait) as r:
                if span and r.status != 206:
                    raise SystemExit(f"{url.split('?')[0]}: this server gives only whole files; load it by hand")
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 410):
                raise SystemExit(f"{url.split('?')[0]}: the server says {e.code} {e.reason}")
            error = e
        except OSError as e:
            error = e
        if k + 1 < tries:
            print(f"  {who} {url.split('/')[2]} does not answer ({getattr(error, 'reason', error)}): try {k + 2} of {tries}", flush=True)
            time.sleep(2 + 6 * k)
    raise SystemExit(f"{who} {url.split('?')[0]} does not answer: {getattr(error, 'reason', error)}")


class Tiff:
    """One GeoTIFF, here or on a server."""

    def __init__(self, where):
        self.where = str(where)
        self.remote = self.where.startswith("http")
        self.name = self.where.split("?")[0].rsplit("/", 1)[-1]
        head = self.read(0, 16)
        if head[:2] not in (b"II", b"MM") or head[2:4] not in (b"*\0", b"\0*", b"+\0", b"\0+"):
            raise SystemExit(f"{self.name}: not a TIFF")
        self.e = "<" if head[:2] == b"II" else ">"
        self.big = 43 in head[2:4]
        at = struct.unpack(self.e + ("Q" if self.big else "I"), head[8:16] if self.big else head[4:8])[0]
        near = self.read(at, 400_000)
        n = struct.unpack(self.e + ("Q" if self.big else "H"), near[: 8 if self.big else 2])[0]
        first, long, wide = (8, 20, 8) if self.big else (2, 12, 4)
        self.tag = {}
        for k in range(min(n, 200)):
            e = near[first + k * long : first + (k + 1) * long]
            tag, kind, count = struct.unpack(self.e + ("HHQ" if self.big else "HHI"), e[: long - wide])
            form = KIND.get(kind, "B")
            size = struct.calcsize(self.e + form) * count
            raw = e[long - wide :][:size]
            if size > wide:
                p = struct.unpack(self.e + ("Q" if self.big else "I"), e[long - wide :])[0]
                raw = near[p - at : p - at + size] if 0 <= p - at and p - at + size <= len(near) else self.read(p, size)
            self.tag[tag] = raw if form in "sB" else struct.unpack(f"{self.e}{len(raw) // struct.calcsize(form) * len(form)}{form[0]}", raw)
        t = lambda k, other=None: self.tag.get(k, (other,))[0]
        self.w, self.h = t(256), t(257)
        self.bands, self.pack, self.guess = t(277, 1), t(259, 1), t(317, 1)
        self.apart = t(284, 1) == 2 and self.bands > 1
        bits, form = t(258, 8), t(339, 1)
        self.type = np.dtype(f"{self.e}{ {1: 'u', 2: 'i', 3: 'f'}.get(form, 'u') }{bits // 8}")
        self.tiled = 322 in self.tag
        self.tw, self.th = (t(322), t(323)) if self.tiled else (self.w, t(278, self.h) or self.h)
        self.at, self.long = self.tag[324 if self.tiled else 273], self.tag[325 if self.tiled else 279]
        self.none = None
        if 42113 in self.tag:
            try:
                self.none = float(self.tag[42113].split(b"\0")[0])
            except ValueError:
                pass
        if 34264 in self.tag:
            m = self.tag[34264]
            self.x0, self.y0, self.dx, self.dy = m[3], m[7], m[0], m[5]
        elif 33550 in self.tag and 33922 in self.tag:
            s, m = self.tag[33550], self.tag[33922]
            self.dx, self.dy = s[0], -s[1]
            self.x0, self.y0 = m[3] - m[0] * self.dx, m[4] - m[1] * self.dy
        else:
            world = None if self.remote else next((q for x in (".tfw", ".tifw", ".wld") if (q := Path(self.where).with_suffix(x)).exists()), None)
            if not world:
                raise SystemExit(f"{self.name}: does not say where it lies (no geographic tags, no .tfw)")
            self.dx, _, _, self.dy, x, y = (float(v) for v in world.read_text().split())
            self.x0, self.y0 = x - self.dx / 2, y - self.dy / 2
        self.crs = self.which_crs()

    def which_crs(self):
        k = self.tag.get(34735)
        if k:
            keys = {k[i]: k[i + 3] for i in range(4, len(k) - 3, 4) if k[i + 1] == 0}
            for name in (3072, 2048):
                if 1024 <= keys.get(name, 0) < 32767:
                    return pyproj.CRS.from_epsg(keys[name])
        return None

    def read(self, a, n):
        if self.remote:
            return get(self.where, span=(a, a + n - 1), tries=3)
        with open(self.where, "rb") as f:
            f.seek(a)
            return f.read(n)

    def piece(self, raw, h):
        """One packed tile or strip to numbers."""
        n = 1 if self.apart else self.bands
        shape = (h, self.tw, n)
        if self.pack in (8, 32946):
            raw = zlib.decompress(raw)
        elif self.pack in (5, 7):
            return self.by_pillow(raw, h, n)
        elif self.pack != 1:
            raise SystemExit(f"{self.name}: packed in a way ({self.pack}) this tool cannot read; turn it into a plain GeoTIFF")
        size = self.type.itemsize
        if self.guess == 3:
            b = np.frombuffer(raw, "u1")[: h * self.tw * n * size].reshape(h, -1)
            b = np.stack([np.cumsum(b[:, k::n], 1, dtype="u1") for k in range(n)], 2).reshape(h, -1)
            b = b.reshape(h, size, self.tw * n).transpose(0, 2, 1)
            return np.frombuffer(b.tobytes(), self.type.newbyteorder(">")).reshape(shape)
        a = np.frombuffer(raw, self.type)[: h * self.tw * n].reshape(shape)
        return np.cumsum(a, 1, dtype=a.dtype) if self.guess == 2 else a

    def by_pillow(self, raw, h, n):
        """LZW and JPEG: a small TIFF round this one piece, for the picture library to unpack."""
        bits = self.type.itemsize * 8
        tags = [(256, 4, [self.tw]), (257, 4, [h]), (258, 3, [bits] * n), (259, 3, [self.pack]), (262, 3, [self.tag.get(262, (1,))[0]]),
                (273, 4, [0]), (277, 3, [n]), (278, 4, [h]), (279, 4, [len(raw)]), (284, 3, [1]), (317, 3, [self.guess]), (339, 3, [{"u": 1, "i": 2, "f": 3}[self.type.kind]] * n)]
        if 347 in self.tag:
            tags.append((347, 7, self.tag[347]))
        if 530 in self.tag:
            tags.append((530, 3, list(self.tag[530])))
        tags.sort()
        more, entries, at = b"", b"", 8 + 2 + 12 * len(tags) + 4
        for tag, kind, v in tags:
            data = v if isinstance(v, bytes) else struct.pack(f"{self.e}{len(v)}{'H' if kind == 3 else 'I'}", *v)
            entries += struct.pack(self.e + "HHI", tag, kind, len(v))
            if len(data) <= 4:
                entries += data.ljust(4, b"\0")
            else:
                entries += struct.pack(self.e + "I", at + len(more))
                more += data + b"\0" * (len(data) % 2)
        entries = entries.replace(struct.pack(self.e + "HHII", 273, 4, 1, 0), struct.pack(self.e + "HHII", 273, 4, 1, at + len(more)))
        file = (b"II*\0" if self.e == "<" else b"MM\0*") + struct.pack(self.e + "IH", 8, len(tags)) + entries + b"\0\0\0\0" + more + raw
        im = Image.open(io.BytesIO(file))
        a = np.asarray(im.convert("RGB") if im.mode in ("YCbCr", "P") else im)
        return a.reshape(h, self.tw, -1)

    def window(self, c0, r0, c1, r1):
        """Columns c0 to c1, rows r0 to r1, all bands; what lies outside is zero."""
        out = np.zeros((r1 - r0, c1 - c0, self.bands), self.type.newbyteorder("="))
        across = -(-self.w // self.tw)
        down = -(-self.h // self.th)
        want = []
        for band in range(self.bands if self.apart else 1):
            for j in range(max(r0, 0) // self.th, min(-(-r1 // self.th), down)):
                for i in range(max(c0, 0) // self.tw, min(-(-c1 // self.tw), across)):
                    k = band * across * down + j * across + i
                    if self.long[k]:
                        want.append((self.at[k], self.long[k], band, j, i))
        want.sort()
        if sum(w[1] for w in want) > 600e6:
            raise SystemExit(f"{self.name}: this window is {sum(w[1] for w in want) / 1e6:.0f} MB; make land_m smaller")
        k = 0
        while k < len(want):
            # Neighbours together, one request at a time: these servers are for everybody.
            m = k
            while m + 1 < len(want) and want[m + 1][0] - (want[m][0] + want[m][1]) < 200_000 and want[m + 1][0] + want[m + 1][1] - want[k][0] < 12e6:
                m += 1
            start = want[k][0]
            data = self.read(start, want[m][0] + want[m][1] - start)
            for at, long, band, j, i in want[k : m + 1]:
                h = self.th if self.tiled else min(self.th, self.h - j * self.th)
                a = self.piece(data[at - start : at - start + long], h)
                y, x = j * self.th, i * self.tw
                ya, yb, xa, xb = max(y, r0), min(y + h, r1), max(x, c0), min(x + self.tw, c1)
                part = a[ya - y : yb - y, xa - x : xb - x]
                if self.apart:
                    out[ya - r0 : yb - r0, xa - c0 : xb - c0, band] = part[..., 0]
                else:
                    out[ya - r0 : yb - r0, xa - c0 : xb - c0] = part[..., : self.bands]
            k = m + 1
            if self.remote:
                time.sleep(0.4)
        return out

    def onto(self, grid, place, crs=None, order=1):
        """The picture on another grid (metres round the circuit), softly between its points; nan where it has none."""
        crs = pyproj.CRS.from_user_input(crs) if crs else self.crs
        if crs is None:
            raise SystemExit(f'{self.name}: does not say its coordinate system: write it into the recipe, for example crs = "EPSG:2154"')
        turn = pyproj.Transformer.from_crs(place.crs, crs, always_xy=True)
        jj, ii = np.mgrid[0 : grid.h, 0 : grid.w]
        xy = grid.metres(np.stack([ii, jj], -1))
        x, y = turn.transform(xy[..., 0], xy[..., 1])
        col, row = (x - self.x0) / self.dx - 0.5, (y - self.y0) / self.dy - 0.5
        c0, r0, c1, r1 = int(np.floor(col.min())) - 2, int(np.floor(row.min())) - 2, int(np.ceil(col.max())) + 3, int(np.ceil(row.max())) + 3
        if c1 < 0 or r1 < 0 or c0 > self.w or r0 > self.h:
            return None
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, self.w), min(r1, self.h)
        a = self.window(c0, r0, c1, r1).astype("f4")
        if self.none is not None:
            a[a == np.float32(self.none)] = np.nan
        off = (col < -0.5) | (row < -0.5) | (col > self.w - 0.5) | (row > self.h - 0.5)
        out = []
        for k in range(self.bands):
            v = map_coordinates(a[..., k], [row - r0, col - c0], order=order, mode="nearest", output=np.float32)
            v[off] = np.nan
            out.append(v)
        return np.stack(out, 2)

    def cell_m(self, place):
        """How many metres one of its points is wide."""
        if self.crs is not None and self.crs.is_geographic:
            return abs(self.dy) * 111_200
        return abs(self.dy)


# --- the world's heights ---------------------------------------------------------------------------------------------
WORLD = {"what": "Heights: Copernicus GLO-30, (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA",
         "licence": "Copernicus DEM licence: free use with this notice"}


def world_heights(grid, place):
    """The 30 m heights of the whole world: roofs and tree tops are in them, and nothing smaller than a hill can be trusted."""
    corners = grid.metres(np.array([[0, 0], [grid.w, 0], [0, grid.h], [grid.w, grid.h]]))
    lon, lat = place.to_degrees.transform(corners[:, 0], corners[:, 1])
    out = np.full((grid.h, grid.w), np.nan, "f4")
    for a in range(int(np.floor(lat.min())), int(np.floor(lat.max())) + 1):
        for b in range(int(np.floor(lon.min())), int(np.floor(lon.max())) + 1):
            name = f"Copernicus_DSM_COG_10_{'S' if a < 0 else 'N'}{abs(a):02}_00_{'W' if b < 0 else 'E'}{abs(b):03}_00_DEM"
            z = Tiff(f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif").onto(grid, place)
            if z is not None:
                out = np.where(np.isfinite(z[..., 0]), z[..., 0], out)
    return out


# --- pictures from above ---------------------------------------------------------------------------------------------
SATELLITES = {
    # Asked by place at a public archive; grey of 2 m and three colours of 8 m.
    "cbers4a": {"ask": "https://data.inpe.br/bdc/stac/v1/search", "set": "CB4A-WPM-L4-DN-1", "grey": "BAND0", "colours": ["BAND3", "BAND2", "BAND1"], "cell": 2.0,
                "what": "Picture: CBERS-4A WPM, 2 m, credit INPE", "licence": "CC BY 4.0"},
}


def lies_off(band, grey, step, cell):
    """How far a colour band lies off the grey picture, metres east and south, and whether that is sure: by their edges, not their
    brightness. A satellite's bands are not laid on each other: painted ground traced from raw colours stands metres beside its place."""
    k = max(1, round(cell / step))
    band, grey, step = band[::k, ::k], grey[::k, ::k], step * k
    edge = lambda v: np.minimum(e := gaussian_gradient_magnitude(v.astype(float), 6 / step), np.percentile(e, 98))
    level = lambda v: v - gaussian_filter(v, 50 / step)
    p, q = level(edge(band)), level(edge(grey))
    rim = np.outer(np.hanning(p.shape[0]), np.hanning(p.shape[1]))
    m = np.fft.irfft2(np.fft.rfft2(p * rim) * np.conj(np.fft.rfft2(q * rim)), p.shape)
    r = round(30 / step)
    near = np.roll(m, (r, r), (0, 1))[: 2 * r + 1, : 2 * r + 1]
    y, x = np.unravel_index(near.argmax(), near.shape)
    if not (0 < y < 2 * r and 0 < x < 2 * r) or near.max() < 6 * np.abs(m).std():
        return 0.0, 0.0, False
    part = lambda l, o, h: 0.5 * (l - h) / (l - 2 * o + h)
    return step * (x - r + part(near[y, x - 1], near[y, x], near[y, x + 1])), step * (y - r + part(near[y - 1, x], near[y, x], near[y + 1, x])), True


def laid_over(first, others, s, grid, place):
    """The mean of several scenes of one place: each saw it through other points, so together they show half a point more, and
    the noise of one goes. Each is laid on the first to a tenth of a point and gets its light and shade."""
    out, count = first.copy(), 1
    for f in others:
        v = Tiff(f["assets"][s["grey"]]["href"]).onto(grid, place, order=3)
        if v is None or (np.nan_to_num(v[..., 0]) <= 0).mean() > 0.02:
            print(f"  {f['id']}: does not cover the whole place, left out")
            continue
        v, east, south = np.nan_to_num(v[..., 0]), 0.0, 0.0
        for _ in range(3):
            at = move(v, (-south / grid.cell, -east / grid.cell), order=3, mode="nearest")
            e, d, sure = lies_off(at, first, grid.cell, s["cell"])
            east, south = east + e, south + d
        if not sure:
            print(f"  {f['id']}: finds no hold on the first, left out")
            continue
        at = move(v, (-south / grid.cell, -east / grid.cell), order=3, mode="nearest")
        a, b = np.polyfit(at[::4, ::4].ravel(), first[::4, ::4].ravel(), 1)
        print(f"  {f['id']}: lay {east:.1f} m east, {south:.1f} m south of the first; laid on it, alike to {100 * np.corrcoef(at[::4, ::4].ravel(), first[::4, ::4].ravel())[0, 1]:.0f} %")
        out, count = out + a * at + b, count + 1
    return out / count, count - 1


def satellite(name, scene, grid, place):
    """(picture, scene) out of the archive: the wanted scene, or the newest one that covers the place without cloud."""
    s = SATELLITES.get(name)
    if not s:
        raise SystemExit(f"photo: no satellite '{name}'; known: {', '.join(SATELLITES)}")
    lon, lat = place.to_degrees.transform(*grid.metres(np.array([[0, grid.h], [grid.w, 0]])).T)
    ask = urllib.parse.urlencode({"collections": s["set"], "bbox": ",".join(f"{v:.5f}" for v in (lon.min(), lat.min(), lon.max(), lat.max())), "limit": 100})
    found = json.loads(get(f"{s['ask']}?{ask}"))["features"]
    found = [f for f in found if s["grey"] in f["assets"]]
    if not found:
        raise SystemExit("photo: this satellite has no picture of this place; see surveys.toml and references/data.md for other sources")
    print("scenes:", ", ".join(f["id"] for f in found[:12]), f"and {len(found) - 12} more" if len(found) > 12 else "")
    # Several scenes: the first gives colours and place, the grey ones of the others are laid on it.
    scene, *others = scene if isinstance(scene, list) else [scene]
    others = [f for name in others for f in found if f["id"] == name]
    if scene:
        found = [f for f in found if f["id"] == scene]
        if not found:
            raise SystemExit(f"photo: no scene '{scene}' here")
    for f in found[:4]:
        grey = Tiff(f["assets"][s["grey"]]["href"]).onto(grid, place, order=3)
        full = np.zeros(1) if grey is None else np.nan_to_num(grey[..., 0])
        if (full <= 0).mean() > 0.02:
            print(f"{f['id']}: does not cover the whole place")
            continue
        # Cloud is as bright as white paint, but there is much of it.
        if (full > 2.6 * np.median(full)).mean() > 0.05 and not scene:
            print(f"{f['id']}: looks cloudy")
            continue
        bands = [Tiff(f["assets"][b]["href"]).onto(grid, place)[..., 0] for b in s["colours"]]
        for i, b in enumerate(bands):
            e, d, sure = lies_off(b, full, grid.cell, s["cell"])
            print(f"  {('red', 'green', 'blue')[i]} lay {e:.1f} m east, {d:.1f} m south of the grey picture" + ("; put right" if sure else "; NOT SURE, left as it is: look at coloured edges"))
            if sure:
                bands[i] = move(b, (-d / grid.cell, -e / grid.cell), order=1, mode="nearest")
        mean = np.maximum(sum(bands) / 3, 1)
        full, more = laid_over(full, others, s, grid, place)
        rgb = np.stack([b * full / mean for b in bands], 2)
        # Each colour by itself: the haze lies most on the blue one.
        lo, hi = np.percentile(rgb, [0.5, 99.0], axis=(0, 1))
        rgb = np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.8 * 235
        return rgb.astype("f4"), f["id"] + (f" and {more} more" if more else ""), s
    raise SystemExit("photo: the newest scenes are cloudy or cover only a part: choose one by name in the recipe, scene = \"..\"")


AERIALS = {
    # Aerial photos asked by place and year at a public archive; `key` is where it hands out its free passes.
    "naip": {"ask": "https://planetarycomputer.microsoft.com/api/stac/v1/search", "set": "naip", "key": "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip", "file": "image", "cell": 0.6,
             "what": "Picture: aerial photo, National Agriculture Imagery Program (NAIP), USDA", "licence": "public domain (US government work); name USDA as source"},
}


def aerial(photo, grid, place):
    """(picture, day, about) out of an archive of aerial photos: the sheets of the wanted year, or of the newest one, side by side."""
    a = AERIALS.get(photo["aerial"])
    if not a:
        raise SystemExit(f"photo: no archive '{photo['aerial']}'; known: {', '.join(AERIALS)}")
    lon, lat = place.to_degrees.transform(*grid.metres(np.array([[0, grid.h], [grid.w, 0]])).T)
    ask = urllib.parse.urlencode({"collections": a["set"], "bbox": ",".join(f"{v:.5f}" for v in (lon.min(), lat.min(), lon.max(), lat.max())), "limit": 100})
    sheets = [f for f in json.loads(get(f"{a['ask']}?{ask}"))["features"] if a["file"] in f["assets"]]
    years = sorted({int(f["properties"]["datetime"][:4]) for f in sheets}, reverse=True)
    if not years:
        raise SystemExit("photo: this archive has no photo of this place")
    print("photos of the years", ", ".join(map(str, years)))
    year = int(photo.get("year", years[0]))
    if year not in years:
        raise SystemExit(f"photo: this archive has none of {year} here")
    sheets = sorted((f for f in sheets if int(f["properties"]["datetime"][:4]) == year), key=lambda f: f["id"])
    word = json.loads(get(a["key"]))["token"]
    out = np.full((grid.h, grid.w, 3), np.nan, "f4")
    for f in sheets:
        one = Tiff(f"{f['assets'][a['file']]['href']}?{word}").onto(grid, place)
        if one is not None:
            one = np.where((one[..., :3].max(2) > 0)[..., None], one[..., :3], np.nan)
            out = np.where(np.isfinite(out), out, one)
    if np.isnan(out[..., 0]).mean() > 0.02:
        raise SystemExit(f"photo: the sheets of {year} do not cover the whole place")
    return np.nan_to_num(out), sheets[0]["properties"]["datetime"][:10], a


def shows(photo, place, lap):
    """Does a map server have a picture of this lap? Small ones at three places of it: yes, no, or None if it does not answer."""
    turn, got = pyproj.Transformer.from_crs(place.crs, 3857, always_xy=True), []
    for p in lap[[0, len(lap) // 3, 2 * len(lap) // 3]]:
        x, y = turn.transform(*p)
        try:
            got.append(np.asarray(Image.open(io.BytesIO(get(asked(photo, (x - 100, y - 100, x + 100, y + 100), 128, 128), tries=1, wait=15))).convert("L")).std() > 3)
        except (SystemExit, OSError):
            continue
    return bool(np.mean(got) > 0.6) if got else None


def asked(photo, box, n, m):
    ask = {"SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0", "LAYERS": photo["layer"], "STYLES": photo.get("style", ""), "CRS": "EPSG:3857",
           "BBOX": ",".join(f"{v:.2f}" for v in box), "WIDTH": n, "HEIGHT": m, "FORMAT": "image/jpeg"}
    return photo["wms"] + ("&" if "?" in photo["wms"] else "?") + urllib.parse.urlencode(ask)


def map_server(photo, grid, place):
    """An aerial photo from an open map server (WMS), piece by piece."""
    turn = pyproj.Transformer.from_crs(place.crs, 3857, always_xy=True)
    back = grid.metres(np.array([[0, 0], [grid.w, 0], [0, grid.h], [grid.w, grid.h]]))
    x, y = turn.transform(back[:, 0], back[:, 1])
    stretch = (x.max() - x.min()) / (back[:, 0].max() - back[:, 0].min())
    cell = max(float(photo.get("cell_m", 0.25)), grid.cell) * stretch
    w, h = int(np.ceil((x.max() - x.min()) / cell)), int(np.ceil((y.max() - y.min()) / cell))
    im = np.zeros((h, w, 3), "u1")
    part = 1500
    many, done, blank = -(-h // part) * -(-w // part), 0, 0
    print(f"photo: {many} pieces from {photo['wms'].split('/')[2]}")
    for j in range(0, h, part):
        for i in range(0, w, part):
            n, m = min(part, w - i), min(part, h - j)
            box = (x.min() + i * cell, y.max() - (j + m) * cell, x.min() + (i + n) * cell, y.max() - j * cell)
            data = get(asked(photo, box, n, m), tries=3, who="the picture server")
            try:
                im[j : j + m, i : i + n] = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            except OSError:
                raise SystemExit("photo: the map server did not send a picture but: " + data[:300].decode("utf-8", "replace"))
            done += 1
            blank += im[j : j + m, i : i + n].std() < 3
            if done == blank == 3:
                raise SystemExit("photo: the first three pieces are empty: this server has no picture here")
            if done % 5 == 0 or done == many:
                print(f"  {done} of {many}")
            time.sleep(0.2)
    if im.std() < 3:
        raise SystemExit("photo: the map server's picture is empty here")

    def colours(xy):
        px, py = turn.transform(xy[..., 0], xy[..., 1])
        q = [(y.max() - py) / cell - 0.5, (px - x.min()) / cell - 0.5]
        return np.stack([map_coordinates(im[..., k], q, order=1, mode="nearest", output=np.float32) for k in range(3)], -1)

    return in_rows(grid, colours)


def photo_file(photo, grid, place):
    """An open aerial photo in a file: a GeoTIFF, or any picture with a world file (.jgw, .pgw) or with box = [west, south, east, north]."""
    file = Path(photo["file"]).expanduser()
    if not file.is_file():
        raise SystemExit(f"photo: no file {file}")
    if file.suffix.lower() in (".tif", ".tiff") and "box" not in photo:
        im = Tiff(file).onto(grid, place, photo.get("crs"))
        if im is None:
            raise SystemExit(f"{file.name}: lies somewhere else")
        im = np.nan_to_num(im[..., :3] if im.shape[2] >= 3 else np.repeat(im[..., :1], 3, 2))
        return im if im.max() < 256 else im / np.percentile(im, 99.5) * 255
    Image.MAX_IMAGE_PIXELS = 600_000_000
    im = np.asarray(Image.open(file).convert("RGB"))
    if "crs" not in photo:
        raise SystemExit(f'{file.name}: write its coordinate system into the recipe, for example crs = "EPSG:25830"')
    turn = pyproj.Transformer.from_crs(place.crs, photo["crs"], always_xy=True)
    if "box" in photo:
        w, s, e, n = photo["box"]
        a, d, c, f = (e - w) / im.shape[1], (s - n) / im.shape[0], w, n
    else:
        world = next((q for x in (".jgw", ".pgw", ".wld") if (q := file.with_suffix(x)).exists()), None)
        if not world:
            raise SystemExit(f"{file.name}: it needs a world file beside it or box = [west, south, east, north] in the recipe")
        a, _, _, d, c, f = (float(v) for v in world.read_text().split())
        c, f = c - a / 2, f - d / 2

    def colours(xy):
        x, y = turn.transform(xy[..., 0], xy[..., 1])
        q = [(y - f) / d - 0.5, (x - c) / a - 0.5]
        return np.stack([map_coordinates(im[..., b], q, order=1, cval=0, output=np.float32) for b in range(3)], -1)

    return in_rows(grid, colours)
