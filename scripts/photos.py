"""photos: open photographs of the place, to LOOK at. What barrier stands where, what the kerbs, stands, pits and trees are like.

Asks Wikimedia Commons, Panoramax and Openverse, and Mapillary and Flickr if there is a key for them in the environment (MAPILLARY_TOKEN,
FLICKR_API_KEY). Keeps small copies in FOLDER/photos, with `photos.json` and numbered sheets sorted by metre of the lap. Pictures that look
all round are set upright and cut into left, ahead and right. What was asked once is not asked again; new words add to what is there, and
a picture keeps its number.

    photos.py turn FOLDER NUMBER TOWARD [WIDE] [LIFT]      another view out of a picture that looks all round: degrees to the right of
                                                           the way of the lap (-90 is left, 180 back), how wide, how far up"""

import concurrent.futures as cf
import hashlib
import html
import io
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from allround import common_up, common_way, goes_to, up_of, upright, view

# Neutral on purpose: nothing about who asks. Wikimedia then allows ten questions a minute; who wants more says who they are in CIRCUIT_AGENT.
AGENT = os.environ.get("CIRCUIT_AGENT", "circuit-photos/1.0")
PACE = {"commons.wikimedia.org": 0.4 if "CIRCUIT_AGENT" in os.environ else 6.3, "api.openverse.org": 1.0, "api.panoramax.xyz": 1.0, "graph.mapillary.com": 0.5, "api.flickr.com": 1.1}
COMMONS = "https://commons.wikimedia.org/w/api.php"
LONG = 1280  # points of a kept picture's longer side
STEP = 50  # one all-round picture for so many metres of the lap
AT_ONE_SPOT = 4  # so many plain ones of the same 60 m
WITHOUT_PLACE = 60
LOOK = "For looking only: what stands there, how high, which colour. Not traced, not used as a texture, no logo and no name copied."

PLACE = """track circuit corner turn bend curve chicane hairpin straight kerb curb barrier fence wall tyre gravel run-off grandstand stand tribune tribuene pit pits box boxes paddock building tower
bridge gantry entrance panorama aerial view overview landscape forest wood tree hill valley virage courbe ligne vue foret batiment tour pont haupttribuene kurve strecke gerade gebaeude
curva recta puente vista torre edificio bosque reta ponte arquibancada circuito""".split()
NO_PLACE = """map maps logo diagram layout svg poster stamp coin medal trophy helmet helmets flag portrait podium interview press autograph signature document plan scheme icon museum engine cockpit steering
newspaper ticket locator badge sticker model toy cap statue bust grenzstein selfie girl girls""".split()


class Silent(Exception):
    """A server refuses or does not answer; the others go on."""


class Asker:
    """One question at a time to each server, at its pace; what was answered is kept."""

    def __init__(self, folder):
        self.kept, self.last, self.lock = folder / "asked", {}, {}
        self.kept.mkdir(parents=True, exist_ok=True)
        self.all = threading.Lock()

    def __call__(self, url, params, head=None, secret=()):
        """`secret`: names of parameters that are a key; they are not kept."""
        host = urllib.parse.urlsplit(url).netloc
        plain = {k: v for k, v in params.items() if k not in secret}
        file = self.kept / (hashlib.sha1(json.dumps([url, plain], sort_keys=True).encode()).hexdigest()[:20] + ".json")
        if file.exists():
            return json.loads(file.read_text())
        with self.all:
            lock = self.lock.setdefault(host, threading.Lock())
        with lock:
            for tried in range(5):
                time.sleep(max(0.0, self.last.get(host, 0) + PACE.get(host, 1.0) - time.time()))
                self.last[host] = time.time()
                try:
                    q = urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers={"User-Agent": AGENT, "Accept": "application/json", **(head or {})})
                    with urllib.request.urlopen(q, timeout=60) as r:
                        answer = json.loads(r.read())
                    fault = answer.get("error") if isinstance(answer, dict) else None
                    if fault:  # Commons says "too busy" in an answer that looks like a good one
                        if tried == 2:
                            raise Silent(f"{host}: {fault.get('info') or fault.get('message') if isinstance(fault, dict) else fault}")
                        time.sleep(6 * (tried + 1))
                        continue
                    file.write_text(json.dumps(answer))
                    return answer
                except urllib.error.HTTPError as e:
                    wait = e.headers.get("Retry-After", "")
                    wait = int(wait) if wait.isdigit() else 5 * (tried + 1)
                    if e.code not in (429, 502, 503, 504) or wait > 90 or tried == 4:
                        why = {401: "it wants a key", 403: "it refuses", 429: f"it has had enough questions for now, again in {wait} s"}.get(e.code, f"it says {e.code} {e.reason}")
                        raise Silent(f"{host}: {why}") from None
                    time.sleep(wait + 1)
                except (OSError, ValueError) as e:
                    if tried == 2:
                        raise Silent(f"{host} does not answer: {getattr(e, 'reason', e)}") from None
                    time.sleep(3)
        raise Silent(f"{host} does not answer")


class Lap:
    """The road line: metre of the lap, side and way for any place."""

    def __init__(self, recipe, folder):
        from sources import Place, choose_lap

        self.place = Place(recipe["where"], recipe.get("metres"))
        file = folder / "trace.json"
        if file.exists():
            t = json.loads(file.read_text())
            p, self.half = np.array([n["at"] for n in t["nodes"]], float), np.array([max(n["l"], n["r"]) for n in t["nodes"]], float)
        else:
            p = np.asarray(choose_lap(recipe, self.place, folder, say=False)[0], float)
            p = p[:-1] if np.allclose(p[0], p[-1]) else p
            q = np.vstack([p, p[:1]])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            t = np.arange(0, s[-1], 4.0)
            p = np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1)
            start = self.place.line([recipe.get("start", recipe["where"])])[0]
            p = np.roll(p, -int(np.linalg.norm(p - start, axis=1).argmin()), 0)
            self.half = np.full(len(p), 6.0)
        self.p = p
        d = np.roll(p, -1, 0) - p
        self.s = np.r_[0, np.cumsum(np.linalg.norm(d, axis=1))]
        self.long, w = float(self.s[-1]), np.roll(p, -1, 0) - np.roll(p, 1, 0)
        self.way = w / np.linalg.norm(w, axis=1)[:, None]

    def find(self, at):
        """Metre, how far to the right of the middle (left is less than 0), way of the lap there as degrees from north, half the road's width."""
        v = np.asarray(at) - self.p
        i = int(np.hypot(*v.T).argmin())
        w = self.way[i]
        away = float(np.hypot(*v[i]))
        return float(self.s[i]), math.copysign(away, v[i] @ (w[1], -w[0]) or 1), math.degrees(math.atan2(w[0], w[1])) % 360, float(self.half[i])


def bare(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", str(s or "")))).strip()


def words_of(s):
    return set(re.findall(r"[a-z\u00df-\u00ff]{3,}", bare(s).lower()))


def day_of(s):
    m = re.search(r"\b(18|19|20)\d\d(-\d\d-\d\d)?(T\d\d:\d\d:\d\d)?", str(s or ""))
    return m.group(0) if m else ""


def circles(lap, ask, most=500, i=0, j=None):
    """Files of Commons near the lap: round the whole of it, and where the server's list is full, round each half, and so on."""
    j = j or len(lap.p)
    p = lap.p[i:j]
    c = (p.min(0) + p.max(0)) / 2
    r = float(np.linalg.norm(p - c, axis=1).max()) + 120
    lon, lat = lap.place.to_degrees.transform(*c)
    got = ask(COMMONS, dict(action="query", format="json", formatversion=2, list="geosearch", gscoord=f"{lat:.5f}|{lon:.5f}", gsradius=round(min(max(r, 10), 10000)), gslimit=most, gsnamespace=6))
    got = {g["pageid"]: g for g in got.get("query", {}).get("geosearch", [])}
    if len(got) >= most and lap.s[j - 1] - lap.s[i] > 300:
        for a, b in ((i, (i + j) // 2), ((i + j) // 2, j)):
            got |= circles(lap, ask, most, a, b)
    return got


def commons(lap, ask, asked):
    near = circles(lap, ask)
    found = {k: dict(at=(g["lat"], g["lon"]), title=g["title"]) for k, g in near.items()}
    # Round ones: a few hundred lie along a ride, one every few metres. Which of them are wanted is known from their places alone.
    rides = {k: g for k, g in found.items() if "apillary" in g["title"]}
    want = [k for k in found if k not in rides]
    want = sorted(want, key=lambda k: -worth(found[k]["title"]))[:250] + thin(lap, rides)
    text = []
    try:
        for phrase in asked:
            q = ask(COMMONS, dict(action="query", format="json", formatversion=2, list="search", srnamespace=6, srsearch=phrase + " filetype:bitmap", srlimit=50, srprop=""))
            text += [g["title"] for g in q.get("query", {}).get("search", [])]
            q = ask(COMMONS, dict(action="query", format="json", formatversion=2, list="search", srnamespace=14, srsearch=phrase, srlimit=6, srprop=""))
            for c in q.get("query", {}).get("search", []):
                if words_of(phrase) <= words_of(c["title"]):
                    q = ask(COMMONS, dict(action="query", format="json", formatversion=2, list="categorymembers", cmtitle=c["title"], cmtype="file", cmlimit=200))
                    text += [g["title"] for g in q.get("query", {}).get("categorymembers", [])]
    except Silent as e:  # its search by words is often busy, its map is not
        print(f"  commons: the search by words stopped, {e}. The same command later asks for the rest")
    here = {g["title"] for g in found.values()}
    text = sorted({t for t in text if t not in here and "apillary" not in t and t.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))}, key=lambda t: (-worth(t), t))[:150]
    out = []
    for k, piece in [("pageids", want[i : i + 50]) for i in range(0, len(want), 50)] + [("titles", text[i : i + 50]) for i in range(0, len(text), 50)]:
        q = ask(COMMONS, {**dict(action="query", format="json", formatversion=2, prop="imageinfo|coordinates|revisions", colimit=50, rvprop="content", rvslots="main",
                                 iiprop="url|size|mime|extmetadata", iiurlwidth=LONG, iiextmetadatafilter="Artist|LicenseShortName|DateTimeOriginal|ImageDescription|Categories"), k: "|".join(map(str, piece))})
        for g in q.get("query", {}).get("pages", []):
            if not g.get("imageinfo"):
                continue
            i, note = g["imageinfo"][0], g.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("content", "")
            if i.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
                continue
            m, c = {a: bare(b["value"]) for a, b in i.get("extmetadata", {}).items()}, (g.get("coordinates") or [{}])[0]
            turn = re.search(r"heading:\s*([\d.]+)", note)
            title = re.sub(r"^File:|\.\w+$", "", g["title"])
            own = re.search(r"apillary\b.*?\((\d+)(?:,| at) ([\w-]+)\)", title)  # picture and ride
            taken = re.search(r"\d{4}-\d\d-\d\dT[\d:]+", note) or re.search(r"(\d{4}-\d\d-\d\d)[ T_](\d\d)H(\d\d)M(\d\d)", title)
            taken = taken and (taken[0] if not taken.re.groups else f"{taken[1]}T{taken[2]}:{taken[3]}:{taken[4]}")
            round_ = "Pano360" in note or ("360" in m.get("Categories", "") and i["width"] == 2 * i["height"])
            small = i.get("thumburl", i["url"])
            if "/thumb/" not in small:  # smaller than asked for: the server hands out whole files only very rarely, small copies in its own sizes always
                size, (head, tail) = next((v for v in (960, 500) if v < i["width"]), 0), small.split("?")[0].split("/commons/", 1)
                if not size:
                    continue
                small = f"https://thumb.wikimedia.org/wikipedia/commons/thumb/{tail}/{size}px-{tail.rsplit('/', 1)[1]}"
            out.append(dict(key="commons:" + g["title"], other="mapillary:" + own[1] if own else None, ride=own[2] if own else None, title=title, page=i["descriptionurl"], by=m.get("Artist", ""), licence=m.get("LicenseShortName", ""),
                            day=day_of(taken if own and taken else m.get("DateTimeOriginal")),
                            at=(c["lat"], c["lon"]) if c else None, turn=float(turn[1]) if turn else None, round=round_, w=i["width"], h=i["height"], file=re.sub(r"/\d+px-", "/3840px-", small) if round_ and i["width"] > 3840 else small,
                            small=small, words=f"{m.get('ImageDescription', '')} {m.get('Categories', '')}"))
    return out


def thin(lap, rides, step=STEP, more=8):
    """Of rides one picture every `step` metres on or beside the road, and some that follow each other, to find out how the camera hung."""
    rows = []
    for k, g in rides.items():
        m, side, _, half = lap.find(lap.place.line([g["at"]])[0])
        if abs(side) < half + 25:
            rows.append((m, abs(side), k))
    keep = {}
    for m, side, k in rows:
        c = int(m // step)
        best = keep.get(c)
        if best is None or (side + abs(m - (c + 0.5) * step), k) < best:
            keep[c] = (side + abs(m - (c + 0.5) * step), k)
    out = [k for _, k in keep.values()]
    rows.sort()
    near = [(a[2], b[2]) for a, b in zip(rows, rows[1:]) if 2.5 < b[0] - a[0] < 9]
    for a, b in near[:: max(1, len(near) // more)][:more]:
        out += [a, b]
    return list(dict.fromkeys(out))


def box_of(lap, more=60.0):
    lo, hi = lap.p.min(0) - more, lap.p.max(0) + more
    lon, lat = lap.place.to_degrees.transform([lo[0], hi[0], lo[0], hi[0]], [lo[1], lo[1], hi[1], hi[1]])
    return min(lon), min(lat), max(lon), max(lat)


def panoramax(lap, ask, asked):
    q = ask("https://api.panoramax.xyz/api/search", dict(bbox=",".join(f"{v:.5f}" for v in box_of(lap)), limit=1000))
    all_ = {f["id"]: f for f in q.get("features", [])}
    want = thin(lap, {k: dict(at=f["geometry"]["coordinates"][1::-1]) for k, f in all_.items()}, more=4)
    out = []
    for k in want:
        f = all_[k]
        p, x = f["properties"], f.get("assets", {})
        whole = (p.get("pers:interior_orientation") or {}).get("field_of_view") == 360
        lon, lat = f["geometry"]["coordinates"][:2]
        out.append(dict(key="panoramax:" + k, ride=f.get("collection"), title=p.get("original_file:name", k), page=f"https://api.panoramax.xyz/#focus=pic&pic={k}", by=", ".join(v["name"] for v in f.get("providers", [])[-1:]),
                        licence=p.get("license", ""), day=str(p.get("datetime", ""))[:19], at=(lat, lon), turn=p.get("view:azimuth"), round=whole, w=2048, h=1024, file=x[("hd" if whole and "hd" in x else "sd")]["href"], small=x["sd"]["href"], words="street"))
    return out


def openverse(lap, ask, asked):
    out = []
    for phrase in asked[:4]:  # without a key it answers ten questions a day
        q = ask("https://api.openverse.org/v1/images/", dict(q=phrase, page_size=20, mature="false"))
        for g in q.get("results", []):
            title, other = bare(g.get("title")), None
            if g.get("source") == "flickr":
                other = "flickr:" + (re.findall(r"/photos/[^/]+/(\d+)", g.get("foreign_landing_url") or "") or [""])[0]
            out.append(dict(key="openverse:" + g["id"], other=other, title=title, page=g.get("foreign_landing_url") or g["detail_url"], by=bare(g.get("creator")), licence=f"CC {g.get('license', '').upper()} {g.get('license_version') or ''}".strip(),
                            day="", at=None, turn=None, round=False, w=g.get("width") or 1024, h=g.get("height") or 768, file=g["url"], small=g["url"], words=" ".join(t["name"] for t in g.get("tags") or [])))
    return out


def mapillary(lap, ask, asked):
    key = os.environ["MAPILLARY_TOKEN"]
    w, s, e, n = box_of(lap)
    found = {}
    # It answers for boxes of less than a hundredth of a square degree, and at most 2000 pictures each.
    for a in np.arange(w, e, 0.02):
        for b in np.arange(s, n, 0.02):
            q = ask("https://graph.mapillary.com/images", dict(bbox=f"{a:.5f},{b:.5f},{min(a + 0.02, e):.5f},{min(b + 0.02, n):.5f}", limit=2000, fields="id,captured_at,computed_compass_angle,compass_angle,computed_geometry,geometry,is_pano,creator,sequence,width,height,thumb_2048_url"), head={"Authorization": "OAuth " + key})
            for g in q.get("data", []):
                lon, lat = (g.get("computed_geometry") or g["geometry"])["coordinates"]
                found[g["id"]] = g | dict(at=(lat, lon))
    out = []
    for k in thin(lap, found):
        g = found[k]
        out.append(dict(key="mapillary:" + k, ride=g.get("sequence"), title=k, page=f"https://www.mapillary.com/app/?pKey={k}", by=(g.get("creator") or {}).get("username", ""), licence="CC BY-SA 4.0", day=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(g["captured_at"] / 1000)),
                        at=g["at"], turn=g.get("computed_compass_angle", g.get("compass_angle")), round=bool(g.get("is_pano")), w=g.get("width", 2048), h=g.get("height", 1024), file=g["thumb_2048_url"], small=g["thumb_2048_url"], words="street"))
    return out


FLICKR = {1: "CC BY-NC-SA 2.0", 2: "CC BY-NC 2.0", 3: "CC BY-NC-ND 2.0", 4: "CC BY 2.0", 5: "CC BY-SA 2.0", 6: "CC BY-ND 2.0", 7: "no known copyright", 8: "US government", 9: "CC0", 10: "public domain"}


def flickr(lap, ask, asked):
    w, s, e, n = box_of(lap)
    out = []
    for more in [dict(bbox=f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}", has_geo=1, min_upload_date="2004-01-01")] + [dict(text=t) for t in asked]:
        q = ask("https://api.flickr.com/services/rest/", dict(method="flickr.photos.search", api_key=os.environ["FLICKR_API_KEY"], format="json", nojsoncallback=1, license=",".join(map(str, FLICKR)), content_type=1, per_page=250, sort="relevance",
                                                                 extras="license,date_taken,owner_name,geo,tags,url_l", **more), secret=("api_key",))
        if q.get("stat") == "fail":
            raise Silent(f"api.flickr.com: {q.get('message')}")
        for g in q.get("photos", {}).get("photo", []):
            if g.get("url_l"):
                at = (float(g["latitude"]), float(g["longitude"])) if float(g.get("latitude") or 0) else None
                out.append(dict(key="flickr:" + g["id"], title=bare(g["title"]), page=f"https://www.flickr.com/photos/{g['owner']}/{g['id']}", by=g.get("ownername", ""), licence=FLICKR.get(int(g["license"]), "?"), day=g.get("datetaken", "")[:10], at=at, turn=None,
                                round=False, w=int(g.get("width_l") or 1024), h=int(g.get("height_l") or 768), file=g["url_l"], small=g["url_l"], words=g.get("tags", "")))
    return out


def worth(title, more=""):
    """Does it sound like a picture of a place?"""
    t, m = words_of(title), words_of(more)
    return 3 * len(t & set(PLACE)) + min(len(m & set(PLACE)), 3) - 6 * len(t & set(NO_PLACE)) - 2 * min(len(m & {"portrait", "logos", "helmets", "maps", "podium"}), 2)


def drawn_not_taken(im):
    """A map, a logo, a scan: a large part of it is one single colour."""
    a = np.asarray(im.convert("RGB").resize((160, 120), Image.NEAREST)).reshape(-1, 3) >> 2
    return np.unique(a, axis=0, return_counts=True)[1].max() > 0.3 * len(a)


def print_of(im):
    a = np.asarray(im.convert("L").resize((9, 8), Image.BOX), int)
    return (a[:, 1:] > a[:, :-1]).ravel()


class Loader:
    """Pictures, two at a time from one server. When it says "too many", all wait together. What came stays in `loaded`, so a run that was stopped goes on where it was."""

    def __init__(self, folder):
        self.kept, self.rest, self.lock, self.refused = folder / "loaded", {}, threading.Lock(), {}
        self.kept.mkdir(exist_ok=True)

    def one(self, url, most=LONG):
        file = self.kept / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}.jpg"
        if file.exists():
            return Image.open(file).convert("RGB")
        host = urllib.parse.urlsplit(url).netloc
        for tried in range(6):
            with self.lock:
                wait = self.rest.get(host, 0) - time.time()
                if self.refused.get(host, 0) > 12:
                    return None  # it will not have us today
            if wait > 0:
                time.sleep(wait)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=30) as r:
                    im = ImageOps.exif_transpose(Image.open(io.BytesIO(r.read(40_000_000)))).convert("RGB")
                im.thumbnail((most, most), Image.LANCZOS)
                im.save(file, quality=88)
                self.refused[host] = 0
                return im
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503):
                    return None
                wait = e.headers.get("Retry-After", "")
                wait = int(wait) if wait.isdigit() else 5
                with self.lock:
                    self.refused[host] = self.refused.get(host, 0) + 1
                    self.rest[host] = max(self.rest.get(host, 0), time.time() + min(wait, 30) + 1)
                if wait > 60:
                    return None
            except (OSError, ValueError, Image.DecompressionBombError):
                time.sleep(1)
                if tried:
                    return None
        return None

    def all(self, urls, what, most=LONG):
        """One after the other in their order, None for what did not come; says how far it is every now and then."""
        said = time.time()
        with cf.ThreadPoolExecutor(2) as pool:
            for k, im in enumerate(pool.map(lambda u: self.one(u, most), urls)):
                if time.time() - said > 20:
                    said = time.time()
                    print(f"    {what}: {k} of {len(urls)}")
                yield im


def hung(rides, lap):
    """For each ride how its camera hung: the turn that sets it upright, and what is to be added to the direction it says."""
    out = {}
    for ride, group in rides.items():
        group.sort(key=lambda g: g["day"])
        flat = {g["key"]: g["image"] for g in group}
        ups = [up_of(im) for im in list(flat.values())[:: max(1, len(flat) // 60)]]
        turn = upright(common_up(ups))
        if turn[1, 1] > math.cos(math.radians(6)):
            turn = np.eye(3)  # upright already, as most services give them
        ways = []
        for a, b in zip(group, group[1:]):
            pa, pb = (lap.place.line([g["at"]])[0] for g in (a, b))
            if 2 < np.hypot(*(pb - pa)) < 60 and a["turn"] is not None and len(ways) < 150:
                ways.append((math.degrees(math.atan2(*(pb - pa))) - a["turn"], goes_to(flat[a["key"]], flat[b["key"]], turn)))
        add, agree = common_way(ways)
        out[ride] = dict(turn=turn.round(5).tolist(), add=round(add, 1), sure=round(agree, 2))
    return out


def look_again(out, rows, lap):
    """A ride whose direction few neighbours could not tell: ask all its kept pictures, and cut its strips anew."""
    rides = {}
    for g in rows:
        if g["round"] and not g.get("way_sure"):
            rides.setdefault(g["ride"], []).append(g | {"image": Image.open(out / g["whole"]).resize((1440, 720))})
    how = hung(rides, lap)
    for g in rows:
        if g["round"] and how.get(g["ride"], {}).get("sure"):
            h = how[g["ride"]]
            g.update(upright=h["turn"], add=h["add"], way_sure=h["sure"])
            strip(Image.open(out / g["whole"]), g, g["way"] - (g["turn"] or 0) - g["add"]).save(out / g["file"], quality=88)


def strip(im, g, toward):
    """Left, ahead and right of a round picture, side by side; `toward`: the way of the lap, to the right of the picture's upright middle."""
    turn = np.array(g["upright"])
    out = Image.new("RGB", (1620, 400))
    for k, (a, wide, size) in enumerate(((-70, 88, 560), (0, 70, 484), (70, 88, 560))):
        out.paste(view(im, turn, toward + a, wide, (size, 400), 2), ((0, 568, 1060)[k], 0))
    return out


def font(size):
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def sheets(folder, rows):
    """Numbered sheets: the round ones, one below the other along the lap; the plain ones by metre, then those without a place."""
    for old in folder.glob("sheet_*.jpg"):
        old.unlink()
    made, big, small = [], font(20), font(14)

    def label(d, at, g, wide, say):
        d.rectangle((at[0], at[1], at[0] + wide, at[1] + 26), fill=(20, 20, 20))
        d.text((at[0] + 5, at[1] + 2), str(g["number"]), fill=(255, 220, 60), font=big)
        d.text((at[0] + 58, at[1] + 6), say, fill="white", font=small)

    long = sorted((g for g in rows if g["round"]), key=lambda g: g["metre"])
    for i in range(0, len(long), 4):
        part = long[i : i + 4]
        im = Image.new("RGB", (1620, 428 * len(part)), "black")
        d = ImageDraw.Draw(im)
        for k, g in enumerate(part):
            im.paste(Image.open(folder / g["file"]), (0, 428 * k + 28))
            label(d, (0, 428 * k), g, 1620, f"metre {g['metre']}    left | ahead | right as the lap goes    {g['day'][:10]}  {g['side']}" + ("" if g.get("way_sure") else "    the direction is only what the camera said"))
        name = f"sheet_lap_{part[0]['metre']:05d}.jpg"
        im.save(folder / name, quality=86)
        made.append(name)
    flat = sorted((g for g in rows if not g["round"]), key=lambda g: (g["metre"] is None, g["metre"] or 0, g["number"]))
    for i in range(0, len(flat), 16):
        part = flat[i : i + 16]
        im = Image.new("RGB", (1600, 326 * -(-len(part) // 4)), "black")
        d = ImageDraw.Draw(im)
        for k, g in enumerate(part):
            x, y = 400 * (k % 4), 326 * (k // 4)
            p = ImageOps.contain(Image.open(folder / g["file"]), (396, 298))
            im.paste(p, (x + (396 - p.width) // 2, y + 27))
            where = "no place" if g["metre"] is None else f"{g['metre']} m {g['side']}" + (f", {g['looks']}" if g.get("looks") else "")
            label(d, (x, y), g, 396, f"{where}  {g['day'][:4]}  {g['title'][:22]}")
        name = f"sheet_photos_{i // 16 + 1:02d}.jpg"
        im.save(folder / name, quality=86)
        made.append(name)
    return made


def seen(lap, g):
    """Place on the map, metre, side and where it looks."""
    if not g["at"]:
        return dict(place=None, metre=None, side=None, looks=None)
    p = lap.place.line([g["at"]])[0]
    m, side, way, half = lap.find(p)
    where = "on the road" if abs(side) <= half else f"{abs(side) - half:.0f} m {'right' if side > 0 else 'left'}"
    looks = None
    if g.get("turn") is not None and not g["round"]:
        a = (g["turn"] - way + 180) % 360 - 180
        looks = "looks " + ("ahead" if abs(a) < 45 else "back" if abs(a) > 135 else "right" if a > 0 else "left")
    return dict(place=[round(float(v), 1) for v in p], metre=int(m), side=where, looks=looks, way=round(way, 1), aside=abs(side))


def photos(recipe, folder, ask=None, lap=None):
    """`ask`: words to look for, several phrases with ; between them, or a list. `lap`: another road than the recipe's, with what Lap has (and `spans`, where its metres begin elsewhere than at 0)."""
    phrases = [t.strip() for t in (ask.split(";") if isinstance(ask, str) else ask or []) if t.strip()]
    out = folder / "photos"
    (out / "round").mkdir(parents=True, exist_ok=True)
    lap, asker, file = lap or Lap(recipe, folder), Asker(out), out / "photos.json"
    before = json.loads(file.read_text()) if file.exists() else []
    print(f"lap {lap.long:.0f} m; looking for open pictures along it" + (f" and by the words {phrases}" if phrases else "; with --ask \"words\" also by words"))
    services = dict(commons=commons, panoramax=panoramax, openverse=openverse)
    for name, key, what in (("mapillary", "MAPILLARY_TOKEN", mapillary), ("flickr", "FLICKR_API_KEY", flickr)):
        if os.environ.get(key):
            services[name] = what
        else:
            print(f"  {name}: not asked, there is no {key} in the environment")
    found = []
    with cf.ThreadPoolExecutor(len(services)) as pool:
        for name, work in {n: pool.submit(f, lap, asker, phrases) for n, f in services.items()}.items():
            try:
                got = work.result()
                print(f"  {name}: {len(got)} to choose from")
                found += [g | {"from": name} for g in got]
            except Silent as e:
                print(f"  {name}: nothing. {e}")
            except (KeyError, TypeError, IndexError, AttributeError) as e:
                print(f"  {name}: its answer has changed its form ({type(e).__name__}: {e}); left out")
    loader = Loader(out)
    have, one = {k for g in before for k in (g["key"], g.get("other"), g["page"]) if k}, []
    for g in found:
        if not have & {g["key"], g.get("other"), g["page"]} and (g["round"] or min(g["w"], g["h"]) >= 400) and g["w"] < 6 * g["h"] and g["h"] < 3 * g["w"]:
            have |= {k for k in (g["key"], g.get("other"), g["page"]) if k}
            one.append(g | seen(lap, g))
    print(f"  {len(one)} new ones, {len(found) - len(one)} left out as doubles or too small")

    # The round ones: everything small first, to find out how the cameras hung.
    all_round = [g for g in one if g["round"] and g["at"]]
    for g, im in zip(all_round, loader.all([g["small"] for g in all_round], "round ones, small")):
        g["image"] = im
    all_round = [g for g in all_round if g["image"] is not None and g["image"].width >= 1.9 * g["image"].height]
    rides = {}
    for g in all_round:
        rides.setdefault(f"{g['from']}:{g.get('ride')}", []).append(g)
    how = hung(rides, lap)
    for g in before:
        if g["round"] and g["ride"] in how and g.get("way_sure"):
            how[g["ride"]] = dict(turn=g["upright"], add=g["add"], sure=g["way_sure"])
    cells, chosen = {int(g["metre"] // STEP) for g in before if g["round"]}, []
    for g in sorted(all_round, key=lambda g: (g["aside"] + abs(g["metre"] % STEP - STEP / 2), g["key"])):
        if int(g["metre"] // STEP) not in cells:
            cells.add(int(g["metre"] // STEP))
            chosen.append(g)

    def keep_round(g, im):
        im = im or g["image"]
        ride = f"{g['from']}:{g.get('ride')}"
        g.update(ride=ride, upright=how[ride]["turn"], add=how[ride]["add"], way_sure=how[ride]["sure"])
        g["whole"] = f"round/{hashlib.sha1(g['key'].encode()).hexdigest()[:12]}.jpg"
        im.save(out / g["whole"], quality=85)
        return strip(im, g, g["way"] - (g["turn"] or 0) - g["add"])

    ready = []
    for g, im in zip(chosen, loader.all([g["file"] for g in chosen], "round ones", 3840)):
        ready.append((g, keep_round(g, im)))
    if chosen:
        print(f"  {len(chosen)} pictures that look all round, one each {STEP} m, cut into left, ahead and right")

    # The plain ones: those that sound like a place first, few of one spot.
    prints = [np.array(g["print"], bool) for g in before if g.get("print")]
    spots, loose, wanted = {}, sum(1 for g in before if g["metre"] is None), []
    for g in before:
        if g["place"] and not g["round"]:
            k = tuple(int(v // 60) for v in g["place"])
            spots[k] = spots.get(k, 0) + 1
    for g in sorted((g for g in one if not g["round"]), key=lambda g: (-worth(g["title"], g["words"]), g["key"])):
        w, k = worth(g["title"], g["words"]), tuple(int(v // 60) for v in g["place"]) if g["place"] else None
        if w < 0 or (g["place"] and g["aside"] > 700) or (k is None and (w < 1 or loose >= WITHOUT_PLACE)) or (k and spots.get(k, 0) >= AT_ONE_SPOT):
            continue
        if k:
            spots[k] = spots.get(k, 0) + 1
        else:
            loose += 1
        wanted.append(g)
    lost = drawn = twice = 0
    for g, im in zip(wanted, loader.all([g["file"] for g in wanted], "plain ones")):
        if im is None:
            lost += 1
            continue
        p = print_of(im)
        if drawn_not_taken(im):
            drawn += 1
        elif any((p != q).sum() <= 5 for q in prints):
            twice += 1
        else:
            prints.append(p)
            g["print"] = p.astype(int).tolist()
            ready.append((g, im))
    print(f"  {len(wanted)} plain ones looked at: {drawn} drawings or maps, {twice} doubles, {lost} that did not load, left out")

    number = max((g["number"] for g in before), default=0)
    rows = before
    for g, im in sorted(ready, key=lambda r: (r[0]["metre"] is None, r[0]["metre"] or 0, r[0]["key"])):
        number += 1
        g["number"], g["picture"], g["file"] = number, g["file"], f"{number:04d}.jpg"
        im.save(out / g["file"], quality=88)
        keep = "number file key other page title by licence day at place metre side turn looks round from ride whole upright add way way_sure print picture".split()
        rows.append({k: g[k] for k in keep if g.get(k) is not None or k in ("metre", "place", "side", "day", "turn")})
    look_again(out, rows, lap)
    file.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    if not rows:
        print("no picture found. Look with a web search of your own, for looking only: references/photos.md")
        return
    if not lost:
        shutil.rmtree(loader.kept)  # each is in its place now
    made = sheets(out, rows)
    lap_ones = sorted(g["metre"] for g in rows if g["metre"] is not None and (g["round"] or abs(float(g["side"].split()[0]) if g["side"][0].isdigit() else 0) < 60))
    holes = []
    for a, b in getattr(lap, "spans", [(0, lap.long)]):
        there = [m for m in lap_ones if a <= m <= b]
        holes += [(a, b) for a, b in zip([int(a), *there], [*there, int(b)]) if b - a > 200]
    print(f"{file}: {len(rows)} pictures, {sum(g['round'] for g in rows)} all round, {sum(g['metre'] is None for g in rows)} without a place")
    print("  no picture near the road from " + ", ".join(f"{a} to {b} m" for a, b in holes) if holes else "  some picture at least every 200 m of the lap")
    print(f"  {len(made)} sheets to look at: {out}/sheet_*.jpg")
    print("  " + LOOK)


def turn(folder, number, toward, wide=90.0, lift=0.0):
    out = Path(folder) / "photos"
    g = next((g for g in json.loads((out / "photos.json").read_text()) if g["number"] == int(number)), None)
    if not g or not g["round"]:
        raise SystemExit(f"{number} is no picture that looks all round")
    im = view(Image.open(out / g["whole"]), np.array(g["upright"]), g["way"] - (g["turn"] or 0) - g["add"] + float(toward), float(wide), (1280, 900), float(lift))
    name = out / f"view_{int(number):04d}_{float(toward):+.0f}.jpg"
    im.save(name, quality=90)
    print(name)


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[1] != "turn":
        raise SystemExit(__doc__)
    turn(*sys.argv[2:])
