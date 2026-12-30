"""One tile cut into pieces for readers: each gets a folder of its own with all that is needed to write down what stands along some hundred metres of road, and nothing else. So the reading can go to many at once, and
to a small model: the pictures are close enough to be read without measuring, the task says every step, and `check.sh` draws what was written over the pictures in seconds. `../references/reading.md` is the task."""

import ast
import json
import multiprocessing
import os
import shutil
import sys
import tomllib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import alike
import along
import photos
import squares
import stock
import strokes
from allround import runs_together, view

LONG = 750  # metres of road for one reader
LOOK, STEP, DOT = 58, 50, 1 / 16  # metres in one close picture, from one to the next, metres a dot: two of them side by side stay under 2000 dots
SEEN = 31.0  # metres to each side
WHOLE = 46.0  # what is no wider than this goes into one picture
VIEW = (960, 540)
VIEWS = (("ahead", 0), ("right", 60), ("behind", 180), ("left", -60))
WORKERS = 4
UNSEEN = """**No photograph shows this piece from the road.** Where this page speaks of photographs take the photo from above for it, and leave out what only they can tell (steps 6 and 8). That something stands there the laser and the photo from
above say; what it is you conclude from its height, its shape (`points` in `narrow.csv`), its place and the map, and then `why` says "guess". What it says nobody can read: `words` stays away. Leave out what neither of them shows, but fill in the posts of an even row.

"""
SINGLE = ("highway", "traffic_sign", "barrier", "power", "man_made", "historic", "railway", "emergency", "advertising", "amenity", "natural", "tourism")  # what the open map calls things that stand by themselves
NOT_SINGLE = ("switch", "junction", "milestone", "turning_circle", "turning_loop", "mini_roundabout", "motorway_junction", "terminal")
TOLD = ("name", "traffic_sign", "maxspeed", "direction", "height", "shelter", "bench", "bin", "kerb", "crossing", "crossing:island", "lamp_type", "lamp_mount", "support", "design", "material", "denotation", "genus", "leaf_type", "street_cabinet", "tower:type")
HIGH_ONES = {"power tower", "power pole", "man_made utility_pole", "man_made mast", "man_made tower", "man_made water_tower"}
FAR = 150.0  # metres to the side as far as those are told
GUIDE = Path(__file__).resolve().parent.parent / "references"
FROM_WAY = ("way.toml", "line.csv", "tiles.json", "seams.json")
FROM_TILE = ("along.json", "road.csv", "lines.csv", "line.csv", "seams.json", "map.json", "houses.json", "heights.npz", "beside.json")


def pieces(road, long=LONG):
    """Stretch, from and to of each reader's piece, all about as long."""
    out = []
    for k, p in enumerate(road.parts):
        n = max(1, round((p["to"] - p["from"]) / long))
        cuts = [p["from"], *(round((p["from"] + (p["to"] - p["from"]) * i / n) / STEP) * STEP for i in range(1, n)), p["to"]]
        out += [(k, float(a), float(b)) for a, b in zip(cuts, cuts[1:])]
    return out


def own(road, k, a, b, reach=SEEN):
    """How far to the left and to the right things belong to this stretch, every 5 m: half way to the tile's next road, where there is one."""
    m, off = np.arange(a, b + 1, 5.0), np.arange(-reach, reach + 0.1, 0.5)
    q = road.at(k, m[:, None], off[None, :])[..., :2].reshape(-1, 2)
    mine, here = np.ones(len(q), bool), np.abs(np.tile(off, len(m)))
    for j, p in enumerate(road.parts):
        if j != k:
            o, v = road.of(j, q)
            mine &= ~((np.abs(v) < here) & (o > p["m"][0] + 1) & (o < p["m"][-1] - 1))
    mine = mine.reshape(len(m), -1)
    left = np.array([max(off[(off < 0) & ~r], default=-reach) for r in mine])
    right = np.array([min(off[(off > 0) & ~r], default=reach) for r in mine])
    return m, left, right


def narrow(m, off, tall, least=0.8, wide=2.2, near=0.45, free=1.6, sign=1.8, board=8.0):
    """What stands by itself and is narrow: posts, signs, masts, boxes, and the tips of bushes. [(metre, metres to the right, height, how wide, the way it looks if it is flat, its points from the top)], in the order of the metres. Three points make a thing;
    a sign that the laser met on its edge has only two, and they count where both are higher than `sign` and nothing else is within `free` metres. What is flat and higher than a sign may be as wide as a `board`."""
    q = np.stack([m, off], 1)[tall > 0.35]
    h = tall[tall > 0.35]
    if len(q) < 3:
        return []
    tree = cKDTree(q)
    two = tree.query_pairs(near, output_type="ndarray")
    n, of = connected_components(coo_matrix((np.ones(len(two)), (two[:, 0], two[:, 1])), shape=(len(q), len(q))), directed=False)
    o = np.argsort(of, kind="stable")
    out = []
    for i in np.split(o, np.flatnonzero(np.diff(of[o])) + 1):
        size, p = np.ptp(q[i], axis=0).max(), q[i] - q[i].mean(0)
        along_, across = np.zeros(len(i)), np.zeros(len(i))
        turn = None
        if len(i) >= 3:
            way = np.linalg.svd(p, full_matrices=False)[2][0]
            way = way if way[1] > 0 or (way[1] == 0 and way[0] > 0) else -way
            along_, across = p @ way, p @ np.array([way[1], -way[0]])
            if np.ptp(along_) > 0.35 and np.ptp(across) < max(0.2, 0.2 * np.ptp(along_)):
                ahead, right = -way[1], way[0]  # square to its length: of its two sides the one that looks at who comes, and if it stands along the road the one that looks at that
                turn = float(np.degrees(np.arctan2(right, ahead)) + (180 if abs(ahead) < 0.35 and right * q[i, 1].mean() > 0 else 0)) % 360
        flat = turn is not None and size < board and h[i].max() > sign + 0.4 and np.ptp(across) < 0.5
        if (len(i) >= 3 or (len(i) == 2 and h[i].min() > sign and len(tree.query_ball_point(q[i].mean(0), free)) == 2)) and (size < wide or flat) and h[i].max() > least:
            top = i[np.argsort(-h[i], kind="stable")][:12]
            says = " ".join(f"{h[v]:.2f}@{w:+.2f}" for v, w in ((v, along_[np.flatnonzero(i == v)[0]]) for v in top))
            out.append((float(q[i, 0].mean()), float(q[i, 1].mean()), float(h[i].max()), float(size), turn, says))
    return sorted(out, key=lambda t: t[:4])


def lit(rgb, dot=DOT, wide=2.5, want=95.0, most=3.2):
    """The photo with its shadows lifted, so that lines, kerbs and the asphalt's edge are seen in them too: every place brighter by what its surroundings lack."""
    dark = cv2.GaussianBlur(rgb.astype(np.float32).mean(-1), (0, 0), wide / dot)
    return np.clip(rgb * (np.clip(want / (dark + 5), 1, most) ** 0.8)[..., None], 0, 255)


def close(road, k, a, b, photo, high, alone, out):
    """Photo and laser from above, enlarged, beside each other, with a rule on both. `high`: metre, metres to the right, height of the laser's points, the lowest first. `alone`: what `narrow` found, numbered in the laser's half."""
    way, f = road.way, photos.font(15)
    m, off, up_ = high
    tones = [np.interp(np.linspace(0, 12, 256), [h for h, _ in along.TALL], [c[i] for _, c in along.TALL]) for i in range(3)]
    rows, left, right = own(road, k, a, b)
    out.mkdir()
    wide = int(LOOK / DOT)
    for a_ in np.arange(np.floor(a / STEP) * STEP, b, STEP):
        s = a_ - 4 + (np.arange(wide) + 0.5) * DOT
        near = (rows > s[0]) & (rows < s[-1])
        lo, hi = (int(np.floor(max(-SEEN, left[near].min() - 2))), int(np.ceil(min(SEEN, right[near].max() + 2)))) if near.any() else (-int(SEEN), int(SEEN))
        for name, lo, hi in [("", lo, hi)] if hi - lo <= WHOLE else [("_left", lo, 1), ("_right", -1, hi)]:
            e = lo + (np.arange(int((hi - lo) / DOT)) + 0.5) * DOT
            rgb = np.clip(np.nan_to_num(photo.at(road.at(k, s[None], e[:, None])[..., :2] + road.zero + way.zero)), 0, 255)
            tall = np.zeros((len(e), wide))
            q = (m > s[0]) & (m < s[-1]) & (off > lo) & (off < hi)
            i, j = ((off[q] - lo) / DOT).astype(int), ((m[q] - s[0]) / DOT).astype(int)
            for di in (-1, 0, 1, 2):  # a point covers a little more than its dot
                for dj in (-1, 0, 1, 2):
                    np.maximum.at(tall, (np.clip(i + di, 0, len(e) - 1), np.clip(j + dj, 0, wide - 1)), up_[q])
            rgb = lit(rgb)
            low = np.stack([c[np.clip(tall / 12 * 255, 0, 255).astype(int)] for c in tones], -1)
            page = Image.new("RGB", (2 * (44 + wide), 22 + len(e)), (16, 16, 16))
            d = ImageDraw.Draw(page)
            for n, im in enumerate((rgb, low)):
                x0 = 44 + n * (44 + wide)
                page.paste(Image.fromarray(im.astype("u1")), (x0, 22))
                for v in range(int(np.ceil(s[0] / 5) * 5), int(s[-1]) + 1, 5):
                    x = x0 + (v - s[0]) / DOT
                    if v % 10 == 0:
                        d.text((x, 2), f"{v % way.long if way.closed else v:.0f}", fill="white", font=f, anchor="ma")
                    d.line((x, 16, x, 28), fill="yellow")
                for v in range(lo, hi + 1):
                    y, big = 22 + (v - lo) / DOT, v % 5 == 0
                    d.line((x0 - (12 if big else 5), y, x0 + (6 if big else 2), y), fill="yellow")
                    if big:
                        d.text((x0 - 14, y), f"{v:+d}", fill="white", font=f, anchor="rm")
            for n, (v, w, *_) in enumerate(alone, 1):
                if s[0] < v < s[-1] and lo < w < hi:
                    x, y = 2 * 44 + wide + (v - s[0]) / DOT, 22 + (w - lo) / DOT
                    d.ellipse((x - 13, y - 13, x + 13, y + 13), outline=(255, 255, 255))
                    d.text((x + 15, y - 9), str(n), fill="white", font=f)
            page.save(out / f"{a_ % way.long if way.closed else a_:06.0f}{name}.jpg", quality=90)


def views(road, k, a, b, out):
    """The photographs taken on this piece and just before it: one sheet for each that looks all round (ahead, right, behind, left), the plain ones as they are."""
    folder = road.folder / "photos"
    rows = json.loads((folder / "photos.json").read_text()) if (folder / "photos.json").is_file() else []
    out.mkdir()
    n = 0
    here = [(g, m) for g, m in taken(road, rows, k) if a - 110 < m < b + 60]
    looks = straight(road, k, here)
    for g, m in here:
        name = f"{m % road.way.long if road.way.closed else m:06.0f}"
        if g["round"]:
            whole, toward = Image.open(folder / g["whole"]), looks[g["key"]]
            page = Image.new("RGB", (2 * VIEW[0], 2 * VIEW[1]))
            for i, (say, turn) in enumerate(VIEWS):
                im = view(whole, np.array(g["upright"]), toward + turn, 80, VIEW, 0)
                ImageDraw.Draw(im).text((10, 6), f"about metre {name}, looking {say}; {g['day'][:10]}", fill="yellow", font=photos.font(20))
                page.paste(im, (i % 2 * VIEW[0], i // 2 * VIEW[1]))
            page.save(out / f"{name}_round.jpg", quality=88)
        else:
            shutil.copy(folder / g["file"], out / f"{name}_flat.jpg")
        n += 1
    return n


def straight(road, k, some, wide=80):
    """Where the road ahead lies in each picture that looks all round, degrees to the right of its upright middle. The compass of a camera is some degrees wrong, and not always the same: what the edges of the road run together to puts it right, the middle one of five pictures of a ride one after another."""
    folder, rides, out = road.folder / "photos", {}, {}
    for g, m in some:
        if g["round"]:
            ahead = road.at(k, m + 25)[:2] - road.at(k, m + 5)[:2]
            toward = np.degrees(np.arctan2(*ahead)) - (g["turn"] or 0) - g["add"]
            rides.setdefault(g.get("ride") or g["key"], []).append((g["key"], toward, runs_together(view(Image.open(folder / g["whole"]), np.array(g["upright"]), toward, wide, VIEW), wide)))
    for ride in rides.values():
        off = [q[2][0] if q[2] and q[2][1] > 0.15 else np.nan for q in ride]
        for i, (key, toward, _) in enumerate(ride):
            near = np.array(off[max(0, i - 2) : i + 3])
            out[key] = toward + (np.median(near[np.isfinite(near)]) if np.isfinite(near).any() else 0.0)
    return out


def taken(road, rows, k):
    """The photographs that were taken on stretch k, with their metre there. Two roads lie closer together than a receiver is exact: a ride belongs to the one along which its metres grow with the time."""
    rides = {}
    for g in rows:
        if g.get("place"):
            rides.setdefault(g.get("ride") or g["key"], []).append(g)
    out = []
    for some in rides.values():
        at = np.array([g["place"] for g in some], float)
        best = None
        for j, p in enumerate(road.parts):
            m, off = road.of(j, at)
            on = (np.abs(off) < 25) & (m > p["m"][0] - 60) & (m < p["m"][-1] + 60)
            o = np.argsort([str(g["day"]) for g in some], kind="stable")
            o = o[on[o]]
            grows = np.sign(np.diff(m[o])).sum() if len(o) > 2 and len({str(some[i]["day"]) for i in o}) > 2 else 0
            for i in np.flatnonzero(on):
                score = (grows > 0) * 1000 - (grows < 0) * 1000 - abs(off[i])
                if best is None:
                    best = {}
                if i not in best or score > best[i][0]:
                    best[i] = (score, j, float(m[i]))
        out += [(some[i], m) for i, (_, j, m) in (best or {}).items() if j == k]
    return sorted(out, key=lambda r: r[1])


def kit(way, out, each=25):
    """Every model there is, small, with its name and size, on a few sheets."""
    from models import SMALL, constants

    told = json.loads((way.folder / "models.json").read_text())
    names = [n for n in sorted(told) if not n.startswith(("tree", "bush", "shrub")) and (way.folder / "models" / f"{n}.jpg").is_file()]
    w, h = 384, 280
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("kit_*.jpg"):
        f.unlink()
    for i in range(0, len(names), each):
        page = Image.new("RGB", (5 * w, -(-len(names[i : i + each]) // 5) * h))
        d = ImageDraw.Draw(page)
        for n, name in enumerate(names[i : i + each]):
            im = Image.open(way.folder / "models" / f"{name}.jpg").convert("RGB").crop(SMALL)
            im.thumbnail((w - 4, h - 44))
            x, y, b = n % 5 * w, n // 5 * h, told[name]
            page.paste(im, (x, y + 40))
            d.text((x + 4, y + 2), name, fill="yellow", font=photos.font(18))
            d.text((x + 4, y + 22), f"{b[2] - b[0]:.1f} wide, {b[3] - b[1]:.1f} deep, {b[4]:.1f} high" + (f", repeats {b[5]:g} m" if b[5] else ""), fill="white", font=photos.font(14))
        page.save(out / f"kit_{i // each + 1}.jpg", quality=88)
    said, wanted = [], {}
    for f in sorted((way.file.parent / f"{way.id}.tiles").glob("*.toml")):  # what other readers named and nobody has made yet: the same thing gets the same name
        for q in (q for some in tomllib.loads(f.read_text()).values() if isinstance(some, list) for q in some):
            if q.get("what") not in names and str(q.get("why", "")).startswith("NEW") and q["what"] != "?":
                wanted.setdefault(q["what"], q["why"][:220])
    for f in sorted((way.file.parent / f"{way.id}.models").glob("*.py")):
        some = [n for n in names if n in (constants(f).get("KINDS") or {f.stem: 0})]
        if some:
            said.append(f"{', '.join(some)}: {' '.join((ast.get_docstring(ast.parse(f.read_text())) or '').split())}")
    if wanted:
        said.append("NAMES WITHOUT A MODEL YET, given by the readers of other tiles; take them for the same thing:\n" + "\n".join(f"{n}: {why}" for n, why in sorted(wanted.items())))
    (out / "models.txt").write_text("\n\n".join(said) + "\n")
    (out / "names.json").write_text(json.dumps({n: {"wide_deep_high": [round(told[n][2] - told[n][0], 2), round(told[n][3] - told[n][1], 2), round(told[n][4], 2)], "repeats_m": told[n][5]} for n in names}, indent=0))
    return names


def painted(road, k, a, b):
    """What the program measured on this piece, in words: painted lines and where the asphalt ends."""
    q = np.genfromtxt(road.folder / "lines.csv", delimiter=",", names=True)
    m = road.metre(k, q["metre"])
    q = q[(q["stretch"] == k) & (m >= a) & (m <= b)]
    some = strokes.tracks(np.stack([q[n] for n in ("metre", "off", "wide", "share", "bright")], 1))
    pale = {(r[0], r[1]) for t, bad in zip(some, strokes.worn(some)) if bad for r in t}
    q = q[[(v["metre"], v["off"]) not in pale for v in q]]
    p = road.parts[k]
    on = (p["m"] >= a) & (p["m"] <= b)
    lo, hi = float(np.median(p["paved_left"][on])), float(np.median(p["paved_right"][on]))
    q = q[(q["off"] > lo + 0.3) & (q["off"] < hi - 0.3)]  # further out it is a wall's or a rail's light top
    out, off = [], np.round(q["off"] * 2) / 2
    for v in np.unique(off):
        one = q[np.abs(q["off"] - v) < 0.5]
        if len(one) > 0.4 * (b - a) / 10 and (not out or v - out[-1][0] > 0.9):
            out.append((float(np.median(one["off"])), "a whole line" if np.median(one["share"]) > 0.7 else "dashes"))
    return "; ".join(f"{v:+.1f} {what}" for v, what in out) or "none found", lo, hi


def edge_posts(road, points, tall, good, rims):
    """The posts at the edge of each of the tile's roads, over its whole length: on the right, and where traffic goes both ways on the left as well."""
    xy, out, seams = np.stack([points["x"], points["y"]], 1).astype(float), [], json.loads((road.folder / "seams.json").read_text())
    for k, part in enumerate(road.parts):
        m, off = road.of(k, xy)
        on = good & (np.abs(off) < 32) & (m > part["m"][0]) & (m < part["m"][-1])
        p = {"metre": m[on], "off": off[on], "high": tall[on], "up": points["z"][on].astype(float), "light": points["light"][on], "last": points["last"][on]}
        sides = [(1, 2)] if all(s["one_way"] for _, s in road.cuts(k, seams)) else [(1, 2), (-1, 1)]
        out.append(np.concatenate([alike.posts(road, k, p, rims[k][:, [0, side]], sign, road.way.about.get("posts")) for sign, side in sides]))
    return out


def on_the_map(road, k, a, b):
    """What the open map knows of single things along this piece, one line each: where, what, and what its tags say of it. Its places are some metres off, and nobody says that it is all there."""
    out = []
    for e in json.loads((road.folder / "map.json").read_text())["elements"]:
        t = e.get("tags", {})
        what = [f"{n} {t[n]}" for n in SINGLE if n in t and t[n] not in NOT_SINGLE]
        if "at" not in e or not what:
            continue
        m, off = (float(v[0]) for v in road.of(k, np.array([e["at"]], float)))
        if a <= m <= b and abs(off) < (FAR if set(what) & HIGH_ONES else SEEN + 9):
            out.append((m, off, ", ".join(what), "; ".join(f"{n}={t[n]}" for n in TOLD if n in t)))
    return sorted(out)


def lay(way, name, long=LONG):
    road = along.Road(way, name)
    desk = road.folder / "desk"
    written = [f for f in desk.glob(f"*/recipes/*/{name}.*.toml") if f.stat().st_mtime > (f.parent.parent.parent / "TASK.md").stat().st_mtime]
    if written:
        raise SystemExit(f"{desk}: readers have written into {len(written)} files there already, {written[0]} for one. `desk --take` brings them home; take the folder away yourself if they are worth nothing")
    shutil.rmtree(desk, ignore_errors=True)
    rims = [np.array(r) for r in stock.found(way, road)["rims"]]
    names = kit(way, desk / "kit")
    photo, here = squares.Photo(way.about["photo"], way.store / "photo"), along.ground(road.folder)
    p = dict(np.load(road.folder / "points.npz"))
    xy = np.stack([p["x"], p["y"]], 1).astype(float)
    tall = p["z"] - here(xy)
    good = np.isfinite(tall) & (tall > -1) & (p["kind"] != 7) & (p["kind"] != 18)
    stock.draft(way, road, name, desk / "draft.toml")
    head, *rows = (desk / "draft.toml").read_text().split("[[wall]]\n")
    posts = edge_posts(road, p, tall, good, rims)
    task, form = (GUIDE / "reading.md").read_text(), (GUIDE / "long-entries.md").read_text()
    # What is the same all along this road, learned from its first tiles; a road with traffic both ways on it is another one than one with a road for each.
    seams = json.loads((road.folder / "seams.json").read_text())
    both = not all(c["one_way"] for k in range(len(road.parts)) for _, c in road.cuts(k, seams))
    more = [f for f in (way.file.parent / f"{way.id}.reading{n}.md" for n in ((".both_ways", "") if both else ("",))) if f.is_file()]
    place = more[0].read_text().strip() + "\n\n" if more else ""
    def one(piece):
        k, a, b = piece
        id_ = f"{k + 1}_{a % way.long if way.closed else a:06.0f}"
        to = desk / id_
        work, recipes = to / "work" / way.id, to / "recipes"
        (work / name / "along" / "bare").mkdir(parents=True)
        (recipes / f"{way.id}.tiles").mkdir(parents=True)
        for f in FROM_WAY:
            shutil.copy(way.file.parent / f"{way.id}.{f}", recipes)
        for f in FROM_TILE:
            if (road.folder / f).exists():
                (work / name / f).symlink_to(road.folder / f)
        (work / "store").symlink_to(way.store)
        (work / "models.json").symlink_to(way.folder / "models.json")
        m, off = road.of(k, xy)
        on = (m > a - 60) & (m < b + 60) & (np.abs(off) < 90)
        np.savez(work / name / "points.npz", **{n: p[n][on] for n in p})
        q = np.flatnonzero(on & good & (np.abs(off) < SEEN + 1))
        q = q[np.argsort(tall[q])]
        for f in (road.folder / "along" / "bare").glob(f"{k + 1}_*.jpg"):
            v = float(road.metre(k, float(f.stem[2:])))
            v -= way.long if v > road.parts[k]["m"][-1] else 0
            if v < b and v + along.LONG > a:
                shutil.copy(f, work / name / "along" / "bare")
        rows_, left, right = own(road, k, a, b)
        mine = q[(m[q] >= a) & (m[q] <= b) & (off[q] > np.interp(m[q], rows_, left)) & (off[q] < np.interp(m[q], rows_, right))]
        alone = narrow(m[mine], off[mine], tall[mine])
        (to / "narrow.csv").write_text("number,metre,right,high,wide,turn,points\n" + "".join(f"{n},{v % way.long if way.closed else v:.2f},{w:.2f},{h:.1f},{size:.1f},{'' if turn is None else round(turn)},{says}\n" for n, (v, w, h, size, turn, says) in enumerate(alone, 1)))
        told = on_the_map(road, k, a, b)
        (to / "map.csv").write_text("metre,right,what,says\n" + "".join(f'{v % way.long if way.closed else v:.0f},{w:.0f},"{what}","{says}"\n' for v, w, what, says in told))
        close(road, k, a, b, photo, (m[q], off[q], tall[q]), alone, to / "close")
        seen = views(road, k, a, b, to / "photos")
        for f in (desk / "kit").iterdir():
            os.link(f, to / f.name)
        # The program's own proposal, cut to this piece. The other stretches' walls are not this reader's.
        (recipes / f"{way.id}.tiles" / f"{name}.toml").write_text(head)
        file = recipes / f"{way.id}.tiles" / f"{name}.{id_}.toml"
        file.write_text(f"# metres {a:.0f} to {b:.0f} of stretch {k + 1}\n\n" + "".join("[[wall]]\n" + r for r in (clipped(r, road, k, a, b) for r in rows) if r)
                        + "\n".join(alike.proposals(road, photo, rims[k], posts[k], k, a, b)))
        lines, lo, hi = painted(road, k, a, b)
        border = "; ".join(f"What is further {side} than about {v:+.1f} belongs to the next road and is not yours (the ground between is, up to there)" for side, v in (("left", np.median(left)), ("right", np.median(right))) if abs(v) < SEEN - 1) or "Both sides are yours"
        say = dict(FILE=file.relative_to(to), FROM=f"{a:.0f}", TO=f"{b:.0f}", LONG=f"{b - a:.0f}", STRETCH=k + 1, LINES=lines, ASPHALT=f"{lo:+.1f} to {hi:+.1f}", BORDER=border, ALONG=f"work/{way.id}/{name}/along", CLOSE=len(list((to / "close").iterdir())),
                   PHOTOS=seen, NARROW=len(alone), MARKED=len(told), KIT=len(list((desk / "kit").glob("kit_*.jpg"))), MODELS=len(names), POINTS=f"work/{way.id}/{name}/points.npz",
                   PLACE=place, UNSEEN="" if seen else UNSEEN, GROUNDS="`asphalt`, `concrete`, `gravel`, `earth` (bare), `water`, `yard` (asphalt that is no lane)")
        text = task
        for word, v in say.items():
            text = text.replace("{" + word + "}", str(v))
        (to / "ENTRIES.md").write_text(form)
        (to / "check.sh").write_text(f"""#!/bin/sh
# Puts this piece's file together with what the program found, says what is wrong in it (also in check.txt), and draws all of it over the pictures in {say['ALONG']}.
H=$(cd "$(dirname "$0")" && pwd)
export CIRCUIT_RECIPES="$H/recipes" CIRCUIT_WORK="$H/work" OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
"{sys.executable}" "{Path(__file__).resolve().parent / 'way.py'}" stock {way.id} {name} --stretch {k + 1} --from {a:.0f} --to {b:.0f} > "$H/check.txt" 2>&1
S=$?
cat "$H/check.txt"
exit $S
""")
        (to / "like.sh").write_text(f"""#!/bin/sh
# ./like.sh METRE RIGHT [HOW_WIDE_M]: whatever on this piece looks from above like the thing at that place, as entries to copy, and drawn in like.jpg
H=$(cd "$(dirname "$0")" && pwd)
export CIRCUIT_RECIPES="$H/recipes" CIRCUIT_WORK="$H/work" OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec "{sys.executable}" "{Path(__file__).resolve().parent / 'way.py'}" like {way.id} {name} --stretch {k + 1} --from {a:.0f} --to {b:.0f} --at "$1,$2" --wide "${{3:-0.8}}" --file "$H/like.jpg"
""")
        for f in ("check.sh", "like.sh"):
            (to / f).chmod(0o755)
        (to / "TASK.md").write_text(text)
        return (f"  {id_}: metres {a:.0f} to {b:.0f}, {say['CLOSE']} close pictures, {seen} photographs")

    global work_of
    work_of = one  # the points are large: the workers have them from before they were parted, none is sent a copy
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        for said in pool.imap(worker, pieces(road, long)):
            print(said, flush=True)
    print(f"{desk}: a folder for each reader; its TASK.md says all. When they are done: way.py desk {way.id} {name} --take")


def worker(piece):
    return work_of(piece)


def clipped(row, road, k, a, b):
    """One proposed [[wall]] cut to a reader's piece; None if it does not run there."""
    lines = row.splitlines()
    if f"stretch = {k + 1}" not in lines:
        return None
    i = next(i for i, t in enumerate(lines) if t.startswith("line = "))
    q = np.array(json.loads(lines[i][7:]), float)
    m = road.metre(k, q[:, 0])
    lo, hi = max(a, m[0]), min(b, m[-1])
    if hi - lo < 3:
        return None
    x = np.unique(np.r_[lo, m[(m > lo) & (m < hi)], hi])
    lines[i] = "line = " + json.dumps(np.c_[x % road.way.long if road.way.closed else x, np.interp(x, m, q[:, 1])].round(2).tolist())
    return "\n".join(lines) + "\n\n"


def take(way, name):
    """The readers' files home, beside the recipe: one for each piece, with nothing in it that lies outside of it."""
    road = along.Road(way, name)
    desk, home = road.folder / "desk", way.file.parent / f"{way.id}.tiles"
    files = sorted(desk.glob(f"*/recipes/{way.id}.tiles/{name}.*.toml"))
    if not files:
        raise SystemExit(f"{desk}: no reader's file there")
    home.mkdir(exist_ok=True)
    if not (home / f"{name}.toml").is_file():
        (home / f"{name}.toml").write_text(f"# Tile {name} of {way.id}: what stands and lies along its road. One file more for each piece that somebody read: {name}.STRETCH_METRE.toml. What is said here is meant for the whole tile.\n")
    for f in files:
        if (home / f.name).is_file() and (home / f.name).read_text() != f.read_text() and (home / f.name).stat().st_mtime > f.stat().st_mtime:
            print(f"  {f.name}: newer at home than on the desk, left alone")
            continue
        shutil.copy(f, home)
        print(f"  {f.name}")
    print(f"{home}: next: way.py stock {way.id} {name}")
