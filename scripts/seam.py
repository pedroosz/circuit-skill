"""The road where it is cut. Two workers who never talk to each other make the two sides of a cut, so what lies at the cut is measured once, before either of them begins, and
is given to both as a finished piece: for every metre from HELD before the cut to HELD behind it the place, the direction, the height, the fall to the side, the painted lines
and the rims of the asphalt. A cut lies where the road is straight and even (`way.split`), so a mean over the metres round it is much truer than any single metre."""

import fcntl
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates, percentile_filter

import squares

HELD = 40  # metres on each side of the cut that nobody changes
RUN = 80  # over so many metres more a tile's own road runs into it
LOOK = 60.0  # metres before and behind the cut that are measured
WIDE = 24.0  # and to each side of a strand
INNER = 5.5  # metres from the inner edge line of a road with traffic one way to the line that a tile is told by
ALONG, ACROSS = 0.25, 0.05  # one point of the road pulled straight
BIG = {"motorway", "trunk", "primary", "motorway_link", "trunk_link"}


def smooth(x):
    """0 to 1 without a corner in slope or bend."""
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def beside(way, at, ahead, driven):
    """Carriageways of a wide road beside the driven one, out of the open map: where they pass the cut, and whether they are driven the other way."""
    known = squares.known_here(way.map_squares(), way.store / "map")
    big = {k: e for k, e in known.items() if e.get("tags", {}).get("highway") in BIG}
    right, found = np.array([ahead[1], -ahead[0]]), []
    for k, q in way.flat(big).items():
        u, v = (q - at) @ ahead, (q - at) @ right
        for i in np.flatnonzero((u[:-1] < 0) != (u[1:] < 0)):
            x = v[i] - u[i] * (v[i + 1] - v[i]) / (u[i + 1] - u[i])
            if abs(x) < 70 and min(abs(x - d) for d in driven) > 5 and min((abs(x - f["off"]) for f in found), default=99) > 3:
                found.append({"off": float(x), "against": bool(u[i + 1] < u[i]), "kind": big[k]["tags"]["highway"]})
    return sorted(found, key=lambda f: f["off"])


def straightened(photo, zero, at, ahead, run, look=LOOK, wide=WIDE):
    """The photo with the road pulled straight along `run`: rows along it, columns across it."""
    s, e = np.arange(-look, look + ALONG / 2, ALONG), np.arange(-wide, wide + ACROSS / 2, ACROSS)
    c, r = line_at(at, ahead, run, s)
    return s, e, photo.at(c[:, None] + e[None, :, None] * r[:, None] + zero)


def line_at(at, ahead, run, s):
    """Places along a road through `at`, and the direction to the right of each. `run`: (turned by, bend 1/m, change of the bend 1/m2), as every road is laid out: straight, an even bend, or easing from one into the other."""
    turn, bend, rate = run
    fine = np.arange(-160.0, 160.05, 0.1)
    way = np.arctan2(ahead[1], ahead[0]) + turn + bend * fine + rate * fine**2 / 2
    d = np.stack([np.cos(way), np.sin(way)], 1)
    c = np.concatenate([[[0, 0]], np.cumsum((d[1:] + d[:-1]) * 0.05, 0)])
    c -= c[len(fine) // 2]
    on = lambda v: np.interp(s, fine, v)
    way = on(way)
    return np.asarray(at) + np.stack([on(c[:, 0]), on(c[:, 1])], 1), np.stack([np.sin(way), -np.cos(way)], 1)


ANEW = (((2.5e-3, 2.5e-4, 0, 6), (6e-4, 6e-5, 0, 5), (1.5e-4, 1.5e-5, 0, 5)), ((1.2e-3, 0, 1.6e-6, 5), (4e-4, 0, 5e-7, 5), (1.3e-4, 0, 1.6e-7, 5)), ((6e-5, 6e-6, 0, 4), (3e-5, 3e-6, 4e-8, 2)))


def straight(look, s, e, steps=ANEW):
    """How the lines in the picture run beside the one it was pulled along: the `run` for which the mean over all rows is sharpest. `steps`: how far and how finely to look, turn, bend and change of bend."""
    # What is brighter than what lies round it: paint, and the rim of the asphalt. Slow changes across, shadows, are taken off.
    v = np.nan_to_num(look - gaussian_filter1d(look, 1.0 / ACROSS, axis=1))
    v = np.clip(v[:, ::2], -25, 40)
    step = 2 * ACROSS
    # Rows in bands of 5 m: that is enough for so slight a turn, and quick.
    band = int(round(5 / ALONG))
    n = len(v) // band
    v, at = v[: n * band].reshape(n, band, -1).mean(1), s[: n * band].reshape(n, band).mean(1)
    cols = np.arange(v.shape[1])

    def sharp(run):
        off = (run[0] * at + run[1] * at**2 / 2 + run[2] * at**3 / 6) / step
        mean = np.mean([np.interp(cols - o, cols, row) for o, row in zip(off, v)], 0)  # a line that lies `off` to the left in one row lies there in the mean
        return float((np.diff(gaussian_filter1d(mean, 1.0)) ** 2).sum())

    best = (sharp((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))

    def search(steps, k):
        nonlocal best
        _, was = best
        turns = [np.add(was, np.multiply(steps, (i, j, m))) for i in range(-k, k + 1) for j in (range(-k, k + 1) if steps[1] else [0]) for m in (range(-k, k + 1) if steps[2] else [0])]
        new = max(((sharp(t), tuple(float(x) for x in t)) for t in turns), key=lambda q: q[0])
        # Something more in the line has to pay for itself: a hair sharper is only noise.
        if new[0] > best[0] * (1.02 if steps[2] and was[2] == 0 else 1):
            best = new

    # First turn and bend; then turn and change of bend, which look alike in the middle; then all of it, finely.
    for part in steps:
        for *step_, k in part:
            search(step_, k)
    return best[1]


def lines_in(rgb, e, room=(-WIDE, WIDE)):
    """The painted lines and the rims of the asphalt in a picture pulled straight, as far as `room` to each side, where the next carriageway begins:
    ([{at, wide, share}], left rim, right rim, brightness of the mean row). `share`: along how much of the way a line is painted, a third for a dashed one."""
    grey = np.nan_to_num(rgb).mean(2)
    # In each row asphalt is the darkest calm thing round about: paint stands out against it, whatever the shadows do.
    base = percentile_filter(np.nan_to_num(grey[::4]), 40, size=(1, int(3.0 / ACROSS)))
    over = np.nan_to_num(grey - np.repeat(base, 4, 0)[: len(grey)])
    mean = over.mean(0)
    top, found = gaussian_filter1d(mean, 0.05 / ACROSS), []
    for i in np.flatnonzero((top[1:-1] >= top[:-2]) & (top[1:-1] > top[2:])) + 1:
        if top[i] < 4 or not room[0] < e[i] < room[1]:
            continue
        # How bright it is where it is painted, and on how many of the metres.
        here = over[:, max(i - 1, 0) : i + 2].mean(1)
        full = np.percentile(here, 95)
        share = float((here > max(0.5 * full, 9)).mean())
        if full < 14 or share < 0.12:
            continue
        a = b = i
        while a > 0 and top[a - 1] > top[i] / 2 and i - a < 9:
            a -= 1
        while b < len(e) - 1 and top[b + 1] > top[i] / 2 and b - i < 9:
            b += 1
        # Beside a wall or a rail only the crest is the line's own.
        k = np.arange(a, b + 1) if b - a < 12 else np.arange(max(i - 2, 0), min(i + 3, len(e)))
        w = np.maximum(top[k], 0)
        one = {"at": round(float((w * e[k]).sum() / w.sum()), 3), "wide": round(float((b - a) * ACROSS), 2), "share": round(share, 2), "bright": round(float(full))}
        if found and one["at"] - found[-1]["at"] < 0.35:
            found[-1] = max(found[-1], one, key=lambda q: q["bright"] * q["share"])
        else:
            found.append(one)
    # Green or brown is no road, and neither is what is rough. The rim is where that begins, for good, going out from the middle.
    r, g, b = (np.nanmedian(gaussian_filter1d(np.nan_to_num(rgb[..., k]), 2, axis=1), 0) for k in range(3))
    colour = np.maximum(np.abs(g - r), g - b)
    middle = np.abs(e) < 2.5
    off = gaussian_filter1d(colour - np.median(colour[middle]), 2)
    rough = gaussian_filter1d(np.nanstd(np.diff(grey, axis=0), 0), 3)
    soil, rims, n = (off > 9) | (rough > 2.6 * np.median(rough[middle]) + 3), [], int(0.5 / ACROSS)
    for side in (-1, 1):
        k = np.flatnonzero((side * e > 1.5) & (e > room[0]) & (e < room[1]))
        k = k if side > 0 else k[::-1]
        run = np.convolve(soil[k], np.ones(n), "full")[n - 1 :][: len(k)]
        at = np.flatnonzero(run >= n - 1)
        rims.append(round(float(e[k[at[0]]]), 2) if len(at) else None)
    return found, rims[0], rims[1], mean


def ground_at(way, cache, p):
    """Heights of the bare ground out of the survey's squares."""
    side = float(way.about["heights"].get("side_m", 1000))
    out = np.full(len(p), np.nan)
    for q in {tuple(v) for v in np.floor((p + way.zero) / side).astype(int).tolist()}:
        if q not in cache:
            url = squares.address(way.about["heights"]["squares"], q, side)
            file = squares.load(url, way.store / "heights" / url.rsplit("/", 1)[-1])
            lo = np.array(q) * side - way.zero
            grid = squares.on_lattice(lo - 2, lo + side + 2, 1.0)
            cache[q] = grid, squares.terrain([file], grid, way.zero, float(way.about["heights"].get("unit_m", 1.0)))
        grid, z = cache[q]
        on = (np.floor((p + way.zero) / side).astype(int) == q).all(1)
        x = grid.pixel(p[on])
        j, i = x[:, 1], x[:, 0]
        v = map_coordinates(np.nan_to_num(z), [j, i], order=1, mode="nearest")
        ok = map_coordinates(np.isfinite(z).astype(float), [j, i], order=1, mode="nearest") > 0.999
        near = np.isfinite(z[np.clip(np.round(j).astype(int), 0, grid.h - 1), np.clip(np.round(i).astype(int), 0, grid.w - 1)])
        nearest = z[np.clip(np.round(j).astype(int), 0, grid.h - 1), np.clip(np.round(i).astype(int), 0, grid.w - 1)]
        out[on] = np.where(ok, v, np.where(near, nearest, np.nan))
    return out


def strand(way, photo, cache, at, ahead, room=(-WIDE, WIDE), one_way=True):
    """One carriageway at a cut, measured. `room`: how far it may reach to the left and to the right, half-way to the next one."""
    s, e, rgb = straightened(photo, way.zero, at, ahead, (0.0, 0.0, 0.0))
    run = straight(np.nan_to_num(rgb).mean(2), s, e)
    s, e, rgb = straightened(photo, way.zero, at, ahead, run)
    lines, *rims, mean = lines_in(rgb, e, room)
    sides = through(lines, rims, one_way)
    rims = shoulder(lines, sides, rims, one_way)
    # The same once more for each half by itself: does the road keep its width through the cut?
    half = len(s) // 2
    halves = [lines_in(rgb[a:b], e, room)[:3] for a, b in ((0, half), (half, len(s)))]
    here = np.arange(-LOOK, LOOK + 0.5, 1.0)
    c, r = line_at(at, ahead, run, here)
    # Only what lies between the lines at its two sides is surely road; a verge or a ditch has a fall of its own.
    sides = [a if a is not None else b for a, b in zip(sides, rims)]
    lo, hi = max(-6.0, (sides[0] if sides[0] is not None else -3.0) + 0.2), min(6.0, (sides[1] if sides[1] is not None else 3.0) - 0.2)
    x = np.arange(lo, hi + 0.01, 0.5)
    z = ground_at(way, cache, (c[:, None] + x[None, :, None] * r[:, None]).reshape(-1, 2)).reshape(len(here), -1)
    # One plane that bends evenly along the road; what does not lie on it (a car, a hole in the survey) counts less and less.
    q = here / LOOK
    a = np.concatenate([np.stack([np.broadcast_to((q**k)[:, None], z.shape) for k in range(5)], -1), np.stack([np.broadcast_to((q**k)[:, None] * x[None], z.shape) for k in range(3)], -1)], -1).reshape(-1, 8)
    ok, v = np.isfinite(z.ravel()), z.ravel()
    w = ok.astype(float)
    for _ in range(12):
        f = np.linalg.lstsq(a[ok] * w[ok, None], v[ok] * w[ok], rcond=None)[0]
        off = np.where(ok, v - a @ f, 0)
        w = np.where(ok, 1 / (1 + (off / 0.03) ** 2), 0)
    up, tilt = np.stack([q**k for k in range(5)], 1) @ f[:5], np.stack([q**k for k in range(3)], 1) @ f[5:]
    return {"c": c, "r": r, "bend": run[1], "rate": run[2], "lines": lines, "sides": sides, "rims": rims, "halves": halves, "up": up, "tilt": tilt, "missed_m": float(np.sqrt(np.average(off[ok] ** 2))), "here": here}, (s, e, rgb, mean)


def through(lines, rims, one_way):
    """Of the lines those at the two sides of the lanes; None where there is none: then the rim of the asphalt is the road's. On a road with traffic one way they are the first two without a gap,
    going out from the middle: beyond lie the hard shoulder and the rails. On any other the last two before the rims: the first may be the line in the middle that nobody may cross."""
    # Polished wheel tracks are streaks without a gap too, but faint beside the dashes between the lanes.
    dashes = max((q["bright"] for q in lines if 0.2 < q["share"] < 0.6 and q["wide"] < 0.6 and abs(q["at"]) < 5), default=0)
    ok = lambda v: (rims[0] is None or v > rims[0] - 0.1) and (rims[1] is None or v < rims[1] + 0.1)
    whole = [q["at"] for q in lines if q["share"] > 0.7 and q["bright"] > 0.5 * dashes and ok(q["at"])]
    pairs = [(a, b) for a in whole for b in whole if a < 1 and b > -1 and (6 if one_way else 4.5) < b - a < (20 if one_way else 12)]
    if pairs:
        return (min if one_way else max)(pairs, key=lambda p: p[1] - p[0])
    left, right = [v for v in whole if v < -1.5], [v for v in whole if v > 1.5]
    return ((max if one_way else min)(left) if left else None), ((min if one_way else max)(right) if right else None)


def shoulder(lines, sides, rims, one_way):
    """The rims once more, now that the lines are known: beside a wide road the asphalt ends at a pale edge that runs on without a gap, and lay-bys, gravel or a median of concrete go on beyond it in the same colour."""
    if not one_way:
        return rims
    out = []
    for side, line, rim in zip((-1, 1), sides, rims):
        edge = [q["at"] for q in lines if line is not None and q["share"] > 0.55 and 0.6 < side * (q["at"] - line) < 5 and (rim is None or side * (rim - q["at"]) > 0)]
        out.append(min(edge, key=lambda v: side * v) if edge else rim)
    return out


def measure(way, only=None):
    tiles = json.loads(way.tiles_file.read_text())
    photo = squares.Photo(way.about["photo"], way.store / "photo")
    look = way.folder / "seams"
    look.mkdir(parents=True, exist_ok=True)
    out, cache = {}, {}
    for one in tiles["seams"]:
        if only and one["id"] not in only:
            continue
        at, ahead = np.array(one["at"]), np.array(one["ahead"])
        right = np.array([ahead[1], -ahead[0]])
        driven = [{"off": float((way.at(m) - at) @ right), "metre": m, "against": bool(way.heading(m, 40) @ ahead < 0)} for m in one["metres"]]
        all_of = driven + beside(way, at, ahead, [d["off"] for d in driven])
        for d in all_of:
            gap = lambda side: min([abs(o["off"] - d["off"]) / 2 for o in all_of if (o["off"] - d["off"]) * side > 0] + [WIDE])
            d["room"] = (-gap(1), gap(-1)) if d["against"] else (-gap(-1), gap(1))
        photo.fetch(sorted({b for d in all_of for b in photo.blocks(np.array([at + right * d["off"] + ahead * u + way.zero for u in (-LOOK, 0, LOOK)]), WIDE + 2)}))
        told, pictures, one_way = [], [], len(all_of) > 1
        for d in all_of:
            go = -ahead if d["against"] else ahead
            m, seen = strand(way, photo, cache, at + right * d["off"], go, d["room"], one_way)
            # What somebody read off the picture better than this file did.
            mine = lambda h: h["id"] == one["id"] and (h.get("beside", False) if "metre" not in d else not h.get("beside", False) and abs(h.get("metre", d["metre"]) - d["metre"]) < 50)
            hand = next((h for h in way.about.get("seam", []) if mine(h)), {})
            sides, m["rims"] = hand.get("lanes_between", m["sides"]), hand.get("paved_between", m["rims"])
            keep = np.abs(m["here"]) <= HELD
            n = {"driven": "metre" in d, "metre": round(d["metre"], 2) if "metre" in d else None, "kind": d.get("kind"), "radius_m": round(1 / m["bend"]) if abs(m["bend"]) > 1e-5 else None, "eases": round(m["rate"], 8),
                 "lines": m["lines"], "lanes_between": sides, "paved_between": m["rims"], "heights_missed_by_m": round(m["missed_m"], 3), "unsteady": unsteady(m, one_way),
                 "rows": np.c_[m["here"], m["c"], m["up"], m["tilt"], np.stack([-m["r"][:, 1], m["r"][:, 0]], 1)][keep].round(4).tolist()}
            pictures.append(drawn(one["id"], n, seen))
            told.append(centred(n, one_way))
        out[one["id"]] = {"at": one["at"], "ahead": one["ahead"], "strands": told}
        stack(pictures).save(look / f"{one['id']}.jpg", quality=88)
        print(f"  {one['id']}: " + "; ".join(said(n) for n in told), flush=True)
    # Several may measure at the same time, each its own cuts: what the others wrote meanwhile stays.
    with open(look / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(way.seams_file.read_text()) if way.seams_file.is_file() else {}
        known = {c["id"] for c in tiles["seams"]}
        out = {k: v for k, v in (old | out).items() if k in known}
        new = way.seams_file.with_suffix(".new")
        new.write_text("{\n" + ",\n".join(f"{json.dumps(k)}:{json.dumps(out[k], separators=(',', ':'))}" for k in sorted(out)) + "\n}\n")
        new.replace(way.seams_file)
    print(f"{len(out)} of {len(known)} seams: {way.seams_file}; look at each picture in {look}")


def centred(n, one_way):
    """The same piece, told from the road's own line, wherever that of the open map lay. On a road with traffic both ways that is the middle between the two sides of the lanes. On one side of a wide road it runs
    INNER metres to the right of the inner edge line: that one goes on, whatever lanes begin and end on the other side."""
    if None in n["lanes_between"]:
        return n
    a, b = n["lanes_between"]
    x, r = a + INNER if one_way else (a + b) / 2, np.array(n["rows"])
    r[:, 1:3] += x * np.stack([r[:, 6], -r[:, 5]], 1)
    r[:, 3] += x * r[:, 4]
    off = lambda v: None if v is None else round(v - x, 3)
    return n | {"rows": r.round(4).tolist(), "lines": [q | {"at": off(q["at"])} for q in n["lines"]], "lanes_between": [off(a), off(b)], "one_way": one_way, "paved_between": [off(v) for v in n["paved_between"]], "beside_map_m": round(x, 3)}


def unsteady(m, one_way):
    """By how much the lines and rims before the cut lie beside those behind it, metres; None where one of them was not seen on both sides."""
    (a, *ra), (b, *rb) = m["halves"]
    la, lb = through(a, ra, one_way), through(b, rb, one_way)
    ra, rb = shoulder(a, la, ra, one_way), shoulder(b, lb, rb, one_way)
    return [None if u is None or v is None else round(abs(u - v), 2) for u, v in zip((*la, *ra), (*lb, *rb))]


def said(n):
    wide = lambda v: "?" if None in v else f"{v[1] - v[0]:.2f}"
    off = [v for v in n["unsteady"] if v is not None]
    return (f"{'metre ' + format(n['metre'], '.0f') if n['driven'] else 'beside, ' + str(n['kind'])}: lanes {wide(n['lanes_between'])} m, paved {wide(n['paved_between'])} m, {len(n['lines'])} lines, "
            f"changes by {max(off) if off else float('nan'):.2f} m, tilt {100 * n['rows'][HELD][4]:+.1f} %, heights missed by {100 * n['heights_missed_by_m']:.1f} cm")


def drawn(name, n, seen):
    """The road at the cut pulled straight, its mean row below, and what was read off."""
    s, e, rgb, mean = seen
    im = Image.fromarray(np.clip(np.nan_to_num(rgb), 0, 255).astype("u1")[::-1]).resize((len(e), 360))
    high = 130
    out = Image.new("RGB", (len(e), 360 + high + 18), (18, 18, 18))
    out.paste(im, (0, 18))
    d = ImageDraw.Draw(out)
    col = lambda v: (v - e[0]) / ACROSS
    d.line([(i, 18 + 360 + high - 6 - max(0, min(float(v), 100)) * 1.1) for i, v in enumerate(np.nan_to_num(mean))], fill=(230, 230, 230))
    for q in n["lines"]:
        d.line([(col(q["at"]), 378), (col(q["at"]), 378 + high)], fill=(80, 200, 255))
        d.text((col(q["at"]) + 2, 380), f"{q['at']:.2f}\n{100 * q['share']:.0f}%", fill=(80, 200, 255))
    for v, colour in ((n["paved_between"], (255, 150, 40)), (n["lanes_between"], (90, 255, 110))):
        for x in v:
            if x is not None:
                for a in range(18, 378, 24):
                    d.line([(col(x), a), (col(x), a + 8)], fill=colour)
                d.line([(col(x), 378 + high - 14), (col(x), 378 + high)], fill=colour, width=3)
    d.line([(0, 18 + 180), (14, 18 + 180)], fill=(255, 60, 60), width=2)
    d.text((4, 3), f"{name}  " + said(n), fill=(255, 255, 255))
    return out


def look(way, a, b, wide=30.0):
    """The road from metre `a` to metre `b` pulled straight along its line, ahead is up, with its metres beside it: to find a good place for a cut, or to see what stands along a tile."""
    photo = squares.Photo(way.about["photo"], way.store / "photo")
    m, e = np.arange(a, b, 0.5), np.arange(-wide, wide, 0.1)
    c, t = way.at(m), way.heading(m, 15)
    p = c[:, None] + e[None, :, None] * np.stack([t[:, 1], -t[:, 0]], 1)[:, None] + way.zero
    photo.fetch(sorted({q for u in c[::50] for q in photo.blocks((u + way.zero)[None], wide + 30)}))
    im = Image.fromarray(np.clip(np.nan_to_num(photo.at(p)), 0, 255).astype("u1")[::-1])
    out = Image.new("RGB", (len(e) + 52, len(m)), (18, 18, 18))
    out.paste(im, (52, 0))
    d = ImageDraw.Draw(out)
    for v in np.arange(np.ceil(a / 10) * 10, b, 10):
        y, big = len(m) - 1 - (v - a) / 0.5, v % 50 == 0
        d.line([(52 - (12 if big else 5), y), (52, y)], fill=(255, 255, 255))
        if big:
            d.text((2, y - 6), f"{v % way.long if way.closed else v:.0f}", fill=(255, 255, 255))
    file = way.folder / "looks" / f"{a:.0f}-{b:.0f}.jpg"
    file.parent.mkdir(parents=True, exist_ok=True)
    out.save(file, quality=88)
    print(file)


def stack(pictures):
    out = Image.new("RGB", (max(p.width for p in pictures), sum(p.height + 6 for p in pictures)), (60, 60, 60))
    y = 0
    for p in pictures:
        out.paste(p, (0, y))
        y += p.height + 6
    return out


# --- for whoever makes a tile ----------------------------------------------------------------------------------------
def hold(metre, places, up, tilt, strand_, closed_long=None):
    """A tile's own road, a row a metre or so, run into the finished piece at a cut: within HELD metres of it the rows are the piece's, over RUN metres more they go over into the tile's own,
    without a corner. `metre`: of the road, growing. -> places, up, tilt."""
    rows = np.asarray(strand_["rows"], float)
    m, d = np.asarray(metre, float), None
    d = m - strand_["metre"]
    if closed_long:
        d = (d + closed_long / 2) % closed_long - closed_long / 2
    w = smooth((HELD + RUN - np.abs(d)) / RUN)
    on = w > 0
    if not on.any():
        return places, up, tilt
    # Beyond its ends the piece goes on as it left: the same bend, the same change of slope.
    at = lambda k, deg: np.where(np.abs(d[on]) <= HELD, np.interp(d[on], rows[:, 0], rows[:, k]), np.polyval(np.polyfit(rows[:, 0], rows[:, k], deg), d[on]))
    places, up, tilt = np.array(places, float), np.array(up, float), np.array(tilt, float)
    new = np.stack([at(1, 3), at(2, 3)], 1)
    places[on] += w[on, None] * (new - places[on])
    up[on] += w[on] * (at(3, 4) - up[on])
    tilt[on] += w[on] * (at(4, 2) - tilt[on])
    return places, up, tilt
