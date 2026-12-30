"""What repeats along a road, found by a program: small dark spots on the paving (grates, lids) in rows at even steps, posts at the edge of the road; and `way.py like WAY TILE --at METRE,RIGHT`: whatever looks like the thing at that place.

An eye tires of the fortieth grate and a small model leaves them out. A program does not know what a spot is, but it finds every other one: first take away what goes on along the road (paint, joints, rims, rails), then what is left is what
stands by itself."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter, uniform_filter
from scipy.spatial import cKDTree
from scipy.stats import binom

import photos

DOT = 0.1  # metres a dot: finer than the photo, so that nothing is lost between its dots
FAR = (5.0, 60.0)  # steps that a row may have, metres


def strip(road, photo, k, a, b, lo, hi):
    """The photo pulled straight: metres `a` to `b` of stretch `k`, `lo` to `hi` metres to the right."""
    m, e, out = np.arange(a, b, DOT), np.arange(lo, hi, DOT), []
    for i in range(0, len(m), 2500):
        out.append(np.nan_to_num(photo.at(road.at(k, m[None, i : i + 2500], e[:, None])[..., :2] + road.zero + road.way.zero)))
    return np.clip(np.concatenate(out, 1), 0, 255).astype("f4")


def alone(rgb, along_m=5.0):
    """Without what goes on along the road."""
    n = int(along_m / DOT / 2) * 2 + 1
    # Every third dot is enough for the middle of so many, and nine times as fast.
    few = [median_filter(rgb[:, ::3, c], (1, n // 3), mode="nearest") for c in range(rgb.shape[2])]
    return rgb - np.stack([np.repeat(f, 3, 1)[:, : rgb.shape[1]] for f in few], -1)


def spots(rest, a, lo, pale=False, wide=0.5, least=8.0, stands=2.5):
    """Small spots darker (`pale`: lighter) than what lies before and behind them, about `wide` metres large, in `rest`, what `alone` left: [(metre, metres to the right, how much)]."""
    h = gaussian_filter(rest.mean(2), 0.3 * wide / DOT) * (1 if pale else -1)
    near = np.sqrt(uniform_filter(h * h, (5, 121)))
    i, j = np.nonzero((h == maximum_filter(h, (9, 21))) & (h > least) & (h > stands * np.maximum(near, 2)))
    return np.stack([a + j * DOT, lo + i * DOT, h[i, j]], 1)


def uneven(step):
    """So far from its even place a thing of a row may stand."""
    return 0.7 + 0.012 * step


def chain(m, least=5, steps=FAR):
    """Of places along a line the longest row at even steps: (which of them, the metres of all of them, the step), those included that are missing in between; None if there is no row.
    Steps on a real road are uneven by a few hands' breadth, so each is measured from the last one and not from the first."""
    m = np.asarray(m, float)
    if len(m) < least:
        return None
    gap = (m[None] - m[:, None])[np.triu_indices(len(m), 1)]
    gap = gap[(gap > steps[0]) & (gap < steps[1])]
    if len(gap) < least - 1:
        return None
    count, edge = np.histogram(gap, np.arange(steps[0], steps[1] + 0.5, 0.5))
    count = np.convolve(count, (1, 1, 1), "same")
    best = None
    for d in edge[np.argsort(-count, kind="stable")[:8]] + 0.25:
        score, before = np.ones(len(m)), np.full(len(m), -1)
        for i in range(len(m)):
            for j in range(i - 1, -1, -1):
                n = round((m[i] - m[j]) / d)
                if n > 3:
                    break
                if n and abs(m[i] - m[j] - n * d) < uneven(d):
                    s = score[j] + 1 - 0.8 * (n - 1) - 0.2 * abs(m[i] - m[j] - n * d)
                    if s > score[i]:
                        score[i], before[i] = s, j
        i = int(np.argmax(score))
        if best is None or score[i] > best[0]:
            some, s = [], score[i]
            while i >= 0:
                some.append(i)
                i = before[i]
            best = (s, some[::-1], d)
    _, some, d = best
    at = m[some]
    n = np.maximum(1, np.round(np.diff(at) / d).astype(int))
    if len(some) < least or len(some) < 0.7 * (n.sum() + 1):
        return None
    # Among many spots that lie anyhow some always make a row. How often would so many of them, by chance?
    hit = min(0.9, 2 * uneven(d) * len(m) / max(m[-1] - m[0], 1))
    if binom.sf(len(some) - 1, n.sum() + 1, hit) * len(m) * 40 > 0.01:
        return None
    every = np.r_[at[0], np.concatenate([p + (q - p) * np.arange(1, c + 1) / c for p, q, c in zip(at[:-1], at[1:], n)])]
    return some, every, float((at[-1] - at[0]) / n.sum())


def rows(places, near=0.2, least=5, steps=FAR):
    """Rows among places [(metre, metres to the right, ...)]: [(metres, metres to the right, step, how many of them were seen)], the longest first."""
    left, out = np.asarray(places, float), []
    while len(left) >= least:
        found = []
        for o in np.arange(left[:, 1].min(), left[:, 1].max() + 0.1, 0.1):
            at = np.flatnonzero(np.abs(left[:, 1] - o) < near)
            at = at[np.argsort(left[at, 0])]
            c = chain(left[at, 0], least, steps)
            if c:
                found.append((len(c[0]), at[c[0]], c))
        if not found:
            break
        n, which, (_, every, step) = max(found, key=lambda q: q[0])
        out.append((every, float(np.median(left[which, 1])), step, n))
        side, first, last = out[-1][1], every[0] - 1, every[-1] + 1
        left = left[~((np.abs(left[:, 1] - side) < 0.5) & (left[:, 0] > first) & (left[:, 0] < last))]
    return out


# Posts at the edge of a road, as most countries have them: so high, so far apart, and nearer to each other in bends: (radius, step), metres. A recipe's [posts] may say it otherwise.
POSTS = {"high_m": (0.8, 1.5), "each_m": (50.0, 25.0), "in_bends": ((25, 3), (50, 5), (100, 10), (300, 20), (500, 40), (600, 50))}


def might_be_posts(m, off, high, over_road, light, last, beside, limits=POSTS["high_m"], reach=(-3.0, 4.5)):
    """The laser's points that could be the top of a post, and how much each looks like one: rows of metre, metres to the side, `beside` (metres from the asphalt's rim outwards), how much like a post, whether it stands at a rail. A post is hit by one to three points only, so what counts is what lies
    round them: nothing higher, few points beyond it (bushes), no others as high beside it, a hand higher than the rail that goes on along the road, and light sent back (leaves send little). `over_road`: height over the road's own surface, which counts where the bare ground lies far below, on a bridge."""
    near = (beside > reach[0] - 2) & (beside < reach[1] + 3)
    h = np.where((high - over_road > 1.2) & (beside < 2.5), over_road, high)
    near &= (h > 0.3) & (h < 9)
    q, h, b, light, last = np.stack([m, off], 1)[near].astype(float), h[near].astype(float), beside[near], light[near].astype(float), last[near]
    if not len(q):
        return np.zeros((0, 5))
    tree, out, middle = cKDTree(q), [], (limits[0] + limits[1]) / 2
    for i in np.flatnonzero((h > limits[0]) & (h < limits[1]) & (b > reach[0]) & (b < reach[1])):
        j = np.array(tree.query_ball_point(q[i], 5.0))
        along, away, r, tall = q[j, 0] - q[i, 0], b[j] - b[i], np.hypot(*(q[j] - q[i]).T), h[j]
        if ((tall > h[i] + 1e-6) & (tall < limits[1] + 0.1) & (np.abs(along) < 0.45) & (np.abs(away) < 0.8)).any():
            continue  # not its top
        on = (np.abs(away) < 0.55) & (np.abs(along) > 0.6) & (tall < limits[1] + 0.1)
        over = h[i] - (np.percentile(tall[on], 85) if on.sum() >= 3 else 0.0)
        bushes, taller, others = ((away > 0.55) & (r < 1.3)).sum(), (tall[r < 0.7] > limits[1] + 0.1).sum(), ((tall > h[i] - 0.08) & (r > 0.45) & (r < 1.3) & (away > -0.55)).sum()
        like = 2.0 - 0.7 * ((h[i] - middle) / 0.2) ** 2 + 0.5 * (1 - last[i]) - 0.2 * min(bushes, 10) - 0.5 * min(others, 5) - 0.5 * min(taller, 2) - 0.6 * max(b[i] - 2.5, 0)
        like += 0.6 * np.clip((light[i] - 800) / 300, -1, 1) + (np.clip((over - 0.14) / 0.08, -3, 1) if on.sum() > 2 else 0.3)
        out.append((q[i, 0], q[i, 1], b[i], like, on.sum() > 2))
    return np.array(out, float).reshape(-1, 5)


def best_row(c, steps, anew=3.0, missing=0.9, most=3, aside=1.5):
    """The best way along the road through places as `might_be_posts` has them, sorted by metre: high in likeness, at the steps that `steps(metre)` allows, as far from the rim as the one before; at most `most` may be missing between two. [(which, how many are missing before it)]"""
    m, off, beside, like = c[:, :4].T
    best, back, gaps = like.copy(), np.full(len(c), -1), np.zeros(len(c), int)
    for i in range(len(c)):
        for j in range(i - 1, -1, -1):
            g = m[i] - m[j]
            if g < 0.4 * min(steps((m[i] + m[j]) / 2)):  # nobody sets two so close
                continue
            if g > max(steps(m[i])) * (most + 1) + 12:
                break
            cost, k = 99.0, 0
            for d in steps((m[i] + m[j]) / 2):
                n = max(1, round(g / d))
                if n <= most + 1:
                    miss = abs(g - n * d)
                    v = min(0.5 * (miss / (0.044 * d * n**0.5 + 0.8)) ** 2, 0.8 + 0.05 * miss) + missing * (n - 1)  # one that had to give way to a bay or a mouth stands some metres off
                    if v < cost:
                        cost, k = v, n - 1
            v = best[j] + like[i] - cost - aside * min(abs(beside[i] - beside[j]), abs(off[i] - off[j]), 1.5)
            if v > best[i]:
                best[i], back[i], gaps[i] = v, j, k
        before = np.flatnonzero(m[:i] < m[i] - 12)  # it may begin anew after any stretch without posts
        if len(before):
            j = before[np.argmax(best[before])]
            if best[j] + like[i] - anew > best[i]:
                best[i], back[i], gaps[i] = best[j] + like[i] - anew, j, 0
    i, way = int(np.argmax(best)), []
    while i >= 0:
        way.append((i, int(gaps[i])))
        i = back[i]
    return way[::-1]


def posts(road, k, p, rim, side=1, rule=None):
    """The posts along one side (1 right, -1 left) of a whole stretch. `p`: its laser's points, a table with metre, off, high (over the ground), up, light, last. `rim`: metre and rim of the asphalt on that side. Rows of metre, metres to the right, seen (1) or only reckoned between two that are (0), at a rail (1).
    Over a whole tile at once: a row that is cut into pieces is no row. Measured on six kilometres whose posts were known: of a hundred that the laser hit it names ninety-five."""
    rule, part = POSTS | (rule or {}), road.parts[k]
    q = part["m"]
    over_road = p["up"] - np.interp(p["metre"], q, part["up"]) - np.interp(p["metre"], q, part["tilt"]) * p["off"]
    c = might_be_posts(p["metre"], p["off"], p["high"], over_road, p["light"], p["last"], (p["off"] - np.interp(p["metre"], rim[:, 0], rim[:, 1])) * side, rule["high_m"])
    c = c[c[:, 3] > -1]
    if not len(c):
        return np.zeros((0, 4))
    c = c[np.argsort(c[:, 0], kind="stable")]
    radius, step = np.array(rule["in_bends"], float).T
    steps = lambda m: {*rule["each_m"], float(np.interp(1 / max(abs(np.interp(m, q, part["bend"])), 1e-6), radius, step))}
    out, last = [], None
    for i, missing in best_row(c, steps):
        if last is not None and not missing:  # a longer gap: where whole steps fit into it the row goes on, only the laser saw none
            g, d = c[i, 0] - c[last, 0], max(steps((c[i, 0] + c[last, 0]) / 2))
            missing = round(g / d) - 1 if g < 8.5 * d and abs(g - round(g / d) * d) < 0.12 * d else 0
        for n in range(1, missing + 1):
            f = n / (missing + 1)
            out.append((*(c[last, :2] + f * (c[i, :2] - c[last, :2])), 0, c[last, 4]))
        out.append((*c[i, :2], 1, c[i, 4]))
        last = i
    return np.array(out, float)


def written(road, m):
    """Metres as people write them: on a closed road they begin again at nought."""
    return [round(float(v) % road.way.long if road.way.closed else float(v), 1) for v in m]


def proposals(road, photo, rims, found, k, a, b):
    """What stands or lies in rows on a piece of road, as entries for the reader's file, each still without its name. `rims`: metre, left and right rim of the asphalt; `found`: what `posts` gave for the whole stretch."""
    part = road.parts[k]
    lo, hi = -10.0, 18.0
    out = []

    def entry(at, right, say):
        return "\n".join(["[[row]]", f"stretch = {k + 1}", 'what = "?"', f"at_m = {json.dumps(written(road, at))}", f"right = {right if isinstance(right, float) else json.dumps(right)}", f'why = "the program: {say}"', ""])

    s = spots(alone(strip(road, photo, k, a, b, lo, hi)), a, lo)
    on = lambda n: np.interp(s[:, 0], part["m"], part[n])
    s = s[(s[:, 1] > on("paved_left") - 1) & (s[:, 1] < np.interp(s[:, 0], rims[:, 0], rims[:, 2]) + 0.6) & ((s[:, 1] < on("lanes_left") - 0.2) | (s[:, 1] > on("lanes_right") + 0.3))]  # between the dashes of a painted line the asphalt is dark too
    out += [entry(at, round(right, 2), f"small dark spots on the paving, about every {step:.1f} m, {n} of {len(at)} seen, the others filled in between") for at, right, step, n in rows(s)]
    here = found[(found[:, 0] >= a) & (found[:, 0] < b)]
    for seen, say in ((1, "seen in the laser as narrow things about a metre high beside the asphalt, at the steps of a row of posts"), (0, "posts NOT seen, only reckoned between two that were; take out those that no photograph shows")):
        for rail in (1, 0):
            one = here[(here[:, 2] == seen) & (here[:, 3] == rail)]
            if len(one):
                out.append(entry(one[:, 0], one[:, 1].round(2).tolist(), say + (", at a rail" if rail else ", no rail there")))
    return out


def like(road, k, a, b, at, wide=0.8, sure=0.6, picture=None):
    """Whatever looks like the thing at `at` (metre, metres to the right) between the metres `a` and `b`: [(metre, metres to the right, how alike)]; printed as entries, and drawn, each enlarged and with its number."""
    import cv2
    import squares

    photo = squares.Photo(road.way.about["photo"], road.way.store / "photo")
    lo, hi = max(-30.0, at[1] - 14), min(30.0, at[1] + 14)
    rgb = strip(road, photo, k, min(a, at[0] - 8), max(b, at[0] + 8), lo, hi)
    first, rest = min(a, at[0] - 8), alone(rgb, max(5.0, 4 * wide)).astype("f4")
    n = int((wide / 2 + 0.4) / DOT)
    i, j = round((at[1] - lo) / DOT), round((at[0] - first) / DOT)
    # Somebody who points at a small thing misses it by a hand: onto the strongest place close by.
    strong = gaussian_filter(np.abs(rest).mean(2), 1.5)[max(i - 4, 0) : i + 5, j - 5 : j + 6]
    di, dj = np.unravel_index(strong.argmax(), strong.shape)
    i, j = min(max(max(i - 4, 0) + di, n), len(rest) - n - 1), min(max(j - 5 + dj, n), rest.shape[1] - n - 1)
    one = rest[i - n : i + n + 1, j - n : j + n + 1]
    alike = cv2.matchTemplate(rest, one, cv2.TM_CCORR_NORMED)
    strength = cv2.matchTemplate(rest, one, cv2.TM_CCORR) / float((one * one).sum())
    y, x = np.nonzero((alike == maximum_filter(alike, 2 * int(max(1.0, 1.2 * wide) / DOT) + 1)) & (alike > sure) & (strength > 0.4) & (strength < 2.5))
    found = np.stack([first + (x + n) * DOT, lo + (y + n) * DOT, alike[y, x]], 1)
    found = found[np.lexsort((found[:, 0], np.round(found[:, 1])))]
    print(f"the thing at metre {first + j * DOT:.1f}, {lo + i * DOT:+.1f}; {len(found)} places look like it (1 is the same, under 0.7 look twice)")
    line = found[(np.abs(found[:, 1] - (lo + i * DOT)) < 0.6) & (found[:, 2] > 0.7)]
    line = line[np.argsort(line[:, 0])]
    if len(line) > 1:
        print(f'\n[[row]]\nstretch = {k + 1}\nwhat = "?"\nat_m = {json.dumps(written(road, line[:, 0]))}\nright = {json.dumps(line[:, 1].round(2).tolist())}\nwhy = "all that look alike in one line along the road"')
    print("\nnumber  metre    right  alike")
    for q, (m, right, r) in enumerate(found, 1):
        print(f"{q:5}  {written(road, [m])[0]:8.1f}  {right:+6.2f}  {r:.2f}")
    if picture:
        half, big = 25, 4
        page = Image.new("RGB", (10 * (2 * half * big + 6), (min(len(found), 80) + 9) // 10 * (2 * half * big + 22)), (16, 16, 16))
        for q, (m, right, r) in enumerate(found[:80]):
            u, v = round((right - lo) / DOT), round((m - first) / DOT)
            cut = np.pad(rgb, ((half, half), (half, half), (0, 0)))[u : u + 2 * half, v : v + 2 * half].astype("u1")
            to = (q % 10 * (2 * half * big + 6), q // 10 * (2 * half * big + 22))
            page.paste(Image.fromarray(cut).resize((2 * half * big, 2 * half * big), Image.BICUBIC), (to[0], to[1] + 18))
            ImageDraw.Draw(page).text(to, f"{q + 1}: {written(road, [m])[0]:.0f} {right:+.1f}", fill="yellow", font=photos.font(14))
        page.save(picture)
        print(f"\n{picture}: each of them, 5 m wide")
    return found
