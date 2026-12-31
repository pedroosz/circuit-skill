"""trace: everything the machine finds by itself, with how sure it is, into `trace.json` for the page and for `write`."""

import json
import time

import numpy as np
from scipy import ndimage as nd
from scipy.signal import savgol_filter

import asbuilt
import beside
import built
import crossings
import ground
import levels
import road
from sources import Place, choose_lap

NODE = 10.0  # metres from node to node of the road; a kart track has closer bends


def rounded(points, digits=2):
    return np.round(np.asarray(points, float), digits).tolist()


def unseen(recipe, laser):
    """Every road gets a crown and every kerb a shape. A photo shows where they are; how high, only a laser."""
    return [] if laser else ["crown", *(["kerb shape and height"] if recipe.get("kerbs") else [])]


def trace(recipe, folder):
    clock = time.time()

    def say(what):
        nonlocal clock
        print(f"{what} ({time.time() - clock:.0f} s)")
        clock = time.time()

    place = Place(recipe["where"], recipe.get("metres"))
    about = json.loads((folder / "sources.json").read_text())
    print(f"what there is: {about['about']}")
    p = dict(np.load(folder / "points.npz")) if (folder / "points.npz").is_file() else None
    photo = dict(np.load(folder / "photo.npz")) if (folder / "photo.npz").is_file() else None
    model = dict(np.load(folder / "heights.npz")) if (folder / "heights.npz").is_file() else None
    lap, pit = choose_lap(recipe, place, folder, say=False)
    how = ground.known(folder)
    close = recipe.get("close_m", 90)
    box = np.r_[np.floor(lap.min(0)) - close - 5, np.ceil(lap.max(0)) + close + 5]
    weak = []

    # --- pictures and the bare ground ---
    if p is not None or photo is not None:
        grid, rgb, light, has_colour = ground.pictures(folder, p, box, photo)
        grid.sharp = max(grid.cell, float(photo["cell"]) if photo is not None else 0)
    else:
        grid = ground.Grid(box, 1.0)
        rgb, light, has_colour = np.full((grid.h, grid.w, 3), 60, "f4"), None, False
        ground.Image.fromarray(rgb.astype("u1")).save(folder / "above.png")
    blind = p is None and photo is None
    if photo is not None and p is not None and recipe.get("photo", {}).get("newer"):
        # Paved anew since the laser flew: what the ground looks like says the photo alone, the laser how high it lies.
        light = None
    coarse = p is None and (photo is None or float(photo["cell"]) > 0.7)
    say("pictures from above")
    if p is not None:
        wide = ground.Grid(np.r_[p["x"].min(), p["y"].min(), p["x"].max(), p["y"].max()], 1.0)
        bare, empty = ground.bare_ground(wide, p)
        p["high"] = (p["z"] - wide.at(bare, np.stack([p["x"], p["y"]], 1))).astype("f4")
        roofs = ground.tops(wide, p)
        say(f"bare ground, {100 * (1 - empty.mean()):.0f} % of it seen")
    else:
        wide = ground.Grid(model["box"], float(model["cell"]))
        empty = ~np.isfinite(model["z"])
        bare = ground.smooth_holes(model["z"])
        roofs = None
        if how == "rough":
            # The world's model has roofs and tree tops in it: only what is as wide as a hill is believed.
            bare = nd.gaussian_filter(nd.median_filter(bare, 7), 60 / wide.cell)

    # --- the road ---
    shift = np.zeros(2)
    if coarse and not blind:
        shift = road.shift_of(grid, rgb, light, lap)
        print(f"  the map lies {shift[0]:+.0f} m east, {shift[1]:+.0f} m north beside the picture: moved")
    if blind:
        c, _, right = road.frame(lap[:-1])
        half = float(recipe.get("width_m", 12)) / 2
        l, r = np.full(len(c), half), np.full(len(c), half)
        sure = [np.zeros(len(c))] * 2
        weak.append((0, 0, "edge", f"no picture: the road is the map's line, {2 * half:.0f} m wide by guess"))
    else:
        least = float(recipe.get("narrowest_m", 5 if recipe.get("kart") else 8))
        c, right, l, r, sure, _ = road.follow(grid, rgb, light, has_colour, lap + shift,
                                                  narrow=least / 2, wide=float(recipe.get("widest_m", 22)) / 2)
        if not coarse and light is None and float(photo["cell"]) <= 0.7:
            for reach in (4.5, 2.2, 1.5):
                (l, r), line = road.to_paint(grid, rgb, c, right, l, r, reach)
                l, r, *line, _ = road.apart(l, r, *line, least)
                c, right, l, r, more = road.centred(c, right, l, r, *line, *sure)
                sure = more[2:]
            # An edge that has its white line is sure, whatever lies beyond.
            sure = [np.where(on > 0, np.maximum(s, 0.8), s) for on, s in zip(more[:2], sure)]
            print(f"  painted lines beside the road: {100 * more[0].mean():.0f} % left, {100 * more[1].mean():.0f} % right")
        if coarse:
            cell = float(photo["cell"])
            c, right, l, r, high = road.fine_edges(grid, rgb, c, right, l, r, cell, float(recipe.get("narrowest_m", 8)) / 2, float(recipe.get("widest_m", 22)) / 2)
            sure = [np.clip(h / max(np.median(h), 1), 0, 1) * np.clip(1.4 - np.abs(v - np.median(v)), 0, 1) for h, v in zip(high, (l, r))]
            print(f"  edges to a tenth of the picture's points: width {np.percentile(l + r, 5):.1f} {np.median(l + r):.1f} {np.percentile(l + r, 95):.1f} m; not to be trusted {100 * (np.minimum(*sure) < 0.3).mean():.0f} %")
            # A pale line painted at the edge makes the dark road look narrower than it is.
            l, r = (v + float(recipe.get("line_m", 0)) for v in (l, r))
        if coarse:
            ends = [c + side * right * v[:, None] for side, v in ((-1, l), (1, r))]
            c, right, l, r = road.calm(c, right, l, r, np.minimum(*sure), float(recipe.get("wave_m", 60)))
            off = [np.abs(road.reach_to(c, right, side, e) - v) for side, e, v in ((-1, ends[0], l), (1, ends[1], r))]
            sure = [np.interp(np.arange(len(c)), np.linspace(0, len(c), len(v), endpoint=False), v, period=len(c)) for v in sure]
            for name, o, s in zip(("left", "right"), off, sure):
                k = int(np.argmax(np.where(np.isfinite(o) & (s > 0.6), o, 0)))
                print(f"  {name} edge drawn calm: {np.nanmedian(o):.2f} m beside what was measured, most {o[k]:.1f} m at {c[k].round()}")
            weak.append((0, 0, "edge", f"the picture's points are {photo['cell']:g} m wide: the edges are true to some decimetres at best"))
        if recipe.get("edge"):
            l, r, *drawn = road.by_hand(c, right, l, r, recipe["edge"])
            c, right, l, r, more = road.centred(c, right, l, r, *drawn, *sure)
            sure = [np.where(on, 1.0, s) for on, s in zip(more[:2], more[2:])]
    start = place.line([recipe["start"]])[0]
    first = int(np.hypot(*(c - start).T).argmin())
    if np.hypot(*(c[first] - start)) > 60:
        print("  the recipe's start lies more than 60 m from the road: the nearest place is taken")
        weak.append((0, 0, "start", "the start line of the recipe lies far from the road"))
    c, right, l, r = (np.roll(v, -first, 0) for v in (c, right, l, r))
    sure = [np.roll(v, -first) for v in sure]
    entries = levels.said(recipe)
    if not blind:
        for q in entries["tunnel"]:
            c, right, l, r = levels.through(c, right, l, r, *(int(round(v)) for v in levels.on_metres(q["along"], len(c), len(c))), lap + shift)
    design, even = None, False
    by_list = recipe.get("built") or {}
    # What the edges say, metre by metre, is not yet a road: it is drawn anew as somebody builds one, and laid on them. All that is found
    # beside the road is measured from this line, so it comes first.
    if not blind and not by_list.get("bends") and recipe.get("built") is not False:
        fine = (grid, rgb) if photo is not None and float(photo["cell"]) <= 0.7 else None
        mark = levels.marks(entries, len(c), len(c))
        hidden = levels.below(c, l, r, levels.meetings(c), mark)
        if p is not None:
            # What looks like the road's edge under a bridge is the rim of its deck.
            at, high, *_ = road.heights(p, c, right, l, r)
            for a, b in road.decks(high):
                hidden[np.arange(at[a] - 6, at[a] + 2 * (b - a) + 6) % len(c)] = True
        even = True
        c, right, half, bend, (_, sl, _, sr) = asbuilt.build(c, right, l, r, sure, fine, recipe.get("edge"), print, hidden, least, mark == levels.TUNNEL)
        for a, b in stretches(half < least / 2 + 0.05, 4):
            weak.append((a, b % len(half), "edge", f"the road is only {2 * half[np.arange(a, b + 1) % len(half)].min():.1f} m wide here: both edges follow the same line. Say where they are, with an [[edge]] on each side"))
        l, r, sure = half, half.copy(), [sl, sr]
    elif by_list:
        line, c, right, half, seen = built.build(grid, rgb, c, (l + r) / 2, print, by_list)
        bend = line.bend(len(c))
        l, r, sure, design = half, half.copy(), [seen[1], seen[3]], built.stretches(line, half, seen)
        print("  from    to  which     radius  width           beside the picture's edges, mostly and at most")
        for a, b, kind, tight, w0, w1, usual, most in design:
            print(f"  {a:6.0f} {b:6.0f} {kind:9} {tight or '':6} {w0:5.2f} {w1:5.2f} {'' if usual is None else f'{usual:12.2f} {most:5.2f}'}")
    n = len(c)
    # What the open map drew is moved so that its lap lies on the found one.
    if not blind:
        moved = lap + shift
        for _ in range(8):
            d, k = beside.cKDTree(c).query(moved)
            step = c[k] - moved
            shift = shift + np.median(step[d < 15], 0) if (d < 15).any() else shift
            moved = lap + shift
    mark = levels.marks(entries, n, n)
    tunnels = mark == levels.TUNNEL
    say("road")

    if p is not None:
        at, high, bank, error, count, between, passes = road.heights(p, c, right, l, r)
        high[np.convolve(np.r_[tunnels[-4:], tunnels, tunnels[:4]], np.ones(9), "valid")[at] > 0] = np.nan  # there the laser sees the hill, and at its mouths a bit of both
        for a, b in road.decks(high):
            high[np.arange(a, b) % len(at)] = np.nan
            if not even:
                c, right, l, r = road.under(c, right, l, r, at[a], at[a] + 2 * (b - a))
            weak.append((at[a], at[b % len(at)], "height", "a bridge over the road: its deck was taken out of the heights, the edges under it are a guess"))
        known = np.isfinite(high)
        if known[~tunnels[at]].mean() < 0.8:
            raise SystemExit("the road has no laser points over long stretches: is this the right survey?")
        high, before, after = road.level_passes(at, c, high, passes)
        fix = lambda v: np.interp(at, at[known], v[known], period=n)
        raw = fix(high)
        # Hills longer than the window stay as they are (a curve of the third degree goes through them), noise goes.
        smooth = savgol_filter(raw, 15, 3, mode="wrap")
        bank = savgol_filter(fix(bank), 17, 2, mode="wrap")
        rough = raw - smooth
        print(f"  heights: {smooth.min():.1f} to {smooth.max():.1f} m; one place is sure to {100 * np.nanmedian(error):.1f} cm; left over beside the smooth line {100 * rough.std():.1f} cm")
        print(f"  passes of the aeroplane differ by {100 * before[0]:.1f} cm (worst {100 * before[1]:.1f}), levelled {100 * after[0]:.1f} cm (worst {100 * after[1]:.1f})")
        for a, b in stretches((~known | (count < 60)) & ~tunnels[at], 3):
            weak.append((at[a], at[b % len(at)], "height", "few or no laser points on the road here: under a bridge or trees?"))
        for a, b in stretches(np.abs(rough) > 0.035, 1):
            weak.append((at[a], at[b % len(at)], "height", f"the ground jumps by {100 * np.abs(rough[np.arange(a, b + 1) % len(at)]).max():.0f} cm: a real edge, a repair or a car that stood there?"))
        agree = {"before_cm": rounded(np.array(before) * 100, 1), "after_cm": rounded(np.array(after) * 100, 1)}
    else:
        at = np.arange(0, n, 2)
        smooth = wide.at(bare, c[at]).astype(float)
        if "contours" in recipe.get("heights", {}):
            # Between two lines a metre or two apart in height the land is a guess, and a road does not follow every wave of a guess.
            smooth = built.calm(smooth, 2.0, float(recipe.get("wave_height_m", 150)), 6)
            bank = np.zeros(len(at))
            weak.append((0, 0, "height", "heights come from contour lines: the hills are true to a metre or so; small crests, bumps and the bank are not in them"))
        elif how != "rough":
            smooth = savgol_filter(nd.median_filter(smooth, 9, mode="wrap"), 31, 3, mode="wrap")
            if how == "drawn" and "wave_height_m" in recipe:
                smooth = built.calm(smooth, 2.0, float(recipe["wave_height_m"]), 6)
            side = [wide.at(bare, c[at] + s * right[at] * (r if s > 0 else l)[at][:, None] * 0.6) for s in (-1, 1)]
            bank = savgol_filter((side[1] - side[0]) / (0.6 * (l + r)[at]), 41, 2, mode="wrap") if how == "measured" else np.zeros(len(at))
            weak.append((0, 0, "height", f"heights come from a model with cells of {round(wide.cell, 1):g} m: bumps are not in it" + ("" if how == "measured" else ", nor the bank")))
        else:
            smooth = nd.gaussian_filter1d(smooth, 40, mode="wrap")
            bank = np.zeros(len(at))
            weak.append((0, 0, "height", "heights are the world's 30 m model, true to some metres; bank is not known"))
        up = np.interp(np.arange(n), at, smooth, period=n)
        for q in entries["tunnel"]:  # the model has the hill, the road goes through it from mouth to mouth
            a, b = (int(round(v)) for v in levels.on_metres(q["along"], n, n))
            up[np.arange(a, b + 1) % n] = np.linspace(up[(a - 4) % n], up[(b + 4) % n], b - a + 1)
        up, raised = levels.raised(up, entries, levels.meetings(c), mark, n)
        weak += [(a, b, "height", said) for a, b, said in raised]
        smooth = up[at]
        print(f"  heights: {smooth.min():.1f} to {smooth.max():.1f} m, from the "
              + ("contour lines" if "contours" in recipe.get("heights", {}) else "height model"))
        agree = None

    up = np.interp(np.arange(n), at, smooth, period=n)
    for i, k, h in levels.unsaid(levels.meetings(c, up), mark):
        weak.append((i, i, "crossing", levels.which(i, k, h)))
    kerb = []
    if has_colour and (photo is None or float(photo["cell"]) < 0.4):
        for side, (look, width) in zip(("left", "right"), road.kerbs(grid, rgb, light, c, right, l, r)):
            on = road.runs(look > 0.35, 8, 8)
            for a, b in stretches(on, 1):
                m = np.arange(a, b + 1) % n
                q = look[m].mean()
                if q >= 0.55 and np.median(width[m]) > 2.7:
                    weak.append((a, b % n, "kerb", f"{side}: a kerb {np.median(width[m]):.1f} m wide: or is it painted ground?"))
                if q < 0.55 or len(m) < 12:
                    on[m] = False
                if 0.42 < q < 0.7 and len(m) >= 12:
                    weak.append((a, b % n, "kerb", f"{side}: {'is' if on[m[0]] else 'no'} kerb, but only {100 * q:.0f} % like one"))
            kerb.append(on)
    else:
        kerb = [np.zeros(n, bool), np.zeros(n, bool)]
        if not recipe.get("kerbs"):
            weak.append((0, 0, "kerb", "no picture fine enough for kerbs: put them in by hand, on the page or in the recipe"))
    if not blind:
        for side, (s, w) in (("left", (sure[0], l)), ("right", (sure[1], r))):
            for a, b in stretches(road.runs(s < 0.42, 2, 6), 1):
                weak.append((a, b % n, "edge", f"{side} edge: only {100 * s[np.arange(a, b + 1) % n].min():.0f} % sure"))
            jump = np.abs(w - np.roll(w, 12)) > 1.6
            for a, b in stretches(road.runs(jump, 1, 15), 1):
                weak.append(((a - 6) % n, (b - 6) % n, "edge", f"{side} edge: the road grows or shrinks by {np.abs(w - np.roll(w, 12))[np.arange(a, b + 1) % n].max():.1f} m within a few metres"))
    # What no data gives stands in the recipe, by hand: [from, to, value], metres after the start.
    guessed = unseen(recipe, p is not None)
    span = lambda a, b: (np.arange(n) >= a) & (np.arange(n) <= b) if a <= b else (np.arange(n) >= a) | (np.arange(n) <= b)
    whole = np.interp(np.arange(n), at, bank, period=n)
    if recipe.get("bank"):
        for a, b, v in recipe["bank"]:
            whole[span(a, b)] = np.tan(np.radians(v))
        whole = nd.gaussian_filter1d(whole, 12, mode="wrap")
        guessed.append("bank")
    if by_list.get("lean_deg"):
        whole = np.tan(np.radians(built.lean(bend, n, float(by_list["lean_deg"]))))
        guessed.append("bank")
    for side, a, b, *_ in recipe.get("kerbs", []):
        if isinstance(a, list):
            # Two places on the map, read off the picture: seen, not guessed, and they stay when the lap is traced anew.
            a, b = (int(np.hypot(*(c - q).T).argmin()) for q in (a, b))
            a, b = (a, b) if (b - a) % n <= n / 2 else (b, a)
        else:
            guessed.append("kerbs")
        kerb[0 if side == "left" else 1][span(a, b)] = True
    for a, b, v in recipe.get("widths", []):
        l[span(a, b)] = r[span(a, b)] = v / 2
        guessed.append("width")
    nodes = []
    count = max(8, round(n / float(recipe.get("node_m", 6.0 if recipe.get("kart") else NODE))))
    for k in range(count):
        i = int(round(k * n / count)) % n
        nodes.append({"at": rounded(c[i], 3), "right": rounded(right[i], 5), "l": round(float(l[i]), 3), "r": round(float(r[i]), 3),
                      "z": round(float(np.interp(i, at, smooth, period=n)), 3), "bank": round(float(np.degrees(np.arctan(whole[i]))), 2),
                      "kl": bool(kerb[0][i]), "kr": bool(kerb[1][i]), "sure": [round(float(s[i]), 2) for s in sure]})
    turn = "clockwise" if beside.size_of(c) < 0 else "anticlockwise"
    print(f"  lap {n} m, {turn}, {count} nodes, width {np.min(l + r):.1f} to {np.max(l + r):.1f} m, bank {np.degrees(np.arctan(whole.min())):.1f} to {np.degrees(np.arctan(whole.max())):.1f} degrees, "
          f"kerbs {100 * kerb[0].mean():.0f} % left, {100 * kerb[1].mean():.0f} % right")
    say("heights and kerbs")

    # --- beside it ---
    way = beside.Road(c, right, l, r)
    grounds, barriers, blocks, plants = [], [], [], np.zeros((0, 3))
    if p is not None:
        whole_box = np.r_[p["x"].min(), p["y"].min(), p["x"].max(), p["y"].max()]
        blocks = beside.houses(p, bare, wide, way, whole_box)
    houses, tents = [], 0
    calm = np.stack([nd.uniform_filter(rgb[..., k], 5) for k in range(3)], 2) if has_colour and not coarse else None
    for h in blocks:
        _, _, far = way.place(np.r_[h["points"], (h["points"] + np.roll(h["points"], -1, 0)) / 2, h["points"].mean(0)[None]])
        if far.min() < 1.5:
            s = int(way.place(h["points"].mean(0)[None])[0][0])
            weak.append((s, s, "building", "a roof or bridge over the road was left out"))
            continue
        middle = h["points"].mean(0)
        if calm is not None and (grid.box[:2] < middle).all() and (middle < grid.box[2:]).all() and beside.rim_shows(h["points"], grid, calm) < 60:
            tents += 1
            continue
        houses.append({"points": rounded(h["points"], 1), "from": round(h["from"], 2), "to": round(h["to"], 2), "look": beside.look_of(h, way)})
    if tents:
        print(f"  {tents} roofs that the laser saw and the picture does not show (tents, lorries): left out")
    say(f"{len(houses)} buildings")
    if not blind:
        half, sealed, painted, i, side, off = beside.surfaces(grid, rgb, light, has_colour, way, min(close, 70))
        if how == "measured":
            # Nobody paves a bank: what is dark there is a hedge or grass in the shade, what is pale are steps to sit on.
            down = np.hypot(*np.gradient(nd.gaussian_filter(bare, 1.5 / wide.cell), wide.cell))
            jj, ii = np.mgrid[0 : half.h, 0 : half.w]
            bank_there = wide.at(down.astype("f4"), half.metres(np.stack([ii, jj], -1)).reshape(-1, 2)).reshape(sealed.shape) > 0.32
            sealed, painted = (m & ~(bank_there & (off > 2)) for m in (sealed, painted))
        over = np.zeros(sealed.shape, bool)
        if p is not None:
            def under(m):
                k, _ = half.cells(p["x"][m], p["y"][m])
                return (np.bincount(k, minlength=half.w * half.h) > 0).reshape(half.h, half.w)
            over = under(ground.leaves(p) & (p["high"] > 2))
            # Under a wood nobody sees the ground, and a wood in the shade is as dark as asphalt.
            wood = nd.binary_opening(nd.binary_closing(under(ground.leaves(p, 3) & (p["high"] > 0.5)), beside.patch(None, 2)), beside.patch(None, 6))
            over = wood | (over | beside.drawn([h["points"] for h in houses], half)) & ~painted
        grounds = beside.areas(half, sealed, painted, over, i, side, off, way, recipe.get("areas_m", 70))
        for a in grounds:
            if a["kind"] == "Paint":
                a["colour"] = beside.colour_of(a["points"], grid, rgb)
        if light is None:
            weak.append((0, 0, "ground", "run-off and yards were told from the picture alone, dark is asphalt: look at each"))
        say(f"{len(grounds)} areas")
    if p is not None:
        barriers = beside.walls(p, way, min(close, 70), box)
        # Nobody builds a wall in the middle of painted ground: that was a tent or a lorry on the day of the flight.
        deep = nd.distance_transform_edt(painted) * half.cell
        barriers = [b for b in barriers if (half.at(deep, b["points"], 0) > 2).mean() < 0.5]
        # What stands on the hill over a tunnel does not stand beside the road.
        barriers = [b for b in barriers if tunnels[way.place(b["points"])[0]].mean() < 0.5]
        # Yards and walls behind the first fence belong to the neighbours.
        sight, barriers = beside.in_sight(barriers, way, min(close, 70))
        before = len(grounds)
        grounds = [a for a in grounds if beside.seen(a, way, sight)]
        if before > len(grounds):
            print(f"  {before - len(grounds)} areas lie behind the fences: left out")
        slim = beside.strips(half, sealed, painted, grounds, i, side, off, way, sight)
        paved = beside.drawn([a["points"] for a in grounds], half)
        for a in slim:
            if a["kind"] == "Paint":
                a["colour"] = beside.colour_of(a["points"], grid, rgb)
        # Grey paint is asphalt: nothing new where the ground is paved already.
        slim = [a for a in slim if a.get("colour") != "grey" or paved[beside.drawn([a["points"]], half)].mean() < 0.95]
        for a in slim:
            if a.get("colour") == "grey":
                a["kind"] = "Asphalt"
        if slim:
            print(f"  {len(slim)} narrow strips between road and wall")
        grounds += slim
        say(f"{len(barriers)} walls and fences, {sum(np.hypot(*np.diff(b['points'], axis=0).T).sum() for b in barriers):.0f} m")
        hides = levels.below(c, l, r, levels.meetings(c), mark)
        for g, q in zip(holes := beside.gaps([b["points"] for b in barriers], [h["points"] for h in houses], way), beside.shows(holes, p, way)):
            if tunnels[int(g["from"]) % n] and tunnels[int(g["to"]) % n]:
                continue
            weak.append((g["from"], g["to"], "wall", f"{'left' if g['side'] < 0 else 'right'}: a gap of {g['long']} m, {np.mean(g['off']):.0f} m from the edge. "
                         f"The laser hit something there along {100 * q:.0f} % of it: a rail, or a gate?" + (" A bridge of the lap itself hides it there: most likely it goes on" if hides[np.arange(int(g['from']), int(g['from']) + int(g['long']) + 1) % n].mean() > 0.4 else ""), beside.gap_line(g, way)))
        plants = beside.trees(p, whole_box, way)
        say(f"{len(plants)} trees")
    else:
        weak.append((0, 0, "walls", "no laser: walls, fences and stands must be drawn by hand"))
    lane = None if pit is None else {"points": beside.thin_out(pit + shift, 0.25), "width": 8.0} if blind else beside.pit_lane(grid, rgb, light, has_colour, pit + shift)
    if lane is None:
        weak.append((0, 0, "pits", "the map knows no pit lane: draw one if there is one"))
    say("pit lane")

    # --- what passes over it and under it ---
    if p is not None:
        bare = ground.banks(wide, p, bare, c, right, l, r, up, whole, mark == levels.GROUND)
        bare = ground.under_decks(wide, bare, empty, c, right, up, whole, l, r, mark == levels.GROUND)
    crossed, *_ = levels.listed(folder, place, crossings.Lap(c, right, l, r, up, whole), lambda q: wide.at(bare, np.asarray(q, float)), p, shift)
    if crossed:
        print("  over the lap and under it (`crossings` draws each; ? nobody has written it down):", *crossings.told(crossed, levels.entered(entries)), sep="\n")
    say(f"{len(crossed)} crossings")

    # --- what is written down ---
    np.savez_compressed(folder / "bare.npz", bare=bare, empty=empty, box=wide.box, cell=wide.cell, roofs=np.zeros((0, 0)) if roofs is None else roofs)
    out = {
        "id": recipe["id"], "lap_m": n, "above": [grid.box[0], grid.box[3], grid.cell, int(grid.w), int(grid.h)],
        "rung": about["rung"], "about": about["about"], "sources": about["sources"], "guessed": sorted(set(guessed)), "shift": rounded(shift, 1),
        "nodes": nodes, **({"built": design} if design else {}),
        "areas": [{"kind": a["kind"], **({"colour": a["colour"]} if "colour" in a else {}), "points": rounded(a["points"], 1)} for a in grounds],
        "walls": [{"kind": kind_of(b), "high": b["high"], "sure": b["sure"], "points": rounded(b["points"], 1)} for b in barriers],
        "houses": houses,
        "trees": rounded(plants, 1),
        "pit": None if lane is None else {"points": rounded(lane["points"], 1), "width": lane["width"]},
        "weak": [{"at": rounded(line[0][len(line[0]) // 2] if line else c[int((a + ((b - a) % n) / 2) % n)], 1), "from": int(a), "to": int(b), "what": w, "say": t,
                  **({"line": rounded(line[0], 1)} if line else {})} for a, b, w, t, *line in sorted(weak, key=lambda q: q[0])],
        "passes": agree, "crossings": json.loads(json.dumps(crossed, default=float)),
    }
    (folder / "trace.json").write_text(json.dumps(out))
    print(f"weak places: {len(weak)}")
    for w in out["weak"]:
        print(f"  {w['from']:5} m  {w['what']:8} {w['say']}")


def stretches(on, least):
    """(first, last) of every run of yes on a closed row; last may be past the end."""
    n = len(on)
    if on.all():
        return [(0, n - 1)]
    out = []
    for a in np.nonzero(on & ~np.roll(on, 1))[0]:
        b = a
        while on[(b + 1) % n]:
            b += 1
        if b - a + 1 >= least:
            out.append((int(a), int(b)))
    return out


def kind_of(b):
    """Which kind of barrier comes nearest to the shape the laser saw."""
    if b["band"] and b["high"] < 2.6:
        return "TyreWall"
    return "Fence" if b["high"] > 1.9 else "Concrete" if b["high"] > 0.85 else "Steel"
