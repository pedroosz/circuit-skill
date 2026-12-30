"""What is paved lies on one level: how steep it may be, and an outline that lies over a step of the ground in pieces. `steps.py` in the folder `blender` says where the
steps are."""

import numpy as np
import shapely
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon

GRID = 0.001  # metres: so finely places are told apart
OVER = 0.04  # metres that two pieces on the same level reach over their seam, or a line of grass would shine through


def too_steep(q, line, up, tilt, how):
    """How steep the ground is at places `q`, metres for a metre, that nobody would pave: twice as steep as the lap climbs anywhere, for who built one road built the others too, and
    beside a banked bend twice as steep as that is banked. People pave ramps between two yards that are steeper than a flat lap: up to a quarter nothing is cut where the
    ground was measured. Wide cells smear a wall over their width, so there less is a sign of one. `line`, `up`, `tilt`: the road's middle at every metre, its height, its fall
    to the side."""
    climb = float(np.abs(np.roll(up, -2) - np.roll(up, 2)).max()) / 4
    base = min(max(2 * climb, 0.25 if how == "measured" else 0.1), 0.45)
    far, i = cKDTree(line).query(q, distance_upper_bound=40.0)
    banked = np.r_[2 * nd.maximum_filter1d(np.abs(tilt), 41, mode="wrap"), 0.0]
    return np.maximum(base, banked[i])


def cut(outline, step, gap=0.05):
    """An outline without what stands on a step: some pieces end at its upper edge, some at its foot. A step that ends within the outline is led on straight to the rim: there
    the pieces on both sides are level with each other. One that closes on itself, round an island or a basin, leaves one piece in it and two round it.
    -> pieces; [outline] itself if the step does not touch it, or if nothing of it lies beside the step: then `check` says that it is steep."""
    whole = Polygon(outline)
    # One that touches itself is several: each for itself, and none is lost.
    parts = [whole] if whole.is_valid else _all(shapely.make_valid(whole))
    least = min(0.5, 0.4 * whole.area / max(whole.length, 1e-9)) if whole.is_valid else min([0.5, *(0.4 * q.area / q.length for q in parts if q.area > 1)])
    done = [_cut(q, step, gap) for q in parts]
    if all(q is None for q in done):
        return [outline]
    return [r for q, some in zip(parts, done) for v in (_without_holes(q, q, []) if some is None else some) for r in _plain(v, least)] or [outline]


def _cut(whole, step, gap):
    """`cut` for one valid polygon: polygons without holes, None if the step does not touch it."""
    line = LineString(step["line"])
    band = shapely.make_valid(line.buffer(step["lean"] / 2 + gap, cap_style="flat", join_style="mitre"))
    if line.intersection(whole).length < 1:
        # It may still reach on to the slope with a corner.
        return None if band.intersection(whole).area < 0.5 else _without_holes(shapely.difference(whole, band, GRID), whole, [])
    return _without_holes(MultiPolygon(_all(shapely.difference(whole, band, GRID))), whole, _led_on(np.asarray(step["line"], float), whole))


def _without_holes(left, whole, seams):
    """What is left of a polygon, taken apart along seams. An outline has no hole: straight seams go from it to the rim, on both sides, where the way is shortest."""
    seams = list(seams)
    for _ in range(9):
        parts = _along(left, seams)
        hole = next((Polygon(r) for q in parts for r in q.interiors), None)
        if hole is None:
            break
        seams += _across(hole, whole, seams)
    return parts


def _along(left, seams):
    """What is left of an outline, taken apart along seams; the pieces reach over them."""
    if not seams:
        return _all(left)
    lines = MultiLineString(seams)
    both = lambda a, b: MultiPolygon(_all(shapely.intersection(a, b, GRID)))
    strip = both(lines.buffer(OVER, cap_style="flat"), left)
    grown = lambda v: shapely.union(v, both(strip, v.buffer(2 * OVER, join_style="mitre")), GRID)
    return [q for v in _all(shapely.difference(left, lines.buffer(2 * GRID), GRID)) if v.area > 0.01 for q in _all(grown(v))]


def _parts(q):
    return [v for v in getattr(q, "geoms", [q]) if not v.is_empty]


def _all(q):
    return [v for v in _parts(q) if v.geom_type == "Polygon"]


def _plain(q, least):
    """The outlines of what is left. A needle between a wall and the outline's own rim is left out: narrower than a metre, or than most of a strip that is hardly wider itself."""
    return [np.array(v.exterior.coords)[:-1] for v in map(lambda v: v.simplify(0.01), _all(q)) if v.area > least * v.length]


def _led_on(line, whole):
    """How a step goes on where it ends within an outline: each end straight on to the rim, or to where it meets the step itself or the other end; and if somebody walks round
    from one end to the other in a few steps, straight across."""
    long, gap = np.hypot(*np.diff(line, axis=0).T).sum(), np.hypot(*(line[-1] - line[0]))
    if gap < 0.02:
        return []
    if len(line) > 3 and gap < 0.25 * long:
        return [LineString(line[[0, -1]])]
    out, far = [], 2 * np.hypot(*(np.array(whole.bounds[2:]) - whole.bounds[:2])) + 10
    for end, before, rest in ((line[-1], line[-2], line[:-1]), (line[0], line[1], line[1:])):
        way = (end - before) / max(np.hypot(*(end - before)), 1e-9)
        if not whole.contains(shapely.Point(end)):
            continue
        ray = LineString([end + 0.01 * way, end + far * way])
        # As far as the first thing it meets.
        met = shapely.union_all([whole.exterior, *([LineString(rest)] if len(rest) > 1 else []), *out]).intersection(ray)
        reach = min((shapely.Point(end).distance(q) for q in _parts(met)), default=far)
        out.append(LineString([end, end + (reach + 0.02) * way]))
    return out


def _across(hole, whole, seams):
    """Straight seams from a hole to the rim: on both sides of it, or only on the other one if it has a seam to the rim already; where they are shortest."""
    middle, far, best = np.array(hole.representative_point().coords[0]), 2 * np.hypot(*(np.array(whole.bounds[2:]) - whole.bounds[:2])) + 10, None
    at, have = shapely.Point(middle), [q for q in seams if q.distance(hole) < 0.1 and q.distance(whole.exterior) < 0.01]
    for turn in np.radians(np.arange(0, 180, 15)):
        two = []
        for way in (np.array([np.cos(turn), np.sin(turn)]), -np.array([np.cos(turn), np.sin(turn)])):
            # From where it leaves the hole for good to where it first reaches the rim after that.
            ray = LineString([middle, middle + far * way])
            a = at.hausdorff_distance(ray.intersection(hole))
            b = min(d for q in _parts(ray.intersection(whole.exterior)) if (d := at.distance(q)) > a - GRID)
            two.append(LineString([middle + (a - 0.01) * way, middle + (b + 0.02) * way]))
        two = [max(two, key=lambda q: min(q.distance(v) for v in have))] if have else two
        if best is None or sum(q.length for q in two) < sum(q.length for q in best):
            best = two
    return best
