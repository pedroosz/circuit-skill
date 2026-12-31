"""How a bridge is made: what its deck looks like from below, what it stands on, and how it ends in the bank. Whoever reads a bridge off photographs says it in the recipe; where nobody could see it, it follows from
its width, its longest open stretch and its height, as such bridges mostly are. All of that is a guess and is said to be one."""

import math

import numpy as np

DECKS = ("slab", "beams", "box")
STANDS = ("wall", "columns", "pier")
KEYS = "deck deep_m stands_on columns"  # what an entry may say about it
ROOM = 4.7  # metres that stay free over a road's asphalt where nobody knows better
HIGH = 12.0  # metres: what is higher stands on hollow piers and no more on columns
SEAT = 0.9  # metres: how deep the beam on top of a row of columns is
SOLID = 25.0  # metres: a bank behind the last wall is no longer than this; what goes on open is another span


def along(line):
    q = np.asarray(line, float)
    return np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))]


def made(said, wide, long, stands, free=None, tall=None):
    """Deck and depth: {deck, deep, beams, reach, slope}. `wide`: rim to rim; `stands`: where along its `long` metres it stands on something; `free`: from the asphalt below up to its surface, above what goes through; `tall`: how high over the ground it is where it is highest."""
    at = np.unique(np.r_[0.0, [v for v in stands if 1 < v < long - 1], long])
    span = float(np.diff(at).max())
    deck = said.get("deck") or ("slab" if span <= 18 or wide < 6 else "beams" if span <= 32 and (tall or 0) < HIGH else "box")
    if deck not in DECKS:
        raise SystemExit(f'deck = "{deck}": it is one of {", ".join(DECKS)}')
    deep = said.get("deep_m")
    if deep is None:
        deep = min(max(span / {"slab": 20, "beams": 18, "box": 19}[deck], 0.6), 3.6)
        if free is not None:
            deep = min(deep, max(0.4, 0.35 * free if free < ROOM + 0.8 else free - ROOM))  # over a stream or a path less stays free than over a road
        if deep < 1.3 and deck == "box" and "deck" not in said:  # nobody could crawl through such a box
            deck = "slab"
    # A slab and a box reach out beyond what carries them; beams stand to the rims.
    reach = {"slab": min(0.1 * wide, 1.0), "beams": 0.25, "box": min(0.21 * wide, 3.2)}[deck]
    beams = max(3, round((wide - 1.0) / 2.6)) if deck == "beams" else 1
    return {"deck": deck, "deep": round(float(deep), 2), "beams": beams, "reach": round(reach, 2), "slope": 0.25 if deck == "box" else 0.0, "span": round(span, 1)}


def skewed(turn, to):
    """How much further along a deck its right side is than its middle, a metre of width, when its walls run in the direction `to` (both in degrees from the north): 0 where it goes straight across."""
    a = math.radians((to - turn) % 180.0)
    if not 0.35 < a < math.pi - 0.35:
        return 0.0  # nearly along it: no wall stands so
    return float(np.clip(1 / math.tan(a), -1.3, 1.3))


def posts(p, turn, wide, deck, said, tall, across=None):
    """What stands under a deck at the place `p` (east, north, the deck's surface): rows [east, north, top, turn, wide, thick, round, bottom], bottom None: down into the ground. `wide`: of the deck, rim to rim; `tall`: how high it is there;
    `across`: the direction in which the row stands, if that is not square to the deck."""
    belly = wide - 2 * (deck["reach"] + 0.35)
    kind = said.get("stands_on") or ("pier" if tall > HIGH else "columns")
    if kind not in STANDS:
        raise SystemExit(f'stands_on = "{kind}": it is one of {", ".join(STANDS)}')
    to = turn + 90 if across is None else across
    shear = skewed(turn, to)
    long = belly * math.hypot(1, shear)
    look = to - 90  # a post's own direction is square to its row
    top = p[2] - deck["deep"] + 0.02 - 0.06
    if kind == "wall":
        return [[*p[:2], top, look, 0.94 * long, 0.9 if tall < 9 else 1.2, 0, None]]
    if kind == "pier":
        return [[*p[:2], top, look, max(0.55 * long, 2.0), max(1.3, tall / 16), 0, None]]
    n = said.get("columns") or max(1, round(long / 4.6))
    thick = 1.0 if tall < 8 else 1.2
    out, base = [], top
    if n > 1 and deck["deck"] == "beams" and tall - deck["deep"] > SEAT + 2.5:  # beams need something to lie on
        out.append([*p[:2], top, look, 0.96 * long, 1.2, 0, top - SEAT])
        base = top - SEAT
    side = np.array([math.sin(math.radians(to)), math.cos(math.radians(to))])
    for v in (np.arange(n) + 0.5) / n - 0.5 if n > 1 else [0.0]:
        q = np.asarray(p[:2]) + side * v * long * (0.96 if n < 3 else 1.0)
        out.append([*q.tolist(), base + 0.02, look, thick, thick, 1, None])
    return out


def bank(line, wide, here, end, far=SOLID, step=1.0, more=()):
    """The solid piece behind a deck's end, over which the road comes from the bank: a line from the end outwards, to where the ground on both sides has come up to it, or None where it is there already. False: it stays open for more than
    `far`, and that is another span. `end`: 0 or -1; `more`: places of the deck that go on beyond this end, as they were found."""
    q = np.asarray(line, float)
    q = q if end == -1 else q[::-1]
    s = along(q)
    back = np.array([np.interp(s[-1] - min(10.0, s[-1] / 2), s, q[:, k]) for k in range(3)])
    way = (q[-1] - back) / max(np.hypot(*(q[-1] - back)[:2]), 1e-6)
    way[2] = np.clip(way[2], -0.08, 0.08)
    more = np.asarray(more, float).reshape(-1, 3)
    out = [q[-1]]
    for v in np.arange(step, far + 12, step):
        p = q[-1] + v * way
        if len(more) > 1 and v <= along(more)[-1]:
            p = np.array([np.interp(v, along(more), more[:, k]) for k in range(3)])
        out.append(p)
    out = np.array(out)
    d = np.gradient(out[:, :2], axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    right = np.stack([d[:, 1], -d[:, 0]], 1)
    ground = np.stack([here(out[:, :2] + v * right) for v in (-wide / 2 - 0.6, 0.0, wide / 2 + 0.6)], 1)
    there = np.nanmin(ground, 1) > out[:, 2] - 0.7
    if there[:2].all():
        return None
    n = int(np.argmax(there)) if there.any() else len(out)
    if n * step > far:
        return False
    return out[: n + 2]


def goes_on(line, here, long=9.0, step=1.5):
    """From the end of what is solid the road lies down on the ground within some metres: the line that its surface takes."""
    q = np.asarray(line, float)
    way = (q[-1] - q[-2])[:2] / np.hypot(*(q[-1] - q[-2])[:2])
    out = []
    for v in np.arange(step, long + step / 2, step):
        p = q[-1, :2] + v * way
        t = v / long
        out.append([*p, (1 - t) * q[-1, 2] + t * float(here(p[None])[0])])
    return np.concatenate([q, out])
