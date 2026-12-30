"""A tyre wall three deep, bolted together, with a conveyor belt over its face. The belts are black, or painted in blocks of colour."""
import math

SIZE = (2.0, 2.0, 1.2)
FROM = "six car tyres of 0.2 m one on the other, 0.66 m across, three rows"
REPEAT = 2.0
MOST = (1700, 600)  # nine round tyre tops in two metres, seen from above by every driver
LIKE = "tyre_wall"
KINDS = {"tyre_wall_belt": "black", "tyre_wall_belt_red": "red", "tyre_wall_belt_yellow": "yellow", "tyre_wall_belt_white": "white", "tyre_wall_belt_blue": "blue"}
BELT = dict(black=(0.045, 0.045, 0.048), red=(0.37, 0.018, 0.028), yellow=(0.64, 0.4, 0.015), white=(0.62, 0.62, 0.6), blue=(0.03, 0.1, 0.4))
WIDE, HIGH, TYRES = 2 / 3, 0.2, 6


def stack(b, x, y, sides, skin):
    """Tyres one on the other as one skin: the top one round to its hole; that those below it are single tyres is left to the material."""
    r, top = WIDE / 2 - 0.004, TYRES * HIGH
    form = [(r - 0.04, 0.0), (r - 0.04, top - HIGH), (r, top - 0.1), (r - 0.06, top), (r * 0.6, top - 0.006), (r * 0.55, top - 0.07)] if b.best else [(r - 0.02, 0.0), (r, top - 0.05), (r * 0.62, top), (r * 0.56, top - 0.07)]
    ring = [(math.sin(2 * math.pi * k / sides), -math.cos(2 * math.pi * k / sides)) for k in range(sides)]
    pts, n = [(x + c * a, y + s * a, z) for a, z in form for c, s in ring], sides
    f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(form) - 1) for j in range(n)]
    f.append(tuple((len(form) - 1) * n + j for j in range(n)))
    b.skin(pts, f, [skin[0]] * n + [skin[1]] * (len(f) - 1 - n) + ["tyre_hole"], smooth=[True] * (len(f) - 1) + [False])


def make(b, colour):
    b.paint("tyre", (0.03, 0.03, 0.031), 0.88, wear=1.3)
    b.paint("tyres", (0.03, 0.03, 0.031), 0.88, wear=1.3, ribs=(HIGH, "along"))
    b.paint("tyre_hole", (0.006, 0.006, 0.006), 1.0, wear=0)
    b.paint("bolt", (0.35, 0.36, 0.37), 0.5, 0.5)
    belt = "belt_" + colour
    b.paint(belt, BELT[colour], 0.62, wear=1.5)
    # With a painted belt the brush went over the tops of the first tyres too.
    front = ("tyres", "tyre") if colour == "black" else (belt, belt)
    for row in range(3):
        for k in range(3):
            stack(b, (k - 1) * WIDE, 0.97 - 0.02 - (row + 0.5) * 0.645, 14 if b.best else 8, ("tyres", "tyre") if row else front)
    y, n = 0.962, 12 if b.best else 1
    # The belt hangs over the tyres' bellies, a little out where one stands behind it, and is bent back at its top.
    x = [1.0 - 2.0 * k / n for k in range(n + 1)]
    out = [0.017 - 0.017 * math.cos(3 * math.pi * (1 - p)) + 0.006 * math.cos(2 * math.pi * p) for p in x] if b.best else [0.012, 0.012]
    z = [(0.03, 0.0), (0.45, 0.004), (1.08, 0.0), (1.15, -0.014), (1.18, -0.05)] if b.best else [(0.03, 0.0), (1.18, 0.0)]
    b.sheet([[(p, y + o + d, h) for p, o in zip(x, out)] for h, d in z], belt)
    if b.best:
        for k in range(3):
            for h in (0.28, 0.9):
                b.tube([((k - 1) * WIDE, y + 0.02, h), ((k - 1) * WIDE, y + 0.046, h)], "bolt" if colour == "black" else belt, 0.026, 8)
