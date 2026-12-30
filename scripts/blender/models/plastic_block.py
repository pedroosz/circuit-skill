"""A block of hard plastic, hollow, joined to the next by straps: where a fast corner has no room. Rows of them stand before a rail."""
import math

SIZE = (1.5, 0.6, 1.2)
FROM = "1.5 m long, 1.2 m high, 0.6 m deep, as such blocks are sold"
REPEAT = 1.5


def make(b):
    b.paint("plastic_grey", (0.27, 0.27, 0.262), 0.55, wear=1.5)
    b.paint("strap", (0.13, 0.13, 0.13), 0.75)
    d, e = 0.3, 0.06

    def round_(cy, cz, a, c, n=4):
        return [(cy + e * math.cos(math.radians(a + (c - a) * k / n)), cz + e * math.sin(math.radians(a + (c - a) * k / n))) for k in range(n + 1)]

    # Seen from its end: round edges, and two grooves before and behind in which the straps lie.
    dip = lambda z: [(d, z), (d - 0.012, z + 0.018), (d - 0.03, z + 0.03), (d - 0.03, z + 0.11), (d - 0.012, z + 0.122), (d, z + 0.14)]
    half = [*round_(d - e, e, -90, 0), *dip(0.33), *dip(0.76), *round_(d - e, 1.2 - e, 0, 90)] if b.best else [(d - e, 0.0), (d, e), (d, 1.2 - e), (d - e, 1.2)]
    b.profile(half + [(-y, z) for y, z in half[::-1]], (-0.735, 0.735), "plastic_grey", smooth=True)
    for z in (0.365, 0.795):
        for s in (1, -1) if b.best else (1,):
            y = s * (d - 0.02) if b.best else d + 0.004
            p = [(0.75, y, z), (-0.75, y, z), (-0.75, y, z + 0.045), (0.75, y, z + 0.045)]
            b.quad(*(p if s > 0 else p[::-1]), mat="strap")
