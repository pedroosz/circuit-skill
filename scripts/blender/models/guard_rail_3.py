"""A steel barrier of three W-shaped beams, one above the other, on posts: what stands along most of a European circuit. And the same of two."""
import math

SIZE = (4.0, 0.34, 1.7)
FROM = "the beam is the standard one, 0.312 m high and 0.083 m deep; three close together reach 1.07 m; a post each 2 m, 0.6 m in the ground"
REPEAT = 4.0
LIKE = "guard_rail"
KINDS = {"guard_rail_3": 3, "guard_rail_2": 2}


def beam(n):
    """The beam seen from its end, how far it stands out and how high: two bellies and a valley, bent round."""
    out = []
    for k in range(n + 1):
        t = k / n
        out.append((0.083 * (0.5 - 0.5 * math.cos(4 * math.pi * t)) ** 0.62 * (0.93 if 0.3 < t < 0.7 else 1), 0.312 * t))
    return out


def make(b, beams):
    b.paint("rail_steel", (0.31, 0.33, 0.345), 0.5, 0.5, wear=1.35)
    b.paint("rail_post", (0.3, 0.31, 0.32), 0.55, 0.5, wear=1.0)
    form = beam(20) if b.best else beam(8)
    foot = 0.11 if beams == 3 else 0.14
    for k in range(beams):
        z = foot + k * 0.319
        b.sheet([[(2.0, 0.06 + y, z + h), (-2.0, 0.06 + y, z + h)] for y, h in form], "rail_steel")
        if b.best:  # where two beams lie one on the other, and the bolts there
            b.sheet([[(0.17, 0.065 + y, z + h), (-0.17, 0.065 + y, z + h)] for y, h in form], "rail_steel")
            for x in (-0.11, 0.11):
                for h in (0.078, 0.234):
                    b.tube([(x, 0.135, z + h), (x, 0.162, z + h)], "rail_post", 0.017, 8)
            for x in (-1.0, 1.0):  # the bolt in the valley at each post
                b.tube([(x, 0.05, z + 0.156), (x, 0.085, z + 0.156)], "rail_post", 0.02, 8)
    top = foot + (beams - 1) * 0.319 + 0.33
    for x in (-1.0, 1.0):
        if b.best:  # a rolled post like a C, open to one side, and the piece that holds the beams off it
            c = [(x - 0.035, 0.05), (x - 0.035, -0.09), (x + 0.045, -0.09), (x + 0.045, -0.078), (x - 0.023, -0.078), (x - 0.023, 0.038), (x + 0.045, 0.038), (x + 0.045, 0.05)]
            b.profile(c, (-0.6, top), "rail_post", axis="z")
        else:
            b.box((x - 0.04, x + 0.045), (-0.09, 0.05), (-0.6, top), "rail_post")
