"""What paved ground, gravel, land and paint look like close by and from the air. All of it is made by the nodes, sharp at any distance; no picture of a surface is needed.

Where there was a sharp photo two pictures of the place go along: the land's own colours, and how worn the pavement is at each place. The nodes add what no photo from a plane shows: stones, blades, cracks."""

import bpy
from looks import Shader

NEAR, WIDE = (6.0, 45.0), (60.0, 400.0)  # metres from the eye between which grains and tufts go over into their mean: smaller than a point of the picture they would only flicker


class Surface(Shader):
    def __init__(self, m, pictures):
        super().__init__(m)
        b = self.out.inputs["Base Color"]
        # What the material had until now, one colour or a kerb's blocks.
        self.base = b.links[0].from_socket if b.links else tuple(b.default_value)
        self.at = self.place()
        away = self.node("ShaderNodeCameraData", {}, 2)
        self.near, self.wide = (self.ramp(away, *v, 1.0, 0.0) for v in (NEAR, WIDE))
        self.pictures, self.m = pictures, m

    def link(self, v, s):
        if isinstance(v, tuple) and len(v) == 4 and s.type == "VECTOR":
            v = v[:3]  # a colour among vectors
        super().link(v, s)

    def about(self, v, low, high, much=1.0):
        """A noise as a factor round 1, from `low` to `high`; `much` of it."""
        f = self.ramp(v, 0.3, 0.7, low, high)
        return f if much == 1.0 else self.node("ShaderNodeMix", {0: much, 2: 1.0, 3: f}, 0, data_type="FLOAT")

    def cells(self, size, out=0, at=None, **set_):
        """Stones about so large: 0 how far to the middle of one, 1 a colour of its own for each."""
        return self.node("ShaderNodeTexVoronoi", {"Vector": at or self.at, "Scale": 1.0 / size}, out, **set_)

    def seen(self, name):
        """What the picture of the place has here, and how far it counts; None without it."""
        if name not in self.pictures:
            return None, None
        im, (west, south, wide, high) = self.pictures[name]
        lie = self.node("ShaderNodeMapping", {"Vector": self.at, "Scale": (1 / wide, 1 / high, 0), "Location": (-west / wide, -south / high, 0)})
        t = self.node("ShaderNodeTexImage", {0: lie}, None, image=im, extension="EXTEND", interpolation="Cubic")
        # Over its last 60 m it runs out into the land round about.
        x, y, _ = self.node("ShaderNodeSeparateXYZ", {0: lie}, None)
        rim = [self.math("MULTIPLY", self.math("SUBTRACT", 0.5, self.math("ABSOLUTE", self.math("SUBTRACT", v, 0.5))), long / 60) for v, long in ((x, wide), (y, high))]
        return t[0], self.ramp(self.math("MINIMUM", *rim), 0.0, 1.0, 0.0, 1.0)

    def worn(self):
        colour, _ = self.seen("worn")
        return 1.0 if colour is None else self.math("MULTIPLY", colour, 2.0)

    def done(self, colour, light, rough, high=None, metres=0.002):
        self.link(self.scaled(colour, light), self.out.inputs["Base Color"])
        self.link(rough, self.out.inputs["Roughness"])
        if high is not None:
            self.link(self.node("ShaderNodeBump", {"Height": high, "Distance": metres, "Strength": self.near}), self.out.inputs["Normal"])


def asphalt(m, pictures, along=False):
    """Stones in bitumen, darker where it is fresh or wheels go, some hair cracks. `along`: a road, whose metres stand in the map UVMap."""
    s = Surface(m, pictures)
    stones, own = s.cells(0.011, None)[:2]
    pale = s.grey(own)
    grain = s.about(pale, 0.45, 1.6, s.near)
    light = s.math("MULTIPLY", grain, s.about(s.noise(s.at, 0.09, 3.0), 0.92, 1.08, s.near))
    light = s.math("MULTIPLY", light, s.math("MULTIPLY", s.about(s.noise(s.at, 1.6, 4.0, 0.6), 0.93, 1.07), s.about(s.noise(s.at, 14.0, 2.0), 0.94, 1.06)))
    if along:
        x, y, _ = s.node("ShaderNodeSeparateXYZ", {0: s.node("ShaderNodeUVMap", uv_map="UVMap")}, None)
        # Drawn out by wheels and by the machine that laid it.
        drawn = s.noise(s.node("ShaderNodeCombineXYZ", {0: s.math("MULTIPLY", x, 2.2), 1: s.math("MULTIPLY", y, 0.02)}), 1.0, 4.0, 0.65)
        light = s.math("MULTIPLY", light, s.about(drawn, 0.9, 1.08))
    # Cracks run where two large cells meet, bent by a noise, and only in some places.
    bent = s.node("ShaderNodeVectorMath", {0: s.at, 1: s.scaled(s.node("ShaderNodeTexNoise", {"Vector": s.at, "Scale": 1.4, "Detail": 4.0}, 1), 1.5)}, operation="ADD")
    crack = s.ramp(s.cells(3.4, 0, bent, feature="DISTANCE_TO_EDGE"), 0.0008, 0.0035, 1.0, 0.0)
    crack = s.math("MULTIPLY", s.math("MULTIPLY", crack, s.ramp(s.noise(s.at, 23.0, 2.0), 0.54, 0.62, 0.0, 0.45)), s.near)
    light = s.math("MULTIPLY", s.math("MULTIPLY", light, s.worn()), s.math("SUBTRACT", 1.0, crack))
    s.done(s.base, light, s.math("SUBTRACT", 0.93, s.math("MULTIPLY", pale, s.math("MULTIPLY", s.near, 0.14))), s.math("SUBTRACT", s.math("MULTIPLY", stones, -1.0), s.math("MULTIPLY", crack, 3.0)), 0.004)


def concrete(m, pictures):
    """Trowelled, with stains and small holes."""
    s = Surface(m, pictures)
    fine, stains = s.noise(s.at, 0.02, 3.0, 0.7), s.noise(s.at, 0.9, 6.0, 0.68)
    holes = s.ramp(s.cells(0.05), 0.06, 0.12, 0.6, 1.0)
    light = s.math("MULTIPLY", s.math("MULTIPLY", s.about(fine, 0.9, 1.1, s.near), s.about(stains, 0.82, 1.12)), s.math("MULTIPLY", s.about(s.noise(s.at, 7.0), 0.93, 1.07), s.node("ShaderNodeMix", {0: s.near, 2: 1.0, 3: holes}, 0, data_type="FLOAT")))
    s.done(s.base, s.math("MULTIPLY", light, s.worn()), 0.9, s.math("ADD", fine, holes), 0.002)


def gravel(m, pictures):
    """Round stones of 2 to 5 cm, each with a colour of its own, in the furrows of the rake."""
    s = Surface(m, pictures)
    large, own = s.cells(0.045, None)[:2]
    small, own2 = s.cells(0.02, None)[:2]
    which = s.ramp(s.noise(s.at, 0.12, 2.0), 0.47, 0.53, 0.0, 1.0)
    tone = s.mix(which, own, own2)
    round_ = s.node("ShaderNodeMix", {0: which, 2: large, 3: small}, 0, data_type="FLOAT")
    red, green, _ = s.node("ShaderNodeSeparateColor", {0: tone}, None)
    # Between the stones it is dark.
    light = s.math("MULTIPLY", s.about(red, 0.6, 1.45, s.near), s.node("ShaderNodeMix", {0: s.near, 2: 1.0, 3: s.ramp(round_, 0.35, 0.75, 1.12, 0.35)}, 0, data_type="FLOAT"))
    light = s.math("MULTIPLY", light, s.math("MULTIPLY", s.about(s.noise(s.at, 0.7, 4.0, 0.65), 0.86, 1.12), s.about(s.noise(s.at, 6.0, 3.0), 0.9, 1.08)))
    colour = s.mix(s.math("MULTIPLY", s.near, s.ramp(green, 0.35, 0.65, 0.0, 0.5)), s.base, s.times(s.base, (1.12, 0.96, 0.8)))
    s.done(colour, s.math("MULTIPLY", light, s.worn()), 0.95, s.math("ADD", s.math("MULTIPLY", round_, -1.0), s.math("MULTIPLY", s.noise(s.at, 0.35, 2.0), 1.5)), 0.03)


def land(m, pictures, kind="grass"):
    """The place's own colour out of the photo, and on it blades, tufts and stones: grass where the colour is a plant's, crumbs and pebbles where it is bare soil."""
    s = Surface(m, pictures)
    colour, counts = s.seen("land")
    if colour is None:
        colour = s.base
    else:
        rim = s.pictures["rim"]
        spots = s.math("MULTIPLY", s.about(s.noise(s.at, 180.0, 5.0, 0.6), 0.72, 1.25), s.about(s.noise(s.at, 14.0, 4.0, 0.65), 0.8, 1.2))
        colour = s.mix(counts, s.scaled((*rim, 1), spots), colour)
    red, green, blue = s.node("ShaderNodeSeparateColor", {0: colour}, None)
    # What is bright and reddish is bare.
    bare = s.math("MULTIPLY", s.ramp(s.math("DIVIDE", green, s.math("ADD", red, 0.002)), 0.74, 0.86, 1.0, 0.0), s.ramp(s.math("ADD", red, green), 0.2, 0.42, 0.35, 1.0)) if kind != "pale_earth" or "land" in pictures else 1.0
    bare = s.math("MAXIMUM", bare, 1.0 if kind == "earth" else 0.0)
    bare = s.ramp(s.math("ADD", bare, s.math("MULTIPLY", s.math("SUBTRACT", s.noise(s.at, 0.45, 4.0, 0.7), 0.5), 1.4)), 0.4, 0.62, 0.0, 1.0)
    # Blades: long narrow cells, each with a tone of its own, in tufts that lean each its own way; a second, finer layer lies across.
    far = s.math("ADD", s.math("MULTIPLY", s.wide, 0.7), 0.3)
    waved = s.node("ShaderNodeVectorMath", {0: s.at, 1: s.scaled(s.node("ShaderNodeTexNoise", {"Vector": s.at, "Scale": 9.0, "Detail": 2.0}, 1), 0.025)}, operation="ADD")
    mid, lean = s.cells(0.22, None, waved)[:2]
    lean = s.grey(lean)

    def blades(size, more):
        along = s.node("ShaderNodeVectorRotate", {"Vector": waved, "Angle": s.math("ADD", s.math("MULTIPLY", lean, 9.0), more)}, rotation_type="Z_AXIS")
        way, own = s.cells(size, None, s.node("ShaderNodeMapping", {"Vector": along, "Scale": (1.0, 0.09, 0.3)}))[:2]
        return s.math("MULTIPLY", s.ramp(way, 0.2, 0.75, 1.25, 0.35), s.node("ShaderNodeMapRange", {0: s.grey(own), 1: 0.2, 2: 0.8, 3: 0.5, 4: 1.6}))

    one, two = blades(0.006, 0.0), blades(0.009, 1.1)
    blade = s.math("ADD", s.math("MULTIPLY", s.math("MAXIMUM", one, two), 0.8), 0.02)
    tufts, clumps = s.noise(s.at, 0.28, 5.0, 0.72), s.noise(s.at, 1.9, 5.0, 0.68)
    # Between the tufts one looks down into the dark.
    deep = s.node("ShaderNodeMix", {0: far, 2: 1.0, 3: s.ramp(mid, 0.25, 0.8, 1.25, 0.5)}, 0, data_type="FLOAT")
    grass = s.math("MULTIPLY", s.math("MULTIPLY", s.node("ShaderNodeMix", {0: s.near, 2: 1.0, 3: blade}, 0, data_type="FLOAT"), deep), s.about(tufts, 0.48, 1.55, far))
    straw = s.ramp(s.math("ADD", s.math("MULTIPLY", s.grey(s.cells(0.03, 1)), s.near), s.math("MULTIPLY", clumps, 0.5)), 0.62, 0.95, 0.0, 0.7)
    grown = s.scaled(s.mix(straw, colour, s.times(colour, (1.55, 1.3, 1.0))), s.math("MULTIPLY", grass, s.about(clumps, 0.8, 1.2)))
    pebbles, own = s.cells(0.035, None)[:2]
    crumbs = s.noise(s.at, 0.07, 5.0, 0.72)
    stone = s.math("MULTIPLY", s.math("MULTIPLY", s.ramp(s.grey(own), 0.6, 0.64, 0.0, 1.0), s.ramp(pebbles, 0.3, 0.42, 1.0, 0.0)), s.near)
    soil = s.scaled(colour, s.math("MULTIPLY", s.about(crumbs, 0.68, 1.3, s.math("ADD", s.math("MULTIPLY", s.near, 0.8), 0.2)), s.about(tufts, 0.7, 1.28, far)))
    soil = s.mix(stone, soil, s.scaled(s.mix(0.5, colour, (0.42, 0.4, 0.36, 1)), 1.3))
    high = s.node("ShaderNodeMix", {0: bare, 2: s.math("ADD", tufts, s.math("MULTIPLY", blade, 0.25)), 3: s.math("ADD", s.math("MULTIPLY", crumbs, 0.4), s.math("MULTIPLY", stone, 0.35))}, 0, data_type="FLOAT")
    s.done(s.mix(bare, grown, soil), 1.0, 0.97, high, 0.08)


def paint(m, pictures, under=(0.13, 0.13, 0.13, 1)):
    """Paint that is worn off the stones below it, and black where tyres went over it."""
    s = Surface(m, pictures)
    off = s.math("ADD", s.math("MULTIPLY", s.noise(s.at, 0.03, 5.0, 0.75), 0.6), s.math("MULTIPLY", s.noise(s.at, 0.8, 4.0, 0.6), 0.4))
    off = s.ramp(off, 0.555, 0.62, 0.0, 0.8)
    dirt = s.about(s.noise(s.at, 0.5, 5.0, 0.7), 0.78, 1.06)
    s.done(s.mix(off, s.base, under), dirt, s.node("ShaderNodeMix", {0: off, 2: 0.6, 3: 0.92}, 0, data_type="FLOAT"), s.math("MULTIPLY", off, -1.0), 0.002)


def wall(m, pictures):
    """Cast concrete that rain ran down on."""
    s = Surface(m, pictures)
    runs = s.noise(s.node("ShaderNodeMapping", {"Vector": s.at, "Scale": (1.0, 1.0, 0.08)}), 0.16, 4.0, 0.7)
    s.done(s.base, s.math("MULTIPLY", s.about(runs, 0.72, 1.1), s.math("MULTIPLY", s.about(s.noise(s.at, 0.03, 3.0, 0.7), 0.9, 1.1, s.near), s.about(s.noise(s.at, 1.5, 4.0), 0.88, 1.08))), 0.9)


HOW = {
    "road": lambda m, p: asphalt(m, p, True), "patch": asphalt, "pit": asphalt, "run_off": asphalt, "run_off_pale": asphalt, "concrete": concrete, "gravel": gravel, "gravel_pale": gravel,
    "grass": land, "dry_grass": land, "gold_grass": land, "pale_earth": lambda m, p: land(m, p, "pale_earth"), "earth": lambda m, p: land(m, {}, "earth"),
    "road_line": paint, "kerb": paint, "kerb_three": paint, "kerb_white": paint, "barrier_wall": wall,
}


def dress(pictures):
    """Every plain material of this file (parts.py) becomes the surface that its name says."""
    for m in bpy.data.materials:
        how = HOW.get(m.name) or (paint if m.name.startswith("painted_") else None)
        if m.get("plain") and how:
            how(m, pictures)
            del m["plain"]
