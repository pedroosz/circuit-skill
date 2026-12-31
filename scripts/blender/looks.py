"""How the ground of a piece of road looks in Blender: asphalt with its wheel tracks, worn paint, land in the colours seen from above, a clear sky. A game brings its own; it goes by the materials' names."""
import math
import os

import bpy
import numpy as np
from mathutils import Vector
from tones import GROWS, PLANTS, SHADE, SOILS


# Photographs of surfaces, seen straight on and going on without a seam, NAME.jpg in the folder PICTURES, and how many metres of the world one of them is. Of each only the grain is taken, light and dark and tinge against its own mean: how light a place
# is, is measured there. One that is missing leaves soft spots.
PICTURES = ""
METRES = {"ground_meadow": 2.0, "ground_crop": 1.8, "ground_soil": 3.0, "ground_gravel": 2.0, "ground_asphalt": 1.2, "ground_concrete": 2.0, "house_wall": 2.0, "house_roof": 2.2}


class Shader:
    """A few words for building a material's nodes."""

    def __init__(self, m):
        m.use_nodes = True
        self.t = m.node_tree
        self.out = self.t.nodes["Principled BSDF"]
        self.k = 0

    def node(self, kind, ins=None, out=0, **set_):
        n = self.t.nodes.new(kind)
        n.location = (-1500 + 210 * (self.k % 7), 500 - 260 * (self.k // 7))
        self.k += 1
        for a, v in set_.items():
            setattr(n, a, v)
        for i, v in (ins or {}).items():
            self.link(v, n.inputs[i])
        return n.outputs if out is None else n.outputs[out]

    def link(self, v, s):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, s)
        else:
            s.default_value = v

    def math(self, op, *v):
        return self.node("ShaderNodeMath", dict(enumerate(v)), operation=op)

    def ramp(self, v, a, b, x, y):
        return self.node("ShaderNodeMapRange", {0: v, 1: a, 2: b, 3: x, 4: y}, clamp=True)

    def noise(self, at, size, detail=3.0, rough=0.55):
        """Soft spots about so many metres large, 0 to 1."""
        return self.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.0 / size, "Detail": detail, "Roughness": rough})

    def scaled(self, colour, by):
        return self.node("ShaderNodeVectorMath", {0: colour, "Scale": by}, operation="SCALE")

    def mix(self, by, a, b):
        return self.node("ShaderNodeMix", {0: by, 6: a, 7: b}, 2, data_type="RGBA")

    def bump(self, high, metres):
        self.link(self.node("ShaderNodeBump", {"Height": high, "Distance": metres, "Strength": 1.0}), self.out.inputs["Normal"])

    def attr(self, name, out="Fac"):
        return self.node("ShaderNodeAttribute", {}, out if isinstance(out, int) else {"Color": 0, "Vector": 1, "Fac": 2}[out], attribute_name=name)

    def place(self):
        return self.node("ShaderNodeNewGeometry")

    def grain(self, name, at, strong=1.0, twice=True):
        """The picture `name` as a factor round 1; `twice`: a second time turned and larger, the one here and the other there, so that nobody sees it come again. None without the picture."""
        file = os.path.join(PICTURES, name + ".jpg")
        if not PICTURES or not os.path.isfile(file):
            return None
        im = bpy.data.images.get(name + ".jpg")
        if im is None:
            im = bpy.data.images.load(file)
            im.pack()
            a = np.empty(4 * im.size[0] * im.size[1], np.float32)
            im.pixels.foreach_get(a)
            a = a.reshape(-1, 4)[:, :3]
            im["mean"] = [float(v) for v in np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).mean(0)]
        one = 1 / METRES[name]
        lies = [self.node("ShaderNodeMapping", {"Vector": at, "Scale": (one, one, one)})]
        if twice:
            lies.append(self.node("ShaderNodeMapping", {"Vector": at, "Scale": (one * 0.73,) * 3, "Rotation": (0, 0, 1.13), "Location": (0.37, 0.61, 0)}))
        seen = [self.node("ShaderNodeTexImage", {0: v}, image=im) for v in lies]
        colour = seen[0] if len(seen) == 1 else self.mix(self.ramp(self.noise(at, 1.7 * METRES[name], 1.0), 0.44, 0.56, 0.0, 1.0), *seen)
        factor = self.node("ShaderNodeVectorMath", {0: colour, 1: tuple(1 / max(v, 0.01) for v in im["mean"])}, operation="MULTIPLY")
        return factor if strong == 1 else self.node("ShaderNodeMix", {0: strong, 6: (1, 1, 1, 1), 7: factor}, 2, data_type="RGBA", clamp_factor=False)

    def times(self, a, b):
        return self.node("ShaderNodeVectorMath", {0: a, 1: b}, operation="MULTIPLY")

    def grey(self, colour):
        return self.node("ShaderNodeRGBToBW", {0: colour})

    def on_the_face(self):
        """Places on a steep face: to the right along it, and up its slope."""
        at, _, _, true, *_ = self.node("ShaderNodeNewGeometry", {}, None)
        along = self.node("ShaderNodeVectorMath", {0: self.node("ShaderNodeVectorMath", {0: (0, 0, 1), 1: true}, operation="CROSS_PRODUCT")}, operation="NORMALIZE")
        up = self.node("ShaderNodeVectorMath", {0: true, 1: along}, operation="CROSS_PRODUCT")
        dot = lambda v: self.node("ShaderNodeVectorMath", {0: at, 1: v}, 1, operation="DOT_PRODUCT")
        return self.node("ShaderNodeCombineXYZ", {0: dot(along), 1: dot(up)})


def asphalt(m, plain=False, colour=(0.13, 0.13, 0.13)):
    """Grey with grain; where wheels go it is a little darker. `tone` along the road says how light the pavement is there, `concrete` where it is no asphalt: paler, warmer, with a joint across every five metres."""
    s = Shader(m)
    at = s.place()
    grain, spots, photo = s.noise(at, 0.025, 2.0), s.noise(at, 2.5), s.grain("ground_asphalt", at)
    light = s.math("MULTIPLY", s.ramp(grain, 0.3, 0.7, 0.8, 1.2) if photo is None else 1.0, s.ramp(spots, 0.3, 0.7, 0.93, 1.07))
    if not plain:
        uv = s.node("ShaderNodeUVMap", uv_map="UVMap")
        x, y, _ = s.node("ShaderNodeSeparateXYZ", {0: uv}, None)
        long = s.node("ShaderNodeCombineXYZ", {0: s.math("MULTIPLY", x, 2.0), 1: s.math("MULTIPLY", y, 0.03)})
        light = s.math("MULTIPLY", light, s.ramp(s.noise(long, 1.0, 2.0), 0.3, 0.7, 0.9, 1.08))
        light = s.math("MULTIPLY", light, s.math("MAXIMUM", s.attr("tone"), 0.3))
        concrete = s.attr("concrete")
        slab = s.math("ABSOLUTE", s.math("SUBTRACT", s.math("FRACT", s.math("DIVIDE", y, 5.0)), 0.5))
        joint = s.math("MULTIPLY", s.ramp(slab, 0.4975, 0.499, 0.0, 0.35), concrete)
        light = s.math("MULTIPLY", light, s.math("SUBTRACT", 1.0, joint))
        colour = s.mix(concrete, (*colour, 1), (0.36, 0.335, 0.295, 1))
        slabs = photo and s.grain("ground_concrete", s.node("ShaderNodeCombineXYZ", {0: y, 1: x}))
        photo = s.mix(concrete, photo, slabs) if slabs else photo
    if photo:
        colour, grain = s.times(colour, photo), s.grey(photo)
    s.link(s.scaled(colour, light), s.out.inputs["Base Color"])
    s.link(0.88, s.out.inputs["Roughness"])
    s.bump(grain, 0.002)
    m.diffuse_color = (0.18, 0.18, 0.18, 1)


def paint(m, colour=(0.78, 0.78, 0.76, 1)):
    s = Shader(m)
    at = s.place()
    worn = s.ramp(s.noise(at, 0.05, 4.0, 0.7), 0.56, 0.72, 0.0, 0.55)
    s.link(s.mix(worn, colour, (0.3, 0.3, 0.3, 1)), s.out.inputs["Base Color"])
    s.link(0.6, s.out.inputs["Roughness"])


def concrete(m):
    s = Shader(m)
    at = s.place()
    light = s.math("MULTIPLY", s.ramp(s.noise(at, 0.8, 5.0, 0.65), 0.3, 0.7, 0.8, 1.15), s.ramp(s.noise(at, 0.03, 2.0), 0.3, 0.7, 0.93, 1.07))
    photo = s.grain("ground_concrete", at)
    s.link(s.scaled(s.times((0.42, 0.41, 0.385), photo) if photo else (0.42, 0.41, 0.385), light), s.out.inputs["Base Color"])
    s.link(0.9, s.out.inputs["Roughness"])


def lining(m):
    """Of a tunnel's walls: painted light once, dark with soot and splashed water from below."""
    s = Shader(m)
    at = s.place()
    light = s.math("MULTIPLY", s.ramp(s.noise(at, 1.5, 5.0, 0.65), 0.3, 0.7, 0.72, 1.08), s.ramp(s.noise(at, 0.04, 2.0), 0.3, 0.7, 0.95, 1.05))
    s.link(s.scaled((0.55, 0.54, 0.50), light), s.out.inputs["Base Color"])
    s.link(0.6, s.out.inputs["Roughness"])


def lamp(m, strength=60.0):
    s = Shader(m)
    s.link((1.0, 0.86, 0.66, 1.0), s.out.inputs["Emission Color"])
    s.link(strength, s.out.inputs["Emission Strength"])


def steel(m):
    """Of a bridge's joint: dark, worn bare where the wheels go."""
    s = Shader(m)
    at = s.place()
    s.link(s.scaled((0.16, 0.15, 0.145), s.ramp(s.noise(at, 0.25), 0.3, 0.7, 0.6, 1.3)), s.out.inputs["Base Color"])
    s.link(0.55, s.out.inputs["Roughness"])
    s.link(0.6, s.out.inputs["Metallic"])


def loose(m):
    s = Shader(m)
    at = s.place()
    stones, photo = s.noise(at, 0.06, 3.0, 0.7), s.grain("ground_gravel", at)
    stones = s.grey(photo) if photo else stones
    s.link(s.scaled(s.times((0.40, 0.37, 0.31), photo) if photo else s.scaled((0.40, 0.37, 0.31), s.ramp(stones, 0.3, 0.7, 0.7, 1.2)), s.ramp(s.noise(at, 1.8), 0.3, 0.7, 0.85, 1.12)), s.out.inputs["Base Color"])
    s.link(0.95, s.out.inputs["Roughness"])
    s.bump(stones, 0.02)


def earth(m):
    """Bare, half dry, with clods and some weeds."""
    s = Shader(m)
    at = s.place()
    clods, weeds, photo = s.noise(at, 0.18, 4.0, 0.7), s.noise(at, 1.1, 3.0, 0.6), s.grain("ground_soil", at, 1.3)
    brown = s.times((0.155, 0.115, 0.075), photo) if photo else s.scaled((0.155, 0.115, 0.075), s.ramp(clods, 0.3, 0.7, 0.6, 1.35))
    s.link(s.mix(s.ramp(weeds, 0.56, 0.68, 0.0, 0.7), brown, (0.09, 0.11, 0.04, 1)), s.out.inputs["Base Color"])
    s.link(0.97, s.out.inputs["Roughness"])
    s.bump(clods, 0.06)
    m.diffuse_color = (0.155, 0.115, 0.075, 1)


def water(m):
    s = Shader(m)
    s.link((0.018, 0.026, 0.018, 1), s.out.inputs["Base Color"])
    s.link(0.08, s.out.inputs["Roughness"])
    m.diffuse_color = (0.02, 0.03, 0.02, 1)


def land(m, file, box, crumbs=False):
    """The colours of the picture from above; near the eye, blades and tufts that no photo from a plane has. `crumbs`: the strip next to the asphalt, where wheels and the plough leave stones, dust and bare soil, less of it the further out."""
    s = Shader(m)
    im = bpy.data.images.load(file)
    im.pack()
    at = s.place()
    wide, high = box[2] - box[0], box[3] - box[1]
    lie = s.node("ShaderNodeMapping", {"Vector": at, "Scale": (1 / wide, 1 / high, 0), "Location": (-box[0] / wide, -box[1] / high, 0)})
    seen = s.node("ShaderNodeTexImage", {0: lie}, image=im, extension="EXTEND")
    tufts, blades, patches = s.noise(at, 0.35, 4.0, 0.65), s.noise(at, 0.03, 2.0, 0.6), s.noise(at, 5.0)
    meadow, crop, soil = s.grain("ground_meadow", at, 1.25), s.grain("ground_crop", at, 0.8), s.grain("ground_soil", at, 1.3)
    light = s.ramp(blades, 0.3, 0.7, 0.7, 1.3) if meadow is None else 1.0
    light = s.math("MULTIPLY", s.math("MULTIPLY", s.ramp(tufts, 0.28, 0.72, 0.62, 1.4), light), s.ramp(patches, 0.3, 0.7, 0.88, 1.12))
    red, green, blue = s.node("ShaderNodeSeparateColor", {0: seen}, None)
    seen = s.node("ShaderNodeCombineColor", {0: red, 1: green, 2: s.math("MINIMUM", blue, s.math("MULTIPLY", green, SHADE))})
    bright = s.math("MAXIMUM", s.node("ShaderNodeRGBToBW", {0: seen}), 0.012)
    grows = s.ramp(s.math("DIVIDE", green, s.math("ADD", red, 0.002)), *GROWS, 0.0, 1.0)
    against = s.math("MINIMUM", s.math("DIVIDE", red, s.math("MAXIMUM", green, 0.004)), 1.0)
    plants = s.scaled(s.node("ShaderNodeCombineXYZ", {0: s.math("MULTIPLY", against, 1.12), 1: 1.0, 2: s.math("ADD", PLANTS[2], s.math("MULTIPLY", PLANTS[3], against))}), s.math("MULTIPLY", PLANTS[0], s.math("POWER", s.math("MAXIMUM", green, 0.004), PLANTS[1])))
    soils = s.node("ShaderNodeVectorMath", {0: seen, 1: s.scaled(SOILS[2], s.math("MULTIPLY", SOILS[0], s.math("POWER", bright, SOILS[1])))}, operation="MULTIPLY")
    # What is all green is a crop in its rows, what has straw in it a meadow.
    if meadow and crop:
        meadow = s.mix(s.ramp(against, 0.5, 0.66, 1.0, 0.0), meadow, crop)
    plants, soils = s.times(plants, meadow) if meadow else plants, s.times(soils, soil) if soil else soils
    warm = s.scaled(s.mix(grows, soils, plants), light)
    if crumbs:
        out = s.math("SUBTRACT", s.math("ABSOLUTE", s.math("SUBTRACT", s.attr("_road_col"), 8.0)), 4.0)  # 0 at the asphalt, 4 where the strip ends
        stones, clumps = s.noise(at, 0.045, 3.0, 0.7), s.noise(at, 0.5, 4.0, 0.7)
        bare = s.ramp(s.math("SUBTRACT", clumps, s.math("MULTIPLY", out, 0.055)), 0.34, 0.46, 0.0, 1.0)
        gravel = s.grain("ground_gravel", at, 1.15)
        warm = s.mix(bare, warm, s.times((0.215, 0.19, 0.155), gravel) if gravel else s.mix(s.ramp(stones, 0.46, 0.6, 0.0, 1.0), (0.115, 0.095, 0.07, 1), (0.33, 0.305, 0.26, 1)))
    s.link(warm, s.out.inputs["Base Color"])
    s.link(0.97, s.out.inputs["Roughness"])
    s.bump(s.math("ADD", tufts, s.math("MULTIPLY", blades, 0.25)), 0.09)
    m.diffuse_color = (0.12, 0.2, 0.08, 1)


FAR = {"forest": (0.027, 0.036, 0.022), "scrub": (0.06, 0.09, 0.035), "meadow": (0.09, 0.15, 0.045), "farmland": (0.16, 0.16, 0.075), "residential": (0.18, 0.15, 0.13), "water": (0.03, 0.05, 0.07)}


def far(name, kind):
    """Land kilometres away: its kind's colour with spots as large as fields."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    s = Shader(m)
    at = s.place()
    spots = s.noise(at, 260.0 if kind != "forest" else 22.0, 4.0, 0.7)
    colour = FAR.get(kind, FAR["meadow"])
    if kind == "forest":  # needles, and here and there a group of leafy trees
        colour = s.mix(s.ramp(s.noise(at, 90.0, 3.0, 0.65), 0.52, 0.62, 0.0, 0.8), (*colour, 1), (0.075, 0.09, 0.03, 1))
    s.link(s.scaled(colour, s.ramp(spots, 0.3, 0.7, 0.45, 1.6)), s.out.inputs["Base Color"])
    s.link(1.0, s.out.inputs["Roughness"])
    m.diffuse_color = (*FAR.get(kind, FAR["meadow"]), 1)
    return m


def skin(name, picture="", rough=0.85):
    """Each face in its own colour; `picture`: the grain of plaster or tiles on it."""
    m = bpy.data.materials.new(name)
    s = Shader(m)
    photo = picture and s.grain(picture, s.on_the_face(), twice=False)
    s.link(s.times(s.attr("skin", "Color"), photo) if photo else s.attr("skin", "Color"), s.out.inputs["Base Color"])
    s.link(rough, s.out.inputs["Roughness"])
    if photo:
        m["metres"] = METRES[picture]
    m.diffuse_color = (0.7, 0.68, 0.62, 1)
    return m


def sky(scene, coll, high=34.0, turn=135.0, strength=5.0):
    """Sun `high` degrees over the horizon, from `turn` degrees clockwise of the north."""
    el, az = math.radians(high), math.radians(turn)
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy, sun.angle, sun.color = strength, math.radians(0.53), (1.0, 0.95, 0.88)
    o = bpy.data.objects.new("sun", sun)
    coll.objects.link(o)
    o.rotation_euler = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
    o.location = (0, 0, 900)
    w = bpy.data.worlds.new("sky")
    scene.world = w
    if not w.node_tree:
        w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    air, bg, end = (t.nodes.new(k) for k in ("ShaderNodeTexSky", "ShaderNodeBackground", "ShaderNodeOutputWorld"))
    air.sky_type, air.sun_disc, air.sun_elevation, air.sun_rotation = "MULTIPLE_SCATTERING", False, el, az
    bg.inputs[1].default_value = 0.05
    way, parts, up, below, haze, tone = (t.nodes.new(k) for k in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMath", "ShaderNodeMapRange", "ShaderNodeMix", "ShaderNodeCombineXYZ"))
    up.operation, up.inputs[1].default_value = "MAXIMUM", 0.01
    below.inputs[1].default_value, below.inputs[2].default_value = 0.0, -0.03
    haze.data_type, haze.blend_type, haze.inputs[7].default_value = "RGBA", "MULTIPLY", (0.42, 0.47, 0.40, 1)
    for k, x in zip((way, parts, up, tone, air, below, haze, bg, end), range(-1300, 500, 200)):
        k.location = (x, 0)
    for a, z in ((way.outputs["Generated"], parts.inputs[0]), (parts.outputs[2], up.inputs[0]), (parts.outputs[0], tone.inputs[0]), (parts.outputs[1], tone.inputs[1]), (up.outputs[0], tone.inputs[2]), (tone.outputs[0], air.inputs["Vector"]),
                 (parts.outputs[2], below.inputs[0]), (below.outputs[0], haze.inputs[0]), (air.outputs[0], haze.inputs[6]), (haze.outputs[2], bg.inputs[0]), (bg.outputs[0], end.inputs[0])):
        t.links.new(a, z)
