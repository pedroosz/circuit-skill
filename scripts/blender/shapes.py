"""A small builder for low-poly things: what a model file (`def make(b)`) gets as `b`. How to use it: ../../references/photos.md, "Model it".

Metres. y goes to its FRONT (north), x to the east, which is the left hand of who stands before it, z up, foot at zero: a stand's front row lies at the largest y. A piece for rows is centred on x = 0 and goes from
-REPEAT / 2 to REPEAT / 2. Every solid is closed, its faces look outward, and no two touch along a shared edge, so each can be checked alone.
`b.best` is True while the best version is made and False for the simpler one.
Few faces, and none of them to be seen: what is `smooth` is shaded round, corners stay crisp or are taken off a little (`soft`), and the plain materials have wear, dirt at the foot and grain."""

import contextlib
import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

GREY = dict(  # colour as light, roughness, metal, wear, ribs, grain: the ones needed again and again
    concrete_plain=((0.42, 0.41, 0.38), 0.88, 0, 1.0, None, 0.5), concrete_dark=((0.2, 0.2, 0.19), 0.9, 0, 1.0, None, 0.5), steel=((0.5, 0.52, 0.54), 0.45, 0.6), steel_dark=((0.09, 0.1, 0.11), 0.6, 0.3), white=((0.78, 0.78, 0.76), 0.6, 0),
    black=((0.03, 0.03, 0.033), 0.8, 0), glass=((0.03, 0.045, 0.05), 0.12, 0, 0.3), glass_green=((0.05, 0.09, 0.075), 0.15, 0, 0.3), glass_pale=((0.2, 0.27, 0.3), 0.15, 0, 0.3), dark=((0.05, 0.05, 0.05), 0.9, 0), asphalt=((0.1, 0.1, 0.105), 0.9, 0))


LEAF = (1.25, 1.15, 0.55)  # what a leaf does to the colour of the light that goes through it
PLAIN = 0.5  # of a plain material's picture in a metre
PICTURE = dict(concrete=0.42, wire_mesh=2.5, steel_sheet=1.0, painted_sheet=0.5, wood_planks=0.5)  # how often the kit's pictures come in a metre


def worn(m, colour, rough, metal, wear, ribs, grain, pictures=None):
    """The nodes of a plain material: large stains and small ones that lie in the world, so that no two pieces of a row are alike, and dirt up to half a metre from the foot.
    `pictures`: its colour, roughness and hollows out of files, on which all this lies; `colour` then only tones the picture."""
    nt = m.node_tree
    n, link, p = nt.nodes, nt.links.new, nt.nodes["Principled BSDF"]

    def node(kind, x, y, **values):
        k = n.new(kind)
        k.location = (x, y)
        for a, v in values.items():
            setattr(k, a, v)
        return k

    def maths(how, a, b, x, y, clamp=False):
        k = node("ShaderNodeMath", x, y, operation=how, use_clamp=clamp)
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                k.inputs[i].default_value = v
            else:
                link(v, k.inputs[i])
        return k.outputs[0]

    p.inputs["Metallic"].default_value = metal
    place = node("ShaderNodeNewGeometry", -1300, 200).outputs["Position"]
    noise = []
    for k, (scale, detail) in enumerate(((0.45, 3.0), (7.0, 5.0))):
        t = node("ShaderNodeTexNoise", -1100, 300 - 260 * k)
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = scale, detail
        link(place, t.inputs["Vector"])
        noise.append(t.outputs[0])
    both = maths("ADD", maths("MULTIPLY", noise[0], 0.55 * wear, -900, 300), maths("MULTIPLY", noise[1], 0.4 * wear, -900, 120), -740, 220)
    light = maths("ADD", both, 1 - 0.475 * wear, -590, 220)
    tone = node("ShaderNodeVectorMath", -430, 260, operation="SCALE")
    tone.inputs[0].default_value = colour
    if pictures:
        spread = node("ShaderNodeUVMap", -1300, 760, uv_map="uv").outputs[0]
        seen = {}
        for k, (what, im) in enumerate(pictures.items()):
            t = seen[what] = node("ShaderNodeTexImage", -1100, 1000 - 280 * k, image=im, name=what, label=what)
            link(spread, t.inputs["Vector"])
        by = node("ShaderNodeVectorMath", -590, 700, operation="MULTIPLY", name="tone", label="tone")
        link(seen["colour"].outputs["Color"], by.inputs[0])
        by.inputs[1].default_value = colour
        link(by.outputs[0], tone.inputs[0])
        if "rough" in seen:
            rough = maths("ADD", seen["rough"].outputs["Color"], 0.0, -430, 500)
        if "normal" in seen:
            hollow = node("ShaderNodeNormalMap", -430, -220, uv_map="uv")
            hollow.inputs["Strength"].default_value = grain
            link(seen["normal"].outputs["Color"], hollow.inputs["Color"])
            link(hollow.outputs[0], p.inputs["Normal"])
            grain = 0
    link(light, tone.inputs["Scale"])
    high = node("ShaderNodeAttribute", -1100, -260, attribute_name="high", attribute_type="GEOMETRY").outputs["Fac"]
    foot = maths("MULTIPLY", maths("SUBTRACT", 1.0, maths("MULTIPLY", high, 2.0, -900, -260), -740, -260, True), maths("MULTIPLY", noise[1], 1.1 * wear, -740, -100), -590, -200, True)
    mix = node("ShaderNodeMix", -240, 260, data_type="RGBA")
    link(foot, mix.inputs["Factor"])
    link(tone.outputs[0], mix.inputs[6])
    mix.inputs[7].default_value = (0.085, 0.07, 0.045, 1)
    link(mix.outputs[2], p.inputs["Base Color"])
    link(maths("ADD", rough - 0.14 * wear if isinstance(rough, (int, float)) else maths("SUBTRACT", rough, 0.14 * wear, -430, 420), maths("MULTIPLY", noise[1], 0.28 * wear, -430, 0), -240, 0, True), p.inputs["Roughness"])
    if ribs or grain:
        bump = node("ShaderNodeBump", -240, -220)
        bump.inputs["Distance"].default_value = 0.03 if ribs else 0.012
        bump.inputs["Strength"].default_value = 0.55 if ribs else grain
        if ribs:
            uv = node("ShaderNodeSeparateXYZ", -1100, -460)
            link(node("ShaderNodeUVMap", -1300, -460, uv_map="uv").outputs[0], uv.inputs[0])
            link(maths("SINE", maths("MULTIPLY", uv.outputs[0 if ribs[1] == "up" else 1], 2 * math.pi / ribs[0] / PLAIN, -900, -460), 0.0, -740, -460), bump.inputs["Height"])
        else:
            link(noise[1], bump.inputs["Height"])
        link(bump.outputs[0], p.inputs["Normal"])


def outward(q):
    """The normal of a polygon, not made to length one."""
    n = Vector((0, 0, 0))
    for a, b in zip(q, q[1:] + q[:1]):
        n += a.cross(b)
    return n


class Shapes:
    def __init__(self, name, best, kit=None, folder=None):
        self.name, self.best, self.kit, self.folder, self.many = name, best, kit or {}, folder, {}  # `folder`: where its own pictures lie; `many`: how often each comes in a metre
        self.v, self.f, self.uv, self.mat, self.shell, self.closed, self.normal, self.dark = [], [], [], [], [], [], {}, {}
        self.mats, self.round, self.stack = {}, [], [Matrix.Identity(4)]

    # ---------- where: moved, turned, mirrored
    @contextlib.contextmanager
    def at(self, x=0.0, y=0.0, z=0.0, turn=0.0, scale=1.0, mirror=False):
        """Everything inside is moved there and turned by so many degrees clockwise seen from above; `mirror`: left becomes right."""
        m = Matrix.Translation((x, y, z)) @ Matrix.Rotation(-math.radians(turn), 4, "Z") @ Matrix.Scale(scale, 4)
        self.stack.append(self.stack[-1] @ m @ (Matrix.Scale(-1, 4, (1, 0, 0)) if mirror else Matrix.Identity(4)))
        try:
            yield self
        finally:
            self.stack.pop()

    def both(self):
        """for _ in b.both(): what is built inside stands there twice, the second time mirrored left to right."""
        for mirror in (False, True):
            with self.at(mirror=mirror):
                yield mirror

    @staticmethod
    def along(a, b, step):
        """Places from a to b, evenly, about `step` apart, both ends too."""
        n = max(1, round(abs(b - a) / step))
        return [a + (b - a) * k / n for k in range(n + 1)]

    @staticmethod
    def fields(a, b, step):
        """The fields between such places: (from, to)."""
        p = Shapes.along(a, b, step)
        return list(zip(p, p[1:]))

    # ---------- materials
    def paint(self, name, colour, rough=0.75, metal=0.0, wear=1.0, ribs=None, grain=0.0):
        """A plain material of your own; colour as light, 0 to 1. `wear`: how much it is stained, faded and dirty at its foot (0: new).
        `ribs`: (metres from rib to rib, "up" or "along"): sheet with folds, or boards, that need no faces. `grain`: roughness one feels, 0 to 1: concrete 0.5."""
        if name not in self.mats:
            m = bpy.data.materials.get("own " + name)
            if m is None:
                m = bpy.data.materials.new("own " + name)
                m.use_nodes = True
                m.diffuse_color = (*(max(c, 0.02) ** 0.8 for c in colour), 1)
                worn(m, colour, rough, metal, wear, ribs, grain)
            self.mats[name] = m
        return name

    def from_kit(self, name):
        """A material of the box of models, "steel_sheet", "wire_mesh", "foliage tinted": they have pictures."""
        if name not in self.kit:
            raise KeyError(f"the kit has no material {name}; it has {', '.join(sorted(self.kit))}")
        self.mats[name] = self.kit[name]
        return name

    def has(self, name):
        return next((f for f in (os.path.join(self.folder or "", name + end) for end in (".png", ".jpg")) if os.path.isfile(f)), None)

    def file(self, name, colour=True):
        """A picture out of the folder `textures` beside the model file."""
        at = self.has(name)
        if not at:
            raise FileNotFoundError(f"no picture {name}.png or .jpg in the folder textures beside the model file")
        im = bpy.data.images.get(name)
        if im is None:
            im = bpy.data.images.load(at)
            im.name = name
            im.pack()
        im.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        return im

    def surface(self, name, picture, metres, colour=(1, 1, 1), rough=0.8, metal=0.0, wear=0.4, deep=1.0):
        """A material out of pictures that go on without a seam: textures/PICTURE_albedo and, where they are there, PICTURE_rough and PICTURE_normal (green upwards), .png or .jpg. One picture is `metres` wide and high.
        `colour` tones it, `wear`: stains and dirt at its foot on top as for `paint`, so that the picture is not seen to come again; `deep`: how much its hollows show. Round a `tube` it is wrapped along the bar."""
        if name not in self.mats:
            m = bpy.data.materials.get("own " + name)
            if m is None:
                m = bpy.data.materials.new("own " + name)
                m.use_nodes = True
                pictures = {"colour": self.file(picture + "_albedo")} | {k: self.file(f"{picture}_{k}", False) for k in ("rough", "normal") if self.has(f"{picture}_{k}")}
                a = np.empty(4 * math.prod(pictures["colour"].size), np.float32)
                pictures["colour"].pixels.foreach_get(a)
                m.diffuse_color = (*(max(c * t, 0.02) ** 0.8 for c, t in zip((a.reshape(-1, 4)[:, :3] ** 2.2).mean(0), colour)), 1)
                worn(m, colour, rough, metal, wear, None, deep, pictures)
            self.mats[name] = m
        self.many[name] = 1 / metres
        return name

    def cut(self, name, picture, tinted=True, through=None):
        """A material with a picture that has holes, textures/PICTURE.png, upright as it is seen: a bough, twigs, grass. Use it as `leaves`."""
        if name in self.mats or bpy.data.materials.get("own " + name):
            return self.leaves(name, None, tinted, through)
        im = self.file(picture)
        a = np.empty(4 * math.prod(im.size), np.float32)
        im.pixels.foreach_get(a)
        a = a.reshape(im.size[1], im.size[0], 4)
        bpy.data.images.remove(im)
        return self.leaves(name, a, tinted, through)

    def leaves(self, name, pixels, tinted=True, through=None):
        """A material with a picture you draw yourself (rows of red, green, blue, cover; the first row lies at the bottom), cut out where the cover is low.
        `through`: so much of the light goes through it, yellower than it came; without it 0.3 for what is tinted (leaves, grass) and nothing for the rest (signs, nets). Bare twigs and needles: 0 to 0.1."""
        through = through if through is not None else 0.3 if tinted else 0.0
        if name not in self.mats:
            m = bpy.data.materials.get("own " + name)
            if m is None:
                h, w = pixels.shape[:2]
                im = bpy.data.images.new(name, w, h, alpha=True)
                im.pixels.foreach_set(np.asarray(pixels, np.float32).ravel())
                im.alpha_mode = "CHANNEL_PACKED"
                im.pack()
                m = bpy.data.materials.new("own " + name)
                m.use_nodes = True
                n, link = m.node_tree.nodes, m.node_tree.links.new
                p, t = n["Principled BSDF"], n.new("ShaderNodeTexImage")
                t.image, t.location, p.inputs["Roughness"].default_value = im, (-700, 200), 0.85
                link(t.outputs["Alpha"], p.inputs["Alpha"])
                colour = t.outputs["Color"]
                # Deep in the crown it is darker (`dark` of a card), and no tree is one green from top to bottom.
                a, k, w = n.new("ShaderNodeAttribute"), n.new("ShaderNodeVectorMath"), n.new("ShaderNodeMath")
                a.attribute_name, a.location, k.operation, k.location, w.operation, w.location = "dark", (-700, -60), "SCALE", (-420, 120), "SUBTRACT", (-560, -20)
                w.inputs[0].default_value = 1.0
                link(a.outputs["Fac"], w.inputs[1])
                link(colour, k.inputs[0])
                link(w.outputs[0], k.inputs["Scale"])
                colour = k.outputs[0]
                if tinted:
                    k, a = n.new("ShaderNodeVectorMath"), n.new("ShaderNodeAttribute")
                    k.operation, k.location = "MULTIPLY", (-300, 200)
                    a.attribute_name, a.attribute_type, a.location = "tint", "INSTANCER", (-700, -200)
                    link(colour, k.inputs[0])
                    link(a.outputs["Vector"], k.inputs[1])
                    colour = k.outputs[0]
                link(colour, p.inputs["Base Color"])
                if through:
                    self._lit_through(m, p, t, colour, through)
                on = pixels[..., 3] > 0.5
                m.diffuse_color = (*(max(c, 0.02) ** 0.8 for c in pixels[on][:, :3].mean(0) ** 2.2), 1)
            self.mats[name] = m
        return name

    def _lit_through(self, m, p, picture, colour, through):
        """What the sun does to a leaf from behind. Both sides of a card keep the direction of its front, for it is a piece of a crown and no board."""
        n, link = m.node_tree.nodes, m.node_tree.links.new
        front, sign, turn = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeMapRange"), n.new("ShaderNodeVectorMath")
        front.location, sign.location, turn.location, turn.operation = (-700, -420), (-480, -520), (-260, -420), "SCALE"
        sign.inputs["To Min"].default_value, sign.inputs["To Max"].default_value = 1.0, -1.0  # Blender turns the direction round to who looks
        link(front.outputs["Backfacing"], sign.inputs["Value"])
        link(front.outputs["Normal"], turn.inputs[0])
        link(sign.outputs[0], turn.inputs["Scale"])
        # It comes on top of what the leaf throws back, for that light is not taken from it; where the picture has a hole there is none.
        warm, held, share, thin, both = (n.new("ShaderNode" + k) for k in ("VectorMath", "VectorMath", "Math", "BsdfTranslucent", "AddShader"))
        warm.operation, held.operation, share.operation = "MULTIPLY", "SCALE", "MULTIPLY"
        warm.location, held.location, share.location, thin.location, both.location, n["Material Output"].location = (-100, -300), (80, -300), (-100, -120), (260, -300), (450, 0), (650, 0)
        warm.inputs[1].default_value, share.inputs[1].default_value = LEAF, through
        link(turn.outputs[0], p.inputs["Normal"])
        link(turn.outputs[0], thin.inputs["Normal"])
        link(colour, warm.inputs[0])
        link(warm.outputs[0], held.inputs[0])
        link(picture.outputs["Alpha"], share.inputs[0])
        link(share.outputs[0], held.inputs["Scale"])
        link(held.outputs[0], thin.inputs["Color"])
        link(p.outputs[0], both.inputs[0])
        link(thin.outputs[0], both.inputs[1])
        link(both.outputs[0], n["Material Output"].inputs["Surface"])
        m["through"] = through

    def _mat(self, name):
        if name not in self.mats:
            if name not in GREY:
                raise KeyError(f"no material {name}: make it with b.paint(\"{name}\", (r, g, b)), or take one of {', '.join(GREY)}")
            self.paint(name, *GREY[name])
        return list(self.mats).index(name)

    # ---------- faces
    def _add(self, points, faces, mat, closed, uv=None, smooth=False, normals=None, dark=None):
        """One shell. `smooth`: for all or for each face; `normals` and `dark` for each point. `uv`: for each face its corners' places in the picture; without it the picture lies flat on the face, as large as the kit has it."""
        m = self.stack[-1]
        turned = m.determinant() < 0
        base, i = len(self.v), self._mat(mat) if isinstance(mat, str) else [self._mat(k) for k in mat]
        p = [m @ Vector(q) for q in points]
        self.v += p
        for k in range(len(p)):
            if normals is not None:
                self.normal[base + k] = (m.to_3x3() @ Vector(normals[k])).normalized()
            if dark is not None:
                self.dark[base + k] = dark[k]
        shell = len(self.closed)
        self.closed.append(closed)
        for k, f in enumerate(faces):
            t = uv[k] if uv else None
            if turned:
                f, t = f[::-1], t[::-1] if t else None
            if normals is not None and outward([p[j] for j in f]).dot(sum((self.normal[base + j] for j in f), Vector())) < 0:
                f, t = f[::-1], t[::-1] if t else None  # its front is the side that the light is meant to fall on
            if t is None:
                n = outward([p[j] for j in f])
                a = max(range(3), key=lambda c: abs(n[c]))
                t = [((p[j][1], p[j][2]) if a == 0 else (p[j][0], p[j][2]) if a == 1 else (p[j][0], p[j][1])) for j in f]
                called = mat if isinstance(mat, str) else mat[k]
                many = self.many.get(called) or PICTURE.get(called.split(".")[0], PLAIN)
                t = [(u * many, v * many) for u, v in t]
            self.f.append(tuple(base + j for j in f))
            self.uv.append(t)
            self.mat.append(i if isinstance(i, int) else i[k])
            self.shell.append(shell)
            self.round.append(smooth if isinstance(smooth, bool) else smooth[k])

    def quad(self, *p, mat, uv=None, normals=None, dark=None):
        """An open face of three or four corners, counter-clockwise as seen from its front: leaves, nets, panes. It is seen from behind too."""
        self._add(p, [tuple(range(len(p)))], mat, False, [list(uv)] if uv else None, False, normals, dark)

    def sheet(self, rows, mat, smooth=True, uv=None, normals=None, dark=None):
        """An open skin through `rows` of points, each row as long as the others; seen from its front the rows go up and each row goes to the right. `uv`: the same rows for the picture."""
        n, m = len(rows), len(rows[0])
        f = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(n - 1) for j in range(m - 1)]
        flat = [p for r in uv for p in r] if uv else None
        self._add([p for r in rows for p in r], f, mat, False, [[flat[k] for k in q] for q in f] if uv else None, smooth, [p for r in normals for p in r] if normals else None, [p for r in dark for p in r] if dark else None)

    def skin(self, points, faces, mat, smooth=False, uv=None):
        """An open body of your own; `mat` one material or one for each face."""
        self._add(points, faces, mat, False, uv, smooth)

    def solid(self, points, faces, mat, smooth=False, soft=0.0, uv=None):
        """Any closed body of your own. `soft`: so many metres are taken off its edges, only in the best version."""
        if soft and self.best:
            bm = bmesh.new()
            v = [bm.verts.new(p) for p in points]
            for f in faces:
                bm.faces.new([v[k] for k in f])
            bm.normal_update()
            edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(35)]
            bmesh.ops.bevel(bm, geom=edges, offset=soft, segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
            bm.verts.index_update()
            points, faces, smooth = [v.co.copy() for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces], True
            bm.free()
        self._add(points, faces, mat, True, uv, smooth=smooth)

    def box(self, x, y, z, mat, soft=0.0):
        """From x[0] to x[1], y[0] to y[1], z[0] to z[1]."""
        (a, b), (c, d), (e, f) = sorted(x), sorted(y), sorted(z)
        p = [(i, j, k) for k in (e, f) for i, j in ((a, c), (b, c), (b, d), (a, d))]
        self.solid(p, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat, soft=soft)

    def profile(self, outline, x, mat, axis="x", smooth=False, soft=0.0):
        """An outline pulled along an axis from x[0] to x[1]. Its points are (y, z) for axis "x", (x, z) for "y" and (x, y) for "z"; either way round."""
        a, b = sorted(x)
        n = len(outline)
        area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(outline, outline[1:] + outline[:1]))
        o = list(outline if (area > 0) == (axis != "y") else outline[::-1])
        put = {"x": lambda t, p: (t, p[0], p[1]), "y": lambda t, p: (p[0], t, p[1]), "z": lambda t, p: (p[0], p[1], t)}[axis]
        pts = [put(t, p) for t in (a, b) for p in o]
        self.solid(pts, [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)], mat, [False, False] + [smooth] * n, soft)

    def bar(self, p, q, mat, wide=0.12, high=None, up=(0, 0, 1)):
        """A straight beam from p to q with a rectangular section."""
        p, q = Vector(p), Vector(q)
        a = (q - p).normalized()
        s = a.cross(Vector(up))
        s = (s if s.length > 0.05 else a.cross(Vector((0, 1, 0)))).normalized()
        t, w, h = s.cross(a), wide / 2, (high or wide) / 2
        c = [-s * w - t * h, s * w - t * h, s * w + t * h, -s * w + t * h]
        self.solid([v + k for v in (p, q) for k in c], [(0, 1, 2, 3), (7, 6, 5, 4)] + [(k, k + 4, (k + 1) % 4 + 4, (k + 1) % 4) for k in range(4)], mat)

    def tube(self, points, mat, radius=0.05, sides=None, taper=None):
        """A round bar through points; `taper`: the radius at its other end."""
        sides = sides or (10 if self.best else 5)
        pts = [Vector(p) for p in points]
        rings, up = [], None
        for k, p in enumerate(pts):
            a = (pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]).normalized()
            s = up if up is not None else Vector((0, 0, 1)) if abs(a.z) < 0.9 else Vector((0, 1, 0))
            s = (s - a * s.dot(a)).normalized()
            up, t = s, a.cross(s)
            r = radius + ((taper if taper is not None else radius) - radius) * k / (len(pts) - 1)
            rings += [p + (s * math.cos(w) + t * math.sin(w)) * r for w in (2 * math.pi * j / sides for j in range(sides))]
        n = len(pts)
        f = [tuple(range(sides))[::-1], tuple(range((n - 1) * sides, n * sides))]
        f += [(k * sides + j, k * sides + (j + 1) % sides, (k + 1) * sides + (j + 1) % sides, (k + 1) * sides + j) for k in range(n - 1) for j in range(sides)]
        uv = None
        if mat in self.many:  # wrapped along the bar, whole times round it
            far = [0.0]
            for p, q in zip(pts, pts[1:]):
                far.append(far[-1] + (q - p).length)
            many, round_ = self.many[mat], max(1, round(2 * math.pi * radius * self.many[mat]))
            put = lambda i: (rings[i] - pts[i // sides]).to_tuple()
            uv = [[(put(i)[0] * many, put(i)[1] * many) for i in q] for q in f[:2]]
            uv += [[((j + a) / sides * round_, far[k + b] * many) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))] for k in range(n - 1) for j in range(sides)]
        self.solid(rings, f, mat, [False, False] + [True] * (len(f) - 2), uv=uv)

    def slab(self, rows, thick, mat, under=None):
        """A closed sheet: `rows` of points, each row as long as the others, seen from above; `under` another material below. For roofs of any form."""
        n, m = len(rows), len(rows[0])
        top = [Vector(p) for r in rows for p in r]
        if sum(outward([top[i * m + j], top[i * m + j + 1], top[(i + 1) * m + j + 1], top[(i + 1) * m + j]]).z for i in range(n - 1) for j in range(m - 1)) < 0:
            rows = rows[::-1]
            top = [Vector(p) for r in rows for p in r]
        k = len(top)
        pts, f, mats = top + [p - Vector((0, 0, thick)) for p in top], [], []
        for i in range(n - 1):
            for j in range(m - 1):
                a, b, c, d = i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j
                f += [(a, b, c, d), (d + k, c + k, b + k, a + k)]
                mats += [mat, under or mat]
        rim = [j for j in range(m)] + [i * m + m - 1 for i in range(1, n)] + [(n - 1) * m + j for j in range(m - 2, -1, -1)] + [i * m for i in range(n - 2, 0, -1)]
        for a, b in zip(rim, rim[1:] + rim[:1]):
            f.append((b, a, a + k, b + k))
            mats.append(mat)
        self._add(pts, f, mats, True, smooth=True)

    # ---------- parts of buildings
    def roof(self, x, y, front, back, thick, mat, under=None, rise=0.0, parts=(1, 1), sag=0.0):
        """Over x and y. `front` and `back`: heights of the top at the larger and the smaller y. `rise`: a barrel, so much higher in the middle of y; `sag`: a membrane, lower between its ends in x."""
        nx, ny = parts if self.best else [max(1, p // 2) for p in parts]
        rows = []
        for i in range(ny + 1):
            t = i / ny
            rows.append([(x[0] + (x[1] - x[0]) * j / nx, y[0] + (y[1] - y[0]) * t, back + (front - back) * t + rise * 4 * t * (1 - t) - sag * math.sin(math.pi * j / nx) ** 2) for j in range(nx + 1)])
        self.slab(rows, thick, mat, under)

    def seating(self, x, y, z, rows, run=0.8, rise=0.4, step="concrete_plain", seat=None, aisles=(), aisle=1.2, base=None, colours=None):
        """Steps that climb away from the front: the first row's front edge at y, its floor at z. `seat` a material (or `colours`, one for each row): a strip of seats on every row,
        left out where the `aisles` (places on x) are. `base`: the steps' underside reaches down to this height; without it they are a sloping slab."""
        a, b = sorted(x)
        out = [(y, z)]
        for k in range(rows):
            out += [(y - k * run, z + k * rise)] if k else []
            out += [(y - (k + 1) * run, z + k * rise)]
        # Up each riser, along each tread.
        line = [(y, z if base is not None else z - 0.25)]
        for k in range(rows):
            line += [(y - k * run, z + k * rise), (y - (k + 1) * run, z + k * rise)]
        back = y - rows * run
        line += [(back, base)] if base is not None else [(back, z + (rows - 1) * rise - 0.35)]
        if base is not None:
            line[0] = (y, base)
            if abs(base - z) < 1e-6:
                line = line[1:]
        self.profile(line, (a, b), step)
        if not seat and not colours:
            return
        cuts, start = [], a + 0.1
        for c in sorted(aisles):
            cuts.append((start, c - aisle / 2))
            start = c + aisle / 2
        cuts.append((start, b - 0.1))
        for k in range(rows):
            mat, f, h = colours[k % len(colours)] if colours else seat, y - k * run - run * 0.42, z + k * rise
            for p, q in cuts:
                if q - p < 0.4:
                    continue
                if self.best:  # a seat and its back: an angle
                    self.profile([(f + 0.02, h + 0.36), (f + 0.02, h + 0.43), (f - 0.33, h + 0.43), (f - 0.4, h + 0.8), (f - 0.45, h + 0.8), (f - 0.38, h + 0.36)], (p, q), mat)
                else:
                    self.quad((p, f, h + 0.4), (q, f, h + 0.4), (q, f - 0.42, h + 0.75), (p, f - 0.42, h + 0.75), mat=mat)

    def steps(self, x, y, z, rows, run, rise, mat="concrete_plain"):
        """The small steps of an aisle: two for each row of a stand."""
        for k in range(rows - 1):
            f = y - (k + 1) * run
            self.box(x, (f, f + run / 2), (z + k * rise - 0.02, z + (k + 0.5) * rise), mat)

    def truss(self, p, q, mat, deep=0.8, parts=6, wide=0.1):
        """Two chords with slanted bars between; p to q is the upper chord."""
        p, q, d = Vector(p), Vector(q), Vector((0, 0, -deep))
        self.bar(p, q, mat, wide)
        self.bar(p + d, q + d, mat, wide)
        parts = parts if self.best else max(2, parts // 2)
        for k in range(parts):
            a, b = p.lerp(q, k / parts), p.lerp(q, (k + 1) / parts)
            self.bar(*((a, b + d) if k % 2 == 0 else (a + d, b)), mat, wide * 0.7)

    def rail(self, points, mat="steel", high=1.1, bars=2, post=2.0, thick=0.05):
        """A hand rail along points on the floor."""
        for p, q in zip(points, points[1:]):
            p, q = Vector(p), Vector(q)
            for k in range(bars):
                h = Vector((0, 0, high * (k + 1) / bars))
                self.bar(p + h, q + h, mat, thick)
            if self.best:
                n = max(1, round((q - p).length / post))
                for k in range(n + 1 if q == Vector(points[-1]) else n):
                    a = p.lerp(q, k / n)
                    self.bar(a, a + Vector((0, 0, high)), mat, thick)

    def pane(self, x, y, z, mat, look=1):
        """A window, a door or a board: one flat piece just before a wall whose face is at y. `look` 1: it looks to the front, -1 to the back."""
        (a, b), (c, d), h = sorted(x), sorted(z), y + 0.03 * look
        p = [(b, h, c), (a, h, c), (a, h, d), (b, h, d)]
        self.quad(*(p if look > 0 else p[::-1]), mat=mat)

    def pane_x(self, x, y, z, mat, look=1):
        """The same on a wall that looks to the right (look 1) or to the left (-1), whose face is at x."""
        (a, b), (c, d), h = sorted(y), sorted(z), x + 0.03 * look
        p = [(h, a, c), (h, b, c), (h, b, d), (h, a, d)]
        self.quad(*(p if look > 0 else p[::-1]), mat=mat)

    def openings(self, x, y, z, wall, holes, deep=0.35, thick=0.4):
        """A wall that looks to the front at y with real openings: `holes` are (x0, x1, z0, z1, what is seen in them). The wall is `thick`, the openings are `deep`."""
        xs = sorted({round(v, 4) for v in (*x, *(v for h in holes for v in h[:2]))})
        zs = sorted({round(v, 4) for v in (*z, *(v for h in holes for v in h[2:4]))})
        inside = lambda i, k: next((h for h in holes if h[0] - 1e-4 <= xs[i] and xs[i + 1] <= h[1] + 1e-4 and h[2] - 1e-4 <= zs[k] and zs[k + 1] <= h[3] + 1e-4), None)
        nx, nz, pts, faces, mats, at = len(xs) - 1, len(zs) - 1, [], [], [], {}

        def v(i, k, e):
            if (i, k, e) not in at:
                at[i, k, e] = len(pts)
                pts.append((xs[i], (y, y - deep, y - thick)[e], zs[k]))
            return at[i, k, e]

        depth = [[1 if inside(i, k) else 0 for k in range(nz)] for i in range(nx)]
        for i in range(nx):
            for k in range(nz):
                e, h = depth[i][k], inside(i, k)
                faces.append((v(i + 1, k, e), v(i, k, e), v(i, k + 1, e), v(i + 1, k + 1, e)))
                mats.append(h[4] if h else wall)
                faces.append((v(i, k, 2), v(i + 1, k, 2), v(i + 1, k + 1, 2), v(i, k + 1, 2)))
                mats.append(wall)
                # Where the depth changes there is a reveal; it looks to the deeper side.
                for di, dk, a, c in ((1, 0, (i + 1, k), (i + 1, k + 1)), (0, 1, (i + 1, k + 1), (i, k + 1)), (-1, 0, (i, k + 1), (i, k)), (0, -1, (i, k), (i + 1, k))):
                    o = depth[i + di][k + dk] if 0 <= i + di < nx and 0 <= k + dk < nz else 2
                    for u in range(e, o):  # step by step, so that every edge meets its like
                        faces.append((v(*a, u), v(*c, u), v(*c, u + 1), v(*a, u + 1)))
                        mats.append(wall)
        self._add(pts, faces, mats, True)

    # ---------- to Blender
    def object(self, what):
        me = bpy.data.meshes.new(f"{self.name} {what}")
        me.from_pydata([tuple(v) for v in self.v], [], self.f)
        for m in self.mats.values():
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.mat)
        me.uv_layers.new(name="uv").data.foreach_set("uv", [c for f in self.uv for p in f for c in p])
        me.attributes.new("round", "BOOLEAN", "FACE").data.foreach_set("value", self.round)
        bm = bmesh.new()
        bm.from_mesh(me)
        many = [f for f in bm.faces if len(f.verts) > 4]
        if many:  # the ends of profiles: quads where they can be had
            new = bmesh.ops.triangulate(bm, faces=many)["faces"]
            bmesh.ops.join_triangles(bm, faces=new, cmp_materials=True, angle_face_threshold=0.02, angle_shape_threshold=3.2)
        bm.to_mesh(me)
        bm.free()
        me.shade_smooth()
        v = np.empty(3 * len(me.vertices), np.float32)
        me.vertices.foreach_get("co", v)
        me.vertices.foreach_set("co", np.round(v * 1024) / 1024)
        me.attributes.new("high", "FLOAT", "POINT").data.foreach_set("value", v[2::3])
        if self.dark:
            me.attributes.new("dark", "FLOAT", "POINT").data.foreach_set("value", [self.dark.get(k, 0.0) for k in range(len(me.vertices))])
        me.update()
        self._shade(me)
        return bpy.data.objects.new(me.name, me)

    def _shade(self, me):
        """Each corner looks where the faces round its point look together, large ones counting for more, so that flat parts stay flat and round ones have no facets; over an edge it stops."""
        round_ = me.attributes.get("round")
        is_round = np.zeros(len(me.polygons), bool)
        if round_:
            round_.data.foreach_get("value", is_round)
        n, size = [p.normal.copy() for p in me.polygons], [p.area for p in me.polygons]
        at = [[] for _ in me.vertices]
        for p in me.polygons:
            for k in p.vertices:
                at[k].append(p.index)
        out = [None] * len(me.loops)
        near, far = math.cos(math.radians(33)), math.cos(math.radians(80))
        for p in me.polygons:
            i = p.index
            for loop, k in zip(p.loop_indices, p.vertices):
                if k in self.normal:
                    out[loop] = self.normal[k]
                    continue
                s = Vector((0, 0, 0))
                for j in at[k]:
                    if n[i].dot(n[j]) > (far if is_round[i] and is_round[j] else near):
                        s += n[j] * size[j]
                out[loop] = s.normalized() if s.length > 0 else n[i]
        me.normals_split_custom_set(out)
        if round_:
            me.attributes.remove(round_)

    def faults(self):
        """What is wrong with it, in words: closed bodies that are open, twisted or inside out, faces without a size, faces twice, points of no face."""
        bad, shells = [], {}
        for f, s in zip(self.f, self.shell):
            shells.setdefault(s, []).append(f)
        for s, faces in shells.items():
            if not self.closed[s]:
                continue
            edges, volume, o = {}, 0.0, self.v[faces[0][0]]
            for f in faces:
                for a, b in zip(f, f[1:] + f[:1]):
                    edges[a, b] = edges.get((a, b), 0) + 1
                for a, b in zip(f[1:], f[2:]):
                    volume += (self.v[f[0]] - o).dot((self.v[a] - o).cross(self.v[b] - o)) / 6
            if any(n != 1 or edges.get((b, a), 0) != 1 for (a, b), n in edges.items()):
                bad.append(f"body {s} is open or its faces do not agree, near {tuple(round(c, 1) for c in o)}")
            elif volume <= 0:
                bad.append(f"body {s} is inside out, near {tuple(round(c, 1) for c in o)}")
        seen = set()
        for f in self.f:
            q = [self.v[i] for i in f]
            if outward(q).length < 2e-6:
                bad.append(f"a face without a size near {tuple(round(c, 1) for c in q[0])}")
            k = tuple(sorted(tuple(round(c, 3) for c in p) for p in q))
            if k in seen:
                bad.append(f"two faces in one place near {tuple(round(c, 1) for c in q[0])}")
            seen.add(k)
        if len({i for f in self.f for i in f}) != len(self.v):
            bad.append("points that belong to no face")
        return bad
