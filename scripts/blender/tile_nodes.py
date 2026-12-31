"""Geometry Nodes that a piece of a long road needs beside those in nodes.py: its paint stroke by stroke, its bridges, houses under their measured roofs."""
import math

from graph import BOO, FLT, GEO, INT, MANY, MAT, OBJ, UP, group
from nodes import frame


def on_the_ground():
    """The road without its bridges and tunnels: what the land follows, and what streets under a bridge do not end at."""
    nt, b = group("Tile_Road_On_The_Ground", [("Geometry", GEO), ("Road Surface", OBJ)])
    return b.end(b.only(b.thing(b.gi["Road Surface"]), b.lt(b.hi(b.attr("bridge"), b.attr("tube")), 0.01)))


def in_the_tunnels():
    """What of the road runs in a tunnel: what stands or is painted in there asks it and not the hill."""
    nt, b = group("Tile_Road_In_The_Tunnels", [("Geometry", GEO), ("Road Surface", OBJ)])
    return b.end(b.only(b.thing(b.gi["Road Surface"]), b.gt(b.attr("tube"), 0.01)))


def free_ground():
    """Under a bridge the land keeps the height that was measured there: it belongs to what goes below. Where the bridge ends the bank comes up to the road, and a road that goes through below lies on it too: under the surface of
    a road that is on the ground the land stays deeper than that. Over a tunnel and beside it (`free` is 2) it is as it was measured, whatever runs close by."""
    nt, b = group("Tile_Ground_Under_Bridges", [("Geometry", GEO), ("Roads", MANY, None, None, None, "Those that lie on the ground"), ("Deeper", FLT, 0.35, 0.0, 3.0, "Under the asphalt near a bridge the land stays so much below it at least, m")])
    g, p = b.gi["Geometry"], b.pos()
    r = b.do("GeometryNodeRealizeInstances", {0: b.do("GeometryNodeCollectionInfo", {"Collection": b.gi["Roads"]}, transform_space="RELATIVE")})
    r = b.keep(r, "_z", b.z(b.pos()))
    r = b.move(r, b.flat(b.pos()))
    top = b.do("GeometryNodeSampleNearestSurface", {0: r, "Value": b.attr("_z"), "Sample Position": b.flat(p)}, data_type="FLOAT")
    away = b.near(r, b.flat(p), "FACES")[1]
    z = b.switch(b.gt(b.attr("free"), 0.5), b.z(p), b.attr("own_z"))
    z = b.switch(b.both(b.lt(b.attr("free"), 1.5), b.lt(away, 1.2)), z, b.lo(z, b.sub(top, b.gi["Deeper"])))
    return b.end(b.move(g, b.flat(p, z), b.gt(b.hi(b.attr("free"), b.attr("under")), 0.5)))


def paint_lines(paint):
    """Paint on the road: every stroke is a line of its own with its width, and lies on the asphalt whatever is done to that."""
    nt, b = group("Tile_Paint_On_The_Road", [("Geometry", GEO), ("Strokes", OBJ, None, None, None, "Curves with the point attribute width, one for each painted stroke"), ("Roads", MANY),
                                             ("Lift", FLT, 0.006, 0.0, 0.1, "Over the asphalt, m"), ("Material", MAT, paint)])
    g = b.gi
    c = b.poly(b.thing(g["Strokes"]))
    right = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", b.flat(b.do("GeometryNodeInputTangent", {})), UP))
    c = b.keep(b.keep(c, "_o", b.pos(), "FLOAT_VECTOR"), "_r", b.vmath("SCALE", right, scale=b.attr("width")), "FLOAT_VECTOR")
    c = b.keep(c, "_s", b.do("GeometryNodeSplineParameter", {}, "Length"))
    m = b.sweep(b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"}), b.line(2, "_k"))
    side = b.sub(b.attr("_k"), 0.5)
    m = b.move(m, b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("SCALE", b.attr("_r", "FLOAT_VECTOR"), scale=side)))
    road = b.do("GeometryNodeRealizeInstances", {0: b.do("GeometryNodeCollectionInfo", {"Collection": g["Roads"]}, transform_space="RELATIVE")})
    m = b.move(m, b.flat(b.pos(), b.add(b.on_ground(road, b.pos()), g["Lift"])))
    m = b.do("GeometryNodeFlipFaces", {0: m, "Selection": b.lt(b.z(b.do("GeometryNodeInputNormal", {})), 0.0)})
    m = b.keep(m, "UVMap", b.combine_xyz(b.mul(side, b.attr("width")), b.attr("_s"), 0.0), "FLOAT2", "CORNER")
    return b.end(b.paint(m, g["Material"]), True)


def ground_sheets():
    """Ground of another kind: flat pieces cut along the land's squares lie on the land whatever it does."""
    nt, b = group("Tile_Ground_Of_Another_Kind", [("Geometry", GEO), ("Ground", OBJ), ("Lift", FLT, 0.03, 0.0, 1.0, "Over the land, m"), ("Material", MAT)])
    g, p = b.gi, b.pos()
    ground = b.thing(g["Ground"])
    there = b.only(g["Geometry"], b.down(ground, p)[0], "POINT")  # and none where there is no land
    laid = b.move(there, b.flat(p, b.add(b.on_ground(ground, p), g["Lift"])))
    # Beside a tunnel's mouth one corner of a piece may lie below and the next one up on the hill: nobody paves a wall.
    laid = b.only(laid, b.gt(b.math("ABSOLUTE", b.z(b.do("GeometryNodeInputNormal", {}))), 0.3), "FACE")
    return b.end(b.paint(laid, g["Material"]), True)


def edge_fall(b):
    """So much lower than its middle the asphalt's edges lie by the crown: what `road` in nodes.py makes, asked on the line itself."""
    flat = b.ramp(b.math("ABSOLUTE", b.attr_or("bank_deg", 0.0)), 0.0, 1.5, 1.0, 0.0)
    return b.mul(b.mul(b.mul(b.lo(b.hi(b.attr_or("crown", 0.015), 0.0), 0.05), flat), b.mul(b.add(b.attr("width_left"), b.attr("width_right")), 0.5)), -1.0)


def deck(concrete, joint):
    """A bridge under a piece of the road: a raised cap on each side, an edge beam, what carries it, and a wall at both ends that goes into the ground. It follows the road's line. What carries it is one belly between
    two webs (a slab, or a box if it is deep and reaches far out) or a row of beams."""
    nt, b = group("Tile_Bridge_Under_The_Road", [("Geometry", GEO), ("Spline", OBJ, None, None, None, "The road's line"), ("From", FLT, 0.0, 0.0, None, "Metres along the line"), ("To", FLT, 20.0, 0.0),
                                                 ("Cap Left", FLT, 1.0, 0.1, 10.0, "So far beyond the asphalt, m"), ("Cap Right", FLT, 1.0, 0.1, 10.0), ("Cap Height", FLT, 0.12, 0.0, 0.5), ("Thickness", FLT, 1.2, 0.2, 60.0),
                                                 ("Beams", INT, 1, 1, 30, "1: one belly from web to web"), ("Reach", FLT, 0.5, 0.0, 6.0, "So far the slab reaches out beyond what carries it, m"),
                                                 ("Slope", FLT, 0.0, 0.0, 1.0, "Of the webs: so far inwards a metre of depth"), ("Skew", FLT, 0.0, -2.0, 2.0, "How much further along its right side is, a metre of width"),
                                                 ("End Walls", FLT, 9.0, 0.0, 60.0, "How far they go down, m; 0: none"), ("Joints", BOO, False, None, None, "A strip of steel across the asphalt at both ends"), ("Material", MAT, concrete), ("Joint Material", MAT, joint)])
    g = b.gi
    c = trimmed(b, b.thing(g["Spline"]), g["From"], g["To"])
    c = b.do("GeometryNodeResampleCurve", {"Curve": c, "Mode": "Length", "Length": 2.0})
    right, up = frame(b, b.attr_or("bank_deg", 0.0))
    c = b.keep(c, "_f", edge_fall(b))
    for n, v in ("_o", b.vmath("ADD", b.pos(), b.vmath("SCALE", up, scale=edge_fall(b)))), ("_r", right), ("_u", up), ("_t", b.do("GeometryNodeInputTangent", {})):
        c = b.keep(c, n, v, "FLOAT_VECTOR")
    c = b.keep(b.keep(c, "_wL", b.mul(b.attr("width_left"), -1.0)), "_wR", b.attr("width_right"))
    c = b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"})
    rim = 10  # points of the section that are always there: the right cap, its edge beam, and the same on the left; the beams' own lie between them
    m = b.do("GeometryNodeCurveToMesh", {"Curve": c, "Profile Curve": b.closed(b.line(b.do("ShaderNodeMath", {0: b.mul(g["Beams"], 4.0), 1: float(rim)}, operation="ADD"), "_k")), "Fill Caps": True})
    wl, wr, high, deep = b.attr("_wL"), b.attr("_wR"), g["Cap Height"], b.mul(g["Thickness"], -1.0)
    l0, r0 = b.sub(wl, g["Cap Left"]), b.add(wr, g["Cap Right"])
    k = b.attr("_k")
    j = b.sub(k, 9.0)
    beam = b.math("FLOOR", b.div(j, 4.0))
    corner = b.sub(j, b.mul(beam, 4.0))
    first, last = b.sub(b.sub(r0, 0.35), g["Reach"]), b.add(b.add(l0, 0.35), g["Reach"])
    one = b.eq(g["Beams"], 1)
    each = b.div(b.sub(first, last), g["Beams"])
    half = b.switch(one, 0.3, b.mul(each, 0.5))
    middle = b.sub(first, b.mul(b.add(beam, 0.5), each))
    low = b.both(b.gt(corner, 0.5), b.lt(corner, 2.5))
    out = b.sub(half, b.switch(low, 0.0, b.mul(g["Slope"], b.sub(g["Thickness"], 0.5))))
    beam_x = b.add(middle, b.switch(b.lt(corner, 1.5), b.mul(out, -1.0), out))
    under = b.math("MAXIMUM", b.mul(deep, 0.6), -0.48)  # the slab between its beams
    beam_y = b.switch(low, under, deep)
    # Round the section: the left cap, under the asphalt, the right cap, its edge beam, the beams from right to left, the left edge beam.
    lat = [l0, b.add(wl, -0.02), wl, wr, b.add(wr, 0.02), r0, r0, b.sub(r0, 0.35), b.sub(r0, 0.36)]
    tall = [high, high, -0.06, -0.06, high, high, -0.5, -0.5, under]
    last_one = b.gt(k, b.add(b.mul(g["Beams"], 4.0), 8.5))
    at = b.lo(k, 8.0)
    x = b.switch(b.gt(k, 8.5), b.choose(at, *lat), b.switch(last_one, beam_x, l0))
    y = b.switch(b.gt(k, 8.5), b.choose(at, *tall), b.switch(last_one, beam_y, -0.5))
    r = b.attr("_r", "FLOAT_VECTOR")
    flat = b.vmath("NORMALIZE", b.flat(r))
    ahead = b.vmath("CROSS_PRODUCT", UP, flat)
    t = b.attr("_t", "FLOAT_VECTOR")
    slant = b.vmath("ADD", r, b.vmath("SCALE", b.vmath("SCALE", t, scale=b.div(1.0, b.hi(b.vmath("LENGTH", b.flat(t)), 0.1))), scale=g["Skew"]))  # along the road as it climbs
    place = lambda x, y: b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("ADD", b.vmath("SCALE", slant, scale=x), b.vmath("SCALE", b.attr("_u", "FLOAT_VECTOR"), scale=y)))
    m = b.paint(b.move(m, place(x, y)), g["Material"])
    ends = b.only(b.do("GeometryNodeCurveToPoints", {"Curve": c}, mode="EVALUATED"), b.any(b.eq(b.index(), 0), b.eq(b.index(), b.sub(b.do("GeometryNodeAttributeDomainSize", {0: c}, "Point Count", component="CURVE"), 1))), "POINT")
    cube = b.do("GeometryNodeMeshCube", {})
    # The end walls: a block across under each end, out to the slab's rims.
    at = b.vmath("ADD", place(b.mul(b.add(l0, r0), 0.5), -0.45), b.combine_xyz(0.0, 0.0, b.mul(g["End Walls"], -0.5)))
    walls = b.keep(ends, "_m", b.matrix(b.vmath("SCALE", slant, scale=b.sub(b.sub(r0, l0), 0.7)), b.vmath("SCALE", ahead, scale=1.0), b.combine_xyz(0.0, 0.0, g["End Walls"]), at), "FLOAT4X4")
    walls = b.paint(b.do("GeometryNodeRealizeInstances", {0: b.many(walls, cube, "_m", b.gt(g["End Walls"], 0.01))}), g["Material"])
    # The joints: a strip a hand wide, a hair over the asphalt, in four pieces that follow its crown.
    crown = b.mul(b.attr("_f"), -1.0)
    row, steel = [place(b.mul(w, part), b.add(b.mul(crown, high), -0.017)) for w, part, high in ((wl, 1.0, 0.0), (wl, 0.5, 0.75), (wl, 0.0, 1.0), (wr, 0.5, 0.75), (wr, 1.0, 0.0))], []
    for v, w in zip(row, row[1:]):
        one = b.keep(ends, "_m", b.matrix(b.vmath("SUBTRACT", w, v), b.vmath("SCALE", ahead, scale=0.32), b.combine_xyz(0.0, 0.0, 0.05), b.vmath("SCALE", b.vmath("ADD", v, w), scale=0.5)), "FLOAT4X4")
        steel.append(b.many(one, cube, "_m", g["Joints"]))
    steel = b.paint(b.do("GeometryNodeRealizeInstances", {0: b.join(*steel)}), g["Joint Material"])
    return b.end(b.join(m, walls, steel), False)


def trimmed(b, c, a, z):
    """The piece of a line between two of its metres."""
    n = b.node("GeometryNodeTrimCurve", mode="LENGTH")
    b.put(n.inputs[0], c)
    for s in n.inputs:
        if s.enabled and s.type == "VALUE" and s.name == "Start":
            b.put(s, a)
        elif s.enabled and s.type == "VALUE" and s.name == "End":
            b.put(s, z)
    return n.outputs[0]


ARCH = 13  # points of a tunnel's ceiling, as ../tunnel.py has it


def tube(lining, lid, walk, front, lamp):
    """A tunnel round a piece of the road: a wall on each side with a raised walk at its foot, the lid or vault over them, and round each mouth a wall that holds the bank. A side can be open: then its wall is as high as the sill, and columns
    carry the lid. All heights count from the higher rim of the asphalt."""
    metre = lambda v, most, what="": (FLT, v, 0.0, most, what)
    nt, b = group("Tile_Tunnel_Round_The_Road", [("Geometry", GEO), ("Spline", OBJ, None, None, None, "The road's line"), ("From", *metre(0.0, None, "Metres along the line")), ("To", *metre(20.0, None)),
        ("Room Left", *metre(1.0, 30.0, "From the asphalt to the wall, m")), ("Room Right", *metre(1.0, 30.0)), ("Walk Height", *metre(0.15, 2.0)), ("Wall Height", *metre(5.0, 30.0, "Where the ceiling begins, m")),
        ("Rise", *metre(0.0, 30.0, "So much higher its middle is: 0 is a flat lid, half the width is a round vault")), ("Thickness", *metre(0.8, 5.0)), ("Open Left", BOO, False), ("Open Right", BOO, False), ("Sill", *metre(0.9, 5.0, "How high the wall of an open side is, m")),
        ("Column Every", FLT, 5.0, 1.0, 50.0), ("Lamp Every", *metre(0.0, 100.0, "0: no lamps")), ("Skew Begin", FLT, 0.0, -2.0, 2.0, "How much further along the mouth is on its right side, a metre of width"), ("Skew End", FLT, 0.0, -2.0, 2.0),
        ("Front Begin", *metre(6.0, 60.0, "How high the wall round the mouth is, m; 0: none, the tunnel goes on")), ("Front End", *metre(6.0, 60.0)), ("Wing Begin", *metre(1.0, 30.0, "How far it goes on to both sides, m")), ("Wing End", *metre(1.0, 30.0)),
        ("Wall Material", MAT, lining), ("Lid Material", MAT, lid), ("Walk Material", MAT, walk), ("Front Material", MAT, front), ("Lamp Material", MAT, lamp)])
    g = b.gi
    raw = b.thing(g["Spline"])
    raw = b.keep(raw, "_l", b.do("GeometryNodeSplineParameter", {}, "Length"))
    t = b.vmath("NORMALIZE", b.do("GeometryNodeInputTangent", {}))

    def framed(line):
        """The line with all that its sections ask for: the way to the right, level and as far along as the mouth is askew, and the height of the higher rim."""
        right, _ = frame(b, b.attr_or("bank_deg", 0.0))
        flat, wl, wr = b.vmath("NORMALIZE", b.flat(right)), b.mul(b.attr("width_left"), -1.0), b.attr("width_right")
        fall = b.div(b.z(right), b.hi(b.vmath("LENGTH", b.flat(right)), 0.1))
        skew = b.ramp(b.attr("_l"), g["From"], g["To"], g["Skew Begin"], g["Skew End"])
        ahead = b.vmath("SCALE", t, scale=b.div(skew, b.hi(b.vmath("LENGTH", b.flat(t)), 0.1)))
        for n, v, kind in (("_o", b.pos(), "FLOAT_VECTOR"), ("_r", b.vmath("ADD", flat, ahead), "FLOAT_VECTOR"), ("_t", t, "FLOAT_VECTOR"), ("_wL", wl, "FLOAT"), ("_wR", wr, "FLOAT"), ("_f", fall, "FLOAT"), ("_up", b.hi(b.mul(wl, fall), b.mul(wr, fall)), "FLOAT"), ("_e", edge_fall(b), "FLOAT")):
            line = b.keep(line, n, v, kind)
        return b.do("GeometryNodeSetCurveNormal", {"Curve": line, "Mode": "Z Up"})

    line = trimmed(b, raw, g["From"], g["To"])
    c = framed(b.do("GeometryNodeResampleCurve", {"Curve": line, "Mode": "Length", "Length": 2.0}))
    wl, wr, up, fall = b.attr("_wL"), b.attr("_wR"), b.attr("_up"), b.attr("_f")
    left, right = b.sub(wl, g["Room Left"]), b.add(wr, g["Room Right"])
    middle, half = b.mul(b.add(left, right), 0.5), b.mul(b.sub(right, left), 0.5)
    place = lambda x, y: b.vmath("ADD", b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("SCALE", b.attr("_r", "FLOAT_VECTOR"), scale=x)), b.combine_xyz(0.0, 0.0, y))
    ring = lambda line, n: b.do("GeometryNodeCurveToMesh", {"Curve": line, "Profile Curve": b.closed(b.line(n, "_k")), "Fill Caps": True})
    k = b.attr("_k")
    wall, thick, arched = g["Wall Height"], g["Thickness"], b.gt(g["Rise"], 0.01)
    shoulder = b.add(wall, b.switch(arched, thick, 0.0))  # the outer corner of a flat lid
    parts = []
    # The walls with the walk at their foot, seen in the road's direction and round to the right: outer foot, outer top, inner top, the walk, the asphalt's rim.
    for side, rim, inner, sign, open_ in ("Left", wl, left, -1.0, g["Open Left"]), ("Right", wr, right, 1.0, g["Open Right"]):
        outer = b.add(inner, b.mul(thick, sign))
        high, out_high = b.switch(open_, wall, g["Sill"]), b.switch(open_, shoulder, g["Sill"])
        edge = b.add(b.mul(rim, fall), b.attr("_e"))
        x, y = [outer, outer, inner, inner, rim, rim], [b.add(up, -0.8), b.add(up, out_high), b.add(up, high), b.add(edge, g["Walk Height"]), b.add(edge, g["Walk Height"]), b.add(edge, -0.12)]
        if sign > 0:
            x, y = x[::-1], y[::-1]
        m = b.move(ring(c, 6), place(b.choose(k, *x), b.choose(k, *y)))
        m = b.paint(m, g["Wall Material"])
        flat = b.gt(b.z(b.do("GeometryNodeInputNormal", {})), 0.7)
        parts.append(b.paint(m, g["Walk Material"], b.both(flat, b.lt(b.z(b.pos()), b.add(b.z(b.attr("_o", "FLOAT_VECTOR")), 2.2)))))
        # The columns of an open side.
        q = b.do("GeometryNodeCurveToPoints", {"Curve": framed(b.do("GeometryNodeResampleCurve", {"Curve": line, "Mode": "Length", "Length": g["Column Every"]}))}, mode="EVALUATED")
        tall = b.sub(wall, g["Sill"])
        q = b.keep(q, "_m", b.matrix(b.vmath("SCALE", b.vmath("NORMALIZE", b.flat(b.attr("_r", "FLOAT_VECTOR"))), scale=b.mul(thick, 0.8)), b.vmath("SCALE", b.vmath("NORMALIZE", b.flat(b.attr("_t", "FLOAT_VECTOR"))), scale=0.5), b.combine_xyz(0.0, 0.0, b.add(tall, 0.04)),
                                     place(b.mul(b.add(inner, outer), 0.5), b.add(up, b.mul(b.add(wall, g["Sill"]), 0.5)))), "FLOAT4X4")
        parts.append(b.paint(b.do("GeometryNodeRealizeInstances", {0: b.many(q, b.do("GeometryNodeMeshCube", {}), "_m", open_)}), g["Lid Material"]))
    # The lid: its upper side from left to right, its lower side back.
    def arc(back, r_side, r_up, foot):
        a = b.mul(b.div(b.sub(k, ARCH) if back else b.sub(ARCH - 1.0, k), ARCH - 1.0), math.pi)
        return b.add(middle, b.mul(b.math("COSINE", a), r_side)), b.add(b.add(up, foot), b.mul(b.math("SINE", a), r_up))
    over, under, low = arc(False, b.add(half, thick), b.switch(arched, 0.0, b.add(g["Rise"], thick)), shoulder), arc(True, half, g["Rise"], wall), b.gt(k, ARCH - 0.5)
    m = b.move(ring(c, 2 * ARCH), place(b.switch(low, over[0], under[0]), b.switch(low, over[1], under[1])))
    parts.append(b.paint(m, g["Lid Material"]))
    # The wall round each mouth: outside from the left foot up and down to the right foot, inside back along the opening.
    for end, near_, far_ in ("Begin", b.add(g["From"], -0.12), b.add(g["From"], 0.5)), ("End", b.add(g["To"], -0.5), b.add(g["To"], 0.12)):
        f = framed(b.do("GeometryNodeResampleCurve", {"Curve": trimmed(b, raw, near_, far_), "Mode": "Count", "Count": 2}))
        a = b.mul(b.div(b.sub(k, 5.0), ARCH - 1.0), math.pi)
        inner = b.add(middle, b.mul(b.math("COSINE", a), half)), b.add(b.add(up, wall), b.mul(b.math("SINE", a), g["Rise"]))
        l, r, foot = b.sub(left, g["Wing " + end]), b.add(right, g["Wing " + end]), b.add(up, -1.0)
        top = b.add(up, g["Front " + end])
        n = b.lo(k, 4.0)
        x = b.switch(b.gt(k, 4.5), b.choose(n, l, l, r, r, right), b.switch(b.gt(k, 4.5 + ARCH), inner[0], left))
        y = b.switch(b.gt(k, 4.5), b.choose(n, foot, top, top, foot, foot), b.switch(b.gt(k, 4.5 + ARCH), inner[1], foot))
        m = b.paint(b.move(ring(f, ARCH + 6), place(x, y)), g["Front Material"])
        parts.append(b.only(m, b.gt(g["Front " + end], 0.01)))
    # The lamps, over the middle of the road.
    q = b.do("GeometryNodeCurveToPoints", {"Curve": framed(b.do("GeometryNodeResampleCurve", {"Curve": line, "Mode": "Length", "Length": b.hi(g["Lamp Every"], 2.0)}))}, mode="EVALUATED")
    q = b.keep(q, "_m", b.matrix(b.vmath("SCALE", b.vmath("NORMALIZE", b.flat(b.attr("_r", "FLOAT_VECTOR"))), scale=0.28), b.vmath("SCALE", b.attr("_t", "FLOAT_VECTOR"), scale=1.5), (0.0, 0.0, 0.12), place(middle, b.add(up, b.add(b.add(wall, g["Rise"]), -0.08)))), "FLOAT4X4")
    parts.append(b.paint(b.do("GeometryNodeRealizeInstances", {0: b.many(q, b.do("GeometryNodeMeshCube", {}), "_m", b.gt(g["Lamp Every"], 0.01))}), g["Lamp Material"]))
    return b.end(b.join(*parts), False)


def under_roofs(wall, roof):
    """Houses as they were measured: the mesh holds their roofs; from every open edge of one a wall goes down to `foot`."""
    nt, b = group("Tile_Houses_Under_Their_Roofs", [("Geometry", GEO, None, None, None, "Roofs, with the attributes foot, wall and roof"), ("Wall Material", MAT, wall), ("Roof Material", MAT, roof), ("Eaves", FLT, 0.12, 0.0, 1.0, "Thickness of the roof's edge, m")])
    g = b.gi
    m = b.paint(g["Geometry"], g["Roof Material"])
    m = b.keep(m, "skin", b.attr("roof", "FLOAT_COLOR"), "FLOAT_COLOR", "CORNER")
    rim = b.eq(b.do("GeometryNodeInputMeshEdgeNeighbors", {}), 1)
    o = b.do("GeometryNodeExtrudeMesh", {0: m, "Selection": rim, "Offset Scale": 0.0}, None, mode="EDGES")
    out, top, side = o[0], o[1], o[2]
    p = b.pos()
    out = b.keep(out, "_side", side, "BOOLEAN", "FACE")
    out = b.move(out, b.flat(p, b.attr("foot")), top)
    out = b.paint(out, g["Wall Material"], b.attr("_side", "BOOLEAN"))
    out = b.keep(out, "skin", b.switch(b.attr("_side", "BOOLEAN"), b.attr("roof", "FLOAT_COLOR"), b.attr("wall", "FLOAT_COLOR"), "RGBA"), "FLOAT_COLOR", "CORNER")
    return b.end(out, False)


def panels(plain, glass):
    """Windows, shutters, doors and gates: flat boards in front of a wall, one for each point. Move a point and its board goes with it."""
    nt, b = group("Tile_Panels_On_Walls", [("Geometry", GEO, None, None, None, "Points on the walls with the attributes turn (where it looks, radians from the north), wide, high, out (m in front of the wall), skin (colour) and glass (1: a pane)"),
                                           ("Material", MAT, plain), ("Glass Material", MAT, glass)])
    g, p = b.gi, b.pos()
    s, c = b.math("SINE", b.attr("turn")), b.math("COSINE", b.attr("turn"))
    ahead = b.combine_xyz(s, c, 0.0)
    # The grid lies flat and looks up: its x goes along the wall, its y up the wall, its z out of it.
    m = b.matrix(b.vmath("SCALE", b.combine_xyz(b.mul(c, -1.0), s, 0.0), scale=b.attr("wide")), b.combine_xyz(0.0, 0.0, b.attr("high")), ahead, b.vmath("ADD", p, b.vmath("SCALE", ahead, scale=b.attr("out"))))
    q = b.keep(g["Geometry"], "_m", m, "FLOAT4X4")
    out = b.do("GeometryNodeRealizeInstances", {0: b.many(q, b.do("GeometryNodeMeshGrid", {"Size X": 1.0, "Size Y": 1.0, "Vertices X": 2, "Vertices Y": 2}), "_m")})
    out = b.keep(out, "skin", b.attr("skin", "FLOAT_COLOR"), "FLOAT_COLOR", "CORNER")
    out = b.paint(b.paint(out, g["Material"]), g["Glass Material"], b.gt(b.attr("glass"), 0.5))
    return b.end(out, False)


def pillars(concrete):
    """What carries a bridge: a point each, under the deck, for every column, wall and beam; each goes down into the ground, or to the height it is given."""
    nt, b = group("Tile_Pillars", [("Geometry", GEO, None, None, None, "Points at the tops with the attributes turn (radians from the north), wide (across that), thick, round (0 or 1) and low (the height of its foot; far below: the ground)"),
                                   ("Ground", OBJ), ("Material", MAT, concrete)])
    g, p = b.gi, b.pos()
    foot = b.switch(b.lt(b.attr("low"), -9000.0), b.attr("low"), b.sub(b.on_ground(b.thing(g["Ground"]), p), 0.8))
    tall = b.sub(b.z(p), foot)
    s, c = b.math("SINE", b.attr("turn")), b.math("COSINE", b.attr("turn"))
    m = b.matrix(b.vmath("SCALE", b.combine_xyz(c, b.mul(s, -1.0), 0.0), scale=b.attr("wide")), b.vmath("SCALE", b.combine_xyz(s, c, 0.0), scale=b.attr("thick")), b.combine_xyz(0.0, 0.0, tall), b.flat(p, b.add(foot, b.mul(tall, 0.5))))
    q = b.keep(g["Geometry"], "_m", m, "FLOAT4X4")
    round_ = b.gt(b.attr("round"), 0.5)
    parts = [b.many(q, b.do("GeometryNodeMeshCube", {}), "_m", b.no(round_)), b.many(q, b.do("GeometryNodeMeshCylinder", {"Vertices": 20, "Radius": 0.5, "Depth": 1.0}), "_m", round_)]
    return b.end(b.do("GeometryNodeSetShadeSmooth", {0: b.paint(b.do("GeometryNodeRealizeInstances", {0: b.join(*parts)}), g["Material"]), "Selection": b.both(b.lt(b.math("ABSOLUTE", b.z(b.do("GeometryNodeInputNormal", {}))), 0.5), b.gt(b.attr("round"), 0.5)), "Shade Smooth": True}))
