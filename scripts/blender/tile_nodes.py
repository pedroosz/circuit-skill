"""Geometry Nodes that a piece of a long road needs beside those in nodes.py: its paint stroke by stroke, its bridges, houses under their measured roofs."""
from graph import FLT, GEO, MANY, MAT, OBJ, UP, group
from nodes import frame


def on_the_ground():
    """The road without its bridges: what the land follows, and what streets under a bridge do not end at."""
    nt, b = group("Tile_Road_On_The_Ground", [("Geometry", GEO), ("Road Surface", OBJ)])
    return b.end(b.only(b.thing(b.gi["Road Surface"]), b.lt(b.attr("bridge"), 0.01)))


def free_ground():
    """Under a bridge the land keeps the height that was measured there: it belongs to what goes below. Where the bridge ends the bank comes up to the road: under the road's surface it stays deeper than that."""
    nt, b = group("Tile_Ground_Under_Bridges", [("Geometry", GEO), ("Roads", MANY), ("Deeper", FLT, 0.35, 0.0, 3.0, "Under the asphalt near a bridge the land stays so much below it at least, m")])
    g, p = b.gi["Geometry"], b.pos()
    r = b.do("GeometryNodeRealizeInstances", {0: b.do("GeometryNodeCollectionInfo", {"Collection": b.gi["Roads"]}, transform_space="RELATIVE")})
    r = b.keep(r, "_z", b.z(b.pos()))
    r = b.move(r, b.flat(b.pos()))
    top = b.do("GeometryNodeSampleNearestSurface", {0: r, "Value": b.attr("_z"), "Sample Position": b.flat(p)}, data_type="FLOAT")
    z = b.switch(b.gt(b.attr("free"), 0.5), b.z(p), b.attr("own_z"))
    z = b.switch(b.gt(b.attr("under"), 0.5), z, b.lo(z, b.sub(top, b.gi["Deeper"])))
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
    return b.end(b.paint(b.move(g["Geometry"], b.flat(p, b.add(b.on_ground(b.thing(g["Ground"]), p), g["Lift"]))), g["Material"]), True)


def deck(concrete):
    """A bridge under a piece of the road: slab, a raised cap on each side, and a wall at both ends that goes into the ground. It follows the road's line."""
    nt, b = group("Tile_Bridge_Under_The_Road", [("Geometry", GEO), ("Spline", OBJ, None, None, None, "The road's line"), ("From", FLT, 0.0, 0.0, None, "Metres along the line"), ("To", FLT, 20.0, 0.0),
                                                 ("Cap Left", FLT, 1.0, 0.1, 10.0, "So far beyond the asphalt, m"), ("Cap Right", FLT, 1.0, 0.1, 10.0), ("Cap Height", FLT, 0.12, 0.0, 0.5), ("Thickness", FLT, 1.2, 0.2, 6.0),
                                                 ("End Walls", FLT, 9.0, 0.0, 60.0, "How far they go down, m"), ("Material", MAT, concrete)])
    g = b.gi
    c = trimmed(b, b.thing(g["Spline"]), g["From"], g["To"])
    c = b.do("GeometryNodeResampleCurve", {"Curve": c, "Mode": "Length", "Length": 2.0})
    right, up = frame(b, b.attr_or("bank_deg", 0.0))
    for n, v in ("_o", b.pos()), ("_r", right), ("_u", up):
        c = b.keep(c, n, v, "FLOAT_VECTOR")
    c = b.keep(b.keep(c, "_wL", b.mul(b.attr("width_left"), -1.0)), "_wR", b.attr("width_right"))
    c = b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"})
    m = b.do("GeometryNodeCurveToMesh", {"Curve": c, "Profile Curve": b.closed(b.line(12, "_k")), "Fill Caps": True})
    wl, wr, high, deep = b.attr("_wL"), b.attr("_wR"), g["Cap Height"], b.mul(g["Thickness"], -1.0)
    l0, r0 = b.sub(wl, g["Cap Left"]), b.add(wr, g["Cap Right"])
    # Round the section: the left cap, under the asphalt, the right cap, its edge beam, the slab's belly.
    lat = [l0, b.add(wl, -0.02), wl, wr, b.add(wr, 0.02), r0, r0, b.sub(r0, 0.35), b.sub(wr, 0.5), b.add(wl, 0.5), b.add(l0, 0.35), l0]
    tall = [high, high, -0.06, -0.06, high, high, -0.5, -0.5, deep, deep, -0.5, -0.5]
    k = b.attr("_k")
    place = lambda x, y: b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("ADD", b.vmath("SCALE", b.attr("_r", "FLOAT_VECTOR"), scale=x), b.vmath("SCALE", b.attr("_u", "FLOAT_VECTOR"), scale=y)))
    m = b.move(m, place(b.choose(k, *lat), b.choose(k, *tall)))
    # The end walls: a block across under each end, out to the slab's rims.
    ends = b.only(b.do("GeometryNodeCurveToPoints", {"Curve": c}, mode="EVALUATED"), b.any(b.eq(b.index(), 0), b.eq(b.index(), b.sub(b.do("GeometryNodeAttributeDomainSize", {0: c}, "Point Count", component="CURVE"), 1))), "POINT")
    wide = b.sub(b.sub(r0, l0), 0.7)
    middle = b.mul(b.add(l0, r0), 0.5)
    r = b.attr("_r", "FLOAT_VECTOR")
    flat = b.vmath("NORMALIZE", b.flat(r))
    ahead = b.vmath("CROSS_PRODUCT", UP, flat)
    at = b.vmath("ADD", place(middle, -0.45), b.combine_xyz(0.0, 0.0, b.mul(g["End Walls"], -0.5)))
    ends = b.keep(ends, "_m", b.matrix(b.vmath("SCALE", r, scale=wide), b.vmath("SCALE", ahead, scale=1.0), b.combine_xyz(0.0, 0.0, g["End Walls"]), at), "FLOAT4X4")
    walls = b.do("GeometryNodeRealizeInstances", {0: b.many(ends, b.do("GeometryNodeMeshCube", {}), "_m")})
    return b.end(b.paint(b.join(m, walls), g["Material"]), False)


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
    """Walls that carry a bridge over the road: a point each, under the deck; each goes down into the ground."""
    nt, b = group("Tile_Pillars", [("Geometry", GEO, None, None, None, "Points under the deck with the attributes turn (radians from the north, along the bridge) and wide"), ("Ground", OBJ), ("Thickness", FLT, 0.9, 0.1, 5.0), ("Material", MAT, concrete)])
    g, p = b.gi, b.pos()
    foot = b.sub(b.on_ground(b.thing(g["Ground"]), p), 0.8)
    tall = b.sub(b.z(p), foot)
    s, c = b.math("SINE", b.attr("turn")), b.math("COSINE", b.attr("turn"))
    m = b.matrix(b.vmath("SCALE", b.combine_xyz(c, b.mul(s, -1.0), 0.0), scale=b.attr("wide")), b.vmath("SCALE", b.combine_xyz(s, c, 0.0), scale=g["Thickness"]), b.combine_xyz(0.0, 0.0, tall), b.flat(p, b.add(foot, b.mul(tall, 0.5))))
    q = b.keep(g["Geometry"], "_m", m, "FLOAT4X4")
    return b.end(b.paint(b.do("GeometryNodeRealizeInstances", {0: b.many(q, b.do("GeometryNodeMeshCube", {}), "_m")}), g["Material"]), False)
