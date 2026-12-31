"""The Geometry Nodes of a circuit: road, land, areas, walls, plants, streets, marks and buildings. Every group stands alone in the file."""
from graph import BOO, COL, FLT, GEO, INT, MANY, MAT, OBJ, UP, group


# ---------- the road and its line
def frame(b, bank):
    """Right and up of a road at every point of its curve; `bank` in degrees lifts the right edge. Steep hills do not twist it."""
    way = b.do("GeometryNodeInputTangent", {})
    flat = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", b.vmath("NORMALIZE", b.flat(way)), UP))
    up = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", flat, way))
    turn = b.math("RADIANS", bank); cs, sn = b.math("COSINE", turn), b.math("SINE", turn)
    return (b.vmath("ADD", b.vmath("SCALE", flat, scale=cs), b.vmath("SCALE", up, scale=sn)),
            b.vmath("SUBTRACT", b.vmath("SCALE", up, scale=cs), b.vmath("SCALE", flat, scale=sn)))

def road(m):
    """`m`: gives a material by its name. 17 points across: verge, kerb, line, asphalt, middle, and back again."""
    nt, b = group("Circuit_Road", [("Geometry", GEO), ("Spline", OBJ, None, None, None, "The middle line, a curve with the attributes width_left, width_right, bank_deg, crown, kerb_left, kerb_right, verge_left, verge_right, verge_lift_left, verge_lift_right"),
        ("Segment Length", FLT, 2.0, 0.75, 12.0), ("Smooth Height", INT, 0, 0, 24, "Rounds of smoothing"), ("Smooth Bank", INT, 1, 0, 24),
        ("Kerb Width", FLT, 1.0, 0.4, 2.5), ("Kerb Height", FLT, 0.045, 0.02, 0.10), ("Kerb Ramp Smooth", INT, 2, 0, 8), ("Edge White Lines", BOO, True),
        ("Road Material", MAT, m("road")), ("Line Material", MAT, m("road_line")), ("Kerb Material", MAT, m("kerb")), ("Kerb 3-Col Material", MAT, m("kerb_three")),
        ("Kerb White Material", MAT, m("kerb_white")), ("Verge Material", MAT, m("grass"))])
    g, between = b.gi, lambda v, lo, hi: b.both(b.compare("GREATER_EQUAL", v, lo), b.lt(v, hi))
    c = b.thing(g["Spline"])
    # A kind is no number to go smoothly over from one point to the next: each is a yes or no of its own.
    for side, name in ("L", "left"), ("R", "right"):
        kind = b.attr_or(f"kerb_{name}_style", 0, "INT")
        c = b.keep(b.keep(c, "_three" + side, b.eq(kind, 1), "BOOLEAN"), "_white" + side, b.eq(kind, 2), "BOOLEAN")
    c = b.do("GeometryNodeResampleCurve", {"Curve": c, "Mode": "Length", "Length": g["Segment Length"]})
    p = b.pos(); c = b.move(c, b.flat(p, b.blur(b.z(p), g["Smooth Height"])))
    bank = b.lo(b.hi(b.blur(b.attr_or("bank_deg", 0.0), g["Smooth Bank"]), -35.0), 35.0)
    right, up = frame(b, bank)
    for name, v, kind in [("_o", b.pos(), "FLOAT_VECTOR"), ("_r", right, "FLOAT_VECTOR"), ("_u", up, "FLOAT_VECTOR"), ("_s", b.do("GeometryNodeSplineParameter", {}, "Length"), "FLOAT"),
                          ("_bank", bank, "FLOAT"), ("_crown", b.lo(b.hi(b.attr_or("crown", 0.015), 0.0), 0.05), "FLOAT")]:
        c = b.keep(c, name, v, kind)
    for side, name in ("L", "left"), ("R", "right"):
        c = b.keep(c, "_w" + side, b.hi(b.attr_or("width_" + name, 5.5), 2.0))
        c = b.keep(c, "_road_kerb" + side, b.lo(b.hi(b.blur(b.attr_or("kerb_" + name, 0.0), g["Kerb Ramp Smooth"]), 0.0), 1.0))
        c = b.keep(c, "_v" + side, b.hi(b.attr_or("verge_" + name, 2.5), 0.25))
        c = b.keep(c, "_f" + side, b.attr_or("verge_lift_" + name, 0.0))  # so much higher its outer edge lies than the road's plane
    mesh = b.sweep(b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"}), b.line(17, "_road_col"))
    # Across: metres to the right of the middle. Up: the crown falls from the middle to both edges, less of it the more the road is banked.
    wide = g["Kerb Width"]; col = b.attr("_road_col"); wl, wr = b.attr("_wL"), b.attr("_wR"); across = {}
    for w, v, sign, k in (wl, b.attr("_vL"), -1.0, lambda i: 8 - i), (wr, b.attr("_vR"), 1.0, lambda i: 8 + i):
        for i, x in enumerate((b.mul(w, 0.5), b.sub(w, 0.27), b.sub(w, 0.12), w, b.add(w, b.mul(wide, 0.2)), b.add(w, b.mul(wide, 0.8)), b.add(w, wide), b.add(b.add(w, wide), v)), 1):
            across[k(i)] = b.mul(x, sign)
    across[8] = 0.0
    lat = b.choose(col, *(across[i] for i in range(17)))
    fall = b.mul(b.mul(b.mul(b.attr("_crown"), b.ramp(b.math("ABSOLUTE", b.attr("_bank")), 0.0, 1.5, 1.0, 0.0)), b.mul(b.add(wl, wr), 0.5)), -1.0)
    half, line = b.mul(fall, 0.25), b.mul(fall, 0.92)
    kerb = {side: b.mul(g["Kerb Height"], b.attr("_road_kerb" + side)) for side in "LR"}
    (lo, li), (ro, ri) = ((b.add(fall, h), b.add(fall, b.mul(h, 0.82))) for h in kerb.values())
    high = b.choose(col, b.add(fall, b.attr("_fL")), fall, lo, li, fall, line, line, half, 0.0, half, line, line, fall, ri, ro, fall, b.add(fall, b.attr("_fR")))
    mesh = b.move(mesh, b.vmath("ADD", b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("SCALE", b.attr("_r", "FLOAT_VECTOR"), scale=lat)), b.vmath("SCALE", b.attr("_u", "FLOAT_VECTOR"), scale=high)))
    mesh = b.keep(mesh, "UVMap", b.combine_xyz(lat, b.attr("_s"), 0.0), "FLOAT2", "CORNER")
    mesh = b.paint(b.paint(mesh, g["Verge Material"]), g["Road Material"], between(col, 4.0, 12.0))
    mesh = b.paint(mesh, g["Line Material"], b.both(b.any(between(col, 5.0, 6.0), between(col, 10.0, 11.0)), g["Edge White Lines"]))
    for side, lo, hi in ("L", 1.0, 4.0), ("R", 12.0, 15.0):
        there = b.both(between(col, lo, hi), b.gt(b.attr("_road_kerb" + side), 0.25))
        mesh = b.paint(mesh, g["Kerb Material"], there)
        mesh = b.paint(mesh, g["Kerb 3-Col Material"], b.both(there, b.attr("_three" + side, "BOOLEAN")))
        mesh = b.paint(mesh, g["Kerb White Material"], b.both(there, b.attr("_white" + side, "BOOLEAN")))
    return b.end(mesh, True)

def lap():
    """The lap as one closed line of edges, for whoever wants to export it."""
    nt, b = group("Circuit_Lap_Line", [("Geometry", GEO), ("Spline", OBJ), ("Lap Point Step", FLT, 10.0, 2.0, 25.0), ("Smooth Height", INT, 0, 0, 24), ("Lift Z", FLT, 0.05, 0.0, 1.0)])
    g = b.gi; c = b.do("GeometryNodeResampleCurve", {"Curve": b.thing(g["Spline"]), "Mode": "Length", "Length": g["Lap Point Step"]})
    p = b.pos()
    return b.end(b.sweep(b.move(c, b.flat(p, b.add(b.blur(b.z(p), g["Smooth Height"]), g["Lift Z"])))))


# ---------- the land and the helpers seen by nobody
def land():
    nt, b = group("Circuit_Land_To_The_Road", [("Geometry", GEO), ("Road Surfaces", MANY, None, None, None, "Collection with the roads"),
        ("Hold Margin", FLT, 1.0, 0.0, 15.0, "So far beside the road the land has the road's height, m"), ("Blend Distance", FLT, 8.0, 1.0, 120.0, "Over this it goes back to its own at most, m"),
        ("Blend For A Metre", FLT, 15.0, 0.0, 120.0, "So many metres of that for every metre between the height of the road's rim and the land's own there: where both agree the land stays as it is, m"),
        ("Depress Under Road", FLT, 0.004, 0.0, 2.0, "It lies a little lower where the verge ends, m: more would be a step"),
        ("Deeper Under The Asphalt", FLT, 0.3, 0.0, 2.0, "And so much more under the asphalt itself: no corner of its squares comes through a steep road, m. The verge between keeps a trench away from the rim")])
    g = b.gi; c = b.do("GeometryNodeCollectionInfo", {"Collection": g["Road Surfaces"]}, transform_space="RELATIVE")
    r = b.do("GeometryNodeRealizeInstances", {0: c})
    r = b.keep(b.keep(r, "_z", b.z(b.pos())), "_in", b.lo(b.attr("_road_col"), b.sub(16.0, b.attr("_road_col")))); r = b.move(r, b.flat(b.pos()))
    # Only what is near the middle of a road asks for its nearest piece of road: that takes half the time of an edit.
    middle = b.only(r, b.lt(b.math("ABSOLUTE", b.sub(b.attr("_road_col"), 8.0)), 0.1), "POINT")
    p = b.pos(); here = b.flat(p)
    close = b.lt(b.near(middle, here, "POINTS")[1], b.add(b.add(g["Hold Margin"], g["Blend Distance"]), 30.0))
    rim, far = b.near(r, here, "FACES")
    # How far the two are apart is asked at the rim and not here, where the land may be a bank.
    bed = b.only(b.keep(g["Geometry"], "_z", b.z(p)), close, "POINT"); bed = b.move(bed, b.flat(b.pos()))
    at_rim = lambda of: b.do("GeometryNodeSampleNearestSurface", {0: of, "Value": b.attr("_z"), "Sample Position": rim}, data_type="FLOAT")
    apart = b.math("ABSOLUTE", b.sub(at_rim(r), at_rim(bed)))
    reach = b.add(g["Hold Margin"], b.lo(b.hi(b.mul(apart, g["Blend For A Metre"]), 1.0), g["Blend Distance"]))
    z = b.do("GeometryNodeSampleNearestSurface", {0: r, "Value": b.attr("_z"), "Sample Position": here}, data_type="FLOAT")
    own = b.ramp(far, g["Hold Margin"], reach, 0.0, 1.0, "SMOOTHSTEP")
    z = b.add(b.mul(z, b.sub(1.0, own)), b.mul(b.z(p), own))
    z = b.sub(z, b.mul(b.ramp(far, 0.0, 2.5, 1.0, 0.0, "SMOOTHSTEP"), g["Depress Under Road"]))
    inside = b.do("GeometryNodeSampleNearestSurface", {0: r, "Value": b.attr("_in"), "Sample Position": here}, data_type="FLOAT")
    z = b.sub(z, b.switch(b.lt(far, 0.001), 0.0, b.mul(b.add(b.ramp(inside, 1.0, 2.0, 0.0, 0.3), b.ramp(inside, 3.9, 5.0, 0.0, 0.7)), g["Deeper Under The Asphalt"])))
    return b.end(b.move(g["Geometry"], b.flat(p, z), close))

def asphalt():
    """Asphalt and kerbs of the road, pressed flat: where areas may not lie."""
    nt, b = group("Circuit_Road_Pressed_Flat", [("Geometry", GEO), ("Road Surface", OBJ), ("Only The Edges", BOO, False)])
    g = b.thing(b.gi["Road Surface"])
    col = b.attr("_road_col")
    between = lambda lo, hi: b.both(b.gt(col, lo), b.lt(col, hi))
    has = lambda side: b.gt(b.attr("_road_kerb" + side), 0.25)       # where the road paints one
    g = b.only(g, b.any(between(4.0, 12.0), b.any(b.both(between(1.0, 4.0), has("L")), b.both(between(12.0, 15.0), has("R")))))
    g = b.move(g, b.flat(b.pos()))
    on_rim = b.eq(b.do("GeometryNodeInputMeshEdgeNeighbors", {}), 1)
    rim = b.do("GeometryNodeDeleteGeometry", {0: g, "Selection": b.no(on_rim)}, domain="EDGE", mode="EDGE_FACE")
    rim = b.do("GeometryNodeDeleteGeometry", {0: rim, "Selection": b.eq(b.do("GeometryNodeInputMeshVertexNeighbors", {}), 0)}, domain="POINT", mode="ALL")
    return b.end(b.switch(b.gi["Only The Edges"], g, rim, "GEOMETRY"))

def together():
    """Land and road as one ground, for everything that has to stand on it. Or, without the land, areas on which others lie: the land is large, and every copy of it costs memory."""
    nt, b = group("Circuit_Ground_Together", [("Geometry", GEO), ("Terrain", OBJ), ("Road Surfaces", MANY)])
    c = b.do("GeometryNodeCollectionInfo", {"Collection": b.gi["Road Surfaces"]}, transform_space="RELATIVE")
    return b.end(b.join(b.thing(b.gi["Terrain"]), b.do("GeometryNodeRealizeInstances", {0: c})))


def misses(b, bed, sheets):
    """For every corner of every square: how far the ground comes through near it, at most: on the edge that begins there, at the middle, and in between."""
    i = b.index()
    after = b.do("GeometryNodeVertexOfCorner", {"Corner Index": b.do("GeometryNodeOffsetCornerInFace", {"Corner Index": i, "Offset": 1})})
    here, after = b.pos(), b.at_index(b.pos(), after)
    middle = b.at_index(b.pos(), b.do("GeometryNodeFaceOfCorner", {"Corner Index": i}), domain="FACE")
    worst = None
    for x, y, z in ((0.5, 0.5, 0), (0.75, 0.25, 0), (0.25, 0.75, 0), (0, 0, 1), (0.5, 0, 0.5), (0.25, 0.25, 0.5)):
        p = b.vmath("ADD", b.vmath("ADD", b.vmath("SCALE", here, scale=x), b.vmath("SCALE", after, scale=y)), b.vmath("SCALE", middle, scale=z))
        v = b.sub(b.on_ground(bed, p, sheets), b.z(p))
        worst = v if worst is None else b.hi(worst, v)
    return worst


# ---------- areas
def zone(gravel):
    nt, b = group("Circuit_Area", [
        ("Geometry", GEO), ("Outline Spline", OBJ, None, None, None, "Closed CURVES outline of the area"),
        ("Terrain", OBJ, None, None, None, "Ground to lie on"), ("Sheets Below", OBJ, None, None, None, "Other areas that lie on that ground and under this one"), ("Smooth Outline", BOO, False),
        ("Edge Step", FLT, 3.0, 0.75, 15.0, ""),
        ("Subdivide Level", INT, 0, 0, 3), ("Preview Lift", FLT, 0.04, 0.0, 0.5), ("Surface Material", MAT, gravel),
        ("Cell", FLT, 1.0, 0.2, 20.0, "Size of its quads, m"),
        ("Road Pressed Flat", OBJ, None, None, None, "The area ends at this asphalt"), ("Road Edges", OBJ), ("Road Surface", OBJ),
        ("Highest Bump", FLT, 0.1, 0.0, 1.0, "So much it goes up at most where the ground would come through, m"),
        ("Take The Verge", FLT, 0.0, 0.0, 10.0, "Where the area reaches so far from the asphalt or nearer, it goes on to the asphalt, m")])
    g = b.gi
    raw = b.thing(g["Outline Spline"])
    c = b.switch(g["Smooth Outline"], b.poly(raw), b.do("GeometryNodeCurveSplineType", {"Curve": raw}, spline_type="CATMULL_ROM"), "GEOMETRY")
    c = b.closed(c); c = b.move(c, b.flat(b.pos()))
    # Corners sharper than 25 degrees stay corners.
    p = b.pos(); before, after = b.at_index(p, b.next_point(-1)), b.at_index(p, b.next_point(1))
    bend = b.vmath("DOT_PRODUCT", b.vmath("NORMALIZE", b.vmath("SUBTRACT", p, before)), b.vmath("NORMALIZE", b.vmath("SUBTRACT", after, p)))
    corners = b.only(b.do("GeometryNodeCurveToPoints", {"Curve": b.keep(c, "_bend", bend)}, mode="EVALUATED"), b.lt(b.attr("_bend"), 0.906), "POINT")
    rim, body = b.sweep(c), b.fill(c)
    box = b.do("GeometryNodeBoundBox", {0: body}, None)
    room = g["Take The Verge"]; ends = [b.separate_xyz(box[k])[:2] for k in ("Min", "Max")]
    # All areas have their corners on one and the same net of squares over the whole map, a larger square being twice or four times as wide: so two that lie on
    # each other bend alike, and neither comes through the other. A little beside whole metres, for right on an outline a point does not know its side.
    long = b.hi(*(b.add(b.sub(hi, lo), b.mul(room, 2.0)) for lo, hi in zip(*ends)))
    cell = b.mul(g["Cell"], b.math("POWER", 2.0, b.hi(b.math("CEIL", b.math("LOGARITHM", b.div(long, b.mul(g["Cell"], 1000.0)), 2.0)), 0.0)))
    first = [b.math("FLOOR", b.div(b.sub(v, b.add(room, 0.137)), cell)) for v in ends[0]]
    count = [b.sub(b.math("CEIL", b.div(b.add(v, room), cell)), a) for v, a in zip(ends[1], first)]
    grid = b.do("GeometryNodeMeshGrid", {"Size X": b.mul(count[0], cell), "Size Y": b.mul(count[1], cell), "Vertices X": b.add(count[0], 1.0), "Vertices Y": b.add(count[1], 1.0)})
    grid = b.move(grid, b.vmath("ADD", b.pos(), b.combine_xyz(*(b.add(b.mul(b.add(a, b.mul(k, 0.5)), cell), 0.137) for a, k in zip(first, count)))))
    road, edge = b.thing(g["Road Pressed Flat"]), b.thing(g["Road Edges"])
    inside, on_road = b.down(body, b.pos())[0], b.down(road, b.pos())[0]
    # On the verge it counts whether the area is there at the verge's outer end: then the whole verge is taken.
    p = b.pos(); pe, de = b.near(edge, p); out = b.vmath("ADD", pe, b.vmath("SCALE", b.vmath("NORMALIZE", b.vmath("SUBTRACT", p, pe)), scale=g["Take The Verge"]))
    inside = b.switch(b.lt(de, g["Take The Verge"]), inside, b.any(b.down(body, out)[0], inside), "BOOLEAN")
    m = b.only(grid, b.both(inside, b.no(on_road)))
    m = b.keep(m, "_rim", b.eq(b.do("GeometryNodeInputMeshEdgeNeighbors", {}), 1), "BOOLEAN", "EDGE")
    m = b.keep(m, "_rim_point", b.attr("_rim", "BOOLEAN"), "BOOLEAN", "POINT")
    here = b.attr("_rim_point", "BOOLEAN")
    # The rim goes to the outline, or to the edge of the asphalt where the outline reaches it; nothing of it stays on the asphalt.
    p = b.pos(); po, do = b.near(rim, p); pe, de = b.near(edge, p)
    ends_there = b.any(b.any(b.down(road, po)[0], b.lt(b.near(edge, po)[1], 0.25)), b.gt(do, b.mul(cell, 1.45)))
    out = b.vmath("ADD", pe, b.vmath("SCALE", b.vmath("NORMALIZE", b.vmath("SUBTRACT", p, pe)), scale=g["Take The Verge"]))
    taken = b.both(b.lt(de, g["Take The Verge"]), b.down(body, out)[0])
    m = b.move(m, b.switch(b.any(b.both(ends_there, b.lt(de, b.mul(cell, 1.45))), taken), po, pe, "VECTOR"), b.both(here, b.any(taken, b.lt(b.lo(do, de), b.mul(cell, 1.45)))))
    p = b.pos(); pe, de = b.near(edge, p)
    m = b.move(m, pe, b.both(b.both(here, b.down(road, p)[0]), b.lt(de, 1e5)))
    pc, dc = b.near(corners, b.pos(), "POINTS")
    m = b.move(m, pc, b.both(here, b.both(b.lt(dc, b.mul(cell, 0.6)), b.no(b.down(road, pc)[0]))))
    m = b.do("GeometryNodeMergeByDistance", {0: m, "Distance": 0.02})
    m = b.do("GeometryNodeFlipFaces", {0: m, "Selection": b.lt(b.z(b.do("GeometryNodeInputNormal", {})), 0.0)})
    m = b.do("GeometryNodeSubdivideMesh", {"Mesh": m, "Level": g["Subdivide Level"]})
    # Along the road for the one ground that has a pattern there: kerbs.
    near = b.do("GeometryNodeSampleNearestSurface", {0: b.thing(g["Road Surface"]), "Value": b.attr("UVMap", "FLOAT_VECTOR"), "Sample Position": b.pos()}, data_type="FLOAT_VECTOR")
    m = b.keep(m, "UVMap", b.combine_xyz(b.near(edge, b.flat(b.pos()))[1], b.separate_xyz(near)[1], 0.0), "FLOAT2", "CORNER")
    # It lies on the ground, and only where that would come through between its corners it is a little higher.
    bed, below = b.thing(g["Terrain"]), b.thing(g["Sheets Below"]); m = b.move(m, b.flat(b.pos(), b.on_ground(bed, b.pos(), below)))
    m = b.keep(m, "_miss", misses(b, bed, below), "FLOAT", "CORNER")
    # Every corner goes up by the most that is missing anywhere in the squares round it: then nothing is missing any more.
    most = lambda v, group: b.do("GeometryNodeFieldMinAndMax", {"Value": v, "Group ID": group}, "Max", data_type="FLOAT", domain="CORNER")
    m = b.keep(m, "_miss", most(b.attr("_miss"), b.do("GeometryNodeFaceOfCorner", {"Corner Index": b.index()})), "FLOAT", "CORNER")
    m = b.keep(m, "_miss", most(b.attr("_miss"), b.do("GeometryNodeVertexOfCorner", {"Corner Index": b.index()})), "FLOAT", "CORNER")
    m = b.move(m, b.flat(b.pos(), b.add(b.z(b.pos()), b.lo(b.hi(b.attr("_miss"), 0.0), g["Highest Bump"]))))
    m = b.move(m, b.flat(b.pos(), b.add(b.z(b.pos()), g["Preview Lift"])))
    return b.end(b.paint(m, g["Surface Material"]), True)


def through():
    """Only while the file is made: how far the ground comes through a sheet."""
    nt, b = group("Circuit_Ground_Through", [("Geometry", GEO), ("Terrain", OBJ), ("Sheets Below", OBJ)])
    return b.end(b.keep(b.gi["Geometry"], "_miss", misses(b, b.thing(b.gi["Terrain"]), b.thing(b.gi["Sheets Below"])), "FLOAT", "CORNER"))


# ---------- a strip beside the road
def strip(gravel):
    """Paint, asphalt or gravel along one side of the road, from metre to metre: laid out from the road's own line, so it follows the road when that is moved.
    Its rows are the road's rows, its inner side is the road's edge or the kerb's foot itself."""
    nt, b = group("Circuit_Strip_Beside_The_Road", [("Geometry", GEO), ("Spline", OBJ, None, None, None, "The road's middle line, Road_Main_Spline"), ("Terrain", OBJ, None, None, None, "Ground to lie on"),
        ("Sheets Below", OBJ, None, None, None, "Other areas that lie on that ground and under this one"),
        ("On The Right", BOO, True), ("From", FLT, 0.0, 0.0, None, "Metres along the line"), ("To", FLT, 50.0, 0.0, None, "Less than From: over the beginning of the line"),
        ("Inner", FLT, 0.0, -1.0, 100.0, "Metres from the road's edge"), ("Outer", FLT, 2.0, 0.0, 100.0), ("Cell", FLT, 0.5, 0.1, 20.0, "Size of its quads across, m"),
        ("Segment Length", FLT, 2.0, 0.75, 12.0, "As the road has it"), ("Kerb Width", FLT, 1.0, 0.0, 2.5, "As the road has it"), ("Kerb Ramp Smooth", INT, 2, 0, 8), ("Preview Lift", FLT, 0.04, 0.0, 0.5),
        ("Surface Material", MAT, gravel)])
    g = b.gi; right = g["On The Right"]
    c = b.do("GeometryNodeResampleCurve", {"Curve": b.thing(g["Spline"]), "Mode": "Length", "Length": g["Segment Length"]})
    across = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", b.flat(b.do("GeometryNodeInputTangent", {})), UP))
    c = b.keep(b.keep(c, "_o", b.pos(), "FLOAT_VECTOR"), "_r", across, "FLOAT_VECTOR")
    c = b.keep(c, "_w", b.switch(right, b.attr_or("width_left", 5.5), b.attr_or("width_right", 5.5)))
    c = b.keep(c, "_kerb", b.blur(b.switch(right, b.attr_or("kerb_left", 0.0), b.attr_or("kerb_right", 0.0)), g["Kerb Ramp Smooth"]))
    s = b.do("GeometryNodeSplineParameter", {}, "Length"); after, before = b.compare("GREATER_EQUAL", s, g["From"]), b.compare("LESS_EQUAL", s, g["To"])
    c = b.keep(c, "_in", b.switch(b.lt(g["To"], g["From"]), b.both(after, before), b.any(after, before), "BOOLEAN"), "BOOLEAN")
    c = b.keep(c, "_s", s)
    # Its lines along the road lie at the same distances from the road's edge in every strip, so that none comes through the other: at half cells, for
    # at whole ones the verge ends, and right on its rim a point does not know whether it is on it.
    cell = g["Cell"]; first = b.math("FLOOR", b.div(g["Inner"], cell))
    profile = b.line(b.hi(b.add(b.sub(b.math("CEIL", b.div(g["Outer"], cell)), first), 2.0), 2.0), "_k")
    m = b.sweep(b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"}), profile)
    m = b.only(m, b.do("GeometryNodeFieldOnDomain", {"Value": b.compare("GREATER_THAN", b.do("GeometryNodeFieldOnDomain", {"Value": b.switch(b.attr("_in", "BOOLEAN"), 0.0, 1.0)}, data_type="FLOAT", domain="FACE"), 0.99)}, data_type="BOOLEAN", domain="FACE"))
    # The kerb's foot, where there is a kerb.
    inner = b.hi(g["Inner"], b.mul(g["Kerb Width"], b.ramp(b.attr("_kerb"), 0.15, 0.35, 0.0, 1.0)))
    off = b.add(b.attr("_w"), b.hi(b.lo(b.mul(b.add(b.add(first, b.attr("_k")), -0.5), cell), g["Outer"]), inner))
    m = b.move(m, b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("SCALE", b.attr("_r", "FLOAT_VECTOR"), scale=b.mul(off, b.switch(right, -1.0, 1.0)))))
    m = b.do("GeometryNodeMergeByDistance", {0: m, "Distance": 0.01})
    m = b.do("GeometryNodeFlipFaces", {0: m, "Selection": b.lt(b.z(b.do("GeometryNodeInputNormal", {})), 0.0)})
    m = b.keep(m, "UVMap", b.combine_xyz(b.sub(off, b.attr("_w")), b.attr("_s"), 0.0), "FLOAT2", "CORNER")
    m = b.move(m, b.flat(b.pos(), b.add(b.on_ground(b.thing(g["Terrain"]), b.pos(), b.thing(g["Sheets Below"])), g["Preview Lift"])))
    return b.end(b.paint(m, g["Surface Material"]), True)


# ---------- walls, tyres, fences
def barrier(rail):
    """A plain box along a line, and pieces along the same line: as many as fit, each stretched a little to fill, posts upright, front to the road."""
    nt, b = group("Circuit_Wall_Along_A_Line", [("Geometry", GEO), ("Barrier Spline", OBJ, None, None, None, "The wall's line, a curve"), ("Ground Target", OBJ, None, None, None, "Ground to stand on"),
        ("Snap to Ground", BOO, True), ("Even Height", INT, 6, 0, 40, "Rounds of smoothing: a rail runs evenly over the bumps of the ground"), ("Smooth Curve", BOO, False), ("Segment Length", FLT, 3.0, 0.75, 15.0), ("Height", FLT, 1.05, 0.05, 8.0), ("Thickness", FLT, 0.25, 0.05, 2.0),
        ("Embed Depth", FLT, 0.35, 0.0, 2.0), ("Barrier Material", MAT, rail),
        ("Show Box", BOO, True), ("Piece", OBJ), ("Piece In The Viewport", OBJ), ("Piece Length", FLT, 4.0, 0.1, 50.0), ("Other Piece", OBJ),
        ("Other Piece In The Viewport", OBJ), ("Pattern", INT, 6, 1, 99, "After so many pieces the pattern begins again"), ("Others In The Pattern", INT, 0, 0, 99),
        ("On Top", OBJ), ("On Top In The Viewport", OBJ), ("Paint", COL, (1, 1, 1, 1)), ("Road Pressed Flat", OBJ, None, None, None, "The front looks there"),
        ("Turn Round", BOO, False), ("Light Viewport", BOO, True), ("Set Back", FLT, 0.0, -5.0, 5.0, "The pieces stand so far behind the line, m: where the line is that of a rail's face and not of its posts"),
        ("Piece Height", FLT, 1.0, 0.1, 10.0, "So many times as high as the model")])
    # Where the line has the point attribute `lift` the pieces stand so much over the ground there, or under it: the end of a rail that goes into the earth.
    g = b.gi; raw = b.thing(g["Barrier Spline"])
    line = b.switch(g["Smooth Curve"], b.poly(raw), b.do("GeometryNodeCurveSplineType", {"Curve": raw}, spline_type="CATMULL_ROM"), "GEOMETRY")
    ground = b.thing(g["Ground Target"])
    foot = lambda c: b.move(b.move(c, b.flat(b.pos(), b.switch(g["Snap to Ground"], b.z(b.pos()), b.on_ground(ground, b.pos())))), b.flat(b.pos(), b.blur(b.z(b.pos()), g["Even Height"])))
    ground_only = foot
    foot = lambda c: b.move(ground_only(c), b.flat(b.pos(), b.add(b.z(b.pos()), b.attr("lift"))))
    c = foot(b.do("GeometryNodeResampleCurve", {"Curve": line, "Mode": "Length", "Length": g["Segment Length"]}))
    side = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", b.flat(b.do("GeometryNodeInputTangent", {})), UP))
    c = b.keep(b.keep(c, "_o", b.pos(), "FLOAT_VECTOR"), "_r", side, "FLOAT_VECTOR")
    c = b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"})
    box = b.do("GeometryNodeCurveToMesh", {"Curve": c, "Profile Curve": b.closed(b.line(4, "_k")), "Fill Caps": True})
    r = b.mul(g["Thickness"], 0.5); left, deep, k = b.mul(r, -1.0), b.mul(g["Embed Depth"], -1.0), b.attr("_k")
    at = b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("SCALE", b.attr("_r", "FLOAT_VECTOR"), scale=b.choose(k, left, r, r, left)))
    box = b.paint(b.move(box, b.vmath("ADD", at, b.combine_xyz(0.0, 0.0, b.choose(k, deep, deep, g["Height"], g["Height"])))), g["Barrier Material"])
    long = b.do("GeometryNodeCurveLength", {0: line})
    ring = b.sample(line, b.do("GeometryNodeInputSplineCyclic", {}), 0, "BOOLEAN", "CURVE")
    count = b.hi(b.math("ROUND", b.div(long, g["Piece Length"])), 1.0)
    points = b.add(count, b.switch(ring, 1.0, 0.0))
    c = foot(b.do("GeometryNodeResampleCurve", {"Curve": line, "Mode": "Count", "Count": points}))
    q = b.do("GeometryNodeCurveToPoints", {"Curve": c}, mode="EVALUATED")
    i = b.index(); p = b.pos(); nxt = b.at_index(p, b.do("FunctionNodeIntegerMath", {0: b.do("FunctionNodeIntegerMath", {0: i, 1: 1}, operation="ADD"), 1: points}, operation="MODULO"))
    a = b.vmath("SUBTRACT", nxt, p); mid = b.vmath("SCALE", b.vmath("ADD", p, nxt), scale=0.5)
    side = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", a, UP))
    road, far = b.near(b.thing(g["Road Pressed Flat"]), b.flat(mid), "FACES")
    look = b.vmath("DOT_PRODUCT", side, b.vmath("SUBTRACT", road, b.flat(mid)))
    # A rail may stand on the asphalt itself: there the nearest of the road lies right below it and says nothing, and the piece looks where the others of its line do.
    others = b.stat(b.only(b.keep(q, "_look", look), b.compare("LESS_THAN", i, count, "INT"), "POINT"), b.attr("_look"), "Sum")
    look = b.switch(b.lt(b.math("ABSOLUTE", look), 0.05), look, others)
    s = b.switch(b.both(b.lt(look, 0.0), b.lt(far, 1e5)), 1.0, -1.0)
    s = b.mul(s, b.switch(g["Turn Round"], 1.0, -1.0))
    mtx = b.matrix(b.vmath("SCALE", a, scale=b.div(b.mul(s, -1.0), g["Piece Length"])), b.vmath("SCALE", side, scale=s), b.combine_xyz(0.0, 0.0, g["Piece Height"]), b.vmath("SUBTRACT", mid, b.vmath("SCALE", side, scale=b.mul(s, g["Set Back"]))))
    q = b.keep(b.keep(b.keep(q, "_m", mtx, "FLOAT4X4"), "_i", i, "INT"), "tint", (1, 1, 1), "FLOAT_VECTOR")
    q = b.only(q, b.compare("LESS_THAN", b.attr("_i", "INT"), count), "POINT")
    other = b.compare("LESS_THAN", b.do("FunctionNodeIntegerMath", {0: b.attr("_i", "INT"), 1: g["Pattern"]}, operation="MODULO"), g["Others In The Pattern"], "INT")
    painted = b.keep(q, "tint", g["Paint"], "FLOAT_VECTOR")
    light = g["Light Viewport"]
    all_ = b.join(b.switch(g["Show Box"], None, box, "GEOMETRY"),
                  b.many(painted, b.model(g["Piece"], g["Piece In The Viewport"], light), "_m", b.no(other)),
                  b.many(painted, b.model(g["Other Piece"], g["Other Piece In The Viewport"], light), "_m", other),
                  b.many(q, b.model(g["On Top"], g["On Top In The Viewport"], light), "_m"))
    return b.end(all_)


# ---------- trees and vines
def plants():
    nt, b = group("Circuit_Things_On_Points", [("Geometry", GEO), ("Best", OBJ), ("In The Viewport", OBJ), ("Light Viewport", BOO, True),
        ("Ground", OBJ), ("Follow The Ground", BOO, True), ("Smallest New One", FLT, 0.7, 0.05, 10.0), ("Largest New One", FLT, 1.2, 0.05, 10.0),
        ("Lie On The Ground", BOO, False, None, None, "What is flat has the ground's slope")])
    g = b.gi
    old, has = b.named_attr("shape", "FLOAT4X4")
    # A point that was added by hand has no shape yet: it gets a turn and a size by lot.
    n = b.do("FunctionNodeMatrixDeterminant", {0: old}); new = b.lt(b.math("ABSOLUTE", n), 1e-6)
    lot = lambda lo, hi, seed: b.do("FunctionNodeRandomValue", {"Min": lo, "Max": hi, "Seed": seed}, 0, data_type="FLOAT")
    size, turn = lot(g["Smallest New One"], g["Largest New One"], 1), lot(0.0, 6.2832, 2)
    cs, sn = b.mul(b.math("COSINE", turn), size), b.mul(b.math("SINE", turn), size)
    fresh = b.matrix(b.combine_xyz(cs, sn, 0.0), b.combine_xyz(b.mul(sn, -1.0), cs, 0.0), b.combine_xyz(0.0, 0.0, size))
    shape = b.switch(new, old, fresh, "MATRIX")
    p = b.pos(); hit, z, slope = b.down(b.thing(g["Ground"]), p, b.do("GeometryNodeInputNormal", {}), "FLOAT_VECTOR")
    z = b.switch(b.both(hit, g["Follow The Ground"]), b.z(p), b.add(z, b.attr("above_ground")))
    q = b.keep(g["Geometry"], "tint", b.switch(new, b.attr("tint", "FLOAT_VECTOR"), (1.0, 1.0, 1.0), "VECTOR"), "FLOAT_VECTOR")
    # Lying flat it keeps its outline as seen from above and only its heights go with the slope.
    nx, ny, nz = b.separate_xyz(slope); nz = b.hi(b.math("ABSOLUTE", nz), 0.2)
    lean = b.matrix(b.combine_xyz(1.0, 0.0, b.div(b.mul(nx, -1.0), nz)), b.combine_xyz(0.0, 1.0, b.div(b.mul(ny, -1.0), nz)), b.combine_xyz(0.0, 0.0, 1.0))
    shape = b.switch(b.both(g["Lie On The Ground"], hit), shape, b.do("FunctionNodeMatrixMultiply", {0: lean, 1: shape}), "MATRIX")
    q = b.move(b.keep(q, "_m", shape, "FLOAT4X4"), b.flat(p, z))
    o = b.do("GeometryNodeInstanceOnPoints", {"Points": q, "Instance": b.model(g["Best"], g["In The Viewport"], g["Light Viewport"])})
    whole = b.do("FunctionNodeMatrixMultiply", {0: b.do("GeometryNodeInstanceTransform", {}), 1: b.attr("_m", "FLOAT4X4")})
    return b.end(b.do("GeometryNodeSetInstanceTransform", {0: o, "Transform": whole}))


# ---------- streets round about, marks on the road
def streets():
    nt, b = group("Circuit_Streets", [("Geometry", GEO), ("Middle Lines", OBJ, None, None, None, "Curves with the point attribute width"), ("Ground", OBJ), ("Sheets Below", OBJ, None, None, None, "Other areas that lie on that ground and under this one"),
        ("Road Pressed Flat", OBJ), ("Step", FLT, 1.5, 0.5, 20.0), ("Lift", FLT, 0.02, 0.0, 0.5), ("Material", MAT)])
    g = b.gi
    c = b.poly(b.thing(g["Middle Lines"]))
    c = b.do("GeometryNodeResampleCurve", {"Curve": c, "Mode": "Length", "Length": g["Step"]})
    tx, ty, _ = b.separate_xyz(b.do("GeometryNodeInputTangent", {}))
    right = b.vmath("NORMALIZE", b.combine_xyz(ty, b.mul(tx, -1.0), 0.0))
    c = b.keep(b.keep(c, "_o", b.pos(), "FLOAT_VECTOR"), "_r", b.vmath("SCALE", right, scale=b.attr("width")), "FLOAT_VECTOR")
    c = b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"})
    m = b.sweep(c, b.line(7, "_k"))
    at = b.vmath("ADD", b.attr("_o", "FLOAT_VECTOR"), b.vmath("SCALE", b.attr("_r", "FLOAT_VECTOR"), scale=b.sub(b.div(b.attr("_k"), 6.0), 0.5)))
    m = b.move(m, at)
    ground = b.thing(g["Ground"])
    m = b.only(m, b.both(b.down(ground, b.pos())[0], b.no(b.down(b.thing(g["Road Pressed Flat"]), b.pos())[0])))
    p = b.pos()
    m = b.move(m, b.flat(p, b.add(b.on_ground(ground, p, b.thing(g["Sheets Below"])), g["Lift"])))
    # Beside a wall or a tunnel's mouth one edge may lie below and the other one on top: no street climbs that.
    m = b.only(m, b.gt(b.math("ABSOLUTE", b.z(b.do("GeometryNodeInputNormal", {}))), 0.6), "FACE")
    return b.end(b.paint(m, g["Material"]), True)

def marks():
    nt, b = group("Circuit_Lie_On_The_Ground", [("Geometry", GEO), ("Ground", OBJ), ("Sheets Below", OBJ, None, None, None, "Other areas that lie on that ground and under this one"),
        ("Road Pressed Flat", OBJ), ("Lift On The Road", FLT, 0.012, 0.0, 0.5), ("Lift Beside It", FLT, 0.085, 0.0, 0.5)])
    g = b.gi; p = b.pos()
    lift = b.switch(b.down(b.thing(g["Road Pressed Flat"]), p)[0], g["Lift Beside It"], g["Lift On The Road"])
    return b.end(b.move(g["Geometry"], b.flat(p, b.add(b.on_ground(b.thing(g["Ground"]), p, b.thing(g["Sheets Below"])), lift))))


# ---------- buildings
def building():
    nt, b = group("Circuit_Building", [("Geometry", GEO), ("Outline", OBJ, None, None, None, "Closed curve, round to the left seen from above"), ("Ground", OBJ),
        ("Top", FLT, 10.0, -500.0, 5000.0, "Highest point of the roof, metres over the map's zero"),
        ("Roof", INT, 0, 0, 2, "0 flat, 1 hipped with a small flat top, 2 hipped to a ridge"),
        ("Foot", FLT, -1000.0, None, None, "Lowest point of the walls; where the ground lies deeper they go down to it"), ("Into The Ground", FLT, 0.3, 0.0, 5.0),
        ("Rise", FLT, 0.25, 0.0, 20.0, "From the top of the walls to the top of the roof"), ("Overhang", FLT, 0.15, 0.0, 5.0), ("Edge Below", FLT, 0.0, 0.0, 5.0), ("Edge Above", FLT, 0.25, 0.0, 5.0),
        ("Ridge Turn", FLT, 0.0, None, None, "Way of the ridge, radians from east"), ("On Posts", BOO, False, None, None, "No walls: a roof on posts"),
        ("Openings", INT, 1, 0, 4, "0 none, 1 windows, 2 doors of a hall, 3 a tower's, 4 long bands of windows"), ("Windows In The Picture", BOO, False, None, None, "The wall's picture is one window: repeat it by bays and storeys"),
        ("Wall Colour", COL, (.6, .56, .49, 1)), ("Roof Colour", COL, (.3, .3, .28, 1)), ("Wall Material", MAT), ("Roof Material", MAT), ("Glass Material", MAT), ("Foot Material", MAT)])
    g = b.gi
    ground = b.thing(g["Ground"])
    c = b.closed(b.poly(b.thing(g["Outline"])))
    c = b.move(c, b.flat(b.pos()))
    p = b.pos(); prv, nxt = b.at_index(p, b.next_point(-1)), b.at_index(p, b.next_point(1))
    go = b.vmath("NORMALIZE", b.vmath("SUBTRACT", nxt, p)); came = b.vmath("NORMALIZE", b.vmath("SUBTRACT", p, prv))
    def out(d):
        x, y, _ = b.separate_xyz(d); return b.combine_xyz(y, b.mul(x, -1.0), 0.0)
    n1, n2 = out(came), out(go); mid = b.vmath("NORMALIZE", b.vmath("ADD", n1, n2))
    away = b.vmath("SCALE", mid, scale=b.div(1.0, b.hi(b.vmath("DOT_PRODUCT", mid, n1), 0.5)))
    long = b.vmath("DISTANCE", p, nxt)
    # Heights: every wall goes down to the lowest ground; windows count from the ground at the middle of their side.
    fine = b.do("GeometryNodeResampleCurve", {"Curve": c, "Mode": "Length", "Length": 2.0})
    under = b.on_ground(ground, b.pos())
    least = b.stat(fine, under, "Min"); low = b.switch(b.both(b.gt(least, g["Foot"]), b.gt(g["Foot"], -999.0)), b.sub(least, g["Into The Ground"]), g["Foot"]); mean = b.stat(fine, under, "Mean")
    wall_top = b.sub(g["Top"], g["Rise"])
    foot = b.switch(g["On Posts"], low, b.sub(g["Top"], 0.55))
    floor = b.on_ground(ground, b.vmath("SCALE", b.vmath("ADD", p, nxt), scale=0.5))
    # Ridge: the middle line of the box along `Ridge Turn`, half its width in from both ends.
    centre = b.combine_xyz(*(b.stat(c, v, "Mean") for v in b.separate_xyz(p)[:2]), 0.0)
    way = b.combine_xyz(b.math("COSINE", g["Ridge Turn"]), b.math("SINE", g["Ridge Turn"]), 0.0)
    off = b.vmath("SUBTRACT", p, centre)
    along, across = b.vmath("DOT_PRODUCT", off, way), b.vmath("DOT_PRODUCT", off, out(way))
    half = b.mul(b.stat(c, across, "Range"), 0.5); a0, a1 = b.add(b.stat(c, along, "Min"), half), b.sub(b.stat(c, along, "Max"), half)
    at = b.switch(b.lt(a0, a1), b.mul(b.add(a0, a1), 0.5), b.lo(b.hi(along, a0), a1))
    ridge = b.switch(b.eq(g["Roof"], 1), b.vmath("ADD", centre, b.vmath("SCALE", way, scale=at)), b.vmath("ADD", centre, b.vmath("SCALE", off, scale=0.32)), "VECTOR")
    eaves = b.vmath("ADD", p, b.vmath("SCALE", away, scale=g["Overhang"]))
    flat_roof = b.eq(g["Roof"], 0)
    for n, v, k in (("_p", p, "FLOAT_VECTOR"), ("_e", eaves, "FLOAT_VECTOR"), ("_t", b.switch(flat_roof, ridge, eaves, "VECTOR"), "FLOAT_VECTOR"), ("_go", go, "FLOAT_VECTOR"), ("_n", n2, "FLOAT_VECTOR"),
                    ("_long", long, "FLOAT"), ("_floor", floor, "FLOAT"), ("_i", b.index(), "FLOAT")):
        c = b.keep(c, n, v, k)
    lo_, hi_ = b.sub(wall_top, g["Edge Below"]), b.add(wall_top, g["Edge Above"])
    top_z = b.switch(flat_roof, g["Top"], hi_)
    m = b.sweep(b.do("GeometryNodeSetCurveNormal", {"Curve": c, "Mode": "Z Up"}), b.line(5, "_k"))
    k = b.math("ROUND", b.attr("_k"))
    P, E_, T_ = (b.attr(n, "FLOAT_VECTOR") for n in ("_p", "_e", "_t"))
    m = b.move(m, b.vmath("ADD", b.flat(b.choose(k, P, P, E_, E_, T_, kind="VECTOR")), b.combine_xyz(0.0, 0.0, b.choose(k, foot, wall_top, lo_, hi_, top_z))))
    kf = b.attr("_k")
    m = b.only(m, b.no(b.both(flat_roof, b.gt(kf, 3.0))))
    # Metres along and up on every wall, or bays and storeys.
    m = b.keep(m, "_side", b.math("FLOOR", b.div(b.index(), b.switch(flat_roof, 4.0, 3.0))), "FLOAT", "FACE")
    side = b.attr("_side"); L = b.sample(c, b.attr("_long"), side); first = b.lt(b.math("ABSOLUTE", b.sub(b.attr("_i"), side)), 0.5)
    up = b.z(b.pos()); high = b.sub(wall_top, mean); storeys = b.lo(b.hi(b.math("ROUND", b.div(high, 2.9)), 1.0), 80.0)
    bays = b.math("ROUND", b.div(L, 3.1)); win = b.both(g["Windows In The Picture"], b.gt(bays, 0.5))
    u = b.switch(first, b.switch(win, L, bays), 0.0)
    v = b.switch(g["Windows In The Picture"], b.sub(up, foot), b.switch(win, 0.0, b.mul(b.div(b.sub(up, mean), high), storeys)))
    u = b.switch(b.both(g["Windows In The Picture"], b.no(win)), u, 0.0)
    wall = b.lt(kf, 1.0)
    rx, ry, _ = b.separate_xyz(b.pos())
    m = b.keep(m, "uv", b.switch(b.do("GeometryNodeFieldOnDomain", {0: wall}, data_type="BOOLEAN", domain="FACE"), b.combine_xyz(b.switch(first, L, 0.0), b.sub(up, wall_top), 0.0), b.combine_xyz(u, v, 0.0), "VECTOR"), "FLOAT2", "CORNER")
    m = b.paint(b.paint(m, g["Roof Material"]), g["Wall Material"], wall)
    of_wall = b.do("GeometryNodeFieldOnDomain", {0: wall}, data_type="BOOLEAN", domain="FACE")
    skin = lambda x, v: b.keep(x, "skin", v, "FLOAT_COLOR", "CORNER")
    m = skin(m, b.switch(of_wall, g["Roof Colour"], g["Wall Colour"], "RGBA"))
    # Lids: the roof's top, and the floor of a roof on posts.
    m = b.do("GeometryNodeFlipFaces", {0: m})
    lid = b.fill(b.move(c, T_)); lid = b.move(lid, b.flat(b.pos(), top_z))
    lid = b.keep(lid, "uv", b.combine_xyz(rx, ry, 0.0), "FLOAT2", "CORNER")
    lid = b.paint(b.do("GeometryNodeSwitch", {"Switch": b.eq(g["Roof"], 2), "False": skin(lid, g["Roof Colour"])}, input_type="GEOMETRY"), g["Roof Material"])
    belly = b.do("GeometryNodeFlipFaces", {0: b.move(b.fill(c), b.flat(b.pos(), foot))})
    m = b.join(m, lid, b.do("GeometryNodeSwitch", {"Switch": g["On Posts"], "True": b.paint(skin(belly, g["Roof Colour"]), g["Roof Material"])}, input_type="GEOMETRY"))
    # Openings: flat pieces a hand before the wall.
    s = b.do("GeometryNodeCurveToPoints", {"Curve": c}, mode="EVALUATED")
    L, F = b.attr("_long"), b.attr("_floor"); F = b.hi(F, foot); H = b.sub(wall_top, F)
    P, G, O = (b.attr(n, "FLOAT_VECTOR") for n in ("_p", "_go", "_n"))
    is_ = lambda i: b.eq(g["Openings"], i)
    def fronts(when, count, floors, wide, y0, tall, out_, material):
        """`count` pieces side by side on every side, on so many floors; y0(floor)."""
        n = b.switch(b.both(when, b.gt(L, 0.5)), 0.0, b.mul(count, floors))
        d = b.do("GeometryNodeDuplicateElements", {0: s, "Amount": n}, None, domain="POINT"); j = d["Duplicate Index"]
        col, fl = b.math("MODULO", j, count), b.math("FLOOR", b.div(j, count))
        x = b.mul(L, b.div(b.add(col, 0.5), count))
        y = b.add(y0(fl), b.mul(tall, 0.5))
        at = b.vmath("ADD", b.vmath("ADD", b.flat(P), b.vmath("SCALE", G, scale=x)), b.vmath("ADD", b.vmath("SCALE", O, scale=out_), b.combine_xyz(0.0, 0.0, y)))
        q = b.keep(d["Geometry"], "_m", b.matrix(b.vmath("SCALE", G, scale=wide), b.combine_xyz(0.0, 0.0, tall), O, at), "FLOAT4X4")
        q = b.keep(q, "_w", b.combine_xyz(wide, tall, 1.0), "FLOAT_VECTOR")
        one = b.do("GeometryNodeMeshGrid", {"Size X": 1.0, "Size Y": 1.0, "Vertices X": 2, "Vertices Y": 2}, None)
        sheet = b.keep(one["Mesh"], "uv0", one["UV Map"], "FLOAT_VECTOR", "CORNER")
        r = b.do("GeometryNodeRealizeInstances", {0: b.many(q, sheet, "_m")})
        r = b.keep(r, "uv", b.vmath("MULTIPLY", b.attr("uv0", "FLOAT_VECTOR"), b.attr("_w", "FLOAT_VECTOR")), "FLOAT2", "CORNER")
        return b.paint(r, material)
    floors = b.lo(b.hi(b.math("FLOOR", b.div(H, 2.9)), 0.0), 40.0); wide_enough = b.compare("GREATER_EQUAL", L, 2.4)
    glass, base = g["Glass Material"], g["Foot Material"]
    parts = [
        fronts(b.both(is_(1), wide_enough), b.hi(b.math("FLOOR", b.div(b.sub(L, 0.8), 2.7)), 1.0), floors, 1.3, lambda f: b.add(F, b.add(b.mul(f, 2.9), 0.95)), 1.3, 0.03, glass),
        fronts(b.both(is_(4), wide_enough), 1.0, floors, b.sub(L, 1.6), lambda f: b.add(F, b.add(b.mul(f, 2.9), 0.95)), 1.2, 0.03, glass),
        fronts(b.both(is_(2), b.both(b.gt(L, 12.0), b.gt(H, 3.2))), b.hi(b.math("FLOOR", b.div(b.sub(L, 2.0), 6.8)), 1.0), 1.0, 4.2, lambda f: b.add(F, 0.05), b.sub(b.lo(b.mul(H, 0.72), 3.6), 0.05), 0.05, glass),
        fronts(b.both(is_(2), b.gt(H, 2.0)), 1.0, 1.0, L, lambda f: b.sub(F, 0.3), 0.7, 0.03, base),
        fronts(b.both(is_(2), b.both(b.gt(H, 6.0), b.gt(L, 6.0))), 1.0, 1.0, b.sub(L, 2.0), lambda f: b.sub(wall_top, 1.7), 1.0, 0.04, glass),
        fronts(b.both(is_(3), b.gt(H, 2.9)), 1.0, 1.0, b.sub(L, 0.3), lambda f: b.sub(wall_top, 2.4), 2.15, 0.04, glass),
        fronts(b.both(is_(3), b.gt(L, 2.4)), 1.0, b.hi(b.math("CEIL", b.div(b.sub(H, 6.4), 3.2)), 0.0), 1.0, lambda f: b.sub(b.sub(wall_top, 5.6), b.mul(f, 3.2)), 1.4, 0.03, glass)]
    # Posts every 8 m at most, half a metre in.
    inner = b.move(c, b.vmath("ADD", b.pos(), b.vmath("SCALE", away, scale=-0.5)))
    d = b.do("GeometryNodeCurveToPoints", {"Curve": b.do("GeometryNodeResampleCurve", {"Curve": inner, "Mode": "Length", "Length": 8.0})}, mode="EVALUATED")
    pz = b.on_ground(ground, b.pos()); tall = b.sub(b.add(foot, 0.05), b.sub(pz, 0.3))
    d = b.keep(d, "_m", b.matrix((0.3, 0, 0), (0, 0.3, 0), b.combine_xyz(0.0, 0.0, tall), b.flat(b.pos(), b.add(b.sub(pz, 0.3), b.mul(tall, 0.5)))), "FLOAT4X4")
    posts = b.do("GeometryNodeRealizeInstances", {0: b.many(b.only(d, g["On Posts"], "POINT"), b.do("GeometryNodeMeshCube", {}), "_m")})
    return b.end(b.join(m, *parts, b.paint(posts, base)), False)
