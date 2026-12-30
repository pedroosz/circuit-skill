"""A small builder of Geometry Nodes: a node tree in the order it is thought, every node laid out in a grid as it comes."""
import bpy

GEO, OBJ, FLT, INT, BOO, COL, MAT, MANY = ("NodeSocket" + k for k in ("Geometry", "Object", "Float", "Int", "Bool", "Color", "Material", "Collection"))
UP = (0.0, 0.0, 1.0)

def group(name, ins):
    """A new modifier group: its inputs are (name, kind, value, least, most, what it is); it gives one geometry."""
    nt = bpy.data.node_groups.new(name, "GeometryNodeTree")
    nt.is_modifier = True
    for n, kind, *more in ins:
        s = nt.interface.new_socket(name=n, in_out="INPUT", socket_type=kind, description=more[3] if len(more) > 3 else "")
        for a, v in zip(("default_value", "min_value", "max_value"), more):
            if v is not None: setattr(s, a, v)
    nt.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type=GEO)
    return nt, B(nt)

def set_input(mod, name, value):
    """A modifier's input by the name one sees."""
    for i in mod.node_group.interface.items_tree:
        if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == name:
            box = getattr(getattr(mod, "properties", None), "inputs", None)
            if box is None: mod[i.identifier] = value  # before 5.2
            else: getattr(box, i.identifier).value = value
            return
    raise KeyError(f"{mod.node_group.name} has no input {name}")

class B:
    def __init__(self, nt):
        self.nt, self.k = nt, 0
        self.gi = self.node("NodeGroupInput").outputs
    def node(self, kind, **set_):
        n = self.nt.nodes.new(kind)
        n.location = (230 * (self.k // 9), -170 * (self.k % 9)); self.k += 1
        for a, v in set_.items(): setattr(n, a, v)
        return n
    def put(self, s, v):
        if isinstance(v, bpy.types.NodeSocket): self.nt.links.new(v, s)
        else: s.default_value = v
    def do(self, kind, ins, out=0, **set_):
        """A node with these inputs (by name or number); gives one output, or all with out=None."""
        n = self.node(kind, **set_)
        for k, v in ins.items():
            if v is not None: self.put(n.inputs[k], v)
        return n.outputs if out is None else n.outputs[out]
    # what the nodes themselves do
    def math(self, op, *v): return self.do("ShaderNodeMath", dict(enumerate(v)), operation=op)
    def vmath(self, op, a, b=None, scale=None):
        return self.do("ShaderNodeVectorMath", {0: a, 1: b, "Scale": scale}, "Value" if op in ("DOT_PRODUCT", "DISTANCE", "LENGTH") else "Vector", operation=op)
    def compare(self, op, a, b, kind="FLOAT"): return self.do("FunctionNodeCompare", {"A": a, "B": b}, "Result", data_type=kind, operation=op)
    def bool_op(self, op, a, b=None): return self.do("FunctionNodeBooleanMath", {0: a, 1: b}, operation=op)
    def switch(self, when, no, yes, kind="FLOAT"): return self.do("GeometryNodeSwitch", {"Switch": when, "False": no, "True": yes}, input_type=kind)
    def blur(self, v, times): return self.do("GeometryNodeBlurAttribute", {"Value": v, "Iterations": times}, data_type="FLOAT")
    def ramp(self, v, a, b, x, y, how="LINEAR"):
        """From x to y while `v` goes from a to b, and no further."""
        return self.do("ShaderNodeMapRange", {"Value": v, "From Min": a, "From Max": b, "To Min": x, "To Max": y}, "Result", interpolation_type=how, clamp=True)
    def combine_xyz(self, x=0.0, y=0.0, z=0.0): return self.do("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z})
    def separate_xyz(self, v): return tuple(self.do("ShaderNodeSeparateXYZ", {0: v}, None))
    def named_attr(self, n, kind="FLOAT"):
        o = self.do("GeometryNodeInputNamedAttribute", {"Name": n}, None, data_type=kind)
        return o["Attribute"], o["Exists"]
    def attr_or(self, n, other, kind="FLOAT"):
        """The attribute, or `other` where the geometry has none of that name."""
        v, there = self.named_attr(n, kind)
        return self.switch(there, other, v, kind)
    # short words for what is needed often
    def pos(self): return self.do("GeometryNodeInputPosition", {})
    def index(self): return self.do("GeometryNodeInputIndex", {})
    def add(self, a, b): return self.math("ADD", a, b)
    def sub(self, a, b): return self.math("SUBTRACT", a, b)
    def mul(self, a, b): return self.math("MULTIPLY", a, b)
    def div(self, a, b): return self.math("DIVIDE", a, b)
    def lo(self, a, b): return self.math("MINIMUM", a, b)
    def hi(self, a, b): return self.math("MAXIMUM", a, b)
    def gt(self, a, b): return self.compare("GREATER_THAN", a, b)
    def lt(self, a, b): return self.compare("LESS_THAN", a, b)
    def eq(self, a, b): return self.compare("EQUAL", a, b, "INT")
    def both(self, a, b): return self.bool_op("AND", a, b)
    def any(self, a, b): return self.bool_op("OR", a, b)
    def no(self, a): return self.bool_op("NOT", a)
    def z(self, v): return self.separate_xyz(v)[2]
    def flat(self, v, z=0.0):
        x, y, _ = self.separate_xyz(v); return self.combine_xyz(x, y, z)
    def attr(self, n, kind="FLOAT"): return self.named_attr(n, kind)[0]
    def keep(self, g, n, v, kind="FLOAT", at="POINT"): return self.do("GeometryNodeStoreNamedAttribute", {"Geometry": g, "Name": n, "Value": v}, data_type=kind, domain=at)
    def move(self, g, p, sel=None): return self.do("GeometryNodeSetPosition", {"Geometry": g, "Position": p, "Selection": sel})
    def thing(self, s, one=False): return self.do("GeometryNodeObjectInfo", {"Object": s, "As Instance": one}, "Geometry", transform_space="ORIGINAL" if one else "RELATIVE")
    def join(self, *g):
        n = self.node("GeometryNodeJoinGeometry")
        for v in reversed(g): self.nt.links.new(v, n.inputs[0])
        return n.outputs[0]
    def at_index(self, v, i, kind="FLOAT_VECTOR", domain="POINT"): return self.do("GeometryNodeFieldAtIndex", {"Index": i, "Value": v}, data_type=kind, domain=domain)
    def sample(self, g, v, i, kind="FLOAT", domain="POINT"): return self.do("GeometryNodeSampleIndex", {"Geometry": g, "Value": v, "Index": i}, data_type=kind, domain=domain, clamp=True)
    def only(self, g, sel, domain="FACE"): return self.do("GeometryNodeSeparateGeometry", {"Geometry": g, "Selection": sel}, domain=domain)
    def down(self, g, p, attribute=None, kind="FLOAT"):
        """Straight down from high above: (hit, height, attribute there)."""
        x, y, _ = self.separate_xyz(p)
        o = self.do("GeometryNodeRaycast", {"Target Geometry": g, "Source Position": self.combine_xyz(x, y, 2000.0), "Ray Direction": (0, 0, -1), "Ray Length": 6000.0, "Attribute": attribute}, None, data_type=kind)
        return o["Is Hit"], self.z(o["Hit Position"]), o["Attribute"]
    def on_ground(self, g, p, sheets=None):
        """Height of the ground there, or of the sheets that lie on it where they are higher; where there is neither, the height it has."""
        hit, z, _ = self.down(g, p)
        z = self.switch(hit, self.z(p), z)
        if sheets is None: return z
        on, top, _ = self.down(sheets, p)
        return self.switch(on, z, self.switch(hit, top, self.hi(z, top)))
    def near(self, g, p, what="EDGES"):
        o = self.do("GeometryNodeProximity", {0: g, "Sample Position": p}, None, target_element=what)
        return o["Position"], self.switch(o["Is Valid"], 1e6, o["Distance"])
    def stat(self, g, v, what, domain="POINT"): return self.do("GeometryNodeAttributeStatistic", {"Geometry": g, "Attribute": v}, what, data_type="FLOAT", domain=domain)
    def matrix(self, *cols):
        n = self.node("FunctionNodeCombineMatrix")
        for c, v in enumerate(cols):
            x = self.separate_xyz(v) if isinstance(v, bpy.types.NodeSocket) else v
            for r in range(3): self.put(n.inputs[4 * c + r], x[r])
        return n.outputs[0]
    def many(self, points, what, matrix, sel=None):
        """One `what` for every point, its place and shape from the attribute `matrix`."""
        o = self.do("GeometryNodeInstanceOnPoints", {"Points": points, "Instance": what, "Selection": sel})
        return self.do("GeometryNodeSetInstanceTransform", {0: o, "Transform": self.attr(matrix, "FLOAT4X4")})
    def model(self, best, middle, viewport):
        """The best model in a render, a simpler one in the viewport."""
        v = self.both(self.do("GeometryNodeIsViewport", {}), viewport)
        return self.switch(v, self.thing(best, True), self.thing(middle, True), "GEOMETRY")
    def paint(self, g, m, sel=None): return self.do("GeometryNodeSetMaterial", {"Geometry": g, "Selection": sel, "Material": m})
    def poly(self, c): return self.do("GeometryNodeCurveSplineType", {"Curve": c}, spline_type="POLY")
    def closed(self, c, v=True): return self.do("GeometryNodeSetSplineCyclic", {0: c, "Cyclic": v})
    def fill(self, c): return self.do("GeometryNodeFillCurve", {"Curve": c, "Mode": "N-gons"})
    def sweep(self, c, profile=None): return self.do("GeometryNodeCurveToMesh", {"Curve": c, "Profile Curve": profile})
    def line(self, n, name):
        """A profile of n points that know their number."""
        m = self.do("GeometryNodeMeshLine", {"Count": n, "Offset": (1, 0, 0)}, mode="OFFSET")
        return self.do("GeometryNodeMeshToCurve", {"Mesh": self.keep(m, name, self.index(), "FLOAT")})
    def choose(self, i, *v, kind="FLOAT"):
        n = self.node("GeometryNodeIndexSwitch", data_type=kind)
        while len(n.index_switch_items) < len(v): n.index_switch_items.new()
        self.put(n.inputs["Index"], i)
        for k, x in enumerate(v): self.put(n.inputs[str(k)], x)
        return n.outputs[0]
    def next_point(self, by=1):
        """Number of the point `by` further along its closed or open curve."""
        o = self.do("GeometryNodeOffsetPointInCurve", {"Point Index": self.index(), "Offset": by}, None)
        return o["Point Index"]
    def end(self, g, smooth=None):
        if smooth is not None: g = self.do("GeometryNodeSetShadeSmooth", {0: g, "Shade Smooth": smooth})
        self.put(self.node("NodeGroupOutput").inputs[0], g)
        return self.nt
