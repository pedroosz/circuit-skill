"""Bridges and tunnels in Blender, for a circuit and for a long road's tile alike: what `lay.py` and `levels.py` tell of them becomes objects whose nodes (tile_nodes.py) make deck, pillars, walls and lamps."""

import bpy
import numpy as np

import looks
import tile_nodes as T
from parts import guide, material, shown


class Raised:
    """`told`: bridges, blocks, pillars, overs, tunnels; `host(name, collection, nodes, data, **inputs)` puts an object there; `line_of(stretch)`: the guide of a road; `on_guide(stretch, metres)`: metres as that guide counts them; `road`: the nodes of a road."""

    def __init__(self, told, host, line_of, on_guide, road, lines):
        self.told, self.host, self.line_of, self.on_guide, self.road, self.lines = told, host, line_of, on_guide, road, lines
        looks.steel(material("joint"))
        self.deck, self.post = T.deck(material("concrete"), material("joint")), T.pillars(material("concrete"))

    def bridges(self, where):
        """The road's own. -> its decks, each with its entry."""
        out = []
        for i, w in enumerate(self.told["bridges"]):
            a, b = self.on_guide(w["stretch"], w["along"])
            out.append((self.host(f"Bridge_{i + 1:02d}", where, self.deck, Spline=self.line_of(w["stretch"]), From=a, To=b, Cap_Left=w["caps"][0], Cap_Right=w["caps"][1], Thickness=w["deep"],
                                  Beams=w["beams"], Reach=w["reach"], Slope=w["slope"], End_Walls=min(w["gap"] + 3.0, 40.0), Joints=w["to"] - w["from"] > 20), w))
        for i, w in enumerate(self.told["blocks"]):  # where the bank falls away beside the road at a bridge's end
            a, b = self.on_guide(w["stretch"], w["along"])
            out.append((self.host(f"Bridge_End_{i + 1:02d}", where, self.deck, Spline=self.line_of(w["stretch"]), From=a, To=b, Cap_Left=w["caps"][0], Cap_Right=w["caps"][1], Thickness=w["deep"], Beams=1, Reach=0.0, End_Walls=0.0), w))
        return out

    def pillars(self, name, where, rows, ground):
        """What a deck stands on: rows of [x, y, height of its top, turn, width, thickness, round, height of its foot or nothing]."""
        me = bpy.data.meshes.new("pillars")
        me.from_pydata([r[:3] for r in rows], [], [])
        for k, n in enumerate(("turn", "wide", "thick", "round", "low"), 3):
            me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", np.array([np.radians(r[k]) if n == "turn" else -9999.0 if r[k] is None else r[k] for r in rows], np.float32))
        self.host(name, where, self.post, me, Ground=ground)

    def tunnels(self, where):
        if not self.told["tunnels"]:
            return
        looks.lining(material("tunnel_wall"))
        looks.lamp(material("tunnel_lamp"))
        looks.asphalt(material("walk"), plain=True)
        tube = T.tube(material("tunnel_wall"), material("concrete"), material("walk"), material("concrete"), material("tunnel_lamp"))
        for i, w in enumerate(self.told["tunnels"]):
            fronts = [m or {"top": 0.0, "wing": 0.0} for m in w["mouths"]]
            a, b = self.on_guide(w["stretch"], w["along"])
            self.host(f"Tunnel_{i + 1:02d}", where, tube, Spline=self.line_of(w["stretch"]), From=a, To=b, Room_Left=w["room"][0], Room_Right=w["room"][1], Walk_Height=w["walk"], Wall_Height=w["wall"], Rise=w["rise"], Thickness=w["thick"],
                      Open_Left=w["open"] in ("left", "both"), Open_Right=w["open"] in ("right", "both"), Sill=w["sill"], Column_Every=w["columns"], Lamp_Every=w["lights"], Skew_Begin=w["skew"][0], Skew_End=w["skew"][1],
                      Front_Begin=fronts[0]["top"], Front_End=fronts[1]["top"], Wing_Begin=fronts[0]["wing"], Wing_End=fronts[1]["wing"])

    def overs(self, where, ground):
        """Bridges over the road: their street, slab and pillars. -> [(name, line, side)] of their railings."""
        rails = []
        if self.told["overs"]:
            looks.asphalt(material("street"), plain=True)
        long = lambda q: float(np.linalg.norm(np.diff(np.asarray(q)[:, :2], axis=0), axis=1).sum()) - 0.01
        for i, one in enumerate(self.told["overs"]):
            name, half = f"Over_{i + 1:02d}", one["wide"] / 2
            made = lambda more, q: guide(f"{name}_{more}Line", np.asarray(q), False, self.lines, **{k: np.full(len(q), v, np.float32) for k, v in dict(bank_deg=0, width_left=half - 1.5, width_right=half - 1.5, crown=0.015, verge_left=0.25, verge_right=0.25, kerb_left=0, kerb_right=0).items()})
            slab = dict(Cap_Left=1.5, Cap_Right=1.5, Cap_Height=0.15, Skew=one["skew"])
            shown(f"{name}_Street", where, self.road, "Road", Spline=made("Street_", one["street"]), Road_Material=material("street"), Verge_Material=material("concrete"), Edge_White_Lines=False, Kerb_Width=0.4, Segment_Length=1.5)
            self.host(f"{name}_Slab", where, self.deck, Spline=made("", one["line"]), From=0.0, To=long(one["line"]), Thickness=one["deep"], Beams=one["beams"], Reach=one["reach"], Slope=one["slope"], End_Walls=one["walls"], Joints=True, **slab)
            for j, w in enumerate(one["blocks"]):
                self.host(f"{name}_End_{j + 1}", where, self.deck, Spline=made(f"End_{j + 1}_", w["line"]), From=0.0, To=long(w["line"]), Thickness=w["deep"], Beams=1, Reach=0.0, End_Walls=0.0, **slab)
            if one["posts"]:
                self.pillars(f"{name}_Pillars", where, one["posts"], ground)
            rails += [(name, line, side) for side, line in zip(("Left", "Right"), one["rims"])]
        return rails
