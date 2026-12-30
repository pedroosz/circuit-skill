"""One tile of a long road beside photographs of the place: `photos` fetches the open ones that were taken on it, `beside` takes pictures of the built tile from where they were taken. For looking at, nothing else."""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyproj
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

import along
import photos
from allround import view

HERE = Path(__file__).resolve().parent
SIZE = (960, 540)
STEP = 4.0  # metres between the places the photographs are sorted by
EYE = 2.1  # metres over the road: a camera on a car's roof


class Line:
    """The tile's roads as `photos` wants its lap: all of them in one, each with the metres of the long road."""

    def __init__(self, way, name):
        self.road = road = along.Road(way, name)
        self.p, self.s, self.way, self.half, self.spans = [], [], [], [], []
        for k, part in enumerate(road.parts):
            m = np.arange(part["from"], part["to"], STEP)
            on = lambda n: np.interp(m, part["m"], part[n])
            ahead = road.at(k, m + 1)[:, :2] - road.at(k, m - 1)[:, :2]
            # The road's line is not its middle where one side of a wide road is meant.
            self.p.append(road.at(k, m, (on("paved_left") + on("paved_right")) / 2)[:, :2])
            self.s.append(m)
            self.way.append(ahead / np.linalg.norm(ahead, axis=1)[:, None])
            self.half.append((on("paved_right") - on("paved_left")) / 2)
            self.spans.append((float(m[0]), float(m[-1])))
        self.p, self.s, self.way, self.half = (np.concatenate(v) for v in (self.p, self.s, self.way, self.half))
        self.long = float(sum(b - a for a, b in self.spans))
        zero = way.zero + road.zero
        there, back = (pyproj.Transformer.from_crs(a, b, always_xy=True) for a, b in ((4326, way.about["crs"]), (way.about["crs"], 4326)))
        to_map = lambda q: np.stack(there.transform([v[1] for v in q], [v[0] for v in q]), 1) - zero
        self.place = SimpleNamespace(line=to_map, to_degrees=SimpleNamespace(transform=lambda e, n: back.transform(np.asarray(e) + zero[0], np.asarray(n) + zero[1])))
        self.tree = cKDTree(self.p)

    def find(self, at):
        """Metre of the road, metres to the right of its middle, its way there as degrees from north, half its width."""
        away, i = self.tree.query(at)
        w, v = self.way[i], np.asarray(at) - self.p[i]
        return float(self.s[i] + v @ w), math.copysign(away, v @ (w[1], -w[0]) or 1), math.degrees(math.atan2(w[0], w[1])) % 360, float(self.half[i])


def fetch(way, name, ask=None):
    photos.photos(None, way.folder / name, ask, Line(way, name))


def places(line, rows, wanted):
    """From where and to where each picture looks. `wanted`: number[:degrees to the right of the road's way[:how far up]]."""
    out = []
    for say in wanted:
        number, look, lift = (*[float(v) for v in say.split(":")], 0.0, 0.0)[:3]
        g = next((g for g in rows if g["number"] == int(number)), None)
        if not g or not g["round"]:
            raise SystemExit(f"{int(number)} is no picture that looks all round: photos.json says which are (\"round\")")
        k, m, off = min(((k, *line.road.of(k, np.array(g["place"]))) for k in range(len(line.road.parts))), key=lambda v: abs(v[2]) if line.road.parts[v[0]]["from"] - 40 <= v[1] <= line.road.parts[v[0]]["to"] + 40 else 1e9)
        eye, on = line.road.at(k, m, off), line.road.at(k, m + 15, off)
        way = math.atan2(*(on - eye)[:2]) + math.radians(look)
        # The camera is upright to the horizon, whatever the road does.
        aim = [math.sin(way) * 50, math.cos(way) * 50, 50 * math.tan(math.radians(lift - 3))]
        out.append({"number": int(number), "look": look, "lift": lift, "metre": float(m), "off": float(off), "eye": (eye + [0, 0, EYE]).tolist(), "aim": (eye + [0, 0, EYE] + aim).tolist(), "wide": 90.0,
                    "name": f"{int(number)}_{look:+.0f}", "toward": g["way"] - (g["turn"] or 0) - g["add"] + look, "g": g})
    return out


def compare(way, name, wanted, file=None, blender=None):
    """A sheet: the photograph on the left, on the right what was built, seen from the same place."""
    folder = way.folder / name
    rows = json.loads((folder / "photos" / "photos.json").read_text()) if (folder / "photos" / "photos.json").is_file() else sys.exit(f"{name}: no photographs yet: way.py photos {way.id} {name}")
    file = Path(file or folder / f"{name}.blend")
    program = blender or os.environ.get("BLENDER") or shutil.which("blender")
    if not file.is_file() or not program:
        raise SystemExit(f"{file} is not there: way.py blend {way.id} {name}" if program else "there is no program blender: say where it is with BLENDER")
    if not wanted:
        near = sorted((g for g in rows if g["round"]), key=lambda g: g["metre"])
        wanted = [str(g["number"]) for g in near[:: max(1, len(near) // 6)][:6]]
    list_ = places(Line(way, name), rows, wanted)
    with tempfile.TemporaryDirectory(prefix="tile-beside.") as tmp:
        (Path(tmp) / "list.json").write_text(json.dumps([{k: v for k, v in q.items() if k != "g"} for q in list_]))
        how = [*os.environ.get("CIRCUIT_HEAVY", "").split(), program, "-b", str(file), "--python-exit-code", "3", "--python", str(HERE / "blender" / "shoot.py"), "--", tmp, str(Path(tmp) / "list.json"), *map(str, SIZE)]
        r = subprocess.run(how, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            raise SystemExit(f"Blender did not get through: {(r.stdout.strip().splitlines() or ['it said nothing'])[-1]}")
        sheet = Image.new("RGB", (2 * SIZE[0], (SIZE[1] + 24) * len(list_)), "black")
        for i, q in enumerate(list_):
            y = i * (SIZE[1] + 24)
            whole = Image.open(folder / "photos" / q["g"]["whole"])
            sheet.paste(view(whole, np.array(q["g"]["upright"]), q["toward"], q["wide"], SIZE, q["lift"] - 3), (0, y + 24))
            sheet.paste(Image.open(Path(tmp) / f"{q['name']}.jpg"), (SIZE[0], y + 24))
            ImageDraw.Draw(sheet).text((6, y + 3), f"photograph {q['number']}, {q['g']['day'][:10]}, metre {q['metre']:.0f}, {q['off']:+.1f} m from the road's line, looks {q['look']:+.0f} degrees to the right of ahead   |   right: what was built", fill="white", font=photos.font(15))
    out = folder / "beside.jpg"
    sheet.save(out, quality=88)
    print(f"{out}: {len(list_)} photographs and what was built, from the same places. Look at outline, height, colour in light, and at what is missing")
