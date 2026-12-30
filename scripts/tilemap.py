"""The tiles of a long road, drawn: whose ground is whose, where the cuts are, and which tiles are free, taken or done."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from way import Owner, length

BACK = (24, 27, 31)
# Neighbours differ a little in brightness, so that one sees where one ends; the colour says how far it is.
FREE, TAKEN, DONE = ((74, 92, 112), (92, 113, 137)), ((176, 124, 44), (201, 146, 62)), ((62, 128, 84), (80, 152, 102))


def draw(way, size=2000):
    tiles, owner = way.tiles(), Owner(way)
    edge = way.land * 2.5
    lo, hi = way.points.min(0) - edge, way.points.max(0) + edge
    cell = float((hi - lo).max() / size)
    w, h = np.ceil((hi - lo) / cell).astype(int)
    x, y = lo[0] + (np.arange(w) + 0.5) * cell, hi[1] - (np.arange(h) + 0.5) * cell
    k = owner.of(np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)).reshape(h, w)
    state = [json.loads(f.read_text()) if (f := way.folder / "board" / f"{t['id']}.json").is_file() else None for t in tiles]
    shade = np.array([(FREE if b is None else DONE if b["done"] else TAKEN)[i % 2] for i, b in enumerate(state)] + [BACK], "u1")
    im = Image.fromarray(shade[k])
    d = ImageDraw.Draw(im)
    at = lambda p: tuple(((np.asarray(p) - [lo[0], hi[1]]) * [1, -1] / cell).tolist())
    font = ImageFont.load_default(size=max(size // 50, 12))
    d.line([at(p) for p in way.points], fill=(245, 245, 245), width=max(size // 500, 2), joint="curve")
    for c in json.loads(way.tiles_file.read_text())["seams"]:
        q, a = np.array(c["at"]), np.array(c["ahead"])
        side = np.array([a[1], -a[0]]) * way.land * 0.45
        d.line([at(q - side), at(q + side)], fill=(255, 92, 72), width=max(size // 500, 2))
    # A name stands beside its ground, as near to the middle of its road as nothing else lies there.
    free, put = np.pad(k < 0, 60, constant_values=False), []
    for i, t in enumerate(tiles):
        name = t["id"].lstrip("t").lstrip("0")
        tall = font.size * 0.75
        a, b = max(t["road"], key=lambda r: length(way, *r))
        best = None
        for part in np.linspace(0.05, 0.95, 37):
            m = a + part * length(way, a, b)
            q, u = way.at(m), way.heading(m, 100)
            for side in (-1, 1):
                for far in (1.0, 1.4, 1.9):
                    c = np.array(at(q + side * np.array([u[1], -u[0]]) * (way.land * far + tall * cell)))
                    x0, y0 = np.round(c - tall).astype(int) + 60
                    x1, y1 = np.round(c + tall).astype(int) + 60
                    if min(x0, y0) < 0 or not free[y0 : y1 + 1, x0 : x1 + 1].all() or any(np.abs(c - p).max() < 2.4 * tall for p in put):
                        continue
                    cost = abs(part - 0.5) + far - 1
                    if best is None or cost < best[0]:
                        best = cost, c
        c = best[1] if best else np.array(at(way.at((a + length(way, a, b) / 2) % way.long)))
        put.append(c)
        d.text(tuple(float(v) for v in c), name, font=font, fill=(255, 255, 255), anchor="mm")
    file = way.folder / "tiles.png"
    im.save(file)
    print(f"{file}: {len(tiles)} tiles, {sum(b is None for b in state)} free, {sum(b is not None and not b['done'] for b in state)} taken, {sum(b is not None and bool(b['done']) for b in state)} done; one point is {cell:.0f} m")
