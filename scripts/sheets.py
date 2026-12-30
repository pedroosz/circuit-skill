"""look, second half: enlarged pictures along the whole lap with the traced lines on them, for eyes that have no browser. Each is north
up, says its corners in metres, and has a tick every 10 m of the lap; `recipe` lines and corrections are given in the same metres."""

import numpy as np
from PIL import Image, ImageDraw

from fixes import edge
from ground import Grid
from strips import lit


def sheets(found, now, folder, scale=9.0, size=(1500, 1000), step=None):
    """Writes sheets/NNNN.jpg, NNNN the metre of the lap in the middle."""
    x0, y1, cell, w, h = found["above"]
    grid = Grid((x0, y1 - h * cell, x0 + w * cell, y1), cell)
    im = Image.open(folder / "above.png").convert("RGB")
    nodes = now["nodes"]
    n, long = len(nodes), found["lap_m"]
    ends = {s: np.array([edge(q, s) for q in nodes]) for s in "lr"}
    mid = (ends["l"] + ends["r"]) / 2
    wide = np.array(size) / scale
    step = step or 0.75 * wide.min()
    out = folder / "sheets"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    count = max(1, round(long / step))
    for k in range(count):
        i = int(round(k * n / count)) % n
        c = mid[i]
        lo, hi = c - wide / 2, c + wide / 2
        a, b = grid.pixel([lo[0], hi[1]]) + 0.5, grid.pixel([hi[0], lo[1]]) + 0.5
        part = im.transform(size, Image.EXTENT, (*a, *b), Image.BICUBIC)
        part = Image.fromarray(lit(np.asarray(part, "f4"), round(14 * scale)).astype("u1"))  # what lies in the shade is seen too
        draw = ImageDraw.Draw(part)
        at = lambda q: [tuple(p) for p in ((np.asarray(q, float) - [lo[0], hi[1]]) * [scale, -scale]).tolist()]
        for v in np.arange(np.ceil(lo[0] / 10) * 10, hi[0], 10):
            draw.line(at([(v, hi[1]), (v, lo[1])]), fill=(150, 150, 80))
            draw.text(at([(v, hi[1] - 1)])[0], f"{v:.0f}", fill="white")
        for v in np.arange(np.ceil(lo[1] / 10) * 10, hi[1], 10):
            draw.line(at([(lo[0], v), (hi[0], v)]), fill=(150, 150, 80))
            draw.text(at([(lo[0] + 1.2, v + 0.7)])[0], f"{v:.0f}", fill="white")
        for what, colour in (("areas", (127, 176, 255)), ("houses", (255, 160, 32))):
            for t in now[what]:
                draw.line(at(np.r_[t["points"], t["points"][:1]]), fill=colour)
        for t in now["walls"]:
            draw.line(at(t["points"]), fill=(255, 80, 255), width=2)
        if now.get("pit"):
            draw.line(at(now["pit"]["points"]), fill="white")
        for s, colour in (("l", (0, 224, 255)), ("r", (255, 80, 48))):
            q = np.r_[ends[s], ends[s][:1]]
            draw.line(at(q), fill=colour)
            for j in range(n):
                if nodes[j]["k" + s]:
                    e = np.array([q[j - 1] if j else q[n - 1], q[j], q[j + 1]])
                    draw.line(at([(e[0] + e[1]) / 2, e[1], (e[1] + e[2]) / 2]), fill=(255, 224, 64), width=3)
        every = max(1, round(10 * n / long))
        for j in range(0, n, every):
            if ((mid[j] > lo) & (mid[j] < hi)).all():
                draw.line(at([ends["l"][j], ends["l"][j] + 0.12 * (ends["r"][j] - ends["l"][j])]), fill="white")
                if j % (2 * every) == 0:
                    draw.text(at([mid[j]])[0], f"{j * long / n:.0f}", fill="white")
        part.save(out / f"{int(round(i * long / n)):04}.jpg", quality=90)
    print(f"{out}: {count} enlarged pictures along the lap")
