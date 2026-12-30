"""look: one page with the picture from above, everything that was found, and tools to correct it. No server, nothing from outside."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

import strips
from fixes import corrected, drawn
from ground import Grid
from sheets import sheets

WIDEST = 6000  # points of the picture; browsers draw larger ones badly


def look(recipe, folder):
    found = json.loads((folder / "trace.json").read_text())
    now, lost = corrected(found, recipe["corrections"])
    now, _ = drawn(now, recipe)
    for what in lost:
        print(f"correction not used, nothing of that kind is there any more: {what}")
    Image.MAX_IMAGE_PIXELS = 600_000_000
    im = Image.open(folder / "above.png").convert("RGB")
    k = min(1.0, WIDEST / max(im.size))
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=82, optimize=True)
    data = {"name": recipe["name"], "file": recipe["corrections"].name, "found": found, "now": now,
            "picture": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()}
    page = (Path(__file__).parent / "page.html").read_text()
    out = folder / "look.html"
    # "</" would end the script early.
    out.write_text(page.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
    print(f"{out} ({out.stat().st_size / 1e6:.0f} MB): open it in any browser. Its button gives {recipe['corrections'].name}; put that beside the recipe, then `write`.")
    sheets(found, now, folder)
    straight(recipe, folder, now)


def straight(recipe, folder, now):
    """The strips: the photo pulled straight along the lap, with what was read off it, or the machine's guess where a barrier stands as long as nothing was."""
    file = folder / "photo.npz"
    if not file.is_file() or float((p := np.load(file))["cell"]) > 0.7:
        return
    grid, rgb = Grid(p["box"], float(p["step"]), float(p["cell"])), p["rgb"].astype("f4")
    way = strips.way_of(now["nodes"])
    got, now = strips.read_off(recipe), strips.onto_map(now, recipe)
    lines = []
    if "rail" in got:
        lines = [(w["kind"], strips.SHOWN.get(w["kind"], "white"), w["points"]) for w in now["walls"]]
    else:
        for side, (off, sure) in strips.rails(grid, rgb, way).items():
            for a in range(0, len(off) - 20, 50):
                k = np.arange(a, min(a + 51, len(off)))
                lines.append((f"? {100 * sure[k].mean():.0f}", (0, 255, 0) if sure[k].mean() > 0.9 else (255, 165, 0), strips.spot(way, "left" if side < 0 else "right", [[i, off[i]] for i in k[::5]])))
    if "ground" in got or "pit" in got:
        lines += [(f"{a.get('name', '')} {a.get('colour') or a['kind']}", (127, 176, 255), np.r_[a["points"], a["points"][:1]]) for a in now["areas"]]
    out = strips.sheets(grid, rgb, way, folder, lines)
    print(f"{out}: the photo pulled straight along the lap, {strips.ROW} m a picture. Barriers, run-off and pit lane are read off here into {recipe['file'].with_suffix('.strips.toml').name}: references/corrections.md, \"Read off the strips\"")
