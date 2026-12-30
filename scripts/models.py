"""models: the things by which one knows a place, each written as a small text file, made low-poly in Blender and laid beside its photographs.

    recipes/ID.models/NAME.py   ->   for-blender/ID/models.blend, models.json (their sizes)  and  FOLDER/models/NAME.jpg

A model file has a few constants, SIZE, FROM (where each size comes from), PHOTOS (numbers in photos.json; of a picture that looks all round also
which way: (12, 90) or (12, 90, 60, 5), as `photos.py turn` takes them), REPEAT for a piece of a row, NEAR (metres from which it is seen: 5 beside the road, 30 a building, 8 a tree), KINDS for several of one form, and `def make(b)`; `b` is the builder in
blender/shapes.py. How: ../references/photos.md.

    models.py kit [NAME ...]    puts the models of blender/models into the box of models, kit.blend; all others in it stay as they are"""

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
KIT = HERE / "blender" / "kit.blend"
MOST = (4000, 1500)  # triangles of the best and of the simpler one of a thing beside the road; a file may say its own MOST and why; more is said, not refused
SEEN = ("corner", "front", "side", "above", "middle")
SMALL = (641, 650, 1278, 1020)  # where a sheet has its picture from the front, without the word over it: for a list of all models


def constants(file):
    out = {}
    for n in ast.parse(file.read_text(), str(file)).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    return out


def photo(folder, which):
    """A picture of photos.json by number; of one that looks all round the wanted way."""
    from allround import view

    number, *way = which if isinstance(which, (list, tuple)) else (which,)
    file = folder / "photos" / "photos.json"
    g = next((g for g in (json.loads(file.read_text()) if file.exists() else []) if g["number"] == number), None)
    if g is None:
        return None
    if g["round"] and way:
        toward, wide, lift = (*way, 90, 0)[:3] if len(way) < 3 else way[:3]
        return view(Image.open(folder / "photos" / g["whole"]), np.array(g["upright"]), g["way"] - (g["turn"] or 0) - g["add"] + toward, wide, (1000, 700), lift)
    return Image.open(folder / "photos" / g["file"]).convert("RGB")


def sheet(out, name, told, c, pictures, folder):
    from photos import font

    w, h = 640, 396
    shots = [(which, photo(folder, which)) for which in (c.get("PHOTOS") or [])[:8]] if folder else [(p.name, Image.open(p).convert("RGB")) for p in sorted((out / "photos").glob(f"{c.get('LIKE', name)}*.jpg"))[:8]]
    shots = [(k, p) for k, p in shots if p is not None]
    rest = max(0, len(shots) - 2)
    im = Image.new("RGB", (3 * w, 626 + 2 * h + -(-rest // 3) * 430), "black")
    d, big, small = ImageDraw.Draw(im), font(19), font(14)
    b, m = told["best"], told["middle"]
    size = " x ".join(f"{q - p:.1f}" for p, q in zip(b["low"], b["high"]))
    d.text((8, 4), f"{name}   {size} m   {b['triangles']} triangles, simpler {m['triangles']}" + (f"   a piece of a row, {told['repeat']:g} m" if told["repeat"] else "") + "   person 1.75 m, rule " + ("1 m" if b["high"][0] - b["low"][0] < 30 else "5 m"), fill="white", font=big)

    def put(p, x, y, wide, high, say, colour="yellow"):
        p = ImageOps.contain(p, (wide - 2, high - 2), Image.LANCZOS)
        im.paste(p, (x + (wide - p.width) // 2, y))
        d.text((x + 8, y + 6), say, fill=colour, font=small)

    # The model as it is seen from the road beside the best photograph of the real one: the two that have to be alike.
    put(Image.open(pictures / f"{name}.road.jpg"), 0, 30, 960, 596, f"the model from {told['near']:g} m", "black")
    if shots:
        put(shots[0][1], 960, 30, 960, 596, f"photo {shots[0][0]}")
    for k, s in enumerate(SEEN):
        put(Image.open(pictures / f"{name}.{s}.jpg"), w * (k % 3), 626 + h * (k // 3), w, h, {"corner": "from a corner", "middle": "the simpler one"}.get(s, s), "black")
    for k, (which, p) in enumerate(shots[1:], 5):
        put(p, w * (k % 3), 626 + (h * (k // 3) if k < 6 else 2 * h + 430 * (k // 3 - 2)), w, h if k < 6 else 430, f"photo {which}")
    im.save(out / f"{name}.jpg", quality=88)


def run(how, files, target, out, folder, blender=None):
    """Lets Blender make them; `target` is the .blend, `out` the folder for the sheets. Gives how many have a fault."""
    program = blender or os.environ.get("BLENDER") or shutil.which("blender")
    if not program:
        raise SystemExit("there is no program blender: install Blender 5 or later, or say where it is with --blender FILE")
    out.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    # As in blend.py: Blender writes the folder it works in into the file, so that is one that is gone afterwards.
    with tempfile.TemporaryDirectory(prefix="circuit-models.") as tmp:
        tmp = Path(tmp)
        (tmp / "files").mkdir()
        (tmp / "pictures").mkdir()
        shutil.copy(KIT, tmp / "kit.blend")
        for f in files:
            shutil.copy(f, tmp / "files")
        for t in {f.parent / "textures" for f in files}:
            if t.is_dir():
                shutil.copytree(t, tmp / "files" / "textures", dirs_exist_ok=True)
        made = tmp / target.name if target.name != "kit.blend" else tmp / "new.blend"
        r = subprocess.run([program, "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(HERE / "blender" / "shelf.py"), "--", how, str(tmp / "kit.blend"), str(made), str(tmp / "pictures"), *[str(tmp / "files" / f.name) for f in files]],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "HOME": str(tmp), "PYTHONDONTWRITEBYTECODE": "1"})
        if r.returncode or not made.is_file() or os.environ.get("CIRCUIT_DEBUG"):
            print(r.stdout[-6000:])
        if r.returncode or not made.is_file():
            raise SystemExit("Blender did not get through, see above")
        told, bad = json.loads((tmp / "pictures" / "models.json").read_text()), 0
        for f, name in [(f, name) for f in files for name in constants(f).get("KINDS") or [f.stem]]:
            t, c = told[name], constants(f)
            if "error" in t:
                bad += 1
                print(f"  {name}: NOT MADE, {t['error']}")
                continue
            b, m = t["best"], t["middle"]
            size = [q - p for p, q in zip(b["low"], b["high"])]
            faults = list(dict.fromkeys(b["faults"] + m["faults"]))
            if c.get("SIZE") and name == f.stem and any(abs(p - q) > max(0.3, 0.06 * q) for p, q in zip(size, c["SIZE"])):
                faults.append(f"it is {' x '.join(f'{v:.1f}' for v in size)} m, its SIZE says {' x '.join(f'{v:g}' for v in c['SIZE'])}")
            if not -0.7 <= b["low"][2] <= 0.05:
                faults.append(f"its foot is at {b['low'][2]} m, not at 0")
            if folder and not c.get("PHOTOS") and not c.get("WHY"):
                faults.append("it names no PHOTOS and no WHY")
            most = c.get("MOST", MOST)
            faults += [f"{n} triangles, more than {k}" for n, k in ((b["triangles"], most[0]), (m["triangles"], most[1])) if n > k]
            bad += bool(faults)
            print(f"  {name}: {' x '.join(f'{v:.1f}' for v in size)} m, {b['triangles']} triangles, the simpler one {m['triangles']}" + "".join(f"\n    LOOK AT IT: {s}" for s in faults[:8]) + (f"\n    and {len(faults) - 8} more" if len(faults) > 8 else ""))
            sheet(out, name, t, c, tmp / "pictures", folder)
        (out / "models.json").write_text(json.dumps(told, indent=1))
        # Left, back, right, front, height, length in a row: the layout levels the land under the models by it. The box of models keeps all that it had.
        note = target.with_suffix(".json")
        sizes = json.loads(note.read_text()) if how == "kit" and note.is_file() else {}
        sizes |= {n: [round(float(v), 2) for v in (*t["best"]["low"][:2], *t["best"]["high"], t["repeat"] or 0)] for n, t in told.items() if "error" not in t}
        sizes_said = ("{\n" + ",\n".join(f"  {json.dumps(n)}: {json.dumps(v)}" for n, v in sorted(sizes.items())) + "\n}\n")
        half = target.with_name(f".{target.stem}.making.blend")
        try:
            shutil.copyfile(made, half)
            # The file itself is packed; its unpacked twin is looked through for folders of this machine.
            whole = (tmp / "pictures" / "plain.blend").read_bytes()
            if any(w in whole for w in (b"/home/", b"/Users/", str(Path.home()).encode())):
                raise SystemExit("the file holds the path of a home folder; not taken")
            half.replace(target)
            note.write_text(sizes_said)
        finally:
            half.unlink(missing_ok=True)
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB; look at {out}/*.jpg: is each like its photographs?")
    return bad


def models(recipe, folder, place, blender=None):
    files = sorted(recipe["file"].with_suffix(".models").glob("*.py"))
    if not files:
        raise SystemExit(f"{recipe['file'].with_suffix('.models')} has no model file. How to write one: references/photos.md, \"Model it\"")
    if bad := run("own", files, Path(place) / "models.blend", folder / "models", folder, blender):
        print(f"{bad} have something to look at")


if __name__ == "__main__":
    if sys.argv[1:2] != ["kit"]:
        raise SystemExit(__doc__)
    all_ = sorted((HERE / "blender" / "models").glob("*.py"))
    run("kit", [f for f in all_ if not sys.argv[2:] or f.stem in sys.argv[2:]], KIT if not os.environ.get("KIT_TO") else Path(os.environ["KIT_TO"]), Path(os.environ.get("CIRCUIT_WORK", "~/.cache/circuit-work")).expanduser() / "kit", None)
