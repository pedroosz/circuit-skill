"""blend: the written circuit as a Blender file that stays live: splines, points and outlines, from which Geometry Nodes make road, land,
areas, walls, buildings and trees. Needs Blender and no add-on."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from check import as_driven, crown_of, nodes_of

HERE = Path(__file__).resolve().parent


def blend(place, out, blender=None):
    file = place / "map.map.ron"
    if not file.is_file():
        more = ": a track.glb opens in Blender as it is (File, Import, glTF)" if (place / "track.glb").is_file() else ": run 'write' first"
        raise SystemExit(f"{file} is not there{more}")
    program = blender or os.environ.get("BLENDER") or shutil.which("blender")
    if not program:
        raise SystemExit("there is no program blender: install Blender 5.2 or later, or say where it is with --blender FILE")
    out.parent.mkdir(parents=True, exist_ok=True)
    nodes, waves = nodes_of(file)
    line, _ = as_driven(nodes, waves)
    # Blender writes into every file where it lay, where the models came from and whose home it was: all of that is a folder that is gone afterwards.
    with tempfile.TemporaryDirectory(prefix="circuit-blend.") as tmp:
        np.savez(f"{tmp}/road.npz", line=line, crown=crown_of(file))
        shutil.copy(HERE / "blender" / "kit.blend", tmp)
        made = Path(tmp) / out.name
        how = [program, "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(HERE / "blender" / "make.py"), "--"]
        r = subprocess.run([*how, str(place), f"{tmp}/road.npz", f"{tmp}/kit.blend", str(made)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "HOME": tmp})
        told = [s[2:] for s in r.stdout.splitlines() if s.startswith("| ")]
        print("\n".join("  " + s for s in told))
        if r.returncode or not made.is_file():
            bad = next((s[2:] for s in r.stdout.splitlines() if s.startswith("! ")), None)
            if os.environ.get("CIRCUIT_DEBUG"):
                print(r.stdout)
            raise SystemExit(bad or f"Blender did not get through: {(r.stdout.strip().splitlines() or ['it said nothing'])[-1]}. CIRCUIT_DEBUG=1 before the command shows all it said")
        # A file that is only half written must not take the place of a good one.
        half = out.with_name(f".{out.stem}.making.blend")
        try:
            shutil.copyfile(made, half)
            half.replace(out)
        finally:
            half.unlink(missing_ok=True)
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB, opens in Blender, everything inside")
