"""How much a track may hold. For a Blender file hardly anything is in the way. A program that reads the folder of `write` may take less: then CIRCUIT_LIMITS
names a TOML file with other numbers for any of these."""

import os
import tomllib
from pathlib import Path

ALL = 10**9
LIMITS = {
    # How many of each; the smallest or the farthest are left out.
    "areas": ALL, "walls": ALL, "houses": ALL, "trees": 60_000,
    # Of the neighbourhood: pieces, corners of houses, metres of streets.
    "town": {"buildings": ALL, "corners": ALL, "roads": ALL, "road_m": ALL, "water": ALL, "woods": ALL, "trees": 60_000, "yards": ALL},
    "width_m": [1, 60],
    "lap_m": [100, 25_000],  # a longer road goes in tiles, `way.py`
    "across_m": 7000,
    "levels": True,  # the lap's own bridges and tunnels, and a lap that goes over itself; False where the land has one height at each place and the road lies on it
    # So far from the road's edge stand a plain wall and a painted one at least: a wall that a survey found half on the asphalt is beside it.
    "wall_off_m": 0.35, "painted_wall_off_m": 0.35,
    "letters": ALL,  # of one source
}


def read(file):
    """The limits, with those of `file` in place of ours."""
    if not file:
        return LIMITS
    try:
        other = tomllib.loads(Path(file).expanduser().read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SystemExit(f"CIRCUIT_LIMITS: {file}: {e}")
    if odd := (set(other) - set(LIMITS)) | (set(other.get("town", {})) - set(LIMITS["town"])):
        raise SystemExit(f"CIRCUIT_LIMITS: {file}: nobody knows {', '.join(sorted(odd))}")
    return LIMITS | other | {"town": LIMITS["town"] | other.get("town", {})}


MOST = read(os.environ.get("CIRCUIT_LIMITS"))


def why_not(long, wide):
    """Why a lap of this length and width cannot be made, or nothing."""
    (least, most), across = MOST["lap_m"], MOST["across_m"]
    if long < least:
        return f"too short: a lap has at least {least:.0f} m"
    if long > most or wide > across:
        return f"too large: a lap has at most {most / 1000:g} km and is at most {across / 1000:g} km across. A longer road goes in tiles: references/long.md"
    return ""
