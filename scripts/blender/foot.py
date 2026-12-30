"""How something that is built meets the ground. The ground does not come to the building, the building comes to the ground, as builders do it: a long one on a site
that falls evenly goes with it, every other one is level, as high as the highest ground along its front, so that no door lies in the earth, and stands on a plinth
where the ground falls away. Earth that would stand inside it is dug away. So a yard beside it stays as it is. `write.py` and `make.py` both ask here."""

import numpy as np

LONG = 60.0  # metres: from here on a building steps with its site
SILL = 0.2  # metres: less than that nobody steps or leans for
UNEVEN = 0.3  # metres beside an even fall: a site with more is not one ramp
BEFORE = 0.5  # metres in front of its front: there the ground is asked
POSTS = ("gantry", "wire", "board", "sign", "slope", "pole", "mast", "tree", "shrub", "scrub", "vine", "foot_bridge", "road_bridge", "fence", "debris_fence", "wall_fence")


def has_floor(model, tall):
    """What hangs over the road or stands on posts needs no floor, and neither does what is lower than a door."""
    return tall >= 2.2 and not any(model == p or model.startswith(p + "_") for p in POSTS)


def along(long):
    """Where the ground is asked for along a front so long: metres from its middle."""
    return np.linspace(-long / 2, long / 2, max(3, int(long // 2) + 1))


def floor(heights, long):
    """(height of the floor at the middle of the front, how much it climbs in each metre), out of the ground's heights at `along(long)`."""
    h, s = np.asarray(heights, float), along(long)
    climbs, middle = np.polyfit(s, h, 1)
    if long >= LONG and SILL < abs(climbs) * long and abs(climbs) < 0.1 and np.abs(h - middle - climbs * s).max() < UNEVEN:
        return float(middle), float(climbs)
    # One stone in front of a door does not lift the house.
    return float(np.percentile(h, 90)), 0.0
