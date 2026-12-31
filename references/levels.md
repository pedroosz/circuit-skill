# Bridges and tunnels

This page explains how to find every bridge and tunnel of a road, and how to write them down so that they get built. It holds for a circuit and for a [long road](long.md).

**On this page:** [Order of work](#order-of-work) · [1. Find them](#1-find-them) · [2. Read the pictures](#2-read-the-pictures) · [3. Write them down](#3-write-them-down) · [All keys](#all-keys) · [4. Check](#4-check) · [What is guessed](#what-is-guessed) · [Limits](#limits)

![A made-up lap that crosses itself: the bridge from the side, a tunnel's mouth, the inside of the tunnel, and a street's bridge over the road](../images/levels.jpg)

## Order of work

| Step | What you do | Done when |
|---|---|---|
| **1. Find them** | Run `crossings` | You have the list, and the sure ones are written down |
| **2. Read the pictures** | Look at every place marked `?` | You know what each one is |
| **3. Write them down** | One entry for each of those | No line begins with `?` |
| **4. Check** | Build, then drive through every one in pictures | The way is free, and nothing floats |

Do this **after the road is laid** and before you list what stands beside it. Rails, trees and streets depend on where the bridges are.

## 1. Find them

| For | Command |
|---|---|
| A circuit | `circuit crossings NAME`, after `trace` |
| A tile of a long road | `way.py crossings WAY TILE`, after `road` |

The list comes from two sources, because each of them misses some:

- **The open map** knows that there is a bridge, but not exactly where it ends.
- **The laser** sees every deck, but never the inside of a tunnel.

Each line begins with a word:

| Word | Meaning |
|---|---|
| `auto` | The program is sure and wrote the entry by itself |
| `?` | The program is not sure. You have to look at it |
| `ok` | You have an entry for it |
| `small` | A stream that only the map knows, most likely in a pipe. Nothing is needed |

Without a laser survey, the list holds only what the map knows, and nothing is written by itself. Then look the whole lap over in the photo as well.

### What it writes by itself

It is sure when **two signs that know nothing of each other** say the same. One sign alone gets a `?`.

| Entry | Written by itself when |
|---|---|
| `[[bridge]]` | The laser shows both ends, and the map or a second sign in the laser says that there is a bridge |
| `[[over]]` | The laser shows a deck over the road, and the map has a bridge there |
| `[[tunnel]]` | The laser loses the road, and the map has a tunnel there |

These entries stand in a file of their own: `NAME.crossings.toml` beside the recipe, or `TILE.crossings.toml` beside the tile's list.

- **Do not change that file.** Each run of `crossings` writes it anew.
- **To correct an entry,** write your own for the same place, in the recipe or the tile's list. Yours counts, and the program's is left out.
- **To take one out,** write `[[nothing]]` at its place.

For each `?`, the end of the list prints the entry as the program would write it, if it can measure one. Take it as a start, not as an answer.

### What it measures, and how well

| Value | Where it comes from | Look again if |
|---|---|---|
| `along` of a bridge | Where the laser no longer calls the road ground. That is the whole deck, with what lies behind its joints. So it can be some metres longer than from joint to joint | The bridge stands very askew |
| `caps` | How far something lies at the height of the deck beside the asphalt | A sign or a mast stands on the rim |
| `at` | The middle of the deck over the road | Never needed so far |
| `opening` | Where the ground beside the bridge begins to rise. A wall mostly stands there | The bridge ends in a slope and not in a wall |
| `piers` | Only what the laser hit below the deck. It misses many | The opening is wider than 25 m and no pillar is named |

If a survey does not tell decks from ground, the ends of small bridges cannot be seen. Those stay with a `?`.

## 2. Read the pictures

There is one picture for each place, in the folder `crossings`. Look at all with a `?`, and look through the others quickly: a wrong one stands out.

![One place of the list: the photo from above, a cut across the road, and a cut along it](../images/crossing.jpg)

| Part | What it shows |
|---|---|
| **Left** | The photo from above. The road runs straight up. The red lines are where the place begins and ends |
| **Upper right** | A cut across the road |
| **Lower right** | A cut along the road |

In the cuts, brown is ground and white is what stands on it. The red line is the road. The numbers are metres.

### What to look for

| You see | It is | Entry |
|---|---|---|
| A white line over the road | A bridge over it | `[[over]]` |
| The ground drops away under the road, at once | The road is on a bridge | `[[bridge]]` |
| The ground falls away beside the road in a slope | A bank, and no bridge | `[[nothing]]` |
| Ground high over the road, and no road below it | A tunnel | `[[tunnel]]` |
| A hollow on both sides of a bank | A way or stream goes through below | `[[bridge]]` if it can be seen, `[[nothing]]` if it is a pipe |
| A mast or gantry | A thing on the [list](photos.md#3-the-list) | `[[nothing]]` |

### Where it is open

- **Walls:** in the cut across the road, the ground stops where a wall begins. Between two walls the bridge is open.
- **Pillars:** a laser looks from above and hardly sees them. Look for them in a photo from the ground. The bridge's shadow in the photo from above often shows them too.
- **The mouths of a tunnel:** the list prints from where to where the laser loses the road, and how far askew the mouths stand. Take these numbers.

## 3. Write them down

Only those with a `?` are left. Start from the entry that the list proposes, and put it right.

Circuits: in the recipe, `NAME.toml`. Long roads: in the tile's list, `TILE.toml`.

```toml
[[bridge]]                  # the road goes over something
along = [316, 354]          # from metre, to metre
why = "deck from end to end in the cut along the road"

[[over]]                    # something goes over the road
at = [53.7, 0]              # the metre under its middle
opening = [-15, 15]         # open from 15 m left to 15 m right of the road's line
piers = [-8]                # one row of pillars, 8 m to the left
why = "walls in the cut, pillars in photo 12"

[[tunnel]]                  # the road goes through
along = [645, 695]
why = "the laser loses the road between these metres"

[[nothing]]                 # you looked, and there is nothing to build
along = [820, 830]
why = "a pipe, 0.6 m wide"
```

On a circuit, run `trace` again after this. It lays the road through the tunnels and over the bridges. Do that too if `crossings` wrote something by itself: it tells you. Then run `crossings` once more. No line should begin with `?`.

**If a road crosses itself,** write down only the upper piece, as `[[bridge]]`, or the lower one, as `[[tunnel]]`. The other piece needs no entry.

**If a bridge looks like no other,** such as an arch or a truss, use a [model](kit.md) or make one, and put it on the list of things. Then write `[[nothing]]` at its place and say so in `why`.

## All keys

Only the first few are needed. Say more when a photo shows it.

### bridge

| Key | What it does |
|---|---|
| `along` | **Needed.** From where to where the road has no ground of its own |
| `caps` | How far the deck reaches past the asphalt, left and right (`[1, 1]`) |
| `piers` | `[metre, ...]`: a row of pillars at each of these metres of the road and nowhere else. `[]` for none. If left out, one stands about every 32 m, and none on a road below |
| `up_m` | Circuits only: how high the deck is over the road below (6). Only used if the heights do not show it |
| `under` | In words: what goes through below |

### over

| Key | What it does |
|---|---|
| `at` | **Needed.** `[metre, 0]`: the place under its middle |
| `opening` | **Needed.** `[from, to]`: metres to the right of the road's line between which it is open. To the left is minus |
| `piers` | `[metres to the right, ...]`: where it has pillars in between |
| `top_m`, `wide_m` | Needed if no laser saw it: how high its surface is over the road, and how wide it is |
| `turn` | With those two: degrees clockwise, if it does not go square across |

### bridge and over: how they are made

| Key | What it does |
|---|---|
| `deck` | `slab` (a flat plate), `beams` (several beams side by side) or `box` (one hollow beam) |
| `deep_m` | How thick the deck is, with its beams |
| `stands_on` | `columns`, `wall` or `pier` (one thick pillar, for high bridges) |
| `columns` | How many columns stand in a row |

### tunnel

| Key | What it does |
|---|---|
| `along` | **Needed.** From mouth to mouth |
| `shape` | `box` (flat ceiling) or `vault` (round). If left out: `vault` when it is longer than 300 m or more than 12 m deep in the hill |
| `high_m` | From the asphalt up to the ceiling |
| `room` | Metres between asphalt and wall, left and right (`[1, 1]`) |
| `walk_m` | How high the walk beside the asphalt is (0.15) |
| `thick_m` | How thick walls and lid are |
| `turn` | Degrees clockwise by which the mouths stand askew. One number, or one for each end |
| `lights_m` | Metres from lamp to lamp. 0 for none. If left out, lamps hang in tunnels over 60 m |
| `open` | `left`, `right` or `both`: that side is open, as in a gallery on a slope |
| `sill_m`, `columns_m` | With `open`: how high its low wall is (0.9), and how far apart its columns stand (5) |
| `under` | In words: what lies over it |

### nothing

| Key | What it does |
|---|---|
| `along` | **Needed.** From where to where |
| `why` | **Needed.** What is there instead, and in which picture you saw it |

## 4. Check

Look at every one of them from three places: **from the driver's eyes** before it, **from the side**, and **from above**.

| Look at | What goes wrong | Cure |
|---|---|---|
| The way through | Ground, a rail or a tree stands in it | Correct where the opening or the mouth is |
| The ends of a deck | A gap or a step between deck and bank | Correct `along` |
| The ground under a deck | A hump, where the laser took the deck for ground | [`under_bridges`](recipe.md#repairing-the-heights) |
| The walls | They stand in the road below, or hang in the air | Correct `opening` or `along` |
| The pillars | One stands on a road below | Say `piers` |
| The rims of a deck | Nothing that would hold a car | Draw the wall or rail that is there |
| Water | On a long road, a stream ends at a bank. Nothing bridges it there, so it is taken to be in a pipe | If there is a bridge, write it down |
| The hill over a tunnel | The tunnel's back looks out of it | It is lower or flatter than you said: `high_m`, or `shape = "box"` |

## What is guessed

Nobody sees everything from above. Unless you say it, this is a guess, for the entries that the program wrote as well:

- what the deck looks like from below, and how thick it is. It follows from the width and the distance between the pillars
- where the pillars of the road's own bridges stand. Bridges over the road get none that nobody named
- the ground under a deck. It goes on as it is before and behind
- everything inside a tunnel. Line and height go evenly from one mouth to the other
- the railing on a circuit's own bridge, where no wall or rail was drawn

Tell the person who asked which of these you guessed.

## Limits

- **Two pieces at one height** cannot be built, such as a figure of eight with a level crossing.
- **On a circuit, no bridge or tunnel may lie over the start line.** Move `start` in the recipe.
- **Junctions inside a tunnel** cannot be built.
- **One tunnel above another** cannot be built.
