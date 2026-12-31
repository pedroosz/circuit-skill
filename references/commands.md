# Commands

This page lists every command and explains the order they go in. To make your first track, begin with [Getting started](start.md) instead.

**On this page:** [How a track is made](#how-a-track-is-made) · [All commands](#all-commands) · [When something is not ready](#when-something-is-not-ready) · [After a change](#after-a-change) · [Folders](#folders) · [What you may edit](#what-you-may-edit) · [What it cannot do](#what-it-cannot-do) · [Tests](#tests)

## How a track is made

There are three steps before anything is built. Each one needs the step before it.

| Step | Commands | Done when |
|---|---|---|
| **1. Gather** | `new`, `fetch`, `photos` | The data for the place is there |
| **2. Read the road** | `trace`, `crossings`, `look` | Road, bridges, pit lane and barriers are right |
| **3. Take stock** | `models` | Everything beside the road is on a list |

Then `circuit build NAME` makes the Blender file. It waits until all three steps are done. To see a rough version sooner, add `--anyway`.

## All commands

Run them in a folder of your own, because everything lands there. `NAME` is a name you choose for the track.

**Gather**

| Command | What it does |
|---|---|
| `circuit new NAME --at=LAT,LON --name "My Track"` | Looks what data exists at that point and writes `recipes/NAME.toml` |
| `circuit fetch NAME` | Downloads the data: 20 seconds to some minutes, 0.1 to 0.5 GB |
| `circuit photos NAME` | Finds open photos taken from the ground. `--ask "PLACE grandstand; PLACE pits"` searches for more |

**Read the road**

| Command | What it does |
|---|---|
| `circuit trace NAME` | Finds the road and what lies beside it, in half a minute. Prints the places it is unsure of |
| `circuit crossings NAME` | Lists every bridge and tunnel of the lap, with a picture of each. Writes down the sure ones by itself. See [Bridges and tunnels](levels.md) |
| `circuit look NAME` | Makes `look.html`, a page to correct the result on. Also makes pictures of the whole lap in `sheets/` and `strips/` |

**Take stock**

| Command | What it does |
|---|---|
| `circuit models NAME` | Builds your own models from `recipes/NAME.models` and shows each beside its photos. Needs Blender 5 |
| `circuit ready NAME` | Lists what is still open in each step. Run it any time, it changes nothing |

**Build**

| Command | What it does |
|---|---|
| `circuit build NAME` | Makes `NAME.blend` in the work folder, or `--out FILE`. Needs Blender 5, no add-on |

### Picking the right track

The point you give to `--at` picks the track, so put it on the road. If it lies on no road, `new` takes the longest lap within 3 km.

`new` also lists every other track nearby, each with a place. To get one of those, delete the recipe and give that place to `--at`.

### What `build` does

`build` runs four parts, one after the other. You can also run a part by itself. To test a small correction, run `write` and then `check`.

| Part | What it does |
|---|---|
| `circuit write NAME` | Puts road, ground and everything beside the road together |
| `circuit check NAME` | Compares the finished road and ground with the data. If something is wrong, `build` stops here |
| `circuit tint NAME` | Takes the land's colours from the photo |
| `circuit blend NAME` | Makes the Blender file |

### What `check` looks at

- Is the ground even, at the right height, and joined to the road?
- Does paved ground end at its walls?
- Do the road's edges run evenly, and do they match the photo?
- With a laser survey: do height and bank match the laser's points? `--at 2300,2620` draws that stretch of the lap.
- Without one: is the road even?

## When something is not ready

`circuit ready NAME` checks these points:

| Step | What it wants |
|---|---|
| 1 gathered | Heights |
| | A photo from above that covers the lap, with cells of 1.2 m or finer |
| | Houses, streets and woods nearby |
| | Photos from the ground |
| 2 parsed | A road width that does not jump |
| | A pit lane that joins the road at both ends, has no corner and has nothing standing in it |
| | Nothing lying or standing on the road, and no outline that crosses itself |
| | A barrier on both sides of every metre, or your word that there is none |
| | An entry for every bridge and tunnel |
| 3 inventory | A model, a photo and a size for every thing, and how the size was measured |
| | Which barrier stands along every metre, and which trees grow where |
| | Your own models built |

### If reality really looks wrong

Sometimes `ready` complains about something that is true. Then add an excuse to the recipe, with a reason that others can check:

```toml
[[excuse]]
what = "barrier"          # the first word of the line that `ready` prints
side = "left"             # if the line names a side
along = [1200, 1450]      # metres of the lap, if the line names them
why = "open field, nothing stands there; photographs 41, 42"
```

Two things cannot be excused: something standing on the road or in the pit lane, and an outline that crosses itself.

## After a change

| You changed | Begin again at |
|---|---|
| A setting in the recipe | `trace` |
| The data source, or which `lap` to take | `fetch` |

Your corrections are stored by place, so they survive a new `trace`. If one no longer fits, the tool names it. `fetch` keeps the laser points as long as laser, place and lap stay the same.

If a picture server does not answer, `fetch` says so at each new try and gives up after about two minutes. Try again later, or take `[photo]` out of the recipe and go on without it.

Every problem ends in one sentence. To see where in the program it happened, put `CIRCUIT_DEBUG=1` before the command.

## Folders

| What | Usual place | Change it once | Change it for good |
|---|---|---|---|
| Recipes | `recipes/` | | `CIRCUIT_RECIPES` |
| Downloads and pictures | `~/.cache/circuit-work/` | `--work FOLDER` | `CIRCUIT_WORK` |
| The Blender file | the work folder | `--out FILE` | |
| The Blender program | `blender` | `--blender FILE` | `BLENDER` |

## What you may edit

**Edit these:** the recipe, your corrections and your lists. They all lie in `recipes/`.

**The Blender file** is made new by every `build`. If you change it by hand, work on a copy.

## What it cannot do

- **A lap that crosses itself at one height.** On a bridge or in a tunnel it can be built: see [Bridges and tunnels](levels.md).
- **A bridge or tunnel over the start line.** Move `start` in the recipe.
- **Laps under 100 m or over 25 km**, or more than 7 km across. Longer roads go in tiles, with `way.py`: see [Long roads](long.md).
- **Bumps under 5 cm** are smoothed away, because the laser cannot measure them reliably.

Tents, lorries and temporary stands from the day of the flight may show up. Look for them.

## Tests

| Command | What it does |
|---|---|
| `python test_parts.py` | Tries the small parts by themselves, in seconds |
| `python test.py` | Runs those first, then makes up a small track, pretends to survey it and checks every step. A few minutes, no internet |

The Blender part only runs if Blender 5 is installed. The test says so if it is skipped.
