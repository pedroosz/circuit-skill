# Getting started

**On this page:** [What you need](#what-you-need) · [Install](#install) · [Make your first track](#make-your-first-track) · [Make it good](#make-it-good) · [How good will it be?](#how-good-will-it-be) · [Limits](#limits) · [Run the tests](#run-the-tests)

New words such as *recipe*, *trace* or *strip* are explained in [Words used here](words.md).

## What you need

- Python 3.11 or later
- Blender 5.0 or later (tested with 5.2 on Linux)
- An internet connection and up to 0.5 GB of disk space per track

## Install

**For an agent.** With Claude Code, clone it into your skills folder:

```sh
git clone https://github.com/pedroosz/circuit-skill ~/.claude/skills/circuit
```

Then ask for a place: "Model the race track at 47.123, 8.456 in Blender." Other agents can start from [SKILL.md](../SKILL.md). [Using it with agents](agents.md) says more.

**To run it yourself:**

```sh
git clone https://github.com/pedroosz/circuit-skill
python -m venv venv && . venv/bin/activate
pip install -r circuit-skill/scripts/requirements.txt
alias circuit="python $PWD/circuit-skill/scripts/circuit.py"
```

## Make your first track

This makes a first rough version and takes a few minutes. Give it a point on the track and a name of your own:

```sh
circuit new my_track --at=47.123,8.456 --name "My Track"   # find the track and the data for it
circuit fetch my_track                                     # download the data
circuit trace my_track                                     # find the road and what stands beside it
circuit look my_track                                      # make a page to check and correct the result
circuit build my_track --anyway                            # make the Blender file
```

The last line it prints says where the Blender file is.

## Make it good

`--anyway` skips the quality checks. For a good result, leave it out and work through what is missing:

1. `circuit ready my_track` lists what is still open, such as the pit lane, barriers or photos of the place.
2. [Reading and correcting](corrections.md) explains how to fill those gaps.
3. `circuit build my_track` compares the finished road with the data. If all is well, it makes the Blender file.

## How good will it be?

That depends on the open data for the place:

| Data available | Result |
|---|---|
| Laser survey, ideally with an aerial photo | Road shape, height and banking are measured, and so are most walls, trees and buildings |
| Aerial photo and a fine height model | Road, height and banking are measured; walls and trees are read off the photo |
| Satellite picture and coarse heights | Road and run-off are about right; hills are rough |
| OpenStreetMap only | A line with a guessed width and rough hills |

[Finding data](data.md) shows where to look for something better.

## Limits

- A track can cross itself on a bridge or in a tunnel, but not at one height. See [Bridges and tunnels](levels.md).
- Without a laser survey, barriers and trees have to be added by you or your agent.
- Roads longer than about 20 km are split into tiles. This is **experimental**: it has been tried on one road, and roadside models such as signs and lamps are not included. See [Long roads](long.md).

## Run the tests

`python scripts/test.py` tries everything on a made-up track. It takes a few minutes and needs no internet.
