# Long roads

This is for roads longer than about 20 km. It is **experimental**: it has been tried on one road.

A lap of a few kilometres is one map, made by one worker. A road of fifty or a hundred kilometres is too much for that. So `scripts/way.py` cuts it into **tiles**. Each tile is a piece of work of its own, and two workers who never talk to each other still make two sides that fit.

**On this page:** [How it works](#how-it-works) · [Order of work](#order-of-work) · [Commands](#commands) · [Putting it all together](#putting-it-all-together)

**More pages:**

- [Making one tile](long-tile.md): from the cut to the finished Blender file
- [What to write down](long-entries.md): every entry of a tile's list
- [The long road's recipe](long-recipe.md): every setting

[Words used here](words.md#long-roads-only) explains tile, cut, stretch and rim.

## How it works

**What two tiles share is settled first.** That is one line with one running metre, one flat map, one grid for the ground, and the road itself at each cut. Every worker takes these as they are. A seam repaired afterwards has to be repaired by two people, again and again.

**The map is the survey's own.** Its squares and points stay as they came. So a height is the same number in two tiles, because it is the same number in the file. Only the zero moves: by whole kilometres for the road, by whole hundreds of metres for a tile.

**What runs side by side is one tile.** That covers two carriageways, a road that crosses itself, or a junction passed twice. Whoever makes one has to see the other. A cut goes through all of them at right angles.

**A place belongs to the nearest metre of road.** The tile that has that metre has the place. So nothing is made twice or forgotten. A thing that stands across a border goes to the tile its middle is in.

**One page, one folder, one name on the board.** A worker finds everything about the tile in one place. The first who takes a tile has it.

### Where to cut

Cut where nothing happens:

- a straight or an even bend
- the same lanes before and after
- no side road, bridge or house, and no tree over the edge

Forty metres on each side belong to the cut. Nobody changes them, so nothing may be there that somebody has to make.

The open map knows junctions, bridges and lanes. It does not know lay-bys, gantries, where a slip road's asphalt begins, or a tree over the edge line. So look at the pictures. Then name a better place in the recipe (`cuts`), or a stretch to stay away from (`[[keep]]`).

### Why the cuts fit

A cut is measured from far more than the cut itself. Paint and heights over sixty metres on each side are drawn onto one even run of road. The mean of a thousand points is right to a centimetre, where a single one is not.

The picture shows whether it worked: every line stands upright, and none is missing.

## Order of work

1. **Make one tile completely,** up to where it is used: read, built and looked at. Take the hardest kind that the road has often, such as one with a junction. Most of what your notes will say is found here.
2. **Make its neighbour, and look at the two together.** Only this shows whether cuts, borders and names fit.
3. **Make one tile of each other kind of road.** A motorway tile teaches nothing about a village. Each kind gets its own notes and models.
4. **Then go stretch by stretch.** Plain tiles go fast, and one worker takes several in a row. The best eyes go to junctions, towns and surprises.

Three habits save work:

- **Put what you learn into the notes or the program at once.** A fault repaired by hand comes back in thirty tiles.
- **Make a shared model once,** before the tiles that need it are built. Look first whether somebody else has it.
- **Small, cheap models can do the reading** if a measured try on a finished tile shows that they find what is there.

## Commands

`WAY` is the road's recipe, `TILE` the name of a tile. Run them with `python scripts/way.py`.

**For the whole road, once**

| Command | What it does |
|---|---|
| `way.py gather WAY` | Gets the open map and the terrain along the whole road |
| `way.py split WAY` | Makes the tiles and the cuts |
| `way.py seams WAY` | Measures the road at every cut and makes a picture of each. Look at all of them |
| `way.py look WAY --from A --to B` | Shows the road pulled straight, to find a better place for a cut |

**For one tile, in this order**

| Command | What it does |
|---|---|
| `way.py take WAY TILE --who NAME` | Puts your name on the tile. `done` says it is finished, `leave` gives it back |
| `way.py fetch WAY TILE` | Gets what the tile is made of. Writes `TILE.md`, the page its worker reads first |
| `way.py road WAY TILE` | Draws the tile's road after its own paint, from one cut to the next |
| `way.py crossings WAY TILE` | Lists every [bridge and tunnel](levels.md) of the tile, with a picture of each. Writes down the sure ones by itself |
| `way.py along WAY TILE` | Pulls photo and laser straight along that road, and shows what the program finds |
| `way.py desk WAY TILE` | Cuts the tile into pieces for readers, a folder each. `--take` brings home what they wrote |
| `way.py stock WAY TILE` | Joins the program's finds with the readers' lists, and draws it all over the pictures |
| `way.py blend WAY TILE` | Makes the live Blender file |
| `way.py beside WAY TILE` | Puts photos beside what was built, from the same places |

**Help along the way**

| Command | What it does |
|---|---|
| `way.py photos WAY TILE` | Finds open photos taken on that road |
| `way.py like WAY TILE --at METRE,RIGHT` | Finds whatever looks from above like the thing at that place: grates, lids, slabs |
| `way.py models WAY` | Makes the models that only this road has |

**To keep an overview**

| Command | What it does |
|---|---|
| `way.py map WAY` | Shows all tiles in one picture: free, taken, done |
| `way.py check WAY` | Tests whether it all holds. With a `TILE`, compares its road with the cuts |
| `way.py whole WAY` | Links every built tile in one Blender file |

## Putting it all together

`way.py whole` links every tile's file at its place. The file opens with the roads alone. Land, houses and things of some tiles wait for a tick in the outliner, and so do their trees.

Use these ticks, and do not make a view layer for each part. Blender keeps the geometry of every view layer you once looked at, and after a few the memory is full.

If you build a tile again, it is new in this file too. Make the file again only when tiles are added.
