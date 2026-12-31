# Making one tile

This page follows one tile of a [long road](long.md) from its cuts to the finished Blender file.

**On this page:** [1. Check the cuts](#1-check-the-cuts) · [2. Lay the road](#2-lay-the-road) · [3. Read what stands there](#3-read-what-stands-there) · [4. Look at photos](#4-look-at-photos) · [5. Build it](#5-build-it) · [6. Compare](#6-compare)

## 1. Check the cuts

`way.py seams` makes a picture of the road at every cut. Every line in it should stand upright. If not, this table says what to do:

| What the picture shows | What it means | What to do |
|---|---|---|
| Lines run slanting or in a bow | A bend changes within the picture | Move the cut |
| A side of the lanes lies on a dark streak or joint | Wheel tracks and joints have no gaps either | Read it by eye, `[[seam]]` |
| An unbroken line in the middle of the lanes | Nobody may change lanes there. The lanes go on beyond it | `[[seam]]` |
| The asphalt is wider on one half | A lay-by, an emergency bay or a taper | Move the cut 100 m |
| Heights missed by more than 3 cm | Something is under the road: a bridge's end, a culvert, a kerb inside the lanes | Move the cut |
| Shadows over an edge line | The line is there, but the program sees half of it | `[[seam]]`. If a tree hides it, move the cut |
| A gantry within 40 m | Both tiles would make it | Move the cut |

### Where the road's own line lies

All distances to the side are counted from this line.

- **Traffic both ways:** the middle between the sides of the lanes.
- **One side of a wide road** (`one_way`): 5.5 m to the right of the inner edge line. Lanes begin and end on the outside, while the inner line goes on. So the road's line does not swing at every slip road.

A carriageway beside the driven one is measured too. It is part of the picture, and its two halves have to meet as well.

### What a cut's file holds

`seams.json` in the tile's folder has one row a metre for each carriageway, from 40 m before the cut to 40 m behind it:

- metre from the cut, place, height, direction
- fall to the right, as a share and not in percent
- the lines with their distance from the middle, the sides of the lanes, the rims of the asphalt

`seam.hold` leads a tile's own road into it over 80 m more, without a corner in slope or bend. `way.py check WAY TILE` compares the finished road with it. Two millimetres are allowed.

## 2. Lay the road

`way.py road WAY TILE` starts from the piece given at one cut. It follows the painted lines to the next cut, window by window. Then it lays a road through them as builders do: straights, even bends, and what eases between them.

The height is one calm surface through the bare ground between the edge lines. On a bridge, the bare ground is the one below, so the laser's points on the deck count instead. In a tunnel, where the laser sees no road, line and height go through evenly from mouth to mouth.

### What it writes

| File | What it holds |
|---|---|
| `road.csv` | One row a metre: metre of the road, place, height, fall to the right, sides of the lanes and rims of the asphalt (metres to the right of the road's line), curvature, which stretch |
| `lines.csv` | What is painted, every ten metres: distance from the road's line, width, share of the length that is painted, brightness compared with the asphalt |
| `road_1.jpg` ... | The photo pulled straight along the finished road |
| `road_1_map_1.jpg` ... | Only with traffic both ways: the photo pulled straight along the open map's line, with a ruler. Red rings show the middle that was found |

### Is it right?

Look at two things:

- **`road_1.jpg`:** every line has to stand upright, from the first metre to the last.
- **The printed distance at the next cut:** that cut was measured by itself. How far the followed lines lie beside it shows how good all the road between is. Some centimetres are normal.

If the paint is lost, the program says so and writes nothing. That happens in bends of less than some hundred metres, in woods over the road, or in a village without edge lines. Such a road needs another way.

### Roads with traffic both ways

These are found in another way (`led.py`). They bend within their own width, the paint ends at every village, and trees hang over them. Following them window by window would lose them.

But the open map has every bend to within a few metres. So the photo is pulled straight along that line. Then both edges are looked for together over the whole length: a white line or the end of the paving on each side, a road's width apart, with a middle that moves calmly.

**It goes wrong where other paving touches the road:** a grey pavement in the shadow of houses, a junction with islands, a turning lane. Then a line in `road_1.jpg` does not stand upright, or the dashes leave the red ones.

To correct it, read the middle off `road_1_map_*.jpg`. Light and dark are pulled far apart there, which helps: a road has two wheel tracks in each lane, a pavement has none. Write it into `NAME.tiles/TILE.middle.toml` and lay the road again:

```toml
[[middle]]  # through the village: a pavement along its left
line = [[1300, -0.8, 2.8], [1340, -0.4, 2.9], [1380, -1.5, 2.6]]   # metre, metres to the right of the map's line, half the road's width
```

**What counts as the middle?** What a driver takes for it. Over a junction, the dashes say it and not the edges. Where a lane is added, the road is as wide as it is there and its middle lies between its edges. The lanes are only paint.

### Where the road leaves or joins a wide road

Here the program has several middles to choose from and jumps between them. The open map also has a corner where the slip road begins, which no real road has. So read the whole stretch by hand:

1. Read the middle every 15 to 35 m. Leave out what lies inside the map's corner.
2. Begin some 40 m before the first cut and end as far behind the last one.
3. On the wide road, keep half way between the outer lines of the lanes that go through at the cut.
4. Go over to the slip road with a smooth step, in 130 to 220 m.
5. Write `smooth = true` beside the line. The places are then joined by an even curve over the ground, and not along the map's line.

While the line goes over, the asphalt reaches far to its other side. Whoever reads the tile writes both rims there by hand.

It is right when every painted line in `road_1.jpg` is upright, and the line has no bend that the road does not have.

### The other carriageway

If the road takes only one of two carriageways, the other one is laid too. It goes from the cut where its traffic comes in to the cut where it goes out.

It is one more stretch of the tile, behind the driven ones (`beside.json`). Its metres are its own: they grow the way its traffic goes, and begin some whole kilometres further on. So a metre always says which of the two is meant. Everything after this treats it like the driven one.

## 3. Read what stands there

The program finds by itself: every painted line, the rims of the asphalt, thin long things such as rails and low walls, and every tree near the road. It cannot know what a thing *is*. A person or an agent has to read that.

1. `way.py along WAY TILE` makes the pictures.
2. `way.py stock WAY TILE` writes a first draft of the list, `WAY.tiles/TILE.toml` beside the recipe.
3. `way.py crossings WAY TILE` lists the [bridges and tunnels](levels.md) and writes down the sure ones. Write down the others first.
4. Read each picture and correct the list. [What to write down](long-entries.md) explains the pictures and every entry.
5. Run `stock` again. It joins your list with the program's finds and draws all of it over the pictures, in `along/`.
6. Go on until every line lies on its thing.

**Read each picture.** A list made from the program's finds alone is wrong at every bay, bridge and side road.

### Share the reading

`way.py desk WAY TILE` cuts the tile into pieces of some 750 m (`--long`) and makes a folder for each:

| In the folder | What it is |
|---|---|
| `TASK.md` | The [reading task](reading.md) with this piece's numbers in it |
| Pictures | 60 m of road each, photo and laser side by side, with a rule on both |
| Photos | Those of this piece, turned into flat views |
| Models | Every model with name and size |
| Lists | The narrow things the laser saw, and the program's draft |
| `check.sh` | Draws what was written over the pictures, in seconds |

Bridges and tunnels are not part of the reading: write them into `TILE.toml` before you share it. A reader needs nothing else, so many can read at once. A small model is enough for most of it. What it writes is mostly right but not complete. So let somebody better look at the drawn pictures afterwards for what is missing.

`--take` brings the files home beside the recipe as `TILE.PIECE.toml`, and `stock` reads them all.

### Notes for the readers

Write down what the first tiles teach about this road: how far apart its boards stand, what a bay always has, which rail stands on banks. `desk` puts these notes into every reader's task.

| File beside the recipe | For |
|---|---|
| `WAY.reading.md` | Roads with a carriageway for each direction |
| `WAY.reading.both_ways.md` | Tiles with traffic both ways, which get these notes instead |

Where hardly any photo shows a road, note what each small dot of the laser mostly is, by its height and place: before a junction, at the first house, at a bus stop.

## 4. Look at photos

`way.py photos` finds open photos taken on this road, and says from which metre each one looks.

**Correct the metre.** The place in a photo's file comes from a car or a phone. It is some metres off and often a second late. Find something that both photo and laser have, such as a gantry, a sign or a bridge's edge. That gives the true metre, and the next photos of the same drive are off by the same.

**Choose one season for the whole road, and write it down.** Two drives have two seasons, and the aerial photo was made in a third. Bare or green trees and brown or green fields depend on it.

## 5. Build it

`way.py blend` works everything out once (`lay.py`) and hands it to Blender as guides, points and outlines (`blender/lay_tile.py`). Move a guide, and rail, paint and land follow.

| Part | How it is made |
|---|---|
| **Land** | Measured ground stays. Beside the asphalt lies a strip that belongs to the road: a hand's breadth in the road's own plane, then down or up to the ground. Between two close carriageways at different heights, the strips meet half way |
| **Land beyond the tile** | It is only there to be seen and to carry its woods. The neighbours make their own |
| **Other ground** | Cut along the land's own folds, so it lies on it without a gap. Streets, paint and arrows are laid from above onto what is below them |
| **Fields and streets** | From the open map, but the photo decides. A track that is green in it is a green track. Asphalt as pale as concrete is bleached. A crop's poles that are not there are left out |
| **Trees** | They stand where the laser saw a crown. Form and colour in the photo give the kind, and the recipe says which models stand for it |
| **Rails** | They follow the road's height, not the bumps of the ground. At a `down` end they go into it. Over a bridge stands the kind with foot plates (`NAME_bridge`), if there is one |
| **Grass** | Along the rim and under the rails (`[grows]`). It hides the edge where asphalt and land meet. Without it, a road looks like a strip of paper |
| **Wind turbines** and other high single things | From the open map, as high as their tags say. Drivers steer by them for minutes on such a road |

### Surface pictures

These lie in the folder `textures/` of the road's own models:

| Name | Lies on |
|---|---|
| `ground_KIND.jpg` | The ground: asphalt, concrete, gravel, meadow, soil, crop |
| `house_wall.jpg`, `house_roof.jpg` | The houses |

`METRES` in `blender/looks.py` says how many metres each picture shows. A kind without a picture gets a plain colour with some noise.

### Missing models

What nobody has made yet is a grey box of the right size. The program lists these boxes. None may be left in the end.

## 6. Compare

`way.py beside` puts a picture of the built road beside each photo, from the same eye. Go through it from the road outwards:

1. the asphalt and its colour
2. paint, rim and rail
3. what stands behind
4. the horizon

Name what differs first. Then correct one thing after the other.
