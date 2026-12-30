# Photos and models

A photo from above shows where things are. Only a photo from the ground shows what they are: how high, how many rails, which trees. This page takes you from finding such photos to finished models.

You end up with three things:

| Result | What it is |
|---|---|
| `PLACE.md` | What the photos show, stretch by stretch |
| `recipes/ID.things.toml` | The same as a list that the program reads |
| `recipes/ID.models/` | Your own models of what people know the place by |

**The photos are for looking only.** Do not trace them, cut them into textures, or copy logos, writing or names from them. They stay in the work folder and never go into the Blender file.

**On this page:** [1. Fetch](#1-fetch) · [2. Look, and write it down](#2-look-and-write-it-down) · [3. The list](#3-the-list) · [4. Model it](#4-model-it)

## 1. Fetch

Run this after `trace`, or at least after `fetch`:

```sh
circuit.py photos RECIPE --ask "words; other words"
```

It searches Wikimedia Commons, Panoramax and Openverse. It also searches Mapillary and Flickr if `MAPILLARY_TOKEN` or `FLICKR_API_KEY` is set.

Everything lands in `WORKFOLDER/photos`:

| File | What it holds |
|---|---|
| `photos.json` | Number, page, author, licence, day, place, metre of the lap and side of every photo |
| `sheet_lap_*.jpg`, `sheet_photos_*.jpg` | Overview pictures |

New words add to the collection. A photo keeps its number.

The first time takes some minutes, because Commons answers only ten questions a minute to strangers. Setting `CIRCUIT_AGENT="name/1 (address)"` says who you are and is faster.

### What to search for

Search in the country's language and in English, one thing at a time:

- "PLACE grandstand", "PLACE tribune", "PLACE paddock", "PLACE pit building", "PLACE start finish"
- the names of its bends
- "PLACE aerial", "PLACE track walk", "PLACE marshal"

Races mostly show cars. Track walks, cycling days, building sites and museums show the place. Openverse answers only ten questions a day without a key, so choose well.

**Check the date.** Stands and barriers are rebuilt every few years. Take the newest photo, and compare its date with the aerial picture.

### 360-degree photos are the best

Somebody rode round with a camera, and every 50 m you see both sides. `sheet_lap_NNNNN.jpg` shows left, ahead and right, one below the other.

To cut one view out of such a photo:

```sh
python scripts/photos.py turn WORKFOLDER 57 90 60 5
```

That takes photo 57 and looks 90 degrees to the right of the driving direction, 60 degrees wide, 5 degrees up.

**How exact is it?** Directions are right within about 10 degrees, and "up" within 5. That is enough to say what stands where. It is too little to read a height from one photo. Use the road's edge as your measure, or two photos of the same thing.

If the sheet's head line says "the direction is only what the camera said", left and right may be swapped. Compare with the view from above.

### If you find little

Search the web yourself with the same words. Also try:

- the track's own page
- papers about a rebuilding
- architects and stand builders, who give sizes
- spectators' pictures from their seats
- onboard videos, which show barriers well

Look, then write down what you saw and the address. Do not save the picture into the track. Use no pictures from games.

## 2. Look, and write it down

Go through **all** lap sheets in order, with the strips from above beside them. For each stretch where nothing changes, write a few lines into `PLACE.md`:

```text
## 1150 to 1420 m, up the hill
left:  steel, 3 rails, high fence on posts behind it; run-off painted in stripes, about 10 m.   photos 41, 42, 44
right: tyre wall with belts, red and yellow by turns, steel behind it, 12 m.                     photos 41, 43
kerbs: red and yellow. trees: spruce 25 m close behind the fence on the right, birch and maple on the left. stand 0 to 130 m from the bend, right.
```

### What to note

| Look at | Note |
|---|---|
| **Barrier** | Steel (two or three rails?), concrete (plain, white, with a foot?), tyres (bare or with a belt, which colours, how long each?), plastic blocks, earth bank, or nothing. What stands behind it? |
| **Fence** | None, wire on posts, or a high one that leans in. On the wall or behind it? Green cloth? |
| **Distance** | Metres from the road's edge. Better from above. The photo shows what lies between: grass, asphalt, paint or gravel |
| **Kerbs** | Which colours in which order, flat or high, green or grey behind |
| **Trees** | Kinds, height, how near and how dense. What grows below them? A wood's edge has bushes |
| **Buildings** | Stands: roof, rows, seat colour, how the roof is held |
| | Pits: storeys, doors, what is above them |
| | Towers, bridges, screens, huts, masts |
| **Pit lane** | The pit wall's height, fence and roofs. What separates lane and road? Where does it begin and end? The garages' front, lines and colours on the ground |

### How to measure a thing

Never guess a size. Compare it with something you know, and write down what:

| Known thing | Size |
|---|---|
| Person | 1.75 m |
| Door | 2.1 m high |
| Garage door | 3 to 4 m |
| One steel rail | 0.31 m |
| One row of a stand | 0.75 to 0.9 m deep, 0.35 to 0.5 m high |
| One storey | 3 to 3.5 m |
| Car | 4.5 m long |

The view from above gives length and depth, and its shadow gives a height.

**The horizon helps too.** In a 360-degree photo, the camera is about 1.2 m high on a bicycle and 2.3 m on a car's roof. Where the horizon cuts a thing, it is exactly that high.

## 3. The list

`recipes/ID.things.toml` has an entry for everything you can see from the road, including things that have a built-in model. There are three kinds of entry.

### Things

```toml
[[thing]]
what = "covered stand"            # in words, no names
photos = [12, 15]                 # numbers in photos.json; with [] also  why = "none found: ..."
size = [92.0, 14.0, 11.5]         # width, depth, height in metres
size_from = "length and depth from above, height: 3 storeys in 12"
model = "stand_covered"           # a built-in model, or one of your own
at = [-20.5, 310.0]               # one thing; turn it with  turn_deg = 90.0
```

For a **row** of things, replace `at` with `line = [[e, n], [e, n]]` and `faces = "Left"`.

Two more keys for special cases:

| Key | When to use it |
|---|---|
| `instead_of` | The thing replaces houses of the open map that it does not overlap. Give places inside them, `[[-20, 312]]`, or a note in words |
| `foot_m` | Photos show another floor height than the ground at its front, such as `407.0`. In metres above the sea |

### Barriers

Cover both sides for the whole lap, stretch by stretch.

```toml
[[barrier]]
side = "left"                     # as one drives
along = [[1150, 9], [1420, 12]]   # metre of the lap, metres past the road's edge
kind = "guard_rail_3"
fence = true                      # a high fence on it or behind it
photos = [41, 42]
```

`kind` is one of `guard_rail_2`, `guard_rail_3`, `tyre_wall_belt`, `debris_fence`, `plastic_block`, `pit_wall`, `wall_smooth` or `none`. Instead of `along`, you can give `from = [e, n]` and `to = [e, n]`.

### Woods

Only where photos or the open map tell which trees grow.

```toml
[[wood]]
at = [310, 420]
trees = ["spruce", "spruce", "beech"]   # two spruces to one beech
tall_m = 24
```

**Places beside the road** can also be written as `along = [metre, metres past the edge]` with `side`, instead of `at` and `line`.

## 4. Model it

Look through the [built-in models](kit.md) first, then try one in another length or number. Make your own only for the five to seven things people know the place by.

### A first model

Each model is a small file, `recipes/ID.models/NAME.py`. Name it by what it is, not by the place.

```python
"""A long stand with a red roof."""
SIZE = (92.0, 20.0, 11.8)                    # width, depth, height; the tool compares
FROM = "length and depth from above; 16 rows of 0.45 m, the roof's edge two storeys over the wall in 57"
PHOTOS = [(57, -90), (57, -40, 70, 8), 12]   # photo numbers; for a 360-degree one also which way, how wide, how far up
REPEAT = 0                                   # for rows: the piece's length in the row
FRONT = 0                                    # for rows: how far before y = 0 its face stands

def make(b):
    b.paint("roof_red", (0.36, 0.05, 0.04), 0.55, ribs=(0.3, "up"))
    b.paint("seat_red", (0.2, 0.025, 0.022), 0.6)
    b.seating((-45, 45), 8.0, 2.0, rows=16, run=0.8, rise=0.45, seat="seat_red", aisles=(-30, 0, 30))
    b.roof((-46, 46), (-10, 9), front=11.6, back=9.2, thick=0.25, mat="roof_red", parts=(1, 1))
    for x in b.along(-44, 44, 8):
        b.tube([(x, -8, 0), (x, -8, 9)], "steel", 0.15)
```

Build it:

```sh
circuit.py models RECIPE        # builds them and makes WORKFOLDER/models/NAME.jpg
```

The front looks north (larger y). The foot is at 0, and x is counted from the middle. The files in `scripts/blender/models` are more examples.

### Compare it with the photo

`WORKFOLDER/models/NAME.jpg` shows your model beside the first photo, and below that from all sides. Ask what the photo has that the model lacks, in this order:

1. the outline
2. the edge of the roof
3. what gives the rhythm: posts, windows, stairs
4. colours

Go on until somebody who was there would recognise it. The tool reports size, triangles, holes and faces that look inwards. Whether it looks right, only your eyes can say. Write down what still differs.

### How it should look

Real, without needless triangles. No flat face may show at the distance from which the thing is seen: 5 m beside the road, 8 m for a tree, 30 m for a building.

- **Round things** need enough sides: 14 or more for a tyre, 8 to 12 for a post, 12 for a trunk. Shade them round.
- **Corners** stay crisp, or are taken off by a centimetre (`soft`).
- **Spend triangles on the outline,** not on flat parts. The material does folds and joints (`ribs`), and stains, dirt and grain (`paint` with `wear`, `grain`).
- **Trees** are a trunk with branches, and cards with a picture of leaves you drew yourself. Never a cone or a ball. `normals` lights the cards as one soft body, `dark` makes the inside darker.

| Kind of model | Triangles, about |
|---|---|
| Piece of a barrier | 1,500 |
| Tree | 4,000 |
| Building | 15,000 |

A simpler version for far away gets a tenth. While it is made, `b.best` is False: use fewer sides and no small parts, but keep the outline. If a model needs more, set `MOST` in the file and give the reason.

### What `b` can do

All of it is in `scripts/blender/shapes.py`.

| For | Use |
|---|---|
| Solid shapes | `box`, `bar`, `tube`, `slab`, `sheet`, `profile` (an outline pulled along) |
| Parts of buildings | `roof`, `seating`, `steps`, `truss`, `rail`, `pane`, `openings` (a wall with real openings) |
| Placing | `at`, `both`, `along`, `fields` |
| Looks | `paint`, `surface`, `cut`, `leaves`, `from_kit` |

### Using pictures

Some surfaces need a picture: bark, boughs, weathered concrete, roof tiles. Put them into the folder `textures` beside the model files, 512 or 1024 dots wide. Use `.jpg`, or `.png` if it has holes.

| Call | Picture it takes | What for |
|---|---|---|
| `b.surface("trunk", "bark_pine", metres=1.0)` | `bark_pine_albedo.png`, and `_rough` and `_normal` (green upwards) if they exist | Surfaces. Wraps round a `tube`. The picture must repeat without a seam and have no light or shadow in it |
| `b.cut("bough", "spruce_bough")` | `spruce_bough.png` with its holes | Cards |

`through` says how much sunlight comes through a card: 0.3 for leaves and grass, 0 to 0.1 for bare twigs and needles, none for a net.

One picture can serve several models. Look at each at full size first. Watch for an edge in the background's colour, a painted shadow, a seam, or a leaf as large as a hand.

### Several things in one file

For things of one form, use `KINDS = {"stand_tent": 10.0, "stand_tent_long": 15.5}` and then `def make(b, half)`.

### On a slope

A model finds its floor by itself: at the ground along its front, on masonry where that falls away, dug in where it rises. A long one steps down with the site. [Ground](ground.md) explains why.

Use `foot_m` only if photos show something else, such as a storey below or a deck on stilts. The ground does not follow it.

The tool also writes `models.json`, the outline of each model on the ground. The track uses it to know where the model stands.
