# What to write down

This page explains how to read a tile's pictures, and lists every entry for `TILE.toml`. It belongs to [long roads](long.md). Readers get it as a file of their own.

**On this page:** [How to read the pictures](#how-to-read-the-pictures) · [How to write an entry](#how-to-write-an-entry) · [All entries](#all-entries) · [Where lists go wrong](#where-lists-go-wrong)

## How to read the pictures

`way.py along WAY TILE` pulls photo and laser straight along the finished road, 250 m a picture: `along/bare/STRETCH_METRE.jpg`.

- **Upper half:** the photo.
- **Lower half:** how high something stands above the bare ground.
- **Direction:** the road runs from left to right. Its left side is above, its right side below.
- **Numbers at the rim:** metres to the right of the road's line.

In the laser half, things look like this:

| You see | It is |
|---|---|
| A thin line | A rail |
| A thick line | A wall |
| A short block | A car |
| A cloud | A tree |
| A bar across the road | A gantry |
| A coloured field | A bridge, because the ground below is so much deeper |

## How to write an entry

A place is `[metre of the road, metres to the right of its line]`. To the left is minus.

```toml
[[thing]]
what = "speed_sign"
at = [1240, 6.5]
turn = 180                  # it looks at the driver who comes
words = ["60"]
why = "seen in the photo at 1240, its shadow from above"
```

- **`stretch`** says which of the tile's roads is meant. Without it, 1.
- **`why`** says what you see and in which picture. If you guess, say so.
- A thing belongs to the road nearest to it, and is named once.

## All entries

| Entry | For |
|---|---|
| [`[[rim]]`](#rim-where-the-asphalt-ends) | Where the asphalt ends |
| [`[[wall]]`](#wall-everything-long) | Everything long: rails, walls, fences, hedges |
| [`[[thing]]`](#thing-single-things) | Single things: signs, masts, gantries |
| [`[[row]]`](#row-small-things-at-even-steps) | Small things at even steps |
| [`[[ground]]`](#ground-ground-of-another-kind) | Ground of another kind |
| [`[[paint]]`, `[[arrow]]`](#paint-and-arrow) | Lines and arrows on the road |
| [`[[bridge]]`, `[[over]]`, `[[tunnel]]`, `[[nothing]]`](#bridge-over-tunnel-nothing) | Bridges under and over the road, tunnels |
| [`[[trees]]`](#trees-woods-and-planted-rows) | Woods and planted rows |
| [`[[no]]`](#no-what-is-not-there) | What the program saw but is not there |

### rim: where the asphalt ends

Use it wherever the drawn orange line does not lie on the edge: bays, side roads, under trees.

| Key | What it does |
|---|---|
| `side`, `line` | Which side, and the points. Two points at one metre make a step |

The line begins and ends where the program is right again.

### wall: everything long

Rails, barriers, noise walls, fences, hedges, parapets.

| Key | What it does |
|---|---|
| `what` | A model that repeats |
| `line` | Where the *face* of a rail runs, as one sees it. Its posts stand behind (`FRONT` of the model) |
| `faces` | Where its front looks: `road` (usual) or `away` |
| `high_m` | Height above the ground, if it is not the model's |
| `ends` | `[first, last]`, see below |
| `as_said` | `true` leaves the line as written. Only where the drawing shows that it was moved wrongly |
| `why` | What you see |

**One point per bend and per 100 m is enough.** The line moves by itself onto the laser's points, if those lie within 0.6 m. A rail that the laser did not see moves onto its picture in the photo, within 1.3 m.

**Ends:**

| Word | What happens |
|---|---|
| `down` | It sinks into the ground over its last `down_m` metres (12) |
| `on` | It goes over into the next one (usual). If another kind goes on there, it gets the closing piece from `[ends]` in the recipe |
| `cut`, `cap` | It ends here and gets no closing piece |

**For special cases:**

| Key | What it does |
|---|---|
| `other`, `other_along` | A second model for the metres in `[[from, to], ...]`, for a wall whose pieces change. It is cut where a piece ends (`piece_m`, 6 if left out) |
| `gaps` | `0.33`: a third of it is missing here and there, by chance. For weeds in a joint, or a fence that falls apart |

A model that hangs on another, such as reflectors or plates, is a second entry on the same line.

Also use `[[wall]]` for repeating things that do not run along the road. Tables of solar panels climb their hill as a line. As one stiff thing they would hang in the air.

### thing: single things

Gantries, masts, signs, posts, boxes.

| Key | What it does |
|---|---|
| `what`, `at` | The model and its place |
| `turn` | Degrees clockwise from the driving direction. 0: its front looks ahead. 180: it looks at the driver who comes |
| `words` | What a sign says, as far as it can be read: `["first line", "second line"]` |
| `size`, `high_m` | `size = [width, depth, height]`. Only if the model is not as large as the thing. A model made for it has its size |
| `up_m` | How far above the ground |
| `clear_m` | No tree within this distance |
| `span` | `[left, right]`: the feet of something that stands over the road. The laser's points between them are its own, and no trees |
| `why` | What you see |

Lids and grates are things of height 0. They take the ground's slope.

### row: small things at even steps

| Key | What it does |
|---|---|
| `what` | The model |
| `along`, `each_m` | The first stands at the first metre of `along`, then one every `each_m` metres |
| `at_m` | Instead of these two: `[metre, ...]`, each by itself. Then `right` may be a list as well |
| `right` | Metres from the road's line |
| `on`, `behind` | `on = "guard_rail"`: they stand on the long thing whose name begins so, and follow its bends. `right` then only says roughly where, and `behind` how far to its right |
| `skip` | `[metre, ...]`: missing there |
| `turn`, `why` | As for a thing |

Measure the step over as long a run as you can. A tenth of a metre becomes a metre after ten.

### ground: ground of another kind

| Key | What it does |
|---|---|
| `what`, `outline` | Concrete, gravel, a yard, a slab under a mast |

A slip road, a way to a telephone and a yard are `[[ground]]` of asphalt.

### paint and arrow

`[[paint]]` is for lines where the green one is missing or wrong. It replaces what the program has within half a metre.

| Key | What it does |
|---|---|
| `line`, `wide` | Points and width |
| `dash` | `[6, 18]`: length, and from the beginning of one to the beginning of the next. Without it, the line is whole |
| `first` | A metre where a dash begins |

`[[arrow]]` is an arrow painted on the road.

| Key | What it does |
|---|---|
| `at` | Its middle |
| `ahead` | `straight`, `right`, or `left` (over into the next lane) |
| `turn` | Where its lane leaves the road's line |
| `long_m` | Its length |

### bridge, over, tunnel, nothing

First run `way.py crossings WAY TILE`. It lists every place where one of these is needed, with a picture. The sure ones it writes down by itself, in `TILE.crossings.toml`; you write only what begins with `?`. [Bridges and tunnels](levels.md) explains the pictures and has every key.

| Entry | Use it where | What it needs |
|---|---|---|
| `[[bridge]]` | Our road has no ground of its own | `along` |
| `[[over]]` | A bridge goes over our road | `at`, `opening` |
| `[[tunnel]]` | Our road goes through a hill, or under a square or tracks | `along` |
| `[[nothing]]` | The list names something, and there is nothing to build | `along`, `why` |

`opening` is `[from, to]`: between which metres to the right of the line it stands open. If the bridge spans both carriageways, it goes over both.

Railings and end walls of an `[[over]]` are made with it. Do not enter those.

### trees: woods and planted rows

For a wood beyond the laser's reach, or for plants in rows.

| Key | What it does |
|---|---|
| `what`, `outline`, `high_m`, `turn` | Kind, area, height, direction |
| `each_m` | `[along, across]`: the distance between plants |
| `skew` | Every row is this many metres further along, for each metre it lies deeper |

### no: what is not there

The program saw something that does not exist.

| Key | What it does |
|---|---|
| `what` | `paint` or `tree` |
| `along` | `[from, to]` |
| `off` | `[from, to]`, metres to the right |

## Where lists go wrong

These faults give no message. Look for them in the drawn pictures.

### Rims and ground

- **Inside the rims is road.** A `[[ground]]` there is cut away. An island in the road is a thing with its own kerb, or the rim runs around it. A pavement or yard begins right at the rim.
- **There is no grass in `[[ground]]`.** A green island is what the asphalt leaves out, so draw the asphalt's outline around it.
- **A rim runs past a cut of the tile** by a metre and a half, at both ends. One that stops at the cut pulls the last forty metres in.
- **In a bend,** a rim's long sides need a point every twenty metres.

### Paint

- **The metres of a `[[paint]]` grow.** A chevron is two entries. A line steep across the road is several short straight ones.
- **A stroke of less than 0.3 m along the road is dropped.** For a line right across, `wide` is its size along the road.
- **Wide dashes before a side road** are sometimes drawn whole by the program. Take them out with `[[no]]` over that length, and write them anew.

### Laser and photo

- **They are often some years apart, and the newer one counts.** Take out with `[[no]]` what was felled or built over. Measure in the photo what is new.
- **A lamp or board shows best by its shadow.** Its foot is where the shadow begins, not where the lamp's head throws it.
- **A lorry or coach** in the laser looks like a tree, a bush or a wall.

### Borders

- **What crosses the road or the border between two pieces,** such as a bridge, gantry or wire, is written once: by the piece in which it begins.
