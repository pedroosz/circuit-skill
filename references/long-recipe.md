# The long road's recipe

This page lists every setting in `NAME.way.toml`, the recipe for a [long road](long.md). A single track has [another recipe](recipe.md).

**On this page:** [The line and the tiles](#the-line-and-the-tiles) · [Data](#data) · [Cuts](#cuts) · [Paint](#paint) · [Plants and fields](#plants-and-fields) · [Houses and wind](#houses-and-wind) · [What is the same everywhere](#what-is-the-same-everywhere)

`split` and `seams` write `NAME.tiles.json` and `NAME.seams.json` beside the recipe. Once somebody works at a tile, its cuts stay where they are.

## The line and the tiles

| Key | What it does |
|---|---|
| `line` | The road's middle by the open map: `metre,east,north` in the survey's metres, rows a few metres apart. A closed road ends on its first place |
| `crs` | The survey's flat map |
| `zero` | Whole kilometres taken off it |

Under `[tile]`:

| Key | What it does |
|---|---|
| `long_m` | About how much road a tile has |
| `most_m` | The widest box a tile may fill |
| `land_m` | How far from the road a tile makes the ground. Beyond lies one backdrop for all |

## Data

| Key | What it does |
|---|---|
| `[heights]`, `[laser]`, `[houses]` | `squares = "https://.../{e}_{n}..."` and `side_m`: files named by the whole kilometres of their south-west corner |
| `kinds` | What the survey's own numbers for points mean, if it has some |
| `[photo]` | A map server: `wms`, `layer`, `crs`, `cell_m` |

## Cuts

| Key | What it does |
|---|---|
| `cuts` | Metres where you want a cut, chosen by eye |
| `[[keep]]` | `along = [from, to]`: no cut near this stretch |
| `[[seam]]` | Corrects a cut where your eye reads the picture better than the program |

Keys of a `[[seam]]`:

| Key | What it does |
|---|---|
| `id` | Which cut |
| `metre`, or `beside = true` | Which carriageway |
| `lanes_between`, `paved_between` | The sides of the lanes and of the paving, in metres to the right of the middle |

## Paint

| Key under `[paint]` | What it does |
|---|---|
| `whole_m`, `broken_m`, `thin_m` | How wide this country's rules paint a line on such a road. A photo from a plane cannot tell |

## Plants and fields

| Key | What it does |
|---|---|
| `[trees]` `needle`, `leaf`, `bush` | `{ model = share }`: which models stand for needles, leaves and bushes in the pictures |
| `[trees]` `grown_m` | How much trees have grown since the laser flew |
| `[trees.tints]` | `MODEL = [[how often, red, green, blue], ...]`: colour changes, because no wood is one green |
| `[crops]` | `CROP = { model, rim, each_m, skew, bare }`: fields of the open map whose crop stands on a frame all year |

- **A share** may also be `[share, lowest, highest]`, for a kind that only grows so many metres high. A cherry is no forest giant.
- **Tints** go on top of the model's own colour, one for each plant. 1 leaves it as it is. Measure them in photos, against the asphalt in the same picture.
- **Crops:** `rim` is the wall somebody read along such a field. Use `bare` only where the photo shows no green.

## Houses and wind

| Key | What it does |
|---|---|
| `[houses]` `uses` | What the survey's number for a building says it is for, by how the number begins: `home`, `work`, `garage`, `church`, or `open` for a mere roof |
| `wind_from` | Where the wind comes from, in degrees clockwise from north (250). All wind turbines along the road look there |

From its use, height and walls, each house near the road gets a colour, windows, doors, gates and shutters (`fronts.py`). No survey shows a wall, so these are a guess. Where a photo shows the wall, the photo decides.

## What is the same everywhere

Nobody has to read off what is the same all along the road. Say it once:

```toml
worded = ["speed_sign"]     # kinds with one model for each text: with words = ["60"] it is the model `speed_sign_60`
[grows]                      # strips along the outer rim, wherever no paving, gravel, wall or bridge lies
edge = "grass_low"           # where nothing stands: mown
rail = "grass_high"          # under a rail within `reach_m` (1.6) of the rim: no mower comes there
[looks_to]                   # what looks one way of the compass whatever the road does beside it
panel_table = 180
[posts]                      # how the posts at the edge stand, where a country does it otherwise: height, usual steps, (radius, step) in bends
each_m = [50, 25]
[ends]                       # what closes a rail where another kind goes on; an end called "cut" gets nothing
rail_double = { begin = "rail_double_begin", end = "rail_double_end", back_m = 0.27 }
```
