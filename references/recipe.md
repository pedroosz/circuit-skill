# The recipe

The recipe holds your settings for one track. `circuit new` writes it for you as `recipes/NAME.toml`, and it often works as it is. Come here when you want to change something.

**On this page:** [An example](#an-example) · [Place and lap](#place-and-lap) · [Data sources](#data-sources) · [Road shape](#road-shape) · [Road edges and kerbs](#road-edges-and-kerbs) · [Ground](#ground) · [Land and surroundings](#land-and-surroundings) · [Painted start places](#painted-start-places) · [Guesses, sources and excuses](#guesses-sources-and-excuses)

## An example

```toml
id = "my_ring"
name = "My Ring"                  # a name of your own
where = [47.123, 8.456]           # latitude, longitude: the middle of the map
start = [47.124, 8.457]           # the start line; `new` only guesses it
lap = 0                           # which of the laps that `fetch` lists

[photo]                           # where the aerial photo comes from
wms = "https://..."
layer = "0"
cell_m = 0.2

[[edge]]                          # an edge you corrected by hand
side = "left"
line = [[120, 45], [140, 52]]     # metres east and north of `where`
```

Keep three things in mind:

- After a change, run `trace` again. After changing a source or `lap`, begin at `fetch`.
- Settings for the whole track stand above the first `[..]` or `[[..]]`.
- Real names of tracks, bends, sponsors and events belong to somebody. Keep them out of anything you share, file names too.

The rest of this page lists every setting by topic. Usual values are in brackets.

## Place and lap

`new` fills these in. Change them only if it picked the wrong track or the wrong place.

| Key | What it does |
|---|---|
| `where` | Latitude and longitude of the middle. This becomes the zero of the Blender scene |
| `lap` | Which version of the track to build. Many tracks have several, and `fetch` lists them |
| `kart = true` | Build the kart track, if the place has one too |
| `rough_line`, `rough_pit` | The track or its pit lane as `[[lat, lon], ...]`, if the open map does not have it |

### Where the metres begin

You write places as "metres of the lap", so the tool has to know where they begin and which way they run. Set both early: if you change them later, the numbers in your lists no longer fit.

| Key | What it does |
|---|---|
| `start` | Latitude and longitude of the start line. Metre 0 is here, and the line is painted here. `new` only guesses it |
| `reverse = true` | Turns the direction round, if the open map has the track the wrong way. Left and right change sides too |

### Matching other map data

By default, the scene is a flat map around `where`. If you want it to lie exactly on data in a country's own flat coordinates, use `metres`. `["EPSG:32633", 500000, 5200000]` names the system, and what to take off east and north.

## Data sources

`new` fills these in when it knows a source. [Finding data](data.md) explains how to find more.

### Laser: `[laser]`

| Key | What it does |
|---|---|
| `tiles` | Address of an `ept.json`. Only the needed part is downloaded |
| `files` | Addresses of single files |
| `folder` | A folder of .laz or .las files |
| `crs` | The coordinate system, such as `"EPSG:.."`, if the files do not name it |
| `kinds` | What the survey's own numbers mean, such as `{ 20 = "object" }`. See [Kinds of points](data.md#kinds-of-points) |
| `unit_m` | `0.3048` if heights are in feet and the files do not say so. `fetch` asks when it looks that way |

### Photo: `[photo]`

Use one of these four ways:

| Keys | Source |
|---|---|
| `wms`, `layer`, `cell_m` | A map server |
| `file`, `crs` | A GeoTIFF on your disk |
| `satellite`, perhaps `scene` | A satellite. `scene` is one name or a list. The first gives colours and place, the others make it sharper |
| `aerial = "naip"`, `year` | Farm photos of the United States, 0.6 m, with the day they were taken |

Add `newer = true` if the road was repaved after the laser flight. Edges and kerbs then come from the photo alone.

### Heights: `[heights]`

Only needed without a laser. Without any of these, the tool uses the world's 30 m heights.

| Keys | Source |
|---|---|
| `folder`, `crs`, `unit_m` | GeoTIFFs of the bare ground |
| `ask = "https://../MapServer"` (or `/ImageServer`) | A terrain model on a map server. See [Heights from a map server](data.md#heights-from-a-map-server) |
| `contours` | One source of contour lines, or a list. See [Contour lines](data.md#contour-lines) |

## Road shape

| Key | What it does |
|---|---|
| `bank` | Bank by hand: `[[100, 160, 4]]` is 4 degrees from metre 100 to 160. Plus lifts the right edge |
| `widths` | Width by hand: `[[0, 300, 14]]` is 14 m wide from metre 0 to 300 |
| `narrowest_m`, `widest_m` | Limits when looking for the edges (8 and 22; 5 for the narrowest on a kart track) |
| `width_m` | The width where nothing shows it |
| `crown` | How much a level road falls from the middle to each side, per metre (0.015, which is 3 cm at 2.5 m). `check` says what the laser shows |
| `[built]` | Say by hand which stretches are bends and which widths are steady. See [One road, not a thousand edges](corrections.md#one-road-not-a-thousand-edges). `built = false` keeps the edges exactly as they were read |

### How smooth the road is

| Key | What it does |
|---|---|
| `node_m` | Distance between the road's points (10) |
| `smooth_m`, `smooth_height_m` | Waves shorter than this are smoothed, in plan and in height (24, 24). Use less where a bend or crest is short. `check` shows what is lost |

### Only for satellite pictures of about 2 m

| Key | What it does |
|---|---|
| `line_m` | A pale line at the edge makes the dark road look narrower. This adds the missing width on each side (0) |
| `wave_m` | Wobbles shorter than this come from the picture and are ignored (60) |

## Road edges and kerbs

| Key | What it does |
|---|---|
| `[[edge]]` | An edge you read off the enlarged pictures: `side`, and `line = [[east, north], ...]`. It counts more than what the program found, and blends into it softly |
| `kerbs` | Kerbs by hand: `[["left", 50, 90]]` in metres of the lap, or `["left", [e, n], [e, n]]` as places on the map |
| `edges_are_right` | `[[400, 430, "why"]]`: edges that `check` complains about, but that you looked at and found true. See [When an edge wavers](corrections.md#when-an-edge-wavers) |
| `kerb_colours` | The colours of the kerb's blocks, such as `["red", "yellow"]` (red and white). Names as for [paint](#kinds-of-ground-and-paint) |
| `kerb_look` | `Two`: red and white (usual). `Three`: red, white, light blue, white |

Two more numbers after a kerb's places make its ends white from side to side. `["left", [e, n], [e, n], 11, 10]` paints 11 m at the first place and 10 m at the second.

## Ground

| Key | What it does |
|---|---|
| `cell_m` | How fine the written land is. Usually 2 m where the ground was measured, 4 m or more elsewhere |
| `wave_height_m` | Only with contour lines or wide cells: removes shorter waves from paved ground (150) |
| `round_walls_m` | Rounds the corners of walls over this many metres, also where walls meet (0). For walls that bend in reality but were drawn with corners |

- **Large places:** the land has at most 2000 squares each way. So a place over 4 km across gets wider cells, and `build` says so.
- **Waves:** with contour lines or wide cells, short waves come from the map and not from the place. With wide cells, the road itself is only calmed this far if you set `wave_height_m`.

### Repairing the heights

Both keys take outlines: `[[[e, n], [e, n], ...]]`.

| Key | When to use it |
|---|---|
| `under_bridges` | The laser took a bridge deck for ground, which leaves a jump beside the road below |
| `rebuilt` | The ground was changed after the heights were taken, such as a levelled run-off or a building that is gone |

**`under_bridges`:** draw from one end of the bridge to the other, and 3 m into both ends. Inside, the land follows the road. With a laser that knows bridges this is mostly not needed. `check` names places where this may be needed.

**`rebuilt`:** inside, the land continues from what lies around it. This also levels a stair or shaft in a yard. `check` names steps in the paving beside the road. Look at each one in the photo first.

Bridges and tunnels themselves have entries of their own: `[[bridge]]`, `[[over]]`, `[[tunnel]]` and `[[nothing]]`. See [Bridges and tunnels](levels.md#all-keys).

## Land and surroundings

| Key | What it does |
|---|---|
| `surface` | What the land is where nothing else is drawn (`DryGrass`). See [Kinds of ground](#kinds-of-ground-and-paint) |
| `earth` | What tracks and bare ground are made of (`PaleEarth`) |
| `trees` | Which plants stand where trees were seen, such as `["oak", "scrub"]`. See [Kinds of trees](#kinds-of-trees) |
| `least_tree_m` | The smallest tree that counts |
| `areas_to_the_road` | `true`: gravel and asphalt begin right at the road |
| `drawn` | A file with things you drew yourself. See [Drawing everything yourself](corrections.md#drawing-everything-yourself) |
| `stand_in` | What to use for a ground or colour the map does not know |

### Kinds of ground and paint

| Group | Names |
|---|---|
| Paved | `Asphalt`, `AsphaltRunoff` (light, bleached), `AsphaltPale` (lighter still), `Concrete` |
| Loose | `Gravel`, `GravelPale`, `RedEarth`, `PaleEarth` |
| Grass | `Grass`, `DryGrass`, `GoldGrass` (lighter and more golden) |
| Paint | `Paint` with a `colour`: blue, light_blue, blue_green, teal, red, green, yellow, white, grey |

### Kinds of trees

Name them in `trees`: broad, tall, shrub, palm, thorn, oak, scrub (a round bush) or gum (pale trunk, loose clouds of leaves).

Repeat a name to get more of it: `["thorn", "thorn", "palm"]` is two thorn trees to one palm. If the list has scrub and a tree, height decides: below 3 m it is a bush, above it a tree.

### How far it reaches

| Key | What it does |
|---|---|
| `close_m` | How far around the lap all laser points are kept |
| `land_m` | How far the land goes |
| `town_m` | How far houses and streets go (0: none) |

### The horizon

These describe what stands beyond the measured land. If you can see the land's edge from the road, raise `reach_m` and put a hill in front of it.

| Key | What it does |
|---|---|
| `reach_m` | How far the land continues |
| `skyline_m` | Lowest and highest hill |
| `hills` | Single hills: `[[east, north, height, radius, radius, turned by]]` |
| `far_trees`, `shrubs` | Plants further out |

## Painted start places

They are painted on the road behind the start line. Set them under `[grid]`:

| Key | What it does |
|---|---|
| `slots` | How many (24) |
| `first_m`, `gap_m` | How far the first is from the line, and one from the next (6, 8) |
| `side_m` | How far from the middle of the road (2.5) |
| `pole` | Which side the first is on: `"left"` (usual) or `"right"` |

## Guesses, sources and excuses

| Key | What it does |
|---|---|
| `guesses` | What you put in without measuring it, in a few words. The text "Read me" in the Blender file shows these first |
| `[[sources]]` | `what` and `licence` of everything you used, one short line each. Read the licence yourself before you share a track |
| `[[excuse]]` | `what`, `side`, `along`, `why`: something `ready` complains about that is right all the same. See [Commands](commands.md#if-reality-really-looks-wrong) |

Without a laser, the tool adds its own guesses to the list: bank, crown, and the shape and height of kerbs.

`check` accepts an excuse too, for paving that really is that steep: `what = "steep"`, `at = [e, n]`, `why`.
