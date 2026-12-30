# Reading and correcting

`circuit trace` finds the road by itself, but it makes mistakes and cannot see everything. This page shows how to correct it and how to add what is missing.

**On this page:** [Which way to correct](#which-way-to-correct) · [The page](#the-page) · [Read off the strips](#read-off-the-strips) · [What stands there](#what-stands-there) · [Drawing everything yourself](#drawing-everything-yourself) · [One road, not a thousand edges](#one-road-not-a-thousand-edges) · [When an edge wavers](#when-an-edge-wavers)

## Which way to correct

Correct the road's edges first. Everything beside the road is measured from them.

| You want to | Use |
|---|---|
| Move an edge, add a kerb, fix a wall here and there | [The page](#the-page) `look.html`, with the mouse |
| Enter the pit lane, run-off and barriers for the whole lap | [The strips](#read-off-the-strips), as numbers in a text file |
| List stands, huts, signs and trees | [The list of things](#what-stands-there) |
| Replace everything with your own drawing | [A drawn file](#drawing-everything-yourself) |

## The page

`circuit look NAME` makes `look.html` in the work folder. Open it in a browser. Nothing leaves your machine, and the browser remembers unsaved work.

![The page in a browser: the photo with the traced lines on it, the places to check on the left, the chosen road edge on the right](../images/page.jpg)

*A first pass, before any correction. The panel "On the map" says what each colour means and hides what is in the way.*

### Step by step

1. Press "Go through .. places". These are the places where the tool was not sure.
2. Compare the lines with the photo. Hold `H` to see the photo alone.
3. If something is wrong, drag it to the right place.
4. Answer the question. That ticks the place and goes to the next one. Enter means yes.
5. Look along the rest of the lap with the arrow keys. The tool can also be wrong where it was sure.
6. Press "Save". Put `NAME.fix.json` beside the recipe. Some browsers can write it there directly.
7. Run `circuit build NAME`.

The tab "Changes" lists all you changed. Each change can be put back by itself.

### Changing things

| Do this | To |
|---|---|
| Click a thing | Choose it. Its kind and size appear on the right |
| Drag a white point | Move it. The small points between add a new one |
| Drag a point of the road | Move the road's edge. Zoom in until you see the points |
| Shift and a click | Choose the edge from the last point to this one |
| `K` | Set or remove a kerb at the chosen edge |
| `1` to `5` | Draw ground, a wall, a building, a tree or the pit lane |
| Delete | Remove the chosen point or thing |
| Ctrl Z, Ctrl Y | Undo, redo |

The `?` in the toolbar shows all keys.

- **New ground** lies on top of what is there. To join the road, draw it a little under the road's edge.
- **What you change here always counts.** It goes on top of [the strips](#read-off-the-strips) and of [a drawn file](#drawing-everything-yourself).

### Gaps in walls

A rail is so thin that the laser often misses parts of it. A dotted line shows where a wall might continue.

- If the photo shows a dark line there, press "Draw it".
- If there is a gate or nothing, press "No wall".

`build` names the gaps that nobody looked at.

### Without a browser

`look` also writes `sheets/NNNN.jpg`: enlarged pictures of the whole lap. NNNN is the metre of the lap. They show the traced lines, a grid with its corners in metres, and a tick every 10 m.

Go through all of them. The photo shows the white line. Where the traced edge is more than 0.3 m beside it, add an `[[edge]]` to the recipe.

## Read off the strips

The pictures in `strips/` show the road pulled straight. One picture covers 300 m of the lap and 45 m to each side. The road runs through the middle, with its left side above and its right side below.

![A hairpin pulled straight, with a grid in metres](../images/strip.jpg)

*Metres 300 to 610 of a lap, with a hairpin in the middle.*

This makes places easy to write down. Two numbers are enough:

> `[metre of the lap, metres past the road's edge]`

Green and orange lines show where a barrier *might* stand. They are only a proposal.

### Write it down

Put what you see into `recipes/NAME.strips.toml`:

```toml
lap_m = 4300              # the length of the lap you read

[[pit]]                   # one or two; the first is the lane that is used
side = "right"
near = [[4100, 0], [4150, 6], [4200, 8], [90, 8], [160, 0]]       # the side towards the track; begins and ends at the road
far  = [[4100, 4], [4150, 12], [4200, 13], [90, 13], [160, 4]]    # the side towards the garages

[[ground]]                # the first one lies on top
side = "left"
kind = "GravelPale"
inner = [[300, 1], [420, 1]]
outer = [[300, 9], [350, 21], [420, 12]]

[[rail]]
side = "left"
kind = "TyreWall"         # Steel, Concrete, TyreWall, PostRail, Fence
line = [[290, 12], [350, 23], [430, 14]]
piece = "tyre_wall_belt"  # which model shows it, if not the usual one
blocks = ["red", "white"] # the belt's colours, in turn

[[kerb]]
side = "left"
along = [310, 400]
```

Then run `look` again. It draws your entries over the photo, so you can compare and correct them.

### Good to know

- **Points:** one every 20 to 50 m is enough. They are joined softly.
- **Whole lap:** your entries replace *everything* the program found of that kind. So enter grounds, rails and kerbs for the whole lap.
- **Kinds of ground:** see [the recipe](recipe.md#kinds-of-ground-and-paint). For paint, use `kind = "Paint"` and `colour = ".."`.
- **Concrete walls** can have `colour = "white"` and `fenced = true`.
- **Tight bends** tear the picture. There, write `[x, y, "map"]` with metres on the map, read from `sheets/`. You can mix both forms in one line.
- **If the lap's length changes,** `build` refuses the file, because the metres no longer fit.

Which barrier it is exactly goes into the [list of things](#what-stands-there).

## What stands there

`recipes/NAME.things.toml` lists the things, barriers and woods you found in photos from the ground. [Photos and models](photos.md#3-the-list) explains how to make it, with every key and an example.

`build` then does the following:

- puts each thing on the ground, at the floor it finds by itself ([how](ground.md))
- removes houses of the open map where one of your models stands
- gives each barrier its model
- plants the trees you named

## Drawing everything yourself

You can also draw all grounds, walls, houses or trees over the photo with a tool of your own. Name the file with `drawn` in the recipe: `recipes/NAME.drawn.json`.

Each list in it replaces what `trace` found of that kind. What is not in the file stays. Corrections made on [the page](#the-page) stay too, on top of your drawing. All places are metres east and north of `where`.

| Key | What it holds |
|---|---|
| `areas` | Grounds: `name`, `kind`, and a shape (see below). The first lies on top. For paint, `Paint` with `colour` |
| `walls` | `kind` and `points`. A concrete wall may have `colour` and `"fenced": true` |
| `houses` | `points`, `height_m`, and if you like `look`, `wall`, `roof`. A house of the open map in the same place is left out |
| `trees` | `[e, n, height]` |
| `pit` | `points`, `width` |
| `tint` | Pictures of your own that colour the land, instead of those from [`tint`](blender.md#land-colours). Put them into `~/.cache/circuit-work/for-blender/NAME`, and `tint` leaves them alone |
| `town_not_inside` | Boxes `[west, south, east, north]` that get no houses from the open map |
| `town_not_at` | Places where the open map's yard, wood or water is wrong |

### Shapes of an area

| Shape | How to write it |
|---|---|
| An outline | `points`. Add `"soft": true` to round it. A turn of more than 40 degrees stays a corner |
| A strip beside the road | `strip`: `["left", [e, n], [e, n], 0.9, 1.9]`. It runs from one place to the other, from 0.9 to 1.9 m past the edge |
| A lane | `path` for its middle, and `width` |

The first 2 m beside the road are its own verge. Let a strip end at 1.9 m, or beyond 2.8 m.

### Where walls meet

- Two walls that continue each other share their end point.
- Close a gap between two walls, unless the photo shows one.
- Tyres begin and end inside the wall behind them.
- No wall stands closer than 0.35 m to the road. One that you draw closer is moved out.

### Streets

A street of the open map that touches your wall is moved behind it. One that crosses a wall stays, because there is a gate. Streets that are the lap itself are left out.

## One road, not a thousand edges

An edge read off a photo wobbles by a hand's width: a shadow, a side road, a repair. You would see that on every straight. Kerbs, paint and gravel would copy each bulge.

So `trace` does not use those edges directly. It reads them, then **draws the road as it was once built**: straight straights, even bends, steady widths, in as few pieces as possible. Only then does it look for what lies beside the road.

This happens by itself. If the photo shows almost no painted lines, it uses the traced edges instead and says so.

### Telling it where the bends are

Sometimes the data is too weak, for example with contour lines and no photo, or a 2 m picture. Then list the bends in the recipe:

```toml
[built]
lean_deg = 3                                          # a guess at the bank, only if nothing measured it; half of it at a radius of 100 m
bends = [[200, 280], [900, 1060], [1500, 1600, 1690]] # metres after the start; straight in between
widths = [[260, 300, 9.5], [400, 900, 8.0]]           # from, to, width; changes evenly in between
```

Three or more numbers in `bends` mean bends that follow each other without a straight.

`trace` then prints every stretch with radius, width and distance from the photo's edges. It also says where a bend is missing. If a stretch is more than half a metre off, look at the photo:

- A bulge at a side road is not the road. Ignore it.
- A wrong bend is. Correct the list.

Use `[[edge]]` where an edge could not be seen or was mistaken for another.

### Is the finished road even?

`check` tests the written road, not the plan. It prints a table of straights and bends, names what looks uneven, and draws `road_N.png` with curvature, edges, climb, height and bank.

Tight bends need closer points. With `node_m = 5`, a bend of 20 m radius began with a hair of the opposite turn. With 3 it did not.

## When an edge wavers

`check` compares each edge of the finished road with two others: the smoothest edge possible, and the edge in the photo. It ends with an error as long as one of these is left:

| Message | Meaning |
|---|---|
| **WAVERS** | Over 8 m or more, the edge is more than 25 cm off the smooth one. Nobody builds that |
| **BESIDE THE PHOTO** | It is more than half a metre off the photo. Only with a photo of 0.7 m or finer |
| **BESIDE THE LINE DRAWN BY HAND** | It is more than half a metre off an `[[edge]]`. The road is too stiff there, or two of your lines disagree |

### Look at the place

`unrolled/NNNN.jpg` in the work folder shows the photo with the road pulled straight. It is stretched three times across, so small bulges stand out.

- Blue and red: the track's edges
- White: the smooth ones
- Magenta dots: what the photo shows

The photo looks wobbly where the drawn line is. `look.html` shows it as it really is.

### Then decide

| What you see | What to do |
|---|---|
| The dots follow something else: a shadow, a repair, a side road | Add an `[[edge]]` with a few points on the white line. Begin again at `trace` |
| The real road steps there | Add it to `edges_are_right`, with the reason |

If the photo shows a line within 0.3 m of your `[[edge]]`, the photo's line counts. Everywhere else yours does. A wrong `[[edge]]` pulls the road with it, so remove it.

**Never smooth the result, and never widen the limits.** Everything beside the road was measured from the wrong line, so it has to be traced again.
