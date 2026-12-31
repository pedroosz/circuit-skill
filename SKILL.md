---
name: circuit
description: Makes a race track or any closed road out of open data of a real place - laser surveys, aerial and satellite pictures, height models, contour lines, OpenStreetMap - with kerbs, run-off, walls, buildings, trees, land colours and neighbourhood, as a live Blender file (.blend, Geometry Nodes, no add-on). Use it whenever somebody names a track, circuit, road, hill climb or map they would like to have in 3D ("model this track", "make this circuit in Blender", "add a map", coordinates, a map link), when a circuit made this way must be corrected or get better surroundings, or when somebody asks what open data exists for a place.
argument-hint: "place or LAT,LON [name]"
license: GPL-3.0-or-later
---

# From a place to a circuit

Somebody says a place and wants to have it soon after. What counts, in this order: the road is right (shape, width, height, bank), it is even, it looks like that place.
Say honestly what was measured and what was guessed; a guess that is named can be cured by somebody who knows the track.

## What it needs

| For | Needs |
|---|---|
| `scripts/circuit.py new, fetch, photos, trace, look, ready` | Python 3.11 and `scripts/requirements.txt`; the internet only for `new`, `fetch` and `photos` |
| `scripts/circuit.py models, build` | Blender 5.0 or later besides (tried with 5.2). No add-on: nodes and models lie in `scripts/blender` |

Recipes and lists lie in `recipes/`, in the folder one stands in. What is fetched, up to 0.5 GB a circuit, and the Blender file lie in `~/.cache/circuit-work/ID`. `--work` and `--out` say otherwise.

## Before anything

- Read `references/commands.md`, and `references/recipe.md` and `references/corrections.md` when you come to them: they explain every command and every key; this page is the way of working round them. `references/words.md` says what the words mean. Where they differ, they are right about commands.
- **Three steps before anything is built: gather, parse, take stock.** `circuit.py ready` says what is still open in each; `build` waits for all three. The order is there because
  the usual faults come from skipping it: a pit lane drawn by a machine, bare fields where a forest stands, one kind of barrier all round, houses half in the ground. `--anyway` makes a try-out and never the result.
- **Name.** Names of real circuits, bends and sponsors are often trade marks. If the result is to be given on, use another name, in files, texts and pictures alike. Ask for one if none was given, and go
  on under a working name meanwhile. Boards and logos are not copied either.
- **Not a source:** games and their tracks; Google, Bing, Apple or Esri pictures (their terms forbid tracing); onboard videos. Videos and photos are for looking: what a kerb is like, where the road
  leans, which objects stand there. They are never traced or copied.
- Servers see only plain requests with a neutral client name. Nothing is uploaded.

## Step 1: gather

Everything that is known about the place lies in the work folder before a line is drawn: heights, a picture from above that covers the whole lap, houses, streets and woods round about, photographs from the ground.

**What is there?** (minutes)

Read `references/data.md`: a ladder of sources from laser down to 30 m heights, how to search each, and what each cannot give. Climb it from the top and stop at the first rung that holds, for heights and
for the picture separately.

**First `circuit.py new` and `fetch`** (a minute or two, any place in the world): they find the lap, list the variants and say on which step of the ladder one stands.

**Proof that it is the right lap:** the measured middle against the published length (within 0.5 %), the direction, and your own eyes on the traced edges all round. A length that fits with a wrong bend
happens: tracks have many variants.

**Photographs from the ground:** `circuit.py photos RECIPE --ask "words; other words"`, then your own web image search for what is missing: `references/photos.md`, part 1. From above one sees where a thing
is and how large; only a photograph says what it is, how high, how many rails, which trees.

**Tell who asked.** Short: one picture from above with the measured edges, a small table of what there is and how good it is, what will be guessed, and what only they can answer (the name). Do not wait for the answer unless
it changes the work.

**The gate:** `ready` says "step 1, gathered: done".

## Step 2: parse

`trace` reads road, edges and heights. It does so well. With a laser it also finds walls, trees and roofs; **without one it only guesses what lies beside the road, and a person or an agent has to read it off**:

1. `look` writes `sheets/` (enlarged pieces with a grid in metres) and `strips/` (the photo pulled straight, 300 m of the lap a picture). Go through all of them, the whole lap, both sides.
2. The road's edges first: where the drawn line lies beside the white one, an `[[edge]]`, then `trace` again. Everything beside the road is counted from its edge, so the road has to be right before the rest is read.
3. **Bridges and tunnels** next, before anything that stands beside the road: `circuit.py crossings` lists all that passes over the lap and under it, and draws each. Where two signs agree it writes the entry by itself (`auto`); look at every picture with a `?` and write its entry, starting from the one it proposes; `trace` again. `references/levels.md`.
4. Then `recipes/ID.strips.toml`: pit lane, run-off, gravel, paint, barriers, kerbs, each as `[metre of the lap, metres past the edge]`. `references/corrections.md`, "Read off the strips".
5. `look` again draws it all over the photo. Compare, put right, until it lies on what one sees.
6. `look` also makes `look.html`, a page for the person: it takes them through the doubtful places one by one and lets them correct by mouse. Give them its path when your own reading is done. What they save goes beside the recipe as `recipes/ID.fix.json` and counts over everything else: never write over it. Add to its lists only what they ask for. `references/corrections.md`, "The page".

**The pit lane** is read off by itself, slowly: where it leaves the road, where it comes back, the line between it and the track, the pit wall, the garages' front. It is the place where most things lie close together.

**The gate:** `ready` says "step 2, parsed: done": the width does not jump, the lane is joined at both ends and nothing stands in it, nothing lies across the road, no outline crosses itself, on both sides of every
metre there is a barrier or somebody has said that there is none. What looks wrong and is so in reality gets an `[[excuse]]` with a reason that somebody else can see in a picture; what stands on the road is never excused.

## Step 3: take stock

Out of the photographs, stretch by stretch: `PLACE.md` (what is seen), `recipes/ID.things.toml` (the same as a list: things with size, model and photograph; which barrier along every metre; which trees where and how
high), and for five to seven things by which one knows the place a model of its own in `recipes/ID.models/`, built with `circuit.py models` and laid beside its photographs. How, and how a model has to look:
`references/photos.md`, parts 2 to 4. Real in its outline and size, with as few triangles as that takes, and no face showing as a face.

`references/objects.md` is for reading the same things out of the view from above: grounds, colours, heights from shadows. Where the two disagree the photograph says what, the view from above says where.

**The gate:** `ready` says "step 3, inventory: done".

## Build, check, cure

**The ground first** (`references/ground.md`): everything stands on it, and nothing laid on it later may move it. Are its heights measured, drawn or rough? `check` says which, and names every paved place that is
uneven, at the wrong height or laid over a wall. That is cured before one looks at anything that stands on it.

`circuit.py build` puts everything together, checks it, colours the land and makes the Blender file. **It stops if the check finds a fault:** that lays the finished road on the photo and names every place where an edge wavers. Kerbs, paint and
gravel are measured from the road, so a bulge is cured in the recipe and traced again, never smoothed afterwards. How: "When an edge wavers" in `references/corrections.md`. A fault is cured in the step where it was made: a
wrong lane in the strips, a wrong hut in the list, never in what `build` makes. `build` itself says where ground comes through asphalt or a thing found no place: read what it prints.

If the person wants several agents on it (it costs more), one reads the road, one takes stock, one builds, another who built none of it checks, and faults are cured: `references/agents.md` says who does what, what to tell each, and what the
checker looks at. Working alone, use its list for the checker on your own work.

The models that are there already are in `references/kit.md`.

**The .blend** is live: guides, outlines and points with Geometry Nodes, quads, nothing baked. Move a point of `Road_Main_Spline`, and kerbs, run-off, walls and land follow; the text "Read me" in the file
says the rest. It is made anew each time: changes by hand belong into a copy, or into the recipe.

**A long road,** more than some 20 km, is not one map. `scripts/way.py` cuts it into tiles with one line, one flat map and measured cuts between them, and keeps a board of who works at which: `references/long.md`.
It gathers, cuts, measures the cuts, draws each tile's road after its own paint, and lays a tile out as a live Blender file. The steps above want a closed lap; a tile goes by `references/long-tile.md` alone; `references/long-entries.md` has every entry of its list, `references/long-recipe.md` every key of the road's recipe.

**Several levels:** the lap may cross itself on a bridge, run through tunnels and pass below streets: `references/levels.md`. Two pieces that meet at one height cannot be built, nor can anything of the kind over the start line.

## Before it is handed over

- `ready` says "done" three times without `--anyway`, and every excuse has a reason that holds.
- `check` ends without an error: no edge wavers, each lies on the photo's. Look at its pictures `unrolled/*.jpg` once round the lap all the same. It also lays the road's height beside the laser, or says without
  one whether it is even: read it, and look at its drawing of the place everybody knows the circuit by. Every `edges_are_right` has a reason that somebody else can see in the photo.
- `ID.blend` was opened (`blender -b`), its nodes gave no warning, and you looked at pictures from its cameras: even numbers stand at the height of a driver's eyes, odd ones in the air; and once from straight
  above beside the photo. The pits and the paddock without buildings and trees, in low light: is what is paved flat, and does it end at each wall? Pits, start and the things one knows the place by: beside a photograph from the same spot. Does anything float, or stick in the ground? Do the trees stand as near and as high as there?
- Every source has its line in the text "Read me" of the Blender file, and every guess is named there. Say which licences the person has to keep if they give it on: OpenStreetMap's ODbL and the credit lines of surveys and pictures.
