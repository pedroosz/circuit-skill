# The ground

Everything stands on the ground, so it is made first. Paint, kerbs, barriers, houses and trees are laid on it later and never move it.

Read this page when `check` complains about the ground, or when a yard, wall or building looks wrong. If a thing does not fit the ground, either the thing is in the wrong place or the ground was wrong before. Find out which, and fix that one.

**On this page:** [First: how good are your heights?](#first-how-good-are-your-heights) · [The rules](#the-rules) · [Walls, terraces and banks](#walls-terraces-and-banks) · [Common problems](#common-problems) · [What `check` looks at](#what-check-looks-at) · [Fixing a place](#fixing-a-place)

## First: how good are your heights?

Everything else depends on this. The tool uses three words:

| Word | Source | What you can trust |
|---|---|---|
| **Measured** | A laser, or a terrain model with cells of 2 m or less | Everything, even the road's fall from side to side |
| **Drawn** | Contour lines, or cells up to 20 m | The shape over a hundred metres. Each place is wrong by some decimetres. Walls are smeared and bank is missing |
| **Rough** | Wider cells, and the world's 30 m model | A hill is where it says. Nothing smaller is true |

The tool tests how wide the cells really are. Many servers answer for any place you name, but from cells ten times as wide. The code is `known` in `scripts/ground.py`.

**Look for a better source first.** An even yard at the wrong height is as wrong as a lumpy one, and smoothing cannot fix it. So go through [Finding data](data.md) again, even if you already have a coarse source. Write down what you looked for and did not find.

## The rules

These rules explain what `build` does, and why.

### What may move

- **Measured land stays as it is.** Only its steps and the earth inside buildings are changed.
- **A guess bends to what is known.** Drawn and rough land is softly lifted or lowered until it meets the road and pit lane. On paved ground it gets no waves shorter than the source could know.
- **The building comes to the ground,** never the other way round. Otherwise yards would follow the houses.
- **Road and land join once,** and only as wide as they differ. If both say the same, nothing is blended. A join that is always wide spoils good ground.

One limit: things narrower than two squares of the land are not in it. If the survey took the foot of a wall for ground, that foot is removed, and the top of a sharp ridge goes with it.

### How a building stands

Its floor lies at the ground along its front. From there:

- where the ground falls away, it stands on masonry
- where the hill is higher than the floor, the earth inside is dug away
- a long building on an even fall steps down with it

The ground beside it does not move at all.

### What paved ground looks like

Tarmac lies in even planes that run into each other and into the road. A change of level is an edge, not a slope.

A ramp for cars is such a plane too. It may be up to about twice as steep as the lap's steepest climb. Beside a banked bend, it may be twice as steep as the bank.

Anything steeper is a wall, a bank or a stair. There the paving ends at the top and begins again at the bottom.

### In which order

Anything that is bent or dug too early hides what was there. So each step works on the one before:

1. Read the heights.
2. Find the steps.
3. Bend a guess to the road.
4. Even the paving between the steps.
5. Dig out the buildings.

### How much is allowed

**Limits come from the place.** Its own road says how uneven and how steep a yard may be. The land's own squares say how far it may lie beside its source. A number that was right for one track is not a rule.

**Nothing says more than the source knows.** With cells wider than 2 m, a wall cannot be told from a bank. It becomes earth, as wide as the source shows it. Two steps closer together than two squares cannot both be drawn. They stay as measured, and `check` names the place.

## Walls, terraces and banks

Heights are stored on a grid of squares. The grid knows that there is a wall, but not where between two points. A wall that runs slanting across the grid then looks like a saw, though every number is right. No check of heights sees that. A picture shows it at once.

So `build` looks for these steps first. Blender, the outlines and the check all use that one list. The code is `scripts/blender/steps.py`.

### How it tells them apart

| | Wall | Bank |
|---|---|---|
| **How it is found** | The whole rise lies between two neighbouring points, again and again along a line | The rise takes several points and is steeper than any road there |
| **What happens to the land** | Points on both sides move to the line, at the upper or the lower level | It keeps its shape |
| **What happens to paving** | It ends at the wall | It ends at the top and at the foot |

**Masonry or earth?** If road or paving lies at the step, masonry holds it and it is upright. Otherwise it is earth, about as wide as it is high.

### How a wall is drawn

- **Its line** has as few straight pieces as fit, as somebody would build it. Where the pieces keep turning the same way, it becomes an even curve.
- **Points half way up** are a stone, a ledge or the wall's own face. They go to the upper or lower level.
- **Its width** comes from the source, because the land's squares are often wider. The source also tells whether a wall goes on where the squares lose it.

### Where a wall ends

A wall is followed until it has faded into the ground. If most of its height is gone all at once, there is a gate. What still rises behind it is the gate's ramp. A gap that somebody drives through is no wall, however well its two ends line up.

Beyond the end, both pieces of an outline lie on one level and touch. So no strip of grass runs on across the yard. A step that closes on itself, such as an island or a basin, leaves one piece inside and two around it.

A building dug into the hill has such an edge along its outer walls: down at the floor inside, up on the ground outside. Paving ends there too.

## Common problems

These come up at every track, mostly around the pits, because most things lie close together there.

### Buildings

| Situation | What goes wrong | How it should be |
|---|---|---|
| A yard beside a building on a slope | The ground was brought to the building, so the yard ramps up to the wall | The yard as it is, the building on a plinth or dug in |
| A long building on a slope | It stands level, one end buried and one in the air. Or it leans | The floor climbs with the site, the walls stay upright |
| A row of buildings down a hill | Each pulls its own piece of ground: humps in the tarmac like a staircase | One even fall. Each building, or each bay of a long one, has its own floor |
| A building dug into a slope, open in front or at a side | The yard hangs in rags over the pit it stands in | The yard ends at the outer wall and begins again on the floor |
| A building behind a barrier, close to run-off | The hollow or hump around it reaches into the run-off | The run-off's own ground up to the barrier |
| A path or stairs at a stand | It follows the ground made for the stand | Its own even fall from end to end |
| A stand on a natural bank | Made level, with a cliff behind or a wall in front | Front row at the foot, the hill dug away under the seats |

### Beside the road

| Situation | What goes wrong | How it should be |
|---|---|---|
| Paved ground beside the road | Heights from two sources, or one of them smoothed: a lip or gutter along the edge | One surface across the edge |
| The wedge between two roads side by side | Each road holds its own strip of land: a ridge or trench between them | The wedge carried from one edge to the other |
| Ground at the foot of a bank | The bank's slope goes on into the tarmac | The slope ends where the paving begins |
| A road under the lap, or a bridge over it | The source shows the deck: a wall across the road, or a trench under it | The ground as beside the bridge, with `under_bridges`. The bridge itself is an entry: see [Bridges and tunnels](levels.md). `check` finds a wall across the lap and gives the outline to paste |

### Walls and terraces

| Situation | What goes wrong | How it should be |
|---|---|---|
| Paddock above, pits below | A coarse source smears the wall into a slope with tarmac on it | Two level grounds and a wall or bank |
| One paved outline over both terraces | Tarmac runs down the bank, or climbs the wall in spikes | Two outlines, one ending at the top, one at the foot. `build` cuts them |
| A wall slanting across the grid | A saw, or a curtain with folds | One straight line, with the land's points moved to it |
| A wall that bends, such as a terrace or the outside of a banked turn | A few straight pieces with corners, up to a metre off | An even curve |
| The corner of a terrace, or one cut off | The wall falls apart at its tip. The ground cuts the corner short or lies on itself | One wall round the corner, with a point of the ground on each side right in it. A gate beside it stays open |
| A gate with a ramp behind it | The wall goes on across the gate, or the ramp loses its tarmac | The wall ends at both posts, the ramp is paved |
| A steep way between two yards | Taken for a bank, so grass grows on it | Paved, up to twice the lap's steepest climb. Beyond that, the photo decides. Say so with an `[[excuse]]`, `what = "steep"` |
| Two walls or kerbs a stride apart, a stair of terraces | The squares hold only one of them: a zigzag | Left as measured, and named. Make it a thing if it is seen from the road |
| Stones, a ledge or a stair at a wall's foot | Bumps in the yard along the wall | The yard's own level up to the wall |
| Stairs to an underpass, a shaft or a pit in a yard | A crater, and the lane beside it sinks towards it | Level ground, with `rebuilt`. The railing or grate is a thing |

### Problems with the source

| Situation | What goes wrong | What to do |
|---|---|---|
| The same yard from a photo and a map | Two sheets at nearly one height: patches of one show through the other | One laid upon the other, layer over layer, both cut at the same steps |
| The survey ends in the middle, at a border or river | The last heights are carried on as if they were known | Find another source for the rest. `fetch` says how much has none |
| Two files of heights over one place, one of them finer | The one whose name comes first is taken | The finer one, wherever it has data. The ground counts as good as the widest cells the lap lies in |
| Heights in feet, or in another country's degrees | Hills three times too high, or places a street away | Set `unit_m` in the recipe. `fetch` compares with places it did not use |
| Heights and photo from different years | A platform, wall or pit in a run-off that the photo shows level | Compare both dates. Draw the outline in `rebuilt`, so the ground continues from around it |
| A flat place with a rough source | Noise of a metre, with trees and roofs in it, taken for hills | `trace` evens rough heights over some 70 m. What is left is a guess: say so in `guesses` |

## What `check` looks at

`build` runs `check` before it makes the Blender file. It tests what is paved and what lies beside the road, because a fault shows most there.

| Question | How it decides |
|---|---|
| **At the right height?** | Only against a measured source. The squares cannot follow the edge of a wall, so that much is allowed and no more |
| **Even?** | It lays a straight piece on the ground, like a builder's level. The road sets the limit, or the source if it was measured more uneven there |
| **Right beside its walls?** | It compares the top and foot of each wall with the source, because points were moved there |
| **Does paving end at the walls?** | It names outlines, strips, lanes and yards that go on over a wall. `build` cuts outlines by itself. Make a strip or lane narrower by hand |
| **Too steep to be paved?** | It names the place and the outline. Look, then cut the outline in the recipe, or excuse it with a reason |
| **Steps close to the road?** | Look up each one in the photo. If you see a wall, it is right. If it is level today, or a shaft or stair, use `rebuilt` |
| **Does it meet the road?** | Any difference becomes a slope beside the edge |

At the end, `build` tests whether the Blender file has the ground it was given. It also names buildings on high masonry. That nearly always means one of two things:

- the building's place, turn or `foot_m` is wrong
- there is another storey below, which a photo shows

## Fixing a place

1. **Look first,** from above and in a photo, before you change anything.
2. **Fix it where it was made:** another source, the outline, or the building's place.
3. **Never smooth the written ground.**

Then look at the pits and paddock without cars, trees and buildings, in low light from the side. That shows even a wave as high as a hand is wide. No other picture does.
