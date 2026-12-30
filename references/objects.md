# Objects seen from above

An aerial photo shows **where** a thing is, **how large** it is and **which colour** it has. This page helps you find things in it. [Photos from the ground](photos.md) then tell you what they are and how high. Both go into the same lists.

**On this page:** [1. List what you see](#1-list-what-you-see) · [2. Measure heights from shadows](#2-measure-heights-from-shadows) · [3. Write it in the right place](#3-write-it-in-the-right-place) · [4. Look at the result](#4-look-at-the-result)

## 1. List what you see

Go through the photo in pieces of about 400 m, enlarged. `look` makes such sheets along the lap.

For each thing, write down:

- what kind it is and its colour
- its corners or middle, in metres on the map
- which way it is turned
- for a row: how many, and how far apart
- its height, and how you know it
- how sure you are

### What to look for

| Where | Things |
|---|---|
| **Beside the road** | Stands: long bright strips with cross lines |
| | Tents: rows of white pyramids |
| | Gantries and foot bridges: a thin line and its shadow over the road |
| | Tyre and steel walls: thin dark lines that follow the run-off |
| | Pit building, race control, halls, marshals' huts, light masts, big screens, high fences |
| **On the ground** | Painted run-off, gravel, grass short and long, bare earth, salt or sand |
| | Newer and older asphalt: two greys. An old lap that is no longer used |
| | Service roads, wheel tracks, car parks |
| **Further out** | Single trees with round shadows, hedges, woods, houses, streets, water, fields and their colours |

Do not copy boards, logos, writing or painted names. Use a general model instead. Photos and videos of the place are for understanding, not for copying.

### Two common mistakes

**Taking the shadow for the thing.** A thin dark line over the road is mostly the shadow of a gantry or bridge some metres away. Placed on its shadow, its foot lands on the asphalt. Find the pale line that belongs to it. Then check with a small program that every foot is at least 1.5 m from the road's edges.

**Leaving a gap between walls.** Real barriers overlap or join. Close the gap, unless the photo shows one. Tyres begin and end in the wall behind them. A gantry's foot stands behind the wall.

## 2. Measure heights from shadows

> height = length of the shadow × tangent of the sun's height

The sun's height comes from the picture's day and hour. This is good to about 1 m in a picture with 2 m cells. If you have a laser survey, use that instead.

## 3. Write it in the right place

| What | Where | How |
|---|---|---|
| Pit lane, run-off, gravel, paint, barriers, kerbs | `recipes/ID.strips.toml` | [Read off the strips](corrections.md#read-off-the-strips) |
| Stands, gantries, bridges, huts, boards, masts, and rows of them | `recipes/ID.things.toml` | [The list](photos.md#3-the-list) |
| Which barrier, which trees | `recipes/ID.things.toml` | [The list](photos.md#3-the-list) |
| Grounds far from the road, houses, single trees | `recipes/ID.drawn.json` | [Drawing everything yourself](corrections.md#drawing-everything-yourself) |
| Large colours of the land | made by `circuit.py tint` | [Land colours](blender.md#land-colours) |
| Streets, houses, water and woods nearby | come from OpenStreetMap by themselves | `town_m` in the [recipe](recipe.md#how-far-it-reaches) |

### Which model to use

1. Try the [built-in models](kit.md) first.
2. Then try one of them in another colour, length or `scale`.
3. Make a new one only if the thing is seen often, or if people know the place by it. Two or three such things make a place. Twenty only make work.

Name a new model by what it is, not by the place. It goes into `recipes/ID.models`, or into `scripts/blender/models` if many tracks can use it. [How to model it](photos.md#4-model-it).

## 4. Look at the result

Use the cameras of the .blend: from eye height and from the air, near and far. Then once from straight above, beside the photo at the same scale.

Ask yourself: would somebody who has been there know where they are?
