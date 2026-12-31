# circuit

Turn a real race track or road into an editable Blender scene, using open data: laser surveys, aerial photos, height models and OpenStreetMap.

![Film of every step: find the road, get the photo and the heights, trace the edges, correct the lines on a page, then build road, ground, walls, buildings and trees in Blender](images/overview.webp)

Every step, on one track. [Open the film in full size](images/overview.mp4) (68 seconds, no sound).

![A finished track in Blender: a hairpin round a lake, with kerbs, run-off, tyre walls, buildings and trees](images/result.jpg)

That place at each step:

| ![Aerial photo of a hairpin and a lake](images/1-photo.jpg) | ![The same place as heights from a laser survey](images/2-laser.jpg) |
|---|---|
| **An aerial photo** shows the road's edges, kerbs and paint. | **A laser survey** gives the height of everything, down to the fences. |
| ![The photo with coloured lines along the road, walls and buildings](images/3-lines.jpg) | ![The finished model from above](images/4-model.jpg) |
| **The lines** are found by the tool, then corrected by hand or by an agent. | **The Blender file** is built from those lines and stays editable. The land comes from the photo; grass, gravel and asphalt are made by nodes. |

The tool finds the road and a first guess of what stands beside it. Here the walls, run-off and buildings were then drawn over the photo, which is the part that takes time.

### 1. Getting started

1.1 [Installing](references/start.md#install)\
1.2 [Making your first track](references/start.md#make-your-first-track)\
1.3 [Making it good](references/start.md#make-it-good)\
1.4 [How good it will be](references/start.md#how-good-will-it-be)\
1.5 [Limits](references/start.md#limits)\
1.6 [Words used here](references/words.md)

### 2. Data

2.1 [Kinds of data](references/data.md#what-good-data-looks-like)\
2.2 [Where to find it](references/data.md#where-to-look)\
2.3 [Heights from a map server](references/data.md#heights-from-a-map-server)\
2.4 [Contour lines](references/data.md#contour-lines)\
2.5 [Common traps](references/data.md#common-traps)

### 3. Road

3.1 [Settings](references/recipe.md)\
3.2 [Correcting it on the page](references/corrections.md#the-page)\
3.3 [Straights, bends and widths](references/corrections.md#one-road-not-a-thousand-edges)\
3.4 [Fixing uneven edges](references/corrections.md#when-an-edge-wavers)

### 4. Beside the road

4.1 [Pit lane, barriers and kerbs](references/corrections.md#read-off-the-strips)\
4.2 [Objects seen from above](references/objects.md)\
4.3 [Photos from the ground](references/photos.md#1-fetch)\
4.4 [The list of things](references/photos.md#3-the-list)\
4.5 [Built-in models](references/kit.md)\
4.6 [Making models](references/photos.md#4-model-it)

### 5. Ground

5.1 [How it works](references/ground.md#the-rules)\
5.2 [Walls, terraces and banks](references/ground.md#walls-terraces-and-banks)\
5.3 [Common problems](references/ground.md#common-problems)\
5.4 [Land colours](references/blender.md#land-colours)

### 6. Bridges and tunnels

6.1 [Finding them](references/levels.md#1-find-them)\
6.2 [Reading the pictures](references/levels.md#2-read-the-pictures)\
6.3 [Writing them down](references/levels.md#3-write-them-down)\
6.4 [What is guessed](references/levels.md#what-is-guessed)

### 7. Blender file

7.1 [What is in it](references/blender.md#what-is-in-the-blender-file)\
7.2 [Checking the result](references/blender.md#check-the-result)

### 8. Long roads (experimental)

8.1 [How it works](references/long.md#how-it-works)\
8.2 [Order of work](references/long.md#order-of-work)\
8.3 [Making one tile](references/long-tile.md)\
8.4 [What to write down](references/long-entries.md)\
8.5 [Putting it all together](references/long.md#putting-it-all-together)

### 9. Reference

9.1 [All commands](references/commands.md#all-commands)\
9.2 [Settings for long roads](references/long-recipe.md)

### 10. For agents

10.1 [How to use it with agents](references/agents.md)\
10.2 [The skill](SKILL.md)\
10.3 [Reading task for long roads](references/reading.md)

## Licence

The code and models are under [GPL-3.0-or-later](LICENSE). A few textures come from CC0 sources, listed in [CREDITS.md](CREDITS.md).

The tracks you make also carry the licences of the data they were made from. The text "Read me" inside the Blender file lists them, so read that before you share one. Names and logos of real tracks are often trade marks, so use a name of your own.
