# Colours and the Blender file

This page covers the last steps: colouring the land, what is inside the Blender file, and how to check the result.

**On this page:** [Land colours](#land-colours) · [What is in the Blender file](#what-is-in-the-blender-file) · [Render a picture](#render-a-picture) · [Check the result](#check-the-result)

## Land colours

`circuit build` takes the colours of the bare land from the aerial photo. It makes two small pictures: the land's colour, and what grows on it. `circuit tint NAME` does only this part. The pictures are in `~/.cache/circuit-work/for-blender/NAME`.

**What it leaves out.** Dark spots are trees or shadows, bright ones roofs, grey ones roads. Anything you drew is left out too. The land's colour is then continued under all of these, with one point for every 4 m.

**A sharp photo gives two more.** With points of 1.2 m or less, `tint` also makes:

| Picture | What it shows |
|---|---|
| `ground_photo.jpg` | The land as sharp as the photo, down to 0.25 m a point. Trees, their shadows, roads and roofs are gone from it, and the grass goes on under them |
| `ground_worn.jpg` | Where paved ground is darker or lighter than usual, such as rubber and patches |

Both go into the Blender file, which grows by about 20 MB for 4 square kilometres.

**Brightness.** Every photo is as bright as its maker liked it. So brightness is set to the usual value for land: green 0.115, golden 0.16.

**What grows there** comes from the colour alone: grass, dry grass, golden grass or pale earth.

Compare the pictures with the photo. Two things to know:

- Woods stay dark, because no ground shows between the trees.
- The pictures are as large as the photo. If the road comes within 100 m of its rim, `tint` says so.

## What is in the Blender file

`circuit build NAME` makes the whole track as editable curves, outlines and points, with Geometry Nodes on them. **Move a point of `Road_Main_Spline`, and everything beside the road follows.**

![Blender's window with a finished track, and the road's settings on the right](../images/blender.jpg)

*The road is chosen. Its settings, such as the kerbs' width and height, are on the right.*

| | |
|---|---|
| **Units** | Metres. x is east, y is north, zero is the map's zero |
| **Surfaces** | Quads |
| **Cameras** | 17. `01` shows the whole track. Odd numbers are in the air, even ones at the driver's eyes |
| **Help** | The text "Read me" inside the file says how to change what |

The file holds everything and needs no add-on. The text "Read me" also lists the sources and their licences.

### Surfaces

Asphalt, concrete, gravel, grass, soil and paint are made by shader nodes, so they stay sharp however close you come. The photo gives the land its colour, and the nodes add what no photo from a plane shows: blades, stones and cracks. Without a photo the ground has one colour for each kind, with the same blades and stones.

To change one, open its material in the Shader Editor.

### Models

`kit.blend` brings 75 free models of trees, stands, walls and huts ([credits](../CREDITS.md)). Your own models go before one of the same name. If there is no model for a thing, a plain 4 m box stands in.

### What is guessed

- which way a tree is turned
- the colour of a house nobody described
- the hills beyond the measured land

### For developers

The parts are in `scripts/blender/`: `nodes.py` holds the nodes, `graph.py` builds them, `surfaces.py` makes the materials, and `parts.py` and `fit.py` help.

## Render a picture

This renders one picture without opening a window:

```sh
blender -b my_ring.blend --python-expr "import bpy; s = bpy.context.scene; s.camera = bpy.data.objects['01 whole circuit']; s.render.filepath = '/tmp/one.png'; bpy.ops.render.render(write_still=True)"
```

## Check the result

1. **From straight above.** Put a view from above beside the same piece of the photo, for the whole lap. Kerbs, gravel and walls in the wrong place show at once.
2. **From the driver's seat and the air.** Go round with the cameras.
3. **Walls that no laser saw.** Find them by their shadows. The wall stands at the edge of the dark line, on the side towards the sun.
