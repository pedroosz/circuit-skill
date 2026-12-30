# Built-in models

These models come with the tool, in `scripts/blender/kit.blend`. Look here before you make a model of your own. Use the name as `model` in the [list of things](photos.md#3-the-list).

**On this page:** [Stands and pits](#stands-and-pits) · [Over the road](#over-the-road) · [Barriers](#barriers) · [Fences](#fences) · [Small buildings](#small-buildings) · [Boards and signs](#boards-and-signs) · [Masts and poles](#masts-and-poles) · [Plants](#plants) · [Your own models](#your-own-models)

Sizes are width × depth × height in metres. A star (*) means the model is made for rows: it is stretched a little so that no gap is left, not even in bends.

## Stands and pits

| Name | Size | |
|---|---|---|
| `stand_roof`* | 18.9 x 17.1 x 19.5 | |
| `stand_covered`* | 7.6 x 14 x 9.9 | |
| `stand_seats`* | 6.4 x 9.2 x 6.9 | |
| `stand_seats_high`* | 6 x 13.7 x 10.6 | |
| `stand_benches`* | 7.2 x 15 x 7.5 | Its place is its front edge |
| `stand_stairs` | 1.5 x 9.1 x 6.8 | |
| `stair_tower` | 6 x 16.1 x 13.1 | |
| `pit_garage`*, `pit_garage_grey`* | 7.9 x 13.4 x 13 | |
| `pit_barrel`* | 7.6 x 14.9 x 9.1 | |
| `pit_barrel_long` | 117.9 x 14.9 x 10.3 | |
| `pit_flat`* | 7.6 x 17.4 x 8.9 | White, its flat roof 16.5 m deep |
| `pit_wall`* | 4 x 0.4 x 1.4 | |

## Over the road

| Name | Size | |
|---|---|---|
| `gantry` | 30.9 x 2.4 x 8.2 | |
| `gantry_arm` | 29.7 x 3.4 x 7.6 | |
| `gantry_slim` | 18 x 0.9 x 7.2 | 17.2 m between its posts |
| `wire_lamps` | 41 x 2 x 9.2 | |
| `road_bridge` | 40 x 10.9 x 10.8 | |
| `foot_bridge` | 48.1 x 16.1 x 8.3 | |
| `foot_bridge_arched` | 51.4 x 10.9 x 13.3 | |
| `foot_bridge_covered` | 47.2 x 12 x 10.4 | |
| `foot_bridge_truss` | 49.2 x 4.6 x 7.5 | Its ends lie on hills |
| `foot_bridge_ramps` | 89.2 x 99.6 x 17.9 | |
| `foot_bridge_bow` | 46.4 x 4 x 9.8 | |
| `foot_bridge_lattice` | 67.8 x 14.2 x 10.4 | A house at each end |

## Barriers

| Name | Size | |
|---|---|---|
| `steel_barrier`* | 4 x 0.2 x 1.2 | |
| `guard_rail_2`* | 4 x 0.2 x 0.8 | Two rails, one above the other |
| `guard_rail_3`* | 4 x 0.2 x 1.1 | Three rails, one above the other |
| `tyre_wall_belt`* | 2 x 2 x 1.2 | Tyres behind a belt. Also with `_white`, `_red`, `_blue`, `_yellow` at the end |
| `tyre_stack`*, `tyre_stack_white`* | 0.6 x 0.6 x 1 | |
| `plastic_block`* | 1.5 x 0.6 x 1.2 | Blocks of plastic |
| `wall_smooth`* | 4 x 0.3 x 1 | |
| `wall_fence`* | 4.1 x 0.6 x 2.8 | A fence that stands on `wall_smooth` |

For a smooth wall with its fence, a line in `barriers` with a `colour` and `fenced` is the better way. It sets both at once.

## Fences

| Name | Size | |
|---|---|---|
| `fence_mesh`* | 3.1 x 0.4 x 3.2 | |
| `fence_rail`* | 3.1 x 0.1 x 1.6 | |
| `fence_wire`* | 3.1 x 0.1 x 1.6 | |
| `fence_end` | 1.1 x 0.1 x 1.8 | |
| `debris_fence`* | 4 x 0.5 x 3.6 | Wire, on posts that lean in at the top |

## Small buildings

| Name | Size |
|---|---|
| `hut_timing` | 5.6 x 4.3 x 3.6 |
| `marshal_post` | 2.2 x 2.2 x 2.7 |
| `marshal_hut` | 3.2 x 3.1 x 4.9 |
| `shed` | 28 x 9 x 4.9 |
| `water_tank` | 14.2 x 13.9 x 6.5 |

## Boards and signs

| Name | Size | |
|---|---|---|
| `board_brake_100`, `board_brake_50` | 1.2 x 0.1 x 1.5 | |
| `sign_rain_later`, `sign_slow_toast`, `sign_warm_socks` | 4 x 0.1 x 2.3 | With words |
| `sign_wall`*, `sign_wall_blue`*, `sign_wall_red`*, `sign_wall_green`*, `sign_wall_yellow`* | 8.2 x 2.4 x 6.8 | Without words |
| `slope_board`, `slope_board_blue`, `slope_board_red`, `slope_board_green` | 12.6 x 6.2 x 3.7 | Without words, for a bank of 27 degrees |
| `sign_tower` | 8.8 x 9.8 x 30.4 | Without words |

## Masts and poles

| Name | Size |
|---|---|
| `mast_lattice` | 9 x 9 x 58.6 |
| `pole_power` | 2.3 x 0.3 x 10.6 |

## Plants

| Name | Size | |
|---|---|---|
| `tree_broad` | 9.5 x 9.6 x 9.8 | |
| `tree_tall` | 8.3 x 8 x 15.9 | |
| `tree_oak` | 11.5 x 11.4 x 8.6 | |
| `tree_beech` | 14.1 x 13.4 x 22.1 | |
| `tree_spruce` | 7.8 x 7.8 x 24.4 | |
| `tree_gum` | 10.9 x 11.4 x 13.6 | |
| `tree_palm` | 6.2 x 6.7 x 12.9 | |
| `tree_thorn` | 8.6 x 8.9 x 6.9 | |
| `scrub_round` | 3.1 x 3 x 2.4 | |
| `shrub` | 2.3 x 2.1 x 1.7 | |
| `vine_row`* | 10 x 0.9 x 1.9 | A row of vines, 3.3 m to the next |

## Your own models

[Model it](photos.md#4-model-it) explains how to make one. If a name is unknown, `scripts/blender/make.py` puts a plain box there.

**For one track.** `circuit.py models` turns your small text files into two files in `~/.cache/circuit-work/for-blender/NAME`:

- `models.blend` holds an object pair for each model, `NAME best` and `NAME middle`. They are in metres, front to the north, foot at zero. The custom property `repeat_m` is the length in a row, or 0.
- `models.json` holds their outlines.

**For every track.** `python scripts/models.py kit` puts the models from `scripts/blender/models` into the built-in box, and their sizes into `kit.json`.
