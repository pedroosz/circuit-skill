# Words used here

These pages use a few words in a fixed sense. Skim this list once, and come back when a word is unclear.

## The track

| Word | Meaning |
|---|---|
| **Circuit** | The track or road you are making. The commands and files use this word |
| **Lap** | One time round, from the start line back to it |
| **Metre of the lap** | How far along the lap a place is, counted from the start line. "1200" means 1,200 m after the start |
| **Metres past the edge** | How far beside the road a place is, counted from the edge of the asphalt |
| **Bank** | The sideways tilt of the road, in degrees. A plus sign means the right edge is higher |
| **Crown** | A level road is slightly higher in the middle, so that rain runs off. The crown is how much it falls for each metre towards the edge |
| **Run-off** | The paved or gravel area beside the road |
| **Barrier** | Anything that stops a car: steel rail, concrete wall, tyres, fence |

## The data

| Word | Meaning |
|---|---|
| **Laser survey** (lidar) | Millions of measured points, taken from a plane. Each has a position and a height |
| **Terrain model** | A grid of ground heights, without houses and trees |
| **Cell** | One square of such a grid, or one dot of an aerial photo. Smaller cells show more |
| **Contour lines** | Lines on a map that join places of the same height |
| **Measured, drawn, rough** | How far heights can be trusted. See [Ground](ground.md#first-how-good-are-your-heights) |
| **Guess** | Anything that no data showed. The tool lists every guess, so somebody can correct it |

## The work

| Word | Meaning |
|---|---|
| **Recipe** | The text file with your settings for one track: `recipes/NAME.toml` |
| **Trace** | What the program finds by itself: road, edges and what lies beside them |
| **Sheet** | An enlarged piece of the aerial photo, with a grid in metres |
| **Strip** | The aerial photo pulled straight along the road, 300 m in one picture |
| **Work folder** | Where downloads and pictures go: `~/.cache/circuit-work/NAME` |
| **Tint** | The colours of the bare land, taken from the photo |

## Long roads only

| Word | Meaning |
|---|---|
| **Tile** | One piece of a long road, made by one worker |
| **Cut** | The place where two tiles meet |
| **Stretch** | One run of road through a tile. A tile has several if the road passes twice |
| **Rim** | The outer edge of the asphalt, beyond the painted line |
