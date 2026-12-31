# Finding data

How good a track gets depends on the data for its place. `circuit new` looks through the sources it knows. This page helps when it finds nothing good, or when you want something better.

**On this page:** [What good data looks like](#what-good-data-looks-like) · [Where to look](#where-to-look) · [More data](#more-data) · [Heights from a map server](#heights-from-a-map-server) · [Contour lines](#contour-lines) · [Kinds of points](#kinds-of-points) · [Worldwide sources](#worldwide-sources) · [Common traps](#common-traps)

## What good data looks like

You need two things: **heights** and a **picture from above**. Look for them separately, because a place may have one without the other. In both tables, take the highest row you can get.

**Heights**

| | Source | What you get | What is missing |
|---|---|---|---|
| 1 | Laser, 4 or more points per square metre, with colour or intensity | Nearly everything: road, bank, kerbs, run-off, walls, trees, roofs | Bumps under 5 cm |
| 2 | Laser with few points or no colour, plus an aerial photo | The same, with edges from the photo | Most kerbs, which you add by hand |
| 3 | Terrain model with cells of 0.5 to 2 m | Road heights to a few centimetres, bank, level yards, walls as steps | Kerbs, barriers, trees, roofs |
| 4 | Terrain model with wider cells, or contour lines | Climbs, hollows and the shape of hills | Bank, walls and level yards. Everything is off by some decimetres |
| 5 | Worldwide 30 m model | The hills around the track | Everything finer. Houses and trees are mixed in |

**Picture**

| | Source | What it shows |
|---|---|---|
| A | The laser's own colours, or an open aerial photo of 10 to 50 cm | Edges, kerbs, paint, patches |
| B | Satellite picture of 2 m (South America) | Edges to about 1 m, run-off, stands, single trees. No kerbs |
| C | Sentinel-2, 10 m, worldwide | Only the colours of the land and the season |

### What `fetch` tells you

`fetch` names the step your data is on:

| Step | Data | Result |
|---|---|---|
| 1 | Laser with colours | Everything is measured, road heights to 1 or 2 cm |
| 2 | Laser and an aerial photo of 0.6 m or finer | The same. The tool finds the shift between the two |
| 3 | Laser alone | Edges only where the asphalt ends |
| 4 | Photo and a height model | With cells of 2 m or less, road, bank, yards and terraces are measured. With wider ones, only the hills are. No barriers |
| 5 | A 2 m picture, or a photo without fine heights | Road and run-off. Rough hills |
| 6 | The open map alone | A line, a guessed width, rough hills |

**What is not measured is not made up.** Put it in by hand and list it under `guesses` in the recipe.

## Where to look

### Laser surveys

Search for "lidar open data" with the country, region and city. Good places to start:

- the survey office of the country or city
- the list of open Entwine tiles at usgs.entwine.io
- the registry of open data on AWS
- OpenTopography

Many European countries, the United States, Canada, Japan, Australia, New Zealand and some big cities elsewhere have laser data.

Tiles (`ept.json`) are best, because only the part you need is downloaded. Otherwise put plain LAZ files into a folder.

### Aerial photos and terrain models

Look at the map office's servers. They are called WMS, WCS or WMTS.

1. Ask the server what it has (its "capabilities").
2. Ask for a small picture of the exact place. A layer that covers a whole country can be empty at your track.
3. Read the terms. "Free to view" does not mean "free to use".

For drone flights, try OpenAerialMap. It mostly has nothing, but sometimes a picture of 5 cm.

### Never use these

Google, Bing, Apple and Esri maps forbid tracing. Take nothing from games or their tracks either.

### Write down for every source

Address, date, the licence word for word, the credit it asks for, and what is uncertain.

## More data

The file `surveys.toml` lists the sources that `new` searches:

| Kind | Places |
|---|---|
| Laser | United States, France, one Brazilian city |
| Height servers | United States, Wallonia |
| Photos | Wallonia, United States, France, Spain, Netherlands, Switzerland, Bavaria, New South Wales |
| 2 m pictures | South America |

It also has addresses where you can download files by hand. To add a source, add one more block to that file.

For another place, search "lidar point cloud open data" and "orthophoto WMS" with the country, region or city.

## Heights from a map server

Many survey offices only sell or give out their terrain model for a whole province, but show it on a map server. Such a server can tell the height at any point.

**How to find one.** Search for: terrain, elevation, relief, DTM, DEM, MNT, DGM, MDT, and the country's own words.

**Test it first.** Ask for one place. The answer must be a number in metres, not a colour. A server that only shows the shadows of hills is no use.

**Use it.** Put its address into the recipe:

| Key under `[heights]` | What it does |
|---|---|
| `ask` | The address of an ArcGIS service |
| `cell_m` | How closely to ask at most (2). Wider than that counts as a guess, not as measured |
| `unit_m` | Metres in one unit of the server |

**What happens.** The tool asks widely at first, then more closely at the road and wherever an answer was unexpected. This takes some minutes, with three questions at a time. Answers are kept in `asked.npz`, so a second `fetch` continues where the first one stopped.

At the end it asks for 1000 other places and prints how far off the land is there. Read that line.

For WCS or GeoTIFF sources, save the piece you need into a folder and use `folder` under `[heights]`.

## Contour lines

Take contour lines only when there is nothing better. One finer source fixes the pits, the bank and the walls at once. No amount of care afterwards does.

| Key under `[heights]` | What it does |
|---|---|
| `contours` | A GeoJSON file, or one layer of an ArcGIS server. A list combines several |
| `field` | The name of the height field, if it is unusual |
| `true` | A field that says how exact each line is |
| `true_m` | How far the land may miss the lines (0.3) |

The land bends as little as possible between the lines, so there are no terraces and no flat hilltops. Where two maps differ, the more exact one counts.

**Bank, small crests, kerbs and ditches are not in contour lines.** List them under `guesses` and never invent any.

Such land lies some decimetres beside the road's true height. The tool lifts or lowers it softly until it meets the road and pit lane, and keeps it smooth where it is paved. Measured ground is never changed like this: see [Ground](ground.md). Walls, terraces and banks are found either way.

## Kinds of points

A laser survey gives every point a number for what it hit. The tool knows the standard numbers: ground, plants, houses, mistakes.

Many surveys add their own numbers, and the same number can mean different things. In one survey, 20 is ground to leave out. In another, it is everything that stands on the ground.

`fetch` prints how many points there are of each kind. Look up what a number means on the survey's page, then translate it with `kinds` in the recipe:

| Word | For |
|---|---|
| `ground`, `plants`, `house`, `water` | what they say |
| `mistake`, `unknown` | wrong or unclear points |
| `object` | trees, cars, rails and bridge decks together |

Objects do not count as land. The road's height is still read from them, because on a bridge the road is one. Objects that let some light through are taken for leaves.

## Worldwide sources

| Source | What for | Credit |
|---|---|---|
| **OpenStreetMap** (Overpass) | The lap, streets, houses, water, woods | ODbL, see below |
| **Copernicus GLO-30** | 30 m heights. One-degree files in the open bucket `copernicus-dem-30m` on AWS | "produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved" |
| **ESA WorldCover 2021** | Whether each 10 m is wood, grass, field, houses or water. Good for far land | CC BY 4.0, "(c) ESA WorldCover project, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium" |
| **CBERS-4A WPM** | 2 m pictures of South America | CC BY 4.0, "CBERS-4A WPM, INPE" |
| **Google Open Buildings, Microsoft** | Houses where the open map has few | CC BY 4.0 and ODbL. Check on the day. Or draw the roofs yourself |

**WorldCover** files cover three degrees each: `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/`.

**CBERS-4A** comes with `satellite = "cbers4a"` under `[photo]` in the recipe; `new` writes the lines for you in South America, behind a `#` if a laser survey has the colours already. The files are two gigabytes on a slow server that turns crowds away (error 429). `fetch` takes only the rows it needs, one request at a time. Leave it that way. It prints the scenes there are, with their dates: choose one with `scene`. Colours are raw, so set the asphalt to neutral grey first.

### Keeping OpenStreetMap data apart

Its licence (ODbL) applies to everything made from it. So the tool keeps houses and streets in a file of their own. The road line comes from laser or picture, never from the open map.

If you have only 30 m heights and no picture, the line can only come from the open map. Then the road is under the ODbL too, and the track's list of sources says so.

## Common traps

### Position

- **Map and picture can be 10 m apart**, and so can two pictures. Choose the one the road is measured in, and move the others to it.
- **A satellite's colours lie 9 to 15 m off its sharp grey picture**, differently each time. `fetch` measures and corrects this. If you read a satellite picture yourself, do the same.
- **Bridges over the road:** the laser sees the deck, not the road below. In a tunnel it sees nothing of the road. See [Bridges and tunnels](levels.md).

### Width and edges

- **Published widths** often include the kerbs, or name only the widest place. Measure.
- **Look twice at an unusual width, or asphalt beside asphalt.** `check` names the places where an edge wavers, `ready` those where the width jumps. A clean track has few, an old one with many variants many. Trace those by hand.

### Heights

- **Laser points scatter** by 5 to 10 cm on asphalt, and flight strips differ by some centimetres. Smooth along the road, and look for steps where strips meet. Never pass this noise on as bumps.
- **30 m heights on flat land are mostly noise**, houses and trees. Smooth them strongly or use a plain, and invent no hills. If the track has climbs, tell the person: they will be soft and partly wrong.
- **Without a laser, bank, bumps and kerb shapes are guesses.** Enter them by hand, keep them small, and list them as guesses.

### Season

Take a picture from the season you want to show. Otherwise the grass has the wrong colour.
