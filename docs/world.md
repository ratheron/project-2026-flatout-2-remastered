# 4K World Textures & Sprites

**Changes:** the pictures of all tracks, arenas and stunts, skies and skylines, water, smoke, minimaps and the race display; barrels, tanks,
tyre stacks and pipes are round. Roads, obstacles and driving stay the same.

`gpu-pc` is a Linux PC with an NVIDIA card (24 GB or more); the other steps run on Windows. Before you start: `scripts/local.example.ps1`.
This copies the code to the places used below:

```powershell
. .\scripts\config.ps1; . .\scripts\lab.ps1; Sync-LabCode
```

## 1. How large may each picture be?

A race has 2 GB for everything, so a picture is only enlarged where you would see it.

```powershell
.\scripts\fetch-tracks.ps1                         # the game's track files to the Linux PC
```
```bash
bash scripts/coverage-all.sh                       # fo2.poses: camera places along the AI line; fo2.coverage: how much of a 4K picture each texture fills, enlarged
pixi run python -m fo2.allocate --help             # shares out the memory: the steps with the most visible pixels per MB first. Writes tracks.csv
```

## 2. First upscale

Skies, water, particles, minimaps, race display, and a first version of the track pictures (Real-ESRGAN):

```powershell
.\scripts\make-lists.ps1
.\scripts\remote-build.ps1 -List work\lists\global.csv
.\scripts\remote-build.ps1 -List work\lists\tracks.csv
.\scripts\track-list.ps1                           # the sizes for step 3
```

## 3. Ground, walls, signs (`world/ground`, on the Linux PC in `~/fo2work/gen`)

`setup.sh` fetches the models. `run-all.sh` does everything for all 779 pictures: Qwen3-VL describes each one, SDXL with a tile ControlNet and
SeedVR2 each paint a version at four times the size. `redo.sh`, `lines.sh` and `plants_b.sh` are second tries for foliage, road lines and cut-out plants.
`picker.py` makes a page to choose the better version by eye. Our choice is in `picks*.json`; `j1.py` to `j12.py` are the repairs of single
pictures after that. `finish.py` gives every picture the average brightness and grain of the original.

```powershell
.\scripts\world-textures.ps1 -Apply                # encodes and puts them into assets\
```

## 4. Skies, skylines, small things, leaves, lawns, lettering

| Folder | What | Notes |
|---|---|---|
| `world/sky` | cube skies, clouds, night stars (`skygen.py`, `clouds.py`, `stars.py`); panoramas (`backdrop.py`, `bgfree.py`, `bgtimes.py`); small props (`props.py`); window panes (`glassfix.py`) | sky and panorama are painted as one closed ring, so there is no seam; `faithful.py` ties brightness and colour to the original; `bc1.py` encodes with dithering |
| `world/leaves` | leaves, twigs and the grass grounds | gives them the light, dark and colour of the original back; `chosen.txt` is our choice |
| `world/lawn` | short lawns of the arenas and stunts (`blades.py`, `lawn.py`) | drawn blade by blade, no AI. Results go to `work\world-fixes\png\tracks~stunt~textures~sdm_terrain_grass.png` and so on |
| `world/weak` | eleven weak pictures of 0.9, repaired in 1.0 | enlarged with Real-ESRGAN (`up.py`), then repaired; lettering is set again in a real font, fitted to the original (`letters.py`) |

`world/sky/collect.py` and `world/leaves/final.py` gather the results, then:

```powershell
.\scripts\world-fixes.ps1 -Fetch -Apply
```

**Particles** (`world/particles/edges.py`): smoke, dust and pieces are drawn premultiplied, the colour already holds the alpha. Colour and alpha enlarged one by one
no longer fit together, which shows as a dark rim. The script works out both together and writes DXT5 (smooth alpha) in place of DXT3 (16 steps).

**Traffic light of the second derby** (`world/lights/derby_light.py`): the repainted one of the desert in the derby's own colour.

## 5. Round barrels

```bash
python -m fo2.props --src <data/tracks of the game> --out props-out         # curved PN triangles, only for hard round things; adds baked light for new points
python -m fo2.check_props --orig <data/tracks of the game> --new props-out
```
Copy the result to `assets\data\tracks`.

## 6. Relief (`world/relief`, `shaders`)

Rock, stone walls, brick, concrete and roads get a light and a shaded side. The game has no place for a normal map: the height lies in the alpha of the
colour picture, our shaders work out the slope from it and scale the baked light with it. Colours stay as they are; a surface may become at most
about 2 % lighter or darker.

Work folder `FO2_RELIEF` (default `work\relief`): `src/data` = unpacked `data.bfs`, `src/world` = unpacked archive of the World package with the plants.

| Step | Command (in `world/relief`) | Does |
|---|---|---|
| tile sizes | `python tiles.py desert city ...` | metres per tile of every surface, over all layouts |
| slopes | `python export.py desert/new_rock ...`, `python normals.py desert_new_rock ...` on the Linux PC (`tmp/tx` to `in`, `out` to `tmp/nm`) | estimated with Marigold normals, once over the whole tile and once in crops |
| pictures | `python areas.py build desert city ...` | `hmap.py` turns the slopes into heights, `pack_relief.py` writes them into the alpha (DXT1 to DXT5, twice the memory). Pictures whose alpha holds the gloss only get a mark; their relief comes from their own brightness, for no memory at all |
| materials | `python areas.py geo desert city ...` | other shader numbers in `track_geom.w32` (0 to 31, 1 to 29, 2 to 28), nothing else |
| shaders | `python shaders/make_sha.py out/data/shader relief` | `relief_ground.hlsl`, `relief_static.hlsl` |
| check | `python compare.py src/world out` | same colours, same geometry |
| brightness | `python rend.py even desert` | every surface before and after, along all layouts. More than 2 % off: `light=` in `areas.py` |
| light | `python gamelight.py <folder>`, `python brightness.py desert1c ...` | takes the sun and the colour of the shine from the game's draw log (`plants/fo2_look.cpp`), then compares road, ground, walls and sky with and without relief in every view along the road. Within 3 % everywhere |
| look | `python rend.py view desert1a 5,12` | pictures without the game (`plants/view.cpp`) |

The game moves every point 5 m along the view before it works out the shine of a road (`c9` and `c32` in `pro_lightmapped_spec.sha`), so that large triangles close to the
camera shine evenly. A shader without this step makes roads near the camera up to half again as bright, or a quarter darker against the sun. The game's filter for
brightness and contrast comes after the relief and makes differences larger: 2 % in the renderer can be 5 % on dark rock in the game. So the last check is in the game.

Which surfaces, how steep, and what stays flat (windows, doors, signs, painted metal): the tables `H` and `M` in `areas.py`. Left out after a look at them:
painted or smooth concrete, corrugated metal, signs, shop windows, snow. The estimate invents wrinkles there.

**Less memory in the city and the canal.** City Central 2 needs the most of all tracks. `lods.py` draws every layout from the road in four directions and notes how fine
each picture is needed at 3840 x 2160; `far.py` does the sum for loose things far from the road. `small.py` then leaves out the largest level of pictures that are
practically never needed in full size on that layout. The rest is the same bytes, so the picture stays the same. The files go into the `textures` folder of the layout, where the game looks first.

```bash
DIRS=4 python lods.py city city2a; DIRS=4 ALPHAS=1 python lods.py city city2a      # all nine layouts of city1, city2 and canal1, one by one
WORLD=<package with the relief> python small.py out-small
```

`world/splice.py` puts `out` and `out-small` into a new archive.

**The canal once more (1.4).** Four grounds of the canal (walkway, marked tarmac, concrete tiles, dirt) are 2048 instead of 4096 now: `python drop.py <package> <out>`.
In pictures from the game, the finest grain of the ground is a little softer from very close (bumper camera, enlarged); cracks, lines and colours are the same. A race on the canal needs 46 to 65 MB less, the longest
of our sessions 55 MB less at its peak.

## 7. Pack

`.\scripts\install.ps1 -Part world` packs the archive and lists it in the game (`-To <folder>` only packs). `world/splice.py` makes a new archive from an old one and only the changed files.

**Plants and fuller trees:** [`plants/README.md`](../plants/README.md). They come before step 6.
**Grass on the lawns of the stunts, the dirt arenas and the canal:** the same file, last part. The artificial pitch with the yard lines and the lawns in the derby arenas have none.
Where the camera turns onto the open stunt field, one picture takes 35 to 50 ms at 4K while the game loads the cells. The slowest 1 % of the pictures: 13.6 ms there, 15.0 ms in arena 5, 14.0 ms on the canal.

The finished files: subscribe to the package on Steam, then `.\scripts\get-packages.ps1 -Part world` unpacks them to `assets\`.

## No Yellow Filter

A small package of its own. After the scene is drawn, the game looks up a colour by each pixel's brightness and adds it: the 18 pictures
`data/global/filters/*_add.tga` and `*_sub.tga` (256 x 1). They carry the yellow tint. `world/filter/no_yellow_filter.py` turns each colour into the grey of the
same brightness, so brightness and contrast stay. The glow of bright places has a tint of its own; it was left alone, because it makes the sunsets.

```bash
python world/filter/no_yellow_filter.py <data folder of the game> assets/data
```

Then `.\scripts\install.ps1 -Part nofilter`. In `docs/parts.json` it stands before the World package, whose pattern `global/*` would take the files too.

## Gaps

- Choices were made by eye: running it again gives pictures of the same kind, not the same files.
- `warehouse_c` in the canal is put together from two builds: above the base strip the first one, below it the last.
- The settings of the canal's lawn were not written down; it is a version of `blades.py`.
