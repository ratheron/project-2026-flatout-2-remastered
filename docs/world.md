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

## 5. Round barrels

```bash
python -m fo2.props --src <data/tracks of the game> --out props-out         # curved PN triangles, only for hard round things; adds baked light for new points
python -m fo2.check_props --orig <data/tracks of the game> --new props-out
```
Copy the result to `assets\data\tracks`.

## 6. Pack

`.\scripts\install.ps1 -Part world` packs the archive and lists it in the game (`-To <folder>` only packs). `world/splice.py` makes a new archive from an old one and only the changed files.

**Plants, fuller trees and relief on the ground** are the next step: [`plants/README.md`](../plants/README.md).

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
- The settings of the canal's lawn were not written down; it is a version of `blades.py`.
