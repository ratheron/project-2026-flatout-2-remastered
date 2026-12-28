<p align="center"><img src="docs/header.png" alt="Project 2026: FlatOut 2 Remastered" width="900"></p>

# Project 2026: FlatOut 2 Remastered

New pictures, driver models and plugins for the Steam version of FlatOut 2 (Bugbear, 2006), made for 4K screens. Every package works on its own.
**Get them all: [the collection on the Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3864685953).**
Report bugs under [Issues](https://github.com/ratheron/project-2026-flatout-2-remastered/issues).

This repo holds the code and explains how each package was made, so that you can build it yourself or use the ideas in your own mod.

**This is an unofficial fan project. It has nothing to do with Bugbear, the publishers or Valve. No game files are included: every script reads
them from your own copy of the game.**

## Packages

| Package | Version | What it changes | How it was made |
|---|---|---|---|
| [4K World Textures](https://steamcommunity.com/sharedfiles/filedetails/?id=3863749946) | 1.0 | all tracks and arenas, skies, skylines, race display | [docs/world.md](docs/world.md) |
| [4K Cars](https://steamcommunity.com/sharedfiles/filedetails/?id=3864569848) | 1.0 | every paint job, clean and wrecked, relief, round wheels | [docs/cars.md](docs/cars.md) |
| [4K Drivers](https://steamcommunity.com/sharedfiles/filedetails/?id=3863782172) | 1.0.2 | nine new driver models and all driver pictures | [docs/drivers.md](docs/drivers.md) |
| [4K Menus](https://steamcommunity.com/sharedfiles/filedetails/?id=3863758443) | 1.1 | backgrounds, track pictures, icons and films | [docs/menus.md](docs/menus.md) |
| [Online Multiplayer over Steam](https://steamcommunity.com/sharedfiles/filedetails/?id=3862544616) | 1.2.1 | the Online button works again, up to 8 players | [plugin/](plugin/README.md) |
| [Split Screen for 2 to 4 Players](https://steamcommunity.com/sharedfiles/filedetails/?id=3863174030) | 1.1.1 | races, arenas and derbies on one PC | [plugin/](plugin/README.md) |
| [Free-Look Camera](https://steamcommunity.com/sharedfiles/filedetails/?id=3862394243) | 1.1 | look around the car with the stick or the mouse | [plugin/](plugin/README.md) |
| [No Yellow Filter](https://steamcommunity.com/sharedfiles/filedetails/?id=3865150595) | 1.0 | natural colours: no yellow tint over the tracks | [docs/world.md](docs/world.md#no-yellow-filter) |

## How it was done

- **Memory decides.** The game can use 2 GB. So we rendered every track from the places a player really sees and measured which textures are drawn
  too large. Only those got more pixels.
- **AI image models made the pictures.** SeedVR2 7B enlarges and stays close to the original. SDXL (RealVisXL 5.0 with a tile ControlNet) paints new
  detail. Qwen3-VL describes each picture for it. Real-ESRGAN did the simple ones.
  ChatGPT made the driver pictures, Codex the small menu pictures and the views for the driver models.
- **Then checked by eye.** Models invent letters, lines and leaves. We chose between versions, repaired by hand and tied colour and brightness to the original.
- **Relief without normal maps.** The game cannot load any. The height lies in an unused alpha channel, and our own shaders work out the slope from it.
- **Driver models from pictures.** Code bends one head to the points and outlines of each face, builds hair and clothes and packs everything into one skin.
- **Plugins, not a changed game.** They patch the running game's memory and stay off if they do not know the exe.

## Build it yourself

You need:

- FlatOut 2 on Steam (it brings `mods\bfstool.exe`), Windows with PowerShell 5.1, [texconv](https://github.com/microsoft/DirectXTex/releases),
  Python 3.12 with numpy, scipy, Pillow and OpenCV, Blender 4.5 (drivers, split screen), a 32-bit [MinGW-w64](https://winlibs.com) (plugins)
- for the AI steps a Linux PC with an NVIDIA card (24 GB or more), [pixi](https://pixi.sh) and ssh. `world/ground/setup.sh` fetches the models (about 45 GB)

Copy `scripts\local.example.ps1` to `scripts\local.ps1` and enter your paths. Then follow the package's page. The last step is always the same:

```powershell
.\scripts\install.ps1 -Part world      # world, cars, drivers or menu: packs assets\ and puts it into your game
.\plugin\build.ps1                     # all five plugins
.\scripts\workshop.ps1 -Item fo2_steam # a finished Workshop folder in work\workshop, nothing is uploaded
```

The finished pictures and models are too large for this repo. They come from the Workshop items: subscribe to a package, unpack it, change what you like
below `assets\` and pack it again.

```powershell
.\scripts\get-packages.ps1 -Part cars  # world, cars, drivers, menu or split; files you have changed stay
.\scripts\install.ps1 -Part cars
```

If you make them anew, the models give similar pictures, not the same ones, and many choices were made by eye. Each page lists its gaps.

| Folder | Content |
|---|---|
| `world` `cars` `menus` `drivers` | the picture and model tools of these packages |
| `plants` `shaders` | plants, fuller trees and relief (for a later World version); our versions of game shaders |
| `python/fo2` | readers and writers for the game's formats (`.w32`, `.bgm`), coverage, upscaling |
| `plugin` | the five plugins, C++ |
| `scripts` `docs` | packing, encoding, Workshop; settings, page texts and one page per package |
| `tools/measure` | frame times, memory, test driving |

## Facts for other modders

- The exe is not large address aware: a race has to stay below 2 GB.
- A BFS archive must stay below 4 GB, and its size must not be a multiple of 131,072 bytes ("BFS: Fatal read I/O error (38)").
- The menu reads backgrounds into a buffer of 3.75 MiB; more ends with "BFS: Fatal I/O error (998)". Car pictures in the garage must not be larger than 1024 x 1024; `fo2_menu.asi` goes round both.
- Alpha is often gloss or a mask, not transparency. Scale colour and alpha apart (texconv `-sepalpha`), or small levels turn black.
- Smooth pictures like skies need dithering in DXT1, or you see bands.
- Of a driver model only the first surface is drawn, up to 65,535 points and triangles. The point colours hold bones and weights.
- `crash.dat` belongs to the points of the car body: change the body and the damage breaks.
- A track material names its shader by number, in a table of 48 places. It names three pictures, but only two are loaded.
- The game looks for a track's picture in the layout's own `textures` folder first.
- At most 2,048 plants per cell and 1,024 cells in view.
- A Workshop item is exactly one folder in `mods\`. Mods further down in the Mod Manager win.

## Open

- **World:** grass, fuller trees and relief for the forest, then plants for fields, racing and desert ([plants/](plants/README.md)); later short grass on the lawns
  of the stunts, the dirt arenas and the canal. The package is then called "4K World Textures & Sprites".
  Dark edges around some particles. The game shrinks every reflection to 128 x 128 when loading; a plugin for sharper ones is in work.
- **Menus:** new track pictures once the plants are in. Forest and desert still use the game's own tournament pictures.
- **Cars:** damaged opponents' cars 41 to 43 have no relief. Rounder bodies would need new `crash.dat` data. Big hair against car roofs is checked on 4 of 46 cars.
- **Drivers:** some pictures for cups and standings are built but not yet seen in a real career.
- **Online:** test kick and ban, and version 1.2.1, with two real Steam accounts; more than two players over Steam.
- **Split screen:** test with real controllers. One report of the camera going through the ground could not be repeated.
- **Free-Look:** a mode in which the stick's direction is the direction of view.
- **Ideas:** the 4 GB patch would double the memory for textures (untested); new light, by tuning sun and bloom or by baking new light maps.

## Credits and licences

- Our own code: [MIT](LICENSE). Third-party parts keep their own licences, like `stb_image.h` in `plugin/`.
- Formats of `.w32` and `.bgm`: [FlatOutW32BGMTool](https://github.com/gaycoderprincess/FlatOutW32BGMTool) by gaycoderprincess (MPL-2.0), used as a reference
- [stb_image](https://github.com/nothings/stb) by Sean Barrett (public domain or MIT)
- Models, not included: [SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) (Apache-2.0), RealVisXL 5.0 and SDXL (OpenRAIL++), Qwen3-VL (Apache-2.0),
  [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3), MediaPipe (Apache-2.0), ViTMatte, Marigold
- First shape of two driver heads: [MakeHuman](https://github.com/makehumancommunity/makehuman) (assets CC0). Films: libtheora (BSD)
- FlatOut 2 and everything in it belong to their owners.
