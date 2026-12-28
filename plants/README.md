# Plants, fuller trees and relief on the ground (work in progress)

This becomes part of 4K World Textures, forest first. `build.sh`, `layout.sh`, `land.sh` and `world.sh` make the files, `env.sh` holds the settings
(`FO2_PLANTS` = work folder, `TEXCONV_EXE`, `D3DX` = the game's `d3dx9_30.dll`, `SHA_TOOL`).

## Steps

One layout takes about three minutes and up to 7 GB of memory, so one after the other. In the work folder: `src/data` = unpacked `data.bfs`,
`src/world` = unpacked archive of the World package.

| Step | Script | Does |
|---|---|---|
| first forest layout | `build.sh forest1/a 1.0 first` | shaders, pictures and geometry into `stage/first` |
| other forest layouts | `layout.sh forest/forest1/b` | `prep.py` (inputs), `lawn_w.py` (grass), `treelight.py`, `bigtrees.py`, `boxes.py` |
| fields, racing, desert | `land.sh fields fields/fields1/a` | plants only; `cover.py` reads from the light map how much grows and how dry it is |
| rules | `check.py`, `tidy.py`, `unclip.py` | nothing on the road, in water, in objects or floating; limits of the game |
| package | `world.sh out-folder archive layouts...` | shaders, pictures once per area, geometry per layout, then the archive |

Look at it without the game: `view.cpp` with `scene.py`, `view_places.py`, `view_cam.py`, `view_grass.py`. In a test copy: `fo2_look.cpp` (camera places, pictures,
frame times). The pictures of new plants come from `plants_gen.py` (Stable Diffusion XL); `grass_tex.py`, `dry_tex.py`, `frond_tex.py`, `floor_tex.py` and `sprites.py` lay them out.

## How it works, and what the engine allows

- **Shaders by number.** Every material of `track_geom.w32` names its shader as the fourth integer; the loader (`0x4a4ee9`) fetches it from
  `shaderlib_pro.ini`, a table with 48 places. Numbers 27 to 31 and 37 are used by nothing in the game: they are ours, so other tracks stay as they are.
- **Pictures per layout.** The game looks in the `textures` folder of the layout first (`0x577b60`, plants `0x579721`), then in the one of the area.
- **Grass** uses the game's own plants: `plant_geom.w32` (8 bytes each), `plantcolors_w2.w32` (4 bytes), `plant_vdb.gen` (cells). All of the original stay.
  At most 2,048 plants per cell and 1,024 cells in view. Places lie on a 25 cm grid. The range of heights in the file has to grow with new plants, or they float.
- **Plants are always drawn with shader 18.** `grass2.hlsl` therefore does what the original does unless the layout carries our mark, a change of
  .0006 in `sh_w2.ini` that no original light file has. `vsame.cpp` compares both shaders corner by corner. What a card is (short, tall, lying) stands in the lowest bits of its colour.
- **Colour.** New grass takes the ground under it times the light map: as light as the ground it stands on, foot darker, tips lighter.
- **Trees.** `treelight.py` writes the light of all crowns into the colour table of the layout. `bigtrees.py` adds whole branches in tiers. Leaf sprites are built every
  frame, 64 trees of a kind at a time with one index buffer for 4,096 cards. `boxes.py` runs last: the game draws a tree only if its box in `track_bvh.gen` is in view.
- **Relief.** The game reads three picture names per material but loads two, so there is no place for a normal map. The height goes into the alpha of the colour picture
  (`heights.py`); the shader takes the slope from three samples and scales the baked light with it.
- **Leaves** are drawn twice: solid where alpha > .75, then blended. Small levels have to hide as much as the full picture (`mips.py`).
