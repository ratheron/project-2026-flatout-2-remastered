# Plants, fuller trees and relief on the ground

Part of 4K World Textures from version 1.1 on: all layouts of the forest, the fields, the desert and the race tracks. `build.sh`, `layout.sh`, `land.sh` and `world.sh` make the files, `env.sh` holds the settings
(`FO2_PLANTS` = work folder, `TEXCONV_EXE`, `D3DX` = the game's `d3dx9_30.dll`, `SHA_TOOL`).

## Steps

One layout takes about three minutes and up to 7 GB of memory, so one after the other. In the work folder: `src/data` = unpacked `data.bfs`,
`src/world` = unpacked archive of the World package.

| Step | Script | Does |
|---|---|---|
| first forest layout | `build.sh forest1/a 1.0 first` | shaders, pictures and geometry into `stage/first` |
| other forest layouts | `layout.sh forest/forest1/b` | `prep.py` (inputs), `lawn_w.py` (grass), `treelight.py`, `bigtrees.py`, `boxes.py` |
| fields, racing, desert: grass | `land.sh fields fields/fields1/a` | `cover.py` reads from the light map how much grows and how dry it is |
| fields, racing, desert: trees | `trees2.sh fields/fields1/a` | `mark.py`, `broadtrees.py` (more boughs and leaves, turned copies of the shrubs), `boxes.py` |
| light and feet, all layouts | `light.sh package-folder fields/fields1/a ...` | `glow.py` (no original plant brighter than the grass beside it), `feet.py` (soft feet, slopes), `tone.py` (pale shrubs) |
| all of them in a row | `carry.sh fields/fields1/b ...` | inputs, grass, rules and trees, one layout after the other |
| rules | `check.py`, `tidy.py`, `unclip.py`, `samerace.py` | nothing on the road, in water, in objects or floating; limits of the game; roads, objects and tree positions the same as before |
| package | `world.sh out-folder archive layouts...` | shaders, pictures once per area, geometry per layout, then the archive |

Look at it without the game: `view.cpp` with `scene.py`, `view_places.py`, `view_cam.py`, `view_grass.py`. In a test copy: `fo2_look.cpp` (camera places, pictures,
frame times); `roadviews.py`, `spots.py` and `treespots.py` choose camera places, `beforeafter.py` puts pictures side by side. The pictures of new plants come from `plants_gen.py` (Stable Diffusion XL); `grass_tex.py`, `dry_tex.py`, `frond_tex.py`, `floor_tex.py` and `sprites.py` lay them out.

## How it works, and what the engine allows

- **Shaders by number.** Every material of `track_geom.w32` names its shader as the fourth integer; the loader (`0x4a4ee9`) fetches it from
  `shaderlib_pro.ini`, a table with 48 places. Numbers 27 to 31 and 37 are used by nothing in the game: they are ours, so other tracks stay as they are.
- **Pictures per layout.** The game looks in the `textures` folder of the layout first (`0x577b60`, plants `0x579721`), then in the one of the area.
- **Grass** uses the game's own plants: `plant_geom.w32` (8 bytes each), `plantcolors_w2.w32` (4 bytes), `plant_vdb.gen` (cells). All of the original stay.
  At most 2,048 plants per cell and 1,024 cells in view. Places lie on a 25 cm grid. The range of heights in the file has to grow with new plants, or they float.
- **Plants are always drawn with shader 18.** `grass2.hlsl` therefore does what the original does unless the layout carries our mark, a change of
  .0006 in `sh_w2.ini` that no original light file has. `vsame.cpp` compares both shaders corner by corner. What a card is (short, tall, lying) stands in the lowest bits of its colour.
- **Colour.** New grass takes the ground under it times the light map: as light as the ground it stands on, foot darker, tips lighter.
- **Plants of the original** were thin and full of gaps, so a colour near white gave a few bright dots. Our pictures are closed and the same colour gives a white patch, which the
  full-screen passes of the game then burn out. `glow.py` compares every one with the new grass around it and takes the excess away.
- **Trees.** `treelight.py` writes the light of all crowns into the colour table of the layout. `bigtrees.py` adds whole branches in tiers. Leaf sprites are built every
  frame, 64 trees of a kind at a time with one index buffer for 4,096 cards. `boxes.py` runs last: the game draws a tree only if its box in `track_bvh.gen` is in view.
- **Broadleaf trees and shrubs** have a trunk, five to ten large flat cards and up to 44 leaf sprites. `broadtrees.py` puts the same
  pictures between them, a third to half as large: whole crowns keep their natural outline, pieces cut out of them show straight edges against the sky or smear near the road. A large card seen edge on becomes a bundle of streaks; `leaf.hlsl` takes its leaves away group by group (one even fade leaves a pale ghost before the sky).
  Pictures of these layouts carry a magenta smallest level (`mark.py`), and the shader then keeps the plain look of the game.
- **Relief.** The game reads three picture names per material but loads two, so there is no place for a normal map. The height goes into the alpha of the colour picture
  (`heights.py`); the shader takes the slope from three samples and scales the baked light with it.
- **Leaves** are drawn twice: solid where alpha > .75, then blended. Small levels have to hide as much as the full picture (`mips.py`).

## Lawns of the stunts, the dirt arenas and the canal

The lawn there is one grey picture; the light map gives it its colour and paints earth, sand and concrete on the same material. So grass grows where picture times
light map is green, never on markings, and it takes its colour from the ground below, once per weather on the stunts.

```bash
python lawnmap.py <layout of the game> map.npz                             # heights, materials, place in the light map, on a 25 cm grid
python lawn_tex.py <original plants.dds> plants.dds sheet.png              # blades; the quarter with the game's own plants stays as it is. WIDER=1.5 MOWN=1 for the stunts
python lawn.py arena <layout of the game> map.npz <pictures of World>,<pictures of the game> sheet.png <out>
```

- **How far it is seen.** The shader takes short cards away between 13 and 59 m from the camera, tall ones between 16 and 78 m. What is short and what is tall is a table of
  sizes in the file of the layout. So most of the grass here is "tall", also at 10 cm.
- **Stunts:** at most 12 cm, dense and even, so that lines, targets and the ball stay visible. The time depends on the number of cards, also of those the shader has already sunk: the sheet for the stunts is therefore drawn with `WIDER=1.5`, cards 1.5 times as wide with as many more blades, a third fewer cards (4K, slowest 1 %: 17.1 to 13.6 ms). Large cells (`full`) keep the hitch short when the camera turns onto the field. The big green fields of the first stunt arena are artificial surface in the game's data and get none.
- **Arenas and canal:** about 20 cm beside the road, 45 cm further away and along walls, in tufts of different height. Single tufts stand a little beyond the edge of the lawn, on earth only.
- **Pictures:** `plants.dds` lies in the folder of the area where all its layouts carry our mark (stunts, canal), else in the layout's own (arenas 2, 4, 5, 6).
- **Light:** the game's own picture processing deepens the small shadows between the blades. `lift` is therefore set by pictures from the game (lawn before and after, same camera), the night weathers of the stunts have a value of their own (`by`).
