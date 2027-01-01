# 4K Menus

**Changes:** backgrounds up to 5120 x 2160, new track pictures, icons, maps and buttons in four times the size, sharper films, fonts that need less memory. The plugin
`fo2_menu.asi` ([`plugin/README.md`](../plugin/README.md)) loads the large backgrounds; without it the archive shows smaller ones.

## Backgrounds

The finished pictures come from the Workshop item (see below), the clean ones and the layers on top (logo, bars) are not published. `docs/menu-backgrounds.json` lists them with names and places.

| Picture | How |
|---|---|
| Start and loading screen | `menus/start/full.sh`: SDXL makes a photograph from the drawn picture, in three sizes up to 5120 x 2160 (`refine.py`), SeedVR2 sharpens it (`sv.sh`); `parts.py` and `scatter.py` add the flying scrap. Second round (`menus/start/repair/repair.sh`): wheels rendered from real geometry in Blender, stands and cars painted again, one sharpness all over. Since 1.1.9 a new picture: painted again from the drawn one with RealVisXL and ControlNet, the driver's cabin with its steering wheel rendered in Blender, more dust; put together by hand, no script here |
| Next race, cup standings, multiplayer | the crash picture of 2006, widened to 21:9 (`orig_canvas.py`, `b2guide.py`) and painted part by part (`reg.py`, `b2build.sh`), then `b2post.py` and `b2fin.sh` |
| The others | redrawn or enlarged by hand with AI image tools, no script |

`finish.py` is the last step of the first two. They need one more model: `pixi run python dl.py menus` in `~/fo2work/gen`.

```powershell
.\scripts\menu-build.ps1 -Pictures <folder>          # puts the layers on, builds every screen shape and the package
.\scripts\menu-cupinfo.ps1                           # cup page at 21:9, 16:10 and 4:3: written from the script in your own game
.\scripts\menu-outlines.ps1                          # outlines of the driver choice
```

## Icons, bars, maps

Codex enlarged 95 small pictures four times, one by one, with the same name and layout. `.\scripts\menu-graphics.ps1 -Source <folder>` packs them.
The package 4K Menus has 78 of them without loss in its folder `source\menu-graphics` (WebP; the script wants PNG). The other 17 belong to 4K Drivers.

## Track pictures

They are real pictures of the game with the World package 1.2, from the same camera places as the originals. How we found those places and
took them: [`menus/track-shots/README.md`](../menus/track-shots/README.md). Then:

```powershell
.\scripts\track-pictures.ps1 -Captures <folder> -Originals <refs> -Out assets
```

The six small area pictures (`race_type_images`, `event_type_icons`) are taken with the game's brightness filter off, all but the canal: with it
the desert's sky became white. The forest shows a new view on Timberlands 2 with another sky of the game, because the place of the original was not found.
The three event icons in `event_type_icons` (races, derbies, stunts) are new since 1.1.6, but no menu shows them.

## Films (`menus/films`)

1. `ffmpeg` cuts the film into lossless pieces, SeedVR2 enlarges them (`full.sh` menu film and flag, `intro.sh` intro).
   The four cup films `cong[a-d]inl` were made the way of the intro, at 25 frames per second. In classes 2 and 3 noise of the original's
   compression became teeth on the cup's edge: the source was smoothed first, then `edges.py` smoothed the edge along its own direction.
2. The game plays VP3.1 in an AVI file. `vp31enc.c` writes that with libtheora's VP3 mode: `gcc -O2 vp31enc.c -ltheoraenc -ltheoradec -logg`.
   Tested up to 1920 x 1440. At quality 36 fast scenes smear, at 48 they do not.
3. The sound is the original one.

## Fonts (`menus/fonts/fonts.py`)

The five font pictures in the game's `zoom_platform.bfs` need 191 MB on every track, and about three quarters of that is empty. `fonts.py` moves the letters
together. It copies whole blocks of 4 x 4 pixels, so every letter keeps its bytes, and corrects the places in the `.abc` tables. Eight pixels around every letter
stay as they were, because the graphics card reads a little past the edge. Result: 108 MB, and about 75 MB less in a race.
Two of the five differ only in a faint tone; `fo2_menu.asi` lets them share one picture, 17 MB less again.

```powershell
. .\scripts\config.ps1
$f = 'hud_numbers', 'tradegothic_lt_bugbear_14', 'tradegothic_lt_bugbear_14_hud', 'tradegothic_lt_bugbear_16', 'tradegothic_lt_bugbear_20'
@('fonts.bed') + ($f | % { "$_.abc", "$_.dds" }) | % { Get-OriginalFile "data/global/fonts/$_" work\fonts }
& $Python menus\fonts\fonts.py work\fonts assets
```

The new files are called `p2026_...`, and the archive brings its own `fonts.bed` that asks for them. A font mod made for the game's tables can therefore never be
read with ours, which would give unreadable text. It has no effect instead.

If an update of the game brings new fonts, the package keeps showing the old ones. To notice that, run the lines above on the updated game (with an empty
`work\fonts`): the script names every file that is not the one the package was made from. Then build and test again, in every language.

## Pack

`.\scripts\install.ps1 -Part menu`; for Steam `.\scripts\workshop.ps1 -Item flatout2026_menu`.

The finished files: subscribe to the package on Steam, then `.\scripts\get-packages.ps1 -Part menu` unpacks them to `assets\`.

## Gaps

Pictures made with Codex or by hand cannot be made again by a script, and the choice between versions was made by eye.
