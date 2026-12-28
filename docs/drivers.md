# 4K Drivers

**Changes:** nine driver models with their own face, hair, body and clothes; all driver pictures in the menus, the race display and the loading screens.

The plain game knows one body per gender and nine small skins. We put all five men into `male.bgm` and all four women into `female.bgm`. Each skin
carries a number in one corner, and our pixel shader (`drivers/pro_skin_ps.txt`) draws only the character with that number. The plugin
`fo2_drivers.asi` loads a finer model per character instead. Both use the same skin.

## 1. Pictures

1. ChatGPT made one full picture of each driver, in the style of the game's own menu portraits.
2. From it Codex drew up to nine views: body from front, side and back in a T-pose; head from front, side, back, at an angle, from below and from behind.
   The exact orders are in [`drivers/pictures`](../drivers/pictures). They go to `work\drivers\pictures\<name>\`.

## 2. Measure them

| Script | Makes | Where |
|---|---|---|
| `drivers/tools/detect.sh` | points of the face, masks of hair and clothes (MediaPipe) | Linux PC, `~/fo2work/face` with `face.task` and `seg.tflite` from MediaPipe |
| `drivers/tools/lab.sh` | fine hair edges (ViTMatte), surface normals (Marigold) | Linux PC |
| `drivers/tools/bodyup.sh` | body pictures four times larger (SeedVR2) | Linux PC |

The results go to `work\drivers\cache`.

## 3. The starting shape

Two heads of an earlier version are the shape every face starts from. They come from MakeHuman (base mesh, targets and system assets, all CC0).
On the Linux PC, in the folder of this repo:

```bash
pixi run python -m fo2.drivers --src <data/drivers/ragdoll of the game> --out smoothed
pixi run python -m fo2.heads --config docs/driver-heads.json --mh <makehuman/data> --assets <makehuman system assets> --drivers smoothed --skins <body skins, png> --out heads --only male_2,female_3 --no-shared
```

Put `male_2.bgm`, `female_3.bgm` and their pictures into `work\drivers\kit\current`. The rounder hands: `drivers/hands/make.sh men` and `women`; Sofia's cuff: `drivers/sofia/cuff.py`.

## 4. Build

```powershell
.\scripts\driver-models.ps1 -Only frank -Lay         # lays out one character in work\drivers\build
.\scripts\driver-models.ps1                          # builds all nine (about 15 minutes and 1.5 GB each) and joins them
.\scripts\driver-models.ps1 -Apply                   # into assets\, -Revert takes it back
```

`drivers/<name>/driver.py` holds everything that is special about a character, `drivers/<name>/tools` his own versions of the tools.
What happens: the head is bent until its outline and the points of the face fit the pictures; hair is a shell with loose strands and cut-out edges;
clothes are the game's body fitted to the pictures, with collars and folds as real shapes; everything is painted from the views and packed into one
2048 x 2048 skin. `drivers/join` closes the seams between head, neck and body in every pose and makes the simpler version for the shared model.

## 5. Pictures in the menus

`docs/menu-portraits.json` and `docs/loading-screens.json` say which picture goes where.

```powershell
.\scripts\menu-portraits.ps1                         # career, cups, standings, race display
.\scripts\loading-screens.ps1                        # loading screens before career races
.\scripts\install.ps1 -Part drivers
```

## Limits of the game

Only the first surface of a driver model is drawn, with at most 65,535 points and 65,535 triangles; more vanish without an error. The colour of a
point holds its bones and weights. The original driver shader ignores transparency; a cut-out needs `texkill`.

The finished files: subscribe to the package on Steam, then `.\scripts\get-packages.ps1 -Part drivers` unpacks them to `assets\`.

## Gaps

- Newly made pictures will look different. The settings in `driver.py` fit our pictures.
- Checked: from the nine finished characters on, `driver-models.ps1` gives the published models byte for byte. Frank, built again from his pictures, differs only by rounding.
- The way to the rounder hands was written down afterwards and not run again as a whole.
