# 4K Cars

**Changes:** every paint job at 4096 x 4096 (opponents and wrecked cars 2048 x 2048), lamps, tyres, rims, glass, engine and interior; relief on
bodies, engines and interiors; round tyres and rims; sharp reflections. The bodies themselves and the damage are the game's own.

## 1. First upscale

The shine of the paint (in the alpha channel) and the pictures all cars share come from Real-ESRGAN:

```powershell
.\scripts\make-lists.ps1
.\scripts\remote-build.ps1 -List work\lists\cars.csv
```

## 2. Paint (`cars/skins`, on the Linux PC in `~/fo2work/cars26/scripts`)

```bash
bash cars-all.sh plan       # what is left to do
bash cars-all.sh            # all cars, in blocks of five; can be stopped and started again
```

`look.py` (Qwen3-VL) finds the lettering, SeedVR2 enlarges, SDXL paints detail over it. Lettering stays as SeedVR2 made it, because SDXL invents letters.
The wrecked version is made together with the clean one, so nothing outside the damage differs. `carpicker.py` and `carviewer.py` (3D) make pages to check them.

```powershell
.\scripts\car-textures.ps1 -Fetch -Apply
```

## 3. Relief (`cars/relief`, `shaders`)

The game has no normal maps, and no free place to load one. So:

- The height goes into the alpha of the *damaged* picture. The colours stay bit for bit. A magenta smallest level marks such a picture, every other car is drawn as before.
- `car_height.py` takes the height only from what all paint jobs of a car have in common, so numbers and flames stay flat. `masks.txt` lists what has to stay flat, `tones.txt` how the gloss is read.
- Without relief: the wrecked opponents' pictures of cars 41 to 43. The game never loads them, no opponent drives these cars.
- Our versions of three game shaders (`shaders/car*.hlsl`) take the slope from the height and change only the light on the paint. `make_sha.py` builds them.

```powershell
python cars\skins\carviewer.py                       # the meshes the height maps need (on the Linux PC, copy to work\cars-gen\viewer\data)
python cars\relief\build.py                          # all cars, about 1 GB of memory each
python cars\relief\verify.py --help
python shaders\make_sha.py assets\data\shader cars   # needs D3DX = the game's d3dx9_30.dll and SHA_TOOL = shaders\sha_tool.cpp, compiled
```

Copy `work\cars-relief\data` over `assets\data`. `car_shared_height.py` and `car_shared_pack.py` do the same for engine, interior and tyres.

## 4. Reflections (`python/cubemaps.py`, `plugin/fo2_reflections.cpp`)

Windows and paint mirror six painted pictures per track, most of them 512 x 512. The game shrinks them to 128 x 128 when it loads a track, so larger
pictures alone change nothing. `fo2_reflections.asi` takes them before that: 512 in races, 1024 in the garage and the car shop, with all
smaller levels against flicker. How it works: [plugin/README.md](../plugin/README.md#fo2_reflections).

Many of the originals have hard steps painted in, and an enlargement keeps those. So `cubemaps.py` first halves the pictures of most sets (two
sets: quarters them), enlarges them with Real-ESRGAN, ties the colours to the original and evens out the seams between the six sides. 14 sets, 84 pictures.

```powershell
$game = 'C:\Program Files (x86)\Steam\steamapps\common\FlatOut 2'      # your folder
& "$game\mods\bfstool.exe" extract -f v2a -q "$game\data.bfs" work\original 'data/tracks/shared/cubemaps/*'
python python\cubemaps.py prep work\original\data\tracks\shared\cubemaps work\cubes
# copy work\cubes to ~/fo2work/cubes on the Linux PC, there: pixi run python python/cubemaps.py up ~/fo2work/cubes; copy its folder out back
python python\cubemaps.py finish work\original\data\tracks\shared\cubemaps work\cubes assets\data
.\plugin\build.ps1 -Name fo2_reflections
```

## 5. Tyres, glass, pack

```powershell
python -m fo2.tyres --help                           # 16 -> 64 edges around the axle (run it in python\)
.\scripts\world-fixes.ps1 -Fetch -Apply              # also makes the car glass, see world.md
.\scripts\install.ps1 -Part cars
```

The finished files: subscribe to the package on Steam, then `.\scripts\get-packages.ps1 -Part cars` unpacks them to `assets\`.

## Gaps

- A model's output depends on driver and library versions. The same steps give the same kind of picture, not the same bytes.
- Rebuilt with the present tools, the relief of cars 3 and 19 is byte for byte the shipped one; cars 1 and 9 differ a little (packed before the last change).
- The reflections come out nearly the same, not byte for byte: of five pictures made again, four differed: on average by less than half a step of 255, in a few pixels by much more.
