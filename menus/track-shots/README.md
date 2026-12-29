# Track pictures of the menus

New pictures of the tracks, taken with the game itself from the same camera places as the originals. Nothing in this folder is shipped.

1. `refs.py` cuts the originals out of the game's archives.
2. Find the cameras, on the Linux PC in `~/fo2work/menupart` (`cams.sh` runs all of it):
   - `bank.py` renders small views from all over each track, `pose.py` finds the nearest ones, matches points and works out the camera, `polish.py` and `polish2.py` refine it.
   - `verify.py` checks without the matcher: pieces of the original are searched in the render. A camera counts if 75 % of the clear pieces lie
     within 1 % of the picture's width. The matcher's own error proves nothing: it was as small for wrong cameras.
   - For the stubborn ones: `wide.py`, `family.py`, `around.py`, `beside.py`, `near.py`.
3. `list.py` writes `docs/track-shots.json`: track, place, direction and angle of view of all 152 pictures.
4. `shoot.ps1` takes them in a TEST COPY of the game with the plugin `shot.cpp` (`g++ -O2 -s -static -shared -o shot.asi shot.cpp`). The plugin holds
   the camera, hides the car, draws the scene 16 times within one frame, each time moved by a part of a pixel, and averages that. About 20 minutes.
   A plant right in front of the camera: `clip` in the list (or `-Clip`) leaves out everything nearer than so many metres. Five shots need it since
   World 1.2 (3 to 15 m); too much cuts a hole into the ground. Stunts: take the event picture alone (`-Only`), later the other drivers' cars are in it.
5. `compare.py`, `sheets.py`: captures against originals. `scripts/track-pictures.ps1` makes the files of the mod, `check_tiles.py` compares every small
   picture with the game's own, `check_parts.py` the finished package.
6. A sky that comes out white or yellowish: `neutral.py` switches the game's brightness filter off for the captures (`light` in `docs/track-shots.json`
   says for which pictures, `"match": false` that their light stays as captured). It can also put in another sky and lower the glow.

## Good to know

- The game's loading screens are 106.2 degrees wide. Bugbear's own shots were taken at 99 degrees and stretched in height by 16/15; tournament
  pictures are 4:3 pieces from the side of a 16:10 shot.
- What can be seen is looked up (`track_spvs.gen`, `0x58aea0`) with the place in the camera's LOCAL matrix (`+0x70`), so set that as well as the world matrix (`+0x80`).
- The first drawing of a frame still holds half of the frame before: throw the first eight away.
- A bend with kerbs looks alike every few metres, and an oval has two alike bends: check with `near.py`.

## Open

- The place of the original forest picture (`r_forest`) was not found; the picture is a new view.
- Seven pictures differ because the original shows an older track or another sky.
