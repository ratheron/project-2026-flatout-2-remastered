# Plugins

Six optional plugins for the Steam version of FlatOut 2 (`FlatOut2.exe`, md5 `1f8cae2b47276ca134750ba438aa35ca`). On any other
build they change nothing. They patch the running game's memory only: no file of the game is changed or included.

| Plugin | Does | Package |
|---|---|---|
| `fo2_drivers.asi` | every driver has his own model; the plain game knows one per gender | 4K Drivers |
| `fo2_menu.asi` | menu backgrounds up to 5120 x 2160, sharp in every screen shape | 4K Menus, 4K Drivers |
| `fo2_reflections.asi` | sharp reflections on car windows and paint | 4K Cars |
| `fo2_freelook.asi` | right stick or mouse looks around the car, R3 looks at it from the front | Free-Look Camera |
| `fo2_steam.asi` | the Online button works again, over Steam, up to 8 players | Online Multiplayer over Steam |
| `fo2_split.asi` | split screen for 2 to 4 players | Split Screen |

## Build and install

`.\build.ps1` builds all of them into `build\` (`-Name fo2_menu` one). It needs a 32-bit MinGW-w64 `g++`
(i686 build from <https://winlibs.com>) on the PATH, or `-Gpp <path>`.

`install.cmd` in a Workshop folder copies the `.asi` next to `FlatOut2.exe` and sets `LoadPlugins = 1` under `[Plugins]` in
`dxwrapper.ini`; `uninstall.cmd` takes it back. Both call `setup.ps1`. Each plugin writes a log `<name>.log` next to itself.
Once installed, a plugin looks at every start whether Steam has downloaded a newer one, and takes that (`update.h`).
If the mod was deleted but not uninstalled, the plugin notices and does nothing (`missing.h`).

## fo2_drivers

The driver setup at `0x42f2b0` has the character in `[driver+0x463c]`: gender at `+0x34c`, skin number at `+0x350`. The model is
loaded by one call at `0x42f3e1`. The plugin takes that call and gives it `male_3.bgm` instead of `male.bgm`. The game stops if a
model is missing, so this is only on while the archive of 4K Drivers is in the game's `filesystem` list.

## fo2_menu

- The menu reads a background into one buffer of 3.75 MiB (`0x3C0000` bytes, allocated at `0x4a3b67`). A larger file ends the
  game with "BFS: Fatal I/O error (998)". The plugin asks for the size first and gets a larger buffer.
- Large pictures lie beside the archive as JPEG or PNG: `mods\<part>\menu-pictures\garage_bg.jpg` stands for
  `data/menu/garage_bg.tga`. One 5120 x 2160 picture serves every screen; the plugin cuts out the screen's shape and scales
  it (`picture.h`). `name_169.jpg` and so on are used where something has to stand exactly on something else.
- Half a pixel: the game moves its full-screen pictures by half a texel, and the widescreen layer of the Steam version does it
  again. Both together make every picture soft. The plugin sets the game's eight uses of 0.5 to 0.
- Song title box: the game draws `musicbar` one layout unit per pixel (`0x460407`), so a sharper picture would be a bigger box. The plugin
  loads `data/menu/musicbar_4k` instead (`0x460314`) and tells the drawing the original size.
- At every start the game checks `Savegame\device.cfg` (`0x44f580`). If it does not accept it, it takes its defaults (`0x450aa0`), 1280x1024
  among them, and opens its old settings window, whose OK button puts the size of the chosen screen mode back (`0x4506e5`). `fo2_zoom.dll`
  closes that window unseen. So the picture is as large as the file says, but the game counts with 5:4: headings and cars too wide, the
  other text too narrow. It also saves 1280x1024, and the next start really has that size. This is the first start on a German Windows:
  Zoom writes "Primary Sound Driver" into the new file, but the device is called "Primärer Soundtreiber" there. The plugin puts the size back
  after the defaults (`0x450f37`), so the game saves it too. If the size in the file does not exist on this screen, the game has taken another
  one: then the plugin gives it that size after the file is written (`0x450fb5`), and the file stays as the game wants it.
- The menu's 3D car (`0x4aca00`) is made for the size in the settings. If that is not the size of the picture, the plugin widens the view after
  both places that make it (`0x4aca92`, `0x4cbdfd`). Height and place on the screen stay; 4:3 is left alone.
- `data/menu/cars/car_N/skinM.dds` are copies of the race's skins, read into 1,398,256 bytes. With 4K Cars in the `filesystem` list the
  garage reads the race's skins instead (`0x4a460c`, `0x4a4711`) and unpacks them in a thread: 0.13 to 0.32 s per car, about 70 MB more in the garage.
- The dark panel behind the lap number is whole again on wide screens (`panel.h`, shared with `fo2_split.asi`; the second one leaves it): `fo2_zoom.dll`
  forgets to keep the width of its body (`fo2_zoom.dll` + `0x6c50`).
- Pictures of the race before (`free_held.h`): the game gives its pictures back at the end of a race, but each of its 49 shaders (D3DX effects)
  still holds the last ones that were set, until something else is drawn with it. That is 50 to 120 MB through the menus and the whole next
  loading, when memory is shortest. When the loading screen opens (`0x57cc6b`), the plugin takes them out of all shaders (the list is at
  `[0x8da718] + 0x46c`) and clears the game's own note of them (shader `+0x58`), so that the game sets the right ones at the next drawing.
  Measured with all 4K packages in eight races one after the other: 60 to 75 MB less in the races from the third on, 110 MB less at the peak.
  Several plugins may bring this file, also in different versions: only the newest copy works.
- The small letters of the menus and of the race display are two pictures of 17 MB that differ only in a faint green tone. The plugin
  gives one back and draws the menu's letters with that tone (`one_font.h`). Only with the fonts of 4K Menus.
- Menu scripts have 3 MB (the number at `0x6500af`); when they are full, the game ends with "Fatal error: Runtime error". Mods with many
  tracks come near that, so the plugin makes it 8 MB (`script_memory.h`).

## fo2_reflections

- Cars reflect six pictures per track (`data/tracks/shared/cubemaps`, most of them 512 x 512). The loader (`0x578910`) shrinks each to 128 x 128
  and makes no smaller levels. On a flat window one of those pixels is 15 to 25 pixels of a 1440p screen wide: you can count them.
- The plugin takes two calls: the one of the loader (`0x577b42`) and, inside it, the one that shrinks a picture (`0x578b6d`). It
  takes the picture before that and builds its own cube: the sun's glint in alpha as the game computes it (`(direction * sun) ^ 32`),
  all smaller levels, DXT5. That cube takes the place of the game's first one. The other two are smooth tables of light and stay at 128.
- At most 512 pixels a side in races and 1024 in the garage, the car shop and the menu (the set `menu`), because a race has little
  memory left. `fo2_reflections.txt` next to the plugin changes that: `512 1024` is the default, `128 128` is the plain game.
- It is only on while the archive of 4K Cars is in the game's `filesystem` list. The pictures: [docs/cars.md](../docs/cars.md).

## fo2_freelook

The camera is a scene node; its world matrix (`+0x80`) is made anew every frame in `0x54d0b0`. The plugin turns it right after
that, so the whole frame, visibility included, is drawn from the turned camera. Turning only the renderer's matrix leaves out
city blocks. The point it turns around comes from the car's own matrix (player table `0x6b21f8`, player `+0x33c`, car
`+0x1b0`), not from the position global `0x8daa98`, which is one frame old there.

`fo2_freecam_test.txt` next to the plugin holds the camera still for tests: `yaw pitch 0 zoom right up forward <car>`.

Two ways to use the stick (Options > Project 2026): "free" turns the camera around the car, "race" (`racecam.h`, also used by split
screen) looks where the stick points, at once, and ahead again when it is let go. Race mode keeps the height and does not tremble with
the stick. `g++ -DFO2_TEST` makes a build for tests: the stick comes from `fo2_stick_test.txt`, every picture's angles go into a csv.

## The settings page

- `settings.h` adds the page "Project 2026" to the game's Options, built from the pieces of the game's own pages. Every plugin that
  includes it brings only its own rows, so the page shows what is installed. The first plugin makes the page, the others add to it.
- The values are in `project2026.txt` next to `FlatOut2.exe`, one line per row. Nothing goes into the savegame.
- Plugins of different age work together: they talk through one function, `ask(what, row, value)`, and the page with the higher
  `VERSION` runs. If two plugins have the same row, the one with the higher rank speaks for both.
- `settings_world.h` has the rows for 4K World Textures, which has no plugin of its own: size of the track textures (1K, 2K, 4K) and,
  from World 1.1 on, how many of the added plants. They count from the next race on.
- So far Free-Look and Split Screen bring the page.

## fo2_steam

- The game's LAN mode still works. Every Steam player gets a made-up address `240.a.b.c` from the account number. The plugin
  replaces five entries of the game's import table; packets to 240.x go through Steam's relays, broadcasts to everybody in the
  Steam lobby. The Online button opens the LAN screens in this mode.
- `fo2_steam.txt`: `lobby friends|public|private|off`, `bots 0..6`, `difficulty easy|normal|hard`, `catchup on|off`. The plugin writes the
  last three when the host changes them in the menu.
- AI drivers (`steam_bots.h`): one more player of the host's PC, made the way the game makes its own. Only the host needs them. The driver in
  the car is the one the name says: the number is in the id that goes around anyway (`0x45dc3c`), so each PC picks the model itself.
- Their cars (`steam_sync.h`): the game sends the steering from the driver (`+0x684`, change per second `+0x6b8`), but a computer driver turns
  the wheels directly (`0x409774`) and leaves both at 0. The host fills them in before each packet. It also keeps the laps as they were
  driven; the game makes up times for laps far under the best one (`0x47ce7a`).
- Catch-up (`handicap.h`): the game changes a computer driver's throttle with the distance to the first player and pushes it when it is far
  behind (read at `0x470d70`). Off, it is one value per difficulty at any distance, without the push. Races only; a derby has none.
- Start (`steam_race.h`): the game starts a network race 10 seconds after all PCs have loaded (`0x4de6e4` sets the clock going, `0x4de8bc`
  asks for it). Now it waits for the host's button. In a stunt event every PC starts its own turns, so there the 10 seconds stay.
- End (`steam_race.h`): the way back to the lobby comes when the game's list of the race is complete, but the game looks only when somebody
  arrives or drops out (`+0x28`). The plugin looks as well, on each PC. The page has its own trap: when the last driver belongs to another PC,
  it hears of that driver before the list does, keeps "watch race" and is not made again. The plugin then sends the event the game sends itself
  (`0x7e3`). When no player drives any more, the host's plugin moves the game's own limit (`+0x2c`) to 5 seconds from then, 15 if a
  player has arrived; the game does the rest as always.
- Pages (`steam_pages.h`): rows CAR and PAINT where a car is chosen for a network game, and the map's picture where the host chooses maps
  (`map_pictures.h`: `single_player_track_images1` to `30`, two maps to a file, one file loaded at a time). Nothing of it goes over the network.
- Kick and ban (`steam_kick.h`, `steam_out.h`): the host decides, in the lobby. A ban holds as long as the lobby is open.
- What other PCs send is checked before the game reads it (`steam_guard.h`): hardened against malformed packets.
- The host quits a race: all are back in the lobby and the game stays open.
- Players may have different menu mods: only the lists of tracks and car classes have to be the same.
- `FO2_STEAM_TEST=<own number>@<udp port>,<other number>@<udp port>` joins several copies on one PC without Steam. Block
  `ISteamUserStats` in such copies, or a won test race unlocks achievements.

## fo2_split

- The PC game still has the consoles' split screen, but no menu leads there. The plugin adds the menu (`split_menu.h`), run
  as Lua after the game's own `main.bed`, and counts the points of a series of races.
- A cup is put together on the game's page for network games (`multiplayerbuildtournament.bed`), one list per kind of race. The choice of a track
  stays split screen's own. The pictures on the list come from `map_pictures.h`, shared with `fo2_steam`. Another version of that
  page: single races only, with a line in the log.
- Before a race the plugin clears the cup in memory (`CupManager:Clear()`), as the lobby does. The game loads a career cup that is not over
  together with the profile (`0x45e420`), and a split screen race then gets track and laps of the last race of that cup (`0x45cc80`). A normal
  single race clears it by itself (`0x45c800`).
- In these menus every device is read by itself. `fo2_zoom.dll` turns a controller's buttons, cross and stick into Enter, Esc and arrow keys
  (`SendInput`), so in the game's list of pressed keys (`0x8d7d60`) they look like the keyboard's. They have no scan code though. The plugin sees
  each key before the game's keyboard hook does (`0x55aad8`; the hook starts at `0x55aad0`, but Zoom has a jump there) and counts those with
  a scan code for the keyboard. Which device the game takes for the one in use (`0x8d7be4`) plays no part.
- Catch-up off is `handicap.h`, as in network games: the profile of the computer drivers is changed after the game has loaded it for a race.
- The race ends if fewer than two controllers are connected (`0x4947c4`); the plugin writes 2 while such a race runs. It adds a
  device manager for controllers three and four and a second keyboard with other keys.
- The game has a layout for two and four views, the plugin adds one for three. Messages, map and dark bars move into their
  own view. Glow and speed blur were made for one view only; each view gets its own (`split_blur.h`).
- Sound: with more than two people the game gives each of them the few sounds of a computer driver's car, a plain engine and no nitro
  (`0x423aa7`). In split screen everybody keeps their own. That needs more than the 64 channels the game asks FMOD for (`0x4207a7`): it
  gets 127, and in all other races those above 64 stay marked as reserved, so FMOD never uses them. The game takes the marks away when
  it stops all sounds (`0x421c40`), the plugin puts them back.
- The dark panel behind the lap number (`0x4bb500`): on wide screens `fo2_zoom.dll` jumps out of it at `0x4bb572` and comes back behind the
  instruction that keeps the width of its body. The body gets what lies on the stack. Without other plugins that is the width of the left panel,
  right by luck; with this plugin's calls in between it is 0, and only the slanted edges are left, in every race. `panel.h` replaces that piece of
  Zoom (`fo2_zoom.dll` + `0x6c50`). `fo2_menu.asi` can bring the same repair; the second one sees that and leaves it.
- The car screen shows every car in every paint: `scripts\split-cars.ps1` renders the game's own menu models with Blender into
  `fo2_split.bfs`. The plugin knows that archive by its size (`PICTURES` in `fo2_split.cpp`).

## Useful addresses

| What | Where |
|---|---|
| Players of a race | `[[[0x8E8410] + 0x9B8] + 0x14]`, a list of pointers; how many: `[[0x8E8410] + 0x9B8] + 0x988` |
| A player's car, gender, skin | player `+0x33c`, `+0x34c`, `+0x350` |
| Driver is out of the car | player `+0x380` is 1, `+0x384` milliseconds since |
| Car: world matrix, velocity | car `+0x1b0` (position `+0x1e0`), `+0x280` (m/s, writable) |
| Driver's bones | eleven 4x4 matrices from car `+0x2ae0`; torso `+0x2c20`, head `+0x2c60` |

`stb_image.h` (Sean Barrett, public domain or MIT) reads JPEG and PNG. `stb_dxt.h` (Fabian Giesen and Sean Barrett, public domain or MIT) packs DXT5.
