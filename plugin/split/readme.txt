SPLIT SCREEN for FlatOut 2 (Steam version)

Two to four players on one PC, against each other and up to six computer
drivers.

PLAY
  Main menu > Multiplayer > Local > Splitscreen, then three screens:
  1. Settings: race, arena or derby, a single race or a tournament, the car
     classes, upgrades, nitro, damage, how many people play, how many AI drivers,
     how good they are and their catch-up. Up/down changes the line, left/right
     the value. They are kept for next time.
  2. Track: left/right chooses it, up/down sets the laps (1 to 10). Every track
     starts with its own number, mostly 3 on the long ones and 4 on the others.
  3. Cars: one field per player. Everybody joins and chooses at the same time.
     Press A on a controller, Enter on the keyboard, or G for a second player on
     the same keyboard. Every field has two lines, CAR and PAINT: up/down changes
     the line, left/right the value. LB and RB on a controller always change the
     paint. The picture shows the car in that paint. Press the same button again
     when you are ready, B (Esc, F) to go back.
  Once all are ready, the track loads. Then any player starts the race with the
  same button: A, Enter or G.
  After the race press the same button once more (SELECT RACE) and choose the
  next track, with the same players and cars.

  Tournament: several races with points. After the settings you get the list of
  its tracks. ADD TRACKS adds one, up to 12, and PRESETS has the game's ready
  lists. To change one, choose EDIT QUEUE, go to the track and press A (Enter) for
  another track or other laps, or X (Delete; square on a PlayStation controller)
  to delete it. CONTINUE leads to the cars. After each race there is a table. The
  places give 10, 8, 6, 5, 4, 3, 2 and 1 points, for the AI drivers too, and the
  most points win. A race you leave early does not count and starts again.
  Afterwards the list is still there, for another round or for changes.

  AI catch-up: on, the AI drivers speed up when they are behind player 1 and wait
  when they are ahead, as the game has it. Off, they drive at their own pace.
  Derbies have none anyway.

  Up to four controllers, or a mix of controllers and keyboard. You drive with
  what you joined with. Two people can share the keyboard:

                 first player          second player
    Drive        as in the options     W S A D
    Handbrake    as in the options     F
    Nitro        as in the options     G
    Camera       as in the options     V
    Look back    as in the options     B
    Reset car    as in the options     T
    Join, ready  Enter                 G
    Back         Esc                   F

  Other keys: open fo2_split.txt next to FlatOut2.exe with Notepad.

  Look around: every player turns only their own camera, with the right stick of
  their controller or, for the first player on the keyboard, with the mouse. The
  look-back button shows the car from the front. In the views from behind the
  car only. No other mod is needed for this.
  Two ways to use the stick, in Options > Project 2026 > Camera mode, for all
  players together:
    Free   the stick turns the camera around the car, and it glides back
    Race   you look where you point the stick, at once, and ahead again when
           you let go

  Three players: two views above, one centred below.


INSTALL
  Subscribing or ticking it in the Mod Manager is not enough: the Mod Manager
  can only add data, and this is a plugin. Do this once:
  1. Close the game.
  2. Double-click install.cmd in this folder.
  3. Start the game.
  Updates install themselves the next time you start the game.

INSTALL BY HAND
  1. Copy fo2_split.asi into the FlatOut 2 folder, next to FlatOut2.exe.
     (Steam: right-click the game > Manage > Browse local files)
     Leave fo2_split.bfs where it is, or copy it there too: the pictures of the
     cars are in it.
  2. Open dxwrapper.ini in that folder with Notepad. Under [Plugins], set
     LoadPlugins = 1

REMOVE
  Double-click uninstall.cmd before you unsubscribe, or delete fo2_split.asi
  from the FlatOut 2 folder. Your settings stay in fo2_split.txt and
  project2026.txt.


GOOD TO KNOW
  - Races with two players are tested best. Arena events, derbies and three or
    four controllers are tested less. If something is off, please report it on
    github.com/ratheron/project-2026-flatout-2-remastered/issues
  - Ticking it in the Mod Manager changes nothing.
  - Split screen is for one PC. For players on other PCs there is the mod
    Online Multiplayer over Steam.
  - The game's Party Mode is under Multiplayer > Local too.
  - It changes one line in dxwrapper.ini and no other game file.
  - The pictures of the cars come from the game's own models and paints. Mods
    that change how a car looks do not change them.
  - Made for the Steam version. With any other FlatOut2.exe it stays off.
  - Problems? fo2_split.log next to FlatOut2.exe says what happened.
