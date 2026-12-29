4K MENUS for FlatOut 2 (Steam version)

4K menus, redrawn for today's screens: backgrounds up to 5120x2160 pixels for
16:9, 16:10, 21:9 and 4:3, sharp icons, maps and pictures, and a sharper intro,
menu films and cup films. The cars in the garage are no longer stretched on wide
screens, and with the mod 4K Cars they wear its sharp paint there too. Driver
portraits and the choice of your driver are not in this mod.


INSTALL
  1. Start the FlatOut 2 Mod Manager, tick this mod and save.
  2. Close the game and double-click install.cmd in this folder, once.
  3. Start the game.
  Step 2 adds a small plugin. The game itself can only read small backgrounds;
  the plugin shows the large ones. Without it you get smaller backgrounds, most
  of them stretched on wide screens like the cars in the garage, and the game's
  own loading screen. Icons, small pictures and films are the new ones either way.
  Updates install themselves the next time you start the game.

INSTALL BY HAND
  Instead of step 2:
  1. Copy fo2_menu.asi into the FlatOut 2 folder, next to FlatOut2.exe.
     (Steam: right-click the game > Manage > Browse local files)
  2. Open dxwrapper.ini in that folder with Notepad. Under [Plugins], set
     LoadPlugins = 1

REMOVE
  Double-click uninstall.cmd before you unsubscribe, or delete fo2_menu.asi from
  the FlatOut 2 folder. To switch the menus off for a while, untick the mod in
  the Mod Manager; the plugin then does nothing.


YOUR OWN PICTURES
  The large backgrounds are in the folder menu-pictures, as normal JPG or PNG
  files. Each has the name of the game's picture, so garage_bg.jpg is the garage.
  Put your own there under the same name. Wide pictures work best (5120x2160): each
  screen shows the middle part that fits its shape. A picture you delete is
  replaced by the smaller one in the mod, the loading screen by the game's own.


GOOD TO KNOW
  - It changes only how the menus look. Your savegames stay as they are.
  - install.cmd changes one line in dxwrapper.ini and no other game file.
  - If two mods change the same picture, the one further down in the Mod Manager
    wins.
  - The mod brings the game's own fonts without the empty space in their pictures:
    the text looks the same and needs less memory. Font mods have no effect while
    this mod is on.
  - The folder source has the menu graphics in full quality, for people who want to
    change them. The game does not read it.
  - Made for the Steam version. With any other FlatOut2.exe the plugin stays off.
  - Problems? fo2_menu.log next to FlatOut2.exe says what happened. Please report
    them here, with the screen and your resolution:
    https://github.com/ratheron/project-2026-flatout-2-remastered/issues
