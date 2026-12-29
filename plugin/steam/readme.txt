ONLINE MULTIPLAYER OVER STEAM for FlatOut 2 (Steam version)

The game's online servers are gone. With this plugin the Online button works
again, for up to 8 players. No port forwarding, no VPN.

EVERY player needs this plugin.

PLAY
  Host      Multiplayer > Online > create a game. The last row, Lobby, says who
            can join: public or friends only. Press F9 in the lobby to invite.
  Friends   Accept the invite, or pick "Join game" in the Steam friends list.
            You land in the host's lobby.
  Everybody Multiplayer > Online > join shows the games of your Steam friends
            and the public games.

  If the host quits a race, everybody goes back to the lobby.

  AI drivers: the host sets how many (0 to 6) and how good they are, when
  creating the game or later in the options of the lobby. They only take free
  places: when somebody joins a full lobby, one of them leaves. (Not in the
  middle of a race: with eight cars in it, wait until the race is over.) They
  race and they drive derbies, but not the stunts. Only the host needs version
  1.2 for this.
  AI CATCH-UP off (version 1.3): they no longer get faster when they are far
  behind and slower when they are ahead. The host sets it for the whole lobby.

  A race starts when the host presses the button. When all players are finished
  or wrecked, the AI drivers still on the way are out after a few seconds, and
  everybody can go back to the lobby.

  Kick and ban: only the host can, in the lobby. Pick "Player details", choose
  the player, then Kick or Ban. If the player's name on Steam is another one
  than in the game, the question shows both.
  After a kick the player can come back. A banned player cannot come back while
  this lobby is open, not even after a race. A new lobby starts without bans,
  and so does a new host. A ban is on the Steam account: with a second account
  the player can come back.
  To lift a ban, pick "Player details" and your own row, then "Lift a ban". If
  you are alone in the lobby, "Lift a ban" is a button there.
  While somebody is banned, new players on your home network have to join
  through Online too. In LAN games there is only Kick.
  In a race, quit it first: everybody is then back in the lobby.

  Friends can join without an invite. If only invited friends should get in,
  make a text file fo2_steam.txt next to FlatOut2.exe with this line:
  lobby private


INSTALL
  Subscribing or ticking it in the Mod Manager is not enough: the Mod Manager
  can only add data, and this is a plugin. Do this once:
  1. Close the game.
  2. Double-click install.cmd in this folder.
  3. Start the game through Steam.
  Updates install themselves the next time you start the game.

INSTALL BY HAND
  1. Copy fo2_steam.asi into the FlatOut 2 folder, next to FlatOut2.exe.
     (Steam: right-click the game > Manage > Browse local files)
  2. Open dxwrapper.ini in that folder with Notepad. Under [Plugins], set
     LoadPlugins = 1

REMOVE
  Double-click uninstall.cmd before you unsubscribe, or delete fo2_steam.asi
  from the FlatOut 2 folder.


GOOD TO KNOW
  - Ticking it in the Mod Manager changes nothing.
  - Other mods are fine as long as all players have the same tracks and car
    classes. If they differ, the game cannot be joined.
  - AI drivers in LAN games are not tested yet. Set them to 0 there if
    something goes wrong.
  - It changes one line in dxwrapper.ini and no other game file.
  - Made for the Steam version. With any other FlatOut2.exe it does nothing.
  - Problems? fo2_steam.log next to FlatOut2.exe says what happened. Compare
    the logs of both players.
