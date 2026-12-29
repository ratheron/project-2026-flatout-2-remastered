// More to see on the pages of a network game, for fo2_steam.cpp: LAN and Steam. Each player's own pages, nothing about it goes over the network.
//
//   - Choosing a car: the rows CAR and PAINT, as in split screen. The game has the paints on up and down there, and nothing on the page says so.
//   - Choosing a map, and the list of the maps of a cup: the picture of the map, the one the game shows in single player. It is in the game's own files,
//     two maps to a file. Only one of these files is loaded at a time.
//
// Single player, split screen and the party mode use some of the same pages; there they stay as they are.
#pragma once

#include "map_pictures.h"

// ---- is this for a network game? ------------------------------------------------------
static const char PAGES_SCRIPT[] = R"lua(
local where                                        -- 'new': a network game is being made; 'lobby': in its lobby; false: elsewhere
for name, what in pairs({ menu_multiplayer_creategame = 'new', menu_multiplayer_lobby = 'lobby', menu_multiplayer_lobby_changeoptions = 'lobby',
	menu_mainmenu = false, menu_singleplayer = false, menu_local = false, menu_partymode = false, menu_multiplayer = false, menu_lan_modeselect = false }) do
	local menu, what = _G[name], what
	local init = menu and menu.init
	if init then
		menu.init = function(self, child)
			where = what
			init(self, child)
		end
	end
end
function FO2NetworkGame() return where end
)lua";

// ---- CAR and PAINT -----------------------------------------------------------------------
static const char CARS_SCRIPT[] = R"lua(
local PAINTS = 5                                   -- every car has as many
local X, Y, WIDE, HIGH, VALUE = 377, 299, 210, 17, 80
local german = FO2Steam('german')
local TITLES = german and { L"WAGEN", L"LACK" } or { L"CAR", L"PAINT" }
local page = menu_carselection
local rows                                         -- the page is open for a network game

local enter = EnterCarSelection
function EnterCarSelection(ok, back, cars, purchase, all, only_description, tutorial, background, testtrack, class, title, hide_car)
	rows = FO2NetworkGame() and not purchase and not only_description
	enter(ok, back, cars, purchase, all, only_description, tutorial, background, testtrack, class, title, hide_car)
end

local function add_rows(self)
	local bar, cars = W('garage_cars'), self.GarageCars
	local one = table.getn(cars) < 2               -- the host's car for everybody: only the paint is left to choose
	local row, now = one and 2 or 1, 1             -- 1 the car, 2 the paint; the car's place in the bar
	local arrow = GetResourceSize(self:getResource('selection_arrow_r'))
	for n, title in ipairs(TITLES) do
		local y = Y + (n - 1) * (HIGH + 1)
		Frame{Name='fo2_back'..n,Position=POS(X,y),Size=SIZE(WIDE,HIGH),Layer=2}:AttachResource(self:getResource('black_transparent_50'))
		StaticText{Name='fo2_title'..n,Title=title,Position=POS(X+8,y-1),Font=fontmedium(),Color=GetPaletteColor(33),Layer=4}
		StaticText{Name='fo2_value'..n,Position=POS(X+VALUE,y-1),Font=fontmedium(),Color=GetPaletteColor(34),Layer=4}
	end
	Frame{Name='fo2_mark',Position=POS(X,Y),Size=SIZE(WIDE,HIGH),Layer=3}:AttachResource(self:getResource('white_transparent'))
	W('fo2_mark'):SetAlpha(0.15)
	Frame{Name='fo2_less',Position=POS(X,Y),Size=arrow,Layer=4}:AttachResource(self:getResource('selection_arrow_r'))
	Frame{Name='fo2_more',Position=POS(X,Y),Size=arrow,Layer=4}:AttachResource(self:getResource('selection_arrow_l'))

	local function leaving() return self.goingforward or self.goingback end
	local function show()
		if leaving() then return end
		W('fo2_value1'):SetTitle(L(string.upper(db.FlatOut2.Cars:GetProperty('Car', self.SelectedCar).Name)))
		W('fo2_value2'):SetTitle(L(string.format('%d / %d', self.SelectedSkin, PAINTS)))
		local y = Y + (row - 1) * (HIGH + 1)
		local wide = wm.GetTextExtents(W('fo2_value'..row):GetTitle(), fontmedium())
		W('fo2_mark'):SetPosition(X, y)
		W('fo2_less'):SetPosition(X + VALUE - 12, y + 2)
		W('fo2_more'):SetPosition(X + VALUE + wide + 5, y + 2)
	end

	-- the car: the bar does it, as before
	local change = bar.onButtonChange
	bar.onButtonChange = function(bar, id)
		if leaving() then return end
		change(bar, id)
		now = id
		show()
	end
	-- the paint: keys of its own, because left and right belong to the bar
	local paint = InputHandler{Name='fo2_paint_keys'}
	local function go(to)
		if leaving() or to == row or one then return end
		row = to
		playmenusound_move()
		if row == 1 then bar:SetFocus() else paint:SetFocus() end
		show()
	end
	bar.onMoveUp = function() go(2) end
	bar.onMoveDown = bar.onMoveUp
	paint.onKeyPressed = function(Self, Character, VirtualKey, ScanCode)
		if leaving() then return end
		local by = VirtualKey == KeyCodes['BUTTON_LEFT'] and -1 or VirtualKey == KeyCodes['BUTTON_RIGHT'] and 1
		if by then
			self.SelectedSkin = math.mod(self.SelectedSkin - 1 + by + PAINTS, PAINTS) + 1
			GUI:LoadCarSkin(self.SelectedSkin)
			playmenusound_move()
			show()
		elseif VirtualKey == KeyCodes['BUTTON_UP'] or VirtualKey == KeyCodes['BUTTON_DOWN'] then
			go(1)
		elseif VirtualKey == KeyCodes['BUTTON_START'] then
			bar:onChildAction(now)
		elseif VirtualKey == KeyCodes['BUTTON_SELECT'] then
			bar:onBack()
		end
	end

	-- start with the car and the paint the player has in the lobby
	local me = FO2NetworkGame() == 'lobby' and Session and Session:GetLocalPlayer(1)
	if me and me.CarValid then
		for id, car in ipairs(cars) do
			local skin = me.CarSkin
			if car.index == me.Car and skin and skin >= 1 and skin <= PAINTS and (id > 1 or skin > 1) then
				local update = UpdateCarInfo                -- the page takes the first paint for a new car
				UpdateCarInfo = function(car, menu, still) update(car, menu, still, skin) end
				bar:SetSelectedButton(id - 1, FALSE)
				bar:onButtonChange(id)
				UpdateCarInfo = update
				self.SelectedSkin = skin
			end
		end
	end
	if one then paint:SetFocus() else bar:SetFocus() end
	show()
end

local init = page.init
function page.init(self)
	init(self)
	if rows then add_rows(self) end
end
)lua";

// ---- the pictures of the maps ------------------------------------------------------------
static const char MAPS_SCRIPT[] = R"lua(
-- choosing a map: the frame is there, with one picture for all maps of a kind
local maps = menu_multiplayer_trackselection
local maps_init = maps.init
local refresh = inside(maps_init, 'RefreshInfo')
if not refresh then error('another page for the maps') end
local _, number = inside(refresh, 'SelectedTrack')
if not number then error('another page for the maps') end
function maps.init(self)
	maps_init(self)
	if not FO2NetworkGame() then return end
	local function show()
		local _, at = FO2GetUpvalue(refresh, number)
		show_map(self, W('track_image'), at and ValidTracks and ValidTracks[at])
	end
	local handler = W('handler')
	local pressed = handler.onKeyPressed
	handler.onKeyPressed = function(Self, Character, VirtualKey, ScanCode)
		pressed(Self, Character, VirtualKey, ScanCode)
		if VirtualKey ~= KeyCodes['BUTTON_START'] and VirtualKey ~= KeyCodes['BUTTON_SELECT'] then show() end
	end
	show()
end

pictures_in_cup(FO2NetworkGame)
)lua";                                                  // behind MAP_PICTURES

// ---- the laps in the list of a cup --------------------------------------------------------
static const char LAPS_SCRIPT[] = R"lua(
-- the number on each small picture: on a wide screen the game puts it beside the picture, where nobody sees it
local function laps_on_picture(menu, x)
	local init = menu.init
	function menu.init(self)
		init(self)
		if not FO2NetworkGame() then return end
		local wide = GetResourceSize(self:getResource('track_images_forest1'))[1]
		for i = 1, 12 do W('event_info_' .. i):SetPosition(math.min(x, wide - 71 + x), 18) end
	end
end
laps_on_picture(menu_multiplayer_buildtournament, 66)
laps_on_picture(menu_multiplayer_tournament_presets, 60)
)lua";

static void pages_script(lua_State* L) {                      // after the menu script; a part that does not work leaves its pages as the game has them
    char err[200]; pictures_for(L);
    if (!lua_run(L, "@fo2_steam_pages", PAGES_SCRIPT, err, sizeof err)) { logln("the pages for cars and maps stay as they are (%s)", err); return; }
    if (!lua_run(L, "@fo2_steam_cars", CARS_SCRIPT, err, sizeof err)) logln("no rows for car and paint (%s)", err);
    if (!lua_run(L, "@fo2_steam_laps", LAPS_SCRIPT, err, sizeof err)) logln("the laps in the list of a cup stay where the game has them (%s)", err);
    if (!pictures_work()) logln("no pictures of the maps: other code than expected");
    else if (!lua_run(L, "@fo2_steam_maps", MAPS_SCRIPT, err, sizeof err, MAP_PICTURES)) logln("no pictures of the maps (%s)", err);
}
