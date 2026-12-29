// More to see on the pages of a network game, for fo2_steam.cpp: LAN and Steam. Each player's own pages, nothing about it goes over the network.
//
//   - Choosing a car: the rows CAR and PAINT, as in split screen. The game has the paints on up and down there, and nothing on the page says so.
//   - Choosing a map, and the list of the maps of a cup: the picture of the map, the one the game shows in single player. It is in the game's own files,
//     two maps to a file. Only one of these files is loaded at a time.
//
// Single player, split screen and the party mode use some of the same pages; there they stay as they are.
#pragma once

// A menu's textures: the game loads them when it opens the menu and frees them when it leaves it. This does both for
// single ones in between, as in fo2_split.cpp. A set is a ring: { previous, next, texture }, its head ends with the number of textures.
static const unsigned VA_TEXTURES = 0x8e8428, TEX_SET_SIZE = 0x14, TEX_SET_N = 0xc, VA_LOAD_NEXT = 0x54dc20, VA_BEFORE_LOAD = 0x8da6e8, VA_AFTER_LOAD = 0x8da6ec, VA_FREE_NODES = 0x69d2fc;
static const unsigned TEX_USERS = 0x4, TEX_LOADED = 0x10, TEX_NAME = 0x20, TEX_NAME_ROOM = 0x34;
static const int MENU_SETS[] = { 0, 0xe, 0xf };
struct TexNode { TexNode *prev, *next; u8* tex; };
static TexNode* texture_set(int i) { return (TexNode*)(*(u8**)va(VA_TEXTURES) + i * TEX_SET_SIZE); }
static void load_textures() {
    void (*before)() = *(void(**)())va(VA_BEFORE_LOAD), (*after)() = *(void(**)())va(VA_AFTER_LOAD);
    for (int i : MENU_SETS) {
        TexNode* set = texture_set(i); int n = 0; for (TexNode* t = set->next; t != set; t = t->next) if (!(t->tex[TEX_LOADED] & 1)) n++;
        while (n--) { if (before) before(); int a = i; void *c = *(void**)va(VA_TEXTURES), *next = va(VA_LOAD_NEXT); asm volatile("call *%2" : "+a"(a), "+c"(c) : "r"(next) : "edx", "cc", "memory"); if (after) after(); }
    }
}
static void free_texture(const char* name) {
    for (int i : MENU_SETS) {
        TexNode* set = texture_set(i);
        for (TexNode* t = set->next; t != set; t = t->next) {
            const char* own = U32(t->tex, TEX_NAME_ROOM) >= 16 ? *(const char**)(t->tex + TEX_NAME) : (const char*)t->tex + TEX_NAME; if (_stricmp(own, name)) continue;
            u8* tex = t->tex; t->prev->next = t->next; t->next->prev = t->prev; --*(int*)((u8*)set + TEX_SET_N);
            *(void**)t = *(void**)va(VA_FREE_NODES); *(void**)va(VA_FREE_NODES) = t;
            if (--*(int*)(tex + TEX_USERS) <= 0) ((void(__thiscall*)(void*, int))**(void***)tex)(tex, 1);
            return;
        }
    }
}
static int __cdecl lua_pictures(lua_State* L) {                 // FO2Pictures('load'), FO2Pictures('free', file)
    const char *what = lua_gettop(L) ? lua_tostring(L, 1) : NULL, *file = lua_gettop(L) > 1 ? lua_tostring(L, 2) : NULL;
    if (what && *(void**)va(VA_TEXTURES)) { if (!strcmp(what, "load")) load_textures(); else if (!strcmp(what, "free") && file) free_texture(file); }
    return 0;
}
static bool pictures_work() {                                  // the functions around the sets: as they were read
    static const u8 next[] = { 0x8D, 0x14, 0x80, 0x56, 0x8D, 0x34, 0x91, 0x8B, 0x56, 0x10 }, loaded[] = { 0x8B, 0x41, 0x08, 0x84, 0x50, 0x10 }, count[] = { 0xFF, 0x47, 0x0C }, gone[] = { 0x89, 0x51, 0x04, 0x7F, 0x06, 0x8B, 0x11, 0x6A, 0x01, 0xFF, 0x12 };
    return !memcmp(va(VA_LOAD_NEXT), next, sizeof next) && !memcmp(va(0x54dc40), loaded, sizeof loaded) && !memcmp(va(0x54dac5), count, sizeof count) && !memcmp(va(0x54dcab), gone, sizeof gone) &&
        *va(0x54da50) == 0xA1 && U32(va(0x54da50), 1) == num(va(VA_FREE_NODES)) && U16(va(0x532fb5), 0) == 0x158B && U32(va(0x532fb5), 2) == num(va(VA_TEXTURES));
}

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
local function inside(f, name)                      -- a function's upvalue by its name: value, number
	for i = 1, 60 do
		local n, v = FO2GetUpvalue(f, i)
		if not n then return end
		if n == name then return v, i end
	end
end

local files                                        -- a picture's name: its file, its place in it, the file's size
local function picture_of(level)
	if not files then
		files = {}
		for n = 1, 30 do
			local file = 'single_player_track_images' .. n
			for name, place in pairs(_G[file] or {}) do files[name] = { file, place, _G[file .. '_size'] } end
		end
	end
	local icon = level and Levels[level] and Levels[level].TrackIcon
	if icon and files[icon .. '_sp'] then return icon .. '_sp', files[icon .. '_sp'] end
end

-- A file may only go when no picture is left that comes from it: the picture would keep pointing to where the file was. The game's own pages
-- (single race, the arenas on the page here) use some of the same files and keep their pictures while the menu is open.
local users = {}                                   -- file: the names of the pictures that were made from it
local sub_image = SubImage
function SubImage(name, file, at, size, kind)
	users[file] = users[file] or {}
	users[file][name] = true
	return sub_image(name, file, at, size, kind)
end
local function drop(name, file)
	local pic = wm.GetResource(name)
	if pic then wm.DeleteResource(pic) end
	for other in pairs(users[file] or {}) do
		if wm.GetResource(other) then return end
	end
	users[file] = nil
	FO2Pictures('free', ResourceDataPath .. file)
end

local shown                                        -- the picture that was loaded for this, its file; also after its page was left
local function show_map(self, window, level)
	local name, from = picture_of(level)
	if not name then return end
	local mine
	local pic = self.resources[self.name .. '#' .. name]        -- the page has some itself
	if not pic then
		mine = 'fo2_' .. name
		pic = wm.GetResource(mine)
		if not pic then
			pic = SubImage(mine, from[1] .. '.tga', from[2], from[3])
			wm.LoadResources()
			FO2Pictures('load')
		end
	end
	window:AttachResource(pic)
	local old = shown
	shown = mine and { mine, from[1] .. '.tga' }
	if old and old[1] ~= mine then drop(old[1], old[2]) end
	return pic
end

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

-- the maps of a cup: the one that is marked; while none is marked, the last one of the list
local cup = menu_multiplayer_buildtournament
local cup_init, cup_update = cup.init, cup.update
local level, marked
local function look(self)
	local pic, info, keys = W('fo2_map'), W('info_window'), W('edit_handler')
	if not pic or not info or not keys then return end
	local visible = info:IsVisible()
	local edit = visible and visible ~= 0
	local at = edit and inside(keys.onKeyPressed, 'CurrentEvent') or table.getn(Events)
	local is = Events[at] and Events[at].trackid
	if is == level and edit == marked then return end
	level, marked = is, edit
	local shows = is and show_map(self, pic, is)
	if shows then
		local size = wm.GetResourceSize(shows)     -- in the page's units, which are as wide as the screen: other numbers at 4:3
		local k = math.min(200 / size[2], 270 / size[1])
		pic:SetSize(size[1] * k, size[2] * k)
		pic:SetPosition(485 - size[1] * k / 2, 88)
		W('fo2_map_name'):SetPosition(485, 92 + size[2] * k)
		pic:ShowWindow()
	else
		pic:HideWindow()
	end
	W('fo2_map_name'):SetTitle(is and not edit and L(Levels[is].Name) or L"")
end
function cup.init(self)
	level, marked = nil, nil
	cup_init(self)
	if not FO2NetworkGame() then return end
	Frame{Name='fo2_map',Position=POS(372,88),Size=SIZE(227,200)}
	StaticText{Name='fo2_map_name',Position=POS(485,292),Font=fontmedium(),Color=GetPaletteColor(34),Align=FONTF_CENTER}
	W('fo2_map'):HideWindow()
	look(self)
end
function cup.update(self, time)
	cup_update(self, time)
	if FO2NetworkGame() and not GUI:IsMenuAnimating() then look(self) end
end
)lua";

static void pages_script(lua_State* L) {                      // after the menu script; a part that does not work leaves its pages as the game has them
    char err[200]; lua_register(L, "FO2Pictures", lua_pictures);
    if (!lua_run(L, "@fo2_steam_pages", PAGES_SCRIPT, err, sizeof err)) { logln("the pages for cars and maps stay as they are (%s)", err); return; }
    if (!lua_run(L, "@fo2_steam_cars", CARS_SCRIPT, err, sizeof err)) logln("no rows for car and paint (%s)", err);
    if (!pictures_work()) logln("no pictures of the maps: other code than expected");
    else if (!lua_run(L, "@fo2_steam_maps", MAPS_SCRIPT, err, sizeof err)) logln("no pictures of the maps (%s)", err);
}
