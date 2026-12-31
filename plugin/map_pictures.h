// The pictures of the maps, for the pages where the game does not show them: network games (steam_pages.h) and split screen (split_menu.h).
// They are the ones the game shows in single player, from its own files, two maps to a file. Only one of these files is loaded at a time.
#pragma once
#include "menuscript.h"

// A menu's textures: the game loads them when it opens the menu and frees them when it leaves it. This does both for
// single ones in between. A set is a ring: { previous, next, texture }, its head ends with the number of textures.
static const unsigned VA_TEXTURES = 0x8e8428, TEX_SET_SIZE = 0x14, TEX_SET_N = 0xc, VA_LOAD_NEXT = 0x54dc20, VA_BEFORE_LOAD = 0x8da6e8, VA_AFTER_LOAD = 0x8da6ec, VA_FREE_NODES = 0x69d2fc;
static const unsigned TEX_USERS = 0x4, TEX_LOADED = 0x10, TEX_NAME = 0x20, TEX_NAME_ROOM = 0x34;
static const int MENU_SETS[] = { 0, 0xe, 0xf };
struct TexNode { TexNode *prev, *next; unsigned char* tex; };
static TexNode* texture_set(int i) { return (TexNode*)(*(unsigned char**)va(VA_TEXTURES) + i * TEX_SET_SIZE); }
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
            const char* own = *(unsigned*)(t->tex + TEX_NAME_ROOM) >= 16 ? *(const char**)(t->tex + TEX_NAME) : (const char*)t->tex + TEX_NAME; if (_stricmp(own, name)) continue;
            unsigned char* tex = t->tex; t->prev->next = t->next; t->next->prev = t->prev; --*(int*)((unsigned char*)set + TEX_SET_N);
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
    static const unsigned char next[] = { 0x8D, 0x14, 0x80, 0x56, 0x8D, 0x34, 0x91, 0x8B, 0x56, 0x10 }, loaded[] = { 0x8B, 0x41, 0x08, 0x84, 0x50, 0x10 }, count[] = { 0xFF, 0x47, 0x0C }, gone[] = { 0x89, 0x51, 0x04, 0x7F, 0x06, 0x8B, 0x11, 0x6A, 0x01, 0xFF, 0x12 };
    return !memcmp(va(VA_LOAD_NEXT), next, sizeof next) && !memcmp(va(0x54dc40), loaded, sizeof loaded) && !memcmp(va(0x54dac5), count, sizeof count) && !memcmp(va(0x54dcab), gone, sizeof gone) &&
        *va(0x54da50) == 0xA1 && *(void**)va(0x54da51) == va(VA_FREE_NODES) && *va(0x532fb5) == 0x8B && *va(0x532fb6) == 0x15 && *(void**)va(0x532fb7) == va(VA_TEXTURES);
}

static const unsigned VA_GETUPVALUE = 0x5ff0d0;               // the game's Lua: debug.getupvalue
static void pictures_for(lua_State* L) { lua_register(L, "FO2Pictures", lua_pictures); lua_register(L, "FO2GetUpvalue", (lua_CFunction)va(VA_GETUPVALUE)); }

// Goes in front of a script (the last argument of lua_run): show_map(menu, window, map) and pictures_in_cup(when)
static const char MAP_PICTURES[] = R"lua(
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
-- Every page makes its pictures under new names each time it opens, so only the files that can go are listed here, and names that are gone leave
-- the list; else it grows with every page until the memory of the scripts (3 MB) is full and the game ends with "Runtime error".
local users = {}                                   -- file: the names of the pictures that were made from it
local sub_image = SubImage
function SubImage(name, file, at, size, kind)
	if string.find(file, '^single_player_track_images%d+%.tga$') then
		local names = users[file] or {}
		for other in pairs(names) do
			if not wm.GetResource(other) then names[other] = nil end
		end
		names[name] = true
		users[file] = names
	end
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

-- the maps of a cup: the one that is marked; while none is marked, the last one of the list
local function pictures_in_cup(wanted)              -- wanted(): the page was opened for something that is to have them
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
		if not wanted() then return end
		Frame{Name='fo2_map',Position=POS(372,88),Size=SIZE(227,200)}
		StaticText{Name='fo2_map_name',Position=POS(485,292),Font=fontmedium(),Color=GetPaletteColor(34),Align=FONTF_CENTER}
		W('fo2_map'):HideWindow()
		look(self)
	end
	function cup.update(self, time)
		cup_update(self, time)
		if wanted() and not GUI:IsMenuAnimating() then look(self) end
	end
end
)lua";
