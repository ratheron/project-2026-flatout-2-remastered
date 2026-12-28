// One settings page for everything of Project 2026, in the game's own Options: "PROJECT 2026", behind the key page.
//
// Every plugin includes this and brings only its own rows; the rows for mods without a plugin (World) are in settings_world.h, which
// every plugin has too. The first plugin makes the page, the others add to it. A row that several plugins have stands there once.
// The page is built from the pieces of the game's own option pages (optionsmenu.bed), nothing of the game is replaced.
//
// The values are in project2026.txt next to the plugins, one line per row: name, value, a note behind #. A plugin only touches the
// lines of its own rows; what is missing or makes no sense counts as the standard value. Nothing goes into the savegame.
//
// Plugins of different age: each one answers the page through one function, ask(what, row, value), and what those words mean never
// changes. The page with the higher VERSION replaces the functions of a lower one and keeps the rows. For a row that several
// plugins have, the one with the highest rank speaks, writes the file and does the work; the others are only told the new value.
// A plugin from before the page takes no part and is not disturbed: all of them only chain on the call after main.bed.
//
//   DllMain:     p26::start(rows, n, folder, logln);         rows[0].value is live from now on
//   after_menu:  p26::page(L, "freelook");                   see take_main() in menuscript.h
#pragma once
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <initializer_list>
#include "menuscript.h"

namespace p26 {
static const int SHARED = 1;                                     // version of the shared rows in settings_world.h; goes up with every change there
enum { VALUES = 6, LANGS = 5, ROWS = 16 };                       // languages: English, German, French, Italian, Spanish
struct Text { const char* in[LANGS]; };                          // single bytes as in Windows-1252; NULL: the English one
struct Row {
    const char *name, *note;                                     // in the file: the name, and what stands behind the value
    int order, rank;                                             // place on the page, small first; who speaks for a row that several plugins have
    int count, value;                                            // how many values; the one that counts, at the start the standard value
    const char* word[VALUES];                                    // the values in the file
    Text title, shown[VALUES], about[VALUES];                    // on the page: the row, its values, a line of explanation for each
};
static const char FILE_NAME[] = "project2026.txt";
static const char HEAD[] =
    "# Project 2026: settings of our FlatOut 2 mods. The game has them too: Options > Project 2026.\r\n"
    "# One line per setting: name, value. Without a line, or with a value that does not exist, the standard value counts.\r\n\r\n";
static Row* g_rows[ROWS]; static int g_n; static char g_path[MAX_PATH + 32]; static void (*g_log)(const char*, ...);

// ---- the file --------------------------------------------------------------------------------------------------------
static bool blank(char c) { return c == ' ' || c == '\t' || c == '\r'; }
struct Lines {                                                   // goes through a text line by line
    const char *at, *stop, *line, *end; char name[64], val[64];
    Lines(const char* t, size_t n) : at(t), stop(t + n) { if (n >= 3 && !memcmp(t, "\xEF\xBB\xBF", 3)) at += 3; }
    bool next() {                                                // line to at: the whole line; name and val: its first two words, "" if there are none
        if (at >= stop) return false;
        line = at; end = (const char*)memchr(at, '\n', stop - at); at = end ? end + 1 : stop; if (!end) end = stop;
        const char* s = line;
        for (char* w : { name, val }) { size_t k = 0; while (s < end && blank(*s)) s++; for (; s < end && !blank(*s) && *s != '#'; s++) if (k < 63) w[k++] = *s; w[k] = 0; }
        return true;
    }
};
static int row_of(const char* name) { for (int i = 0; i < g_n; i++) if (!_stricmp(name, g_rows[i]->name)) return i; return -1; }
static int number_of(const Row& r, const char* w) { for (int i = 0; i < r.count; i++) if (!_stricmp(w, r.word[i])) return i; return -1; }

// The whole file; NULL: none, or not a text we could write back (then it is put aside as project2026.txt.old)
static char* load(size_t* n) {
    *n = 0; FILE* f = fopen(g_path, "rb"); if (!f) return NULL;
    char* t = (char*)malloc(65537); size_t got = t ? fread(t, 1, 65537, f) : 0; fclose(f); if (!t) return NULL;
    if (got <= 65536 && !memchr(t, 0, got)) { t[got] = 0; *n = got; return t; }
    char old[MAX_PATH + 40]; snprintf(old, sizeof old, "%s.old", g_path); MoveFileExA(g_path, old, MOVEFILE_REPLACE_EXISTING);
    g_log("%s is not a plain text: put aside as %s.old, standard values", FILE_NAME, FILE_NAME); free(t); return NULL;
}
// The same file with this row's line as it is now, and a line for every row of ours that has none; everything else as it was
static void write(int row) {
    size_t n = 0; char* t = load(&n); char to[MAX_PATH + 40]; snprintf(to, sizeof to, "%s.new", g_path);
    FILE* f = fopen(to, "wb"); if (!f) { g_log("cannot write %s", FILE_NAME); free(t); return; }
    auto put_line = [&](const Row& r) { fprintf(f, "%-10s %-6s # %s\r\n", r.name, r.word[r.value], r.note); };
    bool done[ROWS] = {}; Lines l(t ? t : "", n); if (!n) fputs(HEAD, f); else fwrite(t, 1, l.at - t, f);
    while (l.next()) {
        int i = row_of(l.name); if (i >= 0 && done[i] && i == row) continue;                     // twice in the file: only the first one counts
        if (i >= 0) done[i] = true;
        if (i >= 0 && i == row) put_line(*g_rows[i]); else { fwrite(l.line, 1, l.at - l.line, f); if (l.at[-1] != '\n') fputs("\r\n", f); }
    }
    for (int i = 0; i < g_n; i++) if (!done[i]) put_line(*g_rows[i]);
    bool ok = !ferror(f); ok = !fclose(f) && ok; free(t);
    if (!ok || !MoveFileExA(to, g_path, MOVEFILE_REPLACE_EXISTING)) { DeleteFileA(to); g_log("cannot write %s", FILE_NAME); }
}
static void read() {
    size_t n = 0; char* t = load(&n); bool done[ROWS] = {}, all = t != NULL; Lines l(t ? t : "", n);
    while (l.next()) {
        int i = row_of(l.name); if (i < 0 || done[i]) continue;
        done[i] = true; int v = number_of(*g_rows[i], l.val); if (v >= 0) g_rows[i]->value = v; else g_log("%s: '%s %s' is not a value, %s counts", FILE_NAME, l.name, l.val, g_rows[i]->word[g_rows[i]->value]);
    }
    free(t); for (int i = 0; i < g_n; i++) all &= done[i];
    if (!all) write(-1);                                         // so that every row can be found in the file
}
}
#include "settings_world.h"

namespace p26 {
static void start(Row* rows, int n, const char* folder, void (*log)(const char*, ...)) {
    g_log = log; snprintf(g_path, sizeof g_path, "%s%s", folder, FILE_NAME);
    for (int i = 0; i < n; i++) g_rows[g_n++] = rows + i;
    world_rows(folder); read();
}

// ---- the page --------------------------------------------------------------------------------------------------------
static int language() {
    static const wchar_t* const BACK[LANGS] = { L"", L"ZUR\u00DCCK", L"RETOUR", L"INDIETRO", L"VOLVER" };        // the game's own word for "back"
    const uint32_t* t = *(const uint32_t**)va(0x8da574); const wchar_t* back = t && t[0] > 556 ? (const wchar_t*)t[1 + 2 * 556] : NULL;
    for (int i = 1; back && i < LANGS; i++) if (!wcscmp(back, BACK[i])) return i;
    return 0;
}
static const char* say(const Text& t) { const char* s = t.in[language()]; return s ? s : t.in[0] ? t.in[0] : ""; }

// What the page asks: ask(what, row, value). Values are numbers from 0 on, only "tell" and the answer to "set" have the word in the file
static int __cdecl ask(lua_State* L) {
    int n = lua_gettop(L); const char *what = n > 0 ? lua_tostring(L, 1) : NULL, *name = n > 1 ? lua_tostring(L, 2) : NULL, *val = n > 2 ? lua_tostring(L, 3) : NULL;
    if (!what) return 0;
    char out[256] = ""; const char* to = out;
    if (!strcmp(what, "rows")) { for (int i = 0; i < g_n; i++) { size_t k = strlen(out); snprintf(out + k, sizeof out - k, "%s ", g_rows[i]->name); } lua_pushstring(L, out); return 1; }
    if (!strcmp(what, "log")) { g_log("settings page: %s", name ? name : "?"); return 0; }
    int i = name ? row_of(name) : -1; if (i < 0) return 0;
    Row& r = *g_rows[i]; int at = val ? atoi(val) : 0; if (at < 0 || at >= r.count) at = 0;
    if (!strcmp(what, "tell")) { int v = val ? number_of(r, val) : -1; if (v >= 0) r.value = v; return 0; }
    if (!strcmp(what, "set")) { if (at != r.value) { r.value = at; write(i); g_log("%s %s", r.name, r.word[at]); } to = r.word[at]; }
    else if (!strcmp(what, "get")) snprintf(out, sizeof out, "%d", r.value);
    else if (!strcmp(what, "count")) snprintf(out, sizeof out, "%d", r.count);
    else if (!strcmp(what, "order")) snprintf(out, sizeof out, "%d", r.order);
    else if (!strcmp(what, "rank")) snprintf(out, sizeof out, "%d", r.rank);
    else if (!strcmp(what, "title")) to = say(r.title);
    else if (!strcmp(what, "shown")) to = say(r.shown[at]);
    else if (!strcmp(what, "about")) to = say(r.about[at]);
    else return 0;
    lua_pushstring(L, to); return 1;
}

// The page belongs to the menu_options it was made for: after a race the game loads its menus again, and there is a new one
static const char PAGE[] = R"lua(
local VERSION = 1
local page = FO2Settings
if not page or page.menu ~= menu_options then
	local function inside(f, name)
		for i = 1, 60 do
			local n, v = FO2Upvalue(f, i)
			if not n then return end
			if n == name then return v end
		end
	end
	assert(PC and menu_options and menu_options.create and menu_options.init, "other menu scripts than the game's")
	page = { menu = menu_options, version = 0, rows = {}, options = inside(menu_options.create, "options"), focus = inside(menu_options.create, "set_focus") }
	assert(type(page.options) == "table" and type(page.focus) == "function", "other options than the game's")
	local function try(what, self)                                       -- a fault in here must not take the game's options away
		local ok, err = pcall(page[what], self)
		if not ok and page.rows[1] then page.rows[1].ask("log", tostring(err)) end
	end
	local create, init = menu_options.create, menu_options.init
	function menu_options.create(self) try("before", self) create(self) try("create", self) end
	function menu_options.init(self) init(self) try("init", self) end
	FO2Settings = page
end

if page.version < VERSION then
	page.version = VERSION

	-- ask: the function of a plugin. A row that is there already stays one row
	function page.add(ask)
		for name in string.gmatch(ask("rows"), "%S+") do
			local row
			for _, r in ipairs(page.rows) do if r.name == name then row = r end end
			if not row then
				row = { name = name, all = {} }
				table.insert(page.rows, row)
			end
			table.insert(row.all, ask)
			if not row.ask or tonumber(ask("rank", name)) > tonumber(row.ask("rank", name)) then row.ask = ask end
		end
	end
	local function number(row, what) return tonumber(row.ask(what, row.name)) end
	local function text(row, what, n) return L(row.ask(what, row.name, string.format("%d", n or 0))) end
	local function set(row, value)
		local word = row.ask("set", row.name, string.format("%d", value))
		for _, ask in ipairs(row.all) do if ask ~= row.ask then ask("tell", row.name, word) end end
	end

	function page.before(self)
		self:addResource("backdrops3.tga", backdrops3, backdrops3_size)      -- the box for the explanation, as on the game's other option pages
	end

	-- one more page and its picture, behind those of the game
	function page.create(self)
		page.at = nil
		table.sort(page.rows, function(a, b)
			local x, y = number(a, "order"), number(b, "order")
			if x ~= y then return x < y end
			return a.name < b.name
		end)
		local rows = {}
		for i, row in ipairs(page.rows) do
			local shown = {}
			for n = 1, number(row, "count") do shown[n] = text(row, "shown", n - 1) end
			rows[i] = { title = text(row, "title"), type = 2, category = "", setting = "", data = shown, row = row }
		end
		if not rows[1] then return end
		local at = table.getn(self.defaultitems) + 1
		page.at, page.options[at] = at, rows
		self.defaultitems[at] = MENUITEM(L("PROJECT 2026"), function() page.focus(at) end, ICON(self, "icon_game_options"))
		self.items = self.defaultitems
	end

	-- the game has built the rows: they get their values from the plugins instead of from its settings
	function page.init(self)
		if not page.at then return end
		local box = Frame{Position=POS(0,301),Size=SIZE(640,88)}
		box:AttachResource(self:getResource("options_description_bd"))
		local info = StaticText{Position=POS(320,14),Size=SIZE(500,47),Font=fontmedium(),Color=GetPaletteColor(34),Parent=box,Align=FONTF_CENTER,TitleCentering=TITLE_CENTER_Y}
		box:SetAlpha(0)
		info:SetAlpha(0)
		local function fade(to)
			box.handle = AnimateWindowAlpha(box, box:GetAlpha(), to, 0.2, 0.0, box.handle)
			info.handle = AnimateWindowAlpha(info, info:GetAlpha(), to, 0.2, 0.0, info.handle)
		end
		local function explain(row)
			info:SetTitle(text(row, "about", number(row, "get")))
			info:WordWrap()
		end
		for _, item in ipairs(page.options[page.at]) do
			local row, frame, value = item.row, item.frame, item.frame.value
			function value.getValue() return number(row, "get") end
			function value.setValue(_, n) set(row, n) explain(row) end
			local activate, deactivate = frame.activate, frame.deactivate
			function frame.activate(f) activate(f) explain(row) fade(1) end
			function frame.deactivate(f) deactivate(f) fade(0) end
			value:setTitle()
		end
	end
end
)lua";

// After the game's menu scripts, every time. id: letters only, another one for every plugin
static bool page(lua_State* L, const char* id) {
    if (!g_n) return true;
    world_hooks();
    char ours[64], more[128], err[200]; snprintf(ours, sizeof ours, "FO2Row_%s", id); snprintf(more, sizeof more, "FO2Settings.add(%s)", ours);
    lua_register(L, "FO2Upvalue", (lua_CFunction)va(0x5ff0d0));                                                     // the game's Lua: debug.getupvalue
    lua_register(L, ours, ask);
    if (lua_run(L, "@project2026", PAGE, err, sizeof err) && lua_run(L, "@project2026", more, err, sizeof err)) return true;
    g_log("no settings page in the menu (%s); %s still works", err, FILE_NAME); return false;
}
}
