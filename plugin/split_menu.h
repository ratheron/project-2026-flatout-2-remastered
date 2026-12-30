// The menus of fo2_split.asi, in the game's own menu language (Lua). They run after the game's scripts and use
// their pieces: Multiplayer > Local > Split screen, then the settings, the track or the list of the tracks of a cup, and
// the cars, where everybody joins and chooses at the same time.
#pragma once
static const char MENU_SCRIPT[] = R"lua(
assert(menu_multiplayer.create and menu_singleplayer_racetype.init and menu_singleplayer_trackselection.init
	and EnterSingleRaceSelection and EnterPartyModeMenu and backdrops3, "other menu scripts than the game's")

local function get(name) return tonumber(FO2Split("get", name)) end
local function set(name, n) FO2Split("set", name, string.format("%d", n)) end
local function word(name) return L(FO2Split("text", name)) end
local MAX = tonumber(FO2Split("max"))
local function people() return math.max(2, math.min(MAX, get("players"))) end       -- how many play
local cup_works                                    -- false: the game's list of tracks is not the one it is made for, single races only
local function is_cup() return cup_works and get("races") == 1 end                  -- several races, with points

-- The bottom line shows the buttons of whatever was used last: keyboard or controller
local hand, ok_text, back_text, delete_text
local function show_help()
	local ok, back, delete = BUTTON_OK, BUTTON_BACK, BUTTON_EXTRA
	if hand == "xbox" then ok, back, delete = BUTTON_XBOX_A, BUTTON_XBOX_B, BUTTON_XBOX_X elseif hand == "sony" then ok, back, delete = BUTTON_PS2_CROSS, BUTTON_PS2_CIRCLE, BUTTON_PS2_SQUARE end
	if delete_text then GUI:SetHelpButtons(ok, ok_text, back, back_text, delete, delete_text) else GUI:SetHelpButtons(ok, ok_text, back, back_text) end
end
local function help_anew()
	GUI:SetHelpButtons(BUTTON_OK, UI_NO, BUTTON_BACK, UI_YES)      -- the game changes the pictures only together with the words
	show_help()
end
local function help(ok, back, delete)
	ok_text, back_text, delete_text, hand = ok, back, delete, FO2Split("hand")
	show_help()
end
local function follow_hand()
	local now = FO2Split("hand")
	if now ~= hand then
		hand = now
		help_anew()
	end
end

-- Multiplayer: Local, LAN, Online
local create = menu_multiplayer.create
function menu_multiplayer.create(self)
	create(self)
	local rest = {}
	for i = 1, table.getn(self.items) do rest[self.items[i][1]] = self.items[i] end
	self.items = {
		MENUITEM(word("local"), entermenu("menu_local"), ICON(self, "icon_split_screen")),
		rest[ICON_MULTIPLAYER_LAN],
		rest[ICON_MULTIPLAYER_PC],
	}
end

menu_local = CreateMenuFromTemplate("template_basic")
menu_local.options.title = word("local")
menu_local.back = entermenu("menu_multiplayer")

local fields                   -- who plays: { dev, car, skin, row, step }
local level, race_type         -- the track chosen last
local picks = {}               -- the tracks of the coming race or cup: { level, laps }
local open_cup, choose_split_track

function menu_local.create(self)
	self.parent:create(self)
	GameFlow.ClearRace()
	self:loadResources()
	self.items = {
		MENUITEM(TRANSLATOR(ICON_MULTIPLAYER_SPLITSCREEN), function() fields = {} FO2Split("pads") EnterMenu("menu_split_settings") end, ICON(self, "icon_split_screen")),
		MENUITEM(TRANSLATOR(ICON_MAIN_PARTYMODE), function() EnterPartyModeMenu(false, nil, entermenu("menu_local")) end, ICON(self, "icon_party_mode")),
	}
end

function menu_local.init(self)
	self.parent:init(self)
	GUI:SetBackgroundVideo("data/video/bg_main_wide")
end

-- ---- cars ----------------------------------------------------------------------------
-- 1 derby, 2 race, 4 street, 8 the bonus cars
local CLASS = { MULTIPLAYER_CARTYPE_DERBY, MULTIPLAYER_CARTYPE_RACING, MULTIPLAYER_CARTYPE_STREET, TITLE_BONUS }
local CLASS_NAME = { TITLE_DERBYCLASS, TITLE_RACINGCLASS, TITLE_STREETCLASS, TITLE_BONUS }
local ALL = 15

local function bit(mask, n)                        -- is class n in the mask?
	return math.mod(math.floor(mask / 2 ^ (n - 1)), 2) == 1
end
local function class_of(car)
	local c = Garage:GetCarClass(car)
	if c < 1 or c > 4 then c = 4 end
	return c
end
local function allowed_cars()
	local mask, list = get("cars"), {}
	for class = 1, 4 do
		if bit(mask, class) then
			for car = 0, db.FlatOut2.Cars:GetPropertyArraySize("Car") - 1 do
				if not IsStuntCar(car) and class_of(car) == class then table.insert(list, car) end
			end
		end
	end
	return list
end

-- ---- the settings ----------------------------------------------------------------------
menu_split_settings = CreateMenuFromTemplate("template_basic")
menu_split_settings.options.title = TRANSLATOR(TITLE_MULTIPLAYER_GAMEOPTIONS)

local RACE, ARENA, DERBY = 0, 1, 2
local own_choice                                   -- the classes are chosen one by one

local ROWS = {
	{ name = "event", title = MULTIPLAYER_GAMETYPE, last = 2,
		text = { MULTIPLAYER_GAMETYPE_RACE, RACETRACKTYPE_ARENA, MULTIPLAYER_GAMETYPE_DERBY },
		info = { SINGLERACE_DESCRIPTION, SINGLEEVENT_DESCRIPTION, SINGLEDERBY_DESCRIPTION } },
	{ name = "races", title = MULTIPLAYER_SESSIONTYPE, last = function() return cup_works and 1 or 0 end,
		text = { MULTIPLAYER_SESSIONTYPE_SINGLERACE, MULTIPLAYER_SESSIONTYPE_TOURNAMENT },
		info = { MULTIPLAYER_SESSIONTYPE_SINGLERACE_DESCRIPTION, MULTIPLAYER_SESSIONTYPE_TOURNAMENT_DESCRIPTION } },
	{ name = "cars", title = MULTIPLAYER_CARTYPE, last = 4,
		text = { MULTIPLAYER_CARTYPE_ANY, MULTIPLAYER_CARTYPE_DERBY, MULTIPLAYER_CARTYPE_RACING, MULTIPLAYER_CARTYPE_STREET, MULTIPLAYER_UPGRADES_CHOICE },
		info = { MULTIPLAYER_CARTYPE_ANY_DESCRIPTION, MULTIPLAYER_CARTYPE_DERBY_DESCRIPTION, MULTIPLAYER_CARTYPE_RACING_DESCRIPTION, MULTIPLAYER_CARTYPE_STREET_DESCRIPTION, false },
		get = function()
			local mask = get("cars")
			if own_choice then return 4 end
			if mask == ALL then return 0 end
			for i = 1, 3 do if mask == 2 ^ (i - 1) then return i end end
			own_choice = true
			return 4
		end,
		set = function(n)
			own_choice = n == 4
			if n == 0 then set("cars", ALL) elseif n < 4 then set("cars", 2 ^ (n - 1)) end
		end },
	{ name = "upgrades", title = MULTIPLAYER_UPGRADES, last = 2, text = { L"0%", L"50%", L"100%" },
		info = { MULTIPLAYER_UPGRADES_0_DESCRIPTION, MULTIPLAYER_UPGRADES_50_DESCRIPTION, MULTIPLAYER_UPGRADES_100_DESCRIPTION } },
	{ name = "nitro", title = MULTIPLAYER_NITRO, last = 3, text = { L"0x", L"0.5x", L"1x", L"2x" },
		info = { MULTIPLAYER_NITRO_0_DESCRIPTION, MULTIPLAYER_NITRO_50_DESCRIPTION, MULTIPLAYER_NITRO_100_DESCRIPTION, MULTIPLAYER_NITRO_200_DESCRIPTION } },
	{ name = "damage", title = MULTIPLAYER_RACEDAMAGELEVEL, last = 4, text = { L"0x", L"0.5x", L"1x", L"1.5x", L"2x" },
		info = { MULTIPLAYER_RACEDAMAGELEVEL_0_DESCRIPTION, MULTIPLAYER_RACEDAMAGELEVEL_50_DESCRIPTION, MULTIPLAYER_RACEDAMAGELEVEL_100_DESCRIPTION, MULTIPLAYER_RACEDAMAGELEVEL_150_DESCRIPTION, MULTIPLAYER_RACEDAMAGELEVEL_200_DESCRIPTION } },
	{ name = "players", title = MULTIPLAYER_PLAYERS, first = 2, last = MAX, number = true, info = word("about players") },
	{ name = "drivers", title = word("drivers"), last = function() return 8 - people() end, number = true, info = word("about drivers") },
	{ name = "level", title = word("level"), last = 2, text = { word("easy"), word("normal"), word("hard") }, info = word("about level") },
	{ name = "catch-up", title = word("catch-up"), last = 1, text = { word("off"), word("on") }, info = { word("catch-up off"), word("catch-up on") } },
}
-- With "selectable": one line per class
local CLASS_ROWS = {}
for i = 1, 4 do
	CLASS_ROWS[i] = { title = CLASS[i], last = 1, indent = true, text = { UI_NO, UI_YES },
		get = function() if bit(get("cars"), i) then return 1 end return 0 end,
		set = function(on)
			local mask = get("cars") + (on == 1 and 1 or -1) * 2 ^ (i - 1)
			if mask > 0 then set("cars", mask) else playmenusound_error() end       -- one class has to stay
		end }
end
local MAX_ROWS = table.getn(ROWS) + 4
local function kind_of_race() return ROWS[1].text[get("event") + 1] end
local function event_word(more)                    -- "RACE 2 / 4"
	return WStringConcat(GetPhrase(kind_of_race()), L(" " .. more))
end

local function shown_rows()
	local list = {}
	for _, row in ipairs(ROWS) do
		table.insert(list, row)
		if row.name == "cars" and row.get() == 4 then for i = 1, 4 do table.insert(list, CLASS_ROWS[i]) end end
	end
	return list
end
local function last_of(row)
	return type(row.last) == "function" and row.last() or row.last
end
-- What was asked for stays in the settings: six drivers are six again when fewer people play
local function value_of(row)
	if row.get then return row.get() end
	return math.max(row.first or 0, math.min(get(row.name), last_of(row)))
end

local at_row = 1
local function show_rows(menu)
	local rows = shown_rows()
	local n = table.getn(rows)
	if at_row > n then at_row = n end
	local cap = GetResourceSize(menu:getResource("options_1_slice_l_ang"))
	local arrow = GetResourceSize(menu:getResource("selection_arrow_r"))
	local step = math.min(20, 224 / n)
	local top, high = 186 - n * step / 2, math.min(18, step)
	cap = SIZE(cap[1], high)
	for i = 1, MAX_ROWS do
		local row, w = rows[i], "row" .. i
		local y = top + (i - 1) * step
		local x = 320 - 6 * (n / 2 - i + 1)                -- slanted like the game's own options
		for _, part in ipairs({ "_title_bg", "_title_cap", "_value_cap", "_value_bg", "_title", "_value" }) do
			if row then W(w .. part):ShowWindow() else W(w .. part):HideWindow() end
		end
		if row then
			local v = value_of(row)
			W(w .. "_title_bg"):SetPosition(0, y) W(w .. "_title_bg"):SetSize(x - cap[1] + 4, high)
			W(w .. "_title_cap"):SetPosition(x - cap[1] + 4, y)
			W(w .. "_value_cap"):SetPosition(x + 2, y)
			W(w .. "_value_bg"):SetPosition(x + 2 + cap[1], y) W(w .. "_value_bg"):SetSize(640 - x - 2 - cap[1], high)
			W(w .. "_title_cap"):SetSize(cap[1], high) W(w .. "_value_cap"):SetSize(cap[1], high)
			W(w .. "_title"):SetPosition(x - 15 - (row.indent and 14 or 0), y - 1)
			W(w .. "_title"):SetColor(GetPaletteColor(row.indent and 34 or 33), false)
			W(w .. "_title"):SetTitle(row.title)
			W(w .. "_value"):SetPosition(x + 20 + arrow[1], y - 1)
			W(w .. "_value"):SetTitle(row.number and L(string.format("%d", v)) or row.text[v + 1])
			if i == at_row then
				local width = wm.GetTextExtents(W(w .. "_value"):GetTitle(), fontmedium())
				W("mark"):SetPosition(0, y)
				W("less"):SetPosition(x + 15, y + 2)
				W("more"):SetPosition(x + 25 + arrow[1] + width, y + 2)
				local info = row.info
				if type(info) == "table" then info = info[v + 1] end
				W("info"):SetTitle(info or L"") W("info"):WordWrap()
			end
		end
	end
end

function menu_split_settings.create(self)
	self.parent:create(self)
	self:addResource("backdrops3.tga", backdrops3, backdrops3_size)
	self:loadResources()
	self.items = {}
end

function menu_split_settings.init(self)
	self.parent:init(self)
	GUI:SetBackground("data/menu/career_race_rewards_background.tga")
	local cap = GetResourceSize(self:getResource("options_1_slice_l_ang"))
	local arrow = GetResourceSize(self:getResource("selection_arrow_r"))
	for i = 1, MAX_ROWS do
		local w = "row" .. i
		Frame{Name=w.."_title_bg",Position=POS(0,0),Size=SIZE(100,18),Layer=2}:AttachResource(self:getResource("multiplayer_str_18"))
		Frame{Name=w.."_title_cap",Position=POS(0,0),Size=cap,Layer=2}:AttachResource(self:getResource("options_1_slice_l_ang"))
		Frame{Name=w.."_value_cap",Position=POS(0,0),Size=cap,Layer=2}:AttachResource(self:getResource("options_1_slice_r_ang"))
		Frame{Name=w.."_value_bg",Position=POS(0,0),Size=SIZE(100,18),Layer=2}:AttachResource(self:getResource("multiplayer_str_18"))
		StaticText{Name=w.."_title",Position=POS(0,0),Font=fontmedium(),Color=GetPaletteColor(33),Align=FONTF_RIGHT,Layer=4}
		StaticText{Name=w.."_value",Position=POS(0,0),Font=fontmedium(),Color=GetPaletteColor(34),Layer=4}
	end
	Frame{Name="mark",Position=POS(0,0),Size=SIZE(640,18),Layer=3}:AttachResource(self:getResource("white_transparent"))
	W("mark"):SetAlpha(0.15)
	Frame{Name="less",Position=POS(0,0),Size=arrow,Layer=4}:AttachResource(self:getResource("selection_arrow_r"))
	Frame{Name="more",Position=POS(0,0),Size=arrow,Layer=4}:AttachResource(self:getResource("selection_arrow_l"))
	local box = Frame{Position=POS(0,301),Size=SIZE(640,88)}
	box:AttachResource(self:getResource("options_description_bd"))
	StaticText{Name="info",Position=POS(320,14),Size=SIZE(500,47),Font=fontmedium(),Color=GetPaletteColor(34),Parent=box,Align=FONTF_CENTER,TitleCentering=TITLE_CENTER_Y}

	show_rows(self)
	local input = InputHandler{Name="input"}
	input.onKeyPressed = function(_, character, key, scancode)
		local rows = shown_rows()
		local n, row = table.getn(rows), rows[at_row]
		if key == KeyCodes.BUTTON_UP then
			at_row = at_row > 1 and at_row - 1 or n
			playmenusound_move()
		elseif key == KeyCodes.BUTTON_DOWN then
			at_row = at_row < n and at_row + 1 or 1
			playmenusound_move()
		elseif key == KeyCodes.BUTTON_LEFT or key == KeyCodes.BUTTON_RIGHT then
			local v = value_of(row) + (key == KeyCodes.BUTTON_LEFT and -1 or 1)
			local first, last = row.first or 0, last_of(row)
			if v < first then v = last elseif v > last then v = first end
			if row.set then row.set(v) else set(row.name, v) end
			playmenusound_move()
		elseif key == KeyCodes.BUTTON_START then
			FO2Split("save")
			playmenusound_action()
			if is_cup() then open_cup() else choose_split_track() end
			return
		elseif key == KeyCodes.BUTTON_SELECT then
			FO2Split("save")
			playmenusound_back()
			EnterMenu("menu_local")
			return
		else
			return
		end
		show_rows(self)
	end
	help(UI_CONTINUE, UI_BACK)
	input:SetFocus()
end
function menu_split_settings.update(self, time)
	self.parent:update(self, time)
	follow_hand()
end

-- ---- the track --------------------------------------------------------------------------
-- The game's own screens. Up and down set the laps there, for this choice only: every track comes with its own number.
local mine                                         -- these screens were opened from here
local enter_selection = EnterSingleRaceSelection
function EnterSingleRaceSelection(back, type, ok)
	mine = false
	enter_selection(back, type, ok)
end

local here                                         -- the kind of track the game's screen shows
local laps                                         -- of the track that is shown
local chosen, given_up                             -- what follows the choice of a track, and what follows "back"
local laps_before                                  -- back at a choice made before: { track, its laps }
local place                                        -- in a cup: which of its races this one is for, "2 / 4"
local function track_chosen(selection)
	level, race_type = selection.Level, selection.RaceType
	chosen(level, laps)
end
local function pick_track(ok, back, again)         -- again: at the track that was chosen last
	local event = get("event")
	mine, chosen, given_up = true, ok, back
	if event == ARENA then
		enter_selection(back, TRACKTYPE_EVENT, track_chosen)
	elseif event == DERBY then
		enter_selection(back, TRACKTYPE_DERBY, track_chosen)
	elseif again and race_type then
		here = race_type
		enter_selection(function() pick_track(ok, back) end, race_type, track_chosen)
	else
		enter_selection(nil, nil, track_chosen)
	end
end
function choose_split_track(again)                 -- for a single race
	if not again then laps_before = nil end
	place = nil
	pick_track(function(track, laps)
		picks = { { track, laps } }
		EnterMenu("menu_split_cars")
	end, entermenu("menu_split_settings"), again)
end
local function back_to_tracks()                    -- from the cars
	if is_cup() then return open_cup() end
	laps_before = picks[1]
	choose_split_track(true)
end

for _, screen in ipairs({ menu_singleplayer_racetype, menu_singleplayer_trackselection }) do
	local update = screen.update
	screen.update = function(self, time)
		if screen.parent.update == update then self.parent:update(self, time) else update(self, time) end
		if mine then follow_hand() end
	end
end
local function show_number()
	if place then StaticText{Name="split_number",Title=event_word(place),Position=POS(620,51),Font=fontlarge(),Color=GetPaletteColor(33),Align=FONTF_RIGHT,Layer=6} end
end
-- With more than one controller somebody else's OK often comes right behind the first one: it would take the track that happens to be marked.
local function not_at_once(bar)
	local opened, choose = tonumber(FO2Split("clock")), bar.onChildAction
	bar.onChildAction = function(self, id)
		if math.abs(tonumber(FO2Split("clock")) - opened) > 600 then choose(self, id) end
	end
end
local init_types = menu_singleplayer_racetype.init
function menu_singleplayer_racetype.init(self)
	init_types(self)
	if not mine then return end
	local bar = W("races")
	not_at_once(bar)
	function bar.onBack(self)
		playmenusound_back()
		given_up()
	end
	show_number()
	local change = bar.onButtonChange
	bar.onButtonChange = function(self, id)
		here = id
		change(self, id)
	end
	help(UI_SELECT, UI_BACK)
	here = 1
	if race_type and race_type <= 6 then
		bar:SetSelectedButton(race_type - 1, FALSE)
		bar:onButtonChange(race_type)
	end
end

-- A single race has 4 laps on every track (Levels), also on the long ones. These are the other numbers of the game's own
-- career races (classes.bed), for each track the one it has most often there, 3 if two are equally often: laps = tracks.
local LAPS = {}
for n, tracks in pairs({ [3] = "4 5 6 10 12 13 14 15 16 17 22 23 29 30 31 33 40 41 42 44 60 65 66 67", [5] = "62" }) do
	for track in string.gfind(tracks, "%d+") do LAPS[tonumber(track)] = n end
end
local function laps_of(track)
	local all = get("laps")                         -- fo2_split.txt can have one number for all
	if all > 0 then return all end
	return LAPS[track] or Levels[track].Laps or 4
end
local function tracks_here()
	local kind = get("event")
	return GetTracksByType(kind == ARENA and TRACKTYPE_EVENT or kind == DERBY and TRACKTYPE_DERBY or here)
end
local init_tracks = menu_singleplayer_trackselection.init
function menu_singleplayer_trackselection.init(self)
	init_tracks(self)
	if not mine then return end
	local bar = W("race_bar")
	not_at_once(bar)
	local kind = get("event")
	local list, now = tracks_here(), 1
	laps = laps_of(list[1].level_id)
	local function show_laps()
		if kind == DERBY then return end
		local text = W("lapcount")
		text:SetTitle(L(string.format("%d", laps)))
		local x, y = text:GetPosition()
		W("laps_name"):SetPosition(x + 32, y)
	end
	local change = bar.onButtonChange
	bar.onButtonChange = function(self, id)
		change(self, id)
		if self.pressed or self.backpressed then return end
		if id ~= now then
			now = id
			laps = laps_of(list[now].level_id)
		end
		show_laps()
	end
	local function move(by)
		return function(self)
			if self.pressed or self.backpressed or kind == DERBY then return end
			laps = laps + by
			if laps < 1 then laps = 10 elseif laps > 10 then laps = 1 end
			playmenusound_move()
			show_laps()
		end
	end
	bar.onMoveUp, bar.onMoveDown = move(1), move(-1)
	show_number()
	bar.onButtonX = function() end                 -- the highscores belong to the player's own single races
	help(UI_SELECT, UI_BACK)
	local parent = W("info_windows")
	StaticText{Name="laps_name",Title=MULTIPLAYER_LAPS,Position=POS(0,0),Font=fontsmall(),Color=GetPaletteColor(33),Parent=parent}
	local x, y = W("lapcount"):GetPosition()
	local up = GetResourceSize(self:getResource("scroll_arrow_up"))
	Frame{Name="laps_more",Position=POS(x+18,y+2),Size=up,Parent=parent}:AttachResource(self:getResource("scroll_arrow_up"))
	Frame{Name="laps_less",Position=POS(x+18,y+9),Size=up,Parent=parent}:AttachResource(self:getResource("scroll_arrow_down"))
	if kind == DERBY then
		for _, name in ipairs({ "laps_name", "laps_more", "laps_less" }) do W(name):HideWindow() end
	end
	-- the same track as last time
	for i, track in ipairs(list) do
		if track.level_id == level then
			now = i
			laps = laps_before and laps_before[1] == level and laps_before[2] or laps_of(level)
			bar:SetSelectedButton(i - 1, FALSE)
			bar:onButtonChange(i)
		end
	end
	show_laps()
end

-- ---- a cup ------------------------------------------------------------------------------
-- Its tracks are put together on the page the network games have for that (multiplayerbuildtournament.bed): a list of up to twelve, each can be
-- changed or deleted. The choice of a track is the one from above. The pictures on the page come from map_pictures.h.
local cup, presets = menu_multiplayer_buildtournament, menu_multiplayer_tournament_presets
local types = ReplicatedSession
local cup_open                                     -- the page is open from here, not for a network game or the party mode
local tracks_of = {}                               -- the list for each kind of race, as the page has it

cup_works = cup and cup.init and cup.update and presets and presets.init and presets.update and types and types.GAMETYPE_RACE and types.GAMETYPE_STUNT
	and types.GAMETYPE_DERBY_WRECKING and EnterMultiplayerRaceSelection and EnterMultiplayerRaceEdit and true or false
if not cup_works then FO2Split("log", "no cups: another page for the list of tracks than the game's") end
function FO2SplitCup() return cup_open end         -- for the pictures

local function entry(track, laps)
	local derby = get("event") == DERBY                -- no laps there; the page shows none for stunts
	return { trackid = track, lapsOrTimeLimit = derby and 0 or laps, rules = derby and types.GAMETYPE_STUNT or types.GAMETYPE_RACE, split = true }
end
local function own_entries()                       -- the lists the game has ready come with other laps
	for i, event in ipairs(Events) do
		if not event.split then Events[i] = entry(event.trackid, laps_of(event.trackid)) end
	end
end
local function cup_done(events)
	tracks_of[get("event")], picks = events, {}
	local said = ""
	for i, event in ipairs(events) do
		picks[i] = { event.trackid, event.lapsOrTimeLimit }
		said = said .. string.format("%d %d ", event.trackid, event.lapsOrTimeLimit)
	end
	FO2Split("cup", said)                             -- the menus are built anew after the race
	level = picks[1][1]
	race_type = Levels[level].TrackType
	EnterMenu("menu_split_cars")
end
local function cup_left()
	tracks_of[get("event")] = Events
	EnterMenu("menu_split_settings")
end
function open_cup()
	local kind = get("event")
	tracks_of[kind] = tracks_of[kind] or {}
	Events = tracks_of[kind]
	cup.okaction, cup.backaction = cup_done, cup_left
	cup.type = kind == RACE and types.GAMETYPE_RACE or kind == DERBY and types.GAMETYPE_DERBY_WRECKING      -- which lists it has ready; none for arenas
	cup.partymode, cup.edit, cup.numplayers = false, false, people()
	EnterMenu("menu_multiplayer_buildtournament")
end
for track, laps in string.gfind(FO2Split("cup"), "(%d+) (%d+)") do
	local kind = get("event")
	tracks_of[kind] = tracks_of[kind] or {}
	if cup_works then table.insert(tracks_of[kind], entry(tonumber(track), tonumber(laps))) end
end

if cup_works then
	local settings_create = menu_split_settings.create
	function menu_split_settings.create(self)          -- every way out of the cup leads past here
		cup_open = false
		settings_create(self)
	end
	local add, change = EnterMultiplayerRaceSelection, EnterMultiplayerRaceEdit
	function EnterMultiplayerRaceSelection(type, ok, back, players)
		if not cup_open then return add(type, ok, back, players) end
		place, laps_before = string.format("%d", table.getn(Events) + 1), nil
		pick_track(function(track, laps) ok(entry(track, laps)) end, back)
	end
	function EnterMultiplayerRaceEdit(type, event, ok, back, players)
		if not cup_open then return change(type, event, ok, back, players) end
		place, laps_before = string.format("%d / %d", event.num, table.getn(Events)), { event.trackid, event.lapsOrTimeLimit }
		level, race_type = event.trackid, Levels[event.trackid].TrackType
		pick_track(function(track, laps)
			local new = entry(track, laps)
			new.num = event.num
			ok(new)
		end, function() back(event) end, true)
	end

	local editing                                      -- a track of the list is marked
	local function look()
		local seen = W("info_window"):IsVisible()
		seen = seen and seen ~= 0 or false
		if seen ~= editing then                            -- the game has just set the keys of the bottom line
			editing = seen
			help(UI_SELECT, UI_BACK, editing and UI_DELETE)
			if hand ~= "keys" then help_anew() end
		end
		if editing then W("game_mode"):SetTitle(kind_of_race()) end
	end
	local function show_laps(self, x)                  -- the number on each picture: on a wide screen the game puts it beside the picture, where nobody sees it
		local wide = GetResourceSize(self:getResource("track_images_forest1"))[1]
		for i = 1, 12 do W("event_info_" .. i):SetPosition(math.min(x, wide - 71 + x), 18) end
	end
	local cup_init, cup_update = cup.init, cup.update
	function cup.init(self)
		cup_open = cup.okaction == cup_done
		if not cup_open then return cup_init(self) end
		own_entries()
		cup_init(self)
		show_laps(self, 66)
		W("menubar_gamespy_logo"):HideWindow()
		editing = nil
		look()
	end
	function cup.update(self, time)
		cup_update(self, time)
		if not cup_open then return end
		local delete = FO2Split("delete") == "1"
		if GUI:IsMenuAnimating() then return end
		local keys = W("edit_handler")
		if delete and editing then keys.onKeyPressed(keys, 0, KeyCodes.BUTTON_X, 0) end      -- a controller; the key does it by itself
		look()
		follow_hand()
	end

	local presets_init, presets_update = presets.init, presets.update
	function presets.init(self)
		presets_init(self)
		if not cup_open then return end
		show_laps(self, 60)
		W("menubar_gamespy_logo"):HideWindow()
		local function show()
			own_entries()
			for i, event in ipairs(Events) do
				W("event_info_" .. i):SetTitle(L(event.lapsOrTimeLimit > 0 and string.format("%d", event.lapsOrTimeLimit) or ""))
			end
		end
		local bar = W("presets")
		local shown = bar.onButtonChange
		bar.onButtonChange = function(self, id)
			shown(self, id)
			show()
		end
		show()
		help(UI_SELECT, UI_BACK)
		if hand ~= "keys" then help_anew() end
	end
	function presets.update(self, time)
		presets_update(self, time)
		if cup_open then follow_hand() end
	end
end

-- ---- joining and choosing cars, all at once -------------------------------------------------
menu_split_cars = CreateMenuFromTemplate("template_basic")
menu_split_cars.options.title = TRANSLATOR(TITLE_SELECTCAR)

-- One field per player, where that player's view will be in the race. Two have the whole width, each their half.
-- In it: the picture, the bars, and the lines CAR and PAINT, which work like the settings screen.
local HIGH = 151
local NARROW = { wide = 314, icon = { 5, 19, 128, 95 }, class = { 308, 20, true }, stats = { 156, 21, 15 }, label = 88, bar = 56,
	rows = { 0, 115, 314 }, value = 80, ready = { 306, 122 }, join = 58 }
local BIG = { wide = 634, icon = { 8, 20, 172, 128 }, class = { 204, 24 }, stats = { 420, 15, 21 }, label = 110, bar = 88,
	rows = { 196, 50, 224 }, value = 276, ready = { 204, 102 }, join = 54 }
local LAYOUT = {
	[2] = { { 3, 74, BIG }, { 3, 228, BIG } },
	[3] = { { 3, 74, NARROW }, { 323, 74, NARROW }, { 163, 228, NARROW } },
	[4] = { { 3, 74, NARROW }, { 323, 74, NARROW }, { 3, 228, NARROW }, { 323, 228, NARROW } },
}
local N, G = 2, NARROW                             -- how many play, what a field looks like
local BARS = {
	{ "topspeed", TITLE_GARAGE_CARSTAT_TOPSPEED }, { "acceleration", TITLE_GARAGE_CARSTAT_ACCELERATION },
	{ "handling", TITLE_GARAGE_CARSTAT_STEERING }, { "strength", TITLE_GARAGE_CARSTAT_DURABILITY }, { "weight", TITLE_GARAGE_CARSTAT_WEIGHT },
}
local PAINTS = 5                                   -- every car has as many
local cars, leaving, count                         -- the cars to choose from; on the way out; milliseconds to the start

local KEYS = { { "a", "xbox_a" }, { "cross", "ps2_cross" }, { "enter", "enter_btn" }, { "half", "delete_btn" } }
local function field_of(dev)
	for i = 1, N do if fields[i] and fields[i].dev == dev then return i end end
end

local function show(name, on)
	if on then W(name):ShowWindow() else W(name):HideWindow() end
end
-- One picture per car and paint, in the archive that comes with the plugin. Only the ones on the screen are loaded.
local shown = {}
local function picture_file(name) return "data/menu/split/" .. name .. ".tga" end
local function show_picture(i, name)
	local old = shown[i]
	if name == old then return end
	local pic = wm.GetResource(name)
	if not pic then
		pic = wm.NewResource(BITMAP, name, picture_file(name))
		wm.LoadResources()
		FO2Split("load")
	end
	W("f" .. i .. "_icon"):AttachResource(pic)
	shown[i] = name
	for n = 1, N do if shown[n] == old then return end end
	if old then
		wm.DeleteResource(wm.GetResource(old))
		FO2Split("free", picture_file(old))
	end
end

local ROWS_IN_FIELD, HIGH_ROW = { "car", "paint" }, 17
local function show_field(menu, i)
	local f, p = fields[i], "f" .. i
	local ready = f and f.step == "ready"
	for _, part in ipairs({ "_icon", "_class", "_device" }) do show(p .. part, f) end
	for n = 1, 5 do show(p .. "_stat" .. n, f) end
	for _, row in ipairs(ROWS_IN_FIELD) do show(p .. "_" .. row .. "_back", f) show(p .. "_" .. row .. "_title", f) show(p .. "_" .. row, f) end
	show(p .. "_join", not f)
	show(p .. "_ready", ready)
	show(p .. "_mark", f and not ready) show(p .. "_less", f and not ready) show(p .. "_more", f and not ready)
	W(p .. "_back"):SetAlpha(f and 1 or 0.6)
	if not f then return end
	local car = db.FlatOut2.Cars:GetProperty("Car", cars[f.car])
	show_picture(i, string.format("car_%d_%d", GetCarDataIndex(cars[f.car]), f.skin))
	W(p .. "_class"):SetTitle(CLASS_NAME[class_of(cars[f.car])])
	W(p .. "_device"):SetTitle(L(FO2Split("device", string.format("%d", f.dev))))
	W(p .. "_car"):SetTitle(L(string.upper(car.Name)))
	W(p .. "_paint"):SetTitle(L(string.format("%d / %d", f.skin, PAINTS)))
	local y = G.rows[2] + (f.row - 1) * (HIGH_ROW + 1)
	W(p .. "_mark"):SetPosition(G.rows[1], y)
	local width = wm.GetTextExtents(W(p .. "_" .. ROWS_IN_FIELD[f.row]):GetTitle(), fontmedium())
	W(p .. "_less"):SetPosition(G.value - 12, y + 2) W(p .. "_more"):SetPosition(G.value + width + 5, y + 2)
	local good = Garage:GetCarPerformanceLevel(cars[f.car], 0)
	for n, bar in ipairs(BARS) do W(p .. "_bar" .. n):SetValue(good[bar[1]] * 100) end
end

-- which buttons do what, for the devices that are there
local function show_hint()
	local text = ""
	if tonumber(FO2Split("pad count")) > 0 then text = FO2Split("text", "controller") .. ": " .. string.format(FO2Split("text", "pad keys"), FO2Split("shoulders")) .. "      " end
	text = text .. FO2Split("text", "keyboard") .. ": " .. FO2Split("text", "arrow keys")
	if field_of(1) then text = text .. "      " .. FO2Split("device", "1") .. ": " .. FO2Split("half ways") end
	W("hint"):SetTitle(L(text))
end

-- what can still join, in the fields that are empty: controller, Enter, the key of the second half of the keyboard
local function show_keys(menu)
	show_hint()
	local pads, free, sony = tonumber(FO2Split("pad count")), {}, FO2Split("hand") == "sony"
	local waiting = pads
	for i = 1, N do if fields[i] and fields[i].dev >= 2 then waiting = waiting - 1 end end
	if waiting > 0 then free[sony and "cross" or "a"] = true end
	free.enter, free.half = not field_of(0), not field_of(1)
	for i = 1, N do
		local p, wide = "f" .. i .. "_key_", -8
		for _, key in ipairs(KEYS) do if free[key[1]] then wide = wide + W(p .. key[1]):GetSize() + 8 end end
		local x = (G.wide - wide) / 2
		for _, key in ipairs(KEYS) do
			local on = not fields[i] and free[key[1]]
			show(p .. key[1], on)
			if on then
				W(p .. key[1]):SetPosition(x, G.join + 26)
				x = x + W(p .. key[1]):GetSize() + 8
			end
		end
	end
end

local function ready_count()
	local all, ready = 0, 0
	for i = 1, N do
		if fields[i] then
			all = all + 1
			if fields[i].step == "ready" then ready = ready + 1 end
		end
	end
	return all, ready
end

-- who: { dev, id (the car), skin } for player 1, 2 ...
local function start_race(who, track, laps)
	GameFlow.ClearRace()
	-- As the lobby does it. A career cup that is not over is in memory since the profile was loaded, and the race would get
	-- track and laps of the last race of that cup instead of these. The career menu takes it from the profile again.
	CupManager:Clear()
	-- the menus are built anew after the race
	local order, keep = "", string.format("%d %d", level, race_type or 0)
	for n, f in ipairs(who) do
		local p = db.GameFlow[string.format("PlayerInfo[%d]", n - 1)]
		p.Name = L(string.format("PLAYER%d", n))
		p.Car = f.id
		p.CarSkin = f.skin
		p.CarUpgrades = get("upgrades") + 1
		p.Controller = 1
		p.Type = PLAYERTYPE_LOCAL
		p.CharType = 0
		order = order .. string.format("%d ", f.dev)
		keep = keep .. string.format("|%d %d %d %d", n, f.dev, f.id, f.skin)
	end
	local race = db.GameFlow.PreRace
	race.Mode = GM_SPLITSCREEN
	race.Level = track
	if get("event") ~= DERBY then race.Laps = laps end
	race.NitroMultiplier = ({ 0, 0.5, 1, 2 })[get("nitro") + 1]
	race.DamageMultiplier = ({ 0, 0.5, 1, 1.5, 2 })[get("damage") + 1]
	FO2Split("keep", keep)
	FO2Split("on", order)
	Event:PostEvent(event(EVENT_RACE_BEGIN))
end

-- A cup of more than one race: which one it is at, its tracks, their laps, the points of player 1, 2 ... and then the computer drivers
local POINTS = { 10, 8, 6, 5, 4, 3, 2, 1 }
local series
local function keep_series()
	FO2Split("series", series and string.format("%d|%s|%s|%s", series.now, table.concat(series.tracks, " "), table.concat(series.laps, " "), table.concat(series.points, " ")) or "")
end
local function kept_series()
	local _, _, now, tracks, laps, points = string.find(FO2Split("series"), "^(%d+)|([%d ]+)|([%d ]+)|([%d ]+)$")
	if not now then return end
	local s = { now = tonumber(now), tracks = {}, laps = {}, points = {}, place = {} }
	for n in string.gfind(tracks, "%d+") do table.insert(s.tracks, tonumber(n)) end
	for n in string.gfind(laps, "%d+") do table.insert(s.laps, tonumber(n)) end
	for n in string.gfind(points, "%d+") do table.insert(s.points, tonumber(n)) end
	return s
end

local function begin_race()
	series = nil
	if table.getn(picks) > 1 then
		series = { now = 1, tracks = {}, laps = {}, points = {} }
		for i, pick in ipairs(picks) do series.tracks[i], series.laps[i] = pick[1], pick[2] end
		for i = 1, 8 do series.points[i] = 0 end
	end
	keep_series()
	local who = {}
	for i = 1, N do who[i] = { dev = fields[i].dev, id = cars[fields[i].car], skin = fields[i].skin } end
	start_race(who, picks[1][1], picks[1][2])
end

local function first_car(i)                       -- not the same one for everybody
	local n = table.getn(cars)
	return math.mod((i - 1) * math.max(1, math.floor(n / 4)), n) + 1
end

local function pressed(menu, dev, key)
	local i = field_of(dev)
	local f = i and fields[i]
	if not f then
		if key == "back" then
			leaving = true
			playmenusound_back()
			back_to_tracks()
		elseif key == "ok" then
			for free = 1, N do
				if not fields[free] then
					fields[free] = { dev = dev, car = first_car(free), skin = 1, row = 1, step = "car" }
					count = nil
					playmenusound_action()
					show_field(menu, free)
					show_keys(menu)
					return
				end
			end
			playmenusound_error()
		end
		return
	end
	local by = (key == "left" or key == "lb") and -1 or (key == "right" or key == "rb") and 1
	local turn = key == "up" or key == "down"
	if f.step == "ready" and (by or turn) then return end
	if turn then
		f.row = 3 - f.row
		playmenusound_move()
	elseif by then
		if f.row == 1 and (key == "left" or key == "right") then
			f.car = math.mod(f.car - 1 + by + table.getn(cars), table.getn(cars)) + 1
			f.skin = 1
		else
			f.skin = math.mod(f.skin - 1 + by + PAINTS, PAINTS) + 1
		end
		playmenusound_move()
	elseif key == "ok" then
		if f.step == "ready" then return end
		f.step = "ready"
		playmenusound_action()
	elseif key == "back" then
		if f.step == "ready" then f.step = "car" else fields[i] = nil end
		playmenusound_back()
	else
		return
	end
	count = nil
	show_field(menu, i)
	if not fields[i] then show_keys(menu) end
end

function menu_split_cars.create(self)
	self.parent:create(self)
	self:addResource("backdrops3.tga", backdrops3, backdrops3_size)
	self:loadResources()
	self.items = {}
	FO2Split("pads")
end

function menu_split_cars.init(self)
	self.parent:init(self)
	GUI:SetBackground("data/menu/carshop_bg.tga")
	leaving, count, shown = false, nil, {}
	cars = allowed_cars()
	N = people()
	G = LAYOUT[N][1][3]
	local before = fields or {}
	fields = {}
	for i = 1, 4 do                                 -- whoever is still here from last time, as far as there is room now
		for at = math.min(i, N), 1, -1 do
			if before[i] and not fields[at] then fields[at], before[i] = before[i], nil end
		end
	end
	for i = 1, N do                                 -- the same car if it is allowed
		local f = fields[i]
		if f then
			local at
			for n, car in ipairs(cars) do if car == f.id then at = n end end
			f.car = at or first_car(i)
			if not at then f.skin = 1 end
			f.step, f.row = "car", 1
		end
	end
	local arrow = GetResourceSize(self:getResource("selection_arrow_r"))
	for i = 1, N do
		local p = "f" .. i
		local x, y, WIDE = LAYOUT[N][i][1], LAYOUT[N][i][2], G.wide
		local at = Frame{Name=p,Position=POS(x,y),Size=SIZE(WIDE,HIGH)}
		at:SetAlpha(0)
		Frame{Name=p.."_back",Position=POS(0,0),Size=SIZE(WIDE,HIGH),Parent=at,Layer=1}:AttachResource(self:getResource("black_transparent_50"))
		Frame{Name=p.."_head",Position=POS(0,0),Size=SIZE(WIDE,18),Parent=at,Layer=2}:AttachResource(self:getResource("black_transparent_50"))
		StaticText{Name=p.."_player",Title=L(string.format("PLAYER%d", i)),Position=POS(6,-1),Font=fontmedium(),Color=GetPaletteColor(33),Parent=at,Layer=3}
		StaticText{Name=p.."_device",Position=POS(WIDE-6,-1),Font=fontmedium(),Color=GetPaletteColor(34),Align=FONTF_RIGHT,Parent=at,Layer=3}
		Frame{Name=p.."_icon",Position=POS(G.icon[1],G.icon[2]),Size=SIZE(G.icon[3],G.icon[4]),Parent=at,Layer=2}
		StaticText{Name=p.."_class",Position=POS(G.class[1],G.class[2]),Font=fontsmall(),Color=GetPaletteColor(33),Align=G.class[3] and FONTF_RIGHT or FONTF_LEFT,Parent=at,Layer=3}
		for n, row in ipairs(ROWS_IN_FIELD) do
			local y = G.rows[2] + (n - 1) * (HIGH_ROW + 1)
			Frame{Name=p.."_"..row.."_back",Position=POS(G.rows[1],y),Size=SIZE(G.rows[3],HIGH_ROW),Parent=at,Layer=2}:AttachResource(self:getResource("black_transparent_50"))
			StaticText{Name=p.."_"..row.."_title",Title=word(row),Position=POS(G.rows[1]+8,y-1),Font=fontmedium(),Color=GetPaletteColor(33),Parent=at,Layer=4}
			StaticText{Name=p.."_"..row,Position=POS(G.value,y-1),Font=fontmedium(),Color=GetPaletteColor(34),Parent=at,Layer=4}
		end
		Frame{Name=p.."_mark",Position=POS(G.rows[1],G.rows[2]),Size=SIZE(G.rows[3],HIGH_ROW),Parent=at,Layer=3}:AttachResource(self:getResource("white_transparent"))
		W(p.."_mark"):SetAlpha(0.15)
		Frame{Name=p.."_less",Position=POS(0,0),Size=arrow,Parent=at,Layer=4}:AttachResource(self:getResource("selection_arrow_r"))
		Frame{Name=p.."_more",Position=POS(0,0),Size=arrow,Parent=at,Layer=4}:AttachResource(self:getResource("selection_arrow_l"))
		for n, bar in ipairs(BARS) do
			local row = Frame{Name=p.."_stat"..n,Position=POS(G.stats[1],G.stats[2]+n*G.stats[3]),Size=SIZE(G.label+G.bar+8,14),Parent=at}
			row:SetAlpha(0)
			StaticText{Title=bar[2],Position=POS(G.label,0),Font=fontsmall(),Color=GetPaletteColor(34),Align=FONTF_RIGHT,Parent=row,Layer=3}
			ProgressBar{Name=p.."_bar"..n,Position=POS(G.label+6,2),Size=SIZE(G.bar,9),MinValue=10,PreFillSize=35,Ticks=100,Value=50,Parent=row,Layer=3,
				BackgroundColor={0,0,0,0.5},DrawGradient=TRUE,StartColor=GetPaletteColor(30),EndColor=GetPaletteColor(31)}
		end
		StaticText{Name=p.."_ready",Title=ICON_MULTIPLAYER_READY,Position=POS(G.ready[1],G.ready[2]),Font=fontlarge(),Color=GetPaletteColor(33),Align=G.class[3] and FONTF_RIGHT or FONTF_LEFT,Parent=at,Layer=5}
		StaticText{Name=p.."_join",Title=ICON_MULTIPLAYER_JOINGAME,Position=POS(WIDE/2,G.join),Font=fontlarge(),Color=GetPaletteColor(34),Align=FONTF_CENTER,Parent=at,Layer=3}
		for _, key in ipairs(KEYS) do
			local size = GetResourceSize(self:getResource(key[2]))
			local pic = Frame{Name=p.."_key_"..key[1],Position=POS(0,0),Size=SIZE(size[1]*24/size[2],24),Parent=at,Layer=3}
			pic:AttachResource(self:getResource(key[2]))
			if key[1] == "half" then
				local black = Frame{Position=POS(3,5),Size=SIZE(19,14),Parent=pic,Layer=4,DrawBackgroundColor=TRUE,Color={0,0,0,MAX_VERTEXCOLOR_A}}
				StaticText{Title=L(FO2Split("half")),Position=POS(size[1]*12/size[2],3),Font=fontsmall(),Color=GetPaletteColor(34),Align=FONTF_CENTER,Parent=pic,Layer=5}
			end
		end
	end
	StaticText{Name="hint",Position=POS(320,379),Font=fontsmall(),Color=GetPaletteColor(34),Align=FONTF_CENTER,Layer=6}
	StaticText{Name="count",Position=POS(320,412),Font=fontlarge(),Color=GetPaletteColor(33),Align=FONTF_CENTER,Layer=6}
	for i = 1, N do show_field(self, i) end
	show_keys(self)
	FO2Split("keys", "new")
	-- keys come from FO2Split("keys"), each with the device it belongs to; what the game itself makes of them does not count here
	local input = InputHandler{Name="input"}
	input.onKeyPressed = function() end
	input:SetFocus()
	help(ICON_MULTIPLAYER_READY, UI_BACK)
end

function menu_split_cars.update(self, time)
	self.parent:update(self, time)
	if leaving or not cars then return end
	follow_hand()
	local keys = FO2Split("keys")
	for dev, key in string.gfind(keys, "(%d):(%a+)") do
		if not leaving then pressed(self, tonumber(dev), key) end
	end
	if leaving then
		for i = 1, N do if fields[i] then fields[i].id = cars[fields[i].car] end end
		return
	end
	local all, ready = ready_count()
	if ready == N then
		if not count then count = tonumber(FO2Split("clock")) + 3000 end
		local left = count - tonumber(FO2Split("clock"))
		if left <= 0 then
			leaving = true
			playmenusound_action()
			begin_race()
			return
		end
		W("count"):SetTitle(L(string.format(FO2Split("text", "starts in"), math.ceil(left / 1000))))
	else
		count = nil
		W("count"):SetTitle(L(all < N and string.format(FO2Split("text", "missing"), N - all) or ""))
	end
end

-- ---- a cup: the points after each race ------------------------------------------------------
menu_split_table = CreateMenuFromTemplate("template_basic")
menu_split_table.options.title = INGAME_CURRENT_STANDINGS

local function drivers_in_race()
	local n = people()
	return n + math.min(get("drivers"), 8 - n)
end
local function next_race()                         -- the same players: another track, or the list of the cup as it was
	GameFlow.ClearRace()
	if is_cup() then open_cup() else choose_split_track(true) end
end
local function new_series()
	series = nil
	keep_series()
	next_race()
end

function menu_split_table.create(self)
	self.parent:create(self)
	self:addResource("backdrops3.tga", backdrops3, backdrops3_size)
	self:loadResources()
	self.items = {}
end

function menu_split_table.init(self)
	self.parent:init(self)
	GUI:SetBackground("data/menu/career_race_rewards_background.tga")
	local n, all, list = drivers_in_race(), table.getn(series.tracks), {}
	for id = 1, n do list[id] = id end
	table.sort(list, function(a, b)
		if series.points[a] ~= series.points[b] then return series.points[a] > series.points[b] end
		local pa, pb = series.place[a] or 9, series.place[b] or 9
		if pa ~= pb then return pa < pb end
		return a < b
	end)
	local over = series.now > all
	if series.now > 1 then StaticText{Title=event_word(string.format("%d / %d", series.now - 1, all)),Position=POS(620,51),Font=fontlarge(),Color=GetPaletteColor(33),Align=FONTF_RIGHT,Layer=6} end
	StaticText{Title=MULTIPLAYER_LOBBY_VIEWRANKING_CROSSHATCH,Position=POS(79,86),Font=fontsmall(),Color=GetPaletteColor(33),Align=FONTF_CENTER}
	StaticText{Title=MULTIPLAYER_NAME,Position=POS(122,86),Font=fontsmall(),Color=GetPaletteColor(33)}
	StaticText{Title=MULTIPLAYER_POINTS,Position=POS(521,86),Font=fontsmall(),Color=GetPaletteColor(33),Align=FONTF_CENTER}
	for row, id in ipairs(list) do
		local y, human = 104 + (row - 1) * 26, id <= people()
		local back = Frame{Position=POS(0,y),Size=SIZE(640,23),DrawBackgroundColor=TRUE,Color=human and {0.75,0.6,0.25,0.5*MAX_VERTEXCOLOR_A,false} or {0,0,0,0.5*MAX_VERTEXCOLOR_A,false}}
		local colour = GetPaletteColor(human and 33 or 34)
		local won = series.place[id] and POINTS[series.place[id]]
		StaticText{Title=L(string.format("%d.", row)),Position=POS(79,1),Font=fontmedium(),Color=colour,Align=FONTF_CENTER,Parent=back}
		StaticText{Title=GameFlow.GetPlayerName(id),Position=POS(122,1),Font=fontmedium(),Color=colour,Parent=back}
		if won then StaticText{Title=L(string.format("+%d", won)),Position=POS(440,1),Font=fontmedium(),Color=GetPaletteColor(34),Align=FONTF_CENTER,Parent=back} end
		StaticText{Title=L(string.format("%d", series.points[id])),Position=POS(521,1),Font=fontmedium(),Color=colour,Align=FONTF_CENTER,Parent=back}
	end
	local text
	if over then
		text = WStringConcat(word("winner"), L" ")
		text = WStringConcat(text, GameFlow.GetPlayerName(list[1]))
	else
		text = event_word(string.format("%d / %d:  ", series.now, all))
		text = WStringConcat(text, ConvertToWString(Levels[series.tracks[series.now]].Name))
	end
	StaticText{Title=text,Position=POS(320,over and 334 or 340),Font=over and fontlarge() or fontmedium(),Color=GetPaletteColor(over and 33 or 34),Align=FONTF_CENTER}

	local input, gone = InputHandler{Name="input"}, false
	input.onKeyPressed = function(_, character, key)
		if gone then return end
		if key == KeyCodes.BUTTON_START then
			gone = true
			playmenusound_action()
			if over then new_series() return end
			FO2Split("pads")
			keep_series()
			local who = {}
			for i = 1, people() do who[i] = fields[i] end
			start_race(who, series.tracks[series.now], series.laps[series.now])
		elseif key == KeyCodes.BUTTON_SELECT then
			playmenusound_back()
			if over then gone = true new_series() return end
			MessageBox(word("leave series"), MESSAGEBOX_YESNO, function(value) if value == TRUE and not gone then gone = true new_series() end end)
		end
	end
	help(UI_CONTINUE, UI_BACK)
	input:SetFocus()
end
function menu_split_table.update(self, time)
	self.parent:update(self, time)
	follow_hand()
end

-- After the race: the table of a series, or the next track, with the same players. The game calls this, but no script has it.
local left_early
function SplitScreenSelectNextRace()
	fields, picks = {}, {}
	local kept = FO2Split("kept")
	local _, _, l, t = string.find(kept, "^(%d+) (%d+)")
	level, race_type = tonumber(l), tonumber(t)
	if race_type == 0 then race_type = nil end
	for i, dev, car, skin in string.gfind(kept, "|(%d+) (%d+) (%d+) (%d+)") do
		fields[tonumber(i)] = { dev = tonumber(dev), id = tonumber(car), car = 1, skin = tonumber(skin), row = 1, step = "car" }
	end
	series = kept_series()
	if not series then return next_race() end
	if not left_early then                             -- a race that was left does not count, it comes again
		local n, seen, said = drivers_in_race(), 0, ""
		for id = 1, n do
			local place = GameFlow.GetPlayerPosition(id)
			if place and place >= 1 and place <= 8 then series.place[id] = place seen = math.max(seen, place) end
			said = said .. string.format("%d ", place or 0)
		end
		for id = 1, n do if not series.place[id] then seen = math.min(8, seen + 1) series.place[id] = seen end end
		for id = 1, n do series.points[id] = series.points[id] + POINTS[series.place[id]] end
		FO2Split("log", string.format("series: race %d of %d, places %s", series.now, table.getn(series.tracks), said))
		series.now = series.now + 1
		keep_series()
	end
	EnterMenu("menu_split_table")
end

-- A race that was left early would lead to the main menu.
if IsGameStarted() and db.GameFlow.PreRace.Mode == GM_SPLITSCREEN and db.GameFlow.PostRace.Result == RESULT_ABORTED then
	db.GameFlow.PostRace.Result = RESULT_FINISHED
	left_early = true
end
)lua";
