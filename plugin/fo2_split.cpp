// Two to four players on one PC, split screen (optional plugin)
//
// The console versions of FlatOut 2 have a split-screen mode, and the PC game still contains all of
// it: views, cameras, HUD, one controller per player. Only the way in is missing, and one check ends
// the race at once. This plugin
//   - makes Multiplayer show Local, LAN, Online. Local has Split screen and the game's Party Mode.
//     The players and the race are chosen in the game's own menus, whose split-screen parts were
//     never used on the PC (partymodemenu.bed, singleplayermenu.bed).
//   - tells the game that two controllers are there. It wants two for this mode and always counts one.
//   - fills the grid with computer drivers. The game does that in every other race mode.
//   - adds a second keyboard while a split-screen race runs, so that two people can share one. The
//     second keyboard is a copy of the game's keyboard with its own keys.
//   - adds controllers 3 and 4. The game knows the keyboard and two controllers; its own code then
//     builds a second pair, which this plugin keeps up to date and hands to the players.
//   - gives three players a layout: two above, one centred below. The game has one for two and four.
// Before the race each player presses OK on the device they want to drive with.
//
// The number of computer drivers and how good they are is set in the menu, on the screen where the players are set
// up. How good: the game has a "handicap" profile per track (handicap.bed) that slows the drivers down when they are
// ahead of player 1 and pushes them when they are behind, and a level for the upgrades of their cars. "Normal" leaves
// both alone, the others change the values the game has just loaded. Without "catch-up" they are measured against nobody
// (handicap.h). In no other mode than split screen.
//
// Settings: fo2_split.txt next to FlatOut2.exe, written at the first start, see SETTINGS below.
//
// Purely local: it changes a number of calls in this process's memory and ships no game code. It checks the
// game build (Steam FlatOut2.exe, md5 1f8cae2b47276ca134750ba438aa35ca) and leaves any other build
// alone. Log: fo2_split.log.

#define DIRECTINPUT_VERSION 0x0800
#include <windows.h>
#include <dinput.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <initializer_list>
#include "menuscript.h"
#include "handicap.h"
#include "map_pictures.h"
#include "missing.h"
#include "panel.h"
#include "split_menu.h"
#include "update.h"

static const char ITEM[] = "3863174030";                                 // the item's number on the Steam Workshop

// ---- FlatOut2.exe (ImageBase 0x400000) -------------------------------------
static const unsigned VA_GAME = 0x8e8410, GAME_MODE = 0x464, GAME_RULES = 0x4ac, MODE_SPLIT = 10, RULES_STUNT = 2, RULES_DERBY = 3;
static const unsigned VA_CALL_COUNT = 0x45cd2a, VA_COUNT = 0x45dc80;     // race start: count the human players (ecx = type, edx = game)
static const unsigned VA_ADD_AI = 0x45d980;                              // stdcall(game, how many): computer drivers after the human ones
static const unsigned GAME_UPGRADES = 0x61c, PLAYER_SIZE = 0x44;         // per player in the race: upgrades of the car. 0 = what the mode has, 1 none, 2 half, 3 all
static const unsigned VA_DEVICES = 0x8e844c;                             // -> the controller manager:
static const unsigned DEV_N = 0x4, DEV_CONNECTED = 0x8, DEV_ACTIVE = 0x18, DEV_LIST = 0x1c, DEV_OWNER = 0x28, DEV_MAX = 3;
// A pad, 0x8ec bytes. Its settings on the PC have no OK and no pause button, and whatever it is asked
// about, it also reports the same key of the first keyboard.
static const unsigned VT_PAD = 0x67b920, PAD_OWNER = 0x7a0, PAD_INDEX = 0x7a4, OWNER_DEVICES = 0x4674, SLOT_OK = 8, ACT_PAUSE = 0xb;
static const unsigned VA_DEVICES_END = 0x5500e0, VA_DEVICES_START = 0x54ff10;   // the manager's (edi) and (stdcall)
static const unsigned VA_PRESSED = 0x8d7d60;                             // keys pressed in this frame, by key code
static const unsigned VA_NEW = 0x6035ce, VA_KEY_NAME = 0x553120;         // the game's operator new; "write the name of key eax" (esi = device)
// A keyboard device, 0x7a0 bytes: function table, ..., names of its keys, its keys
static const unsigned VT_KEYBOARD = 0x67b818, VT_WORDS = 55, VT_MENU_KEYS = 0xd8 / 4, KB_SIZE = 0x7a0,
                      KB_READY = 0x12c, KB_INDEX = 0x140, KB_KEYS = 0x644, KEYS = 20;
static const unsigned VA_PAUSE_OPEN = 0x8dbe34;                          // the pause menu is open. Stays 1 when a race is left through it
static const unsigned VA_TEXTS = 0x8da574, TEXT_BACK = 556;              // -> the texts in the game's language; "BACK"

static char g_dir[MAX_PATH];
static void logln(const char* fmt, ...) {
    char path[MAX_PATH]; snprintf(path, sizeof path, "%sfo2_split.log", g_dir);
    FILE* f = fopen(path, "a"); if (!f) return;
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap); fputc('\n', f); fclose(f);
}

// ---- settings ---------------------------------------------------------------
// Up to 1.0 the menu wrote the laps chosen last into the file, and then every track had them. Such a line is known by its note
static const char LAPS_1_0[] = "or track (as many as the track has)", RACES_1_2[] = "how many in a row";       // up to 1.2 a number
#define LAPS_NOTE "# track: each track has its own number. Or 1 to 10, for all of them\n"
#define RACES_NOTE "# single, or cup: as many tracks as you like, every place gives points\n"
#define CATCH_NOTE "# off: they drive at their own pace, wherever player 1 is\n"
static const char SETTINGS[] =
    "# FlatOut 2 split screen (fo2_split.asi). Keep this file next to FlatOut2.exe.\n"
    "# Changes count from the next start of the game.\n\n"
    "# What the menu remembers. All of it can be changed there: Multiplayer > Local > Split screen.\n"
    "event      race                      # race, arena or derby\n"
    "races      single                    " RACES_NOTE
    "cars       derby race street bonus   # the classes to choose from\n"
    "upgrades   100                       # 0, 50 or 100, for every car\n"
    "refill     100                       # how fast nitro comes back: 0, 50, 100 or 200\n"
    "damage     100                       # 0, 50, 100, 150 or 200\n"
    "laps       track                     " LAPS_NOTE
    "players    2                         # how many play, 2 to 4\n"
    "drivers    6                         # computer drivers, 0 to 6; eight cars at most in all\n"
    "difficulty normal                    # how good they are: easy, normal (as the game has them) or hard\n"
    "catchup    on                        " CATCH_NOTE "\n"
    "# Keys of the second keyboard player. The first player has the keys from the game's options.\n"
    "# A letter, a digit, or: tab shift ctrl space enter backspace left right up down\n"
    "# insert delete home end pageup pagedown num0 ... num9\n"
    "gas       W\nbrake     S\nleft      A\nright     D\nhandbrake F\nnitro     G\ncamera    V\nlookback  B\nreset     T\n"
    "# \"ok\" joins and confirms where the cars are chosen; the handbrake key goes back there\n"
    "ok        G\n";
static const int PLAYERS = 4;
enum { EVENT, RACES, CARS_ALLOWED, UPGRADES, NITRO, DAMAGE, LAPS, PEOPLE, DRIVERS, LEVEL, CATCH_UP, SETTING_N };
// name in the file, name in the menu; the words that stand for 0, 1, 2 ... (NULL: the number itself), highest value; many: each word is a bit
struct Setting { const char *name, *menu; const char* words[6]; int most, value; bool many; int saved; };
static Setting g_set[SETTING_N] = {
    { "event", "event", { "race", "arena", "derby" }, 2, 0 },
    { "races", "races", { "single", "cup" }, 1, 0 },
    { "cars", "cars", { "derby", "race", "street", "bonus" }, 15, 15, true },
    { "upgrades", "upgrades", { "0", "50", "100" }, 2, 2 },
    { "refill", "nitro", { "0", "50", "100", "200" }, 3, 2 },
    { "damage", "damage", { "0", "50", "100", "150", "200" }, 4, 2 },
    { "laps", "laps", { "track" }, 10, 0 },
    { "players", "players", { NULL }, PLAYERS, 2 },
    { "drivers", "drivers", { NULL }, 6, 6 },                   // two of the eight cars are players
    { "difficulty", "level", { "easy", "normal", "hard" }, HARD, NORMAL },
    { "catchup", "catch-up", { "off", "on" }, 1, 1 } };
static int setting(int i) { return g_set[i].value; }
struct Key { const char* name; int slot, vk; char text[16]; };     // slot: place in the game's key table
static Key g_keys[] = { { "gas", 0xa, 'W' }, { "brake", 0xb, 'S' }, { "left", 0xc, 'A' }, { "right", 0xd, 'D' },
                        { "handbrake", 0, 'F' }, { "nitro", 1, 'G' }, { "camera", 3, 'V' }, { "lookback", 4, 'B' },
                        { "reset", 5, 'T' }, { "ok", 8, 'G', "G" } };

static int key_code(const char* s) {
    static const struct { const char* n; int vk; } names[] = { { "tab", VK_TAB }, { "shift", VK_SHIFT }, { "ctrl", VK_CONTROL }, { "space", VK_SPACE },
        { "enter", VK_RETURN }, { "backspace", VK_BACK }, { "left", VK_LEFT }, { "right", VK_RIGHT }, { "up", VK_UP }, { "down", VK_DOWN },
        { "insert", VK_INSERT }, { "delete", VK_DELETE }, { "home", VK_HOME }, { "end", VK_END }, { "pageup", VK_PRIOR }, { "pagedown", VK_NEXT } };
    if (s[0] && !s[1] && ((*s >= '0' && *s <= '9') || ((*s | 32) >= 'a' && (*s | 32) <= 'z'))) return *s >= 'a' ? *s - 32 : *s;
    if (!_strnicmp(s, "num", 3) && s[3] >= '0' && s[3] <= '9' && !s[4]) return VK_NUMPAD0 + s[3] - '0';
    for (auto& k : names) if (!_stricmp(k.n, s)) return k.vk;
    return 0;
}
static int word_number(const Setting& s, const char* w) {
    for (int i = 0; i < 6; i++) if (s.words[i] && !_stricmp(w, s.words[i])) return i;
    char* end; long n = strtol(w, &end, 10); return !s.many && (!s.words[0] || !s.words[1]) && end != w && !*end && n >= 0 && n <= s.most ? n : -1;
}
static bool read_setting(Setting& s, char* text) {
    int v = s.many ? 0 : -1;
    for (char* w = strtok(text, " \t\r\n,"); w; w = strtok(NULL, " \t\r\n,")) {
        int n = word_number(s, w); if (n < 0) return false;
        if (s.many) v |= 1 << n; else v = n;
    }
    if (v < 0 || (s.many && !v)) return false;
    s.value = v; return true;
}
static bool g_oldLines;                                         // the file has lines from an older version
static void read_settings() {
    char path[MAX_PATH]; snprintf(path, sizeof path, "%sfo2_split.txt", g_dir);
    FILE* f = fopen(path, "r"); if (!f) { if ((f = fopen(path, "w"))) { fputs(SETTINGS, f); fclose(f); } return; }
    char line[256], name[64], val[64];
    while (fgets(line, sizeof line, f)) {
        bool old = false; if (char* h = strchr(line, '#')) { old = strstr(h, LAPS_1_0) != NULL; *h = 0; }
        int at = 0; if (sscanf(line, "%63s%n %63s", name, &at, val) != 2) continue;
        bool known = false, ok = false;
        for (Setting& s : g_set) if (!_stricmp(name, s.name)) { known = true; ok = read_setting(s, line + at); }
        int vk = known ? 0 : key_code(val);
        for (Key& k : g_keys) if (!known && !_stricmp(k.name, name)) { known = true; if (vk) { ok = true; k.vk = vk; snprintf(k.text, sizeof k.text, "%s", val); CharUpperA(k.text); } }
        if (known && !ok && !_stricmp(name, g_set[RACES].name) && atoi(val) >= 1 && atoi(val) <= 12) { ok = g_oldLines = true; g_set[RACES].value = atoi(val) > 1; }
        if (!known || !ok) logln("fo2_split.txt: cannot use '%s %s'", name, val);
        if (old && !_stricmp(name, g_set[LAPS].name)) { g_oldLines = true; if (g_set[LAPS].value) logln("fo2_split.txt: laps %d came from the menu, now every track has its own number again", g_set[LAPS].value); g_set[LAPS].value = 0; }
    }
    fclose(f);
}
static void setting_line(const Setting& s, char* to, size_t n) {
    snprintf(to, n, "%-10s", s.name); size_t at = strlen(to);
    if (!s.many) { if (s.value < 6 && s.words[s.value]) snprintf(to + at, n - at, " %s", s.words[s.value]); else snprintf(to + at, n - at, " %d", s.value); return; }
    for (int i = 0; i < 6; i++) if (s.words[i] && s.value >> i & 1) { snprintf(to + at, n - at, " %s", s.words[i]); at = strlen(to); }
}
// The menu changed something: the same file with other lines for that, everything else as it was.
static void save_settings() {
    bool changed = false; for (Setting& s : g_set) changed |= s.value != s.saved;
    if (!changed) return;
    char path[MAX_PATH], to[MAX_PATH]; snprintf(path, sizeof path, "%sfo2_split.txt", g_dir); snprintf(to, sizeof to, "%sfo2_split.new", g_dir);
    FILE* out = fopen(to, "w"); if (!out) { logln("cannot write fo2_split.txt"); return; }
    bool done[SETTING_N] = {}, ended = true; char mine[128];
    if (FILE* in = fopen(path, "r")) {
        char line[256], name[64];
        while (fgets(line, sizeof line, in)) {
            int which = -1; if (sscanf(line, "%63s", name) == 1) for (int i = 0; i < SETTING_N; i++) if (!_stricmp(name, g_set[i].name)) which = i;   // a line that stands twice: both, the last one counts
            ended = strchr(line, '\n') != NULL;
            if (which < 0) { fputs(line, out); continue; }
            done[which] = true; setting_line(g_set[which], mine, sizeof mine);
            const char* note = strchr(line, '#'); if (note && which == LAPS && strstr(note, LAPS_1_0)) note = LAPS_NOTE; if (note && which == RACES && strstr(note, RACES_1_2)) note = RACES_NOTE;
            if (note) fprintf(out, "%-36s %s", mine, note); else { fprintf(out, "%s\n", mine); ended = true; }
        }
        fclose(in);
    }
    if (!ended) fputc('\n', out);
    for (int i = 0; i < SETTING_N; i++) if (!done[i]) { setting_line(g_set[i], mine, sizeof mine); if (i == CATCH_UP) fprintf(out, "%-36s %s", mine, CATCH_NOTE); else fprintf(out, "%s\n", mine); }
    if (fclose(out) || !MoveFileExA(to, path, MOVEFILE_REPLACE_EXISTING)) { DeleteFileA(to); logln("cannot write fo2_split.txt"); return; }
    for (Setting& s : g_set) s.saved = s.value;
}

// ---- all devices --------------------------------------------------------------------
// The game's manager has room for three: the keyboard and two pads. Controllers 3 and 4 live in a second
// one of ours, which only the calls below know. Device numbers here: the game's, then those in ours.
static unsigned char g_more[0x160];
static const int ALL_MAX = 2 * DEV_MAX;
extern "C" { unsigned char* g_moreOn; }                         // g_more while a split-screen race runs
static int devices(const unsigned char* m) { return *(const int*)(m + DEV_N); }
static unsigned char** list_of(unsigned char* m) { return (unsigned char**)(m + DEV_LIST); }
static unsigned char* game_devices() { return *(unsigned char**)va(VA_DEVICES); }
static int all_devices() { return devices(game_devices()) + devices(g_more); }
static unsigned char* device(int i) { unsigned char* m = game_devices(); int n = devices(m); return i < n ? list_of(m)[i] : list_of(g_more)[i - n]; }

// ---- the second keyboard --------------------------------------------------------
// All keyboards of the game read the same table of pressed keys; what a device is, is its own list of
// keys. In menus and at "press OK" the game asks the first keyboard for fixed keys; ours uses its own.
static unsigned char* g_kb;
static unsigned char* __thiscall own_keys(unsigned char* d) { return d + KB_KEYS; }

static void name_key(unsigned char* d, int slot) {
    void* fn = va(VA_KEY_NAME); asm volatile("call *%2" : "+a"(slot) : "S"(d), "b"(fn) : "ecx", "edx", "edi", "cc", "memory");
}
static unsigned char* second_keyboard(unsigned char* first, int index) {
    static void* vt[1 + VT_WORDS];                              // with the word in front of it (type information)
    if (!g_kb) {
        g_kb = (unsigned char*)((void*(__cdecl*)(size_t))va(VA_NEW))(KB_SIZE); if (!g_kb) return NULL;
        memcpy(vt, va(VT_KEYBOARD - 4), sizeof vt); vt[1 + VT_MENU_KEYS] = (void*)own_keys;
    }
    memcpy(g_kb, first, KB_SIZE);
    *(void**)g_kb = vt + 1; *(int*)(g_kb + KB_READY) = 0;       // 0: does not own the keyboard hook
    *(int*)(g_kb + KB_INDEX) = index;
    for (unsigned i = 0; i < KEYS; i++) { int* k = (int*)(g_kb + KB_KEYS + 16 * i); k[0] = i; k[1] = k[2] = k[3] = 0; }
    for (Key& k : g_keys) *(int*)(g_kb + KB_KEYS + 16 * k.slot + 4) = k.vk;
    for (unsigned i = 0; i < KEYS; i++) name_key(g_kb, i);
    return g_kb;
}

// ---- controllers -----------------------------------------------------------------
// While a split-screen race runs, a pad gets a function table of its own that leaves the keyboard out:
// else the first player's keys would also drive the second player's car. Only pausing stays open to all.
static unsigned char g_silent[KB_SIZE];                         // a keyboard without keys, asked in place of the first one
static void* g_padVt[1 + VT_WORDS];
template <unsigned AT> struct Quiet {
    static int __thiscall fn(unsigned char* d, int what) {
        auto game = *(int(__thiscall*)(unsigned char*, int))(*(void**)va(VT_PAD + AT));
        unsigned char** first = (unsigned char**)(*(unsigned char**)va(VA_DEVICES) + DEV_LIST);
        if (AT >= 0x38 && what == ACT_PAUSE) return game(d, what);
        unsigned char* kb = *first; if (kb != g_silent) *first = g_silent;
        int r = game(d, what); *first = kb; return r;
    }
};
static bool is_pad(const unsigned char* d) { return *(void**)d == va(VT_PAD) || *(void**)d == g_padVt + 1; }
static void quiet_pads(bool on) {
    if (on) {
        memcpy(g_padVt, va(VT_PAD - 4), sizeof g_padVt); void** vt = g_padVt + 1;
        vt[0x28 / 4] = (void*)Quiet<0x28>::fn; vt[0x2c / 4] = (void*)Quiet<0x2c>::fn;      // key pressed, key held
        vt[0x38 / 4] = (void*)Quiet<0x38>::fn; vt[0x3c / 4] = (void*)Quiet<0x3c>::fn;      // the same by what it does in the race
        memcpy(g_silent, device(0), KB_SIZE);
        for (unsigned i = 0; i < KEYS; i++) { int* k = (int*)(g_silent + KB_KEYS + 16 * i); k[0] = i; k[1] = k[2] = k[3] = 0; }
    }
    for (int i = 0; i < all_devices(); i++) if (is_pad(device(i))) *(void**)device(i) = on ? (void*)(g_padVt + 1) : (void*)va(VT_PAD);
}

// The four buttons on the right of a pad (A, B, X, Y, or a PlayStation's), asked at the driver:
// fo2_zoom.dll, which stands in between, hides them while a menu or box is open.
static IDirectInputDevice8A* pad_driver(unsigned char* d) {
    void* dev = *(void**)(*(unsigned char**)(d + PAD_OWNER) + OWNER_DEVICES + 4 * *(int*)(d + PAD_INDEX)); if (!dev) return NULL;
    HMODULE in = NULL; GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, *(char**)dev, &in);
    if (in && in == GetModuleHandleA("fo2_zoom.dll")) dev = ((void**)dev)[1];
    return (IDirectInputDevice8A*)dev;
}
static int pad_ok(unsigned char* d) {                           // -1: cannot be read, unplugged for example
    IDirectInputDevice8A* dev = pad_driver(d); if (!dev) return -1;
    unsigned char s[0x110]; if (dev->GetDeviceState(sizeof s, s) < 0) return -1;
    return (s[48] | s[49] | s[50] | s[51]) & 0x80 ? 1 : 0;
}

// ---- the keyboard's own keys ------------------------------------------------------
// fo2_zoom.dll makes Enter, Esc and the arrow keys out of a controller's buttons, cross and stick and sends them through Windows: in the
// game's list of pressed keys they look like the keyboard's. But they come without a scan code, and every key of a keyboard has one. So
// the plugin sees each key before the game does and counts what was typed. Without a controller everything counts.
static const unsigned VA_KEY_HOOK = 0x55aad8;                     // the game's keyboard hook, behind its first two commands: fo2_zoom.dll has a jump there
static unsigned g_typed[256]; static bool g_down[2][256], g_seesKeys, g_padKeys; static DWORD g_pageAt;       // g_down: keyboard, controllers
extern "C" { void* g_keyHook; }
extern "C" int __cdecl see_key(int code, unsigned vk, int l) {   // as Windows tells a keyboard hook. l: the scan code in bits 16 to 23, "was down before", "goes up"
    if (code || vk > 255) return l;
    bool pad = g_padKeys && !(l >> 16 & 0xff), &down = g_down[pad][vk];
    if (l < 0) down = false;
    else if (!down || (!g_padKeys && !(l >> 30 & 1))) {
        down = true; if (!pad) g_typed[vk]++;
        if (g_padKeys && GetTickCount() - g_pageAt < 500) l &= ~(1 << 30);     // on our pages it is a press for the game too if the other side holds the same key
    }
    return l;
}
extern "C" void key_hook();                                      // edx = code, ecx = key
asm(".globl _key_hook\n_key_hook:\n"
    "  pushl %edx\n  pushl %ecx\n  pushl 20(%esp)\n  pushl %ecx\n  pushl %edx\n  call _see_key\n  addl $12, %esp\n  popl %ecx\n  popl %edx\n  movl %eax, 12(%esp)\n"
    "  subl $32, %esp\n  pushl %ebx\n  pushl %ebp\n  jmp *_g_keyHook\n");
static bool own_hook() {
    static const unsigned char HEAD[] = { 0x83, 0xEC, 0x20, 0x53, 0x55 }; unsigned char jump[sizeof HEAD] = { 0xE9 };
    g_keyHook = va(VA_KEY_HOOK + sizeof HEAD); *(int32_t*)(jump + 1) = (int32_t)((unsigned char*)key_hook - va(VA_KEY_HOOK + 5));
    return g_seesKeys = put(VA_KEY_HOOK, HEAD, jump, sizeof HEAD);
}
struct Typed {                                                  // whoever asks has their own count: one does not take the other's keys away
    unsigned seen[256];
    int take(int vk) { if (!g_seesKeys) return va(VA_PRESSED)[vk]; int n = g_typed[vk] - seen[vk]; seen[vk] = g_typed[vk]; return n; }
    void skip() { memcpy(seen, g_typed, sizeof seen); }
};

// "Press OK" before the race: which free device was it?
//
// Who joined in the menu has chosen a device already. Then the game waits here for one OK, as before a single race,
// from any of them, and everybody gets their device.
static bool g_newRace;
static int g_order[PLAYERS], g_orderN, g_orderAt;               // who joined in the menu
static bool g_go;                                               // one of them has pressed OK
static int g_taken[ALL_MAX];
static bool may_press(int d) {
    if (!g_orderN) return !g_taken[d];
    for (int k = 0; k < g_orderN; k++) if (g_order[k] == d) return true;
    return false;
}
static int device_ok() {
    static DWORD since, last; static bool was[ALL_MAX]; static Typed typed; DWORD now = GetTickCount();
    bool fresh = g_newRace || now - last > 400; g_newRace = false; last = now;
    if (fresh) { since = now; typed.skip(); *(int*)va(VA_PAUSE_OPEN) = 0; }     // a button still held from the menu does not count; the first Esc does
    int found = -1, second = -1;
    for (int i = 1; i < all_devices(); i++) if (is_pad(device(i))) {
        int ok = pad_ok(device(i)); if (ok < 0) { was[i] = true; continue; }        // back again it has to be let go first
        bool is = ok;
        if (is && !was[i] && !fresh && may_press(i) && found < 0) found = i;
        was[i] = is;
    } else if (device(i) == g_kb) second = i;
    bool half = second > 0 && typed.take(((int*)(g_kb + KB_KEYS + 16 * SLOT_OK))[1]), enter = typed.take(VK_RETURN), late = now - since > 400;
    if (found >= 0) return found;
    if (half && late && may_press(second)) return second;
    return enter && late && may_press(0) ? 0 : -1;
}
static int free_device_ok() {
    if (!g_orderN) return device_ok();
    if (!g_go) { int i = device_ok(); if (i < 0) return -1; g_go = true; logln("start confirmed with %s", is_pad(device(i)) ? "a controller" : i ? "the second half of the keyboard" : "the keyboard"); }
    return g_orderAt < g_orderN ? g_order[g_orderAt++] : -1;
}
static const unsigned VA_CALL_OK = 0x494764, VA_ANY_PRESSED = 0x550270, GAME_TAKEN = 0x9e8, GAME_STATE = 0x91c, STATE_WHO = 6, STATE_RUNS = 8, DEV_LAST = 0x10;
extern "C" { void* g_anyPressed; }
static int g_claim = -1;                                        // the device that pressed OK. The game itself is told number 0
static int g_next[PLAYERS], g_nextN;                            // accepted, waiting for the game to give them to the next players
extern "C" int __cdecl split_ok(unsigned char* m, int key) {     // -1: not ours
    unsigned char* game = *(unsigned char**)va(VA_GAME);
    if (!game || *(unsigned*)(game + GAME_MODE) != MODE_SPLIT || *(unsigned*)(game + GAME_STATE) != STATE_WHO || key != (int)SLOT_OK) return -1;
    const int* t = (const int*)(game + GAME_TAKEN);
    if (!g_nextN && g_claim < 0 && !(t[0] | t[1] | t[2] | t[3])) { memset(g_taken, 0, sizeof g_taken); g_orderAt = 0; g_go = false; if (g_orderN) *(int*)va(VA_PAUSE_OPEN) = 0; }   // nobody has a device yet: a new race, or "retry race"
    int i = free_device_ok(); if (i < 0) return 0;
    *(int*)(m + DEV_LAST) = 0; g_claim = i; return 1;
}
extern "C" void press_ok();                                     // stands in for 0x550270: ebx = manager, one argument
asm(".globl _press_ok\n_press_ok:\n"
    "  movl 4(%esp), %eax\n  pushl %eax\n  pushl %ebx\n  call _split_ok\n  addl $8, %esp\n"
    "  cmpl $-1, %eax\n  je 1f\n  ret $4\n1:\n  jmp *_g_anyPressed\n");

// The game takes Esc there as "I use the keyboard" as well, and fo2_zoom.dll makes an Esc out of every pad's
// Start. Only what split_ok saw counts.
static const unsigned VA_CALL_CLAIM = 0x45bc63, VA_IS_FREE = 0x45f960;     // "is device edx free?" (eax = game); edx is used afterwards
extern "C" int __cdecl split_may_claim(unsigned char* game, int i) {
    int d = g_claim; g_claim = -1; (void)game;
    if (i != 0 || d < 0 || g_taken[d] || g_nextN >= PLAYERS) return 0;
    g_taken[d] = 1; g_next[g_nextN++] = d; return 1;
}
extern "C" void may_claim();
asm(".globl _may_claim\n_may_claim:\n"
    "  pushl %edx\n  pushl %edx\n  pushl %eax\n  call _split_may_claim\n  addl $8, %esp\n  popl %edx\n  ret\n");

// "Player p drives with device i": the game only has the numbers of its own devices.
static const unsigned VA_CALL_GIVE = 0x45b1aa, VA_GIVE = 0x45f980, VA_CAMERAS = 0x8e8424, VIEW_CAMERA = 8, GAME_HOST = 0x9b8, HOST_HUMANS = 0x20, HUMAN_DEVICE = 0x32c;
extern "C" void __cdecl split_give(unsigned char* game, int p) {
    if (*(unsigned*)(game + GAME_MODE) != MODE_SPLIT || !g_nextN || p < 0 || p >= PLAYERS) return;
    int d = g_next[0]; g_nextN--; memmove(g_next, g_next + 1, g_nextN * sizeof(int));
    ((int*)(game + GAME_TAKEN))[p] = 1;
    *(unsigned char**)((*(unsigned char***)(*(unsigned char**)(game + GAME_HOST) + HOST_HUMANS))[p] + HUMAN_DEVICE) = device(d);
}
extern "C" void give_device();                                  // stands in for 0x45f980: eax = game, one argument: the player
asm(".globl _give_device\n_give_device:\n"
    "  movl 4(%esp), %edx\n  pushl %edx\n  pushl %eax\n  call _split_give\n  addl $8, %esp\n  ret $4\n");

// ---- controllers 3 and 4 -------------------------------------------------------------
// The game's search takes the first two controllers it is shown. For the second pair it runs once more and
// is shown only the others. What it keeps in fixed places belongs to the first pair and is put back.
static const unsigned VA_CALL_FOUND = 0x5614cd, VA_FOUND = 0x5613b0, VA_PAD_SLOTS = 0x8d8178;   // "a controller": eax = DIDEVICEINSTANCE, one argument
static const unsigned VA_NEW_OWNER = 0x55b240, OWNER_SIZE = 0x5098, VA_WINDOW = 0x8da56c, VA_NEW_PAD = 0x55d090, PAD_SIZE = 0x8ec, VT_START = 0xd0;
static const unsigned VA_FIXED = 0x8d8160, FIXED_SIZE = 0x20, VA_DINPUT = 0x8da744, DINPUT_SIZE = 0xc;
static GUID g_first[2]; static int g_firstN; static bool g_second;
extern "C" { void* g_found; }
extern "C" int __cdecl split_skip_pad(const DIDEVICEINSTANCEA* d) {
    if (g_second) { for (int i = 0; i < g_firstN; i++) if (!memcmp(&g_first[i], &d->guidInstance, sizeof(GUID))) return 1; return 0; }
    void** slot = (void**)va(VA_PAD_SLOTS); int k = !slot[0] ? 0 : !slot[1] ? 1 : 2;
    if (k < 2) { g_first[k] = d->guidInstance; g_firstN = k + 1; }
    return 0;
}
extern "C" void found_pad();
asm(".globl _found_pad\n_found_pad:\n"
    "  pushl %eax\n  pushl %eax\n  call _split_skip_pad\n  addl $4, %esp\n  testl %eax, %eax\n  popl %eax\n  jne 1f\n"
    "  jmp *_g_found\n1:\n  movl $1, %eax\n  ret $4\n");

static unsigned char g_moreInput[DINPUT_SIZE];                  // the second pair's DirectInput
static void drop_more() {
    if (!*(int*)(g_more + 0xc)) return;
    unsigned char mine[DINPUT_SIZE]; memcpy(mine, va(VA_DINPUT), sizeof mine); memcpy(va(VA_DINPUT), g_moreInput, sizeof g_moreInput);
    void* end = va(VA_DEVICES_END); asm volatile("call *%0" : : "r"(end), "D"(g_more) : "eax", "ecx", "edx", "cc", "memory");
    memcpy(va(VA_DINPUT), mine, sizeof mine); memset(g_more, 0, sizeof g_more);
}
static void find_more() {
    drop_more();
    void* (__cdecl* make)(size_t) = (void*(__cdecl*)(size_t))va(VA_NEW); unsigned char* o = (unsigned char*)make(OWNER_SIZE); if (!o) return;
    unsigned char fixed[FIXED_SIZE], input[DINPUT_SIZE]; memcpy(fixed, va(VA_FIXED), sizeof fixed); memcpy(input, va(VA_DINPUT), sizeof input);
    g_second = true;
    { void* fn = va(VA_NEW_OWNER); int a = 0, b = *(int*)va(VA_WINDOW), c = 0, d = 0; unsigned char* di = o;
      asm volatile("call *%%eax" : "=a"(a), "+b"(b), "=c"(c), "=d"(d), "+D"(di) : "0"(fn) : "esi", "cc", "memory"); }
    g_second = false;
    int n = 0;
    for (int i = 0; i < 2; i++) if (*(void**)(o + OWNER_DEVICES + 4 * i)) {
        unsigned char* p = (unsigned char*)make(PAD_SIZE); if (!p) break;
        void* fn = va(VA_NEW_PAD); int a = i, c, d; unsigned char *b = o, *s = p;
        asm volatile("pushl %%edi\n\tcall *%%ecx\n\tpopl %%edi" : "+a"(a), "+b"(b), "=c"(c), "=d"(d), "+S"(s) : "2"(fn) : "cc", "memory");
        ((void(__thiscall*)(unsigned char*, int))(*(void***)p)[VT_START / 4])(p, 0);       // where the game wants a number of its own, the keyboard's
        list_of(g_more)[n++] = p;
    }
    memcpy(g_moreInput, va(VA_DINPUT), sizeof g_moreInput); memcpy(va(VA_FIXED), fixed, sizeof fixed); memcpy(va(VA_DINPUT), input, sizeof input);
    *(int*)(g_more + DEV_N) = n; *(int*)(g_more + 0xc) = 1; *(unsigned char**)(g_more + DEV_OWNER) = o;
}

// What the game does with all its devices, it then does with ours: read them, reset them, rumble on or off.
static const unsigned VA_CALL_READ = 0x45f572, VA_READ = 0x550190, VA_RESET = 0x5501c0, VA_ACTIVE = 0x550240;
static const unsigned RESETS[] = { 0x45addb, 0x45d099, 0x478963, 0x478ef3, 0x4a70ae };
static const unsigned ACTIVES[] = { 0x4929a2, 0x492d25, 0x492f12, 0x49382f, 0x493a09, 0x4941ea, 0x494300, 0x4943bf, 0x4979fe };
extern "C" { void *g_reset, *g_active; }
static void copy_places();
extern "C" void __stdcall split_read(unsigned char* m) {
    copy_places();
    void (__stdcall* read)(unsigned char*) = (void(__stdcall*)(unsigned char*))va(VA_READ);
    read(m); if (g_moreOn) read(g_moreOn);
}
extern "C" void reset_all();                                    // stands in for 0x5501c0: esi = manager
asm(".globl _reset_all\n_reset_all:\n"
    "  call *_g_reset\n  pushl %esi\n  movl _g_moreOn, %esi\n  testl %esi, %esi\n  je 1f\n  call *_g_reset\n1:\n  popl %esi\n  ret\n");
extern "C" void active_all();                                   // stands in for 0x550240: eax = manager, ecx = on or off
asm(".globl _active_all\n_active_all:\n"
    "  pushl %ecx\n  call *_g_active\n  popl %ecx\n  movl _g_moreOn, %eax\n  testl %eax, %eax\n  je 1f\n  jmp *_g_active\n1:\n  ret\n");

static bool g_canMore;
static bool all_pads() {                                        // changes the calls; false: other plugin or game
    if (!is_call(VA_CALL_FOUND, VA_FOUND) || !is_call(VA_CALL_READ, VA_READ)) return false;
    for (unsigned a : RESETS) if (!is_call(a, VA_RESET)) return false;
    for (unsigned a : ACTIVES) if (!is_call(a, VA_ACTIVE)) return false;
    g_found = va(VA_FOUND); g_reset = va(VA_RESET); g_active = va(VA_ACTIVE);
    bool ok = put_call(VA_CALL_FOUND, (void*)found_pad) && put_call(VA_CALL_READ, (void*)split_read);
    for (unsigned a : RESETS) ok &= put_call(a, (void*)reset_all);
    for (unsigned a : ACTIVES) ok &= put_call(a, (void*)active_all);
    return ok;
}

// The game looks for controllers only when it starts. If others are there now, look again.
static unsigned pads_there() {
    UINT n = 0, c = 0; GetRawInputDeviceList(NULL, &n, sizeof(RAWINPUTDEVICELIST)); if (!n || n > 256) return 0;
    RAWINPUTDEVICELIST l[256]; UINT got = GetRawInputDeviceList(l, &n, sizeof l[0]); if (got == (UINT)-1) return 0;
    for (UINT i = 0; i < got; i++) {
        RID_DEVICE_INFO d; d.cbSize = sizeof d; UINT s = sizeof d;
        if (l[i].dwType == RIM_TYPEHID && (int)GetRawInputDeviceInfoA(l[i].hDevice, RIDI_DEVICEINFO, &d, &s) > 0 && d.hid.usUsagePage == 1 && (d.hid.usUsage == 4 || d.hid.usUsage == 5)) c++;
    }
    return c;
}
static void find_pads() {
    unsigned char* m = game_devices(); if (!m) return;
    static int before = -1; int there = pads_there(), had = all_devices() - 1, own = devices(m) - 1;
    if (own < (there < 2 ? there : 2) || (own == 2 && g_canMore && g_firstN < 2)) {
        drop_more(); before = -1;
        void* end = va(VA_DEVICES_END); asm volatile("call *%0" : : "r"(end), "D"(m) : "eax", "ecx", "edx", "cc", "memory");
        ((void(__stdcall*)(unsigned char*))va(VA_DEVICES_START))(m);
    }
    if (g_canMore && devices(m) - 1 == 2 && there != before) { find_more(); before = there; }
    if (all_devices() - 1 != had) logln("looked for controllers again: %d before, %d now", had, all_devices() - 1);
}

// Between the menu's "go" and the next time the menus load.
static bool g_on;
// ---- sound --------------------------------------------------------------------------
// With more than two people the game gives everybody's car the few sounds of a computer driver's: a plain engine and no nitro. Here
// they keep their own, as with two. eax = how many people; the byte says "all sounds", and nothing after it needs a register from here.
static const unsigned VA_ALL_SOUNDS = 0x423aa7;                 // cmp eax,2; jle +5; mov byte [esp+0xe],0
static bool split_race();
extern "C" int __cdecl few_sounds(int people) { return people > 2 && !split_race(); }
extern "C" void car_sounds();
asm(".globl _car_sounds\n_car_sounds:\n"
    "  pushl %eax\n  call _few_sounds\n  addl $4, %esp\n  testl %eax, %eax\n  je 1f\n  movb $0, 18(%esp)\n1:\n  ret\n");
// That is six engine loops for each of them, and the game's 64 channels would run out: tyres and crashes went silent. So FMOD gets
// 127, and what lies above 64 stays reserved, which means never used, except in split screen. When the game stops everything, it also
// takes the marks off all channels: they are put back right after.
static const unsigned VA_CHANNELS = 0x4207a7, VA_FMOD = 0x684570, FMOD_CHANNELS = 0x14d8, VA_RESERVE = 0x61598d, VA_STOP_ALL = 0x421c40, VA_CALL_STOP[] = { 0x420ca2, 0x4211b8 }; static const int GAME_CHANNELS = 64;
static void more_channels(bool on) {
    const unsigned char* fmod = *(unsigned char**)va(VA_FMOD); if (!fmod) return;
    for (int i = GAME_CHANNELS; i < *(const int*)(fmod + FMOD_CHANNELS); i++) ((signed char(__stdcall*)(int, int))va(VA_RESERVE))(i, !on);
}
extern "C" void __cdecl stop_all() { ((void(__cdecl*)())va(VA_STOP_ALL))(); more_channels(g_on); }

static void split_on(const char* order) {                       // the devices of player 1, 2 ... as the menu numbers them (see WHO_PAD)
    unsigned char* m = game_devices(); if (!m || g_on || devices(m) < 1) return;
    bool room = devices(m) < (int)DEV_MAX; unsigned char* to = room ? m : g_more;       // the second keyboard goes where there is room
    if ((room || g_canMore) && devices(to) < (int)DEV_MAX && *(unsigned*)device(0) == (unsigned)(uintptr_t)va(VT_KEYBOARD))
        if (unsigned char* k = second_keyboard(device(0), room ? devices(m) : 0)) list_of(to)[(*(int*)(to + DEV_N))++] = k;
    quiet_pads(true); memset(g_taken, 0, sizeof g_taken); g_claim = -1; g_nextN = 0;
    *(int*)(g_more + DEV_ACTIVE) = 0; g_moreOn = devices(g_more) ? g_more : NULL;
    *(unsigned*)(m + DEV_CONNECTED) = 2; g_on = true; more_channels(true);
    int pads = 0; for (int i = 0; i < all_devices(); i++) pads += is_pad(device(i));
    logln("split screen: %d controllers, %d keyboards, players %s", pads, all_devices() - pads, order);
    g_orderN = g_orderAt = 0; g_go = false;
    for (const char* s = order; *s && g_orderN < PLAYERS; s++) if (*s >= '0' && *s <= '9')
        for (int i = 0, pad = 2; i < all_devices(); i++) { bool is = is_pad(device(i)); if ((is ? pad++ : device(i) == g_kb ? 1 : 0) == *s - '0') { g_order[g_orderN++] = i; break; } }
}
static void split_off() {
    unsigned char* m = game_devices(); if (!m || !g_on) return;
    quiet_pads(false); g_moreOn = NULL;
    for (unsigned char* a : { m, g_more }) { int& n = *(int*)(a + DEV_N); if (n && g_kb && list_of(a)[n - 1] == g_kb) list_of(a)[--n] = NULL; }
    *(unsigned*)(m + DEV_CONNECTED) = 1; g_on = false;
}

// ---- computer drivers -------------------------------------------------------------
extern "C" { void* g_count; }
static const int CARS = 8;
static void look_take();
extern "C" void __cdecl split_grid(unsigned char* game) {
    g_newRace = true; if (*(unsigned*)(game + GAME_MODE) == MODE_SPLIT) look_take();
    if (*(unsigned*)(game + GAME_MODE) != MODE_SPLIT || *(unsigned*)(game + GAME_RULES) == RULES_STUNT || setting(DRIVERS) < 1) return;
    int humans = 0; void* count = va(VA_COUNT); { int c = 1; unsigned char* d = game; asm volatile("call *%%eax" : "=a"(humans), "+c"(c), "+d"(d) : "0"(count) : "cc", "memory"); }
    int ai = setting(DRIVERS) < CARS - humans ? setting(DRIVERS) : CARS - humans; if (ai > 0) ((void(__stdcall*)(unsigned char*, int))va(VA_ADD_AI))(game, ai);
    static const int BOTS[] = { 1, 0, 3 };
    for (int i = humans; i < humans + ai; i++) *(int*)(game + GAME_UPGRADES + i * PLAYER_SIZE) = BOTS[setting(LEVEL)];
}
static void __stdcall load_handicap(unsigned char* race, void* a, void* b) {
    ((void(__stdcall*)(unsigned char*, void*, void*))va(VA_HANDICAP))(race, a, b);
    unsigned char* game = *(unsigned char**)va(VA_GAME); if (!game || *(unsigned*)(game + GAME_MODE) != MODE_SPLIT) return;
    set_handicap(race, setting(LEVEL));
    if (!setting(CATCH_UP) && *(unsigned*)(game + GAME_RULES) != RULES_DERBY) no_catch_up(race, setting(LEVEL));      // in a derby nobody has to catch up with anybody
}
extern "C" void count_players();
asm(".globl _count_players\n_count_players:\n"
    "  pushal\n  pushl %edx\n  call _split_grid\n  addl $4, %esp\n  popal\n"
    "  jmp *_g_count\n");

// ---- picture -----------------------------------------------------------------------
// The glow is worked out once per frame, for the whole screen, but is then drawn with the last player's
// view still set: the lower half gets the whole screen's glow squeezed into it, the upper half none.
static const unsigned VA_GLOW = 0x4cbb2c, VT_VIEWPORT = 0x30, VT_GLOW = 0x150, DEV_W = 0x8, DEV_H = 0xc, SCENE_VIEW = 0x1c0;   // call [edx+0x150]
static void split_view_all(unsigned char* dev, unsigned char* scene, int views) {
    if (views < 2) return;
    ((void(__thiscall*)(void*, int, int, int, int, int))*(void**)(*(unsigned char**)dev + VT_VIEWPORT))(dev, 0, 0, *(int*)(dev + DEV_W), *(int*)(dev + DEV_H), -1);
    *(int*)(scene + SCENE_VIEW) = -1;                       // no player's view is set now: the game sets each again
}

// Three players: the game's layout for four, with the third view in the middle and black on both sides of it.
static const unsigned VA_CALL_LAYOUT = 0x45cf1b, VA_LAYOUT = 0x470820, HOST_VIEWS = 0x30, HOST_VIEW = 0x34, VIEW_SIZE = 0x18, VA_SCREEN = 0x8da718;
static const unsigned VA_CALL_SPLIT_HUD = 0x4793ba, VA_SPLIT_HUD = 0x4c17e0, VA_D3D = 0x8da788, D3D_CLEAR = 43;   // called in mode 10 after everything else
extern "C" { void* g_layout; }
extern "C" void __cdecl split_three(unsigned char* host) {
    *(int*)(host + HOST_VIEWS) = 3; *(int*)(host + HOST_VIEW + 2 * VIEW_SIZE) = *(int*)(*(unsigned char**)va(VA_SCREEN) + DEV_W) / 4;
}
// Messages such as "off track" stand in the same two rows as position and lap. In a quarter of the screen there
// is no room between those: put the messages below. The one track map stands at the left edge, on the line
// between the views and so on the third view's position: lift it into the first view, and with three players
// put it on the black part.
struct Place { unsigned var; unsigned char op[2]; float move[PLAYERS + 1]; unsigned users[6]; };     // the game's number, how it is read, what to add with .. views
static const Place PLACES[] = {
    { 0x8dc6fc, { 0xD8, 0x05 }, { 0, 0, 0, 50, 50 }, { 0x4b9004, 0x4b90d3, 0x4b91ab, 0x4b934a, 0x4b964d, 0x4b97b6 } },
    { 0x8dc700, { 0xD8, 0x05 }, { 0, 0, 0, 50, 50 }, { 0x4b8f54, 0x4b9224, 0x4b9397, 0x4b9664, 0x4b98ab, 0x4b998b } },
    { 0x67ddb0, { 0xD8, 0x2D }, { 0, 0, -40, 120, -40 }, { 0x4c1878 } } };                           // the map's middle
static const int PLACE_N = sizeof PLACES / sizeof PLACES[0];
static float g_place[PLACE_N];
static int g_views = 1;
static float g_noteIn, g_rowDown;                               // see split_note.h: how far its message is in, 0 to 1; what the view being drawn has its messages lower for that
// With two views the second player's position stands at the bottom, clear of the map: "is it player 2?", three
// times (the word, the number, the bar behind them). With more views it goes to the top like everybody else's.
static const unsigned LOW_POSITION[] = { 0x4b9f49, 0x4ba095, 0x4b8d58 };
static void low_position(int views, bool race) {
    static unsigned char now = 2; unsigned char want = views > 2 || !race ? 0x7f : 2; if (want == now) return;
    for (unsigned a : LOW_POSITION) put(a, &now, &want, 1);
    now = want;
}
// The dark bars behind position, lap and the messages are measured with a screen of 640, but a wide screen has more
// (853 at 16:9), and with views side by side they run over the neighbour. Now they follow their view. On wide screens
// fo2_zoom.dll jumps out of the right one's routine (0x4bb572) and comes back behind the instruction that keeps the width of its
// body: the body gets what lies on the stack. That is the left one's width as long as nothing comes in between, but the calls
// below do. With two to four views the right one is therefore drawn with a copy of the game's routine without Zoom's jump; with
// one view, in every other race, panel.h repairs Zoom's piece.
static const unsigned VA_BAR[3] = { 0x4bb330, 0x4bb500, 0x4bb400 }, VA_CALL_BAR[3] = { 0x4b8d90, 0x4b8de0, 0x4b8e5e };     // left, right, middle
extern "C" { void* g_bar[3]; }
static void* clean_right_bar() {
    static const unsigned SIZE = 0xc0, TEST = 0x72, CALLS[] = { 0x48, 0xa4 }; static const unsigned char GAME[] = { 0x75, 0x3F, 0x0F, 0xB6, 0x47 };
    static void* made; if (made) return made;
    unsigned char* m = (unsigned char*)VirtualAlloc(NULL, SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE); if (!m) return made = va(VA_BAR[1]);
    memcpy(m, va(VA_BAR[1]), SIZE); memcpy(m + TEST, GAME, sizeof GAME);
    for (unsigned c : CALLS) *(int32_t*)(m + c + 1) += (int32_t)(va(VA_BAR[1]) - m);
    return made = m;
}
extern "C" void __cdecl split_bar(int which, float* a) {        // a: x, y, width, strength; behind them the caller's own numbers
    static bool asked; if (!asked) { asked = true; if (HMODULE zoom = GetModuleHandleA("fo2_zoom.dll")) whole_panel(zoom, logln); }      // Zoom is complete when the first bar is drawn
    if (which == 1) g_bar[1] = g_views < 2 ? (void*)va(VA_BAR[1]) : clean_right_bar();
    if (g_views < 2) return;
    float left = a[4 + 0x10 / 4], wide = a[4 + 0x2c / 4]; int pixels = *(const int*)(a + 4 + 0x68 / 4);                   // of the view, without its margin
    int full = *(int*)(*(unsigned char**)va(VA_SCREEN) + DEV_W) / (g_views > 2 ? 2 : 1); float margin = pixels > 0 ? (full - pixels) * 0.5f * wide / pixels : 0;
    if (which == 0) { a[0] = left - margin; a[2] -= a[0]; }
    if (which == 1) a[2] += left + wide - 640 + margin;
    if (which == 2) { a[0] += left + (wide - 640) / 2; a[1] += PLACES[0].move[g_views] + g_rowDown; }
}
extern "C" void bar_left(); extern "C" void bar_right(); extern "C" void bar_middle();
#define BAR(name, n) asm(".globl _" #name "\n_" #name ":\n  pushal\n  leal 0x24(%esp), %eax\n  pushl %eax\n  pushl $" #n "\n  call _split_bar\n  addl $8, %esp\n  popal\n  jmp *_g_bar+4*" #n "\n")
BAR(bar_left, 0); BAR(bar_right, 1); BAR(bar_middle, 2);
static bool own_bars() {
    void* mine[3] = { (void*)bar_left, (void*)bar_right, (void*)bar_middle }; bool ok = true;
    for (int i = 0; i < 3; i++) if (!is_call(VA_CALL_BAR[i], VA_BAR[i])) return false;
    if (*va(VA_BAR[1] + 0x48) != 0xE8 || *va(VA_BAR[1] + 0xa4) != 0xE8) return false;
    for (int i = 0; i < 3; i++) { g_bar[i] = va(VA_BAR[i]); ok &= put_call(VA_CALL_BAR[i], mine[i]); }
    return ok;
}
// The list of all drivers slides in from the left. While the time stands still (before the start, in the pause menu)
// it stays where it begins, beside its view: that is inside the neighbour's, with views side by side.
static const unsigned VA_CALL_LIST_OF_DRIVERS = 0x4ba2d9, VA_LIST_OF_DRIVERS = 0x4bd610;
static const unsigned LIST_IN = 0x44, LIST_TIME = 0x734, PLAYER_TIME = 0x3b0;       // how far it is in, 0 to 1
static void __stdcall list_of_drivers(unsigned char* view, unsigned char* player, float x, float y) {
    bool still = *(const int*)(player + PLAYER_TIME) == *(const int*)(view + LIST_TIME) || *(const unsigned*)(*(unsigned char**)va(VA_GAME) + GAME_STATE) < STATE_RUNS;
    if (g_views > 2 && still && *(const float*)(view + LIST_IN) <= 0) return;
    ((void(__stdcall*)(void*, void*, float, float))va(VA_LIST_OF_DRIVERS))(view, player, x, y);
}
static void copy_places() {                                     // every frame: the game loads them with the race
    const unsigned char* game = *(unsigned char**)va(VA_GAME); const unsigned char* host = game ? *(unsigned char* const*)(game + GAME_HOST) : NULL;
    int views = host && *(const unsigned*)(game + GAME_MODE) == MODE_SPLIT ? *(const int*)(host + HOST_VIEWS) : 1; if (views < 0 || views > PLAYERS) views = 1;
    for (int i = 0; i < PLACE_N; i++) g_place[i] = *(float*)va(PLACES[i].var) + PLACES[i].move[views];
    g_views = views; low_position(views, !game || *(const unsigned*)(game + GAME_RULES) != RULES_DERBY);
}
static bool own_places() {
    for (int pass = 0; pass < 2; pass++) for (int i = 0; i < PLACE_N; i++) {
        void *a = va(PLACES[i].var), *b = &g_place[i]; unsigned char was[6], is[6];
        memcpy(was, PLACES[i].op, 2); memcpy(is, PLACES[i].op, 2); memcpy(was + 2, &a, 4); memcpy(is + 2, &b, 4);
        for (unsigned u : PLACES[i].users) if (u) { if (!pass && memcmp(va(u), was, 6)) return false; if (pass) put(u, was, is, 6); }
    }
    return true;
}
extern "C" void lay_out();                                      // stands in for 0x470820: eax = views, ecx = host
asm(".globl _lay_out\n_lay_out:\n"
    "  cmpl $3, %eax\n  je 1f\n  jmp *_g_layout\n"
    "1:\n  movl $4, %eax\n  pushl %ecx\n  call *_g_layout\n  call _split_three\n  popl %ecx\n  ret\n");
#include "settings.h"
#include "split_look.h"
#include "split_note.h"
#include "split_blur.h"
extern "C" void __cdecl split_glow(unsigned char* dev, unsigned char* scene, int views) {
    bool split = views > 1 && views <= PLAYERS && *(const unsigned*)(*(unsigned char**)va(VA_GAME) + GAME_MODE) == MODE_SPLIT; static bool off;
    if (split || off) { *(float*)va(VA_BLUR_ALL) = split ? 0.0f : 1.0f; *(int*)va(VA_BLUR_PASSES) = split ? 0 : 2; off = split; }      // the game's own blur, see split_blur.h; every time, as the game sets both with its first picture
    split_view_all(dev, scene, views);
    ((void(__thiscall*)(void*))*(void**)(*(unsigned char**)dev + VT_GLOW))(dev);
    if (split) blur_views(dev, views);
}
extern "C" void draw_glow();
asm(".globl _draw_glow\n_draw_glow:\n"
    "  pushl %edi\n  pushl 8(%ebp)\n  pushl %esi\n  call _split_glow\n  addl $12, %esp\n  ret\n");
// With two players the game reads another list of views (splitcamera.ini, two of them) than with one: patched away, everybody
// has all of them. Which one a player had is kept for the next race. The game would also store it as the player's own
// choice for races alone: that number stays as it was.
static const unsigned VA_FEW_VIEWS = 0x4d6bcf, CAMERA_LISTS = 0x14, CAMERA_VIEW = 0x368, CAMERA_NOW = 0x360, VA_OWN_VIEW = 0x69c2a0;
static int g_view[PLAYERS], g_ownView = -1; static const unsigned char* g_viewHost;
static void keep_views(const unsigned char* host) {
    unsigned char* all = *(unsigned char**)va(VA_CAMERAS); unsigned char** view = all ? *(unsigned char***)(all + 4) : NULL; int n = *(const int*)(host + HOST_VIEWS); if (!view) return;
    static unsigned was; unsigned state = *(const unsigned*)(*(unsigned char**)va(VA_GAME) + GAME_STATE); bool first = host != g_viewHost || (state < STATE_RUNS && was >= STATE_RUNS); was = state;   // a new race, or "retry race"
    if (first) { clear_notes(); g_viewHost = host; memset(g_look, 0, sizeof g_look); g_ownView = g_ownView < 0 ? *(int*)va(VA_OWN_VIEW) : g_ownView; }
    for (int i = 0; i < n && i < PLAYERS; i++) {
        unsigned char* c = view[i] ? *(unsigned char**)(view[i] + VIEW_CAMERA) : NULL; unsigned char* list = c ? *(unsigned char**)(c + CAMERA_LISTS) : NULL; if (!list) continue;
        void** from = *(void***)(list + 0x10); int have = (int)(*(void***)(list + 0x14) - from); int& now = *(int*)(c + CAMERA_VIEW);
        if (first && g_view[i] < have) { now = g_view[i]; *(void**)(c + CAMERA_NOW) = from[now]; }
        g_view[i] = now;
    }
    *(int*)va(VA_OWN_VIEW) = g_ownView;
}
// The box "start the race" is drawn as a part of player 1's view. When anybody may press, it belongs in the middle
// of the screen, over all views.
static const unsigned VA_DRAW_BOX = 0x492cfa, VA_BOX = 0x495900;           // push offset
// The game makes every player with the same device, the one of the player's own profile, and gives them theirs when the
// start is confirmed. Until then that one stick would turn all the cameras.
static void own_devices(const unsigned char* host) {
    const unsigned char* game = *(unsigned char**)va(VA_GAME); unsigned char** human = *(unsigned char** const*)(host + HOST_HUMANS); if (!human) return;
    for (int p = 0; p < g_orderN && p < *(const int*)(host + HOST_VIEWS); p++) if (!((const int*)(game + GAME_TAKEN))[p] && human[p]) *(unsigned char**)(human[p] + HUMAN_DEVICE) = device(g_order[p]);
}
static bool g_box;
// The box is asked for at the end of one picture and drawn at the end of the next. If the last player presses OK in
// between, the game has already counted on to a player who does not exist, and takes the box away: nothing to draw then.
static const unsigned VA_HUD = 0x8da5e0, HUD_TURN = 0x24;
static bool somebodys_turn(const unsigned char* host) {
    const unsigned char* hud = *(unsigned char* const*)va(VA_HUD); unsigned char* const* human = *(unsigned char* const* const*)(host + HOST_HUMANS);
    unsigned char* const* end = *(unsigned char* const* const*)(host + HOST_HUMANS + 4); int turn = hud ? *(const int*)(hud + HUD_TURN) : -1;
    return human && turn >= 0 && turn < end - human && human[turn];
}
static void __cdecl start_box() { if (g_orderN) g_box = true; else ((void(__cdecl*)())va(VA_BOX))(); }
static void __cdecl split_hud() {
    const unsigned char* host = *(unsigned char**)(*(unsigned char**)va(VA_GAME) + GAME_HOST);
    if (host && *(const int*)(host + HOST_VIEWS) == 3) {
        const int* v = (const int*)(host + HOST_VIEW + 2 * VIEW_SIZE); int w = *(int*)(*(unsigned char**)va(VA_SCREEN) + DEV_W);
        LONG side[2][4] = { { 0, v[1], v[0], v[1] + v[3] }, { v[0] + v[2], v[1], w, v[1] + v[3] } };
        void* dev = *(void**)va(VA_D3D);
        ((long(__stdcall*)(void*, DWORD, const void*, DWORD, DWORD, float, DWORD))(*(void***)dev)[D3D_CLEAR])(dev, 2, side, 1, 0xff000000, 1.0f, 0);
    }
    if (host) { own_devices(host); keep_views(host); look_on(host); }
    ((void(__cdecl*)())va(VA_SPLIT_HUD))();
    if (host) draw_notes(host);
    bool box = g_box && host && somebodys_turn(host); g_box = false;
    if (box) {
        unsigned char* dev = *(unsigned char**)va(VA_SCREEN);
        int views = *(int*)(host + HOST_VIEWS) < PLAYERS ? *(int*)(host + HOST_VIEWS) : PLAYERS, whole[4] = { 0, 0, *(int*)(dev + DEV_W), *(int*)(dev + DEV_H) }, own[PLAYERS][4];   // the box asks for the view's rectangle
        for (int i = 0; i < views; i++) { int* v = (int*)(host + HOST_VIEW + i * VIEW_SIZE); memcpy(own[i], v, sizeof whole); memcpy(v, whole, sizeof whole); }
        ((void(__thiscall*)(void*, int, int, int, int, int))*(void**)(*(unsigned char**)dev + VT_VIEWPORT))(dev, 0, 0, *(int*)(dev + DEV_W), *(int*)(dev + DEV_H), -1);
        ((void(__cdecl*)())va(VA_BOX))();
        for (int i = 0; i < views; i++) memcpy((void*)(host + HOST_VIEW + i * VIEW_SIZE), own[i], sizeof whole);
    }
}

// "NAME / [OK] start the race": show the keys that count, not always the same one. If everybody has joined in the
// menu it is not one player's turn, so the name goes and the box looks like the one before a single race.
static const unsigned VA_CALL_PROMPT = 0x495a62, VA_PROMPT = 0x600322;
// The pictures of the console versions' buttons are all there. The word #LIVE# stands for one the PC game has no use for.
static const unsigned VA_ICON_PAD = 0x697b80; static const int ICON_A = 8, ICON_CROSS = 1;
static bool g_padIcon;
static bool is_sony(unsigned char* d) {
    IDirectInputDevice8A* dev = pad_driver(d); DIDEVICEINSTANCEA i; i.dwSize = sizeof i;
    return dev && dev->GetDeviceInfo(&i) >= 0 && LOWORD(i.guidProduct.Data1) == 0x054c;
}
extern "C" int __cdecl split_prompt(wchar_t* out, const wchar_t* fmt, const wchar_t* name, const wchar_t* ok, const wchar_t* text) {
    static wchar_t keys[64]; bool pad = false; keys[0] = 0;
    for (int i = 0; i < all_devices(); i++) {
        unsigned char* d = device(i); if (!may_press(i) || (is_pad(d) && pad)) continue;
        if (keys[0]) lstrcatW(keys, L" / ");
        if (is_pad(d)) { pad = true; if (g_padIcon) *(int*)va(VA_ICON_PAD) = is_sony(d) ? ICON_CROSS : ICON_A; lstrcatW(keys, g_padIcon ? L"#LIVE#" : L"[A]  "); }
        else if (d != g_kb) lstrcatW(keys, ok);
        else for (Key& k : g_keys) if (k.slot == (int)SLOT_OK) { wchar_t own[32] = L""; MultiByteToWideChar(CP_ACP, 0, k.text, -1, own, 32); lstrcatW(keys, L"["); lstrcatW(keys, own); lstrcatW(keys, L"]  "); }
    }
    if (keys[0]) ok = keys;
    if (g_orderN) return ((int(__cdecl*)(wchar_t*, const wchar_t*, const wchar_t*, const wchar_t*))va(VA_PROMPT))(out, L"%s%s", ok, text);
    return ((int(__cdecl*)(wchar_t*, const wchar_t*, const wchar_t*, const wchar_t*, const wchar_t*))va(VA_PROMPT))(out, fmt, name, ok, text);
}

// ---- the pictures of the cars -------------------------------------------------------
// One per car and paint, for the menu where the cars are chosen: data/menu/split/car_<car>_<paint>.dds in the archive
// fo2_split.bfs, which stays where Steam or the Mod Manager put it. The game opens its archives one after the other at
// the start; ours follows the last one. Nothing in it has the name of a game file.
static const DWORD PICTURES = 31141888;                               // the archive's size, to know the right one (scripts/split-cars.ps1)
static const unsigned VA_CALL_LIST = 0x520f79, VA_LIST = 0x520e10, VA_OPEN = 0x54c2a0;     // "open the archives in the list esi", "open archive eax"
static char g_pictures[MAX_PATH];
static bool find_pictures(HMODULE self) {
    char game[MAX_PATH], me[MAX_PATH], shop[64]; GetModuleFileNameA(NULL, game, MAX_PATH); GetModuleFileNameA(self, me, MAX_PATH);
    for (char* p : { game, me }) if (char* s = strrchr(p, '\\')) s[1] = 0;
    snprintf(shop, sizeof shop, "..\\..\\workshop\\content\\2990\\%s\\", ITEM);
    const char* const at[][2] = { { me, "" }, { game, shop }, { game, "mods\\fo2_split\\" } };
    for (auto& a : at) {
        char p[2 * MAX_PATH]; WIN32_FILE_ATTRIBUTE_DATA d; snprintf(p, sizeof p, "%s%sfo2_split.bfs", a[0], a[1]);
        if (GetFullPathNameA(p, MAX_PATH, g_pictures, NULL) && GetFileAttributesExA(g_pictures, GetFileExInfoStandard, &d) && !d.nFileSizeHigh && d.nFileSizeLow == PICTURES) return true;
    }
    return false;                                              // g_pictures: where the Mod Manager would have it
}
extern "C" { void* g_readList; void __cdecl open_pictures() {
    static bool done; if (done) return; done = true;
    void* open = va(VA_OPEN); const char* path = g_pictures; asm volatile("call *%1" : "+a"(path) : "r"(open) : "ecx", "edx", "cc", "memory");
} void read_list(); }
asm(".globl _read_list\n_read_list:\n"
    "    call *_g_readList\n    pushal\n    call _open_pictures\n    popal\n    ret\n");

// ---- the menus --------------------------------------------------------------------
// The texts the game does not have, in its languages (one byte per letter, so only letters of Western Europe). What
// else it can speak gets English.
static const char* word(const char* what) {
    static const char* const NAMES[] = { "local", "drivers", "level", "easy", "normal", "hard", "about drivers", "about level", "starts in", "about players", "missing", "winner", "leave series", "keyboard", "controller", "car", "paint", "pad keys", "arrow keys", "catch-up", "off", "on", "catch-up off", "catch-up on" };
    static const int N = sizeof NAMES / sizeof NAMES[0];
    static const struct { const wchar_t* back; const char* text[N]; } W[] = {
        { L"", { "LOCAL", "AI DRIVERS", "AI DIFFICULTY", "EASY", "NORMAL", "HARD", "How many cars the computer drives. There is room for eight cars in all.", "How fast the computer drives. Normal is how the game has it.", "STARTS IN %d", "How many people play on this PC.", "PLAYERS MISSING: %d", "WINNER:", "End the series? The points are lost.", "KEYBOARD", "CONTROLLER", "CAR", "PAINT", "D-PAD, PAINT ALSO WITH %s", "ARROW KEYS", "AI CATCH-UP", "OFF", "ON", "Off: they always drive at their own pace, wherever player 1 is.", "On: they get faster behind player 1 and slower far ahead. That is how the game has it." } },
        { L"ZURÜCK", { "LOKAL", "KI-FAHRER", "KI-ST\xc4RKE", "LEICHT", "NORMAL", "SCHWER", "So viele Wagen f\xe4hrt der Computer. Platz ist f\xfcr acht Wagen insgesamt.", "Wie schnell der Computer f\xe4hrt. Normal ist wie im Spiel vorgesehen.", "START IN %d", "So viele spielen an diesem PC.", "ES FEHLEN NOCH: %d", "SIEGER:", "Serie beenden? Die Punkte gehen verloren.", "TASTATUR", "CONTROLLER", "WAGEN", "LACK", "STEUERKREUZ, LACK AUCH MIT %s", "PFEILTASTEN", "KI-AUFHOLHILFE", "AUS", "AN", "Aus: Sie fahren immer ihr eigenes Tempo, egal, wo Spieler 1 ist.", "An: Hinter Spieler 1 werden sie schneller, weit davor langsamer. So ist es im Spiel vorgesehen." } },
        { L"RETOUR", { "LOCAL", "PILOTES IA", "NIVEAU IA", "FACILE", "NORMAL", "DIFFICILE", "Nombre de voitures conduites par l'ordinateur. Huit voitures au maximum en tout.", "Rapidit\xe9 des pilotes de l'ordinateur. Normal : comme le jeu le pr\xe9voit.", "D\xc9PART DANS %d", "Nombre de joueurs sur ce PC.", "JOUEURS MANQUANTS : %d", "VAINQUEUR :", "Arr\xea" "ter la s\xe9rie ? Les points seront perdus.", "CLAVIER", "MANETTE", "VOITURE", "PEINTURE", "CROIX, PEINTURE AUSSI AVEC %s", "FL\xc8" "CHES", "RATTRAPAGE IA", "NON", "OUI", "Non : ils roulent toujours \xe0 leur propre rythme, o\xf9 que soit le joueur 1.", "Oui : plus rapides derri\xe8re le joueur 1, plus lents loin devant. C'est ce que le jeu pr\xe9voit." } },
        { L"INDIETRO", { "LOCALE", "PILOTI IA", "LIVELLO IA", "FACILE", "NORMALE", "DIFFICILE", "Quante auto guida il computer. In tutto c'\xe8 posto per otto auto.", "Quanto \xe8 veloce il computer. Normale \xe8 come previsto dal gioco.", "VIA TRA %d", "Quanti giocano su questo PC.", "GIOCATORI MANCANTI: %d", "VINCITORE:", "Terminare la serie? I punti andranno persi.", "TASTIERA", "CONTROLLER", "AUTO", "VERNICE", "CROCE, VERNICE ANCHE CON %s", "FRECCE", "RECUPERO IA", "NO", "S\xcc", "No: guidano sempre al proprio ritmo, ovunque sia il giocatore 1.", "S\xec: pi\xf9 veloci dietro al giocatore 1, pi\xf9 lenti molto avanti. Cos\xec \xe8 previsto dal gioco." } },
        { L"VOLVER", { "LOCAL", "PILOTOS IA", "NIVEL IA", "F\xc1" "CIL", "NORMAL", "DIF\xcd" "CIL", "Cu\xe1ntos coches conduce el ordenador. Caben ocho coches en total.", "Lo r\xe1pido que conduce el ordenador. Normal es como lo tiene el juego.", "SALIDA EN %d", "Cu\xe1ntos juegan en este PC.", "FALTAN JUGADORES: %d", "GANADOR:", "\xbfTerminar la serie? Los puntos se perder\xe1n.", "TECLADO", "MANDO", "COCHE", "PINTURA", "CRUCETA, PINTURA TAMBI\xc9N CON %s", "FLECHAS", "RECUPERACI\xd3N IA", "NO", "S\xcd", "No: conducen siempre a su propio ritmo, est\xe9 donde est\xe9 el jugador 1.", "S\xed: m\xe1s r\xe1pidos detr\xe1s del jugador 1, m\xe1s lentos muy por delante. As\xed lo tiene el juego." } },
        { L"WSTECZ", { "LOKALNIE", "KIEROWCY SI", "POZIOM SI", "NISKI", "NORMALNY", "WYSOKI", "Ile aut prowadzi komputer. Razem jest miejsce na osiem aut.", "Jak szybki jest komputer.", "START ZA %d", "Ilu graczy gra na tym komputerze.", "BRAKUJE GRACZY: %d", "WYGRYWA:", "Koniec serii? To kasuje punkty.", "KLAWIATURA", "KONTROLER", "AUTO", "LAKIER", "D-PAD, LAKIER: %s", "KURSORY", "DOGANIANIE SI", "NIE", "TAK", "Nie: komputer jedzie zawsze swoim tempem.", "Tak: za graczem 1 jedzie szybciej, daleko przed nim wolniej." } },
        { L"VISSZA", { "HELYI", "ELLENFELEK", "SZINT", "ALACSONY", "K\xd6ZEPES", "MAGAS", "Ennyi aut\xf3t vezet a g\xe9p. \xd6sszesen nyolc aut\xf3nak van hely.", "Milyen gyors a g\xe9p.", "RAJT: %d", "Ennyien j\xe1tszanak ezen a g\xe9pen.", "HI\xc1NYZ\xd3 J\xc1T\xc9KOSOK: %d", "NYERTES:", "V\xe9ge a sorozatnak? A pontok elvesznek.", "KLAVIATURA", "KONTROLLER", "AUT\xd3", "FEST\xc9S", "D-PAD, FEST\xc9S: %s", "NYILAK", "FELZ\xc1RK\xd3Z\xc1S", "NEM", "IGEN", "Nem: a g\xe9p mindig a saj\xe1t temp\xf3j\xe1" "ban vezet.", "Igen: az 1. j\xe1t\xe9kos m\xf6g\xf6tt gyorsabb, messze el\xf6l lassabb." } } };
    const uint32_t* t = *(const uint32_t**)va(VA_TEXTS); const wchar_t* back = t && t[0] > TEXT_BACK ? (const wchar_t*)t[1 + 2 * TEXT_BACK] : NULL;
    auto* mine = &W[0]; if (back) for (auto& w : W) if (!wcscmp(back, w.back)) mine = &w;
    for (int i = 0; i < N; i++) if (!strcmp(what, NAMES[i])) return mine->text[i];
    return "";
}

// Where everybody joins and chooses at the same time, the menu needs to know which device a key came from. Numbers
// there: 0 the keyboard, 1 its second half, 2 to 5 the controllers.
enum { K_OK, K_BACK, K_LEFT, K_RIGHT, K_UP, K_DOWN, K_LB, K_RB, K_N, K_DELETE = K_N };
static const int WHO_HALF = 1, WHO_PAD = 2, WHO_N = WHO_PAD + PLAYERS;
static unsigned char* pad_number(int n) { for (int i = 0; i < all_devices(); i++) if (is_pad(device(i)) && !n--) return device(i); return NULL; }
static int pad_held(unsigned char* d, int was = 0) {              // a bit per key. was: the same the last time; a stick that trembles about the point where it counts is one press
    IDirectInputDevice8A* dev = pad_driver(d); if (!dev) return 0;
    DIJOYSTATE2 j; dev->Poll(); if (dev->GetDeviceState(sizeof j, &j) < 0) { dev->Acquire(); if (dev->GetDeviceState(sizeof j, &j) < 0) return 0; }
    bool sony = is_sony(d); int m = 0;
    if (j.rgbButtons[sony ? 1 : 0] & 0x80) m |= 1 << K_OK;
    if (j.rgbButtons[sony ? 2 : 1] & 0x80) m |= 1 << K_BACK;
    if (j.rgbButtons[sony ? 0 : 2] & 0x80) m |= 1 << K_DELETE;     // square, X
    if (j.rgbButtons[4] & 0x80) m |= 1 << K_LB;
    if (j.rgbButtons[5] & 0x80) m |= 1 << K_RB;
    if (LOWORD(j.rgdwPOV[0]) != 0xffff) { static const int WAY[] = { K_UP, K_RIGHT, K_DOWN, K_LEFT }; m |= 1 << WAY[(j.rgdwPOV[0] + 4500) / 9000 % 4]; }
    else { long x = j.lX, y = j.lY, least = was & (1 << K_LEFT | 1 << K_RIGHT | 1 << K_UP | 1 << K_DOWN) ? 4000 : 6000; if (labs(x) > least || labs(y) > least) m |= 1 << (labs(x) > labs(y) ? (x < 0 ? K_LEFT : K_RIGHT) : (y < 0 ? K_UP : K_DOWN)); }     // the game sets -10000 to 10000
    return m;
}
static bool in_front() { DWORD p = 0; GetWindowThreadProcessId(GetForegroundWindow(), &p); return p == GetCurrentProcessId(); }
static const char* new_keys(bool start) {                       // "2:ok 0:left ": what was pressed since the last time
    static const char* const NAME[] = { "ok", "back", "left", "right", "up", "down", "lb", "rb" };
    static const int MAIN[][2] = { { VK_RETURN, 0 }, { VK_ESCAPE, VK_BACK }, { VK_LEFT, 0 }, { VK_RIGHT, 0 }, { VK_UP, 0 }, { VK_DOWN, 0 }, {}, {} }, HALF[] = { SLOT_OK, 0, 0xc, 0xd, 0xa, 0xb, -1, -1 };
    static int was[PLAYERS]; static DWORD again[WHO_N]; static Typed typed; static char out[256];
    DWORD now = GetTickCount(); int got[WHO_N][K_N] = {}, held[WHO_N] = {};                  // each device by itself: how often, and what is held
    for (int p = 0; p < PLAYERS; p++) {
        unsigned char* d = pad_number(p); int is = d ? pad_held(d, was[p]) & ~(1 << K_DELETE) : 0;
        for (int k = 0; k < K_N; k++) got[WHO_PAD + p][k] = (is & ~was[p]) >> k & 1;
        held[WHO_PAD + p] = was[p] = is;
    }
    out[0] = 0; if (!in_front()) memset(g_down, 0, sizeof g_down);                            // let go somewhere else
    if (start) { typed.skip(); for (DWORD& a : again) a = now + 400; return out; }
    for (int k = 0; k < K_N; k++) {
        int own = 0; for (Key& q : g_keys) if (q.slot == HALF[k]) own = q.vk;
        if (own) { got[WHO_HALF][k] = typed.take(own); held[WHO_HALF] |= g_down[0][own] << k; }
        for (int vk : MAIN[k]) {
            bool mine = vk; for (Key& q : g_keys) for (int s : HALF) if (q.slot == s && q.vk == vk) mine = false;
            if (mine) { got[0][k] += typed.take(vk); held[0] |= g_down[0][vk] << k; }
        }
    }
    int n = 0;
    for (int w = 0; w < WHO_N; w++) {
        bool any = false; for (int g : got[w]) any |= g; int ways = held[w] & ~(1 << K_OK | 1 << K_BACK);
        if (any || !ways) again[w] = now + 400;
        else if ((int)(now - again[w]) >= 0) { for (int k = 0; k < K_N; k++) got[w][k] = ways >> k & 1; again[w] = now + 140; }     // held: goes on by itself
        for (int k = 0; k < K_N; k++) for (int i = 0; i < got[w][k] && n < 240; i++) n += snprintf(out + n, sizeof out - n, "%d:%s ", w, NAME[k]);
    }
    return out;
}
static bool delete_pressed() {                                 // on a controller, since the last time. fo2_zoom.dll makes no key out of this button
    static bool was; bool is = false; for (int p = 0; p < PLAYERS; p++) if (unsigned char* d = pad_number(p)) is |= pad_held(d) >> K_DELETE & 1;
    bool fresh = is && !was; was = is; return fresh;
}
static const char* half_ok() { for (Key& k : g_keys) if (k.slot == (int)SLOT_OK) return k.text; return ""; }

static const char* half_ways() {                               // "W A S D", as set in fo2_split.txt
    static char out[80]; int n = 0; out[0] = 0;
    for (int slot : { 0xa, 0xc, 0xb, 0xd }) for (Key& k : g_keys) if (k.slot == slot) n += k.text[0] ? snprintf(out + n, sizeof out - n, n ? " %s" : "%s", k.text) : snprintf(out + n, sizeof out - n, n ? " %c" : "%c", k.vk);
    return out;
}
static const char* shoulders() { for (int p = 0; p < PLAYERS; p++) if (unsigned char* d = pad_number(p)) if (!is_sony(d)) return "LB / RB"; return "L1 / R1"; }

static const char* hand() {                                   // what was used last: "keys", "xbox" or "sony"
    static const char* const WHAT[] = { "keys", "xbox", "sony" }; static int now; static DWORD at; static Typed typed; bool used[3] = {};
    g_padKeys = pad_number(0); g_pageAt = GetTickCount();     // asked in every picture on every page of these menus
    for (int p = 0; p < PLAYERS; p++) if (unsigned char* d = pad_number(p)) if (pad_held(d)) used[is_sony(d) ? 2 : 1] = true;
    for (int vk : { VK_RETURN, VK_ESCAPE, VK_BACK, VK_LEFT, VK_RIGHT, VK_UP, VK_DOWN }) if (typed.take(vk)) used[0] = true;
    if (used[now]) at = GetTickCount();
    else for (int i = 0; i < 3; i++) if (used[i] && GetTickCount() - at > 1000) { now = i; at = GetTickCount(); break; }     // two at the same time: it stays, instead of going back and forth
    return WHAT[now];
}

static int g_players = 2;                                      // how many can play
static char g_kept[256], g_series[160], g_cup[160];            // who played last, how the series of races stands, the tracks of the cup: the menus are built anew after a race
// The menu after a race has "repeat race" marked, and the way to another track is the last one, "back to menu": whoever only
// presses OK stays on the same track. In a career race the game marks the last one; here too, and it says what it does.
static const unsigned VA_CALL_LAST = 0x493324, VA_ADD_ITEM = 0x491230, VA_MARKED = 0x8dbe40, VA_ITEMS = 0x8dc0c4, TEXT_SELECT_RACE = 445, TEXT_CONTINUE = 540;
extern "C" { void* g_addItem; }
static bool split_race() { const unsigned char* game = *(unsigned char**)va(VA_GAME); return game && *(const unsigned*)(game + GAME_MODE) == MODE_SPLIT; }
extern "C" const wchar_t* __cdecl last_text(const wchar_t* was) {          // only asked for when the race is over
    const uint32_t* t = *(const uint32_t**)va(VA_TEXTS); unsigned n = g_series[0] ? TEXT_CONTINUE : TEXT_SELECT_RACE;
    return split_race() && t && t[0] > n ? (const wchar_t*)t[1 + 2 * n] : was;
}
extern "C" void __cdecl mark_last() { if (split_race()) *(int*)va(VA_MARKED) = *(int*)va(VA_ITEMS) - 1; }
extern "C" void last_item();                                    // stands in for 0x491230: ecx = text, edx = what it does, edi = menu, (picture, its number)
asm(".globl _last_item\n_last_item:\n"
    "  pushl %edx\n  pushl %ecx\n  call _last_text\n  popl %ecx\n  popl %edx\n  movl %eax, %ecx\n"
    "  pushl 8(%esp)\n  pushl 8(%esp)\n  call *_g_addItem\n  call _mark_last\n  ret $8\n");

// What the menu script asks for: FO2Split(what [, more]) -> a text
static int __cdecl lua_split(lua_State* L) {
    int args = lua_gettop(L); const char* s = args ? lua_tostring(L, 1) : NULL; const char* a = args > 1 ? lua_tostring(L, 2) : NULL; if (!s) s = ""; if (!a) a = "";
    char t[128] = ""; const char* r = t;
    if (!strcmp(s, "text")) r = word(a);
    else if (!strcmp(s, "get") || !strcmp(s, "set")) {
        for (Setting& q : g_set) if (!strcmp(a, q.menu)) {
            const char* v = *s == 's' && args > 2 ? lua_tostring(L, 3) : NULL; if (v && atoi(v) >= 0 && atoi(v) <= q.most) q.value = atoi(v);
            snprintf(t, sizeof t, "%d", q.value);
        }
    }
    else if (!strcmp(s, "save")) save_settings();
    else if (!strcmp(s, "keys")) r = new_keys(*a);
    else if (!strcmp(s, "clock")) snprintf(t, sizeof t, "%lu", GetTickCount() & 0xffffff);
    else if (!strcmp(s, "device")) { int w = atoi(a); if (w < WHO_PAD) snprintf(t, sizeof t, w == WHO_HALF ? "%s 2" : "%s", word("keyboard")); else snprintf(t, sizeof t, "%s %d", word("controller"), w - WHO_PAD + 1); }
    else if (!strcmp(s, "half")) r = half_ok();
    else if (!strcmp(s, "load")) load_textures();
    else if (!strcmp(s, "free")) free_texture(a);
    else if (!strcmp(s, "half ways")) r = half_ways();
    else if (!strcmp(s, "shoulders")) r = shoulders();
    else if (!strcmp(s, "hand")) r = hand();
    else if (!strcmp(s, "pad count")) { int n = 0; while (n < PLAYERS && pad_number(n)) n++; snprintf(t, sizeof t, "%d", n); }
    else if (!strcmp(s, "max")) r = g_players > 2 ? "4" : "2";
    else if (!strcmp(s, "keep")) { snprintf(g_kept, sizeof g_kept, "%s", a); logln("race: %s", g_kept); }
    else if (!strcmp(s, "kept")) r = g_kept;
    else if (!strcmp(s, "series")) { if (args > 1) snprintf(g_series, sizeof g_series, "%s", a); r = g_series; }
    else if (!strcmp(s, "cup")) { if (args > 1) snprintf(g_cup, sizeof g_cup, "%s", a); r = g_cup; }
    else if (!strcmp(s, "delete")) r = delete_pressed() ? "1" : "";
    else if (!strcmp(s, "log")) logln("%s", a);
    else if (!strcmp(s, "pads")) find_pads();
    else if (!strcmp(s, "on")) split_on(a);
    lua_pushstring(L, r); return 1;
}
static void after_menu(lua_State* L) {                         // main.bed has run
    look_off();
    if (g_ownView >= 0) *(int*)va(VA_OWN_VIEW) = g_ownView;
    g_ownView = -1; g_viewHost = NULL;
    split_off(); more_channels(false);
    lua_register(L, "FO2Split", lua_split); pictures_for(L);
    char err[300]; static bool said;
    if (!lua_run(L, "@fo2_split", MENU_SCRIPT, err, sizeof err)) { logln("menu: %s", err); if (!said) { said = true; tell("fo2_split.asi: split screen stays off, the game's menus are not the ones it needs.\n\nA mod may have changed them. Switch the other mods off in the Mod Manager and try again."); } }
    else {
        if (!pictures_work()) { if (!said) logln("no pictures in the list of a cup: other code than expected"); }
        else if (!lua_run(L, "@fo2_split_cup", "pictures_in_cup(FO2SplitCup)", err, sizeof err, MAP_PICTURES)) logln("no pictures in the list of a cup (%s)", err);
        if (!said) { said = true; logln("menu: Multiplayer has Local"); }
    }
    p26::page(L, "split");
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(inst);
        if (update_runs(inst, ITEM)) return TRUE;              // the Workshop folder has a newer version
        update_folder(inst, g_dir);
        char log[MAX_PATH]; snprintf(log, sizeof log, "%sfo2_split.log", g_dir); DeleteFileA(log);
        // the checked places: the call that counts the players, the start of "add computer drivers", the lock (cmp [edx+8],2; jae)
        static const unsigned char AI[] = { 0x8B, 0x54, 0x24, 0x04, 0x56, 0x8B, 0xB2, 0xAC, 0x04, 0x00, 0x00 }, LOCK[] = { 0x83, 0x7A, 0x08, 0x02, 0x73, 0x33 };
        if (!is_call(VA_CALL_COUNT, VA_COUNT) || memcmp(va(VA_ADD_AI), AI, sizeof AI) || memcmp(va(0x4947c4), LOCK, sizeof LOCK)) { logln("other game build: nothing changed"); tell("fo2_split.asi: split screen stays off, it needs the Steam version of FlatOut 2 as it is today."); return TRUE; }
        g_readList = va(VA_LIST);
        if (!find_pictures(inst)) { logln("%s is missing: nothing changed", g_pictures); tell_missing("fo2_split.asi", g_pictures); return TRUE; }
        if (!is_call(VA_CALL_LIST, VA_LIST) || !put_call(VA_CALL_LIST, (void*)read_list)) { logln("could not reach the archives: nothing changed"); return TRUE; }
        read_settings(); for (Setting& s : g_set) s.saved = s.value;
        if (g_oldLines) { g_set[LAPS].saved = -1; save_settings(); }
        g_count = va(VA_COUNT);
        if (!take_main(NULL, after_menu)) { logln("could not reach the menus: nothing changed"); return TRUE; }
        p26::start(g_page, 1, g_dir, logln);
        if (!put_call(VA_CALL_COUNT, (void*)count_players)) logln("no computer drivers: could not change the game's code");
        if (!is_call(VA_CALL_HANDICAP, VA_HANDICAP) || !put_call(VA_CALL_HANDICAP, (void*)load_handicap)) logln("difficulty only changes the upgrades: could not change the game's code");
        static const unsigned char GLOW[] = { 0xFF, 0x92, 0x50, 0x01, 0x00, 0x00 }; unsigned char call[6] = { 0xE8, 0, 0, 0, 0, 0x90 };
        *(int32_t*)(call + 1) = (int32_t)((unsigned char*)draw_glow - va(VA_GLOW + 5));
        if (!put(VA_GLOW, GLOW, call, sizeof call)) logln("glow only in the lower half: could not change the game's code");
        if (!own_hook()) logln("keyboard and controllers may be mixed up in the menus: could not change the game's code");
        g_anyPressed = va(VA_ANY_PRESSED);
        if (!is_call(VA_CALL_OK, VA_ANY_PRESSED) || !put_call(VA_CALL_OK, (void*)press_ok)) logln("controllers may be mixed up before the race: could not change the game's code");
        static const unsigned char LIVE[] = { 7, 0, 0, 0, 7, 0, 0, 0 }; g_padIcon = !memcmp(va(VA_ICON_PAD), LIVE, sizeof LIVE);
        if (!is_call(VA_CALL_CLAIM, VA_IS_FREE) || !is_call(VA_CALL_GIVE, VA_GIVE) || !put_call(VA_CALL_CLAIM, (void*)may_claim) || !put_call(VA_CALL_GIVE, (void*)give_device)) logln("no controllers before the race: could not change the game's code");
        g_canMore = all_pads(); g_layout = va(VA_LAYOUT);
        if (!g_canMore) logln("two controllers at most: could not change the game's code");
        if (is_call(VA_CALL_LAYOUT, VA_LAYOUT) && is_call(VA_CALL_SPLIT_HUD, VA_SPLIT_HUD) && put_call(VA_CALL_LAYOUT, (void*)lay_out) && put_call(VA_CALL_SPLIT_HUD, (void*)split_hud)) { g_players = PLAYERS; if (!g_canMore || !own_places() || !own_bars()) logln("messages and map stay where they are: could not change the game's code"); }
        else logln("two players at most: could not change the game's code");
        if (g_players > 2 && !own_notes()) logln("messages about wrecked cars stay in every view: could not change the game's code");
        static const unsigned char FEW[] = { 0x75, 0x0C }, ALL_VIEWS[] = { 0xEB, 0x0C };
        if (!put(VA_FEW_VIEWS, FEW, ALL_VIEWS, 2)) logln("two camera views for two players: could not change the game's code");
        static const unsigned char SOUNDS[] = { 0x83, 0xF8, 0x02, 0x7E, 0x05, 0xC6, 0x44, 0x24, 0x0E, 0x00 }; unsigned char own[10] = { 0xE8, 0, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90 };
        *(int32_t*)(own + 1) = (int32_t)((unsigned char*)car_sounds - va(VA_ALL_SOUNDS + 5));
        static const unsigned char SIXTY_FOUR[] = { 0x6A, 0x40, 0x52, 0xE8 }, MORE[] = { 0x6A, 0x7F, 0x52, 0xE8 };
        if (!is_call(VA_CALL_STOP[0], VA_STOP_ALL) || !is_call(VA_CALL_STOP[1], VA_STOP_ALL) || !put_call(VA_CALL_STOP[0], (void*)stop_all) || !put_call(VA_CALL_STOP[1], (void*)stop_all) || !put(VA_CHANNELS, SIXTY_FOUR, MORE, sizeof MORE) || !put(VA_ALL_SOUNDS, SOUNDS, own, sizeof own)) logln("no nitro sound with three or four players: could not change the game's code");
        if (!is_call(VA_CALL_LIST_OF_DRIVERS, VA_LIST_OF_DRIVERS) || !put_call(VA_CALL_LIST_OF_DRIVERS, (void*)list_of_drivers)) logln("the drivers' names stay on the screen while the race waits");
        if (!is_call(VA_CALL_PROMPT, VA_PROMPT) || !put_call(VA_CALL_PROMPT, (void*)split_prompt)) logln("start prompt left as it is: could not change the game's code");
        g_addItem = va(VA_ADD_ITEM);
        if (!is_call(VA_CALL_LAST, VA_ADD_ITEM) || !put_call(VA_CALL_LAST, (void*)last_item)) logln("the menu after a race stays as it is: could not change the game's code");
        unsigned char box[5] = { 0x68 }, my_box[5] = { 0x68 }; void *theirs = va(VA_BOX), *mine = (void*)start_box; memcpy(box + 1, &theirs, 4); memcpy(my_box + 1, &mine, 4);
        if (va(VA_CALL_SPLIT_HUD + 5) + *(int32_t*)va(VA_CALL_SPLIT_HUD + 1) != (unsigned char*)split_hud || !put(VA_DRAW_BOX, box, my_box, 5)) logln("the start prompt stays in the first view");
    }
    return TRUE;
}
