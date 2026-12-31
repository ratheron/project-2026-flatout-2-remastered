// The small letters of the menus and those of the race display share one picture (in fo2_menu.asi)
//
// FontSmall and FontTiny come from two pictures of 17 MB each. They are the same in every pixel but for the colour: FontTiny's is white, the other
// has a faint green tone. So the plugin lets FontSmall's picture use FontTiny's texture as soon as both are loaded, gives its own back, and
// draws FontSmall with that tone: the letters look as before. (Naming the same file twice in fonts.bed is not the same: the game then
// makes one font of the two, and the tone would also be in the race display.) Only with these two files; with others, or without the
// plugin, everything stays as it is. Nothing in the archives changes.
#pragma once
#include <windows.h>
#include <stdio.h>
#include <string.h>

namespace onefont {
static const unsigned LOAD = 0x54e584, TEXT = 0x54f050;       // in "read a font" (0x54e570): the call that loads its picture (method 0x104 of the renderer: 0, name, flags); the one function that draws a text
static const unsigned PICTURES = 0x69d8e0, FIRST = 0x69d8e4;    // the game's list of all pictures: its end, its first entry (+4 the next, +8 the picture)
static const unsigned REFS = 4, NAME = 0x20, NAME_ROOM = 0x34, WIDTH = 0x38, HEIGHT = 0x3c, BYTES = 0x4c, TEXTURE = 0x50, POOL = 0x58;   // a picture
static const char SMALL[] = "p2026_TradeGothic_LT_Bugbear_14.tga", TINY[] = "p2026_TradeGothic_LT_Bugbear_14_hud.tga";
static const unsigned RED = 233, GREEN = 244, BLUE = 233;       // the tone as the graphics card shows it, of 255
static char *g_small, *g_tiny; static IUnknown* g_both; static void (*g_log)(const char*, ...);
typedef void (__fastcall* text_t)(unsigned* font, int, float x, float y, int, int, const wchar_t* text); static text_t g_text;
typedef char* (__fastcall* load_t)(void* renderer, int, int, const char* name, unsigned flags);

static IUnknown*& texture(char* p) { return *(IUnknown**)(p + TEXTURE); }
static unsigned& at(char* p, unsigned o) { return *(unsigned*)(p + o); }
static bool ends(const char* s, const char* end) { size_t a = strlen(s), b = strlen(end); return a >= b && !strcmp(s + a - b, end); }
static bool alive(char* p) {                                   // is it still in the game's list?
    int n = 0; for (char* e = *(char**)FIRST; e && e != (char*)PICTURES && n < 20000; e = *(char**)(e + 4), n++) if (*(char**)(e + 8) == p) return true;
    return false;
}
static char* __fastcall load(char** renderer, int, int zero, const char* name, unsigned flags) {
    char* p = ((load_t)*(void**)(*renderer + 0x104))(renderer, 0, zero, name, flags);
    if (p && (p == g_small || p == g_tiny)) { if (p == g_small) g_small = NULL; if (p == g_tiny) g_tiny = NULL; }     // an address used again
    if (!p || !name) return p;
    if (ends(name, SMALL)) g_small = p; else if (ends(name, TINY)) g_tiny = p; else return p;
    if (!g_small || !g_tiny || !alive(g_small) || !alive(g_tiny) || !texture(g_small) || !texture(g_tiny) || texture(g_small) == texture(g_tiny)) return p;
    if (at(g_small, WIDTH) != at(g_tiny, WIDTH) || at(g_small, HEIGHT) != at(g_tiny, HEIGHT) || at(g_small, BYTES) != at(g_tiny, BYTES) || at(g_small, POOL) != at(g_tiny, POOL)) { g_log("small letters: the two pictures differ, both stay"); return p; }
    IUnknown *own = texture(g_small), *shared = texture(g_tiny); shared->AddRef(); texture(g_small) = g_both = shared; unsigned left = own->Release(); g_log("small letters: one picture for the menus and the race display, %.0f MB less%s", left ? 0.0 : at(g_tiny, BYTES) / 1048576.0, left ? " (the other is still in use)" : "");
    return p;
}
static bool toned(unsigned* font) { char** look = *(char***)font; return g_small && look && *look == g_small && g_both && texture(g_small) == g_both; }
static unsigned tone(unsigned c) { return (c & 0xff000000) | ((c >> 16 & 255) * RED + 127) / 255 << 16 | ((c >> 8 & 255) * GREEN + 127) / 255 << 8 | ((c & 255) * BLUE + 127) / 255; }
static void __fastcall draw(unsigned* font, int, float x, float y, int a, int b, const wchar_t* text) {
    if (!toned(font)) { g_text(font, 0, x, y, a, b, text); return; }
    unsigned was = font[1], now = tone(was); font[1] = now; g_text(font, 0, x, y, a, b, text); if (font[1] == now) font[1] = was;
}
static void start(void (*log)(const char*, ...)) {
    static const unsigned char head[5] = { 0x83,0xec,0x34,0x53,0x55 }, call[] = { 0x6a,0x26, 0x52, 0x33,0xff, 0x57, 0xff,0x90,0x04,0x01,0x00,0x00, 0x57, 0x57, 0x8b,0xd8 }; unsigned char *t = (unsigned char*)TEXT, *c = (unsigned char*)LOAD; DWORD old, old2; g_log = log;
    if (GetModuleHandleA(NULL) != (HMODULE)0x400000 || memcmp(c - 6, call, sizeof call) || memcmp(t, head, sizeof head)) { log("small letters: another version of the game or another plugin's change, left alone"); return; }
    unsigned char* mine = (unsigned char*)VirtualAlloc(NULL, 32, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE); if (!mine) return;
    if (!VirtualProtect(t, 5, PAGE_EXECUTE_READWRITE, &old)) return;
    if (!VirtualProtect(c, 6, PAGE_EXECUTE_READWRITE, &old2)) { VirtualProtect(t, 5, old, &old); return; }
    memcpy(mine, t, 5); mine[5] = 0xE9; *(int*)(mine + 6) = (int)((t + 5) - (mine + 10)); g_text = (text_t)mine;
    t[0] = 0xE9; *(int*)(t + 1) = (int)((unsigned char*)draw - (t + 5)); VirtualProtect(t, 5, old, &old);
    c[0] = 0xE8; *(int*)(c + 1) = (int)((unsigned char*)load - (c + 5)); c[5] = 0x90; VirtualProtect(c, 6, old2, &old2); FlushInstructionCache(GetCurrentProcess(), NULL, 0);
}
}
