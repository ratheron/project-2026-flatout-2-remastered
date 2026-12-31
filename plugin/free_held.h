// Pictures of the race before, let go when the next loading begins (in fo2_menu.asi and others; the newest copy does the work)
//
// At the end of a race the game gives its pictures back. But each of its shaders (D3DX effects) still holds the last pictures that were
// set in it, up to four, through the menus and the whole next loading: only the first drawing with other pictures lets them go. That is 50 to 120 MB
// of 2 GB, at the worst moment. When a loading screen opens, this takes the pictures out of all shaders and clears the game's own
// note of them, so that the game sets the right ones at the next drawing, as it does with a new shader.
//
// Several plugins may bring this file, also in different versions. They share one small piece of memory: the first one changes the one
// call in the game, and that call always runs the newest copy only. The layout of Shared must therefore never change.
#pragma once
#include <windows.h>
#include <stdio.h>
#include <string.h>
#ifndef HELD_VERSION
#define HELD_VERSION 1
#endif

namespace held {
struct Shared { LONG magic, version; void (__cdecl* volatile act)(); volatile LONG loadings; };
static const LONG MAGIC = 0x444c4548;                          // "HELD"
static const unsigned OPEN = 0x57cc6b, SCREEN = 0x551c90;       // the call in "open the loading screen" (0x57cb80), and what it calls: reads the picture
static const unsigned RENDERER = 0x8da718, FIRST = 0x46c, BEHIND = 0x470;      // -> renderer; in it the list of all shaders
static const unsigned MASK = 0x50, EFFECT = 0x54, NOTE = 0x58, HANDLE_ = 0x68, SET_TEXTURE = 0xd0;     // a shader: which of the four it has, its effect, the last four set, their names in the effect
static Shared* g_shared; static void (*g_log)(const char*, ...);
extern "C" { void* g_held_screen; }

// is there memory of the game at p that can be read (or: a function that can run)?
static bool there(const void* p, size_t n, bool code = false) {
    MEMORY_BASIC_INFORMATION m; if ((size_t)p < 0x10000 || (!code && ((size_t)p & 3)) || !VirtualQuery(p, &m, sizeof m) || m.State != MEM_COMMIT || (m.Protect & (PAGE_GUARD | PAGE_NOACCESS))) return false;
    return (code ? (m.Protect & 0xF0) != 0 && m.Type == MEM_IMAGE : true) && (const char*)p + n <= (const char*)m.BaseAddress + m.RegionSize;
}
typedef HRESULT (__stdcall* set_texture_t)(void* effect, const char* name, void* picture);

static void __cdecl act() {
    const char* why = NULL; int shaders = 0, slots = 0, skipped = 0;
    unsigned char* r = there((void*)RENDERER, 4) ? *(unsigned char**)RENDERER : NULL;
    if (!there(r, BEHIND + 4)) why = "no renderer";
    else {
        unsigned char **a = *(unsigned char***)(r + FIRST), **b = *(unsigned char***)(r + BEHIND);
        if (a == b) why = "no shaders"; else if (b < a || b - a > 4096 || !there(a, (char*)b - (char*)a)) why = "the list of shaders looks different";
        else for (; a < b; a++) {
            unsigned char* s = *a; shaders++;
            if (!there(s, HANDLE_ + 16)) { skipped++; continue; }
            void* e = *(void**)(s + EFFECT); unsigned mask = *(unsigned*)(s + MASK) & 15; if (!e || !mask) continue;
            if (!there(e, 4) || !there(*(void**)e, SET_TEXTURE + 4) || !there(*(void**)(*(char**)e + SET_TEXTURE), 1, true)) { skipped++; continue; }
            for (int i = 0; i < 4; i++) {
                void** note = (void**)(s + NOTE) + i; const char* name = ((const char**)(s + HANDLE_))[i];
                if (!(mask >> i & 1) || !*note || !name) continue;
                if (SUCCEEDED((*(set_texture_t*)(*(char**)e + SET_TEXTURE))(e, name, NULL))) { *note = NULL; slots++; }
            }
        }
    }
    if (g_log) { if (why) g_log("pictures of the race before: %s, nothing done", why); else g_log("pictures of the race before: %d let go, %d shaders%s", slots, shaders, skipped ? ", some left alone" : ""); }
}
extern "C" __attribute__((force_align_arg_pointer)) void __cdecl held_go() { Shared* s = g_shared; if (!s) return; InterlockedIncrement(&s->loadings); void (__cdecl* f)() = s->act; if (f) f(); }
asm(".globl _held_open\n_held_open:\n  pushfl\n  pushal\n  cld\n  call _held_go\n  popal\n  popfl\n  jmp *_g_held_screen\n");
extern "C" void held_open();

static bool same(unsigned va, const unsigned char* b, size_t n) { return there((void*)va, n, true) && !memcmp((void*)va, b, n); }
static bool known_game() {                                      // the places the numbers above come from
    static const unsigned char open[] = { 0x6a,0x08,0xe8,0x6e,0x69,0x08,0x00,0x83,0xc4,0x04,0x3b,0xc5,0x74,0x0b,0x6a,0x01,0x57,0x50,0xe8 }, after[] = { 0xeb,0x02,0x33,0xc0,0x89,0x86,0x14,0x02,0x00,0x00 },
        slot1[] = { 0x8b,0x4c,0x24,0x14,0x3b,0x4b,0x58,0x74,0x17,0xf6,0x43,0x50,0x01,0x74,0x11,0x8b,0x43,0x54,0x8b,0x10,0x51,0x8b,0x4b,0x68,0x51,0x50,0xff,0x92,0xd0,0x00,0x00,0x00 },
        slot4[] = { 0x3b,0x7b,0x64,0x74,0x17,0xf6,0x43,0x50,0x08,0x74,0x11,0x8b,0x4b,0x74,0x8b,0x43,0x54,0x8b,0x10,0x57,0x51,0x50,0xff,0x92,0xd0,0x00,0x00,0x00 },
        note[] = { 0x8b,0x44,0x24,0x18,0x8b,0xb3,0x84,0x00,0x00,0x00,0x8b,0x54,0x24,0x14,0x8b,0x4c,0x24,0x1c,0x89,0x43,0x5c,0x39,0x35,0xb8,0xa7,0x8d,0x00,0x89,0x53,0x58,0x89,0x4b,0x60,0x89,0x7b,0x64 },
        list[] = { 0x89,0x9e,0x74,0x04,0x00,0x00,0x89,0x9e,0x70,0x04,0x00,0x00,0x89,0x9e,0x6c,0x04,0x00,0x00 };
    return GetModuleHandleA(NULL) == (HMODULE)0x400000 && same(0x57cc59, open, sizeof open) && same(OPEN + 5, after, sizeof after) && same(0x5ad305, slot1, sizeof slot1) && same(0x5ad365, slot4, sizeof slot4)
        && same(0x5ad400, note, sizeof note) && same(0x409c86, list, sizeof list);
}
// once, from DllMain of a plugin. log may be NULL
static void start(void (*log)(const char*, ...)) {
    g_log = log; if (!known_game()) { if (log) log("pictures of the race before: another version of the game, left alone"); return; }
    char name[48]; snprintf(name, sizeof name, "Local\\fo2_held_%lu", GetCurrentProcessId()); char lock[56]; snprintf(lock, sizeof lock, "%s_lock", name);
    HANDLE one = CreateMutexA(NULL, FALSE, lock); if (one) WaitForSingleObject(one, 5000);      // one plugin at a time
    HANDLE m = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, 4096, name); Shared* s = m ? (Shared*)MapViewOfFile(m, FILE_MAP_ALL_ACCESS, 0, 0, 4096) : NULL;   // stays open as long as the game runs
    HMODULE me; const char* said = NULL;
    if (!s) said = "no shared memory, left alone";
    else if (s->magic && s->magic != MAGIC) said = "the shared memory looks different, left alone";
    else if (s->magic && s->version >= HELD_VERSION) said = "another plugin does it";
    else if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, (const char*)act, &me)) said = "could not stay loaded, left alone";
    else if (s->magic) { s->version = HELD_VERSION; s->act = act; said = "taken over from an older plugin"; }      // the call in the game is changed already
    else {
        unsigned char* c = (unsigned char*)OPEN; DWORD old;
        if (c + 5 + *(int*)(c + 1) != (unsigned char*)SCREEN) said = "something else has changed the call, left alone";
        else if (!VirtualProtect(c, 5, PAGE_EXECUTE_READWRITE, &old)) said = "could not write the code";
        else {
            g_shared = s; g_held_screen = (void*)SCREEN; s->version = HELD_VERSION; s->act = act; s->magic = MAGIC;
            *(int*)(c + 1) = (int)((unsigned char*)held_open - (c + 5)); VirtualProtect(c, 5, old, &old); FlushInstructionCache(GetCurrentProcess(), c, 5); said = "are let go when a loading begins";
        }
    }
    if (log) log("pictures of the race before: %s (version %d)", said, HELD_VERSION);
    if (one) { ReleaseMutex(one); CloseHandle(one); }
}
}
