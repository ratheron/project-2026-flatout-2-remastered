// Sharp reflections on car windows, paint and shop windows. Start: reflections_start(log file, largest size in races, in menus).
//
// The game reads six pictures per track (data\tracks\shared\cubemaps, 512 pixels a side), shrinks them to 128 and makes
// three cubes of that size from them: the reflection (its alpha is the glint of the sun) and two smooth tables of light.
// On a car's flat window one of these 128 pixels is as wide as 15 to 25 pixels of the screen, and there are no smaller
// levels: blocks from near, flicker from afar.
// All of that stays as it is, but each picture is also taken as it was read, before the game shrinks it: packed (DXT5),
// with the same glint and with all smaller levels it becomes a cube of its own, which then takes the place of the first.
// 512 pixels a side need about 4 MB of the game's memory, 1024 about 20; the garage and the shop (the set named menu) have
// room for that, a race next to other large mods does not. Pictures of any size work; the game's own have 512.
#pragma once
#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define STB_DXT_IMPLEMENTATION
#define STB_DXT_STATIC
#include "stb_dxt.h"

namespace reflections {
struct Picture { int w, h, pitch, bits, bytes, format; unsigned char* pixels; };                       // the game's; 32 bits, blue first
static unsigned char* const LOAD   = (unsigned char*)0x577b42;  // the one call of the loader (0x578910: scene, name)
static unsigned char* const SHRINK = (unsigned char*)0x578b6d;  // in it, for each picture: resize (0x55fe50: picture, width, height, -1)
static const unsigned char LOAD_WAS[5] = { 0xE8, 0xC9, 0x0D, 0, 0 }, SHRINK_WAS[5] = { 0xE8, 0xDE, 0x72, 0xFE, 0xFF };
static int g_most, g_race, g_menu; static bool g_packed = true; static char g_log[MAX_PATH + 32];
static IDirect3DCubeTexture9* g_cube; static unsigned char* g_scene; static int g_face, g_n; static LONGLONG g_time;

static void note(const char* f, ...) { FILE* o = fopen(g_log, "a"); if (!o) return; va_list a; va_start(a, f); vfprintf(o, f, a); va_end(a); fputc('\n', o); fclose(o); }
static LONGLONG now() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }

// ---- one picture: to n x n, red first --------------------------------------------------------------------------------
static void fit(const Picture* p, unsigned char* to, int n) {
    for (int y = 0; y < n; y++) for (int x = 0; x < n; x++, to += 4) {
        if (p->w == n && p->h == n) { const unsigned char* q = p->pixels + y * p->pitch + x * 4; to[0] = q[2]; to[1] = q[1]; to[2] = q[0]; continue; }
        float u = (x + .5f) * p->w / n - .5f, v = (y + .5f) * p->h / n - .5f; if (u < 0) u = 0; if (v < 0) v = 0;     // the ground's picture is smaller than the others
        int i = (int)u, j = (int)v, i1 = i + 1 < p->w ? i + 1 : i, j1 = j + 1 < p->h ? j + 1 : j; u -= i; v -= j;
        const unsigned char *a = p->pixels + j * p->pitch, *b = p->pixels + j1 * p->pitch;
        for (int c = 0; c < 3; c++) to[c] = (unsigned char)((a[i * 4 + 2 - c] * (1 - u) + a[i1 * 4 + 2 - c] * u) * (1 - v) + (b[i * 4 + 2 - c] * (1 - u) + b[i1 * 4 + 2 - c] * u) * v + .5f);
    }
}
// alpha: the glint of the sun as the game computes it, (direction * sun) ^ 32
static void glint(unsigned char* to, int n, int face, const float* sun) {
    for (int y = 0; y < n; y++) for (int x = 0; x < n; x++, to += 4) {
        float u = (x + .5f) * 2 / n - 1, v = (y + .5f) * 2 / n - 1, X, Y, Z;
        switch (face) { case 0: X = 1; Y = -v; Z = -u; break; case 1: X = -1; Y = -v; Z = u; break; case 2: X = u; Y = 1; Z = v; break; case 3: X = u; Y = -1; Z = -v; break; case 4: X = u; Y = -v; Z = 1; break; default: X = -u; Y = -v; Z = -1; }
        float d = -(X * sun[0] + Y * sun[1] + Z * sun[2]), s = 0;
        if (d > 0) { s = d * d / (X * X + Y * Y + Z * Z); s *= s; s *= s; s *= s; s *= s; if (s > 1) s = 1; }
        to[3] = (unsigned char)(s * 255 + .5f);
    }
}
static void pack(const unsigned char* from, int n, unsigned char* to, int pitch) {
    if (!g_packed) { for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { const unsigned char* q = from + (y * n + x) * 4; unsigned char* t = to + y * pitch + x * 4; t[0] = q[2]; t[1] = q[1]; t[2] = q[0]; t[3] = q[3]; } return; }
    for (int y = 0; y < n; y += 4) for (int x = 0; x < n; x += 4) {
        unsigned char b[64]; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) memcpy(b + (j * 4 + i) * 4, from + ((y + (j < n ? j : n - 1)) * n + x + (i < n ? i : n - 1)) * 4, 4);
        stb_compress_dxt_block(to + y / 4 * pitch + x * 4, b, 1, STB_DXT_NORMAL);
    }
}
static void halve(unsigned char* p, int n) {                   // in place
    unsigned char* t = p; for (int y = 0; y < n; y += 2) for (int x = 0; x < n; x += 2) { const unsigned char *a = p + (y * n + x) * 4, *b = a + n * 4; for (int c = 0; c < 4; c++) *t++ = (a[c] + a[c + 4] + b[c] + b[c + 4] + 2) >> 2; }
}
static void drop() { if (g_cube) g_cube->Release(); g_cube = NULL; }

static void WINAPI shrink(Picture* p, int w, int h, int how) {
    LONGLONG t = now(); int face = g_face++;
    if (face == 0) {                                           // the first picture decides on the size
        g_n = 0; IDirect3DDevice9* d = *(IDirect3DDevice9**)0x8da788;
        if (d && p->bits == 32) { int n = 4; while (n * 2 <= p->w && n * 2 <= g_most) n *= 2; if (n > w && d->CreateCubeTexture(n, 0, 0, g_packed ? D3DFMT_DXT5 : D3DFMT_A8R8G8B8, D3DPOOL_MANAGED, &g_cube, NULL) >= 0) g_n = n; else g_cube = NULL; }
    }
    if (g_cube && face < 6 && p->bits == 32) {
        unsigned char* m = (unsigned char*)malloc(g_n * g_n * 4); bool ok = m != NULL;
        if (ok) { fit(p, m, g_n); glint(m, g_n, face, (float*)(g_scene + 0x1a60)); }
        int n = g_n; for (UINT l = 0; ok && l < g_cube->GetLevelCount(); l++, n /= 2) { D3DLOCKED_RECT r; ok = g_cube->LockRect((D3DCUBEMAP_FACES)face, l, &r, NULL, 0) >= 0; if (!ok) break; pack(m, n, (unsigned char*)r.pBits, r.Pitch); g_cube->UnlockRect((D3DCUBEMAP_FACES)face, l); if (n > 1) halve(m, n); }
        free(m); if (!ok) drop();
    } else drop();
    g_time += now() - t;
    ((void (WINAPI*)(Picture*, int, int, int))0x55fe50)(p, w, h, how);
}
static void WINAPI load(unsigned char* scene, const char* name) {
    drop(); g_scene = scene; g_face = 0; g_time = 0; g_most = lstrcmpiA(name, "menu") ? g_race : g_menu;
    ((void (WINAPI*)(unsigned char*, const char*))0x578910)(scene, name);
    unsigned char* t = *(unsigned char**)(scene + 0x14); IDirect3DCubeTexture9** first = t ? (IDirect3DCubeTexture9**)(t + 0x50) : NULL; LARGE_INTEGER f; QueryPerformanceFrequency(&f);
    if (g_cube && g_face == 6 && first && *first) { (*first)->Release(); *first = g_cube; g_cube = NULL; note("%s: %d pixels a side, %d ms", name, g_n, (int)(g_time * 1000 / f.QuadPart)); }
    else { drop(); note("%s: as the game makes it", name); }
}

// ---- start -----------------------------------------------------------------------------------------------------------
static bool there(const unsigned char* at, const unsigned char* was) { MEMORY_BASIC_INFORMATION m; return VirtualQuery(at, &m, sizeof m) && m.State == MEM_COMMIT && !(m.Protect & (PAGE_NOACCESS | PAGE_GUARD)) && !memcmp(at, was, 5); }
static bool call(unsigned char* at, void* to) { DWORD o; if (!VirtualProtect(at, 5, PAGE_EXECUTE_READWRITE, &o)) return false; int d = (unsigned char*)to - (at + 5); at[0] = 0xE8; memcpy(at + 1, &d, 4); VirtualProtect(at, 5, o, &o); FlushInstructionCache(GetCurrentProcess(), at, 5); return true; }
}

// In DllMain. False: another version of the game, nothing changed.
static bool reflections_start(const char* log, int race = 512, int menu = 1024) {
    using namespace reflections;
    snprintf(g_log, sizeof g_log, "%s", log); DeleteFileA(g_log); g_race = race; g_menu = menu;
    bool ok = there(LOAD, LOAD_WAS) && there(SHRINK, SHRINK_WAS) && call(SHRINK, (void*)shrink) && call(LOAD, (void*)load);
    note(ok ? "reflections: up to %d pixels a side in races, %d in menus" : "another version of the game, nothing changed", race, menu);
    return ok;
}
