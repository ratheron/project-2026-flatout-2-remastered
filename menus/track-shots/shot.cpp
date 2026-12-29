// TEST COPIES ONLY, never shipped: takes the track pictures of the menus (see README.md here).
//
// In the menus it runs a piece of Lua from shot-menu.lua (one time each; the outcome goes to shot-menu.out).
// In a race it reads shot.txt: an id, the camera's 16 numbers (rows right, up, forward, position), its
// horizontal angle of view in degrees, the number of samples, how far the picture's centre lies right of and below
// the camera's axis (parts of the picture's width and height) and how much it is stretched in height; then, if wanted, 1 for
// everything there is and the distance from which on things are drawn, in metres (shot-quit.txt: leave the race). The game's camera then stays there, the
// player's car is out of the way, and after a moment for textures and levels of detail the 3D picture is
// taken before the game draws its displays over it. The scene is drawn a few times first without counting (its glow and blur
// take up what the screen showed before, displays and messages too), then `samples` times within that one frame, each time
// shifted by a part of a pixel, and averaged: smooth edges without tiles, so sky, fog and glow have no seams, and nothing
// moves meanwhile. Result: <id>.bgr (two ints: width, height; then 16 bit per channel, blue first, 0..255*257).
// It also adds window sizes to the monitor's list (the game takes no others) and, if shot-go.txt is there, presses OK
// for a race that waits behind START RACE.
#include <windows.h>
#include <d3d9.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../plugin/menuscript.h"

static void note(const char* f, ...) { FILE* o = fopen("shot.log", "a"); if (!o) return; va_list a; va_start(a, f); fprintf(o, "%lu ", GetTickCount()); vfprintf(o, f, a); va_end(a); fputc('\n', o); fclose(o); }

// ---- window sizes the monitor does not have: the picture comes from the game's own buffer, so they need not fit on the screen ----
static const int SIZES[][2] = { {5120,2160}, {3840,2160}, {2520,1080}, {1680,720}, {1920,1200}, {1600,1200} };
typedef UINT (WINAPI *count_t)(void*, UINT, D3DFORMAT); typedef HRESULT (WINAPI *mode_t_)(void*, UINT, D3DFORMAT, UINT, D3DDISPLAYMODE*); static count_t g_count; static mode_t_ g_mode;
static UINT WINAPI my_count(void* d, UINT a, D3DFORMAT f) { UINT n = g_count(d, a, f); return n ? n + sizeof SIZES / sizeof *SIZES : 0; }
static HRESULT WINAPI my_mode(void* d, UINT a, D3DFORMAT f, UINT i, D3DDISPLAYMODE* m) {
    UINT n = g_count(d, a, f); if (i < n || i >= n + sizeof SIZES / sizeof *SIZES) return g_mode(d, a, f, i, m);
    m->Width = SIZES[i - n][0]; m->Height = SIZES[i - n][1]; m->RefreshRate = 60; m->Format = f; return D3D_OK;
}
static void* WINAPI my_create(UINT v) {                                      // the game's first Direct3DCreate9: it asks for the sizes next
    void* d = ((void* (WINAPI*)(UINT))va(0x5ffa80))(v); if (!d) return d;
    void** t = *(void***)d; DWORD o; if (t[6] != (void*)my_count && VirtualProtect(t + 6, 8, PAGE_READWRITE, &o)) { g_count = (count_t)t[6]; g_mode = (mode_t_)t[7]; t[6] = (void*)my_count; t[7] = (void*)my_mode; note("sizes added"); } return d;
}
// ---- START RACE: the game asks here whether somebody has pressed OK (state 6) -----------------------------
extern "C" { void* g_anyPressed; }
extern "C" int __cdecl go(unsigned char* m, int key) {
    static DWORD at; unsigned char* g = *(unsigned char**)va(0x8e8410); if (!g || *(int*)(g + 0x91c) != 6 || key != 8 || GetTickCount() - at < 200) return 0;
    at = GetTickCount(); if (remove("shot-go.txt")) return 0; *(int*)(m + 0x10) = 0; note("OK pressed"); return 1;      // by device 0, the keyboard
}
extern "C" void pressed();                                                  // stands in for 0x550270: ebx = manager, one argument
asm(".globl _pressed\n_pressed:\n  movl 4(%esp), %eax\n  pushl %eax\n  pushl %ebx\n  call _go\n  addl $8, %esp\n  testl %eax, %eax\n  je 1f\n  ret $4\n1:\n  jmp *_g_anyPressed\n");

// ---- the job --------------------------------------------------------------------------------
static struct { char id[64]; float m[16], fov; int samples; float ox, oy, sq; int all; float clip; bool on; } g_shot; static int g_wait, g_n, g_warm; enum { WARM = 8 }; static float g_jx, g_jy; static bool g_jitter;
static unsigned short* g_sum; static int g_w, g_h; static IDirect3DSurface9* g_sys; static unsigned char* g_cam; 
static void race_over() {                                                    // as "quit" in the pause menu: back to the menus
    int event[9] = { 0x7e0, 0, 0, 0xffff, 0, 0, 0, 0, 0 }, *e = event, q = *(int*)va(0x8e8414); void* f = va(0x457f00); note("race left");
    asm volatile("pushl $0\n call *%2\n" : "+a"(q), "+d"(e) : "c"(f), "m"(event) : "memory", "cc");      // eax = queue, edx = event; takes its argument off the stack
}
static void read_job() {
    static DWORD at; if (GetTickCount() - at < 200) return; at = GetTickCount();
    if (!remove("shot-quit.txt")) { g_shot.on = false; remove("shot.txt"); race_over(); return; }
    FILE* f = fopen("shot.txt", "r"); if (!f) { g_shot.on = false; return; }
    char id[64]; float m[16], v, ox, oy, sq; int s, all = 0, n = fscanf(f, "%63s", id); for (int i = 0; i < 16; i++) n += fscanf(f, "%f", m + i); n += fscanf(f, "%f %d %f %f %f", &v, &s, &ox, &oy, &sq); if (fscanf(f, "%d", &all) != 1) all = 0; float clip = 0; if (fscanf(f, "%f", &clip) != 1) clip = 0; fclose(f);
    if (n != 22) return; if (g_shot.on && !strcmp(g_shot.id, id)) return;
    strcpy(g_shot.id, id); memcpy(g_shot.m, m, sizeof m); g_shot.fov = v; g_shot.samples = s; g_shot.ox = ox; g_shot.oy = oy; g_shot.sq = sq; g_shot.all = all; g_shot.clip = clip; g_shot.on = true; g_wait = 90; g_n = 0; g_warm = WARM; note("%s: camera set", id);
}
// ---- the camera: a node of the scene, set right after the game has updated its nodes, so that what is drawn follows ----
// The game gets a slightly wider view than the picture: what it leaves out at the edges follows from this one, and the picture's centre may lie off the axis.
static float cull_tan() { float w = 1 + 2 * fabsf(g_shot.ox), h = (1 + 2 * fabsf(g_shot.oy)) / g_shot.sq; return tanf(g_shot.fov * 3.14159265f / 360) * (w > h ? w : h) * 1.02f; }
// (0x80 the world matrix; 0x70 the place in the local one, with which the game looks up what can be seen from there: 0x58aea0)
static void place(unsigned char* c) { if (!g_shot.on || !c || *(unsigned*)c != 0x67b020) return; memcpy(c + 0x80, g_shot.m, 64); memcpy(c + 0x70, g_shot.m + 12, 12); *(float*)(c + 0x114) = 2 * atanf(cull_tan()); }
extern "C" { void* g_nodeRest; void* g_apply; void* g_scene; void* g_input; }
extern "C" void __cdecl nodes_done() { place(g_cam); }
extern "C" void node_update();                                              // stands in front of 0x54d0b0 (stdcall, one argument)
asm(".globl _node_update\n_node_update:\n  pushl 4(%esp)\n  call _node_rest\n  pushal\n  call _nodes_done\n  popal\n  ret $4\n"
    "_node_rest:\n  subl $0x204, %esp\n  jmp *_g_nodeRest\n");
extern "C" void __cdecl seen(unsigned char* node) { if (g_cam != node) { g_cam = node; note("camera node %p, angle %.2f", node, *(float*)(node + 0x114) * 57.29578f); } }
extern "C" void apply_camera();
asm(".globl _apply_camera\n_apply_camera:\n  pushal\n  pushl 40(%esp)\n  call _seen\n  addl $4, %esp\n  popal\n  jmp *_g_apply\n");
typedef void (__thiscall *persp_t)(void*, const float*); static persp_t g_persp;
static void __thiscall my_persp(void* self, const float* f) {                // left, right, bottom, top, near, far, kind
    float g[7]; memcpy(g, f, 28);
    if (g_shot.on && g[4] > 0 && g[3] > g[2]) {                                // the view of the camera above, seen by its angle: as wide as the game makes it, or 4:3 widened by Zoom
        float a = (g[1] - g[0]) / (g[3] - g[2]), q = g[1] / g[4] / cull_tan(); bool mine = fabsf(q - 1) < 0.01f || fabsf(q - a * 0.75f) < 0.01f;
        static int told; if (g_n == 0 && told < 12) { told++; note("view %.4f of ours, %.3f : 1, near %.3f far %.0f kind %d: %s", q, a, g[4], g[5], *(int*)&g[6], mine ? "the camera" : "left alone"); }
        if (mine && g_shot.clip > g[4]) g[4] = g_shot.clip;                      // a plant right in front of the camera: nothing nearer than this is drawn, place and framing stay
        if (mine) { float D = 2 * g[4] * tanf(g_shot.fov * 3.14159265f / 360), E = D / a; g[0] = -D * (0.5f - g_shot.ox); g[1] = D * (0.5f + g_shot.ox); g[3] = E * (0.5f - g_shot.oy) / g_shot.sq; g[2] = -E * (0.5f + g_shot.oy) / g_shot.sq; }
    }
    if (g_jitter) { float x = g_jx * (g[1] - g[0]) / g_w, y = g_jy * (g[3] - g[2]) / g_h; g[0] += x; g[1] += x; g[2] += y; g[3] += y; }
    g_persp(self, g);
}
// ---- what can be seen: the game's own list for this place (0x58aea0), or everything, for a camera where no list was made -----
extern "C" { void* g_seenRest; }
extern "C" int __cdecl all_seen(unsigned char* v) {                          // v + 0x168 the file, 0x170 one bit per thing, 0x174 their number, 0x178 the present place
    if (!g_shot.on || !*(void**)(v + 0x168)) return 0; static char told[64]; int n = *(int*)(v + 0x174); unsigned char* b = *(unsigned char**)(v + 0x170);
    if (g_shot.all) { memset(b, 255, n / 8); *(int*)(v + 0x178) = -1; }
    if (g_wait == 1 && strcmp(told, g_shot.id)) { strcpy(told, g_shot.id); int k = 0; for (int i = 0; i < n; i++) k += b[i >> 3] >> (i & 7) & 1; note("%s: place %d, %d of %d things can be seen from there", g_shot.id, *(int*)(v + 0x178), k, n); }
    return g_shot.all;
}
extern "C" void look_up();                                                   // stands in front of 0x58aea0 (stdcall: the list; eax = camera)
asm(".globl _look_up\n_look_up:\n  pushal\n  pushl 36(%esp)\n  call _all_seen\n  addl $4, %esp\n  testl %eax, %eax\n  popal\n  jne 1f\n  pushl %ebx\n  movl 8(%esp), %ebx\n  jmp *_g_seenRest\n1:\n  ret $4\n");
// ---- the car: held high above its place ------------------------------------------------------
extern "C" void __cdecl hold_car(unsigned char* player) {
    static float home[16]; static unsigned char* of; unsigned char* car = *(unsigned char**)(player + 0x33c); if (!car) return;
    if (of != car) { of = car; memcpy(home, car + 0x1b0, 64); } if (!g_shot.on) return;
    memcpy(car + 0x1b0, home, 64); *(float*)(car + 0x1b0 + 52) += 600; memset(car + 0x280, 0, 0x20);
}
extern "C" void car_input();
asm(".globl _car_input\n_car_input:\n  pushfl\n  pushal\n  pushl %ebp\n  call _hold_car\n  addl $4, %esp\n  popal\n  popfl\n  movl 0x32c(%ebp), %esi\n  jmp *_g_input\n");
// ---- the picture --------------------------------------------------------------------------------
static float halton(int i, int b) { float f = 1, r = 0; for (; i; i /= b) { f /= b; r += f * (i % b); } return r; }
static bool grab(IDirect3DDevice9* d) {
    IDirect3DSurface9 *t = NULL, *one = NULL; if (d->GetRenderTarget(0, &t) < 0) return false; D3DSURFACE_DESC s; t->GetDesc(&s); bool ok = false;
    if (!g_sum || g_w != (int)s.Width || g_h != (int)s.Height) { free(g_sum); if (g_sys) g_sys->Release(); g_sys = NULL; g_w = s.Width; g_h = s.Height; g_sum = NULL; note("target %dx%d format %d samples %d", g_w, g_h, s.Format, s.MultiSampleType); }
    if (!g_sum) g_sum = (unsigned short*)malloc((size_t)g_w * g_h * 6); if (!g_sys) d->CreateOffscreenPlainSurface(g_w, g_h, s.Format, D3DPOOL_SYSTEMMEM, &g_sys, NULL);
    if (g_sum && g_sys) {
        IDirect3DSurface9* from = t; if (s.MultiSampleType && d->CreateRenderTarget(g_w, g_h, s.Format, D3DMULTISAMPLE_NONE, 0, FALSE, &one, NULL) >= 0 && d->StretchRect(t, NULL, one, NULL, D3DTEXF_NONE) >= 0) from = one;
        D3DLOCKED_RECT r; if (d->GetRenderTargetData(from, g_sys) >= 0 && g_sys->LockRect(&r, NULL, D3DLOCK_READONLY) >= 0) {
            if (!g_n) memset(g_sum, 0, (size_t)g_w * g_h * 6);
            for (int y = 0; y < g_h; y++) { const unsigned char* p = (unsigned char*)r.pBits + y * r.Pitch; unsigned short* q = g_sum + (size_t)y * g_w * 3; for (int x = 0; x < g_w; x++, p += 4, q += 3) { q[0] += p[0]; q[1] += p[1]; q[2] += p[2]; } }
            g_sys->UnlockRect(); ok = true;
        }
    }
    if (one) one->Release(); t->Release(); return ok;
}
static void finish() {
    char n[96]; snprintf(n, sizeof n, "%s.bgr", g_shot.id); FILE* f = fopen("shot.tmp", "wb"); int s[2] = { g_w, g_h }; fwrite(s, 4, 2, f);
    unsigned short* row = (unsigned short*)malloc(g_w * 6); for (int y = 0; y < g_h; y++) { unsigned short* q = g_sum + (size_t)y * g_w * 3; for (int x = 0; x < g_w * 3; x++) row[x] = (unsigned short)((unsigned)q[x] * 257 / g_shot.samples); fwrite(row, 6, g_w, f); }
    free(row); fclose(f); remove(n); rename("shot.tmp", n); note("%s: done", g_shot.id);
}
extern "C" void __cdecl before_scene() {
    static int was; unsigned char* g = *(unsigned char**)va(0x8e8410); int st = g ? *(int*)(g + 0x91c) : 0; if (st != was) { was = st; note(st == 8 ? "race runs" : "state %d", st); }
    read_job(); g_jitter = false; if (!g_shot.on || g_n >= g_shot.samples) return;
    if (st != 8 && *(int*)va(0x6b21d8) > 0 && *(unsigned char**)va(0x6b21f8)) hold_car(*(unsigned char**)va(0x6b21f8));      // a derby alone: over at once, so nobody asks for the player's input any more
    if (g_wait && --g_wait) return;
    g_jx = halton(g_n + 1, 2) - 0.5f; g_jy = halton(g_n + 1, 3) - 0.5f; g_jitter = g_shot.samples > 1;
}
static void again(IDirect3DDevice9* d, DWORD w, DWORD h) { D3DVIEWPORT9 v, all = { 0, 0, w, h, 0, 1 }; d->GetViewport(&v); d->SetViewport(&all); d->Clear(0, NULL, D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER | D3DCLEAR_STENCIL, 0, 1, 0); d->SetViewport(&v); }
extern "C" int __cdecl after_scene() {                                         // 1: draw it once more, shifted a little
    if (!g_shot.on || g_wait || g_n >= g_shot.samples) return 0; IDirect3DDevice9* d = *(IDirect3DDevice9**)va(0x8da788);
    if (g_warm) { g_warm--; IDirect3DSurface9* t; D3DSURFACE_DESC s; if (d->GetRenderTarget(0, &t) >= 0) { t->GetDesc(&s); t->Release(); grab(d); again(d, s.Width, s.Height); return 1; } }      // not counted (nor kept: grab starts anew while g_n is 0); the first copy into a new buffer can still show an old frame
    if (!grab(d)) { note("%s: could not read the picture", g_shot.id); g_n = g_shot.samples; return 0; }
    if (g_n < 3 || g_n == g_shot.samples - 1) { double t = 0; static double was; static int at; if (!g_n) was = 0, at = -1; for (size_t i = 0; i < (size_t)g_w * g_h * 3; i += 7) t += g_sum[i]; t = t * 7 / ((double)g_w * g_h * 3); note("%s: drawing %d, mean %.3f", g_shot.id, g_n, (t - was) / (g_n - at)); was = t; at = g_n; }      // all alike, or the scene leans on something drawn before it
    if (++g_n == g_shot.samples) { finish(); return 0; }
    again(d, g_w, g_h);
    g_jx = halton(g_n + 1, 2) - 0.5f; g_jy = halton(g_n + 1, 3) - 0.5f; g_jitter = true; return 1;
}
extern "C" void scene();                                                      // stands in for 0x4c9dc0 (three arguments, which it takes off); again while after_scene says so
extern "C" { int g_again; }
asm(".globl _scene\n_scene:\n  pushal\n  call _before_scene\n  popal\n  pushal\n"
    "1:\n  pushl 44(%esp)\n  pushl 44(%esp)\n  pushl 44(%esp)\n"
    "  movl 12(%esp), %edi\n  movl 16(%esp), %esi\n  movl 20(%esp), %ebp\n  movl 28(%esp), %ebx\n  movl 32(%esp), %edx\n  movl 36(%esp), %ecx\n  movl 40(%esp), %eax\n"
    "  call *_g_scene\n  pushal\n  call _after_scene\n  movl %eax, _g_again\n  popal\n  cmpl $0, _g_again\n  jne 1b\n  leal 32(%esp), %esp\n  ret $12\n");

// ---- a whole screen as the game shows it, menus included: shot-screen.txt with a name -> <name>.raw (width, height, 8 bit per channel, blue first) ----
typedef HRESULT (WINAPI *present_t)(IDirect3DDevice9*, const RECT*, const RECT*, HWND, const RGNDATA*); static present_t g_present;
static void save_screen(IDirect3DDevice9* d, const char* name) {
    IDirect3DSurface9 *b = NULL, *one = NULL, *mem = NULL; if (d->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &b) < 0) return; D3DSURFACE_DESC s; b->GetDesc(&s); IDirect3DSurface9* from = b; D3DLOCKED_RECT r;
    if (s.MultiSampleType && d->CreateRenderTarget(s.Width, s.Height, s.Format, D3DMULTISAMPLE_NONE, 0, FALSE, &one, NULL) >= 0 && d->StretchRect(b, NULL, one, NULL, D3DTEXF_NONE) >= 0) from = one;
    if (d->CreateOffscreenPlainSurface(s.Width, s.Height, s.Format, D3DPOOL_SYSTEMMEM, &mem, NULL) >= 0 && d->GetRenderTargetData(from, mem) >= 0 && mem->LockRect(&r, NULL, D3DLOCK_READONLY) >= 0) {
        FILE* f = fopen("shot.tmp", "wb"); int size[2] = { (int)s.Width, (int)s.Height }; fwrite(size, 4, 2, f); unsigned char* row = (unsigned char*)malloc(s.Width * 3);
        for (UINT y = 0; y < s.Height; y++) { const unsigned char* p = (unsigned char*)r.pBits + y * r.Pitch; for (UINT x = 0; x < s.Width; x++) { row[x * 3] = p[x * 4]; row[x * 3 + 1] = p[x * 4 + 1]; row[x * 3 + 2] = p[x * 4 + 2]; } fwrite(row, 3, s.Width, f); }
        free(row); fclose(f); mem->UnlockRect(); char n[96]; snprintf(n, sizeof n, "%s.raw", name); remove(n); rename("shot.tmp", n); note("screen %s: %ux%u", name, s.Width, s.Height);
    } else note("screen %s: not readable", name);
    if (mem) mem->Release(); if (one) one->Release(); b->Release();
}
static HRESULT WINAPI my_present(IDirect3DDevice9* d, const RECT* a, const RECT* b, HWND w, const RGNDATA* g) {
    static DWORD at; if (GetTickCount() - at > 50) { at = GetTickCount(); FILE* f = fopen("shot-screen.txt", "r"); if (f) { char n[64] = ""; int k = fscanf(f, "%63s", n); fclose(f); remove("shot-screen.txt"); if (k == 1) save_screen(d, n); } }
    return g_present(d, a, b, w, g);
}
static void watch_present() { IDirect3DDevice9* d = *(IDirect3DDevice9**)va(0x8da788); if (!d) return; void** t = *(void***)d; DWORD o; if (t[17] == (void*)my_present || !VirtualProtect(t + 17, 4, PAGE_READWRITE, &o)) return; g_present = (present_t)t[17]; t[17] = (void*)my_present; note("screens can be saved"); }

// ---- the menus: a piece of Lua -----------------------------------------------------------------------
static lua_State* g_L; extern "C" { void* g_pollBefore; void menu_poll(); }
extern "C" void __cdecl menu_tick() {
    static DWORD at; if (!g_L || GetTickCount() - at < 200) return; at = GetTickCount(); watch_present();
    FILE* f = fopen("shot-menu.lua", "rb"); if (!f) return; static char t[65536]; size_t n = fread(t, 1, sizeof t - 1, f); fclose(f); t[n] = 0; if (!n) return; remove("shot-menu.lua");
    char err[256] = "ok"; lua_run(g_L, "shot", t, err, sizeof err); f = fopen("shot-menu.out", "w"); fprintf(f, "%s\n", err); fclose(f); note("lua: %s", err);
}
asm(".globl _menu_poll\n_menu_poll:\n  pushal\n  call _menu_tick\n  popal\n  jmp *_g_pollBefore\n");
static int l_write(lua_State* L) { FILE* f = fopen("shot-menu.txt", "a"); const char* s = lua_tostring(L, 1); if (f) { fprintf(f, "%s\n", s ? s : "?"); fclose(f); } return 0; }
static void menus_loaded(lua_State* L) { g_L = L; lua_register(L, "ShotWrite", l_write); note("menus loaded"); }

static DWORD WINAPI late(LPVOID) {                                             // after the other plugins
    Sleep(1500);
    g_pollBefore = va(0x4a9399 + 5) + *(int32_t*)va(0x4a9399 + 1); if (*va(0x4a9399) != 0xE8 || !put_call(0x4a9399, (void*)menu_poll)) note("no menu poll");
    return 0;
}
BOOL WINAPI DllMain(HINSTANCE i, DWORD r, LPVOID) {
    if (r != DLL_PROCESS_ATTACH) return TRUE;
    DisableThreadLibraryCalls(i); remove("shot.log");
    if (is_call(0x5a5869, 0x5ffa80)) put_call(0x5a5869, (void*)my_create); else note("no sizes");
    if (is_call(0x494764, 0x550270)) { g_anyPressed = va(0x550270); put_call(0x494764, (void*)pressed); } else note("no OK");
    if (!take_main(NULL, menus_loaded)) note("no menus");
    if (is_call(0x479311, 0x4c9dc0)) { g_scene = va(0x4c9dc0); put_call(0x479311, (void*)scene); } else note("no scene");
    if (is_call(0x599672, 0x5a3210)) { g_apply = va(0x5a3210); put_call(0x599672, (void*)apply_camera); } else note("no camera");
    static const unsigned char head[] = { 0x81, 0xEC, 0x04, 0x02, 0x00, 0x00 }; unsigned char j[6] = { 0xE9, 0, 0, 0, 0, 0x90 }; *(int*)(j + 1) = (int)((unsigned char*)node_update - va(0x54d0b5));
    g_nodeRest = va(0x54d0b6); if (!put(0x54d0b0, head, j, 6)) note("no nodes");
    static const unsigned char look[] = { 0x53, 0x8B, 0x5C, 0x24, 0x08 }; *(int*)(j + 1) = (int)((unsigned char*)look_up - va(0x58aea5)); g_seenRest = va(0x58aea5); if (!put(0x58aea0, look, j, 5)) note("no lists");
    static const unsigned char in[] = { 0x8B, 0xB5, 0x2C, 0x03, 0x00, 0x00 }; *(int*)(j + 1) = (int)((unsigned char*)car_input - va(0x46d248)); g_input = va(0x46d249); if (!put(0x46d243, in, j, 6)) note("no car");
    DWORD o; void** slot = (void**)va(0x67d610); if (*slot == va(0x5a7130)) { g_persp = (persp_t)*slot; VirtualProtect(slot, 4, PAGE_READWRITE, &o); *slot = (void*)my_persp; } else note("no projection");
    CreateThread(0, 0, late, 0, 0, 0); return TRUE;
}
