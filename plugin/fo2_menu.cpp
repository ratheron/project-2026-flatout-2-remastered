// Menu pictures (plugin of the Menu and Drivers parts)
//
// The game shows its menu backgrounds and loading screens from TGA files. They are 4:3 pictures
// of 640x480 to 1024x768. ZOOM Platform's widescreen layer (fo2_zoom.dll) has versions for wider
// screens, up to 2560x1080, but only for 75 of them; all others are stretched. A menu background also has to
// fit into a buffer of 3.75 MiB, or the game stops with "BFS: Fatal I/O error (998)" (see 0x4a3e2c below).
//
// This plugin shows large pictures instead. They lie as JPEG or PNG files in a folder menu-pictures
// next to a mod's archive (mods\flatout2026_menu\menu-pictures\garage_bg.jpg stands in for
// data/menu/garage_bg.tga) and count while that archive is in the game's filesystem list, which
// the Mod Manager writes from the ticked mods. One wide picture (5120x2160) serves every screen: the plugin
// cuts out the middle in the screen's shape and scales it to the screen. A picture in which something
// has to stand exactly where the game draws can come once per shape instead: name_43, name_1610,
// name_169, name_219.
//
// If a picture is missing or broken, the game shows its own: the archives hold only files the game can
// read by itself, so a mod that is ticked without this plugin is safe, only less sharp. The same goes for a mod that
// is gone, half downloaded or not ticked: one line in the log, no message over the game.
//
// Where it steps in:
// - 0x551ce5: loading and intro screens (0x551c90) read their TGA file. With a picture of that name the
//   plugin fills in the image instead.
// - 0x552318: menu backgrounds (0x5522c0) decode the TGA the game has read into its buffer. Same there.
// - 0x4a3cad, 0x4a3cc0: the menu starts to read a background and asks every frame whether it is there. The
//   picture is decoded in a thread of its own meanwhile, and the answer is "not yet" until it is done, so the
//   menu keeps moving.
// - 0x4a3e2c: the game reads a menu background into its buffer (0x4a3b67: 3.75 MiB) without looking at the size. If
//   the file is larger, whichever mod it comes from, the buffer grows first. This works without any pictures, too.
//
// It also takes out a blur. Direct3D 9 needs 2D pictures moved by half a pixel to land on
// the screen's pixels. The game does that for its full-screen pictures itself: the two
// functions that cut a picture into textured tiles (0x551c90 and 0x5522c0) add half a texel to the
// texture coordinates. Zoom does it again for everything 2D: it replaces the renderer's two quad methods
// (0x67d634, 0x67d638) and moves every corner by -0.5. Together the picture sits half a pixel off, so each
// screen pixel becomes the average of four. With Zoom's shift in place the plugin points the game's
// eight uses of 0.5 in those two functions at 0.0. Videos, text and icons are not affected.
//
// And it gives the dark panel behind the lap number its body back. Zoom jumps out of the routine that draws it (0x4bb500, at
// 0x4bb572) to work out the body's width for a wide screen, but throws the result away and comes back behind the
// instruction that keeps the width. The body is then as wide as what the last routine left on the stack: by luck that is the
// width of the left panel, but as soon as another plugin steps in between (Split Screen does) only the slanted edge is
// left. The plugin replaces that piece of Zoom, not the game's routine: Split Screen copies the routine for its own views.
//
// Menu scripts can ask which pictures there are: FO2_PICTURES.next_race_bg is true if there is one (without
// the plugin FO2_PICTURES is nil). The cup screen's 21:9 and 16:10 scripts place their tiles by that.
//
// Log: fo2_menu.log.
//
// Purely local: it edits this process's own memory at startup and ships no game code.
// It checks the exact bytes it patches (Steam FlatOut2.exe, md5
// 1f8cae2b47276ca134750ba438aa35ca; fo2_zoom.dll 1.0.0.0) and leaves any other build alone.

#include <windows.h>
#include <tlhelp32.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdlib.h>
#include "missing.h"
#include "update.h"
#include "menuscript.h"
#include "picture.h"

static const char* const ITEMS[] = { "3863758443", "3863782172" };  // Workshop items that bring this plugin: Menu, Drivers
static const char FOLDER[] = "menu-pictures";

// ---- FlatOut2.exe (ImageBase 0x400000) -------------------------------------
static const unsigned EXE_BASE    = 0x400000;
static const unsigned VA_RENDERER = 0x8da718;     // -> renderer: +8 width, +0xc height of the screen
static const unsigned VA_NEW = 0x6035ce, VA_DELETE = 0x6023ed;                      // the game's own memory
static const unsigned VA_CALL_FILE   = 0x551ce5, VA_LOAD_FILE   = 0x55f4d0;         // eax = path, ecx = image
static const unsigned VA_CALL_MEMORY = 0x552318, VA_LOAD_MEMORY = 0x55fa30;         // eax = TGA file in memory, image on the stack
static const unsigned VA_CALL_TILES  = 0x4a3ee3, VA_TILES       = 0x5522c0;         // esi = menu background
static const unsigned VA_CALL_START  = 0x4a3cad, VA_START       = 0x4a3d40;         // edi = menu background, also on the stack
static const unsigned VA_READ        = 0x4a3e2c, GAME_BUFFER    = 0x3C0000;         // ebx = menu backgrounds (+0x28 the buffer), ecx = the open file
static const unsigned VA_CALL_BAR    = 0x460314, VA_TEXTURE     = 0x54d8d0;         // the box with the song title: loads data/menu/musicbar
static const unsigned VA_BAR_SIZE    = 0x460407, VA_EXISTS      = 0x54d6f0;         // its size in pixels becomes its size on the screen; is there such a picture (esi = path)
static const unsigned VA_CAR_NAME    = 0x4a460c, VA_CAR_FORMAT  = 0x6715c0;         // garage and car choice: push "data/menu/cars/car_%i/skin%i.dds"
static const unsigned VA_CAR_READ    = 0x4a4711, CAR_BUFFER     = 1398256;          // ebp+0x20 the buffer for the car's paint, esi+0x20 the open file; every paint of the game has this size
static const unsigned VA_CAR_POLL    = 0x4a49ee, VA_CAR_POLL2 = 0x4a4946, VT_ARCHIVE_FILE = 0x67baa8;         // "has it been read?"; the table of methods of a file in an archive (+0x4070 packed, +0x4074 packed size)
static const unsigned VA_Z_START = 0x5f7fe0, VA_Z_RUN = 0x5f8000, VA_Z_END = 0x5f7e90, VA_Z_VERSION = 0x67bb48;   // the game's zlib
static const unsigned VA_LENS        = 0x4aca92, VA_LENS_FN     = 0x551970;         // every frame: call that makes the frustum of the menu's 3D car
static const unsigned VA_SCENE       = 0x4acac7, VA_SCENE_FN = 0x4cbd10, VA_FRUSTUM = 0x4cbdfd, VA_FRUSTUM_FN = 0x5920b0;   // the menu draws its scene; in there the frustum is made again
static const unsigned VA_CALL_POLL1  = 0x4a6410, VA_CALL_POLL2  = 0x4a9399, VA_POLL = 0x4a3cc0;   // edi = menu background

// ---- the half pixel --------------------------------------------------------
static const unsigned VA_HALF     = 0x67db78;    // the float 0.5 the two functions use
static const unsigned VA_TILES_LO = 0x551c90;    // first byte of the first function
static const unsigned VA_TILES_HI = 0x552823;    // first byte after the second one
// fadd / fmul / fadd / fld dword ptr [0x67db78], in each function; the operand is at +2
static const struct { unsigned va; unsigned char op[2]; } HALF_USES[8] = {
    { 0x551efc, { 0xD8,0x05 } }, { 0x5520f9, { 0xD8,0x0D } }, { 0x552111, { 0xD8,0x05 } }, { 0x55211f, { 0xD9,0x05 } },
    { 0x55255d, { 0xD8,0x05 } }, { 0x552765, { 0xD8,0x0D } }, { 0x55277d, { 0xD8,0x05 } }, { 0x55278b, { 0xD9,0x05 } } };
static const unsigned VA_DRAW     = 0x67d634;    // renderer methods: draw quad, and draw rectangle after it
static const unsigned Z_SHIFT     = 0x8b70;      // Zoom: moves the last quad's corners by -[Z_HALF]
static const unsigned Z_DRAW      = 0x8c00;      // Zoom's draw quad
static const unsigned Z_RECT      = 0x8c20;      // Zoom's draw rectangle
static const unsigned Z_HALF      = 0xf58c0;     // the 0.5 it uses
static float g_zero = 0.0f;

// ---- the panel behind the lap number ----------------------------------------
static const unsigned VA_PANEL    = 0x4bb561;    // in 0x4bb500: the body's width is on the FPU stack; Zoom's jump lies at 0x4bb572
static const unsigned VA_PANEL_ON = 0x4bb57c, VA_PANEL_OUT = 0x4bb5b3;     // draws the body (edi) with the width at [esp+0x10]; leaves it out
static const unsigned Z_PANEL     = 0x6c50;      // Zoom: where that jump goes
static const unsigned Z_SCALE     = 0x100efc, Z_PANEL_ON = 0xfdde8;       // what it multiplies with; where it goes back to

static HMODULE g_self;
static char g_dir[MAX_PATH];                      // the game's folder, with a trailing backslash

static void logln(const char* fmt, ...) {
    char path[MAX_PATH + 16]; snprintf(path, sizeof path, "%sfo2_menu.log", g_dir);
    FILE* f = fopen(path, "a"); if (!f) return;
    SYSTEMTIME t; GetLocalTime(&t);
    fprintf(f, "%02d:%02d:%02d.%03d ", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f); fclose(f);
}

// ---- which pictures there are ------------------------------------------------
struct Entry { char name[64]; char path[MAX_PATH]; };
static Entry* g_pics; static int g_count;

static Entry* find_picture(const char* name) {
    for (int i = g_count - 1; i >= 0; i--) if (!_stricmp(g_pics[i].name, name)) return &g_pics[i];      // a mod further down the list wins
    return NULL;
}
static void scan_folder(const char* dir) {
    char path[2 * MAX_PATH]; snprintf(path, sizeof path, "%s\\*", dir); int before = g_count;
    WIN32_FIND_DATAA d; HANDLE h = FindFirstFileA(path, &d); if (h == INVALID_HANDLE_VALUE) return;
    do {
        char* dot = strrchr(d.cFileName, '.'); size_t n = dot ? dot - d.cFileName : 0;
        if ((d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !n || n >= sizeof g_pics->name || strpbrk(d.cFileName, "\"\\")) continue;
        if (_stricmp(dot, ".jpg") && _stricmp(dot, ".png")) continue;
        Entry* more = (Entry*)realloc(g_pics, (g_count + 1) * sizeof(Entry)); if (!more) break;
        g_pics = more; Entry& e = g_pics[g_count];
        if (snprintf(e.path, sizeof e.path, "%s\\%s", dir, d.cFileName) >= (int)sizeof e.path) continue;
        memcpy(e.name, d.cFileName, n); e.name[n] = 0; g_count++;
    } while (FindNextFileA(h, &d));
    FindClose(h);
    logln("%s: %d pictures", dir, g_count - before);
}
static bool is_folder(const char* p) { DWORD a = GetFileAttributesA(p); return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY); }

// The game's filesystem list names one archive per line, relative to the game folder.
static bool find_pictures() {
    char path[2 * MAX_PATH]; snprintf(path, sizeof path, "%sfilesystem", g_dir);
    FILE* f = fopen(path, "r"); if (!f) { logln("no filesystem list"); return false; }
    char line[MAX_PATH], archive[2 * MAX_PATH];
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0; for (char* c = line; *c; c++) if (*c == '/') *c = '\\';
        char* sl = strrchr(line, '\\'); if (!sl) continue;                      // the game's own archives
        snprintf(archive, sizeof archive, "%s%s", line[1] == ':' ? "" : g_dir, line); *sl = 0;
        snprintf(path, sizeof path, "%s%s\\%s", line[1] == ':' ? "" : g_dir, line, FOLDER);
        if (!is_folder(path)) continue;
        if (!file_there(archive)) { logln("%s is missing", archive); continue; }
        scan_folder(path);
    }
    fclose(f); return g_count > 0;
}

// data/menu/garage_bg.tga -> the picture for this screen. whole: it was made for the screen's shape.
static Entry* choose_named(const char* name, int w, int h, bool* whole) {
    int best = -1; double off = 1e9, a = (double)w / h; char one[72];
    for (int i = 0; i < SHAPE_COUNT; i++) {
        snprintf(one, sizeof one, "%s%s", name, SHAPES[i].suffix);
        double d = fabs(log(a / SHAPES[i].aspect)); if (d < off && find_picture(one)) { off = d; best = i; }
    }
    *whole = best >= 0; if (best >= 0) snprintf(one, sizeof one, "%s%s", name, SHAPES[best].suffix); else strcpy(one, name);
    return find_picture(one);
}
static Entry* choose_picture(const char* file, int w, int h, bool* whole) {
    const char* s = strrchr(file, '/'); const char* b = strrchr(file, '\\'); if (b > s) s = b; s = s ? s + 1 : file;
    char name[64]; size_t n = strcspn(s, "."); if (!n || n > 48) return NULL; memcpy(name, s, n); name[n] = 0;
    static const char* const ZOOMS[] = { "_1610", "_169", "_219", "_720" };      // Zoom may have picked its own version of the file already
    for (const char* z : ZOOMS) { size_t k = strlen(z); if (n > k && !_stricmp(name + n - k, z)) { name[n - k] = 0; break; } }
    return choose_named(name, w, h, whole);
}

// ---- the picture that is wanted next -------------------------------------------
struct Image { int w, h, pitch, bits, bytes, format; void* px; void* palette; int x20; };
static struct { char file[MAX_PATH]; int w, h; HANDLE thread; volatile LONG done; Picture pic; } g_job;     // one at a time

static void* __cdecl own_memory(size_t n) { return malloc(n); }

static Picture picture_for(const char* file, int w, int h) {                    // px is malloc's
    bool whole; Entry* e = choose_picture(file, w, h, &whole); Picture p = {}; if (!e) return p;
    DWORD t = GetTickCount(); const char* why;
    p = load_picture(e->path, w, h, whole, own_memory, &why);
    if (!p.w) { free(p.px); p.px = NULL; logln("%s: %s, the game shows its own picture", e->path, why); }
    else logln("%s -> %s, %dx%d, %lu ms", file, strrchr(e->path, '\\') + 1, p.w, p.h, GetTickCount() - t);
    return p;
}
static DWORD WINAPI job_thread(LPVOID) {
    g_job.pic = picture_for(g_job.file, g_job.w, g_job.h); InterlockedExchange(&g_job.done, 1); return 0;
}
static void end_job() {                                                          // waits for it and forgets it
    if (g_job.thread) { WaitForSingleObject(g_job.thread, INFINITE); CloseHandle(g_job.thread); g_job.thread = NULL; }
    free(g_job.pic.px); g_job.pic.px = NULL; g_job.file[0] = 0;
}
static bool screen(int* w, int* h) {
    unsigned char* r = *(unsigned char**)va(VA_RENDERER); if (!r) return false;
    *w = *(int*)(r + 8); *h = *(int*)(r + 0xc); return *w > 0 && *h > 0 && *w <= 16384 && *h <= 16384;
}
static bool give(Image* img, const Picture& p) {                                 // into memory the game can free
    if (!p.px) return false;
    size_t n = (size_t)p.w * p.h * 4; void* px = ((void*(__cdecl*)(size_t))va(VA_NEW))(n); if (!px) return false;
    memcpy(px, p.px, n);
    img->w = p.w; img->h = p.h; img->pitch = p.w * 4; img->bits = 32; img->bytes = 4; img->format = 6; img->px = px; img->palette = NULL;
    return true;
}
// A menu background object: +8 the file's name (text at +0xc, or a pointer to it if +0x20 is 16 or more)
static const char* wanted(const unsigned char* bg) { return *(const unsigned*)(bg + 0x20) >= 16 ? *(const char* const*)(bg + 0xc) : (const char*)bg + 0xc; }

extern "C" {
    void *g_loadFile, *g_loadMemory, *g_tiles, *g_start, *g_poll; unsigned char* g_bg;
    void load_file(); void load_memory(); void tiles(); void start(); void poll(); void room(); void bar_load(); void bar_size(); void car_room(); void car_poll(); void menu_lens(); void menu_scene(); void scene_frustum();
}
extern "C" __attribute__((force_align_arg_pointer)) int __cdecl file_wanted(const char* path, Image* img) {
    int w, h; if (!path || !img || !screen(&w, &h)) return 0;
    Picture p = picture_for(path, w, h); bool ok = give(img, p); free(p.px); return ok;
}
extern "C" __attribute__((force_align_arg_pointer)) void __cdecl menu_starts(const unsigned char* bg) {
    end_job(); if (!screen(&g_job.w, &g_job.h)) return;
    snprintf(g_job.file, sizeof g_job.file, "%s", wanted(bg)); g_job.done = 0;
    bool whole; if (!choose_picture(g_job.file, g_job.w, g_job.h, &whole)) return;
    g_job.thread = CreateThread(NULL, 0, job_thread, NULL, 0, NULL);
}
extern "C" int __cdecl menu_waits() { if (!g_job.thread || g_job.done) return 0; Sleep(1); return 1; }      // one caller asks in a loop
extern "C" __attribute__((force_align_arg_pointer)) int __cdecl menu_wanted(Image* img) {
    int w, h; if (!g_bg || !img || !screen(&w, &h)) return 0;
    const char* file = wanted(g_bg); bool ok;
    if (g_job.thread && !strcmp(g_job.file, file) && g_job.w == w && g_job.h == h) { WaitForSingleObject(g_job.thread, INFINITE); ok = give(img, g_job.pic); }
    else { Picture p = picture_for(file, w, h); ok = give(img, p); free(p.px); }
    end_job(); return ok;
}
// The game is about to read a whole file into its buffer, which it got from its own memory and gives back there.
extern "C" __attribute__((force_align_arg_pointer)) void __cdecl make_room(unsigned char* m, void* file) {
    size_t n = ((unsigned(__thiscall*)(void*))(*(void***)file)[7])(file); if (n == 0xffffffff || n + 2048 <= GAME_BUFFER) return;      // reads are rounded up to 2048
    void* px = ((void*(__cdecl*)(size_t))va(VA_NEW))(n + 4096); if (!px) { logln("no memory for a background of %u bytes", (unsigned)n); return; }
    ((void(__cdecl*)(void*))va(VA_DELETE))(*(void**)(m + 0x28)); *(void**)(m + 0x28) = px; logln("a background of %u bytes: larger buffer", (unsigned)n);
}
asm(".globl _load_file\n_load_file:\n"                 // eax = path, ecx = image
    "  pushl %eax\n  pushl %ecx\n  pushl %ecx\n  pushl %eax\n  call _file_wanted\n  addl $8, %esp\n  testl %eax, %eax\n"
    "  popl %ecx\n  popl %eax\n  jnz 1f\n  jmp *_g_loadFile\n1:  ret\n"
    ".globl _load_memory\n_load_memory:\n"             // eax = file in memory, image on the stack
    "  pushl %eax\n  pushl 8(%esp)\n  call _menu_wanted\n  addl $4, %esp\n  testl %eax, %eax\n"
    "  popl %eax\n  jnz 1f\n  jmp *_g_loadMemory\n1:  ret $4\n"
    ".globl _tiles\n_tiles:\n  movl %esi, _g_bg\n  jmp *_g_tiles\n"
    ".globl _start\n_start:\n  pushal\n  pushl %edi\n  call _menu_starts\n  addl $4, %esp\n  popal\n  jmp *_g_start\n"
    ".globl _poll\n_poll:\n  pushal\n  call _menu_waits\n  testl %eax, %eax\n  popal\n  jnz 1f\n  jmp *_g_poll\n1:  ret\n"
    ".globl _room\n_room:\n"                           // instead of: movl 0x28(%ebx), %eax; movl (%ecx), %edx
    "  pushl %ecx\n  pushl %ecx\n  pushl %ebx\n  call _make_room\n  addl $8, %esp\n  popl %ecx\n  movl 0x28(%ebx), %eax\n  movl (%ecx), %edx\n  ret\n");

static bool take_calls() {
    static const struct { unsigned at, to; void* mine; void** before; } C[] = {
        { VA_CALL_FILE, VA_LOAD_FILE, (void*)load_file, &g_loadFile }, { VA_CALL_MEMORY, VA_LOAD_MEMORY, (void*)load_memory, &g_loadMemory },
        { VA_CALL_TILES, VA_TILES, (void*)tiles, &g_tiles }, { VA_CALL_START, VA_START, (void*)start, &g_start },
        { VA_CALL_POLL1, VA_POLL, (void*)poll, &g_poll }, { VA_CALL_POLL2, VA_POLL, (void*)poll, &g_poll } };
    for (auto& c : C) if (!is_call(c.at, c.to)) { logln("unexpected bytes at 0x%x (other game build?): no pictures", c.at); return false; }
    for (auto& c : C) { *c.before = va(c.to); if (!put_call(c.at, c.mine)) { logln("could not write the code"); return false; } }
    return true;
}

// ---- for the menu scripts --------------------------------------------------------
static void tell_scripts() {
    size_t n = 64; for (int i = 0; i < g_count; i++) n += strlen(g_pics[i].name) + 12;
    char* t = (char*)malloc(n); if (!t) return; char* e = t + sprintf(t, "FO2_PICTURES={");
    for (int i = 0; i < g_count; i++) e += sprintf(e, "[\"%s\"]=true,", g_pics[i].name);
    strcpy(e, "}"); char err[256]; if (!lua_run(g_menuLua, "fo2_menu", t, err, sizeof err)) logln("menu scripts: %s", err);
    free(t);
}

static bool write_code(void* at, const void* src, size_t n) {
    DWORD old;
    if (!VirtualProtect(at, n, PAGE_EXECUTE_READWRITE, &old)) return false;
    memcpy(at, src, n);
    VirtualProtect(at, n, old, &old);
    FlushInstructionCache(GetCurrentProcess(), at, n);
    return true;
}

static void guard_buffer() {
    static const unsigned char now[] = { 0x8B,0x43,0x28, 0x8B,0x11, 0x6A,0x00, 0x6A,0x00, 0x50, 0xFF,0x52,0x28 }; unsigned char* p = va(VA_READ);
    if (memcmp(p, now, sizeof now)) { logln("unexpected bytes at 0x%x (other game build?): buffer left alone", VA_READ); return; }
    unsigned char call[5] = { 0xE8 }; *(int*)(call + 1) = (int)((unsigned char*)room - (p + 5)); write_code(p, call, sizeof call);
}

// The box with the song title. The game draws it one layout unit per pixel, so a sharper picture would be a bigger box.
// musicbar_4k is used where an archive has it, and the drawing is told the size of the game's own picture.
extern "C" { static const char BAR_4K[] __attribute__((used)) = "data/menu/musicbar_4k.tga"; const char* g_bar4k = BAR_4K; void* g_texture; void* g_exists; unsigned g_barLike[16]; }
asm(".globl _bar_load\n_bar_load:\n"                   // picture list, path, 0, 4 on the stack
    "  pushal\n  movl _g_bar4k, %esi\n  call *_g_exists\n  testb %al, %al\n  popal\n  jz 1f\n"
    "  pushl %eax\n  movl _g_bar4k, %eax\n  movl %eax, 12(%esp)\n  popl %eax\n1:  jmp *_g_texture\n"
    ".globl _bar_size\n_bar_size:\n"                   // instead of: movl (%eax), %eax; movl %ecx, 0x24(%esp)
    "  movl (%eax), %eax\n  movl %ecx, 0x28(%esp)\n  cmpl $512, 0x38(%eax)\n  jbe 1f\n  movl $_g_barLike, %eax\n1:  ret\n");
static void sharp_bar() {
    static const unsigned char now[] = { 0x8B,0x00, 0x89,0x4C,0x24,0x24, 0xD8,0x0D }; unsigned char* p = va(VA_BAR_SIZE);
    if (memcmp(p, now, sizeof now) || !is_call(VA_CALL_BAR, VA_TEXTURE)) { logln("unexpected bytes at 0x%x (other game build?): the song title box stays the game's own", VA_BAR_SIZE); return; }
    g_texture = va(VA_TEXTURE); g_exists = va(VA_EXISTS); g_barLike[0x38 / 4] = 512; g_barLike[0x3c / 4] = 64;
    unsigned char call[6] = { 0xE8, 0, 0, 0, 0, 0x90 }; *(int*)(call + 1) = (int)((unsigned char*)bar_size - (p + 5));
    if (write_code(p, call, sizeof call)) put_call(VA_CALL_BAR, (void*)bar_load);
}

// The cars in the garage and in the car choice have their own paint files, byte for byte the ones of the races. With 4K Cars
// ticked the garage takes the race's paint, and the buffer grows to the file.
extern "C" { static const char CAR_PAINT[] = "data/cars/car_%i/skin%i.dds"; }
// The garage reads the file as it lies in the archive, without unpacking it (its own pictures lie there unpacked).
// A packed paint is therefore read into a buffer of its own and unpacked by a thread; the garage waits for both.
struct CarJob { unsigned char *packed, *out; unsigned have, size; volatile LONG done; bool started, good; CarJob* next; };
static CarJob *g_car, *g_car_old;
static void* __cdecl z_new(void*, unsigned n, unsigned size) { return calloc(n, size); }
static void __cdecl z_free(void*, void* p) { free(p); }
static __attribute__((force_align_arg_pointer)) DWORD WINAPI unpack_car(void* arg) {
    CarJob* j = (CarJob*)arg; unsigned z[14] = { (unsigned)j->packed, j->have, 0, (unsigned)j->out, j->size, 0, 0, 0, (unsigned)z_new, (unsigned)z_free };   // zlib's z_stream
    if (((int(__cdecl*)(void*, const char*, int))va(VA_Z_START))(z, (const char*)va(VA_Z_VERSION), sizeof z) == 0) {
        j->good = ((int(__cdecl*)(void*, int))va(VA_Z_RUN))(z, 4) == 1 && z[5] == j->size; ((int(__cdecl*)(void*))va(VA_Z_END))(z);
    }
    InterlockedExchange(&j->done, 1); return 0;
}
static void game_delete(void* p) { if (p) ((void(__cdecl*)(void*))va(VA_DELETE))(p); }
static void forget_cars() {                            // the player went on to another car before this one was ready
    if (g_car) { g_car->next = g_car_old; g_car_old = g_car; g_car = NULL; }
    for (CarJob** p = &g_car_old; *p; ) {
        CarJob* j = *p; if (j->started && !j->done) { p = &j->next; continue; }
        *p = j->next; free(j->packed); game_delete(j->out); free(j);
    }
}
extern "C" __attribute__((force_align_arg_pointer)) void* __cdecl make_car_room(void** buffer, unsigned char* file, unsigned* length) {
    forget_cars();
    unsigned n = ((unsigned(__thiscall*)(void*))(*(void***)file)[7])(file); bool packed = *(unsigned char**)file == va(VT_ARCHIVE_FILE) && file[0x4070];
    if (n == 0xffffffff || (!packed && n <= CAR_BUFFER)) return *buffer;
    void* px = ((void*(__cdecl*)(size_t))va(VA_NEW))(n + 4096);
    if (!packed && px) { game_delete(*buffer); return *buffer = px; }
    CarJob* j = (CarJob*)calloc(1, sizeof(CarJob)); if (!j) { game_delete(px); *length = 128; return *buffer; } j->out = (unsigned char*)px; j->size = n; j->have = *(unsigned*)(file + 0x4074); g_car = j;
    if (packed && px) j->packed = (unsigned char*)malloc(j->have + 4096);
    if (!j->packed) { logln("no memory for a car's paint of %u bytes", n); j->started = true; j->done = 1; *length = 128; return *buffer; }
    *length = j->have; return j->packed;
}
extern "C" __attribute__((force_align_arg_pointer)) int __cdecl car_ready(void* file, unsigned char* garage) {
    void** buffer = (void**)(garage + 0x20);
    if (!(((unsigned(__thiscall*)(void*))(*(void***)file)[12])(file) & 0xff)) return 0;
    CarJob* j = g_car; if (!j || (*(int*)(garage + 0x1eb8) == 1 && *(int*)(garage + 0x1ebc) == 1)) return 1;           // 1, 1: that was the car's shape, its paint comes next
    if (!j->started) {
        j->started = true; HANDLE t = CreateThread(NULL, 0, unpack_car, j, 0, NULL); if (t) CloseHandle(t); else unpack_car(j);
    }
    if (!j->done) return 0;
    if (j->good) { game_delete(*buffer); *buffer = j->out; j->out = NULL; }
    else {                                             // a small grey picture; the game stops with a message if it gets none
        logln("a car's paint could not be unpacked (%u of %u bytes)", j->have, j->size);
        unsigned* d = (unsigned*)*buffer; memset(d, 0, 136); d[0] = 0x20534444; d[1] = 124; d[2] = 0x81007; d[3] = d[4] = 4; d[5] = 8; d[19] = 32; d[20] = 4; d[21] = 0x31545844; d[27] = 0x1000; d[32] = 0x84108410;
    }
    free(j->packed); j->packed = NULL; game_delete(j->out); free(j); g_car = NULL; return 1;
}
asm(".globl _car_room\n_car_room:\n"                   // instead of: movl 0x20(%ebp), %eax; movl $1, 0x18(%ebp); 4(%esp): how much to read, 0: all
    "  pushal\n  leal 36(%esp), %eax\n  pushl %eax\n  pushl 0x20(%esi)\n  leal 0x20(%ebp), %eax\n  pushl %eax\n  call _make_car_room\n  addl $12, %esp\n  movl %eax, 28(%esp)\n  popal\n"
    "  movl $1, 0x18(%ebp)\n  ret\n"
    ".globl _car_poll\n_car_poll:\n"                   // instead of: movl (%ecx), %edx or %eax; call *0x30(...); ebx: the garage
    "  pushl %ebx\n  pushl %ecx\n  call _car_ready\n  addl $8, %esp\n  ret\n");
static bool sharp_cars_ticked() {
    char path[2 * MAX_PATH], line[MAX_PATH]; snprintf(path, sizeof path, "%sfilesystem", g_dir); FILE* f = fopen(path, "r"); if (!f) return false; bool yes = false;
    while (fgets(line, sizeof line, f)) { line[strcspn(line, "\r\n")] = 0; if (strstr(line, "flatout2026_cars")) { snprintf(path, sizeof path, "%s%s", line[1] == ':' ? "" : g_dir, line); yes = yes || file_there(path); } }
    fclose(f); return yes;
}
static void sharp_cars() {
    if (!sharp_cars_ticked()) return;
    static const unsigned char now[] = { 0x8B,0x45,0x20, 0xC7,0x45,0x18, 1,0,0,0, 0x8B,0x4E,0x20 }, poll[] = { 0x8B,0x11, 0x8D,0xB3, 0x90,0x1E,0,0, 0xFF,0x52,0x30 }, poll2[] = { 0x8B,0x01, 0x8D,0xB3, 0x90,0x1E,0,0, 0xFF,0x50,0x30 };
    unsigned char *p = va(VA_CAR_READ), *q = va(VA_CAR_NAME), *w = va(VA_CAR_POLL), *w2 = va(VA_CAR_POLL2);
    if (memcmp(p, now, sizeof now) || memcmp(w, poll, sizeof poll) || memcmp(w2, poll2, sizeof poll2) || *q != 0x68 || *(unsigned char**)(q + 1) != va(VA_CAR_FORMAT)) { logln("unexpected bytes at 0x%x (other game build?): the cars in the garage stay the game's own", VA_CAR_READ); return; }
    unsigned char call[10] = { 0xE8, 0, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90 }; *(int*)(call + 1) = (int)((unsigned char*)car_room - (p + 5)); const char* name = CAR_PAINT;
    unsigned char wait[11] = { 0x8D,0xB3, 0x90,0x1E,0,0, 0xE8 }; *(int*)(wait + 7) = (int)((unsigned char*)car_poll - (w + 11));
    unsigned char wait2[11]; memcpy(wait2, wait, 11); *(int*)(wait2 + 7) = (int)((unsigned char*)car_poll - (w2 + 11));
    if (write_code(p, call, sizeof call) && write_code(w, wait, sizeof wait) && write_code(w2, wait2, sizeof wait2) && write_code(q + 1, &name, 4)) logln("garage: the cars wear the race's paint");
}

// ---- the menu's 3D car is drawn for a 4:3 screen and then stretched --------
static bool g_in_menu; static float* g_car_place;
extern "C" { unsigned g_lens_eax, g_lens_ret, g_lens_fn, g_scene_ret, g_scene_fn, g_scene2_fn; }
extern "C" __attribute__((force_align_arg_pointer)) void __cdecl true_lens(unsigned char* camera, unsigned char* device, float* car) {                        // car: menu + 0x500, where the menu puts it
    g_car_place = car; float *f = (float*)(camera + 0xf0), *m = (float*)(camera + 0x40);                        // f: left, right, bottom, top, near, far; m: the camera's right, up, forward, place
    int w = *(int*)(device + 8), h = *(int*)(device + 12); if (h <= 0 || w * 3 <= h * 4) return;   // 4:3 and narrower: as the game draws it
    float half = f[1], k = f[3] * w / (half * h); if (!(half > 0 && k > 0.5f && k < 6)) return;   // k: how much too wide the car is (its surface is 5:4); the height stays
    float d[3] = { car[0] - m[12], car[1] - m[13], car[2] - m[14] }, x = d[0] * m[0] + d[1] * m[1] + d[2] * m[2], z = d[0] * m[8] + d[1] * m[9] + d[2] * m[10];
    float place = z > 0.5f ? x * f[4] / (z * half) : 0; place = place > 1 ? 1 : place < -1 ? -1 : place;           // where on the screen: -1 left edge, 1 right edge; it stays there
    float shift = half * place * (1 - k); f[0] = -half * k + shift; f[1] = half * k + shift;
    static int said; if (said != w * 10000 + h) { said = w * 10000 + h; logln("menu car: %d x %d, no longer drawn %.2f times too wide", w, h, k); }
}
extern "C" void __cdecl in_menu(int on) { g_in_menu = on != 0; }
extern "C" __attribute__((force_align_arg_pointer)) void __cdecl scene_lens(unsigned char* camera, unsigned char* device) { if (g_in_menu) true_lens(camera, device, g_car_place); }
asm(".globl _menu_lens\n_menu_lens:\n"                 // eax: the frustum, esi: the device, ebx: the menu + 0x5a8, four values on the stack
    "  movl %eax, _g_lens_eax\n  popl _g_lens_ret\n  call *_g_lens_fn\n  pushal\n  leal -0xa8(%ebx), %eax\n  pushl %eax\n  pushl %esi\n  movl _g_lens_eax, %eax\n  subl $0xf0, %eax\n  pushl %eax\n  call _true_lens\n  addl $12, %esp\n  popal\n  jmp *_g_lens_ret\n"
    ".globl _menu_scene\n_menu_scene:\n"               // the menu draws its scene with the function that also draws the race
    "  popl _g_scene_ret\n  pushal\n  pushl $1\n  call _in_menu\n  addl $4, %esp\n  popal\n  call *_g_scene_fn\n  pushal\n  pushl $0\n  call _in_menu\n  addl $4, %esp\n  popal\n  jmp *_g_scene_ret\n"
    ".globl _scene_frustum\n_scene_frustum:\n"         // ebp: the camera, edi: the device; this function has made the frustum again
    "  pushal\n  pushl %edi\n  pushl %ebp\n  call _scene_lens\n  addl $8, %esp\n  popal\n  jmp *_g_scene2_fn\n");
static bool calls_to(unsigned at, unsigned to) { unsigned char* p = va(at); return *p == 0xE8 && p + 5 + *(int*)(p + 1) == va(to); }
static void turn_call(unsigned at, void* to) { unsigned char* p = va(at); int d = (int)((unsigned char*)to - (p + 5)); write_code(p + 1, &d, 4); }
static void true_cars() {
    if (!calls_to(VA_LENS, VA_LENS_FN) || !calls_to(VA_SCENE, VA_SCENE_FN) || !calls_to(VA_FRUSTUM, VA_FRUSTUM_FN)) { logln("unexpected bytes at 0x%x (other game build?): the menu's cars stay stretched", VA_LENS); return; }
    g_lens_fn = (unsigned)va(VA_LENS_FN); g_scene_fn = (unsigned)va(VA_SCENE_FN); g_scene2_fn = (unsigned)va(VA_FRUSTUM_FN);
    turn_call(VA_LENS, (void*)menu_lens); turn_call(VA_SCENE, (void*)menu_scene); turn_call(VA_FRUSTUM, (void*)scene_frustum);
}

// Pauses every other thread; busy: one of them is inside the code from lo to hi right now.
static int pause_others(HANDLE* hs, int max, unsigned char* lo, unsigned char* hi, bool* busy) {
    int n = 0; *busy = false;
    DWORD me = GetCurrentThreadId(), pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    THREADENTRY32 te; te.dwSize = sizeof te;
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid || te.th32ThreadID == me || n >= max) continue;
        HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, te.th32ThreadID);
        if (!h) continue;
        if (SuspendThread(h) == (DWORD)-1) { CloseHandle(h); continue; }
        hs[n++] = h;
        CONTEXT c; c.ContextFlags = CONTEXT_CONTROL;
        if (GetThreadContext(h, &c) && (unsigned char*)c.Eip >= lo && (unsigned char*)c.Eip < hi) *busy = true;
    }
    CloseHandle(snap);
    return n;
}

static void resume_all(HANDLE* hs, int n) { for (int i = 0; i < n; i++) { ResumeThread(hs[i]); CloseHandle(hs[i]); } }

// ---- the half pixel that is corrected twice -------------------------------
static bool zoom_shifts(unsigned char* b) {
    // cmp dword ptr [0x8da44c], 0  ...  mov eax, [0x8da450]; test eax, eax; je; movss xmm1, [Z_HALF]
    static const unsigned char head[] = { 0x83,0x3D,0x4C,0xA4,0x8D,0x00,0x00, 0x0F,0x8E };
    static const unsigned char load[] = { 0xF3,0x0F,0x10,0x0D };
    // push [esp+4]; call [the game's method]; pushad; call Z_SHIFT; popad; ret 4
    static const unsigned char push[] = { 0xFF,0x74,0x24,0x04, 0xFF,0x15 };
    if (memcmp(b + Z_SHIFT, head, sizeof head) || memcmp(b + Z_SHIFT + 0x16, load, sizeof load)) return false;
    if (*(unsigned*)(b + Z_SHIFT + 0x1a) != (unsigned)b + Z_HALF || *(float*)(b + Z_HALF) != 0.5f) return false;
    const unsigned fn[2] = { Z_DRAW, Z_RECT };
    for (int i = 0; i < 2; i++) {
        unsigned char* p = b + fn[i];
        if (memcmp(p, push, sizeof push) || p[10] != 0x60 || p[11] != 0xE8) return false;
        if (p + 16 + *(int*)(p + 12) != b + Z_SHIFT) return false;
    }
    return true;
}

static void fix_half_pixel(unsigned char* b) {
    unsigned char* exe = (unsigned char*)GetModuleHandleA(NULL);
    unsigned half = (unsigned)exe + (VA_HALF - EXE_BASE), zero = (unsigned)&g_zero;
    for (int i = 0; i < 8; i++) {
        unsigned char* p = exe + (HALF_USES[i].va - EXE_BASE);
        if (memcmp(p, HALF_USES[i].op, 2) || *(unsigned*)(p + 2) != half) { logln("half pixel: unexpected bytes at 0x%x (other game build?), left alone", HALF_USES[i].va); return; }
    }
    if (!zoom_shifts(b)) { logln("half pixel: fo2_zoom.dll is not the version this was made for, left alone"); return; }
    // The game's own correction is right until Zoom's methods are in the table.
    volatile unsigned* slot = (volatile unsigned*)(exe + (VA_DRAW - EXE_BASE));
    int t = 0;
    while ((slot[0] != (unsigned)b + Z_DRAW || slot[1] != (unsigned)b + Z_RECT) && ++t < 60000) Sleep(1);
    if (t >= 60000) { logln("half pixel: Zoom did not replace the draw methods, left alone"); return; }

    static HANDLE hs[1024];
    unsigned char *lo = exe + (VA_TILES_LO - EXE_BASE), *hi = exe + (VA_TILES_HI - EXE_BASE);
    for (int attempt = 0; attempt < 2000; attempt++) {
        bool busy; int k = pause_others(hs, 1024, lo, hi, &busy);
        if (!busy) {
            bool ok = true;
            for (int i = 0; i < 8; i++) ok = write_code(exe + (HALF_USES[i].va - EXE_BASE) + 2, &zero, 4) && ok;
            resume_all(hs, k);
            logln(ok ? "half pixel: full-screen pictures are no longer shifted twice" : "half pixel: could not write the code");
            return;
        }
        resume_all(hs, k);
        Sleep(1);
    }
    logln("half pixel: a thread kept building pictures, left alone");
}

// ---- the panel behind the lap number ----------------------------------------
// The game counts 640 units across and gets the width from that; on a wide screen there are more (853 at 16:9), 480 down.
extern "C" { void *g_panel_on, *g_panel_out; }
extern "C" __attribute__((force_align_arg_pointer)) void __cdecl panel_width(float* width) {
    const unsigned char* screen = *(unsigned char**)va(VA_RENDERER); int w = *(const int*)(screen + 8), h = *(const int*)(screen + 12);
    if (h > 0 && w * 3 > h * 4) *width += 480.0f * w / h - 640;
}
asm(".globl _panel_body\n_panel_body:\n"               // in the place of Zoom's piece; st(0) is the width
    "  fstps 0x10(%esp)\n  pushal\n  leal 0x30(%esp), %eax\n  pushl %eax\n  call _panel_width\n  addl $4, %esp\n  popal\n"
    "  cmpl $0, 0x10(%esp)\n  jle 1f\n  movzbl 0x1c(%edi), %eax\n  jmp *_g_panel_on\n"      // as the game: nothing to draw if the edge fills it all
    "1:  flds 0x10(%esp)\n  jmp *_g_panel_out\n");
extern "C" void panel_body();
static void whole_panel(unsigned char* b) {
    // fld [esp+0x2c]; fsub [eax]; fcom [0.0]; fnstsw ax; test ah, 0x41; (jne; movzx: Zoom's jump) fstp [esp+0x10]; mov ecx, [edi+4]
    static const unsigned char head[] = { 0xD9,0x44,0x24,0x2C, 0xD8,0x20, 0xD8,0x15 }, test[] = { 0xDF,0xE0, 0xF6,0xC4,0x41 }, keep[] = { 0x1C, 0xD9,0x5C,0x24,0x10, 0x8B,0x4F,0x04 }, out[] = { 0x5D, 0xDD,0xD8, 0x5B, 0x5F, 0x5E };
    // movzx eax, [edi+0x1c]; ecx = [esp+0x14] * [Z_SCALE], not used; jmp [Z_PANEL_ON]
    static const unsigned char zoom[] = { 0x3E,0x0F,0xB6,0x47,0x1C, 0x83,0xEC,0x04, 0x8B,0x4C,0x24,0x14, 0x83,0xEC,0x04, 0x89,0x0C,0x24, 0xD9,0x04,0x24, 0xD8,0x0D }, back[] = { 0xD9,0x1C,0x24, 0x83,0xC4,0x04, 0x8B,0x0C,0x24, 0x83,0xC4,0x04, 0x8B,0x15 };
    unsigned char *p = va(VA_PANEL), *z = b + Z_PANEL;
    if (memcmp(p, head, sizeof head) || memcmp(p + 0xc, test, sizeof test) || memcmp(p + 0x16, keep, sizeof keep) || memcmp(va(VA_PANEL_OUT), out, sizeof out)) { logln("unexpected bytes at 0x%x (other game build?): the panel behind the lap number stays as it is", VA_PANEL); return; }
    if (memcmp(z, zoom, sizeof zoom) || *(unsigned char**)(z + 0x17) != b + Z_SCALE || memcmp(z + 0x1b, back, sizeof back) || *(unsigned char**)(z + 0x29) != b + Z_PANEL_ON || z[0x2d] != 0xFF || z[0x2e] != 0xE2 || *(unsigned char**)(b + Z_PANEL_ON) != va(VA_PANEL_ON)) {
        logln("panel behind the lap number: fo2_zoom.dll is not the version this was made for, left alone"); return; }
    g_panel_on = va(VA_PANEL_ON); g_panel_out = va(VA_PANEL_OUT);
    unsigned char jump[5] = { 0xE9 }; *(int*)(jump + 1) = (int)((unsigned char*)panel_body - (z + 5));
    logln(write_code(z, jump, sizeof jump) ? "panel behind the lap number: whole again on wide screens" : "panel behind the lap number: could not write the code");
}

static bool g_pictures;
static DWORD WINAPI zoom_thread(LPVOID) {
    for (int i = 0; i < 6000; i++) {
        HMODULE z = GetModuleHandleA("fo2_zoom.dll");
        if (z) { whole_panel((unsigned char*)z); if (g_pictures) fix_half_pixel((unsigned char*)z); return 0; }
        Sleep(10);
    }
    logln("fo2_zoom.dll not loaded after 60 s: half pixel and the panel behind the lap number left alone");
    return 0;
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = inst;
        DisableThreadLibraryCalls(inst);
        for (const char* item : ITEMS) if (update_runs(inst, item)) return TRUE;      // the Workshop folder has a newer version
        update_folder(inst, g_dir);
        char log[MAX_PATH + 16]; snprintf(log, sizeof log, "%sfo2_menu.log", g_dir); DeleteFileA(log);
        guard_buffer(); sharp_bar(); sharp_cars(); true_cars();
        if (!find_pictures()) logln("no pictures: the menus stay the game's own");
        else if (take_calls()) { g_pictures = true; if (!take_main(tell_scripts, NULL)) logln("menu scripts: another plugin's change is in the way"); }
        CreateThread(NULL, 0, zoom_thread, NULL, 0, NULL);
    }
    return TRUE;
}
