// Per-character driver models (optional plugin)
//
// The game draws every driver with one model per gender: data/drivers/ragdoll/
// male.bgm and female.bgm are chosen by hard-coded code in FlatOut2.exe, so the
// five men share a head and the four women share a head (only the skin differs).
// This plugin redirects that one model load to a per-character file
// (male_1.bgm .. male_5.bgm, female_1.bgm .. female_4.bgm) using the skin id the
// game already knows, so each character can have its own head and hair while
// keeping the same skin texture. Without the plugin the game ignores those files
// and shows the shared model, so the mod still works on its own.
//
// It is purely cosmetic and local: it edits this process's own memory at startup
// and ships no game code. It only patches the exact build it was made for (the
// Steam FlatOut2.exe below); on any other bytes it does nothing.
//
// How it works (all addresses for FlatOut2.exe, ImageBase 0x400000, md5
// 1f8cae2b47276ca134750ba438aa35ca). The driver-setup function at 0x42f2b0 reads
// the character info struct at [driver+0x463c]; the skin id is at [info+0x350]
// (the %i in male_%i.tga) and the gender at [info+0x34c] (0 = male). Both genders
// pick a model-path string into eax and load it through one call,
//   0x42f3e1: call 0x57c830          ; (path, "data/drivers/ragdoll/", &out)
// with the driver object live in edi. We replace that call with a call to a small
// stub that, from edi, looks up the per-character path and then tail-calls the
// original 0x57c830. Crash-test-dummy mode (global 0x69c13c == 2) is left alone.
//
// The new men have fuller hair than the game's one head for all. In seven cars it would come through the roof by up to 2 cm, so there they sit a little
// lower: DriverLoc of data/database/flatout2.db, copied into the car at +0x1ca4 (and, seen from the centre of gravity, at +0x1c78) before the model is loaded.
// Only in memory. The millimetres come from drivers/seat (hair against the car body in all 101 steering positions, plus 2 mm).

#include <windows.h>
#include <stdio.h>
#include <stdarg.h>
#include "missing.h"
#include "update.h"

static const char ITEM[] = "3863782172";     // Workshop item that brings this plugin (update.h)

// ---- addresses in the target build ---------------------------------------
static const unsigned BASE      = 0x400000;
static const unsigned RVA_SIG   = 0x42f3d4 - BASE;  // anchor for the version check
static const unsigned RVA_CALL  = 0x42f3e1 - BASE;  // the `call 0x57c830` we patch
static const unsigned VA_ORIG   = 0x57c830;         // model-load function
static const unsigned VA_CTD    = 0x69c13c;         // crash-test-dummy mode flag
static const unsigned OFF_INFO  = 0x463c;           // driver   -> character info
static const unsigned OFF_SKIN  = 0x350;            // info     -> skin id (1..)
static const unsigned OFF_GENDER= 0x34c;            // info     -> gender (0 = male)

// 0x42f3d4: lea edx,[esp+0x1c]; push edx; push 0x66a2bc; mov ebx,esi; push eax; call ...
static const unsigned char SIG[] = {
    0x8D,0x54,0x24,0x1C, 0x52, 0x68,0xBC,0xA2,0x66,0x00, 0x8B,0xDE, 0x50, 0xE8 };

static const char* const kMale[6] = { 0,
    "data/drivers/ragdoll/male_1.bgm", "data/drivers/ragdoll/male_2.bgm",
    "data/drivers/ragdoll/male_3.bgm", "data/drivers/ragdoll/male_4.bgm",
    "data/drivers/ragdoll/male_5.bgm" };
static const char* const kFemale[5] = { 0,
    "data/drivers/ragdoll/female_1.bgm", "data/drivers/ragdoll/female_2.bgm",
    "data/drivers/ragdoll/female_3.bgm", "data/drivers/ragdoll/female_4.bgm" };

static const unsigned OFF_CAR   = 0x340;            // info     -> car, from 0 in the order of the database
static const unsigned OFF_SEAT  = 0x1ca8;           // driver   -> height of the seat
static const unsigned OFF_SEAT_G= 0x1c7c;           // the same from the centre of gravity, which the game works with
struct Low { int car; unsigned char mm[5]; };       // playerman, Jack, Jason, Ray, Frank
static const Low kLow[] = {
    {  9, { 17, 11,  5, 10, 15 } },                 // CTR
    {  5, { 22, 17, 11, 15, 19 } },                 // Banger
    { 23, { 13,  8,  0,  6, 11 } },                 // Sparrowhawk
    { 29, { 17, 12,  5, 10, 15 } },                 // Terrator
    { 34, {  9,  3,  0,  0,  7 } },                 // Starflight
    { 38, { 14,  9,  0,  8, 12 } },                 // Nucleon
    { 41, { 11,  5,  0,  4,  9 } } };               // Mob Car

static HMODULE g_self;
static char g_dir[MAX_PATH];                // folder of the log and the switch file: the game's, also when the Workshop's copy runs

static void logln(const char* fmt, ...) {
    char path[MAX_PATH + 16]; snprintf(path, sizeof path, "%sfo2_drivers.log", g_dir);
    FILE* f = fopen(path, "a");
    if (!f) return;
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f); fclose(f);
}

static bool readable(const void* p) { return p && !IsBadReadPtr(p, 4); }      // not VirtualQuery: slow in large memory blocks

static void sit_lower(unsigned char* driver, int car, int skin) {
    static struct { unsigned char* driver; float y; } done[16]; static int next;      // the same car again, not set up anew: is low already
    float *y = (float*)(driver + OFF_SEAT), *yg = (float*)(driver + OFF_SEAT_G); int mm = 0;
    for (const Low& l : kLow) if (l.car == car) mm = l.mm[skin - 1];
    if (!mm || !(*y > 0.0f && *y < 2.0f)) return;                                     // no seat there: leave it alone
    for (auto& d : done) if (d.driver == driver && d.y == *y) return;
    *y -= mm * 0.001f; *yg -= mm * 0.001f; done[next].driver = driver; done[next].y = *y; next = (next + 1) % 16;
}

// Called by the stub with the driver object (edi) and a pointer to the model-path
// argument on the game's stack. Swaps in the per-character path when there is one.
extern "C" void __cdecl fo2_choose_path(const char** slot, unsigned char* driver) {
    if (!driver || !readable(driver)) return;
    if (*(const int*)VA_CTD == 2) return;                 // crash-test dummies: keep ctd_*.bgm
    unsigned char* info = *(unsigned char**)(driver + OFF_INFO);
    if (!info || !readable(info)) return;
    int skin   = *(const int*)(info + OFF_SKIN);
    int gender = *(const int*)(info + OFF_GENDER);
    const char* repl = 0;
    if (gender == 0) { if (skin >= 1 && skin <= 5) repl = kMale[skin]; }
    else             { if (skin >= 1 && skin <= 4) repl = kFemale[skin]; }
    if (repl) *slot = repl;
    if (repl && !gender) sit_lower(driver, *(const int*)(info + OFF_CAR), skin);
}

// Stub, built at runtime in RWX memory (GCC on x86 has no reliable naked attr):
//   pushfd; pushad; lea eax,[esp+0x28]; push edi; push eax;
//   call [&fo2_choose_path]; add esp,8; popad; popfd; jmp [0x57c830]
static bool install_stub(unsigned char* call_site, unsigned orig_target) {
    unsigned char* stub = (unsigned char*)VirtualAlloc(0, 64, MEM_COMMIT|MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!stub) { logln("VirtualAlloc failed"); return false; }
    const unsigned SLOT_FN = 40, SLOT_ORIG = 48;  // pointer slots after the code
    unsigned char code[] = {
        0x9C,                            // pushfd
        0x60,                            // pushad
        0x8D,0x44,0x24,0x28,             // lea eax,[esp+0x28]   ; &path arg
        0x57,                            // push edi             ; driver object
        0x50,                            // push eax             ; &path
        0xFF,0x15, 0,0,0,0,              // call dword ptr [SLOT_FN]
        0x83,0xC4,0x08,                  // add esp,8
        0x61,                            // popad
        0x9D,                            // popfd
        0xFF,0x25, 0,0,0,0,              // jmp dword ptr [SLOT_ORIG]
    };
    memcpy(stub, code, sizeof code);
    *(unsigned*)(stub + 10) = (unsigned)(stub + SLOT_FN);     // FF15 operand
    *(unsigned*)(stub + 21) = (unsigned)(stub + SLOT_ORIG);   // FF25 operand
    *(unsigned*)(stub + SLOT_FN)   = (unsigned)&fo2_choose_path;
    *(unsigned*)(stub + SLOT_ORIG) = orig_target;
    FlushInstructionCache(GetCurrentProcess(), stub, 64);

    DWORD old;
    if (!VirtualProtect(call_site, 5, PAGE_EXECUTE_READWRITE, &old)) { logln("VirtualProtect failed"); return false; }
    call_site[0] = 0xE8;                                        // call rel32 -> stub
    *(int*)(call_site + 1) = (int)((unsigned)stub - ((unsigned)call_site + 5));
    VirtualProtect(call_site, 5, old, &old);
    FlushInstructionCache(GetCurrentProcess(), call_site, 5);
    logln("patched call at %p -> stub %p -> orig 0x%x", call_site, stub, orig_target);
    return true;
}

static void install() {
    unsigned char* base = (unsigned char*)GetModuleHandleA(NULL);
    if ((unsigned)base != BASE) { logln("exe base %p != 0x%x, no-op", base, BASE); return; }
    if (memcmp(base + RVA_SIG, SIG, sizeof SIG) != 0) { logln("signature mismatch, no-op (unsupported FlatOut2.exe)"); return; }
    install_stub(base + RVA_CALL, VA_ORIG);
}

// The model hook sends the driver model load to male_N.bgm / female_N.bgm. Those files exist
// only in this mod's archive: without them the game aborts the race load ("file not found").
// So the hook goes in only if the game's `filesystem` list names the archive of the mod's
// Drivers part (the Mod Manager writes that list from the mods that are ticked; the other
// parts, also named flatout2026_*, don't carry the models) and that archive is really there.
// An archive that is gone altogether is reported to the player; one that is only not ticked is not.
// A file fo2_drivers_models.txt in the game's folder overrides the check: starting with "0" it
// keeps the shared models, anything else forces the hook on.
static const char MOD_NAME[] = "flatout2026_drivers";
static const char MOD_FILE[] = "mods\\flatout2026_drivers\\flatout2026_drivers.bfs";

static bool want_models() {
    char path[MAX_PATH + 512]; strcpy(path, g_dir); char* name = path + strlen(path);
    strcpy(name, "fo2_drivers_models.txt");
    FILE* f = fopen(path, "r");
    if (f) {
        int c = fgetc(f); fclose(f);
        logln("models: fo2_drivers_models.txt says %s", c == '0' ? "off" : "on");
        return c != '0';
    }
    strcpy(name, "filesystem");
    bool found = false; char archive[512]; strcpy(archive, MOD_FILE);
    f = fopen(path, "r");
    if (f) {
        char line[512];
        while (!found && fgets(line, sizeof line, f)) {
            CharLowerA(line);
            found = strstr(line, MOD_NAME) != NULL;
            if (found) { line[strcspn(line, "\r\n")] = 0; strcpy(archive, line); }
        }
        fclose(f);
    }
    snprintf(name, path + sizeof path - name, "%s", archive);
    if (!file_there(path)) {
        logln("models: %s is missing, shared models stay", path);
        return false;
    }
    if (!found) logln("models: no %s archive in the game's filesystem list, shared models stay", MOD_NAME);
    return found;
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = inst;
        DisableThreadLibraryCalls(inst);
        if (update_runs(inst, ITEM)) return TRUE;             // the Workshop folder has a newer version
        update_folder(inst, g_dir);
        char log[MAX_PATH + 16]; snprintf(log, sizeof log, "%sfo2_drivers.log", g_dir); DeleteFileA(log);
        if (want_models()) install();
    }
    return TRUE;
}
