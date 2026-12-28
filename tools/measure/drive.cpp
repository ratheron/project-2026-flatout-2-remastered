// test copy only: the human cars drive by themselves if drive.txt is there: they follow the first computer driver, or, in a race without
// computer drivers, the way recorded in the last race with them (path.bin). One lap (drive.txt can hold another number, and a 1 after it: side by side).
// Runs in the game's own tick, where a human player's input is read (0x46d243: mov esi,[ebp+0x32c]).
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
struct St { DWORD t; unsigned char m[0x40], v[0x20]; };
static St h[65536]; static unsigned hn; static bool stored; static DWORD start; static int laps, form, who, high;   // who: 0 behind the first bot, 1 stands at the start, 2 the way in path.bin; high: metres above the road
static int lap_of[8]; static unsigned races;
static void watch(unsigned char* g, unsigned char* host, unsigned char** pl, int all, bool first) {     // race.csv: race, kind, car, lap, time of the race's own clock
    FILE* f = NULL; int t = *(int*)(host + 0x2087c);
    if (first) { races = GetTickCount(); f = fopen("race.csv", "a"); if (!f) return; fprintf(f, "%u,race,mode %d,rules %d,track %d", races, *(int*)(g + 0x464), *(int*)(g + 0x4ac), *(int*)(g + 0x480));
        const float* p = (const float*)(host + 0x2092c); fprintf(f, ",racing"); for (int i = 0; i < 16; i++) fprintf(f, " %g", p[i]); fprintf(f, ",all"); const float* q = (const float*)(host + 0x2096c); for (int i = 2; i < 12; i++) fprintf(f, " %g", q[i]); fputc('\n', f);
        for (int k = 0; k < all; k++) { lap_of[k] = *(int*)(pl[k] + 0x488); const float* u = (const float*)(pl[k] + 0x2e0); fprintf(f, "%u,car,%d,kind %d,model %d,upgrade slot %d,up", races, k, *(int*)(pl[k] + 0x36c), *(int*)(pl[k] + 0x340), *(int*)(g + 0x61c + k * 0x44)); for (int i = 0; i < 12; i++) fprintf(f, " %.3g", u[i]); fputc('\n', f); } }
    for (int k = 0; k < all && k < 8; k++) { int l = *(int*)(pl[k] + 0x488); if (l != lap_of[k]) { if (!f) f = fopen("race.csv", "a"); if (f) fprintf(f, "%u,lap,%d,%d,%d\n", races, k, l, t); lap_of[k] = l; } }
    static int next; if (first) next = 0; if (t >= next) { next = t - t % 10000 + 10000; if (!f) f = fopen("race.csv", "a"); if (f) { fprintf(f, "%u,at,%d", races, t); for (int k = 0; k < all; k++) fprintf(f, ",%.0f", *(float*)(pl[k] + 0x424)); fprintf(f, ",cap"); for (int k = 0; k < all; k++) if (*(int*)(pl[k] + 0x36c) == 4) fprintf(f, " %.2f", *(float*)(pl[k] + 0x98c)); fputc('\n', f); } }
    if (f) fclose(f);
}
static int nitro;
static bool ok(void* p, unsigned n) { return p && !IsBadWritePtr(p, n); }
extern "C" { void* g_back = (void*)0x46d249; }
extern "C" void __cdecl tick(unsigned char* player) {
    static DWORD look; static bool on; DWORD now = GetTickCount(); static unsigned char* race;
    if (now - look > 200) { look = now; laps = 1; form = who = high = 0; FILE* f = fopen("drive.txt", "r"); on = f != NULL; if (f) { nitro = 0; fscanf(f, "%d %d %d %d %d", &laps, &form, &who, &high, &nitro); fclose(f); } }
    unsigned char* g = *(unsigned char**)0x8e8410; if (!on || !ok(g, 0xa00)) { race = 0; return; }
    if (*(int*)(g + 0x488) > laps && *(int*)(g + 0x488) < 20) *(int*)(g + 0x488) = laps;
    unsigned char* host = *(unsigned char**)(g + 0x9b8); unsigned char** pl = *(unsigned char***)(host + 0x14);
    int all = *(unsigned char***)(host + 0x18) - pl, n = (*(unsigned char***)(host + 0x24) - *(unsigned char***)(host + 0x20)), i = -1; for (int k = 0; k < n; k++) if (pl[k] == player) i = k; if (i < 0) return;
    bool bots = all > n;
    if (*(int*)(g + 0x91c) != 8) { race = 0; return; }        // a retried race has the same address
    if (race != host) { race = host; start = 0; hn = 0; stored = false; if (!bots || who == 2) if (FILE* f = fopen("path.bin", "rb")) { hn = fread(h, sizeof(St), 65536, f); fclose(f); } }
    if (nitro) *(float*)(player + 0x358) = nitro / 100.0f;
    if (*(int*)(g + 0x91c) != 8) return;                       // the race runs
    static bool logs; if (!i) { bool first = !start; if (first) logs = GetFileAttributesA("race.on") != INVALID_FILE_ATTRIBUTES; if (logs) watch(g, host, pl, all, first); }
    if (!start) start = now;
    unsigned char* car = *(unsigned char**)(player + 0x33c); DWORD t = now - start, want;
    static float home[8][16]; if (who) { static unsigned char* was; if (was != host) { was = host; for (int k = 0; k < n && k < 8; k++) memcpy(home[k], *(unsigned char**)(pl[k] + 0x33c) + 0x1b0, 0x40); }
        if (who == 1 || i) { memcpy(car + 0x1b0, home[i], 0x40); *(float*)(car + 0x1b0 + 13 * 4) += high; memset(car + 0x280, 0, 0x20); return; } }
    if (bots && who != 2) {
        unsigned char* ai = *(unsigned char**)(pl[n] + 0x33c);
        if (!i && hn < 65536) { St& s = h[hn++]; s.t = t; memcpy(s.m, ai + 0x1b0, 0x40); memcpy(s.v, ai + 0x280, 0x20);
            if (!stored && t > 200000) { stored = true; if (FILE* f = fopen("path.bin", "wb")) { fwrite(h, sizeof(St), hn, f); fclose(f); } } }
    }
    unsigned late = who == 2 ? 0 : form ? 550 : 700 * (i + 1);
    if (t < late || (form && t < 14000)) return;
    want = t - late; unsigned a = 0, b = hn; while (a < b) { unsigned c = (a + b) / 2; if (h[c].t > want) b = c; else a = c + 1; }
    if (!a || ((!bots || who == 2) && a >= hn)) return;
    memcpy(car + 0x1b0, h[a - 1].m, 0x40); memcpy(car + 0x280, h[a - 1].v, 0x20);
    if (who == 2) *(float*)(car + 0x1b0 + 13 * 4) += high;
    if (form) { static const float dx[] = { -1.9f, 1.8f, -2.2f, 1.7f, 0, 0, 0, 0 }, dz[] = { 0.6f, -1.2f, -8.2f, -7.4f, 0, 0, 0, 0 }; float* m = (float*)(car + 0x1b0); for (int k = 0; k < 3; k++) m[12 + k] += dx[i] * m[k] + dz[i] * m[8 + k]; }
}
extern "C" void stub();
asm(".globl _stub\n_stub:\n pushfl\n pushal\n pushl %ebp\n call _tick\n addl $4,%esp\n popal\n popfl\n movl 0x32c(%ebp),%esi\n jmp *_g_back\n");
static DWORD WINAPI set_laps(void*) {                       // before the race is built
    for (;; Sleep(5)) { unsigned char* g = *(unsigned char**)0x8e8410; int n = 0, f0 = 0; if (!ok(g, 0xa00)) continue;
        static DWORD look; static int want; if (GetTickCount() - look > 300) { look = GetTickCount(); want = 0; if (FILE* f = fopen("drive.txt", "r")) { if (fscanf(f, "%d %d", &n, &f0) > 0) want = n; fclose(f); } }
        if (want && *(int*)(g + 0x488) > want && *(int*)(g + 0x488) < 20) *(int*)(g + 0x488) = want; }
}
BOOL WINAPI DllMain(HINSTANCE hh, DWORD r, LPVOID) {
    if (r == DLL_PROCESS_ATTACH) { DisableThreadLibraryCalls(hh); CreateThread(0, 0, set_laps, 0, 0, 0); unsigned char* p = (unsigned char*)0x46d243; DWORD o;
        if (p[0] == 0x8b && p[1] == 0xb5 && VirtualProtect(p, 6, PAGE_EXECUTE_READWRITE, &o)) { p[0] = 0xe9; *(int32_t*)(p + 1) = (int32_t)((unsigned char*)stub - (p + 5)); p[5] = 0x90; VirtualProtect(p, 6, o, &o); } }
    return TRUE; }
