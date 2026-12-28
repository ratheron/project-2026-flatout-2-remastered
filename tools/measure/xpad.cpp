// TEST COPY ONLY: stands in for xinput1_4.dll. The right stick (pad.txt = 1) or the mouse (2) moves by the race clock, the same way in every 10 s.
#include <windows.h>
#include <stdio.h>
static int mode = -1;
static int clock_ms() { const unsigned char* g = *(const unsigned char* const*)0x8e8410; if (!g || IsBadReadPtr(g, 0xa00) || *(const int*)(g + 0x91c) != 8) return -1; const unsigned char* h = *(const unsigned char* const*)(g + 0x9b8); return h ? *(const int*)(h + 0x2087c) : -1; }
struct St { DWORD packet; WORD b; BYTE l, r; SHORT lx, ly, rx, ry; };
extern "C" __declspec(dllexport) DWORD WINAPI XInputGetState(DWORD pad, St* s) {
    if (pad || !s) return 1167; memset(s, 0, sizeof *s); s->packet = GetTickCount(); int t = clock_ms(); if (mode != 1 || t < 0) return 0; t %= 10000;
    if (t >= 500 && t < 1500) s->rx = 20000; else if (t >= 3000 && t < 5000) s->rx = 32767; else if (t >= 6500 && t < 7500) { s->rx = -20000; s->ry = -20000; } else if (t >= 9000 && t < 9600) s->ry = 32767;
    return 0;
}
static DWORD WINAPI mouse(LPVOID) { FILE* f = fopen("pad.txt", "r"); mode = 0; if (f) { fscanf(f, "%d", &mode); fclose(f); } if (mode != 2) return 0; timeBeginPeriod(1);
    for (;;) { Sleep(10); int t = clock_ms(); if (t < 0) continue; t %= 10000; int dx = 0, dy = 0; if (t >= 1000 && t < 2000) dx = 6; else if (t >= 5000 && t < 5600) { dx = -8; dy = 3; } if (!dx) continue; POINT p; if (GetCursorPos(&p)) SetCursorPos(p.x + dx, p.y + dy); } }
BOOL WINAPI DllMain(HINSTANCE h, DWORD r, LPVOID) { if (r == DLL_PROCESS_ATTACH) { DisableThreadLibraryCalls(h); CreateThread(0, 0, mouse, 0, 0, 0); } return TRUE; }
