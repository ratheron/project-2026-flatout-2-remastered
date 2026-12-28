// frame times from outside, nothing of it runs in the game: the free-look plugin keeps the clock stamp of the last picture (g_camSeen); this reads it every ms.  framewatch pid module rva seconds out.csv
#include <windows.h>
#include <tlhelp32.h>
#include <mmsystem.h>
#include <stdio.h>
#include <stdlib.h>
int main(int c, char** v) {
    DWORD pid = atoi(v[1]); unsigned rva = strtoul(v[3], 0, 16); int sec = atoi(v[4]); unsigned base = 0; HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid); MODULEENTRY32 m; m.dwSize = sizeof m; for (BOOL k = Module32First(s, &m); k; k = Module32Next(s, &m)) if (!lstrcmpiA(m.szModule, v[2])) base = (unsigned)(uintptr_t)m.modBaseAddr;
    HANDLE p = OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, FALSE, pid); if (!base || !p) { printf("no module\n"); return 1; } SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS); timeBeginPeriod(1); LARGE_INTEGER f, a, n; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&a);
    static unsigned long long t[200000]; int k = 0; unsigned long long last = 0; unsigned gap = 0; LARGE_INTEGER q = a; for (;;) { unsigned long long x = 0; SIZE_T g; ReadProcessMemory(p, (void*)(uintptr_t)(base + rva), &x, 8, &g); if (g == 8 && x != last && x && k < 200000) t[k++] = last = x; QueryPerformanceCounter(&n); unsigned d = (unsigned)((n.QuadPart - q.QuadPart) * 1000000 / f.QuadPart); if (d > gap) gap = d; q = n; if ((n.QuadPart - a.QuadPart) / f.QuadPart >= sec) break; Sleep(1); }
    FILE* o = fopen(v[5], "w"); fprintf(o, "at,us\n"); for (int i = 1; i < k; i++) fprintf(o, "%llu,%llu\n", (t[i] - t[0]) * 1000000 / f.QuadPart, (t[i] - t[i - 1]) * 1000000 / f.QuadPart); fclose(o); printf("%d pictures, longest pause of the reader %u us\n", k, gap); }
