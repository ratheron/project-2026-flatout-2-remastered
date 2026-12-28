// fo2_reflections.asi: sharp reflections on car windows and paint; see reflections.h. Comes with 4K Cars.
// It acts only while the mod is ticked in the Mod Manager, which then names its archive in the game's `filesystem` list.
// fo2_reflections.txt beside the plugin may hold the largest size in races and in menus, powers of two: 512 1024 is the default,
// 1024 1024 the sharpest, 128 128 as sold.
#include <windows.h>
#include "update.h"
#include "reflections.h"

static const char *ITEM = "3864569848", *MOD = "flatout2026_cars";      // 4K Cars

static bool ticked() {
    char path[MAX_PATH + 16], line[512]; GetModuleFileNameA(NULL, path, MAX_PATH); char* s = strrchr(path, '\\'); strcpy(s ? s + 1 : path, "filesystem");
    FILE* f = fopen(path, "r"); if (!f) return false;
    bool found = false; while (!found && fgets(line, sizeof line, f)) { CharLowerA(line); found = strstr(line, MOD) != NULL; }
    fclose(f); return found;
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason != DLL_PROCESS_ATTACH) return TRUE;
    DisableThreadLibraryCalls(inst);
    if (update_runs(inst, ITEM)) return TRUE;                  // the Workshop folder has a newer version
    char dir[MAX_PATH], path[MAX_PATH + 32]; update_folder(inst, dir); int race = 512, menu = 1024, packed = 1;
    snprintf(path, sizeof path, "%sfo2_reflections.txt", dir);
    if (FILE* f = fopen(path, "r")) { int a = 0, b = 0; int n = fscanf(f, "%d %d %d", &a, &b, &packed); fclose(f); if (n >= 1 && a >= 128 && a <= 2048) race = a; if (n >= 2 && b >= 128 && b <= 2048) menu = b; }
    reflections::g_packed = packed != 0;
    snprintf(path, sizeof path, "%sfo2_reflections.log", dir);
    if (ticked()) reflections_start(path, race, menu);
    else if (FILE* f = fopen(path, "w")) { fprintf(f, "%s is not ticked in the Mod Manager, nothing changed\n", MOD); fclose(f); }
    return TRUE;
}
