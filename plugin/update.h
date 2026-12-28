// Keeps an installed plugin as new as its Steam Workshop item, so that install.cmd is needed only once.
//
// Steam downloads an item to <library>\steamapps\workshop\content\2990\<item>, next to common\FlatOut 2. At game start the
// installed plugin looks there. If the plugin of the same name in that folder was built later, it loads that one and does
// nothing itself; the newer one then replaces the installed file for the next start. No folder, no change: the
// installed file is complete.
#pragma once
#include <windows.h>
#include <string.h>
#include <stdio.h>

static DWORD update_built(const char* path) {                  // the time in a DLL's header; 0: no such file
    FILE* f = fopen(path, "rb"); if (!f) return 0;
    unsigned char b[4096]; size_t n = fread(b, 1, sizeof b, f); fclose(f);
    DWORD pe = n > 0x40 ? *(DWORD*)(b + 0x3c) : 0;
    return pe && pe + 12 <= n && !memcmp(b, "MZ", 2) && !memcmp(b + pe, "PE\0\0", 4) ? *(DWORD*)(b + pe + 8) : 0;
}
static bool update_from_workshop(HMODULE self) { char p[MAX_PATH] = ""; GetModuleFileNameA(self, p, MAX_PATH); return strstr(p, "\\workshop\\content\\") != NULL; }

// Where the plugin's log and settings are: its own folder, or the game's if it runs from the Workshop folder.
static void update_folder(HMODULE self, char (&dir)[MAX_PATH]) {
    GetModuleFileNameA(update_from_workshop(self) ? NULL : self, dir, MAX_PATH);
    char* s = strrchr(dir, '\\'); if (s) s[1] = 0; else dir[0] = 0;
}

// In DllMain, before anything else. True: a newer version runs, this one must do nothing.
static bool update_runs(HMODULE self, const char* item) {
    char me[MAX_PATH], game[MAX_PATH], to[MAX_PATH + 40], old[MAX_PATH + 40];
    GetModuleFileNameA(self, me, MAX_PATH); GetModuleFileNameA(NULL, game, MAX_PATH);
    char *name = strrchr(me, '\\'), *end = strrchr(game, '\\'); if (!name || !end) return false;
    name++; end[1] = 0;
    if (!update_from_workshop(self)) {
        snprintf(old, sizeof old, "%s.old", me); DeleteFileA(old);
        char rel[2 * MAX_PATH], shop[MAX_PATH]; snprintf(rel, sizeof rel, "%s..\\..\\workshop\\content\\2990\\%s\\%s", game, item, name);
        if (!GetFullPathNameA(rel, MAX_PATH, shop, NULL)) return false;
        DWORD theirs = update_built(shop); return theirs > update_built(me) && LoadLibraryA(shop);
    }
    snprintf(to, sizeof to, "%s%s", game, name); snprintf(old, sizeof old, "%s.old", to);   // a loaded file can be renamed, not overwritten
    DWORD there = update_built(to);
    if (there && there < update_built(me) && MoveFileExA(to, old, MOVEFILE_REPLACE_EXISTING) && !CopyFileA(me, to, TRUE)) MoveFileA(old, to);
    return false;
}
