// Rows for 4K World Textures, which has no plugin of its own: whichever of our plugins is there shows them and does the work, part of
// settings.h. They only exist if World is ticked in the Mod Manager for this start of the game; without it nothing is changed.
//
// Plants: World 1.1 adds grass to the game's own plants. After a track is loaded, the added ones are taken out of the lists again,
// all or three of four. Which ones: in our files the two size lines 0 and 1 hold the plants of the original and 2 and 3 ours, and
// the lowest bit of red repeats the lowest bit of the size line for every plant of the original (lawn_w.py). Files without that are left alone.
//
// Textures: the game's loader can leave out the large levels of a picture, that is how its own "texture quality" works. Here the same
// for 2048 or 1024 pixels, only for pictures with small levels and not for menus (class 2) and car paint (class 1).
//
// Several plugins: the places in the game are changed once and lead through a small memory block all of them see; the newest
// version of this file (SHARED) puts its functions there. That happens after all plugins are loaded and before the first track is.
#pragma once
#ifdef FO2_TEST
#include <algorithm>
#include <vector>
#endif

namespace p26 {
static const unsigned VA_CALL_PLANTS = 0x4b3b9b, VA_LOAD_PLANTS = 0x579710, VA_CALL_SIZE = 0x5af1ab, VA_SIZE = 0x5b0370;
static const unsigned TRACK_CELLS = 0x1e48, TRACK_PLANTS = 0x1e4c;               // lists of the track, in front of each one its length
struct Plant { uint32_t place, more; unsigned char blue, green, red, alpha; };
struct Cell { uint32_t unused[2]; int count; Plant* first; };
struct Agreed { int version; void (__cdecl* plants)(unsigned char* track); void (__cdecl* size)(int* w, int* h); };

enum { OFF, LESS, FULL };
static Row g_plants = { "plants", "added grass in 4K World Textures: off, less or full; from the next race on", 20, SHARED * 10, 3, FULL, { "off", "less", "full" },
    { { "PLANTS", "PFLANZEN", "V\xc9G\xc9TATION", "PIANTE", "PLANTAS" } },
    { { { "ORIGINAL", "ORIGINAL", "ORIGINAL", "ORIGINALI", "ORIGINAL" } }, { { "LESS", "WENIGER", "MOINS", "MENO", "MENOS" } }, { { "ALL", "ALLE", "TOUTES", "TUTTE", "TODAS" } } },
    { { { "Only the plants of the original game, for the highest frame rate. From the next race on.", "Nur die Pflanzen des Originals, f\xfcr die h\xf6" "chste Bildrate. Ab dem n\xe4" "chsten Rennen.", "Seulement les plantes du jeu d'origine, pour la meilleure fluidit\xe9. \xc0 partir de la prochaine course.", "Solo le piante del gioco originale, per la massima fluidit\xe0. Dalla prossima gara.", "Solo las plantas del juego original, para la mayor fluidez. Desde la pr\xf3xima carrera." } },
      { { "A quarter of the added grass. From the next race on.", "Ein Viertel des neuen Grases. Ab dem n\xe4" "chsten Rennen.", "Un quart de l'herbe ajout\xe9" "e. \xc0 partir de la prochaine course.", "Un quarto dell'erba aggiunta. Dalla prossima gara.", "Una cuarta parte de la hierba a\xf1" "adida. Desde la pr\xf3xima carrera." } },
      { { "All the added grass. From the next race on.", "Das ganze neue Gras. Ab dem n\xe4" "chsten Rennen.", "Toute l'herbe ajout\xe9" "e. \xc0 partir de la prochaine course.", "Tutta l'erba aggiunta. Dalla prossima gara.", "Toda la hierba a\xf1" "adida. Desde la pr\xf3xima carrera." } } } };
static Row g_textures = { "textures", "largest pictures of the tracks: 1k, 2k or 4k; from the next race on", 30, SHARED * 10, 3, 2, { "1k", "2k", "4k" },
    { { "TRACK TEXTURES", "STRECKENTEXTUREN", "TEXTURES CIRCUITS", "TEXTURE PISTE", "TEXTURAS PISTAS" } },
    { { { "1K" } }, { { "2K" } }, { { "4K" } } },
    { { { "Needs the least memory, about as sharp as the original. From the next race on.", "Braucht am wenigsten Speicher, etwa so scharf wie das Original. Ab dem n\xe4" "chsten Rennen.", "Le moins de m\xe9moire, \xe0 peu pr\xe8s aussi net que l'original. \xc0 partir de la prochaine course.", "Meno memoria, nitidezza simile all'originale. Dalla prossima gara.", "La menor memoria, nitidez parecida al original. Desde la pr\xf3xima carrera." } },
      { { "Sharp, with less memory. From the next race on.", "Scharf, mit weniger Speicher. Ab dem n\xe4" "chsten Rennen.", "Net, avec moins de m\xe9moire. \xc0 partir de la prochaine course.", "Nitido, con meno memoria. Dalla prossima gara.", "N\xedtido, con menos memoria. Desde la pr\xf3xima carrera." } },
      { { "Everything as sharp as it gets, if the game's own texture quality is at its highest. From the next race on.", "Alles so scharf wie m\xf6glich, wenn die Texturqualit\xe4t des Spiels auf der h\xf6" "chsten Stufe steht. Ab dem n\xe4" "chsten Rennen.", "Nettet\xe9 maximale, si la qualit\xe9 des textures du jeu est au plus haut. \xc0 partir de la prochaine course.", "Nitidezza massima, se la qualit\xe0 delle texture del gioco \xe8 al massimo. Dalla prossima gara.", "M\xe1xima nitidez, si la calidad de texturas del juego est\xe1 al m\xe1ximo. Desde la pr\xf3xima carrera." } } } };

// ---- is World there, and which one -------------------------------------------------------------------------------------
// The Mod Manager writes the ticked mods into the list the game opens its archives from, "filesystem": one line per archive.
static bool world_active(const char* game, char* archive, size_t n) {
    char path[MAX_PATH + 512]; snprintf(path, sizeof path, "%sfilesystem", game); FILE* f = fopen(path, "r"); if (!f) return false;
    char line[512]; bool found = false;
    while (!found && fgets(line, sizeof line, f)) { line[strcspn(line, "\r\n")] = 0; CharLowerA(line); found = strstr(line, "flatout2026_world") != NULL; }
    fclose(f); if (!found) return false;
    snprintf(archive, n, "%s%s", game, line); return GetFileAttributesA(archive) != INVALID_FILE_ATTRIBUTES;
}
// "version": "1.0" in the mod-info.json next to the archive: that one had no plants yet. No such file: a test copy, plants
static bool world_has_plants(char* archive) {
    char* s = strrchr(archive, '\\'); if (!s) return true;
    char path[MAX_PATH + 512], text[2048]; snprintf(path, sizeof path, "%.*s\\mod-info.json", (int)(s - archive), archive);
    FILE* f = fopen(path, "rb"); if (!f) return true;
    text[fread(text, 1, sizeof text - 1, f)] = 0; fclose(f); int a = 0, b = 0; const char* v = strstr(text, "\"version\"");
    return !v || sscanf(v + 9, "%*[^0-9]%d.%d", &a, &b) != 2 || a > 1 || (a == 1 && b >= 1);
}
static bool g_world;
static void world_rows(const char*) {
    char game[MAX_PATH], archive[MAX_PATH + 512]; GetModuleFileNameA(NULL, game, MAX_PATH); char* s = strrchr(game, '\\'); if (!s) return; s[1] = 0;
    g_world = world_active(game, archive, sizeof archive); if (!g_world) return;
    if (world_has_plants(archive)) g_rows[g_n++] = &g_plants;
    g_rows[g_n++] = &g_textures;
}

// ---- plants --------------------------------------------------------------------------------------------------------------
static int kind(const Plant& p) { return p.place >> 26 & 3; }
static bool one_in_four(const Plant& p) {                        // by its place, so that no spot becomes bald
    uint32_t h = (p.place & 0xffffff) * 2654435761u; h ^= p.more * 40503u; return !((h ^ h >> 15) >> 7 & 3);
}
static bool thin_out(Cell* cells, int n, Plant* plants, int all, int amount, int* kept) {
    int added = 0;
    for (int i = 0; i < all; i++) if (kind(plants[i]) > 1) added++; else if ((plants[i].red & 1) != kind(plants[i])) return false;
    if (!added) return false;
    for (int i = 0; i < n; i++) if (cells[i].count && (cells[i].count < 0 || cells[i].first < plants || cells[i].count > all - (cells[i].first - plants))) return false;
    *kept = 0;
    for (int i = 0; i < n; i++) {
        Plant* p = cells[i].first; int k = 0;
        for (int j = 0; j < cells[i].count; j++) if (kind(p[j]) < 2 || amount == FULL || (amount == LESS && one_in_four(p[j]))) p[k++] = p[j];
        cells[i].count = k; *kept += k;
    }
    return true;
}
#ifdef FO2_TEST
// Test build only: fo2_plants_test.txt there before the race: all plants stay in the lists, the original's first, then our quarter, then the rest of the tall
// grass, then the rest of the short; its number (0 original, 1 less, 2 all, 3 all the tall and a quarter of the short) then sets how many are drawn, at once
static struct { Cell* cells; int n; std::vector<int> upto[4]; volatile bool on; } g_live;
static int rank(const Plant& p) { return kind(p) < 2 ? 0 : one_in_four(p) ? 1 : kind(p) == 3 ? 2 : 3; }
static DWORD WINAPI live(void*) {
    for (int was = -1;; Sleep(50)) {
        if (!g_live.on) { was = -1; continue; }
        FILE* f = fopen("fo2_plants_test.txt", "r"); int v = -1; if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); } if (v < 0 || v > 3 || v == was) continue;
        int sum = 0; for (int i = 0; i < g_live.n; i++) sum += g_live.cells[i].count = g_live.upto[v][i]; was = v; g_log("plants test %d: %d", v, sum);
    }
}
static bool live_plants(Cell* cells, int n) {
    g_live.on = false; Sleep(120); if (GetFileAttributesA("fo2_plants_test.txt") == INVALID_FILE_ATTRIBUTES) return false;
    for (auto& u : g_live.upto) u.assign(n, 0);
    for (int i = 0; i < n; i++) { Plant* p = cells[i].first; int c = cells[i].count, k[4] = {}; std::stable_sort(p, p + c, [](const Plant& a, const Plant& b) { return rank(a) < rank(b); });
        for (int j = 0; j < c; j++) k[rank(p[j])]++; g_live.upto[0][i] = k[0]; g_live.upto[1][i] = k[0] + k[1]; g_live.upto[3][i] = k[0] + k[1] + k[2]; g_live.upto[2][i] = c; }
    static HANDLE t = CreateThread(NULL, 0, live, NULL, 0, NULL); (void)t; g_live.cells = cells; g_live.n = n; g_live.on = true; return true;
}
#endif
static void __cdecl plants_loaded(unsigned char* track) {
#ifdef FO2_TEST
    { Cell* c = *(Cell**)(track + TRACK_CELLS); if (c && live_plants(c, ((int*)c)[-1])) return; }
#endif
    if (g_plants.value == FULL) return;
    Cell* cells = *(Cell**)(track + TRACK_CELLS); Plant* plants = *(Plant**)(track + TRACK_PLANTS); if (!cells || !plants) return;
    int n = ((int*)cells)[-1], all = ((int*)plants)[-1], kept = 0;
    if (n > 0 && all > 0 && thin_out(cells, n, plants, all, g_plants.value, &kept)) g_log("plants %s: %d of %d", g_plants.word[g_plants.value], kept, all);
}

// ---- textures ------------------------------------------------------------------------------------------------------------
static void __cdecl texture_size(int* w, int* h) {
    int most = 1024 << g_textures.value; if (most >= 4096) return;
    while (*w > most || *h > most) { *w = *w > 1 ? *w / 2 : 1; *h = *h > 1 ? *h / 2 : 1; }
}

// ---- the places in the game -----------------------------------------------------------------------------------------------
static Agreed* g_agreed;
static void __stdcall load_plants(unsigned char* track) { ((void(__stdcall*)(unsigned char*))va(VA_LOAD_PLANTS))(track); if (g_agreed->plants) g_agreed->plants(track); }
static void __stdcall size_of(int* w, int* h, unsigned levels, unsigned flags) {                  // levels: 2 = the file has small ones
    ((void(__stdcall*)(int*, int*, unsigned, unsigned))va(VA_SIZE))(w, h, levels, flags); if (g_agreed->size && levels == 2 && !(flags & 3)) g_agreed->size(w, h);
}
static void world_hooks() {
    if (!g_world || g_agreed) return;
    char name[64]; snprintf(name, sizeof name, "Local\\fo2_project2026_%lu", GetCurrentProcessId());
    HANDLE m = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, 4096, name); bool first = GetLastError() != ERROR_ALREADY_EXISTS;
    g_agreed = m ? (Agreed*)MapViewOfFile(m, FILE_MAP_WRITE, 0, 0, 0) : NULL; if (!g_agreed) { g_log("World settings: no shared memory"); return; }
    if (g_agreed->version < SHARED) { g_agreed->version = SHARED; g_agreed->plants = plants_loaded; g_agreed->size = texture_size; }
    if (!first) return;
    if (!is_call(VA_CALL_PLANTS, VA_LOAD_PLANTS) || !put_call(VA_CALL_PLANTS, (void*)load_plants)) g_log("plants stay as they are: other code than the game's");
    static const unsigned char WAS[] = { 0xFF, 0x96, 0x28, 0x01, 0x00, 0x00 }; unsigned char call[6] = { 0xE8, 0, 0, 0, 0, 0x90 }; *(int32_t*)(call + 1) = (int32_t)((unsigned char*)size_of - va(VA_CALL_SIZE + 5));
    if (*(const unsigned*)va(0x67d688) != VA_SIZE || !put(VA_CALL_SIZE, WAS, call, 6)) g_log("textures stay as they are: other code than the game's");
}
}
