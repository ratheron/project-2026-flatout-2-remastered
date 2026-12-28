// For plugins that need files of a Workshop mod: tells the player when those are gone (the mod
// was removed but the plugin was not uninstalled). The plugin then has to leave the game alone.
// The box comes from a thread of its own: DllMain must not open windows, and the game goes on.
#pragma once
#include <windows.h>
#include <stdio.h>

static char g_missingText[1024];

static DWORD WINAPI missing_box(LPVOID) {
    MessageBoxA(NULL, g_missingText, "FlatOut 2 plugin", MB_OK | MB_ICONERROR | MB_TOPMOST | MB_SETFOREGROUND);
    return 0;
}

static void tell(const char* text) {
    snprintf(g_missingText, sizeof g_missingText, "%s", text);
    HANDLE t = CreateThread(NULL, 0, missing_box, NULL, 0, NULL); if (t) CloseHandle(t);
}

static bool file_there(const char* path) {
    WIN32_FILE_ATTRIBUTE_DATA d;
    return GetFileAttributesExA(path, GetFileExInfoStandard, &d) && !(d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
        && (d.nFileSizeLow || d.nFileSizeHigh);
}

static void tell_missing(const char* plugin, const char* file) {
    snprintf(g_missingText, sizeof g_missingText,
        "%s: the files of its mod are missing, so the plugin stays off.\n\nNot found:\n%s\n\n"
        "To get it back: subscribe to the mod on the Steam Workshop again.\n"
        "To get rid of this message: delete %s from the FlatOut 2 folder.", plugin, file, plugin);
    HANDLE t = CreateThread(NULL, 0, missing_box, NULL, 0, NULL);
    if (t) CloseHandle(t);
}
