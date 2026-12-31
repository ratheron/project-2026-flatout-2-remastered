// A larger memory for the menu scripts (in fo2_menu.asi and others; mods that bring menu scripts of their own need it)
//
// The game gives its scripts one block of 3 MB, made once at the start and emptied before the menus and before a race. When it is full, the
// next request ends the game with "Fatal error: Runtime error", however much memory is free otherwise. The scripts also tidy up only when
// they have grown to twice of what was left the last time, so more than 1.5 MB of living data is already too much.
//
// Several plugins may do this: the size stands in one place of the game, the first one writes it, a larger one raises it, nobody lowers it.
#pragma once
#include <windows.h>
#include <string.h>

namespace script_memory {
static const unsigned AT_START = 0x6500a0, SIZE_AT = 0x6500af, EMPTY = 0x5506d0, ARENA = 0x69c8f0 + 0x1c, NEW_ = 0x6035ce, FREE_ = 0x6023ed;     // where the block is made, the number in it, the function that empties it, -> what is known about the block
static const unsigned BLOCK = 0x318 / 4, SIZE = 0x31c / 4, GAME = 0x300000;

static bool same(unsigned va, const unsigned char* b, size_t n) { return !memcmp((void*)va, b, n); }
static bool known_game() {
    static const unsigned char start[] = { 0x53, 0x68, 0xf4, 0xc8, 0x69, 0x00, 0xff, 0x15, 0xbc, 0x20, 0x65, 0x00, 0x33, 0xdb, 0xb8 }, after[] = { 0xb9, 0xf0, 0xc8, 0x69, 0x00, 0xc7, 0x05, 0xf0, 0xc8, 0x69, 0x00, 0x00, 0xb0, 0x67, 0x00 },
        empty[] = { 0x56, 0x57, 0x8b, 0xf1, 0x8b, 0xf8, 0x8b, 0x46, 0x1c, 0x85, 0xc0, 0x75, 0x1a, 0x68, 0x20, 0x03, 0x00, 0x00, 0xe8 }, block[] = { 0x89, 0x86, 0x18, 0x03, 0x00, 0x00, 0x89, 0xbe, 0x1c, 0x03, 0x00, 0x00 },
        new_[] = { 0xff, 0x35, 0xbc, 0x30, 0x6a, 0x00, 0xff, 0x74, 0x24, 0x08, 0xe8 }, free_[] = { 0x6a, 0x0c, 0x68, 0xf0, 0x8d, 0x65, 0x00, 0xe8 };
    return GetModuleHandleA(NULL) == (HMODULE)0x400000 && same(AT_START, start, sizeof start) && same(SIZE_AT + 4, after, sizeof after) && same(EMPTY, empty, sizeof empty) && same(0x55073a, block, sizeof block) && same(NEW_, new_, sizeof new_) && same(FREE_, free_, sizeof free_);
}
// once, from DllMain. wanted: bytes, a multiple of 1 MB. log may be NULL
static void start(void (*log)(const char*, ...), unsigned wanted = 0x800000) {
    const char* said; unsigned is = 0;
    if (!known_game()) said = "another version of the game, left alone";
    else if ((is = *(unsigned*)SIZE_AT) < GAME || (is & 0xfffff)) said = "something else stands there, left alone";
    else {
        DWORD old; bool raise = is < wanted;
        if (raise && VirtualProtect((void*)SIZE_AT, 4, PAGE_EXECUTE_READWRITE, &old)) { *(unsigned*)SIZE_AT = wanted; VirtualProtect((void*)SIZE_AT, 4, old, &old); FlushInstructionCache(GetCurrentProcess(), (void*)SIZE_AT, 4); }
        unsigned* a = *(unsigned**)ARENA; is = *(unsigned*)SIZE_AT;
        if (!a) said = !raise ? "large enough already" : is == wanted ? "made larger" : "could not write the code";
        else if (a[SIZE] >= wanted) said = "large enough already";
        else if (a[0] != a[BLOCK] || (((unsigned*)a[0])[1] & ~3u) != a[SIZE]) said = "TOO LATE, the scripts use it already";            // made and in use: it stays as it is
        else if (void* p = ((void*(__cdecl*)(unsigned))NEW_)(wanted)) {      // made, but still empty: another one instead
            ((void(__cdecl*)(void*))FREE_)((void*)a[BLOCK]); a[BLOCK] = a[0] = (unsigned)p; a[1] = 0; a[SIZE] = wanted; ((unsigned*)p)[1] = wanted | 1; said = "made larger (the block was there already, still empty)"; is = wanted;
        } else said = "no memory for a larger one";
    }
    if (log) log("memory of the scripts: %u KB, %s", is / 1024, said);
}
}
