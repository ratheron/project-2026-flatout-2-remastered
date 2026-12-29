// The dark panel behind the lap number, whole again on wide screens (in fo2_menu.asi and fo2_split.asi)
//
// The game's routine for the right panel (0x4bb500) draws a slanted edge, then a body whose width it keeps at [esp+0x10]. On wide screens
// fo2_zoom.dll jumps out of it at 0x4bb572 to work that width out for the wider screen, but throws the result away and comes
// back at 0x4bb57c, behind the instruction that keeps the width. The body is then as wide as what the last routine left on
// the stack. That is the width of the left panel, about right by luck. With another plugin's code between the two calls (Split Screen's
// split_bar) it is anything, mostly 0: only the slanted edges are left. A number also stays behind on the FPU stack each time.
//
// The repair replaces that piece of Zoom (fo2_zoom.dll + 0x6c50). The game's routine and the calls to it stay as they are:
// Split Screen checks and copies them. Whichever plugin comes second sees that the work is done and says nothing.
#pragma once
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include "menuscript.h"

static const unsigned PANEL_CODE = 0x4bb561, PANEL_ON = 0x4bb57c, PANEL_OUT = 0x4bb5b3, PANEL_SCREEN = 0x8da718;   // the width is on the FPU stack; draws the body (edi); leaves it out; -> renderer: +8 width, +0xc height
static const unsigned PANEL_ZOOM = 0x6c50, PANEL_ZOOM_SCALE = 0x100efc, PANEL_ZOOM_BACK = 0xfdde8;                 // Zoom's piece, what it multiplies with, where it goes back to

// The game counts 640 units across and gets the width from that; a wide screen has more (853 at 16:9). 480 down on every screen.
extern "C" { void *g_panel_on, *g_panel_out; }
extern "C" __attribute__((force_align_arg_pointer)) void __cdecl panel_width(float* width) {
    const unsigned char* screen = *(unsigned char**)va(PANEL_SCREEN); int w = *(const int*)(screen + 8), h = *(const int*)(screen + 12);
    if (h > 0 && w * 3 > h * 4) *width += 480.0f * w / h - 640;
}
asm(".globl _panel_body\n_panel_body:\n"               // in the place of Zoom's piece
    "  fstps 0x10(%esp)\n  pushal\n  leal 0x30(%esp), %eax\n  pushl %eax\n  call _panel_width\n  addl $4, %esp\n  popal\n"
    "  cmpl $0, 0x10(%esp)\n  jle 1f\n  movzbl 0x1c(%edi), %eax\n  jmp *_g_panel_on\n"      // as the game: no body if the edge fills it all
    "1:  flds 0x10(%esp)\n  jmp *_g_panel_out\n");
extern "C" void panel_body();

// Does Zoom's piece lead to a panel_body already, of another plugin? The same code but for the addresses in it: at 11 the call, at 32 the jumps.
static bool panel_done(const unsigned char* z) {
    if (*z != 0xE9) return false;
    const unsigned char *there = z + 5 + *(const int*)(z + 1), *mine = (const unsigned char*)panel_body; MEMORY_BASIC_INFORMATION m;
    if (!VirtualQuery(there, &m, sizeof m) || m.State != MEM_COMMIT || !(m.Protect & 0xF0) || (m.Protect & PAGE_GUARD) || there + 32 > (unsigned char*)m.BaseAddress + m.RegionSize) return false;
    return !memcmp(there, mine, 11) && !memcmp(there + 15, mine + 15, 17);
}
static void whole_panel(HMODULE zoom, void (*log)(const char*, ...)) {
    // fld [esp+0x2c]; fsub [eax]; fcom [0.0]; fnstsw ax; test ah, 0x41; (jne; movzx: Zoom's jump) fstp [esp+0x10]; mov ecx, [edi+4]
    static const unsigned char head[] = { 0xD9,0x44,0x24,0x2C, 0xD8,0x20, 0xD8,0x15 }, test[] = { 0xDF,0xE0, 0xF6,0xC4,0x41 }, keep[] = { 0x1C, 0xD9,0x5C,0x24,0x10, 0x8B,0x4F,0x04 }, out[] = { 0x5D, 0xDD,0xD8, 0x5B, 0x5F, 0x5E };
    // movzx eax, [edi+0x1c]; ecx = [esp+0x14] * [PANEL_ZOOM_SCALE], not used; jmp [PANEL_ZOOM_BACK]
    static const unsigned char piece[] = { 0x3E,0x0F,0xB6,0x47,0x1C, 0x83,0xEC,0x04, 0x8B,0x4C,0x24,0x14, 0x83,0xEC,0x04, 0x89,0x0C,0x24, 0xD9,0x04,0x24, 0xD8,0x0D }, back[] = { 0xD9,0x1C,0x24, 0x83,0xC4,0x04, 0x8B,0x0C,0x24, 0x83,0xC4,0x04, 0x8B,0x15 };
    unsigned char *p = va(PANEL_CODE), *b = (unsigned char*)zoom, *z = b + PANEL_ZOOM; DWORD old;
    if (memcmp(p, head, sizeof head) || memcmp(p + 0xc, test, sizeof test) || memcmp(p + 0x16, keep, sizeof keep) || memcmp(va(PANEL_OUT), out, sizeof out)) { log("panel behind the lap number: unexpected bytes at 0x%x (other game build?), left alone", PANEL_CODE); return; }
    char name[40]; snprintf(name, sizeof name, "fo2_panel_%lu", GetCurrentProcessId()); HANDLE one = CreateMutexA(NULL, FALSE, name); if (one) WaitForSingleObject(one, 5000);      // one plugin at a time
    if (!panel_done(z)) {
        bool known = !memcmp(z, piece, sizeof piece) && *(unsigned char**)(z + 0x17) == b + PANEL_ZOOM_SCALE && !memcmp(z + 0x1b, back, sizeof back) && *(unsigned char**)(z + 0x29) == b + PANEL_ZOOM_BACK && z[0x2d] == 0xFF && z[0x2e] == 0xE2 && *(unsigned char**)(b + PANEL_ZOOM_BACK) == va(PANEL_ON);
        g_panel_on = va(PANEL_ON); g_panel_out = va(PANEL_OUT);
        if (!known) log("panel behind the lap number: fo2_zoom.dll is not the version this was made for, left alone");
        else if (!VirtualProtect(z, 5, PAGE_EXECUTE_READWRITE, &old)) log("panel behind the lap number: could not write the code");
        else {
            unsigned char jump[5] = { 0xE9 }; *(int*)(jump + 1) = (int)((unsigned char*)panel_body - (z + 5)); memcpy(z, jump, 5);
            VirtualProtect(z, 5, old, &old); FlushInstructionCache(GetCurrentProcess(), z, 5); log("panel behind the lap number: whole on wide screens");
        }
    }
    if (one) { ReleaseMutex(one); CloseHandle(one); }
}
