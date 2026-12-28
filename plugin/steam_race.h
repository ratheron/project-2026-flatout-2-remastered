// The start of a network race, for fo2_steam.cpp: LAN and Steam, with and without computer drivers.
//
//   - The race starts when the host presses the button. The game itself starts it 10 seconds after all PCs have loaded, whether the host is ready or not.
//     Only the host's game decides on that, so the others, also those with an older version of the plugin, need nothing new. In a stunt event every PC
//     starts its own turns, so there the 10 seconds stay: nobody has to wait for somebody who is away.
#pragma once

static const unsigned VA_COUNTS = 0x4de6e4, VA_LIMIT = 0x4de8bc;       // where the 10 seconds begin; where they are asked for
extern "C" { void* g_gameAt; void race_waits(); }
asm(".globl _race_waits\n_race_waits:\n pushl %eax\n movl _g_gameAt, %eax\n movl (%eax), %eax\n cmpl $2, 0x4ac(%eax)\n jne 1f\n movb $1, 0x28a90(%ebp)\n1: popl %eax\n ret\n");
static void take_start() {
    static const u8 was[7] = { 0xC6, 0x85, 0x90, 0x8A, 0x02, 0x00, 0x01 }, limit[6] = { 0x38, 0x9D, 0x90, 0x8A, 0x02, 0x00 };
    u8 is[7] = { 0xE8, 0, 0, 0, 0, 0x90, 0x90 }; int32_t to = (int32_t)((u8*)race_waits - va(VA_COUNTS + 5)); memcpy(is + 1, &to, 4); g_gameAt = va(VA_GAME);
    if (memcmp(va(VA_LIMIT), limit, 6) || !put(VA_COUNTS, was, is, 7)) logln("a network race still starts by itself after 10 seconds: other code than expected");
}
