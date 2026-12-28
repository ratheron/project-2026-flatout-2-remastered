// The start and the end of a network race, for fo2_steam.cpp: LAN and Steam, with and without computer drivers.
//
//   - The race starts when the host presses the button. The game itself starts it 10 seconds after all PCs have loaded, whether the host is ready or not.
//     Only the host's game decides on that, so the others, also those with an older version of the plugin, need nothing new. In a stunt event every PC
//     starts its own turns, so there the 10 seconds stay: nobody has to wait for somebody who is away.
//   - The race is over as soon as everybody is finished, wrecked or gone. Then every PC shows the results and the way back to the lobby. The game looks at its
//     list only when somebody arrives or drops out, and it hears about the drivers of its own PC through the network. If that word is held up, the list is
//     complete, and there is still only "watch race". So this looks at the list itself. Each PC for its own list.
#pragma once

static const unsigned VA_COUNTS = 0x4de6e4, VA_LIMIT = 0x4de8bc;       // where the 10 seconds begin; where they are asked for
extern "C" { void* g_gameAt; void race_waits(); }
asm(".globl _race_waits\n_race_waits:\n pushl %eax\n movl _g_gameAt, %eax\n movl (%eax), %eax\n cmpl $2, 0x4ac(%eax)\n jne 1f\n movb $1, 0x28a90(%ebp)\n1: popl %eax\n ret\n");
static void take_start() {
    static const u8 was[7] = { 0xC6, 0x85, 0x90, 0x8A, 0x02, 0x00, 0x01 }, limit[6] = { 0x38, 0x9D, 0x90, 0x8A, 0x02, 0x00 };
    u8 is[7] = { 0xE8, 0, 0, 0, 0, 0x90, 0x90 }; int32_t to = (int32_t)((u8*)race_waits - va(VA_COUNTS + 5)); memcpy(is + 1, &to, 4); g_gameAt = va(VA_GAME);
    if (memcmp(va(VA_LIMIT), limit, 6) || !put(VA_COUNTS, was, is, 7)) logln("a network race still starts by itself after 10 seconds: other code than expected");
}

// ---- the end -----------------------------------------------------------------------
// The game keeps a list with an entry for every driver of the race. One class of it is for races, one for derbies; stunts have others and are left alone.
static const unsigned G_RACE = 0x9b8;                           // game: the race
static const unsigned VA_LIST = 0x8da5d0, LIST_RACE = 0x66e3b4, LIST_DERBY = 0x66e1a0;
static const unsigned L_FIRST = 0x8, L_RUNS = 0x18, L_LOOK = 0x28;               // list: entries (begin, end); the race runs; somebody has arrived or dropped out: look whether that was the last one
static const unsigned E_DRIVER = 0x4, IS_FINISHED = 0x14, IS_OUT = 0x18, IS_GONE = 0x20;      // entry: his place among all drivers of the race; its functions
static bool g_endWorks;
static bool over_for(u8* e) { return (method(e, IS_FINISHED) | method(e, IS_OUT) | method(e, IS_GONE)) & 0xff; }

static void look_at_list() {                                    // every frame of a race
    static DWORD done; u8 *g = B_GAME, *race = g ? PTR(g, G_RACE) : NULL, *l = *(u8**)va(VA_LIST);
    if (!g_endWorks || !race || !l || U32(g, G_MODE) != MODE_NET || (U32(l, 0) != num(va(LIST_RACE)) && U32(l, 0) != num(va(LIST_DERBY))) || !U32(l, L_RUNS)) { done = 0; return; }
    u8 **e = (u8**)PTR(l, L_FIRST), **end = (u8**)PTR(l, L_FIRST + 4); int all = (int)(end - e), over = 0;
    if (all < 1 || all > (int)(PTR(race, R_PLAYERS + 4) - PTR(race, R_PLAYERS)) / 4) return;
    for (; e < end; e++) over += over_for(*e);
    DWORD now = GetTickCount() | 1; if (over < all) { done = 0; return; }
    if (!done) done = now;
    else if (now - done > 1000 && !U32(l, L_LOOK)) { U32(l, L_LOOK) = 1; done = now; logln("race: all %d drivers are finished or out, but the game had not noticed: the results come now", all); }
}
static void take_end() {
    static const struct { unsigned at; u8 is[4]; } CODE[] = { { 0x47d59c, { 0x39, 0x5F, 0x28, 0x0F } }, { 0x47b345, { 0x39, 0x6B, 0x28, 0x0F } }, { 0x47d5cb, { 0xE8, 0x20, 0xCC, 0xFF } }, { 0x47b48d, { 0xE8, 0x5E, 0xED, 0xFF } },
        { 0x47a1f0, { 0x8B, 0x4F, 0x0C, 0x53 } }, { LIST_RACE + 0x20, { 0x40, 0xD5, 0x47, 0x00 } }, { LIST_DERBY + 0x20, { 0xE0, 0xB2, 0x47, 0x00 } } };
    g_endWorks = true; for (auto& c : CODE) g_endWorks = g_endWorks && !memcmp(va(c.at), c.is, 4);
    if (!g_endWorks) logln("the end of a network race stays as the game has it: other code than expected");
}
