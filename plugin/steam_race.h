// The start and the end of a network race, for fo2_steam.cpp: LAN and Steam, with and without computer drivers.
//
//   - The race starts when the host presses the button. The game itself starts it 10 seconds after all PCs have loaded, whether the host is ready or not.
//     Only the host's game decides on that, so the others, also those with an older version of the plugin, need nothing new. In a stunt event every PC
//     starts its own turns, so there the 10 seconds stay: nobody has to wait for somebody who is away.
//   - The race is over as soon as everybody is finished, wrecked or gone. Then every PC shows the results and the way back to the lobby. The game looks at its
//     list only when somebody arrives or drops out, and it hears about the drivers of its own PC through the network. If that word is held up, the list is
//     complete, and there is still only "watch race". So this looks at the list itself. Each PC for its own list.
//     The other half is the page with the results. On a PC whose last driver is somebody else's, the page hears of that driver before the list does. It finds the
//     race still running, keeps "watch race", and nothing makes it look again. So once the race is over and the page has not been made anew, it is asked for.
//   - Nobody drives any more but computer drivers: the game would wait for them, without a limit as long as none of them has arrived. Now they are out a few seconds
//     after the last player: 5, and 15 if a player has arrived, for those who are close behind; up to 5 more while one of them is just passing somebody. The game does it itself with everybody who is still on the way 60 seconds
//     after the first one has arrived (in a derby: when the time is up), and this only moves its limit. So no times are made up, and the others hear of it as always.
//     The host's game alone does that. As long as a player drives, on whichever PC, nothing changes.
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
static const unsigned L_TIME = 0x24, L_LIMIT = 0x2c;             // list: time of the race in ms; when it ends for everybody who is still driving, -1: never
static const unsigned VA_SEND_NOW = 0x457fd0, SHOW_RESULTS = 0x7e3, ALL_BUTTONS = 4;       // stdcall(queue), eax: event; what the game sends itself when a race is over
static const unsigned VA_PAGES = 0x8da5e0, P_KIND = 0x8, P_STAGE = 0x10, P_OPEN = 0x2c, P_HELD = 0x50;     // the page: 4: results with "watch race", 3: probably the one for a missing controller; 2: made after the end of the race, 4: on the way back; it is on the screen; as long as this is set it takes no results
static const unsigned E_WAY = 0x3c; static const float NEAR_OUT = 25, NEAR_CAR = 8;       // entry of a race: metres driven, a float, as long as he has not arrived
static bool g_endWorks, g_limitWorks, g_pageWorks;
static bool says(u8* e, unsigned what) { return method(e, what) & 0xff; }
static bool over_for(u8* e) { return says(e, IS_FINISHED) || says(e, IS_OUT) || says(e, IS_GONE); }

static void look_at_page(u8* g) {                               // every frame after the end of a race, until the next one runs
    static DWORD since; static bool done; u8* p = *(u8**)va(VA_PAGES);
    if (!g) { since = 0; done = false; return; }
    if (done || !g_pageWorks || !p || U32(g, 0x458) != 2) return;
    if (U32(p, P_STAGE) == 2 || U32(p, P_STAGE) == 4) { done = true; return; }
    DWORD now = GetTickCount() | 1; if (!since) since = now;
    bool watch = U32(p, P_KIND) == 4 && U32(p, P_OPEN); if (now - since <= (watch ? 1000u : 6000u) || U32(p, P_KIND) == 3 || U32(p, P_HELD)) return;       // without the page on the screen: the game shows the wreck for 4 seconds first
    unsigned ev[9] = { SHOW_RESULTS, 0, ALL_BUTTONS, 0xffff, 0 }, *e = ev; void *q = *(void**)va(0x8e8414), *f = va(VA_SEND_NOW); done = true;
    asm volatile("pushal\n pushl %1\n call *%2\n popal" : : "a"(e), "d"(q), "S"(f) : "cc", "memory");
    logln("race: over, but the page still had only 'watch race': the results come now");
}
// Who has not arrived gets his place by the way he has driven, and every PC measures that itself. The others hear a little later that the race is over, and the cars roll on
// until then: whoever passes somebody in that moment would have another place there. So is anybody about to do that?
static bool places_clear(u8** first, u8** end, const u8* g) {
    for (u8** b = first; b < end; b++) if (!over_for(*b) && U32(g, G_TABLE + U32(*b, E_DRIVER) * T_SIZE + T_TYPE) == T_COMPUTER) for (u8** x = first; x < end; x++) {
        if (x == b || says(*x, IS_FINISHED)) continue;
        float ahead = *(float*)(*x + E_WAY) - *(float*)(*b + E_WAY); if (over_for(*x) ? ahead > -2 && ahead < NEAR_OUT : ahead > -NEAR_CAR && ahead < NEAR_CAR) return false;
    }
    return true;
}
static void look_at_list() {                                    // every frame of a race
    static DWORD done, alone; u8 *g = B_GAME, *race = g ? PTR(g, G_RACE) : NULL, *l = *(u8**)va(VA_LIST);
    if (!g_endWorks || !race || !l || U32(g, G_MODE) != MODE_NET || (U32(l, 0) != num(va(LIST_RACE)) && U32(l, 0) != num(va(LIST_DERBY)))) { done = alone = 0; look_at_page(NULL); return; }
    u8 **e = (u8**)PTR(l, L_FIRST), **end = (u8**)PTR(l, L_FIRST + 4); int all = (int)(end - e), over = 0, people = 0, driving = 0, arrived = 0, bots = 0;
    if (all < 1 || all > (int)(PTR(race, R_PLAYERS + 4) - PTR(race, R_PLAYERS)) / 4) return;
    for (; e < end; e++) {
        unsigned at = U32(*e, E_DRIVER); if (at >= (unsigned)all || at >= BOT_PLACES) return;
        bool o = over_for(*e), bot = U32(g, G_TABLE + at * T_SIZE + T_TYPE) == T_COMPUTER; over += o;
        if (bot) bots += !o; else { people++; driving += !o; arrived += says(*e, IS_FINISHED); }
    }
    if (!U32(l, L_RUNS)) { done = alone = 0; look_at_page(over == all ? g : NULL); return; }
    look_at_page(NULL);
    DWORD now = GetTickCount() | 1; int time = (int)U32(l, L_TIME), limit = (int)U32(l, L_LIMIT);
    if (!g_limitWorks || !is_host() || !bots || !people || driving || time <= 0) alone = 0;
    else if (!alone) alone = now;
    else if (DWORD wait = arrived ? 15000 : 5000; now - alone > wait && (limit == -1 || limit > time) && (now - alone > wait + 5000 || U32(l, 0) != num(va(LIST_RACE)) || places_clear((u8**)PTR(l, L_FIRST), end, g))) { U32(l, L_LIMIT) = (unsigned)time; logln("race: no player is driving any more, so it ends for the %d computer drivers still on the way", bots); }
    if (over < all) { done = 0; return; }
    if (!done) done = now;
    else if (now - done > 1000 && !U32(l, L_LOOK)) { U32(l, L_LOOK) = 1; done = now; logln("race: all %d drivers are finished or out, but the game had not noticed: the results come now", all); }
}
static void take_end() {
    static const struct { unsigned at; u8 is[4]; } CODE[] = { { 0x47d59c, { 0x39, 0x5F, 0x28, 0x0F } }, { 0x47b345, { 0x39, 0x6B, 0x28, 0x0F } }, { 0x47d5cb, { 0xE8, 0x20, 0xCC, 0xFF } }, { 0x47b48d, { 0xE8, 0x5E, 0xED, 0xFF } },
        { 0x47a1f0, { 0x8B, 0x4F, 0x0C, 0x53 } }, { LIST_RACE + 0x20, { 0x40, 0xD5, 0x47, 0x00 } }, { LIST_DERBY + 0x20, { 0xE0, 0xB2, 0x47, 0x00 } } };
    g_endWorks = true; for (auto& c : CODE) g_endWorks = g_endWorks && !memcmp(va(c.at), c.is, 4);
    if (!g_endWorks) logln("the end of a network race stays as the game has it: other code than expected");
    static const struct { unsigned at; u8 is[6]; } LIMIT[] = { { 0x47d0f8, { 0x8B, 0x78, 0x2C, 0x83, 0xFF, 0xFF } }, { 0x47d100, { 0x39, 0x7C, 0x24, 0x3C, 0x7C, 0x58 } }, { 0x47acb5, { 0x8B, 0x41, 0x2C, 0x83, 0xF8, 0xFF } } };
    g_limitWorks = g_endWorks; for (auto& c : LIMIT) g_limitWorks = g_limitWorks && !memcmp(va(c.at), c.is, 6);
    static const struct { unsigned at; u8 is[7]; } PAGE[] = { { 0x457fd0, { 0x83, 0xEC, 0x24, 0x53, 0x8B, 0x5C, 0x24 } }, { 0x45b419, { 0xC7, 0x44, 0x24, 0x14, 0xE3, 0x07, 0x00 } }, { 0x4935aa, { 0xC7, 0x45, 0x08, 0x04, 0x00, 0x00, 0x00 } },
        { 0x492f04, { 0xC7, 0x45, 0x10, 0x02, 0x00, 0x00, 0x00 } }, { 0x492ea3, { 0x83, 0x7D, 0x10, 0x04, 0x0F, 0x84, 0xEC } }, { 0x492ead, { 0x8B, 0x45, 0x08, 0x83, 0xF8, 0x03, 0x0F } }, { 0x492eb9, { 0x8B, 0x45, 0x50, 0x85, 0xC0, 0x0F, 0x85 } }, { 0x492ec4, { 0x8B, 0x45, 0x2C, 0x85, 0xC0, 0xA1, 0x10 } },
        { 0x494550, { 0x8B, 0x44, 0x24, 0x04, 0x8B, 0x0D, 0xE0 } }, { 0x492ac1, { 0x8B, 0x4C, 0x24, 0x58, 0x8B, 0x51, 0x08 } } };
    g_pageWorks = g_endWorks; for (auto& c : PAGE) g_pageWorks = g_pageWorks && !memcmp(va(c.at), c.is, 7);
    if (g_endWorks && !g_pageWorks) logln("the page with the results stays as the game has it: other code than expected");
    if (g_endWorks && !g_limitWorks) logln("computer drivers drive on when all players are out: other code than expected");
}
