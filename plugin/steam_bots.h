// Computer drivers in network games, for fo2_steam.cpp: LAN and Steam.
//
// Only the host needs this. In the lobby a computer driver is one more player of the host's PC, made the way the game
// makes its own players (the console versions let two people on one console play online). So the other PCs, also those
// with an older version of the plugin, need nothing new: for them it is a car of somebody else. In the race the host's
// game drives it as one of its computer drivers, and this file sends its car to the others like a player's.
//   - They are not counted as players: "players 2 of 8" in the list of games means people.
//   - They take free places only. Somebody who joins gets in, and a computer driver leaves for him.
//   - The host throws one out without a vote, and they have no vote themselves.
//   - The menu part is in MENU_SCRIPT (fo2_steam.cpp): the two rows, and as many drivers as set and possible.
//   - Without computer drivers in the race nothing here does anything.
#pragma once
#include "menuscript.h"
#include "handicap.h"

static const int BOTS_MAX = 6, BOT_PLACES = 8;
static int g_botWish, g_botNow, g_botLevel = NORMAL;            // what "Create game" starts with; what this lobby has; how good
static bool g_botCatch = true;                                  // they get faster when they are behind the host and slower when they are ahead, as in the game
static bool g_botsWork;

typedef unsigned char u8;
static u8*& B_GAME = *(u8**)va(0x8e8410); static u8*& B_NET = *(u8**)va(0x8e841c); static u8*& B_SESSION = *(u8**)va(0x8da638);
#define U32(p, o) (*(unsigned*)((u8*)(p) + (o)))
#define U16(p, o) (*(WORD*)((u8*)(p) + (o)))
#define PTR(p, o) (*(u8**)((u8*)(p) + (o)))
static unsigned num(const void* p) { return (unsigned)(uintptr_t)p; }

// The game's functions here take values in registers.
struct Regs { unsigned a, c, d, b, si, di; };
extern "C" unsigned call_regs(unsigned fn, const Regs* r, int n, const unsigned* args);
asm(".globl _call_regs\n_call_regs:\n pushl %ebp\n movl %esp, %ebp\n pushl %ebx\n pushl %esi\n pushl %edi\n movl 16(%ebp), %ecx\n movl 20(%ebp), %edx\n"
    "1: testl %ecx, %ecx\n jz 2f\n pushl -4(%edx,%ecx,4)\n decl %ecx\n jmp 1b\n"
    "2: movl 12(%ebp), %eax\n movl 4(%eax), %ecx\n movl 8(%eax), %edx\n movl 12(%eax), %ebx\n movl 16(%eax), %esi\n movl 20(%eax), %edi\n movl (%eax), %eax\n"
    " call *8(%ebp)\n leal -12(%ebp), %esp\n popl %edi\n popl %esi\n popl %ebx\n popl %ebp\n ret\n");
static unsigned game_fn(unsigned at, Regs r, int n = 0, const unsigned* args = NULL) { return call_regs(num(va(at)), &r, n, args); }
static unsigned method(void* o, int off) { Regs r = { 0, num(o), 0, 0, 0, 0 }; return call_regs(*(unsigned*)(*(u8**)o + off), &r, 0, NULL); }
static u8* deref(const void* ref) { return (u8*)game_fn(0x50dc70, { 0, 0, 0, 0, 0, num(ref) }); }

// ---- the lobby ------------------------------------------------------------------
static const unsigned LAN_SESSION = 0x674bb0, ONLINE_SESSION = 0x677478;     // LAN sessions are used for both buttons, the other kind was for the old online service. Functions of their own: +0x30 throw somebody out, +0x48 somebody asks to join
static const unsigned S_LOCAL = 0x4, S_SHARED = 0x20, S_JOINING = 0xa74, S_FLAGS = 0x216c;      // session: list of this PC's players (begin, end, room), what all PCs share
static const unsigned SH_LIST = 0x820, SH_MAX = 0x134, SH_PEOPLE = 0x13c, SH_MAX_PRIVATE = 0x154, SH_PRIVATE = 0x164;   // shared: players (12 bytes each); places, how many are taken
static const unsigned P_NAME = 0x15c, P_PEER = 0xb4, P_UID = 0xc8, P_LETTER = 0x234;
static u8** locals() { return (u8**)PTR(B_SESSION, S_LOCAL); }
static int local_n() { return B_SESSION ? (int)((u8**)PTR(B_SESSION, S_LOCAL + 4) - locals()) : 0; }
static u8* shared() { return deref(B_SESSION + S_SHARED); }
static int player_n(u8* sh) { return (U32(sh, SH_LIST + 4) - U32(sh, SH_LIST)) / 12; }
static bool is_host() { return B_SESSION && B_SESSION[S_FLAGS] & 1; }
static bool racing() { return B_SESSION && B_SESSION[S_FLAGS] & 0x18; }                             // 0x10: all PCs load the race, 8: it runs
static void set_people(u8* sh, unsigned n) { U32(sh, SH_PEOPLE + 8) = n & 15; sh[SH_PEOPLE] = 1; PTR(sh, SH_PEOPLE + 4)[0x94] = 1; }
static const wchar_t* bot_name(int i) { return (const wchar_t*)game_fn(0x45c4b0, { (unsigned)i, 0, 0, 0, 0, 0 }); }    // the game's own seven drivers

static int places() { u8* sh = shared(); int n = U32(sh, SH_MAX) + U32(sh, SH_MAX_PRIVATE); return n > BOT_PLACES ? BOT_PLACES : n; }
static bool not_too_often(DWORD& last) { DWORD now = GetTickCount(); if (last && now - last < 5000) return false; last = now | 1; return true; }      // for the log: what somebody else can bring about again and again
// The number of a computer driver, 1 to 6: his name, his character and his points go with it. It is in his player's id.
static const unsigned BOT_ID = 0x00b07000;
static int bot_number(const u8* o) { return local_n() ? (int)(U32(o, P_UID) ^ U32(locals()[0], P_UID) ^ BOT_ID) : 0; }
static int bot_at(int i) { return i > 0 && i < local_n() ? bot_number(locals()[i]) : 0; }
static int g_botsOut;                                           // thrown out by the host, one bit each: they leave with the next update of the lobby
static int g_joinRefused;
static int g_came, g_left;                                      // since the last line in the log
static void tell_changes() {                                    // with every update of the lobby: drivers come and go with everybody who joins, so one line for all of it
    static DWORD last; if ((g_came || g_left) && not_too_often(last)) { logln("computer drivers: %d came, %d left, %d are here, %d cars", g_came, g_left, local_n() - 1, player_n(shared())); g_came = g_left = 0; }
}
// How many players this PC has made. Somebody who was let in is on the list only a moment later, but his place is taken at once.
static int taken() { int n = 0; guard::each_player([&](u8*) { n++; }); int on_list = player_n(shared()); return n > on_list ? n : on_list; }

// Every PC has room for eight players and not for one more: the game stops with "Out of poolmememory!". A new player is sent to the others at once, but that
// somebody has left only with the next update. So before a new one comes, send what is waiting (the game does the same after letting somebody in).
static bool send_waiting(int left) {
    u8* rep = B_NET ? PTR(B_NET, 0xd8) : NULL; if (!rep || rep[0x150]) return false;
    static DWORD last; if (left && shared()[0x94] && not_too_often(last)) logln("a new player is held back until the others know who has left (%d computer drivers just now)", left);
    unsigned a[1] = { num(rep) }; game_fn(0x50d8d0, {}, 1, a); return true;
}

struct Ref { u8* o; WORD id; u8 z, pad; u8* list; };
static bool add_bot() {
    u8 *s = B_SESSION, *net = B_NET; int n = local_n(); if (!net || !is_host() || n < 1 || n > BOTS_MAX) return false;
    u8 *sh = shared(), *rep = PTR(net, 0xd8); int all = player_n(sh);
    if (!rep || rep[0x150] || taken() >= places()) return false;                         // never on top of somebody who is coming
    send_waiting(0);
    static u8* room[BOT_PLACES + 1];                                                             // the game's list has room for four
    if (locals() != room) { memcpy(room, locals(), n * 4); for (int i = n; i <= BOT_PLACES; i++) room[i] = room[0]; PTR(s, S_LOCAL) = (u8*)room; PTR(s, S_LOCAL + 4) = (u8*)(room + n); PTR(s, S_LOCAL + 8) = (u8*)(room + BOT_PLACES + 1); }
    int number = 1; for (int used = 1; ; number++) { for (int i = 1; i < n; i++) used |= 1 << (bot_at(i) & 7); if (!(used >> number & 1)) break; }
    u8* host = room[0]; u8* o = (u8*)method(s, 0x40); if (!o) return false;                      // from here on as at 0x4f29e0, where a host lets somebody in
    U32(o, 0x9c) = num(va(0x4f34d0)); PTR(o, 0x98) = s;
    u8** end = (u8**)PTR(rep, 4); PTR(o, 0xa4) = rep; PTR(rep, 4) = (u8*)(end + 1); if (end) *end = o;
    WORD id = U16(rep, 0x148); U16(o, 0x96) = id; U16(rep, 0x148) = id + 1;
    u8 m[8] = { 0x2d, 5, rep[0x14c] }; U16(m, 3) = id; U16(m, 5) = (WORD)method(o, 8);
    { unsigned a[2] = { num(m), 0xffffffff }; game_fn(0x4e7610, { 0, U32(net, 0x124), 0, 0, 0, 0 }, 2, a); }
    if (U16(rep, 0x148) <= id && id != 0xffff) U16(rep, 0x148) = id + 1;
    method(o, 0x10);
    int used = 0, slot = 0;                                                                      // the letter for the place at the start
    for (int i = 0; i < all; i++) { u8* q = deref(PTR(sh, SH_LIST) + i * 12); int l = q ? q[P_LETTER] : 0x40; used |= 1 << (l <= 0x40 ? 0 : (l - 0x41) & 7); }
    while (slot < 7 && used & 1 << slot) slot++;
    Ref ref = { o, U16(o, 0x96), 0, 0, PTR(o, 0xa4) }; U32(o, 0xa0)++;
    { unsigned at[2] = { num(sh + 0x208), (unsigned)all }, a[1] = { num(sh + 0x208) }; game_fn(0x4f5840, { num(at), num(&ref), 0, 0, 0, 0 }, 1, a); }
    deref(&ref); U32(o, 0xa0)--;
    room[n] = o; PTR(s, S_LOCAL + 4) = (u8*)(room + n + 1);
    game_fn(0x4f1690, { num(s), 0, 0, 0, (unsigned)n, 0 });
    U32(o, P_PEER) = U32(net, 0x64); o[0xac] = 1; PTR(o, 0xb0)[0x94] = 1;                       // this PC
    U32(o, P_UID) = U32(host, P_UID) ^ (BOT_ID + number); U32(o, P_UID + 4) = U32(host, P_UID + 4); o[0xbc] = 1; PTR(o, 0xc0)[0x94] = 1;     // an id of its own
    o[P_LETTER] = slot ? 0x41 + slot : 0x40; o[0x22c] = 1; PTR(o, 0x230)[0x94] = 1;
    const wchar_t* name = bot_name(number - 1); unsigned len = (unsigned)wcslen(name);
    struct { void* z; const wchar_t* text; unsigned pad[3], n, room; } w = { NULL, name, {}, len, len < 8 ? 8 : len }; unsigned a[1] = { num(&w) };      // a string as the game has them
    game_fn(0x43a910, { 0xffffffff, 0, 0, num(o + P_NAME), 0, 0 }, 1, a); o[0x154] = 1; PTR(o, 0x158)[0x94] = 1;
    g_came++; return true;
}
// Who leaves is cut off by the game: a player of another PC by closing the connection to it, one of this PC by closing all of them. For a computer driver none is closed.
extern "C" { bool g_botLeaves; void* g_cutOff; void bots_cut_off(); }
asm(".globl _bots_cut_off\n_bots_cut_off:\n cmpb $0, _g_botLeaves\n jne 1f\n jmp *_g_cutOff\n1: ret\n");
static bool remove_bot(int at = 0) {                           // this one of this PC's players, or any
    int n = local_n(); if (!at) { at = n - 1; for (int i = 1; i < n; i++) if (g_botsOut >> (bot_at(i) & 7) & 1) at = i; }     // first of all one who has to go anyway
    if (at < 1 || at >= n || !is_host() || !send_waiting(0)) return false;                      // sent first: a message about his coming that still waits would keep him, and the game stops when it lets go of him while it sends
    u8 *s = B_SESSION, *sh = shared(), **mine = locals(), *o = mine[at]; int number = bot_number(o);
    memmove(mine + at, mine + at + 1, (n - 1 - at) * sizeof *mine); mine[n - 1] = mine[0]; PTR(s, S_LOCAL + 4) -= 4; g_botsOut &= ~(1 << (number & 7));       // whoever still asks for the last one gets the host
    for (int i = 0, all = player_n(sh); i < all; i++) if (deref(PTR(sh, SH_LIST) + i * 12) == o) {
        U32(sh, SH_PEOPLE + 8) = (U32(sh, SH_PEOPLE + 8) + 1) & 15;                               // the game now counts one player less
        unsigned a[3] = { num(s), (unsigned)i, 0xffffffff }; g_botLeaves = true; game_fn(0x4f02f0, {}, 3, a); g_botLeaves = false;
        g_left++; return true;
    }
    return false;
}
static void check_people() {                                    // a host who is suddenly gone takes his computer drivers along, and the new host's game counts them as people
    static int wrong; if (!is_host()) return;
    u8* sh = shared(); unsigned n = player_n(sh) - (local_n() - 1) - U32(sh, SH_PRIVATE);
    if (n == U32(sh, SH_PEOPLE + 8)) wrong = 0;
    else if (++wrong > 60) { logln("%u players counted, there are %u", U32(sh, SH_PEOPLE + 8), n); set_people(sh, n); wrong = 0; }
}
// Somebody asks to join. No computer driver can make room for him in the middle of a race: with all places in use the answer is the game's own "full". And they make room for one
// player at a time, as every PC has only one.
static bool __thiscall may_join(u8* s, u8* who, void* more) {
    if (s == B_SESSION && is_host() && local_n() > 0) for (int k = 0; k < who[0x1e] && k < 4; k++) {     // the ids of the computer drivers are the host's, also while they are not here
        const u8 *id = who + 0x1f + 8 * k, *mine = locals()[0] + P_UID;
        if ((U32(id, 0) ^ U32(mine, 0) ^ BOT_ID) < 8 && U32(id, 4) == U32(mine, 4)) return false;
    }
    if (s == B_SESSION && is_host() && local_n() > 1 && (racing() || who[0x1e] > 1) && taken() + who[0x1e] > places()) {
        static DWORD last; if (not_too_often(last)) logln("somebody wants to join%s with %d cars: full", racing() ? " in the middle of a race" : ", more than one player,", player_n(shared()));
        return false;
    }
    return ((bool(__thiscall*)(u8*, u8*, void*))va(0x518050))(s, who, more);                      // calls 0x4f3560, as LAN sessions do at once
}
static void close_to(unsigned peer) { u8* c = PTR(B_NET, 0xd4); EnterCriticalSection((CRITICAL_SECTION*)(c + 4)); game_fn(0x506ed0, { num(c), 0, 0, 0, 0, peer }); LeaveCriticalSection((CRITICAL_SECTION*)(c + 4)); }
static bool not_welcome(unsigned peer);                         // thrown out by the host (steam_kick.h)
// Somebody joins: the host's game has said yes and now makes the player. From yes to here it can take a while, and the race may have started: if there is no place left then, the player
// is not made and the connection to him ends, as the game does with somebody who gives up while he joins.
static void __thiscall let_in(u8* s, u8* who) {
    if (!who[4] && s == B_SESSION && is_host() && not_welcome(U32(who, 0))) { who[4] = 1; close_to(U32(who, 0)); }
    if (!who[4] && s == B_SESSION && is_host()) {
        int joining = (int)U32(s, S_JOINING);                   // somebody who is still in the list from before a crash counts, too: the others learn of the new one first
        int left = 0; if (!racing()) for (int many = taken() + joining - places(); left < many && local_n() > 1 && remove_bot(); ) left++;
        send_waiting(left);
        if (taken() + joining > BOT_PLACES) {
            who[4] = 1; g_joinRefused++; close_to(U32(who, 0));
            static DWORD last; if (not_too_often(last)) logln("player %u comes too late: %d cars are in the race already (%d times so far)", U32(who, 0), player_n(shared()), g_joinRefused);
        }
    }
    ((void(__thiscall*)(u8*, u8*))va(0x4f26b0))(s, who);
}

// ---- throwing somebody out -------------------------------------------------------
// The host's players vote on that. A computer driver is the host's own matter: he leaves at once, and there is no vote. (With one the game would cut the connections to everybody.)
static const unsigned VA_VOTE = 0x4f25e0, AT_VOTE = 0x698214, VA_OUT[] = { 0x4f11a0, 0x518070 }, AT_OUT[] = { LAN_SESSION + 0x30, ONLINE_SESSION + 0x30 }, SH_VOTE = 0x1ce8, V_VOTERS = 0x720;
static bool throw_out(const u8* id) {                           // true: a computer driver
    if (!is_host() || !id) return false;
    for (int i = 1; i < local_n(); i++) if (!memcmp(locals()[i] + P_UID, id, 8)) {
        g_botsOut |= 1 << (bot_at(i) & 7);
        int stay = 0; for (int k = 1; k < local_n(); k++) if (!(g_botsOut >> (bot_at(k) & 7) & 1)) stay++;
        if (g_botNow > stay) g_botNow = stay;                   // and nobody comes for him
        return true;
    }
    return false;
}
static int __cdecl lua_vote(lua_State* L) {                    // Session:StartKickVote(id)
    const u8* id = ((const u8*(__cdecl*)(lua_State*, int))va(0x5b4550))(L, 2); if (throw_out(id)) return 0;
    int r = ((int(__cdecl*)(lua_State*))va(VA_VOTE))(L); if (!is_host() || local_n() < 2) return r;
    u8* vote = deref(shared() + SH_VOTE); if (!vote) return r;                                   // who votes: everybody but him. A computer driver never does, and without his vote nobody could be thrown out
    u8 *p = PTR(vote, V_VOTERS), *e = PTR(vote, V_VOTERS + 4), *to = p;
    for (; p < e; p += 8) { bool bot = false; for (int i = 1; i < local_n(); i++) if (!memcmp(locals()[i] + P_UID, p, 8)) bot = true; if (!bot) { memmove(to, p, 8); to += 8; } }
    PTR(vote, V_VOTERS + 4) = to; return r;
}
static void __thiscall out_with(u8* s, const u8* id) { if (s != B_SESSION || !throw_out(id)) ((void(__thiscall*)(u8*, const u8*))va(VA_OUT[U32(s, 0) != LAN_SESSION]))(s, id); }

// ---- the list of players ----------------------------------------------------------
// The lobby asks for the players by their place in the list, for as many rows as it counted last. A place that is not there any more gives the last one that is.
static const unsigned VA_GET_PLAYER = 0x4f19d0, AT_GET_PLAYER = 0x6980d0, VA_GET_LOCAL = 0x4f1b00;
static int __cdecl lua_get_player(lua_State* L) {              // Session:GetPlayer(place)
    u8** self = ((u8**(__cdecl*)(lua_State*, int))va(0x5b4550))(L, 1); u8* sh = self && *self ? deref(*self + S_SHARED) : NULL; const char* t = lua_gettop(L) > 1 ? lua_tostring(L, 2) : NULL;
    if (sh && t) {
        int want = atoi(t), n = player_n(sh);
        if (want < 1 || want > n) {
#ifdef GUARD_TRACE
            static unsigned count; logln("test: player %d of %d asked for, %u times", want, n, ++count);
#endif
            char s[16]; sprintf(s, "%d", n < 1 ? 1 : n); lua_settop(L, 1); lua_pushstring(L, s);
            if (n < 1) return ((int(__cdecl*)(lua_State*))va(VA_GET_LOCAL))(L);                  // nobody is on the list: this PC's first player
        }
    }
    return ((int(__cdecl*)(lua_State*))va(VA_GET_PLAYER))(L);
}

// From the start: the game reads its lists of functions for the scripts before the first menu.
static bool g_lobbyWorks;
static void take_lobby() {
    unsigned vote = VA_VOTE, my_vote = num((void*)lua_vote), my_out = num((void*)out_with), get = VA_GET_PLAYER, my_get = num((void*)lua_get_player);
    g_lobbyWorks = U32(va(AT_VOTE), 0) == vote && U32(va(AT_OUT[0]), 0) == VA_OUT[0] && U32(va(AT_OUT[1]), 0) == VA_OUT[1] && U32(va(AT_GET_PLAYER), 0) == get &&
        put(AT_VOTE, &vote, &my_vote, 4) && put(AT_OUT[0], &VA_OUT[0], &my_out, 4) && put(AT_OUT[1], &VA_OUT[1], &my_out, 4) && put(AT_GET_PLAYER, &get, &my_get, 4);
    if (!g_lobbyWorks) logln("lobby: other code than expected");
}

// ---- the race ------------------------------------------------------------------
static const unsigned G_MODE = 0x464, G_RULES = 0x4ac, MODE_NET = 6, G_TABLE = 0x5f4, T_SIZE = 0x44;     // game: players of the race, one entry each:
static const unsigned T_CAR = 0x20, T_SKIN = 0x24, T_TYPE = 0x2c, T_CHARACTER = 0x34, T_PEER = 0x38, T_ID = 0x3c, T_PRIMARY = 0x40; enum { T_HERE = 1, T_REMOTE, T_COMPUTER = 4 };
static const unsigned R_PLAYERS = 0x14, R_LOCAL = 0x20, D_CAR = 0x33c, D_TYPE = 0x36c, D_SENDER = 0x6b4;   // race: all drivers, this PC's (begin, end, room each); driver
static const unsigned VA_SKIN[] = { 0x42fcb1, 0x430fc0 };       // "is it a computer driver (4)?": those have paint files of their own
static int g_raceBots; static unsigned t_car, t_skin;
#include "steam_sync.h"
extern "C" {
void *g_botCount, *g_botMake, *g_botSend, *g_botHandicap;
void __cdecl bots_grid(u8* g) {                                 // before the game counts this PC's players, which gives each of them a part of the screen
    g_raceBots = 0; real_laps(false);
    if (U32(g, G_MODE) == MODE_NET && U32(g, G_RULES) != 2)
        for (int i = 0, here = 0; i < BOT_PLACES; i++) { unsigned& type = U32(g, G_TABLE + i * T_SIZE + T_TYPE); if (type == T_HERE && here++) { type = T_COMPUTER; g_raceBots++; } }
    u8 now = g_raceBots ? 0x7f : 4;                             // here they have a player's paint, as the others see them
    for (unsigned at : VA_SKIN) if (u8 was = *va(at); was != now) put(at, &was, &now, 1);
    if (g_raceBots) logln("race with %d computer drivers, %s%s", g_raceBots, g_botLevel == EASY ? "easy" : g_botLevel == HARD ? "hard" : "normal", g_botCatch ? "" : ", no catch-up");
}
void __cdecl bot_before(u8* g, int i) { u8* t = g + G_TABLE + i * T_SIZE; t_car = U32(t, T_CAR); t_skin = U32(t, T_SKIN); }
u8* __cdecl bot_after(u8* p, u8* g, int i) {                    // the game has given the driver a car of its own choice: back to the one from the lobby
    if (!p || !g_raceBots) return p;
    u8* t = g + G_TABLE + i * T_SIZE; U32(p, 0x340) = U32(t, T_CAR) = t_car; U32(p, 0x344) = U32(t, T_SKIN) = t_skin;
    U32(p, 0x34c) = U32(t, T_CHARACTER); U32(p, 0x350) = 1; U32(p, 0x6bc) = U32(t, T_ID); return p;
}
// Everybody in a network race gets the driver no. 1, the man or the woman of the players. A computer driver looks like the one he is named after instead. Every PC does that for its
// own picture: the number is in the id that goes around anyway, so it also works with a host who has an older version, and a guest with an older version sees what he saw before.
static const unsigned D_MODEL = 0x350, P_OBJECT = 0x96;
static int bot_among(const u8* p) {                             // the number of a computer driver on whichever PC: he came after his host, and their ids belong together
    int n = 0; guard::each_player([&](u8* q) { unsigned k = U32(q, P_UID) ^ U32(p, P_UID) ^ BOT_ID; if (k >= 1 && k <= (unsigned)BOTS_MAX && U32(q, P_UID + 4) == U32(p, P_UID + 4) && U32(q, P_PEER) == U32(p, P_PEER) && U16(q, P_OBJECT) < U16(p, P_OBJECT)) n = (int)k; });
    return n;
}
void* g_botDress; void bots_dress();
void __cdecl bot_looks(u8* d, u8* g) {                          // the game has just filled in who sits in this car
    static const u8 MODEL[BOTS_MAX + 1] = { 1, 2, 3, 2, 4, 3, 4 };       // Jack, Katie, Sofia, Sally, Jason, Ray
    if (U32(g, G_MODE) != MODE_NET || U32(g, G_RULES) == 2 || U32(d, D_TYPE) == T_HERE) return;
    if (const u8* p = guard::player_of(d)) if (int n = bot_among(p)) U32(d, D_MODEL) = MODEL[n];
}
void bots_count(); void bots_make();
}
asm(".globl _bots_dress\n_bots_dress:\n pushal\n pushl %ebp\n pushl %ebx\n call _bot_looks\n addl $8, %esp\n popal\n jmp *_g_botDress\n");       // ebx = the driver, ebp = the game
asm(".globl _bots_count\n_bots_count:\n pushal\n pushl %edx\n call _bots_grid\n addl $4, %esp\n popal\n jmp *_g_botCount\n"
    // eax = number of the driver, one argument: the game. Gives the driver
    ".globl _bots_make\n_bots_make:\n pushl %eax\n pushl %eax\n pushl 12(%esp)\n call _bot_before\n addl $8, %esp\n movl (%esp), %eax\n pushl 8(%esp)\n call *_g_botMake\n"
    " popl %edx\n pushl %edx\n pushl 8(%esp)\n pushl %eax\n call _bot_after\n addl $12, %esp\n ret $4\n");

struct Wide {                                                   // the list of this PC's players, for a moment with the computer drivers
    u8* race; u8* was[3]; u8* l[2 * BOT_PLACES]; int n;
    void on(u8* r) {
        race = r; n = 0; if (!g_raceBots) return;
        for (u8** p = (u8**)PTR(r, R_LOCAL); p < (u8**)PTR(r, R_LOCAL + 4) && n < BOT_PLACES; p++) l[n++] = *p;
        int had = n; for (u8** p = (u8**)PTR(r, R_PLAYERS); p < (u8**)PTR(r, R_PLAYERS + 4) && n < 2 * BOT_PLACES; p++) if (U32(*p, D_TYPE) == T_COMPUTER && U32(*p, D_SENDER)) l[n++] = *p;
        if (n == had) { n = 0; return; }
        memcpy(was, r + R_LOCAL, sizeof was); PTR(r, R_LOCAL) = (u8*)l; PTR(r, R_LOCAL + 4) = PTR(r, R_LOCAL + 8) = (u8*)(l + n);
    }
    void off() { if (n) memcpy(race + R_LOCAL, was, sizeof was); }
};
static void __stdcall bots_send(u8* race) {
    Wide w; w.on(race); static unsigned turn;                   // the game sends the damage of the first one in the list only: they take turns
    if (w.n) for (unsigned k = ++turn % w.n; k; k--) { u8* first = w.l[0]; memmove(w.l, w.l + 1, (w.n - 1) * sizeof first); w.l[w.n - 1] = first; }
    if (w.n) steer_bots(race);
    ((void(__stdcall*)(u8*))g_botSend)(race); w.off();
}
static void __thiscall bots_start(u8* race, unsigned again) {
    real_laps(g_raceBots > 0); ((void(__thiscall*)(u8*, unsigned))va(0x4de960))(race, again); if (!g_raceBots || again) return;
    u8* g = B_GAME;
    for (u8** p = (u8**)PTR(race, R_PLAYERS); p < (u8**)PTR(race, R_PLAYERS + 4); p++) if (U32(*p, D_TYPE) == T_COMPUTER) {
        unsigned one = 1; game_fn(0x43b840, { 0, 0, 0, 0, U32(*p, D_CAR), 0 }, 1, &one); int i = 0;        // from here on its sender is there
        for (u8** q = (u8**)PTR(race, R_PLAYERS); q < (u8**)PTR(race, R_PLAYERS + 4) && i < BOT_PLACES; q++, i++) {
            u8* t = g + G_TABLE + i * T_SIZE; if (U32(*q, D_TYPE) != T_REMOTE || !U32(t, T_PRIMARY) || !U32(*p, D_SENDER)) continue;
            u8* c = PTR(B_NET, 0xd4); EnterCriticalSection((CRITICAL_SECTION*)(c + 4));
            game_fn(0x506c20, { num(c), 0, 0, U32(*p, D_SENDER), 0, U32(t, T_PEER) }); LeaveCriticalSection((CRITICAL_SECTION*)(c + 4));      // to this PC
        }
    }
}
static void __thiscall bots_stop(u8* race) { Wide w; w.on(race); ((void(__thiscall*)(u8*))va(0x4df2d0))(race); w.off(); real_laps(false); }
static void __stdcall bots_handicap(u8* race, void* a, void* b) {
    ((void(__stdcall*)(u8*, void*, void*))g_botHandicap)(race, a, b); if (!g_raceBots) return;
    set_handicap(race, g_botLevel); if (!g_botCatch && U32(B_GAME, G_RULES) != 3) no_catch_up(race, g_botLevel);      // in a derby nobody has to catch up with anybody
}

// The host leaves: everybody else takes his drivers off the count of players too, although they were never on it.
static void bots_bye() { if (is_host() && local_n() > 1) { u8* sh = shared(); set_people(sh, U32(sh, SH_PEOPLE + 8) + local_n() - 1); } }

static void take_looks() {
    static const unsigned DRESS = 0x45dc3c; static const u8 IS[17] = { 0xB8, 1, 0, 0, 0, 0x89, 0x93, 0x4C, 0x03, 0, 0, 0x89, 0x83, 0x50, 0x03, 0, 0 };
    g_botDress = call_now(DRESS, 0x45dfa0); if (!g_botDress || memcmp(va(0x45dc11), IS, sizeof IS) || !put_call(DRESS, (void*)bots_dress)) logln("computer drivers all look like the player's driver: other code than expected");
}

// ---- in and out ---------------------------------------------------------------
// When all plugins are loaded: fo2_split.asi changes two of these calls as well and wants to find them untouched.
static void take_bots() {
    static bool done; if (done) return; done = true;
    static const unsigned COUNT = 0x45cd2a, MAKE = 0x45daaf, SEND = 0x4de658, START = 0x674c20, STOP = 0x674c24, CUT_OFF = 0x4f03e1, MAY_JOIN[] = { LAN_SESSION + 0x48, ONLINE_SESSION + 0x48 }, WAS_JOIN[] = { 0x4f3560, 0x518050 }, LET_IN[] = { 0x4eda7b, 0x4ee133 };
    g_botCount = call_now(COUNT, 0x45dc80); g_botMake = call_now(MAKE, 0x45dd90); g_botSend = call_now(SEND, 0x4df630); g_botHandicap = call_now(VA_CALL_HANDICAP, VA_HANDICAP); g_cutOff = call_now(CUT_OFF, 0x4faf20);
    unsigned start = num(va(0x4de960)), stop = num(va(0x4df2d0)), in = num(va(0x4f26b0)), my_start = num((void*)bots_start), my_stop = num((void*)bots_stop), my_in = num((void*)let_in), my_may = num((void*)may_join);
    bool ok = g_botCount && g_botMake && g_botSend && g_botHandicap && g_cutOff && U32(va(START), 0) == start && U32(va(STOP), 0) == stop && U32(va(MAY_JOIN[0]), 0) == WAS_JOIN[0] && U32(va(MAY_JOIN[1]), 0) == WAS_JOIN[1] && g_lobbyWorks;
    for (unsigned at : LET_IN) ok = ok && U32(va(at), 0) == in;
    for (unsigned at : VA_SKIN) ok = ok && *va(at) == 4;
    // the first bytes of the functions called here
    static const struct { unsigned at; u8 is[4]; } FN[] = { { 0x4f1690, { 0x83, 0xEC, 0x24, 0x53 } }, { 0x4f02f0, { 0x83, 0xEC, 0x38, 0x53 } }, { 0x45c4b0, { 0x83, 0xEC, 0x1C, 0x99 } }, { 0x43a910, { 0x55, 0x56, 0x8B, 0xF0 } }, { 0x50d8d0, { 0x55, 0x8B, 0x6C, 0x24 } } };
    for (auto& f : FN) ok = ok && !memcmp(va(f.at), f.is, 4);
    ok = ok && put_call(COUNT, (void*)bots_count) && put_call(MAKE, (void*)bots_make) && put_call(SEND, (void*)bots_send) && put_call(VA_CALL_HANDICAP, (void*)bots_handicap) && put_call(CUT_OFF, (void*)bots_cut_off) &&
         put(START, &start, &my_start, 4) && put(STOP, &stop, &my_stop, 4) && put(LET_IN[0], &in, &my_in, 4) && put(LET_IN[1], &in, &my_in, 4) && put(MAY_JOIN[0], &WAS_JOIN[0], &my_may, 4) && put(MAY_JOIN[1], &WAS_JOIN[1], &my_may, 4);
    take_looks(); g_botsWork = ok; if (ok) take_sync(); else logln("no computer drivers in network games: other code than expected");
}
static void save_settings();                                    // fo2_steam.cpp
static int __cdecl lua_bots(lua_State* L) {                    // FO2Bots(what [, number]) -> see below
    const char *s = lua_gettop(L) ? lua_tostring(L, 1) : NULL, *v = lua_gettop(L) > 1 ? lua_tostring(L, 2) : NULL;
    static int points[BOTS_MAX + 1]; static char cars[32], told[64]; int n = v ? atoi(v) : 0, r = -1;
    auto is = [s](const char* w) { return s && !strcmp(s, w); };
    if (is("able")) { if (!g_botsWork) return 0; r = 1; }
    else if (is("most")) r = BOTS_MAX;
    else if (is("wish")) r = g_botWish;                         // what "Create game" starts with
    else if (is("now")) r = g_botNow;                           // what this lobby has
    else if (is("set") && v) { g_botNow = g_botWish = n < 0 ? 0 : n > BOTS_MAX ? BOTS_MAX : n; return 0; }
    else if (is("guest")) { g_botNow = g_botsOut = 0; cars[0] = 0; return 0; }      // in somebody else's lobby
    else if (is("new")) { memset(points, 0, sizeof points); cars[0] = told[0] = 0; g_botsOut = 0; return 0; }
    else if (is("level")) { if (v) { g_botLevel = n < EASY || n > HARD ? NORMAL : n; return 0; } r = g_botLevel; }
    else if (is("catch")) { if (v) { g_botCatch = n != 0; return 0; } r = g_botCatch; }
    else if (is("save")) { save_settings(); return 0; }
    else if (is("told")) { if (v) { snprintf(told, sizeof told, "%s", v); return 0; } lua_pushstring(L, told); return 1; }      // what the chat says about them, and to how many people
    else if (is("add")) r = add_bot();
    else if (is("remove")) r = remove_bot(n);
    else if (is("out")) { r = 0; for (int i = local_n() - 1; i > 0; i--) if (g_botsOut >> (bot_at(i) & 7) & 1) r = i; }     // whom the host has thrown out: his place among this PC's players
    else if (is("check")) { check_people(); tell_changes(); return 0; }
    else if (is("bye")) { bots_bye(); return 0; }
    else if (is("woman")) { n = bot_at(n); r = n >= 2 && n <= 4; }                 // the game's names in their order: Jack, Katie, Sofia, Sally, Jason, Ray
    else if (is("dice")) r = rand();
    else if (is("clock")) r = (int)(GetTickCount() & 0xffffff);  // milliseconds; as a Lua number exact to the last one
    else if (is("points") && (n = bot_at(n)) >= 1 && n <= BOTS_MAX) { const char* p = lua_gettop(L) > 2 ? lua_tostring(L, 3) : NULL; if (p) { points[n] = atoi(p); return 0; } r = points[n]; }
    else if (is("cars")) { if (v) { snprintf(cars, sizeof cars, "%s", v); return 0; } lua_pushstring(L, cars); return 1; }      // which cars the lobby allowed when they chose theirs
    char out[16]; snprintf(out, sizeof out, "%d", r); lua_pushstring(L, out); return 1;
}
