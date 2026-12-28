// The host throws somebody out of his lobby, or bans him for as long as that lobby is open. For fo2_steam.cpp: LAN and Steam. The buttons are in MENU_SCRIPT, the way through Steam is in steam_out.h.
//
// Only the host needs this. The game itself can throw a player out: the host marks him, that goes to everybody, and two seconds later every PC closes its connection to him, also those with
// an older version. The host's vote ends like that. Here the host decides alone, and his PC does not count on the mark: it sets it again if it is gone, and closes the connection itself.
//   - The one who is meant is kept from the moment his row is chosen: his id in the game, his connection and his Steam account. Rows may change while the question is open. If he has left,
//     nothing happens to anybody else.
//   - Banned is the Steam account behind the connection. Steam vouches for it with every message; the other PC's own words do not count. Without one (LAN) there is no ban.
//   - A computer driver is thrown out as before (steam_bots.h), and never banned.
//   - Not in a race: the host ends it, and then everybody is back in the lobby.
#pragma once

static const unsigned P_KICKED = 0x120, F_IS = 0xc, C_ADDRESS = 0x2c;         // player: "thrown out", a field that all PCs share; connection: the address its messages come from
static bool g_kickWorks;
struct Pick { bool is, driver; u8 uid[8]; unsigned peer; uint64_t id; wchar_t name[32]; };
static Pick g_pick;                              // whose row is chosen
static struct { bool is; u8 uid[8]; unsigned peer; DWORD since; } g_going[BOT_PLACES];      // thrown out, still on the list
static struct { bool is; unsigned connection; uint64_t id; } g_cameIn[16]; static unsigned g_cameAt;       // who let in as which connection: later its messages may take a way through another PC
static uint64_t g_lift; static wchar_t g_liftName[32];

static void mark(u8* o) { u8* f = o + P_KICKED; f[F_IS] = 1; f[4] = 1; PTR(f, 8)[0x94] = 1; }        // as at 0x4f1213
// The Steam account behind a connection; 0: not known. The two locks are never held together.
static uint64_t account_of(unsigned peer) {
    uint32_t ip = 0; bool there = false;
    { u8* t = PTR(B_NET, 0xd4); guard::Locked l(t); u8* c = guard::connection(t, guard::C_ID, peer); if (c && !c[guard::C_CLOSED]) { there = true; if (c[guard::C_DIRECT]) ip = ntohl(U32(c, C_ADDRESS)); } }
    uint64_t id = 0; if (made_up(ip)) { EnterCriticalSection(&g_cs); if (Peer* p = find_ip(ip)) id = p->id; LeaveCriticalSection(&g_cs); }
    if (there && !ip) for (auto& e : g_cameIn) if (e.is && e.connection == peer) id = e.id;
    return id;
}
static bool not_welcome(unsigned peer) {         // somebody is being let in (steam_bots.h)
    uint64_t id = account_of(peer); auto* e = &g_cameIn[g_cameAt++ % 16]; for (auto& q : g_cameIn) if (q.is && q.connection == peer) e = &q;
    e->is = true; e->connection = peer; e->id = id; if (!id) return false;
    EnterCriticalSection(&g_cs); bool no = refused(id); if (!no) if (Out* o = find_out(id)) if (!o->ban) o->id = 0; LeaveCriticalSection(&g_cs);
    if (no) { static DWORD last; if (not_too_often(last)) logln("player %s is not let in: thrown out or banned", ip_text(ip_of(id))); }
    return no;
}

static u8* on_list(const u8* uid, unsigned peer, int* row) {
    u8* sh = shared(); for (int i = 0, n = player_n(sh); i < n; i++) {
        u8* o = deref(PTR(sh, SH_LIST) + i * 12); if (o && U32(o, P_PEER) == peer && !memcmp(o + P_UID, uid, 8)) { *row = i + 1; return o; }
    }
    return NULL;
}
static bool is_driver(const u8* o) { for (int i = 1; i < local_n(); i++) if (locals()[i] == o) return true; return false; }
static u8* picked(int* row) {                    // the one who was chosen, if he is still there
    if (!g_pick.is || !is_host() || racing()) return NULL;
    u8* o = on_list(g_pick.uid, g_pick.peer, row); return o && !o[P_KICKED + F_IS] ? o : NULL;
}
static const char* pick(int row) {               // the host has chosen a row: what can be done with him?
    g_pick.is = false; if (!g_kickWorks || !is_host() || racing() || local_n() < 1) return NULL;
    u8* sh = shared(); if (row < 1 || row > player_n(sh)) return NULL;
    u8* o = deref(PTR(sh, SH_LIST) + (row - 1) * 12); if (!o || o[P_KICKED + F_IS]) return NULL;
    if (o == locals()[0]) return "self";
    g_pick.driver = is_driver(o); g_pick.peer = U32(o, P_PEER); memcpy(g_pick.uid, o + P_UID, 8);
    if (!g_pick.driver && g_pick.peer == U32(B_NET, 0x64)) return NULL;                         // this PC itself
    g_pick.id = g_pick.driver ? 0 : account_of(g_pick.peer);
    const u8* s = o + P_NAME; const wchar_t* t = U32(s, 0x18) >= 8 ? (const wchar_t*)PTR(s, 4) : (const wchar_t*)(s + 4); unsigned n = U32(s, 0x14); if (n > 31) n = 31;
    for (unsigned i = 0; i < n; i++) g_pick.name[i] = t[i] < 32 ? L' ' : t[i];
    g_pick.name[n] = 0; g_pick.is = true;
    return g_pick.driver ? "driver" : g_pick.id && g_online ? "ban" : "kick";
}
static void let_go(u8* o) {
    mark(o); for (auto& g : g_going) if (!g.is) { g.is = true; memcpy(g.uid, o + P_UID, 8); g.peer = U32(o, P_PEER); g.since = GetTickCount(); return; }
}
static bool throw_picked(bool ban) {
    int row; u8* o = picked(&row); if (!o) return false;
    if (g_pick.driver) { g_pick.is = false; return !ban && throw_out(g_pick.uid); }
    if (ban && (!g_pick.id || !g_online)) return false;
    if (ban && !g_lanShut) {                     // who plays over the home network now may go on
        int k = 0; uint32_t ip[8] = {}; u8* t = PTR(B_NET, 0xd4); guard::Locked l(t);
        for (u8 **c = (u8**)PTR(t, 0x1c), **e = (u8**)PTR(t, 0x20); c < e && k < 8; c++) if (!(*c)[guard::C_CLOSED] && !made_up(ntohl(U32(*c, C_ADDRESS)))) ip[k++] = U32(*c, C_ADDRESS);
        for (k = 0; k < 8; k++) g_lanKnown[k] = ip[k];
    }
    bool kept = !g_pick.id || put_out(g_pick.id, g_pick.name, ban);
    let_go(o); g_pick.is = false;
    if (g_pick.id) { u8* sh = shared(); for (int i = 0, n = player_n(sh); i < n; i++) {                            // after a crash he can be on the list twice
        u8* q = deref(PTR(sh, SH_LIST) + i * 12); if (q && q != o && q != locals()[0] && !is_driver(q) && !q[P_KICKED + F_IS] && account_of(U32(q, P_PEER)) == g_pick.id) let_go(q);
    } }
    logln("player %u %s by the host%s", g_pick.peer, ban ? "banned" : "thrown out", kept ? "" : ", but there is no room left in the list of bans"); return true;
}
static bool somebody_goes() { DWORD now = GetTickCount(); for (auto& g : g_going) if (g.is && now - g.since < 6000) return true; return false; }

// With every update of the lobby and of a race, on the game's thread.
static void look_at_people() {
    if (!B_SESSION || !B_NET) return;
    if (!is_host()) {
        memset(g_cameIn, 0, sizeof g_cameIn); memset(g_going, 0, sizeof g_going); g_pick.is = false;
        uint64_t host = account_of(U32(B_NET, 0x64)); InterlockedExchange(&g_iHost, 0); InterlockedExchange64(&g_hostIs, (LONG64)host); if (host) InterlockedExchange(&g_hostSeen, 1);
        return;
    }
    InterlockedExchange64(&g_hostIs, 0); InterlockedExchange(&g_hostSeen, 1); InterlockedExchange(&g_iHost, g_online); InterlockedExchange(&g_lanShut, bans() > 0);
    for (auto& g : g_going) if (g.is) {
        int row; u8* o = on_list(g.uid, g.peer, &row); if (!o) { g.is = false; continue; }
        if (!o[P_KICKED + F_IS]) mark(o);
        if (GetTickCount() - g.since >= 2000) close_to(g.peer);
    }
}

static int __cdecl lua_host(lua_State* L) {     // FO2Host(what [, number]) -> see below
    const char *s = lua_gettop(L) ? lua_tostring(L, 1) : NULL, *v = lua_gettop(L) > 1 ? lua_tostring(L, 2) : NULL; int n = v ? atoi(v) : 0, row;
    auto is = [s](const char* w) { return s && !strcmp(s, w); };
    auto word = [L](const char* w) { if (!w) return 0; lua_pushstring(L, w); return 1; };
    auto number = [L](int k) { char t[16]; if (k < 1) return 0; snprintf(t, sizeof t, "%d", k); lua_pushstring(L, t); return 1; };
    auto text = [L](const wchar_t* w) { ((void(__cdecl*)(lua_State*, const void*, unsigned))va(0x5b4720))(L, w, 2 * (unsigned)wcslen(w) + 2); return 1; };      // as the game hands over a name
    if (is("able")) return word(g_kickWorks ? "yes" : NULL);
    if (is("look")) { look_at_people(); return 0; }
    if (is("new")) { end_outs(); InterlockedExchange(&g_meOut, 0); InterlockedExchange(&g_newGame, 1); return 0; }              // "Create game"
    if (is("pick")) return word(pick(n));       // chooses the one in this row: "self", "driver", "kick", "ban" (both are possible) or nothing
    if (is("row")) return number(picked(&row) ? row : 0);                                       // where he is now; nothing: he has left
    if (is("name")) return g_pick.is ? text(g_pick.name) : 0;
    if (is("steam") || is("steam banned")) {     // the name on Steam of the one who is chosen, or of the ban that is asked about, if it is another one
        wchar_t w[32]; return (s[5] ? steam_name(g_lift, g_liftName, w) : g_pick.is && steam_name(g_pick.id, g_pick.name, w)) ? text(w) : 0;
    }
    if (is("kick") || is("ban")) return word(throw_picked(*s == 'b') ? "yes" : NULL);
    if (is("going")) return word(somebody_goes() ? "yes" : NULL);
    if (is("bans")) return number(bans());
    if (is("banned")) { EnterCriticalSection(&g_cs); Out* o = ban_number(n); g_lift = o ? o->id : 0; if (o) wcscpy(g_liftName, o->name); LeaveCriticalSection(&g_cs); return g_lift ? text(g_liftName) : 0; }
    if (is("lift")) {
        EnterCriticalSection(&g_cs); Out* o = find_out(g_lift); if (o) o->id = 0; g_lift = 0; LeaveCriticalSection(&g_cs);
        if (o) logln("a ban is lifted, %d left", bans());
        return word(o ? "yes" : NULL);
    }
    if (is("out")) return number(g_meOut);       // the host has thrown this player out: 1, banned: 2
    if (is("welcome")) { InterlockedExchange(&g_meOut, 0); return 0; }                          // looks for another game
    return 0;
}
static void take_kick() {
    static const u8 MARK[] = { 0x05, 0x20, 0x01, 0, 0, 0xC6, 0x40, 0x0C, 0x01, 0xC6, 0x40, 0x04, 0x01, 0x8B, 0x40, 0x08 };
    g_kickWorks = g_lobbyWorks && !memcmp(va(0x4f1213), MARK, sizeof MARK); if (!g_kickWorks) logln("lobby: the host cannot throw anybody out alone: other code than expected");
}
