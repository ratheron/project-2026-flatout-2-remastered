// Whom the host has thrown out of his lobby, for fo2_steam.cpp. The list belongs to that lobby: it holds in all its races and ends with it. It is only in memory.
// A person is his Steam account, as Steam itself names it with every message; never a name or a number that the other PC sends.
//   - For 3 s the way to him stays open: the game tells everybody that he is out, and every PC, whatever its version, closes its connection to him (see steam_kick.h).
//   - After that nothing of him gets through to this PC's game, and nothing is sent to him. With a ban it stays like that. After a kick it ends when he has left the Steam
//     lobby, at the latest after 30 s; then he may come back.
//   - Steam has no way to put a member out of a lobby. As long as he stays in it, the lobby has one place more, so that he does not take anybody's.
//   - He is told why (T_OUT), and the others are told whom to leave out as well. Only the host is believed. Older versions do not know this message and leave it out.
#pragma once

static const DWORD OUT_AFTER = 3000, OUT_KICKED = 30000, OUT_FRESH = 5000; static const int OUT_TELLS = 5, OUT_ROOM = 64, OUT_TOLD = 16;
struct Out { uint64_t id; wchar_t name[32]; bool ban, over; DWORD since, told; int left; };      // left: how often he is still told; over: that lobby is closed. He is free, but does not get the Steam lobby that is left of it
static Out g_out[OUT_ROOM];
static volatile LONG g_iHost;                    // this player is the host now, over Steam
static volatile LONG64 g_hostIs;                 // guest: the account of the PC that the game itself treats as the host; 0: not known
static volatile LONG g_hostSeen;                 // the host of this game has been known already: from then on the owner of the Steam lobby does not stand for him
static uint64_t g_outTold[OUT_TOLD]; static int g_outToldN; static DWORD g_outToldAt;      // guest: whom the host leaves out
static volatile LONG g_meOut; static DWORD g_meOutAt;      // the host has thrown this player out: 1 he may come back, 2 not

static Out* find_out(uint64_t id) { for (Out& o : g_out) if (id && o.id == id && !o.over) return &o; return NULL; }
static bool was_out(uint64_t id) { for (Out& o : g_out) if (id && o.id == id) return true; return false; }      // also from the lobby that has just been closed
static bool told_out(uint64_t id) { for (int i = 0; i < g_outToldN; i++) if (g_outTold[i] == id) return true; return false; }      // guest: on the host's last list, also when that is old
// Does nothing of him get through any more? With g_cs held; without it (on_session_request) the worst is a wrong answer for one message.
static bool is_out(uint64_t id) {
    DWORD now = GetTickCount();
    if (!g_iHost) return g_outToldN && now - g_outToldAt < OUT_FRESH && told_out(id);
    const Out* o = find_out(id); if (!o) return false; DWORD t = now - o->since; return t >= OUT_AFTER && (o->ban || t < OUT_KICKED);
}
static bool refused(uint64_t id) { const Out* o = find_out(id); return o && (o->ban || GetTickCount() - o->since < OUT_KICKED); }      // is he not to be let in again? From the first moment
static int bans() { int n = 0; for (Out& o : g_out) n += o.id && o.ban && !o.over; return n; }
static void end_outs() { EnterCriticalSection(&g_cs); for (Out& o : g_out) o.over = true; LeaveCriticalSection(&g_cs); }        // the lobby is closed
static Out* ban_number(int n) {                  // the newest is number 1
    DWORD now = GetTickCount(); Out* at[OUT_ROOM]; int k = 0;
    for (Out& o : g_out) if (o.id && o.ban && !o.over) { int i = k++; for (; i > 0 && now - at[i - 1]->since > now - o.since; i--) at[i] = at[i - 1]; at[i] = &o; }
    return n >= 1 && n <= k ? at[n - 1] : NULL;
}
static void tell_out(Out& o, DWORD now) {
    Peer to; memset(&to, 0, sizeof to); to.id = o.id; o.told = now; Head h = make_head(T_OUT); h.tick = o.ban ? 2 : 1; g_way.send(to, &h, sizeof h);
}
static bool put_out(uint64_t id, const wchar_t* name, bool ban) {                                 // he is told at once: that arrives before what the game says
    EnterCriticalSection(&g_cs); Out* o = NULL; for (Out& q : g_out) if (q.id == id) o = &q;
    bool was = o && o->ban && !o->over;
    if (!o) for (Out& q : g_out) if (!q.id) { o = &q; break; }
    if (!o) for (Out& q : g_out) if (!q.ban || q.over) { o = &q; break; }
    if (o) { memset(o, 0, sizeof *o); wcsncpy(o->name, name, 31); o->since = GetTickCount(); o->left = OUT_TELLS; o->ban = ban || was; o->id = id; tell_out(*o, o->since); }
    LeaveCriticalSection(&g_cs); return o != NULL;
}

// The host, every 100 ms, with g_cs held: tells him and the others, and forgets who was only thrown out and has left. in, n: who is in the Steam lobby (in the test mode NULL: everybody).
// Gives how many are in it who should not be; also when the host has left his game and is still in the Steam lobby, until he is in another game.
static int look_at_outs(const uint64_t* in, int n) {
    DWORD now = GetTickCount(); uint64_t list[OUT_TOLD]; int k = 0, here = 0;                    // the time is read with g_cs held: never older than a decision
    for (Out& o : g_out) if (o.id) {
        bool is = !in; for (int i = 0; i < n; i++) is |= in[i] == o.id;
        DWORD t = now - o.since;
        if (!is) o.left = OUT_TELLS;
        if (o.over ? !in || !is || g_iHost || g_hostIs : !o.ban && (is ? !in && t >= OUT_KICKED : t >= OUT_AFTER)) { o.id = 0; continue; }
        if (!is) continue;
        here++; if (!g_iHost || o.over) continue;
        if (t < OUT_AFTER ? now - o.told >= 200 : o.left > 0 && now - o.told >= 1000) {
            tell_out(o, now);
            if (t >= OUT_AFTER && !--o.left) g_way.close(o.id);                 // writing to him has let him write to this PC
        }
        if (is_out(o.id) && k < OUT_TOLD) list[k++] = o.id;
    }
    static DWORD last; static int had; if ((k || had) && now - last >= 1000) {
        last = now; had = k ? 3 : had - 1; unsigned char d[sizeof(Head) + sizeof list]; Head h = make_head(T_OUT); memcpy(d, &h, sizeof h); memcpy(d + sizeof h, list, k * sizeof *list);
        for (Peer& p : g_peers) if (p.used && p.known && !p.visitor && !p.lobby && !is_out(p.id)) g_way.send(p, d, (int)(sizeof h + k * sizeof *list));
    }
    return here;
}
// A guest has got such a message, with g_cs held.
static void hear_out(const Peer& p, uint32_t what, const unsigned char* d, int n) {
    if (g_iHost || p.visitor) return;
    uint64_t host = (uint64_t)g_hostIs;
    if (what) {                                  // about this player himself. On the way into a lobby the game has no host yet: then, and only then, it is the owner of the Steam lobby
        if (what > 2 || p.id != (host ? host : g_hostSeen ? 0 : g_test_mode ? (p.hosts ? p.id : 0) : (uint64_t)g_owner)) return;
        if (!g_meOut) g_meOutAt = GetTickCount();
        InterlockedExchange(&g_meOut, (LONG)what); InterlockedExchange(&g_invited, 0); return;
    }
    if (p.id != host || n % 8 || n > (int)sizeof g_outTold) return;
    memcpy(g_outTold, d, n); g_outToldN = n / 8; g_outToldAt = GetTickCount();
    for (int i = 0; i < g_outToldN; i++) if (g_outTold[i] == host) g_outTold[i] = 0;
}

// The name that somebody has on Steam, if it is another one than in the game: there everybody can call himself what he likes. The game's letters end at 255.
static const char* (*g_steamName)(uint64_t id);
static bool steam_name(uint64_t id, const wchar_t* name, wchar_t* out) {
    const char* s = id && g_steamName ? g_steamName(id) : NULL; wchar_t w[128]; if (!s || !*s || !MultiByteToWideChar(CP_UTF8, 0, s, -1, w, 128)) return false;
    int n = 0; for (; w[n] && n < 31; n++) out[n] = w[n] >= 32 && w[n] < 256 && (w[n] < 127 || w[n] > 160) && w[n] != 173 ? w[n] : L'?';
    out[n] = 0; return wcscmp(out, name) != 0;
}

// Online the host's PC also hears the home network, and there nobody is known by his Steam account. While somebody is banned, a new player has to come through Steam; those who
// played over the home network at the time of the ban may go on.
static volatile LONG g_lanShut; static volatile uint32_t g_lanKnown[8];
static bool lan_shut(uint32_t ip) { if (!g_lanShut || !g_iHost || !g_online) return false; for (uint32_t k : g_lanKnown) if (k == ip) return false; return true; }
