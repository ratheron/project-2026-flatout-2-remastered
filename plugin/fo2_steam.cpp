// Multiplayer over Steam (optional plugin)
//
// FlatOut 2's online mode needed GameSpy, later OpenSpy, which closed in December 2026.
// The LAN mode still works. This plugin makes Steam friends look like players on a LAN:
//
//   - Multiplayer > Online now leads to Steam instead of GameSpy: Join game, Create game.
//   - Creating a game opens a Steam lobby. The last row of "Create game" says who can join:
//     public or friends only.
//   - A friend picks "Join game" in the Steam friends list, or accepts an invite
//     (invite key in the game: F9, or the Steam overlay), and lands in the host's lobby.
//   - Public games of everybody and all games of friends are in the list (Multiplayer > Online > Join game).
//   - A host who quits a race takes everybody back to the lobby; the game stays open.
//   - The host can add computer drivers, over Steam and on a LAN ("Create game" and the options in the lobby).
//     Only the host needs version 1.2 for that. See steam_bots.h.
//   - A network race starts when the host presses the button, and the way back to the lobby always comes. See steam_race.h.
//   - The pages for cars and maps show more: steam_pages.h.
//   - The host can throw somebody out of the lobby, or ban him for as long as that lobby is open. See steam_kick.h
//     (the lobby) and steam_out.h (the way through Steam).
//
// How it works. The game talks UDP on two sockets: Port (23756, game traffic) and
// BroadcastPort (23757, "who is hosting?" to 255.255.255.255 and the hosts' answers). A host's
// answer lists up to four of its own addresses, and players then talk to those directly.
//   - Every Steam player gets a made-up address 240.a.b.c (class E, never used on a real
//     network), made from the account number, so all players compute the same one.
//   - The plugin adds the player's own made-up address to the ones the game finds for itself.
//   - A packet to 240.x goes to that player through Steam's relays. A broadcast goes to everyone
//     in the lobby when the player came through Online, and to the LAN when through LAN.
//   - A packet from Steam is handed to the game's own socket on 127.0.0.1, from a socket that
//     belongs to the sender, and the sender's address is put in when the game reads it.
// So the game's own network code is untouched. Real LAN games keep working.
//   - The menu: when the game has loaded its menu scripts, the plugin runs a few lines of its own
//     (MENU_SCRIPT below) that point the Online button at the LAN screens in Steam mode.
//   - A host refuses players whose menu scripts differ from its own (SHA-1), so also players
//     with another menu mod. In Steam mode the plugin compares only the scripts both sides need
//     to agree on: levels.bed (tracks) and classes.bed (car classes).
//
// Settings: fo2_steam.txt next to this file ('#' starts a comment):
//   lobby friends        who can join: friends (default), public, private (only with an invite), off
//                        (what "Create game" starts with; the row there can change it)
//   bots 0               computer drivers, 0 (default) to 6, and
//   difficulty normal    how good they are: easy, normal, hard
//   catchup on           off: they do not get faster when they are behind the host, nor slower when they are ahead
//                        The game writes these three itself when they are changed in the menu.
//
// Purely local: it replaces five entries of the game's import table and five addresses in its
// code, in this process's memory, and ships no game code. It checks the game build (Steam FlatOut2.exe, md5
// 1f8cae2b47276ca134750ba438aa35ca) and leaves any other build alone. Log: fo2_steam.log.
//
// Test mode without Steam (several copies of the game on one PC): FO2_STEAM_TEST=
// <own number>@<udp port>,<other number>@<udp port>,... gives player n the address 240.0.0.n.
// FO2_STEAM_TRACE=1 also logs the packets.

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <mmsystem.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "menuscript.h"
#include "update.h"

// ---- FlatOut2.exe (ImageBase 0x400000) -------------------------------------
static const unsigned IAT_BIND = 0x652344, IAT_HOSTBYNAME = 0x65237c, IAT_OVERLAPPED = 0x652384,
                      IAT_RECVFROM = 0x65238c, IAT_SENDTO = 0x652390;
static const unsigned VA_PORT = 0x69c310, VA_BCAST_PORT = 0x69c314;   // the two port settings
static const unsigned VA_NET = 0x8e841c;       // -> the network object; fields below
static const unsigned VA_GAME = 0x8e8410, GAME_WHAT = 0x458;     // -> the game; what runs: 1 the menus, 2 a race, 0 in between
static const unsigned NET_HOSTING = 0x60, NET_SEARCHING = 0x61, NET_ANSWERING = 0x62, NET_STATE = 0xc8;
// The game's send and receive calls, to recognise the build: call dword ptr [WSASendTo / WSARecvFrom]
static const unsigned VA_CALL_SEND = 0x50b3c5, VA_CALL_RECV = 0x50b51b;

// The menu: where it runs main.bed, loads a script file, hashes what it reads and compares the hash
static const unsigned VA_CALL_LOAD = 0x523f3c, VA_LOAD_FILE = 0x523f70,
                      VA_SET_HASH = 0x4a768c, VA_HASH_VAR = 0x8da688, VA_HASH = 0x4a6570,
                      VA_SUM_HOST = 0x4e571f, VA_SUM_JOIN = 0x4eea29, VA_SUM = 0x8d7800, VA_SUM_KEY = 0x698764;

static HMODULE g_self;
static char g_dir[MAX_PATH];
static CRITICAL_SECTION g_cs;

static void logln(const char* fmt, ...) {
    char path[MAX_PATH]; snprintf(path, sizeof path, "%sfo2_steam.log", g_dir);
    FILE* f = fopen(path, "a"); if (!f) return;
    SYSTEMTIME t; GetLocalTime(&t);
    fprintf(f, "%02d:%02d:%02d.%03d ", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f); fclose(f);
}
// The same while g_cs is held: the game waits for that with every packet, and a line on the disk can take 20 ms. The
// worker writes these lines a moment later (write_later).
static char g_later[2048]; static int g_laterN;
static void later(const char* fmt, ...) {
    int room = (int)sizeof g_later - g_laterN; if (room < 200) return;
    va_list ap; va_start(ap, fmt); int n = _vsnprintf(g_later + g_laterN, 199, fmt, ap); va_end(ap);
    if (n < 0) n = 199; g_later[g_laterN + n] = 0; g_laterN += n + 1;
}
static void write_later() {
    if (!g_laterN) return;
    static char lines[sizeof g_later]; EnterCriticalSection(&g_cs); int n = g_laterN; memcpy(lines, g_later, n); g_laterN = 0; LeaveCriticalSection(&g_cs);
    for (char* s = lines; s < lines + n; s += strlen(s) + 1) logln("%s", s);
}

static bool peek(const void* at, void* out, size_t n) {
    SIZE_T got = 0; return ReadProcessMemory(GetCurrentProcess(), at, out, n, &got) && got == n;
}

#include "steam_guard.h"

// ---- the real functions ----------------------------------------------------
typedef int (WSAAPI *bind_t)(SOCKET, const sockaddr*, int);
typedef hostent* (WSAAPI *hostbyname_t)(const char*);
typedef BOOL (WSAAPI *overlapped_t)(SOCKET, LPWSAOVERLAPPED, LPDWORD, BOOL, LPDWORD);
typedef int (WSAAPI *recvfrom_t)(SOCKET, LPWSABUF, DWORD, LPDWORD, LPDWORD, sockaddr*, LPINT, LPWSAOVERLAPPED, LPWSAOVERLAPPED_COMPLETION_ROUTINE);
typedef int (WSAAPI *sendto_t)(SOCKET, LPWSABUF, DWORD, LPDWORD, DWORD, const sockaddr*, int, LPWSAOVERLAPPED, LPWSAOVERLAPPED_COMPLETION_ROUTINE);
static bind_t real_bind; static hostbyname_t real_hostbyname; static overlapped_t real_overlapped;
static recvfrom_t real_recvfrom; static sendto_t real_sendto;

static bool g_test_mode;           // several copies on this PC, without Steam
static bool g_trace;               // test mode: log every packet
static void trace(const char* what, uint32_t ip, unsigned port, const unsigned char* d, int n) {
    static LONG count; if (!g_trace || InterlockedIncrement(&count) > 4000) return;
    char h[3 * 48 + 1]; h[0] = 0; for (int i = 0; i < n && i < 48; i++) sprintf(h + 3 * i, "%02x ", d[i]);
    logln("%s %u.%u.%u.%u:%u  %d bytes: %s", what, ip >> 24, (ip >> 16) & 255, (ip >> 8) & 255, ip & 255, port, n, h);
}

// ---- players ---------------------------------------------------------------
struct Peer {
    uint64_t id;                 // SteamID (test mode: player number)
    uint32_t ip;                 // made-up address, host byte order
    SOCKET   sock[2];            // local sockets that stand for the player's main and broadcast port
    uint16_t local[2];           // their ports on 127.0.0.1, network byte order
    uint16_t port[2];            // the player's real ports, network byte order
    DWORD    heard, greeted;     // tick of the last packet from / greeting to the player
    unsigned in, out;            // packets
    bool     used, known;        // known: heard from at least once
    bool     hosts;              // the player's plugin says it is hosting
    uint64_t lobby;              // the host of a public or a friend's game that is not joined yet: its Steam lobby
    DWORD    seen;               // tick when that lobby was last found
    bool     visitor;            // host: looks at the game, but is not in the lobby (yet)
    bool     barred;             // thrown out by the host: nothing is sent to the player
    DWORD    told;               // tick of the last T_BACK to the player
    DWORD    direct;             // tick of the last packet to the player's main port
};
static Peer g_peers[48];
static uint32_t g_ip;            // own made-up address, 0 = not ready
static volatile LONG g_ready;    // the way to the others works
static volatile LONG g_menu;     // the Online button is ours (otherwise LAN games go over Steam)
static volatile LONG g_online;   // the player came through Online, not through LAN
static volatile LONG g_public;   // the lobby is (going to be) open to everybody, not only to friends
static volatile LONG g_visits;   // hosting now; who may ask although not in the lobby: 1 friends, 2 everybody
static volatile LONG g_invited;  // in a friend's lobby, but not yet in the friend's game: the menu goes there by itself
static volatile LONG g_joining;  // on the way into a friend's lobby
static volatile LONG g_newGame;  // the player has gone to "Create game"
static volatile LONG g_browse;   // tick until which public and friends' games are looked up; 0 = not now
static bool use_steam() { return g_online || !g_menu; }
static bool use_lan() { return !g_online; }

static uint32_t ip_of(uint64_t id) {
    uint32_t ip = 0xF0000000u | ((uint32_t)id & 0x0FFFFFFFu);
    return ip == 0xFFFFFFFFu ? 0xFFFFFFFEu : ip;             // 255.255.255.255 is the broadcast address
}
static bool made_up(uint32_t ip) { return (ip >> 28) == 0xF && ip != 0xFFFFFFFFu; }
static const char* ip_text(uint32_t ip) {
    static __thread char b[4][20]; static __thread int k; k = (k + 1) & 3;
    snprintf(b[k], sizeof b[k], "%u.%u.%u.%u", ip >> 24, (ip >> 16) & 255, (ip >> 8) & 255, ip & 255); return b[k];
}
static uint16_t own_port(int kind) { return htons(*(uint16_t*)va(kind ? VA_BCAST_PORT : VA_PORT)); }

static Peer* find_peer(uint64_t id) { for (Peer& p : g_peers) if (p.used && p.id == id) return &p; return NULL; }
static Peer* find_ip(uint32_t ip) { for (Peer& p : g_peers) if (p.used && p.ip == ip) return &p; return NULL; }

static Peer* add_peer(uint64_t id, uint32_t ip) {
    if (Peer* p = find_peer(id)) return p;
    if (find_ip(ip)) return NULL;                             // the address stands for somebody else already
    for (Peer& p : g_peers) if (!p.used) {
        memset(&p, 0, sizeof p); p.id = id; p.ip = ip;
        for (int k = 0; k < 2; k++) {
            p.sock[k] = socket(AF_INET, SOCK_DGRAM, 0);
            sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            int n = sizeof a;
            if (p.sock[k] == INVALID_SOCKET || real_bind(p.sock[k], (sockaddr*)&a, sizeof a) || getsockname(p.sock[k], (sockaddr*)&a, &n)) {
                later("no local socket for a player (error %d)", WSAGetLastError()); return NULL;
            }
            u_long nb = 1; ioctlsocket(p.sock[k], FIONBIO, &nb);
            p.local[k] = a.sin_port; p.port[k] = own_port(k);
        }
        p.used = true;
        later("player %s added", ip_text(ip));
        return &p;
    }
    later("too many players"); return NULL;
}

static void drop_peer(Peer& p) {
    later("player %s gone (%u packets in, %u out)", ip_text(p.ip), p.in, p.out);
    p.used = false; closesocket(p.sock[0]); closesocket(p.sock[1]);
}

// ---- the way to the others: Steam, or UDP on this PC in test mode -----------
struct Transport { bool (*send)(Peer& to, const void* data, int n); void (*receive)(); void (*close)(uint64_t id); };
static Transport g_way;

#pragma pack(push, 1)
struct Head {                    // in front of every packet between two plugins
    uint8_t  magic, type;        // type: see below
    uint8_t  to_kind;            // T_DATA: 0 = to `to_port`, 1 = to the broadcast port whatever its number; T_HELLO: 1 = I am hosting
    uint8_t  from_kind;          // T_DATA: 0 = from the main socket, 1 = from the broadcast socket
    uint16_t port[2];            // the sender's main and broadcast port, network byte order
    uint16_t to_port;            // network byte order
    uint32_t tick;               // T_HELLO: sender's clock; T_ECHO: the same number back; T_BACK: the number of the race over message; T_OUT: see steam_out.h
};
#pragma pack(pop)
enum { MAGIC = 0xF2, T_DATA = 1, T_HELLO = 2, T_ECHO = 3, T_BACK = 4, T_OUT = 5, MAX_PACKET = 4096 };   // T_BACK: the host ended the race, T_OUT: he has thrown somebody out

static bool g_playing;                                         // in a game's lobby or race, or joining one
static bool hosting() {                                        // did this player create the game (or take it over)?
    uint32_t net = 0, st = 0; uint8_t f = 0;
    bool on = peek(va(VA_NET), &net, 4) && net && peek((void*)(net + NET_HOSTING), &f, 1) && peek((void*)(net + NET_STATE), &st, 4);
    g_playing = on && (f || (st & 0xFFFF)); return on && f;
}
static Head make_head(int type) {
    Head h; memset(&h, 0, sizeof h); h.magic = MAGIC; h.type = (uint8_t)type;
    h.port[0] = own_port(0); h.port[1] = own_port(1); if (type == T_HELLO) h.to_kind = hosting(); return h;
}

static bool is_friend(uint64_t id);
static volatile LONG g_back;                    // when the host last said that the race is over (0: never)
static volatile LONG64 g_owner;                 // SteamID of the current lobby owner (the host); for trusting T_BACK
#include "steam_out.h"
static bool may_visit(uint64_t id) { return !is_out(id) && (g_visits == 2 || (g_visits == 1 && is_friend(id))); }
static volatile DWORD g_back_no, g_back_done;    // the number of that message, and of the last one that counted: it comes several times
static volatile LONG g_ended;                   // host: when this player ended the race for all
static bool in_a_race() {                       // from the moment a race starts to load until it is left
    uint32_t game = 0, what = 0; return peek(va(VA_GAME), &game, 4) && game && peek((void*)(game + GAME_WHAT), &what, 4) && what == 2;
}
// Every 100 ms. The news that the race is over belongs to that race: the host stops telling it when the next one starts to load, and a guest who has left it forgets it.
static void look_at_race() {
    static bool was; bool is = in_a_race(); if (is == was) return;
    was = is; InterlockedExchange(is ? &g_ended : &g_back, 0);
}
// A packet arrived from another player's plugin. Called with g_cs held.
static void arrived(uint64_t from, const unsigned char* d, int n) {
    // Every plugin caps what it sends at MAX_PACKET (see my_sendto); anything else is malformed and left out.
    if (n < (int)sizeof(Head) || n > (int)sizeof(Head) + MAX_PACKET) return;
    Head h; memcpy(&h, d, sizeof h); if (h.magic != MAGIC || is_out(from)) return;
    Peer* p = find_peer(from);
    if (!p && may_visit(from)) {                              // somebody looks at our game
        int n = 0; for (Peer& q : g_peers) n += q.used && q.visitor;
        if (n < 24 && (p = add_peer(from, ip_of(from)))) p->visitor = true;
    }
    if (!p) return;                                           // otherwise only players of the lobby
    p->heard = GetTickCount(); p->port[0] = h.port[0]; p->port[1] = h.port[1];
    if (!p->known) { p->known = true; later("player %s connected", ip_text(p->ip)); p->greeted = 0; }
    if (h.type == T_HELLO) { p->hosts = h.to_kind == 1; Head e = make_head(T_ECHO); e.tick = h.tick; g_way.send(*p, &e, sizeof e); return; }
    if (h.type == T_ECHO) {
        static DWORD last; DWORD now = GetTickCount();
        if (now - last > 30000) { last = now; later("player %s: ping %lu ms", ip_text(p->ip), (unsigned long)(now - h.tick)); }
        return;
    }
    // T_BACK ("the host ended the race, everybody back to the lobby") must come from the game's host.
    // Without this check any joined peer could force the others out of a running race. Only while the
    // host's account is not known (he plays over the home network, or the game is choosing a new one) the
    // owner of the Steam lobby stands for him; in test mode or before we have joined a lobby everybody.
    if (h.type == T_BACK) {
        uint64_t host = (uint64_t)g_hostIs;
        bool from_host = host ? host == from : !told_out(from) && (g_test_mode || !g_owner || (uint64_t)g_owner == from);
        if (from_host && !p->visitor && !p->lobby && h.tick != g_back_done) {
            if (!in_a_race()) g_back_done = h.tick;            // a race this player is not in (not ready when it started, or came later): the next one must not end for them because of it
            else { g_back_no = h.tick; InterlockedExchange(&g_back, (LONG)(GetTickCount() | 1)); }      // whoever still loads it hears it when it is loaded
        }
        return;
    }
    if (h.type == T_OUT) { hear_out(*p, h.tick, d + sizeof h, n - (int)sizeof h); return; }
    if (h.type != T_DATA) return;
    int kind = h.to_kind || h.to_port == own_port(1) ? 1 : 0;
    if (!h.to_kind && h.to_port != own_port(0) && h.to_port != own_port(1)) return;
    sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = own_port(kind);
    trace(kind ? "steam <- (broadcast port)" : "steam <-", p->ip, ntohs(h.port[h.from_kind ? 1 : 0]), d + sizeof h, n - (int)sizeof h);
    sendto(p->sock[h.from_kind ? 1 : 0], (const char*)d + sizeof h, n - (int)sizeof h, 0, (sockaddr*)&a, sizeof a);
    p->in++;
}

// Online the players' real internet addresses stay their own: this PC tells and uses only the made-up ones and those of a home network, for two PCs in one house.
static bool only_private() { return g_online || g_owner; }
static bool private_ip(uint32_t ip) { return ip >> 24 == 10 || ip >> 20 == 0xAC1 || ip >> 16 == 0xC0A8 || ip >> 16 == 0xA9FE; }

// ---- the hooks -------------------------------------------------------------
static SOCKET g_game[2] = { INVALID_SOCKET, INVALID_SOCKET };  // the game's main and broadcast socket

static int WSAAPI my_bind(SOCKET s, const sockaddr* a, int n) {
    sockaddr_in here;
    if (g_test_mode && a && a->sa_family == AF_INET) {         // test: stay inside this PC (no firewall question)
        here = *(const sockaddr_in*)a; here.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a = (sockaddr*)&here; n = sizeof here;
    }
    int r = real_bind(s, a, n);
    if (a && a->sa_family == AF_INET && r == 0) {
        uint16_t port = ((const sockaddr_in*)a)->sin_port;
        for (int k = 0; k < 2; k++) if (port == own_port(k)) { g_game[k] = s; logln("game socket on port %u", ntohs(port)); }
    }
    return r;
}

static int WSAAPI my_sendto(SOCKET s, LPWSABUF b, DWORD nb, LPDWORD sent, DWORD flags, const sockaddr* to, int tn,
                            LPWSAOVERLAPPED ov, LPWSAOVERLAPPED_COMPLETION_ROUTINE cr) {
    if (g_ready && to && to->sa_family == AF_INET) {
        const sockaddr_in* a = (const sockaddr_in*)to; uint32_t ip = ntohl(a->sin_addr.s_addr);
        bool all = ip == 0xFFFFFFFFu;
        if ((all && use_steam()) || made_up(ip)) {
            unsigned char d[sizeof(Head) + MAX_PACKET]; int n = sizeof(Head); DWORD total = 0;
            for (DWORD i = 0; i < nb; i++) {
                total += b[i].len;
                if (b[i].len <= sizeof d - (size_t)n) { memcpy(d + n, b[i].buf, b[i].len); n += b[i].len; }   // no n + len overflow
            }
            if (total == n - sizeof(Head)) {
                Head h = make_head(T_DATA); h.from_kind = s == g_game[1]; h.to_kind = all; h.to_port = a->sin_port;
                memcpy(d, &h, sizeof h);
                trace("steam ->", ip, ntohs(a->sin_port), d + sizeof h, n - (int)sizeof h);
                EnterCriticalSection(&g_cs);
                for (Peer& p : g_peers) if (p.used && !p.barred && (all || p.ip == ip)) { g_way.send(p, d, n); p.out++; if (!all && !h.from_kind) p.direct = GetTickCount(); }
                LeaveCriticalSection(&g_cs);
            } else { static bool said; if (!said) { said = true; logln("a packet of %lu bytes is too long", (unsigned long)total); } }
            if (!all || !use_lan()) { if (sent) *sent = total; return 0; }  // done at once; the game handles that
        } else if (!all && only_private() && !private_ip(ip)) {
            DWORD total = 0; for (DWORD i = 0; i < nb; i++) total += b[i].len;
            if (sent) *sent = total;
            return 0;
        }
    }
    if (to && nb && to->sa_family == AF_INET)
        trace("lan   ->", ntohl(((const sockaddr_in*)to)->sin_addr.s_addr), ntohs(((const sockaddr_in*)to)->sin_port), (unsigned char*)b[0].buf, (int)b[0].len);
    return real_sendto(s, b, nb, sent, flags, to, tn, ov, cr);
}

// Reads that are under way: where the sender's address will be written.
static struct { LPWSAOVERLAPPED ov; sockaddr* from; } g_reads[64];

static void put_sender(sockaddr* from) {
    if (!from || from->sa_family != AF_INET) return;
    sockaddr_in* a = (sockaddr_in*)from;
    if (made_up(ntohl(a->sin_addr.s_addr))) { a->sin_addr.s_addr = 0; return; }              // nobody on a real network has one of the made-up addresses
    if (a->sin_addr.s_addr != htonl(INADDR_LOOPBACK)) { if (lan_shut(a->sin_addr.s_addr)) a->sin_addr.s_addr = 0; return; }
    EnterCriticalSection(&g_cs);
    for (Peer& p : g_peers) if (p.used) for (int k = 0; k < 2; k++) if (p.local[k] == a->sin_port) {
        a->sin_addr.s_addr = htonl(p.ip); a->sin_port = p.port[k]; LeaveCriticalSection(&g_cs); return;
    }
    LeaveCriticalSection(&g_cs);
}

static int WSAAPI my_recvfrom(SOCKET s, LPWSABUF b, DWORD nb, LPDWORD got, LPDWORD flags, sockaddr* from, LPINT fn,
                              LPWSAOVERLAPPED ov, LPWSAOVERLAPPED_COMPLETION_ROUTINE cr) {
    if (ov && from) {                                         // before the call: it may finish on another thread
        EnterCriticalSection(&g_cs);
        int slot = -1;
        for (int i = 0; i < 64; i++) { if (g_reads[i].ov == ov) { slot = i; break; } if (slot < 0 && !g_reads[i].ov) slot = i; }
        if (slot >= 0) { g_reads[slot].ov = ov; g_reads[slot].from = from; }
        LeaveCriticalSection(&g_cs);
    }
    int r = real_recvfrom(s, b, nb, got, flags, from, fn, ov, cr);
    if (r == 0) {                                             // done at once: the game uses it straight away
        DWORD e = WSAGetLastError(); put_sender(from);
        EnterCriticalSection(&g_cs);
        for (int i = 0; i < 64; i++) if (g_reads[i].ov == ov) { g_reads[i].ov = NULL; break; }
        LeaveCriticalSection(&g_cs);
        WSASetLastError(e);
    }
    return r;
}

static BOOL WSAAPI my_overlapped(SOCKET s, LPWSAOVERLAPPED ov, LPDWORD n, BOOL wait, LPDWORD flags) {
    BOOL r = real_overlapped(s, ov, n, wait, flags);
    DWORD e = WSAGetLastError(); sockaddr* from = NULL;
    if (r || e != WSA_IO_INCOMPLETE) {
        EnterCriticalSection(&g_cs);
        for (int i = 0; i < 64; i++) if (g_reads[i].ov == ov) { from = g_reads[i].from; g_reads[i].ov = NULL; break; }
        LeaveCriticalSection(&g_cs);
        if (r) put_sender(from);
    }
    WSASetLastError(e);
    return r;
}

// The game asks for the addresses of this PC by its own name and tells them to the others.
static hostent* WSAAPI my_hostbyname(const char* name) {
    hostent* h = real_hostbyname(name);
    char own[256];
    if (!g_ip || !name || gethostname(own, sizeof own) || _stricmp(own, name)) return h;
    static in_addr ips[4]; static char* list[5]; static char* none[1]; static hostent mine; static char nm[256];
    int n = 0; if (use_steam() || g_test_mode) ips[n++].s_addr = htonl(g_ip);
    // The real ones too, for players on the LAN: the game tries them all and keeps the one that answers. It takes four: those of a home network come first.
    if (g_test_mode) ips[n++].s_addr = htonl(0xC0A84D00u | (g_ip & 255));   // test: a LAN the others cannot reach
    else if (h && h->h_addrtype == AF_INET) for (int home = 1; home >= only_private(); home--)
        for (char** p = h->h_addr_list; *p && n < 4; p++) { in_addr a = *(in_addr*)*p; if (private_ip(ntohl(a.s_addr)) == (home == 1)) ips[n++] = a; }
    if (!n) return only_private() ? NULL : h;                               // none: the game copes with that
    for (int i = 0; i < n; i++) list[i] = (char*)&ips[i];
    list[n] = NULL; strcpy(nm, own);
    mine.h_name = nm; mine.h_aliases = none; mine.h_addrtype = AF_INET; mine.h_length = 4; mine.h_addr_list = list;
    static bool said; if (!said && use_steam()) { said = true; logln("the game now also uses the address %s", ip_text(g_ip)); }
    return &mine;
}

static bool hook(unsigned iat, void* fn, void** real, const char* name) {
    void** p = (void**)va(iat); DWORD old;
    if (!*p) { logln("%s: no import", name); return false; }
    if (!VirtualProtect(p, 4, PAGE_READWRITE, &old)) { logln("%s: could not write the import", name); return false; }
    *real = *p; *p = fn; VirtualProtect(p, 4, old, &old);
    return true;
}

// ---- test mode: UDP between copies on this PC --------------------------------
static SOCKET g_test = INVALID_SOCKET; static uint16_t g_test_port[16]; static uint64_t g_test_id[16]; static int g_tests;

static bool test_send(Peer& to, const void* data, int n) {
    for (int i = 1; i < g_tests; i++) if (g_test_id[i] == to.id) {
        sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = htons(g_test_port[i]);
        return sendto(g_test, (const char*)data, n, 0, (sockaddr*)&a, sizeof a) == n;
    }
    return false;
}
static void test_close(uint64_t) {}
static void test_receive() {
    static unsigned char d[sizeof(Head) + MAX_PACKET]; sockaddr_in a; int an = sizeof a, n;
    while ((n = recvfrom(g_test, (char*)d, sizeof d, 0, (sockaddr*)&a, &an)) != SOCKET_ERROR || WSAGetLastError() == WSAECONNRESET) {
        if (n > 0) for (int i = 1; i < g_tests; i++) if (htons(g_test_port[i]) == a.sin_port) arrived(g_test_id[i], d, n);
        an = sizeof a;
    }
}
static bool test_start(const char* spec) {
    for (const char* p = spec; *p && g_tests < 16; ) {
        unsigned id, port; if (sscanf(p, "%u@%u", &id, &port) != 2) return false;
        g_test_id[g_tests] = id; g_test_port[g_tests++] = (uint16_t)port;
        p = strchr(p, ','); if (!p) break; p++;
    }
    if (g_tests < 2) return false;
    g_test = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = htons(g_test_port[0]);
    if (g_test == INVALID_SOCKET || real_bind(g_test, (sockaddr*)&a, sizeof a)) { logln("test mode: port %u is taken", g_test_port[0]); return false; }
    u_long nb = 1; ioctlsocket(g_test, FIONBIO, &nb);
    g_way.send = test_send; g_way.receive = test_receive; g_way.close = test_close; g_ip = ip_of(g_test_id[0]);
    EnterCriticalSection(&g_cs);
    for (int i = 1; i < g_tests; i++) add_peer(g_test_id[i], ip_of(g_test_id[i]));
    LeaveCriticalSection(&g_cs);
    InterlockedExchange(&g_ready, 1);
    g_trace = getenv("FO2_STEAM_TRACE") != NULL;
    logln("test mode without Steam: this copy is %s", ip_text(g_ip));
    return true;
}

// ---- Steam (steam_api.dll is loaded and started by Zoom's fo2_zoom.dll) -------
#define S_API(ret, name, ...) typedef ret (__cdecl *name##_t)(__VA_ARGS__); static name##_t name
S_API(int, SteamAPI_GetHSteamUser, void);
S_API(void, SteamAPI_RegisterCallback, void*, int);
S_API(void*, SteamAPI_SteamMatchmaking_v009, void);
S_API(void*, SteamAPI_SteamFriends_v017, void);
S_API(void*, SteamAPI_SteamUser_v023, void);
S_API(void*, SteamAPI_SteamUtils_v010, void);
S_API(void*, SteamAPI_SteamNetworkingMessages_SteamAPI_v002, void);
S_API(void*, SteamAPI_SteamNetworkingUtils_SteamAPI_v004, void);
S_API(uint64_t, SteamAPI_ISteamUser_GetSteamID, void*);
S_API(uint64_t, SteamAPI_ISteamMatchmaking_CreateLobby, void*, int, int);
S_API(uint64_t, SteamAPI_ISteamMatchmaking_JoinLobby, void*, uint64_t);
S_API(void, SteamAPI_ISteamMatchmaking_LeaveLobby, void*, uint64_t);
S_API(int, SteamAPI_ISteamMatchmaking_GetNumLobbyMembers, void*, uint64_t);
S_API(uint64_t, SteamAPI_ISteamMatchmaking_GetLobbyMemberByIndex, void*, uint64_t, int);
S_API(bool, SteamAPI_ISteamMatchmaking_SetLobbyData, void*, uint64_t, const char*, const char*);
S_API(uint64_t, SteamAPI_ISteamMatchmaking_RequestLobbyList, void*);
S_API(void, SteamAPI_ISteamMatchmaking_AddRequestLobbyListStringFilter, void*, const char*, const char*, int);
S_API(void, SteamAPI_ISteamMatchmaking_AddRequestLobbyListDistanceFilter, void*, int);
S_API(uint64_t, SteamAPI_ISteamMatchmaking_GetLobbyByIndex, void*, int);
S_API(const char*, SteamAPI_ISteamMatchmaking_GetLobbyData, void*, uint64_t, const char*);
S_API(uint64_t, SteamAPI_ISteamMatchmaking_GetLobbyOwner, void*, uint64_t);
S_API(bool, SteamAPI_ISteamMatchmaking_SetLobbyOwner, void*, uint64_t, uint64_t);
S_API(bool, SteamAPI_ISteamMatchmaking_SetLobbyMemberLimit, void*, uint64_t, int);
S_API(bool, SteamAPI_ISteamNetworkingMessages_AcceptSessionWithUser, void*, const void*);
S_API(void, SteamAPI_ISteamFriends_ActivateGameOverlayInviteDialog, void*, uint64_t);
S_API(bool, SteamAPI_ISteamUtils_IsAPICallCompleted, void*, uint64_t, bool*);
S_API(bool, SteamAPI_ISteamUtils_GetAPICallResult, void*, uint64_t, void*, int, int, bool*);
S_API(int, SteamAPI_ISteamNetworkingMessages_SendMessageToUser, void*, const void*, const void*, uint32_t, int, int);
S_API(int, SteamAPI_ISteamNetworkingMessages_ReceiveMessagesOnChannel, void*, int, void**, int);
S_API(bool, SteamAPI_ISteamNetworkingMessages_CloseSessionWithUser, void*, const void*);
S_API(void, SteamAPI_ISteamNetworkingUtils_InitRelayNetworkAccess, void*);
S_API(void, SteamAPI_SteamNetworkingMessage_t_Release, void*);

S_API(int, SteamAPI_ISteamFriends_GetFriendCount, void*, int);
S_API(uint64_t, SteamAPI_ISteamFriends_GetFriendByIndex, void*, int, int);
S_API(bool, SteamAPI_ISteamFriends_GetFriendGamePlayed, void*, uint64_t, void*);
S_API(bool, SteamAPI_ISteamFriends_HasFriend, void*, uint64_t, int);
S_API(const char*, SteamAPI_ISteamFriends_GetFriendPersonaName, void*, uint64_t);
S_API(bool, SteamAPI_ISteamFriends_SetRichPresence, void*, const char*, const char*);
S_API(bool, SteamAPI_ISteamMatchmaking_RequestLobbyData, void*, uint64_t);
S_API(void*, SteamAPI_SteamUGC_v018, void);
S_API(uint32_t, SteamAPI_ISteamUGC_GetItemState, void*, uint64_t);
S_API(bool, SteamAPI_ISteamUGC_DownloadItem, void*, uint64_t, bool);

static void *s_match, *s_friends, *s_user, *s_utils, *s_msgs, *s_netutils;
static uint64_t g_me, g_lobby, g_call;          // own SteamID, lobby, the running create/join request
static uint64_t g_list;                         // the running request for public lobbies
static bool g_creating, g_from_list;            // g_from_list: the join comes from the game's list, not from Steam
static volatile LONG64 g_friend;                // the last friend's lobby, to try again
static volatile LONG g_given_up;                // the player pressed Cancel while Steam was still opening it
static volatile LONG64 g_wanted;                // lobby to join (from Steam's "Join game")
static int g_type = 1;                          // ELobbyType: 0 private, 1 friends only; -1 off
static const int LOBBY_PLAYERS = 8, CHANNEL = 2;
static const uint64_t ITEM = 3862544616ull;     // this plugin on the Workshop

#pragma pack(push, 1)
struct Identity { int type, size; uint64_t id; char rest[120]; };      // SteamNetworkingIdentity (136 bytes)
#pragma pack(pop)
struct Message { void* data; int size; uint32_t conn; Identity from; };  // start of SteamNetworkingMessage_t
static Identity identity(uint64_t id) { Identity i; memset(&i, 0, sizeof i); i.type = 16; i.size = 8; i.id = id; return i; }

static bool is_friend(uint64_t id) { return s_friends && SteamAPI_ISteamFriends_HasFriend(s_friends, id, 4); }

static bool steam_send(Peer& to, const void* data, int n) {
    Identity i = identity(to.id);
    return SteamAPI_ISteamNetworkingMessages_SendMessageToUser(s_msgs, &i, data, n, 1 | 32, CHANNEL) == 1;  // unreliable, sent at once, reconnects
}
static const char* steam_persona(uint64_t id) { return SteamAPI_ISteamFriends_GetFriendPersonaName(s_friends, id); }
static void steam_close(uint64_t id) { Identity i = identity(id); SteamAPI_ISteamNetworkingMessages_CloseSessionWithUser(s_msgs, &i); }
static void steam_receive() {
    void* m[32]; int n;
    while ((n = SteamAPI_ISteamNetworkingMessages_ReceiveMessagesOnChannel(s_msgs, CHANNEL, m, 32)) > 0) {
        for (int i = 0; i < n; i++) {
            Message* x = (Message*)m[i];
            if (x->from.type == 16) arrived(x->from.id, (const unsigned char*)x->data, x->size);
            SteamAPI_SteamNetworkingMessage_t_Release(m[i]);
        }
        if (n < 32) break;
    }
}

// Steam's C++ callback object, laid out as steam_api.dll (Visual C++) expects it.
struct Callback { void** vt; uint8_t flags; int id; void (*fn)(void*); };
static void __thiscall cb_result(Callback* c, void* data, int, uint32_t, uint32_t) { c->fn(data); }
static void __thiscall cb_run(Callback* c, void* data) { c->fn(data); }
static int  __thiscall cb_size(Callback*) { return 16; }
static void* g_vt[3] = { (void*)cb_result, (void*)cb_run, (void*)cb_size };
static void on_join_requested(void* data) {     // GameLobbyJoinRequested_t: "Join game" or an accepted invite
    InterlockedExchange64(&g_wanted, *(LONG64*)data); logln("Steam: asked to join a friend's game");
}
static Callback g_cb_join = { g_vt, 0, 333, on_join_requested };
static void on_session_request(void* data) {    // SteamNetworkingMessagesSessionRequest_t: somebody who is not in the lobby writes to us
    if (may_visit(((Identity*)data)->id)) SteamAPI_ISteamNetworkingMessages_AcceptSessionWithUser(s_msgs, data);
}
static Callback g_cb_session = { g_vt, 0, 1251, on_session_request };

static bool steam_load() {
    HMODULE m = GetModuleHandleA("steam_api.dll"); if (!m) return false;
    #define GET(name) if (!(name = (name##_t)GetProcAddress(m, #name))) { logln("steam_api.dll has no " #name); g_type = -1; return false; }
    GET(SteamAPI_GetHSteamUser) GET(SteamAPI_RegisterCallback) GET(SteamAPI_SteamMatchmaking_v009) GET(SteamAPI_SteamFriends_v017)
    GET(SteamAPI_SteamUser_v023) GET(SteamAPI_SteamUtils_v010) GET(SteamAPI_SteamNetworkingMessages_SteamAPI_v002)
    GET(SteamAPI_SteamNetworkingUtils_SteamAPI_v004) GET(SteamAPI_ISteamUser_GetSteamID) GET(SteamAPI_ISteamMatchmaking_CreateLobby)
    GET(SteamAPI_ISteamMatchmaking_JoinLobby) GET(SteamAPI_ISteamMatchmaking_LeaveLobby) GET(SteamAPI_ISteamMatchmaking_GetNumLobbyMembers)
    GET(SteamAPI_ISteamMatchmaking_GetLobbyMemberByIndex) GET(SteamAPI_ISteamMatchmaking_SetLobbyData)
    GET(SteamAPI_ISteamFriends_ActivateGameOverlayInviteDialog) GET(SteamAPI_ISteamUtils_IsAPICallCompleted) GET(SteamAPI_ISteamUtils_GetAPICallResult)
    GET(SteamAPI_ISteamNetworkingMessages_SendMessageToUser) GET(SteamAPI_ISteamNetworkingMessages_ReceiveMessagesOnChannel)
    GET(SteamAPI_ISteamNetworkingMessages_CloseSessionWithUser) GET(SteamAPI_ISteamNetworkingUtils_InitRelayNetworkAccess)
    GET(SteamAPI_SteamNetworkingMessage_t_Release) GET(SteamAPI_ISteamMatchmaking_RequestLobbyList)
    GET(SteamAPI_ISteamMatchmaking_AddRequestLobbyListStringFilter) GET(SteamAPI_ISteamMatchmaking_AddRequestLobbyListDistanceFilter)
    GET(SteamAPI_ISteamMatchmaking_GetLobbyByIndex) GET(SteamAPI_ISteamMatchmaking_GetLobbyData) GET(SteamAPI_ISteamMatchmaking_GetLobbyOwner)
    GET(SteamAPI_ISteamMatchmaking_SetLobbyOwner) GET(SteamAPI_ISteamMatchmaking_SetLobbyMemberLimit) GET(SteamAPI_ISteamNetworkingMessages_AcceptSessionWithUser)
    GET(SteamAPI_ISteamFriends_GetFriendCount) GET(SteamAPI_ISteamFriends_GetFriendByIndex) GET(SteamAPI_ISteamFriends_GetFriendGamePlayed)
    GET(SteamAPI_ISteamFriends_HasFriend) GET(SteamAPI_ISteamFriends_GetFriendPersonaName) GET(SteamAPI_ISteamFriends_SetRichPresence) GET(SteamAPI_ISteamMatchmaking_RequestLobbyData)
    GET(SteamAPI_SteamUGC_v018) GET(SteamAPI_ISteamUGC_GetItemState) GET(SteamAPI_ISteamUGC_DownloadItem)
    return true;
}

static void take_texts();
static bool steam_start() {
    static bool loaded; if (!loaded && !(loaded = steam_load())) return false;
    if (!SteamAPI_GetHSteamUser()) return false;               // Zoom has not started Steam yet
    s_match = SteamAPI_SteamMatchmaking_v009(); s_friends = SteamAPI_SteamFriends_v017(); s_user = SteamAPI_SteamUser_v023();
    s_utils = SteamAPI_SteamUtils_v010(); s_msgs = SteamAPI_SteamNetworkingMessages_SteamAPI_v002();
    s_netutils = SteamAPI_SteamNetworkingUtils_SteamAPI_v004();
    if (!s_match || !s_friends || !s_user || !s_utils || !s_msgs || !s_netutils) return false;
    g_me = SteamAPI_ISteamUser_GetSteamID(s_user); if (!g_me) return false;
    SteamAPI_ISteamNetworkingUtils_InitRelayNetworkAccess(s_netutils);
    SteamAPI_RegisterCallback(&g_cb_join, g_cb_join.id); SteamAPI_RegisterCallback(&g_cb_session, g_cb_session.id);
    g_way.send = steam_send; g_way.receive = steam_receive; g_way.close = steam_close; g_steamName = steam_persona; g_ip = ip_of(g_me);
    InterlockedExchange(&g_ready, 1);
    logln("Steam is ready; this player is %s", ip_text(g_ip));
    take_texts();
    // Steam looks for updates of Workshop items when it likes; ask for ours now (used from the next start, see update.h)
    if (void* ugc = SteamAPI_SteamUGC_v018()) {
        uint32_t st = SteamAPI_ISteamUGC_GetItemState(ugc, ITEM);                                    // 1 subscribed, 4 installed, 8 update there
        if (st & 1) { bool ok = SteamAPI_ISteamUGC_DownloadItem(ugc, ITEM, true); logln("Workshop item: state %u, asked Steam for an update%s", st, ok ? "" : " (refused)"); }
    }
    // Steam starts the game like this when it was not running yet
    if (const char* c = strstr(GetCommandLineA(), "+connect_lobby ")) {
        uint64_t id = _strtoui64(c + 15, NULL, 10); if (id) { InterlockedExchange64(&g_wanted, (LONG64)id); logln("started by a friend's invite"); }
    }
    return true;
}

static int g_outsHere;                          // how many are in the Steam lobby although the host has thrown them out
static void leave_lobby() {
    if (!g_lobby) return;
    if ((uint64_t)g_owner == g_me && g_outsHere) {              // somebody is in it who has been thrown out: Steam must not make him the next owner
        uint64_t to = 0; EnterCriticalSection(&g_cs); for (Peer& p : g_peers) if (p.used && p.known && !p.visitor && !p.lobby && !p.barred && !was_out(p.id) && (!to || p.hosts)) to = p.id; LeaveCriticalSection(&g_cs);
        if (to) SteamAPI_ISteamMatchmaking_SetLobbyOwner(s_match, g_lobby, to);
    }
    SteamAPI_ISteamMatchmaking_LeaveLobby(s_match, g_lobby); g_lobby = 0; logln("lobby left");
    EnterCriticalSection(&g_cs);
    for (Peer& p : g_peers) if (p.used) { steam_close(p.id); drop_peer(p); }
    LeaveCriticalSection(&g_cs); g_outsHere = 0;
}


static uint64_t number(const char* s) { return s ? _strtoui64(s, NULL, 10) : 0; }

// A public or a friend's game: get in touch with its host, so that the game's own search finds it. Called with g_cs held.
static void found_game(uint64_t lobby, uint64_t host, DWORD now) {
    if (!host || host == g_me) return;
    Peer* p = find_peer(host); if (!p && (p = add_peer(host, ip_of(host)))) p->lobby = lobby;
    if (p && p->lobby) { p->lobby = lobby; p->seen = now; }
}
// Friends who play this game and are in a lobby whose host is a friend too
static void look_at_friends(DWORD now) {
    #pragma pack(push, 4)
    struct { uint64_t game; uint32_t ip; uint16_t port, query; uint64_t lobby; } g;                  // FriendGameInfo_t
    #pragma pack(pop)
    int n = SteamAPI_ISteamFriends_GetFriendCount(s_friends, 4), games = 0; static int was;
    for (int i = 0; i < n; i++) {
        uint64_t f = SteamAPI_ISteamFriends_GetFriendByIndex(s_friends, i, 4); memset(&g, 0, sizeof g);
        if (!SteamAPI_ISteamFriends_GetFriendGamePlayed(s_friends, f, &g) || (g.game & 0xFFFFFF) != 2990 || !g.lobby) continue;
        uint64_t host = number(SteamAPI_ISteamMatchmaking_GetLobbyData(s_match, g.lobby, "host"));
        SteamAPI_ISteamMatchmaking_RequestLobbyData(s_match, g.lobby);                                // for the next look
        if (host && is_friend(host)) { games++; EnterCriticalSection(&g_cs); found_game(g.lobby, host, now); LeaveCriticalSection(&g_cs); }
    }
    if (games != was) { was = games; logln("friends in games: %d", games); }
}
// What friends see of us in Steam. Steam only shows texts that the game's publisher has entered (steam_display); Zoom's module sets
// "#SessionTypeMenu" (Main Menu) in all menus and "#ModeWithRule" in a race: "Online Multiplayer (Race)". So its calls come
// through here, and in a lobby the menu becomes "Online Multiplayer". Steam does not tell a game its own texts.
static bool (__thiscall *real_set_text)(void*, const char*, const char*);
static void (__thiscall *real_clear_texts)(void*);
static volatile LONG g_in_menu = 1, g_texts_gone;  // the last text from Zoom's module was the menu; it has cleared all texts
static void show_place(bool lobby) {
    if (lobby) real_set_text(s_friends, "modetype", "OnlineMultiplayer");
    real_set_text(s_friends, "steam_display", lobby ? "#ModeWithoutRule" : "#SessionTypeMenu");
}
static bool __thiscall my_set_text(void* self, const char* key, const char* v) {
    if (key && v && !strcmp(key, "steam_display")) {
        bool menu = !strcmp(v, "#SessionTypeMenu"); InterlockedExchange(&g_in_menu, menu);
        if (menu && g_lobby) { show_place(true); return true; }
    }
    return real_set_text(self, key, v);
}
static void __thiscall my_clear_texts(void* self) { real_clear_texts(self); InterlockedExchange(&g_in_menu, 0); InterlockedExchange(&g_texts_gone, 1); }
static void take_texts() {                          // ISteamFriends (SteamFriends017): 43 SetRichPresence, 44 ClearRichPresence
    void** vt = *(void***)s_friends; DWORD old;
    const unsigned char* set = (const unsigned char*)SteamAPI_ISteamFriends_SetRichPresence;                 // mov eax, [eax + 0xac]
    if (set[14] != 0x8B || set[15] != 0x80 || *(uint32_t*)(set + 16) != 43 * 4 || !VirtualProtect(vt + 43, 8, PAGE_READWRITE, &old)) { logln("Steam status: not as expected, left alone"); return; }
    *(void**)&real_set_text = vt[43]; *(void**)&real_clear_texts = vt[44]; vt[43] = (void*)my_set_text; vt[44] = (void*)my_clear_texts;
    VirtualProtect(vt + 43, 8, old, &old);
}
static void show_presence(int players) {
    static uint64_t lobby; static int was; if (!real_set_text) return;
    if (g_lobby != lobby && g_in_menu) { show_place(g_lobby != 0); logln("Steam status: %s", g_lobby ? "Online Multiplayer" : "Main Menu"); }
    if (g_lobby != lobby || players != was || (InterlockedExchange(&g_texts_gone, 0) && g_lobby)) {          // who plays together
        char id[24] = "", n[8] = ""; lobby = g_lobby; was = players;
        if (lobby) { snprintf(id, sizeof id, "%llu", (unsigned long long)lobby); snprintf(n, sizeof n, "%d", players); }
        real_set_text(s_friends, "steam_player_group", id); real_set_text(s_friends, "steam_player_group_size", n);
    }
}

static void steam_tick(DWORD now) {
    static DWORD last_play, failed_at, listed; static uint64_t told;
    bool host = hosting() && use_steam(), playing = g_playing && use_steam(), failed = false;
    if (!host) { InterlockedExchange(&g_iHost, 0); end_outs(); }      // who is the host is found out on the game's thread (look_at_people); between two races of a lobby he stays it
    if (!playing) { InterlockedExchange64(&g_hostIs, 0); InterlockedExchange(&g_hostSeen, 0); g_outToldN = 0; }
    if (playing || g_invited) last_play = now;
    // the running request
    if (g_call && SteamAPI_ISteamUtils_IsAPICallCompleted(s_utils, g_call, &failed)) {
        if (g_creating) {                                      // LobbyCreated_t
            struct { int result; int pad; uint64_t lobby; } r; memset(&r, 0, sizeof r);
            if (SteamAPI_ISteamUtils_GetAPICallResult(s_utils, g_call, &r, sizeof r, 513, &failed) && !failed && r.result == 1) {
                g_lobby = r.lobby; told = 0; last_play = now;
                SteamAPI_ISteamMatchmaking_SetLobbyData(s_match, g_lobby, "fo2", "1");
                logln("lobby open (%s)", g_public ? "public" : g_type == 0 ? "private" : "friends");
            } else logln("Steam did not open a lobby (result %d)", r.result);
        } else {                                               // LobbyEnter_t
            struct { uint64_t lobby; uint32_t perm; uint8_t locked, pad[3]; uint32_t response, pad2; } r; memset(&r, 0, sizeof r);
            if (SteamAPI_ISteamUtils_GetAPICallResult(s_utils, g_call, &r, sizeof r, 504, &failed) && !failed && r.response == 1) {
                g_lobby = r.lobby; told = 0; last_play = now; if (!g_from_list && !g_given_up) InterlockedExchange(&g_invited, 1);
                logln(g_from_list ? "in the lobby of the public game" : g_menu ? "in the friend's lobby" : "in the friend's lobby: the game is in the list (Multiplayer > LAN > Join game)");
            } else logln("could not join the lobby (answer %u)", r.response);
            InterlockedExchange(&g_joining, 0);
        }
        g_call = 0; g_creating = false;
    }
    // a friend's game to join; the menu leaves the present game first (see MENU_SCRIPT)
    if (!g_call && (!playing || !g_menu)) if (uint64_t want = (uint64_t)InterlockedCompareExchange64(&g_wanted, 0, 0)) {
        if (want == g_lobby) InterlockedExchange(&g_invited, 1);
        else { InterlockedExchange64(&g_friend, (LONG64)want); InterlockedExchange(&g_given_up, 0); InterlockedExchange(&g_joining, 1); InterlockedExchange(&g_meOut, 0); leave_lobby(); g_creating = g_from_list = false; g_call = SteamAPI_ISteamMatchmaking_JoinLobby(s_match, want); }
        InterlockedCompareExchange64(&g_wanted, 0, (LONG64)want);
    }
    if (playing && g_lobby && (uint64_t)g_wanted == g_lobby) InterlockedExchange64(&g_wanted, 0);   // already there
    // "Create game": a new game gets a Steam lobby of its own, also when this player has just left another one
    if (!playing && InterlockedExchange(&g_newGame, 0) && g_lobby && !g_invited) leave_lobby();
    // own lobby while hosting
    if (host && !g_lobby && !g_call && g_type >= 0 && !g_meOut && now - failed_at > 10000) {
        g_creating = true; failed_at = now; g_call = SteamAPI_ISteamMatchmaking_CreateLobby(s_match, g_public ? 2 : g_type, LOBBY_PLAYERS);
    }
    if (g_lobby && !g_invited && (g_meOut ? now - g_meOutAt > 3000 : !playing && now - last_play > 5000)) leave_lobby();      // thrown out: also while the game still shows its message
    // Steam and the game each choose a new host when the host leaves: the lobby goes to the one who hosts, never to somebody who was thrown out. While such a one is in the Steam lobby
    // and nobody hosts, it goes to any other player before this one leaves it.
    uint64_t owner = g_lobby ? SteamAPI_ISteamMatchmaking_GetLobbyOwner(s_match, g_lobby) : 0;
    InterlockedExchange64(&g_owner, (LONG64)owner);   // so arrived() can trust T_BACK only from the host
    if (g_lobby && owner == g_me) {
        if (host && told != g_me) {
            char me[24]; snprintf(me, sizeof me, "%llu", (unsigned long long)g_me);
            if (SteamAPI_ISteamMatchmaking_SetLobbyData(s_match, g_lobby, "host", me)) told = g_me;
        } else if (!host) {
            uint64_t to = 0, real = (uint64_t)g_hostIs; bool any = !playing && g_outsHere && now - last_play > 3000;
            EnterCriticalSection(&g_cs);
            for (Peer& p : g_peers) if (p.used && p.known && !p.visitor && !p.lobby && (real ? p.hosts && p.id == real : !told_out(p.id) && !was_out(p.id) && (p.hosts || (any && !to)))) to = p.id;
            LeaveCriticalSection(&g_cs);
            if (to && SteamAPI_ISteamMatchmaking_SetLobbyOwner(s_match, g_lobby, to)) logln("the lobby now belongs to %s", ip_text(ip_of(to)));
        }
    }
    InterlockedExchange(&g_visits, !host ? 0 : g_public ? 2 : g_type == 1 ? 1 : 0);
    // public games and those of friends for the game's list
    bool look = g_browse && (LONG)(g_browse - now) > 0 && g_online && !playing && !g_lobby && !g_invited;
    if (look && !g_list && now - listed > 3000) {
        listed = now; look_at_friends(now);
        SteamAPI_ISteamMatchmaking_AddRequestLobbyListStringFilter(s_match, "fo2", "1", 0);
        SteamAPI_ISteamMatchmaking_AddRequestLobbyListDistanceFilter(s_match, 3);                    // worldwide
        g_list = SteamAPI_ISteamMatchmaking_RequestLobbyList(s_match);
    }
    if (g_list && SteamAPI_ISteamUtils_IsAPICallCompleted(s_utils, g_list, &failed)) {                // LobbyMatchList_t
        uint32_t n = 0; bool ok = SteamAPI_ISteamUtils_GetAPICallResult(s_utils, g_list, &n, sizeof n, 510, &failed) && !failed; g_list = 0;
        static uint32_t seen = 0; if (ok && n != seen) { seen = n; logln("public games: %u", n); }
        EnterCriticalSection(&g_cs);
        if (ok && look) for (uint32_t i = 0; i < n && i < 24; i++) {
            uint64_t l = SteamAPI_ISteamMatchmaking_GetLobbyByIndex(s_match, i), h = l ? number(SteamAPI_ISteamMatchmaking_GetLobbyData(s_match, l, "host")) : 0;
            found_game(l, h, now);
        }
        for (Peer& p : g_peers) if (p.used && p.lobby && !playing && now - p.seen > 10000) drop_peer(p);   // closed since
        LeaveCriticalSection(&g_cs);
    }
    // joined a public game from the game's list: into its Steam lobby too, to reach the other players
    if (playing && !host && !g_lobby && !g_call && now - failed_at > 3000) {
        uint64_t want = 0; DWORD newest = 0;
        EnterCriticalSection(&g_cs); for (Peer& p : g_peers) if (p.used && p.lobby && p.direct && (!want || (LONG)(p.direct - newest) > 0)) { want = p.lobby; newest = p.direct; } LeaveCriticalSection(&g_cs);
        if (want) { failed_at = now; g_creating = false; g_from_list = true; InterlockedExchange(&g_meOut, 0); g_call = SteamAPI_ISteamMatchmaking_JoinLobby(s_match, want); }
    }
    // players: those of the lobby, the hosts of public games while looking, visitors as long as they write
    uint64_t id[LOBBY_PLAYERS + OUT_ROOM]; const int most = sizeof id / sizeof *id; int n = g_lobby ? SteamAPI_ISteamMatchmaking_GetNumLobbyMembers(s_match, g_lobby) : 0; if (n > most) n = most;
    for (int i = 0; i < n; i++) id[i] = SteamAPI_ISteamMatchmaking_GetLobbyMemberByIndex(s_match, g_lobby, i);
    EnterCriticalSection(&g_cs);
    for (Peer& p : g_peers) if (p.used) {
        bool in = false; for (int i = 0; i < n; i++) in |= id[i] == p.id;
        if (is_out(p.id)) { drop_peer(p); steam_close(p.id); }
        else if (in) { p.visitor = false; p.lobby = 0; }
        else if (p.visitor ? !g_visits || now - p.heard > 15000 : p.lobby ? g_lobby || (!look && !playing) : true) {
            drop_peer(p); steam_close(p.id);
        }
    }
    for (int i = 0; i < n; i++) if (id[i] && id[i] != g_me && !is_out(id[i])) add_peer(id[i], ip_of(id[i]));
    int outs = look_at_outs(id, n);
    LeaveCriticalSection(&g_cs);
    static uint64_t limited; static int limit, most_out; if (g_lobby != limited) { limited = g_lobby; limit = LOBBY_PLAYERS; most_out = 0; }
    if (host && g_lobby && owner == g_me && limit != LOBBY_PLAYERS + outs && SteamAPI_ISteamMatchmaking_SetLobbyMemberLimit(s_match, g_lobby, LOBBY_PLAYERS + outs)) {
        limit = LOBBY_PLAYERS + outs; if (outs > most_out) { most_out = outs; logln("the lobby has %d places: %d in it %s been thrown out", limit, outs, outs == 1 ? "has" : "have"); }
    }
    g_outsHere = outs; show_presence(n - outs);
    // F9: invite window
    static bool down; bool d = (GetAsyncKeyState(VK_F9) & 0x8001) != 0;   // also a short press since the last look
    DWORD pid = 0;
    if (d && !down && g_lobby) { GetWindowThreadProcessId(GetForegroundWindow(), &pid); if (pid == GetCurrentProcessId()) SteamAPI_ISteamFriends_ActivateGameOverlayInviteDialog(s_friends, g_lobby); }
    down = d;
}

static void log_state() {                                      // the game's network state, when it changes
    static uint32_t last = 0xFFFFFFFFu; uint32_t net = 0, st = 0; uint8_t f[3] = { 0, 0, 0 };
    if (!peek(va(VA_NET), &net, 4)) return;
    if (net) { peek((void*)(net + NET_HOSTING), f, 3); peek((void*)(net + NET_STATE), &st, 4); }
    uint32_t now = net ? (1u << 31) | (st & 0xFFFF) | (f[0] ? 1u << 16 : 0) | (f[1] ? 1u << 17 : 0) | (f[2] ? 1u << 18 : 0) : 0;
    if (now != last) { last = now; logln("game network: %s state %u%s%s%s", net ? "on" : "off", st, f[0] ? " hosting" : "", f[1] ? " searching" : "", f[2] ? " answering" : ""); }
}

static void test_invite() {                                    // test mode: a file join.txt stands for a friend's invite
    if (!hosting()) { InterlockedExchange(&g_iHost, 0); end_outs(); }
    if (!g_playing) { InterlockedExchange64(&g_hostIs, 0); InterlockedExchange(&g_hostSeen, 0); g_outToldN = 0; }
    EnterCriticalSection(&g_cs); look_at_outs(NULL, 0); for (Peer& p : g_peers) if (p.used) p.barred = is_out(p.id); LeaveCriticalSection(&g_cs);
    char f[MAX_PATH]; snprintf(f, sizeof f, "%sjoin.txt", g_dir); if (DeleteFileA(f)) { logln("test mode: invited"); InterlockedExchange(&g_meOut, 0); InterlockedExchange(&g_invited, 1); }
    static bool was; bool is = hosting(); if (is != was) { was = is; logln("test mode: %s, lobby would be %s", is ? "hosting" : "not hosting", g_public ? "public" : "friends"); }
}

// Greets the players every five seconds, says it when the host has ended the race. Called with g_cs held. Is there anybody?
static bool greet(DWORD now) {
    bool any = false;
    for (Peer& p : g_peers) if (p.used) {
        any = true; if (p.barred) continue;
        if (g_ended && !p.visitor && !p.lobby && now - (DWORD)g_ended < 20000 && now - p.told > 200) { p.told = now; Head h = make_head(T_BACK); h.tick = (DWORD)g_ended; g_way.send(p, &h, sizeof h); }
        if (now - p.greeted > (p.known ? 5000u : 1000u)) { p.greeted = now; Head h = make_head(T_HELLO); h.tick = now; g_way.send(p, &h, sizeof h); }
    }
    return any;
}
// Every 100 ms: whoever hosts now, or not any more, says so at once, because the Steam lobby goes to the host. Not a guest who leaves: he counts as the host for a fifth of a second.
static void tell_hosting(DWORD now) {
    static bool was; static DWORD since; bool is = hosting(); if (is == was) { since = now; return; }
    if (is && now - since < 500) return;
    was = is; EnterCriticalSection(&g_cs); for (Peer& p : g_peers) if (p.used) p.greeted = now - 5001; LeaveCriticalSection(&g_cs);
}

static DWORD WINAPI worker(LPVOID) {
    const char* test = getenv("FO2_STEAM_TEST");
    WSADATA w; WSAStartup(MAKEWORD(2, 2), &w);
    if (test) { if (!test_start(test)) { logln("test mode: cannot use '%s'", test); return 0; } }
    else {
        DWORD t0 = GetTickCount();
        while (!steam_start()) {
            if (g_type < 0 || GetTickCount() - t0 > 120000) { logln("no Steam: LAN stays as it is"); return 0; }
            Sleep(200);
        }
    }
    timeBeginPeriod(1);
    for (DWORD tick = 0;;) {
        DWORD now = GetTickCount();
        EnterCriticalSection(&g_cs); g_way.receive(); bool any = greet(now); LeaveCriticalSection(&g_cs);
        if (now - tick > 100) { tick = now; if (!test) steam_tick(now); else test_invite(); tell_hosting(now); look_at_race(); log_state(); }
        write_later();
        Sleep(any ? 1 : 20);
    }
}

#include "steam_bots.h"
#include "steam_kick.h"
#include "steam_race.h"
#include "steam_pages.h"

static int g_saved[3];                                          // what the file says: bots, difficulty, catchup
static void settings_now(int* s) { s[0] = g_botWish; s[1] = g_botLevel; s[2] = g_botCatch; }
// The menu has changed how many computer drivers there are or how good they are: the same file with other lines for that, everything else as it was.
static void save_settings() {
    static const char* NAME[] = { "bots", "difficulty", "catchup" }; static const char* LEVEL[] = { "easy", "normal", "hard" };
    int now[3]; settings_now(now); if (!memcmp(now, g_saved, sizeof now)) return;
    char path[MAX_PATH], to[MAX_PATH], mine[3][32]; snprintf(path, sizeof path, "%sfo2_steam.txt", g_dir); snprintf(to, sizeof to, "%sfo2_steam.new", g_dir);
    sprintf(mine[0], "%s %d", NAME[0], now[0]); sprintf(mine[1], "%s %s", NAME[1], LEVEL[now[1]]); sprintf(mine[2], "%s %s", NAME[2], now[2] ? "on" : "off");
    FILE* out = fopen(to, "w"); if (!out) { logln("cannot write fo2_steam.txt"); return; }
    bool done[3] = {}, ended = true;
    if (FILE* in = fopen(path, "r")) {
        char line[256], key[64];
        while (fgets(line, sizeof line, in)) {
            int which = -1; if (ended && sscanf(line, "%63s", key) == 1) for (int i = 0; i < 3; i++) if (!_stricmp(key, NAME[i])) which = i;      // each of them, if it is there twice: the last one counts
            ended = strchr(line, '\n') != NULL; if (which < 0) { fputs(line, out); continue; }
            done[which] = true; const char* note = strchr(line, '#');
            if (note) fprintf(out, "%-20s %s", mine[which], note); else { fprintf(out, "%s\n", mine[which]); ended = true; }
        }
        fclose(in);
    }
    if (!ended) fputc('\n', out);
    for (int i = 0; i < 3; i++) if (!done[i] && now[i] != g_saved[i]) fprintf(out, "%s\n", mine[i]);
    if (fclose(out) || !MoveFileExA(to, path, MOVEFILE_REPLACE_EXISTING)) { DeleteFileA(to); logln("cannot write fo2_steam.txt"); return; }
    memcpy(g_saved, now, sizeof now);
}
static void read_settings() {
    settings_now(g_saved);                                      // without a file, or without these lines in it
    char path[MAX_PATH]; snprintf(path, sizeof path, "%sfo2_steam.txt", g_dir);
    FILE* f = fopen(path, "r"); if (!f) return;
    char line[256], key[64], val[64];
    while (fgets(line, sizeof line, f)) {
        if (char* h = strchr(line, '#')) *h = 0;
        if (sscanf(line, "%63s %63s", key, val) != 2) continue;
#ifdef GUARD_TRACE
        if (!_stricmp(key, "trace")) guard::g_tracing = !_stricmp(val, "messages");
#endif
        if (!_stricmp(key, "bots")) { int n = atoi(val); g_botWish = n < 0 ? 0 : n > BOTS_MAX ? BOTS_MAX : n; }
        if (!_stricmp(key, "difficulty")) g_botLevel = !_stricmp(val, "easy") ? EASY : !_stricmp(val, "hard") ? HARD : NORMAL;
        if (!_stricmp(key, "catchup")) g_botCatch = _stricmp(val, "off") != 0;
        if (_stricmp(key, "lobby")) continue;
        if (!_stricmp(val, "friends")) g_type = 1; else if (!_stricmp(val, "public")) { g_type = 1; g_public = 1; } else if (!_stricmp(val, "private")) g_type = 0; else if (!_stricmp(val, "off")) g_type = -1;
        else logln("fo2_steam.txt: unknown lobby type '%s'", val);
    }
    fclose(f); settings_now(g_saved);
}

// ---- the Online button ---------------------------------------------------------
// Online opens the LAN screens in Steam mode. The menus are loaded again after every race; the mode is kept here.
static const char MENU_SCRIPT[] = R"lua(
local create = menu_multiplayer.create
function menu_multiplayer.create(self)
	create(self)
	for i = 1, table.getn(self.items) do
		local item = self.items[i]
		local open = item[2]
		if item[1] == ICON_MULTIPLAYER_PC then
			item[2] = function() FO2Steam('online'); MultiplayerMode = MPMODE_LAN; EnterMenu('menu_lan_modeselect') end
		elseif item[1] == ICON_MULTIPLAYER_LAN then
			item[2] = function() FO2Steam('lan'); open() end
		end
	end
end
local create_lan = menu_lan_modeselect.create
function menu_lan_modeselect.create(self)
	self.options.title = FO2Steam() == 'online' and ICON_MULTIPLAYER_PC or PC_MULTIPLAYER_LAN
	create_lan(self)
end

-- a function's upvalue by its name: value, number
local function inside(f, name)
	for i = 1, 60 do
		local n, v = FO2GetUpvalue(f, i)
		if not n then return end
		if n == name then return v, i end
	end
end

-- "Join game" in Steam: search and join behind a small box in the present menu, then the lobby
local results = menu_multiplayer_optimatchresults
local init, update, deinit = results.init, results.update, results.deinit
local german = FO2Steam('german')
local joining, tries, since, answer, listener       -- joining: 'search', 'join', 'failed'
local fill_in_player = inside(init, 'NetworkEvents')
local function network_event(event)
	if event.id == EVENT_NETWORK_REQUEST_PLAYERUPDATE then
		fill_in_player(event)
	elseif event.id == EVENT_NETWORK_JOIN_RESULT and joining == 'join' then
		answer = event.data
	end
end
local function stop()
	HideThinkingWindow()
	if listener then Event:RemoveListener(listener) end
	listener = nil
	if joining == 'join' then Network:DeleteSession() end
	Network:StopMultiplayer()
end
local function cancel()
	stop()
	joining = nil
	FO2Steam('cancel')
end
local function join_friend()
	joining, tries, since, answer = 'search', 0, nil, nil
	FO2Steam('online')
	FO2Steam('again')
	MultiplayerMode = MPMODE_LAN
	results.backmenu = 'menu_lan_modeselect'
	menu_multiplayer_creategame.backmenu = 'menu_lan_modeselect'
	ShowMessageBox(SAFEPOS(154, 70), nil,
		german and L"Du trittst dem Spiel deines Freundes bei ..." or L"Joining your friend's game ...",
		nil, nil, german and L"ABBRECHEN" or L"CANCEL", cancel)
	ShowThinkingWindow(true)
	if Network == nil then StartNetwork() end
	Network:StopMultiplayer()
	listener = Event:AddListener(network_event, EVENTTYPE_NETWORK)
	Network:StartSearchLanSessions()
	SessionList:Refresh()
end
local function failed()
	stop()
	joining = 'failed'
	local out = FO2Host('out')
	ShowMessageBox(SAFEPOS(154, 70), nil,
		out == '2' and (german and L"Der Gastgeber hat dich aus dieser Lobby ausgesperrt." or L"The host has banned you from this lobby.")
		or out and (german and L"Der Gastgeber hat dich gerade rausgeworfen. Versuch es in einer halben Minute noch einmal." or L"The host has just kicked you. Try again in half a minute.")
		or german and L"Das Spiel deines Freundes ist nicht erreichbar. Vielleicht l\228uft dort gerade ein Rennen." or L"Your friend's game cannot be reached. A race may be running there.",
		GAMESPYRESULTS_TRY, join_friend, UI_BACK, cancel)
end
local function go_on(time)
	if not since then since = time end
	if joining == 'search' then
		if not FO2Steam('invited') then
			failed()
		elseif SessionList:IsRefreshCompleted() then
			if SessionList:GetNumSessions() > 0 then
				joining, since, answer = 'join', time, nil
				SessionList:SetSessionNum(1)
				SessionList:JoinSession()
			elseif tries < 9 then                   -- the way through Steam takes a moment
				tries = tries + 1
				SessionList:Refresh()
			else
				failed()
			end
		end
	elseif joining == 'join' and answer == 1 then
		joining = nil
		Event:RemoveListener(listener)
		listener = nil
		FO2Steam('done')
		HideThinkingWindow()
		HideMessageBox()
		EnterLobby('menu_lan_modeselect')
	elseif joining == 'join' and (answer or time - since > 20 or FO2Host('out')) then
		failed()
	end
end
for _, name in pairs({ 'menu_mainmenu', 'menu_singleplayer', 'menu_multiplayer', 'menu_local', 'menu_lan_modeselect', 'menu_extras' }) do
	local menu = _G[name]
	if menu then
		local update = menu.update
		menu.update = function(self, time)
			if update then update(self, time) else self.parent:update(self, time) end
			if joining then
				go_on(time)
			elseif not GUI:IsMenuAnimating() then
				if FO2Steam('invited') then join_friend() elseif name == 'menu_lan_modeselect' then FO2Steam('browse') end
			end
		end
	end
end

-- from the list and from "Create game" first back to the Online menu
local leaving
local function leave()
	leaving = true
	HideMessageBox()
	HideThinkingWindow()
	FO2Steam('online')
	EnterMenu('menu_lan_modeselect')
end
local looks                          -- how often the list has searched again for public games
function results.init(self)
	init(self)
	leaving = nil
	FO2Host('welcome')
	looks = FO2Steam() == 'online' and 0 or nil
	if looks then FO2Steam('browse') end
end
function results.update(self, time)
	if leaving then return end
	if not GUI:IsMenuAnimating() and FO2Steam('invited') then return leave() end
	if FO2Steam() == 'online' then FO2Steam('browse') end
	if looks and SessionList and SessionList:IsRefreshCompleted() then      -- Esc: the list is gone before the menu is
		if SessionList:GetNumSessions() == 0 and looks < 2 then
			looks = looks + 1               -- the way through Steam takes a moment
			SessionList:Refresh()
		elseif not GUI:IsMenuAnimating() then
			looks = nil
		end
	end
	update(self, time)
end

-- asked to join while in the lobby of another game: leave that one first
local lobby = menu_multiplayer_lobby
local lobby_init, lobby_update = lobby.init, lobby.update
function lobby.init(self)
	leaving = nil
	lobby_init(self)
end
function lobby.update(self, time)
	if not leaving and not GUI:IsMenuAnimating() and FO2Steam('invited') then
		local exit = inside(lobby_update, 'ExitLobby')
		if exit then
			leaving = true
			exit()
		end
	end
	lobby_update(self, time)
end

-- "Create game": who can join
local new = menu_multiplayer_creategame
local new_init, new_update = new.init, new.update
local options = inside(new_init, 'OptionItems')
local function who_can_join()
	local row
	row = {
		german and L"LOBBY" or L"LOBBY",
		{ german and L"\214FFENTLICH" or L"PUBLIC", german and L"NUR FREUNDE" or L"FRIENDS ONLY" },
		{ 1, 2 },
		FO2Steam('lobby') == 'public' and 1 or 2,
		true,
		function() FO2Steam(row[4] == 1 and 'public' or 'friends') end,
		{ german and L"Jeder kann das Spiel in der Liste finden und beitreten." or L"Everybody can find the game in the list and join.",
		  german and L"Nur deine Steam-Freunde finden das Spiel in der Liste und k\246nnen beitreten." or L"Only your Steam friends can find the game in the list and join." }
	}
	return row
end

-- how many computer drivers and how good, here and in the options in the lobby
local function bots(what, n)
	return tonumber(FO2Bots(what, n))
end
local function bot_rows(now)
	local row, level, catch
	row = {
		german and L"KI-FAHRER" or L"AI DRIVERS", {}, {}, now + 1, true, nil,
		german and L"So viele Wagen f\228hrt der Computer. Sie nehmen nur freie Pl\228tze und gehen, wenn jemand dazukommt. In der Arena fahren sie nicht mit."
			or L"How many cars the computer drives. They only take free places and leave when somebody joins. They do not take part in stunts."
	}
	for i = 0, bots('most') do
		table.insert(row[2], L(string.format("%d", i)))
		table.insert(row[3], i)
	end
	row[6] = function() FO2Bots('set', string.format("%d", row[4] - 1)) end
	level = {
		german and L"KI-ST\196RKE" or L"AI DIFFICULTY",
		german and { L"LEICHT", L"NORMAL", L"SCHWER" } or { L"EASY", L"NORMAL", L"HARD" },
		{ 0, 1, 2 }, bots('level') + 1, true,
		function() FO2Bots('level', string.format("%d", level[4] - 1)) end,
		german and L"Wie schnell der Computer f\228hrt. Normal ist wie im Spiel vorgesehen." or L"How fast the computer drives. Normal is how the game has it."
	}
	catch = {
		german and L"KI-AUFHOLHILFE" or L"AI CATCH-UP",
		german and { L"AN", L"AUS" } or { L"ON", L"OFF" },
		{ 1, 0 }, 2 - bots('catch'), true,
		function() FO2Bots('catch', catch[4] == 1 and "1" or "0") end,
		german and { L"An: Hinter dem Gastgeber werden sie schneller, weit vor ihm langsamer. So ist es im Spiel vorgesehen.", L"Aus: Sie fahren immer ihr eigenes Tempo, egal, wo der Gastgeber ist." }
			or { L"On: they get faster behind the host and slower far ahead. That is how the game has it.", L"Off: they always drive at their own pace, wherever the host is." }
	}
	return row, level, catch
end
-- The table of rows, anew for every visit. The first time it is still the one the game shares with the consoles: a PC has
-- no ranked games and no reserved places. The game does that itself, but only knows the first time by the ten rows.
local function build(init, options, now, last)
	local function set(name, value)
		local _, i = inside(init, name)
		if i then FO2SetUpvalue(init, i, value) end
	end
	if not options.game then
		table.remove(options, 8)
		table.remove(options, 3)
		table.remove(options, 2)
		options[1][7] = { MULTIPLAYER_SESSIONTYPE_SINGLERACE_DESCRIPTION, PS2ONLINE_SESSIONTYPE_TOURNAMENT_DESCRIPTION }
		options.game = {}
		for i = 1, 7 do options.game[i] = options[i] end
	end
	for i = table.getn(options), 1, -1 do table.remove(options, i) end
	for i = 1, 5 do table.insert(options, options.game[i]) end
	if FO2Bots('able') then
		for _, row in ipairs({ bot_rows(now) }) do table.insert(options, row) end
	end
	local rows = table.getn(options)
	table.insert(options, options.game[6])
	table.insert(options, options.game[7])
	if last then table.insert(options, last) end
	set('CarType', 2) set('Upgrades', 3) set('NitroRegen', 4) set('Players', 5) set('DamageLevel', rows + 1) set('DerbyDamageLevel', rows + 2)
	set('NumOptions', table.getn(options))
	if table.getn(options) == 10 then table.insert(options, {}) end       -- never shown
end
if options and table.getn(options) == 10 then
	function new.init(self)
		if FO2Bots('able') then
			FO2Bots('set', FO2Bots('wish'))
			FO2Bots('new')
		end
		build(new_init, options, bots('wish'), FO2Steam() == 'online' and who_can_join() or nil)
		new_init(self)
	end
end
local change = menu_multiplayer_lobby_changeoptions
local change_init = change.init
local change_options = inside(change_init, 'OptionItems')
if FO2Bots('able') and change_options and table.getn(change_options) == 10 then
	function change.init(self)
		build(change_init, change_options, bots('now'))
		change_init(self)
	end
end

local new_init_now = new.init
function new.init(self)
	leaving = nil
	FO2Host('new')
	new_init_now(self)
end
function new.update(self, time)
	if leaving then return end
	if not GUI:IsMenuAnimating() and FO2Steam('invited') then return leave() end
	if new_update then new_update(self, time) else self.parent:update(self, time) end
end

-- the host throws somebody out of the lobby, or bans him for as long as it is open. The game has a button for a player's row, but not on a LAN
do
	local before, before_init = lobby.update, lobby.init
	local kicked = MULTIPLAYER_LOBBY_KICKMESSAGE
	local build, build_at = inside(lobby_update, 'BuildLobbyMenuButtons')
	local choose, choose_at = inside(lobby_update, 'SetSelectPlayerButtons')
	local select = build and inside(build, 'SelectPlayer')
	local start, start_at
	if build then start, start_at = inside(build, 'StartRace') end
	local able = FO2Host('able') and build and choose and select and start
	local question, person                  -- how many frames a question is open already; it is about somebody in the lobby
	local later, chosen, own                -- which ban to ask about next; the row the buttons are for; it is the host's own
	local lift_text = german and L"SPERRE AUFHEBEN" or L"LIFT A BAN"
	local function set(f, name, value)
		local _, i = inside(f, name)
		if i then FO2SetUpvalue(f, i, value) end
	end
	local function say(text)
		local add = inside(lobby_update, 'AddLobbyMessage')
		if add then add(text, GetPaletteColor(33), 2.0, 3) end
	end
	local function button(text, action, icon) return { text, action, ICON(lobby, icon) } end
	local function present(items, handler)
		GUI:InitMenuButtons(items)
		GUI:ShowMenuButtons()
		GUI:SetActiveItem(1)
		local win = wm.GetWindow(handler)
		if win then win:SetFocus() end
	end
	local function show()                   -- the lobby's buttons
		if question then return end
		local was = lobby.items
		build()
		if lobby.items == was or not Session:IsHost() then return end          -- it was not the time for them
		local more
		if Session:GetNumPlayers() > 1 then
			more = button(ICON_MULTIPLAYER_PLAYERDETAILS, function() select() end, "icon_player_details")
		elseif FO2Host('bans') then
			more = button(lift_text, function() later = 1 end, "icon_add_friend")
		end
		if not more then return end
		local at = 1
		for i, item in ipairs(lobby.items) do
			if item[1] == ICON_MULTIPLAYER_GAMEOPTIONS then at = i end
		end
		table.insert(lobby.items, at, more)
		present(lobby.items, "lobbyinputhandler")
	end
	local function ask(about, text, yes, no)
		GUI:HideMenuButtons()
		question, person = 0, about
		MessageBox(text, MESSAGEBOX_YESNO, function(value)
			if not question then return end
			question = nil
			if value == TRUE then yes() elseif no then no() end
			if not later then show() end
		end)
	end
	local function name() return EscapeString(FO2Host('name')) end
	local function on_steam(text, which)    -- a line with the name on Steam if it is another one: in the game everybody can take any name
		local other = FO2Host(which)
		return other and WStringConcat(WStringConcat(text, german and L"\nBei Steam: " or L"\nOn Steam: "), EscapeString(other)) or text
	end
	local function throw_out(what)
		if not FO2Host('row') then return show() end                           -- he has left in this moment
		local text
		if what == 'ban' then
			text = german and WStringConcat(name(), L" aussperren?") or WStringConcat(WStringConcat(L"Ban ", name()), L"?")
			text = WStringConcat(on_steam(text, 'steam'), german and L"\nDas gilt f\252r diese Lobby und alle ihre Rennen." or L"\nThis counts for this lobby and all its races.")
		else
			text = german and WStringConcat(name(), L" aus der Lobby werfen?") or WStringConcat(WStringConcat(L"Kick ", name()), L" from the lobby?")
			text = on_steam(text, 'steam')
		end
		ask(true, text, function()
			local gone = WStringConcat(name(), L" ")
			if FO2Host(what) then say(WStringConcat(gone, MULTIPLAYER_LOBBY_KICK_SUCCESS)) end
		end)
	end
	local function lift(n)                  -- the newest ban first; "no" goes on to the next one
		local who = FO2Host('banned', n)
		if not who then return show() end
		who = EscapeString(who)
		who = german and WStringConcat(WStringConcat(L"Die Sperre von ", who), L" aufheben?") or WStringConcat(WStringConcat(L"Lift the ban on ", who), L"?")
		ask(false, on_steam(who, 'steam banned'), function() FO2Host('lift') end, function() later = n + 1 end)
	end
	local function buttons(first)           -- the buttons for the chosen row
		if question then return end
		if not Session:IsHost() then return choose(first) end
		local list = wm.GetWindow("list")
		if first == 1 and not FO2Host('bans') then list:SetSelectedRow(2) end  -- the first row is the host himself
		chosen = list:GetSelectedRow()
		local what, items = FO2Host('pick', Session:GetPlayer(chosen).Valid and chosen or 0), {}
		own = what == 'self'
		if own then
			if FO2Host('bans') then table.insert(items, button(lift_text, function() later = 1 end, "icon_add_friend")) end
		elseif what then
			table.insert(items, button(german and L"SPIELER RAUSWERFEN" or L"KICK PLAYER", function() throw_out('kick') end, "icon_kick_player"))
			if what == 'ban' then
				table.insert(items, button(german and L"SPIELER SPERREN" or L"BAN PLAYER", function() throw_out('ban') end, "icon_remove_friend"))
			end
		end
		lobby.items = items
		set(choose, 'SelectedPlayerValid', table.getn(items) > 0)
		set(choose, 'ActivePlayerOption', 1)
		if table.getn(items) > 0 then present(items, "selectplayer_handler") else GUI:HideMenuButtons() end
	end
	if able then
		FO2SetUpvalue(lobby_update, build_at, show)
		FO2SetUpvalue(lobby_update, choose_at, buttons)
		FO2SetUpvalue(build, start_at, function()
			if FO2Host('going') then                -- not while somebody who was thrown out is still on the list
				return say(german and L"Einen Moment: ein Spieler verl\228sst gerade die Lobby." or L"One moment: a player is just leaving the lobby.")
			end
			start()
		end)
	end
	function lobby.init(self)
		question, later, chosen = nil, nil, nil
		before_init(self)
	end
	local function look_after_question()
		if inside(lobby_update, 'SessionError') then
			question = nil                          -- the game shows a message of its own
		elseif leaving or person and not FO2Host('row') then
			GUI:CloseMessageBox()                   -- he has left: there is nothing to decide any more
			question = nil
			show()
		elseif question > 10 and not GUI:IsMessageBoxActive() then
			question = nil
			show()
		else
			question = question + 1
		end
	end
	local function look_after_row()                 -- it stays with the player when others leave
		local list, row = wm.GetWindow("list"), tonumber(FO2Host('row') or 0)
		if row > 0 and row ~= chosen and list:GetSelectedRow() == chosen then
			chosen = row
			list:SetSelectedRow(row)
		elseif row == 0 and not own and inside(choose, 'SelectedPlayerValid') then
			buttons()
		end
	end
	function lobby.update(self, time)
		FO2Host('look')
		local out = FO2Host('out')
		if not out and Session and Session:GetLocalPlayer(1).Kicked and not Session:GetInfo().KickVote.VotePassed then out = '1' end       -- without a vote it was the host
		MULTIPLAYER_LOBBY_KICKMESSAGE = not out and kicked
			or out == '2' and (german and L"Der Gastgeber hat dich aus dieser Lobby ausgesperrt." or L"The host has banned you from this lobby.")
			or german and L"Der Gastgeber hat dich aus der Lobby geworfen." or L"The host has kicked you from the lobby."
		if able and Session and Session:IsHost() then
			if question then
				look_after_question()
			elseif later then
				if not GUI:IsMessageBoxActive() then
					local n = later
					later = nil
					lift(n)
				end
			elseif inside(lobby_update, 'Mode') == 2 then
				look_after_row()
			end
			set(lobby_update, 'SelectedPlayerPeerId', -1)       -- the game's own way to stay with a player sets the row to nothing
		end
		before(self, time)
	end
end

-- the lobby of a host with computer drivers: as many as set, but only on free places
if FO2Bots('able') then
	local before, before_init = lobby.update, lobby.init
	local gone, frames, silent, waiting
	function lobby.init(self)
		gone, frames, silent = nil, 0, nil
		FO2Bots('save')
		before_init(self)
	end
	local exit, at = inside(lobby_update, 'ExitLobby')
	if exit then
		FO2SetUpvalue(lobby_update, at, function()
			if not gone then
				gone = true
				FO2Bots('bye')
			end
			exit()
		end)
	end
	local classes = { SessionInfo.CarClass.ClassA, SessionInfo.CarClass.ClassB, SessionInfo.CarClass.ClassC }
	local function cars_of(class)
		local cars = {}
		for _, car in pairs(CarlistFromClass(class, false, true)) do table.insert(cars, car.index) end
		return cars
	end
	local function allowed(info)            -- the cars they can have; any car: the same class as the host's
		if info.CarClass >= 5 then return { info.CarClass - 5 }, info.CarClass end
		local class = info.CarClass
		if class == SessionInfo.CarClass.Any then
			class = classes[2]
			local car = Session:GetLocalPlayer(1).Car
			for _, c in pairs(classes) do
				for _, i in pairs(cars_of(c)) do if i == car then class = c end end
			end
		end
		return cars_of(class), class
	end
	local function look_after(n, info, cars)
		local host, bot = Session:GetLocalPlayer(1), Session:GetLocalPlayer(n + 1)
		if not bot.CarValid then
			bot.Car = cars[math.mod(bots('dice') + n, table.getn(cars)) + 1]
			bot.CarSkin = math.mod(bots('dice'), 5) + 1
			bot.CarValid = true
		end
		local upgrades = info.CarUpgrades
		if upgrades == SessionInfo.CarUpgrades.Any then
			upgrades = ({ SessionInfo.CarUpgrades.None, SessionInfo.CarUpgrades.Half, SessionInfo.CarUpgrades.All })[bots('level') + 1]
		end
		if bot.UpgradeLevel ~= upgrades then bot.UpgradeLevel = upgrades end
		if host.Status < ReplicatedPlayer.STATUS_INGAME_RACING and bot.Status ~= ReplicatedPlayer.STATUS_IN_LOBBY then
			bot.Status = ReplicatedPlayer.STATUS_IN_LOBBY       -- it does not leave the race by itself
		end
		if not bot:IsReady() then bot:SetReady(true) end
	end
	local function wanted(info, here)
		if info.Races[info.NextRace].EventType == ReplicatedSession.GAMETYPE_STUNT then return 0 end
		local want, free = bots('now'), info.MaxPublicSlots + info.MaxPrivateSlots - Session:GetNumPlayers() + here
		if want > free then want = free end
		return want
	end
	local function take_out(at)
		FO2Bots('points', at, Session:GetLocalPlayer(at + 1).TournamentPoints)
		return bots('remove', at) == 1
	end
	-- only the host sees the settings, so one line in the chat for the others: when somebody has come and when something has changed
	local function tell(people)
		local text = string.format(german and "KI-Fahrer: %s, Aufholhilfe %s" or "AI drivers: %s, catch-up %s",
			(german and { "leicht", "normal", "schwer" } or { "easy", "normal", "hard" })[bots('level') + 1],
			bots('catch') == 1 and (german and "an" or "on") or (german and "aus" or "off"))
		local told = FO2Bots('told')
		local same = string.sub(told, 3) == text
		if people < 2 or bots('now') < 1 then
			if told ~= "" then FO2Bots('told', "") end
			silent = nil
		elseif same and people <= tonumber(string.sub(told, 1, 1)) then
			FO2Bots('told', string.format("%d %s", people, text))
			silent = nil
		elseif not silent or people ~= waiting then
			silent, waiting = bots('clock'), people         -- a new player's lobby has to be there first
		elseif math.abs(bots('clock') - silent) > 3500 then
			FO2Bots('told', string.format("%d %s", people, text))
			Session:GetTextChat():AddLocalLine(L(text), Session:GetLocalPlayer(1).UId)
		end
	end
	function lobby.update(self, time)
		-- who leaves does so before the game's own part: that counts the players for its list, and must not ask for one who is gone
		if not gone and not leaving and Session and Session:IsHost() and frames >= 60 then
			local out = bots('out')
			if out > 0 and not Session:GetInfo().KickVote.VoteInProgress then Session:GetLocalPlayer(1).Vote = ReplicatedPlayer.VOTE_NOTVOTED end
			while out > 0 and take_out(out) do out = bots('out') end
			local here = Session:GetNumLocalPlayers() - 1
			if here > 0 then
				local want = wanted(Session:GetInfo(), here)
				while here > 0 and here > want and take_out(here) do here = here - 1 end
			end
		end
		before(self, time)
		if gone or leaving or not Session then return end
		if not Session:IsHost() then
			FO2Bots('guest')
			return
		end
		frames = frames + 1
		FO2Bots('check')
		if frames < 60 then return end
		local info, here = Session:GetInfo(), Session:GetNumLocalPlayers() - 1
		tell(Session:GetNumPlayers() - here)
		local want = wanted(info, here)
		if want < 1 or here > want then return end
		local cars, class = allowed(info)
		local which = string.format("%d", class)
		if FO2Bots('cars') ~= which then
			FO2Bots('cars', which)
			for n = 1, here do Session:GetLocalPlayer(n + 1).CarValid = false end
		end
		if here < want and math.mod(frames, 5) == 0 and bots('add') == 1 then
			here = here + 1
			local bot = Session:GetLocalPlayer(here + 1)
			bot.CarValid = false
			bot.CharacterType = tonumber(FO2Bots('woman', here))
			bot.TournamentPoints = info.NextRace > 1 and tonumber(FO2Bots('points', here)) or 0
		end
		for n = 1, here do look_after(n, info, cars) end
	end
end

-- the host ended the race: that is not "left the game", so on to the lobby
if IsGameStarted() and db.GameFlow.PreRace.Mode == GM_ONLINE_MULTIPLAYER and db.GameFlow.PostRace.Result == RESULT_ABORTED
	and Session and not Network:GetShouldExitSession() then
	db.GameFlow.PostRace.Result = RESULT_FINISHED
end
)lua";

// ---- the size of the question boxes ---------------------------------------------
// The game adds the margins of a box ("Leave this session?") in screen pixels to a size in menu units (640 x 480), so the
// box grows with the resolution and is as big as the screen at 5120 x 2880. Now always as at 1280 x 720 (pixels / units = 2; 1.5).
extern "C" { float g_box_w = 50 * 2.0f, g_box_h = 40 * 1.5f, g_box_row = 1.5f; }
extern "C" void box_size();                      // st0 = height; (its part for the buttons) / (pixels per unit) * 1.5; then the margin of the width
asm(".globl _box_size\n_box_size:\n  fsubs 0x18(%esp)\n  fmuls _g_box_row\n  fdivs 0x1c(%esp)\n  fadds 0x18(%esp)\n"
    "  flds _g_box_w\n  leal 0x34(%esp), %ecx\n  ret\n");
static void take_box() {
    static const unsigned char h1[4] = { 0xD9, 0x44, 0x24, 0x1C }, nop[4] = { 0x90, 0x90, 0x90, 0x90 }, h2[6] = { 0xD8, 0x0D, 0xC4, 0xDD, 0x67, 0x00 },
        w1[14] = { 0xD9, 0x44, 0x24, 0x20, 0x8D, 0x4C, 0x24, 0x30, 0xD8, 0x0D, 0x00, 0xDD, 0x67, 0x00 };
    if (memcmp(va(0x4aa5fe), h1, 4) || memcmp(va(0x4aa607), h2, 6) || memcmp(va(0x4aa68c), w1, 14)) return;
    unsigned char h[6] = { 0xD9, 0x05 }, w[14]; void* ph = &g_box_h; memcpy(h + 2, &ph, 4);      // fld dword ptr [g_box_h]
    memset(w, 0x90, sizeof w); w[0] = 0xE8; int32_t to = (int32_t)((unsigned char*)box_size - va(0x4aa691)); memcpy(w + 1, &to, 4);
    put(0x4aa5fe, h1, nop, 4); put(0x4aa607, h2, h, 6); put(0x4aa68c, w1, w, 14);
}

// ---- the host quits a race ------------------------------------------------------
// The game would close the host's connection: another player becomes the host and carries on, or is alone. Instead
// the race ends for everybody and all come back to the game's lobby. Online only: there every player has the plugin.
static const unsigned VA_QUIT = 0x45b43b, VA_QUIT_GO = 0x45b441, VA_QUIT_KEEP = 0x45b467, VA_SESSION = 0x8da638;   // "leave the session": disconnect ..; post "race over"
static const unsigned VA_RACE_NET = 0x45f6a5, VA_NET_TICK = 0x4e2290, VA_EVENTS = 0x8e8414, VA_POST = 0x457f00, EVENT_RACE_OVER = 0x7e0;
extern "C" { void *g_quitGo, *g_quitKeep, *g_netTick, *g_sessionAt; int g_keep; }
extern "C" void __cdecl host_quits() {
    g_keep = g_online && hosting();
    if (g_keep) { InterlockedExchange(&g_ended, (LONG)(GetTickCount() | 1)); logln("race ended by the host: everybody back to the lobby"); }
    else bots_bye();                                           // local network: he leaves the game
}
extern "C" void __cdecl race_tick() {                          // every frame of a race, on the game's thread
    static DWORD last; DWORD now = GetTickCount(); if (now - last > 1500) g_ended = 0; last = now;      // a new race: the end of the last one is no longer news
    look_at_people(); look_at_list(); if (!g_back) return;
    InterlockedExchange(&g_back, 0); if (!g_online || hosting() || g_back_no == g_back_done) return;
    g_back_done = g_back_no;
    logln("the host ended the race: back to the lobby");
    int event[9] = { (int)EVENT_RACE_OVER, 0, 0, 0xffff, 0, 0, 0, 0, 0 }; int *e = event, q = *(int*)va(VA_EVENTS); void* f = va(VA_POST);
    asm volatile("pushl $0\n call *%2\n" : "+a"(q), "+d"(e) : "c"(f), "m"(event) : "memory", "cc");      // eax = queue, edx = event; takes its argument off the stack
}
extern "C" void quit_race(); extern "C" void race_net();
asm(".globl _quit_race\n_quit_race:\n"
    "  pushal\n  call _host_quits\n  popal\n  cmpl $0, _g_keep\n  jne 1f\n"
    "  movl _g_sessionAt, %esi\n  movl (%esi), %esi\n  jmp *_g_quitGo\n"
    "1:\n  xorl %edi, %edi\n  jmp *_g_quitKeep\n"
    ".globl _race_net\n_race_net:\n  pushal\n  call _race_tick\n  popal\n  jmp *_g_netTick\n");
static void take_race() {
    static const unsigned char was[6] = { 0x8B, 0x35, 0x38, 0xA6, 0x8D, 0x00 };
    unsigned char is[6] = { 0xE9, 0, 0, 0, 0, 0x90 }; int32_t to = (int32_t)((unsigned char*)quit_race - va(VA_QUIT + 5)); memcpy(is + 1, &to, 4);
    g_quitGo = va(VA_QUIT_GO); g_quitKeep = va(VA_QUIT_KEEP); g_netTick = va(VA_NET_TICK); g_sessionAt = va(VA_SESSION);
    if (!is_call(VA_RACE_NET, VA_NET_TICK) || !put(VA_QUIT, was, is, 6) || !put_call(VA_RACE_NET, (void*)race_net)) logln("race: other code than expected; a host who quits leaves the game");
}

// The checksum. The game's own is over all menu scripts; ours only over the ones named here.
static bool g_sum_this; static uint32_t g_sum[5];
static unsigned char g_own_sum[20]; static unsigned char* g_sum_now = g_own_sum;   // what host and joining player compare
static void choose_sum() { g_sum_now = g_online ? g_own_sum : *(unsigned char**)va(VA_SUM); }
static void __cdecl my_hash(const unsigned char* d, int n, void* ctx) {
    if (g_sum_this) for (int i = 0; i < n; i++) for (int k = 0; k < 5; k++) g_sum[k] = (g_sum[k] ^ d[i]) * 16777619u + (uint32_t)k;
    ((void(__cdecl*)(const unsigned char*, int, void*))va(VA_HASH))(d, n, ctx);
}
static const unsigned VA_GETUPVALUE = 0x5ff0d0, VA_SETUPVALUE = 0x5ff1a0;   // the game's Lua: debug.getupvalue, debug.setupvalue
static int __stdcall my_load_file(void* script, const char* name, int flags) {
    const char* s = name ? strrchr(name, '/') : NULL;
    g_sum_this = s && *(void**)va(VA_HASH_VAR) && (!_stricmp(s, "/levels.bed") || !_stricmp(s, "/classes.bed"));
    int r = ((int(__stdcall*)(void*, const char*, int))va(VA_LOAD_FILE))(script, name, flags);
    g_sum_this = false; return r;
}

static const unsigned VA_TEXTS = 0x8da574, TEXT_BACK = 556;              // -> the texts in the game's language; "BACK"
static bool german() {
    const uint32_t* t = *(const uint32_t**)va(VA_TEXTS); const wchar_t* back = t && t[0] > TEXT_BACK ? (const wchar_t*)t[1 + 2 * TEXT_BACK] : NULL;
    return back && !wcscmp(back, L"ZUR\u00dcCK");
}
static int __cdecl lua_steam(lua_State* L) {                   // FO2Steam([what]) -> see below; without an argument: the mode
    const char* s = lua_gettop(L) ? lua_tostring(L, 1) : NULL;
    auto yes = [L](bool b) { if (b) lua_pushstring(L, "yes"); return b ? 1 : 0; };
    if (s && !strcmp(s, "invited")) return yes(g_wanted || g_joining || g_invited);     // on the way to a friend's game?
    if (s && !strcmp(s, "done")) { InterlockedExchange(&g_invited, 0); return 0; }      // arrived there
    if (s && !strcmp(s, "cancel")) { InterlockedExchange64(&g_wanted, 0); InterlockedExchange(&g_given_up, g_joining); InterlockedExchange(&g_invited, 0); return 0; }
    if (s && !strcmp(s, "again")) { if (g_friend && !g_wanted && !g_joining && !g_invited) InterlockedExchange64(&g_wanted, g_friend); return 0; }
    if (s && !strcmp(s, "browse")) { DWORD t = GetTickCount() + 15000; InterlockedExchange(&g_browse, t ? t : 1); return 0; }   // look for public games
    if (s && !strcmp(s, "german")) return yes(german());
    if (s && !strcmp(s, "lobby")) { lua_pushstring(L, g_public ? "public" : "friends"); return 1; }
    if (s && (!strcmp(s, "public") || !strcmp(s, "friends"))) { InterlockedExchange(&g_public, *s == 'p'); return 0; }
    if (s) {
        LONG on = !strcmp(s, "online");
        if (InterlockedExchange(&g_online, on) != on) logln(on ? "menu: Online (Steam)" : "menu: LAN");
        choose_sum();
    }
    lua_pushstring(L, g_online ? "online" : "lan"); return 1;
}
static void before_menu() { for (int k = 0; k < 5; k++) g_sum[k] = 2166136261u + (uint32_t)k; }
static void after_menu(lua_State* L) {              // main.bed has run
    unsigned char key = *va(VA_SUM_KEY); memcpy(g_own_sum, g_sum, sizeof g_own_sum);
    for (unsigned char& c : g_own_sum) c ^= key;                // the game stores it like this
    take_bots();
    lua_register(L, "FO2Steam", lua_steam); lua_register(L, "FO2Bots", lua_bots); lua_register(L, "FO2Host", lua_host);
    lua_register(L, "FO2GetUpvalue", (lua_CFunction)va(VA_GETUPVALUE)); lua_register(L, "FO2SetUpvalue", (lua_CFunction)va(VA_SETUPVALUE));
    char err[200]; bool ok = lua_run(L, "@fo2_steam", MENU_SCRIPT, err, sizeof err);
    if (!ok) { logln("menu: the Online button stays as it is (%s)", err); InterlockedExchange(&g_online, 0); }
    else if (!g_menu) logln("menu: Online goes over Steam; players need the same track and car class lists, here %08lx", (unsigned long)g_sum[0]);
    pages_script(L);
    choose_sum();
    InterlockedExchange(&g_menu, ok);
}
static bool is_words(unsigned at, unsigned op, unsigned a) { return *(uint16_t*)va(at) == op && *(uint32_t*)va(at + 2) == a; }

static void take_menu() {
    if (!is_call(VA_CALL_LOAD, VA_LOAD_FILE) || !is_words(VA_SET_HASH, 0x05C7, VA_HASH_VAR) ||
        *(uint32_t*)va(VA_SET_HASH + 6) != VA_HASH || !is_words(VA_SUM_HOST, 0x3D8B, VA_SUM) || !is_words(VA_SUM_JOIN, 0x3D8B, VA_SUM)) {
        logln("menu: other code than expected; Steam games are under LAN"); return;
    }
    uint32_t hash = VA_HASH, own = (uint32_t)(uintptr_t)my_hash, sum = VA_SUM, now = (uint32_t)(uintptr_t)&g_sum_now;
    if (!put(VA_SUM_HOST + 2, &sum, &now, 4) || !put(VA_SUM_JOIN + 2, &sum, &now, 4) || !put(VA_SET_HASH + 6, &hash, &own, 4) ||
        !put_call(VA_CALL_LOAD, (void*)my_load_file) || !take_main(before_menu, after_menu)) logln("menu: could not change the game's code");
}

static bool right_build() {
    const unsigned call[2][2] = { { VA_CALL_SEND, IAT_SENDTO }, { VA_CALL_RECV, IAT_RECVFROM } };
    for (auto& c : call) {
        unsigned char b[6]; if (!peek(va(c[0]), b, 6)) return false;
        if (b[0] != 0xFF || b[1] != 0x15 || *(uint32_t*)(b + 2) != (uint32_t)va(c[1])) return false;
    }
    return true;
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = inst; DisableThreadLibraryCalls(inst);
        if (update_runs(inst, "3862544616")) return TRUE;      // the Workshop folder has a newer version
        update_folder(inst, g_dir);
        char log[MAX_PATH]; snprintf(log, sizeof log, "%sfo2_steam.log", g_dir); DeleteFileA(log);
        if (!right_build()) { logln("other game build: nothing changed"); return TRUE; }
        read_settings();
        g_test_mode = getenv("FO2_STEAM_TEST") != NULL;
        if (g_type < 0 && !g_test_mode) { logln("switched off in fo2_steam.txt"); return TRUE; }
        InitializeCriticalSection(&g_cs);
        if (hook(IAT_BIND, (void*)my_bind, (void**)&real_bind, "bind") &&
            hook(IAT_HOSTBYNAME, (void*)my_hostbyname, (void**)&real_hostbyname, "gethostbyname") &&
            hook(IAT_OVERLAPPED, (void*)my_overlapped, (void**)&real_overlapped, "WSAGetOverlappedResult") &&
            hook(IAT_RECVFROM, (void*)my_recvfrom, (void**)&real_recvfrom, "WSARecvFrom") &&
            hook(IAT_SENDTO, (void*)my_sendto, (void**)&real_sendto, "WSASendTo")) {
            guard::take(); take_lobby(); take_kick(); take_menu(); take_race(); take_start(); take_end(); take_box();
            logln("version 1.3 ready%s; waiting for %s", update_from_workshop(inst) ? " (new version from the Workshop folder)" : "", g_test_mode ? "the test mode" : "Steam");
            CreateThread(NULL, 0, worker, NULL, 0, NULL);
        }
    }
    return TRUE;
}
