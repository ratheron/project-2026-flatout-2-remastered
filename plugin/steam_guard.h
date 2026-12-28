// Checks what other PCs send before the game reads it, for fo2_steam.cpp: LAN and Steam.
//
// Packets: a packet belongs to the PC whose number it carries only if it also comes from an address of that PC (over Steam: from
// that Steam account). What is in it must fill it exactly. Only then is a packet left out as a whole: the other PC sends it again
// and again, and after 5 s the connection ends. One message or a bit of voice that does not fit is only taken out of it.
// Messages: RULES says for every type of message how long it is, who may send it, whose game reads it and what else must fit
// (numbers and counts against the room the game has, the state of the join, of the race and so on). A type that is not in
// there is left out, and so is a message that does not fit; the next one follows as usual.
// The host is the one the game itself treats as host (it follows when the host changes).
#pragma once
#include "menuscript.h"

namespace guard {
typedef unsigned char u8;
struct From { uint32_t id, owner, ip[4]; uint16_t port[4]; };          // who a message comes from; the id is -1 for somebody who is not connected yet
static const int LATER = -1;                                              // out of place, but that happens in normal play: left out without a word

static uint32_t u32(const void* p, int o) { return *(const uint32_t*)((const u8*)p + o); }
static uint16_t u16(const void* p, int o) { return *(const uint16_t*)((const u8*)p + o); }
static u8* ptr(const void* p, int o) { return *(u8**)((u8*)p + o); }
static u8* net() { return *(u8**)va(0x8e841c); }

// ---- who ----------------------------------------------------------------------
static const int N_HOSTING = 0x60, N_HOST = 0x64, N_SELF = 0x6c, N_TABLE = 0xd4, N_OBJECTS = 0xd8, N_MEMBERS = 0x120, N_ORDER = 0x124, N_LISTENERS = 0x128,
    N_TASKS = 0x180, N_TASK_RING = 0x2450, N_TASK = 0x2454, N_TASK_END = 0x245c;
static const int C_ID = 4, C_NUMBER = 0xc, C_IP = 0x10, C_CLOSED = 0x6d90, C_READY = 0x6d92, C_DIRECT = 0x6d93, C_SILENCE = 0x6da8, C_TRY = 0x6fe0, C_TRY_IP = 0x6fe4;     // a connection
static const uint32_t NOBODY = 0xffffffff;

struct Locked { CRITICAL_SECTION* c; Locked(u8* t) : c((CRITICAL_SECTION*)(t + 4)) { EnterCriticalSection(c); } ~Locked() { LeaveCriticalSection(c); } };
static u8* connection(u8* t, int field, uint32_t is) {
    for (u8 **c = (u8**)ptr(t, 0x1c), **e = (u8**)ptr(t, 0x20); c < e; c++) if (u32(*c, field) == is) return *c;
    return NULL;
}
// Is this PC still connected? With "other": only if its address is another one than the sender's.
static bool connected(uint32_t id, const From* other = NULL) {
    u8* t = ptr(net(), N_TABLE); Locked l(t); u8* c = connection(t, C_ID, id); if (!c || c[C_CLOSED]) return false;
    for (int a = 0; other && a < 4; a++) for (int b = 0; b < 4; b++) if (other->ip[a] && other->ip[a] == u32(c, C_IP + 4 * b)) return false;
    return true;
}
// Closed here, or not heard for a second: the game counts down from 5000 ms and then closes it.
static bool lost(uint32_t id) { u8* t = ptr(net(), N_TABLE); Locked l(t); u8* c = connection(t, C_ID, id); return !c || c[C_CLOSED] || u16(c, C_SILENCE) < 4000; }
static bool closed(uint32_t id) { return !connected(id); }
static bool room_for_connection() { u8* t = ptr(net(), N_TABLE); Locked l(t); return ptr(t, 0x20) - ptr(t, 0x1c) < 12 * 4; }
// Every PC has a number of its own. May this one stand for the PC with this id? Not if it is mine or that of somebody who is there.
static bool number_free(uint32_t number, uint32_t id) {
    if (number == *(uint32_t*)va(0x8da650)) return false;
    u8* t = ptr(net(), N_TABLE); Locked l(t); u8 *c = connection(t, C_NUMBER, number), *same = id == NOBODY ? NULL : connection(t, C_ID, id);
    return (!c || c[C_CLOSED] || c == same) && (!same || same[C_CLOSED] || c == same);
}

static int member(uint32_t id) {                                         // its place among the members, the same on all PCs; -1: none
    u8* all = ptr(net(), N_MEMBERS); if (!all) return -1;
    u8 **p = (u8**)ptr(all, 4), **e = (u8**)ptr(all, 8); for (int k = 0; p + k < e; k++) if (u32(p[k], 8) == id) return k;
    return -1;
}
static int members() { u8* all = ptr(net(), N_MEMBERS); return all ? (int)(ptr(all, 8) - ptr(all, 4)) / 4 : 0; }
static bool next_host(uint32_t id, bool (*away)(uint32_t)) {               // the first one who is still there takes over
    u8* all = ptr(net(), N_MEMBERS); if (!all) return false;
    for (u8 **p = (u8**)ptr(all, 4), **e = (u8**)ptr(all, 8); p < e; p++) {
        if (u32(*p, 8) == id) return true;
        if ((*p)[4] || !away(u32(*p, 8))) return false;                   // (4: that is this PC)
    }
    return false;
}
static const int T_SIZE = 0x20c, T_ROOM = 15;
static bool room_for_task() { return u32(net(), N_TASKS) < (unsigned)T_ROOM; }
static u8* task() { u8 *n = net(), *t = ptr(n, N_TASK); return t && t != ptr(n, N_TASK_END) ? t : NULL; }        // what the game waits for: 1 somebody joins, 3 somebody leaves, 4 joining, 6 another host
static uint32_t task_id(u8* t) { u8* ids = ptr(t, 4); return ids ? u32(ids, 0) : NOBODY; }
static bool takes_over(uint32_t id) {                                     // has said that he is the new host, and that was right
    u8 *n = net(), *first = ptr(n, N_TASK_RING), *end = ptr(n, N_TASK_END), *t = ptr(n, N_TASK);
    for (int k = 0; t && t != end && k < 17; k++) { if (u32(t, 0) == 6 && task_id(t) == id) return true; t += T_SIZE; if (t == first + 17 * T_SIZE) t = first; }
    return false;
}
static bool from_host(const From* f) {
    if (f->id == NOBODY) return false;
    u8* n = net(); if (f->id == u32(n, N_SELF)) return true;             // one's own messages come back in the common order
    if (n[N_HOSTING]) return false;
    return f->id == u32(n, N_HOST) || takes_over(f->id) || (closed(u32(n, N_HOST)) && next_host(f->id, closed));      // being quiet for a while is not enough
}

#ifdef GUARD_TRACE
static void trace_ref(int to, int number, u8* object); static void trace_change(u8* object, int field, bool fits, struct Bits b); static void trace_note(const char* f, int a, int b);
#else
#define trace_ref(to, n, o) (void)0
#define trace_change(o, k, fits, b) (void)0
#define trace_note(f, a, b) (void)0
#endif

// ---- the objects all PCs share ----------------------------------------------------
static const unsigned VT_PLAYER = 0x675c28;
static const int L_ROOM = 64, PLAYERS = 8, O_FIELDS = 8, O_NUMBER = 0x96, P_PEER = 0xb4, P_UID = 0xc8, L_WHICH = 0x14c, L_STOPPED = 0x150;
static u8* list_of(int which) {
    for (int k = 0; k < 2; k++) { u8* l = ptr(net(), N_OBJECTS + 4 * k); if (l && (int)u32(l, L_WHICH) == which && !l[L_STOPPED]) return l; }
    return NULL;                                                        // the game leaves the message out by itself
}
static int objects(u8* l) { return (int)(ptr(l, 4) - ptr(l, 0)) / 4; }
static u8* object(u8* l, unsigned number) {
    for (u8 **o = (u8**)ptr(l, 0), **e = (u8**)ptr(l, 4); o < e; o++) if (u16(*o, O_NUMBER) == number) return *o;
    return NULL;
}
static bool is_player(u8* o) { return u32(o, 0) == (uint32_t)(uintptr_t)va(VT_PLAYER); }
template<class F> static void each_player(F f) {
    for (int k = 0; k < 2; k++) { u8* l = ptr(net(), N_OBJECTS + 4 * k); if (l && !l[L_STOPPED]) for (u8 **o = (u8**)ptr(l, 0), **e = (u8**)ptr(l, 4); o < e; o++) if (is_player(*o)) f(*o); }
}

struct Bits {                                                           // as the game packs them: the first bit is the highest
    const u8* d; unsigned at, end; bool short_;
    unsigned get(int n) { unsigned v = 0; if (at + n > end) { short_ = true; at = end; return 0; } while (n--) { v = v << 1 | (d[at >> 3] >> (7 - (at & 7)) & 1); at++; } return v; }
    unsigned word() { unsigned a = get(8); return a | get(8) << 8; }
    void skip(int n) { if (at + n > end) { short_ = true; at = end; } else at += n; }
};

// The classes. The lobby's list: the host makes what is in it. The race's list: that is done by the PC that leads the race, the host chooses it.
static const unsigned VT_SESSION = 0x675268, VT_EMPTY = 0x676570;
struct Kind { u8 which, kind; unsigned vt; };
static const Kind KINDS[] = { { 0, 1, 0x675258 }, { 0, 2, VT_SESSION }, { 0, 3, VT_PLAYER }, { 0, 6, 0x67557c }, { 0, 7, 0x675bd0 }, { 0, 12, 0x6754d4 }, { 0, 13, 0x675524 },
    { 1, 8, 0x674c5c }, { 1, 9, 0x66e5ec }, { 1, 10, 0x66e49c }, { 1, 11, 0x66e4d4 } };
static bool is_class(u8* o, unsigned vt) { return u32(o, 0) == (uint32_t)(uintptr_t)va(vt); }
static int kind_of(u8* o) { for (const Kind& k : KINDS) if (is_class(o, k.vt)) return k.kind; return 0; }
// The fields that speak of other objects, and what these have to be.
static const struct { u8 kind, field, to; } REFERS[] = { { 2, 19, 3 }, { 2, 20, 1 }, { 2, 21, 3 }, { 2, 28, 6 }, { 2, 30, 12 }, { 2, 31, 13 }, { 3, 23, 7 }, { 3, 24, 13 }, { 9, 0, 11 }, { 10, 0, 9 } };
static int refers_to(int kind, int field) { for (auto& r : REFERS) if (r.kind == kind && r.field == field) return r.to; return 0; }

static const int LONGEST = 256;
struct Update { Bits b; u8* list; int to, length; uint16_t last, now[LONGEST]; };      // to: the kind of what the field speaks of, length: how long a list is afterwards, now: what is in it then
static const int NOTHING = 0xfffe;                                        // 0xffff: not known yet, that is never sent
static bool reference(Update& u, int now) {                               // now: also fine, because it changes nothing
    int n = (int)u.b.word(); u.last = (uint16_t)n; u8* o = n < NOTHING ? object(u.list, n) : NULL; trace_ref(u.to, n, o);
    return o ? u.to && kind_of(o) == u.to : n == NOTHING && n == now;     // everything is made before somebody speaks of it
}
static bool text(Update& u, int bits, int most) { for (int n = 0; !u.b.short_; n++) { if (!(bits == 16 ? u.b.word() : u.b.get(8))) return !u.b.short_; if (n >= most) return false; } return false; }

static uint16_t number_in(const u8* r) { unsigned n = u16(r, 4); return n == 0xffff && ptr(r, 0) ? u16(ptr(r, 0), O_NUMBER) : n; }
// A field that is a list: all entries, or changes to them. kind 0: yes/no, 1: another object, 2: a player's id
static bool entries(Update& u, u8* f, int kind) {
    static const int step[3] = { 1, 12, 8 }, at[3] = { 0x418, 0x618, 0x618 };
    const int size = kind ? 0x18 : 0x10; u8 *first = ptr(f, at[kind]), *end = ptr(f, at[kind] + 4);
    const unsigned room = (unsigned)(ptr(f, at[kind] + 8) - first) / step[kind]; unsigned have = (unsigned)(end - first) / step[kind];
    if (room > (unsigned)LONGEST) return false;
    if (kind == 1) for (unsigned i = 0; i < have; i++) u.now[i] = number_in(first + 12 * i);
    auto value = [&](bool used) { if (kind == 0) u.b.skip(1); else if (kind == 1) return reference(u, used ? -1 : NOTHING); else u.b.skip(64); return true; };
    if (u.b.get(1)) {
        unsigned n = u.b.word(); if (n > room || n + 1 > (unsigned)(ptr(f, 0x14) - ptr(f, 0x10)) / size) return false;
        u.length = (int)n; for (unsigned i = 0; i < n; i++) { if (!value(true)) return false; u.now[i] = u.last; }
        return !u.b.short_;
    }
    unsigned n = u.b.word(); if (n > (unsigned)(ptr(f, 0x14) - ptr(f, 0xc)) / size) return false;
    while (n-- && !u.b.short_) {
        unsigned i = u.b.get(7), what = u.b.get(3); if (!value(what == 1 || what == 2)) return false;
        if (what == 0) have = 0;                                                          // none
        else if (what == 1) { if (i >= (kind == 1 ? have : room)) return false; u.now[i] = u.last; }      // another value
        else if (what == 2) { if (i > have || have >= room) return false; memmove(u.now + i + 1, u.now + i, 2 * (have++ - i)); u.now[i] = u.last; }     // put in
        else if (what == 3) { if (have || kind == 1) { if (i >= have) return false; have--; memmove(u.now + i, u.now + i + 1, 2 * (have - i)); } }     // take out
        else if (what == 4) { if (i > (kind == 1 ? have : room)) return false; have = i; }        // so many
    }
    u.length = (int)have; return !u.b.short_;
}

static bool field(Update& u, u8* f) {
    switch (u32(ptr(f, 0), 0xc) - (uint32_t)(uintptr_t)va(0)) {          // how the game reads it
    case 0x4896b0: case 0x4fb810: u.b.skip(1); break;
    case 0x4f47e0: u.b.skip(2); break;
    case 0x4f4af0: u.b.skip(3); break;
    case 0x4f4ef0: u.b.skip(4); break;
    case 0x4f4df0: u.b.skip(6); break;
    case 0x4f4b90: u.b.skip(8); break;
    case 0x489790: case 0x489d20: case 0x4f5550: u.b.skip(32); break;
    case 0x4f4a00: u.b.skip(64); break;
    case 0x4f55f0: u.b.skip(0xe0); break;
    case 0x4f6990: if (!reference(u, u16(f, 0x10))) return false; break;
    case 0x4f4c60: return text(u, 16, 64);
    case 0x4f4880: return text(u, 8, 128);
    case 0x489940: return entries(u, f, 0);
    case 0x489fb0: case 0x48a640: case 0x4f5ae0: case 0x4f63d0: return entries(u, f, 1);
    case 0x4f50e0: return entries(u, f, 2);
    default: { static bool said; if (!said) { said = true; logln("a field of an unknown kind (%x)", u32(ptr(f, 0), 0xc)); } return false; }
    }
    return !u.b.short_;
}

static u8* referred(const u8* r) { unsigned n = u16(r, 4); u8* l = ptr(net(), N_OBJECTS); return n == 0xfffe || !l ? NULL : n == 0xffff ? ptr(r, 0) : object(l, n); }
static bool from_leader(const From* f) {
    u8 *s = *(u8**)va(0x8da638), *all = s ? referred(s + 0x20) : NULL; if (!all || !is_class(all, VT_SESSION)) return false;
    u8* p = referred(all + 0x145c); return p && is_player(p) && u32(p, P_PEER) == f->id;
}
// Who may change what: the host everything, everybody else what is his own. His player: PC (0), account (1) and the things that belong to it (23) are given to him by the host, but
// he sends his player as a whole when he has come in; then they have to be what is there already. 7: "out with him", only the host. 11 to 16, 19, 22, 24: places and results, only the host.
static const unsigned OWN_FIELDS = 1 << 2 | 1 << 3 | 1 << 4 | 1 << 5 | 1 << 6 | 1 << 8 | 1 << 9 | 1 << 10 | 1 << 17 | 1 << 18 | 1 << 20 | 1 << 21;
static const int F_THINGS = 0x238;
static bool his_stunt(const From* f);
static bool same_bytes(Bits b, const u8* is, int n) { for (int k = 0; k < n; k++) if (b.get(8) != is[k]) return false; return !b.short_; }
static bool may_change(u8* o, int kind, int k, const From* f, Bits b) {
    if (from_host(f)) return true;
    if (kind == 3) {
        if (u32(o, P_PEER) != f->id) return false;
        if (k == 0) return same_bytes(b, o + P_PEER, 4);
        if (k == 1) return same_bytes(b, o + P_UID, 8);
        if (k == 7) return !b.get(1);
        if (k == 23) { u8* t = referred(o + F_THINGS + 0xc); return t && b.word() == u16(t, O_NUMBER); }
        return OWN_FIELDS >> k & 1;
    }
    if (kind == 7) { bool his = false; each_player([&](u8* p) { if (u32(p, P_PEER) == f->id && referred(p + F_THINGS + 0xc) == o) his = true; }); return his; }
    return (kind >= 8 && kind <= 11 && from_leader(f)) || (kind == 11 && his_stunt(f));        // 11: the results of a stunt
}
static const int S_RACE = 17, S_PLAYERS = 19, S_RACES = 20, S_RACE_NOW = 0x1f4;      // the session's fields: which race it is, and the lists
static bool own_ones_stay(u8* f, const Update& u) {                       // the players of this PC are in the list as long as it is here
    uint32_t self = u32(net(), N_SELF); bool stay = true;
    for (u8 *e = ptr(f, 0x618), *end = ptr(f, 0x61c); e < end; e += 12) {
        u8* p = referred(e); if (!p || !is_player(p) || u32(p, P_PEER) != self) continue;
        bool there = false; for (int k = 0; k < u.length; k++) if (u.now[k] == u16(p, O_NUMBER)) there = true;
        if (!there) stay = false;
    }
    return stay;
}
static bool known_track(unsigned n) {                                     // the tracks this game has, 0x20 bytes each
    u8* all = va(0x8dd018); u8 *p = ptr(all, 0), *e = ptr(all, 4); trace_note("track %d, of %d", (int)n, (int)(e - p) / 0x20); if (p >= e) return true;
    for (; p < e; p += 0x20) if (u32(p, 0) == n) return true;
    trace_note("track %d IS NOT KNOWN, of %d", (int)n, 0); return false;
}
static bool g_silent;
static bool update_fits(const u8* m, const From* from) {
    u8* l = list_of(m[2]); if (!l) return true;
    u8* o = object(l, u16(m, 3)); if (!o) return false;
    u8 **f = (u8**)ptr(o, O_FIELDS), **e = (u8**)ptr(o, O_FIELDS + 4); int n = (int)(e - f); if (n < 1 || n > 32) return false;
    Update u = { { m + 5, 0, (unsigned)(m[1] - 3) * 8, false }, l, 0, 0, 0, {} }; unsigned mask = 0; int kind = kind_of(o), now = -1, races = -1; bool other = from->id != u32(net(), N_SELF);
    for (int k = 0; k < n; k += 8) mask |= u.b.get(n - k < 8 ? n - k : 8) << k;
    if (u.b.short_) return false;
    for (int k = 0; k < n; k++) if (mask >> k & 1) {
        bool fits = may_change(o, kind, k, from, u.b); trace_change(o, k, fits, u.b); if (!fits) return false;
        Bits value = u.b; u.to = refers_to(kind, k); if (!field(u, f[k])) return false;
        if (kind == 1 && k == 0 && other && !known_track(value.get(8))) return false;
        if (kind == 2 && k == S_RACE) now = (int)value.get(4);
        if (kind == 2 && k == S_RACES) { races = u.length; if (!races && other && ptr(f[k], 0x61c) > ptr(f[k], 0x618)) { trace_note("the list of races EMPTIED", 0, 0); return false; } }
        if (kind == 2 && k == S_PLAYERS && other && !own_ones_stay(f[k], u)) { trace_note("own player TAKEN OUT of the list", 0, 0); g_silent = true; return false; }
    }
    if (kind == 2 && n > S_RACES && (now >= 0 || races >= 0)) {           // the race has to be in the list
        if (now < 0) now = (int)u32(o, S_RACE_NOW);
        if (races < 0) races = (int)(ptr(f[S_RACES], 0x61c) - ptr(f[S_RACES], 0x618)) / 12;
        if (now && now >= races) return false;
    }
    return true;
}
static int create_wrong(const u8* m, const From* f) {
    u8* l = list_of(m[2]); if (!l) return 0;
    unsigned number = u16(m, 3), kind = u16(m, 5), vt = 0; for (const Kind& k : KINDS) if (k.kind == kind && k.which == m[2]) vt = k.vt;
    if (!vt || number >= 0xfffe) return 9;                                // 0xfffe, 0xffff: nothing, not known yet
    if (!from_host(f) && !(m[2] == 1 && from_leader(f))) return 2;
    u8* o = object(l, number); if (o ? !is_class(o, vt) && !is_class(o, VT_EMPTY) : objects(l) >= L_ROOM) return 9;
    if (o && !is_class(o, VT_EMPTY)) return LATER;                        // there already, and it stays: whoever speaks of it keeps its address
    if (kind == 3) { int n = 0; each_player([&](u8*) { n++; }); if (n >= PLAYERS) return 9; }
    return 0;
}

// ---- joining --------------------------------------------------------------------
static bool request_fits(const u8* m, const From* f) {
    int n = m[0x1e]; if (n < 1 || n > 4) return false;
    bool taken = false; uint32_t self = u32(net(), N_SELF);
    each_player([&](u8* p) { for (int k = 0; k < n; k++) if (!memcmp(p + P_UID, m + 0x1f + 8 * k, 8) && u32(p, P_PEER) != self && connected(u32(p, P_PEER), f)) taken = true; });
    return !taken;                                                        // the same PC may come back while its old connection still runs out
}
static bool newcomers_fit(const u8* m) {                                  // which of the players are on this PC
    u8 *l = ptr(net(), N_OBJECTS), *s = *(u8**)va(0x8da638); int n = m[2]; if (!l || l[L_STOPPED]) return false;
    u8* o = object(l, u16(m, 0xb)); if (!o || !s || !is_class(o, VT_SESSION)) return false;
    if (n > 4 || (ptr(s, 0xc) - ptr(s, 8)) / 4 < n) return false;
    int have = (int)(ptr(o, 0x824) - ptr(o, 0x820)) / 12;
    for (int k = 0; k < n; k++) if (u16(m, 3 + 2 * k) >= have) return false;
    return true;
}

// A PC lists up to four of its addresses, and all the others get this list. If it has more, the one it really uses may be missing: it takes the place of the last one.
static void list_address(u8* m, const From* f) {
    u8 *ip = m + 6, *port = m + 0x16; if (!f->ip[0] || !f->port[0]) return;
    for (int k = 0; k < 4; k++) if (!u32(ip, 4 * k) || !u16(port, 2 * k) || u32(ip, 4 * k) == f->ip[0]) return;      // there is room: the game adds it
    *(uint32_t*)(ip + 12) = f->ip[0]; *(uint16_t*)(port + 6) = f->port[0];
}
static int join(const u8* m, const From* f) {
    if (f->id != NOBODY) return 0;
    if (u32(m, 2) != f->owner) return 18;
    if (!request_fits(m, f)) return 5;
    if (!room_for_task() || !room_for_connection() || !number_free(f->owner, NOBODY)) return LATER;
    list_address((u8*)m, f); return 0;
}
static int told_member(const u8* m, const From*) {                        // one of those who are there already; the last byte: he is just leaving, there is nothing to connect to
    if (!m[0x22] && (u32(m, 2) == NOBODY || !number_free(u32(m, 6), u32(m, 2)))) return 18;
    u8* t = ptr(net(), N_TASK); return t && ptr(t, 8) < ptr(t, 0xc) && ptr(t, 0x44) + 0x1c <= ptr(t, 0x48) && room_for_connection() ? 0 : 7;
}
static int newcomer(const u8* m, const From*) { return u32(m, 2) == NOBODY || !number_free(u32(m, 6), u32(m, 2)) ? 18 : room_for_task() && room_for_connection() ? 0 : 7; }
static int connects(const u8*, const From* f) { u8* t = task(); return net()[N_HOSTING] && t && u32(t, 0) == 1 && task_id(t) == f->id ? 0 : LATER; }      // to the host: the one who is joining has reached everybody
static int leaves(const u8*, const From*) { return room_for_task() ? 0 : 7; }
static int gone(const u8* m, const From* f) { return u32(m, 2) == f->id || from_host(f) || lost(u32(m, 2)) ? 0 : LATER; }      // he has noticed it a moment earlier than this PC, that happens
static int i_am_host(const u8*, const From* f) { return f->id == u32(net(), N_SELF) || (room_for_task() && lost(u32(net(), N_HOST)) && next_host(f->id, lost)) ? 0 : 6; }
static int done(const u8*, const From* f) {                               // everybody has finished what they waited for
    u8* t = task(); if (t && u32(t, 0) == 6 && f->id != u32(net(), N_SELF)) return f->id == task_id(t) ? 0 : 6;
    return from_host(f) ? 0 : 2;
}
static int voice_switch(const u8* m, const From*) { return (m[0xa] & 0xc) == 4 && m[1] < 0xd ? 1 : 0; }
static int update(const u8* m, const From* f) { g_silent = false; return update_fits(m, f) ? 0 : g_silent ? LATER : 8; }
static int players(const u8* m, const From*) { return newcomers_fit(m) ? 0 : 10; }

// ---- the common order: all PCs read some messages in the same order ------------------
// Every member has a row: how far everybody else has read him, and a ring of his packages that are still needed.
static const int S_ROW = 8, S_FOR = 0x418, S_FOR_END = 0x41c, S_FOR_ROOM = 0x420, S_KEPT_FIRST = 0xcb0, S_KEPT = 0xcb4, S_KEPT_ROOM = 0xcb8, S_NAME = 0x14c0, S_WAITS = 0x14c4, RING = 250;
static u8* person(int i) { return ((u8**)ptr(ptr(net(), N_MEMBERS), 4))[i]; }
static u8* row(u8* s, int i) { u8** rows = (u8**)ptr(person(i), 0x10); return rows ? rows[u32(s, S_ROW)] : NULL; }
static int64_t read_up_to(u8* row, int i) { return ((const int*)ptr(row, 0x10))[i]; }
static bool number_fits(u8* row, int64_t n, bool old) { u8* ring = row ? ptr(row, 0x4c) : NULL; if (!ring) return false; int64_t first = (int)u32(ring, 0); return (old || n >= first) && n < first + RING; }
static u8* speaks(u8* s, uint32_t id) { for (u8 *p = ptr(s, S_FOR), *e = ptr(s, S_FOR_END); p < e; p += 8) if (u32(p, 0) == id) return p; return NULL; }
static void spoken(u8* s, uint32_t id) { u8 *p = speaks(s, id), *e = ptr(s, S_FOR_END); if (p) { memmove(p, p + 8, e - p - 8); *(u8**)(s + S_FOR_END) = e - 8; } }      // it counts for one message
static int speaks_for(u8* s, uint32_t id) {                               // the host passes on for others, and everybody for a member who is lost
    u8* p = speaks(s, id); if (!p) return member(id);
    int i = member(u32(p, 4)); if (i < 0) { spoken(s, id); return -2; }   // he has left meanwhile
    return i;
}
// Would a circle come of it if package "to" of row w waits for package "from" of row r? A package has a list of those that wait for it (+0x20), and every package also waits
// for the one before it. With one that is gone or read already (+4: 2) nothing is linked.
static u8* package_of(u8* row, int number, bool* gone = NULL) {          // gone: it was there once
    u8 *g = ptr(row, 0x4c), **ring = (u8**)ptr(g, 0x40c); int at = number - (int)u32(g, 0); if (gone) *gone = at < 0; if (at < 0 || at >= (int)u32(g, 4)) return NULL;
    u8** slot = (u8**)ptr(g, 0x410) + at; if (slot >= ring + 257) slot -= 257;
    if (gone && !*slot) *gone = true;
    return *slot;
}
static bool settled(u8* row, int number) { bool gone; u8* p = package_of(row, number, &gone); return p ? p[4] & 2 : gone; }
static bool circle(u8* s, u8* w, int to, u8* r, int from) {
    if (settled(w, to) || settled(r, from)) return false;
    u8* rows[16]; int low[16], end[16], n = 0; bool found = false;
    auto reach = [&](u8* row, int number) {                               // this one and all after it
        if (row == r && number <= from) found = true;
        for (int k = 0; k < n; k++) if (rows[k] == row) { if (number < low[k]) low[k] = number; return; }
        if (n == 16) { found = true; return; }
        u8* g = ptr(row, 0x4c); int first = (int)u32(g, 0); rows[n] = row; low[n] = number < first ? first : number; end[n++] = first + (int)u32(g, 4);
    };
    reach(w, to); int seen[16]; for (int& s : seen) s = 0x7fffffff;
    for (bool more = true; more && !found; ) {
        more = false;
        for (int k = 0; k < n && !found; k++) {
            int first = (int)u32(ptr(rows[k], 0x4c), 0), stop = seen[k] < end[k] ? seen[k] : end[k], at = low[k]; if (at >= stop) continue;
            u8 *g = ptr(rows[k], 0x4c), **ring = (u8**)ptr(g, 0x40c), **slot = (u8**)ptr(g, 0x410) + (at - first); if (slot >= ring + 257) slot -= 257;
            seen[k] = at; more = true;
            for (; at < stop && !found; at++) {
                u8* p = *slot; if (++slot == ring + 257) slot = ring;
                if (p && !(p[4] & 2)) for (u8 **d = (u8**)ptr(p, 0x20), **e = (u8**)ptr(p, 0x24); d < e && !found; d++) for (int j = members(); j--; ) if (row(s, j) == ptr(*d, 0x38)) { reach(row(s, j), (int)u32(*d, 8)); break; }      // 2: read already
            }
        }
    }
    return found;
}
static bool own_name(const u8* m, u8* s) { return m[2] == u32(s, S_NAME); }
static int package(const u8* m, u8* s, const From* f) {
    if (!own_name(m, s)) return 0;                                       // the game leaves it out
    int i = speaks_for(s, f->id); u8* r = i < 0 ? NULL : row(s, i); if (!r) return i == -2 ? LATER : 14;
    return number_fits(r, read_up_to(r, u32(person(i), 0xc)) + (m[3] >> 1 & 1), false) ? 0 : 15;
}
static int has_read(const u8* m, u8* s, const From* f) {
    if (!own_name(m, s)) return 0;
    int i = speaks_for(s, f->id), j = member(u32(m, 3)); u8 *r = i < 0 ? NULL : row(s, i), *w = j < 0 ? NULL : row(s, j); if (!r || !w) return i == -2 ? LATER : 14;
    if (person(j)[4]) return 0;                                          // one's own packages: only counted
    int64_t read = read_up_to(r, j) + 1, next = read_up_to(r, u32(person(i), 0xc)) + 1;      // his next one waits for the one he has read
    if (!number_fits(w, read, true) || !number_fits(r, next, false)) return 15;
    return i != j && circle(s, r, (int)next, w, (int)read) ? 19 : 0;
}
static int asks_for(const u8* m, u8* s, const From*) { int j = member(u32(m, 3)); return !own_name(m, s) || j < 0 || number_fits(row(s, j), (int)u32(m, 7), false) ? 0 : 15; }
static int passes_on(const u8* m, u8* s, const From* f) {
    if (!own_name(m, s)) return 0;
    if (ptr(s, S_FOR_END) >= ptr(s, S_FOR_ROOM)) return 4;
    uint32_t who = u32(m, 3); if (who == u32(net(), N_SELF) || member(who) < 0 || member(f->id) < 0) return 14;
    return from_host(f) || !connected(who) ? 0 : 6;
}
static const int WAITING = 16;                                            // so many may wait for one package; one from every PC does
static int comes_after(const u8* m, u8* s, const From* f) {               // from the host while somebody joins, or from the one this PC has asked for the package (+0xc)
    int i = member(u32(m, 3)), j = member(u32(m, 7)); if (i < 0 || j < 0) return 0;
    u8 *r = row(s, i), *w = row(s, j); int from = (int)u32(m, 0xb), to = (int)u32(m, 0xf);
    if (!number_fits(r, from, true) || !number_fits(w, to, true)) return 15;
    u8 *p = package_of(r, from), *q = package_of(w, to); if (!from_host(f) && (!q || u32(q, 0xc) != f->id)) return q ? 6 : LATER;
    if (p) {
        u8 **d = (u8**)ptr(p, 0x20), **e = (u8**)ptr(p, 0x24); for (u8** x = d; x < e; x++) if (*x == q) return 0;           // linked already
        if (e - d >= WAITING) return 17;
    }
    return circle(s, w, to, r, from) ? 19 : 0;                            // one of the same PC may come after an earlier one: they all do
}
// In a normal game only a few packages wait until everybody has read them.
// If they pile up, this PC parts with somebody. Whom, is only certain with its own packages: everybody got those, so whoever has not read the oldest
// one for three seconds holds it up. With another PC's packages it can be either of the two (he may not have sent them to everybody, or far too many while somebody is loading). Then it is
// the one who holds up this PC's own ones too, but only after half a minute; until then, and if there is nobody like that, it is the one whose packages they are.
static const int MANY = 200, TOO_MANY = 240; static const DWORD PATIENCE = 3000, LONG_PATIENCE = 30000;
static void part_with(uint32_t id, int why) {                             // for the game the same as if he was not heard any more: he is taken out of the lobby or the race
    if (id == NOBODY || id == u32(net(), N_SELF)) return;
    u8* t = ptr(net(), N_TABLE); Locked l(t); u8* c = connection(t, C_ID, id); if (!c || c[C_CLOSED]) return;
    c[C_CLOSED] = 1; logln("the connection to player %u is closed: his messages do not keep to the common order (check %d)", id, why);
}
static void watch_order() {
    static struct { u8* row; int first; DWORD since; } seen[PLAYERS]; static DWORD last; DWORD now = GetTickCount(); if (now - last < 200) return;
    last = now; u8* s = ptr(net(), N_ORDER); if (!s || s[S_WAITS]) return;
    int n = members() < PLAYERS ? members() : PLAYERS, self = -1, many[PLAYERS];
    for (int i = 0; i < n; i++) {
        u8 *r = row(s, i), *g = r ? ptr(r, 0x4c) : NULL; auto& o = seen[i]; many[i] = g ? (int)u32(g, 4) : 0; if (person(i)[4]) self = i;
        if (!many[i] || o.row != r || o.first != (int)u32(g, 0)) { o.row = r; o.first = g ? (int)u32(g, 0) : 0; o.since = now; }
    }
    auto holds_up = [&](int j, int i, DWORD since = PATIENCE) { u8* r = row(s, j); return r && many[i] && now - seen[i].since >= since && read_up_to(r, i) < seen[i].first; };
    for (int i = 0; i < n; i++) if (many[i] >= MANY) {
        bool found = false;
        for (int j = 0; j < n; j++) if (j != i && j != self && connected(u32(person(j), 8)) && holds_up(j, i, i == self ? PATIENCE : LONG_PATIENCE) && (i == self || (self >= 0 && holds_up(j, self)))) { part_with(u32(person(j), 8), 15); found = true; }
        if (!found && i != self && many[i] >= TOO_MANY) part_with(u32(person(i), 8), 15);
    }
}
static bool known(int type);
static bool g_emptied;                                                    // what was in the package did not fit
// Passed on for somebody: the message after 0x27 is his. If 0x27 is left out, so is that one; it must not count as one of the sender's own.
static struct { uint32_t id; u8 name; DWORD at; } g_without[8];
static void leave_next(uint32_t id, u8 name) { int old = 0; for (int k = 0; k < 8; k++) { if (g_without[k].id == id) { old = k; break; } if (GetTickCount() - g_without[k].at > GetTickCount() - g_without[old].at) old = k; } g_without[old] = { id, name, GetTickCount() }; }
static bool left_with_it(uint32_t id, u8 name) { for (auto& w : g_without) if (w.id == id && w.at) { bool is = w.name == name && GetTickCount() - w.at < 5000; w.at = 0; w.id = NOBODY; return is; } return false; }
static int in_order(const u8* m, const From* f, u8* s) {
    if (m[0] == 0x23) {                                                  // what is packed in must fill it exactly. If not, an empty one takes its place: it counts, and the order stays the same
        u8 *p = (u8*)m + 4, *e = (u8*)m + 2 + m[1]; for (; p + 2 <= e && known(*p); p += 2 + p[1]) if (p[1] > e - p - 2) break;
        if (p != e) { p = (u8*)m + 4; p[0] = 6; p[1] = (u8)(e - p - 2); g_emptied = true; }          // 6: nobody reads it
    }
    if (m[0] == 0x23 || m[0] == 0x25) if (left_with_it(f->id, m[2])) return LATER;
    if (s[S_WAITS]) {                                                    // joining: the game keeps them for later, only the host's count at once
        int h = (int)u32(ptr(s, 4), 0x5c); if (h < 0 || h >= members()) return 14;
        if (u32(person(h), 8) != f->id) {
            u8 *k = ptr(s, S_KEPT_FIRST), *e = ptr(s, S_KEPT), *room = ptr(s, S_KEPT_ROOM); int his = 0; if (e >= room) return 3;
            for (u8* q = k; q < e; q += 8) his += u32(q, 0) == f->id;
            return his >= (room - k) / 8 / 4 ? 17 : 0;                    // a quarter of the room for each
        }
    }
    switch (m[0]) {
    case 0x23: case 0x25: {
        int why = m[0] == 0x23 ? package(m, s, f) : has_read(m, s, f); if (why > 0) spoken(s, f->id); return why;      // left out: then the next one is his own again
    }
    case 0x26: return asks_for(m, s, f);
    case 0x27: { int why = passes_on(m, s, f); if (why) leave_next(f->id, m[2]); return why; }
    case 0x29: return comes_after(m, s, f);
    case 0x2a: case 0x2b: return members() <= PLAYERS ? 0 : 15;
    }
    return 0;
}
// Without such a message the two PCs do not count alike any more, so the connection to the one who sent it ends. (14, 6: he is just joining or leaving, that can happen.)
static int out_of_step(const u8* m, const From* f, int why) {
    if (why > 0 && why != 14 && why != 6 && why != 3 && m[0] != 0x26 && m[0] < 0x2a) part_with(f->id, why);
    return why;
}
static int common_order(const u8* m, const From* f) { u8* s = ptr(net(), N_ORDER); return s ? out_of_step(m, f, in_order(m, f, s)) : 0; }

// ---- the race -----------------------------------------------------------------------
static u8* listener(unsigned reads) {                                     // who gets the messages: the race, the clocks
    for (u8 **p = (u8**)ptr(net(), N_LISTENERS), **e = (u8**)ptr(net(), N_LISTENERS + 4); p < e; p++) if (u32(*p, 4) == (uint32_t)(uintptr_t)va(reads)) return ptr(*p, 8);
    return NULL;
}
static const int R_CARS = 0x14, R_OVER = 0x20890, R_TURN = 0x2089c, R_TURNS = 0x208a0, R_MARKS = 0x20a28, R_FILM = 0x28a7c, D_CAR = 0x33c, D_PLAYER = 0x6bc;
static u8* race() { u8* r = listener(0x4e09b0); return r && !u32(r, R_OVER) ? r : NULL; }        // none: the game does nothing with it
static u8* driver(u8* r, int i) { u8** d = (u8**)ptr(r, R_CARS); return i >= 0 && i < (ptr(r, R_CARS + 4) - (u8*)d) / 4 ? d[i] : NULL; }
static u8* driver_in(u8* r, int i) { return driver(r, u32(r, R_TURNS) ? (int)u32(r, R_TURN) - 1 : i); }                   // stunts: always the one whose turn it is
static u8* player_of(u8* d) { u8* l = ptr(net(), N_OBJECTS); u8* p = l && !l[L_STOPPED] ? object(l, u32(d, D_PLAYER)) : NULL; return p && is_player(p) ? p : NULL; }
static int of_car(const u8* m, const From* f, bool own) {
    u8* r = race(); if (!r) return 0;
    int i = m[2]; if (!u32(r, R_TURNS) && i >= (ptr(r, R_CARS + 4) - ptr(r, R_CARS)) / 4) return 16;
    u8* d = driver_in(r, i); if (!d || !ptr(d, D_CAR)) return LATER;
    if (!own) return 0;
    u8* p = player_of(d); return !p ? LATER : u32(p, P_PEER) == f->id ? 0 : 6;
}
static int own_car(const u8* m, const From* f) { return of_car(m, f, true); }
static int wheel(const u8* m, const From* f) { return m[3] > 3 ? 16 : of_car(m, f, false); }       // whoever works out the crash tells it
static bool his(u8* d, const From* f) { u8* p = d ? player_of(d) : NULL; return p && u32(p, P_PEER) == f->id; }
// A race is started by the PC that leads it, a stunt by the one whose turn it is.
static int start(const u8*, const From* f) { u8* r = race(); return !r || from_leader(f) || from_host(f) || (u32(r, R_TURNS) && his(driver_in(r, 0), f)) ? 0 : 6; }
static u8* turn(const From* f, int& why) {                                // the one whose turn it is shows the others his stunt
    u8* r = race(); why = 0; if (!r) return NULL;
    u8* d = driver_in(r, 0); if (!d || !ptr(d, D_CAR) || !his(d, f)) { why = LATER; return NULL; }       // the last piece may come when it is the next one's turn already: the game leaves it out as well
    return d;
}
static bool his_stunt(const From* f) {                                    // his turn, or it was just now
    u8* r = race(); if (!r || !u32(r, R_TURNS)) return false;
    int n = (int)(ptr(r, R_CARS + 4) - ptr(r, R_CARS)) / 4, i = (int)u32(r, R_TURN) - 1; return his(driver(r, i), f) || (n > 0 && his(driver(r, i > 0 ? i - 1 : n - 1), f));
}
// A film: +4 room, +8 where, +0xc bits used. A car gets its film with the first piece, from a stack (first, top).
static bool film_fits(u8* film, unsigned more, unsigned stack) {
    if (!ptr(film, 8)) return stack && *(u8**)va(stack) < *(u8**)va(stack + 4);
    return u32(film, 0xc) / 8 + more <= u32(film, 4);
}
static int film(const u8* m, const From* f) {                             // the game itself stops recording this far before the end
    int why; u8* d = turn(f, why); if (!d) return why;
    return (m[0] == 0x6e ? film_fits(ptr(d, D_CAR) + 0x62ac, 0x201, 0x8dacb8) : film_fits(ptr(d, D_CAR) + 0x4644, 0x801, 0x8dacc4)) ? 0 : 17;
}
static int throw_film(const u8* m, const From* f) { int why; u8* d = turn(f, why); return !d ? why : film_fits(race() + R_FILM, m[1] + 1, 0) ? 0 : 17; }
static int mark(const u8*, const From* f) { int why; u8* d = turn(f, why); return !d ? why : u32(race(), R_MARKS) < 200 ? 0 : 17; }
// The clocks: one for every PC, +8 steps not used yet, +0xf68 whose steps the messages of this PC are, +0xf6c a list of who listens to it, 12 at most.
static u8* clock_of(u8* all, uint32_t id) { for (u8 **p = (u8**)ptr(all, 0x2488), **e = (u8**)ptr(all, 0x248c); p < e; p++) if (u32(*p, 0x1050) == id) return *p; return NULL; }
static int ticker(const u8* m, const From* f) {
    u8 *all = listener(0x50f490), *c = all ? clock_of(all, f->id) : NULL; if (!c) return 0;
    if ((m[0] == 0x7d || m[0] == 0x81) && u32(m, 2) == u32(net(), N_SELF)) return 6;               // this PC is not gone
    if (m[0] == 0x7d) return closed(u32(m, 2)) ? 0 : 6;                  // what follows are somebody else's steps: the game asks for them when he is gone
    if (m[0] == 0x81) return u32(c, 0xf68) != NOBODY && u32(c, 0xf68) == u32(m, 2) ? 0 : 6;          // his last step
    if (m[0] == 0x7b || m[0] == 0x7c) {                                  // I listen to him, not any more
        c = clock_of(all, u32(m, 2)); if (!c) return 0;
        u8 *p = ptr(c, 0xf6c), *e = ptr(c, 0xf70); for (u8* q = p; q < e; q += 8) if (u32(q, 0) == f->id) return 0;
        return m[0] == 0x7b ? e - p < 12 * 8 ? 0 : 17 : p == e ? 0 : 17;
    }
    if (m[0] != 0x74) return 0;
    if (u32(c, 0xf68) != NOBODY) c = clock_of(all, u32(c, 0xf68));
    return !c || c[0x1048] || u32(c, 8) < 0x3c ? 0 : 17;                  // the game's own limit is 0x40, and it puts one in itself for somebody who is gone
}
// Something that happened in the race: +2 the player, from 1, +3 a value, +7 what, +9 another value. The list is everything the game sends.
static const u8 EVENTS[] = { 0x71, 0x79, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e, 0x7f, 0x80, 0x81, 0x86, 0x87, 0x88, 0x89, 0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x91, 0x92, 0x93, 0x94, 0x96, 0x98, 0x9a };      // 0x1771 and so on
static const unsigned LAP = 0x1789, TWO_PLAYERS = 0x1798; static const uint32_t LAPS = 10;
static bool in_race(uint32_t player, bool& any) {
    u8 *points = *(u8**)va(0x8da5d0), *game = *(u8**)va(0x8e8410), *r = game ? ptr(game, 0x9b8) : NULL; any = points && r && ptr(points, 8) < ptr(points, 0xc);
    if (!any || player - 1 >= (uint32_t)(ptr(r, R_CARS + 4) - ptr(r, R_CARS)) / 4) return false;
    for (u8 **p = (u8**)ptr(points, 8), **e = (u8**)ptr(points, 0xc); p < e; p++) if (*p && u32(*p, 4) == player - 1) return true;
    return false;
}
// These a PC tells only about its own driver, or about the one whose steps it passes on because he is gone.
static const u8 OWN_EVENTS[] = { 0x7c, 0x80, 0x87, 0x88, 0x89, 0x8b, 0x8e, 0x91, 0x93, 0x94, 0x96 };
static bool may_tell(uint32_t player, unsigned what, u8* clock, const From* f) {
    bool own = false; for (u8 e : OWN_EVENTS) if (what == 0x1700u + e) own = true;
    u8 *d = own ? driver(ptr(*(u8**)va(0x8e8410), 0x9b8), (int)player - 1) : NULL, *p = d ? player_of(d) : NULL;
    return !p || u32(p, P_PEER) == f->id || (u32(clock, 0xf68) != NOBODY && u32(clock, 0xf68) == u32(p, P_PEER));
}
static int event(const u8* m, const From* f) {
    u8 *all = listener(0x50f490), *clock = all ? clock_of(all, f->id) : NULL; if (!clock) return 0;
    unsigned what = u16(m, 7); bool any, known_ = false; for (u8 e : EVENTS) if (what == 0x1700u + e) known_ = true;
    if (!known_) return 20;
    if (!in_race(m[2], any)) return any ? 16 : LATER;                      // LATER: the race is not there yet, or not any more
    if (!may_tell(m[2], what, clock, f)) return 6;
    return what == LAP ? u32(m, 9) - 1 < LAPS ? 0 : 20 : what == TWO_PLAYERS && !in_race(u32(m, 9), any) ? 16 : 0;
}

// ---- all types -------------------------------------------------------------------------
enum { ANYBODY, MEMBER, HOST };                                           // who may send it; more exactly: see the last column
enum { ALL, GUESTS, ONLY_HOST };                                          // whose game reads it
struct Rule { u8 type, least, most, from, at; bool alone; int (*fits)(const u8*, const From*); };      // the length; alone: never packed into 0x23
static const Rule RULES[] = {
    // joining, leaving
    { 0x07, 0x55, 0x55, ANYBODY, ONLY_HOST, true, join },                 // may I join
    { 0x08, 8, 8, HOST, GUESTS, false, NULL },                             // yes
    { 0x09, 0, 0, HOST, GUESTS, false, NULL },                             // the last of those who are there already
    { 0x0a, 4, 4, MEMBER, ALL, false, gone },                              // somebody is gone: himself, or a PC that does not hear him any more
    { 0x12, 0, 0, ANYBODY, ALL, false, NULL },                             // goodbye
    { 0x13, 0x21, 0x21, HOST, GUESTS, false, told_member },
    { 0x1a, 8, 8, MEMBER, ONLY_HOST, false, NULL },                        // these two do not reach each other
    { 0x1b, 9, 9, HOST, GUESTS, false, NULL },                             // try this address
    { 0x21, 0, 0, MEMBER, ALL, false, NULL },
    { 0x2f, 0x50, 0x50, HOST, GUESTS, false, newcomer },
    { 0x30, 4, 4, HOST, GUESTS, false, leaves },
    { 0x31, 0, 0, MEMBER, GUESTS, false, i_am_host },
    { 0x32, 0, 0, MEMBER, ALL, false, NULL },                              // ready
    { 0x33, 0, 0, MEMBER, ALL, false, done },
    { 0x3b, 0, 0, MEMBER, ALL, false, connects },
    // the common order
    { 0x23, 4, 0xf9, MEMBER, ALL, true, common_order }, { 0x25, 5, 5, MEMBER, ALL, true, common_order }, { 0x26, 9, 9, MEMBER, ALL, true, common_order },
    { 0x27, 5, 5, MEMBER, ALL, true, common_order }, { 0x28, 1, 1, MEMBER, ALL, false, NULL }, { 0x29, 0x11, 0x11, MEMBER, ALL, true, common_order },
    { 0x2a, 0x21, 0x21, HOST, ALL, true, common_order }, { 0x2b, 0x61, 0x61, HOST, ALL, true, common_order },
    // lobby
    { 0x16, 9, 0xd, MEMBER, ALL, false, voice_switch },
    { 0x1c, 3, 0xff, HOST, ALL, false, update }, { 0x2e, 3, 0xff, MEMBER, ALL, false, update },
    { 0x1d, 5, 5, MEMBER, ALL, false, create_wrong }, { 0x2d, 5, 5, MEMBER, ALL, false, create_wrong },        // the host, or for the race the PC that leads it
    { 0x34, 0xb, 0xb, HOST, ALL, false, players },
    { 0x35, 0x12, 0x12, HOST, ALL, false, NULL },
    { 0x66, 8, 0xa8, MEMBER, ALL, false, NULL },                           // chat
    // race
    { 0x39, 4, 4, MEMBER, ALL, false, start },
    { 0x67, 0x36, 0x36, MEMBER, ALL, false, own_car }, { 0x68, 0x14, 0x14, MEMBER, ALL, false, own_car },
    { 0x6b, 0x17, 0x17, MEMBER, ALL, false, own_car }, { 0x6c, 1, 1, MEMBER, ALL, false, own_car },
    { 0x6d, 2, 2, MEMBER, ALL, false, wheel },
    { 0x6e, 1, 0xff, MEMBER, ALL, false, film }, { 0x6f, 1, 0xff, MEMBER, ALL, false, film },
    { 0x70, 1, 0xff, MEMBER, ALL, false, throw_film },
    { 0x71, 0x24, 0x24, MEMBER, ALL, false, mark },                        // where the driver came down
    { 0x72, 0, 0, MEMBER, ALL, false, NULL },
    { 0x74, 0xe, 0xe, MEMBER, ALL, false, ticker }, { 0x75, 0, 0, MEMBER, ALL, false, ticker }, { 0x76, 0, 0, MEMBER, ALL, false, ticker }, { 0x7b, 8, 8, MEMBER, ALL, false, ticker },
    { 0x7c, 4, 4, MEMBER, ALL, false, ticker }, { 0x7d, 4, 4, MEMBER, ALL, false, ticker }, { 0x7e, 0, 0, MEMBER, ALL, false, ticker },
    { 0x81, 8, 8, MEMBER, ALL, true, ticker }, { 0x82, 0xb, 0xb, MEMBER, ALL, true, event },
};
static const Rule* rule(int type) { for (const Rule& r : RULES) if (r.type == type) return &r; return NULL; }
static bool known(int type) { const Rule* r = rule(type); return r && !r->alone; }

enum { ORDERED, DIRECT, KEPT };                                           // how it got here: in the common order, straight from the other PC, kept while joining
static int wrong(const u8* m, const From* f, int way) {                   // 0: fine, LATER: out of place, but that happens; otherwise what is wrong
    if (!net()) return 0;
    const Rule* r = rule(m[0]); if (!r) return m[0] < 0x13 ? LATER : 12;  // small ones are the connection's own: the game does nothing with them here
    if (m[1] < r->least || m[1] > r->most) return r->fits == common_order ? out_of_step(m, f, 1) : 1;
    if (r->alone && way == ORDERED) return 2;
    bool hosting = net()[N_HOSTING]; if (r->at == (hosting ? GUESTS : ONLY_HOST)) return 0;                  // the game leaves it out
    if (r->from == MEMBER ? f->id == NOBODY : r->from == HOST && !from_host(f)) return 2;
    return r->fits ? r->fits(m, f) : 0;
}

// ---- packets -----------------------------------------------------------------------------
// A packet: length + 0x14, the sender's number, this PC's number, the game, a clock, whom to pass it on to, flags; then messages; then maybe a bit of voice.
static const int D_NUMBER = 2, D_TO = 6, D_GAME = 0xa, D_FOR = 0x12, D_FLAGS = 0x15, D_START = 0x16, FORWARD = 1, FORWARDED = 2;
static const int T_FORWARD = 0x9c, FORWARD_ROOM = 512, FILLER = 6;        // packets waiting to be passed on; the type the game itself uses to fill a packet up
static void taken_out(int type);
static struct { uint32_t number; DWORD at; } g_heard[16];                 // when a PC was last heard without a detour
static void heard(uint32_t number) {
    int old = 0; DWORD now = GetTickCount();
    for (int k = 0; k < 16; k++) { if (g_heard[k].number == number) { old = k; break; } if (now - g_heard[k].at > now - g_heard[old].at) old = k; }
    g_heard[old].number = number; g_heard[old].at = now;
}
static bool heard_lately(uint32_t number) { for (auto& h : g_heard) if (h.number == number && GetTickCount() - h.at < 3000) return true; return false; }
static bool own_address(u8* c, uint32_t ip) { for (int k = 0; k < 4; k++) if (ip && u32(c, C_IP + 4 * k) == ip) return true; return ip && u32(c, C_TRY) == 3 && u32(c, C_TRY_IP) == ip; }
static bool messages_fill(const u8* p, unsigned n) {
    for (unsigned at = 0; at < n; at += 2 + p[at + 1]) {
        while (at < n && !p[at]) at++;
        if (at < n && (at + 2 > n || p[at + 1] > n - at - 2 || (p[at] == 4 && !p[at + 1]))) return false;      // 4: here begins a numbered part
        if (at >= n) break;
    }
    return true;
}
// Messages that must not even be stored become filler, the rest of the packet stays: too short for what the connection itself reads in them; types that are marks inside a PC.
// Passed on for another PC: also what ties a connection to an address, that always comes straight.
static int take_out(u8* p, unsigned n, bool forwarded) {
    static const u8 least[0x12] = { 0, 0, 0, 1, 1, 8, 0, 0x55, 8, 0, 0, 0, 0, 6, 5, 6, 4, 3 }; int type = 0;
    for (unsigned at = 0; at < n; ) {
        u8& t = p[at]; if (!t) { at++; continue; }
        if (t >= 0x80 ? !rule(t) : t < 0x12 && (p[at + 1] < least[t] || (forwarded && (t == 5 || t == 8)))) { type = t; t = FILLER; }
        at += 2 + p[at + 1];
    }
    return type;
}
static bool voice_fits(const u8* p, unsigned n) {                          // number of the first piece, which are there, how many
    u8 *s = *(u8**)va(0x8da62c), *v = s ? ptr(s, 0x18) : NULL; if (!n || !v || !*(u8**)va(0x8da638)) return true;
    if (n < 6 || p[5] > 8 || u32(p, 0) >= 0x100000) return false;
    unsigned size = 6; for (int k = 0; k < p[5]; k++) if (p[4] >> k & 1) size += (u32(v, 0x8c) + 7) / 8;
    return size <= n;
}
static int packet_wrong(u8* t, const u8* from, u8* packet) {
    u8* d = ptr(packet, 0x18); unsigned n = u32(packet, 0x20);
    if ((n >= 2 && d[0] == 0xfe && d[1] == 0xfd) || (n >= 6 && !memcmp(d, va(0x68138c), 6))) return 0;       // "who is hosting", and the answers
    if (n < (unsigned)D_START) return 20;
    if (u32(d, D_TO) != *(uint32_t*)va(0x8da650) || u32(d, D_GAME) != **(uint32_t**)va(0x697f14)) return 0;     // not for this game: it leaves it out
    unsigned size = u16(d, 0); if (size < 0x14 || (size -= 0x14) > n - D_START) return 20;
    if (!messages_fill(d + D_START, size)) return 21;
    uint32_t number = u32(d, D_NUMBER), ip = u32(from, 4); u8* c = connection(t, C_NUMBER, number); bool forwarded = d[D_FLAGS] & FORWARDED;
    if (!ip || (c && !own_address(c, ip))) return 22;
    if (int type = take_out(d + D_START, size, forwarded)) taken_out(type);
    if (!(d[D_FLAGS] & FORWARD) && !voice_fits(d + D_START + size, n - D_START - size)) { *(uint16_t*)(packet + 6) = 0; taken_out(0); }       // +6: how much voice there is
    if (d[D_FLAGS] & FORWARD && u32(t, T_FORWARD) >= (unsigned)FORWARD_ROOM) return LATER;
    if (forwarded) {                                                      // passed on for somebody who does not reach this PC himself
        u8* x = connection(t, C_ID, u16(d, D_FOR)); if (!c || c[C_CLOSED] || u32(c, C_ID) == NOBODY) return 23;
        if (!x || !x[C_READY]) return LATER;                              // still trying to reach each other: soon he does, or is given up
        if (x == c || (x[C_DIRECT] && (heard_lately(u32(x, C_NUMBER)) || (!net()[N_HOSTING] && u32(x, C_ID) == u32(net(), N_HOST))))) return 23;
        return 0;
    }
    if (c) { heard(number); return 0; }
    if (size < 0x57 || d[D_START] != 7) return LATER;                     // somebody new begins with "may I join"; what comes late from somebody who left does not count
    u8 **p = (u8**)ptr(t, 0x58), **e = (u8**)ptr(t, 0x5c); if (e - p >= 10) return LATER;
    int same = 0, others = (int)(e - p); for (; p < e; p++) { if (u32(*p, C_NUMBER) == number) return LATER; same += u32(*p, C_IP) == ip; }      // he asks again and again until he gets an answer
    return same < (others < 4 ? 3 : 1) ? 0 : LATER;                       // one PC, tried again after a crash; if many ask, one place for each
}

#ifdef GUARD_TRACE
#include "steam_trace.h"
#else
#define trace_message(m, f, way, why) (void)0
#define trace_before(f, way) (void)0
#define trace_packet(why, d, n) (void)0
#define trace_taken(type) (void)0
#endif
static void left_out(const char* what, unsigned& count, DWORD& last, int why, unsigned type, unsigned size) {
    DWORD now = GetTickCount(); count++;
    if (!last || now - last > 5000) { last = now | 1; logln("malformed %s left out: %u so far (the last: type %02x, length %u, check %d)", what, count, type, size, why); }
}
static void taken_out(int type) { static unsigned count; static DWORD last; trace_taken(type); left_out(type ? "messages in a packet" : "voice", count, last, 21, type, 0); }       // on the network thread
extern "C" int __cdecl guard_message(const u8* m, const From* f, int way) {       // on the game's thread
    static unsigned count; static DWORD last;
    trace_before(f, way); g_emptied = false; int why = wrong(m, f, way); trace_message(m, f, way, why);
    if (why > 0 || g_emptied) left_out("messages", count, last, why > 0 ? why : 13, m[0], m[1]);
    return !why;
}
// The game looks whether a package that never came is lost for good: nobody who is still there has it. What it found out to be not lost is remembered until it looks through all of
// them the next time.
extern "C" { unsigned g_guard_pass; void* g_guard_search; }
extern "C" void __cdecl guard_look() { g_guard_pass++; if (net()) watch_order(); }        // before the game looks for the next message of the common order
static struct { u8* package; unsigned pass; } g_not_lost[4096];           // at most 8 rings of 257
static unsigned place_of(u8* p) { return ((unsigned)(uintptr_t)p >> 4) * 2654435761u >> 20; }
extern "C" int __cdecl guard_not_lost(u8* p) {
    if (p[4] & 8) return 0;                                               // 8: given up meanwhile
    for (unsigned k = place_of(p), n = 0; n < 4096 && g_not_lost[k].pass == g_guard_pass; k = (k + 1) & 4095, n++) if (g_not_lost[k].package == p) return 1;
    return 0;
}
extern "C" void __cdecl guard_note(u8* p) { for (unsigned k = place_of(p), n = 0; n < 4096; k = (k + 1) & 4095, n++) if (g_not_lost[k].pass != g_guard_pass) { g_not_lost[k].package = p; g_not_lost[k].pass = g_guard_pass; return; } }
extern "C" int __cdecl guard_datagram(u8* t, const u8* from, u8* packet) {        // on the network thread, the connections are locked
    static unsigned count; static DWORD last;
    int why = net() ? packet_wrong(t, from, packet) : 0; unsigned n = u32(packet, 0x20); trace_packet(why, ptr(packet, 0x18), n);
    if (why > 0) left_out("packets", count, last, why, n > (unsigned)D_START ? ptr(packet, 0x18)[D_START] : 0, n);
    return !why;
}
extern "C" { void *g_guard_raw, *g_guard_order, *g_guard_kept, *g_guard_packet, *g_guard_drop; }
extern "C" void guard_raw(); extern "C" void guard_order(); extern "C" void guard_kept(); extern "C" void guard_packet(); extern "C" void guard_search();
// next_packet(connections, from), and next_in_order(from) with the order in eax; both take their arguments off the stack.
// kept(message, from) with the order in ecx; packet(connections, address) with the packet in ebx: these two do the work or not.
// search() with the package in ecx, the answer in al.
asm(".globl _guard_raw\n_guard_raw:\n"
    "1: pushl 8(%esp)\n pushl 8(%esp)\n call *_g_guard_raw\n testl %eax, %eax\n jz 2f\n"
    " pushl %eax\n pushl $1\n pushl 16(%esp)\n pushl 8(%esp)\n call _guard_message\n addl $12, %esp\n testl %eax, %eax\n popl %eax\n jz 1b\n"
    "2: ret $8\n"
    ".globl _guard_order\n_guard_order:\n pushl %eax\n"
    "1: call _guard_look\n movl (%esp), %eax\n pushl 8(%esp)\n call *_g_guard_order\n testl %eax, %eax\n jz 2f\n"
    " pushl %eax\n pushl $0\n pushl 16(%esp)\n pushl 8(%esp)\n call _guard_message\n addl $12, %esp\n testl %eax, %eax\n popl %eax\n jz 1b\n"
    "2: addl $4, %esp\n ret $4\n"
    ".globl _guard_kept\n_guard_kept:\n pushl %ecx\n pushl $2\n pushl 16(%esp)\n pushl 16(%esp)\n call _guard_message\n addl $12, %esp\n popl %ecx\n"
    " testl %eax, %eax\n jz 1f\n jmp *_g_guard_kept\n1: ret $8\n"
    ".globl _guard_packet\n_guard_packet:\n pushl %ebx\n pushl 12(%esp)\n pushl 12(%esp)\n call _guard_datagram\n addl $12, %esp\n"
    " testl %eax, %eax\n jz 1f\n jmp *_g_guard_packet\n1: movl %ebx, %eax\n call *_g_guard_drop\n ret $8\n"
    ".globl _guard_search\n_guard_search:\n pushl %ecx\n call _guard_not_lost\n popl %ecx\n testl %eax, %eax\n jnz 1f\n"
    " pushl %ecx\n call *_g_guard_search\n popl %ecx\n testb %al, %al\n jnz 2f\n pushl %ecx\n call _guard_note\n popl %ecx\n"
    "1: xorl %eax, %eax\n2: ret\n");
static void take() {
    static const struct { unsigned at, to; void* by; void** real; } CALLS[] = {
        { 0x4e4e82, 0x5064d0, (void*)guard_raw, &g_guard_raw }, { 0x4e4ebc, 0x4e7730, (void*)guard_order, &g_guard_order }, { 0x4e7db1, 0x4e79e0, (void*)guard_kept, &g_guard_kept },
        { 0x5076de, 0x506160, (void*)guard_packet, &g_guard_packet }, { 0x507788, 0x506160, (void*)guard_packet, &g_guard_packet },
        { 0x4e6ffb, 0x4e6f30, (void*)guard_search, &g_guard_search }, { 0x4e775e, 0x4e6f30, (void*)guard_search, &g_guard_search }, { 0x4e627f, 0x4e6f30, (void*)guard_search, &g_guard_search } };
    for (auto& c : CALLS) if (!is_call(c.at, c.to)) { logln("messages: other code than expected; they are not checked"); return; }
    g_guard_drop = va(0x508c10); int n = 0;
    for (auto& c : CALLS) { *c.real = va(c.to); if (!put_call(c.at, c.by)) break; n++; }
    if (n == sizeof CALLS / sizeof *CALLS) return;
    while (n--) put_call(CALLS[n].at, va(CALLS[n].to));                    // all or none
    logln("messages: could not change the game's code; they are not checked");
}
}
