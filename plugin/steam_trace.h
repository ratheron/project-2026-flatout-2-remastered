// Test builds only (-DGUARD_TRACE, and "trace messages" in fo2_steam.txt): what a normal game sends, for the rules in steam_guard.h.
// Every kind of message is written down once: type, length, who sent it, which way; for changes to a shared object also which field.
// Who: self, host, lead (the PC that leads the race), member, new (connected, but not a member yet), nobody (not connected).
static bool g_tracing; static char g_seen[1500][72]; static int g_seens;
static void saw(const char* f, ...) {
    char s[72]; va_list a; va_start(a, f); vsnprintf(s, sizeof s, f, a); va_end(a);
    for (int k = 0; k < g_seens; k++) if (!strcmp(g_seen[k], s)) return;
    if (g_seens < 1500) { strcpy(g_seen[g_seens++], s); logln("trace: %s", s); }
}
static void trace_objects() {                                             // once per kind: how each of its fields is read, and what its references are
    static DWORD last; static bool done[16]; DWORD now = GetTickCount(); if (!g_tracing || now - last < 2000) return;
    last = now;
    for (int w = 0; w < 2; w++) {
        u8* l = list_of(w); if (!l) continue;
        for (u8 **p = (u8**)ptr(l, 0), **e = (u8**)ptr(l, 4); p < e; p++) {
            int kind = 0; for (const Kind& k : KINDS) if (is_class(*p, k.vt)) kind = k.kind;
            if (kind > 15 || done[kind]) continue;
            done[kind] = true; u8 **f = (u8**)ptr(*p, O_FIELDS), **fe = (u8**)ptr(*p, O_FIELDS + 4); char x[900]; int n = 0;
            for (int k = 0; f + k < fe && k < 32; k++) n += sprintf(x + n, "%d:%x@%x ", k, u32(ptr(f[k], 0), 0xc), (unsigned)(f[k] - *p));
            logln("trace: list %d kind %d (class %x), %d fields: %s", w, kind, u32(*p, 0), (int)(fe - f), x);
        }
    }
}
static void trace_waiting() {                                             // the largest numbers so far: packages not read by all yet, packages one waits for, packages that wait for one
    static int most[3]; u8* s = ptr(net(), N_ORDER); if (!g_tracing || !s) return;
    int now[3] = { 0, 0, 0 };
    for (int i = 0; i < members(); i++) {
        u8 *r = row(s, i), *g = r ? ptr(r, 0x4c) : NULL; if (!g) continue;
        int n = (int)u32(g, 4); if (n > now[0]) now[0] = n;
        u8 **ring = (u8**)ptr(g, 0x40c), **slot = (u8**)ptr(g, 0x410);
        for (int k = 0; k < n && k < 257; k++) {
            u8* p = *slot; if (++slot == ring + 257) slot = ring;
            if (p) for (int w = 0; w < 2; w++) { int c = (int)(ptr(p, 0x18 + 12 * w) - ptr(p, 0x14 + 12 * w)) / 4; if (c > now[1 + w]) now[1 + w] = c; }
        }
    }
    bool more = false; for (int k = 0; k < 3; k++) if (now[k] > most[k]) { most[k] = now[k]; more = true; }
    if (more) logln("trace: %d members, packages not read by all yet at most %d, one waits for at most %d, at most %d wait for one", members(), most[0], most[1], most[2]);
}
static const char* who(const From* f) {
    if (f->id == NOBODY) return "nobody";
    u8* n = net(); if (f->id == u32(n, N_SELF)) return "self";
    if (!n[N_HOSTING] && f->id == u32(n, N_HOST)) return "host";
    return from_leader(f) ? "lead" : member(f->id) < 0 ? "new" : "member";
}
static const From* g_from; static int g_way; static const char* const WAYS[] = { "ordered", "direct", "kept" };
static int g_obj_kind, g_obj_field;
static void trace_ref(int to, int number, u8* o) {
    if (g_tracing && g_from) saw("reference in kind %d field %d is %s%d, wanted %d", g_obj_kind, g_obj_field, number == NOTHING ? "nothing " : number > NOTHING ? "NOT KNOWN YET " : o ? "kind " : "UNKNOWN ", o ? kind_of(o) : 0, to);
}
static void trace_change(u8* o, int field, bool fits, Bits b) {
    g_obj_kind = kind_of(o); g_obj_field = field; if (!g_tracing || !g_from) return;
    const char* own = g_obj_kind != 3 ? "" : u32(o, P_PEER) == g_from->id ? " his own" : " SOMEBODY ELSE'S";
    saw("change kind %d%s field %d from %s, %s%s", g_obj_kind, own, field, who(g_from), WAYS[g_way], fits ? "" : ": REFUSED"); if (!fits) saw("bits of it %02x", b.get(8));
    if (g_obj_kind == 2 && field == S_RACE) { u8* l = ((u8**)ptr(o, O_FIELDS))[S_RACES]; saw("race number %d, list of %d", b.get(4), (int)(ptr(l, 0x61c) - ptr(l, 0x618)) / 12); }
}
static void trace_note(const char* f, int a, int b) { if (g_tracing && g_from) saw(f, a, b); }
static void trace_before(const From* f, int way) { g_from = f; g_way = way; if (net()) { trace_objects(); trace_waiting(); } }
static void trace_message(const u8* m, const From* f, int way, int why) {
    g_from = NULL; if (!g_tracing || !net() || (m[0] < 0x13 && !rule(m[0]))) return;      // the connection's own ones are left out always: filler and so on
    static int shown; if (why && shown < 60) { shown++; char x[200]; int n = 0; for (int k = 0; k < 2 + m[1] && k < 60; k++) n += sprintf(x + n, "%02x ", m[k]); logln("trace: check %d, %s, %s: %s", why, who(f), WAYS[way], x); }
    char size[16]; const Rule* r = rule(m[0]); if (r && r->least != r->most) strcpy(size, "any"); else sprintf(size, "%u", m[1]);
    const char *here = net()[N_HOSTING] ? "host" : "guest", *by = who(f);
    saw("%02x length %s from %s, %s, at a %s%s", m[0], size, by, WAYS[way], here, why ? why < 0 ? ": out of place" : ": LEFT OUT" : "");
    if (why) saw("%02x length %u from %s: check %d", m[0], m[1], by, why);
    if (m[0] == 0x6d && race() && m[1] > 1) { u8 *d = driver_in(race(), m[2]), *p = d ? player_of(d) : NULL; saw("6d about %s car, from %s", !p ? "nobody's" : u32(p, P_PEER) == f->id ? "his own" : "ANOTHER'S", by); }
    if (m[0] == 0x82 && m[1] > 10) {                                     // what happened, and whether it is about a driver of the PC that says so
        u8 *r = race(), *d = r ? driver(r, m[2] - 1) : NULL, *p = d ? player_of(d) : NULL, *all = listener(0x50f490), *c = all ? clock_of(all, f->id) : NULL;
        const char* about = !p ? "nobody's" : u32(p, P_PEER) == f->id ? "his own" : c && u32(c, 0xf68) == u32(p, P_PEER) ? "one he passes on" : "ANOTHER'S";
        saw("82 event %x about %s driver, from %s", u16(m, 7), about, by); if (u16(m, 7) == LAP) saw("82 event %x with lap %u", LAP, u32(m, 9)); if (why) saw("82 event %x player %u: check %d", u16(m, 7), m[2], why);
    }
    if (m[0] == 0x7d && m[1] > 3) saw("7d about %s", closed(u32(m, 2)) ? "somebody who is gone" : "SOMEBODY WHO IS HERE");
    if (m[0] == 0x32 || m[0] == 0x3b) { u8* t = task(); saw("%02x while waiting for %d, from %s%s", m[0], t ? (int)u32(t, 0) : 0, by, t && task_id(t) == f->id ? " himself" : ""); }
    if (m[0] == 0x1a && m[1] > 7) saw("1a about %s", u32(m, 2) == f->id || u32(m, 6) == f->id ? "himself" : "OTHERS");
    if (m[0] == 0x0a && m[1] > 3) saw("0a about %s from %s", u32(m, 2) == f->id ? "himself" : lost(u32(m, 2)) ? "somebody who is lost here too" : "SOMEBODY WHO IS HERE", by);
}
static LONG g_taken[256];                                                 // what was taken out of packets, by type; 0: voice
static void trace_taken(int type) { g_taken[type & 255]++; }
static void trace_packet(int why, const u8* d, unsigned n) {              // on the network thread: only counted
    static LONG count[32]; static DWORD last; if (!g_tracing) return;
    count[why < 0 ? 31 : why & 31]++; if (n > (unsigned)D_START && d[D_FLAGS] & 2) count[30]++;
    DWORD now = GetTickCount(); if (now - last < 10000) return;
    last = now; logln("trace: packets %ld fine, %ld out of place, %ld passed on, %ld too short, %ld not filled, %ld other address, %ld passed on wrongly, %ld voice",
        count[0], count[31], count[30], count[20], count[21], count[22], count[23], g_taken[0]);
    for (int k = 1; k < 256; k++) if (g_taken[k]) logln("trace: type %02x taken out of packets %ld times", k, g_taken[k]);
}
