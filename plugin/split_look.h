// Free look in split screen, for every player: part of fo2_split.asi, included in the middle of it.
//
// The feel is the one of fo2_freelook.asi, and so is most of the code: the right stick turns the camera around the car
// and lets it spring back, near full stick it keeps turning; the look-back button faces the car from the front; the
// mouse, for whoever drives with the first keyboard, turns freely and eases back after a pause. Chase views only.
//
// fo2_freelook.asi itself knows one player and one camera. If it is there, split screen takes over its three places in
// the game when it creates such a race, so before the first picture of it, and hands them back when the menu is loaded
// again. It does not have to know. Whose stick turns which camera: own_devices().
#include <math.h>
#include "racecam.h"

// The camera mode of the settings page (settings.h). fo2_freelook.asi has the same row; if it is there, it speaks for both
enum { CAM_FREE, CAM_RACE };
static p26::Row g_page[] = { { "camera", "right stick: free = turns the camera, race = you look where the stick points, at once", 10, 11, 2, CAM_FREE, { "free", "race" },
    { { "CAMERA MODE", "KAMERA", "CAM\xc9RA", "TELECAMERA", "C\xc1MARA" } },
    { { { "FREE", "FREI", "LIBRE", "LIBERA", "LIBRE" } }, { { "RACE", "RENNEN", "COURSE", "GARA", "CARRERA" } } },
    { { { "In split screen: the right stick turns the camera around the car. Let go and it glides back. Takes effect at once.", "Im Splitscreen: Der rechte Stick dreht die Kamera um den Wagen. Losgelassen gleitet sie zur\xfc" "ck. Gilt sofort.", "En \xe9" "cran partag\xe9 : le stick droit fait tourner la cam\xe9ra autour de la voiture. Rel\xe2" "ch\xe9, elle revient en douceur. Effet imm\xe9" "diat.", "A schermo diviso: la levetta destra gira la telecamera attorno all'auto. Al rilascio torna indietro dolcemente. Vale subito.", "A pantalla dividida: el stick derecho gira la c\xe1mara alrededor del coche. Al soltarlo vuelve con suavidad. Se aplica al momento." } },
      { { "In split screen: you look where the right stick points. Let go and you look ahead again. Takes effect at once.", "Im Splitscreen: Du schaust dorthin, wohin der rechte Stick zeigt. Losgelassen schaust du wieder nach vorn. Gilt sofort.", "En \xe9" "cran partag\xe9 : vous regardez l\xe0 o\xf9 pointe le stick droit. Rel\xe2" "ch\xe9, vous regardez de nouveau devant. Effet imm\xe9" "diat.", "A schermo diviso: guardi dove punta la levetta destra. Al rilascio guardi di nuovo avanti. Vale subito.", "A pantalla dividida: miras hacia donde apunta el stick derecho. Al soltarlo miras de nuevo adelante. Se aplica al momento." } } } } };

static const unsigned VA_NODE_UPDATE = 0x54d0b0, VA_LOOKBACK = 0x46d46c, VA_SETVIEW_SLOT = 0x67d60c, VA_SETVIEW = 0x5a6f50;
static const unsigned char NODE_OP[6] = { 0x81, 0xEC, 0x04, 0x02, 0x00, 0x00 }, LOOKBACK_OP[8] = { 0x85, 0xC0, 0x8B, 0x85, 0xBC, 0x03, 0x00, 0x00 };
static const unsigned VT_CAMERA = 0x67b020, CAMERA_NODE = 0x20, NODE_WORLD = 0x80;       // the scene node in a camera object: world matrix, rows right, up, forward, position
static const unsigned PLAYER_DEVICE = 0x32c, PLAYER_CAR = 0x33c, CAR_MATRIX = 0x1b0, VIEW_PLAYER = 0x10, VIEW_NOW = 4;
static const double CHASE_MIN = 3.0, CHASE_MAX = 30.0;           // metres from the car: closer is a view from the car
static const float PITCH_LO = -8.0f, PITCH_HI = 65.0f;
static const double FLOOR_CAP = 1.6, FLOOR_DROP = 0.5;           // the turned camera stays this close to the height the game's own has over the road

struct Look {
    int held, hide;                                              // the look-back button; the game must not see it
    RaceStick race;                                              // the stick in race mode
    double yaw, pitch, spin, myaw, mpitch, mvyaw, mvpitch, idle; // stick: offset, turning on; mouse: offset, speed on the way back, pause
    bool steady; double at[3], up[3];                            // see steady_car()
    float out[16]; bool turned;                                  // what was written into the camera last
    LONGLONG last;
};
static Look g_look[PLAYERS];
static struct { bool on; DWORD drawn; const unsigned char *host, *cameras; unsigned char was[3][8]; } g_looking;
static bool g_mouseIn;
static double g_tick;                                            // seconds per count

static bool can_read(const void* p, unsigned n) { return p && !IsBadReadPtr(p, n); }
static void multiply(const float* a, const float* b, float* c) { for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { double s = 0; for (int k = 0; k < 4; k++) s += (double)a[i * 4 + k] * b[k * 4 + j]; c[i * 4 + j] = (float)s; } }
static void turn_about(const double ax[3], double deg, float* m) {
    double n = sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]); for (int i = 0; i < 16; i++) m[i] = i % 5 ? 0 : 1; if (n < 1e-6) return;
    double x = ax[0] / n, y = ax[1] / n, z = ax[2] / n, r = deg * 3.14159265358979 / 180, c = cos(r), s = sin(r), t = 1 - c;
    m[0] = (float)(t * x * x + c); m[1] = (float)(t * x * y + s * z); m[2] = (float)(t * x * z - s * y);
    m[4] = (float)(t * x * y - s * z); m[5] = (float)(t * y * y + c); m[6] = (float)(t * y * z + s * x);
    m[8] = (float)(t * x * z + s * y); m[9] = (float)(t * y * z - s * x); m[10] = (float)(t * z * z + c);
}
static void orbit(const float* m, const double T[3], double yaw, double pitch, float* out) {   // around T: about the world's up, then up or down
    double Y[3] = { 0, 1, 0 }, right[3] = { m[0], m[1], m[2] }; float a[16], b[16], q[16], back[16];
    turn_about(Y, yaw, a); turn_about(right, -pitch, b); multiply(a, b, q); for (int i = 0; i < 16; i++) back[i] = i == 15;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) back[i * 4 + j] = q[j * 4 + i];
    for (int j = 0; j < 3; j++) { double s = 0; for (int k = 0; k < 3; k++) s += T[k] * back[k * 4 + j]; back[12 + j] = (float)(T[j] - s); }
    multiply(m, back, out);
}
static double height_over(const float* cam, const double car[3], const double up[3]) { return (cam[12] - car[0]) * up[0] + (cam[13] - car[1]) * up[1] + (cam[14] - car[2]) * up[2]; }

// The right stick of a pad, -1 to 1 past a dead zone, up is positive. An Xbox controller has it on Rx and Ry, a PlayStation's on Z and Rz
static struct { void* dev; bool z; double lo[2], hi[2]; } g_stick[ALL_MAX];
static void right_stick(unsigned char* d, double* sx, double* sy, double* raw) {
    IDirectInputDevice8A* pad = pad_driver(d); if (!pad) return;
    int k = 0; while (k < ALL_MAX - 1 && g_stick[k].dev && g_stick[k].dev != pad) k++;
    auto& s = g_stick[k];
    if (s.dev != pad) {
        s.dev = pad; DIDEVICEINSTANCEA i; i.dwSize = sizeof i; bool known = pad->GetDeviceInfo(&i) >= 0;
        auto range = [&](int a, DWORD at) { DIPROPRANGE r; r.diph.dwSize = sizeof r; r.diph.dwHeaderSize = sizeof r.diph; r.diph.dwHow = DIPH_BYOFFSET; r.diph.dwObj = at; bool ok = pad->GetProperty(DIPROP_RANGE, &r.diph) >= 0 && r.lMax > r.lMin; s.lo[a] = ok ? r.lMin : 0; s.hi[a] = ok ? r.lMax : 0; return ok; };
        s.z = known && LOWORD(i.guidProduct.Data1) == 0x054c; if (!s.z && (!range(0, DIJOFS_RX) || !range(1, DIJOFS_RY))) s.z = true;
        if (s.z) { range(0, DIJOFS_Z); range(1, DIJOFS_RZ); }
        logln("right stick of %s: %s, %g to %g, %g to %g", known ? i.tszProductName : "a controller", s.z ? "z, rz" : "rx, ry", s.lo[0], s.hi[0], s.lo[1], s.hi[1]);
    }
    DIJOYSTATE2 j; if (pad->GetDeviceState(sizeof j, &j) < 0) return;
    const double DEAD = 0.244; double at[2] = { (double)(s.z ? j.lZ : j.lRx), (double)(s.z ? j.lRz : j.lRy) }, *to[2] = { sx, sy };
    for (int a = 0; a < 2; a++) if (s.hi[a] > s.lo[a]) { double v = 2 * (at[a] - s.lo[a]) / (s.hi[a] - s.lo[a]) - 1; if (a) v = -v; raw[a] = v; *to[a] = v > DEAD ? (v - DEAD) / (1 - DEAD) : v < -DEAD ? (v + DEAD) / (1 - DEAD) : 0; }
}
static void mouse_moved(double* dx, double* dy) {
    HWND w = GetForegroundWindow(); DWORD pid = 0; if (w) GetWindowThreadProcessId(w, &pid);
    RECT r; POINT p; if (pid != GetCurrentProcessId() || !GetWindowRect(w, &r) || !GetCursorPos(&p)) { g_mouseIn = false; return; }
    int cx = (r.left + r.right) / 2, cy = (r.top + r.bottom) / 2; if (g_mouseIn) { *dx = p.x - cx; *dy = p.y - cy; }
    SetCursorPos(cx, cy); g_mouseIn = true;
}
static double half_turn(double a) { while (a > 180) a -= 360; while (a < -180) a += 360; return a; }
static double between(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
static void look_input(Look& l, unsigned char* d, double dt) {
    double sx = 0, sy = 0, raw[2] = { 0, 0 }, dx = 0, dy = 0; if (is_pad(d)) right_stick(d, &sx, &sy, raw); else if (d == device(0)) mouse_moved(&dx, &dy);
    const double FULL = 0.85, f = 1 - exp(-7.0 * dt), W = 3.5;
    if (g_page[0].value == CAM_RACE) { race_stick(l.race, raw[0], raw[1]); l.yaw = l.pitch = l.spin = sx = sy = 0; } else l.race = RaceStick();
    l.yaw += (sx * 60 - l.yaw) * f; l.pitch += (-sy * 32 - l.pitch) * f; l.pitch = between(l.pitch, PITCH_LO, PITCH_HI);
    if (fabs(sx) > FULL) l.spin += (sx > 0 ? 1 : -1) * (fabs(sx) - FULL) / (1 - FULL) * 110 * dt; else l.spin -= l.spin * f;
    l.spin = half_turn(l.spin);
    if (dx || dy) { l.myaw += dx * 0.15; l.mpitch += dy * 0.15; l.mvyaw = l.mvpitch = l.idle = 0; }
    else if ((l.idle += dt) > 1.5) { l.mvyaw += (-W * W * l.myaw - 2 * W * l.mvyaw) * dt; l.mvpitch += (-W * W * l.mpitch - 2 * W * l.mvpitch) * dt; l.myaw += l.mvyaw * dt; l.mpitch += l.mvpitch * dt; }
    l.myaw = half_turn(l.myaw); double p = between(l.mpitch, PITCH_LO - l.pitch, PITCH_HI - l.pitch); if (p != l.mpitch) { l.mpitch = p; l.mvpitch = 0; }
}
static void look_ahead(Look& l) { l.race = RaceStick(); l.yaw = l.pitch = l.spin = l.myaw = l.mpitch = l.mvyaw = l.mvpitch = l.idle = 0; l.hide = 0; l.steady = false; }

// The car's place and its up axis, kept in the camera's own axes and followed with a short lag: seen from the side,
// every jerk of the point the camera turns around would move the picture
static void steady_car(Look& l, const float* m, double car[3], double up[3], double dt) {
    double q[3], jump = 0, n = 0;
    for (int k = 0; k < 3; k++) { q[k] = 0; for (int j = 0; j < 3; j++) q[k] += (car[j] - m[12 + j]) * m[k * 4 + j]; if (l.steady && fabs(q[k] - l.at[k]) > jump) jump = fabs(q[k] - l.at[k]); }
    double a = !l.steady || jump > 1.5 ? 1 : 1 - exp(-dt / 0.10);
    for (int k = 0; k < 3; k++) { if (!l.steady) { l.at[k] = q[k]; l.up[k] = up[k]; } l.at[k] += (q[k] - l.at[k]) * a; l.up[k] += (up[k] - l.up[k]) * a; n += l.up[k] * l.up[k]; }
    n = sqrt(n); l.steady = n > 0.1; if (!l.steady) return;
    for (int j = 0; j < 3; j++) { double p = m[12 + j]; for (int k = 0; k < 3; k++) p += l.at[k] * m[k * 4 + j]; car[j] = p; up[j] = l.up[j] / n; }
}
static bool turned_camera(Look& l, unsigned char* player, const float* m, float* out) {
    unsigned char* body = can_read(player + PLAYER_CAR, 4) ? *(unsigned char**)(player + PLAYER_CAR) : NULL;
    if (!body || !can_read(body + CAR_MATRIX, 64)) { look_ahead(l); return false; }
    const float* M = (const float*)(body + CAR_MATRIX); double car[3] = { M[12], M[13], M[14] }, up[3] = { 0, 1, 0 };
    double dist = sqrt(pow(m[12] - car[0], 2) + pow(m[13] - car[1], 2) + pow(m[14] - car[2], 2));
    if (!(dist > CHASE_MIN && dist < CHASE_MAX)) { look_ahead(l); return false; }
    double n = sqrt((double)M[4] * M[4] + (double)M[5] * M[5] + (double)M[6] * M[6]); if (n > 0.9 && n < 1.1 && M[5] / n >= 0.5) for (int j = 0; j < 3; j++) up[j] = M[4 + j] / n;
    LARGE_INTEGER now; QueryPerformanceCounter(&now); double dt = (now.QuadPart - l.last) * g_tick; l.last = now.QuadPart; if (dt <= 0 || dt > 0.1) dt = 0.016;
    steady_car(l, m, car, up, dt); l.hide = 1;
    if (*(int*)va(VA_PAUSE_OPEN)) g_mouseIn = false; else look_input(l, *(unsigned char**)(player + PLAYER_DEVICE), dt);
    double yaw = half_turn((l.held ? 180 : 0) + l.yaw + l.spin + l.myaw), pitch = between(l.pitch + l.mpitch, PITCH_LO, PITCH_HI);
    if (l.race.on) { yaw = l.race.yaw; pitch = 0; }              // the stick alone says where: no look-back or mouse on top
    if (fabs(yaw) + fabs(pitch) < 0.05) return false;
    double T[3] = { car[0], car[1] + 1.0, car[2] }; orbit(m, T, yaw, pitch, out);
    double own = height_over(m, car, up), least = (own < FLOOR_CAP ? own : FLOOR_CAP) - FLOOR_DROP;             // not into the road
    if (height_over(out, car, up) < least) {
        double lo = pitch, hi = PITCH_HI; for (int i = 0; i < 14; i++) { double mid = (lo + hi) / 2; orbit(m, T, yaw, mid, out); if (height_over(out, car, up) < least) lo = mid; else hi = mid; }
        orbit(m, T, yaw, hi, out);
    }
    return true;
}
// Runs after every update of scene nodes. A camera the game has just placed anew is turned before anything is drawn from it
static bool g_blind;
static const unsigned char* race_now() { const unsigned char* game = *(unsigned char**)va(VA_GAME); const unsigned char* host = game ? *(unsigned char* const*)(game + GAME_HOST) : NULL; return host && host == g_looking.host ? host : NULL; }
extern "C" void __cdecl look_around() {
    if (g_blind || !g_looking.on || GetTickCount() - g_looking.drawn > 500) return;                              // no race on the screen
    const unsigned char* host = race_now(); if (!host || *(unsigned char**)va(VA_CAMERAS) != g_looking.cameras) return;
    unsigned char** view = *(unsigned char** const*)(g_looking.cameras + 4); if (!view) return;
    for (int i = 0; i < *(const int*)(host + HOST_VIEWS) && i < PLAYERS; i++) {
        Look& l = g_look[i]; unsigned char *cam = view[i] ? *(unsigned char**)(view[i] + VIEW_NOW) : NULL, *player = *(unsigned char* const*)(host + HOST_VIEW + i * VIEW_SIZE + VIEW_PLAYER);
        if (!cam || !player || cam != *(unsigned char**)(view[i] + VIEW_CAMERA)) { look_ahead(l); l.turned = false; continue; }   // not the view behind or in the car
        unsigned* node = (unsigned*)(cam + CAMERA_NODE); if (!can_read(node, NODE_WORLD + 64) || node[0] != VT_CAMERA || node[1] != 3) continue;
        float* W = (float*)((unsigned char*)node + NODE_WORLD), out[16]; if (l.turned && !memcmp(W, l.out, sizeof l.out)) continue;
        l.turned = turned_camera(l, player, W, out); if (l.turned) { memcpy(l.out, out, sizeof out); memcpy(W, out, sizeof out); }
    }
}
extern "C" int __cdecl look_back(unsigned char* player, int held) {                                              // what the game shall think of the look-back button
    if (const unsigned char* host = race_now()) for (int i = 0; i < *(const int*)(host + HOST_VIEWS) && i < PLAYERS; i++) if (*(unsigned char* const*)(host + HOST_VIEW + i * VIEW_SIZE + VIEW_PLAYER) == player) { g_look[i].held = held; return g_look[i].hide ? 0 : held; }
    return held;
}
extern "C" { void* g_nodeOn = (void*)(VA_NODE_UPDATE + 6); void* g_backOn = (void*)(VA_LOOKBACK + 8); void node_update(); void node_first(); void back_input(); }
asm(".globl _node_update\n_node_update:\n  pushl 4(%esp)\n  call _node_first\n  pushfl\n  pushal\n  call _look_around\n  popal\n  popfl\n  ret $4\n"
    ".globl _node_first\n_node_first:\n  subl $0x204, %esp\n  jmp *_g_nodeOn\n"
    ".globl _back_input\n_back_input:\n  pushl %eax\n  pushl %ebp\n  call _look_back\n  addl $8, %esp\n  testl %eax, %eax\n  movl 0x3bc(%ebp), %eax\n  jmp *_g_backOn\n");

static bool jumps_to(const unsigned char* p, unsigned char a, unsigned char b) { const unsigned char* to = p + 5 + *(const int32_t*)(p + 1); return *p == 0xE9 && can_read(to, 2) && to[0] == a && to[1] == b; }
static void look_take() {                                        // a split-screen race is being created
    g_looking.host = NULL; if (g_looking.on || g_blind) return;
    unsigned char *node = va(VA_NODE_UPDATE), *back = va(VA_LOOKBACK), *slot = va(VA_SETVIEW_SLOT); const unsigned char* drawer = *(unsigned char**)slot;
    // as the game has them, or as fo2_freelook.asi leaves them
    bool plain = !memcmp(node, NODE_OP, 6), alone = !memcmp(back, LOOKBACK_OP, 8);
    if ((!plain && !jumps_to(node, 0xFF, 0x74)) || (!alone && !jumps_to(back, 0x3B, 0x2D) && !jumps_to(back, 0x50, 0x55))) { g_blind = true; logln("no free look: another plugin is at the camera"); return; }
    bool theirs = drawer != va(VA_SETVIEW) && can_read(drawer, 6) && !memcmp(drawer, "\x9C\x60\xFF\x74\x24\x08", 6); void* own = va(VA_SETVIEW);
    memcpy(g_looking.was[0], node, 6); memcpy(g_looking.was[1], back, 8); memcpy(g_looking.was[2], slot, 4);
    unsigned char a[6] = { 0xE9, 0, 0, 0, 0, 0x90 }, b[8] = { 0xE9, 0, 0, 0, 0, 0x90, 0x90, 0x90 };
    *(int32_t*)(a + 1) = (int32_t)((unsigned char*)node_update - node - 5); *(int32_t*)(b + 1) = (int32_t)((unsigned char*)back_input - back - 5);
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); g_tick = 1.0 / f.QuadPart; memset(g_look, 0, sizeof g_look); memset(g_stick, 0, sizeof g_stick); g_mouseIn = false;
    if (!put(VA_NODE_UPDATE, g_looking.was[0], a, 6)) { g_blind = true; logln("no free look: could not change the game's code"); return; }
    put(VA_LOOKBACK, g_looking.was[1], b, 8); if (theirs) put(VA_SETVIEW_SLOT, g_looking.was[2], (unsigned char*)&own, 4);
    g_looking.on = true; logln("free look for every player%s", plain ? "" : ", fo2_freelook.asi pauses");
}
static void look_on(const unsigned char* host) {                 // it is on the screen
    look_take(); g_looking.drawn = GetTickCount(); g_looking.host = host; g_looking.cameras = *(unsigned char**)va(VA_CAMERAS);
}
static void look_off() {                                         // back in the menu
    if (!g_looking.on) return;
    g_looking.on = false; g_looking.host = NULL; unsigned char now[8];
    memcpy(now, va(VA_NODE_UPDATE), 6); put(VA_NODE_UPDATE, now, g_looking.was[0], 6); memcpy(now, va(VA_LOOKBACK), 8); put(VA_LOOKBACK, now, g_looking.was[1], 8);
    memcpy(now, va(VA_SETVIEW_SLOT), 4); put(VA_SETVIEW_SLOT, now, g_looking.was[2], 4);
}
