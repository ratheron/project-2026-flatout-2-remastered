// Free-look camera for FlatOut 2 (plugin for the Steam version)
//
// GTA-style, chase views only: the right stick or the mouse turns the camera around the
// car; let go and it springs back. Holding the game's Reverse Camera button (R3 / Page
// Down) turns the resting view 180 deg, to face the car from the front, and the stick
// still looks around from there.
//
// Or the "race" way (racecam.h): you look where the stick points, and ahead again when it is let
// go. Which of the two: Options > Project 2026 in the game, or project2026.txt (settings.h). The mouse is the same in both.
//
// It edits this process's own memory at startup and ships no game code. It only patches
// the exact build it was made for (the Steam FlatOut2.exe, ImageBase 0x400000, md5
// 1f8cae2b47276ca134750ba438aa35ca); on any other bytes it does nothing.
//
// The game camera is a scene node; each frame the engine rebuilds its world matrix
// (row-vector rows: right, up, forward, position) in the node update 0x54d0b0.
// We orbit that matrix in place right after the update, so visibility, culling,
// LOD, every render pass and the renderer's SetView all work from the turned
// camera. (Earlier attempts changed only what reached the renderer -- the view at
// 0x8e5f00, then SetView's argument -- and the game still decided what to draw
// from the unturned camera node, so parts of the scene were missing.)
// SetView (0x5a6f50, vtable slot 0x67d60c) is still hooked, read-only, to find
// the scene camera node and to skip nothing else.
//
// Writing "yaw pitch" (degrees) into fo2_freecam_test.txt next to the DLL forces
// a fixed angle, for checking the orbit in-game without input.

#include <windows.h>
#include <stdio.h>
#include <stdarg.h>
#include <math.h>
#include "racecam.h"
#include "update.h"
#include "settings.h"

static const unsigned BASE = 0x400000;

enum { CAM_FREE, CAM_RACE };
static p26::Row g_rows[] = { { "camera", "right stick: free = turns the camera, race = you look where the stick points, at once", 10, 12, 2, CAM_FREE, { "free", "race" },
    { { "CAMERA MODE", "KAMERA", "CAM\xc9RA", "TELECAMERA", "C\xc1MARA" } },
    { { { "FREE", "FREI", "LIBRE", "LIBERA", "LIBRE" } }, { { "RACE", "RENNEN", "COURSE", "GARA", "CARRERA" } } },
    { { { "The right stick turns the camera around the car. Let go and it glides back. Takes effect at once.", "Der rechte Stick dreht die Kamera um den Wagen, auch in der H\xf6he. Losgelassen gleitet sie zur\xfc" "ck. Gilt sofort.", "Le stick droit fait tourner la cam\xe9ra autour de la voiture, en hauteur aussi. Rel\xe2" "ch\xe9, elle revient en douceur. Effet imm\xe9" "diat.", "La levetta destra gira la telecamera attorno all'auto, anche in altezza. Al rilascio torna indietro dolcemente. Vale subito.", "El stick derecho gira la c\xe1mara alrededor del coche, tambi\xe9n en altura. Al soltarlo vuelve con suavidad. Se aplica al momento." } },
      { { "You look where the right stick points. Let go and you look ahead again. Takes effect at once.", "Du schaust dorthin, wohin der rechte Stick zeigt. Losgelassen schaust du wieder nach vorn. Gilt sofort.", "Vous regardez l\xe0 o\xf9 pointe le stick droit. Rel\xe2" "ch\xe9, vous regardez de nouveau devant. Effet imm\xe9" "diat.", "Guardi dove punta la levetta destra. Al rilascio guardi di nuovo avanti. Vale subito.", "Miras hacia donde apunta el stick derecho. Al soltarlo miras de nuevo adelante. Se aplica al momento." } } } } };
static int cam_mode() { return g_rows[0].value; }

static const char ITEM[] = "3862394243";       // Workshop item that brings this plugin (update.h)
static char g_dir[MAX_PATH];                 // folder of the log and the settings: the game's, also when the Workshop's copy runs

static void logln(const char* fmt, ...) {
    char path[MAX_PATH + 32]; snprintf(path, sizeof path, "%sfo2_freelook.log", g_dir);
    static bool started = false;                 // one log per game start
    FILE* f = fopen(path, started ? "a" : "w"); started = true;
    if (!f) return;
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f); fclose(f);
}

// Not VirtualQuery: to report the size of the memory block it walks through all of it, over 1 ms in a heap block of 64 MB.
static bool readable(const void* p) { return p && !IsBadReadPtr(p, 4); }


static const unsigned VA_SETVIEW      = 0x5a6f50;  // renderer SetView(const float* camWorld)
static const unsigned VA_SETVIEW_SLOT = 0x67d60c;  // its renderer-vtable entry (.rdata)
static const unsigned VA_CARPOS       = 0x8DAA98;  // player car world position
// Local (human) player table: 4 slots of 0x1c bytes, filled by 0x46b670 for player
// type 1; count at 0x6b21d8. Player+0x33c -> car; car+0x1b0 = car world matrix
// (row-vector rows: right, up, forward, position), as read by 0x472235.
static const unsigned VA_LOCALPLAYERS = 0x6b21f8, VA_LOCALCOUNT = 0x6b21d8;
static const unsigned OFF_PLAYER_CAR  = 0x33c,    OFF_CAR_MATRIX = 0x1b0;
static const unsigned VA_GAME = 0x8e8410, OFF_GAME_MODE = 0x464; static const int MODE_SPLIT = 10;
// 0x5a6f50: 83 EC 10 53 8B 5C 24 18  (sub esp,0x10; push ebx; mov ebx,[esp+0x18])
static const unsigned char SIG_SV[] = { 0x83,0xEC,0x10, 0x53, 0x8B,0x5C,0x24,0x18 };
// Chase cameras sit 4-8 m from the car's origin; cockpit, bonnet and bumper
// cameras within ~2 m. Free-look only acts in between these bounds.
static const double CHASE_MIN = 3.0, CHASE_MAX = 30.0;
// Pitch limits (deg): positive lifts the camera to look down over the car.
static const float PITCH_LO = -8.0f, PITCH_HI = 65.0f;
// Road floor: measured along the car's up axis from the car's origin, the orbited
// camera stays at least as high as the game's own chase camera (capped at
// FLOOR_CAP) minus FLOOR_DROP. Holds on slopes and banked roads: swinging the
// camera to the uphill side lifts it instead of sinking it into the road.
static const double FLOOR_CAP = 1.6, FLOOR_DROP = 0.5;
// Return address of the SetView call in the car shadow-map pass (0x4c3d61..: set
// render target, clear to white, 1-px inset viewport, SetView(light camera)).
// It runs per car with a camera ~10 m up the sun direction; it must never be
// orbited (the shadows would turn with the view) and must not count as a chase
// camera (it is set in cockpit view too).
static const unsigned RET_SHADOW_PASS = 0x4c3dbf;
// Scene-node transform update: node+0x40 local, +0x80 world (= local x parent's
// world), +0xc0 parent, +0xc4 first child, +0xc8 next sibling. The camera is such
// a node (vtable 0x67b020, node type 3 at +4); the camera-apply routine 0x5a3210
// gets it as its 2nd arg and calls SetView from 0x5a33d9.
static const unsigned VA_NODE_UPDATE  = 0x54d0b0;
static const unsigned char SIG_NU[]   = { 0x81,0xEC,0x04,0x02,0x00,0x00, 0x53, 0x55 };  // sub esp,0x204; push ebx; push ebp
static const unsigned RET_SCENE_CAM   = 0x5a33d9;
static const unsigned VT_CAMERA       = 0x67b020;
static const unsigned OFF_NODE_WORLD  = 0x80;

// Reverse Camera (logical action 7; R3 / Page Down by default). The player input
// update reads it through the controller's vtable (+0x3c) and stores held/changed
// at player+0x3bc/+0x3c0:
//   0x46d45f: push 7; mov ecx,esi; mov [ebp+0x660],edi; call [eax+0x3c]
//   0x46d46c: test eax,eax; mov eax,[ebp+0x3bc]; je 0x46d48f
// A jump at 0x46d46c records the input for the local player and, while free-look
// owns the chase camera, reports it as released, so R3 turns our view to the front
// instead of starting the game's own reverse camera (which swings over the roof to
// a high spot 1.7 m ahead). Cockpit views keep the game's reverse camera.
static const unsigned VA_REVCAM_INPUT = 0x46d46c;
static const unsigned char SIG_RC[]   = { 0x6A,0x07, 0x8B,0xCE, 0x89,0xBD,0x60,0x06,0x00,0x00, 0xFF,0x50,0x3C,
                                          0x85,0xC0, 0x8B,0x85,0xBC,0x03,0x00,0x00, 0x74,0x19 };
static volatile LONG g_revHeld = 0;    // written by the stub: the game's Reverse Camera input
static volatile LONG g_revBlock = 0;   // read by the stub: hide it from the game

static float g_yaw = 0, g_pitch = 0, g_spin = 0;              // stick: offset, edge spin
static float g_myaw = 0, g_mpitch = 0, g_mvyaw = 0, g_mvpitch = 0, g_mIdle = 0;   // mouse
static RaceStick g_race;                                      // stick in race mode
static bool  g_lookBack = false;
static bool  g_mouseEngaged = false;
static LARGE_INTEGER g_qpcLast, g_qpcFreq;
typedef DWORD (WINAPI *XInputGetState_t)(DWORD, void*);
static XInputGetState_t g_xinput;
struct XGamepad { WORD wButtons; BYTE bLT, bRT; SHORT LX, LY, RX, RY; };
struct XState   { DWORD packet; XGamepad pad; };

static void mat_mul(const float* a, const float* b, float* c) {
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
        double s = 0; for (int k = 0; k < 4; k++) s += (double)a[i*4+k] * b[k*4+j];
        c[i*4+j] = (float)s;
    }
}
// rotation by deg about world axis ax, row-vector row-major (p' = p*R)
static void axis_rot(const double ax[3], double deg, float* m) {
    double n = sqrt(ax[0]*ax[0] + ax[1]*ax[1] + ax[2]*ax[2]);
    for (int i = 0; i < 16; i++) m[i] = 0;
    m[0] = m[5] = m[10] = m[15] = 1;
    if (n < 1e-6) return;
    double x = ax[0]/n, y = ax[1]/n, z = ax[2]/n;
    double r = deg * 3.14159265358979 / 180.0, c = cos(r), s = sin(r), t = 1 - c;
    m[0]=(float)(t*x*x+c);   m[1]=(float)(t*x*y+s*z); m[2]=(float)(t*x*z-s*y);
    m[4]=(float)(t*x*y-s*z); m[5]=(float)(t*y*y+c);   m[6]=(float)(t*y*z+s*x);
    m[8]=(float)(t*x*z+s*y); m[9]=(float)(t*y*z-s*x); m[10]=(float)(t*z*z+c);
}

// Fixed test angle from fo2_freecam_test.txt, polled at most ~5x/second.
// DIAG: an optional third number 1 selects the old method (orbit only SetView's
// argument) for A/B screenshots against the node orbit, same frame, same angle.
// DIAG: four more numbers "zoom right up forward" put the camera zoom metres in front of
// the point (right, up, forward) of the car (car axes, metres from its origin) for
// close-ups of the driver: "150 10 0 1.2 -0.35 0.6 0.1".
// DIAG: an eighth value, the address of a car object in hex, looks at that car instead of the
// player's, with yaw and pitch counted from that car's own axes (0 = from behind, 90 = from its
// left, 180 = from the front), so the view stays put while the car drives.
// DIAG: a ninth value (hex) is where in that object the frame is, instead of the car's own
// matrix: 2c60 is the head of the driver (bone 6 of the eleven skinning matrices at car+0x2ae0,
// each 0x40 long; the point is then in the driver model's metres, "0 0.6 0.07" = between the
// eyes), which also follows the driver when it has been thrown out of the car. A tenth value 1
// counts yaw and pitch from the world's axes instead of the frame's.
static int g_testMode = 0;
static float g_testZoom = 0, g_testAt[3] = {0, 0, 0};
static unsigned g_testCar = 0, g_testOff = 0x1b0;
static int g_testWorld = 0;
static bool g_testFile = false;                // only a file that is there when the game starts is read at all
static bool read_test_angles(float* yaw, float* pitch) {
    if (!g_testFile) return false;
    static LARGE_INTEGER last = {0};
    static bool present = false; static float ty = 0, tp = 0;
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    double dt = (double)(now.QuadPart - last.QuadPart) / g_qpcFreq.QuadPart;
    if (last.QuadPart == 0 || dt > 0.05) {
        last = now;
        char path[MAX_PATH + 32]; snprintf(path, sizeof path, "%sfo2_freecam_test.txt", g_dir);
        FILE* f = fopen(path, "r");
        present = false; g_testMode = 0; g_testZoom = 0; g_testCar = 0; g_testOff = 0x1b0; g_testWorld = 0;
        if (f) { int md = 0, w = 0; float z = 0, a[3] = {0, 0, 0}; unsigned c = 0, o = 0;
                 int n = fscanf(f, "%f %f %d %f %f %f %f %x %x %d", &ty, &tp, &md, &z, &a[0], &a[1], &a[2], &c, &o, &w);
                 if (n >= 1) present = true; if (n >= 3) g_testMode = md;
                 if (n >= 7) { g_testZoom = z; g_testAt[0] = a[0]; g_testAt[1] = a[1]; g_testAt[2] = a[2]; }
                 if (n >= 8) g_testCar = c;
                 if (n >= 9) g_testOff = o;
                 if (n >= 10) g_testWorld = w;
                 fclose(f); }
    }
    if (present) { *yaw = ty; *pitch = tp; }
    return present;
}

// The right stick sets a camera OFFSET that is held while the stick is held and
// springs back to default when released. Near full stick a slow angular velocity
// takes over so you can keep turning all the way around the car (GTA-style). The
// mouse (no button) turns the camera freely and eases it back after a pause.
// Only ever acts while our own game window has focus.
#ifdef FO2_TEST
static double g_testRaw[2];
// Test build only: "x y" (-1 to 1, up is positive) in fo2_stick_test.txt next to the DLL stands in for the right stick
static DWORD WINAPI test_stick(DWORD, void* p) {
    static double x, y; static DWORD at; DWORD now = GetTickCount(); XState* st = (XState*)p; memset(st, 0, sizeof *st);
    if (now - at > 30) { at = now; char path[MAX_PATH + 32]; snprintf(path, sizeof path, "%sfo2_stick_test.txt", g_dir);
        FILE* f = fopen(path, "r"); if (f) { double a, b; if (fscanf(f, "%lf %lf", &a, &b) == 2) { x = a; y = b; } fclose(f); } else x = y = 0; }
    st->pad.RX = (SHORT)(x * 32767); st->pad.RY = (SHORT)(y * 32767); return 0;
}
#endif
static void sample_input() {
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    double dt = (double)(now.QuadPart - g_qpcLast.QuadPart) / g_qpcFreq.QuadPart;
    g_qpcLast = now;
    if (dt <= 0 || dt > 0.1) dt = 0.016;

    // --- right stick: deflection -> normalised offset (-1..1) past a deadzone ---
    // This runs for every node update, over 30 times per picture. Windows is asked for the stick and the
    // mouse at most every 2 ms, and every 2 s for a pad that is not there; in between the stick is where
    // it was and the mouse has not moved.
    static double sx = 0, sy = 0, rawx = 0, rawy = 0; static bool pad = true; static LARGE_INTEGER padAsked = {0}, mouseAsked = {0};
    if (g_xinput && (!padAsked.QuadPart || (double)(now.QuadPart - padAsked.QuadPart) / g_qpcFreq.QuadPart > (pad ? 0.002 : 2.0))) {
        padAsked = now; sx = sy = rawx = rawy = 0;
        XState st;
        if ((pad = g_xinput(0, &st) == 0)) {
            const double DZ = 8000.0, FS = 32767.0;
            double rx = st.pad.RX, ry = st.pad.RY;
            rawx = rx / FS; rawy = ry / FS;
#ifdef FO2_TEST
            g_testRaw[0] = rawx; g_testRaw[1] = rawy;
#endif
            if      (rx >  DZ) sx = (rx - DZ) / (FS - DZ);
            else if (rx < -DZ) sx = (rx + DZ) / (FS - DZ);
            if      (ry >  DZ) sy = (ry - DZ) / (FS - DZ);
            else if (ry < -DZ) sy = (ry + DZ) / (FS - DZ);
        }
    }

    // --- mouse: no button; recentre each frame while focused to read a delta ---
    double mdx = 0, mdy = 0;
    bool ask = !mouseAsked.QuadPart || (double)(now.QuadPart - mouseAsked.QuadPart) / g_qpcFreq.QuadPart > 0.002;
    if (ask) mouseAsked = now;
    HWND fg = ask ? GetForegroundWindow() : 0; DWORD fpid = 0;
    if (fg) GetWindowThreadProcessId(fg, &fpid);
    if (!ask) {
    } else if (fg && fpid == GetCurrentProcessId()) {
        RECT wr;
        if (GetWindowRect(fg, &wr)) {
            int cx = (wr.left + wr.right) / 2, cy = (wr.top + wr.bottom) / 2;
            POINT pt;
            if (GetCursorPos(&pt)) {
                if (g_mouseEngaged) { mdx = pt.x - cx; mdy = pt.y - cy; }
                SetCursorPos(cx, cy);
                g_mouseEngaged = true;
            }
        }
    } else {
        g_mouseEngaged = false;
    }

    // --- fold both into held yaw/pitch offsets ---
    const double YAW_MAX = 60.0, PITCH_MAX = 32.0;   // proportional offset at full stick (deg)
    const double VTH = 0.85, YAW_RATE = 110.0;       // edge spin near full stick (deg/s)
    const double FOLLOW = 7.0, MOUSE_SENS = 0.15;    // spring rate (1/s), deg per pixel
    double f = 1.0 - exp(-FOLLOW * dt);

    static int mode = CAM_FREE;
    if (mode != cam_mode()) { mode = cam_mode(); g_yaw = g_pitch = g_spin = 0; g_race = RaceStick(); logln("freelook: %s mode", mode == CAM_RACE ? "race" : "free"); }
    if (mode == CAM_RACE) { race_stick(g_race, rawx, rawy); sx = sy = 0; }     // no springs: g_yaw, g_pitch and g_spin stay 0

    double yt = sx * YAW_MAX;                         // spring toward the stick's offset
    g_yaw += (float)((yt - g_yaw) * f);
    // Edge spin builds up in its own term, which the spring leaves alone while the
    // stick stays near full, so holding it keeps the camera going all the way round
    // (in one sum with the offset it stalled where spin and spring balanced, ~76 deg).
    // Once the stick comes back in, it springs home the short way.
    double ax = fabs(sx);
    if (ax > VTH) g_spin += (float)((sx > 0 ? 1.0 : -1.0) * ((ax - VTH) / (1.0 - VTH)) * YAW_RATE * dt);
    else          g_spin += (float)((0.0 - g_spin) * f);
    if (g_spin > 180) g_spin -= 360; if (g_spin < -180) g_spin += 360;

    double pt2 = -sy * PITCH_MAX;                     // stick down -> lift camera over the car
    g_pitch += (float)((pt2 - g_pitch) * f);

    if (g_yaw > 180) g_yaw -= 360; if (g_yaw < -180) g_yaw += 360;
    if (g_pitch > PITCH_HI) g_pitch = PITCH_HI; if (g_pitch < PITCH_LO) g_pitch = PITCH_LO;

    // Mouse: its own offset, which stays where you leave it, so you can turn freely
    // (mouse down -> look down over the car). Once the mouse has been still for
    // MOUSE_HOLD seconds it eases back behind the car on a critically damped spring:
    // it starts gently, never overshoots and goes the short way round (GTA-style).
    const double MOUSE_HOLD = 1.5, RETURN_W = 3.5;    // idle time (s); spring rate (1/s): ~1 s back
    if (mdx != 0 || mdy != 0) {
        g_myaw += (float)(mdx * MOUSE_SENS); g_mpitch += (float)(mdy * MOUSE_SENS);
        g_mvyaw = g_mvpitch = 0; g_mIdle = 0;
    } else if ((g_mIdle += (float)dt) > MOUSE_HOLD) {
        g_mvyaw   += (float)((-RETURN_W * RETURN_W * g_myaw   - 2 * RETURN_W * g_mvyaw)   * dt);
        g_mvpitch += (float)((-RETURN_W * RETURN_W * g_mpitch - 2 * RETURN_W * g_mvpitch) * dt);
        g_myaw += (float)(g_mvyaw * dt); g_mpitch += (float)(g_mvpitch * dt);
    }
    if (g_myaw > 180) g_myaw -= 360; if (g_myaw < -180) g_myaw += 360;
    float plo = PITCH_LO - g_pitch, phi = PITCH_HI - g_pitch;   // no wind-up past the limits
    if (g_mpitch < plo) { g_mpitch = plo; g_mvpitch = 0; }
    if (g_mpitch > phi) { g_mpitch = phi; g_mvpitch = 0; }
}

static void reset_offsets() {
    g_yaw = g_pitch = g_spin = 0;
    g_myaw = g_mpitch = g_mvyaw = g_mvpitch = g_mIdle = 0;
    g_race = RaceStick();
    g_mouseEngaged = false;
}

// World matrix of the local player's car (rows right, up, forward, position), 0 if it can't be
// read. Unlike the position global VA_CARPOS it is already this frame's when the camera is
// updated; the global is only written later and is a frame old there (0.4-0.8 m at speed).
static const float* local_car_matrix(const float* carpos) {
    const unsigned* cnt = (const unsigned*)VA_LOCALCOUNT;
    const unsigned* slot = (const unsigned*)VA_LOCALPLAYERS;
    if (!readable(cnt) || *cnt == 0 || *cnt > 4 || !readable(slot)) return 0;
    const unsigned char* player = (const unsigned char*)*slot;
    if (!player || !readable(player + OFF_PLAYER_CAR)) return 0;
    const unsigned char* carobj = *(const unsigned char* const*)(player + OFF_PLAYER_CAR);
    if (!carobj || !readable(carobj + OFF_CAR_MATRIX) || !readable(carobj + OFF_CAR_MATRIX + 63)) return 0;
    const float* M = (const float*)(carobj + OFF_CAR_MATRIX);
    double dx = M[12] - carpos[0], dy = M[13] - carpos[1], dz = M[14] - carpos[2];
    return dx*dx + dy*dy + dz*dz < 25.0 ? M : 0;             // else not the car we think it is
}

// Up axis of that car; world up when it can't be read or the car is on its side or roof.
static void car_up(const float* M, double up[3]) {
    up[0] = 0; up[1] = 1; up[2] = 0;
    if (!M) return;
    double n = sqrt((double)M[4]*M[4] + (double)M[5]*M[5] + (double)M[6]*M[6]);
    if (n < 0.9 || n > 1.1 || M[5] / n < 0.5) return;        // degenerate, or tipped past 60 deg
    up[0] = M[4] / n; up[1] = M[5] / n; up[2] = M[6] / n;
}

// Steadies what the orbit hangs on. The turned camera is only as smooth as the point it turns
// around: seen from the side or the front, every jerk of the pivot against the game's camera moves
// the picture. So the car's place is kept in the camera's own axes, where it hardly changes while
// driving, and follows with a short lag there; the same for the car's up axis (road floor), which
// shakes with the suspension. A jump (camera cut, car reset) is taken over at once.
static const double STEADY_TAU = 0.10, STEADY_JUMP = 1.5;   // s, m
static bool   g_steady = false;
static double g_sq[3], g_sup[3];
static void steady(const float* m, float car[3], double up[3]) {
    static LARGE_INTEGER last;
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    double dt = (double)(now.QuadPart - last.QuadPart) / g_qpcFreq.QuadPart; last = now;
    double q[3], jump = 0;
    for (int k = 0; k < 3; k++) {
        q[k] = 0; for (int j = 0; j < 3; j++) q[k] += ((double)car[j] - m[12 + j]) * m[k*4 + j];
        if (g_steady && fabs(q[k] - g_sq[k]) > jump) jump = fabs(q[k] - g_sq[k]);
    }
    double a = (!g_steady || dt < 0 || dt > 0.25 || jump > STEADY_JUMP) ? 1.0 : 1.0 - exp(-dt / STEADY_TAU);
    double n = 0;
    for (int k = 0; k < 3; k++) {
        if (!g_steady) { g_sq[k] = q[k]; g_sup[k] = up[k]; }
        g_sq[k] += (q[k] - g_sq[k]) * a; g_sup[k] += (up[k] - g_sup[k]) * a; n += g_sup[k] * g_sup[k];
    }
    n = sqrt(n); g_steady = n > 0.1;
    if (!g_steady) return;
    for (int j = 0; j < 3; j++) {
        double p = m[12 + j]; for (int k = 0; k < 3; k++) p += g_sq[k] * m[k*4 + j];
        car[j] = (float)p; up[j] = g_sup[j] / n;
    }
}

// Camera world matrix m orbited about pivot T: yaw about world up, then pitch about
// the camera's right axis (positive raises the camera). Rotating the world by Q
// about T (view' = A*view) is the same picture as moving the camera by A^-1:
// camWorld' = camWorld * A^-1, with A^-1 = Q^T about T.
static void orbit(const float* m, const double T[3], float yaw, float pitch, float* out) {
    double Y[3] = {0,1,0}, right[3] = { m[0], m[1], m[2] };
    float Ry[16], Rp[16], Q[16];
    axis_rot(Y, yaw, Ry); axis_rot(right, -pitch, Rp); mat_mul(Ry, Rp, Q);
    float Ai[16]; for (int i = 0; i < 16; i++) Ai[i] = 0; Ai[15] = 1;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Ai[i*4+j] = Q[j*4+i];   // Q^T
    for (int j = 0; j < 3; j++) { double s = 0; for (int k = 0; k < 3; k++) s += T[k] * Ai[k*4+j];
        Ai[12+j] = (float)(T[j] - s); }
    mat_mul(m, Ai, out);
}

// DIAG: world position of a point given in the car's axes (right, up, forward); false if
// the car matrix can't be read.
static bool car_point(const float* carpos, const float at[3], double out[3]) {
    const float* M = local_car_matrix(carpos);
    if (!M) return false;
    for (int j = 0; j < 3; j++)
        out[j] = M[12 + j] + (double)at[0] * M[j] + (double)at[1] * M[4 + j] + (double)at[2] * M[8 + j];
    return true;
}

// DIAG: the camera looks at a point of the frame named in the test file (rows right, up,
// forward, position), from zoom metres away. false if there is no such frame.
static bool test_frame_camera(const float* m, float yaw, float pitch, float* out) {
    const unsigned char* tc = (const unsigned char*)g_testCar;
    if (g_testZoom == 0 || !tc || !readable(tc + g_testOff) || !readable(tc + g_testOff + 63)) return false;
    const float* M = (const float*)(tc + g_testOff);
    static const float WORLD[12] = { 1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0 };
    const float* A = g_testWorld ? WORLD : M;                         // the axes the angles count from
    double ry = yaw * 3.14159265358979 / 180.0, rp = pitch * 3.14159265358979 / 180.0;
    double f[3], r[3], u[3];
    for (int j = 0; j < 3; j++)
        f[j] = cos(rp) * (cos(ry) * A[8 + j] + sin(ry) * A[j]) - sin(rp) * A[4 + j];
    r[0] = A[5]*f[2] - A[6]*f[1]; r[1] = A[6]*f[0] - A[4]*f[2]; r[2] = A[4]*f[1] - A[5]*f[0];   // up x forward
    double n = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    if (n <= 1e-4) return false;
    for (int j = 0; j < 3; j++) r[j] /= n;
    u[0] = f[1]*r[2] - f[2]*r[1]; u[1] = f[2]*r[0] - f[0]*r[2]; u[2] = f[0]*r[1] - f[1]*r[0];
    for (int i = 0; i < 16; i++) out[i] = m[i];
    for (int j = 0; j < 3; j++) {
        out[j] = (float)r[j]; out[4 + j] = (float)u[j]; out[8 + j] = (float)f[j];
        out[12 + j] = (float)(M[12 + j] + (double)g_testAt[0] * M[j] + (double)g_testAt[1] * M[4 + j]
                              + (double)g_testAt[2] * M[8 + j] - f[j] * g_testZoom);
    }
    return true;
}

static double height_above(const float* cam, const float* carpos, const double up[3]) {
    return (cam[12] - carpos[0]) * up[0] + (cam[13] - carpos[1]) * up[1] + (cam[14] - carpos[2]) * up[2];
}

// Orbit for one fresh (game-computed) camera world matrix m. Writes the orbited
// matrix to out and returns true, or returns false to leave the camera as is
// (not racing, cockpit/bonnet/bumper view, no offset).
static bool compute_orbit(const float* m, float* out) {
    const float* pos = (const float*)VA_CARPOS;
    const unsigned char* const* game = (const unsigned char* const*)VA_GAME;          // split screen: two cameras, free-look knows one
    if (readable(game) && *game && readable(*game + OFF_GAME_MODE) && *(const int*)(*game + OFF_GAME_MODE) == MODE_SPLIT) pos = 0;
    bool in_race = pos && readable(pos) && (fabsf(pos[0]) + fabsf(pos[2]) > 1.0f);
    if (!in_race) { reset_offsets(); g_revBlock = 0; g_steady = false; return false; }
    const float* M = local_car_matrix(pos);
    float car[3]; for (int j = 0; j < 3; j++) car[j] = M ? M[12 + j] : pos[j];
    {   // DIAG: a frame named in the test file wins over everything, whatever camera the game uses
        float ty, tp;
        if (read_test_angles(&ty, &tp) && g_testCar && test_frame_camera(m, ty, tp, out)) return true;
    }
    double dx = m[12] - car[0], dy = m[13] - car[1], dz = m[14] - car[2];
    double dist = sqrt(dx*dx + dy*dy + dz*dz);
    if (dist >= CHASE_MAX) { g_revBlock = 0; g_steady = false; return false; }   // not following our car (replay, intro)

    static int last_chase = -1;                    // DIAG
    bool chase = dist > CHASE_MIN;
    if ((int)chase != last_chase) { last_chase = (int)chase;
        logln("freelook: %s view (camera %.2f m from car)", chase ? "chase" : "close/cockpit", dist); }

    // Cockpit, bonnet, bumper: free-look off, offset reset, the game's reverse camera kept.
    if (!chase) { reset_offsets(); g_revBlock = 0; g_steady = false; return false; }
    double up[3]; car_up(M, up);
    steady(m, car, up);                            // every frame, so it is settled when a turn begins
    g_revBlock = 1;
    // Reverse Camera held: the resting view turns 180 deg to face the car from the front;
    // stick and mouse offsets work around it as usual.
    bool back = g_revHeld != 0;
    if (back != g_lookBack) { g_lookBack = back; logln("freelook: look-back %s", back ? "on" : "off"); }  // DIAG
    float yaw, pitch;
    if (!read_test_angles(&yaw, &pitch)) {
        sample_input();
        yaw = (back ? 180.0f : 0.0f) + g_yaw + g_spin + g_myaw; pitch = g_pitch + g_mpitch;
        if (g_race.on) { yaw = (float)g_race.yaw; pitch = 0; }                       // the stick alone says where: no look-back or mouse on top
        while (yaw > 180) yaw -= 360; while (yaw < -180) yaw += 360;
    }
    if (pitch > PITCH_HI) pitch = PITCH_HI; if (pitch < PITCH_LO) pitch = PITCH_LO;
    if (fabsf(yaw) + fabsf(pitch) < 0.05f) return false;

    double T[3] = { car[0], car[1] + 1.0, car[2] };                   // pivot: car, driver height
    orbit(m, T, yaw, pitch, out);
    double P[3];
    if (g_testZoom != 0 && car_point(car, g_testAt, P)) {             // DIAG: close-up, see read_test_angles
        for (int j = 0; j < 3; j++) out[12 + j] = (float)(P[j] - (double)out[8 + j] * g_testZoom);
        return true;
    }

    // Keep the camera above the road: if it ends up lower over the car's ground
    // plane than the floor, raise the pitch just enough (bisection; height grows
    // with pitch over this range).
    double h_game = height_above(m, car, up);
    double floor_h = (h_game < FLOOR_CAP ? h_game : FLOOR_CAP) - FLOOR_DROP;
    static int last_floor = -1;
    bool floored = height_above(out, car, up) < floor_h;
    float used = pitch;
    if (floored) {
        float lo = pitch, hi = PITCH_HI, tmp[16];
        for (int it = 0; it < 14; it++) {
            float mid = 0.5f * (lo + hi);
            orbit(m, T, yaw, mid, tmp);
            if (height_above(tmp, car, up) < floor_h) lo = mid; else hi = mid;
        }
        used = hi;
        orbit(m, T, yaw, used, out);
    }
    if ((int)floored != last_floor) { last_floor = (int)floored;   // DIAG
        logln("freelook: road floor %s  (car up %.3f %.3f %.3f, game cam %.2f m, floor %.2f m, pitch %.1f -> %.1f, cam %.2f m)",
              floored ? "ENGAGED" : "clear", up[0], up[1], up[2], h_game, floor_h, pitch, used,
              height_above(out, car, up)); }
    return true;
}

#ifdef FO2_TEST
// Test build only, fo2_stick_test.csv: time, stick, mode; camera of the game and ours: angle around the car, distance, height over the car, tilt
static double dot(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// right, ahead: how far the picture looks to the car's own right and forward, from the car's matrix; screen: the car's right against the right of the game's own picture
static void test_camera(const float* m, const float* o) {
    static FILE* f; static DWORD flushed; const float* M = local_car_matrix((const float*)VA_CARPOS); if (!M) return;
    if (!f) { char p[MAX_PATH + 32]; snprintf(p, sizeof p, "%sfo2_stick_test.csv", g_dir); f = fopen(p, "w"); if (!f) return; fputs("ms,x,y,mode,back,angle,dist0,dist,height0,height,tilt0,tilt,right,ahead,screen\n", f); }
    LARGE_INTEGER t; QueryPerformanceCounter(&t); double a[2], d[2], h[2], tilt[2]; const float* c[2] = { m, o };
    for (int i = 0; i < 2; i++) { double x = c[i][12] - M[12], z = c[i][14] - M[14]; a[i] = atan2(x, z) * 57.29578; d[i] = sqrt(x * x + z * z); h[i] = c[i][13] - M[13]; tilt[i] = asin(c[i][9]) * 57.29578; }
    double turn = a[1] - a[0]; while (turn > 180) turn -= 360; while (turn < -180) turn += 360;
    fprintf(f, "%.2f,%.3f,%.3f,%d,%d,%.2f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.3f,%.3f,%.3f\n", t.QuadPart * 1000.0 / g_qpcFreq.QuadPart, g_testRaw[0], g_testRaw[1], cam_mode(), (int)g_revHeld, turn, d[0], d[1], h[0], h[1], tilt[0], tilt[1],
        dot(o + 8, M), dot(o + 8, M + 8), dot(m, M));
    if (GetTickCount() - flushed > 300) { flushed = GetTickCount(); fflush(f); }
}
#endif

#ifdef FO2_TEST
// Test build only: "x y z  tx ty tz" in fo2_cam_test.txt puts the camera there, looking at t
static bool test_place(const float* w, float* o) {
    static float v[6]; static bool on; static DWORD at; DWORD now = GetTickCount();
    if (now - at > 60) { at = now; char p[MAX_PATH + 32]; snprintf(p, sizeof p, "%sfo2_cam_test.txt", g_dir); FILE* f = fopen(p, "r"); on = f && fscanf(f, "%f %f %f %f %f %f", v, v + 1, v + 2, v + 3, v + 4, v + 5) == 6; if (f) fclose(f); }
    if (!on) return false;
    double f[3] = { v[3] - v[0], v[4] - v[1], v[5] - v[2] }, n = sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]); for (double& c : f) c /= n;
    double r[3] = { f[2], 0, -f[0] }; n = sqrt(r[0] * r[0] + r[2] * r[2]); r[0] /= n; r[2] /= n;                 // up x forward
    double u[3] = { f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0] };         // forward x right
    memcpy(o, w, 64); for (int i = 0; i < 3; i++) { o[i] = (float)r[i]; o[4 + i] = (float)u[i]; o[8 + i] = (float)f[i]; o[12 + i] = v[i]; }
    return true;
}
#endif

// The scene camera node, as handed to the camera-apply routine 0x5a3210(ctx,
// camera, flags) -- captured from its frame (ebp+0xc) at the SetView call 0x5a33d9.
static unsigned char* g_cam = 0;
static LARGE_INTEGER  g_camSeen;               // when g_cam was last confirmed
static float g_camOut[16];                     // what we last wrote into its world matrix
static bool  g_haveOut = false;

static bool is_camera_node(const unsigned char* p) {
    return p && readable(p) && readable(p + OFF_NODE_WORLD + 63) &&
           *(const unsigned*)p == VT_CAMERA && ((const unsigned*)p)[1] == 3;
}

// Runs right after every scene-node transform update (0x54d0b0). When the camera's
// world matrix has just been recomputed by the game (it no longer equals what we
// wrote), orbit it in place: culling, LOD, every render pass and SetView all read
// the camera node, so the whole frame is drawn from the turned camera, exactly as
// if the game's own camera stood there. The next frame the game rebuilds the world
// matrix from the camera's local one, so nothing accumulates.
extern "C" void __cdecl fo2_node_update_post() {
    unsigned char* cam = g_cam;
    if (!cam) return;
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    if ((double)(now.QuadPart - g_camSeen.QuadPart) / g_qpcFreq.QuadPart > 0.5 || !is_camera_node(cam)) {
        g_cam = 0; g_haveOut = false; return;       // stale: race over or camera replaced
    }
    float* W = (float*)(cam + OFF_NODE_WORLD);
    if (g_haveOut && memcmp(W, g_camOut, sizeof g_camOut) == 0) return;   // still our orbit
    if (g_testMode == 1) { g_haveOut = false; return; }                    // DIAG: old method
    float out[16];
    bool turned = compute_orbit(W, out);
#ifdef FO2_TEST
    test_camera(W, turned ? out : W);
    if (test_place(W, out)) turned = true;
#endif
    if (turned) { memcpy(g_camOut, out, sizeof out); memcpy(W, out, sizeof out); g_haveOut = true; }
    else g_haveOut = false;
}

// Called by the stub at the top of every renderer SetView with the caller's return
// address, the camera world matrix it passed and the caller's ebp. Only identifies
// the scene camera node (and checks, once per pass, that the pass is being drawn
// from the orbited camera); the matrix is always passed through unchanged.
extern "C" const float* __cdecl fo2_setview_pre(unsigned ret, const float* m, unsigned ebp) {
    if (ret == RET_SCENE_CAM && ebp && readable((const void*)(ebp + 0xc))) {
        unsigned char* cam = *(unsigned char**)(ebp + 0xc);
        if (is_camera_node(cam)) {
            if (cam != g_cam) { logln("freelook: scene camera node %p", cam); g_haveOut = false; }
            g_cam = cam; QueryPerformanceCounter(&g_camSeen);
        }
    }
    if (g_haveOut && ret != RET_SHADOW_PASS && m && readable(m)) {     // DIAG
        static unsigned seen[16]; static int nseen = 0;
        bool known = false;
        for (int i = 0; i < nseen; i++) if (seen[i] == ret) { known = true; break; }
        if (!known && nseen < 16) {
            seen[nseen++] = ret;
            double dmax = 0;
            for (int i = 0; i < 16; i++) { double d = fabs((double)m[i] - g_camOut[i]); if (d > dmax) dmax = d; }
            logln("freelook: pass %08x draws from %s (max diff %.4f)", ret,
                  dmax < 1e-3 ? "the ORBITED camera" : "another camera", dmax);
        }
    }
    if (g_testMode == 1 && ret != RET_SHADOW_PASS && m && readable(m)) {   // DIAG: old method
        static float buf[16]; static bool lastOut = false;
        if (lastOut && memcmp(m, buf, sizeof buf) == 0) return m;
        lastOut = compute_orbit(m, buf);
        return lastOut ? buf : m;
    }
    return m;
}

// Stub (RWX) that goes into the vtable slot. SetView keeps its exact stack frame:
//   pushfd; pushad          ; edi@0 esi@4 ebp@8 ... caller ret @0x24, arg @0x28
//   push [esp+0x08]         ; caller ebp
//   push [esp+0x2C]         ; arg (camera world matrix)
//   push [esp+0x2C]         ; caller ret
//   call [fo2_setview_pre] ; add esp,0xC ; mov [esp+0x28],eax
//   popad; popfd ; jmp [0x5a6f50]
static unsigned char* build_sv_stub() {
    unsigned char* s = (unsigned char*)VirtualAlloc(0, 64, MEM_COMMIT|MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!s) { logln("freelook: VirtualAlloc failed"); return 0; }
    const unsigned SLOT_FN = 0x30, SLOT_ORIG = 0x34;
    unsigned char code[0x23] = {
        0x9C, 0x60,                       // pushfd; pushad          (off 00)
        0xFF,0x74,0x24,0x08,              // push [esp+0x08]  ebp    (off 02)
        0xFF,0x74,0x24,0x2C,              // push [esp+0x2C]  arg    (off 06)
        0xFF,0x74,0x24,0x2C,              // push [esp+0x2C]  ret    (off 0A)
        0xFF,0x15, 0,0,0,0,               // call [SLOT_FN]          (off 0E)
        0x83,0xC4,0x0C,                   // add esp,0xC             (off 14)
        0x89,0x44,0x24,0x28,              // mov [esp+0x28],eax      (off 17)
        0x61, 0x9D,                       // popad; popfd            (off 1B)
        0xFF,0x25, 0,0,0,0,               // jmp [SLOT_ORIG]         (off 1D)
    };
    memcpy(s, code, sizeof code);
    *(unsigned*)(s + 0x10) = (unsigned)(s + SLOT_FN);
    *(unsigned*)(s + 0x1F) = (unsigned)(s + SLOT_ORIG);
    *(unsigned*)(s + SLOT_FN)   = (unsigned)&fo2_setview_pre;
    *(unsigned*)(s + SLOT_ORIG) = VA_SETVIEW;
    FlushInstructionCache(GetCurrentProcess(), s, 64);
    return s;
}

// Detour on the node update 0x54d0b0 (stdcall, 1 arg: subtree root; reads nothing
// but its arg). The original runs untouched -- its first instruction is replayed in
// a trampoline -- then fo2_node_update_post() runs with every register preserved.
//   wrapper: push [esp+4] ; call tramp ; pushfd ; pushad ; call [post] ; popad ; popfd ; ret 4
//   tramp:   sub esp,0x204 ; jmp 0x54d0b6
static bool install_node_detour() {
    if (memcmp((void*)VA_NODE_UPDATE, SIG_NU, sizeof SIG_NU) != 0) {
        logln("freelook: node-update signature mismatch, no-op"); return false;
    }
    unsigned char* s = (unsigned char*)VirtualAlloc(0, 64, MEM_COMMIT|MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!s) return false;
    const unsigned TRAMP = 0x18, SLOT_POST = 0x30;
    unsigned char w[0x16] = {
        0xFF,0x74,0x24,0x04,              // push [esp+4]            (off 00)
        0xE8, 0,0,0,0,                    // call tramp              (off 04)
        0x9C, 0x60,                       // pushfd; pushad          (off 09)
        0xFF,0x15, 0,0,0,0,               // call [SLOT_POST]        (off 0B)
        0x61, 0x9D,                       // popad; popfd            (off 11)
        0xC2,0x04,0x00,                   // ret 4                   (off 13)
    };
    memcpy(s, w, sizeof w);
    *(int*)(s + 0x05)      = (int)(s + TRAMP) - (int)(s + 0x09);
    *(unsigned*)(s + 0x0D) = (unsigned)(s + SLOT_POST);
    memcpy(s + TRAMP, SIG_NU, 6);                                     // sub esp,0x204
    s[TRAMP + 6] = 0xE9;
    *(int*)(s + TRAMP + 7) = (int)(VA_NODE_UPDATE + 6) - (int)(s + TRAMP + 11);
    *(unsigned*)(s + SLOT_POST) = (unsigned)&fo2_node_update_post;
    FlushInstructionCache(GetCurrentProcess(), s, 64);

    DWORD old;
    if (!VirtualProtect((void*)VA_NODE_UPDATE, 6, PAGE_EXECUTE_READWRITE, &old)) return false;
    unsigned char* p = (unsigned char*)VA_NODE_UPDATE;
    p[0] = 0xE9; *(int*)(p + 1) = (int)s - (int)(VA_NODE_UPDATE + 5); p[5] = 0x90;
    VirtualProtect((void*)VA_NODE_UPDATE, 6, old, &old);
    FlushInstructionCache(GetCurrentProcess(), (void*)VA_NODE_UPDATE, 6);
    logln("freelook: node update 0x%x -> wrapper %p", VA_NODE_UPDATE, s);
    return true;
}

//   cmp ebp,[VA_LOCALPLAYERS] ; jne done        (player slot 0 only)
//   mov [g_revHeld],eax ; cmp dword [g_revBlock],0 ; je done ; xor eax,eax
//   done: test eax,eax ; mov eax,[ebp+0x3bc] ; jmp 0x46d474   (the je; flags kept)
static bool install_revcam_patch() {
    unsigned char* site = (unsigned char*)(VA_REVCAM_INPUT - 13);
    if (memcmp(site, SIG_RC, sizeof SIG_RC) != 0) {
        logln("freelook: reverse-camera input signature mismatch, R3 look-back off"); return false;
    }
    unsigned char* s = (unsigned char*)VirtualAlloc(0, 64, MEM_COMMIT|MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!s) return false;
    unsigned char c[] = {
        0x3B,0x2D, 0,0,0,0,               // cmp ebp,[VA_LOCALPLAYERS]   (off 00)
        0x75,0x10,                        // jne done                    (off 06)
        0xA3, 0,0,0,0,                    // mov [g_revHeld],eax         (off 08)
        0x83,0x3D, 0,0,0,0, 0x00,         // cmp dword [g_revBlock],0    (off 0D)
        0x74,0x02,                        // je done                     (off 14)
        0x31,0xC0,                        // xor eax,eax                 (off 16)
        0x85,0xC0,                        // done: test eax,eax          (off 18)
        0x8B,0x85,0xBC,0x03,0x00,0x00,    // mov eax,[ebp+0x3bc]         (off 1A)
        0xE9, 0,0,0,0,                    // jmp 0x46d474                (off 20)
    };
    *(unsigned*)(c + 0x02) = VA_LOCALPLAYERS;
    *(unsigned*)(c + 0x09) = (unsigned)&g_revHeld;
    *(unsigned*)(c + 0x0F) = (unsigned)&g_revBlock;
    memcpy(s, c, sizeof c);
    *(int*)(s + 0x21) = (int)(VA_REVCAM_INPUT + 8) - (int)(s + 0x25);
    FlushInstructionCache(GetCurrentProcess(), s, 64);

    DWORD old;
    if (!VirtualProtect((void*)VA_REVCAM_INPUT, 8, PAGE_EXECUTE_READWRITE, &old)) return false;
    unsigned char* p = (unsigned char*)VA_REVCAM_INPUT;
    p[0] = 0xE9; *(int*)(p + 1) = (int)s - (int)(VA_REVCAM_INPUT + 5); p[5] = p[6] = p[7] = 0x90;
    VirtualProtect((void*)VA_REVCAM_INPUT, 8, old, &old);
    FlushInstructionCache(GetCurrentProcess(), (void*)VA_REVCAM_INPUT, 8);
    logln("freelook: reverse-camera input 0x%x -> stub %p", VA_REVCAM_INPUT, s);
    return true;
}

static void after_menu(lua_State* L) { p26::page(L, "freelook"); }

static void install_freelook() {
    unsigned char* base = (unsigned char*)GetModuleHandleA(NULL);
    if ((unsigned)base != BASE) { logln("freelook: exe base %p != 0x%x, no-op", base, BASE); return; }
    if (memcmp((void*)VA_SETVIEW, SIG_SV, sizeof SIG_SV) != 0 ||
        *(const unsigned*)VA_SETVIEW_SLOT != VA_SETVIEW) {
        logln("freelook: SetView signature/vtable mismatch, no-op"); return;
    }
    QueryPerformanceFrequency(&g_qpcFreq);
    QueryPerformanceCounter(&g_qpcLast);
    char test[MAX_PATH + 32]; snprintf(test, sizeof test, "%sfo2_freecam_test.txt", g_dir);
    g_testFile = GetFileAttributesA(test) != INVALID_FILE_ATTRIBUTES;
    const char* dlls[] = { "xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll" };
    for (int i = 0; i < 3 && !g_xinput; i++) {
        HMODULE x = LoadLibraryA(dlls[i]);
        if (x) g_xinput = (XInputGetState_t)GetProcAddress(x, "XInputGetState");
    }
#ifdef FO2_TEST
    g_xinput = test_stick;
#endif
    if (!install_node_detour()) return;
    install_revcam_patch();             // optional: without it R3 keeps the game's reverse camera
    unsigned char* stub = build_sv_stub();
    if (!stub) return;
    DWORD old;
    if (!VirtualProtect((void*)VA_SETVIEW_SLOT, 4, PAGE_READWRITE, &old)) {
        logln("freelook: VirtualProtect on vtable failed"); return;
    }
    *(unsigned*)VA_SETVIEW_SLOT = (unsigned)stub;
    VirtualProtect((void*)VA_SETVIEW_SLOT, 4, old, &old);
    logln("freelook: SetView vtable slot -> stub %p (xinput %s)", stub, g_xinput ? "ok" : "none");
    p26::start(g_rows, 1, g_dir, logln);
    if (!take_main(NULL, after_menu)) logln("freelook: no settings page, could not reach the menus; project2026.txt works");
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(inst);
        if (update_runs(inst, ITEM)) return TRUE;             // the Workshop folder has a newer version
        update_folder(inst, g_dir);
        install_freelook();
    }
    return TRUE;
}
