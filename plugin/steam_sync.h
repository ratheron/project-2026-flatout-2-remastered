// Computer drivers in a network race look the same on every PC, for steam_bots.h. Two faults of the host's game, repaired on the host only; the other PCs, also
// those with an older version of the plugin, need nothing new, and the packets keep their form:
//   - Steering. The game sends a car's steering from the driver (0x470010), where a player's keys or wheel leave it. A computer driver turns the car's wheels
//     directly and leaves these two values at 0. So the others let him drive straight on between two packets and put him back with the next one: he jittered.
//   - Best laps. A computer driver's lap that is a good deal faster than the best one so far gets a made-up time, a little under the best (0x47ce7a). Only the
//     host's game has computer drivers (4), for the others they are cars of somebody else (2), so only the host's table showed that time.
// Without computer drivers in a network race nothing here does anything.
#pragma once
#include <math.h>

static const unsigned D_TIME = 0x3b0, D_STEER = 0x684, D_STEER_RATE = 0x6b8;     // driver: race time in ms; steering -1 to 1 as a player gives it, and its change per second
static const unsigned C_SPEED = 0x280, C_WHEELS = 0x1e04;        // car: speed in m/s (x, y, z); how far the front wheels are turned, -1 to 1
static const unsigned VA_STEER_LESS = 0x8dba10;                  // the faster a car, the less of the steering reaches the wheels: four parts and the four speeds in km/h they count for
static const float STEER_FASTEST = 2.76f;                        // more change than that per second the others do not take (0x697fec)

// As the game does it for players and for the cars of others (0x46fa6e): all of it at rest, then straight lines from one part to the next. t: at VA_STEER_LESS
static float steer_part(float kmh, const float* t) {
    float last = 1, from = 0;
    for (int i = 0; i < 4; i++) { if (kmh < t[4 + i]) return last + (t[i] - last) * (kmh - from) / (t[4 + i] - from); last = t[i]; from = t[4 + i]; }
    return last;
}
static bool steer_table(const float* t) { for (int i = 0; i < 4; i++) if (!(t[i] > 0.05f && t[i] <= 1) || !(t[4 + i] > (i ? t[3 + i] : 0))) return false; return true; }
// What a player would have to give for the wheels to be turned like that. More than 1 there is not: a packet has one byte for it, and too much would come out as something else.
static float steer_given(float wheels, float kmh, const float* t) { float s = wheels / steer_part(kmh, t); return s > 1 ? 1 : s > -1 ? s : -1; }

struct Steered { const u8* driver; unsigned time; float steer, rate; };
static void steer_next(Steered& b, const u8* driver, unsigned time, float steer) {     // the change per second, over about 50 ms: the others go on with it until the next packet
    int ms = (int)(time - b.time); if (b.driver != driver || ms < 0 || ms > 500) { b = { driver, time, steer, 0 }; return; }
    if (!ms) return;
    float r = (steer - b.steer) * 1000 / ms; b.rate += (r - b.rate) * (ms < 50 ? ms / 50.0f : 1); b.time = time; b.steer = steer;
    b.rate = b.rate > STEER_FASTEST ? STEER_FASTEST : b.rate < -STEER_FASTEST ? -STEER_FASTEST : b.rate;
}

static bool g_steerWorks, g_lapsWork, g_realLaps;
static void steer_bots(u8* race) {                               // before the game writes what it sends about this PC's cars; one packet for all receivers
    static Steered now[8]; const float* t = (const float*)va(VA_STEER_LESS); if (!g_steerWorks || !steer_table(t)) return;
    int i = 0; for (u8** p = (u8**)PTR(race, R_PLAYERS); p < (u8**)PTR(race, R_PLAYERS + 4) && i < 8; p++, i++) {
        u8* car = PTR(*p, D_CAR); if (U32(*p, D_TYPE) != T_COMPUTER || !car) continue;
        const float *v = (const float*)(car + C_SPEED), *wheels = (const float*)(car + C_WHEELS);
        float s = steer_given(*wheels, sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) * 3.6f, t); steer_next(now[i], *p, U32(*p, D_TIME), s);
        memcpy(*p + D_STEER, &s, 4); memcpy(*p + D_STEER_RATE, &now[i].rate, 4);
    }
}

// "Is the lap less than 0.96 of the best?" (fnstsw ax; test ah,5; jp): while the race runs the jump over the made-up time is always taken.
static const unsigned VA_MADE_UP = 0x47ceaa; static const u8 MADE_UP[7] = { 0xDF, 0xE0, 0xF6, 0xC4, 0x05, 0x7A, 0x7A }, REAL_LAP[7] = { 0xDF, 0xE0, 0xF6, 0xC4, 0x05, 0xEB, 0x7A };
static void real_laps(bool on) { if (g_lapsWork && on != g_realLaps && put(VA_MADE_UP, on ? MADE_UP : REAL_LAP, on ? REAL_LAP : MADE_UP, sizeof MADE_UP)) g_realLaps = on; }

static void take_sync() {
    // where the game reads the two values for a packet, where a computer driver turns the wheels, where the steering becomes that for others
    static const struct { unsigned at; u8 is[6]; } CODE[] = { { 0x47003b, { 0xD9, 0x87, 0x84, 0x06, 0x00, 0x00 } }, { 0x47005d, { 0xD9, 0x87, 0xB8, 0x06, 0x00, 0x00 } }, { 0x409774, { 0x89, 0x85, 0x04, 0x1E, 0x00, 0x00 } }, { 0x46fc38, { 0xD9, 0x9B, 0x04, 0x1E, 0x00, 0x00 } } };
    g_steerWorks = true; for (auto& c : CODE) g_steerWorks = g_steerWorks && !memcmp(va(c.at), c.is, 6);
    g_lapsWork = !memcmp(va(VA_MADE_UP), MADE_UP, sizeof MADE_UP);
    if (!g_steerWorks) logln("computer drivers are sent without their steering: other code than expected");
    if (!g_lapsWork) logln("best laps of computer drivers stay as the game makes them up: other code than expected");
}
