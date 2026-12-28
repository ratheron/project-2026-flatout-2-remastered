// How good the computer drivers are, for the plugins that add some (split screen, network games).
// The game has a "handicap" profile per track (handicap.bed) that slows them down when they are ahead of player 1 and
// pushes them when they are behind. NORMAL leaves it alone, the others change the values the game has just loaded.
// Without catch-up none of that is left: they drive at the same strength wherever they are, and how strong that is goes by the difficulty.
#pragma once

static const unsigned VA_CALL_HANDICAP = 0x4786b8, VA_HANDICAP = 0x470d70;   // stdcall(race, ?, ?): reads the track's profile into the race
static const unsigned RACE_HANDICAP = 0x208ac, RACE_HANDICAP_ALL = 0x2096c;
enum { EASY, NORMAL, HARD };
static const float EASY_THROTTLE = 0.8f, EASY_SPEED = 0.85f, EASY_LIMIT = 40, HARD_TURBO[] = { 2, 6 };
static const float OWN_PACE[] = { 0.8f, 0.9f, 1 };              // most throttle without catch-up: easy, normal, hard
// The profile in the race: one part each for player 1 in the air, off the track, racing; then what counts for all.
struct Handicap { float throttle[3], range[3], turnRange[2], aheadRange[2], behindRange[2], less, turn, ahead, behind; };   // most throttle by distance ahead, minus less; turbo when behind
struct HandicapAll { int position[2]; float turboRange[2], turbo[2], profile[3], friction[2], speed; };                     // turbo when far behind; how far behind or ahead they drive in another way; top speed in m/s, 0: the car's
static_assert(sizeof(Handicap) == 0x40 && sizeof(HandicapAll) == 0x30, "as in the game");
static void set_handicap(unsigned char* race, int level) {
    if (level == NORMAL) return;
    Handicap* h = (Handicap*)(race + RACE_HANDICAP); HandicapAll& all = *(HandicapAll*)(race + RACE_HANDICAP_ALL);
    for (int i = 0; i < 3; i++) {
        for (float& t : h[i].throttle) t = level == HARD ? 1 : (t - h[i].less) * EASY_THROTTLE;
        h[i].less = 0;
        h[i].behind = level == EASY ? 0 : h[i].behind > 1 ? h[i].behind : 1;
    }
    if (level == EASY) { all.turbo[0] = all.turbo[1] = 0; all.speed = all.speed > 0 ? all.speed * EASY_SPEED : EASY_LIMIT; }
    else { if (all.turbo[0] < HARD_TURBO[0]) all.turbo[0] = HARD_TURBO[0]; if (all.turbo[1] < HARD_TURBO[1]) all.turbo[1] = HARD_TURBO[1]; all.speed = 0; }
}
static void no_catch_up(unsigned char* race, int level) {       // after set_handicap, which also sets the top speed
    Handicap* h = (Handicap*)(race + RACE_HANDICAP); HandicapAll& all = *(HandicapAll*)(race + RACE_HANDICAP_ALL);
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) { h[i].throttle[k] = OWN_PACE[level]; h[i].range[k] = (k - 3) * 1e6f; }      // everywhere beyond the last distance: before the first one the game gives full throttle
        h[i].less = h[i].ahead = h[i].behind = 0;
    }
    all.turbo[0] = all.turbo[1] = 0; all.profile[0] = all.profile[1] = 1e9f;
}
