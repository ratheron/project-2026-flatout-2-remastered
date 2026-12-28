// The "race" camera, for fo2_freelook.asi and split screen: you look where the right stick points, at once and without
// easing; let go, and it is the view from behind again. Height and tilt stay the game's own. Up is ahead, right is what lies
// to the right of the car, down is behind (the car from the front).
#pragma once
#include <math.h>

static const int RACE_SENSE = -1;                                // orbit() in both plugins turns the view to the LEFT for a positive yaw; checked by test/look.sh

struct RaceStick { bool on; double yaw; };

// x, y: the stick as it is, -1 to 1, up is positive, no dead zone taken off. True: s.yaw (degrees) counts.
static bool race_stick(RaceStick& s, double x, double y) {
    const double ON = 0.50, OFF = 0.35, PLAY = 1.5;              // it starts further out than it ends, so nothing flickers at the edge
    double r = sqrt(x * x + y * y);
    if (r < (s.on ? OFF : ON)) { s.on = false; s.yaw = 0; return false; }
    if (r < ON) return true;                                     // on its way home: the direction stays until it is off
    double a = atan2(RACE_SENSE * x, y) * 180 / 3.14159265358979;
    double d = a - s.yaw; while (d > 180) d -= 360; while (d < -180) d += 360;
    if (!s.on) s.yaw = a;
    else if (fabs(d) > PLAY) s.yaw += d > 0 ? d - PLAY : d + PLAY;                                  // a held stick trembles, the camera does not
    while (s.yaw > 180) s.yaw -= 360; while (s.yaw < -180) s.yaw += 360;
    s.on = true; return true;
}
