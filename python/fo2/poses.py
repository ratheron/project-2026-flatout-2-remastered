"""Synthetic chase-camera poses along a track's AI border lines (splines.ai).

Writes a log.csv in the format of scripts/drive.ps1 (Frame, File, Cam0..15,
Proj0..15; File empty), so fo2.coverage can render layouts nobody drove.
The camera rig is calibrated on a driven City 1a lap (drive.ps1 log):
4.3 m behind the car along the horizontal view direction, 1.5 m above the car
origin, pitched 13 degrees down plus the road slope, no roll; projection as
logged in game (16:9, vertical fov 82.4 degrees, near 0.5).
Poses are taken on several lines across the road (centre and +-40% of the
half width), every --step metres, in race direction.

Usage:
  python -m fo2.poses --splines splines.ai --out log.csv [--step 10]
  python -m fo2.poses --splines splines.ai --calibrate drive_log.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

CAM_BACK = 4.3
CAM_UP = 1.5
CAM_PITCH = np.radians(-13.0)
CAR_HEIGHT = 0.20  # car origin above the ground (calibrated on City 1a, see --calibrate)
PROJ = np.array([[0.6420926, 0, 0, 0], [0, 1.141498, 0, 0], [0, 0, 1.00058007, 1], [0, 0, -0.500290036, 0]])


def spline_points(text: str, name: str) -> np.ndarray:
    m = re.search(r'\["%s"\]\s*=\s*\{.*?ControlPoints\s*=\s*\{(.*?)\n\t\t\}' % re.escape(name), text, re.S)
    if not m:
        raise ValueError(f"spline {name} not found")
    pts = re.findall(r"\{\s*([-\d.eE]+),\s*([-\d.eE]+),\s*([-\d.eE]+)\s*\}", m.group(1))
    return np.array(pts, dtype=np.float64)


def catmull_rom(p: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Closed Catmull-Rom through p (N,3), sampled about every `step` metres."""
    n = len(p)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        k = max(1, int(np.linalg.norm(p2 - p1) / step))
        t = (np.arange(k) / k)[:, None]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3))
    return np.concatenate(out)


def resample(line: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(line, axis=0, append=line[:1]), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    closed = np.vstack([line, line[:1]])
    at = np.arange(0, s[-1], step)
    return np.stack([np.interp(at, s, closed[:, c]) for c in range(3)], 1)


def border_lines(text: str):
    # nascar1/c spells them AIBorderLine_Left / AIBorderLine_Right
    sep = "_" if '["AIBorderLine_Left"]' in text else ""
    left = catmull_rom(spline_points(text, f"AIBorderLine{sep}Left"))
    right = catmull_rom(spline_points(text, f"AIBorderLine{sep}Right"))
    return left, right


def centre_and_halfwidth(left: np.ndarray, right: np.ndarray):
    """Centre line (dense) and half-width vector towards the right border."""
    centre, half = [], []
    for p in right:
        q = left[np.argmin(np.sum((left - p) ** 2, axis=1))]
        centre.append((p + q) / 2)
        half.append((p - q) / 2)
    return np.array(centre), np.array(half)


class Ground:
    """Vertical ray casts against the upward-facing static triangles of a track."""

    def __init__(self, geom: Path, cell: float = 8.0):
        from fo2.w32 import read_w32, surface_triangles

        w = read_w32(geom)
        tris = []
        for si in sorted(set(w.static_surfaces)):
            t = surface_triangles(w, si, 0)
            if t is not None:
                tris.append(t[0])
        t = np.concatenate(tris)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ny = np.abs(n[:, 1]) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        self.t = t[ny > 0.5]  # drivable-ish slopes, either winding
        self.cell = cell
        lo = np.floor(self.t[:, :, [0, 2]].min(1) / cell).astype(int)
        hi = np.floor(self.t[:, :, [0, 2]].max(1) / cell).astype(int)
        self.grid: dict[tuple[int, int], list[int]] = {}
        for i, (a, b) in enumerate(zip(lo, hi)):
            for gx in range(a[0], b[0] + 1):
                for gz in range(a[1], b[1] + 1):
                    self.grid.setdefault((gx, gz), []).append(i)

    def heights(self, x: float, z: float) -> np.ndarray:
        idx = self.grid.get((int(np.floor(x / self.cell)), int(np.floor(z / self.cell))))
        if not idx:
            return np.empty(0)
        t = self.t[idx]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        # barycentric coordinates in the xz plane
        v0, v1 = b[:, [0, 2]] - a[:, [0, 2]], c[:, [0, 2]] - a[:, [0, 2]]
        p = np.array([x, z]) - a[:, [0, 2]]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-9
        u = np.where(ok, (p[:, 0] * v1[:, 1] - v1[:, 0] * p[:, 1]) / np.where(ok, den, 1), -1)
        v = np.where(ok, (v0[:, 0] * p[:, 1] - p[:, 0] * v0[:, 1]) / np.where(ok, den, 1), -1)
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        h = a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1])
        return np.unique(np.round(h[inside], 2))

    def route_heights(self, line: np.ndarray, start: float | None = None) -> np.ndarray:
        """Ground height under each point, choosing between overlapping levels
        (bridges, garages) by the smoothest path (dynamic programming)."""
        cands = [self.heights(p[0], p[2]) for p in line]
        # no ground found (gaps in the mesh, jumps): reuse the neighbours' candidates
        known = [i for i, h in enumerate(cands) if len(h)]
        if not known:
            return np.full(len(line), start or 0.0)
        for i, h in enumerate(cands):
            if not len(h):
                cands[i] = cands[min(known, key=lambda k: abs(k - i))]
        best: list[np.ndarray] = []
        back: list[np.ndarray] = []
        for i, h in enumerate(cands):
            if i == 0:
                best.append(np.abs(h - start) * 10 if start is not None else np.zeros(len(h)))
                back.append(np.zeros(len(h), int))
                continue
            total = best[-1][None, :] + (h[:, None] - cands[i - 1][None, :]) ** 2
            j = np.argmin(total, axis=1)
            best.append(total[np.arange(len(h)), j])
            back.append(j)
        out = np.zeros(len(line))
        k = int(np.argmin(best[-1]))
        for i in range(len(line) - 1, -1, -1):
            out[i] = cands[i][k]
            k = int(back[i][k])
        return out


def camera_matrix(car: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """D3D camera world matrix (rows right, up, forward, position)."""
    fh = np.array([fwd[0], 0.0, fwd[2]])
    fh /= np.linalg.norm(fh)
    slope = np.arctan2(fwd[1], np.hypot(fwd[0], fwd[2]))
    pitch = CAM_PITCH + slope
    f = fh * np.cos(pitch) + np.array([0, 1.0, 0]) * np.sin(pitch)
    right = np.cross([0, 1.0, 0], f)
    right /= np.linalg.norm(right)
    up = np.cross(f, right)
    pos = car - fh * CAM_BACK + np.array([0, CAM_UP, 0])
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = right, up, f, pos
    return m


def poses(text: str, ground: Ground, step: float, lanes=(0.0, -0.4, 0.4)):
    """Camera matrices along each lane. The splines are flat (constant y), so
    heights come from ray casts against the track mesh."""
    left, right = border_lines(text)
    centre, half = centre_and_halfwidth(left, right)
    for lane in lanes:
        line = resample(centre + lane * half, step / 2)  # finer for the height tracking
        line[:, 1] = ground.route_heights(line)
        line = line[::2]
        fwd = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
        for p, f in zip(line, fwd):
            if np.linalg.norm(f[[0, 2]]) < 1e-6:
                continue
            yield camera_matrix(p + [0, CAR_HEIGHT, 0], f / np.linalg.norm(f))


def calibrate(ground: Ground, log: Path) -> None:
    dy = []
    for r in csv.DictReader(open(log)):
        car = np.array([float(r["X"]), float(r["Y"]), float(r["Z"])])
        h = ground.heights(car[0], car[2])
        h = h[h <= car[1] + 0.5]
        if len(h):
            dy.append(car[1] - h.max())
    dy = np.array(dy)
    print(f"car origin above ground: median {np.median(dy):.2f} m, p10 {np.percentile(dy, 10):.2f}, "
          f"p90 {np.percentile(dy, 90):.2f} ({len(dy)} samples)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splines", type=Path, required=True)
    ap.add_argument("--geom", type=Path, required=True, help="track_geom.w32 (ground heights)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--step", type=float, default=10.0, help="metres between poses on each lane")
    ap.add_argument("--calibrate", type=Path, help="driven log.csv: print the car height above ground")
    a = ap.parse_args()
    text = a.splines.read_text(errors="replace")
    ground = Ground(a.geom)
    if a.calibrate:
        calibrate(ground, a.calibrate)
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["Frame", "File"] + [f"Cam{i}" for i in range(16)] + [f"Proj{i}" for i in range(16)])
        for n, cam in enumerate(poses(text, ground, a.step)):
            wr.writerow([n, ""] + [repr(float(v)) for v in cam.ravel()] + [repr(float(v)) for v in PROJ.ravel()])
    print(f"{a.out}: {n + 1} poses")


if __name__ == "__main__":
    main()
