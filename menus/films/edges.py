# edges.py <in.mp4> <out.mp4> <show.png> <x0,x1> <frames to show>: smooths steep straight metal edges along their own direction (compression noise became teeth there)
import sys, subprocess, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter as G, map_coordinates
from PIL import Image
a, out, show = sys.argv[1:4]; X0, X1 = map(int, sys.argv[4].split(',')); W, H = 1920, 1088; keep = set(map(int, sys.argv[5].split(',')))
def one(b):
    F = np.frombuffer(b, np.uint8).reshape(3, H, W).copy(); y = F[0, :, X0:X1].astype(np.float32)
    ramp = np.clip(np.minimum(np.arange(y.shape[1]), np.arange(y.shape[1])[::-1]) / 24, 0, 1)[None]
    s = G(y, 3.5); gy, gx = np.gradient(s); Jxx, Jyy, Jxy = (G(q, 9) for q in (gx * gx, gy * gy, gx * gy)); th = .5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2; dx, dy = np.cos(th), np.sin(th)
    C = np.hypot(Jxx - Jyy, 2 * Jxy) / (Jxx + Jyy + 1e-3)
    m = np.clip((C - .72) / .18, 0, 1) * np.clip((np.sqrt(Jxx + Jyy) - 1.2) / 1.2, 0, 1) * np.clip((np.abs(dy) - .8) / .12, 0, 1); m = np.clip(G(m, (6, 2)) * 1.3, 0, 1) * ramp
    yy, xx = np.mgrid[0:H, 0:X1 - X0].astype(np.float32); acc = np.zeros_like(y); wt = 0
    for q in range(-15, 16): w = np.exp(-(q / 6.5) ** 2 / 2); acc += w * map_coordinates(y, [yy + q * dy, xx + q * dx], order=1, mode='nearest'); wt += w
    F[0, :, X0:X1] = np.clip(y * (1 - m) + m * acc / wt, 0, 255).round(); return F.tobytes()
if __name__ == '__main__':
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", a, "-an", "-vf", "format=yuv444p", "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True).stdout; S = W * H * 3; L = [raw[i:i + S] for i in range(0, len(raw), S)]
    with Pool(12) as p: R = p.map(one, L, 4)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{W}x{H}", "-r", "25", "-i", "-", "-vf", "format=yuv420p", "-c:v", "libx264", "-crf", "6", "-preset", "fast", out], input=b"".join(R)); print(len(R), "frames")
    im = [np.vstack([np.frombuffer(q[i], np.uint8)[:W * H].reshape(H, W)[:, X0:X1] for q in (L, R)]) for i in sorted(keep)]; Image.fromarray(np.hstack(im)).save(show)
