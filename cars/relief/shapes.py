"""usage: shapes.py out-folder      Shapes drawn by hand for car_height.py ("@picture": white = sunk): the grid of holes in the grille of car 19, once with the emblem left flat (players) and once without (opponents), and the round lock of car 24"""
import sys, numpy as np, cv2; from PIL import Image
S = 4; disc = lambda m, x, y, r, v: cv2.circle(m, (round((x + .5) * S * 16), round((y + .5) * S * 16)), round(r * S * 16), v, -1, cv2.LINE_AA, 4)
def crop(b): return np.zeros(((b[3] - b[1]) * S, (b[2] - b[0]) * S), np.uint8)
def save(m, b, f): o = np.zeros((2048, 2048), np.uint8); o[b[1]:b[3], b[0]:b[2]] = cv2.resize(m, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA); Image.fromarray(o).save(f)
# grille: the grid is fitted to the holes of the opponents' picture, the players' one has the same grid
b = (1160, 975, 1670, 1095); dx, dy, px, py = 14.92, 12.64, .29945, -.39063
rim = np.array([(1166, 991), (1180, 982), (1240, 981), (1655, 985), (1667, 1000), (1659, 1050), (1609, 1089), (1222, 1089), (1175, 1048)]) - b[:2]; plate = np.array([(1303, 1009), (1520, 1009), (1521, 1031), (1500, 1036), (1498, 1059), (1322, 1059), (1302, 1030)]) - b[:2]
for name, logo in (("19", True), ("19ai", False)):
    m, n = crop(b), 0
    for j in range(-2, 13):
        for i in range(-3, 40):
            x, y = (i + px + .5 * (j % 2)) * dx, (j + py) * dy
            if cv2.pointPolygonTest(rim.astype(np.float32), (x, y), True) < 6.4 or logo and cv2.pointPolygonTest(plate.astype(np.float32), (x, y), True) > -6.4: continue      # no cut holes, neither at the frame nor at the emblem
            disc(m, x, y, 5.3, 255); n += 1
    save(m, b, f"{sys.argv[1]}/shape_{name}.png"); print(name, n, "holes")
b = (1920, 690, 1960, 720); m = crop(b); disc(m, 1939.6 - b[0], 705 - b[1], 7.4, 255); disc(m, 1939.6 - b[0], 705 - b[1], 4.9, 0); save(m, b, f"{sys.argv[1]}/shape_24.png")
