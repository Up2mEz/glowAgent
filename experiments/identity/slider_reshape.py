"""Slider-driven face reshaping compiled to PhotoCraft `edit.puppetWarp` pins (as-rigid-as-possible mesh warp).
Sliders (each -100..100, 0 = no change; negative = narrower / shorter):
  face_width  : cheek contour (temple -> mouth level) moved horizontally toward the face axis
  jaw_width   : lower jaw contour (mouth level -> chin) moved horizontally toward the face axis
  chin_length : chin contour moved along the face vertical axis (negative = shorter)
Controls come from the 33 contour points of the 106-point landmark model. Contour order in that model is not sequential, so the two sides
are re-ordered temple -> chin below. Pins: moved contour points (src -> dst), unmoved inner landmarks, a ring of fixed anchors outside the
contour and the image border, so edits stay local. Max displacement at |100| is a fraction of face width (temple-to-temple), not pixels."""
import numpy as np

LEFT = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8]      # viewer-left side, temple -> chin
RIGHT = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19, 20, 21, 22, 23, 24]
CHIN = 0
MAX_H = 0.08     # horizontal shift at |slider| = 100, as a fraction of face width
MAX_V = 0.06     # vertical shift for chin_length
RING = 0.35      # fixed anchor ring distance outside the contour (fraction of face width)


def _bell(t, c, s): return np.exp(-((t - c) / s) ** 2)


def compile_pins(L, W, H, face_width=0.0, jaw_width=0.0, chin_length=0.0, inner_step=3):
    """L: (106,2) landmarks. Returns (pins, info). pins = list of {'src':[x,y],'dst':[x,y]}."""
    L = np.asarray(L, np.float64)
    fw = float(np.linalg.norm(L[1] - L[17]))
    u = L[17] - L[1]; u = u / np.linalg.norm(u)           # horizontal axis along temples (viewer-left -> viewer-right)
    v = np.array([-u[1], u[0]])                           # perpendicular, pointing down in image coordinates
    if v[1] < 0: v = -v
    ctr = L[:33].mean(0)
    dst = {}
    ts = np.arange(16) / 16.0
    dst[CHIN] = L[CHIN] + v * (chin_length / 100.0 * MAX_V * fw)
    # side = +1 on the viewer-left contour, where +u points toward the face axis; slider < 0 (h < 0) therefore moves the point inward
    for idxs, side in ((LEFT, +1), (RIGHT, -1)):
        for k, i in enumerate(idxs):
            t = ts[k]
            h = (face_width * _bell(t, 0.35, 0.22) + jaw_width * _bell(t, 0.78, 0.17)) / 100.0 * MAX_H * fw
            vv = chin_length * _bell(t, 1.0, 0.12) / 100.0 * MAX_V * fw
            dst[i] = L[i] - side * h * u + v * vv       # slider<0 (h<0): moves toward the axis (side points toward the axis) -> inward
    pins, moved = [], 0.0
    for i in range(33):
        d = dst.get(i, L[i]); moved = max(moved, float(np.linalg.norm(d - L[i])))
        pins.append(dict(src=[round(float(L[i, 0]), 2), round(float(L[i, 1]), 2)], dst=[round(float(d[0]), 2), round(float(d[1]), 2)]))
    for i in range(33, 106, inner_step):                  # fixed inner landmarks (eyes, brows, nose, mouth)
        pins.append(dict(src=[round(float(L[i, 0]), 2), round(float(L[i, 1]), 2)], dst=[round(float(L[i, 0]), 2), round(float(L[i, 1]), 2)]))
    def add_fixed(p):
        p = np.array([min(max(p[0], 2.0), W - 2.0), min(max(p[1], 2.0), H - 2.0)])    # keep inside the canvas (FFHQ faces fill the frame)
        if all(np.hypot(*(p - np.array(q['src']))) > 4.0 for q in pins):               # no duplicate / near-duplicate pins
            pins.append(dict(src=[round(float(p[0]), 2), round(float(p[1]), 2)], dst=[round(float(p[0]), 2), round(float(p[1]), 2)]))
    for i in range(33):                                   # fixed ring outside the contour
        o = L[i] - ctr; o = o / np.linalg.norm(o); add_fixed(L[i] + o * RING * fw)
    for x in (0, W / 2, W):                               # fixed image border (inset 2 px)
        for y in (0, H / 2, H):
            if (x, y) != (W / 2, H / 2): add_fixed(np.array([x, y], float))
    return pins, dict(face_width_px=fw, max_move_px=moved)
