"""Skin evening of style b (T27 prototype, chosen most often in K1) for agent_env v6 (T30). wide_mask / to_bgr / even are copies of heaviness.py, which stays frozen as the prototype the user judged.
even_skin(bgr, soft, core, fw, amount): amount 0..1, amount = level / 5 of style b. Shine is lowered, patches between 0.015 and 0.09 face widths are pulled towards their surroundings, fine grain gets a little blur; the mean skin L* stays where it was."""
import cv2
import numpy as np
import lab_lift
import skin_mask as sm
from skimage import color

FULL = dict(skin=1.4, shine=0.8)        # style b at level 5


def wide_mask(img, L, M):
    """soft mask for BRIGHTENING only: face + upper forehead + ears + neck. skin_mask.py stops in the middle of the forehead and at the jaw, which nobody could see at +2 but shows as an edge from about +6.
    GrabCut (colour + edges) started from the known skin, inside a head-and-neck region built from the landmarks, then a guided filter so hair edges stay soft."""
    H, W = img.shape[:2]; L = np.asarray(L, np.float64); fw = M['fw']; u = (L[17] - L[1]) / fw; v = np.array([-u[1], u[0]]); v = v if v[1] > 0 else -v
    c = (L[1] + L[17]) / 2; P = lambda x, y: c + u * x * fw + v * y * fw; chin = max(float((q - c) @ v) / fw for q in L[:33])
    poly = np.array([P(-.62, .35), P(-.62, -.35), P(-.45, -.75), P(0, -.9), P(.45, -.75), P(.62, -.35), P(.62, .35), P(.55, chin * .8), P(.5, chin + .45), P(-.5, chin + .45), P(-.55, chin * .8)]).astype(np.int32)
    reg = np.zeros((H, W), np.uint8); cv2.fillPoly(reg, [poly], 255); lab = sm.to_lab(img); p = lab[M['core']]; med = np.median(p, 0); sd = np.maximum(p.std(0), [9, 2.5, 2.5])
    d = np.abs(lab - med) / sd; like = (d[..., 1] < 3) & (d[..., 2] < 3) & (lab[..., 0] > med[0] - 32) & (reg > 0)
    k = 0.5; z = lambda a: cv2.resize(a.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    g = np.full(z(reg).shape, cv2.GC_BGD, np.uint8); g[z(reg) > 0] = cv2.GC_PR_BGD; g[z(like) > 0] = cv2.GC_PR_FGD; g[z(M['core']) > 0] = cv2.GC_FGD
    cv2.setRNGSeed(0); cv2.grabCut(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    m = ((g == cv2.GC_FGD) | ((g == cv2.GC_PR_FGD) & (z(like) > 0))).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); n, lb = cv2.connectedComponents(m); keep = np.unique(lb[z(M['core']) > 0]); m = np.isin(lb, keep[keep > 0])
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); hard = M['soft'].astype(np.float32); hard = hard[..., 0] if hard.ndim == 3 else hard
    m = cv2.ximgproc.guidedFilter(img, np.maximum(m, hard), int(0.03 * fw), 60.0); return np.clip(cv2.GaussianBlur(m, (0, 0), 0.006 * fw), 0, 1)


def to_bgr(lab): return np.clip(color.lab2rgb(lab.astype(np.float64))[..., ::-1] * 255, 0, 255).round().astype(np.uint8)


def even(lab, m, fw, s):
    """pull mid-size patches towards their surroundings, inside the mask only (masked blurs, so hair and lips do not bleed in)"""
    def nb(x, sig): return cv2.GaussianBlur(x * m[..., None], (0, 0), sig) / np.maximum(cv2.GaussianBlur(m, (0, 0), sig), 1e-3)[..., None]
    mid = nb(lab, 0.015 * fw); wide = nb(lab, 0.09 * fw); d = wide - mid
    d[..., 0] = np.sign(d[..., 0]) * np.minimum(np.abs(d[..., 0]), 6) * 0.6          # shading that models the face is large: limit how much of it is flattened
    return lab + d * (m[..., None] * s)


def even_skin(bgr, soft, core, fw, amount):
    m = np.asarray(soft, np.float32); m = m[..., 0] if m.ndim == 3 else m; skin, shine = FULL['skin'] * amount, FULL['shine'] * amount
    lab = sm.to_lab(bgr); L0 = lab[..., 0][core].mean(); nb = lambda x, sig: cv2.GaussianBlur(x * m, (0, 0), sig) / np.maximum(cv2.GaussianBlur(m, (0, 0), sig), 1e-3)
    over = np.maximum(nb(lab[..., 0], 0.008 * fw) - nb(lab[..., 0], 0.12 * fw) - 4, 0); lab[..., 0] -= over * shine * m; base = to_bgr(lab)
    out = even(sm.to_lab(base), m, fw, min(1.0, 0.9 * skin)); b = to_bgr(out); sb = cv2.bilateralFilter(b, 0, 22, 0.010 * fw); a = (m * min(0.95, 0.45 * skin))[..., None]
    out = sm.to_lab(np.clip(b * (1 - a) + sb * a, 0, 255).round().astype(np.uint8)); w = m * lab_lift.protect(base, fw)[..., 0]; L = out[..., 0]; Y = np.where(L > 8, ((L + 16) / 116) ** 3, L / 903.3); lo, hi = 0.8, 1.25
    def lift(g): y = np.minimum(g ** 3 * Y, 1); return L * (1 - w) + w * (116 * np.cbrt(y) - 16)
    for _ in range(18): g = (lo + hi) / 2; lo, hi = (g, hi) if lift(g)[core].mean() < L0 else (lo, g)
    out = out.copy(); out[..., 0] = lift(g); new = to_bgr(out); return np.where((m > 0)[..., None], new, bgr)


def split_wide(wides, softs, centres, fws):
    """group photo: every pixel of the wide masks belongs to the nearest face only, and never to another person's own skin mask"""
    if len(wides) == 1: return wides
    H, W = wides[0].shape; yy, xx = np.mgrid[:H, :W].astype(np.float32); near = np.argmin([np.hypot(xx - c[0], yy - c[1]) / f for c, f in zip(centres, fws)], 0); res = []
    for k, w in enumerate(wides):
        o = np.max([np.asarray(s, np.float32).reshape(H, W) for j, s in enumerate(softs) if j != k], 0); res.append(w * cv2.GaussianBlur((near == k).astype(np.float32), (0, 0), 0.01 * fws[k]) * (1 - o) * (o == 0))
    return res
