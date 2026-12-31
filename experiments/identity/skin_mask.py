"""Skin mask, ITA proxy band and skin metrics for the skin experiments (T13). Models: SCRFD + InsightFace 2d106det (research use only). No labels: bands are an ITA PROXY, lighting-confounded.

skin_mask(img, L106) -> dict(soft float32 [0,1] mask, hard bool mask, core bool mask (eroded), fw)
  region = hull(33 contour points + 3 forehead points) shrunk a bit; then a per-image colour model (robust median / covariance of L*,a*,b* in the inner region) removes
  eyes, brows, lips, hair, nostrils and deep shadow.
ita(img, M): Individual Typology Angle = atan((L*-50)/b*) in degrees (Chardon 1991), medians over the mask; bands: >55 very light, 41..55 light, 28..41 intermediate, 10..28 tan, -30..10 brown, <-30 dark.
metrics: skin shift in CIELAB, texture (high-frequency std of L* in the mask), blemish count (a* blobs), all inside the mask of the ORIGINAL image."""
import cv2
import numpy as np
from skimage import color

CONTOUR = list(range(33))
# 2d106det groups (checked by plotting): eyes 33-42 / 87-96, brows 43-51 / 97-105, nose 72-86, mouth 52-71


def to_lab(img_bgr):
    return color.rgb2lab(img_bgr[..., ::-1].astype(np.float32) / 255.0).astype(np.float32)


def skin_mask(img, L, feather=0.012, fill_holes=0.0):
    """fill_holes: if > 0, holes of the colour-model mask smaller than a disc of radius fill_holes*fw are filled BEFORE the landmark exclusions (strong red spots are outside the skin colour
    model, so on an image that has acne the mask would have holes exactly at the spots and the detector would never see them). Default 0 = old behaviour (T13/T14 numbers use it)."""
    H, W = img.shape[:2]
    L = np.asarray(L, np.float64); fw = float(np.linalg.norm(L[1] - L[17]))
    u = (L[17] - L[1]) / fw; v = np.array([-u[1], u[0]]); v = v if v[1] > 0 else -v
    top = (L[1] + L[17]) / 2 - v * 0.42 * fw
    pts = np.vstack([L[:33], L[1] - v * 0.32 * fw, L[17] - v * 0.32 * fw, top])
    region = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(region, cv2.convexHull(pts.astype(np.int32)), 255)
    k = max(3, int(0.03 * fw) | 1); region = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    inner = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.18 * fw) | 1, int(0.18 * fw) | 1)))
    lab = to_lab(img)
    seed = lab[inner > 0]
    if len(seed) < 200: seed = lab[region > 0]
    med = np.median(seed, 0)
    for _ in range(2):      # trimmed estimate of the skin colour distribution (a*, b*), ignores lips / eyes / brows in the seed
        d = seed[:, 1:] - med[1:]; keep = np.abs(d).max(1) < 12
        if keep.sum() > 100: med = np.median(seed[keep], 0); seed = seed[keep] if keep.sum() > 0.3 * len(seed) else seed
    sd = np.maximum(seed.std(0), [4.0, 1.5, 1.5])
    ab = (lab[..., 1:] - med[1:]) / sd[1:]; chroma_ok = (np.abs(ab) < 3.0).all(-1)
    light_ok = (lab[..., 0] > med[0] - 38) & (lab[..., 0] < med[0] + 30)
    m = (region > 0) & chroma_ok & light_ok
    m = m.astype(np.uint8) * 255
    if fill_holes > 0:
        inv = (m == 0).astype(np.uint8); n_, lb_, st_, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        lim = np.pi * (fill_holes * fw) ** 2
        for j in range(1, n_):
            x_, y_, w_, h_, a_ = st_[j]
            if a_ < lim and x_ > 0 and y_ > 0 and x_ + w_ < W and y_ + h_ < H and (region[lb_ == j] > 0).all(): m[lb_ == j] = 255
    for idxs, grow in ((list(range(33, 43)), 0.05), (list(range(87, 97)), 0.05), (list(range(43, 52)), 0.035), (list(range(97, 106)), 0.035), (list(range(52, 72)), 0.045), (list(range(76, 86)), 0.02)):
        ex = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(ex, cv2.convexHull(L[idxs].astype(np.int32)), 255)
        g = int(grow * fw) | 1; m[cv2.dilate(ex, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g))) > 0] = 0    # eyes, brows, mouth, nostrils are not skin to retouch
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.02 * fw) | 1, int(0.02 * fw) | 1)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        keep_ids = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.004 * fw * fw]
        m = np.isin(lbl, keep_ids).astype(np.uint8) * 255
    hard = m > 0
    core = cv2.erode(m, np.ones((5, 5), np.uint8), iterations=2) > 0
    sig = max(1.0, feather * fw)
    soft = np.clip(cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0, (0, 0), sig), 0, 1)
    return dict(soft=soft, hard=hard, core=core, fw=fw, skin_lab_median=med)


def ita_band(L_med, b_med):
    ita = float(np.degrees(np.arctan2(L_med - 50.0, b_med)))
    band = 'very_light' if ita > 55 else 'light' if ita > 41 else 'intermediate' if ita > 28 else 'tan' if ita > 10 else 'brown' if ita > -30 else 'dark'
    return ita, band


def ita(img, M):
    lab = to_lab(img); p = lab[M.get('core') if isinstance(M, dict) else M]
    return ita_band(float(np.median(p[:, 0])), float(np.median(p[:, 2])))


def texture(lab, mask, fw):
    """High-frequency std of L* inside mask: L* minus its Gaussian blur (sigma = 0.012 * fw)."""
    s = max(1.0, 0.012 * fw); Lc = lab[..., 0]; hp = Lc - cv2.GaussianBlur(Lc, (0, 0), s)
    return float(hp[mask].std())


_LIN = np.where(np.arange(256) / 255 <= 0.04045, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def texture_kept(bgr0, bgr1, core, fw):
    """M4 of metric_gate.py (T21), used by the agent loop since T26: how much of the ORIGINAL skin detail is still there, cov(before, after) / max(var before, var after) on a band-pass of log luminance.
    1 = all kept, 0 = none. Blur lowers it, added noise or sharpening does not raise it, brightening leaves it near 1. metric_gate.py keeps its own frozen copy; t26_texture_check.py checks that both agree."""
    ys, xs = np.nonzero(core); cr = (slice(max(0, ys.min() - 40), ys.max() + 40), slice(max(0, xs.min() - 40), xs.max() + 40)); c = core[cr]; s = max(1.0, 0.012 * fw)

    def band(bgr):
        lin = _LIN[bgr[cr]]; y = np.log(0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2] + 1e-3)
        v = (cv2.GaussianBlur(y, (0, 0), max(0.8, 0.002 * fw)) - cv2.GaussianBlur(y, (0, 0), s))[c]; return v - v.mean()
    a, b = band(bgr0), band(bgr1); return float((a * b).mean() / max((a * a).mean(), (b * b).mean()))


def blemishes(lab, mask, fw, thr=3.0):
    """Count red blobs (a* local peaks) inside mask: DoG of a* computed by normalised convolution (only skin pixels contribute, so lips / eyes / hair next to the mask
    do not leak in), mask eroded by 0.03 fw, threshold thr in a* units, non-maximum suppression within 0.02 fw. Proxy for acne / redness spots; not validated against labels."""
    k = int(0.03 * fw) | 1; inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    m = mask.astype(np.float32); a = lab[..., 1]; s1 = max(1.0, 0.006 * fw); s2 = 4.0 * s1

    def nblur(s): return cv2.GaussianBlur(a * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
    dog = np.where(inner, nblur(s1) - nblur(s2), 0).astype(np.float32)
    r = int(max(2, 0.02 * fw)); mx = cv2.dilate(dog, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    pk = (dog >= mx) & (dog > thr)
    n, _, _, cen = cv2.connectedComponentsWithStats(pk.astype(np.uint8))
    return max(0, n - 1), [tuple(map(float, c)) for c in cen[1:]], dog


def shift(lab0, lab1, mask):
    d = (lab1 - lab0)[mask]
    return float(d[:, 0].mean()), float(d[:, 1].mean()), float(d[:, 2].mean())
