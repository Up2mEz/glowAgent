"""Slider face reshaping through PhotoCraft `filter.distort.displace` with a self-computed 16-bit displacement map.
Why: puppetWarp (T12b) left holes/spikes and an unpredictable dose. Here the warp is computed outside (rigid MLS, Schaefer 2006, backward mapping),
checked for fold-over (Jacobian), and PhotoCraft only resamples the image with the map.

Calibration measured on PhotoCraft 0.23.1 (phase correlation, 16-bit map, scale h%):
    output(x) = source(x + s(x)),  s = 2.56 * h/100*100 ... in px:  s_px = 2.56 * h * (v/65535 - 0.5)      (h = horizontal / vertical param, v = R for x, G for y)
i.e. scale h% gives a max offset of +-1.28*h px. Pick h so the largest needed offset fits (finer steps with smaller h).
Pins come from slider_reshape.compile_pins (moved contour points + fixed inner landmarks, outer ring and image border)."""
import numpy as np
import cv2
from slider_reshape import compile_pins

K = 2.56
GRID = 8         # the map is computed on a coarse grid (px) and upsampled bilinearly; MLS is smooth


def mls_rigid_backward(pins, W, H, alpha=1.0, grid=GRID):
    """Backward map: for every output position x return the source position f(x). Control points: output side p = pin['dst'], source side q = pin['src']."""
    p = np.array([q['dst'] for q in pins], np.float64); q = np.array([q['src'] for q in pins], np.float64)
    gx = np.arange(0, W + grid, grid, dtype=np.float64); gy = np.arange(0, H + grid, grid, dtype=np.float64)
    X, Y = np.meshgrid(gx, gy); V = np.stack([X, Y], -1).reshape(-1, 2)
    pc = p[:, 0] + 1j * p[:, 1]; qc = q[:, 0] + 1j * q[:, 1]
    out = np.empty(len(V), np.complex128)
    for s in range(0, len(V), 4096):
        vc = V[s:s + 4096, 0] + 1j * V[s:s + 4096, 1]
        d2 = np.abs(vc[:, None] - pc[None, :]) ** 2 + 1e-6
        w = d2 ** (-alpha); w /= w.sum(1, keepdims=True)
        ps = (w * pc[None]).sum(1); qs = (w * qc[None]).sum(1)
        ph = pc[None] - ps[:, None]; qh = qc[None] - qs[:, None]
        c = (w * np.conj(ph) * qh).sum(1); R = c / (np.abs(c) + 1e-12)
        out[s:s + 4096] = R * (vc - ps) + qs
    F = np.stack([out.real, out.imag], -1).reshape(len(gy), len(gx), 2)
    return F, grid


def jacobian_stats(F, grid):
    """det of d f / d x on the coarse grid. det <= 0 means fold-over (content flips), det < 1 stretches (magnifies) source, > 1 compresses."""
    dfdx = np.gradient(F, grid, axis=1); dfdy = np.gradient(F, grid, axis=0)
    det = dfdx[..., 0] * dfdy[..., 1] - dfdx[..., 1] * dfdy[..., 0]
    return det


def offsets_full(F, grid, W, H):
    """Source offset s(x) = f(x) - x per output pixel, as float32 (H, W, 2)."""
    gx = np.arange(F.shape[1]) * grid; gy = np.arange(F.shape[0]) * grid
    S = F.copy(); S[..., 0] -= gx[None]; S[..., 1] -= gy[:, None]
    S = cv2.resize(S.astype(np.float32), (F.shape[1] * grid, F.shape[0] * grid), interpolation=cv2.INTER_LINEAR)
    return S[:H, :W]


def encode_map(S, h=None):
    """16-bit BGR PNG array (R = x offset, G = y offset) + the displace scale h to use. h chosen so that max |offset| uses ~90% of the range."""
    m = float(np.abs(S).max())
    if h is None: h = max(1.0, np.ceil(m / (1.28 * 0.9) * 10) / 10.0)
    h = float(min(h, 999.0))
    rng = 1.28 * h
    v = np.clip(0.5 + S / (2 * rng), 0, 1)
    out = np.full(S.shape[:2] + (3,), 32768, np.uint16)
    out[..., 2] = np.round(v[..., 0] * 65535).astype(np.uint16)
    out[..., 1] = np.round(v[..., 1] * 65535).astype(np.uint16)
    return out, h


def build(L, W, H, face_width=0.0, jaw_width=0.0, chin_length=0.0, safe_det=None, alpha=1.0, smooth=0.0):
    """Returns dict(S, map16, h, info). safe_det: if set, reduce the slider strength by bisection until min Jacobian det >= safe_det (None = no check)."""
    kw = dict(face_width=face_width, jaw_width=jaw_width, chin_length=chin_length)
    scale = 1.0; tried = []
    while True:
        pins, info = compile_pins(L, W, H, **{k: v * scale for k, v in kw.items()})
        F, g = mls_rigid_backward(pins, W, H, alpha)
        det = jacobian_stats(F, g); mind = float(det.min()); tried.append((round(scale, 3), round(mind, 3)))
        if safe_det is None or mind >= safe_det or scale < 0.1: break
        scale *= 0.85
    S = offsets_full(F, g, W, H)
    if smooth > 0:      # optional Gaussian smoothing of the offset field, sigma = smooth * face width (px)
        S = cv2.GaussianBlur(S, (0, 0), smooth * info['face_width_px'])
    m16, h = encode_map(S)
    return dict(S=S, map16=m16, h=h, info=dict(info, min_det=mind, frac_det_lt0=float((det <= 0).mean()), frac_det_lt03=float((det < 0.3).mean()),
                                               applied_scale=scale, max_offset_px=float(np.abs(S).max()), tried=tried))


def apply_cv(img, S):
    """Reference warp with the same offsets (output(x) = source(x + s(x))), bilinear, edge clamp; used to verify PhotoCraft's result."""
    H, W = img.shape[:2]
    mx, my = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img, mx + S[..., 0], my + S[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
