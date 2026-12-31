"""Lightness-only brightening (T23 method K7, used by agent_env since T24). A curve on the L channel of a Lab-mode document, shaped like an exposure gain (Y' = g^3 Y, so it passes through black):
a* and b* do not change. The layer mask is the soft skin mask, reduced on near-white pixels so highlights are not clipped. control_round.py keeps its own frozen copy of the curve."""
import os
import cv2
import numpy as np
import skin_mask as sm
from mcp_client import Mcp

XS = (0, 4, 8, 12, 16, 20, 28, 40, 56, 80, 112, 144, 176, 208)
U_MAX = 12.0        # largest lift of the mean skin L* the solver will try on the curve before it calls the target unreachable


def points(g):
    """curve points [in, out] (0..255) for slope g on L* + 16"""
    k = g ** 3

    def f(v):
        L = v / 2.55; Y = ((L + 16) / 116) ** 3 if L > 8 else L / 903.3; y = min(k * Y, 1.0)
        return int(round(2.55 * (116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y)))

    if g < 1: return [[v, f(v)] for v in XS + (240, 255)]
    top = (116 / g - 16) * 2.55                 # the input level that reaches white
    return [[v, f(v)] for v in XS if v < top - 8] + [[int(round(top)), 255]]


def protect(bgr, fw):
    """1 on normal pixels, falling to 0 where the brightest channel goes from 230 to 250"""
    m = bgr.max(axis=2).astype(np.float32)
    return cv2.GaussianBlur(np.clip((250 - m) / 20, 0, 1), (0, 0), 0.004 * fw)[..., None]


def solve(ep, base, soft, core, fw, target):
    """change the mean skin L* of `base` by `target` (may be negative). Returns (new image, info) or (None, info); info['max_reachable'] when the target cannot be reached."""
    lb = sm.to_lab(base); w = protect(base, fw) if target > 0 else 1.0; sign = 1.0 if target > 0 else -1.0
    comp = lambda v, a: np.clip(base * (1 - a) + v * a, 0, 255).round().astype(np.uint8)
    dL = lambda img: float(sm.shift(lb, sm.to_lab(img), core)[0])
    Lm = float(lb[..., 0][core].mean()); cv2.imwrite(os.path.join(ep, '_lift_base.png'), base)
    m = Mcp(ep, ep)
    try:
        def call(tool, args):
            ok, t = m.tool(tool, args)
            if not ok: raise RuntimeError(f'{tool} {args.get("id", "")}: {t[:200]}')

        call('doc_open', dict(path='_lift_base.png'))
        call('command_run', dict(id='image.mode.lab', params={}))
        call('command_run', dict(id='layer.newAdjustmentLayer.curves', params={}))
        u = target + 0.5 * sign
        for attempt in range(5):
            pts = points(1 + u / (Lm + 16))
            call('command_run', dict(id='layer.setAdjustment', params=dict(lightness=pts))); call('doc_export', dict(path='_lift.png'))
            v = cv2.imread(os.path.join(ep, '_lift.png')).astype(np.float32); got = dL(comp(v, soft * w))
            if got * sign >= target * sign or abs(u) >= U_MAX: break
            u = sign * min(U_MAX, abs(u) * 1.05 * abs(target) / max(abs(got), 0.2))
    except RuntimeError as e:
        return None, dict(detail=str(e))
    finally: m.close()
    if got * sign < target * sign - 0.3: return None, dict(max_reachable=got)
    f = 1.0
    for it in range(3):                       # the exact amount is set with the mask, no new render needed
        new = comp(v, soft * w * f); got = dL(new)
        if abs(got - target) <= 0.1 or abs(got) < 1e-3: break
        f = float(np.clip(f * target / got, 0.0, 1.0))
    return new, dict(points=pts, mask_scale=round(f, 3), mask=(soft * w * f)[..., 0])
