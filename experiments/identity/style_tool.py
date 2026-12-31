"""T32: turns a style (styles.py) into editable PhotoCraft layers for one person. Used by agent_env v7 (`style`) and by t32_check.py.
Layers, bottom to top: 1 pixels (evened skin) - 2 burn curve + mask - 3 dodge curve + mask - 4 light curve on L + wide mask - 5 colour curves on a, b + wide mask without the lips. A layer that would do nothing is left out."""
import os
import cv2
import numpy as np
import skin_even as se
import skin_mask as sm
import styles as st

CAPS_V7 = dict(DL_CAP=13.0, DA_CAP=5.0, DB_CAP=8.0, TEX_KEEP_MIN=0.70, COS_MIN=0.86)
# A style changes colour on purpose, so the colour limits are outer fences here (the presets reach dL 12, da 3.7, db 5.3 on the development photos), not the "colour must not move" rule of v6, which style `natural` still follows by construction.
# Texture 0.70 = 1st percentile of 100 professional retouches (T21). Identity as in v6. All provisional until the user has judged the styles.


def off(v, up):
    """a straight curve that adds v L* (up) or takes v L* away, as [in, out] points 0..255"""
    d = int(round(v * 2.55)); return [[0, d], [255 - d, 255]] if up else [[d, 0], [255, 255 - d]]


def ab(s, add):
    """curve for a* or b*: out = in * s + add, zero at 128"""
    lo = max(-128.0, (-128 - add) / s); hi = min(127.0, (127 - add) / s); return [[int(round(128 + x)), int(np.clip(round(128 + x * s + add), 0, 255))] for x in (np.ceil(lo), 0, np.floor(hi))]


def share(s, rosy, warm):
    """curve points are whole numbers, so a colour shift below 1 unit would vanish: use a stronger curve through a lighter mask, at the share where the rounded points come closest to what is wanted"""
    def err(m): z = 1 + (s - 1) / m; return sum(m * abs(round(x * z + c / m) - (x * z + c / m)) for c in (rosy, warm) for x in (0, 12, 24)) if .3 < z < 2 else 9
    return min((round(.3 + .05 * i, 2) for i in range(15)), key=lambda m: (round(err(m), 2), -m))


def layers(M, q, soft, ep, tag, k):
    """layer recipe for layer_export.py; writes the helper pictures into the episode folder"""
    res = []; P = q['P']; L = np.clip(P[..., 0], 0, 100); s8 = lambda x: np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)

    def save(kind, img): f = f'_{kind}_{tag}_{k}.png'; cv2.imwrite(os.path.join(ep, f), img); return f

    def curve(label, mask, **pts):
        if mask.max() > 0: res.append(dict(kind='curve', label=label, curves=pts, mask_file=save('s' + label, mask), person=k))
    if np.abs(P - M['I']).max() > 0.2:
        m = np.asarray(soft, np.float32); m = m[..., 0] if m.ndim == 3 else m; res.append(dict(kind='even', pixel_file=save('spix', se.to_bgr(P)), mask_file=save('spm', (m > 0).astype(np.uint8) * 255), person=k))
    for label, d, room, up in (('burn', -np.minimum(q['d'], 0), L, False), ('dodge', np.maximum(q['d'], 0), 100 - L, True)):
        d = np.minimum(d, room); top = float(np.ceil(d.max()))
        if d.max() > 0.4: curve(label, s8(d / np.maximum(np.minimum(top, room), 0.5)), lightness=off(top, up))
    if abs(q['g'] - 1) > 0.003: xs = [0, 16, 32, 52, 76, 102, 128, 153, 178, 204, 230, 255]; curve('light', s8(M['w']), lightness=[[x, int(round(2.55 * float(st.gain(x / 2.55, q['g']))))] for x in xs])
    if abs(q['s'] - 1) > 0.004 or abs(q['rosy']) > 0.2 or abs(q['warm']) > 0.2: 
        m = share(q['s'], q['rosy'], q['warm']); curve('colour', s8(M['wc'] * m), a=ab(1 + (q['s'] - 1) / m, q['rosy'] / m), b=ab(1 + (q['s'] - 1) / m, q['warm'] / m))
    return res


def make(bgr, person, ep, tag, k, name, amount=1.0, adjust=None):
    """person: soft, wide, core, fw, L. Returns (numpy picture, recipe, info)"""
    M = st.maps(bgr, person.soft, person.wide, person.core, person.fw, person.L); L0 = M['L0']; kn = st.knobs(name, amount, adjust, L0); q = st.solve(M, st.expand(kn))
    return se.to_bgr(st.compose(M, q)), layers(M, q, person.soft, ep, tag, k), dict(numbers={x: round(kn[x], 3) for x in st.KNOBS}, target_dL=round(q['want'] - L0, 2), skin_L=round(L0, 1))


def suggest(base, people, name, amount, adjust, grain_only, fits):
    """the strongest lighter version of a refused call that stays inside the limits for all of `people`, found by trying. Returns (arguments to change, what it means) or None"""
    Ms = [(p, st.maps(base, p.soft, p.wide, p.core, p.fw, p.L)) for p in people]

    def good(a, adj): return all(fits(p.metrics(se.to_bgr(st.compose(M, st.solve(M, st.scaled(name, a, adj, M['L0'])))))) for p, M in Ms)
    if grain_only:
        sm0 = max(st.knobs(name, amount, adjust, M['L0'])['smooth'] for _, M in Ms)
        for f in (.6, .3, 0):
            adj = {**adjust, 'smooth': round(float(adjust.get('smooth', 0)) - sm0 * (1 - f), 2)}
            if good(amount, adj): return dict(adjust=adj), 'only the skin grain was too low: less smoothing, everything else as you asked'
    for f in (.8, .6, .4, .2):
        a, adj = round(amount * f, 2), {k: round(v * f, 2) for k, v in adjust.items()}
        if good(a, adj): return dict(amount=a, adjust=adj), 'the same look, lighter'
    return None
