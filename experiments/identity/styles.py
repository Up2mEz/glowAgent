"""T32 (2026-12-30): skin styles as ONE parametric engine. Every style is the same 6 numbers, so a style can be tuned by a person, by an agent, or learned from picks (style_page.py). No generative model.
Order of operations and the PhotoCraft layer each one becomes (all masks are the person's own):
  1 pixels  even, soft            pixel layer (patches evened, fine grain softened)                                    baked, opacity editable
  2 burn    matte, depth          Curves layer that darkens, painted in by a mask                                      fully editable  } the "two curves" dodge-and-burn of retouching guides
  3 dodge   dewy, depth, glow     Curves layer that lightens, painted in by a mask                                     fully editable  }
  4 tone    bright, chroma, rosy, warm   Curves layer on L, a, b with the wide mask (forehead, ears, neck; lips keep their colour)   fully editable
What the sources gave (operations and direction; the NUMBERS are my starting points until the user has picked):
  two curves + masks: zcool/bilibili commercial-portrait guides (search snippet) and digitalcameraworld; fair skin = less orange/red/yellow saturation with more luminance: giggster.com/guide/retouching/white-skin-effect;
  dark skin turns ashy when it loses warmth or saturation, keep highlights, add depth: retouch4.me dark-skin workflow, honeybook.com how-to-edit-melanated-skin; airy Japanese look = low contrast, lifted lightness, orange lightness up: kikinote.net/97698 (snippet).
Rule for everyone, not a special case for dark skin: `keep` = 1 lets chroma grow with lightness (C/L constant), because a skin that gets lighter at the same chroma looks greyer, and the darker the skin the more so."""
import json, os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lab_lift
import skin_even as se
import skin_mask as sm

# The 6 numbers a person, the agent and the learner all use. Everything else is a constant of the style (rosy, warm, glow, keep).
KNOBS = ('bright', 'chroma', 'tint', 'sheen', 'smooth', 'depth')
BOUNDS = dict(bright=(0, 16), chroma=(-.35, .35), tint=(-1, 1), sheen=(-1, 1), smooth=(0, 1), depth=(-1, 1))
#   bright  target change of the mean skin L*          chroma  share of skin colourfulness added or removed       tint    -1 pinker .. +1 more golden, measured from the style's own tint
#   sheen   -1 matte .. +1 dewy                        smooth  0 .. .5 evens patches only, above .5 also softens grain    depth   -1 flat light .. +1 stronger light and shadow on the face
STYLES = {
    'natural':   dict(bright=6, chroma=0, tint=0, sheen=-.6, smooth=.75, depth=0, rosy=0, warm=0, glow=0, keep=0),             # K1 winner b, about level 4
    'glass':     dict(bright=5, chroma=-.04, tint=0, sheen=1.0, smooth=.75, depth=.25, rosy=.4, warm=-.5, glow=0, keep=1),       # dewy "glass" skin: light on the high planes
    'porcelain': dict(bright=12, chroma=-.17, tint=0, sheen=-.5, smooth=.38, depth=-.20, rosy=.8, warm=-1.0, glow=.15, keep=1),  # fair Douyin look: light, cool, soft
    'airy':      dict(bright=8, chroma=-.05, tint=0, sheen=-.55, smooth=.35, depth=-.40, rosy=2.0, warm=.5, glow=.15, keep=1),    # light Japanese look: flat light, rosy
    'golden':    dict(bright=2, chroma=.08, tint=0, sheen=.5, smooth=.65, depth=.60, rosy=.8, warm=2.8, glow=0, keep=1),         # warm sun-lit glow
    'editorial': dict(bright=0, chroma=-.15, tint=0, sheen=-1.0, smooth=.50, depth=1.0, rosy=0, warm=0, glow=0, keep=1)}         # magazine: shape, matte, real texture, not lighter
HEADROOM = (0.35, 88.0)      # a face can take at most 0.35 x (88 - its L*) of brightening: light faces run out of room first. Same rule for everyone.


TASTE = os.path.join(HERE, 'style_taste.json')      # what a person picked on the page (written by `style_page.py apply`): {style: [[skin L*, {6 numbers}], ...]}. No file = the presets above.
NONE = dict(bright=0, chroma=0, tint=0, sheen=0, smooth=0, depth=0, rosy=0, warm=0, glow=0, keep=0)      # style 'none': only what `adjust` asks for; keep 0 = brightening leaves a* and b* alone


def base(style, L0=None):
    """numbers of a style for a face with mean skin lightness L0: the learned ones if a person has picked, otherwise the preset"""
    p = dict(NONE if style == 'none' else STYLES[style])
    if L0 is not None and style != 'none' and os.path.exists(TASTE):
        t = json.load(open(TASTE, encoding='utf-8')).get('styles', {}).get(style)
        if t: xs = [r[0] for r in t]; p.update({k: float(np.interp(L0, xs, [r[1][k] for r in t])) for k in KNOBS})
    return p


def knobs(style, amount=1.0, adjust=None, L0=None):
    """the 6 numbers of a style (plus its constants) at `amount` (0 = untouched, 1 = the style), with optional changes added on top and kept in bounds"""
    p = {k: v * (1 if k == 'keep' else amount) for k, v in base(style, L0).items()}
    for k, v in (adjust or {}).items(): p[k] = float(np.clip(p[k] + v, *BOUNDS[k]))
    return p


def scaled(style, amount=1.0, adjust=None, L0=None): return expand(knobs(style, amount, adjust, L0))


def expand(p):
    """6 numbers -> the inner parameters of the layers"""
    t = p['tint']; return dict(even=min(1.0, p['smooth'] / .5), soft=max(0.0, (p['smooth'] - .5) / .5) * .7, matte=max(0.0, -p['sheen']), dewy=max(0.0, p['sheen']), depth=p['depth'], glow=p['glow'], bright=p['bright'], chroma=p['chroma'],
                                rosy=p['rosy'] - 1.2 * t, warm=p['warm'] + 3.5 * t, keep=p['keep'])


def blur(x, s):
    """Gaussian blur; large ones on a reduced copy (same result for our purpose, much faster)"""
    k = int(max(1, s // 5))
    if k == 1: return cv2.GaussianBlur(x, (0, 0), s)
    H, W = x.shape[:2]; return cv2.resize(cv2.GaussianBlur(cv2.resize(x, (max(2, W // k), max(2, H // k)), interpolation=cv2.INTER_AREA), (0, 0), s / k), (W, H), interpolation=cv2.INTER_LINEAR)


def part(shape, L, fw, idx, grow):
    m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [cv2.convexHull(np.asarray(L[idx], np.float32)).astype(np.int32)], 255); g = int(grow * fw) | 1; return cv2.GaussianBlur(cv2.dilate(m, np.ones((g, g), np.uint8)).astype(np.float32) / 255, (0, 0), 0.010 * fw)


def clean_wide(w, m, l, L, fw):
    """T34: two corrections of the wide mask (found by looking at the Hawai'i faces). It is built from colour, so (1) a shiny spot on the forehead or nose is not skin-coloured and was left out: the skin around it changed and the spot stayed behind as a mauve patch;
    (2) a dark fringe can be as brown as the skin and was let in: warm styles dyed it orange. l = L* of the picture. Both rules compare with the person's own skin nearby, no fixed lightness. Light or dyed hair that is not darker than the skin is not caught."""
    near = lambda k: blur(l * k, .15 * fw) / np.maximum(blur(k, .15 * fw), 1e-4); f = blur(l, .006 * fw); H, W = l.shape; u = (L[17] - L[1]) / fw; v = np.array([-u[1], u[0]]); v = v if v[1] > 0 else -v; odd = lambda k: np.ones((int(k * fw) | 1,) * 2, np.uint8)
    def hull(*ids): z = np.zeros((H, W), np.uint8); [cv2.fillPoly(z, [cv2.convexHull(np.asarray(L[i], np.float32)).astype(np.int32)], 1) for i in ids]; return z
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); c = L[43:52].mean(0) / 2 + L[97:106].mean(0) / 2; up = np.clip(-((x - c[0]) * v[0] + (y - c[1]) * v[1]) / (.06 * fw) + .5, 0, 1)            # 1 above the brows, 0 below: shadows of the face itself are not hair
    parts = cv2.dilate(hull(np.r_[33:43], np.r_[87:97], np.r_[43:52], np.r_[97:106], np.r_[52:72]), odd(.05)); zone = ((up > .5) | (cv2.erode(hull(np.r_[0:33]), odd(.04)) > 0)) & (parts == 0)      # eyes, brows and mouth are holes on purpose; the background next to the jaw is not a hole
    dark = lambda ref: np.clip((.72 - f / np.maximum(ref, 1)) / .20, 0, 1) * up; hair = dark(near(m)); ref = near(m * (1 - hair)); hair = dark(ref)            # twice: strands over the forehead must not count as the skin they are compared with
    n, lb, sz, _ = cv2.connectedComponentsWithStats(((w < .85) & (f > ref)).astype(np.uint8)); fill = np.zeros((H, W), np.float32)
    for j in np.unique(lb[zone & (lb > 0)]):
        if 9 < sz[j, 4] < .04 * fw * fw:            # the background is one big area, a shiny spot is small and lies in skin
            x0, y0, a, b = sz[j, :4]; q = 3; cr = (slice(max(0, y0 - q), y0 + b + q), slice(max(0, x0 - q), x0 + a + q)); one = (lb[cr] == j).astype(np.uint8); ring = (cv2.dilate(one, np.ones((5, 5), np.uint8)) > 0) & (one == 0)
            if (w[cr][ring] > .7).mean() >= .4: fill[cr][one > 0] = 1
    w = np.maximum(w, blur(cv2.dilate(fill * zone, odd(.02)), .006 * fw)); return w * (1 - blur(hair, .004 * fw)), hair


def maps(bgr, soft, wide, core, fw, L):
    """everything that does not depend on the 6 numbers: computed once per picture and person"""
    m = np.asarray(soft, np.float32); m = m[..., 0] if m.ndim == 3 else m; w = np.asarray(wide, np.float32); w = w[..., 0] if w.ndim == 3 else w; I = sm.to_lab(bgr).astype(np.float32); den = {}
    w, hair = clean_wide(w, m, I[..., 0], np.asarray(L, np.float32), fw); m = m * (1 - hair)      # a fringe is not retouched either
    lips = part(bgr.shape, L, fw, np.arange(52, 72), .012); brows = np.maximum(part(bgr.shape, L, fw, np.arange(43, 52), .02), part(bgr.shape, L, fw, np.arange(97, 106), .02)); w = w * (1 - .85 * brows)      # brows stay as dark as they were
    def nb(x, s):
        if s not in den: den[s] = np.maximum(blur(m, s * fw), 1e-3)
        return blur(x * (m if x.ndim == 2 else m[..., None]), s * fw) / (den[s] if x.ndim == 2 else den[s][..., None])
    white = np.clip((bgr.max(axis=2).astype(np.float32) - 225) / 30, 0, 1); white = cv2.GaussianBlur(white, (0, 0), .004 * fw)          # 1 where a colour channel is (nearly) burnt out
    a, b_, big = nb(I, .015), nb(I, .09), nb(I[..., 0], .14); d = b_ - a; d[..., 0] = np.sign(d[..., 0]) * np.minimum(np.abs(d[..., 0]), 6) * .6; E = I + d * m[..., None]
    wide_ab = nb(I[..., 1:], .12); E[..., 1:] += (np.maximum(white, 0) * m)[..., None] * .8 * (wide_ab - E[..., 1:])                  # burnt spots have lost their colour: give back the colour of the skin around them
    b = se.to_bgr(E); S = sm.to_lab(np.clip(b * (1 - m[..., None]) + cv2.bilateralFilter(b, 0, 26, 0.012 * fw) * m[..., None], 0, 255).round().astype(np.uint8)).astype(np.float32); E[m <= 0] = I[m <= 0]; S[m <= 0] = I[m <= 0]
    l = E[..., 0]; fine, mid = nb(l, .008), nb(l, .035)
    shine = np.maximum(fine - nb(l, .12) - 4, 0) * m                                   # hot spots: what `matte` takes away
    hi = np.clip((mid - big - .5) / 8, 0, 1) * np.clip((98 - fine) / 8, 0, 1); dew = cv2.GaussianBlur(hi, (0, 0), .008 * fw) * 12 * m       # planes that already catch light: `dewy` lifts them, up to +12 L*
    rel = np.clip(nb(l, .05) - nb(l, .30), -14, 14) * m;                                           # light and shadow that model the face: `depth` strengthens or flattens it
    bl = blur(l, .025 * fw); glo = np.maximum(bl - l, 0) * .8 * w                       # bloom: lifts small dark detail towards its surroundings
    return dict(I=I, E=E, S=S, shine=shine, dew=dew, rel=rel, glo=glo, w=w, wc=w * (1 - lips), core=core, m=m, L0=float(I[..., 0][core].mean()), fw=fw)


def solve(M, p):
    """numbers -> layer recipe (arrays + curve points). Pure function of the maps."""
    P = M['I'] + p['even'] * (M['E'] - M['I']) + p['soft'] * (M['S'] - M['E']); d = -p['matte'] * M['shine'] + p['dewy'] * M['dew'] + .55 * p['depth'] * M['rel'] + p['glow'] * M['glo']
    c = M['core']; L1 = np.clip(P[..., 0] + d, 0, 100); want = M['L0'] + min(p['bright'], max(0.0, HEADROOM[0] * (HEADROOM[1] - M['L0']))); w = M['w']; lo, hi = .7, 2.2; l, wc = L1[c], w[c]
    for _ in range(20):
        g = (lo + hi) / 2; f = gain(l, g); lo, hi = (g, hi) if (l + wc * (f - l)).mean() < want else (lo, g)
    r = (want + 16) / (M['L0'] + 16); s = (1 + p['chroma']) * r ** p['keep']; return dict(P=P, d=d, g=g, s=float(s), rosy=p['rosy'], warm=p['warm'], want=want)


def gain(L, g):
    """L -> 100 (1 - (1 - L/100)^g): slope g near black, 100 stays 100, strictly rising. The older tools kept near-white pixels out with a mask; on light faces that left grey patches once the skin around them was lifted."""
    return 100 * (1 - np.power(np.clip(1 - np.asarray(L, np.float32) / 100, 0, 1), g))


def compose(M, q):
    """the picture the layers should give (float Lab)"""
    out = q['P'].copy(); L1 = np.clip(out[..., 0] + q['d'], 0, 100); out[..., 0] = L1 + M['w'] * (gain(L1, q['g']) - L1); k = M['wc']
    out[..., 1] += k * (out[..., 1] * (q['s'] - 1) + q['rosy']); out[..., 2] += k * (out[..., 2] * (q['s'] - 1) + q['warm']); return out


def render(M, p): return se.to_bgr(compose(M, solve(M, p)))


def dev(i):
    """development photo (photo_source.py: age-checked FFHQ, reviewed Commons photos, London Set) with its masks; the slow face analysis is kept in _t32/ (local only, never shared)"""
    import heaviness as hv, photo_source as ps
    f = os.path.join(HERE, '_t32', i + '.npz'); os.makedirs(os.path.dirname(f), exist_ok=True); img = ps.load(i)      # refuses FFHQ ids whose age nobody has checked
    if not os.path.exists(f):
        import agent_env as ae
        from landmarks106 import landmarks106
        d = ae.largest(ae.af.detect_padded(img)); L = landmarks106(img, d['box']); MM = sm.skin_mask(img, L, fill_holes=0.05); so = MM['soft']; np.savez(f, soft=(so[..., 0] if so.ndim == 3 else so).astype(np.float32), wide=hv.wide_mask(img, L, MM).astype(np.float32), core=MM['core'], fw=MM['fw'], L=L, kps=d['kps'])
    z = np.load(f); return img, {k: z[k] for k in z.files}


def crop(L, n=1024):
    y, x = L.min(0)[1], L.min(0)[0]; Y, X = L.max(0)[1], L.max(0)[0]; h = Y - y; y0 = int(max(0, y - .45 * h)); y1 = int(min(n, Y + .12 * h)); x0 = int(max(0, min(n - (y1 - y0), (x + X) / 2 - (y1 - y0) / 2))); return slice(y0, y1), slice(x0, x0 + y1 - y0)


def row(a):
    i, z, scores = a; import time; cv2.setNumThreads(2); img, d = dev(i); t = time.time(); M = maps(img, d['soft'], d['wide'], d['core'], float(d['fw']), d['L']); fs = [img] + [render(M, scaled(s)) for s in STYLES]; t = time.time() - t; c = d['core']; A = sm.to_lab(img)[c].mean(0); out = [i, 'L0 %.1f' % M['L0'], '%.1fs' % t]
    for s, f in zip(STYLES, fs[1:]):
        b = sm.to_lab(f)[c].mean(0) - A; out.append(f'{s}: {b[0]:+.1f} {b[1]:+.1f} {b[2]:+.1f}' + (f" tex {sm.texture_kept(img, f, c, float(d['fw'])):.2f}" if scores else ''))
    return ' | '.join(out), np.hstack([cv2.resize(f[crop(d['L'])], (z, z), interpolation=cv2.INTER_AREA) for f in fs])


if __name__ == '__main__':       # python styles.py sheet out.jpg [ids] [size]
    from multiprocessing import Pool
    ids = sys.argv[3].split(','); z = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    with Pool(min(3, len(ids))) as p: rs = p.map(row, [(i, z, True) for i in ids], chunksize=1)
    for t, _ in rs: print(t)
    cv2.imwrite(sys.argv[2], np.vstack([r for _, r in rs]), [cv2.IMWRITE_JPEG_QUALITY, 90])
