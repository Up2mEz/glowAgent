"""T27 (2026-12-24): how heavy must an edit be before the user sees it and likes it? PROTOTYPE renders in numpy (NOT PhotoCraft layers, NOT agent output). ZERO API calls.
Why: the user looked at +3 and +5 L* edits and saw almost no change, while the agent's budget (DL_CAP 3.5, texture floor from professional retouches that hardly change the face) keeps it at about +2.
Two controls:
  bright : target change of the mean skin L* (same L-only curve as lab_lift.py, a* and b* kept, near-white pixels protected)
  skin   : 0..2.2. (a) evens skin tone: patches between 0.015 and 0.09 face widths (redness, blotches, bags) are pulled towards their surroundings, fine texture is NOT touched; (b) a little blur of fine detail
Usage: python heaviness.py sheet <out.jpg> [ids]    contact sheet      python heaviness.py page | redo a    data/heaviness_pick/ (local only, FFHQ faces)"""
import json, os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import agent_env as ae
import lab_lift
import metric_gate as mg
import skin_mask as sm
from landmarks106 import landmarks106
from skimage import color


def load(i):
    bad = mg.unchecked_ids(); assert bad and i not in bad, i
    img = cv2.imread(os.path.join(mg.FFHQ, 'images', i + '.png')); d = ae.largest(ae.af.detect_padded(img)); L = landmarks106(img, d['box']); M = sm.skin_mask(img, L, fill_holes=0.05); M['wide'] = wide_mask(img, L, M)
    return img, M, d['kps']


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


# Style recipes at full heaviness (level 5); level h uses h/5 of every number. MY starting values, to be replaced by what people pick. Which operations belong to a style comes from tutorials, the numbers do not:
#   evening colour patches + mid-size dodge and burn (163.com neutral-gray article, digitalcameraworld), hot-spot repair (slrlounge), texture kept (both). Lower orange saturation with higher luminance for fair skin: search snippets only.
STYLES = {'a': dict(skin=2.2, bright=0.0, shine=0.8, chroma=0.0, glow=0.0),        # even skin, not lighter
          'b': dict(skin=1.4, bright=8.0, shine=0.8, chroma=0.0, glow=0.0),        # healthy natural ("Korean")
          'c': dict(skin=2.2, bright=16.0, shine=0.4, chroma=0.22, glow=0.35)}     # fair, soft ("Douyin")


def style(img, M, name, h):
    """one style at heaviness h (0..5)"""
    q = {k: v * h / 5 for k, v in STYLES[name].items()}; fw = M['fw']; m = M['soft'].astype(np.float32); m = m[..., 0] if m.ndim == 3 else m; base = img
    if h == 0: return img.copy()
    if q['shine'] > 0:
        lab = sm.to_lab(img); nb = lambda x, sig: cv2.GaussianBlur(x * m, (0, 0), sig) / np.maximum(cv2.GaussianBlur(m, (0, 0), sig), 1e-3)
        over = np.maximum(nb(lab[..., 0], 0.008 * fw) - nb(lab[..., 0], 0.12 * fw) - 4, 0); lab[..., 0] -= over * q['shine'] * m; base = to_bgr(lab)
    out = render(base, M, q['bright'], q['skin'], ref=img)
    if q['chroma'] or q['glow']:
        lab = sm.to_lab(out); w = M['wide'][..., None]; lab[..., 1:] *= 1 - q['chroma'] * w
        if q['glow']: L = lab[..., 0]; b = cv2.GaussianBlur(L, (0, 0), 0.025 * fw); lab[..., 0] = L + w[..., 0] * q['glow'] * (np.maximum(b, L) - L) + w[..., 0] * q['glow'] * 0.35 * (b - L)
        out = to_bgr(lab)
    return out


def render(img, M, bright, skin, ref=None):
    fw = M['fw']; m = M['soft'].astype(np.float32); m = m[..., 0] if m.ndim == 3 else m; lab = sm.to_lab(img); L0 = (lab if ref is None else sm.to_lab(ref))[..., 0][M['core']].mean(); out = lab.copy()
    if skin > 0:
        out = even(out, m, fw, min(1.0, 0.9 * skin)); b = to_bgr(out); sb = cv2.bilateralFilter(b, 0, 22, 0.010 * fw); a = (m * min(0.95, 0.45 * skin))[..., None]
        out = sm.to_lab(np.clip(b * (1 - a) + sb * a, 0, 255).round().astype(np.uint8))
    if bright > 0 or ref is not None:        # a style without brightening still brings the mean back to where it was (shine repair lowers it)
        w = M['wide'] * lab_lift.protect(img, fw)[..., 0]; L = out[..., 0]; Y = np.where(L > 8, ((L + 16) / 116) ** 3, L / 903.3); want = L0 + bright; lo, hi = 1.0, 2.2
        def lift(g): y = np.minimum(g ** 3 * Y, 1); return L * (1 - w) + w * (116 * np.cbrt(y) - 16)
        for _ in range(18): g = (lo + hi) / 2; lo, hi = (g, hi) if lift(g)[M['core']].mean() < want else (lo, g)
        out = out.copy(); out[..., 0] = lift(g)
    return to_bgr(out)


def numbers(img, new, M, kps):
    a, b = sm.to_lab(img), sm.to_lab(new); dL, da, db = sm.shift(a, b, M['core']); dv = ae.af.detect_padded(new)
    cos = ae.af.cosine(ae.af.embed(img, kps), ae.af.embed(new, ae.largest(dv)['kps'])) if dv else float('nan')
    return dict(dL=round(float(dL), 2), da=round(float(da), 2), db=round(float(db), 2), kept=round(sm.texture_kept(img, new, M['core'], M['fw']), 3), cos=round(float(cos), 3))


def sheet(path, ids):
    rows = []
    for i in ids:
        img, M, k = load(i); r = [img]
        for b, s in ((9, 1.0), (16, 2.2)): n = render(img, M, b, s); r.append(n); print(i, b, s, numbers(img, n, M, k), flush=True)
        r.append((np.repeat(M['wide'][..., None], 3, 2) * 255).astype(np.uint8)); rows.append(np.hstack([cv2.resize(x, (480, 480), interpolation=cv2.INTER_AREA) for x in r]))
    cv2.imwrite(path, np.vstack(rows), [1, 90])


OUT = os.path.join(HERE, '..', '..', 'data', 'heaviness_pick'); PHOTOS = ['64204', '66224', '66174', '66339']      # two darker, one medium, one light; age-checked


def agent_now(img, M):
    """what the measured agent (fb arm) delivered in T17 for 'a lot': median +1.96 L*, smooth 0.45 with surface blur, old mask"""
    N = dict(M, wide=M['soft'][..., 0] if M['soft'].ndim == 3 else M['soft']); out = render(img, N, 1.96, 0); b = cv2.bilateralFilter(out, 0, 30, 0.02 * M['fw']); a = 0.45 * N['wide'][..., None]
    return np.clip(out * (1 - a) + b * a, 0, 255).round().astype(np.uint8)


def one(i, only=None):
    img, M, k = load(i); d = os.path.join(OUT, 'img'); n = PHOTOS.index(i) + 1; J = [cv2.IMWRITE_JPEG_QUALITY, 93]; rows = []; cv2.imwrite(os.path.join(d, f'{n}_0.jpg'), img, J); cv2.imwrite(os.path.join(d, f'{n}_now.jpg'), agent_now(img, M), J)
    for s in only or STYLES:
        for h in range(1, 6): new = style(img, M, s, h); cv2.imwrite(os.path.join(d, f'{n}_{s}{h}.jpg'), new, J); rows.append(dict(photo=n, id=i, style=s, h=h, **numbers(img, new, M, k)))
    return rows


def redo(only):
    """re-render some styles only and update numbers.json"""
    from multiprocessing import Pool
    f = os.path.join(OUT, 'numbers.json'); old = [r for r in json.load(open(f)) if r['style'] not in only]
    with Pool(4) as p: new = [r for x in p.starmap(one, [(i, only) for i in PHOTOS]) for r in x]
    json.dump(sorted(old + new, key=lambda r: (r['photo'], r['style'], r['h'])), open(f, 'w'), indent=0); print(len(old) + len(new), *[(r['photo'], r['h'], r['dL'], r['kept'], r['cos']) for r in new if r['h'] in (3, 5)], sep='\n')


def page():
    from multiprocessing import Pool
    os.makedirs(os.path.join(OUT, 'img'), exist_ok=True)
    with Pool(4) as p: rows = [r for x in p.map(one, PHOTOS) for r in x]
    json.dump(rows, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=0)
    for r in rows:
        if r['h'] in (2, 5): print(r)


if __name__ == '__main__': sheet(sys.argv[2], sys.argv[3:]) if sys.argv[1] == 'sheet' else redo(sys.argv[2]) if sys.argv[1] == 'redo' else page()
