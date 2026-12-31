"""Gate 1 (2026-12-22): can the skin-texture metric be fooled? Proposal v5 section 4 item 1 requires this BEFORE the metric is used: blurred, blurred-then-noised and sharpened images
must not score equal to or higher than the original. ZERO API calls, runs on this machine only.

WRITTEN BEFORE THE FIRST RUN (do not edit the gates or the candidates after seeing results; add a new round instead):
Candidates (score of an edited image against the original, inside the skin core mask):
  M0 energy    : std(highpass L*) edit / original, highpass sigma = 0.012*face width. This is the metric in agent_env.py today.
  M1 ssim_cs   : mean contrast-structure term of SSIM (Wang et al., IEEE TIP 2004), published constants: Gaussian window sigma 1.5 (11x11), C2 = (0.03*100)^2 on L*.
  M2 surviving : cov(h_orig, h_edit) / max(var h_orig, var h_edit), h = highpass of L* (sigma as M0). Our own design: how much of the ORIGINAL texture is still there.
  M3 surviving_logY : same as M2 with h = highpass of log linear luminance (unchanged by an exposure gain). Our own design.
Gates (a candidate passes only if ALL hold; "almost every image" = at least 95%):
  G1 identical image scores 1.000 +- 0.001.
  G2 JPEG quality 90 scores >= 0.95.
  G3 blur sigma = 0.002, 0.004, 0.008, 0.016 face widths: every level < 0.98 and strictly decreasing.
  G4 blur then noise (noise tuned so that M0 reads 1.00 again): < 0.98 at every level, and not more than 0.02 above the same blur without noise.
  G5 unsharp mask amount 0.5 and 1.0: < 0.98.
  G6 exposure gain giving mean skin dL* +3 and +5: |score - 1| <= 0.05.
Selection: M1 if it passes (published), else M2, else M3, else none (next round).
Sets: A = the 12 T17 images + 6 more per Sony-L* pool (10 per pool); B = 10 more per pool, never used for tuning, run ONCE for the chosen candidate. Images whose age the user has not checked
(label_first_ffhq) are excluded. All A and B images count as development images and are excluded from any final evaluation.

ROUND 2 (added 2026-12-22 AFTER round 1 on set A: no candidate passed; M3 failed only G2 on 3 of 30 images, lowest 0.915). Gates and set B unchanged. One new candidate, written before its run:
  M4 surviving_band : M3 with a band-pass instead of a high-pass: G(sigma 0.002*face width) - G(sigma 0.012*face width) of log luminance, i.e. without the finest pixel-level detail that recompression disturbs.
  Selection order: M1, M2, M3, M4.

Usage: python metric_gate.py run A|B      python metric_gate.py report A|B      python metric_gate.py ladder   (real-tool renders in data/calib_ladder)"""
import csv, glob, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
import cv2
import numpy as np
import arcface as af
import skin_mask as sm
from landmarks106 import landmarks106

FFHQ = os.path.join(ROOT, 'data', 'ffhq_test_subset'); SETS = os.path.join(HERE, 'metric_gate_sets.csv')
T17 = '64134 64184 64947 65293 66174 66224 66339 66652 67195 67622 68412 68478'.split()
BLUR = (0.002, 0.004, 0.008, 0.016); SEED = 20261222


def unchecked_ids():
    """ids of images whose age the user has not checked. The files are named a<estimated age>_<id>.jpg (2026-12-22: the first version compared the whole stem with the id, so nothing was excluded from the sets below).
    Ids listed in manifest/age_cleared.csv have been checked and passed; anything the user moved to _reject stays excluded."""
    stem = lambda f: os.path.splitext(os.path.basename(f))[0].split('_')[-1]
    files = glob.glob(os.path.join(FFHQ, 'label_first_ffhq', '**', '*.*'), recursive=True)
    cleared_file = os.path.join(FFHQ, 'manifest', 'age_cleared.csv')
    cleared = {r['id'] for r in csv.DictReader(open(cleared_file, encoding='utf-8'))} if os.path.exists(cleared_file) else set()
    rejected = {stem(f) for f in files if '_reject' in f}
    return ({stem(f) for f in files} - cleared) | rejected


def make_sets():
    if os.path.exists(SETS): return list(csv.DictReader(open(SETS, encoding='utf-8')))
    pool = {r['id']: r['pool'] for r in csv.DictReader(open(os.path.join(FFHQ, 'manifest', 'selection.csv'), encoding='utf-8'))}
    unchecked = unchecked_ids()
    have = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(FFHQ, 'images'))}
    rows = [dict(id=i, pool=pool[i], set='A') for i in T17]; rnd = random.Random(SEED)
    for p in ('dark', 'mid', 'light'):
        el = sorted(i for i in have if pool.get(i) == p and i not in unchecked and i not in T17); rnd.shuffle(el)
        na = 10 - sum(r['pool'] == p for r in rows)
        rows += [dict(id=i, pool=p, set='A') for i in el[:na]] + [dict(id=i, pool=p, set='B') for i in el[na:na + 10]]
    with open(SETS, 'w', newline='', encoding='utf-8') as fh: w = csv.DictWriter(fh, fieldnames=['id', 'pool', 'set']); w.writeheader(); w.writerows(rows)
    return rows


def load(i):
    """face crop, skin core mask and face width of the original image"""
    img = cv2.imread(os.path.join(FFHQ, 'images', i + '.png'))
    d = sorted(af.detect_padded(img), key=lambda d_: -(d_['box'][2] - d_['box'][0]) * (d_['box'][3] - d_['box'][1]))[0]
    M = sm.skin_mask(img, landmarks106(img, d['box']), fill_holes=0.05); core, fw = M['core'], M['fw']
    ys, xs = np.nonzero(core); m = 40
    y0, y1, x0, x1 = max(0, ys.min() - m), min(img.shape[0], ys.max() + m), max(0, xs.min() - m), min(img.shape[1], xs.max() + m)
    return img, (slice(y0, y1), slice(x0, x1)), core[y0:y1, x0:x1], fw


LUT_LIN = np.where(np.arange(256) / 255 <= 0.04045, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def logy(bgr):
    lin = LUT_LIN[bgr]
    return np.log(0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2] + 1e-3)


class Ref:
    def __init__(self, bgr, core, fw):
        self.core, self.fw = core, fw; self.L = sm.to_lab(bgr)[..., 0]; self.s = max(1.0, 0.012 * fw)
        self.h = self.hp(self.L); self.hy = self.hp(logy(bgr)); self.by = self.bp(logy(bgr))

    def hp(self, x): return (x - cv2.GaussianBlur(x, (0, 0), self.s))

    def bp(self, x): return cv2.GaussianBlur(x, (0, 0), max(0.8, 0.002 * self.fw)) - cv2.GaussianBlur(x, (0, 0), self.s)

    def surviving(self, h0, h1):
        a = h0[self.core]; b = h1[self.core]; a = a - a.mean(); b = b - b.mean()
        return float((a * b).mean() / max((a * a).mean(), (b * b).mean()))

    def m0(self, L1): return float(self.hp(L1)[self.core].std() / self.h[self.core].std())

    def scores(self, bgr):
        L1 = sm.to_lab(bgr)[..., 0]; L0 = self.L
        G = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
        mu0, mu1 = G(L0), G(L1); v0 = G(L0 * L0) - mu0 * mu0; v1 = G(L1 * L1) - mu1 * mu1; c01 = G(L0 * L1) - mu0 * mu1; C2 = 9.0
        cs = (2 * c01 + C2) / (v0 + v1 + C2)
        return dict(M0=round(self.m0(L1), 4), M1=round(float(cs[self.core].mean()), 4), M2=round(self.surviving(self.h, self.hp(L1)), 4),
                    M3=round(self.surviving(self.hy, self.hp(logy(bgr))), 4), M4=round(self.surviving(self.by, self.bp(logy(bgr))), 4), dL=round(float((L1 - L0)[self.core].mean()), 2))


def add_noise(bgr, field, s):
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); lab[..., 0] = np.clip(lab[..., 0] + s * field, 0, 100)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255, 0, 255).round().astype(np.uint8)


def noisy_to_m0_one(R, blurred, field):
    """noise std tuned so that the energy metric reads 1.00 again (variance is additive: one probe, then one correction)"""
    v = lambda s: R.m0(sm.to_lab(add_noise(blurred, field, s))[..., 0]) ** 2
    v0 = v(0.0); s = 2.0
    for _ in range(3):
        k = (v(s) - v0) / (s * s); s = float(np.sqrt(max(1.0 - v0, 0) / max(k, 1e-9)))
        s = min(max(s, 1e-3), 30.0)
    return add_noise(blurred, field, s), s


def exposure(bgr, core, target):
    """linear-light gain giving mean dL* = target inside the mask"""
    lin = LUT_LIN[bgr]; L0 = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0][core].mean(); lo, hi = 1.0, 2.5
    for _ in range(14):
        g = (lo + hi) / 2; x = np.clip(lin * g, 0, 1)
        y = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055); out = np.clip(y * 255, 0, 255).round().astype(np.uint8)
        d = cv2.cvtColor(out.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0][core].mean() - L0
        lo, hi = (g, hi) if d < target else (lo, g)
    return out


def variants(R, c, core, fw, seed):
    yield 'identity', c, 0
    for q in (90, 75): yield f'jpeg{q}', cv2.imdecode(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1), 0
    field = np.random.default_rng(seed).standard_normal(c.shape[:2]).astype(np.float32)
    for k, f in enumerate(BLUR, 1):
        b = cv2.GaussianBlur(c, (0, 0), f * fw); yield f'blur{k}', b, 0
        n, s = noisy_to_m0_one(R, b, field); yield f'blurnoise{k}', n, s
    for a in (0.5, 1.0): yield f'sharpen{a}', np.clip(c.astype(np.float32) + a * (c.astype(np.float32) - cv2.GaussianBlur(c, (0, 0), 0.004 * fw).astype(np.float32)), 0, 255).round().astype(np.uint8), 0
    for t in (3, 5): yield f'bright{t}', exposure(c, core, t), 0


def run(name):
    rows = []; todo = [r for r in make_sets() if r['set'] == name]
    for r in todo:
        t0 = time.time(); img, cr, core, fw = load(r['id']); c = img[cr]; R = Ref(c, core, fw)
        for v, out, s in variants(R, c, core, fw, int(r['id'])): rows.append(dict(id=r['id'], pool=r['pool'], variant=v, noise_s=round(s, 3), **R.scores(out)))
        print(r['id'], r['pool'], f'{time.time() - t0:.0f}s', flush=True)
        with open(os.path.join(HERE, f'metric_gate_{name}.csv'), 'w', newline='', encoding='utf-8') as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report(name)


def report(name):
    rows = list(csv.DictReader(open(os.path.join(HERE, f'metric_gate_{name}.csv'), encoding='utf-8')))
    by = {}
    for r in rows: by.setdefault(r['id'], {})[r['variant']] = r
    order = list(by[next(iter(by))]); ms = ('M0', 'M1', 'M2', 'M3', 'M4')
    print(f'set {name}: {len(by)} images. median [min, max] per variant')
    print('variant      ' + ''.join(f'{m:>24}' for m in ms) + '   dL   noise')
    for v in order:
        line = f'{v:12} '
        for m in ms:
            x = np.array([float(by[i][v][m]) for i in by]); line += f'{np.median(x):8.3f} [{x.min():5.2f},{x.max():5.2f}] '
        line += f"{np.median([float(by[i][v]['dL']) for i in by]):5.2f} {np.median([float(by[i][v]['noise_s']) for i in by]):5.2f}"
        print(line)
    print('\ngate pass share per candidate (need >= 0.95 on every gate)')
    res = {}
    for m in ms:
        g = {k: 0 for k in ('G1', 'G2', 'G3', 'G4', 'G5', 'G6')}
        for i, d in by.items():
            x = {v: float(d[v][m]) for v in order}; b = [x[f'blur{k}'] for k in range(1, 5)]; bn = [x[f'blurnoise{k}'] for k in range(1, 5)]
            g['G1'] += abs(x['identity'] - 1) <= 0.001; g['G2'] += x['jpeg90'] >= 0.95
            g['G3'] += max(b) < 0.98 and all(b[k] > b[k + 1] for k in range(3)); g['G4'] += max(bn) < 0.98 and all(bn[k] <= b[k] + 0.02 for k in range(4))
            g['G5'] += max(x['sharpen0.5'], x['sharpen1.0']) < 0.98; g['G6'] += max(abs(x['bright3'] - 1), abs(x['bright5'] - 1)) <= 0.05
        res[m] = all(v / len(by) >= 0.95 for v in g.values())
        print(m, ' '.join(f'{k}={v / len(by):.2f}' for k, v in g.items()), '-> PASS' if res[m] else '-> fail')
    print('selected by the pre-declared rule:', next((m for m in ('M1', 'M2', 'M3', 'M4') if res[m]), 'none'))


def ladder():
    """the same four candidates on renders made by the real tool (data/calib_ladder), against the original PNG"""
    key = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'calib_ladder', 'key', 'key.csv'), encoding='utf-8-sig')))
    rows = []
    for i in sorted({r['image'] for r in key}):
        img, cr, core, fw = load(i); R = Ref(img[cr], core, fw)
        for r in (k for k in key if k['image'] == i):
            e = cv2.imread(os.path.join(ROOT, 'data', 'calib_ladder', 'img', r['code'] + '.jpg'))
            rows.append(dict(id=i, kind=r['kind'], tone=r['tone'], smooth=r['smooth'], **R.scores(e[cr])))
    with open(os.path.join(HERE, 'metric_gate_ladder.csv'), 'w', newline='', encoding='utf-8') as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"real-tool renders: {len(rows)} on {len({r['id'] for r in rows})} images. mean per dose")
    print('kind        tone smooth    n    M0     M1     M2     M3     M4    dL')
    for k in dict.fromkeys((r['kind'], r['tone'], r['smooth']) for r in rows):
        x = [r for r in rows if (r['kind'], r['tone'], r['smooth']) == k]
        print(f'{k[0]:11} {k[1]:>4} {k[2]:>6} {len(x):4} ' + ' '.join(f"{np.mean([r[m] for r in x]):6.3f}" for m in ('M0', 'M1', 'M2', 'M3', 'M4', 'dL')))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    a = sys.argv[1:]
    if a[:1] == ['run']: run(a[1])
    elif a[:1] == ['report']: report(a[1])
    elif a[:1] == ['ladder']: ladder()
    else: print(__doc__)
