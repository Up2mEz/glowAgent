"""T15: tool environment for an LLM agent in the loop (agent calls this CLI from Bash; the agent never sees the image, only numbers).
  python agent_env.py <episode_dir> <tool> ['<json args>']        -> prints one JSON object
Tools (all edits are restricted to OUR skin mask by compositing; PhotoCraft does the pixel work through MCP):
  observe                              : spots detected on the CURRENT image (red blobs, id/x/y/r/strength) + (feedback arm only) identity cosine, dL*, texture ratio
  smooth {strength 0..1}               : surfaceBlur radius 12 / threshold 30, composited in the skin mask with opacity = strength (v2: v1 mapped strength to radius/threshold and even 0.05 cost 25% of the skin texture;
                                         v2 texture ratio ~ 1 - 0.52 * strength, measured by t15b_calibrate_smooth.py)
  heal {spot_ids:[...]}                : paint.spotHealing contentAware, one command per spot, brush diameter = 3 * estimated radius (T14), ids from the last observe
  tone {redness_shift -3..0, brightness_shift -3..3} : v3 NORMALISED: you ask for a target change of the skin's mean a* (negative = less red) and/or L* (positive = brighter); the tool finds the
                                         colorBalance-midtone-red / exposure value that achieves it on this image (probe + at most one correction) and applies it inside the skin mask
  reshape {face_width, jaw_width, chin_length (each -50..0)} : MLS map computed from the INPUT landmarks (displace_reshape.build, smooth 0.04) -> filter.distort.displace; only once, must be the last edit
  undo | reset | finish {message}
Feedback arm (config.json feedback=true): every edit is measured against the INPUT image; if identity cosine < COS_MIN or |dL*| > DL_CAP or |da*| > DA_CAP or |db*| > DB_CAP the edit is REVERTED and the metrics are returned
  also if texture_kept < TEX_KEEP_MIN (v5; v3 used texture_ratio < TEX_MIN). Rejections are counted per tool (MAX_REJECT_TOOL, that tool is then locked) and in total (MAX_REJECT, then edits are refused and the agent must finish); a rejected tone returns a hint with scaled targets.
  Baseline arm: no measurement is shown and nothing is enforced (the true metrics are only logged for scoring). v3: after a reshape, dL/da/db and texture are measured against the input warped with the same offsets; finish re-observes the final image.
Group photos (T20, 2026-12-21): setup(..., group=True) finds every face (left to right = person 0, 1, ...), one skin mask / landmark set / ArcFace identity per person. Edit tools then REQUIRE `person` (an id, or 'all' = the same arguments for everyone,
  each solved on that person's own skin); observe lists spots with their person and (feedback arm) per-person measurements; an edit is accepted only if EVERY person stays inside the caps (so a leak onto someone else is caught);
  heal takes global spot ids; reshape is single-person only (the MLS map is built from one set of landmarks). A single-face episode behaves exactly as before (`person` optional, flat output).
v4 (T24, 2026-12-22): `tone` brightness_shift no longer uses PhotoCraft exposure. It is a curve on the LIGHTNESS channel only (lab_lift.py), so the skin's a* and b* do not move with it (T23: exposure shifted darker skin
  towards red about three times as much as light skin). Near-white pixels are not lifted; a face that cannot take the requested amount gets an error with the reachable value. The delivered layer stack of an episode
  with a brightness edit is a Lab-mode document. redness_shift is unchanged. The old exposure function `apply_tone` is kept for the earlier experiments that call it.
v5 (T26, 2026-12-22): skin texture is judged with texture_kept (M4, T21) and floor 0.70. The old texture_ratio (M0) went up with added noise, sharpening and brightening; it is still logged in state.json but the agent no longer
  sees it. A budget that names the old TEX_MIN is refused, because 0.75 on the old measure is not 0.75 on the new one.
v6 (T30, 2026-12-24), only for episodes made with setup(..., v6=True); all others behave exactly as before: `even_skin {amount 0..1}` replaces `smooth` (skin_even.py: the recipe the user picked most, T27/K1), `tone` brightens through
  the WIDE mask (forehead, ears, neck: the old mask showed an edge from about +6) with a range up to +10, and the limits are caps_v6.CAPS_V6.
v7 (T32, 2026-12-30), only for episodes made with setup(..., v7=True): one tool `style {name, amount 0..1, adjust?, person}` (styles.py, style_tool.py) replaces `even_skin`, `tone` and `reshape`. A second call REPLACES the earlier style of that
  person (in v6 the model stacked `tone` calls, followed a hint that was still over the limit, got locked out and ended with the untouched photo: T31), and a refused call leaves the accepted style in place. Limits: style_tool.CAPS_V7.
Identity cosine = ArcFace R50, re-detected landmarks (fixed-landmark cosine also logged). COS_MIN 0.93, DL_CAP 1.5, DA_CAP 1.0, DB_CAP 1.0 are MY reference values, not validated (see RESULTS.md T15)."""
import json, os, sys, time
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import arcface as af
from landmarks106 import landmarks106
import skin_mask as sm
import displace_reshape as dr
import lab_lift
import skin_even as se
from caps_v6 import CAPS_V6
from mcp_client import Mcp

COS_MIN, DL_CAP = 0.93, 1.5
MAX_REJECT_TOOL, MAX_REJECT = 3, 8   # v3: rejected attempts are counted per tool (3 each) and in total (8), so one tool cannot lock the whole episode (T15c: an agent burned all 3 on `tone`)
DA_CAP, DB_CAP = 1.0, 1.0       # v2 colour budget (my picks: the professional retouches of T13a moved the skin by at most |da| 0.72, |db| 0.51; v1 tone redness -8..-12 gave da -1.6..-2.8 and was never limited)
TEX_KEEP_MIN = 0.70             # v5 texture floor on texture_kept (M4): 1st percentile of 100 professional retouches is 0.698, median 0.928 (T21, metric_rescore_pro.csv). Our choice of percentile, not validated by people
TEX_MIN = 0.75                  # NOT ENFORCED since v5, kept for the record. v3 texture floor (skin-texture ratio vs input): professional retouch in T13a has min 0.727, p1 0.742, p5 0.789, median 0.924 (t13a_pro_baseline.csv); T15c wax episode was 0.475
CLEAR_STRENGTH = 8.0            # detector strength at or above this = 'clear' spot; below = 'faint' (synthetic spots 10-15, halo remnants 3-3.5 in T15)
# v3 tone is normalised: the agent asks for a TARGET change of the skin's mean a* / L* and the tool finds the PhotoCraft parameter that achieves it on THIS image
# (v2 raw colorBalance/exposure values gave different da*/dL* on different images: redness -3 -> da* -0.56 on one image, ~-0.86 on another)
RANGES = dict(strength=(0.0, 1.0), redness_shift=(-3.0, 0.0), brightness_shift=(-3.0, 3.0), face_width=(-50.0, 0.0), jaw_width=(-50.0, 0.0), chin_length=(-50.0, 0.0), amount=(0.0, 1.0))
RANGE_V6 = dict(brightness_shift=(-3.0, 10.0))
TONE_PROBE_A, TONE_PROBE_E = -4.0, 0.1   # probe values used to measure the image's sensitivity before the real edit


def out(o): print(json.dumps(o, ensure_ascii=False)); sys.exit(0)


def largest(ds): return sorted(ds, key=lambda d: -(d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1]))[0]


def setup(ep, img, feedback, group=False, max_people=6, min_face_px=60, v6=False, v7=False):
    """called by t15_setup.py: caches face data for the episode. group=False: the largest face only (old behaviour). group=True (T20): every face at least min_face_px wide, at most max_people, ordered left to right."""
    os.makedirs(ep, exist_ok=True); v6 = v6 or v7      # v7 needs the wide masks of v6
    if v7: from style_tool import CAPS_V7
    ds = af.detect_padded(img)
    if group: ds = sorted([d for d in ds if d['box'][2] - d['box'][0] >= min_face_px], key=lambda d: d['box'][0] + d['box'][2])[:max_people]
    else: ds = [largest(ds)]
    if not ds: raise RuntimeError('no face found')
    arr = {}; wides = []
    for k, d in enumerate(ds):
        L = landmarks106(img, d['box']); M = sm.skin_mask(img, L, fill_holes=0.05)
        arr.update({f'L{k}': L, f'kps{k}': d['kps'], f'box{k}': np.array(d['box']), f'core{k}': M['core'], f'soft{k}': M['soft'], f'fw{k}': M['fw']})
        if v6: wides.append(se.wide_mask(img, L, M))
    if v6: arr.update({f'wide{k}': w.astype(np.float32) for k, w in enumerate(se.split_wide(wides, [arr[f'soft{k}'] for k in range(len(ds))], [d['kps'].mean(0) for d in ds], [arr[f'fw{k}'] for k in range(len(ds))]))})
    np.savez_compressed(os.path.join(ep, 'faces.npz'), n=len(ds), **arr)
    cv2.imwrite(os.path.join(ep, 'input.png'), img); cv2.imwrite(os.path.join(ep, 'current.png'), img)
    json.dump(dict(feedback=feedback, history=[], rejects=0, rejects_by_tool={}, version=0, spots=None, spots_version=-1, reshaped=False, finished=False, n_people=len(ds), **(dict(v6=True, v7=True, caps=CAPS_V7) if v7 else dict(v6=True, caps=CAPS_V6) if v6 else {})), open(os.path.join(ep, 'state.json'), 'w', encoding='utf-8'))


class Ep:
    def __init__(self, ep, k=0, shared=None):
        """k = person index (0 = leftmost in a group); shared = the first Ep of the episode, so the state dict and the images are loaded once. Old single-face episodes only have face.npz."""
        self.ep = ep; self.k = k; self._softs = {}
        self.st = shared.st if shared else json.load(open(os.path.join(ep, 'state.json'), encoding='utf-8'))
        fz = os.path.join(ep, 'faces.npz'); self._fz = fz if os.path.exists(fz) else None
        z = np.load(fz) if self._fz else np.load(os.path.join(ep, 'face.npz')); sfx = str(k) if self._fz else ''
        self.n = int(z['n']) if self._fz else 1
        self.L, self.kps, self.core, self.soft, self.fw = z['L' + sfx], z['kps' + sfx], z['core' + sfx], z['soft' + sfx][..., None], float(z['fw' + sfx])
        self.wide = z['wide' + sfx][..., None] if self.st.get('v6') else self.soft        # brightening mask
        self.inp = shared.inp if shared else cv2.imread(os.path.join(ep, 'input.png')); self.cur = shared.cur if shared else cv2.imread(os.path.join(ep, 'current.png'))
        self.lin = shared.lin if shared else sm.to_lab(self.inp); self.tex0 = sm.texture(self.lin, self.core, self.fw)

    def soft_of(self, j):
        """soft skin mask (H,W) of person j (layer_export builds one layer mask per person)."""
        if j not in self._softs:
            self._softs[j] = (np.load(self._fz)[f'soft{j}'] if self._fz else self.soft[..., 0]).astype(np.float32)
        return self._softs[j]

    def save(self): json.dump(self.st, open(os.path.join(self.ep, 'state.json'), 'w', encoding='utf-8'), ensure_ascii=False)

    def warp(self, S=None):
        """v3: after a reshape the skin has moved. Returns (reference lab, skin core) in the CURRENT geometry: the input image and its core mask warped with the same offsets, so dL/da/db and
        the texture ratio compare like with like (T15c: texture after reshape read 1.4-1.5 because the unwarped mask picked up hair/jaw edges; dL -1.12 at reshape -50 was partly the same artefact)."""
        if S is None:
            if not self.st.get('reshaped'): return self.lin, self.core
            S = np.load(os.path.join(self.ep, '_S.npy'))
        wi = dr.apply_cv(self.inp, S); wc = dr.apply_cv(self.core.astype(np.float32), S) > 0.5
        return sm.to_lab(wi), wc

    def inp_now(self, S=None):
        """the input image in the current geometry (see warp)"""
        if S is None:
            if not self.st.get('reshaped'): return self.inp
            S = np.load(os.path.join(self.ep, '_S.npy'))
        return dr.apply_cv(self.inp, S)

    def metrics(self, img, S=None, dv=None):
        """dv = detections of `img` (pass them in a group photo so the detector runs once per image). Re-detected identity: single face = the largest face (as before); group (T20) = the detection nearest to THIS person's input face."""
        lv = sm.to_lab(img); e0 = af.embed(self.inp, self.kps); dv = af.detect_padded(img) if dv is None else dv; ref, core = self.warp(S)
        if self.n > 1 and dv:
            c0 = self.kps.mean(0); near = min(dv, key=lambda d_: float(np.linalg.norm(d_['kps'].mean(0) - c0))); dv = [near] if np.linalg.norm(near['kps'].mean(0) - c0) < 0.6 * self.fw else []
        cf = af.cosine(e0, af.embed(img, self.kps)); cr = af.cosine(e0, af.embed(img, largest(dv)['kps'])) if dv else float('nan')
        dL, da, db = sm.shift(ref, lv, core)
        return dict(cos_redetect=round(cr, 4), cos_fixedkps=round(cf, 4), dL=round(dL, 3), da=round(da, 3), db=round(db, 3), texture_ratio=round(sm.texture(lv, core, self.fw) / sm.texture(ref, core, self.fw), 3),
                    texture_kept=round(sm.texture_kept(self.inp_now(S), img, core, self.fw), 3))

    def spots(self):
        lab = sm.to_lab(self.cur); n, cen, dog = sm.blemishes(lab, self.warp()[1], self.fw); res = []
        for (x, y) in cen:
            pk = float(dog[int(round(y)), int(round(x))]); rs = []
            for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                for rr in range(1, int(0.05 * self.fw)):
                    xx, yy = int(round(x + rr * np.cos(ang))), int(round(y + rr * np.sin(ang)))
                    if not (0 <= xx < dog.shape[1] and 0 <= yy < dog.shape[0]) or dog[yy, xx] < 0.4 * pk: break
                rs.append(rr)
            r = float(np.clip(np.median(rs), 0.012 * self.fw, 0.04 * self.fw)); res.append((pk, x, y, r))
        res.sort(reverse=True); res = res[:15]
        return [dict(id=i, x=round(x, 1), y=round(y, 1), r_px=round(r, 1), strength=round(pk, 1), confidence='clear' if pk >= CLEAR_STRENGTH else 'faint', region=self.region(x, y)) for i, (pk, x, y, r) in enumerate(res)]

    def region(self, x, y):
        """coarse face region from the 106 landmarks (IMAGE left/right, not the person's left/right): forehead / upper cheek / lower cheek / chin-jaw."""
        L = self.L; eye_y = float(np.mean(np.r_[L[33:43, 1], L[87:97, 1]])); mouth_top = float(L[52:72, 1].min()); mouth_bot = float(L[52:72, 1].max()); nx = float(L[72:87, 0].mean()); fw = self.fw
        v = 'forehead' if y < eye_y - 0.05 * fw else 'upper cheek' if y < (eye_y + mouth_top) / 2 else 'lower cheek' if y < mouth_bot else 'chin/jaw'
        h = 'center' if abs(x - nx) < 0.07 * fw else ('image-left' if x < nx else 'image-right')
        return f'{h} {v}'


def shown(m):
    """what the agent may see of a measurement: everything except the old texture measure (v5)"""
    return [shown(x) for x in m] if isinstance(m, list) else {k: v for k, v in m.items() if k != 'texture_ratio'}


def load_people(ep):
    """one Ep per person, sharing the state dict and the images (T20)."""
    first = Ep(ep, 0); return [first] + [Ep(ep, k, shared=first) for k in range(1, first.n)]


def run_mcp(ep, cmds, maps=None):
    m = Mcp(ep, ep)
    try:
        if maps:
            for p in maps: m.tool('doc_open', dict(path=p))
        ok, t = m.tool('doc_open', dict(path='current.png'))
        if not ok: return None, t
        for cid, params in cmds:
            ok, t = m.tool('command_run', dict(id=cid, params=params))
            if not ok: return None, t
        ok, t = m.tool('doc_export', dict(path='_o.png'))
        if not ok: return None, t
        return cv2.imread(os.path.join(ep, '_o.png')), ''
    finally: m.close()


def comp(before, v, soft): return np.clip(before * (1 - soft) + v * soft, 0, 255).round().astype(np.uint8)


def cb_cmd(p): return ('image.adjustments.colorBalance', dict(shadows=[0, 0, 0], midtones=[p, 0, 0], highlights=[0, 0, 0], preserveLuminosity=True))


def ex_cmd(e): return ('image.adjustments.exposure', dict(exposure=e, offset=0, gamma=1))


def apply_tone(E, args):
    """v3 normalised tone: the agent asks for a TARGET shift of the skin's mean a* / L*; the tool makes it so on THIS image.
    redness: PhotoCraft colorBalance is a coarse, saturating step response (T16 dev check: params below ~1.5 do nothing, 1.5-2.4 give one fixed shift, >=3 saturate), so the tool takes the smallest
      ladder step (-4,-8,-15,-30) whose effect reaches the target and blends it into the skin mask at opacity = target/effect (continuous control).
    brightness: PhotoCraft exposure is continuous: probe once, solve the EV, at most one correction.
    The two deltas are added (approximation); the final image is measured and one correction pass is made on the redness opacity. Returns (new image, applied params) or (None, error dict)."""
    before = E.cur.copy(); bf = before.astype(np.float32); lb = sm.to_lab(before); soft = E.soft
    ta, tl = float(args.get('redness_shift', 0)), float(args.get('brightness_shift', 0)); applied = {}
    if abs(ta) < 0.02 and abs(tl) < 0.02: return None, dict(error='nothing to do (redness_shift and brightness_shift are both ~0)')

    def shift_of(img): return sm.shift(lb, sm.to_lab(img), E.core)

    def full(cmd):          # the edit at full strength inside the soft mask
        v, err = run_mcp(E.ep, [cmd])
        return (None, err) if v is None else (v.astype(np.float32), '')
    delta = np.zeros_like(bf); alpha_a = None
    if abs(ta) >= 0.02:
        v_cb = None
        for p in (-4.0, -8.0, -15.0, -30.0):
            v, err = full(cb_cmd(p))
            if v is None: return None, dict(error='tone failed', detail=str(err)[:200])
            ach = shift_of(comp(before, v, soft))[1]; v_cb = v; p_used = p
            if ach <= ta: break          # a* shift reached (negative target)
        if ach > -0.02: return None, dict(error='tone failed', detail='this image shows almost no a* response to the redness edit')
        alpha_a = float(np.clip(ta / ach, 0.0, 1.0)); d_cb = v_cb - bf; applied['colorBalance_midtone_red'] = p_used
    d_ex = np.zeros_like(bf)
    if abs(tl) >= 0.02:
        probe = TONE_PROBE_E if tl > 0 else -TONE_PROBE_E
        v, err = full(ex_cmd(probe))
        if v is None: return None, dict(error='tone failed', detail=str(err)[:200])
        sens = shift_of(comp(before, v, soft))[0] / probe
        if sens < 0.02: return None, dict(error='tone failed', detail='this image shows almost no response to the brightness probe')
        e = float(np.clip(tl / sens, -0.5, 0.5))
        for it in range(2):
            v, err = full(ex_cmd(e))
            if v is None: return None, dict(error='tone failed', detail=str(err)[:200])
            ach = shift_of(comp(before, v, soft))[0]
            if abs(ach - tl) <= max(0.05, 0.1 * abs(tl)) or it == 1 or abs(ach) < 1e-3: break
            e = float(np.clip(e * tl / ach, -0.5, 0.5))
        d_ex = v - bf; applied['exposure'] = round(e, 3)

    U = np.random.default_rng(0).random(bf.shape, dtype=np.float32)       # stochastic rounding: a tone shift below half a grey level would otherwise round to NOTHING (run 2 of the dev check: blend 0.385 gave exactly 0.000)

    def build(al, ke=1.0): return np.clip(np.floor(bf + soft * ((al * d_cb if al is not None else 0) + ke * d_ex) + U), 0, 255).astype(np.uint8)
    new = build(alpha_a); ke = 1.0
    # joint correction on the FINAL image (colorBalance also shifts L*, exposure also shifts a*, so a combined request needs both targets re-checked): up to 3 passes
    for it in range(3):
        dl_, da_, _ = shift_of(new); fix = False
        if alpha_a is not None and abs(da_ - ta) > max(0.05, 0.1 * abs(ta)) and abs(da_) > 1e-3 and not (alpha_a >= 1.0 and abs(da_) < abs(ta)):
            alpha_a = float(np.clip(alpha_a * ta / da_, 0.0, 1.0)); fix = True
        if abs(tl) >= 0.02 and abs(dl_ - tl) > max(0.05, 0.1 * abs(tl)):
            cb_L = shift_of(build(alpha_a, 0.0))[0] if alpha_a is not None else 0.0      # L* contributed by the redness part alone
            ex_L = dl_ - cb_L                                                          # L* contributed by the exposure part
            if abs(ex_L) > 1e-3: ke = float(np.clip(ke * (tl - cb_L) / ex_L, 0.0, 2.0)); fix = True
        if not fix: break
        new = build(alpha_a, ke)
    if alpha_a is not None: applied['redness_blend'] = round(alpha_a, 3)
    if ke != 1.0: applied['exposure_scale'] = round(ke, 3)
    return new, applied


def apply_tone_v4(E, args):
    """the `tone` tool since T24: redness as before (colour balance), then brightness as a lightness-only curve solved on top of it. Returns (new image, applied, layer mask or None) or (None, error dict, None)."""
    ta, tl = float(args.get('redness_shift', 0)), float(args.get('brightness_shift', 0))
    if abs(tl) < 0.02: return (*apply_tone(E, args), None)
    before = E.cur.copy(); base, applied = before, {}
    if abs(ta) >= 0.02:
        base, applied = apply_tone(E, dict(redness_shift=ta))
        if base is None: return None, applied, None
    lb = sm.to_lab(before); residual = tl - float(sm.shift(lb, sm.to_lab(base), E.core)[0])
    if abs(residual) < 0.05: return base, applied, None
    new, info = lab_lift.solve(E.ep, base, E.wide, E.core, E.fw, residual)
    if new is None:
        if 'max_reachable' not in info: return None, dict(error='tone failed', detail=info['detail'][:200]), None
        reach = info['max_reachable'] + (tl - residual); err = dict(error='cannot brighten this face by that much without clipping its highlights; nothing was changed', requested_dL=tl, max_reachable_dL=round(reach, 2))
        if abs(reach) >= 0.2: err['hint'] = dict(brightness_shift=int(abs(reach) * 10) / 10 * (1 if reach > 0 else -1))
        return None, err, None
    applied.update(lightness_curve=info['points'], lightness_mask_scale=info['mask_scale'])
    return new, applied, info['mask']


def check(args, keys, req=()):
    for k in req:
        if k not in args: out(dict(error=f'missing argument {k}'))
    for k, v in args.items():
        if k not in keys: out(dict(error=f'unknown argument {k}', allowed=list(keys)))
        if k == 'person': continue
        if k in RANGES:
            if not isinstance(v, (int, float)) or not (RANGES[k][0] <= v <= RANGES[k][1]): out(dict(error=f'{k} must be a number in {list(RANGES[k])}', got=v))


def pick(args, n):
    """which persons an edit applies to. Single face: optional. Group photo: `person` is required (an id, or 'all')."""
    v = args.get('person')
    if v is None:
        if n == 1: return [0]
        out(dict(error="this is a group photo: pass `person` (an id from observe, or 'all' for the same arguments on everyone)", people=n, valid=list(range(n)) + ['all']))
    if v == 'all': return list(range(n))
    if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < n: return [v]
    out(dict(error='person must be an id from observe or "all"', got=v, valid=list(range(n)) + ['all']))


def main():
    ep, tool = sys.argv[1], sys.argv[2]; args = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    people = load_people(ep); E = people[0]; n = len(people); st = E.st; fb = st['feedback']
    globals().update(st.get('caps', {}))     # 2026-12-18: per-episode budget override (pilot with whitening allowed needs a looser DL_CAP than the old no-tone-change 1.5); absent = old constants
    v6, v7 = bool(st.get('v6')), bool(st.get('v7'))
    if v6: RANGES.update(RANGE_V6)
    if st['finished'] and tool != 'export_layers': out(dict(error='episode already finished'))
    if 'TEX_MIN' in st.get('caps', {}) and 'TEX_KEEP_MIN' not in st['caps'] and tool != 'export_layers': out(dict(error='this episode has a budget for the old texture measure (TEX_MIN); set TEX_KEEP_MIN instead (T26)'))
    budget = dict(cos_min=COS_MIN, abs_dL_cap=DL_CAP, abs_da_cap=DA_CAP, abs_db_cap=DB_CAP, texture_kept_min=TEX_KEEP_MIN, max_rejected_attempts_per_tool=MAX_REJECT_TOOL, max_rejected_attempts_total=MAX_REJECT)

    def all_spots():
        res = []
        for p in people:
            for q in p.spots(): res.append(dict(q, person=p.k) if n > 1 else q)
        for i_, q in enumerate(res): q['id'] = i_            # ids are global in a group photo
        return res

    def measure(img, S=None):
        dv = af.detect_padded(img) if n > 1 else None; ms = [p.metrics(img, S, dv) for p in people]
        return shown(ms[0] if n == 1 else [dict(person=k, **m_) for k, m_ in enumerate(ms)])
    if tool == 'observe':
        sp = all_spots(); st['spots'] = sp; st['spots_version'] = st['version']; E.save()
        o = dict(spots=sp, n_spots=len(sp), face_width_px=round(E.fw) if n == 1 else [round(p.fw) for p in people], edits_applied=[h['tool'] for h in st['history'] if h['accepted'] and not h.get('undone')], rejected_attempts=st['rejects'])
        if n > 1: o['people'] = [dict(person=p.k, order_left_to_right=p.k, face_width_px=round(p.fw), face_centre_x=int(round((p.kps[0][0] + p.kps[1][0]) / 2))) for p in people]
        if v7:
            import styles
            o['skin'] = [dict(person=p.k, lightness=round(float(p.lin[..., 0][p.core].mean()), 1), most_brightening_possible=round(max(0.0, styles.HEADROOM[0] * (styles.HEADROOM[1] - float(p.lin[..., 0][p.core].mean()))), 1)) for p in people]
        if fb:
            ms = measure(E.cur)
            if n == 1: o.update(ms, budget=budget, rejected_by_tool=st.get('rejects_by_tool', {}))
            else: o.update(measured_per_person=ms, budget=budget, rejected_by_tool=st.get('rejects_by_tool', {}))
        out(o)
    if tool == 'finish':
        # v3: finish always re-observes the FINAL image itself, so the facts below are current (T15c: >=5 of 20 messages quoted values from before the last edit)
        st['finished'] = True; st['message'] = str(args.get('message', '')); E.save()
        kept = [dict(tool=h['tool'], args=h['args']) for h in st['history'] if h['accepted'] and not h.get('undone')]
        facts = dict(note='These are measured on the FINAL image just now. Write your message from these values only.', edits_kept=kept, spots_healed_total=int(sum(len(h['args'].get('spot_ids', [])) for h in st['history'] if h['accepted'] and not h.get('undone') and h['tool'] == 'heal')))
        if n == 1:
            fin = E.spots(); facts['spots_remaining_final'] = dict(clear=sum(1 for q in fin if q['confidence'] == 'clear'), faint=sum(1 for q in fin if q['confidence'] == 'faint'))
        else:
            facts['spots_remaining_final'] = {}
            for p in people:
                fin = p.spots(); facts['spots_remaining_final'][f'person {p.k}'] = dict(clear=sum(1 for q in fin if q['confidence'] == 'clear'), faint=sum(1 for q in fin if q['confidence'] == 'faint'))
        if fb: facts['final_measured'] = measure(E.cur)
        res = dict(done=True, facts_for_your_message=facts)
        if not st.get('no_layers'):       # T19: also deliver the accepted edits as an editable layer stack; this goes OUTSIDE facts_for_your_message so the agent's wording is unchanged
            import layer_export as le
            st['delivered_layers'] = le.export_layers(E, people=people); E.save()       # kept in state.json only: the agent (and the no-feedback arm) must not see these measurements
        out(res)
    if tool == 'export_layers':
        import layer_export as le
        res = st['delivered_layers'] = le.export_layers(E, people=people); E.save(); out(res)     # experimenter-side tool (not in the agent's tool list)
    if tool == 'reset' or tool == 'undo':
        acc = [i for i, h in enumerate(st['history']) if h['accepted'] and not h.get('undone')]
        if tool == 'reset':
            for i in acc: st['history'][i]['undone'] = True
            cv2.imwrite(os.path.join(ep, 'current.png'), E.inp); st['reshaped'] = False
        elif acc:
            st['history'][acc[-1]]['undone'] = True
            if st['history'][acc[-1]]['tool'] == 'reshape': st['reshaped'] = False
            for j, L_ in st['history'][acc[-1]].get('replaced', []): st['history'][j]['layers'] = L_; st['history'][j]['undone'] = False       # v7: the style that this one had replaced is back
            prev = os.path.join(ep, f'v{acc[-1]}.png')            # image before that edit
            cv2.imwrite(os.path.join(ep, 'current.png'), cv2.imread(prev))
        else: out(dict(error='nothing to undo'))
        st['version'] += 1; E.save(); out(dict(ok=True))
    # ---- editing tools ----
    rbt = st.setdefault('rejects_by_tool', {})
    if fb and st['rejects'] >= MAX_REJECT: out(dict(error='retry budget exhausted: no more edits, call finish', rejected_attempts=st['rejects']))
    if fb and rbt.get(tool, 0) >= MAX_REJECT_TOOL: out(dict(error=f'the {tool} tool is locked after {MAX_REJECT_TOOL} rejected attempts; use another tool or call finish', rejected_by_tool=rbt))
    if st['reshaped']: out(dict(error='reshape must be the last edit; undo it first to change other things'))
    H, W = E.cur.shape[:2]; before = E.cur.copy(); t0 = time.time(); maps = None; alpha = 1.0; S_new = None; tone_applied = None; P = [0]; recipe = []; replaced = []; style_info = {}
    if v7 and tool not in ('style', 'heal'): out(dict(error=f'unknown tool {tool}', tools=['observe', 'style', 'heal', 'undo', 'reset', 'finish']))
    if tool == 'style' and v7:
        import styles, style_tool
        check({k: v for k, v in args.items() if k not in ('name', 'adjust')}, ['amount', 'person']); P = pick(args, n); nm_, adj = args.get('name'), args.get('adjust') or {}
        if nm_ != 'none' and nm_ not in styles.STYLES: out(dict(error='unknown style name', valid=list(styles.STYLES) + ['none'], got=nm_))
        if not isinstance(adj, dict) or any(k not in styles.KNOBS or isinstance(v, bool) or not isinstance(v, (int, float)) for k, v in adj.items()): out(dict(error='adjust must be an object of numbers; each number is ADDED to the value of the style', allowed={k: list(styles.BOUNDS[k]) for k in styles.KNOBS}))
        s = float(args.get('amount', 1.0))
        if (s <= 0 or nm_ == 'none') and not any(adj.values()): out(dict(error='nothing to do (no style and no adjust)'))
        for h in st['history']:
            if h['tool'] == 'style' and h['accepted'] and not h.get('undone') and any(L_['person'] in P for L_ in h['layers']):
                replaced.append((h['i'], h['layers'])); h['layers'] = [L_ for L_ in h['layers'] if L_['person'] not in P]; h['undone'] = not h['layers']
        running = before
        if replaced:
            import layer_export as le
            lr = le.export_layers(E, name='base', quick=True)
            if 'error' in lr: out(dict(error='renderer failed (layer stack)', detail=lr['error'][:200]))
            running = cv2.imread(os.path.join(ep, lr['png']))
        mode = 'done'; cmds = []; style_base = running
        for k in P: running, r_, style_info[k] = style_tool.make(running, people[k], ep, len(st['history']), k, nm_, s, adj); recipe += r_
        new = running
    elif tool == 'even_skin' and v6:
        check(args, ['amount', 'person'], ['amount']); s = float(args['amount']); P = pick(args, n)
        if s <= 0: out(dict(error='amount must be > 0'))
        running = before.copy(); mode = 'done'; cmds = []
        for k in P:
            pk = people[k]; running = se.even_skin(running, pk.soft, pk.core, pk.fw, s); fn = f'_ev_{len(st["history"])}_{k}.png'; fm = fn.replace('_ev_', '_em_')
            cv2.imwrite(os.path.join(ep, fn), running); cv2.imwrite(os.path.join(ep, fm), (pk.soft[..., 0] > 0).astype(np.uint8) * 255); recipe.append(dict(kind='even', pixel_file=fn, mask_file=fm, person=k))
        new = running
    elif tool == 'smooth' and not v6:
        check(args, ['strength', 'person'], ['strength']); s = args['strength']; P = pick(args, n)
        if s <= 0: out(dict(error='strength must be > 0'))
        cmds = [('filter.blur.surfaceBlur', dict(radius=12, threshold=30))]; mode = 'mask'; alpha = float(s)
        recipe = [dict(kind='smooth', radius=12, threshold=30, mask_scale=alpha, person=k) for k in P]
    elif tool == 'tone':
        check(args, ['redness_shift', 'brightness_shift', 'person']); cmds = []; mode = 'done'; P = pick(args, n)
        targs = {k: v for k, v in args.items() if k != 'person'}; running = before.copy(); tone_applied = {}
        for k in P:
            pk = people[k]; pk.cur = running.copy()         # each person is solved on their own skin; masks do not overlap, so the running image only matters outside this person's mask
            new, applied, lift_mask = apply_tone_v4(pk, targs)
            if new is None: out(dict(applied, person=k) if n > 1 else applied)
            running = new; tone_applied[k] = applied
            if 'colorBalance_midtone_red' in applied: recipe.append(dict(kind='tone_cb', p=applied['colorBalance_midtone_red'], mask_scale=applied.get('redness_blend', 1.0), person=k))
            if lift_mask is not None:
                fn = f'_tl_{len(st["history"])}_{k}.png'; cv2.imwrite(os.path.join(ep, fn), np.round(np.clip(lift_mask, 0, 1) * 255).astype(np.uint8))
                recipe.append(dict(kind='tone_lab', points=applied['lightness_curve'], mask_file=fn, person=k))
        for pk in people: pk.cur = before
        if n == 1: tone_applied = tone_applied[0]
    elif tool == 'heal':
        check(args, ['spot_ids'], ['spot_ids'])
        if st['spots_version'] != st['version'] or st['spots'] is None: out(dict(error='call observe first (the image changed since the last observe)'))
        byid = {s_['id']: s_ for s_ in st['spots']}
        if not isinstance(args['spot_ids'], list) or not args['spot_ids'] or any(i not in byid for i in args['spot_ids']): out(dict(error='spot_ids must be a non-empty list of ids from the last observe', valid=list(byid)))
        cmds = [('paint.spotHealing', dict(points=[[byid[i]['x'], byid[i]['y']]], size=int(max(6, 3 * byid[i]['r_px'])), hardness=50, opacity=100, flow=100, type='contentAware', sampleAllLayers=False)) for i in args['spot_ids']]; mode = 'raw'
        recipe = [dict(kind='heal', cmds=[dict(p_, sampleAllLayers=True) for _, p_ in cmds])]
    elif tool == 'reshape':
        if n > 1: out(dict(error='reshape is not available in group photos (the displacement map is built from one set of landmarks)'))
        check(args, ['face_width', 'jaw_width', 'chin_length', 'person']); pick(args, n)
        kw = {k: float(args.get(k, 0)) for k in ('face_width', 'jaw_width', 'chin_length')}
        if not any(kw.values()): out(dict(error='nothing to do (all three are 0)'))
        r = dr.build(E.L, W, H, smooth=0.04, **kw); cv2.imwrite(os.path.join(ep, '_map.png'), r['map16']); maps = ['_map.png']; S_new = r['S']
        cmds = [('filter.distort.displace', dict(horizontal=r['h'], vertical=r['h'], fit='stretch', undefinedAreas='repeat', mapDocument=0))]; mode = 'raw'; args = dict(kw)
        # source document must be the SECOND open document: run_mcp opens maps first, then current.png
        mapfile = f'_map_{len(st["history"])}.png'; cv2.imwrite(os.path.join(ep, mapfile), r['map16']); recipe = [dict(kind='reshape', h=r['h'], map_file=mapfile)]
    else: out(dict(error=f'unknown tool {tool}', tools=['observe', 'even_skin' if v6 else 'smooth', 'heal', 'tone', 'reshape', 'undo', 'reset', 'finish']))
    if mode != 'done':
        v, err = run_mcp(ep, cmds, maps)
        if v is None: out(dict(error='renderer failed', detail=err[:200]))
        if mode == 'mask':
            new = before.astype(np.float32)
            for k in P: sk = people[k].soft; new = new * (1 - sk * alpha) + v * sk * alpha
            new = np.clip(new, 0, 255).round().astype(np.uint8)
        else: new = v
    if not st.get('no_layers'):
        # T19b: the loop MEASURES what is delivered: re-render the whole layer stack (accepted edits + this one) in PhotoCraft and use that image as the result of this edit.
        # (T19: the numpy composite and the layered render differed by up to 2 grey levels / 0.055 a*, enough to cross a cap the loop thought it had kept.)
        import layer_export as le
        lr = le.export_layers(E, name='stack', extra=dict(tool=tool, i=len(st['history']), layers=recipe), quick=True)
        if 'error' in lr: out(dict(error='renderer failed (layer stack)', detail=lr['error'][:200]))
        lay = cv2.imread(os.path.join(ep, lr['png'])); layer_diff = round(float(np.abs(lay.astype(np.float32) - new.astype(np.float32)).mean()), 3); new = lay
    else: layer_diff = None
    dvn = af.detect_padded(new) if n > 1 else None; mls = [p.metrics(new, S_new, dvn) for p in people]

    def within(m_):
        ok_cos = m_['cos_redetect'] >= COS_MIN or (m_['cos_redetect'] != m_['cos_redetect'] and m_['cos_fixedkps'] >= COS_MIN)
        return ok_cos, bool(ok_cos and abs(m_['dL']) <= DL_CAP and abs(m_['da']) <= DA_CAP and abs(m_['db']) <= DB_CAP and m_['texture_kept'] >= TEX_KEEP_MIN)
    oks = [within(m_) for m_ in mls]; ok = all(o_[1] for o_ in oks)
    m = mls[0] if n == 1 else [dict(person=k, **m_) for k, m_ in enumerate(mls)]
    rec = dict(tool=tool, args=args, metrics=m, accepted=True if not fb else bool(ok), within_budget=bool(ok), t=round(time.time() - t0, 1), i=len(st['history']))
    if tone_applied: rec['applied'] = tone_applied
    if style_info: rec['style'] = style_info; rec['replaced'] = replaced
    rec['layers'] = recipe; rec['layer_vs_numpy_mean_diff'] = layer_diff      # T19: how to rebuild this edit as editable layers (layer_export.py)
    if not rec['accepted']:
        for j, L_ in replaced: st['history'][j]['layers'] = L_; st['history'][j]['undone'] = False       # v7: refused, so the style that was there stays
        st['rejects'] += 1; rbt[tool] = rbt.get(tool, 0) + 1; st['history'].append(rec); E.save()
        reasons = []
        for k, (m_, (ok_cos, ok_)) in enumerate(zip(mls, oks)):
            pre = f'person {k}: ' if n > 1 else ''
            reasons += [pre + x for x, c in (('identity cosine below %.2f' % COS_MIN, not ok_cos), ('|dL*| above %.1f' % DL_CAP, abs(m_['dL']) > DL_CAP), ('|da*| above %.1f' % DA_CAP, abs(m_['da']) > DA_CAP), ('|db*| above %.1f' % DB_CAP, abs(m_['db']) > DB_CAP), ('skin texture kept below %.2f (skin would look waxy)' % TEX_KEEP_MIN, m_['texture_kept'] < TEX_KEEP_MIN)) if c]
        o = dict(accepted=False, reverted=True, reason=reasons, measured=shown(m), rejected_attempts=st['rejects'], max_rejected_attempts_total=MAX_REJECT, rejected_by_tool=rbt, max_rejected_attempts_per_tool=MAX_REJECT_TOOL)
        if n > 1: o['failed_persons'] = [k for k, o_ in enumerate(oks) if not o_[1]]
        bad = [mls[k] for k in P if not oks[k][1]] or [mls[k] for k in P]
        if tool == 'tone':      # hint: tone is normalised, so scaling the TARGET by (cap*0.8)/|measured| should land inside the cap
            sc = min([0.8 * cap / abs(val) for m_ in bad for val, cap in ((m_['dL'], DL_CAP), (m_['da'], DA_CAP), (m_['db'], DB_CAP)) if abs(val) > cap] or [1.0])
            if sc < 1.0: o['hint'] = {k: round(float(args[k]) * sc, 2) for k in ('redness_shift', 'brightness_shift') if k in args}; o['hint_meaning'] = 'tone targets scaled down so the measured shift should fall inside the cap'
        elif tool == 'smooth' and any(m_['texture_kept'] < TEX_KEEP_MIN for m_ in bad): o['hint'] = dict(strength=round(float(args['strength']) * 0.6, 2))
        elif tool == 'even_skin': o['hint'] = dict(amount=round(float(args['amount']) * 0.6, 2))
        elif tool == 'style':
            # the hint is TRIED on this picture first (numpy composite, limits with a margin): the scaled guesses of v6, and the fixed step of the first v7, could still be refused (T31, T32 S7)
            grain_only = all(within(m_)[0] and abs(m_['dL']) <= DL_CAP and abs(m_['da']) <= DA_CAP and abs(m_['db']) <= DB_CAP for m_ in bad)
            fits = lambda m_: (m_['cos_redetect'] if m_['cos_redetect'] == m_['cos_redetect'] else m_['cos_fixedkps']) >= COS_MIN + 0.01 and abs(m_['dL']) <= DL_CAP - 0.3 and abs(m_['da']) <= DA_CAP - 0.2 and abs(m_['db']) <= DB_CAP - 0.2 and m_['texture_kept'] >= TEX_KEEP_MIN + 0.01
            h_ = style_tool.suggest(style_base, [people[k] for k in P if not oks[k][1]] or [people[k] for k in P], args['name'], float(args.get('amount', 1.0)), args.get('adjust') or {}, grain_only, fits)
            if h_: o['hint'], o['hint_meaning'] = h_[0], h_[1] + ' (tried on this picture: it fits the limits)'
            else: o['hint_meaning'] = 'no lighter version of this look fits the limits on this face: choose another look, or finish with what is there'
            o['picture_now'] = 'unchanged: the last accepted style is still in place' if replaced else 'unchanged'
        if v6 and tool == 'tone' and 'hint' not in o: o['hint'] = {k: round(float(args[k]) * 0.7, 2) for k in ('redness_shift', 'brightness_shift') if k in args}; o['hint_meaning'] = 'smaller targets: the lightness and colour were inside the caps but another limit was not'
        out(o)
    cv2.imwrite(os.path.join(ep, f'v{rec["i"]}.png'), before); cv2.imwrite(os.path.join(ep, 'current.png'), new)
    st['history'].append(rec); st['version'] += 1
    if tool == 'reshape': st['reshaped'] = True; np.save(os.path.join(ep, '_S.npy'), S_new.astype(np.float32))
    E.save()
    o = dict(accepted=True, tool=tool)
    if fb: o.update(measured=shown(m))
    if style_info:
        o['skin_only_what_was_set'] = style_info[P[0]] if n == 1 else {str(k): v for k, v in style_info.items()}
        if replaced: o['note'] = 'this replaced the earlier style of the same person'
    out(o)


if __name__ == '__main__':
    main()
