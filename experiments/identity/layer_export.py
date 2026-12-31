"""T19 (2026-12-20): deliver the accepted edits of an episode as an EDITABLE layer stack (.pcraft) instead of only a flattened PNG.

agent_env.py still decides and measures with the numpy composite (so earlier results stay comparable); every accepted edit also records a `layers` recipe in state.json.
export_layers(E) replays those recipes into one PhotoCraft document:
  background = input.png
  smooth  -> stamp-visible layer + surfaceBlur(radius 12, threshold 30) + our soft skin mask x strength as layer mask   (edit: mask, opacity, hide, delete; blur radius is baked in)
  heal    -> empty layer + spotHealing(sampleAllLayers) per spot                                                          (edit: hide, delete, opacity)
  tone    -> colorBalance adjustment layer (mask = soft x blend) + exposure adjustment layer (mask = soft)               (edit: parameters, mask, opacity)
  reshape -> stamp-visible layer + displace with the saved map                                                           (edit: hide, delete, opacity)
  tone_lab (T24, brightness) -> Curves adjustment layer on the lightness channel, mask saved by agent_env (skin x highlight protection x amount)   (edit: curve, mask, opacity)
  even (T30, v6)      -> pixel layer holding the evened skin, person's skin area as layer mask                                (edit: mask, opacity, hide, delete; the evening itself is baked in)
  curve (T32, v7)     -> Curves adjustment layer on L and/or a, b with its own mask (burn, dodge, light, colour of a style)             (edit: curve, mask, opacity)
If any edit of the episode is a tone_lab or curve layer the WHOLE document is converted to Lab mode first; otherwise it stays RGB as before. ('tone_ex' is kept to replay episodes made before T24.)
Then it renders the flattened stack and compares it with current.png and with the measured metrics, so the claim "delivered = measured" is checked per episode, not assumed.
Tested on one development image only (see experiments/photocraft_mcp/T19_adjustment_layer_results.md). Smart filters were tried and failed (flattened render was black), so they are not used.
Group photos (T20): every layer that uses a mask carries a `person` index and gets that person's mask, so each person's edits are separate layers."""
import json, os
import cv2
import numpy as np
import arcface as af
from mcp_client import Mcp


def _recipes(E):
    return [h for h in E.st['history'] if h['accepted'] and not h.get('undone') and h.get('layers')]


def export_layers(E, name='final', extra=None, quick=False, people=None):
    """extra = one not-yet-recorded edit (dict tool, i, layers) replayed on top of the accepted ones; quick = only render the stack (no .pcraft, no metrics): used by agent_env to MEASURE the delivered image inside the loop."""
    recs = _recipes(E) + ([extra] if extra else []); ep = E.ep; people = people or [E]; n = len(people)
    out = dict(name=name, n_layers=0, steps=[])
    # masks first: one grayscale PNG per masked layer (soft x factor, 8 bit)
    jobs = []; k = 0
    for h in recs:
        for L in h['layers']:
            L = dict(L)
            if L['kind'] in ('smooth', 'tone_cb', 'tone_ex'):
                f = float(np.clip(L['mask_scale'], 0, 1))
                if f * 255 < 0.5: continue       # an all-black mask loads as an EMPTY selection, and PhotoCraft then makes a WHITE (full-strength) layer mask: T20 found a 0.0-blend colour layer applied at 100%. A zero-strength layer is simply left out.
                fn = f'_lm_{k}.png'; k += 1
                cv2.imwrite(os.path.join(ep, fn), np.round(E.soft_of(L.get('person', 0)) * f * 255).astype(np.uint8)); L['mask_file'] = fn
            elif L['kind'] in ('tone_lab', 'curve') and cv2.imread(os.path.join(ep, L['mask_file']), 0).max() == 0: continue        # same empty-mask trap as above
            jobs.append((h['tool'], h['i'], L))
    m = Mcp(ep, ep); log = []
    try:
        def call(cmd, params=None):
            ok, t = m.tool('command_run', dict(id=cmd, params=params or {}))
            log.append((cmd, ok, t[:120]))
            if not ok: raise RuntimeError(f'{cmd} failed: {t[:300]}')
            return t
        ok, t = m.tool('doc_open', dict(path='input.png'))
        if not ok: raise RuntimeError('open input failed ' + t[:200])
        idx = {}                                                      # mask / map file -> document index
        for tool, i, L in jobs:
            for key in ('mask_file', 'map_file', 'pixel_file'):
                if L.get(key):
                    ok, t = m.tool('doc_open', dict(path=L[key]))
                    if not ok: raise RuntimeError('open helper failed ' + t[:200])
                    idx[L[key]] = json.loads(t)['index']
        is_lab = any(L['kind'] in ('tone_lab', 'curve') for _, _, L in jobs)
        if is_lab:
            for _, _, L in jobs:         # Apply Image copies raw channel values, so the evened picture must be in the same colour mode as the document (T30: without this the layer came out in wrong colours)
                if L['kind'] == 'even': m.tool('doc_select', dict(index=idx[L['pixel_file']])); call('image.mode.lab')
        m.tool('doc_select', dict(index=0))
        if is_lab: call('image.mode.lab')

        def with_mask(fn):
            call('select.loadSelection', dict(document=idx[fn], channel='composite'))
        for tool, i, L in jobs:
            nm = f"{tool} #{i} {L.get('label', L['kind'])}" + (f" person {L['person']}" if n > 1 and 'person' in L else '')
            if L['kind'] == 'smooth':
                call('layer.stampVisible'); call('layer.renameLayer', dict(name=nm)); call('filter.blur.surfaceBlur', dict(radius=L['radius'], threshold=L['threshold']))
                with_mask(L['mask_file']); call('layer.layerMask.revealSelection'); m.tool('command_run', dict(id='select.deselect', params={}))
            elif L['kind'] == 'even':
                call('layer.stampVisible'); call('layer.renameLayer', dict(name=nm)); call('image.applyImage', dict(source=dict(document=idx[L['pixel_file']], layer='merged', channel='composite'), blending='normal', opacity=100))
                with_mask(L['mask_file']); call('layer.layerMask.revealSelection'); m.tool('command_run', dict(id='select.deselect', params={}))
            elif L['kind'] == 'heal':
                call('layer.new.layer', dict(name=nm))
                for p in L['cmds']: call('paint.spotHealing', p)
            elif L['kind'] == 'tone_cb':
                with_mask(L['mask_file']); call('layer.newAdjustmentLayer.colorBalance', dict(shadows=[0, 0, 0], midtones=[L['p'], 0, 0], highlights=[0, 0, 0], preserveLuminosity=True, name=nm)); m.tool('command_run', dict(id='select.deselect', params={}))
            elif L['kind'] == 'tone_ex':
                with_mask(L['mask_file']); call('layer.newAdjustmentLayer.exposure', dict(exposure=L['exposure'], offset=0, gamma=1, name=nm)); m.tool('command_run', dict(id='select.deselect', params={}))
            elif L['kind'] == 'tone_lab':
                with_mask(L['mask_file']); call('layer.newAdjustmentLayer.curves', dict(name=nm)); call('layer.setAdjustment', dict(lightness=L['points'])); m.tool('command_run', dict(id='select.deselect', params={}))
            elif L['kind'] == 'curve':
                with_mask(L['mask_file']); call('layer.newAdjustmentLayer.curves', dict(name=nm)); call('layer.setAdjustment', dict(L['curves'])); m.tool('command_run', dict(id='select.deselect', params={}))
            elif L['kind'] == 'reshape':
                call('layer.stampVisible'); call('layer.renameLayer', dict(name=nm)); call('filter.distort.displace', dict(horizontal=L['h'], vertical=L['h'], fit='stretch', undefinedAreas='repeat', mapDocument=idx[L['map_file']]))
            else: raise RuntimeError('unknown layer kind ' + L['kind'])
            out['steps'].append(nm)
        m.tool('doc_select', dict(index=0))
        ok, t = m.tool('doc_export', dict(path=f'_{name}_layered.png'))
        if not ok: raise RuntimeError('export failed ' + t[:200])
        if not quick:
            ok, t = m.tool('doc_save', dict(path=f'{name}.pcraft'))
            if not ok: raise RuntimeError('save failed ' + t[:200])
    except Exception as e:
        out['error'] = str(e)[:400]; return out
    finally: m.close()
    out['n_layers'] = len(jobs); lay = cv2.imread(os.path.join(ep, f'_{name}_layered.png')); cur = E.cur; out['png'] = f'_{name}_layered.png'
    if quick: return out
    d = np.abs(lay.astype(np.float32) - cur.astype(np.float32))
    S = np.load(os.path.join(ep, '_S.npy')) if E.st.get('reshaped') else None
    pick_ = lambda m_: {k: m_[k] for k in ('dL', 'da', 'db', 'texture_ratio', 'texture_kept', 'cos_redetect')}
    dl_, dc_ = (af.detect_padded(lay), af.detect_padded(cur)) if n > 1 else (None, None)
    ml = [pick_(p.metrics(lay, S, dl_)) for p in people]; mc = [pick_(p.metrics(cur, S, dc_)) for p in people]
    if n == 1: ml, mc = ml[0], mc[0]
    out.update(pcraft=f'{name}.pcraft', layered_png=f'_{name}_layered.png', pixel_diff_vs_measured=dict(mean=round(float(d.mean()), 3), p99_9=round(float(np.percentile(d, 99.9)), 2), max=round(float(d.max()), 1)),
               metrics_layered=ml, metrics_measured=mc)
    return out
