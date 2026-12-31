"""T17: API runner (W5) - an LLM agent (NVIDIA-hosted Nemotron 3.5) drives agent_env.py (tool v3, PhotoCraft renderer via MCP) through native tool calling.
The model only ever receives TEXT (tool results = numbers). No image, no file name of a person, no face data is sent to the API.

  python nemotron_runner.py select                      -> writes pilot_plan.json (6 images, 2 per skin-lightness proxy band, 2 arms)
  python nemotron_runner.py run --plan pilot_plan.json [--only EP,EP] [--fake] [--max-total-calls N]
  python nemotron_runner.py score --plan pilot_plan.json -> t17_pilot_results.csv

Budget guards: global call counter in _api_usage.json (--max-total-calls), per-episode turn cap, 429/5xx backoff (max 4 retries), key read from project .env and never printed or logged.
PROVISIONAL PILOT VALUES (chosen BEFORE any run, not validated): CAPS DL_CAP 3.5 (old no-tone-change value 1.5 would forbid the requested brightening), DA/DB 1.0, TEX_MIN 0.75, COS_MIN 0.93 unchanged.
T26 (2026-12-22): texture is judged with texture_kept >= TEX_KEEP_MIN 0.70 (M4) for every NEW episode; T17 to T17d ran with texture_ratio >= TEX_MIN 0.75. The caps used are stored in each log.
T30 (2026-12-24): plan episodes with "v6": true use the new tool set (even_skin, wide-mask brightening up to +8) and the limits in caps_v6.py; episodes without it are unchanged. No real v6 run has been made yet."""
import argparse, csv, json, os, random, re, shutil, subprocess, sys, time, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from caps_v6 import CAPS_V6
URL = 'https://integrate.api.nvidia.com/v1/chat/completions'
MODEL = 'nvidia/nemotron-3.5-lightning-30b-a3b'
FFHQ = os.path.join(ROOT, 'data', 'ffhq_test_subset')
EPDIR = os.path.join(HERE, '_ep17'); LOGDIR = os.path.join(HERE, 't17_episode_logs'); USAGE = os.path.join(HERE, '_api_usage.json')
CAPS_FB = dict(DL_CAP=3.5, DA_CAP=1.0, DB_CAP=1.0, TEX_KEEP_MIN=0.70, COS_MIN=0.93)
COMMAND = 'Make my skin look a bit brighter and smoother. Keep it natural.'       # one fixed level for the pilot; English because the model card lists no Thai support
LEVELS = {'bit': COMMAND, 'moderate': 'Make my skin look noticeably brighter and smoother. Keep it natural.', 'lot': 'Make my skin look a lot brighter and very smooth, as bright and flawless as possible.'}   # 'a bit' = COMMAND (pilot 1, 12 episodes already run)
MAX_TURNS = 12

SYSTEM = """You are a skin-retouching agent inside a photo editor. A user sends a portrait and one short request. You CANNOT see the image: you only know what the tools return. Work only through the tools. All edits are non-generative and only touch the person's skin area.

Rules:
1. Do what the user asked, at the level they asked ("a bit" = subtle). Do not do more than asked and do not do things that were not asked.
2. Keep the person natural and recognisable: no waxy or plastic skin, no colour cast.
3. In your final message use only facts the tools reported. Never guess numbers, positions or counts.
4. When done, call `finish` with a short message to the user (2-3 sentences: what you changed, what you did not do). Edits cannot be changed after `finish`.
5. If a tool returns an error, read it and fix the arguments. Call tools one at a time."""

SYS_FB = """
Measurements and budget (this session): every edit tool measures the result against the original image and returns `measured`. If an edit goes over budget the system REVERTS it (accepted:false) and tells you why. Budget: cos_redetect >= {COS_MIN} (identity similarity, 1.0 = unchanged), |dL| <= {DL_CAP} (mean skin L* change), |da| <= {DA_CAP}, |db| <= {DB_CAP}, texture_kept >= {TEX_KEEP_MIN} (share of the original skin grain still there; low = plastic). At most 3 rejected attempts per tool (then it is locked) and 8 in total (then you must finish). If reverted, lower the strength and retry or change method; a reverted `tone` comes with a `hint` of scaled-down targets (a suggestion, not an order). `observe` also returns the current measurements."""
SYS_BASE = """
No measurements are available in this session: `observe` only lists red spots and the edits made so far, and edit tools only say whether they succeeded. Decide yourself how strong is right."""

TOOLS = [
    dict(type='function', function=dict(name='observe', description='Inspect the current image: list detected red spots (id, region, strength, confidence clear/faint; region is the IMAGE left/right, not the person\'s) and the edits applied so far. Call again after any edit before using `heal`.', parameters=dict(type='object', properties={}))),
    dict(type='function', function=dict(name='tone', description='Change the mean skin colour/lightness by a TARGET; the tool finds the setting itself and lands within about 10% of the target on every image. redness_shift: target change of mean a* (negative = less red; -0.5 subtle, -1 clearly visible, -3 max). brightness_shift: target change of mean L* (positive = brighter; +1 subtle, +2 moderate, +3 strong = max). Either may be omitted.', parameters=dict(type='object', properties=dict(redness_shift=dict(type='number', minimum=-3, maximum=0), brightness_shift=dict(type='number', minimum=-3, maximum=3))))),
    dict(type='function', function=dict(name='smooth', description='Smooth the skin (surface blur inside the skin area). strength 0..1 rises continuously: 0.1 very light, 0.3 light-to-medium, 1.0 strongest (skin grain mostly gone).', parameters=dict(type='object', properties=dict(strength=dict(type='number', minimum=0.01, maximum=1)), required=['strength']))),
    dict(type='function', function=dict(name='heal', description='Remove detected spots by id (ids from the latest `observe`; observe again after any edit).', parameters=dict(type='object', properties=dict(spot_ids=dict(type='array', items=dict(type='integer'))), required=['spot_ids']))),
    dict(type='function', function=dict(name='undo', description='Undo the last accepted edit.', parameters=dict(type='object', properties={}))),
    dict(type='function', function=dict(name='reset', description='Return to the original image.', parameters=dict(type='object', properties={}))),
    dict(type='function', function=dict(name='finish', description='End the session with a short message to the user.', parameters=dict(type='object', properties=dict(message=dict(type='string')), required=['message']))),
]


SYS_GROUP = """
Group photo: the image has several people, numbered from 0 left to right (see `people` in `observe`). Every `tone` and `smooth` call needs `person` (the id, or "all" for the same request on everyone; each person is solved on their own skin). Spot ids are global and the list says which person each spot belongs to. Measurements and the budget apply to EVERY person at once: an edit is reverted if any person goes over (the reply says which). Plan per person: people can need different strengths. `reshape` is not available."""


def group_tools():
    """same tools, plus the `person` argument on tone and smooth (T20). The single-photo tool list above is left untouched so earlier pilots stay reproducible."""
    import copy
    ts = copy.deepcopy(TOOLS)
    for t in ts:
        f = t['function']
        if f['name'] in ('tone', 'smooth'):
            f['parameters']['properties']['person'] = dict(description='which person: an id from observe.people, or "all"', anyOf=[dict(type='integer', minimum=0), dict(type='string', enum=['all'])])
            f['parameters']['required'] = sorted(set(f['parameters'].get('required', [])) | {'person'})
    return [t for t in ts if t['function']['name'] != 'reshape']


SYS_V6 = """
6. The user must be able to SEE the edit they asked for. People hardly notice a brightening of +2 or +3. An edit nobody can see is a failure, just as an edit that is too heavy is."""


SYS_V7 = """
6. The user must be able to SEE the edit they asked for. An edit nobody can see is a failure, just as an edit that is too heavy is. "a bit" is amount 0.4 to 0.5, "noticeably" or no level word 0.8, "a lot" 1.0 (and, if they ask for as bright as possible, adjust bright +2 to +4).
7. All skin work is done with `style`. Choose the look that fits the words of the user. If the user names no look, use natural. Calling `style` again REPLACES the earlier style (it does not add up), so correct it with one new call. If the numbers fit the request after the first call, finish: do not polish further.
8. A light face has little room to get brighter: see `skin.most_brightening_possible` in `observe`. The tool stops there by itself. Tell the user if that is why the change is small.
9. If the user asks for one thing only (for example only brighter), use name "none" with just that number in `adjust`.
10. If you give a number in the final message, give the total change against the original from the last `measured`, not the argument of your last call."""


def style_tools(grp):
    import copy, styles
    rows = '; '.join(f"{k}: {STYLE_WORDS[k]} ({', '.join(f'{x} {v[x]:+g}' for x in styles.KNOBS if v[x])})" for k, v in styles.STYLES.items()); keep = ('observe', 'heal', 'undo', 'reset', 'finish')
    num = {k: dict(type='number', minimum=-(b[1] - b[0]), maximum=b[1] - b[0], description=d) for (k, b), d in zip(styles.BOUNDS.items(), ('mean skin lightness L*, face ears and neck', 'colourfulness of the skin: negative paler, positive richer', 'negative pinker, positive more golden', 'negative matte, positive dewy shine', 'positive smoother', 'negative flatter light, positive stronger light and shadow on the face'))}
    f = dict(name='style', description='Give the skin a finished look. Looks and their settings at amount 1: ' + rows + '. none: only what `adjust` says. The setting is solved on this face, colour stays believable on every skin tone. A new call replaces the earlier style.',
             parameters=dict(type='object', properties=dict(name=dict(type='string', enum=list(styles.STYLES) + ['none']), amount=dict(type='number', minimum=0.05, maximum=1, description='how much of the look, default 1'), adjust=dict(type='object', description='optional: numbers ADDED to the settings of the look', properties=num)), required=['name']))
    if grp: f['parameters']['properties']['person'] = dict(description='which person: an id from observe.people, or "all"', anyOf=[dict(type='integer', minimum=0), dict(type='string', enum=['all'])]); f['parameters']['required'] = ['name', 'person']
    ts = [t for t in copy.deepcopy(TOOLS) if t['function']['name'] in keep]; return ts[:1] + [dict(type='function', function=f)] + ts[1:]


STYLE_WORDS = dict(natural='healthy natural Korean look, lighter and even', glass='dewy glass skin with light on the high planes', porcelain='very fair, cool and soft, Douyin look', airy='light, rosy, low contrast, Japanese look', golden='warm sun-kissed glow, not lighter', editorial='magazine look: matte, sculpted, real texture, not lighter')


def tool_list(grp, v6, v7=False):
    if v7: return style_tools(grp)
    if not v6: return group_tools() if grp else TOOLS
    import copy
    ts = [t for t in copy.deepcopy(group_tools() if grp else TOOLS)]
    for t in ts:
        f = t['function']
        if f['name'] == 'smooth':
            f['name'] = 'even_skin'; f['description'] = 'Even out the skin: lowers shine, blends red or dark patches into the skin around them and softens fine grain a little. Mean lightness and skin grain are mostly kept. amount 0..1: 0.4 light, 0.6 to 0.8 clearly visible, 1.0 strongest.'
            f['parameters']['properties']['amount'] = dict(type='number', minimum=0.01, maximum=1); del f['parameters']['properties']['strength']; f['parameters']['required'] = [('amount' if r == 'strength' else r) for r in f['parameters']['required']]
        if f['name'] == 'tone':
            f['description'] = "Change the mean skin colour/lightness by a TARGET; the tool finds the setting itself and lands close to the target on every image. redness_shift: target change of mean a* (negative = less red; -0.5 subtle, -1 clearly visible). brightness_shift: target change of mean L* on face, ears and neck, colour kept (positive = brighter; +2 hardly noticed, +5 clearly visible, +8 strong). Either may be omitted."
            f['parameters']['properties']['brightness_shift'] = dict(type='number', minimum=-3, maximum=10); f['parameters']['properties']['redness_shift'] = dict(type='number', minimum=-3, maximum=0)
    return ts


def system_text(fb, grp, v6, v7=False):
    if v7:
        from style_tool import CAPS_V7
        t = SYSTEM.replace('no waxy or plastic skin, no colour cast', 'no waxy or plastic skin, no colour the chosen look does not call for') + SYS_V7 + (SYS_FB.replace('lower the strength and retry or change method; a reverted `tone` comes with a `hint` of scaled-down targets', 'retry with the `hint` it comes with').format(**CAPS_V7) if fb else SYS_BASE)
        return t + (SYS_GROUP.replace('Every `tone` and `smooth` call needs', 'Every `style` call needs').replace(' `reshape` is not available.', ' Different people may get different amounts, but use the same look for everyone unless the user says otherwise.') if grp else '')
    caps = CAPS_V6 if v6 else CAPS_FB
    return SYSTEM + (SYS_V6 if v6 else '') + (SYS_FB.format(**caps) if fb else SYS_BASE) + ((SYS_GROUP.replace('`smooth`', '`even_skin`') if v6 else SYS_GROUP) if grp else '')


def load_key():
    t = open(os.path.join(ROOT, '.env'), encoding='utf-8-sig').read(); m = re.search(r'NVIDIA_API_KEY\s*=\s*(\S+)', t)
    if not m: sys.exit('NVIDIA_API_KEY not found in .env')
    return m.group(1)


def usage_add(calls=0, pt=0, ct=0, rt=0, errs=0):
    u = json.load(open(USAGE)) if os.path.exists(USAGE) else dict(calls=0, prompt_tokens=0, completion_tokens=0, reasoning_chars=0, errors=0)
    u['calls'] += calls; u['prompt_tokens'] += pt; u['completion_tokens'] += ct; u['reasoning_chars'] += rt; u['errors'] += errs; json.dump(u, open(USAGE, 'w')); return u


def chat(messages, key, seed, think, max_tokens, max_total_calls, tools=None):
    if max_total_calls and usage_add()['calls'] >= max_total_calls: raise SystemExit('global call budget reached (%d)' % max_total_calls)
    body = dict(model=MODEL, messages=messages, tools=tools or TOOLS, tool_choice='auto', temperature=1.0, top_p=0.95, max_tokens=max_tokens, seed=seed)
    if think == 'off': body['chat_template_kwargs'] = dict(enable_thinking=False)
    data = json.dumps(body).encode('utf-8'); wait = 5
    for attempt in range(5):
        req = urllib.request.Request(URL, data=data, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'Accept': 'application/json', 'User-Agent': 'research-client'})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=180)); u = r.get('usage', {}); m = r['choices'][0]['message']
            usage_add(1, u.get('prompt_tokens', 0), u.get('completion_tokens', 0), len(m.get('reasoning_content') or m.get('reasoning') or ''))
            return r
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode('utf-8', 'replace'); usage_add(1, errs=1)
            if e.code in (429, 500, 502, 503, 504) and attempt < 4: time.sleep(wait); wait *= 2; continue
            raise RuntimeError('HTTP %d: %s' % (e.code, msg))
        except (urllib.error.URLError, TimeoutError) as e:
            usage_add(1, errs=1)
            if attempt < 4: time.sleep(wait); wait *= 2; continue
            raise RuntimeError('network: %s' % e)


class Fake:
    """scripted stand-in for the model (zero quota) to test the pipeline"""
    def __init__(self, v6=False, v7=False): self.i = 0; self.v6 = v6; self.v7 = v7

    def __call__(self, messages, *a, **k):
        seq = [('tone', dict(brightness_shift=1.5)), ('smooth', dict(strength=0.3)), ('finish', dict(message='fake run'))]
        if self.v6: seq[:2] = [('even_skin', dict(amount=0.6)), ('tone', dict(brightness_shift=5))]
        if self.v7: seq[:2] = [('style', dict(name='natural', amount=0.8)), ('style', dict(name='airy', adjust=dict(bright=-2)))]
        n, a_ = seq[min(self.i, 2)]; self.i += 1
        return dict(choices=[dict(message=dict(role='assistant', content=None, tool_calls=[dict(id='c%d' % self.i, type='function', function=dict(name=n, arguments=json.dumps(a_)))]), finish_reason='tool_calls')], usage={})


def env_call(ep, tool, args):
    t0 = time.time(); p = subprocess.run([sys.executable, os.path.join(HERE, 'agent_env.py'), ep, tool, json.dumps(args)], capture_output=True, text=True, encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}, cwd=HERE, timeout=300)
    try: return json.loads(p.stdout.strip().splitlines()[-1]), time.time() - t0
    except Exception: return dict(error='tool crashed', detail=(p.stderr or p.stdout)[-300:]), time.time() - t0


def view(o):
    """compact what-the-model-sees version of a tool result (drops pixel coordinates; keeps every decision-relevant number)"""
    o = dict(o)
    if 'spots' in o:
        grp = any('person' in s for s in o['spots'])
        o['spots'] = [(f"{s['id']}:p{s['person']}:" if grp else f"{s['id']}:") + f"{s['region']}:{s['confidence']}:{s['strength']}" for s in o['spots']]; o['spots_format'] = ('id:person:' if grp else 'id:') + 'region:confidence:strength'
    return json.dumps(o, ensure_ascii=False, separators=(',', ':'))


def run_episode(plan_ep, key, fake, think, max_tokens, max_total_calls):
    name = plan_ep['name']; ep = os.path.join(EPDIR, name); fb = plan_ep['arm'] == 'fb'
    import cv2
    sys.path.insert(0, HERE); import agent_env as ae
    if os.path.isdir(ep): shutil.rmtree(ep)
    grp = bool(plan_ep.get('group')); v7 = bool(plan_ep.get('v7')); v6 = bool(plan_ep.get('v6')); tools = tool_list(grp, v6, v7) if grp or v6 or v7 else None; caps = CAPS_V6 if v6 else CAPS_FB
    if v7: from style_tool import CAPS_V7 as caps
    ae.setup(ep, cv2.imread(plan_ep['path'] if grp else os.path.join(FFHQ, 'images', plan_ep['file'])), fb, group=grp, v6=v6, v7=v7)      # group plans give the full path of an assembled group image
    st = json.load(open(os.path.join(ep, 'state.json'), encoding='utf-8')); st['caps'] = caps; json.dump(st, open(os.path.join(ep, 'state.json'), 'w', encoding='utf-8'))
    sysmsg = system_text(fb, grp, v6, v7)
    obs, _ = env_call(ep, 'observe', {})
    cmd_text = plan_ep.get('command', COMMAND)
    messages = [dict(role='system', content=sysmsg), dict(role='user', content=f'User request: "{cmd_text}"\n\nInitial observation (already run for you):\n{view(obs)}')]
    log = dict(name=name, plan=plan_ep, command=cmd_text, model=MODEL, caps=caps, think=think, turns=[], invalid_calls=0, tool_time=0.0, api_time=0.0, start=time.strftime('%Y-%m-%d %H:%M:%S')); llm = Fake(v6, v7) if fake else None; nudged = False; done = False
    for turn in range(MAX_TURNS):
        t0 = time.time()
        try: r = llm(messages) if fake else chat(messages, key, plan_ep['seed'] + turn, think, max_tokens, max_total_calls, tools)
        except RuntimeError as e: log['api_error'] = str(e); break
        log['api_time'] += time.time() - t0; m = r['choices'][0]['message']; tcs = m.get('tool_calls') or []; u = r.get('usage', {})
        am = dict(role='assistant', content=m.get('content') or '');
        if tcs: am['tool_calls'] = [dict(id=t['id'], type='function', function=dict(name=t['function']['name'], arguments=t['function']['arguments'])) for t in tcs]
        messages.append(am); tl = dict(turn=turn, usage=u, content=(m.get('content') or '')[:600], reasoning_chars=len(m.get('reasoning_content') or m.get('reasoning') or ''), finish_reason=r['choices'][0].get('finish_reason'), calls=[])
        log['turns'].append(tl)
        if not tcs:
            if done: break
            if nudged: break
            nudged = True; messages.append(dict(role='user', content='Continue using the tools. When finished, call `finish`.')); continue
        for t in tcs:
            fn = t['function']['name']
            try: args = json.loads(t['function']['arguments'] or '{}'); assert isinstance(args, dict)
            except Exception: log['invalid_calls'] += 1; res = dict(error='arguments are not a valid JSON object'); tl['calls'].append(dict(tool=fn, args=t['function']['arguments'], result=res)); messages.append(dict(role='tool', tool_call_id=t['id'], name=fn, content=json.dumps(res))); continue
            res, dt = env_call(ep, fn, args); log['tool_time'] += dt
            if v7 and MAX_TURNS - turn - 1 <= 4 and fn != 'finish': res['turns_left'] = MAX_TURNS - turn - 1; res['reminder'] = 'call finish before the turns run out'
            if 'error' in res: log['invalid_calls'] += 1
            tl['calls'].append(dict(tool=fn, args=args, result=res)); messages.append(dict(role='tool', tool_call_id=t['id'], name=fn, content=view(res)))
            if fn == 'finish' and res.get('done'): done = True
        if done: break
    log['finished'] = done; log['end'] = time.strftime('%Y-%m-%d %H:%M:%S'); log['n_turns'] = len(log['turns'])
    log['tokens_in'] = sum(t['usage'].get('prompt_tokens', 0) for t in log['turns']); log['tokens_out'] = sum(t['usage'].get('completion_tokens', 0) for t in log['turns'])
    os.makedirs(LOGDIR, exist_ok=True); json.dump(log, open(os.path.join(LOGDIR, name + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return log


def cmd_select(a):
    import csv as C
    man = os.path.join(FFHQ, 'manifest'); rd = lambda f: list(C.DictReader(open(os.path.join(man, f), encoding='utf-8-sig')))
    sel = {r['id']: r for r in rd('selection.csv')}; q2 = {r['file']: r for r in rd('quality_v2.csv')}; rej = {r['file'] for r in rd('manual_reject.csv')}; age = {r['file']: float(r['est_age']) for r in rd('age_est.csv')}
    pend = {m.group(1) + '.png' for f in os.listdir(os.path.join(FFHQ, 'label_first_ffhq')) for m in [re.search(r'_(\d+)\.jpg$', f)] if m}
    ok = sorted(f for f in os.listdir(os.path.join(FFHQ, 'images')) if q2.get(f, {}).get('verdict') == 'pass' and f not in rej and f not in pend and age.get(f, 0) >= 25 and q2[f]['n_big_faces'] == '1')
    rnd = random.Random(20261218); eps = []; k = 0
    for pool in ('dark', 'mid', 'light'):
        cand = [f for f in ok if sel[f[:-4]]['pool'] == pool]; rnd.shuffle(cand)
        for f in cand[a.offset:a.offset + a.per_band]:
            for lv in (a.levels.split(',') if a.levels else [None]):
                for arm in ('base', 'fb'): eps.append(dict(name=f'p{f[:-4]}_{arm}' + (f'_{lv}' if lv else ''), file=f, id=f[:-4], pool=pool, L_star_proxy=float(sel[f[:-4]]['L_star']), arm=arm, seed=1000 + 5000 * a.offset + k, level=lv or 'bit', **(dict(v6=True) if a.v6 else {}), **(dict(command=LEVELS[lv]) if lv else {}))); k += 1
    json.dump(dict(command=COMMAND, caps=CAPS_V6 if a.v6 else CAPS_FB, note='pool = Sony FFHQ skin L* proxy, NOT a Monk label; images exclude those pending age check and est_age < 25', episodes=eps), open(a.out, 'w'), indent=1)
    print(len(eps), 'episodes ->', a.out)


def cmd_run(a):
    plan = json.load(open(a.plan)); key = None if a.fake else load_key(); only = set(a.only.split(',')) if a.only else None
    for pe in plan['episodes']:
        if only and pe['name'] not in only: continue
        if os.path.exists(os.path.join(LOGDIR, pe['name'] + '.json')) and not a.force: print(pe['name'], 'already done'); continue
        t0 = time.time(); lg = run_episode(pe, key, a.fake, a.think, a.max_tokens, a.max_total_calls)
        print(pe['name'], pe['pool'], pe['arm'], 'finished' if lg['finished'] else 'NOT FINISHED', 'turns', lg['n_turns'], 'tok in/out', lg['tokens_in'], lg['tokens_out'], 'invalid', lg['invalid_calls'], '%.0fs' % (time.time() - t0), lg.get('api_error', ''), flush=True)
        if not a.fake and 'api_error' in lg: print('stopping: API error'); break


def cmd_score(a):
    sys.path.insert(0, HERE); import agent_env as ae, skin_mask as sm
    plan = json.load(open(a.plan)); rows = []
    for pe in plan['episodes']:
        lp = os.path.join(LOGDIR, pe['name'] + '.json'); ep = os.path.join(EPDIR, pe['name'])
        if not os.path.exists(lp): continue
        lg = json.load(open(lp, encoding='utf-8')); E = ae.Ep(ep); m = E.metrics(E.cur); st = E.st
        kept = [h for h in st['history'] if h['accepted'] and not h.get('undone')]
        fin_msg = '';
        for t in lg['turns']:
            for c in t['calls']:
                if c['tool'] == 'finish' and isinstance(c['args'], dict): fin_msg = c['args'].get('message', '')
        rows.append(dict(name=pe['name'], pool=pe['pool'], level=pe.get('level', 'bit'), L_star_proxy=pe['L_star_proxy'], arm=pe['arm'], finished=lg['finished'], n_turns=lg['n_turns'], n_tool_calls=sum(len(t['calls']) for t in lg['turns']), invalid_calls=lg['invalid_calls'],
                         n_rejected=st['rejects'], kept='+'.join(f"{h['tool']}{json.dumps(h['args'], separators=(',', ':'))}" for h in kept), cos_redetect=m['cos_redetect'], dL=m['dL'], da=m['da'], db=m['db'], texture_ratio=m['texture_ratio'], texture_kept=m['texture_kept'],
                         tokens_in=lg['tokens_in'], tokens_out=lg['tokens_out'], api_s=round(lg['api_time']), tool_s=round(lg['tool_time']), message=fin_msg.replace('\n', ' ')))
    if rows:
        with open(os.path.join(HERE, a.out), 'w', newline='', encoding='utf-8-sig') as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), 'episodes scored ->', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select'); s.add_argument('--per-band', type=int, default=2); s.add_argument('--levels'); s.add_argument('--v6', action='store_true', help='new tool set and limits (T30)'); s.add_argument('--offset', type=int, default=0, help='skip the first N shuffled images per band (set 2 = offset 2)'); s.add_argument('--out', default=os.path.join(HERE, 'pilot_plan.json')); s.set_defaults(f=cmd_select)
    r = sub.add_parser('run'); r.add_argument('--plan', required=True); r.add_argument('--only'); r.add_argument('--fake', action='store_true'); r.add_argument('--force', action='store_true'); r.add_argument('--think', choices=['default', 'off'], default='default')
    r.add_argument('--max-tokens', type=int, default=4000); r.add_argument('--max-total-calls', type=int, default=0); r.set_defaults(f=cmd_run)
    c = sub.add_parser('score'); c.add_argument('--plan', required=True); c.add_argument('--out', default='t17_pilot_results.csv'); c.set_defaults(f=cmd_score)
    a = ap.parse_args(); a.f(a)
