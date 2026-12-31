"""T32b: one loader for the development photos of the style page, so faces do not only come from FFHQ.
  '66224'        FFHQ test subset (age-checked ids only)
  'W_112280298'  Wikimedia Commons, category Women_of_Thailand / 'M_...' Men_of_Thailand: files the USER reviewed (data/wikimedia_asia/SOURCE.md); licence per file, see manifest
  'L_012'        London Set (CC BY 4.0, signed consent), ethnicity is self-reported in raw/london_faces_info.csv
  'H_east_asian_1_EAFA'  Hawai'i Face Database, neutral front view (CC BY 4.0, signed release for research), race and age are self-reported in manifest/people.csv; only the 12 development people open unless PHOTO_EVAL=1
Nobody's ethnicity is guessed from the picture: it is the Commons category or the person's own answer. All local only, never shared."""
import csv, glob, os
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', '..', 'data')


def path(i):
    if i[:2] in ('W_', 'M_'):
        f = [p for p in glob.glob(os.path.join(DATA, 'wikimedia_asia', {'W': 'Women', 'M': 'Men'}[i[0]] + '_of_Thailand', 'images', '*')) if i[2:] in os.path.basename(p)]; assert len(f) == 1, (i, f); return f[0]
    if i[:2] == 'L_': return os.path.join(DATA, 'london_set', 'images', 'faces', i[2:] + '_03.jpg')
    if i[:2] == 'H_':
        R = os.path.join(DATA, 'hawaii_faces'); s = {r['id']: r['split'] for r in csv.DictReader(open(os.path.join(R, 'manifest', 'split.csv'), encoding='utf-8'))}      # adults only: the split leaves out everyone else
        assert s.get(i) == 'dev' or (s.get(i) == 'eval' and os.environ.get('PHOTO_EVAL') == '1'), f'{i} is kept for the evaluation or not usable'; return os.path.join(R, 'images', i[2:] + '6.jpg')
    import metric_gate as mg
    bad = mg.unchecked_ids(); assert bad and i not in bad, i; return os.path.join(mg.FFHQ, 'images', i + '.png')


def load(i):
    """FFHQ as it is; the others cut to a square around the largest face, about as large in the frame as in FFHQ, 1024 px"""
    img = cv2.imdecode(np.fromfile(path(i), np.uint8), cv2.IMREAD_COLOR); assert img is not None, i
    if i[1:2] != '_': return img
    import agent_env as ae
    H, W = img.shape[:2]; k = min(1.0, 1600 / max(H, W)); s = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img; b = np.array(ae.largest(ae.af.detect_padded(s))['box']) / k; c = (b[:2] + b[2:]) / 2; half = 1.02 * max(b[2:] - b[:2])
    half = min(half, W / 2, H / 2); x0 = int(np.clip(c[0] - half, 0, W - 2 * half)); y0 = int(np.clip(c[1] - .02 * half - half, 0, H - 2 * half)); q = img[y0:y0 + int(2 * half), x0:x0 + int(2 * half)]
    return cv2.resize(q, (1024, 1024), interpolation=cv2.INTER_AREA if q.shape[0] > 1024 else cv2.INTER_CUBIC)
