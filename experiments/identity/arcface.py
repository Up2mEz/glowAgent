"""ArcFace identity metric (InsightFace buffalo_l: SCRFD det_10g + ArcFace R50 trained on WebFace600K) via onnxruntime, CPU.
Model licence: non-commercial research only (insightface model zoo). Used here ONLY to measure how much a retouch changes identity
(cosine similarity of embeddings between an original and its edited version). Not used for recognition/identification of people.
"""
import os
import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
_ARC_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
_det = None
_rec = None


def _sessions():
    global _det, _rec
    if _det is None:
        so = ort.SessionOptions(); so.log_severity_level = 3
        _det = ort.InferenceSession(os.path.join(HERE, 'models', 'det_10g.onnx'), so, providers=['CPUExecutionProvider'])
        _rec = ort.InferenceSession(os.path.join(HERE, 'models', 'w600k_r50.onnx'), so, providers=['CPUExecutionProvider'])
    return _det, _rec


def _nms(dets, thr=0.4):
    x1, y1, x2, y2, s = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1); order = s.argsort()[::-1]; keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        order = order[1:][inter / (areas[i] + areas[order[1:]] - inter) <= thr]
    return keep


def detect(img_bgr, thr=0.5, size=640):
    """SCRFD detector. Returns list of dicts {score, box[x1,y1,x2,y2], kps[5,2]} in original-image coordinates, best first."""
    det, _ = _sessions()
    h, w = img_bgr.shape[:2]; r = min(size / h, size / w); nh, nw = int(h * r), int(w * r)
    canvas = np.zeros((size, size, 3), np.uint8); canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
    out = det.run(None, {det.get_inputs()[0].name: blob})
    fmc = 3; strides = [8, 16, 32]; sc_l, bb_l, kp_l = [], [], []
    for idx, st in enumerate(strides):
        scores = out[idx][:, 0]; bbox = out[idx + fmc] * st; kps = out[idx + fmc * 2] * st
        g = size // st
        ac = np.stack(np.mgrid[:g, :g][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * st
        ac = np.stack([ac] * 2, axis=1).reshape(-1, 2)
        pos = scores >= thr
        b = np.concatenate([ac - bbox[:, :2], ac + bbox[:, 2:]], axis=1)[pos]
        k = (ac[:, None, :] + kps.reshape(-1, 5, 2))[pos]
        sc_l.append(scores[pos]); bb_l.append(b); kp_l.append(k)
    if not sc_l or sum(len(s) for s in sc_l) == 0:
        return []
    sc = np.concatenate(sc_l); bb = np.concatenate(bb_l) / r; kp = np.concatenate(kp_l) / r
    dets = np.hstack([bb, sc[:, None]]); keep = _nms(dets)
    res = [dict(score=float(sc[i]), box=bb[i].tolist(), kps=kp[i]) for i in keep]
    return sorted(res, key=lambda d: -d['score'])


def embed(img_bgr, kps):
    """512-d L2-normalised ArcFace embedding of the face with 5 landmarks `kps` (alignment to 112x112)."""
    _, rec = _sessions()
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), _ARC_DST, method=cv2.LMEDS)
    face = cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0.0)
    blob = cv2.dnn.blobFromImage(face, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
    e = rec.run(None, {rec.get_inputs()[0].name: blob})[0][0]
    return e / np.linalg.norm(e)


def face_embedding(path_or_img, kps=None, pick='largest'):
    img = cv2.imread(path_or_img, cv2.IMREAD_COLOR) if isinstance(path_or_img, str) else path_or_img
    if kps is None:
        ds = detect(img)
        if not ds:
            return None, None
        ds = sorted(ds, key=lambda d: -(d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1])) if pick == 'largest' else ds
        kps = ds[0]['kps']
    return embed(img, kps), kps


def cosine(a, b):
    return float(np.dot(a, b))


def detect_padded(img_bgr, factor=2.0, thr=0.5):
    """detect() on a canvas `factor` times larger (grey border). SCRFD at 640 px misses faces that fill most of the frame
    (FFHQ: 56/100 missed at factor 1, all found at 2.0). Coordinates are returned in the original image frame."""
    h, w = img_bgr.shape[:2]; H, W = int(h * factor), int(w * factor); oy, ox = (H - h) // 2, (W - w) // 2
    c = np.full((H, W, 3), 127, np.uint8); c[oy:oy + h, ox:ox + w] = img_bgr
    ds = detect(c, thr=thr)
    for d in ds:
        d['box'] = [d['box'][0] - ox, d['box'][1] - oy, d['box'][2] - ox, d['box'][3] - oy]; d['kps'] = d['kps'] - np.array([ox, oy], np.float32)
    return ds
