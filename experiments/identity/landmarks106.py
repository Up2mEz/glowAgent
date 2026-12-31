"""106-point 2D face landmarks (InsightFace buffalo_l '2d106det.onnx', onnxruntime CPU), same licence as the other buffalo_l models
(non-commercial research only). Points 0..32 are the face contour (ear -> chin -> ear), used here to place reshaping controls.
Pipeline follows insightface's Landmark class: crop 192x192 around the detector box (scale = 192 / (1.5 * max(w, h))), output in [-1, 1]."""
import os
import cv2
import numpy as np
import onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__))
_s = None


def _sess():
    global _s
    if _s is None:
        so = ort.SessionOptions(); so.log_severity_level = 3
        _s = ort.InferenceSession(os.path.join(HERE, 'models', '2d106det.onnx'), so, providers=['CPUExecutionProvider'])
    return _s


def landmarks106(img_bgr, box):
    """box = [x1,y1,x2,y2] from the SCRFD detector (original image coordinates). Returns (106,2) float32 in image coordinates."""
    s = _sess(); size = 192
    w, h = box[2] - box[0], box[3] - box[1]; cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    sc = size / (max(w, h) * 1.5)
    M = np.array([[sc, 0, size / 2 - cx * sc], [0, sc, size / 2 - cy * sc]], np.float32)
    crop = cv2.warpAffine(img_bgr, M, (size, size), borderValue=0.0)
    blob = cv2.dnn.blobFromImage(crop, 1.0, (size, size), (0.0, 0.0, 0.0), swapRB=True)
    p = s.run(None, {s.get_inputs()[0].name: blob})[0][0].reshape(-1, 2)
    p = (p + 1) * (size // 2)
    Mi = cv2.invertAffineTransform(M)
    return (p @ Mi[:, :2].T + Mi[:, 2]).astype(np.float32)
