"""Pure-numpy helpers: turn MediaPipe Holistic results into exactly the features preprocess.py produced."""
import numpy as np
from face_points import NOSE_REF, EYE_A, EYE_B, face_local

BODY = 25            # first 25 of the 33 pose landmarks (everything above the hips), as in preprocess.py
LS, RS = 11, 12      # LEFT_SHOULDER, RIGHT_SHOULDER indices
N_POINTS = BODY + 21 + 21   # pose + left hand + right hand = 67 points -> 134 features


def landmarks_to_row(res, w, h, pixel):
    """One frame of MediaPipe legacy-Holistic results -> [67, 2]. Missing parts stay exactly 0."""
    row = np.zeros((N_POINTS, 2), np.float32)

    def put(lms, off, n):
        if lms is None: return
        for i, p in enumerate(lms.landmark[:n]):
            row[off + i] = (p.x * w, p.y * h) if pixel else (p.x, p.y)

    put(res.pose_landmarks, 0, BODY)
    put(res.left_hand_landmarks, BODY, 21)       # the person's LEFT hand (video is NOT mirrored)
    put(res.right_hand_landmarks, BODY + 21, 21)
    return row


def to_features(data, face=None, stride=2, max_len=150):
    """[T, 67, 2] (+ optional face [T, n+3, 2], see face_points.face_local) -> [T', 134 (+2n)] float16. Same math as preprocess.load_features."""
    data = data.astype(np.float32).copy()
    missing = (data == 0).all(-1)
    center = (data[:, LS] + data[:, RS]) / 2
    d = np.linalg.norm(data[:, LS] - data[:, RS], axis=-1)
    scale = np.median(d[d > 0]) if (d > 0).any() else 1.0
    data = (data - center[:, None]) / max(scale, 1e-6)
    data[missing] = 0
    x = data.reshape(len(data), -1)
    if face is not None:
        x = np.concatenate([x, face_local(face)], 1)
    x = x[::stride]
    if len(x) > max_len:
        x = x[np.linspace(0, len(x) - 1, max_len).astype(int)]
    return x.astype(np.float16)


def face_raw(res, w, h, pixel, ids):
    """One frame -> [len(ids)+3, 2] raw face coordinates: the chosen points, then nose tip and the two eye corners."""
    out = np.zeros((len(ids) + 3, 2), np.float32)
    lm = res.face_landmarks
    if lm is None: return out
    for j, i in enumerate(list(ids) + [NOSE_REF, EYE_A, EYE_B]):
        p = lm.landmark[i]
        out[j] = (p.x * w, p.y * h) if pixel else (p.x, p.y)
    return out
