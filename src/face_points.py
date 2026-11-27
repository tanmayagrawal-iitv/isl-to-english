"""Which MediaPipe face-mesh points to use (the 468-point mesh is mostly noise for this task).
Order matters: 'basic' is the first 60 entries of 'rich', so one stored set can serve both."""
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,        # outer lips
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]        # inner lips
BROWS = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336, 46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
EYES = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398,
        33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
NOSE = [1, 4, 6, 168, 195, 197]
FACE_RICH = LIPS + BROWS + EYES + NOSE                         # 98 points
PRESETS = {"none": [], "basic": FACE_RICH[:len(LIPS) + len(BROWS)], "rich": FACE_RICH}   # 0 / 60 / 98 points
NOSE_REF, EYE_A, EYE_B = 1, 33, 263                            # reference points for local normalisation

import numpy as np


def face_local(fr):
    """fr: [T, n+3, 2] raw coordinates = n selected face points, then nose tip, eye corner A, eye corner B.
    Returns [T, 2n]: points relative to the nose, in units of eye-corner distance (so it measures expression,
    not where the head is or how close it is to the camera). Points that were not detected stay exactly 0."""
    pts, nose, a, b = fr[:, :-3].astype(np.float32), fr[:, -3], fr[:, -2], fr[:, -1]
    missing = (pts == 0).all(-1)
    d = np.linalg.norm(a - b, axis=-1)
    scale = np.median(d[d > 0]) if (d > 0).any() else 1.0
    out = (pts - nose[:, None]) / max(float(scale), 1e-6)
    out[missing] = 0
    return out.reshape(len(fr), -1)
