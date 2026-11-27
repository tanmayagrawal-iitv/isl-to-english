"""Optional richer input features (numpy only). Applied on the fly, so the saved .npy files never change."""
import numpy as np

BODY = 25
LH, RH = 2 * BODY, 2 * BODY + 42    # column offsets of the left/right hand blocks inside the 134-dim feature


def add_features(x, rel=False, vel=False):
    """x: [T, 134] float32 -> [T, 134 (+84 if rel) (+134 if vel)]. Points that were not detected stay exactly 0.
    rel: each hand's points relative to its own wrist (hand SHAPE, independent of where the hand is).
    vel: frame-to-frame motion of every point (motion carries a lot of the meaning in signing)."""
    x = x.astype(np.float32)
    parts = [x]
    if rel:
        r = np.zeros((len(x), 84), np.float32)
        for k, c0 in enumerate((LH, RH)):
            h = x[:, c0:c0 + 42].reshape(len(x), 21, 2)
            present = (h != 0).any(-1)
            rh = h - h[:, :1]
            rh[~present] = 0
            r[:, k * 42:(k + 1) * 42] = rh.reshape(len(x), 42) * 3.0
        parts.append(r)
    if vel:
        v = np.zeros_like(x)
        v[1:] = x[1:] - x[:-1]
        v[(x == 0) | (np.roll(x, 1, 0) == 0)] = 0     # no fake motion when a point appears/disappears
        v[0] = 0
        parts.append(v * 5.0)
    return np.concatenate(parts, 1)
