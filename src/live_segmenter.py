"""Decides when a signer starts and finishes an utterance (hands up = signing, hands down = done).
Pure numpy/python so it can be tested without a camera."""
import numpy as np
from webcam_features import BODY, LS, RS

LW, RW = BODY, BODY + 21   # wrist = first point of each hand block in the [67, 2] row


def is_active(row, rest_line=1.3):
    """True if a detected hand is raised into signing space. row: [67, 2], zeros = not detected.
    'Raised' = wrist higher than (shoulder line + rest_line * shoulder width) in the image."""
    ls, rs = row[LS], row[RS]
    if not ls.any() or not rs.any(): return False
    sd = float(np.linalg.norm(ls - rs))
    if sd < 1e-6: return False
    limit = (ls[1] + rs[1]) / 2 + rest_line * sd
    return any(row[i].any() and row[i][1] < limit for i in (LW, RW))


class Segmenter:
    def __init__(self, start_s=0.25, end_s=0.9, min_s=0.8, max_s=10.0, pad_s=0.3):
        self.start_s, self.end_s, self.min_s, self.max_s, self.pad_s = start_s, end_s, min_s, max_s, pad_s
        self.state, self.buf, self.last_active = "idle", [], 0.0

    def update(self, t, row, active):
        """Feed one frame (time in seconds). Returns (times, rows) when an utterance just finished, else None."""
        self.buf.append((t, row, active))
        if self.state == "idle":
            while self.buf and t - self.buf[0][0] > self.pad_s + self.start_s:
                self.buf.pop(0)                                   # keep only a short lead-in
            recent = [a for (tt, _, a) in self.buf if t - tt <= self.start_s]
            if len(recent) >= 2 and all(recent):
                self.state, self.last_active = "signing", t
            return None
        if active: self.last_active = t
        if t - self.last_active >= self.end_s:                    # hands down long enough -> utterance finished
            return self._finish(self.last_active + self.pad_s)
        if t - self.buf[0][0] >= self.max_s:                      # too long: cut here and start over
            return self._finish(t)
        return None

    def _finish(self, t_end):
        seg = [(tt, r) for (tt, r, _) in self.buf if tt <= t_end]
        dur = (self.last_active - seg[0][0]) if seg else 0.0
        self.state, self.buf = "idle", []
        if dur < self.min_s: return None
        return np.array([tt for tt, _ in seg]), np.stack([r for _, r in seg])
