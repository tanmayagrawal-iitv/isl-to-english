"""Helpers for demo_clips.py (no PyTorch needed): skeleton replay and clip selection."""
import re
import numpy as np

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
        (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 2), (0, 5), (7, 8)]   # within the 25 body points
# stored feature layout: 25 body points, then left hand (21), then right hand (21); each point = x, y
PAIRS = [(a, b, "#1F2A44") for a, b in POSE] + [(25 + a, 25 + b, "#0F9D8E") for a, b in HAND] + [(46 + a, 46 + b, "#E07B39") for a, b in HAND]


def replay(x, title="", fps=14.5):
    """Animate the pose skeleton of one clip. x: [T, >=134] stored features (shoulder-normalised; zeros = not detected)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5.2))
    ax.set_xlim(-3, 3); ax.set_ylim(4, -2.5); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)
    lines = [ax.plot([], [], color=c, lw=2.2, solid_capstyle="round")[0] for _, _, c in PAIRS]
    for t in range(len(x)):
        pts = x[t, :134].reshape(-1, 2)
        for ln, (a, b, _) in zip(lines, PAIRS):
            pa, pb = pts[a], pts[b]
            ln.set_data([], []) if (not pa.any() or not pb.any()) else ln.set_data([pa[0], pb[0]], [pa[1], pb[1]])
        plt.pause(1 / fps)
    plt.close(fig)


def pick_clips(pred, n=6, mode="mixed", seed=0):
    """pred: predictions.csv as a DataFrame (uid, reference, raw). Returns uids.
    good = model output equals the reference; random = any test clip; mixed = half good, half random, shuffled."""
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    good = pred[pred.reference.map(norm) == pred.raw.map(norm)].drop_duplicates("reference")
    rnd = np.random.default_rng(seed)
    pick = lambda df, k: list(df.uid.iloc[rnd.permutation(len(df))[:k]])
    if mode == "good": uids = pick(good, n)
    elif mode == "random": uids = pick(pred, n)
    else: uids = pick(good, n // 2) + pick(pred, n - n // 2)
    return list(np.array(uids)[rnd.permutation(len(uids))])
