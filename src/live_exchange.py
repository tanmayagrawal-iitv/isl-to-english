"""Tiny file-based channel between the camera process and the translator process (numpy + json only)."""
import glob, json, os
import numpy as np


def save_segment(d, ts, rows):
    os.makedirs(d, exist_ok=True)
    n = len(glob.glob(os.path.join(d, "seg_*.npz"))) + 1
    tmp = os.path.join(d, f"tmp_{n:06d}.npz")
    np.savez(tmp, ts=ts, rows=rows)
    os.replace(tmp, os.path.join(d, f"seg_{n:06d}.npz"))   # appears atomically, never half-written
    return n


def waiting(d):
    """ids of saved segments that have no result yet, oldest first"""
    out = []
    for p in sorted(glob.glob(os.path.join(d, "seg_*.npz"))):
        n = int(os.path.basename(p)[4:10])
        if not os.path.exists(os.path.join(d, f"res_{n:06d}.json")): out.append(n)
    return out


def load_segment(d, n):
    z = np.load(os.path.join(d, f"seg_{n:06d}.npz"))
    return z["ts"], z["rows"]


def write_result(d, n, result):
    tmp = os.path.join(d, f"tmp_res_{n:06d}.json")
    with open(tmp, "w", encoding="utf-8") as f: json.dump(result, f)
    os.replace(tmp, os.path.join(d, f"res_{n:06d}.json"))


def read_result(d, n):
    p = os.path.join(d, f"res_{n:06d}.json")
    if not os.path.exists(p): return None
    with open(p, encoding="utf-8") as f: return json.load(f)
