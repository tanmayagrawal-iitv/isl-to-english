"""Step 2: .pose files -> small normalized .npy arrays + manifest.csv with video-level splits.
Usage: python preprocess.py --csv iSign_v1.1.csv --pose_dir poses/ --out processed/ --max_samples 5000
"""
import argparse, hashlib, os
import json
import numpy as np, pandas as pd
from tqdm import tqdm
from pose_format import Pose
from face_points import PRESETS, NOSE_REF, EYE_A, EYE_B, face_local

DROP = ("KNEE", "ANKLE", "HEEL", "FOOT")  # lower body is irrelevant for signing


def load_features(path, keep, face="none", stride=2, max_len=150):
    with open(path, "rb") as f:
        pose = Pose.read(f.read())
    data = np.ma.filled(pose.body.data[:, 0, :, :2], 0).astype(np.float32)  # [T, K, 2], person 0, x/y only
    names, sel, face_flat = [], [], {}
    for c in pose.header.components:
        for p in c.points:
            names.append(f"{c.name}/{p}")
            if c.name == "FACE_LANDMARKS": face_flat[str(p)] = len(names) - 1
            if c.name in keep and not any(d in p.upper() for d in DROP):
                sel.append(len(names) - 1)
    if not sel:
        raise ValueError(f"No components matched {keep}. Run inspect_pose.py and pass --keep.")
    raw = data.copy()  # un-normalised coordinates (face features are normalised differently)
    missing = (data == 0).all(-1)  # [T, K] points the estimator did not find
    ls = next((i for i, n in enumerate(names) if n.endswith("LEFT_SHOULDER")), None)
    rs = next((i for i, n in enumerate(names) if n.endswith("RIGHT_SHOULDER")), None)
    if ls is not None and rs is not None:
        center = (data[:, ls] + data[:, rs]) / 2
        d = np.linalg.norm(data[:, ls] - data[:, rs], axis=-1)
        scale = np.median(d[d > 0]) if (d > 0).any() else 1.0
    else:
        center, scale = data.mean(1), 1.0
    data = (data - center[:, None]) / max(scale, 1e-6)
    data[missing] = 0  # keep "not detected" as exact zeros
    x = data[:, sel].reshape(len(data), -1)
    if face != "none":
        ids = PRESETS[face] + [NOSE_REF, EYE_A, EYE_B]
        if any(str(i) not in face_flat for i in ids):
            raise ValueError("FACE_LANDMARKS component missing or incomplete in this pose file")
        x = np.concatenate([x, face_local(raw[:, [face_flat[str(i)] for i in ids]])], 1)
    x = x[::stride]
    if len(x) > max_len:  # uniform downsample instead of cutting off the end
        x = x[np.linspace(0, len(x) - 1, max_len).astype(int)]
    return x.astype(np.float16)


def split_of(video):  # same video always lands in the same split
    h = int(hashlib.md5(video.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--pose_dir", required=True)
    ap.add_argument("--out", default="processed")
    ap.add_argument("--uid_col", default="uid")
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--keep", default="POSE_LANDMARKS,LEFT_HAND_LANDMARKS,RIGHT_HAND_LANDMARKS")
    ap.add_argument("--min_words", type=int, default=3)
    ap.add_argument("--max_words", type=int, default=15)
    ap.add_argument("--max_samples", type=int, default=5000)
    ap.add_argument("--face", default="none", choices=list(PRESETS), help="none = 134 features, basic = +60 face points (lips, brows), rich = +98 (adds eyes, nose)")
    a = ap.parse_args()
    keep = set(a.keep.split(","))
    os.makedirs(f"{a.out}/feats", exist_ok=True)

    files = {os.path.splitext(f)[0]: os.path.join(r, f)
             for r, _, fs in os.walk(a.pose_dir) for f in fs if f.endswith(".pose")}
    print(f"found {len(files)} pose files")
    df = pd.read_csv(a.csv)
    df = df[df[a.uid_col].astype(str).isin(files)].copy()
    df[a.text_col] = df[a.text_col].astype(str).str.strip()
    n = df[a.text_col].str.split().str.len()
    df = df[(n >= a.min_words) & (n <= a.max_words)].sample(frac=1, random_state=0).head(a.max_samples)
    print(f"{len(df)} usable sentence/pose pairs")

    rows, skipped = [], 0
    for uid, text in tqdm(zip(df[a.uid_col].astype(str), df[a.text_col]), total=len(df)):
        try:
            p = f"{a.out}/feats/{uid}.npy"
            if os.path.exists(p):
                x = np.load(p)          # already done in an earlier run
            else:
                x = load_features(files[uid], keep, a.face)
                np.save(p, x)
            video = uid.rsplit("-", 1)[0].rstrip("-")  # works for "<id>--<n>" and "<id>-<n>": same video -> same value
            rows.append(dict(uid=uid, text=text, video=video, frames=len(x), split=split_of(video)))
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print("skip", uid, e)
    m = pd.DataFrame(rows)
    m.to_csv(f"{a.out}/manifest.csv", index=False)
    json.dump(dict(face=a.face), open(f"{a.out}/feature_config.json", "w"))
    first = rows[0]["uid"]
    print(f"saved {len(m)} (skipped {skipped}); feature dim = {np.load(f'{a.out}/feats/{first}.npy').shape[1]}")
    print(m.split.value_counts())
