"""Build a small closed-set dataset of frequent short iSign phrases (same pose preprocessing as the sentence model).
Usage: python build_phrase_data.py --csv iSign\\iSign_v1.1.csv --pose_dir iSign\\iSign-poses_v1.1.tar --out phrases
"""
import argparse, hashlib, json, os
import numpy as np, pandas as pd
from tqdm import tqdm
import preprocess as P

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--pose_dir", required=True)
ap.add_argument("--out", default="phrases"); ap.add_argument("--min_count", type=int, default=15)
ap.add_argument("--max_words", type=int, default=3)
ap.add_argument("--drop", default="a,b,c,d,e,f,n,blank,dash")  # textbook fill-in artifacts, not real vocabulary
ap.add_argument("--keep", default="POSE_LANDMARKS,LEFT_HAND_LANDMARKS,RIGHT_HAND_LANDMARKS")
a = ap.parse_args()
keep, drop = set(a.keep.split(",")), set(a.drop.split(","))

files = {os.path.splitext(f)[0]: os.path.join(r, f) for r, _, fs in os.walk(a.pose_dir) for f in fs if f.endswith(".pose")}
df = pd.read_csv(a.csv); df = df[df.text.notna() & df.uid.astype(str).isin(files)].copy()
df["norm"] = df.text.astype(str).str.lower().str.replace(r"[^a-z0-9' ]+", " ", regex=True).str.split().str.join(" ")
df["n"] = df.norm.str.split().str.len()
short = df[(df.n >= 1) & (df.n <= a.max_words)]
vc = short.norm.value_counts()
classes = [p for p, c in vc.items() if c >= a.min_count and p not in drop]
print(f"{len(classes)} classes, {int(vc[classes].sum())} clips:", classes)

os.makedirs(f"{a.out}/feats", exist_ok=True)
rows = []
for uid, ph in tqdm(short[short.norm.isin(classes)][["uid", "norm"]].itertuples(index=False), total=int(vc[classes].sum())):
    uid = str(uid)
    try:
        np.save(f"{a.out}/feats/{uid}.npy", P.load_features(files[uid], keep))
    except Exception as e:
        print("skip", uid, e); continue
    video = uid.rsplit("-", 1)[0].rstrip("-")
    h = int(hashlib.md5(video.encode()).hexdigest(), 16) % 100  # split by video, never by clip
    rows.append(dict(uid=uid, label=classes.index(ph), phrase=ph, video=video,
                     split="train" if h < 70 else "val" if h < 85 else "test"))
m = pd.DataFrame(rows); m.to_csv(f"{a.out}/manifest.csv", index=False)
json.dump(classes, open(f"{a.out}/classes.json", "w"))
print(m.split.value_counts().to_string()); print("distinct videos:", m.video.nunique())
