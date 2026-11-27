"""How many iSign clips are short, repeated phrases? Decides whether a closed-set phrase recognizer is feasible.
Usage: python phrase_stats.py --csv iSign\\iSign_v1.1.csv --pose_dir iSign\\iSign-poses_v1.1.tar --max_words 3
"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--pose_dir", required=True)
ap.add_argument("--max_words", type=int, default=3)
a = ap.parse_args()

stems = {os.path.splitext(f)[0] for r, _, fs in os.walk(a.pose_dir) for f in fs if f.endswith(".pose")}
df = pd.read_csv(a.csv)
df = df[df.text.notna() & df.uid.astype(str).isin(stems)].copy()
df["norm"] = df.text.astype(str).str.lower().str.replace(r"[^a-z0-9' ]+", " ", regex=True).str.split().str.join(" ")
df["n"] = df.norm.str.split().str.len()
short = df[(df.n >= 1) & (df.n <= a.max_words)]
vc = short.norm.value_counts()
print(f"{len(df)} clips with poses | {len(short)} have 1-{a.max_words} words | {len(vc)} distinct phrases")
for m in (20, 50, 100, 200):
    k = vc >= m
    print(f"phrases with >= {m:3d} clips: {int(k.sum()):4d} (covering {int(vc[k].sum())} clips)")
print("\nTop 60 phrases:")
print(vc.head(60).to_string())
