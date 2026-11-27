"""Step 1: look at the data before writing anything else.
Usage: python inspect_pose.py --pose some_file.pose [--csv iSign_v1.1.csv]
"""
import argparse
import pandas as pd
from pose_format import Pose

ap = argparse.ArgumentParser()
ap.add_argument("--pose", required=True)
ap.add_argument("--csv")
a = ap.parse_args()

with open(a.pose, "rb") as f:
    pose = Pose.read(f.read())
print("data shape [frames, people, points, dims]:", pose.body.data.shape)
print("fps:", pose.body.fps)
print("\nComponents:")
for c in pose.header.components:
    print(f"  {c.name:28s} {len(c.points):4d} points, e.g. {list(c.points)[:4]}")
if a.csv:
    df = pd.read_csv(a.csv)
    print("\nCSV columns:", list(df.columns), "| rows:", len(df))
    print(df.head())
    col = "text" if "text" in df.columns else df.columns[-1]
    print("\nwords per sentence:\n", df[col].astype(str).str.split().str.len().describe())
