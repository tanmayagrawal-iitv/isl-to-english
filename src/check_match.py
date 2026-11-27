"""Do the CSV uids match the .pose file names?
Usage: python check_match.py <pose_folder> <iSign_v1.1.csv>
"""
import os, sys
import pandas as pd

pose_dir, csv = sys.argv[1], sys.argv[2]
stems = {os.path.splitext(f)[0] for r, _, fs in os.walk(pose_dir) for f in fs if f.endswith(".pose")}
df = pd.read_csv(csv)
uids = df.uid.astype(str)
match = set(uids) & stems
print(f"{len(stems)} pose files | {len(uids)} CSV rows | {len(match)} CSV uids have a pose file")
print("CSV uids containing '--':", f"{uids.str.contains('--').mean():.1%}")
print("sample pose file names:", sorted(stems)[:4])
print("sample CSV uids:", uids.sample(6, random_state=0).tolist())
print("sample matching uids:", sorted(match)[:4])
