"""Re-decode the test set of a FINISHED run with repeat-blocking (no retraining). Writes predictions_nr<N>.csv and results_nr<N>.json into the run folder.
Usage: python decode_test.py --data processed_face --run runs_full/feat --no_repeat 3 --workers 2
Then compare with:  python compare_runs.py --runs before=<run>/predictions.csv after=<run>/predictions_nr3.csv"""
import argparse, json, os
import numpy as np, pandas as pd, sentencepiece as spm, torch
from torch.utils.data import DataLoader
import train as T
from features_extra import add_features
from face_points import PRESETS

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--run", required=True)
ap.add_argument("--no_repeat", type=int, default=3); ap.add_argument("--workers", type=int, default=0)
ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=3); ap.add_argument("--thoughts", type=int, default=0)
a = ap.parse_args()
cfg = dict(d=a.d, layers=a.layers, thoughts=a.thoughts, down=1, rel=False, vel=False, face="none")
if os.path.exists(f"{a.run}/config.json"): cfg.update(json.load(open(f"{a.run}/config.json")))
ncols = T.BASE_DIM + 2 * len(PRESETS[cfg["face"]])

m = pd.read_csv(f"{a.data}/manifest.csv"); te = m[m.split == "test"]
sp = spm.SentencePieceProcessor(model_file=f"{a.run}/sp.model")
in_dim = add_features(np.load(f"{a.data}/feats/{m.uid.iloc[0]}.npy")[:5, :ncols].astype(np.float32), cfg["rel"], cfg["vel"]).shape[1]
model = T.SignTransformer(in_dim, sp.get_piece_size(), cfg["d"], 4, cfg["layers"], cfg["d"] * 4, 0.1, cfg["thoughts"], cfg["down"]).to(T.dev)
model.load_state_dict(torch.load(f"{a.run}/best.pt", map_location=T.dev))
dl = DataLoader(T.PoseText(te, f"{a.data}/feats", sp, False, cfg["rel"], cfg["vel"], ncols), 64, collate_fn=T.collate, num_workers=a.workers)

b, r, uids, refs, hyps = T.evaluate(model, dl, sp, no_repeat=a.no_repeat)
sb, sr, _, _, shyps = T.evaluate(model, dl, sp, shuffle=True, no_repeat=a.no_repeat)
tag = f"nr{a.no_repeat}"
pd.DataFrame(dict(uid=uids, reference=refs, raw=hyps, raw_shuffled=shyps)).to_csv(f"{a.run}/predictions_{tag}.csv", index=False)
res = dict(test_bleu=b, test_rouge_l=r, shuffled_pose_bleu=sb, shuffled_pose_rouge_l=sr, no_repeat=a.no_repeat, test_clips=len(te))
json.dump(res, open(f"{a.run}/results_{tag}.json", "w"), indent=2)
print(json.dumps(res, indent=2))
