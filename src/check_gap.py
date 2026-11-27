"""Does a trained model actually use the signing? Compares test loss with real vs shuffled poses.
Usage: python check_gap.py --data processed_face --run runs/base      (reads config.json from the run folder if present)
"""
import argparse, json, os
import numpy as np, pandas as pd, sentencepiece as spm, torch
from torch.utils.data import DataLoader
import train as T
from features_extra import add_features
from face_points import PRESETS

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--run", required=True)
ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=3); ap.add_argument("--thoughts", type=int, default=0)
a = ap.parse_args()
cfg = dict(d=a.d, layers=a.layers, thoughts=a.thoughts, down=1, rel=False, vel=False, face="none")
if os.path.exists(f"{a.run}/config.json"): cfg.update(json.load(open(f"{a.run}/config.json")))
ncols = T.BASE_DIM + 2 * len(PRESETS[cfg["face"]])          # same face columns the model was trained with

m = pd.read_csv(f"{a.data}/manifest.csv"); te = m[m.split == "test"]
sp = spm.SentencePieceProcessor(model_file=f"{a.run}/sp.model")
in_dim = add_features(np.load(f"{a.data}/feats/{m.uid.iloc[0]}.npy")[:5, :ncols].astype(np.float32), cfg["rel"], cfg["vel"]).shape[1]
model = T.SignTransformer(in_dim, sp.get_piece_size(), cfg["d"], 4, cfg["layers"], cfg["d"] * 4, 0.1, cfg["thoughts"], cfg["down"]).to(T.dev)
model.load_state_dict(torch.load(f"{a.run}/best.pt", map_location=T.dev))
dl = DataLoader(T.PoseText(te, f"{a.data}/feats", sp, False, cfg["rel"], cfg["vel"], ncols), 64, collate_fn=T.collate)
real, shuf = T.val_loss(model, dl), T.val_loss(model, dl, True)
print(f"{a.run}: test loss real poses {real:.3f} | shuffled poses {shuf:.3f} | gap {shuf - real:+.3f}")
print("gap clearly > 0 (say 0.1+) -> the model uses the signing; gap ~ 0 -> it is only a language model")
