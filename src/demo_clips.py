"""OFFLINE DEMO on real iSign test clips (the reliable demo): replays the pose skeleton the model sees, then shows the model's English,
the reference sentence, and a control where the model gets someone else's signing.
Usage (Python 3.14):  py -V:3.14 demo_clips.py --data processed_face --run runfinal --pred predictions.csv --mode mixed --n 6 --skeleton
  --run   folder with best.pt, sp.model, config.json (R2 = runs_full/feat)     --pred  that run's predictions.csv (used to pick clips)
  --mode  good (clips it gets right) | random (honest sample) | mixed (default)   --gemini  also show the Gemini rewrite
  Needs: pip install matplotlib   (only for --skeleton)"""
import argparse, json, os
import numpy as np, pandas as pd, sentencepiece as spm, torch
import train as T
from features_extra import add_features
from face_points import PRESETS
from demo_helpers import replay, pick_clips

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--run", required=True); ap.add_argument("--pred", required=True)
ap.add_argument("--mode", default="mixed", choices=["good", "random", "mixed"]); ap.add_argument("--n", type=int, default=6)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--skeleton", action="store_true"); ap.add_argument("--auto", action="store_true")
ap.add_argument("--no_repeat", type=int, default=0); ap.add_argument("--gemini", action="store_true"); ap.add_argument("--gemini_model", default="gemini-flash-latest")
ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=3); ap.add_argument("--thoughts", type=int, default=0)
a = ap.parse_args()
cfg = dict(d=a.d, layers=a.layers, thoughts=a.thoughts, down=1, rel=False, vel=False, face="none")
if os.path.exists(f"{a.run}/config.json"): cfg.update(json.load(open(f"{a.run}/config.json")))
ncols = T.BASE_DIM + 2 * len(PRESETS[cfg["face"]])
sp = spm.SentencePieceProcessor(model_file=f"{a.run}/sp.model")
in_dim = add_features(np.zeros((2, ncols), np.float32), cfg["rel"], cfg["vel"]).shape[1]
model = T.SignTransformer(in_dim, sp.get_piece_size(), cfg["d"], 4, cfg["layers"], cfg["d"] * 4, 0.1, cfg["thoughts"], cfg["down"]).to(T.dev)
model.load_state_dict(torch.load(f"{a.run}/best.pt", map_location=T.dev)); model.eval()
client = None
if a.gemini:
    from google import genai
    from llm_polish import PROMPT
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def translate(x):
    feat = add_features(x[:, :ncols].astype(np.float32), cfg["rel"], cfg["vel"])
    ids = T.greedy(model, torch.from_numpy(feat)[None].to(T.dev), torch.zeros(1, len(feat), dtype=torch.bool, device=T.dev), no_repeat=a.no_repeat)[0]
    ids = ids[:ids.index(T.EOS)] if T.EOS in ids else ids
    return sp.decode([i for i in ids if i > T.EOS])


pred = pd.read_csv(a.pred).fillna("")
ref = dict(zip(pred.uid, pred.reference))
uids = pick_clips(pred, a.n, a.mode, a.seed)
load = lambda u: np.load(f"{a.data}/feats/{u}.npy").astype(np.float32)
for k, u in enumerate(uids):
    x = load(u)
    print(f"\n=== clip {k + 1} of {len(uids)} ({len(x) / 14.5:.1f} s of signing) ===")
    if a.skeleton: replay(x, f"clip {k + 1}: what the model sees")
    out = translate(x)
    print("Model output     :", out)
    if client:
        try: print("Gemini rewrite   :", (client.models.generate_content(model=a.gemini_model, contents=PROMPT.format(raw=out)).text or "").strip())
        except Exception as e: print("Gemini rewrite   : (error:", str(e)[:60] + ")")
    print("Reference        :", ref[u])
    print("Control (someone else's signing):", translate(load(uids[(k + 1) % len(uids)])))
    if not a.auto and k < len(uids) - 1: input("-- press Enter for the next clip --")
