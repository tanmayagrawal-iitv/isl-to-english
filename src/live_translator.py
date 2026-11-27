"""Translator half of the live demo (needs PyTorch). Run it in your normal Python (3.14) window, where torch works.
Watches the 'exchange' folder for utterances saved by live_cam.py and writes the English text back.
Usage:  python live_translator.py --run run60k [--gemini]      (Ctrl+C to stop)
"""
import argparse, csv, json, os, time
import numpy as np, sentencepiece as spm, torch
import train as T
from webcam_features import N_POINTS, to_features
from features_extra import add_features
from face_points import PRESETS
from live_exchange import waiting, load_segment, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--exchange", default="exchange")
ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=3); ap.add_argument("--thoughts", type=int, default=0)
ap.add_argument("--no_repeat", type=int, default=0, help="block repeated n-grams, e.g. 3 (use the value that helped in decode_test.py)")
ap.add_argument("--gemini", action="store_true"); ap.add_argument("--gemini_model", default="gemini-flash-latest")
a = ap.parse_args()

sp = spm.SentencePieceProcessor(model_file=f"{a.run}/sp.model")
cfg = dict(d=a.d, layers=a.layers, thoughts=a.thoughts, down=1, rel=False, vel=False)   # config.json (written by train.py) wins
if os.path.exists(f"{a.run}/config.json"): cfg.update(json.load(open(f"{a.run}/config.json")))
nf = len(PRESETS[cfg.get("face", "none")])      # face points the model was trained with (0, 60 or 98)
in_dim = add_features(np.zeros((2, 2 * N_POINTS + 2 * nf), np.float32), cfg["rel"], cfg["vel"]).shape[1]
model = T.SignTransformer(in_dim, sp.get_piece_size(), cfg["d"], 4, cfg["layers"], cfg["d"] * 4, 0.1, cfg["thoughts"], cfg["down"]).to(T.dev)
model.load_state_dict(torch.load(f"{a.run}/best.pt", map_location=T.dev)); model.eval()
client = None
if a.gemini:
    from google import genai
    from llm_polish import PROMPT
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
os.makedirs(a.exchange, exist_ok=True)
print(f"Translator ready on {T.dev}. Waiting for utterances in '{a.exchange}' ... (Ctrl+C to stop)")
try:
    while True:
        for n in waiting(a.exchange):
            try:
                ts, rows = load_segment(a.exchange, n); ts = ts - ts[0]
                n_out = max(2, int(ts[-1] * 29))                       # resample to the 29 fps the model was trained on
                rows = rows[np.searchsorted(ts, np.arange(n_out) / 29).clip(0, len(ts) - 1)]
                body, fr = rows[:, :N_POINTS], None
                if nf:
                    if rows.shape[1] <= N_POINTS: raise ValueError("this model needs face points: restart live_cam.py from the newest files")
                    fr = np.concatenate([rows[:, N_POINTS:N_POINTS + nf], rows[:, -3:]], 1)   # chosen face points + 3 reference rows
                feat = add_features(to_features(body, face=fr).astype(np.float32), cfg["rel"], cfg["vel"])
                x = torch.from_numpy(feat)[None].to(T.dev)
                ids = T.greedy(model, x, torch.zeros(1, len(feat), dtype=torch.bool, device=T.dev), no_repeat=a.no_repeat)[0]
                ids = ids[:ids.index(T.EOS)] if T.EOS in ids else ids
                raw, polished = sp.decode([i for i in ids if i > T.EOS]), ""
                if client:
                    try: polished = (client.models.generate_content(model=a.gemini_model, contents=PROMPT.format(raw=raw)).text or "").strip()
                    except Exception as e: polished = f"(Gemini error: {str(e)[:50]})"
                res = dict(time=time.strftime("%H:%M:%S"), seconds=round(float(ts[-1]), 1), raw=raw, polished=polished)
            except Exception as e:
                res = dict(time=time.strftime("%H:%M:%S"), seconds=0, raw=f"(translation failed: {str(e)[:60]})", polished="")
            write_result(a.exchange, n, res)
            print(f"[{res['time']}] {res['seconds']}s clip -> {res['raw']}" + (f"  |  polished: {res['polished']}" if res["polished"] else ""))
            new = not os.path.exists("live_log.csv")
            with open("live_log.csv", "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new: w.writerow(["time", "seconds", "raw", "polished"])
                w.writerow([res["time"], res["seconds"], res["raw"], res["polished"]])
        time.sleep(0.2)
except KeyboardInterrupt:
    print("stopped")
