"""Step 4: Gemini turns the rough translation into a grammatical sentence, then we measure what changed.
PowerShell:  $env:GEMINI_API_KEY="your_key"; python llm_polish.py --pred predictions.csv --limit 100
Models your key can use:  python llm_polish.py --list_models
"""
import argparse, json, os, re, sys, time
import pandas as pd, sacrebleu
from google import genai
from google.genai import types

PROMPT = """You are given a rough English sentence produced by a sign language translation system.
Rewrite it as one grammatical, natural English sentence. Use only the meaning already present.
Do NOT add names, numbers, places, or any new details. If it is unclear, stay close to the input.
Return only the sentence.

Rough sentence: {raw}"""
STOP = set("this that with have from they will would there their what about which when your were been into than then them some could other these those just also very".split())


def new_word_rate(raw, out):  # crude hallucination signal: content words in output that were not in the input
    w = lambda s: {t for t in re.findall(r"[a-z']+", s.lower()) if len(t) > 3 and t not in STOP}
    o = w(out)
    return len(o - w(raw)) / len(o) if o else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred"); ap.add_argument("--model", default="gemini-flash-latest")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between calls (free tier has strict per-minute limits)")
    ap.add_argument("--list_models", action="store_true")
    a = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key: sys.exit('Set your key first, e.g. PowerShell: $env:GEMINI_API_KEY="your_key"')
    client = genai.Client(api_key=key)
    if a.list_models:
        print("\n".join(m.name.replace("models/", "") for m in client.models.list())); sys.exit()
    if not a.pred: sys.exit("--pred is required")

    cache_path = os.path.splitext(a.pred)[0] + "_gemini_cache.json"  # lets you resume after rate limits / restarts
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    def polish(raw):
        raw = raw.strip()
        if not raw: return ""
        if raw in cache: return cache[raw]
        for attempt in range(6):
            try:
                r = client.models.generate_content(model=a.model, contents=PROMPT.format(raw=raw),
                                                   config=types.GenerateContentConfig(temperature=0, max_output_tokens=512))
                out = (r.text or "").strip() or raw; break
            except Exception as e:
                msg = str(e)
                if "404" in msg or "NOT_FOUND" in msg:
                    sys.exit(f"Model '{a.model}' not found. Run with --list_models and pass a flash model via --model.")
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg:
                    wait = min(60, 5 * 2 ** attempt); print(f"rate limited, waiting {wait}s ..."); time.sleep(wait); continue
                raise
        else:
            sys.exit("Still rate limited. Wait a few minutes (progress is cached) or raise --delay.")
        cache[raw] = out; json.dump(cache, open(cache_path, "w")); time.sleep(a.delay)
        return out

    df = pd.read_csv(a.pred).fillna("").head(a.limit)
    df["polished"] = [polish(r) for r in df.raw]
    df["new_word_rate"] = [new_word_rate(r, p) for r, p in zip(df.raw, df.polished)]
    refs = [df.reference.tolist()]
    print(f"BLEU  raw {sacrebleu.corpus_bleu(df.raw.tolist(), refs).score:.2f} -> polished {sacrebleu.corpus_bleu(df.polished.tolist(), refs).score:.2f}")
    print(f"avg share of new content words added by the LLM: {df.new_word_rate.mean():.2%}")
    stopw = set("the a an of to in on and is was it he she they we you i for with that this at as by be are has have had his her their from not but or".split())
    words = lambda t: set(re.findall(r"[a-z0-9']+", t.lower())) - stopw
    rec = lambda ref, hyp: len(words(ref) & words(hyp)) / max(1, len(words(ref)))
    df["recall_raw"] = [rec(r, h) for r, h in zip(df.reference, df.raw)]
    df["recall_polished"] = [rec(r, h) for r, h in zip(df.reference, df.polished)]
    print(f"content-word recall (share of the reference's words found): raw {df.recall_raw.mean():.1%} -> polished {df.recall_polished.mean():.1%}")
    sub = df[df.recall_raw > 0]            # only clips where the model already got at least one content word right
    if len(sub) >= 5:
        print(f"on the {len(sub)} clips with at least one correct content word: BLEU raw {sacrebleu.corpus_bleu(sub.raw.tolist(), [sub.reference.tolist()]).score:.2f} -> polished {sacrebleu.corpus_bleu(sub.polished.tolist(), [sub.reference.tolist()]).score:.2f}")
    out = os.path.splitext(a.pred)[0] + "_polished.csv"
    df.to_csv(out, index=False)
    s = df.sample(min(30, len(df)), random_state=0)[["uid", "reference", "raw", "polished"]]
    s["rating_1to5"] = ""
    s.to_csv(os.path.splitext(a.pred)[0] + "_manual_rating.csv", index=False)
    print("saved", out, "and a 30-row manual rating sheet")
