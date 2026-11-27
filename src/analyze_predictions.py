"""Detailed report for a finished run: overall scores, by sentence length, content-word recall, repeats, best matches.
Usage: python analyze_predictions.py --pred runs/base/predictions.csv        (writes analysis_report.txt next to it)
"""
import argparse, os, re
import pandas as pd, sacrebleu

ap = argparse.ArgumentParser(); ap.add_argument("--pred", required=True); a = ap.parse_args()
df = pd.read_csv(a.pred).fillna("")
tok = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
stop = set("the a an of to in on and is was it he she they we you i for with that this at as by be are has have had his her their from not but or".split())
rec = lambda ref, hyp: len((tok(ref) - stop) & (tok(hyp) - stop)) / max(1, len(tok(ref) - stop))
df["n"] = df.reference.str.split().str.len()
df["real"] = [rec(x, y) for x, y in zip(df.reference, df.raw)]
df["shuf"] = [rec(x, y) for x, y in zip(df.reference, df.raw_shuffled)]
out = []
P = lambda *s: out.append(" ".join(str(x) for x in s))
bl = lambda col, d: sacrebleu.corpus_bleu(d[col].tolist(), [d.reference.tolist()]).score
P(f"clips: {len(df)} | unique outputs: {df.raw.nunique()} ({df.raw.nunique() / len(df):.1%})")
P(f"BLEU real {bl('raw', df):.2f} | shuffled {bl('raw_shuffled', df):.2f}")
P(f"content-word recall real {df.real.mean():.1%} | shuffled {df.shuf.mean():.1%}")
P(f"outputs with >=1 content word right {(df.real > 0).mean():.1%} | >=50% right {(df.real >= 0.5).mean():.1%}")
P(f"exact matches: {(df.reference.str.lower().str.strip(' .') == df.raw.str.lower().str.strip(' .')).sum()} clips")
P("\nBy reference length:")
for name, mask in [("<=4 words", df.n <= 4), ("5-9 words", (df.n >= 5) & (df.n <= 9)), ("10-14 words", (df.n >= 10) & (df.n <= 14)), ("15+ words", df.n >= 15)]:
    d = df[mask]
    if len(d): P(f"  {name:12s} n={len(d):5d} | BLEU {bl('raw', d):5.2f} (shuffled {bl('raw_shuffled', d):5.2f}) | recall {d.real.mean():.1%} (shuffled {d.shuf.mean():.1%})")
P("\nMost repeated outputs:"); P(df.raw.value_counts().head(8).to_string())
P("\nBest matches:"); P(df.sort_values("real", ascending=False).head(10)[["reference", "raw"]].to_string(index=False))
P("\nRandom sample:"); P(df.sample(min(8, len(df)), random_state=1)[["reference", "raw"]].to_string(index=False))
txt = "\n".join(out); print(txt)
open(os.path.join(os.path.dirname(os.path.abspath(a.pred)), "analysis_report.txt"), "w", encoding="utf-8").write(txt)
