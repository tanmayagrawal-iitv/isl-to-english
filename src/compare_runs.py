"""Compare finished runs with bootstrap confidence intervals: are the differences bigger than test-set noise?
Usage: python compare_runs.py --runs base=<dir>/predictions.csv feat=<dir>/predictions.csv face=<dir>/predictions.csv
The first run listed is the reference for the paired differences. All runs must use the same test clips.
Note: this measures test-set noise only, not training randomness (each run was trained once with one seed)."""
import argparse
import numpy as np, pandas as pd
from sacrebleu.metrics import BLEU

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/predictions.csv (first = reference run)")
ap.add_argument("--n", type=int, default=300, help="bootstrap resamples"); ap.add_argument("--col", default="raw")
a = ap.parse_args()

bleu = BLEU()
names, dfs, S = [], [], []
for item in a.runs:
    name, path = item.split("=", 1)
    df = pd.read_csv(path).fillna("")
    names.append(name); dfs.append(df)
    S.append(np.array(bleu._extract_corpus_statistics(df[a.col].tolist(), [df.reference.tolist()]), dtype=np.float64))
for n, df in zip(names, dfs):
    if not df.uid.equals(dfs[0].uid): raise SystemExit(f"'{n}' has different clips or a different order than '{names[0]}', so the runs cannot be paired.")

N = len(dfs[0])
score = lambda s: bleu._compute_score_from_stats(s.sum(0).tolist()).score
idx = np.random.default_rng(0).integers(0, N, (a.n, N))            # the same resamples for every run -> paired comparison
boot = np.array([[score(s[i]) for i in idx] for s in S])
print(f"{N} test clips, {a.n} bootstrap resamples\n")
for k, name in enumerate(names):
    lo, hi = np.percentile(boot[k], [2.5, 97.5])
    print(f"{name:10s} BLEU {score(S[k]):.2f}   95% CI {lo:.2f} to {hi:.2f}")
for k in range(1, len(names)):
    d = boot[k] - boot[0]; lo, hi = np.percentile(d, [2.5, 97.5])
    verdict = "clear difference" if (lo > 0 or hi < 0) else "NOT clearly different (interval includes 0)"
    print(f"{names[k]} minus {names[0]}: {score(S[k]) - score(S[0]):+.2f}   95% CI {lo:+.2f} to {hi:+.2f}   -> {verdict}")
