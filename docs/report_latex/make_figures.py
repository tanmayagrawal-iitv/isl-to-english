"""Makes the report's three data figures. Edit the numbers below if you get final values, then run: python make_figures.py
NOTE: the training curves were transcribed from the Colab screenshots of the 20-epoch runs. Replace them with the data in each run's
log.csv (new runs) or the Colab output if any value looks wrong. R1's epoch log is incomplete (epochs 7-9 not visible), so R1 is not plotted."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, TEAL, ORANGE, GREY = "#1F2A44", "#0F9D8E", "#E07B39", "#9CA3AF"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ---- training curves (validation set, 2000 clips) ---------------------------------------------------------
ep = list(range(1, 21))
r2_loss = [4.779, 4.545, 4.416, 4.330, 4.266, 4.223, 4.178, 4.140, 4.114, 4.088, 4.065, 4.052, 4.033, 4.018, 4.009, 3.993, 3.985, 3.977, 3.965, 3.960]
r3_loss = [4.774, 4.543, 4.424, 4.338, 4.277, 4.231, 4.190, 4.161, 4.129, 4.110, 4.085, 4.067, 4.047, 4.036, 4.026, 4.018, 4.006, 3.997, 3.992, 3.987]
r2_gap = [0.143, 0.232, 0.280, 0.344, 0.392, 0.414, 0.452, 0.481, 0.513, 0.533, 0.566, 0.588, 0.610, 0.634, 0.641, 0.665, 0.686, 0.694, 0.707, 0.726]
r3_gap = [0.145, 0.222, 0.264, 0.321, 0.358, 0.396, 0.429, 0.460, 0.489, 0.521, 0.523, 0.560, 0.574, 0.591, 0.609, 0.637, 0.643, 0.650, 0.683, 0.699]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
ax[0].plot(ep, r2_loss, color=TEAL, lw=1.8, label="R2 (richer features)"); ax[0].plot(ep, r3_loss, color=ORANGE, lw=1.8, ls="--", label="R3 (+ face points)")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("validation loss"); ax[0].legend(frameon=False)
ax[1].plot(ep, r2_gap, color=TEAL, lw=1.8); ax[1].plot(ep, r3_gap, color=ORANGE, lw=1.8, ls="--")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("loss gap (shuffled $-$ real poses)")
fig.tight_layout(); fig.savefig("figures/fig_curves.pdf"); plt.close(fig)

# ---- test BLEU with 95% bootstrap intervals ----------------------------------------------------------------
runs = ["R1\nbaseline", "R2\nricher features", "R3\n+ face points", "R2, 40 epochs\n(final model)"]
real, lo, hi = [1.59, 1.66, 1.58, 1.90], [1.45, 1.54, 1.43, 1.76], [1.72, 1.79, 1.71, 2.05]
shuf = [0.16, 0.19, 0.09, 0.16]
fig, ax = plt.subplots(figsize=(6.2, 2.7)); x = range(4)
ax.bar([i - 0.2 for i in x], real, 0.38, color=TEAL, label="real poses", yerr=[[r - l for r, l in zip(real, lo)], [h - r for r, h in zip(real, hi)]], capsize=3, ecolor=NAVY)
ax.bar([i + 0.2 for i in x], shuf, 0.38, color=GREY, label="shuffled poses (control)")
ax.set_xticks(list(x)); ax.set_xticklabels(runs); ax.set_ylabel("test BLEU"); ax.set_ylim(0, 2.4); ax.legend(frameon=False, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig("figures/fig_bleu.pdf"); plt.close(fig)

# ---- BLEU by reference length ---------------------------------------------------------------------------------
buckets = ["$\\leq$4 words\n(n=764)", "5-9 words\n(n=4,053)", "10-14 words\n(n=3,831)", "15+ words\n(n=2,335)"]
fig, ax = plt.subplots(figsize=(6.0, 2.7)); x = range(4)
for k, (lab, vals, col) in enumerate([("R2, 20 epochs", [1.79, 1.92, 1.50, 1.29], TEAL), ("R3, 20 epochs", [1.66, 1.92, 1.43, 1.13], ORANGE),
                                      ("R2, 40 epochs + repeat-blocking", [1.82, 2.03, 1.75, 1.56], NAVY)]):
    ax.bar([i + (k - 1) * 0.27 for i in x], vals, 0.25, color=col, label=lab)
ax.set_xticks(list(x)); ax.set_xticklabels(buckets); ax.set_ylabel("test BLEU (real poses)"); ax.set_ylim(0, 2.7); ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=7.5)
fig.tight_layout(); fig.savefig("figures/fig_length.pdf"); plt.close(fig)
print("figures written")
