"""Figure 1: final and best residual over 20 row/column permutations per instance (CPU, eps = 1e-8, 300k cap)."""
import csv, json
import numpy as np
from style import plt, COL, MARK, INK2, target_line
I = ["sctest", "israel", "standata", "standmps"]
def worst(r): return max(float(r["pres"]), float(r["dres"]), float(r["gap"]))
fig, ax = plt.subplots(figsize=(6.3, 2.9))
rng = np.random.default_rng(0)
off = {"fp64": -0.27, "mixed": -0.09, "fp32": 0.13}
for j, inst in enumerate(I):
    for p in ["fp64", "mixed", "fp32"]:
        fin, best = [], []
        for s in range(1, 21):
            js = json.load(open(f"exp/perm/{inst}_s{s}_{p}.json")); fin.append(max(js["pres"], js["dres"], js["gap"]))
            best.append(min(worst(r) for r in csv.DictReader(open(f"exp/perm/{inst}_s{s}_{p}.csv"))))
        x = j + off[p] + rng.uniform(-0.04, 0.04, 20)
        ax.scatter(x, fin, s=16, marker=MARK[p], color=COL[p], edgecolor="white", linewidth=0.5, zorder=3,
                   label=f"{p}, final" if j == 0 else None)
        if p == "fp32":
            ax.scatter(j + 0.31 + rng.uniform(-0.04, 0.04, 20), best, s=16, marker=MARK[p], facecolor="white",
                       edgecolor=COL[p], linewidth=0.9, zorder=3, label="fp32, best seen" if j == 0 else None)
target_line(ax, 1e-8, "target $10^{-8}$")
ax.set_yscale("log"); ax.set_xticks(range(len(I))); ax.set_xticklabels(I); ax.set_xlim(-0.55, len(I) - 0.45)
ax.grid(False, axis="x"); ax.set_ylabel("worst relative KKT residual")
ax.legend(ncol=4, loc="upper left", handletextpad=0.2, columnspacing=0.9, fontsize=7.5)
ax.set_ylim(1e-9, 3e-3)
fig.savefig("fig_ensemble.pdf"); plt.close(fig); print("ok")
