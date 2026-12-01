"""Figure 2: residual history on standata and standmps (CPU), with direct line labels.

The two instances are stacked so each panel spans the full text width and the
oscillations in the traces stay visible.
"""
import csv
from matplotlib.ticker import NullLocator
from style import plt, COL, INK2, target_line

fig, axs = plt.subplots(2, 1, figsize=(6.3, 4.3), sharex=True)
for ax, inst in zip(axs, ["standata", "standmps"]):
    ends = {}
    for p, f in [("fp64", f"floor_{inst}_fp64.csv"), ("mixed", f"floor_{inst}_mixed.csv"), ("fp32", f"trace_{inst}_fp32.csv")]:
        rows = list(csv.DictReader(open(f)))
        xs = [int(r["iter"]) / 1000 for r in rows]
        ys = [max(float(r["pres"]), float(r["dres"]), float(r["gap"])) for r in rows]
        ax.plot(xs, ys, color=COL[p], lw=1.0, label=p, solid_joinstyle="round")
        ends[p] = (xs[-1], ys[-1])
    # Direct labels at line ends. The mixed level sits just below the 1e-8 target
    # line, so its label is nudged down to stay clear of the dashed line.
    for p, (x, y) in ends.items():
        dy = -5 if p == "mixed" else 0
        ax.annotate(p, xy=(x, y), xytext=(3, dy), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK2, annotation_clip=False)
    target_line(ax, 1e-8, "target $10^{-8}$", side="right")
    ax.set_yscale("log"); ax.set_title(inst, loc="left", color="#191919")
    ax.set_xlim(0, 320); ax.set_ylim(1e-14, 10)
    ax.set_yticks([1e0, 1e-4, 1e-8, 1e-12])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("worst relative\nKKT residual")
axs[1].set_xticks([0, 50, 100, 150, 200, 250, 300])
axs[1].set_xlabel("iteration (thousands)")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(h_pad=1.0); fig.savefig("fig_history.pdf"); plt.close(fig)
print("history written")
