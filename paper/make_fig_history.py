"""Figure 2: residual history on standata and standmps (CPU), with direct line labels."""
import csv
from style import plt, COL, INK2, target_line

fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
for ax, inst in zip(axs, ["standata", "standmps"]):
    for p, f in [("fp64", f"floor_{inst}_fp64.csv"), ("mixed", f"floor_{inst}_mixed.csv"), ("fp32", f"trace_{inst}_fp32.csv")]:
        rows = list(csv.DictReader(open(f)))
        xs = [int(r["iter"]) / 1000 for r in rows]
        ys = [max(float(r["pres"]), float(r["dres"]), float(r["gap"])) for r in rows]
        ax.plot(xs, ys, color=COL[p], lw=1.3, label=p, solid_joinstyle="round")
        ax.annotate(p, xy=(xs[-1], ys[-1]), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK2, annotation_clip=False)
    target_line(ax, 1e-8, "target $10^{-8}$", side="left")
    ax.set_yscale("log"); ax.set_title(inst, loc="left", color="#191919"); ax.set_xlabel("iteration (thousands)")
    ax.set_xlim(0, 330); ax.set_ylim(1e-14, 10)
axs[0].set_ylabel("worst relative KKT residual")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(w_pad=1.2); fig.savefig("fig_history.pdf"); plt.close(fig)
print("history written")
