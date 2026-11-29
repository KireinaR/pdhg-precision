"""Shared figure style: validated categorical slots 1-3 (fp64, mixed, fp32), shapes as a second encoding."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"fp64": "#257de0", "mixed": "#f47230", "fp32": "#00b894"}
MARK = {"fp64": "o", "mixed": "s", "fp32": "^"}
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "legend.frameon": False, "legend.fontsize": 8, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
def target_line(ax, y, label, side="right"):
    ax.axhline(y, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    x, dx, ha = (1, -2, "right") if side == "right" else (0, 2, "left")
    ax.annotate(label, xy=(x, y), xycoords=("axes fraction", "data"), xytext=(dx, 3), textcoords="offset points",
                ha=ha, va="bottom", fontsize=7.5, color=INK2)
