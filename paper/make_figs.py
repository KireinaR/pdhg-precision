"""Figures 1 and 3 and the LaTeX table rows, read only from the benchmark files in this folder."""
import csv, json, glob
from style import plt, COL, MARK, INK, INK2, target_line

L = lambda p: {(r["instance"], r["precision"], float(r["tol"])): r for r in csv.DictReader(open(p))}
g, c = L("win_gpu_results.csv"), L("win_cpu_results.csv")
names = sorted({k[0] for k in g}, key=lambda n: int(g[(n, "fp64", 1e-8)]["nnz"]))
worst = lambda r: max(float(r["pres"]), float(r["dres"]), float(r["gap"]))
ms = lambda r: 1000 * float(r["iter_seconds"]) / int(r["iters"])
rail = [json.loads(open(f).read().strip()) for f in sorted(glob.glob("1[12]_rail_*.txt"))]
PREC = ["fp64", "mixed", "fp32"]

# Figure 1: dot plot of the final residual at tol 1e-8 (GPU). Dots, not bars: a log axis has no zero.
fig, ax = plt.subplots(figsize=(6.3, 2.6))
off = {"fp64": -0.22, "mixed": 0.0, "fp32": 0.22}
for j, n in enumerate(names):
    vals = [worst(g[(n, p, 1e-8)]) for p in PREC]
    ax.plot([j - 0.22, j + 0.22], [min(vals), max(vals)], color="#cfcfcf", lw=0.8, zorder=1)
for p in PREC:
    xs = [j + off[p] for j in range(len(names))]
    ys = [worst(g[(n, p, 1e-8)]) for n in names]
    ax.scatter(xs, ys, s=26, marker=MARK[p], color=COL[p], edgecolor="white", linewidth=0.8, zorder=3, label=p)
target_line(ax, 1e-8, "target $10^{-8}$")
ax.set_yscale("log"); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=25, ha="right")
ax.set_xlim(-0.6, len(names) - 0.4); ax.grid(False, axis="x")
ax.set_ylabel("final worst relative\nKKT residual")
ax.legend(ncol=3, loc="upper left", handletextpad=0.3, columnspacing=1.2)
fig.savefig("fig_accuracy.pdf"); plt.close(fig)

# Figure 3: ms per iteration vs nonzeros. Colour = precision, filled = GPU, hollow = CPU.
fig, ax = plt.subplots(figsize=(4.7, 3.0))
for dev, d, filled in [("cpu", c, False), ("gpu", g, True)]:
    for p in ["fp64", "fp32"]:
        xs = [int(d[(n, p, 1e-8)]["nnz"]) for n in names] + [r["nnz"] for r in rail if r["device"] == dev and r["precision"] == p]
        ys = [ms(d[(n, p, 1e-8)]) for n in names] + [1000 * r["iter_seconds"] / r["iters"] for r in rail if r["device"] == dev and r["precision"] == p]
        ax.scatter(xs, ys, s=24, marker=MARK[p], zorder=3,
                   facecolor=COL[p] if filled else "white", edgecolor=COL[p], linewidth=1.0,
                   label=f"{dev.upper()} {p}" + (" (1 thread)" if dev == "cpu" else ""))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("nonzeros in $A$"); ax.set_ylabel("ms per iteration")
ax.annotate("GPU on small instances:\nflat, launch-bound", xy=(2.8e3, 4.2e-2), xytext=(300, 1.0), fontsize=7.5, color=INK2, ha="center",
            arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.6))
ax.annotate("rail4284", xy=(4.5e6, 9.0), fontsize=7.5, color=INK2, ha="right")
ax.set_xlim(12, 6e7)
ax.legend(loc="lower right", handletextpad=0.3)
fig.savefig("fig_time.pdf"); plt.close(fig)
print("figures written")

def sci(v):
    a, e = f"{v:.1e}".split("e"); return f"{a}e{int(e)}"
def fmt(r):
    return r["iters"] if r["converged"] == "True" else r"$\times$\,%s" % sci(worst(r))
out = ["% tab_instances"] + [f"{n} & {g[(n,'fp64',1e-8)]['m']} & {g[(n,'fp64',1e-8)]['n']} & {g[(n,'fp64',1e-8)]['nnz']} \\\\" for n in names]
out += ["% tab_results"] + [f"{n} & " + " & ".join(fmt(g[(n, p, t)]) for t in [1e-4, 1e-6, 1e-8] for p in PREC) + " \\\\" for n in names]
out += ["% rail"] + [f"{r['device']} {r['precision']} iters={r['iters']} ms={1000*r['iter_seconds']/r['iters']:.3f} worst={max(r['pres'],r['dres'],r['gap']):.2e}" for r in rail]
open("tables_generated.tex", "w").write("\n".join(out) + "\n")
print("tables written")
