#!/usr/bin/env python3
"""Make the report figures from the benchmark CSVs and rail4284 JSON logs.

usage: python tools/plot.py --cpu bench/win_cpu_results.csv --gpu bench/win_gpu_results.csv
                            [--rail bench/logs/11_rail_long_gpu_*.txt bench/logs/12_rail_cpu_*.txt]
Writes report/fig_time_per_iter.png, report/fig_accuracy_floor.png, report/tables.md.
Every number plotted is read from those files; nothing is estimated.
"""
import argparse, csv, json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PREC = ["fp64", "mixed", "fp32"]
COL = {"fp64": "#1f4e79", "mixed": "#7aa6c2", "fp32": "#c0504d"}

def load(p):
    return {(r["instance"], r["precision"], float(r["tol"])): r for r in csv.DictReader(open(p))}

def worst(r):
    return max(float(r["pres"]), float(r["dres"]), float(r["gap"]))

def ms(r):
    return 1000.0 * float(r["iter_seconds"]) / int(r["iters"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--rail", nargs="*", default=[])
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    c, g = load(a.cpu), load(a.gpu)
    names = sorted({k[0] for k in c}, key=lambda n: int(c[(n, "fp64", 1e-8)]["nnz"]))
    rail = []
    for pat in a.rail:
        for f in glob.glob(pat):
            for line in open(f):
                if line.startswith("{"):
                    rail.append(json.loads(line))

    # ---- figure 1: time per iteration vs nonzeros ----
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    series = [("CPU fp64 (1 thread)", c, "fp64", "o", "#555555"),
              ("GPU fp64", g, "fp64", "s", COL["fp64"]),
              ("GPU fp32", g, "fp32", "^", COL["fp32"])]
    for label, d, p, mk, col in series:
        xs = [int(d[(n, p, 1e-8)]["nnz"]) for n in names]
        ys = [ms(d[(n, p, 1e-8)]) for n in names]
        dev = "cpu" if d is c else "gpu"
        for r in rail:
            if r["device"] == dev and r["precision"] == p:
                xs.append(int(r["nnz"])); ys.append(1000 * r["iter_seconds"] / r["iters"])
        ax.scatter(xs, ys, marker=mk, color=col, label=label, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("nonzeros in A"); ax.set_ylabel("milliseconds per PDHG iteration")
    ax.set_title("Time per iteration (RTX 3050 Laptop vs Ryzen 7 7435HS, 1 thread)")
    ax.grid(True, which="major", alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_time_per_iter.png", dpi=160); plt.close(fig)

    # ---- figure 2: accuracy reached when asked for 1e-8 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    w = 0.27
    for i, p in enumerate(PREC):
        vals = [worst(g[(n, p, 1e-8)]) for n in names]
        ax.bar([j + (i - 1) * w for j in range(len(names))], vals, w, color=COL[p], label=p)
    ax.axhline(1e-8, color="black", lw=0.8, ls="--"); ax.text(len(names) - 0.5, 1.2e-8, "target 1e-8", ha="right", fontsize=8)
    ax.set_yscale("log"); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("worst relative KKT residual (fp64 check)")
    ax.set_title("Accuracy reached on the GPU with tol = 1e-8, 300k iteration cap")
    ax.legend(frameon=False); ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_accuracy_floor.png", dpi=160); plt.close(fig)

    # ---- tables ----
    out = ["# Generated tables (tools/plot.py)\n",
           "## Iterations to tolerance (GPU; x = not converged in 300k, value = worst residual)\n",
           "| instance | nnz | " + " | ".join(f"{p} {t:g}" for t in [1e-4, 1e-6, 1e-8] for p in PREC) + " |",
           "|---|---|" + "---|" * 9]
    for n in names:
        cells = []
        for t in [1e-4, 1e-6, 1e-8]:
            for p in PREC:
                r = g[(n, p, t)]
                cells.append(r["iters"] if r["converged"] == "True" else f"x {worst(r):.0e}")
        out.append(f"| {n} | {g[(n,'fp64',1e-8)]['nnz']} | " + " | ".join(cells) + " |")
    agree = sum((c[k]["iters"], c[k]["converged"]) == (g[k]["iters"], g[k]["converged"]) for k in c)
    out.append(f"\nCPU and GPU give identical iteration counts and convergence on {agree} of {len(c)} runs.")
    diffs = [k for k in c if (c[k]["iters"], c[k]["converged"]) != (g[k]["iters"], g[k]["converged"])]
    for k in diffs:
        out.append(f"- differs: {k[0]} {k[1]} tol {k[2]:g}: CPU {c[k]['converged']}/{c[k]['iters']}, GPU {g[k]['converged']}/{g[k]['iters']}")
    out.append("\n## Time per iteration, ms (tol 1e-8 runs)\n")
    out.append("| instance | nnz | CPU fp64 | CPU fp32 | GPU fp64 | GPU mixed | GPU fp32 |\n|---|---|---|---|---|---|---|")
    for n in names:
        out.append(f"| {n} | {c[(n,'fp64',1e-8)]['nnz']} | " + " | ".join(f"{ms(d[(n,p,1e-8)]):.4f}" for d, p in
                   [(c, "fp64"), (c, "fp32"), (g, "fp64"), (g, "mixed"), (g, "fp32")]) + " |")
    if rail:
        out.append("\n## rail4284 (m=4284, n=1096894, nnz=11284032), tol 1e-4\n")
        out.append("| device | precision | iterations | converged | restarts | worst residual | ms/iter | iter s | check s |\n|---|---|---|---|---|---|---|---|---|")
        for r in sorted(rail, key=lambda r: (r["device"], r["precision"])):
            out.append(f"| {r['device']} | {r['precision']} | {r['iters']} | {r['converged']} | {r['restarts']} | "
                       f"{max(r['pres'], r['dres'], r['gap']):.2e} | {1000*r['iter_seconds']/r['iters']:.3f} | "
                       f"{r['iter_seconds']:.1f} | {r['check_seconds']:.1f} |")
    open(f"{a.out}/tables.md", "w").write("\n".join(out) + "\n")
    print("wrote", a.out)

if __name__ == "__main__":
    main()
