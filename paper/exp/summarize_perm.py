"""Summarise the permutation ensembles. Because the trajectory does not depend on the tolerance
(the tolerance only stops the run), convergence at 1e-4 and 1e-6 is read from the 1e-8 traces:
a run 'converges at tol' at the first check where the worst residual is below tol."""
import csv, json, statistics as st
I = ["sctest", "israel", "standata", "standmps"]; P = ["fp64", "mixed", "fp32"]
def worst(r): return max(float(r["pres"]), float(r["dres"]), float(r["gap"]))
rows = []
for i in I:
    for p in P:
        res = []
        for s in range(1, 21):
            tr = list(csv.DictReader(open(f"perm/{i}_s{s}_{p}.csv"))); w = [worst(r) for r in tr]; it = [int(r["iter"]) for r in tr]
            j = json.load(open(f"perm/{i}_s{s}_{p}.json"))
            first = {t: next((k for k, x in zip(it, w) if x < t), None) for t in [1e-4, 1e-6, 1e-8]}
            res.append(dict(best=min(w), final=max(j["pres"], j["dres"], j["gap"]), conv8=j["converged"], first=first, iters=j["iters"]))
        def cnt(t): return sum(r["first"][t] is not None for r in res)
        def med_it(t):
            v = [r["first"][t] for r in res if r["first"][t] is not None]; return int(st.median(v)) if v else None
        fin = sorted(r["final"] for r in res); best = sorted(r["best"] for r in res)
        rows.append(dict(inst=i, prec=p, c4=cnt(1e-4), c6=cnt(1e-6), c8=cnt(1e-8), it6=med_it(1e-6), it8=med_it(1e-8),
                         fin_min=fin[0], fin_med=st.median(fin), fin_max=fin[-1], best_min=best[0], best_med=st.median(best), best_max=best[-1]))
with open("perm_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['inst']:9s} {r['prec']:6s} conv@1e-4 {r['c4']:2d}/20  @1e-6 {r['c6']:2d}/20 (med it {r['it6']})  @1e-8 {r['c8']:2d}/20 (med it {r['it8']})  "
          f"final {r['fin_min']:.1e}/{r['fin_med']:.1e}/{r['fin_max']:.1e}  best {r['best_min']:.1e}/{r['best_med']:.1e}/{r['best_max']:.1e}")
