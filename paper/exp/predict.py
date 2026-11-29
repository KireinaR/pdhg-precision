"""Predict the accuracy floors of mixed and fp32 precision from an exact LP solution.

The grader is a copy of the solver's fp64 Evaluator (src/cpu/pdhg.hpp).
Predictions:
  mixed: solve, with HiGHS, the LP whose scaled matrix is rounded to fp32 (the matrix that mixed mode uses),
         then grade that solution against the original LP.
  fp32:  take HiGHS's solution of the original LP, scale it, round x and y to fp32 (as fp32 iterates are stored),
         unscale, and grade against the original LP.
"""
import sys, json, os
import numpy as np, highspy
from lpbin import read
from scaled import ruiz

# repository layout: paper/exp/ -> ../../data/
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")

def grade(d, x, y):
    m, n, me = d["m"], d["n"], d["m_eq"]
    rows = np.repeat(np.arange(m), np.diff(d["rp"]))
    Ax = np.bincount(rows, weights=d["v"] * x[d["ci"]], minlength=m)
    Aty = np.bincount(d["ci"], weights=d["v"] * y[rows], minlength=n)
    r = d["b"] - Ax; keep = (np.arange(m) < me) | (r > 0)
    t = d["c"] - Aty
    nb, nc = np.linalg.norm(d["b"]), np.linalg.norm(d["c"])
    cx, by = d["c"] @ x, d["b"] @ y
    p = np.linalg.norm(r[keep]) / (1 + nb); dd = np.linalg.norm(t[t < 0]) / (1 + nc)
    g = abs(cx - by) / (1 + abs(cx) + abs(by))
    return dict(pres=p, dres=dd, gap=g, worst=max(p, dd, g))

def solve(d):
    m, n, me = d["m"], d["n"], d["m_eq"]
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    for k, v in [("primal_feasibility_tolerance", 1e-10), ("dual_feasibility_tolerance", 1e-10)]:
        h.setOptionValue(k, v)
    lp = highspy.HighsLp(); lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = d["c"]; lp.col_lower_ = np.zeros(n); lp.col_upper_ = np.full(n, highspy.kHighsInf)
    lp.row_lower_ = d["b"].copy(); lp.row_upper_ = np.where(np.arange(m) < me, d["b"], highspy.kHighsInf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = d["rp"].astype(np.int32); lp.a_matrix_.index_ = d["ci"].astype(np.int32); lp.a_matrix_.value_ = d["v"]
    h.passModel(lp); h.run()
    s = h.getSolution()
    return np.array(s.col_value), np.array(s.row_dual), h.modelStatusToString(h.getModelStatus())

def scaling(d):
    """Return Dr, Dc and the scaled matrix values, exactly as scaled.py (verified to match the solver)."""
    s = ruiz(d)
    rows = np.repeat(np.arange(d["m"]), np.diff(d["rp"]))
    # recover Dr, Dc from b and c where possible is fragile; recompute directly
    m, n = d["m"], d["n"]; v = d["v"].copy(); Dr = np.ones(m); Dc = np.ones(n)
    for _ in range(10):
        a = np.abs(v); rmax = np.zeros(m); np.maximum.at(rmax, rows, a); cmax = np.zeros(n); np.maximum.at(cmax, d["ci"], a)
        r = np.where(rmax > 0, np.sqrt(rmax), 1.0); c = np.where(cmax > 0, np.sqrt(cmax), 1.0)
        v = v / r[rows] / c[d["ci"]]; Dr /= r; Dc /= c
    assert np.array_equal(v, s["v"])
    return Dr, Dc, v, rows

def main(names):
    out = {}
    for inst in names:
        d = read(os.path.join(DATA, f"{inst}.bin"))
        x, y, st = solve(d)
        base = grade(d, x, y)
        Dr, Dc, sv, rows = scaling(d)
        # matrix that mixed mode uses, expressed in unscaled terms: Dr^-1 fl32(Dr A Dc) Dc^-1
        e = dict(d); e["v"] = sv.astype(np.float32).astype(np.float64) / Dr[rows] / Dc[d["ci"]]
        xm, ym, stm = solve(e)
        mixed_self = grade(e, xm, ym); mixed_pred = grade(d, xm, ym)
        # fp32 storage of the exact solution: scaled iterates x~ = x / Dc, y~ = y / Dr
        xs = (x / Dc).astype(np.float32).astype(np.float64) * Dc
        ys = (y / Dr).astype(np.float32).astype(np.float64) * Dr
        fp32_pred = grade(d, xs, ys)
        # fp32 storage AND fp32 matrix (fp32 mode stores both): grade the rounded point of the rounded LP
        xs2 = (xm / Dc).astype(np.float32).astype(np.float64) * Dc; ys2 = (ym / Dr).astype(np.float32).astype(np.float64) * Dr
        fp32_pred2 = grade(d, xs2, ys2)
        out[inst] = dict(status=st, status_rounded=stm, exact=base, mixed_self=mixed_self, mixed_pred=mixed_pred,
                         fp32_pred=fp32_pred, fp32_pred_with_rounded_matrix=fp32_pred2)
        f = lambda k: f"{out[inst][k]['worst']:.2e}"
        print(f"{inst:9s} {st}/{stm}  exact {f('exact')}  mixed: self {f('mixed_self')} pred {f('mixed_pred')}  fp32 pred {f('fp32_pred')}  fp32+matrix pred {f('fp32_pred_with_rounded_matrix')}")
    json.dump(out, open("predict_results.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main(sys.argv[1:] or ["sctest", "israel", "standata", "standmps"])
