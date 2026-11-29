"""Repeat the predictions with HiGHS's interior-point solution (no crossover) as well as the simplex solution.

standata and standmps have many optimal solutions, so the predicted limits depend on which optimal point is graded.
Writes predict_ipm.json. Uses the grader and helpers from predict.py.
"""
import json, os
import numpy as np, highspy
from lpbin import read
import predict as P

def solve_ipm(d):
    m, n, me = d["m"], d["n"], d["m_eq"]
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    for k, v in [("solver", "ipm"), ("run_crossover", "off"), ("ipm_optimality_tolerance", 1e-12),
                 ("primal_feasibility_tolerance", 1e-10), ("dual_feasibility_tolerance", 1e-10)]:
        h.setOptionValue(k, v)
    lp = highspy.HighsLp(); lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = d["c"]; lp.col_lower_ = np.zeros(n); lp.col_upper_ = np.full(n, highspy.kHighsInf)
    lp.row_lower_ = d["b"].copy(); lp.row_upper_ = np.where(np.arange(m) < me, d["b"], highspy.kHighsInf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = d["rp"].astype(np.int32); lp.a_matrix_.index_ = d["ci"].astype(np.int32); lp.a_matrix_.value_ = d["v"]
    h.passModel(lp); h.run(); s = h.getSolution()
    return np.array(s.col_value), np.array(s.row_dual)

def fp32_storage(d, x, y, Dr, Dc):
    xs = (x / Dc).astype(np.float32).astype(np.float64) * Dc
    ys = (y / Dr).astype(np.float32).astype(np.float64) * Dr
    return P.grade(d, xs, ys)["worst"]

if __name__ == "__main__":
    res = {}
    for inst in ["sctest", "israel", "standata", "standmps"]:
        d = read(os.path.join(P.DATA, f"{inst}.bin"))
        Dr, Dc, sv, rows = P.scaling(d)
        e = dict(d); e["v"] = sv.astype(np.float32).astype(np.float64) / Dr[rows] / Dc[d["ci"]]
        xs, ys, _ = P.solve(e); xi, yi = solve_ipm(e)
        xo, yo, _ = P.solve(d); xoi, yoi = solve_ipm(d)
        r = dict(mixed_pred_simplex=P.grade(d, xs, ys)["worst"], mixed_pred_ipm=P.grade(d, xi, yi)["worst"],
                 fp32_storage_simplex=fp32_storage(d, xo, yo, Dr, Dc), fp32_storage_ipm=fp32_storage(d, xoi, yoi, Dr, Dc),
                 rel_diff_x_simplex_vs_ipm=float(np.linalg.norm(xo - xoi) / max(1, np.linalg.norm(xo))),
                 rel_diff_y_simplex_vs_ipm=float(np.linalg.norm(yo - yoi) / max(1, np.linalg.norm(yo))))
        res[inst] = r
        print(inst, {k: f"{v:.2e}" for k, v in r.items()})
    json.dump(res, open("predict_ipm.json", "w"), indent=1)
