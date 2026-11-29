"""Write the Ruiz-scaled LP (10 passes, as in the solver) as a new .bin, exact or with the matrix rounded to fp32."""
import numpy as np, sys
from lpbin import read, write
def ruiz(d, passes=10):
    m, n = d["m"], d["n"]; rp, ci = d["rp"], d["ci"]; v = d["v"].copy()
    rows = np.repeat(np.arange(m), np.diff(rp)); Dr = np.ones(m); Dc = np.ones(n)
    for _ in range(passes):
        a = np.abs(v)
        rmax = np.zeros(m); np.maximum.at(rmax, rows, a); cmax = np.zeros(n); np.maximum.at(cmax, ci, a)
        r = np.where(rmax > 0, np.sqrt(rmax), 1.0); c = np.where(cmax > 0, np.sqrt(cmax), 1.0)
        v = v / r[rows] / c[ci]; Dr /= r; Dc /= c
    e = dict(d); e["v"] = v; e["b"] = d["b"] * Dr; e["c"] = d["c"] * Dc
    return e
if __name__ == "__main__":
    d = ruiz(read(sys.argv[1]))
    if sys.argv[2] == "round": d["v"] = d["v"].astype(np.float32).astype(np.float64)
    write(sys.argv[3], d)
