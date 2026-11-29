"""Read/write the gpu-pdhg .bin format, and make variants: fp32-rounded matrix, row/column permutations."""
import numpy as np, sys
MAGIC = 0x50444831
def read(p):
    with open(p, "rb") as f:
        magic, m, n, m_eq, nnz = np.fromfile(f, "<i4", 5); assert magic == MAGIC
        oc = np.fromfile(f, "<f8", 1)[0]
        rp = np.fromfile(f, "<i4", m + 1); ci = np.fromfile(f, "<i4", nnz); v = np.fromfile(f, "<f8", nnz)
        b = np.fromfile(f, "<f8", m); c = np.fromfile(f, "<f8", n)
    return dict(m=int(m), n=int(n), m_eq=int(m_eq), oc=oc, rp=rp, ci=ci, v=v, b=b, c=c)
def write(p, d):
    with open(p, "wb") as f:
        np.array([MAGIC, d["m"], d["n"], d["m_eq"], len(d["v"])], "<i4").tofile(f)
        np.array([d["oc"]], "<f8").tofile(f)
        d["rp"].astype("<i4").tofile(f); d["ci"].astype("<i4").tofile(f); d["v"].astype("<f8").tofile(f)
        d["b"].astype("<f8").tofile(f); d["c"].astype("<f8").tofile(f)
def rounded(d):
    e = dict(d); e["v"] = d["v"].astype(np.float32).astype(np.float64); return e
def permuted(d, seed):
    """Equivalent LP: rows permuted within the equality block and within the inequality block; columns permuted."""
    rng = np.random.default_rng(seed); m, n, me = d["m"], d["n"], d["m_eq"]
    rperm = np.concatenate([rng.permutation(me), me + rng.permutation(m - me)])   # new row i <- old row rperm[i]
    cperm = rng.permutation(n); cinv = np.empty(n, int); cinv[cperm] = np.arange(n)  # new col of old col j = cinv[j]
    rows, cols, vals = [], [], []
    for i_new, i_old in enumerate(rperm):
        s, e = d["rp"][i_old], d["rp"][i_old + 1]
        nc = cinv[d["ci"][s:e]]; o = np.argsort(nc)
        rows.append(np.full(e - s, i_new)); cols.append(nc[o]); vals.append(d["v"][s:e][o])
    cnt = np.array([len(r) for r in rows]); rp = np.zeros(m + 1, int); np.cumsum(cnt, out=rp[1:])
    return dict(m=m, n=n, m_eq=me, oc=d["oc"], rp=rp, ci=np.concatenate(cols), v=np.concatenate(vals),
                b=d["b"][rperm], c=d["c"][cperm])
if __name__ == "__main__":
    src, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
    d = read(src)
    write(out, rounded(d) if mode == "round" else permuted(d, int(mode)))
