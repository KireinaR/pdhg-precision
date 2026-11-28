#!/usr/bin/env python3
"""Convert a SuiteSparse LP problem (Matrix Market tarball) to the gpu-pdhg .bin format.

SuiteSparse LP form:  minimize c'x  subject to  A x = b,  lo <= x <= hi.
This tool requires lo == 0 for all variables and no finite upper bounds (rail4284 qualifies
if the check below passes; the script refuses otherwise instead of silently changing the problem).

usage: convert_suitesparse.py rail4284.tar.gz out.bin
Needs only numpy.
"""
import sys, tarfile, io, os
import numpy as np

def log(msg):
    print(msg, flush=True)

def parse_numbers(f, rows, w, label):
    """Read rows*w numbers from the rest of file object f. Uses pandas if present (fast)."""
    try:
        import pandas as pd
        log(f"  parsing {label} with pandas ...")
        df = pd.read_csv(f, sep=r"\s+", header=None, dtype=np.float64, nrows=rows,
                         engine="c")
        return df.to_numpy().reshape(rows, w)
    except ImportError:
        log(f"  pandas not installed; parsing {label} in chunks with numpy (slower, ~1-3 min for rail4284)")
        out, got, chunk = [], 0, 2_000_000
        while got < rows:
            lines = [f.readline() for _ in range(min(chunk, rows - got))]
            lines = [l for l in lines if l]
            if not lines:
                break
            out.append(np.fromstring(b"".join(lines).decode(), sep=" ").reshape(len(lines), w))
            got += len(lines)
            log(f"    {got}/{rows} lines")
        return np.vstack(out)

def read_mtx(f, label=""):
    header = f.readline().decode().lower()
    while True:
        line = f.readline().decode()
        if not line.startswith("%"):
            break
    dims = line.split()
    if "coordinate" in header:
        nr, nc, nz = int(dims[0]), int(dims[1]), int(dims[2])
        pattern = "pattern" in header
        w = 2 if pattern else 3
        data = parse_numbers(f, nz, w, label)
        r = data[:, 0].astype(np.int64) - 1
        c = data[:, 1].astype(np.int64) - 1
        v = np.ones(nz) if pattern else data[:, 2].copy()
        return ("coo", r, c, v, nr, nc)
    nr, nc = int(dims[0]), int(dims[1])
    data = parse_numbers(f, nr * nc, 1, label).reshape(-1)
    return ("dense", data.reshape(nc, nr).T.copy())

def as_vector(obj, n):
    if obj[0] == "dense":
        return obj[1].reshape(-1)
    _, r, c, v, nr, nc = obj
    out = np.zeros(max(nr, nc))
    out[r if nr >= nc else c] = v
    return out

def main():
    tar_path, out = sys.argv[1], sys.argv[2]
    name = os.path.basename(tar_path).split(".")[0]
    t = tarfile.open(tar_path)
    files = {os.path.basename(m.name): m for m in t.getmembers() if m.isfile()}
    print("files in tarball:", sorted(files))
    def get(fn):
        log(f"reading {fn} ...")
        return read_mtx(t.extractfile(files[fn]), fn)
    A = get(f"{name}.mtx")
    _, r, c, v, m, n = A
    b = as_vector(get(f"{name}_b.mtx"), m)[:m]
    cc = as_vector(get(f"{name}_c.mtx"), n)[:n]
    lo = as_vector(get(f"{name}_lo.mtx"), n)[:n]
    hi = as_vector(get(f"{name}_hi.mtx"), n)[:n]
    print(f"m={m} n={n} nnz={len(v)}  lo!=0: {(lo != 0).sum()}  finite hi: {np.isfinite(hi).sum()}"
          f" (hi min {hi.min():g}, max {hi[np.isfinite(hi)].max() if np.isfinite(hi).any() else float('nan'):g})")
    if (lo != 0).any():
        sys.exit("refusing: nonzero lower bounds (would need a shift)")
    if np.isfinite(hi).any() and hi[np.isfinite(hi)].min() < 1e20:
        sys.exit("refusing: finite upper bounds present (the .bin format has none); not changing the problem silently")
    order = np.lexsort((c, r))                       # CSR order: by row then column
    r, c, v = r[order], c[order], v[order]
    row_ptr = np.zeros(m + 1, np.int64)
    np.cumsum(np.bincount(r, minlength=m), out=row_ptr[1:])
    with open(out, "wb") as f:
        np.array([0x50444831, m, n, m, len(v)], dtype="<i4").tofile(f)   # all rows are equalities
        np.array([0.0], dtype="<f8").tofile(f)
        row_ptr.astype("<i4").tofile(f)
        c.astype("<i4").tofile(f)
        v.astype("<f8").tofile(f)
        b.astype("<f8").tofile(f)
        cc.astype("<f8").tofile(f)
    print("wrote", out)

if __name__ == "__main__":
    main()
