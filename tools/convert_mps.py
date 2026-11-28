#!/usr/bin/env python3
"""Convert an MPS/LP file into the binary form the solver reads.

Target form (see src/common/lp.hpp):
    min c^T x + const   s.t.  A x = b (first m_eq rows),  A x >= b (rest),  x >= 0

Transformations, all exact:
  * finite lower bound l   : x = l + x'            (x' >= 0)
  * finite upper bound u   : adds the row  -x' >= -(u - l)
  * only an upper bound    : x = u - x'            (x' >= 0)
  * free variable          : x = x+ - x-
  * row  lo <= a x <= hi   : equality if lo == hi, otherwise one or two >= rows
"""
import argparse
import pathlib
import struct
import sys

import numpy as np
import scipy.sparse as sp
import highspy

INF = 1e20
MAGIC = 0x50444831


def read_model(path):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.readModel(str(path))
    return h, h.getLp()


def to_standard_form(lp):
    m, n0 = lp.num_row_, lp.num_col_
    am = lp.a_matrix_
    start, index, value = np.array(am.start_), np.array(am.index_), np.array(am.value_)
    if am.format_ == highspy.MatrixFormat.kColwise:
        A = sp.csc_matrix((value, index, start), shape=(m, n0))
    else:
        A = sp.csr_matrix((value, index, start), shape=(m, n0)).tocsc()
    if lp.sense_ != highspy.ObjSense.kMinimize:
        raise ValueError("maximisation problems are not supported")
    c = np.array(lp.col_cost_, dtype=float)
    lo = np.array(lp.col_lower_, dtype=float)
    hi = np.array(lp.col_upper_, dtype=float)
    rlo = np.array(lp.row_lower_, dtype=float)
    rhi = np.array(lp.row_upper_, dtype=float)

    # ---- columns: x = T x' + shift ----
    ri, ci, data, ub_cols, ub_vals = [], [], [], [], []
    shift = np.zeros(n0)
    nc = 0
    for j in range(n0):
        if lo[j] > -INF:
            ri.append(j); ci.append(nc); data.append(1.0); shift[j] = lo[j]
            if hi[j] < INF:
                ub_cols.append(nc); ub_vals.append(hi[j] - lo[j])
            nc += 1
        elif hi[j] < INF:
            ri.append(j); ci.append(nc); data.append(-1.0); shift[j] = hi[j]
            nc += 1
        else:
            ri += [j, j]; ci += [nc, nc + 1]; data += [1.0, -1.0]
            nc += 2
    T = sp.csc_matrix((data, (ri, ci)), shape=(n0, nc))
    A2 = (A @ T).tocsr()
    c2 = T.T @ c
    const = float(lp.offset_) + float(c @ shift)
    As = A @ shift
    with np.errstate(invalid="ignore"):
        rl = rlo - As
        rh = rhi - As

    # ---- rows ----
    eq = (rlo > -INF) & (rhi < INF) & (rlo == rhi)
    lower = (rlo > -INF) & ~eq
    upper = (rhi < INF) & ~eq
    blocks = [A2[eq], A2[lower], -A2[upper]]
    rhs = [rl[eq], rl[lower], -rh[upper]]
    if ub_cols:
        k = len(ub_cols)
        blocks.append(sp.csr_matrix((-np.ones(k), (np.arange(k), ub_cols)), shape=(k, nc)))
        rhs.append(-np.array(ub_vals))
    Af = sp.vstack(blocks, format="csr")
    b = np.concatenate(rhs)
    Af.eliminate_zeros()
    Af.sort_indices()
    return Af, b, c2, int(eq.sum()), const


def write_bin(path, A, b, c, m_eq, const):
    m, n = A.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", MAGIC, m, n, m_eq, A.nnz))
        f.write(struct.pack("<d", const))
        f.write(A.indptr.astype(np.int32).tobytes())
        f.write(A.indices.astype(np.int32).tobytes())
        f.write(A.data.astype(np.float64).tobytes())
        f.write(b.astype(np.float64).tobytes())
        f.write(c.astype(np.float64).tobytes())


def read_bin(path):
    with open(path, "rb") as f:
        magic, m, n, m_eq, nnz = struct.unpack("<5i", f.read(20))
        assert magic == MAGIC
        const, = struct.unpack("<d", f.read(8))
        indptr = np.frombuffer(f.read(4 * (m + 1)), dtype=np.int32)
        indices = np.frombuffer(f.read(4 * nnz), dtype=np.int32)
        data = np.frombuffer(f.read(8 * nnz), dtype=np.float64)
        b = np.frombuffer(f.read(8 * m), dtype=np.float64)
        c = np.frombuffer(f.read(8 * n), dtype=np.float64)
    return sp.csr_matrix((data, indices, indptr), shape=(m, n)), b, c, m_eq, const


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mps", nargs="+")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in args.mps:
        p = pathlib.Path(p)
        name = p.name.split(".")[0]
        try:
            h, lp = read_model(p)
            if any(int(t) != 0 for t in lp.integrality_):
                print(f"{name}: skipped (has integer variables)")
                continue
            A, b, c, m_eq, const = to_standard_form(lp)
        except Exception as e:  # report, keep going
            print(f"{name}: skipped ({e})")
            continue
        write_bin(out / f"{name}.bin", A, b, c, m_eq, const)
        print(f"{name}: original {lp.num_row_}x{lp.num_col_} -> {A.shape[0]}x{A.shape[1]}, "
              f"nnz {A.nnz}, equality rows {m_eq}")


if __name__ == "__main__":
    sys.exit(main())
