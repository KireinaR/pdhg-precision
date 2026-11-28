#!/usr/bin/env python3
"""Validate the converter and the solver against HiGHS.

For every instance:
  1. solve the ORIGINAL model with HiGHS                      -> reference objective
  2. solve the CONVERTED LP (the file the solver reads) with HiGHS
     -> must match (1): this isolates converter bugs from solver bugs
  3. run gpu-pdhg and compare its objective with (1)
"""
import argparse
import csv
import json
import pathlib
import subprocess
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from convert_mps import read_bin, read_model  # noqa: E402


def highs_original(path):
    h, _ = read_model(path)
    h.run()
    info = h.getInfo()
    return info.objective_function_value, str(h.getModelStatus())


def highs_converted(binpath):
    A, b, c, m_eq, const = read_bin(binpath)
    kw = dict(c=c, A_ub=-A[m_eq:], b_ub=-b[m_eq:], bounds=(0, None), method="highs")
    if m_eq > 0:
        kw.update(A_eq=A[:m_eq], b_eq=b[:m_eq])
    if A.shape[0] == m_eq:
        kw.pop("A_ub"), kw.pop("b_ub")
    res = linprog(**kw)
    return (res.fun + const) if res.status == 0 else float("nan")


def run_solver(exe, binpath, precision, tol, max_iter, timeout, extra=()):
    cmd = [str(exe), str(binpath), "--precision", precision, "--tol", str(tol),
           "--max-iter", str(max_iter), "--json", *extra]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build/gpu-pdhg")
    ap.add_argument("--mps-dir", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--max-iter", type=int, default=200000)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", default="bench/validation.csv")
    args = ap.parse_args()

    rows = []
    print(f"{'instance':10s} {'HiGHS obj':>16s} {'conv-diff':>10s} {'pdhg obj':>16s} {'rel-diff':>10s} "
          f"{'conv':>5s} {'iters':>8s} {'sec':>7s}")
    for name in args.names:
        mps = next(pathlib.Path(args.mps_dir).glob(name + ".*"))
        binp = pathlib.Path(args.data) / f"{name}.bin"
        ref, status = highs_original(mps)
        if "kOptimal" not in status:
            print(f"{name:10s} skipped: HiGHS status is {status.split('.')[-1]}")
            rows.append(dict(instance=name, highs_status=status, status="skipped"))
            continue
        conv = highs_converted(binp)
        cdiff = abs(conv - ref) / (1 + abs(ref))
        r = run_solver(args.exe, binp, "fp64", args.tol, args.max_iter, args.timeout)
        if r is None:
            print(f"{name:10s} {ref:16.8g} {cdiff:10.1e}  solver failed or timed out")
            rows.append(dict(instance=name, highs_obj=ref, converter_diff=cdiff, status="failed"))
            continue
        d = abs(r["obj"] - ref) / (1 + abs(ref))
        t = r["iter_seconds"] + r["check_seconds"]
        print(f"{name:10s} {ref:16.8g} {cdiff:10.1e} {r['obj']:16.8g} {d:10.1e} "
              f"{str(r['converged']):>5s} {r['iters']:8d} {t:7.2f}")
        rows.append(dict(instance=name, highs_obj=ref, highs_status=status, converter_diff=cdiff,
                         pdhg_obj=r["obj"], rel_obj_diff=d, converged=r["converged"],
                         iters=r["iters"], restarts=r["restarts"], seconds=t, tol=args.tol,
                         pres=r["pres"], dres=r["dres"], gap=r["gap"]))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
