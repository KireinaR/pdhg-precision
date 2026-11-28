#!/usr/bin/env python3
"""Run instances x precisions x tolerances; write one CSV row per run."""
import argparse, csv, json, subprocess, sys, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--precisions", nargs="+", default=["fp64", "fp32", "mixed"])
    ap.add_argument("--tols", nargs="+", type=float, default=[1e-4, 1e-6, 1e-8])
    ap.add_argument("--max-iter", type=int, default=300000)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", default="bench/results.csv")
    a = ap.parse_args()
    rows = []
    for name in a.names:
        path = os.path.join(a.data, name + ".bin")
        for prec in a.precisions:
            for tol in a.tols:
                cmd = [a.exe, path, "--precision", prec, "--tol", str(tol),
                       "--max-iter", str(a.max_iter), "--json"]
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
                    line = [l for l in p.stdout.splitlines() if l.startswith("{")][-1]
                    r = json.loads(line)
                except Exception as e:
                    r = {"instance": name, "precision": prec, "tol": tol, "converged": False, "error": str(e)}
                r["instance"] = name
                rows.append(r)
                print(f"{name:10s} {prec:6s} tol={tol:g} conv={r.get('converged')} iters={r.get('iters')} "
                      f"worst={max(r.get('pres',0),r.get('dres',0),r.get('gap',0)):.2e}", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    sys.exit(main())
