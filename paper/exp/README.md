# Experiments added in revision 2

- `lpbin.py`: read/write the solver's `.bin` format; make row/column-permuted copies (`python lpbin.py in.bin <seed> out.bin`) or fp32-rounded copies (`round`).
- `scaled.py`: write the Ruiz-scaled LP (10 passes) exactly or with the matrix pre-rounded to fp32 (`exact` / `round`).
- `perm/run1.sh` + `perm/jobs.txt`: the 240 permutation runs (4 instances x 20 seeds x 3 modes, tol 1e-8, cap 300k, CPU).
- `summarize_perm.py` -> `perm_summary.csv`: counts and residual statistics (Table 3 of the paper).
- `raw_results.tar.gz`: all JSON results and residual traces for the permutation runs (`perm/`) and the controlled floor test (`scaledrun/`, `rounded/`).
  The permuted and scaled `.bin` files are not included; regenerate them with the scripts above.

Controlled floor test: for each instance, `python scaled.py ../../data/<inst>.bin exact S.bin` and `... round R.bin`,
then run `gpu-pdhg <file> --precision fp64|mixed --tol 1e-13 --max-iter 300000 --no-scale`.

# Added in revision 3
- `predict.py`: predicts the accuracy limits. Solves each LP with HiGHS, grades the exact solution with a copy of the solver's fp64 grader,
  then (a) rounds the scaled solution to fp32 (fp32 storage limit) and (b) solves the LP with the fp32-rounded scaled matrix and grades its
  solution against the original LP (mixed-precision prediction). Output: `predict_results.json`; interior-point variants: `predict_ipm.py` -> `predict_ipm.json`.
