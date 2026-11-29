# pdhg-precision

A C++17/CUDA linear programming (LP) solver that I use to measure how precision changes the accuracy and speed of restarted PDHG (primal-dual hybrid gradient).

**Paper:** [Accuracy Limits of fp32 and Mixed Precision in Restarted PDHG for Linear Programming](paper/main.pdf). The paper is the current, full study. The arXiv link will follow.

## Key results

I measured these results on an NVIDIA GeForce RTX 3050 Laptop GPU and an AMD Ryzen 7 7435HS. The CPU solver is single-threaded. Each tolerance applies to the worst relative KKT residual. KKT residuals measure how far a point is from the Karush–Kuhn–Tucker optimality conditions.

| Topic | Result |
|---|---|
| fp32 accuracy | I repeated each run over 20 row and column permutations on the 4 small instances where fp64 reaches 1e-8 [[1]](#ref1). **fp32 reached 1e-6 in only 8 and 15 of 20 runs on two instances.** Its best residual there was 10–150× above the residual of the exact solution rounded to fp32, so the failures come from the iteration, not from fp32 storage. At 1e-8, fp32 storage alone puts the exact solution near 2e-8 on three instances, so fp32 is not expected to reach 1e-8 there, and it never did. |
| Speed on *rail4284* | On [*rail4284*](https://sparse.tamu.edu/Mittelmann/rail4284) (11.3 M nonzeros), the GPU was 7.9× faster than one CPU core in fp32 and 6.7× faster in fp64. On the GPU, fp32 was 1.55× faster than fp64. |
| Small instances | On every Netlib instance (≤ 10,400 nonzeros), the GPU was slower than the CPU. |
| Mixed precision | Mixed precision (fp32 matrix, fp64 vectors) reached 1e-8 in every run, but it levels off at 3e-9 to 9e-9. Grading the exact solution of the fp32-rounded LP predicts this level to three digits on two instances. On the two instances with many optimal dual solutions, it overestimates the level 2.5–7×. On this GPU, mixed precision is not faster than fp64. |
| Validation | Converted instances give the same [HiGHS](https://highs.dev/) optimum as the original instances [[2]](#ref2). Converged fp64 runs matched the HiGHS objective to about 1e-6 at tolerance 1e-6. CPU and GPU gave identical iteration counts on 87 of 90 small-instance runs. The 3 differences are all fp32. |

Table 1. Key results.

The [paper](paper/main.pdf) gives the full study, with the method, figures and limitations. [REPORT.md](REPORT.md) is the original project report, and the paper supersedes it.

## Scope

This is a simple PDHG solver. It has no presolve, adaptive step sizes or primal-weight updates. It is far less capable than PDLP, cuPDLP, cuPDLPx or [cuOpt](https://github.com/NVIDIA/cuopt) [[3]](#ref3), [[4]](#ref4), [[5]](#ref5), [[6]](#ref6), [[7]](#ref7). Nothing here is a new method. Five of the ten Netlib instances did not reach 1e-6 in any precision mode. *rail4284* did not reach 1e-4 in 200,000 iterations.

## Build and run

The build needs CMake ≥ 3.18 and a C++17 compiler. The GPU build also needs the CUDA toolkit. I tested it with CUDA 13.3 and MSVC 19.51 on Windows. The code targets sm_86.

```
cmake -S . -B build -DGPU_PDHG_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build
build/test_core
build/gpu-pdhg      data/standata.bin --precision fp64 --tol 1e-6
build/gpu-pdhg-cuda data/standata.bin --precision fp32 --tol 1e-6
```

For a CPU-only build, remove `-DGPU_PDHG_CUDA=ON`. On Windows, run the commands from an x64 Native Tools prompt. If CMake uses the MSYS2 `ld.exe`, add these flags to the configure command:

```
-DCMAKE_CXX_COMPILER=cl -DCMAKE_LINKER=link -DCMAKE_RC_COMPILER=rc
```

### Options

| Option | Effect |
|---|---|
| `--precision fp64\|fp32\|mixed` | Sets the precision mode. |
| `--tol` | Sets the tolerance on the worst relative KKT residual. |
| `--max-iter` | Sets the maximum number of iterations. |
| `--check-every` | Sets the number of iterations between convergence checks. |
| `--beta` | Sets *β* for the sufficient-decay restart condition. |
| `--beta-necessary` | Sets *β* for the necessary-decay restart condition. |
| `--artificial` | Sets the factor for the artificial restart. |
| `--no-restart` | Turns off restarts. |
| `--no-scale` | Turns off Ruiz scaling (iterative equilibration of the rows and columns). |
| `--json` | Prints the result as one line of JSON. |

Table 2. Command-line options.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Converged |
| 1 | Iteration limit |
| 2 | Input error |
| 3 | CUDA error |

Table 3. Exit codes.

## Reproduce the results

1. Configure `build/` as shown in [Build and run](#build-and-run). Then run [`run_all.bat`](run_all.bat):

   ```
   run_all.bat
   ```

   The script rebuilds the code, runs the tests and writes [`bench/win_gpu_results.csv`](bench/win_gpu_results.csv) and [`bench/win_cpu_results.csv`](bench/win_cpu_results.csv). These files hold 10 instances × 3 precision modes × 3 tolerances.

2. Download `rail4284.tar.gz` from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/) (Mittelmann group) [[8]](#ref8). Then convert it:

   ```
   python tools/convert_suitesparse.py rail4284.tar.gz data/rail4284.bin
   ```

   The file is not in the repository because of its size. The exact commands are in [`bench/logs/`](bench/logs).

3. Regenerate the figures and [`report/tables.md`](report/tables.md):

   ```
   python tools/plot.py --cpu bench/win_cpu_results.csv --gpu bench/win_gpu_results.csv --rail "bench/logs/11_rail_long_gpu_*.txt" "bench/logs/12_rail_cpu_*.txt"
   ```

4. Use [`tools/convert_mps.py`](tools/convert_mps.py) to convert MPS files and [`tools/validate_vs_highs.py`](tools/validate_vs_highs.py) to check them against HiGHS. The check needs [`highspy`](https://pypi.org/project/highspy/). The results are in [`bench/validation_highs_fp64_tol1e-6.csv`](bench/validation_highs_fp64_tol1e-6.csv). The Netlib MPS files come from the `check/instances` folder of the HiGHS repository.

5. Reproduce the paper's permutation runs and accuracy predictions with the scripts in [`paper/exp/`](paper/exp). [`paper/exp/README.md`](paper/exp/README.md) gives the commands. The prediction script needs [`highspy`](https://pypi.org/project/highspy/).

[`bench/vm_cpu_results.csv`](bench/vm_cpu_results.csv) holds the same CPU benchmark on Linux/GCC, with identical results. [`bench/vm_cpu_results_v1_old_restart.csv`](bench/vm_cpu_results_v1_old_restart.csv) holds an earlier run with a weaker restart rule. I keep it because REPORT.md explains why the rule changed.

## Repository layout

| Path | Content |
|---|---|
| [`src/cpu/pdhg.hpp`](src/cpu/pdhg.hpp) | The solver. It is templated on the matrix type and the vector type, so one code path gives fp64, fp32 and mixed. |
| [`src/cpu/main.cpp`](src/cpu/main.cpp) | The CPU program, `gpu-pdhg`. |
| [`src/gpu/main_cuda.cu`](src/gpu/main_cuda.cu) | The same loop on the GPU, `gpu-pdhg-cuda`. |
| [`src/common/`](src/common) | Shared code for CSR (compressed sparse row) storage, the LP data and scaling. |
| [`tests/test_core.cpp`](tests/test_core.cpp) | Tests of SpMV (sparse matrix-vector product) against a hand-worked example, and the adjoint test ⟨Ax, y⟩ = ⟨x, Aᵀy⟩. Tests of Ruiz scaling, the norm estimate and a small LP end to end. |
| [`tools/`](tools) | Instance converters, the benchmark runner, the HiGHS check and the plot script. |
| [`bench/`](bench) | Benchmark results (CSV) and run logs (`bench/logs/`). |
| [`paper/`](paper) | The paper (`main.tex`, `main.pdf`), its figures and figure scripts. |
| [`paper/exp/`](paper/exp) | Scripts and raw results for the permutation runs and the accuracy predictions. |
| [`report/`](report) | Figures and `report/tables.md` for the original report. |
| `REPORT.md` | The original project report, superseded by the paper. |

Table 4. Repository layout.

## Notes

I chose the research question and the scope of this study. I built the early prototypes: a NumPy toy PDHG, and a C++ SpMV, transpose and adjoint test. These prototypes are not in this repository. I ran every benchmark on my own laptop and checked the results against HiGHS. I used AI coding assistants (Anthropic's Claude) to help write and review the C++/CUDA code and the documentation.

## References

<a id="ref1"></a>[1] "Netlib LP test problems," *Netlib*. <https://www.netlib.org/lp/>

<a id="ref2"></a>[2] Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method," *Mathematical Programming Computation 2018*. DOI: 10.1007/s12532-017-0130-5. <https://doi.org/10.1007/s12532-017-0130-5>. Software: <https://highs.dev/>

<a id="ref3"></a>[3] D. Applegate, M. Díaz, O. Hinder, et al., "Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient," *NeurIPS 2021*. arXiv:2106.04756. <https://arxiv.org/abs/2106.04756>

<a id="ref4"></a>[4] D. Applegate, M. Díaz, O. Hinder, et al., "PDLP: A Practical First-Order Method for Large-Scale Linear Programming," *arXiv preprint 2025*. arXiv:2501.07018. <https://arxiv.org/abs/2501.07018>

<a id="ref5"></a>[5] H. Lu and J. Yang, "cuPDLP.jl: A GPU Implementation of Restarted Primal-Dual Hybrid Gradient for Linear Programming in Julia," *arXiv preprint 2023*. arXiv:2311.12180. <https://arxiv.org/abs/2311.12180>

<a id="ref6"></a>[6] H. Lu, Z. Peng, and J. Yang, "cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear Programming," *arXiv preprint 2025*. arXiv:2507.14051. <https://arxiv.org/abs/2507.14051>

<a id="ref7"></a>[7] NVIDIA, "cuOpt: GPU accelerated decision optimization," *GitHub repository*. <https://github.com/NVIDIA/cuopt>

<a id="ref8"></a>[8] T. A. Davis and Y. Hu, "The University of Florida sparse matrix collection," *ACM Transactions on Mathematical Software 2011*. DOI: 10.1145/2049662.2049663. <https://doi.org/10.1145/2049662.2049663>. Matrix page: <https://sparse.tamu.edu/Mittelmann/rail4284>
