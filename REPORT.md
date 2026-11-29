# Precision and storage trade-offs in GPU-accelerated restarted PDHG for linear programming

Ujaan Mukherjee — B.Tech CSE, IEM Kolkata.

> **Note.** This is the original project report. The [paper](paper/main.pdf) supersedes it. The paper repeats the accuracy runs over 20 permutations, predicts the accuracy limits of fp32 and mixed precision, and corrects some claims in this report. The main correction: mixed precision also levels off, at 3e-9 to 9e-9, just below the 1e-8 target.

## 1. Abstract

I measured how fp32, fp64 and mixed precision change the accuracy and speed of restarted PDHG on one consumer laptop. I ran a simple solver on ten [Netlib](https://www.netlib.org/lp/) instances and on [*rail4284*](https://sparse.tamu.edu/Mittelmann/rail4284), and I graded every run in fp64 on the original data. At a tolerance of 1e-8, fp32 stalled on three of four instances, but mixed precision reached 1e-8 on all four. On *rail4284*, the GPU was 7.9× faster than one CPU core in fp32 and 6.7× faster in fp64. Mixed precision gave no speed benefit on this GPU, because its vector traffic and arithmetic stay in double. The main limitation is scope: one GPU, one CPU core and one large instance, which did not reach 1e-4 in 200,000 iterations.

## 2. Introduction

First-order LP solvers such as PDLP, cuPDLP, cuPDLPx and NVIDIA [cuOpt](https://github.com/NVIDIA/cuopt)'s PDLP run the **primal-dual hybrid gradient (PDHG)** method on GPUs [[1]](#ref1), [[2]](#ref2), [[3]](#ref3), [[4]](#ref4), [[5]](#ref5), [[6]](#ref6). Each PDHG iteration is two SpMVs (sparse matrix-vector products) and a few vector updates. Memory traffic limits the speed of each iteration, so lower precision is tempting. I chose two narrow questions and studied them on one consumer laptop:

1. Accuracy: the tolerance that restarted PDHG reaches with iterates stored and updated in fp32. I compare it with fp64 and a mixed mode (fp32 matrix, fp64 vectors and arithmetic).
2. Speed: the cost of each precision mode per iteration on a GPU and on a CPU, and the instance size from which the GPU helps.

This is a measurement study of a deliberately simple solver. It makes no claim of a new method. It is far less capable than the production solvers named above.

## 3. Method

### 3.1 LP form

The solver uses this form:

min cᵀx subject to Ax = b (first *m*<sub>eq</sub> rows), Ax ≥ b (other rows), x ≥ 0.

[`tools/convert_mps.py`](tools/convert_mps.py) converts MPS files to this form. It shifts bounds, writes upper bounds as rows and splits free variables. Section 4.3 shows that the conversion does not change the instance.

### 3.2 Algorithm

[`src/cpu/pdhg.hpp`](src/cpu/pdhg.hpp) contains the solver, and [`src/gpu/main_cuda.cu`](src/gpu/main_cuda.cu) repeats the same loop on the GPU. The solver is templated on the matrix type and the vector type, so one code path gives fp64, fp32 and mixed. Each iteration computes:

x⁺ = max(0, x − τ(c − Aᵀy)), x̄ = 2x⁺ − x, y⁺ = proj(y + σ(b − Ax̄))

The step sizes *τ* and *σ* satisfy τσ‖A‖² ≈ 0.78 (0.81 with a 2% safety margin on the norm estimate). The primal weight is fixed at *ω* = ‖c‖/‖b‖. Before the iterations start, the solver applies 10 passes of **Ruiz scaling** (iterative equilibration of the rows and columns) [[7]](#ref7). It then estimates ‖A‖ by power iteration.

Restarts use the three conditions of cuPDLP.jl, which adapts the PDLP restart scheme to a KKT score [[3]](#ref3), [[1]](#ref1), [[8]](#ref8). KKT residuals measure how far a point is from the Karush–Kuhn–Tucker optimality conditions. The conditions are sufficient decay (*β* = 0.2), necessary decay with no progress (*β* = 0.8) and an artificial restart (0.36). A restart goes to the better of the current iterate and the running average.

Compared with PDLP, the solver does not have presolve, adaptive step sizes, primal-weight updates, feasibility polishing or infeasibility detection.

### 3.3 Precision modes

| Mode | Matrix values | Vectors and arithmetic | Running averages |
|---|---|---|---|
| `fp64` | double | double | double |
| `fp32` | float | float (iterates, step sizes and sums) | double |
| `mixed` | float | double (vectors and accumulation) | double |

Table 1. Precision modes.

In every precision mode, the scaling and the norm estimate are also computed in double.

### 3.4 Grading in fp64

Every convergence check copies the point back to the host and unscales it. It then computes the three relative KKT residuals (primal, dual and gap) **in fp64 on the original, unscaled data**. A low-precision run therefore cannot grade itself. The worst relative KKT residual is the largest of the three. A run converges when all three residuals are below the tolerance.

### 3.5 GPU implementation

The GPU code stores the matrix and an explicit transpose in CSR (compressed sparse row) format. It therefore needs no atomics, and the results are repeatable. A custom SpMV kernel uses 2^k threads per row, with *k* chosen from the average row length. With this kernel, the matrix and the vectors can have different types, which cuSPARSE does not allow here. One fused kernel per side does the vector updates and the running averages. Figure 1 shows one iteration and the check branch.

```mermaid
flowchart TD
    A["SpMV: Aᵀy"] --> B["Primal update: x⁺ and x̄"]
    B --> C["SpMV: Ax̄"]
    C --> D["Dual update: y⁺"]
    D --> E["Update running averages"]
    E --> F{"Check due?<br/>(every N iterations)"}
    F -- no --> A
    F -- yes --> G["Copy to host, unscale,<br/>fp64 KKT check"]
    G --> H{"Converged?"}
    H -- yes --> I["Stop"]
    H -- no --> J{"Restart condition met?"}
    J -- no --> A
    J -- yes --> K["Restart to the better of<br/>current iterate or average"]
    K --> A
```

Figure 1. One iteration of the solver, with the check and restart branch every *N* iterations (`--check-every`).

### 3.6 Instances

I used ten Netlib instances (29 to 10,400 nonzeros) that [HiGHS](https://highs.dev/) solves to optimality [[9]](#ref9), [[10]](#ref10). I also used *rail4284* (11.3 M nonzeros, from the [SuiteSparse](https://sparse.tamu.edu/) Mittelmann set) [[11]](#ref11). I excluded seven Netlib candidates because HiGHS reports them infeasible or unbounded. This solver has no infeasibility detection.

### 3.7 Hardware

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, Ampere sm_86) |
| CPU | AMD Ryzen 7 7435HS |
| CPU solver | **Single-threaded** |
| Windows toolchain | CUDA 13.3, MSVC 19.51 |
| Linux toolchain | GCC (CPU benchmark only) |

Table 2. Hardware and toolchains.

The CPU solver uses one thread. CPU/GPU ratios therefore compare against one core, not against a tuned multicore code. Other applications were open during the GPU runs.

## 4. Results

### 4.1 Accuracy: fp32 stalls, mixed reaches 1e-8

![Worst relative KKT residual per instance and precision mode on the GPU](report/fig_accuracy_floor.png)

Figure 2. Worst relative KKT residual on the GPU, with tolerance 1e-8 and at most 300,000 iterations. The dashed line is the target.

I gave each run a tolerance of 1e-8 and at most 300,000 iterations. Four instances reach (or nearly reach) 1e-8 in fp64: *sctest*, *israel*, *standata* and *standmps*. On these four instances:

- Mixed precision reached 1e-8 on all four, in a similar number of iterations to fp64.
- fp32 stalled on three on the GPU: at 9e-8 (sctest), 3e-5 (standata) and 5e-5 (standmps). On the CPU, the values were 1.2e-7, 2.4e-5 and 4.9e-5. On standata, fp32 failed even at 1e-6.
- **The israel result depends on summation order.** fp32 reached 1e-8 on the GPU in 73,920 iterations but stalled near 9e-7 on the CPU. The arithmetic is the same, and only the order of additions differs. fp32 is therefore not reliable on israel either.
- On *shell* at 1e-8, the result was similar: fp64 and mixed ended at 1.3e-8, and fp32 ended at 4e-7.

| Instance | Nonzeros | fp64 1e-06 | mixed 1e-06 | fp32 1e-06 | fp64 1e-08 | mixed 1e-08 | fp32 1e-08 |
|---|---|---|---|---|---|---|---|
| sctest | 29 | 384 | 384 | 384 | 448 | 512 | x 9e-08 |
| israel | 2269 | 56320 | 56320 | 56128 | 60992 | 61184 | 73920 |
| standata | 3151 | 24576 | 24576 | x 3e-05 | 30784 | 30784 | x 3e-05 |
| standmps | 3799 | 104384 | 104384 | 128576 | 117184 | 116736 | x 5e-05 |
| shell | 3923 | 294208 | 294208 | 293248 | x 1e-08 | x 1e-08 | x 4e-07 |

Table 3. GPU iterations to tolerance, from [`report/tables.md`](report/tables.md). An "x" means not converged in 300,000 iterations, followed by the worst relative KKT residual.

At tolerance 1e-4, the three precision modes behaved almost identically. All three took the same number of iterations on 7 of the 9 instances that converge. Precision only matters when the tolerance is tighter than about 1e-6.

Five instances (*bandm*, *etamacro*, *25fv47*, *scrs8* and *stair*) did not reach 1e-6 in any precision mode. This is a limitation of this simple PDHG, not of the precision. It agrees with the known difficulty of first-order methods at high accuracy.

### 4.2 Speed per iteration

![Time per iteration against the number of nonzeros](report/fig_time_per_iter.png)

Figure 3. Time per iteration against the number of nonzeros in *A*, for CPU fp64 (one thread), GPU fp64 and GPU fp32. Both axes are logarithmic.

On every Netlib instance, the GPU took a flat ~0.04 ms per iteration, regardless of size. This time is kernel-launch and synchronisation overhead. The single-thread CPU took 0.0001 to 0.016 ms. On these instances, the GPU was 2.5× (25fv47) to more than 100× (sctest) slower.

Table 4 shows *rail4284* (*m* = 4,284, *n* = 1,096,894, 11.3 M nonzeros) at tolerance 1e-4.

| Device | Precision mode | Iterations | ms per iteration | Worst relative KKT residual at end |
|---|---|---|---|---|
| GPU | fp32 | 200,000 | 3.00 | 3.6e-3 (not converged) |
| GPU | mixed | 200,000 | 4.65 | 3.6e-3 (not converged) |
| GPU | fp64 | 200,000 | 4.66 | 3.6e-3 (not converged) |
| CPU, 1 thread | fp32 | 640 (timing only) | 23.66 | — |
| CPU, 1 thread | fp64 | 640 (timing only) | 31.28 | — |

Table 4. *rail4284* at tolerance 1e-4.

All three GPU precision modes followed the same path, with 18 restarts and the same final residual. At this loose tolerance, precision does not change the iterates. The CPU runs are short and only measure speed. 200,000 CPU iterations would take about 1.3 hours (fp32) to 1.7 hours (fp64).

On the same laptop, with the same algorithm and precision, **the GPU was 7.9× faster than one CPU core in fp32** (23.66 vs 3.00 ms). It was 6.7× faster in fp64 (31.28 vs 4.66 ms). On the GPU, fp32 was 1.55× faster than fp64.

**Mixed precision gave no speed benefit on this GPU.** Mixed cost the same per iteration as fp64. Float matrix values cut the matrix storage by a third, from 275 MB to 185 MB. The 32-bit column indices do not shrink, and the vector traffic and arithmetic stay in double.

On *rail4284*, every matrix value is exactly representable in float (cast error 0). Mixed is therefore numerically identical to fp64 there, which is why their results match. On consumer Ampere GPUs, double-precision arithmetic runs at a small fraction of the float rate. This is an assumption from NVIDIA's published ratio, and I did not measure it. The mixed-precision result may therefore not carry over to data-centre GPUs with full-rate fp64.

### 4.3 Validation

For every instance, HiGHS gives the same optimal objective on the original and the converted instance (differences ≤ 4e-15). The conversion therefore does not change the instance.

On the CPU, converged fp64 runs matched the HiGHS optimal objective to about 1e-6 relative at tolerance 1e-6 (Table 5). At tolerance 1e-4, the objective can still differ from HiGHS by up to 4e-3 (scrs8). The reason is that 1e-4 is a loose target for the worst relative KKT residual.

| Instance | Relative objective difference from HiGHS |
|---|---|
| sctest | 3e-8 |
| standmps | 3e-7 |
| standata | 7e-7 |
| israel | 7e-7 |
| shell | 1.0e-6 |

Table 5. CPU fp64 runs at tolerance 1e-6, from [`bench/validation_highs_fp64_tol1e-6.csv`](bench/validation_highs_fp64_tol1e-6.csv).

On all 90 small-instance runs, the CPU build gave identical iteration counts on Linux/GCC and Windows/MSVC. The CPU and the GPU agreed on 87 of 90 runs. The three differences are all fp32, where the summation order differs.

## 5. Setbacks

- The Netlib instances are too small for the GPU to help. I have no instances between 10⁴ and 10⁷ nonzeros, so I did not measure the size at which the GPU starts to win.
- The first restart rule restarted only when the score of the average fell below 0.5 of the score at the last restart. A review of the results showed that its restart count froze on some instances. Several fp32 failures were therefore restart artifacts. [`bench/vm_cpu_results_v1_old_restart.csv`](bench/vm_cpu_results_v1_old_restart.csv) keeps the old results. All results in this report use the PDLP-style rule.
- The first GPU timing billed queued kernels to the checks and gave impossible numbers. A device synchronisation fixed this.
- *rail4284* did not reach 1e-4 in 200,000 iterations.

## 6. Limitations

- I used one GPU, one CPU core and one large instance. The *rail4284* result is a single data point.
- The Netlib instances are tiny. They test accuracy, not GPU speed.
- Five of the ten Netlib instances do not reach 1e-6 in any precision mode with this solver.
- *rail4284* does not reach 1e-4 within 200,000 iterations.
- Convergence checks run on the host in fp64. On *rail4284*, they add about 7% to the iteration time (41.5 s against 600 s for fp32).
- The fp32 GPU loop measured 1.75 ms per iteration in a 6,400-iteration run before the restart and averaging changes ([`bench/logs/04_rail_gpu_fp32.txt`](bench/logs/04_rail_gpu_fp32.txt)), and 3.0 ms after. A likely cause is the per-iteration double division in the running average, on a GPU with slow fp64. I did not isolate this with a separate test.
- I took the timings with other applications open, with no repeated runs or error bars.
- Parts of the implementation were written with AI coding assistance (see [README](README.md)).

## 7. Future work

- Move the fp64 KKT check onto the GPU.
- Accumulate the running average as a double sum, with no per-iteration division.
- Add adaptive step sizes and primal-weight updates.
- Try fp32 iterations with periodic fp64 refinement to remove the accuracy floor.
- Run the study on a GPU with full-rate fp64.

## 8. References

<a id="ref1"></a>[1] D. Applegate, M. Díaz, O. Hinder, et al., "Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient," *NeurIPS 2021*. arXiv:2106.04756. <https://arxiv.org/abs/2106.04756>

<a id="ref2"></a>[2] D. Applegate, M. Díaz, O. Hinder, et al., "PDLP: A Practical First-Order Method for Large-Scale Linear Programming," *arXiv preprint 2025*. arXiv:2501.07018. <https://arxiv.org/abs/2501.07018>

<a id="ref3"></a>[3] H. Lu and J. Yang, "cuPDLP.jl: A GPU Implementation of Restarted Primal-Dual Hybrid Gradient for Linear Programming in Julia," *arXiv preprint 2023*. arXiv:2311.12180. <https://arxiv.org/abs/2311.12180>

<a id="ref4"></a>[4] H. Lu, Z. Peng, and J. Yang, "cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear Programming," *arXiv preprint 2025*. arXiv:2507.14051. <https://arxiv.org/abs/2507.14051>

<a id="ref5"></a>[5] NVIDIA, "cuOpt: GPU accelerated decision optimization," *GitHub repository*. <https://github.com/NVIDIA/cuopt>

<a id="ref6"></a>[6] A. Chambolle and T. Pock, "A first-order primal-dual algorithm for convex problems with applications to imaging," *Journal of Mathematical Imaging and Vision 2011*. DOI: 10.1007/s10851-010-0251-1. <https://doi.org/10.1007/s10851-010-0251-1>

<a id="ref7"></a>[7] D. Ruiz, "A scaling algorithm to equilibrate both rows and columns norms in matrices," *RAL Technical Reports RAL-TR-2001-034, 2001*. <https://epubs.stfc.ac.uk/work/29557>

<a id="ref8"></a>[8] D. Applegate, O. Hinder, H. Lu, and M. Lubin, "Faster first-order primal-dual methods for linear programming using restarts and sharpness," *Mathematical Programming 2023*. arXiv:2105.12715. <https://arxiv.org/abs/2105.12715>

<a id="ref9"></a>[9] "Netlib LP test problems," *Netlib*. <https://www.netlib.org/lp/>

<a id="ref10"></a>[10] Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method," *Mathematical Programming Computation 2018*. DOI: 10.1007/s12532-017-0130-5. <https://doi.org/10.1007/s12532-017-0130-5>. Software: <https://highs.dev/>

<a id="ref11"></a>[11] T. A. Davis and Y. Hu, "The University of Florida sparse matrix collection," *ACM Transactions on Mathematical Software 2011*. DOI: 10.1145/2049662.2049663. <https://doi.org/10.1145/2049662.2049663>. Matrix page: <https://sparse.tamu.edu/Mittelmann/rail4284>
