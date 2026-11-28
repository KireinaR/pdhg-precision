# Generated tables (tools/plot.py)

## Iterations to tolerance (GPU; x = not converged in 300k, value = worst residual)

| instance | nnz | fp64 0.0001 | mixed 0.0001 | fp32 0.0001 | fp64 1e-06 | mixed 1e-06 | fp32 1e-06 | fp64 1e-08 | mixed 1e-08 | fp32 1e-08 |
|---|---|---|---|---|---|---|---|---|---|---|
| sctest | 29 | 192 | 192 | 192 | 384 | 384 | 384 | 448 | 512 | x 9e-08 |
| israel | 2269 | 20096 | 20096 | 20096 | 56320 | 56320 | 56128 | 60992 | 61184 | 73920 |
| bandm | 2494 | 31936 | 31936 | 31936 | x 1e-05 | x 1e-05 | x 1e-05 | x 1e-05 | x 1e-05 | x 1e-05 |
| etamacro | 2626 | 7872 | 7872 | 6976 | x 1e-05 | x 1e-05 | x 5e-05 | x 1e-05 | x 1e-05 | x 5e-05 |
| standata | 3151 | 14016 | 14016 | 14016 | 24576 | 24576 | x 3e-05 | 30784 | 30784 | x 3e-05 |
| scrs8 | 3182 | 256128 | 255936 | x 4e-04 | x 4e-04 | x 4e-04 | x 4e-04 | x 4e-04 | x 4e-04 | x 4e-04 |
| standmps | 3799 | 15808 | 15808 | 15808 | 104384 | 104384 | 128576 | 117184 | 116736 | x 5e-05 |
| shell | 3923 | 19520 | 19520 | 19520 | 294208 | 294208 | 293248 | x 1e-08 | x 1e-08 | x 4e-07 |
| stair | 3962 | x 5e-04 | x 5e-04 | x 5e-04 | x 5e-04 | x 5e-04 | x 5e-04 | x 5e-04 | x 5e-04 | x 5e-04 |
| 25fv47 | 10400 | 40064 | 40064 | 40064 | x 5e-06 | x 5e-06 | x 5e-06 | x 5e-06 | x 5e-06 | x 5e-06 |

CPU and GPU give identical iteration counts and convergence on 87 of 90 runs.
- differs: israel fp32 tol 1e-08: CPU False/300000, GPU True/73920
- differs: shell fp32 tol 1e-06: CPU True/298880, GPU True/293248
- differs: standmps fp32 tol 1e-06: CPU True/128704, GPU True/128576

## Time per iteration, ms (tol 1e-8 runs)

| instance | nnz | CPU fp64 | CPU fp32 | GPU fp64 | GPU mixed | GPU fp32 |
|---|---|---|---|---|---|---|
| sctest | 29 | 0.0001 | 0.0001 | 0.0372 | 0.0377 | 0.0400 |
| israel | 2269 | 0.0025 | 0.0024 | 0.0374 | 0.0346 | 0.0334 |
| bandm | 2494 | 0.0032 | 0.0031 | 0.0395 | 0.0394 | 0.0397 |
| etamacro | 2626 | 0.0043 | 0.0041 | 0.0433 | 0.0399 | 0.0410 |
| standata | 3151 | 0.0052 | 0.0050 | 0.0391 | 0.0394 | 0.0403 |
| scrs8 | 3182 | 0.0053 | 0.0051 | 0.0422 | 0.0393 | 0.0397 |
| standmps | 3799 | 0.0058 | 0.0057 | 0.0457 | 0.0410 | 0.0409 |
| shell | 3923 | 0.0077 | 0.0073 | 0.0405 | 0.0406 | 0.0401 |
| stair | 3962 | 0.0046 | 0.0045 | 0.0401 | 0.0390 | 0.0403 |
| 25fv47 | 10400 | 0.0157 | 0.0124 | 0.0392 | 0.0394 | 0.0393 |

## rail4284 (m=4284, n=1096894, nnz=11284032), tol 1e-4

| device | precision | iterations | converged | restarts | worst residual | ms/iter | iter s | check s |
|---|---|---|---|---|---|---|---|---|
| cpu | fp32 | 640 | False | 1 | 7.26e-01 | 23.664 | 15.1 | 0.1 |
| cpu | fp64 | 640 | False | 1 | 7.26e-01 | 31.284 | 20.0 | 0.1 |
| gpu | fp32 | 200000 | False | 18 | 3.55e-03 | 2.999 | 599.9 | 41.5 |
| gpu | fp64 | 200000 | False | 18 | 3.55e-03 | 4.662 | 932.4 | 40.5 |
| gpu | mixed | 200000 | False | 18 | 3.55e-03 | 4.655 | 930.9 | 39.2 |
