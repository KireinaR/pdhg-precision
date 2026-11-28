@echo off
rem Reproduce the benchmark on Windows. Run from an x64 Native Tools prompt, in the repo folder.
cmake --build build || exit /b 1
build\test_core.exe || exit /b 1
set NAMES=sctest israel bandm etamacro shell standata standmps 25fv47 scrs8 stair
python tools\run_experiments.py --exe build\gpu-pdhg-cuda.exe --data data --names %NAMES% --out bench\win_gpu_results.csv || exit /b 1
python tools\run_experiments.py --exe build\gpu-pdhg.exe      --data data --names %NAMES% --out bench\win_cpu_results.csv || exit /b 1
echo done: bench\win_gpu_results.csv and bench\win_cpu_results.csv
