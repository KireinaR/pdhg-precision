cmake_minimum_required(VERSION 3.18)
project(gpu_pdhg LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Never add -ffast-math or /fp:fast: it reorders floating-point sums and would
# invalidate the precision study.

add_executable(gpu-pdhg src/cpu/main.cpp)
add_executable(test_core tests/test_core.cpp)

enable_testing()
add_test(NAME core COMMAND test_core)

# GPU build (needs the CUDA toolkit and a host C++ compiler, MSVC on Windows).
option(GPU_PDHG_CUDA "Build the CUDA solver" OFF)
if(GPU_PDHG_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  add_executable(gpu-pdhg-cuda src/gpu/main_cuda.cu)
  target_link_libraries(gpu-pdhg-cuda PRIVATE CUDA::cudart)
  # Own CSR SpMV kernels (2^k threads per row) are used (no cuSPARSE) so matrix and vector precision can differ.
  # If nvcc rejects a very new MSVC, configure with -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler
  set_target_properties(gpu-pdhg-cuda PROPERTIES CUDA_ARCHITECTURES "86")  # RTX 3050 laptop = Ampere sm_86
endif()
