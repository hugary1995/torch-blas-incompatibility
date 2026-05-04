cmake_minimum_required(VERSION 3.18)
project(torch_blas_repro CXX C)

set(CMAKE_CXX_STANDARD 17)

# Pass your libtorch path at configure time:
#   cmake .. -DCMAKE_PREFIX_PATH=/path/to/libtorch
find_package(Torch REQUIRED)

# Interposer: a fake shared library that exports cblas_dgemm_batch and
# aborts. LD_PRELOADing it before libtorch_cpu.so causes libtorch's PLT
# call to cblas_dgemm_batch to resolve here instead, crashing the program.
# This reproduces the mechanism from pytorch/pytorch#182263 without
# requiring a specific OpenBLAS version that exports cblas_dgemm_batch.
add_library(interposer SHARED interposer.c)

add_executable(repro main.cpp)

# Link interposer BEFORE torch with --no-as-needed so:
#   1. --no-as-needed: the linker keeps libinterposer.so in DT_NEEDED even
#      though repro calls none of its symbols directly.
#   2. DT_NEEDED order: libinterposer.so loads before libtorch_cpu.so, so
#      its cblas_dgemm_batch wins the global PLT lookup — no LD_PRELOAD needed.
target_link_libraries(repro
    -Wl,--no-as-needed interposer -Wl,--as-needed
    "${TORCH_LIBRARIES}"
)
