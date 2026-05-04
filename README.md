# PyTorch BLAS Symbol Interposition — MRE

Minimal reproducible example for [pytorch/pytorch#182263](https://github.com/pytorch/pytorch/issues/182263).

## The bug

`libtorch_cpu.so` exports BLAS symbols (e.g. `cblas_dgemm_batch`) with default
ELF visibility and calls them internally through the PLT (Procedure Linkage
Table). PLT lookups go through the global dynamic-linker symbol table, so if
another library that also exports `cblas_dgemm_batch` is loaded first, that
library's implementation wins. PyTorch's internal `cblas_dgemm_batch` call then
hits a foreign, incompatible implementation and segfaults.

Confirmed interposable path:

```
at::bmm (double, 3D)
  └─ at::native::mkl_gemm_batched
       └─ cblas_dgemm_batch@plt  ← R_X86_64_JUMP_SLOT, no -Bsymbolic
```

The PLT slot is confirmed by:

```sh
readelf -r /path/to/libtorch_cpu.so | grep cblas_dgemm_batch
# 000017a00bf8  ...  R_X86_64_JUMP_SLOT  cblas_dgemm_batch
```

## Repository layout

```
.
├── CMakeLists.txt   # builds `repro` (the trigger) and `libinterposer.so`
├── main.cpp         # calls at::bmm on double 3D tensors → hits the PLT slot
└── interposer.c     # fake cblas_dgemm_batch that aborts; stand-in for a
                     # newer OpenBLAS that exports the same symbol
```

`interposer.c` is needed because the system OpenBLAS shipped in Ubuntu 24.04
(v0.3.26) does not export `cblas_dgemm_batch`. On systems where OpenBLAS does
export it (or when PETSc / another BLAS-heavy library is in the link), the
crash happens without any extra step.

## Build

```sh
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build . -j$(nproc)
```

## Reproduce

**Crash** — `libinterposer.so` is linked before `libtorch_cpu.so` via
`--no-as-needed`, so it appears first in DT_NEEDED and the dynamic linker
gives its `cblas_dgemm_batch` priority in the global symbol table. No
`LD_PRELOAD` required:

```sh
./repro
```

Expected output:

```
INTERPOSED: cblas_dgemm_batch from interposer.so was called instead of libtorch_cpu.so's own implementation.
This demonstrates pytorch/pytorch#182263: PLT interposition via LD_PRELOAD or library load order.
Aborted (core dumped)
```

**Workaround** — preload `libtorch_cpu.so` first so its symbol wins:

```sh
LD_PRELOAD=/path/to/libtorch/lib/libtorch_cpu.so ./repro
# Calling at::bmm (double, batched)...
# Result shape: [16, 512, 512]
```

## Why `at::bmm` with double tensors?

`at::matmul` on float 2D tensors dispatches through libtorch's bundled
AVX-512 MKL kernels (`mkl_blas_avx512_*`), which are fully internal symbols
and are not interposable. The `cblas_dgemm_batch` PLT slot is only reached via
`at::native::mkl_gemm_batched`, which is called for **batched, double-precision**
matrix multiplications (`at::bmm` on `kDouble` 3D tensors).

## Security note

The same interposition mechanism is exploitable beyond an accidental crash. Any
process that loads `libtorch_cpu.so` alongside an attacker-controlled shared
library — whether via `LD_PRELOAD`, `LD_LIBRARY_PATH`, a compromised transitive
dependency, or a malicious system BLAS package — exposes every BLAS call to
that library. Because BLAS functions receive raw pointers to tensor data, an
attacker can silently corrupt numerical results (backdooring model inference
without a crash or log entry) or exfiltrate model weights and inputs. The
standard `LD_PRELOAD` restriction for setuid binaries does not apply to typical
inference workloads.

## Fix (proposed in the issue)

Build `libtorch_cpu.so` with `-Bsymbolic` or restrict BLAS symbol visibility
with a version script, so internal calls bind at link time to the library's own
definitions and never consult the global symbol table.
