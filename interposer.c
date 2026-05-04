#include <stdio.h>
#include <stdlib.h>

/*
 * Fake cblas_dgemm_batch that crashes immediately. When LD_PRELOADed before
 * libtorch_cpu.so, this symbol wins the global PLT lookup — demonstrating
 * the interposition described in pytorch/pytorch#182263.
 *
 * A newer or patched OpenBLAS that exports cblas_dgemm_batch would have the
 * same effect; this stub makes the crash reproducible without a specific
 * OpenBLAS version.
 */
void cblas_dgemm_batch(int Order, const int *TransA_Array,
                       const int *TransB_Array, const int *M_Array,
                       const int *N_Array, const int *K_Array,
                       const double *alpha_Array, const void **A_Array,
                       const int *lda_Array, const void **B_Array,
                       const int *ldb_Array, const double *beta_Array,
                       void **C_Array, const int *ldc_Array,
                       int group_count, const int *group_size) {
    fprintf(stderr,
            "INTERPOSED: cblas_dgemm_batch from interposer.so was called "
            "instead of libtorch_cpu.so's own implementation.\n"
            "This demonstrates pytorch/pytorch#182263: PLT interposition "
            "via LD_PRELOAD or library load order.\n");
    abort();
}
