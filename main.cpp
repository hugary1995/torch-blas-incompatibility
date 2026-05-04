#include <ATen/ATen.h>
#include <iostream>

int main() {
    // at::native::mkl_gemm_batched (which calls cblas_dgemm_batch) is
    // reached via bmm on double-precision (kDouble) 3D tensors.
    auto a = at::randn({16, 512, 512}, at::kDouble);
    auto b = at::randn({16, 512, 512}, at::kDouble);
    std::cout << "Calling at::bmm (double, batched)...\n";
    auto c = at::bmm(a, b);
    std::cout << "Result shape: " << c.sizes() << "\n";
    return 0;
}
