#include "backend.h"

#include <assert.h>
#include <stdlib.h>

int main(void) {
    unsetenv("QW35_METAL_GEMV");
    assert(!qw35_backend_metal_use_gemv_default());
    assert(setenv("QW35_METAL_GEMV", "1", 1) == 0);
    assert(qw35_backend_metal_use_gemv_default());
    unsetenv("QW35_METAL_GEMV");

    unsetenv("QW35_METAL_GEMM_NT");
    assert(!qw35_backend_metal_use_gemm_nt(8U, 512U, 2048U));
    assert(!qw35_backend_metal_use_gemm_nt(24U, 4096U, 2048U));
    assert(!qw35_backend_metal_use_gemm_nt(24U, 2048U, 6144U));
    assert(qw35_backend_metal_use_gemm_nt(24U, 6144U, 2048U));
    assert(qw35_backend_metal_use_gemm_nt(24U, 8192U, 2048U));
    assert(setenv("QW35_METAL_GEMM_NT", "1", 1) == 0);
    assert(qw35_backend_metal_use_gemm_nt(8U, 512U, 2048U));
    assert(setenv("QW35_METAL_GEMM_NT", "0", 1) == 0);
    assert(!qw35_backend_metal_use_gemm_nt(64U, 8192U, 2048U));
    unsetenv("QW35_METAL_GEMM_NT");

    if (qw35_backend_metal_available()) {
        qw35_backend_t backend = {0};
        assert(qw35_backend_init_metal(&backend) == QW35_OK);
        assert(backend.kind == QW35_BACKEND_METAL);
        assert(backend.ops.gemm_f32_nt != NULL);
        assert(backend.ops.gemv_f32 != NULL);
        qw35_backend_destroy(&backend);
        assert(backend.kind == QW35_BACKEND_REF);
    }
    return 0;
}
