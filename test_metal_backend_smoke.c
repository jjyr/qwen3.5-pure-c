#include "backend.h"

#include <assert.h>
#include <stdlib.h>

int main(void) {
    void *page_aligned_ptr = NULL;
    unsigned char *misaligned_ptr;
    const void *alias_base = NULL;
    size_t alias_length = 0U;
    size_t alias_offset = 0U;

    assert(posix_memalign(&page_aligned_ptr, 4096U, 8192U) == 0);
    misaligned_ptr = (unsigned char *)page_aligned_ptr + 4U;
    assert(qw35_backend_metal_can_alias_bytes(page_aligned_ptr, 4096U, 4096U));
    assert(!qw35_backend_metal_can_alias_bytes(misaligned_ptr, 4096U, 4096U));
    assert(!qw35_backend_metal_can_alias_bytes(page_aligned_ptr, 4095U, 4096U));
    assert(qw35_backend_metal_alias_mapped_range(
        page_aligned_ptr,
        8192U,
        (const unsigned char *)page_aligned_ptr + 64U,
        4096U,
        4096U,
        &alias_base,
        &alias_length,
        &alias_offset));
    assert(alias_base == page_aligned_ptr);
    assert(alias_length == 8192U);
    assert(alias_offset == 64U);
    assert(!qw35_backend_metal_alias_mapped_range(
        page_aligned_ptr,
        4096U,
        misaligned_ptr,
        4096U,
        4096U,
        &alias_base,
        &alias_length,
        &alias_offset));
    free(page_aligned_ptr);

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
