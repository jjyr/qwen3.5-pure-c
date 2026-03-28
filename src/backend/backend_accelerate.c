#include "qw35/backend.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <string.h>

static void qw35_accelerate_gemm_f32(
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        (int)m,
        (int)n,
        (int)k,
        1.0f,
        a,
        (int)k,
        b,
        (int)n,
        0.0f,
        c,
        (int)n);
}

static void qw35_accelerate_gemm_f16_f32accum(
    const void *a, const void *b, float *c, size_t m, size_t n, size_t k) {
    (void)a;
    (void)b;
    (void)c;
    (void)m;
    (void)n;
    (void)k;
}

void qw35_backend_init_accelerate(qw35_backend_t *backend) {
    if (backend == NULL) {
        return;
    }

    qw35_backend_init_ref(backend);
    backend->kind = QW35_BACKEND_ACCELERATE;
    backend->ops.gemm_f32 = qw35_accelerate_gemm_f32;
    backend->ops.gemm_f16_f32accum = qw35_accelerate_gemm_f16_f32accum;
}

bool qw35_backend_accelerate_available(void) {
    return true;
}

qw35_status_t qw35_backend_parity_check(void) {
    const float a[6] = {1, 2, 3, 4, 5, 6};
    const float b[6] = {7, 8, 9, 10, 11, 12};
    float ref_out[4] = {0};
    float acc_out[4] = {0};
    qw35_backend_t ref_backend = {0};
    qw35_backend_t acc_backend = {0};
    size_t i;

    qw35_backend_init_ref(&ref_backend);
    qw35_backend_init_accelerate(&acc_backend);
    ref_backend.ops.gemm_f32(a, b, ref_out, 2, 2, 3);
    acc_backend.ops.gemm_f32(a, b, acc_out, 2, 2, 3);

    for (i = 0; i < 4; ++i) {
        if (fabsf(ref_out[i] - acc_out[i]) > 1e-5f) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    return QW35_OK;
}

bool qw35_backend_metal_available(void) {
    return false;
}
