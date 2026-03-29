#include "backend.h"

#include <assert.h>
#include <math.h>
#include <string.h>

static int nearly_equal(float a, float b) {
    return fabsf(a - b) < 1e-5f;
}

int main(void) {
    const float x[6] = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
    };
    const float w[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float a[3] = {1.0f, 2.0f, 3.0f};
    const float b[3] = {4.0f, 5.0f, 6.0f};
    float ref_out[6] = {0};
    float acc_out[6] = {0};
    float ref_y[3] = {1.0f, 1.0f, 1.0f};
    float acc_y[3] = {1.0f, 1.0f, 1.0f};
    qw35_backend_t ref = {0};
    qw35_backend_t acc = {0};

    qw35_backend_init_ref(&ref);
    qw35_backend_init_accelerate(&acc);

    ref.ops.gemm_f32_nt(x, w, ref_out, 3, 2, 2);
    acc.ops.gemm_f32_nt(x, w, acc_out, 3, 2, 2);
    assert(memcmp(ref_out, x, sizeof(x)) == 0);
    assert(memcmp(acc_out, x, sizeof(x)) == 0);

    assert(nearly_equal(ref.ops.dot_f32(a, b, 3), 32.0f));
    assert(nearly_equal(acc.ops.dot_f32(a, b, 3), 32.0f));

    ref.ops.axpy_f32(0.5f, a, ref_y, 3);
    acc.ops.axpy_f32(0.5f, a, acc_y, 3);
    assert(nearly_equal(ref_y[0], 1.5f));
    assert(nearly_equal(ref_y[1], 2.0f));
    assert(nearly_equal(ref_y[2], 2.5f));
    assert(nearly_equal(acc_y[0], 1.5f));
    assert(nearly_equal(acc_y[1], 2.0f));
    assert(nearly_equal(acc_y[2], 2.5f));
    return 0;
}
