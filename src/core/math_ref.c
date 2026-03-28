#include "qw35/backend.h"

float qw35_ref_dot_f32(const float *x, const float *y, size_t n) {
    float acc = 0.0f;
    size_t i;

    for (i = 0; i < n; ++i) {
        acc += x[i] * y[i];
    }

    return acc;
}
