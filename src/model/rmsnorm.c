#include "qw35/model.h"

#include <math.h>

qw35_status_t qw35_rmsnorm_f32(
    const float *x, const float *weight, size_t n, float eps, float *out) {
    float mean = 0.0f;
    float inv_rms;
    size_t i;

    if (x == NULL || weight == NULL || out == NULL || n == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (i = 0; i < n; ++i) {
        mean += x[i] * x[i];
    }

    mean /= (float)n;
    inv_rms = 1.0f / sqrtf(mean + eps);

    for (i = 0; i < n; ++i) {
        /* Qwen3NextRMSNorm stores a zero-initialized offset and applies (1 + weight). */
        out[i] = x[i] * inv_rms * (1.0f + weight[i]);
    }

    return QW35_OK;
}
