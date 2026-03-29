#include "model.h"

qw35_status_t qw35_apply_rope_f32(
    float *q, float *k, const float *cos, const float *sin,
    size_t num_heads, size_t head_dim, size_t rotary_dim) {
    size_t h;
    size_t i;
    size_t half_rotary_dim;

    if (q == NULL || k == NULL || cos == NULL || sin == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (rotary_dim > head_dim || (rotary_dim % 2U) != 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    half_rotary_dim = rotary_dim / 2U;

    for (h = 0; h < num_heads; ++h) {
        float *q_head = q + h * head_dim;
        float *k_head = k + h * head_dim;

        for (i = 0; i < half_rotary_dim; ++i) {
            float q0 = q_head[i];
            float q1 = q_head[i + half_rotary_dim];
            float k0 = k_head[i];
            float k1 = k_head[i + half_rotary_dim];
            float c = cos[i];
            float s = sin[i];

            q_head[i] = q0 * c - q1 * s;
            q_head[i + half_rotary_dim] = q1 * c + q0 * s;
            k_head[i] = k0 * c - k1 * s;
            k_head[i + half_rotary_dim] = k1 * c + k0 * s;
        }
    }

    return QW35_OK;
}
