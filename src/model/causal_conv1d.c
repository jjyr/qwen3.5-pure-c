#include "qw35/model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float qw35_silu_scalar(float x) {
    return x / (1.0f + expf(-x));
}

qw35_status_t qw35_causal_conv1d_apply_internal(
    const float *input,
    size_t seq_len,
    size_t channels,
    const float *weight,
    size_t kernel_size,
    float *conv_state,
    float *output) {
    size_t t;
    size_t c;

    if (input == NULL || weight == NULL || conv_state == NULL || output == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (t = 0; t < seq_len; ++t) {
        for (c = 0; c < channels; ++c) {
            float acc = 0.0f;
            size_t k;
            float *state = conv_state + c * kernel_size;

            memmove(state, state + 1, (kernel_size - 1U) * sizeof(float));
            state[kernel_size - 1U] = input[t * channels + c];

            for (k = 0; k < kernel_size; ++k) {
                acc += state[k] * weight[c * kernel_size + k];
            }

            output[t * channels + c] = qw35_silu_scalar(acc);
        }
    }

    return QW35_OK;
}
