#include "qw35/model.h"

#include <math.h>
#include <stdlib.h>

static float qw35_dot_row(const float *row, const float *x, size_t n) {
    float acc = 0.0f;
    size_t i;

    for (i = 0; i < n; ++i) {
        acc += row[i] * x[i];
    }

    return acc;
}

static float qw35_silu_scalar(float x) {
    return x / (1.0f + expf(-x));
}

qw35_status_t qw35_mlp_forward(
    const qw35_mlp_layer_t *layer, const float *input, float *output) {
    float *gate_buf;
    float *up_buf;
    size_t i;

    if (layer == NULL || input == NULL || output == NULL ||
        layer->gate_proj == NULL || layer->up_proj == NULL || layer->down_proj == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    gate_buf = (float *)calloc(layer->hidden_dim, sizeof(float));
    up_buf = (float *)calloc(layer->hidden_dim, sizeof(float));
    if (gate_buf == NULL || up_buf == NULL) {
        free(gate_buf);
        free(up_buf);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (i = 0; i < layer->hidden_dim; ++i) {
        gate_buf[i] = qw35_dot_row(layer->gate_proj + i * layer->input_dim, input, layer->input_dim);
        up_buf[i] = qw35_dot_row(layer->up_proj + i * layer->input_dim, input, layer->input_dim);
        gate_buf[i] = qw35_silu_scalar(gate_buf[i]) * up_buf[i];
    }

    for (i = 0; i < layer->output_dim; ++i) {
        output[i] = qw35_dot_row(layer->down_proj + i * layer->hidden_dim, gate_buf, layer->hidden_dim);
    }

    free(gate_buf);
    free(up_buf);
    return QW35_OK;
}
