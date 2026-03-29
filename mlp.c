#include "model.h"

#include <math.h>
#include <stdlib.h>

static float qw35_silu_scalar(float x) {
    return x / (1.0f + expf(-x));
}

qw35_status_t qw35_mlp_forward_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_mlp_layer_t *layer,
    const float *input,
    float *output) {
    float *gate_buf;
    float *up_buf;
    size_t mark;
    size_t i;

    if (backend == NULL || arena == NULL || layer == NULL || input == NULL || output == NULL ||
        layer->gate_proj == NULL || layer->up_proj == NULL || layer->down_proj == NULL ||
        backend->ops.gemv_f32 == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    mark = qw35_arena_mark(arena);
    if (qw35_arena_reserve(
            arena,
            mark + 2U * layer->hidden_dim * sizeof(float) + 2U * 64U,
            64U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    gate_buf = (float *)qw35_arena_alloc_zero(arena, layer->hidden_dim, sizeof(float), 64U);
    up_buf = (float *)qw35_arena_alloc_zero(arena, layer->hidden_dim, sizeof(float), 64U);
    if (gate_buf == NULL || up_buf == NULL) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    backend->ops.gemv_f32(backend, layer->gate_proj, input, gate_buf, layer->hidden_dim, layer->input_dim);
    backend->ops.gemv_f32(backend, layer->up_proj, input, up_buf, layer->hidden_dim, layer->input_dim);
    if (backend->ops.silu_f32 != NULL) {
        backend->ops.silu_f32(backend, gate_buf, gate_buf, layer->hidden_dim);
    } else {
        for (i = 0; i < layer->hidden_dim; ++i) {
            gate_buf[i] = qw35_silu_scalar(gate_buf[i]);
        }
    }
    if (backend->ops.mul_f32 != NULL) {
        backend->ops.mul_f32(backend, gate_buf, up_buf, gate_buf, layer->hidden_dim);
    } else {
        for (i = 0; i < layer->hidden_dim; ++i) {
            gate_buf[i] *= up_buf[i];
        }
    }
    backend->ops.gemv_f32(backend, layer->down_proj, gate_buf, output, layer->output_dim, layer->hidden_dim);
    qw35_arena_reset(arena, mark);
    return QW35_OK;
}

qw35_status_t qw35_mlp_forward(
    const qw35_mlp_layer_t *layer, const float *input, float *output) {
    qw35_backend_t backend = {0};
    qw35_arena_t arena = {0};
    qw35_status_t status;

    qw35_backend_init_ref(&backend);
    status = qw35_mlp_forward_ex(&backend, &arena, layer, input, output);
    qw35_arena_free(&arena);
    return status;
}
