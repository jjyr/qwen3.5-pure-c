#include "model.h"

#include <math.h>
#include <stdlib.h>

static float qw35_silu_scalar(float x) {
    return x / (1.0f + expf(-x));
}

static void qw35_mlp_silu_inplace(const qw35_backend_t *backend, float *x, size_t n) {
    size_t i;

    if (backend->ops.silu_f32 != NULL) {
        backend->ops.silu_f32(backend, x, x, n);
        return;
    }
    for (i = 0; i < n; ++i) {
        x[i] = qw35_silu_scalar(x[i]);
    }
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
    gate_buf = (float *)qw35_arena_alloc_uninit(arena, layer->hidden_dim, sizeof(float), 64U);
    up_buf = (float *)qw35_arena_alloc_uninit(arena, layer->hidden_dim, sizeof(float), 64U);
    if (gate_buf == NULL || up_buf == NULL) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    backend->ops.gemv_f32(backend, layer->gate_proj, input, gate_buf, layer->hidden_dim, layer->input_dim);
    backend->ops.gemv_f32(backend, layer->up_proj, input, up_buf, layer->hidden_dim, layer->input_dim);
    qw35_mlp_silu_inplace(backend, gate_buf, layer->hidden_dim);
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

qw35_status_t qw35_mlp_forward_batch_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_mlp_layer_t *layer,
    const float *input,
    size_t count,
    float *output) {
    float *gate_buf;
    float *up_buf;
    size_t mark;

    if (backend == NULL || arena == NULL || layer == NULL || input == NULL || output == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (count == 0U) {
        return QW35_OK;
    }
    if (count == 1U || backend->ops.gemm_f32_nt == NULL) {
        size_t token;
        for (token = 0; token < count; ++token) {
            if (qw35_mlp_forward_ex(
                    backend,
                    arena,
                    layer,
                    input + token * layer->input_dim,
                    output + token * layer->output_dim) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }
        return QW35_OK;
    }

    if (backend->kind == QW35_BACKEND_METAL &&
        qw35_backend_metal_mlp_prefill_batch(
            backend,
            input,
            count,
            layer->input_dim,
            layer->gate_proj,
            layer->up_proj,
            layer->hidden_dim,
            layer->down_proj,
            layer->output_dim,
            output) == QW35_OK) {
        return QW35_OK;
    }

    mark = qw35_arena_mark(arena);
    if (qw35_arena_reserve(
            arena,
            mark + 2U * count * layer->hidden_dim * sizeof(float) + 2U * 64U,
            64U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    gate_buf = (float *)qw35_arena_alloc_uninit(arena, count * layer->hidden_dim, sizeof(float), 64U);
    up_buf = (float *)qw35_arena_alloc_uninit(arena, count * layer->hidden_dim, sizeof(float), 64U);
    if (gate_buf == NULL || up_buf == NULL) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    backend->ops.gemm_f32_nt(backend, input, layer->gate_proj, gate_buf, count, layer->hidden_dim, layer->input_dim);
    backend->ops.gemm_f32_nt(backend, input, layer->up_proj, up_buf, count, layer->hidden_dim, layer->input_dim);
    qw35_mlp_silu_inplace(backend, gate_buf, count * layer->hidden_dim);
    {
        size_t i;
        for (i = 0; i < count * layer->hidden_dim; ++i) {
            gate_buf[i] *= up_buf[i];
        }
    }
    backend->ops.gemm_f32_nt(backend, gate_buf, layer->down_proj, output, count, layer->output_dim, layer->hidden_dim);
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
