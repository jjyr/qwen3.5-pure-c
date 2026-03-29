#include "model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

qw35_status_t qw35_causal_conv1d_apply_internal(
    const float *input,
    size_t seq_len,
    size_t channels,
    const float *weight,
    size_t kernel_size,
    float *conv_state,
    float *output);

static float qw35_sigmoid_scalar(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float qw35_silu_scalar(float x) {
    return x / (1.0f + expf(-x));
}

static float qw35_softplus_scalar(float x) {
    if (x > 20.0f) {
        return x;
    }
    return log1pf(expf(x));
}

static void qw35_l2norm_inplace(float *x, size_t n) {
    float norm = 0.0f;
    size_t i;

    for (i = 0; i < n; ++i) {
        norm += x[i] * x[i];
    }
    norm = 1.0f / sqrtf(norm + 1e-6f);
    for (i = 0; i < n; ++i) {
        x[i] *= norm;
    }
}

static void qw35_rmsnorm_gated_inplace(float *x, const float *weight, const float *gate, size_t n) {
    float variance = 0.0f;
    size_t i;

    for (i = 0; i < n; ++i) {
        variance += x[i] * x[i];
    }
    variance /= (float)n;
    variance = 1.0f / sqrtf(variance + 1e-6f);

    for (i = 0; i < n; ++i) {
        x[i] = weight[i] * (x[i] * variance) * qw35_silu_scalar(gate[i]);
    }
}

qw35_status_t qw35_linear_attention_forward_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_linear_attention_layer_t *layer,
    qw35_linear_cache_t *cache,
    const float *input,
    float *output) {
    size_t key_dim;
    size_t value_dim;
    size_t proj_qkvz_rows;
    size_t proj_ba_rows;
    size_t conv_dim;
    size_t mark;
    size_t required;
    int use_batch_gemm;
    float *proj_qkvz;
    float *proj_ba;
    float *mixed_qkv_in;
    float *mixed_qkv_out;
    float *core;
    float *kv_mem;
    float *delta;
    size_t token;
    size_t h;

    if (backend == NULL || arena == NULL || layer == NULL || cache == NULL || input == NULL || output == NULL ||
        backend->ops.gemv_f32 == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    key_dim = layer->num_key_heads * layer->key_head_dim;
    value_dim = layer->num_value_heads * layer->value_head_dim;
    proj_qkvz_rows = key_dim * 2U + value_dim * 2U;
    proj_ba_rows = layer->num_value_heads * 2U;
    conv_dim = key_dim * 2U + value_dim;
    use_batch_gemm = layer->seq_len > 1U && backend->ops.gemm_f32_nt != NULL;

    mark = qw35_arena_mark(arena);
    required = mark +
        layer->seq_len * proj_qkvz_rows * sizeof(float) +
        layer->seq_len * proj_ba_rows * sizeof(float) +
        2U * layer->seq_len * conv_dim * sizeof(float) +
        layer->seq_len * value_dim * sizeof(float) +
        2U * layer->value_head_dim * sizeof(float) +
        7U * 64U;
    if (qw35_arena_reserve(arena, required, 64U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    proj_qkvz = (float *)qw35_arena_alloc_zero(arena, layer->seq_len * proj_qkvz_rows, sizeof(float), 64U);
    proj_ba = (float *)qw35_arena_alloc_zero(arena, layer->seq_len * proj_ba_rows, sizeof(float), 64U);
    mixed_qkv_in = (float *)qw35_arena_alloc_zero(arena, layer->seq_len * conv_dim, sizeof(float), 64U);
    mixed_qkv_out = (float *)qw35_arena_alloc_zero(arena, layer->seq_len * conv_dim, sizeof(float), 64U);
    core = (float *)qw35_arena_alloc_zero(arena, layer->seq_len * value_dim, sizeof(float), 64U);
    kv_mem = (float *)qw35_arena_alloc_zero(arena, layer->value_head_dim, sizeof(float), 64U);
    delta = (float *)qw35_arena_alloc_zero(arena, layer->value_head_dim, sizeof(float), 64U);
    if (proj_qkvz == NULL || proj_ba == NULL || mixed_qkv_in == NULL || mixed_qkv_out == NULL ||
        core == NULL || kv_mem == NULL || delta == NULL) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (use_batch_gemm) {
        backend->ops.gemm_f32_nt(input, layer->in_proj_qkvz, proj_qkvz, layer->seq_len, proj_qkvz_rows, layer->hidden_size);
        backend->ops.gemm_f32_nt(input, layer->in_proj_ba, proj_ba, layer->seq_len, proj_ba_rows, layer->hidden_size);
        for (token = 0; token < layer->seq_len; ++token) {
            memcpy(mixed_qkv_in + token * conv_dim, proj_qkvz + token * proj_qkvz_rows, conv_dim * sizeof(float));
        }
    } else {
        for (token = 0; token < layer->seq_len; ++token) {
            const float *x = input + token * layer->hidden_size;
            backend->ops.gemv_f32(
                layer->in_proj_qkvz,
                x,
                proj_qkvz + token * proj_qkvz_rows,
                proj_qkvz_rows,
                layer->hidden_size);
            backend->ops.gemv_f32(
                layer->in_proj_ba,
                x,
                proj_ba + token * proj_ba_rows,
                proj_ba_rows,
                layer->hidden_size);

            memcpy(mixed_qkv_in + token * conv_dim, proj_qkvz + token * proj_qkvz_rows, conv_dim * sizeof(float));
        }
    }

    if (qw35_causal_conv1d_apply_internal(
            mixed_qkv_in,
            layer->seq_len,
            conv_dim,
            layer->conv1d_weight,
            layer->conv_kernel_size,
            cache->conv_state,
            mixed_qkv_out) != QW35_OK) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (token = 0; token < layer->seq_len; ++token) {
        const float *mixed = mixed_qkv_out + token * conv_dim;
        const float *z = proj_qkvz + token * proj_qkvz_rows + conv_dim;
        const float *ba = proj_ba + token * proj_ba_rows;
        float *out_token = output + token * layer->hidden_size;
        float *core_token = core + token * value_dim;
        memset(core_token, 0, value_dim * sizeof(float));
        memset(kv_mem, 0, layer->value_head_dim * sizeof(float));
        memset(delta, 0, layer->value_head_dim * sizeof(float));

        for (h = 0; h < layer->num_value_heads; ++h) {
            float *state = cache->recurrent_state + h * layer->key_head_dim * layer->value_head_dim;
            float *query = (float *)(mixed + h * layer->key_head_dim);
            float *key = (float *)(mixed + key_dim + h * layer->key_head_dim);
            float *value = (float *)(mixed + key_dim * 2U + h * layer->value_head_dim);
            float beta = qw35_sigmoid_scalar(ba[h]);
            float g = -expf(layer->a_log[h]) * qw35_softplus_scalar(ba[layer->num_value_heads + h] + layer->dt_bias[h]);
            float query_scale = 1.0f / sqrtf((float)layer->key_head_dim);
            size_t kd;
            size_t vd;

            qw35_l2norm_inplace(query, layer->key_head_dim);
            qw35_l2norm_inplace(key, layer->key_head_dim);
            for (kd = 0; kd < layer->key_head_dim; ++kd) {
                query[kd] *= query_scale;
            }

            for (kd = 0; kd < layer->key_head_dim; ++kd) {
                for (vd = 0; vd < layer->value_head_dim; ++vd) {
                    state[kd * layer->value_head_dim + vd] *= expf(g);
                }
            }

            memset(kv_mem, 0, layer->value_head_dim * sizeof(float));
            memset(delta, 0, layer->value_head_dim * sizeof(float));
            for (vd = 0; vd < layer->value_head_dim; ++vd) {
                for (kd = 0; kd < layer->key_head_dim; ++kd) {
                    kv_mem[vd] += state[kd * layer->value_head_dim + vd] * key[kd];
                }
                delta[vd] = (value[vd] - kv_mem[vd]) * beta;
            }

            for (kd = 0; kd < layer->key_head_dim; ++kd) {
                for (vd = 0; vd < layer->value_head_dim; ++vd) {
                    state[kd * layer->value_head_dim + vd] += key[kd] * delta[vd];
                }
            }

            for (vd = 0; vd < layer->value_head_dim; ++vd) {
                for (kd = 0; kd < layer->key_head_dim; ++kd) {
                    core_token[h * layer->value_head_dim + vd] +=
                        state[kd * layer->value_head_dim + vd] * query[kd];
                }
            }
        }

        for (h = 0; h < layer->num_value_heads; ++h) {
            qw35_rmsnorm_gated_inplace(
                core_token + h * layer->value_head_dim,
                layer->norm_weight,
                z + h * layer->value_head_dim,
                layer->value_head_dim);
        }

        if (!use_batch_gemm) {
            backend->ops.gemv_f32(layer->out_proj, core_token, out_token, layer->hidden_size, value_dim);
        }
    }

    if (use_batch_gemm) {
        backend->ops.gemm_f32_nt(core, layer->out_proj, output, layer->seq_len, layer->hidden_size, value_dim);
    }

    qw35_arena_reset(arena, mark);
    return QW35_OK;
}

qw35_status_t qw35_linear_attention_forward(
    const qw35_linear_attention_layer_t *layer,
    qw35_linear_cache_t *cache,
    const float *input,
    float *output) {
    qw35_backend_t backend = {0};
    qw35_arena_t arena = {0};
    qw35_status_t status;

    qw35_backend_init_ref(&backend);
    status = qw35_linear_attention_forward_ex(&backend, &arena, layer, cache, input, output);
    qw35_arena_free(&arena);
    return status;
}
