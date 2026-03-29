#include "cache.h"
#include "model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float qw35_dot(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    size_t i;

    for (i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }

    return acc;
}

static float qw35_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

qw35_status_t qw35_full_attention_forward_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_full_attention_layer_t *layer,
    qw35_kv_cache_t *cache,
    const float *input,
    float *output) {
    size_t token;
    size_t q_proj_rows;
    size_t kv_rows;
    size_t qkv_group_size;
    size_t max_scores;
    size_t mark;
    size_t required;
    float scale;
    float *q_gate;
    float *k_proj;
    float *v_proj;
    float *attn_flat;
    float *scores;

    if (backend == NULL || arena == NULL || layer == NULL || cache == NULL || input == NULL || output == NULL ||
        backend->ops.gemv_f32 == NULL || backend->ops.rmsnorm_f32 == NULL ||
        backend->ops.rope_apply_f32 == NULL || backend->ops.softmax_f32 == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    q_proj_rows = 2U * layer->num_heads * layer->head_dim;
    kv_rows = layer->num_key_value_heads * layer->head_dim;
    qkv_group_size = layer->num_key_value_heads * layer->head_dim;
    max_scores = cache->length + layer->seq_len;
    scale = 1.0f / sqrtf((float)layer->head_dim);

    mark = qw35_arena_mark(arena);
    required = mark +
        q_proj_rows * sizeof(float) +
        2U * kv_rows * sizeof(float) +
        layer->num_heads * layer->head_dim * sizeof(float) +
        (max_scores == 0U ? 1U : max_scores) * sizeof(float) +
        5U * 64U;
    if (qw35_arena_reserve(arena, required, 64U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    q_gate = (float *)qw35_arena_alloc_zero(arena, q_proj_rows, sizeof(float), 64U);
    k_proj = (float *)qw35_arena_alloc_zero(arena, kv_rows, sizeof(float), 64U);
    v_proj = (float *)qw35_arena_alloc_zero(arena, kv_rows, sizeof(float), 64U);
    attn_flat = (float *)qw35_arena_alloc_zero(arena, layer->num_heads * layer->head_dim, sizeof(float), 64U);
    scores = (float *)qw35_arena_alloc_zero(arena, max_scores == 0U ? 1U : max_scores, sizeof(float), 64U);
    if (q_gate == NULL || k_proj == NULL || v_proj == NULL || attn_flat == NULL || scores == NULL) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (token = 0; token < layer->seq_len; ++token) {
        const float *x = input + token * layer->hidden_size;
        float *query = q_gate;
        float *gate = q_gate + layer->num_heads * layer->head_dim;
        size_t h;

        memset(attn_flat, 0, layer->num_heads * layer->head_dim * sizeof(float));
        backend->ops.gemv_f32(layer->q_proj, x, q_gate, q_proj_rows, layer->hidden_size);
        backend->ops.gemv_f32(layer->k_proj, x, k_proj, kv_rows, layer->hidden_size);
        backend->ops.gemv_f32(layer->v_proj, x, v_proj, kv_rows, layer->hidden_size);

        for (h = 0; h < layer->num_heads; ++h) {
            float *q_head = query + h * layer->head_dim;
            const float *cos = layer->cos + token * layer->rotary_dim;
            const float *sin = layer->sin + token * layer->rotary_dim;
            if (backend->ops.rmsnorm_f32(q_head, layer->q_norm_weight, layer->head_dim, 1e-6f, q_head) != QW35_OK) {
                qw35_arena_reset(arena, mark);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            backend->ops.rope_apply_f32(q_head, q_head, cos, sin, 1, layer->head_dim, layer->rotary_dim);
        }

        for (h = 0; h < layer->num_key_value_heads; ++h) {
            float *k_head = k_proj + h * layer->head_dim;
            const float *cos = layer->cos + token * layer->rotary_dim;
            const float *sin = layer->sin + token * layer->rotary_dim;
            if (backend->ops.rmsnorm_f32(k_head, layer->k_norm_weight, layer->head_dim, 1e-6f, k_head) != QW35_OK) {
                qw35_arena_reset(arena, mark);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            backend->ops.rope_apply_f32(k_head, k_head, cos, sin, 1, layer->head_dim, layer->rotary_dim);
        }

        if (qw35_kv_cache_append(cache, k_proj, v_proj) != QW35_OK) {
            qw35_arena_reset(arena, mark);
            return QW35_ERR_INVALID_ARGUMENT;
        }

        for (h = 0; h < layer->num_heads; ++h) {
            size_t kv_group = layer->num_heads / layer->num_key_value_heads;
            size_t kv_head = h / kv_group;
            size_t pos;

            memset(scores, 0, cache->length * sizeof(float));
            for (pos = 0; pos < cache->length; ++pos) {
                const float *cached_k =
                    cache->key + pos * qkv_group_size + kv_head * layer->head_dim;
                scores[pos] = qw35_dot(query + h * layer->head_dim, cached_k, layer->head_dim) * scale;
            }
            backend->ops.softmax_f32(scores, scores, cache->length);

            for (pos = 0; pos < cache->length; ++pos) {
                const float *cached_v =
                    cache->value + pos * qkv_group_size + kv_head * layer->head_dim;
                size_t d;
                for (d = 0; d < layer->head_dim; ++d) {
                    attn_flat[h * layer->head_dim + d] += scores[pos] * cached_v[d];
                }
            }
        }

        for (h = 0; h < layer->num_heads * layer->head_dim; ++h) {
            attn_flat[h] *= qw35_sigmoidf(gate[h]);
        }

        backend->ops.gemv_f32(
            layer->o_proj,
            attn_flat,
            output + token * layer->hidden_size,
            layer->hidden_size,
            layer->num_heads * layer->head_dim);
    }

    qw35_arena_reset(arena, mark);
    return QW35_OK;
}

qw35_status_t qw35_full_attention_forward(
    const qw35_full_attention_layer_t *layer,
    qw35_kv_cache_t *cache,
    const float *input,
    float *output) {
    qw35_backend_t backend = {0};
    qw35_arena_t arena = {0};
    qw35_status_t status;

    qw35_backend_init_ref(&backend);
    status = qw35_full_attention_forward_ex(&backend, &arena, layer, cache, input, output);
    qw35_arena_free(&arena);
    return status;
}
