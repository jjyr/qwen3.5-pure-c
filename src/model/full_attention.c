#include "qw35/cache.h"
#include "qw35/model.h"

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

static void qw35_matvec(const float *weight, const float *input, float *out, size_t rows, size_t cols) {
    size_t row;
    for (row = 0; row < rows; ++row) {
        out[row] = qw35_dot(weight + row * cols, input, cols);
    }
}

static float qw35_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void qw35_softmax_inplace(float *scores, size_t n) {
    float max_score = scores[0];
    float sum = 0.0f;
    size_t i;

    for (i = 1; i < n; ++i) {
        if (scores[i] > max_score) {
            max_score = scores[i];
        }
    }
    for (i = 0; i < n; ++i) {
        scores[i] = expf(scores[i] - max_score);
        sum += scores[i];
    }
    for (i = 0; i < n; ++i) {
        scores[i] /= sum;
    }
}

qw35_status_t qw35_full_attention_forward(
    const qw35_full_attention_layer_t *layer,
    qw35_kv_cache_t *cache,
    const float *input,
    float *output) {
    size_t token;
    size_t q_proj_rows;
    size_t kv_rows;
    size_t qkv_group_size;
    float scale;
    float *q_gate;
    float *k_proj;
    float *v_proj;
    float *attn_flat;

    if (layer == NULL || cache == NULL || input == NULL || output == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    q_proj_rows = 2U * layer->num_heads * layer->head_dim;
    kv_rows = layer->num_key_value_heads * layer->head_dim;
    qkv_group_size = layer->num_key_value_heads * layer->head_dim;
    scale = 1.0f / sqrtf((float)layer->head_dim);

    q_gate = (float *)calloc(q_proj_rows, sizeof(float));
    k_proj = (float *)calloc(kv_rows, sizeof(float));
    v_proj = (float *)calloc(kv_rows, sizeof(float));
    attn_flat = (float *)calloc(layer->num_heads * layer->head_dim, sizeof(float));
    if (q_gate == NULL || k_proj == NULL || v_proj == NULL || attn_flat == NULL) {
        free(q_gate);
        free(k_proj);
        free(v_proj);
        free(attn_flat);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (token = 0; token < layer->seq_len; ++token) {
        const float *x = input + token * layer->hidden_size;
        float *query = q_gate;
        float *gate = q_gate + layer->num_heads * layer->head_dim;
        size_t h;

        memset(attn_flat, 0, layer->num_heads * layer->head_dim * sizeof(float));
        qw35_matvec(layer->q_proj, x, q_gate, q_proj_rows, layer->hidden_size);
        qw35_matvec(layer->k_proj, x, k_proj, kv_rows, layer->hidden_size);
        qw35_matvec(layer->v_proj, x, v_proj, kv_rows, layer->hidden_size);

        for (h = 0; h < layer->num_heads; ++h) {
            float *q_head = query + h * layer->head_dim;
            const float *cos = layer->cos + token * (layer->rotary_dim / 2U);
            const float *sin = layer->sin + token * (layer->rotary_dim / 2U);
            if (qw35_rmsnorm_f32(q_head, layer->q_norm_weight, layer->head_dim, 1e-6f, q_head) != QW35_OK) {
                free(q_gate); free(k_proj); free(v_proj); free(attn_flat);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            if (qw35_apply_rope_f32(q_head, q_head, cos, sin, 1, layer->head_dim, layer->rotary_dim) != QW35_OK) {
                free(q_gate); free(k_proj); free(v_proj); free(attn_flat);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }

        for (h = 0; h < layer->num_key_value_heads; ++h) {
            float *k_head = k_proj + h * layer->head_dim;
            const float *cos = layer->cos + token * (layer->rotary_dim / 2U);
            const float *sin = layer->sin + token * (layer->rotary_dim / 2U);
            if (qw35_rmsnorm_f32(k_head, layer->k_norm_weight, layer->head_dim, 1e-6f, k_head) != QW35_OK) {
                free(q_gate); free(k_proj); free(v_proj); free(attn_flat);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            if (qw35_apply_rope_f32(k_head, k_head, cos, sin, 1, layer->head_dim, layer->rotary_dim) != QW35_OK) {
                free(q_gate); free(k_proj); free(v_proj); free(attn_flat);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }

        if (qw35_kv_cache_append(cache, k_proj, v_proj) != QW35_OK) {
            free(q_gate); free(k_proj); free(v_proj); free(attn_flat);
            return QW35_ERR_INVALID_ARGUMENT;
        }

        for (h = 0; h < layer->num_heads; ++h) {
            size_t kv_group = layer->num_heads / layer->num_key_value_heads;
            size_t kv_head = h / kv_group;
            float *scores = (float *)calloc(cache->length, sizeof(float));
            size_t pos;
            if (scores == NULL) {
                free(q_gate); free(k_proj); free(v_proj); free(attn_flat);
                return QW35_ERR_INVALID_ARGUMENT;
            }

            for (pos = 0; pos < cache->length; ++pos) {
                const float *cached_k =
                    cache->key + pos * qkv_group_size + kv_head * layer->head_dim;
                scores[pos] = qw35_dot(query + h * layer->head_dim, cached_k, layer->head_dim) * scale;
            }
            qw35_softmax_inplace(scores, cache->length);

            for (pos = 0; pos < cache->length; ++pos) {
                const float *cached_v =
                    cache->value + pos * qkv_group_size + kv_head * layer->head_dim;
                size_t d;
                for (d = 0; d < layer->head_dim; ++d) {
                    attn_flat[h * layer->head_dim + d] += scores[pos] * cached_v[d];
                }
            }

            free(scores);
        }

        for (h = 0; h < layer->num_heads * layer->head_dim; ++h) {
            attn_flat[h] *= qw35_sigmoidf(gate[h]);
        }

        qw35_matvec(
            layer->o_proj,
            attn_flat,
            output + token * layer->hidden_size,
            layer->hidden_size,
            layer->num_heads * layer->head_dim);
    }

    free(q_gate);
    free(k_proj);
    free(v_proj);
    free(attn_flat);
    return QW35_OK;
}
