#include "cache.h"
#include "model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float qw35_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static int qw35_use_metal_full_attention_prefill_block(void) {
    const char *value = getenv("QW35_METAL_FULL_ATTN_BLOCK");

    if (value == NULL || value[0] == '\0') {
        return 1;
    }
    return !(value[0] == '0' && value[1] == '\0');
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
    size_t attn_dim;
    int use_batch_gemm;
    int use_metal_block;
    int needs_proj_workspace;
    float scale;
    float *q_gate;
    float *k_proj;
    float *v_proj;
    float *metal_q_gate;
    float *metal_k_proj;
    float *metal_v_proj;
    float *k_head_block;
    float *v_head_block;
    float *attn_flat;
    float *scores;
    int cache_is_f32;
    int use_cache_head_block;

    if (backend == NULL || arena == NULL || layer == NULL || cache == NULL || input == NULL || output == NULL ||
        backend->ops.gemv_f32 == NULL || backend->ops.rmsnorm_f32 == NULL ||
        backend->ops.rope_apply_f32 == NULL || backend->ops.softmax_f32 == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    q_proj_rows = 2U * layer->num_heads * layer->head_dim;
    kv_rows = layer->num_key_value_heads * layer->head_dim;
    qkv_group_size = layer->num_key_value_heads * layer->head_dim;
    attn_dim = layer->num_heads * layer->head_dim;
    max_scores = cache->length + layer->seq_len;
    scale = 1.0f / sqrtf((float)layer->head_dim);
    use_batch_gemm = layer->seq_len > 1U && backend->ops.gemm_f32_nt != NULL;
    use_metal_block = 0;
    needs_proj_workspace = 1;
    metal_q_gate = NULL;
    metal_k_proj = NULL;
    metal_v_proj = NULL;
    k_head_block = NULL;
    v_head_block = NULL;
    cache_is_f32 =
        cache->key_dtype == QW35_KV_CACHE_DTYPE_F32 &&
        cache->value_dtype == QW35_KV_CACHE_DTYPE_F32;
    use_cache_head_block =
        !cache_is_f32 &&
        layer->num_key_value_heads > 0U &&
        layer->num_heads % layer->num_key_value_heads == 0U &&
        backend->ops.gemv_f32 != NULL &&
        backend->ops.gemv_f32_transpose != NULL;

    if (layer->seq_len > 1U &&
        backend->kind == QW35_BACKEND_METAL &&
        qw35_use_metal_full_attention_prefill_block()) {
        if (qw35_backend_metal_full_attention_prefill_block(
                backend,
                input,
                layer->seq_len,
                layer->hidden_size,
                layer->q_proj,
                q_proj_rows,
                layer->k_proj,
                layer->v_proj,
                kv_rows,
                &metal_q_gate,
                &metal_k_proj,
                &metal_v_proj) == QW35_OK) {
            use_metal_block = 1;
            needs_proj_workspace = 0;
        }
    }

    mark = qw35_arena_mark(arena);
    required = mark +
        (needs_proj_workspace ? layer->seq_len * q_proj_rows * sizeof(float) : 0U) +
        (needs_proj_workspace ? 2U * layer->seq_len * kv_rows * sizeof(float) : 0U) +
        (use_cache_head_block ? 2U * (max_scores == 0U ? 1U : max_scores) * layer->head_dim * sizeof(float) : 0U) +
        layer->seq_len * attn_dim * sizeof(float) +
        (max_scores == 0U ? 1U : max_scores) * sizeof(float) +
        5U * 64U;
    if (qw35_arena_reserve(arena, required, 64U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    q_gate = NULL;
    k_proj = NULL;
    v_proj = NULL;
    if (needs_proj_workspace) {
        q_gate = (float *)qw35_arena_alloc_uninit(arena, layer->seq_len * q_proj_rows, sizeof(float), 64U);
        k_proj = (float *)qw35_arena_alloc_uninit(arena, layer->seq_len * kv_rows, sizeof(float), 64U);
        v_proj = (float *)qw35_arena_alloc_uninit(arena, layer->seq_len * kv_rows, sizeof(float), 64U);
    } else {
        q_gate = metal_q_gate;
        k_proj = metal_k_proj;
        v_proj = metal_v_proj;
    }
    if (use_cache_head_block) {
        k_head_block = (float *)qw35_arena_alloc_uninit(
            arena,
            (max_scores == 0U ? 1U : max_scores) * layer->head_dim,
            sizeof(float),
            64U);
        v_head_block = (float *)qw35_arena_alloc_uninit(
            arena,
            (max_scores == 0U ? 1U : max_scores) * layer->head_dim,
            sizeof(float),
            64U);
    }
    attn_flat = (float *)qw35_arena_alloc_uninit(arena, layer->seq_len * attn_dim, sizeof(float), 64U);
    scores = (float *)qw35_arena_alloc_uninit(arena, max_scores == 0U ? 1U : max_scores, sizeof(float), 64U);
    if (q_gate == NULL || k_proj == NULL || v_proj == NULL || attn_flat == NULL || scores == NULL ||
        (use_cache_head_block && (k_head_block == NULL || v_head_block == NULL))) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (use_batch_gemm && !use_metal_block) {
        int used_metal_batch =
            backend->kind == QW35_BACKEND_METAL &&
            qw35_backend_metal_use_gemm_nt(layer->seq_len, q_proj_rows, layer->hidden_size) &&
            qw35_backend_metal_use_gemm_nt(layer->seq_len, kv_rows, layer->hidden_size) &&
            qw35_backend_metal_full_attention_prefill_projections(
                backend,
                input,
                layer->seq_len,
                layer->hidden_size,
                layer->q_proj,
                q_proj_rows,
                layer->k_proj,
                layer->v_proj,
                kv_rows,
                q_gate,
                k_proj,
                v_proj) == QW35_OK;
        if (!used_metal_batch) {
            backend->ops.gemm_f32_nt(backend, input, layer->q_proj, q_gate, layer->seq_len, q_proj_rows, layer->hidden_size);
            backend->ops.gemm_f32_nt(backend, input, layer->k_proj, k_proj, layer->seq_len, kv_rows, layer->hidden_size);
            backend->ops.gemm_f32_nt(backend, input, layer->v_proj, v_proj, layer->seq_len, kv_rows, layer->hidden_size);
        }
    }

    for (token = 0; token < layer->seq_len; ++token) {
        const float *x = input + token * layer->hidden_size;
        float *q_token = q_gate + token * q_proj_rows;
        float *k_token = k_proj + token * kv_rows;
        float *v_token = v_proj + token * kv_rows;
        float *query = q_token;
        float *gate = q_token + attn_dim;
        float *attn_token = attn_flat + token * attn_dim;
        size_t h;

        memset(attn_token, 0, attn_dim * sizeof(float));
        if (!use_batch_gemm) {
            backend->ops.gemv_f32(backend, layer->q_proj, x, q_token, q_proj_rows, layer->hidden_size);
            backend->ops.gemv_f32(backend, layer->k_proj, x, k_token, kv_rows, layer->hidden_size);
            backend->ops.gemv_f32(backend, layer->v_proj, x, v_token, kv_rows, layer->hidden_size);
        }

        for (h = 0; h < layer->num_heads; ++h) {
            float *q_head = query + h * layer->head_dim;
            const float *cos = layer->cos + token * layer->rotary_dim;
            const float *sin = layer->sin + token * layer->rotary_dim;
            if (backend->ops.rmsnorm_f32(backend, q_head, layer->q_norm_weight, layer->head_dim, 1e-6f, q_head) != QW35_OK) {
                qw35_arena_reset(arena, mark);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            backend->ops.rope_apply_f32(backend, q_head, q_head, cos, sin, 1, layer->head_dim, layer->rotary_dim);
        }

        for (h = 0; h < layer->num_key_value_heads; ++h) {
            float *k_head = k_token + h * layer->head_dim;
            const float *cos = layer->cos + token * layer->rotary_dim;
            const float *sin = layer->sin + token * layer->rotary_dim;
            if (backend->ops.rmsnorm_f32(backend, k_head, layer->k_norm_weight, layer->head_dim, 1e-6f, k_head) != QW35_OK) {
                qw35_arena_reset(arena, mark);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            backend->ops.rope_apply_f32(backend, k_head, k_head, cos, sin, 1, layer->head_dim, layer->rotary_dim);
        }

        if (qw35_kv_cache_append(cache, k_token, v_token) != QW35_OK) {
            qw35_arena_reset(arena, mark);
            return QW35_ERR_INVALID_ARGUMENT;
        }

        {
            size_t kv_group = layer->num_heads / layer->num_key_value_heads;
            size_t kv_head;

            for (kv_head = 0; kv_head < layer->num_key_value_heads; ++kv_head) {
                size_t group_offset = kv_head * kv_group;
                size_t group_index;

                if (use_cache_head_block) {
                    if (qw35_kv_cache_copy_key_head_block_f32(cache, kv_head, k_head_block) != QW35_OK ||
                        qw35_kv_cache_copy_value_head_block_f32(cache, kv_head, v_head_block) != QW35_OK) {
                        qw35_arena_reset(arena, mark);
                        return QW35_ERR_INVALID_ARGUMENT;
                    }
                }

                for (group_index = 0; group_index < kv_group; ++group_index) {
                    size_t head_index = group_offset + group_index;
                    float *attn_head = attn_token + head_index * layer->head_dim;

                    if (use_cache_head_block) {
                        size_t pos;

                        backend->ops.gemv_f32(
                            backend,
                            k_head_block,
                            query + head_index * layer->head_dim,
                            scores,
                            cache->length,
                            layer->head_dim);
                        if (backend->ops.scale_f32 != NULL) {
                            backend->ops.scale_f32(backend, scores, scale, scores, cache->length);
                        } else {
                            for (pos = 0; pos < cache->length; ++pos) {
                                scores[pos] *= scale;
                            }
                        }
                        backend->ops.softmax_f32(backend, scores, scores, cache->length);
                        backend->ops.gemv_f32_transpose(
                            backend,
                            v_head_block,
                            scores,
                            attn_head,
                            cache->length,
                            layer->head_dim);
                        continue;
                    }

                    {
                        size_t pos;

                        for (pos = 0; pos < cache->length; ++pos) {
                            if (cache_is_f32 && backend->ops.dot_f32 != NULL) {
                                const float *cached_k =
                                    (const float *)cache->key +
                                    pos * qkv_group_size + kv_head * layer->head_dim;
                                scores[pos] = backend->ops.dot_f32(
                                    backend,
                                    query + head_index * layer->head_dim,
                                    cached_k,
                                    layer->head_dim) * scale;
                            } else if (!cache_is_f32 && backend->ops.dot_f16bf16_f32 != NULL) {
                                const void *cached_k =
                                    (const uint8_t *)cache->key +
                                    (pos * qkv_group_size + kv_head * layer->head_dim) *
                                    qw35_kv_cache_dtype_size(cache->key_dtype);
                                scores[pos] = backend->ops.dot_f16bf16_f32(
                                    backend,
                                    query + head_index * layer->head_dim,
                                    cached_k,
                                    cache->key_dtype,
                                    layer->head_dim) * scale;
                            } else {
                                qw35_arena_reset(arena, mark);
                                return QW35_ERR_INVALID_ARGUMENT;
                            }
                        }
                        backend->ops.softmax_f32(backend, scores, scores, cache->length);

                        for (pos = 0; pos < cache->length; ++pos) {
                            if (cache_is_f32 && backend->ops.axpy_f32 != NULL) {
                                const float *cached_v =
                                    (const float *)cache->value +
                                    pos * qkv_group_size + kv_head * layer->head_dim;
                                backend->ops.axpy_f32(backend, scores[pos], cached_v, attn_head, layer->head_dim);
                            } else if (!cache_is_f32 && backend->ops.axpy_f16bf16_f32 != NULL) {
                                const void *cached_v =
                                    (const uint8_t *)cache->value +
                                    (pos * qkv_group_size + kv_head * layer->head_dim) *
                                    qw35_kv_cache_dtype_size(cache->value_dtype);
                                backend->ops.axpy_f16bf16_f32(
                                    backend,
                                    scores[pos],
                                    cached_v,
                                    cache->value_dtype,
                                    attn_head,
                                    layer->head_dim);
                            } else {
                                qw35_arena_reset(arena, mark);
                                return QW35_ERR_INVALID_ARGUMENT;
                            }
                        }
                    }
                }
            }
        }

        for (h = 0; h < attn_dim; ++h) {
            attn_token[h] *= qw35_sigmoidf(gate[h]);
        }
    }

    if (use_batch_gemm) {
        backend->ops.gemm_f32_nt(backend, attn_flat, layer->o_proj, output, layer->seq_len, layer->hidden_size, attn_dim);
    } else {
        for (token = 0; token < layer->seq_len; ++token) {
            backend->ops.gemv_f32(
                backend,
                layer->o_proj,
                attn_flat + token * attn_dim,
                output + token * layer->hidden_size,
                layer->hidden_size,
                attn_dim);
        }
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
