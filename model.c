#include "model.h"
#include "sampler.h"
#include "session.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static qw35_status_t qw35_model_require_tensor(
    const qw35_pack_file_t *pack,
    const char *name,
    size_t expected_count,
    const float **out) {
    const qw35_pack_tensor_entry_t *tensor;
    size_t i;
    size_t count = 1U;

    if (pack == NULL || name == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    tensor = qw35_pack_find_tensor(pack, name);
    if (tensor == NULL || tensor->dtype != QW35_PACK_TENSOR_DTYPE_F32) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (i = 0; i < (size_t)tensor->rank; ++i) {
        count *= (size_t)tensor->dims[i];
    }
    if (count != expected_count || tensor->data_size != count * sizeof(float)) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    *out = (const float *)qw35_pack_tensor_data(pack, tensor);
    return *out == NULL ? QW35_ERR_INVALID_ARGUMENT : QW35_OK;
}

static size_t qw35_model_rotary_dim(const qw35_model_t *model) {
    size_t rotary_dim;

    rotary_dim = (size_t)((double)model->config.head_dim * (double)model->config.partial_rotary_factor);
    if ((rotary_dim & 1U) != 0U) {
        --rotary_dim;
    }
    if (rotary_dim > model->config.head_dim) {
        rotary_dim = model->config.head_dim;
    }
    return rotary_dim;
}

static void qw35_model_profile_runtime(
    const qw35_model_t *model,
    qw35_profile_runtime_bucket_t bucket,
    double start_time) {
    if (model == NULL || model->backend.profile == NULL) {
        return;
    }
    qw35_profile_add_runtime(model->backend.profile, bucket, qw35_profile_now_seconds() - start_time);
}

static void qw35_model_compute_logits(
    const qw35_model_t *model, const float *hidden, float *logits) {
    double start_time = qw35_profile_now_seconds();

    model->backend.ops.gemv_f32(
        &model->backend,
        model->lm_head,
        hidden,
        logits,
        model->vocab_size,
        model->hidden_size);
    qw35_model_profile_runtime(model, QW35_PROFILE_RUNTIME_LM_HEAD, start_time);
}

static void qw35_model_silu_inplace(const qw35_backend_t *backend, float *x, size_t n) {
    size_t i;

    if (backend->ops.silu_f32 != NULL) {
        backend->ops.silu_f32(backend, x, x, n);
        return;
    }
    for (i = 0; i < n; ++i) {
        x[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

static qw35_status_t qw35_model_mlp_forward_batch(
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

    mark = qw35_arena_mark(arena);
    if (qw35_arena_reserve(
            arena,
            mark + 2U * count * layer->hidden_dim * sizeof(float) + 2U * 64U,
            64U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    gate_buf = (float *)qw35_arena_alloc_zero(arena, count * layer->hidden_dim, sizeof(float), 64U);
    up_buf = (float *)qw35_arena_alloc_zero(arena, count * layer->hidden_dim, sizeof(float), 64U);
    if (gate_buf == NULL || up_buf == NULL) {
        qw35_arena_reset(arena, mark);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    backend->ops.gemm_f32_nt(backend, input, layer->gate_proj, gate_buf, count, layer->hidden_dim, layer->input_dim);
    backend->ops.gemm_f32_nt(backend, input, layer->up_proj, up_buf, count, layer->hidden_dim, layer->input_dim);
    qw35_model_silu_inplace(backend, gate_buf, count * layer->hidden_dim);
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

static void qw35_model_build_rope(
    size_t start_position,
    size_t seq_len,
    size_t rotary_dim,
    float rope_theta,
    float *cos_out,
    float *sin_out) {
    size_t token;
    size_t pair;
    size_t pair_count = rotary_dim / 2U;

    for (token = 0; token < seq_len; ++token) {
        for (pair = 0; pair < pair_count; ++pair) {
            float inv_freq = powf(rope_theta, -(2.0f * (float)pair) / (float)rotary_dim);
            float angle = (float)(start_position + token) * inv_freq;
            float cos_value = cosf(angle);
            float sin_value = sinf(angle);
            cos_out[token * rotary_dim + pair] = cos_value;
            cos_out[token * rotary_dim + pair_count + pair] = cos_value;
            sin_out[token * rotary_dim + pair] = sin_value;
            sin_out[token * rotary_dim + pair_count + pair] = sin_value;
        }
    }
}

static size_t qw35_model_workspace_requirement(
    const qw35_model_t *model,
    const qw35_session_t *session,
    size_t count) {
    size_t base_bytes;
    size_t peak_extra = 0U;
    size_t mlp_extra;
    size_t layer_index;

    base_bytes =
        3U * count * model->hidden_size * sizeof(float) +
        model->hidden_size * sizeof(float) +
        4U * 64U;
    mlp_extra = 2U * count * model->config.intermediate_size * sizeof(float) + 2U * 64U;
    peak_extra = mlp_extra;

    for (layer_index = 0; layer_index < model->config.num_hidden_layers; ++layer_index) {
        const qw35_decoder_layer_t *layer = model->layers + layer_index;
        size_t extra = 0U;

        if (layer->type == QW35_LAYER_FULL_ATTENTION) {
            const qw35_full_attention_layer_t *full = &layer->full_attention;
            size_t q_proj_rows = 2U * full->num_heads * full->head_dim;
            size_t kv_rows = full->num_key_value_heads * full->head_dim;
            size_t attn_dim = full->num_heads * full->head_dim;
            size_t score_count = count;

            if (session->full_caches != NULL) {
                score_count += session->full_caches[layer_index].length;
            }
            extra =
                2U * count * full->rotary_dim * sizeof(float) +
                count * q_proj_rows * sizeof(float) +
                2U * count * kv_rows * sizeof(float) +
                count * attn_dim * sizeof(float) +
                score_count * sizeof(float) +
                7U * 64U;
        } else if (layer->type == QW35_LAYER_LINEAR_ATTENTION) {
            const qw35_linear_attention_layer_t *linear = &layer->linear_attention;
            size_t key_dim = linear->num_key_heads * linear->key_head_dim;
            size_t value_dim = linear->num_value_heads * linear->value_head_dim;
            size_t proj_qkvz_rows = 2U * key_dim + 2U * value_dim;
            size_t proj_ba_rows = 2U * linear->num_value_heads;
            size_t conv_dim = 2U * key_dim + value_dim;

            extra =
                count * proj_qkvz_rows * sizeof(float) +
                count * proj_ba_rows * sizeof(float) +
                2U * count * conv_dim * sizeof(float) +
                count * value_dim * sizeof(float) +
                2U * linear->value_head_dim * sizeof(float) +
                7U * 64U;
        }

        if (extra > peak_extra) {
            peak_extra = extra;
        }
    }

    return base_bytes + peak_extra;
}

static qw35_status_t qw35_model_require_session_buffers(
    const qw35_model_t *model, qw35_session_t *session) {
    size_t layer_count;

    if (model == NULL || session == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (session->last_logits_count != model->vocab_size) {
        float *new_logits = (float *)realloc(session->last_logits, model->vocab_size * sizeof(float));
        if (new_logits == NULL) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
        session->last_logits = new_logits;
        session->last_logits_count = model->vocab_size;
    }

    layer_count = model->config.num_hidden_layers;
    if (layer_count == 0U) {
        return QW35_OK;
    }

    if (session->full_caches == NULL) {
        session->full_caches = (qw35_kv_cache_t *)calloc(layer_count, sizeof(qw35_kv_cache_t));
        if (session->full_caches == NULL) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }
    if (session->linear_caches == NULL) {
        session->linear_caches = (qw35_linear_cache_t *)calloc(layer_count, sizeof(qw35_linear_cache_t));
        if (session->linear_caches == NULL) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    return QW35_OK;
}

static qw35_status_t qw35_model_load_layer(
    const qw35_pack_file_t *pack,
    const qw35_model_t *model,
    size_t layer_index,
    qw35_decoder_layer_t *layer) {
    char name[64];
    size_t hidden_size = model->hidden_size;
    size_t intermediate_size = model->config.intermediate_size;

    if (snprintf(name, sizeof(name), "layers.%zu.attn_norm.weight", layer_index) < 0 ||
        qw35_model_require_tensor(pack, name, hidden_size, &layer->attn_norm_weight) != QW35_OK ||
        snprintf(name, sizeof(name), "layers.%zu.mlp_norm.weight", layer_index) < 0 ||
        qw35_model_require_tensor(pack, name, hidden_size, &layer->mlp_norm_weight) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    layer->type = model->config.layer_types[layer_index];
    layer->mlp.input_dim = hidden_size;
    layer->mlp.hidden_dim = intermediate_size;
    layer->mlp.output_dim = hidden_size;
    if (snprintf(name, sizeof(name), "layers.%zu.mlp.gate_proj", layer_index) < 0 ||
        qw35_model_require_tensor(pack, name, intermediate_size * hidden_size, &layer->mlp.gate_proj) != QW35_OK ||
        snprintf(name, sizeof(name), "layers.%zu.mlp.up_proj", layer_index) < 0 ||
        qw35_model_require_tensor(pack, name, intermediate_size * hidden_size, &layer->mlp.up_proj) != QW35_OK ||
        snprintf(name, sizeof(name), "layers.%zu.mlp.down_proj", layer_index) < 0 ||
        qw35_model_require_tensor(pack, name, hidden_size * intermediate_size, &layer->mlp.down_proj) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (layer->type == QW35_LAYER_FULL_ATTENTION) {
        qw35_full_attention_layer_t *full = &layer->full_attention;
        size_t q_proj_rows = 2U * model->config.num_attention_heads * model->config.head_dim;
        size_t kv_rows = model->config.num_key_value_heads * model->config.head_dim;
        size_t rotary_dim = qw35_model_rotary_dim(model);

        memset(full, 0, sizeof(*full));
        full->hidden_size = hidden_size;
        full->num_heads = model->config.num_attention_heads;
        full->num_key_value_heads = model->config.num_key_value_heads;
        full->head_dim = model->config.head_dim;
        full->rotary_dim = rotary_dim;
        if (snprintf(name, sizeof(name), "layers.%zu.full.q_proj", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, q_proj_rows * hidden_size, &full->q_proj) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.full.k_proj", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, kv_rows * hidden_size, &full->k_proj) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.full.v_proj", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, kv_rows * hidden_size, &full->v_proj) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.full.o_proj", layer_index) < 0 ||
            qw35_model_require_tensor(
                pack,
                name,
                hidden_size * model->config.num_attention_heads * model->config.head_dim,
                &full->o_proj) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.full.q_norm.weight", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, model->config.head_dim, &full->q_norm_weight) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.full.k_norm.weight", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, model->config.head_dim, &full->k_norm_weight) != QW35_OK) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
        return QW35_OK;
    }

    if (layer->type == QW35_LAYER_LINEAR_ATTENTION) {
        qw35_linear_attention_layer_t *linear = &layer->linear_attention;
        size_t key_dim = model->config.linear_num_key_heads * model->config.linear_key_head_dim;
        size_t value_dim = model->config.linear_num_value_heads * model->config.linear_value_head_dim;
        size_t proj_qkvz_rows = key_dim * 2U + value_dim * 2U;
        size_t proj_ba_rows = model->config.linear_num_value_heads * 2U;
        size_t conv_dim = key_dim * 2U + value_dim;

        memset(linear, 0, sizeof(*linear));
        linear->hidden_size = hidden_size;
        linear->num_key_heads = model->config.linear_num_key_heads;
        linear->num_value_heads = model->config.linear_num_value_heads;
        linear->key_head_dim = model->config.linear_key_head_dim;
        linear->value_head_dim = model->config.linear_value_head_dim;
        linear->conv_kernel_size = model->config.linear_conv_kernel_dim;
        if (snprintf(name, sizeof(name), "layers.%zu.linear.in_proj_qkvz", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, proj_qkvz_rows * hidden_size, &linear->in_proj_qkvz) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.linear.in_proj_ba", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, proj_ba_rows * hidden_size, &linear->in_proj_ba) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.linear.conv1d_weight", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, conv_dim * linear->conv_kernel_size, &linear->conv1d_weight) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.linear.dt_bias", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, model->config.linear_num_value_heads, &linear->dt_bias) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.linear.a_log", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, model->config.linear_num_value_heads, &linear->a_log) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.linear.norm_weight", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, model->config.linear_value_head_dim, &linear->norm_weight) != QW35_OK ||
            snprintf(name, sizeof(name), "layers.%zu.linear.out_proj", layer_index) < 0 ||
            qw35_model_require_tensor(pack, name, hidden_size * value_dim, &linear->out_proj) != QW35_OK) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
        return QW35_OK;
    }

    return QW35_ERR_INVALID_ARGUMENT;
}

static qw35_status_t qw35_model_load_pack(
    const char *path,
    qw35_model_t *model,
    qw35_tokenizer_t *tokenizer) {
    qw35_pack_file_t pack = {0};
    const qw35_pack_section_t *metadata_section;
    const qw35_pack_section_t *tokenizer_section;
    const qw35_pack_metadata_t *metadata;
    size_t layer_index;

    if (qw35_pack_load(path, &pack) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    metadata_section = qw35_pack_find_section(&pack, QW35_PACK_SECTION_METADATA);
    tokenizer_section = qw35_pack_find_section(&pack, QW35_PACK_SECTION_TOKENIZER);
    metadata = (const qw35_pack_metadata_t *)qw35_pack_section_data(&pack, metadata_section);
    if (metadata == NULL || tokenizer_section == NULL || tokenizer_section->size == 0U) {
        qw35_pack_close(&pack);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    qw35_pack_metadata_to_config(metadata, &model->config);
    model->vocab_size = model->config.vocab_size;
    model->hidden_size = model->config.hidden_size;
    if (qw35_model_require_tensor(
            &pack,
            "embedding",
            model->vocab_size * model->hidden_size,
            &model->embedding) != QW35_OK) {
        qw35_pack_close(&pack);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (qw35_model_require_tensor(
            &pack,
            "lm_head",
            model->vocab_size * model->hidden_size,
            &model->lm_head) != QW35_OK) {
        if (model->config.tie_word_embeddings) {
            model->lm_head = model->embedding;
        } else {
            qw35_pack_close(&pack);
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    if (qw35_model_require_tensor(
            &pack,
            "final_norm.weight",
            model->hidden_size,
            &model->final_norm_weight) != QW35_OK) {
        model->final_norm_weight = NULL;
    }

    if (model->config.num_hidden_layers > 0U) {
        model->layers = (qw35_decoder_layer_t *)calloc(
            model->config.num_hidden_layers, sizeof(qw35_decoder_layer_t));
        if (model->layers == NULL) {
            qw35_pack_close(&pack);
            return QW35_ERR_INVALID_ARGUMENT;
        }
        for (layer_index = 0; layer_index < model->config.num_hidden_layers; ++layer_index) {
            if (qw35_model_load_layer(&pack, model, layer_index, model->layers + layer_index) != QW35_OK) {
                qw35_pack_close(&pack);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }
    }

    if (qw35_tokenizer_load_blob(
            qw35_pack_section_data(&pack, tokenizer_section),
            (size_t)tokenizer_section->size,
            tokenizer) != QW35_OK) {
        qw35_pack_close(&pack);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    model->pack = pack;
    return QW35_OK;
}

qw35_status_t qw35_model_load(
    const char *path,
    qw35_model_t *model,
    qw35_tokenizer_t *tokenizer) {
    if (path == NULL || model == NULL || tokenizer == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(model, 0, sizeof(*model));
    memset(tokenizer, 0, sizeof(*tokenizer));
    qw35_backend_init_ref(&model->backend);
    return qw35_model_load_pack(path, model, tokenizer);
}

qw35_status_t qw35_model_forward(
    const qw35_model_t *model,
    qw35_session_t *session,
    const int *ids,
    size_t count) {
    float *hidden = NULL;
    float *norm_buf = NULL;
    float *work_buf = NULL;
    float *rope_cos = NULL;
    float *rope_sin = NULL;
    float *final_hidden = NULL;
    size_t hidden_size;
    size_t layer_index;
    size_t token;

    if (model == NULL || session == NULL || ids == NULL || count == 0U ||
        model->embedding == NULL || model->lm_head == NULL ||
        model->backend.ops.gemv_f32 == NULL || model->backend.ops.rmsnorm_f32 == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_model_require_session_buffers(model, session) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    hidden_size = model->hidden_size;
    qw35_arena_reset(&session->arena, 0U);
    if (qw35_arena_reserve(
            &session->arena,
            qw35_model_workspace_requirement(model, session, count),
            64U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    hidden = (float *)qw35_arena_alloc_zero(&session->arena, count * hidden_size, sizeof(float), 64U);
    norm_buf = (float *)qw35_arena_alloc_zero(&session->arena, count * hidden_size, sizeof(float), 64U);
    work_buf = (float *)qw35_arena_alloc_zero(&session->arena, count * hidden_size, sizeof(float), 64U);
    final_hidden = (float *)qw35_arena_alloc_zero(&session->arena, hidden_size, sizeof(float), 64U);
    if (hidden == NULL || norm_buf == NULL || work_buf == NULL || final_hidden == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (token = 0; token < count; ++token) {
        if (ids[token] < 0 || (size_t)ids[token] >= model->vocab_size) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
        memcpy(
            hidden + token * hidden_size,
            model->embedding + (size_t)ids[token] * hidden_size,
            hidden_size * sizeof(float));
    }

    for (layer_index = 0; layer_index < model->config.num_hidden_layers; ++layer_index) {
        qw35_decoder_layer_t *layer = model->layers + layer_index;
        double start_time = qw35_profile_now_seconds();
        for (token = 0; token < count; ++token) {
            if (model->backend.ops.rmsnorm_f32(
                    &model->backend,
                    hidden + token * hidden_size,
                    layer->attn_norm_weight,
                    hidden_size,
                    1e-6f,
                    norm_buf + token * hidden_size) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }
        qw35_model_profile_runtime(model, QW35_PROFILE_RUNTIME_LAYER_NORM, start_time);

        memset(work_buf, 0, count * hidden_size * sizeof(float));
        if (layer->type == QW35_LAYER_FULL_ATTENTION) {
            qw35_full_attention_layer_t full = layer->full_attention;

            full.seq_len = count;
            if (session->full_caches[layer_index].capacity == 0U &&
                qw35_kv_cache_init(
                    &session->full_caches[layer_index],
                    count,
                    full.num_key_value_heads,
                    full.head_dim) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }

            if (full.rotary_dim > 0U) {
                rope_cos = (float *)qw35_arena_alloc_zero(&session->arena, count * full.rotary_dim, sizeof(float), 64U);
                rope_sin = (float *)qw35_arena_alloc_zero(&session->arena, count * full.rotary_dim, sizeof(float), 64U);
                if (rope_cos == NULL || rope_sin == NULL) {
                    return QW35_ERR_INVALID_ARGUMENT;
                }
                qw35_model_build_rope(
                    session->position,
                    count,
                    full.rotary_dim,
                    model->config.rope_theta,
                    rope_cos,
                    rope_sin);
                full.cos = rope_cos;
                full.sin = rope_sin;
            }

            start_time = qw35_profile_now_seconds();
            if (qw35_full_attention_forward_ex(
                    &model->backend,
                    &session->arena,
                    &full,
                    &session->full_caches[layer_index],
                    norm_buf,
                    work_buf) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            qw35_model_profile_runtime(model, QW35_PROFILE_RUNTIME_FULL_ATTENTION, start_time);
            rope_cos = NULL;
            rope_sin = NULL;
        } else if (layer->type == QW35_LAYER_LINEAR_ATTENTION) {
            qw35_linear_attention_layer_t linear = layer->linear_attention;
            size_t conv_dim =
                linear.num_key_heads * linear.key_head_dim * 2U +
                linear.num_value_heads * linear.value_head_dim;

            linear.seq_len = count;
            if (session->linear_caches[layer_index].conv_state_count == 0U &&
                qw35_linear_cache_init(
                    &session->linear_caches[layer_index],
                    conv_dim,
                    linear.conv_kernel_size,
                    linear.num_value_heads,
                    linear.key_head_dim,
                    linear.value_head_dim) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            start_time = qw35_profile_now_seconds();
            if (qw35_linear_attention_forward_ex(
                    &model->backend,
                    &session->arena,
                    &linear,
                    &session->linear_caches[layer_index],
                    norm_buf,
                    work_buf) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            qw35_model_profile_runtime(model, QW35_PROFILE_RUNTIME_LINEAR_ATTENTION, start_time);
        } else {
            return QW35_ERR_INVALID_ARGUMENT;
        }

        for (token = 0; token < count * hidden_size; ++token) {
            hidden[token] += work_buf[token];
        }

        start_time = qw35_profile_now_seconds();
        for (token = 0; token < count; ++token) {
            if (model->backend.ops.rmsnorm_f32(
                    &model->backend,
                    hidden + token * hidden_size,
                    layer->mlp_norm_weight,
                    hidden_size,
                    1e-6f,
                    norm_buf + token * hidden_size) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }
        qw35_model_profile_runtime(model, QW35_PROFILE_RUNTIME_LAYER_NORM, start_time);
        start_time = qw35_profile_now_seconds();
        if (qw35_model_mlp_forward_batch(
                &model->backend,
                &session->arena,
                &layer->mlp,
                norm_buf,
                count,
                work_buf) != QW35_OK) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
        qw35_model_profile_runtime(model, QW35_PROFILE_RUNTIME_MLP, start_time);
        for (token = 0; token < count * hidden_size; ++token) {
            hidden[token] += work_buf[token];
        }
    }

    if (model->final_norm_weight != NULL) {
        double start_time = qw35_profile_now_seconds();
        if (model->backend.ops.rmsnorm_f32(
                &model->backend,
                hidden + (count - 1U) * hidden_size,
                model->final_norm_weight,
                hidden_size,
                1e-6f,
                final_hidden) != QW35_OK) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
        qw35_model_profile_runtime(model, QW35_PROFILE_RUNTIME_LAYER_NORM, start_time);
    } else {
        memcpy(final_hidden, hidden + (count - 1U) * hidden_size, hidden_size * sizeof(float));
    }

    qw35_model_compute_logits(model, final_hidden, session->last_logits);
    session->has_logits = 1;
    session->position += count;

    qw35_arena_reset(&session->arena, 0U);
    return QW35_OK;
}

void qw35_model_free(qw35_model_t *model) {
    if (model == NULL) {
        return;
    }
    qw35_backend_destroy(&model->backend);
    if (model->pack.storage_kind != QW35_PACK_STORAGE_NONE) {
        qw35_pack_close(&model->pack);
    } else {
        free((void *)model->embedding);
        free((void *)model->lm_head);
        free((void *)model->final_norm_weight);
    }
    free(model->layers);
    memset(model, 0, sizeof(*model));
}

int qw35_model_decode_next(const qw35_model_t *model, int token_id) {
    float *logits = NULL;
    int next_token;
    const float *hidden = NULL;
    float *normed = NULL;

    if (model == NULL || model->embedding == NULL || model->lm_head == NULL ||
        model->backend.ops.gemv_f32 == NULL ||
        token_id < 0 || (size_t)token_id >= model->vocab_size) {
        return -1;
    }

    hidden = model->embedding + (size_t)token_id * model->hidden_size;
    if (model->final_norm_weight != NULL) {
        normed = (float *)calloc(model->hidden_size, sizeof(float));
        if (normed == NULL ||
            model->backend.ops.rmsnorm_f32 == NULL ||
            model->backend.ops.rmsnorm_f32(
                &model->backend,
                hidden,
                model->final_norm_weight,
                model->hidden_size,
                1e-6f,
                normed) != QW35_OK) {
            free(normed);
            return -1;
        }
        hidden = normed;
    }

    logits = (float *)calloc(model->vocab_size, sizeof(float));
    if (logits == NULL) {
        free(normed);
        return -1;
    }
    qw35_model_compute_logits(model, hidden, logits);
    next_token = qw35_sample_greedy(logits, model->vocab_size);
    free(logits);
    free(normed);
    return next_token;
}
