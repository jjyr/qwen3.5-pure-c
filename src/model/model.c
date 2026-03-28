#include "qw35/model.h"
#include "qw35/sampler.h"
#include "qw35/session.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static qw35_status_t qw35_parse_float_block(
    const char *line, const char *prefix, float *out, size_t expected_count) {
    const char *cursor = line + strlen(prefix);
    size_t count = 0;

    while (*cursor == ' ') {
        ++cursor;
    }

    if ((size_t)strtoul(cursor, (char **)&cursor, 10) != expected_count) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    while (count < expected_count) {
        while (*cursor == ' ') {
            ++cursor;
        }
        out[count++] = strtof(cursor, (char **)&cursor);
    }

    return QW35_OK;
}

static char *qw35_dup_string_model(const char *src) {
    size_t len = strlen(src);
    char *dst = (char *)malloc(len + 1U);
    if (dst == NULL) {
        return NULL;
    }
    memcpy(dst, src, len + 1U);
    return dst;
}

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

static void qw35_model_compute_logits(
    const qw35_model_t *model, const float *hidden, float *logits) {
    size_t vocab;

    for (vocab = 0; vocab < model->vocab_size; ++vocab) {
        const float *row = model->lm_head + vocab * model->hidden_size;
        float logit = 0.0f;
        size_t i;
        for (i = 0; i < model->hidden_size; ++i) {
            logit += row[i] * hidden[i];
        }
        logits[vocab] = logit;
    }
}

static void qw35_model_build_rope(
    size_t start_position,
    size_t seq_len,
    size_t rotary_dim,
    float *cos_out,
    float *sin_out) {
    size_t token;
    size_t pair;
    size_t pair_count = rotary_dim / 2U;

    for (token = 0; token < seq_len; ++token) {
        for (pair = 0; pair < pair_count; ++pair) {
            float inv_freq = powf(10000.0f, -(2.0f * (float)pair) / (float)rotary_dim);
            float angle = (float)(start_position + token) * inv_freq;
            cos_out[token * pair_count + pair] = cosf(angle);
            sin_out[token * pair_count + pair] = sinf(angle);
        }
    }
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

static qw35_status_t qw35_model_load_tiny_stream(
    FILE *fp,
    qw35_model_t *model,
    qw35_tokenizer_t *tokenizer) {
    char line[4096];

    if (fgets(line, sizeof(line), fp) == NULL || strncmp(line, "QW35TINY1", 9) != 0) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (sscanf(line, "vocab_size %zu", &model->vocab_size) == 1) {
            model->config.vocab_size = (uint32_t)model->vocab_size;
            continue;
        }
        if (sscanf(line, "hidden_size %zu", &model->hidden_size) == 1) {
            model->config.hidden_size = (uint32_t)model->hidden_size;
            continue;
        }
        if (strncmp(line, "embedding ", 10) == 0) {
            float *embedding = (float *)calloc(model->vocab_size * model->hidden_size, sizeof(float));
            if (embedding == NULL ||
                qw35_parse_float_block(line, "embedding", embedding, model->vocab_size * model->hidden_size) != QW35_OK) {
                free(embedding);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            model->embedding = embedding;
            continue;
        }
        if (strncmp(line, "lm_head ", 8) == 0) {
            float *lm_head = (float *)calloc(model->vocab_size * model->hidden_size, sizeof(float));
            if (lm_head == NULL ||
                qw35_parse_float_block(line, "lm_head", lm_head, model->vocab_size * model->hidden_size) != QW35_OK) {
                free(lm_head);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            model->lm_head = lm_head;
            continue;
        }
        if (strncmp(line, "token ", 6) == 0) {
            unsigned long id;
            char *tab = strchr(line, '\t');
            if (tokenizer->tokens == NULL) {
                tokenizer->vocab_size = (uint32_t)model->vocab_size;
                tokenizer->tokens = (char **)calloc(tokenizer->vocab_size, sizeof(char *));
                if (tokenizer->tokens == NULL) {
                    qw35_model_free(model);
                    return QW35_ERR_INVALID_ARGUMENT;
                }
            }
            if (tab == NULL) {
                qw35_tokenizer_free(tokenizer);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            *tab = '\0';
            id = strtoul(line + 6, NULL, 10);
            if (id >= model->vocab_size) {
                qw35_tokenizer_free(tokenizer);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            ++tab;
            tab[strcspn(tab, "\r\n")] = '\0';
            tokenizer->tokens[id] = qw35_dup_string_model(tab);
            if (tokenizer->tokens[id] == NULL) {
                qw35_tokenizer_free(tokenizer);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }
    }

    if (model->embedding == NULL || model->lm_head == NULL || tokenizer->tokens == NULL) {
        qw35_tokenizer_free(tokenizer);
        qw35_model_free(model);
        return QW35_ERR_INVALID_ARGUMENT;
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
            &model->embedding) != QW35_OK ||
        qw35_model_require_tensor(
            &pack,
            "lm_head",
            model->vocab_size * model->hidden_size,
            &model->lm_head) != QW35_OK) {
        qw35_pack_close(&pack);
        return QW35_ERR_INVALID_ARGUMENT;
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

qw35_status_t qw35_model_load_tiny(
    const char *path,
    qw35_model_t *model,
    qw35_tokenizer_t *tokenizer) {
    FILE *fp;
    qw35_pack_header_t header = {0};

    if (path == NULL || model == NULL || tokenizer == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(model, 0, sizeof(*model));
    memset(tokenizer, 0, sizeof(*tokenizer));

    if (qw35_pack_read_header(path, &header) == QW35_OK &&
        header.section_count >= 4U && header.tensor_count >= 2U) {
        return qw35_model_load_pack(path, model, tokenizer);
    }

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_model_load_tiny_stream(fp, model, tokenizer) != QW35_OK) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    fclose(fp);
    return QW35_OK;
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
        model->embedding == NULL || model->lm_head == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_model_require_session_buffers(model, session) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    hidden_size = model->hidden_size;
    hidden = (float *)calloc(count * hidden_size, sizeof(float));
    norm_buf = (float *)calloc(count * hidden_size, sizeof(float));
    work_buf = (float *)calloc(count * hidden_size, sizeof(float));
    final_hidden = (float *)calloc(hidden_size, sizeof(float));
    if (hidden == NULL || norm_buf == NULL || work_buf == NULL || final_hidden == NULL) {
        free(hidden);
        free(norm_buf);
        free(work_buf);
        free(final_hidden);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (token = 0; token < count; ++token) {
        if (ids[token] < 0 || (size_t)ids[token] >= model->vocab_size) {
            free(hidden);
            free(norm_buf);
            free(work_buf);
            free(final_hidden);
            return QW35_ERR_INVALID_ARGUMENT;
        }
        memcpy(
            hidden + token * hidden_size,
            model->embedding + (size_t)ids[token] * hidden_size,
            hidden_size * sizeof(float));
    }

    for (layer_index = 0; layer_index < model->config.num_hidden_layers; ++layer_index) {
        qw35_decoder_layer_t *layer = model->layers + layer_index;
        for (token = 0; token < count; ++token) {
            if (qw35_rmsnorm_f32(
                    hidden + token * hidden_size,
                    layer->attn_norm_weight,
                    hidden_size,
                    1e-6f,
                    norm_buf + token * hidden_size) != QW35_OK) {
                free(hidden);
                free(norm_buf);
                free(work_buf);
                free(final_hidden);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }

        memset(work_buf, 0, count * hidden_size * sizeof(float));
        if (layer->type == QW35_LAYER_FULL_ATTENTION) {
            qw35_full_attention_layer_t full = layer->full_attention;
            size_t rope_count = full.rotary_dim / 2U;

            full.seq_len = count;
            if (session->full_caches[layer_index].capacity == 0U &&
                qw35_kv_cache_init(
                    &session->full_caches[layer_index],
                    count,
                    full.num_key_value_heads,
                    full.head_dim) != QW35_OK) {
                free(hidden);
                free(norm_buf);
                free(work_buf);
                free(final_hidden);
                return QW35_ERR_INVALID_ARGUMENT;
            }

            if (rope_count > 0U) {
                rope_cos = (float *)calloc(count * rope_count, sizeof(float));
                rope_sin = (float *)calloc(count * rope_count, sizeof(float));
                if (rope_cos == NULL || rope_sin == NULL) {
                    free(hidden);
                    free(norm_buf);
                    free(work_buf);
                    free(final_hidden);
                    free(rope_cos);
                    free(rope_sin);
                    return QW35_ERR_INVALID_ARGUMENT;
                }
                qw35_model_build_rope(session->position, count, full.rotary_dim, rope_cos, rope_sin);
                full.cos = rope_cos;
                full.sin = rope_sin;
            }

            if (qw35_full_attention_forward(
                    &full,
                    &session->full_caches[layer_index],
                    norm_buf,
                    work_buf) != QW35_OK) {
                free(hidden);
                free(norm_buf);
                free(work_buf);
                free(final_hidden);
                free(rope_cos);
                free(rope_sin);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            free(rope_cos);
            free(rope_sin);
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
                free(hidden);
                free(norm_buf);
                free(work_buf);
                free(final_hidden);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            if (qw35_linear_attention_forward(
                    &linear,
                    &session->linear_caches[layer_index],
                    norm_buf,
                    work_buf) != QW35_OK) {
                free(hidden);
                free(norm_buf);
                free(work_buf);
                free(final_hidden);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        } else {
            free(hidden);
            free(norm_buf);
            free(work_buf);
            free(final_hidden);
            return QW35_ERR_INVALID_ARGUMENT;
        }

        for (token = 0; token < count * hidden_size; ++token) {
            hidden[token] += work_buf[token];
        }

        for (token = 0; token < count; ++token) {
            if (qw35_rmsnorm_f32(
                    hidden + token * hidden_size,
                    layer->mlp_norm_weight,
                    hidden_size,
                    1e-6f,
                    norm_buf + token * hidden_size) != QW35_OK ||
                qw35_mlp_forward(
                    &layer->mlp,
                    norm_buf + token * hidden_size,
                    work_buf + token * hidden_size) != QW35_OK) {
                free(hidden);
                free(norm_buf);
                free(work_buf);
                free(final_hidden);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }
        for (token = 0; token < count * hidden_size; ++token) {
            hidden[token] += work_buf[token];
        }
    }

    if (model->final_norm_weight != NULL) {
        if (qw35_rmsnorm_f32(
                hidden + (count - 1U) * hidden_size,
                model->final_norm_weight,
                hidden_size,
                1e-6f,
                final_hidden) != QW35_OK) {
            free(hidden);
            free(norm_buf);
            free(work_buf);
            free(final_hidden);
            return QW35_ERR_INVALID_ARGUMENT;
        }
    } else {
        memcpy(final_hidden, hidden + (count - 1U) * hidden_size, hidden_size * sizeof(float));
    }

    qw35_model_compute_logits(model, final_hidden, session->last_logits);
    session->has_logits = 1;
    session->position += count;

    free(hidden);
    free(norm_buf);
    free(work_buf);
    free(final_hidden);
    return QW35_OK;
}

void qw35_model_free(qw35_model_t *model) {
    if (model == NULL) {
        return;
    }
    if (model->pack.data != NULL) {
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
        token_id < 0 || (size_t)token_id >= model->vocab_size) {
        return -1;
    }

    hidden = model->embedding + (size_t)token_id * model->hidden_size;
    if (model->final_norm_weight != NULL) {
        normed = (float *)calloc(model->hidden_size, sizeof(float));
        if (normed == NULL ||
            qw35_rmsnorm_f32(hidden, model->final_norm_weight, model->hidden_size, 1e-6f, normed) != QW35_OK) {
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
