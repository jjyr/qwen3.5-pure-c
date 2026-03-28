#include "qw35/model.h"
#include "qw35/pack.h"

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
            continue;
        }
        if (sscanf(line, "hidden_size %zu", &model->hidden_size) == 1) {
            continue;
        }
        if (strncmp(line, "embedding ", 10) == 0) {
            model->embedding = (float *)calloc(model->vocab_size * model->hidden_size, sizeof(float));
            if (model->embedding == NULL ||
                qw35_parse_float_block(line, "embedding", model->embedding, model->vocab_size * model->hidden_size) != QW35_OK) {
                fclose(fp);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            continue;
        }
        if (strncmp(line, "lm_head ", 8) == 0) {
            model->lm_head = (float *)calloc(model->vocab_size * model->hidden_size, sizeof(float));
            if (model->lm_head == NULL ||
                qw35_parse_float_block(line, "lm_head", model->lm_head, model->vocab_size * model->hidden_size) != QW35_OK) {
                fclose(fp);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            continue;
        }
        if (strncmp(line, "token ", 6) == 0) {
            unsigned long id;
            char *tab = strchr(line, '\t');
            if (tokenizer->tokens == NULL) {
                tokenizer->vocab_size = (uint32_t)model->vocab_size;
                tokenizer->tokens = (char **)calloc(tokenizer->vocab_size, sizeof(char *));
                if (tokenizer->tokens == NULL) {
                    fclose(fp);
                    qw35_model_free(model);
                    return QW35_ERR_INVALID_ARGUMENT;
                }
            }
            if (tab == NULL) {
                fclose(fp);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            *tab = '\0';
            id = strtoul(line + 6, NULL, 10);
            if (id >= model->vocab_size) {
                fclose(fp);
                qw35_tokenizer_free(tokenizer);
                qw35_model_free(model);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            ++tab;
            tab[strcspn(tab, "\r\n")] = '\0';
            tokenizer->tokens[id] = qw35_dup_string_model(tab);
            if (tokenizer->tokens[id] == NULL) {
                fclose(fp);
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

qw35_status_t qw35_model_load_tiny(
    const char *path,
    qw35_model_t *model,
    qw35_tokenizer_t *tokenizer) {
    FILE *fp;
    qw35_pack_header_t header = {0};
    qw35_status_t status;

    if (path == NULL || model == NULL || tokenizer == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(model, 0, sizeof(*model));
    memset(tokenizer, 0, sizeof(*tokenizer));

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (fread(&header, sizeof(header), 1, fp) == 1 && header.magic == QW35_PACK_MAGIC) {
        status = qw35_model_load_tiny_stream(fp, model, tokenizer);
    } else {
        rewind(fp);
        status = qw35_model_load_tiny_stream(fp, model, tokenizer);
    }

    fclose(fp);
    return status;
}

void qw35_model_free(qw35_model_t *model) {
    if (model == NULL) {
        return;
    }
    free(model->embedding);
    free(model->lm_head);
    memset(model, 0, sizeof(*model));
}

int qw35_model_decode_next(const qw35_model_t *model, int token_id) {
    const float *hidden;
    float best = 0.0f;
    int best_id = 0;
    size_t vocab;

    if (model == NULL || model->embedding == NULL || model->lm_head == NULL ||
        token_id < 0 || (size_t)token_id >= model->vocab_size) {
        return -1;
    }

    hidden = model->embedding + (size_t)token_id * model->hidden_size;
    for (vocab = 0; vocab < model->vocab_size; ++vocab) {
        const float *row = model->lm_head + vocab * model->hidden_size;
        float logit = 0.0f;
        size_t i;
        for (i = 0; i < model->hidden_size; ++i) {
            logit += row[i] * hidden[i];
        }
        if (vocab == 0 || logit > best) {
            best = logit;
            best_id = (int)vocab;
        }
    }

    return best_id;
}
