#include "qw35/tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void qw35_strip_newline(char *line) {
    size_t len = strlen(line);

    while (len > 0U && (line[len - 1U] == '\n' || line[len - 1U] == '\r')) {
        line[len - 1U] = '\0';
        --len;
    }
}

static char *qw35_dup_string(const char *src) {
    size_t len;
    char *dst;

    if (src == NULL) {
        return NULL;
    }

    len = strlen(src);
    dst = (char *)malloc(len + 1U);
    if (dst == NULL) {
        return NULL;
    }

    memcpy(dst, src, len + 1U);
    return dst;
}

static int qw35_find_token_id(const qw35_tokenizer_t *tok, const char *piece) {
    uint32_t i;

    for (i = 0; i < tok->vocab_size; ++i) {
        if (tok->tokens[i] != NULL && strcmp(tok->tokens[i], piece) == 0) {
            return (int)i;
        }
    }

    return 0;
}

qw35_status_t qw35_tokenizer_load(const char *path, qw35_tokenizer_t *out) {
    FILE *fp;
    char line[4096];
    uint32_t i;

    if (path == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(out, 0, sizeof(*out));

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (fgets(line, sizeof(line), fp) == NULL) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    qw35_strip_newline(line);
    if (strcmp(line, "QW35TOK1") != 0) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (fgets(line, sizeof(line), fp) == NULL ||
        sscanf(line, "vocab_size %u", &out->vocab_size) != 1) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (fgets(line, sizeof(line), fp) == NULL ||
        sscanf(line, "merge_count %u", &out->merge_count) != 1) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    out->tokens = (char **)calloc(out->vocab_size, sizeof(char *));
    if (out->tokens == NULL) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    while (fgets(line, sizeof(line), fp) != NULL) {
        char *tab;
        unsigned int id;

        qw35_strip_newline(line);
        tab = strchr(line, '\t');
        if (tab == NULL) {
            continue;
        }

        *tab = '\0';
        ++tab;
        id = (unsigned int)strtoul(line, NULL, 10);
        if (id >= out->vocab_size) {
            fclose(fp);
            qw35_tokenizer_free(out);
            return QW35_ERR_INVALID_ARGUMENT;
        }

        out->tokens[id] = qw35_dup_string(tab);
        if (out->tokens[id] == NULL) {
            fclose(fp);
            qw35_tokenizer_free(out);
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    fclose(fp);

    for (i = 0; i < out->vocab_size; ++i) {
        if (out->tokens[i] == NULL) {
            out->tokens[i] = qw35_dup_string("");
            if (out->tokens[i] == NULL) {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
        }
    }

    return QW35_OK;
}

qw35_status_t qw35_tokenizer_encode(
    const qw35_tokenizer_t *tok,
    const char *text,
    int *out_ids,
    size_t out_capacity,
    size_t *out_count) {
    const char *cursor;
    char piece[1024];
    size_t piece_len;

    if (tok == NULL || text == NULL || out_ids == NULL || out_count == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    *out_count = 0U;
    cursor = text;

    while (*cursor != '\0') {
        while (*cursor != '\0' && isspace((unsigned char)*cursor)) {
            ++cursor;
        }
        if (*cursor == '\0') {
            break;
        }

        piece_len = 0U;
        while (*cursor != '\0' && !isspace((unsigned char)*cursor)) {
            if (piece_len + 1U >= sizeof(piece)) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            piece[piece_len++] = *cursor++;
        }
        piece[piece_len] = '\0';

        if (*out_count >= out_capacity) {
            return QW35_ERR_INVALID_ARGUMENT;
        }

        out_ids[*out_count] = qw35_find_token_id(tok, piece);
        ++(*out_count);
    }

    return QW35_OK;
}

void qw35_tokenizer_free(qw35_tokenizer_t *tok) {
    uint32_t i;

    if (tok == NULL) {
        return;
    }

    if (tok->tokens != NULL) {
        for (i = 0; i < tok->vocab_size; ++i) {
            free(tok->tokens[i]);
        }
        free(tok->tokens);
    }

    memset(tok, 0, sizeof(*tok));
}
