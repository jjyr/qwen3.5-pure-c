#include "tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct qw35_token_lookup_entry_s {
    char *text;
    uint32_t id;
} qw35_token_lookup_entry_t;

typedef struct qw35_token_merge_s {
    uint32_t left_id;
    uint32_t right_id;
    uint32_t merged_id;
    uint32_t rank;
} qw35_token_merge_t;

typedef struct qw35_token_special_s {
    uint32_t id;
    uint32_t skip_decode;
    char *text;
    size_t length;
} qw35_token_special_t;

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

static char *qw35_dup_buffer(const unsigned char *src, size_t len) {
    char *dst;

    dst = (char *)malloc(len + 1U);
    if (dst == NULL) {
        return NULL;
    }
    if (len > 0U) {
        memcpy(dst, src, len);
    }
    dst[len] = '\0';
    return dst;
}

static int qw35_base64_value(char ch) {
    if (ch >= 'A' && ch <= 'Z') {
        return ch - 'A';
    }
    if (ch >= 'a' && ch <= 'z') {
        return ch - 'a' + 26;
    }
    if (ch >= '0' && ch <= '9') {
        return ch - '0' + 52;
    }
    if (ch == '+') {
        return 62;
    }
    if (ch == '/') {
        return 63;
    }
    return -1;
}

static unsigned char *qw35_base64_decode(const char *src, size_t *out_len) {
    size_t src_len;
    unsigned char *dst;
    size_t dst_len;
    size_t i;
    size_t j = 0U;

    if (src == NULL || out_len == NULL) {
        return NULL;
    }

    src_len = strlen(src);
    if ((src_len % 4U) != 0U) {
        return NULL;
    }

    dst_len = (src_len / 4U) * 3U;
    if (src_len >= 1U && src[src_len - 1U] == '=') {
        --dst_len;
    }
    if (src_len >= 2U && src[src_len - 2U] == '=') {
        --dst_len;
    }

    dst = (unsigned char *)calloc(dst_len + 1U, sizeof(unsigned char));
    if (dst == NULL) {
        return NULL;
    }

    for (i = 0U; i < src_len; i += 4U) {
        int a = qw35_base64_value(src[i]);
        int b = qw35_base64_value(src[i + 1U]);
        int c = src[i + 2U] == '=' ? 0 : qw35_base64_value(src[i + 2U]);
        int d = src[i + 3U] == '=' ? 0 : qw35_base64_value(src[i + 3U]);
        unsigned int triple;

        if (a < 0 || b < 0 || (src[i + 2U] != '=' && c < 0) || (src[i + 3U] != '=' && d < 0)) {
            free(dst);
            return NULL;
        }

        triple = ((unsigned int)a << 18U) |
                 ((unsigned int)b << 12U) |
                 ((unsigned int)c << 6U) |
                 (unsigned int)d;

        if (j < dst_len) {
            dst[j++] = (unsigned char)((triple >> 16U) & 0xFFU);
        }
        if (j < dst_len) {
            dst[j++] = (unsigned char)((triple >> 8U) & 0xFFU);
        }
        if (j < dst_len) {
            dst[j++] = (unsigned char)(triple & 0xFFU);
        }
    }

    *out_len = dst_len;
    return dst;
}

static size_t qw35_utf8_encode(uint32_t codepoint, char out[5]) {
    if (codepoint <= 0x7FU) {
        out[0] = (char)codepoint;
        out[1] = '\0';
        return 1U;
    }
    if (codepoint <= 0x7FFU) {
        out[0] = (char)(0xC0U | (codepoint >> 6U));
        out[1] = (char)(0x80U | (codepoint & 0x3FU));
        out[2] = '\0';
        return 2U;
    }
    if (codepoint <= 0xFFFFU) {
        out[0] = (char)(0xE0U | (codepoint >> 12U));
        out[1] = (char)(0x80U | ((codepoint >> 6U) & 0x3FU));
        out[2] = (char)(0x80U | (codepoint & 0x3FU));
        out[3] = '\0';
        return 3U;
    }

    out[0] = (char)(0xF0U | (codepoint >> 18U));
    out[1] = (char)(0x80U | ((codepoint >> 12U) & 0x3FU));
    out[2] = (char)(0x80U | ((codepoint >> 6U) & 0x3FU));
    out[3] = (char)(0x80U | (codepoint & 0x3FU));
    out[4] = '\0';
    return 4U;
}

static size_t qw35_utf8_decode_one(const unsigned char *src, size_t len, uint32_t *out_codepoint) {
    if (src == NULL || len == 0U || out_codepoint == NULL) {
        return 0U;
    }

    if (src[0] < 0x80U) {
        *out_codepoint = src[0];
        return 1U;
    }
    if ((src[0] & 0xE0U) == 0xC0U && len >= 2U) {
        *out_codepoint = ((uint32_t)(src[0] & 0x1FU) << 6U) |
                         (uint32_t)(src[1] & 0x3FU);
        return 2U;
    }
    if ((src[0] & 0xF0U) == 0xE0U && len >= 3U) {
        *out_codepoint = ((uint32_t)(src[0] & 0x0FU) << 12U) |
                         ((uint32_t)(src[1] & 0x3FU) << 6U) |
                         (uint32_t)(src[2] & 0x3FU);
        return 3U;
    }
    if ((src[0] & 0xF8U) == 0xF0U && len >= 4U) {
        *out_codepoint = ((uint32_t)(src[0] & 0x07U) << 18U) |
                         ((uint32_t)(src[1] & 0x3FU) << 12U) |
                         ((uint32_t)(src[2] & 0x3FU) << 6U) |
                         (uint32_t)(src[3] & 0x3FU);
        return 4U;
    }

    *out_codepoint = src[0];
    return 1U;
}

static void qw35_build_byte_codepoints(uint32_t codepoints[256]) {
    int used[256] = {0};
    uint32_t extra = 256U;
    int i;

    for (i = '!'; i <= '~'; ++i) {
        used[i] = 1;
        codepoints[i] = (uint32_t)i;
    }
    for (i = 0xA1; i <= 0xAC; ++i) {
        used[i] = 1;
        codepoints[i] = (uint32_t)i;
    }
    for (i = 0xAE; i <= 0xFF; ++i) {
        used[i] = 1;
        codepoints[i] = (uint32_t)i;
    }
    for (i = 0; i < 256; ++i) {
        if (!used[i]) {
            codepoints[i] = extra++;
        }
    }
}

static int qw35_lookup_compare(const void *lhs, const void *rhs) {
    const qw35_token_lookup_entry_t *left = (const qw35_token_lookup_entry_t *)lhs;
    const qw35_token_lookup_entry_t *right = (const qw35_token_lookup_entry_t *)rhs;
    int cmp = strcmp(left->text, right->text);

    if (cmp != 0) {
        return cmp;
    }
    if (left->id < right->id) {
        return -1;
    }
    if (left->id > right->id) {
        return 1;
    }
    return 0;
}

static int qw35_lookup_compare_text_only(const void *lhs, const void *rhs) {
    const qw35_token_lookup_entry_t *left = (const qw35_token_lookup_entry_t *)lhs;
    const qw35_token_lookup_entry_t *right = (const qw35_token_lookup_entry_t *)rhs;
    return strcmp(left->text, right->text);
}

static int qw35_merge_compare(const void *lhs, const void *rhs) {
    const qw35_token_merge_t *left = (const qw35_token_merge_t *)lhs;
    const qw35_token_merge_t *right = (const qw35_token_merge_t *)rhs;

    if (left->left_id < right->left_id) {
        return -1;
    }
    if (left->left_id > right->left_id) {
        return 1;
    }
    if (left->right_id < right->right_id) {
        return -1;
    }
    if (left->right_id > right->right_id) {
        return 1;
    }
    return 0;
}

static int qw35_special_length_compare(const void *lhs, const void *rhs) {
    const qw35_token_special_t *left = (const qw35_token_special_t *)lhs;
    const qw35_token_special_t *right = (const qw35_token_special_t *)rhs;

    if (left->length > right->length) {
        return -1;
    }
    if (left->length < right->length) {
        return 1;
    }
    if (left->id < right->id) {
        return -1;
    }
    if (left->id > right->id) {
        return 1;
    }
    return 0;
}

static const qw35_token_merge_t *qw35_find_merge(
    const qw35_tokenizer_t *tok,
    uint32_t left_id,
    uint32_t right_id) {
    qw35_token_merge_t key;

    if (tok == NULL || tok->merges == NULL || tok->merge_count == 0U) {
        return NULL;
    }

    key.left_id = left_id;
    key.right_id = right_id;
    key.merged_id = 0U;
    key.rank = 0U;
    return (const qw35_token_merge_t *)bsearch(
        &key,
        tok->merges,
        tok->merge_count,
        sizeof(qw35_token_merge_t),
        qw35_merge_compare);
}

static qw35_status_t qw35_tokenizer_build_lookup(qw35_tokenizer_t *tok) {
    size_t i;
    size_t count = 0U;

    if (tok == NULL || tok->tokens == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    tok->lookup_entries = (qw35_token_lookup_entry_t *)calloc(
        tok->vocab_size,
        sizeof(qw35_token_lookup_entry_t));
    if (tok->lookup_entries == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (i = 0U; i < tok->vocab_size; ++i) {
        if (tok->tokens[i] == NULL) {
            continue;
        }
        tok->lookup_entries[count].text = tok->tokens[i];
        tok->lookup_entries[count].id = (uint32_t)i;
        ++count;
    }

    qsort(tok->lookup_entries, count, sizeof(qw35_token_lookup_entry_t), qw35_lookup_compare);
    return QW35_OK;
}

static qw35_status_t qw35_tokenizer_build_byte_tables(qw35_tokenizer_t *tok) {
    uint32_t codepoints[256];
    size_t i;

    if (tok == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (i = 0U; i < 256U; ++i) {
        tok->byte_token_ids[i] = -1;
    }
    for (i = 0U; i < 512U; ++i) {
        tok->byte_decoder[i] = -1;
    }

    qw35_build_byte_codepoints(codepoints);
    for (i = 0U; i < 256U; ++i) {
        char utf8[5];
        size_t utf8_len = qw35_utf8_encode(codepoints[i], utf8);
        int token_id;

        (void)utf8_len;
        token_id = qw35_tokenizer_find_token_id(tok, utf8);
        if (token_id < 0) {
            continue;
        }
        tok->byte_token_ids[i] = token_id;
        if (codepoints[i] < 512U) {
            tok->byte_decoder[codepoints[i]] = (int)i;
        }
    }

    return QW35_OK;
}

static qw35_status_t qw35_tokenizer_finalize(qw35_tokenizer_t *tok) {
    if (tok == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_tokenizer_build_lookup(tok) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (tok->merge_count > 0U && tok->merges != NULL) {
        qsort(tok->merges, tok->merge_count, sizeof(qw35_token_merge_t), qw35_merge_compare);
    }
    if (tok->special_count > 0U && tok->specials != NULL) {
        qsort(tok->specials, tok->special_count, sizeof(qw35_token_special_t), qw35_special_length_compare);
    }
    if (tok->format_kind == 2U && qw35_tokenizer_build_byte_tables(tok) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    return QW35_OK;
}

static qw35_status_t qw35_tokenizer_parse_legacy(char *text, qw35_tokenizer_t *out) {
    char *saveptr = NULL;
    char *line = NULL;
    uint32_t i;

    memset(out, 0, sizeof(*out));
    out->format_kind = 1U;

    line = strtok_r(text, "\n", &saveptr);
    if (line == NULL || strcmp(line, "QW35TOK1") != 0) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    line = strtok_r(NULL, "\n", &saveptr);
    if (line == NULL || sscanf(line, "vocab_size %u", &out->vocab_size) != 1) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    line = strtok_r(NULL, "\n", &saveptr);
    if (line == NULL || sscanf(line, "merge_count %u", &out->merge_count) != 1) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    out->tokens = (char **)calloc(out->vocab_size, sizeof(char *));
    out->token_lens = (size_t *)calloc(out->vocab_size, sizeof(size_t));
    if (out->tokens == NULL || out->token_lens == NULL) {
        qw35_tokenizer_free(out);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    while ((line = strtok_r(NULL, "\n", &saveptr)) != NULL) {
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
            qw35_tokenizer_free(out);
            return QW35_ERR_INVALID_ARGUMENT;
        }

        out->tokens[id] = qw35_dup_string(tab);
        if (out->tokens[id] == NULL) {
            qw35_tokenizer_free(out);
            return QW35_ERR_INVALID_ARGUMENT;
        }
        out->token_lens[id] = strlen(out->tokens[id]);
    }

    for (i = 0; i < out->vocab_size; ++i) {
        if (out->tokens[i] == NULL) {
            out->tokens[i] = qw35_dup_string("");
            if (out->tokens[i] == NULL) {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            out->token_lens[i] = 0U;
        }
    }

    return qw35_tokenizer_finalize(out);
}

static qw35_status_t qw35_tokenizer_parse_tok2(char *text, qw35_tokenizer_t *out) {
    char *saveptr = NULL;
    char *line = NULL;
    size_t token_count = 0U;
    size_t merge_count = 0U;
    size_t special_count = 0U;

    memset(out, 0, sizeof(*out));
    out->format_kind = 2U;

    line = strtok_r(text, "\n", &saveptr);
    if (line == NULL || strcmp(line, "QW35TOK2") != 0) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    line = strtok_r(NULL, "\n", &saveptr);
    if (line == NULL || sscanf(line, "vocab_size %u", &out->vocab_size) != 1) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    line = strtok_r(NULL, "\n", &saveptr);
    if (line == NULL || sscanf(line, "merge_count %u", &out->merge_count) != 1) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    line = strtok_r(NULL, "\n", &saveptr);
    if (line == NULL || sscanf(line, "special_count %u", &out->special_count) != 1) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    out->tokens = (char **)calloc(out->vocab_size, sizeof(char *));
    out->token_lens = (size_t *)calloc(out->vocab_size, sizeof(size_t));
    out->skip_decode_flags = (uint8_t *)calloc(out->vocab_size, sizeof(uint8_t));
    out->merges = (qw35_token_merge_t *)calloc(out->merge_count, sizeof(qw35_token_merge_t));
    out->specials = (qw35_token_special_t *)calloc(out->special_count, sizeof(qw35_token_special_t));
    if (out->tokens == NULL || out->token_lens == NULL || out->skip_decode_flags == NULL ||
        (out->merge_count > 0U && out->merges == NULL) ||
        (out->special_count > 0U && out->specials == NULL)) {
        qw35_tokenizer_free(out);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    while ((line = strtok_r(NULL, "\n", &saveptr)) != NULL) {
        unsigned int id;

        qw35_strip_newline(line);
        if (strncmp(line, "token ", 6) == 0) {
            char *cursor = line + 6;
            char *id_end = NULL;
            char *encoded;
            unsigned char *decoded;
            size_t decoded_len = 0U;

            id = (unsigned int)strtoul(cursor, &id_end, 10);
            if (id_end == cursor || id >= out->vocab_size || id_end == NULL || *id_end != ' ') {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            encoded = id_end + 1;
            decoded = qw35_base64_decode(encoded, &decoded_len);
            if (decoded == NULL) {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }

            out->tokens[id] = qw35_dup_buffer(decoded, decoded_len);
            free(decoded);
            if (out->tokens[id] == NULL) {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            out->token_lens[id] = decoded_len;
            ++token_count;
            continue;
        }

        if (strncmp(line, "special ", 8) == 0) {
            char *cursor = line + 8;
            char *id_end = NULL;
            char *skip_end = NULL;
            char *encoded;
            unsigned int skip_decode;
            unsigned char *decoded;
            size_t decoded_len = 0U;

            id = (unsigned int)strtoul(cursor, &id_end, 10);
            if (id_end == cursor || id_end == NULL || *id_end != ' ') {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            skip_decode = (unsigned int)strtoul(id_end + 1, &skip_end, 10);
            if (skip_end == id_end + 1 || skip_end == NULL || *skip_end != ' ') {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            encoded = skip_end + 1;
            decoded = qw35_base64_decode(encoded, &decoded_len);
            if (decoded == NULL || special_count >= out->special_count || id >= out->vocab_size) {
                free(decoded);
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }

            out->specials[special_count].id = id;
            out->specials[special_count].skip_decode = skip_decode != 0U;
            out->specials[special_count].text = qw35_dup_buffer(decoded, decoded_len);
            out->specials[special_count].length = decoded_len;
            free(decoded);
            if (out->specials[special_count].text == NULL) {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            out->skip_decode_flags[id] = (uint8_t)(skip_decode != 0U);
            ++special_count;
            continue;
        }

        if (strncmp(line, "merge ", 6) == 0) {
            qw35_token_merge_t merge = {0};

            if (merge_count >= out->merge_count ||
                sscanf(
                    line + 6,
                    "%u %u %u %u",
                    &merge.rank,
                    &merge.left_id,
                    &merge.right_id,
                    &merge.merged_id) != 4 ||
                merge.left_id >= out->vocab_size ||
                merge.right_id >= out->vocab_size ||
                merge.merged_id >= out->vocab_size) {
                qw35_tokenizer_free(out);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            out->merges[merge_count++] = merge;
            continue;
        }
    }

    if (token_count != out->vocab_size || merge_count != out->merge_count || special_count != out->special_count) {
        qw35_tokenizer_free(out);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    return qw35_tokenizer_finalize(out);
}

static qw35_status_t qw35_tokenizer_parse_text(char *text, qw35_tokenizer_t *out) {
    if (text == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (strncmp(text, "QW35TOK1\n", 9) == 0) {
        return qw35_tokenizer_parse_legacy(text, out);
    }
    if (strncmp(text, "QW35TOK2\n", 9) == 0) {
        return qw35_tokenizer_parse_tok2(text, out);
    }

    return QW35_ERR_INVALID_ARGUMENT;
}

qw35_status_t qw35_tokenizer_load_blob(
    const void *data,
    size_t size,
    qw35_tokenizer_t *out) {
    char *text;
    qw35_status_t status;

    if (data == NULL || size == 0U || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    text = (char *)calloc(size + 1U, sizeof(char));
    if (text == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    memcpy(text, data, size);
    status = qw35_tokenizer_parse_text(text, out);
    free(text);
    return status;
}

qw35_status_t qw35_tokenizer_load(const char *path, qw35_tokenizer_t *out) {
    FILE *fp;
    long size;
    char *data;
    qw35_status_t status;

    if (path == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    size = ftell(fp);
    if (size <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    data = (char *)calloc((size_t)size + 1U, sizeof(char));
    if (data == NULL) {
        fclose(fp);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (fread(data, (size_t)size, 1, fp) != 1) {
        fclose(fp);
        free(data);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    fclose(fp);

    status = qw35_tokenizer_parse_text(data, out);
    free(data);
    return status;
}

static int qw35_tokenizer_find_token_id_n(
    const qw35_tokenizer_t *tok,
    const char *piece,
    size_t piece_len) {
    qw35_token_lookup_entry_t key;
    char *buffer;
    const qw35_token_lookup_entry_t *found;

    if (tok == NULL || piece == NULL || tok->lookup_entries == NULL) {
        return -1;
    }

    buffer = (char *)malloc(piece_len + 1U);
    if (buffer == NULL) {
        return -1;
    }
    memcpy(buffer, piece, piece_len);
    buffer[piece_len] = '\0';

    key.text = buffer;
    key.id = 0U;
    found = (const qw35_token_lookup_entry_t *)bsearch(
        &key,
        tok->lookup_entries,
        tok->vocab_size,
        sizeof(qw35_token_lookup_entry_t),
        qw35_lookup_compare_text_only);
    free(buffer);
    return found == NULL ? -1 : (int)found->id;
}

int qw35_tokenizer_find_token_id(const qw35_tokenizer_t *tok, const char *piece) {
    if (piece == NULL) {
        return -1;
    }
    return qw35_tokenizer_find_token_id_n(tok, piece, strlen(piece));
}

int qw35_tokenizer_is_special_id(const qw35_tokenizer_t *tok, int token_id) {
    if (tok == NULL || token_id < 0 || (uint32_t)token_id >= tok->vocab_size || tok->skip_decode_flags == NULL) {
        return 0;
    }
    return tok->skip_decode_flags[token_id] != 0U;
}

static qw35_status_t qw35_tokenizer_encode_legacy(
    const qw35_tokenizer_t *tok,
    const char *text,
    int *out_ids,
    size_t out_capacity,
    size_t *out_count) {
    const char *cursor;
    char piece[1024];
    size_t piece_len;

    (void)tok;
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

        out_ids[*out_count] = qw35_tokenizer_find_token_id(tok, piece);
        if (out_ids[*out_count] < 0) {
            out_ids[*out_count] = 0;
        }
        ++(*out_count);
    }

    return QW35_OK;
}

static const qw35_token_special_t *qw35_tokenizer_match_special(
    const qw35_tokenizer_t *tok,
    const char *text,
    size_t remaining) {
    size_t i;

    if (tok == NULL || tok->specials == NULL) {
        return NULL;
    }

    for (i = 0U; i < tok->special_count; ++i) {
        const qw35_token_special_t *special = tok->specials + i;
        if (special->length <= remaining &&
            memcmp(text, special->text, special->length) == 0) {
            return special;
        }
    }

    return NULL;
}

static qw35_status_t qw35_tokenizer_encode_bpe_span(
    const qw35_tokenizer_t *tok,
    const unsigned char *span,
    size_t span_len,
    int *out_ids,
    size_t out_capacity,
    size_t *out_count) {
    uint32_t *pieces;
    size_t piece_count = span_len;
    size_t i;

    if (span_len == 0U) {
        return QW35_OK;
    }

    pieces = (uint32_t *)calloc(piece_count, sizeof(uint32_t));
    if (pieces == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (i = 0U; i < span_len; ++i) {
        int token_id = tok->byte_token_ids[span[i]];
        if (token_id < 0) {
            free(pieces);
            return QW35_ERR_INVALID_ARGUMENT;
        }
        pieces[i] = (uint32_t)token_id;
    }

    while (piece_count > 1U) {
        const qw35_token_merge_t *best_merge = NULL;
        size_t best_index = 0U;

        for (i = 0U; i + 1U < piece_count; ++i) {
            const qw35_token_merge_t *merge = qw35_find_merge(tok, pieces[i], pieces[i + 1U]);
            if (merge != NULL &&
                (best_merge == NULL || merge->rank < best_merge->rank)) {
                best_merge = merge;
                best_index = i;
            }
        }

        if (best_merge == NULL) {
            break;
        }

        pieces[best_index] = best_merge->merged_id;
        memmove(
            pieces + best_index + 1U,
            pieces + best_index + 2U,
            (piece_count - best_index - 2U) * sizeof(uint32_t));
        --piece_count;
    }

    if (*out_count + piece_count > out_capacity) {
        free(pieces);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    for (i = 0U; i < piece_count; ++i) {
        out_ids[*out_count + i] = (int)pieces[i];
    }
    *out_count += piece_count;

    free(pieces);
    return QW35_OK;
}

qw35_status_t qw35_tokenizer_encode(
    const qw35_tokenizer_t *tok,
    const char *text,
    int *out_ids,
    size_t out_capacity,
    size_t *out_count) {
    const char *cursor;
    size_t remaining;

    if (tok == NULL || text == NULL || out_ids == NULL || out_count == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (tok->format_kind != 2U) {
        return qw35_tokenizer_encode_legacy(tok, text, out_ids, out_capacity, out_count);
    }

    *out_count = 0U;
    cursor = text;
    remaining = strlen(text);
    while (remaining > 0U) {
        const qw35_token_special_t *special = qw35_tokenizer_match_special(tok, cursor, remaining);
        if (special != NULL) {
            if (*out_count >= out_capacity) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            out_ids[*out_count] = (int)special->id;
            ++(*out_count);
            cursor += special->length;
            remaining -= special->length;
            continue;
        }

        if (tok->byte_token_ids[(unsigned char)cursor[0]] < 0) {
            size_t piece_len = 0U;
            int token_id;

            if (isspace((unsigned char)cursor[0])) {
                do {
                    ++cursor;
                    --remaining;
                } while (remaining > 0U && isspace((unsigned char)cursor[0]));
                continue;
            }

            while (piece_len < remaining &&
                   !isspace((unsigned char)cursor[piece_len]) &&
                   qw35_tokenizer_match_special(tok, cursor + piece_len, remaining - piece_len) == NULL) {
                ++piece_len;
            }
            token_id = qw35_tokenizer_find_token_id_n(tok, cursor, piece_len);
            if (piece_len == 0U || token_id < 0 || *out_count >= out_capacity) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            out_ids[*out_count] = token_id;
            ++(*out_count);
            cursor += piece_len;
            remaining -= piece_len;
            continue;
        }

        {
            size_t span_len = 1U;
            while (span_len < remaining &&
                   qw35_tokenizer_match_special(tok, cursor + span_len, remaining - span_len) == NULL) {
                ++span_len;
            }
            if (qw35_tokenizer_encode_bpe_span(
                    tok,
                    (const unsigned char *)cursor,
                    span_len,
                    out_ids,
                    out_capacity,
                    out_count) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            cursor += span_len;
            remaining -= span_len;
        }
    }

    return QW35_OK;
}

qw35_status_t qw35_tokenizer_decode(
    const qw35_tokenizer_t *tok,
    const int *ids,
    size_t count,
    char *out_text,
    size_t out_capacity,
    size_t *out_size,
    int skip_special_tokens) {
    size_t i;
    size_t out_len = 0U;

    if (tok == NULL || ids == NULL || out_text == NULL || out_size == NULL || out_capacity == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (i = 0U; i < count; ++i) {
        uint32_t token_id = (uint32_t)ids[i];
        const unsigned char *cursor;
        size_t remaining;

        if (ids[i] < 0 || token_id >= tok->vocab_size || tok->tokens[token_id] == NULL) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
        if (skip_special_tokens && qw35_tokenizer_is_special_id(tok, ids[i])) {
            continue;
        }

        cursor = (const unsigned char *)tok->tokens[token_id];
        remaining = tok->token_lens[token_id];
        while (remaining > 0U) {
            uint32_t codepoint;
            size_t consumed = qw35_utf8_decode_one(cursor, remaining, &codepoint);
            if (consumed == 0U) {
                return QW35_ERR_INVALID_ARGUMENT;
            }

            if (codepoint < 512U && tok->byte_decoder[codepoint] >= 0) {
                if (out_len + 1U >= out_capacity) {
                    return QW35_ERR_INVALID_ARGUMENT;
                }
                out_text[out_len++] = (char)tok->byte_decoder[codepoint];
            } else {
                if (out_len + consumed >= out_capacity) {
                    return QW35_ERR_INVALID_ARGUMENT;
                }
                memcpy(out_text + out_len, cursor, consumed);
                out_len += consumed;
            }

            cursor += consumed;
            remaining -= consumed;
        }
    }

    if (out_len >= out_capacity) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    out_text[out_len] = '\0';
    *out_size = out_len;
    return QW35_OK;
}

void qw35_tokenizer_free(qw35_tokenizer_t *tok) {
    size_t i;

    if (tok == NULL) {
        return;
    }

    if (tok->tokens != NULL) {
        for (i = 0U; i < tok->vocab_size; ++i) {
            free(tok->tokens[i]);
        }
        free(tok->tokens);
    }
    if (tok->specials != NULL) {
        for (i = 0U; i < tok->special_count; ++i) {
            free(tok->specials[i].text);
        }
    }

    free(tok->token_lens);
    free(tok->lookup_entries);
    free(tok->merges);
    free(tok->specials);
    free(tok->skip_decode_flags);
    memset(tok, 0, sizeof(*tok));
}
