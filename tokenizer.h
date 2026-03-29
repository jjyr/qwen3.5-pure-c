#ifndef QW35_TOKENIZER_H
#define QW35_TOKENIZER_H

#include "qw35.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw35_tokenizer_s {
    uint32_t format_kind;
    uint32_t vocab_size;
    uint32_t merge_count;
    uint32_t special_count;
    char **tokens;
    size_t *token_lens;
    struct qw35_token_lookup_entry_s *lookup_entries;
    struct qw35_token_merge_s *merges;
    struct qw35_token_special_s *specials;
    uint8_t *skip_decode_flags;
    int byte_token_ids[256];
    int byte_decoder[512];
} qw35_tokenizer_t;

qw35_status_t qw35_tokenizer_load(const char *path, qw35_tokenizer_t *out);
qw35_status_t qw35_tokenizer_load_blob(
    const void *data, size_t size, qw35_tokenizer_t *out);
qw35_status_t qw35_tokenizer_encode(
    const qw35_tokenizer_t *tok,
    const char *text,
    int *out_ids,
    size_t out_capacity,
    size_t *out_count);
qw35_status_t qw35_tokenizer_decode(
    const qw35_tokenizer_t *tok,
    const int *ids,
    size_t count,
    char *out_text,
    size_t out_capacity,
    size_t *out_size,
    int skip_special_tokens);
int qw35_tokenizer_find_token_id(const qw35_tokenizer_t *tok, const char *piece);
int qw35_tokenizer_is_special_id(const qw35_tokenizer_t *tok, int token_id);
void qw35_tokenizer_free(qw35_tokenizer_t *tok);

#ifdef __cplusplus
}
#endif

#endif
