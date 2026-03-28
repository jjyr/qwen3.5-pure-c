#ifndef QW35_TOKENIZER_H
#define QW35_TOKENIZER_H

#include "qw35/qw35.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw35_tokenizer_s {
    uint32_t vocab_size;
    uint32_t merge_count;
    char **tokens;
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
void qw35_tokenizer_free(qw35_tokenizer_t *tok);

#ifdef __cplusplus
}
#endif

#endif
