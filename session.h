#ifndef QW35_SESSION_H
#define QW35_SESSION_H

#include "arena.h"
#include "model.h"
#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw35_session_s {
    qw35_model_t model;
    qw35_tokenizer_t tokenizer;
    qw35_kv_cache_t *full_caches;
    qw35_linear_cache_t *linear_caches;
    float *last_logits;
    size_t last_logits_count;
    qw35_arena_t arena;
    size_t position;
    int *history_ids;
    size_t history_len;
    size_t history_cap;
    int last_token;
    int has_last_token;
    int has_logits;
    qw35_profile_t profile;
} qw35_session_t;

qw35_status_t qw35_session_open(const char *model_path, qw35_session_t *out);
qw35_status_t qw35_session_open_with_backend_kind(
    const char *model_path,
    qw35_backend_kind_t backend_kind,
    qw35_session_t *out);
qw35_status_t qw35_session_prefill_ids(qw35_session_t *session, const int *ids, size_t count);
qw35_status_t qw35_session_prefill_text(qw35_session_t *session, const char *text);
qw35_status_t qw35_session_prepare_generation(qw35_session_t *session, size_t max_new_tokens);
int qw35_session_decode_next(qw35_session_t *session);
void qw35_session_reset_profile(qw35_session_t *session);
void qw35_session_set_profiling(qw35_session_t *session, int enabled);
const qw35_profile_t *qw35_session_profile(const qw35_session_t *session);
void qw35_session_close(qw35_session_t *session);

#ifdef __cplusplus
}
#endif

#endif
