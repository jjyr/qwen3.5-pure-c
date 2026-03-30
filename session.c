#include "session.h"
#include "sampler.h"

#include <stdlib.h>
#include <string.h>

static qw35_status_t qw35_session_reserve(qw35_session_t *session, size_t extra) {
    size_t needed;
    int *new_history;

    needed = session->history_len + extra;
    if (needed <= session->history_cap) {
        return QW35_OK;
    }

    session->history_cap = session->history_cap == 0U ? needed : session->history_cap;
    while (session->history_cap < needed) {
        session->history_cap *= 2U;
    }

    new_history = (int *)realloc(session->history_ids, session->history_cap * sizeof(int));
    if (new_history == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    session->history_ids = new_history;
    return QW35_OK;
}

static void qw35_session_bind_profiler(qw35_session_t *session) {
    if (session == NULL) {
        return;
    }
    session->model.backend.profile = &session->profile;
    qw35_backend_set_pack_mapping(
        &session->model.backend,
        session->model.pack.mapping_base,
        session->model.pack.mapping_size,
        session->model.pack.page_size);
}

static int qw35_session_backend_kind_supported(qw35_backend_kind_t backend_kind) {
    switch (backend_kind) {
        case QW35_BACKEND_REF:
            return 1;
        case QW35_BACKEND_ACCELERATE:
            return qw35_backend_accelerate_available() ? 1 : 0;
        case QW35_BACKEND_METAL:
            return qw35_backend_metal_available() ? 1 : 0;
        default:
            return 0;
    }
}

static qw35_status_t qw35_session_apply_backend_kind(
    qw35_session_t *session,
    qw35_backend_kind_t backend_kind) {
    qw35_backend_t next_backend = {0};

    if (session == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (!qw35_session_backend_kind_supported(backend_kind)) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (session->backend_ready && session->model.backend.kind == backend_kind) {
        qw35_session_bind_profiler(session);
        return QW35_OK;
    }

    switch (backend_kind) {
        case QW35_BACKEND_REF:
            qw35_backend_init_ref(&next_backend);
            break;
        case QW35_BACKEND_ACCELERATE:
            qw35_backend_init_accelerate(&next_backend);
            break;
        case QW35_BACKEND_METAL:
            if (qw35_backend_init_metal(&next_backend) != QW35_OK) {
                return QW35_ERR_INVALID_ARGUMENT;
            }
            break;
        default:
            return QW35_ERR_INVALID_ARGUMENT;
    }

    if (session->backend_ready) {
        qw35_backend_destroy(&session->model.backend);
    }
    session->model.backend = next_backend;
    session->backend_ready = 1;
    qw35_session_bind_profiler(session);
    return QW35_OK;
}

qw35_status_t qw35_session_open(const char *model_path, qw35_session_t *out) {
    return qw35_session_open_with_backend_kind(model_path, QW35_BACKEND_REF, out);
}

qw35_status_t qw35_session_open_with_backend_plan(
    const char *model_path,
    const qw35_session_backend_plan_t *backend_plan,
    qw35_session_t *out) {
    if (model_path == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (backend_plan == NULL ||
        !qw35_session_backend_kind_supported(backend_plan->prefill_kind) ||
        !qw35_session_backend_kind_supported(backend_plan->decode_kind)) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(out, 0, sizeof(*out));
    out->profile.phase = QW35_PROFILE_PHASE_NONE;
    out->backend_plan = *backend_plan;
    out->kv_key_dtype = QW35_KV_CACHE_DTYPE_F32;
    out->kv_value_dtype = QW35_KV_CACHE_DTYPE_F32;
    if (qw35_model_load(model_path, &out->model, &out->tokenizer) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (qw35_session_apply_backend_kind(out, backend_plan->prefill_kind) != QW35_OK) {
        qw35_session_close(out);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    return QW35_OK;
}

qw35_status_t qw35_session_open_with_backend_kind(
    const char *model_path,
    qw35_backend_kind_t backend_kind,
    qw35_session_t *out) {
    qw35_session_backend_plan_t backend_plan = {
        backend_kind,
        backend_kind,
    };

    return qw35_session_open_with_backend_plan(model_path, &backend_plan, out);
}

qw35_status_t qw35_session_set_phase_backend(
    qw35_session_t *session,
    qw35_profile_phase_t phase) {
    qw35_backend_kind_t backend_kind;

    if (session == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    switch (phase) {
        case QW35_PROFILE_PHASE_PREFILL:
            backend_kind = session->backend_plan.prefill_kind;
            break;
        case QW35_PROFILE_PHASE_DECODE:
            backend_kind = session->backend_plan.decode_kind;
            break;
        default:
            return QW35_ERR_INVALID_ARGUMENT;
    }

    return qw35_session_apply_backend_kind(session, backend_kind);
}

qw35_status_t qw35_session_set_kv_cache_dtype(
    qw35_session_t *session,
    qw35_kv_cache_dtype_t key_dtype,
    qw35_kv_cache_dtype_t value_dtype) {
    if (session == NULL ||
        qw35_kv_cache_dtype_size(key_dtype) == 0U ||
        qw35_kv_cache_dtype_size(value_dtype) == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (session->history_len != 0U || session->position != 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    session->kv_key_dtype = key_dtype;
    session->kv_value_dtype = value_dtype;
    return QW35_OK;
}

qw35_status_t qw35_session_prefill_ids(qw35_session_t *session, const int *ids, size_t count) {
    if (session == NULL || ids == NULL || count == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_session_reserve(session, count) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (qw35_session_set_phase_backend(session, QW35_PROFILE_PHASE_PREFILL) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    qw35_profile_set_phase(&session->profile, QW35_PROFILE_PHASE_PREFILL);
    if (qw35_model_forward(&session->model, session, ids, count) != QW35_OK) {
        qw35_profile_set_phase(&session->profile, QW35_PROFILE_PHASE_NONE);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    qw35_profile_set_phase(&session->profile, QW35_PROFILE_PHASE_NONE);

    memcpy(session->history_ids + session->history_len, ids, count * sizeof(int));
    session->history_len += count;
    session->last_token = ids[count - 1U];
    session->has_last_token = 1;
    return QW35_OK;
}

qw35_status_t qw35_session_prefill_text(qw35_session_t *session, const char *text) {
    int *ids = NULL;
    size_t count = 0U;
    size_t capacity;

    if (session == NULL || text == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    capacity = strlen(text) + 8U;
    if (capacity == 8U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    ids = (int *)calloc(capacity, sizeof(int));
    if (ids == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (qw35_tokenizer_encode(&session->tokenizer, text, ids, capacity, &count) != QW35_OK) {
        free(ids);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    {
        qw35_status_t status = qw35_session_prefill_ids(session, ids, count);
        free(ids);
        return status;
    }
}

qw35_status_t qw35_session_prepare_generation(qw35_session_t *session, size_t max_new_tokens) {
    size_t layer_index;

    if (session == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (max_new_tokens == 0U) {
        return QW35_OK;
    }
    if (qw35_session_reserve(session, max_new_tokens) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (session->full_caches == NULL) {
        return QW35_OK;
    }
    for (layer_index = 0; layer_index < session->model.config.num_hidden_layers; ++layer_index) {
        qw35_kv_cache_t *cache = session->full_caches + layer_index;
        if (cache->capacity > 0U &&
            qw35_kv_cache_reserve(cache, cache->length + max_new_tokens) != QW35_OK) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }
    return QW35_OK;
}

int qw35_session_sample_next_token(const qw35_session_t *session) {
    if (session == NULL || !session->has_logits) {
        return -1;
    }

    return qw35_sample_greedy(session->last_logits, session->last_logits_count);
}

qw35_status_t qw35_session_decode_token(qw35_session_t *session, int next_token) {
    if (session == NULL || !session->has_logits || next_token < 0) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (qw35_session_reserve(session, 1U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (qw35_session_set_phase_backend(session, QW35_PROFILE_PHASE_DECODE) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    qw35_profile_set_phase(&session->profile, QW35_PROFILE_PHASE_DECODE);
    if (qw35_model_forward(&session->model, session, &next_token, 1U) != QW35_OK) {
        qw35_profile_set_phase(&session->profile, QW35_PROFILE_PHASE_NONE);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    qw35_profile_set_phase(&session->profile, QW35_PROFILE_PHASE_NONE);

    session->history_ids[session->history_len++] = next_token;
    session->last_token = next_token;
    session->has_last_token = 1;
    return QW35_OK;
}

int qw35_session_decode_next(qw35_session_t *session) {
    int next_token = qw35_session_sample_next_token(session);

    if (next_token < 0) {
        return -1;
    }
    if (qw35_session_decode_token(session, next_token) != QW35_OK) {
        return -1;
    }
    return next_token;
}

void qw35_session_reset_profile(qw35_session_t *session) {
    if (session == NULL) {
        return;
    }
    qw35_profile_reset(&session->profile);
    qw35_session_bind_profiler(session);
}

void qw35_session_set_profiling(qw35_session_t *session, int enabled) {
    if (session == NULL) {
        return;
    }
    qw35_profile_set_enabled(&session->profile, enabled);
    qw35_session_bind_profiler(session);
}

const qw35_profile_t *qw35_session_profile(const qw35_session_t *session) {
    if (session == NULL) {
        return NULL;
    }
    return &session->profile;
}

void qw35_session_close(qw35_session_t *session) {
    size_t i;

    if (session == NULL) {
        return;
    }
    if (session->full_caches != NULL) {
        for (i = 0; i < session->model.config.num_hidden_layers; ++i) {
            qw35_kv_cache_free(&session->full_caches[i]);
        }
    }
    if (session->linear_caches != NULL) {
        for (i = 0; i < session->model.config.num_hidden_layers; ++i) {
            qw35_linear_cache_free(&session->linear_caches[i]);
        }
    }
    qw35_model_free(&session->model);
    qw35_tokenizer_free(&session->tokenizer);
    qw35_arena_free(&session->arena);
    free(session->full_caches);
    free(session->linear_caches);
    free(session->last_logits);
    free(session->history_ids);
    memset(session, 0, sizeof(*session));
}
