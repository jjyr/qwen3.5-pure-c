#include "qw35/session.h"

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

qw35_status_t qw35_session_open(const char *model_path, qw35_session_t *out) {
    if (model_path == NULL || out == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(out, 0, sizeof(*out));
    return qw35_model_load_tiny(model_path, &out->model, &out->tokenizer);
}

qw35_status_t qw35_session_prefill_ids(qw35_session_t *session, const int *ids, size_t count) {
    if (session == NULL || ids == NULL || count == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_session_reserve(session, count) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memcpy(session->history_ids + session->history_len, ids, count * sizeof(int));
    session->history_len += count;
    session->last_token = ids[count - 1U];
    session->has_last_token = 1;
    return QW35_OK;
}

qw35_status_t qw35_session_prefill_text(qw35_session_t *session, const char *text) {
    int *ids = NULL;
    size_t count = 0U;
    size_t capacity = 8U;
    const char *cursor;

    if (session == NULL || text == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    ids = (int *)calloc(capacity, sizeof(int));
    if (ids == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }
    cursor = text;
    while (*cursor != '\0') {
        while (*cursor != '\0' && (*cursor == ' ' || *cursor == '\t' || *cursor == '\n' || *cursor == '\r')) {
            ++cursor;
        }
        if (*cursor == '\0') {
            break;
        }
        while (*cursor != '\0' && *cursor != ' ' && *cursor != '\t' && *cursor != '\n' && *cursor != '\r') {
            ++cursor;
        }
        if (count == capacity) {
            int *new_ids;
            capacity *= 2U;
            new_ids = (int *)realloc(ids, capacity * sizeof(int));
            if (new_ids == NULL) {
                free(ids);
                return QW35_ERR_INVALID_ARGUMENT;
            }
            ids = new_ids;
        }
        ++count;
    }
    if (count == 0U) {
        free(ids);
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

int qw35_session_decode_next(qw35_session_t *session) {
    int next_token;

    if (session == NULL || !session->has_last_token) {
        return -1;
    }

    next_token = qw35_model_decode_next(&session->model, session->last_token);
    if (next_token >= 0) {
        if (qw35_session_reserve(session, 1U) == QW35_OK) {
            session->history_ids[session->history_len++] = next_token;
        }
        session->last_token = next_token;
    }
    return next_token;
}

void qw35_session_close(qw35_session_t *session) {
    if (session == NULL) {
        return;
    }
    qw35_model_free(&session->model);
    qw35_tokenizer_free(&session->tokenizer);
    free(session->history_ids);
    memset(session, 0, sizeof(*session));
}
