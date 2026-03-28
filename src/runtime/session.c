#include "qw35/session.h"

#include <string.h>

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

    session->last_token = ids[count - 1U];
    session->has_last_token = 1;
    return QW35_OK;
}

qw35_status_t qw35_session_prefill_text(qw35_session_t *session, const char *text) {
    int ids[64] = {0};
    size_t count = 0U;

    if (session == NULL || text == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_tokenizer_encode(&session->tokenizer, text, ids, 64, &count) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    return qw35_session_prefill_ids(session, ids, count);
}

int qw35_session_decode_next(qw35_session_t *session) {
    int next_token;

    if (session == NULL || !session->has_last_token) {
        return -1;
    }

    next_token = qw35_model_decode_next(&session->model, session->last_token);
    if (next_token >= 0) {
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
    memset(session, 0, sizeof(*session));
}
