#include "backend.h"
#include "session.h"

#include <assert.h>

int main(void) {
    qw35_session_t session = {0};
    qw35_session_backend_plan_t split_plan = {
        QW35_BACKEND_ACCELERATE,
        QW35_BACKEND_REF,
    };

    assert(qw35_session_open_with_backend_kind(
               "tests/fixtures/tiny_model.qw35",
               QW35_BACKEND_ACCELERATE,
               &session) == QW35_OK);
    assert(session.model.backend.kind == QW35_BACKEND_ACCELERATE);
    qw35_session_close(&session);
    if (qw35_backend_metal_available()) {
        assert(qw35_session_open_with_backend_kind(
                   "tests/fixtures/tiny_model.qw35",
                   QW35_BACKEND_METAL,
                   &session) == QW35_OK);
        assert(session.model.backend.kind == QW35_BACKEND_METAL);
        qw35_session_close(&session);
    }

    assert(qw35_session_open_with_backend_plan(
               "tests/fixtures/tiny_model.qw35",
               &split_plan,
               &session) == QW35_OK);
    assert(session.model.backend.kind == QW35_BACKEND_ACCELERATE);
    assert(qw35_session_set_phase_backend(&session, QW35_PROFILE_PHASE_PREFILL) == QW35_OK);
    assert(session.model.backend.kind == QW35_BACKEND_ACCELERATE);
    assert(qw35_session_set_phase_backend(&session, QW35_PROFILE_PHASE_DECODE) == QW35_OK);
    assert(session.model.backend.kind == QW35_BACKEND_REF);
    qw35_session_close(&session);

    assert(qw35_session_open_with_backend_kind(
               "tests/fixtures/tiny_model.qw35",
               QW35_BACKEND_REF,
               &session) == QW35_OK);
    assert(qw35_session_set_kv_cache_dtype(
               &session,
               QW35_KV_CACHE_DTYPE_BF16,
               QW35_KV_CACHE_DTYPE_F16) == QW35_OK);
    assert(session.kv_key_dtype == QW35_KV_CACHE_DTYPE_BF16);
    assert(session.kv_value_dtype == QW35_KV_CACHE_DTYPE_F16);
    assert(qw35_session_prefill_text(&session, "hello") == QW35_OK);
    assert(qw35_session_prepare_generation(&session, 1U) == QW35_OK);
    {
        int token = qw35_session_sample_next_token(&session);
        assert(token >= 0);
        assert(qw35_session_decode_token(&session, token) == QW35_OK);
        assert(session.has_last_token);
        assert(session.last_token == token);
    }
    qw35_session_close(&session);

    return 0;
}
