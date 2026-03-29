#include "session.h"

#include <assert.h>

int main(void) {
    int ids[8] = {1, 2, 1, 2, 1, 2, 1, 2};
    qw35_session_t session = {0};
    size_t i;

    assert(qw35_session_open_with_backend_kind(
               "tests/fixtures/tiny_model.qw35",
               QW35_BACKEND_ACCELERATE,
               &session) == QW35_OK);
    assert(qw35_session_prefill_ids(&session, ids, 8) == QW35_OK);
    assert(qw35_session_prepare_generation(&session, 64) == QW35_OK);
    assert(session.history_cap >= session.history_len + 64U);
    for (i = 0; i < session.model.config.num_hidden_layers; ++i) {
        if (session.full_caches != NULL && session.full_caches[i].capacity > 0U) {
            assert(session.full_caches[i].capacity >= session.full_caches[i].length + 64U);
        }
    }
    qw35_session_close(&session);
    return 0;
}
