#include "qw35/session.h"

#include <assert.h>

int main(void) {
    int ids[80];
    size_t i;
    qw35_session_t session = {0};

    for (i = 0; i < 80; ++i) {
        ids[i] = (i % 2 == 0) ? 1 : 2;
    }

    assert(qw35_session_open("tests/fixtures/tiny_model.qw35", &session) == QW35_OK);
    assert(qw35_session_prefill_ids(&session, ids, 80) == QW35_OK);
    assert(session.history_len == 80);
    assert(session.last_token == 2);
    qw35_session_close(&session);
    return 0;
}
