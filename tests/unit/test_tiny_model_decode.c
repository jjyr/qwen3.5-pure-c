#include "qw35/session.h"

#include <assert.h>

int main(void) {
    qw35_session_t session = {0};

    assert(qw35_session_open("tests/fixtures/tiny_model.qw35", &session) == QW35_OK);
    assert(qw35_session_prefill_text(&session, "hello") == QW35_OK);
    assert(qw35_session_decode_next(&session) == 2);
    qw35_session_close(&session);
    return 0;
}
