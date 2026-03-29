#include "backend.h"
#include "session.h"

#include <assert.h>

int main(void) {
    qw35_session_t session = {0};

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
    return 0;
}
