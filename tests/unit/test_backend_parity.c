#include "qw35/backend.h"

#include <assert.h>

int main(void) {
    assert(qw35_backend_accelerate_available());
    assert(qw35_backend_parity_check() == QW35_OK);
    return 0;
}
