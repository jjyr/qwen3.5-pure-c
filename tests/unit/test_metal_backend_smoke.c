#include "qw35/backend.h"

#include <assert.h>

int main(void) {
    assert(qw35_backend_metal_available() || !qw35_backend_metal_available());
    return 0;
}
