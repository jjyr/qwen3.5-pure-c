#include "qw35/backend.h"

#include <assert.h>

int main(void) {
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float y[4] = {0.5f, 0.5f, 0.5f, 0.5f};

    assert(qw35_ref_dot_f32(x, y, 4) == 5.0f);
    return 0;
}
