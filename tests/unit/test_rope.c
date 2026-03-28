#include "qw35/model.h"

#include <assert.h>
#include <math.h>

int main(void) {
    float q[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float k[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    const float cos[2] = {0.0f, 1.0f};
    const float sin[2] = {1.0f, 0.0f};

    assert(qw35_apply_rope_f32(q, k, cos, sin, 1, 4, 4) == QW35_OK);
    assert(fabsf(q[0] - (-2.0f)) < 1e-5f);
    assert(fabsf(q[1] - 1.0f) < 1e-5f);
    assert(fabsf(k[0] - (-6.0f)) < 1e-5f);
    assert(fabsf(k[1] - 5.0f) < 1e-5f);
    return 0;
}
