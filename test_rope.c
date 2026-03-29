#include "model.h"

#include <assert.h>
#include <math.h>

int main(void) {
    float q[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float k[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    const float cos[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float sin[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    assert(qw35_apply_rope_f32(q, k, cos, sin, 1, 4, 4) == QW35_OK);
    assert(fabsf(q[0] - (-3.0f)) < 1e-5f);
    assert(fabsf(q[1] - (-4.0f)) < 1e-5f);
    assert(fabsf(q[2] - 1.0f) < 1e-5f);
    assert(fabsf(q[3] - 2.0f) < 1e-5f);
    assert(fabsf(k[0] - (-7.0f)) < 1e-5f);
    assert(fabsf(k[1] - (-8.0f)) < 1e-5f);
    assert(fabsf(k[2] - 5.0f) < 1e-5f);
    assert(fabsf(k[3] - 6.0f) < 1e-5f);
    return 0;
}
