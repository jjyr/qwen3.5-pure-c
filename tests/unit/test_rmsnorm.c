#include "qw35/model.h"

#include <assert.h>
#include <math.h>

int main(void) {
    const float input[2] = {1.0f, 2.0f};
    const float weight[2] = {0.0f, 0.0f};
    float output[2] = {0.0f, 0.0f};

    assert(qw35_rmsnorm_f32(input, weight, 2, 0.0f, output) == QW35_OK);
    assert(fabsf(output[0] - 0.63245553f) < 1e-5f);
    assert(fabsf(output[1] - 1.26491106f) < 1e-5f);
    return 0;
}
