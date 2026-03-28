#include "qw35/model.h"

#include <assert.h>
#include <math.h>

int main(void) {
    const float gate_weight[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float up_weight[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float down_weight[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float input[2] = {1.0f, 2.0f};
    float output[2] = {0.0f, 0.0f};
    qw35_mlp_layer_t layer = {
        .input_dim = 2,
        .hidden_dim = 2,
        .output_dim = 2,
        .gate_proj = gate_weight,
        .up_proj = up_weight,
        .down_proj = down_weight,
    };

    assert(qw35_mlp_forward(&layer, input, output) == QW35_OK);
    assert(fabsf(output[0] - 0.7310586f) < 1e-5f);
    assert(fabsf(output[1] - 3.5231883f) < 1e-5f);
    return 0;
}
