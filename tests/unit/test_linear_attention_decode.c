#include "qw35/cache.h"
#include "qw35/model.h"

#include <assert.h>
#include <math.h>

int main(void) {
    const float in_proj_qkvz[8] = {
        1.0f, 0.0f,
        1.0f, 0.0f,
        0.0f, 1.0f,
        0.0f, 1.0f,
    };
    const float in_proj_ba[4] = {
        0.0f, 1.0f,
        0.0f, 0.0f,
    };
    const float conv1d_weight[6] = {
        0.0f, 1.0f,
        0.0f, 1.0f,
        0.0f, 1.0f,
    };
    const float dt_bias[1] = {0.0f};
    const float a_log[1] = {0.0f};
    const float norm_weight[1] = {1.0f};
    const float out_proj[2] = {
        1.0f,
        0.0f,
    };
    const float prefill_input[2] = {
        1.0f, 1.0f,
    };
    const float decode_input[2] = {
        1.0f, 2.0f,
    };
    float output[2] = {0.0f, 0.0f};
    qw35_linear_attention_layer_t prefill_layer = {
        .hidden_size = 2,
        .seq_len = 1,
        .num_key_heads = 1,
        .num_value_heads = 1,
        .key_head_dim = 1,
        .value_head_dim = 1,
        .conv_kernel_size = 2,
        .in_proj_qkvz = in_proj_qkvz,
        .in_proj_ba = in_proj_ba,
        .conv1d_weight = conv1d_weight,
        .dt_bias = dt_bias,
        .a_log = a_log,
        .norm_weight = norm_weight,
        .out_proj = out_proj,
    };
    qw35_linear_attention_layer_t decode_layer = prefill_layer;
    qw35_linear_cache_t cache = {0};

    assert(qw35_linear_cache_init(&cache, 3, 2, 1, 1, 1) == QW35_OK);
    assert(qw35_linear_attention_forward(&prefill_layer, &cache, prefill_input, output) == QW35_OK);
    output[0] = 0.0f;
    output[1] = 0.0f;
    assert(qw35_linear_attention_forward(&decode_layer, &cache, decode_input, output) == QW35_OK);
    assert(fabsf(output[0] - 1.7615942f) < 1e-5f);
    assert(fabsf(output[1] - 0.0f) < 1e-5f);

    qw35_linear_cache_free(&cache);
    return 0;
}
