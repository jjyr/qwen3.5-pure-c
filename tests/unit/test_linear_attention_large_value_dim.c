#include "qw35/cache.h"
#include "qw35/model.h"

#include <assert.h>

int main(void) {
    float in_proj_qkvz[66] = {0.0f};
    float in_proj_ba[64] = {0.0f};
    float conv1d_weight[68] = {0.0f};
    float dt_bias[32] = {0.0f};
    float a_log[32] = {0.0f};
    float norm_weight[32];
    float out_proj[64] = {0.0f};
    float input[1] = {0.0f};
    float output[1] = {1.0f};
    qw35_linear_attention_layer_t layer = {
        .hidden_size = 1,
        .seq_len = 1,
        .num_key_heads = 1,
        .num_value_heads = 1,
        .key_head_dim = 1,
        .value_head_dim = 32,
        .conv_kernel_size = 2,
        .in_proj_qkvz = in_proj_qkvz,
        .in_proj_ba = in_proj_ba,
        .conv1d_weight = conv1d_weight,
        .dt_bias = dt_bias,
        .a_log = a_log,
        .norm_weight = norm_weight,
        .out_proj = out_proj,
    };
    qw35_linear_cache_t cache = {0};
    size_t i;

    for (i = 0; i < 32; ++i) {
        norm_weight[i] = 1.0f;
    }

    assert(qw35_linear_cache_init(&cache, 34, 2, 1, 1, 32) == QW35_OK);
    assert(qw35_linear_attention_forward(&layer, &cache, input, output) == QW35_OK);
    assert(output[0] == 0.0f);
    qw35_linear_cache_free(&cache);
    return 0;
}
