#include "cache.h"
#include "model.h"

#include <assert.h>
#include <math.h>

int main(void) {
    const float q_proj[8] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float k_proj[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float v_proj[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float o_proj[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float q_norm_weight[2] = {0.0f, 0.0f};
    const float k_norm_weight[2] = {0.0f, 0.0f};
    const float cos[2] = {1.0f, 0.0f};
    const float sin[2] = {0.0f, 1.0f};
    const float input[4] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    const float expected[4] = {
        0.7310586f, 0.0f,
        0.02790361f, 0.69026023f,
    };
    float output[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mixed_output[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qw35_full_attention_layer_t layer = {
        .hidden_size = 2,
        .seq_len = 2,
        .num_heads = 1,
        .num_key_value_heads = 1,
        .head_dim = 2,
        .rotary_dim = 2,
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .o_proj = o_proj,
        .q_norm_weight = q_norm_weight,
        .k_norm_weight = k_norm_weight,
        .cos = cos,
        .sin = sin,
    };
    qw35_kv_cache_t cache = {0};
    qw35_kv_cache_t mixed_cache = {0};

    assert(qw35_kv_cache_init(&cache, 4, 1, 2) == QW35_OK);
    assert(qw35_full_attention_forward(&layer, &cache, input, output) == QW35_OK);
    assert(fabsf(output[0] - expected[0]) < 1e-5f);
    assert(fabsf(output[1] - expected[1]) < 1e-5f);
    assert(fabsf(output[2] - expected[2]) < 1e-5f);
    assert(fabsf(output[3] - expected[3]) < 1e-5f);
    assert(cache.length == 2);

    assert(qw35_kv_cache_init_ex(
               &mixed_cache,
               4,
               1,
               2,
               QW35_KV_CACHE_DTYPE_BF16,
               QW35_KV_CACHE_DTYPE_F16) == QW35_OK);
    assert(qw35_full_attention_forward(&layer, &mixed_cache, input, mixed_output) == QW35_OK);
    assert(fabsf(mixed_output[0] - expected[0]) < 5e-3f);
    assert(fabsf(mixed_output[1] - expected[1]) < 5e-3f);
    assert(fabsf(mixed_output[2] - expected[2]) < 5e-3f);
    assert(fabsf(mixed_output[3] - expected[3]) < 5e-3f);
    assert(mixed_cache.length == 2);

    qw35_kv_cache_free(&cache);
    qw35_kv_cache_free(&mixed_cache);
    return 0;
}
