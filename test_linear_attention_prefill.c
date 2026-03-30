#include "cache.h"
#include "model.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>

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
    const float input[4] = {
        1.0f, 1.0f,
        1.0f, 2.0f,
    };
    float output[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float metal_output[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qw35_linear_attention_layer_t layer = {
        .hidden_size = 2,
        .seq_len = 2,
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
    qw35_linear_cache_t cache = {0};
    qw35_linear_cache_t metal_cache = {0};
    qw35_arena_t metal_arena = {0};
    qw35_backend_t metal = {0};
    qw35_profile_t metal_profile = {0};

    assert(qw35_linear_cache_init(&cache, 3, 2, 1, 1, 1) == QW35_OK);
    assert(qw35_linear_attention_forward(&layer, &cache, input, output) == QW35_OK);
    assert(fabsf(output[0] - 0.7310586f) < 1e-5f);
    assert(fabsf(output[1] - 0.0f) < 1e-5f);
    assert(fabsf(output[2] - 1.7615942f) < 1e-5f);
    assert(fabsf(output[3] - 0.0f) < 1e-5f);

    if (qw35_backend_metal_available()) {
        assert(setenv("QW35_METAL_GEMM_NT", "1", 1) == 0);
        assert(qw35_backend_init_metal(&metal) == QW35_OK);
        qw35_profile_set_enabled(&metal_profile, 1);
        qw35_profile_set_phase(&metal_profile, QW35_PROFILE_PHASE_PREFILL);
        metal.profile = &metal_profile;
        assert(qw35_linear_cache_init(&metal_cache, 3, 2, 1, 1, 1) == QW35_OK);
        assert(qw35_linear_attention_forward_ex(&metal, &metal_arena, &layer, &metal_cache, input, metal_output) == QW35_OK);
        assert(fabsf(metal_output[0] - 0.7310586f) < 1e-4f);
        assert(fabsf(metal_output[1] - 0.0f) < 1e-4f);
        assert(fabsf(metal_output[2] - 1.7615942f) < 1e-4f);
        assert(fabsf(metal_output[3] - 0.0f) < 1e-4f);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_IN].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_SYNC].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_OUT].calls == 1U);
        qw35_backend_destroy(&metal);
        unsetenv("QW35_METAL_GEMM_NT");
    }

    qw35_linear_cache_free(&cache);
    qw35_linear_cache_free(&metal_cache);
    qw35_arena_free(&metal_arena);
    return 0;
}
