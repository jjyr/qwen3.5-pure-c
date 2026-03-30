#include "backend.h"
#include "model.h"

#include <assert.h>
#include <math.h>
#include <string.h>

static int nearly_equal(float a, float b) {
    return fabsf(a - b) < 1e-5f;
}

int main(void) {
    const float x[6] = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
    };
    const float w[4] = {
        1.0f, 2.0f,
        3.0f, 4.0f,
    };
    const float a[3] = {1.0f, 2.0f, 3.0f};
    const float b[3] = {4.0f, 5.0f, 6.0f};
    const float gemv_x[2] = {1.0f, 2.0f};
    const float gemv_t_matrix[6] = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
    };
    const float gemv_t_x[3] = {1.0f, 2.0f, 3.0f};
    const float ger_x[2] = {1.0f, 2.0f};
    const float ger_y[3] = {3.0f, 4.0f, 5.0f};
    const float mixed_x[4] = {1.0f, -2.0f, 0.5f, 3.5f};
    const float mixed_y[4] = {-1.0f, 0.25f, 2.0f, -4.0f};
    const float weight[3] = {0.5f, 1.0f, -0.5f};
    const float logits[3] = {1.0f, 0.0f, -1.0f};
    float ref_out[6] = {0};
    float acc_out[6] = {0};
    float metal_out[6] = {0};
    float ref_y[3] = {1.0f, 1.0f, 1.0f};
    float acc_y[3] = {1.0f, 1.0f, 1.0f};
    float metal_y[3] = {1.0f, 1.0f, 1.0f};
    float ref_mul[3] = {0};
    float acc_mul[3] = {0};
    float ref_add[3] = {0};
    float acc_add[3] = {0};
    float metal_add[3] = {0};
    float ref_scale[3] = {0};
    float acc_scale[3] = {0};
    float ref_gemv_t[2] = {0};
    float acc_gemv_t[2] = {0};
    float metal_gemv_t[2] = {0};
    float ref_ger[6] = {0};
    float acc_ger[6] = {0};
    float metal_ger[6] = {0};
    float ref_norm[3] = {0};
    float acc_norm[3] = {0};
    float ref_softmax[3] = {0};
    float acc_softmax[3] = {0};
    float ref_half_axpy[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    float ref_bfloat_axpy[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    float acc_half_axpy[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    float acc_bfloat_axpy[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    const float mlp_input[8] = {
        1.0f, 2.0f,
        -1.0f, 0.5f,
        0.25f, -0.75f,
        3.0f, 1.5f,
    };
    const float mlp_gate[6] = {
        1.0f, 0.0f,
        0.5f, -1.0f,
        -0.25f, 0.75f,
    };
    const float mlp_up[6] = {
        0.5f, 1.0f,
        -1.0f, 0.25f,
        0.75f, -0.5f,
    };
    const float mlp_down[6] = {
        1.0f, -0.5f, 0.25f,
        -0.75f, 0.5f, 1.25f,
    };
    const float attn_q_proj[8] = {
        1.0f, -0.5f,
        0.25f, 0.75f,
        -1.0f, 0.5f,
        1.5f, 2.0f,
    };
    const float attn_k_proj[4] = {
        0.75f, -0.25f,
        -0.5f, 1.25f,
    };
    const float attn_v_proj[4] = {
        1.0f, 0.5f,
        -0.25f, 1.5f,
    };
    const float linear_in_proj_qkvz[8] = {
        0.5f, -1.0f,
        1.5f, 0.25f,
        -0.75f, 0.5f,
        0.0f, 2.0f,
    };
    const float linear_in_proj_ba[4] = {
        1.0f, -0.5f,
        0.25f, 1.25f,
    };
    qw35_mlp_layer_t mlp_layer = {
        .input_dim = 2,
        .hidden_dim = 3,
        .output_dim = 2,
        .gate_proj = mlp_gate,
        .up_proj = mlp_up,
        .down_proj = mlp_down,
    };
    float ref_mlp_batch[8] = {0};
    float metal_mlp_batch[8] = {0};
    float ref_q_gate[16] = {0};
    float ref_k_proj[8] = {0};
    float ref_v_proj[8] = {0};
    float metal_q_gate[16] = {0};
    float metal_k_proj[8] = {0};
    float metal_v_proj[8] = {0};
    float *metal_block_q_gate = NULL;
    float *metal_block_k_proj = NULL;
    float *metal_block_v_proj = NULL;
    float ref_linear_qkvz[16] = {0};
    float ref_linear_ba[8] = {0};
    float metal_linear_qkvz[16] = {0};
    float metal_linear_ba[8] = {0};
    qw35_arena_t arena = {0};
    qw35_backend_t ref = {0};
    qw35_backend_t acc = {0};
    qw35_backend_t metal = {0};
    qw35_profile_t metal_profile = {0};
    uint16_t mixed_y_f16[4];
    uint16_t mixed_y_bf16[4];
    uint16_t mixed_x_f16[4];
    uint16_t mixed_x_bf16[4];
    size_t i;

    qw35_backend_init_ref(&ref);
    qw35_backend_init_accelerate(&acc);
    for (i = 0; i < 4; ++i) {
        mixed_y_f16[i] = qw35_f32_to_f16(mixed_y[i]);
        mixed_y_bf16[i] = qw35_f32_to_bf16(mixed_y[i]);
        mixed_x_f16[i] = qw35_f32_to_f16(mixed_x[i]);
        mixed_x_bf16[i] = qw35_f32_to_bf16(mixed_x[i]);
    }

    ref.ops.gemm_f32_nt(&ref, x, w, ref_out, 3, 2, 2);
    acc.ops.gemm_f32_nt(&acc, x, w, acc_out, 3, 2, 2);
    assert(nearly_equal(ref_out[0], 5.0f));
    assert(nearly_equal(ref_out[1], 11.0f));
    assert(nearly_equal(ref_out[2], 11.0f));
    assert(nearly_equal(ref_out[3], 25.0f));
    assert(nearly_equal(ref_out[4], 17.0f));
    assert(nearly_equal(ref_out[5], 39.0f));
    assert(nearly_equal(acc_out[0], ref_out[0]));
    assert(nearly_equal(acc_out[1], ref_out[1]));
    assert(nearly_equal(acc_out[2], ref_out[2]));
    assert(nearly_equal(acc_out[3], ref_out[3]));
    assert(nearly_equal(acc_out[4], ref_out[4]));
    assert(nearly_equal(acc_out[5], ref_out[5]));
    if (qw35_backend_metal_available()) {
        assert(qw35_backend_init_metal(&metal) == QW35_OK);
        qw35_profile_set_enabled(&metal_profile, 1);
        qw35_profile_set_phase(&metal_profile, QW35_PROFILE_PHASE_PREFILL);
        metal.profile = &metal_profile;
        metal.ops.gemm_f32_nt(&metal, x, w, metal_out, 3, 2, 2);
        metal.ops.gemm_f32_nt(&metal, x, w, metal_out, 3, 2, 2);
        assert(nearly_equal(metal_out[0], ref_out[0]));
        assert(nearly_equal(metal_out[1], ref_out[1]));
        assert(nearly_equal(metal_out[2], ref_out[2]));
        assert(nearly_equal(metal_out[3], ref_out[3]));
        assert(nearly_equal(metal_out[4], ref_out[4]));
        assert(nearly_equal(metal_out[5], ref_out[5]));
        metal.ops.gemv_f32(&metal, w, gemv_x, metal_y, 2, 2);
        assert(nearly_equal(metal_y[0], 5.0f));
        assert(nearly_equal(metal_y[1], 11.0f));
    }

    assert(nearly_equal(ref.ops.dot_f32(&ref, a, b, 3), 32.0f));
    assert(nearly_equal(acc.ops.dot_f32(&acc, a, b, 3), 32.0f));
    assert(nearly_equal(
        ref.ops.dot_f16bf16_f32(&ref, mixed_x, mixed_y_f16, QW35_KV_CACHE_DTYPE_F16, 4),
        ref.ops.dot_f32(&ref, mixed_x, mixed_y, 4)));
    assert(nearly_equal(
        ref.ops.dot_f16bf16_f32(&ref, mixed_x, mixed_y_bf16, QW35_KV_CACHE_DTYPE_BF16, 4),
        ref.ops.dot_f32(&ref, mixed_x, mixed_y, 4)));
    assert(nearly_equal(
        acc.ops.dot_f16bf16_f32(&acc, mixed_x, mixed_y_f16, QW35_KV_CACHE_DTYPE_F16, 4),
        acc.ops.dot_f32(&acc, mixed_x, mixed_y, 4)));
    assert(nearly_equal(
        acc.ops.dot_f16bf16_f32(&acc, mixed_x, mixed_y_bf16, QW35_KV_CACHE_DTYPE_BF16, 4),
        acc.ops.dot_f32(&acc, mixed_x, mixed_y, 4)));

    ref.ops.axpy_f32(&ref, 0.5f, a, ref_y, 3);
    acc.ops.axpy_f32(&acc, 0.5f, a, acc_y, 3);
    assert(nearly_equal(ref_y[0], 1.5f));
    assert(nearly_equal(ref_y[1], 2.0f));
    assert(nearly_equal(ref_y[2], 2.5f));
    assert(nearly_equal(acc_y[0], 1.5f));
    assert(nearly_equal(acc_y[1], 2.0f));
    assert(nearly_equal(acc_y[2], 2.5f));
    ref.ops.axpy_f16bf16_f32(&ref, 0.25f, mixed_x_f16, QW35_KV_CACHE_DTYPE_F16, ref_half_axpy, 4);
    ref.ops.axpy_f16bf16_f32(&ref, 0.25f, mixed_x_bf16, QW35_KV_CACHE_DTYPE_BF16, ref_bfloat_axpy, 4);
    acc.ops.axpy_f16bf16_f32(&acc, 0.25f, mixed_x_f16, QW35_KV_CACHE_DTYPE_F16, acc_half_axpy, 4);
    acc.ops.axpy_f16bf16_f32(&acc, 0.25f, mixed_x_bf16, QW35_KV_CACHE_DTYPE_BF16, acc_bfloat_axpy, 4);
    for (i = 0; i < 4; ++i) {
        assert(nearly_equal(ref_half_axpy[i], 0.5f + 0.25f * mixed_x[i]));
        assert(nearly_equal(ref_bfloat_axpy[i], 0.5f + 0.25f * mixed_x[i]));
        assert(nearly_equal(acc_half_axpy[i], ref_half_axpy[i]));
        assert(nearly_equal(acc_bfloat_axpy[i], ref_bfloat_axpy[i]));
    }

    ref.ops.mul_f32(&ref, a, b, ref_mul, 3);
    acc.ops.mul_f32(&acc, a, b, acc_mul, 3);
    ref.ops.add_f32(&ref, a, b, ref_add, 3);
    acc.ops.add_f32(&acc, a, b, acc_add, 3);
    ref.ops.scale_f32(&ref, a, 0.5f, ref_scale, 3);
    acc.ops.scale_f32(&acc, a, 0.5f, acc_scale, 3);
    ref.ops.gemv_f32_transpose(&ref, gemv_t_matrix, gemv_t_x, ref_gemv_t, 3, 2);
    acc.ops.gemv_f32_transpose(&acc, gemv_t_matrix, gemv_t_x, acc_gemv_t, 3, 2);
    ref.ops.ger_f32(&ref, 0.5f, ger_x, ger_y, ref_ger, 2, 3);
    acc.ops.ger_f32(&acc, 0.5f, ger_x, ger_y, acc_ger, 2, 3);
    ref.ops.rmsnorm_f32(&ref, a, weight, 3, 1e-6f, ref_norm);
    acc.ops.rmsnorm_f32(&acc, a, weight, 3, 1e-6f, acc_norm);
    ref.ops.softmax_f32(&ref, logits, ref_softmax, 3);
    acc.ops.softmax_f32(&acc, logits, acc_softmax, 3);
    assert(qw35_mlp_forward_batch_ex(&ref, &arena, &mlp_layer, mlp_input, 4, ref_mlp_batch) == QW35_OK);

    assert(nearly_equal(ref_mul[0], acc_mul[0]));
    assert(nearly_equal(ref_mul[1], acc_mul[1]));
    assert(nearly_equal(ref_mul[2], acc_mul[2]));
    assert(nearly_equal(ref_add[0], 5.0f));
    assert(nearly_equal(ref_add[1], 7.0f));
    assert(nearly_equal(ref_add[2], 9.0f));
    assert(nearly_equal(acc_add[0], ref_add[0]));
    assert(nearly_equal(acc_add[1], ref_add[1]));
    assert(nearly_equal(acc_add[2], ref_add[2]));
    assert(nearly_equal(ref_scale[0], acc_scale[0]));
    assert(nearly_equal(ref_scale[1], acc_scale[1]));
    assert(nearly_equal(ref_scale[2], acc_scale[2]));
    assert(nearly_equal(ref_gemv_t[0], 22.0f));
    assert(nearly_equal(ref_gemv_t[1], 28.0f));
    assert(nearly_equal(acc_gemv_t[0], ref_gemv_t[0]));
    assert(nearly_equal(acc_gemv_t[1], ref_gemv_t[1]));
    assert(nearly_equal(ref_ger[0], 1.5f));
    assert(nearly_equal(ref_ger[1], 2.0f));
    assert(nearly_equal(ref_ger[2], 2.5f));
    assert(nearly_equal(ref_ger[3], 3.0f));
    assert(nearly_equal(ref_ger[4], 4.0f));
    assert(nearly_equal(ref_ger[5], 5.0f));
    assert(nearly_equal(acc_ger[0], ref_ger[0]));
    assert(nearly_equal(acc_ger[1], ref_ger[1]));
    assert(nearly_equal(acc_ger[2], ref_ger[2]));
    assert(nearly_equal(acc_ger[3], ref_ger[3]));
    assert(nearly_equal(acc_ger[4], ref_ger[4]));
    assert(nearly_equal(acc_ger[5], ref_ger[5]));
    assert(nearly_equal(ref_norm[0], acc_norm[0]));
    assert(nearly_equal(ref_norm[1], acc_norm[1]));
    assert(nearly_equal(ref_norm[2], acc_norm[2]));
    assert(nearly_equal(ref_softmax[0], acc_softmax[0]));
    assert(nearly_equal(ref_softmax[1], acc_softmax[1]));
    assert(nearly_equal(ref_softmax[2], acc_softmax[2]));
    if (qw35_backend_metal_available()) {
        metal.ops.add_f32(&metal, a, b, metal_add, 3);
        assert(nearly_equal(metal_add[0], ref_add[0]));
        assert(nearly_equal(metal_add[1], ref_add[1]));
        assert(nearly_equal(metal_add[2], ref_add[2]));
        memset(metal_mlp_batch, 0, sizeof(metal_mlp_batch));
        memset(&metal_profile, 0, sizeof(metal_profile));
        qw35_profile_set_enabled(&metal_profile, 1);
        qw35_profile_set_phase(&metal_profile, QW35_PROFILE_PHASE_PREFILL);
        metal.profile = &metal_profile;
        assert(qw35_backend_metal_mlp_prefill_batch(
                   &metal,
                   mlp_input,
                   4,
                   mlp_layer.input_dim,
                   mlp_layer.gate_proj,
                   mlp_layer.up_proj,
                   mlp_layer.hidden_dim,
                   mlp_layer.down_proj,
                   mlp_layer.output_dim,
                   metal_mlp_batch) == QW35_OK);
        for (size_t i = 0; i < 8; ++i) {
            assert(fabsf(metal_mlp_batch[i] - ref_mlp_batch[i]) < 1e-4f);
        }
        ref.ops.gemm_f32_nt(&ref, mlp_input, attn_q_proj, ref_q_gate, 4, 4, 2);
        ref.ops.gemm_f32_nt(&ref, mlp_input, attn_k_proj, ref_k_proj, 4, 2, 2);
        ref.ops.gemm_f32_nt(&ref, mlp_input, attn_v_proj, ref_v_proj, 4, 2, 2);
        memset(metal_q_gate, 0, sizeof(metal_q_gate));
        memset(metal_k_proj, 0, sizeof(metal_k_proj));
        memset(metal_v_proj, 0, sizeof(metal_v_proj));
        memset(&metal_profile, 0, sizeof(metal_profile));
        qw35_profile_set_enabled(&metal_profile, 1);
        qw35_profile_set_phase(&metal_profile, QW35_PROFILE_PHASE_PREFILL);
        metal.profile = &metal_profile;
        assert(qw35_backend_metal_full_attention_prefill_projections(
                   &metal,
                   mlp_input,
                   4,
                   2,
                   attn_q_proj,
                   4,
                   attn_k_proj,
                   attn_v_proj,
                   2,
                   metal_q_gate,
                   metal_k_proj,
                   metal_v_proj) == QW35_OK);
        for (size_t i = 0; i < 16; ++i) {
            assert(fabsf(metal_q_gate[i] - ref_q_gate[i]) < 1e-4f);
        }
        for (size_t i = 0; i < 8; ++i) {
            assert(fabsf(metal_k_proj[i] - ref_k_proj[i]) < 1e-4f);
            assert(fabsf(metal_v_proj[i] - ref_v_proj[i]) < 1e-4f);
        }
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_IN].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_SYNC].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_OUT].calls == 1U);
        assert(metal_profile.backend[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_BACKEND_GEMM_NT].calls == 3U);
        metal_block_q_gate = NULL;
        metal_block_k_proj = NULL;
        metal_block_v_proj = NULL;
        memset(&metal_profile, 0, sizeof(metal_profile));
        qw35_profile_set_enabled(&metal_profile, 1);
        qw35_profile_set_phase(&metal_profile, QW35_PROFILE_PHASE_PREFILL);
        metal.profile = &metal_profile;
        assert(qw35_backend_metal_full_attention_prefill_block(
                   &metal,
                   mlp_input,
                   4,
                   2,
                   attn_q_proj,
                   4,
                   attn_k_proj,
                   attn_v_proj,
                   2,
                   &metal_block_q_gate,
                   &metal_block_k_proj,
                   &metal_block_v_proj) == QW35_OK);
        assert(metal_block_q_gate != NULL);
        assert(metal_block_k_proj != NULL);
        assert(metal_block_v_proj != NULL);
        for (size_t i = 0; i < 16; ++i) {
            assert(fabsf(metal_block_q_gate[i] - ref_q_gate[i]) < 1e-4f);
        }
        for (size_t i = 0; i < 8; ++i) {
            assert(fabsf(metal_block_k_proj[i] - ref_k_proj[i]) < 1e-4f);
            assert(fabsf(metal_block_v_proj[i] - ref_v_proj[i]) < 1e-4f);
        }
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_IN].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_SYNC].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_OUT].calls == 0U);
        assert(metal_profile.backend[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_BACKEND_GEMM_NT].calls == 3U);
        ref.ops.gemm_f32_nt(&ref, mlp_input, linear_in_proj_qkvz, ref_linear_qkvz, 4, 4, 2);
        ref.ops.gemm_f32_nt(&ref, mlp_input, linear_in_proj_ba, ref_linear_ba, 4, 2, 2);
        memset(metal_linear_qkvz, 0, sizeof(metal_linear_qkvz));
        memset(metal_linear_ba, 0, sizeof(metal_linear_ba));
        memset(&metal_profile, 0, sizeof(metal_profile));
        qw35_profile_set_enabled(&metal_profile, 1);
        qw35_profile_set_phase(&metal_profile, QW35_PROFILE_PHASE_PREFILL);
        metal.profile = &metal_profile;
        assert(qw35_backend_metal_linear_attention_prefill_projections(
                   &metal,
                   mlp_input,
                   4,
                   2,
                   linear_in_proj_qkvz,
                   4,
                   linear_in_proj_ba,
                   2,
                   metal_linear_qkvz,
                   metal_linear_ba) == QW35_OK);
        for (size_t i = 0; i < 16; ++i) {
            assert(fabsf(metal_linear_qkvz[i] - ref_linear_qkvz[i]) < 1e-4f);
        }
        for (size_t i = 0; i < 8; ++i) {
            assert(fabsf(metal_linear_ba[i] - ref_linear_ba[i]) < 1e-4f);
        }
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_IN].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_SYNC].calls == 1U);
        assert(metal_profile.metal[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_METAL_COPY_OUT].calls == 1U);
        assert(metal_profile.backend[QW35_PROFILE_PHASE_PREFILL][QW35_PROFILE_BACKEND_GEMM_NT].calls == 2U);
        metal.ops.gemv_f32_transpose(&metal, gemv_t_matrix, gemv_t_x, metal_gemv_t, 3, 2);
        metal.ops.ger_f32(&metal, 0.5f, ger_x, ger_y, metal_ger, 2, 3);
        assert(nearly_equal(metal_gemv_t[0], ref_gemv_t[0]));
        assert(nearly_equal(metal_gemv_t[1], ref_gemv_t[1]));
        assert(nearly_equal(metal_ger[0], ref_ger[0]));
        assert(nearly_equal(metal_ger[1], ref_ger[1]));
        assert(nearly_equal(metal_ger[2], ref_ger[2]));
        assert(nearly_equal(metal_ger[3], ref_ger[3]));
        assert(nearly_equal(metal_ger[4], ref_ger[4]));
        assert(nearly_equal(metal_ger[5], ref_ger[5]));
        qw35_backend_destroy(&metal);
    }
    qw35_arena_free(&arena);
    return 0;
}
