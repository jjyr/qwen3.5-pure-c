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
    qw35_arena_t arena = {0};
    qw35_backend_t ref = {0};
    qw35_backend_t acc = {0};
    qw35_backend_t metal = {0};

    qw35_backend_init_ref(&ref);
    qw35_backend_init_accelerate(&acc);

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

    ref.ops.axpy_f32(&ref, 0.5f, a, ref_y, 3);
    acc.ops.axpy_f32(&acc, 0.5f, a, acc_y, 3);
    assert(nearly_equal(ref_y[0], 1.5f));
    assert(nearly_equal(ref_y[1], 2.0f));
    assert(nearly_equal(ref_y[2], 2.5f));
    assert(nearly_equal(acc_y[0], 1.5f));
    assert(nearly_equal(acc_y[1], 2.0f));
    assert(nearly_equal(acc_y[2], 2.5f));

    ref.ops.mul_f32(&ref, a, b, ref_mul, 3);
    acc.ops.mul_f32(&acc, a, b, acc_mul, 3);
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
        memset(metal_mlp_batch, 0, sizeof(metal_mlp_batch));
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
