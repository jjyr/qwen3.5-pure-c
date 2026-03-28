#ifndef QW35_MODEL_H
#define QW35_MODEL_H

#include "qw35/qw35.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw35_mlp_layer_s {
    size_t input_dim;
    size_t hidden_dim;
    size_t output_dim;
    const float *gate_proj;
    const float *up_proj;
    const float *down_proj;
} qw35_mlp_layer_t;

typedef struct qw35_full_attention_layer_s {
    size_t hidden_size;
    size_t seq_len;
    size_t num_heads;
    size_t num_key_value_heads;
    size_t head_dim;
    size_t rotary_dim;
    const float *q_proj;
    const float *k_proj;
    const float *v_proj;
    const float *o_proj;
    const float *q_norm_weight;
    const float *k_norm_weight;
    const float *cos;
    const float *sin;
} qw35_full_attention_layer_t;

qw35_status_t qw35_rmsnorm_f32(
    const float *x, const float *weight, size_t n, float eps, float *out);
qw35_status_t qw35_apply_rope_f32(
    float *q, float *k, const float *cos, const float *sin,
    size_t num_heads, size_t head_dim, size_t rotary_dim);
qw35_status_t qw35_mlp_forward(
    const qw35_mlp_layer_t *layer, const float *input, float *output);
qw35_status_t qw35_full_attention_forward(
    const qw35_full_attention_layer_t *layer,
    struct qw35_kv_cache_s *cache,
    const float *input,
    float *output);

#ifdef __cplusplus
}
#endif

#endif
