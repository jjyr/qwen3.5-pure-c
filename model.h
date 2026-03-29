#ifndef QW35_MODEL_H
#define QW35_MODEL_H

#include "arena.h"
#include "backend.h"
#include "cache.h"
#include "model_config.h"
#include "pack.h"
#include "qw35.h"
#include "tokenizer.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw35_session_s qw35_session_t;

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

typedef struct qw35_linear_attention_layer_s {
    size_t hidden_size;
    size_t seq_len;
    size_t num_key_heads;
    size_t num_value_heads;
    size_t key_head_dim;
    size_t value_head_dim;
    size_t conv_kernel_size;
    const float *in_proj_qkvz;
    const float *in_proj_ba;
    const float *conv1d_weight;
    const float *dt_bias;
    const float *a_log;
    const float *norm_weight;
    const float *out_proj;
} qw35_linear_attention_layer_t;

typedef struct qw35_decoder_layer_s {
    qw35_layer_type_t type;
    const float *attn_norm_weight;
    const float *mlp_norm_weight;
    qw35_full_attention_layer_t full_attention;
    qw35_linear_attention_layer_t linear_attention;
    qw35_mlp_layer_t mlp;
} qw35_decoder_layer_t;

typedef struct qw35_model_s {
    qw35_pack_file_t pack;
    qw35_backend_t backend;
    qw35_model_config_t config;
    size_t vocab_size;
    size_t hidden_size;
    const float *embedding;
    const float *final_norm_weight;
    const float *lm_head;
    qw35_decoder_layer_t *layers;
} qw35_model_t;

qw35_status_t qw35_rmsnorm_f32(
    const float *x, const float *weight, size_t n, float eps, float *out);
qw35_status_t qw35_apply_rope_f32(
    float *q, float *k, const float *cos, const float *sin,
    size_t num_heads, size_t head_dim, size_t rotary_dim);
qw35_status_t qw35_mlp_forward(
    const qw35_mlp_layer_t *layer, const float *input, float *output);
qw35_status_t qw35_mlp_forward_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_mlp_layer_t *layer,
    const float *input,
    float *output);
qw35_status_t qw35_mlp_forward_batch_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_mlp_layer_t *layer,
    const float *input,
    size_t count,
    float *output);
qw35_status_t qw35_full_attention_forward(
    const qw35_full_attention_layer_t *layer,
    qw35_kv_cache_t *cache,
    const float *input,
    float *output);
qw35_status_t qw35_full_attention_forward_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_full_attention_layer_t *layer,
    qw35_kv_cache_t *cache,
    const float *input,
    float *output);
qw35_status_t qw35_linear_attention_forward(
    const qw35_linear_attention_layer_t *layer,
    qw35_linear_cache_t *cache,
    const float *input,
    float *output);
qw35_status_t qw35_linear_attention_forward_ex(
    const qw35_backend_t *backend,
    qw35_arena_t *arena,
    const qw35_linear_attention_layer_t *layer,
    qw35_linear_cache_t *cache,
    const float *input,
    float *output);
qw35_status_t qw35_model_load(
    const char *path,
    qw35_model_t *model,
    qw35_tokenizer_t *tokenizer);
qw35_status_t qw35_model_forward(
    const qw35_model_t *model,
    qw35_session_t *session,
    const int *ids,
    size_t count);
void qw35_model_free(qw35_model_t *model);
int qw35_model_decode_next(const qw35_model_t *model, int token_id);

#ifdef __cplusplus
}
#endif

#endif
