#ifndef QW35_MODEL_CONFIG_H
#define QW35_MODEL_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qw35_layer_type_e {
    QW35_LAYER_LINEAR_ATTENTION = 0,
    QW35_LAYER_FULL_ATTENTION = 1,
} qw35_layer_type_t;

typedef struct qw35_model_config_s {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t linear_num_key_heads;
    uint32_t linear_num_value_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_value_head_dim;
    uint32_t linear_conv_kernel_dim;
    uint32_t full_attention_interval;
    uint32_t max_position_embeddings;
    float partial_rotary_factor;
    float rope_theta;
    bool tie_word_embeddings;
    bool attn_output_gate;
    bool mamba_ssm_fp32;
    qw35_layer_type_t layer_types[64];
} qw35_model_config_t;

void qw35_build_layer_schedule(qw35_model_config_t *cfg);
void qw35_init_qwen35_2b_text_config(qw35_model_config_t *cfg);

#ifdef __cplusplus
}
#endif

#endif
