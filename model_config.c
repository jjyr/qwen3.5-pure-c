#include "model_config.h"

#include <string.h>

void qw35_build_layer_schedule(qw35_model_config_t *cfg) {
    uint32_t i;

    if (cfg == NULL || cfg->full_attention_interval == 0) {
        return;
    }

    for (i = 0; i < cfg->num_hidden_layers; ++i) {
        cfg->layer_types[i] = ((i + 1U) % cfg->full_attention_interval == 0U)
            ? QW35_LAYER_FULL_ATTENTION
            : QW35_LAYER_LINEAR_ATTENTION;
    }
}

void qw35_init_qwen35_2b_text_config(qw35_model_config_t *cfg) {
    if (cfg == NULL) {
        return;
    }

    memset(cfg, 0, sizeof(*cfg));
    cfg->vocab_size = 248320;
    cfg->hidden_size = 2048;
    cfg->intermediate_size = 6144;
    cfg->num_hidden_layers = 24;
    cfg->num_attention_heads = 8;
    cfg->num_key_value_heads = 2;
    cfg->head_dim = 256;
    cfg->linear_num_key_heads = 16;
    cfg->linear_num_value_heads = 16;
    cfg->linear_key_head_dim = 128;
    cfg->linear_value_head_dim = 128;
    cfg->linear_conv_kernel_dim = 4;
    cfg->full_attention_interval = 4;
    cfg->max_position_embeddings = 262144;
    cfg->partial_rotary_factor = 0.25f;
    cfg->rope_theta = 10000.0f;
    cfg->tie_word_embeddings = true;
    cfg->attn_output_gate = true;
    cfg->mamba_ssm_fp32 = true;

    qw35_build_layer_schedule(cfg);
}
