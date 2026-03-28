#include "qw35/model_config.h"

#include <assert.h>

int main(void) {
    qw35_model_config_t cfg = {0};
    cfg.num_hidden_layers = 24;
    cfg.full_attention_interval = 4;

    qw35_build_layer_schedule(&cfg);

    assert(cfg.layer_types[0] == QW35_LAYER_LINEAR_ATTENTION);
    assert(cfg.layer_types[3] == QW35_LAYER_FULL_ATTENTION);
    assert(cfg.layer_types[23] == QW35_LAYER_FULL_ATTENTION);
    return 0;
}
