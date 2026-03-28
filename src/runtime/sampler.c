#include "qw35/sampler.h"

int qw35_sample_greedy(const float *logits, size_t n_vocab) {
    int best_index = -1;
    float best_value = 0.0f;
    size_t i;

    if (logits == 0 || n_vocab == 0U) {
        return -1;
    }

    for (i = 0; i < n_vocab; ++i) {
        if (best_index < 0 || logits[i] > best_value) {
            best_index = (int)i;
            best_value = logits[i];
        }
    }

    return best_index;
}

int qw35_sample_top_k_top_p(
    const float *logits, size_t n_vocab, int top_k, float top_p, uint64_t *rng_state) {
    (void)top_k;
    (void)top_p;
    (void)rng_state;
    return qw35_sample_greedy(logits, n_vocab);
}
