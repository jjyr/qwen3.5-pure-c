#ifndef QW35_SAMPLER_H
#define QW35_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int qw35_sample_greedy(const float *logits, size_t n_vocab);
int qw35_sample_top_k_top_p(
    const float *logits, size_t n_vocab, int top_k, float top_p, uint64_t *rng_state);

#ifdef __cplusplus
}
#endif

#endif
