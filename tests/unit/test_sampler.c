#include "qw35/sampler.h"

#include <assert.h>

int main(void) {
    const float logits[4] = {0.1f, 0.2f, 0.9f, 0.3f};

    assert(qw35_sample_greedy(logits, 4) == 2);
    return 0;
}
