#include "qw35/tokenizer.h"

#include <assert.h>

int main(void) {
    qw35_tokenizer_t tok = {0};
    int ids[16] = {0};
    size_t n = 0;

    assert(qw35_tokenizer_load("tests/fixtures/tokenizer_toy.qw35tok", &tok) == QW35_OK);
    assert(qw35_tokenizer_encode(&tok, "hello world", ids, 16, &n) == QW35_OK);
    assert(n == 2);
    assert(ids[0] == 1);
    assert(ids[1] == 2);

    qw35_tokenizer_free(&tok);
    return 0;
}
