#include "tokenizer.h"

#include <assert.h>
#include <string.h>

int main(void) {
    qw35_tokenizer_t tok = {0};
    int ids[16] = {0};
    size_t n = 0;
    static const char tok2_blob[] =
        "QW35TOK2\n"
        "vocab_size 11\n"
        "merge_count 4\n"
        "special_count 2\n"
        "token 0 SA==\n"
        "token 1 ZQ==\n"
        "token 2 bA==\n"
        "token 3 bw==\n"
        "token 4 IQ==\n"
        "token 5 SGU=\n"
        "token 6 SGVs\n"
        "token 7 SGVsbA==\n"
        "token 8 SGVsbG8=\n"
        "token 9 PHxpbV9zdGFydHw+\n"
        "token 10 PHxpbV9lbmR8Pg==\n"
        "special 9 1 PHxpbV9zdGFydHw+\n"
        "special 10 1 PHxpbV9lbmR8Pg==\n"
        "merge 0 0 1 5\n"
        "merge 1 5 2 6\n"
        "merge 2 6 2 7\n"
        "merge 3 7 3 8\n";
    char decode[128] = {0};
    size_t decode_len = 0;

    assert(qw35_tokenizer_load("tests/fixtures/tokenizer_toy.qw35tok", &tok) == QW35_OK);
    assert(qw35_tokenizer_encode(&tok, "hello world", ids, 16, &n) == QW35_OK);
    assert(n == 2);
    assert(ids[0] == 1);
    assert(ids[1] == 2);

    qw35_tokenizer_free(&tok);

    assert(qw35_tokenizer_load_blob(tok2_blob, strlen(tok2_blob), &tok) == QW35_OK);
    assert(qw35_tokenizer_encode(&tok, "Hello!", ids, 16, &n) == QW35_OK);
    assert(n == 2);
    assert(ids[0] == 8);
    assert(ids[1] == 4);
    assert(qw35_tokenizer_decode(&tok, ids, n, decode, sizeof(decode), &decode_len, 1) == QW35_OK);
    assert(decode_len == 6);
    assert(strcmp(decode, "Hello!") == 0);
    assert(qw35_tokenizer_find_token_id(&tok, "<|im_start|>") == 9);
    qw35_tokenizer_free(&tok);
    return 0;
}
