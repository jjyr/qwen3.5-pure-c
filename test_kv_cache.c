#include "cache.h"

#include <assert.h>
#include <math.h>

static int nearly_equal(float a, float b) {
    return fabsf(a - b) < 5e-3f;
}

int main(void) {
    qw35_kv_cache_t cache = {0};
    const float key0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float val0[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    const float key1[4] = {9.0f, 10.0f, 11.0f, 12.0f};
    const float val1[4] = {13.0f, 14.0f, 15.0f, 16.0f};
    float key_head0[4] = {0};
    float key_head1[4] = {0};
    float val_head0[4] = {0};
    float val_head1[4] = {0};

    assert(qw35_kv_cache_init_ex(
               &cache,
               4,
               2,
               2,
               QW35_KV_CACHE_DTYPE_BF16,
               QW35_KV_CACHE_DTYPE_F16) == QW35_OK);
    assert(qw35_kv_cache_append(&cache, key0, val0) == QW35_OK);
    assert(qw35_kv_cache_append(&cache, key1, val1) == QW35_OK);

    assert(qw35_kv_cache_copy_key_head_block_f32(&cache, 0, key_head0) == QW35_OK);
    assert(qw35_kv_cache_copy_key_head_block_f32(&cache, 1, key_head1) == QW35_OK);
    assert(qw35_kv_cache_copy_value_head_block_f32(&cache, 0, val_head0) == QW35_OK);
    assert(qw35_kv_cache_copy_value_head_block_f32(&cache, 1, val_head1) == QW35_OK);

    assert(nearly_equal(key_head0[0], 1.0f));
    assert(nearly_equal(key_head0[1], 2.0f));
    assert(nearly_equal(key_head0[2], 9.0f));
    assert(nearly_equal(key_head0[3], 10.0f));
    assert(nearly_equal(key_head1[0], 3.0f));
    assert(nearly_equal(key_head1[1], 4.0f));
    assert(nearly_equal(key_head1[2], 11.0f));
    assert(nearly_equal(key_head1[3], 12.0f));
    assert(nearly_equal(val_head0[0], 5.0f));
    assert(nearly_equal(val_head0[1], 6.0f));
    assert(nearly_equal(val_head0[2], 13.0f));
    assert(nearly_equal(val_head0[3], 14.0f));
    assert(nearly_equal(val_head1[0], 7.0f));
    assert(nearly_equal(val_head1[1], 8.0f));
    assert(nearly_equal(val_head1[2], 15.0f));
    assert(nearly_equal(val_head1[3], 16.0f));

    qw35_kv_cache_free(&cache);
    return 0;
}
