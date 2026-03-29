#ifndef QW35_CACHE_H
#define QW35_CACHE_H

#include "qw35.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw35_kv_cache_s {
    float *key;
    float *value;
    size_t length;
    size_t capacity;
    size_t num_key_value_heads;
    size_t head_dim;
} qw35_kv_cache_t;

typedef struct qw35_linear_cache_s {
    float *conv_state;
    float *recurrent_state;
    size_t conv_state_count;
    size_t recurrent_state_count;
    size_t conv_dim;
    size_t conv_kernel_size;
    size_t num_heads;
    size_t key_head_dim;
    size_t value_head_dim;
} qw35_linear_cache_t;

qw35_status_t qw35_kv_cache_init(
    qw35_kv_cache_t *cache, size_t capacity, size_t num_key_value_heads, size_t head_dim);
qw35_status_t qw35_kv_cache_reserve(qw35_kv_cache_t *cache, size_t required_capacity);
qw35_status_t qw35_kv_cache_append(
    qw35_kv_cache_t *cache, const float *key, const float *value);
void qw35_kv_cache_free(qw35_kv_cache_t *cache);

qw35_status_t qw35_linear_cache_init(
    qw35_linear_cache_t *cache,
    size_t conv_dim,
    size_t conv_kernel_size,
    size_t num_heads,
    size_t key_head_dim,
    size_t value_head_dim);
void qw35_linear_cache_free(qw35_linear_cache_t *cache);

#ifdef __cplusplus
}
#endif

#endif
