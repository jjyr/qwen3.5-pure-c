#ifndef QW35_CACHE_H
#define QW35_CACHE_H

#include "qw35.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qw35_kv_cache_dtype_e {
    QW35_KV_CACHE_DTYPE_F32 = 0,
    QW35_KV_CACHE_DTYPE_F16 = 1,
    QW35_KV_CACHE_DTYPE_BF16 = 2,
} qw35_kv_cache_dtype_t;

typedef struct qw35_kv_cache_s {
    void *key;
    void *value;
    size_t length;
    size_t capacity;
    size_t num_key_value_heads;
    size_t head_dim;
    qw35_kv_cache_dtype_t key_dtype;
    qw35_kv_cache_dtype_t value_dtype;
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

uint16_t qw35_f32_to_bf16(float value);
float qw35_bf16_to_f32(uint16_t value);
uint16_t qw35_f32_to_f16(float value);
float qw35_f16_to_f32(uint16_t value);

qw35_status_t qw35_kv_cache_init(
    qw35_kv_cache_t *cache, size_t capacity, size_t num_key_value_heads, size_t head_dim);
qw35_status_t qw35_kv_cache_init_ex(
    qw35_kv_cache_t *cache,
    size_t capacity,
    size_t num_key_value_heads,
    size_t head_dim,
    qw35_kv_cache_dtype_t key_dtype,
    qw35_kv_cache_dtype_t value_dtype);
qw35_status_t qw35_kv_cache_reserve(qw35_kv_cache_t *cache, size_t required_capacity);
qw35_status_t qw35_kv_cache_append(
    qw35_kv_cache_t *cache, const float *key, const float *value);
qw35_status_t qw35_kv_cache_copy_key_head_f32(
    const qw35_kv_cache_t *cache,
    size_t position,
    size_t head_index,
    float *out);
qw35_status_t qw35_kv_cache_copy_key_head_block_f32(
    const qw35_kv_cache_t *cache,
    size_t head_index,
    float *out);
qw35_status_t qw35_kv_cache_copy_value_head_f32(
    const qw35_kv_cache_t *cache,
    size_t position,
    size_t head_index,
    float *out);
qw35_status_t qw35_kv_cache_copy_value_head_block_f32(
    const qw35_kv_cache_t *cache,
    size_t head_index,
    float *out);
size_t qw35_kv_cache_dtype_size(qw35_kv_cache_dtype_t dtype);
const char *qw35_kv_cache_dtype_name(qw35_kv_cache_dtype_t dtype);
int qw35_kv_cache_dtype_from_name(const char *name, qw35_kv_cache_dtype_t *out_dtype);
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
