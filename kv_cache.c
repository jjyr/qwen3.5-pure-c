#include "cache.h"

#include <stdlib.h>
#include <string.h>

qw35_status_t qw35_kv_cache_init(
    qw35_kv_cache_t *cache, size_t capacity, size_t num_key_value_heads, size_t head_dim) {
    size_t count;

    if (cache == NULL || capacity == 0U || num_key_value_heads == 0U || head_dim == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(cache, 0, sizeof(*cache));
    count = capacity * num_key_value_heads * head_dim;
    cache->key = (float *)calloc(count, sizeof(float));
    cache->value = (float *)calloc(count, sizeof(float));
    if (cache->key == NULL || cache->value == NULL) {
        qw35_kv_cache_free(cache);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    cache->capacity = capacity;
    cache->num_key_value_heads = num_key_value_heads;
    cache->head_dim = head_dim;
    return QW35_OK;
}

qw35_status_t qw35_kv_cache_reserve(qw35_kv_cache_t *cache, size_t required_capacity) {
    size_t new_capacity;
    size_t new_count;
    float *new_key;
    float *new_value;

    if (cache == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (required_capacity <= cache->capacity) {
        return QW35_OK;
    }

    new_capacity = cache->capacity == 0U ? 1U : cache->capacity;
    while (new_capacity < required_capacity) {
        new_capacity *= 2U;
    }
    new_count = new_capacity * cache->num_key_value_heads * cache->head_dim;
    new_key = (float *)malloc(new_count * sizeof(float));
    new_value = (float *)malloc(new_count * sizeof(float));
    if (new_key == NULL || new_value == NULL) {
        free(new_key);
        free(new_value);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    if (cache->capacity > 0U) {
        memcpy(
            new_key,
            cache->key,
            cache->capacity * cache->num_key_value_heads * cache->head_dim * sizeof(float));
        memcpy(
            new_value,
            cache->value,
            cache->capacity * cache->num_key_value_heads * cache->head_dim * sizeof(float));
    }
    free(cache->key);
    free(cache->value);
    cache->key = new_key;
    cache->value = new_value;
    cache->capacity = new_capacity;
    return QW35_OK;
}

qw35_status_t qw35_kv_cache_append(
    qw35_kv_cache_t *cache, const float *key, const float *value) {
    size_t elem_count;

    if (cache == NULL || key == NULL || value == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_kv_cache_reserve(cache, cache->length + 1U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    elem_count = cache->num_key_value_heads * cache->head_dim;
    memcpy(cache->key + cache->length * elem_count, key, elem_count * sizeof(float));
    memcpy(cache->value + cache->length * elem_count, value, elem_count * sizeof(float));
    ++cache->length;
    return QW35_OK;
}

void qw35_kv_cache_free(qw35_kv_cache_t *cache) {
    if (cache == NULL) {
        return;
    }
    free(cache->key);
    free(cache->value);
    memset(cache, 0, sizeof(*cache));
}

qw35_status_t qw35_linear_cache_init(
    qw35_linear_cache_t *cache,
    size_t conv_dim,
    size_t conv_kernel_size,
    size_t num_heads,
    size_t key_head_dim,
    size_t value_head_dim) {
    size_t conv_count;
    size_t recurrent_count;

    if (cache == NULL || conv_dim == 0U || conv_kernel_size == 0U || num_heads == 0U ||
        key_head_dim == 0U || value_head_dim == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(cache, 0, sizeof(*cache));
    conv_count = conv_dim * conv_kernel_size;
    recurrent_count = num_heads * key_head_dim * value_head_dim;
    cache->conv_state = (float *)calloc(conv_count, sizeof(float));
    cache->recurrent_state = (float *)calloc(recurrent_count, sizeof(float));
    if (cache->conv_state == NULL || cache->recurrent_state == NULL) {
        qw35_linear_cache_free(cache);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    cache->conv_dim = conv_dim;
    cache->conv_kernel_size = conv_kernel_size;
    cache->num_heads = num_heads;
    cache->key_head_dim = key_head_dim;
    cache->value_head_dim = value_head_dim;
    cache->conv_state_count = conv_count;
    cache->recurrent_state_count = recurrent_count;
    return QW35_OK;
}

void qw35_linear_cache_free(qw35_linear_cache_t *cache) {
    if (cache == NULL) {
        return;
    }
    free(cache->conv_state);
    free(cache->recurrent_state);
    memset(cache, 0, sizeof(*cache));
}
