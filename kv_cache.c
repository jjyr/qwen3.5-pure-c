#include "cache.h"

#include <stdlib.h>
#include <string.h>

uint16_t qw35_f32_to_bf16(float value) {
    union {
        float f32;
        uint32_t u32;
    } bits = {value};
    uint32_t round_bias = 0x7FFFU + ((bits.u32 >> 16U) & 1U);

    return (uint16_t)((bits.u32 + round_bias) >> 16U);
}

float qw35_bf16_to_f32(uint16_t value) {
    union {
        uint32_t u32;
        float f32;
    } bits = {(uint32_t)value << 16U};

    return bits.f32;
}

uint16_t qw35_f32_to_f16(float value) {
    union {
        float f32;
        uint32_t u32;
    } bits = {value};
    uint32_t sign = (bits.u32 >> 16U) & 0x8000U;
    uint32_t exponent = (bits.u32 >> 23U) & 0xFFU;
    uint32_t mantissa = bits.u32 & 0x7FFFFFU;
    int32_t half_exponent;

    if (exponent == 0xFFU) {
        if (mantissa != 0U) {
            return (uint16_t)(sign | 0x7E00U);
        }
        return (uint16_t)(sign | 0x7C00U);
    }

    half_exponent = (int32_t)exponent - 127 + 15;
    if (half_exponent <= 0) {
        uint32_t half_mantissa;
        uint32_t shift;
        uint32_t round_bit;
        uint32_t remainder;

        if (half_exponent < -10) {
            return (uint16_t)sign;
        }
        mantissa |= 0x800000U;
        shift = (uint32_t)(14 - half_exponent);
        half_mantissa = mantissa >> shift;
        round_bit = 1U << (shift - 1U);
        remainder = mantissa & (round_bit - 1U);
        if ((mantissa & round_bit) != 0U &&
            (remainder != 0U || (half_mantissa & 1U) != 0U)) {
            ++half_mantissa;
        }
        return (uint16_t)(sign | half_mantissa);
    }

    if (half_exponent >= 31) {
        return (uint16_t)(sign | 0x7C00U);
    }

    {
        uint32_t half_mantissa = mantissa >> 13U;
        uint32_t round = mantissa & 0x1FFFU;
        uint32_t half_exponent_bits = (uint32_t)half_exponent << 10U;

        if (round > 0x1000U || (round == 0x1000U && (half_mantissa & 1U) != 0U)) {
            ++half_mantissa;
            if (half_mantissa == 0x400U) {
                half_mantissa = 0U;
                half_exponent_bits += 0x0400U;
                if (half_exponent_bits >= 0x7C00U) {
                    return (uint16_t)(sign | 0x7C00U);
                }
            }
        }

        return (uint16_t)(sign | half_exponent_bits | half_mantissa);
    }
}

float qw35_f16_to_f32(uint16_t value) {
    union {
        uint32_t u32;
        float f32;
    } bits = {0};
    uint32_t sign = ((uint32_t)value & 0x8000U) << 16U;
    uint32_t exponent = ((uint32_t)value >> 10U) & 0x1FU;
    uint32_t mantissa = (uint32_t)value & 0x03FFU;

    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits.u32 = sign;
            return bits.f32;
        }

        exponent = 127U - 15U + 1U;
        while ((mantissa & 0x0400U) == 0U) {
            mantissa <<= 1U;
            --exponent;
        }
        mantissa &= 0x03FFU;
        bits.u32 = sign | (exponent << 23U) | (mantissa << 13U);
        return bits.f32;
    }

    if (exponent == 0x1FU) {
        bits.u32 = sign | 0x7F800000U | (mantissa << 13U);
        return bits.f32;
    }

    bits.u32 = sign | ((exponent - 15U + 127U) << 23U) | (mantissa << 13U);
    return bits.f32;
}

size_t qw35_kv_cache_dtype_size(qw35_kv_cache_dtype_t dtype) {
    switch (dtype) {
        case QW35_KV_CACHE_DTYPE_F32:
            return sizeof(float);
        case QW35_KV_CACHE_DTYPE_F16:
        case QW35_KV_CACHE_DTYPE_BF16:
            return sizeof(uint16_t);
        default:
            return 0U;
    }
}

const char *qw35_kv_cache_dtype_name(qw35_kv_cache_dtype_t dtype) {
    switch (dtype) {
        case QW35_KV_CACHE_DTYPE_F32:
            return "f32";
        case QW35_KV_CACHE_DTYPE_F16:
            return "f16";
        case QW35_KV_CACHE_DTYPE_BF16:
            return "bf16";
        default:
            return NULL;
    }
}

int qw35_kv_cache_dtype_from_name(const char *name, qw35_kv_cache_dtype_t *out_dtype) {
    if (name == NULL || out_dtype == NULL) {
        return 0;
    }
    if (strcmp(name, "f32") == 0) {
        *out_dtype = QW35_KV_CACHE_DTYPE_F32;
        return 1;
    }
    if (strcmp(name, "f16") == 0) {
        *out_dtype = QW35_KV_CACHE_DTYPE_F16;
        return 1;
    }
    if (strcmp(name, "bf16") == 0) {
        *out_dtype = QW35_KV_CACHE_DTYPE_BF16;
        return 1;
    }
    return 0;
}

static int qw35_kv_cache_dtype_valid(qw35_kv_cache_dtype_t dtype) {
    return qw35_kv_cache_dtype_size(dtype) != 0U;
}

static size_t qw35_kv_cache_elem_count(const qw35_kv_cache_t *cache) {
    return cache->num_key_value_heads * cache->head_dim;
}

static void qw35_kv_cache_store_values(
    void *dst,
    qw35_kv_cache_dtype_t dtype,
    const float *src,
    size_t count) {
    size_t i;

    if (dtype == QW35_KV_CACHE_DTYPE_F32) {
        memcpy(dst, src, count * sizeof(float));
        return;
    }

    for (i = 0; i < count; ++i) {
        uint16_t *words = (uint16_t *)dst;
        words[i] = dtype == QW35_KV_CACHE_DTYPE_F16
            ? qw35_f32_to_f16(src[i])
            : qw35_f32_to_bf16(src[i]);
    }
}

static void qw35_kv_cache_load_values(
    const void *src,
    qw35_kv_cache_dtype_t dtype,
    float *dst,
    size_t count) {
    size_t i;

    if (dtype == QW35_KV_CACHE_DTYPE_F32) {
        memcpy(dst, src, count * sizeof(float));
        return;
    }

    for (i = 0; i < count; ++i) {
        const uint16_t *words = (const uint16_t *)src;
        dst[i] = dtype == QW35_KV_CACHE_DTYPE_F16
            ? qw35_f16_to_f32(words[i])
            : qw35_bf16_to_f32(words[i]);
    }
}

qw35_status_t qw35_kv_cache_init(
    qw35_kv_cache_t *cache, size_t capacity, size_t num_key_value_heads, size_t head_dim) {
    return qw35_kv_cache_init_ex(
        cache,
        capacity,
        num_key_value_heads,
        head_dim,
        QW35_KV_CACHE_DTYPE_F32,
        QW35_KV_CACHE_DTYPE_F32);
}

qw35_status_t qw35_kv_cache_init_ex(
    qw35_kv_cache_t *cache,
    size_t capacity,
    size_t num_key_value_heads,
    size_t head_dim,
    qw35_kv_cache_dtype_t key_dtype,
    qw35_kv_cache_dtype_t value_dtype) {
    size_t count;
    size_t key_bytes;
    size_t value_bytes;

    if (cache == NULL || capacity == 0U || num_key_value_heads == 0U || head_dim == 0U ||
        !qw35_kv_cache_dtype_valid(key_dtype) || !qw35_kv_cache_dtype_valid(value_dtype)) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    memset(cache, 0, sizeof(*cache));
    count = capacity * num_key_value_heads * head_dim;
    key_bytes = count * qw35_kv_cache_dtype_size(key_dtype);
    value_bytes = count * qw35_kv_cache_dtype_size(value_dtype);
    cache->key = calloc(1U, key_bytes);
    cache->value = calloc(1U, value_bytes);
    if (cache->key == NULL || cache->value == NULL) {
        qw35_kv_cache_free(cache);
        return QW35_ERR_INVALID_ARGUMENT;
    }

    cache->capacity = capacity;
    cache->num_key_value_heads = num_key_value_heads;
    cache->head_dim = head_dim;
    cache->key_dtype = key_dtype;
    cache->value_dtype = value_dtype;
    return QW35_OK;
}

qw35_status_t qw35_kv_cache_reserve(qw35_kv_cache_t *cache, size_t required_capacity) {
    size_t new_capacity;
    size_t new_count;
    size_t old_count;
    size_t key_bytes;
    size_t value_bytes;
    void *new_key;
    void *new_value;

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
    old_count = cache->capacity * cache->num_key_value_heads * cache->head_dim;
    new_count = new_capacity * cache->num_key_value_heads * cache->head_dim;
    key_bytes = new_count * qw35_kv_cache_dtype_size(cache->key_dtype);
    value_bytes = new_count * qw35_kv_cache_dtype_size(cache->value_dtype);
    new_key = malloc(key_bytes);
    new_value = malloc(value_bytes);
    if (new_key == NULL || new_value == NULL) {
        free(new_key);
        free(new_value);
        return QW35_ERR_INVALID_ARGUMENT;
    }
    memset(new_key, 0, key_bytes);
    memset(new_value, 0, value_bytes);
    if (old_count > 0U) {
        memcpy(new_key, cache->key, old_count * qw35_kv_cache_dtype_size(cache->key_dtype));
        memcpy(new_value, cache->value, old_count * qw35_kv_cache_dtype_size(cache->value_dtype));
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
    uint8_t *key_dst;
    uint8_t *value_dst;

    if (cache == NULL || key == NULL || value == NULL) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    if (qw35_kv_cache_reserve(cache, cache->length + 1U) != QW35_OK) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    elem_count = qw35_kv_cache_elem_count(cache);
    key_dst =
        (uint8_t *)cache->key +
        cache->length * elem_count * qw35_kv_cache_dtype_size(cache->key_dtype);
    value_dst =
        (uint8_t *)cache->value +
        cache->length * elem_count * qw35_kv_cache_dtype_size(cache->value_dtype);
    qw35_kv_cache_store_values(key_dst, cache->key_dtype, key, elem_count);
    qw35_kv_cache_store_values(value_dst, cache->value_dtype, value, elem_count);
    ++cache->length;
    return QW35_OK;
}

qw35_status_t qw35_kv_cache_copy_key_head_f32(
    const qw35_kv_cache_t *cache,
    size_t position,
    size_t head_index,
    float *out) {
    size_t row_offset;

    if (cache == NULL || out == NULL || position >= cache->length ||
        head_index >= cache->num_key_value_heads) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    row_offset = (position * cache->num_key_value_heads + head_index) * cache->head_dim;
    qw35_kv_cache_load_values(
        (const uint8_t *)cache->key + row_offset * qw35_kv_cache_dtype_size(cache->key_dtype),
        cache->key_dtype,
        out,
        cache->head_dim);
    return QW35_OK;
}

qw35_status_t qw35_kv_cache_copy_key_head_block_f32(
    const qw35_kv_cache_t *cache,
    size_t head_index,
    float *out) {
    size_t position;

    if (cache == NULL || out == NULL || head_index >= cache->num_key_value_heads) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (position = 0; position < cache->length; ++position) {
        if (qw35_kv_cache_copy_key_head_f32(
                cache,
                position,
                head_index,
                out + position * cache->head_dim) != QW35_OK) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }
    return QW35_OK;
}

qw35_status_t qw35_kv_cache_copy_value_head_f32(
    const qw35_kv_cache_t *cache,
    size_t position,
    size_t head_index,
    float *out) {
    size_t row_offset;

    if (cache == NULL || out == NULL || position >= cache->length ||
        head_index >= cache->num_key_value_heads) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    row_offset = (position * cache->num_key_value_heads + head_index) * cache->head_dim;
    qw35_kv_cache_load_values(
        (const uint8_t *)cache->value + row_offset * qw35_kv_cache_dtype_size(cache->value_dtype),
        cache->value_dtype,
        out,
        cache->head_dim);
    return QW35_OK;
}

qw35_status_t qw35_kv_cache_copy_value_head_block_f32(
    const qw35_kv_cache_t *cache,
    size_t head_index,
    float *out) {
    size_t position;

    if (cache == NULL || out == NULL || head_index >= cache->num_key_value_heads) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    for (position = 0; position < cache->length; ++position) {
        if (qw35_kv_cache_copy_value_head_f32(
                cache,
                position,
                head_index,
                out + position * cache->head_dim) != QW35_OK) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }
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
