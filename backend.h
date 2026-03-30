#ifndef QW35_BACKEND_H
#define QW35_BACKEND_H

#include "cache.h"
#include "profile.h"
#include "qw35.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qw35_backend_kind_e {
    QW35_BACKEND_REF = 0,
    QW35_BACKEND_ACCELERATE = 1,
    QW35_BACKEND_METAL = 2,
} qw35_backend_kind_t;

struct qw35_backend_s;
typedef struct qw35_backend_s qw35_backend_t;
typedef void (*qw35_backend_destroy_fn)(struct qw35_backend_s *backend);

typedef struct qw35_backend_vtable_s {
    float (*dot_f32)(const qw35_backend_t *backend, const float *x, const float *y, size_t n);
    float (*dot_f16bf16_f32)(
        const qw35_backend_t *backend,
        const float *x,
        const void *y,
        qw35_kv_cache_dtype_t y_dtype,
        size_t n);
    void (*axpy_f32)(const qw35_backend_t *backend, float alpha, const float *x, float *y, size_t n);
    void (*axpy_f16bf16_f32)(
        const qw35_backend_t *backend,
        float alpha,
        const void *x,
        qw35_kv_cache_dtype_t x_dtype,
        float *y,
        size_t n);
    void (*add_f32)(const qw35_backend_t *backend, const float *x, const float *y, float *out, size_t n);
    void (*mul_f32)(const qw35_backend_t *backend, const float *x, const float *y, float *out, size_t n);
    void (*scale_f32)(const qw35_backend_t *backend, const float *x, float alpha, float *out, size_t n);
    void (*gemv_f32)(const qw35_backend_t *backend, const float *a, const float *x, float *y, size_t m, size_t k);
    void (*gemv_f32_transpose)(const qw35_backend_t *backend, const float *a, const float *x, float *y, size_t m, size_t n);
    void (*gemm_f32)(const qw35_backend_t *backend, const float *a, const float *b, float *c, size_t m, size_t n, size_t k);
    void (*gemm_f32_nt)(const qw35_backend_t *backend, const float *a, const float *b, float *c, size_t m, size_t n, size_t k);
    void (*ger_f32)(const qw35_backend_t *backend, float alpha, const float *x, const float *y, float *a, size_t m, size_t n);
    void (*gemm_f16_f32accum)(
        const qw35_backend_t *backend,
        const void *a, const void *b, float *c, size_t m, size_t n, size_t k);
    qw35_status_t (*rmsnorm_f32)(
        const qw35_backend_t *backend,
        const float *x, const float *weight, size_t n, float eps, float *out);
    void (*silu_f32)(const qw35_backend_t *backend, const float *x, float *out, size_t n);
    void (*softmax_f32)(const qw35_backend_t *backend, const float *x, float *out, size_t n);
    void (*rope_apply_f32)(
        const qw35_backend_t *backend,
        float *q, float *k, const float *cos, const float *sin,
        size_t num_heads, size_t head_dim, size_t rotary_dim);
} qw35_backend_vtable_t;

typedef struct qw35_backend_s {
    qw35_backend_kind_t kind;
    qw35_backend_vtable_t ops;
    qw35_profile_t *profile;
    void *state;
    qw35_backend_destroy_fn destroy;
} qw35_backend_t;

float qw35_ref_dot_f32(const float *x, const float *y, size_t n);
void qw35_backend_init_ref(qw35_backend_t *backend);
void qw35_backend_init_accelerate(qw35_backend_t *backend);
qw35_status_t qw35_backend_init_metal(qw35_backend_t *backend);
void qw35_backend_destroy(qw35_backend_t *backend);
bool qw35_backend_accelerate_available(void);
qw35_status_t qw35_backend_parity_check(void);
bool qw35_backend_metal_available(void);
bool qw35_backend_metal_use_gemv_default(void);
bool qw35_backend_metal_use_gemm_nt(size_t m, size_t n, size_t k);
qw35_status_t qw35_backend_metal_mlp_prefill_batch(
    const qw35_backend_t *backend,
    const float *input,
    size_t count,
    size_t input_dim,
    const float *gate_proj,
    const float *up_proj,
    size_t hidden_dim,
    const float *down_proj,
    size_t output_dim,
    float *output);
qw35_status_t qw35_backend_metal_full_attention_prefill_projections(
    const qw35_backend_t *backend,
    const float *input,
    size_t count,
    size_t hidden_size,
    const float *q_proj,
    size_t q_proj_rows,
    const float *k_proj,
    const float *v_proj,
    size_t kv_rows,
    float *q_gate,
    float *k_out,
    float *v_out);
qw35_status_t qw35_backend_metal_full_attention_prefill_block(
    const qw35_backend_t *backend,
    const float *input,
    size_t count,
    size_t hidden_size,
    const float *q_proj,
    size_t q_proj_rows,
    const float *k_proj,
    const float *v_proj,
    size_t kv_rows,
    float **q_gate,
    float **k_out,
    float **v_out);
qw35_status_t qw35_backend_metal_linear_attention_prefill_projections(
    const qw35_backend_t *backend,
    const float *input,
    size_t count,
    size_t hidden_size,
    const float *in_proj_qkvz,
    size_t proj_qkvz_rows,
    const float *in_proj_ba,
    size_t proj_ba_rows,
    float *proj_qkvz,
    float *proj_ba);
bool qw35_backend_metal_can_alias_bytes(const void *ptr, size_t bytes, size_t page_size);
bool qw35_backend_metal_alias_mapped_range(
    const void *mapping_base,
    size_t mapping_size,
    const void *ptr,
    size_t bytes,
    size_t page_size,
    const void **out_alias_base,
    size_t *out_alias_length,
    size_t *out_alias_offset);
void qw35_backend_set_pack_mapping(
    qw35_backend_t *backend,
    const void *mapping_base,
    size_t mapping_size,
    size_t page_size);

#ifdef __cplusplus
}
#endif

#endif
