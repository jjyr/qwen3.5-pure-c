#ifndef QW35_BACKEND_H
#define QW35_BACKEND_H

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

typedef struct qw35_backend_vtable_s {
    float (*dot_f32)(const float *x, const float *y, size_t n);
    void (*axpy_f32)(float alpha, const float *x, float *y, size_t n);
    void (*mul_f32)(const float *x, const float *y, float *out, size_t n);
    void (*scale_f32)(const float *x, float alpha, float *out, size_t n);
    void (*gemv_f32)(const float *a, const float *x, float *y, size_t m, size_t k);
    void (*gemm_f32)(const float *a, const float *b, float *c, size_t m, size_t n, size_t k);
    void (*gemm_f32_nt)(const float *a, const float *b, float *c, size_t m, size_t n, size_t k);
    void (*gemm_f16_f32accum)(const void *a, const void *b, float *c, size_t m, size_t n, size_t k);
    qw35_status_t (*rmsnorm_f32)(const float *x, const float *weight, size_t n, float eps, float *out);
    void (*silu_f32)(const float *x, float *out, size_t n);
    void (*softmax_f32)(const float *x, float *out, size_t n);
    void (*rope_apply_f32)(
        float *q, float *k, const float *cos, const float *sin,
        size_t num_heads, size_t head_dim, size_t rotary_dim);
} qw35_backend_vtable_t;

typedef struct qw35_backend_s {
    qw35_backend_kind_t kind;
    qw35_backend_vtable_t ops;
} qw35_backend_t;

float qw35_ref_dot_f32(const float *x, const float *y, size_t n);
void qw35_backend_init_ref(qw35_backend_t *backend);
void qw35_backend_init_accelerate(qw35_backend_t *backend);
bool qw35_backend_accelerate_available(void);
qw35_status_t qw35_backend_parity_check(void);
bool qw35_backend_metal_available(void);

#ifdef __cplusplus
}
#endif

#endif
