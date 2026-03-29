#include "backend.h"

#include <math.h>
#include <stddef.h>

static void qw35_ref_gemm_f32(
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    size_t row;
    size_t col;
    size_t depth;

    for (row = 0; row < m; ++row) {
        for (col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (depth = 0; depth < k; ++depth) {
                acc += a[row * k + depth] * b[depth * n + col];
            }
            c[row * n + col] = acc;
        }
    }
}

static void qw35_ref_gemm_f32_nt(
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    size_t row;
    size_t col;
    size_t depth;

    for (row = 0; row < m; ++row) {
        for (col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (depth = 0; depth < k; ++depth) {
                acc += a[row * k + depth] * b[col * k + depth];
            }
            c[row * n + col] = acc;
        }
    }
}

static void qw35_ref_gemv_f32(
    const float *a, const float *x, float *y, size_t m, size_t k) {
    size_t row;
    size_t col;

    for (row = 0; row < m; ++row) {
        float acc = 0.0f;
        for (col = 0; col < k; ++col) {
            acc += a[row * k + col] * x[col];
        }
        y[row] = acc;
    }
}

static void qw35_ref_axpy_f32(float alpha, const float *x, float *y, size_t n) {
    size_t i;

    for (i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

static void qw35_ref_mul_f32(const float *x, const float *y, float *out, size_t n) {
    size_t i;

    for (i = 0; i < n; ++i) {
        out[i] = x[i] * y[i];
    }
}

static void qw35_ref_scale_f32(const float *x, float alpha, float *out, size_t n) {
    size_t i;

    for (i = 0; i < n; ++i) {
        out[i] = x[i] * alpha;
    }
}

static void qw35_ref_gemm_f16_f32accum(
    const void *a, const void *b, float *c, size_t m, size_t n, size_t k) {
    (void)a;
    (void)b;
    (void)c;
    (void)m;
    (void)n;
    (void)k;
}

static qw35_status_t qw35_ref_rmsnorm(
    const float *x, const float *weight, size_t n, float eps, float *out) {
    size_t i;
    float mean = 0.0f;
    float inv_rms;

    for (i = 0; i < n; ++i) {
        mean += x[i] * x[i];
    }
    mean /= (float)n;
    inv_rms = 1.0f / sqrtf(mean + eps);

    for (i = 0; i < n; ++i) {
        /* Match Qwen3NextRMSNorm semantics: learned offset applied as (1 + weight). */
        out[i] = x[i] * inv_rms * (1.0f + weight[i]);
    }

    return QW35_OK;
}

static void qw35_ref_silu(const float *x, float *out, size_t n) {
    size_t i;

    for (i = 0; i < n; ++i) {
        out[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

static void qw35_ref_softmax(const float *x, float *out, size_t n) {
    float max_value = x[0];
    float sum = 0.0f;
    size_t i;

    for (i = 1; i < n; ++i) {
        if (x[i] > max_value) {
            max_value = x[i];
        }
    }

    for (i = 0; i < n; ++i) {
        out[i] = expf(x[i] - max_value);
        sum += out[i];
    }

    if (sum == 0.0f) {
        return;
    }

    for (i = 0; i < n; ++i) {
        out[i] /= sum;
    }
}

static void qw35_ref_rope_apply(
    float *q, float *k, const float *cos, const float *sin,
    size_t num_heads, size_t head_dim, size_t rotary_dim) {
    size_t h;
    size_t i;

    for (h = 0; h < num_heads; ++h) {
        float *q_head = q + h * head_dim;
        float *k_head = k + h * head_dim;
        for (i = 0; i + 1 < rotary_dim; i += 2) {
            float q0 = q_head[i];
            float q1 = q_head[i + 1];
            float k0 = k_head[i];
            float k1 = k_head[i + 1];
            float c = cos[i / 2];
            float s = sin[i / 2];

            q_head[i] = q0 * c - q1 * s;
            q_head[i + 1] = q1 * c + q0 * s;
            k_head[i] = k0 * c - k1 * s;
            k_head[i + 1] = k1 * c + k0 * s;
        }
    }
}

void qw35_backend_init_ref(qw35_backend_t *backend) {
    if (backend == NULL) {
        return;
    }

    backend->kind = QW35_BACKEND_REF;
    backend->ops.dot_f32 = qw35_ref_dot_f32;
    backend->ops.axpy_f32 = qw35_ref_axpy_f32;
    backend->ops.mul_f32 = qw35_ref_mul_f32;
    backend->ops.scale_f32 = qw35_ref_scale_f32;
    backend->ops.gemv_f32 = qw35_ref_gemv_f32;
    backend->ops.gemm_f32 = qw35_ref_gemm_f32;
    backend->ops.gemm_f32_nt = qw35_ref_gemm_f32_nt;
    backend->ops.gemm_f16_f32accum = qw35_ref_gemm_f16_f32accum;
    backend->ops.rmsnorm_f32 = qw35_ref_rmsnorm;
    backend->ops.silu_f32 = qw35_ref_silu;
    backend->ops.softmax_f32 = qw35_ref_softmax;
    backend->ops.rope_apply_f32 = qw35_ref_rope_apply;
}

#ifndef QW35_BUILD_METAL
bool qw35_backend_metal_available(void) {
    return false;
}
#endif
