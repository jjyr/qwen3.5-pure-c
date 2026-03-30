#include "backend.h"

#include <math.h>
#include <stddef.h>

static double qw35_backend_profile_start(const qw35_backend_t *backend) {
    if (backend == NULL || backend->profile == NULL || !backend->profile->enabled) {
        return 0.0;
    }
    return qw35_profile_now_seconds();
}

static void qw35_backend_profile_finish(
    const qw35_backend_t *backend,
    qw35_profile_backend_bucket_t bucket,
    double start_time) {
    if (backend == NULL || backend->profile == NULL || !backend->profile->enabled || start_time == 0.0) {
        return;
    }
    qw35_profile_add_backend(backend->profile, bucket, qw35_profile_now_seconds() - start_time);
}

static void qw35_ref_gemm_f32(
    const qw35_backend_t *backend,
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    size_t row;
    size_t col;
    size_t depth;
    double start_time = qw35_backend_profile_start(backend);

    for (row = 0; row < m; ++row) {
        for (col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (depth = 0; depth < k; ++depth) {
                acc += a[row * k + depth] * b[depth * n + col];
            }
            c[row * n + col] = acc;
        }
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMM, start_time);
}

static void qw35_ref_gemm_f32_nt(
    const qw35_backend_t *backend,
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    size_t row;
    size_t col;
    size_t depth;
    double start_time = qw35_backend_profile_start(backend);

    for (row = 0; row < m; ++row) {
        for (col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (depth = 0; depth < k; ++depth) {
                acc += a[row * k + depth] * b[col * k + depth];
            }
            c[row * n + col] = acc;
        }
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMM_NT, start_time);
}

static void qw35_ref_gemv_f32(
    const qw35_backend_t *backend,
    const float *a, const float *x, float *y, size_t m, size_t k) {
    size_t row;
    size_t col;
    double start_time = qw35_backend_profile_start(backend);

    for (row = 0; row < m; ++row) {
        float acc = 0.0f;
        for (col = 0; col < k; ++col) {
            acc += a[row * k + col] * x[col];
        }
        y[row] = acc;
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMV, start_time);
}

static void qw35_ref_gemv_f32_transpose(
    const qw35_backend_t *backend,
    const float *a,
    const float *x,
    float *y,
    size_t m,
    size_t n) {
    size_t row;
    size_t col;
    double start_time = qw35_backend_profile_start(backend);

    for (col = 0; col < n; ++col) {
        float acc = 0.0f;
        for (row = 0; row < m; ++row) {
            acc += a[row * n + col] * x[row];
        }
        y[col] = acc;
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMV_T, start_time);
}

static void qw35_ref_axpy_f32(
    const qw35_backend_t *backend,
    float alpha,
    const float *x,
    float *y,
    size_t n) {
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

    for (i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_AXPY, start_time);
}

static void qw35_ref_add_f32(
    const qw35_backend_t *backend,
    const float *x,
    const float *y,
    float *out,
    size_t n) {
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

    for (i = 0; i < n; ++i) {
        out[i] = x[i] + y[i];
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_ADD, start_time);
}

static void qw35_ref_mul_f32(
    const qw35_backend_t *backend,
    const float *x,
    const float *y,
    float *out,
    size_t n) {
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

    for (i = 0; i < n; ++i) {
        out[i] = x[i] * y[i];
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_MUL, start_time);
}

static void qw35_ref_scale_f32(
    const qw35_backend_t *backend,
    const float *x,
    float alpha,
    float *out,
    size_t n) {
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

    for (i = 0; i < n; ++i) {
        out[i] = x[i] * alpha;
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_SCALE, start_time);
}

static void qw35_ref_ger_f32(
    const qw35_backend_t *backend,
    float alpha,
    const float *x,
    const float *y,
    float *a,
    size_t m,
    size_t n) {
    size_t row;
    size_t col;
    double start_time = qw35_backend_profile_start(backend);

    for (row = 0; row < m; ++row) {
        float scaled = alpha * x[row];
        for (col = 0; col < n; ++col) {
            a[row * n + col] += scaled * y[col];
        }
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GER, start_time);
}

static void qw35_ref_gemm_f16_f32accum(
    const qw35_backend_t *backend,
    const void *a, const void *b, float *c, size_t m, size_t n, size_t k) {
    (void)backend;
    (void)a;
    (void)b;
    (void)c;
    (void)m;
    (void)n;
    (void)k;
}

static qw35_status_t qw35_ref_rmsnorm(
    const qw35_backend_t *backend,
    const float *x, const float *weight, size_t n, float eps, float *out) {
    size_t i;
    float mean = 0.0f;
    float inv_rms;
    double start_time = qw35_backend_profile_start(backend);

    for (i = 0; i < n; ++i) {
        mean += x[i] * x[i];
    }
    mean /= (float)n;
    inv_rms = 1.0f / sqrtf(mean + eps);

    for (i = 0; i < n; ++i) {
        /* Match Qwen3NextRMSNorm semantics: learned offset applied as (1 + weight). */
        out[i] = x[i] * inv_rms * (1.0f + weight[i]);
    }

    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_RMSNORM, start_time);
    return QW35_OK;
}

static void qw35_ref_silu(const qw35_backend_t *backend, const float *x, float *out, size_t n) {
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

    for (i = 0; i < n; ++i) {
        out[i] = x[i] / (1.0f + expf(-x[i]));
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_SILU, start_time);
}

static void qw35_ref_softmax(const qw35_backend_t *backend, const float *x, float *out, size_t n) {
    float max_value = x[0];
    float sum = 0.0f;
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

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
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_SOFTMAX, start_time);
}

static void qw35_ref_rope_apply(
    const qw35_backend_t *backend,
    float *q, float *k, const float *cos, const float *sin,
    size_t num_heads, size_t head_dim, size_t rotary_dim) {
    size_t h;
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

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
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_ROPE, start_time);
}

static float qw35_ref_backend_dot_f32(
    const qw35_backend_t *backend,
    const float *x,
    const float *y,
    size_t n) {
    float result;
    double start_time = qw35_backend_profile_start(backend);

    result = qw35_ref_dot_f32(x, y, n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_DOT, start_time);
    return result;
}

static float qw35_ref_backend_dot_f16bf16_f32(
    const qw35_backend_t *backend,
    const float *x,
    const void *y,
    qw35_kv_cache_dtype_t y_dtype,
    size_t n) {
    const uint16_t *words = (const uint16_t *)y;
    float acc = 0.0f;
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

    if (x == NULL || y == NULL ||
        (y_dtype != QW35_KV_CACHE_DTYPE_F16 && y_dtype != QW35_KV_CACHE_DTYPE_BF16)) {
        qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_DOT, start_time);
        return 0.0f;
    }

    for (i = 0; i < n; ++i) {
        float rhs = y_dtype == QW35_KV_CACHE_DTYPE_F16
            ? qw35_f16_to_f32(words[i])
            : qw35_bf16_to_f32(words[i]);
        acc += x[i] * rhs;
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_DOT, start_time);
    return acc;
}

static void qw35_ref_axpy_f16bf16_f32(
    const qw35_backend_t *backend,
    float alpha,
    const void *x,
    qw35_kv_cache_dtype_t x_dtype,
    float *y,
    size_t n) {
    const uint16_t *words = (const uint16_t *)x;
    size_t i;
    double start_time = qw35_backend_profile_start(backend);

    if (x == NULL || y == NULL ||
        (x_dtype != QW35_KV_CACHE_DTYPE_F16 && x_dtype != QW35_KV_CACHE_DTYPE_BF16)) {
        qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_AXPY, start_time);
        return;
    }

    for (i = 0; i < n; ++i) {
        float value = x_dtype == QW35_KV_CACHE_DTYPE_F16
            ? qw35_f16_to_f32(words[i])
            : qw35_bf16_to_f32(words[i]);
        y[i] += alpha * value;
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_AXPY, start_time);
}

void qw35_backend_init_ref(qw35_backend_t *backend) {
    if (backend == NULL) {
        return;
    }

    backend->kind = QW35_BACKEND_REF;
    backend->ops.dot_f32 = qw35_ref_backend_dot_f32;
    backend->ops.dot_f16bf16_f32 = qw35_ref_backend_dot_f16bf16_f32;
    backend->ops.axpy_f32 = qw35_ref_axpy_f32;
    backend->ops.axpy_f16bf16_f32 = qw35_ref_axpy_f16bf16_f32;
    backend->ops.add_f32 = qw35_ref_add_f32;
    backend->ops.mul_f32 = qw35_ref_mul_f32;
    backend->ops.scale_f32 = qw35_ref_scale_f32;
    backend->ops.gemv_f32 = qw35_ref_gemv_f32;
    backend->ops.gemv_f32_transpose = qw35_ref_gemv_f32_transpose;
    backend->ops.gemm_f32 = qw35_ref_gemm_f32;
    backend->ops.gemm_f32_nt = qw35_ref_gemm_f32_nt;
    backend->ops.ger_f32 = qw35_ref_ger_f32;
    backend->ops.gemm_f16_f32accum = qw35_ref_gemm_f16_f32accum;
    backend->ops.rmsnorm_f32 = qw35_ref_rmsnorm;
    backend->ops.silu_f32 = qw35_ref_silu;
    backend->ops.softmax_f32 = qw35_ref_softmax;
    backend->ops.rope_apply_f32 = qw35_ref_rope_apply;
    backend->state = NULL;
    backend->destroy = NULL;
}

void qw35_backend_destroy(qw35_backend_t *backend) {
    qw35_backend_destroy_fn destroy;

    if (backend == NULL) {
        return;
    }

    destroy = backend->destroy;
    if (destroy != NULL) {
        destroy(backend);
    }
    qw35_backend_init_ref(backend);
}

#ifndef QW35_BUILD_METAL
qw35_status_t qw35_backend_init_metal(qw35_backend_t *backend) {
    (void)backend;
    return QW35_ERR_INVALID_ARGUMENT;
}

bool qw35_backend_metal_available(void) {
    return false;
}

bool qw35_backend_metal_use_gemv_default(void) {
    return false;
}

bool qw35_backend_metal_use_gemm_nt(size_t m, size_t n, size_t k) {
    (void)m;
    (void)n;
    (void)k;
    return false;
}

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
    float *output) {
    (void)backend;
    (void)input;
    (void)count;
    (void)input_dim;
    (void)gate_proj;
    (void)up_proj;
    (void)hidden_dim;
    (void)down_proj;
    (void)output_dim;
    (void)output;
    return QW35_ERR_INVALID_ARGUMENT;
}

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
    float *v_out) {
    (void)backend;
    (void)input;
    (void)count;
    (void)hidden_size;
    (void)q_proj;
    (void)q_proj_rows;
    (void)k_proj;
    (void)v_proj;
    (void)kv_rows;
    (void)q_gate;
    (void)k_out;
    (void)v_out;
    return QW35_ERR_INVALID_ARGUMENT;
}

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
    float **v_out) {
    (void)backend;
    (void)input;
    (void)count;
    (void)hidden_size;
    (void)q_proj;
    (void)q_proj_rows;
    (void)k_proj;
    (void)v_proj;
    (void)kv_rows;
    (void)q_gate;
    (void)k_out;
    (void)v_out;
    return QW35_ERR_INVALID_ARGUMENT;
}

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
    float *proj_ba) {
    (void)backend;
    (void)input;
    (void)count;
    (void)hidden_size;
    (void)in_proj_qkvz;
    (void)proj_qkvz_rows;
    (void)in_proj_ba;
    (void)proj_ba_rows;
    (void)proj_qkvz;
    (void)proj_ba;
    return QW35_ERR_INVALID_ARGUMENT;
}

bool qw35_backend_metal_can_alias_bytes(const void *ptr, size_t bytes, size_t page_size) {
    (void)ptr;
    (void)bytes;
    (void)page_size;
    return false;
}

bool qw35_backend_metal_alias_mapped_range(
    const void *mapping_base,
    size_t mapping_size,
    const void *ptr,
    size_t bytes,
    size_t page_size,
    const void **out_alias_base,
    size_t *out_alias_length,
    size_t *out_alias_offset) {
    (void)mapping_base;
    (void)mapping_size;
    (void)ptr;
    (void)bytes;
    (void)page_size;
    (void)out_alias_base;
    (void)out_alias_length;
    (void)out_alias_offset;
    return false;
}

void qw35_backend_set_pack_mapping(
    qw35_backend_t *backend,
    const void *mapping_base,
    size_t mapping_size,
    size_t page_size) {
    (void)backend;
    (void)mapping_base;
    (void)mapping_size;
    (void)page_size;
}
#endif
