#include "backend.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <string.h>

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

static void qw35_accelerate_gemm_f32(
    const qw35_backend_t *backend,
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        (int)m,
        (int)n,
        (int)k,
        1.0f,
        a,
        (int)k,
        b,
        (int)n,
        0.0f,
        c,
        (int)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMM, start_time);
}

static void qw35_accelerate_gemm_f32_nt(
    const qw35_backend_t *backend,
    const float *a, const float *b, float *c, size_t m, size_t n, size_t k) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        (int)m,
        (int)n,
        (int)k,
        1.0f,
        a,
        (int)k,
        b,
        (int)k,
        0.0f,
        c,
        (int)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMM_NT, start_time);
}

static void qw35_accelerate_gemv_f32(
    const qw35_backend_t *backend,
    const float *a, const float *x, float *y, size_t m, size_t k) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    cblas_sgemv(
        CblasRowMajor,
        CblasNoTrans,
        (int)m,
        (int)k,
        1.0f,
        a,
        (int)k,
        x,
        1,
        0.0f,
        y,
        1);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMV, start_time);
}

static void qw35_accelerate_gemv_f32_transpose(
    const qw35_backend_t *backend,
    const float *a,
    const float *x,
    float *y,
    size_t m,
    size_t n) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    cblas_sgemv(
        CblasRowMajor,
        CblasTrans,
        (int)m,
        (int)n,
        1.0f,
        a,
        (int)n,
        x,
        1,
        0.0f,
        y,
        1);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GEMV_T, start_time);
}

static float qw35_accelerate_dot_f32(
    const qw35_backend_t *backend,
    const float *x,
    const float *y,
    size_t n) {
    float out = 0.0f;
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;

    vDSP_dotpr(x, 1, y, 1, &out, (vDSP_Length)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_DOT, start_time);
    return out;
}

static float qw35_accelerate_dot_f16bf16_f32(
    const qw35_backend_t *backend,
    const float *x,
    const void *y,
    qw35_kv_cache_dtype_t y_dtype,
    size_t n) {
    const uint16_t *words = (const uint16_t *)y;
    float out = 0.0f;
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
        out += x[i] * rhs;
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_DOT, start_time);
    return out;
}

static void qw35_accelerate_axpy_f32(
    const qw35_backend_t *backend,
    float alpha,
    const float *x,
    float *y,
    size_t n) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    vDSP_vsma(x, 1, &alpha, y, 1, y, 1, (vDSP_Length)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_AXPY, start_time);
}

static void qw35_accelerate_axpy_f16bf16_f32(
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

static void qw35_accelerate_add_f32(
    const qw35_backend_t *backend,
    const float *x,
    const float *y,
    float *out,
    size_t n) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    vDSP_vadd(x, 1, y, 1, out, 1, (vDSP_Length)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_ADD, start_time);
}

static void qw35_accelerate_mul_f32(
    const qw35_backend_t *backend,
    const float *x,
    const float *y,
    float *out,
    size_t n) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    vDSP_vmul(x, 1, y, 1, out, 1, (vDSP_Length)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_MUL, start_time);
}

static void qw35_accelerate_scale_f32(
    const qw35_backend_t *backend,
    const float *x,
    float alpha,
    float *out,
    size_t n) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    vDSP_vsmul(x, 1, &alpha, out, 1, (vDSP_Length)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_SCALE, start_time);
}

static void qw35_accelerate_ger_f32(
    const qw35_backend_t *backend,
    float alpha,
    const float *x,
    const float *y,
    float *a,
    size_t m,
    size_t n) {
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;
    cblas_sger(
        CblasRowMajor,
        (int)m,
        (int)n,
        alpha,
        x,
        1,
        y,
        1,
        a,
        (int)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_GER, start_time);
}

static qw35_status_t qw35_accelerate_rmsnorm_f32(
    const qw35_backend_t *backend,
    const float *x, const float *weight, size_t n, float eps, float *out) {
    float mean = 0.0f;
    float inv_rms;
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;

    if (x == NULL || weight == NULL || out == NULL || n == 0U) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    vDSP_dotpr(x, 1, x, 1, &mean, (vDSP_Length)n);
    mean /= (float)n;
    inv_rms = 1.0f / sqrtf(mean + eps);
    vDSP_vsmul(x, 1, &inv_rms, out, 1, (vDSP_Length)n);
    vDSP_vma(out, 1, weight, 1, out, 1, out, 1, (vDSP_Length)n);
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_RMSNORM, start_time);
    return QW35_OK;
}

static void qw35_accelerate_silu_f32(
    const qw35_backend_t *backend,
    const float *x,
    float *out,
    size_t n) {
    enum { QW35_SILU_CHUNK = 1024 };
    float exp_buf[QW35_SILU_CHUNK];
    size_t offset = 0U;
    double start_time = qw35_backend_profile_start(backend);
    (void)backend;

    while (offset < n) {
        int count_i;
        size_t i;
        size_t count = n - offset;

        if (count > QW35_SILU_CHUNK) {
            count = QW35_SILU_CHUNK;
        }
        for (i = 0; i < count; ++i) {
            exp_buf[i] = -x[offset + i];
        }
        count_i = (int)count;
        vvexpf(exp_buf, exp_buf, &count_i);
        for (i = 0; i < count; ++i) {
            float value = x[offset + i];
            out[offset + i] = value / (1.0f + exp_buf[i]);
        }
        offset += count;
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_SILU, start_time);
}

static void qw35_accelerate_softmax_f32(
    const qw35_backend_t *backend,
    const float *x,
    float *out,
    size_t n) {
    float max_value;
    float sum = 0.0f;
    float scale;
    size_t i;
    int count_i;
    double start_time = qw35_backend_profile_start(backend);

    if (n == 0U) {
        return;
    }
    if (n < 256U) {
        max_value = x[0];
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
        scale = 1.0f / sum;
        for (i = 0; i < n; ++i) {
            out[i] *= scale;
        }
        qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_SOFTMAX, start_time);
        return;
    }

    max_value = x[0];
    vDSP_maxv(x, 1, &max_value, (vDSP_Length)n);
    if (x != out) {
        memcpy(out, x, n * sizeof(float));
    }
    {
        float neg_max = -max_value;
        vDSP_vsadd(out, 1, &neg_max, out, 1, (vDSP_Length)n);
    }
    count_i = (int)n;
    vvexpf(out, out, &count_i);
    vDSP_sve(out, 1, &sum, (vDSP_Length)n);
    if (sum == 0.0f) {
        return;
    }
    scale = 1.0f / sum;
    vDSP_vsmul(out, 1, &scale, out, 1, (vDSP_Length)n);
    for (i = 0; i < n; ++i) {
        if (!isfinite(out[i])) {
            out[i] = 0.0f;
        }
    }
    qw35_backend_profile_finish(backend, QW35_PROFILE_BACKEND_SOFTMAX, start_time);
}

static void qw35_accelerate_gemm_f16_f32accum(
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

void qw35_backend_init_accelerate(qw35_backend_t *backend) {
    if (backend == NULL) {
        return;
    }

    qw35_backend_init_ref(backend);
    backend->kind = QW35_BACKEND_ACCELERATE;
    backend->ops.dot_f32 = qw35_accelerate_dot_f32;
    backend->ops.dot_f16bf16_f32 = qw35_accelerate_dot_f16bf16_f32;
    backend->ops.axpy_f32 = qw35_accelerate_axpy_f32;
    backend->ops.axpy_f16bf16_f32 = qw35_accelerate_axpy_f16bf16_f32;
    backend->ops.add_f32 = qw35_accelerate_add_f32;
    backend->ops.mul_f32 = qw35_accelerate_mul_f32;
    backend->ops.scale_f32 = qw35_accelerate_scale_f32;
    backend->ops.gemv_f32 = qw35_accelerate_gemv_f32;
    backend->ops.gemv_f32_transpose = qw35_accelerate_gemv_f32_transpose;
    backend->ops.gemm_f32 = qw35_accelerate_gemm_f32;
    backend->ops.gemm_f32_nt = qw35_accelerate_gemm_f32_nt;
    backend->ops.ger_f32 = qw35_accelerate_ger_f32;
    backend->ops.gemm_f16_f32accum = qw35_accelerate_gemm_f16_f32accum;
    backend->ops.rmsnorm_f32 = qw35_accelerate_rmsnorm_f32;
    backend->ops.silu_f32 = qw35_accelerate_silu_f32;
    backend->ops.softmax_f32 = qw35_accelerate_softmax_f32;
}

bool qw35_backend_accelerate_available(void) {
    return true;
}

qw35_status_t qw35_backend_parity_check(void) {
    const float a[6] = {1, 2, 3, 4, 5, 6};
    const float b[6] = {7, 8, 9, 10, 11, 12};
    const float x[3] = {2, -1, 0.5f};
    const float w[4] = {1, 0, 0, 1};
    const float dot_x[3] = {1, 2, 3};
    const float dot_y[3] = {4, 5, 6};
    const float weight[3] = {0.5f, 1.0f, -0.5f};
    const float logits[3] = {1.0f, 0.0f, -1.0f};
    float ref_out[4] = {0};
    float acc_out[4] = {0};
    float ref_vec[2] = {0};
    float acc_vec[2] = {0};
    float ref_nt[6] = {0};
    float acc_nt[6] = {0};
    float ref_axpy[3] = {1, 1, 1};
    float acc_axpy[3] = {1, 1, 1};
    float ref_add[3] = {0};
    float acc_add[3] = {0};
    float ref_mul[3] = {0};
    float acc_mul[3] = {0};
    float ref_scale[3] = {0};
    float acc_scale[3] = {0};
    float ref_norm[3] = {0};
    float acc_norm[3] = {0};
    float ref_softmax[3] = {0};
    float acc_softmax[3] = {0};
    float ref_silu[4] = {0};
    float acc_silu[4] = {0};
    float silu_inplace[4] = {-3.0f, -0.5f, 0.5f, 3.0f};
    const float silu_input[4] = {-3.0f, -0.5f, 0.5f, 3.0f};
    qw35_backend_t ref_backend = {0};
    qw35_backend_t acc_backend = {0};
    size_t i;

    qw35_backend_init_ref(&ref_backend);
    qw35_backend_init_accelerate(&acc_backend);
    ref_backend.ops.gemm_f32(&ref_backend, a, b, ref_out, 2, 2, 3);
    acc_backend.ops.gemm_f32(&acc_backend, a, b, acc_out, 2, 2, 3);

    for (i = 0; i < 4; ++i) {
        if (fabsf(ref_out[i] - acc_out[i]) > 1e-5f) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    ref_backend.ops.gemv_f32(&ref_backend, a, x, ref_vec, 2, 3);
    acc_backend.ops.gemv_f32(&acc_backend, a, x, acc_vec, 2, 3);
    for (i = 0; i < 2; ++i) {
        if (fabsf(ref_vec[i] - acc_vec[i]) > 1e-5f) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    ref_backend.ops.gemm_f32_nt(&ref_backend, a, w, ref_nt, 3, 2, 2);
    acc_backend.ops.gemm_f32_nt(&acc_backend, a, w, acc_nt, 3, 2, 2);
    for (i = 0; i < 6; ++i) {
        if (fabsf(ref_nt[i] - acc_nt[i]) > 1e-5f) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    if (fabsf(
            ref_backend.ops.dot_f32(&ref_backend, dot_x, dot_y, 3) -
            acc_backend.ops.dot_f32(&acc_backend, dot_x, dot_y, 3)) > 1e-5f) {
        return QW35_ERR_INVALID_ARGUMENT;
    }

    ref_backend.ops.axpy_f32(&ref_backend, 0.5f, dot_x, ref_axpy, 3);
    acc_backend.ops.axpy_f32(&acc_backend, 0.5f, dot_x, acc_axpy, 3);
    for (i = 0; i < 3; ++i) {
        if (fabsf(ref_axpy[i] - acc_axpy[i]) > 1e-5f) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    ref_backend.ops.add_f32(&ref_backend, dot_x, dot_y, ref_add, 3);
    acc_backend.ops.add_f32(&acc_backend, dot_x, dot_y, acc_add, 3);
    ref_backend.ops.mul_f32(&ref_backend, dot_x, dot_y, ref_mul, 3);
    acc_backend.ops.mul_f32(&acc_backend, dot_x, dot_y, acc_mul, 3);
    ref_backend.ops.scale_f32(&ref_backend, dot_x, 0.5f, ref_scale, 3);
    acc_backend.ops.scale_f32(&acc_backend, dot_x, 0.5f, acc_scale, 3);
    ref_backend.ops.rmsnorm_f32(&ref_backend, dot_x, weight, 3, 1e-6f, ref_norm);
    acc_backend.ops.rmsnorm_f32(&acc_backend, dot_x, weight, 3, 1e-6f, acc_norm);
    ref_backend.ops.softmax_f32(&ref_backend, logits, ref_softmax, 3);
    acc_backend.ops.softmax_f32(&acc_backend, logits, acc_softmax, 3);
    ref_backend.ops.silu_f32(&ref_backend, silu_input, ref_silu, 4);
    acc_backend.ops.silu_f32(&acc_backend, silu_input, acc_silu, 4);
    acc_backend.ops.silu_f32(&acc_backend, silu_inplace, silu_inplace, 4);
    for (i = 0; i < 3; ++i) {
        if (fabsf(ref_add[i] - acc_add[i]) > 1e-5f ||
            fabsf(ref_mul[i] - acc_mul[i]) > 1e-5f ||
            fabsf(ref_scale[i] - acc_scale[i]) > 1e-5f ||
            fabsf(ref_norm[i] - acc_norm[i]) > 1e-5f ||
            fabsf(ref_softmax[i] - acc_softmax[i]) > 1e-5f) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }
    for (i = 0; i < 4; ++i) {
        if (fabsf(ref_silu[i] - acc_silu[i]) > 1e-5f ||
            fabsf(ref_silu[i] - silu_inplace[i]) > 1e-5f) {
            return QW35_ERR_INVALID_ARGUMENT;
        }
    }

    return QW35_OK;
}
