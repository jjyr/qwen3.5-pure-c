#ifndef QW35_PROFILE_H
#define QW35_PROFILE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qw35_profile_phase_e {
    QW35_PROFILE_PHASE_PREFILL = 0,
    QW35_PROFILE_PHASE_DECODE = 1,
    QW35_PROFILE_PHASE_COUNT = 2,
    QW35_PROFILE_PHASE_NONE = 3,
} qw35_profile_phase_t;

typedef enum qw35_profile_runtime_bucket_e {
    QW35_PROFILE_RUNTIME_LAYER_NORM = 0,
    QW35_PROFILE_RUNTIME_FULL_ATTENTION = 1,
    QW35_PROFILE_RUNTIME_LINEAR_ATTENTION = 2,
    QW35_PROFILE_RUNTIME_MLP = 3,
    QW35_PROFILE_RUNTIME_LM_HEAD = 4,
    QW35_PROFILE_RUNTIME_COUNT = 5,
} qw35_profile_runtime_bucket_t;

typedef enum qw35_profile_backend_bucket_e {
    QW35_PROFILE_BACKEND_DOT = 0,
    QW35_PROFILE_BACKEND_AXPY = 1,
    QW35_PROFILE_BACKEND_ADD = 2,
    QW35_PROFILE_BACKEND_MUL = 3,
    QW35_PROFILE_BACKEND_SCALE = 4,
    QW35_PROFILE_BACKEND_GEMV = 5,
    QW35_PROFILE_BACKEND_GEMV_T = 6,
    QW35_PROFILE_BACKEND_GEMM = 7,
    QW35_PROFILE_BACKEND_GEMM_NT = 8,
    QW35_PROFILE_BACKEND_GER = 9,
    QW35_PROFILE_BACKEND_RMSNORM = 10,
    QW35_PROFILE_BACKEND_SILU = 11,
    QW35_PROFILE_BACKEND_SOFTMAX = 12,
    QW35_PROFILE_BACKEND_ROPE = 13,
    QW35_PROFILE_BACKEND_COUNT = 14,
} qw35_profile_backend_bucket_t;

typedef enum qw35_profile_metal_bucket_e {
    QW35_PROFILE_METAL_COPY_IN = 0,
    QW35_PROFILE_METAL_SYNC = 1,
    QW35_PROFILE_METAL_COPY_OUT = 2,
    QW35_PROFILE_METAL_COUNT = 3,
} qw35_profile_metal_bucket_t;

typedef struct qw35_profile_stat_s {
    double seconds;
    uint64_t calls;
} qw35_profile_stat_t;

typedef struct qw35_profile_s {
    int enabled;
    qw35_profile_phase_t phase;
    qw35_profile_stat_t runtime[QW35_PROFILE_PHASE_COUNT][QW35_PROFILE_RUNTIME_COUNT];
    qw35_profile_stat_t backend[QW35_PROFILE_PHASE_COUNT][QW35_PROFILE_BACKEND_COUNT];
    qw35_profile_stat_t metal[QW35_PROFILE_PHASE_COUNT][QW35_PROFILE_METAL_COUNT];
} qw35_profile_t;

const char *qw35_profile_phase_name(qw35_profile_phase_t phase);
const char *qw35_profile_runtime_bucket_name(qw35_profile_runtime_bucket_t bucket);
const char *qw35_profile_backend_bucket_name(qw35_profile_backend_bucket_t bucket);
const char *qw35_profile_metal_bucket_name(qw35_profile_metal_bucket_t bucket);
double qw35_profile_now_seconds(void);
void qw35_profile_reset(qw35_profile_t *profile);
void qw35_profile_set_enabled(qw35_profile_t *profile, int enabled);
void qw35_profile_set_phase(qw35_profile_t *profile, qw35_profile_phase_t phase);
void qw35_profile_add_runtime(
    qw35_profile_t *profile,
    qw35_profile_runtime_bucket_t bucket,
    double seconds);
void qw35_profile_add_backend(
    qw35_profile_t *profile,
    qw35_profile_backend_bucket_t bucket,
    double seconds);
void qw35_profile_add_metal(
    qw35_profile_t *profile,
    qw35_profile_metal_bucket_t bucket,
    double seconds);
void qw35_profile_print_phase_summary(
    FILE *stream,
    const qw35_profile_t *profile,
    qw35_profile_phase_t phase,
    double wall_seconds);

#ifdef __cplusplus
}
#endif

#endif
