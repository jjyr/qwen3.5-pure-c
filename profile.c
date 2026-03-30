#include "profile.h"

#include <string.h>
#include <time.h>

static const char *const QW35_PROFILE_RUNTIME_NAMES[QW35_PROFILE_RUNTIME_COUNT] = {
    "layer_norm",
    "full_attention",
    "linear_attention",
    "mlp",
    "lm_head",
};

static const char *const QW35_PROFILE_BACKEND_NAMES[QW35_PROFILE_BACKEND_COUNT] = {
    "dot",
    "axpy",
    "add",
    "mul",
    "scale",
    "gemv",
    "gemv_t",
    "gemm",
    "gemm_nt",
    "ger",
    "rmsnorm",
    "silu",
    "softmax",
    "rope",
};

static const char *const QW35_PROFILE_METAL_NAMES[QW35_PROFILE_METAL_COUNT] = {
    "copy_in",
    "sync",
    "copy_out",
};

const char *qw35_profile_phase_name(qw35_profile_phase_t phase) {
    switch (phase) {
        case QW35_PROFILE_PHASE_PREFILL:
            return "prefill";
        case QW35_PROFILE_PHASE_DECODE:
            return "decode";
        default:
            return NULL;
    }
}

const char *qw35_profile_runtime_bucket_name(qw35_profile_runtime_bucket_t bucket) {
    if (bucket >= QW35_PROFILE_RUNTIME_COUNT) {
        return NULL;
    }
    return QW35_PROFILE_RUNTIME_NAMES[bucket];
}

const char *qw35_profile_backend_bucket_name(qw35_profile_backend_bucket_t bucket) {
    if (bucket >= QW35_PROFILE_BACKEND_COUNT) {
        return NULL;
    }
    return QW35_PROFILE_BACKEND_NAMES[bucket];
}

const char *qw35_profile_metal_bucket_name(qw35_profile_metal_bucket_t bucket) {
    if (bucket >= QW35_PROFILE_METAL_COUNT) {
        return NULL;
    }
    return QW35_PROFILE_METAL_NAMES[bucket];
}

double qw35_profile_now_seconds(void) {
    struct timespec ts;

    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

void qw35_profile_reset(qw35_profile_t *profile) {
    int enabled;

    if (profile == NULL) {
        return;
    }
    enabled = profile->enabled;
    memset(profile, 0, sizeof(*profile));
    profile->enabled = enabled;
    profile->phase = QW35_PROFILE_PHASE_NONE;
}

void qw35_profile_set_enabled(qw35_profile_t *profile, int enabled) {
    if (profile == NULL) {
        return;
    }
    qw35_profile_reset(profile);
    profile->enabled = enabled ? 1 : 0;
}

void qw35_profile_set_phase(qw35_profile_t *profile, qw35_profile_phase_t phase) {
    if (profile == NULL || !profile->enabled) {
        return;
    }
    profile->phase = phase;
}

static void qw35_profile_add_stat(qw35_profile_stat_t *stat, double seconds) {
    if (stat == NULL || seconds < 0.0) {
        return;
    }
    stat->seconds += seconds;
    stat->calls += 1U;
}

void qw35_profile_add_runtime(
    qw35_profile_t *profile,
    qw35_profile_runtime_bucket_t bucket,
    double seconds) {
    if (profile == NULL || !profile->enabled || profile->phase >= QW35_PROFILE_PHASE_COUNT ||
        bucket >= QW35_PROFILE_RUNTIME_COUNT) {
        return;
    }
    qw35_profile_add_stat(&profile->runtime[profile->phase][bucket], seconds);
}

void qw35_profile_add_backend(
    qw35_profile_t *profile,
    qw35_profile_backend_bucket_t bucket,
    double seconds) {
    if (profile == NULL || !profile->enabled || profile->phase >= QW35_PROFILE_PHASE_COUNT ||
        bucket >= QW35_PROFILE_BACKEND_COUNT) {
        return;
    }
    qw35_profile_add_stat(&profile->backend[profile->phase][bucket], seconds);
}

void qw35_profile_add_metal(
    qw35_profile_t *profile,
    qw35_profile_metal_bucket_t bucket,
    double seconds) {
    if (profile == NULL || !profile->enabled || profile->phase >= QW35_PROFILE_PHASE_COUNT ||
        bucket >= QW35_PROFILE_METAL_COUNT) {
        return;
    }
    qw35_profile_add_stat(&profile->metal[profile->phase][bucket], seconds);
}

static double qw35_profile_runtime_total(const qw35_profile_t *profile, qw35_profile_phase_t phase) {
    double total = 0.0;
    size_t i;

    if (profile == NULL || phase >= QW35_PROFILE_PHASE_COUNT) {
        return 0.0;
    }
    for (i = 0; i < QW35_PROFILE_RUNTIME_COUNT; ++i) {
        total += profile->runtime[phase][i].seconds;
    }
    return total;
}

static uint64_t qw35_profile_runtime_calls(const qw35_profile_t *profile, qw35_profile_phase_t phase) {
    uint64_t total = 0U;
    size_t i;

    if (profile == NULL || phase >= QW35_PROFILE_PHASE_COUNT) {
        return 0U;
    }
    for (i = 0; i < QW35_PROFILE_RUNTIME_COUNT; ++i) {
        total += profile->runtime[phase][i].calls;
    }
    return total;
}

static double qw35_profile_backend_total(const qw35_profile_t *profile, qw35_profile_phase_t phase) {
    double total = 0.0;
    size_t i;

    if (profile == NULL || phase >= QW35_PROFILE_PHASE_COUNT) {
        return 0.0;
    }
    for (i = 0; i < QW35_PROFILE_BACKEND_COUNT; ++i) {
        total += profile->backend[phase][i].seconds;
    }
    return total;
}

static uint64_t qw35_profile_backend_calls(const qw35_profile_t *profile, qw35_profile_phase_t phase) {
    uint64_t total = 0U;
    size_t i;

    if (profile == NULL || phase >= QW35_PROFILE_PHASE_COUNT) {
        return 0U;
    }
    for (i = 0; i < QW35_PROFILE_BACKEND_COUNT; ++i) {
        total += profile->backend[phase][i].calls;
    }
    return total;
}

static double qw35_profile_metal_total(const qw35_profile_t *profile, qw35_profile_phase_t phase) {
    double total = 0.0;
    size_t i;

    if (profile == NULL || phase >= QW35_PROFILE_PHASE_COUNT) {
        return 0.0;
    }
    for (i = 0; i < QW35_PROFILE_METAL_COUNT; ++i) {
        total += profile->metal[phase][i].seconds;
    }
    return total;
}

static uint64_t qw35_profile_metal_calls(const qw35_profile_t *profile, qw35_profile_phase_t phase) {
    uint64_t total = 0U;
    size_t i;

    if (profile == NULL || phase >= QW35_PROFILE_PHASE_COUNT) {
        return 0U;
    }
    for (i = 0; i < QW35_PROFILE_METAL_COUNT; ++i) {
        total += profile->metal[phase][i].calls;
    }
    return total;
}

static void qw35_profile_print_runtime(
    FILE *stream,
    const qw35_profile_t *profile,
    qw35_profile_phase_t phase) {
    double total = qw35_profile_runtime_total(profile, phase);
    uint64_t calls = qw35_profile_runtime_calls(profile, phase);
    size_t i;

    if (stream == NULL || calls == 0U) {
        return;
    }
    fprintf(stream, "  runtime total_s=%.6f\n", total);
    for (i = 0; i < QW35_PROFILE_RUNTIME_COUNT; ++i) {
        const qw35_profile_stat_t *stat = &profile->runtime[phase][i];
        if (stat->calls == 0U) {
            continue;
        }
        fprintf(
            stream,
            "    runtime.%s calls=%llu s=%.6f pct=%.1f\n",
            QW35_PROFILE_RUNTIME_NAMES[i],
            (unsigned long long)stat->calls,
            stat->seconds,
            total > 0.0 ? (stat->seconds * 100.0 / total) : 0.0);
    }
}

static void qw35_profile_print_backend(
    FILE *stream,
    const qw35_profile_t *profile,
    qw35_profile_phase_t phase) {
    double total = qw35_profile_backend_total(profile, phase);
    uint64_t calls = qw35_profile_backend_calls(profile, phase);
    size_t i;

    if (stream == NULL || calls == 0U) {
        return;
    }
    fprintf(stream, "  backend total_s=%.6f\n", total);
    for (i = 0; i < QW35_PROFILE_BACKEND_COUNT; ++i) {
        const qw35_profile_stat_t *stat = &profile->backend[phase][i];
        if (stat->calls == 0U) {
            continue;
        }
        fprintf(
            stream,
            "    backend.%s calls=%llu s=%.6f pct=%.1f\n",
            QW35_PROFILE_BACKEND_NAMES[i],
            (unsigned long long)stat->calls,
            stat->seconds,
            total > 0.0 ? (stat->seconds * 100.0 / total) : 0.0);
    }
}

static void qw35_profile_print_metal(
    FILE *stream,
    const qw35_profile_t *profile,
    qw35_profile_phase_t phase) {
    double total = qw35_profile_metal_total(profile, phase);
    uint64_t calls = qw35_profile_metal_calls(profile, phase);
    size_t i;

    if (stream == NULL || calls == 0U) {
        return;
    }
    fprintf(stream, "  metal total_s=%.6f\n", total);
    for (i = 0; i < QW35_PROFILE_METAL_COUNT; ++i) {
        const qw35_profile_stat_t *stat = &profile->metal[phase][i];
        if (stat->calls == 0U) {
            continue;
        }
        fprintf(
            stream,
            "    metal.%s calls=%llu s=%.6f pct=%.1f\n",
            QW35_PROFILE_METAL_NAMES[i],
            (unsigned long long)stat->calls,
            stat->seconds,
            total > 0.0 ? (stat->seconds * 100.0 / total) : 0.0);
    }
}

void qw35_profile_print_phase_summary(
    FILE *stream,
    const qw35_profile_t *profile,
    qw35_profile_phase_t phase,
    double wall_seconds) {
    const char *phase_name;

    if (stream == NULL || profile == NULL || !profile->enabled || phase >= QW35_PROFILE_PHASE_COUNT) {
        return;
    }

    phase_name = qw35_profile_phase_name(phase);
    if (phase_name == NULL) {
        return;
    }
    fprintf(stream, "profile[%s] wall_s=%.6f\n", phase_name, wall_seconds);
    qw35_profile_print_runtime(stream, profile, phase);
    qw35_profile_print_backend(stream, profile, phase);
    qw35_profile_print_metal(stream, profile, phase);
}
