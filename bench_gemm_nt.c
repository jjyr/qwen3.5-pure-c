#include "backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct qw35_shape_s {
    size_t m;
    size_t n;
    size_t k;
} qw35_shape_t;

static double qw35_now_seconds(void) {
    struct timespec ts;

    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static int qw35_parse_positive_int(const char *text, int *out_value) {
    char *endptr;
    long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }
    parsed = strtol(text, &endptr, 10);
    if (endptr == text || *endptr != '\0' || parsed <= 0L || parsed > 2147483647L) {
        return 0;
    }
    *out_value = (int)parsed;
    return 1;
}

static int qw35_backend_kind_from_name(const char *name, qw35_backend_kind_t *out_kind) {
    if (name == NULL || out_kind == NULL) {
        return 0;
    }
    if (strcmp(name, "ref") == 0) {
        *out_kind = QW35_BACKEND_REF;
        return 1;
    }
    if (strcmp(name, "accelerate") == 0) {
        *out_kind = QW35_BACKEND_ACCELERATE;
        return 1;
    }
    if (strcmp(name, "metal") == 0) {
        *out_kind = QW35_BACKEND_METAL;
        return 1;
    }
    return 0;
}

static void qw35_fill_input(float *buffer, size_t count, float scale) {
    size_t i;

    if (buffer == NULL) {
        return;
    }
    for (i = 0; i < count; ++i) {
        buffer[i] = (float)((int)(i % 17U) - 8) * scale;
    }
}

static void qw35_print_help(void) {
    puts("bench_gemm_nt");
#if defined(QW35_BUILD_METAL)
    puts("  --backend <ref|accelerate|metal>");
#else
    puts("  --backend <ref|accelerate>");
#endif
    puts("  --m <rows>");
    puts("  --n <cols>");
    puts("  --k <inner>");
    puts("  --iters <count>");
    puts("  --warmup <count>");
}

int main(int argc, char **argv) {
    const char *backend_name = "accelerate";
    qw35_backend_kind_t backend_kind = QW35_BACKEND_REF;
    qw35_backend_t backend = {0};
    qw35_shape_t shape = {0};
    int iters = 20;
    int warmup = 3;
    float *a = NULL;
    float *b = NULL;
    float *c = NULL;
    double start_time;
    double elapsed;
    double gflops;
    int i;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0) {
            qw35_print_help();
            return 0;
        }
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            backend_name = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--m") == 0 && i + 1 < argc) {
            int parsed = 0;
            if (!qw35_parse_positive_int(argv[++i], &parsed)) {
                fprintf(stderr, "invalid --m\n");
                return 1;
            }
            shape.m = (size_t)parsed;
            continue;
        }
        if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            int parsed = 0;
            if (!qw35_parse_positive_int(argv[++i], &parsed)) {
                fprintf(stderr, "invalid --n\n");
                return 1;
            }
            shape.n = (size_t)parsed;
            continue;
        }
        if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            int parsed = 0;
            if (!qw35_parse_positive_int(argv[++i], &parsed)) {
                fprintf(stderr, "invalid --k\n");
                return 1;
            }
            shape.k = (size_t)parsed;
            continue;
        }
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            if (!qw35_parse_positive_int(argv[++i], &iters)) {
                fprintf(stderr, "invalid --iters\n");
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (!qw35_parse_positive_int(argv[++i], &warmup)) {
                fprintf(stderr, "invalid --warmup\n");
                return 1;
            }
            continue;
        }
    }

    if (shape.m == 0U || shape.n == 0U || shape.k == 0U) {
        fprintf(stderr, "missing --m/--n/--k\n");
        return 1;
    }
    if (!qw35_backend_kind_from_name(backend_name, &backend_kind)) {
        fprintf(stderr, "unsupported --backend\n");
        return 1;
    }

    switch (backend_kind) {
        case QW35_BACKEND_REF:
            qw35_backend_init_ref(&backend);
            break;
        case QW35_BACKEND_ACCELERATE:
            if (!qw35_backend_accelerate_available()) {
                fprintf(stderr, "accelerate backend unavailable\n");
                return 1;
            }
            qw35_backend_init_accelerate(&backend);
            break;
        case QW35_BACKEND_METAL:
#if defined(QW35_BUILD_METAL)
            if (!qw35_backend_metal_available()) {
                fprintf(stderr, "metal backend unavailable\n");
                return 1;
            }
            if (qw35_backend_init_metal(&backend) != QW35_OK) {
                fprintf(stderr, "failed to init metal backend\n");
                return 1;
            }
#else
            fprintf(stderr, "metal backend unavailable\n");
            return 1;
#endif
            break;
        default:
            return 1;
    }

    a = (float *)malloc(shape.m * shape.k * sizeof(float));
    b = (float *)malloc(shape.n * shape.k * sizeof(float));
    c = (float *)malloc(shape.m * shape.n * sizeof(float));
    if (a == NULL || b == NULL || c == NULL) {
        fprintf(stderr, "allocation failed\n");
        qw35_backend_destroy(&backend);
        free(a);
        free(b);
        free(c);
        return 1;
    }

    qw35_fill_input(a, shape.m * shape.k, 0.03125f);
    qw35_fill_input(b, shape.n * shape.k, 0.015625f);

    for (i = 0; i < warmup; ++i) {
        backend.ops.gemm_f32_nt(&backend, a, b, c, shape.m, shape.n, shape.k);
    }

    start_time = qw35_now_seconds();
    for (i = 0; i < iters; ++i) {
        backend.ops.gemm_f32_nt(&backend, a, b, c, shape.m, shape.n, shape.k);
    }
    elapsed = qw35_now_seconds() - start_time;
    gflops = (2.0 * (double)shape.m * (double)shape.n * (double)shape.k * (double)iters) /
        (elapsed * 1000000000.0);

    printf(
        "backend=%s m=%zu n=%zu k=%zu iters=%d avg_ms=%.6f gflops=%.3f checksum=%.6f\n",
        backend_name,
        shape.m,
        shape.n,
        shape.k,
        iters,
        elapsed * 1000.0 / (double)iters,
        gflops,
        c[0]);

    qw35_backend_destroy(&backend);
    free(a);
    free(b);
    free(c);
    return 0;
}
