#include "backend.h"
#include "session.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct qw35_bench_run_s {
    size_t prompt_tokens;
    size_t depth_tokens;
    size_t decode_steps;
    double prefill_seconds;
    double sample_seconds;
    double decode_seconds;
    double wall_seconds;
    int decode_includes_sampling;
    int has_profile;
    qw35_profile_t profile;
} qw35_bench_run_t;

typedef struct qw35_metric_summary_s {
    double avg;
    double min;
    double max;
    double stddev;
} qw35_metric_summary_t;

typedef struct qw35_profile_json_s {
    const char *path;
    int enabled;
} qw35_profile_json_t;

static double qw35_now_seconds(void) {
    struct timespec ts;

    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static char *qw35_build_chat_prompt(const char *system_prompt, const char *user_prompt) {
    static const char *assistant_prefix = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const char *system_head = "<|im_start|>system\n";
    const char *user_head = "<|im_start|>user\n";
    const char *im_end = "<|im_end|>\n";
    size_t total = strlen(user_head) + strlen(user_prompt) + strlen(im_end) + strlen(assistant_prefix) + 1U;
    char *buffer;

    if (system_prompt != NULL && system_prompt[0] != '\0') {
        total += strlen(system_head) + strlen(system_prompt) + strlen(im_end);
    }

    buffer = (char *)calloc(total, sizeof(char));
    if (buffer == NULL) {
        return NULL;
    }

    if (system_prompt != NULL && system_prompt[0] != '\0') {
        strcat(buffer, system_head);
        strcat(buffer, system_prompt);
        strcat(buffer, im_end);
    }
    strcat(buffer, user_head);
    strcat(buffer, user_prompt);
    strcat(buffer, im_end);
    strcat(buffer, assistant_prefix);
    return buffer;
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

static const char *qw35_backend_kind_name(qw35_backend_kind_t backend_kind) {
    switch (backend_kind) {
        case QW35_BACKEND_REF:
            return "ref";
        case QW35_BACKEND_ACCELERATE:
            return "accelerate";
        case QW35_BACKEND_METAL:
            return "metal";
        default:
            return "unknown";
    }
}

static int qw35_backend_kind_supported(qw35_backend_kind_t backend_kind) {
    switch (backend_kind) {
        case QW35_BACKEND_REF:
            return 1;
        case QW35_BACKEND_ACCELERATE:
            return qw35_backend_accelerate_available() ? 1 : 0;
        case QW35_BACKEND_METAL:
            return qw35_backend_metal_available() ? 1 : 0;
        default:
            return 0;
    }
}

static int qw35_validate_backend_plan(const qw35_session_backend_plan_t *backend_plan) {
    if (backend_plan == NULL) {
        return 0;
    }
    if (!qw35_backend_kind_supported(backend_plan->prefill_kind)) {
        fprintf(stderr, "%s backend unavailable\n", qw35_backend_kind_name(backend_plan->prefill_kind));
        return 0;
    }
    if (!qw35_backend_kind_supported(backend_plan->decode_kind)) {
        fprintf(stderr, "%s backend unavailable\n", qw35_backend_kind_name(backend_plan->decode_kind));
        return 0;
    }
    return 1;
}

static const char *qw35_backend_plan_name(const qw35_session_backend_plan_t *backend_plan) {
    if (backend_plan == NULL) {
        return "unknown";
    }
    if (backend_plan->prefill_kind == backend_plan->decode_kind) {
        return qw35_backend_kind_name(backend_plan->prefill_kind);
    }
    return "mixed";
}

static int qw35_parse_non_negative(const char *text, int *out_value) {
    char *endptr;
    long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }

    parsed = strtol(text, &endptr, 10);
    if (endptr == text || *endptr != '\0' || parsed < 0L || parsed > 2147483647L) {
        return 0;
    }

    *out_value = (int)parsed;
    return 1;
}

static int qw35_encode_prompt(
    const qw35_tokenizer_t *tokenizer,
    const char *prompt,
    int **out_ids,
    size_t *out_count) {
    size_t capacity;
    int *ids;

    if (tokenizer == NULL || prompt == NULL || out_ids == NULL || out_count == NULL) {
        return 0;
    }

    capacity = strlen(prompt) + 8U;
    if (capacity == 8U) {
        return 0;
    }

    while (capacity <= (1U << 20U)) {
        ids = (int *)calloc(capacity, sizeof(int));
        if (ids == NULL) {
            return 0;
        }
        if (qw35_tokenizer_encode(tokenizer, prompt, ids, capacity, out_count) == QW35_OK) {
            *out_ids = ids;
            return 1;
        }
        free(ids);
        capacity *= 2U;
    }

    return 0;
}

static int qw35_build_synthetic_ids(
    size_t count,
    size_t vocab_size,
    int **out_ids,
    size_t *out_count) {
    int *ids;
    size_t i;

    if (out_ids == NULL || out_count == NULL) {
        return 0;
    }
    *out_ids = NULL;
    *out_count = 0U;
    if (count == 0U) {
        return 1;
    }
    if (vocab_size == 0U || vocab_size > (size_t)INT_MAX + 1U) {
        return 0;
    }

    ids = (int *)calloc(count, sizeof(int));
    if (ids == NULL) {
        return 0;
    }
    for (i = 0; i < count; ++i) {
        ids[i] = (int)(i % vocab_size);
    }

    *out_ids = ids;
    *out_count = count;
    return 1;
}

static int qw35_configure_session(
    qw35_session_t *session,
    qw35_kv_cache_dtype_t kv_type_k,
    qw35_kv_cache_dtype_t kv_type_v,
    int profile_mode) {
    if (session == NULL) {
        return 0;
    }
    if (qw35_session_set_kv_cache_dtype(session, kv_type_k, kv_type_v) != QW35_OK) {
        return 0;
    }
    if (profile_mode) {
        qw35_session_set_profiling(session, 1);
        qw35_session_reset_profile(session);
    }
    return 1;
}

static int qw35_run_benchmark_once(
    const char *model_path,
    const char *prompt,
    const qw35_session_backend_plan_t *backend_plan,
    qw35_kv_cache_dtype_t kv_type_k,
    qw35_kv_cache_dtype_t kv_type_v,
    int prompt_token_count,
    int depth_token_count,
    int max_new_tokens,
    int chat_mode,
    int include_sampling,
    int profile_mode,
    qw35_bench_run_t *out_stats) {
    qw35_session_t session = {0};
    int *ids = NULL;
    int *depth_ids = NULL;
    size_t prompt_tokens = 0U;
    size_t depth_tokens = 0U;
    int im_end_id = -1;
    int step;
    double prefill_start;
    double prefill_end;

    if (model_path == NULL || out_stats == NULL || max_new_tokens < 0 ||
        prompt_token_count < 0 || depth_token_count < 0) {
        return 0;
    }

    memset(out_stats, 0, sizeof(*out_stats));
    if (qw35_session_open_with_backend_plan(model_path, backend_plan, &session) != QW35_OK) {
        return 0;
    }
    if (!qw35_configure_session(&session, kv_type_k, kv_type_v, profile_mode)) {
        qw35_session_close(&session);
        return 0;
    }

    if (prompt != NULL) {
        if (!qw35_encode_prompt(&session.tokenizer, prompt, &ids, &prompt_tokens)) {
            qw35_session_close(&session);
            return 0;
        }
    } else if (!qw35_build_synthetic_ids((size_t)prompt_token_count, session.model.vocab_size, &ids, &prompt_tokens)) {
        qw35_session_close(&session);
        return 0;
    }
    if (!qw35_build_synthetic_ids((size_t)depth_token_count, session.model.vocab_size, &depth_ids, &depth_tokens)) {
        free(ids);
        qw35_session_close(&session);
        return 0;
    }

    if (depth_tokens > 0U && qw35_session_prefill_ids(&session, depth_ids, depth_tokens) != QW35_OK) {
        free(depth_ids);
        free(ids);
        qw35_session_close(&session);
        return 0;
    }

    prefill_start = qw35_now_seconds();
    if (prompt_tokens > 0U && qw35_session_prefill_ids(&session, ids, prompt_tokens) != QW35_OK) {
        free(depth_ids);
        free(ids);
        qw35_session_close(&session);
        return 0;
    }
    prefill_end = qw35_now_seconds();

    if (chat_mode) {
        im_end_id = qw35_tokenizer_find_token_id(&session.tokenizer, "<|im_end|>");
    }
    if (qw35_session_prepare_generation(&session, (size_t)max_new_tokens) != QW35_OK) {
        free(depth_ids);
        free(ids);
        qw35_session_close(&session);
        return 0;
    }
    if (max_new_tokens > 0 && !session.has_logits) {
        free(depth_ids);
        free(ids);
        qw35_session_close(&session);
        return 0;
    }

    for (step = 0; step < max_new_tokens; ++step) {
        int token;
        double sample_start = qw35_now_seconds();
        double decode_start;

        token = qw35_session_sample_next_token(&session);
        out_stats->sample_seconds += qw35_now_seconds() - sample_start;
        if (token < 0) {
            break;
        }
        decode_start = qw35_now_seconds();
        if (qw35_session_decode_token(&session, token) != QW35_OK) {
            free(depth_ids);
            free(ids);
            qw35_session_close(&session);
            return 0;
        }
        out_stats->decode_seconds += qw35_now_seconds() - decode_start;
        ++out_stats->decode_steps;
        if (chat_mode && token == im_end_id) {
            break;
        }
    }

    out_stats->prompt_tokens = prompt_tokens;
    out_stats->depth_tokens = depth_tokens;
    out_stats->prefill_seconds = prefill_end - prefill_start;
    out_stats->decode_includes_sampling = include_sampling;
    if (include_sampling) {
        out_stats->decode_seconds += out_stats->sample_seconds;
    }
    out_stats->wall_seconds =
        out_stats->prefill_seconds + out_stats->sample_seconds +
        (out_stats->decode_includes_sampling
             ? out_stats->decode_seconds - out_stats->sample_seconds
             : out_stats->decode_seconds);
    if (profile_mode) {
        const qw35_profile_t *profile = qw35_session_profile(&session);
        out_stats->profile = *profile;
        out_stats->has_profile = 1;
    }

    free(depth_ids);
    free(ids);
    qw35_session_close(&session);
    return 1;
}

static char *qw35_dup_string(const char *text) {
    size_t size;
    char *copy;

    if (text == NULL) {
        return NULL;
    }
    size = strlen(text) + 1U;
    copy = (char *)calloc(size, sizeof(char));
    if (copy == NULL) {
        return NULL;
    }
    memcpy(copy, text, size);
    return copy;
}

static qw35_metric_summary_t qw35_summarize_metric(const double *values, size_t count) {
    qw35_metric_summary_t summary = {0};
    double variance = 0.0;
    size_t i;

    if (values == NULL || count == 0U) {
        return summary;
    }

    summary.min = values[0];
    summary.max = values[0];
    for (i = 0; i < count; ++i) {
        summary.avg += values[i];
        if (values[i] < summary.min) {
            summary.min = values[i];
        }
        if (values[i] > summary.max) {
            summary.max = values[i];
        }
    }
    summary.avg /= (double)count;

    for (i = 0; i < count; ++i) {
        double delta = values[i] - summary.avg;
        variance += delta * delta;
    }
    summary.stddev = sqrt(variance / (double)count);
    return summary;
}

static void qw35_print_summary_line(const char *name, qw35_metric_summary_t summary) {
    printf(
        "%s_avg=%.6f %s_min=%.6f %s_max=%.6f %s_stddev=%.6f\n",
        name,
        summary.avg,
        name,
        summary.min,
        name,
        summary.max,
        name,
        summary.stddev);
}

static const char *qw35_runtime_name_for_index(size_t index) {
    return qw35_profile_runtime_bucket_name((qw35_profile_runtime_bucket_t)index);
}

static const char *qw35_backend_name_for_index(size_t index) {
    return qw35_profile_backend_bucket_name((qw35_profile_backend_bucket_t)index);
}

static const char *qw35_metal_name_for_index(size_t index) {
    return qw35_profile_metal_bucket_name((qw35_profile_metal_bucket_t)index);
}

static int qw35_write_profile_stat_map(
    FILE *stream,
    const qw35_profile_stat_t *stats,
    size_t count,
    const char *(*name_for_index)(size_t),
    const char *indent) {
    size_t i;

    if (stream == NULL || stats == NULL || name_for_index == NULL || indent == NULL) {
        return 0;
    }

    if (fprintf(stream, "{\n") < 0) {
        return 0;
    }
    for (i = 0; i < count; ++i) {
        const char *name = name_for_index(i);
        if (name == NULL) {
            return 0;
        }
        if (fprintf(
                stream,
                "%s  \"%s\": {\"seconds\": %.9f, \"calls\": %llu}%s\n",
                indent,
                name,
                stats[i].seconds,
                (unsigned long long)stats[i].calls,
                i + 1U < count ? "," : "") < 0) {
            return 0;
        }
    }
    if (fprintf(stream, "%s}", indent) < 0) {
        return 0;
    }
    return 1;
}

static int qw35_write_profile_phase_json(
    FILE *stream,
    const qw35_bench_run_t *run,
    qw35_profile_phase_t phase) {
    const qw35_profile_stat_t *runtime_stats;
    const qw35_profile_stat_t *backend_stats;
    const qw35_profile_stat_t *metal_stats;
    const char *phase_name;
    double wall_seconds;
    double tok_per_s = 0.0;
    size_t token_count;

    if (stream == NULL || run == NULL || !run->has_profile) {
        return 0;
    }

    phase_name = qw35_profile_phase_name(phase);
    if (phase_name == NULL) {
        return 0;
    }

    if (phase == QW35_PROFILE_PHASE_PREFILL) {
        wall_seconds = run->prefill_seconds;
        token_count = run->prompt_tokens;
    } else if (phase == QW35_PROFILE_PHASE_DECODE) {
        wall_seconds = run->decode_seconds - (run->decode_includes_sampling ? run->sample_seconds : 0.0);
        token_count = run->decode_steps;
    } else {
        return 0;
    }

    if (wall_seconds > 0.0) {
        tok_per_s = (double)token_count / wall_seconds;
    }

    runtime_stats = run->profile.runtime[phase];
    backend_stats = run->profile.backend[phase];
    metal_stats = run->profile.metal[phase];

    if (fprintf(stream, "  \"%s\": {\n", phase_name) < 0) {
        return 0;
    }
    if (fprintf(stream, "    \"wall_seconds\": %.9f,\n", wall_seconds) < 0) {
        return 0;
    }
    if (fprintf(stream, "    \"tokens\": %zu,\n", token_count) < 0) {
        return 0;
    }
    if (fprintf(stream, "    \"tok_per_s\": %.9f,\n", tok_per_s) < 0) {
        return 0;
    }
    if (fprintf(stream, "    \"runtime\": ") < 0 ||
        !qw35_write_profile_stat_map(
            stream,
            runtime_stats,
            QW35_PROFILE_RUNTIME_COUNT,
            qw35_runtime_name_for_index,
            "    ")) {
        return 0;
    }
    if (fprintf(stream, ",\n    \"backend\": ") < 0 ||
        !qw35_write_profile_stat_map(
            stream,
            backend_stats,
            QW35_PROFILE_BACKEND_COUNT,
            qw35_backend_name_for_index,
            "    ")) {
        return 0;
    }
    if (fprintf(stream, ",\n    \"metal\": ") < 0 ||
        !qw35_write_profile_stat_map(
            stream,
            metal_stats,
            QW35_PROFILE_METAL_COUNT,
            qw35_metal_name_for_index,
            "    ")) {
        return 0;
    }
    if (fprintf(stream, "\n  }") < 0) {
        return 0;
    }
    return 1;
}

static int qw35_write_profile_json(
    const char *path,
    const qw35_bench_run_t *run,
    const qw35_session_backend_plan_t *backend_plan) {
    FILE *stream;

    if (path == NULL || run == NULL || !run->has_profile) {
        return 0;
    }

    stream = fopen(path, "wb");
    if (stream == NULL) {
        return 0;
    }

    if (fprintf(
            stream,
            "{\n  \"selected_backend\": \"%s\",\n  \"prefill_backend\": \"%s\",\n  \"decode_backend\": \"%s\",\n  \"decode_includes_sampling\": %s,\n  \"prompt_tokens\": %zu,\n  \"decode_steps\": %zu,\n  \"sample_seconds\": %.9f,\n",
            qw35_backend_plan_name(backend_plan),
            qw35_backend_kind_name(backend_plan->prefill_kind),
            qw35_backend_kind_name(backend_plan->decode_kind),
            run->decode_includes_sampling ? "true" : "false",
            run->prompt_tokens,
            run->decode_steps,
            run->sample_seconds) < 0 ||
        fprintf(stream, "  \"depth_tokens\": %zu,\n", run->depth_tokens) < 0 ||
        !qw35_write_profile_phase_json(stream, run, QW35_PROFILE_PHASE_PREFILL) ||
        fprintf(stream, ",\n") < 0 ||
        !qw35_write_profile_phase_json(stream, run, QW35_PROFILE_PHASE_DECODE) ||
        fprintf(stream, "\n}\n") < 0) {
        fclose(stream);
        return 0;
    }

    if (fclose(stream) != 0) {
        return 0;
    }
    return 1;
}

static void qw35_print_help(void) {
    puts("qw35_bench");
    puts("  --model <path>");
    puts("  --prompt <text>");
    puts("  -p, --n-prompt <n>");
    puts("  -n, --n-gen <n>");
    puts("  -d, --n-depth <n>");
    puts("  --chat");
    puts("  --system <text>");
    puts("  --backend <name>");
    puts("  --prefill-backend <name>");
    puts("  --decode-backend <name>");
    puts("  -ctk, --kv-type-k <f32|f16|bf16>");
    puts("  -ctv, --kv-type-v <f32|f16|bf16>");
    puts("  --max-new-tokens <n>");
    puts("  --runs <n>");
    puts("  --warmup <n>");
    puts("  --include-sampling");
    puts("  --profile");
    puts("  --profile-json-out <path>");
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = NULL;
    const char *system_prompt = "You are a helpful assistant.";
    qw35_session_backend_plan_t backend_plan = {0};
    qw35_backend_kind_t backend_kind = QW35_BACKEND_ACCELERATE;
    qw35_backend_kind_t prefill_backend_kind = QW35_BACKEND_ACCELERATE;
    qw35_backend_kind_t decode_backend_kind = QW35_BACKEND_ACCELERATE;
    qw35_kv_cache_dtype_t kv_type_k = QW35_KV_CACHE_DTYPE_F32;
    qw35_kv_cache_dtype_t kv_type_v = QW35_KV_CACHE_DTYPE_F32;
    int has_prefill_backend = 0;
    int has_decode_backend = 0;
    qw35_profile_json_t profile_json = {0};
    qw35_bench_run_t *runs = NULL;
    double *prefill_tok_s = NULL;
    double *decode_tok_s = NULL;
    double *prefill_seconds = NULL;
    double *sample_seconds = NULL;
    double *decode_seconds = NULL;
    double *wall_seconds = NULL;
    double *prompt_tokens = NULL;
    double *decode_steps = NULL;
    char *bench_prompt = NULL;
    int chat_mode = 0;
    int prompt_token_count = 0;
    int depth_token_count = 0;
    int max_new_tokens = 32;
    int run_count = 5;
    int warmup_count = 1;
    int include_sampling = 0;
    int profile_mode = 0;
    int i;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0) {
            qw35_print_help();
            return 0;
        }
        if (strcmp(argv[i], "--chat") == 0) {
            chat_mode = 1;
            continue;
        }
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
            continue;
        }
        if ((strcmp(argv[i], "--n-prompt") == 0 || strcmp(argv[i], "-p") == 0) && i + 1 < argc) {
            if (!qw35_parse_non_negative(argv[++i], &prompt_token_count)) {
                fprintf(stderr, "invalid --n-prompt\n");
                return 1;
            }
            continue;
        }
        if ((strcmp(argv[i], "--n-gen") == 0 || strcmp(argv[i], "-n") == 0) && i + 1 < argc) {
            if (!qw35_parse_non_negative(argv[++i], &max_new_tokens)) {
                fprintf(stderr, "invalid --n-gen\n");
                return 1;
            }
            continue;
        }
        if ((strcmp(argv[i], "--n-depth") == 0 || strcmp(argv[i], "-d") == 0) && i + 1 < argc) {
            if (!qw35_parse_non_negative(argv[++i], &depth_token_count)) {
                fprintf(stderr, "invalid --n-depth\n");
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            system_prompt = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            if (!qw35_backend_kind_from_name(argv[++i], &backend_kind)) {
                fprintf(stderr, "unsupported --backend\n");
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "--prefill-backend") == 0 && i + 1 < argc) {
            if (!qw35_backend_kind_from_name(argv[++i], &prefill_backend_kind)) {
                fprintf(stderr, "unsupported --prefill-backend\n");
                return 1;
            }
            has_prefill_backend = 1;
            continue;
        }
        if (strcmp(argv[i], "--decode-backend") == 0 && i + 1 < argc) {
            if (!qw35_backend_kind_from_name(argv[++i], &decode_backend_kind)) {
                fprintf(stderr, "unsupported --decode-backend\n");
                return 1;
            }
            has_decode_backend = 1;
            continue;
        }
        if ((strcmp(argv[i], "--kv-type-k") == 0 || strcmp(argv[i], "-ctk") == 0) && i + 1 < argc) {
            if (!qw35_kv_cache_dtype_from_name(argv[++i], &kv_type_k)) {
                fprintf(stderr, "unsupported --kv-type-k\n");
                return 1;
            }
            continue;
        }
        if ((strcmp(argv[i], "--kv-type-v") == 0 || strcmp(argv[i], "-ctv") == 0) && i + 1 < argc) {
            if (!qw35_kv_cache_dtype_from_name(argv[++i], &kv_type_v)) {
                fprintf(stderr, "unsupported --kv-type-v\n");
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "--max-new-tokens") == 0 && i + 1 < argc) {
            if (!qw35_parse_non_negative(argv[++i], &max_new_tokens)) {
                fprintf(stderr, "invalid --max-new-tokens\n");
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            if (!qw35_parse_non_negative(argv[++i], &run_count) || run_count == 0) {
                fprintf(stderr, "invalid --runs\n");
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (!qw35_parse_non_negative(argv[++i], &warmup_count)) {
                fprintf(stderr, "invalid --warmup\n");
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "--include-sampling") == 0) {
            include_sampling = 1;
            continue;
        }
        if (strcmp(argv[i], "--profile") == 0) {
            profile_mode = 1;
            continue;
        }
        if (strcmp(argv[i], "--profile-json-out") == 0 && i + 1 < argc) {
            profile_json.enabled = 1;
            profile_json.path = argv[++i];
            profile_mode = 1;
            continue;
        }
    }

    if (model_path == NULL) {
        fprintf(stderr, "missing --model\n");
        return 1;
    }
    if (chat_mode && prompt == NULL) {
        fprintf(stderr, "--chat requires --prompt\n");
        return 1;
    }
    if (prompt != NULL && prompt_token_count > 0) {
        fprintf(stderr, "--prompt conflicts with --n-prompt\n");
        return 1;
    }
    if (prompt == NULL && prompt_token_count == 0 && depth_token_count == 0) {
        fprintf(stderr, "missing --prompt\n");
        return 1;
    }
    if (prompt == NULL && max_new_tokens == 0 && prompt_token_count == 0) {
        fprintf(stderr, "missing --prompt\n");
        return 1;
    }
    backend_plan.prefill_kind = has_prefill_backend ? prefill_backend_kind : backend_kind;
    backend_plan.decode_kind = has_decode_backend ? decode_backend_kind : backend_kind;
    if (!qw35_validate_backend_plan(&backend_plan)) {
        return 1;
    }

    if (chat_mode) {
        bench_prompt = qw35_build_chat_prompt(system_prompt, prompt);
    } else if (prompt != NULL) {
        bench_prompt = qw35_dup_string(prompt);
    }
    if (prompt != NULL && bench_prompt == NULL) {
        fprintf(stderr, "failed to build benchmark prompt\n");
        return 1;
    }

    runs = (qw35_bench_run_t *)calloc((size_t)run_count, sizeof(qw35_bench_run_t));
    prefill_tok_s = (double *)calloc((size_t)run_count, sizeof(double));
    decode_tok_s = (double *)calloc((size_t)run_count, sizeof(double));
    prefill_seconds = (double *)calloc((size_t)run_count, sizeof(double));
    sample_seconds = (double *)calloc((size_t)run_count, sizeof(double));
    decode_seconds = (double *)calloc((size_t)run_count, sizeof(double));
    wall_seconds = (double *)calloc((size_t)run_count, sizeof(double));
    prompt_tokens = (double *)calloc((size_t)run_count, sizeof(double));
    decode_steps = (double *)calloc((size_t)run_count, sizeof(double));
    if (runs == NULL || prefill_tok_s == NULL || decode_tok_s == NULL ||
        prefill_seconds == NULL || sample_seconds == NULL || decode_seconds == NULL || wall_seconds == NULL ||
        prompt_tokens == NULL || decode_steps == NULL) {
        free(bench_prompt);
        free(runs);
        free(prefill_tok_s);
        free(decode_tok_s);
        free(prefill_seconds);
        free(sample_seconds);
        free(decode_seconds);
        free(wall_seconds);
        free(prompt_tokens);
        free(decode_steps);
        fprintf(stderr, "failed to allocate benchmark buffers\n");
        return 1;
    }

    for (i = 0; i < warmup_count; ++i) {
        qw35_bench_run_t warmup = {0};
            if (!qw35_run_benchmark_once(
                model_path,
                bench_prompt,
                &backend_plan,
                kv_type_k,
                kv_type_v,
                prompt_token_count,
                depth_token_count,
                max_new_tokens,
                chat_mode,
                include_sampling,
                0,
                &warmup)) {
            fprintf(stderr, "benchmark warmup failed\n");
            free(bench_prompt);
            free(runs);
            free(prefill_tok_s);
            free(decode_tok_s);
            free(prefill_seconds);
            free(sample_seconds);
            free(decode_seconds);
            free(wall_seconds);
            free(prompt_tokens);
            free(decode_steps);
            return 1;
        }
    }

    printf(
        "bench: backend=%s prefill_backend=%s decode_backend=%s kv_type_k=%s kv_type_v=%s n_prompt=%d n_gen=%d n_depth=%d include_sampling=%d runs=%d warmup=%d chat=%d max_new_tokens=%d\n",
        qw35_backend_plan_name(&backend_plan),
        qw35_backend_kind_name(backend_plan.prefill_kind),
        qw35_backend_kind_name(backend_plan.decode_kind),
        qw35_kv_cache_dtype_name(kv_type_k),
        qw35_kv_cache_dtype_name(kv_type_v),
        prompt != NULL ? -1 : prompt_token_count,
        max_new_tokens,
        depth_token_count,
        include_sampling,
        run_count,
        warmup_count,
        chat_mode,
        max_new_tokens);

    for (i = 0; i < run_count; ++i) {
        if (!qw35_run_benchmark_once(
                model_path,
                bench_prompt,
                &backend_plan,
                kv_type_k,
                kv_type_v,
                prompt_token_count,
                depth_token_count,
                max_new_tokens,
                chat_mode,
                include_sampling,
                profile_mode,
                runs + i)) {
            fprintf(stderr, "benchmark run failed\n");
            free(bench_prompt);
            free(runs);
            free(prefill_tok_s);
            free(decode_tok_s);
            free(prefill_seconds);
            free(sample_seconds);
            free(decode_seconds);
            free(wall_seconds);
            free(prompt_tokens);
            free(decode_steps);
            return 1;
        }

        prompt_tokens[i] = (double)runs[i].prompt_tokens;
        decode_steps[i] = (double)runs[i].decode_steps;
        prefill_seconds[i] = runs[i].prefill_seconds;
        sample_seconds[i] = runs[i].sample_seconds;
        decode_seconds[i] = runs[i].decode_seconds;
        wall_seconds[i] = runs[i].wall_seconds;
        if (runs[i].prefill_seconds > 0.0) {
            prefill_tok_s[i] = (double)runs[i].prompt_tokens / runs[i].prefill_seconds;
        }
        if (runs[i].decode_seconds > 0.0) {
            decode_tok_s[i] = (double)runs[i].decode_steps / runs[i].decode_seconds;
        }

        printf(
            "run %d: prompt_tokens=%zu depth_tokens=%zu decode_steps=%zu prefill_s=%.6f sample_s=%.6f decode_s=%.6f wall_s=%.6f prefill_tok_s=%.2f decode_tok_s=%.2f\n",
            i + 1,
            runs[i].prompt_tokens,
            runs[i].depth_tokens,
            runs[i].decode_steps,
            runs[i].prefill_seconds,
            runs[i].sample_seconds,
            runs[i].decode_seconds,
            runs[i].wall_seconds,
            prefill_tok_s[i],
            decode_tok_s[i]);
        if (runs[i].has_profile) {
            qw35_profile_print_phase_summary(stdout, &runs[i].profile, QW35_PROFILE_PHASE_PREFILL, runs[i].prefill_seconds);
            qw35_profile_print_phase_summary(
                stdout,
                &runs[i].profile,
                QW35_PROFILE_PHASE_DECODE,
                runs[i].decode_seconds - (runs[i].decode_includes_sampling ? runs[i].sample_seconds : 0.0));
        }
    }

    printf("summary:\n");
    qw35_print_summary_line("prompt_tokens", qw35_summarize_metric(prompt_tokens, (size_t)run_count));
    {
        double *depth_tokens = (double *)calloc((size_t)run_count, sizeof(double));
        if (depth_tokens != NULL) {
            for (i = 0; i < run_count; ++i) {
                depth_tokens[i] = (double)runs[i].depth_tokens;
            }
            qw35_print_summary_line("depth_tokens", qw35_summarize_metric(depth_tokens, (size_t)run_count));
            free(depth_tokens);
        }
    }
    qw35_print_summary_line("decode_steps", qw35_summarize_metric(decode_steps, (size_t)run_count));
    qw35_print_summary_line("prefill_s", qw35_summarize_metric(prefill_seconds, (size_t)run_count));
    qw35_print_summary_line("sample_s", qw35_summarize_metric(sample_seconds, (size_t)run_count));
    qw35_print_summary_line("decode_s", qw35_summarize_metric(decode_seconds, (size_t)run_count));
    qw35_print_summary_line("wall_s", qw35_summarize_metric(wall_seconds, (size_t)run_count));
    qw35_print_summary_line("prefill_tok_s", qw35_summarize_metric(prefill_tok_s, (size_t)run_count));
    qw35_print_summary_line("decode_tok_s", qw35_summarize_metric(decode_tok_s, (size_t)run_count));

    if (profile_json.enabled &&
        !qw35_write_profile_json(profile_json.path, runs + ((size_t)run_count - 1U), &backend_plan)) {
        fprintf(stderr, "failed to write profile json: %s\n", strerror(errno));
        free(bench_prompt);
        free(runs);
        free(prefill_tok_s);
        free(decode_tok_s);
        free(prefill_seconds);
        free(sample_seconds);
        free(decode_seconds);
        free(wall_seconds);
        free(prompt_tokens);
        free(decode_steps);
        return 1;
    }

    free(bench_prompt);
    free(runs);
    free(prefill_tok_s);
    free(decode_tok_s);
    free(prefill_seconds);
    free(sample_seconds);
    free(decode_seconds);
    free(wall_seconds);
    free(prompt_tokens);
    free(decode_steps);
    return 0;
}
