#include "backend.h"
#include "qw35.h"
#include "session.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct qw35_turn_stats_s {
    size_t prompt_tokens;
    size_t generated_tokens;
    double prefill_seconds;
    double decode_seconds;
} qw35_turn_stats_t;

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

static void qw35_trim_chat_completion(char *text, const char *prompt) {
    size_t marker_len;
    char *marker;
    char *found;

    if (text == NULL || prompt == NULL) {
        return;
    }

    marker_len = strlen("\nuser\n") + strlen(prompt) + strlen("\nassistant\n<think>\n\n</think>\n\n");
    marker = (char *)calloc(marker_len + 1U, sizeof(char));
    if (marker == NULL) {
        return;
    }

    strcpy(marker, "\nuser\n");
    strcat(marker, prompt);
    strcat(marker, "\nassistant\n<think>\n\n</think>\n\n");
    found = strstr(text, marker);
    if (found != NULL) {
        *found = '\0';
    }
    free(marker);
}

static int qw35_should_exit_interactive(const char *line) {
    if (line == NULL) {
        return 0;
    }

    return strcmp(line, "/exit") == 0 ||
           strcmp(line, "/quit") == 0 ||
           strcmp(line, "exit") == 0 ||
           strcmp(line, "quit") == 0;
}

static char *qw35_read_line(FILE *stream) {
    size_t capacity = 128U;
    size_t length = 0U;
    char *buffer;
    int ch;

    if (stream == NULL) {
        return NULL;
    }

    buffer = (char *)malloc(capacity);
    if (buffer == NULL) {
        return NULL;
    }

    while ((ch = fgetc(stream)) != EOF) {
        if (ch == '\r') {
            continue;
        }
        if (ch == '\n') {
            break;
        }
        if (length + 1U >= capacity) {
            char *grown;

            capacity *= 2U;
            grown = (char *)realloc(buffer, capacity);
            if (grown == NULL) {
                free(buffer);
                return NULL;
            }
            buffer = grown;
        }
        buffer[length++] = (char)ch;
    }

    if (ch == EOF && length == 0U) {
        free(buffer);
        return NULL;
    }

    buffer[length] = '\0';
    return buffer;
}

static void qw35_print_stats(const qw35_turn_stats_t *stats) {
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;

    if (stats == NULL) {
        return;
    }

    if (stats->prefill_seconds > 0.0) {
        prefill_tok_s = (double)stats->prompt_tokens / stats->prefill_seconds;
    }
    if (stats->decode_seconds > 0.0) {
        decode_tok_s = (double)stats->generated_tokens / stats->decode_seconds;
    }

    fprintf(
        stderr,
        "stats: prompt_tokens=%zu generated_tokens=%zu prefill_tok_s=%.2f decode_tok_s=%.2f\n",
        stats->prompt_tokens,
        stats->generated_tokens,
        prefill_tok_s,
        decode_tok_s);
}

static void qw35_print_profile(
    FILE *stream,
    const qw35_session_t *session,
    const qw35_turn_stats_t *stats) {
    const qw35_profile_t *profile;

    if (stream == NULL || session == NULL || stats == NULL) {
        return;
    }
    profile = qw35_session_profile(session);
    if (profile == NULL || !profile->enabled) {
        return;
    }
    qw35_profile_print_phase_summary(stream, profile, QW35_PROFILE_PHASE_PREFILL, stats->prefill_seconds);
    qw35_profile_print_phase_summary(stream, profile, QW35_PROFILE_PHASE_DECODE, stats->decode_seconds);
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

static int qw35_configure_session(
    qw35_session_t *session,
    int profile_mode,
    qw35_kv_cache_dtype_t kv_type_k,
    qw35_kv_cache_dtype_t kv_type_v) {
    if (session == NULL) {
        return 0;
    }
    if (qw35_session_set_kv_cache_dtype(session, kv_type_k, kv_type_v) != QW35_OK) {
        return 0;
    }
    if (profile_mode) {
        qw35_session_set_profiling(session, 1);
    }
    return 1;
}

static int qw35_load_prompt_ids(
    const char *path,
    int **out_ids,
    size_t *out_count) {
    FILE *fp;
    long file_size;
    char *buffer = NULL;
    char *cursor;
    char *endptr;
    int *ids = NULL;
    size_t count = 0U;
    size_t capacity = 16U;

    if (path == NULL || out_ids == NULL || out_count == NULL) {
        return 0;
    }

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return 0;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 0;
    }
    file_size = ftell(fp);
    if (file_size < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return 0;
    }

    buffer = (char *)calloc((size_t)file_size + 1U, sizeof(char));
    ids = (int *)calloc(capacity, sizeof(int));
    if (buffer == NULL || ids == NULL) {
        fclose(fp);
        free(buffer);
        free(ids);
        return 0;
    }
    if ((size_t)file_size > 0U &&
        fread(buffer, (size_t)file_size, 1, fp) != 1) {
        fclose(fp);
        free(buffer);
        free(ids);
        return 0;
    }
    fclose(fp);

    cursor = buffer;
    while (*cursor != '\0') {
        long value;

        while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n' || *cursor == '\r' || *cursor == ',') {
            ++cursor;
        }
        if (*cursor == '\0') {
            break;
        }

        value = strtol(cursor, &endptr, 10);
        if (endptr == cursor) {
            free(buffer);
            free(ids);
            return 0;
        }
        if (count == capacity) {
            int *new_ids;
            capacity *= 2U;
            new_ids = (int *)realloc(ids, capacity * sizeof(int));
            if (new_ids == NULL) {
                free(buffer);
                free(ids);
                return 0;
            }
            ids = new_ids;
        }
        ids[count++] = (int)value;
        cursor = endptr;
    }

    free(buffer);
    if (count == 0U) {
        free(ids);
        return 0;
    }

    *out_ids = ids;
    *out_count = count;
    return 1;
}

static int qw35_generate_from_session(
    qw35_session_t *session,
    const char *trim_prompt,
    int chat_mode,
    int max_new_tokens,
    const char *chat_prefix,
    qw35_turn_stats_t *stats) {
    int *generated_ids = NULL;
    size_t generated_count = 0U;
    int im_start_id = -1;
    int im_end_id = -1;
    int i;
    double decode_start;
    double decode_end;

    if (session == NULL || stats == NULL) {
        return 0;
    }
    if (max_new_tokens > 0 && qw35_session_prepare_generation(session, (size_t)max_new_tokens) != QW35_OK) {
        fprintf(stderr, "failed to reserve generation buffers\n");
        return 0;
    }

    if (chat_mode) {
        im_start_id = qw35_tokenizer_find_token_id(&session->tokenizer, "<|im_start|>");
        im_end_id = qw35_tokenizer_find_token_id(&session->tokenizer, "<|im_end|>");
        if (max_new_tokens > 0) {
            generated_ids = (int *)calloc((size_t)max_new_tokens, sizeof(int));
            if (generated_ids == NULL) {
                fprintf(stderr, "failed to allocate generation buffer\n");
                return 0;
            }
        }
    }

    decode_start = qw35_now_seconds();
    for (i = 0; i < max_new_tokens; ++i) {
        int token = qw35_session_decode_next(session);
        if (token < 0) {
            break;
        }
        if (chat_mode) {
            if (token == im_end_id) {
                break;
            }
            if (token == im_start_id) {
                continue;
            }
            generated_ids[generated_count++] = token;
        } else {
            printf("%d\n", token);
            ++generated_count;
        }
    }
    decode_end = qw35_now_seconds();

    stats->generated_tokens = generated_count;
    stats->decode_seconds = decode_end - decode_start;

    if (chat_mode) {
        if (generated_count == 0U) {
            if (chat_prefix != NULL) {
                fputs(chat_prefix, stdout);
            }
            fputc('\n', stdout);
            free(generated_ids);
            fflush(stdout);
            return 1;
        }

        size_t decoded_capacity = generated_count == 0U ? 1U : generated_count * 64U + 1U;
        char *decoded = NULL;
        size_t decoded_len = 0U;

        while (1) {
            decoded = (char *)calloc(decoded_capacity, sizeof(char));
            if (decoded == NULL) {
                free(generated_ids);
                fprintf(stderr, "failed to allocate decode buffer\n");
                return 0;
            }
            if (qw35_tokenizer_decode(
                    &session->tokenizer,
                    generated_ids,
                    generated_count,
                    decoded,
                    decoded_capacity,
                    &decoded_len,
                    1) == QW35_OK) {
                break;
            }
            free(decoded);
            decoded = NULL;
            decoded_capacity *= 2U;
            if (decoded_capacity > (1U << 24U)) {
                free(generated_ids);
                fprintf(stderr, "failed to decode generated text\n");
                return 0;
            }
        }

        qw35_trim_chat_completion(decoded, trim_prompt);
        if (chat_prefix != NULL) {
            fputs(chat_prefix, stdout);
        }
        fputs(decoded, stdout);
        if (decoded[0] == '\0' || decoded[strlen(decoded) - 1U] != '\n') {
            fputc('\n', stdout);
        }
        free(decoded);
    }

    free(generated_ids);
    fflush(stdout);
    return 1;
}

static int qw35_run_text_turn(
    qw35_session_t *session,
    const char *prefill_text,
    const char *trim_prompt,
    int chat_mode,
    int max_new_tokens,
    const char *chat_prefix,
    int stats_mode,
    int profile_mode) {
    size_t history_before;
    qw35_turn_stats_t stats = {0};
    double prefill_start;
    double prefill_end;

    if (session == NULL || prefill_text == NULL) {
        return 0;
    }

    if (profile_mode) {
        qw35_session_reset_profile(session);
    }
    history_before = session->history_len;
    prefill_start = qw35_now_seconds();
    if (qw35_session_prefill_text(session, prefill_text) != QW35_OK) {
        fprintf(stderr, "failed to prefill prompt\n");
        return 0;
    }
    prefill_end = qw35_now_seconds();

    stats.prompt_tokens = session->history_len - history_before;
    stats.prefill_seconds = prefill_end - prefill_start;
    if (!qw35_generate_from_session(
            session,
            trim_prompt,
            chat_mode,
            max_new_tokens,
            chat_prefix,
            &stats)) {
        return 0;
    }

    if (stats_mode) {
        qw35_print_stats(&stats);
    }
    if (profile_mode) {
        qw35_print_profile(stderr, session, &stats);
    }
    return 1;
}

static int qw35_run_single(
    const char *model_path,
    const char *prompt,
    const char *system_prompt,
    const char *prompt_ids_path,
    const qw35_session_backend_plan_t *backend_plan,
    qw35_kv_cache_dtype_t kv_type_k,
    qw35_kv_cache_dtype_t kv_type_v,
    int chat_mode,
    int max_new_tokens,
    int stats_mode,
    int profile_mode) {
    qw35_session_t session = {0};

    if (qw35_session_open_with_backend_plan(model_path, backend_plan, &session) != QW35_OK) {
        fprintf(stderr, "failed to open model\n");
        return 1;
    }
    if (!qw35_configure_session(&session, profile_mode, kv_type_k, kv_type_v)) {
        qw35_session_close(&session);
        fprintf(stderr, "failed to configure session\n");
        return 1;
    }

    if (chat_mode) {
        char *chat_prompt = qw35_build_chat_prompt(system_prompt, prompt);
        int ok;

        if (chat_prompt == NULL) {
            qw35_session_close(&session);
            fprintf(stderr, "failed to prefill prompt\n");
            return 1;
        }
        ok = qw35_run_text_turn(&session, chat_prompt, prompt, 1, max_new_tokens, NULL, stats_mode, profile_mode);
        free(chat_prompt);
        qw35_session_close(&session);
        return ok ? 0 : 1;
    }

    if (prompt_ids_path != NULL) {
        int *prompt_ids = NULL;
        size_t prompt_count = 0U;
        qw35_turn_stats_t stats = {0};
        double prefill_start;
        double prefill_end;
        int ok;

        if (!qw35_load_prompt_ids(prompt_ids_path, &prompt_ids, &prompt_count)) {
            qw35_session_close(&session);
            fprintf(stderr, "failed to prefill prompt\n");
            return 1;
        }
        if (profile_mode) {
            qw35_session_reset_profile(&session);
        }

        prefill_start = qw35_now_seconds();
        ok = qw35_session_prefill_ids(&session, prompt_ids, prompt_count) == QW35_OK;
        prefill_end = qw35_now_seconds();
        free(prompt_ids);
        if (!ok) {
            qw35_session_close(&session);
            fprintf(stderr, "failed to prefill prompt\n");
            return 1;
        }

        stats.prompt_tokens = prompt_count;
        stats.prefill_seconds = prefill_end - prefill_start;
        if (!qw35_generate_from_session(&session, prompt, 0, max_new_tokens, NULL, &stats)) {
            qw35_session_close(&session);
            return 1;
        }
        if (stats_mode) {
            qw35_print_stats(&stats);
        }
        if (profile_mode) {
            qw35_print_profile(stderr, &session, &stats);
        }
        qw35_session_close(&session);
        return 0;
    }

    if (!qw35_run_text_turn(&session, prompt, prompt, 0, max_new_tokens, NULL, stats_mode, profile_mode)) {
        qw35_session_close(&session);
        return 1;
    }

    qw35_session_close(&session);
    return 0;
}

static int qw35_run_interactive(
    const char *model_path,
    const char *initial_prompt,
    const char *system_prompt,
    const qw35_session_backend_plan_t *backend_plan,
    qw35_kv_cache_dtype_t kv_type_k,
    qw35_kv_cache_dtype_t kv_type_v,
    int chat_mode,
    int max_new_tokens,
    int stats_mode,
    int profile_mode) {
    const int show_repl_prompts = isatty(fileno(stdin)) && isatty(fileno(stdout));
    int first_chat_turn = 1;
    qw35_session_t chat_session = {0};

    if (chat_mode && qw35_session_open_with_backend_plan(model_path, backend_plan, &chat_session) != QW35_OK) {
        fprintf(stderr, "failed to open model\n");
        return 1;
    }
    if (chat_mode &&
        !qw35_configure_session(&chat_session, profile_mode, kv_type_k, kv_type_v)) {
        qw35_session_close(&chat_session);
        fprintf(stderr, "failed to configure session\n");
        return 1;
    }

    if (initial_prompt != NULL && initial_prompt[0] != '\0') {
        if (chat_mode) {
            char *chat_prompt = qw35_build_chat_prompt(system_prompt, initial_prompt);
            int ok;

            if (chat_prompt == NULL) {
                qw35_session_close(&chat_session);
                fprintf(stderr, "failed to prefill prompt\n");
                return 1;
            }
            ok = qw35_run_text_turn(
                &chat_session,
                chat_prompt,
                initial_prompt,
                1,
                max_new_tokens,
                show_repl_prompts ? "assistant> " : NULL,
                stats_mode,
                profile_mode);
            free(chat_prompt);
            if (!ok) {
                qw35_session_close(&chat_session);
                return 1;
            }
            first_chat_turn = 0;
        } else {
            qw35_session_t session = {0};
            int ok;

            if (qw35_session_open_with_backend_plan(model_path, backend_plan, &session) != QW35_OK) {
                fprintf(stderr, "failed to open model\n");
                return 1;
            }
            if (!qw35_configure_session(&session, profile_mode, kv_type_k, kv_type_v)) {
                qw35_session_close(&session);
                fprintf(stderr, "failed to configure session\n");
                return 1;
            }
            ok = qw35_run_text_turn(&session, initial_prompt, initial_prompt, 0, max_new_tokens, NULL, stats_mode, profile_mode);
            qw35_session_close(&session);
            if (!ok) {
                return 1;
            }
        }
    }

    while (1) {
        char *line;

        if (show_repl_prompts) {
            fputs("user> ", stdout);
            fflush(stdout);
        }

        line = qw35_read_line(stdin);
        if (line == NULL) {
            break;
        }
        if (qw35_should_exit_interactive(line)) {
            free(line);
            break;
        }
        if (line[0] == '\0') {
            free(line);
            continue;
        }

        if (chat_mode) {
            char *chat_prompt = qw35_build_chat_prompt(first_chat_turn ? system_prompt : NULL, line);
            int ok;

            if (chat_prompt == NULL) {
                free(line);
                qw35_session_close(&chat_session);
                fprintf(stderr, "failed to prefill prompt\n");
                return 1;
            }
            ok = qw35_run_text_turn(
                &chat_session,
                chat_prompt,
                line,
                1,
                max_new_tokens,
                show_repl_prompts ? "assistant> " : NULL,
                stats_mode,
                profile_mode);
            free(chat_prompt);
            free(line);
            if (!ok) {
                qw35_session_close(&chat_session);
                return 1;
            }
            first_chat_turn = 0;
        } else {
            qw35_session_t session = {0};
            int ok;

            if (qw35_session_open_with_backend_plan(model_path, backend_plan, &session) != QW35_OK) {
                free(line);
                fprintf(stderr, "failed to open model\n");
                return 1;
            }
            if (!qw35_configure_session(&session, profile_mode, kv_type_k, kv_type_v)) {
                qw35_session_close(&session);
                free(line);
                fprintf(stderr, "failed to configure session\n");
                return 1;
            }
            ok = qw35_run_text_turn(&session, line, line, 0, max_new_tokens, NULL, stats_mode, profile_mode);
            qw35_session_close(&session);
            free(line);
            if (!ok) {
                return 1;
            }
        }
    }

    if (chat_mode) {
        qw35_session_close(&chat_session);
    }
    return 0;
}

static void qw35_print_help(void) {
    puts("qw35_cli");
    puts("  --model <path>");
    puts("  --chat");
    puts("  --interactive");
    puts("  --stats");
    puts("  --profile");
    puts("  --prompt <text>");
    puts("  --prompt-ids-file <path>");
    puts("  --backend <name>");
    puts("  --prefill-backend <name>");
    puts("  --decode-backend <name>");
    puts("  -ctk, --kv-type-k <f32|f16|bf16>");
    puts("  -ctv, --kv-type-v <f32|f16|bf16>");
    puts("  --system <text>");
    puts("  --max-new-tokens <n>");
    puts("  --temperature <f>");
    puts("  --top-k <n>");
    puts("  --top-p <f>");
    puts("  --stream");
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = "";
    const char *system_prompt = "You are a helpful assistant.";
    const char *prompt_ids_path = NULL;
    qw35_session_backend_plan_t backend_plan = {0};
    qw35_backend_kind_t backend_kind = QW35_BACKEND_ACCELERATE;
    qw35_backend_kind_t prefill_backend_kind = QW35_BACKEND_ACCELERATE;
    qw35_backend_kind_t decode_backend_kind = QW35_BACKEND_ACCELERATE;
    qw35_kv_cache_dtype_t kv_type_k = QW35_KV_CACHE_DTYPE_F32;
    qw35_kv_cache_dtype_t kv_type_v = QW35_KV_CACHE_DTYPE_F32;
    int has_prefill_backend = 0;
    int has_decode_backend = 0;
    int chat_mode = 0;
    int interactive_mode = 0;
    int stats_mode = 0;
    int profile_mode = 0;
    int max_new_tokens = 1;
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
        if (strcmp(argv[i], "--interactive") == 0) {
            interactive_mode = 1;
            continue;
        }
        if (strcmp(argv[i], "--stats") == 0) {
            stats_mode = 1;
            continue;
        }
        if (strcmp(argv[i], "--profile") == 0) {
            profile_mode = 1;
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
        if (strcmp(argv[i], "--prompt-ids-file") == 0 && i + 1 < argc) {
            prompt_ids_path = argv[++i];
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
            max_new_tokens = atoi(argv[++i]);
            continue;
        }
        if ((strcmp(argv[i], "--temperature") == 0 ||
             strcmp(argv[i], "--top-k") == 0 ||
             strcmp(argv[i], "--top-p") == 0) && i + 1 < argc) {
            ++i;
            continue;
        }
        if (strcmp(argv[i], "--stream") == 0) {
            continue;
        }
    }

    if (model_path == NULL) {
        fprintf(stderr, "missing --model\n");
        return 1;
    }
    if (max_new_tokens < 0) {
        fprintf(stderr, "invalid --max-new-tokens\n");
        return 1;
    }
    if (interactive_mode && prompt_ids_path != NULL) {
        fprintf(stderr, "--interactive does not support --prompt-ids-file\n");
        return 1;
    }
    backend_plan.prefill_kind = has_prefill_backend ? prefill_backend_kind : backend_kind;
    backend_plan.decode_kind = has_decode_backend ? decode_backend_kind : backend_kind;
    if (!qw35_validate_backend_plan(&backend_plan)) {
        return 1;
    }

    if (interactive_mode) {
        return qw35_run_interactive(
            model_path,
            prompt,
            system_prompt,
            &backend_plan,
            kv_type_k,
            kv_type_v,
            chat_mode,
            max_new_tokens,
            stats_mode,
            profile_mode);
    }

    return qw35_run_single(
        model_path,
        prompt,
        system_prompt,
        prompt_ids_path,
        &backend_plan,
        kv_type_k,
        kv_type_v,
        chat_mode,
        max_new_tokens,
        stats_mode,
        profile_mode);
}
