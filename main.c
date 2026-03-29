#include "backend.h"
#include "qw35.h"
#include "session.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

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

static void qw35_print_help(void) {
    puts("qw35_cli");
    puts("  --model <path>");
    puts("  --prompt <text>");
    puts("  --prompt-ids-file <path>");
    puts("  --backend <name>");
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
    const char *prompt_ids_path = NULL;
    const char *backend_name = "ref";
    int max_new_tokens = 1;
    int i;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0) {
            qw35_print_help();
            return 0;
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
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            backend_name = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--max-new-tokens") == 0 && i + 1 < argc) {
            max_new_tokens = atoi(argv[++i]);
            continue;
        }
        if ((strcmp(argv[i], "--system") == 0 ||
             strcmp(argv[i], "--temperature") == 0 ||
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
    if (strcmp(backend_name, "accelerate") == 0 && !qw35_backend_accelerate_available()) {
        fprintf(stderr, "accelerate backend unavailable\n");
        return 1;
    }

    {
        qw35_session_t session = {0};
        if (qw35_session_open(model_path, &session) != QW35_OK) {
            fprintf(stderr, "failed to open model\n");
            return 1;
        }
        if (prompt_ids_path != NULL) {
            int *prompt_ids = NULL;
            size_t prompt_count = 0U;
            if (!qw35_load_prompt_ids(prompt_ids_path, &prompt_ids, &prompt_count) ||
                qw35_session_prefill_ids(&session, prompt_ids, prompt_count) != QW35_OK) {
                free(prompt_ids);
                qw35_session_close(&session);
                fprintf(stderr, "failed to prefill prompt\n");
                return 1;
            }
            free(prompt_ids);
        } else {
            if (qw35_session_prefill_text(&session, prompt) != QW35_OK) {
                qw35_session_close(&session);
                fprintf(stderr, "failed to prefill prompt\n");
                return 1;
            }
        }
        for (i = 0; i < max_new_tokens; ++i) {
            int token = qw35_session_decode_next(&session);
            if (token < 0) {
                break;
            }
            printf("%d\n", token);
        }
        qw35_session_close(&session);
    }

    return 0;
}
