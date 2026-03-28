#include "qw35/backend.h"
#include "qw35/qw35.h"
#include "qw35/session.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

static void qw35_print_help(void) {
    puts("qw35_cli");
    puts("  --model <path>");
    puts("  --prompt <text>");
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
        if (qw35_session_prefill_text(&session, prompt) != QW35_OK) {
            qw35_session_close(&session);
            fprintf(stderr, "failed to prefill prompt\n");
            return 1;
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
